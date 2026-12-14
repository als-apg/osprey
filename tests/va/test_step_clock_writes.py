"""The step clock counted from the client's writes.

A scenario that states ``writes_per_step`` beside ``clock: passes`` has the
step clock count writes: the step is the number of writes counted since the
clock was selected, divided by the writes one step takes and rounded down. No
tick and no read moves it, so every read between two writes is of one step,
and it counts from zero at every change of the followed set.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.services.virtual_accelerator.serving.step_clock import (
    PASSES,
    PASSES_EPOCH_S,
    WALL,
    StepClock,
    writes_per_step_of,
)
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.view import SimulatorView
from tests.connectors._view_records import activate
from tests.connectors.test_composite import _stub_engine, _view
from tests.va.test_step_clock import COUNTED, MOVING, QUIET, T0, _Sets, _Wall

__all__ = ["_stub_engine"]

#: A scenario whose step takes two client writes.
WRITTEN = {"name": "written", "clock": PASSES, "writes_per_step": 2}
#: A scenario whose step takes five.
SLOWER = {"name": "slower", "clock": PASSES, "writes_per_step": 5}


def _serving(root: Path, wall: _Wall, *start: str) -> tuple[Composite, StepClock]:
    """A composite over the test view and the step clock that follows it, started in ``start``."""
    state = root / "state"
    if start:
        activate(state, *start)
    view = SimulatorView.open(_view(root, scenarios=[COUNTED, QUIET, WRITTEN]))
    step_clock = StepClock(wall=wall)
    composite = Composite(view, state_dir=state, clock=wall, read_clock=step_clock)
    step_clock.follow(composite, view.scenarios(), state_dir=state)
    return composite, step_clock


# -- the clock -----------------------------------------------------------------


@pytest.mark.parametrize("per_step", [1, 2, 3, 7])
def test_the_step_is_the_writes_counted_over_the_writes_of_a_step(per_step: int) -> None:
    clock = StepClock(step_s=0.5, wall=_Wall())
    clock.select(PASSES, writes_per_step=per_step)

    assert (clock.writes, clock.step, clock()) == (0, 0, PASSES_EPOCH_S)
    for count in range(1, 4 * per_step + 1):
        changed = clock.wrote()
        assert changed is (count % per_step == 0)
        assert (clock.writes, clock.step) == (count, count // per_step)
        assert clock() == PASSES_EPOCH_S + 0.5 * (count // per_step)
        assert clock.stamp(7.0) == clock()


def test_writes_counted_together_give_the_step_of_writes_counted_one_by_one() -> None:
    clock = StepClock(wall=_Wall())
    clock.select(PASSES, writes_per_step=2)

    assert clock.wrote(5) is True
    assert (clock.writes, clock.step) == (5, 2)
    assert clock.wrote(0) is False
    assert clock.writes == 5


def test_a_tick_does_not_move_a_clock_that_counts_writes() -> None:
    clock = StepClock(wall=_Wall(T0, 3.0))
    clock.select(PASSES, writes_per_step=1)
    clock.wrote()
    reading = clock()

    for _ in range(4):
        clock.tick()

    assert (clock.passes, clock.step) == (0, 1)
    assert clock() == reading == PASSES_EPOCH_S + 1.0


def test_a_clock_that_counts_ticks_counts_no_write() -> None:
    wall = StepClock(wall=_Wall())
    counted = StepClock(wall=_Wall())
    counted.select(PASSES)
    counted.tick()

    assert wall.wrote() is False
    assert counted.wrote(3) is False
    assert (wall.writes, counted.writes) == (0, 0)
    assert (counted.passes, counted.step) == (1, 1)
    assert counted.writes_per_step is None
    assert counted() == PASSES_EPOCH_S + 1.0


def test_selecting_again_starts_the_writes_at_zero() -> None:
    clock = StepClock(wall=_Wall())
    clock.select(PASSES, writes_per_step=1)
    clock.wrote(3)
    clock.select(PASSES, writes_per_step=1)

    assert (clock.writes, clock.step, clock()) == (0, 0, PASSES_EPOCH_S)

    clock.wrote()
    clock.select(PASSES)
    assert (clock.writes, clock.writes_per_step, clock.step) == (0, None, 0)


@pytest.mark.parametrize("per_step", [0, -1, True, 1.0, "2"])
def test_writes_of_a_step_that_are_no_whole_number_of_one_or_more_are_refused(
    per_step: object,
) -> None:
    with pytest.raises(ValueError, match="the writes of a step"):
        StepClock().select(PASSES, writes_per_step=per_step)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="the writes of a step"):
        writes_per_step_of([{"name": "a", "clock": PASSES, "writes_per_step": per_step}])
    with pytest.raises(ValueError, match="the writes of a step"):
        StepClock().follow(_Sets(), [{"name": "a", "clock": PASSES, "writes_per_step": per_step}])


def test_the_wall_clock_takes_no_writes_of_a_step() -> None:
    with pytest.raises(ValueError, match="no step"):
        StepClock().select(WALL, writes_per_step=1)


def test_a_set_counts_writes_when_one_scenario_states_them_by_the_smallest_number() -> None:
    assert writes_per_step_of([]) is None
    assert writes_per_step_of([COUNTED, QUIET]) is None
    assert writes_per_step_of([COUNTED, WRITTEN]) == 2
    assert writes_per_step_of([SLOWER, QUIET, WRITTEN]) == 2
    assert writes_per_step_of([SLOWER]) == 5
    # Stated without the passes clock it selects nothing: no clock counts by it.
    assert writes_per_step_of([{"name": "a", "writes_per_step": 3}]) is None


# -- following a model ---------------------------------------------------------


def test_a_clock_that_follows_a_model_counts_writes_while_its_set_states_them() -> None:
    model = _Sets("quiet")
    clock = StepClock(wall=_Wall())
    clock.follow(model, [COUNTED, QUIET, WRITTEN, SLOWER])
    assert clock.wrote() is False

    model.active = ["quiet", "written"]
    assert (clock.mode, clock.writes_per_step, clock.step) == (PASSES, 2, 0)
    clock.wrote()
    clock.wrote()
    clock.tick()
    assert (clock.writes, clock.step, clock()) == (2, 1, PASSES_EPOCH_S + 1.0)

    # A set in which one scenario counts ticks and another writes counts writes.
    model.active = ["counted", "slower", "written"]
    assert (clock.mode, clock.writes_per_step) == (PASSES, 2)

    model.active = ["counted"]
    assert (clock.mode, clock.writes_per_step) == (PASSES, None)
    clock.tick()
    assert clock.step == 1


def test_a_change_of_the_followed_set_starts_the_writes_at_zero() -> None:
    model = _Sets("written")
    clock = StepClock(wall=_Wall())
    clock.follow(model, [QUIET, WRITTEN])
    clock.wrote(5)
    assert clock.step == 2

    model.active = ["written", "quiet"]
    assert (clock.writes, clock.step, clock()) == (0, 0, PASSES_EPOCH_S)
    # The change lands before the write that follows it is counted.
    model.active = ["written"]
    clock.wrote()
    assert clock.writes == 1


def test_a_set_applied_again_starts_the_writes_at_zero(tmp_path: Path) -> None:
    _, clock = _serving(tmp_path, _Wall(), "written")
    clock.wrote(4)
    assert (clock.mode, clock.writes_per_step, clock.step) == (PASSES, 2, 2)

    activate(tmp_path / "state", "written")

    assert (clock.writes, clock.step) == (0, 0)


# -- the reads -----------------------------------------------------------------


def test_every_read_between_two_writes_is_of_one_step_whatever_passes_and_time_do(
    tmp_path: Path,
) -> None:
    wall = _Wall(T0, 0.37)
    composite, clock = _serving(tmp_path, wall, "written")
    clock.wrote(2)
    first = composite.get(MOVING)

    for _ in range(5):
        clock.tick()
        wall.t_s += 11.0
        assert composite.get(MOVING) == first
    # One write of a step that takes two leaves the step where it is.
    clock.wrote()
    assert composite.get(MOVING) == first

    clock.wrote()
    assert composite.get(MOVING) != first


def test_two_servings_read_the_same_values_at_the_same_write_count(tmp_path: Path) -> None:
    def served(root: Path, stride_s: float, ticks: int) -> list[dict[str, object]]:
        composite, clock = _serving(root, _Wall(T0 + stride_s, stride_s), "written")
        series = []
        for _ in range(6):
            for _ in range(ticks):
                clock.tick()
            series.append(composite.get(MOVING))
            clock.wrote()
        return series

    one = served(tmp_path / "one", 0.1, 0)
    other = served(tmp_path / "other", 7.3, 3)

    assert one == other
    assert one[0] == one[1] and one[1] != one[2]


def test_the_view_hands_a_scenario_its_writes_of_a_step(tmp_path: Path) -> None:
    view = SimulatorView.open(_view(tmp_path, scenarios=[WRITTEN]))

    stated = {scenario["name"]: scenario.get("writes_per_step") for scenario in view.scenarios()}
    assert stated["written"] == 2
