"""The step clock: reads taken at counted ticks, selected by the active scenarios.

A composite takes the keyed motion of a read at its step clock's instant. On
the ``wall`` clock that is the wall clock, as it always was; a scenario that
states ``clock: passes`` selects the counted ticks instead, so every read
between two ticks reads the same instant however a client times its reads,
and two servings that start alike serve the same series.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from osprey_connectors.simulation import series
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.step_clock import (
    CLOCKS,
    PASSES,
    PASSES_EPOCH_S,
    WALL,
    StepClock,
    clock_of,
)
from osprey_connectors.simulation.view import SimulatorView, ViewSchemaError
from tests.connectors._view_records import activate
from tests.connectors.test_composite import _stub_engine, _view

__all__ = ["_stub_engine"]

T0 = 1_760_000_000.0
#: The scenario that selects the passes clock.
COUNTED = {"name": "counted", "clock": PASSES}
#: A scenario that selects nothing: the wall clock serves.
QUIET = {"name": "quiet", "noise": {"T:NOISY": {"absolute": 0.5}}}
#: Moving readings: a physics readback with noise, a monitor with drift, a
#: texture reading with noise.
MOVING = ["M:RB", "M:BPM:X", "T:NOISY"]


class _Wall:
    """A wall clock that moves on by ``stride_s`` at every reading."""

    def __init__(self, t_s: float = T0, stride_s: float = 0.0) -> None:
        self.t_s = t_s
        self.stride_s = stride_s

    def __call__(self) -> float:
        self.t_s += self.stride_s
        return self.t_s


def _noise(address: str, t_s: float) -> float:
    key = series.channel_key_bytes(address)
    return float(series.keyed_normals(key, np.array([round(t_s * 1000)]))[0])


def _serving(
    root: Path, wall: _Wall, *, start: tuple[str, ...] = (), step_s: float = 1.0
) -> tuple[Composite, StepClock]:
    """A composite over the test view sharing a step clock, started in ``start``."""
    state = root / "state"
    if start:
        activate(state, *start)
    step_clock = StepClock(step_s=step_s, wall=wall)
    composite = Composite(
        _view(root, scenarios=[COUNTED, QUIET]),
        state_dir=state,
        clock=wall,
        step_clock=step_clock,
    )
    return composite, step_clock


# -- the clock -----------------------------------------------------------------


def test_the_wall_clock_reads_the_wall_and_ignores_ticks() -> None:
    wall = _Wall()
    clock = StepClock(wall=wall)
    clock.tick()

    assert clock.mode == WALL
    assert clock() == T0
    wall.t_s = T0 + 7.25
    assert clock() == T0 + 7.25
    assert clock.passes == 1


def test_the_passes_clock_reads_its_ticks_from_a_fixed_epoch() -> None:
    clock = StepClock(step_s=0.5, wall=_Wall())
    clock.select(PASSES)

    assert clock() == PASSES_EPOCH_S
    clock.tick()
    clock.tick()
    assert clock() == PASSES_EPOCH_S + 1.0
    assert clock.passes == 2


def test_selecting_a_clock_starts_the_count_at_zero() -> None:
    clock = StepClock(wall=_Wall())
    clock.select(PASSES)
    clock.tick()
    clock.select(PASSES)

    assert clock.passes == 0
    assert clock() == PASSES_EPOCH_S


@pytest.mark.parametrize("mode", ["", "pass", "Wall", None])
def test_a_clock_that_is_none_of_the_clocks_is_refused(mode: object) -> None:
    with pytest.raises(ValueError, match="the clock is"):
        StepClock().select(mode)  # type: ignore[arg-type]


@pytest.mark.parametrize("step_s", [0, -1.0, True, "1"])
def test_a_step_that_is_not_a_positive_number_is_refused(step_s: object) -> None:
    with pytest.raises(ValueError, match="the step must be"):
        StepClock(step_s=step_s)  # type: ignore[arg-type]


def test_a_set_selects_passes_when_one_scenario_states_it() -> None:
    assert CLOCKS == (WALL, PASSES)
    assert clock_of([]) == WALL
    assert clock_of([{"name": "a"}, {"name": "b", "clock": WALL}]) == WALL
    assert clock_of([{"name": "a"}, {"name": "b", "clock": PASSES}]) == PASSES


# -- two servings --------------------------------------------------------------


def test_two_servings_with_one_start_read_by_clients_timed_differently_read_one_series(
    tmp_path: Path,
) -> None:
    first, first_clock = _serving(tmp_path / "a", _Wall(T0, 0.13), start=("counted",))
    second, second_clock = _serving(tmp_path / "b", _Wall(T0 + 3_600.0, 0.71), start=("counted",))

    first_series: list[dict[str, object]] = []
    second_series: list[dict[str, object]] = []
    for _ in range(6):
        first_clock.tick()
        second_clock.tick()
        first_series.append(first.get(MOVING))
        # The second client reads three times between two ticks, each at a
        # later wall instant, and reads the same values each time.
        reads = [second.get(MOVING) for _ in range(3)]
        assert reads[0] == reads[1] == reads[2]
        second_series.append(reads[-1])

    assert first_series == second_series
    # The series moves: one tick is one step of the motion.
    assert len({tuple(values.values()) for values in first_series}) == len(first_series)
    assert first_clock.passes == second_clock.passes == 6


def test_a_read_on_the_passes_clock_takes_its_motion_at_the_counted_instant(
    tmp_path: Path,
) -> None:
    composite, clock = _serving(tmp_path, _Wall(T0, 0.37), start=("counted",))
    clock.tick()
    clock.tick()
    instant = PASSES_EPOCH_S + 2.0

    values = composite.get(["M:RB", "T:NOISY"])

    assert values["M:RB"] == pytest.approx(4.0 + 0.1 * _noise("M:RB", instant))
    assert values["T:NOISY"] == pytest.approx(10.0 + 0.5 * _noise("T:NOISY", instant))


def test_a_write_on_the_passes_clock_keeps_the_wall_instant(tmp_path: Path) -> None:
    wall = _Wall(T0, 0.0)
    composite, clock = _serving(tmp_path, wall, start=("counted",))
    clock.tick()
    wall.t_s = T0 + 42.0

    assert composite.write({"T:SP": 6.0}) == T0 + 42.0
    assert clock() == PASSES_EPOCH_S + 1.0


# -- runtime selection ---------------------------------------------------------


def test_a_scenario_with_the_passes_clock_applied_at_runtime_switches_and_resets(
    tmp_path: Path,
) -> None:
    wall = _Wall(T0, 0.0)
    composite, clock = _serving(tmp_path, wall)
    for _ in range(3):
        clock.tick()
    assert clock.mode == WALL
    assert composite.get("M:RB") == pytest.approx(4.0 + 0.1 * _noise("M:RB", T0))

    activate(tmp_path / "state", "counted")
    assert composite.get("M:RB") == pytest.approx(4.0 + 0.1 * _noise("M:RB", PASSES_EPOCH_S))
    assert (clock.mode, clock.passes) == (PASSES, 0)

    clock.tick()
    expected = 4.0 + 0.1 * _noise("M:RB", PASSES_EPOCH_S + 1.0)
    assert composite.get("M:RB") == pytest.approx(expected)

    # Applying the set again, as a unit reset does, counts from zero again.
    activate(tmp_path / "state", "counted")
    assert composite.get("M:RB") == pytest.approx(4.0 + 0.1 * _noise("M:RB", PASSES_EPOCH_S))
    assert clock.passes == 0

    # A set without it serves the wall clock again.
    activate(tmp_path / "state", "quiet")
    wall.t_s = T0 + 9.0
    assert composite.get("M:RB") == pytest.approx(4.0 + 0.1 * _noise("M:RB", T0 + 9.0))
    assert clock.mode == WALL


def test_a_set_with_one_passes_scenario_among_others_selects_passes(tmp_path: Path) -> None:
    composite, clock = _serving(tmp_path, _Wall(T0, 0.5), start=("quiet", "counted"))

    composite.get("T:NOISY")
    assert clock.mode == PASSES


# -- the wall clock as before --------------------------------------------------


def test_the_wall_clock_reads_as_before_whatever_the_ticks(tmp_path: Path) -> None:
    wall = _Wall(T0, 0.0)
    composite, clock = _serving(tmp_path, wall)

    for offset in (0.0, 0.25, 1.5):
        wall.t_s = T0 + offset
        clock.tick()
        values = composite.get(["M:RB", "T:NOISY"])
        assert values["M:RB"] == pytest.approx(4.0 + 0.1 * _noise("M:RB", T0 + offset))
        assert values["T:NOISY"] == pytest.approx(10.0 + 0.5 * _noise("T:NOISY", T0 + offset))


def test_a_composite_without_a_step_clock_reads_the_wall_as_before(tmp_path: Path) -> None:
    composite = Composite(
        _view(tmp_path, scenarios=[COUNTED]), state_dir=tmp_path / "state", clock=lambda: T0
    )

    assert composite.get("M:RB") == pytest.approx(4.0 + 0.1 * _noise("M:RB", T0))


# -- the view ------------------------------------------------------------------


def test_a_view_whose_scenario_states_another_clock_is_refused(tmp_path: Path) -> None:
    view = _view(tmp_path, scenarios=[{"name": "odd", "clock": "ticks"}])

    with pytest.raises(ViewSchemaError, match="`clock` as 'ticks'"):
        SimulatorView.open(view).scenarios()


def test_the_view_hands_a_scenario_its_clock(tmp_path: Path) -> None:
    view = SimulatorView.open(_view(tmp_path, scenarios=[COUNTED]))
    scenarios = {scenario["name"]: scenario for scenario in view.scenarios()}

    assert scenarios["counted"].get("clock") == PASSES
    assert "clock" not in scenarios["nominal"]
