"""The step clock: counted ticks, selected by a simulated model's active scenarios.

On the ``wall`` clock the step clock reads the wall clock. A scenario that
states ``clock: passes`` selects the counted ticks instead while it is active:
the clock follows the model's active set, at start and as sets are applied at
run time, and counts from zero at every change of it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from osprey.services.virtual_accelerator.serving.step_clock import (
    CLOCKS,
    PASSES,
    PASSES_EPOCH_S,
    WALL,
    StepClock,
    clock_of,
)
from osprey_connectors.simulation import series
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.view import SimulatorView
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
    """A composite over the test view and the step clock that follows it, started in ``start``."""
    state = root / "state"
    if start:
        activate(state, *start)
    view = SimulatorView.open(_view(root, scenarios=[COUNTED, QUIET]))
    step_clock = StepClock(step_s=step_s, wall=wall)
    composite = Composite(view, state_dir=state, clock=wall, read_clock=step_clock)
    step_clock.follow(composite, view.scenarios(), state_dir=state)
    return composite, step_clock


class _Sets:
    """A model that serves the active set it is handed."""

    def __init__(self, *names: str) -> None:
        self.active = list(names)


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


# -- following a model ---------------------------------------------------------


def test_a_clock_that_follows_a_model_selects_from_its_active_set() -> None:
    model = _Sets("quiet")
    clock = StepClock(wall=_Wall())
    clock.follow(model, [COUNTED, QUIET])
    assert clock.mode == WALL

    model.active = ["quiet", "counted"]
    assert (clock.mode, clock.passes) == (PASSES, 0)
    clock.tick()
    assert clock() == PASSES_EPOCH_S + 1.0

    model.active = ["quiet"]
    assert clock.mode == WALL


def test_a_followed_set_that_stays_keeps_the_count() -> None:
    model = _Sets("counted")
    clock = StepClock(wall=_Wall())
    clock.follow(model, [COUNTED])

    for _ in range(3):
        clock.tick()

    assert (clock.mode, clock.passes) == (PASSES, 3)
    assert clock.stamp(7.0) == PASSES_EPOCH_S + 3.0


def test_a_change_of_the_followed_set_lands_before_the_tick() -> None:
    model = _Sets("counted")
    clock = StepClock(wall=_Wall())
    clock.follow(model, [COUNTED, QUIET])
    clock.tick()
    clock.tick()

    model.active = ["counted", "quiet"]
    clock.tick()

    assert clock.passes == 1


def test_a_stamp_is_the_instant_handed_in_on_the_wall_clock() -> None:
    clock = StepClock(wall=_Wall())
    clock.tick()

    assert clock.stamp(7.0) == 7.0


# -- following a composite -----------------------------------------------------


def test_a_composite_started_in_a_passes_scenario_is_followed_from_the_start(
    tmp_path: Path,
) -> None:
    _, clock = _serving(tmp_path, _Wall(), start=("counted",))

    assert (clock.mode, clock.passes) == (PASSES, 0)


def test_a_scenario_with_the_passes_clock_applied_at_runtime_switches_and_resets(
    tmp_path: Path,
) -> None:
    _, clock = _serving(tmp_path, _Wall())
    for _ in range(3):
        clock.tick()
    assert (clock.mode, clock.passes) == (WALL, 3)

    activate(tmp_path / "state", "counted")
    assert (clock.mode, clock.passes) == (PASSES, 0)
    clock.tick()
    assert clock() == PASSES_EPOCH_S + 1.0

    # Applying the set again, as a unit reset does, counts from zero again.
    activate(tmp_path / "state", "counted")
    assert clock.passes == 0
    assert clock() == PASSES_EPOCH_S

    # A set without it serves the wall clock again.
    activate(tmp_path / "state", "quiet")
    assert clock.mode == WALL


def test_the_tick_after_a_set_applied_at_runtime_counts_one(tmp_path: Path) -> None:
    _, clock = _serving(tmp_path, _Wall())
    clock.tick()
    clock.tick()

    activate(tmp_path / "state", "counted")
    clock.tick()

    assert (clock.mode, clock.passes) == (PASSES, 1)


def test_a_set_with_one_passes_scenario_among_others_selects_passes(tmp_path: Path) -> None:
    _, clock = _serving(tmp_path, _Wall(T0, 0.5), start=("quiet", "counted"))

    assert clock.mode == PASSES


def test_a_write_on_the_passes_clock_keeps_the_wall_instant(tmp_path: Path) -> None:
    wall = _Wall(T0, 0.0)
    composite, clock = _serving(tmp_path, wall, start=("counted",))
    clock.tick()
    wall.t_s = T0 + 42.0

    assert composite.write({"T:SP": 6.0}) == T0 + 42.0
    assert clock() == PASSES_EPOCH_S + 1.0


# -- the view ------------------------------------------------------------------


def test_the_view_hands_a_scenario_its_clock(tmp_path: Path) -> None:
    view = SimulatorView.open(_view(tmp_path, scenarios=[COUNTED]))
    scenarios = {scenario["name"]: scenario for scenario in view.scenarios()}

    assert scenarios["counted"].get("clock") == PASSES
    assert "clock" not in scenarios["nominal"]
