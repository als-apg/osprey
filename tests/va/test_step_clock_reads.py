"""A composite's reads follow the step clock; without one they read as they always did.

A composite built with the step clock as its read clock takes the keyed motion
of a read at the clock's instant. On the ``wall`` clock that is the wall
clock; while a scenario that states ``clock: passes`` is active it is the
counted ticks, so every read between two ticks reads the same instant however
a client times its reads, and two servings that start alike serve the same
series. A composite built without a read clock reads its one clock once per
read, as before the argument existed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.services.virtual_accelerator.serving.step_clock import PASSES, PASSES_EPOCH_S, WALL
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.texture import TextureModel
from osprey_connectors.simulation.view import BEHAVIOURS_FILE, VARIABLES_FILE, SimulatorView
from tests.connectors._view_records import activate
from tests.connectors.test_composite import _stub_engine, _view
from tests.va.test_step_clock import COUNTED, MOVING, QUIET, T0, _noise, _serving, _Wall

__all__ = ["_stub_engine"]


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


# -- runtime selection ---------------------------------------------------------


def test_a_scenario_with_the_passes_clock_applied_at_runtime_switches_the_reads_and_resets(
    tmp_path: Path,
) -> None:
    wall = _Wall(T0, 0.0)
    composite, clock = _serving(tmp_path, wall)
    for _ in range(3):
        clock.tick()
    assert clock.mode == WALL
    assert composite.get("M:RB") == pytest.approx(4.0 + 0.1 * _noise("M:RB", T0))

    # The read that takes the change up is the first one on the new clock.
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


def test_a_set_with_one_passes_scenario_among_others_selects_passes_for_the_reads(
    tmp_path: Path,
) -> None:
    composite, clock = _serving(tmp_path, _Wall(T0, 0.5), start=("quiet", "counted"))
    clock.tick()

    reads = [composite.get(MOVING) for _ in range(3)]

    assert clock.mode == PASSES
    assert reads[0] == reads[1] == reads[2]
    assert reads[0]["M:RB"] == pytest.approx(4.0 + 0.1 * _noise("M:RB", PASSES_EPOCH_S + 1.0))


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


# -- no read clock -------------------------------------------------------------


class _Counted:
    """A clock that counts its readings and moves on by a stride at each."""

    def __init__(self, stride_s: float) -> None:
        self.readings = 0
        self.stride_s = stride_s

    def __call__(self) -> float:
        self.readings += 1
        return T0 + self.readings * self.stride_s


def test_a_composite_without_a_read_clock_reads_as_it_did_before_the_argument(
    tmp_path: Path,
) -> None:
    clock = _Counted(0.25)
    composite = Composite(
        _view(tmp_path, scenarios=[COUNTED, QUIET]), state_dir=tmp_path / "state", clock=clock
    )
    composite.get(MOVING)
    settled = clock.readings

    values = composite.get(["M:RB", "T:NOISY"])

    # Two readings of the one clock serve a read, as they did: the composite's,
    # which advances the children and times the physics readback's motion, and
    # the texture's own.
    assert clock.readings == settled + 2
    physics, texture = T0 + (settled + 1) * 0.25, T0 + (settled + 2) * 0.25
    assert values["M:RB"] == pytest.approx(4.0 + 0.1 * _noise("M:RB", physics))
    assert values["T:NOISY"] == pytest.approx(10.0 + 0.5 * _noise("T:NOISY", texture))


def test_a_composite_without_a_read_clock_ignores_a_scenarios_clock(tmp_path: Path) -> None:
    activate(tmp_path / "state", "counted")
    composite = Composite(
        _view(tmp_path, scenarios=[COUNTED]), state_dir=tmp_path / "state", clock=lambda: T0
    )

    assert "counted" in composite.active
    assert composite.get("M:RB") == pytest.approx(4.0 + 0.1 * _noise("M:RB", T0))


def test_a_texture_without_a_motion_clock_reads_its_one_clock_once_per_read(
    tmp_path: Path,
) -> None:
    view = SimulatorView.open(_view(tmp_path))
    clock = _Counted(0.25)
    texture = TextureModel(
        view.document(VARIABLES_FILE), view.document(BEHAVIOURS_FILE), clock=clock
    )
    texture.get(["T:NOISY"])
    settled = clock.readings

    value = texture.get(["T:NOISY"])["T:NOISY"]

    assert clock.readings == settled + 1
    assert value == pytest.approx(10.0 + 0.5 * _noise("T:NOISY", T0 + clock.readings * 0.25))
