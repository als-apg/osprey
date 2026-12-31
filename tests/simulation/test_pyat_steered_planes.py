"""The plane a steerer acts in where the deck rolls its element.

``describe()`` reads a wiring record alone, so it states the element's own
axis: ``KickAngle`` index 0 is ``x``. A rolled element turns that kick, a
quarter turn into the other plane, and only the deck says so.
``steered_planes`` reads the deck and names the records that steer another
plane than ``describe()`` states.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import at
import numpy as np
import pytest

from osprey.simulation.engines import pyat as engine

QUARTER = math.pi / 2
KICK = 1.0e-6

#: What a quarter turn makes of the two coils of the bend ``B``.
SWAPPED = {"B:0": "y", "B:1": "x"}


def _bend(name: str, roll: float) -> Any:
    bend = at.Dipole(name, 1.0, 0.1, KickAngle=[0.0, 0.0])
    if roll:
        at.tilt_elem(bend, roll)
    return bend


def _corrector(name: str, roll: float) -> Any:
    corrector = at.Corrector(name, 0.1, [0.0, 0.0])
    if roll:
        at.tilt_elem(corrector, roll)
    return corrector


def _deck(tmp_path: Path, *elements: Any) -> Path:
    lattice = at.Lattice([*elements, at.Drift("D", 2.0)], energy=2e9, periodicity=1)
    path = tmp_path / "line.json"
    at.save_lattice(lattice, str(path))
    return path


def _trim(element: str, index: int, *, side: str = "inputs", **block: Any) -> dict[str, Any]:
    name = f"{element}:{index}"
    return {
        "id": name,
        side: [{"address": name}],
        "element": element,
        "engine": {"attribute": "KickAngle", "index": index, **block},
    }


def _moved(deck: Path, element: str, index: int) -> str:
    """The plane the beam leaves in when the deck's ``element`` kicks along ``index``."""
    lattice = at.load_lattice(str(deck))
    (kicked,) = [e for e in lattice if e.FamName == element]

    def leaves(kick: float) -> np.ndarray:
        angle = np.zeros(2)
        angle[index] = kick
        kicked.KickAngle = angle
        particle = np.zeros((6, 1), order="F")
        lattice.track(particle, in_place=True)
        return particle[[1, 3], 0].copy()

    horizontal, vertical = np.abs(leaves(KICK) - leaves(0.0))
    return "x" if horizontal > vertical else "y"


@pytest.mark.parametrize("make", [_bend, _corrector])
@pytest.mark.parametrize("roll", [QUARTER, -QUARTER])
@pytest.mark.parametrize(("index", "plane"), [(0, "y"), (1, "x")])
def test_a_quarter_turn_swaps_the_plane_a_steerer_acts_in(
    tmp_path: Path, make: Callable[[str, float], Any], roll: float, index: int, plane: str
) -> None:
    deck = _deck(tmp_path, make("B", roll))

    assert engine.steered_planes(deck, [_trim("B", index)]) == {f"B:{index}": plane}
    assert _moved(deck, "B", index) == plane


@pytest.mark.parametrize("roll", [0.0, 1.0e-3, -0.02, math.radians(30), math.pi])
@pytest.mark.parametrize("index", [0, 1])
def test_a_steerer_that_mostly_keeps_its_plane_is_not_named(
    tmp_path: Path, roll: float, index: int
) -> None:
    deck = _deck(tmp_path, _bend("B", roll))

    assert engine.steered_planes(deck, [_trim("B", index)]) == {}
    assert _moved(deck, "B", index) == "xy"[index]


def test_a_steerer_turned_past_an_eighth_of_a_turn_acts_mostly_in_the_other_plane(
    tmp_path: Path,
) -> None:
    deck = _deck(tmp_path, _corrector("C", math.radians(60)))

    assert engine.steered_planes(deck, [_trim("C", 0)]) == {"C:0": "y"}


@pytest.mark.parametrize("make", [_bend, _corrector])
def test_a_steerer_halfway_between_the_planes_has_none(
    tmp_path: Path, make: Callable[[str, float], Any]
) -> None:
    deck = _deck(tmp_path, make("C", QUARTER / 2))

    assert engine.steered_planes(deck, [_trim("C", 0), _trim("C", 1)]) == {"C:0": None, "C:1": None}


@pytest.mark.parametrize(
    ("degrees", "named"),
    [(44.5, {}), (44.8, {"C:0": None}), (45.2, {"C:0": None}), (45.5, {"C:0": "y"})],
)
def test_only_a_kick_split_within_one_percent_has_no_plane(
    tmp_path: Path, degrees: float, named: dict[str, str | None]
) -> None:
    deck = _deck(tmp_path, _corrector("C", math.radians(degrees)))

    assert engine.steered_planes(deck, [_trim("C", 0)]) == named


@pytest.mark.parametrize("angle", [0.1, 1.0, QUARTER])
@pytest.mark.parametrize(
    ("degrees", "named"), [(44.5, {}), (45.0, {"B:0": None, "B:1": None}), (45.5, SWAPPED)]
)
def test_a_bend_that_bends_out_of_the_plane_changes_both_coils_at_an_eighth_of_a_turn(
    tmp_path: Path, angle: float, degrees: float, named: dict[str, str | None]
) -> None:
    """The deck rolls the bend with its reference frame, whatever its strength."""
    bend = at.Dipole("B", 1.0, angle, KickAngle=[0.0, 0.0])
    at.transform_elem(bend, tilt_frame=math.radians(degrees))
    deck = _deck(tmp_path, bend)

    assert engine.steered_planes(deck, [_trim("B", 0), _trim("B", 1)]) == named
    if degrees != 45.0:
        assert [_moved(deck, "B", index) for index in (0, 1)] == (
            ["y", "x"] if named else ["x", "y"]
        )


@pytest.mark.parametrize(("degrees", "named"), [(45.0, {}), (46.3, {"B:1": "x"}), (47.5, SWAPPED)])
def test_the_coils_of_a_bend_rolled_as_an_error_change_later_and_apart(
    tmp_path: Path, degrees: float, named: dict[str, str]
) -> None:
    """The frame stays level, so the exit rotation carries the bend's own angle too."""
    bend = at.Dipole("B", 1.0, 0.5, KickAngle=[0.0, 0.0])
    at.transform_elem(bend, tilt=math.radians(degrees))
    deck = _deck(tmp_path, bend)

    assert engine.steered_planes(deck, [_trim("B", 0), _trim("B", 1)]) == named


@pytest.mark.parametrize(("kept", "plane"), [("R1", "x"), ("R2", "y")])
def test_the_rotation_at_the_exit_is_the_one_that_turns_a_kick(
    tmp_path: Path, kept: str, plane: str
) -> None:
    """The beam meets the kick after the entrance rotation and before the exit one."""
    corrector = _corrector("C", 0.0)
    setattr(corrector, kept, getattr(_corrector("ROLLED", QUARTER), kept))
    deck = _deck(tmp_path, corrector)

    assert engine.steered_planes(deck, [_trim("C", 0)]) == ({} if plane == "x" else {"C:0": plane})
    assert _moved(deck, "C", 0) == plane


def test_a_readback_of_the_kick_follows_the_roll_too(tmp_path: Path) -> None:
    deck = _deck(tmp_path, _bend("B", QUARTER))

    assert engine.steered_planes(deck, [_trim("B", 0, side="reads")]) == {"B:0": "y"}


def test_a_kick_over_several_elements_is_judged_as_one(tmp_path: Path) -> None:
    """The heavier part decides; opposite kicks and opposite rolls do not cancel."""
    deck = _deck(tmp_path, _bend("B1", QUARTER), _bend("B2", -QUARTER), _bend("B3", 0.0))

    def sliced(name: str, *slices: tuple[str, float]) -> dict[str, Any]:
        return {
            "id": name,
            "inputs": [{"address": name}],
            "slices": [{"element": element, "weight": weight} for element, weight in slices],
            "engine": {"attribute": "KickAngle", "index": 0},
        }

    wiring = [
        sliced("ROLLED", ("B1", 0.5), ("B2", 0.5)),
        sliced("MOSTLY_ROLLED", ("B1", 1.0), ("B3", -0.2)),
        sliced("MOSTLY_FLAT", ("B1", 0.2), ("B3", 1.0)),
    ]
    assert engine.steered_planes(deck, wiring) == {"ROLLED": "y", "MOSTLY_ROLLED": "y"}


@pytest.mark.parametrize("roll", [0.0, QUARTER])
def test_a_kick_whose_every_weight_is_zero_keeps_its_own_plane(tmp_path: Path, roll: float) -> None:
    """It moves the beam in neither plane, which is no even split between the two."""
    deck = _deck(tmp_path, _bend("B", roll))
    record = {
        "id": "Z",
        "inputs": [{"address": "Z"}],
        "slices": [{"element": "B", "weight": 0.0}],
        "engine": {"attribute": "KickAngle", "index": 0},
    }

    assert engine.steered_planes(deck, [record]) == {}


def test_only_a_kick_is_turned(tmp_path: Path) -> None:
    """A strength steers no plane, and a monitor's reading is no kick."""
    deck = _deck(tmp_path, _bend("B", QUARTER), at.Monitor("M"))
    wiring = [
        {
            "id": "B:K",
            "inputs": [{"address": "B:K"}],
            "element": "B",
            "engine": {"attribute": "PolynomB", "index": 1},
        },
        {
            "id": "M:X",
            "reads": [{"address": "M:X"}],
            "element": "M",
            "engine": {"attribute": "orbit", "index": 0},
        },
        {"id": "Q", "reads": [{"address": "Q"}], "engine": {"attribute": "tune", "index": 0}},
    ]

    assert engine.steered_planes(deck, wiring) == {}


def test_describe_still_states_the_elements_own_axis() -> None:
    assert engine.describe({**_trim("B", 0), "direction": "write"})["plane"] == "x"
