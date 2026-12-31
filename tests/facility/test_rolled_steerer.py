"""A steerer on a rolled element, from the deck to the groups and the pyAML view.

A trim coil on a bend rolled a quarter turn kicks along the bend's own
horizontal axis, which stands upright, so it steers the vertical plane. The
build writes that plane onto the wiring record, and every reader of the record
follows: the trim is a member of the ``vcor`` role and of no ``hcor`` one. The
pyAML view still steps the coefficient of the element's own axis, since the
view's lattice keeps the roll.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import at
import numpy as np
import pytest
import yaml

from osprey.apps.sdk.testing import calibrated_setting, measured_sr_deck, model
from osprey.facility.views.pyaml import CONFIGURATION_FILE, view_names
from osprey_facility.build import build_facility_with_warnings
from osprey_facility.errors import FacilityBuildError
from osprey_facility.measurement_groups import measurement_groups
from osprey_facility.records import FacilityRecords
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._pyaml_trees import (
    measured_tree,
    view_inputs,
    with_correctors,
    with_rf,
    write_view,
)
from tests.facility._synthetic_trees import Deck

#: A corrector step small enough to stay linear, in rad.
KICK = 1.0e-5


def _deck_with_a_trimmed_bend(roll: float) -> Deck:
    """SR's deck with TB after SCOR: a weak bend holding a trim, rolled by ``roll``."""

    def elements(lattice_module: Any) -> list[Any]:
        found = measured_sr_deck().elements(lattice_module)
        (after,) = [i + 1 for i, element in enumerate(found) if element.FamName == "SCOR"]
        bend = lattice_module.Dipole("TB", 0.2, 1.0e-6, KickAngle=[0.0, 0.0])
        if roll:
            lattice_module.tilt_elem(bend, roll)
        return [*found[:after], bend, *found[after:]]

    return Deck(elements)


def _tree(roll: float) -> dict[str, Any]:
    """SR measured, with the trim TRIM:SP of TB in the groups of both corrector roles."""
    tree = with_correctors(with_rf(measured_tree()))
    tree["simulation/measurement/SR.yaml"] |= {"kinds": ["orm"], "corrector_delta": 1.0e-5}
    tree["simulation/decks/sr.json"] = _deck_with_a_trimmed_bend(roll)
    tree["records/devices.yaml"].append({"id": "SR/TRIM", "class": "Corrector"})
    tree["records/channels.yaml"] += [
        {
            "id": "TRIM:SP",
            "role": "setpoint",
            "pair": "TRIM:RB",
            "unit": "A",
            "on": {"device": "SR/TRIM"},
        },
        {"id": "TRIM:RB", "unit": "A", "on": {"device": "SR/TRIM"}},
    ]
    for group in tree["records/groups.yaml"]:
        if group["id"] in ("SR/HCM", "SR/VCM"):
            group["members"].append("SR/TRIM")
    model(tree, "SR")["wiring"].append(
        calibrated_setting("TRIM:SP", "KickAngle", 0, element="TB")
        | {"reads": [{"address": "TRIM:RB"}]}
    )
    return tree


def _trim_record(records: FacilityRecords) -> dict[str, Any]:
    (found,) = [
        record
        for record in records.require("model", "SR")["wiring"]
        if [entry["address"] for entry in record.get("inputs", ())] == ["TRIM:SP"]
    ]
    return found


@pytest.mark.parametrize(
    ("roll", "plane", "role"),
    [
        (0.0, "x", "hcor"),
        (0.01, "x", "hcor"),
        (math.pi / 2, "y", "vcor"),
        (-math.pi / 2, "y", "vcor"),
    ],
)
def test_the_trim_is_in_the_corrector_role_of_the_plane_it_steers(
    tmp_path: Path, roll: float, plane: str, role: str
) -> None:
    records = view_inputs(tmp_path, _tree(roll)).records

    assert _trim_record(records)["plane"] == plane
    members = measurement_groups(records, "SR")
    assert [name for name in ("hcor", "vcor") if "TRIM:SP" in members[name]] == [role]


def test_a_trim_between_the_planes_is_in_neither_role(tmp_path: Path) -> None:
    records = view_inputs(tmp_path, _tree(math.pi / 4)).records

    assert _trim_record(records)["plane"] is None
    members = measurement_groups(records, "SR")
    assert "TRIM:SP" not in members["hcor"] + members["vcor"]


def test_a_plane_the_schema_does_not_state_names_the_function_that_gave_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.simulation.engines import pyat

    monkeypatch.setattr(
        pyat, "steered_planes", lambda deck, wiring: {str(r["id"]): "z" for r in wiring}
    )
    with pytest.raises(FacilityBuildError, match=r"make the engine's steered_planes\(\) give "):
        view_inputs(tmp_path, _tree(0.0))


def _warnings(root: Path, tree: dict[str, Any]) -> list[str]:
    facility = view_inputs(root, tree).facility_dir
    _, warnings = build_facility_with_warnings(
        facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS
    )
    return [warning.line for warning in warnings]


def _drop(tree: dict[str, Any], group_id: str, device: str) -> dict[str, Any]:
    """``tree`` with a device taken out of one group."""
    (group,) = [group for group in tree["records/groups.yaml"] if group["id"] == group_id]
    group["members"].remove(device)
    return tree


def test_the_build_names_a_steerer_between_the_planes(tmp_path: Path) -> None:
    assert _warnings(tmp_path, _tree(math.pi / 4)) == [
        "facility: steerer-left-out: device SR/TRIM — setpoint TRIM:SP is in no corrector role "
        "of model SR: the deck rolls its element, and it steers no one plane; fix: correct the "
        "element's roll in the deck, or take SR/TRIM out of groups SR/HCM, SR/VCM"
    ]


def test_the_build_names_a_steerer_the_groups_of_the_other_plane_alone_hold(
    tmp_path: Path,
) -> None:
    assert _warnings(tmp_path, _drop(_tree(math.pi / 2), "SR/VCM", "SR/TRIM")) == [
        "facility: steerer-left-out: device SR/TRIM — setpoint TRIM:SP is in no corrector role "
        "of model SR: the deck rolls its element, and it steers the y plane; fix: name a group "
        "that holds SR/TRIM as `groups.vcor`, or take SR/TRIM out of group SR/HCM"
    ]


@pytest.mark.parametrize("roll", [0.0, 0.01, math.radians(30), math.pi / 2])
def test_the_build_is_silent_on_a_steerer_in_a_corrector_role(tmp_path: Path, roll: float) -> None:
    assert _warnings(tmp_path, _tree(roll)) == []


def _with_a_rolled_combined_corrector(tree: dict[str, Any], roll: float) -> dict[str, Any]:
    """``tree`` with SCOR, the corrector steered in both planes, rolled too."""
    deck = tree["simulation/decks/sr.json"]

    def elements(lattice_module: Any) -> list[Any]:
        found = deck.elements(lattice_module)
        for element in found:
            if element.FamName == "SCOR":
                lattice_module.tilt_elem(element, roll)
        return found

    tree["simulation/decks/sr.json"] = Deck(elements)
    return tree


def test_the_build_is_silent_on_a_rolled_combined_corrector_used_in_one_plane(
    tmp_path: Path,
) -> None:
    """The vertical group holds the coil that steers y; the other coil is left out on purpose."""
    tree = _drop(_with_a_rolled_combined_corrector(_tree(0.0), math.pi / 2), "SR/HCM", "SR/COR1")

    records = view_inputs(tmp_path / "roles", tree).records
    assert measurement_groups(records, "SR")["vcor"] == ["SCOR:H:SP"]
    assert _warnings(tmp_path, tree) == []


def test_the_build_names_both_coils_of_a_combined_corrector_between_the_planes(
    tmp_path: Path,
) -> None:
    tree = _with_a_rolled_combined_corrector(_tree(0.0), math.pi / 4)
    # A level steerer of the vertical plane keeps that role from being empty.
    tree["records/channels.yaml"].append(
        {"id": "TRIM:V:SP", "role": "setpoint", "unit": "A", "on": {"device": "SR/TRIM"}}
    )
    model(tree, "SR")["wiring"].append(
        calibrated_setting("TRIM:V:SP", "KickAngle", 1, element="TB")
    )

    lines = _warnings(tmp_path, tree)

    assert [line.split(" is in no ")[0] for line in lines] == [
        "facility: steerer-left-out: device SR/COR1 — setpoint SCOR:H:SP",
        "facility: steerer-left-out: device SR/COR1 — setpoint SCOR:V:SP",
    ]


def _with_the_trim_on_the_combined_corrector(roll: float) -> dict[str, Any]:
    """The trim's channels on SR/COR1, the device of the level SCOR, in both groups."""
    tree = _tree(roll)
    for channel in tree["records/channels.yaml"]:
        if channel["id"] in ("TRIM:SP", "TRIM:RB"):
            channel["on"] = {"device": "SR/COR1"}
    for group in ("SR/HCM", "SR/VCM"):
        _drop(tree, group, "SR/TRIM")
    return tree


def test_the_build_names_a_steerer_between_the_planes_beside_another_magnet_s_coils(
    tmp_path: Path,
) -> None:
    """Both coils of SCOR are in their roles; the trim, on another element, is in none."""
    assert _warnings(tmp_path, _with_the_trim_on_the_combined_corrector(math.pi / 4)) == [
        "facility: steerer-left-out: device SR/COR1 — setpoint TRIM:SP is in no corrector role "
        "of model SR: the deck rolls its element, and it steers no one plane; fix: correct the "
        "element's roll in the deck, or put TRIM:SP on a device of its own outside "
        "groups SR/HCM, SR/VCM"
    ]


def test_the_build_names_a_steerer_of_the_other_plane_beside_another_magnet_s_coil(
    tmp_path: Path,
) -> None:
    """SR/COR1 is in the horizontal group alone, where SCOR's own coil is in the role."""
    tree = _drop(_with_the_trim_on_the_combined_corrector(math.pi / 2), "SR/VCM", "SR/COR1")
    # A level steerer of the vertical plane keeps that role from being empty.
    deck = tree["simulation/decks/sr.json"]
    tree["simulation/decks/sr.json"] = Deck(
        lambda lattice_module: [
            *(found := deck.elements(lattice_module))[:1],
            lattice_module.Corrector("COR9", 0.0, [0.0, 0.0]),
            *found[1:],
        ]
    )
    tree["records/channels.yaml"].append(
        {"id": "COR9:SP", "role": "setpoint", "unit": "A", "on": {"device": "SR/TRIM"}}
    )
    model(tree, "SR")["wiring"].append(
        calibrated_setting("COR9:SP", "KickAngle", 1, element="COR9")
    )
    (vertical,) = [group for group in tree["records/groups.yaml"] if group["id"] == "SR/VCM"]
    vertical["members"].append("SR/TRIM")

    assert _warnings(tmp_path, tree) == [
        "facility: steerer-left-out: device SR/COR1 — setpoint TRIM:SP is in no corrector role "
        "of model SR: the deck rolls its element, and it steers the y plane; fix: name a group "
        "that holds SR/COR1 as `groups.vcor`, or put TRIM:SP on a device of its own "
        "outside group SR/HCM"
    ]


@pytest.mark.parametrize("roll", [0.0, math.pi / 2])
def test_the_build_is_silent_on_a_trim_in_a_role_beside_another_magnet_s_coils(
    tmp_path: Path, roll: float
) -> None:
    assert _warnings(tmp_path, _with_the_trim_on_the_combined_corrector(roll)) == []


def test_the_stop_of_a_role_the_roll_empties_names_the_roll(tmp_path: Path) -> None:
    tree = with_correctors(with_rf(measured_tree()))
    tree["simulation/decks/sr.json"] = measured_sr_deck()
    _with_a_rolled_combined_corrector(tree, math.pi / 4)
    tree["simulation/measurement/SR.yaml"] |= {"kinds": ["orm"], "corrector_delta": 1.0e-5}

    with pytest.raises(FacilityBuildError) as stopped:
        view_inputs(tmp_path, tree)

    assert stopped.value.kind == "reference-missing"
    assert stopped.value.detail == (
        "kind orm needs `groups.hcor`; group SR/HCM holds no x-plane setpoint model SR wires: "
        "the deck rolls the element of SCOR:H:SP, which steers no one plane"
    )
    assert stopped.value.remedy.endswith("or correct the roll in the deck")


def test_the_stop_of_a_role_no_roll_empties_does_not_name_one(tmp_path: Path) -> None:
    tree = with_correctors(with_rf(measured_tree()))
    tree["simulation/measurement/SR.yaml"] |= {"kinds": ["orm"], "corrector_delta": 1.0e-5}
    tree["simulation/measurement/SR.yaml"]["groups"]["hcor"] = "SR/Q"
    tree["simulation/measurement/SR.yaml"]["groups"].pop("quad", None)

    with pytest.raises(FacilityBuildError) as stopped:
        view_inputs(tmp_path, tree)

    assert "x-plane setpoint" in stopped.value.detail
    assert "roll" not in str(stopped.value)


def test_the_view_stops_on_a_device_whose_two_coils_steer_one_plane(tmp_path: Path) -> None:
    """On a strong bend the two coils change plane at different rolls."""
    tree = _tree(math.pi / 2)
    deck = tree["simulation/decks/sr.json"]

    def elements(lattice_module: Any) -> list[Any]:
        found = deck.elements(lattice_module)
        bend = lattice_module.Dipole("STRONG", 1.0, 1.0)
        lattice_module.tilt_elem(bend, math.radians(50.5))
        for element in found:
            if element.FamName == "SCOR":
                element.R1, element.R2 = bend.R1, bend.R2
        return found

    tree["simulation/decks/sr.json"] = Deck(elements)

    records = view_inputs(tmp_path / "roles", tree).records
    assert measurement_groups(records, "SR")["hcor"] == ["SCOR:H:SP", "SCOR:V:SP"]
    with pytest.raises(FacilityBuildError, match="not one per corrector plane"):
        write_view(tmp_path / "view", tree)


def test_the_build_is_silent_on_a_level_steerer_its_groups_leave_out(tmp_path: Path) -> None:
    """A combined corrector used in one plane is named in the groups of that plane alone."""
    assert _warnings(tmp_path, _drop(_tree(0.0), "SR/HCM", "SR/TRIM")) == []


@pytest.mark.parametrize("roll", [0.0, math.pi / 2, -math.pi / 2])
def test_a_step_of_the_trim_in_the_view_moves_the_orbit_the_served_kick_does(
    tmp_path: Path, roll: float
) -> None:
    from pyaml.accelerator import Accelerator

    directory, _ = write_view(tmp_path, _tree(roll))
    view = directory / "SR"
    records = view_inputs(tmp_path / "again", _tree(roll)).records
    configuration = yaml.safe_load((view / CONFIGURATION_FILE).read_text(encoding="utf-8"))
    names = view_names(records, "SR")
    (name,) = names.magnet_names("TRIM:SP")
    arrays = {array["name"]: array["elements"] for array in configuration["arrays"]}
    assert (name in arrays[names.array_name("vcor")]) == bool(roll)
    assert (name in arrays[names.array_name("hcor")]) != bool(roll)

    design = Accelerator.load(str(view / CONFIGURATION_FILE)).design
    reader = design.diagnostic.bpm.get(
        next(d["name"] for d in configuration["devices"] if d["type"] == "pyaml.diagnostics.bpm")
    )
    magnet = design.magnet.get(name)
    before = np.array(reader.position.get())
    magnet.strength.set(magnet.strength.get() + KICK)
    stepped = np.array(reader.position.get()) - before

    lattice = at.load_lattice(str(tmp_path / "facility" / "simulation" / "decks" / "sr.json"))
    monitor = [i for i, element in enumerate(lattice) if element.FamName == "BPM1"]
    (bend,) = [element for element in lattice if element.FamName == "TB"]
    _, held = at.find_orbit(lattice, refpts=monitor)
    bend.KickAngle = np.array([KICK, 0.0])
    _, kicked = at.find_orbit(lattice, refpts=monitor)
    served = (kicked - held)[0, [0, 2]]

    assert np.argmax(np.abs(served)) == (1 if roll else 0)
    assert np.max(np.abs(served)) > 1.0e-7
    assert stepped == pytest.approx(served, rel=1.0e-3, abs=1.0e-10)
