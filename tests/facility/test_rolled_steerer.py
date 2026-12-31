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


def _out_of(tree: dict[str, Any], group_id: str) -> dict[str, Any]:
    """``tree`` with the trim's device taken out of one group."""
    (group,) = [group for group in tree["records/groups.yaml"] if group["id"] == group_id]
    group["members"].remove("SR/TRIM")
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
    assert _warnings(tmp_path, _out_of(_tree(math.pi / 2), "SR/VCM")) == [
        "facility: steerer-left-out: device SR/TRIM — setpoint TRIM:SP is in no corrector role "
        "of model SR: the deck rolls its element, and it steers the y plane; fix: name a group "
        "that holds SR/TRIM as `groups.vcor`, or take SR/TRIM out of group SR/HCM"
    ]


@pytest.mark.parametrize("roll", [0.0, 0.01, math.radians(30), math.pi / 2])
def test_the_build_is_silent_on_a_steerer_in_a_corrector_role(tmp_path: Path, roll: float) -> None:
    assert _warnings(tmp_path, _tree(roll)) == []


def test_the_build_is_silent_on_a_level_steerer_its_groups_leave_out(tmp_path: Path) -> None:
    """A combined corrector used in one plane is named in the groups of that plane alone."""
    assert _warnings(tmp_path, _out_of(_tree(0.0), "SR/HCM")) == []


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
