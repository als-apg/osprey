"""The measurement file's rules and the addresses each of its groups stands for.

``kinds`` is authored and carried verbatim; each kind needs its groups and
instruments named in the file and wired by the model, a ``single_pass`` model
allows ``orm`` alone, and each kind's tool needs its step and settle keys.

A group role stands for the setpoints (or, for ``bpm``, the monitored
readbacks) its model wires on the group's member devices: ``hcor`` those the
engine describes as plane ``x``, ``vcor`` plane ``y``, so a combined corrector
keeps the two planes apart.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from osprey_connectors.simulation.engines import wired_channels
from osprey_facility.errors import FacilityBuildError
from osprey_facility.measurement_groups import measurement_groups
from osprey_facility.records import FacilityRecords
from tests.facility._pyaml_trees import (
    built_document,
    measured_tree,
    with_rf,
    with_written_input,
)
from tests.facility._synthetic_trees import unwired

if TYPE_CHECKING:
    from tests.facility._mml_built import BuiltModel
    from tests.facility.conftest import BuiltProject

# xdist_group("mml_built"): the session ``mml_built`` fixture builds each
# fixture tree once per worker; the group keeps its readers on one worker.
pytestmark = pytest.mark.xdist_group("mml_built")

#: The demo SR model's kinds, sorted as the facility file carries them.
DEMO_KINDS = ["chromaticity_monitor", "crm", "dispersion", "orm", "trm"]


def _model(document: dict[str, Any], name: str) -> dict[str, Any]:
    (record,) = [model for model in document["models"] if model["name"] == name]
    return record


def _setpoints_on(document: dict[str, Any], model: str, group: str) -> set[str]:
    """The setpoint addresses ``model`` wires on the devices of ``group``."""
    (members,) = [g["members"] for g in document["groups"] if g["id"] == group]
    on = {
        channel["id"]
        for channel in document["channels"]
        if (channel.get("on") or {}).get("device") in members
    }
    return {
        entry["address"]
        for entry in wired_channels(_model(document, model)["wiring"])
        if entry["address"] in on and entry.get("direction") == "write"
    }


def _stop(tmp_path: Path, tree: dict[str, Any]) -> FacilityBuildError:
    with pytest.raises(FacilityBuildError) as stopped:
        built_document(tmp_path, tree)
    return stopped.value


# --- what builds --------------------------------------------------------------------


def test_the_demo_sr_model_builds_all_five_kinds(built_demo: BuiltProject) -> None:
    measurement = _model(built_demo.facility, "SR")["measurement"]
    assert measurement["kinds"] == DEMO_KINDS
    assert set(measurement["instruments"]) == {"tune", "rf"}


def test_the_demo_corrector_groups_are_their_planes(built_demo: BuiltProject) -> None:
    document = built_demo.facility
    groups = measurement_groups(FacilityRecords(document), "SR")
    dipoles = {
        channel["id"]
        for channel in document["channels"]
        if str((channel.get("on") or {}).get("device", "")).startswith("SR/DIPOLE")
    }
    assert set(groups["hcor"]) == _setpoints_on(document, "SR", "SR/HCM")
    assert set(groups["vcor"]) == _setpoints_on(document, "SR", "SR/VCM")
    assert not set(groups["hcor"]) & set(groups["vcor"])
    assert not (set(groups["hcor"]) | set(groups["vcor"])) & dipoles
    assert set(groups["quad"]) == _setpoints_on(document, "SR", "SR/QF") | _setpoints_on(
        document, "SR", "SR/QD"
    )
    assert set(groups["sext"]) == _setpoints_on(document, "SR", "SR/SF") | _setpoints_on(
        document, "SR", "SR/SD"
    )
    assert len(groups["hcor"]) == len(groups["vcor"]) == 72


def test_the_demo_view_carries_the_tune_and_chromaticity_corrections(
    built_demo: BuiltProject,
) -> None:
    import yaml

    path = built_demo.build_dir / "data" / "pyaml" / "SR" / "configuration.yaml"
    configuration = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = {str(device["name"]) for device in configuration["devices"]}
    assert {"DEFAULT_TUNE_CORRECTION", "DEFAULT_CHROMATICITY_CORRECTION"} <= names


def test_the_demo_bpm_group_is_both_planes_device_by_device(
    built_demo: BuiltProject,
) -> None:
    bpm = measurement_groups(FacilityRecords(built_demo.facility), "SR")["bpm"]
    assert bpm[:4] == [
        "SR:DIAG:BPM:01:POSITION:X",
        "SR:DIAG:BPM:01:POSITION:Y",
        "SR:DIAG:BPM:02:POSITION:X",
        "SR:DIAG:BPM:02:POSITION:Y",
    ]
    assert len(bpm) == len(set(bpm)) == 144


def test_a_line_builds_orm(tmp_path: Path) -> None:
    document, _ = built_document(tmp_path, measured_tree())
    assert _model(document, "LINE")["measurement"]["kinds"] == ["orm"]
    assert measurement_groups(FacilityRecords(document), "LINE") == {
        "bpm": ["LBPM:X", "LBPM:Y"],
        "hcor": ["LCOR:H:SP"],
        "vcor": ["LCOR:V:SP"],
        "quad": ["LQ:SP"],
    }


def _sr(tree: dict[str, Any]) -> dict[str, Any]:
    (sr,) = [model for model in tree["simulation/models.yaml"] if model["name"] == "SR"]
    return sr


def _record_of(sr: dict[str, Any], setpoint: str) -> dict[str, Any]:
    (record,) = [
        entry
        for entry in sr["wiring"]
        if [i["address"] for i in entry.get("inputs", [])] == [setpoint]
    ]
    return record


def _family_channel(tree: dict[str, Any], endpoints: list[str]) -> None:
    tree["records/channels.yaml"].append(
        {"id": "Q:FAMILY:SP", "role": "setpoint", "endpoint_of": endpoints, "on": {"place": "SR"}}
    )


def _family_beside_the_magnets_own(endpoints: list[str]) -> dict[str, Any]:
    """A family supply beside the supply of each magnet: an input of each magnet's record."""
    tree = measured_tree()
    _family_channel(tree, endpoints)
    for setpoint, device in (("QF:SP", "SR/QF"), ("QD:SP", "SR/QD")):
        record = _record_of(_sr(tree), setpoint)
        record["inputs"].append({"address": "Q:FAMILY:SP"})
        record["setpoint"] = setpoint
        record["on"] = {"device": device}
    return tree


def test_a_setpoint_shared_by_two_members_is_listed_once(tmp_path: Path) -> None:
    document, _ = built_document(tmp_path, _family_beside_the_magnets_own(["SR/QF", "SR/QD"]))
    assert measurement_groups(FacilityRecords(document), "SR")["quad"] == [
        "Q:FAMILY:SP",
        "QD:SP",
        "QF:SP",
    ]


def test_a_family_supply_alone_is_in_the_role_of_its_magnets(tmp_path: Path) -> None:
    tree = measured_tree()
    _family_channel(tree, ["SR/QF", "SR/QD"])
    sr = _sr(tree)
    own = [_record_of(sr, "QF:SP"), _record_of(sr, "QD:SP")]
    sr["wiring"] = [record for record in sr["wiring"] if all(record is not o for o in own)]
    sr["wiring"].append(
        {
            "inputs": [{"address": "Q:FAMILY:SP"}],
            "slices": [
                {"element": "QFA", "device": "SR/QF"},
                {"element": "QD", "device": "SR/QD"},
            ],
            "engine": {"attribute": "PolynomB", "index": 1},
        }
    )
    document, _ = built_document(tmp_path, tree)
    assert measurement_groups(FacilityRecords(document), "SR")["quad"] == ["Q:FAMILY:SP"]


def test_a_trim_and_a_feed_forward_term_stay_out_of_the_role(tmp_path: Path) -> None:
    """Inputs that state no ``endpoint_of``: the summing setpoint alone sets the magnet."""
    tree = measured_tree()
    for address in ("QF:TRIM", "QF:FF", "QF:FF:GAIN"):
        tree["records/channels.yaml"].append(
            {"id": address, "role": "setpoint", "on": {"device": "SR/QF"}}
        )
    record = _record_of(_sr(tree), "QF:SP")
    record["inputs"] += [{"address": "QF:TRIM"}, {"address": "QF:FF", "weight": "QF:FF:GAIN"}]
    record["setpoint"] = "QF:SP"
    document, _ = built_document(tmp_path, tree)
    assert measurement_groups(FacilityRecords(document), "SR")["quad"] == ["QD:SP", "QF:SP"]


def test_an_endpoint_no_fed_record_moves_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _family_beside_the_magnets_own(["SR/QF", "SR/QD", "SR/BPM1"]))
    assert stop.kind == "pair-invalid"
    assert "`endpoint_of` device SR/BPM1 of Q:FAMILY:SP is moved by none of the records" in str(
        stop
    )


def test_a_magnet_role_holds_the_setpoints_that_set_a_magnet(tmp_path: Path) -> None:
    """A written input on a member device that names no element is no member of the role."""
    document, _ = built_document(tmp_path, with_written_input(measured_tree()))
    wired = {entry["address"]: entry for entry in wired_channels(_model(document, "SR")["wiring"])}
    assert wired["QD:TRIM"]["engine_role"] == "setpoint"
    assert "element" not in wired["QD:TRIM"] and "slices" not in wired["QD:TRIM"]
    assert measurement_groups(FacilityRecords(document), "SR")["quad"] == ["QD:SP", "QF:SP"]


def test_a_role_a_kind_declares_holds_every_setpoint_its_devices_carry(tmp_path: Path) -> None:
    """Only the shipped magnet roles ask for an element; a kind's own role steps what it names."""
    document, _ = built_document(tmp_path, with_written_input(measured_tree()))
    _model(document, "SR")["measurement"]["groups"]["knob"] = ["SR/Q"]
    groups = measurement_groups(FacilityRecords(document), "SR", {"knob": "setpoints"})
    assert groups == {"knob": ["QD:SP", "QD:TRIM", "QF:SP"]}


def _with_family_groups(tree: dict[str, Any]) -> dict[str, Any]:
    """``tree`` with one group per SR quadrupole family, ``SR/QF`` and ``SR/QD``."""
    tree["records/groups.yaml"] += [
        {"id": "SR/QF", "members": ["SR/QF"]},
        {"id": "SR/QD", "members": ["SR/QD"]},
    ]
    return tree


def test_a_role_naming_several_groups_stands_for_all_their_members(tmp_path: Path) -> None:
    """The members are visited in ``(s, id)`` order whatever the list order, each once."""
    document, _ = built_document(tmp_path, _with_family_groups(measured_tree()))
    _model(document, "SR")["measurement"]["groups"]["quad"] = ["SR/QF", "SR/QD", "SR/Q"]
    together = measurement_groups(FacilityRecords(document), "SR")["quad"]
    _model(document, "SR")["measurement"]["groups"]["quad"] = ["SR/Q"]
    assert together == measurement_groups(FacilityRecords(document), "SR")["quad"]
    assert sorted(together) == sorted(
        _setpoints_on(document, "SR", "SR/QF") | _setpoints_on(document, "SR", "SR/QD")
    )
    assert len(together) == len(set(together))


@pytest.mark.slow
def test_the_nsls2_storage_correctors_are_180_per_plane_and_disjoint(
    mml_built: Callable[[str, str], BuiltModel],
) -> None:
    """NSLS-II's storage-lattice correctors are combined: each element is steered from both planes."""
    built = mml_built("nsls2", "nsls2.storagering")
    groups = measurement_groups(FacilityRecords(built.document), built.name)
    assert len(groups["hcor"]) == len(set(groups["hcor"])) == 180
    assert len(groups["vcor"]) == len(set(groups["vcor"])) == 180
    assert not set(groups["hcor"]) & set(groups["vcor"])


@pytest.mark.slow
def test_the_spear3_correctors_keep_their_planes_apart(
    mml_built: Callable[[str, str], BuiltModel],
) -> None:
    """Each SPEAR3 group of 78 lists six correctors of the other plane, which stay in theirs.

    The ``HCM`` family holds 9SCY1 and 9SCY2, steered vertically; ``VCM`` holds
    9SCX1 to 9SCX4, steered horizontally.
    """
    built = mml_built("spear3", "spear3.storagering")
    document = built.document
    (hcm,) = [g["members"] for g in document["groups"] if g["id"] == "HCM"]
    (vcm,) = [g["members"] for g in document["groups"] if g["id"] == "VCM"]
    groups = measurement_groups(FacilityRecords(document), built.name)
    assert (len(hcm), len(vcm)) == (78, 78)
    assert (len(groups["hcor"]), len(groups["vcor"])) == (76, 74)
    assert not set(groups["hcor"]) & set(groups["vcor"])


# --- what stops --------------------------------------------------------------------


def test_a_file_naming_a_missing_group_stops(tmp_path: Path) -> None:
    tree = measured_tree()
    tree["simulation/measurement/LINE.yaml"]["groups"]["hcor"] = "LINE/NONE"
    stop = _stop(tmp_path, tree)
    assert (stop.kind, stop.record_kind, stop.record_id) == (
        "reference-missing",
        "measurement",
        "LINE",
    )
    assert "group LINE/NONE" in stop.detail


def test_a_kind_whose_member_the_file_does_not_name_stops(tmp_path: Path) -> None:
    tree = measured_tree()
    del tree["simulation/measurement/LINE.yaml"]["groups"]["vcor"]
    stop = _stop(tmp_path, tree)
    assert str(stop.format_message()) == (
        "facility: reference-missing: measurement LINE — kind orm needs `groups.vcor`, which "
        "the file does not name; fix: name `groups.vcor`, or remove orm from `kinds`"
    )


def test_a_group_the_model_does_not_wire_stops(tmp_path: Path) -> None:
    """LINE/HCM's corrector is steered in x only once its y setpoint is unwired from vcor."""
    tree = measured_tree()
    tree["simulation/measurement/LINE.yaml"]["groups"]["vcor"] = "LINE/HCM"
    (line,) = [model for model in tree["simulation/models.yaml"] if model["name"] == "LINE"]
    line["wiring"] = unwired(line["wiring"], "LCOR:V:SP")
    stop = _stop(tmp_path, tree)
    assert str(stop.format_message()) == (
        "facility: reference-missing: measurement LINE — kind orm needs `groups.vcor`; group "
        "LINE/HCM holds no y-plane setpoint model LINE wires; fix: name a group holding a "
        "y-plane setpoint model LINE wires as `groups.vcor`"
    )


def test_an_instrument_the_model_does_not_wire_stops(tmp_path: Path) -> None:
    tree = measured_tree()
    tree["records/channels.yaml"].append({"id": "SR:TUNE:S", "on": {"place": "SR"}})
    tree["simulation/measurement/SR.yaml"]["instruments"]["tune"] = "SR:TUNE:S"
    stop = _stop(tmp_path, tree)
    assert str(stop.format_message()) == (
        "facility: reference-missing: measurement SR — kind trm needs `instruments.tune`; "
        "model SR does not wire SR:TUNE:S; fix: wire SR:TUNE:S in model SR, or name a "
        "channel it wires as `instruments.tune`"
    )


def test_a_tune_reading_no_other_plane_reading_pairs_with_stops(tmp_path: Path) -> None:
    tree = measured_tree()
    (sr,) = [model for model in tree["simulation/models.yaml"] if model["name"] == "SR"]
    sr["wiring"] = unwired(sr["wiring"], "SR:TUNE:Y")
    stop = _stop(tmp_path, tree)
    assert str(stop.format_message()) == (
        "facility: reference-missing: measurement SR — kind trm needs `instruments.tune`; "
        "SR:TUNE:X reads one plane and model SR wires no single reading of the other plane "
        "to pair it with; fix: wire the other plane's tune reading in model SR, or name a "
        "reading of both planes as `instruments.tune`"
    )


def _with_sextupole_group(tree: dict[str, Any]) -> dict[str, Any]:
    """``tree`` with SR's sextupole SX wired and named ``groups.sext``."""
    tree["records/devices.yaml"].append({"id": "SR/SX", "class": "Sextupole"})
    tree["records/channels.yaml"].append(
        {"id": "SX:SP", "role": "setpoint", "on": {"device": "SR/SX"}}
    )
    tree["records/groups.yaml"].append({"id": "SR/S", "members": ["SR/SX"]})
    (sr,) = [model for model in tree["simulation/models.yaml"] if model["name"] == "SR"]
    sr["wiring"].append(
        {
            "inputs": [{"address": "SX:SP"}],
            "element": "SX",
            "engine": {"attribute": "PolynomB", "index": 2},
        }
    )
    tree["simulation/measurement/SR.yaml"] |= {"kinds": ["crm"], "sextu_delta": 0.01}
    tree["simulation/measurement/SR.yaml"]["groups"]["sext"] = "SR/S"
    return tree


def test_a_crm_file_without_rf_stops_naming_it(tmp_path: Path) -> None:
    """pyAML measures chromaticity from the tunes and an RF step, so crm needs both."""
    stop = _stop(tmp_path, _with_sextupole_group(measured_tree()))
    assert str(stop.format_message()) == (
        "facility: reference-missing: measurement SR — kind crm needs `instruments.rf`, which "
        "the file does not name; fix: name `instruments.rf`, or remove crm from `kinds`"
    )


def test_a_crm_file_without_tune_stops_naming_it(tmp_path: Path) -> None:
    tree = with_rf(_with_sextupole_group(measured_tree()))
    del tree["simulation/measurement/SR.yaml"]["instruments"]["tune"]
    stop = _stop(tmp_path, tree)
    assert str(stop.format_message()) == (
        "facility: reference-missing: measurement SR — kind crm needs `instruments.tune`, "
        "which the file does not name; fix: name `instruments.tune`, or remove crm from `kinds`"
    )


def test_a_crm_file_with_sext_tune_and_rf_builds(tmp_path: Path) -> None:
    document, _ = built_document(tmp_path, with_rf(_with_sextupole_group(measured_tree())))
    assert _model(document, "SR")["measurement"]["kinds"] == ["crm"]


def test_a_kind_other_than_orm_on_a_single_pass_model_stops(tmp_path: Path) -> None:
    tree = measured_tree()
    tree["simulation/measurement/LINE.yaml"] |= {"kinds": ["orm", "trm"], "quad_delta": 0.001}
    stop = _stop(tmp_path, tree)
    assert str(stop.format_message()) == (
        "facility: reference-missing: measurement LINE — kind trm needs a periodic solve; "
        "model LINE solves single_pass; fix: remove trm from `kinds`; a single_pass model "
        "allows orm alone"
    )


def test_a_step_key_the_kind_needs_missing_stops(tmp_path: Path) -> None:
    tree = measured_tree()
    del tree["simulation/measurement/LINE.yaml"]["corrector_delta"]
    stop = _stop(tmp_path, tree)
    assert str(stop.format_message()) == (
        "facility: value-invalid: measurement LINE — kind orm needs `corrector_delta`, which "
        "the file does not state; fix: state `corrector_delta`, or remove orm from `kinds`"
    )


def test_one_group_named_by_two_roles_other_than_the_corrector_planes_stops(
    tmp_path: Path,
) -> None:
    """A quadrupole array and a sextupole array cannot hold the same magnets."""
    tree = with_rf(_with_sextupole_group(measured_tree()))
    tree["simulation/measurement/SR.yaml"]["groups"]["sext"] = "SR/Q"
    stop = _stop(tmp_path, tree)
    assert str(stop.format_message()) == (
        "facility: value-invalid: measurement SR — `groups.quad` and `groups.sext` both name "
        "group SR/Q; fix: name a group of its own for each of `groups.quad` and `groups.sext`; "
        "only `groups.hcor` and `groups.vcor` may name one group"
    )


def test_a_group_named_by_one_role_and_inside_another_roles_list_stops(tmp_path: Path) -> None:
    tree = with_rf(_with_sextupole_group(_with_family_groups(measured_tree())))
    tree["simulation/measurement/SR.yaml"]["groups"]["sext"] = ["SR/S", "SR/Q"]
    stop = _stop(tmp_path, tree)
    assert (stop.kind, stop.record_id) == ("value-invalid", "SR")
    assert stop.detail == "`groups.quad` and `groups.sext` both name group SR/Q"


def test_a_role_naming_one_group_builds_to_a_list_of_one(tmp_path: Path) -> None:
    document, _ = built_document(tmp_path, measured_tree())
    assert _model(document, "SR")["measurement"]["groups"] == {
        "bpm": ["SR/BPM"],
        "quad": ["SR/Q"],
    }


def test_a_role_naming_several_groups_builds_to_them_sorted(tmp_path: Path) -> None:
    tree = _with_family_groups(measured_tree())
    tree["simulation/measurement/SR.yaml"]["groups"]["quad"] = ["SR/QF", "SR/QD"]
    document, _ = built_document(tmp_path, tree)
    assert _model(document, "SR")["measurement"]["groups"]["quad"] == ["SR/QD", "SR/QF"]


def test_a_role_naming_neither_text_nor_a_list_of_text_stops(tmp_path: Path) -> None:
    tree = measured_tree()
    tree["simulation/measurement/SR.yaml"]["groups"]["quad"] = 5
    stop = _stop(tmp_path, tree)
    assert stop.kind == "source-invalid"
    assert stop.record_id.endswith("measurement.groups.quad")


def test_one_group_named_for_both_corrector_planes_builds_split_by_plane(
    tmp_path: Path,
) -> None:
    """``hcor`` stands for the group's x-plane setpoints and ``vcor`` for its y-plane ones."""
    tree = measured_tree()
    tree["simulation/measurement/LINE.yaml"]["groups"]["vcor"] = "LINE/HCM"
    document, _ = built_document(tmp_path, tree)
    assert _model(document, "LINE")["measurement"]["groups"]["vcor"] == ["LINE/HCM"]
    groups = measurement_groups(FacilityRecords(document), "LINE")
    assert groups["hcor"] == ["LCOR:H:SP"]
    assert groups["vcor"] == ["LCOR:V:SP"]


def test_a_kind_is_carried_into_the_facility_file_as_authored(tmp_path: Path) -> None:
    tree = measured_tree()
    tree["simulation/measurement/SR.yaml"]["kinds"] = ["trm"]
    document, _ = built_document(tmp_path, tree)
    assert _model(document, "SR")["measurement"]["kinds"] == ["trm"]
    assert _model(document, "SR")["measurement"]["quad_delta"] == 0.001


def test_the_words_a_measurement_file_may_use_are_the_words_the_view_reads() -> None:
    """Every step key the schema allows, a built-in kind reads; every shipped role, one uses.

    The schema states what a measurement file may say and the built-in kinds
    state what they read; a word one has and the other lacks is either a
    measurement nobody can run or one nobody can author. ``kinds``, ``groups``
    and ``instruments`` are open slots the registry judges: the schema lists
    no kind and no role, the view ships its roles' sorts and a registered kind
    states its own.
    """
    import yaml

    from osprey_facility.kinds import SHIPPED_SORTS, builtin_kinds
    from osprey_facility.measurement_groups import GROUP_ROLES

    schema_path = (
        Path(__file__).resolve().parents[2]
        / "packages/osprey-facility/src/osprey_facility/schema/core.yaml"
    )
    schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    measurement = schema["classes"]["Measurement"]["attributes"]
    keys = set(measurement) - {"kinds", "groups", "instruments", "kind_blocks"}
    declared = builtin_kinds()

    members = {member for kind in declared.values() for member in kind.members}
    for slot in ("kinds", "groups", "instruments"):
        assert measurement[slot].get("range") in (None, "Any"), slot
    assert not any(
        name.startswith("Measurement") and name != "Measurement" for name in schema["classes"]
    )
    # ``group_kind_enum`` is a group's kind (family or section), not a measurement's.
    assert not any("kind" in name for name in schema["enums"] if name != "group_kind_enum")
    assert set(declared) == {"orm", "dispersion", "trm", "crm", "chromaticity_monitor"}
    assert members == set(SHIPPED_SORTS)
    assert not any(kind.member_sorts for kind in declared.values())
    assert set(GROUP_ROLES) == {r for r, sort in SHIPPED_SORTS.items() if sort != "instrument"}
    assert keys == {key for kind in declared.values() for key in kind.tool_keys}
