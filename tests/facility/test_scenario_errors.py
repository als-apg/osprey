"""A scenario's ``errors``: stated where they sit, resolved by the build to a model and its targets.

Each refusal of the resolution is one case on the synthetic deck tree, model SR
(QF on slices QFA and QFB, QD, the monitor BPM1) and model LINE (single pass,
Q1), held to its kind and to the words that tell the author what to write.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_facility import source_tree
from osprey_facility.build import build_facility
from osprey_facility.errors import FacilityBuildError
from osprey_facility.scenario_errors import scenario_errors
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._synthetic_trees import deck_tree, model, sr_deck, write_tree
from tests.facility._synthetic_trees import unwired as without
from tests.facility._turn_by_turn_fixture import FIXTURE as TURN_FIXTURE
from tests.facility._turn_by_turn_fixture import RING as TURN_RING
from tests.facility._turn_by_turn_fixture import TURN_SUM

pytest.importorskip("at")

PROJECT = "demo"
Tree = dict[str, Any]


def _tree(errors: Any = None, *, monitor: bool = True, **scenario: Any) -> Tree:
    """The deck tree, BPM1 read as a monitor on x and y, with one scenario ``warm``."""
    tree = deck_tree()
    if monitor:
        tree["records/channels.yaml"].append({"id": "BPM1:Y", "on": {"device": "SR/BPM1"}})
        wiring = model(tree, "SR")["wiring"]
        wiring[2]["engine"] = {"axis": "x"}
        wiring.append(
            {"reads": [{"address": "BPM1:Y"}], "element": "BPM1", "engine": {"axis": "y"}}
        )
    body = dict(scenario)
    if errors is not None:
        body["errors"] = errors
    tree["simulation/scenarios/warm.yaml"] = body
    return tree


def _build(tmp_path: Path, tree: Tree) -> dict[str, Any]:
    return build_facility(
        write_tree(tmp_path / "facility", tree),
        project_name=PROJECT,
        extra_checks=FRAMEWORK_CHECKS,
    )


def _stop(tmp_path: Path, tree: Tree) -> FacilityBuildError:
    with pytest.raises(FacilityBuildError) as caught:
        _build(tmp_path, tree)
    return caught.value


def _warm(document: dict[str, Any]) -> dict[str, Any]:
    return next(s for s in document["scenarios"] if s["name"] == "warm")


# --- what resolves -----------------------------------------------------------------------


def test_each_block_resolves_to_its_model_and_targets(tmp_path: Path) -> None:
    errors = {
        "channels": {"BPM1:X": {"polarity": -1}, "QF:SP": {"cal_factor": 0.5}},
        "devices": {"SR/BPM1": {"roll": 0.002}, "SR/QF": {"dx": 5.0e-5}},
        "elements": {"LINE": {"Q1": {"dy": 3.0e-5}}},
        "places": {"SR": {"circumference_error": 1.0e-4}},
    }
    document = _build(tmp_path, _tree(errors))

    assert scenario_errors(document, _warm(document)) == {
        "LINE": {"targets": {"Q1": {"dy": 3.0e-5}}, "stated": ["elements.LINE.Q1"]},
        "SR": {
            "targets": {
                "BPM1": {"roll": 0.002},
                "BPM1:X": {"polarity": -1},
                "QF:SP": {"cal_factor": 0.5},
                "QFA": {"dx": 5.0e-5},
                "QFB": {"dx": 5.0e-5},
                "lattice": {"circumference_error": 1.0e-4},
            },
            "stated": [
                "channels.BPM1:X",
                "channels.QF:SP",
                "devices.SR/BPM1",
                "devices.SR/QF",
                "places.SR",
            ],
        },
    }


def test_the_view_writer_refuses_an_error_it_cannot_resolve(tmp_path: Path) -> None:
    document = _build(tmp_path, _tree())
    conflicting = {
        "name": "warm",
        "errors": {"devices": {"SR/QD": {"dx": 1e-5}}, "elements": {"SR": {"QD": {"dy": 1e-5}}}},
    }

    with pytest.raises(FacilityBuildError) as caught:
        scenario_errors(document, conflicting)

    assert "devices.SR/QD" in caught.value.detail and "elements.SR.QD" in caught.value.detail


def test_a_channel_under_also_is_keyed_by_its_record_address(tmp_path: Path) -> None:
    tree = _tree({"channels": {"QF:SP2": {"cal_factor": 0.9}}})
    tree["records/channels.yaml"].append({"id": "QF:SP2", "on": {"device": "SR/QF"}})
    model(tree, "SR")["wiring"][0]["inputs"][0]["also"] = ["QF:SP2"]
    document = _build(tmp_path, tree)

    assert scenario_errors(document, _warm(document))["SR"]["targets"] == {
        "QF:SP": {"cal_factor": 0.9}
    }


# --- the shape -----------------------------------------------------------------------


def test_the_retired_faults_key_is_refused_naming_errors(tmp_path: Path) -> None:
    tree = _tree()
    tree["simulation/scenarios/warm.yaml"] = {"faults": {"SR": {"BPM1:X": {"polarity": -1}}}}
    stop = _stop(tmp_path, tree)

    assert stop.kind == "source-invalid"
    assert "`errors`" in stop.remedy
    assert "channels" in stop.remedy


@pytest.mark.parametrize(
    ("errors", "stated", "instead"),
    [
        pytest.param(
            {"elements": {"SR": {"BPM1": {"roll": 0.001}}}},
            "`errors.elements.SR.BPM1.roll`",
            "`errors.devices.SR/BPM1`",
            id="monitor-roll-under-its-element",
        ),
        pytest.param(
            {"channels": {"QF:SP": 1.5}}, "`errors.channels.QF:SP`", "overrides", id="scalar"
        ),
    ],
)
def test_a_misplaced_statement_is_refused_naming_where_it_goes(
    tmp_path: Path, errors: Any, stated: str, instead: str
) -> None:
    stop = _stop(tmp_path, _tree(errors))

    assert stop.kind == "value-invalid"
    assert stated in stop.detail
    assert instead in stop.remedy


@pytest.mark.parametrize(
    ("errors", "kind", "listed"),
    [
        pytest.param(
            {"monitors": {"SR/BPM1": {"roll": 0.001}}},
            "source-invalid",
            "channels, devices, elements, places",
            id="block",
        ),
        pytest.param(
            {"channels": {"QF:SP": {"tilt": 0.1}}},
            "value-invalid",
            "cal_factor, cal_offset, polarity",
            id="field-of-a-channel",
        ),
    ],
)
def test_an_unknown_name_is_refused_listing_the_known_ones(
    tmp_path: Path, errors: Any, kind: str, listed: str
) -> None:
    stop = _stop(tmp_path, _tree(errors))

    assert stop.kind == kind
    assert listed in stop.remedy


# --- any block -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("errors", "kind", "said"),
    [
        pytest.param(
            {"channels": {"NOPE": {"offset": 0.1}}},
            "reference-missing",
            "names channel NOPE",
            id="unknown-channel",
        ),
        pytest.param(
            {"devices": {"SR/NOPE": {"dx": 1e-5}}},
            "reference-missing",
            "names device SR/NOPE",
            id="unknown-device",
        ),
        pytest.param(
            {"places": {"NOPE": {"circumference_error": 1e-4}}},
            "reference-missing",
            "names place NOPE",
            id="unknown-place",
        ),
        pytest.param(
            {"elements": {"SR": {"NOPE": {"dx": 1e-5}}}},
            "value-invalid",
            "NOPE carries no error of model SR",
            id="element-off-the-roster",
        ),
        pytest.param(
            {"devices": {"SR/QD": {"dx": 1.0}}},
            "behaviour-invalid",
            "`errors.devices.SR/QD.dx`",
            id="value-outside-its-range",
        ),
    ],
)
def test_a_refused_error_names_what_it_states(
    tmp_path: Path, errors: Any, kind: str, said: str
) -> None:
    stop = _stop(tmp_path, _tree(errors))

    assert stop.kind == kind
    assert said in stop.detail


# --- channels ------------------------------------------------------------------------------


def test_a_channel_no_model_wires_is_refused(tmp_path: Path) -> None:
    tree = _tree({"channels": {"QF:RB": {"offset": 0.1}}})
    tree["records/channels.yaml"].append({"id": "QF:RB", "on": {"device": "SR/QF"}})
    stop = _stop(tmp_path, tree)

    assert stop.kind == "value-invalid"
    assert "no model wires" in stop.detail
    assert "overrides" in stop.remedy


# --- devices --------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["dx", "dy"])
def test_an_element_error_on_a_monitor_is_refused(tmp_path: Path, field: str) -> None:
    stop = _stop(tmp_path, _tree({"devices": {"SR/BPM1": {field: 1e-5}}}))

    assert stop.kind == "value-invalid"
    assert "monitor" in stop.detail
    assert "readout" in stop.remedy


def _mixed(errors: Any) -> Tree:
    """SR/BPM1 holds the monitor BPM1 and QD; SR/QD holds no wired element."""
    tree = _tree(errors)
    tree["records/channels.yaml"][1]["on"] = {"device": "SR/BPM1"}
    return tree


def test_roll_on_a_device_with_a_monitor_and_another_element_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _mixed({"devices": {"SR/BPM1": {"roll": 0.001}}}))

    assert stop.kind == "value-invalid"
    assert "BPM1" in stop.detail and "QD" in stop.detail
    assert "elements" in stop.remedy


def _turn_tree(
    tmp_path: Path,
    errors: dict[str, Any],
    on: dict[str, dict[str, str]],
    *,
    unwired: str | None = None,
    devices: list[dict[str, Any]] | None = None,
    places: list[dict[str, Any]] | None = None,
) -> Path:
    """The turn-by-turn fixture (a chain feeding a ring) with one scenario ``warm``.

    ``on`` maps a channel-id prefix to the ``on`` its channels get; records whose
    address starts with ``unwired`` leave the ring's wiring.
    """
    facility_dir = tmp_path / "facility"
    shutil.copytree(TURN_FIXTURE, facility_dir)
    if unwired is not None:
        models_file = facility_dir / source_tree.path("models")
        models = yaml.safe_load(models_file.read_text())
        (ring,) = [m for m in models if m["name"] == TURN_RING]
        ring["wiring"] = without(ring["wiring"], f"{unwired}*")
        models_file.write_text(yaml.safe_dump(models, sort_keys=False))
    channels_file = facility_dir / source_tree.path("channels")
    channels = yaml.safe_load(channels_file.read_text())
    for channel in channels:
        for prefix, where in on.items():
            if str(channel["id"]).startswith(prefix):
                channel["on"] = dict(where)
    channels_file.write_text(yaml.safe_dump(channels, sort_keys=False))
    for key, records in (("devices", devices), ("places", places)):
        if records is not None:
            file = facility_dir / source_tree.path(key)
            held = (yaml.safe_load(file.read_text()) or []) if file.exists() else []
            added = {record["id"] for record in records}
            kept = [record for record in held if record["id"] not in added]
            file.write_text(yaml.safe_dump(kept + records))
    scenario_file = facility_dir / source_tree.keyed_file("scenarios", "warm")
    scenario_file.parent.mkdir(parents=True, exist_ok=True)
    scenario_file.write_text(yaml.safe_dump({"description": "warm", "errors": errors}))
    return facility_dir


def test_a_place_leads_to_the_lattice_whose_channels_sit_there_and_never_to_a_chain(
    tmp_path: Path,
) -> None:
    """The ring's RF switch names no element; the chain's stored-current setpoint sits there too."""
    facility_dir = _turn_tree(
        tmp_path,
        {"places": {"SR": {"circumference_error": 1e-4}}},
        {"SR:RF:SWITCH": {"place": "SR"}, "INJ:RING:CURRENT:SP": {"place": "SR"}},
        places=[{"id": "SR"}],
    )
    document = build_facility(facility_dir, project_name=PROJECT, extra_checks=FRAMEWORK_CHECKS)

    assert scenario_errors(document, _warm(document)) == {
        TURN_RING: {
            "targets": {"lattice": {"circumference_error": 1e-4}},
            "stated": ["places.SR"],
        }
    }


def test_roll_on_a_monitor_read_only_turn_by_turn_is_refused_as_such(tmp_path: Path) -> None:
    """BPM01 of the turn-by-turn ring, its position readings unwired, on a device of its own."""
    facility_dir = _turn_tree(
        tmp_path,
        {"devices": {"SR/BPM01": {"roll": 1e-3}}},
        {"SR:DIAG:BPM:01:": {"device": "SR/BPM01"}},
        unwired="SR:DIAG:BPM:01:POSITION:",
        devices=[{"id": "SR/BPM01", "class": "BeamPositionMonitor"}],
    )

    with pytest.raises(FacilityBuildError) as caught:
        build_facility(facility_dir, project_name=PROJECT, extra_checks=FRAMEWORK_CHECKS)

    stop = caught.value
    assert "`errors.devices.SR/BPM01.roll`" in stop.detail
    assert "read only turn by turn" in stop.remedy and "roll" in stop.remedy
    assert TURN_SUM["BPM01"] in stop.remedy


def test_a_device_with_no_wired_element_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _mixed({"devices": {"SR/QD": {"dx": 1e-5}}}))

    assert stop.kind == "value-invalid"
    assert "no lattice element" in stop.detail


def test_a_device_whose_element_lacks_the_field_is_refused(tmp_path: Path) -> None:
    tree = _tree({"devices": {"SR/QF": {"dB2": 1e-3}}})
    sr = model(tree, "SR")
    tree[sr["deck"]] = sr_deck(lambda at: at.Corrector("HC1", 0.0, [0.0, 0.0]))
    tree["records/channels.yaml"].append(
        {"id": "QF:K", "role": "setpoint", "on": {"device": "SR/QF"}}
    )
    sr["wiring"].append(
        {
            "inputs": [{"address": "QF:K"}],
            "element": "HC1",
            "engine": {"attribute": "KickAngle", "index": 0},
        }
    )
    stop = _stop(tmp_path, tree)

    assert stop.kind == "value-invalid"
    assert "HC1" in stop.detail
    assert "elements" in stop.remedy


# --- elements and places ---------------------------------------------------------------


def _two_models(errors: Any) -> Tree:
    """LINE's quadrupole sits on a device of place SR, so SR leads to SR and LINE."""
    tree = _tree(errors)
    tree["records/devices.yaml"].append({"id": "SR/LQ", "class": "Quadrupole", "place": "SR"})
    tree["records/channels.yaml"][3]["on"] = {"device": "SR/LQ"}
    return tree


@pytest.mark.parametrize(
    "errors",
    [
        pytest.param({"elements": {"SR": {"QD": {"dx": 1e-5}}}}, id="elements"),
        pytest.param({"places": {"SR": {"circumference_error": 1e-4}}}, id="places"),
    ],
)
def test_a_place_leading_to_two_models_is_refused(tmp_path: Path, errors: Any) -> None:
    stop = _stop(tmp_path, _two_models(errors))

    (block,) = errors
    assert stop.kind == "value-invalid"
    assert stop.detail == f"`errors.{block}.SR` names place SR, which leads to models LINE and SR"


def test_a_place_holding_part_of_a_lattice_is_refused(tmp_path: Path) -> None:
    tree = _tree({"places": {"SR/ARC": {"circumference_error": 1e-4}}})
    tree["records/places.yaml"].append({"id": "SR/ARC"})
    tree["records/devices.yaml"][2]["place"] = "SR/ARC"
    stop = _stop(tmp_path, tree)

    assert stop.kind == "value-invalid"
    assert "part" in stop.detail
    assert "places.SR" in stop.remedy


def test_a_model_spread_over_two_top_level_places_takes_no_lattice_error_at_either(
    tmp_path: Path,
) -> None:
    tree = _tree({"places": {"BTS": {"circumference_error": 1e-4}}})
    tree["records/places.yaml"].append({"id": "BTS"})
    tree["records/devices.yaml"][1]["place"] = "BTS"
    stop = _stop(tmp_path, tree)

    assert stop.kind == "value-invalid"
    assert "`errors.places.BTS`" in stop.detail and "part" in stop.detail
    assert "no place holds the whole lattice of model SR" in stop.remedy


def test_a_place_no_model_wires_a_device_under_is_refused(tmp_path: Path) -> None:
    tree = _tree({"elements": {"EMPTY": {"QD": {"dx": 1e-5}}}})
    tree["records/places.yaml"].append({"id": "EMPTY"})
    stop = _stop(tmp_path, tree)

    assert stop.kind == "value-invalid"
    assert stop.detail == (
        "`errors.elements.EMPTY` names place EMPTY, at or under which no model wires a device"
    )
    assert stop.remedy == "name the place of a wired device"


def test_a_model_without_a_lattice_error_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _tree({"places": {"LINE": {"circumference_error": 1e-4}}}))

    assert stop.kind == "value-invalid"
    assert "LINE" in stop.detail
    assert stop.remedy == "remove `errors.places.LINE`; model LINE declares no lattice error"


def test_one_target_reached_twice_is_refused(tmp_path: Path) -> None:
    errors = {"devices": {"SR/QD": {"dx": 1e-5}}, "elements": {"SR": {"QD": {"dy": 1e-5}}}}
    stop = _stop(tmp_path, _tree(errors))

    assert stop.kind == "value-invalid"
    assert "devices.SR/QD" in stop.detail and "elements.SR.QD" in stop.detail


# --- the engine's own roster ----------------------------------------------------------------


def test_a_setpoint_still_takes_a_supply_error_beside_its_element_error(tmp_path: Path) -> None:
    errors = {"channels": {"QD:SP": {"cal_factor": 0.9}}, "devices": {"SR/QD": {"dx": 1e-5}}}
    document = _build(tmp_path, _tree(errors))

    assert scenario_errors(document, _warm(document))["SR"]["targets"] == {
        "QD": {"dx": 1e-5},
        "QD:SP": {"cal_factor": 0.9},
    }


def test_an_error_names_only_the_model_it_resolves_to(tmp_path: Path) -> None:
    document = _build(tmp_path, _tree({"channels": {"LQ:SP": {"cal_factor": 0.9}}}))

    assert scenario_errors(document, _warm(document)) == {
        "LINE": {"targets": {"LQ:SP": {"cal_factor": 0.9}}, "stated": ["channels.LQ:SP"]}
    }
