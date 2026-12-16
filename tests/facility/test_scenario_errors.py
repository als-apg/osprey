"""A scenario's ``errors``: stated where they sit, resolved by the build to a model and its targets.

Each refusal of the resolution is one case on the synthetic deck tree, model SR
(QF on slices QFA and QFB, QD, the monitor BPM1) and model LINE (single pass,
Q1), held to its kind and to the words that tell the author what to write.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from osprey_facility.build import build_facility
from osprey_facility.errors import FacilityBuildError
from osprey_facility.scenario_errors import scenario_errors
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._synthetic_trees import deck_tree, model, sr_deck, write_tree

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
        wiring.append({"address": "BPM1:Y", "element": "BPM1", "engine": {"axis": "y"}})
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


def test_a_monitor_element_takes_its_roll_under_its_place(tmp_path: Path) -> None:
    document = _build(tmp_path, _tree({"elements": {"SR": {"BPM1": {"roll": 0.001}}}}))

    assert scenario_errors(document, _warm(document))["SR"]["targets"] == {"BPM1": {"roll": 0.001}}


def test_a_channel_under_also_is_keyed_by_its_record_address(tmp_path: Path) -> None:
    tree = _tree({"channels": {"QF:SP2": {"cal_factor": 0.9}}})
    tree["records/channels.yaml"].append({"id": "QF:SP2", "on": {"device": "SR/QF"}})
    model(tree, "SR")["wiring"][0]["also"] = ["QF:SP2"]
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


def test_a_scalar_under_errors_is_refused_as_an_override(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _tree({"channels": {"QF:SP": 1.5}}))

    assert stop.kind == "value-invalid"
    assert "`errors.channels.QF:SP`" in stop.detail
    assert "overrides" in stop.remedy


def test_an_unknown_block_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _tree({"monitors": {"SR/BPM1": {"roll": 0.001}}}))

    assert stop.kind == "source-invalid"
    assert "channels, devices, elements, places" in stop.remedy


# --- channels ------------------------------------------------------------------------------


def test_an_unknown_channel_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _tree({"channels": {"NOPE": {"offset": 0.1}}}))

    assert stop.kind == "reference-missing"
    assert "NOPE" in stop.detail


def test_a_channel_no_model_wires_is_refused(tmp_path: Path) -> None:
    tree = _tree({"channels": {"QF:RB": {"offset": 0.1}}})
    tree["records/channels.yaml"].append({"id": "QF:RB", "on": {"device": "SR/QF"}})
    stop = _stop(tmp_path, tree)

    assert stop.kind == "value-invalid"
    assert "no model wires" in stop.detail
    assert "overrides" in stop.remedy


def test_roll_on_a_reading_points_to_the_monitor(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _tree({"channels": {"BPM1:X": {"roll": 0.001}}}))

    assert stop.kind == "value-invalid"
    assert "`errors.channels.BPM1:X.roll`" in stop.detail
    assert "devices.SR/BPM1" in stop.remedy


def test_a_field_the_channel_lacks_lists_its_fields(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _tree({"channels": {"QF:SP": {"tilt": 0.1}}}))

    assert stop.kind == "value-invalid"
    assert "cal_factor, cal_offset, polarity" in stop.remedy


def test_a_value_outside_its_range_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _tree({"devices": {"SR/QD": {"dx": 1.0}}}))

    assert stop.kind == "seed-invalid"
    assert "`errors.devices.SR/QD.dx`" in stop.detail


# --- devices --------------------------------------------------------------------------


def test_an_unknown_device_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _tree({"devices": {"SR/NOPE": {"dx": 1e-5}}}))

    assert stop.kind == "reference-missing"
    assert "SR/NOPE" in stop.detail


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
        {"address": "QF:K", "element": "HC1", "engine": {"attribute": "KickAngle", "index": 0}}
    )
    stop = _stop(tmp_path, tree)

    assert stop.kind == "value-invalid"
    assert "HC1" in stop.detail
    assert "elements" in stop.remedy


# --- elements and places ---------------------------------------------------------------


def test_an_element_off_the_roster_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _tree({"elements": {"SR": {"NOPE": {"dx": 1e-5}}}}))

    assert stop.kind == "value-invalid"
    assert "NOPE" in stop.detail


def test_an_unknown_place_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _tree({"places": {"NOPE": {"circumference_error": 1e-4}}}))

    assert stop.kind == "reference-missing"


def _two_models(errors: Any) -> Tree:
    """LINE's quadrupole sits on a device of place SR, so SR leads to SR and LINE."""
    tree = _tree(errors)
    tree["records/devices.yaml"].append({"id": "SR/LQ", "class": "Quadrupole", "place": "SR"})
    tree["records/channels.yaml"][3]["on"] = {"device": "SR/LQ"}
    return tree


def test_an_elements_place_leading_to_two_models_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _two_models({"elements": {"SR": {"QD": {"dx": 1e-5}}}}))

    assert stop.kind == "value-invalid"
    assert "LINE" in stop.detail and "SR" in stop.detail


def test_a_place_with_parts_of_two_lattices_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _two_models({"places": {"SR": {"circumference_error": 1e-4}}}))

    assert stop.kind == "value-invalid"
    assert "LINE" in stop.detail


def test_a_place_holding_part_of_a_lattice_is_refused(tmp_path: Path) -> None:
    tree = _tree({"places": {"SR/ARC": {"circumference_error": 1e-4}}})
    tree["records/places.yaml"].append({"id": "SR/ARC"})
    tree["records/devices.yaml"][2]["place"] = "SR/ARC"
    stop = _stop(tmp_path, tree)

    assert stop.kind == "value-invalid"
    assert "part" in stop.detail
    assert "places.SR" in stop.remedy


def test_a_model_without_a_lattice_error_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, _tree({"places": {"LINE": {"circumference_error": 1e-4}}}))

    assert stop.kind == "value-invalid"
    assert "LINE" in stop.detail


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
