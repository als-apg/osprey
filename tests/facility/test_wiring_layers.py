"""Two layers that state one wiring record: what the build joins and what it refuses.

A wiring record is one quantity of a node, so an imported layer and the
hand-kept models file can both state it. A layer that states a channel the
other does not adds it. Two layers that state one channel differently, or
that name different setpoints, contradict each other and stop the build.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from osprey_facility import source_tree
from osprey_facility.build import build_facility_with_warnings
from osprey_facility.errors import FacilityBuildError, RetiredWiringRefused
from tests.facility._synthetic_trees import SETTING, deck_tree, model, write_tree

MODELS = source_tree.path("models")
LAYER = source_tree.layer_entry("mml", "models")
FIXES = "provenance/fixes.yaml"
RECORD = "SR/SR/QD/QD.PolynomB[1]"
CAL = {"curve": {"linear": {"gain": 0.01, "offset": 0.0}}}
QD: dict[str, Any] = {"element": "QD", "engine": dict(SETTING)}
SP = {"address": "QD:SP"}
RB = {"address": "QD:RB"}
CHANNELS = (
    {"id": "QD:RB", "on": {"device": "SR/QD"}},
    {"id": "QD:RB2", "on": {"device": "SR/QD"}},
    {"id": "TRIM:SP", "role": "setpoint", "on": {"device": "SR/QD"}},
)


def _tree(imported: dict[str, Any], hand: dict[str, Any]) -> dict[str, Any]:
    """SR in an imported layer, with the QD record stated there and in the hand-kept file."""
    tree = deck_tree()
    sr = model(tree, "SR")
    others = [record for record in sr["wiring"] if record.get("element") != "QD"]
    tree[LAYER] = [{**copy.deepcopy(sr), "wiring": [*others, {**QD, **imported}]}]
    tree[MODELS] = [{"name": "SR", "wiring": [{**QD, **hand}]}] + [
        m for m in tree[MODELS] if m["name"] != "SR"
    ]
    tree["records/channels.yaml"] += [dict(channel) for channel in CHANNELS]
    return tree


def _built(tmp_path: Path, tree: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The QD record of the built facility and the kinds of the build's warnings."""
    root = write_tree(tmp_path / "facility", tree)
    document, warnings = build_facility_with_warnings(
        root, project_name="demo", extra_checks=[], judges_kinds=False
    )
    sr = next(m for m in document["models"] if m["name"] == "SR")
    (record,) = [r for r in sr["wiring"] if r.get("element") == "QD"]
    return record, [warning.kind for warning in warnings]


def _stopped(tmp_path: Path, tree: dict[str, Any]) -> str:
    root = write_tree(tmp_path / "facility", tree)
    with pytest.raises(FacilityBuildError) as stopped:
        build_facility_with_warnings(root, project_name="demo", extra_checks=[], judges_kinds=False)
    return str(stopped.value)


def _addresses(record: dict[str, Any], side: str) -> list[str]:
    return [entry["address"] for entry in record.get(side) or []]


def test_a_layer_adds_a_read_to_a_record_another_layer_states(tmp_path: Path) -> None:
    second = {"address": "QD:RB2", "calibration": CAL}
    tree = _tree({"inputs": [SP], "reads": [RB]}, {"reads": [second]})

    record, warnings = _built(tmp_path, tree)

    assert _addresses(record, "inputs") == ["QD:SP"]
    assert sorted(_addresses(record, "reads")) == ["QD:RB", "QD:RB2"]
    assert next(r for r in record["reads"] if r["address"] == "QD:RB2")["calibration"] == CAL
    assert warnings == []


def test_a_layer_adds_an_input_after_the_setpoint_it_restates(tmp_path: Path) -> None:
    hand = {"inputs": [SP, {"address": "TRIM:SP"}], "setpoint": "QD:SP"}
    tree = _tree({"inputs": [SP]}, hand)

    record, warnings = _built(tmp_path, tree)

    assert _addresses(record, "inputs") == ["QD:SP", "TRIM:SP"]
    assert record["setpoint"] == "QD:SP", "the quantity keeps its own setpoint"
    assert warnings == []


def test_a_layer_that_adds_an_input_and_states_no_setpoint_stops_the_build(tmp_path: Path) -> None:
    """The joined record has several inputs, so it states its setpoint or that it has none."""
    tree = _tree({"inputs": [SP]}, {"inputs": [SP, {"address": "TRIM:SP"}]})
    root = write_tree(tmp_path / "facility", tree)

    with pytest.raises(RetiredWiringRefused) as refused:
        build_facility_with_warnings(root, project_name="demo", extra_checks=[], judges_kinds=False)

    assert f"{MODELS}: {RECORD}" in str(refused.value)
    assert "osprey init --revalidate" in str(refused.value)


def test_two_layers_that_state_a_channel_alike_state_it_once(tmp_path: Path) -> None:
    record, warnings = _built(tmp_path, _tree({"inputs": [SP], "reads": [RB]}, {"reads": [RB]}))

    assert _addresses(record, "reads") == ["QD:RB"]
    assert warnings == []


def test_two_layers_that_calibrate_one_read_differently_stop_the_build(tmp_path: Path) -> None:
    tree = _tree({"inputs": [SP], "reads": [RB]}, {"reads": [{**RB, "calibration": CAL}]})

    stopped = _stopped(tmp_path, tree)

    assert f"layer-conflict: wiring {RECORD}" in stopped
    assert "`reads` states QD:RB differently: authored={address: 'QD:RB', calibration:" in stopped
    assert "mml={address: 'QD:RB'}" in stopped
    assert "state the entry of QD:RB alike in each source" in stopped
    assert "members" not in stopped and "group" not in stopped


def test_two_layers_that_weigh_one_input_differently_stop_the_build(tmp_path: Path) -> None:
    trim = {"address": "TRIM:SP"}
    tree = _tree({"inputs": [SP, trim]}, {"inputs": [SP, {**trim, "weight": 2.0}]})

    stopped = _stopped(tmp_path, tree)

    assert "`inputs` states TRIM:SP differently" in stopped
    assert "authored={address: 'TRIM:SP', weight: 2.0}; mml={address: 'TRIM:SP'}" in stopped


def test_two_layers_that_name_different_setpoints_stop_the_build(tmp_path: Path) -> None:
    # Joined in layer order, the hand-kept layer's channel would become the
    # setpoint and the imported setpoint a summed input.
    tree = _tree({"inputs": [SP]}, {"inputs": [{"address": "TRIM:SP"}]})

    stopped = _stopped(tmp_path, tree)

    assert "`inputs` starts with different addresses: authored=TRIM:SP; mml=QD:SP" in stopped
    assert "restate the record's setpoint first and the added input after it" in stopped


def test_a_set_fix_settles_a_channel_two_layers_state_differently(tmp_path: Path) -> None:
    calibrated = {**RB, "calibration": CAL}
    tree = _tree({"inputs": [SP], "reads": [RB]}, {"reads": [calibrated]})
    tree[FIXES] = {
        "schema": "osprey.facility.fixes/1",
        "fixes": [
            {
                "op": "set",
                "kind": "wiring",
                "id": RECORD,
                "fields": {"reads": [calibrated]},
                "was": {"reads": {"authored": [calibrated], "mml": [RB]}},
                "why": "The hand-kept calibration is the measured one.",
            }
        ],
    }

    record, warnings = _built(tmp_path, tree)

    assert [(r["address"], r.get("calibration")) for r in record["reads"]] == [("QD:RB", CAL)]
    assert warnings == []
