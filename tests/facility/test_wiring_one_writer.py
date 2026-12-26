"""One record of a model writes an element quantity.

Two records that each set one element quantity would each write the element,
the later over the earlier, and no readback would follow both. They stop the
build on any node. A record that only reads the quantity reads what its one
writer set and builds. Held settings that name no element are each a quantity
of their own and build as before.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from osprey_facility.build import build_facility
from osprey_facility.errors import FacilityBuildError
from osprey_facility.wiring_join import records_by_quantity
from osprey_facility.wiring_records import same_element_quantity
from tests.facility._synthetic_trees import SETTING, deck_tree, model, write_tree
from tests.facility._turn_by_turn_fixture import FIXTURE, RING, STORED

CHANNELS = "records/channels.yaml"
QD_DEVICE = {"device": "SR/QD"}
OTHER_DEVICE = {"device": "SR/BPM1"}
MERGE = "state one record with the setpoints of both under `inputs`, or keep one"


def _writer(setpoint: str, readback: str | None = None, **keys: Any) -> dict[str, Any]:
    record: dict[str, Any] = {"inputs": [{"address": setpoint}]}
    if readback is not None:
        record["reads"] = [{"address": readback}]
    return {**record, "element": "QD", "engine": dict(SETTING), **keys}


def _tree(*records: dict[str, Any], channels: dict[str, dict[str, str]]) -> dict[str, Any]:
    """The deck tree with ``records`` added to the ring's wiring and their channels placed."""
    tree = deck_tree()
    model(tree, "SR")["wiring"] += [copy.deepcopy(record) for record in records]
    for address, on in channels.items():
        channel: dict[str, Any] = {"id": address, "on": dict(on)}
        if address.endswith(":SP"):
            channel["role"] = "setpoint"
        tree[CHANNELS].append(channel)
    return tree


def _stop(tmp_path: Path, tree: dict[str, Any]) -> str:
    root = write_tree(tmp_path / "facility", tree)
    with pytest.raises(FacilityBuildError) as stop:
        build_facility(root, project_name="demo", extra_checks=[], judges_kinds=False)
    return " ".join(str(stop.value).split())


def test_a_second_writer_on_the_node_of_the_first_stops_as_two_writers(tmp_path: Path) -> None:
    text = _stop(tmp_path, _tree(_writer("B:SP"), channels={"B:SP": QD_DEVICE}))
    assert "wiring-conflict: wiring SR/SR/QD/QD.PolynomB[1]" in text
    assert "two records on one node write QD.PolynomB[1]: two records write one quantity" in text
    assert MERGE in text
    assert "layer-duplicate" not in text


def test_a_second_writer_on_another_node_by_its_channel_stops(tmp_path: Path) -> None:
    text = _stop(tmp_path, _tree(_writer("B:SP"), channels={"B:SP": OTHER_DEVICE}))
    assert "wiring-conflict: wiring SR/SR/QD/QD.PolynomB[1]" in text
    assert "writes QD.PolynomB[1], which record SR/SR/BPM1/QD.PolynomB[1] writes too" in text
    assert "two records write one quantity" in text
    assert "state one record with the setpoints of both under `inputs`" in text


def test_a_second_writer_on_another_node_by_its_stated_on_stops(tmp_path: Path) -> None:
    record = _writer("B:SP", on=dict(OTHER_DEVICE))
    text = _stop(tmp_path, _tree(record, channels={"B:SP": QD_DEVICE}))
    assert "wiring-conflict: wiring SR/SR/QD/QD.PolynomB[1]" in text
    assert "writes QD.PolynomB[1], which record SR/SR/BPM1/QD.PolynomB[1] writes too" in text
    assert "two records write one quantity" in text


def test_a_writer_of_a_slice_another_record_writes_stops(tmp_path: Path) -> None:
    record = {"inputs": [{"address": "B:SP"}], "element": "QFA", "engine": dict(SETTING)}
    text = _stop(tmp_path, _tree(record, channels={"B:SP": OTHER_DEVICE}))
    assert "wiring-conflict" in text
    assert "wiring-conflict: wiring SR/SR/QF/QFA+1.PolynomB[1]" in text
    assert "writes QFA.PolynomB[1], which record SR/SR/BPM1/QFA.PolynomB[1] writes too" in text


def test_a_record_that_only_reads_what_one_record_writes_builds(tmp_path: Path) -> None:
    record = {"reads": [{"address": "B:RB"}], "element": "QD", "engine": dict(SETTING)}
    root = write_tree(tmp_path / "facility", _tree(record, channels={"B:RB": OTHER_DEVICE}))
    document = build_facility(root, project_name="demo", extra_checks=[], judges_kinds=False)
    (ring,) = [entry for entry in document["models"] if entry["name"] == "SR"]
    assert {"SR/SR/QD/QD.PolynomB[1]", "SR/SR/BPM1/QD.PolynomB[1]"} <= {
        entry["id"] for entry in ring["wiring"]
    }


def test_another_quantity_of_the_element_is_no_second_writer(tmp_path: Path) -> None:
    other = {"inputs": [{"address": "B:SP"}], "element": "QD", "engine": {**SETTING, "index": 0}}
    root = write_tree(tmp_path / "facility", _tree(other, channels={"B:SP": QD_DEVICE}))
    document = build_facility(root, project_name="demo", extra_checks=[], judges_kinds=False)
    (ring,) = [entry for entry in document["models"] if entry["name"] == "SR"]
    assert {"SR/SR/QD/QD.PolynomB[1]", "SR/SR/QD/QD.PolynomB[0]"} <= {
        record["id"] for record in ring["wiring"]
    }


def test_a_wired_channel_on_no_node_stops(tmp_path: Path) -> None:
    other = {"inputs": [{"address": "B:SP"}], "element": "QD", "engine": {**SETTING, "index": 0}}
    tree = _tree(other, channels={})
    tree[CHANNELS].append({"id": "B:SP", "role": "setpoint"})
    text = _stop(tmp_path, tree)
    assert "wiring-conflict: wiring SR/" in text
    assert "B:SP is on no device or place" in text
    assert "give B:SP an `on`: the device or place it belongs to" in text


def test_two_held_settings_of_one_engine_block_are_two_quantities() -> None:
    document = build_facility(FIXTURE, project_name="demo", extra_checks=[], judges_kinds=False)
    (ring,) = [entry for entry in document["models"] if entry["name"] == RING]
    held = [
        record
        for record in ring["wiring"]
        if record.get("inputs") and record["inputs"][0]["address"] in STORED
    ]
    assert [record["engine"] for record in held] == [{"signal": "stored"}] * 2
    assert same_element_quantity(*held) is None
    assert len({record["id"] for record in held}) == 2


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        pytest.param(SETTING, SETTING, "QD.PolynomB[1]", id="attribute-and-index"),
        pytest.param(
            {"property": "main_strength"},
            {"property": "main_strength"},
            "QD.property=main_strength",
            id="the-word-of-another-engine",
        ),
        pytest.param(
            {"attribute": "field", "axis": "x"},
            {"attribute": "field"},
            "QD.field",
            id="a-plane-names-no-other-quantity",
        ),
        pytest.param(SETTING, {**SETTING, "index": 0}, None, id="another-index"),
        pytest.param({"axis": "x"}, {"axis": "x"}, None, id="a-plane-alone"),
    ],
)
def test_the_engine_block_names_the_quantity_in_every_engine(
    first: dict[str, Any], second: dict[str, Any], same: str | None
) -> None:
    """The words of the block, a plane aside, are the quantity: no engine word is singled out."""
    one = {"inputs": [{"address": "A:SP"}], "element": "QD", "engine": dict(first)}
    other = {"inputs": [{"address": "B:SP"}], "element": "QD", "engine": dict(second)}
    assert same_element_quantity(one, other) == same


@pytest.mark.parametrize("second", [QD_DEVICE, OTHER_DEVICE], ids=["one-node", "two-nodes"])
def test_an_import_reports_two_setpoints_of_one_quantity(second: dict[str, str]) -> None:
    entries = [
        {"address": "A:SP", "element": "QD", "engine": dict(SETTING)},
        {"address": "B:SP", "element": "QD", "engine": dict(SETTING)},
    ]
    channels = {
        "A:SP": {"role": "setpoint", "on": dict(QD_DEVICE)},
        "B:SP": {"role": "setpoint", "on": dict(second)},
    }
    with pytest.raises(ValueError) as refusal:
        records_by_quantity("SR", entries, channels)
    assert str(refusal.value) == (
        "model SR: setpoints A:SP, B:SP set one quantity (QD.PolynomB[1]); state that quantity as "
        "one record with each of them under `inputs` (a setpoint may be an input of several "
        "records), or keep one"
    )


def test_an_import_names_the_record_form_of_a_family_supply() -> None:
    """A family supply beside the supply of each magnet: one record per magnet, both as inputs."""
    entries = [
        {"address": "QF:SP", "element": "QF", "engine": dict(SETTING)},
        {"address": "QD:SP", "element": "QD", "engine": dict(SETTING)},
        {
            "address": "Q:FAMILY:SP",
            "slices": [{"element": "QF"}, {"element": "QD"}],
            "engine": dict(SETTING),
        },
    ]
    channels = {
        "QF:SP": {"role": "setpoint", "on": {"device": "SR/QF"}},
        "QD:SP": {"role": "setpoint", "on": dict(QD_DEVICE)},
        "Q:FAMILY:SP": {"role": "setpoint", "on": {"place": "SR"}},
    }
    fix = (
        "state one record per magnet with both setpoints under `inputs`; the setpoint that "
        "feeds several magnets keeps its `endpoint_of`, or keep one"
    )
    with pytest.raises(ValueError) as refusal:
        records_by_quantity("SR", entries, channels)
    assert str(refusal.value) == (
        f"model SR: setpoints QF:SP, Q:FAMILY:SP set one quantity (QF.PolynomB[1]); {fix}; "
        f"model SR: setpoints QD:SP, Q:FAMILY:SP set one quantity (QD.PolynomB[1]); {fix}"
    )
