"""The entry that states a model's wiring as one record per quantity.

It decides per quantity, from the source files alone: a quantity it cannot
decide stays in the old form with every record and fix of it, and keeps no other
one back. What it writes is held to three things: the build's own loader and
combiner take the new tree, every wired channel reads or sets what the old tree
said, and no text but that of the changed records and fixes moves.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors.simulation.engines import wired_channels
from osprey_facility.combine import combine
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import (
    apply_plan,
    check_plan,
    load_entry_function,
    load_ledger,
    verify_examples,
)
from osprey_facility.sources import load_sources, read_yaml
from osprey_facility.wiring_records import same_element_quantity
from osprey_facility_tests._entry_trees import write_file

ENTRY = FACILITY_ENTRIES / "017-wiring-per-quantity"
MODELS = "simulation/models.yaml"
LAYER = "imported/mml/models.yaml"
OTHER = "imported/other/models.yaml"
CHANNELS = "records/channels.yaml"
DEVICES = "records/devices.yaml"
FIXES = "provenance/fixes.yaml"

plan: Callable[[Path], dict[str, bytes | None]] = load_entry_function(ENTRY / "step.py", "plan")

GRADIENT = {"attribute": "PolynomB", "index": 1}
STEERING = {"attribute": "PolynomB", "index": 0}


def _linear(gain: float) -> dict[str, Any]:
    return {"curve": {"linear": {"gain": gain, "offset": 0.0}}}


CAL, OTHER_CAL, STALE = _linear(0.01), _linear(0.02), _linear(0.5)
BOTH = [{"element": "QFA"}, {"element": "QFB"}]
HALVES = [{"element": "QFA", "weight": 0.5}, {"element": "QFB", "weight": 0.5}]
QF = {"address": "QF:SP", "slices": BOTH, "engine": GRADIENT}
QF_RB = {**QF, "address": "QF:RB"}
QD = {"address": "QD:SP", "element": "QD", "engine": GRADIENT}
QD_RB = {**QD, "address": "QD:RB"}
TRIM = {**QD, "address": "TRIM:SP"}
BPM = {"address": "BPM1:X", "element": "BPM1", "engine": STEERING}
LQ = {"address": "LQ:SP", "element": "Q1", "engine": GRADIENT}
QD_ID = "SR/SR/QD/QD.PolynomB[1]"
QF_ID = "SR/SR/QF/QFA+1.PolynomB[1]"
BPM_ID = "SR/SR/BPM1/BPM1.PolynomB[0]"


def _on(address: str, device: str, **more: Any) -> dict[str, Any]:
    return {"id": address, **more, "on": {"device": device}}


RECORDS = [
    _on("QF:SP", "SR/QF", role="setpoint"),
    _on("QF:RB", "SR/QF"),
    _on("QD:SP", "SR/QD", role="setpoint"),
    _on("QD:RB", "SR/QD"),
    _on("QD:RB2", "SR/QD"),
    _on("TRIM:SP", "SR/QD", role="setpoint"),
    _on("FAR:SP", "SR/QF", role="setpoint"),
    _on("BPM1:X", "SR/BPM1"),
    _on("BPM1:X2", "SR/BPM1"),
    _on("RACK:A", "SR/BPM1"),
    _on("RACK:B", "SR/BPM1"),
    _on("LQ:SP", "LINE/Q1", role="setpoint"),
]


def _tree(
    *sr: dict[str, Any],
    hand: Iterable[dict[str, Any]] = (),
    fixes: Iterable[dict[str, Any]] = (),
    channels: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """SR wired by an imported layer, where fixes apply, with *hand* in the authored file."""
    models: list[dict[str, Any]] = [{"name": "LINE", "engine": "pyat", "wiring": [LQ]}]
    if hand:
        models.insert(0, {"name": "SR", "wiring": list(hand)})
    tree = {
        MODELS: models,
        LAYER: [{"name": "SR", "engine": "pyat", "wiring": list(sr)}],
        CHANNELS: [*RECORDS, *channels],
        DEVICES: [{"id": f"{device}"} for device in ("SR/QF", "SR/QD", "SR/BPM1", "LINE/Q1")],
    }
    if fixes:
        tree[FIXES] = {"fixes": list(fixes)}
    return tree


def _authored(*sr: dict[str, Any], **more: Any) -> dict[str, Any]:
    """SR wired by the authored file alone."""
    tree = _tree(**more)
    del tree[LAYER]
    tree[MODELS].insert(0, {"name": "SR", "engine": "pyat", "wiring": list(sr)})
    return tree


def _write(root: Path, tree: dict[str, Any]) -> Path:
    for rel, content in copy.deepcopy(tree).items():
        write_file(root, rel, content if isinstance(content, str) else yaml.safe_dump(content))
    return root


def _apply(root: Path) -> list[str]:
    """Run the step on the tree, which then has no more work; the files it changed."""
    changes = plan(root)
    apply_plan(check_plan(dict(changes), root))
    assert plan(root) == {}
    return sorted(changes)


def _stated(root: Path, rel: str) -> Any:
    return read_yaml((root / rel).read_text(encoding="utf-8"))


def _fixes(root: Path) -> list[dict[str, Any]]:
    fixes: list[dict[str, Any]] = _stated(root, FIXES)["fixes"]
    return fixes


def _built(root: Path) -> dict[str, Any]:
    """The tree as the build combines it; it states no stop."""
    loaded = load_sources(root)
    assert [str(error) for error in loaded.errors] == []
    assert loaded.sources.unplaced_wiring == {}
    combined = combine(loaded.sources)
    assert [str(error) for error in combined.errors] == []
    for model in combined.document["models"]:
        writing = [record for record in model.get("wiring", []) if record.get("inputs")]
        for at, record in enumerate(writing):
            assert not any(same_element_quantity(record, other) for other in writing[:at])
    return dict(combined.document)


def _served(root: Path, name: str = "SR") -> dict[str, dict[str, Any]]:
    """What the simulator serves for a model, by address."""
    [wiring] = [m["wiring"] for m in _built(root)["models"] if m["name"] == name]
    served = wired_channels(wiring)
    assert len({entry["address"] for entry in served}) == len(served)
    return {entry["address"]: entry for entry in served}


def _weights(entry: dict[str, Any]) -> list[tuple[str, float]] | None:
    if "slices" not in entry:
        return None
    return [(part["element"], part.get("weight", 1)) for part in entry["slices"]]


def _moved(tmp_path: Path, tree: dict[str, Any]) -> Path:
    """The tree after the step, with no old record or fix left that the tests' trees hold."""
    root = _write(tmp_path / "facility", tree)
    assert _apply(root)
    assert _old(root) == []
    return root


def _old(root: Path) -> list[str]:
    """The address of each old record of the models files."""
    found = []
    for path in [root / MODELS, *sorted(root.glob("imported/*/models.yaml"))]:
        for model in read_yaml(path.read_text(encoding="utf-8")) if path.is_file() else []:
            found += [e["address"] for e in model.get("wiring", []) if "address" in e]
    return sorted(found)


def _kept(tmp_path: Path, tree: dict[str, Any], *addresses: str) -> Path:
    """The tree after the step, which left *addresses* and the fixes, and moved the rest."""
    root = _write(tmp_path / "facility", tree)
    fixes = (root / FIXES).read_bytes() if FIXES in tree else None
    assert MODELS in _apply(root)  # another quantity moves all the same
    assert _old(root) == sorted(addresses)
    assert ((root / FIXES).read_bytes() if fixes is not None else None) == fixes
    return root


def _fix(op: str, address: str, why: str = "Because.", **more: Any) -> dict[str, Any]:
    return {"op": op, "kind": "wiring", "id": f"SR/{address}", **more, "why": why}


def _set(address: str, fields: dict[str, Any], why: str = "Because.", **more: Any) -> Any:
    return _fix("set", address, why, fields=fields, **more)


def _was(key: str, value: Any, layer: str = "mml") -> dict[str, Any]:
    return {key: {layer: value}}


def _wired(entry: dict[str, Any], **more: Any) -> dict[str, Any]:
    """What an ``add`` fix states of a channel: its old record less the address."""
    return {**{key: value for key, value in entry.items() if key != "address"}, **more}


def test_the_entry_examples_hold() -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.slug == "wiring-per-quantity"]
    assert (entry.format, entry.kind) == (17, "automatic")
    assert "<model>/<address>" in entry.note
    assert "follows its setpoint" in entry.note
    assert verify_examples(entry) == []


# -- records --------------------------------------------------------------------


def test_every_channel_is_served_as_it_was_stated(tmp_path: Path) -> None:
    stated = [
        {**QF, "slices": HALVES, "calibration": CAL},
        {**QF_RB, "slices": HALVES, "calibration": OTHER_CAL},
        QD,
        {**QD_RB, "calibration": CAL},
        {**BPM, "also": ["RACK:B", "RACK:A"]},
        {**BPM, "address": "BPM1:X2", "calibration": CAL},
    ]
    root = _moved(tmp_path, _tree(*stated))

    served = _served(root)
    assert sorted(served) == sorted(entry["address"] for entry in stated)
    for old in stated:
        new = served[old["address"]]
        assert new["direction"] == ("write" if old["address"].endswith(":SP") else "read")
        for key in ("element", "engine", "calibration"):
            assert new.get(key) == old.get(key), (old["address"], key)
        assert sorted(new.get("also", [])) == sorted(old.get("also", []))
        assert _weights(new) == _weights(old)
    assert len(_stated(root, LAYER)[0]["wiring"]) == 3
    assert _served(root, "LINE")["LQ:SP"]["direction"] == "write"


def test_a_setpoint_and_its_readbacks_become_one_record(tmp_path: Path) -> None:
    second = {**QD_RB, "address": "QD:RB2", "calibration": OTHER_CAL}
    readback = {**QD_RB, "calibration": CAL}
    root = _moved(tmp_path, _tree(readback, {**QD, "calibration": CAL}, second))

    assert _stated(root, LAYER)[0]["wiring"] == [
        {
            "inputs": [{"address": "QD:SP"}],
            "reads": [{"address": "QD:RB"}, {"address": "QD:RB2", "calibration": OTHER_CAL}],
            "element": "QD",
            "engine": GRADIENT,
            "calibration": CAL,
        }
    ]


def test_two_readings_of_one_quantity_become_two_reads(tmp_path: Path) -> None:
    root = _moved(tmp_path, _tree(BPM, {**BPM, "address": "BPM1:X2"}))
    [record] = _stated(root, LAYER)[0]["wiring"]
    assert record["reads"] == [{"address": "BPM1:X"}, {"address": "BPM1:X2"}]


def test_a_readback_that_states_no_weights_has_those_of_its_setpoint(tmp_path: Path) -> None:
    root = _moved(tmp_path, _tree(QF_RB, {**QF, "slices": HALVES}))
    served = _served(root)
    assert _weights(served["QF:RB"]) == _weights(served["QF:SP"]) == [("QFA", 0.5), ("QFB", 0.5)]


def test_a_record_that_names_no_quantity_keeps_its_channel(tmp_path: Path) -> None:
    root = _moved(tmp_path, _tree({"address": "QD:SP"}, QF))
    assert _stated(root, LAYER)[0]["wiring"][0] == {"inputs": [{"address": "QD:SP"}]}


def test_channels_of_one_quantity_on_two_nodes_are_two_records(tmp_path: Path) -> None:
    root = _moved(tmp_path, _tree(QD, {**QD_RB, "address": "BPM1:X"}))
    first, second = _stated(root, LAYER)[0]["wiring"]
    assert (first["inputs"], second["reads"]) == ([{"address": "QD:SP"}], [{"address": "BPM1:X"}])


# -- what stays -----------------------------------------------------------------


@pytest.mark.parametrize(
    "readback",
    [
        {**QF_RB, "slices": [{"element": "QFA", "weight": 2.0}, {"element": "QFB"}]},
        {**QF_RB, "slices": ["QFA", "QFB"]},
    ],
)
def test_a_readback_with_other_slices_than_its_setpoint_stays_with_it(
    tmp_path: Path, readback: dict[str, Any]
) -> None:
    _kept(tmp_path, _tree({**QF, "slices": HALVES}, readback, QD), "QF:RB", "QF:SP")


def test_readings_without_a_setpoint_whose_slices_differ_stay(tmp_path: Path) -> None:
    tree = _tree({**QF_RB, "slices": HALVES}, {**QF, "address": "QF:RB3"}, QD)
    tree[CHANNELS].append(_on("QF:RB3", "SR/QF"))
    _kept(tmp_path, tree, "QF:RB", "QF:RB3")


@pytest.mark.parametrize("second", [TRIM, {**TRIM, "address": "FAR:SP"}], ids=["one", "two"])
@pytest.mark.parametrize("where", ["file", "layer", "hand"])
def test_two_setpoints_of_one_quantity_stay_everywhere(
    tmp_path: Path, second: dict[str, Any], where: str
) -> None:
    """On one node or on two, in one file or in two; the readings of the quantity stay too."""
    reading = {**QD_RB, "address": "BPM1:X2"}  # on a third node
    tree = _tree(QD, QD_RB, reading, BPM, *([second] if where == "file" else []))
    if where == "layer":
        tree[OTHER] = [{"name": "SR", "wiring": [second]}]
    elif where == "hand":
        tree[MODELS].append({"name": "SR", "wiring": [second]})
    _kept(tmp_path, tree, "QD:SP", "QD:RB", "BPM1:X2", second["address"])


def test_a_setpoint_of_one_of_the_slices_of_another_stays_with_it(tmp_path: Path) -> None:
    half = {"address": "FAR:SP", "element": "QFB", "engine": GRADIENT}
    _kept(tmp_path, _tree(QF, half, QD), "FAR:SP", "QF:SP")


def test_two_setpoints_of_one_signal_are_two_settings(tmp_path: Path) -> None:
    signal = {"element": "QD", "engine": {"signal": "trigger"}}
    tree = _tree({"address": "QD:SP", **signal}, {"address": "FAR:SP", **signal})
    assert len(_stated(_moved(tmp_path, tree), LAYER)[0]["wiring"]) == 2


@pytest.mark.parametrize(
    "stated",
    [
        [{**BPM, "unit": "mm"}],
        [{**BPM, "calibration": None}],
        [BPM, dict(BPM)],
        [{**BPM, "address": "NOBODY:X"}],
        [{"address": "BPM1:X"}, {"address": "BPM1:X2"}],
        [{**BPM, "address": "SPLIT:X"}],
    ],
)
def test_a_record_the_build_would_refuse_stays(tmp_path: Path, stated: list[Any]) -> None:
    split = {"id": "SPLIT:X", "on": {"device": "SR/QD", "place": "SR"}}
    tree = _tree(*stated, QD, channels=[split])
    _kept(tmp_path, tree, *(entry["address"] for entry in stated))


def test_two_quantities_whose_ids_would_be_one_stay(tmp_path: Path) -> None:
    other = {**QF_RB, "slices": [{"element": "QFA"}, {"element": "QFC"}]}
    _kept(tmp_path, _tree(QF, other, QD), "QF:RB", "QF:SP")


def test_a_record_in_the_new_form_keeps_the_rest_of_its_quantity(tmp_path: Path) -> None:
    new = {"inputs": [{"address": "QD:SP"}], "element": "QD", "engine": GRADIENT}
    root = _kept(tmp_path, _tree(new, QD_RB, BPM), "QD:RB")
    assert _stated(root, LAYER)[0]["wiring"][0] == new


# -- channels on no node --------------------------------------------------------

LOOSE = {"address": "LOOSE:SP", "element": "QD", "engine": STEERING}


def test_a_wired_channel_on_no_node_is_given_a_device(tmp_path: Path) -> None:
    readback = {**LOOSE, "address": "LOOSE:RB"}
    channels = [{"id": "LOOSE:RB"}, {"id": "LOOSE:SP", "role": "setpoint"}]
    root = _moved(tmp_path, _tree(readback, LOOSE, channels=channels))

    assert _stated(root, DEVICES)[-1] == {
        "id": "SR/LOOSE:SP",
        "description": "Holds LOOSE:RB, LOOSE:SP, which no layer places on a device or place.",
    }
    nodes = {channel["id"]: channel.get("on") for channel in _stated(root, CHANNELS)}
    assert nodes["LOOSE:RB"] == nodes["LOOSE:SP"] == {"device": "SR/LOOSE:SP"}
    assert _served(root)["LOOSE:SP"]["direction"] == "write"


def test_an_imported_channel_is_placed_by_a_fix(tmp_path: Path) -> None:
    tree = _tree(BPM, LOOSE)
    tree["imported/mml/channels.yaml"] = [{"id": "LOOSE:SP", "role": "setpoint"}]
    del tree[DEVICES]
    root = _moved(tmp_path, tree)

    [fix] = _fixes(root)
    assert (fix["op"], fix["kind"], fix["id"]) == ("set", "channel", "LOOSE:SP")
    assert fix["fields"] == {"on": {"device": "SR/LOOSE:SP"}}
    assert [device["id"] for device in _stated(root, DEVICES)] == ["SR/LOOSE:SP"]
    assert _served(root)["LOOSE:SP"]["on"] == {"device": "SR/LOOSE:SP"}


@pytest.mark.parametrize("op", ["set", "add"])
def test_a_channel_a_fix_states_is_placed_in_that_fix(tmp_path: Path, op: str) -> None:
    stated = {"set": "fields", "add": "record"}[op]
    fix = {"op": op, "kind": "channel", "id": "LOOSE:SP", stated: {"role": "setpoint"}, "why": "."}
    tree = _tree(BPM, LOOSE, fixes=[fix])
    if op == "set":
        tree["imported/mml/channels.yaml"] = [{"id": "LOOSE:SP"}]
    [fix] = _fixes(_moved(tmp_path, tree))
    assert fix[stated] == {"role": "setpoint", "on": {"device": "SR/LOOSE:SP"}}
    _served(tmp_path / "facility")


def test_a_channel_two_models_wire_is_given_one_device(tmp_path: Path) -> None:
    tree = _tree(LOOSE, channels=[{"id": "LOOSE:SP", "role": "setpoint"}])
    tree[MODELS][0]["wiring"] = [LQ, {**LOOSE, "element": "Q2"}]
    root = _moved(tmp_path, tree)
    assert [d["id"] for d in _stated(root, DEVICES)][-1] == "LINE/LOOSE:SP"
    assert _served(root)["LOOSE:SP"]["on"] == {"device": "LINE/LOOSE:SP"}


@pytest.mark.parametrize("reason", ["device", "other-model"])
def test_a_channel_that_cannot_be_placed_stays(tmp_path: Path, reason: str) -> None:
    tree = _tree(LOOSE, QD, channels=[{"id": "LOOSE:SP", "role": "setpoint"}])
    stays = ["LOOSE:SP"]
    if reason == "device":
        tree[DEVICES].append({"id": "SR/LOOSE:SP"})
    else:
        tree[MODELS][0]["wiring"] = [LQ, {**LOOSE, "unit": "A"}]
        stays *= 2
    before = _write(tmp_path / "facility", tree) / CHANNELS
    text = before.read_bytes()
    _kept(tmp_path, tree, *stays)
    assert before.read_bytes() == text


# -- one quantity in several files ----------------------------------------------


def test_what_a_file_states_for_the_address_alone_becomes_a_fix(tmp_path: Path) -> None:
    hand = [
        {"address": "QD:SP", "calibration": CAL},
        {"address": "QF:RB", "calibration": OTHER_CAL},
        {"address": "BPM1:X", "also": ["RACK:A"]},
    ]
    root = _moved(tmp_path, _tree(QF, QF_RB, QD, BPM, hand=hand))

    assert _stated(root, MODELS)[0] == {"name": "SR", "wiring": []}
    assert {fix["id"]: (fix["fields"], fix.get("was")) for fix in _fixes(root)} == {
        QD_ID: ({"calibration": CAL}, None),
        QF_ID: (
            {"reads": [{"address": "QF:RB", "calibration": OTHER_CAL}]},
            _was("reads", [{"address": "QF:RB"}]),
        ),
        BPM_ID: (
            {"reads": [{"address": "BPM1:X", "also": ["RACK:A"]}]},
            _was("reads", [{"address": "BPM1:X"}]),
        ),
    }
    served = _served(root)
    assert served["QD:SP"]["calibration"] == CAL
    assert served["QF:RB"]["calibration"] == OTHER_CAL
    assert served["QF:SP"].get("calibration") is None
    assert served["BPM1:X"]["also"] == ["RACK:A"]


def test_what_a_layer_states_for_an_authored_address_joins_the_authored_record(
    tmp_path: Path,
) -> None:
    """The build takes no fix of a record only a person wrote."""
    tree = _authored(QD, {**BPM, "also": ["RACK:A"]})
    tree[LAYER] = [
        {
            "name": "SR",
            "wiring": [{"address": "QD:SP", "calibration": CAL}, {"address": "BPM1:X"}],
        }
    ]
    root = _moved(tmp_path, tree)
    assert not (root / FIXES).exists()
    assert _served(root)["QD:SP"]["calibration"] == CAL
    assert _served(root)["BPM1:X"]["also"] == ["RACK:A"]


def test_two_files_that_contradict_each_other_keep_the_quantity(tmp_path: Path) -> None:
    hand = [{"address": "QD:SP", "calibration": OTHER_CAL}]
    _kept(tmp_path, _tree({**QD, "calibration": CAL}, BPM, hand=hand), "QD:SP", "QD:SP")


def test_an_address_two_files_wire_to_two_elements_stays(tmp_path: Path) -> None:
    _kept(tmp_path, _tree(QD, BPM, hand=[{**QD, "element": "QFA"}]), "QD:SP", "QD:SP")


def test_a_layer_and_a_person_may_each_state_channels_of_a_quantity(tmp_path: Path) -> None:
    tree = _tree({**QF, "slices": HALVES, "calibration": CAL}, QD, BPM, hand=[QF_RB, QD_RB])
    tree[OTHER] = [{"name": "SR", "wiring": [QD_RB, {**BPM, "calibration": CAL}]}]
    root = _moved(tmp_path, tree)
    assert not (root / FIXES).exists()
    served = _served(root)
    assert served["QF:RB"]["calibration"] == CAL
    assert _weights(served["QF:RB"]) == [("QFA", 0.5), ("QFB", 0.5)]
    assert served["BPM1:X"]["calibration"] == CAL
    assert [entry["address"] for entry in served.values() if entry["direction"] == "read"] == [
        *("BPM1:X", "QD:RB", "QF:RB")
    ]


# -- fixes ----------------------------------------------------------------------


def test_the_fixes_of_one_quantity_become_one_fix(tmp_path: Path) -> None:
    described = {"op": "set", "kind": "channel", "id": "QD:SP", "fields": {"unit": "A"}, "why": "."}
    fixes = [
        _set("QD:SP", {"calibration": OTHER_CAL}, "Measured.", was=_was("calibration", CAL)),
        described,
        _set("BPM1:X", {"also": ["RACK:A"]}, "The rack serves it too."),
        _set("QD:RB", {"also": ["QD:RB2"]}, "It has a second name."),
    ]
    tree = _tree({**QD, "calibration": CAL}, {**QD_RB, "calibration": CAL}, BPM, fixes=fixes)
    tree["imported/mml/channels.yaml"] = [{"id": "QD:SP"}]
    root = _moved(tmp_path, tree)

    first, second, third = _fixes(root)
    assert first == {
        "op": "set",
        "kind": "wiring",
        "id": QD_ID,
        "fields": {
            "calibration": OTHER_CAL,
            "reads": [{"address": "QD:RB", "also": ["QD:RB2"], "calibration": CAL}],
        },
        "was": {"calibration": {"mml": CAL}, "reads": {"mml": [{"address": "QD:RB"}]}},
        "why": "Measured. It has a second name.",
    }
    assert (second, third["id"]) == (described, BPM_ID)
    served = _served(root)
    assert served["QD:SP"]["calibration"] == OTHER_CAL
    # The fix was of the setpoint alone: the readback converts as it did.
    assert served["QD:RB"]["calibration"] == CAL


def test_a_readback_that_states_no_calibration_follows_the_fix_of_its_setpoint(
    tmp_path: Path,
) -> None:
    fix = _set("QD:SP", {"calibration": OTHER_CAL}, was=_was("calibration", CAL))
    root = _moved(tmp_path, _tree({**QD, "calibration": CAL}, QD_RB, fixes=[fix]))
    assert [fix["fields"] for fix in _fixes(root)] == [{"calibration": OTHER_CAL}]
    assert _served(root)["QD:RB"]["calibration"] == OTHER_CAL


@pytest.mark.parametrize("was", [BOTH, [{"element": "QFA", "weight": 1.0}, {"element": "QFB"}]])
def test_a_fix_of_the_setpoints_slices_is_of_the_record(tmp_path: Path, was: list[Any]) -> None:
    fix = _set("QF:SP", {"slices": HALVES}, was=_was("slices", was))
    root = _moved(tmp_path, _tree(QF, QF_RB, fixes=[fix]))
    [fix] = _fixes(root)
    assert (fix["id"], fix["fields"], fix["was"]) == (
        QF_ID,
        {"slices": HALVES},
        _was("slices", BOTH),
    )
    served = _served(root)
    assert _weights(served["QF:RB"]) == _weights(served["QF:SP"]) == [("QFA", 0.5), ("QFB", 0.5)]


def test_a_was_that_lists_the_addresses_in_another_order_is_true(tmp_path: Path) -> None:
    fix = _set("BPM1:X", {"also": ["RACK:A"]}, was=_was("also", ["RACK:B", "RACK:A"]))
    tree = _tree({**BPM, "also": ["RACK:A", "RACK:B"]}, fixes=[fix])
    assert _served(_moved(tmp_path, tree))["BPM1:X"]["also"] == ["RACK:A"]


def test_a_fix_that_states_what_its_layer_does_still_stands(tmp_path: Path) -> None:
    fix = _set("QD:SP", {"calibration": CAL}, was=_was("calibration", CAL))
    root = _moved(tmp_path, _tree({**QD, "calibration": CAL}, QD_RB, hand=[QF], fixes=[fix]))
    [fix] = _fixes(root)
    assert fix["id"] == QD_ID
    assert (fix["fields"], fix["was"]) == ({"calibration": CAL}, _was("calibration", CAL))


def test_a_fix_over_layers_that_disagree_names_what_each_holds(tmp_path: Path) -> None:
    fix = _set(
        "QD:SP",
        {"calibration": STALE},
        was={"calibration": {"mml": CAL, "other": OTHER_CAL}},
    )
    tree = _tree({**QD, "calibration": CAL}, QD_RB, fixes=[fix])
    tree[OTHER] = [{"name": "SR", "wiring": [{**QD, "calibration": OTHER_CAL}]}]
    root = _moved(tmp_path, tree)
    assert _fixes(root)[0]["was"] == fix["was"]
    assert _served(root)["QD:RB"]["calibration"] == STALE


def test_a_fix_of_a_reading_two_layers_wire_states_it_once(tmp_path: Path) -> None:
    tree = _tree(QD, QD_RB, fixes=[_set("QD:RB", {"also": ["QD:RB2"]})])
    tree[OTHER] = [{"name": "SR", "wiring": [QD, QD_RB]}]
    root = _moved(tmp_path, tree)
    [fix] = _fixes(root)
    assert fix["fields"] == {"reads": [{"address": "QD:RB", "also": ["QD:RB2"]}]}
    assert set(fix["was"]["reads"]) == {"mml", "other"}
    assert _served(root)["QD:RB"]["also"] == ["QD:RB2"]


def test_a_fix_over_what_a_person_states_for_the_address_alone_stands(tmp_path: Path) -> None:
    fix = _set("QD:SP", {"calibration": OTHER_CAL}, was=_was("calibration", CAL, "authored"))
    hand = [{"address": "QD:SP", "calibration": CAL}]
    root = _moved(tmp_path, _tree(QD, hand=hand, fixes=[fix]))
    [fix] = _fixes(root)
    assert "was" not in fix and fix["fields"] == {"calibration": OTHER_CAL}


def test_a_dropped_readback_leaves_the_records_reads(tmp_path: Path) -> None:
    root = _moved(tmp_path, _tree(QD, QD_RB, fixes=[_fix("drop", "QD:RB", "Not connected.")]))
    [fix] = _fixes(root)
    assert (fix["op"], fix["id"], fix["fields"]) == ("set", QD_ID, {"reads": []})
    assert (fix["was"], fix["why"]) == (_was("reads", [{"address": "QD:RB"}]), "Not connected.")
    assert sorted(_served(root)) == ["QD:SP"]


def test_drops_of_every_channel_drop_the_record(tmp_path: Path) -> None:
    fixes = [_fix("drop", "QD:SP", "It is gone."), _fix("drop", "QD:RB", "Its readback too.")]
    root = _moved(tmp_path, _tree(QD, QD_RB, BPM, fixes=fixes))
    assert _fixes(root) == [
        {"op": "drop", "kind": "wiring", "id": QD_ID, "why": "It is gone. Its readback too."}
    ]
    assert sorted(_served(root)) == ["BPM1:X"]


def test_a_dropped_second_setpoint_leaves_one(tmp_path: Path) -> None:
    tree = _tree(QD, fixes=[_fix("drop", "TRIM:SP")])
    tree[OTHER] = [{"name": "SR", "wiring": [TRIM]}]
    assert sorted(_served(_moved(tmp_path, tree))) == ["QD:SP"]


def test_a_dropped_channel_leaves_its_record_without_it(tmp_path: Path) -> None:
    """A dropped channel took its own record along; a joined record has to let go of it."""
    drop = {"op": "drop", "kind": "channel", "id": "QD:RB", "why": "Not connected."}
    tree = _tree(QD, QD_RB, BPM, fixes=[drop])
    tree["imported/mml/channels.yaml"] = [_on("QD:RB", "SR/QD")]
    root = _moved(tmp_path, tree)
    kept, fix = _fixes(root)
    assert kept == drop
    assert (fix["id"], fix["fields"], fix["why"]) == (
        QD_ID,
        {"reads": []},
        "The channel QD:RB is dropped.",
    )
    assert sorted(_served(root)) == ["BPM1:X", "QD:SP"]


def test_an_authored_record_lets_go_of_a_dropped_channel(tmp_path: Path) -> None:
    drops = [
        {"op": "drop", "kind": "channel", "id": address, "why": "."}
        for address in ("QD:RB", "BPM1:X")
    ]
    tree = _authored(QD, QD_RB, BPM, fixes=drops)
    tree["imported/mml/channels.yaml"] = [_on("QD:RB", "SR/QD"), _on("BPM1:X", "SR/BPM1")]
    root = _moved(tmp_path, tree)
    assert _fixes(root) == drops
    assert sorted(_served(root)) == ["QD:SP"]


@pytest.mark.parametrize(
    ("fixes", "stays"),
    [
        ([_set("QD:SP", {"calibration": OTHER_CAL}, was=_was("calibration", STALE))], "QD"),
        ([_set("QD:SP", {"calibration": OTHER_CAL})], "QD"),
        ([_set("BPM1:X", {"also": ["RACK:A"]}, was=_was("also", ["RACK:B"]))], "BPM"),
        ([_set("BPM1:X", {"calibration": gain}) for gain in (CAL, OTHER_CAL)], "BPM"),
        ([_fix("set", "QD:SP")], "QD"),
        ([_set("QD:SP", {"element": "QFA"}, was=_was("element", "QD"))], "QD"),
        ([_set("QF:SP", {"slices": BOTH[::-1]}, was=_was("slices", BOTH))], "QF"),
        ([_set("QF:SP", {"slices": BOTH[:1]}, was=_was("slices", BOTH))], "QF"),
        ([_set("QF:RB", {"slices": HALVES}, was=_was("slices", BOTH))], "QF"),
        ([_fix("drop", "QD:SP")], "QD"),
        ([_fix("add", "QD:SP", record=_wired(QD))], "QD"),
        ([_fix("add", "TRIM:SP", record=_wired(TRIM))], "QD"),
        ([_fix("add", "QD:RB2", record={**_wired(QD_RB), "address": "QD:RB9"})], "QD-RB2"),
    ],
    ids=[
        *("stale-was", "missing-was", "was-of-nothing", "two-fixes", "no-fields", "element"),
        *("slices-turned", "other-slices", "slices-of-a-reading"),
        *("setpoint-with-a-calibration-its-reading-lacks", "added-twice", "second-setpoint"),
        "another-address",
    ],
)
def test_a_fix_the_files_do_not_decide_keeps_its_quantity(
    tmp_path: Path, fixes: list[dict[str, Any]], stays: str
) -> None:
    held = {"QD": ["QD:SP", "QD:RB"], "QF": ["QF:SP", "QF:RB"], "BPM": ["BPM1:X"]}
    tree = _tree({**QD, "calibration": CAL}, QD_RB, QF, QF_RB, BPM, fixes=fixes)
    _kept(tmp_path, tree, *held[stays.partition("-")[0]])


def test_a_fix_of_an_authored_record_keeps_its_quantity(tmp_path: Path) -> None:
    fixes = [_set("QD:SP", {"calibration": CAL}), _fix("add", "BPM1:X2", record=_wired(BPM))]
    _kept(tmp_path, _authored(QD, BPM, QF, fixes=fixes), "BPM1:X", "QD:SP")


def test_a_fix_of_an_address_no_file_wires_is_left(tmp_path: Path) -> None:
    fixes = [_set("GONE:SP", {"calibration": CAL}), _fix("drop", QD_ID)]
    _kept(tmp_path, _tree(QD, fixes=fixes))


# -- fixes that add -------------------------------------------------------------


def test_an_added_reading_of_a_stated_quantity_joins_its_reads(tmp_path: Path) -> None:
    fixes = [_fix("add", "QD:RB", "Missing.", record={**QD_RB, "calibration": CAL})]
    root = _moved(tmp_path, _tree(QD, fixes=fixes))
    assert _fixes(root) == [
        {
            "op": "set",
            "kind": "wiring",
            "id": QD_ID,
            "fields": {"reads": [{"address": "QD:RB", "calibration": CAL}]},
            "why": "Missing.",
        }
    ]
    assert _served(root)["QD:RB"]["calibration"] == CAL


def test_an_added_setpoint_of_a_quantity_layers_read_joins_as_its_input(tmp_path: Path) -> None:
    tree = _tree(QD_RB, fixes=[_fix("add", "QD:SP", record=_wired(QD, calibration=CAL))])
    served = _served(_moved(tmp_path, tree))
    assert (served["QD:SP"]["direction"], served["QD:RB"]["calibration"]) == ("write", CAL)


def test_added_channels_of_one_quantity_become_one_record(tmp_path: Path) -> None:
    fixes = [
        _fix("add", "QD:SP", "The import misses it.", record=_wired(QD, calibration=CAL)),
        _fix("add", "QD:RB", "And its readback.", record=_wired(QD, calibration=OTHER_CAL)),
    ]
    root = _moved(tmp_path, _tree(BPM, fixes=fixes))
    assert _fixes(root) == [
        {
            "op": "add",
            "kind": "wiring",
            "id": QD_ID,
            "record": {
                "inputs": [{"address": "QD:SP"}],
                "reads": [{"address": "QD:RB", "calibration": OTHER_CAL}],
                "element": "QD",
                "engine": GRADIENT,
                "calibration": CAL,
            },
            "why": "The import misses it. And its readback.",
        }
    ]
    assert _served(root)["QD:RB"]["calibration"] == OTHER_CAL


def test_an_added_channel_moves_where_every_record_is_in_the_new_form(tmp_path: Path) -> None:
    def new(side: str, entry: dict[str, Any]) -> dict[str, Any]:
        return {side: [{"address": entry["address"]}], **_wired(entry)}

    tree = _tree(new("reads", BPM), fixes=[_fix("add", "QD:SP", record=_wired(QD))])
    tree[MODELS][0]["wiring"] = [new("inputs", LQ)]
    root = _write(tmp_path / "facility", tree)
    assert _old(root) == []
    assert _apply(root) == [FIXES]
    [fix] = _fixes(root)
    assert (fix["op"], fix["id"]) == ("add", QD_ID)
    assert fix["record"] == new("inputs", QD)
    assert _served(root)["QD:SP"]["direction"] == "write"


def test_added_setpoints_of_one_quantity_stay(tmp_path: Path) -> None:
    fixes = [_fix("add", a, record=_wired(QD)) for a in ("QD:SP", "TRIM:SP")]
    _kept(tmp_path, _tree(BPM, fixes=fixes))


def test_an_added_channel_on_no_node_is_given_a_device(tmp_path: Path) -> None:
    fixes = [_fix("add", "LOOSE:SP", record=_wired(LOOSE))]
    tree = _tree(BPM, fixes=fixes, channels=[{"id": "LOOSE:SP", "role": "setpoint"}])
    served = _served(_moved(tmp_path, tree))
    assert served["LOOSE:SP"]["on"] == {"device": "SR/LOOSE:SP"}


def test_the_wiring_of_a_model_a_fix_adds_moves_in_the_fix(tmp_path: Path) -> None:
    record = {"engine": "pyat", "wiring": [QD, QD_RB]}
    fix = {"op": "add", "kind": "model", "id": "SR", "record": record, "why": "A new ring."}
    tree = _tree(fixes=[_fix("drop", "GONE:X"), fix])
    del tree[LAYER], tree[FIXES]["fixes"][0]
    root = _moved(tmp_path, tree)
    [fix] = _fixes(root)
    assert fix["record"]["wiring"] == [
        {
            "inputs": [{"address": "QD:SP"}],
            "reads": [{"address": "QD:RB"}],
            "element": "QD",
            "engine": GRADIENT,
        }
    ]
    assert sorted(_served(root)) == ["QD:RB", "QD:SP"]


# -- the text -------------------------------------------------------------------

HAND_MODELS = """\
---
# The ring's model, kept by hand.
- name: SR
  engine: "pyat"   # the shipped engine
  deck: 'simulation/decks/sr.json'
  wiring:
    # The focusing family: one supply, two halves.
    - address: QF:SP
      slices: [{element: QFA}, {element: QFB}]
      engine: {attribute: PolynomB, index: 1}
      calibration: &cal
        curve: {linear: {gain: 1e-3, offset: -9.900000000000001e-05}}
    # The defocusing quadrupole.
    - address: QD:SP   # set by the operator
      element: "QD"
      engine: {attribute: PolynomB, index: 1}   # the gradient
      calibration: *cal

    # Its readback, on the rack.
    - address: QD:RB  # slow
      element: QD
      engine: {attribute: PolynomB, index: 1}  # the same quantity
      calibration: {curve: {linear: {gain: 1.0E-3, offset: -9.900000000000001e-05}}}
    # Two supplies in series.
    - address: BPM1:X
      element: QS
      engine: {attribute: PolynomB, index: 1}
    - {address: BPM1:X2, element: BPM1, also: ['RACK:A'], engine: {axis: x}}  # the monitor
    # A channel nobody placed.
    - engine: {attribute: PolynomB, index: 1}
      address: LOOSE:RB
      element: BPM1
      # The curve of 2019 µm.
      calibration:
        curve:
          linear:
            gain: 0.5
            # No offset.
            offset: 0.0
      # Checked.
# The transfer line.
- name: LINE
  wiring:
  -   address: LQ:SP
      element: Q1
      engine:
          attribute: PolynomB
          index: 1
"""

HAND_MODELS_AFTER = """\
---
# The ring's model, kept by hand.
- name: SR
  engine: "pyat"   # the shipped engine
  deck: 'simulation/decks/sr.json'
  wiring:
    # The focusing family: one supply, two halves.
    - inputs:
        - {address: QF:SP}
      slices: [{element: QFA}, {element: QFB}]
      engine: {attribute: PolynomB, index: 1}
      calibration: &cal
        curve: {linear: {gain: 1e-3, offset: -9.900000000000001e-05}}
    # The defocusing quadrupole.
    # Its readback, on the rack.
    # the same quantity
    - inputs:
        - {address: QD:SP}   # set by the operator
      reads:
        - {address: QD:RB, calibration: {curve: {linear: {gain: 1.0E-3, offset: -9.900000000000001e-05}}}}  # slow
      element: "QD"
      engine: {attribute: PolynomB, index: 1}   # the gradient
      calibration: *cal
    # Two supplies in series.
    - reads:
        - {address: BPM1:X}
      element: QS
      engine: {attribute: PolynomB, index: 1}
    # the monitor
    - reads:
        - {address: BPM1:X2, also: ['RACK:A']}
      element: BPM1
      engine: {axis: x}
    # A channel nobody placed.
    - engine: {attribute: PolynomB, index: 1}
      reads:
        - {address: LOOSE:RB}
      element: BPM1
      # The curve of 2019 µm.
      calibration:
        curve:
          linear:
            gain: 0.5
            # No offset.
            offset: 0.0
      # Checked.
# The transfer line.
- name: LINE
  wiring:
  - inputs:
      - {address: LQ:SP}
    element: Q1
    engine:
        attribute: PolynomB
        index: 1
"""

LONG_LABEL = "A loose readback with a rather long label, longer than one line of a file"
HAND_CHANNELS = f"""\
# Channels, kept by hand.
- {{id: QF:SP, role: setpoint, 'on': {{device: SR/QF}}}}   # focusing
- {{id: QD:SP, role: setpoint, on: {{device: SR/QD}}}}
- {{id: QD:RB, on: {{device: SR/QD}}}}
- {{id: BPM1:X, on: {{device: SR/QS}}}}
- {{id: BPM1:X2, on: {{device: SR/BPM1}}}}
- {{id: RACK:A, on: {{device: SR/BPM1}}}}
- {{id: LQ:SP, role: setpoint, on: {{device: LINE/Q1}}}}
# No one placed this one.
- {{id: LOOSE:RB, label: "{LONG_LABEL}", unit: mm}}  # yet
- id: OTHER:1
  description: >-
    A folded description that
    spans two lines.
"""
HAND_DEVICES = """\
# Devices.
- {id: SR/QF}
- {id: SR/QD}   # defocusing

- {id: SR/BPM1}
# The end.
"""
HAND = {MODELS: HAND_MODELS, CHANNELS: HAND_CHANNELS, DEVICES: HAND_DEVICES}


def test_a_hand_kept_file_changes_in_its_wiring_records_alone(tmp_path: Path) -> None:
    root = _write(tmp_path, HAND)
    assert _apply(root) == [CHANNELS, DEVICES, MODELS]

    assert (root / MODELS).read_text(encoding="utf-8") == HAND_MODELS_AFTER
    placed = HAND_CHANNELS.replace("unit: mm}", "unit: mm, 'on': {device: 'SR/LOOSE:RB'}}")
    assert (root / CHANNELS).read_text(encoding="utf-8") == placed
    devices = (root / DEVICES).read_text(encoding="utf-8")
    assert devices.startswith(HAND_DEVICES)
    assert read_yaml(devices.removeprefix(HAND_DEVICES)) == [
        {
            "id": "SR/LOOSE:RB",
            "description": "Holds LOOSE:RB, which no layer places on a device or place.",
        }
    ]
    _served(root)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("ended", [True, False])
def test_line_ends_are_kept(tmp_path: Path, newline: str, ended: bool) -> None:
    def written(text: str) -> str:
        return (text if ended else text.removesuffix("\n")).replace("\n", newline)

    root = _write(tmp_path, {rel: written(text) for rel, text in HAND.items()})
    _apply(root)
    assert (root / MODELS).read_bytes().decode("utf-8") == written(HAND_MODELS_AFTER)
    for rel in (CHANNELS, DEVICES):
        text = (root / rel).read_bytes().decode("utf-8")
        assert text.endswith(newline) is ended
        assert text.count("\n") == text.count(newline)


def test_a_block_channel_record_gains_its_node_below_its_own_lines(tmp_path: Path) -> None:
    channels = "- id: LOOSE:SP\n  role: setpoint  # written\n# The next.\n- id: OTHER:1\n"
    tree = {**_authored(LOOSE), CHANNELS: channels, FIXES: "fixes: []  # none yet\n"}
    tree[MODELS].pop()
    root = _moved(tmp_path, tree)
    assert (root / CHANNELS).read_text(encoding="utf-8") == channels.replace(
        "written\n", "written\n  'on': {device: 'SR/LOOSE:SP'}\n"
    )


WIRING = """\
- name: SR
  wiring:
"""


def test_an_address_with_a_comma_reads_back_as_written(tmp_path: Path) -> None:
    tree = _tree({**QD, "address": "Q,1:SP"}, {**QD_RB, "address": "Q,1:RB"})
    tree[CHANNELS] = [
        *RECORDS,
        _on("Q,1:SP", "SR/QD", role="setpoint"),
        _on("Q,1:RB", "SR/QD"),
    ]
    assert sorted(_served(_moved(tmp_path, tree))) == ["Q,1:RB", "Q,1:SP"]


ANCHOR_FIRST = f"""\
{WIRING}\
  - address: QD:RB
    element: QD
    engine: {{attribute: PolynomB, index: 1}}
    calibration: &curve {{curve: {{linear: {{gain: 0.02, offset: 0.0}}}}}}
  - address: QF:SP
    slices: [{{element: QFA}}, {{element: QFB}}]
    engine: {{attribute: PolynomB, index: 1}}
    calibration: *curve
  - address: QD:SP
    element: QD
    engine: {{attribute: PolynomB, index: 1}}
    calibration: {{curve: {{linear: {{gain: 0.01, offset: 0.0}}}}}}
"""


def test_an_anchor_that_moves_with_its_channel_still_reads(tmp_path: Path) -> None:
    served = _served(_moved(tmp_path, {**_tree(), LAYER: ANCHOR_FIRST}))
    calibrations = {address: entry["calibration"] for address, entry in served.items()}
    assert calibrations == {"QD:RB": OTHER_CAL, "QF:SP": OTHER_CAL, "QD:SP": CAL}


def test_an_alias_whose_anchor_went_with_a_joined_record_is_written_out(tmp_path: Path) -> None:
    layer = ANCHOR_FIRST.replace("gain: 0.02", "gain: 0.01").replace(
        "- address: QD:RB", "- &x\n    address: QD:RB"
    )
    lines = layer.splitlines(keepends=True)
    moved = [*lines[:2], *lines[-4:], *lines[2:-4]]  # the readback, and its anchor, come last
    moved += ["  - address: BPM1:X\n", "    element: B\n", "    calibration: *curve\n"]
    root = _moved(tmp_path, {**_tree(), LAYER: "".join(moved)})
    text = (root / LAYER).read_text(encoding="utf-8")
    assert "curve" in text and "*curve" not in text
    assert {str(entry["calibration"]) for entry in _served(root).values()} == {str(CAL)}


def test_an_anchor_and_its_alias_stay_where_both_records_are_kept(tmp_path: Path) -> None:
    kept = [
        "    # Measured on the bench.\n",
        "    calibration: &curve {curve: {linear: {gain: 0.01, offset: 0.0}}}\n",
        "    # The same magnet type as QF.\n",
        "    calibration: *curve\n",
    ]
    layer = (
        f"{WIRING}  - address: QF:SP\n    element: QF\n{kept[0]}{kept[1]}"
        f"  - address: QD:SP\n    element: QD\n{kept[2]}{kept[3]}"
        "  - address: QD:RB\n    element: QD\n"
    )
    root = _moved(tmp_path, {**_tree(), LAYER: layer})
    text = (root / LAYER).read_text(encoding="utf-8")
    assert all(line in text for line in kept)
    assert _served(root)["QD:RB"]["calibration"] == CAL


COMMENTED_FIXES = """\
fixes:
  # Both are read by the rack.
  - op: set  # by the magnet group
    kind: wiring
    id: SR/QD:RB
    fields:
      also:
        # Seen in 2019.
        - QD:RB2
    # Asked on the floor.
    why: >-
      The rack serves it
      too.
  # Another record.
  - {op: set, kind: channel, id: BPM1:X, fields: {unit: mm}, why: &seen Seen.}
  # Its setpoint.
  - op: set
    kind: wiring
    id: SR/QD:SP  # the supply
    fields: {calibration: {curve: {linear: {gain: 0.01, offset: 0.0}}}}
    why: &panel Read off the panel.  # see the logbook
  - {op: set, kind: channel, id: QD:RB, fields: {description: *panel}, why: *seen}
"""


def test_a_rewritten_fix_keeps_every_comment(tmp_path: Path) -> None:
    tree = {**_tree(QD, QD_RB, QF), FIXES: COMMENTED_FIXES}
    tree["imported/mml/channels.yaml"] = [{"id": "BPM1:X"}, {"id": "QD:RB"}]
    root = _moved(tmp_path, tree)
    assert (
        (root / FIXES).read_text(encoding="utf-8")
        == """\
fixes:
  # Both are read by the rack.
  # Seen in 2019.
  # Its setpoint.
  # the supply
  # see the logbook
  - op: set  # by the magnet group
    kind: wiring
    id: SR/SR/QD/QD.PolynomB[1]
    fields: {calibration: {curve: {linear: {gain: 0.01, offset: 0.0}}}, reads: [{address: 'QD:RB', also: ['QD:RB2']}]}
    was: {reads: {mml: [{address: 'QD:RB'}]}}
    # Asked on the floor.
    why: The rack serves it too. Read off the panel.
  # Another record.
  - {op: set, kind: channel, id: BPM1:X, fields: {unit: mm}, why: &seen Seen.}
  - {op: set, kind: channel, id: QD:RB, fields: {description: Read off the panel.}, why: *seen}
"""
    )
    _served(root)


def test_a_fix_written_on_one_line_is_written_a_key_to_a_line(tmp_path: Path) -> None:
    fixes = "fixes:\n- {op: drop, kind: wiring, id: 'SR/QD:RB', why: 'Gone: for good.'}  # now\n"
    root = _moved(tmp_path, {**_tree(QD, QD_RB), FIXES: fixes})
    assert (
        (root / FIXES)
        .read_text(encoding="utf-8")
        .startswith(
            "fixes:\n# now\n- op: set\n  kind: wiring\n"
            "  id: SR/SR/QD/QD.PolynomB[1]\n  fields: {reads: []}\n"
        )
    )
    assert _fixes(root)[0]["why"] == "Gone: for good."


@pytest.mark.parametrize("before", [None, "", "# None yet.\n", "fixes:\n", "fixes: []  # none\n"])
def test_the_first_fix_of_a_facility_opens_the_list(tmp_path: Path, before: str | None) -> None:
    tree = _tree(QD, hand=[{"address": "QD:SP", "calibration": CAL}])
    root = _moved(tmp_path, tree if before is None else {**tree, FIXES: before})
    text = (root / FIXES).read_text(encoding="utf-8")
    assert Counter(line for line in text.splitlines() if "#" in line) == Counter(
        line.replace(" []", "") for line in (before or "").splitlines() if "#" in line
    )
    [fix] = _fixes(root)
    assert fix["why"] == (
        f"Stated for the address alone in {MODELS}; the record is another layer's."
    )


def test_the_comments_of_a_record_that_became_a_fix_stay_in_its_file(tmp_path: Path) -> None:
    hand = f"""\
{WIRING}\
  # Measured by hand.
  - address: QD:SP  # the supply
    calibration: {{curve: {{linear: {{gain: 0.01, offset: 0.0}}}}}}
- name: LINE
"""
    root = _moved(tmp_path, {**_tree(QD), MODELS: hand})
    assert (root / MODELS).read_text(encoding="utf-8") == (
        "- name: SR\n  wiring: []\n  # Measured by hand.\n  # the supply\n- name: LINE\n"
    )


@pytest.mark.parametrize(
    "wiring",
    ["[{address: 'QD:SP', element: QD}]", "\n  -\n    address: QD:SP\n    element: QD"],
)
def test_a_list_written_another_way_is_left(tmp_path: Path, wiring: str) -> None:
    _kept(tmp_path, {**_tree(), LAYER: f"- name: SR\n  wiring: {wiring}\n"}, "QD:SP")


def test_a_list_two_models_share_moves_for_both(tmp_path: Path) -> None:
    listed = "\n  - {address: QF:SP, element: QF}\n"
    layer = f"- name: X\n  wiring: &list{listed}- name: SR\n  wiring: *list\n"
    root = _moved(tmp_path, {**_tree(), LAYER: layer})
    assert _served(root)["QF:SP"]["element"] == _served(root, "X")["QF:SP"]["element"] == "QF"


# -- the files it reads ---------------------------------------------------------


@pytest.mark.parametrize("through", ["file", "directory"])
def test_a_linked_layer_is_never_rewritten_through_the_link(tmp_path: Path, through: str) -> None:
    root = _write(tmp_path / "facility", _tree(QD, hand=[QF]))
    link = root / LAYER if through == "file" else (root / LAYER).parent
    link.rename(tmp_path / "elsewhere")
    link.symlink_to(tmp_path / "elsewhere")
    assert _apply(root) == [MODELS]
    assert _old(root) == ["QD:SP"]


def test_a_layer_of_another_repository_is_left(tmp_path: Path) -> None:
    root = _write(tmp_path / "facility", _tree(QD))
    write_file(root, "imported/mml/.git", "gitdir: elsewhere\n")
    assert _apply(root) == [MODELS]


def test_a_quantity_whose_fixes_are_elsewhere_stays(tmp_path: Path) -> None:
    root = _write(tmp_path / "facility", _tree(QD, QF, fixes=[_fix("drop", "QD:SP")]))
    (root / FIXES).rename(tmp_path / "fixes.yaml")
    (root / FIXES).symlink_to(tmp_path / "fixes.yaml")
    assert _apply(root) == [LAYER, MODELS]
    assert _old(root) == ["QD:SP"]


@pytest.mark.parametrize("rel", [MODELS, LAYER, CHANNELS, DEVICES, FIXES])
@pytest.mark.parametrize("text", ["x: [unclosed\n", "- {d: 2026-13-45}\n", "\xff"])
def test_nothing_moves_while_a_file_does_not_load(tmp_path: Path, rel: str, text: str) -> None:
    root = _write(tmp_path, _tree(QD))
    (root / rel).parent.mkdir(exist_ok=True)
    (root / rel).write_bytes(text.encode("latin-1"))
    assert plan(root) == {}


@pytest.mark.parametrize("rel", [MODELS, LAYER, CHANNELS, DEVICES, FIXES])
@pytest.mark.parametrize("fault", ["dangling-link", "dangling-directory", "directory"])
def test_nothing_moves_while_a_file_cannot_be_opened(tmp_path: Path, rel: str, fault: str) -> None:
    root = _write(tmp_path / "facility", _tree(QD, fixes=[_fix("drop", "GONE:SP")]))
    path = root / rel if fault != "dangling-directory" else (root / rel).parent
    path.rename(tmp_path / "aside")
    if fault == "directory":
        path.mkdir()
    else:
        path.symlink_to(tmp_path / "nowhere")
    assert plan(root) == {}


#: A value of each shape, laid where another one belongs.
SHAPES = [{"a": "b"}, ["a"], 5, "a", True]
NEW_BPM = {"reads": [{"address": "BPM1:X"}], "element": "BPM1", "engine": STEERING}


@pytest.mark.parametrize(
    ("place", "takes"),
    [
        *(((LAYER,), list), ((LAYER, 0, "name"), str), ((LAYER, 0, "wiring"), list)),
        *(((LAYER, 0, "wiring", 0, key), str) for key in ("address", "element")),
        *(((LAYER, 0, "wiring", 0, key), dict) for key in ("engine", "calibration")),
        *(((LAYER, 0, "wiring", 0, key), list) for key in ("also", "slices")),
        *(((LAYER, 0, "wiring", 2, key), None) for key in ("inputs", "reads")),
        *(((LAYER, 0, "wiring", 2, "reads", 0, "address"), str), ((LAYER, 0, "wiring", 2), dict)),
        *(((CHANNELS,), list), ((CHANNELS, 0, "role"), str), ((CHANNELS, 0, "id"), str)),
        *(((CHANNELS, 0, "on"), dict), ((CHANNELS, 0, "on", "device"), str), ((DEVICES,), list)),
        *(((FIXES,), dict), ((FIXES, "fixes"), list), ((FIXES, "fixes", 0), dict)),
        *(((FIXES, "fixes", 0, key), str) for key in ("op", "kind", "id")),
        *(((FIXES, "fixes", 0, "fields", key), list) for key in ("also", "slices")),
        *(((FIXES, "fixes", 1, "fields", key), None) for key in ("inputs", "reads")),
        *(
            ((FIXES, "fixes", 1, "was", "reads", "mml"), None),
            ((FIXES, "fixes", 2, "record"), dict),
        ),
        *(((FIXES, "fixes", 2, "record", key), None) for key in ("inputs", "reads")),
        ((FIXES, "fixes", 3, "record", "wiring"), None),
    ],
    ids=lambda place: "-".join(map(str, place)) if isinstance(place, tuple) else "",
)
def test_nothing_moves_while_a_value_has_the_wrong_shape(
    tmp_path: Path, place: tuple[Any, ...], takes: type | None
) -> None:
    """*takes* is the shape that belongs at *place*; ``None`` for a list of mappings."""
    reads = [{"address": "BPM1:X", "also": ["RACK:A"]}]
    fixes = [
        _set("QD:SP", {"calibration": CAL}),
        _set(BPM_ID, {"reads": reads}, was=_was("reads", NEW_BPM["reads"])),
        _fix("add", "SR/QD/QD.PolynomB[0]", record=_wired(QD, engine=STEERING)),
        {"op": "add", "kind": "model", "id": "X", "record": {"wiring": [LQ]}, "why": "."},
    ]
    good = _write(tmp_path / "good", _tree(QD, QF, NEW_BPM, fixes=fixes))
    assert plan(good)

    for number, value in enumerate(SHAPES):
        if takes is not None and isinstance(value, takes) and value != ["a"]:
            continue
        if value == ["a"] and place[-1] in ("also", "slices"):
            continue  # an address, an element
        tree = copy.deepcopy(_tree(QD, QF, NEW_BPM, fixes=fixes))
        held: Any = tree
        for step in place[:-1]:
            held = held[step]
        held[place[-1]] = value
        root = _write(tmp_path / str(number), tree)
        assert plan(root) == {}, value


def test_nothing_moves_while_a_block_holds_itself(tmp_path: Path) -> None:
    text = "- name: SR\n  wiring:\n  - address: QD:SP\n    element: QD\n    engine: &e {axis: *e}\n"
    assert plan(_write(tmp_path, {**_tree(QF), LAYER: text})) == {}


@pytest.mark.parametrize("text", ["", "word\n", "{}\n", "- word\n- {name: SR, wiring: x}\n"])
def test_a_models_file_that_wires_nothing_is_left(tmp_path: Path, text: str) -> None:
    assert plan(_write(tmp_path, {MODELS: text})) == {}
    assert plan(tmp_path / "nowhere") == {}
