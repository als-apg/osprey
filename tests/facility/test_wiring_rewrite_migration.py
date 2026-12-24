"""A facility tree that states wiring one record per address is refused, then rewritten.

Until facility file ``/6`` a wiring record was one channel address. The build
refuses such a tree and names ``osprey init --revalidate``; the rewrite behind
that command joins the records of one quantity of a node into one record. Each
test here writes a tree in the earlier form, rewrites it and holds the build
of the result to what the earlier records stated, address by address.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors.simulation.engines import wired_channels
from osprey_facility import source_tree
from osprey_facility.build import build_facility
from osprey_facility.errors import FacilityBuildError, RetiredWiringRefused
from osprey_facility.records import FacilityRecords
from osprey_facility.wiring_rewrite import old_form_files, rewrite_wiring
from tests.facility._synthetic_trees import READING, SETTING, deck_tree, model, write_tree

MODELS = source_tree.path("models")
CHANNELS = "records/channels.yaml"
DEVICES = "records/devices.yaml"
FIXES = "provenance/fixes.yaml"

#: The synthetic tree's wiring as the earlier form stated it, one record per address.
QF = {
    "address": "QF:SP",
    "slices": [{"element": "QFA"}, {"element": "QFB"}],
    "engine": dict(SETTING),
}
QD = {"address": "QD:SP", "element": "QD", "engine": dict(SETTING)}
BPM = {"address": "BPM1:X", "element": "BPM1", "engine": dict(READING)}
LQ = {"address": "LQ:SP", "element": "Q1", "engine": dict(SETTING)}


def _earlier(*sr: dict[str, Any], channels: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    """The synthetic deck tree with SR's wiring in the earlier form."""
    tree = deck_tree()
    model(tree, "SR")["wiring"] = [dict(record) for record in sr]
    model(tree, "LINE")["wiring"] = [dict(LQ)]
    tree[CHANNELS] += [dict(channel) for channel in channels]
    return tree


def _build(root: Path) -> dict[str, Any]:
    return build_facility(root, project_name="demo", extra_checks=[], judges_kinds=False)


def _wiring(document: dict[str, Any], name: str) -> list[dict[str, Any]]:
    return next(m for m in document["models"] if m["name"] == name)["wiring"]


def _served(document: dict[str, Any], name: str) -> dict[str, dict[str, Any]]:
    """Each address the simulator serves for a model, with what it serves under it.

    Read from the simulator view's wiring, which is what a simulated model is
    built from, not from the facility file's records.
    """
    from osprey.facility.views.simulator import simulator_wiring

    wiring = simulator_wiring(FacilityRecords(document), name)
    return {
        str(entry["address"]): entry for entry in wired_channels(wiring) if not entry.get("mixed")
    }


def _slices(record: dict[str, Any]) -> list[tuple[Any, Any]] | None:
    """A record's slices: each element and its weight, 1 where none is stated."""
    if "slices" not in record:
        return None
    return [(part["element"], part.get("weight", 1)) for part in record["slices"]]


def _rewritten(tmp_path: Path, tree: dict[str, Any]) -> dict[str, Any]:
    """Write ``tree``, rewrite it and build the result."""
    root = write_tree(tmp_path / "facility", tree)
    done = rewrite_wiring(root)
    assert done.problems == []
    assert old_form_files(root) == []
    return _build(root)


def _assert_served_as_stated(
    document: dict[str, Any], name: str, earlier: list[dict[str, Any]], writes: set[str]
) -> None:
    """The model serves the earlier records' addresses, no other, each as it was stated."""
    served = _served(document, name)
    assert sorted(served) == sorted(record["address"] for record in earlier)
    for record in earlier:
        entry = served[record["address"]]
        assert entry["direction"] == ("write" if record["address"] in writes else "read")
        for key in ("element", "engine", "calibration", "also"):
            assert entry.get(key) == record.get(key), (record["address"], key)
        assert _slices(entry) == _slices(record), record["address"]


def test_the_build_refuses_the_earlier_form_and_names_the_command(tmp_path: Path) -> None:
    root = write_tree(tmp_path / "facility", _earlier(QF, QD, BPM))

    with pytest.raises(RetiredWiringRefused) as refused:
        _build(root)

    message = str(refused.value)
    assert MODELS in message
    assert f"osprey init --revalidate {tmp_path}" in message.splitlines()[-1]
    assert old_form_files(root) == [MODELS]


def test_plain_records_become_one_record_each(tmp_path: Path) -> None:
    document = _rewritten(tmp_path, _earlier(QF, QD, BPM))

    assert len(_wiring(document, "SR")) == 3
    _assert_served_as_stated(document, "SR", [QF, QD, BPM], writes={"QF:SP", "QD:SP"})
    _assert_served_as_stated(document, "LINE", [LQ], writes={"LQ:SP"})


def test_a_setpoint_and_its_readback_become_one_record(tmp_path: Path) -> None:
    readback = {"address": "QD:RB", "element": "QD", "engine": dict(SETTING)}
    tree = _earlier(QF, QD, readback, BPM, channels=({"id": "QD:RB", "on": {"device": "SR/QD"}},))

    document = _rewritten(tmp_path, tree)

    records = _wiring(document, "SR")
    assert len(records) == 3
    (joined,) = [r for r in records if r.get("element") == "QD"]
    assert [entry["address"] for entry in joined["inputs"]] == ["QD:SP"]
    assert [entry["address"] for entry in joined["reads"]] == ["QD:RB"]
    assert joined["on"] == {"device": "SR/QD"}
    _assert_served_as_stated(document, "SR", [QF, QD, readback, BPM], writes={"QF:SP", "QD:SP"})
    assert _served(document, "SR")["QD:RB"]["engine_role"] == "readback"


def test_two_readings_of_one_quantity_become_two_reads(tmp_path: Path) -> None:
    second = {"address": "BPM1:X2", "element": "BPM1", "engine": dict(READING)}
    tree = _earlier(QF, QD, BPM, second, channels=({"id": "BPM1:X2", "on": {"device": "SR/BPM1"}},))
    # Two records reading one axis of a monitor stopped the earlier build; the
    # earlier form of two readings was one record and an ``also``. Two readings
    # on one node are one record now, each a read.
    root = write_tree(tmp_path / "facility", tree)
    assert rewrite_wiring(root).problems == []

    (monitor,) = [
        r for r in yaml.safe_load((root / MODELS).read_text())[0]["wiring"] if "reads" in r
    ]
    assert [entry["address"] for entry in monitor["reads"]] == ["BPM1:X", "BPM1:X2"]
    _assert_served_as_stated(_build(root), "SR", [QF, QD, BPM, second], writes={"QF:SP", "QD:SP"})


def test_slices_keep_their_elements_and_weights(tmp_path: Path) -> None:
    halves = {
        "address": "QF:SP",
        "slices": [{"element": "QFA", "weight": 0.5}, {"element": "QFB", "weight": 0.5}],
        "engine": dict(SETTING),
    }
    readback = {
        "address": "QF:RB",
        "slices": [{"element": "QFA", "weight": 0.5}, {"element": "QFB", "weight": 0.5}],
        "engine": dict(SETTING),
    }
    tree = _earlier(
        halves, readback, QD, BPM, channels=({"id": "QF:RB", "on": {"device": "SR/QF"}},)
    )

    document = _rewritten(tmp_path, tree)

    (record,) = [r for r in _wiring(document, "SR") if "slices" in r]
    assert _slices(record) == [("QFA", 0.5), ("QFB", 0.5)]
    assert [entry["address"] for entry in record["reads"]] == ["QF:RB"]
    _assert_served_as_stated(document, "SR", [halves, readback, QD, BPM], writes={"QF:SP", "QD:SP"})


def test_a_sum_with_an_address_weight_becomes_the_records_inputs(tmp_path: Path) -> None:
    summing = {**QD, "sum": [{"address": "TRIM:SP"}, {"address": "FF:SP", "weight": "FF:GAIN"}]}
    held = [{"address": "TRIM:SP"}, {"address": "FF:SP"}, {"address": "FF:GAIN"}]
    inputs = tuple(
        {"id": address, "role": "setpoint", "on": {"device": "SR/QD"}}
        for address in ("TRIM:SP", "FF:SP", "FF:GAIN")
    )
    tree = _earlier(QF, summing, *held, BPM, channels=inputs)

    document = _rewritten(tmp_path, tree)

    records = _wiring(document, "SR")
    assert len(records) == 3
    (record,) = [r for r in records if r.get("element") == "QD"]
    assert [(e["address"], e.get("weight")) for e in record["inputs"]] == [
        ("QD:SP", None),
        ("TRIM:SP", None),
        ("FF:SP", "FF:GAIN"),
    ]
    served = _served(document, "SR")
    assert sorted(served) == sorted(record["address"] for record in (QF, summing, *held, BPM))
    for record in (QF, BPM):
        for key in ("element", "engine"):
            assert served[record["address"]].get(key) == record.get(key)
        assert _slices(served[record["address"]]) == _slices(record)
    assert served["BPM1:X"]["direction"] == "read"
    # Every written address is still served as written; the summing setpoint
    # still names the element, and its inputs carry the weights the sum stated.
    assert {a for a, e in served.items() if e["direction"] == "write"} == {
        "QF:SP",
        "QD:SP",
        "TRIM:SP",
        "FF:SP",
        "FF:GAIN",
    }
    assert served["QD:SP"]["element"] == "QD"
    assert served["QD:SP"]["inputs"] == [
        {"address": "QD:SP", "weight": 1.0},
        {"address": "TRIM:SP", "weight": 1.0},
        {"address": "FF:SP", "weight": "FF:GAIN"},
    ]
    assert all(served[address].get("held") for address in ("TRIM:SP", "FF:SP", "FF:GAIN"))


def test_also_moves_onto_the_channel_entry(tmp_path: Path) -> None:
    reading = {**BPM, "also": ["RACK:X"]}
    tree = _earlier(QF, QD, reading, channels=({"id": "RACK:X", "on": {"device": "SR/BPM1"}},))

    document = _rewritten(tmp_path, tree)

    (record,) = [r for r in _wiring(document, "SR") if r.get("element") == "BPM1"]
    assert "also" not in record
    assert record["reads"][0]["address"] == "BPM1:X"
    assert record["reads"][0]["also"] == ["RACK:X"]
    _assert_served_as_stated(document, "SR", [QF, QD, reading], writes={"QF:SP", "QD:SP"})


def _imported(tree: dict[str, Any]) -> dict[str, Any]:
    """SR moved into an imported layer, where fixes apply."""
    sr, *rest = tree[MODELS]
    tree[source_tree.layer_entry("mml", "models")] = [sr]
    tree[MODELS] = rest
    return tree


def test_fixes_name_the_rewritten_records(tmp_path: Path) -> None:
    readback = {"address": "QD:RB", "element": "QD", "engine": dict(SETTING)}
    tree = _imported(
        _earlier(
            QF,
            QD,
            readback,
            BPM,
            channels=(
                {"id": "QD:RB", "on": {"device": "SR/QD"}},
                {"id": "RACK:X", "on": {"device": "SR/BPM1"}},
            ),
        )
    )
    tree[FIXES] = {
        "schema": "osprey.facility.fixes/1",
        "fixes": [
            {
                "op": "set",
                "kind": "wiring",
                "id": "SR/BPM1:X",
                "fields": {"also": ["RACK:X"]},
                "why": "The rack unit serves the same position.",
            },
            {
                "op": "drop",
                "kind": "wiring",
                "id": "SR/QD:RB",
                "why": "The readback is not connected.",
            },
        ],
    }
    root = write_tree(tmp_path / "facility", tree)

    done = rewrite_wiring(root)

    assert done.problems == []
    assert FIXES in done.files
    document = _build(root)
    served = _served(document, "SR")
    assert served["BPM1:X"]["also"] == ["RACK:X"]
    assert "QD:RB" not in served
    assert served["QD:SP"]["element"] == "QD"
    fixes = yaml.safe_load((root / FIXES).read_text())["fixes"]
    record_ids = {record["id"] for record in _wiring(document, "SR")}
    assert {fix["id"] for fix in fixes} <= record_ids
    assert all("was" in fix for fix in fixes if fix["op"] == "set")


def test_a_wired_channel_on_no_node_is_given_a_device(tmp_path: Path) -> None:
    loose = {"address": "LOOSE:SP", "element": "QD", "engine": dict(READING)}
    tree = _earlier(QF, QD, BPM, loose, channels=({"id": "LOOSE:SP", "role": "setpoint"},))
    root = write_tree(tmp_path / "facility", tree)

    done = rewrite_wiring(root)

    assert done.problems == []
    assert done.devices == ["SR/LOOSE:SP"]
    document = _build(root)
    channel = next(c for c in document["channels"] if c["id"] == "LOOSE:SP")
    assert channel["on"] == {"device": "SR/LOOSE:SP"}
    assert "SR/LOOSE:SP" in {device["id"] for device in document["devices"]}
    assert _served(document, "SR")["LOOSE:SP"]["direction"] == "write"


def test_the_new_form_refuses_a_wired_channel_on_no_node(tmp_path: Path) -> None:
    tree = deck_tree()
    tree[CHANNELS].append({"id": "LOOSE:SP", "role": "setpoint"})
    model(tree, "SR")["wiring"].append(
        {"inputs": [{"address": "LOOSE:SP"}], "element": "QD", "engine": dict(READING)}
    )
    root = write_tree(tmp_path / "facility", tree)

    with pytest.raises(FacilityBuildError) as stopped:
        _build(root)

    assert stopped.value.kind == "wiring-conflict"
    assert "LOOSE:SP is on no device or place" in stopped.value.format_message()


HAND_KEPT = """\
# The ring's model, kept by hand.
- name: SR
  engine: pyat   # the shipped engine
  deck: simulation/decks/sr.json
  wiring:
    # The focusing family: one supply, two halves.
    - address: QF:SP
      slices: [{element: QFA}, {element: QFB}]
      engine: {attribute: PolynomB, index: 1}
    # The defocusing quadrupole and its readback.
    - address: QD:SP
      element: QD
      engine: {attribute: PolynomB, index: 1}   # the gradient
    - address: QD:RB
      element: QD
      engine: {attribute: PolynomB, index: 1}
    # The monitor.
    - address: BPM1:X
      element: BPM1
      engine: {attribute: PolynomB, index: 0}
# The transfer line.
- name: LINE
  engine: pyat
  deck: simulation/decks/line.json
  settings:
    pyat:
      solve: single_pass
      twiss_in: {beta: [10.0, 10.0], alpha: [0.0, 0.0], dispersion: [0.0, 0.0, 0.0, 0.0]}
  wiring:
    - address: LQ:SP
      element: Q1
      engine: {attribute: PolynomB, index: 1}
"""


def test_the_rewrite_keeps_comments_and_order_of_a_hand_kept_file(tmp_path: Path) -> None:
    tree = _earlier(QF, QD, BPM, channels=({"id": "QD:RB", "on": {"device": "SR/QD"}},))
    root = write_tree(tmp_path / "facility", tree)
    (root / MODELS).write_text(HAND_KEPT, encoding="utf-8")

    done = rewrite_wiring(root)

    assert done.problems == []
    text = (root / MODELS).read_text(encoding="utf-8")
    comments = [
        "# The ring's model, kept by hand.",
        "# the shipped engine",
        "# The focusing family: one supply, two halves.",
        "# The defocusing quadrupole and its readback.",
        "# the gradient",
        "# The monitor.",
        "# The transfer line.",
    ]
    positions = [text.find(comment) for comment in comments]
    assert all(position >= 0 for position in positions), text
    assert positions == sorted(positions)
    models = yaml.safe_load(text)
    assert [m["name"] for m in models] == ["SR", "LINE"]
    assert list(models[0]) == ["name", "engine", "deck", "wiring"]
    assert list(models[1]) == ["name", "engine", "deck", "settings", "wiring"]
    assert [
        [entry["address"] for side in ("inputs", "reads") for entry in record.get(side, [])]
        for record in models[0]["wiring"]
    ] == [["QF:SP"], ["QD:SP", "QD:RB"], ["BPM1:X"]]
    # A record keeps the keys it had, in the order it had them, after its channels.
    assert list(models[0]["wiring"][1]) == ["inputs", "reads", "element", "engine"]
    assert "address:" not in text.replace("{address:", "")
    assert _served(_build(root), "SR")["QD:RB"]["direction"] == "read"


def test_rewriting_twice_changes_nothing(tmp_path: Path) -> None:
    root = write_tree(tmp_path / "facility", _earlier(QF, QD, BPM))
    rewrite_wiring(root)
    first = (root / MODELS).read_text(encoding="utf-8")

    again = rewrite_wiring(root)

    assert again.files == []
    assert (root / MODELS).read_text(encoding="utf-8") == first
