"""The rewrite carries the wiring fixes of the earlier form onto the records they became.

A fix of the earlier form named one address, ``<model>/<address>``, and a
record is one quantity now, so several fixes can meet on one record, which
takes one fix. Each test here writes a small tree in the earlier form with the
fixes a deployment keeps, rewrites it, and holds the build of the result to
what the earlier build served under those fixes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_facility.build import build_facility
from osprey_facility.errors import RetiredWiringRefused
from osprey_facility.wiring_rewrite import old_form_files, rewrite_wiring
from tests.facility._synthetic_trees import SETTING, deck_tree, model, unwired, write_tree
from tests.facility.test_wiring_rewrite_text import (
    BPM,
    CAL,
    FIXES,
    LAYER,
    OTHER_CAL,
    QD,
    QD_RB,
    QF,
    RB_CHANNEL,
    _earlier,
    _elements,
    _fixes,
    _imported,
    _served,
    _texts,
)

TRIM = {"id": "TRIM:SP", "role": "setpoint", "on": {"device": "SR/QD"}}
FF = {"id": "FF:SP", "role": "setpoint", "on": {"device": "SR/QD"}}
GAIN = {"id": "FF:GAIN", "role": "setpoint", "on": {"device": "SR/QD"}}
QF_RB = {**QF, "address": "QF:RB"}
QF_RB_CHANNEL = {"id": "QF:RB", "on": {"device": "SR/QF"}}
HALVES = [{"element": "QFA", "weight": 0.5}, {"element": "QFB", "weight": 0.5}]


def _set(address: str, fields: dict[str, Any], why: str, **more: Any) -> dict[str, Any]:
    return {
        "op": "set",
        "kind": "wiring",
        "id": f"SR/{address}",
        "fields": fields,
        **more,
        "why": why,
    }


def _add(address: str, record: dict[str, Any], why: str) -> dict[str, Any]:
    return {"op": "add", "kind": "wiring", "id": f"SR/{address}", "record": record, "why": why}


def _drop(address: str, why: str) -> dict[str, Any]:
    return {"op": "drop", "kind": "wiring", "id": f"SR/{address}", "why": why}


def _tree(
    *sr: dict[str, Any], fixes: list[dict[str, Any]], channels: tuple[dict[str, Any], ...] = ()
) -> dict[str, Any]:
    """SR wired by an imported layer in the earlier form, with ``fixes`` over it."""
    tree = _imported(_earlier(*sr, channels=channels))
    tree[FIXES] = {"schema": "osprey.facility.fixes/1", "fixes": fixes}
    return tree


def _rewritten(tmp_path: Path, tree: dict[str, Any]) -> Path:
    root = write_tree(tmp_path / "facility", tree)
    done = rewrite_wiring(root)
    assert done.problems == []
    assert old_form_files(root) == []
    return root


def _refused(tmp_path: Path, tree: dict[str, Any]) -> str:
    """The one problem of a tree the rewrite leaves as it was."""
    root = write_tree(tmp_path / "facility", tree)
    before = _texts(root)
    (problem,) = rewrite_wiring(root).problems
    assert _texts(root) == before
    return problem


# --- a `set` of `sum` ----------------------------------------------------------------


def test_a_set_of_sum_becomes_the_records_inputs(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[
            _set("QD:SP", {"sum": [{"address": "TRIM:SP"}]}, "The trim winding adds to the main."),
            _add("TRIM:SP", {}, "The trim is a channel of its own."),
        ],
        channels=(TRIM,),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert (fix["op"], fix["id"]) == ("set", "SR/SR/QD/QD.PolynomB[1]")
    # the summing setpoint stays the quantity's own: the fix states it
    assert fix["fields"] == {
        "inputs": [{"address": "QD:SP"}, {"address": "TRIM:SP"}],
        "setpoint": "QD:SP",
    }
    assert fix["was"] == {"inputs": {"mml": [{"address": "QD:SP"}]}}
    assert fix["why"] == "The trim winding adds to the main. The trim is a channel of its own."
    served = _served(root)
    assert served["QD:SP"]["inputs"] == [
        {"address": "QD:SP", "weight": 1.0},
        {"address": "TRIM:SP", "weight": 1.0},
    ]
    assert served["TRIM:SP"]["held"] and served["TRIM:SP"]["direction"] == "write"


def test_a_set_of_calibration_and_sum_becomes_one_fix_of_the_record(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        {**QD, "calibration": CAL},
        BPM,
        fixes=[
            _set(
                "QD:SP",
                {"calibration": OTHER_CAL, "sum": [{"address": "FF:SP", "weight": "FF:GAIN"}]},
                "The feed-forward adds, scaled by its gain.",
                was={"calibration": {"mml": CAL}},
            ),
            _add("FF:SP", {}, "The feed-forward channel."),
            _add("FF:GAIN", {}, "The gain channel."),
        ],
        channels=(FF, GAIN),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert fix["fields"] == {
        "calibration": OTHER_CAL,
        "inputs": [{"address": "QD:SP"}, {"address": "FF:SP", "weight": "FF:GAIN"}],
        "setpoint": "QD:SP",
    }
    assert fix["was"] == {"calibration": {"mml": CAL}, "inputs": {"mml": [{"address": "QD:SP"}]}}
    served = _served(root)
    assert served["QD:SP"]["calibration"] == OTHER_CAL
    assert served["QD:SP"]["inputs"][1] == {"address": "FF:SP", "weight": "FF:GAIN"}
    assert all(served[address]["held"] for address in ("FF:SP", "FF:GAIN"))


def test_a_sum_replaces_the_sum_the_layer_stated(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        {**QD, "sum": [{"address": "TRIM:SP"}]},
        {"address": "TRIM:SP"},
        BPM,
        fixes=[
            _set(
                "QD:SP",
                {"sum": [{"address": "FF:SP"}]},
                "The feed-forward adds, not the trim.",
                was={"sum": {"mml": [{"address": "TRIM:SP"}]}},
            ),
            _add("FF:SP", {}, "The feed-forward channel."),
        ],
        channels=(TRIM, FF),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert fix["fields"] == {"inputs": [{"address": "QD:SP"}, {"address": "FF:SP"}]}
    assert fix["was"] == {"inputs": {"mml": [{"address": "QD:SP"}, {"address": "TRIM:SP"}]}}
    served = _served(root)
    assert [item["address"] for item in served["QD:SP"]["inputs"]] == ["QD:SP", "FF:SP"]
    assert "TRIM:SP" not in served


def test_an_also_of_a_summed_channel_moves_onto_its_input(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[
            _set("QD:SP", {"sum": [{"address": "TRIM:SP"}]}, "The trim adds."),
            _add("TRIM:SP", {"also": ["TRIM:SP2"]}, "The trim has a second name."),
        ],
        channels=(TRIM, {"id": "TRIM:SP2", "on": {"device": "SR/QD"}}),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert fix["fields"]["inputs"][1] == {"address": "TRIM:SP", "also": ["TRIM:SP2"]}
    assert _served(root)["TRIM:SP"]["also"] == ["TRIM:SP2"]


def test_a_summed_channel_that_states_a_quantity_of_its_own_is_a_problem(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[
            _set("QD:SP", {"sum": [{"address": "TRIM:SP"}]}, "The trim adds."),
            _add("TRIM:SP", {"calibration": CAL}, "The trim converts by its own curve."),
        ],
        channels=(TRIM,),
    )

    problem = _refused(tmp_path, tree)

    assert "add wiring SR/TRIM:SP" in problem
    assert "`calibration`" in problem and "`address`, `weight` and `also`" in problem


def test_a_sum_set_for_a_channel_a_record_reads_is_a_problem(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QD,
        QD_RB,
        BPM,
        fixes=[_set("QD:RB", {"sum": [{"address": "TRIM:SP"}]}, "The trim adds.")],
        channels=(RB_CHANNEL, TRIM),
    )

    problem = _refused(tmp_path, tree)

    assert "set wiring SR/QD:RB" in problem
    assert "no setpoint to add to" in problem


# --- a `set` of `slices` -------------------------------------------------------------


def test_a_set_of_slices_becomes_the_records_slices(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QF_RB,
        QD,
        BPM,
        fixes=[
            _set(
                "QF:SP",
                {"slices": HALVES},
                "Each half takes half of the strength.",
                was={"slices": {"mml": QF["slices"]}},
            )
        ],
        channels=(QF_RB_CHANNEL,),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert (fix["op"], fix["fields"]) == ("set", {"slices": HALVES})
    assert fix["was"] == {"slices": {"mml": QF["slices"]}}
    served = _served(root)
    # The earlier engine served a readback with the weights of its setpoint.
    for address in ("QF:SP", "QF:RB"):
        assert _elements(served[address]) == [("QFA", 0.5), ("QFB", 0.5)]


def test_a_set_of_sum_and_slices_keeps_the_setpoint_the_quantitys_own(tmp_path: Path) -> None:
    """One fix that splits the strength and adds a trim: the record states its setpoint."""
    trim = {"id": "QFT:SP", "role": "setpoint", "on": {"device": "SR/QF"}}
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[
            _set(
                "QF:SP",
                {"slices": HALVES, "sum": [{"address": "QFT:SP"}]},
                "Each half takes half of the strength, and the trim adds.",
                was={"slices": {"mml": QF["slices"]}},
            ),
            _add("QFT:SP", {}, "The trim is a channel of its own."),
        ],
        channels=(trim,),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert fix["fields"] == {
        "slices": HALVES,
        "inputs": [{"address": "QF:SP"}, {"address": "QFT:SP"}],
        "setpoint": "QF:SP",
    }
    served = _served(root)
    # served under the setpoint's own address, summing both, on the fix's slices
    assert not served["QF:SP"].get("mixed")
    assert [item["address"] for item in served["QF:SP"]["inputs"]] == ["QF:SP", "QFT:SP"]
    assert _elements(served["QF:SP"]) == [("QFA", 0.5), ("QFB", 0.5)]
    assert served["QFT:SP"]["held"]


def test_slices_of_other_elements_than_the_records_are_a_problem(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[
            _set(
                "QF:SP",
                {"slices": [{"element": "QFA"}]},
                "One half alone.",
                was={"slices": {"mml": QF["slices"]}},
            )
        ],
    )

    problem = _refused(tmp_path, tree)

    assert "set wiring SR/QF:SP" in problem
    assert "other elements than the record" in problem
    assert "`drop` of that record and an `add`" in problem


def test_slices_set_for_a_readback_alone_are_a_problem(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QF_RB,
        QD,
        BPM,
        fixes=[
            _set(
                "QF:RB",
                {"slices": HALVES},
                "The readback weighs the halves.",
                was={"slices": {"mml": QF["slices"]}},
            )
        ],
        channels=(QF_RB_CHANNEL,),
    )

    problem = _refused(tmp_path, tree)

    assert "set wiring SR/QF:RB" in problem
    assert "QF:SP" in problem and "one list of slices" in problem


# --- several fixes of one record -----------------------------------------------------


def test_fixes_of_a_setpoint_and_of_its_readback_become_one_fix(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        {**QD, "calibration": CAL},
        {**QD_RB, "calibration": CAL},
        BPM,
        fixes=[
            _set(
                "QD:SP",
                {"calibration": OTHER_CAL},
                "Measured again.",
                was={"calibration": {"mml": CAL}},
            ),
            _set("BPM1:X", {"also": ["RACK:X"]}, "The rack unit serves the same position."),
            _set("QD:RB", {"also": ["QD:RB2"]}, "The readback has a second name."),
        ],
        channels=(
            RB_CHANNEL,
            {**RB_CHANNEL, "id": "QD:RB2"},
            {"id": "RACK:X", "on": {"device": "SR/BPM1"}},
        ),
    )

    root = _rewritten(tmp_path, tree)

    first, second = _fixes(root)
    assert first["id"] == "SR/SR/QD/QD.PolynomB[1]"
    assert first["fields"] == {
        "calibration": OTHER_CAL,
        "reads": [{"address": "QD:RB", "also": ["QD:RB2"], "calibration": CAL}],
    }
    assert first["was"] == {"calibration": {"mml": CAL}, "reads": {"mml": [{"address": "QD:RB"}]}}
    assert first["why"] == "Measured again. The readback has a second name."
    assert second["id"] == "SR/SR/BPM1/BPM1.PolynomB[0]"
    served = _served(root)
    assert served["QD:SP"]["calibration"] == OTHER_CAL
    # The fix was of the setpoint alone: the readback converts as it did.
    assert served["QD:RB"]["calibration"] == CAL
    assert served["QD:RB"]["also"] == ["QD:RB2"]


def test_a_readback_that_stated_no_calibration_follows_its_setpoint(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        {**QD, "calibration": CAL},
        QD_RB,
        BPM,
        fixes=[
            _set(
                "QD:SP",
                {"calibration": OTHER_CAL},
                "Measured again.",
                was={"calibration": {"mml": CAL}},
            )
        ],
        channels=(RB_CHANNEL,),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert fix["fields"] == {"calibration": OTHER_CAL}
    assert _served(root)["QD:RB"]["calibration"] == OTHER_CAL


def test_a_drop_of_a_readback_sets_the_records_reads(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QD,
        QD_RB,
        BPM,
        fixes=[_drop("QD:RB", "The readback is not connected.")],
        channels=(RB_CHANNEL,),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert (fix["op"], fix["fields"]) == ("set", {"reads": []})
    assert fix["was"] == {"reads": {"mml": [{"address": "QD:RB"}]}}
    served = _served(root)
    assert "QD:RB" not in served and served["QD:SP"]["element"] == "QD"


def test_drops_of_every_channel_of_a_record_drop_the_record(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QD,
        QD_RB,
        BPM,
        fixes=[
            _drop("QD:SP", "The magnet is gone."),
            _drop("QD:RB", "Its readback too."),
        ],
        channels=(RB_CHANNEL,),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert (fix["op"], fix["id"]) == ("drop", "SR/SR/QD/QD.PolynomB[1]")
    assert "fields" not in fix and "was" not in fix
    assert fix["why"] == "The magnet is gone. Its readback too."
    assert not {"QD:SP", "QD:RB"} & set(_served(root))


def test_a_drop_of_a_setpoint_that_sums_further_inputs_is_a_problem(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        {**QD, "sum": [{"address": "TRIM:SP"}]},
        {"address": "TRIM:SP"},
        BPM,
        fixes=[_drop("QD:SP", "The main supply is gone.")],
        channels=(TRIM,),
    )

    problem = _refused(tmp_path, tree)

    assert "drop wiring SR/QD:SP" in problem
    assert "TRIM:SP" in problem and "`inputs`" in problem


def test_a_set_of_another_field_says_what_to_state_instead(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[
            _set(
                "QD:SP",
                {"element": "QFA"},
                "Wired to the wrong magnet.",
                was={"element": {"mml": "QD"}},
            )
        ],
    )

    problem = _refused(tmp_path, tree)

    assert "set wiring SR/QD:SP" in problem and "`element`" in problem
    assert "`also`, `calibration`, `slices` or `sum`" in problem


# --- `add` fixes that state no address -----------------------------------------------


def test_add_fixes_of_one_quantity_become_one_record(tmp_path: Path) -> None:
    wired = {"element": "QD", "engine": dict(SETTING)}
    tree = _tree(
        QF,
        BPM,
        fixes=[
            _add("QD:SP", {**wired, "calibration": CAL}, "The import misses the magnet."),
            _add("QD:RB", {**wired, "calibration": OTHER_CAL}, "And its readback."),
        ],
        channels=(RB_CHANNEL,),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert (fix["op"], fix["id"]) == ("add", "SR/SR/QD/QD.PolynomB[1]")
    assert fix["record"] == {
        "inputs": [{"address": "QD:SP"}],
        "reads": [{"address": "QD:RB", "calibration": OTHER_CAL}],
        "element": "QD",
        "engine": dict(SETTING),
        "calibration": CAL,
    }
    assert fix["why"] == "The import misses the magnet. And its readback."
    served = _served(root)
    assert served["QD:SP"]["calibration"] == CAL
    assert served["QD:RB"]["calibration"] == OTHER_CAL


def test_an_add_fix_that_sums_takes_the_channels_added_for_the_sum(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        BPM,
        fixes=[
            _add(
                "QD:SP",
                {"element": "QD", "engine": dict(SETTING), "sum": [{"address": "TRIM:SP"}]},
                "The import misses the magnet.",
            ),
            _add("TRIM:SP", {}, "The trim is a channel of its own."),
        ],
        channels=(TRIM,),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert fix["record"]["inputs"] == [{"address": "QD:SP"}, {"address": "TRIM:SP"}]
    assert _served(root)["TRIM:SP"]["held"]


def test_an_add_fix_without_channels_alone_makes_a_tree_old_form(tmp_path: Path) -> None:
    tree = deck_tree()
    model(tree, "SR")["wiring"] = unwired(model(tree, "SR")["wiring"], "QD:SP")
    tree = _imported(tree)
    tree[FIXES] = {
        "schema": "osprey.facility.fixes/1",
        "fixes": [
            _add("QD:SP", {"element": "QD", "engine": dict(SETTING)}, "The import misses it.")
        ],
    }
    root = write_tree(tmp_path / "facility", tree)

    assert old_form_files(root) == [FIXES]
    with pytest.raises(RetiredWiringRefused):
        build_facility(root, project_name="demo", extra_checks=[], judges_kinds=False)
    assert rewrite_wiring(root).problems == []

    (fix,) = _fixes(root)
    assert fix["record"]["inputs"] == [{"address": "QD:SP"}]
    assert _served(root)["QD:SP"]["direction"] == "write"


# --- a readback that weighs nothing itself -------------------------------------------


def test_a_readback_without_weights_takes_the_slices_of_its_setpoint(tmp_path: Path) -> None:
    setpoint = {**QF, "slices": HALVES}
    tree = _earlier(QF_RB, setpoint, QD, BPM, channels=(QF_RB_CHANNEL,))

    root = _rewritten(tmp_path, tree)

    served = _served(root)
    # The earlier engine served such a readback with the weights of its setpoint.
    for address in ("QF:SP", "QF:RB"):
        assert _elements(served[address]) == [("QFA", 0.5), ("QFB", 0.5)]


def test_a_readback_with_weights_its_setpoint_does_not_state_is_a_problem(tmp_path: Path) -> None:
    readback = {**QF_RB, "slices": [{"element": "QFA", "weight": 2.0}, {"element": "QFB"}]}
    tree = _earlier({**QF, "slices": HALVES}, readback, QD, BPM, channels=(QF_RB_CHANNEL,))

    problem = _refused(tmp_path, tree)

    assert "QF:RB states a `weight` or `factor`" in problem
    assert "its setpoint QF:SP does not state" in problem


# --- the text of the rewritten files -------------------------------------------------


def test_an_address_with_a_comma_reads_back_as_written(tmp_path: Path) -> None:
    comma = {**QD, "address": "Q,1:SP"}
    readback = {**QD_RB, "address": "Q,1:RB"}
    tree = _earlier(
        QF,
        comma,
        readback,
        BPM,
        channels=(
            {"id": "Q,1:SP", "role": "setpoint", "on": {"device": "SR/QD"}},
            {"id": "Q,1:RB", "on": {"device": "SR/QD"}},
        ),
    )
    tree["records/channels.yaml"] = [
        channel for channel in tree["records/channels.yaml"] if channel["id"] != "QD:SP"
    ]

    root = _rewritten(tmp_path, tree)

    served = _served(root)
    assert served["Q,1:SP"]["direction"] == "write"
    assert served["Q,1:RB"]["direction"] == "read"


ANCHORED = """\
  wiring:
    - address: QD:RB
      element: QD
      engine: {attribute: PolynomB, index: 1}
      calibration: &curve {curve: {linear: {gain: 0.01, offset: 0.0}}}
    - address: QF:SP
      slices: [{element: QFA}, {element: QFB}]
      engine: {attribute: PolynomB, index: 1}
      calibration: *curve
    - address: QD:SP
      element: QD
      engine: {attribute: PolynomB, index: 1}
      calibration: *curve
"""


def test_a_models_file_whose_anchor_goes_with_a_joined_record_still_reads(tmp_path: Path) -> None:
    tree = _tree(QF, QD, QD_RB, fixes=[], channels=(RB_CHANNEL,))
    root = write_tree(tmp_path / "facility", tree)
    (sr,) = yaml.safe_load((root / LAYER).read_text(encoding="utf-8"))
    del sr["wiring"]
    (root / LAYER).write_text(yaml.safe_dump([sr]) + ANCHORED, encoding="utf-8")

    done = rewrite_wiring(root)

    assert done.problems == []
    # The anchor's lines were the readback's, which states no calibration now:
    # each value that named it is written out, and the rest is copied.
    assert done.relaid == []
    assert "curve" in (root / LAYER).read_text(encoding="utf-8")
    assert "*curve" not in (root / LAYER).read_text(encoding="utf-8")
    served = _served(root)
    for address in ("QF:SP", "QD:SP", "QD:RB"):
        assert served[address]["calibration"] == CAL


KEPT_ANCHOR = """\
  wiring:
    - address: QF:SP
      slices: [{element: QFA}, {element: QFB}]
      engine: {attribute: PolynomB, index: 1}
      # Measured on the bench.
      calibration: &curve {curve: {linear: {gain: 0.01, offset: 0.0}}}
    - address: QD:SP
      element: QD
      engine: {attribute: PolynomB, index: 1}
      # The same magnet type as QF.
      calibration: *curve
    - address: QD:RB
      element: QD
      engine: {attribute: PolynomB, index: 1}
"""


def test_an_anchor_and_its_alias_stay_where_both_records_are_kept(tmp_path: Path) -> None:
    tree = _tree(QF, QD, QD_RB, fixes=[], channels=(RB_CHANNEL,))
    root = write_tree(tmp_path / "facility", tree)
    (sr,) = yaml.safe_load((root / LAYER).read_text(encoding="utf-8"))
    del sr["wiring"]
    (root / LAYER).write_text(yaml.safe_dump([sr]) + KEPT_ANCHOR, encoding="utf-8")

    done = rewrite_wiring(root)

    assert (done.problems, done.relaid) == ([], [])
    text = (root / LAYER).read_text(encoding="utf-8")
    for line in (
        "      # Measured on the bench.\n",
        "      calibration: &curve {curve: {linear: {gain: 0.01, offset: 0.0}}}\n",
        "      # The same magnet type as QF.\n",
        "      calibration: *curve\n",
    ):
        assert line in text
    assert _served(root)["QD:RB"]["calibration"] == CAL


def test_a_fixes_file_whose_anchor_goes_with_a_joined_fix_still_reads(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[
            _add("TRIM:SP", {}, "Seen on the panel."),
            _set("QD:SP", {"sum": [{"address": "TRIM:SP"}]}, "The trim adds."),
            {
                "op": "set",
                "kind": "channel",
                "id": "BPM1:X",
                "fields": {"description": "Horizontal position."},
                "why": "Seen on the panel.",
            },
        ],
        channels=(TRIM,),
    )
    root = write_tree(tmp_path / "facility", tree)
    text = (root / FIXES).read_text(encoding="utf-8")
    assert text.count("Seen on the panel.") == 2
    first, rest = text.split("Seen on the panel.", 1)
    anchored = first + "&seen Seen on the panel." + rest.replace("Seen on the panel.", "*seen")
    (root / FIXES).write_text(anchored, encoding="utf-8")

    done = rewrite_wiring(root)

    assert done.problems == []
    # Every fix is written out here, and the run says which file that was.
    assert done.relaid == [FIXES]
    assert "seen" not in (root / FIXES).read_text(encoding="utf-8")
    summing, described = _fixes(root)
    assert summing["why"] == "The trim adds. Seen on the panel."
    assert (described["kind"], described["why"]) == ("channel", "Seen on the panel.")
    assert summing["fields"]["inputs"][1] == {"address": "TRIM:SP"}
