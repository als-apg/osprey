"""What the rewrite holds a fix to, and what it tells the person it could not keep.

The earlier build refused a ``set`` fix whose ``was`` did not state what the
layers hold, and two fixes of one record. Such a fix was never applied, so
the rewrite refuses it too and does not write a ``was`` of its own over it.
The tests further down hold the rewritten tree to the build, and the run's
report to the comments the new text does not hold.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from osprey_facility.wiring_join import join_channels
from osprey_facility.wiring_rewrite import _main, rewrite_wiring
from tests.facility._synthetic_trees import READING, SETTING, write_tree
from tests.facility.test_wiring_rewrite_fixes import (
    HALVES,
    QF_RB,
    QF_RB_CHANNEL,
    TRIM,
    _add,
    _refused,
    _rewritten,
    _set,
    _tree,
)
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
    _fixes,
    _imported,
    _served,
)

STALE = {"curve": {"linear": {"gain": 0.5, "offset": 0.0}}}
RACK = {"id": "RACK:X", "on": {"device": "SR/QD"}}

# --- a fix that the earlier build refused --------------------------------------------


def test_a_fix_whose_was_does_not_match_the_layers_is_a_problem(tmp_path: Path) -> None:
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
                was={"calibration": {"mml": STALE}},
            )
        ],
        channels=(RB_CHANNEL,),
    )

    problem = _refused(tmp_path, tree)

    assert "set wiring SR/QD:SP" in problem
    assert "`was` does not match the layers" in problem
    assert "gain: 0.01" in problem and "refused the fix as stale" in problem


def test_a_fix_without_the_was_the_layers_call_for_is_a_problem(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        {**QD, "calibration": CAL},
        BPM,
        fixes=[_set("QD:SP", {"calibration": OTHER_CAL}, "Measured again.")],
    )

    assert "`was` is missing" in _refused(tmp_path, tree)


def test_a_sum_fix_with_a_was_no_layer_holds_is_a_problem(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[
            _set(
                "QD:SP",
                {"sum": [{"address": "TRIM:SP"}]},
                "The trim adds.",
                was={"sum": {"mml": [{"address": "OLD:SP"}]}},
            ),
            _add("TRIM:SP", {}, "The trim."),
        ],
        channels=(TRIM,),
    )

    problem = _refused(tmp_path, tree)

    assert "`was` does not match the layers" in problem and "no `was`" in problem


def test_a_was_that_spells_the_default_weight_out_is_true(tmp_path: Path) -> None:
    # The earlier build compared slices with the default weight filled in.
    spelled = [{"element": "QFA", "weight": 1.0}, {"element": "QFB", "weight": 1.0}]
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[_set("QF:SP", {"slices": HALVES}, "Half each.", was={"slices": {"mml": spelled}})],
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert fix["was"] == {"slices": {"mml": QF["slices"]}}


def test_two_fixes_of_one_record_are_a_problem(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[
            _set("QD:SP", {"calibration": CAL}, "Measured."),
            _set("QD:SP", {"calibration": OTHER_CAL}, "Measured again."),
        ],
    )

    problem = _refused(tmp_path, tree)

    assert "2 fixes name the wiring record SR/QD:SP" in problem
    assert "a record takes one fix" in problem


# --- a fix that does not read ---------------------------------------------------------


def test_a_set_fix_without_fields_is_a_problem(tmp_path: Path) -> None:
    fix = {"op": "set", "kind": "wiring", "id": "SR/QD:SP", "why": "Nothing stated."}
    tree = _tree(QF, QD, BPM, fixes=[fix])

    assert "the fix does not read" in _refused(tmp_path, tree)


@pytest.mark.parametrize("term", [{"address": ""}, {"weight": 2.0}, "TRIM:SP"])
def test_a_sum_entry_that_names_no_address_is_a_problem(tmp_path: Path, term: Any) -> None:
    tree = _tree(QF, QD, BPM, fixes=[_set("QD:SP", {"sum": [term]}, "It adds.")])

    assert "an entry of `sum` is not an `address`" in _refused(tmp_path, tree)


def test_a_layers_sum_entry_that_names_no_address_is_a_problem(tmp_path: Path) -> None:
    tree = _earlier(QF, {**QD, "sum": [{"address": ""}]}, BPM)

    problem = _refused(tmp_path, tree)

    assert "an entry of the `sum` of QD:SP" in problem and "names no address" in problem


def test_slices_in_another_order_than_the_records_say_so(tmp_path: Path) -> None:
    turned = [{"element": "QFB"}, {"element": "QFA"}]
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[_set("QF:SP", {"slices": turned}, "Turned.", was={"slices": {"mml": QF["slices"]}})],
    )

    problem = _refused(tmp_path, tree)

    assert "in another order" in problem and "(QFA, QFB)" in problem


def test_add_fixes_of_two_setpoints_of_one_quantity_are_a_problem(tmp_path: Path) -> None:
    wired = {"element": "QD", "engine": dict(SETTING)}
    tree = _tree(
        QF,
        BPM,
        fixes=[_add("QD:SP", wired, "The magnet."), _add("TRIM:SP", wired, "Its trim.")],
        channels=(TRIM,),
    )

    problem = _refused(tmp_path, tree)

    assert "add wiring SR/QD:SP" in problem and "QD:SP, TRIM:SP" in problem


def test_an_also_of_a_channel_that_only_a_layers_sum_names_is_a_problem(tmp_path: Path) -> None:
    tree = _tree(
        QF,
        {**QD, "sum": [{"address": "TRIM:SP"}]},
        BPM,
        fixes=[_add("TRIM:SP", {"also": ["TRIM:OLD"]}, "The trim has an older name.")],
        channels=(TRIM,),
    )

    problem = _refused(tmp_path, tree)

    assert "states `also` for TRIM:SP" in problem and "no fix sets that sum" in problem


def test_an_added_readback_keeps_the_calibration_its_fix_states(tmp_path: Path) -> None:
    read = {"element": "QD", "engine": dict(SETTING), "calibration": CAL}
    tree = _tree(
        QF,
        QD,
        BPM,
        fixes=[
            _add("QD:RB", read, "The readback."),
        ],
        channels=(RB_CHANNEL,),
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert fix["fields"] == {"reads": [{"address": "QD:RB", "calibration": CAL}]}
    assert _served(root)["QD:RB"]["calibration"] == CAL


# --- a rewritten tree that the build takes -------------------------------------------


def test_a_fix_that_sums_a_setpoint_of_another_node_states_the_records_node(
    tmp_path: Path,
) -> None:
    tree = _tree(
        QF, QD, BPM, fixes=[_set("QD:SP", {"sum": [{"address": "QF:SP"}]}, "QF feeds QD too.")]
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert fix["fields"]["on"] == {"device": "SR/QD"}
    served = _served(root)
    assert [item["address"] for item in served["QD:SP"]["inputs"]] == ["QD:SP", "QF:SP"]
    assert [item["address"] for item in served["QF:SP"]["inputs"]] == ["QF:SP"]


def test_a_layer_that_sums_a_setpoint_of_another_node_states_the_records_node(
    tmp_path: Path,
) -> None:
    tree = _earlier(QF, {**QD, "sum": [{"address": "QF:SP"}]}, BPM)

    root = _rewritten(tmp_path, tree)

    served = _served(root)
    assert [item["address"] for item in served["QD:SP"]["inputs"]] == ["QD:SP", "QF:SP"]


def _two_layers(fixes: list[dict[str, Any]]) -> dict[str, Any]:
    """QD wired whole by two imported layers, with ``fixes`` over them."""
    tree = _tree(QF, QD, QD_RB, BPM, fixes=fixes, channels=(RB_CHANNEL, TRIM, RACK))
    other = copy.deepcopy(tree[LAYER][0])
    other["wiring"] = [entry for entry in other["wiring"] if entry["address"].startswith("QD")]
    tree["imported/other/models.yaml"] = [other]
    return tree


def test_an_also_fix_of_a_read_two_layers_wire_states_the_read_once(tmp_path: Path) -> None:
    tree = _two_layers([_set("QD:RB", {"also": ["RACK:X"]}, "The rack serves it too.")])

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert fix["fields"] == {"reads": [{"address": "QD:RB", "also": ["RACK:X"]}]}
    assert set(fix["was"]["reads"]) == {"mml", "other"}
    assert _served(root)["QD:RB"]["also"] == ["RACK:X"]


def test_a_sum_fix_of_a_setpoint_two_layers_wire_states_the_setpoint_once(tmp_path: Path) -> None:
    tree = _two_layers(
        [
            _set("QD:SP", {"sum": [{"address": "TRIM:SP"}]}, "The trim adds."),
            _add("TRIM:SP", {}, ""),
        ]
    )

    root = _rewritten(tmp_path, tree)

    (fix,) = _fixes(root)
    assert fix["fields"] == {
        "inputs": [{"address": "QD:SP"}, {"address": "TRIM:SP"}],
        "setpoint": "QD:SP",
    }
    assert [item["address"] for item in _served(root)["QD:SP"]["inputs"]] == ["QD:SP", "TRIM:SP"]


# --- the comments of a rewritten fix and record --------------------------------------

COMMENTED_FIXES = """\
schema: osprey.facility.fixes/1
fixes:
  # The trim winding.
  - op: set  # by the magnet group
    kind: wiring
    id: SR/QD:SP
    fields:
      sum:
        # Measured in 2019.
        - {address: TRIM:SP}
    # Asked on the floor.
    why: The trim adds.  # see the logbook
  - op: add
    kind: wiring
    id: SR/TRIM:SP  # the winding's own channel
    record: {}
    why: The trim.
"""


def test_a_rewritten_fix_keeps_the_comments_of_the_keys_it_still_states(tmp_path: Path) -> None:
    tree = _tree(QF, QD, BPM, fixes=[], channels=(TRIM,))
    root = write_tree(tmp_path / "facility", tree)
    (root / FIXES).write_text(COMMENTED_FIXES, encoding="utf-8")

    done = rewrite_wiring(root)

    assert (done.problems, done.relaid) == ([], [])
    text = (root / FIXES).read_text(encoding="utf-8")
    for kept in (
        "  # The trim winding.\n  - op: set  # by the magnet group\n",
        "    # Asked on the floor.\n    why: The trim adds. The trim.  # see the logbook\n",
    ):
        assert kept in text
    # One inside the value the rewrite changed, one on the fix that joined this one.
    assert done.lost == {
        FIXES: ["line 9: # Measured in 2019.", "line 15: # the winding's own channel"]
    }


COMMENTED_WIRING = """\
  wiring:
    - address: QF:SP
      slices: [{element: QFA}, {element: QFB}]
      engine: {attribute: PolynomB, index: 1}
    - address: QD:SP
      element: QD
      engine: {attribute: PolynomB, index: 1}  # the gradient
    # Read by the rack.
    - address: QD:RB  # slow
      element: QD
      engine: {attribute: PolynomB, index: 1}  # the same quantity
"""


def test_a_comment_on_a_line_a_joined_readback_no_longer_states_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaml

    tree = _tree(QF, QD, QD_RB, fixes=[], channels=(RB_CHANNEL,))
    root = write_tree(tmp_path / "facility", tree)
    (sr,) = yaml.safe_load((root / LAYER).read_text(encoding="utf-8"))
    del sr["wiring"]
    (root / LAYER).write_text(yaml.safe_dump([sr]) + COMMENTED_WIRING, encoding="utf-8")
    lines = (root / LAYER).read_text(encoding="utf-8").splitlines()
    number = lines.index("      engine: {attribute: PolynomB, index: 1}  # the same quantity") + 1

    assert _main([str(root)]) == 0

    text = (root / LAYER).read_text(encoding="utf-8")
    # The comment above the readback stands above the record it joined, and the
    # one behind its address behind its entry.
    assert "    # Read by the rack.\n    - inputs:\n" in text
    assert "        - {address: QD:RB}  # slow\n" in text
    assert "# the gradient" in text
    said = capsys.readouterr().out
    assert f"comment not kept, {root / LAYER} line {number}: # the same quantity" in said


def test_the_module_run_names_a_file_it_wrote_out_anew(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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
    first, rest = (root / FIXES).read_text(encoding="utf-8").split("Seen on the panel.", 1)
    anchored = first + "&seen Seen on the panel." + rest.replace("Seen on the panel.", "*seen")
    (root / FIXES).write_text(anchored, encoding="utf-8")

    assert _main([str(root)]) == 0

    assert f"wrote the rewritten records of {root / FIXES} out anew" in capsys.readouterr().out


# --- a readback whose slices state no weights, by engine -----------------------------

CHANNELS = {
    "QF:SP": {"role": "setpoint", "on": {"device": "SR/QF"}},
    "QF:RB": {"on": {"device": "SR/QF"}},
}


def test_an_engine_that_served_each_channel_from_its_own_slices_joins_no_bare_readback() -> None:
    entries = [{**QF, "slices": HALVES}, QF_RB]

    paired = join_channels("SR", entries, CHANNELS)
    unpaired = join_channels("SR", entries, CHANNELS, reads_unconverted=True)

    assert paired.problems == []
    assert paired.records[0].record["slices"] == HALVES
    (problem,) = unpaired.problems
    assert "QF:RB and QF:SP name the same elements with different slices" in problem


def test_readbacks_without_a_setpoint_keep_the_refusal_of_different_slices() -> None:
    channels = {"QF:RB": CHANNELS["QF:RB"], "QF:RB2": CHANNELS["QF:RB"]}
    entries = [{**QF_RB, "slices": HALVES}, {**QF_RB, "address": "QF:RB2"}]

    (problem,) = join_channels("SR", entries, channels).problems

    assert "name the same elements with different slices" in problem


def test_the_rewrite_refuses_a_bare_readback_under_an_unpairing_engine(tmp_path: Path) -> None:
    from tests.facility._synthetic_trees import model

    tree = _earlier({**QF, "slices": HALVES}, QF_RB, QD, BPM, channels=(QF_RB_CHANNEL,))
    model(tree, "SR")["engine"] = "pyorbit"

    assert "different slices" in _refused(tmp_path, _imported(tree))


def test_a_readback_whose_slices_are_bare_names_joins_no_weighted_setpoint() -> None:
    entries = [{**QF, "slices": HALVES}, {**QF_RB, "slices": ["QFA", "QFB"]}]

    (problem,) = join_channels("SR", entries, CHANNELS).problems

    assert "QF:RB states a `weight` or `factor`" in problem


# --- fixes the rewrite cannot place ---------------------------------------------------


def test_a_set_fix_of_an_address_no_layer_wires_is_a_problem(tmp_path: Path) -> None:
    tree = _tree(QF, QD, BPM, fixes=[_set("GONE:SP", {"calibration": CAL}, "Measured.")])

    assert "no wiring record of the layers names the address GONE:SP" in _refused(tmp_path, tree)


def test_an_add_fix_of_a_channel_a_layer_wires_is_a_problem(tmp_path: Path) -> None:
    wired = {"element": "QD", "engine": dict(SETTING)}
    tree = _tree(QF, QD, BPM, fixes=[_add("QD:SP", wired, "The magnet.")])

    assert "a layer wires QD:SP" in _refused(tmp_path, tree)


def test_an_add_fix_of_a_second_setpoint_of_a_stated_quantity_is_a_problem(tmp_path: Path) -> None:
    wired = {"element": "QD", "engine": dict(SETTING)}
    tree = _tree(QF, QD, BPM, fixes=[_add("TRIM:SP", wired, "The trim.")], channels=(TRIM,))

    problem = _refused(tmp_path, tree)

    assert "the layers already state the record" in problem and "under `inputs`" in problem


def test_a_was_that_lists_an_also_in_another_order_is_true(tmp_path: Path) -> None:
    racks = tuple({"id": name, "on": {"device": "SR/BPM1"}} for name in ("RACK:A", "RACK:B"))
    tree = _tree(
        QF,
        QD,
        {**BPM, "also": ["RACK:A", "RACK:B"]},
        fixes=[
            _set(
                "BPM1:X",
                {"also": ["RACK:A"]},
                "One rack is gone.",
                was={"also": {"mml": ["RACK:B", "RACK:A"]}},
            )
        ],
        channels=racks,
    )

    root = _rewritten(tmp_path, tree)

    assert _served(root)["BPM1:X"]["also"] == ["RACK:A"]


def test_a_fix_written_on_one_line_is_written_a_key_to_a_line(tmp_path: Path) -> None:
    tree = _tree(QF, QD, BPM, fixes=[], channels=(TRIM,))
    root = write_tree(tmp_path / "facility", tree)
    (root / FIXES).write_text(
        "schema: osprey.facility.fixes/1\nfixes:\n"
        "  - {op: set, kind: wiring, id: SR/QD:SP, fields: {sum: [{address: TRIM:SP}]}, why: Adds.}\n"
        "  - {op: add, kind: wiring, id: SR/TRIM:SP, record: {}, why: The trim.}\n",
        encoding="utf-8",
    )

    assert rewrite_wiring(root).problems == []

    assert "  - op: set\n    kind: wiring\n" in (root / FIXES).read_text(encoding="utf-8")
    (fix,) = _fixes(root)
    assert fix["fields"] == {
        "inputs": [{"address": "QD:SP"}, {"address": "TRIM:SP"}],
        "setpoint": "QD:SP",
    }


LOOSE = {"address": "LOOSE:SP", "element": "QD", "engine": dict(READING)}
LOOSE_CHANNEL = {"id": "LOOSE:SP", "role": "setpoint"}


def test_a_sum_of_a_setpoint_the_rewrite_places_states_the_device_it_added(tmp_path: Path) -> None:
    by_layer = _earlier(
        QF, QD, {**LOOSE, "sum": [{"address": "QF:SP"}]}, BPM, channels=(LOOSE_CHANNEL,)
    )
    by_fix = _tree(
        QF,
        QD,
        LOOSE,
        BPM,
        fixes=[_set("LOOSE:SP", {"sum": [{"address": "QF:SP"}]}, "QF feeds it.")],
        channels=(LOOSE_CHANNEL,),
    )

    for name, tree in (("layer", by_layer), ("fix", by_fix)):
        root = _rewritten(tmp_path / name, tree)

        inputs = _served(root)["LOOSE:SP"]["inputs"]
        assert [item["address"] for item in inputs] == ["LOOSE:SP", "QF:SP"]


def test_slices_that_are_no_list_are_a_problem(tmp_path: Path) -> None:
    was = {"slices": {"mml": QF["slices"]}}
    tree = _tree(QF, QD, BPM, fixes=[_set("QF:SP", {"slices": "QFA"}, "One half.", was=was)])

    assert "other elements than the record" in _refused(tmp_path, tree)
