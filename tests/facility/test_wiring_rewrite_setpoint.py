"""The wiring rewrite states the setpoint of each record of several inputs that lacks the key.

Until facility file ``/7`` a wiring record of several inputs was served under
its first input when that input had weight 1 and no earlier record of the
model was served under it, and mixed otherwise. A record now states its own
setpoint as ``setpoint``, or ``null`` for none, and the build refuses one
that states neither. The rewrite writes the key where the record's inputs
are stated, and the rewritten tree serves what the tree served before.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors.simulation.engines import wired_channels
from osprey_facility import source_tree
from osprey_facility.build import build_facility_with_warnings
from osprey_facility.errors import FacilityBuildError, RetiredWiringRefused
from osprey_facility.wiring_rewrite import old_form_files, rewrite_wiring
from tests.facility._synthetic_trees import SETTING, deck_tree, model, write_tree
from tests.facility.test_wiring_layers import CHANNELS, FIXES, LAYER, MODELS, RB, RECORD, SP, _tree

TRIM = {"address": "TRIM:SP"}
#: What the deck gives QD's strength, which the record's own setpoint starts at.
QD_START = -1.0


def _written(tmp_path: Path, tree: dict[str, Any]) -> Path:
    return write_tree(tmp_path / "facility", tree)


def _served(root: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Each write entry the SR model serves, by address, and the kinds of the build's warnings."""
    document, warnings = build_facility_with_warnings(
        root, project_name="demo", extra_checks=[], judges_kinds=False
    )
    sr = next(m for m in document["models"] if m["name"] == "SR")
    entries = [e for e in wired_channels(sr["wiring"]) if e.get("direction") == "write"]
    return {str(e["address"]): e for e in entries}, [warning.kind for warning in warnings]


def _text(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8")


def test_a_setpoint_with_a_trim_gets_the_key_and_serves_as_it_did(tmp_path: Path) -> None:
    root = _written(tmp_path, _tree({"reads": [RB]}, {"inputs": [SP, TRIM]}))

    done = rewrite_wiring(root)

    assert done.problems == []
    assert done.setpoints == [f"{MODELS}: {RECORD} states setpoint QD:SP"]
    served, warnings = _served(root)
    assert warnings == []
    own = served["QD:SP"]
    assert "mixed" not in own
    assert own["default"] == QD_START
    assert [entry["address"] for entry in own["inputs"]] == ["QD:SP", "TRIM:SP"]
    assert RECORD not in served


def test_the_key_goes_into_the_layer_that_states_the_inputs(tmp_path: Path) -> None:
    """An imported layer states the inputs and the hand-kept file only adds a read."""
    second = {"address": "QD:RB2"}
    root = _written(tmp_path, _tree({"inputs": [SP, TRIM], "reads": [RB]}, {"reads": [second]}))
    hand = _text(root, MODELS)

    done = rewrite_wiring(root)

    assert done.files == [LAYER]
    assert done.setpoints == [f"{LAYER}: {RECORD} states setpoint QD:SP"]
    assert _text(root, MODELS) == hand
    served, warnings = _served(root)
    assert "mixed" not in served["QD:SP"]
    assert warnings == []


def test_a_hand_kept_layer_that_adds_the_input_takes_the_key(tmp_path: Path) -> None:
    """The imported record has one input; the record of several is the hand-kept file's."""
    root = _written(tmp_path, _tree({"inputs": [SP]}, {"inputs": [SP, TRIM]}))
    imported = _text(root, LAYER)

    done = rewrite_wiring(root)

    assert done.files == [MODELS]
    assert _text(root, LAYER) == imported
    served, warnings = _served(root)
    assert "mixed" not in served["QD:SP"]
    assert warnings == []


def test_a_set_fix_that_states_the_inputs_takes_the_key(tmp_path: Path) -> None:
    tree = _tree({"inputs": [SP], "reads": [RB]}, {"reads": [RB]})
    tree[FIXES] = {
        "schema": "osprey.facility.fixes/1",
        "fixes": [
            {
                "op": "set",
                "kind": "wiring",
                "id": RECORD,
                "fields": {"inputs": [{"address": "QD:SP"}, {"address": "TRIM:SP"}]},
                "was": {"inputs": {"mml": [{"address": "QD:SP"}]}},
                "why": "The trim supply is not in the export.",
            }
        ],
    }
    root = _written(tmp_path, tree)

    done = rewrite_wiring(root)

    assert done.files == [FIXES]
    (fix,) = yaml.safe_load(_text(root, FIXES))["fixes"]
    assert fix["fields"]["setpoint"] == "QD:SP"
    assert fix["was"] == {"inputs": {"mml": [{"address": "QD:SP"}]}}
    served, _warnings = _served(root)
    assert "mixed" not in served["QD:SP"]


def test_a_record_that_only_a_fix_adds_takes_the_key_in_the_fix(tmp_path: Path) -> None:
    tree = deck_tree()
    sr = model(tree, "SR")
    sr["wiring"] = [record for record in sr["wiring"] if record.get("element") != "QD"]
    tree["records/channels.yaml"] += [dict(channel) for channel in CHANNELS]
    tree[FIXES] = {
        "schema": "osprey.facility.fixes/1",
        "fixes": [
            {
                "op": "add",
                "kind": "wiring",
                "id": RECORD,
                "record": {
                    "element": "QD",
                    "engine": dict(SETTING),
                    "on": {"device": "SR/QD"},
                    "inputs": [{"address": "QD:SP"}, {"address": "TRIM:SP"}],
                },
                "why": "The winding is not in the export.",
            }
        ],
    }
    root = _written(tmp_path, tree)

    done = rewrite_wiring(root)

    assert done.setpoints == [f"{FIXES}: {RECORD} states setpoint QD:SP"]
    (fix,) = yaml.safe_load(_text(root, FIXES))["fixes"]
    assert fix["record"]["setpoint"] == "QD:SP"
    served, _warnings = _served(root)
    assert served["QD:SP"]["default"] == QD_START


def test_two_weighted_inputs_are_given_null_and_stay_mixed(tmp_path: Path) -> None:
    """An amplitude two cavities share: no input of weight 1, so none was its setpoint."""
    halves = [{"address": "QD:SP", "weight": 0.5}, {"address": "TRIM:SP", "weight": 0.5}]
    root = _written(tmp_path, _tree({"reads": [RB]}, {"inputs": halves}))

    done = rewrite_wiring(root)

    assert done.setpoints == [f"{MODELS}: {RECORD} states no setpoint"]
    assert "    setpoint: null\n" in _text(root, MODELS)
    served, warnings = _served(root)
    assert served[RECORD]["mixed"] is True
    assert warnings == []


def _shared_supply_tree(*, anchored: bool) -> dict[str, Any]:
    """Two skew strengths of the QF magnets that both start with the supply S:SP."""
    tree = deck_tree()
    shared = {"address": "S:SP"}
    for element, trim in (("QFA", "SA:TRIM"), ("QFB", "SB:TRIM")):
        first = shared if anchored else dict(shared)
        model(tree, "SR")["wiring"].append(
            {
                "element": element,
                "engine": {"attribute": "PolynomA", "index": 1},
                "inputs": [first, {"address": trim}],
            }
        )
    tree["records/channels.yaml"] += [
        {"id": address, "role": "setpoint", "on": {"device": "SR/QF"}}
        for address in ("S:SP", "SA:TRIM", "SB:TRIM")
    ]
    return tree


def test_a_record_whose_first_input_an_earlier_record_had_is_given_null(tmp_path: Path) -> None:
    """Two strengths start with one supply: the first in the model had it, the second was mixed."""
    root = _written(tmp_path, _shared_supply_tree(anchored=False))

    done = rewrite_wiring(root)

    assert done.setpoints == [
        f"{MODELS}: SR/SR/QF/QFA.PolynomA[1] states setpoint S:SP",
        f"{MODELS}: SR/SR/QF/QFB.PolynomA[1] states no setpoint",
    ]
    served, warnings = _served(root)
    assert "mixed" not in served["S:SP"]
    assert served["SR/SR/QF/QFB.PolynomA[1]"]["mixed"] is True
    assert warnings == []


@pytest.mark.parametrize("write", [False, True], ids=["plan", "write"])
def test_a_later_record_of_the_one_input_is_named_as_the_conflict_to_come(
    tmp_path: Path, write: bool
) -> None:
    """A supply first in a record of several inputs, then the one input of a later record.

    The first record was served under the supply and the later one mixed. A
    record of one input owns it now, so the two conflict: the rewrite states
    what the first had, says so, and the build stops at the pair.
    """
    tree = deck_tree()
    skew = {"attribute": "PolynomA", "index": 1}
    model(tree, "SR")["wiring"] += [
        {"element": "QFA", "engine": skew, "inputs": [{"address": "S:SP"}, {"address": "S:TRIM"}]},
        {"element": "QFB", "engine": skew, "inputs": [{"address": "S:SP"}]},
    ]
    tree["records/channels.yaml"] += [
        {"id": address, "role": "setpoint", "on": {"device": "SR/QF"}}
        for address in ("S:SP", "S:TRIM")
    ]
    root = _written(tmp_path, tree)
    first, later = "SR/SR/QF/QFA.PolynomA[1]", "SR/SR/QF/QFB.PolynomA[1]"

    done = rewrite_wiring(root, write=write)

    assert done.problems == []
    assert done.setpoints == [f"{MODELS}: {first} states setpoint S:SP"]
    detail = f"`setpoint` names S:SP, which is the setpoint of record {later}"
    assert done.conflicts == [f"{MODELS}: wiring {first} — {detail}"]
    if write:
        with pytest.raises(FacilityBuildError) as stopped:
            _served(root)
        assert f"wiring-conflict: wiring {first} — {detail}" in str(stopped.value)
        assert rewrite_wiring(root).files == []


def test_inputs_stated_by_an_alias_are_named_and_nothing_is_written(tmp_path: Path) -> None:
    """The text of an alias stands elsewhere, so the key has no line to follow."""
    root = _written(tmp_path, _shared_supply_tree(anchored=True))
    before = _text(root, MODELS)
    assert "*id" in before

    done = rewrite_wiring(root)

    (problem,) = done.problems
    assert "`inputs` is not written out here" in problem
    assert "state `setpoint: null` for SR/SR/QF/QFB.PolynomA[1] by hand" in problem
    assert (done.files, done.setpoints) == ([], [])
    assert _text(root, MODELS) == before


def test_the_build_refuses_the_earlier_form_and_takes_the_rewritten_tree(tmp_path: Path) -> None:
    root = _written(tmp_path, _tree({"reads": [RB]}, {"inputs": [SP, TRIM]}))

    with pytest.raises(RetiredWiringRefused) as refused:
        _served(root)

    assert refused.value.files == (MODELS,)
    assert str(refused.value).splitlines()[-1].startswith("osprey init --revalidate ")
    assert old_form_files(root) == [MODELS]
    rewrite_wiring(root)
    assert old_form_files(root) == []
    _served(root)


def test_the_key_stands_under_the_inputs_and_every_other_line_is_kept(tmp_path: Path) -> None:
    root = _written(tmp_path, _tree({"reads": [RB]}, {"inputs": [SP, TRIM]}))
    path = root / MODELS
    before = path.read_text(encoding="utf-8")
    marked = before.replace(
        "    - address: TRIM:SP\n", "    - address: TRIM:SP  # the trim winding\n"
    ).replace("- name: SR\n", "# The ring.\n- name: SR\n")
    assert marked != before
    path.write_text(marked, encoding="utf-8")

    done = rewrite_wiring(root)

    assert done.lost == {}
    after = path.read_text(encoding="utf-8")
    assert after == marked.replace(
        "    - address: TRIM:SP  # the trim winding\n",
        "    - address: TRIM:SP  # the trim winding\n    setpoint: QD:SP\n",
    )


def test_a_record_written_on_one_line_takes_the_key_on_that_line(tmp_path: Path) -> None:
    root = _written(tmp_path, _tree({"reads": [RB]}, {"inputs": [SP, TRIM]}))
    path = root / MODELS
    models = yaml.safe_load(path.read_text(encoding="utf-8"))
    one_line = (
        "  - {element: QD, engine: {attribute: PolynomB, index: 1}, "
        "inputs: [{address: 'QD:SP'}, {address: 'TRIM:SP'}]}  # by hand\n"
    )
    rest = yaml.safe_dump(models[1:], sort_keys=False)
    path.write_text(f"- name: SR\n  wiring:\n{one_line}{rest}", encoding="utf-8")

    done = rewrite_wiring(root)

    assert done.problems == []
    assert (
        "inputs: [{address: 'QD:SP'}, {address: 'TRIM:SP'}], setpoint: QD:SP}  # by hand\n"
        in path.read_text(encoding="utf-8")
    )
    served, _warnings = _served(root)
    assert "mixed" not in served["QD:SP"]


def test_a_second_run_changes_nothing(tmp_path: Path) -> None:
    root = _written(tmp_path, _tree({"inputs": [SP]}, {"inputs": [SP, TRIM]}))
    rewrite_wiring(root)
    texts = {rel: _text(root, rel) for rel in (MODELS, LAYER)}

    again = rewrite_wiring(root)

    assert (again.files, again.setpoints, again.problems) == ([], [], [])
    assert old_form_files(root) == []
    assert {rel: _text(root, rel) for rel in (MODELS, LAYER)} == texts


def test_a_plan_writes_nothing(tmp_path: Path) -> None:
    root = _written(tmp_path, _tree({"reads": [RB]}, {"inputs": [SP, TRIM]}))
    before = _text(root, MODELS)

    planned = rewrite_wiring(root, write=False)

    assert planned.files == [source_tree.path("models")]
    assert _text(root, MODELS) == before


def test_inputs_that_come_through_a_merge_key_are_named_and_nothing_is_written(
    tmp_path: Path,
) -> None:
    """A record written ``<<: *base`` has no ``inputs`` line of its own to follow."""
    root = _written(tmp_path, _shared_supply_tree(anchored=False))
    path = root / MODELS
    text = path.read_text(encoding="utf-8")
    first = (
        "  - element: QFA\n    engine:\n      attribute: PolynomA\n      index: 1\n"
        "    inputs:\n    - address: S:SP\n    - address: SA:TRIM\n"
    )
    second = (
        "  - element: QFB\n    engine:\n      attribute: PolynomA\n      index: 1\n"
        "    inputs:\n    - address: S:SP\n    - address: SB:TRIM\n"
    )
    assert first in text and second in text
    merged = text.replace(first, first.replace("  - element", "  - &base\n    element"))
    merged = merged.replace(second, "  - <<: *base\n    element: QFB\n")
    path.write_text(merged, encoding="utf-8")

    done = rewrite_wiring(root)

    (problem,) = done.problems
    assert "`inputs` is not written out here" in problem
    assert "for SR/SR/QF/QFB.PolynomA[1] by hand" in problem
    assert path.read_text(encoding="utf-8") == merged
