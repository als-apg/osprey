"""Five shapes of wiring a tree written before facility file ``/7`` holds, brought to ``/7``.

Before ``/7`` a record of several inputs did not say which input was its own
setpoint: it was served under its first input when that input had weight 1
and no earlier record of the model was served under it, and mixed otherwise.
One tree holds each shape; ``BEFORE`` is what it served under that rule. The
rewrite writes ``setpoint`` on every record of several inputs, the build
takes the tree, and it serves what it served before.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.simulation.engines import wired_channels
from osprey_facility import source_tree
from osprey_facility.build import build_facility_with_warnings
from osprey_facility.errors import RetiredWiringRefused
from osprey_facility.wiring_rewrite import old_form_files, rewrite_wiring
from tests.facility._synthetic_trees import SETTING, deck_tree, model, write_tree

MODELS = source_tree.path("models")
LAYER = source_tree.layer_entry("mml", "models")
FIXES = source_tree.path("fixes")

SKEW = {"attribute": "PolynomA", "index": 1}
DIPOLE = {"attribute": "PolynomB", "index": 0}
STEER = {"attribute": "PolynomA", "index": 0}
QD = {"device": "SR/QD"}
QF = {"device": "SR/QF"}

#: The write entries each model served before the rewrite: the addresses
#: written by name, and the record ids served mixed.
BEFORE = {
    "SR": (
        {
            "QD:SP",  # 1: the import states the inputs, the hand file adds a read
            "QD:TRIM",
            "SQ:SP",  # 1: the hand file adds an input to an imported record
            "SQ:TRIM",
            "QF:SP",  # 2: a fix sets the inputs
            "QF:TRIM",
            "OCT:SP",  # 2: a fix adds the record
            "OCT:TRIM",
            "S:SP",  # 4: one supply first in two records
            "SA:TRIM",
            "SB:TRIM",
            "T:SP",  # 4: one supply alone in an earlier record, first in a later one
            "TA:TRIM",
        },
        {"SR/SR/QF/QFB.PolynomA[1]", "SR/SR/QF/QFA.PolynomB[0]"},
    ),
    # 3: two weighted inputs.
    "LINE": ({"LQ:SP", "C1:SP", "C2:SP"}, {"LINE/LINE/Q1/Q1.PolynomA[1]"}),
}
#: What the rewrite reports, in the order it works the files.
STATED = [
    f"{LAYER}: SR/SR/QD/QD.PolynomB[1] states setpoint QD:SP",
    f"{LAYER}: SR/SR/QF/QFA.PolynomA[1] states setpoint S:SP",
    f"{LAYER}: SR/SR/QF/QFB.PolynomA[1] states no setpoint",
    f"{LAYER}: SR/SR/QF/QFA.PolynomB[0] states no setpoint",
    f"{FIXES}: SR/SR/QD/QD.PolynomB[0] states setpoint OCT:SP",
    f"{FIXES}: SR/SR/QF/QFA+1.PolynomB[1] states setpoint QF:SP",
    f"{MODELS}: SR/SR/QD/QD.PolynomA[1] states setpoint SQ:SP",
    f"{MODELS}: LINE/LINE/Q1/Q1.PolynomA[1] states no setpoint",
]


def _inputs(*addresses: str) -> list[dict[str, Any]]:
    return [{"address": address} for address in addresses]


def _tree() -> dict[str, Any]:
    tree = deck_tree()
    sr = model(tree, "SR")
    # 5: a record that only reads has no setpoint to state.
    reading = [record for record in sr["wiring"] if record.get("element") == "BPM1"]
    imported = [
        {
            "element": "QD",
            "engine": dict(SETTING),
            "inputs": _inputs("QD:SP", "QD:TRIM"),
            "reads": _inputs("QD:RB"),
        },
        {
            "slices": [{"element": "QFA"}, {"element": "QFB"}],
            "engine": dict(SETTING),
            "inputs": _inputs("QF:SP"),
        },
        {"element": "QD", "engine": SKEW, "inputs": _inputs("SQ:SP")},
        {"element": "QFA", "engine": SKEW, "on": QF, "inputs": _inputs("S:SP", "SA:TRIM")},
        {"element": "QFB", "engine": SKEW, "on": QF, "inputs": _inputs("S:SP", "SB:TRIM")},
        {"element": "QD", "engine": STEER, "on": QD, "inputs": _inputs("T:SP")},
        {"element": "QFA", "engine": DIPOLE, "on": QF, "inputs": _inputs("T:SP", "TA:TRIM")},
        *reading,
    ]
    engine_model = {key: value for key, value in sr.items() if key != "wiring"}
    tree[LAYER] = [{**copy.deepcopy(engine_model), "wiring": imported}]
    line = model(tree, "LINE")
    line["wiring"].append(
        {
            "element": "Q1",
            "engine": SKEW,
            "inputs": [
                {"address": "C1:SP", "weight": 0.5},
                {"address": "C2:SP", "weight": 0.5},
            ],
            "reads": _inputs("C:RB"),
        }
    )
    hand = [
        {"element": "QD", "engine": dict(SETTING), "reads": _inputs("QD:RB2")},
        {"element": "QD", "engine": SKEW, "inputs": _inputs("SQ:SP", "SQ:TRIM")},
    ]
    tree[MODELS] = [{"name": "SR", "wiring": hand}, line]
    on_qd = ("QD:TRIM", "SQ:SP", "SQ:TRIM", "T:SP", "OCT:SP", "OCT:TRIM")
    on_qf = ("QF:TRIM", "S:SP", "SA:TRIM", "SB:TRIM", "TA:TRIM")
    tree["records/channels.yaml"] += [
        *({"id": a, "role": "setpoint", "on": {"device": "SR/QD"}} for a in on_qd),
        *({"id": a, "role": "setpoint", "on": {"device": "SR/QF"}} for a in on_qf),
        *({"id": a, "role": "setpoint", "on": {"device": "LINE/Q1"}} for a in ("C1:SP", "C2:SP")),
        {"id": "QD:RB", "on": {"device": "SR/QD"}},
        {"id": "QD:RB2", "on": {"device": "SR/QD"}},
        {"id": "C:RB", "on": {"device": "LINE/Q1"}},
    ]
    tree[FIXES] = {
        "schema": "osprey.facility.fixes/1",
        "fixes": [
            {
                "op": "set",
                "kind": "wiring",
                "id": "SR/SR/QF/QFA+1.PolynomB[1]",
                "fields": {"inputs": _inputs("QF:SP", "QF:TRIM")},
                "was": {"inputs": {"mml": _inputs("QF:SP")}},
                "why": "The trim supply is not in the export.",
            },
            {
                "op": "add",
                "kind": "wiring",
                "id": "SR/SR/QD/QD.PolynomB[0]",
                "record": {
                    "element": "QD",
                    "engine": DIPOLE,
                    "on": QD,
                    "inputs": _inputs("OCT:SP", "OCT:TRIM"),
                },
                "why": "The octupole winding is not in the export.",
            },
        ],
    }
    return tree


def _served(root: Path) -> tuple[dict[str, tuple[set[str], set[str]]], dict[str, Any]]:
    """What each model serves for writing, as ``BEFORE`` states it, and each wiring record by id."""
    document, warnings = build_facility_with_warnings(
        root, project_name="demo", extra_checks=[], judges_kinds=False
    )
    assert warnings == []
    served = {}
    records = {}
    for built in document["models"]:
        wiring = built.get("wiring") or []
        records.update({record["id"]: record for record in wiring})
        writes = [e for e in wired_channels(wiring) if e.get("direction") == "write"]
        named = {str(e["address"]) for e in writes if not e.get("mixed")}
        served[built["name"]] = (named, {str(e["address"]) for e in writes if e.get("mixed")})
    return served, records


@pytest.fixture(scope="module")
def rewritten(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any, dict[str, str]]:
    """The tree after the rewrite, what the rewrite reported, and each file's text before."""
    root = write_tree(tmp_path_factory.mktemp("shapes") / "facility", _tree())
    before = {rel: (root / rel).read_text(encoding="utf-8") for rel in (LAYER, MODELS, FIXES)}
    with pytest.raises(RetiredWiringRefused):
        _served(root)
    assert old_form_files(root) == sorted(before)
    return root, rewrite_wiring(root), before


def test_every_record_of_several_inputs_is_given_the_key(rewritten) -> None:
    _, done, _ = rewritten

    assert done.problems == []
    assert done.setpoints == STATED


def test_the_rewritten_tree_serves_what_the_tree_served(rewritten) -> None:
    root, _, _ = rewritten

    served, _ = _served(root)

    assert {name: served[name] for name in BEFORE} == BEFORE


def test_an_import_that_states_the_inputs_gets_the_key_and_the_hand_file_adds_to_it(
    rewritten,
) -> None:
    root, _, _ = rewritten

    _, records = _served(root)

    record = records["SR/SR/QD/QD.PolynomB[1]"]
    assert record["setpoint"] == "QD:SP"
    assert [entry["address"] for entry in record["reads"]] == ["QD:RB2", "QD:RB"]
    assert records["SR/SR/QD/QD.PolynomA[1]"]["setpoint"] == "SQ:SP"


def test_a_record_a_fix_makes_gets_the_key_in_the_fix(rewritten) -> None:
    root, _, before = rewritten

    text = (root / FIXES).read_text(encoding="utf-8")
    _, records = _served(root)

    added = [line for line in text.splitlines() if line not in before[FIXES].splitlines()]
    assert [line.strip() for line in added] == ["setpoint: QF:SP", "setpoint: OCT:SP"]
    assert records["SR/SR/QF/QFA+1.PolynomB[1]"]["setpoint"] == "QF:SP"
    assert records["SR/SR/QD/QD.PolynomB[0]"]["setpoint"] == "OCT:SP"


def test_two_weighted_inputs_state_null_and_stay_mixed(rewritten) -> None:
    root, _, _ = rewritten

    _, records = _served(root)

    record = records["LINE/LINE/Q1/Q1.PolynomA[1]"]
    assert "setpoint" in record and record["setpoint"] is None
    assert [entry["address"] for entry in record["reads"]] == ["C:RB"]


def test_a_supply_two_records_start_with_is_the_setpoint_of_the_first_alone(rewritten) -> None:
    root, _, _ = rewritten

    _, records = _served(root)

    assert records["SR/SR/QF/QFA.PolynomA[1]"]["setpoint"] == "S:SP"
    assert records["SR/SR/QF/QFB.PolynomA[1]"]["setpoint"] is None
    # T:SP is the one input of an earlier record, which keeps it.
    assert "setpoint" not in records["SR/SR/QD/QD.PolynomA[0]"]
    assert records["SR/SR/QF/QFA.PolynomB[0]"]["setpoint"] is None


def test_records_of_one_input_and_records_that_only_read_are_left_alone(rewritten) -> None:
    root, done, before = rewritten

    _, records = _served(root)

    assert not [line for line in done.setpoints if "BPM1" in line or "PolynomA[0]" in line]
    reading = [record for record in records.values() if "inputs" not in record]
    assert reading and all("setpoint" not in record for record in reading)
    for rel, text in before.items():
        now = (root / rel).read_text(encoding="utf-8").splitlines()
        assert [line for line in now if "setpoint:" not in line] == text.splitlines()


def test_a_second_run_finds_nothing(rewritten) -> None:
    root, _, _ = rewritten
    texts = {rel: (root / rel).read_text(encoding="utf-8") for rel in (LAYER, MODELS, FIXES)}

    again = rewrite_wiring(root)

    assert (again.files, again.setpoints, again.problems) == ([], [], [])
    assert old_form_files(root) == []
    assert {rel: (root / rel).read_text(encoding="utf-8") for rel in texts} == texts
