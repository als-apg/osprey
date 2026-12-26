"""The two entries over the own setpoint of a wiring record of several inputs.

The first writes the key with what the record had: its first input where that has
weight 1 and no earlier record of the model had it, else ``null``. The second lists the
rest. The stages of the build are the judge: they refuse the tree before and accept it
when nothing is left.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import (
    apply_plan,
    check_plan,
    load_entry_function,
    load_ledger,
    verify_examples,
)
from osprey_facility.validate import run_stages
from osprey_facility_tests._entry_trees import break_file, text_after, write_file, write_files

STEP = FACILITY_ENTRIES / "026-record-setpoint"
GUIDED = FACILITY_ENTRIES / "027-record-setpoint-by-hand"
DEVICES = "records/devices.yaml"
CHANNELS = "records/channels.yaml"
MODELS = "simulation/models.yaml"
FIXES = "provenance/fixes.yaml"
MML = "imported/mml/models.yaml"

plan: Callable[[Path], dict[str, bytes | None]] = load_entry_function(STEP / "step.py", "plan")
remaining: Callable[[Path], list[str]] = load_entry_function(GUIDED / "check.py", "remaining")

NAMES = ("SP", "T1", "T2")
BASE = {
    DEVICES: "- {id: SR/Q1, class: Quadrupole}\n",
    CHANNELS: "".join(f"- {{id: {n}, role: setpoint, on: {{device: SR/Q1}}}}\n" for n in NAMES),
}
HEAD = "- name: SR\n  engine: pyat\n  wiring:\n"
SUM = "inputs: [{address: SP}, {address: T1}]"


def _record(inputs: str, element: str = "Q1") -> str:
    return f"    - {{element: {element}, {inputs}}}\n"


def _stopped(root: Path) -> list[str]:
    """What the stages of the build refuse."""
    report = run_stages(root, project_name="ring", extra_checks=())
    return [str(error) for error in report.errors]


def _stated(root: Path, rel: str = MODELS) -> list[object]:
    """The ``setpoint`` of each record of the file, ``...`` where it states none."""
    [model] = yaml.safe_load((root / rel).read_text(encoding="utf-8"))
    return [record.get("setpoint", ...) for record in model["wiring"]]


def _stepped(root: Path, files: dict[str, str]) -> list[str]:
    """The files the step changes; it then has no more work."""
    write_files(root, {**BASE, **files})
    changes = plan(root)
    apply_plan(check_plan(changes, root))
    assert plan(root) == {}
    return sorted(changes)


@pytest.mark.parametrize(("folder", "number"), [(STEP, 26), (GUIDED, 27)])
def test_the_entry_examples_hold(folder: Path, number: int) -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.path == folder]
    assert entry.format == number
    assert verify_examples(entry) == []


def test_the_build_refuses_the_record_before_and_accepts_it_after(tmp_path: Path) -> None:
    write_files(tmp_path, {**BASE, MODELS: HEAD + _record(SUM)})
    [stop] = _stopped(tmp_path)
    assert "it has several inputs and states no `setpoint`" in stop
    assert _stepped(tmp_path, {}) == [MODELS]
    assert _stopped(tmp_path) == []
    assert remaining(tmp_path) == []


# -- what a record had ----------------------------------------------------------

HAD = {
    "first": ("[{address: SP}, {address: T1}]", "SP"),
    "weight-one": ("[{address: SP, weight: 1.0}, {address: T1}]", "SP"),
    "first-is-weighted": ("[{address: SP, weight: 0.5}, {address: T1}]", None),
    "weight-is-a-channel": ("[{address: SP, weight: T2}, {address: T1}]", None),
    "weight-is-true": ("[{address: SP, weight: true}, {address: T1}]", None),
}


@pytest.mark.parametrize("case", HAD)
def test_the_key_is_what_the_record_had(tmp_path: Path, case: str) -> None:
    inputs, had = HAD[case]
    _stepped(tmp_path, {MODELS: HEAD + _record(f"inputs: {inputs}")})
    assert _stated(tmp_path) == [had]


def test_the_first_record_by_id_keeps_a_shared_input_and_the_next_has_none(tmp_path: Path) -> None:
    """The build lists the records by id, whatever their order in the file."""
    second = _record("inputs: [{address: SP}, {address: T2}]", "QB")
    _stepped(tmp_path, {MODELS: HEAD + second + _record(SUM, "QA")})
    assert _stated(tmp_path) == [None, "SP"]


def test_a_stated_setpoint_takes_its_channel_from_a_later_record(tmp_path: Path) -> None:
    stated = _record("inputs: [{address: T1}, {address: SP}], setpoint: SP", "QA")
    _stepped(tmp_path, {MODELS: HEAD + stated + _record(SUM, "QB")})
    assert _stated(tmp_path) == ["SP", None]


def test_two_models_do_not_share_their_setpoints(tmp_path: Path) -> None:
    line = HEAD.replace("name: SR", "name: LINE")
    write_files(tmp_path, {**BASE, MODELS: HEAD + _record(SUM) + line + _record(SUM)})
    text = plan(tmp_path)[MODELS]
    assert text is not None
    assert [m["wiring"][0]["setpoint"] for m in yaml.safe_load(text)] == ["SP", "SP"]


@pytest.mark.parametrize(
    "record",
    [
        _record("inputs: [{address: SP}]"),
        _record("reads: [{address: SP}, {address: T1}]"),
        _record(f"{SUM}, setpoint: null"),
        _record(f"{SUM}, setpoint: T1"),
    ],
)
def test_a_record_with_nothing_to_state_stays(tmp_path: Path, record: str) -> None:
    assert _stepped(tmp_path, {MODELS: HEAD + record}) == []
    assert remaining(tmp_path) == []


def test_an_input_another_record_has_for_its_one_goes_to_a_person(tmp_path: Path) -> None:
    later = _record("inputs: [{address: SP}]", "QB")
    assert _stepped(tmp_path, {MODELS: HEAD + _record(SUM, "QA") + later}) == []
    [sentence] = remaining(tmp_path)
    assert sentence.startswith(f"`{MODELS}` line 4: the record `SR/SR/Q1/QA`")
    assert "which is also the setpoint of `SR/SR/Q1/QB`" in sentence


# -- where the key goes ---------------------------------------------------------


def test_the_key_goes_where_the_inputs_are_stated(tmp_path: Path) -> None:
    imported = "- name: SR\n  wiring:\n" + _record(SUM)
    hand = HEAD + _record("inputs: [{address: SP}]")
    assert _stepped(tmp_path, {MML: imported, MODELS: hand}) == [MML]
    assert _stopped(tmp_path) == []


def test_the_hand_kept_file_that_adds_the_input_takes_the_key(tmp_path: Path) -> None:
    imported = "- name: SR\n  wiring:\n" + _record("inputs: [{address: SP}]")
    assert _stepped(tmp_path, {MML: imported, MODELS: HEAD + _record(SUM)}) == [MODELS]
    assert _stopped(tmp_path) == []


def test_two_layers_that_state_the_same_inputs_count_each_once(tmp_path: Path) -> None:
    one = _record("inputs: [{address: SP}]")
    assert _stepped(tmp_path, {MML: "- name: SR\n  wiring:\n" + one, MODELS: HEAD + one}) == []


@pytest.mark.parametrize("op", ["set", "add"])
def test_a_fix_that_states_the_inputs_takes_the_key(tmp_path: Path, op: str) -> None:
    fix = {
        "set": "{op: set, kind: wiring, id: SR/SR/Q1/Q1, fields: {%s}, "
        "was: {inputs: {mml: [{address: SP}]}}, why: Because.}",
        "add": "{op: add, kind: wiring, id: SR/SR/Q1/Q1, record: {element: Q1, %s}, why: Because.}",
    }[op] % SUM
    files = {MODELS: "- {name: SR, engine: pyat}\n", FIXES: f"fixes:\n- {fix}\n"}
    if op == "set":
        files[MML] = "- name: SR\n  wiring:\n" + _record("inputs: [{address: SP}]")
    assert _stepped(tmp_path, files) == [FIXES]
    assert (tmp_path / FIXES).read_text() == f"fixes:\n- {fix}\n".replace(
        SUM, f"{SUM}, setpoint: SP"
    )
    assert _stopped(tmp_path) == []


def test_a_fix_of_a_record_another_fix_adds_takes_the_key(tmp_path: Path) -> None:
    """The inputs in force are those of the ``set``, not those of the model it adds to."""
    added = "{op: add, kind: model, id: SR, record: {engine: pyat, wiring: [{element: Q1, %s}]}, why: W}"
    set_ = "{op: set, kind: wiring, id: SR/SR/Q1/Q1, fields: {inputs: [{address: T2}, {address: SP}]}, why: W}"
    files = {FIXES: f"fixes:\n- {added % SUM}\n- {set_}\n"}
    assert _stepped(tmp_path, files) == [FIXES]
    model, fix = yaml.safe_load((tmp_path / FIXES).read_text())["fixes"]
    assert fix["fields"]["setpoint"] == "T2"
    assert "setpoint" not in model["record"]["wiring"][0]
    assert _stopped(tmp_path) == []


def test_a_record_that_goes_with_its_channels_needs_no_key(tmp_path: Path) -> None:
    """The channels are those the fix gives the record, not those of the layer."""
    fix = (
        f"{{op: set, kind: wiring, id: SR/SR/Q1/Q1, fields: {{{SUM}}}, "
        "was: {inputs: {mml: [{address: T2}]}}, why: W}"
    )
    drops = "".join(f"- {{op: drop, kind: channel, id: {name}, why: W}}\n" for name in ("SP", "T1"))
    files = {
        CHANNELS: "",
        "imported/mml/channels.yaml": BASE[CHANNELS],
        MODELS: "- {name: SR, engine: pyat}\n",
        MML: "- name: SR\n  wiring:\n" + _record("inputs: [{address: T2}]"),
        FIXES: f"fixes:\n- {fix}\n{drops}",
    }
    assert _stepped(tmp_path, files) == []
    assert remaining(tmp_path) == []


def test_a_dropped_record_needs_no_key(tmp_path: Path) -> None:
    fix = "{op: drop, kind: wiring, id: SR/SR/Q1/Q1, why: Because.}"
    files = {MML: "- name: SR\n  wiring:\n" + _record(SUM), FIXES: f"fixes:\n- {fix}\n"}
    assert _stepped(tmp_path, files) == []
    assert remaining(tmp_path) == []


# -- the text -------------------------------------------------------------------

BLOCK = "    - inputs:\n        - address: SP\n        - address: T1  # trim\n"
TEXTS = {
    "a-line-of-its-own": (
        BLOCK + "      element: Q1\n",
        BLOCK + "      setpoint: SP\n      element: Q1\n",
    ),
    "last-key": (
        "    - element: Q1\n" + BLOCK.replace("    - inputs", "      inputs"),
        "    - element: Q1\n"
        + BLOCK.replace("    - inputs", "      inputs")
        + "      setpoint: SP\n",
    ),
    "a-comment-of-the-inputs": (
        BLOCK + "        # - address: T2\n      element: Q1\n",
        BLOCK + "        # - address: T2\n      setpoint: SP\n      element: Q1\n",
    ),
    "a-list-over-lines": (
        "    - inputs: [\n        {address: SP},\n        {address: T1},\n      ]\n      element: Q1\n",
        "    - inputs: [\n        {address: SP},\n        {address: T1},\n      ]\n"
        "      setpoint: SP\n      element: Q1\n",
    ),
    "one-line": (_record(SUM), _record(f"{SUM}, setpoint: SP")),
}


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
@pytest.mark.parametrize("case", TEXTS)
def test_every_other_line_is_kept(tmp_path: Path, case: str, ending: str) -> None:
    write_files(tmp_path, BASE)
    before, after = ((HEAD + text).replace("\n", ending) for text in TEXTS[case])
    assert text_after(plan, tmp_path, MODELS, before) == after


def test_a_file_without_a_last_line_end(tmp_path: Path) -> None:
    write_files(tmp_path, BASE)
    before = HEAD + "    - element: Q1\n      inputs:\n        - address: SP\n        - address: T1"
    assert text_after(plan, tmp_path, MODELS, before) == before + "\n      setpoint: SP\n"


@pytest.mark.parametrize("address", ["SR:QD", "a,b", "on", "12", "x #y", "it's, so"])
@pytest.mark.parametrize("flow", [True, False])
def test_an_address_is_quoted_where_it_has_to_be(tmp_path: Path, address: str, flow: bool) -> None:
    name = yaml.safe_dump([address], default_flow_style=True, width=1000).strip()[1:-1]
    inputs = f"[{{address: {name}}}, {{address: T1}}]"
    record = (
        _record(f"inputs: {inputs}") if flow else f"    - inputs: {inputs}\n      element: Q1\n"
    )
    _stepped(tmp_path, {MODELS: HEAD + record})
    assert _stated(tmp_path) == [address]


SHARED = {
    "alias": f"    - &one {{element: Q1, {SUM}}}\n    - *one\n",
    "merge": f"    - &one {{element: Q1, {SUM}}}\n    - {{<<: *one, element: Q2}}\n",
}


@pytest.mark.parametrize("case", SHARED)
def test_a_shared_block_is_left_and_listed(tmp_path: Path, case: str) -> None:
    write_files(tmp_path, {**BASE, MODELS: HEAD + SHARED[case]})
    assert plan(tmp_path) == {}
    assert remaining(tmp_path)


def test_a_model_that_merges_another_is_left_and_listed(tmp_path: Path) -> None:
    """The merge brings the records in, so the second model has no text for the key."""
    model = "- &m\n  name: SR\n  engine: pyat\n  wiring:\n" + _record(SUM)
    write_files(tmp_path, {**BASE, MODELS: model + "- {<<: *m, name: LINE}\n"})
    assert plan(tmp_path) == {}
    assert len(remaining(tmp_path)) == 2


@pytest.mark.skipif(not hasattr(yaml, "CSafeLoader"), reason="the Python scanner refuses the tab")
def test_a_tab_between_two_values_is_kept(tmp_path: Path) -> None:
    tabbed = SUM.replace(", ", ",\t")
    write_files(tmp_path, {**BASE, MODELS: HEAD + _record(tabbed)})
    assert remaining(tmp_path)[0].startswith(f"`{MODELS}` line 4: ")
    after = text_after(plan, tmp_path, MODELS, HEAD + _record(tabbed))
    assert after == HEAD + _record(f"{tabbed}, setpoint: SP")


def test_one_record_that_cannot_be_written_holds_up_no_other(tmp_path: Path) -> None:
    odd = "    - ? inputs\n      : [{address: T1}, {address: T2}]\n      ? element\n      : Q9\n"
    records = [_record(SUM), odd, _record("inputs: [{address: T2}, {address: SP}]", "Q2")]
    assert _stepped(tmp_path, {MODELS: HEAD + "".join(records)}) == [MODELS]
    assert _stated(tmp_path) == ["SP", ..., "T2"]
    [sentence] = remaining(tmp_path)
    assert "`SR/SR/Q1/Q9`" in sentence


# -- what the step does not write -----------------------------------------------


def test_a_linked_file_is_left_and_listed(tmp_path: Path) -> None:
    root = tmp_path / "facility"
    write_files(root, BASE)
    target = write_file(tmp_path, "elsewhere.yaml", HEAD + _record(SUM))
    (root / "simulation").mkdir()
    (root / MODELS).symlink_to(target)
    assert plan(root) == {}
    [sentence] = remaining(root)
    assert "state `setpoint: SP`, the one it had until now" in sentence


@pytest.mark.parametrize("fault", ["unclosed", "dangling-link", "directory", "wrong-shape"])
def test_nothing_is_written_while_a_file_cannot_be_read(tmp_path: Path, fault: str) -> None:
    write_files(tmp_path, {**BASE, MODELS: HEAD + _record(SUM)})
    break_file(tmp_path, FIXES, fault)
    assert plan(tmp_path) == {}
    [sentence] = remaining(tmp_path)
    assert re.match(rf"`{FIXES}` cannot be read, .*; repair it first$", sentence)
