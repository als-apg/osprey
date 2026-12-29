"""The guided entry over the wiring a person has to state per quantity.

It names each record and each fix that still names one channel address, with
file and line, and nothing of a tree that is finished: neither the files the
step before it wrote, nor those a person wrote as the guide says. The guide's
own answers are held to the build's loader and combiner.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.simulation.engines import wired_channels
from osprey_facility.combine import combine
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from osprey_facility.sources import load_sources, read_yaml
from osprey_facility_tests._entry_trees import apply_step, reads_what_the_build_reads, write_files

ENTRY = FACILITY_ENTRIES / "018-wiring-per-quantity-by-hand"
STEP = FACILITY_ENTRIES / "017-wiring-per-quantity"
MODELS = "simulation/models.yaml"
LAYER = "imported/mml/models.yaml"
CHANNELS = "records/channels.yaml"
FIXES = "provenance/fixes.yaml"

remaining: Callable[[Path], list[str]] = load_entry_function(ENTRY / "check.py", "remaining")
plan: Callable[[Path], dict[str, bytes | None]] = load_entry_function(STEP / "step.py", "plan")

GRADIENT = "engine: {attribute: PolynomB, index: 1}"
OLD = f"{{address: 'QD:SP', element: QD, {GRADIENT}}}"
NEW = f"{{inputs: [{{address: 'QD:SP'}}], element: QD, {GRADIENT}}}"
QD_ID = "SR/SR/QD/QD.PolynomB[1]"
RECORDS = """\
- {id: 'QD:SP', role: setpoint, on: {device: SR/QD}}
- {id: 'QD:RB', on: {device: SR/QD}}
- {id: 'QD:RACK', on: {device: SR/QD}}
- {id: 'TRIM:SP', role: setpoint, on: {device: SR/TRIM}}
- {id: 'QF:RB', on: {device: SR/QF}}
- {id: 'QF:RB2', on: {device: SR/QF}}
"""


def _sr(*records: str) -> str:
    """The models file of one model, a record to a line from line 4 on."""
    return "- name: SR\n  engine: pyat\n  wiring:\n" + "".join(f"  - {r}\n" for r in records)


def _fix(op: str, name: str, more: str = "") -> str:
    """A fixes file of one wiring fix, on line 2."""
    return f"fixes:\n- {{op: {op}, kind: wiring, id: '{name}', {more}why: Because.}}\n"


def _wiring(root: Path) -> dict[str, dict[str, Any]]:
    """The wiring the build combines, by id; nothing is left and the build states no stop."""
    assert remaining(root) == []
    loaded = load_sources(root)
    assert [str(error) for error in loaded.errors] == []
    combined = combine(loaded.sources)
    assert [str(error) for error in combined.errors] == []
    [model] = combined.document["models"]
    return {record["id"]: record for record in model["wiring"]}


def test_the_entry_examples_hold() -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.slug == "wiring-per-quantity-by-hand"]
    assert (entry.format, entry.kind) == (18, "guided")
    assert verify_examples(entry) == []


# -- what is named --------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(p.name for p in (STEP / "example").iterdir()))
def test_a_tree_the_step_worked_on_names_the_old_records_it_left(case: str) -> None:
    root = STEP / "example" / case
    models = [root / "after" / MODELS, *(root / "after").glob("imported/*/models.yaml")]
    left = [
        record["address"]
        for path in models
        if path.is_file()
        for model in read_yaml(path.read_text(encoding="utf-8"))
        for record in model["wiring"]
        if "address" in record
    ]
    named = [re.findall("the address `([^`]+)`", said)[0] for said in remaining(root / "after")]
    assert named == left
    assert bool(left) == case.startswith("two-setpoints")
    assert len(remaining(root / "before")) > len(left)


@pytest.mark.parametrize("rel", [MODELS, LAYER, "imported/other/models.yaml"])
def test_an_old_record_is_named_in_every_models_file(tmp_path: Path, rel: str) -> None:
    write_files(tmp_path, {rel: _sr(NEW, OLD)})
    [left] = remaining(tmp_path)
    assert left.startswith(f"`{rel}` line 5: the wiring of `SR` states a record for the address ")
    assert "`QD:SP`" in left


def test_the_files_are_named_in_order_and_the_fixes_last(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {FIXES: _fix("drop", "SR/QD:SP"), LAYER: _sr(OLD, OLD), MODELS: _sr(OLD)},
    )
    assert [left.partition(": ")[0] for left in remaining(tmp_path)] == [
        f"`{MODELS}` line 4",
        f"`{LAYER}` line 4",
        f"`{LAYER}` line 5",
        f"`{FIXES}` line 2",
    ]


@pytest.mark.parametrize(
    "fix",
    [
        _fix("set", "SR/QD:SP", "fields: {calibration: {}}, "),
        _fix("set", "SR/QD:SP", "fields: {also: ['QD:RACK']}, "),
        _fix("set", "SR/GONE:SP", "fields: {calibration: {}}, "),
        _fix("drop", "SR/QD:SP"),
        _fix("drop", "SR/GONE:SP"),
        _fix("add", "SR/QD:SP", "record: {element: QD}, "),
        _fix("add", "SR/QD:SP", f"record: {OLD}, "),
        _fix("set", QD_ID, "fields: {also: ['QD:RACK']}, "),
    ],
    ids=["set", "also", "gone", "drop", "drop-gone", "add", "add-with-address", "also-on-record"],
)
def test_an_old_fix_is_named(tmp_path: Path, fix: str) -> None:
    write_files(tmp_path, {FIXES: fix, LAYER: _sr(NEW), CHANNELS: RECORDS})
    [left] = remaining(tmp_path)
    assert left.startswith(f"`{FIXES}` line 2: the fix `SR/")


@pytest.mark.parametrize(
    "fix",
    [
        _fix("set", QD_ID, "fields: {calibration: {}}, "),
        _fix("drop", QD_ID),
        _fix("drop", "SR/SR/GONE/QD.PolynomB[1]"),
        _fix("add", QD_ID, f"record: {NEW}, "),
        "fixes:\n- {op: drop, kind: channel, id: 'QD:SP', why: Because.}\n",
        "fixes:\n- {op: drop, kind: device, id: SR/QD, why: Because.}\n",
    ],
    ids=["set", "drop", "drop-gone", "add", "channel", "device"],
)
def test_a_fix_that_names_a_quantity_or_something_else_is_not(tmp_path: Path, fix: str) -> None:
    write_files(tmp_path, {FIXES: fix, LAYER: _sr(NEW), CHANNELS: RECORDS})
    assert remaining(tmp_path) == []


@pytest.mark.parametrize("known_by", ["record", "imported-record", "channel-fix", "wiring"])
def test_an_address_with_slashes_is_told_from_the_name_of_a_quantity(
    tmp_path: Path, known_by: str
) -> None:
    """``sr/mag/qd/current`` is an address, and may also read as a node and its quantity."""
    channel = "{id: sr/mag/qd/current, role: setpoint, on: {device: sr/mag/qd}}"
    tree = {FIXES: _fix("drop", "SR/sr/mag/qd/current"), LAYER: _sr(NEW)}
    if known_by == "record":
        tree[CHANNELS] = f"- {channel}\n"
    elif known_by == "imported-record":
        tree["imported/mml/channels.yaml"] = f"- {channel}\n"
    elif known_by == "channel-fix":
        tree[FIXES] += "- {op: add, kind: channel, id: sr/mag/qd/current, record: {}, why: .}\n"
    else:
        tree[MODELS] = _sr("{address: sr/mag/qd/current, element: QD}")
    write_files(tmp_path, tree)
    assert f"`{FIXES}` line 2" in remaining(tmp_path)[-1]

    record = "{inputs: [{address: sr/mag/qd/current}], engine: {attribute: current}}"
    write_files(tmp_path, {LAYER: _sr(record), MODELS: "[]\n", CHANNELS: f"- {channel}\n"})
    assert remaining(tmp_path) == []


def test_a_record_met_twice_is_named_once(tmp_path: Path) -> None:
    aliased = f"- name: SR\n  wiring: &w\n  - &r {OLD}\n  - *r\n- name: X\n  wiring: *w\n"
    write_files(tmp_path, {LAYER: aliased})
    [left] = remaining(tmp_path)
    assert "line 3: the wiring of `SR`" in left


def test_an_address_merged_in_is_named(tmp_path: Path) -> None:
    write_files(tmp_path, {LAYER: _sr(f"&r {OLD}", "{<<: *r, element: QF}")})
    assert ["line 4" in left or "line 5" in left for left in remaining(tmp_path)] == [True, True]


@pytest.mark.parametrize("held", ["file-link", "directory-link", "another-repository"])
def test_a_layer_that_is_not_this_repositorys_is_named(tmp_path: Path, held: str) -> None:
    root = write_files(tmp_path / "facility", {LAYER: _sr(OLD), CHANNELS: RECORDS})
    if held == "another-repository":
        write_files(root, {"imported/mml/.git": "gitdir: elsewhere\n"})
    else:
        link = root / LAYER if held == "file-link" else (root / LAYER).parent
        link.rename(tmp_path / "elsewhere")
        link.symlink_to(tmp_path / "elsewhere")
    assert plan(root) == {}
    [left] = remaining(root)
    assert left.startswith(f"`{LAYER}` line 4: ")


def test_a_file_that_wires_nothing_names_nothing(tmp_path: Path) -> None:
    assert remaining(tmp_path) == []
    write_files(tmp_path, {MODELS: _sr(OLD), LAYER: "", CHANNELS: "[]\n", FIXES: "{}\n"})
    [left] = remaining(tmp_path)
    assert left.startswith(f"`{MODELS}` line 4: ")


# -- the files the step does not read -------------------------------------------

#: Texts no file of a facility may hold, and that seem to wire nothing.
BROKEN = [
    *("word\n", "- word\n- {name: SR, wiring: x}\n", "- {name: SR, wiring: [x]}\n"),
    *("x: [unclosed\n", "- {d: 2026-13-45}\n", "&a [*a]\n", "\0"),
    "- &a {name: SR, wiring: [&r {engine: *r}], <<: *a}\n",
]


@pytest.mark.parametrize("text", BROKEN)
@pytest.mark.parametrize("rel", [LAYER, CHANNELS, "records/devices.yaml", FIXES])
def test_the_file_that_kept_the_step_from_its_work_is_named_first(
    tmp_path: Path, rel: str, text: str
) -> None:
    write_files(tmp_path, {MODELS: _sr(OLD), CHANNELS: RECORDS, rel: text})
    assert plan(tmp_path) == {}
    first, left = remaining(tmp_path)
    assert first.startswith(f"`{rel}`") and first.endswith("; repair it")
    assert left.startswith(f"`{MODELS}` line 4: ")


def _put_a_link_to_nowhere(root: Path, rel: str) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).symlink_to(root / "nowhere")


@pytest.mark.parametrize("rel", ["imported", "imported/mml", LAYER, "provenance", FIXES])
def test_a_link_to_nowhere_is_named_where_wiring_may_lie_behind_it(
    tmp_path: Path, rel: str
) -> None:
    _put_a_link_to_nowhere(tmp_path, rel)
    [left] = remaining(tmp_path)
    assert left.startswith(f"`{rel}` ") and left.endswith("; repair it")


@pytest.mark.parametrize("rel", [LAYER, FIXES])
def test_an_unreadable_file_that_seems_to_wire_a_channel_is_named(tmp_path: Path, rel: str) -> None:
    text = {LAYER: _sr(OLD), FIXES: _fix("drop", "SR/QD:SP")}[rel]
    write_files(tmp_path, {rel: text})
    (tmp_path / rel).write_bytes(text.encode() + b"# \xff\n")
    assert remaining(tmp_path) == [f"`{rel}` cannot be read; repair it"]


@pytest.mark.parametrize("text", BROKEN)
@pytest.mark.parametrize("rel", [CHANNELS, "imported/mml/channels.yaml"])
def test_a_broken_file_that_wires_nothing_is_left_to_the_build(
    tmp_path: Path, rel: str, text: str
) -> None:
    write_files(tmp_path, {LAYER: _sr(NEW), rel: text})
    assert remaining(tmp_path) == []


@pytest.mark.parametrize(
    ("rel", "text", "line"),
    [
        (LAYER, _sr(NEW, OLD.replace("element: QD", "element: {a: b}")), 5),
        (LAYER, _sr("{inputs: ['QD:SP'], element: QD}", OLD), 4),
        (LAYER, _sr("{reads: 5, element: QD}", OLD), 4),
        (LAYER, "- name: SR\n  wiring: {address: 'QD:SP'}\n", 1),
        (CHANNELS, RECORDS + "- {id: 'X:SP', role: [setpoint]}\n", 7),
        (FIXES, "fixes:\n- {op: set, kind: [wiring], id: SR/QD, why: Because.}\n", 2),
        (FIXES, _fix("set", QD_ID, "fields: {reads: 5}, "), 2),
    ],
    ids=["element", "inputs", "reads", "wiring", "role", "kind", "fields"],
)
def test_a_value_of_the_wrong_shape_is_named_by_its_line(
    tmp_path: Path, rel: str, text: str, line: int
) -> None:
    write_files(tmp_path, {MODELS: _sr(OLD), CHANNELS: RECORDS, rel: text})
    assert plan(tmp_path) == {}
    first = remaining(tmp_path)[0]
    assert first == f"`{rel}` line {line}: a value here has the wrong shape; repair it"


# -- what the guide says --------------------------------------------------------


def _guide() -> str:
    return (ENTRY / "guide.md").read_text(encoding="utf-8")


def test_the_guides_two_forms_are_one_quantity(tmp_path: Path) -> None:
    old, new = [
        "- name: SR\n  engine: pyat\n  wiring:\n" + re.sub("^", "  ", block, flags=re.M)
        for block in re.findall(r"```yaml\n(.*?)```", _guide(), flags=re.S)
    ]
    root = write_files(tmp_path, {MODELS: old, CHANNELS: RECORDS})
    assert len(remaining(root)) == 2
    apply_step(plan, root)
    assert read_yaml((root / MODELS).read_text(encoding="utf-8")) == read_yaml(new)
    assert list(_wiring(root)) == [QD_ID]
    assert f"`{QD_ID}`" in _guide()


def test_the_guides_number_runs_the_step_again() -> None:
    [number] = re.findall(r"`\.osprey-format`[^`]*`(\d+)`", _guide())
    assert int(number) + 1 == int(STEP.name.partition("-")[0])


def _left_by_the_step(root: Path, tree: dict[str, str]) -> None:
    """Lay *tree*, which the step leaves as it is and the check has something to say about."""
    write_files(root, {CHANNELS: RECORDS, **tree})
    apply_step(plan, root)
    assert {rel: (root / rel).read_text(encoding="utf-8") for rel in tree} == tree
    assert remaining(root)


@pytest.mark.parametrize("where", [LAYER, MODELS])
def test_two_setpoints_that_add_up_are_the_inputs_of_one_record(tmp_path: Path, where: str) -> None:
    trim = OLD.replace("QD:SP", "TRIM:SP")
    records = {LAYER: [OLD, OLD.replace("SP", "RB")]}
    records.setdefault(where, []).append(trim)
    _left_by_the_step(tmp_path, {rel: _sr(*listed) for rel, listed in records.items()})

    inputs = "inputs: [{address: 'QD:SP'}, {address: 'TRIM:SP', weight: 0.5}]"
    record = f"{{{inputs}, reads: [{{address: 'QD:RB'}}], on: {{device: SR/QD}}, element: QD, {GRADIENT}}}"
    write_files(tmp_path, dict.fromkeys(records, "- {name: SR, wiring: []}\n"))
    write_files(tmp_path, {LAYER: _sr(record)})
    assert [i["address"] for i in _wiring(tmp_path)[QD_ID]["inputs"]] == ["QD:SP", "TRIM:SP"]


@pytest.mark.parametrize("own", ["TRIM:RACK", None])
def test_a_sum_becomes_further_inputs(tmp_path: Path, own: str | None) -> None:
    """The step has put the bare record of the term in the new form already."""
    main = OLD.replace("element: QD", "element: QD, sum: [{address: 'TRIM:SP', weight: 0.5}]")
    also = f", also: ['{own}']" if own else ""
    old = _sr(main, OLD.replace("SP", "RB"), f"{{address: 'TRIM:SP'{also}}}")
    write_files(tmp_path, {CHANNELS: RECORDS, LAYER: old})
    apply_step(plan, tmp_path)
    assert ["`QD:SP`" in left or "`QD:RB`" in left for left in remaining(tmp_path)] == [True, True]
    assert f"inputs:\n      - {{address: 'TRIM:SP'{also}}}" in (tmp_path / LAYER).read_text()

    inputs = f"inputs: [{{address: 'QD:SP'}}, {{address: 'TRIM:SP', weight: 0.5{also}}}], setpoint: 'QD:SP'"
    record = f"{{{inputs}, reads: [{{address: 'QD:RB'}}], on: {{device: SR/QD}}, element: QD, {GRADIENT}}}"
    write_files(tmp_path, {LAYER: _sr(record)})
    wiring = _wiring(tmp_path)
    assert list(wiring) == [QD_ID]
    main_entry, term, readback = wired_channels(list(wiring.values()))
    assert main_entry["inputs"] == [
        {"address": "QD:SP", "weight": 1.0},
        {"address": "TRIM:SP", "weight": 0.5},
    ]
    assert (term["address"], term["held"], term.get("also")) == ("TRIM:SP", True, own and [own])
    assert readback["address"] == "QD:RB"


def test_the_guide_never_drops_a_sum() -> None:
    items = re.split(r"^(?=\d+\. )", _guide(), flags=re.M)
    [second] = [item for item in items if item.startswith("2. ")]
    [anything] = [item for item in items if item.startswith("11. ")]
    assert "`sum`" in second and "`weight`" in second
    assert "`sum`" in anything
    assert "`further-address-facts-by-hand`" in second


def _slices(a: str, b: str) -> str:
    return f"slices: [{{element: QFA{a}}}, {{element: {b}}}], {GRADIENT}"


def test_readings_whose_slices_differ_are_one_record_or_two(tmp_path: Path) -> None:
    whole, halves = _slices("", "QFB"), _slices(", weight: 0.5", "QFB, weight: 0.5")
    old = "{{address: 'QF:RB{}', {}}}"
    _left_by_the_step(tmp_path, {LAYER: _sr(old.format("", whole), old.format("2", halves))})
    scale = "calibration: {curve: {linear: {gain: 2.0, offset: 0.0}}}"
    reads = f"reads: [{{address: 'QF:RB'}}, {{address: 'QF:RB2', {scale}}}]"
    write_files(tmp_path, {LAYER: _sr(f"{{{reads}, {whole}}}")})
    assert list(_wiring(tmp_path)) == ["SR/SR/QF/QFA+1.PolynomB[1]"]

    other = _slices("", "QFC")
    _left_by_the_step(tmp_path, {LAYER: _sr(old.format("", whole), old.format("2", other))})
    one, two = (f"reads: [{{address: 'QF:RB{n}'}}], {s}" for n, s in (("", whole), ("2", other)))
    write_files(tmp_path, {LAYER: _sr(f"{{{one}}}", f"{{{two}}}")})
    assert any("layer-duplicate" in str(error) for error in load_sources(tmp_path).errors)
    write_files(tmp_path, {LAYER: _sr(f"{{{one}}}", f"{{{two}, on: {{device: SR/QF2}}}}")})
    assert len(_wiring(tmp_path)) == 2


def _gain(gain: float) -> str:
    return f"{{curve: {{linear: {{gain: {gain}, offset: 0.0}}}}}}"


def _set_gain(name: str, was: float | None) -> str:
    held = f"was: {{calibration: {{mml: {_gain(was)}}}}}, " if was is not None else ""
    return _fix("set", name, f"fields: {{calibration: {_gain(0.03)}}}, {held}")


@pytest.mark.parametrize("was", [0.01, None])
def test_a_fix_with_a_stale_was_states_what_the_layer_holds_now(
    tmp_path: Path, was: float | None
) -> None:
    old = OLD.replace("}}", f"}}, calibration: {_gain(0.02)}}}")
    _left_by_the_step(tmp_path, {LAYER: _sr(old), FIXES: _set_gain("SR/QD:SP", was)})
    write_files(
        tmp_path,
        {
            LAYER: _sr(
                NEW.replace(
                    "PolynomB, index: 1}}", f"PolynomB, index: 1}}, calibration: {_gain(0.02)}}}"
                )
            ),
            FIXES: _set_gain(QD_ID, 0.02),
        },
    )
    linear = _wiring(tmp_path)[QD_ID]["calibration"]["curve"]["linear"]
    assert linear["gain"] == 0.03


def test_two_files_that_contradict_each_other_are_settled_by_a_fix(tmp_path: Path) -> None:
    old = OLD.replace("}}", f"}}, calibration: {_gain(0.02)}}}")
    hand = _sr(f"{{address: 'QD:SP', calibration: {_gain(0.03)}}}")
    _left_by_the_step(tmp_path, {LAYER: _sr(old), MODELS: hand})
    new = NEW.replace("index: 1}}", f"index: 1}}, calibration: {_gain(0.02)}}}")
    write_files(tmp_path, {LAYER: _sr(new), MODELS: "[]\n", FIXES: _set_gain(QD_ID, 0.02)})
    assert _wiring(tmp_path)[QD_ID]["calibration"]["curve"]["linear"]["gain"] == 0.03


def test_a_tab_and_an_empty_block_of_fixes_change_nothing(tmp_path: Path) -> None:
    reads_what_the_build_reads(
        remaining, ENTRY / "example/different-slices/before", tmp_path / "facility"
    )
