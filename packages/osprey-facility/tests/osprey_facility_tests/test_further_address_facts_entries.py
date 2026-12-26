"""The two entries over the facts a further address of a wired channel states.

The first deletes what repeats the main address, the second lists the rest. The
stages of the build are the judge: they refuse the tree before and accept it when
nothing is left. Each way out keeps the kind and the unit both addresses had.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_facility import RECORD_FACTS
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import (
    apply_plan,
    check_plan,
    load_entry_function,
    load_ledger,
    verify_examples,
)
from osprey_facility.pairing import simulated_pairs
from osprey_facility.records import FacilityRecords
from osprey_facility.validate import run_stages
from osprey_facility_tests._entry_trees import write_files

STEP = FACILITY_ENTRIES / "024-further-address-facts"
GUIDED = FACILITY_ENTRIES / "025-further-address-facts-by-hand"
DEVICES = "records/devices.yaml"
CHANNELS = "records/channels.yaml"
MODELS = "simulation/models.yaml"
BEHAVIOURS = "simulation/behaviours.yaml"
FIXES = "provenance/fixes.yaml"
MML = "imported/mml/channels.yaml"
MML_MODELS = "imported/mml/models.yaml"

plan: Callable[[Path], dict[str, bytes | None]] = load_entry_function(STEP / "step.py", "plan")
remaining: Callable[[Path], list[str]] = load_entry_function(GUIDED / "check.py", "remaining")

ON = "on: {device: SR/Q1}"
SP = f"- {{id: SP, role: setpoint, signal: current_setpoint, unit: A, {ON}}}\n"
RB = f"- {{id: RB, signal: current_readback, unit: A, {ON}}}\n"
RACK = f"- {{id: RACK, {ON}}}\n"
SAME = "role: setpoint, signal: current_setpoint, unit: A"
ID = "SR/SR/Q1/Q1"


def _wiring(sp: str = "", rb: str = "", head: str = "- name: SR\n  engine: pyat\n") -> str:
    """The model of one supply; *sp* and *rb* are the ``also`` of its two channels."""
    return (
        f"{head}  wiring:\n    - inputs: [{{address: SP{sp and f', also: [{sp}]'}}}]\n"
        f"      reads: [{{address: RB{rb and f', also: [{rb}]'}}}]\n"
        "      element: Q1\n"
    )


BASE = {DEVICES: "- {id: SR/Q1, class: Quadrupole}\n", MODELS: _wiring("RACK")}


def _rack(facts: str) -> str:
    return f"- {{id: RACK, {facts}, {ON}}}\n"


def _fix(fields: str, name: str = "RACK", kind: str = "channel") -> str:
    return f"- {{op: set, kind: {kind}, id: '{name}', {fields}, why: Because.}}\n"


def _fixes(*fixes: str) -> str:
    return "fixes:\n" + "".join(fixes)


def _stopped(root: Path) -> list[str]:
    """What the stages of the build refuse."""
    report = run_stages(root, project_name="ring", extra_checks=())
    return [str(error) for error in report.errors]


def _document(root: Path) -> dict[str, Any]:
    report = run_stages(root, project_name="ring", extra_checks=())
    assert report.ok, report.errors
    assert report.validated.document is not None
    return report.validated.document


def _step(root: Path) -> dict[str, bytes | None]:
    """The changes of the step, applied; it then has no more work."""
    changes = plan(root)
    apply_plan(check_plan(changes, root))
    assert plan(root) == {}
    return changes


def _after(root: Path, tree: dict[str, str]) -> dict[str, str]:
    """The files of *tree* once the step ran."""
    write_files(root, {**BASE, **tree})
    _step(root)
    return {rel: (root / rel).read_bytes().decode("utf-8") for rel in tree}


def _listed(root: Path) -> list[tuple[str, int, str, str]]:
    """The file, the line, the channel and the fact of each sentence."""
    found = [
        re.match(
            r"`([^`]+)` line (\d+): `([^`]+)` stands under `also` of `[^`]+` and states "
            r"(?:`(\w+): |a behaviour \(`(simulation)`\))",
            sentence,
        )
        for sentence in remaining(root)
    ]
    assert all(found), remaining(root)
    return [(m[1], int(m[2]), m[3], m[4] or m[5]) for m in found if m]


@pytest.mark.parametrize(("folder", "number"), [(STEP, 24), (GUIDED, 25)])
def test_the_entry_examples_hold(folder: Path, number: int) -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.path == folder]
    assert entry.format == number
    assert verify_examples(entry) == []


def test_the_two_entries_know_every_record_fact() -> None:
    step = plan.__globals__["_FACTS"]
    listed = remaining.__globals__["_FACTS"]
    assert set(listed) == set(RECORD_FACTS)
    assert set(step) == set(RECORD_FACTS) - {"simulation"}


# -- what goes ------------------------------------------------------------------

#: The facts of the main address, and one the further address states alike.
REPEATED = {
    "role": (SAME, "role: setpoint"),
    "unit": (SAME, "unit: A"),
    "signal": (SAME, "signal: current_setpoint"),
    "own-pair": (SAME, "pair: RACK"),
    "own-pair-beside-another": (f"{SAME}, pair: RB", "pair: RACK"),
    "same-pair": (f"{SAME}, pair: RB", "pair: RB"),
    "default-type": (SAME, "value_type: float"),
    "stated-type-is-the-default": (f"{SAME}, value_type: float", "value_type: float"),
    "default-options": ("role: setpoint, value_type: bool", "options: ['FALSE', 'TRUE']"),
    "options": ("role: setpoint, value_type: enum, options: [Off, On]", "options: [Off, On]"),
    "shape": ("role: setpoint, value_type: string, shape: [64]", "shape: [64]"),
    "tolerance": (f"{SAME}, tolerance: {{absolute: 1}}", "tolerance: {absolute: 1.0}"),
    "tags-in-another-order": ("role: setpoint, tags: [a, b]", "tags: [b, a]"),
    "attributes": (
        "role: setpoint, attributes: {rack: {slot: 2}}",
        "attributes: {rack: {slot: 2}}",
    ),
    "null": (SAME, "tags: null"),
}


@pytest.mark.parametrize("case", REPEATED)
def test_a_fact_that_repeats_the_main_address_goes(tmp_path: Path, case: str) -> None:
    main, fact = REPEATED[case]
    own = f"- {{id: SP, {main}, {ON}}}\n{RB}"
    write_files(tmp_path, {**BASE, CHANNELS: own + _rack(fact)})
    assert any("states under `also`" in error for error in _stopped(tmp_path))
    assert list(_step(tmp_path)) == [CHANNELS]
    assert (tmp_path / CHANNELS).read_text() == own + RACK
    assert remaining(tmp_path) == []
    assert _stopped(tmp_path) == []


DIFFERENT = {
    "stated-by-one": (SAME, "precision: 3"),
    "another-value": (f"{SAME}, precision: 2", "precision: 3"),
    "a-number-for-a-boolean": ("attributes: {in_use: true}", "attributes: {in_use: 1}"),
    "options-in-another-order": (
        "value_type: enum, options: [Off, On]",
        "options: [On, Off]",
    ),
    "null-for-a-value": (SAME, "unit: null"),
    "the-derived-pair": (SAME, "pair: RB"),
    "a-behaviour-alike": ("simulation: {drift: {rate: 1}}", "simulation: {drift: {rate: 1}}"),
}


@pytest.mark.parametrize("case", DIFFERENT)
def test_a_fact_that_differs_stays_and_is_listed(tmp_path: Path, case: str) -> None:
    main, fact = DIFFERENT[case]
    write_files(tmp_path, {**BASE, CHANNELS: f"- {{id: SP, {main}, {ON}}}\n{RB}{_rack(fact)}"})
    assert plan(tmp_path) == {}
    assert _listed(tmp_path) == [(CHANNELS, 3, "RACK", fact.partition(":")[0])]


def test_a_behaviour_is_listed(tmp_path: Path) -> None:
    write_files(tmp_path, {**BASE, CHANNELS: SP + RB + RACK, BEHAVIOURS: "# x\nRACK: {}\nY: {}\n"})
    assert plan(tmp_path) == {}
    assert _listed(tmp_path) == [(BEHAVIOURS, 2, "RACK", "simulation")]


@pytest.mark.parametrize(
    "models",
    [
        _wiring(),
        _wiring("RACK").replace("reads: [{", "reads: [{address: RACK}, {"),
        _wiring().replace("address: SP", "address: SP, weight: RACK"),
        "- {name: SR, wiring: }\n",
    ],
)
def test_a_channel_that_is_no_further_address_keeps_its_facts(tmp_path: Path, models: str) -> None:
    write_files(tmp_path, {**BASE, MODELS: models, CHANNELS: SP + RB + _rack(SAME)})
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []


def test_the_default_role_repeats_a_main_address_that_states_none(tmp_path: Path) -> None:
    tree = {MODELS: _wiring(rb="RACK"), CHANNELS: SP + RB + _rack("role: readback")}
    assert _after(tmp_path, tree)[CHANNELS] == SP + RB + RACK
    assert _stopped(tmp_path) == []


# -- layers and fixes -----------------------------------------------------------

IMPORTED = {MODELS: "- {name: SR, engine: pyat}\n", CHANNELS: ""}
MML_HEAD = "- name: SR\n"


def test_a_fact_goes_from_every_layer_and_from_the_fix(tmp_path: Path) -> None:
    set_unit = "fields: {unit: A}, was: {unit: {mml: Amp}}"
    tree = {
        MML_MODELS: _wiring("RACK", head=MML_HEAD),
        MML: SP.replace("unit: A", "unit: Amp") + RB + _rack("role: setpoint, unit: Amp"),
        FIXES: _fixes(
            _fix(set_unit, "SP"),
            _fix(
                "fields: {unit: A, role: setpoint, precision: 3}, "
                "was: {unit: {mml: Amp}, role: {mml: setpoint}}"
            ),
        ),
    }
    after = _after(tmp_path, {**IMPORTED, **tree})
    assert after[MML] == SP.replace("unit: A", "unit: Amp") + RB + RACK
    assert after[FIXES] == _fixes(_fix(set_unit, "SP"), _fix("fields: {precision: 3}"))
    assert _listed(tmp_path) == [(FIXES, 3, "RACK", "precision")]
    write_files(tmp_path, {FIXES: _fixes(_fix(set_unit, "SP"), _fix(set_unit))})
    _step(tmp_path)
    assert (tmp_path / FIXES).read_text() == _fixes(_fix(set_unit, "SP"))
    assert _stopped(tmp_path) == []


def test_the_facts_of_a_channel_a_fix_adds_go(tmp_path: Path) -> None:
    add = "- {op: add, kind: channel, id: RACK, record: {%s}, why: Because.}\n"
    tree = {CHANNELS: SP + RB, FIXES: _fixes(add % f"{SAME}, label: Rack, {ON}")}
    assert _after(tmp_path, tree)[FIXES] == _fixes(add % f"label: Rack, {ON}")
    assert _stopped(tmp_path) == []


@pytest.mark.parametrize("named", [True, False])
def test_a_fix_decides_what_stands_under_also(tmp_path: Path, named: bool) -> None:
    plain, both = "[{address: SP}]", "[{address: SP, also: [RACK]}]"
    was, fields = (plain, both) if named else (both, plain)
    fix = _fix(f"fields: {{inputs: {fields}}}, was: {{inputs: {{mml: {was}}}}}", ID, "wiring")
    models = _wiring("" if named else "RACK", head=MML_HEAD)
    tree = {**IMPORTED, MML_MODELS: models, MML: SP + RB + _rack(SAME), FIXES: _fixes(fix)}
    assert (_after(tmp_path, tree)[MML] == SP + RB + RACK) is named
    assert _stopped(tmp_path) == [] and remaining(tmp_path) == []


def test_layers_that_disagree_leave_the_fact(tmp_path: Path) -> None:
    tree = {CHANNELS: SP + RB + _rack("unit: A"), MML: _rack("unit: mA")}
    assert _after(tmp_path, tree) == tree
    assert [found[0] for found in _listed(tmp_path)] == [CHANNELS, MML]


# -- the text -------------------------------------------------------------------


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_only_the_lines_of_the_facts_go(tmp_path: Path, newline: str) -> None:
    text = f"""\
# The supplies.
{SP}{RB}- id: RACK   # the rack
  value_type: float
  role: setpoint
  label: "Rack 3"   # as printed
  unit: A   # ampere
  {ON}
"""
    kept = f"""\
# The supplies.
{SP}{RB}- id: RACK   # the rack
  label: "Rack 3"   # as printed
  {ON}
"""
    after = _after(tmp_path, {CHANNELS: text.replace("\n", newline)})
    assert after[CHANNELS] == kept.replace("\n", newline)


def test_an_anchor_that_goes_is_written_out_where_it_is_used(tmp_path: Path) -> None:
    own = f"- {{id: SP, {SAME}, tolerance: {{absolute: 0.5}}, {ON}}}\n{RB}"
    other = "- {id: X, role: setpoint, unit: A, tolerance: %s}\n"
    text = own + _rack("tolerance: &t {absolute: 0.5}") + other % "*t"
    after = _after(tmp_path, {CHANNELS: text})[CHANNELS]
    assert after == own + RACK + other % "&t {absolute: 0.5}"


SHARED = {
    "merged-from-the-main-address": SP.replace("- {", "- &m {") + RB + "- {<<: *m, id: RACK}\n",
    "merged-by-another": SP + RB + _rack("role: setpoint").replace("- {", "- &r {")
    + "- {<<: *r, id: X}\n",
    "own-beside-a-merge": SP.replace("- {", "- &m {") + RB
    + "- {<<: *m, id: RACK, role: setpoint}\n",
}  # fmt: skip


@pytest.mark.parametrize("case", SHARED)
def test_a_fact_in_a_shared_block_is_listed(tmp_path: Path, case: str) -> None:
    tree = {CHANNELS: SHARED[case]}
    assert _after(tmp_path, tree) == tree
    listed = [key for _rel, _line, name, key in _listed(tmp_path) if name == "RACK"]
    assert "role" in listed
    assert all("; delete it, or take" in sentence for sentence in remaining(tmp_path))


def test_the_other_facts_go_beside_a_shared_one(tmp_path: Path) -> None:
    text = "- &a {role: setpoint, id: Y}\n" + SP + RB + "- {<<: *a, id: RACK, unit: A}\n"
    after = _after(tmp_path, {CHANNELS: text})[CHANNELS]
    assert after == text.replace("id: RACK, unit: A", "id: RACK")
    assert [key for *_place, key in _listed(tmp_path)] == ["role"]


def test_a_fact_in_a_linked_file_or_another_repository_is_listed(tmp_path: Path) -> None:
    root, elsewhere = tmp_path / "facility", tmp_path / "elsewhere"
    fix = _fixes(_fix("fields: {unit: A}, was: {unit: {mml: Amp}}"))
    write_files(root, {**BASE, CHANNELS: SP + RB, FIXES: fix})
    write_files(elsewhere, {"channels.yaml": _rack("unit: Amp")})
    (root / "imported").mkdir()
    (root / "imported/mml").symlink_to(elsewhere)
    assert plan(root) == {}
    assert _listed(root) == [(MML, 1, "RACK", "unit"), (FIXES, 2, "RACK", "unit")]
    (root / "imported/mml").unlink()
    write_files(root, {MML: _rack("unit: Amp"), "imported/mml/.git": "gitdir: x\n"})
    assert plan(root) == {}
    (root / "imported/mml/.git").unlink()
    assert set(plan(root)) == {MML, FIXES}


# -- files that cannot be read --------------------------------------------------


@pytest.mark.parametrize("fault", ["x: [\n", "x: \udcff\n", "- {id: [A], name: [A]}\n"])
@pytest.mark.parametrize("rel", [CHANNELS, MML, MODELS, MML_MODELS, FIXES])
def test_a_file_the_answer_depends_on_leaves_every_fact(
    tmp_path: Path, rel: str, fault: str
) -> None:
    tree = {**BASE, CHANNELS: SP + RB, MML: _rack(SAME)}
    if rel == MODELS:
        tree = {**tree, MODELS: "", MML_MODELS: _wiring("RACK")}
    write_files(tmp_path, {**tree, MML_MODELS: tree.get(MML_MODELS, "")})
    assert list(plan(tmp_path)) == [MML]
    path = tmp_path / rel
    path.parent.mkdir(exist_ok=True)
    held = tree.get(rel, "") if rel != MODELS else ""
    path.write_bytes((held + fault).encode("utf-8", errors="surrogateescape"))
    assert plan(tmp_path) == {}
    assert any(s.startswith(f"`{rel}` cannot be read") for s in remaining(tmp_path))


@pytest.mark.parametrize(
    ("rel", "text", "named"),
    [
        (CHANNELS, "- {id: X, unit: [A]}\n", False),
        (CHANNELS, "- {id: X, unit: [A]}\n# RACK\n", False),
        (CHANNELS, "- {id: RACK, unit: [A]}\n", True),
        (BEHAVIOURS, "X: [\n", False),
        (BEHAVIOURS, "RACK: {start: 1}\nX: [\n", True),
        (MML_MODELS, "- {wiring: 5}\n", False),
        (MML_MODELS, "- {wiring: {also: [X]}}\n", True),
        (FIXES, "fixes: [{op: [set]}]\n", False),
    ],
)
def test_a_broken_file_is_named_when_it_may_hold_a_fact(
    tmp_path: Path, rel: str, text: str, named: bool
) -> None:
    write_files(tmp_path, {**BASE, rel: text})
    assert [s[: len(rel) + 2] for s in remaining(tmp_path)] == [f"`{rel}`"] * named


@pytest.mark.parametrize("broken", [MML, MML_MODELS])
def test_a_fix_names_a_further_address_beside_a_broken_file(tmp_path: Path, broken: str) -> None:
    both = "fields: {inputs: [{address: SP, also: [RACK]}]}, was: {inputs: {mml: [{address: SP}]}}"
    tree = {MML_MODELS: _wiring(head=MML_HEAD), MML: SP + RB + _rack("precision: 3")}
    write_files(tmp_path, {**BASE, **IMPORTED, **tree, FIXES: _fixes(_fix(both, ID, "wiring"))})
    assert _listed(tmp_path) == [(MML, 3, "RACK", "precision")]
    write_files(tmp_path, {broken: tree[broken] + "x: [\n"})
    assert remaining(tmp_path)[-1].startswith(f"`{broken}` cannot be read")


@pytest.mark.parametrize("at", [CHANNELS, "imported/x", MML_MODELS, FIXES])
def test_a_link_that_leads_nowhere_leaves_every_fact(tmp_path: Path, at: str) -> None:
    layer = "imported/a/channels.yaml"
    write_files(tmp_path, {**BASE, layer: SP + RB + _rack(SAME)})
    assert list(plan(tmp_path)) == [layer]
    (tmp_path / at).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / at).symlink_to(tmp_path / "nowhere")
    assert plan(tmp_path) == {}
    assert any(s.startswith(f"`{at}") and "cannot be read" in s for s in remaining(tmp_path))


def test_a_facility_with_no_models_has_no_work(tmp_path: Path) -> None:
    assert plan(tmp_path) == {} and remaining(tmp_path) == []


# -- the three ways out ---------------------------------------------------------

KIND = ("role", "value_type", "unit", "options", "shape")


def _facts(record: dict[str, Any]) -> dict[str, Any]:
    """The kind and the unit a channel states, with the defaults of a channel that states none."""
    facts = {"role": "readback", "value_type": "float", **record}
    if facts["value_type"] == "bool":
        facts.setdefault("options", ["FALSE", "TRUE"])
    return {key: facts[key] for key in KIND if facts.get(key) is not None}


def _records(text: str) -> dict[str, dict[str, Any]]:
    """The channels of *text* by id."""
    return {record["id"]: record for record in yaml.safe_load(text.replace(" on:", " 'on':"))}


def _channel(document: dict[str, Any], name: str) -> dict[str, Any]:
    channel = FacilityRecords(document).channel(name)
    assert channel is not None
    return dict(channel)


#: The ``also`` of the setpoint and of the readback, the facts of both ends, and what
#: only the further address states. The old build took each as it stands.
TREES = {
    "setpoint": ("RACK", "", "unit: A", "precision: 3"),
    "setpoint-with-tolerance": (
        "RACK", "", "unit: A, tolerance: {absolute: 0.5}", "tolerance: {absolute: 0.1}"
    ),
    "readback": ("", "RACK", "unit: A", "tags: [rack]"),
    "enum-setpoint": ("RACK", "", "value_type: enum, options: ['OFF', 'ON']", "tags: [rack]"),
    "bool-readback": ("", "RACK", "value_type: bool", "attributes: {slot: 2}"),
    "waveform-setpoint": ("RACK", "", "value_type: waveform, shape: [8], unit: A", "tags: [rack]"),
    "waveform-readback": ("", "RACK", "value_type: waveform, shape: [8], unit: A", "tags: [rack]"),
}  # fmt: skip


@pytest.mark.parametrize("way", ["move", "delete", "leave"])
@pytest.mark.parametrize("case", TREES)
def test_each_way_out_keeps_the_kind_of_both_addresses(tmp_path: Path, case: str, way: str) -> None:
    sp, rb, facts, more = TREES[case]
    main = "SP" if sp else "RB"
    words = f"role: setpoint, signal: current_setpoint, {facts}" if sp else facts
    read = re.sub(r", tolerance: \{.*?\}", "", facts)
    old = (
        f"- {{id: SP, role: setpoint, signal: current_setpoint, {facts}, {ON}}}\n"
        f"- {{id: RB, signal: current_readback, {read}, {ON}}}\n"
        f"- {{id: RACK, {re.sub(', tolerance: .*?}', '', words)}, {more}, {ON}}}\n"
    )
    before = _records(old)
    write_files(tmp_path, {**BASE, CHANNELS: old, MODELS: _wiring(sp, rb)})
    _step(tmp_path)
    [sentence] = remaining(tmp_path)
    channels = _records((tmp_path / CHANNELS).read_text())
    [key] = set(channels["RACK"]) - {"id", "on"}
    if way == "leave":
        stated = re.search(r"out of `also` and state `(\{.*\})` on it$", sentence)
        assert stated, sentence
        channels["RACK"].update(yaml.safe_load(stated[1]))
        write_files(tmp_path, {MODELS: _wiring()})
    else:
        value = channels["RACK"].pop(key)
        if way == "move":
            channels[main][key] = value
    write_files(tmp_path, {CHANNELS: yaml.safe_dump(list(channels.values()))})

    assert plan(tmp_path) == {} and remaining(tmp_path) == []
    document = _document(tmp_path)
    for name in (main, "RACK"):
        assert _facts(_channel(document, name)) == _facts(before[name]), name
    if way == "leave":
        by_name = {channel["id"]: channel for channel in document["channels"]}
        assert _channel(document, "SP")["pair"] == "RB"
        assert simulated_pairs(by_name) == {"RB": "SP"}
        if main == "SP":
            assert _channel(document, "RACK")["pair"] == "RACK"
        assert _channel(document, "RACK")[key] == before["RACK"][key]


def test_the_waits_and_commands_of_a_pair_are_not_given_to_a_channel_of_its_own(
    tmp_path: Path,
) -> None:
    main = f"{SAME}, pair: RB, timeout_s: 5, started_by: GO, stopped_by: HALT"
    write_files(
        tmp_path, {**BASE, CHANNELS: f"- {{id: SP, {main}, {ON}}}\n{RB}{_rack('precision: 3')}"}
    )
    [sentence] = remaining(tmp_path)
    assert sentence.endswith(
        "state `{role: setpoint, signal: current_setpoint, unit: A, pair: RACK}` on it"
    )


# -- what the guide says --------------------------------------------------------


def _blocks(section: str) -> list[str]:
    part = (GUIDED / "guide.md").read_text(encoding="utf-8").partition(section)[2]
    found = re.findall(r"^( *)```yaml\n(.*?)^ *```", part.partition("\n## ")[0], re.S | re.M)
    return [re.sub(f"^{indent}", "", block, flags=re.M) for indent, block in found]


def _with_records(root: Path, block: str) -> None:
    """Write the records of *block* over those of the same id."""
    text = (root / CHANNELS).read_text()
    for line in block.splitlines(keepends=True):
        name = line.partition(",")[0]
        text = "".join(
            line if held.startswith(f"{name},") else held for held in text.splitlines(keepends=True)
        )
    write_files(root, {CHANNELS: text})


def _two_files(block: str) -> dict[str, str]:
    models, records = block.split(f"\n# {CHANNELS}\n")
    return {MODELS: models, CHANNELS: records}


def test_each_answer_of_the_guide_finishes_the_list(tmp_path: Path) -> None:
    [example] = _blocks("# Settle")
    move, delete, leave = _blocks("## Is it one channel")
    devices = {DEVICES: "- {id: SR/QD, class: Quadrupole}\n"}
    for answer in (move, delete, leave):
        write_files(tmp_path, {**devices, **_two_files(example)})
        assert _listed(tmp_path) == [(CHANNELS, 3, "RACK3:QD:RB", "precision")]
        if answer is leave:
            assert "state `{unit: A}` on it" in remaining(tmp_path)[0]
            write_files(tmp_path, _two_files(leave))
        else:
            _with_records(tmp_path, answer)
        assert remaining(tmp_path) == []
        assert _channel(_document(tmp_path), "QD:SP")["pair"] == "QD:RB"


def test_the_fix_of_the_guide_takes_a_name_out_of_an_imported_wiring(tmp_path: Path) -> None:
    [example] = _blocks("# Settle")
    [fix] = _blocks("## Where the fact stands")
    tree = _two_files(example)
    layer = tree[MODELS].partition("models.yaml\n")[2].replace("  engine: pyat\n", "")
    write_files(
        tmp_path,
        {
            DEVICES: "- {id: SR/QD, class: Quadrupole}\n",
            CHANNELS: tree[CHANNELS],
            MODELS: "- {name: SR, engine: pyat}\n",
            MML_MODELS: layer,
        },
    )
    assert len(_listed(tmp_path)) == 1
    write_files(tmp_path, {FIXES: _fixes(fix)})
    assert remaining(tmp_path) == []
    _document(tmp_path)


def test_a_second_readback_needs_the_pair_stated(tmp_path: Path) -> None:
    second = _rack("signal: current_readback, unit: A")
    for pair, found in (("", "SP"), (", pair: RB", "RB")):
        write_files(
            tmp_path,
            {
                **BASE,
                MODELS: _wiring(),
                CHANNELS: SP.replace("unit: A", f"unit: A{pair}") + RB + second,
            },
        )
        assert _channel(_document(tmp_path), "SP")["pair"] == found
