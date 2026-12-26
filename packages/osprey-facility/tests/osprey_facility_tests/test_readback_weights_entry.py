"""The guided entry over readbacks that state other weights than their setpoint.

The pyAT engine is the measure where it is at hand: on every tree the entry names
the readback the build refuses, and nothing on a tree the build accepts. Each
answer of the guide finishes the list and builds.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from pathlib import Path
from textwrap import dedent, indent
from typing import Any

import pytest

from osprey_connectors.simulation.engine_runtime import lookup_engine
from osprey_facility.errors import FacilityBuildError
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from osprey_facility_tests._entry_trees import write_files
from osprey_facility_tests._harness import REPO_ROOT, build

ENTRY = FACILITY_ENTRIES / "022-readback-weights"
MODELS = "simulation/models.yaml"
BEHAVIOURS = "simulation/behaviours.yaml"
CHANNELS = "records/channels.yaml"
MML = "imported/mml/models.yaml"
MML_CHANNELS = "imported/mml/channels.yaml"
FIXES = "provenance/fixes.yaml"
DECK = "simulation/decks/LTB.json"

remaining: Callable[[Path], list[str]] = load_entry_function(ENTRY / "check.py", "remaining")

needs_pyat = pytest.mark.skipif(
    lookup_engine("pyat") is None, reason="needs the framework's pyAT engine"
)

DEVICES = "".join(f"- {{id: LTB/PS{n}, class: Quadrupole}}\n" for n in (1, 2, 3))
RECORDS = """\
- {id: 'PS1:SP', role: setpoint, unit: A, pair: 'PS2:RB', on: {device: LTB/PS1}}
- {id: 'PS1:RB', unit: A, on: {device: LTB/PS1}}
- {id: 'PS2:RB', unit: A, on: {device: LTB/PS2}}
"""
SETTINGS = (
    "  settings: {pyat: {solve: single_pass, twiss_in: "
    "{beta: [12.0, 12.0], alpha: [0.0, 0.0], dispersion: [0.0, 0.0, 0.0, 0.0]}}}\n"
)
HEAD = f"- name: LTB\n  engine: pyat\n  deck: {DECK}\n{SETTINGS}  wiring:\n"
STRENGTH = "engine: {attribute: PolynomB, index: 1}"
CAL = "calibration: {curve: {linear: {gain: 0.1, offset: 0.0}}}"
EQUAL = "slices: [{element: Q11, weight: 0.5}, {element: Q12, weight: 0.5}]"
SPLIT = "slices: [{element: Q11, weight: 0.5}, {element: Q12, weight: 0.25}]"
BARE = "slices: [{element: Q11}, {element: Q12}]"
SETPOINT = f"{{inputs: [{{address: 'PS1:SP'}}], {SPLIT}, {STRENGTH}, {CAL}}}"
ID = "LTB/LTB/PS2/Q11+1.PolynomB[1]"


def _reading(slices: str = EQUAL, engine: str = STRENGTH, address: str = "PS2:RB") -> str:
    return f"{{reads: [{{address: '{address}'}}], {slices}, {engine}, {CAL}}}"


def _wiring(*records: str) -> str:
    return HEAD + "".join(f"  - {record}\n" for record in records)


def _layer(*records: str) -> str:
    return "- name: LTB\n  wiring:\n" + "".join(f"  - {record}\n" for record in records)


def _fix(op: str, kind: str, name: str, more: str = "") -> str:
    return f"- {{op: {op}, kind: {kind}, id: '{name}', {more}why: Because.}}\n"


def _facility(root: Path, tree: dict[str, str]) -> Path:
    """A transport line with a supply and two readbacks, with the files of *tree* on top."""
    deck = root / DECK
    deck.parent.mkdir(parents=True)
    shutil.copy(REPO_ROOT / "src/osprey/templates/facilities/example" / DECK, deck)
    return write_files(root, {"records/devices.yaml": DEVICES, CHANNELS: RECORDS, **tree})


def _named(root: Path) -> list[tuple[str, str]]:
    """The file and the readback of each sentence."""
    found = [re.match(r"`([^`]+)` line \d+: .* reads `([^`]+)` back", s) for s in remaining(root)]
    assert all(found), remaining(root)
    return [(match[1], match[2]) for match in found if match]


def _starts(root: Path) -> dict[str, Any]:
    """The value each wired channel of the built description starts at."""
    return {
        entry["address"]: entry["default"]
        for model in build(root, project_name="line")["models"]
        for record in model.get("wiring", [])
        for entry in [*record.get("inputs", []), *record.get("reads", [])]
    }


def _refused(root: Path) -> list[str]:
    """The readback whose weights the build refuses, none when it accepts the tree."""
    try:
        build(root, project_name="line")
    except FacilityBuildError as stop:
        found = re.search(r"— (\S+) names the elements of setpoint .* with weights", str(stop))
        assert found, stop
        return [found[1]]
    return []


def test_the_entry_examples_hold() -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.slug == "readback-weights"]
    assert (entry.format, entry.kind) == (22, "guided")
    assert verify_examples(entry) == []


# -- which readbacks, by the build ----------------------------------------------

SHORT = "slices: [{element: Q11, weight: 0.5}]"
LAYERS = {MODELS: _wiring(SETPOINT), MML: _layer(_reading())}
SET_BARE = f"fields: {{{BARE}}}, was: {{slices: {{mml: {EQUAL.partition(' ')[2]}}}}}, "
SET_SPLIT = SET_BARE.replace(BARE, SPLIT)
SET_ODD = SET_BARE.replace(BARE, "slices: [{element: Q11, weight: 3}, {element: Q12, weight: 1}]")

NAMED = {
    "one-file": ({MODELS: _wiring(SETPOINT, _reading())}, [MODELS]),
    "before-its-setpoint": ({MODELS: _wiring(_reading(), SETPOINT)}, [MODELS]),
    "one-element": (
        {
            MODELS: _wiring(
                f"{{inputs: [{{address: 'PS1:SP'}}], element: Q11, {STRENGTH}, {CAL}}}",
                _reading(SHORT),
            )
        },
        [MODELS],
    ),
    "a-weight-left-out": (
        {MODELS: _wiring(SETPOINT, _reading(EQUAL.replace("Q12, weight: 0.5", "Q12")))},
        [MODELS],
    ),
    "imported": (LAYERS, [MML]),
    "stated-by-two-layers": ({**LAYERS, MODELS: _wiring(SETPOINT, _reading())}, [MODELS, MML]),
    "set-by-a-fix": (
        {**LAYERS, FIXES: f"fixes:\n{_fix('set', 'wiring', ID, SET_ODD)}"},
        [FIXES],
    ),
    "added-by-a-fix": (
        {
            MODELS: _wiring(SETPOINT),
            FIXES: f"fixes:\n{_fix('add', 'wiring', ID, f'record: {_reading()}, ')}",
        },
        [FIXES],
    ),
}


@needs_pyat
@pytest.mark.parametrize("case", NAMED)
def test_a_readback_the_build_refuses_is_named(tmp_path: Path, case: str) -> None:
    tree, files = NAMED[case]
    root = _facility(tmp_path, tree)
    assert _refused(root) == ["PS2:RB"]
    assert _named(root) == [(rel, "PS2:RB") for rel in files]


PASSED = {
    "no-weights": {MODELS: _wiring(SETPOINT, _reading(BARE))},
    "weights-of-1": {
        MODELS: _wiring(SETPOINT, _reading(re.sub(r"weight: [\d.]+", "weight: 1", EQUAL)))
    },
    "the-setpoints-own": {MODELS: _wiring(SETPOINT, _reading(SPLIT))},
    "no-setpoint": {MODELS: _wiring(_reading())},
    "other-order": {
        MODELS: _wiring(
            SETPOINT,
            _reading(EQUAL.replace("Q11", "Q").replace("Q12", "Q11").replace("Q,", "Q12,")),
        )
    },
    "other-index": {
        MODELS: _wiring(SETPOINT, _reading(engine="engine: {attribute: PolynomA, index: 1}"))
    },
    "bare-by-a-fix": {**LAYERS, FIXES: f"fixes:\n{_fix('set', 'wiring', ID, SET_BARE)}"},
    "split-by-a-fix": {**LAYERS, FIXES: f"fixes:\n{_fix('set', 'wiring', ID, SET_SPLIT)}"},
    "dropped": {**LAYERS, FIXES: f"fixes:\n{_fix('drop', 'wiring', ID)}"},
}


@needs_pyat
@pytest.mark.parametrize("case", PASSED)
def test_a_tree_the_build_accepts_names_nothing(tmp_path: Path, case: str) -> None:
    root = _facility(tmp_path, PASSED[case])
    assert _refused(root) == []
    assert remaining(root) == []


# -- which readbacks, without the build -----------------------------------------


def test_the_sentence_names_the_line_the_readback_and_its_setpoint(tmp_path: Path) -> None:
    write_files(tmp_path, {MODELS: _wiring(SETPOINT, _reading())})
    assert remaining(tmp_path) == [
        f"`{MODELS}` line 7: the model `LTB` reads `PS2:RB` back from the elements of the "
        "setpoint `PS1:SP` with other weights than the setpoint states; delete the weights, "
        "or delete the record"
    ]


@pytest.mark.parametrize("engine", ["ladder", "injection"])
def test_a_model_of_another_engine_is_passed_over(tmp_path: Path, engine: str) -> None:
    text = _wiring(SETPOINT, _reading()).replace("engine: pyat", f"engine: {engine}")
    write_files(tmp_path, {MODELS: text})
    assert remaining(tmp_path) == []


def test_a_fix_may_set_the_engine_of_the_model(tmp_path: Path) -> None:
    tree = {MODELS: _wiring(SETPOINT, _reading())}
    fix = _fix("set", "model", "LTB", "fields: {engine: ladder}, ")
    assert remaining(write_files(tmp_path, {**tree, FIXES: f"fixes:\n{fix}"})) == []


def test_a_turn_by_turn_record_is_passed_over(tmp_path: Path) -> None:
    signal = "engine: {attribute: PolynomB, index: 1, signal: s}"
    write_files(tmp_path, {MODELS: _wiring(SETPOINT, _reading(engine=signal))})
    assert remaining(tmp_path) == []


def test_the_setpoint_of_another_model_is_no_setpoint(tmp_path: Path) -> None:
    other = "- name: SR\n  engine: pyat\n  wiring:\n" + f"  - {_reading()}\n"
    write_files(tmp_path, {MODELS: _wiring(SETPOINT) + other})
    assert remaining(tmp_path) == []


def test_records_the_entry_before_names_are_not_named_again(tmp_path: Path) -> None:
    """Two channels of one node: named by address as long as they are in the old form."""
    old = [
        f"{{address: 'PS1:{end}', {slices}, {STRENGTH}}}"
        for end, slices in (("SP", SPLIT), ("RB", EQUAL))
    ]
    root = write_files(tmp_path, {CHANNELS: RECORDS, MODELS: _wiring(*old)})
    by_hand = FACILITY_ENTRIES / "018-wiring-per-quantity-by-hand/check.py"
    assert len(load_entry_function(by_hand, "remaining")(root)) == 2
    assert remaining(root) == []


def test_layers_that_state_one_record_are_one_record(tmp_path: Path) -> None:
    """A setpoint and a readback on one node are one record, whose weights the build compares."""
    tree = {MODELS: _wiring(SETPOINT), MML: _layer(_reading(address="PS1:RB"))}
    root = write_files(tmp_path, {**tree, CHANNELS: "", MML_CHANNELS: RECORDS})
    assert remaining(root) == []


@pytest.mark.parametrize(
    "fix",
    [
        _fix("drop", "model", "LTB"),
        _fix("drop", "channel", "PS2:RB"),
        _fix("drop", "channel", "PS1:SP"),
        _fix("drop", "wiring", "LTB/LTB/PS1/Q11+1.PolynomB[1]"),
    ],
)
def test_what_a_fix_drops_is_gone(tmp_path: Path, fix: str) -> None:
    tree = {CHANNELS: RECORDS, **LAYERS}
    assert _named(write_files(tmp_path, tree)) == [(MML, "PS2:RB")]
    assert remaining(write_files(tmp_path, {FIXES: f"fixes:\n{fix}"})) == []


def test_a_model_a_fix_adds_counts(tmp_path: Path) -> None:
    record = f"record: {{engine: pyat, wiring: [{SETPOINT}, {_reading()}]}}, "
    root = write_files(tmp_path, {FIXES: f"fixes:\n{_fix('add', 'model', 'LTB', record)}"})
    assert _named(root) == [(FIXES, "PS2:RB")]


def test_an_aliased_record_is_named_once(tmp_path: Path) -> None:
    text = _wiring(SETPOINT, f"&rb {_reading()}", "*rb")
    assert len(remaining(write_files(tmp_path, {MODELS: text}))) == 1


# -- files that cannot be read --------------------------------------------------


@pytest.mark.parametrize(
    "fault", ["x: [\n", "x: \udcff\n", "- {name: SR, wiring: x}\n", "- {on: [x]}\n"]
)
@pytest.mark.parametrize("rel", [MODELS, FIXES, CHANNELS, MML_CHANNELS])
def test_a_file_a_listed_readback_waits_on_is_named(tmp_path: Path, rel: str, fault: str) -> None:
    root = write_files(tmp_path, {MML: _layer(_reading())})
    assert remaining(root) == []
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(fault.encode("utf-8", errors="surrogateescape"))
    [left] = remaining(root)
    assert left.startswith(f"`{rel}` cannot be read")


@pytest.mark.parametrize("rel", [MODELS, MML, FIXES])
def test_a_broken_file_that_seems_to_state_a_weight_is_named(tmp_path: Path, rel: str) -> None:
    [left] = remaining(write_files(tmp_path, {rel: "- {weight: 0.5}\nx: [\n"}))
    assert left.startswith(f"`{rel}` cannot be read")
    write_files(tmp_path, {rel: "# weight: 0.5\nweighted: 1\nx: [\n"})
    assert remaining(tmp_path) == []


def test_a_weight_that_is_no_number_leaves_the_file_to_repair(tmp_path: Path) -> None:
    text = _wiring(SETPOINT, _reading(EQUAL.replace("0.5", "half")))
    [left] = remaining(write_files(tmp_path, {MODELS: text}))
    assert left.startswith(f"`{MODELS}` cannot be read")


@pytest.mark.parametrize(
    ("right", "wrong"),
    [
        ("engine: pyat", "engine: {name: pyat}"),
        (STRENGTH, "engine: PolynomB"),
        (EQUAL, "slices: 1"),
    ],
)
def test_a_value_of_the_wrong_shape_leaves_the_file_to_repair(
    tmp_path: Path, right: str, wrong: str
) -> None:
    text = _wiring(SETPOINT, _reading()).replace(right, wrong)
    [left] = remaining(write_files(tmp_path, {MODELS: text}))
    assert left.startswith(f"`{MODELS}` cannot be read")


@pytest.mark.parametrize("at", [MODELS, "imported/x", "imported/x/models.yaml"])
def test_a_link_that_leads_nowhere_is_named_while_a_readback_waits_on_it(
    tmp_path: Path, at: str
) -> None:
    root = write_files(tmp_path, {MML: _layer(_reading())})
    (root / at).parent.mkdir(parents=True, exist_ok=True)
    (root / at).symlink_to(root / "nowhere")
    left = remaining(root)
    assert left and all(line.startswith(f"`{at}") and "cannot be read" in line for line in left)


# -- what the guide says --------------------------------------------------------


def _blocks(section: str) -> list[str]:
    part = (ENTRY / "guide.md").read_text(encoding="utf-8").partition(section)[2]
    found = re.findall(r"^( *)```yaml\n(.*?)^ *```", part.partition("\n## ")[0], re.S | re.M)
    return [dedent(block) for _indent, block in found]


def _guides_records() -> tuple[str, str]:
    """The setpoint and the readback of the guide's example, each as an item of a list."""
    [text] = _blocks("# Settle")
    wiring = dedent(text.partition("  wiring:\n")[2])
    setpoint, _dash, reading = wiring.partition("- reads")
    return setpoint, f"- reads{reading}"


def _with(*records: str) -> str:
    return HEAD + indent("".join(records), "  ")


@needs_pyat
def test_each_answer_of_the_guide_builds_and_gives_the_value_it_says(tmp_path: Path) -> None:
    setpoint, reading = _guides_records()
    root = _facility(tmp_path, {MODELS: _with(setpoint, reading)})
    assert _refused(root) == ["PS2:RB"]
    assert _named(root) == [(MODELS, "PS2:RB")]
    follows, scaled, still = _blocks("## What should")

    write_files(root, {MODELS: _with(setpoint, follows)})
    assert remaining(root) == []
    starts = _starts(root)
    assert starts["PS2:RB"] == pytest.approx(starts["PS1:SP"])

    write_files(root, {MODELS: _with(setpoint, scaled)})
    assert remaining(root) == []
    starts = _starts(root)
    assert starts["PS2:RB"] == pytest.approx(starts["PS1:SP"] / 2)

    write_files(root, {MODELS: _with(setpoint), BEHAVIOURS: still})
    assert remaining(root) == []
    assert "PS2:RB" not in _starts(root)


@needs_pyat
def test_the_fixes_of_the_guide_finish_an_imported_readback(tmp_path: Path) -> None:
    setpoint, reading = _guides_records()
    layer = "- name: LTB\n  wiring:\n" + indent(reading, "  ")
    root = _facility(tmp_path, {MODELS: _with(setpoint), MML: layer})
    assert _named(root) == [(MML, "PS2:RB")]
    for fix in _blocks("## The file of an imported layer"):
        write_files(root, {FIXES: f"fixes:\n{fix}"})
        assert remaining(root) == []
        assert _refused(root) == []
