"""The guided entry over texts that do not fit their channel.

The build is the judge: the entry names each text the build refuses, with the size
the build gives, and nothing on a tree the build accepts. Each answer of the guide
finishes the list and builds.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from osprey_facility.errors import FacilityBuildError
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from osprey_facility_tests._entry_trees import write_files
from osprey_facility_tests._harness import build

ENTRY = FACILITY_ENTRIES / "023-long-text-channels"
BEHAVIOURS = "simulation/behaviours.yaml"
CHANNELS = "records/channels.yaml"
IMPORTED = "imported/epics/channels.yaml"
FIXES = "provenance/fixes.yaml"
SCENARIO = "simulation/scenarios/dump.yaml"

remaining: Callable[[Path], list[str]] = load_entry_function(ENTRY / "check.py", "remaining")

FITS = "x" * 39
LONG = "x" * 40
TYPED = "- {id: T, value_type: string}\n"
UNTYPED = "- {id: T}\n"
SHAPED = "- {id: T, value_type: string, shape: [%d]}\n"


def _start(text: str) -> str:
    return f"T: {{start: '{text}'}}\n"


def _record(text: str) -> str:
    return f"- {{id: T, value_type: string, simulation: {{start: '{text}'}}}}\n"


def _override(text: str) -> str:
    return f"overrides:\n  T: '{text}'\n"


def _step(text: str) -> str:
    return (
        f"archiver:\n  - channel: T\n    events:\n      - {{shape: step, at: 0.5, to: '{text}'}}\n"
    )


def _set(fields: str, was: str = "") -> str:
    stated = f", was: {{{was}}}" if was else ""
    return f"- {{op: set, kind: channel, id: T, fields: {{{fields}}}{stated}, why: Because.}}\n"


def _fixes(*fixes: str) -> str:
    return "fixes:\n" + "".join(fixes)


ADD = "- {op: add, kind: channel, id: T, record: {value_type: string%s}, why: Because.}\n"
DROP = "- {op: drop, kind: channel, id: T, why: Because.}\n"


def _refused(root: Path) -> list[int]:
    """The size of the text the build refuses, none when it accepts the tree."""
    try:
        build(root, project_name="line")
    except FacilityBuildError as stop:
        found = re.search(r"expected at most \d+ bytes for .*, got (\d+)", str(stop))
        assert found, stop
        return [int(found[1])]
    return []


def _named(root: Path) -> list[tuple[str, int]]:
    """The file and the size each sentence gives."""
    found = [
        re.match(r"`([^`]+)` line \d+: the .* of `[^`]+` is (\d+) bytes long", sentence)
        for sentence in remaining(root)
    ]
    assert all(found), remaining(root)
    return [(match[1], int(match[2])) for match in found if match]


def test_the_entry_examples_hold() -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.slug == "long-text-channels"]
    assert (entry.format, entry.kind) == (23, "guided")
    assert verify_examples(entry) == []


# -- which texts, by the build --------------------------------------------------

NAMED = {
    "a-behaviour": ({CHANNELS: TYPED, BEHAVIOURS: _start(LONG)}, [BEHAVIOURS]),
    "a-record": ({CHANNELS: _record(LONG)}, [CHANNELS]),
    "an-imported-record": ({IMPORTED: _record(LONG)}, [IMPORTED]),
    "two-layers": ({CHANNELS: _record(LONG), IMPORTED: _record(LONG)}, [CHANNELS, IMPORTED]),
    "set-by-a-fix": (
        {
            IMPORTED: _record(FITS),
            FIXES: _fixes(
                _set(
                    f"simulation: {{start: '{LONG}'}}",
                    f"simulation: {{epics: {{start: '{FITS}'}}}}",
                )
            ),
        },
        [FIXES],
    ),
    "added-by-a-fix": ({FIXES: _fixes(ADD % f", simulation: {{start: '{LONG}'}}")}, [FIXES]),
    "an-override": ({CHANNELS: TYPED, SCENARIO: _override(LONG)}, [SCENARIO]),
    "a-step": ({CHANNELS: TYPED, SCENARIO: _step(LONG)}, [SCENARIO]),
    "typed-by-another-layer": (
        {CHANNELS: UNTYPED, IMPORTED: TYPED, BEHAVIOURS: _start(LONG)},
        [BEHAVIOURS],
    ),
    "typed-by-a-fix": (
        {IMPORTED: UNTYPED, FIXES: _fixes(_set("value_type: string")), BEHAVIOURS: _start(LONG)},
        [BEHAVIOURS],
    ),
    "a-shape-too-short": ({CHANNELS: SHAPED % 40, BEHAVIOURS: _start(LONG)}, [BEHAVIOURS]),
    "a-shape-of-null": (
        {CHANNELS: "- {id: T, value_type: string, shape: null}\n", BEHAVIOURS: _start(LONG)},
        [BEHAVIOURS],
    ),
    "bytes-not-characters": ({CHANNELS: TYPED, BEHAVIOURS: _start("\u00fc" * 20)}, [BEHAVIOURS]),
    "a-block-text": (
        {CHANNELS: TYPED, BEHAVIOURS: f"T:\n  start: |\n    {FITS}\n"},
        [BEHAVIOURS],
    ),
}


@pytest.mark.parametrize("case", NAMED)
def test_a_text_the_build_refuses_is_named(tmp_path: Path, case: str) -> None:
    tree, files = NAMED[case]
    root = write_files(tmp_path, tree)
    assert _refused(root) == [40]
    assert _named(root) == [(rel, 40) for rel in files]


PASSED = {
    "39-bytes": {CHANNELS: TYPED, BEHAVIOURS: _start(FITS), SCENARIO: _override(FITS)},
    "a-step-of-39-bytes": {CHANNELS: TYPED, SCENARIO: _step(FITS)},
    "one-less-than-the-shape": {
        CHANNELS: SHAPED % 41,
        BEHAVIOURS: _start(LONG),
        SCENARIO: _override(LONG) + _step(LONG),
    },
    "a-shape-from-another-layer": {
        IMPORTED: _record(LONG),
        CHANNELS: "- {id: T, shape: [1024]}\n",
    },
    "a-shape-from-a-fix": {IMPORTED: _record(LONG), FIXES: _fixes(_set("shape: [1024]"))},
    "replaced-by-a-fix": {
        IMPORTED: _record(LONG),
        BEHAVIOURS: _start(LONG),
        FIXES: _fixes(
            _set(
                "simulation: {start: short}",
                f"simulation: {{epics: {{start: '{LONG}'}}, authored: {{start: '{LONG}'}}}}",
            )
        ),
    },
    "a-description": {CHANNELS: f"- {{id: T, value_type: string, description: '{LONG}'}}\n"},
    "a-number": {CHANNELS: UNTYPED, BEHAVIOURS: "T: {start: 1.5}\n"},
}


@pytest.mark.parametrize("case", PASSED)
def test_a_tree_the_build_accepts_names_nothing(tmp_path: Path, case: str) -> None:
    root = write_files(tmp_path, PASSED[case])
    assert _refused(root) == []
    assert remaining(root) == []


# -- which texts, without the build ---------------------------------------------


def test_the_sentence_names_the_line_the_channel_and_both_sizes(tmp_path: Path) -> None:
    root = write_files(
        tmp_path,
        {
            CHANNELS: SHAPED % 11,
            BEHAVIOURS: _start(LONG),
            SCENARIO: _override(LONG) + _step(LONG),
        },
    )
    end = (
        "of `T` is 40 bytes long, and the channel holds 10; give the channel a `shape` that "
        "holds it, or shorten the text"
    )
    assert remaining(root) == [
        f"`{BEHAVIOURS}` line 1: the `start` {end}",
        f"`{SCENARIO}` line 2: the override {end}",
        f"`{SCENARIO}` line 6: the event's `to` {end}",
    ]


def test_a_dropped_channel_has_no_text(tmp_path: Path) -> None:
    root = write_files(tmp_path, {IMPORTED: _record(LONG)})
    assert _named(root) == [(IMPORTED, 40)]
    assert remaining(write_files(root, {FIXES: _fixes(DROP)})) == []


@pytest.mark.parametrize("value_type", ["enum", "float"])
def test_a_text_on_a_channel_of_another_type_is_not_named(tmp_path: Path, value_type: str) -> None:
    typed = TYPED.replace("string", value_type)
    root = write_files(tmp_path, {CHANNELS: typed, BEHAVIOURS: _start(LONG), FIXES: "x: [\n"})
    assert remaining(root) == []


def test_an_aliased_behaviour_is_named_once_for_each_channel(tmp_path: Path) -> None:
    behaviours = f"T: &text {{start: '{LONG}'}}\nU: *text\n"
    root = write_files(
        tmp_path, {CHANNELS: TYPED + TYPED.replace("T", "U"), BEHAVIOURS: behaviours}
    )
    assert _named(root) == [(BEHAVIOURS, 40)] * 2


# -- files that cannot be read --------------------------------------------------

FAULTS = ["x: [\n", "x: \udcff\n", "- {id: [x]}\n", "- {shape: [[8]]}\n"]


def _lay(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8", errors="surrogateescape"))


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("rel", [CHANNELS, IMPORTED, FIXES])
def test_a_file_a_long_text_waits_on_is_named(tmp_path: Path, rel: str, fault: str) -> None:
    root = write_files(tmp_path, {SCENARIO: _override(LONG)})
    assert remaining(root) == []
    _lay(root, rel, fault)
    [left] = remaining(root)
    assert left.startswith(f"`{rel}` cannot be read")
    write_files(root, {SCENARIO: _override(FITS)})
    assert remaining(root) == []


@pytest.mark.parametrize("fault", ["x: [\n", "x: \udcff\n"])
@pytest.mark.parametrize(
    ("rel", "stating"),
    [
        (BEHAVIOURS, _start),
        (CHANNELS, _record),
        (IMPORTED, _record),
        (FIXES, lambda text: _fixes(ADD % f", simulation: {{start: '{text}'}}")),
        (SCENARIO, _override),
        (SCENARIO, _step),
    ],
)
def test_a_broken_file_that_seems_to_state_a_long_text_is_named(
    tmp_path: Path, rel: str, stating: Callable[[str], str], fault: str
) -> None:
    for text in (stating(LONG) + fault, fault + stating(LONG)):
        _lay(tmp_path, rel, text)
        [left] = remaining(tmp_path)
        assert left.startswith(f"`{rel}` cannot be read")
    _lay(tmp_path, rel, f"{stating(FITS)}# start: {LONG}\nlogbook: {LONG}\n{fault}")
    assert remaining(tmp_path) == []


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        (BEHAVIOURS, f"T: {{start: ['{LONG}']}}\n"),
        (BEHAVIOURS, f"- {_start(LONG)}"),
        (SCENARIO, f"overrides: [{{T: '{LONG}'}}]\n"),
        (SCENARIO, f"overrides: {{T: {{value: '{LONG}'}}}}\n"),
        (SCENARIO, _step(LONG).replace("step", "[step]")),
        (SCENARIO, _step(LONG).replace("channel: T", "channel: [T]")),
    ],
)
def test_a_value_of_the_wrong_shape_leaves_the_file_to_repair(
    tmp_path: Path, rel: str, text: str
) -> None:
    [left] = remaining(write_files(tmp_path, {CHANNELS: TYPED, rel: text}))
    assert left.startswith(f"`{rel}` cannot be read")


@pytest.mark.parametrize("at", [CHANNELS, "imported/x", "imported/x/channels.yaml", FIXES])
def test_a_link_that_leads_nowhere_is_named_while_a_text_waits_on_it(
    tmp_path: Path, at: str
) -> None:
    root = write_files(tmp_path, {BEHAVIOURS: _start(LONG)})
    (root / at).parent.mkdir(parents=True, exist_ok=True)
    (root / at).symlink_to(root / "nowhere")
    [left] = remaining(root)
    assert left.startswith(f"`{at}") and "cannot be read" in left


# -- what the guide says --------------------------------------------------------


def _blocks(section: str) -> list[str]:
    part = (ENTRY / "guide.md").read_text(encoding="utf-8").partition(section)[2]
    found = re.findall(r"^( *)```yaml\n(.*?)^ *```", part.partition("\n## ")[0], re.S | re.M)
    return [re.sub(f"^{indent}", "", block, flags=re.M) for indent, block in found]


def _channel(root: Path) -> dict[str, Any]:
    [channel] = build(root, project_name="line")["channels"]
    return channel


def test_each_answer_of_the_guide_builds(tmp_path: Path) -> None:
    [example] = _blocks("# Settle")
    record, behaviour = example.split(f"# {BEHAVIOURS}\n")
    root = write_files(tmp_path, {CHANNELS: record, BEHAVIOURS: behaviour})
    assert _refused(root) == [44]
    assert _named(root) == [(BEHAVIOURS, 44)]
    shaped, short = _blocks("## What is the channel")

    write_files(root, {CHANNELS: shaped})
    assert remaining(root) == []
    assert _channel(root)["simulation"]["start"].endswith("every 30 seconds")

    write_files(root, {CHANNELS: record, BEHAVIOURS: short})
    assert remaining(root) == []
    assert _channel(root)["simulation"]["start"] == "User beam at 500 mA"


def test_the_fixes_of_the_guide_finish_an_imported_channel(tmp_path: Path) -> None:
    text = "User beam at 500 mA, top-up every 30 seconds"
    record = f"- {{id: OPS:MESSAGE, value_type: string, simulation: {{start: '{text}'}}}}\n"
    root = write_files(tmp_path, {IMPORTED: record})
    assert _named(root) == [(IMPORTED, 44)]
    fixes = _blocks("## The file of an imported layer")
    assert len(fixes) == 2
    for fix in fixes:
        write_files(root, {FIXES: _fixes(fix)})
        assert remaining(root) == []
        assert _refused(root) == []


@pytest.mark.parametrize(
    ("setpoint", "readback", "paired"),
    [("", "", True), (", shape: [64]", "", False), (", shape: [64]", ", shape: [64]", True)],
)
def test_a_pair_needs_the_same_shape_on_both_ends(
    tmp_path: Path, setpoint: str, readback: str, paired: bool
) -> None:
    ends = "".join(
        f"- {{id: '{end}', role: {role}, signal: current_{role}, value_type: string,"
        f" on: {{device: OPS}}{shape}}}\n"
        for end, role, shape in (("M:SP", "setpoint", setpoint), ("M:RB", "readback", readback))
    )
    root = write_files(
        tmp_path, {"records/devices.yaml": "- {id: OPS, class: Quadrupole}\n", CHANNELS: ends}
    )
    [channel] = [c for c in build(root, project_name="line")["channels"] if c["id"] == "M:SP"]
    assert (channel["pair"] == "M:RB") is paired
