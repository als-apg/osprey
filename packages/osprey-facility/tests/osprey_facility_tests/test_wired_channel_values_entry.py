"""The guided entry over keys that give a wired channel a value of its own.

It names each such key with file and line. The build is the measure: on every
tree the entry names the keys the build refuses, no more and no fewer, with the
fixes applied, and each remedy of the guide leaves nothing for either.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from textwrap import dedent

import pytest

from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from osprey_facility.sources import load_sources
from osprey_facility.validate import run_stages
from osprey_facility_tests._entry_trees import write_files

ENTRY = FACILITY_ENTRIES / "019-wired-channel-values"
MODELS = "simulation/models.yaml"
BEHAVIOURS = "simulation/behaviours.yaml"
CHANNELS = "records/channels.yaml"
MML_MODELS = "imported/mml/models.yaml"
MML_CHANNELS = "imported/mml/channels.yaml"
FIXES = "provenance/fixes.yaml"

remaining: Callable[[Path], list[str]] = load_entry_function(ENTRY / "check.py", "remaining")

DEVICES = """\
- {id: SR/QD, class: Quadrupole}
- {id: SR/BPM1, class: BeamPositionMonitor}
- {id: SR/HCM1, class: Corrector}
"""
#: A quantity of two channels and one more, and one with a single channel.
WIRING = """\
- name: SR
  engine: pyat
  wiring:
  - inputs: [{address: 'QD:SP'}]
    reads: [{address: 'QD:RB', also: ['QD:RACK']}, {address: 'QD:MEAN'}]
    element: QD
    engine: {attribute: PolynomB, index: 1}
  - {reads: [{address: 'BPM1:X'}], element: BPM1, engine: {axis: x}}
"""
QD = "SR/SR/QD/QD.PolynomB[1]"
RECORDS = """\
- {id: 'QD:SP', role: setpoint, on: {device: SR/QD}}
- {id: 'QD:RB', on: {device: SR/QD}}
- {id: 'QD:RACK', on: {device: SR/QD}}
- {id: 'QD:MEAN', on: {device: SR/QD}}
- {id: 'BPM1:X', on: {device: SR/BPM1}}
- {id: 'HCM1:RB', on: {device: SR/HCM1}}
"""
SUM = "linear: {'HCM1:RB': 0.5}"
KEYS = {
    "linear": SUM,
    "gate": "gate: {inputs: {'HCM1:RB': 'OFF'}, gated: 0.5}",
    "pulse": "pulse: {driver: 'HCM1:RB', enable: 'HCM1:RB'}",
    "topoff_lifetime": "topoff_lifetime: {of: 'HCM1:RB'}",
}


def _facility(root: Path, tree: dict[str, str]) -> Path:
    """An imported facility, with the files of *tree* on top."""
    imported = {MML_MODELS: WIRING, MML_CHANNELS: RECORDS}
    return write_files(root, {"records/devices.yaml": DEVICES, **imported, **tree})


def _with_sum(address: str) -> str:
    """The channel records, that of *address* with a sum of its own."""
    return re.sub(f"('{address}'.*)}}\n", rf"\1, simulation: {{{SUM}}}}}\n", RECORDS)


def _fix(op: str, kind: str, name: str, more: str = "") -> str:
    return f"- {{op: {op}, kind: {kind}, id: '{name}', {more}why: Because.}}\n"


def _named(root: Path) -> set[tuple[str, str]]:
    """The channel and key of each sentence."""
    found = [re.search(r"`([^`]+)` states `([^`]+)`", said) for said in remaining(root)]
    return {(match[1], match[2]) for match in found if match}


def _refused(root: Path) -> set[tuple[str, str]]:
    """The channel and key of each such stop of the build, which finds no other."""
    report = run_stages(root, project_name="facility", extra_checks=[])
    found = set()
    for error in report.errors:
        key = re.fullmatch(r"a `(\w+)` on a channel model .* wires?", error.detail or "")
        assert key, error.format_message()
        found.add((str(error.record_id), key[1]))
    return found


def _both(root: Path) -> set[tuple[str, str]]:
    """What the entry names, which is what the build refuses."""
    named = _named(root)
    assert named == _refused(root)
    return named


def test_the_entry_examples_hold() -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.slug == "wired-channel-values"]
    assert (entry.format, entry.kind) == (19, "guided")
    assert verify_examples(entry) == []


# -- what is named --------------------------------------------------------------


@pytest.mark.parametrize("key", KEYS)
def test_each_key_is_named_on_a_wired_channel(tmp_path: Path, key: str) -> None:
    text = f"'HCM1:RB': {{start: 1.0}}\n'BPM1:X':\n  noise: {{absolute: 1.0}}\n  {KEYS[key]}\n"
    root = _facility(tmp_path, {BEHAVIOURS: text})
    assert _both(root) == {("BPM1:X", key)}
    assert remaining(root) == [
        f"`{BEHAVIOURS}` line 4: `BPM1:X` states `{key}`, and the model `SR` wires the "
        "channel; delete the key, or take the channel out of the wiring"
    ]


def test_a_key_on_a_channel_no_model_wires_is_not_named(tmp_path: Path) -> None:
    root = _facility(
        tmp_path,
        {
            BEHAVIOURS: "'HCM1:RB': {linear: {LONE: 1.0}}\n",
            CHANNELS: "- {id: LONE, on: {device: SR/HCM1}}\n",
        },
    )
    assert _both(root) == set()


def test_keys_a_wired_channel_may_state_are_not_named(tmp_path: Path) -> None:
    text = "'BPM1:X': {noise: {absolute: 1.0}, clamp: [-1, 1]}\n"
    assert _both(_facility(tmp_path, {BEHAVIOURS: text})) == set()


@pytest.mark.parametrize("address", ["QD:SP", "QD:RB", "QD:MEAN", "BPM1:X"])
def test_every_place_of_the_wiring_counts(tmp_path: Path, address: str) -> None:
    root = _facility(tmp_path, {BEHAVIOURS: f"'{address}': {{{SUM}}}\n"})
    assert _both(root) == {(address, "linear")}


def test_a_further_address_is_wired_and_states_no_behaviour_at_all(tmp_path: Path) -> None:
    root = _facility(tmp_path, {BEHAVIOURS: f"'QD:RACK': {{{SUM}, noise: {{absolute: 1.0}}}}\n"})
    assert _named(root) == {("QD:RACK", "linear")}
    write_files(root, {BEHAVIOURS: "'QD:RACK': {noise: {absolute: 1.0}}\n"})
    [error] = run_stages(root, project_name="facility", extra_checks=[]).errors
    assert "state `simulation` on QD:RB only" in error.format_message()
    write_files(root, {BEHAVIOURS: "'QD:RB': {noise: {absolute: 1.0}}\n"})
    assert _both(root) == set()


def test_a_channel_that_is_a_weight_is_wired(tmp_path: Path) -> None:
    wiring = WIRING.replace("{address: 'QD:SP'}", "{address: 'QD:SP', weight: 'HCM1:RB'}")
    root = _facility(tmp_path, {MML_MODELS: wiring, BEHAVIOURS: "'HCM1:RB': {linear: {A: 1.0}}\n"})
    assert _named(root) == {("HCM1:RB", "linear")}


@pytest.mark.parametrize("rel", [CHANNELS, MML_CHANNELS])
def test_the_key_on_a_channel_record_is_named(tmp_path: Path, rel: str) -> None:
    root = _facility(tmp_path, {rel: _with_sum("BPM1:X")})
    assert _both(root) == {("BPM1:X", "linear")}
    assert remaining(root)[0].startswith(f"`{rel}` line 5: ")


def test_a_key_two_layers_state_is_named_in_both(tmp_path: Path) -> None:
    root = _facility(
        tmp_path, {MML_CHANNELS: _with_sum("BPM1:X"), BEHAVIOURS: f"'BPM1:X': {{{SUM}}}\n"}
    )
    assert _both(root) == {("BPM1:X", "linear")}
    assert [said.partition(": ")[0] for said in remaining(root)] == [
        f"`{BEHAVIOURS}` line 1",
        f"`{MML_CHANNELS}` line 5",
    ]


def test_keys_are_named_by_line_and_the_fixes_last(tmp_path: Path) -> None:
    text = f"'QD:RB':\n  {KEYS['gate']}\n  {SUM}\n'BPM1:X': {{{SUM}}}\n"
    fix = f"fixes:\n{_fix('set', 'channel', 'QD:MEAN', f'fields: {{simulation: {{{SUM}}}}}, ')}"
    root = _facility(tmp_path, {BEHAVIOURS: text, FIXES: fix})
    assert [said.partition(", and")[0] for said in remaining(root)] == [
        f"`{BEHAVIOURS}` line 2: `QD:RB` states `gate`",
        f"`{BEHAVIOURS}` line 3: `QD:RB` states `linear`",
        f"`{BEHAVIOURS}` line 4: `BPM1:X` states `linear`",
        f"`{FIXES}` line 2: the fix on `QD:MEAN` states `linear`",
    ]
    assert _both(root) == {
        *(("QD:RB", "gate"), ("QD:RB", "linear")),
        *(("BPM1:X", "linear"), ("QD:MEAN", "linear")),
    }


def test_every_model_that_wires_the_channel_is_named(tmp_path: Path) -> None:
    other = "- {name: LT, engine: pyat, wiring: [{reads: [{address: 'BPM1:X'}], element: B}]}\n"
    root = _facility(tmp_path, {MODELS: other, BEHAVIOURS: f"'BPM1:X': {{{SUM}}}\n"})
    [said] = remaining(root)
    assert "the models `LT` and `SR` wire the channel" in said


def test_a_behaviour_two_channels_share_is_named_for_each(tmp_path: Path) -> None:
    text = f"'BPM1:X': &sum {{{SUM}}}\n'QD:RB': *sum\n'QD:MEAN': {{<<: *sum}}\n"
    root = _facility(tmp_path, {BEHAVIOURS: text})
    assert _both(root) == {(address, "linear") for address in ("BPM1:X", "QD:RB", "QD:MEAN")}
    assert all("line 1:" in said for said in remaining(root))


# -- with the fixes applied -----------------------------------------------------


WIRED = {("BPM1:X", "linear"), ("QD:MEAN", "linear")}
NO_KEY = "fields: {simulation: {noise: {absolute: 1.0}}}, "
WAS = f"was: {{simulation: {{mml: {{{SUM}}}}}}}, "


@pytest.mark.parametrize(
    ("fix", "left"),
    [
        (_fix("set", "channel", "BPM1:X", NO_KEY + WAS), {("QD:MEAN", "linear")}),
        (_fix("set", "channel", "BPM1:X", "fields: {description: Orbit.}, "), WIRED),
        (_fix("drop", "wiring", "SR/SR/BPM1/BPM1.x"), {("QD:MEAN", "linear")}),
        (
            _fix(
                *("set", "wiring", QD),
                "fields: {reads: [{address: 'QD:RB'}]}, was: {reads: {mml: "
                "[{address: 'QD:RB', also: ['QD:RACK']}, {address: 'QD:MEAN'}]}}, ",
            ),
            {("BPM1:X", "linear")},
        ),
        (
            _fix(
                "set",
                "wiring",
                QD,
                "fields: {calibration: {curve: {linear: {gain: 2.0, offset: 0.0}}}}, ",
            ),
            WIRED,
        ),
        (_fix("drop", "model", "SR"), set()),
        (_fix("drop", "channel", "BPM1:X"), {("QD:MEAN", "linear")}),
        (
            _fix(
                *("add", "wiring", "SR/SR/HCM1/HCM1.y"),
                "record: {reads: [{address: 'HCM1:RB'}], element: HCM1, engine: {axis: y}}, ",
            ),
            {*WIRED, ("HCM1:RB", "linear")},
        ),
        (
            _fix(
                *("add", "model", "LT"),
                "record: {engine: pyat, wiring: [{reads: [{address: 'HCM1:RB'}], element: H}]}, ",
            ),
            {*WIRED, ("HCM1:RB", "linear")},
        ),
        (
            _fix(
                *("add", "channel", "NEW"),
                f"record: {{on: {{device: SR/QD}}, simulation: {{{SUM}}}}}, ",
            )
            + _fix(
                *("add", "wiring", "SR/SR/QD/QD.K"),
                "record: {reads: [{address: NEW}], element: QD, engine: {attribute: K}}, ",
            ),
            {*WIRED, ("NEW", "linear")},
        ),
    ],
    ids=[
        *("set-behaviour", "set-else", "drop-wiring", "set-reads", "set-calibration"),
        *("drop-model", "drop-channel", "add-wiring", "add-model", "add-channel"),
    ],
)
def test_the_fixes_are_judged_as_the_build_applies_them(
    tmp_path: Path, fix: str, left: set[tuple[str, str]]
) -> None:
    records = _with_sum("BPM1:X").replace(
        "'QD:MEAN', on: {device: SR/QD}", f"'QD:MEAN', on: {{device: SR/QD}}, simulation: {{{SUM}}}"
    )
    records = records.replace(
        "'HCM1:RB', on: {device: SR/HCM1}",
        "'HCM1:RB', on: {device: SR/HCM1}, simulation: {linear: {LONE: 1.0}}",
    )
    records += "- {id: LONE, on: {device: SR/HCM1}}\n"
    root = _facility(tmp_path, {MML_CHANNELS: records, FIXES: f"fixes:\n{fix}"})
    assert _both(root) == left


@pytest.mark.parametrize(
    ("record", "name"),
    [
        ("{reads: [{address: 'BPM1:X'}]}", "SR/SR/BPM1/value"),
        ("{reads: [{address: 'BPM1:X'}], on: {place: SR}}", "SR/SR/value"),
        ("{reads: [{address: 'BPM1:X'}], slices: [{element: A}, B]}", "SR/SR/BPM1/A+1"),
        ("{reads: [{address: 'BPM1:X'}], element: A, engine: {index: 0}}", "SR/SR/BPM1/A.[0]"),
        (
            "{reads: [{address: 'BPM1:X'}], element: A, engine: {signal: s, axis: x, b: 1, a: 2}}",
            "SR/SR/BPM1/A.x.s.a=2.b=1",
        ),
        ("{reads: [{address: 'BPM1:X'}, {address: 'QD:RB'}], element: A}", "SR/BPM1:X/A"),
    ],
)
def test_a_fix_finds_the_record_by_the_id_the_build_gives_it(
    tmp_path: Path, record: str, name: str
) -> None:
    tree = {MML_MODELS: f"- {{name: SR, engine: pyat, wiring: [{record}]}}\n"}
    root = _facility(tmp_path, {**tree, BEHAVIOURS: f"'BPM1:X': {{{SUM}}}\n"})
    assert [r.id for r in load_sources(root).sources.records if r.kind == "wiring"] == [name]
    assert _named(root) == {("BPM1:X", "linear")}
    write_files(root, {FIXES: f"fixes:\n{_fix('drop', 'wiring', name)}"})
    assert remaining(root) == []


# -- files that hold nothing ----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        *("", "word\n", "{}\n", "- word\n- {name: SR, wiring: x}\n", "- {name: SR, wiring: [x]}\n"),
        *("x: [unclosed\n", "- {d: 2026-13-45}\n", "&a [*a]\n", "\0", "fixes: [x, {op: set}]\n"),
        *("x: 1\n", "x: &a {linear: *a}\n", "- {simulation: x}\n", "- {wiring: [{reads: x}]}\n"),
        "fixes: [{op: [], kind: channel, id: {}, fields: x}]\n",
    ],
)
@pytest.mark.parametrize("rel", [MML_CHANNELS, FIXES, MODELS, "imported/x/models.yaml"])
def test_a_file_that_states_no_key_changes_nothing(tmp_path: Path, rel: str, text: str) -> None:
    root = _facility(tmp_path, {BEHAVIOURS: f"'BPM1:X': {{{SUM}}}\n", rel: text})
    assert _named(root) == {("BPM1:X", "linear")}
    write_files(root, {BEHAVIOURS: text})
    if "linear" not in text:
        assert remaining(root) == []
        return
    # Where a list belongs a mapping is no file anybody can read, and it holds a key.
    held = {line.split("`")[1] for line in remaining(root)}
    assert held == ({rel} if rel != FIXES else set())


def test_a_tree_without_files_and_one_that_is_no_text_name_nothing(tmp_path: Path) -> None:
    assert remaining(tmp_path) == []
    root = _facility(tmp_path, {})
    (root / BEHAVIOURS).parent.mkdir()
    (root / BEHAVIOURS).write_bytes(f"'BPM1:X': {{{SUM}}} # \xff\n".encode("latin-1"))
    [left] = remaining(root)
    assert left.startswith(f"`{BEHAVIOURS}` cannot be read")


@pytest.mark.parametrize("fault", ["x: [\n", "x: \udcff\n"], ids=["no-yaml", "no-utf8"])
@pytest.mark.parametrize("rel", [BEHAVIOURS, CHANNELS, MML_CHANNELS, FIXES])
def test_a_broken_file_that_seems_to_state_a_key_is_named(
    tmp_path: Path, rel: str, fault: str
) -> None:
    root = _facility(tmp_path, {})
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    for text, named in ((f"a: {{{SUM}}}\n", True), (f"# {SUM}\nlinearity: 1\n", False)):
        path.write_bytes((text + fault).encode("utf-8", errors="surrogateescape"))
        assert [line.split("`")[1] for line in remaining(root)] == [rel] * named


@pytest.mark.parametrize("rel", [MODELS, FIXES, CHANNELS])
def test_a_broken_file_is_named_while_another_states_a_key(tmp_path: Path, rel: str) -> None:
    root = _facility(tmp_path, {BEHAVIOURS: f"'BPM1:X': {{{SUM}}}\n"})
    write_files(root, {rel: "x: [\n"})
    assert remaining(root)[-1].startswith(f"`{rel}` cannot be read")


# -- what the guide says --------------------------------------------------------


def _blocks(section: str) -> list[str]:
    guide = (ENTRY / "guide.md").read_text(encoding="utf-8")
    part = guide.partition(section)[2] if section else guide.partition("## Which one")[0]
    return [dedent(block) for block in re.findall(r"```yaml\n(.*?)```", part, flags=re.S)]


def _guides_tree(root: Path, rel: str) -> Path:
    """The guide's own example, its wiring in the models file *rel*."""
    wiring, behaviours = _blocks("")
    channels = RECORDS + "- {id: 'HCM2:RB', on: {device: SR/HCM1}}\n"
    tree = {"records/devices.yaml": DEVICES, CHANNELS: channels, rel: wiring}
    return write_files(root, {**tree, BEHAVIOURS: behaviours})


def test_the_guides_example_is_named_and_each_answer_finishes_it(tmp_path: Path) -> None:
    root = _guides_tree(tmp_path, MODELS)
    behaviours = (root / BEHAVIOURS).read_text(encoding="utf-8")
    assert _both(root) == {("BPM1:X", "linear")}
    write_files(root, {BEHAVIOURS: re.sub("  linear.*\n", "", behaviours)})
    assert _both(root) == set()
    write_files(root, {BEHAVIOURS: behaviours, MODELS: "- {name: SR, engine: pyat, wiring: []}\n"})
    assert _both(root) == set()


def test_the_guides_fixes_finish_an_imported_channel(tmp_path: Path) -> None:
    set_behaviour, drop_record, set_reads = _blocks("## How to finish")

    root = _guides_tree(tmp_path / "wiring", MML_MODELS)
    assert _both(root) == {("BPM1:X", "linear")}
    write_files(root, {FIXES: f"fixes:\n{drop_record}"})
    assert _both(root) == set()

    seed = "simulation: {linear: {'HCM1:RB': 0.5}, noise: {absolute: 0.01}}"
    records = _with_sum("BPM1:X").replace(f"simulation: {{{SUM}}}", seed)
    root = _facility(tmp_path / "behaviour", {MML_CHANNELS: records})
    assert _both(root) == {("BPM1:X", "linear")}
    write_files(root, {FIXES: f"fixes:\n{set_behaviour}"})
    assert _both(root) == set()

    wiring = WIRING.replace(", also: ['QD:RACK']", "")
    root = _facility(tmp_path / "reads", {MML_MODELS: wiring, MML_CHANNELS: _with_sum("QD:MEAN")})
    assert _both(root) == {("QD:MEAN", "linear")}
    write_files(root, {FIXES: f"fixes:\n{set_reads}"})
    assert _both(root) == set()
