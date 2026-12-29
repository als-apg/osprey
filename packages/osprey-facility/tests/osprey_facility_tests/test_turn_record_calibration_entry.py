"""The entry that takes ``calibration`` off the turn-by-turn records of a pyAT model.

Each test lays a small facility and compares the text the step leaves. With the
pyAT engine at hand, the build is the measure: it refuses the tree before the step
and accepts it after, wherever the key stood.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from osprey_connectors.simulation.engine_runtime import lookup_engine
from osprey_facility.errors import FacilityBuildError
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from osprey_facility_tests._entry_trees import (
    apply_step,
    reads_what_the_build_reads,
    write_file,
    write_files,
)
from osprey_facility_tests._harness import REPO_ROOT, build

ENTRY = FACILITY_ENTRIES / "021-turn-record-calibration"
MODELS = "simulation/models.yaml"
MML = "imported/mml/models.yaml"
FIXES = "provenance/fixes.yaml"

plan: Callable[[Path], dict[str, bytes | None]] = load_entry_function(ENTRY / "step.py", "plan")

GAIN = "{curve: {linear: {gain: 2.0, offset: 0.0}}}"
CAL = f"calibration: {GAIN}"
TURN_X = "element: BPM1, engine: {signal: turn_x}"
RECORD = f"{{reads: [{{address: TX}}], {TURN_X}, {CAL}}}"
CLEAN = f"{{reads: [{{address: TX}}], {TURN_X}}}"
ID = "SR/SR/BPM1/BPM1.turn_x"


def _model(*records: str, name: str = "SR", engine: str | None = "pyat") -> str:
    stated = f"  engine: {engine}\n" if engine else ""
    return f"- name: {name}\n{stated}  wiring:\n" + "".join(f"  - {r}\n" for r in records)


def _fix(op: str, more: str, *, name: str = ID, kind: str = "wiring") -> str:
    return f"- {{op: {op}, kind: {kind}, id: {name}, {more}, why: Because.}}\n"


def _after(root: Path, tree: dict[str, str]) -> dict[str, str]:
    """The files of *tree* once the step is applied, which then has no more work."""
    write_files(root, tree)
    apply_step(plan, root)
    return {rel: (root / rel).read_bytes().decode("utf-8") for rel in tree}


def _models_after(root: Path, text: str) -> str:
    return _after(root, {MODELS: text})[MODELS]


def _fixes_after(root: Path, fixes: str, layer: str = CLEAN) -> dict[str, str]:
    tree = {MODELS: "- {name: SR, engine: pyat}\n", MML: _model(layer, engine=None)}
    return _after(root, {**tree, FIXES: f"fixes:\n{fixes}"})


def _refusal(root: Path, tree: dict[str, str] | None = None) -> str:
    write_files(root, tree or {})
    with pytest.raises(ValueError) as refused:
        plan(root)
    return str(refused.value)


def test_the_entry_examples_hold() -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.slug == "turn-record-calibration"]
    assert (entry.format, entry.kind) == (21, "automatic")
    assert verify_examples(entry) == []


# -- the build ------------------------------------------------------------------

TURN_TREE = REPO_ROOT / "tests/facility/fixtures/turn_by_turn"
SUM = "SR:DIAG:BPM:01:TBT:SUM"
SUM_RECORD = f"{{reads: [{{address: '{SUM}'}}], element: BPM01, engine: {{signal: turn_sum}}}}"
SUM_TEXT = f"    - reads:\n        - {{address: {SUM}}}\n      element: BPM01\n"
SUM_LAYER = {MML: f"- {{name: RING, wiring: [{SUM_RECORD}]}}\n"}
ARM_TEXT = "      engine: {signal: arm}\n"


def _sum_node() -> str:
    channels = yaml.safe_load((TURN_TREE / "records/channels.yaml").read_text())
    [on] = [c.get("on", c.get(True)) for c in channels if c["id"] == SUM]
    return str(next(iter(on.values())))


@pytest.mark.skipif(lookup_engine("pyat") is None, reason="needs the framework's pyAT engine")
@pytest.mark.parametrize(
    "place", ["record", "arm", "reads", "set fix", "reads fix", "added record"]
)
def test_the_build_refuses_the_tree_before_and_accepts_it_after(tmp_path: Path, place: str) -> None:
    root = tmp_path / "facility"
    shutil.copytree(TURN_TREE, root)
    models = (root / MODELS).read_text()
    assert models.count(SUM_TEXT) == 1
    name = f"RING/{_sum_node()}/BPM01.turn_sum"
    item = f"{{address: '{SUM}', {CAL}}}"
    if place == "record":
        write_file(root, MODELS, models.replace(SUM_TEXT, f"{SUM_TEXT}      {CAL}\n"))
    elif place == "arm":
        write_file(root, MODELS, models.replace(ARM_TEXT, f"{ARM_TEXT}      {CAL}\n", 1))
    elif place == "reads":
        write_file(root, MODELS, models.replace(f"{{address: {SUM}}}", item))
    elif place == "added record":
        engine = "      engine: {signal: turn_sum}\n"
        write_file(root, MODELS, models.replace(SUM_TEXT + engine, ""))
        record = f"record: {SUM_RECORD[:-1]}, {CAL}}}"
        write_file(root, FIXES, f"fixes:\n{_fix('add', record, name=name)}")
    else:
        plain = f"[{{address: '{SUM}'}}]"
        fields = {
            "set fix": f"fields: {{{CAL}}}",
            "reads fix": f"fields: {{reads: [{item}]}}, "
            f"was: {{reads: {{authored: {plain}, mml: {plain}}}}}",
        }[place]
        write_files(root, {**SUM_LAYER, FIXES: f"fixes:\n{_fix('set', fields, name=name)}"})
    with pytest.raises(FacilityBuildError) as refused:
        build(root, project_name="turn-by-turn")
    assert "states a calibration, but a turn-by-turn record" in str(refused.value)
    apply_step(plan, root)
    build(root, project_name="turn-by-turn")


# -- which records --------------------------------------------------------------


def test_the_key_goes_from_a_record_and_from_its_reads(tmp_path: Path) -> None:
    item = f"{{reads: [{{address: TY, {CAL}, also: [TY2]}}, {{{CAL}, address: TZ}}], {TURN_X}}}"
    arm = f"{{inputs: [{{address: ARM}}], {CAL}, engine: {{signal: arm}}}}"
    assert _models_after(tmp_path, _model(RECORD, item, arm)) == _model(
        CLEAN,
        f"{{reads: [{{address: TY, also: [TY2]}}, {{address: TZ}}], {TURN_X}}}",
        "{inputs: [{address: ARM}], engine: {signal: arm}}",
    )


@pytest.mark.parametrize("engine", ["ladder", "injection", None])
def test_a_signal_of_another_engine_keeps_its_calibration(
    tmp_path: Path, engine: str | None
) -> None:
    write_file(tmp_path, MODELS, _model(RECORD, engine=engine))
    assert plan(tmp_path) == {}


def test_a_record_with_no_signal_keeps_its_calibration(tmp_path: Path) -> None:
    axis = f"{{reads: [{{address: X, {CAL}}}], engine: {{axis: x}}, {CAL}}}"
    write_file(tmp_path, MODELS, _model(axis, f"{{reads: [{{address: E}}], {CAL}}}"))
    assert plan(tmp_path) == {}


def test_a_calibration_of_nothing_stays(tmp_path: Path) -> None:
    record = f"{{reads: [{{address: TX, calibration: null}}], calibration: , {TURN_X}}}"
    write_file(tmp_path, MODELS, _model(record))
    assert plan(tmp_path) == {}


def test_the_engine_may_be_stated_in_another_layer(tmp_path: Path) -> None:
    tree = {MODELS: "- {name: SR, engine: pyat}\n", MML: _model(RECORD, engine=None)}
    assert _after(tmp_path, tree)[MML] == _model(CLEAN, engine=None)


@pytest.mark.parametrize("engine", ["pyat", "ladder"])
def test_a_fix_decides_the_engine_of_a_model(tmp_path: Path, engine: str) -> None:
    fix = _fix(
        "set", f"fields: {{engine: {engine}}}, was: {{engine: {{mml: x}}}}", name="SR", kind="model"
    )
    tree = {MML: _model(RECORD, engine="pyat"), FIXES: f"fixes:\n{fix}"}
    wanted = _model(CLEAN if engine == "pyat" else RECORD, engine="pyat")
    assert _after(tmp_path, tree)[MML] == wanted


@pytest.mark.parametrize(
    ("own", "fixed", "kept"),
    [("{axis: x}", "{signal: turn_x}", False), ("{signal: turn_x}", "{axis: x}", True)],
)
def test_a_fix_decides_the_engine_block_of_a_record(
    tmp_path: Path, own: str, fixed: str, kept: bool
) -> None:
    record = f"{{reads: [{{address: TX}}], element: BPM1, engine: {own}, {CAL}}}"
    name = "SR/SR/BPM1/BPM1." + ("x" if "axis" in own else "turn_x")
    fix = _fix("set", f"fields: {{engine: {fixed}}}, was: {{engine: {{mml: {own}}}}}", name=name)
    after = _fixes_after(tmp_path, fix, record)
    assert (CAL in after[MML]) is kept
    assert after[FIXES] == f"fixes:\n{fix}"


# -- fixes ----------------------------------------------------------------------


def test_the_key_goes_from_a_fix_with_its_was(tmp_path: Path) -> None:
    fix = _fix(
        "set",
        f"fields: {{{CAL}, element: B2}}, was: {{calibration: {{mml: {GAIN}}}, element: {{mml: BPM1}}}}",
    )
    after = _fixes_after(tmp_path, fix, RECORD)
    assert after[MML] == _model(CLEAN, engine=None)
    kept = _fix("set", "fields: {element: B2}, was: {element: {mml: BPM1}}")
    assert after[FIXES] == f"fixes:\n{kept}"


def test_a_was_left_empty_goes(tmp_path: Path) -> None:
    fix = _fix("set", f"fields: {{{CAL}, element: B2}}, was: {{calibration: {{mml: {GAIN}}}}}")
    after = _fixes_after(tmp_path, fix, RECORD)
    assert after[FIXES] == "fixes:\n" + _fix("set", "fields: {element: B2}")


@pytest.mark.parametrize(
    "more",
    [
        f"fields: {{{CAL}}}",
        f"fields: {{reads: [{{address: TX, {CAL}}}]}}, was: {{reads: {{mml: [{{address: TX}}]}}}}",
    ],
)
def test_a_fix_that_then_changes_nothing_goes(tmp_path: Path, more: str) -> None:
    other = _fix("drop", "note: x", name="Q", kind="channel")
    assert _fixes_after(tmp_path, _fix("set", more) + other)[FIXES] == f"fixes:\n{other}"
    assert _fixes_after(tmp_path, _fix("set", more))[FIXES] == "fixes: []\n"


def test_a_was_that_lists_nothing_keeps_the_fix(tmp_path: Path) -> None:
    more = "fields: {reads: [{address: TX%s}]}, was: {reads: {mml: [null]}}"
    after = _fixes_after(tmp_path, _fix("set", more.replace("%s", f", {CAL}")))
    assert after[FIXES] == "fixes:\n" + _fix("set", more.replace("%s", ""))


def test_the_key_goes_from_what_a_fix_adds(tmp_path: Path) -> None:
    name = "SR/SR/BPM2/BPM1.turn_x"
    model = f"record: {{engine: pyat, wiring: [{RECORD}]}}"
    fixes = _fix("add", f"record: {RECORD}", name=name) + _fix(
        "add", model, name="S2", kind="model"
    )
    assert _fixes_after(tmp_path, fixes)[FIXES] == "fixes:\n" + fixes.replace(f", {CAL}", "")


@pytest.mark.parametrize(
    ("fields", "layer"),
    [
        (f"fields: {{calibration: null}}, was: {{calibration: {{mml: {GAIN}}}}}", RECORD),
        (
            f"fields: {{reads: [{{address: TX}}]}}, was: {{reads: {{mml: [{{address: TX, {CAL}}}]}}}}",
            f"{{reads: [{{address: TX, {CAL}}}], {TURN_X}}}",
        ),
    ],
)
def test_a_calibration_a_fix_takes_away_stays_as_it_is(
    tmp_path: Path, fields: str, layer: str
) -> None:
    fixes = f"fixes:\n{_fix('set', fields)}"
    write_files(tmp_path, {MODELS: _model(engine="pyat"), MML: _model(layer), FIXES: fixes})
    assert plan(tmp_path) == {}


# -- the text -------------------------------------------------------------------


def test_only_the_lines_of_the_key_go(tmp_path: Path) -> None:
    text = """\
# The ring.
- name: SR
  engine: pyat
  wiring:
  - calibration:  # the first key
      curve: {linear: {gain: 2.0, offset: 0.0}}
    reads:
    - {address: TX,
       calibration: {curve: {linear: {gain: 2.0, offset: 0.0}}},  # in volts
       # The rack reads it too.
       also: [TX2]}
    # The array of one shot.
    engine: {signal: turn_x}
  - engine: {signal: turn_y}
    # In millimetres.
    calibration:
      curve:
        linear: {gain: 2.0, offset: 0.0}
        # of the bench

    # The monitor.
    element: BPM1
"""
    assert (
        _models_after(tmp_path, text)
        == """\
# The ring.
- name: SR
  engine: pyat
  wiring:
  - reads:
    - {address: TX,
       # The rack reads it too.
       also: [TX2]}
    # The array of one shot.
    engine: {signal: turn_x}
  - engine: {signal: turn_y}

    # The monitor.
    element: BPM1
"""
    )


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("last", ["", "\n"])
def test_line_ends_stay(tmp_path: Path, newline: str, last: str) -> None:
    text = f"- name: SR\n  engine: pyat\n  wiring:\n  - {CAL}\n    engine: {{signal: arm}}\n    element: A{last}"
    wanted = (
        f"- name: SR\n  engine: pyat\n  wiring:\n  - engine: {{signal: arm}}\n    element: A{last}"
    )
    made = _models_after(tmp_path, text.replace("\n", newline))
    assert made == wanted.replace("\n", newline)


def test_an_anchor_used_elsewhere_is_written_out_there(tmp_path: Path) -> None:
    axis = "{{reads: [{{address: {}}}], engine: {{axis: x}}, calibration: {}}}"
    curve = "{linear: {gain: 2.0, offset: 0.0}}"
    turn = RECORD.replace(CAL, f"calibration: &volts {{curve: &line {curve}}}")
    users = [
        axis.format("A", "*volts"),
        axis.format("B", "*volts"),
        axis.format("C", "{curve: *line}"),
    ]
    aliased = CLEAN[:-1] + ", calibration: *volts}"
    assert _models_after(tmp_path, _model(turn, *users, aliased)) == _model(
        CLEAN,
        axis.format("A", f"&volts {{curve: {curve}}}"),
        users[1],
        axis.format("C", f"{{curve: &line {curve}}}"),
        CLEAN,
    )


def test_a_record_that_merges_a_turn_record_needs_nothing_of_its_own(tmp_path: Path) -> None:
    first, second = f"&tx {RECORD}", "{<<: *tx, element: BPM2}"
    assert _models_after(tmp_path, _model(first, second)) == _model(f"&tx {CLEAN}", second)


# -- what stops the step --------------------------------------------------------


def test_a_key_that_comes_through_a_merge_stops_the_step(tmp_path: Path) -> None:
    axis = f"&x {{reads: [{{address: X}}], engine: {{axis: x}}, {CAL}}}"
    turn = "{<<: *x, reads: [{address: TX}], engine: {signal: turn_x}}"
    assert _refusal(tmp_path, {MODELS: _model(axis, turn)}) == (
        f"`{MODELS}` states a `calibration` on the record of `TX` in the model `SR` through an "
        "anchor or a merge (`<<`) that another record needs; state each record's keys on its own "
        "there and delete this one"
    )


def test_a_record_shared_with_a_model_of_another_engine_stops_the_step(tmp_path: Path) -> None:
    other = _model("*tx", name="LINE", engine="ladder")
    said = _refusal(tmp_path, {MODELS: _model(f"&tx {RECORD}") + other})
    assert said.startswith(
        f"`{MODELS}` states a `calibration` on the record of `TX` in the model `SR`"
    )


def test_a_linked_file_stops_the_step(tmp_path: Path) -> None:
    root = write_files(tmp_path / "facility", {MODELS: "- {name: SR, engine: pyat}\n"})
    outside = write_file(tmp_path, "export.yaml", _model(RECORD, CLEAN, RECORD.replace("TX", "TY")))
    (root / MML).parent.mkdir(parents=True)
    (root / MML).symlink_to(outside)
    assert _refusal(root) == (
        f"`{MML}` states a `calibration` on the record of `TX` in the model `SR` and 1 more and is "
        "a link or a file of another repository; delete the key there by hand"
    )


def test_a_link_to_a_file_the_step_edits_needs_nothing(tmp_path: Path) -> None:
    write_file(tmp_path, MML, _model(RECORD))
    (tmp_path / "imported/again").symlink_to("mml")
    assert plan(tmp_path) == {MML: _model(CLEAN).encode()}


def test_a_linked_file_with_no_such_key_stops_nothing(tmp_path: Path) -> None:
    root = write_files(tmp_path / "facility", {MML: _model(RECORD, engine=None)})
    (root / "simulation").mkdir()
    (root / MODELS).symlink_to(write_file(tmp_path, "models.yaml", "- {name: SR, engine: pyat}\n"))
    assert list(plan(root)) == [MML]


BROKEN = "x: 2026-13-45\n"


@pytest.mark.parametrize(
    ("rel", "text", "tree"),
    [
        (MML, _model(RECORD) + "  x: [\n", {}),
        (MODELS, "- {name: SR, engine: pyat, x: 2026-13-45}\n", {MML: _model(RECORD, engine=None)}),
        (FIXES, BROKEN, {MODELS: _model(RECORD)}),
        (FIXES, f"fixes:\n{_fix('set', f'fields: {{{CAL}}}')}{BROKEN}", {MODELS: _model(CLEAN)}),
        (
            MML,
            _model(CLEAN) + "  x: 2026-13-45\n",
            {MODELS: _model(), FIXES: f"fixes:\n{_fix('set', f'fields: {{{CAL}}}')}"},
        ),
    ],
)
def test_a_file_that_cannot_be_read_stops_the_step(
    tmp_path: Path, rel: str, text: str, tree: dict[str, str]
) -> None:
    assert _refusal(tmp_path, {**tree, rel: text}) == (
        f"`{rel}` cannot be read, and the wiring of a turn-by-turn record may depend on it; "
        "repair the file first"
    )


def test_an_unreadable_file_that_decides_nothing_stops_nothing(tmp_path: Path) -> None:
    axis = f"{{engine: {{axis: x}}, {CAL}}}"
    tree = {
        MODELS: _model(RECORD),
        "imported/pyaml/models.yaml": _model(axis) + "  # signal: turn_x\n  x: 2026-13-45\n",
    }
    write_files(tmp_path, tree)
    assert list(plan(tmp_path)) == [MODELS]
    write_files(tmp_path, {MODELS: _model(axis), FIXES: BROKEN})
    assert plan(tmp_path) == {}


def test_a_link_that_leads_nowhere_is_named(tmp_path: Path) -> None:
    write_file(tmp_path, MODELS, _model(RECORD))
    (tmp_path / "provenance").mkdir()
    (tmp_path / FIXES).symlink_to("gone.yaml")
    assert _refusal(tmp_path).startswith(f"`{FIXES}` is a link that leads nowhere, and")


@pytest.mark.parametrize(
    ("tree", "said"),
    [
        (
            {MODELS: f"- {{name: SR, engine: pyat, wiring: {{a: {RECORD}}}}}\n"},
            f"`{MODELS}` states the `wiring` of the model `SR` as a mapping, where a list belongs",
        ),
        (
            {
                MODELS: _model(
                    RECORD.replace("engine: {signal: turn_x}", "engine: [{signal: turn_x}]")
                )
            },
            f"`{MODELS}` states the `engine` of the record of `TX` in the model `SR` as a list, "
            "where a mapping belongs",
        ),
        (
            {MODELS: _model(RECORD.replace("reads: [{address: TX}]", "reads: 5"))},
            f"`{MODELS}` states the `reads` of the record `BPM1.turn_x` in the model `SR` as `5`, "
            "where a list belongs",
        ),
        (
            {MODELS: "- {name: SR, engine: [pyat]}\n", MML: _model(RECORD, engine=None)},
            f"`{MODELS}` states the `engine` of the model `SR` as a list, where a word belongs",
        ),
        (
            {MODELS: _model(RECORD), FIXES: f"fixes: {{a: {{fields: {{{CAL}}}}}}}\n"},
            f"`{FIXES}` states `fixes` as a mapping, where a list belongs",
        ),
        (
            {MODELS: _model(CLEAN), FIXES: f"fixes:\n{_fix('set', f'fields: [{{{CAL}}}]')}"},
            f"`{FIXES}` states the `fields` of the fix `{ID}` as a list, where a mapping belongs",
        ),
    ],
)
def test_a_value_of_the_wrong_shape_is_named(
    tmp_path: Path, tree: dict[str, str], said: str
) -> None:
    refused = _refusal(tmp_path, tree)
    assert refused.startswith(f"{said}, and the wiring of a turn-by-turn record may depend on it")
    assert not re.search("cannot be read", refused)


def test_a_wrong_shape_beside_no_turn_record_stops_nothing(tmp_path: Path) -> None:
    axis = f"{{engine: {{axis: x}}, {CAL}}}"
    tree = {
        MODELS: f"- {{name: SR, engine: pyat, wiring: {{a: {axis}}}}}\n",
        FIXES: "fixes: {a: 1}\n",
    }
    write_files(tmp_path, tree)
    assert plan(tmp_path) == {}


def test_a_facility_with_no_models_has_no_work(tmp_path: Path) -> None:
    assert plan(tmp_path) == {}


def test_a_tab_and_an_empty_block_of_fixes_change_nothing(tmp_path: Path) -> None:
    reads_what_the_build_reads(plan, ENTRY / "example/one-file/before", tmp_path / "facility")
