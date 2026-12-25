"""The guided entries over a scenario's old keys: what each names, and when it is done.

``scenario-errors-by-location`` names what is left under ``faults``,
``stopped-servers`` each stopped server, ``scenario-selection-place-or-group``
each selection by model and ``scenario-start-set`` each ``start`` mark: all of
them what an automatic step before it left. Trees
holding a link or another git repository are made here, because no checked-in
example can hold them.
"""

from __future__ import annotations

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
from osprey_facility.scenario_channels import selection_refusal
from osprey_facility_tests._entry_trees import write_file

SCENARIO = "simulation/scenarios/warm.yaml"

ERRORS = "012-scenario-errors-by-location"
SERVERS = "014-stopped-servers"
SELECTIONS = "015-scenario-selection-place-or-group"
START = "016-scenario-start-set"
LEFT = {
    name: load_entry_function(FACILITY_ENTRIES / name / "check.py", "remaining")
    for name in (ERRORS, SERVERS, SELECTIONS, START)
}
#: One scenario each entry has something to say about.
OLD = {
    ERRORS: "faults: {SR: {QF03: {dx: 1}}}\n",
    SERVERS: "stopped_servers: [sim-LINE]\n",
    SELECTIONS: "still: [{model: SR}]\n",
    START: "start: true\n",
}
#: The wiring that makes ``A:X`` a channel of the ring.
WIRING = """\
- name: SR
  engine: pyat
  deck: sr.json
  wiring: [{address: 'A:X', element: BPM, engine: {axis: x}}]
"""
name_channels = load_entry_function(
    FACILITY_ENTRIES / "013-scenario-servers-and-selections" / "step.py", "plan"
)
move_addresses = load_entry_function(
    FACILITY_ENTRIES / "009-scenario-errors-address-keys" / "step.py", "plan"
)


def _left(name: str, root: Path, text: str) -> list[str]:
    write_file(root, SCENARIO, text)
    return LEFT[name](root)


@pytest.mark.parametrize("name", LEFT)
def test_the_entry_examples_hold(name: str) -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    number, _, slug = name.partition("-")
    [entry] = [e for e in entries if e.slug == slug]
    assert (entry.format, entry.kind) == (int(number), "guided")
    assert verify_examples(entry) == []


@pytest.mark.parametrize("name", LEFT)
@pytest.mark.parametrize("held", ["file-link", "directory-link", "another-repository"])
def test_a_scenario_that_is_not_this_repositorys_is_named(
    tmp_path: Path, name: str, held: str
) -> None:
    root = tmp_path / "facility"
    if held == "another-repository":
        write_file(root, SCENARIO, OLD[name])
        write_file(root, "simulation/.git", "gitdir: elsewhere\n")
    else:
        target = write_file(tmp_path, "elsewhere/warm.yaml", OLD[name])
        link = root / SCENARIO if held == "file-link" else (root / SCENARIO).parent
        link.parent.mkdir(parents=True)
        link.symlink_to(target if held == "file-link" else target.parent)
    [left] = LEFT[name](root)
    assert left.startswith(f"`{SCENARIO}` line 1: ")


@pytest.mark.parametrize("name", LEFT)
@pytest.mark.parametrize("text", ["", "- {}\n", "word\n", "{unclosed\n", "&a [*a]\n"])
def test_a_file_that_holds_no_scenario_names_nothing(tmp_path: Path, name: str, text: str) -> None:
    assert _left(name, tmp_path, text) == []
    assert _left(name, tmp_path, f"{OLD[name]}x: [unclosed\n") == []
    (tmp_path / SCENARIO).write_bytes(OLD[name].encode() + b"x: \xff\n")
    assert LEFT[name](tmp_path) == []


@pytest.mark.parametrize("name", LEFT)
def test_a_tree_without_scenarios_names_nothing(tmp_path: Path, name: str) -> None:
    assert LEFT[name](tmp_path) == []


@pytest.mark.parametrize("name", LEFT)
def test_a_key_merged_in_is_named_once(tmp_path: Path, name: str) -> None:
    text = f"x: &x {{{OLD[name].strip()}}}\n<<: [*x, *x]\n"
    [left] = _left(name, tmp_path, text)
    assert left.startswith(f"`{SCENARIO}` line 1: ")


@pytest.mark.parametrize("name", LEFT)
def test_the_words_of_the_old_keys_elsewhere_are_not_named(tmp_path: Path, name: str) -> None:
    text = (
        "description: 'faults: stopped_servers: model: start: '\n"
        "# faults: {SR: {QF03: {dx: 1}}}\n"
        "overrides: {start: 1, model: 2, faults: 3, stopped_servers: 4}\n"
        "sessions: [{model: SR, start: true}]\n"
    )
    assert _left(name, tmp_path, text) == []


# -- errors ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("faults", "says"),
    [
        pytest.param("{SR: {QF03: {dx: 1}}}", ["elements.<place>"], id="element"),
        pytest.param("{SR: {lattice: {tune_x: 1}}}", ["errors.places.<place>"], id="lattice"),
        pytest.param("{SR: {A:X: {gain: 1, roll: 1}}}", ["errors.devices.<device>"], id="roll"),
        pytest.param("{SR: {A:X: 0.5}}", ["`overrides`"], id="bare-value"),
        pytest.param("{SR: {A:X: frozen}}", ["`channel_faults.frozen`"], id="fault-word"),
        pytest.param("{gun: {emission: 0.9}}", ["`overrides`"], id="engine-variable"),
        pytest.param("{SR: {A:Z: {gain: 2}}}", ["`channels` for an address"], id="not-recorded"),
        pytest.param(
            "{SR: {A:X: {gain: 2}}, BR: {A:X: {gain: 3}}}",
            ["`faults.SR`", "`faults.BR`"],
            id="two-models",
        ),
        pytest.param("{SR: {A:X: &x {gain: 2}}}", ["`A:X`"], id="anchor"),
        pytest.param("{SR: {A:X: {gain: 1}, A:X: {gain: 2}}}", ["`A:X`"], id="key-twice"),
        pytest.param("{SR: {QF03: }}", ["delete it"], id="no-value"),
        pytest.param("[A:X]", ["not a mapping"], id="a-list"),
        pytest.param("{gun: 0.9}", ["`faults.gun` is not a mapping"], id="model-with-a-value"),
    ],
)
def test_each_error_the_step_leaves_is_named(tmp_path: Path, faults: str, says: list[str]) -> None:
    write_file(tmp_path, "records/channels.yaml", "- {id: 'A:X'}\n")
    text = f"faults: {faults}\n"
    write_file(tmp_path, SCENARIO, text)
    assert move_addresses(tmp_path) == {}

    left = LEFT[ERRORS](tmp_path)
    assert len(left) == len(says)
    for sentence, words in zip(left, says, strict=True):
        assert sentence.startswith(f"`{SCENARIO}` line 1: `")
        assert words in sentence


def test_what_the_step_moves_is_not_named(tmp_path: Path) -> None:
    write_file(tmp_path, "records/channels.yaml", "- {id: 'A:X'}\n")
    write_file(tmp_path, "simulation/models.yaml", WIRING)
    write_file(tmp_path, SCENARIO, "faults:\n  SR:\n    A:X: {gain: 2}\n    QF03: {dx: 1}\n")
    apply_plan(check_plan(move_addresses(tmp_path), tmp_path))
    [left] = LEFT[ERRORS](tmp_path)
    assert "`QF03` under `faults.SR`" in left


@pytest.mark.parametrize("empty", ["", " {}", " []", "\n  SR: {}", "\n  SR:"])
def test_a_faults_that_states_nothing_is_still_named(tmp_path: Path, empty: str) -> None:
    [left] = _left(ERRORS, tmp_path, f"faults:{empty}\n")
    assert left.endswith("is empty; delete it")


# -- servers --------------------------------------------------------------------


def test_each_stopped_server_is_named_with_the_model_it_served(tmp_path: Path) -> None:
    line, texture, other = _left(
        SERVERS, tmp_path, "stopped_servers:\n- sim-LINE\n- sim-texture\n- LINE\n"
    )
    assert "line 2" in line and "channels model `LINE` wires" in line
    assert "line 3" in texture and "no simulated model wires" in texture
    assert "line 4" in other and "is no simulated server" in other
    assert all("`channel_faults.unreachable`" in left for left in (line, texture, other))


@pytest.mark.parametrize(
    ("name", "text", "line"),
    [
        (SERVERS, "stopped_servers: [sim-SR, sim-LINE]\n", 2),
        (SELECTIONS, "still:\n- {model: SR}\n- {model: SR, plane: x}\n", 3),
    ],
)
def test_what_the_step_lists_by_address_is_not_named(
    tmp_path: Path, name: str, text: str, line: int
) -> None:
    write_file(tmp_path, "records/channels.yaml", "- {id: 'A:X'}\n")
    write_file(tmp_path, "simulation/models.yaml", WIRING)
    assert len(_left(name, tmp_path, text)) == 2
    apply_plan(check_plan(name_channels(tmp_path), tmp_path))
    [left] = LEFT[name](tmp_path)
    assert f"line {line}: " in left


@pytest.mark.parametrize("empty", ["", " []", " [null]", " {}"])
def test_a_list_of_no_server_is_a_key_to_delete(tmp_path: Path, empty: str) -> None:
    [left] = _left(SERVERS, tmp_path, f"stopped_servers:{empty}\n")
    assert left.endswith("names no server; delete it")


# -- selections -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "where"),
    [
        ("still: [{model: SR}]\n", "`still`"),
        ("still: {model: SR}\n", "`still`"),
        ("channel_faults: {stuck: [A:X, {model: SR}]}\n", "`channel_faults.stuck`"),
        ("x: &x {model: SR}\nstill: [{<<: *x, signal: s}]\n", "`still`"),
    ],
)
def test_each_selection_by_model_is_named(tmp_path: Path, text: str, where: str) -> None:
    [left] = _left(SELECTIONS, tmp_path, text)
    assert f"under {where} names model `SR`; name the place or the group" in left


@pytest.mark.parametrize("beside", ["place", "group"])
def test_a_model_beside_a_place_or_group_is_to_be_deleted(tmp_path: Path, beside: str) -> None:
    [left] = _left(SELECTIONS, tmp_path, f"still: [{{model: SR, {beside}: SR01}}]\n")
    assert f"names model `SR` beside `{beside}`; delete `model`" in left


@pytest.mark.parametrize(
    "text",
    [
        "still: all\n",
        "still: [A:X, {place: model}]\n",
        "channel_faults: {A:X: stuck}\n",
        "channel_faults:\n",
    ],
)
def test_a_scenario_that_selects_by_no_model_is_done(tmp_path: Path, text: str) -> None:
    assert _left(SELECTIONS, tmp_path, text) == []


@pytest.mark.parametrize("name", [SERVERS, SELECTIONS])
def test_the_finished_examples_hold_selections_the_build_takes(name: str) -> None:
    done = FACILITY_ENTRIES / name / "example" / "done" / "before" / "simulation" / "scenarios"
    selections = []
    for path in done.glob("*.yaml"):
        scenario = yaml.safe_load(path.read_text(encoding="utf-8"))
        still = scenario.get("still") or []
        lists = [
            still if isinstance(still, list) else [],
            *(scenario.get("channel_faults") or {}).values(),
        ]
        selections += [item for listed in lists for item in listed if isinstance(item, dict)]
    assert selections
    assert [selection_refusal(item) for item in selections] == [None] * len(selections)


# -- the start set --------------------------------------------------------------


@pytest.mark.parametrize("value", ["true", "True", "yes", "on"])
def test_a_marked_scenario_is_listed_in_the_profile_before_the_mark_goes(
    tmp_path: Path, value: str
) -> None:
    [left] = _left(START, tmp_path, f"start: {value}\n")
    assert left.index("list `warm` under `simulation.default_scenarios`") < left.index("delete")


@pytest.mark.parametrize("value", ["false", "no", "", "'true'"])
def test_a_mark_that_starts_nothing_is_only_deleted(tmp_path: Path, value: str) -> None:
    [left] = _left(START, tmp_path, f"start: {value}\n")
    assert left.endswith("does not put the scenario in the start set; delete it")
