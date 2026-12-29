"""The entry that states what a scenario silences or stills by address.

It decides per server and per selection, from the source files alone: no build,
no engine and no profile. So a server of a model the deployment does not
simulate moves like any other, a selection by ``engine_role`` or ``plane`` stays
for a person, and an undecided one does not keep the decided ones of its file.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors.simulation.state import scenario_targets, validate_composition
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from osprey_facility.records import FacilityRecords
from osprey_facility.scenario_channels import channel_fault_stops, channel_faults
from osprey_facility.simulated import resolved_still
from osprey_facility_tests._entry_trees import (
    BROKEN,
    break_file,
    text_after,
    write_file,
    write_files,
)

ENTRY = FACILITY_ENTRIES / "013-scenario-servers-and-selections"
SCENARIO = "simulation/scenarios/warm.yaml"

#: A ring and a transfer line in the wiring form of 2026.11, and channels no model wires.
TREE = {
    "records/places.yaml": """\
- {id: LINE}
- {id: SR, span: {model: SR, from_marker: M1}}
- {id: SR/S1, span: {model: SR, from_marker: M1, to_marker: M2}}
- {id: SR/S1/GIRDER}
""",
    "records/devices.yaml": """\
- {id: SR/QF, place: SR}
- {id: SR/BPM1, place: SR/S1/GIRDER}
- {id: SR/RACK, model: SR, place: SR/S1/GIRDER}
- {id: LINE/Q1, place: LINE}
- {id: LINE/Q2}
""",
    "records/groups.yaml": "- {id: SR/ALL, members: [SR/QF]}\n",
    "records/channels.yaml": """\
- {id: QF:SP, role: setpoint, signal: current, on: {device: SR/QF}}
- {id: QF:SP2, role: setpoint, signal: current, on: {device: SR/QF}}
- {id: QF:ON, value_type: bool, on: {device: SR/QF}}
- {id: BPM1:X, signal: position, on: {device: SR/BPM1}}
- {id: RACK:T, signal: temperature, on: {device: SR/RACK}}
- {id: LQ:SP, role: setpoint, on: {device: LINE/Q1}}
- {id: LQ2:SP, role: setpoint, on: {device: LINE/Q2}}
- {id: ROOM:T}
- {id: ROOM:P, on: {place: SR}}
""",
    "simulation/models.yaml": """\
- name: SR
  engine: pyat
  deck: sr.json
  wiring:
  - {address: QF:SP, also: [QF:SP2], element: QF, engine: {attribute: PolynomB}}
  - {address: BPM1:X, element: BPM1, engine: {axis: x}}
- name: LINE
  engine: pyat
  deck: line.json
  wiring:
  - {address: LQ:SP, element: Q1, engine: {attribute: PolynomB}}
  - {address: LQ2:SP, element: Q2, engine: {attribute: PolynomB}}
- {name: gun, engine: beamline}
""",
}
RING = ["BPM1:X", "QF:SP", "QF:SP2"]
UNWIRED = ["QF:ON", "RACK:T", "ROOM:P", "ROOM:T"]

plan: Callable[[Path], dict] = load_entry_function(ENTRY / "step.py", "plan")
GUIDED = {
    name: load_entry_function(FACILITY_ENTRIES / name / "check.py", "remaining")
    for name in (
        "014-stopped-servers",
        "015-scenario-selection-place-or-group",
        "016-scenario-start-set",
    )
}


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "facility"
    write_files(root, TREE)
    return root


def _after(root: Path, text: str) -> str:
    """The scenario *text* after the step, which then has no more work on it."""
    return text_after(plan, root, SCENARIO, text)


def _stated(root: Path, text: str) -> Any:
    return yaml.safe_load(_after(root, text))


def _left(root: Path) -> list[str]:
    return [sentence for remaining in GUIDED.values() for sentence in remaining(root)]


def test_the_entry_examples_hold() -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.slug == "scenario-servers-and-selections"]
    assert (entry.format, entry.kind) == (13, "automatic")
    assert verify_examples(entry) == []


# -- servers --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("servers", "channels"),
    [
        ("[sim-SR]", RING),
        ("[sim-LINE]", ["LQ2:SP", "LQ:SP"]),
        ("[sim-texture]", UNWIRED),
        ("[sim-SR, sim-LINE, sim-SR]", [*RING, "LQ2:SP", "LQ:SP"]),
    ],
)
def test_a_stopped_server_becomes_the_channels_it_served(
    tree: Path, servers: str, channels: list[str]
) -> None:
    after = _stated(tree, f"stopped_servers: {servers}\n")
    assert after == {"channel_faults": {"unreachable": channels}}
    assert _left(tree) == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(
            "stopped_servers: [sim-LINE]  # the line\nkey: 1\n",
            "channel_faults:\n  unreachable:\n    # the line\n    - LQ2:SP\n    - LQ:SP\nkey: 1\n",
            id="flow",
        ),
        pytest.param(
            "# Above.\nstopped_servers:  # stops\n  # why\n  - sim-LINE  # the line\n  # Below.\n",
            "# Above.\nchannel_faults:\n  unreachable:\n    # stops\n    # why\n    # the line\n"
            "    # Below.\n    - LQ2:SP\n    - LQ:SP\n",
            id="comments",
        ),
        pytest.param(
            "channel_faults:\n  stuck:\n    - QF:SP  # its driver\n    - QF:SP2\n"
            "  frozen:\n    - BPM1:X\nstopped_servers: [sim-LINE]\n",
            "channel_faults:\n  stuck:\n    - QF:SP  # its driver\n    - QF:SP2\n"
            "  frozen:\n    - BPM1:X\n  unreachable:\n    - LQ2:SP\n    - LQ:SP\n",
            id="beside-other-words",
        ),
        pytest.param(
            "stopped_servers: [sim-LINE]\nchannel_faults:\n    unreachable:\n"
            "    - LQ:SP  # first\n    # below\nkey: 1\n",
            "channel_faults:\n    unreachable:\n    - LQ:SP  # first\n    # below\n"
            "    - LQ2:SP\nkey: 1\n",
            id="on-the-same-word",
        ),
        pytest.param(
            "channel_faults: {stuck: [QF:SP], unreachable: [LQ:SP, {group: SR/ALL}]}  # c\n"
            "stopped_servers: [sim-LINE]\n",
            "channel_faults:\n  stuck: [QF:SP]\n  unreachable:\n    - LQ:SP\n"
            "    - {group: SR/ALL}  # c\n    - LQ2:SP\n",
            id="on-a-flow-list",
        ),
        pytest.param(
            "channel_faults: {unreachable: }\nstopped_servers: [sim-LINE]\n",
            "channel_faults:\n  unreachable:\n    - LQ2:SP\n    - LQ:SP\n",
            id="on-a-word-without-a-list",
        ),
        pytest.param(
            "channel_faults:\nstopped_servers: [sim-LINE]\n",
            "channel_faults:\n  unreachable:\n    - LQ2:SP\n    - LQ:SP\n",
            id="on-an-empty-block",
        ),
        pytest.param(
            "channel_faults: {unreachable: [LQ:SP, LQ2:SP]}\nstopped_servers: [sim-LINE]  # c\n",
            "channel_faults: {unreachable: [LQ:SP, LQ2:SP]}\n# c\n",
            id="all-listed-already",
        ),
        pytest.param(
            "stopped_servers:\n- sim-GUN  # gone\n- sim-LINE  # the line\n- sim-gun\nkey: 1\n",
            "stopped_servers:\n- sim-GUN  # gone\n- sim-gun\nchannel_faults:\n  unreachable:\n"
            "    # the line\n    - LQ2:SP\n    - LQ:SP\nkey: 1\n",
            id="between-servers-that-stay",
        ),
        pytest.param("stopped_servers: []  # none\nkey: 1\n", "# none\nkey: 1\n", id="no-server"),
        pytest.param("key: 1\nstopped_servers:\n", "key: 1\n", id="no-list"),
        pytest.param(
            "stopped_servers:\r\n- sim-LINE\r\nkey: 1",
            "channel_faults:\r\n  unreachable:\r\n    - LQ2:SP\r\n    - LQ:SP\r\nkey: 1",
            id="crlf-and-no-final-newline",
        ),
    ],
)
def test_the_step_rewrites_a_stopped_server(tree: Path, before: str, after: str) -> None:
    assert _after(tree, before) == after


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("stopped_servers: [sim-BOOSTER]\n", id="no-such-model"),
        pytest.param("stopped_servers: [LINE]\n", id="no-server-name"),
        pytest.param("stopped_servers: [sim-gun]\n", id="serves-no-channel"),
        pytest.param("stopped_servers: [7]\n", id="not-text"),
        pytest.param("stopped_servers: sim-SR\n", id="not-a-list"),
        pytest.param(
            "channel_faults: {stuck: [QF:SP]}\nstopped_servers: [sim-SR]\n", id="another-word"
        ),
        pytest.param(
            "channel_faults: {disconnected: [QF:SP2]}\nstopped_servers: [sim-SR]\n",
            id="another-word-on-a-further-address",
        ),
        pytest.param(
            "channel_faults: {frozen: [{group: SR/ALL}]}\nstopped_servers: [sim-LINE]\n",
            id="beside-a-selection-under-another-word",
        ),
        pytest.param("channel_faults: 3\nstopped_servers: [sim-SR]\n", id="faults-not-a-mapping"),
        pytest.param(
            "channel_faults: {unreachable: LQ:SP}\nstopped_servers: [sim-SR]\n",
            id="a-word-without-a-list",
        ),
        pytest.param("stopped_servers: &s [sim-SR]\nkey: *s\n", id="anchor"),
        pytest.param("{stopped_servers: [sim-SR]}\n", id="file-in-flow-style"),
        pytest.param("x: &x {stopped_servers: [sim-SR]}\n<<: *x\n", id="merged-in"),
    ],
)
def test_a_server_the_step_leaves_is_named(tree: Path, text: str) -> None:
    assert _after(tree, text) == text
    [left] = GUIDED["014-stopped-servers"](tree)
    assert left.startswith(f"`{SCENARIO}` line ") and "`stopped_servers` names" in left


# -- selections -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("selection", "readings"),
    [
        # The rack no element of which is wired states its model; a bool never moves.
        ("{model: SR}", ["BPM1:X", "QF:SP", "QF:SP2", "RACK:T"]),
        ("{model: SR, signal: current}", ["QF:SP", "QF:SP2"]),
        ("{model: SR, group: SR/ALL}", ["QF:SP", "QF:SP2"]),
        ("{model: SR, place: SR, plane: }", ["BPM1:X", "QF:SP", "QF:SP2", "RACK:T"]),
        ("{model: SR, place: SR/S1, signal: position}", ["BPM1:X"]),
        ("{model: SR, place: SR/S1/GIRDER}", ["BPM1:X", "RACK:T"]),
        ("{model: LINE}", ["LQ2:SP", "LQ:SP"]),
    ],
)
def test_a_selection_by_model_becomes_its_readings(
    tree: Path, selection: str, readings: list[str]
) -> None:
    assert _stated(tree, f"still: [{selection}]\n") == {"still": readings}
    assert _left(tree) == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(
            "still:\n# The line.\n- {model: LINE}  # all\n- ROOM:T  # room\n- LQ:SP\nkey: 1\n",
            "still:\n# The line.\n# all\n- LQ2:SP\n- ROOM:T  # room\n- LQ:SP\nkey: 1\n",
            id="between-addresses",
        ),
        pytest.param(
            "still:\n    - model: SR\n      # one\n      signal: position\n    - place: SR\n"
            "      signal: temperature\n",
            "still:\n    # one\n    - BPM1:X\n    - place: SR\n      signal: temperature\n",
            id="over-lines",
        ),
        pytest.param(
            "still: [{model: LINE}, {place: SR,  # ring\n  signal: t}, {model: SR, plane: x}]\n",
            "still:\n  - LQ2:SP\n  - LQ:SP\n  - {place: SR,  # ring\n    signal: t}\n"
            "  - {model: SR, plane: x}\n",
            id="flow-with-a-remainder",
        ),
        pytest.param(
            "still: [{model: LINE}, {model: LINE, signal: }]  # twice\n",
            "still:\n  - LQ2:SP\n  - LQ:SP\n  # twice\n",
            id="listed-already",
        ),
    ],
)
def test_the_step_rewrites_a_selection(tree: Path, before: str, after: str) -> None:
    assert _after(tree, before) == after


@pytest.mark.parametrize(
    "selection",
    [
        pytest.param("{model: SR, engine_role: monitor}", id="engine-role"),
        pytest.param("{model: SR, plane: x}", id="plane"),
        pytest.param("{model: SR, place: SR/S1}", id="a-span-may-hold-the-device"),
        pytest.param("{model: LINE, place: LINE}", id="a-device-that-states-no-place"),
        pytest.param("{model: LINE, place: SR}", id="a-device-that-may-lie-elsewhere"),
        pytest.param("{model: SR, signal: nothing}", id="selects-nothing"),
        pytest.param("{model: gun}", id="a-model-without-channels"),
        pytest.param("{model: BOOSTER}", id="no-such-model"),
        pytest.param("{model: SR, group: SR/NONE}", id="no-such-group"),
        pytest.param("{model: SR, place: SR/S9}", id="no-such-place"),
        pytest.param("{model: SR, device: SR/QF}", id="unknown-key"),
        pytest.param("{model: [SR]}", id="not-text"),
        pytest.param("&s {model: SR}", id="anchor"),
    ],
)
def test_a_selection_the_step_leaves_is_named(tree: Path, selection: str) -> None:
    text = f"description: A.\nstill:\n- {selection}\n"
    assert _after(tree, text) == text
    [left] = GUIDED["015-scenario-selection-place-or-group"](tree)
    assert left.startswith(f"`{SCENARIO}` line 3: a selection under `still` names model")


def test_a_selection_by_model_under_a_fault_word_is_left(tree: Path) -> None:
    text = "channel_faults: {stuck: [{model: SR}]}\n"
    assert _after(tree, text) == text
    assert len(_left(tree)) == 1


@pytest.mark.parametrize("still", ["all", "[ROOM:T, {place: SR}]", "{model: SR}", "[{model: }]"])
def test_a_still_that_selects_by_no_model_is_not_touched(tree: Path, still: str) -> None:
    assert _after(tree, f"still: {still}\n") == f"still: {still}\n"


# -- the mark -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("start: false\ndescription: Off.\n", "description: Off.\n"),
        ("a: 1\n# Above.\nstart: False  # by hand\nb: 2\n", "a: 1\n# Above.\n# by hand\nb: 2\n"),
        ("# Alone.\nstart: false\n", "# Alone.\n"),
        ("a: 1\r\nstart:\r\n  FALSE", "a: 1"),
    ],
)
def test_a_mark_that_starts_nothing_goes(tree: Path, before: str, after: str) -> None:
    assert _after(tree, before).rstrip() == after.rstrip()
    assert _left(tree) == []


@pytest.mark.parametrize("value", ["true", "no", "off", "'false'", "", "0"])
def test_any_other_mark_is_left_to_a_person(tree: Path, value: str) -> None:
    text = f"start: {value}\n"
    assert _after(tree, text) == text
    [left] = GUIDED["016-scenario-start-set"](tree)
    assert "`start`" in left


# -- each on its own ------------------------------------------------------------


def test_what_is_undecided_does_not_keep_the_rest(tree: Path) -> None:
    after = _stated(
        tree,
        "start: false\nstill: &s [{model: LINE}]\nstopped_servers: [sim-SR, sim-GUN]\n",
    )
    assert after == {
        "still": [{"model": "LINE"}],
        "stopped_servers": ["sim-GUN"],
        "channel_faults": {"unreachable": RING},
    }
    assert len(_left(tree)) == 2


def test_an_address_yaml_reads_as_another_value_is_quoted(tree: Path) -> None:
    channels = "- {id: 'null'}\n- {id: 'A: B'}\n- {id: \"it's\"}\n"
    write_file(tree, "records/channels.yaml", channels)
    after = _after(tree, "stopped_servers: [sim-texture]\n")
    assert after == ("channel_faults:\n  unreachable:\n    - 'A: B'\n    - 'it''s'\n    - 'null'\n")


def test_bytes_outside_the_lists_stay(tree: Path) -> None:
    head = "description: 'It is  # not a comment,\n  folded.'\ntext: |\n  # kept\n   as is\n\n"
    tail = "\n# Below.\nlogbook:\n- {a:   1}\n"
    after = _after(tree, f"{head}still:\n- {{model: LINE}}\n{tail}")
    assert after == f"{head}still:\n- LQ2:SP\n- LQ:SP\n{tail}"


# -- the files it reads ---------------------------------------------------------


@pytest.mark.parametrize("through", ["file", "directory"])
def test_a_linked_scenario_is_never_rewritten_through_the_link(tree: Path, through: str) -> None:
    elsewhere = write_file(tree.parent, "elsewhere/warm.yaml", "start: false\n")
    link = tree / SCENARIO if through == "file" else (tree / SCENARIO).parent
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(elsewhere if through == "file" else elsewhere.parent)
    assert plan(tree) == {}


def test_a_scenario_of_another_repository_is_left(tree: Path) -> None:
    write_file(tree, "simulation/.git", "gitdir: elsewhere\n")
    write_file(tree, SCENARIO, "start: false\n")
    assert plan(tree) == {}


def test_a_link_to_nowhere_does_not_stop_the_step(tree: Path) -> None:
    write_file(tree, SCENARIO, "stopped_servers: [sim-SR]\n")
    (tree / "simulation/scenarios/.#warm.yaml").symlink_to("someone@host.1234")
    (tree / "records/.#devices.yaml").symlink_to("someone@host.1234")
    assert list(plan(tree)) == [SCENARIO]


@pytest.mark.parametrize(
    "text",
    ["", "- {}\n", "word\n", "{unclosed\n", "x: &x [*x]\nstill: [{model: SR}]\n", "still:\n"],
)
def test_a_file_that_holds_nothing_to_rewrite_is_left(tree: Path, text: str) -> None:
    assert _after(tree, text) == text


@pytest.mark.parametrize("fault", BROKEN)
@pytest.mark.parametrize(
    "rel",
    [
        "records/channels.yaml",
        "records/groups.yaml",
        "imported/mml/models.yaml",
        "provenance/fixes.yaml",
    ],
)
def test_only_the_mark_goes_while_a_facility_file_cannot_be_read(
    tree: Path, rel: str, fault: str
) -> None:
    break_file(tree, rel, fault)
    kept = "stopped_servers: [sim-SR]\nstill: [{model: SR}]\n"
    assert _after(tree, f"{kept}start: false\n") == kept
    left = _left(tree)
    assert len([line for line in left if line.startswith(f"`{SCENARIO}` line ")]) == 2
    # Both checks that list what is left say which file kept the step from it.
    assert len([line for line in left if line.startswith(f"`{rel}` cannot be read")]) == 2


@pytest.mark.parametrize("fault", ["dangling-link", "directory", "wrong-shape"])
def test_a_texture_server_stays_while_the_models_cannot_be_read(tree: Path, fault: str) -> None:
    """Read as a facility without models, it would silence every channel."""
    break_file(tree, "simulation/models.yaml", fault)
    kept = "stopped_servers: [sim-texture]\n"
    assert _after(tree, kept) == kept
    [server, unread] = _left(tree)
    assert server.startswith(f"`{SCENARIO}` line 1: ")
    assert unread.startswith("`simulation/models.yaml` cannot be read")


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        ("imported/mml/models.yaml", "- {name: BR, wiring: {address: 'ROOM:T'}}\n"),
        ("imported/mml/models.yaml", "- {name: BR, wiring: ['ROOM:T']}\n"),
        ("imported/mml/models.yaml", "- {name: BR, wiring: [{address: B, also: 'ROOM:T'}]}\n"),
        ("imported/mml/models.yaml", "- {name: BR, wiring: [{sum: {address: 'ROOM:T'}}]}\n"),
        ("imported/mml/models.yaml", "- {name: [BR], wiring: [{address: 'ROOM:T'}]}\n"),
        ("imported/mml/groups.yaml", "- {id: SR/ALL, members: SR/BPM1}\n"),
        ("provenance/fixes.yaml", "fixes: {op: drop, kind: channel, id: 'ROOM:T'}\n"),
        ("provenance/fixes.yaml", "fixes: [{op: drop, kind: [channel], id: 'ROOM:T'}]\n"),
    ],
)
def test_a_value_of_the_wrong_shape_leaves_the_server(tree: Path, rel: str, text: str) -> None:
    write_file(tree, rel, text)
    kept = "stopped_servers: [sim-texture]\n"
    assert _after(tree, kept) == kept
    [server, unread] = _left(tree)
    assert server.startswith(f"`{SCENARIO}` line 1: ")
    assert unread.startswith(f"`{rel}` cannot be read")


def test_imported_layers_add_to_the_records(tree: Path) -> None:
    write_file(tree, "imported/mml/channels.yaml", "- {id: QF:RB, on: {device: SR/QF}}\n")
    write_file(tree, "imported/mml/groups.yaml", "- {id: SR/ALL, members: [SR/BPM1]}\n")
    write_file(
        tree,
        "imported/mml/models.yaml",
        "- {name: SR, wiring: [{address: QF:RB, element: QF, engine: {attribute: PolynomB}}]}\n",
    )
    after = _stated(tree, "still: [{model: SR, group: SR/ALL}]\nstopped_servers: [sim-SR]\n")
    assert after["still"] == ["BPM1:X", "QF:RB", "QF:SP", "QF:SP2"]
    assert after["channel_faults"]["unreachable"] == sorted([*RING, "QF:RB"])


@pytest.mark.parametrize(
    ("fix", "ring", "still"),
    [
        ("{op: drop, kind: wiring, id: 'SR/BPM1:X'}", ["QF:SP", "QF:SP2"], ["QF:SP", "QF:SP2"]),
        ("{op: drop, kind: channel, id: 'BPM1:X'}", ["QF:SP", "QF:SP2"], ["QF:SP", "QF:SP2"]),
        (
            "{op: add, kind: wiring, id: 'SR/ROOM:P', record: {address: 'ROOM:P'}}",
            [*RING, "ROOM:P"],
            ["QF:SP", "QF:SP2"],
        ),
        (
            "{op: set, kind: group, id: SR/ALL, fields: {members: [SR/BPM1]}}",
            RING,
            ["BPM1:X"],
        ),
        ("{op: drop, kind: group, id: SR/ALL}", RING, None),
        ("{op: set, kind: channel, id: 'QF:SP2', fields: {value_type: int}}", RING, ["QF:SP"]),
        ("{op: set, kind: wiring, id: SR/SR/QF/PolynomB, fields: {}}", None, None),
    ],
)
def test_the_fixes_are_applied_first(
    tree: Path, fix: str, ring: list[str] | None, still: list[str] | None
) -> None:
    write_file(tree, "provenance/fixes.yaml", f"fixes:\n- {fix}\n")
    before = {"stopped_servers": ["sim-SR"], "still": [{"model": "SR", "group": "SR/ALL"}]}
    after = _stated(tree, yaml.safe_dump(before))
    assert after.get("channel_faults", {}).get("unreachable") == ring
    assert after["still"] == (before["still"] if still is None else still)


# -- what it means --------------------------------------------------------------


def _records() -> FacilityRecords:
    """The tree as the build's read model holds it, a wired device's model filled in."""
    # The base loader reads every scalar as text, so ``on`` stays a word.
    held = {name: yaml.load(text, Loader=yaml.BaseLoader) for name, text in TREE.items()}
    models = [
        {**model, "wiring": [{"reads": [record]} for record in model.get("wiring", [])]}
        for model in held["simulation/models.yaml"]
    ]
    devices = [
        {"model": device["id"].partition("/")[0], **device}
        for device in held["records/devices.yaml"]
    ]
    kinds = {kind: held[f"records/{kind}.yaml"] for kind in ("channels", "groups", "places")}
    return FacilityRecords({**kinds, "devices": devices, "models": models})


@pytest.mark.parametrize("model", ["SR", "LINE"])
def test_a_silenced_model_is_what_its_server_served(tree: Path, model: str) -> None:
    records = _records()
    after = {"name": "warm", **_stated(tree, f"stopped_servers: [sim-{model}]\n")}
    assert channel_fault_stops(records, after) == []
    served = {a for a in records.ids("channel") if records.wiring_model(a) == model}
    assert served and channel_faults(records, after) == dict.fromkeys(served, "unreachable")


@pytest.mark.parametrize(
    "still",
    [
        "[{model: SR}]",
        "[{model: LINE}, {model: SR, signal: temperature}]",
        "[ROOM:T, {model: SR, group: SR/ALL}]",
        "[{model: SR, place: SR/S1/GIRDER}, {model: SR, signal: current}]",
    ],
)
def test_the_addresses_still_the_readings_the_selection_did(tree: Path, still: str) -> None:
    records = _records()
    old = {"name": "warm", "still": yaml.safe_load(still)}
    after = {"name": "warm", **_stated(tree, f"still: {still}\n")}
    assert all(isinstance(entry, str) for entry in after["still"])
    assert resolved_still(records, after) == resolved_still(records, old)


def test_the_note_names_what_can_differ_in_the_simulator(tree: Path) -> None:
    """A silenced channel is held whole, so it meets a value another scenario sets on it."""
    after = _stated(tree, "stopped_servers: [sim-LINE]\n")
    held = dict.fromkeys(after["channel_faults"]["unreachable"], "unreachable")
    writes = {
        "silent": scenario_targets({"channel_faults": held}),
        "set": scenario_targets({"overrides": {"LQ:SP": 0.5}}),
    }
    assert [c.target for c in validate_composition(writes, ["silent", "set"])] == ["LQ:SP"]

    [entry] = [e for e in load_ledger(FACILITY_ENTRIES, "facility")[0] if e.path == ENTRY]
    assert "may now be refused together" in " ".join(entry.note.split())
    assert "does not simulate" in " ".join(entry.note.split())
    assert "status and health addresses answer again" in " ".join(entry.note.split())


def test_the_note_names_the_channels_a_stopped_texture_server_no_longer_silences(
    tree: Path,
) -> None:
    """The step reads no profile, so a model left out of ``simulation.models`` keeps its channels."""
    after = _stated(tree, "stopped_servers: [sim-texture]\n")
    assert "LQ:SP" not in after["channel_faults"]["unreachable"]

    [entry] = [e for e in load_ledger(FACILITY_ENTRIES, "facility")[0] if e.path == ENTRY]
    assert "Four things can differ" in " ".join(entry.note.split())
    assert "left out of `simulation.models`" in " ".join(entry.note.split())
