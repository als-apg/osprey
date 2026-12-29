"""The panel builder's write rule, held against CANOPY's own.

The panel builder (``panel_builder_app.proposal``) restates CANOPY's rule for
what a screen writes with the standard library, because it runs where CANOPY is
not installed. These cases read the real ``canopy_mcp.channels`` and hold the
two equal, so a widget type CANOPY starts counting as a writer, or a channel key
it starts reading, fails here instead of going missing from a proposal's list
of writes.
"""

from __future__ import annotations

import json

import pytest
from canopy_mcp import channels, library_screens
from canopy_mcp.store import DraftStore
from panel_builder_app import proposal


def test_the_write_capable_types_are_canopys() -> None:
    assert proposal.WRITE_CAPABLE_TYPES == channels.WRITE_CAPABLE_TYPES


def test_the_channel_key_is_canopys() -> None:
    assert proposal.CHANNEL_KEY.pattern == channels.CHANNEL_KEY.pattern


def test_the_props_never_read_for_channels_are_canopys() -> None:
    assert proposal.SKIPPED_PROPS == channels.SKIPPED_PROPS


def test_the_keys_only_read_are_canopys() -> None:
    assert proposal.READ_ONLY_CHANNEL_KEYS == channels.READ_ONLY_CHANNEL_KEYS


def test_the_widgets_that_write_by_their_props_are_canopys() -> None:
    canopys = {kind: (w.written, w.switches) for kind, w in channels.PROPS_WRITERS.items()}
    assert {k: (w.written, w.switches) for k, w in proposal.PROPS_WRITERS.items()} == canopys


@pytest.mark.parametrize(
    "props",
    [
        {},
        {"editable": True},
        {"editable": False},
        {"roiWriteType": "none"},
        {"roiWriteType": "xy"},
        {"roiWriteType": "xy", "simpleView": True},
        {"roiWriteType": "xy", "simpleView": False},
    ],
    ids=str,
)
@pytest.mark.parametrize("kind", sorted(channels.PROPS_WRITERS))
def test_their_props_are_judged_as_canopy_judges_them(kind, props) -> None:
    assert proposal.PROPS_WRITERS[kind].writes(props) == channels.PROPS_WRITERS[kind].writes(props)


def test_the_actions_that_write_are_canopys() -> None:
    assert proposal.WRITING_ACTIONS == channels.WRITING_ACTIONS


def test_the_props_a_rule_must_not_retarget_are_canopys() -> None:
    assert proposal.RULE_REF_PROPS == library_screens.RULE_REF_PROPS


def screen(*nodes) -> dict:
    root = {"id": "root", "type": "absolute-canvas", "props": {}, "children": list(nodes)}
    return {
        "schemaVersion": "1.0",
        "kind": "screen",
        "id": "top",
        "metadata": {
            "title": "Top",
            "source": {"type": "hand-authored"},
            "size": {"width": 10, "height": 10},
        },
        "macros": [],
        "root": root,
    }


TARGETS = {"pvName": "SR:A", "pvs": ["SR:B", " ", 3, "SR:C"], "scope": "orbit", "plan": "orm"}


@pytest.mark.parametrize("targets", [TARGETS, {key: [name] for key, name in TARGETS.items()}, {}])
@pytest.mark.parametrize("node_type", ["regular-button", "embedded-display"])
@pytest.mark.parametrize(
    "action_type",
    [
        *channels.WRITING_ACTIONS,
        " queue_plan ",
        "${KIND}",
        "$(KIND)",
        "x${KIND}",
        "open_url",
        "",
        3,
    ],
)
def test_what_an_action_writes_is_what_canopy_lists(
    tmp_path, action_type, node_type, targets
) -> None:
    action = {"type": action_type, **targets}
    doc = screen({"id": "n", "type": node_type, "props": {"actions": [action]}})
    path = tmp_path / "screens" / "s" / "top.screen.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    canopys = library_screens.list_screen_write_bindings(DraftStore(tmp_path), "s/top")
    ours = proposal.find_writes(doc)[0]
    assert [(w.node, w.kind, w.target) for w in ours] == [
        (row["nodeId"], row["kind"], row["pvAsWritten"]) for row in canopys
    ]


@pytest.mark.parametrize("node_type", ["pv-label", "pv-slider", "embedded-display", "image"])
@pytest.mark.parametrize(
    "target",
    [
        "pv",
        "channels[0]",
        " pvName ",
        "actions[0].pvName",
        "file",
        "macros.P",
        "src",
        "onImage",
        "style.pv",
        "style.color",
        "visible",
        "",
        None,
    ],
)
def test_the_rules_counted_are_the_ones_canopy_refuses(node_type, target) -> None:
    rule = {"targetProperty": target}
    doc = screen(
        {"id": "a", "type": node_type, "props": {"rules": [rule]}, "rules": [rule, rule]},
        {"id": "b", "type": node_type, "rules": [rule]},
    )
    assert proposal.find_writes(doc)[2] == len(list(library_screens.retargeting_rules(doc)))
