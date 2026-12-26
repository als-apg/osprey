"""The panel builder's write rule, held against CANOPY's own.

The panel builder (``panel_builder_app.proposal``) restates CANOPY's rule for
what a screen writes with the standard library, because it runs where CANOPY is
not installed. These cases read the real ``canopy_mcp.channels`` and hold the
two equal, so a widget type CANOPY starts counting as a writer, or a channel key
it starts reading, fails here instead of going missing from a proposal's list
of writes.
"""

from __future__ import annotations

import pytest
from canopy_mcp import channels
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
