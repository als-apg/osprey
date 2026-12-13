"""The panel builder's write rule, held against CANOPY's own.

The panel builder (``panel_builder_app.proposal``) restates CANOPY's rule for
what a screen writes with the standard library, because it runs where CANOPY is
not installed. These cases read the real ``canopy_mcp.channels`` and hold the
two equal, so a widget type CANOPY starts counting as a writer, or a channel key
it starts reading, fails here instead of going missing from a proposal's list
of writes.
"""

from __future__ import annotations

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
