"""Minimal synthetic ``facility`` trees for the facility build's tests.

The trees ship with the application SDK's test support,
:mod:`osprey.apps.sdk.testing`; this module names them where OSPREY's own tests
import them.
"""

from collections.abc import Mapping
from typing import Any

from osprey.apps.sdk.testing import (
    BPM,
    LINE_TWISS,
    QUAD,
    READING,
    SETTING,
    Deck,
    deck_tree,
    line_deck,
    model,
    plain_tree,
    sr_deck,
    write_tree,
)


def wiring_record(tree: Mapping[str, Any], name: str, address: str) -> dict[str, Any]:
    """The wiring record of model ``name`` that names ``address`` under ``inputs`` or ``reads``."""
    return next(
        record
        for record in model(tree, name)["wiring"]
        if any(
            entry["address"] == address
            for side in ("inputs", "reads")
            for entry in record.get(side, ())
        )
    )


def wiring_entry(tree: Mapping[str, Any], name: str, address: str) -> dict[str, Any]:
    """The entry of ``address`` under the ``inputs`` or ``reads`` of its wiring record."""
    record = wiring_record(tree, name, address)
    return next(
        entry
        for side in ("inputs", "reads")
        for entry in record.get(side, ())
        if entry["address"] == address
    )


def unwired(wiring: list[dict[str, Any]], *addresses: str) -> list[dict[str, Any]]:
    """``wiring`` without the channels ``addresses`` name.

    Each is dropped from the ``inputs`` or ``reads`` of its record; a record
    left with no channel is dropped whole. A name ending in ``*`` drops every
    address that starts with the rest.
    """

    def named(address: str) -> bool:
        return any(
            address.startswith(name[:-1]) if name.endswith("*") else address == name
            for name in addresses
        )

    kept: list[dict[str, Any]] = []
    for record in wiring:
        left = dict(record)
        for side in ("inputs", "reads"):
            if side in left:
                left[side] = [entry for entry in left[side] if not named(str(entry["address"]))]
                if not left[side]:
                    del left[side]
        if "inputs" in left or "reads" in left:
            kept.append(left)
    return kept


__all__ = [
    "BPM",
    "LINE_TWISS",
    "QUAD",
    "READING",
    "SETTING",
    "Deck",
    "deck_tree",
    "line_deck",
    "model",
    "plain_tree",
    "sr_deck",
    "unwired",
    "wiring_entry",
    "wiring_record",
    "write_tree",
]
