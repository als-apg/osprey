"""Entry metadata in agent replies: record digests without the lists that name channels."""

from __future__ import annotations

import copy
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from osprey.mcp_server.ariel.server import without_channel_names
from osprey.mcp_server.ariel.tools.sql_query import sql_query
from osprey.services.ariel_search.screen_record import digest, parse_record
from tests.mcp_server.ariel.conftest import get_tool_fn, patch_ariel_service
from tests.services.ariel_search.test_screen_record import (
    TOOL_RECORD_NAMES,
    _bytes,
    _channel,
    _record,
    _tool_record,
    _widget,
)


def _digest(record: dict[str, Any], n: int = 1) -> dict[str, Any]:
    parsed = parse_record(_bytes(record))
    assert parsed is not None
    return digest(parsed, n=n, attachment="att-1")


def _shown(*digests: dict[str, Any]) -> list[dict[str, Any]]:
    return without_channel_names({"logbook": "Operations", "screen_records": list(digests)})[
        "screen_records"
    ]


def test_a_screen_digest_loses_its_channels_only():
    whole = _digest(_record(_widget("w", _channel("SR:A"))))

    (shown,) = _shown(whole)

    assert shown == {key: value for key, value in whole.items() if key != "channels"}


@pytest.mark.parametrize("name", TOOL_RECORD_NAMES)
def test_a_tool_digest_counts_its_curves(name):
    whole = _digest(_tool_record(name))

    (shown,) = _shown(whole)

    curves = whole.pop("curves")
    del whole["channels"]
    assert shown == whole | {"curve_count": len(curves)}


def test_an_entry_with_a_screen_and_a_tool_names_no_channel_of_either():
    screen = _digest(_record(_widget("w", _channel("SR:A"))))
    tool = _digest(_tool_record("waveform-from-record"), n=2)

    shown = _shown(screen, tool)

    assert [("curve_count" in digest, digest["n"]) for digest in shown] == [(False, 1), (True, 2)]
    text = json.dumps(shown)
    assert not [name for name in screen["channels"] + tool["channels"] if name in text]


def test_the_stored_metadata_is_untouched():
    metadata = {"screen_records": [_digest(_tool_record())]}
    stored = copy.deepcopy(metadata)

    without_channel_names(metadata)

    assert metadata == stored


@pytest.mark.parametrize("metadata", [None, {}, {"logbook": "Operations"}, {"screen_records": 3}])
def test_metadata_without_records_is_returned_as_it_is(metadata):
    assert without_channel_names(metadata) is metadata


async def test_sql_query_shows_no_channel_name_of_a_tool_record(ariel_registry):
    ariel_registry(
        database={
            "uri": "postgresql://ariel@localhost/test",
            "readonly_uri": "postgresql://ariel_ro@localhost/test",
        }
    )
    tool = _digest(_tool_record("waveform-from-record"))
    rows = [{"metadata": {"screen_records": [tool]}}]
    with (
        patch_ariel_service(AsyncMock()),
        patch(
            "osprey.mcp_server.ariel.tools.sql_query.execute_sql_query",
            new=AsyncMock(return_value=rows),
        ),
    ):
        result = await get_tool_fn(sql_query)(sql="SELECT metadata FROM enhanced_entries")

    text = result if isinstance(result, str) else json.dumps(result)
    (row,) = json.loads(text)["rows"]
    assert (row["record_count"], row["channel_count"]) == (1, 1)
    assert row["metadata"]["screen_records"][0]["curve_count"] == 3
    assert not [name for name in tool["channels"] if name in text]
