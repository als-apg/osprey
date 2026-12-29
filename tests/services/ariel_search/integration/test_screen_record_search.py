"""Finding entries by a channel their screen or tool records list, against PostgreSQL.

Two ways lead there. The ``channel`` filter keeps the entries any of whose
records lists the exact name. A query that is such a name puts those entries
first, newest first, and the search mode's own results after them, in keyword,
semantic and hybrid search alike.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import psycopg
import pytest

from osprey.services.ariel_search.filters import (
    EntryFilter,
    FilterValidationError,
    filter_dimensions,
)
from osprey.services.ariel_search.screen_record import digest, parse_record
from tests.interfaces.ariel._routes_app import routes_app
from tests.mcp_server.conftest import get_tool_fn
from tests.services.ariel_search.conftest import skip_or_fail
from tests.services.ariel_search.fake_providers import make_fake_embedding_provider
from tests.services.ariel_search.integration._support import fresh_database, migrated_repository
from tests.services.ariel_search.test_screen_record import (
    _bytes,
    _channel,
    _record,
    _tool_record,
    _widget,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.xdist_group("docker"),
    pytest.mark.timeout(120),
]

MODEL = "nomic-embed-text"
CHANNEL = "SR01C:BPM1:X"
SOLO = "SR09S:PV91"
NEAR = [1.0, 0.0, 0.0, 0.0]
FAR = [0.0, 1.0, 0.0, 0.0]

#: (entry_id, day of March 2026, author, text, channels of each record, embedding).
ROWS: tuple[tuple[str, int, str, str, list[list[str]], list[float]], ...] = (
    ("listed-1", 1, "J. Smith", "orbit screen", [[CHANNEL, "SR01C:BPM1:Y"]], FAR),
    ("listed-2", 2, "Operator", f"saw {CHANNEL} jump", [["SR02C:Q1"], [CHANNEL]], NEAR),
    ("listed-3", 3, "Operator", "another screen", [[CHANNEL]], FAR),
    ("text-1", 4, "J. Smith", f"{CHANNEL} noisy", [], [0.9, 0.1, 0.0, 0.0]),
    ("text-2", 5, "Operator", f"replaced cable of {CHANNEL}", [], [0.8, 0.2, 0.0, 0.0]),
    ("text-3", 6, "Operator", f"{CHANNEL} fine again", [], [0.7, 0.3, 0.0, 0.0]),
    ("other-case", 7, "Operator", "vacuum burst", [[CHANNEL.lower()]], FAR),
    ("solo", 8, "Operator", SOLO, [[SOLO]], FAR),
    ("solo-near", 9, "Operator", "SR09S:PV92", [], FAR),
)
LISTED = ["listed-3", "listed-2", "listed-1"]
IN_TEXT = {"text-1", "text-2", "text-3"}


def _waveform_with_a_channel_reference() -> dict[str, Any]:
    """The Waveform example, its rolling reference replaced by that of a channel."""
    record = _tool_record("waveform")
    name = "SR01:BPM:GOLDEN:X"
    for curve in record["curves"]:
        if curve["reference"] is not None:
            curve["reference"] |= {"kind": "channel", "channel": name, "seconds": None}
    record["channels"].append({"name": name, "role": "reference", "connected": True, "units": "mm"})
    return record


def _trace_without_the_curve_of_an_input() -> dict[str, Any]:
    """The Trace example, one input of its formula no longer a curve as well."""
    record = _tool_record("trace")
    name = "SR01:DCCT:LIFETIME"
    record["curves"] = [curve for curve in record["curves"] if curve["channel"] != name]
    record["channels"].remove({"name": name, "role": "curve", "connected": True, "units": "h"})
    return record


#: Entries with tool records, newer than ``ROWS``. No text of theirs names a channel.
TOOL_ENTRIES: dict[str, list[dict[str, Any]]] = {
    "tool-waveform": [_waveform_with_a_channel_reference()],
    "tool-trace": [_trace_without_the_curve_of_an_input()],
    "tool-correlation": [_tool_record("correlation")],
    "screen-and-tool": [
        _record(_widget("freq", _channel("SR01:RF:FREQ:SP"))),
        _tool_record("waveform-from-record"),
    ],
}

#: qmd's fixed ranking: a listing entry among those that only mention the name.
QMD_RANKING = ("text-2", "listed-2", "text-3", "text-1")

MODES = pytest.mark.parametrize("mode", ["keyword", "semantic", "hybrid"])

#: For each role a tool uses a channel in: a channel of that role only, and the one
#: entry that lists it.
TOOL_CHANNELS = {
    "curve": ("SR01:BPM:ORBIT:X", "tool-waveform"),
    "input": ("SR01:DCCT:LIFETIME", "tool-trace"),
    "reference": ("SR01:BPM:GOLDEN:X", "tool-waveform"),
    "axis": ("SR01:BPM:S", "tool-waveform"),
    "trigger": ("SR01:TIMING:PULSE", "tool-correlation"),
}
ROLES = pytest.mark.parametrize("role", list(TOOL_CHANNELS))


class RankedQMDClient:
    """qmd faked at its client boundary: the same ranking for every query."""

    is_configured = True
    base_url = "http://127.0.0.1:8180"

    def is_available(self) -> bool:
        return True

    def query(self, collection: str | None, _text: str, **kwargs: Any) -> list[Any]:
        from osprey.services.ariel_search.enhancement.qmd_export.writer import encode_entry_id
        from osprey.services.qmd import QMDSearchResult

        hits = [
            QMDSearchResult(
                docid=f"#{rank:06d}",
                file=f"2026/03/{encode_entry_id(entry_id)}.md",
                collection=collection or "ariel",
                title=f"Entry {entry_id}",
                score=1.0 - rank / 10,
                line=1,
                snippet="1: text",
            )
            for rank, entry_id in enumerate(QMD_RANKING)
        ]
        return hits[: kwargs.get("limit", len(hits))]


def _raw(uri: str) -> dict[str, Any]:
    return {
        "database": {"uri": uri},
        "search_modules": {
            "keyword": {"enabled": True},
            "semantic": {
                "enabled": True,
                "model": MODEL,
                "provider": {"name": "fake", "base_url": "http://fake-embeddings.invalid:11434"},
            },
            "hybrid": {"enabled": True, "settings": {"strategy": "qmd"}},
        },
        "enhancement_modules": {
            "text_embedding": {"enabled": True, "models": [{"name": MODEL, "dimension": 4}]},
        },
    }


def _digest(record: dict[str, Any], n: int) -> dict[str, Any]:
    parsed = parse_record(_bytes(record))
    assert parsed is not None
    return digest(parsed, n=n, attachment="att-000000000000")


def _rows() -> Iterator[tuple[str, int, str, str, list[dict[str, Any]], list[float]]]:
    """``ROWS`` and ``TOOL_ENTRIES``, each with the digests of its records."""
    for entry_id, day, author, text, records, vector in ROWS:
        digests = [
            {"n": n, "attachment": "att-000000000000", "channels": channels}
            for n, channels in enumerate(records, start=1)
        ]
        yield entry_id, day, author, text, digests, vector
    for day, (entry_id, logged) in enumerate(TOOL_ENTRIES.items(), start=len(ROWS) + 1):
        digests = [_digest(record, n) for n, record in enumerate(logged, start=1)]
        yield entry_id, day, "Operator", "logged a view", digests, FAR


async def _prepare(uri: str) -> None:
    from osprey.services.ariel_search.config import ARIELConfig
    from osprey.services.ariel_search.database.migrations import model_to_table_name

    async with migrated_repository(ARIELConfig.from_dict(_raw(uri))) as repository:
        with psycopg.connect(uri, autocommit=True) as conn:
            for entry_id, day, author, text, digests, _vector in _rows():
                metadata = {"screen_records": digests} if digests else {}
                conn.execute(
                    """
                    INSERT INTO enhanced_entries (
                        entry_id, source_system, timestamp, author, raw_text, metadata
                    ) VALUES (%s, 'als', %s, %s, %s, %s::jsonb)
                    """,
                    (
                        entry_id,
                        datetime(2026, 3, day, 18, tzinfo=UTC),
                        author,
                        text,
                        json.dumps(metadata),
                    ),
                )
            table = conn.execute(
                "SELECT to_regclass(%s) IS NOT NULL", (model_to_table_name(MODEL),)
            ).fetchone()
        if not table or not table[0]:
            skip_or_fail("this server has no pgvector; the embedding table was not created")
        for entry_id, *_rest, vector in _rows():
            await repository.store_text_embedding(entry_id, vector, MODEL)


@pytest.fixture(scope="module")
def seeded_database(database_url: str) -> Iterator[str]:
    """One store for the module: every test here only reads it."""
    with fresh_database(database_url) as uri:
        asyncio.run(_prepare(uri))
        yield uri


@pytest.fixture
async def service(seeded_database: str, monkeypatch, tmp_path) -> AsyncIterator[Any]:
    from osprey.mcp_server.ariel.server_context import (
        initialize_ariel_context,
        reset_ariel_context,
    )
    from osprey.models.provider_registry import ProviderRegistry
    from osprey.services.ariel_search.config import ARIELConfig
    from osprey.services.ariel_search.search import qmd as qmd_module
    from osprey.services.ariel_search.service import create_ariel_service
    from osprey_connectors.workspace import reset_config_cache

    reset_ariel_context()
    reset_config_cache()
    qmd_module._reset_client_cache()
    fake = make_fake_embedding_provider(dimension=4, vector=NEAR)
    monkeypatch.setattr(ProviderRegistry, "get_provider", lambda _self, _name: fake)
    monkeypatch.setattr(
        "osprey.models.config.get_provider_config", lambda name, *a, **k: {"api_key": "k"}
    )
    monkeypatch.setattr(qmd_module, "_resolve_client", lambda _client: (RankedQMDClient(), True))
    raw = _raw(seeded_database)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yml").write_text(json.dumps({"ariel": raw}))
    initialize_ariel_context()
    svc = await create_ariel_service(ARIELConfig.from_dict(raw))
    try:
        yield svc
    finally:
        await svc.aclose()
        reset_ariel_context()
        reset_config_cache()
        qmd_module._reset_client_cache()


def _ids(entries: Any) -> list[str]:
    return [entry["entry_id"] for entry in entries]


def _filter(service: Any, *channels: str, **dims: list[str]) -> EntryFilter:
    raw = {"channel": list(channels), **dims}
    return EntryFilter.parse(raw, filter_dimensions(service.config))


async def _plain(service: Any, query: str, mode: str, **search: Any) -> list[str]:
    """What the mode answers when the query gets no channel treatment."""
    with patch.object(type(service), "_listed_channel", AsyncMock(return_value=None)):
        return _ids((await service.search(query, mode=mode, max_results=50, **search)).entries)


# --- the filter -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("channels", "expected"),
    [
        ((CHANNEL,), LISTED),  # listed-2 lists it in its second record only
        (("SR02C:Q1",), ["listed-2"]),
        ((CHANNEL.lower(),), ["other-case"]),
        (("SR02C:Q1", CHANNEL.lower()), ["other-case", "listed-2"]),
        (("SR01C:BPM1",), []),
        (("no\0such\ud800",), []),
    ],
)
async def test_the_filter_keeps_the_entries_that_list_the_exact_name(
    service: Any, channels: tuple[str, ...], expected: list[str]
) -> None:
    flt = _filter(service, *channels)

    rows = await service.repository.search_by_time_range(entry_filter=flt)
    everything = await service.repository.search_by_time_range()

    assert _ids(rows) == expected
    assert await service.repository.count_entries(entry_filter=flt) == len(expected)
    assert _ids(e for e in everything if flt.matches(e, None)) == expected


@ROLES
async def test_the_filter_finds_a_tool_by_a_channel_in_any_role(service: Any, role: str) -> None:
    channel, entry_id = TOOL_CHANNELS[role]
    (record,) = TOOL_ENTRIES[entry_id]
    assert [c["role"] for c in record["channels"] if c["name"] == channel] == [role]
    flt = _filter(service, channel)

    rows = await service.repository.search_by_time_range(entry_filter=flt)

    assert _ids(rows) == [entry_id]
    assert await service.repository.count_entries(entry_filter=flt) == 1


@pytest.mark.parametrize("channel", ["SR01:RF:FREQ:SP", "SR01:BPM:TBT:X"], ids=["screen", "tool"])
async def test_an_entry_with_a_screen_and_a_tool_is_found_by_either_and_counts_both(
    service: Any, channel: str
) -> None:
    from osprey.mcp_server.ariel.tools.browse import browse

    with patch(
        "osprey.mcp_server.ariel.server_context.ARIELContext.service",
        new=AsyncMock(return_value=service),
    ):
        page = json.loads(await get_tool_fn(browse)(channel=channel))
    found = await service.search(channel, mode="keyword")

    (entry,) = page["entries"]
    assert entry["entry_id"] == "screen-and-tool"
    assert (entry["record_count"], entry["channel_count"]) == (2, 2)
    assert _ids(found.entries)[0] == "screen-and-tool"


async def test_the_filter_combines_with_a_dimension(service: Any) -> None:
    flt = _filter(service, CHANNEL, author=["operator"])

    rows = await service.repository.search_by_time_range(entry_filter=flt)

    assert _ids(rows) == ["listed-3", "listed-2"]


async def test_the_metadata_index_serves_the_filter(service: Any, seeded_database: str) -> None:
    (clause,), params = _filter(service, CHANNEL).to_sql("e", None)

    with psycopg.connect(seeded_database) as conn:
        conn.execute("SET enable_seqscan = off")
        plan = conn.execute(
            f"EXPLAIN SELECT entry_id FROM enhanced_entries e WHERE {clause}", params
        ).fetchall()

    assert "idx_entries_metadata" in "\n".join(row[0] for row in plan)


@pytest.mark.parametrize("value", ["name", [""], [3]])
async def test_a_malformed_channel_value_is_refused(service: Any, value: Any) -> None:
    with pytest.raises(FilterValidationError) as refused:
        EntryFilter.parse({"channel": value}, filter_dimensions(service.config))

    assert refused.value.field == "channel"


async def test_the_web_routes_take_the_filter_and_offer_no_facet(service: Any) -> None:
    filters = {"channel": [CHANNEL]}
    transport = httpx.ASGITransport(app=routes_app(service))
    async with httpx.AsyncClient(transport=transport, base_url="http://ariel.test") as client:
        listed = await client.get("/api/entries", params={"filters": json.dumps(filters)})
        found = await client.post(
            "/api/search", json={"query": "screen", "mode": "keyword", "filters": filters}
        )
        facets = await client.get("/api/facets", params={"filters": json.dumps(filters)})

    assert _ids(listed.json()["entries"]) == LISTED
    assert set(_ids(found.json()["entries"])) == {"listed-1", "listed-3"}
    dimensions = {d["name"]: d["values"] for d in facets.json()["dimensions"]}
    assert "channel" not in dimensions
    assert {v["value"]: v["count"] for v in dimensions["author"]} == {"Operator": 2, "J. Smith": 1}


async def test_the_browse_tool_takes_a_channel(service: Any) -> None:
    from osprey.mcp_server.ariel.tools.browse import browse

    with patch(
        "osprey.mcp_server.ariel.server_context.ARIELContext.service",
        new=AsyncMock(return_value=service),
    ):
        page = json.loads(await get_tool_fn(browse)(channel=CHANNEL, page_size=2))
        miss = json.loads(await get_tool_fn(browse)(channel="SR01C:BPM1"))

    assert _ids(page["entries"]) == LISTED[:2]
    assert page["total_count"] == 3
    assert (miss["entries"], miss["total_count"]) == ([], 0)


# --- a query that is a channel name -----------------------------------------------------


@MODES
async def test_a_channel_name_lists_its_entries_first(service: Any, mode: str) -> None:
    result = await service.search(f" {CHANNEL} ", mode=mode, max_results=20)

    ids = _ids(result.entries)
    plain = await _plain(service, CHANNEL, mode)
    assert "listed-2" in plain
    assert ids == LISTED + [entry_id for entry_id in plain if entry_id not in LISTED]
    assert set(ids[3:]) == IN_TEXT
    assert list(result.sources) == ids
    assert (result.total, result.has_more) == (6, False)
    assert result.total_exact is (mode != "hybrid")


@ROLES
@MODES
async def test_a_channel_in_any_role_of_a_tool_lists_its_entry_first(
    service: Any, mode: str, role: str
) -> None:
    channel, entry_id = TOOL_CHANNELS[role]
    result = await service.search(channel, mode=mode, max_results=20)

    plain = await _plain(service, channel, mode)
    assert entry_id not in plain
    assert _ids(result.entries) == [entry_id, *plain]


@MODES
@pytest.mark.parametrize("size", [1, 2, 3, 4])
async def test_pages_cross_from_one_part_to_the_other(service: Any, mode: str, size: int) -> None:
    whole = _ids((await service.search(CHANNEL, mode=mode, max_results=20)).entries)

    pages = [
        await service.search(CHANNEL, mode=mode, max_results=size, offset=offset)
        for offset in range(0, 6, size)
    ]

    assert [entry_id for page in pages for entry_id in _ids(page.entries)] == whole
    assert [page.has_more for page in pages] == [True] * (len(pages) - 1) + [False]
    if mode != "hybrid":  # hybrid counts only the candidates it fetched
        assert [page.total for page in pages] == [6] * len(pages)
    assert pages[-1].total == 6


@MODES
@pytest.mark.parametrize("query", ["SR01C:BPM1", f"{CHANNEL} jump", "sr02c:q1"])
async def test_any_other_query_is_searched_as_before(service: Any, mode: str, query: str) -> None:
    result = await service.search(query, mode=mode, max_results=50)

    assert _ids(result.entries) == await _plain(service, query, mode)


@MODES
async def test_the_other_filters_hold_for_both_parts(service: Any, mode: str) -> None:
    by_filter = await service.search(
        CHANNEL,
        mode=mode,
        entry_filter=EntryFilter.parse({"author": ["j. smith"]}, filter_dimensions(service.config)),
    )
    by_param = await service.search(CHANNEL, mode=mode, advanced_params={"author": "smith"})
    since = await service.search(
        CHANNEL, mode=mode, time_range=(datetime(2026, 3, 3, tzinfo=UTC), None)
    )

    assert _ids(by_filter.entries) == ["listed-1", "text-1"]
    assert _ids(by_param.entries) == ["listed-1", "text-1"]
    assert _ids(since.entries)[:1] == ["listed-3"]
    assert set(_ids(since.entries)[1:]) == IN_TEXT


async def test_listing_entries_do_not_push_keyword_into_its_fuzzy_tier(service: Any) -> None:
    """The one text match is listed first; similar names are not added below it."""
    assert "solo-near" in await _plain(service, "SR09S:PV93", "keyword")

    result = await service.search(SOLO, mode="keyword")

    assert _ids(result.entries) == ["solo"]
    assert (result.total, result.total_exact, result.has_more) == (1, True, False)


@MODES
async def test_facet_counts_cover_both_parts(service: Any, mode: str) -> None:
    facets = await service.facets(CHANNEL, mode, None)

    counts = {d["name"]: d["values"] for d in facets["dimensions"]}
    assert {v["value"]: v["count"] for v in counts["author"]} == {"Operator": 4, "J. Smith": 2}
    assert facets["exact"] is (mode != "hybrid")
