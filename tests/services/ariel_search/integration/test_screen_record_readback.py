"""An entry's screen records after the facility's version of the entry comes back.

An entry with two records is written, read back at once and polled again, against the
real schema, with a facility that takes text only and with one that takes files.
"""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from osprey.services.ariel_search.attachments import SCREEN_RECORDS_KEY
from osprey.services.ariel_search.attachments.copy import CopyRun
from osprey.services.ariel_search.config import ARIELConfig
from osprey.services.ariel_search.database.repository import SchemaFacts
from osprey.services.ariel_search.ingestion.ingest import ingest_one
from osprey.services.ariel_search.models import (
    EntryAttachment,
    FacilityEntryCreateRequest,
    SyncStatus,
)
from osprey.services.ariel_search.screen_record import parse_record_list
from tests.services.ariel_search.test_screen_record import _bytes, _channel, _record, _widget
from tests.services.ariel_search.test_service_attachments import (
    NOTE,
    FileLogbook,
    _facility_record,
    _service,
)

# real_fetch: the facility's files are read from the test's own directory.
pytestmark = [pytest.mark.asyncio, pytest.mark.real_fetch, pytest.mark.xdist_group("docker")]

#: Rows this file seeds.
PREFIX = "recordback-"

CHANNELS = ["SR01:RF:FREQ:SP", "SR02:RF:FREQ:SP"]
FORGED = [{"n": 1, "attachment": "att-000000000000", "channels": ["FORGED"]}]
LIST = "screen-records.json"


@pytest.fixture(autouse=True)
def _seed_prefix(seeded_prefixes):
    seeded_prefixes.add(PREFIX)


class PolledLogbook(FileLogbook):
    """A facility that hands back what it was given: the text, and the files it took."""

    def __init__(self, entry_id: str, base: Path, *, takes_files: bool) -> None:
        super().__init__(takes_files=takes_files)
        self.entry_id = entry_id
        self.base = base
        self.metadata: dict[str, Any] = {}
        self.items: list[dict[str, Any]] = []

    def attachment_file_base(self) -> Path:
        return self.base

    def holds(self, name: str, data: bytes) -> None:
        """Put a file into the facility's version of the entry."""
        (self.base / name).write_bytes(data)
        self.items.append({"url": name, "type": None, "filename": name})

    async def create_entry(self, request: FacilityEntryCreateRequest) -> str:
        await super().create_entry(request)
        for name, data in self.received[-1].items():
            self.holds(name, data)
        return self.entry_id

    async def fetch_entries(self, *_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
        record = _facility_record(self.entry_id, copy.deepcopy(self.items))
        record["timestamp"] = datetime.now(UTC)
        record["metadata"] = copy.deepcopy(self.metadata)
        yield record


def _files() -> list[EntryAttachment]:
    records = [
        EntryAttachment(
            filename=f"screen-{n}.json",
            mime_type="application/json",
            data=_bytes(_record(_widget("w", _channel(name)))),
        )
        for n, name in enumerate(CHANNELS, start=1)
    ]
    return [records[0], NOTE, records[1]]


async def _poll(repository, adapter: PolledLogbook) -> None:
    config = ARIELConfig.from_dict(
        {"database": {"uri": "postgresql://test"}, "attachments": {"copy_on_ingest": "images"}}
    )
    async for entry in adapter.fetch_entries():
        await ingest_one(
            entry, adapter, repository, [], config, CopyRun(adapter, adapter.attachment_origins())
        )


async def _records(repository, entry_id: str) -> tuple[Any, dict[str, Any], bytes]:
    """The digests, the list file's item and its bytes; the records are checked."""
    entry = await repository.get_entry(entry_id)
    digests = entry["metadata"][SCREEN_RECORDS_KEY]
    assert [(d["n"], d["channels"]) for d in digests] == [(1, CHANNELS[:1]), (2, CHANNELS[1:])]
    (attachment_id,) = {digest["attachment"] for digest in digests}
    (item,) = [
        item for item in entry["attachments"] if item["url"] == f"/api/attachments/{attachment_id}"
    ]
    assert item["filename"] == LIST
    data = bytes((await repository.get_attachment_original(attachment_id))["data"])
    records = parse_record_list(data)
    assert records is not None
    assert [r.data["widgets"][0]["channels"][0]["name"] for r in records] == CHANNELS
    return digests, item, data


async def _stored_lists(repository, entry_id: str) -> int:
    """How many list files ARIEL holds the bytes of."""
    async with repository.pool.connection() as conn:
        result = await conn.execute(
            "SELECT data FROM attachment_files WHERE entry_id = %s AND data IS NOT NULL",
            (entry_id,),
        )
        return sum(parse_record_list(bytes(row[0])) is not None for row in await result.fetchall())


@pytest.fixture(name="logbook", params=[False, True], ids=["text-only", "takes-files"])
def logbook_fixture(request, tmp_path) -> PolledLogbook:
    kind = "files" if request.param else "text"
    name = request.node.originalname
    return PolledLogbook(f"{PREFIX}{name}-{kind}", tmp_path, takes_files=request.param)


@pytest.fixture(name="write")
def write_fixture(repository, logbook: PolledLogbook, monkeypatch):
    async def write():
        return await _service(repository, logbook, monkeypatch).create_entry(
            FacilityEntryCreateRequest(subject="Orbit", details="Drift"), attachments=_files()
        )

    return write


async def test_records_survive_the_read_back_and_every_poll(repository, logbook, write):
    result = await write()

    assert not logbook.writes_local_only
    assert result.sync_status is SyncStatus.SYNCED
    written = await _records(repository, logbook.entry_id)

    for _ in range(2):
        await _poll(repository, logbook)
        assert await _records(repository, logbook.entry_id) == written

    assert await _stored_lists(repository, logbook.entry_id) == 1
    entry = await repository.get_entry(logbook.entry_id)
    names = [item["filename"] for item in entry["attachments"]]
    # The facility's own files come first; ARIEL's list file follows them.
    assert names == ([LIST, "note.txt", LIST] if logbook.takes_files else [LIST, "note.txt"])


async def test_records_survive_a_file_added_at_the_facility(repository, logbook, write):
    await write()
    written = await _records(repository, logbook.entry_id)

    logbook.holds("later.txt", b"added in the facility logbook")
    await _poll(repository, logbook)

    assert await _records(repository, logbook.entry_id) == written
    entry = await repository.get_entry(logbook.entry_id)
    assert "later.txt" in [item["filename"] for item in entry["attachments"]]


async def test_records_survive_a_poll_on_a_schema_without_copy_state(
    repository, logbook, write, monkeypatch
):
    """Such a store is polled through the other upsert."""
    await write()
    written = await _records(repository, logbook.entry_id)
    facts = await repository.schema_facts()

    async def without_copy_state() -> SchemaFacts:
        return facts._replace(has_copy_state=False)

    monkeypatch.setattr(repository, "schema_facts", without_copy_state)
    logbook.holds("later.txt", b"added in the facility logbook")
    for _ in range(2):
        await _poll(repository, logbook)
        assert await _records(repository, logbook.entry_id) == written


@pytest.mark.parametrize("source", ["metadata file", "adapter"])
async def test_a_facility_cannot_write_the_digests(repository, logbook, write, source):
    await write()
    written = await _records(repository, logbook.entry_id)

    brought = {SCREEN_RECORDS_KEY: FORGED, "beamline": "7.3"}
    if source == "adapter":
        logbook.metadata = brought
    else:
        logbook.holds("metadata.json", json.dumps(brought).encode())
    await _poll(repository, logbook)

    assert await _records(repository, logbook.entry_id) == written
    entry = await repository.get_entry(logbook.entry_id)
    assert entry["metadata"]["beamline"] == "7.3"


async def test_an_entry_without_records_gets_no_digests_from_a_poll(repository, logbook):
    logbook.holds("metadata.json", json.dumps({SCREEN_RECORDS_KEY: FORGED}).encode())

    await _poll(repository, logbook)

    entry = await repository.get_entry(logbook.entry_id)
    assert SCREEN_RECORDS_KEY not in entry["metadata"]
