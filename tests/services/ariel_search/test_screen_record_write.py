"""Screen records on every path that writes an entry with files.

However the records arrive, single or in a list file, the entry keeps one list file
and its metadata one digest per record.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from osprey.interfaces.ariel.api import routes
from osprey.services.ariel_search.attachments import (
    AttachmentValidationError,
    collect_screen_records,
    process_attachments_for_entry,
    screen_record_counts,
    with_screen_records,
)
from osprey.services.ariel_search.database.repository import SchemaFacts
from osprey.services.ariel_search.entry_fields import (
    EntryFieldDeclarationError,
    check_declarations,
)
from osprey.services.ariel_search.models import EntryAttachment, FacilityEntryCreateRequest
from osprey.services.ariel_search.screen_record import parse_record, parse_record_list
from osprey.services.ariel_search.search.base import ParameterDescriptor
from tests.fixtures.ariel_entry_fields import (  # noqa: F401 - fixtures used by name
    DictRepository,
    dict_repository_fixture,
)
from tests.interfaces.ariel._routes_app import routes_app
from tests.mcp_server.ariel.conftest import (  # noqa: F401 - fixtures used by name
    ariel_registry,
    get_tool_fn,
    patch_ariel_service,
)
from tests.mcp_server.conftest import assert_raises_error, extract_response_dict
from tests.services.ariel_search.test_screen_record import (
    _bytes,
    _channel,
    _record,
    _record_of_size,
    _tool_record,
    _widget,
)
from tests.services.ariel_search.test_service_attachments import (
    NOTE,
    PLOT,
    FileLogbook,
    _facility_record,
    _service,
)

REQUEST = FacilityEntryCreateRequest(subject="Orbit", details="Drift")
LIST = "screen-records.json"


def _single(name: str) -> bytes:
    """A record whose one channel is *name*."""
    return _bytes(_record(_widget("w", _channel(name))))


def _list(*names: str) -> bytes:
    records = [json.loads(_single(name)) for name in names]
    return _bytes({"format": "canopy-screen-records", "version": 1, "records": records})


def _file(name: str, data: bytes) -> EntryAttachment:
    return EntryAttachment(filename=name, mime_type="application/json", data=data)


#: Three records in two files, with an ordinary file on each side of them.
MIXED = [PLOT, _file("a.json", _single("A")), _file("bc.json", _list("B", "C")), NOTE]
NINE = [_file("list.json", _list(*"ABCDEFGH")), _file("i.json", _single("I"))]


@pytest.fixture(name="store")
def store_fixture(dict_repository: DictRepository) -> DictRepository:
    """The dict repository, keeping the stored files in ``files`` by id."""
    files: dict[str, dict[str, Any]] = {}

    async def store_attachment(*, attachment_id: str, **row: Any) -> None:
        files[attachment_id] = row

    async def get_attachment_original(attachment_id: str) -> dict[str, Any] | None:
        return files.get(attachment_id)

    dict_repository.files = files
    dict_repository.schema_facts = AsyncMock(return_value=SchemaFacts(False, False))
    dict_repository.store_attachment = store_attachment
    dict_repository.get_attachment_original = get_attachment_original
    return dict_repository


def _id(item: dict[str, Any]) -> str:
    return item["url"].rsplit("/", 1)[-1]


def _assert_records(store: DictRepository, entry_id: str, *names: str) -> None:
    """The entry has one stored list file, and a digest per record that names it."""
    entry = store.entries[entry_id]
    stored = [
        attachment_id
        for attachment_id, row in store.files.items()
        if row["entry_id"] == entry_id
        and (parse_record(row["data"]) or parse_record_list(row["data"]))
    ]
    assert len(stored) == 1
    (item,) = [item for item in entry["attachments"] if _id(item) == stored[0]]
    assert item["filename"] == LIST
    assert "published" not in item
    records = parse_record_list(store.files[stored[0]]["data"])
    assert [r.data["widgets"][0]["channels"][0]["name"] for r in records] == list(names)
    digests = entry["metadata"]["screen_records"]
    assert [(d["n"], d["attachment"], d["channels"]) for d in digests] == [
        (n, stored[0], [name]) for n, name in enumerate(names, start=1)
    ]


# --- the helper ---------------------------------------------------------------------


async def test_the_list_file_stands_where_the_first_record_was():
    files = await collect_screen_records(MIXED)

    assert [file.filename for file in files] == ["orbit.png", LIST, "note.txt"]
    assert await collect_screen_records(files) == files


async def test_files_without_a_record_are_unchanged():
    broken = _file(LIST, b'{"format": "canopy-screen-records"}')

    assert await collect_screen_records([PLOT, broken]) == [PLOT, broken]


async def test_eight_records_are_kept_and_a_ninth_is_refused():
    (kept,) = await collect_screen_records(NINE[:1])
    assert len(kept.records) == 8

    with pytest.raises(AttachmentValidationError, match="at most 8 screen and tool records.* 9"):
        await collect_screen_records(NINE)


@pytest.mark.parametrize("ninth", [_single("I"), _bytes(_tool_record())], ids=["screen", "tool"])
async def test_screen_and_tool_records_count_together(ninth):
    screens = _file("screens.json", _list(*"ABCDEFG"))
    eight = [screens, _file("tool.json", _bytes(_tool_record()))]
    (kept,) = await collect_screen_records(eight)
    assert len(kept.records) == 8

    with pytest.raises(AttachmentValidationError, match="at most 8 screen and tool records.* 9"):
        await collect_screen_records([*eight, _file("ninth.json", ninth)])


async def test_a_mixed_entry_numbers_its_records_in_order(store):
    files = await collect_screen_records(
        [
            _file("a.json", _single("A")),
            _file("orbit.json", _bytes(_tool_record())),
            _file("b.json", _single("B")),
        ]
    )
    items = await process_attachments_for_entry("ariel-abc", files, store)

    metadata = with_screen_records({}, files, items)

    digests = metadata["screen_records"]
    assert [(d["n"], d.get("kind"), d["channels"]) for d in digests] == [
        (1, None, ["A"]),
        (2, "tool", ["SR01:BPM:ORBIT:X", "SR01:BPM:ORBIT:Y", "SR01:BPM:S"]),
        (3, None, ["B"]),
    ]
    assert {d["attachment"] for d in digests} == set(store.files)
    assert screen_record_counts(metadata) == (3, 5)


async def test_refused_records_leave_no_file_stored(store):
    with pytest.raises(AttachmentValidationError):
        await process_attachments_for_entry("ariel-abc", [PLOT, *NINE], store)

    assert store.files == {}


async def test_records_too_large_for_one_list_are_refused():
    full = _file("full.json", _record_of_size(1024 * 1024))

    with pytest.raises(
        AttachmentValidationError, match="screen and tool records take .* the limit is"
    ):
        await collect_screen_records([full] * 8)


async def test_a_digest_holds_nothing_the_database_refuses():
    """jsonb takes neither a NUL nor a lone surrogate; the record itself keeps both."""
    record = json.dumps(_record(_widget("w", _channel("A\0B\ud800"))), separators=(",", ":"))
    files = await collect_screen_records([_file("a.json", record.encode())])

    metadata = with_screen_records({}, files, [{"url": "/api/attachments/att-0123456789ab"}])

    assert metadata["screen_records"][0]["channels"] == ["A\ufffdB\ufffd"]


# --- the facility write -------------------------------------------------------------


@pytest.mark.parametrize("takes_files", [True, False])
async def test_facility_write(store, monkeypatch, takes_files):
    adapter = FileLogbook(takes_files=takes_files)
    service = _service(store, adapter, monkeypatch)

    result = await service.create_entry(
        REQUEST, local_metadata={"screen_records": [{"n": 7}]}, attachments=MIXED
    )

    assert result.attachment_count == 3
    _assert_records(store, "fac-1", "A", "B", "C")
    expected = {"orbit.png", LIST, "note.txt"} if takes_files else set()
    assert set(adapter.received[0]) == expected
    marks = [item.get("published") for item in store.entries["fac-1"]["attachments"]]
    assert marks == ([True, None, True] if takes_files else [None, None, None])


async def test_read_back_files_leave_ariel_its_own_list_file(store, monkeypatch):
    adapter = FileLogbook(takes_files=True)
    facility_file = {"url": "https://logbook.example/files/1", "filename": "orbit.png"}
    adapter.readback = [_facility_record("fac-1", [facility_file])]
    service = _service(store, adapter, monkeypatch)

    await service.create_entry(REQUEST, attachments=MIXED)

    attachments = store.entries["fac-1"]["attachments"]
    assert attachments[0] == facility_file
    assert [item["filename"] for item in attachments] == ["orbit.png", LIST]
    assert len(store.files) == 1
    _assert_records(store, "fac-1", "A", "B", "C")


async def test_a_ninth_record_never_reaches_the_facility(store, monkeypatch):
    adapter = FileLogbook(takes_files=True)
    service = _service(store, adapter, monkeypatch)

    with pytest.raises(AttachmentValidationError):
        await service.create_entry(REQUEST, attachments=NINE)

    assert adapter.requests == []
    assert store.entries == {}


async def test_client_digests_are_dropped_without_files(store, monkeypatch):
    service = _service(store, FileLogbook(takes_files=False), monkeypatch)

    await service.create_entry(REQUEST, local_metadata={"screen_records": [{"n": 1}], "k": 1})

    assert store.entries["fac-1"]["metadata"] == {"k": 1, "sync_status": "pending_sync"}


# --- publishing a local entry -------------------------------------------------------


async def _local_entry(store: DictRepository) -> None:
    """A local entry with files, stored the way the upload route's fallback does."""
    await store.upsert_entry(
        {
            "entry_id": "ariel-abc",
            "source_system": "OSPREY Logbook Web",
            "timestamp": None,
            "author": "op",
            "raw_text": "Orbit\n\nDrift",
            "attachments": [],
            "metadata": {"tags": []},
        }
    )
    service = MagicMock(repository=store)
    assert await routes._store_and_link_attachments(service, "ariel-abc", MIXED) == 3


@pytest.mark.parametrize("takes_files", [True, False])
async def test_publishing_a_local_entry(store, monkeypatch, takes_files):
    """The new entry gets its own list file, also when the logbook takes text only."""
    adapter = FileLogbook(takes_files=takes_files)
    service = _service(store, adapter, monkeypatch)
    await _local_entry(store)

    result = await service.publish_entry("ariel-abc")

    _assert_records(store, "ariel-abc", "A", "B", "C")
    _assert_records(store, "fac-1", "A", "B", "C")
    assert result.attachments_published is takes_files
    names = [item["filename"] for item in store.entries["fac-1"]["attachments"]]
    assert names == (["orbit.png", LIST, "note.txt"] if takes_files else [LIST])


# --- the upload route, which a submitted draft uses too -----------------------------


def _upload(service: Any, files: list[EntryAttachment], metadata: dict[str, Any] | None = None):
    with patch("osprey.services.ariel_search.entry_fields.entry_field_descriptors", lambda _c: []):
        return TestClient(routes_app(service)).post(
            "/api/entries/upload",
            data={"subject": "Orbit", "details": "Drift", "metadata": json.dumps(metadata or {})},
            files=[("files", (f.filename, f.data, f.mime_type)) for f in files],
        )


def _read_only(store: DictRepository) -> MagicMock:
    service = MagicMock(repository=store)
    service.create_entry = AsyncMock(side_effect=NotImplementedError("read-only"))
    return service


def test_upload_through_the_facility(store, monkeypatch):
    service = _service(store, FileLogbook(takes_files=False), monkeypatch)

    response = _upload(service, MIXED)

    assert response.status_code == 200, response.text
    assert response.json()["attachment_count"] == 3
    _assert_records(store, "fac-1", "A", "B", "C")


def test_upload_saved_locally(store):
    response = _upload(_read_only(store), MIXED, {"screen_records": [{"n": 7}]})

    assert response.status_code == 200, response.text
    _assert_records(store, response.json()["entry_id"], "A", "B", "C")


def test_upload_drops_client_digests(store):
    response = _upload(_read_only(store), [NOTE], {"screen_records": [{"n": 1}]})

    assert response.status_code == 200, response.text
    assert "screen_records" not in store.entries[response.json()["entry_id"]]["metadata"]


@pytest.mark.parametrize("read_only", [True, False])
def test_upload_refuses_a_ninth_record(store, monkeypatch, read_only):
    adapter = FileLogbook(takes_files=True)
    service = _read_only(store) if read_only else _service(store, adapter, monkeypatch)

    response = _upload(service, NINE)

    assert response.status_code == 400
    assert "at most 8 screen and tool records" in response.json()["detail"]
    assert store.entries == {}
    assert adapter.requests == []


def test_no_entry_field_may_be_named_screen_records():
    field = ParameterDescriptor(
        name="screen_records", label="Records", description="", param_type="text", default=None
    )
    with pytest.raises(EntryFieldDeclarationError, match="reserved"):
        check_declarations([field], adapter="Example")


# --- the agent's direct mode --------------------------------------------------------


async def _agent_create(store: DictRepository, tmp_path, files: list[EntryAttachment]) -> str:
    from osprey.mcp_server.ariel.tools.entry import entry_create

    paths = []
    for file in files:
        path = tmp_path / file.filename
        path.write_bytes(file.data)
        paths.append(str(path))
    with patch_ariel_service(MagicMock(repository=store)):
        return await get_tool_fn(entry_create)(
            subject="Orbit", details="Drift", file_paths=paths, draft=False
        )


async def test_agent_direct_mode(store, tmp_path, ariel_registry):  # noqa: F811
    ariel_registry()

    data = extract_response_dict(await _agent_create(store, tmp_path, MIXED))

    assert data["attachment_count"] == 3
    _assert_records(store, data["entry_id"], "A", "B", "C")


async def test_agent_ninth_record_is_refused(store, tmp_path, ariel_registry):  # noqa: F811
    ariel_registry()

    with assert_raises_error(error_type="validation_error") as raised:
        await _agent_create(store, tmp_path, NINE)

    assert "at most 8 screen and tool records" in raised["envelope"]["error_message"]
    assert store.entries == {}


# --- list and search rows -----------------------------------------------------------


def test_counts_take_each_channel_once():
    digests = [{"channels": ["A", "B"]}, {"channels": ["B", "C"]}]

    assert screen_record_counts({"screen_records": digests}) == (2, 3)
    assert screen_record_counts({"screen_records": "junk"}) == (0, 0)
    assert screen_record_counts(None) == (0, 0)


async def test_a_row_has_both_counts_and_no_channel_name(store, monkeypatch):
    service = _service(store, FileLogbook(takes_files=False), monkeypatch)
    await service.create_entry(REQUEST, attachments=[_file("a.json", _list("SR:A", "SR:B"))])

    with (
        patch(
            "osprey.services.ariel_search.enhancement.status.store_enhancement_context",
            AsyncMock(return_value=None),
        ),
        patch("osprey.services.ariel_search.filters.filter_dimensions", return_value=[]),
    ):
        (row,) = await routes._row_responses(service, [store.entries["fac-1"]])

    dumped = row.model_dump()
    assert (dumped["record_count"], dumped["channel_count"]) == (2, 2)
    assert "SR:A" not in row.model_dump_json()
