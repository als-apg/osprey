"""The agent's side of screen records: reading them, their counts, and logging a capture."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import osprey.interfaces.ariel.api.drafts as drafts_mod
import osprey.mcp_server.ariel.tools.entry as entry_mod
from osprey.interfaces.ariel.api import routes
from osprey.mcp_server.ariel.tools import screen_record as tool_mod
from osprey.mcp_server.ariel.tools.browse import browse
from osprey.mcp_server.ariel.tools.entry import entries_by_ids, entry_create, entry_get
from osprey.mcp_server.ariel.tools.screen_record import (
    INLINE_RECORD_BYTES,
    PageError,
    entry_screen_record,
    first_reply,
    page_reply,
    record_parts,
)
from osprey.services.ariel_search.screen_record import (
    digest,
    parse_record,
    parse_record_list,
    write_record_list,
)
from tests.fixtures.ariel_entry_fields import (  # noqa: F401 - fixture used by name
    DictRepository,
    dict_repository_fixture,
)
from tests.mcp_server.ariel.conftest import (
    attach_fake_attachment_reader,
    get_tool_fn,
    make_mock_entry,
    patch_ariel_service,
)
from tests.mcp_server.conftest import assert_raises_error
from tests.services.ariel_search.test_screen_record import _bytes, _channel, _record, _widget

ENTRY_ID = "e-1"
ATT_ID = "att-0123456789ab"

# --- the paging rule, against CANOPY's vectors ----------------------------------------
#
# The records of CANOPY's tests/canopy_mcp/fixtures/record_paging/gen_vectors.py at
# 4e4bbea6. A digest below is the SHA-256 over the replySha256 values its vectors.json
# lists for one record: the first reply, then each part followed along ``next``.

CAPTURE = "0123456789abcdef0123456789abcdef"
QUOTED = 'say "µ" \\ end '


def _pv(name: str, raw: Any = 5e-7, **over: Any) -> dict[str, Any]:
    pv = {"prop": "pv", "name": name, "local": name.startswith("loc://"), "write": None}
    pv |= {"connected": True, "kind": "scalar", "raw": raw, "display": f"{raw} µA"}
    return pv | {"opened": raw, "units": "µA"} | over


def _node(node: str, *channels: dict[str, Any], parent: str | None = None) -> dict[str, Any]:
    return {
        "key": f"#{node}",
        "nodeId": node,
        "type": "text-update",
        "parent": parent,
        "channels": list(channels),
    }


def _write(i: int) -> dict[str, Any]:
    at = "2026-12-21T10:00:00.500Z"
    return {"at": at, "channel": f"SR:SP{i}", "old": None, "new": i, "outcome": "sent"}


def _vector_record(widgets: list[Any], writes: list[Any], source: Any = None) -> str:
    screen = {"category": "drafts", "id": "area/view", "rev": None, "title": "Area °C"}
    record = {
        "format": "canopy-screen-record",
        "version": 1,
        "origin": "headless",
        "status": "drawn",
        "valueSource": "mock",
        "target": None,
        "screen": screen | {"macros": {}, "source": source},
        "openedAt": "2026-12-21T10:00:00.000Z",
        "capturedAt": "2026-12-21T10:00:01.000Z",
        "view": {"tabs": {}},
        "widgets": widgets,
        "writes": writes,
        "truncated": None,
    }
    text = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    return text.replace("5e-07", "5e-7")  # as the viewer writes it


def _alternating(prefix: str, count: int, step: float) -> list[dict[str, Any]]:
    return [
        _node(f"{prefix}{i}", _pv("SR:B" if i % 2 else "SR:A", raw=i * step)) for i in range(count)
    ]


VECTOR_RECORDS = {
    "small": _vector_record(
        [
            _node("frame"),
            _node("gauge", _pv("SR:BEAM:CURRENT"), parent="#frame"),
            _node("pair", _pv("SR:BEAM:CURRENT"), _pv("loc://note", raw=1)),
            _node("other", _pv("SR:RF:FREQ", raw=499.6)),
        ],
        [_write(0), _write(1)],
    ),
    "many": _vector_record(
        [_node(f"w{i}", _pv(f"SR:BPM{i % 60}:X", raw=i * 0.25)) for i in range(150)],
        [_write(i) for i in range(40)],
    ),
    "oversized": _vector_record(
        [
            _node("w0", _pv("SR:A")),
            _node("w1", _pv("SR:B", kind="string", raw="x", display=QUOTED * 2500)),
            _node("w2", _pv("SR:" + "L" * 17000)),
            _node("w3", _pv("SR:A")),
        ],
        [],
    ),
    "big-header": _vector_record([_node("w0", _pv("SR:A"))], [_write(0)], source=QUOTED * 2000),
    "header-band": _vector_record([_node("w0", _pv("SR:A"))], [], source="s" * 15400),
    "narrowed": _vector_record(
        [
            *_alternating("w", 120, 0.25),
            _node("big", _pv("SR:A", kind="string", raw="x", display="q" * 20000)),
            *_alternating("v", 4, 1),
        ],
        [],
    ),
}
VECTOR_DIGESTS = {
    "small": "e984c3efec37b3afda70f1cb72414271853ce9450e4e04d7693266bd76a97b74",
    "many": "2b17a1a2ee9064b68581ef22d69531ca45b1b04b41abd596e102156f257c663e",
    "oversized": "c9ae994a9e35f127a72e642d5e3d2c75ff610f3856d5de97347aaecb78195569",
    "big-header": "44b4bd9bef55c735413c6feabcc7ebc8e092b3517db8e3c6dfb1aec4cd4a0709",
    "header-band": "f56d6e8f38598f3b25de81892e970ebbf7864e550391b7c589b5335df135c3b6",
    "narrowed": "f51d045d95711c284d74b2e1d43b1c24f8d293e1a7862cf3b3c034a71fec07e7",
}
NARROWED_DIGEST = "64d503f999bc936442d1a350159be788a520930dc5627aaac2751f3ac240ed97"


def _walk(text: str, **args: Any) -> list[str]:
    """Every reply from *args* on, each call made of the ``next`` before it."""
    parts = record_parts(text)
    replies = []
    following: dict[str, Any] | None = args
    while following is not None:
        reply = page_reply(f'"capture":"{CAPTURE}"', parts, **following)
        assert len(reply.encode()) <= INLINE_RECORD_BYTES
        replies.append(reply)
        following = json.loads(reply).get("next")
    return replies


def _digest_of(replies: list[str]) -> str:
    joined = "".join(hashlib.sha256(reply.encode()).hexdigest() for reply in replies)
    return hashlib.sha256(joined.encode()).hexdigest()


@pytest.mark.parametrize("name", VECTOR_RECORDS)
def test_pages_are_those_of_the_screen_tools(name: str) -> None:
    text = VECTOR_RECORDS[name]
    replies = [first_reply(f'"capture":{{"id":"{CAPTURE}"}}', record_parts(text))]
    for part in ("header", "channels", "widgets", "writes"):
        replies += _walk(text, part=part)

    assert _digest_of(replies) == VECTOR_DIGESTS[name]


def test_narrowed_pages_are_those_of_the_screen_tools() -> None:
    replies = _walk(VECTOR_RECORDS["narrowed"], part="widgets", channels=["SR:A"])

    assert _digest_of(replies) == NARROWED_DIGEST


@pytest.mark.parametrize("name", VECTOR_RECORDS)
def test_the_pages_of_a_record_add_up_to_it(name: str) -> None:
    text = VECTOR_RECORDS[name]

    def items(part: str) -> list[Any]:
        out: list[Any] = []
        pieces: list[str] = []
        for page in map(json.loads, _walk(text, part=part)):
            out += page.get("items", [])
            if "chunk" in page:
                pieces.append(page["text"])
                if page["chunk"] + 1 == page["chunks"]:
                    out.append(json.loads("".join(pieces)))
                    pieces = []
            elif "header" in page:
                out.append(page["header"])
        return out

    (header,) = items("header")
    names = items("channels")
    counts = [header.pop(key) for key in ("widgetCount", "writeCount", "channelCount")]
    record = json.loads(text)
    assert header | {"widgets": items("widgets"), "writes": items("writes")} == record
    assert counts == [len(record["widgets"]), len(record["writes"]), len(names)]
    assert len(set(names)) == len(names)


@pytest.mark.parametrize(
    "args",
    [
        {"part": "widgets", "offset": 5},
        {"part": "widgets", "offset": -1},
        {"part": "widgets", "chunk": 0},
        {"part": "writes", "channels": ["SR:BEAM:CURRENT"]},
        {"part": "channels", "limit": 0},
        {"part": "header", "chunk": 0},
        {"part": "header", "offset": 0},
        {"part": "everything"},
        {"part": "widgets", "channels": ["SR:" + "L" * 512]},
    ],
)
def test_arguments_that_name_no_page_are_refused(args: dict[str, Any]) -> None:
    with pytest.raises(PageError):
        page_reply('"capture":"x"', record_parts(VECTOR_RECORDS["small"]), **args)


def test_a_chunk_outside_the_item_is_refused() -> None:
    with pytest.raises(PageError, match="chunk must be 0 to 3"):
        page_reply('"record":1', record_parts(VECTOR_RECORDS["big-header"]), "header", chunk=4)


def test_a_channel_name_without_a_utf8_form_is_still_listed() -> None:
    text = json.dumps(_record(_widget("w", _channel("A\ud800"))), separators=(",", ":"))

    assert record_parts(text).channels == ['"A?"']


# --- the tool --------------------------------------------------------------------------


def _screen_record(*channels: str, **over: Any) -> Any:
    widgets = [_widget(f"w{i}", _channel(name, raw=0.123)) for i, name in enumerate(channels)]
    # 5e-7 is how the viewer writes it; Python would write 5e-07.
    record = parse_record(_bytes(_record(*widgets, **over)).replace(b"0.123", b"5e-7"))
    assert record is not None
    return record


WRITE = {
    "at": "2026-12-21T16:01:00.000Z",
    "channel": "SR:A",
    "old": 1,
    "new": 2,
    "outcome": "confirmed",
}
RECORDS = [_screen_record("SR:A", "SR:B", "SR:A", writes=[WRITE]), _screen_record("SR:B", "SR:C")]


@pytest.fixture(name="service")
def service_fixture(ariel_registry):
    """An ARIEL service with one entry of two screen records and one entry without."""
    ariel_registry()
    digests = [digest(r, n=n, attachment=ATT_ID) for n, r in enumerate(RECORDS, 1)]
    logged = make_mock_entry(entry_id=ENTRY_ID, logbook="Operations")
    logged["metadata"]["screen_records"] = digests
    entries = {ENTRY_ID: logged, "e-2": make_mock_entry(entry_id="e-2")}
    files = {ATT_ID: {"filename": "screen-records.json", "data": write_record_list(RECORDS)}}
    service = MagicMock(entries=entries, files=files)
    attach_fake_attachment_reader(service)
    service.repository.get_entry = AsyncMock(side_effect=entries.get)
    service.repository.get_attachment_original = AsyncMock(side_effect=files.get)
    listed = AsyncMock(return_value=list(entries.values()))
    service.repository.get_entries_by_ids = service.repository.search_by_time_range = listed
    service.repository.count_entries = AsyncMock(return_value=2)
    with patch_ariel_service(service):
        yield service


async def _read(**args: Any) -> str:
    result = await get_tool_fn(entry_screen_record)(**({"entry_id": ENTRY_ID} | args))
    assert result.structured_content is None
    (block,) = result.content
    return block.text


@pytest.mark.usefixtures("service")
async def test_the_first_record_is_read_by_default():
    reply = json.loads(await _read())

    header = reply.pop("header")
    assert reply == {
        "available": True,
        "record": 1,
        "record_count": 2,
        "channels": ["SR:A", "SR:B"],
    }
    assert header["screen"]["title"] == "RF overview"
    assert (header["widgetCount"], header["writeCount"], header["channelCount"]) == (3, 1, 2)
    assert "widgets" not in header and "writes" not in header


@pytest.mark.usefixtures("service")
async def test_the_second_record_is_read_by_number():
    assert json.loads(await _read(record=2))["channels"] == ["SR:B", "SR:C"]
    page = json.loads(await _read(record=2, part="channels", offset=1))
    assert page == {
        "available": True,
        "record": 2,
        "record_count": 2,
        "part": "channels",
        "offset": 1,
        "total": 2,
        "items": ["SR:C"],
    }


@pytest.mark.usefixtures("service")
async def test_each_part_is_read_in_pages():
    first = json.loads(await _read(part="widgets", limit=2))
    assert first["next"] == {"part": "widgets", "offset": 2}
    rest = json.loads(await _read(**first["next"]))
    assert first["items"] + rest["items"] == RECORDS[0].data["widgets"]
    assert json.loads(await _read(part="writes"))["items"] == [WRITE]
    assert "widgetCount" in json.loads(await _read(part="header"))["header"]


@pytest.mark.usefixtures("service")
async def test_widgets_are_narrowed_to_named_channels():
    page = json.loads(await _read(part="widgets", channels=["SR:A"]))

    assert page["total"] == 2
    assert [w["nodeId"] for w in page["items"]] == ["w0", "w2"]


@pytest.mark.usefixtures("service")
async def test_values_stay_as_the_viewer_wrote_them():
    assert '"raw":5e-7' in await _read(part="widgets")


@pytest.mark.usefixtures("service")
@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"entry_id": "e-2"}, "Entry e-2 has no screen record."),
        ({"entry_id": "missing"}, "Entry missing not found."),
        ({"record": 3}, "Entry e-1 has no screen record 3."),
        ({"record": 0}, "Entry e-1 has no screen record 0."),
    ],
)
async def test_a_record_the_entry_lacks_is_not_found(args, message):
    with assert_raises_error(error_type="not_found") as raised:
        await _read(**args)

    assert raised["envelope"]["error_message"] == message


@pytest.mark.parametrize("data", [None, b"not a list file", write_record_list(RECORDS[:1])])
async def test_a_record_without_a_stored_copy_says_so(service, data):
    service.files.clear()
    if data is not None:
        service.files[ATT_ID] = {"data": data}

    with assert_raises_error(error_type="no_results"):
        await _read(record=2)


@pytest.mark.usefixtures("service")
@pytest.mark.parametrize(
    "args", [{"entry_id": " "}, {"offset": 0}, {"part": "widgets", "offset": 9}]
)
async def test_bad_arguments_are_a_validation_error(args):
    with assert_raises_error(error_type="validation_error"):
        await _read(**args)


async def test_a_failing_store_is_an_internal_error(service):
    service.repository.get_attachment_original.side_effect = RuntimeError("database down")

    with assert_raises_error(error_type="internal_error"):
        await _read()


@pytest.mark.usefixtures("service")
async def test_the_pages_of_one_record_check_its_file_once():
    tool_mod._stored_parts.cache_clear()
    with patch(
        "osprey.services.ariel_search.screen_record.parse_record_list",
        side_effect=parse_record_list,
    ) as parse:
        await _read()
        await _read(part="widgets")

    parse.assert_called_once()


# --- the counts in every view of an entry ------------------------------------------------


@pytest.mark.usefixtures("service")
@pytest.mark.parametrize(
    ("tool", "args"), [(entries_by_ids, {"entry_ids": [ENTRY_ID, "e-2"]}), (browse, {})]
)
async def test_a_listing_has_both_counts_and_no_channel_name(tool, args):
    text = await get_tool_fn(tool)(**args)

    logged, plain = json.loads(text)["entries"]
    assert (logged["record_count"], logged["channel_count"]) == (2, 3)
    assert "record_count" not in plain and "channel_count" not in plain
    assert "SR:A" not in text


async def test_a_whole_entry_describes_its_records_without_channel_names(service):
    text = await get_tool_fn(entry_get)(entry_id=ENTRY_ID)

    entry = json.loads(text)
    assert (entry["record_count"], entry["channel_count"]) == (2, 3)
    assert entry["metadata"]["logbook"] == "Operations"
    records = entry["metadata"]["screen_records"]
    assert [(r["n"], r["screen"]["title"]) for r in records] == [
        (1, "RF overview"),
        (2, "RF overview"),
    ]
    assert "SR:A" not in text
    # The stored entry is untouched.
    assert "channels" in service.entries[ENTRY_ID]["metadata"]["screen_records"][0]


@pytest.mark.usefixtures("service")
async def test_a_whole_entry_without_records_has_no_counts():
    entry = json.loads(await get_tool_fn(entry_get)(entry_id="e-2"))

    assert "record_count" not in entry and "channel_count" not in entry


# --- logging a capture through a draft ----------------------------------------------------


@pytest.fixture(name="drafts")
def drafts_fixture(tmp_path, monkeypatch) -> Path:
    """One draft store for the tool that writes drafts and the page that sends them."""
    store = tmp_path / "drafts"
    monkeypatch.setattr(entry_mod, "_get_drafts_dir", lambda: store)
    monkeypatch.setattr(entry_mod, "_focus_ariel_panel", AsyncMock())
    monkeypatch.setattr(drafts_mod, "_drafts_dir", lambda: store)
    return store


def _capture(root: Path, name: str, record: Any) -> list[str]:
    """A held capture: its record and its picture, as the paths the screenshot tool gives."""
    directory = root / "captures" / name
    directory.mkdir(parents=True)
    (directory / "record.json").write_bytes(record.text.encode())
    (directory / "screen.png").write_bytes(b"\x89PNG " + name.encode())
    return [str(directory / "record.json"), str(directory / "screen.png")]


async def _draft(paths: list[str]) -> str:
    result = await get_tool_fn(entry_create)(subject="Orbit", details="Drift", file_paths=paths)
    return json.loads(result)["draft_id"]


def _submit(draft_id: str, repository: DictRepository) -> tuple[dict[str, Any], list[bytes]]:
    """Send a draft as the compose sheet does; the stored entry and its stored files."""
    stored: dict[str, dict[str, Any]] = {}

    async def store_attachment(*, attachment_id: str, **row: Any) -> None:
        stored[attachment_id] = row

    repository.schema_facts = AsyncMock(return_value=SimpleNamespace(has_copy_state=False))
    repository.store_attachment = store_attachment
    service = MagicMock(repository=repository)
    service.create_entry = AsyncMock(side_effect=NotImplementedError("read-only"))
    app = FastAPI()
    app.include_router(drafts_mod.draft_router)
    app.include_router(routes.router)
    app.state.ariel_service = service
    client = TestClient(app)

    draft = client.get(f"/api/drafts/{draft_id}").json()
    files = []
    for path in draft["attachment_paths"]:
        name = Path(path).name
        file = client.get(f"/api/drafts/{draft_id}/attachments/{name}")
        assert file.status_code == 200, file.text
        files.append(("files", (name, file.content)))
    form = {"subject": draft["subject"], "details": draft["details"]}
    with patch("osprey.services.ariel_search.entry_fields.entry_field_descriptors", lambda _c: []):
        response = client.post(
            "/api/entries/upload",
            data=form | {"metadata": json.dumps(draft["metadata"])},
            files=files,
        )
    assert response.status_code == 200, response.text
    entry = repository.entries[response.json()["entry_id"]]
    return entry, [row["data"] for row in stored.values()]


@pytest.mark.usefixtures("drafts")
async def test_a_draft_submits_its_record_after_the_capture_is_gone(tmp_path, dict_repository):
    draft_id = await _draft(_capture(tmp_path, "one", RECORDS[0]))
    shutil.rmtree(tmp_path / "captures")

    entry, stored = _submit(draft_id, dict_repository)

    assert [d["channels"] for d in entry["metadata"]["screen_records"]] == [["SR:A", "SR:B"]]
    assert stored == [write_record_list(RECORDS[:1]), b"\x89PNG one"]


@pytest.mark.usefixtures("drafts")
async def test_a_draft_with_two_captures_gives_an_entry_with_two_records(tmp_path, dict_repository):
    paths = _capture(tmp_path, "one", RECORDS[0]) + _capture(tmp_path, "two", RECORDS[1])
    draft_id = await _draft(paths)

    entry, stored = _submit(draft_id, dict_repository)

    digests = entry["metadata"]["screen_records"]
    assert [(d["n"], d["channels"]) for d in digests] == [
        (1, ["SR:A", "SR:B"]),
        (2, ["SR:B", "SR:C"]),
    ]
    assert stored == [write_record_list(RECORDS), b"\x89PNG one", b"\x89PNG two"]


async def test_a_draft_that_cannot_be_written_leaves_no_copies(tmp_path, drafts, monkeypatch):
    monkeypatch.setattr(entry_mod, "atomic_write_json", MagicMock(side_effect=OSError("full")))

    with assert_raises_error(error_type="internal_error"):
        await _draft(_capture(tmp_path, "one", RECORDS[0]))

    assert list(drafts.iterdir()) == []


def test_the_draft_tool_says_how_to_log_a_capture():
    text = entry_create.__doc__ if callable(entry_create) else entry_create.description

    assert "record_path" in text and "image_path" in text
