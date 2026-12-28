"""Each agent read of the operator's window on CANOPY yields one activity-history row.

A ``get_screen_record`` call that asks for a new capture without a ``ref`` reads
the operator's window, and reaches CANOPY through the terminal's panel proxy
(the CANOPY agent hop) like every other CANOPY call. The hop observes it beside
``set_workspace``: one row per call, naming the screen or tool when the read succeeded,
the reason when the window was unavailable, ``error`` when the tool failed and
``unanswered`` when the hop never saw its answer. A headless read (``ref``) and
a page of a held capture (``capture``) add nothing, and the reply is relayed
byte for byte either way.
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.interfaces.common_middleware import WebAuthMiddleware
from osprey.interfaces.web_auth import WebCredentials, reset_web_credentials
from osprey.interfaces.web_terminal.routes import proxy
from osprey.interfaces.web_terminal.routes.agent_activity import ACTIVITY_BUFFER_MAX
from osprey.interfaces.web_terminal.routes.workspace_activity import (
    MAX_ROW_TEXT,
    RECORD_TOOL,
    SetWorkspaceObserver,
    record_outcome,
    window_read_calls,
)
from osprey.profiles.sidecar_panels import CANOPY_PANEL_ID
from osprey.registry.web import panel_url_state_attr

from ._proxy_fakes import _FakeStreamResponse

BACKEND_URL = "http://127.0.0.1:9600"
HOP_ROUTE = f"/panel/{CANOPY_PANEL_ID}/mcp"
PANEL_TOKEN = "panel-token-value"
BEARER = {"authorization": f"Bearer {PANEL_TOKEN}", "content-type": "application/json"}
MCP_ACCEPT = "application/json, text/event-stream"

SCREEN = {
    "category": "library",
    "id": "storage-ring/rf",
    "rev": "abc123",
    "title": "Storage ring RF",
    "macros": {"P": "SR"},
    "source": None,
}
ROW_SCREEN = {"category": "library", "id": "storage-ring/rf", "title": "Storage ring RF"}

TOOL_RECORDS = Path(__file__).parents[2] / "services" / "ariel_search" / "fixtures" / "tool-records"


def _call(call_id=7, *, name="get_screen_record", arguments: dict | None = None) -> dict:
    params: dict = {"name": name}
    if arguments is not None:
        params["arguments"] = arguments
    return {"jsonrpc": "2.0", "id": call_id, "method": "tools/call", "params": params}


def _read(screen: dict | None = SCREEN) -> dict:
    header = None if screen is None else {"format": "canopy-screen-record", "screen": screen}
    document: dict = {
        "available": True,
        "capture": {"id": "c-0123456789abcdef"},
        "header": header,
        "channels": ["SR:RF:Fwd"],
    }
    if screen is None:
        document["headerChunks"] = 3
    return document


def _read_tool(name: str = "waveform", *, title: str | None = None, chunked: bool = False) -> dict:
    """The first reply for a tool's record: its header, and its channels as objects."""
    record = json.loads((TOOL_RECORDS / f"{name}.json").read_text())
    items = {part: record.pop(part) for part in ("channels", "curves", "columns")}
    if title is not None:
        record["tool"]["title"] = title
    counts = {"channelCount": len(items["channels"]), "curveCount": len(items["curves"])}
    document: dict = {
        "available": True,
        "capture": {"id": "c-0123456789abcdef", "image_path": "/captures/c.png"},
        "header": None if chunked else {**record, **counts},
        "channels": items["channels"],
    }
    if chunked:
        document["headerChunks"] = 2
    return document


def _unavailable(reason: str, detail: str | None = None) -> dict:
    document: dict = {"available": False, "reason": reason}
    if detail is not None:
        document["detail"] = detail
    return document


def _answer(call_id=7, *, document: dict, structured: bool = True, error=False) -> dict:
    """A FastMCP tool answer: the document as compact text, and as structured content."""
    text = json.dumps(document, separators=(",", ":"))
    result: dict = {"content": [{"type": "text", "text": text}], "isError": error}
    if structured:
        result["structuredContent"] = document
    return {"jsonrpc": "2.0", "id": call_id, "result": result}


def _sse(*messages: dict) -> bytes:
    return b"".join(
        b"event: message\r\ndata: " + json.dumps(m).encode() + b"\r\n\r\n" for m in messages
    )


@pytest.fixture
def hop():
    """The proxy behind the real gate, with the CANOPY sidecar running."""
    reset_web_credentials()
    app = FastAPI()
    app.include_router(proxy.router)
    app.state.custom_panels = []
    setattr(app.state, panel_url_state_attr(CANOPY_PANEL_ID), BACKEND_URL)
    app.state.panel_auth_headers = {}
    app.state.proxy_client = httpx.AsyncClient()
    app.state.agent_activity_buffer = deque(maxlen=ACTIVITY_BUFFER_MAX)
    app.state.web_credentials = WebCredentials(
        operator_secret="operator-secret-value", panel_token=PANEL_TOKEN
    )
    app.add_middleware(WebAuthMiddleware, cookie_name="osprey_terminal_session_8080")
    with TestClient(app, client=("127.0.0.1", 54321)) as client:
        yield app, client
    asyncio.run(app.state.proxy_client.aclose())
    reset_web_credentials()


def _reply_json(app, body: bytes) -> None:
    async def fake_request(**_kwargs):
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    app.state.proxy_client.request = AsyncMock(side_effect=fake_request)
    app.state.proxy_client.send = AsyncMock(side_effect=AssertionError("no stream expected"))


def _reply_stream(app, chunks: tuple[bytes, ...]) -> None:
    app.state.proxy_client.send = AsyncMock(
        return_value=_FakeStreamResponse(
            headers={"content-type": "text/event-stream"}, chunks=chunks
        )
    )
    app.state.proxy_client.request = AsyncMock(side_effect=AssertionError("no buffered expected"))


def _post(client, body: bytes | None = None, *, stream: bool = False) -> httpx.Response:
    """POST *body* (one window read by default) on the hop; *stream* accepts SSE."""
    headers = {**BEARER, "accept": MCP_ACCEPT} if stream else BEARER
    if body is None:
        body = json.dumps(_call(arguments={})).encode()
    return client.post(HOP_ROUTE, headers=headers, content=body)


def _rows(app) -> list[dict]:
    return list(app.state.agent_activity_buffer)


def _record(row: dict) -> dict:
    assert row["type"] == "agent_activity"
    assert row["tool"] == RECORD_TOOL
    assert row["target"]["kind"] == "panel"
    assert row["target"]["panel"] == CANOPY_PANEL_ID
    return row["target"]["record"]


OUTCOMES = [
    pytest.param(_read(), {"status": "read", "screen": ROW_SCREEN}, id="read"),
    pytest.param(_read(None), {"status": "read"}, id="read-header-in-chunks"),
    pytest.param(
        _read_tool(),
        {"status": "read", "tool": {"id": "waveform", "title": "Orbit"}, "mode": "live"},
        id="read-tool",
    ),
    pytest.param(
        _read_tool("trace"),
        {"status": "read", "tool": {"id": "trace", "title": "Beam and cavity"}, "mode": "paused"},
        id="read-tool-paused",
    ),
    pytest.param(
        _read_tool("waveform-from-record"),
        {
            "status": "read",
            "tool": {"id": "waveform", "title": "Turn by turn"},
            "mode": "recorded",
        },
        id="read-tool-recorded",
    ),
    pytest.param(
        _read_tool(chunked=True), {"status": "read", "tool": {}}, id="read-tool-header-in-chunks"
    ),
    pytest.param(
        _unavailable("no_window"), {"status": "unavailable", "reason": "no_window"}, id="no-window"
    ),
    pytest.param(
        _unavailable("window_hidden"),
        {"status": "unavailable", "reason": "window_hidden"},
        id="window-hidden",
    ),
    pytest.param(
        _unavailable("not_a_screen"),
        {"status": "unavailable", "reason": "not_a_screen"},
        id="not-a-screen",
    ),
    pytest.param(
        _unavailable("screen_failed", "load error"),
        {"status": "unavailable", "reason": "screen_failed"},
        id="screen-failed",
    ),
    pytest.param(
        _unavailable("capture_failed"),
        {"status": "unavailable", "reason": "capture_failed"},
        id="capture-failed",
    ),
    pytest.param(
        _unavailable("workspace_off"),
        {"status": "unavailable", "reason": "workspace_off"},
        id="workspace-off",
    ),
    pytest.param(
        _unavailable("no_answer"), {"status": "unavailable", "reason": "no_answer"}, id="no-answer"
    ),
]


@pytest.mark.no_auth_seam
class TestEachWindowReadYieldsOneRow:
    @pytest.mark.parametrize(("document", "outcome"), OUTCOMES)
    def test_window_read_json_reply_yields_one_row(self, hop, document, outcome):
        app, client = hop
        reply = json.dumps(_answer(document=document)).encode()
        _reply_json(app, reply)

        resp = _post(client)

        assert resp.status_code == 200
        assert resp.content == reply
        [row] = _rows(app)
        assert _record(row) == outcome

    @pytest.mark.parametrize(("document", "outcome"), OUTCOMES)
    def test_window_read_streamed_reply_yields_one_row(self, hop, document, outcome):
        app, client = hop
        progress = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}
        stream = _sse(progress, _answer(document=document))
        chunks = (stream[:40], stream[40:-3], stream[-3:])
        _reply_stream(app, chunks)

        resp = _post(client, stream=True)

        assert resp.status_code == 200
        assert resp.content == stream
        [row] = _rows(app)
        assert _record(row) == outcome

    def test_window_read_with_no_arguments_at_all_is_a_window_read(self, hop):
        app, client = hop
        _reply_json(app, json.dumps(_answer(document=_read())).encode())

        _post(client, json.dumps(_call()).encode())

        [row] = _rows(app)
        assert _record(row)["status"] == "read"

    def test_window_read_with_null_ref_and_capture_is_a_window_read(self, hop):
        app, client = hop
        _reply_json(app, json.dumps(_answer(document=_read())).encode())

        _post(client, json.dumps(_call(arguments={"ref": None, "capture": None})).encode())

        [row] = _rows(app)
        assert _record(row)["status"] == "read"

    def test_window_read_answer_read_from_text_content_alone(self, hop):
        app, client = hop
        _reply_json(app, json.dumps(_answer(document=_read(), structured=False)).encode())

        _post(client)

        [row] = _rows(app)
        assert _record(row) == {"status": "read", "screen": ROW_SCREEN}

    def test_window_read_tool_error_reads_error(self, hop):
        app, client = hop
        reply = _answer(document={}, structured=False, error=True)
        reply["result"]["content"] = [{"type": "text", "text": "browser crashed"}]
        _reply_json(app, json.dumps(reply).encode())

        _post(client)

        [row] = _rows(app)
        assert _record(row) == {"status": "error"}

    def test_window_read_jsonrpc_error_reads_error(self, hop):
        app, client = hop
        error = {"jsonrpc": "2.0", "id": 7, "error": {"code": -32602, "message": "bad"}}
        _reply_json(app, json.dumps(error).encode())

        _post(client)

        [row] = _rows(app)
        assert _record(row) == {"status": "error"}

    def test_window_read_unreachable_upstream_reads_unanswered(self, hop):
        app, client = hop
        app.state.proxy_client.request = AsyncMock(side_effect=httpx.ConnectError("refused"))

        resp = _post(client)

        assert resp.status_code == 502
        [row] = _rows(app)
        assert _record(row) == {"status": "unanswered"}

    def test_window_read_stream_ending_before_the_answer_reads_unanswered(self, hop):
        app, client = hop
        progress = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}
        _reply_stream(app, (_sse(progress),))

        _post(client, stream=True)

        [row] = _rows(app)
        assert _record(row) == {"status": "unanswered"}

    def test_window_read_odd_reason_is_not_shown(self, hop):
        app, client = hop
        _reply_json(app, json.dumps(_answer(document=_unavailable("<b>Bad</b>"))).encode())

        _post(client)

        [row] = _rows(app)
        assert _record(row) == {"status": "unavailable"}

    def test_window_read_screen_strings_are_capped(self, hop):
        app, client = hop
        long = {**SCREEN, "title": "T" * (MAX_ROW_TEXT * 4), "id": "x" * (MAX_ROW_TEXT * 2)}
        _reply_json(app, json.dumps(_answer(document=_read(long))).encode())

        _post(client)

        [row] = _rows(app)
        screen = _record(row)["screen"]
        assert screen["title"] == "T" * MAX_ROW_TEXT
        assert screen["id"] == "x" * MAX_ROW_TEXT

    def test_window_read_tool_strings_are_capped(self, hop):
        app, client = hop
        document = _read_tool(title="T" * (MAX_ROW_TEXT * 4))
        _reply_json(app, json.dumps(_answer(document=document)).encode())

        _post(client)

        [row] = _rows(app)
        assert _record(row)["tool"]["title"] == "T" * MAX_ROW_TEXT

    def test_window_read_tool_reply_that_is_cut_off_reads_unanswered(self, hop):
        app, client = hop
        reply = json.dumps(_answer(document=_read_tool())).encode()[:-20]
        _reply_json(app, reply)

        resp = _post(client)

        assert resp.content == reply
        [row] = _rows(app)
        assert _record(row) == {"status": "unanswered"}

    def test_window_read_and_set_workspace_in_one_batch_yield_a_row_each(self, hop):
        app, client = hop
        workspace = {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {"name": "set_workspace", "arguments": {"commands": [{"cmd": "close_all"}]}},
        }
        batch_answer = {
            "jsonrpc": "2.0",
            "id": 8,
            "result": {"structuredContent": {"batch": {"status": "done"}}, "content": []},
        }
        body = json.dumps([_call(arguments={}), workspace]).encode()
        _reply_json(app, json.dumps([_answer(document=_read()), batch_answer]).encode())

        _post(client, body)

        rows = {row["tool"]: row for row in _rows(app)}
        assert set(rows) == {RECORD_TOOL, "set_workspace"}
        assert _record(rows[RECORD_TOOL])["status"] == "read"
        assert rows["set_workspace"]["target"]["workspace"]["status"] == "done"


@pytest.mark.no_auth_seam
class TestOtherReadsAddNoRow:
    @pytest.mark.parametrize(
        "arguments",
        [
            pytest.param({"ref": "library/storage-ring/rf"}, id="headless"),
            pytest.param({"ref": "library/storage-ring/rf", "macros": {"P": "SR"}}, id="macros"),
            pytest.param({"capture": "c-0123456789abcdef", "part": "widgets"}, id="page"),
            pytest.param(
                {"capture": "c-0123456789abcdef", "part": "channels", "offset": 50},
                id="page-offset",
            ),
        ],
    )
    def test_headless_read_and_page_read_add_no_row(self, hop, arguments):
        app, client = hop
        reply = json.dumps(_answer(document=_read())).encode()
        _reply_json(app, reply)

        resp = _post(client, json.dumps(_call(arguments=arguments)).encode())

        assert resp.status_code == 200
        assert resp.content == reply
        assert _rows(app) == []

    def test_a_notification_of_the_tool_adds_no_row(self, hop):
        app, client = hop
        _reply_json(app, b"")
        call = _call(arguments={})
        del call["id"]

        _post(client, json.dumps(call).encode())

        assert _rows(app) == []


class TestWindowReadPieces:
    def test_window_read_calls_pick_only_window_reads(self):
        body = json.dumps(
            [
                _call(1, arguments={}),
                _call(2, arguments={"ref": "library/x"}),
                _call(3, arguments={"capture": "c-1", "part": "writes"}),
                _call(4, name="screenshot", arguments={}),
                _call(5),
            ]
        ).encode()
        assert sorted(window_read_calls(body)) == ["1", "5"]

    def test_window_read_calls_of_garbage_are_empty(self):
        assert window_read_calls(b"") == {}
        assert window_read_calls(b"\xff not json") == {}
        assert window_read_calls(b"[1, 2]") == {}

    def test_record_outcome_of_a_document_without_available_is_error(self):
        message = _answer(document={"something": "else"})
        assert record_outcome(message) == {"status": "error"}

    @pytest.mark.parametrize("tool", [None, "waveform", {"id": 5, "title": ["x"]}])
    def test_record_outcome_of_a_tool_the_header_does_not_name(self, tool):
        header = {"kind": "tool", "tool": tool, "mode": {"not": "text"}}
        message = _answer(document={"available": True, "header": header, "channels": []})
        assert record_outcome(message) == {"status": "read", "tool": {}}

    def test_window_read_observer_records_once_and_never_raises(self):
        class _State:
            agent_activity_buffer = deque()

        class _App:
            state = _State()

        class _Request:
            app = _App()

        observer = SetWorkspaceObserver(
            _Request(), {}, reads=window_read_calls(json.dumps(_call(arguments={})).encode())
        )
        observer.begin("text/event-stream")
        observer.feed(b"data: \xff\xfe not json\n\n")
        observer.feed(_sse(_answer(document=_unavailable("no_window"))))
        observer.close()
        observer.close()
        observer.feed(_sse(_answer(document=_read())))

        [row] = _Request.app.state.agent_activity_buffer
        assert row["target"]["record"] == {"status": "unavailable", "reason": "no_window"}
