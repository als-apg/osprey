"""Tests for the REST chat endpoint (`routes/chat.py`).

Task 1.4 (strip-for-chat): `_strip_for_chat` is the wire filter applied to every
event before it reaches the chat API client. The chat renders tool traces,
thinking and approval cards, so those payloads pass through, bounded: a tool
input's long strings are cut to 2000 characters, and a tool result travels as
its preview. What the filter drops is the cost and turn count of a ``result``;
its outcome, duration and frame number stay.

The table below is anchored to the real event shapes produced by
`_event_to_wire` in ``operator_session.py`` (text / thinking / tool_use /
result / system / error), a ``tool_result`` shape, the ``context`` frame sent as
a response ends, plus the ``session_reset`` marker the control routes emit — so
a change to those shapes that this filter should react to will surface here.

Later tasks (chat-stream-route, chat-control-routes, integration) append their
own route-level test classes to this module.
"""

from __future__ import annotations

import asyncio
import contextlib
import json as _json
import re
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from claude_agent_sdk import (
    CLIConnectionError,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import osprey.interfaces.web_terminal.routes.chat as chat_module
import osprey.interfaces.web_terminal.session_handoff as handoff_module
from osprey.audit.envelope import POSTURE_SOURCE_LIVE, POSTURE_SOURCE_PROCESS
from osprey.audit.posture import posture_source
from osprey.interfaces.web_terminal.chat_session_pool import ChatCapacityError
from osprey.interfaces.web_terminal.operator_session import (
    POSTURE_SESSION_ENV,
    POSTURE_SOURCE_ENV,
    OperatorRegistry,
    OperatorSession,
    TurnSilenceTimeout,
    is_terminal_event,
    mark_turn_end,
)
from osprey.interfaces.web_terminal.pty_manager import PtyRegistry
from osprey.interfaces.web_terminal.routes.chat import _strip_for_chat
from tests.interfaces.web_terminal._fakes import (
    assistant_message,
    result_message,
    sdk_seam,
    user_message,
)


@pytest.fixture(autouse=True)
def transcripts_on_disk():
    """The transcripts the hand-off door believes exist, empty by default.

    Every turn now goes through ``acquire_surface``, which decides what a new
    child resumes by listing the transcripts under the app's project. These
    tests run against whatever that project directory really holds, so the
    listing is pinned here instead. A test that wants a key to resume adds its
    id to the yielded set.
    """
    ids: set[str] = set()
    with patch.object(handoff_module, "_transcripts_on_disk", lambda app: set(ids)):
        yield ids


# ---- Representative events, one per type `_event_to_wire` can emit. ----
# Each entry: (label, input_event, expected_output_event).
_STRIP_CASES = [
    (
        "text_passes_through",
        {"type": "text", "content": "hello world"},
        {"type": "text", "content": "hello world"},
    ),
    (
        "thinking_passes_through",
        {"type": "thinking", "content": "internal reasoning"},
        {"type": "thinking", "content": "internal reasoning"},
    ),
    (
        # An omitted block reaches the chat as written; the renderer draws nothing for it.
        "omitted_thinking_passes_through_empty",
        {"type": "thinking", "content": "", "parent_tool_use_id": None},
        {"type": "thinking", "content": "", "parent_tool_use_id": None},
    ),
    (
        "tool_use_keeps_its_input",
        {
            "type": "tool_use",
            "tool_name": "Channel Read",
            "tool_name_raw": "mcp__osprey__channel_read",
            "tool_use_id": "tu_1",
            "input": {"channel": "SR:BPM:1", "secret": "value"},
        },
        {
            "type": "tool_use",
            "tool_name": "Channel Read",
            "tool_name_raw": "mcp__osprey__channel_read",
            "tool_use_id": "tu_1",
            "input": {"channel": "SR:BPM:1", "secret": "value"},
        },
    ),
    (
        "tool_use_clips_long_input_strings",
        {
            "type": "tool_use",
            "tool_name": "Python Execute",
            "tool_name_raw": "mcp__python__execute",
            "tool_use_id": "tu_2",
            "input": {"code": "x" * 2500, "notes": ["y" * 2000, "z"]},
        },
        {
            "type": "tool_use",
            "tool_name": "Python Execute",
            "tool_name_raw": "mcp__python__execute",
            "tool_use_id": "tu_2",
            # Cut to 2000 characters and marked; a string at the limit is left whole.
            "input": {"code": "x" * 2000 + "…", "notes": ["y" * 2000, "z"]},
        },
    ),
    (
        "permission_request_clips_long_input_strings",
        {
            "type": "permission_request",
            "request_id": "r1",
            "kind": "tool",
            "input": {"command": "w" * 2100},
        },
        {
            "type": "permission_request",
            "request_id": "r1",
            "kind": "tool",
            "input": {"command": "w" * 2000 + "…"},
        },
    ),
    (
        "tool_result_drops_content_keeps_is_error",
        {
            "type": "tool_result",
            "tool_use_id": "tu_1",
            "content": "large result body",
            "is_error": False,
        },
        {"type": "tool_result", "tool_use_id": "tu_1", "is_error": False},
    ),
    (
        "result_keeps_outcome_and_duration_drops_cost_and_turns",
        {
            "type": "result",
            "is_error": False,
            "total_cost_usd": 0.0123,
            "duration_ms": 4567,
            "num_turns": 3,
            "seq": 9,
        },
        {"type": "result", "is_error": False, "duration_ms": 4567, "seq": 9, "ends_turn": True},
    ),
    (
        "result_drops_the_conversation_id",
        {"type": "result", "is_error": False, "session_id": "sess-child", "seq": 4},
        {"type": "result", "is_error": False, "seq": 4, "ends_turn": True},
    ),
    (
        "result_error_keeps_is_error_true",
        {
            "type": "result",
            "is_error": True,
            "total_cost_usd": 0.5,
            "duration_ms": 10,
            "num_turns": 1,
            "seq": 2,
        },
        {"type": "result", "is_error": True, "duration_ms": 10, "seq": 2, "ends_turn": True},
    ),
    (
        "system_init_keeps_the_model_drops_the_conversation_id",
        {
            "type": "system",
            "subtype": "init",
            "session_id": "sess-child",
            "model": "claude-sonnet-4-5",
            "seq": 1,
        },
        {"type": "system", "subtype": "init", "model": "claude-sonnet-4-5", "seq": 1},
    ),
    (
        "system_agent_done_keeps_what_the_chip_reads",
        {
            "type": "system",
            "subtype": "agent_done",
            "tool_use_id": "tu_9",
            "status": "completed",
            "summary": "done",
        },
        {
            "type": "system",
            "subtype": "agent_done",
            "tool_use_id": "tu_9",
            "status": "completed",
            "summary": "done",
        },
    ),
    (
        "system_background_wait_drops_the_task_count",
        {"type": "system", "subtype": "background_wait", "tasks": 2},
        {"type": "system", "subtype": "background_wait"},
    ),
    (
        "error_passes_through_marked_as_the_turn_end",
        {
            "type": "error",
            "message": "boom",
            "error_type": "ClaudeSDKError",
        },
        {
            "type": "error",
            "message": "boom",
            "error_type": "ClaudeSDKError",
            "ends_turn": True,
        },
    ),
    (
        "session_reset_passes_through",
        {"type": "session_reset"},
        {"type": "session_reset"},
    ),
    (
        "context_keeps_the_window_drops_any_cost",
        {
            "type": "context",
            "used_tokens": 5,
            "window_tokens": 10,
            "percent": 50,
            "seq": 3,
            "apiUsage": {"total_cost_usd": 9.0},
        },
        {"type": "context", "used_tokens": 5, "window_tokens": 10, "percent": 50, "seq": 3},
    ),
    (
        "tool_result_list_content_error_keeps_is_error",
        {
            "type": "tool_result",
            "tool_use_id": "tu_x",
            "content": [{"type": "text", "text": "..."}],
            "is_error": True,
        },
        {"type": "tool_result", "tool_use_id": "tu_x", "is_error": True},
    ),
    (
        "unknown_type_passes_through",
        {"type": "keepalive", "extra": 1},
        {"type": "keepalive", "extra": 1},
    ),
]


class TestStripForChat:
    """`_strip_for_chat`: per-type key survival + no-mutation contract."""

    @pytest.mark.parametrize(
        "input_event,expected",
        [(inp, exp) for _label, inp, exp in _STRIP_CASES],
        ids=[label for label, _inp, _exp in _STRIP_CASES],
    )
    def test_exact_surviving_keys(self, input_event, expected):
        """Each event type keeps exactly the expected keys and values."""
        assert _strip_for_chat(input_event) == expected

    @pytest.mark.parametrize(
        "input_event",
        [inp for _label, inp, _exp in _STRIP_CASES],
        ids=[label for label, _inp, _exp in _STRIP_CASES],
    )
    def test_does_not_mutate_input(self, input_event):
        """The filter never mutates its argument."""
        import copy

        before = copy.deepcopy(input_event)
        _strip_for_chat(input_event)
        assert input_event == before

    def test_system_fields_are_the_ones_the_chat_reads(self):
        """The ``system`` allowlist is exactly what the chat reads, plus ``seq``.

        ``chat-system.js`` draws the frames and ``chat-context.js`` reads the
        model off ``init``. A field the chat starts reading must be added to
        the wire, and a field it stops reading must leave it.
        """
        js_dir = Path(chat_module.__file__).parents[1] / "static" / "js"
        read: set[str] = set()
        for name in ("chat-system.js", "chat-context.js"):
            js = (js_dir / name).read_text(encoding="utf-8")
            read |= set(re.findall(r"\bevent\.([a-z_]+)", js))
        assert chat_module._CHAT_FRAME_FIELDS["system"] == read | {"type", "seq"}

    def test_the_conversation_id_rides_no_frame(self):
        """The child's conversation id is declared on no reduced frame type."""
        for etype, fields in chat_module._CHAT_FRAME_FIELDS.items():
            assert "session_id" not in fields, etype

    def test_a_bottomless_input_is_cut_at_a_depth_the_wire_can_carry(self):
        """A tool input nested past any sane depth cannot end the stream that carries it."""
        nested: object = "leaf"
        for _ in range(2000):
            nested = [nested]
        stripped = _strip_for_chat({"type": "tool_use", "input": {"deep": nested, "k": {"a": 1}}})
        wire = _json.dumps(stripped)
        assert "leaf" not in wire
        assert "[…]" in _json.dumps(stripped, ensure_ascii=False)
        assert stripped["input"]["k"] == {"a": 1}


# ---- Route-level smoke tests for the SSE branch (task chat-stream-route) ----
#
# These are intentionally light — they exercise the wire contract of the SSE
# branch (session_reset gating, per-event strip, guard release, and the
# 409/429/422/503 status map). The full scenario matrix lives in task
# chat-route-integration-tests.


class _FakeAgent:
    """Stands in for the runner's session; records signal-only `interrupt()` calls."""

    def __init__(self):
        self.interrupts = 0
        self.models: list[str] = []

    async def interrupt(self):
        self.interrupts += 1

    async def set_model(self, model):
        self.models.append(model)


class _FakeChatSession(OperatorSession):
    """OperatorSession with a preloaded queue instead of an agent runner.

    Inherits the real turn guard and ``run_turn`` machine; only the transport
    (``send_prompt``) and the quiesce side effect are replaced, with counters.
    """

    def __init__(self, events):
        super().__init__(cwd="/tmp")
        # A session the pools consider live: ``is_active`` is what the
        # hand-off door reads to tell a pooled chat from a corpse.
        self._started = True
        self._events = list(events)
        self.quiesce_calls = 0
        self.release_calls = 0
        self.prompts: list[str] = []
        # An open runner scope over the stand-in: the session reads as live
        # and forwards interrupts to it.
        self._agent = _FakeAgent()
        self._agent_scope = AsyncExitStack()

    def release_turn(self, token: int) -> bool:
        self.release_calls += 1
        return super().release_turn(token)

    async def send_prompt(self, prompt: str) -> None:
        self.prompts.append(prompt)
        for event in self._events:
            await self._queue.put(event)

    def spawn_quiesce(self):
        self.quiesce_calls += 1
        return asyncio.get_event_loop().create_task(asyncio.sleep(0))


class _FakeChatPool:
    """The pool face the hand-off door inspects, backed by ``_FakeRegistry``."""

    def __init__(self, registry):
        self._registry = registry

    def get(self, chat_id):
        return self._registry.pooled.get(chat_id)

    def has_key(self, chat_id):
        return chat_id in self._registry.pooled

    async def terminate(self, chat_id):
        return self._registry.pooled.pop(chat_id, None)


class _FakeRegistry:
    """A chat registry double, plus the pool view ``acquire_surface`` reads.

    ``pooled_key`` seeds the pool with *session* under that key, which is how
    a test says "this chat is already live": the hand-off hands it back and
    nothing is spawned. Left unset, the key holds nothing and the route's
    spawn callback creates the session — the only path that still reaches
    ``get_or_create_chat_session``.
    """

    def __init__(self, session=None, pooled_key=None, capacity=False):
        self._session = session
        self._capacity = capacity
        self.calls: list[str] = []
        self.terminated: list[str] = []
        self.resume_ids: list[str | None] = []
        self.pooled: dict[str, object] = {}
        if pooled_key is not None:
            self.pooled[pooled_key] = session
        self.chats = _FakeChatPool(self)

    async def get_or_create_chat_session(self, chat_id, _cwd, _env, *, resume_id=None):
        self.calls.append(chat_id)
        self.resume_ids.append(resume_id)
        if self._capacity:
            raise ChatCapacityError("all busy")
        self.pooled[chat_id] = self._session
        return self._session, False

    def get_chat_session(self, _chat_id):
        return self._session

    async def terminate_chat_session(self, chat_id):
        self.terminated.append(chat_id)


def _make_chat_app(registry, turn_timeout_s=5) -> FastAPI:
    app = FastAPI()
    app.include_router(chat_module.router)
    app.state.project_cwd = "/tmp"
    app.state.operator_registry = registry
    app.state.chat_turn_timeout_s = turn_timeout_s
    _seed_handoff_state(app.state)
    return app


def _seed_handoff_state(state) -> None:
    """The app state ``acquire_surface`` reads beyond the chat pool.

    An empty PTY registry (no terminal holds these keys), and a transcript map
    that is already loaded so no key resolution reaches the agent-data root.
    """
    state.pty_registry = PtyRegistry()
    state.transcript_map = {}
    state.transcript_map_provisional = False


async def _connected() -> bool:
    """A client that is still there; the channel probe every request needs."""
    return False


def _data_frames(text: str) -> list[dict]:
    """Parse the JSON payloads of `data:` SSE frames from a buffered response."""
    return [
        _json.loads(line[len("data: ") :])
        for line in text.splitlines()
        if line.startswith("data: ")
    ]


class TestChatStreamRoute:
    """SSE branch: wire contract + status map."""

    def test_new_session_emits_session_reset_then_release(self):
        session = _FakeChatSession(
            [
                {"type": "text", "content": "hi"},
                {
                    "type": "result",
                    "is_error": False,
                    "total_cost_usd": 0.1,
                    "duration_ms": 900,
                    "num_turns": 1,
                    "seq": 4,
                },
            ]
        )
        registry = _FakeRegistry(session=session)
        client = TestClient(_make_chat_app(registry))

        resp = client.post("/api/chat", json={"prompt": "hello", "chat_id": "c1"})
        assert resp.status_code == 200
        frames = _data_frames(resp.text)

        assert frames[0] == {"type": "session_reset"}
        assert {"type": "text", "content": "hi"} in frames
        # The result keeps its outcome, duration and frame number; cost never reaches the client.
        assert {
            "type": "result",
            "is_error": False,
            "duration_ms": 900,
            "seq": 4,
            "ends_turn": True,
        } in frames
        assert all("total_cost_usd" not in f and "num_turns" not in f for f in frames)
        # Terminal exit releases the guard and does not quiesce.
        assert session.release_calls >= 1
        assert session.in_flight is False
        assert session.quiesce_calls == 0

    def test_a_prompt_sent_while_a_turn_runs_is_queued(self):
        session = _FakeChatSession([{"type": "result", "is_error": False}])
        session.acquire_turn()  # a turn is already held
        registry = _FakeRegistry(session=session, pooled_key="c1")
        client = TestClient(_make_chat_app(registry))

        resp = client.post("/api/chat", json={"prompt": "x", "chat_id": "c1"})

        assert resp.status_code == 202
        queued = resp.json()["queued"]
        assert (queued["text"], queued["state"]) == ("x", "queued")
        assert session.prompts == []  # no turn of its own
        assert client.get("/api/chat/c1/queue").json() == {"items": [queued]}

    def test_a_slash_command_sent_while_a_turn_runs_is_refused_with_its_reason(self):
        session = _FakeChatSession([{"type": "result", "is_error": False}])
        session.acquire_turn()
        client = TestClient(_make_chat_app(_FakeRegistry(session=session, pooled_key="c1")))

        resp = client.post("/api/chat", json={"prompt": "/compact", "chat_id": "c1"})

        assert resp.status_code == 409
        assert resp.json()["detail"]["error"] == "command_needs_idle"
        assert session.queued == []

    def test_a_queue_only_prompt_that_finds_no_turn_starts_none(self):
        session = _FakeChatSession([{"type": "result", "is_error": False}])
        client = TestClient(_make_chat_app(_FakeRegistry(session=session, pooled_key="c1")))

        resp = client.post("/api/chat", json={"prompt": "x", "chat_id": "c1", "queue_only": True})

        assert resp.status_code == 409
        assert resp.json()["detail"]["error"] == "no_turn_running"
        assert session.prompts == []

    def test_a_queued_prompt_is_taken_back_once(self):
        session = _FakeChatSession([{"type": "result", "is_error": False}])
        session.acquire_turn()
        client = TestClient(_make_chat_app(_FakeRegistry(session=session, pooled_key="c1")))
        queued = client.post("/api/chat", json={"prompt": "x", "chat_id": "c1"}).json()["queued"]

        first = client.delete(f"/api/chat/c1/queue/{queued['id']}")
        again = client.delete(f"/api/chat/c1/queue/{queued['id']}")

        assert first.status_code == 200
        assert first.json()["item"]["text"] == "x"
        assert again.status_code == 404
        assert again.json()["detail"]["error"] == "not_queued"
        assert client.get("/api/chat/c1/queue").json() == {"items": []}

    def test_an_accepted_prompt_marks_the_files_it_carries_as_sent(self, tmp_path, monkeypatch):
        """The attachment block's paths under this chat's uploads go into its sent manifest,
        so the sweep keeps them; the agent reads them from the conversation later."""
        from osprey.interfaces.web_terminal.routes import chat_attachments

        monkeypatch.setattr(
            chat_attachments, "resolve_agent_data_root", lambda app=None: str(tmp_path)
        )
        chat = "aaaaaaaa-1111-2222-3333-444444444444"
        chat_dir = tmp_path / "uploads" / chat
        chat_dir.mkdir(parents=True)
        stored = chat_dir / "0123456789abcdef-panel.png"
        stored.write_bytes(b"png")
        session = _FakeChatSession([{"type": "result", "is_error": False}])
        client = TestClient(_make_chat_app(_FakeRegistry(session=session)))
        prompt = (
            "What is this?\n\nAttached files (read them with the Read tool):\n"
            f"- {stored} (image/png, 3 B)"
        )

        resp = client.post("/api/chat", json={"prompt": prompt, "chat_id": chat})

        assert resp.status_code == 200
        manifest = _json.loads((chat_dir / chat_attachments.SENT_MANIFEST).read_text())
        assert manifest == {"sent": [stored.name]}

    def test_empty_prompt_returns_422(self):
        registry = _FakeRegistry(session=_FakeChatSession([]))
        client = TestClient(_make_chat_app(registry))

        resp = client.post("/api/chat", json={"prompt": "   ", "chat_id": "c1"})
        assert resp.status_code == 422

    def test_sdk_unavailable_returns_503(self, monkeypatch):
        monkeypatch.setattr(chat_module, "HAS_SDK", False)
        registry = _FakeRegistry(session=_FakeChatSession([]))
        client = TestClient(_make_chat_app(registry))

        resp = client.post("/api/chat", json={"prompt": "x", "chat_id": "c1"})
        assert resp.status_code == 503

    async def test_a_failed_submit_names_the_agent_sdk_error_on_the_wire(self):
        with _seam(_clean_responder(), query_error=CLIConnectionError("closed")):
            registry = OperatorRegistry()
            req = _req(registry)

            resp = await chat_module.chat(req, chat_module.ChatRequest(prompt="p", chat_id="c"))
            frames = await _collect_sse(resp)

            errors = [f for f in frames if f.get("type") == "error"]
            assert errors
            assert errors[-1]["error_type"] == "CLIConnectionError"
            assert errors[-1]["message"] == "closed"
            await registry.cleanup_all()

    @pytest.mark.parametrize(
        "raised",
        [TurnSilenceTimeout("silent"), RuntimeError("boom")],
        ids=["silence-timeout", "exception"],
    )
    def test_the_route_made_error_frames_end_the_turn(self, raised):
        """The frames the route makes itself, not the session, end the turn on the wire."""

        class _RaisingSession(_FakeChatSession):
            async def run_turn(self, *_args, **_kwargs):
                raise raised
                yield  # an async generator that raises on its first step

        session = _RaisingSession([])
        client = TestClient(_make_chat_app(_FakeRegistry(session=session)))

        frames = _data_frames(client.post("/api/chat", json={"prompt": "x", "chat_id": "c1"}).text)

        assert frames[-1]["type"] == "error"
        assert frames[-1]["ends_turn"] is True


class TestChatBufferedRoute:
    """Buffered branch (`stream=false`): reduced payload + guard discipline."""

    def test_new_session_prepends_session_reset_and_reduces_payload(self):
        session = _FakeChatSession(
            [
                {"type": "text", "content": "hello "},
                {"type": "text", "content": "world"},
                {
                    "type": "result",
                    "is_error": False,
                    "total_cost_usd": 0.9,
                    "num_turns": 2,
                    "duration_ms": 300,
                    "seq": 3,
                },
            ]
        )
        registry = _FakeRegistry(session=session)
        client = TestClient(_make_chat_app(registry))

        resp = client.post(
            "/api/chat", params={"stream": "false"}, json={"prompt": "hi", "chat_id": "c1"}
        )
        assert resp.status_code == 200
        payload = resp.json()

        # Top-level keys reduced to exactly {text, events, is_error} (no error).
        assert set(payload) == {"text", "events", "is_error"}
        assert payload["text"] == "hello world"
        assert payload["is_error"] is False
        # session_reset prepended; the result keeps its outcome, duration and frame number.
        events = payload["events"]
        assert events[0] == {"type": "session_reset"}
        assert {
            "type": "result",
            "is_error": False,
            "duration_ms": 300,
            "seq": 3,
            "ends_turn": True,
        } in events
        # Cost and turn counts never reach the chat client.
        for event in payload["events"]:
            assert "total_cost_usd" not in event and "num_turns" not in event
        # Terminal exit released the guard, no quiesce.
        assert session.in_flight is False
        assert session.quiesce_calls == 0

    def test_terminal_error_returns_500_with_error_key(self):
        session = _FakeChatSession(
            [{"type": "error", "message": "boom", "error_type": "ClaudeSDKError"}]
        )
        registry = _FakeRegistry(session=session, pooled_key="c1")
        client = TestClient(_make_chat_app(registry))

        resp = client.post(
            "/api/chat", params={"stream": "false"}, json={"prompt": "hi", "chat_id": "c1"}
        )
        assert resp.status_code == 500
        payload = resp.json()
        assert set(payload) == {"text", "events", "is_error", "error"}
        assert payload["is_error"] is True
        assert payload["error"] == "boom"

    @pytest.mark.parametrize(
        "frame,expected",
        [
            ({"type": "error", "message": "", "error_type": "ClaudeSDKError"}, "ClaudeSDKError"),
            ({"type": "error", "error_type": "AgentExited"}, "AgentExited"),
        ],
        ids=["empty_message_names_the_type", "missing_message_names_the_type"],
    )
    def test_terminal_error_without_text_names_its_type(self, frame, expected):
        """An error frame with no message reports its type, never a placeholder."""
        session = _FakeChatSession([frame])
        registry = _FakeRegistry(session=session, pooled_key="c1")
        client = TestClient(_make_chat_app(registry))

        resp = client.post(
            "/api/chat", params={"stream": "false"}, json={"prompt": "hi", "chat_id": "c1"}
        )
        assert resp.status_code == 500
        assert resp.json()["error"] == expected

    def test_terminal_error_with_no_reason_reports_only_the_failure(self):
        """Neither text nor type: the payload says it failed and makes up no reason."""
        session = _FakeChatSession([{"type": "error", "message": "  ", "error_type": ""}])
        registry = _FakeRegistry(session=session, pooled_key="c1")
        client = TestClient(_make_chat_app(registry))

        resp = client.post(
            "/api/chat", params={"stream": "false"}, json={"prompt": "hi", "chat_id": "c1"}
        )
        assert resp.status_code == 500
        payload = resp.json()
        assert payload["is_error"] is True
        assert "error" not in payload
        assert "Unknown error" not in resp.text


class TestChatHandoffMapping:
    """What the hand-off door raises, and what the client is told.

    Every refusal reaches the client as a status plus a machine-readable
    ``error`` slug, because that slug is what ``chat.js`` branches on to
    choose its copy and whether to offer a retry.
    """

    def _refusing_app(self, exc):
        """A chat app whose acquire always fails with *exc*."""
        registry = _FakeRegistry(session=_FakeChatSession([]))
        app = _make_chat_app(registry)

        async def refuse(*args, **kwargs):
            raise exc

        return app, patch.object(chat_module, "acquire_surface", refuse)

    @pytest.mark.parametrize(
        ("refusal", "status", "slug"),
        [
            (handoff_module.HandoffRefused.needs_interrupt, 409, "handoff_needs_interrupt"),
            (handoff_module.HandoffRefused.outgoing_still_running, 503, "outgoing_still_running"),
        ],
        ids=["needs-interrupt", "outgoing-still-running"],
    )
    def test_a_refusal_maps_to_its_status_and_slug(self, refusal, status, slug):
        app, patched = self._refusing_app(refusal("c1"))
        with patched, TestClient(app) as client:
            resp = client.post("/api/chat", json={"prompt": "x", "chat_id": "c1"})

        assert resp.status_code == status
        assert resp.json()["detail"]["error"] == slug

    def test_a_vanished_premise_is_503_with_its_slug(self):
        app, patched = self._refusing_app(handoff_module.HandoffError.vanished("c1", "terminal"))
        with patched, TestClient(app) as client:
            resp = client.post("/api/chat", json={"prompt": "x", "chat_id": "c1"})

        assert resp.status_code == 503
        assert resp.json()["detail"]["error"] == "outgoing_vanished"

    def test_a_client_that_hung_up_gets_no_stream(self):
        """``ChannelClosed`` is not an error to report — there is nobody to report it to."""
        app, patched = self._refusing_app(handoff_module.ChannelClosed())
        with patched, TestClient(app) as client:
            resp = client.post("/api/chat", json={"prompt": "x", "chat_id": "c1"})

        assert resp.status_code == 204
        assert resp.content == b""


class TestChatResumesTheKeysTranscript:
    """The transcript the key points at is what the new chat child opens."""

    def test_the_resume_id_reaches_the_pool_and_suppresses_the_reset(self, transcripts_on_disk):
        transcripts_on_disk.add("c1")
        session = _FakeChatSession([{"type": "result", "is_error": False}])
        registry = _FakeRegistry(session=session)
        client = TestClient(_make_chat_app(registry))

        frames = _data_frames(client.post("/api/chat", json={"prompt": "x", "chat_id": "c1"}).text)

        assert registry.resume_ids == ["c1"]
        assert all(f.get("type") != "session_reset" for f in frames)

    def test_a_key_with_no_transcript_starts_fresh_under_the_key(self):
        session = _FakeChatSession([{"type": "result", "is_error": False}])
        registry = _FakeRegistry(session=session)
        client = TestClient(_make_chat_app(registry))

        frames = _data_frames(client.post("/api/chat", json={"prompt": "x", "chat_id": "c1"}).text)

        assert registry.resume_ids == [None]
        assert frames[0] == {"type": "session_reset"}


class TestChatRefusesUnlistedCommands:
    """A slash command the chat does not offer never reaches the agent.

    The chat offers the project's skills and commands and the built-ins
    ``/clear`` and ``/compact``. Any other ``/name`` (``/login``, ``/model``)
    the CLI would run itself, so the route refuses it before a turn opens.
    ``/mcp`` is listed but the browser runs it; one that arrives here is refused too.
    """

    @staticmethod
    def _client(project, session):
        registry = _FakeRegistry(session=session)
        app = _make_chat_app(registry)
        app.state.project_cwd = str(project)
        return registry, TestClient(app)

    @staticmethod
    def _project(tmp_path):
        skill = tmp_path / ".claude" / "skills" / "diagnose" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text("Body\n", encoding="utf-8")
        return tmp_path

    @pytest.mark.parametrize(
        ("prompt", "name"), [("/login", "login"), ("/model opus", "model"), ("/mcp", "mcp")]
    )
    def test_an_unlisted_command_is_refused_before_a_turn_opens(self, tmp_path, prompt, name):
        session = _FakeChatSession([{"type": "result", "is_error": False}])
        registry, client = self._client(self._project(tmp_path), session)
        feed, _hello = session.subscribe()

        resp = client.post("/api/chat", json={"prompt": prompt, "chat_id": "c1"})

        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert detail["error"] == "command_not_available"
        assert detail["command"] == name
        # No child was asked for, no prompt was sent, and no turn_start went out.
        assert registry.calls == []
        assert session.prompts == []
        assert feed.empty()

    @pytest.mark.parametrize(
        "prompt",
        ["/clear", "/compact keep the notes", "/diagnose SR03", "/home/x/y is full"],
    )
    def test_a_listed_command_or_a_path_goes_through(self, tmp_path, prompt):
        session = _FakeChatSession([{"type": "result", "is_error": False}])
        _registry, client = self._client(self._project(tmp_path), session)

        resp = client.post("/api/chat", json={"prompt": prompt, "chat_id": "c1"})

        assert resp.status_code == 200
        assert session.prompts == [prompt]


class TestInterruptEndpoint:
    """POST /api/chat/{chat_id}/interrupt — signal-only, never releases."""

    def test_unknown_chat_is_noop_204(self):
        registry = _FakeRegistry(session=None)
        client = TestClient(_make_chat_app(registry))

        resp = client.post("/api/chat/nope/interrupt")
        assert resp.status_code == 204


class TestChatEventsRoute:
    """GET /api/chat/{chat_id}/events: a fresh chat has no agent yet, so 204, not an error."""

    def test_a_chat_with_no_agent_yet_is_204_with_no_body(self):
        client = TestClient(_make_chat_app(_FakeRegistry(session=None)))

        resp = client.get("/api/chat/fresh/events")
        assert resp.status_code == 204
        assert resp.content == b""

    def test_the_204_names_the_default_model_resolved_once_for_the_app(self):
        """A fresh chat shows the model its first prompt will get; polls read no config."""
        client = TestClient(_make_chat_app(_FakeRegistry(session=None)))
        resolve = "osprey.interfaces.web_terminal.operator_session.resolve_default_model"
        with patch(resolve, return_value="claude-sonnet-4-5") as resolved:
            first = client.get("/api/chat/fresh/events")
            second = client.get("/api/chat/fresh/events")
        assert first.status_code == second.status_code == 204
        assert first.headers[chat_module.CHAT_MODEL_HEADER] == "claude-sonnet-4-5"
        assert second.headers[chat_module.CHAT_MODEL_HEADER] == "claude-sonnet-4-5"
        assert resolved.call_count == 1

    def test_a_default_that_cannot_be_resolved_leaves_the_header_out(self):
        client = TestClient(_make_chat_app(_FakeRegistry(session=None)))
        resolve = "osprey.interfaces.web_terminal.operator_session.resolve_default_model"
        with patch(resolve, side_effect=RuntimeError("no config")):
            resp = client.get("/api/chat/fresh/events")
        assert resp.status_code == 204
        assert chat_module.CHAT_MODEL_HEADER not in resp.headers

    def test_the_frame_that_says_the_agent_ended_reaches_the_feed(self):
        """The child can exit before the feed reads again; its last frame still goes out."""
        ended = {
            "type": "error",
            "message": "The agent process ended.",
            "error_type": "AgentExited",
        }

        class _EndsAsItIsFollowed(_FakeChatSession):
            def subscribe(self):
                feed, hello = super().subscribe()
                # What the pump does when the stream closes: dead, then the frame.
                self._stream_ended = True
                feed.put_nowait({**ended, "seq": 1})
                return feed, hello

        session = _EndsAsItIsFollowed([])
        client = TestClient(_make_chat_app(_FakeRegistry(session=session)))

        frames = _data_frames(client.get("/api/chat/c1/events").text)

        assert [f["type"] for f in frames] == ["hello", "error"]
        assert frames[1]["error_type"] == "AgentExited"
        assert frames[1]["ends_turn"] is True

    def test_the_hello_names_the_model_that_answers(self):
        """A tab that opens on a chat is told its model at once, before any frame."""

        class _EndsWithItsHello(_FakeChatSession):
            def subscribe(self):
                feed, hello = super().subscribe()
                self._stream_ended = True
                return feed, hello

        session = _EndsWithItsHello([])
        session._model = "claude-sonnet-4-5"
        client = TestClient(_make_chat_app(_FakeRegistry(session=session)))

        frames = _data_frames(client.get("/api/chat/c1/events").text)

        assert frames[0]["type"] == "hello"
        assert frames[0]["model"] == "claude-sonnet-4-5"


_SERVED = ["claude-sonnet-5", "claude-opus-5-5", "claude-haiku-4-5"]


class _LazyRegistry(_FakeRegistry):
    """A registry whose chat has no agent until its first prompt spawns one."""

    def get_chat_session(self, chat_id):
        return self.pooled.get(chat_id)


def _model_app(registry) -> FastAPI:
    """A chat app whose provider serves :data:`_SERVED`, the first being the default."""
    app = _make_chat_app(registry)
    app.state.chat_models = list(_SERVED)
    app.state.chat_default_model = _SERVED[0]
    return app


class TestChatModelRoutes:
    """GET /api/chat/models and POST /api/chat/{chat_id}/model."""

    def test_the_models_are_the_served_ones_with_the_default(self):
        client = TestClient(_model_app(_FakeRegistry(session=None)))

        body = client.get("/api/chat/models").json()

        assert body == {"models": _SERVED, "default": "claude-sonnet-5"}

    def test_a_live_chat_switches_at_once_and_its_feeds_are_told(self):
        session = _FakeChatSession([])
        session._model = "claude-sonnet-5"
        feed, _hello = session.subscribe()
        client = TestClient(_model_app(_FakeRegistry(session=session, pooled_key="c1")))

        resp = client.post("/api/chat/c1/model", json={"model": "claude-opus-5-5"})

        assert resp.status_code == 200
        assert session._agent.models == ["claude-opus-5-5"]
        assert session.model == "claude-opus-5-5"
        frame = feed.get_nowait()
        assert (frame["type"], frame["model"]) == ("model", "claude-opus-5-5")
        # The switch held the guard only while it was on its way.
        assert session.in_flight is False

    def test_a_model_the_provider_does_not_serve_is_refused(self):
        session = _FakeChatSession([])
        client = TestClient(_model_app(_FakeRegistry(session=session, pooled_key="c1")))

        resp = client.post("/api/chat/c1/model", json={"model": "gpt-4o"})

        assert resp.status_code == 400
        assert resp.json()["detail"]["error"] == "unknown_model"
        assert session._agent.models == []

    def test_a_switch_waits_while_the_agent_answers(self):
        session = _FakeChatSession([])
        session.acquire_turn()
        session._turn_open = True
        client = TestClient(_model_app(_FakeRegistry(session=session, pooled_key="c1")))

        resp = client.post("/api/chat/c1/model", json={"model": "claude-opus-5-5"})

        assert resp.status_code == 409
        assert resp.json()["detail"]["error"] == "turn_in_progress"
        assert session._agent.models == []

    def test_a_chat_with_no_agent_starts_its_agent_on_the_pick(self):
        """Picked before the first prompt: the feed names it, and the prompt runs on it."""
        session = _FakeChatSession([{"type": "result", "is_error": False}])
        session._model = "claude-sonnet-5"
        client = TestClient(_model_app(_LazyRegistry(session=session)))

        picked = client.post("/api/chat/c1/model", json={"model": "claude-opus-5-5"})
        polled = client.get("/api/chat/c1/events")
        sent = client.post("/api/chat", json={"prompt": "hello", "chat_id": "c1"})

        assert picked.status_code == 200
        assert polled.status_code == 204
        assert polled.headers[chat_module.CHAT_MODEL_HEADER] == "claude-opus-5-5"
        assert sent.status_code == 200
        assert session._agent.models == ["claude-opus-5-5"]
        assert session.prompts == ["hello"]
        # The pick is spent: another chat, or this one after a new start, gets the default.
        assert client.app.state.chat_pending_models == {}

    def test_a_pick_for_a_deleted_chat_is_forgotten(self):
        client = TestClient(_model_app(_LazyRegistry(session=None)))

        assert client.post("/api/chat/c1/model", json={"model": "claude-opus-5-5"}).is_success
        picked = client.get("/api/chat/c1/events")
        assert picked.headers[chat_module.CHAT_MODEL_HEADER] == "claude-opus-5-5"

        assert client.delete("/api/chat/c1").status_code == 204
        polled = client.get("/api/chat/c1/events")

        assert polled.headers[chat_module.CHAT_MODEL_HEADER] == "claude-sonnet-5"


# ===========================================================================
# Full route-level scenario matrix (task chat-route-integration-tests)
# ===========================================================================
#
# Unlike the smoke classes above (which fake the whole session/registry), these
# tests run a REAL ``OperatorRegistry`` + ``OperatorSession`` and patch only the
# SDK client the agent runner constructs: ``ClaudeSDKClient`` becomes a
# controllable ``_ScriptedSdkClient`` that yields real SDK messages, built by the
# shared helpers in ``_fakes``. That makes session reuse, the one-creation double-submit,
# the awaited interrupt, and guard release provable *at the fake seam* — the
# same fake client instance is observed receiving both prompts, etc.


class _ScriptedSdkClient:
    """Controllable ``ClaudeSDKClient`` double, patched where the agent runner builds it.

    A real :class:`OperatorSession` / :class:`OperatorRegistry` runs on top of
    this. Each turn's behaviour is supplied by ``responder`` — an async-generator
    function ``responder(client, prompt)`` that yields SDK messages. The
    instance records prompts and interrupt/aenter/aexit counts so a route test
    can prove session reuse, the awaited interrupt, and client teardown.

    ``interrupt`` is a coroutine whose body only runs when awaited, so a caller
    that forgot to ``await`` it would leave ``interrupt_calls`` at zero. Per-turn
    ``interrupted`` / ``reached_hold`` events let a test sequence a turn precisely.
    """

    def __init__(
        self, responder, *, aenter_delay: float = 0.0, query_error: Exception | None = None
    ) -> None:
        self.responder = responder
        self.aenter_delay = aenter_delay
        self.query_error = query_error
        self.prompts: list[str] = []
        self.query_calls = 0
        self.interrupt_calls = 0
        self.aenter_calls = 0
        self.aexit_calls = 0
        self._prompts: asyncio.Queue[str] = asyncio.Queue()
        self.interrupted = asyncio.Event()
        self.reached_hold = asyncio.Event()

    async def __aenter__(self):
        self.aenter_calls += 1
        if self.aenter_delay:
            await asyncio.sleep(self.aenter_delay)
        return self

    async def __aexit__(self, *exc):
        self.aexit_calls += 1
        return False

    async def query(self, prompt: str) -> None:
        self.query_calls += 1
        if self.query_error is not None:
            raise self.query_error
        self.prompts.append(prompt)
        # Reset (never replace) the per-turn events so a test that captured a
        # reference before the turn started still observes the current turn, and
        # a later turn is not pre-interrupted by an earlier turn's signal.
        self.interrupted.clear()
        self.reached_hold.clear()
        self._prompts.put_nowait(prompt)

    async def interrupt(self) -> None:
        self.interrupt_calls += 1
        self.interrupted.set()

    async def receive_response(self):
        # As the SDK's: a response is only ever read for a prompt that was sent.
        prompt = await self._prompts.get()
        async for message in self.responder(self, prompt):
            yield message


# ---- Responder factories (async-generator functions) ---- #


def _clean_responder(text: str = "ok"):
    """One text block then a terminal result — a clean, prompt turn."""

    async def responder(_client, _prompt):
        yield assistant_message([TextBlock(text)])
        yield result_message(is_error=False)

    return responder


def _rich_responder():
    """A turn carrying each payload the chat is sent, and the cost only the server keeps."""

    async def responder(_client, _prompt):
        yield assistant_message(
            [
                ThinkingBlock("secret chain of thought", "sig"),
                ToolUseBlock(
                    "tu_1", "mcp__osprey__channel_read", {"channel": "SR:BPM", "secret": "x"}
                ),
            ]
        )
        # The CLI sends a tool's result back in a user message.
        yield user_message([ToolResultBlock("tu_1", "large result body", is_error=False)])
        yield assistant_message([TextBlock("done")])
        yield result_message(is_error=False, total_cost_usd=0.9, duration_ms=42, num_turns=3)

    return responder


def _stall_responder():
    """Never emits until interrupted, then ends its response with a result.

    While the SDK is silent the turn times out or stays in flight. An interrupt is
    answered as the CLI answers it: the response ends with a result, so the turn
    closes and nothing is left behind for a later turn to misread.
    """

    async def responder(client, _prompt):
        client.reached_hold.set()
        await client.interrupted.wait()
        yield result_message(is_error=False)

    return responder


def _partial_then_hold_responder(text: str = "partial"):
    """Emit one partial event, then park until interrupted, then end with a result."""

    async def responder(client, _prompt):
        yield assistant_message([TextBlock(text)])
        client.reached_hold.set()
        await client.interrupted.wait()
        yield result_message(is_error=False)

    return responder


@contextlib.contextmanager
def _seam(responder, *, aenter_delay: float = 0.0, query_error: Exception | None = None):
    """Patch the runner's SDK client; yield a client factory with ``.created``.

    Every ``OperatorSession.start()`` builds a ``_ScriptedSdkClient(responder)`` via
    the factory; ``factory.created`` is the ordered list of every client made,
    so a test can assert exactly-one-creation and reach into the live client.
    """
    created: list[_ScriptedSdkClient] = []

    # ``ClaudeSDKClient``'s constructor, which the session calls with ``options`` by name.
    def factory(options=None):  # noqa: ARG001
        client = _ScriptedSdkClient(responder, aenter_delay=aenter_delay, query_error=query_error)
        created.append(client)
        return client

    factory.created = created  # type: ignore[attr-defined]

    with (
        patch.object(chat_module, "HAS_SDK", True),
        sdk_seam(factory),
    ):
        yield factory


def _req(registry, *, cwd: str = "/tmp", turn_timeout_s: float = 5.0):
    """A minimal ``Request`` double carrying the app.state the routes read."""
    state = SimpleNamespace(
        project_cwd=cwd, operator_registry=registry, chat_turn_timeout_s=turn_timeout_s
    )
    _seed_handoff_state(state)
    return SimpleNamespace(app=SimpleNamespace(state=state), headers={}, is_disconnected=_connected)


async def _collect_sse(resp) -> list[dict]:
    """Drive a StreamingResponse's body iterator and parse its data frames."""
    chunks: list[str] = []
    async for chunk in resp.body_iterator:
        chunks.append(chunk if isinstance(chunk, str) else chunk.decode())
    return _data_frames("".join(chunks))


def _fast_handoff_clock(app):
    """Spend the hand-off's graces in fake time.

    ``HandoffState`` takes its clock and its sleep by injection precisely so a
    test need not sit out the two-second attach grace for real. Each sleep
    advances the clock by what it was asked to wait and yields instead.
    """
    state = handoff_module.get_state(app)
    now = [0.0]

    async def sleep(seconds):
        now[0] += seconds
        await asyncio.sleep(0)

    state.clock = lambda: now[0]
    state.sleep = sleep


async def _settled(task, *, ticks: int = 60, tick: float = 0.05):
    """Await *task*, which is expected to finish on its own within the ticks.

    Polls rather than ``wait_for`` so a task that overruns is reported as a
    failed assertion instead of being cancelled mid hand-off.
    """
    for _ in range(ticks):
        if task.done():
            break
        await asyncio.sleep(tick)
    assert task.done(), "the acquire never completed"
    return await task


async def _inflight_session(req, chat_id: str, make):
    """Create a real chat session and park it mid-turn on the stall responder.

    Returns ``(session, token)`` with a genuinely in-flight turn: the guard is
    held and the reader is running (blocked in ``receive_response``), so the
    registry reports the session busy. *make* is the :func:`_seam` factory the
    session's client was built by.

    Built through the route's own ``_acquire_chat_turn`` rather than by handing
    the pool a bare ``{}``. The pool now compares the environment a live entry
    was built from before reusing it, so a session seeded with an environment
    no route would produce is not reusable by the route — it would be torn
    down and rebuilt, and a test meaning to park one session would quietly get
    two.
    """
    session, token, _reused = await chat_module._acquire_chat_turn(
        req, chat_id, chat_module._PromptStart(req)
    )
    await session.send_prompt("hold")
    await asyncio.wait_for(make.created[-1].reached_hold.wait(), timeout=1.0)
    return session, token


class TestChatAtomicity:
    """Matrix 2: concurrent first requests for one chat_id create ONE session."""

    async def test_double_submit_shares_one_creation(self):
        with _seam(_clean_responder(), aenter_delay=0.03) as make:
            registry = OperatorRegistry()
            req = _req(registry)

            results = await asyncio.gather(
                chat_module.chat(req, chat_module.ChatRequest(prompt="p1", chat_id="c")),
                chat_module.chat(req, chat_module.ChatRequest(prompt="p2", chat_id="c")),
                return_exceptions=True,
            )

            # Exactly one SDK client was ever built — both joined one creation.
            assert len(make.created) == 1
            assert not [r for r in results if isinstance(r, Exception)]
            streaming = [r for r in results if r.status_code == 200]
            queued = [r for r in results if r.status_code == 202]
            # The guard then serialises them: one turn runs, the other is queued behind it.
            assert len(streaming) == 1
            assert len(queued) == 1

            await _collect_sse(streaming[0])  # drain the winner to release its guard
            await registry.cleanup_all()


class TestChatStatusMapIntegration:
    """Matrix 3 & 4: the wait on a turn in flight, and 429 (all busy) on real sessions."""

    async def test_second_prompt_joins_the_queue_of_the_turn_in_flight(self):
        """The second prompt is queued behind the first: answered at once, not held open.

        The request neither waits for the turn to end nor is refused. The
        prompt is the session's from here on, in its queue, and the same child
        takes it in.
        """
        with _seam(_stall_responder()) as make:
            registry = OperatorRegistry()
            req = _req(registry)
            session, token = await _inflight_session(req, "c", make)

            resp = await asyncio.wait_for(
                chat_module.chat(req, chat_module.ChatRequest(prompt="second", chat_id="c")),
                timeout=2.0,
            )

            assert resp.status_code == 202
            assert [item["text"] for item in session.queued] == ["second"]
            assert len(make.created) == 1  # queued on the pooled chat, not a new one

            session.release_turn(token)
            make.created[0].interrupted.set()
            await registry.cleanup_all()

    async def test_all_busy_returns_429(self):
        with _seam(_stall_responder()) as make:
            registry = OperatorRegistry(chat_max_sessions=1)
            req = _req(registry)
            a, token = await _inflight_session(req, "A", make)

            with pytest.raises(HTTPException) as ei:
                await chat_module.chat(req, chat_module.ChatRequest(prompt="x", chat_id="B"))

            assert ei.value.status_code == 429
            assert ei.value.detail["error"] == "chat_capacity"
            assert len(make.created) == 1  # 'B' was never created

            a.release_turn(token)
            make.created[0].interrupted.set()
            await registry.cleanup_all()


class TestChatSessionResetContract:
    """Matrix 5: session_reset placement on both paths, eviction, and the negative."""

    def test_sse_new_session_resets_once_at_index_0_reused_omits(self):
        with _seam(_clean_responder("hi")) as make:
            app = _make_chat_app(OperatorRegistry())
            with TestClient(app) as client:
                f1 = _data_frames(
                    client.post("/api/chat", json={"prompt": "p1", "chat_id": "c"}).text
                )
                f2 = _data_frames(
                    client.post("/api/chat", json={"prompt": "p2", "chat_id": "c"}).text
                )

            # Fresh conversation: exactly one reset, and it is the FIRST frame.
            assert f1[0] == {"type": "session_reset"}
            assert sum(1 for f in f1 if f.get("type") == "session_reset") == 1
            # Negative: the reused turn carries no reset marker to misrender.
            assert all(f.get("type") != "session_reset" for f in f2)
            # Same client served both — persistence at the fake seam.
            assert len(make.created) == 1
            assert make.created[0].prompts == ["p1", "p2"]

    def test_buffered_new_session_resets_at_events0_reused_omits(self):
        with _seam(_clean_responder("hi")):
            app = _make_chat_app(OperatorRegistry())
            with TestClient(app) as client:
                p1 = client.post(
                    "/api/chat", params={"stream": "false"}, json={"prompt": "p1", "chat_id": "c"}
                ).json()
                p2 = client.post(
                    "/api/chat", params={"stream": "false"}, json={"prompt": "p2", "chat_id": "c"}
                ).json()

            assert p1["events"][0] == {"type": "session_reset"}
            assert sum(1 for e in p1["events"] if e.get("type") == "session_reset") == 1
            assert all(e.get("type") != "session_reset" for e in p2["events"])

    def test_eviction_makes_a_recreated_chat_fresh_again(self):
        """A re-create with no transcript to resume starts the conversation over."""
        with _seam(_clean_responder()) as make:
            app = _make_chat_app(OperatorRegistry(chat_max_sessions=1))
            with TestClient(app) as client:
                client.post("/api/chat", json={"prompt": "a", "chat_id": "A"})
                # 'A' is idle (its turn finished) → creating 'B' at cap 1 evicts it.
                client.post("/api/chat", json={"prompt": "b", "chat_id": "B"})
                fA2 = _data_frames(
                    client.post("/api/chat", json={"prompt": "a2", "chat_id": "A"}).text
                )

            # 'A' was rebuilt from scratch → a fresh reset leads its stream.
            assert fA2[0] == {"type": "session_reset"}
            # Three distinct creations: A#1, B, A#2.
            assert len(make.created) == 3

    def test_a_recreated_chat_that_resumes_carries_no_reset(self, transcripts_on_disk):
        """A child started on an existing transcript continues the conversation.

        The marker says "this conversation starts here", and after a resume it
        does not: the operator is looking at the same exchange, whether they
        left it in this surface or in the terminal. So the re-created 'A' — a new
        process by every other measure — sends none.
        """
        transcripts_on_disk.add("A")
        with _seam(_clean_responder()) as make:
            app = _make_chat_app(OperatorRegistry(chat_max_sessions=1))
            with TestClient(app) as client:
                client.post("/api/chat", json={"prompt": "a", "chat_id": "A"})
                client.post("/api/chat", json={"prompt": "b", "chat_id": "B"})
                fA2 = _data_frames(
                    client.post("/api/chat", json={"prompt": "a2", "chat_id": "A"}).text
                )

            assert all(f.get("type") != "session_reset" for f in fA2)
            assert len(make.created) == 3  # still a new process, just not a new conversation


#: A key the posture route can address: a canonical, lowercase, bare UUID.
_ADDRESSABLE_CHAT_ID = "cccccccc-1111-2222-3333-444444444444"


async def _spawned_child_env(chat_id: str) -> dict[str, str]:
    """The environment the chat route hands the child it spawns for *chat_id*."""

    def make_client(options=None):  # noqa: ARG001
        return _ScriptedSdkClient(_clean_responder())

    with patch.object(chat_module, "HAS_SDK", True), sdk_seam(make_client) as captured:
        registry = OperatorRegistry()
        try:
            resp = await chat_module.chat(
                _req(registry), chat_module.ChatRequest(prompt="p", chat_id=chat_id)
            )
            await _collect_sse(resp)
        finally:
            await registry.cleanup_all()

    assert len(captured) == 1, "one turn on an empty key spawns exactly one child"
    return dict(captured[0].env)


class TestChatPostureSource:
    """The chat route stamps the child's posture source from the key grammar.

    The route stamps ``live`` only for a key the posture route can address and
    ``process`` for any other, and an auditor reads that marker off every
    envelope the child files. These tests read it from the options the spawned
    child was built with, so they see what the conditional computes rather than
    how it is spelled.

    ``live`` claims a store keeps answering for this key, so the only honest
    condition is whether the posture surface can address the key at all.
    Branching on anything else, the posture value above all, would put a
    provenance in the ledger that means nothing.
    """

    async def test_an_addressable_key_is_stamped_live(self, monkeypatch):
        """A canonical bare UUID is a key the posture route answers for, so the
        child says ``live`` and names that key."""
        env = await _spawned_child_env(_ADDRESSABLE_CHAT_ID)

        assert env[POSTURE_SOURCE_ENV] == POSTURE_SOURCE_LIVE
        assert env[POSTURE_SESSION_ENV] == _ADDRESSABLE_CHAT_ID
        monkeypatch.setenv(POSTURE_SOURCE_ENV, env[POSTURE_SOURCE_ENV])
        assert posture_source() == POSTURE_SOURCE_LIVE

    @pytest.mark.parametrize(
        "chat_id",
        [
            pytest.param("user-42-chat-3", id="embedder-chosen"),
            pytest.param("CCCCCCCC-1111-2222-3333-444444444444", id="uppercase-uuid"),
            pytest.param("operator-deadbeef", id="operator-shaped"),
        ],
    )
    async def test_an_unaddressable_key_is_stamped_process(self, monkeypatch, chat_id):
        """The posture route refuses each of these keys, so no toggle can govern
        the child and it says ``process``; it still names the key, because the
        session marker is the ledger's join and is stamped whatever the source."""
        env = await _spawned_child_env(chat_id)

        assert env[POSTURE_SOURCE_ENV] == POSTURE_SOURCE_PROCESS
        assert env[POSTURE_SESSION_ENV] == chat_id
        monkeypatch.setenv(POSTURE_SOURCE_ENV, env[POSTURE_SOURCE_ENV])
        assert posture_source() == POSTURE_SOURCE_PROCESS


class TestChatDeleteEndpointIntegration:
    """Matrix 6 & 7: DELETE on idle (prompt return) and busy (interrupt + teardown)."""

    async def test_delete_idle_returns_promptly_without_interrupt(self):
        with _seam(_clean_responder()) as make:
            registry = OperatorRegistry()
            req = _req(registry)
            session, _ = await registry.get_or_create_chat_session("c", "/tmp", {})

            resp = await asyncio.wait_for(chat_module.delete_chat("c", req), timeout=2.0)

            assert resp.status_code == 204
            assert registry.get_chat_session("c") is None
            assert make.created[0].aexit_calls == 1  # client closed
            assert make.created[0].interrupt_calls == 0  # idle cancel short-circuits

    async def test_delete_busy_interrupts_bounded_and_tears_down(self):
        with _seam(_stall_responder()) as make:
            registry = OperatorRegistry()
            req = _req(registry)
            session, _token = await _inflight_session(req, "c", make)

            resp = await asyncio.wait_for(chat_module.delete_chat("c", req), timeout=3.0)

            assert resp.status_code == 204
            assert registry.get_chat_session("c") is None
            assert make.created[0].interrupt_calls >= 1  # interrupt-signalled on teardown
            assert make.created[0].aexit_calls == 1  # client closed


class TestChatInterruptEndpointIntegration:
    """Matrix 8: signal-only interrupt awaits the client; no-op when nothing is running."""

    async def test_in_flight_turn_awaits_client_interrupt_signal_only(self):
        with _seam(_stall_responder()) as make:
            registry = OperatorRegistry()
            req = _req(registry)
            session, token = await _inflight_session(req, "c", make)

            resp = await chat_module.interrupt_chat("c", req)

            assert resp.status_code == 204
            # interrupt() body ran → it was actually awaited, not discarded.
            assert make.created[0].interrupt_calls == 1
            # Signal-only: the guard is NOT released by the interrupt endpoint.
            assert session.in_flight is True

            session.release_turn(token)
            await registry.cleanup_all()

    @pytest.mark.parametrize(
        "failure",
        [
            CLIConnectionError("ProcessTransport is not ready for writing"),
            Exception("Control request timeout: interrupt"),
        ],
        ids=["not-delivered", "not-acknowledged"],
    )
    async def test_an_interrupt_the_agent_does_not_take_is_an_error(self, caplog, failure):
        """The caller is told, the reason is logged, and the turn still reads as running."""
        with _seam(_stall_responder()) as make:
            registry = OperatorRegistry()
            req = _req(registry)
            session, token = await _inflight_session(req, "c", make)
            client = make.created[0]

            with patch.object(client, "interrupt", side_effect=failure):
                with caplog.at_level("WARNING"), pytest.raises(HTTPException) as refused:
                    await chat_module.interrupt_chat("c", req)

            assert refused.value.status_code == 502
            assert refused.value.detail["error"] == "interrupt_failed"
            assert str(failure) in caplog.text
            assert session.turn_running

            # The next press reaches the agent.
            resp = await chat_module.interrupt_chat("c", req)
            assert resp.status_code == 204
            assert client.interrupt_calls == 1
            session.release_turn(token)
            await registry.cleanup_all()

    async def test_a_late_stop_does_not_reach_the_next_turn(self):
        with _seam(_stall_responder()) as make:
            registry = OperatorRegistry()
            req = _req(registry)
            session, token = await _inflight_session(req, "c", make)
            client = make.created[0]
            first = session.subscribe()[1]["turn"]
            late = chat_module.InterruptRequest(turn=first)

            client.interrupted.set()  # the first turn ends by itself
            await asyncio.wait_for(session._turn_closed.wait(), timeout=2.0)
            session.release_turn(token)

            # With nothing running there is nothing to stop.
            assert (await chat_module.interrupt_chat("c", req, late)).status_code == 204

            session, token = await _inflight_session(req, "c", make)
            await session.enqueue("and the tunes?")
            second = session.subscribe()[1]["turn"]
            assert second != first
            with pytest.raises(HTTPException) as refused:
                await chat_module.interrupt_chat("c", req, late)

            assert refused.value.status_code == 409
            assert refused.value.detail["error"] == "turn_ended"
            assert client.interrupt_calls == 0
            # Nothing of the second turn was touched, its queue included.
            assert [item["state"] for item in session.queued] == ["queued"]

            resp = await chat_module.interrupt_chat(
                "c", req, chat_module.InterruptRequest(turn=second)
            )
            assert resp.status_code == 204
            assert client.interrupt_calls == 1
            session.release_turn(token)
            await registry.cleanup_all()

    @pytest.mark.parametrize("named", [True, False], ids=["turn-named", "no-turn-named"])
    async def test_a_turn_that_starts_while_the_stop_holds_the_queue_is_left_alone(self, named):
        """Taking the queue back waits on the agent, and the turn can end meanwhile."""
        with _seam(_stall_responder()) as make:
            registry = OperatorRegistry()
            req = _req(registry)
            session, token = await _inflight_session(req, "c", make)
            client = make.created[0]
            first = session.subscribe()[1]["turn"]

            async def next_turn_starts(**_kwargs):
                client.interrupted.set()
                await asyncio.wait_for(session._turn_closed.wait(), timeout=2.0)
                await session.send_prompt("next")
                await asyncio.wait_for(client.reached_hold.wait(), timeout=2.0)

            with patch.object(session, "_hold_queued", next_turn_starts):
                with pytest.raises(HTTPException) as refused:
                    await chat_module.interrupt_chat(
                        "c", req, chat_module.InterruptRequest(turn=first if named else None)
                    )

            assert refused.value.status_code == 409
            assert client.interrupt_calls == 0
            session.release_turn(token)
            await registry.cleanup_all()

    @pytest.mark.parametrize("window", ["agent-starting", "turn-taken"])
    async def test_a_stop_before_the_agent_has_the_prompt_withholds_it(self, window):
        """The agent never gets the stopped prompt, and does get the one sent after the stop."""
        entered, start = asyncio.Event(), asyncio.Event()

        async def slow_start(client):
            entered.set()
            await start.wait()
            return client

        async def frames(resp) -> list[dict]:
            return await _collect_sse(resp) if resp.status_code == 200 else []

        with (
            _seam(_clean_responder()) as make,
            patch.object(_ScriptedSdkClient, "__aenter__", slow_start),
        ):
            registry = OperatorRegistry()
            req = _req(registry)
            sent = asyncio.create_task(
                chat_module.chat(req, chat_module.ChatRequest(prompt="ramp it", chat_id="c"))
            )
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            if window == "turn-taken":
                start.set()
                await sent

            assert (await chat_module.interrupt_chat("c", req)).status_code == 204
            start.set()

            assert not any(f.get("ends_turn") for f in await frames(await sent))
            assert make.created[0].prompts == []

            after = await chat_module.chat(
                req, chat_module.ChatRequest(prompt="read it", chat_id="c")
            )
            assert (await frames(after))[-1]["ends_turn"]
            assert make.created[0].prompts == ["read it"]
            await registry.cleanup_all()

    @pytest.mark.parametrize("behind_a_response", [False, True], ids=["just-sent", "pending"])
    async def test_a_stop_before_the_agent_begins_the_prompt_ends_its_turn(self, behind_a_response):
        """The CLI takes an interrupt for a prompt it has not begun, and answers it all the same."""
        begin = asyncio.Event()

        async def responder(client, _prompt):
            await begin.wait()
            client.interrupted.clear()
            yield assistant_message([TextBlock("working")])
            client.reached_hold.set()
            await client.interrupted.wait()
            yield result_message(is_error=True)

        with _seam(responder) as make:
            registry = OperatorRegistry()
            req = _req(registry)
            await registry.get_or_create_chat_session("c", "/tmp", {})
            session = registry.get_chat_session("c")
            if behind_a_response:
                # The CLI is in a response of its own when the prompt arrives.
                begin.set()
                make.created[0]._prompts.put_nowait("its own")
                await asyncio.wait_for(make.created[0].reached_hold.wait(), timeout=2.0)

            token = session.acquire_turn()
            turn = session.run_turn("ramp it", token, timeout_s=5.0, heartbeat_s=5.0)
            first = asyncio.create_task(anext(turn))
            while make.created[0].prompts != ["ramp it"]:
                await asyncio.sleep(0)
            named = None if behind_a_response else (await first)["seq"]
            await chat_module.interrupt_chat("c", req, chat_module.InterruptRequest(turn=named))
            begin.set()

            async with asyncio.timeout(2.0):
                await first
                assert [event["type"] async for event in turn][-1] == "result"
            assert not session.turn_running
            await registry.cleanup_all()

    async def test_a_prompt_stopped_on_its_way_to_the_queue_is_held(self):
        with _seam(_stall_responder()) as make:
            registry = OperatorRegistry()
            req = _req(registry)
            session, token = await _inflight_session(req, "c", make)
            sent = asyncio.create_task(
                chat_module.chat(req, chat_module.ChatRequest(prompt="and then", chat_id="c"))
            )
            await asyncio.sleep(0)  # received, not queued yet

            await chat_module.interrupt_chat("c", req)

            assert _json.loads((await sent).body)["queued"]["state"] == "held"
            assert make.created[0].prompts == ["hold"]
            session.release_turn(token)
            await registry.cleanup_all()

    @pytest.mark.parametrize("taken", [True, False])
    async def test_a_stop_while_only_a_background_agent_works(self, taken):
        """The background agent is all there is to stop; one it does not take is an error."""
        with _seam(_stall_responder()) as make:
            registry = OperatorRegistry()
            req = _req(registry)
            session, token = await _inflight_session(req, "c", make)
            client = make.created[0]
            session._task_calls["task-7"] = "call-7"
            session._background.add("call-7")
            session._idle_wait = True
            stopped: list[str] = []

            async def stop_task(task_id):
                if not taken:
                    raise Exception("Control request timeout: stop_task")
                stopped.append(task_id)

            client.stop_task = stop_task
            if taken:
                resp = await chat_module.interrupt_chat("c", req)
                assert resp.status_code == 204
                assert stopped == ["task-7"]
            else:
                with pytest.raises(HTTPException) as refused:
                    await chat_module.interrupt_chat("c", req)
                assert refused.value.detail["error"] == "interrupt_failed"
            assert client.interrupt_calls == 0

            # Nothing reports for the made-up agent: the teardown would wait it out.
            session._background.clear()
            session._idle_wait = False
            session.release_turn(token)
            await registry.cleanup_all()

    async def test_idle_session_interrupt_is_noop_204(self):
        with _seam(_clean_responder()) as make:
            registry = OperatorRegistry()
            req = _req(registry)
            await registry.get_or_create_chat_session("c", "/tmp", {})

            resp = await chat_module.interrupt_chat("c", req)

            assert resp.status_code == 204
            assert make.created[0].interrupt_calls == 0
            await registry.cleanup_all()


class TestChatTurnRelease:
    """Matrix 9 & 10: guard release on SDK-silence timeout and on cancelled-scope disconnect."""

    async def test_timeout_releases_guard_and_next_prompt_succeeds(self):
        with _seam(_stall_responder()) as make:
            registry = OperatorRegistry()
            req = _req(registry, turn_timeout_s=0.05)

            r1 = await chat_module.chat(req, chat_module.ChatRequest(prompt="p1", chat_id="c"))
            f1 = await _collect_sse(r1)

            # Turn 1 timed out: a TimeoutError frame, no result.
            assert any(
                f.get("type") == "error" and f.get("error_type") == "TimeoutError" for f in f1
            )
            assert all(f.get("type") != "result" for f in f1)

            session = registry.get_chat_session("c")
            assert session is not None
            assert session.in_flight is False  # guard released on the non-terminal exit

            # Let the detached quiesce finish before reusing the session.
            if session._quiesce_task is not None:
                await asyncio.wait_for(asyncio.shield(session._quiesce_task), timeout=2.0)

            # Turn 2 on the SAME session succeeds once the SDK responds.
            make.created[0].responder = _clean_responder("recovered")
            r2 = await chat_module.chat(req, chat_module.ChatRequest(prompt="p2", chat_id="c"))
            f2 = await _collect_sse(r2)
            assert any(f.get("type") == "text" and f.get("content") == "recovered" for f in f2)
            assert any(f.get("type") == "result" and f.get("is_error") is False for f in f2)

            await registry.cleanup_all()

    async def test_release_under_cancelled_scope_then_reuse(self):
        with _seam(_partial_then_hold_responder("partial")) as make:
            registry = OperatorRegistry()
            session, token = await registry.get_or_create_chat_session("c", "/tmp", {})
            token = session.acquire_turn()
            client = make.created[0]

            # Drive the real buffered handler as a task, then cancel it mid-turn.
            task = asyncio.create_task(
                chat_module._buffered_response(
                    session, token, "p", fresh_conversation=False, turn_timeout_s=30
                )
            )
            await asyncio.wait_for(client.reached_hold.wait(), timeout=1.0)
            # Let the handler take the partial and park on the queue again. A cancel that
            # lands while the partial is being handed over is absorbed by asyncio.wait_for
            # on CPython 3.11, so the cancel has to wait for the handler to be parked. That
            # takes three passes of the event loop there; ten leave a margin, and no clock.
            for _ in range(10):
                await asyncio.sleep(0)
            assert session.in_flight is True

            # anyio-level cancellation of the handler's scope.
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # The consumer went away, the turn did not: it runs on as an orphan,
            # and its guard is held until the turn ends.
            assert session.in_flight is True

            # The CLI answers the interrupt by ending the turn; that releases the guard.
            await asyncio.wait_for(session.cancel(), timeout=2.0)
            assert session.in_flight is False

            # The session is reusable for a fresh, clean turn.
            client.responder = _clean_responder("after-cancel")
            token2 = session.acquire_turn()
            resp = await chat_module._buffered_response(
                session, token2, "p2", fresh_conversation=False, turn_timeout_s=5
            )
            payload = _json.loads(resp.body)
            assert payload["text"] == "after-cancel"
            assert payload["is_error"] is False

            await registry.cleanup_all()

    async def test_a_child_that_exits_while_idle_is_replaced_by_the_next_prompt(
        self, transcripts_on_disk
    ):
        """The next prompt starts a new child that resumes the same transcript.

        A dead child left in the pool as active answered every later prompt with
        a connection error until the operator started a new conversation.
        """
        created: list[_ExitingSdkClient] = []

        def factory(options=None):  # noqa: ARG001
            client = _ExitingSdkClient(_clean_responder("ok"))
            created.append(client)
            return client

        with patch.object(chat_module, "HAS_SDK", True), sdk_seam(factory) as options:
            registry = OperatorRegistry()
            req = _req(registry)
            await _collect_sse(
                await chat_module.chat(req, chat_module.ChatRequest(prompt="p1", chat_id="c"))
            )
            first = registry.get_chat_session("c")
            transcripts_on_disk.add("c")  # the first child wrote its transcript

            created[0].exited.set()
            for _ in range(40):
                if not first.is_active:
                    break
                await asyncio.sleep(0.05)

            f2 = await _collect_sse(
                await chat_module.chat(req, chat_module.ChatRequest(prompt="p2", chat_id="c"))
            )

            assert len(created) == 2
            assert created[1].prompts == ["p2"]
            assert options[1].resume == "c"
            assert any(f.get("type") == "text" and f.get("content") == "ok" for f in f2)
            assert any(f.get("type") == "result" and f.get("is_error") is False for f in f2)
            await registry.cleanup_all()


class _ExitingSdkClient(_ScriptedSdkClient):
    """A scripted client whose child exits when ``exited`` is set.

    The SDK's response stream then ends with no result, as it does when the
    CLI process is gone.
    """

    def __init__(self, responder) -> None:
        super().__init__(responder)
        self.exited = asyncio.Event()

    async def receive_response(self):
        prompt = asyncio.ensure_future(self._prompts.get())
        gone = asyncio.ensure_future(self.exited.wait())
        await asyncio.wait({prompt, gone}, return_when=asyncio.FIRST_COMPLETED)
        if self.exited.is_set():
            prompt.cancel()
            return
        gone.cancel()
        async for message in self.responder(self, prompt.result()):
            yield message


class TestChatStripOnTheWire:
    """Matrix 11: the chat is sent bounded payloads on BOTH transport paths; cost never leaves."""

    def test_strip_applied_on_sse_path(self):
        with _seam(_rich_responder()):
            app = _make_chat_app(OperatorRegistry())
            client = TestClient(app)
            frames = _data_frames(
                client.post("/api/chat", json={"prompt": "x", "chat_id": "c"}).text
            )

        tool_use = [f for f in frames if f.get("type") == "tool_use"]
        thinking = [f for f in frames if f.get("type") == "thinking"]
        tool_result = [f for f in frames if f.get("type") == "tool_result"]
        result = [f for f in frames if f.get("type") == "result"]

        # The trace shows a tool's input and the reasoning as the agent wrote them.
        assert [f["input"] for f in tool_use] == [{"channel": "SR:BPM", "secret": "x"}]
        assert [f["content"] for f in thinking] == ["secret chain of thought"]
        # A tool result travels as its preview, never as a body.
        assert [f["preview"] for f in tool_result] == ["large result body"]
        assert all("content" not in f for f in tool_result)
        # A result keeps its outcome, duration and frame number.
        assert [f["duration_ms"] for f in result] == [42]
        assert all(
            set(f) == {"type", "is_error", "duration_ms", "seq", "ends_turn"} for f in result
        )
        # Cost and turn counts never reach the wire on any frame.
        for f in frames:
            assert "total_cost_usd" not in f
            assert "num_turns" not in f

    def test_strip_applied_on_buffered_path_including_top_level(self):
        with _seam(_rich_responder()):
            app = _make_chat_app(OperatorRegistry())
            client = TestClient(app)
            payload = client.post(
                "/api/chat", params={"stream": "false"}, json={"prompt": "x", "chat_id": "c"}
            ).json()

        # Top-level reduced to exactly {text, events, is_error} (no error on success).
        assert set(payload) == {"text", "events", "is_error"}
        assert payload["text"] == "done"
        assert payload["is_error"] is False
        # Cost/duration/turn counts ABSENT (not present as None) at the top level.
        for key in ("total_cost_usd", "duration_ms", "num_turns", "cost", "duration"):
            assert key not in payload

        events = payload["events"]
        assert [e["input"] for e in events if e.get("type") == "tool_use"] == [
            {"channel": "SR:BPM", "secret": "x"}
        ]
        assert [e["preview"] for e in events if e.get("type") == "tool_result"] == [
            "large result body"
        ]
        assert [e["content"] for e in events if e.get("type") == "thinking"] == [
            "secret chain of thought"
        ]
        result = [e for e in events if e.get("type") == "result"]
        assert result and all(
            set(e) == {"type", "is_error", "duration_ms", "seq", "ends_turn"} for e in result
        )
        for e in events:
            assert "total_cost_usd" not in e
            assert "num_turns" not in e

    def test_every_wire_frame_marks_exactly_the_turn_end(self):
        """Both transport paths mark the frame that ends the turn, and no other."""
        with _seam(_rich_responder()):
            client = TestClient(_make_chat_app(OperatorRegistry()))
            sse = _data_frames(client.post("/api/chat", json={"prompt": "x", "chat_id": "c"}).text)
        with _seam(_rich_responder()):
            client = TestClient(_make_chat_app(OperatorRegistry()))
            buffered = client.post(
                "/api/chat", params={"stream": "false"}, json={"prompt": "x", "chat_id": "c"}
            ).json()["events"]

        for frames in (sse, buffered):
            assert frames
            for f in frames:
                assert f.get("ends_turn", False) is is_terminal_event(f)
            result = [f for f in frames if f.get("type") == "result"]
            assert result and all(f["ends_turn"] is True for f in result)


# ---------------------------------------------------------------------------
# Pure-helper contracts (terminal detection + SSE wire format)
# ---------------------------------------------------------------------------


class TestIsTerminal:
    """is_terminal_event: which chat events end a turn's event stream."""

    @pytest.mark.parametrize(
        ("event", "terminal"),
        [({"type": "result"}, True), ({"type": "text", "content": "hi"}, False)],
        ids=["result", "text"],
    )
    def test_result_is_terminal(self, event, terminal):
        assert chat_module.is_terminal_event(event) is terminal

    def test_fatal_error_is_terminal(self):
        assert chat_module.is_terminal_event({"type": "error", "error_type": "Boom"}) is True

    def test_assistant_message_error_is_not_terminal(self):
        """A per-message SDK error is recoverable — the stream must continue."""
        assert (
            chat_module.is_terminal_event({"type": "error", "error_type": "AssistantMessageError"})
            is False
        )

    @pytest.mark.parametrize(
        "frame",
        [
            {"type": "result"},
            {"type": "error", "error_type": "Boom"},
            {"type": "error", "message": "no type"},
            {"type": "error", "error_type": "AssistantMessageError"},
            {"type": "text", "content": "hi"},
            {"type": "system", "subtype": "background_wait"},
        ],
        ids=["result", "error", "error-untyped", "assistant-error", "text", "background-wait"],
    )
    def test_mark_turn_end_marks_only_the_frames_that_end_a_turn(self, frame):
        before = dict(frame)

        marked = mark_turn_end(frame)

        assert frame == before
        if is_terminal_event(frame):
            assert marked == {**frame, "ends_turn": True}
        else:
            assert "ends_turn" not in marked
            assert marked == frame


class TestSseFormatting:
    def test_formats_as_sse_data_line(self):
        assert chat_module._sse({"type": "text"}) == 'data: {"type": "text"}\n\n'
