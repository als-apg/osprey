"""A frame that draws a complete assistant block names the record entry it draws.

"Report this answer" names a turn by ``turn_key``: the agent record's key for
the block (:func:`osprey.agent_record.contract.transcript_key` of the identity,
the transcript line's session id and uuid, and the block's index in the line's
content). The live stream stamps it on ``text``, ``thinking`` and ``tool_use``
frames once the complete message arrives; a reloaded page's replay stamps the
record's own key on the same frames. Both name the same entry.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)

from osprey.agent_record.contract import transcript_key
from osprey.agent_runner.events import TextEvent, ToolUseEvent, translate_message
from osprey.interfaces.web_terminal.operator_session import OperatorSession, turn_key
from osprey.interfaces.web_terminal.routes.session import _chat_turns, _transcript_nodes
from tests.interfaces.web_terminal._fakes import (
    collect_turn,
    result_message,
    sdk_seam,
    user_message,
)

IDENTITY = "local"
SESSION = "s-1"
KEYED = ("text", "thinking", "tool_use")


# ---- the event records -----------------------------------------------------


def test_assistant_blocks_carry_their_line_and_index():
    message = AssistantMessage(
        content=[ThinkingBlock("hm", "sig"), TextBlock("hi"), ToolUseBlock("t1", "Read", {})],
        model="claude-test",
        uuid="u-1",
        session_id=SESSION,
    )

    events = translate_message(message)

    assert [(e.session_id, e.uuid, e.block_index) for e in events] == [
        (SESSION, "u-1", 0),
        (SESSION, "u-1", 1),
        (SESSION, "u-1", 2),
    ]


def test_a_message_without_a_uuid_names_no_line():
    message = AssistantMessage(content=[TextBlock("hi")], model="claude-test", session_id=SESSION)

    (event,) = translate_message(message)

    assert event == TextEvent(text="hi", parent_tool_use_id=None)
    assert (event.session_id, event.uuid, event.block_index) == (None, None, None)


def test_a_user_message_tool_use_names_no_line():
    (event,) = translate_message(user_message([ToolUseBlock("t1", "Read", {})]))

    assert isinstance(event, ToolUseEvent)
    assert event.uuid is None


# ---- the key ---------------------------------------------------------------


def test_turn_key_is_the_record_key():
    assert turn_key(IDENTITY, SESSION, "u-1", 2) == transcript_key(IDENTITY, SESSION, "u-1", 2)


@pytest.mark.parametrize(
    ("identity", "session_id", "uuid", "index"),
    [
        (None, SESSION, "u-1", 0),
        (IDENTITY, None, "u-1", 0),
        (IDENTITY, SESSION, None, 0),
        (IDENTITY, SESSION, "u-1", None),
        (IDENTITY, "a:b", "u-1", 0),
        ("bad/identity", SESSION, "u-1", 0),
    ],
    ids=["no-identity", "no-session", "no-uuid", "no-index", "colon", "bad-identity"],
)
def test_turn_key_is_none_when_a_part_is_unusable(identity, session_id, uuid, index):
    assert turn_key(identity, session_id, uuid, index) is None


# ---- the live stream -------------------------------------------------------


class _Client:
    """An SDK client that answers a prompt the way the CLI writes the transcript.

    One line per block: reasoning, a tool call, then (after its result) the answer.
    """

    def __init__(self, *, session_id: str | None = SESSION) -> None:
        self._session_id = session_id
        self._prompts: asyncio.Queue[str] = asyncio.Queue()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def query(self, prompt):
        self._prompts.put_nowait(prompt)

    async def interrupt(self):
        return None

    def _assistant(self, block, uuid: str) -> AssistantMessage:
        return AssistantMessage(
            content=[block], model="claude-test", uuid=uuid, session_id=self._session_id
        )

    async def receive_response(self):
        await self._prompts.get()
        yield self._assistant(ThinkingBlock("let me look", "sig"), "u-think")
        yield self._assistant(ToolUseBlock("tu_1", "Read", {"file_path": "a"}), "u-call")
        yield user_message([ToolResultBlock("tu_1", "contents", is_error=False)])
        yield self._assistant(TextBlock("The answer."), "u-answer")
        yield result_message(session_id=SESSION)


async def _live(tmp_path: Path, client: _Client | None = None) -> list[dict[str, Any]]:
    session = OperatorSession(cwd=str(tmp_path), identity=IDENTITY)
    with sdk_seam(client or _Client()):
        await session.start()
        try:
            return await collect_turn(session, "what is in a")
        finally:
            await session.stop()


@pytest.mark.asyncio
async def test_live_frames_of_complete_blocks_carry_the_record_key(tmp_path):
    frames = await _live(tmp_path)

    keys = {f["type"]: f.get("turn_key") for f in frames if f["type"] in KEYED}
    assert keys == {
        "thinking": transcript_key(IDENTITY, SESSION, "u-think", 0),
        "tool_use": transcript_key(IDENTITY, SESSION, "u-call", 0),
        "text": transcript_key(IDENTITY, SESSION, "u-answer", 0),
    }


@pytest.mark.asyncio
async def test_live_frames_of_other_kinds_carry_no_key(tmp_path):
    frames = await _live(tmp_path)

    assert all("turn_key" not in f for f in frames if f["type"] not in KEYED)


@pytest.mark.asyncio
async def test_a_message_naming_no_session_is_keyed_on_the_reported_transcript(tmp_path):
    session = OperatorSession(cwd=str(tmp_path), identity=IDENTITY)
    with sdk_seam(_Client(session_id=None)):
        await session.start()
        try:
            await collect_turn(session, "first")  # the result reports the transcript
            frames = await collect_turn(session, "second")
        finally:
            await session.stop()

    (text,) = [f for f in frames if f["type"] == "text"]
    assert text["turn_key"] == transcript_key(IDENTITY, SESSION, "u-answer", 0)


# ---- the replay ------------------------------------------------------------


def _transcript(tmp_path: Path) -> Path:
    stamp = datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC).isoformat()

    def line(kind: str, uuid: str, content: Any) -> dict[str, Any]:
        return {
            "type": kind,
            "uuid": uuid,
            "sessionId": SESSION,
            "timestamp": stamp,
            "message": {"role": kind, "content": content},
        }

    entries = [
        line("user", "u-prompt", "what is in a"),
        line("assistant", "u-think", [{"type": "thinking", "thinking": "let me look"}]),
        line(
            "assistant",
            "u-call",
            [{"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"file_path": "a"}}],
        ),
        line(
            "user",
            "u-result",
            [{"type": "tool_result", "tool_use_id": "tu_1", "content": "contents"}],
        ),
        line("assistant", "u-answer", [{"type": "text", "text": "The answer."}]),
    ]
    path = tmp_path / f"{SESSION}.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    return path


def _replayed(tmp_path: Path) -> list[dict[str, Any]]:
    return [
        event
        for turn in _chat_turns(_transcript_nodes(_transcript(tmp_path)))
        for event in turn.get("events", [])
    ]


def test_replayed_frames_carry_the_record_key(tmp_path):
    frames = _replayed(tmp_path)

    keys = {f["type"]: f.get("turn_key") for f in frames if f["type"] in KEYED}
    assert keys == {
        "thinking": transcript_key(IDENTITY, SESSION, "u-think", 0),
        "tool_use": transcript_key(IDENTITY, SESSION, "u-call", 0),
        "text": transcript_key(IDENTITY, SESSION, "u-answer", 0),
    }


# ---- live and replay -------------------------------------------------------


@pytest.mark.asyncio
async def test_one_turn_has_the_same_key_live_and_after_a_reload(tmp_path):
    (tmp_path / "live").mkdir()
    (tmp_path / "replay").mkdir()
    live = await _live(tmp_path / "live")
    replayed = _replayed(tmp_path / "replay")

    def keys(frames: list[dict[str, Any]]) -> list[tuple[str, str]]:
        return [(f["type"], f["turn_key"]) for f in frames if f["type"] in KEYED]

    assert keys(live) == keys(replayed)
    assert len(keys(live)) == 3


@pytest.mark.asyncio
async def test_an_unnamed_session_keys_under_the_identity_the_record_reads_use(
    tmp_path, monkeypatch
):
    """The production pair: a pooled session names no identity, a reload reads under
    the terminal's. Both resolve the same user, so a reported turn survives a reload."""
    from types import SimpleNamespace

    from osprey.interfaces.web_terminal.routes.session import _identity
    from osprey_connectors.identity import TERMINAL_USER_ENV

    monkeypatch.setenv(TERMINAL_USER_ENV, "operator-a")
    session = OperatorSession(cwd=str(tmp_path))
    with sdk_seam(_Client()):
        await session.start()
        try:
            frames = await collect_turn(session, "what is in a")
        finally:
            await session.stop()

    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(terminal_user="operator-a"))
    )
    reader = _identity(request)  # type: ignore[arg-type]
    (text,) = [f for f in frames if f["type"] == "text"]
    assert text["turn_key"] == transcript_key(reader, SESSION, "u-answer", 0)
    assert reader == "operator-a"
