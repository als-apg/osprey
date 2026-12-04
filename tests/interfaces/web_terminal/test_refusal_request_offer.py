"""A refusal frame offers the request that could lift it, or nothing (D13).

The terminal server puts a ``request`` member on every refusal it sends:
``{kind, facts, subject_key}`` when the reason offers a request and
``requests.enabled`` is on, else ``None``. The tool the refusal answers comes
from its ``tool_use``. This holds on the live stream and on a reloaded page's
replay, for refusals raised by a tool and by a hook alike.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import ToolResultBlock, ToolUseBlock

import osprey.templates.claude_code.claude.hooks.osprey_limits as limits_hook
from osprey.interfaces.web_terminal.operator_session import (
    OperatorSession,
    offer_request,
    offer_requests,
    requests_on_in,
)
from osprey.interfaces.web_terminal.routes.session import _chat_turns, _transcript_nodes
from osprey_connectors.errors import ChannelLimitsViolationError
from osprey_connectors.refusals import refusal_text
from tests.interfaces.web_terminal._fakes import (
    assistant_message,
    collect_turn,
    result_message,
    sdk_seam,
    user_message,
)

WRITE = "mcp__controls__channel_write"
HOOK_LEAD = f"PreToolUse:{WRITE} hook error: [python3 .claude/hooks/osprey_limits.py]: "


def _tier_deny() -> str:
    return refusal_text("tier_never", "real")


def _limits_hook_deny() -> str:
    """The limits hook's deny for one refused write, as the CLI hands it back."""
    exc = ChannelLimitsViolationError(
        channel_address="SR:QF:SP",
        value=12.5,
        violation_type="MAX_EXCEEDED",
        violation_reason="Value 12.5 above maximum 10.0",
        min_value=0.0,
        max_value=10.0,
    )
    reason = limits_hook._deny_reason(
        [f"  SR:QF:SP=12.5: {exc}"], [limits_hook._refused_write("SR:QF:SP", 12.5, exc)]
    )
    return HOOK_LEAD + reason


ACCESS = {
    "kind": "access",
    "facts": {"tool": WRITE, "reason": "tier_never"},
    "subject_key": f"{WRITE}:tier_never",
}


def _assert_machine_data(request: dict[str, Any] | None) -> None:
    assert request is not None
    assert request["kind"] == "machine_data"
    assert request["facts"]["channel"] == "SR:QF:SP"
    assert request["facts"]["attempted_value"] == 12.5
    assert request["subject_key"] == "SR:QF:SP"


# Texts whose refusal offers nothing: a write authorization, a retry.
NOTHING = [
    ("write-authorization", refusal_text("auth_channel", "real")),
    ("retry", refusal_text("switching", "real")),
    ("unscheduled", refusal_text("owner_unscheduled", "real")),
]


# ---- the live stream -------------------------------------------------------


class _Client:
    """An SDK client that answers a prompt with one write call refused by *text*."""

    def __init__(self, text: str, tool: str = WRITE) -> None:
        self._text = text
        self._tool = tool
        self._prompts: asyncio.Queue[str] = asyncio.Queue()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def query(self, prompt):
        self._prompts.put_nowait(prompt)

    async def interrupt(self):
        return None

    async def receive_response(self):
        await self._prompts.get()
        yield assistant_message([ToolUseBlock("tu_1", self._tool, {"value": 1})])
        yield user_message([ToolResultBlock("tu_1", self._text, is_error=True)])
        yield result_message()


def _project(tmp_path: Path, enabled: bool | None) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    if enabled is not None:
        (project / "config.yml").write_text(f"requests:\n  enabled: {str(enabled).lower()}\n")
    return project


async def _live(tmp_path: Path, text: str, *, enabled: bool | None = None) -> dict[str, Any]:
    session = OperatorSession(cwd=str(_project(tmp_path, enabled)))
    with sdk_seam(_Client(text)):
        await session.start()
        try:
            frames = await collect_turn(session, "set it")
        finally:
            await session.stop()
    (frame,) = [f for f in frames if f["type"] == "tool_result"]
    return frame


@pytest.mark.asyncio
async def test_live_tier_refusal_offers_access_with_tool_and_reason(tmp_path):
    frame = await _live(tmp_path, _tier_deny())

    assert frame["refusal"]["reason"] == "tier_never"
    assert frame["refusal"]["request"] == ACCESS


@pytest.mark.asyncio
async def test_live_limits_hook_refusal_offers_machine_data(tmp_path):
    frame = await _live(tmp_path, _limits_hook_deny(), enabled=True)

    assert frame["refusal"]["reason"] == "limits_violation"
    _assert_machine_data(frame["refusal"]["request"])


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [t for _, t in NOTHING], ids=[i for i, _ in NOTHING])
async def test_live_refusal_that_no_request_lifts_offers_null(tmp_path, text):
    frame = await _live(tmp_path, text)

    assert frame["refusal"] is not None
    assert frame["refusal"]["request"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [_tier_deny(), _limits_hook_deny()], ids=["tier", "limits"])
async def test_live_refusal_with_requests_off_offers_null(tmp_path, text):
    frame = await _live(tmp_path, text, enabled=False)

    assert frame["refusal"] is not None
    assert frame["refusal"]["request"] is None


# ---- the replay ------------------------------------------------------------


def _replayed(tmp_path: Path, text: str, *, requests_on: bool) -> dict[str, Any]:
    stamp = datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC).isoformat()
    entries = [
        {"type": "user", "timestamp": stamp, "message": {"role": "user", "content": "set it"}},
        {
            "type": "assistant",
            "timestamp": stamp,
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t1", "name": WRITE, "input": {}}],
            },
        },
        {
            "type": "user",
            "timestamp": stamp,
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": text, "is_error": True}
                ],
            },
        },
    ]
    transcript = tmp_path / "session.jsonl"
    transcript.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    events = [
        event
        for turn in _chat_turns(_transcript_nodes(transcript))
        for event in turn.get("events", [])
    ]
    offered = offer_requests(events, requests_on=requests_on)
    (frame,) = [e for e in offered if e["type"] == "tool_result"]
    return frame


def test_replayed_tier_refusal_offers_access(tmp_path):
    frame = _replayed(tmp_path, _tier_deny(), requests_on=True)

    assert frame["refusal"]["request"] == ACCESS


def test_replayed_limits_refusal_offers_machine_data(tmp_path):
    frame = _replayed(tmp_path, _limits_hook_deny(), requests_on=True)

    _assert_machine_data(frame["refusal"]["request"])


@pytest.mark.parametrize("text", [t for _, t in NOTHING], ids=[i for i, _ in NOTHING])
def test_replayed_refusal_that_no_request_lifts_offers_null(tmp_path, text):
    frame = _replayed(tmp_path, text, requests_on=True)

    assert frame["refusal"]["request"] is None


def test_replayed_refusal_with_requests_off_offers_null(tmp_path):
    frame = _replayed(tmp_path, _tier_deny(), requests_on=False)

    assert frame["refusal"]["request"] is None


@pytest.mark.asyncio
async def test_live_and_replay_offer_the_same_request(tmp_path):
    (tmp_path / "live").mkdir()
    (tmp_path / "replay").mkdir()
    live = await _live(tmp_path / "live", _limits_hook_deny())
    replayed = _replayed(tmp_path / "replay", _limits_hook_deny(), requests_on=True)

    assert replayed["refusal"] == live["refusal"]


# ---- the helpers -----------------------------------------------------------


def test_a_frame_without_a_refusal_is_left_as_it_is():
    frame = {"type": "tool_result", "tool_use_id": "t1", "refusal": None}

    assert offer_request(frame, WRITE, requests_on=True) == frame


def test_offer_request_does_not_change_the_frame_it_was_given():
    frame = {"type": "tool_result", "refusal": {"reason": "tier_never", "phrase": "p"}}

    offered = offer_request(frame, WRITE, requests_on=True)

    assert "request" not in frame["refusal"]
    assert offered["refusal"]["request"] == ACCESS


def test_a_refusal_with_no_tool_seen_still_offers_access_by_reason():
    frame = {"type": "tool_result", "refusal": {"reason": "tier_never", "phrase": "p"}}

    request = offer_request(frame, None, requests_on=True)["refusal"]["request"]

    assert request == {
        "kind": "access",
        "facts": {"tool": None, "reason": "tier_never"},
        "subject_key": "tier_never",
    }


@pytest.mark.parametrize(
    ("config", "on"),
    [
        (None, True),
        ("requests:\n  enabled: true\n", True),
        ("requests:\n  enabled: false\n", False),
        ("other: 1\n", True),
        ("{not yaml", True),
    ],
    ids=["no-config", "on", "off", "unspelled", "unreadable"],
)
def test_requests_on_in_reads_the_project_config(tmp_path, config, on):
    if config is not None:
        (tmp_path / "config.yml").write_text(config)

    assert requests_on_in(tmp_path) is on
