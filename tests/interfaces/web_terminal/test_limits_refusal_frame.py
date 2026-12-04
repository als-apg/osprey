"""A write the limits database refused reaches the browser as a refusal frame.

Three producers refuse such a write: the limits hook (before the tool runs),
the control-system server (its ``limits_violation`` envelope) and the python
executor (code the agent ran raised ``ChannelLimitsViolationError``). Each text
below comes from the real producer, and both the live stream and a reloaded
page's replay turn it into ``{reason: "limits_violation", phrase, violations}``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastmcp.exceptions import ToolError

import osprey.templates.claude_code.claude.hooks.osprey_limits as limits_hook
from osprey.agent_runner import ToolResultEvent
from osprey.interfaces.web_terminal.operator_session import _event_to_wire
from osprey.interfaces.web_terminal.routes.session import _chat_turns, _transcript_nodes
from osprey.interfaces.web_terminal.tool_preview import LIMITS_MARK, tool_result_refusal
from osprey.mcp_server.errors import make_error
from osprey.mcp_server.python_executor.executor import (
    _result_from_run,
    limits_violations_from_record,
)
from osprey.mcp_server.python_executor.tools import _response_builder
from osprey_connectors.errors import ChannelLimitsViolationError

WRITE = "mcp__controls__channel_write"
EXECUTE = "mcp__python__execute"
HOOK_LEAD = f"PreToolUse:{WRITE} hook error: [python3 .claude/hooks/osprey_limits.py]: "


def _violation_error(channel="SR:QF:SP", value=12.5, kind="MAX_EXCEEDED"):
    return ChannelLimitsViolationError(
        channel_address=channel,
        value=value,
        violation_type=kind,
        violation_reason=f"Value {value} above maximum 10.0",
        min_value=0.0,
        max_value=10.0,
    )


# ---- the three producers ---------------------------------------------------


def _hook_deny() -> str:
    """The limits hook's deny for one refused write, as the CLI hands it back."""
    exc = _violation_error()
    reason = limits_hook._deny_reason(
        [f"  SR:QF:SP=12.5: {exc}"], [limits_hook._refused_write("SR:QF:SP", 12.5, exc)]
    )
    return HOOK_LEAD + reason


def _server_envelope_from_connector() -> str:
    """The server's envelope for a write the connector refused (``details`` is one violation)."""
    import asyncio

    from osprey.mcp_server.control_system.error_handling import connector_error_handler

    async def refused() -> None:
        async with connector_error_handler("channel_write", connector_name="archiver"):
            raise _violation_error()

    with pytest.raises(ToolError) as raised:
        asyncio.run(refused())
    return str(raised.value)


def _server_envelope_from_precheck() -> str:
    """The server's own check before the write (``details`` lists every violation)."""
    with pytest.raises(ToolError) as raised:
        make_error(
            "limits_violation",
            "Channel limits violated: SR:QF:SP=12.5: Value 12.5 above maximum 10.0",
            ["Do NOT attempt to work around this limit."],
            details=[
                {
                    "channel": "SR:QF:SP",
                    "attempted_value": 12.5,
                    "violation_type": "MAX_EXCEEDED",
                    "reason": "Value 12.5 above maximum 10.0",
                    "max_value": 10.0,
                }
            ],
        )
    return str(raised.value)


def _executor_record(exc: BaseException) -> dict[str, Any]:
    """The run record the sandbox wrapper persists when the user code raised *exc*."""
    return {
        "success": False,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "stdout": "",
        "stderr": f"Traceback (most recent call last):\n  ...\n{type(exc).__name__}: {exc}",
    }


def _executor_error(tmp_path: Path, record: dict[str, Any]) -> str:
    """The python executor's tool error for a run whose record is *record*."""
    folder = tmp_path / "run"
    folder.mkdir(exist_ok=True)
    result = _result_from_run(
        folder,
        record,
        stdout_text="",
        stderr_text="",
        returncode=1,
        elapsed=0.1,
        control_target="va",
        pid=None,
    )
    with pytest.raises(ToolError) as raised:
        _response_builder._raise_failure(result, result.stderr, {"description": "set it"})
    return str(raised.value)


SR_QF = {"channel": "SR:QF:SP", "attempted_value": 12.5, "violation_type": "MAX_EXCEEDED"}


def _sources(tmp_path: Path) -> dict[str, tuple[str, dict[str, Any]]]:
    """Each producer's text, with the violation its refusal must carry."""
    return {
        "hook": (_hook_deny(), SR_QF),
        "server-connector": (_server_envelope_from_connector(), SR_QF),
        "server-precheck": (_server_envelope_from_precheck(), SR_QF),
        "executor": (
            _executor_error(tmp_path, _executor_record(_violation_error())),
            {"channel": "SR:QF:SP", "attempted_value": 12.5, "violation_type": "unknown"},
        ),
        "executor-typed-record": (
            _executor_error(
                tmp_path,
                {
                    **_executor_record(_violation_error()),
                    "limits_violation": SR_QF,
                },
            ),
            SR_QF,
        ),
    }


SOURCE_IDS = ["hook", "server-connector", "server-precheck", "executor", "executor-typed-record"]


# ---- the two paths ---------------------------------------------------------


def _write_transcript(path: Path, tool: str, content: object, is_error: bool) -> None:
    stamp = datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC).isoformat()
    entries = [
        {"type": "user", "timestamp": stamp, "message": {"role": "user", "content": "set it"}},
        {
            "type": "assistant",
            "timestamp": stamp,
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t1", "name": tool, "input": {}}],
            },
        },
        {
            "type": "user",
            "timestamp": stamp,
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": content,
                        "is_error": is_error,
                    }
                ],
            },
        },
    ]
    path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n")


def _live(content: object, is_error: bool) -> dict[str, Any]:
    frame = _event_to_wire(
        ToolResultEvent(
            tool_use_id="t1", content=content, is_error=is_error, parent_tool_use_id=None
        )
    )
    assert frame is not None
    return frame


def _replayed(tmp_path: Path, tool: str, content: object, is_error: bool) -> dict[str, Any]:
    transcript = tmp_path / "session.jsonl"
    _write_transcript(transcript, tool, content, is_error)
    (event,) = [
        event
        for turn in _chat_turns(_transcript_nodes(transcript))
        for event in turn.get("events", [])
        if event["type"] == "tool_result"
    ]
    return event


@pytest.mark.parametrize("source", SOURCE_IDS)
@pytest.mark.parametrize("as_blocks", [False, True], ids=["string", "text-blocks"])
def test_each_source_is_a_limits_refusal_live_and_replayed(tmp_path, source, as_blocks):
    text, violation = _sources(tmp_path)[source]
    tool = EXECUTE if source.startswith("executor") else WRITE
    content: object = [{"type": "text", "text": text}] if as_blocks else text

    live = _live(content, True)
    replayed = _replayed(tmp_path, tool, content, True)

    assert live["refusal"] is not None
    assert live["refusal"]["reason"] == "limits_violation"
    assert live["refusal"]["violations"] == [violation]
    assert "SR:QF:SP = 12.5" in live["refusal"]["phrase"]
    assert replayed["refusal"] == live["refusal"]
    assert replayed["preview"] == live["preview"]
    assert f"[{LIMITS_MARK}: " not in live["preview"]


@pytest.mark.parametrize("source", SOURCE_IDS)
def test_no_source_is_a_refusal_unless_it_is_an_error(tmp_path, source):
    text, _ = _sources(tmp_path)[source]

    assert _live(text, False)["refusal"] is None
    assert tool_result_refusal(text, False) == (None, text)


def test_the_phrase_names_the_channel_value_and_type():
    refusal, _ = tool_result_refusal(_hook_deny(), True)

    assert refusal is not None
    assert refusal["phrase"] == "The channel limits refused SR:QF:SP = 12.5 (MAX_EXCEEDED)."


def test_an_unknown_type_is_left_out_of_the_phrase(tmp_path):
    text = _executor_error(tmp_path, _executor_record(_violation_error()))

    refusal, _ = tool_result_refusal(text, True)

    assert refusal is not None
    assert refusal["phrase"] == "The channel limits refused SR:QF:SP = 12.5."


def test_a_batch_names_every_refused_write():
    first = _violation_error("A:SP", 5, "READ_ONLY_CHANNEL")
    second = _violation_error("B:SP", "on", "UNLISTED_CHANNEL")
    text = HOOK_LEAD + limits_hook._deny_reason(
        ["  A:SP=5: x", "  B:SP=on: y"],
        [
            limits_hook._refused_write("A:SP", 5, first),
            limits_hook._refused_write("B:SP", "on", second),
        ],
    )

    refusal, stripped = tool_result_refusal(text, True)

    assert refusal is not None
    assert refusal["phrase"] == (
        "The channel limits refused 2 writes: "
        "A:SP = 5 (READ_ONLY_CHANNEL); B:SP = on (UNLISTED_CHANNEL)."
    )
    assert "BLOCKED for safety." in stripped
    assert LIMITS_MARK not in stripped


def test_the_executor_envelope_keeps_its_shape_with_the_mark_stripped(tmp_path):
    text = _executor_error(tmp_path, _executor_record(_violation_error()))

    _, stripped = tool_result_refusal(text, True)
    envelope = json.loads(stripped)

    assert envelope["error_type"] == "execution_error"
    assert envelope["details"]["kind"] == "script_error"
    assert LIMITS_MARK not in envelope["error_message"]
    assert "CHANNEL LIMITS VIOLATION" in envelope["error_message"]


def test_the_executor_mark_survives_a_long_traceback(tmp_path):
    record = _executor_record(_violation_error())
    record["stderr"] = "x" * 5000 + record["stderr"]

    refusal, _ = tool_result_refusal(_executor_error(tmp_path, record), True)

    assert refusal is not None
    assert refusal["violations"][0]["channel"] == "SR:QF:SP"


def test_another_script_error_is_no_limits_refusal(tmp_path):
    text = _executor_error(tmp_path, _executor_record(ZeroDivisionError("division by zero")))

    assert tool_result_refusal(text, True) == (None, text)


def test_an_executor_timeout_carries_no_mark_whatever_its_record(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    result = _result_from_run(
        folder,
        _executor_record(_violation_error()),
        stdout_text="",
        stderr_text="",
        returncode=1,
        elapsed=0.1,
        control_target="va",
        pid=None,
    )
    result.failure_kind = "timeout"
    with pytest.raises(ToolError) as raised:
        _response_builder._raise_failure(result, result.stderr, {})

    assert LIMITS_MARK not in str(raised.value)


def test_another_server_error_is_no_limits_refusal():
    with pytest.raises(ToolError) as raised:
        make_error("timeout", "limits_violation was not the problem", [], details={})
    text = str(raised.value)

    assert tool_result_refusal(text, True) == (None, text)


def test_a_mark_that_is_not_a_list_of_writes_is_no_refusal():
    text = 'Nope.\n[osprey-limits: {"channel": "A"}]'

    assert tool_result_refusal(text, True) == (None, text)


def test_a_connectors_trailer_still_wins():
    from osprey_connectors.refusals import refusal_text

    text = refusal_text("switch_off", "real")

    refusal, _ = tool_result_refusal(text, True)

    assert refusal is not None
    assert refusal["reason"] == "switch_off"


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (None, []),
        ({"error_type": "ValueError", "error_message": "Channel Address: A"}, []),
        ({"error_type": "ChannelLimitsViolationError", "error_message": "no lines"}, []),
        (
            {
                "error_type": "ChannelLimitsViolationError",
                "error_message": str(_violation_error("A:B", "text value", "X")),
            },
            [{"channel": "A:B", "attempted_value": "text value", "violation_type": "unknown"}],
        ),
    ],
    ids=["no-record", "other-error", "no-channel-line", "string-value"],
)
def test_the_executor_reads_the_refused_write_from_the_record(record, expected):
    assert limits_violations_from_record(record) == expected


def test_the_hook_and_the_executor_spell_the_mark_alike():
    assert limits_hook.LIMITS_MARK == _response_builder.LIMITS_MARK == LIMITS_MARK
