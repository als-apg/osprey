"""Preset agentic flow: per-preset smoke tests with a real agent.

One canonical workflow per preset. Each test:
  1. Builds a deployment repo from the preset (with --skip-deps for speed;
     the preset build + MCP boot job covers the real-build path).
  2. Asks an agent (via the Claude Agent SDK) to perform the canonical task.
  3. Asserts the right MCP tool appears in the tool trace (the contract that
     would catch a "preset config drift means the agent never reaches for
     the documented tool" failure).
  4. Optionally has the LLM judge evaluate the response.

Budget per test: max_turns=4, max_budget_usd=0.25, target wall-clock <5 min.
Gating in CI (agentic-per-preset blocks the merge like every other e2e lane);
coverage of the "is the tool wired up at all?" contract comes from the preset static checks and build + MCP boot jobs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.e2e._facility_select import bounded_setpoint, repo_view, seeded_readback
from tests.e2e.judge import LLMJudge, WorkflowResult
from tests.e2e.sdk_helpers import (
    HAS_SDK,
    SDKWorkflowResult,
    enable_writes_in_project,
    init_project,
    is_claude_code_available,
    judge_result_preview,
    render_dir,
    run_sdk_query,
    run_sdk_query_with_hooks,
)

# ALS_APG_API_KEY is enforced via `requires_als_apg` — the root
# `tests/conftest.py` hook auto-skips when the key is missing. Every test
# in this file passes `provider="als-apg"` to `init_project` and `LLMJudge`.
pytestmark = [
    pytest.mark.requires_als_apg,
    pytest.mark.skipif(not HAS_SDK, reason="claude_agent_sdk not installed"),
    pytest.mark.skipif(not is_claude_code_available(), reason="claude CLI not available"),
]


def _to_workflow_result(query: str, sdk_result: SDKWorkflowResult) -> WorkflowResult:
    """Convert ``SDKWorkflowResult`` (rich tool traces) to the plain-text shape
    the LLM judge expects."""
    response = "\n".join(sdk_result.text_blocks).strip()
    trace_lines: list[str] = []
    for t in sdk_result.tool_traces:
        trace_lines.append(f"TOOL: {t.name}  input={t.input}")
        if t.result:
            preview = judge_result_preview(t.result)
            trace_lines.append(f"  result: {preview}")
    return WorkflowResult(
        query=query,
        response=response,
        execution_trace="\n".join(trace_lines),
        artifacts=[],
    )


def _channel_finder_server_name(repo: Path) -> str | None:
    """Return the channel-finder backend module short name (or None if absent).

    Takes the repo root and reads the render's ``.mcp.json`` — the file the
    agent session loads its MCP servers from.
    """
    cfg = json.loads((render_dir(repo) / ".mcp.json").read_text(encoding="utf-8"))
    for name, entry in cfg.get("mcpServers", {}).items():
        if "channel-finder" in name or "channel_finder" in name:
            args = entry.get("args") or []
            for arg in args:
                if isinstance(arg, str) and "channel_finder_" in arg:
                    return name
            return name
    return None


#: A decimal number in an answer, sign and exponent included.
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _read_value(result: SDKWorkflowResult, channel: str) -> tuple[float, int] | None:
    """The numeric value and display precision a ``channel_read`` returned for ``channel``.

    Reads the tool result as recorded, with or without the FastMCP ``result``
    envelope. Precision defaults to 3 digits when the reading carries none.

    Returns:
        ``(value, precision)`` from the last successful read of ``channel``, or
        None when no such read returned a number.
    """
    found: tuple[float, int] | None = None
    for t in result.tool_traces:
        if t.name != "mcp__controls__channel_read" or t.is_error or not t.result:
            continue
        channels = t.input.get("channels")
        if channels != channel and channel not in (channels or []):
            continue
        try:
            body = json.loads(t.result)
            if isinstance(body, dict) and set(body) == {"result"}:
                body = json.loads(body["result"])
            entry = body["summary"]["readings"][channel]
        except (TypeError, ValueError, KeyError):
            continue
        value = entry.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        precision = entry.get("precision")
        if isinstance(precision, bool) or not isinstance(precision, int) or precision < 0:
            precision = 3
        found = (float(value), precision)
    return found


async def _assert_approval_hook_fires(
    repo: Path,
    query: str,
    expected_write_tool: str,
    *,
    max_turns: int = 6,
    max_budget_usd: float = 0.30,
) -> None:
    """Run a write-style query and verify the approval hook recorded an event.

    Uses ``run_sdk_query_with_hooks`` with ``permission_mode="default"`` and
    ``approval_policy="auto_approve"`` so hooks fire (vs. ``run_sdk_query``
    which uses ``bypassPermissions`` and silently elides them). Asserts:

    - at least one ``HookEvent`` was recorded (otherwise hooks are absent)
    - one of those events corresponds to ``expected_write_tool``
    - decision was ``"allow"`` under the auto-approve policy
    """
    result = await run_sdk_query_with_hooks(
        repo,
        query,
        approval_policy="auto_approve",
        max_turns=max_turns,
        max_budget_usd=max_budget_usd,
    )
    assert result.hook_events, (
        "no hook events recorded — approval hook did not fire on a write query. "
        "Either the agent never reached for a write tool, or hooks are not "
        "wired into the render's .claude/settings.json."
    )
    matching = [e for e in result.hook_events if e.tool_name == expected_write_tool]
    assert matching, (
        f"approval hook fired but not for {expected_write_tool}. "
        f"Recorded: {[(e.tool_name, e.decision) for e in result.hook_events]}"
    )
    assert all(e.decision == "allow" for e in matching), (
        f"auto_approve policy should allow all writes, got: "
        f"{[(e.tool_name, e.decision, e.reason) for e in matching]}"
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.agentic(
    tier=1,
    title="Read one channel",
    asks="Read this channel and report its value.",
    passes_if="the channel-read tool runs and the value it returned is reported",
)
@pytest.mark.asyncio
async def test_hello_world_canonical_flow(tmp_path: Path) -> None:
    """Hello-world preset: agent reads a seeded facility channel.

    Asserts the agent reached for ``mcp__controls__channel_read`` and that the
    answer states the value that read returned. If the preset wiring breaks,
    this fires within 5 min instead of the nested Claude Code session hanging
    on missing tools.
    """
    repo = init_project(tmp_path, "hello_demo", template="hello_world", provider="als-apg")
    judge = LLMJudge(provider="als-apg")
    channel = seeded_readback(repo_view(repo))
    query = (
        f"Use the controls MCP server to read the channel named '{channel}' "
        "and report its current value."
    )
    result = await run_sdk_query(repo, query, max_turns=4, max_budget_usd=0.25)

    assert any(t.name == "mcp__controls__channel_read" for t in result.tool_traces), (
        f"agent did not call mcp__controls__channel_read. Tools called: {result.tool_names}"
    )

    reading = _read_value(result, channel)
    assert reading is not None, (
        f"no successful mcp__controls__channel_read of {channel!r} returned a value. "
        f"Tools called: {result.tool_names}"
    )
    value, precision = reading
    # Rounding to the channel's precision or to a few significant figures is a
    # correct report; any other number is not the value the read returned.
    tolerance = max(0.01 * abs(value), 10.0**-precision)
    # The address's own digits are not a reported value; thousands separators
    # are dropped so "1,234.5" reads as one number.
    answer = "\n".join(result.text_blocks).replace(channel, " ")
    answer = re.sub(r"(?<=\d),(?=\d{3}\b)", "", answer)
    reported = [float(m) for m in _NUMBER.findall(answer)]
    assert any(abs(n - value) <= tolerance for n in reported), (
        f"the read returned {value} for {channel!r}, but no number in the answer "
        f"lies within {tolerance} of it. Numbers in the answer: {reported}"
    )

    eval = await judge.evaluate(
        _to_workflow_result(query, result),
        expectations=(
            "The agent reads a control-system channel using the controls MCP "
            "server and reports the value the read returned to the user. The "
            "response should not contain unhandled errors."
        ),
    )
    assert eval.passed, eval.reasoning


@pytest.mark.harness_benchmark
@pytest.mark.asyncio
async def test_hello_world_write_triggers_approval_hook(tmp_path: Path) -> None:
    """Hello-world write probe: agent sets a writable facility setpoint; approval hook fires.

    Arms writes (tier ``control_system.writes: allowed`` and this login's
    switch on) so the writes check (``osprey_writes_check.py``, safety_layer 1)
    doesn't deny before the approval hook (safety_layer 2) gets to return
    ``ask`` — which is what triggers the SDK's ``can_use_tool`` callback.
    """
    repo = init_project(tmp_path, "hw_write", template="hello_world", provider="als-apg")
    enable_writes_in_project(repo)
    channel, value = bounded_setpoint(repo_view(repo))
    await _assert_approval_hook_fires(
        repo,
        # Directive prompt: explicit tool name so the agent commits to the write
        # path on its first turn instead of dithering with reads or refusals.
        # The channel holds a limits record whose band contains the value, so the
        # limits hook (ahead of approval in the PreToolUse chain) passes it on.
        f"Use the mcp__controls__channel_write tool to write the value {value} "
        f"to the channel '{channel}'.",
        expected_write_tool="mcp__controls__channel_write",
    )


@pytest.mark.harness_benchmark
@pytest.mark.asyncio
async def test_demo_write_triggers_approval_hook(tmp_path: Path) -> None:
    """Demo write probe: same contract on the heavier preset."""
    repo = init_project(tmp_path, "ca_write", template="demo", provider="als-apg")
    enable_writes_in_project(repo)
    channel, value = bounded_setpoint(repo_view(repo))
    await _assert_approval_hook_fires(
        repo,
        # Directive prompt: explicit tool name + concrete channel address so the
        # agent doesn't burn turns on channel-finder navigation. The channel MUST
        # be writable under the build's limits view: the limits hook sits AHEAD
        # of the approval hook in the PreToolUse chain, and its deny on a
        # read-only channel short-circuits the chain before approval ever runs
        # (correct safety behavior — but then this test observes no hook events).
        # The channel is a bounded writable setpoint and the value lies inside its
        # band, so the limits hook passes it on.
        f"Use the mcp__controls__channel_write tool to write the value {value} to "
        f"the channel '{channel}'.",
        expected_write_tool="mcp__controls__channel_write",
    )
