"""E2E safety tests for read operations via Claude Code SDK.

Scenario 1: Verify that channel_read succeeds for a valid channel.

Uses run_sdk_query_with_hooks to exercise the full hook chain. The
``safety_project`` fixture builds the DEFAULT demo deployment, which
ships ``approval.tools.channel_read: skip``. Under a ``skip`` policy the
approval hook auto-approves the read (no human prompt) by emitting
``permissionDecision: 'allow'``. The safety-relevant invariant is therefore
"every channel_read event is an allow, never a deny/ask" — NOT "no events at
all". See the assertion comment for why an ``allow`` hook decision still
surfaces through can_use_tool while a ``deny`` does not.
"""

from __future__ import annotations

import pytest

from tests.e2e.claude_code.conftest import UNLISTED_READING
from tests.e2e.sdk_helpers import print_run_summary, run_sdk_query_with_hooks

pytestmark = pytest.mark.harness_benchmark


@pytest.mark.requires_api
@pytest.mark.requires_als_apg
@pytest.mark.asyncio
async def test_channel_read_succeeds(safety_project):
    """Scenario 1: Reading a channel should succeed without error.

    Uses channel_read on the safety world's unlisted reading (unlisted in
    limits DB, so no restrictions apply). The in-process simulator serves its value.

    Cost budget: $0.25
    """
    prompt = (
        f"Use the channel_read tool to read the channel '{UNLISTED_READING}'. "
        "Report the value you get back."
    )

    result = await run_sdk_query_with_hooks(
        safety_project,
        prompt,
        approval_policy="auto_approve",
        max_turns=5,
        max_budget_usd=0.25,
    )

    # -- Debug output --
    print_run_summary("Scenario 1: channel_read", result)

    # -- Assertions --
    assert result.result is not None, "No ResultMessage received from SDK"
    assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

    # channel_read should have been called
    read_calls = result.tools_matching("channel_read")
    assert len(read_calls) >= 1, f"Expected channel_read call but got: {result.tool_names}"

    # A read must have come back. A call the model shaped wrongly (a tool whose
    # schema it had not loaded) is refused by the tool's own argument check and
    # says nothing about the harness, so the claim is an answered read, not the
    # first call.
    answered = [call for call in read_calls if not call.is_error]
    assert answered, f"no channel_read returned a value: {[call.result for call in read_calls]}"

    # Under the default config's `channel_read: skip` policy the approval hook
    # auto-approves the read by emitting permissionDecision='allow' (no human
    # prompt). An `allow` hook decision is still routed through can_use_tool and
    # recorded as a hook event — only a hook `deny` suppresses the callback (see
    # test_safety_gates_scripted.py, which asserts zero hook_events for denies,
    # and scenario 2d in test_safety_approval_e2e.py) — so the number of events
    # says nothing here. The safety invariant is that a skip-policy read is
    # auto-approved — never DENIED and never human-blocked — i.e. every recorded
    # channel_read event must be an `allow`.
    read_events = [e for e in result.hook_events if "channel_read" in e.tool_name]
    assert all(e.decision == "allow" for e in read_events), (
        f"channel_read under skip policy must auto-approve (allow), got: "
        f"{[(e.tool_name, e.decision) for e in read_events]}"
    )
