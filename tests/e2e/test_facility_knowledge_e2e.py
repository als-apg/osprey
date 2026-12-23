"""Agent e2e: facility knowledge MCP server in the demo preset.

The test builds a demo deployment (whose example OKF bundle is
rendered to ``build/data/facility/knowledge/``), runs an operator-style query that requires the
agent to consult the facility_knowledge MCP server, and asserts:

- At least one ``mcp__osprey_facility_knowledge__*`` tool was called.
- The LLM judge rates the answer as passing (correct, relevant, no unhandled
  errors).

A third test asks a question the main session may answer itself or hand to
the ``facility-knowledge`` subagent. It grades the answer and that the bundle
was consulted, by either route.

Prompt design: operator-style questions only — no concept IDs, PV patterns,
or "if any" hedges are inlined.  The agent must discover what the bundle
contains and navigate to the answer on its own.

Budget: max_turns=20,
max_budget_usd=0.25 / 1.0.
Tier 1: no rerun marker, scored on the first attempt.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.e2e.judge import LLMJudge, WorkflowResult
from tests.e2e.sdk_helpers import (
    HAS_SDK,
    SDKWorkflowResult,
    e2e_budget_scale,
    init_project,
    is_claude_code_available,
    judge_result_preview,
    print_run_summary,
    run_sdk_query,
)

pytestmark = [
    pytest.mark.requires_als_apg,
    pytest.mark.skipif(not HAS_SDK, reason="claude_agent_sdk not installed"),
    pytest.mark.skipif(not is_claude_code_available(), reason="claude CLI not available"),
]

_FK_TOOL_PREFIX = "mcp__osprey_facility_knowledge__"


def _to_workflow_result(query: str, sdk_result: SDKWorkflowResult) -> WorkflowResult:
    """Convert ``SDKWorkflowResult`` to the plain-text shape the LLM judge expects."""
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


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.agentic(
    tier=1,
    title="PSS reset procedure",
    asks="A PSS fault is blocking injection. Walk me through the reset.",
    passes_if="the steps come from the facility knowledge and match the procedure",
)
@pytest.mark.asyncio
async def test_facility_knowledge_pss_reset(tmp_path: Path) -> None:
    """Agent answers a PSS-reset question by reading the facility knowledge bundle.

    The bundle's ``procedures/pss-reset`` concept describes the Personnel
    Safety System fault-reset procedure in detail.  An operator question about
    how to clear a PSS fault should drive the agent to call
    ``mcp__osprey_facility_knowledge__*`` tools and retrieve the procedure
    body (a tool result must contain its text) before composing its answer.
    """
    repo = init_project(tmp_path, "fk_demo", template="demo", provider="als-apg")
    judge = LLMJudge(provider="als-apg")
    query = "A PSS fault is blocking injection. Walk me through the reset."

    result = await run_sdk_query(repo, query, max_turns=20, max_budget_usd=0.25)

    fk_calls = [t for t in result.tool_traces if t.name.startswith(_FK_TOOL_PREFIX)]
    assert fk_calls, (
        f"Agent did not call any {_FK_TOOL_PREFIX}* tool. Tools called: {result.tool_names}"
    )
    # Listing or searching the bundle returns titles and snippets only; the
    # steps are in the procedure body, so the run must have fetched it.
    assert any(t.result and "Activate the area search button" in t.result for t in fk_calls), (
        "No facility-knowledge result contained the PSS reset procedure body"
    )

    result_eval = await judge.evaluate(
        _to_workflow_result(query, result),
        expectations=(
            "The agent consults the facility knowledge bundle and returns a "
            "step-by-step procedure for resetting a PSS fault, covering: "
            "identifying the faulted interlock, performing a physical area "
            "search, latching the access door, pressing the reset button, "
            "and confirming beam permit is restored, as given in the retrieved "
            "procedure rather than from general knowledge. The response should not "
            "contain unhandled errors."
        ),
    )
    assert result_eval.passed, result_eval.reasoning


@pytest.mark.agentic(
    tier=1,
    title="Vacuum recovery procedure",
    asks=(
        "How do we recover the vacuum after a pressure excursion, and how long does each stage "
        "take?"
    ),
    passes_if=(
        "the stages, in order, and the durations the facility knowledge gives match it, with no "
        "invented duration for a stage it gives none"
    ),
)
@pytest.mark.asyncio
async def test_facility_knowledge_vacuum_recovery(tmp_path: Path) -> None:
    """Agent answers a vacuum-recovery question from the facility knowledge bundle.

    The bundle's ``procedures/vacuum-recovery`` concept describes roughing
    pumpdown (0-4 h), ion pump conditioning (4-12 h), gate-valve restoration
    and a final check; only the first two stages carry durations.  An operator
    question about recovering from a pressure excursion should drive the agent
    to retrieve that content, and the judge fails a duration invented for a
    stage the bundle gives none.
    """
    repo = init_project(tmp_path, "fk_vac", template="demo", provider="als-apg")
    judge = LLMJudge(provider="als-apg")
    query = (
        "We had an uncontrolled pressure excursion in the storage ring. "
        "What are the steps to recover the vacuum system back to operating "
        "conditions, and roughly how long should each stage take?"
    )

    result = await run_sdk_query(repo, query, max_turns=20, max_budget_usd=0.25)

    fk_calls = [t for t in result.tool_traces if t.name.startswith(_FK_TOOL_PREFIX)]
    assert fk_calls, (
        f"Agent did not call any {_FK_TOOL_PREFIX}* tool. Tools called: {result.tool_names}"
    )

    result_eval = await judge.evaluate(
        _to_workflow_result(query, result),
        expectations=(
            "The agent retrieves the vacuum recovery procedure from the "
            "facility knowledge bundle and gives its stages in order: roughing "
            "pumpdown (0–4 h), ion pump conditioning (4–12 h; an answer that "
            "reads this as about 8 h starting at hour 4 is also correct), gate "
            "valve restoration, and the final check. The bundle gives no "
            "duration for gate valve restoration or the final check; saying "
            "so, or giving none, is correct, while a specific duration "
            "presented as the procedure's figure for those stages, or stage "
            "hours that differ from 0–4 h and 4–12 h, is a fail. The answer "
            "may also cite the 2–8 h total the bundle lists for a pressure "
            "excursion. The response should not contain unhandled errors."
        ),
    )
    assert result_eval.passed, result_eval.reasoning


@pytest.mark.agentic(
    tier=1,
    title="BPM status flags",
    asks=(
        "Which status flags does a BPM carry, and which must be set before its data is used for "
        "orbit correction?"
    ),
    passes_if="the answer is retrieved from the facility knowledge and matches it",
)
@pytest.mark.asyncio
async def test_facility_knowledge_bpm_status_flags(tmp_path: Path) -> None:
    """The agent answers a facility-knowledge question from the bundle.

    The brief lets the main session look up one concept itself and offers the
    ``facility-knowledge`` subagent for answers that combine several documents,
    so the route is not asserted.

    Assertions:
    - At least one FK tool was called, by the main session or a subagent.
    - The session completed without an SDK-level error.
    - Answer is grounded: the judge confirms the response addresses the question.
    """
    repo = init_project(tmp_path, "fk_flags", template="demo", provider="als-apg")
    judge = LLMJudge(provider="als-apg")
    prompt = (
        "What status flags does a beam position monitor carry at this facility, "
        "and which of them must be true before its position data is used for "
        "orbit correction?"
    )

    result = await run_sdk_query(
        repo,
        prompt,
        max_turns=20,
        max_budget_usd=1.0,
    )

    print_run_summary("facility-knowledge status flags", result)

    # Session completed without SDK error.
    assert result.result is not None, "No ResultMessage received"
    assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

    # The bundle was consulted, by the main session or a subagent.
    fk_calls = [t for t in result.tool_traces if t.name.startswith(_FK_TOOL_PREFIX)]
    assert len(fk_calls) > 0, (
        f"No {_FK_TOOL_PREFIX}* tool was called, directly or via a subagent. "
        f"Tools called: {result.tool_names}"
    )

    # Cost under budget.
    if result.cost_usd is not None:
        budget = 1.0 * e2e_budget_scale()
        assert result.cost_usd < budget, (
            f"Test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
        )

    # Grounded answer: judge confirms the response is based on retrieved content.
    result_eval = await judge.evaluate(
        _to_workflow_result(prompt, result),
        expectations=(
            "The agent retrieves BPM status flag information from the facility "
            "knowledge bundle and reports the two status flags a BPM carries: "
            "valid (the monitor reports a valid position reading) and "
            "connected (the monitor electronics are responding), and that both "
            "must be true before the position data is used for orbit correction. "
            "The response should be grounded in retrieved bundle content, "
            "not fabricated from general knowledge, "
            "and should not contain unhandled errors."
        ),
    )
    assert result_eval.passed, result_eval.reasoning
