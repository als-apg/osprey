"""E2E tests for agent delegation to specialist sub-agents.

Tests the full pipeline: user prompt → main agent → sub-agent delegation →
MCP tool calls → (optionally) submit_response.

Covers the in-core sub-agents shipped by the ``demo`` preset:

- logbook-search (ARIEL/PostgreSQL)
- logbook-deep-research (ARIEL/PostgreSQL)
- data-visualizer (workspace plotting/LaTeX tools, no facility backend)

Facility-specific sub-agents (literature/wiki/matlab/graph) are not
covered here — a facility ships them in its own build profile, and coverage
for them belongs alongside that profile.

These tests use real API calls via the Claude Agent SDK — zero mocking.

**LOCAL-ONLY E2E.** Skipped in CI; the per-agent backends are not
provisioned on GitHub Actions runners. The logbook test skips when the
seeded ARIEL database is unreachable. To run locally you need:

- Claude Code CLI installed (`brew install claude`)
- `claude_agent_sdk` Python package installed
- `ALS_APG_API_KEY` (see `tests/e2e/sdk_helpers.init_project` for why
  als-apg is the CI-default; locally cborg/anthropic also work if their
  keys are set)
- ARIEL Postgres reachable at ``localhost:5432`` with the ``ariel`` DB
  populated (used by logbook-search, logbook-deep-research)

The data-visualizer test needs no facility backend — only an
Anthropic-compatible provider — so it runs whenever the test file is
collected.
"""

from __future__ import annotations

import json

import pytest

from osprey_facility import FACILITY_FILE
from osprey_facility.records import FacilityRecords
from tests.e2e.ariel_picture import absent_qmd_sidecar
from tests.e2e.channel_finder_judge import expected_horizontal_bpms, judge_channel_finder_run
from tests.e2e.judge import LLMJudge, WorkflowResult
from tests.e2e.sdk_helpers import (
    ariel_db_skip_reason,
    e2e_budget_scale,
    init_project,
    judge_result_preview,
    print_run_summary,
    render_dir,
    run_sdk_query,
)
from tests.e2e.tool_errors import WORKSPACE_VIZ_TOOLS, assert_no_tool_errors, viz_execution_error

# ---------------------------------------------------------------------------
# Module-level markers
# ---------------------------------------------------------------------------

JUDGE_PROVIDER = "als-apg"

pytestmark = [
    pytest.mark.e2e_services,
    pytest.mark.slow,
    pytest.mark.requires_api,
    pytest.mark.requires_als_apg,
]

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def delegation_project(tmp_path_factory):
    """Module-scoped deployment repo for delegation tests.

    Builds a demo deployment once and reuses it across all tests.
    These agents are read-only search agents — no state leaks between tests.
    """
    tmp = tmp_path_factory.mktemp("delegation")
    return init_project(tmp, "delegation-test-project", provider="als-apg")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def sub_agent_traces(result):
    """Return tool traces that belong to a sub-agent (have parent_tool_use_id)."""
    return [t for t in result.tool_traces if t.parent_tool_use_id is not None]


def saved_artifact_ids(trace) -> list[str]:
    """Return the artifact ids a successful workspace viz call reports saving.

    The tool answers with a JSON object carrying ``artifact_ids``; the SDK may
    wrap that object as a string under ``result``. A call whose plotting code
    never saved a figure still answers ``success``, with an empty list.
    """
    if trace.is_error or not trace.result:
        return []
    start = trace.result.find("{")
    if start < 0:
        return []
    try:
        payload, _end = json.JSONDecoder().raw_decode(trace.result[start:])
        if isinstance(payload, dict) and isinstance(payload.get("result"), str):
            payload = json.loads(payload["result"])
    except ValueError:
        return []
    ids = payload.get("artifact_ids") if isinstance(payload, dict) else None
    return [i for i in ids if i] if isinstance(ids, list) else []


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAgentDelegation:
    """E2E tests for agent delegation to specialist sub-agents."""

    # -------------------------------------------------------------------
    # Test 1 — Logbook search delegation
    # -------------------------------------------------------------------

    @pytest.mark.agentic(
        tier=1,
        title="Search the logbook",
        asks="Search the logbook for beam-loss or injection entries and summarize them.",
        passes_if=(
            "the logbook subagent runs the search and completes without tool errors; "
            "the main agent does not query the logbook itself; the summary reports "
            "only entries the searches returned"
        ),
    )
    @pytest.mark.asyncio
    async def test_logbook_search_delegation(self, delegation_project):
        """Logbook-search agent: delegation contract and retrieval.

        Skips when the seeded ARIEL database is not reachable: with every
        search failing, a pass would rest on routing alone. The orchestrator
        must hand off to the logbook-search subagent and must not call ARIEL
        MCP tools directly; the subagent must complete with
        ``submit_response`` and no tool errors. The LLM judge then checks the
        summary against the run's own search results: it reports only entries
        those results hold.
        """
        reason = ariel_db_skip_reason()
        if reason:
            pytest.skip(reason)

        prompt = (
            "Search the facility logbook for any entries about beam loss or "
            "injection issues. Just find what's in the logbook and summarize it."
        )

        result = await run_sdk_query(
            delegation_project,
            prompt,
            max_turns=20,
            max_budget_usd=1.0,
        )

        print_run_summary("logbook-search delegation", result)

        # --- Delegation contract ---

        # Session completed without an SDK-level error.
        assert result.result is not None, "No ResultMessage received"
        assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

        # Sub-agent was invoked at all.
        sa_traces = sub_agent_traces(result)
        assert len(sa_traces) > 0, f"No sub-agent tool calls found. Tools: {result.tool_names}"

        # A logbook search MCP tool was attempted (regardless of whether it
        # returned data or an error). This validates the orchestrator
        # delegated rather than answering from training data.
        search_calls = result.tools_matching("keyword_search") + result.tools_matching(
            "semantic_search"
        )
        assert len(search_calls) > 0, (
            f"Neither keyword_search nor semantic_search called. Tools: {result.tool_names}"
        )

        # Every logbook MCP call must originate from a subagent context.
        # A direct orchestrator call would mean the CLAUDE.md directive
        # ("Do NOT call `keyword_search`, …, yourself") was ignored — the
        # regression signal we care about.
        direct_logbook_calls = [
            t
            for t in result.tool_traces
            if "mcp__ariel__" in t.name and t.parent_tool_use_id is None
        ]
        assert not direct_logbook_calls, (
            f"Orchestrator called {len(direct_logbook_calls)} logbook tool(s) "
            "directly instead of delegating to logbook-search. The CLAUDE.md "
            f"directive was ignored. Names: {[t.name for t in direct_logbook_calls]}"
        )

        # --- Retrieval-success contract ---

        submit_calls = result.tools_matching("submit_response")
        assert len(submit_calls) > 0, (
            f"submit_response not called — agent didn't complete. Tools: {result.tool_names}"
        )
        # Projects built here run without their services, so the demo
        # preset's hybrid search has no qmd sidecar to answer through.
        # Only that report is exempt; every other tool error still fails.
        assert_no_tool_errors(result, exempt=absent_qmd_sidecar)

        # --- Summary grounded in what the searches returned ---

        ariel_calls = [t for t in result.tool_traces if "mcp__ariel__" in t.name]
        run = WorkflowResult(
            query=prompt,
            response="\n".join(result.text_blocks),
            execution_trace="\n".join(
                f"TOOL: {t.name} input={t.input} error={t.is_error}\n"
                f"  result: {judge_result_preview(t.result or '')}"
                for t in ariel_calls
            ),
            artifacts=[],
        )
        evaluation = await LLMJudge(provider=JUDGE_PROVIDER).evaluate(
            run,
            expectations=(
                "The response summarizes logbook entries about beam loss or injection "
                "that appear in the search results in the trace, and states no entry, "
                "event or number that appears in no search result. If the searches "
                "returned nothing relevant, it says so."
            ),
        )
        assert evaluation.passed, f"Judge: {evaluation.reasoning}"

        # Cost under budget.
        if result.cost_usd is not None:
            budget = 1.0 * e2e_budget_scale()
            assert result.cost_usd < budget, (
                f"Test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
            )

    # -------------------------------------------------------------------
    # Test 2 — Channel-finder delegation
    # -------------------------------------------------------------------

    @pytest.mark.agentic(
        tier=1,
        title="Look up BPM addresses",
        asks="What are the PV addresses of the horizontal BPMs in the storage ring?",
        passes_if=(
            "the channel-finder subagent looks them up; the answer names every "
            "storage-ring horizontal BPM address and lists no other"
        ),
    )
    @pytest.mark.asyncio
    async def test_channel_finder_delegation(self, delegation_project):
        """Channel-finder agent: delegation contract for description-to-PV lookup.

        The orchestrator does NOT ship with channel-finding tools (per the
        registry's allow-list) — it must delegate to the channel-finder
        subagent or it would have to fabricate PV names from training data.
        Fabrication is the silent failure mode this test catches: a passing
        run requires the subagent to actually call ``mcp__channel-finder__*``
        tools (which means real channel database traversal happened).

        Channel-finder needs no external backend — its database ships with
        the deployment — so this is an unconditional always-run test.

        The run is then judged by :func:`judge_channel_finder_run` against the
        render's own facility file: the final answer names every storage-ring
        horizontal BPM address, its list of addresses names no other facility
        address (a prose note on what was left out is not part of the list),
        and no tool call met a fault of the stack.
        """
        prompt = (
            "What's the PV address for the horizontal beam position monitors "
            "in the storage ring? Just give me the channel names."
        )

        result = await run_sdk_query(
            delegation_project,
            prompt,
            max_turns=20,
            max_budget_usd=1.0,
        )

        print_run_summary("channel-finder delegation", result)

        # --- Delegation contract ---

        assert result.result is not None, "No ResultMessage received"
        assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

        # Sub-agent was invoked at all.
        sa_traces = sub_agent_traces(result)
        assert len(sa_traces) > 0, f"No sub-agent tool calls found. Tools: {result.tool_names}"

        # A channel-finder MCP tool was attempted. Substring match catches
        # every paradigm — in_context, hierarchical, middle_layer and graph —
        # because all four ship under the ``mcp__channel-finder__`` prefix.
        cf_calls = result.tools_matching("mcp__channel-finder__")
        assert len(cf_calls) > 0, (
            "No channel-finder MCP tool was called. The orchestrator may have "
            "fabricated PV names from training data instead of delegating — "
            f"the canonical silent-failure mode. Tools: {result.tool_names}"
        )

        # Every channel-finder MCP call must originate from a subagent context.
        # A direct orchestrator call would mean the CLAUDE.md directive
        # ("Do NOT call `list_systems`, …, yourself") was ignored.
        direct_cf_calls = [t for t in cf_calls if t.parent_tool_use_id is None]
        assert not direct_cf_calls, (
            f"Orchestrator called {len(direct_cf_calls)} channel-finder tool(s) "
            "directly instead of delegating to channel-finder. The CLAUDE.md "
            f"directive was ignored. Names: {[t.name for t in direct_cf_calls]}"
        )

        build = render_dir(delegation_project)
        records = FacilityRecords.from_file(build / FACILITY_FILE)
        assert records is not None, f"the render holds no {FACILITY_FILE}"
        failures = judge_channel_finder_run(result, records, expected_horizontal_bpms(records))
        assert not failures, "\n".join(failures)

        # Cost under budget.
        if result.cost_usd is not None:
            budget = 1.0 * e2e_budget_scale()
            assert result.cost_usd < budget, (
                f"Test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
            )

    # -------------------------------------------------------------------
    # Test 3 — Data visualizer delegation
    # -------------------------------------------------------------------

    @pytest.mark.agentic(
        tier=1,
        title="Make a static plot",
        asks="Plot y = sin(x) over one period, labelled, and save it as an artifact.",
        passes_if=(
            "the data-visualizer subagent plots sin(x) with axis labels and saves "
            "it as an artifact; the main agent does not plot it itself"
        ),
    )
    @pytest.mark.asyncio
    async def test_data_visualizer_delegation(self, delegation_project):
        """Data-visualizer agent: sandboxed plot creation via workspace MCP tools.

        Unlike the logbook agents, this one needs no facility backend — the
        workspace MCP server ships with the deployment itself and runs the
        plotting subprocess locally.

        Delegation contract under test: a "create a plot of …" request must
        flow orchestrator → ``Task`` → data-visualizer subagent → workspace
        viz MCP tool. The forcing function is **prompt-level steering** in
        the demo preset's ``CLAUDE.md`` — an explicit
        "delegate ALL viz to data-visualizer; do NOT generate plots
        yourself" block. SDK-level ``--disallowedTools`` is deliberately
        NOT used here: it propagates to the subagent and blocks the very
        tool the subagent needs (the flag is session-scoped, not
        per-agent), which converts a clean delegation into a thrashing
        cascade of ``Skill``/``python_execute_file``/``Write`` fallbacks.

        Architectural enforcement comes from the ``parent_tool_use_id``
        check below: every viz tool call must originate from a subagent
        context. A direct call from the orchestrator means the LLM ignored
        the CLAUDE.md instruction — the regression signal we care about.

        The code of a saved plot must plot ``sin`` and set axis labels, as the
        request asks. A plotting script that raised and was then corrected is
        the agent's own bug, not a fault of the stack, so it does not fail the
        run.
        """
        prompt = (
            "Create a publication-quality static plot of y = sin(x) for x in "
            "[0, 2*pi] using 100 points. Label the axes, give it a descriptive "
            "title, and save it as an artifact."
        )

        result = await run_sdk_query(
            delegation_project,
            prompt,
            max_turns=20,
            max_budget_usd=1.0,
        )

        print_run_summary("data-visualizer delegation", result)

        # Session completed
        assert result.result is not None, "No ResultMessage received"
        assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

        # A visualization tool was called.
        viz_calls = [t for t in result.tool_traces if t.name in WORKSPACE_VIZ_TOOLS]
        assert len(viz_calls) > 0, (
            "No visualization tool called. The orchestrator either ignored "
            "the CLAUDE.md delegation instruction or rerouted through a "
            "non-viz fallback (python_execute, python_execute_file, "
            "Write+Read of a matplotlib script). "
            f"Tools called: {result.tool_names}"
        )

        # Every viz call must originate from a subagent context. A direct
        # orchestrator call means the prompt-level steering failed.
        direct_viz_calls = [t for t in viz_calls if t.parent_tool_use_id is None]
        assert not direct_viz_calls, (
            f"Orchestrator called {len(direct_viz_calls)} viz tool(s) "
            "directly instead of delegating to data-visualizer. The "
            "CLAUDE.md instruction ('do NOT generate plots yourself') was "
            f"ignored. Names: {[t.name for t in direct_viz_calls]}"
        )

        # The request asks for a saved artifact; a viz call whose code never
        # saved a figure still answers success, so check what it saved.
        saved = [t for t in viz_calls if saved_artifact_ids(t)]
        assert saved, (
            f"No viz call saved an artifact. Results: {[(t.result or '')[:300] for t in viz_calls]}"
        )

        # The saved plot is the one asked for: sin(x) with labelled axes.
        # "label" covers matplotlib (set_xlabel, xlabel=) and Bokeh
        # (x_axis_label); "axis_title" covers Plotly (xaxis_title).
        def _plots_labelled_sine(trace) -> bool:
            code = str(trace.input.get("code", ""))
            return "sin" in code and ("label" in code or "axis_title" in code)

        assert any(_plots_labelled_sine(t) for t in saved), (
            "No saved plot's code plots sin with axis labels. Code: "
            f"{[str(t.input.get('code', ''))[:300] for t in saved]}"
        )

        # A plotting script the agent corrected after it raised is no fault
        # of the stack; every other tool error still fails.
        assert_no_tool_errors(result, exempt=viz_execution_error)

        # Cost under budget
        if result.cost_usd is not None:
            budget = 1.0 * e2e_budget_scale()
            assert result.cost_usd < budget, (
                f"Test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
            )
