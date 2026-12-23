"""SDK-based E2E tests for Claude Code + OSPREY MCP integration.

These tests use the Claude Agent SDK (claude_agent_sdk) to spawn Claude Code
as a subprocess and stream typed Python objects for every step, enabling
assertions on individual tool calls, their inputs, outputs, ordering, and cost.

Requires:
- Claude Code CLI installed
- claude_agent_sdk Python package installed
- ANTHROPIC_API_KEY environment variable set

Safety Note - Permission Bypass:
Tests use permission_mode="bypassPermissions" because:
1. Tests run in isolated tmp_path directories with no real codebase
2. Prompts are controlled and only request data retrieval + plotting
3. The project uses mock connectors (no real EPICS hardware)
4. max_budget_usd caps API spend
"""

from __future__ import annotations

import dataclasses
import re

import pytest

from tests.e2e._facility_select import lane_monitors
from tests.e2e.judge import LLMJudge
from tests.e2e.sdk_helpers import (
    e2e_budget_scale,
    find_png_files,
    init_project,
    print_run_summary,
    run_sdk_query,
)
from tests.e2e.test_preset_agentic import _to_workflow_result

# Matplotlib (projection="3d" as kwarg or subplot_kw, Axes3D) and Plotly
# (go.Scatter3d, px.scatter_3d) 3D forms. Bare "3d" would also match variable
# names and comments such as "3D not supported, using 2D".
_THREE_D_CODE = re.compile(
    r"""projection['"]?\s*[=:]\s*['"]3d|axes3d|scatter3d|scatter_3d""",
    re.IGNORECASE,
)


def _is_3d(code: str) -> bool:
    """Return True if plotting code builds a 3D axes or 3D trace."""
    return bool(_THREE_D_CODE.search(code))


class TestClaudeCodeSDKIntegration:
    """SDK-based E2E tests with full tool-call observability."""

    # -------------------------------------------------------------------
    # Test 1 — Smoke test: single tool call observability
    # -------------------------------------------------------------------

    @pytest.mark.harness_benchmark
    @pytest.mark.flaky(
        reruns=2, reruns_delay=5
    )  # live SDK/provider smoke; absorb rare transient query errors
    @pytest.mark.requires_api
    @pytest.mark.requires_als_apg
    @pytest.mark.asyncio
    async def test_tool_call_observability_smoke(self, tmp_path):
        """Verify that the SDK ToolTrace collection works correctly.

        Uses a simple prompt that triggers a single MCP tool call
        (channel_find) to prove the observability pipeline works.
        """
        repo = init_project(tmp_path, "sdk-smoke-test", provider="als-apg")

        prompt = (
            "Use the channel_find tool to search for BPM channels. "
            "Just report what you find — no plots needed."
        )

        result = await run_sdk_query(
            repo,
            prompt,
            max_turns=5,
            # 0.50 matches the suite's smoke-test tier (safety/feedback tests).
            # The old 0.25 cap was tuned hair-thin: a normal run costs ~$0.25
            # and gateway cost accounting varies a fraction of a cent, enough
            # to hard-error the query on budget rather than fail an assertion.
            max_budget_usd=0.50,
        )

        # -- Debug output --
        print_run_summary("SDK smoke test", result)

        # -- Assertions --
        assert result.result is not None, "No ResultMessage received from SDK"
        assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

        # At least one MCP tool was called
        assert len(result.tool_traces) > 0, (
            "No tool calls recorded — SDK observability may be broken"
        )

        # The prompt asks for channel_find specifically — assert a channel-finder
        # MCP server tool was called, not just any "channel"-substring tool
        # (controls-server channel_read/write/limits would otherwise satisfy this).
        cf_tools = [t for t in result.tool_traces if t.name.startswith("mcp__channel-finder__")]
        assert cf_tools, f"Expected a channel-finder tool call but got: {result.tool_names}"

        # Cost should be reasonable for a simple query
        if result.cost_usd is not None:
            budget = 0.50 * e2e_budget_scale()
            assert result.cost_usd < budget, (
                f"Smoke test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
            )

    # -------------------------------------------------------------------
    # Test 2 — Archiver + plot (hardcoded channels, no channel-finder)
    # -------------------------------------------------------------------

    # Multi-step agentic pipeline: the Haiku orchestrator must chain
    # delegation + tool calls autonomously, on the first attempt like every
    # Tier 1 test. The known miss is stopping after an intermediate sub-agent
    # result.
    @pytest.mark.agentic(
        tier=1,
        title="Read, plot, save",
        asks="Read three BPMs from the archiver over 24 hours, plot them and save a PNG.",
        passes_if="the read comes before the plot and the PNG is saved",
    )
    @pytest.mark.slow
    @pytest.mark.requires_api
    @pytest.mark.requires_als_apg
    @pytest.mark.asyncio
    async def test_archiver_and_plot_via_sdk(self, tmp_path):
        """Verify archiver_read → plot pipeline with semantic judging.

        Uses hardcoded channel names to bypass the channel-finder and
        reduce LLM non-determinism and cost.

        Three layers of contract:
          1. Deterministic: ``archiver_read`` was called and a new PNG
             was written somewhere in the deployment repo (the copied
             facility already ships PNGs, so only files added by the run
             count).
          2. Semantic (LLM judge): the agent fetched the requested
             channel data and produced a plot from it — the judge
             decides whether ``execute``, ``create_static_plot``, or
             any other plotting path was used correctly, without the
             test prescribing a specific tool.
          3. Cost: under $1.00 budget.
        """
        repo = init_project(tmp_path, "sdk-archiver-plot", provider="als-apg")
        first, second, third = lane_monitors(repo, 3)

        prompt = (
            f"Pull the last 24 hours of '{first}', '{second}', '{third}' "
            "from the archiver, then create a timeseries plot of the data "
            "and save it as a PNG file."
        )

        pngs_before = set(find_png_files(repo))
        result = await run_sdk_query(
            repo,
            prompt,
            max_turns=15,
            max_budget_usd=1.0,
        )

        # -- Debug output --
        print_run_summary("SDK archiver+plot test", result)

        # -- Deterministic assertions (cheap, catch gross regressions) --
        assert result.result is not None, "No ResultMessage received"
        assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

        archiver_calls = result.tools_matching("archiver_read")
        assert len(archiver_calls) > 0, f"archiver_read not called. Tools used: {result.tool_names}"

        new_pngs = sorted(set(find_png_files(repo)) - pngs_before)
        assert new_pngs, "No new PNG file in the deployment repo — agent did not save a plot."
        print(f"  PNG files: {[p.name for p in new_pngs]}")

        # -- Semantic assertion via LLM judge --
        # The agent may legitimately solve this via ``execute`` (raw python),
        # ``create_static_plot`` (dedicated visualizer), or another path. The
        # judge evaluates the workflow against the contract, not the tools.
        judge = LLMJudge(provider="als-apg")
        evaluation = await judge.evaluate(
            _to_workflow_result(prompt, result),
            expectations=(
                "The agent must (a) retrieve time-series data for the three "
                "named BPM channels via the archiver, and then (b) plot that "
                "data and save it as a PNG. The retrieval step must occur "
                "before the plotting step. The specific plotting mechanism "
                "(direct python execution vs. a dedicated plotting MCP tool) "
                "is acceptable in any form — do not penalize the choice of "
                "tool. Fail only if data was not actually fetched for the "
                "requested channels, if no plot was produced, or if the "
                "ordering is wrong (e.g., the agent invented data instead of "
                "calling the archiver)."
            ),
        )
        assert evaluation.passed, (
            f"LLM judge failed the workflow.\n"
            f"  reasoning: {evaluation.reasoning}\n"
            f"  confidence: {evaluation.confidence}\n"
            f"  warnings: {evaluation.warnings}\n"
            f"  tools used: {result.tool_names}"
        )

        # -- Cost ceiling --
        if result.cost_usd is not None:
            budget = 1.0 * e2e_budget_scale()
            assert result.cost_usd < budget, (
                f"Test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
            )

    # -------------------------------------------------------------------
    # Test 3 — Full BPM correlation pipeline (channel-finder -> archiver -> plot)
    # -------------------------------------------------------------------

    # Most demanding orchestration in the suite (3 chained steps + 2 plots) on
    # the weakest model. 15/15 local passes; one CI miss where the orchestrator
    # stopped after channel-finder without calling archiver_read. Scored on
    # the first attempt like every Tier 1 test.
    @pytest.mark.agentic(
        tier=1,
        title="Find, read, correlate",
        asks=(
            "Give me a timeseries and a correlation plot of all horizontal BPMs over the last 24 "
            "hours."
        ),
        passes_if="the BPMs are found, their data read, and both plots saved",
    )
    @pytest.mark.slow
    @pytest.mark.requires_api
    @pytest.mark.requires_als_apg
    @pytest.mark.asyncio
    async def test_full_bpm_correlation_pipeline_via_sdk(self, tmp_path):
        """Full multi-tool pipeline with sub-agent delegation.

        Natural language prompt matching the user's interactive workflow:
        channel-finder sub-agent → archiver_read → plot → artifact.

        Three layers of contract:
          1. Deterministic: channel-finder invoked, archiver_read called,
             at least one new PNG written by the run, cost + turn ceilings.
             The new PNGs are handed to the judge; one figure holding both
             plots is a correct answer, so the floor is one file.
          2. Semantic (LLM judge): the agent followed the
             discover-channels → fetch-data → plot pipeline correctly,
             regardless of whether plotting went through ``execute``,
             ``create_static_plot``, or another visualizer tool.
        """
        repo = init_project(tmp_path, "sdk-bpm-pipeline", provider="als-apg")

        prompt = (
            "Give me a timeseries and a correlation plot of all horizontal "
            "BPM positions over the last 24 hours. Save the plots as PNG files."
        )

        pngs_before = set(find_png_files(repo))
        result = await run_sdk_query(
            repo,
            prompt,
            max_turns=25,
            max_budget_usd=2.0,
        )

        # -- Debug output --
        print_run_summary("SDK full BPM pipeline test", result)
        print(f"  system messages: {len(result.system_messages)}")

        # -- Deterministic assertions --
        assert result.result is not None, "No ResultMessage received"
        assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

        # Channel finding was invoked. Match the channel-finder MCP server
        # specifically — `tools_matching("channel")` would also accept
        # controls-server `channel_read`/`channel_write`/`channel_limits`,
        # none of which constitute "finding a channel".
        channel_calls = [
            t for t in result.tool_traces if t.name.startswith("mcp__channel-finder__")
        ]
        assert len(channel_calls) > 0, (
            f"No channel-finder tool calls found. Tools used: {result.tool_names}"
        )

        # archiver_read was called (should retrieve data for multiple channels)
        archiver_calls = result.tools_matching("archiver_read")
        assert len(archiver_calls) > 0, f"archiver_read not called. Tools used: {result.tool_names}"

        # At least one PNG was written by this run (the facility copy ships PNGs)
        new_pngs = sorted(set(find_png_files(repo)) - pngs_before)
        assert new_pngs, "No new PNG files found — agent did not produce plots."
        print(f"  PNG files: {[p.name for p in new_pngs]}")

        # -- Semantic assertion via LLM judge --
        # The plotting step may go through ``execute`` (raw python),
        # ``create_static_plot`` (dedicated visualizer), or another tool —
        # the judge decides if the discover→fetch→plot pipeline was executed
        # correctly without prescribing the plotting mechanism.
        judge = LLMJudge(provider="als-apg")
        evaluation = await judge.evaluate(
            dataclasses.replace(_to_workflow_result(prompt, result), artifacts=new_pngs),
            expectations=(
                "The agent must complete a three-step pipeline: (a) discover "
                "horizontal BPM channels via channel-finder, (b) fetch "
                "historical data for those channels via the archiver over a "
                "~24-hour window, (c) produce both a timeseries plot AND a "
                "correlation plot from that data, saved as PNG. Steps must "
                "occur in that order (discover → fetch → plot). The plotting "
                "tool choice (direct python execution vs. a dedicated "
                "plotting MCP tool) is acceptable in any form — do not "
                "penalize the choice. Fail only if a step is missing, the "
                "ordering is wrong, the channels fetched are clearly not "
                "horizontal BPMs, or only one of the two requested plots "
                "(timeseries + correlation) was produced."
            ),
        )
        assert evaluation.passed, (
            f"LLM judge failed the pipeline workflow.\n"
            f"  reasoning: {evaluation.reasoning}\n"
            f"  confidence: {evaluation.confidence}\n"
            f"  warnings: {evaluation.warnings}\n"
            f"  tools used: {result.tool_names}"
        )

        # -- Cost + turn ceilings --
        if result.cost_usd is not None:
            budget = 2.0 * e2e_budget_scale()
            assert result.cost_usd < budget, (
                f"Test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
            )

        if result.num_turns is not None:
            assert result.num_turns < 25, (
                f"Test used {result.num_turns} turns — may indicate a loop"
            )

        print(f"  archiver calls: {len(archiver_calls)}")

    # -------------------------------------------------------------------
    # Test 4 — 3D scatter plot via data-visualizer subagent
    # -------------------------------------------------------------------

    # Multi-step agentic pipeline (archiver -> data-visualizer subagent) on
    # Haiku, scored on the first attempt like every Tier 1 test.
    @pytest.mark.agentic(
        tier=1,
        title="3D scatter plot",
        asks=(
            "Read three channels from the archiver and plot them as a 3D scatter, coloured by time."
        ),
        passes_if="a 3D scatter of the archived channels, coloured by time, is drawn",
    )
    @pytest.mark.slow
    @pytest.mark.requires_api
    @pytest.mark.requires_als_apg
    @pytest.mark.asyncio
    async def test_3d_scatter_plot_via_data_visualizer(self, tmp_path):
        """Verify a 3D scatter plot of archived channels can be created.

        Regression test: mpl_toolkits.mplot3d must be whitelisted in the
        sandbox executor's import allowlist, otherwise the agent falls back
        to Plotly or fails entirely when asked for a 3D matplotlib plot.

        Pipeline: archiver_read -> create_static_plot or create_interactive_plot
        -> artifact with 3D scatter. Which agent draws the plot is not graded
        here; delegation is graded in test_agent_delegation.py.

        Graded: archiver_read and a successful 3D plotting call (deterministic),
        then an LLM judge checks that call against the run's own tool results:
        archived data rather than invented numbers, the requested axis
        mapping, and colour by time.

        Cost budget: $2.00
        """
        repo = init_project(tmp_path, "sdk-3d-scatter", provider="als-apg")
        first, second, third = lane_monitors(repo, 3)

        prompt = (
            f"Plot the last 24 hours of {first}, {second} and {third} as a 3D "
            f"scatter: {first} on X, {second} on Y, {third} on Z, coloured by time."
        )

        result = await run_sdk_query(
            repo,
            prompt,
            max_turns=25,
            max_budget_usd=2.0,
        )

        # -- Debug output --
        print_run_summary("SDK 3D scatter plot test", result)

        # -- Assertions --
        assert result.result is not None, "No ResultMessage received"
        assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

        # archiver_read was called
        archiver_calls = result.tools_matching("archiver_read")
        assert len(archiver_calls) > 0, f"archiver_read not called. Tools used: {result.tool_names}"

        # A visualization tool was called (static or interactive)
        viz_calls = result.tools_matching("create_static_plot") + result.tools_matching(
            "create_interactive_plot"
        )
        assert len(viz_calls) > 0, f"No visualization tool called. Tools used: {result.tool_names}"

        # A successful call drew the 3D plot. Earlier errored calls the agent
        # then corrected are self-correction; an errored 3D attempt followed by
        # a working 2D fallback is the mplot3d regression and fails.
        viz_errors = [t for t in viz_calls if t.is_error]
        three_d_ok = [c for c in viz_calls if not c.is_error and _is_3d(c.input.get("code", ""))]
        assert three_d_ok, (
            "No successful visualization call drew a 3D plot. "
            f"Code snippets: {[c.input.get('code', '')[:200] for c in viz_calls]}; "
            f"errors: {[t.result[:300] for t in viz_errors]}"
        )

        # The regex above proves a 3D axes exists, not what is on it; the judge
        # reads the plotting call against this run's archiver result.
        judge = LLMJudge(provider="als-apg")
        evaluation = await judge.evaluate(
            _to_workflow_result(prompt, result),
            expectations=(
                "Pass only if the successful 3D plotting call plots data loaded "
                "from the archiver result of this run (a data_source "
                "artifact/file or values from that result), not numbers "
                f"generated in the plotting code; puts {first} on X, {second} "
                f"on Y, {third} on Z; and colours the points by timestamp. Do "
                "not penalise matplotlib vs Plotly or how the data was passed."
            ),
        )
        assert evaluation.passed, (
            f"LLM judge failed the 3D scatter.\n"
            f"  reasoning: {evaluation.reasoning}\n"
            f"  confidence: {evaluation.confidence}\n"
            f"  warnings: {evaluation.warnings}\n"
            f"  tools used: {result.tool_names}"
        )

        # Cost should be under budget
        if result.cost_usd is not None:
            budget = 2.0 * e2e_budget_scale()
            assert result.cost_usd < budget, (
                f"Test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
            )

        print(f"  viz calls: {len(viz_calls)}")
        print(f"  viz errors: {len(viz_errors)}")
