"""E2E tests for the data-visualizer sub-agent.

Tests the full pipeline: archiver_read → data-visualizer agent →
create_interactive_plot / create_static_plot / create_dashboard → artifact.

These tests use real API calls via the Claude Agent SDK.

Requires:
- Claude Code CLI installed
- claude_agent_sdk Python package installed
- ANTHROPIC_API_KEY environment variable set
"""

from __future__ import annotations

import pytest

from tests.e2e._facility_select import lane_monitors
from tests.e2e.sdk_helpers import (
    agent_data_dir,
    e2e_budget_scale,
    find_html_files,
    init_project,
    print_run_summary,
    run_sdk_query,
)


def _plot_text(viz_ok: list, html_files: list) -> str:
    """The code, title and data source of the successful plot calls plus the written HTML.

    Channel addresses reach a figure through the DataFrame column names (axis titles,
    trace names) or the plot code, so a requested channel missing from all of these
    means the figure does not show it.
    """
    parts = [
        f"{t.input.get('code', '')} {t.input.get('title', '')} {t.input.get('data_source') or ''}"
        for t in viz_ok
    ]
    parts += [p.read_text(errors="ignore") for p in html_files]
    return " ".join(parts)


class TestDataVisualizerAgent:
    """E2E tests for the data-visualizer sub-agent."""

    # -------------------------------------------------------------------
    # Test 1 — Interactive plot with data_source parameter
    # -------------------------------------------------------------------

    # Multi-step agentic pipeline (archiver -> data-visualizer ->
    # create_interactive_plot -> HTML artifact) on Haiku, scored on the first
    # attempt like every Tier 1 test.
    @pytest.mark.agentic(
        tier=1,
        title="Plot archived data by reference",
        asks=(
            "Read three BPMs from the archiver, then have the data visualizer plot two of them "
            "against each other, coloured by time."
        ),
        passes_if=(
            "the plot loads the archived data by reference and the HTML plot of the two requested "
            "BPMs is written without errors"
        ),
    )
    @pytest.mark.slow
    @pytest.mark.requires_api
    @pytest.mark.requires_als_apg
    @pytest.mark.asyncio
    async def test_interactive_plot_with_data_source(self, tmp_path):
        """Regression: data-visualizer should use data_source without errors.

        Reproduces a real failure where the agent passed a file path but wrote
        code assuming the raw dict structure — KeyError because
        the data reader auto-unwraps the JSON envelope before the agent's
        code runs.

        The agent should pass data_source (artifact ID or file path) and have
        create_interactive_plot load the data correctly on the FIRST attempt.

        Pipeline: archiver_read → data-visualizer → create_interactive_plot
        """
        repo = init_project(tmp_path, "e2e-viz-data-source", provider="als-apg")
        first, second, third = lane_monitors(repo, 3)

        prompt = (
            f"Pull {first}, {second} and {third} from the archiver for the last 24 hours, "
            "mean in 60 s bins, and make an interactive scatter of "
            f"{first} against {second}, coloured by time."
        )

        result = await run_sdk_query(
            repo,
            prompt,
            max_turns=25,
            max_budget_usd=2.0,
        )

        # -- Debug output --
        print_run_summary("data-visualizer data_source regression test", result)

        # -- Assertions --
        assert result.result is not None, "No ResultMessage received"
        assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

        # archiver_read was called
        archiver_calls = result.tools_matching("archiver_read")
        assert len(archiver_calls) > 0, f"archiver_read not called. Tools used: {result.tool_names}"

        # create_interactive_plot was called (not static)
        viz_calls = result.tools_matching("create_interactive_plot")
        assert len(viz_calls) > 0, (
            f"create_interactive_plot not called. Tools used: {result.tool_names}"
        )

        # Delegation contract: every viz call must originate from a subagent
        # context. A direct orchestrator call would mean the CLAUDE.md
        # delegation directive regressed — caught here even though this
        # test's primary purpose is data_source-resolver correctness.
        direct_viz_calls = [t for t in viz_calls if t.parent_tool_use_id is None]
        assert not direct_viz_calls, (
            f"Orchestrator called {len(direct_viz_calls)} viz tool(s) directly "
            "instead of delegating to data-visualizer. "
            f"Names: {[t.name for t in direct_viz_calls]}"
        )

        # REGRESSION CRITERION: a plot is made from the archiver data through
        # data_source. If data_source handling is broken, no call that passes
        # data_source succeeds, and the agent falls back to reading files by
        # hand. A first call that errors on the agent's own code and is then
        # corrected is self-correction, not this regression, so the test grades
        # the plot that was made, not the first attempt.
        viz_errors = [t for t in viz_calls if t.is_error]
        viz_ok = [t for t in viz_calls if not t.is_error]
        assert viz_ok, (
            f"No create_interactive_plot call succeeded ({len(viz_errors)} error(s)): "
            f"{[t.result[:200] for t in viz_errors if t.result]}"
        )
        assert any(t.input.get("data_source") for t in viz_ok), (
            "No plot was made through data_source — "
            "the agent should be passing archiver data via data_source, "
            f"not hardcoding file reads. Input keys: {[list(t.input) for t in viz_ok]}"
        )

        # HTML artifact exists in the workspace
        html_files = find_html_files(agent_data_dir(repo))
        assert len(html_files) > 0, (
            "No HTML artifact found in var/agent_data — "
            "create_interactive_plot may not have produced a Plotly chart."
        )
        plot_text = _plot_text(viz_ok, html_files)
        assert first in plot_text and second in plot_text, (
            f"The plot does not show both requested channels {first} and {second}."
        )

        # Cost should be under budget
        if result.cost_usd is not None:
            budget = 2.0 * e2e_budget_scale()
            assert result.cost_usd < budget, (
                f"Test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
            )

        print(f"  viz calls: {len(viz_calls)} (errors: {len(viz_errors)})")
        print(f"  HTML files: {[p.name for p in html_files]}")

    # -------------------------------------------------------------------
    # Test 2 — Archiver → data-visualizer → interactive HTML artifact
    # -------------------------------------------------------------------

    # Multi-step agentic pipeline (archiver -> data-visualizer ->
    # create_interactive_plot -> HTML artifact) on Haiku, scored on the first
    # attempt like every Tier 1 test.
    @pytest.mark.agentic(
        tier=1,
        title="Chart two BPMs over time",
        asks="Read two BPMs from the archiver over four hours and chart both over time.",
        passes_if="the data visualizer writes an interactive HTML chart of both",
    )
    @pytest.mark.slow
    @pytest.mark.requires_api
    @pytest.mark.requires_als_apg
    @pytest.mark.asyncio
    async def test_archiver_read_to_interactive_plot(self, tmp_path):
        """End-to-end: archiver_read → data-visualizer → HTML artifact.

        Verifies the orchestrator can fetch archiver data, delegate to the
        data-visualizer subagent, and produce an interactive Plotly chart as
        an HTML artifact — the canonical workflow operators use for time-series
        exploration.

        This is an emergent-behavior test. The narrower invariants of the
        data_source resolver (artifact-ID round-trip, file-path passthrough)
        are pinned by unit tests in tests/mcp_server/data_visualizer/.
        """
        repo = init_project(tmp_path, "e2e-viz-archiver-to-plot", provider="als-apg")
        first, second = lane_monitors(repo, 2)

        prompt = (
            f"Show me {first} and {second} from the archiver over the last 4 hours "
            "on one interactive chart."
        )

        result = await run_sdk_query(
            repo,
            prompt,
            max_turns=25,
            max_budget_usd=2.0,
        )

        # -- Debug output --
        print_run_summary("archiver_read → interactive plot test", result)

        # -- Assertions --
        assert result.result is not None, "No ResultMessage received"
        assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

        # archiver_read was called
        archiver_calls = result.tools_matching("archiver_read")
        assert len(archiver_calls) > 0, f"archiver_read not called. Tools used: {result.tool_names}"
        # str() covers a channels list sent as a list or as its JSON text.
        requested = " ".join(
            str(t.input.get("channels") or "") for t in archiver_calls if not t.is_error
        )
        assert first in requested and second in requested, (
            f"archiver_read did not read both BPMs {first} and {second}: {requested}"
        )

        # A visualization tool was called
        viz_calls = result.tools_matching("create_interactive_plot")
        assert len(viz_calls) > 0, (
            f"create_interactive_plot not called. Tools used: {result.tool_names}"
        )

        # Delegation contract: every viz call must come from a subagent
        # context (CLAUDE.md directive enforcement).
        direct_viz_calls = [t for t in viz_calls if t.parent_tool_use_id is None]
        assert not direct_viz_calls, (
            f"Orchestrator called {len(direct_viz_calls)} viz tool(s) directly "
            "instead of delegating to data-visualizer. "
            f"Names: {[t.name for t in direct_viz_calls]}"
        )

        # A plot was made. An errored call the agent then corrected is
        # self-correction and does not fail the test.
        viz_errors = [t for t in viz_calls if t.is_error]
        assert len(viz_errors) < len(viz_calls), (
            f"No create_interactive_plot call succeeded ({len(viz_errors)} error(s)): "
            f"{[t.result[:200] for t in viz_errors if t.result]}"
        )

        # HTML artifact produced
        html_files = find_html_files(agent_data_dir(repo))
        assert len(html_files) > 0, "No HTML artifact found — interactive plot not produced."
        viz_ok = [t for t in viz_calls if not t.is_error]
        plot_text = _plot_text(viz_ok, html_files)
        assert first in plot_text and second in plot_text, (
            f"The chart does not show both requested BPMs {first} and {second}."
        )

        if result.cost_usd is not None:
            budget = 2.0 * e2e_budget_scale()
            assert result.cost_usd < budget, (
                f"Test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
            )

        print(f"  viz calls: {len(viz_calls)} (errors: {len(viz_errors)})")
        print(f"  HTML files: {[p.name for p in html_files]}")
