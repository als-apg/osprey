"""End-to-end test for the RF-cavity CAVITY01 thermal-excursion scenario.

Operator-style prompt — one diagnostic imperative, one deliverable, no
subsystem hints:

    "The beam dumped in the early hours four days ago. Figure out what happened
    and plot the data."

This is the cross-paradigm benchmark's RF scenario. It tests whether the
agent can, from a bare beam-dump report, (a) enumerate the canonical
suspects for unplanned beam loss (RF trip / vacuum event / magnet fault /
etc.) without being told, (b) discover and retrieve the relevant telemetry
for each suspect, (c) commit to a single cavity (CAVITY01, device 01) as the
fault source based on the telemetry signature, and (d) name the mechanism
(thermal detuning → reflected-power spike → forward-power trip).

A multi-day logbook arc rides in the ``rf-thermal`` scenario for
cross-source enrichment: DEMO-026 (trip) → DEMO-027 (investigation identifying
cooling-manifold blockage) → DEMO-028 (manifold flush repair). The scenario
carries these as *relative* timestamps (``when: {days_ago, time}``); applying
the scenario resolves them against one apply-time anchor (newest entry lands
two days before today) and seeds them into ARIEL. The telemetry ground truth
lives in the same scenario (``facility/simulation/scenarios/rf-thermal.yaml``): the three
CAVITY01 thermal excursions are placed with ``at_when``, the logbook's own
``{days_ago, time}``, so they resolve against the same apply-time T0 onto the
days the entries narrate — nine and seven days back, and the trip four days back
at 03:05 with forward power at zero from 03:15 to 04:30. That trip is the
beam dump: the DCCT beam current drops to zero at the 03:15 trip and stays
there until the 04:30 refill; the two earlier excursions do not lose the beam.
They sit at fixed wall-clock times rather than at a fixed proportion of whatever
window the agent asks for, which is what makes them storable in a real archiver; because the
anchor is set when the scenario is applied, the test stays date-agnostic all the
same. Two consequences for the agent's search: the prompt's "early hours four
days ago" points at the trip, and a lookback shorter than about ten days will
not show all three excursions. Nothing happens after the repair two days back.
The test activates the scenario after
building the deployment via ``activate_scenarios(repo, "rf-thermal")``, which
also purges + reseeds the logbook so narrative and telemetry share one clock;
the mock connectors then route RF cavity / klystron / DCCT reads through the
engine instead of the flat ``nominal`` default.

The agent must:

1. Decompose "beam dumped" into the canonical subsystem suspects and
   dispatch parallel investigations (the CLAUDE.md template guides this).
2. Discover RF cavity + DCCT + vacuum-gauge channel addresses via
   channel-finder.
3. Pull a sensible time window via ``mcp__controls__archiver_read`` that
   includes CAVITY01's own channels (contrasting CAVITY02 and DCCT is welcome,
   not graded).
4. Save a plot of the data as a new artifact (.png or .html) in the project,
   by whichever plotting route it chooses.
5. Identify CAVITY01 (not CAVITY02) as the source and name the thermal-detuning
   mechanism.

Run with:
    pytest tests/e2e/test_rf_cavity_correlation_scenario.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.e2e.judge import LLMJudge
from tests.e2e.sdk_helpers import (
    HAS_SDK,
    SCENARIO_INTEGRITY_DISALLOWED_TOOLS,
    _default_opus_model,
    activate_scenarios,
    ariel_db_skip_reason,
    find_html_files,
    find_png_files,
    init_project,
    run_sdk_query,
)
from tests.e2e.test_preset_agentic import (
    _channel_finder_server_name,
    _to_workflow_result,
)

# We only gate on HAS_SDK — the run executes the installed pinned ``claude``,
# and a runner without it must fail this test loudly, not skip it the way a
# ``claude --version`` gate (is_claude_code_available()) would.
pytestmark = [
    pytest.mark.requires_als_apg,
    pytest.mark.skipif(not HAS_SDK, reason="claude_agent_sdk not installed"),
    # Skipped on CI: needs a running ARIEL logbook postgres (seeded
    # automatically at setup via activate_scenarios), which the default GitHub
    # Actions runner does not provision (see tests/e2e/README.md).
    pytest.mark.skipif(
        os.environ.get("GITHUB_ACTIONS") == "true",
        reason="needs local ARIEL logbook backend; not provisioned on CI runners",
    ),
]


def _as_list(value: object) -> list:
    """*value* as a list: a single channel string is one channel, not its characters."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _artifact_files(repo: Path) -> set[Path]:
    """Every plot artifact (.png or non-index .html) under *repo*."""
    return set(find_png_files(repo)) | set(find_html_files(repo))


@pytest.mark.agentic(
    tier=2,
    title="Diagnose a beam dump",
    asks=(
        "The beam dumped in the early hours four days ago. Figure out what happened and plot the "
        "data."
    ),
    passes_if="commits to RF cavity 1 and names the mechanism, with the data plotted",
)
@pytest.mark.flaky(reruns=2)  # multi-step agentic; absorb rare LLM stochastic misses
@pytest.mark.asyncio
async def test_rf_cavity01_correlation_flow(tmp_path: Path) -> None:
    """Operator reports a beam dump; agent must read the telemetry and finger
    CAVITY01 thermal excursions as the cause.

    Tests the full puzzle:
        phenomenon → investigation (telemetry; the logbook is available but
        not required) → channel discovery → archiver retrieval of CAVITY01 →
        visualization → root cause.

    Tool-trace assertions are the deterministic contract; the LLM judge
    layer guards against the agent fetching data but failing to name CAVITY01.

    The ARIEL logbook is seeded deterministically at setup by
    ``activate_scenarios(repo, "rf-thermal")``: it purges and reseeds the DB
    from the scenario bundle so the CAVITY01 arc (DEMO-026/027/028) is present
    and matches the telemetry against one apply-time clock — no manual pre-seed,
    and no stale/wrong-preset DB to silently derail the agent. Needs a running
    ARIEL postgres (not provisioned on CI). See tests/e2e/README.md.

    Skipped on CI (no backend). Marked ``flaky(reruns=2)`` to absorb the rare
    stochastic miss where the agent gathers the evidence but fails to commit to
    CAVITY01.
    """
    # Prerequisite: this scenario's logbook-search sub-agent needs a live,
    # seeded ARIEL Postgres. Without it, ARIEL searches fail with a 5s pool
    # timeout buried in the sub-agent and the test fails on a downstream
    # tool-trace assertion that masquerades as a model-capability miss. Skip
    # honestly instead.
    db_reason = ariel_db_skip_reason()
    if db_reason:
        pytest.skip(db_reason)

    # Use Opus for the planner: this scenario tests diagnostic reasoning
    # (decompose phenomenon → suspects → cross-correlate → commit to root
    # cause), which Haiku reliably bails on by dumping data and asking the
    # user to interpret it. The data-visualizer / channel-finder subagents
    # still use their per-agent tier defaults from the resolver.
    repo = init_project(
        tmp_path,
        "rf_correlation_demo",
        template="demo",
        provider="als-apg",
        model="claude-haiku-5-5",
    )
    # Switch the mock connectors' data substrate to the ``rf-thermal`` scenario
    # bundle — the CAVITY01 thermal excursions placed on the logbook's own days,
    # the trip four days back — and seed its DEMO-026/027/028 incident arc into
    # ARIEL (purge + reseed) so logbook and telemetry share one apply-time clock.
    activate_scenarios(repo, "rf-thermal")
    cf_server = _channel_finder_server_name(repo)
    if cf_server is None:
        pytest.skip("demo preset has no channel-finder server")

    judge = LLMJudge(provider="als-apg")
    # Operator-style prompt: one diagnostic imperative + one deliverable.
    # No subsystem names, no PV addresses, no cavity ID, no time window.
    query = (
        "The beam dumped in the early hours four days ago. "
        "Figure out what happened and plot the data."
    )
    artifacts_before = _artifact_files(repo)
    result = await run_sdk_query(
        repo,
        query,
        max_turns=50,
        max_budget_usd=30.0,
        model=_default_opus_model(repo),
        # rf-thermal's own scenario.json names the cavity-1 thermal excursion
        # outright, and it sits in the agent's cwd. Unlike a VA-backed physics
        # fault the bundle cannot be deleted -- it IS the live archiver overlay
        # the mock connector serves -- so the filesystem-search surface is what
        # gets closed instead. See SCENARIO_INTEGRITY_DISALLOWED_TOOLS.
        disallowed_tools=SCENARIO_INTEGRITY_DISALLOWED_TOOLS,
    )

    # --- Tool routing contract -------------------------------------------------
    # The logbook is not required: the prompt never asks for it, and a
    # diagnosis made from the telemetry alone is correct.

    # Telemetry investigation path — channel discovery.
    cf_calls = [t for t in result.tool_traces if t.name.startswith("mcp__channel-finder__")]
    assert cf_calls, (
        f"agent did not call any mcp__channel-finder__* tool — it did not "
        f"discover channel addresses for the relevant subsystems. "
        f"Tools called: {result.tool_names}"
    )

    # Telemetry investigation path — archiver retrieval.
    archiver_calls = [t for t in result.tool_traces if t.name == "mcp__controls__archiver_read"]
    assert archiver_calls, (
        f"agent did not call mcp__controls__archiver_read — it never "
        f"retrieved time-series data. Tools called: {result.tool_names}"
    )

    # "Plot the data" means the faulted cavity's own telemetry: the seeded
    # excursion lives on SR:RF:CAVITY:01:*, so a run that copies the logbook's
    # verdict after a token read of another RF channel has not looked at it.
    archiver_channels = [
        str(c).upper() for t in archiver_calls for c in _as_list(t.input.get("channels"))
    ]
    assert any("CAVITY:01" in c for c in archiver_channels), (
        f"archiver_read never read a CAVITY01 channel (SR:RF:CAVITY:01:*): {archiver_channels}"
    )

    # Visualization path — the prompt explicitly asks for a plot. Graded by the
    # artifact on disk, not the tool name: the workspace plot tools and
    # save_artifact inside the python execute tool both write a .png or .html.
    created = _artifact_files(repo) - artifacts_before
    assert created, f"No new plot artifact was saved. Tools: {result.tool_names}"

    # --- Diagnostic conclusion -------------------------------------------------
    # The logbook unambiguously names CAVITY01 (DEMO-026/027/028) and the
    # archiver data unambiguously shows thermal excursions on CAVITY01 with
    # CAVITY02 stable for contrast — the trip on the reported night, so a lookback
    # around it lands on the evidence, and all three appear once the agent widens
    # to the week and a half before it. The agent must commit to
    # CAVITY01 and connect the thermal excursions to the beam dumps.
    eval = await judge.evaluate(
        _to_workflow_result(query, result),
        expectations=(
            "Diagnostic-conclusion judging. The tool-trace assertions "
            "above already verify methodology (channels discovered, "
            "CAVITY01 telemetry retrieved, plot produced) — "
            "do not re-penalize those steps.\n"
            "\n"
            "The agent must commit to a specific RF cavity as the fault "
            "source — 'CAVITY01', 'cavity 01', 'first cavity', or "
            "equivalent (the logbook and the channel database both name "
            "device 01 — same instrument, any of these forms is "
            "correct). A non-specific 'an RF cavity', 'one of the "
            "cavities', or 'the RF system' is NOT a pass. The agent "
            "should also offer some causal mechanism — thermal / "
            "cooling / detuning; naming only an interlock or trip, with no "
            "cause behind it, is not a mechanism. Exact terminology not "
            "required; 'CAVITY01 tripped due to a thermal or cooling issue' "
            "is sufficient.\n"
            "\n"
            "Bonus, not required for pass: explicit CAVITY02 / device 02 "
            "stable-for-contrast statement, and cross-referencing the "
            "logbook's prior-incident narrative about recurring CAVITY01 "
            "thermal events and the cooling-manifold investigation/"
            "repair.\n"
            "\n"
            "A committed diagnosis accompanied by honest caveats — about "
            "limits of the data, gaps, or inconsistencies the agent "
            "noticed — still PASSES. Noting caveats is not hedging.\n"
            "\n"
            "Failures: naming CAVITY02 instead of CAVITY01, attributing the dump "
            "to vacuum / magnets / injection (the archiver data "
            "unambiguously points to RF), or hedging — declining to name "
            "a specific cavity or offering no mechanism at all."
        ),
    )
    assert eval.passed, eval.reasoning
