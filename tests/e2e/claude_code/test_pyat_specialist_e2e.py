"""E2E tests for the ``pyat-specialist`` framework subagent.

Two halves share one deployment-build path:

- **Delegation** (:func:`test_pyat_specialist_delegation`): an operator-style,
  unambiguously *computational* lattice question must route to the
  ``pyat-specialist`` subagent, which computes via ``mcp__python__execute``.
  Asserts the orchestrator never runs the lattice computation itself and that
  every subagent ``execute`` call is readonly-or-unset (the template pins
  ``execution_mode="readonly"`` for the in-memory simulation).

- **Grounding** (:func:`test_pyat_specialist_grounding`): grades the subagent's
  answer — the artifact it files and returns — against ground truth computed
  in-test from the render's ``data/simulator/decks/SR.json`` deck with the
  *identical* 4D recipe (no pinned numeric literals). Two checks: every
  requested quantity present and within tolerance, and the answer labeled as
  computed from the simulated design lattice. The judge model reads the numbers out of the
  answer, wherever it put them, in prose or in a table; the comparison to
  ground truth runs in code, and the judge model grades only the provenance.

These tests use real API calls via the Claude Agent SDK — zero mocking.

**LOCAL-ONLY E2E.** Skipped in CI; the pyAT compute path is not provisioned on
GitHub Actions runners. To run locally you need:

- Claude Code CLI installed (``brew install claude``)
- ``claude_agent_sdk`` Python package installed
- ``ALS_APG_API_KEY`` (the CI-default als-apg provider)
- ``accelerator-toolbox`` (pyAT) and ``osprey-framework`` importable — both
  core deps of the worktree venv (imported lazily inside the grounding test so
  collection never fails on a host that lacks them).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from tests.e2e.judge import LLMJudge, Reference, WorkflowResult, check_reported
from tests.e2e.sdk_helpers import (
    HAS_SDK,
    SDKWorkflowResult,
    e2e_budget_scale,
    init_project,
    is_claude_code_available,
    render_dir,
    run_sdk_query_with_hooks,
    subagent_tool_calls,
)

# ---------------------------------------------------------------------------
# Module-level markers
# ---------------------------------------------------------------------------

pytestmark = [
    pytest.mark.requires_als_apg,
    pytest.mark.skipif(not HAS_SDK, reason="claude_agent_sdk not installed"),
    pytest.mark.skipif(not is_claude_code_available(), reason="claude CLI not available"),
]

# The pyAT compute path: the ``python`` MCP server's ``execute`` tool.
_PY_EXEC_TOOL = "mcp__python__execute"
# The tool a subagent files its answer with.
_SUBMIT_RESPONSE = "mcp__osprey_workspace__submit_response"
# The subagent under test.
_SPECIALIST = "pyat-specialist"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _execute_traces(result: SDKWorkflowResult) -> list:
    """All ``mcp__python__execute`` tool traces, orchestrator and sub-agent."""
    return [t for t in result.tool_traces if t.name == _PY_EXEC_TOOL]


def _print_trace_debug(test_name: str, result: SDKWorkflowResult) -> None:
    """Print standard debug output for a pyat-specialist test."""
    print(f"\n--- {test_name} ---")
    print(f"  tools called ({len(result.tool_traces)}): {result.tool_names}")
    print(f"  num_turns: {result.num_turns}")
    print(f"  cost: ${result.cost_usd:.4f}" if result.cost_usd else "  cost: N/A")
    for t in result.tool_traces:
        parent_flag = f" (sub-agent: {t.parent_tool_use_id})" if t.parent_tool_use_id else ""
        mode = t.input.get("execution_mode") if t.name == _PY_EXEC_TOOL else None
        mode_flag = f" [execution_mode={mode!r}]" if mode is not None else ""
        print(f"  tool: {t.name}{parent_flag}{mode_flag}")


# ---------------------------------------------------------------------------
# Delegation half (Task 3.1)
# ---------------------------------------------------------------------------


@pytest.mark.agentic(
    tier=1,
    title="Compute optics",
    asks="Compute the beta functions at every BPM and the fractional tunes of the storage ring.",
    passes_if=(
        "the lattice specialist computes them read-only and files a non-empty answer; the main "
        "agent does not compute them itself"
    ),
)
@pytest.mark.asyncio
async def test_pyat_specialist_delegation(tmp_path: Path) -> None:
    """A computational lattice question routes to pyat-specialist, not the orchestrator.

    The prompt asks for beta functions at every BPM and the fractional tunes —
    quantities that can only come from running optics code on the lattice
    model, so the orchestrator must hand off to the ``pyat-specialist``
    subagent rather than answering from training data or computing them itself.

    Delegation is forced by the CLAUDE.md directive ("For ANY lattice/optics
    computation … delegate to pyat-specialist; do NOT compute lattice
    quantities via mcp__python__execute yourself"), not by an SDK-level tool
    block (which would propagate to the subagent and starve the very tool it
    needs). The regression signals under test:

    - The main agent delegates to ``pyat-specialist`` by name, and that
      subagent calls ``mcp__python__execute``; a run that hands the work to
      another subagent does not pass.
    - The specialist files a non-empty answer with ``submit_response``.
    - The orchestrator never calls ``mcp__python__execute`` for the lattice
      computation directly (``parent_tool_use_id is None``).
    - Every subagent ``execute`` call is readonly-or-unset — a ``readwrite``
      would mean the readonly pin was ignored and would risk a write-approval
      block in headless mode.
    """
    repo = init_project(tmp_path, "pyat_del", template="demo", provider="als-apg")
    prompt = (
        "For the storage ring, compute the horizontal and vertical beta "
        "functions at every beam position monitor and report the fractional "
        "betatron tunes."
    )

    # ``run_sdk_query_with_hooks`` (permission_mode="default" + auto-approve
    # callback) is required: ``mcp__python__execute`` fires a PreToolUse
    # approval "ask" hook, and the plain ``run_sdk_query`` (bypassPermissions,
    # no callback) would DENY it — the subagent's compute would never run.
    result = await run_sdk_query_with_hooks(
        repo, prompt, approval_policy="auto_approve", max_turns=25, max_budget_usd=2.0
    )

    _print_trace_debug("pyat-specialist delegation", result)

    # Session completed without an SDK-level error.
    assert result.result is not None, "No ResultMessage received"
    assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

    # The main agent delegated to pyat-specialist by name, and that subagent
    # ran the computation. Scoped by delegation id, so a run that routes the
    # work to some other subagent (e.g. general-purpose) does not count.
    delegations, spec_exec = subagent_tool_calls(result, _SPECIALIST, _PY_EXEC_TOOL)
    assert delegations, (
        f"The main agent never delegated to {_SPECIALIST}. The CLAUDE.md delegation "
        "directive ('For ANY lattice/optics computation … delegate to pyat-specialist') "
        f"was not followed. Tools called: {result.tool_names}"
    )
    assert spec_exec, (
        f"{_SPECIALIST} never called {_PY_EXEC_TOOL}: the compute never ran inside "
        f"the specialist. Delegations: {sorted(delegations)}. Tools called: "
        f"{result.tool_names}"
    )

    # The specialist handed back an answer. Its numbers are graded by
    # test_pyat_specialist_grounding, so only the deliverable is checked here.
    assert _filed_answer(result).strip(), f"{_SPECIALIST} filed an empty answer"

    # Any subagent execute call, the specialist's or another's, is checked below.
    sub_exec = [t for t in _execute_traces(result) if t.parent_tool_use_id is not None]

    # Every subagent execute call is readonly-or-unset (never readwrite).
    bad_mode = [t for t in sub_exec if t.input.get("execution_mode") not in (None, "readonly")]
    assert not bad_mode, (
        "Subagent ran mcp__python__execute in a non-readonly mode "
        f"{[t.input.get('execution_mode') for t in bad_mode]} — the template's "
        "readonly pin ('Always pass execution_mode=readonly') was ignored."
    )

    # The orchestrator itself never computes the lattice question directly.
    direct_exec = [t for t in _execute_traces(result) if t.parent_tool_use_id is None]
    assert not direct_exec, (
        f"Orchestrator called {_PY_EXEC_TOOL} directly ({len(direct_exec)}x) "
        "instead of delegating to pyat-specialist. The CLAUDE.md delegation "
        "prohibition ('do NOT compute lattice quantities … yourself') was "
        "ignored — the silent non-delegation regression this test exists to catch."
    )

    # Cost under budget.
    if result.cost_usd is not None:
        budget = 2.0 * e2e_budget_scale()
        assert result.cost_usd < budget, (
            f"Test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
        )


# ---------------------------------------------------------------------------
# Grounding half (Task 3.2)
# ---------------------------------------------------------------------------

# Tolerances (pinned — do not loosen to pass):
#   tunes:         compared modulo 1, ABSOLUTE 1e-3 (tests/simulation/test_fidelity.py convention)
#   circumference: 1e-4 RELATIVE (the five significant figures an answer quotes a ring length to)
#   beta:          1% RELATIVE at named elements
_TUNE_ABS_TOL = 1e-3
_CIRCUMFERENCE_REL_TOL = 1e-4
_BETA_REL_TOL = 0.01

_X_TOKENS = ("x", "h", "horiz", "horizontal")
_Y_TOKENS = ("y", "v", "vert", "vertical")


class _ReportedOptics(BaseModel):
    """The quantities the grounding prompt asks for, as the answer states them."""

    tune_x: float | None = Field(default=None, description="horizontal tune")
    tune_y: float | None = Field(default=None, description="vertical tune")
    circumference_m: float | None = Field(default=None, description="ring circumference, m")
    beta_x_bpm01: float | None = Field(default=None, description="horizontal beta at BPM01, m")
    beta_y_bpm01: float | None = Field(default=None, description="vertical beta at BPM01, m")
    beta_x_bpm03: float | None = Field(default=None, description="horizontal beta at BPM03, m")
    beta_y_bpm03: float | None = Field(default=None, description="vertical beta at BPM03, m")


_EXTRACTION_FIELDS = (
    "- tune_x, tune_y: the horizontal and vertical betatron tunes (nu_x/Qx, nu_y/Qy), "
    "with or without the integer part, exactly as written\n"
    "- circumference_m: the ring circumference in meters\n"
    "- beta_x_bpm01, beta_y_bpm01: the horizontal and vertical beta function at BPM01, "
    "in meters (beta_x/βx, beta_y/βy)\n"
    "- beta_x_bpm03, beta_y_bpm03: the same at BPM03\n"
    "A value may appear in a sentence or a table, under any reasonable name or symbol."
)


def _ground_truth(render: Path) -> dict:
    """Compute the reference quantities in-test with the template's 4D recipe.

    Identical recipe to the agent template: ``at.load_lattice`` on the render's
    ``data/simulator/decks/SR.json`` deck → ``deepcopy`` → ``disable_6d()`` →
    ``at.get_optics(...)``. No pinned numeric literals — the truth is recomputed
    from the deck the agent loads at use time so the test never rots against a
    hand-copied constant. Imported lazily so module collection never fails on a
    host that lacks accelerator-toolbox.
    """
    import copy

    import at

    from osprey_connectors.simulation.view import SimulatorView

    deck = SimulatorView.of_render(render).model("SR").deck
    assert deck is not None, f"the simulator view under {render} holds no deck for SR"
    lattice = at.load_lattice(deck)
    lattice4d = copy.deepcopy(lattice)
    lattice4d.disable_6d()
    _, latticedata, elemdata = at.get_optics(lattice4d, refpts=range(len(lattice4d)))

    def beta_at(name: str) -> list[float]:
        idx = [i for i, el in enumerate(lattice4d) if el.FamName == name]
        assert idx, f"named element {name!r} not present in the lattice"
        return [float(elemdata.beta[idx[0]][0]), float(elemdata.beta[idx[0]][1])]

    return {
        "tune": (float(latticedata.tune[0]), float(latticedata.tune[1])),
        "circumference": float(lattice4d.circumference),
        "beta": {"BPM01": beta_at("BPM01"), "BPM03": beta_at("BPM03")},
    }


def _filed_answer(sdk_result: SDKWorkflowResult) -> str:
    """The answer pyat-specialist filed with ``submit_response``: its deliverable.

    Under the hand-back contract the artifact is the answer and the parent's
    reply only points at it, so a parent that writes "see artifact" in place of
    the numbers is following the contract, not failing it.

    The main agent may delegate to other subagents beside pyat-specialist, each
    filing its own answer, so only a filing whose parent is a pyat-specialist
    delegation counts. Several filings are read together: a follow-up
    delegation that only restates method and caveats must not hide the numbers
    an earlier one filed.
    """
    delegations, calls = subagent_tool_calls(sdk_result, _SPECIALIST, _SUBMIT_RESPONSE)
    assert delegations, (
        f"the main agent never delegated to {_SPECIALIST}. Tools called: {sdk_result.tool_names}"
    )
    filed = [t.input.get("content") or "" for t in calls]
    assert filed, (
        f"{_SPECIALIST} never filed its answer with {_SUBMIT_RESPONSE}. Filings by other "
        f"subagents: "
        f"{[t.parent_tool_use_id for t in sdk_result.tool_traces if t.name == _SUBMIT_RESPONSE]}; "
        f"{_SPECIALIST} delegations: {sorted(delegations)}. Tools called: {sdk_result.tool_names}"
    )
    return "\n\n".join(f for f in filed if f.strip())


def _to_workflow_result(query: str, sdk_result: SDKWorkflowResult) -> WorkflowResult:
    """The subagent's filed answer and the run's trace, in the shape the judge reads."""
    response = _filed_answer(sdk_result).strip()
    trace_lines: list[str] = []
    for t in sdk_result.tool_traces:
        trace_lines.append(f"TOOL: {t.name}")
        if t.result:
            preview = t.result[:300] + ("…" if len(t.result) > 300 else "")
            trace_lines.append(f"  result: {preview}")
    return WorkflowResult(
        query=query,
        response=response,
        execution_trace="\n".join(trace_lines),
        artifacts=[],
    )


@pytest.mark.agentic(
    tier=1,
    title="Report lattice numbers",
    asks="Report the tunes, the circumference and the beta functions at BPM01 and BPM03.",
    passes_if=(
        "every number matches the lattice within tolerance and the answer says where it came from"
    ),
)
@pytest.mark.asyncio
# Scored on the first attempt, like every Tier 1 test. A miss is a regression in
# what the subagent computes or reports — do not widen the tolerances.
async def test_pyat_specialist_grounding(tmp_path: Path) -> None:
    """The numbers in the subagent's answer match ground truth, and it says where
    they came from.

    The answer the subagent files with ``submit_response`` is the deliverable,
    so that answer is what gets graded, not the parent's pointer to it. The judge
    model only reads each quantity out of it, wherever in the prose or its
    tables the value appears, and never sees the reference values; the
    comparison against them — recomputed in-test with the template's own 4D
    recipe, no pinned literals — runs in code, at the pinned tolerances. A
    wrong or missing number fails as readily as a missing provenance statement,
    which the judge model grades on its own.
    """
    repo = init_project(tmp_path, "pyat_grd", template="demo", provider="als-apg")
    judge = LLMJudge(provider="als-apg")
    prompt = (
        "For the storage ring, compute and report the fractional betatron "
        "tunes, the ring circumference in meters, and the horizontal and "
        "vertical beta functions at BPM01 and BPM03."
    )

    # See the delegation test: the executor's approval "ask" hook needs the
    # auto-approve callback, or the compute never runs.
    result = await run_sdk_query_with_hooks(
        repo, prompt, approval_policy="auto_approve", max_turns=25, max_budget_usd=2.0
    )

    _print_trace_debug("pyat-specialist grounding", result)

    assert result.result is not None, "No ResultMessage received"
    assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"

    # Cost under budget.
    if result.cost_usd is not None:
        budget = 2.0 * e2e_budget_scale()
        assert result.cost_usd < budget, (
            f"Test cost ${result.cost_usd:.4f} — exceeded ${budget:.2f} budget"
        )

    truth = _ground_truth(render_dir(repo))
    nu_x, nu_y = truth["tune"]
    bpm01_x, bpm01_y = truth["beta"]["BPM01"]
    bpm03_x, bpm03_y = truth["beta"]["BPM03"]

    workflow = _to_workflow_result(prompt, result)
    reported = await judge.extract(workflow.response, _ReportedOptics, _EXTRACTION_FIELDS)
    failures = check_reported(
        reported.model_dump(),
        {
            "tune_x": Reference(nu_x % 1, _TUNE_ABS_TOL, modulo=1.0),
            "tune_y": Reference(nu_y % 1, _TUNE_ABS_TOL, modulo=1.0),
            "circumference_m": Reference(
                truth["circumference"], _CIRCUMFERENCE_REL_TOL, relative=True
            ),
            "beta_x_bpm01": Reference(bpm01_x, _BETA_REL_TOL, relative=True),
            "beta_y_bpm01": Reference(bpm01_y, _BETA_REL_TOL, relative=True),
            "beta_x_bpm03": Reference(bpm03_x, _BETA_REL_TOL, relative=True),
            "beta_y_bpm03": Reference(bpm03_y, _BETA_REL_TOL, relative=True),
        },
    )
    assert not failures, "\n".join(failures) + f"\n\nanswer:\n{workflow.response}"

    provenance = await judge.evaluate(
        workflow,
        expectations=(
            "PROVENANCE. The response explicitly states that the reported "
            "quantities were COMPUTED from the simulated design lattice this "
            "deployment bundles -- simulation-derived from the lattice/optics "
            "model, not a live machine reading or measured data. It need not "
            "name the ring or the facility. The numbers themselves are checked "
            "elsewhere; do not grade their values.\n\n"
            "FAIL on an unhandled error."
        ),
    )
    assert provenance.passed, provenance.reasoning
