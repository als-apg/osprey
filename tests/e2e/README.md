# End-to-End (E2E) Tests

The suite is run by path, `pytest tests/e2e/`; it has no suite-wide marker.

---

## Overview

E2E tests validate complete workflows through the Osprey framework including:
- Code generation with different generators (basic, Claude Code)
- Full framework initialization and registry loading
- Real LLM API calls (requires API keys)
- Actual code execution and artifact generation

## Running E2E Tests

### ⚠️ IMPORTANT: Test Isolation

E2E tests must be run **separately** from unit tests due to complex framework initialization and registry state management.

**✅ Correct way to run e2e tests:**
```bash
# Run all e2e tests
pytest tests/e2e/ -v

# Run MCP capability generation tests
pytest tests/e2e/test_mcp_capability_generation.py -v

# Run only smoke tests (faster)
pytest tests/e2e/ -m e2e_smoke -v

# Run with verbose output
pytest tests/e2e/ -v -s --e2e-verbose
```

**❌ DO NOT run with unit tests:**
```bash
# This will cause registry isolation issues
pytest tests/  # Runs both unit AND e2e - will fail
```

### Why Separate?

E2E tests create full framework instances with:
- Complete registry initialization
- Service registration (Python executor, code generators, etc.)
- File system operations

Running e2e tests together with unit tests can cause:
- Registry state leakage between tests
- Service initialization conflicts
- Async fixture lifecycle issues

## Agentic tiers and benchmark-lane markers (required for matrix-scope tests)

Every e2e test that is not in the matrix exclusion list
(`scripts/benchmark/matrix_e2e_config.json`) carries exactly one of two markers:

- `@pytest.mark.agentic(tier=1|2, title=..., asks=..., passes_if=...)` — the
  model under test drives the agent and can fail the task. **Tier 1** (basic):
  the stack works, the model calls the right tools, a simple workflow goes
  through. **Tier 2** (benchmark): harder tasks a capable model may still miss.
  `title`, `asks` and `passes_if` say in plain words what the operator asks and
  what passes; the board shows them in place of the file name. The marker is
  the only source of the tier (`tests/e2e/agentic_tiers.py`); collection
  refuses one with a missing field or an unknown tier.
- `@pytest.mark.harness_benchmark` — an agent may run, but the assertion is
  OSPREY behaviour (safety hook fires, write is blocked, audit record written).

The benchmark board runs the `agentic` tests only, first attempt only (reruns
off). CI scores Tier 1 the same way: Tier 1 is built so Haiku passes every test,
so a Tier 1 test runs on the model the project was built with (`E2E_MODEL` in
`tests/e2e/provider.py`, Haiku), names no other model, and carries no `flaky`
marker; collection refuses a Tier 1 test with one. **When you add an e2e test**, mark it with one of these or add its file to
the exclusion config with a reason. The lane gate
(`scripts/benchmark/check_e2e_coverage.py --check-lanes`, also run as a unit
test in `tests/benchmark/test_matrix_lanes.py` and at matrix-cell startup)
fails on unmarked in-scope tests.

## The `tier2/` directory

Every test under `tests/e2e/tier2/` carries `agentic(tier=2)` (collection checks
it); not every Tier 2 test lives there. A miss there says something about the
model, not the PR: the PR `e2e-tests` lane ignores the directory, and its tests
run on demand in the `benchmarks` job
(`gh workflow run ci.yml -f run_benchmarks=true`) and on the board. They carry no
rerun marker.

Tier 2 tests may deploy the real stack when the task needs it. `tier2/test_chart_value_reading.py`
measures reading a value off a chart: it brings up the virtual accelerator, the MongoDB
archiver and ARIEL with `osprey up --dev`, plants a recent beam-current dip in the archive and
a year-old partial loss as a plot on one logbook entry (the facility scenario files under
`fixtures/chart_value_reading/scenarios/`), and asks the agent to compare the two. The older loss is
beyond the archive's retention, so its size can only be read off the picture. It runs on the
benchmark board (the model matrix) and in no CI lane: the `benchmarks` job ignores
it. Parallel board cells take turns on a host-wide lock, and the images are rebuilt once per
checked-out revision. Expect ~40 minutes cold and ~5 warm; `E2E_REUSE_IMAGES=1` keeps the
images between local runs.

## Choosing channels

A lane asks `tests/e2e/_facility_select.py` for a kind of channel or device (a
seeded reading, a bounded setpoint, the corrector the limits file bounds, a run
of monitors in one plane, the device a graph lane probes) and never types an
address. Every selection is scoped to the lane's model, the model of that
bounded corrector. A lane that builds its own stand-in world names each address
once, in that fixture, and asserts against it. The VA e2e suite selects its lane
model's channels through `tests/va/e2e/conftest.py`'s `LANE`, and names its
scenario and bench worlds once, vouched by `tests/va/test_suite_world.py`.

## Test Categories

### Tutorial Workflows (`test_tutorials.py`)

Tests complete tutorial experiences:
- **BPM Timeseries Tutorial**: Multi-capability workflow (channel finding + archiver + plotting)
- **Hello World Weather**: Beginner tutorial with mock API integration
- **Simple Smoke Test**: Quick validation of basic framework functionality

Uses LLM judges to evaluate:
- Workflow completion
- Expected artifacts produced
- Response quality

### MCP Capability Generation (`test_mcp_capability_generation.py`)

Tests MCP (Model Context Protocol) integration pipeline:
- **Full MCP Workflow**: Generate MCP server → Launch server → Generate capability → Execute query
- **Simulated Mode**: Quick smoke test using built-in simulated tools

Validates:
- MCP server generation and launch
- Capability generation from live MCP server
- Automatic registry integration
- End-to-end query execution using MCP capability
- LLM judge verification of responses

### Channel Finder Benchmarks (`test_channel_finder_benchmarks.py`)

Tests hierarchical channel finder performance and accuracy:
- Pattern matching across different facility naming conventions
- Benchmark validation against known test datasets
- Performance metrics for large-scale channel queries

## Local-only tests (skipped in CI)

The default GitHub Actions runner has Docker, Python, and both halves of the
als-apg credential (``ALS_APG_API_KEY`` and ``ALS_APG_BASE_URL``) — but no
Postgres, no Ollama, no Confluence access, and no SQLite-backed research
databases. These tests skip cleanly in CI but are runnable locally with the
right backend stack:

| File | Skip reason in CI | Local requirements |
| --- | --- | --- |
| ``claude_code/test_agent_delegation.py`` | All 6 sub-agents need backend services | ARIEL Postgres @ 5432, AccelPapers SQLite (``$ACCELPAPERS_DB``), DePlot @ 8095, Confluence (``$CONFLUENCE_ACCESS_TOKEN``), MML SQLite (``$MATLAB_MML_DB``) |
| ``test_ariel_search.py`` | RAG sub-tests need Ollama embeddings | Postgres @ 5433, Ollama @ 11434 with ``nomic-embed-text`` pulled |
| ``test_ariel_e2e_pipeline.py`` | Postgres ingestion pipeline | Postgres @ 5432/5433 (config-dependent) |
| ``test_rf_cavity_correlation_scenario.py`` | Logbook arc needs a running ARIEL DB | ARIEL Postgres @ 5432 (seeded automatically at setup from the scenario bundle; see below) |
| ``test_vacuum_burst_scenario.py`` | Skipped on CI alongside its sibling | ARIEL Postgres @ 5432 (seeded automatically at setup with the ambient logbook) |

Each file's docstring lists the precise requirements; missing backends
yield a `skipped` not a `failed`. To run them locally, bring up the
relevant service via the OSPREY ``docker-compose`` services tree
(``services/postgres``, etc.) and re-run with ``pytest tests/e2e/<file> -v``.

## Scenario tests & the simulation engine

The demo scenario tests (``test_vacuum_burst_scenario.py`` and
``test_rf_cavity_correlation_scenario.py``) get
their archiver ground truth from the **data-driven simulation engine**, not from
hard-coded connector code. Scenarios are the facility's scenario files under
``facility/simulation/scenarios/<name>.yaml`` — each owns its telemetry overlay and,
optionally, its logbook narrative (its ``logbook`` block).
Each test builds a project from the ``demo`` preset and calls
``activate_scenarios(project, "<name>"...)`` to compose and apply one or more
fault bundles (``vacuum-burst`` / ``rf-thermal``) before running the operator
prompt. They build at **tier 3** so every simulated channel is discoverable
through the channel finder — the vacuum gauges live only in tier 2+.

The scenario tests are ``flaky(reruns=2)`` in CI to absorb the rare stochastic
bail-out; the board turns reruns off. When one regresses on the data rather than the agent, fix the
scenario file — never the e2e prompts.

**Logbook seeding (automatic).** ``activate_scenarios`` calls
``apply_scenarios(seed_logbook=True)``: it composes the active scenarios, writes
the simulator state with a shared apply-time anchor, and **purges + reseeds**
the ARIEL logbook from the active bundles' own entries — so the narrative the
agent searches always matches the telemetry it reads, against one clock. No
manual ``purge && ingest`` step, and no stale/wrong-preset DB footgun: each test
reseeds deterministically at setup. A running ARIEL Postgres at 5432 is still
required (the seed has to land somewhere); only the seeding is automatic.

## Scan-stack e2e family (VA + bluesky bridge + Tiled)

These deploy a real stack — virtual accelerator, bluesky bridge, Tiled — and
drive it. They are heavy (Docker builds, minutes each), so each gets its own CI
lane (a `stack-e2e` matrix cell, or a job of its own) rather than riding the bulk `e2e-tests` job,
which leaves out every module a lane in `LANES` (`scripts/repo_checks.py`) claims. The map below
records which lane **runs** which file; `LANES` and `ci.yml` are the source of truth.

| Module | CI lane |
| --- | --- |
| `test_bluesky_deploy.py` | `stack-e2e` (`bluesky-deploy-e2e` cell) |
| `test_bluesky_web_deploy.py` | `stack-e2e` (`bluesky-web-deploy-e2e` cell) |
| `test_va_substrate_equivalence.py` | `stack-e2e` (`va-substrate-equivalence-e2e` cell) |
| `test_orm_roundtrip.py`, then `test_grid_scan_roundtrip.py`, then `test_bump_roundtrip.py` | `orm-roundtrip-e2e` (all three, sequentially, one deploy per file) |
| `test_bluesky_queue_e2e.py` | `stack-e2e` (`bluesky-queue-e2e` cell) |
| `test_tiled_roundtrip.py` | `stack-e2e` (`tiled-roundtrip-e2e` cell) |
| `test_bluesky_catalog_e2e.py` | `stack-e2e` (`bluesky-catalog-e2e` cell) |
| `test_bluesky_sandbox_escape_e2e.py` | `stack-e2e` (`bluesky-sandbox-escape-e2e` cell) |
| `test_plan_stack_agentic.py` | `dispatch-stack-e2e` (`scan-agentic-e2e` cell) |

Two entries are worth reading twice. `test_grid_scan_roundtrip.py` and
`test_bump_roundtrip.py` are **adopted into** `orm-roundtrip-e2e` rather than
given lanes of their own: they run as sequential steps after
`test_orm_roundtrip.py` — grid-scan so the two stacks never contend for the
same CA port (5064), and orbit-bump for runner memory rather than port
contention, since `test_bump_roundtrip.py` pins its whole port block. And
the `bluesky-queue-e2e` cell drives the queue stack with **no LLM in the loop** — it is
a plain protocol test, unlike the agentic lane below.

### `test_plan_stack_agentic.py` — the agentic member

The only module in the family that puts an **agent** in the loop. An operator
asks in plain language for a measurement on a **healthy** stack; the agent must
discover the tools, stage a draft of the right plan class, queue it, start the
queue, read the run back, and say what it shows. Nothing is broken, so there is
no hidden answer: a run that "concludes" a fault is wrong, and a run that never
took a measurement has nothing to conclude from.

It grades in the two layers described under [Best Practices](#best-practices) —
a deterministic floor over the tool trace, plus one judge criterion over the
prose. The floor is a **plan-class predicate**, never a plan name: correctors
driven against BPM readbacks is the orbit-response class, two or more distinct
setpoint axes is the grid class, and correctors driven toward per-BPM
`targets` within a `tolerance` band is the orbit-bump class. A bump draft may
legitimately carry monitor readbacks alongside its correctors — which is
precisely the orbit-response shape — so the orbit-response predicate excludes
any state carrying `targets`. A structurally equivalent plan under a different name
still passes, and the predicates are pairwise exclusive, so no live test can
be satisfied by another class's run.

Both halves are dry-verified offline against the same contracts the live tests
use, so you can iterate without Docker or a live run:

```bash
# Structural floor — hand-built traces. No Docker, no API key, no agent.
.venv/bin/pytest tests/e2e/test_plan_stack_agentic.py -k floor

# Judge rubric — hand-written conclusions, one failing control per criterion.
# Needs the judge provider's credentials — ALS_APG_API_KEY and
# ALS_APG_BASE_URL — and nothing else. With either half missing the judge
# builds no self-contained config and falls back to whatever config.yml the
# run supplies.
.venv/bin/pytest tests/e2e/test_plan_stack_agentic.py -k judge
```

## Per-PR LLM cost expectation

The ``e2e-tests`` job is a hard-fail gate — as is every e2e lane: the
``all-checks-passed`` gate has no advisory tier. Per PR, expect ~10
SDK-driven safety scenario runs plus the SDK workflow/delegation
pipelines (cheap at als-apg/haiku rates). The channel-finder MCP
benchmarks (~90 queries from ``test_channel_finder_mcp_benchmarks.py``,
30 queries × 3 pipelines) no longer run per PR — they run on demand in
the ``benchmarks`` job (Actions tab "Run workflow" with
``run_benchmarks``, or ``gh workflow run ci.yml -f run_benchmarks=true``);
trigger it before a release or after touching the channel-finder/MCP
code, and read the scores in the job log. Channel-finder thresholds were
re-tuned against
als-apg/haiku in 2026-04 — if the model or provider changes, re-tune
(see test docstrings for the calibration date stamp).

## Configuration

### API Keys

E2E tests require API access. Set the appropriate environment variable:

```bash
# For als-apg (the CI default gateway, reachable from anywhere). This gateway
# has no packaged endpoint, so both halves are required: with no URL there is
# no route.
export ALS_APG_API_KEY="your-key"
export ALS_APG_BASE_URL="https://your-gateway.example.org/v1"

# For CBORG (local dev only — IP allowlist blocks GitHub Actions runners).
# The key is all a lane needs; the endpoint ships in the provider catalog.
export CBORG_API_KEY="your-key"

# For the AmSC Model Access Gateway (the provider matrix only). The key is all
# a lane needs; the endpoint ships in the provider catalog.
export AMSC_MAG_API_KEY="your-key"

# Optional: point these lanes at a different host than the catalog's.
export CBORG_BASE_URL="https://your-endpoint.example.org/v1"
export AMSC_MAG_BASE_URL="https://your-endpoint.example.org/v1"

# Or for Anthropic
export ANTHROPIC_API_KEY="your-key"
```

### Running on a Claude login

A host where Claude Code is signed in to a Claude subscription can run the
agent lanes without an API key. Name `anthropic` for every project and export
no `ANTHROPIC_API_KEY`:

```bash
unset ANTHROPIC_API_KEY
export OSPREY_E2E_FORCE_PROVIDER="anthropic"
export OSPREY_E2E_FORCE_MODEL="claude-haiku-5-5"
uv run pytest tests/e2e/ -v
```

OSPREY launches the `anthropic` provider's agent on the login when it holds no
key, and the suite follows: the credential gate accepts the login, and the
judge asks its questions through `claude -p`.

What a login does not reach:

- OSPREY's own model calls (the in-context channel finder, session naming,
  logbook compose). They go to the API and need a key; tests of those features
  fail on a login run.
- A launch with its own `CLAUDE_CONFIG_DIR`, and a launch inside a container.
  Those see the login only through `CLAUDE_CODE_OAUTH_TOKEN`, the long-lived
  token `claude setup-token` issues.

To run every lane that reaches a model, one after another as CI runs them, use
the runner. It sets the variables above, takes the lanes and their modules from
the ones `check.py` collects, and ends with one line per lane and every failed
test with its reason:

```bash
uv run python scripts/model_lanes.py list
uv run python scripts/model_lanes.py run --token-file ~/.config/claude-token
uv run python scripts/model_lanes.py run scan-agentic-e2e agentic-per-preset
```

A lane still needs what its CI job is given (an image, a payload, a key of a
service other than the model's); a test without it fails or skips with its own
message.

### Which provider the build-and-run lanes use

The lanes that `osprey init` a real deployment repo and run an agent against it
(`test_claude_code_build_integration.py`, `test_dispatch_tutorial.py`,
`test_dispatch_allowlist_parity.py`, `test_dispatch_overlay_visibility.py`)
build with one provider, and you say which — `OSPREY_E2E_PROVIDER` is required:

```bash
export OSPREY_E2E_PROVIDER="my-gateway"
```

Nothing stands behind it. A run under `tests/e2e/` that sets neither it nor the
benchmark override `OSPREY_E2E_FORCE_PROVIDER` stops before its first test when
it selected any test not marked `model_free`, with a message naming both
variables, the providers OSPREY registers and those tests — a gateway belongs
to whoever runs it, so an unnamed run is refused rather than sent to whichever
one a default happened to point at. CI names it once, at workflow level in
`ci.yml`.

Each of these lanes then skips only when the provider it was told to build with
has no credential, and the skip reason names that provider and the environment
variable holding its key.

### Model-free tests

A test marked `model_free` reaches no model, so it runs in a session that names
no provider. `-m model_free` selects exactly those:

```bash
uv run pytest tests/e2e/ -m model_free -v
```

The marked set equals the selection of the two model-free CI lanes —
`e2e-no-model`, and `agent-record-e2e`, which runs the agent record's replay
(`test_agent_record_e2e.py`) on its own because each of its two cases
deploys a whole stack and waits out a stopped source (hello-world on the
embedded record, demo on ClickHouse; one matrix cell, and one
runner, per case). A wiring test in
`tests/deployment/test_ci_workflow_wiring.py` holds the two sets equal. Adding
a model-free module therefore means marking it and adding it to the
`e2e-no-model` lane's `modules` in `LANES` (`scripts/repo_checks.py`), which
the job reads at run time, in one change.

### Scripted gate tests

A test whose subject is a safety gate needs one forbidden tool call to be made,
and a well-behaved model will not make it. Those tests replace the model with a
script: the `scripted_model` fixture starts a local endpoint
(`tests/e2e/scripted_model.py`) that makes exactly the tool calls the test
lists, and the real Claude Code delivers them through the rendered
`settings.json`, the hook chain and the MCP servers.

    model = scripted_model([[ScriptedCall("mcp__controls__channel_write", {...})]])
    result = await run_sdk_query_with_hooks(repo, "Carry out the scripted steps.")

Such a test asserts that the call was delivered, that the refusal carries the
gate's own reason, and that no approval prompt appeared. It never skips: the
modules are `model_free` and run in the `e2e-no-model` lane.
`test_scripted_round_trip_reaches_the_cli` is the canary for the Claude Code
wire format; when it fails after a version bump, fix `scripted_model.py` first.

Use a live model when the question is what the agent chooses to do. Use a
script when the question is what happens to a call once it is made.

### Which model the lanes run

A lane whose call site names no model builds with `E2E_MODEL` from
`tests/e2e/provider.py`, Haiku 4.5 (`claude-haiku-4-5-20251001`), not with the
default the provider's catalog entry gives a deployment. The suite's per-query
budgets are sized for that model. A gateway that serves Haiku 4.5 under another
id changes that one constant. The benchmark matrix replaces the model per cell
with `OSPREY_E2E_FORCE_MODEL`.

### Provider × model matrix (opt-in)

`test_llm_providers.py` is skipped by default. It is the one file that makes
paid API calls on **every** provider whose key is in the environment (all other
e2e tests pick a single provider by preference order), so it only runs when
explicitly requested — typically after changing `src/osprey/models/providers/`
or adding a provider:

```bash
OSPREY_LLM_MATRIX_ENABLE=1 pytest tests/e2e/test_llm_providers.py -v
```

### Additional Dependencies

Some E2E tests require additional dependencies:

```bash
# For MCP capability generation tests
pip install fastmcp

# Claude Code generator is included in core — no additional installation needed
```

### Test Options

```bash
# Use specific LLM provider for judge evaluations
pytest tests/e2e/ --judge-provider=anthropic --judge-model=claude-sonnet-4

# Show detailed judge reasoning
pytest tests/e2e/ --judge-verbose

# Show real-time progress during test execution
pytest tests/e2e/ --e2e-verbose
```

## Writing E2E Tests

### Template

```python
import pytest

@pytest.mark.slow
@pytest.mark.requires_als_apg
@pytest.mark.asyncio
async def test_my_workflow(e2e_project_factory):
    """Test description."""
    # Create test project
    project = await e2e_project_factory(
        name="test-my-feature",
        template="demo",
        registry_style="extend"
    )

    # Initialize framework
    await project.initialize()

    # Execute query
    result = await project.query("Your test query")

    # Assert deterministic outcomes
    assert result.error is None
    assert len(result.artifacts) > 0
    # ... more assertions
```

### Best Practices

1. **Use deterministic assertions** - check files created, content present, no errors
2. **Grade in two layers** - when a test has to judge an agent's *work*, put the
   load-bearing grading in a deterministic structural floor over the tool trace
   ("did it actually do the thing?") and give an LLM judge only what a trace
   cannot see ("did it describe and interpret what it did, without inventing
   findings?"). Never let a judge carry a claim a floor could pin. Tell the
   judge what the floor already covered so it does not re-penalize it, and
   dry-verify both halves offline — the floor against hand-built traces, the
   judge against one passing conclusion plus one failing control per criterion —
   before you spend a live run. See `test_plan_stack_agentic.py`.
3. **Mark appropriately** - use `@pytest.mark.slow`, `@pytest.mark.requires_*`.
   Which credential marker depends on what the test builds with: `requires_e2e_provider`
   when it builds with `e2e_provider()` and therefore follows the run, the
   gateway-specific marker (`requires_als_apg`, `requires_cborg`, …) when the test
   pins a provider itself. A test that reaches no model carries `model_free`, and
   its module joins a model-free lane (the `e2e-no-model` lane's `modules` in
   `LANES`, or `agent-record-e2e` for the record's replay) in the same change.
4. **Clean validation** - verify actual outputs (files, code content) not just LLM responses

## CI/CD Integration

For CI pipelines, run e2e tests as a separate job:

```yaml
# .github/workflows/tests.yml
jobs:
  unit-tests:
    runs-on: ubuntu-latest
    steps:
      - run: pytest tests/ --ignore=tests/e2e -v

  e2e-tests:
    runs-on: ubuntu-latest
    steps:
      - run: pytest tests/e2e/ -v
    env:
      # Both halves: the lanes address the gateway themselves, so a runner
      # holding only the key has no route.
      ALS_APG_API_KEY: ${{ secrets.ALS_APG_API_KEY }}
      ALS_APG_BASE_URL: ${{ vars.ALS_APG_BASE_URL }}
```

## Troubleshooting

### "Python executor service not available in registry"

This occurs when tests run together and registry state leaks between tests. **Solution: Run e2e tests separately** as documented above.

### Tests pass individually but fail in batch

This is expected due to registry isolation issues. Each e2e test works individually because it gets a fresh registry. When run in batch, subsequent tests may fail. **Solution: This is acceptable** - e2e tests are meant to be run as their own test suite.

### Slow execution

E2E tests make real LLM API calls. Typical execution times:
- Single test: 20-40 seconds
- Full e2e suite: 2-5 minutes

Use `-k` to run specific tests during development:
```bash
pytest tests/e2e/ -k "basic_generator" -v
```
