# Model-capability benchmark (`scripts/benchmark/`)

Runs the **full OSPREY end-to-end suite** (`tests/e2e/`) against a matrix of
models and renders per-test pass rates to a self-contained `dashboard.html`.
Originally built for issue #259 (CBORG self-hosted models in Claude Code).

The point is a **reference ceiling**: the Anthropic Claude models (Opus/Sonnet)
should score ~100% on a clean stack. A sub-100% reference cell is almost always
an *our-end* bug, not model incapacity — so the benchmark doubles as a
whole-stack integration test. (It surfaced the hook-interpreter dark-layer
safety bug, the python-execute kill-switch bypass, the tier-1 VAC data gap, and
the ARIEL Postgres prerequisite, among others.)

## The portable contract: environment variables

There is **no per-test edit**, and **no provider is hard-wired**. The chokepoint
lives in the production e2e harness (`tests/e2e/sdk_helpers.py`,
`tests/e2e/conftest.py`, `tests/e2e/judge.py`), driven entirely by environment
variables. This table is the real, provider-agnostic API; `matrix.py` generates
these per cell from `matrix.yaml` (see below), but nothing stops you from setting
them by hand.

| Env var | Effect | Read in |
| --- | --- | --- |
| `OSPREY_E2E_PROVIDER` | name the provider the run builds with; required — a run naming none is refused before it runs | `e2e.provider.e2e_provider` |
| `OSPREY_E2E_FORCE_PROVIDER` | build every project with this provider | `e2e.provider` |
| `OSPREY_E2E_FORCE_MODEL` | collapse all tiers (haiku/sonnet/opus) → this id | `sdk_helpers._apply_e2e_overrides` |
| `OSPREY_E2E_PROXY_UPSTREAM` | (open models) start the translation proxy + rewrite base URL | `conftest._e2e_translation_proxy` |
| `OSPREY_E2E_CATALOG_OVERLAY` | JSON facts about the served model (`context_window`, `supports_images`), written into the forced provider's `providers.yml` entry of every project the run builds | `e2e.provider.apply_catalog_overlay` |
| `OSPREY_E2E_PROXY_KEY` | upstream auth for the proxy (`""` for keyless local servers — honored by presence, not truthiness) | `conftest._e2e_translation_proxy` |
| `OSPREY_E2E_BUDGET_SCALE` | multiply per-query `max_budget_usd` (pricier refs need headroom); `inf` sends no cap | `sdk_helpers.e2e_budget_scale` |
| `OSPREY_E2E_JUDGE_MODEL` / `ALS_APG_BASE_URL` | redirect the LLM judge to a reachable endpoint | `judge.py` |
| `OSPREY_E2E_LIVE` | append one JSON line per test as it finishes (live dashboard feed) | `conftest.pytest_runtest_logreport` |
| `OSPREY_E2E_QUERY_LOG` | append one JSON line per agent query: wall time, time waiting on the model, turns, tokens (dashboard latency columns) | `sdk_helpers._log_query_timing` |

All default to inert, so CI behaviour is byte-for-byte unchanged when unset.

## The declarative layer: `matrix.yaml`

The whole run is one file, `scripts/benchmark/matrix.yaml`, driven by
`matrix.py`. Each `models:` row names a `provider` and a model `id`; the launcher
resolves credentials, derives the route (proxy for OpenAI-protocol models,
direct for Anthropic), wires the LLM judge, expands the seed-major resumable
grid, and hands each (model, seed) cell the env-var contract above. **Adding a
model = adding a row. Adding a provider (deepseek/ollama/vllm/unsloth) = adding a
`providers:` entry.** No script edits — the `case`/lane logic that used to live in
the bash now lives in the config + launcher.

```yaml
providers:
  cborg:   { base_url: https://api.cborg.lbl.gov/v1, key_file: ~/.cborg_key,
             protocol: openai,    judge: { via: als-apg, model: claude-haiku-5-5 } }
  als-apg: { base_url: ${ALS_APG_BASE_URL}, key_file: ~/.als_apg_key,
             protocol: anthropic, judge: { via: als-apg, model: claude-haiku-5-5 } }
  vllm:    { base_url: ${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}, keyless: true,
             protocol: openai,    judge: { via: als-apg, model: claude-haiku-5-5 } }
models:
  - { id: gpt-oss-20b,     provider: cborg }                               # 3 seeds (default)
  - { id: claude-opus-5-5, provider: als-apg, budget_scale: 40 }           # pricey ref
  # - { id: kolibri-1, provider: vllm }                                    # self-hosted
```

`protocol` is per-model-overridable — required because CBORG serves `claude-*` on
the Anthropic route and everything else on the OpenAI route under one provider.
`judge.via` names a provider whose endpoint+key back the grader, which is always
a reachable remote, **never the model under test** (so a local `vllm` cell judges
via `als-apg`). The grader is called as an OpenAI-compatible gateway; a provider
that is not one names the OSPREY adapter to use instead, for example
`anthropic: { base_url: https://api.anthropic.com, key_env: ANTHROPIC_JUDGE_KEY,
adapter: anthropic }` for the Anthropic API itself. `budget_scale` multiplies the per-query `$` cap so a pricey
reference model doesn't blow the haiku-tuned ceiling mid-query. It applies to
direct (`anthropic`) cells only: a proxied model reaches the SDK under a Claude
alias and is priced at Claude rates, so its dollar figure is fiction and the
runner sends `inf` — no cap, bounded by the turn limit and `timeout_s`.

A provider entry may also state two facts about the model it serves:
`context_window` (a vLLM server's `--max-model-len`) and `supports_images`. A
model row overrides them, for one server name serving models that differ.

```yaml
  vllm:    { base_url: ..., keyless: true, protocol: openai, context_window: 131072,
             supports_images: true, judge: { via: als-apg, model: claude-haiku-5-5 } }
models:
  - { id: qwen4-35b, provider: vllm, context_window: 262144 }
```

Each project the cell builds gets them in that provider's `providers.yml` entry,
with the model id listed under `models`, so the agent sees the window the way a
deployment serving that model would. Without `context_window` the agent assumes
200,000 tokens and overflows a smaller window before it compacts.

## Layer A — portable mechanism

Provider- and host-agnostic. These work anywhere the env-var contract above is
set; nothing in them assumes a particular provider, key file, or machine.

| Script | Role |
| --- | --- |
| `matrix.py [--config FILE] [--only SUBSTR] [--provider P] [--parallel N] [--dry-run]` | parse `matrix.yaml`, expand the seed-major grid, and run one isolated worker per not-yet-done cell. **Resumable** — cells whose summary json exists are skipped. Writes the `results/matrix.log` markers the live dashboard watches. |
| `matrix.yaml` | the whole run, declaratively (providers, models, seeds, budgets, judges). |
| `matrix_dashboard.py --results-dir DIR --out FILE` | render `results/*.json` → a self-contained `dashboard.html` (per-model summary + per-test heatmap). |
| `check_e2e_coverage.py` | derive a cell's pytest selection (`--print-run-args`: the `--ignore` list from `matrix_e2e_config.json`, `-m agentic`, reruns off) and warn if the run stops covering the full e2e kit minus the explicit, documented exclusions. With `--check-lanes` it is a **gate** (run per cell by the worker): every in-scope test must carry exactly one benchmark-lane marker. |
| `matrix_e2e_config.json` | single source of truth for the excluded e2e files (each with a reason) and the images a full run needs. |
| `build_board_images.sh` | build the images a full run needs and record them against the checkout's revision. Run it once per revision, before the run. |

### Tiers

A cell runs the e2e tests that carry an `agentic(tier=..., title=..., asks=...,
passes_if=...)` marker, each once (`-p no:rerunfailures`), so every result is a
first attempt. The dashboard groups them by tier:

- **Tier 1, basic** — the stack works, the model calls the right tools, a simple
  workflow goes through. Headline: median time and output tokens per task, with
  an all-green check.
- **Tier 2, benchmark** — harder tasks a capable model may still miss. Each test
  on its own, its first-attempt result per seed.

Before a full run, run `scripts/benchmark/build_board_images.sh` on the host, once
per revision. The machine-switch tests need `osprey-va-full` and `bench-ioc` and
never build them, so a full cell stops at startup (`IMAGE-GATE`) unless both exist
at the checkout's revision. A smoke run with `--select` meets this gate only if it
selects one of those tests. The VA image
is linux/amd64, so on Apple Silicon each cell boots it under emulation: leave memory
for `--parallel` of them in the container VM.

Each running cell holds one of five port blocks through a lock file in the system
temp dir, so two `matrix.py` runs on one host take different blocks; at most five
cells run on a host at once. A cell's pytest temporary roots live in a directory of
the cell's own, removed when the cell ends.

The plan-stack and chart-reading tests deploy a stack with a fixed project name and
ports, so parallel cells take turns on a host-wide lock. A test's timeout and its
reported time cover its call, not that wait or the stack build. A test that dies in
setup never reached the model: it shows as an error, and scores neither a pass nor a
failure. The same goes for a provider's refusal. Each cell first makes one small call to
its model and its judge (`cell_preflight.py`), and a refusal stops the cell with the
provider, the model and the reason; `matrix.py` runs it again on resume, and exits 1
(`MATRIX_EXIT_1`, never `MATRIX_EXIT_0`) while any cell has not run. A full cell also
stops at its start when its ARIEL logbook database cannot be provisioned (it needs
`psql` and a Postgres on localhost:5432), since its logbook tests would otherwise skip.
On a run host without one:

```bash
docker run -d --name omb-bench-ariel-pg --restart unless-stopped \
  -e POSTGRES_USER=ariel -e POSTGRES_PASSWORD=ariel -e POSTGRES_DB=ariel \
  -p 127.0.0.1:5432:5432 pgvector/pgvector:pg16
``` Mid-session,
`tests/e2e/refusals.py` holds the rule: auth, network and unserved-model refusals
are always setup errors, a rate limit or 5xx only if no model turn happened.

The other in-scope tests carry `harness_benchmark` (the assertion is OSPREY's,
not the model's); they run in CI, not on the board. Each cell writes a
`results/<model>__seed<seed>.lanes.json` manifest at pytest collection time
(`OSPREY_E2E_LANES`, see `tests/e2e/conftest.py`) with every test's lane and an
agentic test's tier and text, and records the tier with each result; the
dashboard joins outcomes against it. Markers on the tests are the single source
of truth — an unmarked in-scope test fails the `--check-lanes` gate at cell
startup, so the scope can never silently drift.

## Layer B — operator/site glue (examples to copy & adapt)

These encode how *one* operator wired the matrix for the macstudio benchmark box
and the CBORG / als-apg providers. The ssh host, key files, and Postgres paths
are specific to that setup (overridable via `OSPREY_BENCH_*`, see [Host / layout
overrides](#host--layout-overrides)). Copy and adapt them for your own box.

| Script | Role |
| --- | --- |
| `run_e2e_for_model.sh <model> [seed]` | the per-cell **worker** — driven by `matrix.py`, which sets every routing/judge/budget env var. Isolates the ARIEL DB, runs `pytest tests/e2e/`, summarizes JUnit→JSON. Errors if run without the launcher env (use `matrix.py --only <model>` to debug one cell). |
| `matrix_curate_models.py` | curate CBORG's model catalogue into the canonical, chat-capable subject set (fetched via `ssh macstudio`, which is on-network). |
| `matrix_restart.sh` | one-shot clean restart on the benchmark box over ssh: archive prior results, clear stale bytecode, verify Postgres, launch the subject + reference lanes (`matrix.py --provider cborg` / `--provider als-apg`) in tmux. |
| `matrix_dashboard_live.sh [max_seconds]` | local loop: rsync results from the remote every `DASH_INTERVAL`s and re-render until the matrix signals done. |
| `matrix_run.py` | minimal single-tool harness probe (claude CLI → proxy → one model → in-process `read_pv` MCP tool); a fast "does this model call a tool at all" smoke check. |

## Running it

```bash
# See the resolved plan (no run):
scripts/benchmark/matrix.py --dry-run

# One model (substring filter), serially:
scripts/benchmark/matrix.py --only cborg-coder --parallel 1

# The whole grid, then render the dashboard:
scripts/benchmark/matrix.py --parallel 4
scripts/benchmark/matrix_dashboard.py --results-dir results --out dashboard.html

# A timeless copy to publish with the docs, once a full run is in:
scripts/benchmark/matrix_dashboard.py --results-dir results --artifact \
    --out docs/source/_static/benchmark-dashboard.html

# Full clean restart on the benchmark box + live local dashboard:
bash scripts/benchmark/matrix_restart.sh
scripts/benchmark/matrix_dashboard_live.sh
```

To benchmark a model on a local vLLM server: serve it, set `VLLM_BASE_URL`
if it is not on this host's :8000, uncomment a `vllm` row in `matrix.yaml`
naming its `--served-model-name`, and run
`scripts/benchmark/matrix.py --provider vllm --parallel 1` (keep it serial so
serving and testing don't contend).

A smoke run of one model on a few tests:
`scripts/benchmark/matrix.py --only gpt-oss-120b --select "vacuum_burst" --results-dir results-smoke`
(`--select` is a pytest `-k` expression; use a fresh `--results-dir`, since a
cell with a summary is skipped on resume).

## Prerequisites

- **The dev dependencies installed** — `uv sync --extra dev` from the repo root
  (each cell runs `pytest tests/e2e/`). On the benchmark box, in the remote
  checkout (`OSPREY_BENCH_REMOTE_REPO`).
- A CBORG key (`~/.cborg_key`) for open models; an als-apg key (`~/.als_apg_key`)
  for the Anthropic reference bracket. A local vLLM server needs no key.
- A live, seeded **ARIEL Postgres** for the scenario columns (rf_cavity,
  vacuum_burst); `osprey up && osprey ariel migrate && osprey ariel
  quickstart`. Those tests skip with an actionable message if it is absent. The
  scenario tests re-anchor the demo-logbook to "now" themselves at setup (via
  `activate_scenarios`), so no external timestamp-refresh cron is needed.

## Host / layout overrides

The ssh-orchestration scripts default to the macstudio benchmark box. Override:

| Env var | Default | Where read |
| --- | --- | --- |
| `OSPREY_BENCH_REMOTE` | `macstudio` | local (ssh host) |
| `OSPREY_BENCH_REMOTE_REPO` | `$HOME/projects/osprey` | remote |
| `OSPREY_BENCH_PG_BIN` | `$HOME/bin/pg16-edb/pgsql/bin` | remote |
