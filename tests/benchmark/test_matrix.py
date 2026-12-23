"""Unit tests for the declarative matrix launcher (scripts/benchmark/matrix.py).

Pure-logic only — no pytest-e2e, no network, no subprocess. Exercises the
decision layer that replaced the bash ``case``/lane logic: credential
resolution, grid expansion (seed-major + resume), route derivation, and the
per-cell environment.
"""

from __future__ import annotations

import fcntl
import importlib.util
import json
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest
from tests._scoped_stdlib import scoped
from tests.conftest import GATEWAY_ORIGIN

# import-time required because scripts/ is not a package: matrix.py is loaded
# by path and registered in sys.modules before exec so @dataclass can resolve
# cls.__module__. The module object is what the tests below are written against.
_MATRIX_PATH = Path(__file__).resolve().parents[2] / "scripts" / "benchmark" / "matrix.py"
_spec = importlib.util.spec_from_file_location("benchmark_matrix", _MATRIX_PATH)
matrix = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_matrix"] = matrix
_spec.loader.exec_module(matrix)


def _cfg() -> matrix.MatrixConfig:
    """A config mirroring the shipped matrix.yaml shape (cborg/als-apg/ds4)."""
    return matrix.MatrixConfig(
        providers={
            "cborg": {
                "base_url": "https://api.cborg.lbl.gov/v1",
                "key_env": "CBORG_API_KEY",
                "protocol": "openai",
                "judge": {"via": "cborg", "model": "google/claude-haiku-4-5"},
            },
            "als-apg": {
                "base_url": GATEWAY_ORIGIN,
                "key_env": "ALS_APG_API_KEY",
                "protocol": "anthropic",
                "judge": {"via": "als-apg", "model": "claude-haiku-4-5-20251001"},
            },
            "ds4": {
                "base_url": "http://127.0.0.1:8000/v1",
                "keyless": True,
                "protocol": "openai",
                "judge": {"via": "cborg", "model": "google/claude-haiku-4-5"},
            },
        },
        models=[
            {"id": "gpt-oss-20b", "provider": "cborg"},
            {"id": "google/qwen-3", "provider": "cborg"},
            {"id": "claude-sonnet-4-6", "provider": "als-apg", "seeds": 1, "budget_scale": 3},
            {"id": "deepseek-v4-flash", "provider": "ds4"},
        ],
        defaults={"seeds": 3, "budget_scale": 1, "timeout_s": 1800},
    )


@pytest.fixture(autouse=True)
def _port_locks_of_this_test(tmp_path_factory, monkeypatch):
    """Each test claims port blocks in a lock directory of its own, never the host's."""
    monkeypatch.setattr(matrix, "PORT_LOCK_DIR", tmp_path_factory.mktemp("port-locks"))


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("CBORG_API_KEY", "cb-key")
    monkeypatch.setenv("ALS_APG_API_KEY", "apg-key")


# --- credential resolution --------------------------------------------------


def test_resolve_key_from_env(monkeypatch):
    monkeypatch.setenv("CBORG_API_KEY", "cb-key")
    assert matrix.resolve_key({"key_env": "CBORG_API_KEY"}) == "cb-key"


def test_resolve_key_keyless_is_empty():
    assert matrix.resolve_key({"keyless": True, "key_env": "CBORG_API_KEY"}) == ""


def test_resolve_key_from_file(tmp_path, monkeypatch):
    monkeypatch.delenv("MYKEY", raising=False)
    kf = tmp_path / "k"
    kf.write_text("file-secret\n")
    assert matrix.resolve_key({"key_env": "MYKEY", "key_file": str(kf)}) == "file-secret"


def test_resolve_key_env_wins_over_file(tmp_path, monkeypatch):
    monkeypatch.setenv("MYKEY", "env-secret")
    kf = tmp_path / "k"
    kf.write_text("file-secret\n")
    assert matrix.resolve_key({"key_env": "MYKEY", "key_file": str(kf)}) == "env-secret"


def test_resolve_key_missing_is_empty(monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)
    assert matrix.resolve_key({"key_env": "NOPE"}) == ""


# --- route derivation -------------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "provider", "route"),
    [
        pytest.param("gpt-oss-20b", "cborg", "proxy", id="openai-is-proxy"),
        pytest.param("claude-sonnet-4-6", "als-apg", "direct", id="anthropic-is-direct"),
    ],
)
@pytest.mark.usefixtures("keys")
def test_route_follows_the_provider_protocol(model_id, provider, route):
    cell = matrix.build_cell(_cfg(), {"id": model_id, "provider": provider}, 1)
    assert cell.route == route


@pytest.mark.usefixtures("keys")
def test_per_model_protocol_override_beats_provider():
    # CBORG serves claude-* on the Anthropic route under the OpenAI-native
    # cborg provider — the per-model override must win.
    cell = matrix.build_cell(
        _cfg(), {"id": "claude-x", "provider": "cborg", "protocol": "anthropic"}, 1
    )
    assert cell.protocol == "anthropic" and cell.route == "direct"


@pytest.mark.usefixtures("keys")
def test_safe_name_slashes():
    cell = matrix.build_cell(_cfg(), {"id": "google/qwen-3", "provider": "cborg"}, 2)
    assert cell.safe == "google__qwen-3"
    assert cell.summary_json == "google__qwen-3__seed2.json"


# --- grid expansion: seed-major, per-model seeds, resume, filter ------------


@pytest.mark.usefixtures("keys")
def test_expand_grid_seed_major_and_per_model_seeds():
    cells = matrix.expand_grid(_cfg())
    # cborg(3 seeds)x3 models? -> 3 cborg models? no: 2 cborg + 1 als-apg(1) + 1 ds4(3)
    # seed1: all 4 ; seed2: cborg+ds4 (3) ; seed3: cborg+ds4 (3) => 10 cells
    assert len(cells) == 10
    # seed-major: every cell at seed 1 precedes any cell at seed 2
    seeds_in_order = [c.seed for c in cells]
    assert seeds_in_order == sorted(seeds_in_order)
    # als-apg ref (seeds:1) appears only at seed 1
    alsapg = [c for c in cells if c.provider == "als-apg"]
    assert [c.seed for c in alsapg] == [1]


@pytest.mark.usefixtures("keys")
def test_only_filter():
    cells = matrix.expand_grid(_cfg(), only="deepseek")
    assert {c.model for c in cells} == {"deepseek-v4-flash"}
    assert [c.seed for c in cells] == [1, 2, 3]


@pytest.mark.usefixtures("keys")
def test_provider_filter_isolates_lanes():
    # the subject lane and reference lane run at different parallelism via
    # matrix_restart.sh's --provider filter.
    cborg = matrix.expand_grid(_cfg(), providers={"cborg"})
    assert {c.provider for c in cborg} == {"cborg"}
    refs = matrix.expand_grid(_cfg(), providers={"als-apg"})
    assert {c.model for c in refs} == {"claude-sonnet-4-6"}
    assert [c.seed for c in refs] == [1]


@pytest.mark.usefixtures("keys")
def test_resume_skips_existing_summary(tmp_path):
    cfg = _cfg()
    results = tmp_path / "results"
    results.mkdir()
    # mark one cell done
    done = matrix.build_cell(cfg, {"id": "gpt-oss-20b", "provider": "cborg"}, 1)
    (results / done.summary_json).write_text("{}")
    todo = [c for c in matrix.expand_grid(cfg) if not (results / c.summary_json).exists()]
    assert done.summary_json not in {c.summary_json for c in todo}
    assert len(todo) == 9


@pytest.mark.usefixtures("keys")
def test_matrix_log_markers_pair_like_dashboard():
    # Regression guard: matrix_dashboard_live.sh pairs START/END by stripping a
    # trailing HH:MM:SS off START and "rc=..." off END. A START line whose tail
    # is NOT a time (e.g. "route=proxy") never strips, so cells look perpetually
    # "running" and the run never finalizes. Replicate the dashboard's reduction.
    import re

    cell = matrix.build_cell(_cfg(), {"id": "google/qwen-3", "provider": "cborg"}, 2)
    start = matrix.start_marker(cell, "14:32:01")
    end = matrix.end_marker(cell, 0, "14:35:10")

    # dashboard: s/.*START //;s/ [0-9:]*$//
    start_key = re.sub(r" [0-9:]*$", "", start.split("START ", 1)[1])
    # dashboard: s/.*END   //;s/ rc=.*//
    end_key = re.sub(r" rc=.*", "", end.split("END   ", 1)[1])

    assert start_key == end_key == "google/qwen-3 seed2"


# --- the per-cell environment (the replaced ``case`` logic) -----------------


@pytest.mark.usefixtures("keys")
def test_cell_env_cborg_open_model():
    cell = matrix.build_cell(_cfg(), {"id": "gpt-oss-20b", "provider": "cborg"}, 1)
    env = matrix.cell_env(cell)
    assert env["OSPREY_E2E_FORCE_PROVIDER"] == "cborg"
    assert env["OSPREY_E2E_FORCE_MODEL"] == "gpt-oss-20b"
    assert env["OSPREY_E2E_PROXY_UPSTREAM"] == "https://api.cborg.lbl.gov/v1"
    assert env["OSPREY_E2E_PROXY_KEY"] == "cb-key"
    assert env["ALS_APG_BASE_URL"] == "https://api.cborg.lbl.gov/v1"
    assert env["OSPREY_E2E_JUDGE_MODEL"] == "google/claude-haiku-4-5"
    assert env["ALS_APG_API_KEY"] == "cb-key"
    assert env["CBORG_API_KEY"] == "cb-key"
    # the SDK prices a proxied model at Claude rates, so a $ cap would be fiction
    assert env["OSPREY_E2E_BUDGET_SCALE"] == "inf"


@pytest.mark.usefixtures("keys")
def test_cell_env_proxy_route_ignores_a_configured_budget_scale():
    cell = matrix.build_cell(
        _cfg(), {"id": "gpt-oss-20b", "provider": "cborg", "budget_scale": 3}, 1
    )
    assert matrix.cell_env(cell)["OSPREY_E2E_BUDGET_SCALE"] == "inf"


@pytest.mark.usefixtures("keys")
def test_cell_env_alsapg_reference_is_direct():
    cell = matrix.build_cell(
        _cfg(), {"id": "claude-sonnet-4-6", "provider": "als-apg", "budget_scale": 3}, 1
    )
    env = matrix.cell_env(cell)
    # direct route -> proxy vars explicitly blanked (conftest treats "" as "no
    # proxy"); blanking overrides any stale ambient value run_cell copies down.
    assert env["OSPREY_E2E_PROXY_UPSTREAM"] == ""
    assert env["OSPREY_E2E_PROXY_KEY"] == ""
    assert env["ALS_APG_BASE_URL"] == GATEWAY_ORIGIN
    assert env["OSPREY_E2E_JUDGE_MODEL"] == "claude-haiku-4-5-20251001"
    assert env["ALS_APG_API_KEY"] == "apg-key"  # judge key == als-apg routing key
    assert "CBORG_API_KEY" not in env
    assert env["OSPREY_E2E_BUDGET_SCALE"] == "3"


@pytest.mark.usefixtures("keys")
def test_cell_env_names_no_judge_adapter_for_a_gateway_grader():
    cell = matrix.build_cell(_cfg(), {"id": "gpt-oss-20b", "provider": "cborg"}, 1)
    # set, and empty: a stale ambient value must not redirect the judge
    assert matrix.cell_env(cell)["OSPREY_E2E_JUDGE_PROVIDER"] == ""


def test_cell_env_names_the_adapter_a_grader_provider_declares(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_JUDGE_KEY", "ant-key")
    cfg = _cfg()
    cfg.providers["anthropic"] = {
        "base_url": "https://api.anthropic.com",
        "key_env": "ANTHROPIC_JUDGE_KEY",
        "adapter": "anthropic",
    }
    cfg.providers["ds4"]["judge"] = {"via": "anthropic", "model": "claude-haiku-5-5"}
    env = matrix.cell_env(matrix.build_cell(cfg, {"id": "deepseek-v4-flash", "provider": "ds4"}, 1))
    assert env["OSPREY_E2E_JUDGE_PROVIDER"] == "anthropic"
    assert env["ALS_APG_API_KEY"] == "ant-key"
    assert env["ALS_APG_BASE_URL"] == "https://api.anthropic.com"
    assert env["OSPREY_E2E_JUDGE_MODEL"] == "claude-haiku-5-5"


@pytest.mark.usefixtures("keys")
def test_cell_env_ds4_local_keyless_judge_stays_remote():
    cell = matrix.build_cell(_cfg(), {"id": "deepseek-v4-flash", "provider": "ds4"}, 1)
    env = matrix.cell_env(cell)
    assert env["OSPREY_E2E_FORCE_PROVIDER"] == "ds4"
    # local OpenAI server -> proxy route at the loopback upstream, keyless
    assert env["OSPREY_E2E_PROXY_UPSTREAM"] == "http://127.0.0.1:8000/v1"
    assert env["OSPREY_E2E_PROXY_KEY"] == ""
    # judge is NEVER the model under test: stays on a reachable remote (cborg)
    assert env["ALS_APG_BASE_URL"] == "https://api.cborg.lbl.gov/v1"
    assert env["OSPREY_E2E_JUDGE_MODEL"] == "google/claude-haiku-4-5"
    assert env["ALS_APG_API_KEY"] == "cb-key"
    assert env["CBORG_API_KEY"] == "cb-key"
    assert env["OSPREY_E2E_BUDGET_SCALE"] == "inf"  # no real price to cap


def test_cell_env_non_cborg_sut_exposes_its_own_key_var(monkeypatch):
    """A non-cborg open-model provider (e.g. Stanford AI Playground) must get its
    key exposed under its OWN declared var — not CBORG_API_KEY. This is the
    regression guard for the old `if cell.provider == "cborg"` hardcode: adding a
    provider is a matrix.yaml edit, with no launcher change.
    """
    monkeypatch.setenv("STANFORD_API_KEY", "stan-key")
    monkeypatch.setenv("CBORG_API_KEY", "cb-key")
    cfg = matrix.MatrixConfig(
        providers={
            "stanford": {
                "base_url": "https://aiplayground.stanford.edu/v1",
                "key_env": "STANFORD_API_KEY",
                "protocol": "openai",  # OpenAI-compatible -> proxy route
                # judge stays on a reachable remote, never the model under test
                "judge": {"via": "cborg", "model": "google/claude-haiku-4-5"},
            },
            "cborg": {
                "base_url": "https://api.cborg.lbl.gov/v1",
                "key_env": "CBORG_API_KEY",
                "protocol": "openai",
            },
        },
        models=[{"id": "llama-3-70b", "provider": "stanford"}],
        defaults={},
    )
    cell = matrix.build_cell(cfg, cfg.models[0], 1)
    env = matrix.cell_env(cell)
    # SUT key under STANFORD_API_KEY (what spec.auth_secret_env reads), and the
    # proxy carries it too — all without naming "stanford" anywhere in matrix.py.
    assert env["STANFORD_API_KEY"] == "stan-key"
    assert env["OSPREY_E2E_PROXY_KEY"] == "stan-key"
    # judge runs via cborg, so CBORG_API_KEY is the *judge* key (not the SUT's)
    assert env["CBORG_API_KEY"] == "cb-key"
    assert cell.sut_key_env == "STANFORD_API_KEY"


def test_provider_key_env_derives_by_convention_when_undeclared():
    # No key_env declared -> OSPREY's {NAME}_API_KEY convention (matches
    # provider_registry.PROVIDER_API_KEYS / agent_runner.provider_env).
    assert matrix.provider_key_env("stanford", {}) == "STANFORD_API_KEY"
    assert matrix.provider_key_env("als-apg", {}) == "ALS_APG_API_KEY"
    # keyless local servers expose nothing
    assert matrix.provider_key_env("ds4", {"keyless": True}) is None
    # declared key_env wins over the convention
    assert matrix.provider_key_env("x", {"key_env": "MY_KEY"}) == "MY_KEY"


# --- errors & misc ----------------------------------------------------------


@pytest.mark.usefixtures("keys")
def test_unknown_provider_raises():
    with pytest.raises(KeyError):
        matrix.build_cell(_cfg(), {"id": "x", "provider": "nope"}, 1)


def test_fmt_scale_drops_trailing_zero():
    assert matrix._fmt_scale(1) == "1"
    assert matrix._fmt_scale(6.0) == "6"
    assert matrix._fmt_scale(1.5) == "1.5"


def test_load_config_round_trip(tmp_path):
    yaml = pytest.importorskip("yaml")
    p = tmp_path / "m.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "providers": {
                    "cborg": {
                        "base_url": "https://api.cborg.lbl.gov/v1",
                        "protocol": "openai",
                        "judge": {"via": "cborg", "model": "g/h"},
                    }
                },
                "models": [{"id": "gpt-oss-20b", "provider": "cborg"}],
                "defaults": {"seeds": 2},
            }
        )
    )
    cfg = matrix.load_config(p)
    assert cfg.defaults["seeds"] == 2
    assert [m["id"] for m in cfg.models] == ["gpt-oss-20b"]


def test_load_config_top_level_judge_becomes_default(tmp_path):
    yaml = pytest.importorskip("yaml")
    p = tmp_path / "m.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "providers": {"ds4": {"base_url": "http://x/v1", "keyless": True}},
                "judge": {"via": "ds4", "model": "g/h"},
                "models": [{"id": "deepseek", "provider": "ds4"}],
            }
        )
    )
    cfg = matrix.load_config(p)
    cell = matrix.build_cell(cfg, cfg.models[0], 1)
    assert cell.judge_model == "g/h"


def test_load_config_expands_env_references(tmp_path, monkeypatch):
    """Provider fields honour ``${VAR:-default}``: the environment wins, the
    literal after ``:-`` is only the fallback."""
    pytest.importorskip("yaml")
    p = tmp_path / "m.yaml"
    p.write_text(
        "providers:\n"
        "  als-apg:\n"
        "    base_url: ${ALS_APG_BASE_URL:-https://fallback.example}\n"
        "    key_env: ALS_APG_API_KEY\n"
        "    protocol: anthropic\n"
        "    judge: { via: als-apg, model: m }\n"
        "models:\n"
        "  - { id: claude-sonnet-4-6, provider: als-apg }\n"
    )

    monkeypatch.delenv("ALS_APG_BASE_URL", raising=False)
    cfg = matrix.load_config(p)
    assert cfg.providers["als-apg"]["base_url"] == "https://fallback.example"

    monkeypatch.setenv("ALS_APG_BASE_URL", GATEWAY_ORIGIN)
    cfg = matrix.load_config(p)
    assert cfg.providers["als-apg"]["base_url"] == GATEWAY_ORIGIN


def test_load_config_refuses_an_unresolved_base_url(tmp_path, monkeypatch):
    """A provider whose endpoint is named by an unset variable is refused.

    ``resolve_env_vars`` leaves ``${VAR}`` verbatim when ``VAR`` is unset, and
    the shipped matrix names the als-apg gateway that way so a run can aim the
    cells at whichever gateway it reaches. Without the refusal the literal
    reference travels on as a URL and every cell fails at the first request,
    far from the cause.
    """
    pytest.importorskip("yaml")
    p = tmp_path / "m.yaml"
    p.write_text(
        "providers:\n"
        "  als-apg:\n"
        "    base_url: ${ALS_APG_BASE_URL}\n"
        "    key_env: ALS_APG_API_KEY\n"
        "    protocol: anthropic\n"
        "    judge: { via: als-apg, model: m }\n"
        "models:\n"
        "  - { id: claude-sonnet-4-6, provider: als-apg }\n"
    )

    monkeypatch.delenv("ALS_APG_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="ALS_APG_BASE_URL"):
        matrix.load_config(p)

    monkeypatch.setenv("ALS_APG_BASE_URL", GATEWAY_ORIGIN)
    cfg = matrix.load_config(p)
    assert cfg.providers["als-apg"]["base_url"] == GATEWAY_ORIGIN


# --- orchestration (drive): resume + matrix.log markers ---------------------


@pytest.mark.usefixtures("keys")
def test_drive_writes_markers_and_resumes(tmp_path, monkeypatch):
    """drive() runs each cell once, emits the dashboard markers, and on a second
    pass skips every already-summarized cell. The per-cell worker is stubbed so
    no real pytest-e2e is spawned."""
    cfg = _cfg()
    results = tmp_path / "results"

    calls: list[str] = []

    def fake_run_cell(cell, results_dir, log_path, _extra_env):
        calls.append(cell.summary_json)
        # mimic the worker: drop a summary json so resume can see it
        (results_dir / cell.summary_json).write_text("{}")
        matrix._log(log_path, matrix.start_marker(cell, "00:00:00"))
        matrix._log(log_path, matrix.end_marker(cell, 0, "00:00:01"))
        return 0

    monkeypatch.setattr(matrix, "run_cell", fake_run_cell)

    rc = matrix.drive(
        cfg, results_dir=results, parallel=2, only=None, providers={"als-apg"}, extra_env={}
    )
    assert rc == 0
    # als-apg lane = 1 cell (claude-sonnet, seeds:1)
    assert calls == ["claude-sonnet-4-6__seed1.json"]
    log = (results / "matrix.log").read_text()
    assert ">> START claude-sonnet-4-6 seed1" in log
    assert ">> END   claude-sonnet-4-6 seed1 rc=0" in log
    assert "MATRIX_EXIT_0" in log

    # second pass: everything already summarized -> no new worker calls
    calls.clear()
    matrix.drive(
        cfg, results_dir=results, parallel=2, only=None, providers={"als-apg"}, extra_env={}
    )
    assert calls == []


# --- the shipped grid --------------------------------------------------------


def _shipped(monkeypatch) -> matrix.MatrixConfig:
    pytest.importorskip("yaml")
    monkeypatch.setenv("ALS_APG_BASE_URL", GATEWAY_ORIGIN)
    return matrix.load_config(matrix.DEFAULT_CONFIG)


def test_shipped_grid_is_the_open_models_and_the_current_claude_references(monkeypatch):
    cfg = _shipped(monkeypatch)

    by_provider: dict[str, set[str]] = {}
    for row in cfg.models:
        by_provider.setdefault(row["provider"], set()).add(row["id"])
    assert by_provider == {
        "cborg": {
            "gpt-oss-20b",
            "gpt-oss-120b",
            "gemma-4",
            "cborg-coder",
            "google/qwen-3-coder",
            "google/qwen-3",
        },
        "als-apg": {"claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"},
    }
    assert {c.seed for c in matrix.expand_grid(cfg)} == {1, 2, 3}


def test_shipped_grid_judges_every_cell_with_haiku_5_5_on_als_apg(monkeypatch):
    cfg = _shipped(monkeypatch)

    for name, provider in cfg.providers.items():
        assert provider["judge"] == {"via": "als-apg", "model": "claude-haiku-5-5"}, name


def test_main_hands_the_selection_to_every_cell(monkeypatch):
    seen: dict[str, str] = {}

    def fake_drive(_cfg, **kwargs):
        seen.update(kwargs["extra_env"])
        return 0

    monkeypatch.setenv("ALS_APG_BASE_URL", GATEWAY_ORIGIN)
    monkeypatch.setattr(matrix, "drive", fake_drive)

    matrix.main(["--select", "vacuum_burst or sector_bpms"])
    assert seen["OSPREY_BENCH_SELECT"] == "vacuum_burst or sector_bpms"

    # Unselected, the variable is blanked so an exported one cannot narrow a run.
    seen.clear()
    monkeypatch.setenv("OSPREY_BENCH_SELECT", "stale")
    matrix.main([])
    assert seen["OSPREY_BENCH_SELECT"] == ""


@pytest.mark.usefixtures("keys")
def test_run_cell_tells_the_worker_where_the_results_go(tmp_path, monkeypatch):
    """The worker writes its summary where drive() looks for it on resume."""
    seen: dict[str, str] = {}

    def fake_call(_argv, *, env, **_kwargs):
        seen.update(env)
        return 0

    scoped(monkeypatch, matrix, "subprocess", call=fake_call)
    cell = matrix.build_cell(_cfg(), {"id": "gpt-oss-20b", "provider": "cborg"}, 1)
    results = tmp_path / "smoke"
    results.mkdir()

    matrix.run_cell(cell, results, results / "matrix.log", {})
    assert seen["OSPREY_BENCH_RESULTS_DIR"] == str(results.resolve())


def test_a_cell_its_provider_refused_is_not_done(tmp_path):
    """Resume runs it again: the VPN came back, or the gateway added the model."""
    summary = tmp_path / "m__seed1.json"
    assert not matrix.cell_is_done(summary)
    summary.write_text('{"setup_error": "als-apg refused m: 400"}')
    assert not matrix.cell_is_done(summary)
    summary.write_text('{"total": 3}')
    assert matrix.cell_is_done(summary)


def test_the_matrix_is_not_complete_while_a_cell_was_refused(tmp_path, monkeypatch):
    """A refused cell writes a summary with a setup error and nothing else. The
    driver must not log MATRIX_EXIT_0 then: the dashboard would call the run complete."""
    cfg = _cfg()
    results = tmp_path / "results"

    def refuse(cell, results_dir, log_path, extra_env):  # noqa: ARG001 - run_cell's signature
        (results_dir / cell.summary_json).write_text('{"setup_error": "p refused m: 403"}')
        return 2

    monkeypatch.setattr(matrix, "run_cell", refuse)
    rc = matrix.drive(
        cfg, results_dir=results, parallel=1, only=None, providers={"als-apg"}, extra_env={}
    )
    log = (results / "matrix.log").read_text()
    assert rc == 1
    assert "MATRIX_EXIT_0" not in log
    assert "MATRIX_EXIT_1" in log and "1 of 1 cell(s) did not run (claude-sonnet-4-6 seed1)" in log


def test_concurrent_cells_build_in_port_blocks_of_their_own(tmp_path, monkeypatch):
    """Cells are separate pytest runs, each pytest-xdist worker 0. On one block they
    share an artifact gallery, and one cell's focus call reaches the other's gallery
    and is refused (HTTP 401)."""
    cfg = _cfg()
    results = tmp_path / "results"
    running: dict[str, str] = {}  # summary file -> block, one per cell
    seen: list[set[str]] = []
    lock = threading.Lock()

    def fake_run_cell(cell, results_dir, log_path, extra_env):  # noqa: ARG001 - run_cell's signature
        with lock:
            running[cell.summary_json] = extra_env["OSPREY_E2E_PORT_BASE"]
        time.sleep(0.2)
        with lock:
            seen.append(set(running.values()))
            running.pop(cell.summary_json)
        (results_dir / cell.summary_json).write_text("{}")
        return 0

    monkeypatch.setattr(matrix, "run_cell", fake_run_cell)
    matrix.drive(cfg, results_dir=results, parallel=2, only=None, providers={"cborg"}, extra_env={})
    assert any(len(blocks) == 2 for blocks in seen), "both cells ran at once on distinct blocks"
    assert all(int(b) in matrix.CELL_PORT_BLOCKS[:2] for blocks in seen for b in blocks)


def test_every_cell_block_is_booked_against_port_reservations():
    """A reservation (the machine-switch tests reserve their IOC ports) must never
    land inside another running cell's block."""
    from osprey_connectors_tests._harness import _ports

    for block in matrix.CELL_PORT_BLOCKS:
        assert all(
            any(port in booked for booked in _ports.BOOKED_BLOCKS)
            for port in range(block, block + 1000)
        ), f"cell block {block} is not booked"


def test_more_parallel_cells_than_port_blocks_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="port block"):
        matrix.drive(
            _cfg(),
            results_dir=tmp_path,
            parallel=matrix.MAX_PARALLEL + 1,
            only=None,
            providers=None,
            extra_env={},
        )


# --- port blocks are a host resource ------------------------------------------


@contextmanager
def _held_elsewhere(block: int):
    """Hold *block*'s lock the way another matrix.py process would."""
    matrix.PORT_LOCK_DIR.mkdir(parents=True, exist_ok=True)
    with open(matrix.PORT_LOCK_DIR / f"{block}.lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def test_a_block_another_run_holds_is_skipped():
    """Two matrix.py runs on one host each counted blocks from the first, so their
    cells shared ports and refused each other's calls (HTTP 401)."""
    first = matrix.CELL_PORT_BLOCKS[0]
    with _held_elsewhere(first), matrix.claim_port_block() as block:
        assert block == matrix.CELL_PORT_BLOCKS[1]


def test_a_claimed_block_is_held_until_the_cell_ends():
    with matrix.claim_port_block() as first:
        with matrix.claim_port_block() as second:
            assert second != first
    with matrix.claim_port_block() as again:
        assert again == first


def test_a_claim_waits_while_every_block_is_held():
    released = threading.Event()
    with ExitStack() as stack:
        for block in matrix.CELL_PORT_BLOCKS:
            stack.enter_context(_held_elsewhere(block))
        # Set before the blocks are let go: a claim may succeed the moment
        # they are, before a set placed after the close would have run.
        timer = threading.Timer(0.3, lambda: (released.set(), stack.close()))
        timer.start()
        with matrix.claim_port_block(poll_s=0.05) as block:
            assert released.is_set()
            assert block in matrix.CELL_PORT_BLOCKS
        timer.join()


@pytest.mark.usefixtures("keys")
def test_drive_never_hands_out_a_block_another_run_holds(tmp_path, monkeypatch):
    held = matrix.CELL_PORT_BLOCKS[0]
    blocks: list[int] = []

    def fake_run_cell(cell, results_dir, log_path, extra_env):  # noqa: ARG001 - run_cell's signature
        blocks.append(int(extra_env["OSPREY_E2E_PORT_BASE"]))
        (results_dir / cell.summary_json).write_text("{}")
        return 0

    monkeypatch.setattr(matrix, "run_cell", fake_run_cell)
    with _held_elsewhere(held):
        matrix.drive(
            _cfg(), results_dir=tmp_path, parallel=2, only=None, providers=None, extra_env={}
        )
    assert blocks and held not in blocks


# --- a cell's pytest temporary roots go with the cell ---------------------------


@pytest.mark.usefixtures("keys")
@pytest.mark.parametrize("outcome", ["returns", "raises"])
def test_a_cell_removes_its_temporary_roots_on_every_exit(tmp_path, monkeypatch, outcome):
    """A red pytest run keeps its osprey-tests-* root (1-5 GB on the bench), and a
    benchmark cell is red whenever a model misses a test; a night of cells filled
    the host's disk."""
    temproot = tmp_path / "host-temp"
    temproot.mkdir()
    neighbour = temproot / "osprey-tests-another-run"
    neighbour.mkdir()
    monkeypatch.setenv("PYTEST_DEBUG_TEMPROOT", str(temproot))
    seen: dict[str, Path] = {}

    def fake_call(_argv, *, env, **_kwargs):
        root = Path(env["PYTEST_DEBUG_TEMPROOT"])
        seen["root"] = root
        (root / "osprey-tests-abc" / "popen-gw0").mkdir(parents=True)
        if outcome == "raises":
            raise KeyboardInterrupt
        return 1

    scoped(monkeypatch, matrix, "subprocess", call=fake_call)
    cell = matrix.build_cell(_cfg(), {"id": "gpt-oss-20b", "provider": "cborg"}, 1)
    results = tmp_path / "results"
    results.mkdir()
    if outcome == "raises":
        with pytest.raises(KeyboardInterrupt):
            matrix.run_cell(cell, results, results / "matrix.log", {})
    else:
        matrix.run_cell(cell, results, results / "matrix.log", {})

    assert seen["root"].parent == temproot
    assert not seen["root"].exists()
    assert neighbour.is_dir()


# --- catalog facts: what a cell's provider entry says about the served model ----


def _vllm_cfg(provider_extra: dict | None = None) -> matrix.MatrixConfig:
    return matrix.MatrixConfig(
        providers={
            "vllm": {
                "base_url": "http://127.0.0.1:8000/v1",
                "keyless": True,
                "protocol": "openai",
                "judge": {"via": "als-apg", "model": "claude-haiku-5-5"},
                **(provider_extra or {}),
            },
            "als-apg": {
                "base_url": GATEWAY_ORIGIN,
                "key_env": "ALS_APG_API_KEY",
                "protocol": "anthropic",
            },
        },
        models=[{"id": "kolibri-1", "provider": "vllm"}],
        defaults={"seeds": 1},
    )


def test_a_cell_carries_the_catalog_facts_its_provider_entry_declares():
    cfg = _vllm_cfg({"context_window": 131072, "supports_images": True})
    cell = matrix.build_cell(cfg, cfg.models[0], 1)
    overlay = json.loads(matrix.cell_env(cell)["OSPREY_E2E_CATALOG_OVERLAY"])
    assert overlay == {"context_window": 131072, "supports_images": True}


def test_a_model_row_overrides_its_providers_catalog_facts():
    """One vLLM provider serves models with different windows, one row each."""
    cfg = _vllm_cfg({"context_window": 131072, "supports_images": True})
    row = {"id": "qwen4-35b", "provider": "vllm", "context_window": 262144}
    overlay = json.loads(
        matrix.cell_env(matrix.build_cell(cfg, row, 1))["OSPREY_E2E_CATALOG_OVERLAY"]
    )
    assert overlay == {"context_window": 262144, "supports_images": True}


def test_a_cell_with_no_catalog_facts_blanks_the_overlay():
    """Blank rather than absent: run_cell copies the shell, and a stale overlay would ride along."""
    cfg = _vllm_cfg()
    env = matrix.cell_env(matrix.build_cell(cfg, cfg.models[0], 1))
    assert env["OSPREY_E2E_CATALOG_OVERLAY"] == ""


@pytest.mark.parametrize(
    "fact",
    [
        {"context_window": 0},
        {"context_window": "131072"},
        {"context_window": True},
        {"supports_images": "yes"},
        {"supports_images": None},
    ],
)
def test_a_malformed_catalog_fact_is_refused_before_any_cell_runs(fact):
    cfg = _vllm_cfg(fact)
    with pytest.raises(ValueError, match=next(iter(fact))):
        matrix.build_cell(cfg, cfg.models[0], 1)


def test_the_dry_run_plan_names_a_cells_catalog_facts():
    cfg = _vllm_cfg({"context_window": 131072})
    (line,) = matrix.plan_lines(cfg, None)
    assert "context_window=131072" in line
    (plain,) = matrix.plan_lines(_vllm_cfg(), None)
    assert "context_window" not in plain
