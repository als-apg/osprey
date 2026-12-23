"""Benchmark-lane and run-set tests (scripts/benchmark, tests/e2e lane markers).

Every in-scope e2e test declares one lane:

  * ``agentic`` — an agentic test, with its tier and plain-words description
    (tests/e2e/agentic_tiers.py); the board runs these and only these;
  * ``harness_benchmark`` — an agent may run, but the assertion is OSPREY's.

Lane membership is declared by pytest markers on the e2e tests; each matrix
cell re-derives a ``*.lanes.json`` manifest from live collection (conftest's
``OSPREY_E2E_LANES`` hook), and the dashboard joins outcomes against it. Three
invariants keep the board trustworthy:

  1. every in-scope e2e test carries exactly one lane marker — gated by
     ``check_e2e_coverage.py --check-lanes`` (also run at matrix-cell startup);
  2. a cell runs exactly the in-scope agentic tests, first attempt only;
  3. the dashboard's tier join handles both test-id formats and never mistakes
     a lane manifest for a run summary.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
from tests._coverage_handoff import without_coverage_handoff
from tests._scoped_stdlib import scoped

_REPO = Path(__file__).resolve().parents[2]
_BENCH = _REPO / "scripts" / "benchmark"
_CONFIG = _BENCH / "matrix_e2e_config.json"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _BENCH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# import-time required because scripts/ is not a package: the dashboard is
# loaded by path and registered in sys.modules so its dataclasses can resolve
# cls.__module__. The module object is what the tests below are written against.
dash = _load("matrix_dashboard")


class _Collections:
    """Each distinct collection of ``tests/e2e/`` run once, its result handed to every caller.

    Three slow tests below collect the suite with the same two argument lists,
    the in-scope suite and the board's run set, through three callers: the gate
    script's ``check_lanes``, ``tier_list.board_tests`` and the test's own
    ``collect``. This stands in for ``subprocess.run`` in each of them (in the
    scripts as their module's ``subprocess`` attribute, never the process-global
    function), so each caller still builds its own command, environment and
    manifest path, and reads its own manifest. A collection is keyed by the
    command, the working directory and a digest of the environment the child
    gets, less :attr:`_PER_CALLER_ENV`, so a caller whose command or environment
    differs runs a collection of its own. The first call
    runs it for real, in a subprocess, and keeps its exit status, output and the
    lane manifest it wrote; a repeat gets the same, with the manifest written
    where that caller asked. A repeat of a collection could give it nothing else.

    The children start without coverage's hand-off: they collect test code.
    """

    #: What two callers' environments may differ in and still share one
    #: collection, because each names a per-test value of the same kind and a
    #: ``--collect-only`` child does not read it: the manifest path each caller
    #: names (the child writes there, nothing else reads it); the id pytest sets
    #: for the running test (read inside a test, never at import); and the two
    #: per-test directories ``tests/conftest.py``'s autouse fixtures point every
    #: test at, the bridge's plan directory (``writable_plan_dir_per_test``)
    #: and the record spool (``_isolate_spool_zone``), both resolved when
    #: something writes, which collecting does not. Any other difference, a
    #: caller's ``PYTEST_ADDOPTS`` or ``PYTHONPATH`` say, gets its own
    #: collection; a new per-test variable only costs the sharing.
    _PER_CALLER_ENV = frozenset(
        {"OSPREY_E2E_LANES", "PYTEST_CURRENT_TEST", "BLUESKY_SESSION_PLAN_DIR", "OSPREY_SPOOL_DIR"}
    )

    def __init__(self) -> None:
        self._runs: dict[tuple, tuple[subprocess.CompletedProcess, str | None]] = {}

    def run(self, cmd, *, cwd=None, env=None, **kwargs) -> subprocess.CompletedProcess:
        child_env = without_coverage_handoff(env)
        manifest = Path(child_env["OSPREY_E2E_LANES"])
        shared_env = sorted((k, v) for k, v in child_env.items() if k not in self._PER_CALLER_ENV)
        env_digest = hashlib.sha256(json.dumps(shared_env).encode()).hexdigest()
        key = (tuple(cmd), str(cwd), env_digest)
        # The shared run is bounded as base bounded each caller's own: the board
        # test's collection and the gate script's run both had 300 s, but the
        # first in-scope caller, ``check_lanes``, passes none.
        kwargs.setdefault("timeout", 300)
        if key not in self._runs:
            done = subprocess.run(cmd, cwd=cwd, env=child_env, **kwargs)
            text = manifest.read_text(encoding="utf-8") if manifest.exists() else None
            self._runs[key] = (done, text)
            return done
        done, text = self._runs[key]
        if text is not None:
            manifest.write_text(text, encoding="utf-8")
        return done


@pytest.fixture(scope="module")
def e2e_collections() -> _Collections:
    """The module's shared collections. Safe to share: a collection only reads the
    tree, and every caller gets its own copy of the manifest to read."""
    return _Collections()


def test_a_caller_whose_environment_differs_gets_a_collection_of_its_own(tmp_path):
    """The shared collections' control: same command, different environment, own run.

    The child writes two variables into the manifest. A second caller that
    differs only in the per-caller variables is handed the first run's result;
    one that adds a variable, or gives an existing one another value (a
    ``PYTEST_ADDOPTS`` among them), is run again and reads its own.
    """
    collections = _Collections()
    cmd = [
        sys.executable,
        "-c",
        "import os, pathlib; pathlib.Path(os.environ['OSPREY_E2E_LANES']).write_text("
        "os.environ['PYTEST_ADDOPTS'] + '|' + os.environ.get('LANE_PROBE', 'unset'))",
    ]

    def manifest_of(name: str, **extra: str) -> str:
        manifest = tmp_path / f"{name}.json"
        env = {**os.environ, "PYTEST_ADDOPTS": "-q", "OSPREY_E2E_LANES": str(manifest), **extra}
        collections.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
        return manifest.read_text(encoding="utf-8")

    assert manifest_of("first") == "-q|unset"
    assert manifest_of("per-caller", PYTEST_CURRENT_TEST="x", OSPREY_SPOOL_DIR="y") == "-q|unset"
    assert len(collections._runs) == 1, "a per-caller difference ran the collection again"
    assert manifest_of("added", LANE_PROBE="set") == "-q|set"
    assert manifest_of("other-value", LANE_PROBE="other") == "-q|other"
    assert manifest_of("other-addopts", PYTEST_ADDOPTS="-x") == "-x|unset"


# ---------------------------------------------------------------------------
# 1. The lane gate: every in-scope e2e test declares its lane
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_every_in_scope_e2e_test_declares_a_benchmark_lane(e2e_collections, monkeypatch, capsys):
    """``check_e2e_coverage.py --check-lanes`` must pass against the real suite.

    This is the CI half of the drift guard (the matrix runner runs the same
    gate per cell): a new e2e file cannot silently join the matrix scope
    without declaring whether its pass/fail measures model capability or
    harness integrity. Collection runs in a subprocess — never in-process
    (nested pytest against tests/e2e/ leaks registry state). The gate's
    ``main`` runs here in-process, its collection shared with the board test
    below; the script is run as the runner runs it too, on the argument that
    needs no collection, so its command line still has to work as a program.
    """
    gate = _load("check_e2e_coverage")
    excluded = {e["path"]: e["reason"] for e in json.loads(_CONFIG.read_text())["excluded_files"]}
    argv = [
        str(_BENCH / "check_e2e_coverage.py"),
        "--repo-root",
        str(_REPO),
        "--config",
        str(_CONFIG),
    ]
    program = subprocess.run(
        [sys.executable, *argv, "--print-run-args"],
        capture_output=True,
        text=True,
        timeout=300,
        env=without_coverage_handoff(),
    )
    assert program.returncode == 0, program.stderr
    assert program.stdout.splitlines() == gate.run_args(excluded)

    monkeypatch.setattr(gate, "subprocess", SimpleNamespace(run=e2e_collections.run))
    monkeypatch.setattr(sys, "argv", [*argv, "--check-lanes"])
    assert gate.main() == 0, (
        "lane gate failed — an in-scope e2e test is missing (or double-carries) its "
        "agentic/harness_benchmark marker:\n" + capsys.readouterr().err
    )


class TestLaneGateReadsTheCollectorsVerdict:
    """A collection that was refused cannot be scored from what it left behind.

    The manifest is written by a collection hook that runs even when collection
    itself was refused, so its presence says only that pytest got far enough to
    call the hook. The collector's own exit status is the verdict, and the gate
    reads it.

    Collection runs in a subprocess here too — the fake stands in for the gate
    module's ``subprocess`` attribute, never for ``subprocess.run`` itself,
    which is process-global.
    """

    _NODEID = "tests/e2e/test_stub.py::test_stub"

    def _violations(self, monkeypatch, returncode: int, stderr: str) -> list[str]:
        gate = _load("check_e2e_coverage")

        def _run(cmd, cwd=None, env=None, capture_output=False, text=False):  # noqa: ARG001 - subprocess.run is called with these by keyword
            Path(env["OSPREY_E2E_LANES"]).write_text(
                json.dumps({self._NODEID: {"lane": "agentic", "tier": 1}}), encoding="utf-8"
            )
            return subprocess.CompletedProcess(cmd, returncode, "", stderr)

        monkeypatch.setattr(gate, "subprocess", SimpleNamespace(run=_run))
        return gate.check_lanes(_REPO, {})

    def test_a_collection_that_succeeded_is_scored(self, monkeypatch):
        assert self._violations(monkeypatch, 0, "") == []

    def test_a_collection_that_failed_is_a_violation(self, monkeypatch):
        """A refusal during collection must not read as a clean suite."""
        violations = self._violations(monkeypatch, 4, "UsageError: no provider named")

        assert len(violations) == 1
        assert "rc=4" in violations[0]
        assert "UsageError: no provider named" in violations[0]


# ---------------------------------------------------------------------------
# 2. The board's run set: the agentic tests, first attempt only
# ---------------------------------------------------------------------------


def test_a_cell_selects_the_agentic_tests_with_reruns_off():
    """The selection a cell hands pytest, beside the exclusions."""
    gate = _load("check_e2e_coverage")
    args = gate.run_args({"tests/e2e/test_x.py": "why"})
    assert args == [
        "--ignore=tests/e2e/test_x.py",
        "-m",
        "agentic",
        "-p",
        "no:rerunfailures",
        "-o",
        "timeout_func_only=true",
        "-o",
        "junit_duration_report=call",
    ]


def test_the_timeout_and_the_reported_time_leave_out_a_fixture_wait(tmp_path):
    """A cell can queue for a host-wide stack lock in a fixture for longer than the
    per-test cap. Under the board's options that wait is neither a timeout scored
    against the model nor time reported as the model's."""
    (tmp_path / "test_wait.py").write_text(
        "import time\nimport pytest\n\n\n"
        "@pytest.fixture\ndef queue():\n    time.sleep(2)\n\n\n"
        "def test_task(queue):\n    pass\n"
    )

    def run(*options: str) -> tuple[int, float]:
        report = tmp_path / "junit.xml"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "test_wait.py", "-q", "-p", "no:cacheprovider"]
            + ["--timeout=1", "--timeout-method=signal", f"--junitxml={report}", *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
            env=without_coverage_handoff(),
        )
        case = ET.parse(report).getroot().find(".//testcase")
        return proc.returncode, float(case.get("time"))

    assert run()[0] != 0, "control: without the options the wait trips the timeout"
    code, reported = run("-o", "timeout_func_only=true", "-o", "junit_duration_report=call")
    assert code == 0
    assert reported < 1.0


def _fixture_parameters(module: Path, name: str) -> list[str]:
    tree = ast.parse(module.read_text(encoding="utf-8"))
    function = next(n for n in ast.walk(tree) if getattr(n, "name", None) == name)
    return [a.arg for a in function.args.args]


def test_the_plan_stack_holds_the_host_lock_until_it_is_torn_down():
    """Its project name and ports are fixed, so the deploy fixture must depend on
    the lock's fixture: pytest then tears the stack down before releasing it."""
    module = _REPO / "tests" / "e2e" / "test_plan_stack_agentic.py"
    assert "_host_stack_turn" in _fixture_parameters(module, "deployed_scan_stack")
    source = ast.get_source_segment(
        module.read_text(encoding="utf-8"),
        next(
            n
            for n in ast.walk(ast.parse(module.read_text(encoding="utf-8")))
            if getattr(n, "name", None) == "_host_stack_turn"
        ),
    )
    assert "host_stack_lock(STACK_LOCK)" in source


class TestBoardImagesGate:
    """A full cell refuses to start unless the images it needs were built at this
    revision. The runtime and git are stood in for; no container is touched."""

    ENTRIES: ClassVar = [
        {"image": "va:latest", "override_env": "BOARD_TEST_VA_IMAGE", "build": "b1"},
        {"image": "ioc:latest", "build": "b2"},
    ]

    @pytest.fixture
    def gate(self, monkeypatch):
        gate = _load("check_e2e_coverage")
        ids = {"va:latest": "sha:va", "ioc:latest": "sha:ioc"}
        monkeypatch.setattr(gate, "_image_id", ids.get)
        monkeypatch.setattr(gate, "_revision", lambda _root: "rev1")
        monkeypatch.delenv("BOARD_TEST_VA_IMAGE", raising=False)
        gate.test_ids = ids
        return gate

    def test_recorded_images_at_this_revision_pass(self, gate, tmp_path):
        stamp = tmp_path / "stamp.json"
        assert gate.record_board_images(_REPO, self.ENTRIES, stamp) == []
        assert gate.check_board_images(_REPO, self.ENTRIES, stamp) == []

    def test_a_missing_image_is_named_with_the_build_command(self, gate, tmp_path):
        stamp = tmp_path / "stamp.json"
        gate.record_board_images(_REPO, self.ENTRIES, stamp)
        del gate.test_ids["ioc:latest"]
        problems = gate.check_board_images(_REPO, self.ENTRIES, stamp)
        assert len(problems) == 1
        assert "ioc:latest is not on this host" in problems[0]
        assert gate.BUILD_IMAGES_COMMAND in problems[0]

    def test_an_image_nobody_recorded_is_refused(self, gate, tmp_path):
        problems = gate.check_board_images(_REPO, self.ENTRIES, tmp_path / "none.json")
        assert len(problems) == 2

    def test_an_image_rebuilt_since_the_record_is_refused(self, gate, tmp_path):
        stamp = tmp_path / "stamp.json"
        gate.record_board_images(_REPO, self.ENTRIES, stamp)
        gate.test_ids["va:latest"] = "sha:other"
        problem = gate.check_board_images(_REPO, self.ENTRIES, stamp)[0]
        assert "va:latest was not built at this checkout's revision" in problem
        assert gate.BUILD_IMAGES_COMMAND in problem

    def test_images_from_another_revision_are_refused(self, gate, tmp_path, monkeypatch):
        stamp = tmp_path / "stamp.json"
        gate.record_board_images(_REPO, self.ENTRIES, stamp)
        monkeypatch.setattr(gate, "_revision", lambda _root: "rev2")
        problems = gate.check_board_images(_REPO, self.ENTRIES, stamp)
        assert "built at rev1" in problems[0] and "this checkout is rev2" in problems[0]

    def test_a_runtime_too_busy_to_answer_is_not_a_missing_image(self, gate, tmp_path, monkeypatch):
        """Parallel builds hold the image store's lock; an inspect that outlasts its
        limit then said "not on this host" and sent the operator off to rebuild."""
        stamp = tmp_path / "stamp.json"
        gate.record_board_images(_REPO, self.ENTRIES, stamp)

        def busy(image):
            raise gate.ImageStoreBusy(image)

        monkeypatch.setattr(gate, "_image_id", busy)
        problems = gate.check_board_images(_REPO, self.ENTRIES, stamp)
        assert len(problems) == 2
        for problem in problems:
            assert "did not answer" in problem
            assert "not on this host" not in problem
            assert gate.BUILD_IMAGES_COMMAND not in problem

    def test_a_slow_inspect_is_asked_again_before_it_counts_as_busy(self, monkeypatch):
        gate = _load("check_e2e_coverage")
        calls: list[float] = []

        def slow_then_answers(argv, *, timeout, **_kwargs):
            calls.append(timeout)
            if len(calls) == 1:
                raise subprocess.TimeoutExpired(argv, timeout)
            return SimpleNamespace(returncode=0, stdout="sha:va\n")

        scoped(monkeypatch, gate, "subprocess", run=slow_then_answers)
        assert gate._image_id("va:latest") == "sha:va"
        assert len(calls) == 2

    def test_an_inspect_that_never_answers_raises_busy(self, monkeypatch):
        gate = _load("check_e2e_coverage")

        def never(argv, *, timeout, **_kwargs):
            raise subprocess.TimeoutExpired(argv, timeout)

        scoped(monkeypatch, gate, "subprocess", run=never)
        with pytest.raises(gate.ImageStoreBusy):
            gate._image_id("va:latest")

    def test_the_override_variable_names_the_image_to_check(self, gate, tmp_path, monkeypatch):
        monkeypatch.setenv("BOARD_TEST_VA_IMAGE", "side:build")
        gate.test_ids["side:build"] = "sha:side"
        stamp = tmp_path / "stamp.json"
        gate.record_board_images(_REPO, self.ENTRIES, stamp)
        assert "side:build" in json.loads(stamp.read_text())["images"]

    def test_a_cell_hands_the_gate_its_selection(self):
        runner = (_BENCH / "run_e2e_for_model.sh").read_text(encoding="utf-8")
        assert '--check-board-images --select "${OSPREY_BENCH_SELECT:-}"' in runner

    @pytest.mark.parametrize(
        ("collected", "code", "needed"),
        [
            ("tests/e2e/test_switch.py::test_a\ntests/e2e/test_b.py::test_b\n", 0, True),
            ("tests/e2e/test_b.py::test_b\n", 0, False),
            ("", 5, False),
            ("", 4, True),
        ],
        ids=["reaches-a-test-that-needs-them", "reaches-none", "matches-nothing", "collector-died"],
    )
    def test_a_smoke_selection_meets_the_gate_only_when_it_needs_the_images(
        self, monkeypatch, collected, code, needed
    ):
        gate = _load("check_e2e_coverage")

        def _run(cmd, **_kwargs):
            assert cmd[-2:] == ["-k", "chosen"]
            return subprocess.CompletedProcess(cmd, code, collected, "")

        monkeypatch.setattr(gate, "subprocess", SimpleNamespace(run=_run))
        cfg = {
            "excluded_files": [],
            "board_images": [{"needed_by": ["tests/e2e/test_switch.py"]}],
        }
        assert gate.selection_needs_images(_REPO, cfg, "chosen") is needed


def test_the_config_names_the_images_the_fixtures_require():
    """The config cannot drift from what the switch module's fixtures fail on."""
    from tests.fixtures import bench_ioc
    from tests.va.e2e import _image as va_image

    entries = {e["image"]: e for e in json.loads(_CONFIG.read_text())["board_images"]}
    assert entries[va_image.DEFAULT_IMAGE]["build"] == va_image.BUILD_COMMAND
    assert entries[va_image.DEFAULT_IMAGE]["override_env"] == va_image.IMAGE_ENV
    assert entries[bench_ioc.IMAGE]["build"] == bench_ioc.BUILD_COMMAND


def test_the_cell_runner_takes_its_selection_from_the_gate_script():
    """One source for the selection: the runner splices the script's output in."""
    runner = (_BENCH / "run_e2e_for_model.sh").read_text(encoding="utf-8")
    assert "--print-run-args" in runner
    assert "$RUN_ARGS" in runner


@pytest.mark.slow
def test_the_board_collects_every_in_scope_agentic_test_and_nothing_else(tmp_path, e2e_collections):
    """Collected with the board's own arguments, the run set is the in-scope
    tests whose manifest entry is agentic with a tier — no harness check, no
    model-free floor — and every one of them is there."""
    gate = _load("check_e2e_coverage")
    excluded = {e["path"]: e["reason"] for e in json.loads(_CONFIG.read_text())["excluded_files"]}

    def collect(manifest: Path, args: list[str]) -> dict:
        proc = e2e_collections.run(
            [sys.executable, "-m", "pytest", "tests/e2e/", "--collect-only", "-q"]
            + ["-p", "no:cacheprovider", "-o", "addopts=", "--assert=plain", *args],
            cwd=_REPO,
            env={**os.environ, "OSPREY_E2E_LANES": str(manifest)},
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert proc.returncode == 0, proc.stdout[-800:] + proc.stderr[-800:]
        return json.loads(manifest.read_text())

    in_scope = collect(tmp_path / "scope.json", [f"--ignore={p}" for p in excluded])
    selected = collect(tmp_path / "board.json", gate.run_args(excluded))
    agentic = {n for n, e in in_scope.items() if e["lane"] == "agentic"}
    assert set(selected) == agentic
    assert all(selected[n]["tier"] in (1, 2) for n in selected)
    switch = {n for n in selected if "test_target_switch_agentic.py" in n}
    assert len(switch) == 3, "the machine-switch tests are on the board"


# ---------------------------------------------------------------------------
# 3. Dashboard tier join
# ---------------------------------------------------------------------------

_NODEID = "tests/e2e/claude_code/test_sdk_workflows.py::TestClaudeCodeSDKIntegration::test_a"
_JUNIT = "tests.e2e.claude_code.test_sdk_workflows.TestClaudeCodeSDKIntegration::test_a"
_META = {"lane": "agentic", "tier": 1, "title": "t", "asks": "a", "passes_if": "p"}


def test_load_tiers_joins_manifest_nodeids_to_junit_names(tmp_path):
    """A tier recorded under the pytest NODEID must be found for the same test
    named in JUnit dotted-classname form — the two formats the dashboard
    ingests (live stream vs completed summary)."""
    (tmp_path / "m__seed1.lanes.json").write_text(json.dumps({_NODEID: _META}))
    tiers = dash.load_tiers(str(tmp_path))
    assert tiers[dash.canon_name(_NODEID)]["tier"] == 1
    assert tiers[dash.canon_name(_JUNIT)]["title"] == "t"


def test_a_result_takes_its_tier_from_the_manifest_or_its_own_record():
    tiers = {dash.canon_name(_NODEID): _META}
    assert dash.tier_of({"name": _JUNIT}, tiers) == 1
    assert dash.tier_of({"name": "tests.e2e.test_y::test_y", "tier": 2}, tiers) == 2
    assert dash.tier_of({"name": "tests.e2e.test_y::test_y"}, tiers) is None


def test_conclusive_where_scores_only_the_selected_tests():
    """A tier's pass count covers its own tests only. Timeouts count against
    the denominator, skips never do."""
    other = "tests/e2e/test_other.py::test_h"
    cell = {
        "tests": [
            {"name": _JUNIT, "outcome": "passed"},
            {"name": _NODEID.replace("test_a", "test_b"), "outcome": "timeout"},
            {"name": other, "outcome": "passed"},
        ]
    }
    keep = {dash.canon_name(_NODEID), dash.canon_name(_NODEID.replace("test_a", "test_b"))}
    assert dash.conclusive_where(cell, keep.__contains__) == (1, 2)
    skipped_cell = {"tests": [{"name": _JUNIT, "outcome": "skipped"}]}
    assert dash.conclusive_where(skipped_cell, keep.__contains__) == (0, 0)


def test_load_skips_lane_manifests_in_results_dir(tmp_path):
    """``load()`` globs ``*__seed*.json`` — a ``*__seed1.lanes.json`` manifest
    matches that glob and must be skipped, not parsed as a run summary (it has
    no 'model' key and used to crash the dashboard)."""
    (tmp_path / "m__seed1.lanes.json").write_text(json.dumps({_NODEID: _META}))
    (tmp_path / "m__seed1.json").write_text(
        json.dumps(
            {
                "model": "m",
                "seed": 1,
                "passed": 1,
                "failed": 0,
                "timeout": 0,
                "skipped": 0,
                "errors": 0,
                "total": 1,
                "tests": [{"name": _JUNIT, "outcome": "passed", "duration_s": 1.0}],
            }
        )
    )
    runs = dash.load(str(tmp_path))
    assert set(runs) == {("m", 1)}


def test_load_tiers_ignores_manifests_from_before_the_tiers(tmp_path):
    """A manifest of bare lane strings (results that predate the tiers) yields
    no tiers, which the dashboard renders as one untiered section."""
    (tmp_path / "m__seed1.lanes.json").write_text(json.dumps({_NODEID: "agentic"}))
    assert dash.load_tiers(str(tmp_path)) == {}
    assert dash.load_tiers(str(tmp_path / "missing")) == {}


# ---------------------------------------------------------------------------
# 4. A test that died in setup is not the model's
# ---------------------------------------------------------------------------


def test_the_summary_keeps_a_setup_error_an_error_whatever_its_text_says(tmp_path):
    """The worker's JUnit parser, run as the worker runs it, on a report whose
    setup error names a timeout."""
    runner = (_BENCH / "run_e2e_for_model.sh").read_text(encoding="utf-8")
    script = runner.split("<<'PYEOF'\n", 1)[1].split("\nPYEOF", 1)[0]
    (tmp_path / "summ.py").write_text(script)
    (tmp_path / "r.xml").write_text(
        '<testsuites><testsuite><testcase classname="tests.e2e.test_x" name="test_y" time="180">'
        '<error message="VA never answered: Timeout (&gt;180s) from pytest-timeout">x</error>'
        "</testcase></testsuite></testsuites>"
    )
    out = tmp_path / "s.json"
    subprocess.run(
        [sys.executable, str(tmp_path / "summ.py")],
        env={
            **without_coverage_handoff(),
            "MODEL": "m",
            "SEED": "1",
            "ROUTE": "r",
            "XML": str(tmp_path / "r.xml"),
            "JSON": str(out),
            "WALL": "1",
            "PYTEST_RC": "1",
        },
        check=True,
        capture_output=True,
    )
    summary = json.loads(out.read_text())
    assert (summary["errors"], summary["timeout"], summary["failed"]) == (1, 0, 0)
    assert summary["tests"][0]["outcome"] == "error"


def test_a_setup_error_scores_neither_a_pass_nor_a_failure():
    keep = {dash.canon_name(_NODEID)}.__contains__
    cell = {"tests": [{"name": _NODEID, "outcome": "error"}]}
    assert dash.conclusive_where(cell, keep) == (0, 0)
    passed = {"tests": [*cell["tests"], {"name": _JUNIT, "outcome": "passed"}]}
    assert dash.conclusive_where(passed, keep) == (1, 1)


# ---------------------------------------------------------------------------
# 5. A cell's start-of-run call to its model and judge
# ---------------------------------------------------------------------------


class TestCellPreflight:
    """Each cell asks its model and judge once before anything else. No network: the
    call is stood in for, and the delays are not waited out."""

    @staticmethod
    def _module():
        return _load("cell_preflight")

    def _check(self, replies: list[tuple[int | None, str]], key: str = "secret") -> tuple:
        calls = []

        def post(url, headers, body):
            calls.append((url, headers, body))
            return replies[min(len(calls) - 1, len(replies) - 1)]

        reason = self._module().check(
            "anthropic", "https://g/v1", key, "m", post=post, sleep=lambda _s: None
        )
        return reason, calls

    def test_an_answer_passes(self):
        reason, calls = self._check([(200, "")])
        assert reason is None
        assert calls[0][0] == "https://g/v1/messages"
        assert calls[0][2]["max_tokens"] <= 16

    @pytest.mark.parametrize(
        ("replies", "reason_prefix", "n_calls"),
        [
            pytest.param(
                [(400, "Invalid model name passed in model=m")],
                "400: Invalid model name",
                1,
                id="a-400-for-an-unserved-model-is-refused-at-once",
            ),
            pytest.param(
                [(400, json.dumps({"error": {"message": "model_not_found: m does not exist"}}))],
                "400: model_not_found",
                1,
                id="a-refusal-shaped-400-is-refused",
            ),
            pytest.param(
                [(403, "Access denied: IP address not recognized")],
                "403: Access denied",
                1,
                id="a-403-is-refused-at-once",
            ),
            pytest.param(
                [(503, "down")], "503", 3, id="a-5xx-that-outlasts-the-retries-is-a-refusal"
            ),
        ],
    )
    def test_a_refusal_is_named_after_its_status(self, replies, reason_prefix, n_calls):
        reason, calls = self._check(replies)
        assert reason.startswith(reason_prefix)
        assert len(calls) == n_calls

    def test_a_plain_400_is_not_a_refusal(self):
        """The shared rule (tests/e2e/refusals.py): a 400 that names no unserved model
        is the cell's own outcome, so the preflight lets the cell run."""
        body = json.dumps({"error": {"message": "prompt is too long: 210000 tokens > 200000"}})
        reason, calls = self._check([(400, body)])
        assert reason is None
        assert len(calls) == 1

    def test_the_preflight_decides_by_the_mid_session_rule(self):
        """One producer: what check() calls a refusal is what refusal_reason says with
        no model turn, for every status the rule distinguishes."""
        rule = self._module()._refusals().refusal_reason
        for status, text in [
            (400, "bad request"),
            (400, "Invalid model name"),
            (401, "no"),
            (404, "gone"),
            (409, "conflict"),
            (422, "unprocessable"),
            (429, "slow"),
            (503, "down"),
        ]:
            reason, _calls = self._check([(status, text)])
            expected = rule(status=status, text=text, model_turns=False)
            assert (reason is None) == (expected is None), (status, text)

    def test_a_rate_limit_is_retried_and_may_clear(self):
        reason, calls = self._check([(429, "slow"), (200, "")])
        assert reason is None
        assert len(calls) == 2

    def test_no_response_is_named_unreachable(self):
        assert self._check([(None, "nodename not known")])[0].startswith("unreachable")

    def test_the_key_never_reaches_the_reason(self):
        assert "secret" not in self._check([(403, "your key secret is bad")])[0]

    def test_the_reason_is_the_providers_words_without_the_callers_address(self):
        body = json.dumps(
            {"error": {"message": "Access denied: IP address 2001:5a8:47c3::36b8 no"}}
        )
        assert self._check([(403, body)])[0] == "403: Access denied: IP address <address> no"
        body = json.dumps({"error": {"message": "IP address 10.1.2.3 is not recognized"}})
        assert "10.1.2.3" not in self._check([(403, body)])[0]

    def test_the_start_check_and_the_mid_session_path_share_one_scrubber(self):
        """LiteLLM-style auth text through the start-of-cell path: the status and the
        plain reason stay, the partial key, the hash and the address go."""
        body = json.dumps(
            {
                "error": {
                    "message": "Authentication Error, Invalid proxy server token passed. "
                    "Received API Key = sk-...a7Qz, Key Hash (Token) ="
                    "fb3c0a8e1d2f4b5a6c7d8e9f0a1b2c3d4e5f60718293a4b5c6d7e8f9a0b1c2d3 from fe80::1"
                }
            }
        )
        reason = self._check([(401, body)])[0]
        assert reason.startswith("401: Authentication Error, Invalid proxy server token passed.")
        assert "a7Qz" not in reason and "fb3c0a8e" not in reason and "fe80" not in reason

    def test_a_missing_prerequisite_is_recorded_as_the_cells_setup_error(self, tmp_path):
        out = tmp_path / "cell.json"
        code = self._module().main(
            ["--model", "m", "--seed", "1", "--provider", "p", "--route", "direct"]
            + ["--out", str(out), "--setup-error", "could not create the ARIEL database"]
        )
        assert code == 1
        assert json.loads(out.read_text())["setup_error"] == "could not create the ARIEL database"

    def test_a_full_cell_stops_when_its_logbook_cannot_be_provisioned(self):
        runner = (_BENCH / "run_e2e_for_model.sh").read_text(encoding="utf-8")
        gate = runner[runner.index('if [ -n "$ARIEL_PROBLEM" ]') :]
        assert '--setup-error "$ARIEL_PROBLEM"' in gate.split("fi\n", 1)[0]
        assert runner.index('if [ -n "$ARIEL_PROBLEM" ]') < runner.index(
            '"$PY" -m pytest tests/e2e/'
        )
        assert "will skip/gate" not in runner

    def test_the_openai_route_calls_chat_completions(self):
        url, headers, _body = self._module()._request("openai", "http://h/v1/", "", "m")
        assert url == "http://h/v1/chat/completions"
        assert headers == {}

    def test_a_refused_model_writes_the_summary_and_never_asks_the_judge(
        self, monkeypatch, tmp_path
    ):
        module = self._module()
        asked = []

        def check(_proto, _base, _key, model):
            asked.append(model)
            return "400: Invalid model name"

        monkeypatch.setattr(module, "check", check)
        monkeypatch.setenv("ALS_APG_BASE_URL", "https://g")
        out = tmp_path / "cell.json"
        code = module.main(
            ["--model", "m", "--seed", "1", "--provider", "als-apg", "--route", "direct"]
            + ["--judge", "j", "--out", str(out)]
        )
        assert code == 1
        assert asked == ["m"]
        summary = json.loads(out.read_text())
        assert summary["setup_error"] == "als-apg refused m: 400: Invalid model name"
        assert summary["total"] == 0

    def test_a_refused_judge_stops_the_cell_too(self, monkeypatch, tmp_path):
        module = self._module()
        monkeypatch.setattr(
            module, "check", lambda _p, _b, _k, model: "403: no" if model == "j" else None
        )
        monkeypatch.setenv("ALS_APG_BASE_URL", "https://g")
        out = tmp_path / "cell.json"
        code = module.main(
            ["--model", "m", "--seed", "1", "--provider", "cborg", "--route", "proxy"]
            + ["--judge", "j", "--out", str(out)]
        )
        assert code == 1
        assert json.loads(out.read_text())["setup_error"] == "judge refused j: 403: no"

    def test_a_cell_runs_it_before_anything_else(self):
        runner = (_BENCH / "run_e2e_for_model.sh").read_text(encoding="utf-8")
        assert runner.index("cell_preflight.py") < runner.index("per-cell ARIEL database")

    def test_the_free_gates_run_before_the_paid_call(self):
        """The preflight spends a model call and a judge call; the local lane and
        image gates cost nothing, so a cell they refuse never pays for the probe."""
        runner = (_BENCH / "run_e2e_for_model.sh").read_text(encoding="utf-8")
        preflight = runner.index("cell_preflight.py")
        assert runner.index("--check-lanes") < preflight
        assert runner.index("--check-board-images") < preflight


def test_the_docs_tier_list_matches_the_tests_markers():
    """The docs page's per-tier list is generated from the agentic markers; a marker
    edited without regenerating it fails here, in every run (it reads source, no
    collection)."""
    tier_list = _load("tier_list")
    fragment = tier_list.FRAGMENT.read_text(encoding="utf-8")
    assert fragment == tier_list.render(tier_list.source_tests()), (
        "the docs tier list is stale: run scripts/benchmark/tier_list.py"
    )


@pytest.mark.slow
def test_the_source_reading_agrees_with_live_collection(e2e_collections, monkeypatch):
    """Reading the markers from source must find what collecting the board's run set
    finds, so a marker spelled in a way source reading misses cannot drop out.
    The collection is the board test's, shared through ``e2e_collections``."""
    tier_list = _load("tier_list")
    monkeypatch.setattr(tier_list, "subprocess", SimpleNamespace(run=e2e_collections.run))

    def key(test):
        return (test["tier"], test["title"], test["asks"], test["passes_if"])

    collected = sorted({key(t) for t in tier_list.board_tests()})
    assert sorted(key(t) for t in tier_list.source_tests()) == collected


def test_the_tier_list_renders_one_collapsed_section_per_tier():
    tier_list = _load("tier_list")
    tests = [
        {"tier": 2, "title": "Hard", "asks": "Why?", "passes_if": "says why"},
        {"tier": 1, "title": "B task", "asks": "Read *this*", "passes_if": "the value"},
        {"tier": 1, "title": "A task", "asks": "x | y", "passes_if": "z"},
    ]
    text = tier_list.render(tests)
    assert ".. dropdown:: Tier 1 · 2 tests" in text and ".. dropdown:: Tier 2 · 1 tests" in text
    assert text.index("**A task**") < text.index("**B task**") < text.index("**Hard**")
    assert "Read \\*this\\*" in text and "x \\| y" in text
    shown = text.split("\n\n", 1)[1]  # past the generator's comment
    assert ".py" not in shown


def test_a_cell_runs_single_worker_and_provisions_in_its_own_block():
    """A cell's port block holds one pytest worker; the logbook provisioning project
    builds in the same block, never on the default one a host's deployment holds."""
    runner = (_BENCH / "run_e2e_for_model.sh").read_text(encoding="utf-8")
    pytest_call = runner[runner.index('"$PY" -m pytest tests/e2e/') :].split("--junitxml", 1)[0]
    assert " -n " not in pytest_call and "--numprocesses" not in pytest_call
    provisioning = runner[runner.index('init "$PROV_DIR/prov"') :].split("then", 1)[0]
    assert '--set "port_base=${OSPREY_E2E_PORT_BASE:-25000}"' in provisioning
    gate = _load("check_e2e_coverage")
    assert "-n" not in gate.run_args({})
