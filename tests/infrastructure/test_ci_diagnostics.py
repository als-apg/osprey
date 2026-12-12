"""The survivable-diagnostics writer and its reader.

The whole point of this machinery is to leave a usable record behind when the
process is killed rather than exiting — a wedged xdist worker, a step timeout,
a runner OOM. So the properties under test are all about what survives:
every event is on disk *before* the next test starts, and the reader tolerates
the half-written final line a SIGKILL leaves.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from osprey_connectors_tests._harness import ci_diagnostics
from osprey_connectors_tests._harness.ci_diagnostics import (
    CONTAINER_SNAPSHOT_PLUGIN,
    CONTAINER_SNAPSHOT_SUBDIR,
    ENV_DIR,
    ENV_E2E_RUNTIME,
    ENV_STACK_TIMEOUT,
    RECORDER_PLUGIN,
    ContainerSnapshots,
    DiagnosticsRecorder,
    recorder_from_env,
    register_container_snapshots,
    register_recorder,
    snapshot_label_filters,
    worker_id,
    worker_index,
)
from osprey_connectors_tests._paths import TESTS_ROOT as _HARNESS_ROOT
from tests._by_path import load_module
from tests._live import wait_until
from tests._nested_pytest import outer_run_free_env, run_nested_pytest
from tests._scoped_stdlib import scoped

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUMMARY = _REPO_ROOT / "scripts" / "ci" / "diag_summary.py"


def _load_summary():
    """Import the reader by path — it is a standalone script, not a package."""
    return load_module("diag_summary", _SUMMARY, register=True)


# ===================================================================
# Env gating
# ===================================================================


def test_recorder_from_env_is_none_when_unset(monkeypatch):
    """Local runs must be untouched — no directory, no faulthandler timer."""
    monkeypatch.delenv(ENV_DIR, raising=False)
    assert recorder_from_env() is None


def test_recorder_from_env_builds_recorder_when_set(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "diag"))
    recorder = recorder_from_env()
    assert isinstance(recorder, DiagnosticsRecorder)
    assert recorder.directory == tmp_path / "diag"


def test_worker_id_defaults_to_main(monkeypatch):
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    assert worker_id() == "main"


@pytest.mark.parametrize(
    ("worker", "expected"),
    [("gw0", 0), ("gw3", 3), ("gw12", 12), ("main", 0), ("gwx", 0)],
)
def test_worker_index_parses_the_xdist_number(monkeypatch, worker, expected):
    monkeypatch.setenv("PYTEST_XDIST_WORKER", worker)
    assert worker_index() == expected


def test_worker_index_defaults_to_zero(monkeypatch):
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    assert worker_index() == 0


def test_worker_id_follows_xdist(monkeypatch):
    """Per-worker filenames are what make a four-worker freeze readable."""
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw2")
    assert worker_id() == "gw2"


# ===================================================================
# Writing
# ===================================================================


def test_events_are_on_disk_before_stop(tmp_path):
    """The load-bearing property: a SIGKILL mid-run still leaves the record.

    Nothing may sit in a buffer waiting for a clean shutdown that never comes,
    so the assertions read the file while the recorder is still open.
    """
    recorder = DiagnosticsRecorder(tmp_path, worker="gw0", stack_timeout=None)
    recorder.start()
    recorder.record("start", nodeid="tests/test_a.py::test_one")

    events = _read_events(tmp_path / "events-gw0.jsonl")
    assert [e["event"] for e in events] == ["session_start", "start"]
    assert events[-1]["nodeid"] == "tests/test_a.py::test_one"
    recorder.stop()


def test_records_carry_worker_pid_and_monotonic_time(tmp_path):
    recorder = DiagnosticsRecorder(tmp_path, worker="gw1", stack_timeout=None)
    recorder.start()
    recorder.record("start", nodeid="tests/test_a.py::test_one")
    recorder.stop()

    event = _read_events(tmp_path / "events-gw1.jsonl")[-1]
    assert event["worker"] == "gw1"
    assert isinstance(event["pid"], int)
    assert isinstance(event["t"], float)


def test_stop_is_idempotent_and_records_session_end(tmp_path):
    recorder = DiagnosticsRecorder(tmp_path, worker="gw0", stack_timeout=None)
    recorder.start()
    recorder.stop()
    recorder.stop()

    events = _read_events(tmp_path / "events-gw0.jsonl")
    assert [e["event"] for e in events] == ["session_start", "session_end"]


def test_recording_after_stop_is_a_no_op(tmp_path):
    """pytest_unconfigure can land before a late hook; it must not raise."""
    recorder = DiagnosticsRecorder(tmp_path, worker="gw0", stack_timeout=None)
    recorder.start()
    recorder.stop()
    recorder.record("start", nodeid="tests/test_a.py::test_late")  # must not raise


def test_stack_dump_file_is_opened_when_timeout_set(tmp_path):
    """faulthandler must target a FILE, not stderr.

    A dump that exists only in the job log is lost the moment the job is
    cancelled and its log truncated — which is the case this whole module is
    for. The file is uploaded as an artifact regardless.
    """
    recorder = DiagnosticsRecorder(tmp_path, worker="gw3", stack_timeout=600)
    recorder.start()
    try:
        assert (tmp_path / "stacks-gw3.txt").exists()
    finally:
        recorder.stop()


def test_sampling_never_arms_the_c_level_watchdog(tmp_path, monkeypatch):
    """``dump_traceback_later`` must not be used, however tempting it is.

    Its watchdog walks every thread's frames without the GIL, so a sample that
    lands inside a parser building and discarding frames — which this suite does
    for minutes at a time, in PyYAML, ruamel and Jinja2 — reads a frame that is
    being freed and kills the process. That crashed real workers on three
    consecutive CI runs, which xdist reported as ``node down: Not properly
    terminated``. The module docstring has the full chain.
    """
    import faulthandler

    called: list[object] = []
    monkeypatch.setattr(faulthandler, "dump_traceback_later", lambda *a, **k: called.append(a))

    recorder = DiagnosticsRecorder(tmp_path, worker="gw0", stack_timeout=0.01)
    recorder.start()
    try:
        time.sleep(0.1)
    finally:
        recorder.stop()

    assert called == [], "the GIL-free faulthandler watchdog must never be armed"


def test_sampler_writes_dumps_on_its_interval(tmp_path):
    """The thread must actually produce dumps, not merely exist."""
    recorder = DiagnosticsRecorder(tmp_path, worker="gw0", stack_timeout=0.01)
    recorder.start()
    try:
        stacks = tmp_path / "stacks-gw0.txt"
        wait_until(
            lambda: "Thread" in stacks.read_text(), timeout=5.0, interval=0.02, what="a dump"
        )
    finally:
        recorder.stop()

    assert "Thread" in (tmp_path / "stacks-gw0.txt").read_text()


def test_stop_shuts_the_sampler_down(tmp_path):
    """No thread may outlive the recorder and write into a closed file."""
    recorder = DiagnosticsRecorder(tmp_path, worker="gw0", stack_timeout=0.01)
    recorder.start()
    sampler = recorder._sampler
    assert sampler is not None and sampler.is_alive()

    recorder.stop()

    sampler.join(timeout=5.0)
    assert not sampler.is_alive()


def test_no_stack_file_when_timeout_disabled(tmp_path):
    recorder = DiagnosticsRecorder(tmp_path, worker="gw3", stack_timeout=None)
    recorder.start()
    recorder.stop()
    assert not (tmp_path / "stacks-gw3.txt").exists()


def test_stack_timeout_read_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DIR, str(tmp_path))
    monkeypatch.setenv(ENV_STACK_TIMEOUT, "45")
    assert recorder_from_env().stack_timeout == 45.0


def test_stack_timeout_of_zero_disables_dumping(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DIR, str(tmp_path))
    monkeypatch.setenv(ENV_STACK_TIMEOUT, "0")
    assert recorder_from_env().stack_timeout is None


def test_directory_is_created(tmp_path):
    target = tmp_path / "nested" / "diag"
    recorder = DiagnosticsRecorder(target, worker="gw0", stack_timeout=None)
    recorder.start()
    recorder.stop()
    assert target.is_dir()


# ===================================================================
# Reading
# ===================================================================


def test_summary_names_the_in_flight_test_per_worker(tmp_path):
    """The question a frozen lane needs answered: what was each worker inside?"""
    _write_jsonl(
        tmp_path / "events-gw0.jsonl",
        [
            {"event": "start", "nodeid": "tests/test_a.py::done", "worker": "gw0"},
            {"event": "finish", "nodeid": "tests/test_a.py::done", "worker": "gw0"},
            {"event": "start", "nodeid": "tests/test_a.py::wedged", "worker": "gw0"},
        ],
    )
    _write_jsonl(
        tmp_path / "events-gw1.jsonl",
        [{"event": "start", "nodeid": "tests/test_b.py::also_wedged", "worker": "gw1"}],
    )

    stalled = _load_summary().stalled_tests(tmp_path)
    assert stalled == {
        "gw0": "tests/test_a.py::wedged",
        "gw1": "tests/test_b.py::also_wedged",
    }


def test_summary_reports_no_stall_when_every_test_finished(tmp_path):
    _write_jsonl(
        tmp_path / "events-gw0.jsonl",
        [
            {"event": "start", "nodeid": "tests/test_a.py::one", "worker": "gw0"},
            {"event": "finish", "nodeid": "tests/test_a.py::one", "worker": "gw0"},
            {"event": "session_end", "worker": "gw0"},
        ],
    )
    assert _load_summary().stalled_tests(tmp_path) == {}


def test_summary_tolerates_a_truncated_final_line(tmp_path):
    """A SIGKILL lands mid-`write`, so the last line is routinely half a record.

    Losing the whole report to one malformed line would defeat the purpose.
    """
    path = tmp_path / "events-gw0.jsonl"
    _write_jsonl(path, [{"event": "start", "nodeid": "tests/test_a.py::wedged", "worker": "gw0"}])
    with path.open("a") as handle:
        handle.write('{"event": "fin')  # killed mid-write

    assert _load_summary().stalled_tests(tmp_path) == {"gw0": "tests/test_a.py::wedged"}


def test_summary_handles_a_missing_directory(tmp_path):
    assert _load_summary().stalled_tests(tmp_path / "absent") == {}


def test_summary_renders_a_report_naming_the_stalled_test(tmp_path):
    _write_jsonl(
        tmp_path / "events-gw0.jsonl",
        [{"event": "start", "nodeid": "tests/test_a.py::wedged", "worker": "gw0"}],
    )
    report = _load_summary().render_report(tmp_path)
    assert "gw0" in report
    assert "tests/test_a.py::wedged" in report


def test_summary_report_says_so_when_nothing_stalled(tmp_path):
    _write_jsonl(
        tmp_path / "events-gw0.jsonl",
        [
            {"event": "start", "nodeid": "tests/test_a.py::one", "worker": "gw0"},
            {"event": "finish", "nodeid": "tests/test_a.py::one", "worker": "gw0"},
        ],
    )
    report = _load_summary().render_report(tmp_path)
    assert "no stalled" in report.lower()


def test_summary_report_distinguishes_an_empty_run(tmp_path):
    """An empty directory means the suite never started — not "all clear"."""
    report = _load_summary().render_report(tmp_path)
    assert "never started" in report.lower()


def test_summary_report_flags_an_all_worker_stall(tmp_path):
    """Every worker stalling at once is the runner-stall signature.

    Worth calling out by name: it is the difference between "one of our tests
    deadlocks" and "the VM went away", and it decides whether a rerun is
    legitimate or a papering-over.
    """
    for worker in ("gw0", "gw1"):
        _write_jsonl(
            tmp_path / f"events-{worker}.jsonl",
            [{"event": "start", "nodeid": f"tests/test_{worker}.py::t", "worker": worker}],
        )
    report = _load_summary().render_report(tmp_path)
    assert "all workers" in report.lower()
    assert "runner stalling" in report.lower()


# ===================================================================
# Round trip
# ===================================================================


def test_writer_output_is_readable_by_the_summary(tmp_path):
    """Writer and reader are separate modules; pin that they still agree."""
    recorder = DiagnosticsRecorder(tmp_path, worker="gw0", stack_timeout=None)
    recorder.start()
    recorder.record("start", nodeid="tests/test_a.py::finished")
    recorder.record("finish", nodeid="tests/test_a.py::finished")
    recorder.record("start", nodeid="tests/test_a.py::wedged")

    assert _load_summary().stalled_tests(tmp_path) == {"gw0": "tests/test_a.py::wedged"}
    recorder.stop()


# ===================================================================
# Container snapshots at the moment of failure
# ===================================================================

# The fake engine lists these containers only while the flag file exists — the
# stand-in for a stack a module fixture has brought up and not yet torn down.
_FAKE_ENGINE_SCRIPT = """#!/bin/sh
printf '%s\\n' "$*" >> {calls}
up() {{ [ -e {flag} ]; }}
case "$1" in
  ps)
    if [ "$2" = "-aq" ]; then
      if up; then printf 'c1\\nc2\\n'; fi
    else
      echo "CONTAINER ID   NAMES"
      if up; then printf 'c1   fake-c1\\nc2   fake-c2\\n'; fi
    fi
    ;;
  logs)
    {logs}
    ;;
  inspect)
    case "$3" in
      '{{{{.Name}}}}') echo "/fake-$4" ;;
      '{{{{json .State.Health}}}}')
        if [ "$4" = c1 ]; then echo '{{"Status":"healthy"}}'; else echo null; fi
        ;;
      *) echo "/fake-$4 image=fake status=running exit=0 oomkilled=false" ;;
    esac
    ;;
esac
"""


#: The fake engine's ``logs`` answer: one line naming the container.
_FAKE_LOGS = 'echo "2026-01-01T00:00:00Z log line from $3"'

#: A ``logs`` call that outlives any snapshot deadline the tests set.
_SLOW_LOGS = "exec sleep 60"

#: The snapshot deadline the in-process timeout tests prove fires, well short
#: of the slow call.
_CALL_BOUND = 5.0


def _fake_engine_stdout(argv: list[str]) -> str:
    """What the fake engine prints for *argv* while its containers are up."""
    match argv:
        case ["ps", "-aq"]:
            return "c1\nc2\n"
        case ["ps", *_]:
            return "CONTAINER ID   NAMES\nc1   fake-c1\nc2   fake-c2\n"
        case ["logs", _, cid]:
            return f"2026-01-01T00:00:00Z log line from {cid}\n"
        case ["inspect", _, "{{.Name}}", cid]:
            return f"/fake-{cid}\n"
        case ["inspect", _, "{{json .State.Health}}", cid]:
            return '{"Status":"healthy"}\n' if cid == "c1" else "null\n"
        case ["inspect", _, _, cid]:
            return f"/fake-{cid} image=fake status=running exit=0 oomkilled=false\n"
    return ""


#: Every engine call a capture of the fake engine's two containers makes.
_CAPTURE_ARGVS = [
    ["ps", "-aq"],
    ["ps", "-a"],
    *(
        argv
        for cid in ("c1", "c2")
        for argv in (
            ["inspect", "--format", "{{.Name}}", cid],
            ["logs", "--timestamps", cid],
            ["inspect", "--format", ci_diagnostics._STATE_FORMAT, cid],
            ["inspect", "--format", "{{json .State.Health}}", cid],
        )
    ),
]


def _write_engine(bin_dir: Path, name: str, body: str) -> Path:
    """Write an executable ``sh`` script standing in for a container engine."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / name
    script.write_text(body)
    script.chmod(0o755)
    return script


def _install_engine(tmp_path: Path, monkeypatch, name: str, logs: str) -> Path:
    body = _FAKE_ENGINE_SCRIPT.format(
        calls=shlex.quote(str(tmp_path / "calls.log")),
        flag=shlex.quote(str(tmp_path / "up")),
        logs=logs,
    )
    script = _write_engine(tmp_path / "bin", name, body)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ.get('PATH', '')}")
    (tmp_path / "up").touch()
    return script


@pytest.fixture
def fake_engine(tmp_path, monkeypatch) -> Path:
    """A ``fake-engine`` on ``PATH`` whose containers exist while ``tmp_path/up`` does.

    Every call's argv is appended to ``tmp_path/calls.log``.
    """
    return _install_engine(tmp_path, monkeypatch, "fake-engine", _FAKE_LOGS)


@pytest.fixture
def slow_engine(tmp_path, monkeypatch) -> Path:
    """The ``fake_engine`` stand-in, except that ``logs`` never answers in time."""
    return _install_engine(tmp_path, monkeypatch, "slow-engine", _SLOW_LOGS)


def _engine_calls(tmp_path: Path) -> list[str]:
    calls = tmp_path / "calls.log"
    return calls.read_text().splitlines() if calls.exists() else []


def _record_started_calls(monkeypatch) -> list[list[str]]:
    """Every engine call the capture starts, in order, recorded as it is started.

    Recorded in process before the call runs, so a call the deadline cuts before
    the stand-in gets the CPU is recorded all the same.
    """
    started: list[list[str]] = []
    real_run = ci_diagnostics.subprocess.run

    def _run(argv, *args, **kwargs):
        started.append(list(argv))
        return real_run(argv, *args, **kwargs)

    scoped(monkeypatch, ci_diagnostics, "subprocess", run=_run)
    return started


def _named(argv: list[str]) -> str:
    """A call as the capture names it: engine, first argument, last argument."""
    return " ".join([argv[0], argv[1], *argv[2:][-1:]])


def test_container_snapshots_are_off_when_unset():
    """Every local run leaves no hook behind."""
    manager = pytest.PytestPluginManager()
    assert register_container_snapshots(manager) is None
    assert not manager.has_plugin(CONTAINER_SNAPSHOT_PLUGIN)


def test_container_snapshots_register_once_when_armed(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "diag"))
    manager = pytest.PytestPluginManager()
    first = register_container_snapshots(manager)
    assert isinstance(first, ContainerSnapshots)
    assert manager.get_plugin(CONTAINER_SNAPSHOT_PLUGIN) is first
    assert register_container_snapshots(manager) is None


def test_recorder_is_off_when_unset():
    manager = pytest.PytestPluginManager()
    assert register_recorder(manager) is None
    assert not manager.has_plugin(RECORDER_PLUGIN)


def test_registered_recorder_logs_each_event_once(monkeypatch, tmp_path):
    """Registered once however many conftests ask, so an event the xdist
    controller relays reaches one plugin instead of one hook per conftest."""
    monkeypatch.setenv(ENV_DIR, str(tmp_path))
    monkeypatch.setenv(ENV_STACK_TIMEOUT, "0")
    manager = pytest.PytestPluginManager()
    recorder = register_recorder(manager)
    assert register_recorder(manager) is None
    location = ("a.py", 0, "t")
    manager.hook.pytest_runtest_logstart(nodeid="a.py::t", location=location)
    manager.hook.pytest_runtest_logfinish(nodeid="a.py::t", location=location)
    recorder.stop()
    lines = (tmp_path / f"events-{recorder.worker}.jsonl").read_text().splitlines()
    assert [(e["event"], e.get("nodeid")) for e in map(json.loads, lines)] == [
        ("session_start", None),
        ("start", "a.py::t"),
        ("finish", "a.py::t"),
        ("session_end", None),
    ]


def test_container_snapshot_engine_follows_the_e2e_runtime_switch(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "diag"))
    monkeypatch.setenv(ENV_E2E_RUNTIME, "podman")
    podman = register_container_snapshots(pytest.PytestPluginManager())
    assert podman is not None and podman.engine == "podman"

    monkeypatch.delenv(ENV_E2E_RUNTIME)
    docker = register_container_snapshots(pytest.PytestPluginManager())
    assert docker is not None and docker.engine == "docker"


def test_snapshot_root_is_fixed_when_armed(fake_engine, tmp_path, monkeypatch):
    """A test that chdirs away is still in its call phase when its report is made."""
    monkeypatch.chdir(tmp_path)
    snapshots = ContainerSnapshots("diag", "gw0", fake_engine.name)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    written = snapshots.capture("tests/test_a.py::test_one", "call")

    assert written is not None
    assert written.is_relative_to(tmp_path / "diag" / CONTAINER_SNAPSHOT_SUBDIR)
    assert not (elsewhere / "diag").exists()


def test_snapshot_records_every_container(fake_engine, tmp_path):
    snapshots = ContainerSnapshots(tmp_path / "diag", "gw1", fake_engine.name)

    written = snapshots.capture("tests/e2e/test_stack.py::test_last", "call")

    assert written == tmp_path / "diag" / CONTAINER_SNAPSHOT_SUBDIR / (
        "gw1--tests_e2e_test_stack.py"
    )
    failure = (written / "failure.txt").read_text().splitlines()
    assert failure[:2] == ["nodeid=tests/e2e/test_stack.py::test_last", "phase=call"]
    assert failure[2].startswith("utc=") and failure[2].endswith("Z")
    assert "fake-c1" in (written / "ps.txt").read_text()
    state = (written / "state.txt").read_text().splitlines()
    assert len(state) == 2
    assert "log line from c1" in (written / "fake-c1.log").read_text()
    assert "log line from c2" in (written / "fake-c2.log").read_text()
    assert json.loads((written / "fake-c1.health.json").read_text()) == {"Status": "healthy"}
    assert not (written / "fake-c2.health.json").exists()


def test_snapshot_is_taken_once_per_module_and_phase(fake_engine, tmp_path):
    """A failing engine is asked once per module and phase, not once per failing test.

    A call failure and a later setup failure in the same module are two
    snapshots: the second is taken minutes later against the same stack (a
    rerun's setup waiting out a plan that would not stop, say), and it is the
    only record of what the stack did in between.
    """
    snapshots = ContainerSnapshots(tmp_path / "diag", "gw0", fake_engine.name)

    first = snapshots.capture("tests/test_a.py::test_one", "call")
    second = snapshots.capture("tests/test_a.py::test_two", "call")
    setup = snapshots.capture("tests/test_a.py::test_two", "setup")
    setup_again = snapshots.capture("tests/test_a.py::test_three", "setup")
    other = snapshots.capture("tests/test_b.py::test_one", "setup")

    assert first is not None and second is None
    assert setup is not None and setup_again is None
    assert other is not None and other != first
    assert sorted(p.name for p in snapshots.root.iterdir()) == [
        "gw0--tests_test_a.py",
        "gw0--tests_test_a.py--setup",
        "gw0--tests_test_b.py--setup",
    ]
    assert (setup / "failure.txt").read_text().splitlines()[1] == "phase=setup"
    id_listings = [call for call in _engine_calls(tmp_path) if call.startswith("ps -aq ")]
    assert len(id_listings) == 3 * len(snapshot_label_filters())


def test_snapshot_lists_only_labelled_containers(fake_engine, tmp_path):
    """Every listing is scoped to the containers this run's tests started."""
    snapshots = ContainerSnapshots(tmp_path / "diag", "gw0", fake_engine.name)

    assert snapshots.capture("tests/test_a.py::test_one", "call") is not None

    listings = [call for call in _engine_calls(tmp_path) if call.startswith("ps ")]
    assert listings
    assert all("--filter label=" in call for call in listings), listings
    filters = {call.split("--filter ", 1)[1] for call in listings}
    assert filters == set(snapshot_label_filters())


def test_snapshot_writes_nothing_when_no_container_exists(fake_engine, tmp_path):
    (tmp_path / "up").unlink()
    snapshots = ContainerSnapshots(tmp_path / "diag", "gw0", fake_engine.name)

    assert snapshots.capture("tests/test_a.py::test_one", "call") is None
    assert not snapshots.root.exists()


def test_snapshot_writes_nothing_without_the_engine(tmp_path):
    snapshots = ContainerSnapshots(tmp_path / "diag", "gw0", "osprey-no-such-engine")

    assert snapshots.capture("tests/test_a.py::test_one", "call") is None
    assert not snapshots.root.exists()


def test_snapshot_survives_an_engine_that_fails(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    _write_engine(bin_dir, "broken-engine", '#!/bin/sh\necho "daemon not running" >&2\nexit 1\n')

    broken = ContainerSnapshots(tmp_path / "diag", "gw0", "broken-engine")
    assert broken.capture("tests/test_a.py::test_one", "call") is None
    assert not broken.root.exists()

    _write_engine(
        bin_dir,
        "no-logs-engine",
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  ps) [ "$2" = "-aq" ] && echo c1 || echo "c1 fake-c1" ;;\n'
        '  inspect) [ "$3" = "{{.Name}}" ] && echo /fake-c1 || echo null ;;\n'
        '  logs) echo "log driver unavailable" >&2; exit 1 ;;\n'
        "esac\n",
    )
    no_logs = ContainerSnapshots(tmp_path / "diag2", "gw0", "no-logs-engine")
    written = no_logs.capture("tests/test_a.py::test_one", "call")
    assert written is not None
    assert "log driver unavailable" in (written / "fake-c1.log").read_text()


_RUN_CONFTEST = """\
from osprey_connectors_tests._harness import ci_diagnostics


def pytest_configure(config):
    ci_diagnostics.register_container_snapshots(config.pluginmanager)
"""

_RUN_TEST_STACK = """\
import os
from pathlib import Path

import pytest

FLAG = Path(os.environ["FAKE_STACK_FLAG"])


@pytest.fixture(scope="module")
def stack():
    FLAG.touch()
    try:
        yield
    finally:
        FLAG.unlink()


def test_first(stack):
    pass


def test_last(stack):
    assert False, "the stack is still up here"
"""


def test_snapshot_is_taken_before_the_module_fixture_tears_down(fake_engine, tmp_path):
    """The failing LAST test of a module is captured before its fixture removes the stack.

    Its module fixture's finalizer runs in that test's teardown, inside the same
    pytest process, so nothing after pytest can see the stack any more.
    """
    flag = tmp_path / "up"
    flag.unlink()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "conftest.py").write_text(_RUN_CONFTEST)
    (run_dir / "test_stack.py").write_text(_RUN_TEST_STACK)

    env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_XDIST_WORKER", ENV_DIR)}
    env.update(
        PYTHONPATH=str(_HARNESS_ROOT),
        OSPREY_CI_DIAG_DIR="diag",
        OSPREY_E2E_RUNTIME=fake_engine.name,
        FAKE_STACK_FLAG=str(flag),
    )
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-c",
            os.devnull,
            "--rootdir",
            str(run_dir),
            "test_stack.py",
        ],
        cwd=run_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert done.returncode == 1, done.stdout + done.stderr
    assert not flag.exists(), "the module fixture's teardown did not run"
    state = run_dir / "diag" / CONTAINER_SNAPSHOT_SUBDIR / "main--test_stack.py" / "state.txt"
    assert state.exists(), done.stdout + done.stderr
    assert "fake-c1" in state.read_text()
    assert "fake-c2" in state.read_text()


def test_the_in_process_engine_answers_what_the_fake_engine_prints(fake_engine):
    for argv in _CAPTURE_ARGVS:
        done = subprocess.run([fake_engine.name, *argv], capture_output=True, text=True, check=True)
        assert done.stdout == _fake_engine_stdout(argv), argv


def test_a_capture_that_times_out_is_marked_incomplete(slow_engine, tmp_path, monkeypatch):
    """A wedged engine costs one bounded call, and the snapshot says it stopped short.

    Every call but ``logs c1`` is answered in process, so the snapshot deadline
    times only the call that never answers.
    """
    real_run = subprocess.run

    def router(cmd, *args, **kwargs):
        if cmd[1] == "logs" and cmd[-1] == "c1":
            return real_run(cmd, *args, **kwargs)
        return subprocess.CompletedProcess(cmd, 0, _fake_engine_stdout(cmd[1:]), "")

    scoped(monkeypatch, ci_diagnostics, "subprocess", run=router)
    monkeypatch.setattr(ci_diagnostics, "SNAPSHOT_DEADLINE", _CALL_BOUND)
    snapshots = ContainerSnapshots(tmp_path / "diag", "gw0", slow_engine.name)
    started = _record_started_calls(monkeypatch)

    written = snapshots.capture("tests/test_a.py::test_one", "call")

    assert written is not None
    state = (written / "state.txt").read_text().splitlines()
    assert state[-1].startswith("capture incomplete: ")
    assert started, state
    cut = _named(started[-1])
    assert state[-1] == (
        f"capture incomplete: {cut} exceeded the {_CALL_BOUND:g} s snapshot deadline"
    ), (state, started)


def test_a_capture_whose_first_call_times_out_is_marked_incomplete(tmp_path, monkeypatch):
    """An engine that never answers the container listing still leaves a marked snapshot."""
    monkeypatch.setattr(ci_diagnostics, "SNAPSHOT_DEADLINE", _CALL_BOUND)
    script = _write_engine(tmp_path / "bin", "mute-engine", "#!/bin/sh\nexec sleep 60\n")
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ.get('PATH', '')}")
    snapshots = ContainerSnapshots(tmp_path / "diag", "gw0", script.name)
    started = _record_started_calls(monkeypatch)

    written = snapshots.capture("tests/test_a.py::test_one", "call")

    assert written is not None
    state = (written / "state.txt").read_text().splitlines()
    assert state[-1].startswith("capture incomplete: mute-engine ps "), state
    assert state[-1].endswith(f"exceeded the {_CALL_BOUND:g} s snapshot deadline"), state
    assert len(started) == 1 and started[0][1:3] == ["ps", "-aq"], started


#: A ``logs`` call that marks the moment it began, then outlives the nested
#: run's 1 s pytest-timeout alarm.
_MARKED_SLOW_LOGS = ': > "$FAKE_SLOW_CALL"; exec sleep 3'

# The listings answer at once under the shipped snapshot deadline; the first
# per-container call marks itself and outlives the test's alarm; the run's
# clock then reads past the snapshot deadline. So only a snapshot that leaves
# the alarm and keeps one total deadline lets the failure be reported, with
# failure.txt written before the slow call began.
_TIMED_CONFTEST = """\
import os
import time
import types
from pathlib import Path

from osprey_connectors_tests._harness import ci_diagnostics


def _clock():
    now = time.monotonic()
    if Path(os.environ["FAKE_SLOW_CALL"]).exists():
        return now + ci_diagnostics.SNAPSHOT_DEADLINE
    return now


ci_diagnostics.time = types.SimpleNamespace(monotonic=_clock, time=time.time)


def pytest_configure(config):
    ci_diagnostics.register_container_snapshots(config.pluginmanager)
"""

_TIMED_TEST = """\
def test_fails():
    assert False, "the stack is still up here"
"""


def test_a_capture_past_an_armed_timeout_leaves_the_worker_alive(tmp_path, monkeypatch):
    """A capture that outlasts the per-test timeout runs outside it.

    The 1 s alarm would otherwise fire inside the 3 s ``logs`` call, and its
    ``pytest.fail`` would escape the hook and take the xdist worker down.
    """
    engine = _install_engine(tmp_path, monkeypatch, "slow-engine", _MARKED_SLOW_LOGS)
    marker = tmp_path / "slow-call-began"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "conftest.py").write_text(_TIMED_CONFTEST)
    (run_dir / "test_timed.py").write_text(_TIMED_TEST)
    diag = tmp_path / "diag"

    env = outer_run_free_env()
    env.update(
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONPATH=str(_HARNESS_ROOT),
        OSPREY_CI_DIAG_DIR=str(diag),
        OSPREY_E2E_RUNTIME=engine.name,
        FAKE_SLOW_CALL=str(marker),
    )
    done = run_nested_pytest(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "timeout",
            "-p",
            "xdist.plugin",
            "-p",
            "no:cacheprovider",
            "-c",
            os.devnull,
            "--rootdir",
            str(run_dir),
            "-q",
            "-n",
            "1",
            "--timeout=1",
            "--timeout-method=signal",
            "test_timed.py",
        ],
        cwd=run_dir,
        env=env,
    )

    output = done.stdout + done.stderr
    assert done.returncode == 1, output
    assert "1 failed" in done.stdout, output
    for crash in ("INTERNALERROR", "node down", "Not properly terminated", "Timeout"):
        assert crash not in output, output
    snapshot = diag / CONTAINER_SNAPSHOT_SUBDIR / "gw0--test_timed.py"
    assert marker.exists(), output
    assert (snapshot / "failure.txt").stat().st_mtime_ns <= marker.stat().st_mtime_ns
    state = (snapshot / "state.txt").read_text().splitlines()
    assert state[-1] == (
        "capture incomplete: snapshot deadline reached before slow-engine inspect c1"
    ), output


# ===================================================================
# Helpers
# ===================================================================


def _read_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Keep the ambient CI diag settings out of these tests."""
    monkeypatch.delenv(ENV_DIR, raising=False)
    monkeypatch.delenv(ENV_STACK_TIMEOUT, raising=False)


# ---------------------------------------------------------------------------
# The durations report the lane tees into pytest.log reaches the summary
# ---------------------------------------------------------------------------

_DURATIONS_LOG = (
    "tests/test_a.py::test_fast PASSED\n"
    "\x1b[33m============================= slowest 50 durations =============================\x1b[0m\n"
    "140.79s call     tests/templates/test_limits.py::TestStable::test_every_edge\n"
    "53.67s setup    tests/integration/test_export.py::test_formats[text/csv]@docker\n"
    "0.51s teardown tests/test_a.py::test_fast\n"
    "\x1b[33m=========================== short test summary info ============================\x1b[0m\n"
    "1 passed in 195.0s\n"
)

_FINISHED_RUN = [
    {"event": "start", "nodeid": "tests/test_a.py::test_fast", "worker": "gw0"},
    {"event": "finish", "nodeid": "tests/test_a.py::test_fast", "worker": "gw0"},
]


def test_summary_reads_the_durations_report_from_the_teed_log(tmp_path):
    (tmp_path / "pytest.log").write_text(_DURATIONS_LOG)
    assert _load_summary().slowest_tests(tmp_path) == [
        (140.79, "call", "tests/templates/test_limits.py::TestStable::test_every_edge"),
        (53.67, "setup", "tests/integration/test_export.py::test_formats[text/csv]@docker"),
        (0.51, "teardown", "tests/test_a.py::test_fast"),
    ]


def test_summary_distinguishes_no_log_from_a_log_without_a_report(tmp_path):
    assert _load_summary().slowest_tests(tmp_path) is None
    # A lane killed mid-suite has a log that stops before the final report.
    (tmp_path / "pytest.log").write_text("tests/test_a.py::test_fast PASSED\n")
    assert _load_summary().slowest_tests(tmp_path) == []


def test_summary_report_tabulates_the_slowest_tests(tmp_path):
    _write_jsonl(tmp_path / "events-gw0.jsonl", _FINISHED_RUN)
    (tmp_path / "pytest.log").write_text(_DURATIONS_LOG)
    report = _load_summary().render_report(tmp_path)
    assert "**Slowest tests (top 3 of 3 reported" in report
    assert (
        "| 140.8 | call | `tests/templates/test_limits.py::TestStable::test_every_edge` |" in report
    )


def test_summary_report_caps_the_table_and_says_so(tmp_path):
    summary = _load_summary()
    rows = "".join(
        f"{100 - i}.00s call tests/test_a.py::t{i}\n" for i in range(summary.SLOWEST_ROWS + 5)
    )
    (tmp_path / "pytest.log").write_text(
        f"=== slowest 50 durations ===\n{rows}=== short test summary info ===\n"
    )
    _write_jsonl(tmp_path / "events-gw0.jsonl", _FINISHED_RUN)
    report = summary.render_report(tmp_path)
    assert f"top {summary.SLOWEST_ROWS} of {summary.SLOWEST_ROWS + 5} reported" in report
    assert report.count("| call |") == summary.SLOWEST_ROWS


def test_summary_report_names_a_killed_lanes_missing_report(tmp_path):
    _write_jsonl(
        tmp_path / "events-gw0.jsonl",
        [{"event": "start", "nodeid": "tests/test_a.py::wedged", "worker": "gw0"}],
    )
    (tmp_path / "pytest.log").write_text("tests/test_a.py::wedged\n")
    report = _load_summary().render_report(tmp_path)
    assert "No durations report in `pytest.log`" in report


def test_summary_report_omits_the_section_without_a_log(tmp_path):
    _write_jsonl(tmp_path / "events-gw0.jsonl", _FINISHED_RUN)
    report = _load_summary().render_report(tmp_path)
    assert "Slowest tests" not in report
    assert "durations report" not in report


# ---------------------------------------------------------------------------
# The unit lane's per-test timeout: the summary names what it killed (#743)
# ---------------------------------------------------------------------------

_WEDGED = "tests/interfaces/web_terminal/test_file_watcher.py::TestWatcher::test_start"

#: A lane log with one timed-out test in it, in the shape pytest-timeout 2.4
#: and xdist actually produce: the ``+++ Timeout +++`` banners around the stack
#: dump while the test is still hung, the ``[gwN]`` progress line, and the
#: short-summary line that carries the ``from pytest-timeout`` signature. The
#: banner rules are colourised, which is why the reader strips ANSI first.
_TIMEOUT_LOG = (
    "tests/test_a.py::test_fast PASSED\n"
    "\x1b[31m+++++++++++++++++++++++++++++++ Timeout ++++++++++++++++++++++++++++++++\x1b[0m\n"
    "Stack of MainThread (4321):\n"
    '  File "/usr/lib/python3.12/threading.py", line 359, in wait\n'
    "\x1b[31m+++++++++++++++++++++++++++++++ Timeout ++++++++++++++++++++++++++++++++\x1b[0m\n"
    f"[gw2] [ 45%] FAILED {_WEDGED}\n"
    "=========================== short test summary info ============================\n"
    f"\x1b[31mFAILED\x1b[0m {_WEDGED} - Failed: Timeout (>600.0s) from pytest-timeout.\n"
)


def test_summary_names_the_test_the_per_test_timeout_killed(tmp_path):
    (tmp_path / "pytest.log").write_text(_TIMEOUT_LOG)
    assert _load_summary().timed_out_tests(tmp_path) == [_WEDGED]


def test_summary_names_a_timed_out_test_that_left_no_banner(tmp_path):
    """The common case, and why the banner is only a fallback: pytest-timeout
    writes it solely when ``len(threading.enumerate()) > 1``, and an xdist
    worker's execnet receiver thread is started with ``_thread``, so it does
    not count. A test that hung without threads of its own is killed with no
    banner and must still be named."""
    (tmp_path / "pytest.log").write_text(
        "=========================== short test summary info ===========================\n"
        f"FAILED {_WEDGED} - Failed: Timeout (>600.0s) from pytest-timeout.\n"
    )
    summary = _load_summary()
    assert summary.timeout_banner_seen(tmp_path) is False
    assert summary.timed_out_tests(tmp_path) == [_WEDGED]


def test_summary_keeps_a_parametrised_node_id_whole(tmp_path):
    """The id ends in ``]``, which is where a word-boundary match truncates."""
    nodeid = "tests/connectors/test_x.py::test_reads[postgres-16]"
    (tmp_path / "pytest.log").write_text(
        f"FAILED {nodeid} - Failed: Timeout (>600.0s) from pytest-timeout.\n"
    )
    assert _load_summary().timed_out_tests(tmp_path) == [nodeid]


def test_summary_finds_no_timeout_in_an_ordinary_log(tmp_path):
    (tmp_path / "pytest.log").write_text(_DURATIONS_LOG)
    summary = _load_summary()
    assert summary.timed_out_tests(tmp_path) == []
    assert summary.timeout_banner_seen(tmp_path) is False


def test_summary_distinguishes_no_log_from_a_log_without_a_timeout(tmp_path):
    summary = _load_summary()
    assert summary.timed_out_tests(tmp_path) is None
    assert summary.timeout_banner_seen(tmp_path) is False


def test_summary_sees_the_banner_even_when_no_summary_line_names_the_test(tmp_path):
    """The banner is written while the test is still hung; the line that names
    it comes from the final summary, which a lane killed straight afterwards
    never reaches. Reporting the banner alone still says *why* it stopped."""
    (tmp_path / "pytest.log").write_text("+++ Timeout +++\nStack of MainThread (1):\n")
    summary = _load_summary()
    assert summary.timeout_banner_seen(tmp_path) is True
    assert summary.timed_out_tests(tmp_path) == []


def test_summary_report_names_the_timed_out_test(tmp_path):
    _write_jsonl(tmp_path / "events-gw0.jsonl", _FINISHED_RUN)
    (tmp_path / "pytest.log").write_text(_TIMEOUT_LOG)
    report = _load_summary().render_report(tmp_path)
    assert "Killed by the per-test timeout" in report
    assert f"`{_WEDGED}`" in report


def test_summary_report_reports_an_unnamed_timeout(tmp_path):
    _write_jsonl(
        tmp_path / "events-gw0.jsonl",
        [{"event": "start", "nodeid": _WEDGED, "worker": "gw0"}],
    )
    (tmp_path / "pytest.log").write_text("+++ Timeout +++\nStack of MainThread (1):\n")
    report = _load_summary().render_report(tmp_path)
    assert "per-test timeout fired" in report


def test_summary_does_not_mistake_the_bare_word_for_a_timeout(tmp_path):
    """A test whose own name or assertion says "timeout" is not a timed-out
    test. Only pytest-timeout's own signature counts."""
    (tmp_path / "pytest.log").write_text(
        "FAILED tests/test_a.py::test_timeout_is_honoured - AssertionError: timeout\n"
    )
    assert _load_summary().timed_out_tests(tmp_path) == []


def test_summary_report_omits_the_timeout_section_on_a_clean_run(tmp_path):
    _write_jsonl(tmp_path / "events-gw0.jsonl", _FINISHED_RUN)
    (tmp_path / "pytest.log").write_text(_DURATIONS_LOG)
    report = _load_summary().render_report(tmp_path)
    assert "per-test timeout" not in report.lower()
