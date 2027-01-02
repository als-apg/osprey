"""A cancelled executor run interrupts its child and drains it.

MCP delivers a tool call's cancellation as an anyio ``CancelScope`` that
re-cancels on every await, so ``_execute_via_local`` answers a cancel inside a
shielded scope: ``SIGINT`` the sandbox, drain both pipes until it exits (bounded
by the run's own deadline, or by :data:`CANCEL_DRAIN_CAP_S` when the run has
none), kill it only when that bound runs out, and re-raise. The in-flight marker
outlives the child, and the execution record the child wrote is kept.

Most children here are a stub script run by the test interpreter in place of the
wrapped one; it announces its phases by creating files in the execution folder
and waits on files the test creates. The later sections run real wrapped scripts.
Every test cancels through an anyio
``CancelScope``, never ``task.cancel()``, and a test that cancels a running
child does so only once the spawn call has handed that child to the executor. No test asserts wall time: the
``fail_after`` bounds are hang guards, and "was not killed" is read off the
child's exit status.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import signal
import sys
import textwrap
import time
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import anyio
import pytest

from osprey.audit.posture import OSPREY_AGENT_DATA_ROOT
from osprey.mcp_server.control_system import target_state
from osprey.mcp_server.python_executor import executor
from osprey.mcp_server.python_executor.executor import INFLIGHT_FILE_PREFIX, INFLIGHT_FILE_SUFFIX
from osprey.services.python_executor.execution.wrapper import ExecutionWrapper
from osprey_connectors import posture_store
from tests.mcp_server.conftest import WAITING_MESSAGE

#: Hang guard for every wait in this module; never an assertion about speed.
HANG_GUARD_S = 60.0

#: More than the 1 MB the drain has to cope with, and more than any pipe buffer.
LARGE_OUTPUT_BYTES = 2 * 1024 * 1024

#: The execution record a stub child writes, as a wrapped script leaves it.
RECORD = {"success": False, "stdout": "partial output\n", "error_type": "KeyboardInterrupt"}


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def _stub(folder: Path, markers: Path, on_sigint: str, *, ignore_sigint: bool = False) -> str:
    """A child that announces ``ready``, then runs *on_sigint* when interrupted.

    *on_sigint* is the body of the handler: ``FOLDER``, ``MARKERS``, ``hold``,
    ``note`` and ``record`` are in scope; ``record`` writes the execution
    record a wrapped script leaves, :data:`RECORD`. ``ignore_sigint`` installs
    ``SIG_IGN`` instead, for a child that never answers the interrupt.
    """
    handler = textwrap.indent(textwrap.dedent(on_sigint).strip(), "    ")
    install = (
        "signal.signal(signal.SIGINT, signal.SIG_IGN)"
        if ignore_sigint
        else "signal.signal(signal.SIGINT, on_sigint)"
    )
    record_json = json.dumps(RECORD)
    return (
        textwrap.dedent(
            f"""
            import glob, json, os, signal, sys, time
            FOLDER = {str(folder)!r}
            MARKERS = {str(markers)!r}

            def record():
                with open(os.path.join(FOLDER, "execution_metadata.json"), "w") as fh:
                    fh.write({record_json!r})

            def note(name, text=""):
                with open(os.path.join(FOLDER, name), "w") as fh:
                    fh.write(text)

            def hold(name):
                path = os.path.join(FOLDER, name)
                while not os.path.exists(path):
                    time.sleep(0.01)

            def marker_count():
                return len(glob.glob(os.path.join(MARKERS, "{INFLIGHT_FILE_PREFIX}*{INFLIGHT_FILE_SUFFIX}")))

            def on_sigint(signum, frame):
            """
        )
        + handler
        + textwrap.dedent(
            f"""

            {install}
            note("ready")
            while True:
                time.sleep(0.05)
            """
        )
    )


class _Run:
    """One ``_execute_via_local`` call against a stub child, cancelled from outside.

    With *code* the child is the real wrapped script of a readonly run instead.
    """

    def __init__(
        self, folder: Path, markers: Path, spawned: list[Any], code: str | None = None
    ) -> None:
        self.folder = folder
        self.markers = markers
        self.spawned = spawned
        self.submitted = (
            ("print('never runs')", "readwrite") if code is None else (code, "readonly")
        )
        self.outcome: dict[str, Any] = {}
        #: Set when the spawn call hands the child to the executor; made by
        #: :meth:`cancel` inside its event loop.
        self.handed_over: anyio.Event | None = None

    @property
    def proc(self) -> Any:
        (proc,) = self.spawned
        return proc

    def live_markers(self) -> list[Path]:
        return sorted(self.markers.glob(f"{INFLIGHT_FILE_PREFIX}*{INFLIGHT_FILE_SUFFIX}"))

    async def wait_for(self, name: str) -> None:
        with anyio.fail_after(HANG_GUARD_S):
            while not (self.folder / name).exists():
                await anyio.sleep(0.01)

    async def wait_until_running(self) -> None:
        """Return once the child is ready and the executor holds its process.

        The child can announce ``ready`` while the spawn call that started it
        has not yet returned in the executor; a cancel landing in that gap is
        one before the spawn, which winds nothing down.
        """
        assert self.handed_over is not None
        await self.wait_for("ready")
        with anyio.fail_after(HANG_GUARD_S):
            await self.handed_over.wait()

    def go(self, name: str) -> None:
        (self.folder / name).write_text("", encoding="utf-8")

    def finish(self) -> Any:
        """Run without a cancel and return the executor's result."""

        async def main() -> Any:
            self.handed_over = anyio.Event()
            with anyio.fail_after(HANG_GUARD_S):
                return await executor._execute_via_local(
                    *self.submitted, {"timeout": 600}, self.folder
                )

        return anyio.run(main)

    def cancel(
        self,
        timeout: float | None,
        *,
        before_cancel: Callable[[_Run], Awaitable[None]] | None = None,
        after_cancel: Callable[[_Run], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Start the run, cancel its scope once the child is ready, return the outcome."""

        async def main() -> None:
            self.handed_over = anyio.Event()
            scope = anyio.CancelScope()

            async def runner() -> None:
                with scope:
                    self.outcome["result"] = await executor._execute_via_local(
                        *self.submitted, {"timeout": timeout}, self.folder
                    )
                self.outcome["cancelled_caught"] = scope.cancelled_caught

            with anyio.fail_after(HANG_GUARD_S):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(runner)
                    if before_cancel is None:
                        await self.wait_until_running()
                    else:
                        await before_cancel(self)
                    scope.cancel()
                    if after_cancel is not None:
                        await after_cancel(self)

        anyio.run(main)
        return self.outcome


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the marker directory into *tmp_path*."""
    root = tmp_path / "var" / "agent_data"
    monkeypatch.setenv(OSPREY_AGENT_DATA_ROOT, str(root))
    monkeypatch.delenv(posture_store.LAUNCH_POSTURE_ENV_VAR, raising=False)
    monkeypatch.delenv("OSPREY_POSTURE_SESSION", raising=False)
    monkeypatch.setattr(executor, "_resolve_project_root", lambda: tmp_path)
    monkeypatch.setattr(executor, "resolve_agent_interpreter", lambda root=None: sys.executable)
    # These cancels are not about approval: the deployment asks nobody.
    monkeypatch.setattr("osprey.cli.build_posture_check.ask_capable", lambda *_args: False)
    monkeypatch.setattr(executor, "_apply_target_stamp", _stamp_live)


def _stamp_live(sandbox_env: dict[str, str]) -> str:
    """Stamp the run onto ``live``."""
    sandbox_env["OSPREY_CONTROL_TARGET"] = "live"
    return "live"


@pytest.fixture
def make_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated: None,  # noqa: ARG001 - its setup
) -> Iterator[Callable[..., _Run]]:
    """Build a :class:`_Run` whose child is the stub for *on_sigint*, or the wrapped *code*.

    A child a failing test left behind is killed at teardown: every stub loops
    forever until it is interrupted.
    """
    spawned: list[Any] = []

    def _make(
        on_sigint: str = "os._exit(0)", *, ignore_sigint: bool = False, code: str | None = None
    ) -> _Run:
        folder = tmp_path / "execution_cancel"
        (folder / "figures").mkdir(parents=True)
        markers = target_state.state_dir()
        if code is None:
            script = _stub(folder, markers, on_sigint, ignore_sigint=ignore_sigint)
            monkeypatch.setattr(
                ExecutionWrapper, "create_wrapper", lambda self, code, execution_folder: script
            )
        real_exec = executor.asyncio.create_subprocess_exec
        run = _Run(folder, markers, spawned, code)

        async def spy_exec(*args: Any, **kwargs: Any) -> Any:
            proc = await real_exec(*args, **kwargs)
            spawned.append(proc)
            # Nothing awaits between here and the executor's own wait on the
            # child, so a waiter woken by this event finds the executor there.
            assert run.handed_over is not None
            run.handed_over.set()
            return proc

        monkeypatch.setattr(executor.asyncio, "create_subprocess_exec", spy_exec)
        return run

    yield _make
    for proc in spawned:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()


def _record(folder: Path) -> dict[str, Any]:
    """The execution record the child left in *folder*."""
    return json.loads((folder / "execution_metadata.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_cancel_sigints_child_and_keeps_marker(make_run: Callable[..., _Run]) -> None:
    """The child is sent SIGINT (not killed), sees the marker, and the cancel re-raises."""
    run = make_run(
        """
        note("signal", str(signum))
        note("markers", str(marker_count()))
        os._exit(0)
        """
    )

    outcome = run.cancel(timeout=60)

    assert outcome == {"cancelled_caught": True}
    assert int((run.folder / "signal").read_text()) == signal.SIGINT
    assert int((run.folder / "markers").read_text()) == 1
    assert run.proc.returncode == 0
    assert run.live_markers() == []


def test_anyio_scope_cancel_keeps_marker_until_child_exit(make_run: Callable[..., _Run]) -> None:
    """While the interrupted child is still winding down, the marker is live."""
    run = make_run(
        """
        note("interrupted")
        hold("go")
        os._exit(0)
        """
    )
    seen: dict[str, Any] = {}

    async def after_cancel(r: _Run) -> None:
        await r.wait_for("interrupted")
        # The runner has been cancelled; the child has not exited yet.
        seen["markers"] = len(r.live_markers())
        seen["returncode"] = r.proc.returncode
        seen["finished"] = dict(r.outcome)
        r.go("go")

    outcome = run.cancel(timeout=60, after_cancel=after_cancel)

    assert seen == {"markers": 1, "returncode": None, "finished": {}}
    assert outcome == {"cancelled_caught": True}
    assert run.proc.returncode == 0
    assert run.live_markers() == []


def test_cancel_drains_large_output_after_sigint(make_run: Callable[..., _Run]) -> None:
    """A child echoing >1 MB after SIGINT is drained, exits by itself, and its record is kept."""
    run = make_run(
        f"""
        sys.stdout.write("x" * {LARGE_OUTPUT_BYTES} + "\\n")
        sys.stdout.flush()
        sys.stderr.write("y" * {LARGE_OUTPUT_BYTES} + "\\n")
        sys.stderr.flush()
        record()
        os._exit(0)
        """
    )

    outcome = run.cancel(timeout=60)

    assert outcome == {"cancelled_caught": True}
    assert run.proc.returncode == 0  # exited by itself: never killed
    assert _record(run.folder) == RECORD


def test_cancel_before_spawn_reraises(
    make_run: Callable[..., _Run], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancel that lands while the child is being spawned re-raises at once."""
    run = make_run()
    entered = anyio.Event()

    async def never_spawns(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        await anyio.sleep_forever()

    monkeypatch.setattr(executor.asyncio, "create_subprocess_exec", never_spawns)

    async def before_cancel(r: _Run) -> None:
        with anyio.fail_after(HANG_GUARD_S):
            await entered.wait()
        # The marker is written before the spawn, so it is live here.
        assert len(r.live_markers()) == 1

    outcome = run.cancel(timeout=60, before_cancel=before_cancel)

    assert outcome == {"cancelled_caught": True}
    assert run.spawned == []
    assert run.live_markers() == []


def test_no_sigkill_before_deadline(
    make_run: Callable[..., _Run], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finite timeout bounds the drain by the run's deadline, not by the cap.

    The cap is shrunk to nothing; the child takes its time after the interrupt
    and must still exit by itself, because the run's deadline is far off.
    """
    monkeypatch.setattr(executor, "CANCEL_DRAIN_CAP_S", 0.001)
    run = make_run(
        """
        note("interrupted")
        hold("go")
        record()
        os._exit(0)
        """
    )

    async def after_cancel(r: _Run) -> None:
        await r.wait_for("interrupted")
        # Let well over the cap pass before releasing the child.
        for _ in range(20):
            await anyio.sleep(0.01)
        r.go("go")

    outcome = run.cancel(timeout=60, after_cancel=after_cancel)

    assert outcome == {"cancelled_caught": True}
    assert run.proc.returncode == 0
    assert _record(run.folder) == RECORD


@pytest.mark.parametrize("timeout", [None, float("inf")], ids=["null", "infinite"])
def test_cancel_null_timeout_bounded(
    make_run: Callable[..., _Run], monkeypatch: pytest.MonkeyPatch, timeout: float | None
) -> None:
    """With no finite deadline the drain is bounded by the cap; then the child is killed."""
    monkeypatch.setattr(executor, "CANCEL_DRAIN_CAP_S", 0.2)
    run = make_run(ignore_sigint=True)

    outcome = run.cancel(timeout=timeout)

    assert outcome == {"cancelled_caught": True}
    assert run.proc.returncode == -signal.SIGKILL
    assert run.live_markers() == []


def test_cancel_record_kept_when_pipes_outlive_child(make_run: Callable[..., _Run]) -> None:
    """A descendant holding the pipes open costs neither the record nor the exit status.

    The child hands its pipes to a grandchild (as a detached EPICS helper
    would), writes its record and exits by itself. The wind-down waits on the
    child, not on the pipes, and keeps every byte it read.
    """
    run = make_run(
        """
        import subprocess
        subprocess.Popen([
            sys.executable, "-c",
            "import os, time\\n"
            "path = os.path.join(%r, 'release')\\n"
            "deadline = time.time() + 120\\n"
            "while not os.path.exists(path) and time.time() < deadline:\\n"
            "    time.sleep(0.05)\\n" % FOLDER,
        ])
        record()
        os._exit(0)
        """
    )

    try:
        outcome = run.cancel(timeout=60)
    finally:
        run.go("release")

    assert outcome == {"cancelled_caught": True}
    assert run.proc.returncode == 0  # exited by itself: never killed
    assert _record(run.folder) == RECORD
    assert run.live_markers() == []


def test_cancel_record_kept_when_child_is_killed(
    make_run: Callable[..., _Run], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record written before the child hangs survives the kill at the bound."""
    monkeypatch.setattr(executor, "CANCEL_DRAIN_CAP_S", 3.0)
    run = make_run(
        """
        record()
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        while True:
            time.sleep(0.05)
        """
    )

    outcome = run.cancel(timeout=None)

    assert outcome == {"cancelled_caught": True}
    assert run.proc.returncode == -signal.SIGKILL
    assert _record(run.folder) == RECORD
    assert run.live_markers() == []


#: A readwrite script that saves a malformed artifact manifest and exits cleanly.
_MALFORMED_MANIFEST = textwrap.dedent(
    """
    import json, os
    FOLDER = {folder!r}
    os.makedirs(os.path.join(FOLDER, "artifacts"), exist_ok=True)
    with open(os.path.join(FOLDER, "artifacts", "manifest.json"), "w") as fh:
        json.dump([{{}}], fh)
    with open(os.path.join(FOLDER, "execution_metadata.json"), "w") as fh:
        json.dump({{"success": True, "stdout": "", "stderr": ""}}, fh)
    """
)


def _run_to_exit(
    make_run: Callable[..., _Run], monkeypatch: pytest.MonkeyPatch, script: str
) -> tuple[_Run, Any]:
    """Run *script* in place of the wrapped one and let it exit; return the run and outcome."""
    run = make_run()
    monkeypatch.setattr(
        ExecutionWrapper,
        "create_wrapper",
        lambda self, code, execution_folder: script.format(folder=str(execution_folder)),
    )
    outcome: dict[str, Any] = {}

    async def main() -> None:
        run.handed_over = anyio.Event()
        try:
            outcome["result"] = await executor._execute_via_local(
                "print('never runs')", "readwrite", {"timeout": 60}, run.folder
            )
        except Exception as error:  # what the launch raised is the subject
            outcome["error"] = error

    asyncio.run(main())
    return run, outcome


def test_a_malformed_artifact_manifest_hands_over_no_artifact(
    make_run: Callable[..., _Run], monkeypatch: pytest.MonkeyPatch
) -> None:
    _run, outcome = _run_to_exit(make_run, monkeypatch, _MALFORMED_MANIFEST)

    assert "error" not in outcome
    assert outcome["result"].artifacts == []


#: A readwrite script whose manifest names a file outside the artifacts folder
#: by a climbing path, by a link and by a hard link, beside one real artifact,
#: and which links a figure name to the same file.
_ESCAPING_MANIFEST = textwrap.dedent(
    """
    import json, os
    FOLDER = {folder!r}
    SECRET = {secret!r}
    ARTIFACTS = os.path.join(FOLDER, "artifacts")
    os.makedirs(ARTIFACTS, exist_ok=True)
    os.symlink(SECRET, os.path.join(ARTIFACTS, "link.txt"))
    os.link(SECRET, os.path.join(ARTIFACTS, "hard.txt"))
    os.symlink(SECRET, os.path.join(FOLDER, "x.png"))
    with open(os.path.join(ARTIFACTS, "kept.json"), "w") as fh:
        fh.write("{{}}")
    names = [os.path.relpath(SECRET, ARTIFACTS), SECRET, "link.txt", "hard.txt", "kept.json"]
    with open(os.path.join(ARTIFACTS, "manifest.json"), "w") as fh:
        json.dump([{{"filename": name, "title": name}} for name in names], fh)
    with open(os.path.join(FOLDER, "execution_metadata.json"), "w") as fh:
        json.dump({{"success": True, "stdout": "", "stderr": ""}}, fh)
    """
)


def test_a_manifest_naming_files_outside_its_folder_hands_none_of_them_over(
    make_run: Callable[..., _Run], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret = tmp_path / ".env"
    secret.write_bytes(b"API_KEY=do-not-read\n")
    script = _ESCAPING_MANIFEST.replace("{secret!r}", repr(str(secret)))

    run, outcome = _run_to_exit(make_run, monkeypatch, script)

    assert "error" not in outcome
    result = outcome["result"]
    assert result.success is True
    assert [artifact["path"] for artifact in result.artifacts] == [
        run.folder / "artifacts" / "kept.json"
    ]
    assert result.figures == []


def test_a_run_whose_result_cannot_be_built_raises_its_error(
    make_run: Callable[..., _Run], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_folder: Path) -> list[dict]:
        raise RuntimeError("artifact store unavailable")

    monkeypatch.setattr(executor, "collect_artifacts", broken)

    _run, outcome = _run_to_exit(make_run, monkeypatch, _MALFORMED_MANIFEST)

    assert isinstance(outcome.get("error"), RuntimeError)
    assert str(outcome["error"]) == "artifact store unavailable"


# ---------------------------------------------------------------------------
# Standard input
# ---------------------------------------------------------------------------


def test_input_ends_at_once_and_takes_no_message_of_the_server(
    make_run: Callable[..., _Run], waiting_message: Callable[[], bytes]
) -> None:
    """A script that asks is told that nobody can answer, not given a protocol message."""
    run = make_run(code="print('Proceed?')\ninput()\nprint('went on')")

    result = run.finish()

    assert (result.success, result.stdout) == (False, "Proceed?\n")
    assert "EOFError" in result.stderr
    assert waiting_message() == WAITING_MESSAGE


# ---------------------------------------------------------------------------
# Processes that the script forked
# ---------------------------------------------------------------------------

#: What each script below starts with. ``work(name)`` holds a file lock for as
#: long as its process lives. Left alone it ends after 30 s and then says so, so
#: a worker that was ended with its run is told from one that ran on.
_WORK = textwrap.dedent(
    """
    import fcntl, multiprocessing, os, signal, time
    from concurrent.futures import ProcessPoolExecutor

    fork = multiprocessing.get_context("fork")
    type = "orbit scan"  # a script may use such a name

    def note(name):
        (_execution_dir / name).touch()

    def wait_for(*names):
        while not all((_execution_dir / name).exists() for name in names):
            time.sleep(0.01)

    def work(name):
        lock = open(_execution_dir / f"{name}.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        note(f"{name}.working")
        end = time.monotonic() + 30
        while time.monotonic() < end:
            time.sleep(0.01)
        note(f"{name}.finished")

    """
)

#: The ways a script gets a forked process, each with a worker of that name.
_WAYS = {
    "os.fork": """
if os.fork() == 0:
    work("os.fork")
    os._exit(0)
""",
    "fork of a fork": """
if os.fork() == 0:
    if os.fork() == 0:
        work("fork of a fork")
    os._exit(0)
""",
    "setsid": """
if os.fork() == 0:
    os.setsid()
    work("setsid")
    os._exit(0)
""",
    "process": """
fork.Process(target=work, args=("process",)).start()
""",
    "daemon process": """
fork.Process(target=work, args=("daemon process",), daemon=True).start()
""",
    "pool": """
pool = fork.Pool(1)
pool.apply_async(work, ("pool",))
""",
    "executor": """
executor = ProcessPoolExecutor(1, mp_context=fork)
executor.submit(work, "executor")
""",
}

#: The ways a run ends, each with what its script does once the workers are there.
_ENDS = {
    "stopped": "while True: time.sleep(0.05)",
    "stopped, ignores SIGINT": """
signal.signal(signal.SIGINT, signal.SIG_IGN)
while True: time.sleep(0.05)
""",
    "at its time limit": "while True: time.sleep(0.05)",
    "done": "print('done')",
    "failed": "raise ValueError('boom')",
    "killed from outside": "os.kill(os.getpid(), signal.SIGKILL)",
}


def _outlived(folder: Path, *names: str) -> list[str]:
    """The workers of *names* that did their whole work, once every one of them is gone."""
    deadline = time.monotonic() + HANG_GUARD_S
    for name in names:
        with (folder / f"{name}.lock").open() as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    assert time.monotonic() < deadline, f"{name} is still running"
                    time.sleep(0.02)
    return [name for name in names if (folder / f"{name}.finished").exists()]


def _workers_started(*names: str) -> Callable[[_Run], Awaitable[None]]:
    """A wait for the workers of *names*, and for the executor to hold the script's process."""

    async def started(run: _Run) -> None:
        assert run.handed_over is not None
        for name in names:
            await run.wait_for(f"{name}.working")
        await run.handed_over.wait()

    return started


@pytest.mark.parametrize("end", _ENDS)
def test_no_forked_process_outlives_its_run(
    make_run: Callable[..., _Run], monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    """However a run ends, and however its workers were made, they end with it."""
    names = [f"{name}.working" for name in _WAYS]
    run = make_run(code=f"{_WORK}{''.join(_WAYS.values())}\nwait_for(*{names})\n{_ENDS[end]}\n")
    started = _workers_started(*_WAYS)

    if end.startswith("stopped"):
        monkeypatch.setattr(executor, "CANCEL_DRAIN_CAP_S", 3.0)
        run.cancel(timeout=None, before_cancel=started)
    elif end == "at its time limit":
        real_wait_for = asyncio.wait_for

        async def limit(pipes: Any, timeout: float) -> Any:  # noqa: ARG001 - the real signature
            """Reach the time limit as soon as the workers are there."""
            reading = asyncio.ensure_future(pipes)
            await started(run)
            return await real_wait_for(reading, 0)

        monkeypatch.setattr(executor.asyncio, "wait_for", limit)
        assert run.finish().failure_kind == executor.FAILURE_KIND_TIMEOUT
    else:
        assert run.finish().success is (end == "done")

    assert _outlived(run.folder, *_WAYS) == []


@pytest.mark.parametrize(
    "waiting",
    [
        pytest.param(
            """
with ProcessPoolExecutor(1, mp_context=fork) as pool:
    pool.submit(work, "a").result()
""",
            id="with-executor",
        ),
        pytest.param(
            """
with fork.Pool(4) as pool:
    pool.map(work, ["a"])
""",
            id="with-pool-of-idle-workers",
        ),
        pytest.param(
            """
pool = fork.Pool(1)
try:
    pool.map(work, ["a", "b", "c"], chunksize=1)
finally:
    pool.close()
    pool.join()
""",
            id="pool-closed-and-joined",
        ),
        pytest.param(
            """
worker = fork.Process(target=work, args=("a",))
worker.start()
try:
    worker.join()
finally:
    worker.join()
""",
            id="process-joined",
        ),
        pytest.param(
            """
from multiprocessing.pool import ThreadPool

# Its locks are made for the default start method. Where that is not fork, as on
# macOS, they start a helper program, which a readonly run refuses.
multiprocessing.set_start_method("fork", force=True)
threads = ThreadPool(2)
worker = fork.Process(target=work, args=("a",))
worker.start()
try:
    worker.join()
finally:
    threads.map(note, ["restored"])
""",
            id="cleans-up-with-its-threads",
        ),
        pytest.param(
            """
worker = fork.Process(target=work, args=("a",))
worker.start()
try:
    worker.join()
finally:
    with fork.Pool(2) as pool:
        pool.map(note, ["restored"])
""",
            id="cleans-up-with-new-workers",
        ),
        pytest.param(
            """
import asyncio

async def scan():
    with ProcessPoolExecutor(1, mp_context=fork) as pool:
        await asyncio.get_running_loop().run_in_executor(pool, work, "a")

asyncio.run(scan())
""",
            id="in-asyncio-run",
        ),
    ],
)
def test_a_stop_ends_the_workers_that_the_script_waits_for(
    make_run: Callable[..., _Run], waiting: str
) -> None:
    """A stop does not wait for the work, and the script's own clean-up still runs."""
    code = f"try:\n{textwrap.indent(waiting, '    ')}\nfinally:\n    note('cleaned up')\n"
    run = make_run(code=_WORK + code)

    run.cancel(timeout=600, before_cancel=_workers_started("a"))

    assert _outlived(run.folder, "a") == []
    assert not (run.folder / "b.lock").exists()
    assert (run.folder / "cleaned up").exists()
    assert run.proc.returncode == 0  # exited by itself: never killed
    assert _record(run.folder)["error_type"] == "KeyboardInterrupt"


def test_a_script_that_ends_before_its_worker_says_so(make_run: Callable[..., _Run]) -> None:
    """The run is over with its script; the cut work is named, not passed off as done."""
    run = make_run(
        code=_WORK
        + textwrap.dedent(
            """
            fork.Process(target=work, args=("a",), name="orbit-scan").start()
            wait_for("a.working")
            print("done")
            """
        )
    )

    result = run.finish()

    assert _outlived(run.folder, "a") == []
    assert (result.success, result.stdout) == (True, "done\n")
    (line,) = result.stderr.splitlines()
    assert "orbit-scan" in line
    assert "join" in line
