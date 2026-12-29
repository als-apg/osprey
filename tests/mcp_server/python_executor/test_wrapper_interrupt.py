"""An interrupted sandbox run leaves its record and exits by itself.

The executor cancels a run by sending its child ``SIGINT``. The wrapped script
must then end the way a finished one does: the failure recorded in
``execution_metadata.json``, the captured output echoed to the pipes, and the
process gone through ``os._exit`` rather than interpreter shutdown, where a
control-system client's shutdown hook (pyepics' ``finalize_libca``) can wedge
it. A readwrite run interrupted while it writes under its target's run lock
leaves what it moved where it stopped and releases the lock on its way out.

Every child here is a real :class:`ExecutionWrapper`-wrapped script run by the
test interpreter; the control system is a dict behind stubbed
``osprey.runtime`` functions. "Exits by itself" means the child closes its
pipes within :data:`CHILD_TIMEOUT_S` while an ``atexit`` hook that would block
far longer is registered - a child that went through interpreter shutdown
would hang on it and time out.
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.services.python_executor.execution.wrapper import ExecutionWrapper
from tests._guarded_run import lock_path
from tests.services.python_executor._child_env import child_env

#: How long a child gets to reach a phase, and to exit after being interrupted.
CHILD_TIMEOUT_S = 60.0

#: The stand-in for a wedging shutdown hook blocks far longer than the child gets.
_HOOK_BLOCK_S = 3600

#: Setpoints of the dict machine before any tool ran.
HOME = {"A": 1.0, "B": 2.0}

#: The control target and generation a readwrite child is stamped with.
_STAMP = {"OSPREY_CONTROL_TARGET": "live", "OSPREY_CONTROL_TARGET_GENERATION": "4"}

#: Shared by every child: a blocking shutdown hook, a dict machine behind stubbed
#: ``osprey.runtime`` functions, and ``hold(phase)``, which announces a phase by
#: creating ``<phase>.ready`` and then waits for the parent's ``<phase>.go``.
_PREAMBLE = textwrap.dedent(
    f"""
    import atexit, json, os, time
    atexit.register(lambda: time.sleep({_HOOK_BLOCK_S}))

    import osprey.runtime

    _workdir = os.environ["WRAPPER_INTERRUPT_WORKDIR"]
    values = dict({HOME!r})

    def _dump_values():
        with open(os.path.join(_workdir, "values.json"), "w") as handle:
            json.dump(values, handle)

    def hold(name):
        open(os.path.join(_workdir, name + ".ready"), "w").close()
        go = os.path.join(_workdir, name + ".go")
        while not os.path.exists(go):
            time.sleep(0.01)

    def _read_channels(addresses, *, timeout=None):
        return [values[a] for a in addresses]

    def _write_channel(address, value, **kwargs):
        values[address] = value
        _dump_values()

    osprey.runtime.read_channels = _read_channels
    osprey.runtime.write_channel = _write_channel
    osprey.runtime.channel_limits = lambda address: None
    _dump_values()
    """
)

#: A readwrite run interrupted under its target's run lock after moving ``A``.
_RUN_TOOL_CODE = _PREAMBLE + textwrap.dedent(
    """
    osprey.runtime.write_channel("A", 5.0)
    hold("span")
    osprey.runtime.write_channel("B", 6.0)
    print("AFTER RUN_TOOL")
    osprey.runtime.write_channel("B", 99.0)
    results = {"finished": True}
    """
)

#: Interrupted while "loading" (before any tool runs), the way a pyAML
#: configuration load is: long, and inside the user code.
_LOAD_CODE = _PREAMBLE + textwrap.dedent(
    """
    print("loading")
    hold("load")
    # Longer than the parent waits: only an honoured SIGINT ends this load.
    for _ in range(int(600 / 0.01)):
        time.sleep(0.01)
    print("LOADED")
    results = {"loaded": True}
    """
)


class _Child:
    """One wrapped script run as a subprocess; the parent SIGINTs it at a phase."""

    def __init__(
        self,
        workdir: Path,
        user_code: str,
        *,
        inherit_sig_ign: bool,
        deployment: bool = False,
    ) -> None:
        self.workdir = workdir
        self.execution_folder = workdir / "exec"
        self.execution_folder.mkdir()
        script = self.execution_folder / "wrapped_script.py"
        script.write_text(
            ExecutionWrapper(execution_mode="readwrite").create_wrapper(
                user_code, self.execution_folder
            ),
            encoding="utf-8",
        )
        env = child_env()
        env["WRAPPER_INTERRUPT_WORKDIR"] = str(workdir)
        env["OSPREY_AGENT_DATA_ROOT"] = str(workdir / "agent_data")
        env.pop("CONFIG_FILE", None)
        if deployment:
            _provision_deployment(workdir)
            env.pop("OSPREY_CONFIG", None)
            env.update(_STAMP)

        def ignore_sigint() -> None:
            # The disposition an asyncio child of a process that ignores SIGINT
            # starts with: SIG_IGN survives exec, and Python keeps it.
            signal.signal(signal.SIGINT, signal.SIG_IGN)

        self.proc = subprocess.Popen(
            [sys.executable, str(script)],
            cwd=str(workdir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=ignore_sigint if inherit_sig_ign else None,
        )

    def interrupt_at(self, phase: str) -> None:
        """Wait until the child reaches *phase*, send SIGINT, then let it go on."""
        ready = self.workdir / f"{phase}.ready"
        deadline = time.monotonic() + CHILD_TIMEOUT_S
        while not ready.exists():
            if self.proc.poll() is not None:
                out, err = self.proc.communicate()
                pytest.fail(
                    f"child exited {self.proc.returncode} before {phase}:\n"
                    f"{out.decode()}{err.decode()}"
                )
            if time.monotonic() > deadline:
                pytest.fail(f"child did not reach {phase} in time")
            time.sleep(0.01)
        self.proc.send_signal(signal.SIGINT)
        (self.workdir / f"{phase}.go").touch()

    def drain(self) -> tuple[bytes, bytes]:
        """Both pipes, drained to EOF; fails if the child does not exit by itself."""
        try:
            return self.proc.communicate(timeout=CHILD_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            out, err = self.proc.communicate()
            pytest.fail(
                "the interrupted child did not exit by itself (wedged in shutdown?):\n"
                f"{out.decode(errors='replace')}{err.decode(errors='replace')}"
            )

    def metadata(self) -> dict[str, Any]:
        path = self.execution_folder / "execution_metadata.json"
        assert path.exists(), "the interrupted run left no execution_metadata.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def values(self) -> dict[str, float]:
        return json.loads((self.workdir / "values.json").read_text(encoding="utf-8"))

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.communicate()


@pytest.fixture
def child(tmp_path: Path) -> Iterator[Callable[..., _Child]]:
    """Starts wrapped children; any still running at teardown is killed."""
    started: list[_Child] = []

    def start(user_code: str, *, inherit_sig_ign: bool = False, deployment: bool = False) -> _Child:
        workdir = tmp_path / f"run{len(started)}"
        workdir.mkdir()
        proc = _Child(workdir, user_code, inherit_sig_ign=inherit_sig_ign, deployment=deployment)
        started.append(proc)
        return proc

    yield start
    for proc in started:
        proc.kill()


def _provision_deployment(workdir: Path) -> None:
    """Make *workdir* a deployment repo on a live baseline, so the run lock resolves."""
    (workdir / "build").mkdir()
    (workdir / "profile.yml").write_text("name: probe\n", encoding="utf-8")
    (workdir / "build" / "config.yml").write_text(
        yaml.safe_dump({"control_system": {"type": "epics", "connector": {"epics": {}}}}),
        encoding="utf-8",
    )


def _lock_is_free(path: Path) -> bool:
    """Whether nothing holds the run lock at *path*."""
    fd = os.open(path, os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


def test_sigint_mid_run_tool_persists_its_record_and_releases_the_lock(
    child: Callable[..., _Child],
) -> None:
    """SIGINT under the lock: recorded, nothing written back, the lock freed, the child exits."""
    run = child(_RUN_TOOL_CODE, deployment=True)
    run.interrupt_at("span")
    out, err = run.drain()

    assert run.values() == {**HOME, "A": 5.0}, "what the run moved stays where it stopped"
    stdout, stderr = out.decode(), err.decode()
    assert "AFTER RUN_TOOL" not in stdout
    assert "GUARDED_RUN_RESTORE" not in stdout + stderr, "nothing reports a restore"

    metadata = run.metadata()
    assert metadata["success"] is False
    assert metadata["error_type"] == "KeyboardInterrupt"
    assert _lock_is_free(lock_path("live", run.workdir))


def test_sigint_mid_load_persists_metadata(child: Callable[..., _Child]) -> None:
    """SIGINT while the script loads: the record says so and the child exits itself."""
    run = child(_LOAD_CODE, deployment=True)
    run.interrupt_at("load")
    out, err = run.drain()

    assert "LOADED" not in out.decode()
    metadata = run.metadata()
    assert metadata["success"] is False
    assert metadata["error_type"] == "KeyboardInterrupt"
    assert "loading" in metadata["stdout"]
    # The captured output reaches the pipes, as it does for a finished run.
    assert "loading" in out.decode()
    assert "KeyboardInterrupt" in err.decode()


def test_sigint_mid_load_with_inherited_sig_ign(child: Callable[..., _Child]) -> None:
    """A child started with SIGINT ignored still honours it: the prologue restores it."""
    run = child(_LOAD_CODE, inherit_sig_ign=True, deployment=True)
    run.interrupt_at("load")
    out, _err = run.drain()

    assert "LOADED" not in out.decode()
    metadata = run.metadata()
    assert metadata["success"] is False
    assert metadata["error_type"] == "KeyboardInterrupt"


def test_sigint_plain_script_skips_blocking_atexit(child: Callable[..., _Child]) -> None:
    """A plain interrupted script leaves through ``os._exit``, past a blocking hook."""
    code = _PREAMBLE + textwrap.dedent(
        """
        hold("work")
        while True:
            time.sleep(0.01)
        """
    )
    run = child(code, deployment=True)
    run.interrupt_at("work")
    run.drain()

    assert run.proc.returncode == 0
    metadata = run.metadata()
    assert metadata["error_type"] == "KeyboardInterrupt"
    assert metadata["success"] is False


def test_sigint_leaves_the_record_of_a_script_that_took_the_names(
    child: Callable[..., _Child],
) -> None:
    """The script gives the names of the modules that the end of the run uses to its data."""
    code = _PREAMBLE + textwrap.dedent(
        """
        from pathlib import Path
        announce = Path(_workdir, "work.ready").touch
        print("two readings")
        signal = json = os = sys = traceback = Path = [0.5, 1.0]
        announce()
        while True:
            time.sleep(0.01)
        """
    )
    run = child(code, deployment=True)
    run.interrupt_at("work")
    run.drain()

    assert run.proc.returncode == 0
    metadata = run.metadata()
    assert (metadata["error_type"], metadata["stdout"]) == ("KeyboardInterrupt", "two readings\n")


def test_a_script_can_interrupt_one_of_its_workers(child: Callable[..., _Child]) -> None:
    """The worker gets the ``KeyboardInterrupt``; the other one and the script run on."""
    code = textwrap.dedent(
        """
        import multiprocessing, os, signal

        fork = multiprocessing.get_context("fork")

        def work(ready, go):
            try:
                ready.set()
                go.wait()
            except KeyboardInterrupt:
                os._exit(7)
            os._exit(0)

        go = fork.Event()
        ready = [fork.Event(), fork.Event()]
        workers = [fork.Process(target=work, args=(event, go)) for event in ready]
        for worker, event in zip(workers, ready):
            worker.start()
            event.wait()
        os.kill(workers[0].pid, signal.SIGINT)
        workers[0].join()
        go.set()
        workers[1].join()
        print([worker.exitcode for worker in workers])
        """
    )
    run = child(code, deployment=True)
    run.drain()

    metadata = run.metadata()
    assert (metadata["success"], metadata["stdout"]) == (True, "[7, 0]\n"), metadata


def test_the_lock_waits_for_a_worker_that_takes_a_second_to_leave(
    child: Callable[..., _Child],
) -> None:
    """No other guarded run starts beside a worker that leaves within the 5 s it gets.

    The worker sits in C calls that keep the interpreter to themselves, so it can
    only leave between two of them.
    """
    code = textwrap.dedent(
        """
        import ctypes, fcntl, multiprocessing, os, time

        workdir = os.environ["WRAPPER_INTERRUPT_WORKDIR"]
        ready = os.path.join(workdir, "work.ready")

        def work():
            alive = open(os.path.join(workdir, "alive"), "w")
            fcntl.flock(alive, fcntl.LOCK_EX)
            open(ready, "w").close()
            for _ in range(30):
                ctypes.PyDLL(None).usleep(900_000)

        multiprocessing.get_context("fork").Process(target=work, daemon=True).start()
        while not os.path.exists(ready):
            time.sleep(0.01)
        """
    )
    run = child(code, deployment=True)
    deadline = time.monotonic() + CHILD_TIMEOUT_S
    while not (run.workdir / "work.ready").exists():
        assert run.proc.poll() is None, run.proc.communicate()
        assert time.monotonic() < deadline, "the worker did not start"
        time.sleep(0.01)
    while not _lock_is_free(lock_path("live", run.workdir)):
        assert time.monotonic() < deadline, "the run lock was never freed"
        time.sleep(0.001)
    worker_is_gone = _lock_is_free(run.workdir / "alive")

    assert worker_is_gone
    run.drain()
    assert run.metadata()["success"] is True


@pytest.mark.parametrize("stopped", [True, False], ids=["stopped", "done"])
def test_a_worker_that_cannot_leave_in_time_is_named(
    child: Callable[..., _Child], stopped: bool
) -> None:
    """A worker inside one long C call outlives the wait, and the run says so.

    The script cuts the wait of its run short, so that the test does not take it.
    """
    code = _PREAMBLE + textwrap.dedent(
        f"""
        import ctypes, multiprocessing, select
        select.select = lambda *ends, wait=select.select: wait(*ends[:3], ends[3] and 0.2)

        def work(ready):
            null = os.open(os.devnull, os.O_RDWR)
            os.dup2(null, 1)
            os.dup2(null, 2)
            ready.set()
            ctypes.PyDLL(None).sleep({int(CHILD_TIMEOUT_S)})

        fork = multiprocessing.get_context("fork")
        ready = fork.Event()
        worker = fork.Process(target=work, args=(ready,), name="long-call")
        worker.start()
        ready.wait()
        with open(os.path.join(_workdir, "worker.pid"), "w") as handle:
            handle.write(str(worker.pid))
        hold("work")
        while {stopped}:
            time.sleep(0.01)
        """
    )
    run = child(code, deployment=True)
    try:
        if stopped:
            run.interrupt_at("work")
        else:
            (run.workdir / "work.go").touch()
        run.drain()
    finally:
        os.kill(int((run.workdir / "worker.pid").read_text()), signal.SIGKILL)

    metadata = run.metadata()
    assert metadata["success"] is not stopped
    assert "Still running 5 s after they were told to end: long-call." in metadata["stderr"]


def test_a_stop_in_asyncio_run_cancels_the_main_task_alone(child: Callable[..., _Child]) -> None:
    """The coroutine cleans up in a loop that still runs, with its other tasks alive."""
    code = _PREAMBLE + textwrap.dedent(
        """
        import asyncio

        async def answer(questions):
            while True:
                (await questions.get()).set_result("restored")

        async def scan():
            questions = asyncio.Queue()
            helper = asyncio.create_task(answer(questions))
            open(os.path.join(_workdir, "work.ready"), "w").close()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                reply = asyncio.get_running_loop().create_future()
                questions.put_nowait(reply)
                print(await asyncio.wait_for(reply, 5))
                raise

        asyncio.run(scan())
        """
    )
    run = child(code, deployment=True)
    run.interrupt_at("work")
    run.drain()

    metadata = run.metadata()
    assert (metadata["error_type"], metadata["stdout"]) == ("KeyboardInterrupt", "restored\n")
