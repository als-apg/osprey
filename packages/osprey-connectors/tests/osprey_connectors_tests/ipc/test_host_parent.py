"""Whose child a connector host is, and when that parent counts as gone.

In a container the supervisor is often process 1 itself, so a host whose parent
is 1 may be served by a live supervisor or may have been handed to init by a
dead one. These tests launch real hosts through :func:`spawn_host` with an
interpreter that states the parent PID the test chose, so no container is
needed, and one host whose parent really exits.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from osprey_connectors.ipc import _host as host
from osprey_connectors.ipc._host import SUPERVISOR_PID_ENV
from osprey_connectors.ipc._launch import host_env, spawn_host
from osprey_connectors_tests._paths import PACKAGE_SRC

#: Bound on a child starting, and on it ending once it has a reason to.
BOUND_S = 60.0

#: The PID a supervisor has that is not process 1.
SUPERVISOR = 4242


class StatedParent:
    """An interpreter whose ``os.getppid()`` answers what this test states.

    It also renames the supervisor: the PID :func:`spawn_host` stamped is this
    test process's, and becomes *supervisor*, as both would read inside the
    supervisor's own PID namespace.
    """

    def __init__(self, directory: Path, *, supervisor: int, parent: int) -> None:
        self._parent = directory / "parent"
        self._asked = directory / "asked"
        self.state(parent)
        script = directory / "host.py"
        script.write_text(
            "import os, runpy\n"
            "launcher = str(os.getppid())\n"
            "def getppid():\n"
            f"    with open({str(self._asked)!r}, 'a') as asked:\n"
            "        asked.write('.')\n"
            f"    with open({str(self._parent)!r}) as parent:\n"
            "        return int(parent.read())\n"
            "os.getppid = getppid\n"
            f"if os.environ.get({SUPERVISOR_PID_ENV!r}) == launcher:\n"
            f"    os.environ[{SUPERVISOR_PID_ENV!r}] = '{supervisor}'\n"
            "runpy.run_module('osprey_connectors.ipc._host', run_name='__main__')\n"
        )
        self.python = directory / "python"
        self.python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}"\n')
        self.python.chmod(0o755)

    def state(self, parent: int) -> None:
        """Make *parent* the host's parent from its next question on."""
        fresh = self._parent.with_suffix(".new")
        fresh.write_text(str(parent))
        fresh.replace(self._parent)

    async def asked(self, times: int, process: asyncio.subprocess.Process) -> None:
        """Wait until the host has asked for its parent *times* times, or has ended."""
        async with asyncio.timeout(BOUND_S):
            while process.returncode is None:
                if self._asked.exists() and len(self._asked.read_text()) >= times:
                    return
                await asyncio.sleep(0.05)


@contextlib.asynccontextmanager
async def _hosted(stated: StatedParent):
    env = {**host_env(), "PYTHONPATH": str(PACKAGE_SRC)}
    process = await spawn_host(str(stated.python), env)
    try:
        yield process
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def test_a_host_started_by_process_1_serves_until_its_pipe_closes(tmp_path):
    """A supervisor that is its container's process 1 is a live parent."""
    stated = StatedParent(tmp_path, supervisor=1, parent=1)
    async with _hosted(stated) as process:
        # Once at the start, then at least two of the watchdog's polls.
        await stated.asked(3, process)
        assert process.returncode is None, "the host took its live parent for a dead one"

        process.stdin.close()
        assert await asyncio.wait_for(process.wait(), BOUND_S) == host.EXIT_OK


async def test_a_host_whose_supervisor_died_before_it_looked_exits(tmp_path):
    """Parent 1 from the first look is an orphan when the supervisor was not process 1."""
    stated = StatedParent(tmp_path, supervisor=SUPERVISOR, parent=1)
    async with _hosted(stated) as process:
        assert await asyncio.wait_for(process.wait(), BOUND_S) == host.EXIT_ORPHANED


@pytest.mark.parametrize("adopter", [1, 77], ids=["init", "subreaper"])
async def test_a_host_handed_to_another_parent_exits(tmp_path, adopter):
    stated = StatedParent(tmp_path, supervisor=SUPERVISOR, parent=SUPERVISOR)
    async with _hosted(stated) as process:
        await stated.asked(2, process)
        assert process.returncode is None

        stated.state(adopter)
        assert await asyncio.wait_for(process.wait(), BOUND_S) == host.EXIT_ORPHANED


def test_a_host_whose_supervisor_really_exits_goes_away(tmp_path):
    """The same with nothing stated: the launcher names itself, then exits.

    This process holds the pipe's write end, so the host never reads an end of
    file; only the watchdog can end it.
    """
    read_fd, write_fd = os.pipe()
    log = tmp_path / "host.stderr"
    # The launcher leaves only once the host has recorded it: the host logs the
    # planted EPICS variable it scrubs, after taking that record.
    launcher = (
        "import os, subprocess, sys, time\n"
        "env = dict(os.environ, EPICS_CA_ADDR_LIST='127.0.0.1')\n"
        f"env[{SUPERVISOR_PID_ENV!r}] = str(os.getpid())\n"
        f"log = open({str(log)!r}, 'w')\n"
        "proc = subprocess.Popen(\n"
        "    [sys.executable, '-m', 'osprey_connectors.ipc._host'],\n"
        f"    stdin={read_fd}, stdout=subprocess.DEVNULL, stderr=log, env=env,\n"
        ")\n"
        "print(proc.pid, flush=True)\n"
        f"deadline = time.monotonic() + {BOUND_S}\n"
        f"while not open({str(log)!r}).read() and time.monotonic() < deadline:\n"
        "    time.sleep(0.05)\n"
        "os._exit(0)\n"
    )
    try:
        started = subprocess.run(
            [sys.executable, "-c", launcher],
            cwd=tmp_path,
            env={**host_env(), "PYTHONPATH": str(PACKAGE_SRC)},
            pass_fds=(read_fd,),
            stdout=subprocess.PIPE,
            text=True,
            check=True,
            timeout=2 * BOUND_S,
        )
        orphan = int(started.stdout)
        deadline = time.monotonic() + BOUND_S
        try:
            while time.monotonic() < deadline:
                os.kill(orphan, 0)
                time.sleep(0.1)
        except ProcessLookupError:
            pass
        else:
            os.kill(orphan, signal.SIGKILL)
            pytest.fail(f"orphaned host {orphan} was still alive after {BOUND_S}s")
    finally:
        os.close(read_fd)
        os.close(write_fd)
    assert "is gone" in log.read_text()


@pytest.mark.parametrize(
    ("named", "parent", "recorded"),
    [
        ("1", 1, 1),
        (str(SUPERVISOR), SUPERVISOR, SUPERVISOR),
        (str(SUPERVISOR), 1, None),
        (None, SUPERVISOR, SUPERVISOR),
        (None, 1, None),
    ],
)
def test_the_parent_a_host_records(monkeypatch, named, parent, recorded):
    """Process 1 is recorded only for a supervisor that named itself as process 1."""
    if named is None:
        monkeypatch.delenv(SUPERVISOR_PID_ENV, raising=False)
    else:
        monkeypatch.setenv(SUPERVISOR_PID_ENV, named)
    monkeypatch.setattr(host.os, "getppid", lambda: parent)

    assert host._record_parent() == recorded
    assert SUPERVISOR_PID_ENV not in os.environ
    assert host._parent_changed(recorded) is (recorded is None)
