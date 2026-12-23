"""The run lock's mechanics: modes, planted names, threads and forks.

The public behaviour (where the directory is, busy, the holder record) is
pinned in ``contract_v1/test_run_lock.py``. Here: the modes a created
directory and lock get, the refusal of a link or a second name planted where
the lock or a guarded-run level should be, a thread that asks again, and a
forked child, which never holds the lock.
"""

from __future__ import annotations

import contextlib
import os
import signal
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from osprey_connectors import run_lock
from osprey_connectors.run_lock import (
    GUARDED_RUN_DIR,
    GUARDED_RUN_DIR_MODE,
    LOCK_DIR_ENV_VAR,
    LOCK_FILE_NAME,
    GuardedRunDirError,
    OspreyRunBusy,
    lock,
)


@pytest.fixture(autouse=True)
def _fresh_run_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A run state that holds nothing, and no ambient lock directory or posture."""
    monkeypatch.setattr(run_lock, "_LOCK", threading.Lock())
    monkeypatch.setattr(run_lock, "_STATE", run_lock._RunState())
    monkeypatch.delenv(LOCK_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv("OSPREY_EXECUTION_MODE", raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "locks"


def test_created_levels_and_lock_are_shared_with_the_group(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "profile.yml").write_text("name: probe\n", encoding="utf-8")
    os.chdir(repo)
    previous = os.umask(0o077)
    try:
        with lock("live") as directory:
            pass
    finally:
        os.umask(previous)

    assert stat.S_IMODE(os.stat(directory / LOCK_FILE_NAME).st_mode) == 0o664
    in_group = os.geteuid() == 0 or os.stat(directory).st_gid in os.getgroups()
    expected = GUARDED_RUN_DIR_MODE if in_group else GUARDED_RUN_DIR_MODE & ~stat.S_ISGID
    for level in (directory, directory.parent):
        assert stat.S_IMODE(os.stat(level).st_mode) == expected


def test_a_link_at_the_targets_directory_is_refused(root: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    root.mkdir()
    (root / "live").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(GuardedRunDirError, match="a guarded-run directory is never a link"):
        with lock("live", root=root):
            pytest.fail("no lock through a link")
    assert list(elsewhere.iterdir()) == []


def test_a_link_at_guarded_run_in_a_repo_is_refused(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "var").mkdir(parents=True)
    (repo / "profile.yml").write_text("name: probe\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (repo / "var" / GUARDED_RUN_DIR).symlink_to(elsewhere, target_is_directory=True)
    os.chdir(repo)
    with pytest.raises(GuardedRunDirError, match="is a link"):
        with lock("live"):
            pytest.fail("no lock through a link")
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("planted", ["symlink", "hard_link", "directory"])
def test_a_planted_name_at_the_lock_is_refused(root: Path, tmp_path: Path, planted: str) -> None:
    (root / "live").mkdir(parents=True)
    path = root / "live" / LOCK_FILE_NAME
    other = tmp_path / "other"
    other.write_text("", encoding="utf-8")
    if planted == "symlink":
        path.symlink_to(other)
    elif planted == "hard_link":
        os.link(other, path)
    else:
        path.mkdir()
    refusal = {
        "symlink": "is a link",
        "hard_link": "has 2 hard links",
        "directory": "is not a regular file",
    }[planted]
    with pytest.raises(GuardedRunDirError, match=refusal):
        with lock("live", root=root):
            pytest.fail("no lock on a planted name")
    assert other.read_text(encoding="utf-8") == ""


def test_another_thread_of_the_holding_process_is_busy(root: Path) -> None:
    seen: list[Exception] = []

    def ask() -> None:
        # The refusal is raised in the thread; it is handed back for the assert.
        try:
            with lock("live", root=root):
                pass
        except Exception as exc:
            seen.append(exc)

    with lock("live", root=root):
        thread = threading.Thread(target=ask)
        thread.start()
        thread.join()
    assert len(seen) == 1 and isinstance(seen[0], OspreyRunBusy)


#: A holder that forks under its hold. The child reports whether it sees a
#: hold and then lives on until killed; the parent reports its child's pid and
#: waits for its stdin to close.
_FORKING_HOLDER = """
import os, sys, time
from osprey_connectors import run_lock
with run_lock.lock("live", root=sys.argv[1]):
    pid = os.fork()
    if pid == 0:
        print("child", run_lock.held_context() is None and run_lock._STATE.hold is None, flush=True)
        time.sleep(600)
        os._exit(0)
    print("parent", pid, flush=True)
    sys.stdin.read()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is POSIX")
# A child that inherits the held run-state lock never reports: fail, do not hang.
@pytest.mark.timeout(60, method="signal")
def test_a_forked_child_holds_nothing_and_killing_the_holder_frees_the_lock(root: Path) -> None:
    holder = subprocess.Popen(
        [sys.executable, "-c", _FORKING_HOLDER, str(root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    child = None
    try:
        assert holder.stdout is not None
        lines = dict(holder.stdout.readline().split() for _ in range(2))
        child = int(lines["parent"])
        assert lines["child"] == "True", "a forked child sees no hold"
        with pytest.raises(OspreyRunBusy):
            with lock("live", root=root):
                pytest.fail("the holder still holds the lock")
        holder.kill()
        holder.wait(timeout=60)
        # The forked child is alive, and holds nothing.
        os.kill(child, 0)
        with lock("live", root=root):
            pass
    finally:
        holder.kill()
        holder.wait(timeout=60)
        if child is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(child, signal.SIGKILL)
