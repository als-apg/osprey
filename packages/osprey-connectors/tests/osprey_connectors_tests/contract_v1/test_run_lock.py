"""The run lock: one read-write run per control target, through its public calls.

Pinned here, as V1 has it: where the lock directory is (the ``root`` argument,
then ``OSPREY_GUARDED_RUN_DIR``, then a deployment repo's ``var/guarded_run``,
else a refusal), that a second run on a target is busy from this process and
from another, the holder record's on-disk format and its tolerant reading, the
readonly refusal, and the run's context.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from osprey_connectors.posture_env import POSTURE_ENV_VAR, SANDBOX_MODE
from osprey_connectors.run_lock import (
    ENV_CONTROL_IDENTITY,
    GUARDED_RUN_DIR,
    LOCK_DIR_ENV_VAR,
    LOCK_FILE_NAME,
    ActionContext,
    GuardedRunDirError,
    OspreyRunBusy,
    OspreyWriteRefused,
    guarded_run_dir,
    held_context,
    lock,
)

#: Seconds a helper process may take to start and take or try the lock.
CHILD_TIMEOUT_S = 60.0

#: A helper that holds the lock file ``argv[1]`` with the text ``argv[2]`` in it
#: until its stdin closes: another release's holder, as the disk shows it.
_RECORD_HOLDER = """
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o664)
fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
os.ftruncate(fd, 0)
os.pwrite(fd, sys.argv[2].encode("utf-8"), 0)
print("held", flush=True)
sys.stdin.read()
"""


@pytest.fixture(autouse=True)
def away(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A working directory that is no deployment, no lock directory named, writes allowed."""
    away = tmp_path / "away"
    away.mkdir()
    monkeypatch.chdir(away)
    for name in (LOCK_DIR_ENV_VAR, POSTURE_ENV_VAR, ENV_CONTROL_IDENTITY, "OSPREY_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OSPREY_CONTROL_TARGET", "live")
    return away


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "locks"


def _record(directory: Path) -> dict[str, object] | None:
    text = (directory / LOCK_FILE_NAME).read_text(encoding="utf-8")
    return json.loads(text) if text else None


@contextmanager
def _held_by_another_process(lock_file: Path, record: str) -> Iterator[None]:
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    child = subprocess.Popen(
        [sys.executable, "-c", _RECORD_HOLDER, str(lock_file), record],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "held"
        yield
    finally:
        assert child.stdin is not None
        child.stdin.close()
        child.wait(timeout=CHILD_TIMEOUT_S)


# -- the lock directory ----------------------------------------------------------


def test_a_root_argument_holds_the_lock_under_it(root: Path) -> None:
    with lock("live", root=root) as directory:
        assert directory == root / "live"
        assert (directory / LOCK_FILE_NAME).is_file()
    assert guarded_run_dir("live", root=root) == root / "live"


def test_the_environment_variable_names_the_lock_directory(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LOCK_DIR_ENV_VAR, str(root))
    with lock("va") as directory:
        assert directory == root / "va"


def test_a_root_argument_wins_over_the_environment_variable(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LOCK_DIR_ENV_VAR, str(tmp_path / "elsewhere"))
    with lock("live", root=root) as directory:
        assert directory == root / "live"
    assert not (tmp_path / "elsewhere").exists()


def test_a_deployment_repo_holds_the_lock_in_its_state_zone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "profile.yml").write_text("name: probe\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    with lock("live") as directory:
        assert directory == repo / "var" / GUARDED_RUN_DIR / "live"


def test_the_environment_variable_wins_over_the_deployment_repo(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "profile.yml").write_text("name: probe\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.setenv(LOCK_DIR_ENV_VAR, str(root))
    with lock("live") as directory:
        assert directory == root / "live"
    assert not (repo / "var").exists()


def test_without_any_lock_directory_the_lock_is_refused(away: Path) -> None:
    with pytest.raises(GuardedRunDirError, match=LOCK_DIR_ENV_VAR):
        with lock("live"):
            pytest.fail("no run starts without a lock")
    assert list(away.iterdir()) == [], "nothing is created anywhere"


@pytest.mark.parametrize("given", ["argument", "variable"])
def test_a_relative_lock_directory_is_refused(
    given: str, away: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if given == "variable":
        monkeypatch.setenv(LOCK_DIR_ENV_VAR, "locks")
    with pytest.raises(GuardedRunDirError, match="not an absolute path"):
        with lock("live", root="locks" if given == "argument" else None):
            pytest.fail("no run starts on a relative lock directory")
    assert list(away.iterdir()) == []


def test_an_unknown_target_is_refused(root: Path) -> None:
    with pytest.raises(GuardedRunDirError, match="Unknown control target"):
        with lock("elsewhere", root=root):
            pytest.fail("an unknown target has no lock")


# -- one run per target ----------------------------------------------------------


def test_a_second_run_in_this_process_is_busy_and_the_lock_frees_on_exit(root: Path) -> None:
    with lock("live", root=root) as directory:
        with pytest.raises(OspreyRunBusy) as caught:
            with lock("live", root=root):
                pytest.fail("a busy run never starts")
        # Another target is another lock, but a process holds one at a time.
        with pytest.raises(RuntimeError):
            with lock("va", root=root):
                pytest.fail("a process holds one run lock")
    assert caught.value.root == str(directory)
    assert caught.value.pid == os.getpid()
    assert caught.value.target == "live"
    with lock("live", root=root):
        pass


def test_a_run_in_another_process_is_busy(root: Path) -> None:
    child = textwrap.dedent(
        """
        import sys
        from osprey_connectors.run_lock import OspreyRunBusy, lock
        try:
            with lock("live", root=sys.argv[1]):
                print("acquired")
        except OspreyRunBusy as busy:
            print("busy", busy.pid)
        """
    )
    with lock("live", root=root):
        held = subprocess.run(
            [sys.executable, "-c", child, str(root)],
            capture_output=True,
            text=True,
            timeout=CHILD_TIMEOUT_S,
            check=True,
        )
    free = subprocess.run(
        [sys.executable, "-c", child, str(root)],
        capture_output=True,
        text=True,
        timeout=CHILD_TIMEOUT_S,
        check=True,
    )
    assert held.stdout.split() == ["busy", str(os.getpid())]
    assert free.stdout.split() == ["acquired"]


def test_join_runs_under_the_hold_of_this_process(root: Path) -> None:
    context = ActionContext(target="live", owner="alice", approved_target="live", tool="execute")
    with lock("live", context=context, root=root) as directory:
        with lock("live", join=True, root=root) as joined:
            assert joined == directory
            assert held_context() == context
        assert _record(directory) is not None, "a join releases nothing"
    assert held_context() is None


# -- the holder record -----------------------------------------------------------


def test_the_holder_record_names_the_run_and_is_emptied_on_release(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_CONTROL_IDENTITY, "ops")
    context = ActionContext(
        target="live", owner="alice", approved_target="live", tool="pyaml_measure"
    )
    with lock("live", context=context, root=root) as directory:
        record = _record(directory)
    assert record is not None
    assert set(record) == {"pid", "started", "owner", "target", "identity", "tool"}
    assert record["pid"] == os.getpid()
    assert isinstance(record["started"], str) and record["started"].endswith("Z")
    assert (record["owner"], record["target"], record["identity"], record["tool"]) == (
        "alice",
        "live",
        "ops",
        "pyaml_measure",
    )
    assert _record(directory) is None


def test_a_record_with_unknown_and_missing_keys_names_only_what_it_holds(root: Path) -> None:
    record = json.dumps({"pid": 4242, "tool": "pyaml_measure", "owner": 7, "kind": "a newer key"})
    with _held_by_another_process(root / "live" / LOCK_FILE_NAME, record):
        with pytest.raises(OspreyRunBusy) as caught:
            with lock("live", root=root):
                pytest.fail("a busy run never starts")
    busy = caught.value
    assert busy.pid == 4242
    assert busy.tool == "pyaml_measure"
    assert (busy.started, busy.owner, busy.target, busy.identity) == (None, None, None, None)
    lines = str(busy).splitlines()
    assert lines[0] == "the target is busy: a pyAML measurement is running on it"
    assert lines[1:] == ["pid 4242", f"lock {root / 'live'}"]


def test_an_unreadable_record_is_a_holder_of_whom_nothing_is_known(root: Path) -> None:
    with _held_by_another_process(root / "live" / LOCK_FILE_NAME, "not json"):
        with pytest.raises(OspreyRunBusy) as caught:
            with lock("live", root=root):
                pytest.fail("a busy run never starts")
    assert caught.value.pid is None
    assert str(caught.value).splitlines()[0] == (
        "the target is busy: another guarded run is running on it"
    )


def test_the_lock_is_an_flock_on_the_lock_file(root: Path) -> None:
    with lock("live", root=root) as directory:
        fd = os.open(directory / LOCK_FILE_NAME, os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)


# -- refusals before the lock ----------------------------------------------------


def test_a_readonly_run_is_refused_before_the_lock_is_taken(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(POSTURE_ENV_VAR, SANDBOX_MODE)
    with pytest.raises(OspreyWriteRefused, match="readonly"):
        with lock("live", root=root):
            pytest.fail("a readonly run takes no lock")
    assert not root.exists()


def test_a_context_for_another_target_is_refused(root: Path) -> None:
    context = ActionContext(target="va", owner=None, approved_target="va")
    with pytest.raises(RuntimeError, match="cannot hold a context"):
        with lock("live", context=context, root=root):
            pytest.fail("a run holds only its own target's context")
    assert held_context() is None
