"""The framework's run lock and osprey-connectors' ``run_lock`` are one lock.

Until the framework's floor reaches the connectors release that ships
:mod:`osprey_connectors.run_lock`, the framework keeps its own copy
(:mod:`osprey.runtime.guarded_run`). A deployment may run both at once, so
they must take the same file for a target in a deployment repo, write the same
holder record and word a busy target the same way: a run held through one is
busy through the other, naming the same holder. The names the two spell
separately are held equal here.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

import pytest

import osprey.runtime.guarded_run as framework
import osprey_connectors.run_lock as connectors
from osprey.runtime import ENV_CONTROL_TARGET
from tests._guarded_run import reset_run_state, write_config

#: The context both copies hold the lock under.
FRAMEWORK_CONTEXT = framework.ActionContext(
    target="live", owner="alice", approved_target="live", tool="pyaml_measure"
)
CONNECTORS_CONTEXT = connectors.ActionContext(
    target="live", owner="alice", approved_target="live", tool="pyaml_measure"
)


@pytest.fixture(autouse=True)
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A host deployment repo whose default target is ``live``, entered and stamped ``live``."""
    root = tmp_path / "repo"
    (root / "build").mkdir(parents=True)
    (root / "profile.yml").write_text("name: probe\n", encoding="utf-8")
    write_config(root, {"enabled": False})
    monkeypatch.chdir(root)
    monkeypatch.setenv(ENV_CONTROL_TARGET, "live")
    monkeypatch.setenv(framework.ENV_CONTROL_IDENTITY, "ops")
    monkeypatch.delenv(connectors.LOCK_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv("OSPREY_EXECUTION_MODE", raising=False)
    reset_run_state(monkeypatch)
    return root


def test_the_names_both_spell_are_equal() -> None:
    assert connectors._ENV_CONTROL_TARGET == ENV_CONTROL_TARGET
    for name in (
        "GUARDED_RUN_DIR",
        "LOCK_FILE_NAME",
        "GUARDED_RUN_DIR_MODE",
        "ENV_CONTROL_IDENTITY",
        "BLUESKY_PLAN_TOOL",
        "_HOLDER_WORDS",
        "_READONLY_REASON",
    ):
        assert getattr(connectors, name) == getattr(framework, name), name


def test_both_resolve_one_directory() -> None:
    assert connectors.guarded_run_dir(None) == framework.guarded_run_dir(None)


def _busy_through(take: Callable[[str], AbstractContextManager[Path]]) -> BaseException:
    with pytest.raises(Exception) as caught:
        with take("live"):
            pytest.fail("a run held through the other copy is busy")
    return caught.value


def _fields(busy: BaseException) -> tuple[object, ...]:
    return tuple(
        getattr(busy, key)
        for key in ("root", "pid", "started", "owner", "target", "identity", "tool")
    )


def test_a_framework_hold_is_busy_through_connectors() -> None:
    with framework.lock("live", context=FRAMEWORK_CONTEXT):
        busy = _busy_through(connectors.lock)
        same = _busy_through(framework.lock)
    assert isinstance(busy, connectors.OspreyRunBusy)
    assert busy.pid == os.getpid() and busy.owner == "alice" and busy.identity == "ops"
    assert _fields(busy) == _fields(same)
    assert str(busy) == str(same)


def test_a_connectors_hold_is_busy_through_the_framework() -> None:
    with connectors.lock("live", context=CONNECTORS_CONTEXT):
        busy = _busy_through(framework.lock)
        same = _busy_through(connectors.lock)
    assert isinstance(busy, framework.OspreyRunBusy)
    assert busy.tool == "pyaml_measure"
    assert _fields(busy) == _fields(same)
    assert str(busy) == str(same)
