"""A Bluesky plan holds its target's run lock from its first write to its end.

The worker's RunEngine runs every plan through
:func:`~osprey.services.bluesky_bridge.run_lock.holding_run_lock`. These rows
drive it as the plain generator it is, for when the lock is taken and released,
and through a real ``RunEngine`` for what reaches the connector: a plan that
meets a held target fails before any write, and a paused plan keeps the lock
until it is aborted.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from bluesky import Msg, RunEngine
from bluesky import plan_stubs as bps
from bluesky.utils import RunEngineInterrupted

import osprey.runtime._run_state as _run_state
from osprey.runtime import ENV_CONTROL_TARGET
from osprey.runtime.guarded_run import (
    BLUESKY_PLAN_TOOL,
    ENV_CONTROL_IDENTITY,
    OspreyRunBusy,
)
from osprey.services.bluesky_bridge.devices.connector import ConnectorSettable
from osprey.services.bluesky_bridge.plan_writes import ChannelWrite
from osprey.services.bluesky_bridge.run_lock import (
    attach,
    holding_run_lock,
    run_lock_preprocessor,
)
from tests._guarded_run import HELD_STARTED, held_lock, reset_run_state, write_config
from tests.services.bluesky_bridge._fake_connector import FakeConnector

_CHANNEL = "SR:BEND:SETPOINT"

#: A script's holder record, as the executor's sandbox writes it.
_SCRIPT_RECORD = json.dumps(
    {
        "pid": 4242,
        "started": HELD_STARTED,
        "owner": "bob",
        "target": "live",
        "identity": "osprey-ops",
        "tool": "execute",
    }
)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A deployment repo on a live baseline, entered and stamped ``live``, nothing held."""
    root = tmp_path / "repo"
    (root / "build").mkdir(parents=True)
    (root / "profile.yml").write_text("name: probe\n", encoding="utf-8")
    write_config(root)
    monkeypatch.chdir(root)
    monkeypatch.setenv(ENV_CONTROL_TARGET, "live")
    monkeypatch.delenv("OSPREY_EXECUTION_MODE", raising=False)
    monkeypatch.delenv(ENV_CONTROL_IDENTITY, raising=False)
    reset_run_state(monkeypatch)
    return root


class _Writer:
    """A device whose ``set`` writes one channel, as a plan device states it."""

    name = "writer"

    def set(self, value: Any) -> None:  # noqa: ARG002 - the verb the RunEngine would call
        raise AssertionError("never called: these rows drive no RunEngine")

    def set_writes(self, value: Any) -> tuple[ChannelWrite, ...]:
        return (ChannelWrite(_CHANNEL, value),)


class _Reader:
    """A device a plan only reads."""

    name = "reader"


def _hold() -> Any:
    return _run_state.STATE.hold


class _Plan:
    """A plan that reads, writes, reads again, recording how it ended."""

    def __init__(self, *, writes: bool = True) -> None:
        self.writes = writes
        self.ended: str | None = None
        self.yielded: list[str] = []

    def __iter__(self) -> Iterator[Any]:
        return self.run()

    def run(self) -> Iterator[Any]:
        try:
            for message in (
                Msg("read", _Reader()),
                *((Msg("set", _Writer(), 1.0),) if self.writes else ()),
                Msg("read", _Reader()),
            ):
                self.yielded.append(message.command)
                yield message
        except GeneratorExit:
            self.ended = "closed"
            raise
        except BaseException as exc:
            self.ended = type(exc).__name__
            raise
        self.ended = "returned"


@pytest.mark.usefixtures("repo")
def test_a_plan_takes_the_lock_at_its_first_write_and_keeps_it_to_its_end() -> None:
    plan = _Plan()
    run = holding_run_lock("live", plan)

    assert next(run).command == "read"
    assert _hold() is None, "no lock before the first write"
    assert run.send(None).command == "set"
    hold = _hold()
    assert hold is not None and hold.target == "live"
    assert hold.context.tool == BLUESKY_PLAN_TOOL
    assert hold.context.approved_target == "live"
    assert run.send(None).command == "read"
    assert _hold() is hold, "a suspended plan, a paused one included, keeps the lock"
    with pytest.raises(StopIteration):
        run.send(None)

    assert _hold() is None
    assert plan.ended == "returned"


@pytest.mark.usefixtures("repo")
def test_a_plan_that_writes_nothing_never_takes_the_lock() -> None:
    plan = _Plan(writes=False)

    for _ in holding_run_lock("live", plan):
        assert _hold() is None

    assert plan.yielded == ["read", "read"]


@pytest.mark.usefixtures("repo")
@pytest.mark.parametrize("end", ["close", "throw"])
def test_every_end_of_a_plan_releases_the_lock(end: str) -> None:
    """``close`` is what an abort or a halt does; a thrown exception, a stop or a failure."""
    plan = _Plan()
    run = holding_run_lock("live", plan)
    next(run)
    run.send(None)
    assert _hold() is not None

    if end == "close":
        run.close()
        assert plan.ended == "closed"
    else:
        with pytest.raises(ValueError):
            run.throw(ValueError("the plan failed"))
        assert plan.ended == "ValueError"

    assert _hold() is None


@pytest.mark.usefixtures("repo")
def test_a_read_only_run_takes_no_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """The connector refuses a read-only run's write in its own words."""
    monkeypatch.setenv("OSPREY_EXECUTION_MODE", "readonly")

    for _ in holding_run_lock("live", _Plan()):
        assert _hold() is None


def test_a_plan_on_a_held_target_fails_at_its_first_write_naming_the_holder(repo: Path) -> None:
    plan = _Plan()
    run = holding_run_lock("live", plan)

    with held_lock("live", content=_SCRIPT_RECORD, root=repo):
        assert next(run).command == "read"
        with pytest.raises(OspreyRunBusy) as busy:
            run.send(None)

    assert plan.yielded == ["read", "set"], "the write was built but never yielded on"
    assert plan.ended == "closed"
    assert _hold() is None
    lines = str(busy.value).splitlines()
    assert lines[0] == "target live is busy: a script is running on it"
    assert "owner bob" in lines and "pid 4242" in lines


# --- through a real RunEngine -------------------------------------------------


def _engine() -> RunEngine:
    run_engine = RunEngine(context_managers=[])
    attach(run_engine, "live")
    return run_engine


class _HoldRecorder(FakeConnector):
    """A connector that notes, for every write, which tool held the run lock then."""

    def __init__(self) -> None:
        super().__init__()
        self.held_by: list[tuple[str, str | None]] = []

    async def write_channel_checked(self, channel_address: str, value: Any, **kwargs: Any):
        hold = _hold()
        self.held_by.append((channel_address, None if hold is None else hold.context.tool))
        return await super().write_channel_checked(channel_address, value, **kwargs)


_STOP = "SR:BEND:STOP"


class _StoppingSettable(ConnectorSettable):
    """A settable whose ``stop()`` writes, as a positioner left mid-move writes its stop.

    The RunEngine calls ``stop()`` on every object a plan set, in its own
    cleanup after the plan generator has ended.
    """

    async def stop(self, *, success: bool = True) -> None:  # noqa: ARG002 - the bluesky verb signature
        await self._osprey_connector.write_channel_checked(_STOP, 1)


def _every_write_under_the_plan_lock(connector: _HoldRecorder) -> None:
    assert connector.held_by, "the plan wrote"
    assert all(tool == BLUESKY_PLAN_TOOL for _, tool in connector.held_by), connector.held_by


def test_a_busy_plan_puts_nothing_on_the_machine(repo: Path) -> None:
    connector = FakeConnector()
    device = ConnectorSettable(connector, _CHANNEL, name="bend")

    with held_lock("live", content=_SCRIPT_RECORD, root=repo):
        with pytest.raises(OspreyRunBusy, match="a script is running on it"):
            _engine()(bps.mv(device, 2.0))

    assert connector.write_calls == []
    assert _hold() is None


@pytest.mark.usefixtures("repo")
def test_a_plan_writes_under_the_lock_and_frees_it_when_it_ends() -> None:
    seen: list[Any] = []

    class _Recording(FakeConnector):
        async def write_channel_checked(self, channel_address: str, value: Any, **kwargs: Any):
            hold = _hold()
            seen.append(None if hold is None else hold.context.tool)
            return await super().write_channel_checked(channel_address, value, **kwargs)

    connector = _Recording()
    device = ConnectorSettable(connector, _CHANNEL, name="bend")

    _engine()(bps.mv(device, 2.0))

    assert seen == [BLUESKY_PLAN_TOOL]
    assert _hold() is None


@pytest.mark.usefixtures("repo")
def test_a_failing_plan_frees_the_lock() -> None:
    device = ConnectorSettable(FakeConnector(), _CHANNEL, name="bend")

    def failing() -> Iterator[Any]:
        yield from bps.mv(device, 2.0)
        raise ValueError("the plan failed")

    with pytest.raises(ValueError, match="the plan failed"):
        _engine()(failing())

    assert _hold() is None


@pytest.mark.usefixtures("repo")
def test_a_paused_plan_keeps_the_lock_until_it_is_aborted() -> None:
    device = ConnectorSettable(FakeConnector(), _CHANNEL, name="bend")
    run_engine = _engine()

    def pausing() -> Iterator[Any]:
        yield from bps.mv(device, 2.0)
        yield Msg("checkpoint")
        yield Msg("pause")
        yield from bps.mv(device, 3.0)

    with pytest.raises(RunEngineInterrupted):
        run_engine(pausing())
    assert run_engine.state == "paused"
    assert _hold() is not None and _hold().context.tool == BLUESKY_PLAN_TOOL

    run_engine.abort()

    assert _hold() is None


@pytest.mark.usefixtures("repo")
@pytest.mark.parametrize("end", ["return", "halt"])
def test_the_engines_own_stop_after_the_plan_writes_under_the_lock(end: str) -> None:
    """The RunEngine's ``stop()`` of what a plan moved runs after the plan has ended."""
    connector = _HoldRecorder()
    device = _StoppingSettable(connector, _CHANNEL, name="bend")
    run_engine = _engine()

    def plan() -> Iterator[Any]:
        yield from bps.mv(device, 2.0)
        if end == "halt":
            yield Msg("checkpoint")
            yield Msg("pause")

    if end == "halt":
        with pytest.raises(RunEngineInterrupted):
            run_engine(plan())
        connector.held_by.clear()
        run_engine.halt()
        assert [address for address, _ in connector.held_by] == [_STOP]
    else:
        run_engine(plan())
        assert [address for address, _ in connector.held_by] == [_CHANNEL, _STOP]

    _every_write_under_the_plan_lock(connector)
    assert _hold() is None


@pytest.mark.usefixtures("repo")
def test_an_abort_during_the_restore_writes_every_restore_under_the_lock() -> None:
    """A plan that restores its setpoint on an abort, as the ORM plan does.

    The abort lands while the plan is paused mid-sweep; the restore in the
    plan's ``finally`` is cut by a second control exception and issued once
    more, and the RunEngine's own stop follows. Every write is under the
    plan's lock, and nothing is written once it is released.
    """
    from bluesky.preprocessors import RunEngineControlException
    from bluesky.utils import RequestAbort

    connector = _HoldRecorder()
    device = _StoppingSettable(connector, _CHANNEL, name="bend")
    run_engine = _engine()
    restores: list[str] = []

    def sweep() -> Iterator[Any]:
        try:
            yield from bps.mv(device, 2.0)
            yield Msg("checkpoint")
            yield Msg("pause")
            yield from bps.mv(device, 3.0)
        finally:
            try:
                restores.append("first")
                if len(restores) == 1:
                    raise RequestAbort()  # the abort landing during the restore
                yield from bps.mv(device, 1.0)
            except RunEngineControlException:
                restores.append("again")
                yield from bps.mv(device, 1.0)
                raise

    with pytest.raises(RunEngineInterrupted):
        run_engine(sweep())
    run_engine.abort()

    assert restores == ["first", "again"]
    assert [address for address, _ in connector.held_by] == [_CHANNEL, _STOP, _CHANNEL, _STOP]
    _every_write_under_the_plan_lock(connector)
    assert _hold() is None
    writes = len(connector.write_calls)
    _engine()(bps.null())
    assert len(connector.write_calls) == writes, "nothing is written once the lock is released"


@pytest.mark.usefixtures("repo")
def test_a_plan_driven_without_an_engine_releases_at_its_end() -> None:
    """Without :func:`attach`, the preprocessor's lock ends with the plan generator."""
    run = run_lock_preprocessor("live")(_Plan())
    for _ in run:
        pass

    assert _hold() is None


# --- an armed queue -------------------------------------------------------------


def test_an_armed_queue_stops_on_a_plan_that_failed_busy() -> None:
    """The RE manager stops the queue on a failed item and turns autostart off.

    A plan refused busy is a failed plan: the worker reports ``failed`` with
    ``Plan failed: <message>``. The manager puts the item back at the front of
    the queue and disarms autostart, so an armed queue does not retry it. This
    pins the manager's own handling of that report, under the queue mode OSPREY
    runs (``ignore_failures`` off).
    """
    import asyncio
    from types import SimpleNamespace

    from bluesky_queueserver.manager.manager import MState, RunEngineManager

    busy = OspreyRunBusy("/repo/var/guarded_run/live", 7, "s", "bob", "live", None, "execute")
    stopped: list[dict[str, Any]] = []
    states: list[tuple[Any, bool]] = []

    async def plan_report() -> tuple[dict[str, Any], str]:
        return (
            {
                "plan_state": "failed",
                "success": False,
                "result": "",
                "uids": [],
                "scan_ids": [],
                "err_msg": f"Plan failed: {busy}",
                "traceback": "",
                "stop_queue": False,
            },
            "",
        )

    async def set_processed_item_as_stopped(**kwargs: Any) -> None:
        stopped.append(kwargs)

    async def set_processed_item_as_completed(**_kwargs: Any) -> None:
        raise AssertionError("a failed item is never completed")

    def set_manager_state(state: Any, *, autostart_disable: bool = False) -> None:
        states.append((state, autostart_disable))

    manager = SimpleNamespace(
        _worker_request_plan_report=plan_report,
        _plan_queue=SimpleNamespace(
            plan_queue_mode={"loop": False, "ignore_failures": False},
            set_processed_item_as_stopped=set_processed_item_as_stopped,
            set_processed_item_as_completed=set_processed_item_as_completed,
        ),
        _set_manager_state=set_manager_state,
        _loop=SimpleNamespace(create_task=lambda _value: None),
        _status_update=lambda: None,
    )

    asyncio.run(RunEngineManager._process_plan_report(manager))  # type: ignore[arg-type]

    assert [entry["exit_status"] for entry in stopped] == ["failed"]
    assert "a script is running on it" in stopped[0]["err_msg"]
    assert states == [(MState.IDLE, True)]


# --- across the executor ------------------------------------------------------


def test_a_running_plan_makes_a_pyaml_measurement_fail_busy_naming_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey_connectors.workspace import reset_config_cache
    from pyaml_cs_osprey._run import MEASURE_TOOL
    from tests.mcp_server.python_executor.test_approved_call_forwarding import _Sandbox

    sandbox = _Sandbox(tmp_path / "repo", {"Q": 3.0})
    monkeypatch.chdir(sandbox.root)
    monkeypatch.setenv(ENV_CONTROL_TARGET, "live")
    monkeypatch.delenv("OSPREY_EXECUTION_MODE", raising=False)
    monkeypatch.delenv("OSPREY_CONFIG", raising=False)
    monkeypatch.delenv("CONFIG_FILE", raising=False)
    reset_run_state(monkeypatch)
    reset_config_cache()
    sentinel = sandbox.root / "sentinel"

    run = holding_run_lock("live", _Plan())
    next(run)
    run.send(None)
    try:
        metadata = sandbox.run(
            {}, f"open({str(sentinel)!r}, 'w').write('ran')\nresults = {{}}", tool=MEASURE_TOOL
        )
    finally:
        run.close()

    assert metadata["success"] is False
    assert metadata["error_type"] == "OspreyRunBusy"
    assert "target live is busy: a Bluesky plan is running on it" in metadata["error"]
    assert not sentinel.exists(), "the measurement never started"
