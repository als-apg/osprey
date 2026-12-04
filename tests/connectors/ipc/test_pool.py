"""The connector-host pool, driving real child processes.

Every child here is a real ``python -m osprey_connectors.ipc._host`` process
serving a mock connector, loaded by dotted path from
``packages/osprey-connectors/tests/osprey_connectors_tests/ipc/_pool_connectors.py`` so that each test can pick the one
misbehaviour it needs: a hanging channel, a failing ``connect()``, a
``connect()`` that never returns. No network and no EPICS are involved; the
two-IOC Channel Access suite beside this file covers the real protocol.

Each test runs in a scratch directory with ``CONFIG_FILE`` removed from the
environment, so a child reads only the config file its test hands the pool, and
with an agent-data root of its own, so the parent's write verdict and the
child's read the same record: every switch off unless the test turns one on.
"""

import asyncio
import contextlib
import gc
import logging
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

import osprey_connectors
from osprey_connectors import control_context
from osprey_connectors import process as process_module
from osprey_connectors import recovery as recovery_module
from osprey_connectors.control_system._base import WriteOutcome
from osprey_connectors.errors import (
    ChannelNotFoundError,
    ChannelReadFailedError,
    ChannelUnreachableError,
    ClientLibraryRefusedError,
    ConnectorInternalError,
    ConnectorUnavailableError,
)
from osprey_connectors.factory import ConnectorFactory
from osprey_connectors.ipc import _pool as pool_module
from osprey_connectors.ipc._host import START_PHASES
from osprey_connectors.ipc._pool import (
    ConnectorHostError,
    ConnectorHostLostError,
    ConnectorHostPool,
    ConnectorHostStartError,
    ConnectorHostUnresponsiveError,
    ConnectorHostWriteTimeoutError,
    PooledConnector,
)
from osprey_connectors.ipc._proxy import (
    ChildUnresponsiveError,
    ConnectorHostProxy,
    raised_by_child,
)
from osprey_connectors.recovery import RecoveryAction, Timing
from osprey_connectors.refusals import refusal_phrase
from osprey_connectors_tests._harness._control_context_fixtures import write_control_context
from osprey_connectors_tests._write_fakes import arm_switch
from osprey_connectors_tests.ipc._pool_connectors import (
    BRIEF_S,
    WRITE_LOG_ENV,
    SlowInProcessConnector,
)
from tests._child_stubs import CHILD_STUBS
from tests._live import async_wait_until, wait_until
from tests._processes import pid_alive
from tests.facility.served_tree import in_process_config, served_tree

REPO_ROOT = Path(__file__).resolve().parents[3]
# The connectors under test, wherever they are installed: the workspace member
# here, the floor release in the framework-at-connectors-floor lane.
CONNECTORS_ROOT = Path(osprey_connectors.__file__).resolve().parents[1]
PYTHONPATH = os.pathsep.join(
    [
        # Stand-ins first: skips the slow beamphysics import (tests/_child_stubs).
        str(CHILD_STUBS),
        str(REPO_ROOT),
        str(REPO_ROOT / "src"),
        str(CONNECTORS_ROOT),
        # The connectors suite's test-support connectors (osprey_connectors_tests).
        str(REPO_ROOT / "packages" / "osprey-connectors" / "tests"),
    ]
)

_HELPERS = "osprey_connectors_tests.ipc._pool_connectors"
SLOW = f"{_HELPERS}.SlowInProcessConnector"
FAILING = f"{_HELPERS}.FailingConnector"
HANGING = f"{_HELPERS}.HangingConnector"
SLOW_START = f"{_HELPERS}.SlowStartConnector"
TIMING_OUT = f"{_HELPERS}.TimingOutConnector"
EXITING = f"{_HELPERS}.ExitingConnector"
EXITING_ON_READ = f"{_HELPERS}.ExitingOnReadConnector"

#: Bound for calls that must simply succeed, generous enough for a loaded CI box.
OK_TIMEOUT_S = 10.0
#: Hang guard on a real child starting and answering its init frame. The wait ends at the
#: child's reply; this bound only fails a child that never replies, and a loaded xdist run can
#: hold a cold child past the product default.
CHILD_START_TIMEOUT_S = 120.0
#: How long a child stopped by the pool gets to finish its calls in flight, where the call
#: in flight is a ``BRIEF:`` write: ten times the write, so a loaded runner still fits it.
DRAIN_FITS_S = 10 * BRIEF_S
#: The same, where the call in flight hangs: short, so the test does not sit through the
#: product's 2 s waiting for a call that never finishes.
DRAIN_OUTLASTED_S = 0.25


#: Every address a child here reads or writes, each a writable setpoint. The
#: ``SLOW:``, ``BRIEF:``, ``GONE:``, ``LOST:``, ``BUG:`` and ``WEDGE:`` ones misbehave before
#: the mock serves them.
SERVED = (
    "BRIEF:SP",
    "BUG:X",
    "GONE:X",
    "LOST:X",
    "SLOW:RB",
    "SLOW:SP",
    "SLOW:SP2",
    "SLOW:X",
    "SR:A",
    "SR:B",
    "SR:DCCT",
    "SR:SP",
    "SR:SP1",
    "SR:SP2",
    "WEDGE:X",
)

#: The simulator view every child serves, built once per module.
_VIEW: dict[str, Path] = {}


@pytest.fixture(scope="module", autouse=True)
def served_view(tmp_path_factory):
    """Build the view :func:`_section` names, before any test asks for a section."""
    _VIEW["view"] = served_tree(tmp_path_factory.mktemp("pool_served"), SERVED)
    yield _VIEW["view"]
    _VIEW.clear()


def _section(connector_type: str, *, writes_enabled: bool = False, block=None) -> dict:
    """A section serving *connector_type* as ``live``; *writes_enabled* is its write tier."""
    return {
        "type": connector_type,
        "writes": "allowed" if writes_enabled else "never",
        "connector": {
            connector_type: in_process_config(_VIEW["view"], response_delay_ms=1, **(block or {}))
        },
    }


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """A scratch cwd, no ambient config, and children that can import the helpers."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CONFIG_FILE", raising=False)
    monkeypatch.delenv("OSPREY_EXECUTION_MODE", raising=False)
    monkeypatch.setenv("PYTHONPATH", PYTHONPATH)
    arm_switch(monkeypatch, tmp_path / "agent-data", None, stamp=False)
    return tmp_path


@pytest.fixture
def switched_on(isolated, monkeypatch):
    """The login's switch on for ``live``, in the record parent and child both read."""
    return arm_switch(monkeypatch, isolated / "agent-data", "live", stamp=False)


@pytest.fixture
def writable(isolated, switched_on, monkeypatch):  # noqa: ARG001 - the switch is on
    """A config file on disk whose tier allows writes, the switch on, and a write log."""
    section = _section(SLOW, writes_enabled=True)
    config_file = isolated / "config.yml"
    config_file.write_text(yaml.safe_dump({"control_system": section}))
    log = isolated / "writes.log"
    monkeypatch.setenv(WRITE_LOG_ENV, str(log))
    return section, config_file, log


@pytest.fixture
async def pools():
    """Pools a test builds; every one is closed however the test ends."""
    made: list[ConnectorHostPool] = []

    def make(*args, **kwargs):
        kwargs.setdefault("start_timeout_s", CHILD_START_TIMEOUT_S)
        pool = ConnectorHostPool(*args, **kwargs)
        made.append(pool)
        return pool

    yield make
    for pool in made:
        await pool.close()


@pytest.fixture
def spawns(monkeypatch):
    """Every child the pool spawns, with the loop time it was spawned at."""
    record: list[tuple[float, object]] = []
    real = pool_module.spawn_host

    async def counting(*args, **kwargs):
        process = await real(*args, **kwargs)
        record.append((asyncio.get_running_loop().time(), process))
        return process

    monkeypatch.setattr(pool_module, "spawn_host", counting)
    return record


@pytest.fixture
def asyncio_errors(caplog):
    """ERROR records asyncio logs — abandoned futures, unretrieved exceptions."""
    caplog.set_level(logging.ERROR, logger="asyncio")

    def collected():
        gc.collect()
        return [record.getMessage() for record in caplog.records if record.name == "asyncio"]

    return collected


def _bound_the_drain(monkeypatch, seconds: float) -> list[float]:
    """Give a child the pool stops *seconds* to finish its calls in flight.

    The pool stops a healthy child by asking it to disconnect and waiting ``ack_timeout``
    (the proxy's default, 2 s) for the acknowledgement, which the child sends once its calls
    in flight are done. Only that default changes: a caller that names a bound keeps it.

    Returns the bounds applied, one per disconnect that took the default. A test asserts on
    it, so a stop that names its own bound fails the test instead of quietly waiting 2 s.
    """
    real = ConnectorHostProxy.disconnect
    applied: list[float] = []

    async def bounded(self, *, ack_timeout: float | None = None) -> None:
        if ack_timeout is None:
            ack_timeout = seconds
            applied.append(seconds)
        await real(self, ack_timeout=ack_timeout)

    monkeypatch.setattr(ConnectorHostProxy, "disconnect", bounded)
    return applied


def _abandon(pid: int) -> None:
    """Kill a child left holding a hung call, so its pool's close does not wait on the call.

    A test that leaves a call hung kills the child so teardown skips the 2 s disconnect bound:
    closing over a hung call is test_close_with_a_call_in_flight_fails_it_as_stopped's subject.
    That test also kills the child when its own close outlasts its guard, so a close that
    ignores the bound fails the test rather than hanging its teardown.
    """
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


# ------------------------------------------------------------ keys and spawn


async def test_a_child_starts_on_first_use_and_is_shared_by_its_key(pools, spawns):
    # A slow connect keeps the start window open for the other four callers.
    pool = pools(_section(SLOW_START))
    assert pool.pids() == {}

    handles = await asyncio.gather(*(pool.connector("live") for _ in range(5)))

    assert len(spawns) == 1
    assert len(pool.pids()) == 1
    assert len({handle.pid for handle in handles}) == 1
    assert (await handles[0].read_channel("SR:DCCT", timeout=OK_TIMEOUT_S)).value is not None


@pytest.mark.skipif(
    not hasattr(ConnectorFactory, "registered_control_system_paths"),
    reason="connectors floor hands its children no registrations",
)
async def test_a_type_registered_by_name_in_this_process_is_served_by_its_child(pools, monkeypatch):
    """A child knows the short names its parent's factory holds beyond the built-ins."""
    registered = dict(ConnectorFactory._control_system_connectors)
    registered["site_controls"] = SlowInProcessConnector
    monkeypatch.setattr(ConnectorFactory, "_control_system_connectors", registered)
    pool = pools(_section("site_controls"))

    live = await pool.connector("live")

    assert live.report["connector_type"] == "site_controls"
    assert (await live.read_channel("SR:DCCT", timeout=OK_TIMEOUT_S)).value is not None


async def test_two_keys_start_side_by_side(pools, spawns):
    pool = pools(_section(SLOW_START))

    async def started(mode):
        await pool.connector("live", execution_mode=mode)
        return asyncio.get_running_loop().time()

    finished = await asyncio.gather(started(None), started("readonly"))

    # Both children were spawned before either finished its slow connect: the
    # second key did not queue behind the first key's start.
    assert len(spawns) == 2
    assert max(when for when, _ in spawns) < min(finished)


async def test_readonly_is_a_separate_child_on_the_same_target(pools):
    pool = pools(_section(SLOW))
    live = await pool.connector("live")
    live_ro = await pool.connector("live", execution_mode="readonly")

    assert live.pid != live_ro.pid
    assert set(pool.pids()) == {("live", None), ("live", "readonly")}
    assert live_ro.report["readonly_run"] is True
    assert live.report["readonly_run"] is False


async def test_a_project_env_file_puts_no_epics_variable_back_into_a_child(pools, writable):
    # Reading the config file is what would load the .env beside it, after
    # the child's own scrub.
    section, config_file, _ = writable
    (config_file.parent / ".env").write_text(
        "EPICS_CA_ADDR_LIST=10.9.9.9\nEPICS_CA_MAX_ARRAY_BYTES=100000000\n"
    )
    pool = pools(section, config_file=config_file)

    live = await pool.connector("live")

    assert live.report["epics_env"] == {}
    assert live.report["mode"] is None


async def test_a_hung_call_on_one_target_does_not_hold_up_another(pools):
    pool = pools(_section(SLOW))
    live = await pool.connector("live")
    live_ro = await pool.connector("live", execution_mode="readonly")

    hung = asyncio.create_task(live.read_channel("SLOW:X"))
    value = await asyncio.wait_for(live_ro.read_channel("SR:DCCT"), 5.0)

    assert value.value is not None
    assert not hung.done()
    hung.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await hung
    _abandon(live.pid)


async def test_an_unknown_execution_mode_is_refused(pools):
    pool = pools(_section(SLOW))
    with pytest.raises(ValueError, match="execution_mode"):
        await pool.connector("live", execution_mode="readwrite")


# ------------------------------------------------------------ write posture


async def test_a_readonly_child_refuses_writes_the_config_arms(pools, writable):
    section, config_file, log = writable
    pool = pools(section, config_file=config_file)
    live = await pool.connector("live")
    live_ro = await pool.connector("live", execution_mode="readonly")

    armed = await live.write_channel("SR:SP", 1.0)
    assert armed.outcome is not WriteOutcome.REFUSED

    refused = await live_ro.write_channel("SR:SP", 2.0)
    assert refused.outcome is WriteOutcome.REFUSED
    assert refused.refusal_reason == "WRITES_DISABLED"

    # Only the armed child's write reached the connector at all.
    assert [line.split() for line in log.read_text().splitlines()] == [["SR:SP", "1.0"]]


@pytest.mark.usefixtures("switched_on")
async def test_a_section_that_arms_writes_without_a_config_file_is_refused(pools, spawns):
    # The child takes its write tier from a config file, and there is none: its
    # writes are off. The section's verdict allows them, and the pool will not
    # hand out a connector whose posture is not the one its caller described.
    pool = pools(_section(SLOW, writes_enabled=True))
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("live")

    assert caught.value.stage == "verify"
    # The verdict did not move, so the disagreement is not retried.
    assert len(spawns) == 1
    assert "writes off" in str(caught.value) and "config_file" in str(caught.value)
    assert pool.pids() == {}


@pytest.mark.parametrize("via", ["passed", "inherited"])
async def test_a_config_file_that_arms_what_the_section_does_not_is_refused(
    pools, writable, monkeypatch, via
):
    _, config_file, log = writable
    # Gatewayless mock: no gateway role could reveal the disagreement, so only
    # the posture check stands between this child and an armed write. The file
    # reaches the child either handed to the pool or through CONFIG_FILE.
    if via == "passed":
        pool = pools(_section(SLOW, writes_enabled=False), config_file=config_file)
    else:
        monkeypatch.setenv("CONFIG_FILE", str(config_file))
        pool = pools(_section(SLOW, writes_enabled=False))
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("live")

    assert caught.value.stage == "verify"
    assert "writes armed" in str(caught.value)
    assert not log.exists()


async def test_writes_follow_the_switch_at_spawn_time(pools, writable):
    """Off at spawn: the child refuses. A fresh child after the turn-on writes."""
    section, config_file, log = writable
    control_context.set_switch(["live"], "off")
    control_context.invalidate_cache()
    pool = pools(section, config_file=config_file)

    off = await pool.connector("live")
    refused = await off.write_channel("SR:SP", 1.0)
    assert off.report["writes_enabled"] is False
    assert refused.outcome is WriteOutcome.REFUSED

    await off.disconnect()
    write_control_context(isolated_root(log), target="live", owned_by=None, switch={"live": "on"})
    on = await pool.connector("live")
    written = await on.write_channel("SR:SP", 2.0)

    assert on.report["writes_enabled"] is True
    assert written.outcome is not WriteOutcome.REFUSED
    assert [line.split() for line in log.read_text().splitlines()] == [["SR:SP", "2.0"]]


async def test_a_switch_turned_between_derive_and_report_respawns_once(
    pools, writable, spawns, monkeypatch
):
    """The verdict moved while the child started: a fresh child, not an aborted start."""
    section, config_file, log = writable
    control_context.set_switch(["live"], "off")
    control_context.invalidate_cache()
    real = pool_module.ConnectorHostPool._writes_allowed
    asked: list[bool] = []

    def turned_on_after_the_first_verdict(section, target):
        allowed = real(section, target)
        if not asked:
            write_control_context(
                isolated_root(log), target="live", owned_by=None, switch={"live": "on"}
            )
        asked.append(allowed)
        return allowed

    monkeypatch.setattr(
        pool_module.ConnectorHostPool,
        "_writes_allowed",
        staticmethod(turned_on_after_the_first_verdict),
    )
    pool = pools(section, config_file=config_file)

    live = await pool.connector("live")
    written = await live.write_channel("SR:SP", 3.0)

    assert asked[0] is False and asked[-1] is True
    assert len(spawns) == 2
    first = spawns[0][1]
    assert first.returncode is not None
    assert live.report["writes_enabled"] is True
    assert written.outcome is not WriteOutcome.REFUSED


def isolated_root(log: Path) -> Path:
    """The agent-data root :func:`isolated` armed, beside the test's write log."""
    return log.parent / "agent-data"


# ------------------------------------------------------------ gateway role (no spawn)

_CA_ROW_RO = {"address": "ro.example.org", "port": 5064}
_CA_ROW_RW = {"address": "rw.example.org", "port": 5065}


def _epics_section(gateways: dict) -> dict:
    return {"type": "epics", "writes": "allowed", "connector": {"epics": {"gateways": gateways}}}


@pytest.mark.parametrize(
    ("switch", "role", "writes"),
    [(None, "read_only", False), ("on", "write_access", True)],
    ids=["off", "on"],
)
def test_the_derived_role_follows_the_switch(isolated, switch, role, writes):
    if switch:
        write_control_context(
            isolated / "agent-data", target="live", owned_by=None, switch={"live": switch}
        )
    pool = ConnectorHostPool(_epics_section({"read_only": _CA_ROW_RO, "write_access": _CA_ROW_RW}))

    derivation, readonly_run, derived_writes = pool._derive(("live", None), pool._section)

    assert (derivation.selected_role, derived_writes, readonly_run) == (role, writes, False)


@pytest.mark.usefixtures("switched_on")
def test_a_launch_pin_holds_the_derived_role_on_read_only(monkeypatch):
    monkeypatch.setenv(pool_module.posture_store.LAUNCH_POSTURE_ENV_VAR, "live=sandbox")
    pool = ConnectorHostPool(_epics_section({"read_only": _CA_ROW_RO, "write_access": _CA_ROW_RW}))

    derivation, _, writes = pool._derive(("live", None), pool._section)

    assert (derivation.selected_role, writes) == ("read_only", False)


@pytest.mark.parametrize("switch", [None, "on"], ids=["off", "on"])
def test_a_write_gateway_only_machine_is_derived_reading_through_it(isolated, switch):
    if switch:
        write_control_context(
            isolated / "agent-data", target="live", owned_by=None, switch={"live": switch}
        )
    pool = ConnectorHostPool(_epics_section({"write_access": _CA_ROW_RW}))
    key = ("live", None)

    derivation, _, writes = pool._derive(key, pool._section)

    assert writes is (switch == "on")
    assert derivation.selected_role == "write_access"
    assert derivation.selected_endpoint() is not None
    # Not refused as a gatewayless Channel Access child.
    assert pool._config_refusal(key, pool._section, derivation) is None


@pytest.mark.parametrize("switch", [None, "on"], ids=["off", "on"])
def test_a_readonly_run_on_a_write_gateway_only_machine_is_derived_on_the_read_role(
    isolated, switch
):
    if switch:
        write_control_context(
            isolated / "agent-data", target="live", owned_by=None, switch={"live": switch}
        )
    pool = ConnectorHostPool(_epics_section({"write_access": _CA_ROW_RW}))
    key = ("live", "readonly")

    derivation, readonly_run, writes = pool._derive(key, pool._section)

    assert (derivation.selected_role, readonly_run, writes) == ("read_only", True, False)
    assert derivation.selected_endpoint() is None
    # Refused as a readonly run, naming the gateway it lacks, not as a
    # broadcast hazard: a readonly run never reads through the write gateway.
    refusal = pool._config_refusal(key, pool._section, derivation)
    assert refusal is not None
    assert "no read-only gateway" in refusal
    assert "deployment admin" in refusal
    # A connect error, not a write refusal: the chip cannot fix it.
    assert refusal_phrase("readonly_run") not in refusal


@pytest.mark.usefixtures("isolated")
async def test_a_readonly_child_on_a_write_gateway_only_machine_is_never_spawned(pools, spawns):
    pool = pools(_epics_section({"write_access": _CA_ROW_RW}))

    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("live", execution_mode="readonly")

    assert caught.value.stage == "config"
    assert caught.value.pid is None
    assert "no read-only gateway" in str(caught.value)
    assert "deployment admin" in str(caught.value)
    # A connect error, not a write refusal: the chip cannot fix it.
    assert refusal_phrase("readonly_run") not in str(caught.value)
    assert spawns == []


# ------------------------------------------------------------ losing a child


async def test_a_killed_child_fails_its_call_once_and_the_next_call_respawns(pools, writable):
    section, config_file, log = writable
    pool = pools(section, config_file=config_file)
    live = await pool.connector("live")
    first_pid = live.pid

    write = asyncio.create_task(live.write_channel("SLOW:SP", 7.0))
    await async_wait_until(lambda: log.exists() and log.read_text().strip())
    os.kill(first_pid, signal.SIGKILL)

    with pytest.raises(ConnectorHostLostError) as caught:
        await asyncio.wait_for(write, 10.0)
    lost = caught.value
    assert isinstance(lost, ConnectionError)
    assert (lost.target, lost.execution_mode, lost.pid, lost.cause) == (
        "live",
        None,
        first_pid,
        "exited",
    )
    assert str(first_pid) in str(lost) and "'live'" in str(lost)

    assert pool.pids() == {}
    assert (await live.read_channel("SR:DCCT", timeout=OK_TIMEOUT_S)).value is not None
    assert live.pid not in (None, first_pid)

    # Exactly one write reached any connector: the lost call was not retried.
    assert len(log.read_text().splitlines()) == 1


async def test_a_wedged_child_is_killed_and_replaced(pools):
    pool = pools(_section(SLOW), timeout_grace_s=0.5, ping_timeout_s=0.5, terminate_grace_s=0.5)
    live = await pool.connector("live")
    first_pid = live.pid

    wedging = asyncio.create_task(live.read_channel("WEDGE:X", timeout=0.5))
    # A second call on the wedged child fails the same way once it is killed.
    await asyncio.sleep(0.2)
    bystander = asyncio.create_task(live.read_channel("SR:DCCT", timeout=30.0))

    with pytest.raises(ConnectorHostUnresponsiveError) as caught:
        await asyncio.wait_for(wedging, 10.0)
    assert isinstance(caught.value, TimeoutError)
    assert isinstance(caught.value, ConnectorHostLostError)
    assert caught.value.cause == "unresponsive"
    assert "nor a ping" in str(caught.value)
    assert [record["action"] for record in caught.value.recovery] == ["child_replaced"]
    with pytest.raises(ConnectorHostUnresponsiveError) as also:
        await asyncio.wait_for(bystander, 10.0)
    assert also.value.cause == "unresponsive"

    assert not pid_alive(first_pid)
    assert (await live.read_channel("SR:DCCT", timeout=OK_TIMEOUT_S)).value is not None
    assert live.pid != first_pid


async def test_a_slow_but_alive_child_times_out_the_call_and_keeps_running(pools, writable):
    section, config_file, log = writable
    pool = pools(section, config_file=config_file, timeout_grace_s=0.2)
    live = await pool.connector("live")
    pid = live.pid

    # A write that outlasts its own timeout plus grace, in a child that still
    # answers: the batched/confirmed-write case. It must not be killed.
    with pytest.raises(TimeoutError) as caught:
        await live.write_channel("SLOW:SP", 1.0, timeout=0.3)

    assert not isinstance(caught.value, ConnectorHostError)
    assert "still answers a ping" in str(caught.value)
    assert [record["action"] for record in caught.value.recovery] == ["child_kept"]
    assert live.pid == pid and pid_alive(pid)
    assert (await live.read_channel("SR:DCCT", timeout=OK_TIMEOUT_S)).value is not None
    assert len(log.read_text().splitlines()) == 1
    _abandon(pid)


async def test_with_kill_on_write_timeout_a_write_that_misses_its_deadline_kills_its_child(
    pools, writable
):
    section, config_file, log = writable
    pool = pools(section, config_file=config_file, timeout_grace_s=0.2, kill_on_write_timeout=True)
    live = await pool.connector("live")
    pid = live.pid

    # The same slow write the test above keeps its child for. This child would
    # answer a ping, and is killed anyway: kept, it could still send SP=1 after
    # a newer write to SP had completed.
    with pytest.raises(ConnectorHostWriteTimeoutError) as caught:
        await live.write_channel("SLOW:SP", 1.0, timeout=0.3)

    timed_out = caught.value
    assert isinstance(timed_out, TimeoutError)
    assert isinstance(timed_out, ConnectorHostLostError)
    assert (timed_out.target, timed_out.pid, timed_out.cause) == ("live", pid, "write_timeout")
    assert "may or may not have landed" in str(timed_out)
    assert not pid_alive(pid)
    assert pool.pids() == {}

    assert (await live.read_channel("SR:DCCT", timeout=OK_TIMEOUT_S)).value is not None
    assert live.pid not in (None, pid)
    # The timed-out write reached the connector once and was not sent again.
    assert [line.split() for line in log.read_text().splitlines()] == [["SLOW:SP", "1.0"]]


async def test_kill_on_write_timeout_leaves_a_read_that_times_out_on_the_ping_rule(pools):
    pool = pools(_section(SLOW), timeout_grace_s=0.2, kill_on_write_timeout=True)
    live = await pool.connector("live")
    pid = live.pid

    with pytest.raises(TimeoutError) as caught:
        await live.read_channel("SLOW:X", timeout=0.3)

    assert not isinstance(caught.value, ConnectorHostLostError)
    assert "still answers a ping" in str(caught.value)
    assert live.pid == pid and pid_alive(pid)
    _abandon(pid)


async def test_a_wedged_child_is_caught_by_the_call_deadline_too(pools):
    pool = pools(_section(SLOW), call_deadline_s=0.5, ping_timeout_s=0.5, terminate_grace_s=0.5)
    live = await pool.connector("live")
    first_pid = live.pid

    with pytest.raises(ConnectorHostUnresponsiveError):
        await live.read_channel("WEDGE:X")

    assert not pid_alive(first_pid)
    assert (await live.read_channel("SR:DCCT", timeout=OK_TIMEOUT_S)).value is not None
    assert live.pid != first_pid


async def test_a_stale_failure_never_drops_the_replacement_child(pools):
    pool = pools(_section(SLOW))
    live = await pool.connector("live")
    old = pool._children[("live", None)]
    os.kill(old.pid, signal.SIGKILL)
    await async_wait_until(lambda: old.proxy.dead_reason is not None)

    # The next call replaces the child ...
    assert (await live.read_channel("SR:DCCT", timeout=OK_TIMEOUT_S)).value is not None
    replacement = live.pid
    assert replacement not in (None, old.pid)

    # ... and a failure for the OLD child processed afterwards leaves it alone.
    await pool._discard(old, "stale failure", "exited")
    assert live.pid == replacement
    assert pid_alive(replacement)


async def test_an_unreachable_channel_in_a_healthy_child_leaves_it_in_place(pools):
    pool = pools(_section(SLOW))
    live = await pool.connector("live")
    pid = live.pid

    with pytest.raises(ChannelUnreachableError, match="GONE:X is unreachable") as caught:
        await live.read_channel("GONE:X")

    assert caught.value.channel_address == "GONE:X"
    assert not isinstance(caught.value, ConnectionError)
    assert live.pid == pid
    assert (await live.read_channel("SR:DCCT")).value is not None


async def test_a_child_whose_connector_is_unavailable_is_replaced_once(pools):
    pool = pools(_section(SLOW))
    live = await pool.connector("live")
    pid = live.pid

    with pytest.raises(ConnectorHostLostError) as caught:
        await live.read_channel("LOST:X")

    lost = caught.value
    assert isinstance(lost, ConnectorUnavailableError)
    assert lost.cause == "unavailable"
    assert "transport is gone" in str(lost)
    assert [record["action"] for record in lost.recovery] == ["child_replaced"]
    assert pool.pids() == {}
    assert not pid_alive(pid)
    # The next call starts one fresh child and is served by it.
    assert (await live.read_channel("SR:DCCT", timeout=OK_TIMEOUT_S)).value is not None
    assert live.pid not in (None, pid)


async def test_a_connector_bug_in_a_healthy_child_crosses_as_the_contract_fault_and_leaves_it_in_place(
    pools,
):
    pool = pools(_section(SLOW))
    live = await pool.connector("live")
    pid = live.pid

    with pytest.raises(ConnectorInternalError) as caught:
        await live.read_channel("BUG:X")

    assert raised_by_child(caught.value)
    assert "KeyError" in str(caught.value)
    assert live.pid == pid
    assert (await live.read_channel("SR:DCCT")).value is not None


class _ParityProcess:
    pid = 4242
    returncode = None


class _ParityReader:
    def retire(self, reason):
        self.reason = reason


class _ParityProxy:
    """A child's proxy whose every call fails with the one error a parity case names."""

    dead_reason = None

    def __init__(self, exc, *, answers_ping):
        self.exc = exc
        self.answers_ping = answers_ping

    async def _fail(self, *args, **kwargs):
        raise self.exc

    read_channel = write_channel = _fail

    async def supervisor_request(self, *_request):
        if not self.answers_ping:
            raise TimeoutError("no pong")


def _parity_cases():
    """One real instance per row of the policy's table, raised the way the pool meets it."""

    def child(exc):
        setattr(exc, recovery_module._RAISED_BY_CHILD, True)
        return exc

    return [
        ("read_channel", child(ConnectorInternalError("KeyError('x')", "KeyError")), False),
        ("read_channel", child(ChannelUnreachableError("SR:A")), False),
        ("read_channel", child(ChannelReadFailedError(["SR:A"])), False),
        ("read_channel", child(ClientLibraryRefusedError(package="epics")), False),
        ("write_channel", ChildUnresponsiveError("deadline"), True),
        ("read_channel", ChildUnresponsiveError("deadline"), True),
        ("read_channel", child(ConnectorUnavailableError("transport is gone")), False),
        ("read_channel", ConnectionError("the child's pipe ended"), False),
        ("read_channel", child(ValueError("anything else")), False),
    ]


@pytest.mark.parametrize("answers_ping", [True, False])
@pytest.mark.parametrize(("method", "exc", "kill_on_write_timeout"), _parity_cases())
async def test_the_pool_and_the_policy_table_agree(
    monkeypatch, method, exc, kill_on_write_timeout, answers_ping
):
    pool = ConnectorHostPool(_section(SLOW), kill_on_write_timeout=kill_on_write_timeout)
    child = pool_module._PoolChild(
        key=("live", None),
        process=_ParityProcess(),
        proxy=_ParityProxy(exc, answers_ping=answers_ping),
        reader=_ParityReader(),
        report={},
    )

    async def ensure(_key):
        return child

    async def kill(_child):
        return None

    monkeypatch.setattr(pool, "_ensure", ensure)
    monkeypatch.setattr(pool, "_kill", kill)
    target = pool_module._PoolTarget(pool, child, method, exc)
    step = pool._policy._step(exc, target, write=method in pool_module._WRITE_METHODS)
    kept = step is recovery_module._Step.PROBE and answers_ping
    failure = (
        recovery_module._Failure.UNRESPONSIVE
        if step is recovery_module._Step.PROBE
        else recovery_module._Failure.UNAVAILABLE
    )

    with pytest.raises(BaseException) as caught:
        await pool._invoke(("live", None), method, "SR:A")

    raised = caught.value
    if step is recovery_module._Step.NONE:
        assert raised is exc
        assert child.retired is None
        return
    action = RecoveryAction.CHILD_KEPT if kept else RecoveryAction.CHILD_REPLACED
    expected = {
        "action": action,
        "text": recovery_module._SENTENCES[(action, Timing.LAZY, failure)],
    }
    assert list(raised.recovery) == [expected]
    if kept:
        assert isinstance(raised, TimeoutError)
        assert not isinstance(raised, ConnectorHostError)
        assert child.retired is None
    else:
        assert isinstance(raised, ConnectorHostLostError)
        assert child.retired == raised.cause


def _parity_child(pool, monkeypatch, proxy):
    child = pool_module._PoolChild(
        key=("live", None),
        process=_ParityProcess(),
        proxy=proxy,
        reader=_ParityReader(),
        report={},
    )

    async def ensure(_key):
        return child

    async def kill(_child):
        return None

    monkeypatch.setattr(pool, "_ensure", ensure)
    monkeypatch.setattr(pool, "_kill", kill)
    return child


@pytest.mark.parametrize(
    "first",
    [
        ChildUnresponsiveError("deadline"),
        ConnectorUnavailableError("transport is gone"),
    ],
)
async def test_a_call_whose_deadline_passes_after_its_child_was_replaced_carries_that_record(
    monkeypatch, first
):
    if isinstance(first, ConnectorUnavailableError):
        setattr(first, recovery_module._RAISED_BY_CHILD, True)
    pool = ConnectorHostPool(_section(SLOW))
    proxy = _ParityProxy(first, answers_ping=False)
    child = _parity_child(pool, monkeypatch, proxy)

    with pytest.raises(ConnectorHostLostError) as replaced:
        await pool._invoke(("live", None), "read_channel", "SR:A")
    proxy.exc = ChildUnresponsiveError("deadline")
    with pytest.raises(ConnectorHostLostError) as bystander:
        await pool._invoke(("live", None), "read_channel", "SR:B")

    assert bystander.value.cause == child.retired == replaced.value.cause
    assert "was retired" in str(bystander.value)
    assert list(bystander.value.recovery) == list(replaced.value.recovery)
    assert [record["action"] for record in bystander.value.recovery] == ["child_replaced"]


async def test_a_call_whose_deadline_passes_after_the_pool_stopped_its_child_carries_no_record(
    monkeypatch,
):
    pool = ConnectorHostPool(_section(SLOW))
    child = _parity_child(
        pool, monkeypatch, _ParityProxy(ChildUnresponsiveError("deadline"), answers_ping=False)
    )
    child.retired = pool_module.CAUSE_STOPPED

    with pytest.raises(ConnectorHostLostError) as caught:
        await pool._invoke(("live", None), "read_channel", "SR:A")

    assert caught.value.cause == "stopped"
    assert caught.value.recovery == ()


# ------------------------------------------------------------ start failures


@pytest.mark.parametrize(
    ("connector", "error", "message"),
    [
        (FAILING, ConnectionError, "gateway refused the connection"),
        (TIMING_OUT, TimeoutError, "did not answer in time"),
    ],
)
@pytest.mark.usefixtures("earlier_garbage_frozen")
async def test_a_connect_failure_reaches_the_caller_as_the_childs_own_error(
    pools, asyncio_errors, connector, error, message
):
    pool = pools(_section(connector))
    with pytest.raises(error) as caught:
        await pool.connector("live")

    assert not isinstance(caught.value, ConnectorHostError)
    assert message in str(caught.value)
    assert any("'live'" in note and "pid" in note for note in caught.value.__notes__)
    assert pool.pids() == {}
    assert asyncio_errors() == []


@pytest.mark.usefixtures("earlier_garbage_frozen")
async def test_failed_starts_leave_no_unhandled_asyncio_errors(asyncio_errors):
    # Many concurrent failed starts are what exposed abandoned acknowledgement
    # futures being failed after nobody waited for them.
    async def one():
        pool = ConnectorHostPool(_section(FAILING), start_timeout_s=CHILD_START_TIMEOUT_S)
        try:
            with pytest.raises(ConnectionError):
                await pool.connector("live")
        finally:
            await pool.close()

    await asyncio.gather(*(one() for _ in range(16)))
    assert asyncio_errors() == []


async def test_a_child_that_never_finishes_connecting_hits_the_start_timeout(pools):
    pool = pools(_section(HANGING), start_timeout_s=1.0, timeout_grace_s=0.0, terminate_grace_s=0.5)
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("live")

    assert caught.value.stage == "init"
    await async_wait_until(lambda: not pid_alive(caught.value.pid))
    names = [name for name, _ in caught.value.phases]
    assert names == list(START_PHASES[: len(names)])
    assert "connected" not in names
    assert pool_module._describe_start(caught.value.phases) in str(caught.value)


@pytest.mark.parametrize(
    ("phases", "words"),
    [
        ((), "had not finished starting its interpreter"),
        ((("main", 0.4),), "had not read its init frame"),
        ((("main", 0.4), ("init", 0.5)), "was importing the connector modules"),
        (
            (("main", 0.4), ("init", 0.5), ("imports", 1.2)),
            "was building its connector (connect())",
        ),
        (
            (("main", 0.4), ("init", 0.5), ("imports", 1.2), ("connected", 1.3)),
            "had not answered",
        ),
    ],
)
def test_a_start_failure_sentence_names_the_phase_the_child_was_in(phases, words):
    sentence = pool_module._describe_start(phases)

    assert words in sentence
    if phases:
        assert f"after {phases[-1][1]:.1f}s" in sentence
    assert ("Start marks:" in sentence) == bool(phases)
    for name, seconds in phases:
        assert f"{name} +{seconds:.1f}s" in sentence


async def test_an_unresolved_placeholder_refuses_before_anything_is_spawned(
    pools, spawns, monkeypatch
):
    monkeypatch.delenv("OSPREY_POOL_TEST_UNSET", raising=False)
    pool = pools(_section(SLOW, block={"note": "${OSPREY_POOL_TEST_UNSET}"}))
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("live")

    assert caught.value.stage == "config"
    assert caught.value.pid is None
    assert "${OSPREY_POOL_TEST_UNSET}" in str(caught.value)
    assert spawns == []


async def test_a_placeholder_is_resolved_at_spawn_not_at_construction(pools, monkeypatch):
    monkeypatch.delenv("OSPREY_POOL_TEST_LATE", raising=False)
    pool = pools(_section(SLOW, block={"note": "${OSPREY_POOL_TEST_LATE}"}))
    monkeypatch.setenv("OSPREY_POOL_TEST_LATE", "set after the pool was built")
    live = await pool.connector("live")
    assert live.pid is not None


async def test_an_unknown_target_is_refused_in_this_process(pools):
    pool = pools(_section(SLOW))
    with pytest.raises(ValueError, match="Unknown control target"):
        await pool.connector("production")
    assert pool.pids() == {}


def _ca_gateways(address: str, read_port, write_port=None) -> dict:
    return {
        "read_only": {"address": address, "port": read_port},
        "write_access": {"address": address, "port": write_port or read_port},
    }


@pytest.mark.parametrize(
    ("target", "connector_type", "block"),
    [
        ("live", "epics", {}),
        ("live", "epics", {"gateways": {}}),
        # A write-only table is not here: it reads through its write gateway,
        # and a readonly run on one is refused as readonly. The two tests named
        # test_a_write_gateway_only_machine_is_derived_reading_through_it and
        # test_a_readonly_child_on_a_write_gateway_only_machine_is_never_spawned
        # cover those cases.
        ("standin", "live_standin", {}),
        ("va", "virtual_accelerator", {}),
    ],
)
async def test_a_channel_access_block_with_no_gateway_to_select_is_refused_before_any_spawn(
    pools, spawns, target, connector_type, block
):
    # Spawned, this child would set no EPICS_CA_* at all and search by
    # broadcast. Refused on config alone, so nothing here touches a network.
    section = {"type": connector_type, "connector": {connector_type: {"timeout_s": 1.0, **block}}}
    pool = pools(section)
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector(target)

    assert caught.value.stage == "config"
    assert caught.value.pid is None
    assert "Channel Access" in str(caught.value) and "broadcast" in str(caught.value)
    assert f"control_system.connector.{connector_type}.gateways.read_only" in str(caught.value)
    assert spawns == []
    assert pool.pids() == {}


@pytest.mark.parametrize(
    ("live_gateways", "standin_gateways", "role"),
    [
        # The stand-in's port variable set to the live gateway's port.
        (
            _ca_gateways("127.0.0.1", 5064),
            _ca_gateways("127.0.0.1", "${OSPREY_POOL_TEST_STANDIN_PORT}"),
            "read_only",
        ),
        # A live block copied into live_standin, the address case aside.
        (
            _ca_gateways("IOC.example.org", 5064),
            _ca_gateways(" ioc.example.org", "5064"),
            "read_only",
        ),
        # Only the live write gateway matches.
        (_ca_gateways("10.0.0.1", 5064, 5065), _ca_gateways("10.0.0.1", 5065), "write_access"),
    ],
)
async def test_a_standin_that_would_dial_the_live_machine_is_refused_before_any_spawn(
    pools, spawns, monkeypatch, live_gateways, standin_gateways, role
):
    monkeypatch.setenv("OSPREY_POOL_TEST_STANDIN_PORT", "5064")
    section = {
        "type": "epics",
        "connector": {
            "epics": {"gateways": live_gateways},
            "live_standin": {"gateways": standin_gateways},
        },
    }
    pool = pools(section)
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("standin")

    assert caught.value.stage == "config"
    assert caught.value.pid is None
    assert f"the {role!r} gateway the live machine derives" in str(caught.value)
    assert spawns == []
    assert pool.pids() == {}


async def test_a_standin_on_a_named_host_apart_from_the_live_machine_passes_the_config_stage(
    pools, monkeypatch
):
    # The consumer's compose shape: the stand-in is a service name, neither
    # loopback nor resolvable here, on the same port number as the live
    # gateway but on another host. Spawning is made to fail, so reaching the
    # spawn stage is the proof the config stage let it through, and no child
    # ever dials anything.
    async def no_spawn(*args, **kwargs):
        raise OSError("pool test: spawning is disabled")

    monkeypatch.setattr(pool_module, "spawn_host", no_spawn)
    section = {
        "type": "epics",
        "connector": {
            "epics": {"gateways": _ca_gateways("127.0.0.1", 5064)},
            "live_standin": {"gateways": _ca_gateways("tuning-epics-ioc", 5064)},
        },
    }
    pool = pools(section)
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("standin")

    assert caught.value.stage == "spawn"


def test_an_unset_va_gateway_port_is_derived_from_the_pools_config_file(isolated):
    # The child fills an unset VA gateway port from config_file, which the
    # pool exports as its CONFIG_FILE. The derivation it is verified against
    # must read the same file — not this process's own ./config.yml, absent
    # here — or a healthy child is refused over a port mismatch.
    config_file = isolated / "project" / "config.yml"
    config_file.parent.mkdir()
    config_file.write_text(yaml.safe_dump({"services": {"virtual_accelerator": {"port": 5100}}}))
    section = {
        "type": "virtual_accelerator",
        "connector": {
            "virtual_accelerator": {
                "gateways": {"read_only": {"address": "localhost", "use_name_server": True}}
            }
        },
    }
    pool = ConnectorHostPool(section, config_file=config_file)

    derivation, _, _ = pool._derive(("va", None), section)

    assert derivation.selected_endpoint().port == 5100


# ------------------------------------------------------------ lifetime


async def test_close_stops_every_child(pools):
    pool = pools(_section(SLOW))
    await pool.connector("live")
    await pool.connector("live", execution_mode="readonly")
    pids = list(pool.pids().values())

    await pool.close()

    await async_wait_until(lambda: not any(pid_alive(pid) for pid in pids))
    with pytest.raises(RuntimeError, match="closed"):
        await pool.connector("live")


async def test_close_during_a_start_leaves_nothing_running(pools, spawns):
    pool = pools(_section(SLOW_START))
    starting = asyncio.create_task(pool.connector("live"))
    await async_wait_until(lambda: spawns)

    await pool.close()

    with pytest.raises(RuntimeError, match="closed"):
        await starting
    assert len(spawns) == 1
    process = spawns[0][1]
    assert process.returncode is not None
    assert pool.pids() == {}


async def test_disconnect_during_a_start_waits_for_it_and_leaves_no_child_running(pools, spawns):
    pool = pools(_section(SLOW_START))
    starting = asyncio.create_task(pool.connector("live"))
    await async_wait_until(lambda: spawns)

    # A handle on the key, from before the start has handed one out.
    await PooledConnector(pool, ("live", None)).disconnect()

    # The disconnect waited for the start and stopped the child it produced ...
    process = spawns[0][1]
    assert process.returncode is not None
    assert not pid_alive(process.pid)
    assert pool.pids() == {}
    # ... and the start itself completed, handing back a handle whose child is
    # already gone; its next call would start a fresh one.
    handle = await starting
    assert handle.pid is None
    assert len(spawns) == 1


async def test_close_lets_a_call_in_flight_finish_and_the_child_exit_on_its_own(
    pools, writable, spawns, monkeypatch
):
    applied = _bound_the_drain(monkeypatch, DRAIN_FITS_S)
    # Exiting after the ack may outlast min(grace_s, _REAP_WINDOW_S) under --cov or load: widen it.
    monkeypatch.setattr(process_module, "_REAP_WINDOW_S", DRAIN_FITS_S)
    section, config_file, log = writable
    pool = pools(section, config_file=config_file, terminate_grace_s=DRAIN_FITS_S)
    live = await pool.connector("live")
    writing = asyncio.create_task(live.write_channel("BRIEF:SP", 1.0, timeout=OK_TIMEOUT_S))
    # The child logs the write as it starts it: the call is running in the child.
    await async_wait_until(lambda: log.exists() and log.read_text(), what="the write starting")
    # Still running when the stop is asked for, so only the child's drain can let it finish.
    assert not writing.done()

    await pool.close()

    assert applied == [DRAIN_FITS_S]

    # The write ran to the end and its own result reached the caller ...
    result = await asyncio.wait_for(writing, OK_TIMEOUT_S)
    assert (result.channel_address, result.value_written) == ("BRIEF:SP", 1.0)
    assert result.outcome is WriteOutcome.CONFIRMED
    # ... before the child acknowledged the disconnect and exited by itself, not by a signal.
    assert spawns[0][1].returncode == 0


async def test_close_with_a_call_in_flight_fails_it_as_stopped(pools, spawns, monkeypatch):
    applied = _bound_the_drain(monkeypatch, DRAIN_OUTLASTED_S)
    pool = pools(_section(SLOW))
    live = await pool.connector("live")
    pid = live.pid
    hung = asyncio.create_task(live.read_channel("SLOW:X"))
    await asyncio.sleep(0.2)

    # The call outlasts the bound, and close returns all the same.
    try:
        await asyncio.wait_for(pool.close(), OK_TIMEOUT_S)
    except TimeoutError:
        # A close that ignores the bound waits on the hung call for good, and so would
        # the fixture's teardown: put the child down so the test fails rather than hangs.
        _abandon(pid)
        raise
    assert applied == [DRAIN_OUTLASTED_S]

    with pytest.raises(ConnectorHostLostError) as caught:
        await asyncio.wait_for(hung, 10.0)
    assert not isinstance(caught.value, ConnectorHostUnresponsiveError)
    assert caught.value.cause == "stopped"
    assert not pid_alive(pid)
    # The pool put the child down: it did not exit by itself.
    assert spawns[0][1].returncode < 0


async def test_the_pool_refuses_a_second_event_loop(pools):
    pool = pools(_section(SLOW))
    await pool.connector("live")

    with pytest.raises(RuntimeError, match="event loop"):
        await asyncio.to_thread(asyncio.run, pool.connector("live"))


def test_children_do_not_outlive_a_parent_that_is_killed(isolated):
    script = textwrap.dedent(
        f"""
        import asyncio, sys
        from osprey_connectors.ipc._pool import ConnectorHostPool

        async def main():
            pool = ConnectorHostPool({_section(SLOW)!r}, start_timeout_s={CHILD_START_TIMEOUT_S!r})
            await pool.connector("live")
            await pool.connector("live", execution_mode="readonly")
            print(" ".join(str(pid) for pid in pool.pids().values()), flush=True)
            await asyncio.sleep(3600)

        asyncio.run(main())
        """
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": PYTHONPATH},
        cwd=str(isolated),
    )
    try:
        line = parent.stdout.readline()
        pids = [int(pid) for pid in line.split()]
        assert len(pids) == 2, line
        assert all(pid_alive(pid) for pid in pids)
    finally:
        parent.kill()
        parent.wait()

    wait_until(
        lambda: not any(pid_alive(pid) for pid in pids),
        interval=0.1,
        what="every child exiting with its parent",
    )


# ------------------------------------------------------------ handles and batches


def test_a_handle_names_the_key_it_is_bound_to():
    pool = ConnectorHostPool(_section(SLOW))

    live = PooledConnector(pool, ("live", None))
    live_ro = PooledConnector(pool, ("live", "readonly"))

    assert (live.target, live.execution_mode) == ("live", None)
    assert (live_ro.target, live_ro.execution_mode) == ("live", "readonly")


async def test_batched_reads_and_writes_reach_the_child_and_come_back_in_order(pools, writable):
    section, config_file, log = writable
    pool = pools(section, config_file=config_file)
    live = await pool.connector("live")

    values = await live.read_multiple_channels(["SR:A", "SR:B"], timeout=OK_TIMEOUT_S)
    results = await live.write_multiple_channels([("SR:SP1", 1.0), ("SR:SP2", 2.0)])

    assert sorted(values) == ["SR:A", "SR:B"]
    assert all(value.value is not None for value in values.values())
    assert [(r.channel_address, r.value_written) for r in results] == [
        ("SR:SP1", 1.0),
        ("SR:SP2", 2.0),
    ]
    assert all(result.outcome is not WriteOutcome.REFUSED for result in results)
    assert [line.split() for line in log.read_text().splitlines()] == [
        ["SR:SP1", "1.0"],
        ["SR:SP2", "2.0"],
    ]


# ------------------------------------------------------------ calls lost to a write timeout


@pytest.mark.parametrize(
    ("method", "args", "error", "lands"),
    [
        ("read_channel", ("SLOW:RB",), ConnectorHostLostError, False),
        ("write_channel", ("SLOW:SP2", 2.0), ConnectorHostWriteTimeoutError, True),
    ],
)
async def test_a_call_in_flight_on_a_child_killed_for_another_writes_timeout_is_lost_with_it(
    pools, writable, method, args, error, lands
):
    section, config_file, _ = writable
    pool = pools(section, config_file=config_file, timeout_grace_s=0.2, kill_on_write_timeout=True)
    live = await pool.connector("live")
    pid = live.pid

    bystander = asyncio.create_task(getattr(live, method)(*args, timeout=30.0))
    await asyncio.sleep(0.2)
    with pytest.raises(ConnectorHostWriteTimeoutError):
        await live.write_channel("SLOW:SP", 1.0, timeout=0.3)

    with pytest.raises(ConnectorHostLostError) as caught:
        await asyncio.wait_for(bystander, 10.0)
    lost = caught.value
    # Only a write is a write timeout; a read on the same child was just lost.
    assert type(lost) is error
    assert (lost.pid, lost.cause) == (pid, "write_timeout")
    assert "killed because another write on it missed its deadline" in str(lost)
    assert f"while {method!r} was in flight" in str(lost)
    assert ("The write may or may not have landed." in str(lost)) is lands
    assert not pid_alive(pid)


# ------------------------------------------------------------ start refusals


async def test_a_placeholder_inside_a_list_in_the_block_refuses_before_anything_is_spawned(
    pools, spawns, monkeypatch
):
    monkeypatch.delenv("OSPREY_POOL_TEST_UNSET_LIST", raising=False)
    block = {"channels": ["SR:A", ("SR:B", "${OSPREY_POOL_TEST_UNSET_LIST}")]}
    pool = pools(_section(SLOW, block=block))
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("live")

    assert caught.value.stage == "config"
    assert caught.value.pid is None
    assert "still carries ${OSPREY_POOL_TEST_UNSET_LIST} after environment resolution" in str(
        caught.value
    )
    assert spawns == []


async def test_a_standin_on_a_deployment_with_no_live_machine_passes_the_config_stage(
    pools, monkeypatch
):
    # No block names a real machine, so ``live`` does not resolve here and
    # there is no live endpoint for the stand-in to collide with.
    async def no_spawn(*args, **kwargs):
        raise OSError("pool test: spawning is disabled")

    monkeypatch.setattr(pool_module, "spawn_host", no_spawn)
    section = {
        "type": "live_standin",
        "connector": {"live_standin": {"gateways": _ca_gateways("127.0.0.1", 5064)}},
    }
    pool = pools(section)
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("standin")

    assert caught.value.stage == "spawn"
    assert "pool test: spawning is disabled" in str(caught.value)


async def test_a_child_that_exits_before_answering_init_is_refused_at_the_init_stage(pools, spawns):
    pool = pools(_section(EXITING))
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("live")

    assert caught.value.stage == "init"
    assert "exited before answering its init frame (exit code 3)" in str(caught.value)
    assert [name for name, _ in caught.value.phases] == ["main", "init", "imports"]
    assert spawns[0][1].returncode == 3
    assert pool.pids() == {}


async def test_a_child_that_exits_mid_call_reports_its_own_exit_code(pools):
    pool = pools(_section(EXITING_ON_READ))
    live = await pool.connector("live")

    with pytest.raises(ConnectorHostLostError) as caught:
        await asyncio.wait_for(live.read_channel("SR:A"), OK_TIMEOUT_S)

    assert caught.value.returncode == 4


def _doctor_init_reports(monkeypatch, doctor):
    """Pass every child's post-connect report through *doctor* on its way in.

    The child is real and answers honestly; only what the pool is handed is
    changed, so each verify check sees exactly one lie.
    """

    class DoctoringProxy(pool_module.ConnectorHostProxy):
        async def supervisor_request(self, method, kwargs, timeout):
            reply = await super().supervisor_request(method, kwargs, timeout)
            return doctor(reply) if method == "init" else reply

    monkeypatch.setattr(pool_module, "ConnectorHostProxy", DoctoringProxy)


def _with(**changes):
    return lambda report: {**report, **changes}


@pytest.mark.parametrize(
    ("mode", "doctor", "stage", "message"),
    [
        pytest.param(
            None,
            lambda report: [report],
            "init",
            "answered its init frame with list, not the post-connect report",
            id="report-not-a-dict",
        ),
        pytest.param(
            None,
            _with(connector_type="epics"),
            "verify",
            f"reports connector_type 'epics' where {SLOW!r} was derived",
            id="connector-type-mismatch",
        ),
        pytest.param(
            "readonly",
            _with(readonly_run=False),
            "verify",
            "was asked to run readonly but reports it is not in a readonly run",
            id="readonly-child-not-readonly",
        ),
        pytest.param(
            None,
            _with(mode="gateway", host="10.9.9.9"),
            "verify",
            "came up somewhere other than derived",
            id="endpoint-verification-fails",
        ),
    ],
)
async def test_a_child_whose_report_disagrees_with_the_derivation_is_refused_and_stopped(
    pools, spawns, monkeypatch, mode, doctor, stage, message
):
    _doctor_init_reports(monkeypatch, doctor)
    pool = pools(_section(SLOW))
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("live", execution_mode=mode)

    assert caught.value.stage == stage
    assert message in str(caught.value)
    assert len(spawns) == 1
    process = spawns[0][1]
    assert caught.value.pid == process.pid
    assert process.returncode is not None
    assert not pid_alive(process.pid)
    assert pool.pids() == {}


async def test_transport_mismatch_refused(pools, monkeypatch):
    """A child that built the other venue is refused by the transport it echoes."""
    _doctor_init_reports(monkeypatch, _with(transport="ca"))
    pool = pools(_section(SLOW))
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("live")

    assert caught.value.stage == "verify"
    assert "reports transport 'ca' where None was derived." in str(caught.value)
    assert pool.pids() == {}


# ------------------------------------------------------- the simulator in process


def _in_process_section() -> dict:
    return {
        "type": "virtual_accelerator",
        "connector": {"virtual_accelerator": in_process_config(_VIEW["view"], response_delay_ms=1)},
    }


async def test_in_process_va_key_serves_from_the_composite(pools, spawns):
    """``va`` on the simulator in process: a real child, no gateway, no network."""
    pool = pools(_in_process_section())
    va = await pool.connector("va")

    reading = await asyncio.wait_for(va.read_channel("SR:A"), OK_TIMEOUT_S)
    assert reading.value is not None
    with pytest.raises(ChannelNotFoundError) as unknown:
        await asyncio.wait_for(va.read_channel("NOT:SERVED"), OK_TIMEOUT_S)
    assert unknown.value.channel_address == "NOT:SERVED"
    assert len(spawns) == 1


async def test_served_va_without_gateway_still_refused(pools, spawns):
    """The served simulator is gated exactly as before: no gateway, no spawn."""
    section = {
        "type": "virtual_accelerator",
        "connector": {"virtual_accelerator": {"timeout_s": 1.0}},
    }
    pool = pools(section)
    with pytest.raises(ConnectorHostStartError) as caught:
        await pool.connector("va")

    assert caught.value.stage == "config"
    assert "broadcast" in str(caught.value)
    assert spawns == []


# ----------------------------------------------------- the lifetime tests, continued


async def test_leaving_an_async_with_block_stops_every_child_and_closes_the_pool():
    async with ConnectorHostPool(_section(SLOW), start_timeout_s=CHILD_START_TIMEOUT_S) as pool:
        live = await pool.connector("live")
        pid = live.pid
        assert pid_alive(pid)

    await async_wait_until(lambda: not pid_alive(pid))
    assert pool.pids() == {}
    with pytest.raises(RuntimeError, match="ConnectorHostPool is closed"):
        await pool.connector("live")


async def test_a_caller_queued_behind_a_start_that_close_interrupts_is_refused_as_closed(
    pools, spawns
):
    pool = pools(_section(SLOW_START))
    starting = asyncio.create_task(pool.connector("live"))
    await async_wait_until(lambda: spawns)
    queued = asyncio.create_task(pool.connector("live"))
    # Past the pool's first closed check, and waiting on the key's lock.
    await asyncio.sleep(0.1)

    await pool.close()

    with pytest.raises(RuntimeError, match="closed while this child was starting"):
        await starting
    with pytest.raises(RuntimeError, match=r"^ConnectorHostPool is closed$"):
        await queued
    assert len(spawns) == 1


async def test_disconnecting_a_key_with_no_child_starts_nothing(pools, spawns):
    pool = pools(_section(SLOW))

    await PooledConnector(pool, ("live", None)).disconnect()

    assert spawns == []
    assert pool.pids() == {}
