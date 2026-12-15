"""Writes through a connector-host child: ``ConnectorHostProxy`` and ``ConnectorHostPool``.

Routes 9 and 10 of the V1 write contract. The child is the public launch
(:func:`osprey_connectors.ipc.spawn_host` with :func:`~osprey_connectors.ipc.host_env`),
brought up with the ``init`` supervisor request, or the pool's own child behind a
:class:`~osprey_connectors.ipc.PooledConnector`. Either way it builds the ``epics``
connector of the deployment's ``live`` machine, reads its write tier and limits
from the deployment's ``config.yml`` and its switch from the record the inherited
environment names, and talks Channel Access to two soft IOCs: the
``write_access`` gateway and the ``read_only`` one, serving the same names with
values that tell them apart.

Every write is proven, and every refusal proven unsent, by reading the IOC in
this process through a client of its own (:meth:`.ioc.SoftIOC.get`), never
through the child.

What V1 does, and what is pinned: the child decides every write. Armed, every
entry point writes the IOC behind the write gateway; switch off, every entry
point refuses ``switch_off``, reads come from the read gateway, and a stop lands
on a child already running; past its limits ``write_channel`` raises
:class:`ChannelLimitsViolationError` in the parent, with the violation's fields
intact across the boundary. An explicit ``confirm=False`` reaches the child
(``unrequested``), and a channel the child cannot reach raises
:class:`ChannelUnreachableError` in the parent, naming it.

That the batch ``timeout`` reaches the child is pinned with a child serving the
facility's own connector (:class:`.facility.FacilityConnector`, named by dotted
type), importable there the way a facility's package is, on ``PYTHONPATH``; a
read of :data:`.facility.WRITE_TIMEOUTS` answers the timeouts its writes got.

The soft IOCs' ports are reserved under host-wide locks (:mod:`.ioc`), so this
file needs no xdist group of its own.
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.control_system import WriteOutcome
from osprey_connectors.errors import (
    ChannelLimitsViolationError,
    ChannelUnreachableError,
    ChannelWriteBlockedError,
    RefusalReason,
)
from osprey_connectors.ipc import (
    ConnectorHostPool,
    ConnectorHostProxy,
    PooledConnector,
    host_env,
    spawn_host,
    stop_host,
)

from .deployment import Deployment, deployment
from .facility import FIRST as FACILITY_FIRST
from .facility import SECOND as FACILITY_SECOND
from .facility import WRITE_TIMEOUTS, FacilityConnector
from .ioc import SoftIOC

TARGET = "live"
FIRST, SECOND, LIMITED = "CV1IPC:SP1", "CV1IPC:SP2", "CV1IPC:LIM"
RECORDS = (FIRST, SECOND, LIMITED)

#: A record neither IOC serves.
ABSENT = "CV1IPC:ABSENT"

#: The facility's own connector, by the dotted type its ``config.yml`` names.
FACILITY = f"{FacilityConnector.__module__}.{FacilityConnector.__qualname__}"

#: The directory that holds this test tree's top-level package.
TESTS_ROOT = Path(__file__).resolve().parents[2]
LIMIT = 10.0

#: What every record behind the read-only gateway holds, and keeps holding.
READ_SIDE = 42.0

#: Bound on a child starting and answering its ``init``.
START_S = 120.0


@pytest.fixture(scope="module")
def ioc() -> Iterator[SoftIOC]:
    """The IOC behind the ``write_access`` gateway."""
    with SoftIOC({FIRST: 1.0, SECOND: 2.0, LIMITED: 3.0}) as soft:
        yield soft


@pytest.fixture(scope="module")
def read_ioc() -> Iterator[SoftIOC]:
    """The IOC behind the ``read_only`` gateway: the same names, every one at :data:`READ_SIDE`."""
    with SoftIOC(dict.fromkeys(RECORDS, READ_SIDE)) as soft:
        yield soft


@pytest.fixture
def deployed(
    ioc: SoftIOC, read_ioc: SoftIOC, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Deployment]:
    block = {
        "timeout_s": 5.0,
        "gateways": {"read_only": read_ioc.endpoint(), "write_access": ioc.endpoint()},
    }
    with deployment(
        tmp_path / "deployment",
        monkeypatch,
        {"type": "epics", "writes": "allowed", "connector": {"epics": block}},
        record_target=TARGET,
        limits={LIMITED: {"writable": True, "min_value": -LIMIT, "max_value": LIMIT}},
    ) as dep:
        yield dep


@contextlib.asynccontextmanager
async def hosted(dep: Deployment) -> AsyncIterator[tuple[ConnectorHostProxy, Any]]:
    """A connector-host child serving *dep*'s ``live`` target, and its post-connect report."""
    process = await spawn_host(sys.executable, host_env())
    proxy = ConnectorHostProxy.from_process(process)
    try:
        report = await proxy.supervisor_request(
            "init",
            {
                "control_system": dep.section,
                "target": TARGET,
                "config_file": str(dep.config_path),
            },
            timeout=START_S,
        )
        yield proxy, report
    finally:
        await stop_host(process, proxy, grace_s=5.0)


@contextlib.asynccontextmanager
async def pooled(dep: Deployment) -> AsyncIterator[PooledConnector]:
    """The pool's connector for *dep*'s ``live`` target."""
    pool = ConnectorHostPool(dep.section, config_file=dep.config_path, start_timeout_s=START_S)
    try:
        yield await pool.connector(TARGET)
    finally:
        await pool.close()


def _fresh(ioc: SoftIOC, address: str, step: float = 1.25) -> float:
    """A value inside the limits that *address* does not hold yet."""
    held = ioc.get(address)
    value = round(held + step, 3)
    if value > LIMIT - 2:
        value = -LIMIT + 1.5
    assert value != pytest.approx(held)
    return value


def _read_side_untouched(read_ioc: SoftIOC) -> None:
    assert {name: read_ioc.get(name) for name in RECORDS} == dict.fromkeys(RECORDS, READ_SIDE)


async def _armed_writes(connector: Any, ioc: SoftIOC, read_ioc: SoftIOC) -> None:
    first = _fresh(ioc, FIRST)
    result = await connector.write_channel(FIRST, first)
    assert result.outcome is WriteOutcome.CONFIRMED
    assert result.observed_value == pytest.approx(first)
    assert ioc.get(FIRST) == pytest.approx(first)

    second = _fresh(ioc, SECOND)
    checked = await connector.write_channel_checked(SECOND, second)
    assert checked.outcome is WriteOutcome.CONFIRMED
    assert ioc.get(SECOND) == pytest.approx(second)

    first, second = _fresh(ioc, FIRST), _fresh(ioc, SECOND)
    results = await connector.write_multiple_channels([(FIRST, first), (SECOND, second)])
    assert [r.outcome for r in results] == [WriteOutcome.CONFIRMED, WriteOutcome.CONFIRMED]
    assert ioc.get(FIRST) == pytest.approx(first)
    assert ioc.get(SECOND) == pytest.approx(second)
    _read_side_untouched(read_ioc)


async def _refused_writes(connector: Any, ioc: SoftIOC, read_ioc: SoftIOC) -> None:
    before = {name: ioc.get(name) for name in (FIRST, SECOND)}
    value = _fresh(ioc, FIRST)

    result = await connector.write_channel(FIRST, value)
    assert result.outcome is WriteOutcome.REFUSED
    assert result.refusal_reason is RefusalReason.WRITES_DISABLED
    assert result.verdict_reason == "switch_off"

    with pytest.raises(ChannelWriteBlockedError) as raised:
        await connector.write_channel_checked(FIRST, value)
    assert raised.value.reason is RefusalReason.WRITES_DISABLED
    assert raised.value.verdict_reason == "switch_off"

    results = await connector.write_multiple_channels([(FIRST, value), (SECOND, value)])
    assert [r.outcome for r in results] == [WriteOutcome.REFUSED, WriteOutcome.REFUSED]
    assert {r.verdict_reason for r in results} == {"switch_off"}

    # Off, the child reads through the read-only gateway.
    assert float((await connector.read_channel(FIRST)).value) == pytest.approx(READ_SIDE)
    assert {name: ioc.get(name) for name in (FIRST, SECOND)} == pytest.approx(before)
    _read_side_untouched(read_ioc)


async def _limits_refusals(connector: Any, ioc: SoftIOC) -> None:
    before = {name: ioc.get(name) for name in (FIRST, LIMITED)}
    with pytest.raises(ChannelLimitsViolationError) as violation:
        await connector.write_channel(LIMITED, LIMIT + 1.0)
    assert violation.value.channel_address == LIMITED
    assert violation.value.violation_type == "MAX_EXCEEDED"
    assert violation.value.attempted_value == LIMIT + 1.0
    assert (violation.value.min_value, violation.value.max_value) == (-LIMIT, LIMIT)

    with pytest.raises(ChannelWriteBlockedError) as blocked:
        await connector.write_channel_checked(LIMITED, LIMIT + 1.0)
    assert blocked.value.reason is RefusalReason.LIMITS

    results = await connector.write_multiple_channels(
        [(FIRST, _fresh(ioc, FIRST)), (LIMITED, LIMIT + 1.0)]
    )
    assert [r.refusal_reason for r in results] == [
        RefusalReason.BATCH_REFUSED,
        RefusalReason.LIMITS,
    ]
    assert {name: ioc.get(name) for name in (FIRST, LIMITED)} == pytest.approx(before)


# -- route 9: ConnectorHostProxy ---------------------------------------------------


async def test_proxy_armed_every_entry_point_writes_through_the_child(
    deployed: Deployment, ioc: SoftIOC, read_ioc: SoftIOC
) -> None:
    deployed.arm(TARGET)
    async with hosted(deployed) as (proxy, report):
        assert report["writes_enabled"] is True
        await _armed_writes(proxy, ioc, read_ioc)


async def test_proxy_switch_off_every_entry_point_refuses(
    deployed: Deployment, ioc: SoftIOC, read_ioc: SoftIOC
) -> None:
    async with hosted(deployed) as (proxy, report):
        assert report["writes_enabled"] is False
        await _refused_writes(proxy, ioc, read_ioc)


async def test_proxy_a_stop_lands_on_a_child_already_running(
    deployed: Deployment, ioc: SoftIOC
) -> None:
    deployed.arm(TARGET)
    async with hosted(deployed) as (proxy, _report):
        written = _fresh(ioc, FIRST)
        assert (await proxy.write_channel(FIRST, written)).outcome is WriteOutcome.CONFIRMED
        assert ioc.get(FIRST) == pytest.approx(written)
        deployed.disarm(TARGET)

        result = await proxy.write_channel(FIRST, _fresh(ioc, FIRST))

        assert result.verdict_reason == "switch_off"
        assert ioc.get(FIRST) == pytest.approx(written)


async def test_proxy_a_value_past_its_limits_raises_across_the_boundary(
    deployed: Deployment, ioc: SoftIOC
) -> None:
    deployed.arm(TARGET)
    async with hosted(deployed) as (proxy, _report):
        await _limits_refusals(proxy, ioc)


# -- route 10: PooledConnector -----------------------------------------------------


async def test_pool_armed_every_entry_point_writes_through_the_child(
    deployed: Deployment, ioc: SoftIOC, read_ioc: SoftIOC
) -> None:
    deployed.arm(TARGET)
    async with pooled(deployed) as connector:
        assert connector.target == TARGET
        await _armed_writes(connector, ioc, read_ioc)


async def test_pool_switch_off_every_entry_point_refuses(
    deployed: Deployment, ioc: SoftIOC, read_ioc: SoftIOC
) -> None:
    async with pooled(deployed) as connector:
        await _refused_writes(connector, ioc, read_ioc)


async def test_pool_a_value_past_its_limits_raises_across_the_boundary(
    deployed: Deployment, ioc: SoftIOC
) -> None:
    deployed.arm(TARGET)
    async with pooled(deployed) as connector:
        await _limits_refusals(connector, ioc)


# -- what crosses the boundary besides a limits violation ---------------------------


async def test_proxy_an_explicit_confirm_reaches_the_child(
    deployed: Deployment, ioc: SoftIOC
) -> None:
    """``confirm=False`` is an answer: the child writes and does not confirm."""
    deployed.arm(TARGET)
    async with hosted(deployed) as (proxy, _report):
        value = _fresh(ioc, FIRST)

        result = await proxy.write_channel(FIRST, value, confirm=False)

        assert result.outcome is WriteOutcome.UNREQUESTED
        # Nobody waited for the put: the value lands after the call returns.
        assert ioc.await_value(FIRST, value) == pytest.approx(value)


async def test_proxy_a_channel_the_child_cannot_reach_raises_unreachable_in_the_parent(
    deployed: Deployment,
) -> None:
    """The child's ``ChannelUnreachableError`` is raised here as itself, naming the channel.

    A read: on ``epics`` a write to a record nobody serves is reported, not raised.
    """
    async with hosted(deployed) as (proxy, _report):
        with pytest.raises(ChannelUnreachableError) as raised:
            await proxy.read_channel(ABSENT, timeout=1.0)

        assert raised.value.channel_address == ABSENT


@pytest.fixture
def facility_deployed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Deployment]:
    """A deployment whose ``live`` machine is the facility's own connector, importable by the
    child the way a facility's package is: on the child's ``PYTHONPATH``."""
    path = [str(TESTS_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(path))
    section = {"type": FACILITY, "writes": "allowed", "connector": {FACILITY: {}}}
    with deployment(tmp_path / "deployment", monkeypatch, section, record_target=TARGET) as dep:
        yield dep


async def test_proxy_the_batch_timeout_reaches_the_child(facility_deployed: Deployment) -> None:
    facility_deployed.arm(TARGET)
    async with hosted(facility_deployed) as (proxy, _report):
        results = await proxy.write_multiple_channels(
            [(FACILITY_FIRST, 4.5), (FACILITY_SECOND, 5.5)], timeout=7.5
        )

        assert [r.outcome for r in results] == [WriteOutcome.CONFIRMED, WriteOutcome.CONFIRMED]
        assert (await proxy.read_channel(WRITE_TIMEOUTS)).value == [7.5, 7.5]
