# ruff: noqa: ARG002 - each method's signature is the public base's (or client library's), which fixes parameters a fake does not read
"""Writes over DOOCS and TANGO, built by type name, against a fake third-party client.

Routes 5 and 6 of the V1 write contract. Both connectors import their client
library inside ``connect()`` by its top-level name (``doocs4py``, PyTango's
``tango``), so a deployment without the library still builds them; that is
what lets a stand-in client be put in ``sys.modules`` under the library's own
name. The stand-in is a third-party name, never a connector name: nothing of
the connector is replaced.

The fakes hold a value per channel. A ``set`` / ``write_attribute`` stores it and
a ``get`` / ``read_attribute`` returns it, so a confirmed write is a value the
fake now holds, and a refused one leaves it as it was.

The fakes implement only the client calls today's connectors make (DOOCS:
``names``/``get``/``set``/``Address``/``subscribe``/``unsubscribe``; TANGO:
``Database().get_info`` and ``DeviceProxy``'s ``set_timeout_millis``,
``read_attribute``, ``write_attribute``, ``get_attribute_config``,
``subscribe_event``, ``unsubscribe_event``). A later implementation that calls
another real client API meets an ``AttributeError`` here: a gap of the fake, to
be filled in the fake, not a change of V1 behaviour.

What V1 does, and what is pinned, for both types: armed, ``write_channel``
confirms, ``write_channel_checked`` returns the result and
``write_multiple_channels`` writes every channel in order; switch off, every
entry point refuses ``WRITES_DISABLED`` / ``switch_off`` and nothing is set; past
its limits ``write_channel`` raises :class:`ChannelLimitsViolationError` and
nothing is set; a value the client holds differently is a ``mismatch``, which
``write_channel_checked`` raises as :class:`ChannelWriteFailedError`; a batch
whose limits check could not be made (a setpoint the check cannot read as a
number) is refused ``VALIDATION_ERROR`` and nothing is set.

The client stand-in is installed with a literal library name: the package
guard admits ``sys.modules`` in that one form only.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.control_system import ControlSystemConnector, WriteOutcome
from osprey_connectors.errors import (
    ChannelLimitsViolationError,
    ChannelWriteBlockedError,
    ChannelWriteFailedError,
    RefusalReason,
)
from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors

from .deployment import Deployment, deployment

LIMIT = 10.0


# -- the stand-in clients ------------------------------------------------------


class Machine:
    """The values a fake control system holds, and every value set on it, in order."""

    def __init__(self, values: dict[str, Any]) -> None:
        self.values = dict(values)
        self.sets: list[tuple[str, Any]] = []
        #: A channel whose sets the machine stores as this value instead (a clamp).
        self.clamps: dict[str, Any] = {}

    def set(self, address: str, value: Any) -> None:
        self.sets.append((address, value))
        self.values[address] = self.clamps.get(address, value)


class _EqTimestamp:
    def get_seconds_and_microseconds_since_epoch(self) -> tuple[int, int]:
        return 1_760_000_000, 0


class _EqData:
    def __init__(self, value: Any) -> None:
        self.value = value
        self.macropulse = 0
        self.timestamp = _EqTimestamp()

    def get_data(self) -> Any:
        return self.value


def fake_doocs4py(machine: Machine) -> types.ModuleType:
    """A ``doocs4py`` module serving *machine*: the surface the DOOCS connector calls."""
    module = types.ModuleType("doocs4py")
    module.__version__ = "contract-v1"  # type: ignore[attr-defined]
    module.names = lambda pattern: [["", "CV1.FACILITY"]]  # type: ignore[attr-defined]
    module.get = lambda address: _EqData(machine.values[address])  # type: ignore[attr-defined]
    module.set = machine.set  # type: ignore[attr-defined]
    module.Address = lambda address: address  # type: ignore[attr-defined]
    module.subscribe = lambda address, callback: None  # type: ignore[attr-defined]
    module.unsubscribe = lambda address: None  # type: ignore[attr-defined]
    return module


class _Attribute:
    def __init__(self, value: Any) -> None:
        self.value = value
        self.quality = None
        self.time = None
        self.type = None


class _DeviceProxy:
    def __init__(self, machine: Machine, device: str) -> None:
        self.machine = machine
        self.device = device

    def set_timeout_millis(self, timeout: int) -> None:
        pass

    def read_attribute(self, attribute: str) -> _Attribute:
        return _Attribute(self.machine.values[f"{self.device}/{attribute}"])

    def write_attribute(self, attribute: str, value: Any) -> None:
        self.machine.set(f"{self.device}/{attribute}", value)

    def get_attribute_config(self, attribute: str) -> object:
        return types.SimpleNamespace(enum_labels=None)

    def subscribe_event(self, attribute: str, event_type: object, callback: Callable) -> int:
        return 1

    def unsubscribe_event(self, event_id: int) -> None:
        pass


def fake_tango(machine: Machine) -> types.ModuleType:
    """A ``tango`` (PyTango) module serving *machine*: the surface the TANGO connector calls."""
    module = types.ModuleType("tango")
    module.__version__ = "contract-v1"  # type: ignore[attr-defined]
    database = types.SimpleNamespace(get_info=lambda: "TANGO database contract-v1")
    module.Database = lambda *host_port: database  # type: ignore[attr-defined]
    module.DeviceProxy = lambda name: _DeviceProxy(machine, name)  # type: ignore[attr-defined]
    module.EventType = types.SimpleNamespace(CHANGE_EVENT="change")  # type: ignore[attr-defined]
    return module


# -- the routes ----------------------------------------------------------------


@dataclass(frozen=True)
class Route:
    """One connector type, the client module it imports, and three of its channels."""

    connector_type: str
    module: str
    make_module: Callable[[Machine], types.ModuleType]
    first: str
    second: str
    limited: str


ROUTES = (
    Route(
        "doocs",
        "doocs4py",
        fake_doocs4py,
        "CV1.FACILITY/MAGNET/A/CURRENT.SP",
        "CV1.FACILITY/MAGNET/B/CURRENT.SP",
        "CV1.FACILITY/MAGNET/LIM/CURRENT.SP",
    ),
    Route(
        "tango",
        "tango",
        fake_tango,
        "cv1/magnet/a/current",
        "cv1/magnet/b/current",
        "cv1/magnet/lim/current",
    ),
)


@pytest.fixture(params=ROUTES, ids=[route.connector_type for route in ROUTES])
def route(request: pytest.FixtureRequest) -> Route:
    return request.param


@pytest.fixture
def machine(route: Route, monkeypatch: pytest.MonkeyPatch) -> Machine:
    """The fake machine, installed as the route's client library for this test only."""
    held = Machine({route.first: 1.0, route.second: 2.0, route.limited: 3.0})
    client = route.make_module(held)
    # Spelled out per library: the guard admits ``sys.modules`` only with a literal name.
    if route.module == "doocs4py":
        monkeypatch.setitem(sys.modules, "doocs4py", client)
    else:
        monkeypatch.setitem(sys.modules, "tango", client)
    return held


@pytest.fixture
def deployed(route: Route, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Deployment]:
    section = {
        "type": route.connector_type,
        "writes": "allowed",
        "connector": {route.connector_type: {"timeout_s": 5.0}},
    }
    register_builtin_connectors()
    with deployment(
        tmp_path / "deployment",
        monkeypatch,
        section,
        limits={route.limited: {"writable": True, "min_value": -LIMIT, "max_value": LIMIT}},
    ) as dep:
        yield dep


async def _create(dep: Deployment) -> ControlSystemConnector:
    return await ConnectorFactory.create_control_system_connector(
        dep.section, control_target="live"
    )


async def test_the_connector_imports_its_client_by_name_inside_connect(
    route: Route, machine: Machine, deployed: Deployment
) -> None:
    """Feasibility of the stand-in: the build reads the client from ``sys.modules`` at connect."""
    connector = await _create(deployed)
    try:
        assert (await connector.read_channel(route.first)).value == 1.0
        machine.values[route.first] = 1.5
        assert (await connector.read_channel(route.first)).value == 1.5
    finally:
        await connector.disconnect()


async def test_write_channel_confirms_the_value_the_client_now_holds(
    route: Route, machine: Machine, deployed: Deployment
) -> None:
    deployed.arm("live")
    connector = await _create(deployed)
    try:
        result = await connector.write_channel(route.first, 4.5)

        assert result.outcome is WriteOutcome.CONFIRMED
        assert result.value_written == 4.5
        assert result.observed_value == 4.5
        assert machine.sets == [(route.first, 4.5)]
        assert machine.values[route.first] == 4.5
    finally:
        await connector.disconnect()


async def test_write_channel_checked_returns_the_confirmed_result(
    route: Route, machine: Machine, deployed: Deployment
) -> None:
    deployed.arm("live")
    connector = await _create(deployed)
    try:
        result = await connector.write_channel_checked(route.second, -6.25)

        assert result.outcome is WriteOutcome.CONFIRMED
        assert machine.values[route.second] == -6.25
    finally:
        await connector.disconnect()


async def test_write_multiple_channels_sets_every_channel_in_order(
    route: Route, machine: Machine, deployed: Deployment
) -> None:
    deployed.arm("live")
    connector = await _create(deployed)
    try:
        results = await connector.write_multiple_channels([(route.first, 7.0), (route.second, 8.0)])

        assert [r.outcome for r in results] == [WriteOutcome.CONFIRMED, WriteOutcome.CONFIRMED]
        assert machine.sets == [(route.first, 7.0), (route.second, 8.0)]
    finally:
        await connector.disconnect()


async def test_a_value_held_differently_is_a_mismatch_and_checked_raises_failed(
    route: Route, machine: Machine, deployed: Deployment
) -> None:
    deployed.arm("live")
    machine.clamps[route.second] = 5.0
    connector = await _create(deployed)
    try:
        result = await connector.write_channel(route.second, 6.0)
        assert result.outcome is WriteOutcome.MISMATCH
        assert result.observed_value == 5.0

        with pytest.raises(ChannelWriteFailedError) as raised:
            await connector.write_channel_checked(route.second, 7.0)
        assert raised.value.outcome is WriteOutcome.MISMATCH
        assert (raised.value.value_written, raised.value.observed_value) == (7.0, 5.0)
    finally:
        await connector.disconnect()


async def test_with_the_switch_off_every_entry_point_refuses_and_nothing_is_set(
    route: Route, machine: Machine, deployed: Deployment
) -> None:
    connector = await _create(deployed)
    try:
        result = await connector.write_channel(route.first, 4.5)
        assert result.outcome is WriteOutcome.REFUSED
        assert result.refusal_reason is RefusalReason.WRITES_DISABLED
        assert result.verdict_reason == "switch_off"

        with pytest.raises(ChannelWriteBlockedError) as raised:
            await connector.write_channel_checked(route.first, 4.5)
        assert raised.value.verdict_reason == "switch_off"

        results = await connector.write_multiple_channels([(route.first, 4.5), (route.second, 5.5)])
        assert {r.verdict_reason for r in results} == {"switch_off"}

        assert machine.sets == []
        assert machine.values[route.first] == 1.0
    finally:
        await connector.disconnect()


async def test_a_value_past_its_limits_is_refused_at_every_entry_point(
    route: Route, machine: Machine, deployed: Deployment
) -> None:
    deployed.arm("live")
    connector = await _create(deployed)
    try:
        with pytest.raises(ChannelLimitsViolationError) as violation:
            await connector.write_channel(route.limited, LIMIT + 1.0)
        assert violation.value.channel_address == route.limited
        assert violation.value.violation_type == "MAX_EXCEEDED"
        assert violation.value.attempted_value == LIMIT + 1.0

        with pytest.raises(ChannelWriteBlockedError) as blocked:
            await connector.write_channel_checked(route.limited, LIMIT + 1.0)
        assert blocked.value.reason is RefusalReason.LIMITS

        results = await connector.write_multiple_channels(
            [(route.first, 4.5), (route.limited, LIMIT + 1.0)]
        )
        assert [r.refusal_reason for r in results] == [
            RefusalReason.BATCH_REFUSED,
            RefusalReason.LIMITS,
        ]

        assert machine.sets == []
        assert machine.values[route.limited] == 3.0
    finally:
        await connector.disconnect()


class Uncheckable(float):
    """A facility's setpoint type: a real number that refuses to be read as a plain ``float``."""

    def __float__(self) -> float:
        raise ArithmeticError("this setpoint carries units and is never read bare")


async def test_a_batch_whose_limits_check_could_not_be_made_is_refused_and_nothing_is_set(
    route: Route, machine: Machine, deployed: Deployment
) -> None:
    """Fail closed: a value the limits check could not compare is not a value it approved."""
    deployed.arm("live")
    connector = await _create(deployed)
    try:
        results = await connector.write_multiple_channels(
            [(route.first, 4.5), (route.limited, Uncheckable(5.0))]
        )

        assert [r.outcome for r in results] == [WriteOutcome.REFUSED, WriteOutcome.REFUSED]
        assert [r.refusal_reason for r in results] == [
            RefusalReason.BATCH_REFUSED,
            RefusalReason.VALIDATION_ERROR,
        ]
        assert machine.sets == []
        assert machine.values[route.limited] == 3.0
    finally:
        await connector.disconnect()
