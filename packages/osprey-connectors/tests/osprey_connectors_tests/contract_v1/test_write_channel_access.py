"""Writes over Channel Access, built by type name: ``epics``, ``live_standin``, served VA.

Routes 1-3 of the V1 write contract. Each type is built through
:class:`~osprey_connectors.factory.ConnectorFactory` from the section a user
writes, against real soft IOCs standing in for the facility's gateways, the live
stand-in and the served virtual accelerator. Writes are armed as a person arms
them (:mod:`.deployment`).

Every write is proven, and every refusal is proven unsent, by reading the IOC
through a client that is not the connector (:meth:`.ioc.SoftIOC.get`, pvAccess
from a context of its own), never by reading back through the connector.

``epics`` names two gateways, each a different IOC serving the same record
names with values that tell them apart: ``write_access`` (the IOC every route
writes to) and ``read_only`` (an IOC nothing may ever write to).

What V1 does, and what is pinned:

* armed, ``write_channel`` returns ``confirmed`` with the value the IOC now
  holds; ``write_channel_checked`` returns that result; ``write_multiple_channels``
  writes and confirms every channel;
* on ``epics`` an armed connector writes through the ``write_access`` gateway and
  never the ``read_only`` one; a connector whose switch is off reads through
  ``read_only``; one connected before its switch was armed stays there and
  refuses a write ``switching`` until it reconnects;
* switch off, every entry point refuses with ``WRITES_DISABLED`` /
  ``switch_off``: ``write_channel`` returns the refusal, ``write_channel_checked``
  raises :class:`ChannelWriteBlockedError`, a batch refuses every row;
* a login whose tier is ``never`` is refused ``tier_never`` with its switch on;
* a value outside its limits makes ``write_channel`` **raise**
  :class:`ChannelLimitsViolationError`, ``write_channel_checked`` raise
  :class:`ChannelWriteBlockedError` (``LIMITS``), and a batch refuse every row
  (``LIMITS`` for the write, ``BATCH_REFUSED`` for the rest) with nothing sent;
* on ``epics``, a channel the limits database marks not writable, a step past
  the channel's ``max_step``, a held session and a run launched with writes held
  off are each refused, and the IOC keeps its value;
* a setpoint the IOC clamps is a ``mismatch``, and ``write_channel_checked``
  raises :class:`ChannelWriteFailedError` carrying both values; the comparison
  is the documented one part per million: half a unit off at 100 is a
  ``mismatch``, a ten-millionth off is ``confirmed``;
* on ``epics``, with the switch on, every entry point refuses a read-only run
  (``readonly_run``), a login the per-login tier map marks ``never``
  (``tier_never``), and a connector the factory built with no target
  (``target_unknown``); under ``limits_checking.mode: exclusive`` a channel the
  limits database does not list is refused as a limits violation;
* on the served VA, a deployment that names no real machine refuses a
  connector built for ``live`` (``target_unknown``), ``live``'s switch on: the one
  route where a target in ``CONTROL_TARGETS`` does not resolve.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors import session_hold
from osprey_connectors.control_system import (
    ControlSystemConnector,
    WriteOutcome,
    raise_for_write_results,
    values_match,
)
from osprey_connectors.errors import (
    ChannelLimitsViolationError,
    ChannelWriteBlockedError,
    ChannelWriteFailedError,
    RefusalReason,
)
from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors
from osprey_connectors.posture_env import POSTURE_ENV_VAR, SANDBOX_MODE
from osprey_connectors.posture_store import (
    LAUNCH_POSTURE_ENV_VAR,
    POSTURE_SANDBOX,
    POSTURE_WRITES,
    launch_posture_stamp,
)
from osprey_connectors.types import LIMITS_MODE_EXCLUSIVE, TARGET_LIVE

from .deployment import LIMITS_FILE, LOGIN, SESSION_ID_ENV, Deployment, deployment
from .ioc import SoftIOC

# xdist_group("soft-ioc"): this file starts real soft IOCs, as the test tree's
# other soft-IOC files do; one worker runs the group.
pytestmark = pytest.mark.xdist_group("soft-ioc")

#: The drive range every setpoint record clamps a put to.
DRIVE_LIMIT = 100.0

#: The limits database's bounds on the ``LIM`` record of each route.
LIMIT = 10.0

#: The ``max_step`` on the ``STEP`` record, and that record's bounds.
MAX_STEP = 2.0
STEP_BOUND = 50.0

#: What every record of the read-only gateway's IOC holds, and keeps holding:
#: no write may ever reach that IOC.
READ_SIDE = 42.0


@dataclass(frozen=True)
class Route:
    """One connector type over Channel Access, and the machine it is armed for."""

    connector_type: str
    target: str
    prefix: str

    @property
    def first(self) -> str:
        return f"{self.prefix}:SP1"

    @property
    def second(self) -> str:
        return f"{self.prefix}:SP2"

    @property
    def limited(self) -> str:
        return f"{self.prefix}:LIM"

    @property
    def read_only(self) -> str:
        return f"{self.prefix}:RO"

    @property
    def stepped(self) -> str:
        return f"{self.prefix}:STEP"

    @property
    def records(self) -> tuple[str, ...]:
        return (self.first, self.second, self.limited, self.read_only, self.stepped)

    def section(
        self, ioc: SoftIOC, read_ioc: SoftIOC, writes: str = "allowed"
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The ``control_system`` section a user writes for this type, and any extra keys."""
        if self.connector_type == "epics":
            # Both gateways, as the how-to shows: an armed connector writes
            # through ``write_access``, one whose switch is off reads through
            # ``read_only``. Here they are two IOCs that can be told apart.
            block = {
                "timeout_s": 5.0,
                "gateways": {"read_only": read_ioc.endpoint(), "write_access": ioc.endpoint()},
            }
            return _section(self.connector_type, block, writes), {}
        if self.connector_type == "live_standin":
            block = {"timeout_s": 5.0, "gateways": {"read_only": ioc.endpoint()}}
            return _section(self.connector_type, block, writes), {}
        # The served VA's gateway names no port: it follows the deployed VA's port.
        gateway = {"address": ioc.host, "use_name_server": False}
        block = {"serving": "container", "timeout_s": 5.0, "gateways": {"read_only": gateway}}
        return (
            _section(self.connector_type, block, writes),
            {"services": {"virtual_accelerator": {"port": ioc.ports.ca_server}}},
        )

    def limits(self) -> dict[str, dict[str, Any]]:
        """The limits database a user writes for this route's channels."""
        return {
            self.limited: {"writable": True, "min_value": -LIMIT, "max_value": LIMIT},
            self.read_only: {"writable": False},
            self.stepped: {
                "writable": True,
                "min_value": -STEP_BOUND,
                "max_value": STEP_BOUND,
                "max_step": MAX_STEP,
            },
        }


def _section(connector_type: str, block: dict[str, Any], writes: str) -> dict[str, Any]:
    return {"type": connector_type, "writes": writes, "connector": {connector_type: block}}


ROUTES = (
    Route("epics", "live", "CV1EPICS"),
    Route("live_standin", "standin", "CV1STANDIN"),
    Route("virtual_accelerator", "va", "CV1VA"),
)
EPICS = ROUTES[0]


@pytest.fixture(scope="module")
def ioc() -> Iterator[SoftIOC]:
    """The IOC every route writes to: the write gateway, the stand-in, the served VA."""
    with SoftIOC(
        {name: 0.0 for route in ROUTES for name in route.records}, drive_limit=DRIVE_LIMIT
    ) as soft:
        yield soft


@pytest.fixture(scope="module")
def read_ioc() -> Iterator[SoftIOC]:
    """The ``epics`` read-only gateway: the same record names, every one at :data:`READ_SIDE`."""
    with SoftIOC(dict.fromkeys(EPICS.records, READ_SIDE), drive_limit=DRIVE_LIMIT) as soft:
        yield soft


@pytest.fixture(params=ROUTES, ids=[route.connector_type for route in ROUTES])
def route(request: pytest.FixtureRequest) -> Route:
    return request.param


def _deploy(
    route: Route,
    ioc: SoftIOC,
    read_ioc: SoftIOC,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    writes: str = "allowed",
    **section_keys: Any,
) -> Any:
    """The route's deployment under *root*; *section_keys* are further ``control_system`` keys."""
    section, extra = route.section(ioc, read_ioc, writes)
    section.update(section_keys)
    register_builtin_connectors()
    return deployment(
        root,
        monkeypatch,
        section,
        record_target=route.target,
        limits=route.limits(),
        extra=extra,
    )


@pytest.fixture
def deployed(
    route: Route, ioc: SoftIOC, read_ioc: SoftIOC, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Deployment]:
    """The route's deployment against the IOCs, every switch off."""
    with _deploy(route, ioc, read_ioc, tmp_path / "deployment", monkeypatch) as dep:
        yield dep


async def _create(route: Route, dep: Deployment) -> ControlSystemConnector:
    return await ConnectorFactory.create_control_system_connector(
        dep.section, control_target=route.target
    )


def _fresh_value(ioc: SoftIOC, address: str) -> float:
    """A value inside every limit that *address* does not hold yet on *ioc*."""
    held = ioc.get(address)
    value = round(held + 1.25, 3)
    if value > LIMIT - 1:
        value = -LIMIT + 1.5
    assert value != pytest.approx(held)
    return value


def _read_side_untouched(read_ioc: SoftIOC) -> None:
    """Nothing ever reached the ``epics`` read-only gateway's IOC."""
    assert {name: read_ioc.get(name) for name in EPICS.records} == dict.fromkeys(
        EPICS.records, READ_SIDE
    )


# -- armed ---------------------------------------------------------------------


async def test_write_channel_confirms_the_value_the_ioc_now_holds(
    route: Route, deployed: Deployment, ioc: SoftIOC, read_ioc: SoftIOC
) -> None:
    deployed.arm(route.target)
    connector = await _create(route, deployed)
    try:
        value = _fresh_value(ioc, route.first)

        result = await connector.write_channel(route.first, value)

        assert result.outcome is WriteOutcome.CONFIRMED
        assert result.channel_address == route.first
        assert result.value_written == value
        assert result.observed_value == pytest.approx(value)
        assert result.refusal_reason is None
        assert result.error_message is None
        assert ioc.get(route.first) == pytest.approx(value)
        _read_side_untouched(read_ioc)
    finally:
        await connector.disconnect()


async def test_write_channel_checked_returns_the_confirmed_result(
    route: Route, deployed: Deployment, ioc: SoftIOC
) -> None:
    deployed.arm(route.target)
    connector = await _create(route, deployed)
    try:
        value = _fresh_value(ioc, route.second)

        result = await connector.write_channel_checked(route.second, value)

        assert result.outcome is WriteOutcome.CONFIRMED
        assert result.observed_value == pytest.approx(value)
        assert ioc.get(route.second) == pytest.approx(value)
    finally:
        await connector.disconnect()


async def test_write_multiple_channels_writes_and_confirms_every_channel(
    route: Route, deployed: Deployment, ioc: SoftIOC, read_ioc: SoftIOC
) -> None:
    deployed.arm(route.target)
    connector = await _create(route, deployed)
    try:
        first = _fresh_value(ioc, route.first)
        second = _fresh_value(ioc, route.second)

        results = await connector.write_multiple_channels(
            [(route.first, first), (route.second, second)]
        )

        assert [r.channel_address for r in results] == [route.first, route.second]
        assert [r.outcome for r in results] == [WriteOutcome.CONFIRMED, WriteOutcome.CONFIRMED]
        assert raise_for_write_results(results) == results
        assert ioc.get(route.first) == pytest.approx(first)
        assert ioc.get(route.second) == pytest.approx(second)
        _read_side_untouched(read_ioc)
    finally:
        await connector.disconnect()


async def test_a_clamped_setpoint_is_a_mismatch_and_checked_raises_failed(
    route: Route, deployed: Deployment, ioc: SoftIOC
) -> None:
    """The IOC clamps a put past its drive range: reported, never smoothed over."""
    deployed.arm(route.target)
    connector = await _create(route, deployed)
    try:
        result = await connector.write_channel(route.second, DRIVE_LIMIT + 50.0)

        assert result.outcome is WriteOutcome.MISMATCH
        assert result.value_written == DRIVE_LIMIT + 50.0
        assert result.observed_value == pytest.approx(DRIVE_LIMIT)
        assert result.error_message is None
        assert ioc.get(route.second) == pytest.approx(DRIVE_LIMIT)

        with pytest.raises(ChannelWriteFailedError) as raised:
            await connector.write_channel_checked(route.second, -DRIVE_LIMIT - 50.0)
        assert raised.value.outcome is WriteOutcome.MISMATCH
        assert raised.value.reason == "MISMATCH"
        assert raised.value.channel_address == route.second
        assert raised.value.value_written == -DRIVE_LIMIT - 50.0
        assert raised.value.observed_value == pytest.approx(-DRIVE_LIMIT)
        assert ioc.get(route.second) == pytest.approx(-DRIVE_LIMIT)
    finally:
        await connector.disconnect()


# -- refused -------------------------------------------------------------------


async def _assert_every_entry_point_refused(
    connector: ControlSystemConnector, route: Route, ioc: SoftIOC, verdict_reason: str
) -> None:
    """Every entry point refuses *verdict_reason*, and the IOC holds what it held."""
    before = ioc.get(route.first)
    other = ioc.get(route.second)
    value = _fresh_value(ioc, route.first)

    result = await connector.write_channel(route.first, value)
    assert result.outcome is WriteOutcome.REFUSED
    assert result.refusal_reason is RefusalReason.WRITES_DISABLED
    assert result.verdict_reason == verdict_reason
    assert result.observed_value is None

    with pytest.raises(ChannelWriteBlockedError) as raised:
        await connector.write_channel_checked(route.first, value)
    assert raised.value.reason is RefusalReason.WRITES_DISABLED
    assert raised.value.verdict_reason == verdict_reason
    assert raised.value.channel_address == route.first

    results = await connector.write_multiple_channels([(route.first, value), (route.second, value)])
    assert [r.outcome for r in results] == [WriteOutcome.REFUSED, WriteOutcome.REFUSED]
    assert {r.verdict_reason for r in results} == {verdict_reason}
    with pytest.raises(ChannelWriteBlockedError):
        raise_for_write_results(results)

    assert ioc.get(route.first) == pytest.approx(before)
    assert ioc.get(route.second) == pytest.approx(other)


async def test_with_the_switch_off_every_entry_point_refuses_and_nothing_is_written(
    route: Route, deployed: Deployment, ioc: SoftIOC, read_ioc: SoftIOC
) -> None:
    connector = await _create(route, deployed)
    try:
        await _assert_every_entry_point_refused(connector, route, ioc, "switch_off")
        _read_side_untouched(read_ioc)
    finally:
        await connector.disconnect()


async def test_a_value_past_its_limits_is_refused_at_every_entry_point(
    route: Route, deployed: Deployment, ioc: SoftIOC
) -> None:
    deployed.arm(route.target)
    connector = await _create(route, deployed)
    try:
        before = ioc.get(route.limited)
        other = ioc.get(route.first)
        too_high = LIMIT + 40.0

        with pytest.raises(ChannelLimitsViolationError) as violation:
            await connector.write_channel(route.limited, too_high)
        assert violation.value.channel_address == route.limited
        assert violation.value.attempted_value == too_high
        assert violation.value.violation_type == "MAX_EXCEEDED"
        assert violation.value.min_value == -LIMIT
        assert violation.value.max_value == LIMIT

        with pytest.raises(ChannelWriteBlockedError) as blocked:
            await connector.write_channel_checked(route.limited, too_high)
        assert blocked.value.reason is RefusalReason.LIMITS
        assert blocked.value.channel_address == route.limited

        fresh = _fresh_value(ioc, route.first)
        results = await connector.write_multiple_channels(
            [(route.first, fresh), (route.limited, too_high)]
        )
        assert [r.outcome for r in results] == [WriteOutcome.REFUSED, WriteOutcome.REFUSED]
        assert [r.refusal_reason for r in results] == [
            RefusalReason.BATCH_REFUSED,
            RefusalReason.LIMITS,
        ]

        assert ioc.get(route.limited) == pytest.approx(before)
        assert ioc.get(route.first) == pytest.approx(other)
    finally:
        await connector.disconnect()


# -- epics: the build seam and the gateway it selects ---------------------------

epics_only = pytest.mark.parametrize("route", [EPICS], ids=["epics"], indirect=True)


@epics_only
async def test_build_then_connect_writes_like_create(
    route: Route, deployed: Deployment, ioc: SoftIOC
) -> None:
    """``build_control_system_connector`` + ``connect``, the section read from the loaded config."""
    deployed.arm(route.target)
    connector, type_config = ConnectorFactory.build_control_system_connector(
        control_target=route.target
    )
    assert type_config == deployed.section["connector"]["epics"]
    await connector.connect(type_config)
    try:
        value = _fresh_value(ioc, route.first)
        result = await connector.write_channel(route.first, value)
        assert result.outcome is WriteOutcome.CONFIRMED
        assert ioc.get(route.first) == pytest.approx(value)
    finally:
        await connector.disconnect()


@epics_only
async def test_armed_writes_go_through_the_write_gateway_and_off_reads_the_read_gateway(
    route: Route, deployed: Deployment, ioc: SoftIOC, read_ioc: SoftIOC
) -> None:
    """The gateway is chosen by the verdict at ``connect()``: two IOCs tell them apart."""
    off = await _create(route, deployed)
    try:
        assert ioc.get(route.first) != pytest.approx(READ_SIDE)
        assert float((await off.read_channel(route.first)).value) == pytest.approx(READ_SIDE)
    finally:
        await off.disconnect()

    deployed.arm(route.target)
    armed = await _create(route, deployed)
    try:
        value = _fresh_value(ioc, route.first)
        held = float((await armed.read_channel(route.first)).value)
        assert held == pytest.approx(ioc.get(route.first))

        result = await armed.write_channel(route.first, value)

        assert result.outcome is WriteOutcome.CONFIRMED
        assert ioc.get(route.first) == pytest.approx(value)
        _read_side_untouched(read_ioc)
    finally:
        await armed.disconnect()


@epics_only
async def test_a_switch_armed_after_connect_is_refused_switching_until_reconnect(
    route: Route, deployed: Deployment, ioc: SoftIOC, read_ioc: SoftIOC
) -> None:
    """Connected while off, the connector sits on the read gateway; the next one writes."""
    stale = await _create(route, deployed)
    try:
        deployed.arm(route.target)
        before = ioc.get(route.first)
        value = _fresh_value(ioc, route.first)

        result = await stale.write_channel(route.first, value)

        assert result.outcome is WriteOutcome.REFUSED
        assert result.refusal_reason is RefusalReason.WRITES_DISABLED
        assert result.verdict_reason == "switching"
        assert float((await stale.read_channel(route.first)).value) == pytest.approx(READ_SIDE)
        assert ioc.get(route.first) == pytest.approx(before)
        _read_side_untouched(read_ioc)
    finally:
        await stale.disconnect()

    fresh = await _create(route, deployed)
    try:
        result = await fresh.write_channel(route.first, value)
        assert result.outcome is WriteOutcome.CONFIRMED
        assert ioc.get(route.first) == pytest.approx(value)
    finally:
        await fresh.disconnect()


# -- epics: the other refusals a user would notice ------------------------------


@epics_only
async def test_a_never_tier_refuses_every_entry_point_with_the_switch_on(
    route: Route, ioc: SoftIOC, read_ioc: SoftIOC, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _deploy(route, ioc, read_ioc, tmp_path / "never", monkeypatch, writes="never") as dep:
        dep.arm(route.target)
        connector = await _create(route, dep)
        try:
            await _assert_every_entry_point_refused(connector, route, ioc, "tier_never")
            _read_side_untouched(read_ioc)
        finally:
            await connector.disconnect()


@epics_only
async def test_a_held_session_is_refused_until_its_flag_is_answered(
    route: Route,
    deployed: Deployment,
    ioc: SoftIOC,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session hold refuses every entry point ``session_held``; answering it lets writes on."""
    session = "contract-v1-session"
    monkeypatch.setenv(session_hold.HOLD_DIR_ENV_VAR, str(tmp_path / "holds"))
    monkeypatch.setenv(SESSION_ID_ENV, session)
    assert session_hold.open_flag(
        session,
        flag_id="contract-v1-flag",
        source="contract-v1",
        reason="an operator asked to hold",
        prompt_ref="contract-v1-prompt",
        prompt_excerpt="hold",
    )
    deployed.arm(route.target)
    connector = await _create(route, deployed)
    try:
        await _assert_every_entry_point_refused(connector, route, ioc, "session_held")

        released = session_hold.answer_flags(
            session, ["contract-v1-flag"], answer="continue", operator="contract-v1-operator"
        )
        assert released == ("contract-v1-flag",)
        value = _fresh_value(ioc, route.first)
        assert (await connector.write_channel(route.first, value)).outcome is WriteOutcome.CONFIRMED
        assert ioc.get(route.first) == pytest.approx(value)
    finally:
        await connector.disconnect()


@epics_only
async def test_a_run_launched_with_writes_held_off_is_refused_launch_pinned(
    route: Route, deployed: Deployment, ioc: SoftIOC, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The launch pin outranks a switch armed since: refused until a run launched writable."""
    deployed.arm(route.target)
    monkeypatch.setenv(LAUNCH_POSTURE_ENV_VAR, launch_posture_stamp(route.target, POSTURE_SANDBOX))
    pinned = await _create(route, deployed)
    try:
        await _assert_every_entry_point_refused(pinned, route, ioc, "launch_pinned")
    finally:
        await pinned.disconnect()

    monkeypatch.setenv(LAUNCH_POSTURE_ENV_VAR, launch_posture_stamp(route.target, POSTURE_WRITES))
    writable = await _create(route, deployed)
    try:
        value = _fresh_value(ioc, route.first)
        assert (await writable.write_channel(route.first, value)).outcome is WriteOutcome.CONFIRMED
        assert ioc.get(route.first) == pytest.approx(value)
    finally:
        await writable.disconnect()


@epics_only
async def test_a_channel_the_limits_database_marks_not_writable_is_refused(
    route: Route, deployed: Deployment, ioc: SoftIOC
) -> None:
    deployed.arm(route.target)
    connector = await _create(route, deployed)
    try:
        before = ioc.get(route.read_only)
        value = _fresh_value(ioc, route.read_only)

        with pytest.raises(ChannelLimitsViolationError) as violation:
            await connector.write_channel(route.read_only, value)
        assert violation.value.channel_address == route.read_only
        assert violation.value.attempted_value == value

        with pytest.raises(ChannelWriteBlockedError) as blocked:
            await connector.write_channel_checked(route.read_only, value)
        assert blocked.value.reason is RefusalReason.LIMITS

        results = await connector.write_multiple_channels(
            [(route.first, _fresh_value(ioc, route.first)), (route.read_only, value)]
        )
        assert [r.refusal_reason for r in results] == [
            RefusalReason.BATCH_REFUSED,
            RefusalReason.LIMITS,
        ]
        assert ioc.get(route.read_only) == pytest.approx(before)

        # The same value on a writable channel goes through: the flag refused it.
        assert (
            await connector.write_channel(route.second, value)
        ).outcome is WriteOutcome.CONFIRMED
        assert ioc.get(route.second) == pytest.approx(value)
    finally:
        await connector.disconnect()


@epics_only
async def test_a_step_past_max_step_is_refused_and_a_step_within_it_writes(
    route: Route, deployed: Deployment, ioc: SoftIOC
) -> None:
    """``max_step`` is measured from what the channel holds now, inside the min/max bounds."""
    deployed.arm(route.target)
    connector = await _create(route, deployed)
    try:
        held = ioc.get(route.stepped)
        small = round(held + MAX_STEP / 2, 3)
        large = round(held + MAX_STEP * 3, 3)
        assert abs(large) < STEP_BOUND

        with pytest.raises(ChannelLimitsViolationError) as violation:
            await connector.write_channel(route.stepped, large)
        assert violation.value.channel_address == route.stepped
        assert violation.value.attempted_value == large
        assert violation.value.max_step == MAX_STEP
        assert float(violation.value.current_value) == pytest.approx(held)

        with pytest.raises(ChannelWriteBlockedError) as blocked:
            await connector.write_channel_checked(route.stepped, large)
        assert blocked.value.reason is RefusalReason.LIMITS

        results = await connector.write_multiple_channels([(route.stepped, large)])
        assert [r.refusal_reason for r in results] == [RefusalReason.LIMITS]
        assert ioc.get(route.stepped) == pytest.approx(held)

        result = await connector.write_channel(route.stepped, small)
        assert result.outcome is WriteOutcome.CONFIRMED
        assert ioc.get(route.stepped) == pytest.approx(small)
    finally:
        await connector.disconnect()


# -- epics: the write verdict's other terms -------------------------------------


@epics_only
async def test_a_read_only_run_is_refused_with_the_switch_on(
    route: Route,
    deployed: Deployment,
    ioc: SoftIOC,
    read_ioc: SoftIOC,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``OSPREY_EXECUTION_MODE=readonly`` outranks every switch."""
    deployed.arm(route.target)
    monkeypatch.setenv(POSTURE_ENV_VAR, SANDBOX_MODE)
    connector = await _create(route, deployed)
    try:
        await _assert_every_entry_point_refused(connector, route, ioc, "readonly_run")
        _read_side_untouched(read_ioc)
    finally:
        await connector.disconnect()


@pytest.mark.parametrize("route", [ROUTES[2]], ids=["virtual_accelerator"], indirect=True)
async def test_a_target_the_deployment_does_not_resolve_is_refused_target_unknown(
    route: Route, deployed: Deployment, ioc: SoftIOC
) -> None:
    """A deployment that runs only the simulator names no ``live`` machine: a connector
    built for ``live`` never writes, even with ``live``'s switch on.

    The one route where a target in ``CONTROL_TARGETS`` does not resolve: ``epics``
    resolves every one of them, and a name outside them cannot be switched on.
    """
    deployed.arm(TARGET_LIVE)
    assert deployed.verdict(TARGET_LIVE).reason == "target_unknown"
    connector = await ConnectorFactory.create_control_system_connector(
        deployed.section, control_target=TARGET_LIVE
    )
    try:
        await _assert_every_entry_point_refused(connector, route, ioc, "target_unknown")
    finally:
        await connector.disconnect()


@epics_only
async def test_a_login_the_per_login_tier_map_marks_never_is_refused_with_the_switch_on(
    route: Route, ioc: SoftIOC, read_ioc: SoftIOC, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``control_system.login_tiers`` names the acting login ``never``: the section's own
    ``writes: allowed`` and the switch do not lend it a write."""
    with _deploy(
        route, ioc, read_ioc, tmp_path / "tiers", monkeypatch, login_tiers={LOGIN: "never"}
    ) as dep:
        dep.arm(route.target)
        connector = await _create(route, dep)
        try:
            await _assert_every_entry_point_refused(connector, route, ioc, "tier_never")
            _read_side_untouched(read_ioc)
        finally:
            await connector.disconnect()


@epics_only
async def test_a_connector_the_factory_builds_with_no_target_names_no_machine(
    route: Route, deployed: Deployment, ioc: SoftIOC, read_ioc: SoftIOC
) -> None:
    """Built without ``control_target``, the connector writes to no machine, armed or not."""
    deployed.arm(route.target)
    connector = await ConnectorFactory.create_control_system_connector(deployed.section)
    try:
        await _assert_every_entry_point_refused(connector, route, ioc, "target_unknown")
        _read_side_untouched(read_ioc)
    finally:
        await connector.disconnect()


@epics_only
async def test_exclusive_limits_refuse_a_channel_the_database_does_not_list(
    route: Route, ioc: SoftIOC, read_ioc: SoftIOC, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``limits_checking.mode: exclusive``: only a channel the limits file lists is written."""
    limits_checking = {
        "enabled": True,
        "mode": LIMITS_MODE_EXCLUSIVE,
        "database_path": LIMITS_FILE,
    }
    with _deploy(
        route, ioc, read_ioc, tmp_path / "exclusive", monkeypatch, limits_checking=limits_checking
    ) as dep:
        dep.arm(route.target)
        connector = await _create(route, dep)
        try:
            before = ioc.get(route.first)
            value = _fresh_value(ioc, route.first)

            with pytest.raises(ChannelLimitsViolationError) as violation:
                await connector.write_channel(route.first, value)
            assert violation.value.channel_address == route.first
            assert violation.value.attempted_value == value

            with pytest.raises(ChannelWriteBlockedError) as blocked:
                await connector.write_channel_checked(route.first, value)
            assert blocked.value.reason is RefusalReason.LIMITS

            results = await connector.write_multiple_channels([(route.first, value)])
            assert [r.refusal_reason for r in results] == [RefusalReason.LIMITS]
            assert ioc.get(route.first) == pytest.approx(before)

            # A channel the database lists is written.
            listed = _fresh_value(ioc, route.limited)
            result = await connector.write_channel(route.limited, listed)
            assert result.outcome is WriteOutcome.CONFIRMED
            assert ioc.get(route.limited) == pytest.approx(listed)
        finally:
            await connector.disconnect()


# -- the confirmation comparison ----------------------------------------------


async def test_confirmation_holds_the_documented_tolerance_of_one_part_per_million(
    route: Route, deployed: Deployment, ioc: SoftIOC
) -> None:
    """``values_match``: ``rel_tol=1e-6``, ``abs_tol=0`` and nothing configurable.

    The IOC clamps a put to :data:`DRIVE_LIMIT`. Half a unit past it (0.5 %) is a
    ``mismatch``; a ten-millionth past it is the value sent, ``confirmed``.
    """
    deployed.arm(route.target)
    connector = await _create(route, deployed)
    try:
        rounded = await connector.write_channel(route.second, DRIVE_LIMIT + 0.5)
        assert rounded.outcome is WriteOutcome.MISMATCH
        assert ioc.get(route.second) == pytest.approx(DRIVE_LIMIT)

        within = DRIVE_LIMIT * (1 + 1e-7)
        assert (await connector.write_channel(route.second, within)).outcome is (
            WriteOutcome.CONFIRMED
        )
        assert ioc.get(route.second) == DRIVE_LIMIT

        assert values_match(DRIVE_LIMIT + 0.5, DRIVE_LIMIT) is False
        assert values_match(within, DRIVE_LIMIT) is True
    finally:
        await connector.disconnect()
