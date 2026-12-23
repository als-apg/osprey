"""Writes through a facility's own connector: a subclass of the public ``ControlSystemConnector``.

Routes 7 and 8 of the V1 write contract. :class:`~.facility.FacilityConnector` is what a
facility writes: the public abstract methods and nothing else. The base class
wraps its ``write_channel`` in the write verdict, and its batch is the base
class's own ``write_multiple_channels``.

* **Route 7**, built by the factory: as a dotted type
  (``type: "<module>.<Class>"``) and as a name registered with
  :meth:`ConnectorFactory.register_control_system`. Armed, every entry point
  writes; switch off, or a login whose tier is ``never`` with its switch on,
  every entry point refuses and nothing reaches the connector's own
  ``write_channel``.
* **Route 8**, constructed directly: an instance nobody built through the
  factory names no machine, so in V1 its writes are **always** refused, armed
  or not: ``tier_never`` while the tier is ``never`` (the tier is asked before
  the machine), ``target_unknown`` once the tier and the switch are both on.
  ``write_channel`` returns the refusal, ``write_channel_checked`` raises
  :class:`ChannelWriteBlockedError`, a batch refuses every row.

A write the connector reports as ``mismatch``, ``unconfirmed`` or ``failed`` is
raised by ``write_channel_checked`` as :class:`ChannelWriteFailedError`, and an
explicit ``confirm`` reaches every write of a batch unchanged. Past its checks,
a batch asks again before each send: a stop that lands while it is being sent
refuses every write not yet sent (``switch_off``); a channel the connector
cannot reach (:class:`ChannelUnreachableError`) comes back ``unconfirmed``, not
raised, and the others keep their results.

A custom connector has no limits validator in V1 (only the built-ins load
one at ``connect()``), so the batch's fail-closed limits check is pinned on
DOOCS/TANGO (:mod:`.test_write_doocs_tango`).
"""

from __future__ import annotations

import contextlib
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors import control_context, posture_store
from osprey_connectors.control_system import (
    ChannelWriteResult,
    WriteOutcome,
    raise_for_write_result,
)
from osprey_connectors.errors import (
    ChannelUnreachableError,
    ChannelWriteBlockedError,
    ChannelWriteFailedError,
    RefusalReason,
)
from osprey_connectors.factory import ConnectorFactory

from .deployment import LOGIN, Deployment, deployment
from .facility import CLAMP, CLAMPED, FIRST, SECOND, FacilityConnector

#: The name the registered route registers the connector under; unique to this package.
REGISTERED = "contract_v1_facility_connector"


DOTTED = f"{FacilityConnector.__module__}.{FacilityConnector.__qualname__}"


def _section(connector_type: str, writes: str = "allowed") -> dict[str, Any]:
    return {
        "type": connector_type,
        "writes": writes,
        "connector": {connector_type: {"endpoint": "facility.example:1234"}},
    }


@pytest.fixture
def dotted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Deployment]:
    """A deployment whose control system is the facility connector, named by dotted path."""
    with deployment(tmp_path / "deployment", monkeypatch, _section(DOTTED)) as dep:
        yield dep


@pytest.fixture
def registered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Deployment]:
    """A deployment whose control system is the facility connector, registered by name.

    V1 has no public way to unregister a type: the registration stays for the
    process, under a name nothing else uses, and registering it again is a no-op.
    """
    ConnectorFactory.register_control_system(REGISTERED, FacilityConnector)
    with deployment(tmp_path / "deployment", monkeypatch, _section(REGISTERED)) as dep:
        yield dep


@contextlib.contextmanager
def _built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[FacilityConnector]
) -> Iterator[tuple[Deployment, Callable[[], Awaitable[Any]]]]:
    """A deployment naming *cls* by dotted path, and the factory call that builds it for ``live``."""
    dotted_type = f"{cls.__module__}.{cls.__qualname__}"
    with deployment(tmp_path / "deployment", monkeypatch, _section(dotted_type)) as dep:

        async def create() -> Any:
            connector = await ConnectorFactory.create_control_system_connector(
                dep.section, control_target="live"
            )
            assert isinstance(connector, cls)
            return connector

        yield dep, create


async def _create(dep: Deployment) -> FacilityConnector:
    connector = await ConnectorFactory.create_control_system_connector(
        dep.section, control_target="live"
    )
    assert isinstance(connector, FacilityConnector)
    return connector


# -- route 7: built by the factory ------------------------------------------------


async def test_a_dotted_type_builds_the_class_and_connects_it_with_its_block(
    dotted: Deployment,
) -> None:
    connector = await _create(dotted)

    assert connector.connected_with == dotted.section["connector"][DOTTED]


async def test_dotted_type_armed_every_entry_point_writes(dotted: Deployment) -> None:
    dotted.arm("live")
    connector = await _create(dotted)

    result = await connector.write_channel(FIRST, 4.5)
    assert result.outcome is WriteOutcome.CONFIRMED
    assert connector.held[FIRST] == 4.5

    checked = await connector.write_channel_checked(SECOND, 6.5)
    assert checked.outcome is WriteOutcome.CONFIRMED
    assert connector.held[SECOND] == 6.5

    results = await connector.write_multiple_channels([(FIRST, 7.0), (SECOND, 8.0)])
    assert [r.outcome for r in results] == [WriteOutcome.CONFIRMED, WriteOutcome.CONFIRMED]
    assert connector.held == {FIRST: 7.0, SECOND: 8.0, CLAMPED: 0.0}
    assert [(address, value) for address, value, _ in connector.puts] == [
        (FIRST, 4.5),
        (SECOND, 6.5),
        (FIRST, 7.0),
        (SECOND, 8.0),
    ]


async def test_dotted_type_switch_off_every_entry_point_refuses_and_nothing_is_put(
    dotted: Deployment,
) -> None:
    connector = await _create(dotted)

    result = await connector.write_channel(FIRST, 4.5)
    assert result.outcome is WriteOutcome.REFUSED
    assert result.refusal_reason is RefusalReason.WRITES_DISABLED
    assert result.verdict_reason == "switch_off"

    with pytest.raises(ChannelWriteBlockedError) as raised:
        await connector.write_channel_checked(FIRST, 4.5)
    assert raised.value.reason is RefusalReason.WRITES_DISABLED
    assert raised.value.verdict_reason == "switch_off"

    results = await connector.write_multiple_channels([(FIRST, 4.5), (SECOND, 5.5)])
    assert [r.outcome for r in results] == [WriteOutcome.REFUSED, WriteOutcome.REFUSED]
    assert {r.verdict_reason for r in results} == {"switch_off"}

    assert connector.puts == []
    assert connector.held[FIRST] == 1.0


async def test_registered_type_build_then_connect_armed_every_entry_point_writes(
    registered: Deployment,
) -> None:
    registered.arm("live")
    connector, type_config = ConnectorFactory.build_control_system_connector(
        registered.section, control_target="live"
    )
    assert isinstance(connector, FacilityConnector)
    assert type_config == registered.section["connector"][REGISTERED]
    await connector.connect(type_config)
    assert connector.connected_with == type_config

    assert (await connector.write_channel(FIRST, 4.5)).outcome is WriteOutcome.CONFIRMED
    assert (await connector.write_channel_checked(SECOND, 6.5)).outcome is WriteOutcome.CONFIRMED
    results = await connector.write_multiple_channels([(FIRST, 7.0), (SECOND, 8.0)])
    assert [r.outcome for r in results] == [WriteOutcome.CONFIRMED, WriteOutcome.CONFIRMED]
    assert connector.held == {FIRST: 7.0, SECOND: 8.0, CLAMPED: 0.0}


async def test_registered_type_switch_off_refuses_and_nothing_is_put(
    registered: Deployment,
) -> None:
    connector = await _create(registered)

    assert (await connector.write_channel(FIRST, 4.5)).verdict_reason == "switch_off"
    with pytest.raises(ChannelWriteBlockedError):
        await connector.write_channel_checked(FIRST, 4.5)
    rows = await connector.write_multiple_channels([(FIRST, 4.5)])
    assert rows[0].outcome is WriteOutcome.REFUSED
    assert connector.puts == []


async def test_a_mismatch_the_connector_reports_is_raised_as_failed(dotted: Deployment) -> None:
    dotted.arm("live")
    connector = await _create(dotted)

    result = await connector.write_channel(CLAMPED, CLAMP + 1.0)
    assert result.outcome is WriteOutcome.MISMATCH
    with pytest.raises(ChannelWriteFailedError) as raised:
        raise_for_write_result(result)
    assert raised.value.outcome is WriteOutcome.MISMATCH

    with pytest.raises(ChannelWriteFailedError) as checked:
        await connector.write_channel_checked(CLAMPED, CLAMP + 2.0)
    assert checked.value.reason == "MISMATCH"
    assert (checked.value.value_written, checked.value.observed_value) == (CLAMP + 2.0, CLAMP)


async def test_an_explicit_confirm_reaches_every_write_of_a_batch(dotted: Deployment) -> None:
    dotted.arm("live")
    connector = await _create(dotted)

    results = await connector.write_multiple_channels([(FIRST, 4.5), (SECOND, 5.5)], confirm=False)

    assert [r.outcome for r in results] == [WriteOutcome.UNREQUESTED, WriteOutcome.UNREQUESTED]
    assert connector.puts == [(FIRST, 4.5, False), (SECOND, 5.5, False)]


async def test_a_batch_that_names_a_channel_twice_is_refused_whole(dotted: Deployment) -> None:
    dotted.arm("live")
    connector = await _create(dotted)

    results = await connector.write_multiple_channels([(FIRST, 4.5), (FIRST, 5.5)])

    assert [r.refusal_reason for r in results] == [
        RefusalReason.VALIDATION_ERROR,
        RefusalReason.VALIDATION_ERROR,
    ]
    assert connector.puts == []


async def test_the_owner_a_queued_plan_binds_writes_under_their_own_switch_only(
    dotted: Deployment,
) -> None:
    """The bound owner is the login whose switch governs; another login's is never lent."""
    dotted.arm("live")
    connector = await _create(dotted)

    with posture_store.bind_owner({posture_store.RESERVED_OWNER_KWARG: LOGIN}) as kwargs:
        assert kwargs == {}
        assert (await connector.write_channel(FIRST, 4.5)).outcome is WriteOutcome.CONFIRMED
    with posture_store.bind_owner({posture_store.RESERVED_OWNER_KWARG: "someone-else"}):
        refused = await connector.write_channel(SECOND, 5.5)

    assert refused.outcome is WriteOutcome.REFUSED
    assert refused.verdict_reason == "owner_foreign"
    assert connector.puts == [(FIRST, 4.5, None)]


# -- route 8: constructed directly -------------------------------------------------


@pytest.fixture
def never(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Deployment]:
    """A deployment whose login's tier is ``never``."""
    with deployment(tmp_path / "deployment", monkeypatch, _section(DOTTED, writes="never")) as dep:
        yield dep


async def _assert_refused_unput(connector: FacilityConnector, verdict_reason: str) -> None:
    result = await connector.write_channel(FIRST, 4.5)
    assert result.outcome is WriteOutcome.REFUSED
    assert result.refusal_reason is RefusalReason.WRITES_DISABLED
    assert result.verdict_reason == verdict_reason

    with pytest.raises(ChannelWriteBlockedError) as raised:
        await connector.write_channel_checked(FIRST, 4.5)
    assert raised.value.reason is RefusalReason.WRITES_DISABLED
    assert raised.value.verdict_reason == verdict_reason

    results = await connector.write_multiple_channels([(FIRST, 4.5), (SECOND, 5.5)])
    assert [r.outcome for r in results] == [WriteOutcome.REFUSED, WriteOutcome.REFUSED]
    assert {r.verdict_reason for r in results} == {verdict_reason}

    assert connector.puts == []
    assert connector.held[FIRST] == 1.0


async def test_built_by_the_factory_a_never_tier_refuses_every_write_with_the_switch_on(
    never: Deployment,
) -> None:
    """The login's tier outranks its switch on a connector that names its machine."""
    never.arm("live")
    connector = await _create(never)

    await _assert_refused_unput(connector, "tier_never")


async def test_constructed_directly_under_a_never_tier_every_write_is_refused(
    never: Deployment,
) -> None:
    never.arm("live")
    connector = FacilityConnector()
    await connector.connect({})

    await _assert_refused_unput(connector, "tier_never")


async def test_constructed_directly_names_no_machine_so_armed_it_is_still_refused(
    dotted: Deployment,
) -> None:
    """V1: only the factory stamps the machine a connector writes to."""
    dotted.arm("live")
    assert dotted.verdict("live").allowed
    connector = FacilityConnector()
    await connector.connect({})

    await _assert_refused_unput(connector, "target_unknown")

    built = await _create(dotted)
    assert (await built.write_channel(FIRST, 4.5)).outcome is WriteOutcome.CONFIRMED


# -- what write_channel_checked raises on --------------------------------------------


class ReportsOutcome(FacilityConnector):
    """A facility connector whose control system answers :data:`FIRST` ``unconfirmed``
    (no read-back came) and :data:`SECOND` ``failed`` (the put was rejected)."""

    async def write_channel(
        self,
        channel_address: str,
        value: Any,
        timeout: float | None = None,
        confirm: bool | None = None,
    ) -> ChannelWriteResult:
        self.puts.append((channel_address, value, confirm))
        self.timeouts.append(timeout)
        outcome = WriteOutcome.UNCONFIRMED if channel_address == FIRST else WriteOutcome.FAILED
        return ChannelWriteResult(channel_address, value, outcome, error_message="no read-back")


@pytest.mark.parametrize(
    ("channel", "outcome"),
    [(FIRST, WriteOutcome.UNCONFIRMED), (SECOND, WriteOutcome.FAILED)],
    ids=["unconfirmed", "failed"],
)
async def test_write_channel_checked_raises_failed_on_a_write_that_did_not_come_back_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, channel: str, outcome: WriteOutcome
) -> None:
    """``write_channel`` reports the outcome; ``write_channel_checked`` will not proceed on it."""
    with _built(tmp_path, monkeypatch, ReportsOutcome) as (dep, create):
        dep.arm("live")
        connector = await create()

        assert (await connector.write_channel(channel, 4.5)).outcome is outcome
        with pytest.raises(ChannelWriteFailedError) as raised:
            await connector.write_channel_checked(channel, 5.5)

        assert raised.value.outcome is outcome
        assert raised.value.reason == outcome.upper()
        assert raised.value.channel_address == channel
        assert raised.value.value_written == 5.5
        assert [put[:2] for put in connector.puts] == [(channel, 4.5), (channel, 5.5)]


# -- a batch past its checks ---------------------------------------------------------


class StopsAfterFirst(FacilityConnector):
    """The person presses stop while the batch's first put is on the wire."""

    async def write_channel(
        self,
        channel_address: str,
        value: Any,
        timeout: float | None = None,
        confirm: bool | None = None,
    ) -> ChannelWriteResult:
        self.puts.append((channel_address, value, confirm))
        self.timeouts.append(timeout)
        self.held[channel_address] = value
        control_context.set_switch(["live"], "off")
        control_context.invalidate_cache()
        return ChannelWriteResult(
            channel_address, value, WriteOutcome.CONFIRMED, observed_value=value
        )


class UnreachableSecond(FacilityConnector):
    """A facility connector whose :data:`SECOND` channel does not answer."""

    async def write_channel(
        self,
        channel_address: str,
        value: Any,
        timeout: float | None = None,
        confirm: bool | None = None,
    ) -> ChannelWriteResult:
        if channel_address == SECOND:
            raise ChannelUnreachableError(channel_address)
        return await FacilityConnector.write_channel(self, channel_address, value, timeout, confirm)


async def test_a_stop_during_a_batch_refuses_the_writes_not_yet_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _built(tmp_path, monkeypatch, StopsAfterFirst) as (dep, create):
        dep.arm("live")
        connector = await create()

        results = await connector.write_multiple_channels([(FIRST, 4.5), (SECOND, 5.5)])

        assert [r.outcome for r in results] == [WriteOutcome.CONFIRMED, WriteOutcome.REFUSED]
        assert results[1].refusal_reason is RefusalReason.WRITES_DISABLED
        assert results[1].verdict_reason == "switch_off"
        assert [put[0] for put in connector.puts] == [FIRST]
        assert connector.held[SECOND] == 2.0


async def test_a_channel_a_batch_cannot_reach_is_unconfirmed_and_the_rest_are_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The batch is not raised and not recalled: the others keep their results."""
    with _built(tmp_path, monkeypatch, UnreachableSecond) as (dep, create):
        dep.arm("live")
        connector = await create()

        results = await connector.write_multiple_channels(
            [(FIRST, 4.5), (SECOND, 5.5), (CLAMPED, 3.0)]
        )

        assert [r.channel_address for r in results] == [FIRST, SECOND, CLAMPED]
        assert [r.outcome for r in results] == [
            WriteOutcome.CONFIRMED,
            WriteOutcome.UNCONFIRMED,
            WriteOutcome.CONFIRMED,
        ]
        assert results[1].value_written == 5.5
        assert connector.held == {FIRST: 4.5, SECOND: 2.0, CLAMPED: 3.0}
