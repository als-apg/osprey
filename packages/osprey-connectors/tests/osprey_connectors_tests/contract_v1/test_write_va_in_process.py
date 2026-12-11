"""Writes to the simulator served in process, built by type name with ``serving: in_process``.

Route 4 of the V1 write contract. The deployment is a render: ``config.yml``
beside the ``data/simulator/`` view a build writes (:mod:`.simulator_render`),
with ``control_system.connector.virtual_accelerator.serving: in_process``. The
factory builds the in-process simulator for it; writes are armed for the ``va``
machine as a person arms them (:mod:`.deployment`).

What V1 does, and what is pinned: armed, every entry point writes and confirms
the value the simulator now holds; with the switch off every entry point
refuses ``WRITES_DISABLED`` / ``switch_off`` and the simulator still holds what
it held; a value past its limits raises :class:`ChannelLimitsViolationError`
from ``write_channel``, :class:`ChannelWriteBlockedError` (``LIMITS``) from
``write_channel_checked`` and refuses the whole batch; an address the view does
not serve is refused ``CHANNEL_NOT_FOUND`` and a readback is refused by the
simulator (``CONTROL_SYSTEM_REFUSED``), both before anything is put.

What the simulator itself decides about a value it was sent is pinned too. A
value it refuses (an index its paired labelled readback has no label for) is
refused ``CONTROL_SYSTEM_REFUSED``, raises :class:`ChannelWriteBlockedError` from
``write_channel_checked``, refuses only its own write in a batch, and leaves the
simulator holding what it held. A value it takes but holds otherwise (a setpoint
an interlock gates to zero) is a ``MISMATCH`` carrying what it holds, and raises
:class:`ChannelWriteFailedError` from ``write_channel_checked``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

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
from .simulator_render import (
    READBACK,
    READBACK_VALUE,
    SETPOINTS,
    channel,
    in_process_section,
    write_view,
)

TARGET = "va"
FIRST, SECOND, LIMITED = SETPOINTS
LIMIT = 10.0

#: A mode written by index, whose readback states it by label: index 5 has none.
MODE = "CV1:MAG:MODE:SP"
MODE_STATE = "CV1:MAG:MODE"
MODE_LABELS = ("OFF", "ON")
#: A setpoint an interlock gates: while ``INTERLOCK`` reads ``TRIPPED`` it holds zero.
GATED = "CV1:MAG:GATED:SP"
GATED_NOMINAL = 2.5
INTERLOCK = "CV1:ILK:STATE"

VERDICT_CHANNELS = (
    channel(MODE, role="setpoint", value_type="int", pair=MODE_STATE),
    channel(MODE_STATE, role="readback", value_type="enum", options=MODE_LABELS),
    channel(GATED, role="setpoint", unit="A"),
    channel(INTERLOCK, role="setpoint", value_type="enum", options=("OK", "TRIPPED")),
)
VERDICT_SEEDS = {
    MODE: {"nominal": 0},
    MODE_STATE: {"nominal": "OFF"},
    GATED: {"nominal": GATED_NOMINAL, "gate": {"inputs": {INTERLOCK: "TRIPPED"}, "gated": 0.0}},
    INTERLOCK: {"nominal": "TRIPPED"},
}


@pytest.fixture
def deployed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Deployment]:
    """A render serving the view in process, every switch off, a limits entry on ``LIMITED``."""
    root = tmp_path / "render"
    write_view(root, channels=VERDICT_CHANNELS, seeds=VERDICT_SEEDS)
    register_builtin_connectors()
    with deployment(
        root,
        monkeypatch,
        in_process_section(),
        record_target=TARGET,
        limits={LIMITED: {"writable": True, "min_value": -LIMIT, "max_value": LIMIT}},
        extra={"project_root": str(root)},
    ) as dep:
        yield dep


async def _create(dep: Deployment) -> ControlSystemConnector:
    return await ConnectorFactory.create_control_system_connector(
        dep.section, control_target=TARGET
    )


async def _held(connector: ControlSystemConnector, address: str) -> float:
    return float((await connector.read_channel(address)).value)


async def test_the_factory_builds_the_in_process_simulator_for_the_section(
    deployed: Deployment,
) -> None:
    connector = await _create(deployed)
    try:
        assert connector.transport == "in_process"
        assert await _held(connector, FIRST) == pytest.approx(SETPOINTS[FIRST])
        assert await _held(connector, READBACK) == pytest.approx(READBACK_VALUE)
    finally:
        await connector.disconnect()


async def test_write_channel_confirms_the_value_the_simulator_now_holds(
    deployed: Deployment,
) -> None:
    deployed.arm(TARGET)
    connector = await _create(deployed)
    try:
        assert await _held(connector, FIRST) == pytest.approx(SETPOINTS[FIRST])

        result = await connector.write_channel(FIRST, 4.5)

        assert result.outcome is WriteOutcome.CONFIRMED
        assert result.value_written == 4.5
        assert result.observed_value == pytest.approx(4.5)
        assert await _held(connector, FIRST) == pytest.approx(4.5)
    finally:
        await connector.disconnect()


async def test_write_channel_checked_returns_the_confirmed_result(deployed: Deployment) -> None:
    deployed.arm(TARGET)
    connector = await _create(deployed)
    try:
        result = await connector.write_channel_checked(SECOND, -6.25)

        assert result.outcome is WriteOutcome.CONFIRMED
        assert await _held(connector, SECOND) == pytest.approx(-6.25)
    finally:
        await connector.disconnect()


async def test_write_multiple_channels_writes_and_confirms_every_channel(
    deployed: Deployment,
) -> None:
    deployed.arm(TARGET)
    connector = await _create(deployed)
    try:
        results = await connector.write_multiple_channels([(FIRST, 7.0), (SECOND, 8.0)])

        assert [r.outcome for r in results] == [WriteOutcome.CONFIRMED, WriteOutcome.CONFIRMED]
        assert await _held(connector, FIRST) == pytest.approx(7.0)
        assert await _held(connector, SECOND) == pytest.approx(8.0)
    finally:
        await connector.disconnect()


async def test_with_the_switch_off_every_entry_point_refuses_and_nothing_is_written(
    deployed: Deployment,
) -> None:
    connector = await _create(deployed)
    try:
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

        assert await _held(connector, FIRST) == pytest.approx(SETPOINTS[FIRST])
        assert await _held(connector, SECOND) == pytest.approx(SETPOINTS[SECOND])
    finally:
        await connector.disconnect()


async def test_a_switch_turned_off_mid_session_refuses_the_next_write(deployed: Deployment) -> None:
    """The switch is read on every write: a stop lands on a connector already running."""
    deployed.arm(TARGET)
    connector = await _create(deployed)
    try:
        assert (await connector.write_channel(FIRST, 4.5)).outcome is WriteOutcome.CONFIRMED
        deployed.disarm(TARGET)

        result = await connector.write_channel(FIRST, 9.5)

        assert result.outcome is WriteOutcome.REFUSED
        assert result.verdict_reason == "switch_off"
        assert await _held(connector, FIRST) == pytest.approx(4.5)
    finally:
        await connector.disconnect()


async def test_a_value_past_its_limits_is_refused_at_every_entry_point(
    deployed: Deployment,
) -> None:
    deployed.arm(TARGET)
    connector = await _create(deployed)
    try:
        with pytest.raises(ChannelLimitsViolationError) as violation:
            await connector.write_channel(LIMITED, -LIMIT - 1.0)
        assert violation.value.channel_address == LIMITED
        assert violation.value.attempted_value == -LIMIT - 1.0
        assert violation.value.violation_type == "MIN_EXCEEDED"
        assert (violation.value.min_value, violation.value.max_value) == (-LIMIT, LIMIT)

        with pytest.raises(ChannelWriteBlockedError) as blocked:
            await connector.write_channel_checked(LIMITED, LIMIT + 1.0)
        assert blocked.value.reason is RefusalReason.LIMITS

        results = await connector.write_multiple_channels([(FIRST, 4.5), (LIMITED, LIMIT + 1.0)])
        assert [r.refusal_reason for r in results] == [
            RefusalReason.BATCH_REFUSED,
            RefusalReason.LIMITS,
        ]

        assert await _held(connector, LIMITED) == pytest.approx(SETPOINTS[LIMITED])
        assert await _held(connector, FIRST) == pytest.approx(SETPOINTS[FIRST])
    finally:
        await connector.disconnect()


async def test_an_address_outside_the_view_and_a_readback_are_refused_unsent(
    deployed: Deployment,
) -> None:
    deployed.arm(TARGET)
    connector = await _create(deployed)
    try:
        unknown = await connector.write_channel("CV1:NOT:A:CHANNEL", 1.0)
        assert unknown.outcome is WriteOutcome.REFUSED
        assert unknown.refusal_reason is RefusalReason.CHANNEL_NOT_FOUND

        readback = await connector.write_channel(READBACK, 1.0)
        assert readback.outcome is WriteOutcome.REFUSED
        assert readback.refusal_reason is RefusalReason.CONTROL_SYSTEM_REFUSED
        assert await _held(connector, READBACK) == pytest.approx(READBACK_VALUE)
    finally:
        await connector.disconnect()


async def test_a_value_the_simulator_refuses_is_refused_and_nothing_is_held(
    deployed: Deployment,
) -> None:
    deployed.arm(TARGET)
    connector = await _create(deployed)
    try:
        result = await connector.write_channel(MODE, 5)
        assert result.outcome is WriteOutcome.REFUSED
        assert result.refusal_reason is RefusalReason.CONTROL_SYSTEM_REFUSED
        assert result.value_written == 5

        with pytest.raises(ChannelWriteBlockedError) as blocked:
            await connector.write_channel_checked(MODE, 5)
        assert blocked.value.reason is RefusalReason.CONTROL_SYSTEM_REFUSED

        results = await connector.write_multiple_channels([(FIRST, 7.0), (MODE, 5)])
        assert [r.outcome for r in results] == [WriteOutcome.CONFIRMED, WriteOutcome.REFUSED]
        assert results[1].refusal_reason is RefusalReason.CONTROL_SYSTEM_REFUSED
        assert await _held(connector, FIRST) == pytest.approx(7.0)

        assert await _held(connector, MODE) == 0
        assert (await connector.read_channel(MODE_STATE)).metadata.enum_label == "OFF"
        # The channel takes a value it has a label for: the refusal was the value's.
        assert (await connector.write_channel(MODE, 1)).outcome is WriteOutcome.CONFIRMED
        assert (await connector.read_channel(MODE_STATE)).metadata.enum_label == "ON"
    finally:
        await connector.disconnect()


async def test_a_value_the_simulator_holds_otherwise_is_a_mismatch(deployed: Deployment) -> None:
    deployed.arm(TARGET)
    connector = await _create(deployed)
    try:
        result = await connector.write_channel(GATED, 4.5)
        assert result.outcome is WriteOutcome.MISMATCH
        assert result.value_written == 4.5
        assert result.observed_value == pytest.approx(0.0)
        assert await _held(connector, GATED) == pytest.approx(0.0)

        with pytest.raises(ChannelWriteFailedError):
            await connector.write_channel_checked(GATED, 4.5)

        results = await connector.write_multiple_channels([(FIRST, 7.0), (GATED, 4.5)])
        assert [r.outcome for r in results] == [WriteOutcome.CONFIRMED, WriteOutcome.MISMATCH]
        assert results[1].observed_value == pytest.approx(0.0)
    finally:
        await connector.disconnect()
