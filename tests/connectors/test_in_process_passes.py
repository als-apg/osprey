"""The in-process simulator tells its subscriptions by the container's passes.

The cases drive the connector's passes by hand on a fake clock the composite
is built with: the pass task is stopped after connect, and each case moves
the clock and runs the passes due. A ``fast`` channel is told at every fast
period, its value repeated or not; an ``event`` channel at the timed pass of
the step that moved it; and a write tells the written channel at once.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import osprey_connectors.simulation.composite as composite_module
from osprey_connectors.control_system._base import ChannelValue, WriteOutcome
from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config
from tests.facility._injection_fixture import (
    COUNTERS,
    CURRENT_FAST,
    OFFSETS,
    REQUEST,
    injection_view,
)
from tests.facility.served_tree import in_process_config

T0 = 1_760_000_000.0
FAST_S = 0.1


class _Clock:
    def __init__(self) -> None:
        self.t_s = T0

    def __call__(self) -> float:
        return self.t_s


@pytest.fixture(autouse=True)
def _armed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arm_switch(monkeypatch, tmp_path / "armed-data")
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    real = composite_module.Composite

    def built(*args, **kwargs):
        kwargs.setdefault("clock", fake)
        return real(*args, **kwargs)

    monkeypatch.setattr(composite_module, "Composite", built)
    return fake


async def _connected(tmp_path: Path) -> VAInProcessConnector:
    view = injection_view(tmp_path / "tree")
    (view.parent.parent / "config.yml").write_text(
        f"simulation:\n  tick_s: 600\n  fast_tick_s: {FAST_S}\n", "utf-8"
    )
    connector = VAInProcessConnector()
    await connector.connect(in_process_config(view, response_delay_ms=0, evolve=True))
    task = connector._tick_task
    assert task is not None
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return connector


async def _subscribed(connector: VAInProcessConnector, address: str) -> list[float]:
    told: list[float] = []

    def on_value(reading: ChannelValue) -> None:
        told.append(float(reading.value))

    await connector.subscribe(address, on_value)
    told.clear()
    return told


async def test_a_fast_channel_is_told_at_every_fast_period_at_a_repeated_value(
    tmp_path: Path, clock: _Clock
) -> None:
    connector = await _connected(tmp_path)
    try:
        told = await _subscribed(connector, CURRENT_FAST)
        for period in range(1, 4):
            clock.t_s = T0 + period * FAST_S + 1e-6
            await connector._run_passes()
        assert len(told) == 3
        assert len(set(told)) == 1
        # Between two fast periods nothing is told.
        clock.t_s += FAST_S / 2
        await connector._run_passes()
        assert len(told) == 3
    finally:
        await connector.disconnect()


async def test_an_event_channel_is_told_at_the_pass_of_its_step(
    tmp_path: Path, clock: _Clock
) -> None:
    connector = await _connected(tmp_path)
    try:
        counted = await _subscribed(connector, COUNTERS[0])
        assert (await connector.write_channel(REQUEST, 1.0)).outcome is WriteOutcome.CONFIRMED
        clock.t_s = T0 + OFFSETS[COUNTERS[0]] / 2
        await connector._run_passes()
        assert counted == []
        clock.t_s = T0 + OFFSETS[COUNTERS[0]] + 1e-3
        await connector._run_passes()
        assert counted == [1.0]
        # The next pass tells it nothing: the step was told once.
        clock.t_s += FAST_S
        await connector._run_passes()
        assert counted == [1.0]
    finally:
        await connector.disconnect()


@pytest.mark.usefixtures("clock")
async def test_a_write_tells_the_written_channel_at_once(tmp_path: Path) -> None:
    connector = await _connected(tmp_path)
    try:
        told = await _subscribed(connector, REQUEST)
        assert (await connector.write_channel(REQUEST, 1.0)).outcome is WriteOutcome.CONFIRMED
        assert told == [1.0]
        # A second write of the same value is told too: a written channel always is.
        assert (await connector.write_channel(REQUEST, 1.0)).outcome is WriteOutcome.CONFIRMED
        assert told == [1.0, 1.0]
    finally:
        await connector.disconnect()
