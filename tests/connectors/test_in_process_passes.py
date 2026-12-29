"""The in-process simulator tells its subscriptions by the container's passes.

The cases drive the connector's passes by hand on a fake clock the composite
is built with: the pass task is stopped after connect, and each case moves
the clock and runs the passes due. A ``fast`` channel is told at every fast
period, its value repeated or not; an ``event`` channel at the timed pass of
the step that moved it; and a write tells the written channel at once.
"""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

import osprey_connectors.control_system._va_in_process_connector as connector_module
import osprey_connectors.simulation.composite as composite_module
from osprey_connectors.control_system._base import ChannelValue, WriteOutcome
from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config
from tests.facility._injection_fixture import (
    COUNTERS,
    CURRENT_FAST,
    OFFSETS,
    PARAMETERS,
    REQUEST,
    injection_view,
)
from tests.facility.served_tree import in_process_config

T0 = 1_760_000_000.0
FAST_S = 0.1
TICK_S = 600


class _Clock:
    def __init__(self, t_s: float = T0) -> None:
        self.t_s = t_s

    def __call__(self) -> float:
        return self.t_s


@pytest.fixture(autouse=True)
def _armed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arm_switch(monkeypatch, tmp_path / "armed-data")
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)


def _composite_clock(monkeypatch: pytest.MonkeyPatch, fake: _Clock) -> None:
    """Build every composite on ``fake``, the wall clock it reads."""
    real = composite_module.Composite

    def built(*args, **kwargs):
        kwargs.setdefault("clock", fake)
        return real(*args, **kwargs)

    monkeypatch.setattr(composite_module, "Composite", built)


def _pass_clock(monkeypatch: pytest.MonkeyPatch, fake: _Clock) -> None:
    """Have the connector's passes fall due on ``fake``, the monotonic clock it reads."""
    monkeypatch.setattr(connector_module, "time", SimpleNamespace(monotonic=fake), raising=False)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """One fake clock, read as the composite's wall clock and as the passes' monotonic one."""
    fake = _Clock()
    _composite_clock(monkeypatch, fake)
    _pass_clock(monkeypatch, fake)
    return fake


async def _connected(
    tmp_path: Path, *, tick_s: float = TICK_S, evolve: bool = True
) -> VAInProcessConnector:
    view = injection_view(tmp_path / "tree")
    (view.parent.parent / "config.yml").write_text(
        f"simulation:\n  tick_s: {tick_s}\n  fast_tick_s: {FAST_S}\n", "utf-8"
    )
    connector = VAInProcessConnector()
    settings = {"evolve": True} if evolve else {}
    await connector.connect(in_process_config(view, response_delay_ms=0, **settings))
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


async def test_a_fast_channel_is_told_at_every_fast_period_when_the_composite_does_not_evolve(
    tmp_path: Path, clock: _Clock
) -> None:
    """The default in process: no time-driven model runs, a fast channel is told all the same.

    The container posts a ``fast`` channel at every fast period, at a repeated
    value too; so does the in-process simulator that does not evolve.
    """
    connector = await _connected(tmp_path, evolve=False)
    try:
        told = await _subscribed(connector, CURRENT_FAST)
        counted = await _subscribed(connector, COUNTERS[0])
        for period in range(1, 4):
            clock.t_s = T0 + period * FAST_S + 1e-6
            await connector._run_passes()
        assert len(told) == 3
        assert len(set(told)) == 1
        assert counted == []
    finally:
        await connector.disconnect()


@pytest.mark.usefixtures("clock")
async def test_a_view_with_no_fast_channel_wakes_for_no_timed_pass_unless_it_evolves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Event channels alone are told nothing by a timed pass when no model runs in time."""
    real = connector_module.PassRoster

    class _NoFast:
        @staticmethod
        def of(*args, **kwargs):
            return dataclasses.replace(real.of(*args, **kwargs), fast=frozenset())

    monkeypatch.setattr(connector_module, "PassRoster", _NoFast)
    connector = await _connected(tmp_path, evolve=False)
    try:
        assert connector._roster is not None and connector._roster.event
        # The next pass due is the periodic one, a tick away: no fast-period wake.
        assert connector._wait_s() == pytest.approx(TICK_S)
    finally:
        await connector.disconnect()

    evolving = await _connected(tmp_path / "again", evolve=True)
    try:
        assert evolving._wait_s() == pytest.approx(FAST_S)
    finally:
        await evolving.disconnect()


async def test_a_periodic_pass_still_falls_due_after_the_wall_clock_steps_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The passes run on a monotonic clock: a wall clock set back an hour stops none."""
    wall, steady = _Clock(), _Clock(t_s=100.0)
    _composite_clock(monkeypatch, wall)
    _pass_clock(monkeypatch, steady)
    connector = await _connected(tmp_path, tick_s=0.25)
    periodic: list[float] = []
    run = connector._periodic_pass

    async def counted() -> None:
        periodic.append(steady.t_s)
        await run()

    monkeypatch.setattr(connector, "_periodic_pass", counted)
    try:
        wall.t_s -= 3600.0
        steady.t_s += 0.25 + 1e-6
        await connector._run_passes()
        assert periodic == [steady.t_s]
        steady.t_s += 0.25 + 1e-6
        await connector._run_passes()
        assert len(periodic) == 2
    finally:
        await connector.disconnect()


@pytest.mark.usefixtures("clock")
async def test_a_subscriber_is_never_left_with_a_value_an_earlier_pass_read(
    tmp_path: Path,
) -> None:
    """A pass whose delivery a callback paused does not hand on what a later pass replaced.

    The first subscriber's callback holds the write pass of ``1.0`` until a
    second write of ``2.0`` has told both subscribers; the paused pass then
    resumes, and the second subscriber keeps ``2.0``.
    """
    connector = await _connected(tmp_path)
    release = asyncio.Event()
    paused = asyncio.Event()
    try:

        async def holding(reading: ChannelValue) -> None:
            if float(reading.value) == 1.0:
                paused.set()
                await release.wait()

        await connector.subscribe(REQUEST, holding)
        told = await _subscribed(connector, REQUEST)
        first = asyncio.create_task(connector.write_channel(REQUEST, 1.0, confirm=False))
        await asyncio.wait_for(paused.wait(), 5)
        await connector.write_channel(REQUEST, 2.0, confirm=False)
        assert told == [2.0]
        release.set()
        await asyncio.wait_for(first, 5)
        assert told == [2.0]
    finally:
        release.set()
        await connector.disconnect()


@pytest.mark.usefixtures("clock")
async def test_a_callback_may_write_to_the_connector_that_told_it(tmp_path: Path) -> None:
    """A subscriber that writes from its callback is served, not stalled behind its own pass."""
    connector = await _connected(tmp_path)
    try:
        offset = next(iter(PARAMETERS))
        results: list[WriteOutcome] = []

        async def follow(reading: ChannelValue) -> None:
            if float(reading.value) == 1.0:
                result = await connector.write_channel(offset, 2.0, confirm=False)
                results.append(result.outcome)

        await connector.subscribe(REQUEST, follow)
        await asyncio.wait_for(connector.write_channel(REQUEST, 1.0, confirm=False), 5)
        assert len(results) == 1
    finally:
        await connector.disconnect()


@pytest.mark.usefixtures("clock")
async def test_a_new_subscription_after_the_last_one_went_is_told_its_value_once(
    tmp_path: Path,
) -> None:
    """What an earlier subscription was told is forgotten with it, so it is not told again."""
    connector = await _connected(tmp_path)
    try:
        first: list[float] = []
        sub_id = await connector.subscribe(REQUEST, lambda r: first.append(float(r.value)))
        await connector.unsubscribe(sub_id)
        assert (await connector.write_channel(REQUEST, 1.0)).outcome is WriteOutcome.CONFIRMED
        told: list[float] = []
        await connector.subscribe(REQUEST, lambda r: told.append(float(r.value)))
        assert told == [1.0]
        # The next periodic pass finds the value unchanged since it was told.
        await connector._periodic_pass()
        assert told == [1.0]
    finally:
        await connector.disconnect()
