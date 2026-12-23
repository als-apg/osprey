"""The in-process simulator sends a checked batch at once.

One write into the composite, one journal append, one round of subscriptions
and one confirming look for the whole batch, with a result per write. When the
simulator refuses the batch it is as it was before, and every write is then
sent on its own, so a write is refused only when its own value is.

The tests count calls and compare order; none reads a clock.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.control_system._base import WriteOutcome
from osprey_connectors.control_system._va_in_process_connector import (
    JOURNAL_DIR,
    JOURNAL_FILE,
    VAInProcessConnector,
    simulation_state_dir,
)
from osprey_connectors.simulation.composite import WriteRefusedError
from osprey_connectors.simulation.view import SCHEMAS
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config

A, B, C = "SIM:A:SP", "SIM:B:SP", "SIM:C:SP"
MODE = "SIM:MODE:SP"
DELAY_S = 0.004


@pytest.fixture(autouse=True)
def _switch_on(monkeypatch, tmp_path):
    """The login's switch on for the simulator target, connectors stamped with it."""
    return arm_switch(monkeypatch, tmp_path / "armed-data")


@pytest.fixture(autouse=True)
def _writes_enabled(monkeypatch):
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)


def _setpoint(address: str, **fields: Any) -> dict[str, Any]:
    return {
        "address": address,
        "role": "setpoint",
        "pair": address,
        "value_type": "float",
        "unit": None,
        "description": None,
        "writable": True,
        "value_range": None,
        "owner": "texture",
        "on": None,
        **fields,
    }


@pytest.fixture
def view(tmp_path: Path) -> Path:
    """A texture-only simulator view of three float setpoints and a labelled one."""
    channels = [
        _setpoint(A),
        _setpoint(B),
        _setpoint(C),
        _setpoint(MODE, value_type="enum", options=["off", "on"]),
    ]
    documents = {
        "simulated_models.json": {"models": ["texture"]},
        "addresses.json": {"channels": sorted(c["address"] for c in channels), "status": []},
        "variables.json": {
            "code": "SIM",
            "models": [
                {
                    "name": "texture",
                    "engine": "texture",
                    "simulated": True,
                    "settings": {},
                    "deck": None,
                    "wiring": [],
                }
            ],
            "channels": channels,
        },
        "behaviours.json": {
            "behaviours": {
                A: {"start": 0.0},
                B: {"start": 0.0},
                C: {"start": 0.0},
                MODE: {"start": "off"},
            }
        },
        "scenarios.json": {"scenarios": [{"name": "nominal"}]},
    }
    directory = tmp_path / "data" / "simulator"
    directory.mkdir(parents=True)
    for name, document in documents.items():
        (directory / name).write_text(
            json.dumps({"schema": SCHEMAS[name], **document}), encoding="utf-8"
        )
    (tmp_path / "config.yml").write_text(
        json.dumps({"project_root": str(tmp_path)}), encoding="utf-8"
    )
    return directory


async def _connected(view: Path) -> VAInProcessConnector:
    connector = VAInProcessConnector()
    await connector.connect({"simulator_view": str(view), "response_delay_ms": 0})
    connector._limits_validator = None
    return connector


@pytest.fixture
async def simulator(view):
    connector = await _connected(view)
    yield connector
    await connector.disconnect()


def _journalled(view) -> list[list]:
    path = simulation_state_dir(view) / JOURNAL_DIR / JOURNAL_FILE
    return json.loads(path.read_text())["writes"] if path.exists() else []


def _count_composite_writes(connector, monkeypatch, *, refusing: dict | None = None) -> list:
    """Record every write into the composite; one holding a ``refusing`` value is refused."""
    calls: list[dict] = []
    real = connector._composite.write

    def write(values_by_name):
        calls.append(dict(values_by_name))
        for address, value in (refusing or {}).items():
            if values_by_name.get(address) == value:
                raise WriteRefusedError(f"{address} cannot take {value}", address=address)
        return real(values_by_name)

    monkeypatch.setattr(connector._composite, "write", write)
    return calls


def _held(connector, *names):
    return [connector.current_value_reader()(name) for name in names]


async def test_a_batch_is_one_write_into_the_simulator(simulator, monkeypatch):
    calls = _count_composite_writes(simulator, monkeypatch)

    results = await simulator.write_multiple_channels([(A, 1.0), (B, 2.0), (C, 3.0)])

    assert calls == [{A: 1.0, B: 2.0, C: 3.0}]
    assert [r.outcome for r in results] == [WriteOutcome.CONFIRMED] * 3
    assert [r.channel_address for r in results] == [A, B, C]
    assert [r.observed_value for r in results] == [1.0, 2.0, 3.0]


async def test_a_batch_is_one_journal_append_in_batch_order(simulator, view, monkeypatch):
    appends: list[dict] = []
    real = simulator._journal.write

    def write(document):
        appends.append(document)
        real(document)

    monkeypatch.setattr(simulator._journal, "write", write)

    await simulator.write_multiple_channels([(C, 3.0), (A, 1.0), (B, 2.0)])

    assert len(appends) == 1
    entries = _journalled(view)
    assert [entry[:3] for entry in entries] == [[1, C, 3.0], [2, A, 1.0], [3, B, 2.0]]
    assert len({entry[3] for entry in entries}) == 1
    assert appends[0]["seq"] == 3


async def test_a_second_connector_reads_what_a_batch_wrote(simulator, view):
    second = await _connected(view)

    await simulator.write_multiple_channels([(A, 1.0), (B, 2.0)])
    await simulator.write_channel(C, 3.0)

    assert [(await second.read_channel(name)).value for name in (A, B, C)] == [1.0, 2.0, 3.0]
    assert [entry[0] for entry in _journalled(view)] == [1, 2, 3]
    await second.disconnect()


async def test_a_batch_waits_once_to_send_and_once_to_confirm(view, monkeypatch):
    connector = await _connected(view)
    connector._response_delay = DELAY_S
    waits: list[float] = []
    real = asyncio.sleep

    async def sleep(delay, *args, **kwargs):
        if delay == DELAY_S:
            waits.append(delay)
            delay = 0
        await real(delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", sleep)

    confirmed = await connector.write_multiple_channels([(A, 1.0), (B, 2.0), (C, 3.0)])
    after_confirmed = len(waits)
    await connector.write_multiple_channels([(A, 4.0), (B, 5.0)], confirm=False)

    assert [r.outcome for r in confirmed] == [WriteOutcome.CONFIRMED] * 3
    assert after_confirmed == 2
    assert len(waits) == 3
    await connector.disconnect()


async def test_a_batch_the_simulator_refuses_is_sent_one_write_each(simulator, view, monkeypatch):
    calls = _count_composite_writes(simulator, monkeypatch, refusing={B: 2.0})
    (b_before,) = _held(simulator, B)

    results = await simulator.write_multiple_channels([(A, 1.0), (B, 2.0), (C, 3.0)])

    assert calls == [{A: 1.0, B: 2.0, C: 3.0}, {A: 1.0}, {B: 2.0}, {C: 3.0}]
    assert [(r.outcome, r.refusal_reason) for r in results] == [
        (WriteOutcome.CONFIRMED, None),
        (WriteOutcome.REFUSED, "CONTROL_SYSTEM_REFUSED"),
        (WriteOutcome.CONFIRMED, None),
    ]
    assert f"{B} cannot take 2.0" in results[1].error_message
    assert b_before != 2.0
    assert _held(simulator, A, B, C) == [1.0, b_before, 3.0]
    assert [entry[1] for entry in _journalled(view)] == [A, C]


async def test_a_refused_batch_leaves_the_refused_channel_as_it_was(simulator, monkeypatch):
    await simulator.write_channel(B, 7.0)
    _count_composite_writes(simulator, monkeypatch, refusing={B: 2.0})

    await simulator.write_multiple_channels([(A, 1.0), (B, 2.0)])

    assert _held(simulator, A, B) == [1.0, 7.0]


async def test_a_value_its_channel_cannot_hold_fails_alone(simulator, view, monkeypatch):
    calls = _count_composite_writes(simulator, monkeypatch)

    results = await simulator.write_multiple_channels([(A, 1.0), (MODE, "sideways"), (B, 2.0)])

    assert [r.outcome for r in results] == [
        WriteOutcome.CONFIRMED,
        WriteOutcome.FAILED,
        WriteOutcome.CONFIRMED,
    ]
    assert calls == [{A: 1.0, B: 2.0}]
    assert [entry[1] for entry in _journalled(view)] == [A, B]


async def test_a_hold_that_arrives_before_the_send_refuses_every_write(
    simulator, view, monkeypatch
):
    calls = _count_composite_writes(simulator, monkeypatch)
    asked: list[list] = []
    verdict = object()

    def refusing(batch):
        asked.append(list(batch))
        return verdict

    monkeypatch.setattr(simulator, "_send_refusal", refusing)
    monkeypatch.setattr(
        "osprey_connectors.control_system._va_in_process_connector._verdict_refusal",
        lambda address, value, refused: (address, value, refused),
    )

    results = await simulator._send_batch([(A, 1.0), (B, 2.0)], None, None)

    assert asked == [[(A, 1.0), (B, 2.0)]]
    assert results == [(A, 1.0, verdict), (B, 2.0, verdict)]
    assert calls == []
    assert _journalled(view) == []


async def test_a_batch_fires_each_changed_subscription_once(simulator):
    seen: list[tuple[str, object]] = []

    def on_value(reading, address):
        seen.append((address, reading.value))

    for name in (A, B):
        await simulator.subscribe(name, lambda reading, name=name: on_value(reading, name))
    seen.clear()

    await simulator.write_multiple_channels([(A, 1.5), (B, 2.5), (C, 3.5)])

    assert sorted(seen) == [(A, 1.5), (B, 2.5)]


async def test_a_batch_not_asked_to_confirm_reads_nothing_back(simulator, monkeypatch):
    def no_read(*_args, **_kwargs):
        raise AssertionError("an unconfirmed batch read a channel back")

    monkeypatch.setattr(simulator, "_reading", no_read)

    results = await simulator.write_multiple_channels([(A, 1.0), (B, 2.0)], confirm=False)

    assert [r.outcome for r in results] == [WriteOutcome.UNREQUESTED] * 2


async def test_a_channel_that_cannot_be_read_back_is_unconfirmed_alone(simulator, monkeypatch):
    real = simulator._reading

    def reading(address, *, held):
        if address == B:
            raise RuntimeError("no answer")
        return real(address, held=held)

    monkeypatch.setattr(simulator, "_reading", reading)

    results = await simulator.write_multiple_channels([(A, 1.0), (B, 2.0), (C, 3.0)])

    assert [r.outcome for r in results] == [
        WriteOutcome.CONFIRMED,
        WriteOutcome.UNCONFIRMED,
        WriteOutcome.CONFIRMED,
    ]
