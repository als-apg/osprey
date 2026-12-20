"""The ``unreachable`` channel fault in process: the composite and the in-process connector.

The served half -- held Channel Access and PVAccess clients while a channel
gives no answer -- is ``tests/va/test_unreachable_channels_live.py``, run by
the live-CA gate.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.control_system._va_in_process_connector import (
    VAInProcessConnector,
    simulation_state_dir,
)
from osprey_connectors.errors import ChannelUnreachableError
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.view import SCHEMAS

SETPOINT = "T:SP"
READBACK = "T:RB"
SP_GONE = "sp-gone"
RB_GONE = "rb-gone"
RB_FROZEN = "rb-frozen"


def _channel(address: str, role: str, pair: str | None) -> dict[str, Any]:
    return {
        "address": address,
        "owner": "texture",
        "role": role,
        "value_type": "float",
        "writable": role == "setpoint",
        "pair": pair,
        "unit": None,
        "description": None,
        "value_range": None,
        "on": None,
    }


def _view(path: Path) -> Path:
    """A texture setpoint and its readback, with scenarios faulting each."""
    documents = {
        "served_models.json": {"models": ["texture"]},
        "addresses.json": {"channels": [READBACK, SETPOINT], "status": [], "server_health": []},
        "variables.json": {
            "code": "T",
            "models": [
                {
                    "name": "texture",
                    "engine": "texture",
                    "served": True,
                    "settings": {},
                    "deck": None,
                    "wiring": [],
                }
            ],
            "channels": [
                _channel(SETPOINT, "setpoint", READBACK),
                _channel(READBACK, "readback", None),
            ],
        },
        "seeds.json": {"seeds": {SETPOINT: {"nominal": 5.0}, READBACK: {"nominal": 5.0}}},
        "scenarios.json": {
            "scenarios": [
                {"name": "nominal"},
                {"name": SP_GONE, "channel_faults": {SETPOINT: "unreachable"}},
                {"name": RB_GONE, "channel_faults": {READBACK: "unreachable"}},
                {"name": RB_FROZEN, "channel_faults": {READBACK: "frozen"}},
            ]
        },
    }
    # At ``data/simulator``, as in a render: a connector over it keeps its state under ``path``.
    view = path / "data" / "simulator"
    view.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        (view / name).write_text(
            json.dumps({"schema": SCHEMAS[name], **document}), encoding="utf-8"
        )
    return view


def _activate(state_dir: Path, *names: str) -> None:
    """Write the active set, moving the file's modification time forward."""
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "active_scenarios"
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
    stamp = max(before + 1_000_000, path.stat().st_mtime_ns)
    os.utime(path, ns=(stamp, stamp))


@pytest.mark.parametrize(
    ("active", "stopped"),
    [
        ((), frozenset()),
        ((SP_GONE,), frozenset({SETPOINT})),
        ((RB_GONE,), frozenset({READBACK})),
        ((RB_FROZEN,), frozenset()),
    ],
    ids=["none", "setpoint", "readback", "frozen-answers"],
)
def test_the_composite_names_the_unreachable_addresses(
    tmp_path: Path, active: tuple[str, ...], stopped: frozenset[str]
) -> None:
    _activate(tmp_path / "state", *active)
    composite = Composite(_view(tmp_path), state_dir=tmp_path / "state", model_log=False)
    assert composite.stopped() == stopped
    assert not composite.moving() & stopped


def test_unreachable_follows_the_active_set_without_a_restart(tmp_path: Path) -> None:
    composite = Composite(_view(tmp_path), state_dir=tmp_path / "state", model_log=False)
    assert composite.stopped() == frozenset()
    _activate(tmp_path / "state", RB_GONE)
    assert composite.stopped() == {READBACK}
    _activate(tmp_path / "state")
    assert composite.stopped() == frozenset()


@pytest.fixture
async def connected(tmp_path: Path) -> Any:
    view = _view(tmp_path)
    connector = VAInProcessConnector()
    await connector.connect({"simulator_view": str(view), "response_delay_ms": 0})
    yield connector, simulation_state_dir(view)
    await connector.disconnect()


async def test_an_unreachable_channel_gives_no_answer_then_answers_again(connected: Any) -> None:
    connector, state_dir = connected
    _activate(state_dir, RB_GONE)
    with pytest.raises(ChannelUnreachableError):
        await connector.read_channel(READBACK)
    with pytest.raises(ChannelUnreachableError):
        await connector.get_metadata(READBACK)
    # Every other channel keeps answering.
    assert (await connector.read_channel(SETPOINT)).value == pytest.approx(5.0)
    _activate(state_dir)
    assert (await connector.read_channel(READBACK)).value == pytest.approx(5.0)


async def test_an_unreachable_channels_subscription_stays_quiet(connected: Any) -> None:
    connector, state_dir = connected
    seen: list[Any] = []
    await connector.subscribe(READBACK, seen.append)
    assert len(seen) == 1, "the current value, sent on subscribing"
    _activate(state_dir, RB_GONE)
    await connector._notify()
    assert len(seen) == 1


async def test_a_subscription_made_while_unreachable_waits_and_is_told_disconnected(
    connected: Any,
) -> None:
    connector, state_dir = connected
    _activate(state_dir, RB_GONE)
    seen: list[Any] = []
    states: list[bool] = []
    await connector.subscribe(READBACK, seen.append, on_connection=states.append)
    assert states == [False]
    await connector._notify()
    assert seen == [] and states == [False]
    _activate(state_dir)
    connector._sync()
    await connector._notify()
    assert states == [False, True]
    assert len(seen) == 1 and seen[0].value == pytest.approx(5.0)


async def test_a_held_subscription_is_told_when_unreachable_and_when_reachable_again(
    connected: Any,
) -> None:
    connector, state_dir = connected
    states: list[bool] = []
    await connector.subscribe(SETPOINT, lambda _: None, on_connection=states.append)
    assert states == [True]
    _activate(state_dir, SP_GONE)
    connector._sync()
    await connector._notify()
    await connector._notify()
    assert states == [True, False]
    _activate(state_dir)
    connector._sync()
    await connector._notify()
    assert states == [True, False, True]


async def test_a_write_to_an_unreachable_setpoint_sends_nothing(
    connected: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from osprey_connectors.control_system._base import WriteOutcome
    from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config

    arm_switch(monkeypatch, tmp_path / "armed-data")
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)
    connector, state_dir = connected
    _activate(state_dir, SP_GONE)
    result = await connector.write_channel(SETPOINT, 7.0, confirm=False)
    assert result.outcome is WriteOutcome.FAILED
    assert "no value was sent" in (result.error_message or "")
    _activate(state_dir)
    assert (await connector.read_channel(SETPOINT)).value == pytest.approx(5.0)
    # Reachable, the same write lands: the fault, not the policy, sent nothing.
    result = await connector.write_channel(SETPOINT, 7.0, confirm=False)
    assert result.outcome is WriteOutcome.UNREQUESTED
    assert (await connector.read_channel(SETPOINT)).value == pytest.approx(7.0)
