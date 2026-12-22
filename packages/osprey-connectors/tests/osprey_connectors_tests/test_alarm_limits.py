"""A seed's ``alarm_limits``: the severity a simulated reading carries.

The rule is :func:`osprey_connectors.simulation.alarms.limit_alarm`, held here
at each band edge; the composite applies it to a value it served, and the
in-process connector reports it in the fields a control system's own alarm
arrives in (``ChannelMetadata.alarm_status`` and ``alarm_severity``).
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector
from osprey_connectors.simulation.alarms import LimitAlarm, limit_alarm
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.view import SCHEMAS

BOTH = "T:BOTH:RB"
HIGH_ONLY = "T:PRESSURE:RB"
NOISY = "T:NOISY:RB"
PLAIN = "T:PLAIN:RB"

LIMITS = {"warning": [-1.0, 1.0], "alarm": [-2.0, 2.0]}

NO_ALARM = LimitAlarm("NO_ALARM", 0)
LOW = LimitAlarm("LOW", 1)
HIGH = LimitAlarm("HIGH", 1)
LOLO = LimitAlarm("LOLO", 2)
HIHI = LimitAlarm("HIHI", 2)
UDF = LimitAlarm("UDF", 3)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, NO_ALARM),
        (math.nextafter(1.0, 0.0), NO_ALARM),
        (1.0, HIGH),
        (math.nextafter(2.0, 0.0), HIGH),
        (2.0, HIHI),
        (1e9, HIHI),
        (math.nextafter(-1.0, 0.0), NO_ALARM),
        (-1.0, LOW),
        (math.nextafter(-2.0, 0.0), LOW),
        (-2.0, LOLO),
        (-1e9, LOLO),
    ],
)
def test_the_severity_at_each_band_edge(value: float, expected: LimitAlarm) -> None:
    assert limit_alarm(LIMITS, value) == expected


@pytest.mark.parametrize(
    ("limits", "value", "expected"),
    [
        ({"warning": [None, 1.0]}, -1e9, NO_ALARM),
        ({"warning": [None, 1.0]}, 5.0, HIGH),
        ({"alarm": [None, 2.0]}, 1.5, NO_ALARM),
        ({"alarm": [None, 2.0]}, 2.5, HIHI),
        ({"alarm": [-2.0, None]}, -3.0, LOLO),
        ({"warning": [-1.0, None], "alarm": [None, 2.0]}, -5.0, LOW),
        ({"warning": [0, 1]}, 1, HIGH),
    ],
)
def test_a_side_left_null_raises_no_alarm(
    limits: dict[str, list[float | None]], value: float, expected: LimitAlarm
) -> None:
    assert limit_alarm(limits, value) == expected


def test_a_reading_that_is_no_number_is_undefined() -> None:
    assert limit_alarm(LIMITS, math.nan) == UDF
    assert limit_alarm(LIMITS, "1.5") == UDF
    assert limit_alarm(LIMITS, True) == UDF


def test_a_numpy_scalar_is_held_as_the_number_it_is() -> None:
    assert limit_alarm(LIMITS, np.float32(1.5)) == HIGH
    assert limit_alarm(LIMITS, np.float64(-2.5)) == LOLO


def _channel(address: str) -> dict[str, Any]:
    return {
        "address": address,
        "owner": "texture",
        "role": "readback",
        "value_type": "float",
        "writable": False,
        "pair": None,
        "unit": "Torr",
        "description": None,
        "value_range": None,
        "on": None,
    }


def _view(path: Path) -> Path:
    """A texture-only view: limits on both sides, on the high side, under noise, and none."""
    documents = {
        "simulated_models.json": {"models": ["texture"]},
        "addresses.json": {
            "channels": [BOTH, HIGH_ONLY, NOISY, PLAIN],
            "status": [],
            "server_health": [],
        },
        "variables.json": {
            "code": "T",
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
            "channels": [_channel(address) for address in (BOTH, HIGH_ONLY, NOISY, PLAIN)],
        },
        "behaviours.json": {
            "behaviours": {
                BOTH: {"start": 0.0, "alarm_limits": LIMITS},
                HIGH_ONLY: {
                    "start": 4.0e-9,
                    "alarm_limits": {"warning": [None, 2.0e-9], "alarm": [None, 1.0e-8]},
                },
                NOISY: {"start": 0.0, "noise": {"absolute": 1.5}, "alarm_limits": LIMITS},
                PLAIN: {"start": 5.0},
            }
        },
        "scenarios.json": {"scenarios": [{"name": "nominal"}]},
    }
    view = path / "data" / "simulator"
    view.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        (view / name).write_text(
            json.dumps({"schema": SCHEMAS[name], **document}), encoding="utf-8"
        )
    return view


def test_the_composite_holds_a_value_against_its_channels_limits(tmp_path: Path) -> None:
    composite = Composite(_view(tmp_path), state_dir=tmp_path / "state", model_log=False)

    assert composite.limit_alarm(BOTH, 0.5) == NO_ALARM
    assert composite.limit_alarm(BOTH, 1.5) == HIGH
    assert composite.limit_alarm(HIGH_ONLY, 4.0e-9) == HIGH
    assert composite.limit_alarm(PLAIN, 1e9) is None
    limits = composite.alarm_limits(BOTH)
    assert limits is not None
    assert {band: list(sides) for band, sides in limits.items()} == LIMITS
    assert composite.alarm_limits(PLAIN) is None


@pytest.fixture
async def connector(tmp_path: Path) -> Any:
    connected = VAInProcessConnector()
    await connected.connect({"simulator_view": str(_view(tmp_path)), "response_delay_ms": 0})
    yield connected
    await connected.disconnect()


async def test_a_read_inside_its_limits_reports_no_alarm(connector: Any) -> None:
    reading = await connector.read_channel(BOTH)

    assert (reading.metadata.alarm_status, reading.metadata.alarm_severity) == ("NO_ALARM", 0)


async def test_a_read_beyond_a_warning_limit_is_in_minor_alarm(connector: Any) -> None:
    reading = await connector.read_channel(HIGH_ONLY)

    assert reading.value == pytest.approx(4.0e-9)
    assert (reading.metadata.alarm_status, reading.metadata.alarm_severity) == ("HIGH", 1)


async def test_a_channel_without_limits_reports_no_severity(connector: Any) -> None:
    reading = await connector.read_channel(PLAIN)

    assert reading.metadata.alarm_status is None
    assert reading.metadata.alarm_severity is None


async def test_each_read_carries_the_severity_of_the_value_it_read(connector: Any) -> None:
    seen = set()
    for _ in range(150):
        reading = await connector.read_channel(NOISY)
        alarm = limit_alarm(LIMITS, reading.value)
        assert (reading.metadata.alarm_status, reading.metadata.alarm_severity) == alarm
        seen.add(alarm)
        # The noise is keyed on the millisecond a read falls in.
        await asyncio.sleep(0.002)

    assert len(seen) > 1, "the noise spans more than one band"


async def test_the_limits_are_reported_as_the_channels_own(connector: Any) -> None:
    both = (await connector.read_channel(BOTH)).metadata
    high = await connector.get_metadata(HIGH_ONLY)

    assert (both.warning_low, both.warning_high) == (-1.0, 1.0)
    assert (both.alarm_low, both.alarm_high) == (-2.0, 2.0)
    assert (high.warning_low, high.warning_high) == (None, 2.0e-9)
    assert (high.alarm_low, high.alarm_high) == (None, 1.0e-8)
    assert (high.alarm_status, high.alarm_severity) == ("HIGH", 1)


async def test_a_subscription_delivers_the_severity(connector: Any) -> None:
    seen: list[Any] = []
    await connector.subscribe(HIGH_ONLY, seen.append)

    assert seen[0].metadata.alarm_severity == 1
