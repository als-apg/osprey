"""The build's check of scenario values for the settings that rehearse a failure."""

from __future__ import annotations

import math
from typing import Any

import pytest

from osprey.simulation.scenario_settings import scenario_setting_errors

FAULT, DELAY, DELAY_TOO, STORED = "SIM:FAULT", "SIM:DELAY", "SIM:DELAY:TOO", "SIM:STORED"


def _document(overrides: dict[str, Any] | None, engine: str = "pyat") -> dict[str, Any]:
    def record(signal: str, *entries: dict[str, Any]) -> dict[str, Any]:
        return {"id": f"M/{signal}", "inputs": list(entries), "engine": {"signal": signal}}

    wiring = [
        record("shot_fault", {"address": FAULT}),
        record("delivery_delay", {"address": DELAY, "also": [DELAY_TOO]}),
        record("stored", {"address": STORED}),
        {"id": "M/armed", "reads": [{"address": "M:ARMED"}], "engine": {"signal": "armed"}},
        {"id": "M/k", "inputs": [{"address": "M:K"}], "engine": {"attribute": "K"}},
        {"id": "M/plain", "inputs": [{"address": "M:PLAIN"}]},
    ]
    return {
        "models": [{"name": "M", "engine": engine, "wiring": wiring}, {"name": "bare"}],
        "scenarios": [{"name": "late", "overrides": overrides}, {"name": "quiet"}],
    }


@pytest.mark.parametrize(
    "overrides",
    [
        None,
        {FAULT: 0, DELAY: 0},
        {FAULT: 2.0, DELAY: 60.0, DELAY_TOO: 0.5},
        {STORED: 1.0e6, "M:K": -3.0, "OTHER": math.inf},
    ],
)
def test_a_value_the_setting_takes_passes(overrides):
    assert scenario_setting_errors(_document(overrides)) == []


@pytest.mark.parametrize(
    ("address", "value", "text"),
    [
        *((FAULT, value, "is no shot_fault") for value in (-1, 1.5, 3, math.nan, math.inf)),
        *(
            (address, value, "is no delivery_delay: state 0 to 60 seconds")
            for address in (DELAY, DELAY_TOO)
            for value in (-0.1, 60.1, math.nan, math.inf)
        ),
    ],
)
def test_any_other_value_stops_the_build(address, value, text):
    (error,) = scenario_setting_errors(_document({address: value, STORED: 1.0}))
    assert (error.kind, error.record_id, error.record_kind) == ("value-invalid", "late", "scenario")
    assert error.detail.startswith(f"`overrides.{address}`: {value!r} {text}")
    assert f"remove `overrides.{address}`" in error.remedy
    assert list(error.sources) == ["simulation/scenarios/late.yaml"]


@pytest.mark.parametrize("value", ["fast", True, None])
def test_what_is_no_number_is_left_to_the_descriptions_check(value):
    assert scenario_setting_errors(_document({DELAY: value})) == []


def test_another_engines_signal_of_the_same_name_is_not_judged():
    assert scenario_setting_errors(_document({DELAY: 99.0}, engine="another")) == []
