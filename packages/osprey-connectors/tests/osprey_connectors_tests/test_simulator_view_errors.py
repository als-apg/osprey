"""The simulator view reads a scenario's errors in schema 4 only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.simulation.view import (
    ADDRESSES_FILE,
    ADDRESSES_SCHEMA,
    SCENARIOS_FILE,
    SCENARIOS_SCHEMA,
    SimulatorView,
    ViewSchemaError,
)


def _view(
    tmp_path: Path, scenario: dict[str, Any], schema: str = SCENARIOS_SCHEMA
) -> SimulatorView:
    (tmp_path / ADDRESSES_FILE).write_text(
        json.dumps({"schema": ADDRESSES_SCHEMA}), encoding="utf-8"
    )
    (tmp_path / SCENARIOS_FILE).write_text(
        json.dumps({"schema": schema, "scenarios": [scenario]}), encoding="utf-8"
    )
    return SimulatorView.open(tmp_path)


def test_the_scenarios_schema_is_5() -> None:
    assert SCENARIOS_SCHEMA == "osprey.facility.scenarios/5"


def test_a_schema_3_file_is_not_read(tmp_path: Path) -> None:
    view = _view(tmp_path, {"name": "warm"}, schema="osprey.facility.scenarios/3")

    with pytest.raises(ViewSchemaError):
        view.scenarios()


def test_a_scenario_stating_faults_is_refused(tmp_path: Path) -> None:
    view = _view(tmp_path, {"name": "warm", "faults": {"SR": {"writes": {"BPM1:X": 1.0}}}})

    with pytest.raises(ViewSchemaError, match="`faults`"):
        view.scenarios()


def test_errors_read_as_they_are(tmp_path: Path) -> None:
    errors = {"SR": {"targets": {"BPM1": {"roll": 0.001}}, "stated": ["devices.SR/BPM1"]}}
    view = _view(tmp_path, {"name": "warm", "errors": errors})

    assert view.scenarios()[0]["errors"]["SR"]["targets"]["BPM1"]["roll"] == 0.001
