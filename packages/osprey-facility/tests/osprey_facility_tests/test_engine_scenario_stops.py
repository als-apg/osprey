"""An engine plug-in's ``scenario_stops``: the scenario check's engine-side refusals."""

from __future__ import annotations

import sys
import types
from importlib import metadata
from types import SimpleNamespace
from typing import Any

import pytest

from osprey_connectors.simulation.engines import ENGINE_GROUP, EnginePlugin
from osprey_facility.scenario_errors import check_scenario_errors

FAKE = "fake_scenario_stops_engine"


def _function(*args: Any, **kwargs: Any) -> None:
    return None


def _error_variables(*args: Any) -> dict[str, Any]:
    """One supply error, ``cal_factor`` on the wired command."""
    slot = SimpleNamespace(
        address="M:CMD",
        field="cal_factor",
        value_range=None,
        options=None,
        element="E",
        scope="address",
    )
    return {"M:CMD/cal_factor": slot}


def _engine(**declared: Any) -> types.ModuleType:
    module = types.ModuleType(FAKE)
    for name in ("locate", "prepare", "start_values", "describe", "build"):
        setattr(module, name, _function)
    module.error_variables = _error_variables
    for name, value in declared.items():
        setattr(module, name, value)
    return module


@pytest.fixture
def register(monkeypatch: pytest.MonkeyPatch):
    """Register a module as engine ``fake`` and nothing else."""

    def _register(module: types.ModuleType) -> None:
        monkeypatch.setitem(sys.modules, FAKE, module)
        found = metadata.EntryPoints(
            [metadata.EntryPoint(name="fake", value=FAKE, group=ENGINE_GROUP)]
        )

        def entry_points(**kwargs: Any) -> Any:
            return found

        monkeypatch.setattr(metadata, "entry_points", entry_points)

    return _register


WIRING = [{"id": "w1", "inputs": [{"address": "M:CMD"}], "element": "E"}]


def _document(engine: str = "fake") -> dict[str, Any]:
    return {
        "channels": [{"id": "M:CMD", "role": "setpoint"}],
        "models": [{"name": "M", "engine": engine, "wiring": WIRING}],
        "scenarios": [{"name": "drift", "errors": {"channels": {"M:CMD": {"cal_factor": 1.5}}}}],
    }


def test_the_hook_is_no_protocol_member() -> None:
    assert isinstance(_engine(), EnginePlugin)


def test_an_engine_without_the_hook_yields_no_stops(register) -> None:
    register(_engine())
    assert check_scenario_errors(_document()) == []


def test_a_stop_refuses_the_build_naming_the_error_and_remedy(register) -> None:
    def scenario_stops(wiring: Any, errors: Any) -> list[tuple[str, str, str]]:
        assert wiring
        return [
            (key, "a kick on a command record", "seed the kick on its readback") for key in errors
        ]

    register(_engine(scenario_stops=scenario_stops))
    (error,) = check_scenario_errors(_document())
    assert error.kind == "engine-invalid"
    assert (error.record_kind, error.record_id) == ("scenario", "drift")
    assert error.sources == ("simulation/scenarios/drift.yaml",)
    assert error.detail == "`errors.channels.M:CMD`: a kick on a command record"
    assert error.remedy == "seed the kick on its readback"


def test_the_hook_sees_every_error_by_target_and_the_directed_wiring(register) -> None:
    seen: list[tuple[Any, Any]] = []

    def scenario_stops(wiring: Any, errors: Any) -> list[tuple[str, str, str]]:
        seen.append((wiring, errors))
        return []

    register(_engine(scenario_stops=scenario_stops))
    assert check_scenario_errors(_document()) == []
    assert seen == [([{**WIRING[0], "direction": "write"}], {"M:CMD": {"cal_factor": 1.5}})]


def test_an_unregistered_engine_yields_no_stops(register) -> None:
    def scenario_stops(*args: Any) -> list[tuple[str, str, str]]:
        raise AssertionError("an unregistered engine is never asked")

    register(_engine(scenario_stops=scenario_stops))
    assert check_scenario_errors(_document("absent")) == []
