"""Scenario errors conflict by error target, the unit the build resolved them to."""

from __future__ import annotations

from typing import Any

from osprey_connectors.simulation.state import scenario_targets, validate_composition


def _view(**scenarios: dict[str, Any]) -> dict[str, set[str]]:
    return {name: scenario_targets({"name": name, **body}) for name, body in scenarios.items()}


def _errors(model: str, targets: dict[str, dict[str, float]], **extra: Any) -> dict[str, Any]:
    return {"errors": {model: {"targets": targets, "stated": [], **extra}}}


def test_a_device_error_meets_an_element_error_on_one_of_its_elements() -> None:
    view = _view(
        device=_errors("SR", {"QFA": {"dx": 1e-5}, "QFB": {"dx": 1e-5}}),
        element=_errors("SR", {"QFB": {"roll": 1e-4}}),
    )

    (overlap,) = validate_composition(view, ["device", "element"])
    assert (overlap.target, overlap.first, overlap.second) == ("QFB", "device", "element")


def test_a_readout_error_and_its_monitors_roll_combine() -> None:
    view = _view(
        readout=_errors("SR", {"BPM1:X": {"offset": 1e-4}}),
        roll=_errors("SR", {"BPM1": {"roll": 1e-3}}),
    )

    assert validate_composition(view, ["readout", "roll"]) == []


def test_an_override_meets_a_supply_error_on_its_setpoint() -> None:
    view = _view(
        start={"overrides": {"QF:SP": 1.2}},
        supply=_errors("SR", {"QF:SP": {"cal_factor": 0.5}}),
    )

    (overlap,) = validate_composition(view, ["start", "supply"])
    assert overlap.target == "QF:SP"


def test_two_fields_on_one_target_conflict() -> None:
    view = _view(
        offset=_errors("SR", {"BPM1:X": {"offset": 1e-4}}),
        polarity=_errors("SR", {"BPM1:X": {"polarity": -1}}),
    )

    assert [o.target for o in validate_composition(view, ["offset", "polarity"])] == ["BPM1:X"]


def test_an_inactive_error_still_counts() -> None:
    view = _view(
        one=_errors("LINE", {"Q1": {"dx": 1e-5}}, inactive="model not simulated"),
        two=_errors("LINE", {"Q1": {"dy": 1e-5}}),
    )

    assert [o.target for o in validate_composition(view, ["one", "two"])] == ["Q1"]


def test_one_element_name_in_two_models_is_two_targets() -> None:
    view = _view(sr=_errors("SR", {"Q1": {"dx": 1e-5}}), line=_errors("LINE", {"Q1": {"dx": 1e-5}}))

    assert validate_composition(view, ["sr", "line"]) == []
