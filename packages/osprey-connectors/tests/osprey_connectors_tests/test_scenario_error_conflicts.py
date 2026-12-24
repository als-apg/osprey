"""Scenario errors conflict by the quantity written: one field of one target of one model."""

from __future__ import annotations

from typing import Any

import pytest

from osprey_connectors.simulation.state import scenario_targets, validate_composition


def _view(**scenarios: dict[str, Any]) -> dict[str, set[str]]:
    return {name: scenario_targets({"name": name, **body}) for name, body in scenarios.items()}


def _errors(model: str, targets: dict[str, dict[str, float]], **extra: Any) -> dict[str, Any]:
    return {"errors": {model: {"targets": targets, "stated": [], **extra}}}


def test_a_device_error_meets_an_element_error_of_the_same_field_on_one_of_its_elements() -> None:
    view = _view(
        device=_errors("SR", {"QFA": {"dx": 1e-5}, "QFB": {"dx": 1e-5}}),
        element=_errors("SR", {"QFB": {"dx": 2e-5}}),
    )

    (conflict,) = validate_composition(view, ["device", "element"])
    assert (conflict.target, conflict.first, conflict.second) == ("QFB/dx", "device", "element")


def test_a_device_error_and_an_element_error_of_another_field_combine() -> None:
    view = _view(
        device=_errors("SR", {"QFA": {"dx": 1e-5}, "QFB": {"dx": 1e-5}}),
        element=_errors("SR", {"QFB": {"roll": 1e-4}}),
    )

    assert validate_composition(view, ["device", "element"]) == []


def test_a_readout_error_and_its_monitors_roll_combine() -> None:
    view = _view(
        readout=_errors("SR", {"BPM1:X": {"offset": 1e-4}}),
        roll=_errors("SR", {"BPM1": {"roll": 1e-3}}),
    )

    assert validate_composition(view, ["readout", "roll"]) == []


@pytest.mark.parametrize("order", [("start", "supply"), ("supply", "start")])
def test_an_override_and_a_supply_error_on_one_setpoint_combine(order: tuple[str, str]) -> None:
    view = _view(
        start={"overrides": {"QF:SP": 1.2}},
        supply=_errors("SR", {"QF:SP": {"cal_factor": 0.5}}),
    )

    assert validate_composition(view, list(order)) == []


@pytest.mark.parametrize("order", [("start", "readout"), ("readout", "start")])
def test_an_override_and_a_readout_error_on_one_reading_combine(order: tuple[str, str]) -> None:
    view = _view(
        start={"overrides": {"BPM1:X": 1e-3}},
        readout=_errors("SR", {"BPM1:X": {"gain": 1.02}}),
    )

    assert validate_composition(view, list(order)) == []


def test_two_overrides_on_one_address_conflict() -> None:
    view = _view(one={"overrides": {"QF:SP": 1.2}}, two={"overrides": {"QF:SP": 1.3}})

    assert [o.target for o in validate_composition(view, ["one", "two"])] == ["QF:SP"]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"offset": 1e-4}, {"polarity": -1}),
        ({"gain": 1.02}, {"polarity": -1}),
        ({"offset": 1e-4, "gain": 1.02}, {"polarity": -1}),
    ],
)
def test_two_fields_on_one_reading_combine(
    first: dict[str, float], second: dict[str, float]
) -> None:
    view = _view(one=_errors("SR", {"BPM1:X": first}), two=_errors("SR", {"BPM1:X": second}))

    assert validate_composition(view, ["one", "two"]) == []
    assert validate_composition(view, ["two", "one"]) == []


def test_two_fields_on_one_setpoint_combine() -> None:
    view = _view(
        polarity=_errors("SR", {"QF:SP": {"polarity": -1}}),
        factor=_errors("SR", {"QF:SP": {"cal_factor": 0.5}}),
    )

    assert validate_composition(view, ["polarity", "factor"]) == []


def test_one_field_on_one_target_conflicts_and_the_conflict_names_the_field() -> None:
    view = _view(
        one=_errors("SR", {"BPM1:X": {"offset": 1e-4, "gain": 1.02}}),
        two=_errors("SR", {"BPM1:X": {"offset": 2e-4, "polarity": -1}}),
    )

    (conflict,) = validate_composition(view, ["one", "two"])
    assert (conflict.target, conflict.first, conflict.second) == ("BPM1:X/offset", "one", "two")


def test_an_inactive_error_still_counts() -> None:
    view = _view(
        one=_errors("LINE", {"Q1": {"dx": 1e-5}}, inactive="model not simulated"),
        two=_errors("LINE", {"Q1": {"dx": 2e-5}}),
        other=_errors("LINE", {"Q1": {"dy": 1e-5}}),
    )

    assert [o.target for o in validate_composition(view, ["one", "two"])] == ["Q1/dx"]
    assert validate_composition(view, ["one", "other"]) == []


@pytest.mark.parametrize("word", ["stuck", "disconnected"])
@pytest.mark.parametrize("order", [("held", "supply"), ("supply", "held")])
def test_a_channel_fault_meets_a_supply_error_on_its_setpoint(
    word: str, order: tuple[str, str]
) -> None:
    view = _view(
        held={"channel_faults": {"QF:SP": word}},
        supply=_errors("SR", {"QF:SP": {"cal_factor": 0.5}}),
    )

    (conflict,) = validate_composition(view, list(order))
    assert (conflict.target, conflict.first, conflict.second) == ("QF:SP", *order)


@pytest.mark.parametrize("order", [("frozen", "readout"), ("readout", "frozen")])
def test_a_channel_fault_meets_a_readout_error_on_its_reading(order: tuple[str, str]) -> None:
    view = _view(
        frozen={"channel_faults": {"BPM1:X": "frozen"}},
        readout=_errors("SR", {"BPM1:X": {"offset": 1e-4}}),
    )

    assert [o.target for o in validate_composition(view, list(order))] == ["BPM1:X"]


@pytest.mark.parametrize(
    "motion",
    [
        {"noise": {"BPM1:X": {"absolute": 1e-6}}},
        {"couple": {"BPM1:X": [{"driver": "hall", "gain": 1.0}]}},
    ],
)
@pytest.mark.parametrize("fields", [{"gain": 1.02}, {"noise": 1e-6}, {"offset": 1e-4}])
@pytest.mark.parametrize("order", [("moved", "readout"), ("readout", "moved")])
def test_a_noise_or_a_couple_and_a_readout_error_on_one_reading_combine(
    motion: dict[str, Any], fields: dict[str, float], order: tuple[str, str]
) -> None:
    view = _view(moved=motion, readout=_errors("SR", {"BPM1:X": fields}))

    assert validate_composition(view, list(order)) == []


def test_a_noise_or_a_couple_still_meets_an_override_or_a_channel_fault_on_its_address() -> None:
    view = _view(
        loud={"noise": {"BPM1:X": {"absolute": 1e-6}}},
        coupled={"couple": {"BPM1:X": [{"driver": "hall", "gain": 1.0}]}},
        start={"overrides": {"BPM1:X": 1e-3}},
        frozen={"channel_faults": {"BPM1:X": "frozen"}},
    )

    for motion in ("loud", "coupled"):
        for other in ("start", "frozen"):
            assert [o.target for o in validate_composition(view, [motion, other])] == ["BPM1:X"]
    assert [o.target for o in validate_composition(view, ["loud", "coupled"])] == ["BPM1:X"]


def test_a_channel_fault_and_an_override_on_one_address_conflict_once() -> None:
    view = _view(
        held={"channel_faults": {"QF:SP": "stuck"}},
        start={"overrides": {"QF:SP": 1.2}},
        again={"channel_faults": {"QF:SP": "disconnected"}},
    )

    assert [o.target for o in validate_composition(view, ["held", "start"])] == ["QF:SP"]
    assert [o.target for o in validate_composition(view, ["held", "again"])] == ["QF:SP"]


def test_one_element_name_in_two_models_is_two_targets() -> None:
    view = _view(sr=_errors("SR", {"Q1": {"dx": 1e-5}}), line=_errors("LINE", {"Q1": {"dx": 1e-5}}))

    assert validate_composition(view, ["sr", "line"]) == []
