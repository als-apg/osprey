"""The ladder engine plug-in: descriptions, refusals, start values, build and discovery."""

from __future__ import annotations

import importlib
import subprocess
import sys
from importlib.metadata import entry_points
from typing import Any

import pytest

from osprey.simulation.engines import ladder as engine
from osprey.simulation.engines import ladder_model
from osprey_connectors.simulation.engines import (
    ENGINE_GROUP,
    TIME_CONTRACT,
    EnginePlugin,
    record_addresses,
)
from osprey_facility.errors import FacilityBuildError

MODEL = "DEVICE"
T0 = 1024.0
RUNGS = ["off", "standby", "run"]
SETTINGS = {"ladder": {"rungs": RUNGS, "bits": "cumulative", "start": "standby"}}
STATES = ("standby:on", "run:on")


def _record(address: str, direction: str = "read", **block: Any) -> dict[str, Any]:
    return {
        "id": f"{MODEL}/{address}",
        "inputs" if direction == "write" else "reads": [{"address": address}],
        "direction": direction,
        "engine": block,
    }


def _wiring() -> list[dict[str, Any]]:
    """The records in address order, as a view serves them: not rung order."""
    return [
        _record("off:cmd", "write", rung="off", signal="command"),
        _record("run:cmd", "write", rung="run", signal="command"),
        _record("run:on", rung="run", signal="state"),
        _record("standby:cmd", "write", rung="standby", signal="command"),
        _record("standby:on", rung="standby", signal="state"),
    ]


def _settings(**block: Any) -> dict[str, Any]:
    return {"ladder": {"rungs": RUNGS, "bits": "cumulative", **block}}


def _input(address: str, label: Any) -> dict[str, Any]:
    return {"address": address, "engine": {"refused_while": label}}


def _press(model: Any, command: str) -> None:
    model.set({command: 1.0})
    engine.client_write(model, {command: 1.0}, T0)


def _bits(model: Any) -> tuple[float, ...]:
    read = model.get(list(STATES))
    return tuple(read[name] for name in STATES)


# -- discovery ---------------------------------------------------------------------


class TestEntryPoint:
    def test_group_loads_the_module(self):
        loaded = entry_points(group=ENGINE_GROUP)["ladder"].load()
        assert loaded is importlib.import_module("osprey.simulation.engines.ladder")

    def test_satisfies_the_contract(self):
        assert isinstance(engine, EnginePlugin)

    def test_states_the_time_contract_and_the_input_names(self):
        for name in (*TIME_CONTRACT, "describe_input", "take_inputs"):
            assert callable(getattr(engine, name)), name

    def test_starts_values_without_a_deck(self):
        assert engine.deckless_start_values is True

    def test_the_plug_in_and_the_model_state_the_same_bit_words(self):
        assert engine.BITS == ladder_model.BITS

    def test_import_leaves_lume_unloaded(self):
        code = (
            "import sys\n"
            "import osprey.simulation.engines.ladder\n"
            "loaded = [m for m in ('lume', 'lume.model', 'numpy') if m in sys.modules]\n"
            "assert not loaded, loaded\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stderr


# -- describe ----------------------------------------------------------------------


def test_a_command_is_a_setpoint_with_the_command_mark():
    description = engine.describe(_wiring()[0])
    assert description == {
        "engine_role": "setpoint",
        "plane": None,
        "refresh": "pass",
        "kind": "command",
        "marks": ["command"],
    }


def test_a_state_is_an_output_refreshed_by_event():
    description = engine.describe(_wiring()[2])
    assert description == {
        "engine_role": "output",
        "plane": None,
        "refresh": "event",
        "kind": "state",
    }


@pytest.mark.parametrize(
    ("block", "text"),
    [
        (None, "no engine block"),
        ({"rung": "run"}, "signal"),
        ({"rung": "run", "signal": "bit"}, "signal 'bit'"),
        ({"signal": "state"}, "name of its rung"),
        ({"rung": 3, "signal": "state"}, "name of its rung"),
        ({"rung": "run", "signal": "state", "offset_s": 1}, "takes no offset_s"),
    ],
)
def test_describe_refuses_naming_the_address(block: Any, text: str):
    record = {"id": f"{MODEL}/x", "reads": [{"address": "x"}], "engine": block}
    with pytest.raises(ValueError, match=text) as refusal:
        engine.describe(record)
    assert str(refusal.value).startswith("x: ")


# -- inputs ------------------------------------------------------------------------


@pytest.mark.parametrize(("label", "read"), [("Local", "Local"), (0, 0.0), (2.5, 2.5)])
def test_an_input_states_the_label_it_refuses_under(label: Any, read: Any):
    assert engine.describe_input(_input("mode", label)) == {"refused_while": read}


@pytest.mark.parametrize(
    "block",
    [
        None,
        {},
        {"signal": "shot"},
        {"refused_while": "Local", "also": 1},
        {"refused_while": True},
        {"refused_while": ""},
        {"refused_while": None},
        {"refused_while": ["Local"]},
    ],
)
def test_an_input_with_any_other_engine_block_is_refused(block: Any):
    with pytest.raises(ValueError, match="refused_while"):
        engine.describe_input({"address": "mode", "engine": block})


def test_a_press_does_nothing_while_a_delivered_input_reads_its_label():
    model = engine.build(MODEL, _wiring(), None, SETTINGS)
    mode, permit = _input("mode", "Local"), _input("permit", 0)
    engine.take_inputs(model, [(mode, "Local"), (permit, 1.0)], T0, baseline=True)
    _press(model, "run:cmd")
    assert _bits(model) == (1.0, 0.0)
    engine.take_inputs(model, [(mode, "Remote"), (permit, 0)], T0, baseline=False)
    _press(model, "run:cmd")
    assert _bits(model) == (1.0, 0.0)
    engine.take_inputs(model, [(permit, 1)], T0, baseline=False)
    _press(model, "run:cmd")
    assert _bits(model) == (1.0, 1.0)


# -- start values ------------------------------------------------------------------


def test_every_command_starts_at_zero_and_no_state_has_a_start_value():
    assert engine.start_values(None, _wiring(), SETTINGS) == {
        "off:cmd": 0.0,
        "standby:cmd": 0.0,
        "run:cmd": 0.0,
    }


def test_a_listed_rung_may_have_one_signal_alone():
    wiring = [r for r in _wiring() if record_addresses(r)[0] != "run:cmd"]
    assert set(engine.start_values(None, wiring, SETTINGS)) == {"off:cmd", "standby:cmd"}


def test_a_record_describe_refuses_stops_the_build_on_the_record():
    wiring = [*_wiring(), _record("x", rung="run", signal="bit")]
    with pytest.raises(FacilityBuildError) as stop:
        engine.start_values(None, wiring, SETTINGS)
    assert stop.value.kind == "engine-invalid"
    assert (stop.value.record_kind, stop.value.record_id) == ("wiring", f"{MODEL}/x")


def _model_stop(wiring: Any, deck: Any, settings: Any) -> FacilityBuildError:
    with pytest.raises(FacilityBuildError) as stop:
        engine.start_values(deck, wiring, settings)
    assert stop.value.kind == "engine-invalid"
    assert (stop.value.record_kind, stop.value.record_id) == ("model", MODEL)
    with pytest.raises(FacilityBuildError):
        engine.build(MODEL, wiring, deck, settings)
    return stop.value


@pytest.mark.parametrize(
    ("settings", "text"),
    [
        (None, "no key ladder"),
        ({}, "no key ladder"),
        ({"ladder": "cumulative"}, "not a map"),
        (_settings(refused_while={}), "unknown keys refused_while"),
        ({"ladder": {"bits": "cumulative"}}, "non-empty list of rungs"),
        (_settings(rungs=[]), "non-empty list of rungs"),
        (_settings(rungs="off"), "non-empty list of rungs"),
        (_settings(rungs=[False, "standby", "run"]), "every rung is a name"),
        (_settings(rungs=["off", "standby", "run", "off"]), "rung off is stated twice"),
        ({"ladder": {"rungs": RUNGS}}, "bits must be one of cumulative, one_of"),
        (_settings(bits="both"), "bits must be one of cumulative, one_of"),
        (_settings(start=2), "start names no rung"),
        (_settings(start="nowhere"), "start names no rung"),
        (_settings(rungs=["off", "standby"]), "names rung run; the settings state off, standby"),
        (_settings(rungs=[*RUNGS, "beyond"]), "rung beyond has neither a command nor a state"),
    ],
)
def test_settings_the_engine_cannot_read_stop_the_build_on_the_model(settings: Any, text: str):
    assert text in _model_stop(_wiring(), None, settings).detail


def test_a_deck_stops_the_build_on_the_model():
    assert "reads no deck" in _model_stop(_wiring(), "decks/x.json", SETTINGS).detail


@pytest.mark.parametrize("signal", ["command", "state"])
def test_a_rung_with_two_records_of_one_signal_stops_the_build(signal: str):
    wiring = [*_wiring(), _record("again", rung="run", signal=signal)]
    detail = _model_stop(wiring, None, SETTINGS).detail
    assert f"rung run has more than one {signal}" in detail
    assert "again" in detail


def test_locate_and_prepare_refuse():
    for call in (
        lambda: engine.locate(None, "Q1", model=MODEL),
        lambda: engine.prepare(None, SETTINGS, model=MODEL),
    ):
        with pytest.raises(FacilityBuildError) as stop:
            call()
        assert stop.value.kind == "engine-invalid"


# -- build -------------------------------------------------------------------------


def test_the_rungs_are_in_the_order_the_settings_state_whatever_the_wirings():
    model = engine.build(MODEL, _wiring(), None, _settings())
    assert _bits(model) == (0.0, 0.0)
    _press(model, "run:cmd")
    assert _bits(model) == (1.0, 1.0)
    _press(model, "standby:cmd")
    assert _bits(model) == (1.0, 0.0)
    _press(model, "off:cmd")
    assert _bits(model) == (0.0, 0.0)


def test_the_build_starts_on_the_start_rung():
    model = engine.build(MODEL, _wiring(), None, SETTINGS)
    assert model.rung == "standby"
    assert _bits(model) == (1.0, 0.0)


def test_one_of_sets_the_pressed_rungs_bit_alone():
    model = engine.build(MODEL, _wiring(), None, _settings(bits="one_of", start="run"))
    assert _bits(model) == (0.0, 1.0)
    _press(model, "standby:cmd")
    assert _bits(model) == (1.0, 0.0)


def test_an_active_or_default_command_value_is_held_and_presses_nothing():
    wiring = _wiring()
    wiring[3]["default"] = 1.0
    model = engine.build(MODEL, wiring, None, SETTINGS, active={"run:cmd": 1.0})
    assert model.get(["standby:cmd", "run:cmd"]) == {"standby:cmd": 1.0, "run:cmd": 1.0}
    assert _bits(model) == (1.0, 0.0)


def test_an_active_key_that_is_no_command_is_refused():
    with pytest.raises(ValueError, match="run:on"):
        engine.build(MODEL, _wiring(), None, SETTINGS, active={"run:on": 1.0})


def test_the_time_contract_delegates_to_the_model():
    model = engine.build(MODEL, _wiring(), None, SETTINGS)
    engine.advance(model, T0)
    assert engine.next_deadline(model) is None
    _press(model, "run:cmd")
    assert engine.emitted(model) == ["run:on"]
    assert engine.emitted(model) == []
