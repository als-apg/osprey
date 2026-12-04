"""The state ladder: what a press sets and clears, and when it does nothing."""

from __future__ import annotations

import pytest

from osprey.simulation.engines.ladder_model import CUMULATIVE, ONE_OF, LadderModel, Rung

T0 = 1024.0

RUNGS = (
    Rung("off", command="off:cmd"),
    Rung("standby", command="standby:cmd", state="standby:on"),
    Rung("ready", state="ready:on"),
    Rung("run", command="run:cmd", state="run:on"),
)
STATES = ("standby:on", "ready:on", "run:on")
COMMANDS = ("off:cmd", "standby:cmd", "run:cmd")


def _ladder(bits: str = CUMULATIVE, start: str | None = None, **kwargs) -> LadderModel:
    return LadderModel(rungs=RUNGS, bits=bits, start=start, **kwargs)


def _deliver(model: LadderModel, **values) -> None:
    """Deliver the refusal channels ``mode`` (refuses under Local) and ``permit`` (under 0)."""
    labels = {"mode": "Local", "permit": 0}
    model.take_inputs((name, labels[name], value) for name, value in values.items())


def _press(model: LadderModel, command: str, value: float = 1.0, t_s: float = T0) -> None:
    model.set({command: value})
    model.client_write({command: value}, t_s)


def _bits(model: LadderModel) -> tuple[float, ...]:
    read = model.get(list(STATES))
    return tuple(read[name] for name in STATES)


# -- variables and start -----------------------------------------------------------


def test_commands_are_writable_and_states_are_not():
    variables = _ladder().supported_variables
    assert set(variables) == {*COMMANDS, *STATES}
    assert all(not variables[name].read_only for name in COMMANDS)
    assert all(variables[name].read_only for name in STATES)


def test_without_a_start_no_bit_is_set_and_every_command_reads_zero():
    model = _ladder()
    assert _bits(model) == (0.0, 0.0, 0.0)
    assert model.get(list(COMMANDS)) == dict.fromkeys(COMMANDS, 0.0)


@pytest.mark.parametrize(
    ("bits", "start", "expected"),
    [
        (CUMULATIVE, "off", (0.0, 0.0, 0.0)),
        (CUMULATIVE, "ready", (1.0, 1.0, 0.0)),
        (CUMULATIVE, "run", (1.0, 1.0, 1.0)),
        (ONE_OF, "ready", (0.0, 1.0, 0.0)),
        (ONE_OF, "run", (0.0, 0.0, 1.0)),
    ],
)
def test_the_start_rung_sets_the_start_bits(bits: str, start: str, expected: tuple[float, ...]):
    assert _bits(_ladder(bits, start)) == expected


# -- a press -----------------------------------------------------------------------


def test_a_cumulative_press_sets_its_bit_and_every_bit_below():
    model = _ladder()
    _press(model, "run:cmd")
    assert _bits(model) == (1.0, 1.0, 1.0)


def test_a_cumulative_press_clears_the_bits_above():
    model = _ladder(start="run")
    _press(model, "standby:cmd")
    assert _bits(model) == (1.0, 0.0, 0.0)
    _press(model, "off:cmd")
    assert _bits(model) == (0.0, 0.0, 0.0)


def test_a_one_of_press_sets_its_bit_alone():
    model = _ladder(ONE_OF, start="standby")
    _press(model, "run:cmd")
    assert _bits(model) == (0.0, 0.0, 1.0)
    _press(model, "off:cmd")
    assert _bits(model) == (0.0, 0.0, 0.0)


def test_a_write_of_zero_presses_nothing():
    model = _ladder(start="standby")
    _press(model, "run:cmd", 0.0)
    assert _bits(model) == (1.0, 0.0, 0.0)


def test_several_commands_in_one_write_end_at_the_highest():
    model = _ladder()
    values = {"run:cmd": 1.0, "standby:cmd": 1.0}
    model.set(values)
    model.client_write(values, T0)
    assert _bits(model) == (1.0, 1.0, 1.0)


def test_a_command_reads_what_was_written():
    model = _ladder()
    _press(model, "run:cmd")
    assert model.get(["run:cmd"]) == {"run:cmd": 1.0}


def test_set_alone_starts_nothing():
    model = _ladder()
    model.set({"run:cmd": 1.0})
    assert _bits(model) == (0.0, 0.0, 0.0)


def test_a_write_of_a_channel_that_is_no_command_presses_nothing():
    model = _ladder()
    model.client_write({"elsewhere": 1.0}, T0)
    assert _bits(model) == (0.0, 0.0, 0.0)


# -- refusal -----------------------------------------------------------------------


def test_a_press_does_nothing_while_a_refusal_channel_reads_its_label():
    model = _ladder(start="standby")
    _deliver(model, mode="Local", permit=1.0)
    _press(model, "run:cmd")
    assert _bits(model) == (1.0, 0.0, 0.0)
    _deliver(model, mode="Remote", permit=0.0)
    _press(model, "run:cmd")
    assert _bits(model) == (1.0, 0.0, 0.0)


def test_a_press_goes_through_once_no_refusal_channel_reads_its_label():
    model = _ladder(start="standby")
    _deliver(model, mode="Local", permit=1.0)
    _press(model, "run:cmd")
    _deliver(model, mode="Remote")
    _press(model, "run:cmd")
    assert _bits(model) == (1.0, 1.0, 1.0)


def test_with_no_refusal_channel_delivered_nothing_is_refused():
    model = _ladder()
    _press(model, "run:cmd")
    assert _bits(model) == (1.0, 1.0, 1.0)


def test_a_refused_press_changes_no_state_it_already_holds():
    model = _ladder(start="run")
    _deliver(model, mode="Local")
    _press(model, "off:cmd")
    assert _bits(model) == (1.0, 1.0, 1.0)


# -- events, time and reset --------------------------------------------------------


def test_emitted_names_the_state_channels_a_press_changed_once():
    model = _ladder(start="standby")
    _press(model, "run:cmd")
    assert model.emitted() == ["ready:on", "run:on"]
    assert model.emitted() == []
    _press(model, "run:cmd")
    assert model.emitted() == []


def test_the_ladder_has_no_deadline():
    model = _ladder()
    model.advance(T0)
    assert model.next_deadline() is None


def test_reset_returns_to_the_start_and_keeps_what_the_refusal_channels_read():
    model = _ladder(start="standby", held={"off:cmd": 1.0})
    _deliver(model, mode="Remote")
    _press(model, "run:cmd")
    _deliver(model, mode="Local")
    model.reset()
    assert _bits(model) == (1.0, 0.0, 0.0)
    assert model.get(["run:cmd", "off:cmd"]) == {"run:cmd": 0.0, "off:cmd": 1.0}
    assert model.emitted() == []
    assert model.refused


def test_a_held_command_value_presses_nothing():
    model = _ladder(start="standby", held={"run:cmd": 1.0})
    assert _bits(model) == (1.0, 0.0, 0.0)
    assert model.get(["run:cmd"]) == {"run:cmd": 1.0}


def test_the_same_calls_give_the_same_values():
    first, second = _ladder(ONE_OF), _ladder(ONE_OF)
    for model in (first, second):
        _press(model, "standby:cmd")
        _press(model, "run:cmd", t_s=T0 + 1)
    assert _bits(first) == _bits(second)


# -- construction ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "text"),
    [
        ({"bits": "both"}, "bits"),
        ({"start": "nowhere"}, "nowhere"),
        ({"rungs": ()}, "no rung"),
        ({"rungs": (Rung("a", state="s"), Rung("a", command="c"))}, "twice"),
        ({"rungs": (Rung("a"),)}, "neither"),
        ({"rungs": (Rung("a", state="s"), Rung("b", state="s"))}, "s"),
        ({"held": {"standby:on": 1}}, "standby:on"),
    ],
)
def test_construction_refuses(kwargs: dict, text: str):
    arguments = {"rungs": RUNGS, "bits": CUMULATIVE, "start": None, **kwargs}
    with pytest.raises(ValueError, match=text):
        LadderModel(**arguments)
