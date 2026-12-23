"""A command's seed states ``momentary``: a written value falls back after a stated time.

A command channel's seed ``momentary: {for_s}`` makes the simulated command
read each written value for ``for_s`` seconds, then its ``nominal`` again, as
a momentary record does. A clean build carries the statement into the
simulator view, and the simulator plays it from the instant of each write.
Each stop the build makes on a broken statement is a case of
``test_build_stops.py``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.view import BEHAVIOURS_FILE, SimulatorView, ViewSchemaError
from tests.facility.served_tree import served_tree

#: A bool command with the status its write echoes into, and an int command alone.
PRESS, PRESSED = "C:PRESS", "C:PRESSED"
COUNT = "N:CMD"
SWITCH = {"value_type": "bool", "options": ["OFF", "ON"]}
FOR_S = 0.5
T0 = 1_000.0


def _view(root: Path, **changes: dict[str, Any]) -> Path:
    """A served tree whose two commands state ``momentary``; ``changes`` edit by address."""
    channels: dict[str, dict[str, Any]] = {
        PRESS: {
            "signal": "power_on_command",
            "simulation": {"momentary": {"for_s": FOR_S}},
            **SWITCH,
        },
        PRESSED: dict(SWITCH),
        COUNT: {
            "signal": "reset_command",
            "value_type": "int",
            "simulation": {"momentary": {"for_s": FOR_S}},
        },
    }
    for address, change in changes.items():
        channels[address].update(change)
    return served_tree(root, {PRESS: PRESSED, COUNT: None}, channels=channels)


class _Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def composite(tmp_path: Path, clock: _Clock) -> Composite:
    view = SimulatorView(_view(tmp_path))
    return Composite(view, state_dir=tmp_path / "state", clock=clock, model_log=False)


def _after(seconds: float) -> float:
    return T0 + seconds


# --- the view --------------------------------------------------------------------


def test_the_view_carries_the_statement(tmp_path: Path) -> None:
    seeds = SimulatorView(_view(tmp_path)).document(BEHAVIOURS_FILE)["behaviours"]

    assert seeds[PRESS] == {"momentary": {"for_s": FOR_S}}
    assert seeds[COUNT] == {"momentary": {"for_s": FOR_S}}


@pytest.mark.parametrize(
    ("momentary", "refusal"),
    [
        ({}, "it is not {for_s}"),
        ({"for_s": 0}, "for_s 0 is not a number above zero"),
        ({"for_s": True}, "for_s True is not a number above zero"),
    ],
)
def test_the_reader_refuses_a_broken_statement(
    tmp_path: Path, momentary: dict[str, Any], refusal: str
) -> None:
    import json

    path = _view(tmp_path)
    document = json.loads((path / BEHAVIOURS_FILE).read_text(encoding="utf-8"))
    document["behaviours"][PRESS]["momentary"] = momentary
    (path / BEHAVIOURS_FILE).write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ViewSchemaError, match="states `momentary`, but ") as refused:
        SimulatorView(path).document(BEHAVIOURS_FILE)
    assert refusal in str(refused.value)


# --- the simulator ---------------------------------------------------------------


def test_a_written_value_is_read_until_the_stated_time(composite: Composite, clock: _Clock) -> None:
    composite.write({PRESS: "ON"})
    pressed = composite.get(PRESS)
    clock.now = math.nextafter(_after(FOR_S), -math.inf)
    still = composite.get(PRESS)
    clock.now = _after(FOR_S)

    assert (pressed, still, composite.get(PRESS)) == ("ON", "ON", "OFF")


def test_a_second_write_starts_the_time_again(composite: Composite, clock: _Clock) -> None:
    composite.write({PRESS: "ON"})
    clock.now = _after(0.4)
    composite.write({PRESS: "ON"})
    clock.now = _after(0.8)
    held = composite.get(PRESS)
    clock.now = _after(0.9)

    assert (held, composite.get(PRESS)) == ("ON", "OFF")


def test_an_int_command_falls_back_to_its_nominal(composite: Composite, clock: _Clock) -> None:
    composite.write({COUNT: 3})
    written = composite.get(COUNT)
    clock.now = _after(FOR_S)

    assert (written, composite.get(COUNT)) == (3, 0)


def test_a_stated_nominal_is_what_the_command_falls_back_to(tmp_path: Path, clock: _Clock) -> None:
    seed = {"start": "ON", "momentary": {"for_s": FOR_S}}
    view = SimulatorView(_view(tmp_path, **{PRESS: {"simulation": seed}}))
    composite = Composite(view, state_dir=tmp_path / "state", clock=clock, model_log=False)

    composite.write({PRESS: "OFF"})
    written = composite.get(PRESS)
    clock.now = _after(FOR_S)

    assert (written, composite.get(PRESS)) == ("OFF", "ON")


def test_the_status_keeps_what_the_write_echoed(composite: Composite, clock: _Clock) -> None:
    composite.write({PRESS: "ON"})
    clock.now = _after(FOR_S)

    assert composite.get([PRESS, PRESSED]) == {PRESS: "OFF", PRESSED: "ON"}


def test_the_held_value_falls_back_with_the_read(composite: Composite, clock: _Clock) -> None:
    composite.write({PRESS: "ON"})
    held = composite.held([PRESS])[PRESS]
    clock.now = _after(FOR_S)

    assert (held, composite.held([PRESS])[PRESS]) == ("ON", "OFF")


def test_a_reset_ends_the_time(composite: Composite) -> None:
    composite.write({PRESS: "ON"})
    composite.reset()

    assert composite.get(PRESS) == "OFF"


def test_a_restored_value_is_held(composite: Composite, clock: _Clock) -> None:
    """Only a client's write starts the time: a value put back stays."""
    composite.restore({PRESS: "ON"})
    clock.now = _after(10 * FOR_S)

    assert composite.get(PRESS) == "ON"


def test_a_replayed_write_falls_back_from_the_instant_it_was_written(
    composite: Composite, clock: _Clock
) -> None:
    clock.now = _after(0.3)
    composite.replay([(PRESS, "ON", T0)])
    running = composite.get(PRESS)
    clock.now = _after(FOR_S)

    assert (running, composite.get(PRESS)) == ("ON", "OFF")


def test_a_replayed_write_without_an_instant_is_held(composite: Composite, clock: _Clock) -> None:
    composite.replay([(PRESS, "ON", None)])
    clock.now = _after(10 * FOR_S)

    assert composite.get(PRESS) == "ON"
