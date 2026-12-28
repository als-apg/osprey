"""Shots on a line: a single-pass model with a turn-by-turn block.

The bunch passes a line once, so its records differ from a ring's: nothing
circulates after the last tracked turn. The line is built here, short enough
that a shot takes milliseconds, and its noise is zero unless a case states it,
so a sample with beam and one without differ exactly.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import at
import numpy as np
import pytest

from osprey.simulation.engines import pyat as engine
from osprey.simulation.engines import pyat_turns
from osprey.simulation.engines.pyat_errors import error_variables
from osprey.simulation.engines.pyat_turn_settings import SHOT_SIGNALS
from osprey.simulation.engines.pyat_turn_state import ShotStatus
from osprey_facility.errors import FacilityBuildError

MODEL = "LINE"
TRIGGER = 40
SAMPLES = 45
FLOOR = 0.01
CHARGE = 2.0
LAUNCH_X = 1.0e-3

SHOT_INPUT = "SRC:SHOT:COUNT"
CHARGE_INPUT = "SRC:CHARGE"

MONITORS = ("BPM1", "BPM2", "BPM3")
ARM = {name: f"LINE:{name}:ARM" for name in MONITORS}
ARMED = {name: f"LINE:{name}:ARMED" for name in MONITORS}
X = {name: f"LINE:{name}:TBT:X" for name in MONITORS}
Y = {name: f"LINE:{name}:TBT:Y" for name in MONITORS}
SUM = {name: f"LINE:{name}:TBT:SUM" for name in MONITORS}
TURNS_TRACKED = "LINE:TBT:TURNS"
TURNS_SURVIVED = "LINE:TBT:SURVIVED"
MONITORS_REACHED = "LINE:TBT:REACHED"
SHOT_STATUS = "LINE:TBT:STATUS"
READ_OUTS = [TURNS_TRACKED, TURNS_SURVIVED, MONITORS_REACHED, SHOT_STATUS]

WORD = "LINE:BPM1:WORD"
STARTED, COMPLETED = "LINE:BPM1:TBT:STARTED", "LINE:BPM1:TBT:COMPLETED"
TORO1 = "LINE:TORO1:CHARGE"
TORO2 = "LINE:TORO2:CHARGE"

PICKUP: dict[str, Any] = {
    "shape": "round",
    "radius": 0.016,
    "buttons": [45.0, 135.0, 225.0, 315.0],
    "half_width": 14.0,
    "x": {"plus": [1, 4], "minus": [2, 3]},
    "y": {"plus": [1, 2], "minus": [3, 4]},
}


@pytest.fixture(scope="module")
def deck(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The line: three monitors, two markers, two quadrupoles and a corrector, between drifts."""
    line = at.Lattice(
        [
            at.Marker("START"),
            at.Corrector("COR1", 0.0, [0.0, 0.0]),
            at.Drift("D1", 1.0),
            at.Monitor("BPM1"),
            at.Quadrupole("Q1", 0.2, 0.5),
            at.Drift("D2", 1.0),
            at.Marker("TORO1"),
            at.Drift("D3", 1.0),
            at.Monitor("BPM2"),
            at.Quadrupole("Q2", 0.2, -0.5),
            at.Drift("D4", 1.0),
            at.Marker("TORO2"),
            at.Drift("D5", 1.0),
            at.Monitor("BPM3"),
        ],
        energy=2.0e9,
        periodicity=1,
    )
    path = tmp_path_factory.mktemp("line") / "LINE.json"
    at.save_json(line, str(path))
    return path


def record(
    signal: str,
    *addresses: str,
    element: str | None = None,
    write: bool = False,
    channel: dict[str, Any] | None = None,
    **words: Any,
) -> dict[str, Any]:
    """One wiring record; ``words`` stand beside the signal, ``channel`` on each entry."""
    entries: list[dict[str, Any]] = [
        {"address": address, **(channel or {})} for address in addresses
    ]
    if write:
        entries = [{**entry, "default": 0.0} for entry in entries]
    made: dict[str, Any] = {
        "id": f"{MODEL}/{addresses[0]}",
        "inputs" if write else "reads": entries,
        "engine": {"signal": signal, **words},
    }
    return made if element is None else {**made, "element": element}


def wiring() -> list[dict[str, Any]]:
    """Every monitor's records and the read-outs of the shot."""
    records = []
    for name in MONITORS:
        records += [
            record("arm", ARM[name], element=name, write=True),
            record("armed", ARMED[name], element=name),
            record("turn_x", X[name], element=name),
            record("turn_y", Y[name], element=name),
            record("turn_sum", SUM[name], element=name),
        ]
    signals = ("turns_tracked", "turns_survived", "monitors_reached", "shot_status")
    return records + [
        record(signal, address) for signal, address in zip(signals, READ_OUTS, strict=True)
    ]


def charges() -> list[dict[str, Any]]:
    """A charge record at each of the line's two markers."""
    return [
        record("element_charge", TORO1, element="TORO1"),
        record("element_charge", TORO2, element="TORO2"),
    ]


#: What a served entry says of a whole-number channel, and of a labelled one.
INT: dict[str, Any] = {"value_type": "int"}
SWITCH: dict[str, Any] = {"value_type": "bool", "options": ["Disarm", "Arm"]}


def word(channel: dict[str, Any] | None = INT, **words: Any) -> dict[str, Any]:
    """The first monitor's status word."""
    return record("armed_word", WORD, element="BPM1", channel=channel, **words)


def count(channel: dict[str, Any] | None = INT) -> dict[str, Any]:
    """The first monitor's record count, read by two channels."""
    return record("record_count", STARTED, COMPLETED, element="BPM1", channel=channel)


FAULT = {name: f"SIM:{name}:FAULT" for name in (*MONITORS, "TORO1", "TORO2")}


def faults(*elements: str) -> list[dict[str, Any]]:
    """A shot fault per element, every monitor's and both charges' when none is named."""
    return [
        record("shot_fault", FAULT[name], element=name, write=True) for name in elements or FAULT
    ]


def switched(channel: dict[str, Any] = SWITCH) -> list[dict[str, Any]]:
    """The line's records with the first monitor's arm on a bool channel."""
    arm = record("arm", ARM["BPM1"], element="BPM1", write=True, channel=channel)
    return [arm, *wiring()[1:]]


#: How the deck is solved as a line, and as one cell of a ring.
LINE: dict[str, Any] = {
    "solve": "single_pass",
    "twiss_in": {"beta": [10.0, 10.0], "alpha": [0.0, 0.0]},
}
RING: dict[str, Any] = {"solve": "periodic"}


def settings(solve: dict[str, Any] = LINE, **block: Any) -> dict[str, Any]:
    """The line's settings: one turn into a longer record, no noise; ``block`` wins."""
    return {
        "pyat": {
            **solve,
            "turn_by_turn": {
                "injection_element": "START",
                "turns": 1,
                "trigger_sample": TRIGGER,
                "samples": SAMPLES,
                "particles": 4,
                "launch": {"x": LAUNCH_X},
                "jitter": {"x": 0.0, "y": 0.0},
                "position_noise": 0.0,
                "sum_noise": 0.0,
                "sum_floor": FLOOR,
                "floor_noise": 1.0e-3,
                **block,
            },
        }
    }


class Line:
    """A built line and the shots delivered to it."""

    def __init__(
        self,
        deck: Path,
        records: list[dict[str, Any]] | None = None,
        active: dict[str, Any] | None = None,
        **block: Any,
    ) -> None:
        self.model = engine.build(
            MODEL, wiring() if records is None else records, deck, settings(**block), active or {}
        )
        self.count = 0.0
        self.t_s = 0.0
        engine.advance(self.model, self.t_s)
        self._deliver(CHARGE, baseline=True)

    def _deliver(self, charge: float, *, baseline: bool = False) -> None:
        self.t_s += 1.0
        inputs = [
            ({"address": SHOT_INPUT, "engine": {"signal": "shot"}}, self.count),
            ({"address": CHARGE_INPUT, "engine": {"signal": "charge"}}, charge),
        ]
        engine.take_inputs(self.model, inputs, self.t_s, baseline=baseline)
        engine.advance(self.model, self.t_s)

    def write(self, address: str, value: Any) -> list[str]:
        """Write as a client does; the names that changed."""
        self.t_s += 0.1
        self.model.set({address: value})
        engine.client_write(self.model, {address: value}, self.t_s)
        return engine.emitted(self.model)

    def arm(self, *monitors: str) -> None:
        for name in monitors or MONITORS:
            self.write(ARM[name], 1.0)

    def shoot(self, charge: float = CHARGE) -> list[str]:
        """Take one shot; the names it publishes."""
        self.count += 1.0
        self._deliver(charge)
        return engine.emitted(self.model)

    def step(self) -> list[str]:
        """Advance with nothing delivered; the names that changed."""
        self.t_s += 0.1
        engine.advance(self.model, self.t_s)
        return engine.emitted(self.model)

    def pass_at(self, t_s: float) -> list[str]:
        """Advance to ``t_s`` with nothing delivered; the names that changed."""
        self.t_s = t_s
        engine.advance(self.model, t_s)
        return engine.emitted(self.model)

    def read(self, address: str) -> Any:
        return self.model.get([address])[address]


@pytest.fixture
def line(deck: Path) -> Callable[..., Line]:
    """Build a line from records, an active scenario and keys of its block."""

    def build(*args: Any, **block: Any) -> Line:
        return Line(deck, *args, **block)

    return build


class TestTheTurnsOfALine:
    """A line tracks one turn and takes no other number; a ring takes any."""

    @staticmethod
    def _settings(solve: dict[str, Any], **block: Any) -> dict[str, Any]:
        return {"pyat": {**solve, "turn_by_turn": {"injection_element": "START", **block}}}

    @pytest.mark.parametrize(
        ("solve", "turns"), [(LINE, 1), (RING, 250), ({}, 250)], ids=["line", "ring", "unstated"]
    )
    def test_the_default(self, deck, solve, turns):
        block = engine.prepare(deck, self._settings(solve), model=MODEL).turn_by_turn
        assert (block.turns, block.samples) == (turns, block.trigger_sample + turns)

    @pytest.mark.parametrize("turns", [2, 250])
    def test_a_line_refuses_more_than_one(self, deck, turns):
        with pytest.raises(FacilityBuildError) as caught:
            engine.prepare(deck, self._settings(LINE, turns=turns), model=MODEL)
        assert caught.value.record_id == MODEL
        assert f"turn_by_turn.turns is {turns} on a single_pass model" in caught.value.detail
        assert "passes a line once" in caught.value.detail
        assert "set turns to 1 or leave it out" in caught.value.remedy

    def test_a_line_takes_the_one_it_states(self, deck):
        assert (
            engine.prepare(deck, self._settings(LINE, turns=1), model=MODEL).turn_by_turn.turns == 1
        )

    @pytest.mark.parametrize("turns", [1, 2, 500])
    def test_a_ring_takes_any(self, deck, turns):
        block = engine.prepare(deck, self._settings(RING, turns=turns), model=MODEL).turn_by_turn
        assert block.turns == turns


class TestTheStartOfALine:
    """A shot starts at a line's first element; on a ring it starts at any."""

    @pytest.mark.parametrize("element", ["COR1", "TORO1", "BPM3"])
    def test_a_line_refuses_any_other_element(self, line, element):
        with pytest.raises(FacilityBuildError) as caught:
            line(injection_element=element)
        assert caught.value.record_id == MODEL
        assert f"injection_element {element} is not the first element" in caught.value.detail
        assert "wrap around from the line's end to the monitors upstream" in caught.value.detail
        assert f"cut the deck to start at {element}" in caught.value.remedy

    @pytest.mark.parametrize("solve", [RING, {}], ids=["ring", "unstated"])
    def test_a_ring_starts_anywhere_and_reads_the_monitors_upstream(self, line, solve):
        shot = line(solve=solve, injection_element="TORO1")
        shot.arm()
        shot.shoot()
        assert shot.read(MONITORS_REACHED) == 3.0
        assert shot.read(SUM["BPM1"])[TRIGGER] == pytest.approx(CHARGE, rel=1e-3)


class TestTheRecordAfterTheBunch:
    """A line's record shows the bunch on the turns tracked and nowhere else."""

    @pytest.mark.parametrize("block", [{}, {"pickup": PICKUP}], ids=["plain", "pickup"])
    def test_one_sample_shows_the_beam(self, line, block):
        shot = line(**block)
        shot.arm()
        shot.shoot()
        for name in MONITORS:
            total = shot.read(SUM[name])
            assert total.shape == (SAMPLES,)
            assert total[TRIGGER] == pytest.approx(CHARGE, rel=1e-3)
            np.testing.assert_array_equal(np.delete(total, TRIGGER), FLOOR)

    def test_the_other_samples_read_the_floors_noise(self, line):
        shot = line()
        shot.arm("BPM1")
        shot.shoot()
        x = shot.read(X["BPM1"])
        assert x[TRIGGER] == pytest.approx(LAUNCH_X)
        after = x[TRIGGER + 1 :]
        assert np.all(np.isfinite(after)) and len(set(after)) == len(after)
        assert not np.any(np.isclose(after, LAUNCH_X))

    def test_a_record_of_the_tracked_turns_alone_reads_the_same(self, line):
        short, long = line(samples=TRIGGER + 1), line()
        for shot in (short, long):
            shot.arm("BPM2")
            shot.shoot()
        for name in (X["BPM2"], Y["BPM2"], SUM["BPM2"]):
            np.testing.assert_array_equal(short.read(name), long.read(name)[: TRIGGER + 1])


class TestThePositionScale:
    """``position_scale`` states the arrays' unit and nothing else."""

    @staticmethod
    def _arrays(shot: Line) -> dict[str, np.ndarray]:
        shot.arm()
        shot.shoot()
        return {name: shot.read(name) for of in (X, Y, SUM) for name in of.values()}

    def test_a_scale_of_one_is_no_scale(self, line):
        plain, stated = self._arrays(line()), self._arrays(line(position_scale=1))
        for name, array in plain.items():
            np.testing.assert_array_equal(stated[name], array)

    def test_a_scale_multiplies_positions_noise_and_floor_and_not_the_sum(self, line):
        noisy = {"position_noise": 1.0e-5, "sum_noise": 0.01}
        plain = self._arrays(line(**noisy))
        scaled = self._arrays(line(**noisy, position_scale=1.0e9))
        for name in (*X.values(), *Y.values()):
            np.testing.assert_array_equal(scaled[name], plain[name] * 1.0e9)
        for name in SUM.values():
            np.testing.assert_array_equal(scaled[name], plain[name])

    def test_the_trajectory_response_stays_in_metres(self, deck):
        kick = {
            "id": "LINE/COR1:KICK",
            "inputs": [{"address": "LINE:COR1:KICK", "default": 0.0, "value_range": [-1, 1]}],
            "element": "COR1",
            "engine": {"attribute": "KickAngle", "index": 0},
        }
        records = [*wiring(), kick]

        def response(**block: Any) -> np.ndarray:
            matrix = engine.response_matrix(
                deck,
                records,
                settings(**block),
                ["LINE:COR1:KICK"],
                {"LINE:COR1:KICK": 1.0e-4},
                kind="trajectory",
            ).matrix
            return np.asarray(matrix)

        plain = response()
        assert np.any(plain != 0.0)
        np.testing.assert_array_equal(response(position_scale=1.0e9), plain)


#: A bunch about 3 mm wide, and a chamber at the second quadrupole that cuts it.
WIDE: dict[str, Any] = {
    "particles": 16,
    "emittance_x": 1.0e-6,
    "apertures": [{"element": "Q2", "x": 2.0e-3, "y": 0.05}],
}


class TestTheChargeAtAnElement:
    """``element_charge`` reads the charge a shot brings to its element."""

    @staticmethod
    def _count(monkeypatch: pytest.MonkeyPatch) -> list[int]:
        calls: list[int] = []
        track = pyat_turns.track_shot

        def counting(*args: Any, **kwargs: Any) -> Any:
            calls.append(kwargs["shot"])
            return track(*args, **kwargs)

        monkeypatch.setattr(pyat_turns, "track_shot", counting)
        return calls

    def test_it_reads_the_shots_charge_where_nothing_is_lost(self, line):
        shot = line([*wiring(), *charges()])
        assert (shot.read(TORO1), shot.read(TORO2)) == (0.0, 0.0)
        shot.arm()
        names = shot.shoot(1.5)
        assert (shot.read(TORO1), shot.read(TORO2)) == (1.5, 1.5)
        assert {TORO1, TORO2} <= set(names)

    def test_what_is_lost_between_two_elements_is_the_difference(self, line):
        shot = line([*wiring(), *charges()], **WIDE)
        shot.arm()
        shot.shoot()
        before, after = shot.read(TORO1), shot.read(TORO2)
        assert before == CHARGE
        assert 0.0 < after < before
        # The next monitor downstream sees the same loss.
        assert shot.read(SUM["BPM3"])[TRIGGER] == pytest.approx(after)

    def test_behind_the_loss_of_the_whole_beam_it_reads_zero(self, line):
        cut = [{"element": "Q2", "x": LAUNCH_X / 2, "y": 0.05}]
        shot = line([*wiring(), *charges()], apertures=cut)
        shot.shoot()
        assert (shot.read(TORO1), shot.read(TORO2)) == (CHARGE, 0.0)

    def test_it_reads_at_the_elements_entrance(self, line):
        # The chamber that stops the beam is the watched element's own.
        at_it, behind = "LINE:Q2:CHARGE", "LINE:D4:CHARGE"
        records = [
            *wiring(),
            record("element_charge", at_it, element="Q2"),
            record("element_charge", behind, element="D4"),
        ]
        shot = line(records, apertures=[{"element": "Q2", "x": LAUNCH_X / 2, "y": 0.05}])
        shot.shoot()
        assert (shot.read(at_it), shot.read(behind)) == (CHARGE, 0.0)

    def test_every_record_of_one_element_is_posted_with_the_shot(self, line):
        again = "LINE:TORO2:AGAIN"
        shot = line([*wiring(), *charges(), record("element_charge", again, element="TORO2")])
        for _ in range(2):
            assert {TORO1, TORO2, again} <= set(shot.shoot())

    @pytest.mark.parametrize("element", ["NOWHERE", "DRIFT"])
    def test_the_model_refuses_an_element_the_deck_holds_other_than_once(self, tmp_path, element):
        lattice = at.Lattice(
            [
                at.Marker("START"),
                at.Drift("DRIFT", 1.0),
                at.Monitor("BPM1"),
                at.Drift("DRIFT", 1.0),
            ],
            energy=2.0e9,
            periodicity=1,
        )
        path = tmp_path / "TWICE.json"
        at.save_json(lattice, str(path))
        records = [record("element_charge", TORO1, element=element)]
        with pytest.raises(ValueError, match=element):
            Line(path, records)

    def test_it_reads_the_first_turn(self, line):
        # A line has one turn; the same deck as a ring's one cell has a second.
        ring = {"solve": RING, "turns": 2, "launch": {"x": LAUNCH_X, "px": 1.0e-3}}
        shot = line([*wiring(), *charges()], **ring)
        cut = [{"element": "D1", "x": 5.0e-3, "y": 0.05}]
        lossy = line([*wiring(), *charges()], apertures=cut, **ring)
        for each in (shot, lossy):
            each.arm("BPM1")
            each.shoot()
        # On its second pass the drifted bunch meets the narrow first drift.
        assert shot.read(TURNS_SURVIVED) == 2.0
        assert lossy.read(TURNS_SURVIVED) == 1.0
        assert lossy.read(TORO1) == CHARGE

    def test_any_element_may_be_read_a_monitor_and_one_twice_included(self, line):
        again, start, monitor = "LINE:TORO2:AGAIN", "LINE:START:CHARGE", "LINE:BPM2:CHARGE"
        records = [
            *wiring(),
            *charges(),
            record("element_charge", again, element="TORO2"),
            record("element_charge", start, element="START"),
            record("element_charge", monitor, element="BPM2"),
        ]
        shot = line(records, **WIDE)
        shot.arm()
        shot.shoot()
        assert shot.read(start) == shot.read(monitor) == CHARGE
        assert shot.read(again) == shot.read(TORO2) < CHARGE
        assert shot.read(MONITORS_REACHED) == 3.0

    def test_the_monitors_read_the_same_with_and_without_it(self, line):
        plain, watched = line(**WIDE), line([*wiring(), *charges()], **WIDE)
        for shot in (plain, watched):
            shot.arm("BPM1", "BPM3")
            shot.shoot()
        for name in (*X.values(), *Y.values(), *SUM.values(), *ARMED.values(), *READ_OUTS):
            np.testing.assert_array_equal(watched.read(name), plain.read(name))
        assert watched.step() == plain.step() == [ARMED["BPM1"], ARMED["BPM3"]]

    def test_it_gives_its_element_no_error(self):
        assert error_variables([*wiring(), *charges()], settings()) == error_variables(
            wiring(), settings()
        )

    def test_a_shot_nobody_armed_for_is_tracked_for_it(self, line):
        shot = line([*wiring(), *charges()])
        names = shot.shoot()
        assert set(names) == {TORO1, TORO2, *READ_OUTS}
        assert [shot.read(name) for name in READ_OUTS] == [1.0, 0.0, 0.0, ShotStatus.TRACKED]
        assert shot.read(TORO2) == CHARGE
        assert not np.any(shot.read(SUM["BPM1"]))

    def test_without_it_a_shot_nobody_armed_for_is_not_tracked(self, line, monkeypatch):
        calls = self._count(monkeypatch)
        shot = line()
        assert shot.shoot() == []
        assert calls == []

    def test_an_unarmed_shots_names_are_due_until_they_are_taken(self, line):
        shot = line([*wiring(), *charges()])
        shot.count += 1.0
        shot._deliver(CHARGE)
        assert engine.next_deadline(shot.model) == shot.t_s
        engine.advance(shot.model, shot.t_s + 0.1)
        assert engine.next_deadline(shot.model) == shot.t_s
        assert TORO1 in engine.emitted(shot.model)
        assert engine.next_deadline(shot.model) is None
        assert shot.step() == []

    def test_a_shot_no_monitor_reads_is_tracked_for_its_first_turn_alone(self, line, monkeypatch):
        shot = line([*wiring(), *charges()], solve=RING, turns=4, **WIDE)
        turns: list[int] = []
        track = pyat_turns.track_shot

        def counting(*args: Any, **kwargs: Any) -> Any:
            turns.append(args[4])
            return track(*args, **kwargs)

        monkeypatch.setattr(pyat_turns, "track_shot", counting)
        shot.arm()
        shot.shoot()
        shot.step()
        read = [shot.read(TORO1), shot.read(TORO2)]
        assert (turns, shot.read(TURNS_TRACKED)) == ([4], 4.0)
        shot.shoot()
        assert (turns, shot.read(TURNS_TRACKED)) == ([4, 1], 1.0)
        assert [shot.read(TORO1), shot.read(TORO2)] == read
        assert 0.0 < read[1] < read[0]

    def test_a_monitor_armed_after_an_unarmed_shot_stays_armed(self, line):
        shot = line([*wiring(), *charges()])
        shot.count += 1.0
        shot._deliver(CHARGE)
        assert ARMED["BPM1"] in shot.write(ARM["BPM1"], 1.0)
        assert shot.step() == []
        assert shot.read(ARMED["BPM1"]) == 1.0

    def test_an_unarmed_shot_leaves_a_pending_drop_alone(self, line):
        shot = line([*wiring(), *charges()])
        shot.arm("BPM1")
        shot.count += 1.0
        shot._deliver(CHARGE)
        assert X["BPM1"] in shot.shoot(1.0)
        assert shot.read(SUM["BPM1"])[TRIGGER] == pytest.approx(CHARGE)
        assert shot.read(TORO1) == 1.0
        assert shot.step() == [ARMED["BPM1"]]

    def test_every_shot_publishes_it_also_at_the_same_value(self, line):
        shot = line([*wiring(), *charges()])
        for charge in (CHARGE, CHARGE, 0.0, 0.0):
            assert {TORO1, TORO2} <= set(shot.shoot(charge))
            assert shot.read(TORO1) == charge

    @pytest.mark.parametrize(
        ("error", "status"),
        [
            (pyat_turns.ShotSetupError("no bunch"), ShotStatus.NOT_SET_UP),
            (RuntimeError("the tracking broke"), ShotStatus.ERROR),
        ],
    )
    def test_an_untracked_shot_keeps_the_charge_and_publishes_none(
        self, line, monkeypatch, error, status
    ):
        shot = line([*wiring(), *charges()])
        shot.shoot(1.5)

        def failing(*args: Any, **kwargs: Any) -> Any:
            raise error

        monkeypatch.setattr(pyat_turns, "track_shot", failing)
        assert set(shot.shoot(1.0)) == set(READ_OUTS)
        assert shot.read(SHOT_STATUS) == status
        assert (shot.read(TORO1), shot.read(TORO2)) == (1.5, 1.5)

    def test_reset_returns_it_to_zero(self, line):
        shot = line([*wiring(), *charges()])
        shot.shoot()
        shot.model.reset()
        assert (shot.read(TORO1), shot.read(TORO2)) == (0.0, 0.0)
        assert engine.next_deadline(shot.model) is None

    def test_a_write_to_it_is_refused(self, line):
        with pytest.raises(Exception, match="read-only"):
            line(charges()).model.set({TORO1: 1.0})


class TestAShiftedDrift:
    """A drift shifted with its chamber takes part of the beam and does not steer it."""

    #: The chamber's half width and a shift that brings its wall to the axis.
    RADIUS = 0.0126

    def _shot(
        self, line: Callable[..., Line], shift: float, launch: float = 0.0, emittance: float = 1e-6
    ) -> Line:
        shot = line(
            [*wiring(), *charges()],
            {"D3/dx": shift},
            solve={**LINE, "error_elements": [{"element": "D3"}]},
            particles=400,
            emittance_x=emittance,
            twiss={"beta": [10.0, 10.0], "alpha": [0.0, 0.0], "dispersion": [0.0] * 4},
            launch={"x": launch},
            apertures=[{"element": "D3", "x": self.RADIUS, "y": 0.05}],
        )
        shot.arm()
        shot.shoot()
        return shot

    def _shares(self, shot: Line) -> list[float]:
        return [shot.read(SUM[name])[TRIGGER] / CHARGE for name in MONITORS]

    def test_it_takes_half_the_beam_with_its_wall_on_the_axis(self, line):
        clear, cut = self._shot(line, 0.0), self._shot(line, self.RADIUS)
        assert self._shares(clear) == pytest.approx([1.0, 1.0, 1.0], abs=0.02)
        before, *behind = self._shares(cut)
        assert before == pytest.approx(1.0)
        assert behind == pytest.approx([0.5, 0.5], abs=0.1)
        assert (cut.read(TORO1), cut.read(TORO2)) == pytest.approx((CHARGE, behind[1] * CHARGE))

    def test_a_beam_moved_off_the_wall_passes_and_one_moved_onto_it_does_not(self, line):
        away, onto = (self._shot(line, self.RADIUS, launch) for launch in (6.0e-3, -6.0e-3))
        assert self._shares(away)[1] > 0.9
        assert self._shares(onto)[1] < 0.1

    def test_it_does_not_steer(self, line):
        # A narrow beam clears the wall, so nothing but a kick could move it.
        clear, shifted = (self._shot(line, shift, LAUNCH_X, 0.0) for shift in (0.0, self.RADIUS))
        assert self._shares(shifted) == pytest.approx([1.0, 1.0, 1.0])
        for name in MONITORS:
            np.testing.assert_allclose(
                shifted.read(X[name])[TRIGGER], clear.read(X[name])[TRIGGER], atol=1e-12
            )


class TestTheStatusWord:
    """``armed_word`` is the monitor's armed flag as one bit of a word."""

    @pytest.mark.parametrize(
        ("words", "idle", "armed"),
        [
            ({"bit": 0}, 0, 1),
            ({"bit": 5}, 0, 32),
            ({"bit": 3, "background": 0b10010}, 0b10010, 0b11010),
            ({"bit": 30, "background": 1}, 1, 2**30 + 1),
        ],
    )
    def test_the_bit_follows_the_flag_over_the_background(self, line, words, idle, armed):
        shot = line([*wiring(), word(**words)])
        assert shot.read(WORD) == idle
        assert shot.write(ARM["BPM1"], 1.0) == [ARMED["BPM1"], WORD]
        assert (shot.read(WORD), shot.read(ARMED["BPM1"])) == (armed, 1.0)
        assert WORD not in shot.shoot()
        assert shot.read(WORD) == armed
        assert shot.step() == [ARMED["BPM1"], WORD]
        assert (shot.read(WORD), shot.read(ARMED["BPM1"])) == (idle, 0.0)

    def test_another_monitor_does_not_move_it(self, line):
        shot = line([*wiring(), word(bit=5)])
        assert shot.write(ARM["BPM2"], 1.0) == [ARMED["BPM2"]]
        assert shot.read(WORD) == 0

    def test_reset_returns_it_to_its_background(self, line):
        shot = line([*wiring(), word(bit=5, background=1)])
        shot.arm("BPM1")
        shot.model.reset()
        assert shot.read(WORD) == 1


class TestTheRecordCount:
    """``record_count`` rises once per shot its monitor recorded, after the arrays."""

    def test_it_rises_in_the_step_after_the_arrays(self, line):
        shot = line([*wiring(), count()])
        for recorded in (1, 2):
            shot.arm("BPM1", "BPM2")
            names = shot.shoot()
            assert X["BPM1"] in names and STARTED not in names and COMPLETED not in names
            assert shot.read(COMPLETED) == recorded - 1
            assert set(shot.step()) == {STARTED, COMPLETED, ARMED["BPM1"], ARMED["BPM2"]}
            assert (shot.read(STARTED), shot.read(COMPLETED)) == (recorded, recorded)
            assert shot.step() == []

    def test_a_shot_the_monitor_did_not_record_is_not_counted(self, line):
        shot = line([*wiring(), *charges(), count()])
        shot.arm("BPM2")
        shot.shoot()
        shot.step()
        shot.shoot()
        shot.step()
        assert shot.read(COMPLETED) == 0

    def test_a_shot_that_failed_is_a_record_of_zeros_and_counted(self, line, monkeypatch):
        def failing(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("the tracking broke")

        monkeypatch.setattr(pyat_turns, "track_shot", failing)
        shot = line([*wiring(), count()])
        shot.arm("BPM1")
        shot.shoot()
        shot.step()
        assert (shot.read(SHOT_STATUS), shot.read(COMPLETED)) == (ShotStatus.ERROR, 1)

    def test_a_monitor_disarmed_before_the_drop_counts_and_publishes_no_flag(self, line):
        shot = line([*wiring(), count()])
        shot.arm("BPM1")
        shot.count += 1.0
        shot._deliver(CHARGE)
        assert ARMED["BPM1"] in shot.write(ARM["BPM1"], 0.0)
        assert shot.step() == [STARTED, COMPLETED]
        assert shot.read(COMPLETED) == 1

    def test_reset_returns_it_to_zero(self, line):
        shot = line([*wiring(), count()])
        shot.arm("BPM1")
        shot.shoot()
        shot.step()
        shot.model.reset()
        assert shot.read(COMPLETED) == 0


class TestTheChannelsTypes:
    """A record reads as its channel holds it: a whole number, a float or a label."""

    def test_a_whole_number_channel_reads_whole_numbers(self, line):
        records = [
            {**each, "reads": [{**entry, **INT} for entry in each["reads"]]}
            if each["engine"]["signal"] in ("armed", *SHOT_SIGNALS)
            else each
            for each in wiring()
        ]
        shot = line([*records, word(bit=5), count()])
        names = (ARMED["BPM1"], WORD, COMPLETED, *READ_OUTS)
        for _ in range(2):
            assert {type(shot.read(name)) for name in names} == {int}
            shot.arm("BPM1")
            assert shot.read(ARMED["BPM1"]) == 1
            shot.shoot()
        assert shot.read(WORD) & 1 << 5

    def test_a_float_channel_reads_floats(self, line):
        shot = line([*wiring(), word(None, bit=5), count(None)])
        shot.arm("BPM1")
        shot.shoot()
        assert (type(shot.read(WORD)), shot.read(WORD)) == (float, 32.0)
        shot.step()
        assert (type(shot.read(COMPLETED)), shot.read(COMPLETED)) == (float, 1.0)

    @pytest.mark.parametrize("value", ["Arm", True, 1, 1.0])
    def test_a_switch_arms_by_label_boolean_or_number(self, line, value):
        shot = line(switched())
        assert shot.read(ARM["BPM1"]) == "Disarm"
        assert shot.write(ARM["BPM1"], value) == [ARMED["BPM1"]]
        assert shot.read(ARM["BPM1"]) == "Arm"
        assert X["BPM1"] in shot.shoot()

    @pytest.mark.parametrize("value", ["Disarm", False, 0, 0.0])
    def test_a_switch_disarms_the_same_way(self, line, value):
        shot = line(switched())
        shot.write(ARM["BPM1"], "Arm")
        assert shot.write(ARM["BPM1"], value) == [ARMED["BPM1"]]
        assert shot.read(ARM["BPM1"]) == "Disarm"

    def test_a_switch_without_labels_has_the_usual_ones(self, line):
        shot = line(switched({"value_type": "bool"}))
        shot.write(ARM["BPM1"], "TRUE")
        assert shot.read(ARM["BPM1"]) == "TRUE"

    @pytest.mark.parametrize("value", ["arm", "1", 2, 0.5, float("nan"), None])
    def test_a_switch_refuses_any_other_value_and_keeps_its_own(self, line, value):
        shot = line(switched())
        shot.write(ARM["BPM1"], "Arm")
        with pytest.raises(ValueError, match="not a valid bool"):
            shot.model.set({ARM["BPM1"]: value})
        assert shot.read(ARM["BPM1"]) == "Arm"

    @pytest.mark.parametrize("value", ["Arm", True])
    def test_a_float_arm_takes_no_label_and_no_boolean(self, line, value):
        shot = line()
        with pytest.raises(TypeError, match="to be of type float"):
            shot.model.set({ARM["BPM1"]: value})

    @pytest.mark.parametrize("value", ["Arm", True, 1])
    def test_a_scenario_may_set_a_switch_and_arms_nothing(self, line, value):
        shot = line(switched(), {ARM["BPM1"]: value})
        assert shot.read(ARM["BPM1"]) == "Arm"
        assert shot.read(ARMED["BPM1"]) == 0.0
        shot.write(ARM["BPM1"], "Disarm")
        shot.model.reset()
        assert shot.read(ARM["BPM1"]) == "Arm"

    def test_a_restored_switch_arms_nothing(self, line):
        shot = line(switched())
        shot.model.set({ARM["BPM1"]: "Arm"})
        assert shot.read(ARM["BPM1"]) == "Arm"
        assert shot.read(ARMED["BPM1"]) == 0.0


class TestTheShotFault:
    """``shot_fault`` makes one element miss a shot, and no other element."""

    @staticmethod
    def _arrays(shot: Line, name: str) -> list[np.ndarray]:
        return [shot.read(address[name]) for address in (X, Y, SUM)]

    def test_at_zero_a_shot_is_as_without_it(self, line):
        plain, held = line([*wiring(), *charges()]), line([*wiring(), *charges(), *faults()])
        for shot in (plain, held):
            shot.arm()
        assert plain.shoot() == held.shoot()
        assert plain.step() == held.step()
        for name in MONITORS:
            for before, after in zip(
                self._arrays(plain, name), self._arrays(held, name), strict=True
            ):
                np.testing.assert_array_equal(before, after)

    def test_a_monitor_that_does_not_trigger_stays_armed_and_is_not_in_the_shot(self, line):
        shot = line([*wiring(), *faults(), word(bit=5), count()])
        shot.write(FAULT["BPM1"], 1.0)
        shot.arm()
        names = shot.shoot()
        assert not {X["BPM1"], Y["BPM1"], SUM["BPM1"]} & set(names)
        assert {X["BPM2"], X["BPM3"]} <= set(names)
        assert set(shot.step()) == {ARMED["BPM2"], ARMED["BPM3"]}
        assert (shot.read(ARMED["BPM1"]), shot.read(WORD), shot.read(COMPLETED)) == (1.0, 32, 0)
        assert shot.read(MONITORS_REACHED) == 2.0
        assert not np.any(shot.read(SUM["BPM1"]))
        shot.write(FAULT["BPM1"], 0.0)
        assert X["BPM1"] in shot.shoot()
        assert set(shot.step()) == {ARMED["BPM1"], WORD, STARTED, COMPLETED}
        assert shot.read(COMPLETED) == 1

    def test_a_monitor_that_delivers_nothing_is_unarmed_and_keeps_its_arrays(self, line):
        shot = line([*wiring(), *faults(), word(bit=5), count()])
        shot.arm()
        shot.shoot()
        shot.step()
        before = self._arrays(shot, "BPM1")
        shot.write(FAULT["BPM1"], 2.0)
        shot.arm()
        names = shot.shoot(1.0)
        assert not {X["BPM1"], Y["BPM1"], SUM["BPM1"]} & set(names)
        assert shot.read(MONITORS_REACHED) == 3.0
        assert shot.read(ARMED["BPM1"]) == 1.0
        assert set(shot.step()) == {*ARMED.values(), WORD}
        assert (shot.read(ARMED["BPM1"]), shot.read(WORD), shot.read(COMPLETED)) == (0.0, 0, 1)
        for kept, now in zip(before, self._arrays(shot, "BPM1"), strict=True):
            np.testing.assert_array_equal(kept, now)
        assert shot.read(SUM["BPM2"])[TRIGGER] == pytest.approx(1.0)
        shot.write(FAULT["BPM1"], 0.0)
        shot.arm("BPM1")
        shot.shoot()
        shot.step()
        assert shot.read(COMPLETED) == 2

    def test_two_monitors_hold_two_faults(self, line):
        shot = line([*wiring(), *faults()])
        shot.write(FAULT["BPM1"], 1.0)
        shot.write(FAULT["BPM3"], 2.0)
        shot.arm()
        assert {X["BPM1"], X["BPM2"], X["BPM3"]} & set(shot.shoot()) == {X["BPM2"]}
        assert set(shot.step()) == {ARMED["BPM2"], ARMED["BPM3"]}
        assert [shot.read(ARMED[name]) for name in MONITORS] == [1.0, 0.0, 0.0]
        assert shot.read(MONITORS_REACHED) == 2.0

    @pytest.mark.parametrize("fault", [1.0, 2.0])
    def test_a_charge_keeps_its_value_and_is_not_posted(self, line, fault):
        shot = line([*wiring(), *charges(), *faults()])
        shot.shoot(1.5)
        shot.write(FAULT["TORO1"], fault)
        names = shot.shoot(1.0)
        assert TORO1 not in names and TORO2 in names
        assert (shot.read(TORO1), shot.read(TORO2)) == (1.5, 1.0)
        shot.write(FAULT["TORO1"], 0.0)
        assert TORO1 in shot.shoot(1.0)
        assert shot.read(TORO1) == 1.0

    @pytest.mark.parametrize("fault", [1.0, 2.0])
    def test_on_a_monitor_whose_charge_is_read_it_holds_for_both(self, line, fault):
        at_monitor = record("element_charge", TORO1, element="BPM1")
        shot = line([*wiring(), at_monitor, *faults("BPM1")])
        shot.write(FAULT["BPM1"], fault)
        shot.arm("BPM1")
        assert not {TORO1, X["BPM1"]} & set(shot.shoot())
        assert shot.read(TORO1) == 0.0
        shot.step()
        assert shot.read(ARMED["BPM1"]) == (1.0 if fault == 1.0 else 0.0)

    def test_a_shot_that_triggers_nobody_is_not_tracked(self, line, monkeypatch):
        shot = line([*wiring(), *faults("BPM1", "BPM2", "BPM3")])
        monkeypatch.setattr(pyat_turns, "track_shot", None)
        for name in MONITORS:
            shot.write(FAULT[name], 1.0)
        shot.arm()
        assert shot.shoot() == []
        assert shot.read(SHOT_STATUS) == ShotStatus.NONE
        assert [shot.read(ARMED[name]) for name in MONITORS] == [1.0, 1.0, 1.0]

    @pytest.mark.parametrize("value", [-1.0, 0.5, 3.0, float("nan"), float("inf")])
    def test_any_other_value_is_refused_and_the_old_one_kept(self, line, value):
        shot = line([*wiring(), *faults()])
        shot.write(FAULT["BPM1"], 2.0)
        with pytest.raises(ValueError, match="shot_fault"):
            shot.model.set({FAULT["BPM1"]: value})
        assert shot.read(FAULT["BPM1"]) == 2.0

    def test_a_scenario_may_set_it_and_no_other_value(self, line):
        shot = line([*wiring(), *faults()], {FAULT["BPM1"]: 1})
        shot.arm("BPM1")
        assert shot.shoot() == []
        shot.write(FAULT["BPM1"], 0.0)
        shot.model.reset()
        assert shot.read(FAULT["BPM1"]) == 1.0
        with pytest.raises(ValueError, match="is no shot_fault"):
            line([*wiring(), *faults()], {FAULT["BPM1"]: 3})

    @staticmethod
    def _starts(deck: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
        shapes = {address: [SAMPLES] for each in (X, Y, SUM) for address in each.values()}
        types = dict.fromkeys(shapes, "waveform")
        return engine.start_values(deck, records, settings(), value_types=types, shapes=shapes)

    def test_it_starts_at_zero(self, deck):
        values = self._starts(deck, [*wiring(), *charges(), *faults()])
        assert {values[address] for address in FAULT.values()} == {0.0}

    def test_a_second_one_on_an_element_is_refused(self, deck):
        second = record("shot_fault", "SIM:AGAIN", element="BPM1", write=True)
        with pytest.raises(FacilityBuildError) as caught:
            self._starts(deck, [*wiring(), *charges(), *faults(), second])
        assert f"{FAULT['BPM1']} and SIM:AGAIN both carry signal" in caught.value.detail
        assert caught.value.remedy == "unwire SIM:AGAIN"

    def test_one_on_an_element_no_shot_is_read_at_is_refused(self, deck):
        with pytest.raises(FacilityBuildError) as caught:
            self._starts(deck, [*wiring(), *faults("TORO1")])
        assert "neither a monitor record nor an element_charge record" in caught.value.detail

    def test_it_gives_its_element_no_error(self):
        assert error_variables([*wiring(), *charges(), *faults()], settings()) == error_variables(
            wiring(), settings()
        )


DELAY = "SIM:DELAY"


class TestTheDeliveryDelay:
    """``delivery_delay`` parts a shot in three: the flag, later the arrays, then the count."""

    def _line(self, line: Callable[..., Line], delay: float = 5.0) -> Line:
        delays = record("delivery_delay", DELAY, write=True)
        shot = line([*wiring(), *charges(), *faults(), word(bit=5), count(), delays])
        shot.write(DELAY, delay)
        return shot

    def test_at_zero_the_order_is_as_without_it(self, line):
        plain, held = line([*wiring(), count()]), self._line(line, 0.0)
        for shot in (plain, held):
            shot.arm("BPM1")
        assert set(held.shoot()) - set(plain.shoot()) == {TORO1, TORO2}
        assert held.read(ARMED["BPM1"]) == 1.0
        np.testing.assert_array_equal(plain.read(X["BPM1"]), held.read(X["BPM1"]))
        assert set(held.step()) - set(plain.step()) == {WORD}
        assert held.read(COMPLETED) == 1
        assert engine.next_deadline(held.model) is None

    def test_the_flag_the_arrays_and_the_count_come_one_after_another(self, line):
        shot = self._line(line)
        shot.arm()
        names = set(shot.shoot())
        taken = shot.t_s
        assert names == {*ARMED.values(), WORD, TORO1, TORO2, *READ_OUTS}
        assert (shot.read(ARMED["BPM1"]), shot.read(WORD), shot.read(COMPLETED)) == (0.0, 0, 0)
        assert (shot.read(MONITORS_REACHED), shot.read(TORO1)) == (3.0, CHARGE)
        assert not np.any(shot.read(SUM["BPM1"]))
        assert engine.next_deadline(shot.model) == pytest.approx(taken + 5.0)
        assert shot.pass_at(taken + 4.9) == []
        assert set(shot.pass_at(taken + 5.0)) == {*X.values(), *Y.values(), *SUM.values()}
        assert shot.read(SUM["BPM1"])[TRIGGER] == pytest.approx(CHARGE)
        assert shot.read(COMPLETED) == 0
        assert engine.next_deadline(shot.model) == pytest.approx(taken + 5.0)
        assert shot.step() == [STARTED, COMPLETED]
        assert shot.read(COMPLETED) == 1
        assert engine.next_deadline(shot.model) is None
        assert shot.step() == []

    def test_no_step_comes_before_the_names_of_the_one_before_were_taken(self, line):
        shot = self._line(line, 1.0)
        shot.arm("BPM1")
        shot.count += 1.0
        shot._deliver(CHARGE)
        for t_s in (10.0, 20.0):
            engine.advance(shot.model, t_s)
            assert not np.any(shot.read(SUM["BPM1"]))
            assert engine.next_deadline(shot.model) == t_s
        assert ARMED["BPM1"] in engine.emitted(shot.model)
        assert engine.next_deadline(shot.model) == 20.0
        for t_s in (30.0, 40.0):
            engine.advance(shot.model, t_s)
            assert (shot.read(SUM["BPM1"])[TRIGGER], shot.read(COMPLETED)) == (
                pytest.approx(CHARGE),
                0,
            )
            assert engine.next_deadline(shot.model) == t_s
        assert engine.emitted(shot.model) == [X["BPM1"], Y["BPM1"], SUM["BPM1"]]
        assert engine.next_deadline(shot.model) == 40.0
        engine.advance(shot.model, 40.0)
        assert engine.next_deadline(shot.model) == 40.0
        assert engine.emitted(shot.model) == [STARTED, COMPLETED]
        assert engine.next_deadline(shot.model) is None

    def test_a_monitor_armed_while_it_waits_stays_armed(self, line):
        shot = self._line(line)
        shot.arm("BPM1")
        shot.shoot()
        taken = shot.t_s
        assert shot.write(ARM["BPM1"], 1.0) == [ARMED["BPM1"], WORD]
        assert set(shot.pass_at(taken + 5.0)) == {X["BPM1"], Y["BPM1"], SUM["BPM1"]}
        shot.step()
        assert (shot.read(ARMED["BPM1"]), shot.read(COMPLETED)) == (1.0, 1)
        assert ARMED["BPM1"] in shot.shoot()

    @pytest.mark.parametrize(("delay", "armed"), [(0.0, 0.0), (5.0, 1.0)])
    def test_arming_before_the_shots_names_are_taken_is_kept_with_a_delay_alone(
        self, line, delay, armed
    ):
        shot = self._line(line, delay)
        shot.arm("BPM1")
        shot.count += 1.0
        shot._deliver(CHARGE)
        shot.write(ARM["BPM1"], 1.0)
        shot.step()
        assert shot.read(ARMED["BPM1"]) == armed

    def test_a_shot_while_a_monitor_waits_passes_it_by(self, line):
        shot = self._line(line)
        shot.arm("BPM1")
        shot.shoot(1.5)
        first = shot.t_s
        shot.arm("BPM1", "BPM2")
        shot.shoot(1.0)
        second = shot.t_s
        assert [shot.read(ARMED[name]) for name in MONITORS] == [1.0, 0.0, 0.0]
        assert (shot.read(MONITORS_REACHED), shot.read(TORO1)) == (1.0, 1.0)
        assert engine.next_deadline(shot.model) == pytest.approx(first + 5.0)
        assert set(shot.pass_at(first + 5.0)) == {X["BPM1"], Y["BPM1"], SUM["BPM1"]}
        assert shot.read(SUM["BPM1"])[TRIGGER] == pytest.approx(1.5)
        assert shot.step() == [STARTED, COMPLETED]
        assert engine.next_deadline(shot.model) == pytest.approx(second + 5.0)
        assert set(shot.pass_at(second + 5.0)) == {X["BPM2"], Y["BPM2"], SUM["BPM2"]}
        assert shot.read(SUM["BPM2"])[TRIGGER] == pytest.approx(1.0)
        shot.step()
        assert shot.read(COMPLETED) == 1
        assert X["BPM1"] not in shot.shoot()
        assert shot.read(ARMED["BPM1"]) == 0.0

    def test_a_shot_between_the_arrays_and_the_count_passes_the_monitor_by(self, line):
        shot = self._line(line, 1.0)
        shot.arm("BPM1")
        shot.shoot()
        shot.write(ARM["BPM1"], 1.0)
        engine.advance(shot.model, shot.t_s + 1.0)
        shot.t_s += 1.0
        assert ARMED["BPM1"] not in shot.shoot(1.0)
        assert shot.read(SUM["BPM1"])[TRIGGER] == pytest.approx(CHARGE)
        shot.step()
        assert (shot.read(ARMED["BPM1"]), shot.read(COMPLETED)) == (1.0, 1)

    def test_a_delay_set_back_to_zero_holds_for_the_next_shot(self, line):
        shot = self._line(line)
        shot.arm("BPM1")
        shot.shoot()
        taken = shot.t_s
        shot.write(DELAY, 0.0)
        shot.arm("BPM1", "BPM2")
        names = shot.shoot(1.0)
        assert X["BPM2"] in names and X["BPM1"] not in names
        assert shot.step() == [ARMED["BPM2"]]
        assert X["BPM1"] in shot.pass_at(taken + 5.0)
        assert shot.read(ARMED["BPM1"]) == 1.0

    def test_an_undelayed_shot_waits_until_the_count_of_a_late_one_was_taken(self, line):
        """Reading the arrays a pass took the names of advances the model once more."""
        shot = self._line(line)
        shot.arm("BPM1")
        shot.shoot(1.5)
        taken = shot.t_s
        shot.write(DELAY, 0.0)
        shot.arm("BPM1")
        assert X["BPM1"] in shot.pass_at(taken + 5.0)
        shot.count += 1.0
        shot._deliver(1.0)
        assert shot.read(SUM["BPM1"])[TRIGGER] == pytest.approx(1.5)
        assert (shot.read(COMPLETED), shot.read(ARMED["BPM1"])) == (1, 1.0)
        assert {STARTED, COMPLETED} <= set(engine.emitted(shot.model))
        assert X["BPM1"] in shot.shoot(1.0)
        assert shot.read(SUM["BPM1"])[TRIGGER] == pytest.approx(1.0)

    def test_a_monitor_that_delivers_nothing_never_does(self, line):
        shot = self._line(line)
        shot.write(FAULT["BPM1"], 2.0)
        shot.write(FAULT["BPM3"], 1.0)
        shot.arm()
        shot.shoot()
        taken = shot.t_s
        assert [shot.read(ARMED[name]) for name in MONITORS] == [0.0, 0.0, 1.0]
        assert shot.read(MONITORS_REACHED) == 2.0
        assert set(shot.pass_at(taken + 5.0)) == {X["BPM2"], Y["BPM2"], SUM["BPM2"]}
        assert shot.step() == []
        assert shot.read(COMPLETED) == 0
        assert engine.next_deadline(shot.model) is None

    def test_a_shot_that_failed_delivers_its_zeros_late_and_counts(self, line, monkeypatch):
        shot = self._line(line, 0.0)
        shot.arm("BPM1")
        shot.shoot()
        shot.step()
        shot.write(DELAY, 5.0)
        shot.arm("BPM1")

        def failing(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("the tracking broke")

        monkeypatch.setattr(pyat_turns, "track_shot", failing)
        assert not {TORO1, X["BPM1"]} & set(shot.shoot())
        assert shot.read(SHOT_STATUS) == ShotStatus.ERROR
        assert np.any(shot.read(SUM["BPM1"]))
        assert X["BPM1"] in shot.pass_at(shot.t_s + 5.0)
        assert not np.any(shot.read(SUM["BPM1"]))
        shot.step()
        assert shot.read(COMPLETED) == 2

    def test_reset_drops_what_waits(self, line):
        shot = self._line(line)
        shot.arm("BPM1")
        shot.shoot()
        shot.model.reset()
        assert shot.read(DELAY) == 0.0
        assert engine.next_deadline(shot.model) is None
        assert shot.pass_at(shot.t_s + 100.0) == []
        assert not np.any(shot.read(SUM["BPM1"]))
        assert shot.read(COMPLETED) == 0

    def test_reset_drops_a_count_to_come(self, line):
        shot = self._line(line)
        shot.arm("BPM1")
        shot.shoot()
        shot.pass_at(shot.t_s + 5.0)
        shot.model.reset()
        assert shot.step() == []
        assert shot.read(COMPLETED) == 0

    @pytest.mark.parametrize("value", [-0.1, 60.1, float("inf"), float("nan")])
    def test_a_value_out_of_range_is_refused_and_the_old_one_kept(self, line, value):
        shot = self._line(line, 60.0)
        with pytest.raises(ValueError, match="state 0 to 60 seconds"):
            shot.model.set({DELAY: value})
        assert shot.read(DELAY) == 60.0
        with pytest.raises(ValueError, match="state 0 to 60 seconds"):
            line([*wiring(), record("delivery_delay", DELAY, write=True)], {DELAY: value})

    def test_a_second_one_is_refused(self, deck):
        delays = [record("delivery_delay", name, write=True) for name in (DELAY, "SIM:AGAIN")]
        with pytest.raises(FacilityBuildError) as caught:
            engine.start_values(deck, delays, settings())
        assert caught.value.detail.endswith(
            f"{DELAY} and SIM:AGAIN both carry signal delivery_delay"
        )
