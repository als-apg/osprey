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
    signal: str, *addresses: str, element: str | None = None, write: bool = False, **words: Any
) -> dict[str, Any]:
    """One wiring record; ``words`` stand beside the signal."""
    entries: list[dict[str, Any]] = [{"address": address} for address in addresses]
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


def settings(**block: Any) -> dict[str, Any]:
    """The line's settings: one turn into a longer record, no noise; ``block`` wins."""
    return {
        "pyat": {
            "solve": "single_pass",
            "twiss_in": {"beta": [10.0, 10.0], "alpha": [0.0, 0.0]},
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

    def read(self, address: str) -> Any:
        return self.model.get([address])[address]


@pytest.fixture
def line(deck: Path) -> Callable[..., Line]:
    """Build a line from records, an active scenario and keys of its block."""

    def build(*args: Any, **block: Any) -> Line:
        return Line(deck, *args, **block)

    return build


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

    def test_every_tracked_turn_shows_the_beam(self, line):
        shot = line(turns=2)
        shot.arm("BPM1")
        shot.shoot()
        total = shot.read(SUM["BPM1"])
        assert np.flatnonzero(total > FLOOR).tolist() == [TRIGGER, TRIGGER + 1]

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
