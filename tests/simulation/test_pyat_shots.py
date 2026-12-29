"""The pyat engine's shot handling on a turn-by-turn ring (decisions Arm, CF-10, M4, CF-6).

A client write to an ``arm`` record arms its monitor; ``set`` never does. A
delivery whose ``shot`` input rose against the previous delivery, outside a
baseline, is a shot: with a monitor armed the ring tracks once and the armed
monitors' arrays and the turns tracked are emitted; the first ``advance``
after that drain drops armed. An unarmed shot is consumed. Nothing raises
out of a time-contract call, and ``reset`` returns everything to its start.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

import numpy as np
import pytest

from osprey.facility.views.simulator import simulator_wiring
from osprey.simulation.engines import pyat as engine
from osprey.simulation.engines import pyat_turn_readout, pyat_turns
from osprey.simulation.engines.pyat_turn_state import ShotStatus, turn_state_of
from osprey_facility.errors import FacilityBuildError
from osprey_facility.records import FacilityRecords

MODEL = "SR"
INJECTION = "INJ"
TURNS = 20
TRIGGER = 5
SAMPLES = TRIGGER + TURNS

ARM_1 = "SR:DIAG:BPM:01:TBT:ARM"
ARMED_1 = "SR:DIAG:BPM:01:TBT:ARMED"
X_1 = "SR:DIAG:BPM:01:TBT:X"
Y_1 = "SR:DIAG:BPM:01:TBT:Y"
SUM_1 = "SR:DIAG:BPM:01:TBT:SUM"
ARM_2 = "SR:DIAG:BPM:02:TBT:ARM"
ARMED_2 = "SR:DIAG:BPM:02:TBT:ARMED"
X_2 = "SR:DIAG:BPM:02:TBT:X"
TURNS_TRACKED = "SR:DIAG:TBT:TURNS"
TURNS_SURVIVED = "SR:DIAG:TBT:SURVIVED"
MONITORS_REACHED = "SR:DIAG:TBT:REACHED"
SHOT_STATUS = "SR:DIAG:TBT:STATUS"
#: The ring's read-outs of the last shot.
OUTCOME = {TURNS_TRACKED, TURNS_SURVIVED, MONITORS_REACHED, SHOT_STATUS}

SHOT = "INJ:SHOT:COUNTER"
CHARGE = "INJ:CHARGE"
STORED = "SR:DCCT:CURRENT"

ARRAYS_1 = {X_1, Y_1, SUM_1}
SHOT_NAMES_1 = {X_1, Y_1, SUM_1} | OUTCOME


@pytest.fixture(scope="module")
def demo(built_demo: Any) -> dict[str, Any]:
    """The SR model of the built demo: its wiring entries, deck and settings."""
    facility = built_demo.facility
    (model,) = [entry for entry in facility["models"] if entry["name"] == MODEL]
    return {
        "wiring": simulator_wiring(FacilityRecords(facility), MODEL),
        "deck": built_demo.facility_dir / model["deck"],
        "settings": model.get("settings"),
    }


def _settings(demo: dict[str, Any]) -> dict[str, Any]:
    settings = copy.deepcopy(demo["settings"]) or {}
    settings.setdefault("pyat", {})["turn_by_turn"] = {
        "injection_element": INJECTION,
        "turns": TURNS,
        "trigger_sample": TRIGGER,
        "particles": 2,
    }
    return settings


def _record(signal: str, address: str, *, element: str | None = None, write: bool = False):
    record: dict[str, Any] = {
        "id": f"{MODEL}/{address}",
        "inputs" if write else "reads": [{"address": address}],
        "engine": {"signal": signal},
        "direction": "write" if write else "read",
    }
    if element is not None:
        record["element"] = element
    if write:
        record["default"] = 0.0
    return record


def _turn_records() -> list[dict[str, Any]]:
    return [
        _record("arm", ARM_1, element="BPM01", write=True),
        _record("armed", ARMED_1, element="BPM01"),
        _record("turn_x", X_1, element="BPM01"),
        _record("turn_y", Y_1, element="BPM01"),
        _record("turn_sum", SUM_1, element="BPM01"),
        _record("arm", ARM_2, element="BPM02", write=True),
        _record("armed", ARMED_2, element="BPM02"),
        _record("turn_x", X_2, element="BPM02"),
        _record("turns_tracked", TURNS_TRACKED),
        _record("turns_survived", TURNS_SURVIVED),
        _record("monitors_reached", MONITORS_REACHED),
        _record("shot_status", SHOT_STATUS),
    ]


@pytest.fixture
def ring(demo: dict[str, Any]) -> Any:
    """A fresh turn-by-turn ring, advanced once as the composite does after a build."""
    model = engine.build(
        MODEL, [*demo["wiring"], *_turn_records()], demo["deck"], _settings(demo), {}
    )
    engine.advance(model, 0.0)
    return model


@pytest.fixture
def plain_ring(demo: dict[str, Any]) -> Any:
    """The same ring with no turn-by-turn block."""
    return engine.build(MODEL, demo["wiring"], demo["deck"], demo["settings"], {})


def _deliver(
    model: Any,
    shot: float,
    *,
    charge: float = 1.0,
    stored: float = 0.0,
    t_s: float = 1.0,
    baseline: bool = False,
) -> None:
    pairs = [
        ({"address": CHARGE, "engine": {"signal": "charge"}}, charge),
        ({"address": SHOT, "engine": {"signal": "shot"}}, shot),
        ({"address": STORED, "engine": {"signal": "stored_current"}}, stored),
    ]
    engine.take_inputs(model, pairs, t_s, baseline=baseline)
    engine.advance(model, t_s)


def _arm(model: Any, address: str, value: float = 1.0, t_s: float = 0.5) -> list[str]:
    model.set({address: value})
    engine.client_write(model, {address: value}, t_s)
    return engine.emitted(model)


def _value(model: Any, name: str) -> Any:
    return model.get([name])[name]


def _baselined(model: Any, shot: float = 10.0, **kwargs: Any) -> None:
    _deliver(model, shot, baseline=True, t_s=0.1, **kwargs)


class TestArming:
    def test_a_client_write_arms_and_emits_armed(self, ring):
        assert _arm(ring, ARM_1) == [ARMED_1]
        assert _value(ring, ARMED_1) == 1.0
        assert _value(ring, ARMED_2) == 0.0

    def test_set_alone_never_arms(self, ring):
        ring.set({ARM_1: 1.0})
        engine.advance(ring, 0.5)
        assert _value(ring, ARMED_1) == 0.0
        assert engine.emitted(ring) == []

    def test_arming_an_armed_monitor_changes_nothing(self, ring):
        _arm(ring, ARM_1)
        assert _arm(ring, ARM_1) == []
        assert _value(ring, ARMED_1) == 1.0

    def test_a_zero_write_disarms(self, ring):
        _arm(ring, ARM_1)
        assert _arm(ring, ARM_1, 0.0) == [ARMED_1]
        assert _value(ring, ARMED_1) == 0.0

    def test_a_write_to_another_record_arms_nothing(self, ring):
        engine.client_write(ring, {X_1: 1.0}, 0.5)
        assert engine.emitted(ring) == []
        assert _value(ring, ARMED_1) == 0.0


class TestShots:
    def test_an_armed_shot_tracks_and_emits_arrays_and_turns(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0, charge=2.0)
        assert set(engine.emitted(ring)) == SHOT_NAMES_1
        assert _value(ring, TURNS_TRACKED) == TURNS
        total = np.asarray(_value(ring, SUM_1))
        assert total.shape == (SAMPLES,)
        assert np.all(np.isfinite(total))
        assert total[TRIGGER] > total[0]
        assert np.all(np.asarray(_value(ring, X_2)) == 0.0)

    def test_an_unarmed_shot_is_consumed(self, ring):
        _baselined(ring)
        _deliver(ring, 11.0)
        assert engine.emitted(ring) == []
        assert _value(ring, TURNS_TRACKED) == 0.0
        _arm(ring, ARM_1)
        _deliver(ring, 11.0, t_s=2.0)
        assert engine.emitted(ring) == []
        assert _value(ring, TURNS_TRACKED) == 0.0

    def test_a_partial_arm_changes_only_the_armed_monitor(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0)
        names = set(engine.emitted(ring))
        assert X_2 not in names and ARMED_2 not in names
        assert np.all(np.asarray(_value(ring, X_2)) == 0.0)
        assert _value(ring, ARMED_2) == 0.0
        engine.advance(ring, 1.5)
        assert engine.emitted(ring) == [ARMED_1]

    def test_both_monitors_armed_both_change(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _arm(ring, ARM_2)
        _deliver(ring, 11.0)
        assert set(engine.emitted(ring)) == SHOT_NAMES_1 | {X_2}
        assert np.any(np.asarray(_value(ring, X_2)) != 0.0)
        engine.advance(ring, 1.5)
        assert set(engine.emitted(ring)) == {ARMED_1, ARMED_2}

    def test_a_baseline_delivery_is_no_shot(self, ring):
        _arm(ring, ARM_1)
        _deliver(ring, 10.0, baseline=True)
        _deliver(ring, 20.0, baseline=True, t_s=2.0)
        assert engine.emitted(ring) == []
        assert _value(ring, TURNS_TRACKED) == 0.0
        assert _value(ring, ARMED_1) == 1.0

    def test_the_first_delivery_is_no_shot_even_unmarked(self, ring):
        _arm(ring, ARM_1)
        _deliver(ring, 10.0)
        assert engine.emitted(ring) == []

    def test_a_lower_counter_is_no_shot(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 3.0)
        assert engine.emitted(ring) == []
        assert _value(ring, ARMED_1) == 1.0
        _deliver(ring, 4.0, t_s=2.0)
        assert set(engine.emitted(ring)) == SHOT_NAMES_1

    def test_only_the_shot_input_starts_tracking(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 10.0, charge=5.0, stored=3.0)
        assert engine.emitted(ring) == []
        assert _value(ring, TURNS_TRACKED) == 0.0

    def test_a_counter_jump_tracks_once(self, ring, monkeypatch):
        calls = []
        real = pyat_turns.track_shot

        def counting(*args, **kwargs):
            calls.append(kwargs.get("shot"))
            return real(*args, **kwargs)

        monkeypatch.setattr(pyat_turns, "track_shot", counting)
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 15.0)
        engine.advance(ring, 1.1)
        assert calls == [15]

    def test_advancing_again_without_a_delivery_tracks_nothing_new(self, ring, monkeypatch):
        _baselined(ring)
        _arm(ring, ARM_1)
        _arm(ring, ARM_2)
        _deliver(ring, 11.0)
        engine.emitted(ring)
        calls = []
        monkeypatch.setattr(pyat_turns, "track_shot", lambda *a, **k: calls.append(1))
        engine.advance(ring, 2.0)
        engine.advance(ring, 3.0)
        assert calls == []

    def test_the_stored_current_is_the_one_held_before_the_shot(self, ring):
        _baselined(ring, stored=2.0)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0, stored=9.0)
        assert _value(ring, SUM_1)[0] == pytest.approx(2.0)

    def test_the_same_shot_reads_the_same_arrays(self, demo, ring):
        other = engine.build(
            MODEL, [*demo["wiring"], *_turn_records()], demo["deck"], _settings(demo), {}
        )
        engine.advance(other, 0.0)
        for model in (ring, other):
            _baselined(model)
            _arm(model, ARM_1)
            _deliver(model, 11.0)
        for name in (X_1, Y_1, SUM_1):
            np.testing.assert_array_equal(_value(ring, name), _value(other, name))


OFFSET_X = "SR:INJ:OFFSET:X"
OFFSET_PY = "SR:INJ:OFFSET:PY"
MISMATCH_X = "SR:INJ:MISMATCH:X"
MISMATCH_Y = "SR:INJ:MISMATCH:Y"
STEERER = "SR:MAG:HCM:01:CURRENT:SP"
POSITION_X = "SR:DIAG:BPM:01:POSITION:X"


def _beam_records() -> list[dict[str, Any]]:
    return [
        _record("offset_x", OFFSET_X, write=True),
        _record("offset_py", OFFSET_PY, write=True),
        _record("mismatch_x", MISMATCH_X, write=True),
        _record("mismatch_y", MISMATCH_Y, write=True),
    ]


def _beam_ring(demo: dict[str, Any], active: dict[str, Any] | None = None, **block: Any) -> Any:
    settings = _settings(demo)
    settings["pyat"]["turn_by_turn"].update(block)
    records = [*demo["wiring"], *_turn_records(), *_beam_records()]
    # The facility build states each record's default: a mismatch starts at the block's.
    stated = block.get("mismatch", {})
    for record in records:
        for entry in record.get("inputs", ()):
            if entry["address"] in (MISMATCH_X, MISMATCH_Y):
                entry["default"] = stated.get("x" if entry["address"] == MISMATCH_X else "y", 1.0)
    model = engine.build(MODEL, records, demo["deck"], settings, active or {})
    engine.advance(model, 0.0)
    return model


def _first_shot(model: Any) -> tuple[np.ndarray, np.ndarray]:
    _baselined(model)
    _arm(model, ARM_1)
    _deliver(model, 11.0)
    return np.asarray(_value(model, X_1)), np.asarray(_value(model, Y_1))


class TestTheInjectedBeam:
    def test_an_offset_record_launches_as_the_same_launch_does(self, demo):
        stated = _beam_ring(demo, launch={"x": 1.0e-3, "py": -2.0e-4})
        written = _beam_ring(demo)
        written.set({OFFSET_X: 1.0e-3, OFFSET_PY: -2.0e-4})
        for one, other in zip(_first_shot(stated), _first_shot(written), strict=True):
            np.testing.assert_array_equal(one, other)

    def test_an_offset_adds_to_the_blocks_launch(self, demo):
        stated = _beam_ring(demo, launch={"x": 1.0e-3})
        both = _beam_ring(demo, launch={"x": 4.0e-4})
        both.set({OFFSET_X: 6.0e-4})
        np.testing.assert_allclose(_first_shot(stated)[0], _first_shot(both)[0], atol=1e-15)

    def test_an_offset_moves_the_first_turn(self, demo):
        plain, moved = _beam_ring(demo), _beam_ring(demo)
        moved.set({OFFSET_X: 1.0e-3})
        x, x_moved = _first_shot(plain)[0], _first_shot(moved)[0]
        assert abs(x_moved[TRIGGER] - x[TRIGGER]) > 1.0e-4

    def test_the_active_scenario_states_an_offset(self, demo):
        written = _beam_ring(demo)
        written.set({OFFSET_X: 1.0e-3})
        seeded = _beam_ring(demo, active={OFFSET_X: 1.0e-3})
        np.testing.assert_array_equal(_first_shot(written)[0], _first_shot(seeded)[0])

    def test_a_ring_without_beam_records_launches_the_block(self, demo, ring):
        with_records = _beam_ring(demo)
        np.testing.assert_array_equal(_first_shot(ring)[0], _first_shot(with_records)[0])

    def test_the_shot_takes_the_blocks_optics_and_the_records_mismatch(self, demo, monkeypatch):
        twiss = {"beta": [7.0, 3.0], "alpha": [0.4, -0.2]}
        model = _beam_ring(demo, emittance_x=2.0e-8, twiss=twiss, mismatch={"x": 1.5}, particles=4)
        assert _value(model, MISMATCH_X) == 1.5
        model.set({MISMATCH_Y: 0.5})
        seen: dict[str, Any] = {}
        declared = pyat_turns.declared_bunch

        def spy(*args: Any, **kwargs: Any) -> Any:
            seen.update(kwargs)
            return declared(*args, **kwargs)

        monkeypatch.setattr(pyat_turns, "declared_bunch", spy)
        _first_shot(model)
        assert tuple(seen["mismatch"]) == (1.5, 0.5)
        assert tuple(seen["beta"]) == (7.0, 3.0)
        assert tuple(seen["alpha"]) == (0.4, -0.2)
        assert seen["dispersion"] is None

    def test_a_stated_beam_is_tracked_on_a_ring_without_a_closed_orbit(self, demo):
        """A corrector far off leaves no periodic solution; the stated optics need none."""
        stated = {"beta": [7.0, 3.0], "alpha": [0.4, -0.2], "dispersion": [0.0, 0.0, 0.0, 0.0]}
        block = {"emittance_x": 2.0e-8, "particles": 4, "aperture": {"x": 0.03, "y": 0.03}}
        matched, arriving = _beam_ring(demo, **block), _beam_ring(demo, twiss=stated, **block)
        for model in (matched, arriving):
            model.set({STEERER: 3000.0})
            assert np.isnan(_value(model, POSITION_X))
        x, y = _first_shot(arriving)
        assert _value(arriving, TURNS_TRACKED) == TURNS
        assert np.asarray(_value(arriving, SUM_1))[TRIGGER] > 0.5
        assert np.isfinite(x[TRIGGER]) and np.isfinite(y[TRIGGER])
        assert x[TRIGGER] != 0.0
        # The ring's own optics are not there to match to: that shot fails.
        _first_shot(matched)
        assert _value(matched, TURNS_TRACKED) == 0
        assert np.all(np.asarray(_value(matched, SUM_1)) == 0.0)

    def test_a_mismatch_written_as_zero_fails_the_shot_not_the_ring(self, demo):
        model = _beam_ring(demo, emittance_x=2.0e-8, particles=4)
        model.set({MISMATCH_X: 0.0})
        _first_shot(model)
        assert _value(model, TURNS_TRACKED) == 0
        assert _value(model, ARMED_1) == 1.0  # the drop follows the drain, as for any shot

    def test_the_jitter_of_the_block_reaches_the_shot_in_six_coordinates(self, demo):
        quiet = _beam_ring(demo, jitter={"x": 0, "y": 0})
        kicked = _beam_ring(demo, jitter={"x": 0, "y": 0, "px": 1.0e-4})
        assert np.abs(_first_shot(quiet)[0] - _first_shot(kicked)[0]).max() > 1.0e-5


def _outcome(model: Any) -> dict[str, float]:
    return {name: float(_value(model, name)) for name in sorted(OUTCOME)}


class TestTheShotsOutcome:
    """What the ring reads of its last shot: how it ended, and how far the beam got."""

    def test_before_a_shot_every_read_out_is_zero(self, ring):
        assert set(_outcome(ring).values()) == {0.0}
        assert ShotStatus.NONE == 0

    def test_a_tracked_shot_reads_tracked_and_how_far_the_beam_got(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _arm(ring, ARM_2)
        _deliver(ring, 11.0)
        assert _outcome(ring) == {
            TURNS_TRACKED: TURNS,
            TURNS_SURVIVED: TURNS,
            MONITORS_REACHED: 2.0,
            SHOT_STATUS: ShotStatus.TRACKED,
        }

    def test_the_monitors_reached_are_counted_among_those_that_read_the_shot(self, ring):
        _baselined(ring)
        _arm(ring, ARM_2)
        _deliver(ring, 11.0)
        assert _value(ring, MONITORS_REACHED) == 1.0

    def test_a_beam_lost_on_the_first_turn_is_tracked_and_survives_no_turn(self, demo, caplog):
        model = _beam_ring(demo, launch={"x": 0.03}, aperture={"x": 0.01, "y": 0.01})
        _baselined(model)
        _arm(model, ARM_1)
        _arm(model, ARM_2)
        with caplog.at_level(logging.WARNING):
            _deliver(model, 11.0)
        assert _value(model, SHOT_STATUS) == ShotStatus.TRACKED
        assert _value(model, TURNS_TRACKED) == TURNS
        assert _value(model, TURNS_SURVIVED) == 0.0
        assert _value(model, MONITORS_REACHED) < 2.0
        assert not caplog.records

    def test_a_beam_cut_after_the_first_monitor_reaches_that_one_alone(self, demo):
        cut = {"class": "Quadrupole", "shape": "rectangular", "x": [-0.01, 0.0005], "y": 0.01}
        model = _beam_ring(
            demo, launch={"x": 2.0e-3}, aperture={"x": 0.05, "y": 0.05}, apertures=[cut]
        )
        _baselined(model)
        _arm(model, ARM_1)
        _arm(model, ARM_2)
        _deliver(model, 11.0)
        assert _value(model, SHOT_STATUS) == ShotStatus.TRACKED
        assert _value(model, TURNS_SURVIVED) == 0.0
        assert _value(model, MONITORS_REACHED) == 1.0
        total = np.asarray(_value(model, SUM_1))
        assert total[TRIGGER] > 0.5 and total[TRIGGER + 1] == 0.0

    def test_a_shot_that_cannot_be_set_up_says_so_and_logs_why(self, demo, caplog):
        """With no arriving optics stated, the bunch is matched to the ring's, which are gone."""
        model = _beam_ring(demo, emittance_x=2.0e-8, particles=4, aperture={"x": 0.03, "y": 0.03})
        model.set({STEERER: 3000.0})
        with caplog.at_level(logging.WARNING):
            _first_shot(model)
        assert _outcome(model) == {
            TURNS_TRACKED: 0.0,
            TURNS_SURVIVED: 0.0,
            MONITORS_REACHED: 0.0,
            SHOT_STATUS: ShotStatus.NOT_SET_UP,
        }
        (record,) = caplog.records
        assert record.levelno == logging.WARNING
        assert "no periodic optics" in record.getMessage()
        assert f"{MODEL}: shot 11" in record.getMessage()
        assert not record.exc_info

    def test_a_mismatch_written_as_zero_is_a_shot_not_set_up(self, demo):
        model = _beam_ring(demo, emittance_x=2.0e-8, particles=4)
        model.set({MISMATCH_X: 0.0})
        _first_shot(model)
        assert _value(model, SHOT_STATUS) == ShotStatus.NOT_SET_UP

    @pytest.mark.parametrize("broken", ["track_shot", "monitor_turn_arrays"])
    def test_an_unexpected_error_says_so_and_logs_its_traceback(
        self, ring, monkeypatch, caplog, broken
    ):
        from osprey.simulation.engines import pyat_turn_readout

        def raising(*args, **kwargs):
            raise RuntimeError("the code broke")

        module = pyat_turns if broken == "track_shot" else pyat_turn_readout
        monkeypatch.setattr(module, broken, raising)
        _baselined(ring)
        _arm(ring, ARM_1)
        with caplog.at_level(logging.WARNING):
            _deliver(ring, 11.0)
        assert _outcome(ring) == {
            TURNS_TRACKED: 0.0,
            TURNS_SURVIVED: 0.0,
            MONITORS_REACHED: 0.0,
            SHOT_STATUS: ShotStatus.ERROR,
        }
        assert set(engine.emitted(ring)) == SHOT_NAMES_1
        (record,) = caplog.records
        assert record.levelno == logging.ERROR
        assert f"{MODEL}: shot 11" in record.getMessage()
        assert record.exc_info and record.exc_info[0] is RuntimeError

    def test_a_tracked_shot_after_a_failed_one_reads_tracked_again(self, ring, monkeypatch):
        with monkeypatch.context() as patch:
            patch.setattr(pyat_turns, "track_shot", lambda *a, **k: 1 / 0)
            _baselined(ring)
            _arm(ring, ARM_1)
            _deliver(ring, 11.0)
        assert _value(ring, SHOT_STATUS) == ShotStatus.ERROR
        engine.emitted(ring)
        engine.advance(ring, 1.5)
        _arm(ring, ARM_1, t_s=1.6)
        _deliver(ring, 12.0, t_s=2.0)
        assert _value(ring, SHOT_STATUS) == ShotStatus.TRACKED
        assert _value(ring, TURNS_SURVIVED) == TURNS

    def test_reset_returns_every_read_out_to_zero(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0)
        ring.reset()
        assert set(_outcome(ring).values()) == {0.0}


KICK = "SR:INJ:KICKER:SP"
KICKER = "HCM01"


def _kick_ring(demo: dict[str, Any], active: dict[str, Any] | None = None, **words: Any) -> Any:
    record = _record("pulsed_kick", KICK, element=KICKER, write=True)
    record["engine"].update({"plane": "x", "scale": 1.0e-4, **words})
    # The default a record carries is the start value the build computed for it.
    record["default"] = engine.start_values(demo["deck"], [record], _settings(demo))[KICK]
    records = [*demo["wiring"], *_turn_records(), record]
    model = engine.build(MODEL, records, demo["deck"], _settings(demo), active or {})
    engine.advance(model, 0.0)
    return model


def _seen_kicks(model: Any, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    seen: dict[str, Any] = {}
    track = pyat_turns.track_shot

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return track(*args, **kwargs)

    monkeypatch.setattr(pyat_turns, "track_shot", spy)
    _first_shot(model)
    return list(seen["pulsed"])


class TestAPulsedKick:
    def test_the_shot_takes_the_written_kick_through_scale_and_pulse(self, demo, monkeypatch):
        model = _kick_ring(demo, pulse=[1.0, 0.5])
        model.set({KICK: 2.0})
        (kick,) = _seen_kicks(model, monkeypatch)
        assert kick.element == model.simulator.unique_element_index(KICKER)
        assert (kick.plane, kick.pulse) == (0, (1.0, 0.5))
        assert kick.angle == pytest.approx(2.0e-4)

    def test_scale_and_pulse_have_defaults(self, demo, monkeypatch):
        record = _record("pulsed_kick", KICK, element=KICKER, write=True)
        record["engine"]["plane"] = "y"
        records = [*demo["wiring"], *_turn_records(), record]
        model = engine.build(MODEL, records, demo["deck"], _settings(demo), {})
        engine.advance(model, 0.0)
        model.set({KICK: 3.0e-5})
        (kick,) = _seen_kicks(model, monkeypatch)
        assert (kick.plane, kick.angle, kick.pulse) == (1, 3.0e-5, (1.0,))

    def test_the_kick_starts_at_the_stated_start(self, demo, monkeypatch):
        model = _kick_ring(demo, start=3.0)
        assert _value(model, KICK) == 3.0
        (kick,) = _seen_kicks(model, monkeypatch)
        assert kick.angle == pytest.approx(3.0e-4)

    def test_a_write_moves_a_kick_that_has_a_start(self, demo, monkeypatch):
        model = _kick_ring(demo, start=3.0)
        model.set({KICK: 1.0})
        assert _value(model, KICK) == 1.0
        (kick,) = _seen_kicks(model, monkeypatch)
        assert kick.angle == pytest.approx(1.0e-4)

    def test_a_reset_returns_the_kick_to_its_start(self, demo):
        model = _kick_ring(demo, start=3.0)
        model.set({KICK: 1.0})
        model.reset()
        assert _value(model, KICK) == 3.0

    def test_the_active_scenario_wins_over_the_start(self, demo):
        assert _value(_kick_ring(demo, active={KICK: 2.0}, start=3.0), KICK) == 2.0

    def test_a_kick_at_zero_changes_no_shot(self, demo, ring):
        np.testing.assert_array_equal(_first_shot(ring)[0], _first_shot(_kick_ring(demo))[0])

    def test_a_one_turn_pulse_moves_the_first_turns_and_not_the_lattice(self, demo):
        plain, kicked = _kick_ring(demo), _kick_ring(demo)
        index = kicked.simulator.unique_element_index(KICKER)
        before = np.array(kicked.lattice[index].KickAngle, dtype=float)
        kicked.set({KICK: 1.0})
        x, x_kicked = _first_shot(plain)[0], _first_shot(kicked)[0]
        assert np.abs(x_kicked[TRIGGER:] - x[TRIGGER:]).max() > 1.0e-5
        np.testing.assert_array_equal(kicked.lattice[index].KickAngle, before)

    def test_the_active_scenario_states_the_kick(self, demo):
        written = _kick_ring(demo)
        written.set({KICK: 1.0})
        seeded = _kick_ring(demo, active={KICK: 1.0})
        np.testing.assert_array_equal(_first_shot(written)[0], _first_shot(seeded)[0])


class TestHandshake:
    def test_armed_drops_only_after_a_drain(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0)
        engine.advance(ring, 1.2)
        assert _value(ring, ARMED_1) == 1.0
        assert set(engine.emitted(ring)) == SHOT_NAMES_1
        assert _value(ring, ARMED_1) == 1.0
        engine.advance(ring, 1.3)
        assert _value(ring, ARMED_1) == 0.0
        assert engine.emitted(ring) == [ARMED_1]

    def test_a_shot_before_the_drain_overwrites_nothing(self, ring, monkeypatch):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0)
        calls = []
        monkeypatch.setattr(pyat_turns, "track_shot", lambda *a, **k: calls.append(1))
        _deliver(ring, 12.0, t_s=1.2)
        assert calls == []

    def test_the_drop_applies_before_a_new_shot_is_looked_for(self, ring, monkeypatch):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0)
        engine.emitted(ring)
        calls = []
        monkeypatch.setattr(pyat_turns, "track_shot", lambda *a, **k: calls.append(1))
        _deliver(ring, 12.0, t_s=2.0)
        assert calls == []
        assert engine.emitted(ring) == [ARMED_1]
        assert _value(ring, ARMED_1) == 0.0

    def test_next_deadline_is_due_while_the_handshake_is_pending(self, ring):
        assert engine.next_deadline(ring) is None
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0, t_s=4.0)
        assert engine.next_deadline(ring) == 4.0
        engine.emitted(ring)
        assert engine.next_deadline(ring) == 4.0
        engine.advance(ring, 5.0)
        engine.emitted(ring)
        assert engine.next_deadline(ring) is None

    def test_zero_charge_completes_the_handshake(self, ring):
        _baselined(ring, stored=1.5)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0, charge=0.0, stored=1.5)
        assert set(engine.emitted(ring)) == SHOT_NAMES_1
        total = np.asarray(_value(ring, SUM_1))
        assert np.all(np.isfinite(total))
        assert total[TRIGGER] == pytest.approx(total[0])
        engine.advance(ring, 2.0)
        assert engine.emitted(ring) == [ARMED_1]

    def test_a_raising_tracking_completes_the_handshake(self, ring, monkeypatch):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0)
        assert _value(ring, TURNS_TRACKED) == TURNS
        engine.emitted(ring)
        engine.advance(ring, 1.5)
        engine.emitted(ring)
        _arm(ring, ARM_1, t_s=1.6)

        def broken(*args, **kwargs):
            raise RuntimeError("the tracking broke")

        monkeypatch.setattr(pyat_turns, "track_shot", broken)
        _deliver(ring, 12.0, t_s=2.0)
        assert set(engine.emitted(ring)) == SHOT_NAMES_1
        assert _value(ring, TURNS_TRACKED) == 0.0
        for name in ARRAYS_1:
            assert np.all(np.asarray(_value(ring, name)) == 0.0)
        engine.advance(ring, 2.5)
        assert engine.emitted(ring) == [ARMED_1]
        assert _value(ring, ARMED_1) == 0.0


class TestTheSequence:
    """The names, in order, and the deadline after each step of a shot's life.

    The set-based cases above say what is published; these say in which step,
    in which order and until when the ring asks to be advanced.
    """

    #: The read-outs in the order they are wired, which is the order they leave in.
    READ_OUTS = [TURNS_TRACKED, TURNS_SURVIVED, MONITORS_REACHED, SHOT_STATUS]
    #: What a shot both monitors record publishes.
    BOTH = [X_1, Y_1, SUM_1, X_2, *READ_OUTS]

    @staticmethod
    def _step(model: Any, t_s: float) -> tuple[list[str], float | None]:
        """Advance to ``t_s`` and take the names: them, and the deadline after."""
        engine.advance(model, t_s)
        return engine.emitted(model), engine.next_deadline(model)

    @staticmethod
    def _shoot(model: Any, shot: float, t_s: float) -> tuple[list[str], float | None]:
        """Deliver a shot and take the names: them, and the deadline before they were taken."""
        _deliver(model, shot, t_s=t_s)
        deadline = engine.next_deadline(model)
        return engine.emitted(model), deadline

    def test_a_shot_two_monitors_record(self, ring):
        _baselined(ring)
        assert _arm(ring, ARM_1) == [ARMED_1]
        assert _arm(ring, ARM_2) == [ARMED_2]
        assert engine.next_deadline(ring) is None
        assert self._shoot(ring, 11.0, 1.0) == (self.BOTH, 1.0)
        assert engine.next_deadline(ring) == 1.0
        assert self._step(ring, 1.5) == ([ARMED_1, ARMED_2], None)
        assert self._step(ring, 2.0) == ([], None)

    def test_a_shot_one_monitor_records_then_one_nobody_does(self, ring):
        _baselined(ring)
        _arm(ring, ARM_2)
        assert self._shoot(ring, 11.0, 1.0) == ([X_2, *self.READ_OUTS], 1.0)
        assert self._step(ring, 1.5) == ([ARMED_2], None)
        assert self._shoot(ring, 12.0, 2.0) == ([], None)

    def test_a_second_shot_before_the_drop_reaches_the_other_monitor_alone(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0, t_s=1.0)
        assert _arm(ring, ARM_2, t_s=1.1) == [X_1, Y_1, SUM_1, *self.READ_OUTS, ARMED_2]
        # The names are taken, so the next advance drops the first monitor and
        # then finds the second one armed for the shot it brings.
        assert self._shoot(ring, 12.0, 1.2) == ([ARMED_1, X_2, *self.READ_OUTS], 1.2)
        assert self._step(ring, 1.5) == ([ARMED_2], None)

    def test_a_failed_shot(self, ring, monkeypatch):
        def broken(*args, **kwargs):
            raise RuntimeError("the tracking broke")

        monkeypatch.setattr(pyat_turns, "track_shot", broken)
        _baselined(ring)
        _arm(ring, ARM_1)
        assert self._shoot(ring, 11.0, 1.0) == ([X_1, Y_1, SUM_1, *self.READ_OUTS], 1.0)
        assert self._step(ring, 1.5) == ([ARMED_1], None)

    def test_a_reset_takes_what_was_pending_with_it(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0, t_s=1.0)
        ring.reset()
        assert engine.next_deadline(ring) is None
        assert self._step(ring, 1.5) == ([], None)

    def test_a_monitor_disarmed_before_the_drop_publishes_armed_once(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0, t_s=1.0)
        names = _arm(ring, ARM_1, 0.0, t_s=1.1)
        assert names == [X_1, Y_1, SUM_1, *self.READ_OUTS, ARMED_1]
        assert self._step(ring, 1.5) == ([], None)

    def test_an_arm_written_before_the_shots_names_are_taken_is_lost(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0, t_s=1.0)
        assert _arm(ring, ARM_1, t_s=1.1) == [X_1, Y_1, SUM_1, *self.READ_OUTS]
        assert self._step(ring, 1.5) == ([ARMED_1], None)
        assert _value(ring, ARMED_1) == 0.0

    def test_every_scalar_reads_as_a_float(self, ring):
        scalars = (ARM_1, ARMED_1, *self.READ_OUTS)
        assert {type(_value(ring, name)) for name in scalars} == {float}
        _baselined(ring)
        _arm(ring, ARM_1)
        _deliver(ring, 11.0)
        assert {type(_value(ring, name)) for name in scalars} == {float}

    def test_what_the_tracking_and_the_read_out_are_handed(self, ring, monkeypatch):
        tracked, read = [], []
        track, readout = pyat_turns.track_shot, pyat_turn_readout.monitor_turn_arrays

        def tracking(*args, **kwargs):
            tracked.append((args, kwargs))
            return track(*args, **kwargs)

        def reading(**kwargs):
            read.append(kwargs)
            return readout(**kwargs)

        monkeypatch.setattr(pyat_turns, "track_shot", tracking)
        monkeypatch.setattr(pyat_turn_readout, "monitor_turn_arrays", reading)
        _baselined(ring, stored=2.0)
        _arm(ring, ARM_1)
        _arm(ring, ARM_2)
        _deliver(ring, 11.0, charge=1.5, stored=3.0)

        settings = turn_state_of(ring).settings
        ((args, kwargs),) = tracked
        assert args[1:] == (
            settings.injection_index,
            [ring.element_index("BPM01"), ring.element_index("BPM02")],
            settings.launch,
            TURNS,
        )
        assert kwargs["shape"].shape == (6, 2)
        expected = {
            "key": MODEL,
            "shot": 11,
            "jitter": settings.jitter,
            "offset": [0.0] * 6,
            "pulsed": [],
            "processes": 1,
        }
        assert {key: kwargs[key] for key in expected} == expected

        expected = {
            "trigger_sample": TRIGGER,
            "samples": SAMPLES,
            "charge": 1.5,
            "stored_current": 2.0,
            "rf_on": True,
            "tone_on": False,
            "shot": 11,
            "readout": settings.readout,
            "sum_gain": 1.0,
            "pickup": None,
            "button_gains": None,
        }
        assert [{key: call[key] for key in expected} for call in read] == [expected] * 2
        assert [call["addresses"] for call in read] == [
            (X_1, Y_1, SUM_1),
            (X_2, f"{MODEL}/BPM02/turn_y", f"{MODEL}/BPM02/turn_sum"),
        ]
        assert all(call["alive"].shape == (TURNS,) for call in read)


class TestReset:
    def test_reset_restores_start_values(self, ring):
        _baselined(ring)
        _arm(ring, ARM_1)
        _arm(ring, ARM_2)
        _deliver(ring, 11.0)
        ring.reset()
        engine.advance(ring, 10.0)
        assert engine.emitted(ring) == []
        assert engine.next_deadline(ring) is None
        assert _value(ring, TURNS_TRACKED) == 0.0
        assert _value(ring, ARMED_1) == 0.0
        assert _value(ring, ARMED_2) == 0.0
        assert _value(ring, ARM_1) == 0.0
        for name in (*ARRAYS_1, X_2):
            assert np.all(np.asarray(_value(ring, name)) == 0.0)
        state = turn_state_of(ring)
        assert state.inputs is None and state.previous_inputs is None
        assert not state.emitted_pending

    def test_after_reset_the_first_delivery_is_no_shot(self, ring):
        _baselined(ring)
        ring.reset()
        engine.advance(ring, 10.0)
        _arm(ring, ARM_1, t_s=10.5)
        _deliver(ring, 50.0, t_s=11.0)
        assert engine.emitted(ring) == []


class TestAnotherRing:
    def test_a_ring_without_turn_by_turn_has_no_deadline_and_emits_nothing(self, plain_ring):
        engine.advance(plain_ring, 0.0)
        engine.take_inputs(
            plain_ring,
            [({"address": SHOT, "engine": {"signal": "shot"}}, 5.0)],
            1.0,
            baseline=False,
        )
        engine.advance(plain_ring, 1.0)
        engine.client_write(plain_ring, {"anything": 1.0}, 1.0)
        assert engine.next_deadline(plain_ring) is None
        assert engine.emitted(plain_ring) == []


#: BPM01's orbit readings, published in millimetres over a deck in metres.
class TestElementApertures:
    """An ``apertures`` item is written on the deck a shot is tracked through."""

    @staticmethod
    def _sum(demo: dict[str, Any], apertures: list[dict[str, Any]]) -> np.ndarray:
        settings = _settings(demo)
        settings["pyat"]["turn_by_turn"].update(
            launch={"x": 2.0e-3}, aperture={"x": 0.05, "y": 0.05}, apertures=apertures
        )
        model = engine.build(MODEL, [*demo["wiring"], *_turn_records()], demo["deck"], settings, {})
        engine.advance(model, 0.0)
        _baselined(model)
        _arm(model, ARM_1)
        _deliver(model, 11.0)
        return np.asarray(_value(model, SUM_1))[TRIGGER:]

    def test_the_sum_falls_where_an_elements_aperture_cuts_the_beam(self, demo):
        kept = self._sum(demo, [])
        cut = self._sum(
            demo,
            [{"class": "Quadrupole", "shape": "rectangular", "x": [-0.01, 0.001], "y": 0.01}],
        )
        assert np.all(kept > 0.5)
        # The first monitor reads turn 1 before the beam meets a quadrupole.
        assert np.all(cut[1:] < 0.5 * kept[1:])

    def test_a_later_item_wins_on_the_elements_both_select(self, demo):
        tight = {"class": "Quadrupole", "shape": "rectangular", "x": [-0.01, 0.001], "y": 0.01}
        wide = {"class": "Quadrupole", "x": 0.05, "y": 0.05}
        np.testing.assert_array_equal(self._sum(demo, [tight, wide]), self._sum(demo, []))


POSITION_X_1 = "SR:DIAG:BPM:01:POSITION:X"
POSITION_Y_1 = "SR:DIAG:BPM:01:POSITION:Y"
#: The roll of monitor BPM01, keyed by the monitor element.
ROLL_1 = "BPM01/roll"
MM = 1.0e-3


class TestReadoutErrorsOnTurnArrays:
    """An error on a monitor's orbit reading or its roll acts on that monitor's turn arrays alike."""

    @staticmethod
    def _shot(demo: dict[str, Any], errors: dict[str, float], *, shot: float = 11.0):
        settings = _settings(demo)
        settings["pyat"]["turn_by_turn"]["launch"] = {"x": 1.0e-3, "y": -5.0e-4}
        model = engine.build(
            MODEL, [*demo["wiring"], *_turn_records()], demo["deck"], settings, errors
        )
        engine.advance(model, 0.0)
        _baselined(model)
        _arm(model, ARM_1)
        _deliver(model, shot)
        x, y, total = (np.asarray(_value(model, name)) for name in (X_1, Y_1, SUM_1))
        return model, x, y, total

    def test_an_offset_is_subtracted_from_every_turn_in_the_arrays_unit(self, demo):
        _, x, y, total = self._shot(demo, {})
        _, x_off, y_off, total_off = self._shot(
            demo, {f"{POSITION_X_1}/offset": 0.5, f"{POSITION_Y_1}/offset": -0.2}
        )
        np.testing.assert_allclose(x_off[TRIGGER:], x[TRIGGER:] - 0.5 * MM, atol=1e-15)
        np.testing.assert_allclose(y_off[TRIGGER:], y[TRIGGER:] + 0.2 * MM, atol=1e-15)
        np.testing.assert_array_equal(total_off, total)

    def test_the_orbit_reading_and_the_turn_array_carry_the_one_offset(self, demo):
        error = {f"{POSITION_X_1}/offset": 0.5}
        clean, x, _, _ = self._shot(demo, {})
        changed, x_off, _, _ = self._shot(demo, error)
        truth = {POSITION_X_1: 0.25, POSITION_Y_1: -0.15}
        orbit_shift = (
            engine.readout(changed, truth, 1_000)[POSITION_X_1]
            - engine.readout(clean, truth, 1_000)[POSITION_X_1]
        )
        assert orbit_shift == pytest.approx(-0.5)
        np.testing.assert_allclose(x_off[TRIGGER:] - x[TRIGGER:], orbit_shift * MM, atol=1e-15)

    def test_the_chain_is_roll_then_offset_then_polarity_then_gain(self, demo):
        from osprey.simulation.engines.pyat_errors import rolled

        _, x, y, _ = self._shot(demo, {})
        _, x_read, y_read, _ = self._shot(
            demo,
            {
                ROLL_1: 0.05,
                f"{POSITION_X_1}/offset": 0.5,
                f"{POSITION_X_1}/gain": 1.05,
                f"{POSITION_Y_1}/offset": -0.2,
                f"{POSITION_Y_1}/gain": 0.9,
                f"{POSITION_Y_1}/polarity": -1.0,
            },
        )
        turned_x, turned_y = rolled(x[TRIGGER:], y[TRIGGER:], 0.05)
        np.testing.assert_allclose(x_read[TRIGGER:], 1.05 * (turned_x - 0.5 * MM), atol=1e-15)
        np.testing.assert_allclose(y_read[TRIGGER:], -0.9 * (turned_y + 0.2 * MM), atol=1e-15)

    def test_a_noise_error_adds_its_width_keyed_on_the_shot(self, demo):
        error = {f"{POSITION_X_1}/noise": 0.3}
        _, x, y, _ = self._shot(demo, {})
        _, x_noisy, y_noisy, _ = self._shot(demo, error)
        _, x_again, _, _ = self._shot(demo, error)
        _, x_next, _, _ = self._shot(demo, error, shot=12.0)
        _, x_clean_next, _, _ = self._shot(demo, {}, shot=12.0)
        added = (x_noisy - x)[TRIGGER:]
        assert 0.5 * 0.3 * MM < added.std() < 1.5 * 0.3 * MM
        np.testing.assert_array_equal(x_again, x_noisy)
        np.testing.assert_array_equal(y_noisy, y)
        assert not np.allclose((x_next - x_clean_next)[TRIGGER:], added)

    def test_where_no_beam_is_seen_the_arrays_read_the_floor_noise_alone(self, demo):
        _, x, y, _ = self._shot(demo, {})
        _, x_off, y_off, _ = self._shot(demo, {f"{POSITION_X_1}/offset": 0.5, ROLL_1: 0.05})
        assert np.any(x[:TRIGGER] != 0.0)
        np.testing.assert_array_equal(x_off[:TRIGGER], x[:TRIGGER])
        np.testing.assert_array_equal(y_off[:TRIGGER], y[:TRIGGER])

    def test_an_error_on_one_monitor_leaves_the_next_monitors_arrays_alone(self, demo):
        def second(errors):
            settings = _settings(demo)
            model = engine.build(
                MODEL, [*demo["wiring"], *_turn_records()], demo["deck"], settings, errors
            )
            engine.advance(model, 0.0)
            _baselined(model)
            _arm(model, ARM_2)
            _deliver(model, 11.0)
            return np.asarray(_value(model, X_2))

        np.testing.assert_array_equal(second({f"{POSITION_X_1}/offset": 0.5}), second({}))


SUM_2 = "SR:DIAG:BPM:02:TBT:SUM"
STORED_UNITS = 0.25


class TestAMonitorsSumGain:
    """A turn-by-turn monitor's sum record carries that monitor's own ``gain``."""

    @staticmethod
    def _wiring(demo: dict[str, Any]) -> list[dict[str, Any]]:
        return [*demo["wiring"], *_turn_records(), _record("turn_sum", SUM_2, element="BPM02")]

    @classmethod
    def _ring(cls, demo: dict[str, Any], errors: dict[str, float], **block: Any) -> Any:
        settings = _settings(demo)
        settings["pyat"]["turn_by_turn"].update(block)
        model = engine.build(MODEL, cls._wiring(demo), demo["deck"], settings, errors)
        engine.advance(model, 0.0)
        return model

    @staticmethod
    def _shoot(model: Any, *, shot: float = 11.0, stored: float = 0.0) -> dict[str, np.ndarray]:
        # Drained, an earlier shot's arrays let go of their monitors on the next advance.
        engine.emitted(model)
        _deliver(model, shot - 1.0, baseline=True, t_s=shot - 0.9, stored=stored)
        _arm(model, ARM_1, t_s=shot - 0.5)
        _arm(model, ARM_2, t_s=shot - 0.5)
        _deliver(model, shot, stored=stored, t_s=shot)
        return {name: np.asarray(_value(model, name)) for name in (X_1, Y_1, SUM_1, X_2, SUM_2)}

    def test_the_roster_declares_one_gain_per_sum_record_on_its_monitor(self, demo):
        roster = engine.error_variables(self._wiring(demo), _settings(demo))
        slot = roster[f"{SUM_1}/gain"]
        assert (slot.address, slot.field, slot.element) == (SUM_1, "gain", "BPM01")
        assert slot.value_range == (0.1, 10.0)
        assert roster[f"{SUM_2}/gain"].element == "BPM02"
        assert [name for name in roster if name.startswith(f"{SUM_1}/")] == [f"{SUM_1}/gain"]
        assert not [name for name in roster if name.startswith((f"{X_1}/", f"{Y_1}/"))]

    def test_the_model_declares_the_errors_the_roster_names(self, demo):
        from osprey.simulation.engines import pyat_errors

        model = self._ring(demo, {})
        declared = {
            name for name in model.supported_variables if pyat_errors.ERROR_SEPARATOR in name
        }
        roster = {
            name
            for name, slot in engine.error_variables(self._wiring(demo), _settings(demo)).items()
            if slot.scope in (pyat_errors.ADDRESS_SCOPE, pyat_errors.MONITOR_SCOPE)
        }
        assert declared == roster
        assert _value(model, f"{SUM_1}/gain") == 1.0

    def test_a_gain_of_one_reads_the_arrays_of_no_error_bit_for_bit(self, demo):
        block = {"sum_noise": 0.01, "sum_floor": 0.02}
        plain = self._shoot(self._ring(demo, {}, **block), stored=STORED_UNITS)
        unit = self._shoot(
            self._ring(demo, {f"{SUM_1}/gain": 1.0, f"{SUM_2}/gain": 1.0}, **block),
            stored=STORED_UNITS,
        )
        for name, array in plain.items():
            np.testing.assert_array_equal(unit[name], array)

    def test_two_monitors_read_the_same_shot_in_the_ratio_of_their_gains(self, demo):
        plain = self._shoot(self._ring(demo, {}))
        read = self._shoot(self._ring(demo, {f"{SUM_1}/gain": 0.8, f"{SUM_2}/gain": 1.2}))
        assert np.all(plain[SUM_1][TRIGGER:] > 0.0)
        np.testing.assert_allclose(read[SUM_1], 0.8 * plain[SUM_1], rtol=1e-14)
        np.testing.assert_allclose(read[SUM_2], 1.2 * plain[SUM_2], rtol=1e-14)
        np.testing.assert_allclose(
            read[SUM_2] * plain[SUM_1], 1.5 * read[SUM_1] * plain[SUM_2], rtol=1e-13
        )

    def test_the_stored_beam_reads_in_the_ratio_of_the_gains(self, demo):
        read = self._shoot(
            self._ring(demo, {f"{SUM_1}/gain": 0.8, f"{SUM_2}/gain": 1.2}), stored=STORED_UNITS
        )
        np.testing.assert_allclose(read[SUM_1][:TRIGGER], 0.8 * STORED_UNITS, rtol=1e-14)
        np.testing.assert_allclose(read[SUM_2][:TRIGGER], 1.2 * STORED_UNITS, rtol=1e-14)

    def test_the_positions_are_those_of_a_monitor_with_no_sum_gain(self, demo):
        block = {"sum_floor": 0.02}
        plain = self._shoot(self._ring(demo, {}, **block), stored=STORED_UNITS)
        read = self._shoot(self._ring(demo, {f"{SUM_1}/gain": 0.1}, **block), stored=STORED_UNITS)
        for name in (X_1, Y_1, X_2):
            np.testing.assert_array_equal(read[name], plain[name])

    def test_the_sum_noise_keeps_its_width_under_a_gain(self, demo):
        quiet = self._shoot(self._ring(demo, {}))
        noisy = self._shoot(self._ring(demo, {}, sum_noise=0.01))
        gained = self._shoot(self._ring(demo, {f"{SUM_1}/gain": 4.0}, sum_noise=0.01))
        added = (gained[SUM_1] - 4.0 * quiet[SUM_1])[TRIGGER:]
        np.testing.assert_allclose(added, (noisy[SUM_1] - quiet[SUM_1])[TRIGGER:], atol=1e-13)
        assert 0.005 < added.std() < 0.015

    def test_a_gain_written_on_the_model_reaches_the_next_shot(self, demo):
        model = self._ring(demo, {})
        before = self._shoot(model)
        model.set({f"{SUM_1}/gain": 2.0})
        after = self._shoot(model, shot=21.0)
        clean = self._shoot(self._ring(demo, {}), shot=21.0)
        np.testing.assert_allclose(after[SUM_1], 2.0 * clean[SUM_1], rtol=1e-14)
        np.testing.assert_array_equal(after[SUM_2], clean[SUM_2])
        assert not np.array_equal(before[SUM_1], after[SUM_1])

    def test_a_gain_off_its_range_stops_the_build(self, demo):
        with pytest.raises(ValueError, match="gain"):
            self._ring(demo, {f"{SUM_1}/gain": 0.0})

    @pytest.mark.parametrize("name", [f"{SUM_1}/offset", f"{X_1}/gain"])
    def test_a_sum_record_carries_no_other_error_and_a_position_array_none(self, demo, name):
        with pytest.raises(ValueError, match="does not declare"):
            self._ring(demo, {name: 1.0})


PICKUP = {
    "shape": "round",
    "radius": 0.016,
    "buttons": [45.0, 135.0, 225.0, 315.0],
    "half_width": 14.0,
    "x": {"plus": [1, 4], "minus": [2, 3]},
    "y": {"plus": [1, 2], "minus": [3, 4]},
}


class TestAMonitorsPickup:
    """A monitor that states a pickup is read button by button, each button with its gain."""

    QUIET = {"position_noise": 0.0, "pickup": PICKUP}
    _wiring = staticmethod(TestAMonitorsSumGain._wiring)
    _shoot = staticmethod(TestAMonitorsSumGain._shoot)

    @staticmethod
    def _ring(demo: dict[str, Any], errors: dict[str, float], **block: Any) -> Any:
        return TestAMonitorsSumGain._ring(demo, errors, **block)

    @staticmethod
    def _pickup() -> Any:
        from pathlib import Path

        from osprey.simulation.engines import pyat_pickup

        return pyat_pickup.parse(PICKUP, "pickup", Path("."), lambda detail, _: ValueError(detail))

    @staticmethod
    def _with(demo: dict[str, Any], **block: Any) -> dict[str, Any]:
        settings = _settings(demo)
        settings["pyat"]["turn_by_turn"].update(block)
        return settings

    def test_the_roster_declares_one_gain_per_button_on_the_sum_record(self, demo):
        roster = engine.error_variables(self._wiring(demo), self._with(demo, pickup=PICKUP))
        for address, element in ((SUM_1, "BPM01"), (SUM_2, "BPM02")):
            assert [name for name in roster if name.startswith(f"{address}/")] == [
                f"{address}/button_1",
                f"{address}/button_2",
                f"{address}/button_3",
                f"{address}/button_4",
                f"{address}/gain",
            ]
            slot = roster[f"{address}/button_3"]
            assert (slot.address, slot.field, slot.element) == (address, "button_3", element)
            assert slot.value_range == (0.0, 10.0)
        assert not [name for name in roster if name.startswith(f"{X_1}/")]

    def test_a_pickup_of_one_monitor_gives_buttons_to_that_monitor_alone(self, demo):
        two = {**PICKUP, "buttons": [0.0, 180.0], "y": {"plus": [1], "minus": [2], "scale": 1.0}}
        two["x"] = {"plus": [1], "minus": [2]}
        settings = self._with(demo, pickups=[{"elements": ["BPM02"], **two}])
        roster = engine.error_variables(self._wiring(demo), settings)
        assert [name for name in roster if name.startswith(f"{SUM_2}/")] == [
            f"{SUM_2}/button_1",
            f"{SUM_2}/button_2",
            f"{SUM_2}/gain",
        ]
        assert [name for name in roster if name.startswith(f"{SUM_1}/")] == [f"{SUM_1}/gain"]
        model = self._ring(demo, {f"{SUM_2}/button_2": 0.9}, pickups=settings_pickups(settings))
        assert _value(model, f"{SUM_2}/button_2") == 0.9
        assert f"{SUM_1}/button_1" not in model.supported_variables

    def test_the_model_declares_the_errors_the_roster_names(self, demo):
        from osprey.simulation.engines import pyat_errors

        model = self._ring(demo, {}, pickup=PICKUP)
        declared = {
            name for name in model.supported_variables if pyat_errors.ERROR_SEPARATOR in name
        }
        roster = {
            name
            for name, slot in engine.error_variables(
                self._wiring(demo), self._with(demo, pickup=PICKUP)
            ).items()
            if slot.scope in (pyat_errors.ADDRESS_SCOPE, pyat_errors.MONITOR_SCOPE)
        }
        assert declared == roster
        assert _value(model, f"{SUM_1}/button_4") == 1.0

    def test_a_beam_near_the_centre_reads_nearly_as_on_a_monitor_with_no_pickup(self, demo):
        plain = self._shoot(self._ring(demo, {}, position_noise=0.0), stored=STORED_UNITS)
        read = self._shoot(self._ring(demo, {}, **self.QUIET), stored=STORED_UNITS)
        assert np.all(np.abs(plain[X_1]) < 1e-3)
        np.testing.assert_allclose(read[SUM_1], plain[SUM_1], rtol=1e-6)
        np.testing.assert_allclose(read[SUM_2], plain[SUM_2], rtol=1e-6)
        np.testing.assert_allclose(read[X_1], plain[X_1], rtol=1e-2, atol=1e-9)
        np.testing.assert_allclose(read[SUM_1][:TRIGGER], STORED_UNITS, rtol=1e-14)

    def test_an_offset_beam_reads_the_difference_over_sum_of_its_buttons(self, demo):
        launch = {"launch": {"x": 3e-3, "y": -1e-3}}
        plain = self._shoot(self._ring(demo, {}, position_noise=0.0, **launch))
        read = self._shoot(self._ring(demo, {}, **self.QUIET, **launch))
        pickup = self._pickup()
        assert np.abs(plain[X_1][TRIGGER:]).max() > 1e-3
        buttons = plain[SUM_1] * pickup.response(plain[X_1], plain[Y_1])
        np.testing.assert_allclose(read[SUM_1], buttons.sum(axis=0), rtol=1e-12)
        np.testing.assert_allclose(
            read[X_1][TRIGGER:],
            (pickup.scale_x * (pickup.signs_x @ buttons) / buttons.sum(axis=0))[TRIGGER:],
            rtol=1e-10,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            read[Y_1][TRIGGER:],
            (pickup.scale_y * (pickup.signs_y @ buttons) / buttons.sum(axis=0))[TRIGGER:],
            rtol=1e-10,
            atol=1e-15,
        )
        assert np.abs(read[X_1] - plain[X_1])[TRIGGER:].max() > 1e-5
        assert not np.allclose(read[SUM_1], plain[SUM_1], rtol=1e-4)

    def test_unit_button_gains_read_the_arrays_of_no_error_bit_for_bit(self, demo):
        block = {**self.QUIET, "launch": {"x": 2e-3}, "sum_noise": 0.01}
        plain = self._shoot(self._ring(demo, {}, **block), stored=STORED_UNITS)
        unit = self._shoot(
            self._ring(demo, {f"{SUM_1}/button_{k}": 1.0 for k in (1, 2, 3, 4)}, **block),
            stored=STORED_UNITS,
        )
        for name, array in plain.items():
            np.testing.assert_array_equal(unit[name], array)

    def test_a_weak_button_shows_as_an_offset_in_both_planes(self, demo):
        pickup = self._pickup()
        plain = self._shoot(self._ring(demo, {}, **self.QUIET))
        read = self._shoot(self._ring(demo, {f"{SUM_1}/button_1": 0.95}, **self.QUIET))
        # The first-order amount: a button a share d weaker shifts a plane it
        # adds to by -scale * d / 4.
        for name, scale in ((X_1, pickup.scale_x), (Y_1, pickup.scale_y)):
            np.testing.assert_allclose(
                (read[name] - plain[name])[TRIGGER:], -scale * 0.05 / 4.0, rtol=5e-2
            )
        np.testing.assert_array_equal(read[X_2], plain[X_2])

    def test_the_position_errors_act_on_top_of_the_buttons(self, demo):
        from osprey.simulation.engines import pyat_errors

        roster = engine.error_variables(self._wiring(demo), self._with(demo, pickup=PICKUP))
        (offset,) = [
            name
            for name, slot in roster.items()
            if slot.element == "BPM01" and slot.field == "offset" and name.endswith(":X/offset")
        ]
        assert pyat_errors.ERROR_SEPARATOR in offset
        weak = {f"{SUM_1}/button_1": 0.95}
        plain = self._shoot(self._ring(demo, weak, **self.QUIET))
        shifted = self._shoot(self._ring(demo, {**weak, offset: 0.2}, **self.QUIET))
        moved = (shifted[X_1] - plain[X_1])[TRIGGER:]
        assert np.all(np.abs(moved) > 0.0)
        np.testing.assert_allclose(moved, moved[0], rtol=1e-9)
        np.testing.assert_array_equal(shifted[Y_1], plain[Y_1])
        np.testing.assert_array_equal(shifted[SUM_1], plain[SUM_1])

    def test_a_button_gain_written_on_the_model_reaches_the_next_shot(self, demo):
        model = self._ring(demo, {}, **self.QUIET)
        before = self._shoot(model)
        model.set({f"{SUM_1}/button_2": 0.5})
        after = self._shoot(model, shot=21.0)
        clean = self._shoot(self._ring(demo, {}, **self.QUIET), shot=21.0)
        assert np.all(np.abs(before[X_1][TRIGGER:]) < 1e-3)
        # Button 2 subtracts from x: half of it gone shifts x up by scale * 0.5 / 3.5.
        np.testing.assert_allclose(
            (after[X_1] - clean[X_1])[TRIGGER:], self._pickup().scale_x * 0.5 / 3.5, rtol=5e-2
        )
        np.testing.assert_allclose(after[SUM_1], clean[SUM_1] * 3.5 / 4.0, rtol=2e-2)
        np.testing.assert_array_equal(after[SUM_2], clean[SUM_2])

    def test_dead_buttons_read_as_no_beam(self, demo):
        dead = {f"{SUM_1}/button_{k}": 0.0 for k in (1, 2, 3, 4)}
        read = self._shoot(self._ring(demo, dead, **self.QUIET, floor_noise=0.0))
        assert np.all(read[SUM_1] == 0.0)
        assert np.all(read[X_1] == 0.0) and np.all(read[Y_1] == 0.0)
        assert np.all(read[SUM_2][TRIGGER:] > 0.0)

    @pytest.mark.parametrize("value", [-0.1, 10.5])
    def test_a_button_gain_off_its_range_stops_the_build(self, demo, value):
        with pytest.raises(ValueError, match="button_1"):
            self._ring(demo, {f"{SUM_1}/button_1": value}, pickup=PICKUP)

    def test_a_button_the_pickup_does_not_have_is_no_error(self, demo):
        with pytest.raises(ValueError, match="does not declare"):
            self._ring(demo, {f"{SUM_1}/button_5": 1.0}, pickup=PICKUP)

    def test_a_monitor_with_no_pickup_carries_no_button(self, demo):
        with pytest.raises(ValueError, match="does not declare"):
            self._ring(demo, {f"{SUM_1}/button_1": 1.0})


class TestAMonitorsLevel:
    """The model states a monitor's known level; the monitor reads with the level times its error."""

    QUIET = TestAMonitorsPickup.QUIET
    _wiring = staticmethod(TestAMonitorsSumGain._wiring)
    _shoot = staticmethod(TestAMonitorsSumGain._shoot)
    _with = staticmethod(TestAMonitorsPickup._with)

    @staticmethod
    def _ring(demo: dict[str, Any], errors: dict[str, float], **block: Any) -> Any:
        return TestAMonitorsSumGain._ring(demo, errors, **block)

    def test_unit_levels_read_the_arrays_of_no_level_bit_for_bit(self, demo):
        block = {"sum_noise": 0.01, "sum_floor": 0.02, "pickup": PICKUP}
        levels = [{"elements": ["BPM01", "BPM02"], "sum": 1.0, "buttons": [1.0, 1.0, 1.0, 1.0]}]
        plain = self._shoot(self._ring(demo, {}, **block), stored=STORED_UNITS)
        unit = self._shoot(self._ring(demo, {}, **block, levels=levels), stored=STORED_UNITS)
        for name, array in plain.items():
            np.testing.assert_array_equal(unit[name], array)

    def test_a_sum_level_reads_as_the_same_sum_gain_does(self, demo):
        levels = [{"elements": ["BPM01"], "sum": 0.8}, {"elements": ["BPM02"], "sum": 1.2}]
        based = self._shoot(self._ring(demo, {}, levels=levels), stored=STORED_UNITS)
        changed = self._shoot(
            self._ring(demo, {f"{SUM_1}/gain": 0.8, f"{SUM_2}/gain": 1.2}), stored=STORED_UNITS
        )
        assert np.all(based[SUM_1][TRIGGER:] > 0.0)
        for name, array in changed.items():
            np.testing.assert_array_equal(based[name], array)

    def test_button_levels_read_as_the_same_button_gains_do(self, demo):
        stated = [0.9, 0.95, 1.0, 1.05]
        levels = [{"elements": ["BPM01"], "buttons": stated}]
        based = self._shoot(self._ring(demo, {}, **self.QUIET, levels=levels))
        errors = {f"{SUM_1}/button_{k}": value for k, value in enumerate(stated, 1)}
        changed = self._shoot(self._ring(demo, errors, **self.QUIET))
        assert not np.array_equal(based[X_1], self._shoot(self._ring(demo, {}, **self.QUIET))[X_1])
        for name, array in changed.items():
            np.testing.assert_array_equal(based[name], array)

    def test_one_button_level_is_every_buttons_and_moves_no_position(self, demo):
        levels = [{"elements": ["BPM01"], "buttons": 0.5}]
        plain = self._shoot(self._ring(demo, {}, **self.QUIET))
        based = self._shoot(self._ring(demo, {}, **self.QUIET, levels=levels))
        np.testing.assert_allclose(based[SUM_1], 0.5 * plain[SUM_1], rtol=1e-13)
        np.testing.assert_allclose(based[X_1], plain[X_1], rtol=1e-12, atol=1e-18)
        np.testing.assert_array_equal(based[SUM_2], plain[SUM_2])

    def test_an_error_multiplies_the_level(self, demo):
        levels = [{"elements": ["BPM01"], "sum": 0.8, "buttons": [0.9, 0.9, 1.0, 1.0]}]
        errors = {f"{SUM_1}/gain": 1.25, f"{SUM_1}/button_2": 0.5, f"{SUM_1}/button_4": 0.0}
        both = self._shoot(self._ring(demo, errors, **self.QUIET, levels=levels))
        product = {
            f"{SUM_1}/gain": 0.8 * 1.25,
            f"{SUM_1}/button_1": 0.9,
            f"{SUM_1}/button_2": 0.9 * 0.5,
            f"{SUM_1}/button_4": 0.0,
        }
        alone = self._shoot(self._ring(demo, product, **self.QUIET))
        for name, array in alone.items():
            np.testing.assert_allclose(both[name], array, rtol=1e-13, atol=1e-18)

    def test_dead_buttons_read_as_no_beam_whatever_the_level(self, demo):
        levels = [{"elements": ["BPM01"], "sum": 2.0, "buttons": 1.5}]
        dead = {f"{SUM_1}/button_{k}": 0.0 for k in (1, 2, 3, 4)}
        read = self._shoot(self._ring(demo, dead, **self.QUIET, floor_noise=0.0, levels=levels))
        assert np.all(read[SUM_1] == 0.0)
        assert np.all(read[X_1] == 0.0) and np.all(read[Y_1] == 0.0)

    def test_a_level_is_no_error_and_the_errors_keep_their_identity(self, demo):
        levels = [{"elements": ["BPM01"], "sum": 0.8, "buttons": 0.9}]
        settings = self._with(demo, pickup=PICKUP, levels=levels)
        plain = self._with(demo, pickup=PICKUP)
        assert engine.error_variables(self._wiring(demo), settings) == engine.error_variables(
            self._wiring(demo), plain
        )
        model = self._ring(demo, {}, pickup=PICKUP, levels=levels)
        assert _value(model, f"{SUM_1}/gain") == 1.0
        assert [_value(model, f"{SUM_1}/button_{k}") for k in (1, 2, 3, 4)] == [1.0] * 4

    def test_the_level_stays_when_the_errors_are_written_and_taken_back(self, demo):
        levels = [{"elements": ["BPM01"], "sum": 0.8}]
        model = self._ring(demo, {f"{SUM_1}/gain": 2.0}, levels=levels)
        clean = self._ring(demo, {})
        changed = self._shoot(model)
        np.testing.assert_allclose(changed[SUM_1], 1.6 * self._shoot(clean)[SUM_1], rtol=1e-14)
        model.set({f"{SUM_1}/gain": 1.0})
        based = self._shoot(model, shot=21.0)
        np.testing.assert_allclose(
            based[SUM_1], 0.8 * self._shoot(clean, shot=21.0)[SUM_1], rtol=1e-14
        )
        model.reset()
        engine.advance(model, 30.0)
        assert model.turn_state.settings.level_of("BPM01").sum == 0.8

    def test_another_set_of_errors_reads_on_the_same_level(self, demo):
        levels = [{"elements": ["BPM01"], "sum": 0.8, "buttons": 0.9}]
        block = {**self.QUIET, "levels": levels}
        clean = self._shoot(self._ring(demo, {}, **self.QUIET))
        for errors, factor in (
            ({}, 1.0),
            ({f"{SUM_1}/gain": 1.5}, 1.5),
            ({f"{SUM_2}/gain": 3}, 1.0),
        ):
            read = self._shoot(self._ring(demo, errors, **block))
            np.testing.assert_allclose(read[SUM_1], 0.8 * 0.9 * factor * clean[SUM_1], rtol=1e-13)

    def test_an_error_bound_is_the_errors_not_the_products(self, demo):
        levels = [{"elements": ["BPM01"], "sum": 0.05}]
        model = self._ring(demo, {f"{SUM_1}/gain": 0.1}, levels=levels)
        assert _value(model, f"{SUM_1}/gain") == 0.1
        with pytest.raises(ValueError, match="gain"):
            self._ring(demo, {f"{SUM_1}/gain": 0.05}, levels=levels)


def settings_pickups(settings: dict[str, Any]) -> Any:
    return settings["pyat"]["turn_by_turn"]["pickups"]


RECORD = 40  # samples of a record longer than TRIGGER + TURNS


def _long_ring(demo: dict[str, Any]) -> Any:
    settings = _settings(demo)
    settings["pyat"]["turn_by_turn"]["samples"] = RECORD
    model = engine.build(MODEL, [*demo["wiring"], *_turn_records()], demo["deck"], settings, {})
    engine.advance(model, 0.0)
    return model


class TestARecordLongerThanTheTrackedTurns:
    def test_every_array_holds_the_stated_samples(self, demo):
        model = _long_ring(demo)
        assert np.asarray(_value(model, X_1)).shape == (RECORD,)
        _first_shot(model)
        for name in (X_1, Y_1, SUM_1):
            assert np.asarray(_value(model, name)).shape == (RECORD,)
        assert _value(model, TURNS_TRACKED) == TURNS

    def test_the_tracked_turns_read_as_on_a_record_of_their_own_length(self, demo, ring):
        x, y = _first_shot(ring)
        long_x, long_y = _first_shot(_long_ring(demo))
        np.testing.assert_array_equal(long_x[:SAMPLES], x)
        np.testing.assert_array_equal(long_y[:SAMPLES], y)

    def test_the_samples_after_the_last_tracked_turn_read_the_beam_as_that_turn_left_it(self, demo):
        model = _long_ring(demo)
        _first_shot(model)
        total = np.asarray(_value(model, SUM_1))
        assert _value(model, TURNS_SURVIVED) == TURNS
        np.testing.assert_allclose(total[SAMPLES:], total[SAMPLES - 1], rtol=0.05)
        assert total[SAMPLES - 1] > 10 * abs(total[0]) + 0.1


SHOT_TURNS = "SR:DIAG:TBT:TURNS:SP"
FEWER = 8  # turns a shot tracks when the setting asks for fewer than TURNS


def _turns_ring(demo: dict[str, Any], active: dict[str, Any] | None = None, **words: Any) -> Any:
    record = _record("shot_turns", SHOT_TURNS, write=True)
    record["engine"].update(words)
    # The default a record carries is the start value the build computed for it.
    record["default"] = engine.start_values(demo["deck"], [record], _settings(demo))[SHOT_TURNS]
    records = [*demo["wiring"], *_turn_records(), record]
    model = engine.build(MODEL, records, demo["deck"], _settings(demo), active or {})
    engine.advance(model, 0.0)
    return model


class TestTheTurnsAShotTracks:
    def test_it_starts_at_the_blocks_turns(self, demo):
        model = _turns_ring(demo)
        assert _value(model, SHOT_TURNS) == TURNS
        _first_shot(model)
        assert _value(model, TURNS_TRACKED) == TURNS

    def test_it_starts_at_the_stated_start_and_a_reset_returns_it(self, demo):
        model = _turns_ring(demo, start=FEWER)
        assert _value(model, SHOT_TURNS) == FEWER
        model.set({SHOT_TURNS: TURNS})
        model.reset()
        assert _value(model, SHOT_TURNS) == FEWER

    def test_a_shot_tracks_the_written_turns_in_arrays_of_the_stated_samples(self, demo, ring):
        model = _turns_ring(demo)
        model.set({SHOT_TURNS: FEWER})
        x, _ = _first_shot(model)
        assert _value(model, TURNS_TRACKED) == FEWER
        assert _value(model, TURNS_SURVIVED) == FEWER
        assert x.shape == (SAMPLES,)
        # The turns tracked read as the same turns of a shot that tracks them all.
        full, _ = _first_shot(ring)
        np.testing.assert_array_equal(x[: TRIGGER + FEWER], full[: TRIGGER + FEWER])

    def test_the_active_scenario_states_the_turns(self, demo):
        model = _turns_ring(demo, active={SHOT_TURNS: FEWER})
        _first_shot(model)
        assert _value(model, TURNS_TRACKED) == FEWER

    @pytest.mark.parametrize("held", [0.0, TURNS + 1.0, 2.5])
    def test_a_turns_setting_out_of_reach_sets_no_shot_up(self, demo, held):
        model = _turns_ring(demo)
        model.set({SHOT_TURNS: held})
        _first_shot(model)
        assert _value(model, SHOT_STATUS) == ShotStatus.NOT_SET_UP
        assert _value(model, TURNS_TRACKED) == 0

    @pytest.mark.parametrize("start", [0, TURNS + 1, 2.5])
    def test_a_start_out_of_reach_stops_the_build(self, demo, start):
        record = _record("shot_turns", SHOT_TURNS, write=True)
        record["engine"]["start"] = start
        with pytest.raises(FacilityBuildError, match=f"from 1 to the block's {TURNS}"):
            engine.start_values(demo["deck"], [record], _settings(demo))

    def test_a_second_record_of_the_turns_stops_the_build(self, demo):
        records = [_record("shot_turns", name, write=True) for name in (SHOT_TURNS, "SIM:AGAIN")]
        with pytest.raises(FacilityBuildError, match="SIM:AGAIN both carry signal shot_turns"):
            engine.start_values(demo["deck"], records, _settings(demo))

    def test_a_shot_no_monitor_reads_is_tracked_for_its_first_turn_alone(self, demo):
        charge = "SR:DIAG:CHARGE:01"
        record = _record("shot_turns", SHOT_TURNS, write=True)
        record["default"] = float(FEWER)
        records = [
            *demo["wiring"],
            *_turn_records(),
            _record("element_charge", charge, element="BPM01"),
            record,
        ]
        model = engine.build(MODEL, records, demo["deck"], _settings(demo), {})
        engine.advance(model, 0.0)
        _deliver(model, 0.0, baseline=True)
        _deliver(model, 1.0, charge=2.0)
        engine.advance(model, 1.0)
        assert _value(model, SHOT_STATUS) == ShotStatus.TRACKED
        assert _value(model, TURNS_TRACKED) == 1
        assert _value(model, charge) == pytest.approx(2.0)
