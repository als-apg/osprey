"""The turn-by-turn fixture's shots behave as the TxT manual shows, end to end.

Each case builds the turn-by-turn fixture facility, serves it from an
evolving composite on a fake clock, and drives it as a client would: it
writes the monitors' arm records, the ring's switches and the chain's
request, and reads the ring's records back. No case reaches into an engine:
the injection chain makes every shot and the ring takes it as its inputs.

One case per behaviour (requirements 3 to 10): the armed handshake; a shot
while not armed, arming twice, a reset and a scenario change; the bunch lost
with the RF off and kept with it on; the stored beam before the trigger; the
pilot tone; shot-to-shot variation and reproduction in a second process; a
corrector change; and the noise where the sum is at the floor.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import at
import numpy as np
import pytest
import yaml

from osprey.simulation.engines import pyat as engine
from osprey.simulation.engines.pyat_turn_readout import TurnReadout
from osprey.simulation.engines.pyat_turn_state import ShotStatus, TurnByTurnModel
from osprey_connectors.simulation import engine_proxy
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.engine_runtime import EngineRoute, engine_route, parse_inventory
from osprey_facility.errors import FacilityBuildError
from tests.facility._turn_by_turn_fixture import (
    ARMED,
    ARMS,
    CURRENT_SETPOINT,
    DECK,
    FIXTURE,
    MONITORS,
    MONITORS_REACHED,
    PILOT_TONE,
    REQUEST,
    RF_SWITCH,
    RING,
    SAMPLES,
    SHOT_STATUS,
    TURN_SUM,
    TURN_X,
    TURN_Y,
    TURNS,
    TURNS_SURVIVED,
    TURNS_TRACKED,
    turn_by_turn_view,
)

#: The fake clock's start, in seconds.
T0 = 1000.0

#: The time from a request until every chain step has landed, in seconds.
SHOT_SETTLES_S = 0.1

#: The chain's cycle period, so each request finds the chain idle.
CYCLE_S = 1.0

#: Every turn array's address.
ARRAYS = frozenset((*TURN_X.values(), *TURN_Y.values(), *TURN_SUM.values()))

#: The stored current a stored-beam case sets on the chain.
STORED_CURRENT = 5.0

#: The stored current one shot adds: ring charge 1.5 * 0.8 * 0.6 at 2.0 per charge.
SHOT_CURRENT = 1.5 * 0.8 * 0.6 * 2.0

#: The corrector a corrector case changes, and the change, in its hardware unit (A).
CORRECTOR = "HCM36"
CORRECTOR_SETPOINT = "SR:MAG:HCM:36:CURRENT:SP"
CORRECTOR_CHANGE_A = 200.0

#: The scenario the render always carries.
SCENARIO = "still"


def _sample(turn: int, trigger_sample: int) -> int:
    """The array index of turn ``turn`` (turn 1 is the first injected turn)."""
    return trigger_sample + turn - 1


def _ring_settings() -> Any:
    models = yaml.safe_load((FIXTURE / "simulation" / "models.yaml").read_text())
    return next(model for model in models if model["name"] == RING)["settings"]


@pytest.fixture(scope="module")
def block() -> Any:
    prepared = engine.prepare(DECK, _ring_settings(), model=RING)
    assert prepared.turn_by_turn is not None
    return prepared.turn_by_turn


@pytest.fixture(scope="module")
def readout(block: Any) -> TurnReadout:
    return block.readout


@pytest.fixture(scope="module")
def view(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return turn_by_turn_view(tmp_path_factory.mktemp("turn_by_turn_shots"))


def test_the_view_states_a_float_records_start_value_as_a_float_and_no_type(view: Path) -> None:
    """A client's JSON tells 0 from 0.0, so the start value keeps its type in the view."""
    document = json.loads((view / "variables.json").read_text())
    (ring,) = [model for model in document["models"] if model["name"] == RING]
    entries = {
        entry["address"]: entry
        for record in ring["wiring"]
        for side in ("inputs", "reads")
        for entry in record.get(side, [])
    }
    scalars = [
        *ARMS.values(),
        *ARMED.values(),
        *(TURNS_TRACKED, TURNS_SURVIVED, MONITORS_REACHED, SHOT_STATUS, PILOT_TONE),
    ]
    for address in scalars:
        entry = entries[address]
        assert (type(entry["default"]), entry["default"]) == (float, 0.0), address
        assert "value_type" not in entry and "options" not in entry, address


class _Clock:
    def __init__(self) -> None:
        self.t_s = T0

    def __call__(self) -> float:
        return self.t_s


class _Ring:
    """The fixture served from an evolving composite, driven by its records."""

    def __init__(self, view: Path, *, state_dir: Path | None = None) -> None:
        self.clock = _Clock()
        self.composite = Composite(
            view, state_dir=state_dir, clock=self.clock, evolve=True, model_log=False
        )
        self.requests = 0
        self.composite.emitted()

    def later(self, seconds: float = CYCLE_S) -> None:
        self.clock.t_s += seconds

    def write(self, values: dict[str, float]) -> frozenset[str]:
        """Write ``values`` a cycle later; the names that changed."""
        self.later()
        self.composite.set(values)
        return self.composite.emitted()

    def arm(self) -> frozenset[str]:
        return self.write({ARMS[monitor]: 1.0 for monitor in MONITORS})

    def shoot(self) -> frozenset[str]:
        """Request a shot, let every chain step land, advance; the names that changed."""
        self.requests += 1
        self.write({REQUEST: float(self.requests)})
        self.later(SHOT_SETTLES_S)
        self.composite.advance()
        return self.composite.emitted()

    def settle(self) -> frozenset[str]:
        """One more advance at the same time; the names that changed."""
        self.composite.advance()
        return self.composite.emitted()

    def read(self, name: str) -> Any:
        return self.composite.get(name)

    def armed(self) -> np.ndarray:
        return np.array([float(self.read(ARMED[monitor])) for monitor in MONITORS])

    def arrays(self, addresses: dict[str, str]) -> np.ndarray:
        """One array per monitor, in deck order, as ``(monitors, samples)``."""
        return np.array([np.asarray(self.read(addresses[m]), dtype=float) for m in MONITORS])

    def all_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.arrays(TURN_X), self.arrays(TURN_Y), self.arrays(TURN_SUM)


def _armed_shot(view: Path, writes: dict[str, float] | None = None, shots: int = 1) -> _Ring:
    """A ring with ``writes`` applied, then ``shots`` armed shots."""
    ring = _Ring(view)
    if writes:
        ring.write(writes)
    for _ in range(shots):
        ring.arm()
        ring.shoot()
        ring.settle()
    return ring


@pytest.fixture(scope="module")
def rf_off(view: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _armed_shot(view, {RF_SWITCH: 0.0}).all_arrays()


@pytest.fixture(scope="module")
def rf_on(view: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _armed_shot(view, {RF_SWITCH: 1.0}).all_arrays()


# -- requirement 3: the armed handshake -----------------------------------------


def test_an_armed_shot_publishes_its_arrays_first_then_armed_drops_to_0(view: Path) -> None:
    ring = _Ring(view)
    assert (ring.armed() == 0.0).all()

    armed_up = ring.arm()
    assert set(ARMED.values()) <= armed_up
    assert (ring.armed() == 1.0).all()

    ring.requests += 1
    ring.write({REQUEST: float(ring.requests)})
    ring.later(SHOT_SETTLES_S)
    ring.composite.advance()
    # The arrays are readable while armed still reads 1.
    assert float(ring.read(TURNS_TRACKED)) == TURNS
    assert float(ring.read(SHOT_STATUS)) == ShotStatus.TRACKED
    assert float(ring.read(TURNS_SURVIVED)) == TURNS
    assert float(ring.read(MONITORS_REACHED)) == len(MONITORS)
    x, y, total = ring.all_arrays()
    assert x.shape == y.shape == total.shape == (len(MONITORS), SAMPLES)
    assert (total > 0.5).any(axis=1).all()
    assert (ring.armed() == 1.0).all()

    landed = ring.composite.emitted()
    assert ARRAYS <= landed
    assert {TURNS_TRACKED, TURNS_SURVIVED, MONITORS_REACHED, SHOT_STATUS} <= landed
    assert not set(ARMED.values()) & landed

    # Once the arrays are out, the next advance drops armed to 0, on its own.
    assert (ring.armed() == 0.0).all()
    dropped = ring.composite.emitted()
    assert set(ARMED.values()) <= dropped
    assert not ARRAYS & dropped


# -- requirement 4: unarmed, armed twice, reset, scenario change ----------------


def test_a_shot_while_not_armed_leaves_the_arrays_unchanged(view: Path) -> None:
    ring = _Ring(view)
    before = ring.all_arrays()

    landed = ring.shoot()
    landed |= ring.settle()

    assert not ARRAYS & landed
    assert float(ring.read(TURNS_TRACKED)) == 0.0
    for start, now in zip(before, ring.all_arrays(), strict=True):
        np.testing.assert_array_equal(now, start)


def test_arming_twice_is_harmless(view: Path) -> None:
    ring = _Ring(view)
    ring.arm()

    again = ring.arm()
    assert not set(ARMED.values()) & again
    assert (ring.armed() == 1.0).all()

    assert ARRAYS <= ring.shoot()
    ring.settle()
    assert (ring.armed() == 0.0).all()
    after_one = ring.all_arrays()

    # One shot spent the arming: the next finds nothing armed.
    landed = ring.shoot() | ring.settle()
    assert not ARRAYS & landed
    for one, now in zip(after_one, ring.all_arrays(), strict=True):
        np.testing.assert_array_equal(now, one)


def _no_shot_follows(ring: _Ring) -> None:
    """Advances without a request track nothing, whatever the delivery after the change."""
    landed: frozenset[str] = frozenset()
    before = ring.all_arrays()
    tracked = float(ring.read(TURNS_TRACKED))
    for _ in range(3):
        ring.later()
        landed |= ring.settle()
    ring.arm()
    ring.later()
    landed |= ring.settle()
    assert not ARRAYS & landed
    assert float(ring.read(TURNS_TRACKED)) == tracked
    for start, now in zip(before, ring.all_arrays(), strict=True):
        np.testing.assert_array_equal(now, start)


def test_a_reset_clears_armed_and_is_not_a_shot(view: Path) -> None:
    ring = _Ring(view)
    ring.arm()
    ring.shoot()
    ring.settle()
    ring.arm()
    assert (ring.armed() == 1.0).all()

    ring.composite.reset()
    ring.composite.emitted()

    assert (ring.armed() == 0.0).all()
    _no_shot_follows(ring)


def _activate(state_dir: Path, *names: str) -> None:
    """Write the active set, moving the file's modification time forward."""
    path = state_dir / "active_scenarios"
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
    stamp = max(before + 1_000_000, path.stat().st_mtime_ns)
    os.utime(path, ns=(stamp, stamp))


def test_a_scenario_change_clears_armed_and_is_not_a_shot(view: Path, tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    ring = _Ring(view, state_dir=state_dir)
    ring.arm()
    ring.shoot()
    ring.settle()
    ring.arm()
    assert (ring.armed() == 1.0).all()

    _activate(state_dir, SCENARIO)
    ring.later()

    assert (ring.armed() == 0.0).all()
    ring.composite.emitted()
    _no_shot_follows(ring)


# -- requirement 5: RF off the bunch is lost and decoheres; RF on it survives ---


def _oscillation(x: np.ndarray, first: int, last: int, trigger_sample: int) -> np.ndarray:
    """Each monitor's betatron amplitude over turns ``first..last``: the std about a line.

    The line takes out the slow orbit drift of the energy loss, so what is
    left is the oscillation of the centroid about it.
    """
    window = x[:, _sample(first, trigger_sample) : _sample(last, trigger_sample) + 1]
    turns = np.arange(window.shape[1])
    fit = np.polynomial.polynomial.polyfit(turns, window.T, 1)
    line = np.polynomial.polynomial.polyval(turns, fit)
    return np.asarray((window - line).std(axis=1))


def test_rf_off_the_sum_decays_to_the_floor_and_x_decoheres(
    rf_off: tuple[np.ndarray, np.ndarray, np.ndarray], block: Any, readout: TurnReadout
) -> None:
    x, _, total = rf_off
    trigger = block.trigger_sample
    first = total[:, _sample(1, trigger)]

    assert (total[:, _sample(110, trigger)] > 0.5 * first).all()
    assert (total[:, _sample(210, trigger)] < 0.5 * first).all()
    np.testing.assert_array_equal(total[:, _sample(TURNS, trigger)], readout.sum_floor)

    early = _oscillation(x, 1, 20, trigger)
    late = _oscillation(x, 161, 180, trigger)
    assert (late / early <= 0.5).all()


def test_rf_on_the_sum_holds_every_turn(
    rf_on: tuple[np.ndarray, np.ndarray, np.ndarray], block: Any
) -> None:
    _, _, total = rf_on
    trigger = block.trigger_sample
    first = total[:, _sample(1, trigger) : _sample(1, trigger) + 1]

    assert (total[:, trigger:] >= 0.95 * first).all()


# -- requirement 6: the stored beam before the trigger ---------------------------


def _pre_trigger(view: Path, *, rf: float, current: float, trigger_sample: int) -> np.ndarray:
    ring = _armed_shot(view, {RF_SWITCH: rf, CURRENT_SETPOINT: current})
    return ring.arrays(TURN_SUM)[:, :trigger_sample]


def test_with_rf_on_stored_current_shows_before_the_trigger(
    view: Path, block: Any, readout: TurnReadout
) -> None:
    pre = _pre_trigger(view, rf=1.0, current=STORED_CURRENT, trigger_sample=block.trigger_sample)

    level = STORED_CURRENT * readout.sum_per_stored
    assert level > readout.sum_floor + 10 * readout.sum_noise
    assert (pre > readout.sum_floor).all()
    assert abs(pre.mean() - level) < readout.sum_noise
    assert np.abs(pre - level).max() < 6 * readout.sum_noise


def test_with_rf_off_the_pre_trigger_sum_is_the_floor_whatever_the_current(
    view: Path, block: Any, readout: TurnReadout
) -> None:
    pre = _pre_trigger(view, rf=0.0, current=STORED_CURRENT, trigger_sample=block.trigger_sample)

    np.testing.assert_array_equal(pre, readout.sum_floor)


def test_at_zero_current_the_pre_trigger_sum_is_the_floor(
    view: Path, block: Any, readout: TurnReadout
) -> None:
    pre = _pre_trigger(view, rf=1.0, current=0.0, trigger_sample=block.trigger_sample)

    np.testing.assert_array_equal(pre, readout.sum_floor)


# -- requirement 7: the pilot tone -----------------------------------------------


def test_the_pilot_tone_spikes_every_tone_period_in_x_y_and_sum_and_off_none(
    view: Path, readout: TurnReadout
) -> None:
    tone_on = _armed_shot(view, {PILOT_TONE: 1.0}).all_arrays()
    tone_off = _armed_shot(view, {PILOT_TONE: 0.0}).all_arrays()
    on_tone = np.arange(SAMPLES) % readout.tone_period == 0

    for on, off in zip(tone_on, tone_off, strict=True):
        spikes = on - off
        assert (spikes[:, on_tone] != 0.0).all()
        np.testing.assert_array_equal(spikes[:, ~on_tone], 0.0)
    sum_spikes = tone_on[2] - tone_off[2]
    assert (sum_spikes[:, on_tone] > 0.0).all()
    assert np.median(sum_spikes[:, on_tone]) > 10 * readout.sum_noise


# -- requirement 8: shot to shot, and across processes ----------------------------


def test_consecutive_shots_differ_by_jitter_and_noise_and_the_stored_sum_grows(
    view: Path, block: Any, readout: TurnReadout
) -> None:
    ring = _Ring(view)
    trigger = block.trigger_sample
    shots = []
    for _ in range(2):
        ring.arm()
        ring.shoot()
        ring.settle()
        shots.append(ring.all_arrays())
    (x1, y1, sum1), (x2, y2, sum2) = shots

    first = _sample(1, trigger)
    for one, two, jitter in ((x1, x2, block.jitter[0]), (y1, y2, block.jitter[2])):
        moved = np.abs(two[:, first] - one[:, first])
        # Noise alone moves a sample by about position_noise; jitter by far more.
        assert np.median(moved) > 3 * readout.position_noise
        assert moved.max() < 100 * jitter
    # The first shot's stored current was zero; the second holds one shot's worth.
    np.testing.assert_array_equal(sum1[:, :trigger], readout.sum_floor)
    grown = sum2[:, :trigger].mean() - sum1[:, :trigger].mean()
    assert abs(grown - (SHOT_CURRENT * readout.sum_per_stored - readout.sum_floor)) < (
        readout.sum_noise
    )


#: A second process: serve the view, run the same writes, print every array.
_CHILD = """
import json, sys
from pathlib import Path
import numpy as np
from osprey_connectors.simulation.composite import Composite
view, writes = Path(sys.argv[1]), json.loads(sys.argv[2])
clock = {"t": 1000.0}
composite = Composite(view, clock=lambda: clock["t"], evolve=True, model_log=False)
composite.emitted()
for step in writes:
    clock["t"] += step["dt"]
    if step["values"]:
        composite.set(step["values"])
    else:
        composite.advance()
    composite.emitted()
print(json.dumps({name: [v.hex() for v in np.asarray(composite.get(name), float).tolist()]
                  for name in sys.argv[3:]}))
"""


def _writes() -> list[dict[str, Any]]:
    """Two armed shots with RF and tone on: arm, request, settle, twice."""
    arm = {ARMS[monitor]: 1.0 for monitor in MONITORS}
    steps: list[dict[str, Any]] = [{"dt": CYCLE_S, "values": {PILOT_TONE: 1.0}}]
    for shot in (1.0, 2.0):
        steps += [
            {"dt": CYCLE_S, "values": arm},
            {"dt": CYCLE_S, "values": {REQUEST: shot}},
            {"dt": SHOT_SETTLES_S, "values": {}},
            {"dt": 0.0, "values": {}},
        ]
    return steps


def test_the_same_writes_give_identical_arrays_in_two_python_processes(view: Path) -> None:
    """A fresh child process and this test process replay the same writes bit for bit.

    Two independent processes are compared: the child and this one, each with
    its own interpreter, import state and string-hash salt. A difference that
    every second process shows is always caught. One that only some processes
    show (it keys on per-process state such as the hash salt) is caught only
    when the two draws differ, which is less likely than with a third process.
    """
    names = [TURN_X["BPM01"], TURN_Y["BPM37"], TURN_SUM["BPM72"]]
    writes = _writes()

    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(view), json.dumps(writes), *names],
        capture_output=True,
        text=True,
        check=True,
    )
    child = json.loads(done.stdout.strip().splitlines()[-1])

    ring = _Ring(view)
    for step in writes:
        ring.later(step["dt"])
        if step["values"]:
            ring.composite.set(step["values"])
        else:
            ring.composite.advance()
        ring.composite.emitted()
    here = {name: [v.hex() for v in np.asarray(ring.read(name), float).tolist()] for name in names}
    assert here == child
    assert float(ring.read(TURNS_TRACKED)) == TURNS


# -- requirement 9: a corrector change --------------------------------------------


def test_a_corrector_change_between_shots_moves_the_first_turn_downstream_only(
    view: Path, block: Any, readout: TurnReadout
) -> None:
    lattice = at.load_lattice(str(DECK))
    names = [element.FamName for element in lattice]
    corrector = names.index(CORRECTOR)
    injection = block.injection_index
    where = np.array([names.index(monitor) for monitor in MONITORS])
    downstream = where > corrector
    upstream = (injection < where) & (where < corrector)
    assert downstream.sum() > 10 and upstream.sum() > 10

    def second_shot(change: float) -> np.ndarray:
        ring = _Ring(view)
        ring.arm()
        ring.shoot()
        ring.settle()
        ring.write({CORRECTOR_SETPOINT: change})
        ring.arm()
        ring.shoot()
        ring.settle()
        return ring.arrays(TURN_X)[:, _sample(1, block.trigger_sample)]

    held, changed = second_shot(0.0), second_shot(CORRECTOR_CHANGE_A)

    # Upstream the shot is the same shot: same jitter, same noise.
    assert np.abs(changed[upstream] - held[upstream]).max() < readout.position_noise
    moved = np.abs(changed[downstream] - held[downstream])
    assert np.median(moved) > 5 * block.jitter[0]


# -- requirement 10: noise where the sum is at the floor ---------------------------


def test_where_the_sum_is_at_the_floor_x_and_y_read_as_noise(
    rf_off: tuple[np.ndarray, np.ndarray, np.ndarray], block: Any, readout: TurnReadout
) -> None:
    x, y, total = rf_off
    trigger = block.trigger_sample
    floor = total <= readout.sum_floor
    # Before the trigger (no stored beam with the RF off) and after the loss.
    assert floor[:, :trigger].all()
    assert floor[:, _sample(TURNS, trigger)].all()

    for axis in (x, y):
        noise = axis[floor]
        assert 0.8 * readout.floor_noise < noise.std() < 1.2 * readout.floor_noise
        assert abs(noise.mean()) < 0.1 * readout.floor_noise
        # Much larger than the noise on a beam the monitor sees.
        assert noise.std() > 50 * readout.position_noise


# -- the channels of a real monitor: a labelled arm, a status word, counters --------

WORD = "SR:DIAG:BPM:01:WORD"
STARTED, COMPLETED = "SR:DIAG:BPM:01:STARTED", "SR:DIAG:BPM:01:COMPLETED"
TORO = "SR:DIAG:BPM:02:CHARGE"
DELAY = "SIM:DELIVERY:DELAY"

#: The scenarios that set the labelled arm, and how each states it.
SWITCHED_ON: dict[str, Any] = {"by-label": "Arm", "by-boolean": True}


def _with_real_channels(facility_dir: Path) -> None:
    """Give the first monitor a labelled arm, a whole-number flag, a word and two counters."""
    channels_file = facility_dir / "records" / "channels.yaml"
    channels = yaml.safe_load(channels_file.read_text())
    by_id = {channel["id"]: channel for channel in channels}
    by_id[ARMS["BPM01"]].update(value_type="bool", options=["Disarm", "Arm"])
    for address in (ARMED["BPM01"], SHOT_STATUS):
        by_id[address]["value_type"] = "int"
    device = by_id[ARMED["BPM01"]]["on"]
    channels += [
        *({"id": name, "value_type": "int", "on": device} for name in (WORD, STARTED, COMPLETED)),
        {"id": TORO, "on": by_id[ARMED["BPM02"]]["on"]},
        {"id": DELAY, "role": "setpoint", "on": device},
    ]
    channels_file.write_text(yaml.safe_dump(channels, sort_keys=False))
    models_file = facility_dir / "simulation" / "models.yaml"
    models = yaml.safe_load(models_file.read_text())
    (ring,) = [model for model in models if model["name"] == RING]
    ring["wiring"] += [
        {
            "reads": [{"address": WORD}],
            "element": "BPM01",
            "engine": {"signal": "armed_word", "bit": 5, "background": 2},
        },
        {
            "reads": [{"address": STARTED}, {"address": COMPLETED}],
            "element": "BPM01",
            "engine": {"signal": "record_count"},
        },
        {
            "reads": [{"address": TORO}],
            "element": "BPM02",
            "engine": {"signal": "element_charge"},
        },
        {"inputs": [{"address": DELAY}], "engine": {"signal": "delivery_delay"}},
    ]
    models_file.write_text(yaml.safe_dump(models, sort_keys=False))
    limits_file = facility_dir / "limits.yaml"
    limits = yaml.safe_load(limits_file.read_text())
    limits["records"] += [
        {"address": ARMS["BPM01"], "writable": True},
        {"address": DELAY, "writable": True, "min_value": 0.0, "max_value": 60.0},
    ]
    limits_file.write_text(yaml.safe_dump(limits, sort_keys=False))
    scenarios = facility_dir / "simulation" / "scenarios"
    scenarios.mkdir()
    for name, value in SWITCHED_ON.items():
        scenario = {"description": "The switch is on.", "overrides": {ARMS["BPM01"]: value}}
        (scenarios / f"{name}.yaml").write_text(yaml.safe_dump(scenario))


@pytest.fixture(scope="module")
def real_view(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return turn_by_turn_view(tmp_path_factory.mktemp("real_channels"), _with_real_channels)


def _typed(ring: _Ring, *names: str) -> list[tuple[type, Any]]:
    return [(type(value), value) for value in map(ring.read, names)]


@pytest.mark.parametrize("on", [1, True, "Arm"], ids=repr)
def test_a_real_monitors_channels_follow_a_shot(real_view: Path, on: Any) -> None:
    ring = _Ring(real_view)
    arm, armed = ARMS["BPM01"], ARMED["BPM01"]
    assert _typed(ring, arm, armed, WORD, STARTED, COMPLETED) == [
        (str, "Disarm"),
        (int, 0),
        (int, 2),
        (int, 0),
        (int, 0),
    ]
    assert {armed, WORD} <= ring.write({arm: on})
    assert _typed(ring, arm, armed, WORD) == [(str, "Arm"), (int, 1), (int, 34)]

    landed = ring.shoot()
    assert {TURN_X["BPM01"], SHOT_STATUS, TORO} <= landed
    assert not landed & {armed, WORD, STARTED, COMPLETED}
    assert _typed(ring, SHOT_STATUS) == [(int, 1)]
    assert ring.read(TORO) == pytest.approx(1.5 * 0.8 * 0.6)
    assert {armed, WORD, STARTED, COMPLETED} <= ring.settle()
    assert _typed(ring, armed, WORD, STARTED, COMPLETED) == [(int, 0), (int, 2), (int, 1), (int, 1)]

    ring.write({arm: "Disarm"})
    assert ring.read(arm) == "Disarm"


def test_an_unarmed_shot_posts_a_wired_charge_by_itself(real_view: Path) -> None:
    ring = _Ring(real_view)
    for _ in range(2):
        landed = ring.shoot()
        assert {TORO, SHOT_STATUS} <= landed
        assert not ARRAYS & landed
    assert ring.settle() == frozenset()


def test_a_delayed_delivery_is_a_deadline_of_the_simulator(real_view: Path) -> None:
    """No chain step and no write falls on the delivery: the deadline alone brings it."""
    ring = _Ring(real_view)
    ring.write({DELAY: 30.0})
    ring.write({ARMS["BPM01"]: "Arm"})
    landed = ring.shoot()
    assert {ARMED["BPM01"], WORD, SHOT_STATUS} <= landed
    assert not landed & {*ARRAYS, STARTED}
    due = ring.clock.t_s + 30.0
    steps = []
    while (deadline := ring.composite.next_deadline()) is not None and deadline <= due:
        ring.clock.t_s = max(ring.clock.t_s, deadline)
        if names := ring.settle() & {*ARRAYS, STARTED, COMPLETED, ARMED["BPM01"]}:
            steps.append((ring.clock.t_s, names))
    arrays = {each["BPM01"] for each in (TURN_X, TURN_Y, TURN_SUM)}
    assert steps == [(pytest.approx(due), arrays), (pytest.approx(due), {STARTED, COMPLETED})]


@pytest.mark.parametrize("value", [-1.0, 60.5])
def test_the_build_stops_on_a_scenario_whose_delay_no_model_takes(
    tmp_path: Path, value: float
) -> None:
    """Limits that allow the value do not help: the active scenario would fail the ring."""

    def edit(facility_dir: Path) -> None:
        _with_real_channels(facility_dir)
        limits_file = facility_dir / "limits.yaml"
        limits = yaml.safe_load(limits_file.read_text())
        limits["records"][-1].update(min_value=-100.0, max_value=100.0)
        limits_file.write_text(yaml.safe_dump(limits, sort_keys=False))
        scenario = {"description": "Late.", "overrides": {DELAY: value}}
        (facility_dir / "simulation" / "scenarios" / "late.yaml").write_text(
            yaml.safe_dump(scenario)
        )

    with pytest.raises(FacilityBuildError) as caught:
        turn_by_turn_view(tmp_path, edit)
    assert (caught.value.record_id, caught.value.record_kind) == ("late", "scenario")
    assert f"`overrides.{DELAY}`: {value} is no delivery_delay" in caught.value.detail


def test_a_scenario_change_drops_a_delivery_to_come(real_view: Path, tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    ring = _Ring(real_view, state_dir=state_dir)
    ring.write({DELAY: 5.0})
    ring.write({ARMS["BPM01"]: "Arm"})
    ring.shoot()
    _activate(state_dir, "by-label")
    ring.later(10.0)
    assert ring.read(COMPLETED) == 0
    ring.settle()
    ring.later(10.0)
    assert not ring.settle() & {*ARRAYS, STARTED, COMPLETED}
    assert not np.any(ring.read(TURN_SUM["BPM01"]))


def test_a_failed_model_shows_in_the_alarm_alone_where_a_channel_is_no_float(
    real_view: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a client that waits for ``armed`` to read 0 must know."""
    ring = _Ring(real_view)
    ring.write({ARMS["BPM01"]: "Arm", ARMS["BPM02"]: 1.0})
    ring.shoot()
    ring.settle()
    arrays = [ring.read(TURN_X["BPM01"]).copy(), ring.read(TURN_SUM["BPM01"]).copy()]
    whole = (ARMED["BPM01"], WORD, STARTED, COMPLETED)
    served = _typed(ring, *whole)
    names = [ARMS["BPM01"], *whole, ARMED["BPM02"], TORO, TURN_X["BPM01"], TURN_SUM["BPM01"]]
    assert ring.composite.output_severity(names) == {}

    def failing(*_args: Any) -> Any:
        raise RuntimeError("the model broke")

    monkeypatch.setattr(TurnByTurnModel, "_get", failing)
    ring.read(ARMED["BPM02"])
    ring.write({ARMS["BPM01"]: "Arm"})

    # The write is taken; the flag reads 0, the count and the arrays are the old shot's.
    assert ring.read(ARMS["BPM01"]) == "Arm"
    assert _typed(ring, *whole) == served == [(int, 0), (int, 2), (int, 1), (int, 1)]
    np.testing.assert_array_equal(ring.read(TURN_X["BPM01"]), arrays[0])
    np.testing.assert_array_equal(ring.read(TURN_SUM["BPM01"]), arrays[1])
    assert np.isnan([ring.read(ARMED["BPM02"]), ring.read(TORO)]).all()
    assert ring.composite.output_severity(names) == {name: {"condition": "udf"} for name in names}


def test_a_switch_takes_no_other_value(real_view: Path) -> None:
    ring = _Ring(real_view)
    for value in (2, 0.5, "arm"):
        with pytest.raises(Exception, match="not a valid bool"):
            ring.composite.set({ARMS["BPM01"]: value})
    assert ring.read(ARMS["BPM01"]) == "Disarm"


@pytest.mark.parametrize("scenario", SWITCHED_ON)
def test_a_scenario_sets_a_switch_and_the_ring_still_serves(
    real_view: Path, tmp_path: Path, scenario: str
) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    ring = _Ring(real_view, state_dir=state_dir)
    _activate(state_dir, scenario)
    ring.later()
    assert _typed(ring, ARMS["BPM01"], ARMED["BPM01"], WORD) == [(str, "Arm"), (int, 0), (int, 2)]
    # The model was built again with the scenario's value and takes the next shot.
    ring.write({ARMS["BPM02"]: 1.0})
    assert TURN_X["BPM02"] in ring.shoot()


# -- the same channels, built with the engine in a process of its own ---------------

_HOST = (sys.executable, "-m", "osprey_connectors.simulation._engine_host")


@pytest.fixture(scope="module")
def hosted(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """The real channels' view built through an engine host, and the start values it answered."""
    done = subprocess.run(
        [*_HOST, "--inventory"], capture_output=True, text=True, timeout=120, check=True
    )
    route = EngineRoute(
        key="image@sha256:real-channels",
        image="va-image:real-channels",
        inventory=parse_inventory(json.loads(done.stdout)),
        declared={"pyat": "osprey-framework"},
        declared_packages=(),
        mounts=(),
        launcher=lambda _route: [*_HOST, "--serve"],
    )
    starts: dict[str, Any] = {}
    real = engine_proxy.EngineHostSession.call

    def call(self: Any, engine: str, fn: str, args: Any, kwargs: Any) -> object:
        answer = real(self, engine, fn, args, kwargs)
        if (engine, fn) == ("pyat", "start_values"):
            starts.update(answer)  # type: ignore[call-overload]
        return answer

    with pytest.MonkeyPatch.context() as patch, engine_route(route):
        patch.setattr(engine_proxy.EngineHostSession, "call", call)
        view = turn_by_turn_view(tmp_path_factory.mktemp("hosted"), _with_real_channels)
    return view, starts


def test_an_engine_host_answers_whole_and_float_start_values_as_such(
    hosted: tuple[Path, dict[str, Any]],
) -> None:
    _, starts = hosted
    whole = {ARMS["BPM01"]: 0, ARMED["BPM01"]: 0, SHOT_STATUS: 0, WORD: 2, STARTED: 0, COMPLETED: 0}
    floats = (ARMS["BPM02"], ARMED["BPM02"], TURNS_TRACKED, TORO)
    assert {name: starts[name] for name in whole} == whole
    assert {type(starts[name]) for name in whole} == {int}
    assert {type(starts[name]) for name in floats} == {float}


def test_a_view_built_through_an_engine_host_is_the_same_bytes(
    hosted: tuple[Path, dict[str, Any]], real_view: Path
) -> None:
    def files(view: Path) -> dict[str, bytes]:
        return {
            path.relative_to(view).as_posix(): path.read_bytes()
            for path in sorted(view.rglob("*"))
            if path.is_file()
        }

    routed, in_process = files(hosted[0]), files(real_view)
    assert "variables.json" in in_process
    assert sorted(routed) == sorted(in_process)
    assert [name for name in routed if routed[name] != in_process[name]] == []


def test_a_view_built_through_an_engine_host_takes_a_shot(
    hosted: tuple[Path, dict[str, Any]],
) -> None:
    ring = _Ring(hosted[0])
    arm, armed = ARMS["BPM01"], ARMED["BPM01"]
    ring.write({arm: "Arm"})
    assert _typed(ring, arm, armed, WORD) == [(str, "Arm"), (int, 1), (int, 34)]
    assert TURN_X["BPM01"] in ring.shoot()
    ring.settle()
    assert _typed(ring, armed, WORD, STARTED, COMPLETED) == [(int, 0), (int, 2), (int, 1), (int, 1)]
