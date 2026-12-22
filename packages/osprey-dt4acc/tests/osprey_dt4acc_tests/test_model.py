"""The model the engine builds: writes, reads, calibration and the solve state.

Tests that solve take the ``dt4acc_lib`` fixture and skip where the library is
absent. The record checks of ``start_values`` and ``build``, ``prepare`` and
``error_text`` run before anything is solved and need no library.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import at
import numpy as np
import pytest

from osprey_connectors.simulation.engines import wired_channels
from osprey_dt4acc import engine
from osprey_dt4acc.deck import ElementStop, load_deck
from osprey_dt4acc.model import Dt4accModel, NoClosedOrbit, RequestRefused, channels
from osprey_dt4acc_tests._harness.ring import (
    HORIZONTAL_CORRECTORS,
    MONITORS,
    QUAD_K,
    REPEATED_NAME,
    RF_CAVITY,
    VERTICAL_CORRECTORS,
    ring_variant,
    save_deck,
    synthetic_ring,
)
from osprey_facility.errors import FacilityBuildError

MODEL = "SR"
HCM, HCM_RB = "SR:HCM01:SP", "SR:HCM01:RB"
VCM = "SR:VCM03:SP"
QF, QF_RB = "SR:QF01:SP", "SR:QF01:RB"
RF_FREQ, RF_VOLT = "SR:RF:FREQ:SP", "SR:RF:VOLT:RB"
TUNE_X, TUNE_Y = "SR:TUNE:X", "SR:TUNE:Y"
BETA_X = "SR:BPM01:BETA:X"
BPMS_X = tuple(f"SR:BPM{n + 1:02d}:X" for n in range(len(MONITORS)))
BPMS_Y = tuple(f"SR:BPM{n + 1:02d}:Y" for n in range(len(MONITORS)))
READINGS = frozenset({*BPMS_X, *BPMS_Y, TUNE_X, TUNE_Y, BETA_X})

#: A corrector kick in rad, large enough to move the orbit by tens of micrometres.
KICK = 2e-5
#: An RF frequency step in Hz: a momentum offset of order 1e-4.
FREQUENCY_STEP = 500.0

#: Marks a test that solves: it skips where dt4acc-lib is absent.
needs_lib = pytest.mark.usefixtures("dt4acc_lib")


def record(
    address: str,
    engine_block: dict[str, Any],
    *,
    element: str | None = None,
    write: bool = False,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One wiring record as the facility build hands it over."""
    wired: dict[str, Any] = {
        "id": f"wire-{address}",
        "inputs" if write else "reads": [{"address": address}],
        "element": element,
        "direction": "write" if write else "read",
        "engine": engine_block,
    }
    if calibration is not None:
        wired["calibration"] = calibration
    return wired


def linear(gain: float, offset: float = 0.0, *, scaling: str | None = None) -> dict[str, Any]:
    """A linear calibration record: physics = gain * hardware + offset."""
    calibration: dict[str, Any] = {"curve": {"linear": {"gain": gain, "offset": offset}}}
    if scaling is not None:
        calibration["energy_scaling"] = scaling
    return calibration


def wiring(**calibrations: dict[str, Any]) -> list[dict[str, Any]]:
    """The harness ring's wiring: correctors, a quadrupole, the cavity, every monitor, tunes.

    A keyword names an address (``:`` as ``_``) and gives that record a calibration.
    """

    def cal(address: str) -> dict[str, Any] | None:
        return calibrations.get(address.replace(":", "_"))

    records = [
        record(HCM, {"property": "x_kick"}, element=HORIZONTAL_CORRECTORS[0], write=True),
        record(HCM_RB, {"property": "x_kick"}, element=HORIZONTAL_CORRECTORS[0]),
        record(VCM, {"property": "y_kick"}, element=VERTICAL_CORRECTORS[2], write=True),
        record(QF, {"property": "main_strength"}, element="QF_01", write=True, calibration=cal(QF)),
        record(QF_RB, {"property": "main_strength"}, element="QF_01", calibration=cal(QF_RB)),
        record(RF_FREQ, {"property": "frequency"}, element=RF_CAVITY, write=True),
        record(RF_VOLT, {"property": "voltage"}, element=RF_CAVITY),
        record(TUNE_X, {"result": "tune", "axis": "x"}),
        record(TUNE_Y, {"result": "tune", "axis": "y"}),
        record(
            BETA_X,
            {"result": "twiss", "parameter": "beta", "axis": "x"},
            element=MONITORS[0],
        ),
    ]
    for monitor, x, y in zip(MONITORS, BPMS_X, BPMS_Y, strict=True):
        records.append(
            record(x, {"result": "orbit", "axis": "x"}, element=monitor, calibration=cal(x))
        )
        records.append(record(y, {"result": "orbit", "axis": "y"}, element=monitor))
    return records


@pytest.fixture
def deck(tmp_path: Path) -> Path:
    """The harness ring saved as a deck."""
    return save_deck(synthetic_ring(), tmp_path / "ring.json")


def plain_orbit(deck: Path, **changes: Any) -> tuple[np.ndarray, np.ndarray]:
    """The closed orbit at every monitor solved with pyAT alone, after *changes*.

    A keyword names an element; its value maps attribute names to values.
    """
    ring = at.load_lattice(str(deck))
    for name, attributes in changes.items():
        (element,) = ring[name]
        for attribute, value in attributes.items():
            setattr(element, attribute, value)
    monitors = [index for index, element in enumerate(ring) if element.FamName in MONITORS]
    _, _, data = ring.get_optics(refpts=monitors)
    return data["closed_orbit"][:, 0], data["closed_orbit"][:, 2]


def read(model: Dt4accModel, names: tuple[str, ...]) -> np.ndarray:
    values = model.get(list(names))
    return np.array([values[name] for name in names])


# -- prepare and error_text --------------------------------------------------------------


def test_prepare_states_a_periodic_ring_of_the_deck_length(deck: Path) -> None:
    prepared = engine.prepare(deck, None, model=MODEL)

    assert prepared == engine.Prepared(solve="periodic", length_m=load_deck(deck).length_m)
    assert prepared.length_m > 0


def test_prepare_refuses_settings_naming_the_model(deck: Path) -> None:
    with pytest.raises(FacilityBuildError) as stop:
        engine.prepare(deck, {"dt4acc": {"solve": "single_pass"}}, model=MODEL)

    assert stop.value.kind == "engine-invalid"
    assert stop.value.record_id == MODEL
    assert "takes no settings" in str(stop.value) and "dt4acc" in str(stop.value)


def test_error_text_gives_a_no_closed_orbit_its_own_line_and_names_other_types() -> None:
    assert engine.error_text(NoClosedOrbit("no closed orbit:\n  Unstable ring")) == (
        "no closed orbit: Unstable ring"
    )
    assert engine.error_text(ValueError("bad  value")) == "ValueError: bad value"
    assert engine.error_text(RuntimeError()) == "RuntimeError"


def test_the_error_tuples_hold_the_engine_s_own_exceptions() -> None:
    assert engine.SOLVE_ERRORS == (NoClosedOrbit,)
    assert engine.REFUSAL_ERRORS == (engine.RequestRefused,)
    assert issubclass(engine.RequestRefused, ValueError)


def test_undefined_is_none_for_a_model_the_engine_did_not_build() -> None:
    assert engine.undefined(object()) is None


# -- start_values: the record checks -----------------------------------------------------


def test_start_values_checks_every_record_and_names_the_one_refused(deck: Path) -> None:
    refused = record("SR:BA01:SP", {"property": "main_strength"}, element="BA_01", write=True)

    with pytest.raises(FacilityBuildError) as stop:
        engine.start_values(deck, [*wiring(), refused], None)

    assert stop.value.record_id == "wire-SR:BA01:SP"
    assert stop.value.record_kind == "wiring"
    assert "Dipole" in str(stop.value)


def test_start_values_refuses_a_record_outside_the_vocabulary(deck: Path) -> None:
    refused = record("SR:QF01:ROLL", {"property": "roll"}, element="QF_01", write=True)

    with pytest.raises(FacilityBuildError) as stop:
        engine.start_values(deck, [*wiring(), refused], None)

    assert stop.value.record_id == "wire-SR:QF01:ROLL"
    assert "roll" in str(stop.value)


def test_a_repeated_element_id_raises_a_stop_carrying_the_record_id(tmp_path: Path) -> None:
    deck = save_deck(ring_variant("repeated_name"), tmp_path / "repeated.json")

    with pytest.raises(ElementStop) as stop:
        engine.start_values(deck, wiring(), None)

    assert stop.value.record_id == f"wire-{QF}"
    assert stop.value.element == REPEATED_NAME
    assert stop.value.count == 2


def test_build_raises_the_same_stop_for_a_repeated_element_id(tmp_path: Path) -> None:
    deck = save_deck(ring_variant("repeated_name"), tmp_path / "repeated.json")

    with pytest.raises(ElementStop) as stop:
        engine.build(MODEL, wiring(), deck, None)

    assert stop.value.record_id == f"wire-{QF}"


def test_a_table_calibration_without_inverse_stops_naming_the_record(deck: Path) -> None:
    table = {"curve": {"table": {"grid": [0.0, 1.0], "values": [0.0, 2.0]}}}

    with pytest.raises(FacilityBuildError) as stop:
        engine.start_values(deck, wiring(SR_QF01_RB=table), None)

    assert stop.value.record_id == f"wire-{QF_RB}"
    assert "inverse" in str(stop.value)


def test_an_energy_scaling_other_than_brho_or_none_stops_naming_the_record(deck: Path) -> None:
    loaded = load_deck(deck)
    assert channels(wiring(SR_QF01_SP=linear(0.8, scaling="none")), loaded)
    assert channels(wiring(SR_QF01_SP=linear(0.8, scaling="brho")), loaded)

    with pytest.raises(FacilityBuildError) as stop:
        engine.start_values(deck, wiring(SR_QF01_SP=linear(0.8, scaling="momentum")), None)

    assert stop.value.kind == "engine-invalid"
    assert stop.value.record_id == f"wire-{QF}"
    assert "energy_scaling" in str(stop.value) and "momentum" in str(stop.value)


def test_an_id_dt4acc_lib_resolves_to_another_element_stops_naming_the_record(
    tmp_path: Path,
) -> None:
    # QF_01 carries a UUID, so its id is the UUID; QF_02 is renamed QF_01 and has
    # no UUID, so the deck check finds QF_02 for "QF_01". dt4acc-lib takes the
    # first element whose FamName is "QF_01": the one with the UUID.
    ring = synthetic_ring()
    first = int(ring.get_uint32_index("QF_01")[0])
    second = int(ring.get_uint32_index("QF_02")[0])
    ring[first].UUID = "qf-01-uuid"
    ring[second].FamName = "QF_01"
    deck = save_deck(ring, tmp_path / "partial-uuid.json")

    with pytest.raises(FacilityBuildError) as stop:
        engine.start_values(deck, wiring(), None)

    assert stop.value.kind == "engine-invalid"
    assert stop.value.record_id == f"wire-{QF}"
    assert f"index {second}" in str(stop.value) and f"index {first}" in str(stop.value)


def test_build_refuses_an_active_key_that_is_no_wired_setpoint(deck: Path) -> None:
    with pytest.raises(ValueError, match="SR:QF01:RB"):
        engine.build(MODEL, wiring(), deck, None, active={QF_RB: 1.0})


# -- start_values: the values ------------------------------------------------------------


@needs_lib
def test_start_values_key_set_equals_the_wired_addresses(deck: Path) -> None:
    records = wiring()

    values = engine.start_values(deck, records, None)

    assert set(values) == {wired["address"] for wired in wired_channels(records)}
    assert list(values) == sorted(values)
    assert all(isinstance(value, float) and math.isfinite(value) for value in values.values())


@needs_lib
def test_start_values_are_the_deck_s_in_hardware_units(deck: Path) -> None:
    # QF in a unit 1/0.8 of the strength, monitor x in mm.
    values = engine.start_values(
        deck, wiring(SR_QF01_SP=linear(0.8), SR_BPM01_X=linear(1e-3)), None
    )

    assert values[QF] == pytest.approx(QUAD_K / 0.8, rel=1e-12)
    assert values[QF_RB] == pytest.approx(QUAD_K, rel=1e-12)
    assert values[HCM] == 0.0
    assert values[RF_FREQ] == pytest.approx(float(synthetic_ring()[RF_CAVITY][0].Frequency))
    assert values[RF_VOLT] == pytest.approx(float(synthetic_ring()[RF_CAVITY][0].Voltage))
    x, y = plain_orbit(deck)
    assert values[BPMS_X[0]] == pytest.approx(x[0] / 1e-3, rel=1e-9, abs=1e-12)
    assert values[BPMS_Y[0]] == pytest.approx(y[0], rel=1e-9, abs=1e-15)
    ring = at.load_lattice(str(deck))
    _, ringdata, _ = ring.get_optics()
    assert values[TUNE_X] == pytest.approx(ringdata["tune"][0], rel=1e-9)


@needs_lib
def test_start_values_stop_a_deck_with_no_closed_orbit(tmp_path: Path) -> None:
    ring = synthetic_ring()
    for quadrupole in ring["QF_*"]:
        quadrupole.K = 5 * QUAD_K
    deck = save_deck(ring, tmp_path / "unstable.json")

    with pytest.raises(FacilityBuildError) as stop:
        engine.start_values(deck, wiring(), None)

    assert stop.value.kind == "engine-invalid"
    assert stop.value.record_id == "unstable"
    assert "no closed orbit" in str(stop.value)


# -- the model: writes and reads ---------------------------------------------------------


@needs_lib
def test_the_closed_orbit_equals_plain_pyat_after_corrector_writes(deck: Path) -> None:
    model = engine.build(MODEL, wiring(), deck, None)
    before = read(model, BPMS_X)

    model.set({HCM: KICK, VCM: -KICK})

    x, y = plain_orbit(
        deck,
        **{
            HORIZONTAL_CORRECTORS[0]: {"KickAngle": np.array([KICK, 0.0])},
            VERTICAL_CORRECTORS[2]: {"KickAngle": np.array([0.0, -KICK])},
        },
    )
    assert read(model, BPMS_X) == pytest.approx(x, rel=1e-9, abs=1e-15)
    assert read(model, BPMS_Y) == pytest.approx(y, rel=1e-9, abs=1e-15)
    assert np.max(np.abs(read(model, BPMS_X) - before)) > 1e-5
    assert np.max(np.abs(y)) > 1e-5
    assert model.get([HCM_RB])[HCM_RB] == KICK


@needs_lib
def test_a_linear_calibration_round_trips_and_brho_changes_nothing(deck: Path) -> None:
    plain = engine.build(MODEL, wiring(), deck, None)
    calibrated = engine.build(
        MODEL, wiring(SR_QF01_SP=linear(0.8, 0.1), SR_QF01_RB=linear(0.8, 0.1)), deck, None
    )
    scaled = engine.build(
        MODEL,
        wiring(
            SR_QF01_SP=linear(0.8, 0.1, scaling="brho"),
            SR_QF01_RB=linear(0.8, 0.1, scaling="brho"),
        ),
        deck,
        None,
    )
    hardware = 2.0
    physics = 0.8 * hardware + 0.1

    plain.set({QF: physics})
    calibrated.set({QF: hardware})
    scaled.set({QF: hardware})

    assert calibrated.get([QF, QF_RB]) == pytest.approx({QF: hardware, QF_RB: hardware}, rel=1e-12)
    assert scaled.get([QF, QF_RB]) == pytest.approx({QF: hardware, QF_RB: hardware}, rel=1e-12)
    assert plain.get([QF_RB])[QF_RB] == pytest.approx(physics, rel=1e-12)
    expected = read(plain, (*BPMS_X, TUNE_X))
    assert read(calibrated, (*BPMS_X, TUNE_X)) == pytest.approx(expected, rel=1e-12, abs=1e-18)
    assert read(scaled, (*BPMS_X, TUNE_X)) == pytest.approx(expected, rel=1e-12, abs=1e-18)


@needs_lib
def test_a_monitor_calibration_reads_the_orbit_in_hardware_units(deck: Path) -> None:
    metres = engine.build(MODEL, wiring(), deck, None)
    millimetres = engine.build(MODEL, wiring(SR_BPM02_X=linear(1e-3)), deck, None)

    metres.set({HCM: KICK})
    millimetres.set({HCM: KICK})

    assert millimetres.get([BPMS_X[1]])[BPMS_X[1]] == pytest.approx(
        metres.get([BPMS_X[1]])[BPMS_X[1]] / 1e-3, rel=1e-12
    )


@needs_lib
def test_an_rf_frequency_write_moves_the_orbit_at_a_dispersive_monitor(deck: Path) -> None:
    model = engine.build(MODEL, wiring(), deck, None)
    frequency = model.get([RF_FREQ])[RF_FREQ]
    before = read(model, BPMS_X)

    model.set({RF_FREQ: frequency + FREQUENCY_STEP})

    after = read(model, BPMS_X)
    # Dispersion is about 1.87 m at every monitor: the orbit moves alike at all of them.
    assert np.min(np.abs(after - before)) > 1e-5
    x, _ = plain_orbit(deck, **{RF_CAVITY: {"Frequency": frequency + FREQUENCY_STEP}})
    assert after == pytest.approx(x, rel=1e-9, abs=1e-15)


@needs_lib
def test_an_over_focusing_write_leaves_the_readings_undefined_and_setpoints_serving(
    deck: Path,
) -> None:
    model = engine.build(MODEL, wiring(), deck, None)
    assert engine.undefined(model) is None

    model.set({QF: 5 * QUAD_K, HCM: KICK})

    answer = engine.undefined(model)
    assert answer is not None
    reason, readings = answer
    assert "no closed orbit" in reason and "Unstable ring" in reason
    assert readings == READINGS
    values = model.get(list(model.supported_variables))
    assert all(math.isnan(values[name]) for name in READINGS)
    assert values[QF] == values[QF_RB] == 5 * QUAD_K
    assert values[HCM] == values[HCM_RB] == KICK
    with pytest.raises(NoClosedOrbit, match="Unstable ring"):
        model.require_solve()


@needs_lib
def test_a_restoring_write_brings_the_solve_back(deck: Path) -> None:
    model = engine.build(MODEL, wiring(), deck, None)
    design = read(model, (*BPMS_X, TUNE_X, BETA_X))

    model.set({QF: 5 * QUAD_K})
    model.set({HCM: KICK})
    assert engine.undefined(model) is not None
    model.set({QF: QUAD_K, HCM: 0.0})

    assert engine.undefined(model) is None
    assert read(model, (*BPMS_X, TUNE_X, BETA_X)) == pytest.approx(design, rel=1e-12, abs=1e-18)
    model.require_solve()


@needs_lib
def test_reset_returns_to_the_start_values(deck: Path) -> None:
    start = {QF: 1.05 * QUAD_K}
    model = engine.build(MODEL, wiring(), deck, None, active=start)
    names = list(model.supported_variables)
    started = model.get(names)

    model.set({HCM: KICK, RF_FREQ: started[RF_FREQ] + FREQUENCY_STEP})
    model.set({QF: 5 * QUAD_K})
    model.reset()

    assert engine.undefined(model) is None
    assert model.get(names) == pytest.approx(started, rel=1e-12, abs=1e-18)
    assert model.get([QF])[QF] == start[QF]


@needs_lib
def test_build_starts_each_active_setpoint_at_its_hardware_value(deck: Path) -> None:
    active = {QF: 1.5, HCM: KICK}
    model = engine.build(MODEL, wiring(SR_QF01_SP=linear(0.8)), deck, None, active=active)

    values = model.get([QF, QF_RB, HCM, HCM_RB, *BPMS_X])

    assert values[QF] == pytest.approx(1.5, rel=1e-12)
    assert values[QF_RB] == pytest.approx(0.8 * 1.5, rel=1e-12)
    assert values[HCM] == values[HCM_RB] == KICK
    x, _ = plain_orbit(
        deck,
        QF_01={"K": 0.8 * 1.5},
        **{HORIZONTAL_CORRECTORS[0]: {"KickAngle": np.array([KICK, 0.0])}},
    )
    assert [values[name] for name in BPMS_X] == pytest.approx(x, rel=1e-9, abs=1e-15)


@needs_lib
def test_an_unstable_start_state_is_built_and_reported_undefined(deck: Path) -> None:
    model = engine.build(MODEL, wiring(), deck, None, active={QF: 5 * QUAD_K})

    answer = engine.undefined(model)

    assert answer is not None and answer[1] == READINGS
    assert model.get([QF])[QF] == 5 * QUAD_K


@needs_lib
def test_readings_are_read_only_and_setpoints_writable(deck: Path) -> None:
    model = engine.build(MODEL, wiring(), deck, None)
    variables = model.supported_variables

    writable = {name for name, variable in variables.items() if not variable.read_only}

    assert writable == {HCM, VCM, QF, RF_FREQ}
    with pytest.raises(Exception, match="read-only"):
        model.set({QF_RB: 1.0})


@needs_lib
def test_writes_never_touch_the_cached_deck(deck: Path) -> None:
    loaded = load_deck(deck)
    pristine = copy.deepcopy(loaded.lattice)
    model = engine.build(MODEL, wiring(), deck, None, active={QF: 1.1 * QUAD_K})

    model.set({HCM: KICK, QF: 5 * QUAD_K, RF_FREQ: 1.0e8})

    assert load_deck(deck) is loaded
    for kept, written in zip(pristine, loaded.lattice, strict=True):
        assert kept.equals(written)


@needs_lib
def test_twiss_and_tunes_on_both_axes_equal_plain_pyat(deck: Path) -> None:
    monitor = MONITORS[1]
    names = {
        (parameter, axis): f"SR:BPM02:{parameter.upper()}:{axis.upper()}"
        for parameter in ("beta", "alpha", "nu")
        for axis in ("x", "y")
    }
    records = [
        record(address, {"result": "twiss", "parameter": parameter, "axis": axis}, element=monitor)
        for (parameter, axis), address in names.items()
    ]
    records += [
        record(TUNE_X, {"result": "tune", "axis": "x"}),
        record(TUNE_Y, {"result": "tune", "axis": "y"}),
    ]
    model = engine.build(MODEL, records, deck, None)

    values = model.get([*names.values(), TUNE_X, TUNE_Y])

    ring = at.load_lattice(str(deck))
    (index,) = (i for i, element in enumerate(ring) if element.FamName == monitor)
    _, ringdata, data = ring.get_optics(refpts=[index])
    pyat = {"beta": data["beta"][0], "alpha": data["alpha"][0], "nu": data["mu"][0]}
    for (parameter, axis), address in names.items():
        plane = 0 if axis == "x" else 1
        assert values[address] == pytest.approx(pyat[parameter][plane], rel=1e-9, abs=1e-15)
    assert values[TUNE_X] == pytest.approx(ringdata["tune"][0], rel=1e-9)
    assert values[TUNE_Y] == pytest.approx(ringdata["tune"][1], rel=1e-9)


@needs_lib
def test_a_table_calibration_with_its_inverse_round_trips(deck: Path) -> None:
    grid, values = [0.0, 1.0, 2.0], [0.0, 0.9 * QUAD_K, 2.1 * QUAD_K]
    table = {
        "curve": {"table": {"grid": grid, "values": values}},
        "inverse": {"table": {"grid": values, "values": grid}},
    }
    plain = engine.build(MODEL, wiring(), deck, None)
    calibrated = engine.build(MODEL, wiring(SR_QF01_SP=table, SR_QF01_RB=table), deck, None)
    hardware = 1.1
    physics = float(np.interp(hardware, grid, values))

    plain.set({QF: physics})
    calibrated.set({QF: hardware})

    assert calibrated.get([QF, QF_RB]) == pytest.approx({QF: hardware, QF_RB: hardware}, rel=1e-12)
    assert plain.get([QF_RB])[QF_RB] == pytest.approx(physics, rel=1e-12)
    expected = read(plain, (*BPMS_X, TUNE_X))
    assert read(calibrated, (*BPMS_X, TUNE_X)) == pytest.approx(expected, rel=1e-12, abs=1e-18)


@needs_lib
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("address", [QF, RF_FREQ])
def test_a_non_finite_write_is_refused_and_changes_nothing(
    deck: Path, address: str, value: float
) -> None:
    model = engine.build(MODEL, wiring(), deck, None)
    names = list(model.supported_variables)
    before = model.get(names)

    with pytest.raises(RequestRefused, match=address) as refused:
        model.set({HCM: KICK, address: value})

    assert repr(value) in str(refused.value)
    assert engine.undefined(model) is None
    assert model.get(names) == pytest.approx(before, rel=1e-12, abs=1e-18)


@needs_lib
@pytest.mark.parametrize("address", [QF, RF_FREQ])
def test_a_non_finite_start_value_is_refused(deck: Path, address: str) -> None:
    with pytest.raises(RequestRefused, match=address):
        engine.build(MODEL, wiring(), deck, None, active={address: math.nan})


@needs_lib
def test_any_exception_of_the_solve_leaves_the_readings_undefined_until_a_write(
    deck: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = engine.build(MODEL, wiring(), deck, None)
    design = read(model, (*BPMS_X, TUNE_X))

    def broken() -> None:
        raise IndexError("index 0 is out of bounds")

    monkeypatch.setattr(model._backend.acc, "get_optics_parameters", broken)
    model.set({HCM: KICK})

    for _ in range(2):  # the first call sees the exception, the next the error state
        answer = engine.undefined(model)
        assert answer is not None
        assert "IndexError: index 0 is out of bounds" in answer[0]
        assert answer[1] == READINGS
        values = model.get(list(model.supported_variables))
        assert all(math.isnan(values[name]) for name in READINGS)
        assert values[HCM] == values[HCM_RB] == KICK
    with pytest.raises(NoClosedOrbit, match="IndexError"):
        model.require_solve()

    monkeypatch.undo()
    model.set({HCM: 0.0})

    assert engine.undefined(model) is None
    assert read(model, (*BPMS_X, TUNE_X)) == pytest.approx(design, rel=1e-12, abs=1e-18)
