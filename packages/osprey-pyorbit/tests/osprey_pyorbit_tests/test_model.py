"""The LUME model: wiring addresses served from a tracked path.

Every deck is a small synthetic one written into a temporary directory:

* ``magnets`` -- sequence ``LINE`` from s=1 m to s=3 m: BPM ``M0`` at s=1.2 m,
  quadrupole ``Q1`` centred at s=1.5 m with a horizontal corrector ``C1`` at
  its centre, a vertical corrector ``C2`` at s=2 m of effective length 0.2 m,
  and BPM ``M1`` at s=2.8 m; sequence ``AFTER`` from s=3 m holds BPM ``M9``,
  off the path ``LINE``;
* ``gap`` -- sequence ``RFL`` holding cavity ``CAV`` with one thin gap ``G1``
  at s=0.5 m, and BPM ``M2`` at s=0.9 m;

and one kept in ``decks/``: ``two_frequencies.xdxf``, a drift line whose BPMs
read at 350 MHz and then at 700 MHz, for the BPM phase advance.

The wiring calibrates ``C2``'s field 1 mT per hardware unit and ``M1``'s
vertical position in mm. Every test that tracks needs PyORBIT3 and skips
without it; ``tests/image/run.sh`` runs them where it is installed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from lume.model import LUMEModel

from osprey_connectors.simulation.engines import wired_channels
from osprey_facility.errors import FacilityBuildError
from osprey_pyorbit import engine
from osprey_pyorbit.engine import BeamSolveError
from osprey_pyorbit_tests._harness import write_deck

#: The proton and electron rest energies in GeV, and c in m/s.
MASS_GEV = 0.93827208816
ELECTRON_GEV = 0.00051099895
C = 299_792_458.0

#: The BPM frequency in Hz.
BPM_HZ = 3.5e8

#: A small bunch, so every track is quick.
PARTICLES = 300

#: The kinetic energy of the beam in MeV.
ENERGY_MEV = 2.5

#: Hardware to physics: 1 mT per unit of the corrector, 1 mm per unit of the BPM.
MILLI = {"curve": {"linear": {"gain": 1e-3, "offset": 0.0}}}


def _settings(path: str, energy_mev: float = ENERGY_MEV, **extra):
    twiss = {plane: {"alpha": 0.0, "beta": 1.0, "emittance": 1e-6} for plane in "xyz"}
    block = {
        "solve": "single_pass",
        "path": path,
        "beam": {"kinetic_energy_mev": energy_mev, "twiss": twiss},
        "aperture_m": 0.03,
        "particles": PARTICLES,
    }
    return {"pyorbit": {**block, **extra}}


def _magnets(tmp_path: Path, gradient: float = 0.0) -> Path:
    return write_deck(
        tmp_path,
        f"""
    <sequence id="LINE" len="2.0" pos="1.0">
        <node id="M0" len="0.0" pos="0.2" type="BPM">
            <attributes><bpm frequency="{BPM_HZ}" /></attributes>
        </node>
        <node id="Q1" len="0.1" pos="0.5" type="Q">
            <attributes>
                <aperture shape="1" x="0.015" y="0.015" />
                <magnet dfltMagFld="{gradient}" len="0.1" />
            </attributes>
        </node>
        <node id="C1" len="0.1" pos="0.5" type="DCH">
            <attributes><steerer dfltMagFld="0.0" len="0.1" /></attributes>
        </node>
        <node id="C2" len="0.0" pos="1.0" type="DCV">
            <attributes><steerer dfltMagFld="0.0" len="0.2" /></attributes>
        </node>
        <node id="M1" len="0.0" pos="1.8" type="BPM">
            <attributes><bpm frequency="{BPM_HZ}" /></attributes>
        </node>
    </sequence>
    <sequence id="AFTER" len="1.0" pos="3.0">
        <node id="M9" len="0.0" pos="0.5" type="BPM">
            <attributes><bpm frequency="{BPM_HZ}" /></attributes>
        </node>
    </sequence>""",
    )


def _gap(tmp_path: Path, amp: float = 50.0) -> Path:
    return write_deck(
        tmp_path,
        f"""
    <sequence id="RFL" len="1.0" pos="0.0">
        <sequence id="CAV" len="0.2" pos="0.4" type="RF">
            <attributes>
                <rfcavity amp="{amp}" ampFactor="1.0" freq="350.0" phase="0.0" />
            </attributes>
            <node id="G1" len="0.0" pos="0.1" type="RG">
                <attributes>
                    <rfgap ampFactor="1.0" length="0.03" phaseFactor="0.0" />
                </attributes>
            </node>
        </sequence>
        <node id="M2" len="0.0" pos="0.9" type="BPM">
            <attributes><bpm frequency="{BPM_HZ}" /></attributes>
        </node>
    </sequence>""",
    )


def _record(address, element=None, *, write=False, calibration=None, **engine_block):
    return {
        "id": address,
        "inputs" if write else "reads": [{"address": address}],
        "element": element,
        "direction": "write" if write else "read",
        "engine": engine_block,
        "calibration": calibration,
    }


def _waveform(address, attribute, size, axis=None):
    record = _record(address, attribute=attribute, axis=axis)
    return {**record, "value_type": "waveform", "shape": [size]}


def _magnet_wiring():
    return [
        _record("C2:SET", "C2", write=True, calibration=MILLI, attribute="field", axis="y"),
        _record("C2:RB", "C2", calibration=MILLI, attribute="field", axis="y"),
        _record("C1:SET", "C1", write=True, attribute="field", axis="x"),
        _record("Q1:SET", "Q1", write=True, attribute="field"),
        _record("M0:X", "M0", axis="x"),
        _record("M0:Y", "M0", axis="y"),
        _record("M0:PHASE", "M0", axis="phase"),
        _record("M1:X", "M1", axis="x"),
        _record("M1:Y", "M1", calibration=MILLI, axis="y"),
        _record("M1:PHASE", "M1", axis="phase"),
        _waveform("ENERGY", "energy", 5),
        _waveform("SIZE:X", "size", 4, axis="x"),
    ]


def _build(deck: Path, wiring=None, settings=None, active=None):
    return engine.build(
        "line",
        _magnet_wiring() if wiring is None else wiring,
        deck,
        _settings("LINE") if settings is None else settings,
        active=active,
    )


def _brho(energy_gev: float, mass_gev: float) -> float:
    momentum = math.sqrt(energy_gev * (energy_gev + 2 * mass_gev))
    return momentum * 1e9 / C


def _readings(model):
    return model.get(list(model.supported_variables))


def _same(left, right) -> bool:
    return left.keys() == right.keys() and all(
        np.array_equal(left[name], right[name]) for name in left
    )


# --- the variables ------------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_every_record_is_one_variable_named_by_its_address(tmp_path) -> None:
    model = _build(_magnets(tmp_path))
    assert isinstance(model, LUMEModel)
    variables = model.supported_variables
    assert set(variables) == {record["address"] for record in wired_channels(_magnet_wiring())}
    writable = {name for name, variable in variables.items() if not variable.read_only}
    assert writable == {"C2:SET", "C1:SET", "Q1:SET"}
    assert variables["ENERGY"].shape == (5,)
    assert variables["SIZE:X"].shape == (4,)
    energy = model.get("ENERGY")
    assert energy.shape == (5,) and energy.dtype == np.float64
    assert energy == pytest.approx(ENERGY_MEV, rel=1e-9)
    assert np.all(model.get("SIZE:X") > 0.0)


@pytest.mark.usefixtures("orbit")
def test_the_s_output_is_the_deck_s_grid_the_other_waveforms_sample(tmp_path) -> None:
    deck = _magnets(tmp_path)
    wiring = [*_magnet_wiring(), _waveform("S", "s", 5), _waveform("S:4", "s", 4)]
    model = _build(deck, wiring=wiring)
    prepared = engine.prepare(deck, _settings("LINE"))
    assert model.supported_variables["S"].read_only
    s = model.get("S")
    assert s.shape == (5,) and s.dtype == np.float64
    grid = np.linspace(prepared.s_start, prepared.length_m, 5)
    assert np.max(np.abs(s - grid)) <= 1e-9
    assert s[0] == pytest.approx(1.0, abs=1e-9) and s[-1] == pytest.approx(3.0, abs=1e-9)
    assert np.max(np.abs(model.get("S:4") - np.linspace(1.0, 3.0, 4))) <= 1e-9
    seeded = engine.start_values(
        deck,
        wiring,
        _settings("LINE"),
        value_types={
            "S": "waveform",
            "S:4": "waveform",
            "ENERGY": "waveform",
            "SIZE:X": "waveform",
        },
        shapes={"S": [5], "S:4": [4], "ENERGY": [5], "SIZE:X": [4]},
    )
    assert np.max(np.abs(np.asarray(seeded["S"]) - s)) <= 1e-9
    model.set({"Q1:SET": 1.0})
    assert np.max(np.abs(model.get("S") - grid)) <= 1e-9


@pytest.mark.usefixtures("orbit")
def test_setpoints_and_readbacks_start_at_the_design_in_hardware_units(tmp_path) -> None:
    model = _build(_magnets(tmp_path, gradient=2.0))
    assert model.get("Q1:SET") == pytest.approx(2.0)
    assert model.get("C2:SET") == 0.0
    assert model.get("C2:RB") == 0.0
    assert model.get("M1:Y") == pytest.approx(0.0, abs=1e-3)


# --- writes -------------------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_a_corrector_write_moves_downstream_bpms_only_by_the_proton_kick(tmp_path) -> None:
    model = _build(_magnets(tmp_path))
    before = _readings(model)
    model.set({"C2:SET": 1.0})
    after = _readings(model)
    # upstream of the corrector, nothing is re-tracked
    for name in ("M0:X", "M0:Y", "M0:PHASE"):
        assert after[name] == before[name]
    # 1 hardware unit is 1 mT over 0.2 m, seen 0.8 m downstream, read in mm
    energy_gev = ENERGY_MEV * 1e-3
    theta = 1e-3 * 0.2 / _brho(energy_gev, MASS_GEV)
    assert after["M1:Y"] == pytest.approx(theta * 0.8 * 1e3, rel=1e-3)
    electron = 1e-3 * 0.2 / _brho(energy_gev, ELECTRON_GEV) * 0.8 * 1e3
    assert after["M1:Y"] != pytest.approx(electron, rel=0.1)
    assert after["M1:X"] == pytest.approx(before["M1:X"], abs=1e-9)
    assert after["C2:SET"] == 1.0
    assert after["C2:RB"] == pytest.approx(1.0)


@pytest.mark.usefixtures("orbit")
def test_a_corrector_inside_a_quadrupole_steers_its_own_plane(tmp_path) -> None:
    model = _build(_magnets(tmp_path))
    upstream = model.get("M0:X")
    model.set({"C1:SET": 1e-3})
    assert model.get("M0:X") == upstream
    assert abs(model.get("M1:X")) > 1e-5
    assert model.get("M1:Y") == pytest.approx(0.0, abs=1e-3)


@pytest.mark.usefixtures("orbit")
def test_a_write_that_loses_the_beam_is_refused_and_changes_nothing(tmp_path) -> None:
    model = _build(_magnets(tmp_path))
    model.set({"C2:SET": 0.5})
    before = _readings(model)
    with pytest.raises(BeamSolveError) as caught:
        model.set({"C2:SET": 5000.0})
    assert "every particle was lost" in str(caught.value)
    text = engine.error_text(caught.value)
    assert text.startswith("the beam has no solve: every particle was lost")
    assert _same(_readings(model), before)
    # the refused value is gone from the lattice: the next write tracks without it
    model.set({"C2:SET": 1.0})
    theta = 1e-3 * 0.2 / _brho(ENERGY_MEV * 1e-3, MASS_GEV)
    assert model.get("M1:Y") == pytest.approx(theta * 0.8 * 1e3, rel=1e-3)


@pytest.mark.usefixtures("orbit")
def test_a_batch_write_re_tracks_once_and_rolls_back_as_one(tmp_path) -> None:
    model = _build(_magnets(tmp_path))
    before = _readings(model)
    with pytest.raises(BeamSolveError):
        model.set({"C1:SET": 1e-3, "C2:SET": 5000.0})
    assert _same(_readings(model), before)
    model.set({"C2:SET": 0.0})
    assert _same(_readings(model), before)


@pytest.mark.usefixtures("orbit")
def test_a_cavity_amplitude_write_changes_the_energy_waveform(tmp_path) -> None:
    wiring = [
        _record("CAV:AMP", "CAV", write=True, attribute="amp"),
        _record("CAV:PHASE", "CAV", write=True, attribute="phase"),
        _record("CAV:AMP:RB", "CAV", attribute="amp"),
        _waveform("ENERGY", "energy", 2),
    ]
    model = engine.build("rf", wiring, _gap(tmp_path), _settings("RFL"))
    assert model.get("CAV:AMP") == pytest.approx(50.0)
    assert model.get("CAV:PHASE") == pytest.approx(0.0)
    start, end = model.get("ENERGY")
    assert end > start
    model.set({"CAV:AMP": 0.0})
    assert model.get("CAV:AMP:RB") == 0.0
    start, end = model.get("ENERGY")
    assert end == pytest.approx(start)


# --- the BPM phase advance ---------------------------------------------------------

#: A drift line whose BPMs A1, A2 read at 350 MHz and B1, B2 at 700 MHz.
TWO_FREQUENCIES = Path(__file__).parent / "decks" / "two_frequencies.xdxf"
LOW_HZ, HIGH_HZ = 3.5e8, 7.0e8


def _advance_wiring(*bpms: str):
    return [
        _record("Q1:SET", "Q1", write=True, attribute="field"),
        *(_record(f"{bpm}:ADV", bpm, axis="phase_advance") for bpm in bpms),
    ]


def _beta_at(energy_mev: float) -> float:
    gamma = 1.0 + energy_mev * 1e-3 / MASS_GEV
    return math.sqrt(1.0 - 1.0 / gamma**2)


@pytest.mark.usefixtures("orbit")
def test_the_phase_advance_is_the_unwrapped_difference_to_the_upstream_bpm() -> None:
    model = _build(TWO_FREQUENCIES, wiring=_advance_wiring("A1", "A2", "B1", "B2"))
    assert model.supported_variables["A2:ADV"].read_only
    readings = model.tracker.bpms
    flight = 0.4 / (_beta_at(ENERGY_MEV) * C)
    a2, b2 = model.get("A2:ADV"), model.get("B2:ADV")
    # 0.4 m of drift is many periods: the advance is not wrapped to one period
    assert a2 > 360.0 and b2 > 360.0
    assert a2 == pytest.approx(360.0 * LOW_HZ * flight, abs=0.05)
    assert b2 == pytest.approx(360.0 * HIGH_HZ * flight, abs=0.05)
    assert a2 == readings["A2"].phase_unwrapped_deg - readings["A1"].phase_unwrapped_deg
    assert b2 == readings["B2"].phase_unwrapped_deg - readings["B1"].phase_unwrapped_deg


@pytest.mark.usefixtures("orbit")
def test_the_first_bpm_on_the_path_has_no_phase_advance() -> None:
    model = _build(TWO_FREQUENCIES, wiring=_advance_wiring("A1", "A2"))
    assert math.isnan(model.get("A1:ADV"))
    assert not math.isnan(model.get("A2:ADV"))


@pytest.mark.usefixtures("orbit")
def test_a_pair_that_straddles_a_frequency_change_reads_nan() -> None:
    model = _build(TWO_FREQUENCIES, wiring=_advance_wiring("A1", "A2", "B1", "B2"))
    assert math.isnan(model.get("B1:ADV"))
    assert not math.isnan(model.get("B2:ADV"))


@pytest.mark.usefixtures("orbit")
def test_the_upstream_neighbour_is_the_path_bpm_and_must_be_wired() -> None:
    # A1 is not wired, so A2 has no advance; B1 is wired by its position alone
    wiring = [*_advance_wiring("A2", "B2"), _record("B1:X", "B1", axis="x")]
    model = _build(TWO_FREQUENCIES, wiring=wiring)
    assert math.isnan(model.get("A2:ADV"))
    readings = model.tracker.bpms
    expected = readings["B2"].phase_unwrapped_deg - readings["B1"].phase_unwrapped_deg
    assert model.get("B2:ADV") == expected


@pytest.mark.usefixtures("orbit")
def test_the_phase_advance_passes_through_the_calibration() -> None:
    wiring = [
        *_advance_wiring("A1"),
        _record("A2:ADV", "A2", calibration=MILLI, axis="phase_advance"),
    ]
    model = _build(TWO_FREQUENCIES, wiring=wiring)
    readings = model.tracker.bpms
    physics = readings["A2"].phase_unwrapped_deg - readings["A1"].phase_unwrapped_deg
    assert model.get("A2:ADV") == pytest.approx(physics / 1e-3)


@pytest.mark.usefixtures("orbit")
def test_a_write_re_tracks_the_phase_advance_and_keeps_the_upstream_values() -> None:
    model = _build(TWO_FREQUENCIES, wiring=_advance_wiring("A1", "A2", "B1", "B2"))
    upstream = model.get("A2:ADV")
    readings_before = model.tracker.bpms
    model.set({"Q1:SET": 5.0})
    readings = model.tracker.bpms
    assert readings["A1"] is readings_before["A1"] and readings["A2"] is readings_before["A2"]
    assert readings["B2"] is not readings_before["B2"]
    assert model.get("A2:ADV") == upstream
    expected = readings["B2"].phase_unwrapped_deg - readings["B1"].phase_unwrapped_deg
    assert model.get("B2:ADV") == expected
    assert math.isnan(model.get("B1:ADV"))


# --- the start state ----------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_active_values_deviate_from_the_design_and_reset_returns_to_them(tmp_path) -> None:
    deck = _magnets(tmp_path)
    seeded = _build(deck, active={"C2:SET": 1.0})
    written = _build(deck)
    written.set({"C2:SET": 1.0})
    assert _same(_readings(seeded), _readings(written))
    held = _readings(seeded)
    seeded.set({"C2:SET": -2.0})
    assert seeded.get("M1:Y") != held["M1:Y"]
    seeded.reset()
    assert _same(_readings(seeded), held)


@pytest.mark.usefixtures("orbit")
def test_an_active_start_with_no_solve_fails_the_build(tmp_path) -> None:
    with pytest.raises(BeamSolveError):
        _build(_magnets(tmp_path), active={"C2:SET": 5000.0})


def test_an_active_key_naming_no_setpoint_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="M1:Y"):
        _build(_magnets(tmp_path), active={"M1:Y": 1.0})


@pytest.mark.usefixtures("orbit")
def test_a_monitor_off_the_path_is_refused(tmp_path) -> None:
    wiring = [*_magnet_wiring(), _record("M9:X", "M9", axis="x")]
    with pytest.raises(FacilityBuildError, match="M9"):
        _build(_magnets(tmp_path), wiring=wiring)


def test_an_output_of_no_single_length_is_refused(tmp_path) -> None:
    wiring = [{**_waveform("ENERGY", "energy", 3), "shape": [2, 3]}]
    with pytest.raises(FacilityBuildError, match="shape"):
        _build(_magnets(tmp_path), wiring=wiring)


# --- error text ---------------------------------------------------------------------


def test_error_text_is_one_line_naming_the_cause() -> None:
    assert engine.error_text(BeamSolveError("the beam  has\nno solve")) == "the beam has no solve"
    assert engine.error_text(ValueError("bad\n value")) == "ValueError: bad value"
    assert engine.error_text(KeyError()) == "KeyError"
