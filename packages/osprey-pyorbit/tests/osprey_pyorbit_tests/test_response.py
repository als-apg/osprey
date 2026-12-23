"""The orbit response: wired BPMs read while each corrector is stepped.

Every deck is a small synthetic one written into a temporary directory:

* ``magnets`` -- sequence ``LINE`` from s=1 m to s=3 m: BPM ``M0`` at s=1.2 m,
  quadrupole ``Q1`` centred at s=1.5 m with a horizontal corrector ``C1`` at
  its centre, a vertical corrector ``C2`` at s=2 m of effective length 0.2 m,
  and BPM ``M1`` at s=2.8 m;
* ``accelerating`` -- sequence ``BEFORE`` from s=0 m holding BPM ``M8``, off
  the path; then sequence ``RFL`` from s=0.5 m holding cavity ``CAV`` with
  one thin gap ``G1`` at s=1 m, a horizontal corrector ``C3`` at s=1.2 m of
  effective length 0.2 m, and BPM ``M2`` at s=2 m.

The wiring calibrates ``C2``'s field 1 mT per hardware unit and ``M1``'s
vertical position in mm. Every test that tracks needs PyORBIT3 and skips
without it; ``tests/image/run.sh`` runs them where it is installed.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from osprey_pyorbit import engine
from osprey_pyorbit.deck import read_deck
from osprey_pyorbit.engine import REFUSAL_ERRORS, ResponseMatrix, _RequestRefused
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


def _magnets(tmp_path: Path) -> Path:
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
                <magnet dfltMagFld="0.0" len="0.1" />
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
    </sequence>""",
    )


def _accelerating(tmp_path: Path, amp: float) -> Path:
    return write_deck(
        tmp_path,
        f"""
    <sequence id="BEFORE" len="0.5" pos="0.0">
        <node id="M8" len="0.0" pos="0.25" type="BPM">
            <attributes><bpm frequency="{BPM_HZ}" /></attributes>
        </node>
    </sequence>
    <sequence id="RFL" len="2.0" pos="0.5">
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
        <node id="C3" len="0.0" pos="0.7" type="DCH">
            <attributes><steerer dfltMagFld="0.0" len="0.2" /></attributes>
        </node>
        <node id="M2" len="0.0" pos="1.5" type="BPM">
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


def _magnet_wiring():
    return [
        _record("C2:SET", "C2", write=True, calibration=MILLI, attribute="field", axis="y"),
        _record("C2:RB", "C2", calibration=MILLI, attribute="field", axis="y"),
        _record("C1:SET", "C1", write=True, attribute="field", axis="x"),
        _record("Q1:SET", "Q1", write=True, attribute="field"),
        _record("M1:Y", "M1", calibration=MILLI, axis="y"),
        _record("M1:PHASE", "M1", axis="phase"),
        _record("M1:X", "M1", axis="x"),
        _record("M0:Y", "M0", axis="y"),
        _record("M0:X", "M0", axis="x"),
        _record("M0:PHASE", "M0", axis="phase"),
    ]


def _accelerating_wiring():
    return [
        _record("C3:SET", "C3", write=True, attribute="field", axis="x"),
        _record("M2:X", "M2", axis="x"),
        _record("M2:Y", "M2", axis="y"),
    ]


def _brho(energy_gev: float, mass_gev: float) -> float:
    momentum = math.sqrt(energy_gev * (energy_gev + 2 * mass_gev))
    return momentum * 1e9 / C


def _magnet_matrix(deck: Path, correctors=("C2:SET", "C1:SET"), step=None) -> ResponseMatrix:
    return engine.response_matrix(
        str(deck),
        _magnet_wiring(),
        _settings("LINE"),
        list(correctors),
        step or {"C2:SET": 2.0, "C1:SET": 1e-3},
    )


# --- refusals -----------------------------------------------------------------------


def test_a_kind_other_than_orbit_is_refused_naming_what_to_ask_for(tmp_path) -> None:
    with pytest.raises(REFUSAL_ERRORS) as refused:
        engine.response_matrix(
            str(_magnets(tmp_path)),
            _magnet_wiring(),
            _settings("LINE"),
            ["C2:SET"],
            {"C2:SET": 1.0},
            kind="trajectory",
        )
    assert isinstance(refused.value, _RequestRefused)
    assert str(refused.value) == (
        "response kind 'trajectory' is not one this engine answers; ask for orbit"
    )


@pytest.mark.parametrize(
    ("correctors", "step", "says"),
    [
        (["Q1:SET"], {"Q1:SET": 1.0}, "corrector Q1:SET is not a wired corrector setpoint"),
        (["C2:RB"], {"C2:RB": 1.0}, "corrector C2:RB is not a wired corrector setpoint"),
        (["M1:X"], {"M1:X": 1.0}, "corrector M1:X is not a wired corrector setpoint"),
        (["NOPE"], {"NOPE": 1.0}, "corrector NOPE is not a wired corrector setpoint"),
        (["C2:SET", "C2:SET"], {"C2:SET": 1.0}, "corrector C2:SET is named twice"),
        (["C2:SET"], {}, "corrector C2:SET has step None; give a finite non-zero step"),
        (["C2:SET"], {"C2:SET": 0.0}, "corrector C2:SET has step 0.0; give a finite non-zero step"),
        (
            ["C2:SET"],
            {"C2:SET": math.nan},
            "corrector C2:SET has step nan; give a finite non-zero step",
        ),
        (
            ["C2:SET"],
            {"C2:SET": math.inf},
            "corrector C2:SET has step inf; give a finite non-zero step",
        ),
    ],
)
def test_a_request_the_engine_cannot_step_is_refused_before_any_track(
    tmp_path, correctors, step, says
) -> None:
    with pytest.raises(REFUSAL_ERRORS) as refused:
        engine.response_matrix(
            str(_magnets(tmp_path)), _magnet_wiring(), _settings("LINE"), correctors, step
        )
    assert str(refused.value) == says


def test_response_matrix_is_a_public_name_of_the_engine() -> None:
    assert "response_matrix" in engine.__all__
    assert "ResponseMatrix" in engine.__all__
    assert REFUSAL_ERRORS == (_RequestRefused,)


# --- the matrix ---------------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_rows_are_the_wired_bpm_planes_in_path_order_and_columns_as_asked(tmp_path) -> None:
    deck = _magnets(tmp_path)
    response = _magnet_matrix(deck)
    assert response.rows == ["M0:X", "M0:Y", "M1:X", "M1:Y"]
    assert response.columns == ["C2:SET", "C1:SET"]
    assert response.unsolved == {}
    assert isinstance(response.matrix, np.ndarray)
    assert response.matrix.dtype == np.float64
    assert response.matrix.shape == (4, 2)
    order = [element.id for element in read_deck(deck).resolve_path("LINE")]
    assert response.row_positions == [0, 0, 4, 4]
    assert response.row_positions == [order.index(row.split(":")[0]) for row in response.rows]
    assert response.column_positions == [order.index("C2"), order.index("C1")]
    # BPMs upstream of every corrector do not move
    assert np.all(response.matrix[:2, :] == 0.0)


@pytest.mark.usefixtures("orbit")
def test_each_entry_is_the_proton_kick_in_hardware_units(tmp_path) -> None:
    response = _magnet_matrix(_magnets(tmp_path))
    rows, columns = response.rows, response.columns
    vertical = response.matrix[rows.index("M1:Y"), columns.index("C2:SET")]
    # 1 hardware unit is 1 mT over 0.2 m, seen 0.8 m downstream, read in mm
    energy_gev = ENERGY_MEV * 1e-3
    proton = 1e-3 * 0.2 / _brho(energy_gev, MASS_GEV) * 0.8 * 1e3
    electron = 1e-3 * 0.2 / _brho(energy_gev, ELECTRON_GEV) * 0.8 * 1e3
    assert vertical == pytest.approx(proton, rel=1e-3)
    assert vertical != pytest.approx(electron, rel=0.1)
    assert response.matrix[rows.index("M1:X"), columns.index("C2:SET")] == pytest.approx(
        0.0, abs=1e-9
    )
    # C1 steers x only: 1 T over 0.1 m, seen 1.3 m downstream, in m; a positive
    # vertical field bends a positive charge moving along s towards -x
    horizontal = response.matrix[rows.index("M1:X"), columns.index("C1:SET")]
    assert horizontal == pytest.approx(-0.1 / _brho(energy_gev, MASS_GEV) * 1.3, rel=1e-3)
    assert response.matrix[rows.index("M1:Y"), columns.index("C1:SET")] == pytest.approx(
        0.0, abs=1e-6
    )


@pytest.mark.usefixtures("orbit")
def test_a_corrector_after_an_accelerating_gap_kicks_with_the_energy_it_sees(tmp_path) -> None:
    deck = _accelerating(tmp_path, amp=50.0)
    wiring = _accelerating_wiring()
    settings = _settings("RFL")
    model = engine.build("rf", wiring, str(deck), settings)
    energy_mev = next(e.energy_mev for e in model.tracker.exits if e.name == "C3")
    assert energy_mev > ENERGY_MEV * 1.2, "the gap must accelerate for the check to discriminate"

    response = engine.response_matrix(str(deck), wiring, settings, ["C3:SET"], {"C3:SET": 1e-3})
    assert response.rows == ["M2:X", "M2:Y"]
    assert response.columns == ["C3:SET"]
    entry = response.matrix[0, 0]
    # 1 T over 0.2 m, seen 0.8 m downstream, in m, towards -x: Brho at the
    # corrector's energy, not the beam's entry energy, and the proton's mass
    proton = -0.2 / _brho(energy_mev * 1e-3, MASS_GEV) * 0.8
    at_entry = -0.2 / _brho(ENERGY_MEV * 1e-3, MASS_GEV) * 0.8
    electron = -0.2 / _brho(energy_mev * 1e-3, ELECTRON_GEV) * 0.8
    assert entry == pytest.approx(proton, rel=1e-3)
    assert entry != pytest.approx(at_entry, rel=0.1)
    assert entry != pytest.approx(electron, rel=0.1)
    assert response.matrix[1, 0] == pytest.approx(0.0, abs=1e-9)
    # positions count from the path's first element, not the deck's
    order = [element.id for element in read_deck(deck).resolve_path("RFL")]
    assert response.row_positions == [order.index("M2")] * 2
    assert response.column_positions == [order.index("C3")]
    assert engine.element_index(str(deck), "M2") == order.index("M2") + 1


@pytest.mark.usefixtures("orbit")
def test_stepping_works_on_a_copy_and_leaves_the_start_state(tmp_path) -> None:
    deck = _magnets(tmp_path)
    first = _magnet_matrix(deck)
    again = _magnet_matrix(deck)
    assert np.array_equal(first.matrix, again.matrix)
    # a column does not depend on the correctors stepped before it
    alone = _magnet_matrix(deck, correctors=("C1:SET",))
    assert np.allclose(alone.matrix[:, 0], first.matrix[:, 1], rtol=1e-9, atol=0.0)


@pytest.mark.usefixtures("orbit")
def test_a_corrector_whose_arm_has_no_solve_is_unsolved_and_the_rest_answer(tmp_path) -> None:
    deck = _magnets(tmp_path)
    response = _magnet_matrix(deck, step={"C2:SET": 1e6, "C1:SET": 1e-3})
    assert response.columns == ["C1:SET"]
    assert list(response.unsolved) == ["C2:SET"]
    assert response.unsolved["C2:SET"].endswith("(while stepping C2:SET)")
    assert "\n" not in response.unsolved["C2:SET"]
    assert response.matrix.shape == (4, 1)
    order = [element.id for element in read_deck(deck).resolve_path("LINE")]
    assert response.column_positions == [order.index("C1")]
    clean = _magnet_matrix(deck, correctors=("C1:SET",))
    assert np.allclose(response.matrix, clean.matrix, rtol=1e-9, atol=0.0)


# --- routed through an engine host --------------------------------------------------


def _host_argv(mode: str) -> list[str]:
    return [sys.executable, "-m", "osprey_connectors.simulation._engine_host", mode]


@pytest.fixture
def remote(orbit):  # noqa: ARG001 -- the routed engine tracks with PyORBIT3
    from osprey_connectors.simulation.engine_proxy import RemoteEngine
    from osprey_connectors.simulation.engine_runtime import (
        EngineRoute,
        engine_route,
        lookup_engine,
        parse_inventory,
    )

    done = subprocess.run(
        _host_argv("--inventory"), capture_output=True, text=True, timeout=120, check=True
    )
    route = EngineRoute(
        key="image@sha256:1+pyorbit",
        image="va-image:engines",
        inventory=parse_inventory(json.loads(done.stdout)),
        declared={engine.ENGINE: "osprey-pyorbit"},
        declared_packages=("./packages/osprey-pyorbit",),
        mounts=(),
        launcher=lambda route: _host_argv("--serve"),
    )
    with engine_route(route):
        plugin = lookup_engine(engine.ENGINE)
        assert isinstance(plugin, RemoteEngine)
        yield plugin


def test_the_routed_call_gives_the_same_matrix_and_the_same_refusal(tmp_path, remote) -> None:
    deck = str(_magnets(tmp_path))
    args = (deck, _magnet_wiring(), _settings("LINE"), ["C2:SET", "C1:SET"])
    step = {"C2:SET": 2.0, "C1:SET": 1e-3}
    local = engine.response_matrix(*args, step)
    routed = remote.response_matrix(*args, step)
    assert list(routed.rows) == local.rows
    assert list(routed.columns) == local.columns
    assert dict(routed.unsolved) == local.unsolved
    assert list(routed.row_positions) == local.row_positions
    assert list(routed.column_positions) == local.column_positions
    assert isinstance(routed.matrix, np.ndarray)
    assert np.array_equal(routed.matrix, local.matrix)

    with pytest.raises(REFUSAL_ERRORS) as local_refusal:
        engine.response_matrix(*args, step, kind="trajectory")
    with pytest.raises(remote.REFUSAL_ERRORS) as routed_refusal:
        remote.response_matrix(*args, step, kind="trajectory")
    assert str(routed_refusal.value) == str(local_refusal.value)
