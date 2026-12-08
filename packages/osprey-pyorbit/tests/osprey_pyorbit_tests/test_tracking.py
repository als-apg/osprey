"""The tracker: a seeded bunch along a built lattice, re-trackable from a write.

Every deck is a small synthetic one written into a temporary directory:

* ``magnets`` -- sequence ``LINE`` from s=1 m to s=3 m: quadrupole ``Q1``
  centred at s=1.5 m with a horizontal corrector ``C1`` at its centre, a
  vertical corrector ``C2`` at s=2 m, and BPM ``M1`` at s=2.8 m;
* ``gap`` -- sequence ``RFL`` holding cavity ``CAV`` with one thin gap ``G1``
  at s=0.5 m, and BPM ``M2`` at s=0.9 m.

Every test needs PyORBIT3 and skips without it; ``tests/image/run.sh`` runs
them where it is installed.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from osprey_facility.errors import FacilityBuildError
from osprey_pyorbit.engine import BeamSolveError, prepare
from osprey_pyorbit.lattice import build_lattice
from osprey_pyorbit_tests._harness import write_deck

#: The proton rest energy in GeV, and c in m/s.
MASS_GEV = 0.93827208816
C = 299_792_458.0

#: The BPM frequency in Hz.
BPM_HZ = 3.5e8

#: A small bunch, so every track is quick.
PARTICLES = 300


def _settings(path: str, energy_mev: float, **extra):
    twiss = {plane: {"alpha": 0.0, "beta": 1.0, "emittance": 1e-6} for plane in "xyz"}
    block = {
        "solve": "single_pass",
        "path": path,
        "beam": {"kinetic_energy_mev": energy_mev, "twiss": twiss},
        "aperture_m": 0.03,
        "particles": PARTICLES,
    }
    return {"pyorbit": {**block, **extra}}


def _magnets(tmp_path: Path, gradient: float = 1.0, name: str = "deck.xdxf") -> Path:
    return write_deck(
        tmp_path,
        f"""
    <sequence id="LINE" len="2.0" pos="1.0">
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
    </sequence>""",
        name,
    )


def _gap(tmp_path: Path, amp: float) -> Path:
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


def _tracker(deck: Path, settings, bpms=None, lattice=None):
    from osprey_pyorbit.tracking import Tracker

    prepared = prepare(deck, settings)
    if lattice is None:
        lattice = build_lattice(deck, prepared)
    return Tracker(lattice, prepared, bpms)


def _beta(energy_gev: float) -> float:
    gamma = 1 + energy_gev / MASS_GEV
    return math.sqrt(1 - 1 / gamma**2)


def _brho(energy_gev: float) -> float:
    momentum = math.sqrt(energy_gev * (energy_gev + 2 * MASS_GEV))
    return momentum * 1e9 / C


def _exit(tracker, name: str):
    return next(e for e in tracker.exits if e.name == name)


def _before(tracker, name: str):
    exits = tracker.exits
    return exits[next(i for i, e in enumerate(exits) if e.name == name) - 1]


# --- the first track ----------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_every_top_level_node_records_its_exit_on_deck_s(tmp_path) -> None:
    tracker = _tracker(_magnets(tmp_path), _settings("LINE", 2.5), {"M1": BPM_HZ})
    nodes = tracker.lattice.getNodes()
    assert [e.name for e in tracker.exits] == [n.getName() for n in nodes]
    assert [e.index for e in tracker.exits] == list(range(len(nodes)))
    assert _exit(tracker, "Q1").s == pytest.approx(1.55)
    assert _exit(tracker, "M1").s == pytest.approx(2.8)
    assert tracker.exits[-1].s == pytest.approx(3.0)
    # no RF: the energy stays the beam's, and no particle is lost
    assert all(e.energy_mev == pytest.approx(2.5) for e in tracker.exits)
    assert all(e.particles == PARTICLES for e in tracker.exits)
    first = tracker.exits[0]
    assert first.size_x == pytest.approx(1e-3, rel=0.2)
    assert first.size_z == pytest.approx(1e-3, rel=0.2)


@pytest.mark.usefixtures("orbit")
def test_the_same_settings_track_the_same_bunch(tmp_path) -> None:
    one = _tracker(_magnets(tmp_path, name="one.xdxf"), _settings("LINE", 2.5))
    two = _tracker(_magnets(tmp_path, name="two.xdxf"), _settings("LINE", 2.5))
    other = _tracker(_magnets(tmp_path, name="three.xdxf"), _settings("LINE", 2.5, seed=7))
    assert one.exits == two.exits
    assert one.exits != other.exits


#: The Twiss a distribution test asks for in x and y: alpha, beta in m, rms emittance in m rad.
TWISS_ASKED = {"x": (-1.5, 2.0, 2e-6), "y": (0.8, 0.5, 1e-6)}


def _drawn(tmp_path: Path, **tracker_args):
    """The initial bunch's (x, x') and (y, y') columns, drawn from 20 000 particles."""
    import numpy as np

    from osprey_pyorbit.tracking import Tracker

    twiss = {
        plane: {"alpha": alpha, "beta": beta, "emittance": eps}
        for plane, (alpha, beta, eps) in TWISS_ASKED.items()
    }
    twiss["z"] = {"alpha": 0.0, "beta": 1.0, "emittance": 1e-6}
    settings = _settings("LINE", 2.5, particles=20_000)
    settings["pyorbit"]["beam"]["twiss"] = twiss
    deck = _magnets(tmp_path)
    prepared = prepare(deck, settings)
    tracker = Tracker(build_lattice(deck, prepared), prepared, **tracker_args)
    bunch = tracker._initial_bunch()
    n = bunch.getSize()
    columns = {
        "x": (bunch.x, bunch.xp),
        "y": (bunch.y, bunch.yp),
    }
    return {
        plane: tuple(np.array([get(i) for i in range(n)]) for get in pair)
        for plane, pair in columns.items()
    }


def _invariant(plane: str, u, up):
    """Each particle's Courant-Snyder invariant over the asked rms emittance."""
    alpha, beta, eps = TWISS_ASKED[plane]
    gamma = (1 + alpha**2) / beta
    return (gamma * u**2 + 2 * alpha * u * up + beta * up**2) / eps


@pytest.mark.usefixtures("orbit")
@pytest.mark.parametrize("distribution", ["gaussian", "waterbag"])
def test_the_bunch_has_the_asked_rms_twiss(tmp_path, distribution) -> None:
    import numpy as np

    for plane, (u, up) in _drawn(tmp_path, distribution=distribution).items():
        alpha, beta, eps = TWISS_ASKED[plane]
        uu, uup, upup = np.mean(u * u), np.mean(u * up), np.mean(up * up)
        rms_eps = math.sqrt(uu * upup - uup**2)
        assert rms_eps == pytest.approx(eps, rel=0.03)
        assert uu / rms_eps == pytest.approx(beta, rel=0.03)
        assert -uup / rms_eps == pytest.approx(alpha, rel=0.03, abs=0.03)


@pytest.mark.usefixtures("orbit")
def test_a_waterbag_bunch_is_bounded_where_a_gaussian_one_is_not(tmp_path) -> None:
    # a 6D waterbag of unit rms fills the ball of radius sqrt(8): every particle's
    # invariant in one plane stays within 8 rms emittances
    for plane, (u, up) in _drawn(tmp_path, distribution="waterbag").items():
        assert _invariant(plane, u, up).max() <= 8.0 * 1.0001
    for plane, (u, up) in _drawn(tmp_path).items():
        assert _invariant(plane, u, up).max() > 8.0


@pytest.mark.usefixtures("orbit")
def test_the_default_distribution_is_the_gaussian(tmp_path) -> None:
    from osprey_pyorbit.tracking import _DISTRIBUTIONS, Tracker

    assert _DISTRIBUTIONS[0] == "gaussian"
    default = _tracker(_magnets(tmp_path, name="one.xdxf"), _settings("LINE", 2.5))
    deck = _magnets(tmp_path, name="two.xdxf")
    prepared = prepare(deck, _settings("LINE", 2.5))
    lattice = build_lattice(deck, prepared)
    named = Tracker(lattice, prepared, distribution="gaussian")
    assert default.distribution == named.distribution == "gaussian"
    assert default.exits == named.exits


@pytest.mark.usefixtures("orbit")
def test_an_unknown_distribution_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="waterbag"):
        _drawn(tmp_path, distribution="kv")


@pytest.mark.usefixtures("orbit")
def test_checkpoints_sit_only_at_the_start_and_writable_nodes(tmp_path) -> None:
    tracker = _tracker(_magnets(tmp_path), _settings("LINE", 2.5), {"M1": BPM_HZ})
    lattice = tracker.lattice
    index = {n.getName(): lattice.getNodeIndex(n) for n in lattice.getNodes()}
    assert tracker.checkpoints == (0, index["Q1"], index["C2"])
    # the corrector inside the quadrupole re-tracks from the quadrupole
    assert tracker.index_of("C1") == index["Q1"]
    assert tracker.index_of("M1") == index["M1"]
    with pytest.raises(KeyError):
        tracker.index_of("NOPE")


@pytest.mark.usefixtures("orbit")
def test_a_cavity_retracks_from_its_first_gap(tmp_path) -> None:
    tracker = _tracker(_gap(tmp_path, 10.0), _settings("RFL", 2.5))
    gap = tracker.lattice.getNodeForName("G1")
    assert tracker.index_of("CAV") == tracker.lattice.getNodeIndex(gap)
    assert tracker.index_of("CAV") in tracker.checkpoints


# --- BPMs ---------------------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_a_bpm_reads_the_centroid_and_the_arrival_phase(tmp_path) -> None:
    tracker = _tracker(_magnets(tmp_path), _settings("LINE", 2.5), {"M1": BPM_HZ})
    reading = tracker.bpms["M1"]
    assert reading.s == pytest.approx(2.8)
    # centred at the start; the drifts' chromatic terms leave a sampling offset
    assert reading.x == pytest.approx(0.0, abs=1e-6)
    assert reading.y == pytest.approx(0.0, abs=1e-6)
    t_sync = (2.8 - 1.0) / (_beta(2.5e-3) * C)
    expected = math.remainder(360.0 * BPM_HZ * t_sync, 360.0)
    assert reading.phase_deg == pytest.approx(expected, abs=0.05)
    assert -180.0 < reading.phase_deg <= 180.0


@pytest.mark.usefixtures("orbit")
def test_a_bpm_keeps_its_arrival_phase_before_the_wrap(tmp_path) -> None:
    tracker = _tracker(_magnets(tmp_path), _settings("LINE", 2.5), {"M1": BPM_HZ})
    reading = tracker.bpms["M1"]
    t_sync = (2.8 - 1.0) / (_beta(2.5e-3) * C)
    # many periods of flight: the unwrapped phase is far outside one period
    assert 360.0 * BPM_HZ * t_sync > 3600.0
    assert reading.phase_unwrapped_deg == pytest.approx(360.0 * BPM_HZ * t_sync, abs=0.05)
    assert math.remainder(reading.phase_unwrapped_deg - reading.phase_deg, 360.0) == (
        pytest.approx(0.0, abs=1e-9)
    )


@pytest.mark.usefixtures("orbit")
def test_a_corrector_write_moves_the_downstream_bpm_by_its_kick(tmp_path) -> None:
    tracker = _tracker(_magnets(tmp_path, gradient=0.0), _settings("LINE", 2.5), {"M1": BPM_HZ})
    field = 1e-3
    tracker.lattice.getNodeForName("C2").setParam("B", field)
    tracker.retrack(tracker.index_of("C2"))
    theta = field * 0.2 / _brho(2.5e-3)
    assert tracker.bpms["M1"].y == pytest.approx(theta * 0.8, rel=1e-3)
    assert tracker.bpms["M1"].x == pytest.approx(0.0, abs=1e-6)


# --- re-tracking (CC-2) -------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_repeated_retracks_leave_upstream_records_bit_identical(tmp_path) -> None:
    deck = _magnets(tmp_path)
    settings = _settings("LINE", 2.5)
    tracker = _tracker(deck, settings, {"M1": BPM_HZ})
    start = tracker.index_of("C2")
    upstream = tuple(e for e in tracker.exits if e.index < start)
    original_m1 = tracker.bpms["M1"]
    corrector = tracker.lattice.getNodeForName("C2")
    for field in (1e-3, -2e-3, 5e-4):
        corrector.setParam("B", field)
        tracker.retrack(start)
        assert tuple(e for e in tracker.exits if e.index < start) == upstream
        assert tracker.bpms["M1"] != original_m1
        # the resumed track is the full track of the lattice as it now stands
        fresh = _tracker(deck, settings, {"M1": BPM_HZ}, lattice=tracker.lattice)
        assert fresh.exits == tracker.exits
        assert fresh.bpms == tracker.bpms
    corrector.setParam("B", 0.0)
    tracker.retrack(start)
    assert tracker.bpms["M1"] == original_m1


@pytest.mark.usefixtures("orbit")
def test_a_retrack_resumes_from_the_nearest_checkpoint_before_its_index(tmp_path) -> None:
    tracker = _tracker(_magnets(tmp_path), _settings("LINE", 2.5), {"M1": BPM_HZ})
    m1 = tracker.index_of("M1")
    before = tracker.exits
    tracker.retrack(m1)
    # M1 is no write site: the track resumes at C2, and nothing changed
    assert tracker.exits == before
    assert tuple(e.index for e in tracker.exits) == tuple(range(len(before)))


# --- RF -----------------------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_a_cavity_at_zero_amplitude_leaves_the_energy_unchanged(tmp_path) -> None:
    tracker = _tracker(_gap(tmp_path, 50.0), _settings("RFL", 2.5), {"M2": BPM_HZ})
    assert _exit(tracker, "G1").energy_mev > _before(tracker, "G1").energy_mev
    tracker.lattice.getRF_Cavity("CAV").setAmp(0.0)
    tracker.retrack(tracker.index_of("CAV"))
    assert _exit(tracker, "G1").energy_mev == _before(tracker, "G1").energy_mev
    assert tracker.exits[-1].energy_mev == tracker.exits[0].energy_mev


@pytest.mark.usefixtures("orbit")
def test_a_decelerated_beam_whose_energy_collapses_has_no_solve(tmp_path) -> None:
    tracker = _tracker(_gap(tmp_path, 200.0), _settings("RFL", 2.5), {"M2": BPM_HZ})
    before, readings = tracker.exits, dict(tracker.bpms)
    tracker.lattice.getRF_Cavity("CAV").setPhase(math.pi)
    with pytest.raises(BeamSolveError):
        tracker.retrack(tracker.index_of("CAV"))
    assert tracker.exits == before
    assert dict(tracker.bpms) == readings


# --- losses -------------------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_a_total_loss_deck_has_no_solve(tmp_path) -> None:
    with pytest.raises(BeamSolveError) as caught:
        _tracker(_magnets(tmp_path), _settings("LINE", 2.5, aperture_m=1e-6))
    assert "every particle was lost" in str(caught.value)


@pytest.mark.usefixtures("orbit")
def test_a_write_that_loses_the_beam_keeps_the_last_records(tmp_path) -> None:
    tracker = _tracker(_magnets(tmp_path), _settings("LINE", 2.5), {"M1": BPM_HZ})
    before, readings = tracker.exits, dict(tracker.bpms)
    corrector = tracker.lattice.getNodeForName("C2")
    corrector.setParam("B", 5.0)
    with pytest.raises(BeamSolveError) as caught:
        tracker.retrack(tracker.index_of("C2"))
    assert "every particle was lost" in str(caught.value)
    assert tracker.exits == before
    assert dict(tracker.bpms) == readings
    corrector.setParam("B", 0.0)
    tracker.retrack(tracker.index_of("C2"))
    assert tracker.exits == before


# --- space charge -------------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
@pytest.mark.parametrize("mode", ["ellipse", "fft3d"])
def test_space_charge_widens_the_beam(tmp_path, mode) -> None:
    off = _tracker(_magnets(tmp_path, 0.0, "off.xdxf"), _settings("LINE", 2.5), {"M1": BPM_HZ})
    on = _tracker(
        _magnets(tmp_path, 0.0, "on.xdxf"),
        _settings("LINE", 2.5, current_ma=5.0, space_charge=mode),
        {"M1": BPM_HZ},
    )
    assert on.exits[-1].particles == PARTICLES
    assert on.exits[-1].size_x > off.exits[-1].size_x


@pytest.mark.usefixtures("orbit")
def test_a_current_with_no_bunch_frequency_is_refused(tmp_path) -> None:
    with pytest.raises(FacilityBuildError) as caught:
        _tracker(_magnets(tmp_path), _settings("LINE", 2.5, current_ma=10.0))
    assert caught.value.kind == "engine-invalid"
    assert "bunch frequency" in str(caught.value)
