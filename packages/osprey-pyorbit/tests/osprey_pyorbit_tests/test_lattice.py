"""The lattice builder: one deck path as a PyORBIT3 linac lattice.

Every deck is a small synthetic one written into a temporary directory:

* ``magnets`` -- sequence ``LINE`` from s=1 m to s=3 m: quadrupole ``Q1``
  centred at s=1.5 m with a horizontal corrector ``C1`` at its centre, a
  vertical corrector ``C2`` at s=2 m, and BPM ``M1`` at s=2.8 m;
* ``gap`` -- sequence ``RFL`` holding cavity ``CAV`` with one thin gap ``G1``
  at s=0.5 m;
* ``tank`` -- sequence ``S1`` holding cavity ``TANK`` with 24 thin gaps
  ``G00`` .. ``G23`` one RF period apart at 30 degrees before crest, all on
  the ``beta_s`` of the 3 MeV the beam enters with, which it leaves by 1 MeV.

The magnet checks compare a tracked particle with the analytic transport:
the thick-quadrupole matrix and the thin corrector kick ``B L_eff / B rho``.
The gap checks compare the energy gain at crest with the TTF model on the
deck's own inverse expansion; the tank checks compare the synchronous energy
with that model tracked gap by gap in this file, and hold the rms longitudinal
emittance of a bunch constant. Every test but the first needs PyORBIT3 and
skips without it; ``tests/image/run.sh`` runs them where it is installed.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from osprey_facility.errors import FacilityBuildError
from osprey_pyorbit.lattice import build_lattice
from osprey_pyorbit_tests._harness import write_deck

#: The proton rest energy in GeV, and c in m/s.
MASS_GEV = 0.93827208816
C = 299_792_458.0

#: The aperture radius the settings give an element the deck states none for.
DEFAULT_APERTURE = 0.03


def _settings(path: str, energy_mev: float, **extra):
    twiss = {plane: {"alpha": 0.0, "beta": 1.0, "emittance": 1e-6} for plane in "xyz"}
    block = {
        "solve": "single_pass",
        "path": path,
        "beam": {"kinetic_energy_mev": energy_mev, "twiss": twiss},
        "aperture_m": DEFAULT_APERTURE,
    }
    return {"pyorbit": {**block, **extra}}


def _magnets(tmp_path: Path, gradient: float, h_field: float, v_field: float) -> Path:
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
            <attributes><steerer dfltMagFld="{h_field}" len="0.1" /></attributes>
        </node>
        <node id="C2" len="0.0" pos="1.0" type="DCV">
            <attributes><steerer dfltMagFld="{v_field}" len="0.2" /></attributes>
        </node>
        <node id="M1" len="0.0" pos="1.8" type="BPM">
            <attributes><bpm frequency="3.5E8" /></attributes>
        </node>
    </sequence>""",
    )


def _gap(tmp_path: Path, amp: float, phase: float, ttf: str) -> Path:
    coeffs = f' ttfCoeffs="{ttf}"' if ttf else ""
    return write_deck(
        tmp_path,
        f"""
    <sequence id="RFL" len="1.0" pos="0.0">
        <sequence id="CAV" len="0.2" pos="0.4" type="RF">
            <attributes>
                <rfcavity amp="{amp}" ampFactor="1.0" freq="350.0" phase="{phase}" />
            </attributes>
            <node id="G1" len="0.0" pos="0.1" type="RG">
                <attributes>
                    <rfgap ampFactor="1.0" length="0.03" phaseFactor="0.0"{coeffs} />
                </attributes>
            </node>
        </sequence>
    </sequence>""",
    )


def _bunch(energy_gev: float, *particles):
    from orbit.core.bunch import Bunch

    bunch = Bunch()
    bunch.mass(MASS_GEV)
    bunch.charge(1.0)
    bunch.getSyncParticle().kinEnergy(energy_gev)
    for particle in particles:
        bunch.addParticle(*particle)
    return bunch


def _track_to(lattice, name: str, bunch):
    lattice.trackBunch(bunch, index_stop=lattice.getNodeIndex(lattice.getNodeForName(name)))
    return bunch


def _brho(energy_gev: float) -> float:
    momentum = math.sqrt(energy_gev * (energy_gev + 2 * MASS_GEV))
    return momentum * 1e9 / C


def _beta(energy_gev: float) -> float:
    gamma = 1 + energy_gev / MASS_GEV
    return math.sqrt(1 - 1 / gamma**2)


def _energy(beta: float) -> float:
    return (1 / math.sqrt(1 - beta**2) - 1) * MASS_GEV


# --- PyORBIT3 absent ----------------------------------------------------------------

_REFUSING_CHILD = """
import sys

class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name.split(".", 1)[0] == "orbit":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, Refuse())
from osprey_facility.errors import FacilityBuildError
from osprey_pyorbit.lattice import build_lattice
try:
    build_lattice("absent.xdxf", {})
except FacilityBuildError as error:
    print(error.kind, "|", error)
"""


def test_a_missing_orbit_is_refused_naming_the_image_it_runs_in() -> None:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    result = subprocess.run(
        [sys.executable, "-c", _REFUSING_CHILD],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    kind, _, text = result.stdout.partition("|")
    assert kind.strip() == "engine-missing"
    assert "PyORBIT3" in text
    assert "virtual-accelerator image" in text


# --- structure ----------------------------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_the_lattice_spans_the_path_with_drifts_filling_the_gaps(tmp_path) -> None:
    lattice = build_lattice(_magnets(tmp_path, 1.0, 0.0, 0.0), _settings("LINE", 2.5))
    names = [node.getName() for node in lattice.getNodes()]
    assert [name for name in names if ":drift:" not in name] == ["Q1", "C2", "M1"]
    assert names[0].startswith("LINE:drift") and names[-1].startswith("LINE:drift")
    assert lattice.getLength() == pytest.approx(2.0, abs=1e-9)
    positions = lattice.getNodePositionsDict()
    start = 1.0  # the path's start in deck s
    assert [p + start for p in positions[lattice.getNodeForName("Q1")]] == pytest.approx(
        [1.45, 1.55]
    )
    assert positions[lattice.getNodeForName("C2")][0] + start == pytest.approx(2.0)
    assert positions[lattice.getNodeForName("M1")][0] + start == pytest.approx(2.8)


@pytest.mark.usefixtures("orbit")
def test_a_corrector_inside_a_quadrupole_is_its_child_at_the_centre(tmp_path) -> None:
    from orbit.lattice import AccNode

    lattice = build_lattice(_magnets(tmp_path, 1.0, 0.002, 0.0), _settings("LINE", 2.5))
    quad = lattice.getNodeForName("Q1")
    children = [child.getName() for child in quad.getChildNodes(AccNode.BODY, 0, AccNode.AFTER)]
    assert "C1" in children
    corrector = next(
        c for c in quad.getChildNodes(AccNode.BODY, 0, AccNode.AFTER) if c.getName() == "C1"
    )
    assert corrector.getParam("B") == pytest.approx(0.002)
    assert corrector.getParam("effLength") == pytest.approx(0.1)
    assert quad.getParam("dB/dr") == pytest.approx(1.0)


@pytest.mark.usefixtures("orbit")
def test_magnets_and_drifts_carry_apertures_from_the_deck_or_the_settings(tmp_path) -> None:
    from orbit.lattice import AccNode

    lattice = build_lattice(_magnets(tmp_path, 0.0, 0.0, 0.0), _settings("LINE", 2.5))
    quad = lattice.getNodeForName("Q1")
    entrance = [c for c in quad.getChildNodes(AccNode.ENTRANCE) if c.getName() == "Q1:AprtIn"]
    exit_ = [c for c in quad.getChildNodes(AccNode.EXIT) if c.getName() == "Q1:AprtOut"]
    assert len(entrance) == 1 and len(exit_) == 1
    assert (entrance[0].shape, entrance[0].a) == (1, pytest.approx(0.015))
    drift = lattice.getNodes()[0]
    drift_apertures = [c for c in drift.getChildNodes(AccNode.ENTRANCE) if ":Aprt" in c.getName()]
    assert [c.a for c in drift_apertures] == [pytest.approx(DEFAULT_APERTURE)]


@pytest.mark.usefixtures("orbit")
def test_a_particle_outside_the_quadrupole_aperture_is_lost(tmp_path) -> None:
    lattice = build_lattice(_magnets(tmp_path, 0.0, 0.0, 0.0), _settings("LINE", 2.5))
    # 0.02 m clears the drifts' 0.03 m but not the quadrupole's 0.015 m.
    bunch = _bunch(2.5e-3, (0.02, 0.0, 0.0, 0.0, 0.0, 0.0), (0.001, 0.0, 0.0, 0.0, 0.0, 0.0))
    lattice.trackBunch(bunch)
    assert bunch.getSize() == 1
    assert bunch.x(0) == pytest.approx(0.001)


# --- the analytic thin-lens checks --------------------------------------------------


@pytest.mark.usefixtures("orbit")
def test_a_quadrupole_focuses_as_the_analytic_lens(tmp_path) -> None:
    gradient, energy, x0 = 1.0, 2.5e-3, 1e-3
    lattice = build_lattice(_magnets(tmp_path, gradient, 0.0, 0.0), _settings("LINE", 2.5))
    bunch = _track_to(lattice, "M1", _bunch(energy, (x0, 0.0, 0.0, 0.0, 0.0, 0.0)))
    k = gradient / _brho(energy)
    root, length = math.sqrt(k), 0.1
    # drift 0.45 m, thick quadrupole, drift 1.25 m to the BPM
    x_in = x0
    x_q = x_in * math.cos(root * length)
    xp_q = -root * math.sin(root * length) * x_in
    x_bpm = x_q + 1.25 * xp_q
    assert bunch.xp(0) == pytest.approx(xp_q, rel=1e-6)
    assert bunch.x(0) == pytest.approx(x_bpm, rel=1e-6)
    # the thin-lens kick -k L x, to the order (k L^2) of its own approximation
    assert bunch.xp(0) == pytest.approx(-k * length * x0, rel=k * length**2)


@pytest.mark.usefixtures("orbit")
def test_correctors_kick_by_their_field_times_effective_length(tmp_path) -> None:
    h_field, v_field, energy = 0.002, -0.001, 2.5e-3
    lattice = build_lattice(_magnets(tmp_path, 0.0, h_field, v_field), _settings("LINE", 2.5))
    bunch = _track_to(lattice, "M1", _bunch(energy, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
    theta_x = -h_field * 0.1 / _brho(energy)
    theta_y = v_field * 0.2 / _brho(energy)
    assert bunch.xp(0) == pytest.approx(theta_x, rel=1e-5)
    assert bunch.yp(0) == pytest.approx(theta_y, rel=1e-5)
    # C1 acts at s=1.5 m, C2 at s=2.0 m; the BPM is at s=2.8 m
    assert bunch.x(0) == pytest.approx(theta_x * 1.3, rel=1e-5)
    assert bunch.y(0) == pytest.approx(theta_y * 0.8, rel=1e-5)


# --- thin gaps ----------------------------------------------------------------------


def _ttf(coeffs: list[float], beta: float) -> float:
    """T(beta) from the TraceWin inverse expansion, un-normalised."""
    if not coeffs:
        return 1.0
    u = coeffs[0] / beta - 1
    return sum(value * u**order / math.factorial(order) for order, value in enumerate(coeffs[1:]))


def _expected_gain(energy: float, e0tl: float, coeffs: list[float]) -> float:
    """The TTF thin-gap gain at crest: T taken at mid-gap energy, as the model does."""
    t_s = coeffs[1] if coeffs else 1.0
    e0l = e0tl / t_s
    first = e0l * _ttf(coeffs, _beta(energy))
    return e0l * _ttf(coeffs, _beta(energy + first / 2))


COEFFS = [0.08, 0.8, -0.3, 0.1]


def _gain(tmp_path: Path, amp: float, energy: float, coeffs: list[float], phase: float = 0.0):
    deck = _gap(tmp_path, amp, phase, ",".join(str(c) for c in coeffs))
    lattice = build_lattice(deck, _settings("RFL", energy * 1e3))
    bunch = _bunch(energy, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    lattice.trackBunch(bunch)
    return lattice, bunch.getSyncParticle().kinEnergy() - energy


@pytest.mark.usefixtures("orbit")
def test_a_thin_gap_at_crest_at_beta_s_gains_e0tl(tmp_path) -> None:
    amp = 0.01  # MV/m: a gain small enough that beta hardly moves across the gap
    e0tl = 1e-3 * amp * 0.03
    lattice, gain = _gain(tmp_path, amp, _energy(COEFFS[0]), COEFFS)
    assert gain == pytest.approx(e0tl, rel=1e-4)
    cavity = lattice.getRF_Cavities()[0]
    assert cavity.getName() == "CAV" and cavity.isDesignSetUp()


@pytest.mark.parametrize("ratio", [0.9, 1.0, 1.15], ids=["below", "at", "above"])
@pytest.mark.usefixtures("orbit")
def test_a_thin_gap_at_crest_gains_e0tl_times_the_normalised_ttf(tmp_path, ratio) -> None:
    amp = 2.0
    e0tl = 1e-3 * amp * 0.03
    energy = _energy(COEFFS[0] * ratio)
    _, gain = _gain(tmp_path, amp, energy, COEFFS)
    assert gain == pytest.approx(_expected_gain(energy, e0tl, COEFFS), rel=1e-4)
    if ratio != 1.0:
        assert abs(gain / e0tl - 1) > 1e-3  # the TTF shape is in play


@pytest.mark.usefixtures("orbit")
def test_a_gap_without_coefficients_gains_e0tl(tmp_path) -> None:
    amp = 2.0
    _, gain = _gain(tmp_path, amp, 3e-3, [])
    assert gain == pytest.approx(1e-3 * amp * 0.03, rel=1e-9)


@pytest.mark.usefixtures("orbit")
def test_a_gap_off_crest_by_90_degrees_gains_nothing(tmp_path) -> None:
    _, gain = _gain(tmp_path, 2.0, _energy(COEFFS[0]), COEFFS, phase=-90.0)
    assert gain == pytest.approx(0.0, abs=1e-12)


@pytest.mark.usefixtures("orbit")
def test_a_gap_that_takes_more_than_the_beam_energy_leaves_no_positive_energy(tmp_path) -> None:
    energy = _energy(COEFFS[0])
    deck = _gap(tmp_path, 200.0, 0.0, ",".join(str(c) for c in COEFFS))
    lattice = build_lattice(deck, _settings("RFL", energy * 1e3))
    lattice.getRF_Cavities()[0].setPhase(math.pi)  # 6 MeV against a 3 MeV beam
    bunch = _bunch(energy, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    lattice.trackBunch(bunch)
    after = bunch.getSyncParticle().kinEnergy()
    assert not (math.isfinite(after) and after > 0.0)


# --- the gap map preserves longitudinal phase-space area -----------------------------

#: The tank: 350 MHz, 30 degrees before crest (the bunching side), 2 MV/m on 3 cm gaps.
TANK_FREQUENCY = 350e6
TANK_PHASE = -30.0
TANK_AMP = 2.0
TANK_GAPS = 24
TANK_ENERGY = 3e-3
#: Every gap's ``T_s, kT_s, k2T_s``: a transit-time factor that falls with kappa.
TANK_SHAPE = [0.8, -0.3, 0.1]

#: The relative band the acceptance gates hold the beam energy in.
ENERGY_BAND = 1e-3


def _ttf_slope(coeffs: list[float], beta: float, frequency: float) -> float:
    """dT/dkappa of the inverse expansion at *beta*."""
    u = coeffs[0] / beta - 1
    kappa_s = 2 * math.pi * frequency / (C * coeffs[0])
    slope = sum(
        value * u ** (order - 1) / math.factorial(order - 1)
        for order, value in enumerate(coeffs[1:])
        if order
    )
    return slope / kappa_s


class _Reference:
    """The synchronous particle of the TTF model, tracked gap by gap.

    At a gap it gains ``E0L T cos(phi)`` with T at the mid-gap energy and its
    clock moves by the model's phase correction ``E0L kappa T' sin(phi) /
    (m beta^2 gamma^3)``; ``phi`` is the cavity phase plus the RF phase elapsed
    since the first gap. With ``ttf=False`` every gap gains ``E0TL cos(phi)``.
    """

    def __init__(self, energy: float, e0tl: float, phase: float, *, ttf: bool = True) -> None:
        self.energy, self.e0tl, self.phase, self.ttf = energy, e0tl, phase, ttf
        self.time = 0.0
        self.first: float | None = None

    def drift(self, length: float) -> None:
        self.time += length / (_beta(self.energy) * C)

    def gap(self, coeffs: list[float]) -> None:
        if self.first is None:
            self.first = self.time
        omega = 2 * math.pi * TANK_FREQUENCY
        phi = self.phase + omega * (self.time - self.first)
        if not self.ttf:
            self.energy += self.e0tl * math.cos(phi)
            return
        e0l = self.e0tl / coeffs[1]
        first = e0l * _ttf(coeffs, _beta(self.energy)) * math.cos(phi)
        mid = self.energy + first / 2
        beta, gamma = _beta(mid), 1 + mid / MASS_GEV
        kappa = omega / (C * beta)
        slope = _ttf_slope(coeffs, beta, TANK_FREQUENCY)
        self.time += e0l * kappa * slope * math.sin(phi) / (MASS_GEV * beta**2 * gamma**3) / omega
        self.energy += e0l * _ttf(coeffs, beta) * math.cos(phi)


def _tank_layout() -> list[tuple[float, list[float]]]:
    """Each gap's s in the cavity and its coefficients, one RF period apart on the TTF track."""
    track = _Reference(TANK_ENERGY, 1e-3 * TANK_AMP * 0.03, math.radians(TANK_PHASE))
    coeffs = [round(_beta(TANK_ENERGY), 6), *TANK_SHAPE]
    s, gaps = 0.05, []
    for _ in range(TANK_GAPS):
        gaps.append((round(s, 9), coeffs))
        track.gap(coeffs)
        s += _beta(track.energy) * C / TANK_FREQUENCY
    return gaps


def _tank(tmp_path: Path) -> tuple[Path, list[tuple[float, list[float]]]]:
    gaps = _tank_layout()
    span = gaps[-1][0] + 0.05
    nodes = "\n".join(
        f'<node id="G{index:02d}" len="0.0" pos="{s!r}" type="RG"><attributes>'
        f'<rfgap ampFactor="1.0" length="0.03" phaseFactor="0.0"'
        f' ttfCoeffs="{",".join(repr(c) for c in coeffs)}" /></attributes></node>'
        for index, (s, coeffs) in enumerate(gaps)
    )
    deck = write_deck(
        tmp_path,
        f"""
    <sequence id="S1" len="{span + 0.2!r}" pos="0.0">
        <sequence id="TANK" len="{span!r}" pos="0.1" type="RF">
            <attributes>
                <rfcavity amp="{TANK_AMP}" ampFactor="1.0" freq="{TANK_FREQUENCY / 1e6}"
                          phase="{TANK_PHASE}" />
            </attributes>
            {nodes}
        </sequence>
    </sequence>""",
    )
    return deck, gaps


def _reference_energies(gaps: list[tuple[float, list[float]]], *, ttf: bool) -> list[float]:
    track = _Reference(TANK_ENERGY, 1e-3 * TANK_AMP * 0.03, math.radians(TANK_PHASE), ttf=ttf)
    energies, last = [], gaps[0][0]
    for s, coeffs in gaps:
        track.drift(s - last)
        track.gap(coeffs)
        energies.append(track.energy)
        last = s
    return energies


def _longitudinal_emittance(bunch) -> float:
    """The rms emittance in (z, dE) over beta: the invariant of an accelerating linac."""
    import numpy as np

    count = bunch.getSize()
    z = np.array([bunch.z(i) for i in range(count)])
    energy = np.array([bunch.dE(i) for i in range(count)])
    covariance = np.cov(z, energy, bias=True)
    return math.sqrt(np.linalg.det(covariance)) / bunch.getSyncParticle().beta()


def _track_tank(lattice, bunch) -> list[tuple[float, float]]:
    """The synchronous energy and the bunch's emittance over beta after every gap."""
    from orbit.lattice import AccActionsContainer

    rows = []

    def after(params) -> None:
        if params["node"].getName().startswith("G"):
            energy = params["bunch"].getSyncParticle().kinEnergy()
            rows.append((energy, _longitudinal_emittance(params["bunch"])))

    actions = AccActionsContainer("after every gap")
    actions.addAction(after, AccActionsContainer.EXIT)
    lattice.trackBunch(bunch, actionContainer=actions)
    return rows


def _gaussian_bunch(sigma_z: float, sigma_energy: float, count: int = 2000):
    import numpy as np

    rng = np.random.default_rng(20)
    z = rng.normal(0.0, sigma_z, count)
    energy = rng.normal(0.0, sigma_energy, count)
    return _bunch(
        TANK_ENERGY, *((0.0, 0.0, 0.0, 0.0, a, b) for a, b in zip(z, energy, strict=True))
    )


@pytest.mark.usefixtures("orbit")
def test_a_bunch_keeps_its_longitudinal_emittance_and_its_energy_band_through_a_tank(
    tmp_path, monkeypatch
) -> None:
    from orbit.py_linac.lattice import BaseRF_Gap

    deck, gaps = _tank(tmp_path)
    lattice = build_lattice(deck, _settings("S1", TANK_ENERGY * 1e3))
    # 0.02 degrees rms of RF phase and 0.1 keV rms: on axis and far inside the
    # bucket, where the gap acts on (z, dE) as a linear map.
    sigma_z = math.radians(0.02) * _beta(TANK_ENERGY) * C / (2 * math.pi * TANK_FREQUENCY)
    bunch = _gaussian_bunch(sigma_z, 1e-7)
    start = _longitudinal_emittance(bunch)
    rows = _track_tank(lattice, bunch)
    assert len(rows) == TANK_GAPS and bunch.getSize() == 2000

    # A linear map of unit determinant in (z / beta, dE) leaves the rms
    # emittance over beta exactly as it was, whatever the sample. What remains
    # is the curvature of cos over the bunch: a kick quadratic in z of 5e-5 of
    # the energy spread per gap, which moves the rms emittance only through
    # the sample's z^2-dE correlation (a few percent at 2000 particles), so by
    # about 1e-6 per gap and 1e-5 over the tank. The bound is ten times that.
    # The emittance is compared as a ratio to its start: the emittance itself
    # is far below any absolute tolerance.
    for index, (_, emittance) in enumerate(rows):
        assert emittance / start == pytest.approx(1.0, rel=1e-4), f"after gap G{index:02d}"

    # The synchronous energy is the TTF model's at every gap ...
    expected = _reference_energies(gaps, ttf=True)
    for index, ((energy, _), reference) in enumerate(zip(rows, expected, strict=True)):
        assert energy == pytest.approx(reference, rel=1e-6), f"after gap G{index:02d}"
        assert abs(energy / reference - 1) < ENERGY_BAND
    assert rows[-1][0] > TANK_ENERGY + 1e-3  # the tank accelerates by over 1 MeV
    # ... which a fixed E0TL per gap, without T(beta), leaves the band on.
    fixed = _reference_energies(gaps, ttf=False)
    assert max(abs(a / b - 1) for a, b in zip(fixed, expected, strict=True)) > ENERGY_BAND

    # PyORBIT's own TTF map, on the same tank and the same bunch, kicks every
    # particle's phase by T' without the energy partner of that kick: the
    # synchronous track is the same and the longitudinal emittance grows at
    # every gap, by over 5 % across the tank.
    gap_type = type(lattice.getNodeForName("G00"))
    monkeypatch.setattr(gap_type, "ttf_track_bunch__", BaseRF_Gap.ttf_track_bunch__)
    stock = _track_tank(lattice, _gaussian_bunch(sigma_z, 1e-7))
    assert stock[-1][0] == pytest.approx(rows[-1][0], rel=1e-9)
    assert stock[-1][1] / start > 1.05


@pytest.mark.parametrize("phase", [-30.0, -60.0, 20.0])
@pytest.mark.usefixtures("orbit")
def test_one_gap_maps_z_and_de_with_determinant_beta_out_over_beta_in(tmp_path, phase) -> None:
    amp, energy = 20.0, _energy(COEFFS[0] * 1.1)  # off beta_s, so T' is in play
    deck = _gap(tmp_path, amp, phase, ",".join(str(c) for c in COEFFS))
    lattice = build_lattice(deck, _settings("RFL", energy * 1e3))
    gap = lattice.getNodeForName("G1")
    step_z, step_energy, step_x, step_xp = 1e-6, 1e-8, 1e-6, 1e-6
    bunch = _bunch(
        energy,
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, step_z, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, step_energy),
        (step_x, 0.0, step_x, 0.0, 0.0, 0.0),
        (0.0, step_xp, 0.0, step_xp, 0.0, 0.0),
    )
    index = lattice.getNodeIndex(gap)
    lattice.trackBunch(bunch, index_start=index, index_stop=index)
    synchronous = bunch.getSyncParticle()
    beta_in, beta_out = _beta(energy), synchronous.beta()
    assert beta_out != pytest.approx(beta_in, rel=1e-4)  # the gap changed the energy
    dz = [(bunch.z(i) - bunch.z(0)) for i in (1, 2)]
    de = [(bunch.dE(i) - bunch.dE(0)) for i in (1, 2)]
    determinant = (dz[0] * de[1] - dz[1] * de[0]) / (step_z * step_energy)
    # Area in (z / beta, dE) is preserved; finite steps leave the determinant
    # exact to the steps' second order.
    assert determinant == pytest.approx(beta_out / beta_in, rel=1e-6)

    # Each transverse plane keeps its area in (x, beta gamma x'): the gap
    # scales x' by the momentum ratio and kicks it by a multiple of x.
    momentum_ratio = beta_in * (1 + energy / MASS_GEV) / (beta_out * synchronous.gamma())
    planes = ((bunch.x, bunch.xp), (bunch.y, bunch.yp))
    for position, angle in planes:
        transverse = position(3) * angle(4) - position(4) * angle(3)
        assert transverse / (step_x * step_xp) == pytest.approx(momentum_ratio, rel=1e-6)
        assert angle(3) != 0.0  # the gap kicks an off-axis particle


# --- refusals -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "named", "words"),
    [
        pytest.param(
            """<node id="QA" len="0.2" pos="0.5" type="Q"><attributes>
                   <magnet dfltMagFld="1" len="0.2" /></attributes></node>
               <node id="QB" len="0.2" pos="0.6" type="Q"><attributes>
                   <magnet dfltMagFld="1" len="0.2" /></attributes></node>""",
            "QB",
            "inside element QA",
            id="overlapping-magnets",
        ),
        pytest.param(
            """<node id="QE" len="0.2" pos="0.95" type="Q"><attributes>
                   <magnet dfltMagFld="1" len="0.2" /></attributes></node>""",
            "QE",
            "past the end",
            id="past-the-sequence-end",
        ),
        pytest.param(
            """<node id="CN" len="0.0" pos="0.5" type="DCH"><attributes>
                   <steerer dfltMagFld="0.001" /></attributes></node>""",
            "CN",
            "no effective length",
            id="corrector-without-length",
        ),
        pytest.param(
            """<node id="QG" len="0.2" pos="0.5" type="Q"><attributes>
                   <magnet dfltMagFld="1" len="0.2" /></attributes></node>
               <sequence id="CV" len="0.0" pos="0.5" type="RF"><attributes>
                   <rfcavity amp="1" ampFactor="1" freq="350" phase="0" /></attributes>
                 <node id="GQ" len="0.0" pos="0.0" type="RG"><attributes>
                   <rfgap ampFactor="1" length="0.03" phaseFactor="0" /></attributes></node>
               </sequence>""",
            "GQ",
            "inside magnet QG",
            id="gap-inside-a-magnet",
        ),
    ],
)
@pytest.mark.usefixtures("orbit")
def test_a_lattice_pyorbit_cannot_build_is_refused_by_name(tmp_path, body, named, words) -> None:
    deck = write_deck(tmp_path, f'<sequence id="S" len="1.0" pos="0.0">{body}</sequence>')
    with pytest.raises(FacilityBuildError) as caught:
        build_lattice(deck, _settings("S", 2.5))
    assert caught.value.kind == "engine-invalid"
    assert named in str(caught.value) and words in str(caught.value)
