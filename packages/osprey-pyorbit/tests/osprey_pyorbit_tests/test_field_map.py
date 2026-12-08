"""Field-map cavities in the lattice builder: one axis-field node per cavity.

Every deck is a small synthetic one written into a temporary directory:
sequence ``FM`` holding field-map cavities ``K1``, ``K2``, ... one after the
other, each a field-map node ``K<n>:F`` reading the map ``cav`` beside the
deck, with half a metre of drift before the first, between two and after the
last. The map is one of three synthetic cavity families, each a row of
half-wave cells of alternating sign under a parabolic envelope, zero outside
the cells:

* ``three-cell`` -- 350 MHz, 1.0 m, cells for beta 0.5, entered at 100 MeV;
* ``six-cell`` -- 700 MHz, 1.5 m, cells for beta 0.67, entered at 250 MeV;
* ``five-cell`` -- 700 MHz, 1.5 m, cells for beta 0.86, entered at 800 MeV.

The energy checks compare the synchronous particle's gain with the equation
of motion integrated in this file: ``dW/dz = q Ez(z) cos(phi)`` and
``dphi/dz = 2 pi f / (beta(W) c)`` from the cavity's phase at the map's
entrance, the energy moving along the map. The area checks hold the linear
map of one cavity to the determinant an accelerating linac allows, and the
rms longitudinal emittance of a bunch constant through a row of cavities.
The transverse checks compare the map of ``(x, x')`` through one cavity with
the paraxial equation of motion integrated beside the energy,
``d(beta gamma x')/dz = q x (-dEz/dz cos(phi) + beta omega/c Ez sin(phi)) /
(2 m c^2 beta)``: the radial electric field and the azimuthal magnetic field
an axis field carries off the axis.
Every test needs PyORBIT3 and skips without it; ``tests/image/run.sh`` runs
them where it is installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from osprey_facility.errors import FacilityBuildError
from osprey_pyorbit.lattice import _FIELD_MAP_STEP_M, build_lattice

pytestmark = pytest.mark.usefixtures("orbit")

#: The proton rest energy in GeV, and c in m/s.
MASS_GEV = 0.93827208816
C = 299_792_458.0

#: The drift, in m, before, between and after the cavities of a deck.
GAP_M = 0.5

#: The intervals a synthetic map is sampled on.
MAP_INTERVALS = 1000

#: How far any element of a cavity's map of (x, x') may lie from the integrated
#: one: in 1, m, 1/m and 1 for the four elements.
TRANSVERSE_TOLERANCE = 1e-4


@dataclass(frozen=True)
class Family:
    """One synthetic cavity family and the beam that enters it.

    Attributes:
        cells: The number of half-wave cells.
        cell_beta: The beta a cell is half an RF wavelength long at.
        frequency: The RF frequency in Hz.
        length: The map's length in m.
        amp: ``rfcavity@amp``: the integral of ``|Ez|`` along the axis in MV.
        phase: ``rfcavity@phase`` in degrees, at which the cavity accelerates.
        energy: The kinetic energy in GeV the beam enters with.
    """

    cells: int
    cell_beta: float
    frequency: float
    length: float
    amp: float
    phase: float
    energy: float

    def field(self) -> tuple[np.ndarray, np.ndarray]:
        """The map's ``z`` from its entrance and its Ez samples, unnormalised."""
        cell = self.cell_beta * C / self.frequency / 2
        active = self.cells * cell
        z = np.linspace(0.0, self.length, MAP_INTERVALS + 1)
        centred = z - self.length / 2
        inside = np.abs(centred) < active / 2
        wave = np.sin(np.pi * (centred + active / 2) / cell)
        return z, np.where(inside, wave * (1 - 0.3 * (2 * centred / active) ** 2), 0.0)


FAMILIES = {
    "three-cell": Family(3, 0.5, 350e6, 1.0, 7.5, -20.0, 0.1),
    "six-cell": Family(6, 0.67, 700e6, 1.5, 12.0, 160.0, 0.25),
    "five-cell": Family(5, 0.86, 700e6, 1.5, 18.0, -25.0, 0.8),
}

families = pytest.mark.parametrize("family", FAMILIES.values(), ids=FAMILIES.keys())


# --- decks ----------------------------------------------------------------------------


def _write_map(tmp_path: Path, family: Family, norm: float = 1.0, name: str = "cav.edz") -> None:
    _, field = family.field()
    samples = "\n".join(f"{value / norm:.12e}" for value in field)
    (tmp_path / name).write_text(
        f"{MAP_INTERVALS} {family.length}\n{norm}\n{samples}\n", encoding="utf-8"
    )


def _cavity(
    number: int,
    family: Family,
    start: float,
    *,
    node_length: float | None = None,
    factors: tuple[float, float] = (1.0, 1.0),
    inner: str = "",
) -> str:
    length = family.length if node_length is None else node_length
    return f"""
        <sequence id="K{number}" len="{length}" pos="{start}" type="RF">
            <attributes>
                <rfcavity amp="{family.amp}" ampFactor="{factors[0]}"
                    freq="{family.frequency / 1e6}" phase="{family.phase}" />
            </attributes>
            <node id="K{number}:F" len="{length}" pos="{length / 2}" type="RFM">
                <attributes>
                    <aperture shape="1" x="0.02" y="0.02" />
                    <fieldmap fieldMapFile="cav" />
                    <rfgap ampFactor="{factors[1]}" phaseFactor="0.0" />
                </attributes>
            </node>{inner}
        </sequence>"""


def _deck(tmp_path: Path, body: str, length: float) -> Path:
    deck = tmp_path / "deck.xdxf"
    deck.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<xdxf system="synthetic">\n'
        f'    <sequence id="FM" len="{length}" pos="0.0">{body}\n    </sequence>\n</xdxf>\n',
        encoding="utf-8",
    )
    return deck


def _row(tmp_path: Path, family: Family, count: int = 1, **cavity) -> Path:
    """A deck of *count* cavities of *family*, ``GAP_M`` of drift around each."""
    _write_map(tmp_path, family)
    pitch = GAP_M + family.length
    body = "".join(_cavity(n + 1, family, GAP_M + n * pitch, **cavity) for n in range(count))
    return _deck(tmp_path, body, count * pitch + GAP_M)


def _settings(family: Family, **extra):
    twiss = {plane: {"alpha": 0.0, "beta": 1.0, "emittance": 1e-6} for plane in "xyz"}
    block = {
        "solve": "single_pass",
        "path": "FM",
        "beam": {"kinetic_energy_mev": family.energy * 1e3, "twiss": twiss},
        "aperture_m": 0.03,
        "field_maps": {"cav": "cav.edz"},
    }
    return {"pyorbit": {**block, **extra}}


def _build(tmp_path: Path, family: Family, count: int = 1, **cavity):
    return build_lattice(_row(tmp_path, family, count, **cavity), _settings(family))


def _bunch(energy_gev: float, *particles):
    from orbit.core.bunch import Bunch

    bunch = Bunch()
    bunch.mass(MASS_GEV)
    bunch.charge(1.0)
    bunch.getSyncParticle().kinEnergy(energy_gev)
    for particle in particles:
        bunch.addParticle(*particle)
    return bunch


def _beta(energy_gev: float) -> float:
    gamma = 1 + energy_gev / MASS_GEV
    return math.sqrt(1 - 1 / gamma**2)


# --- the reference: the equation of motion, integrated here ---------------------------


def _direct_gain(family: Family, *, amp: float, phase: float, energy: float) -> float:
    """The energy in GeV a proton entering the map at *phase* (degrees) gains.

    Fourth-order Runge-Kutta in steps of a quarter of a map interval over the
    map as the builder reads it: linear between samples, with the integral of
    ``|Ez|`` equal to *amp* MV.
    """
    z, field = family.field()
    field = field * (amp * 1e-3 / np.trapezoid(np.abs(field), z))

    def slope(position: float, state: np.ndarray) -> np.ndarray:
        gain = float(np.interp(position, z, field)) * math.cos(state[1])
        return np.array([gain, 2 * math.pi * family.frequency / (_beta(state[0]) * C)])

    steps = 4 * MAP_INTERVALS
    step = family.length / steps
    state = np.array([energy, math.radians(phase)])
    for index in range(steps):
        position = index * step
        k1 = slope(position, state)
        k2 = slope(position + step / 2, state + step / 2 * k1)
        k3 = slope(position + step / 2, state + step / 2 * k2)
        k4 = slope(position + step, state + step * k3)
        state = state + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return float(state[0] - energy)


def _tracked_gain(lattice, family: Family) -> float:
    bunch = _bunch(family.energy)
    lattice.trackBunch(bunch)
    return bunch.getSyncParticle().kinEnergy() - family.energy


# --- the node -------------------------------------------------------------------------


def test_a_field_map_cavity_is_one_axis_field_node_as_long_as_its_map(tmp_path) -> None:
    from orbit.py_linac.lattice import AxisFieldRF_Gap, Drift

    family = FAMILIES["three-cell"]
    lattice = _build(tmp_path, family)
    node = lattice.getNodeForName("K1:F")
    assert isinstance(node, AxisFieldRF_Gap)
    assert [n.getName() for n in lattice.getNodes() if isinstance(n, AxisFieldRF_Gap)] == ["K1:F"]
    positions = lattice.getNodePositionsDict()
    assert positions[node] == pytest.approx((GAP_M, GAP_M + family.length))
    assert node.getZ_Min_Max() == pytest.approx((-family.length / 2, family.length / 2))
    assert lattice.getLength() == pytest.approx(family.length + 2 * GAP_M)
    drifts = [positions[n] for n in lattice.getNodes() if isinstance(n, Drift)]
    assert drifts == [
        pytest.approx((0.0, GAP_M)),
        pytest.approx((GAP_M + family.length, 2 * GAP_M + family.length)),
    ]
    # The node tracks in equal steps no longer than the builder's step.
    assert node.getnParts() == math.ceil(family.length / _FIELD_MAP_STEP_M - 1e-6)
    assert node.getZ_Step() <= _FIELD_MAP_STEP_M * (1 + 1e-6)


def test_the_cavity_holds_the_node_and_takes_its_phase_at_the_entrance(tmp_path) -> None:
    family = FAMILIES["six-cell"]
    lattice = _build(tmp_path, family)
    cavity = lattice.getRF_Cavity("K1")
    node = lattice.getNodeForName("K1:F")
    assert cavity.getRF_GapNodes() == [node]
    assert node.getRF_Cavity() is cavity and node.isFirstRFGap()
    assert cavity.getUsePhaseAtEntrance() is True
    assert cavity.getAmp() == pytest.approx(family.amp)
    assert cavity.getPhase() == pytest.approx(math.radians(family.phase))
    assert cavity.getFrequency() == pytest.approx(family.frequency)
    assert cavity.isDesignSetUp()


def test_a_field_map_carries_the_deck_aperture_at_its_entrance_and_exit(tmp_path) -> None:
    lattice = _build(tmp_path, FAMILIES["three-cell"])
    node = lattice.getNodeForName("K1:F")
    apertures = {child.getName(): child for child in node.getAllChildren()}
    assert set(apertures) == {"K1:F:AprtIn", "K1:F:AprtOut"}
    # Inside the deck's 20 mm the particle passes; outside it is lost, though
    # the settings' 30 mm would let it through.
    family = FAMILIES["three-cell"]
    bunch = _bunch(family.energy, (0.015, 0, 0, 0, 0, 0), (-0.025, 0, 0, 0, 0, 0))
    lattice.trackBunch(bunch)
    assert bunch.getSize() == 1 and bunch.x(0) > 0


@pytest.mark.parametrize("node_length", [0.8, 1.2], ids=["node-shorter", "node-longer"])
def test_the_drifts_beside_a_map_end_where_the_map_begins(tmp_path, node_length) -> None:
    from orbit.py_linac.lattice import Drift

    family = FAMILIES["three-cell"]  # a 1.0 m map on a node the deck states another length for
    _write_map(tmp_path, family)
    body = _cavity(1, family, GAP_M, node_length=node_length)
    lattice = build_lattice(_deck(tmp_path, body, node_length + 2 * GAP_M), _settings(family))
    node = lattice.getNodeForName("K1:F")
    centre = GAP_M + node_length / 2
    positions = lattice.getNodePositionsDict()
    assert positions[node] == pytest.approx((centre - 0.5, centre + 0.5))
    drifts = [positions[n] for n in lattice.getNodes() if isinstance(n, Drift)]
    assert drifts == [
        pytest.approx((0.0, centre - 0.5)),
        pytest.approx((centre + 0.5, node_length + 2 * GAP_M)),
    ]
    assert lattice.getLength() == pytest.approx(node_length + 2 * GAP_M)


@pytest.mark.parametrize("norm", [1.0, 250.0], ids=["norm-1", "norm-250"])
@pytest.mark.parametrize("factors", [(1.0, 1.0), (0.8, 1.5)], ids=["unit", "scaled"])
def test_the_axis_field_integrates_to_the_deck_amplitude(tmp_path, norm, factors) -> None:
    family = FAMILIES["five-cell"]
    _write_map(tmp_path, family, norm=norm)
    body = _cavity(1, family, GAP_M, factors=factors)
    lattice = build_lattice(_deck(tmp_path, body, family.length + 2 * GAP_M), _settings(family))
    node = lattice.getNodeForName("K1:F")
    z = np.linspace(-family.length / 2, family.length / 2, MAP_INTERVALS + 1)
    field = np.array([node.getEzFiled(float(position)) for position in z])
    # rfcavity@amp, times the deck's two amplitude factors, is the integral of
    # |Ez| in MV whatever the map's own norm; the field keeps the map's signs.
    expected = family.amp * factors[0] * factors[1] * 1e6
    assert np.trapezoid(np.abs(field), z) == pytest.approx(expected, rel=1e-9)
    assert abs(np.trapezoid(field, z)) < 0.5 * expected
    _, stated = family.field()
    assert np.array_equal(np.sign(np.round(field, 3)), np.sign(np.round(stated, 9)))


# --- the energy gain ------------------------------------------------------------------


@families
@pytest.mark.parametrize("shift", [0.0, 35.0, -50.0], ids=["design", "later", "earlier"])
def test_a_cavity_gains_the_integral_of_its_field_along_the_trajectory(
    tmp_path, family, shift
) -> None:
    family = Family(**{**family.__dict__, "phase": family.phase + shift})
    gain = _tracked_gain(_build(tmp_path, family), family)
    direct = _direct_gain(family, amp=family.amp, phase=family.phase, energy=family.energy)
    assert abs(direct) > 1e-3  # over 1 MeV: the comparison is of a real gain
    assert gain == pytest.approx(direct, rel=1e-3)


@families
def test_the_design_family_accelerates(tmp_path, family) -> None:
    assert _tracked_gain(_build(tmp_path, family), family) > 1e-3


@families
def test_a_written_amplitude_and_phase_act_as_the_deck_ones_would(tmp_path, family) -> None:
    lattice = _build(tmp_path, family)
    before = _tracked_gain(lattice, family)
    cavity = lattice.getRF_Cavity("K1")
    amp, phase = 0.7 * family.amp, family.phase + 25.0
    cavity.setAmp(amp)
    cavity.setPhase(math.radians(phase))
    gain = _tracked_gain(lattice, family)
    direct = _direct_gain(family, amp=amp, phase=phase, energy=family.energy)
    assert gain == pytest.approx(direct, rel=1e-3)
    assert gain != pytest.approx(before, rel=1e-2)


@families
def test_the_second_cavity_of_a_row_gains_as_one_entered_at_the_first_ones_exit(
    tmp_path, family
) -> None:
    # Each cavity's phase is its own entrance phase, whatever the drift from
    # the cavity before: the second gains what a lone cavity gains from the
    # energy the first leaves.
    first = _direct_gain(family, amp=family.amp, phase=family.phase, energy=family.energy)
    second = _direct_gain(family, amp=family.amp, phase=family.phase, energy=family.energy + first)
    gain = _tracked_gain(_build(tmp_path, family, count=2), family)
    assert gain == pytest.approx(first + second, rel=1e-3)


# --- area and emittance ---------------------------------------------------------------


def _longitudinal_emittance(bunch) -> float:
    """The rms emittance in (z, dE) over beta: the invariant of an accelerating linac."""
    count = bunch.getSize()
    z = np.array([bunch.z(i) for i in range(count)])
    energy = np.array([bunch.dE(i) for i in range(count)])
    covariance = np.cov(z, energy, bias=True)
    return math.sqrt(np.linalg.det(covariance)) / bunch.getSyncParticle().beta()


def _gaussian_bunch(family: Family, phase_degrees: float, sigma_energy: float, count: int = 2000):
    rng = np.random.default_rng(20)
    sigma_z = (
        math.radians(phase_degrees) * _beta(family.energy) * C / (2 * math.pi * family.frequency)
    )
    z = rng.normal(0.0, sigma_z, count)
    energy = rng.normal(0.0, sigma_energy, count)
    return _bunch(
        family.energy, *((0.0, 0.0, 0.0, 0.0, a, b) for a, b in zip(z, energy, strict=True))
    )


def _track_row(lattice, bunch) -> list[tuple[float, float]]:
    """The synchronous energy and the bunch's emittance over beta after every cavity."""
    from orbit.lattice import AccActionsContainer

    rows = []

    def after(params) -> None:
        if params["node"].getName().endswith(":F"):
            energy = params["bunch"].getSyncParticle().kinEnergy()
            rows.append((energy, _longitudinal_emittance(params["bunch"])))

    actions = AccActionsContainer("after every cavity")
    actions.addAction(after, AccActionsContainer.EXIT)
    lattice.trackBunch(bunch, actionContainer=actions)
    return rows


@families
def test_a_bunch_keeps_its_longitudinal_emittance_through_a_row_of_cavities(
    tmp_path, family
) -> None:
    cavities = 4
    lattice = _build(tmp_path, family, count=cavities)
    # 0.001 degrees rms of RF phase and 0.1 keV rms, on axis: far inside the
    # bucket, where a cavity acts on (z, dE) as a linear map.
    bunch = _gaussian_bunch(family, 0.001, 1e-7)
    start = _longitudinal_emittance(bunch)
    rows = _track_row(lattice, bunch)
    assert len(rows) == cavities and bunch.getSize() == 2000
    assert rows[-1][0] > family.energy + 4e-3  # the row accelerates by over 4 MeV

    # A linear map of unit determinant in (z / beta, dE) leaves the rms
    # emittance over beta exactly as it was, whatever the sample. What remains
    # is the curvature of cos over the bunch, which moves the rms emittance
    # through the sample's z^2-dE correlation: by under 1e-5 over the row at
    # this phase spread. The bound is ten times that. The emittance is
    # compared as a ratio to its start: the emittance itself is far below any
    # absolute tolerance.
    for index, (_, emittance) in enumerate(rows):
        assert emittance / start == pytest.approx(1.0, rel=1e-4), f"after cavity K{index + 1}"

    # What remains is the bunch's and not the map's: a phase spread twenty
    # times as wide, at the same energy spread, moves the emittance over ten
    # times as far.
    wide = _gaussian_bunch(family, 0.02, 1e-7)
    wide_start = _longitudinal_emittance(wide)
    wide_rows = _track_row(lattice, wide)
    narrow_worst = max(abs(emittance / start - 1) for _, emittance in rows)
    wide_worst = max(abs(emittance / wide_start - 1) for _, emittance in wide_rows)
    assert wide_worst > 10 * narrow_worst


@families
@pytest.mark.parametrize("shift", [0.0, 60.0], ids=["design", "later"])
def test_one_cavity_maps_z_and_de_with_determinant_beta_out_over_beta_in(
    tmp_path, family, shift
) -> None:
    family = Family(**{**family.__dict__, "phase": family.phase + shift})
    lattice = _build(tmp_path, family)
    step_z, step_energy = 1e-7, 1e-9
    bunch = _bunch(
        family.energy,
        (0.0, 0.0, 0.0, 0.0, step_z, 0.0),
        (0.0, 0.0, 0.0, 0.0, -step_z, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, step_energy),
        (0.0, 0.0, 0.0, 0.0, 0.0, -step_energy),
    )
    lattice.trackBunch(bunch)
    beta_in, beta_out = _beta(family.energy), bunch.getSyncParticle().beta()
    assert beta_out != pytest.approx(beta_in, rel=1e-4)  # the cavity changed the energy
    dz = [(bunch.z(0) - bunch.z(1)) / 2, (bunch.z(2) - bunch.z(3)) / 2]
    de = [(bunch.dE(0) - bunch.dE(1)) / 2, (bunch.dE(2) - bunch.dE(3)) / 2]
    determinant = (dz[0] * de[1] - dz[1] * de[0]) / (step_z * step_energy)
    # Area in (z / beta, dE) is preserved through the drifts and the map.
    assert determinant == pytest.approx(beta_out / beta_in, rel=1e-6)
    assert de[0] != 0.0  # the cavity kicks the energy of a particle off the synchronous phase


# --- the transverse map ----------------------------------------------------------------


def _direct_transverse(family: Family) -> tuple[np.ndarray, float]:
    """The map of ``(x, x')`` through the family's cavity, and its energy gain in GeV.

    Fourth-order Runge-Kutta over the map as the builder reads it, carrying
    the energy, the phase and the two solutions that start as ``(1, 0)`` and
    ``(0, 1)``, between ``GAP_M`` of drift on either side.
    """
    z, field = family.field()
    field = field * (family.amp * 1e-3 / np.trapezoid(np.abs(field), z))
    slope_of_field = np.diff(field) / np.diff(z)
    omega = 2 * math.pi * family.frequency

    def slope(position: float, state: np.ndarray) -> np.ndarray:
        energy, phase = state[0], state[1]
        beta = _beta(energy)
        momentum = beta * (1 + energy / MASS_GEV)
        here = float(np.interp(position, z, field))
        interval = min(int(position / family.length * MAP_INTERVALS), MAP_INTERVALS - 1)
        force = -slope_of_field[interval] * math.cos(phase)
        force += beta * omega / C * here * math.sin(phase)
        force /= 2 * MASS_GEV * beta
        return np.array(
            [
                here * math.cos(phase),
                omega / (beta * C),
                state[3] / momentum,
                force * state[2],
                state[5] / momentum,
                force * state[4],
            ]
        )

    momentum_in = _beta(family.energy) * (1 + family.energy / MASS_GEV)
    state = np.array([family.energy, math.radians(family.phase), 1.0, 0.0, 0.0, momentum_in])
    # Whole steps per map interval, so no step straddles a kink of the field.
    per_interval = 8
    nudge = 1e-12
    step = family.length / (MAP_INTERVALS * per_interval)
    for index in range(MAP_INTERVALS * per_interval):
        # Evaluate inside the interval the step lies in: its slope is one number.
        start = index * step
        k1 = slope(start + nudge, state)
        k2 = slope(start + step / 2, state + step / 2 * k1)
        k3 = slope(start + step / 2, state + step / 2 * k2)
        k4 = slope(start + step - nudge, state + step * k3)
        state = state + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    momentum_out = _beta(state[0]) * (1 + state[0] / MASS_GEV)
    cavity = np.array([[state[2], state[4]], [state[3] / momentum_out, state[5] / momentum_out]])
    drift = np.array([[1.0, GAP_M], [0.0, 1.0]])
    return drift @ cavity @ drift, float(state[0] - family.energy)


def _tracked_transverse(lattice, family: Family) -> tuple[np.ndarray, np.ndarray, float]:
    """The lattice's maps of ``(x, x')`` and ``(y, y')``, and ``p_in / p_out``."""
    step = 1e-6
    bunch = _bunch(
        family.energy,
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (step, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, step, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, step, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, step, 0.0, 0.0),
    )
    momentum_in = bunch.getSyncParticle().momentum()
    lattice.trackBunch(bunch)
    assert bunch.getSize() == 5

    def plane(position, angle, first: int) -> np.ndarray:
        return (
            np.array(
                [
                    [position(first) - position(0), position(first + 1) - position(0)],
                    [angle(first) - angle(0), angle(first + 1) - angle(0)],
                ]
            )
            / step
        )

    ratio = momentum_in / bunch.getSyncParticle().momentum()
    return plane(bunch.x, bunch.xp, 1), plane(bunch.y, bunch.yp, 3), ratio


@families
@pytest.mark.parametrize("shift", [0.0, 60.0], ids=["design", "later"])
def test_one_cavity_maps_x_and_y_as_the_equation_of_motion_does(tmp_path, family, shift) -> None:
    family = Family(**{**family.__dict__, "phase": family.phase + shift})
    lattice = _build(tmp_path, family)
    in_x, in_y, ratio = _tracked_transverse(lattice, family)
    direct, gain = _direct_transverse(family)

    # An axis field acts alike in both planes, and the map of (x, x') has the
    # determinant adiabatic damping states: the momentum in over the momentum out.
    assert in_y == pytest.approx(in_x, rel=1e-12, abs=1e-12)
    assert abs(ratio - 1) > 1e-3  # the cavity changed the momentum
    assert np.linalg.det(in_x) == pytest.approx(ratio, rel=1e-9)
    assert np.linalg.det(direct) == pytest.approx(ratio, rel=1e-5)

    # Every element of the map is the integrated one: the cavity's net
    # (de)focusing and the damping of x as well as x' while the energy rises
    # inside the map. A map that damps x' alone at each step misses the two
    # diagonal elements by half the relative momentum gain, parts in a
    # thousand here; the bound is a tenth of that.
    assert abs(gain) > 1e-3
    assert in_x == pytest.approx(direct, abs=TRANSVERSE_TOLERANCE)
    assert abs(1 - ratio) / 2 > 10 * TRANSVERSE_TOLERANCE


def test_the_other_linac_tracker_maps_x_and_y_alike(tmp_path) -> None:
    family = FAMILIES["three-cell"]
    lattice = _build(tmp_path, family)
    fast, _, _ = _tracked_transverse(lattice, family)
    lattice.setLinacTracker(False)
    slow, _, _ = _tracked_transverse(lattice, family)
    lattice.setLinacTracker(True)
    assert slow == pytest.approx(fast, abs=1e-9)


# --- thin elements inside, and refusals -----------------------------------------------


def test_a_monitor_inside_a_field_map_is_its_child(tmp_path) -> None:
    family = FAMILIES["three-cell"]
    _write_map(tmp_path, family)
    monitor = """
            <node id="M1" len="0.0" pos="0.5" type="BPM">
                <attributes><bpm frequency="3.5E8" /></attributes>
            </node>"""
    body = _cavity(1, family, GAP_M, inner=monitor)
    lattice = build_lattice(_deck(tmp_path, body, family.length + 2 * GAP_M), _settings(family))
    node = lattice.getNodeForName("K1:F")
    assert "M1" in [child.getName() for child in node.getAllChildren()]
    assert "M1" not in [n.getName() for n in lattice.getNodes()]
    direct = _direct_gain(family, amp=family.amp, phase=family.phase, energy=family.energy)
    assert _tracked_gain(lattice, family) == pytest.approx(direct, rel=1e-3)


def _refused(deck: Path, family: Family) -> FacilityBuildError:
    with pytest.raises(FacilityBuildError) as caught:
        build_lattice(deck, _settings(family))
    assert caught.value.kind == "engine-invalid"
    return caught.value


def test_a_map_that_reaches_into_a_magnet_is_refused_as_an_overlap(tmp_path) -> None:
    family = FAMILIES["three-cell"]  # 1.0 m of map on a 0.6 m node, a quadrupole 0.1 m after it
    _write_map(tmp_path, family)
    quadrupole = """
        <node id="Q1" len="0.1" pos="1.25" type="Q">
            <attributes><magnet dfltMagFld="5.0" len="0.1" /></attributes>
        </node>"""
    body = _cavity(1, family, GAP_M, node_length=0.6) + quadrupole
    error = _refused(_deck(tmp_path, body, 2.0), family)
    assert "Q1" in str(error) and "inside element K1:F" in str(error)


def test_a_map_that_reaches_past_its_sequence_is_refused(tmp_path) -> None:
    family = FAMILIES["three-cell"]
    _write_map(tmp_path, family)
    body = _cavity(1, family, 0.1, node_length=0.6)  # the map begins 0.1 m before the sequence
    error = _refused(_deck(tmp_path, body, 2.0), family)
    assert "K1:F" in str(error) and "before its sequence FM starts" in str(error)


def test_a_second_field_map_in_one_cavity_is_refused(tmp_path) -> None:
    family = FAMILIES["three-cell"]
    _write_map(tmp_path, family)
    second = """
            <node id="K1:G" len="0.0" pos="0.9" type="RFM">
                <attributes><fieldmap fieldMapFile="cav" /></attributes>
            </node>"""
    body = _cavity(1, family, GAP_M, inner=second)
    error = _refused(_deck(tmp_path, body, family.length + 2 * GAP_M), family)
    assert "K1:G" in str(error) and "second field map of cavity K1" in str(error)


def test_a_thin_gap_inside_a_field_map_is_refused(tmp_path) -> None:
    family = FAMILIES["three-cell"]
    _write_map(tmp_path, family)
    other = """
        <sequence id="CV" len="0.0" pos="0.8" type="RF">
            <attributes><rfcavity amp="1" ampFactor="1" freq="350" phase="0" /></attributes>
            <node id="GT" len="0.0" pos="0.0" type="RG">
                <attributes><rfgap ampFactor="1" length="0.03" phaseFactor="0" /></attributes>
            </node>
        </sequence>"""
    body = _cavity(1, family, GAP_M) + other
    error = _refused(_deck(tmp_path, body, family.length + 2 * GAP_M), family)
    assert "GT" in str(error) and "inside field map K1:F" in str(error)


def test_a_map_with_no_field_is_refused_naming_the_file(tmp_path) -> None:
    family = FAMILIES["three-cell"]
    deck = _row(tmp_path, family)
    (tmp_path / "cav.edz").write_text("1 0.6\n1\n0\n0\n", encoding="utf-8")
    error = _refused(deck, family)
    assert "cav.edz" in str(error) and "integrates to zero" in str(error)
