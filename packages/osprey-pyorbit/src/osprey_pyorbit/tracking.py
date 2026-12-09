"""Track a bunch along a built lattice and record what the beam does.

A :class:`Tracker` takes the lattice :func:`~osprey_pyorbit.lattice.build_lattice`
returns, generates the initial bunch from the settings, and tracks it once.
PyORBIT3 is imported inside the tracker only: the module itself imports
without it.

The bunch. ``Prepared.particles`` macro-particles drawn with a generator
seeded by ``Prepared.seed``, so the same settings always track the same bunch;
each coordinate is shifted so the drawn bunch is centred on the reference
particle. The tracker's ``distribution`` names the normalised coordinates
``n1, n2`` of each plane, every one of unit rms and uncorrelated:
``gaussian`` draws them from independent normal distributions, ``waterbag``
uniformly from the 6D ball of radius ``sqrt(8)`` -- the bunch whose space
charge is closest to that of the uniform beam of the same rms an envelope
code tracks. Per plane with Twiss ``alpha``, ``beta`` and rms emittance
``eps``: ``u = sqrt(beta eps) n1`` and ``u' = sqrt(eps / beta) (n2 - alpha n1)``. The transverse planes are
``(x, x')`` and ``(y, y')`` in m and rad. The ``z`` Twiss is stated in the
longitudinal ``(z, z')`` plane with ``z' = (dp/p) / gamma^2``; PyORBIT3 tracks
``(z, dE)`` with ``dE`` in GeV, so its beta is divided and its emittance
multiplied by ``gamma^3 beta^2 m`` (``m`` the rest energy in GeV). Each
macro-particle carries ``current / (f e N)`` charges, with ``f`` the bunch
frequency: the first cavity's on the lattice, else the first BPM's.

Space charge. ``off`` adds nothing; ``ellipse`` and ``fft3d`` add PyORBIT3's
uniform-ellipse or 3D-grid space-charge nodes to the lattice once, when the
tracker is made. A lattice carries one tracker.

Records. At the exit of every top-level lattice node -- every deck element
the lattice holds at its top level, and every drift between them -- an
:class:`Exit` holds deck s, the kinetic energy in MeV, the rms sizes in m and
the number of particles left. At the exit of every BPM, wherever it lies, a
:class:`BpmReading` holds the beam centroid in m and the arrival phase in
degrees, ``360 f t_sync`` plus the centroid's offset ``-360 f z / (c beta)``,
with ``f`` the BPM's frequency, both wrapped to (-180, 180] and as it is before
the wrap, so two BPMs at one frequency give the whole phase advance between
them.

Re-tracking. Indexes are top-level lattice node indexes, the ones
``trackBunch`` takes. The tracker keeps a copy of the bunch at the entrance
of the first node and of every node a write can change -- a quadrupole, a
corrector or a magnet holding one, and a cavity's first gap.
:meth:`Tracker.retrack` resumes from the nearest copy at or before the index
it is given, so every record upstream of that copy stays exactly what it was,
and replaces the records from there on. The design bunch is never tracked
again: a write is a deviation from the design.

A beam that loses every particle, whose energy is no longer a positive
number, or that PyORBIT3 stops tracking raises
:class:`~osprey_pyorbit.engine.BeamSolveError`; the tracker's records are then
those of the last track that succeeded.
"""

from __future__ import annotations

import contextlib
import io
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from osprey_facility.errors import FacilityBuildError
from osprey_pyorbit.engine import ENGINE, BeamSolveError, Prepared
from osprey_pyorbit.lattice import _orbit_message

__all__ = [
    "BpmReading",
    "Exit",
    "Tracker",
]

#: The speed of light in m/s, and the elementary charge in C.
_C = 299_792_458.0
_E = 1.602176634e-19

#: The shortest distance in m between two space-charge kicks.
_SC_STEP_M = 0.01

#: The grid of the ``fft3d`` space-charge calculation, in x, y and z.
_SC_GRID: tuple[int, int, int] = (64, 64, 64)

#: The number of nested uniform ellipses of the ``ellipse`` calculation.
_SC_ELLIPSES = 1

#: The distributions a tracker may draw its bunch from; the first is the default.
_DISTRIBUTIONS: tuple[str, ...] = ("gaussian", "waterbag")


@dataclass(frozen=True)
class Exit:
    """The beam at the exit of one top-level lattice node.

    Attributes:
        index: The node's index in the lattice.
        name: The node's name: a deck id, or a drift's lattice name.
        s: The deck s of the node's exit in m.
        energy_mev: The reference particle's kinetic energy in MeV.
        size_x: The rms horizontal size in m.
        size_y: The rms vertical size in m.
        size_z: The rms longitudinal size in m.
        particles: The number of macro-particles left.
    """

    index: int
    name: str
    s: float
    energy_mev: float
    size_x: float
    size_y: float
    size_z: float
    particles: int


@dataclass(frozen=True)
class BpmReading:
    """What one BPM reads.

    Attributes:
        index: The lattice index of the top-level node holding the BPM.
        s: The BPM's deck s in m.
        x: The horizontal centroid in m.
        y: The vertical centroid in m.
        phase_deg: The arrival phase in degrees, in (-180, 180].
        phase_unwrapped_deg: The same arrival phase before the wrap: ``360 f``
            times the time of flight from the track's start, plus the
            centroid's offset.
    """

    index: int
    s: float
    x: float
    y: float
    phase_deg: float
    phase_unwrapped_deg: float


@dataclass(frozen=True)
class _Checkpoint:
    """The bunch at the entrance of one top-level node."""

    bunch: Any
    path_length: float


class Tracker:
    """A bunch tracked along a lattice, re-trackable from any writable node.

    Args:
        lattice: The lattice :func:`~osprey_pyorbit.lattice.build_lattice` built,
            its design bunch tracked.
        fidelity: The model's settings: the initial beam, the particle count,
            current, space charge and seed, and ``s_start`` to place records
            on deck s.
        bpms: Each BPM's deck id and its frequency in Hz; a node named by
            none of them records no reading.
        distribution: The distribution of the bunch, ``"gaussian"`` or
            ``"waterbag"``.

    Raises:
        ValueError: when *distribution* is neither of those.
        BeamSolveError: when the first track loses every particle or the
            energy collapses.
        FacilityBuildError: ``engine-invalid`` when the beam carries a current
            and the lattice has neither a cavity nor a BPM to give the bunch
            frequency.
    """

    def __init__(
        self,
        lattice: Any,
        fidelity: Prepared,
        bpms: Mapping[str, float] | None = None,
        *,
        distribution: str = _DISTRIBUTIONS[0],
    ) -> None:
        if distribution not in _DISTRIBUTIONS:
            raise ValueError(
                f"distribution is {distribution!r}; name one of {', '.join(_DISTRIBUTIONS)}"
            )
        from orbit.core.bunch import Bunch, BunchTwissAnalysis
        from orbit.lattice import AccActionsContainer
        from orbit.py_linac.lattice import BaseRF_Gap, DCorrectorH, DCorrectorV, Quad

        self._Bunch = Bunch
        self._BunchTwissAnalysis = BunchTwissAnalysis
        self._AccActionsContainer = AccActionsContainer
        self.lattice = lattice
        self.beam = fidelity.beam
        self.fidelity = fidelity
        self.distribution = distribution
        self._bpm_frequencies: Mapping[str, float] = MappingProxyType(dict(bpms or {}))
        self._space_charge(lattice)
        self._nodes: tuple[Any, ...] = tuple(lattice.getNodes())
        self._holders = self._index_names(self._nodes)
        self._top: dict[int, int] = {id(node): index for index, node in enumerate(self._nodes)}
        writable = (Quad, DCorrectorH, DCorrectorV)
        self._sites: frozenset[int] = frozenset(
            index
            for index, node in enumerate(self._nodes)
            if index == 0
            or isinstance(node, writable)
            or any(isinstance(child, writable) for child in _descendants(node))
            or (isinstance(node, BaseRF_Gap) and _first_gap(node))
        )
        self._exits: tuple[Exit, ...] = ()
        self._bpms: Mapping[str, BpmReading] = MappingProxyType({})
        self._checkpoints: dict[int, _Checkpoint] = {0: _Checkpoint(self._initial_bunch(), 0.0)}
        self.retrack(0)

    # -- what the tracker exposes ---------------------------------------------------

    @property
    def exits(self) -> tuple[Exit, ...]:
        """The beam at the exit of every top-level node, in lattice order."""
        return self._exits

    @property
    def bpms(self) -> Mapping[str, BpmReading]:
        """Each BPM's reading, by deck id."""
        return self._bpms

    @property
    def checkpoints(self) -> tuple[int, ...]:
        """The node indexes at whose entrance the tracker keeps the bunch."""
        return tuple(sorted(self._checkpoints))

    def index_of(self, element: str) -> int:
        """The lattice index a write to *element* re-tracks from.

        Args:
            element: A deck node id, or a cavity id.

        Returns:
            The index of the top-level node that is or holds the node; for a
            cavity, that of its first gap.

        Raises:
            KeyError: when the lattice holds no node or cavity of that name.
        """
        if element in self._holders:
            return self._holders[element]
        cavity = self.lattice.getRF_Cavity(element)
        if cavity is not None and cavity.getRF_GapNodes():
            return self._holders[cavity.getRF_GapNodes()[0].getName()]
        raise KeyError(f"the lattice holds no node or cavity named {element!r}")

    def retrack(self, from_index: int) -> None:
        """Track again from the nearest checkpoint at or before *from_index*.

        Every record upstream of that checkpoint is kept as it is; the
        records from it on are replaced once the track succeeds.

        Args:
            from_index: A top-level lattice node index.

        Raises:
            BeamSolveError: when the track loses every particle or the energy
                collapses; the records stay those of the last successful track.
        """
        start = max(index for index in self._checkpoints if index <= max(from_index, 0))
        checkpoint = self._checkpoints[start]
        bunch = self._Bunch()
        checkpoint.bunch.copyBunchTo(bunch)
        exits: list[Exit] = []
        bpms: dict[str, BpmReading] = {}
        checkpoints: dict[int, _Checkpoint] = {}
        self._track(bunch, start, checkpoint.path_length, exits, bpms, checkpoints)
        self._exits = tuple(e for e in self._exits if e.index < start) + tuple(exits)
        kept = {name: r for name, r in self._bpms.items() if r.index < start}
        self._bpms = MappingProxyType({**kept, **bpms})
        self._checkpoints = {
            **{i: c for i, c in self._checkpoints.items() if i < start},
            **checkpoints,
        }

    # -- tracking -------------------------------------------------------------------

    def _track(
        self,
        bunch: Any,
        start: int,
        path_length: float,
        exits: list[Exit],
        bpms: dict[str, BpmReading],
        checkpoints: dict[int, _Checkpoint],
    ) -> None:
        lattice = self.lattice
        s_start = self.fidelity.s_start
        failure: list[str] = []
        analysis = self._BunchTwissAnalysis()

        def entrance(params: dict[str, Any]) -> None:
            if params["parentNode"] is not lattice:
                return
            index = self._index(params["node"])
            if index in self._sites:
                copy = self._Bunch()
                params["bunch"].copyBunchTo(copy)
                checkpoints[index] = _Checkpoint(copy, params["path_length"])

        def exit_(params: dict[str, Any]) -> None:
            node, beam = params["node"], params["bunch"]
            name = node.getName()
            s = params["path_length"] + s_start
            top = params["parentNode"] is lattice
            if not top and name not in self._bpm_frequencies:
                return
            sync = beam.getSyncParticle()
            count = beam.getSize()
            energy = sync.kinEnergy()
            analysis.analyzeBunch(beam)
            if name in self._bpm_frequencies and count > 0:
                frequency = self._bpm_frequencies[name]
                centroid_z = analysis.getAverage(4)
                phase = 360.0 * frequency * sync.time() - (
                    360.0 * frequency * centroid_z / (_C * sync.beta())
                )
                bpms[name] = BpmReading(
                    self._holders[name],
                    s,
                    analysis.getAverage(0),
                    analysis.getAverage(2),
                    _wrap(phase),
                    phase,
                )
            if not top:
                return
            exits.append(
                Exit(
                    self._index(node),
                    name,
                    s,
                    energy * 1e3,
                    _rms(analysis, 0),
                    _rms(analysis, 2),
                    _rms(analysis, 4),
                    count,
                )
            )
            if count == 0:
                failure.append(f"every particle was lost by {name} at s = {s:.6g} m")
            elif not (math.isfinite(energy) and energy > 0.0):
                failure.append(f"the beam energy collapsed at {name}, s = {s:.6g} m")
            if failure:
                params["stop tracking"] = True

        actions = self._AccActionsContainer("osprey-pyorbit tracking")
        actions.addAction(entrance, self._AccActionsContainer.ENTRANCE)
        actions.addAction(exit_, self._AccActionsContainer.EXIT)
        with _solve_guard(failure):
            lattice.trackBunch(
                bunch,
                paramsDict={"path_length": path_length},
                actionContainer=actions,
                index_start=start,
            )
        if failure:
            raise BeamSolveError(f"the beam has no solve: {failure[0]}")

    def _index(self, node: Any) -> int:
        return self._top[id(node)]

    # -- the bunch ------------------------------------------------------------------

    def _initial_bunch(self) -> Any:
        beam, fidelity = self.beam, self.fidelity
        mass = beam.mass_mev * 1e-3
        energy = beam.kinetic_energy_mev * 1e-3
        gamma = 1.0 + energy / mass
        beta = math.sqrt(1.0 - 1.0 / gamma**2)
        longitudinal = gamma**3 * beta**2 * mass
        n = fidelity.particles
        normalised = iter(_normalised(self.distribution, n, fidelity.seed))
        columns: list[np.ndarray] = []
        for plane in ("x", "y", "z"):
            twiss = beam.twiss[plane]
            b, eps = twiss.beta, twiss.emittance
            if plane == "z":
                b, eps = b / longitudinal, eps * longitudinal
            n1, n2 = next(normalised), next(normalised)
            u = math.sqrt(b * eps) * n1
            up = math.sqrt(eps / b) * (n2 - twiss.alpha * n1)
            columns.extend((u - u.mean(), up - up.mean()))
        bunch = self._Bunch()
        bunch.mass(mass)
        bunch.charge(beam.charge)
        bunch.getSyncParticle().kinEnergy(energy)
        bunch.getSyncParticle().time(0.0)
        for x, xp, y, yp, z, de in zip(*(c.tolist() for c in columns), strict=True):
            bunch.addParticle(x, xp, y, yp, z, de)
        if fidelity.current_ma > 0.0:
            charges = fidelity.current_ma * 1e-3 / self._bunch_frequency() / _E
            bunch.macroSize(charges / n)
        return bunch

    def _bunch_frequency(self) -> float:
        cavities = self.lattice.getRF_Cavities()
        if cavities:
            return float(cavities[0].getFrequency())
        if self._bpm_frequencies:
            return float(next(iter(self._bpm_frequencies.values())))
        raise FacilityBuildError(
            "engine-invalid",
            self.lattice.getName(),
            [],
            "set current_ma to 0, or track a path that holds a cavity or a BPM",
            record_kind="path",
            detail=(
                "the beam carries a current but the path has no cavity or BPM to give"
                " the bunch frequency"
            ),
        )

    # -- space charge ---------------------------------------------------------------

    def _space_charge(self, lattice: Any) -> None:
        mode = self.fidelity.space_charge
        if mode == "off":
            return
        from orbit.core.spacecharge import SpaceChargeCalc3D, SpaceChargeCalcUnifEllipse
        from orbit.space_charge.sc3d import setSC3DAccNodes, setUniformEllipsesSCAccNodes

        with contextlib.redirect_stdout(io.StringIO()):
            if mode == "fft3d":
                setSC3DAccNodes(lattice, _SC_STEP_M, SpaceChargeCalc3D(*_SC_GRID))
            elif mode == "ellipse":
                setUniformEllipsesSCAccNodes(
                    lattice, _SC_STEP_M, SpaceChargeCalcUnifEllipse(_SC_ELLIPSES)
                )
            else:
                raise FacilityBuildError(
                    "engine-invalid",
                    ENGINE,
                    [],
                    "set space_charge to off, ellipse or fft3d",
                    record_kind="engine",
                    detail=f"space_charge {mode!r} is not a calculation the tracker makes",
                )

    # -- names ----------------------------------------------------------------------

    @staticmethod
    def _index_names(nodes: tuple[Any, ...]) -> dict[str, int]:
        holders: dict[str, int] = {}
        for index, node in enumerate(nodes):
            holders.setdefault(node.getName(), index)
            for child in _descendants(node):
                holders.setdefault(child.getName(), index)
        return holders


def _normalised(distribution: str, n: int, seed: int) -> tuple[np.ndarray, ...]:
    """Six columns of *n* uncorrelated coordinates of unit rms, ``n1, n2`` per plane."""
    rng = np.random.default_rng(seed)
    if distribution == "waterbag":
        points = rng.standard_normal((n, 6))
        points /= np.linalg.norm(points, axis=1)[:, None]
        # uniform in the 6D ball of radius R has rms R / sqrt(6 + 2) per coordinate
        points *= (rng.random(n) ** (1.0 / 6.0) * math.sqrt(8.0))[:, None]
        return tuple(points.T)
    return tuple(rng.standard_normal(n) for _ in range(6))


def _descendants(node: Any) -> Iterator[Any]:
    for child in node.getAllChildren():
        yield child
        yield from _descendants(child)


def _first_gap(gap: Any) -> bool:
    cavity = gap.getRF_Cavity()
    return cavity is not None and cavity.getRF_GapNodes()[0] is gap


def _rms(analysis: Any, coordinate: int) -> float:
    return math.sqrt(max(analysis.getCorrelation(coordinate, coordinate), 0.0))


def _wrap(phase: float) -> float:
    wrapped = math.remainder(phase, 360.0)
    return 180.0 if wrapped == -180.0 else wrapped


@contextlib.contextmanager
def _solve_guard(failure: list[str]) -> Iterator[None]:
    """Turn PyORBIT3 ending the process mid-track into a failed solve."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            yield
    except SystemExit:
        failure.append(f"PyORBIT3 stopped tracking: {_orbit_message(out.getvalue())}")
