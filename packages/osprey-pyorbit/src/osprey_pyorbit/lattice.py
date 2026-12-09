"""Build a PyORBIT3 linac lattice from one deck path.

:func:`build_lattice` turns the elements of a resolved deck path into a
``LinacAccLattice``: one PyORBIT ``Sequence`` per deck sequence on the path,
drifts filling every stretch no element covers, and every node named by the
deck id it models, so a caller finds a node with ``getNodeForName(id)`` and a
cavity with the sequence's ``getRF_Cavity(id)``. PyORBIT3 is imported inside
the builder only: the module itself imports without it.

Positions. The lattice starts at the path's start: lattice s plus
``Prepared.s_start`` is deck s.

Elements.

* A quadrupole is a ``Quad`` with ``dB/dr`` the deck field in T/m, split in two
  parts.
* A bend is a ``Bend`` with ``theta``, ``ea1`` and ``ea2`` from the deck's
  ``bendAngle``, ``dipoleEntrRotAngle`` and ``dipoleExitRotAngle`` (degrees);
  a vertical bend is the horizontal one turned by +90 degrees about the beam
  axis, and a bend through no angle is a drift.
* A corrector is a ``DCorrectorH`` or ``DCorrectorV`` of length 0 at its centre,
  with ``B`` the deck field in T and ``effLength`` the deck's ``steerer@len``
  (else ``magnet@len``).
* A BPM, a marker, and any zero-length element no engine models is a
  ``MarkerLinacNode``.
* A thin element whose centre lies inside a quadrupole, a bend or a field map
  is a child of it and acts at the end of the part that holds its centre --
  for an element centred in a magnet, at the magnet's centre. An RF gap never
  lies inside a magnet or a field map.

RF. Every cavity on the path is an ``RF_Cavity`` with the deck's frequency,
its phase (crest at 0) and its amplitude ``rfcavity@amp`` as the cavity
amplitude, so writing a cavity amplitude on the deck's scale is
``RF_Cavity.setAmp``. Each gap is a thin ``BaseRF_Gap`` with, per unit cavity
amplitude, ``E0TL = 1e-3 * ampFactor(cavity) * ampFactor(gap) * rfgap@length``
GeV, ``E0L = E0TL / T_s``, and ``mode = phaseFactor / 180``. Its T polynomial
is a function of ``kappa = 2 pi f / (c beta)``; the deck's inverse expansion
``[beta_s, T_s, kT_s, k2T_s, ...]`` is a polynomial in
``u = beta_s / beta - 1 = kappa / kappa_s - 1``, so ``T(kappa)`` is exact,
``Tp`` is its derivative in kappa, and ``S = Sp = 0`` (symmetric gaps). A
gap with no coefficients has ``T = 1``.

The gap map. The synchronous particle follows the transit-time-factor model:
at RF phase ``phi`` it gains ``q E0L T(kappa_gap) cos(phi)``, with
``kappa_gap`` taken at the mid-gap energy, and its arrival time moves by the
model's phase correction ``q E0L kappa_gap Tp(kappa_gap) sin(phi) /
(m beta^2 gamma^3)``. Every particle is then mapped by PyORBIT's ``BaseRfGap``
at that gap's own ``E0TL = E0L T(kappa_gap)`` and the same phase: ``dE`` gains
a function of ``z`` alone and ``z`` scales by ``beta_out / beta_in``, so the
map preserves area in ``(z / beta, dE)`` and the rms longitudinal emittance
over beta is constant through any number of gaps in the linear regime. A
gap that takes more energy than the beam has leaves a synchronous energy that
is not a positive number, and raises nothing. This is the map of the gap's
transit-time-factor model, whichever of PyORBIT's two TTF trackers
``setLinacTracker`` selects, and it applies at every beta; a gap given
``BaseRfGap`` or ``MatrixRfGap`` by ``setCppGapModel`` tracks with that model
instead.

Field maps. A field-map cavity is one ``AxisFieldRF_Gap`` as long as its
map and centred on the deck's field-map node, the drifts beside it ending
where the map begins; a map that reaches into a magnet or past its sequence
is refused as any overlap is. The axis field is the cavity's ``.edz`` map,
centred and scaled so the integral of its absolute value is 1, times
``E0L = 1e-3 * ampFactor(cavity) * ampFactor(node)`` GeV per unit cavity
amplitude: ``rfcavity@amp`` is the integral of ``|Ez|`` along the axis in MV.
The cavity's phase is the RF phase at which the synchronous particle enters
the map, the field there being the map times the cosine of that phase, and
the node tracks in steps of ``_FIELD_MAP_STEP_M``.

The field-map step. Off the axis the field ``Ez(z) cos(phi)`` has the radial
electric part ``-r/2 dEz/dz cos(phi)`` and the azimuthal magnetic part of its
time derivative. Over one step at the mid-step radius their impulse is
``-q r / (2 beta c)`` times ``kappa / gamma^2`` times the integral of
``Ez sin(phi)``, which is PyORBIT's three-point kick, plus the difference of
``Ez cos(phi)`` between the step's exit and its entrance, which the node adds
as a kick linear in x and y at the synchronous phase. The second part sums to
nothing through a map only for a particle that keeps its radius: it is what
shrinks x as well as x' while the beam gains energy inside the map. Each step
maps ``(x, x')`` with determinant ``p_in / p_out`` and leaves ``z`` and ``dE``
as the three-point tracker maps them.

Apertures. Every magnet, drift and field map carries an aperture node at its
entrance and its exit, and every gap the deck states an aperture for at its
centre.
The deck's ``aperture@x`` and ``aperture@y`` are half sizes in m and its
``shape`` 2 is a rectangle, any other an ellipse; an element the deck states
no aperture for gets a circle of ``Prepared.aperture_m``.

The lattice is initialised and the design bunch tracked once, so every
cavity carries its design arrival time. A lattice PyORBIT3 cannot build is
refused with a ``FacilityBuildError`` before or instead of PyORBIT3 ending the
process.
"""

from __future__ import annotations

import contextlib
import functools
import io
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial import Polynomial as NumpyPolynomial

from osprey_facility.errors import FacilityBuildError
from osprey_pyorbit.deck import (
    BEND,
    FIELD_MAP,
    HCORRECTOR,
    QUADRUPOLE,
    RF_GAP,
    VCORRECTOR,
    Cavity,
    Deck,
    DeckPath,
    DeckSequence,
    Element,
    ElementStop,
    Gap,
    read_deck,
)
from osprey_pyorbit.engine import ENGINE, Prepared, prepare
from osprey_pyorbit.rf import axis_field

__all__ = ["build_lattice"]

#: How far apart, in m, two element ends may be and still touch.
_DISTANCE_TOLERANCE_M = 1e-5

#: The longest drift node, in m; a longer stretch is split evenly.
_MAX_DRIFT_M = 1.0

#: The longest step, in m, a field-map cavity tracks its axis field in.
_FIELD_MAP_STEP_M = 0.01

#: The speed of light in m/s.
_C = 299_792_458.0

#: The deck's ``aperture@shape`` for a rectangle; every other shape is an ellipse.
_DECK_RECTANGLE = "2"

#: PyORBIT3's aperture shapes.
_CIRCLE, _ELLIPSE, _RECTANGLE = 1, 2, 3

#: The thin kinds that become correctors.
_CORRECTORS = (HCORRECTOR, VCORRECTOR)


def build_lattice(deck: DeckPath | Deck, settings: Any) -> Any:
    """Build the ``LinacAccLattice`` of a model's path and track its design bunch.

    Args:
        deck: The ``.xdxf`` deck, or the deck read from it.
        settings: The model's ``Prepared`` settings, or its settings
            ``{pyorbit: {...}}``, which :func:`~osprey_pyorbit.engine.prepare`
            checks first.

    Returns:
        The initialised ``orbit.py_linac.lattice.LinacAccLattice``.

    Raises:
        FacilityBuildError: ``engine-missing`` when PyORBIT3 is not installed;
            ``engine-invalid`` naming the record for two elements that
            overlap, an element outside its sequence, an RF gap inside a
            magnet or a field map, a magnet of no length, a corrector of no
            effective length, a deck value that is not a number, a gap whose
            coefficients name no ``T_s``, a field map that cannot be read, or
            a cavity with a second field map.
    """
    orbit = _orbit()
    loaded = deck if isinstance(deck, Deck) else read_deck(deck)
    prepared = settings if isinstance(settings, Prepared) else prepare(loaded.path, settings)
    return _Builder(loaded, prepared, orbit).build()


# -- PyORBIT3 -------------------------------------------------------------------------


@dataclass(frozen=True)
class _Orbit:
    """The PyORBIT3 names the builder uses."""

    LinacAccLattice: Any
    Sequence: Any
    RF_Cavity: Any
    Drift: Any
    Quad: Any
    Bend: Any
    DCorrectorH: Any
    DCorrectorV: Any
    MarkerLinacNode: Any
    Gap: Any
    AxisFieldRF_Gap: Any
    Function: Any
    LinacApertureNode: Any
    AccNode: Any
    Bunch: Any


def _orbit() -> _Orbit:
    """PyORBIT3, or a named refusal saying where the engine runs."""
    try:
        from orbit.core.bunch import Bunch
        from orbit.core.linac import BaseRfGap
        from orbit.core.orbit_utils import Function, Matrix
        from orbit.lattice import AccNode
        from orbit.py_linac.lattice import (
            AxisFieldRF_Gap,
            BaseRF_Gap,
            Bend,
            DCorrectorH,
            DCorrectorV,
            Drift,
            LinacAccLattice,
            LinacApertureNode,
            MarkerLinacNode,
            Quad,
            RF_Cavity,
        )
        from orbit.py_linac.lattice import Sequence as OrbitSequence
    except ModuleNotFoundError as error:
        if not (error.name or "").split(".", 1)[0] == "orbit":
            raise
        raise FacilityBuildError(
            "engine-missing",
            ENGINE,
            [],
            "run the engine in the virtual-accelerator image, which installs PyORBIT3",
            record_kind="engine",
            detail=(
                "the pyorbit engine tracks with PyORBIT3, which is not installed here;"
                " it runs only in the virtual-accelerator image"
            ),
        ) from error
    return _Orbit(
        LinacAccLattice,
        OrbitSequence,
        RF_Cavity,
        Drift,
        Quad,
        Bend,
        DCorrectorH,
        DCorrectorV,
        MarkerLinacNode,
        _gap_type(BaseRF_Gap, BaseRfGap),
        _field_map_type(AxisFieldRF_Gap, Matrix),
        Function,
        LinacApertureNode,
        AccNode,
        Bunch,
    )


@functools.cache
def _gap_type(base: Any, particle_map: Any) -> Any:
    """The thin gap node: PyORBIT3's *base* node with the map the module states."""

    class Gap(base):
        """A thin gap: the TTF model for the synchronous particle, an area-preserving map."""

        def __init__(self, name: str) -> None:
            super().__init__(name)
            self._particle_map = particle_map()

        def ttf_track_bunch__(self, bunch: Any, frequency: float, e0l: float, phase: float) -> None:
            """Track *bunch* through the gap at *phase*: ``track`` and ``trackDesign`` end here."""
            synchronous = bunch.getSyncParticle()
            mass, strength = bunch.mass(), bunch.charge() * e0l
            poly_t, _, poly_tp, _ = self.getTTF_Polynimials()
            energy = synchronous.kinEnergy()
            _, _, kappa_in = _kinematics(frequency, mass, energy)
            first = strength * poly_t.value(kappa_in) * math.cos(phase)
            beta, gamma, kappa = _kinematics(frequency, mass, energy + first / 2)
            correction = strength * kappa * poly_tp.value(kappa) * math.sin(phase)
            correction /= mass * beta**2 * gamma**3
            self._particle_map.trackBunch(bunch, frequency, e0l * poly_t.value(kappa), phase)
            synchronous.time(synchronous.time() + correction / (2 * math.pi * frequency))

    return Gap


@functools.cache
def _field_map_type(base: Any, matrix: Any) -> Any:
    """The field-map node: PyORBIT3's *base* node whose steps carry the whole radial impulse."""

    class Step:
        """One step of a field map: the three-point tracker, then the end-field kick."""

        def __init__(self, tracker: Any) -> None:
            self.tracker = tracker
            self._kick = matrix(6, 6)
            self._kick.unit()

        def trackBunch(
            self,
            bunch: Any,
            half: float,
            field_in: float,
            field_mid: float,
            field_out: float,
            frequency: float,
            phase: float,
        ) -> None:
            """Track *bunch* through a step of half length *half* m, fields in V/m."""
            synchronous = bunch.getSyncParticle()
            mass = bunch.mass()
            _, _, kappa_in = _kinematics(frequency, mass, synchronous.kinEnergy())
            energy_in = synchronous.kinEnergy()
            self.tracker.trackBunch(bunch, half, field_in, field_mid, field_out, frequency, phase)
            energy_out = synchronous.kinEnergy()
            beta, _, _ = _kinematics(frequency, mass, (energy_in + energy_out) / 2)
            beta_out, gamma_out, kappa_out = _kinematics(frequency, mass, energy_out)
            ends = field_out * math.cos(phase + kappa_out * half)
            ends -= field_in * math.cos(phase - kappa_in * half)
            strength = -bunch.charge() * 1e-9 * ends / (2 * mass * beta * beta_out * gamma_out)
            if not math.isfinite(strength) or bunch.getSize() == 0:
                return
            self._kick.set(1, 0, strength)
            self._kick.set(3, 2, strength)
            self._kick.track(bunch)

    class FieldMap(base):
        """A field-map cavity whose every step maps x and y by the map's whole field."""

        cppGapModel: Any

        def __init__(self, gap: Any) -> None:
            super().__init__(gap)
            self.cppGapModel = Step(self.cppGapModel)

        def setLinacTracker(self, switch: bool = True) -> None:
            super().setLinacTracker(switch)
            self.cppGapModel = Step(self.cppGapModel)

    return FieldMap


def _kinematics(frequency: float, mass: float, energy: float) -> tuple[float, float, float]:
    """``beta``, ``gamma`` and ``kappa = 2 pi f / (c beta)`` at kinetic *energy* (GeV).

    An energy that is not positive has no beta: all three are then NaN, which
    the gap carries into the synchronous energy for the tracker to read.
    """
    gamma = 1 + energy / mass
    if not gamma > 1:
        return math.nan, math.nan, math.nan
    beta = math.sqrt(1 - 1 / gamma**2)
    return beta, gamma, 2 * math.pi * frequency / (_C * beta)


# -- the builder ----------------------------------------------------------------------


@dataclass
class _Node:
    """One node placed in a sequence: a PyORBIT node and its deck extent."""

    node: Any
    s: float
    length: float
    aperture: tuple[int, float, float] | None
    element: Element | None = None

    @property
    def entrance(self) -> float:
        return self.s - self.length / 2

    @property
    def exit(self) -> float:
        return self.s + self.length / 2


class _Builder:
    """Builds one lattice from one deck path."""

    def __init__(self, deck: Deck, prepared: Prepared, orbit: _Orbit) -> None:
        self.deck = deck
        self.prepared = prepared
        self.orbit = orbit
        self.default_aperture = (_CIRCLE, prepared.aperture_m, prepared.aperture_m)
        self.gap_apertures: list[tuple[Any, tuple[int, float, float]]] = []
        self.axis_fields: dict[Path, Any] = {}

    def build(self) -> Any:
        path = self.prepared.path
        name = path if isinstance(path, str) else "+".join(path)
        sequences = self.deck.path_sequences(path)
        self.deck.resolve_path(path)
        lattice = self.orbit.LinacAccLattice(name)
        placed: list[_Node] = []
        for deck_sequence in sequences:
            placed.extend(self._sequence(lattice, deck_sequence))
        for item in placed:
            lattice.addNode(item.node)
        with self._guard(name):
            lattice.initialize()
        self._apertures(lattice, placed)
        with self._guard(name):
            lattice.trackDesignBunch(self._design_bunch())
        return lattice

    # -- one sequence ---------------------------------------------------------------

    def _sequence(self, lattice: Any, deck_sequence: DeckSequence) -> list[_Node]:
        sequence = self.orbit.Sequence(deck_sequence.id)
        sequence.setLinacAccLattice(lattice)
        sequence.setLength(deck_sequence.length)
        sequence.setPosition(deck_sequence.s - self.prepared.s_start)
        cavities = {
            cavity.id: self._cavity(sequence, deck_sequence, cavity)
            for cavity in self.deck.cavities_on(deck_sequence.id)
            if cavity.gaps or cavity.field_map_file is not None
        }
        magnets: list[_Node] = []
        thin: list[_Node] = []
        for element in deck_sequence.elements:
            item = self._node(element, cavities)
            (magnets if item.length > 0 else thin).append(item)
        standalone = list(magnets)
        for item in thin:
            holder = next(
                (
                    magnet
                    for magnet in magnets
                    if magnet.entrance + _DISTANCE_TOLERANCE_M
                    < item.s
                    < magnet.exit - _DISTANCE_TOLERANCE_M
                ),
                None,
            )
            if holder is None:
                standalone.append(item)
            elif item.element is not None and item.element.kind == RF_GAP:
                held = holder.element is not None and holder.element.kind == FIELD_MAP
                what = "field map" if held else "magnet"
                raise self._element_stop(
                    item.element,
                    f"RF gap {item.element.id} at s={item.s:g} m lies inside {what}"
                    f" {holder.node.getName()}",
                    f"place the gap outside the {what} in the deck",
                )
            else:
                self._insert_thin(holder, item, deck_sequence, sequence)
        standalone.sort(key=lambda item: (item.s, item.length == 0))
        nodes = self._with_drifts(deck_sequence, standalone)
        for item in nodes:
            item.node.setParam("pos", item.s - deck_sequence.s)
            sequence.addNode(item.node)
        return nodes

    def _insert_thin(
        self, holder: _Node, item: _Node, deck_sequence: DeckSequence, sequence: Any
    ) -> None:
        """Make *item* a child of the magnet *holder*, at the end of the part holding it."""
        magnet = holder.node
        offset = item.s - holder.entrance
        travelled = 0.0
        part = 0
        for part in range(magnet.getnParts()):
            travelled += magnet.getLength(part)
            if offset <= travelled + _DISTANCE_TOLERANCE_M:
                break
        item.node.setParam("pos", holder.entrance + travelled - deck_sequence.s)
        item.node.setSequence(sequence)
        magnet.addChildNode(item.node, self.orbit.AccNode.BODY, part, self.orbit.AccNode.AFTER)

    def _with_drifts(self, deck_sequence: DeckSequence, nodes: list[_Node]) -> list[_Node]:
        """*nodes* with drifts filling every stretch between them, refused where they overlap."""
        out: list[_Node] = []
        cursor = deck_sequence.s
        previous: _Node | None = None
        for item in nodes:
            if item.entrance < cursor - _DISTANCE_TOLERANCE_M:
                if previous is None:
                    detail = (
                        f"element {item.node.getName()} begins at s={item.entrance:g} m, before"
                        f" its sequence {deck_sequence.id} starts at s={deck_sequence.s:g} m"
                    )
                else:
                    detail = (
                        f"element {item.node.getName()} begins at s={item.entrance:g} m, inside"
                        f" element {previous.node.getName()}, which ends at s={cursor:g} m"
                    )
                raise self._named_stop(item, detail, "make the elements in the deck not overlap")
            out.extend(self._drifts(deck_sequence, cursor, item.entrance, len(out)))
            out.append(item)
            cursor = max(cursor, item.exit)
            previous = item
        if cursor > deck_sequence.end + _DISTANCE_TOLERANCE_M and previous is not None:
            raise self._named_stop(
                previous,
                f"element {previous.node.getName()} ends at s={cursor:g} m, past the end of its"
                f" sequence {deck_sequence.id} at s={deck_sequence.end:g} m",
                "make the sequence hold the whole element in the deck",
            )
        out.extend(self._drifts(deck_sequence, cursor, deck_sequence.end, len(out)))
        return out

    def _drifts(
        self, deck_sequence: DeckSequence, start: float, end: float, index: int
    ) -> list[_Node]:
        length = end - start
        if length <= _DISTANCE_TOLERANCE_M:
            return []
        count = math.ceil(length / _MAX_DRIFT_M - 1e-12)
        step = length / count
        drifts = []
        for number in range(count):
            drift = self.orbit.Drift(f"{deck_sequence.id}:drift:{index}:{number + 1}")
            drift.setLength(step)
            drifts.append(_Node(drift, start + step * (number + 0.5), step, self.default_aperture))
        return drifts

    # -- one element ----------------------------------------------------------------

    def _node(self, element: Element, cavities: dict[str, Any]) -> _Node:
        aperture = self._aperture(element)
        if element.kind == QUADRUPOLE:
            node = self.orbit.Quad(element.id)
            node.setLength(self._length(element, "quadrupole"))
            node.setParam("dB/dr", element.field or 0.0)
            node.setnParts(2)
            return _Node(node, element.s, element.length, aperture, element)
        if element.kind == BEND:
            return self._bend(element, aperture)
        if element.kind in _CORRECTORS:
            kind = self.orbit.DCorrectorH if element.kind == HCORRECTOR else self.orbit.DCorrectorV
            node = kind(element.id)
            node.setParam("B", element.field or 0.0)
            node.setParam("effLength", self._effective_length(element))
            return _Node(node, element.s, 0.0, None, element)
        if element.kind == RF_GAP:
            node = self._gap(element, cavities)
            if element.aperture is not None:
                self.gap_apertures.append((node, aperture))
            return _Node(node, element.s, 0.0, None, element)
        if element.kind == FIELD_MAP:
            node = self._field_map(element, cavities)
            return _Node(node, element.s, node.getLength(), aperture, element)
        return _Node(self.orbit.MarkerLinacNode(element.id), element.s, 0.0, None, element)

    def _bend(self, element: Element, aperture: tuple[int, float, float]) -> _Node:
        length = self._length(element, "bend")
        theta = self._parameter(element, "magnet", "bendAngle", 0.0)
        if theta == 0.0:
            node = self.orbit.Drift(element.id)
            node.setLength(length)
            return _Node(node, element.s, length, aperture, element)
        node = self.orbit.Bend(element.id)
        node.setLength(length)
        node.setnParts(2)
        node.setParam("theta", math.radians(theta))
        node.setParam(
            "ea1", math.radians(self._parameter(element, "magnet", "dipoleEntrRotAngle", 0.0))
        )
        node.setParam(
            "ea2", math.radians(self._parameter(element, "magnet", "dipoleExitRotAngle", 0.0))
        )
        if element.parameters.get("magnet", {}).get("orientation") == "vertical":
            node.setTiltAngle(math.pi / 2)
        return _Node(node, element.s, length, aperture, element)

    def _length(self, element: Element, what: str) -> float:
        if element.length <= 0:
            raise self._element_stop(
                element,
                f"{what} {element.id} has no length",
                f"give the {what} its length in the deck",
            )
        return element.length

    def _effective_length(self, element: Element) -> float:
        for tag in ("steerer", "magnet"):
            if "len" in element.parameters.get(tag, {}):
                length = self._parameter(element, tag, "len", 0.0)
                if length > 0:
                    return length
        raise self._element_stop(
            element,
            f"corrector {element.id} states no effective length",
            "state steerer@len (or magnet@len) for the corrector in the deck",
        )

    def _aperture(self, element: Element) -> tuple[int, float, float]:
        if element.aperture is None or min(element.aperture) <= 0:
            return self.default_aperture
        x, y = element.aperture
        shape = element.parameters.get("aperture", {}).get("shape", "").strip()
        if shape == _DECK_RECTANGLE:
            return (_RECTANGLE, x, y)
        return (_CIRCLE if x == y else _ELLIPSE, x, y)

    # -- RF -------------------------------------------------------------------------

    def _cavity(self, sequence: Any, deck_sequence: DeckSequence, cavity: Cavity) -> Any:
        rf = self.orbit.RF_Cavity(cavity.id)
        rf.setFrequency(cavity.frequency * 1e6)
        rf.setAmp(cavity.amp)
        rf.setPhase(math.radians(cavity.phase))
        rf.setPosition(cavity.s + cavity.length / 2 - deck_sequence.s)
        sequence.addRF_Cavity(rf)
        return rf

    def _gap(self, element: Element, cavities: dict[str, Any]) -> Any:
        cavity = self.deck.cavities.get(element.cavity or "")
        rf = cavities.get(element.cavity or "")
        gap = next((gap for gap in cavity.gaps if gap.id == element.id), None) if cavity else None
        if cavity is None or rf is None or gap is None:
            raise self._element_stop(
                element,
                f"RF gap {element.id} belongs to no cavity on the path",
                "place the gap inside an RF cavity sequence in the deck",
            )
        polynomials = self._ttf(element, cavity, gap)
        t_s, t_poly, tp_poly = polynomials
        e0tl = 1e-3 * cavity.amp_factor * gap.amp_factor * gap.length
        node = self.orbit.Gap(element.id)
        node.setLength(0.0)
        node.setParam("E0TL", e0tl)
        node.setParam("E0L", e0tl / t_s)
        node.setParam("mode", gap.phase_factor / 180.0)
        node.setBetaMinMax(0.0, 1.0)
        poly_t, poly_s, poly_tp, poly_sp = node.getTTF_Polynimials()
        _fill(poly_t, t_poly)
        _fill(poly_tp, tp_poly)
        _fill(poly_s, [0.0])
        _fill(poly_sp, [0.0])
        rf.addRF_GapNode(node)
        return node

    def _field_map(self, element: Element, cavities: dict[str, Any]) -> Any:
        cavity = self.deck.cavities.get(element.cavity or "")
        rf = cavities.get(element.cavity or "")
        if cavity is None or rf is None or cavity.field_map_file is None:
            raise self._element_stop(
                element,
                f"field map {element.id} belongs to no cavity on the path",
                "place the field map inside an RF cavity sequence in the deck",
            )
        if rf.getRF_GapNodes():
            raise self._element_stop(
                element,
                f"field map {element.id} is a second field map of cavity {cavity.id}",
                "give every field map a cavity of its own in the deck",
            )
        e0l = 1e-3 * cavity.amp_factor * self._parameter(element, "rfgap", "ampFactor", 1.0)
        stated = self.orbit.Gap(element.id)
        stated.setParam("E0TL", e0l)
        stated.setParam("E0L", e0l)
        stated.setParam("mode", self._parameter(element, "rfgap", "phaseFactor", 0.0) / 180.0)
        rf.addRF_GapNode(stated)
        node = self.orbit.AxisFieldRF_Gap(stated)
        rf.removeAllGapNodes()
        rf.addRF_GapNode(node)
        rf.setUsePhaseAtEntrance(True)
        node.setAxisFieldFunction(
            self._axis_field(self.prepared.field_maps[cavity.field_map_file]), _FIELD_MAP_STEP_M
        )
        return node

    def _axis_field(self, path: Path) -> Any:
        """The axis field of the map at *path* as a PyORBIT3 function, read once."""
        if path not in self.axis_fields:
            function = self.orbit.Function()
            for z, value in zip(*axis_field(path), strict=True):
                function.add(float(z), float(value))
            function.setConstStep(1)
            self.axis_fields[path] = function
        return self.axis_fields[path]

    def _ttf(
        self, element: Element, cavity: Cavity, gap: Gap
    ) -> tuple[float, list[float], list[float]]:
        """``T_s``, and the coefficients of ``T(kappa)`` and ``dT/dkappa``, ascending."""
        coeffs = gap.ttf_coeffs
        if not coeffs or coeffs[0] == 0.0:
            return 1.0, [1.0], [0.0]
        beta_s = coeffs[0]
        if len(coeffs) < 2 or coeffs[1] == 0.0 or not 0.0 < beta_s < 1.0 or cavity.frequency <= 0:
            raise self._element_stop(
                element,
                f"RF gap {element.id} has ttfCoeffs {list(coeffs)}, which state no beta_s in"
                " (0, 1) with a non-zero T_s, or its cavity has no frequency",
                "write rfgap@ttfCoeffs as beta_s, T_s, kT_s, ... and rfcavity@freq in the deck",
            )
        kappa_s = 2 * math.pi * cavity.frequency * 1e6 / (_C * beta_s)
        u = NumpyPolynomial([-1.0, 1.0 / kappa_s])
        total = NumpyPolynomial([0.0])
        for order, value in enumerate(coeffs[1:]):
            total = total + value * u**order / math.factorial(order)
        return coeffs[1], list(total.coef), list(total.deriv().coef) or [0.0]

    # -- apertures and the design bunch ---------------------------------------------

    def _apertures(self, lattice: Any, placed: list[_Node]) -> None:
        positions = lattice.getNodePositionsDict()
        for item in placed:
            if item.length <= 0 or item.aperture is None:
                continue
            start, end = positions[item.node]
            self._attach(item.node, item.aperture, start, "AprtIn", self.orbit.AccNode.ENTRANCE)
            self._attach(item.node, item.aperture, end, "AprtOut", self.orbit.AccNode.EXIT)
        for node, aperture in self.gap_apertures:
            start, _ = positions[node]
            self._attach(node, aperture, start, "Aprt", self.orbit.AccNode.ENTRANCE)

    def _attach(
        self, node: Any, aperture: tuple[int, float, float], at: float, suffix: str, place: int
    ) -> None:
        shape, a, b = aperture
        child = self.orbit.LinacApertureNode(shape, a, b, at, name=f"{node.getName()}:{suffix}")
        child.setSequence(node.getSequence())
        node.addChildNode(child, place)

    def _design_bunch(self) -> Any:
        beam = self.prepared.beam
        bunch = self.orbit.Bunch()
        bunch.mass(beam.mass_mev * 1e-3)
        bunch.charge(beam.charge)
        bunch.getSyncParticle().kinEnergy(beam.kinetic_energy_mev * 1e-3)
        return bunch

    # -- refusals -------------------------------------------------------------------

    @contextlib.contextmanager
    def _guard(self, path_name: str) -> Iterator[None]:
        """Turn PyORBIT3 ending the process into a refusal of the path that carries its message."""
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                yield
        except SystemExit as error:
            raise self._stop(
                path_name,
                "path",
                f"PyORBIT3 refused the lattice: {_orbit_message(out.getvalue())}",
                "change the deck or the settings so the lattice builds",
            ) from error

    def _parameter(self, element: Element, tag: str, name: str, default: float) -> float:
        raw = element.parameters.get(tag, {}).get(name)
        if raw is None or raw.strip() == "":
            return default
        try:
            return float(raw)
        except ValueError:
            raise self._element_stop(
                element,
                f"{tag}@{name} of {element.id} is {raw!r}, not a number",
                f"write {tag}@{name} as a number",
            ) from None

    def _named_stop(self, item: _Node, detail: str, remedy: str) -> FacilityBuildError:
        if item.element is not None:
            return self._element_stop(item.element, detail, remedy)
        return self._stop(item.node.getName(), "element", detail, remedy)

    def _element_stop(self, element: Element, detail: str, remedy: str) -> FacilityBuildError:
        return ElementStop(self.deck.path, element.id, 1, detail=detail, remedy=remedy)

    def _stop(
        self, record_id: str, record_kind: str, detail: str, remedy: str
    ) -> FacilityBuildError:
        return FacilityBuildError(
            "engine-invalid",
            record_id,
            [str(self.deck.path)],
            remedy,
            record_kind=record_kind,
            detail=detail,
        )


def _orbit_message(output: str) -> str:
    """The ``ORBIT message`` PyORBIT3 printed before ending the process, else all it printed."""
    return next(
        (
            line.removeprefix("ORBIT message: ")
            for line in output.splitlines()
            if line.startswith("ORBIT message: ")
        ),
        output.strip() or "no message",
    )


def _fill(polynomial: Any, coefficients: Sequence[float]) -> None:
    """Set a PyORBIT3 polynomial to *coefficients*, constant first."""
    values = np.asarray(coefficients, dtype=float)
    polynomial.order(len(values) - 1)
    for index, value in enumerate(values):
        polynomial.coefficient(index, float(value))
