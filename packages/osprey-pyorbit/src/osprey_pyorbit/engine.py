"""The ``pyorbit`` engine plug-in: a linac tracked once along one deck path.

The module is the plug-in the ``osprey_connectors.simulation.engines`` group
registers as ``pyorbit``. The facility-build functions -- :func:`prepare`,
:func:`locate`, :func:`element_index`, :func:`deck_length`, :func:`describe`,
:func:`start_values` and :func:`served_settings` -- answer from the Open XAL
deck (:mod:`osprey_pyorbit.deck`) and the records alone and never import
PyORBIT3. :func:`build` serves a model's wiring as a LUME model tracked with
PyORBIT3 (:mod:`osprey_pyorbit.model`), :func:`response_matrix` steps its
correctors on a model of its own, and :func:`error_text` reports a failed
build or write in one line.

The settings block ``pyorbit`` states:

* ``solve`` -- always ``single_pass``;
* ``path`` -- a combo-sequence id, a sequence id, or an ordered list of
  contiguous sequence ids (:meth:`~osprey_pyorbit.deck.Deck.path_sequences`);
* ``field_maps`` -- each ``fieldMapFile`` name the path's field-map cavities
  use, mapped to its file, relative to the deck;
* ``beam`` -- the initial beam: ``kinetic_energy_mev``, ``twiss`` with
  ``alpha``, ``beta`` (m) and rms ``emittance`` (m rad) for each plane ``x``,
  ``y`` and ``z``, and the particle's ``mass_mev`` and ``charge``;
* ``particles``, ``current_ma``, ``space_charge`` (``off``, ``ellipse`` or
  ``fft3d``), ``seed`` and ``aperture_m`` -- the tracking fidelity.

Every key :mod:`osprey_pyorbit.defaults` holds a value for may be left out.

A wiring record names a deck ``element`` (a node id, or a cavity's sequence
id) and an ``engine`` block in this engine's words:

* ``attribute: amp`` or ``attribute: phase`` on a cavity -- its amplitude on
  the deck's ``rfcavity@amp`` scale and its phase in degrees;
* ``attribute: field`` on a quadrupole -- its gradient in T/m; on a corrector,
  with ``axis: x`` or ``axis: y`` naming the plane it steers -- its field in T;
* ``axis: x``, ``axis: y``, ``axis: phase`` or ``axis: phase_advance`` on a
  BPM, with no attribute -- the beam centroid in m, the arrival phase in
  degrees, or the phase advance in degrees from the upstream neighbour BPM on
  the path;
* no element, ``attribute: energy`` or ``attribute: size`` with ``axis: x``,
  ``y`` or ``z`` -- a waveform along the path of the kinetic energy in MeV
  or of the rms size in m;
* no element, ``attribute: s`` -- the waveform of deck s in m at which the
  path's other waveforms of the same shape are sampled, from the path's
  entrance to its end.

Every refusal is a ``FacilityBuildError`` of kind ``engine-invalid``; one
naming an element is an :class:`~osprey_pyorbit.deck.ElementStop`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from osprey_connectors.simulation.engines import NoInverse, curve_from_record, field, to_hardware
from osprey_facility.errors import FacilityBuildError
from osprey_facility.wiring_records import described_channel, one_input_channels
from osprey_pyorbit import defaults
from osprey_pyorbit.deck import (
    BPM,
    HCORRECTOR,
    QUADRUPOLE,
    VCORRECTOR,
    Cavity,
    Deck,
    DeckPath,
    Element,
    ElementStop,
    read_deck,
)

__all__ = [
    "ENGINE",
    "REFUSAL_ERRORS",
    "SOLVE_ERRORS",
    "Beam",
    "BeamSolveError",
    "Prepared",
    "ResponseMatrix",
    "Twiss",
    "build",
    "deck_length",
    "describe",
    "describe_channel",
    "element_index",
    "error_text",
    "locate",
    "prepare",
    "response_matrix",
    "served_settings",
    "start_values",
]

#: The engine's name in the entry-point group.
ENGINE = "pyorbit"

#: The one ``solve`` a linac path takes: it does not close on itself.
SOLVE = "single_pass"

#: The space-charge calculations ``space_charge`` may name.
SPACE_CHARGE_MODES: tuple[str, ...] = ("off", "ellipse", "fft3d")

#: The keys the ``pyorbit`` settings block may carry.
SETTINGS_KEYS: tuple[str, ...] = (
    "solve",
    "path",
    "field_maps",
    "beam",
    "particles",
    "current_ma",
    "space_charge",
    "seed",
    "aperture_m",
)

#: The keys the ``beam`` block may carry.
BEAM_KEYS: tuple[str, ...] = ("kinetic_energy_mev", "mass_mev", "charge", "twiss")

#: The planes the beam's ``twiss`` states, each one required.
TWISS_PLANES: tuple[str, ...] = ("x", "y", "z")

#: The keys each plane of ``twiss`` states, each one required.
TWISS_KEYS: tuple[str, ...] = ("alpha", "beta", "emittance")

#: The cavity attributes a record may write or read back.
CAVITY_ATTRIBUTES: tuple[str, ...] = ("amp", "phase")

#: The magnet attribute a record may write or read back.
FIELD = "field"

#: The transverse planes a corrector steers and a BPM reads.
PLANES: tuple[str, ...] = ("x", "y")

#: The one response kind this engine answers: the BPMs' orbit.
ORBIT = "orbit"

#: The ``axis`` words a BPM record may name.
MONITOR_AXES: tuple[str, ...] = (*PLANES, "phase", "phase_advance")

#: The whole-path output that reads the deck s its sibling waveforms sample.
_S_OUTPUT = "s"

#: The whole-path outputs a record naming no element may read, each with the
#: ``axis`` words it takes (``None`` for none).
OUTPUTS: Mapping[str, tuple[str | None, ...]] = MappingProxyType(
    {"energy": (None,), "size": ("x", "y", "z"), _S_OUTPUT: (None,)}
)

#: The kind of device each writable attribute drives; ``field`` drives a
#: ``kick`` when it names a plane and a ``strength`` when it does not.
_CAVITY_KIND = "rf"
_KICK_KIND = "kick"
_STRENGTH_KIND = "strength"

#: The corrector kinds, each with the plane it steers.
_CORRECTOR_PLANES: Mapping[str, str] = MappingProxyType({HCORRECTOR: "x", VCORRECTOR: "y"})


class _RequestRefused(ValueError):
    """A request this engine does not answer: its text names what to change."""


# Stand-in until lume-base states the base of every LUME engine's request refusal.
#: The exceptions with which this engine says a request is not one it answers.
REFUSAL_ERRORS: tuple[type[Exception], ...] = (_RequestRefused,)


class BeamSolveError(RuntimeError):
    """A request whose beam has no solve: every particle lost, or the energy collapsed."""


# Stand-in until lume-base states SolveError, the base of every LUME engine's no-solve exception.
#: The exceptions with which this engine says a request has no solve.
SOLVE_ERRORS: tuple[type[Exception], ...] = (BeamSolveError,)


@dataclass(frozen=True)
class Twiss:
    """One plane of the initial beam.

    Attributes:
        alpha: The Twiss alpha.
        beta: The Twiss beta in m.
        emittance: The rms emittance in m rad.
    """

    alpha: float
    beta: float
    emittance: float


@dataclass(frozen=True)
class Beam:
    """The initial beam at the path's start.

    Attributes:
        kinetic_energy_mev: The kinetic energy in MeV.
        mass_mev: The particle's rest energy in MeV.
        charge: The particle's charge in units of the elementary charge.
        twiss: The Twiss parameters of the planes ``x``, ``y`` and ``z``.
    """

    kinetic_energy_mev: float
    mass_mev: float
    charge: float
    twiss: Mapping[str, Twiss]


@dataclass(frozen=True)
class Prepared:
    """A model's ``pyorbit`` settings block, checked against its deck.

    Attributes:
        solve: ``single_pass``.
        length_m: The deck s where the path ends, so the path lies on
            ``[s_start, length_m]`` of the deck's one s axis.
        path: The path as the settings name it: an id, or a tuple of
            sequence ids.
        s_start: The deck s where the path starts.
        beam: The initial beam.
        particles: The number of macro-particles.
        current_ma: The beam current in mA.
        space_charge: ``off``, ``ellipse`` or ``fft3d``.
        seed: The seed of the bunch's random generator.
        aperture_m: The aperture radius in m of an element the deck states
            none for.
        field_maps: Each listed ``fieldMapFile`` name and its file, resolved.
    """

    solve: str
    length_m: float
    path: str | tuple[str, ...]
    s_start: float
    beam: Beam
    particles: int
    current_ma: float
    space_charge: str
    seed: int
    aperture_m: float
    field_maps: Mapping[str, Path]


# -- refusals ------------------------------------------------------------------------


def _model_id(deck: DeckPath, model: str | None) -> str:
    return model if model is not None else Path(deck).stem


def _stop(
    deck: DeckPath, record_id: str, record_kind: str, detail: str, remedy: str
) -> FacilityBuildError:
    return FacilityBuildError(
        "engine-invalid", record_id, [str(deck)], remedy, record_kind=record_kind, detail=detail
    )


# -- the deck's elements -------------------------------------------------------------


def _order(loaded: Deck) -> tuple[Element, ...]:
    """Every element of the deck: its sequences in deck order, each in s order."""
    return tuple(element for sequence in loaded.sequences.values() for element in sequence.elements)


def _lookup(
    loaded: Deck, element: str, record_id: str | None, record_kind: str
) -> Element | Cavity:
    """The node or the cavity *element* names, held exactly once by the deck."""
    nodes = [candidate for candidate in _order(loaded) if candidate.id == element]
    cavity = loaded.cavities.get(element)
    count = len(nodes) + (cavity is not None)
    if count != 1:
        raise ElementStop(loaded.path, element, count, record_id=record_id, record_kind=record_kind)
    return nodes[0] if nodes else cavity  # type: ignore[return-value]


def locate(deck: DeckPath, element: str, *, model: str | None = None) -> tuple[float, float]:
    """Return an element's entrance and length in deck s.

    Args:
        deck: The ``.xdxf`` deck.
        element: A node id or a cavity's sequence id, held once by the deck;
            every sequence is searched.
        model: The model name the stop names; the deck's file stem when
            omitted.

    Returns:
        ``(s_entrance_m, length_m)``; a cavity's entrance is its sequence's
        start.

    Raises:
        ElementStop: the deck does not hold the element, or holds it on more
            than one sequence.
    """
    found = _lookup(read_deck(deck), element, _model_id(deck, model), "model")
    if isinstance(found, Cavity):
        return found.s, found.length
    return found.s_entrance, found.length


def element_index(deck: DeckPath, element: str, *, model: str | None = None) -> int:
    """Return an element's place in deck order, telling co-located elements apart.

    The order runs over the deck's sequences in deck order and, within one,
    over its elements in s order. A cavity takes the place of its first gap
    or field map.

    Args:
        deck: The ``.xdxf`` deck.
        element: A node id or a cavity's sequence id, held once by the deck.
        model: The model name the stop names; the deck's file stem when
            omitted.

    Returns:
        The element's index, counted from the deck's first element.

    Raises:
        ElementStop: the deck does not hold the element, or holds it on more
            than one sequence.
    """
    loaded = read_deck(deck)
    found = _lookup(loaded, element, _model_id(deck, model), "model")
    order = _order(loaded)
    if isinstance(found, Cavity):
        return next(index for index, node in enumerate(order) if node.cavity == found.id)
    return order.index(found)


def deck_length(deck: DeckPath, *, model: str | None = None) -> float:
    """Return the deck s where the deck's furthest sequence ends, in metres.

    Args:
        deck: The ``.xdxf`` deck.
        model: The model the deck serves; accepted for the plug-in contract's
            shape, no stop names it.
    """
    del model
    return max(sequence.end for sequence in read_deck(deck).sequences.values())


# -- prepare -------------------------------------------------------------------------


class _Checker:
    """Reads one ``pyorbit`` block, refusing a malformed value naming the model."""

    def __init__(self, deck: DeckPath, model_id: str) -> None:
        self.deck = deck
        self.model_id = model_id

    def stop(self, detail: str, remedy: str) -> FacilityBuildError:
        return _stop(self.deck, self.model_id, "model", detail, remedy)

    def keys(self, block: Any, name: str, allowed: Iterable[str]) -> Mapping[str, Any]:
        if not isinstance(block, Mapping):
            raise self.stop(f"settings key {name} is not a map", f"state {name} as a map")
        allowed = tuple(allowed)
        unknown = sorted(str(key) for key in set(block) - set(allowed))
        if unknown:
            raise self.stop(
                f"settings key {name} carries unknown keys {', '.join(unknown)}",
                f"use only {', '.join(allowed)}",
            )
        return block

    def number(
        self, value: Any, name: str, *, positive: bool = False, nonzero: bool = False
    ) -> float:
        ok = isinstance(value, int | float) and not isinstance(value, bool)
        number = float(value) if ok else math.nan
        if (
            not math.isfinite(number)
            or (positive and number <= 0)
            or (nonzero and number == 0)
            or (not positive and not nonzero and number < 0)
        ):
            if positive:
                wanted = "a finite number above 0"
            elif nonzero:
                wanted = "a finite number other than 0"
            else:
                wanted = "a finite number of at least 0"
            raise self.stop(f"settings key {name} is {value!r}", f"set {name} to {wanted}")
        return number

    def integer(self, value: Any, name: str, *, minimum: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise self.stop(
                f"settings key {name} is {value!r}",
                f"set {name} to an integer of at least {minimum}",
            )
        return int(value)

    def required(self, block: Mapping[str, Any], key: str, name: str) -> Any:
        if key not in block:
            raise self.stop(f"settings key {name} states no {key}", f"state {name}.{key}")
        return block[key]


def _path(check: _Checker, value: Any) -> str | tuple[str, ...]:
    if isinstance(value, str):
        return value
    if isinstance(value, list | tuple) and all(isinstance(item, str) for item in value):
        return tuple(value)
    raise check.stop(
        f"settings key pyorbit.path is {value!r}",
        "set path to a combo-sequence id, a sequence id, or a list of sequence ids",
    )


def _beam(check: _Checker, value: Any) -> Beam:
    block = check.keys(value, "pyorbit.beam", BEAM_KEYS)
    energy = check.number(
        check.required(block, "kinetic_energy_mev", "pyorbit.beam"),
        "pyorbit.beam.kinetic_energy_mev",
        positive=True,
    )
    mass = check.number(
        block.get("mass_mev", defaults.MASS_MEV), "pyorbit.beam.mass_mev", positive=True
    )
    charge = check.number(block.get("charge", defaults.CHARGE), "pyorbit.beam.charge", nonzero=True)
    planes = check.keys(
        check.required(block, "twiss", "pyorbit.beam"), "pyorbit.beam.twiss", TWISS_PLANES
    )
    twiss: dict[str, Twiss] = {}
    for plane in TWISS_PLANES:
        name = f"pyorbit.beam.twiss.{plane}"
        stated = check.keys(check.required(planes, plane, "pyorbit.beam.twiss"), name, TWISS_KEYS)
        for key in TWISS_KEYS:
            check.required(stated, key, name)
        twiss[plane] = Twiss(
            alpha=_signed(check, stated["alpha"], f"{name}.alpha"),
            beta=check.number(stated["beta"], f"{name}.beta", positive=True),
            emittance=check.number(stated["emittance"], f"{name}.emittance", positive=True),
        )
    return Beam(
        kinetic_energy_mev=energy, mass_mev=mass, charge=charge, twiss=MappingProxyType(twiss)
    )


def _signed(check: _Checker, value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise check.stop(f"settings key {name} is {value!r}", f"set {name} to a finite number")
    return float(value)


def _field_maps(check: _Checker, value: Any) -> Mapping[str, str]:
    if not isinstance(value, Mapping) or not all(
        isinstance(name, str) and isinstance(path, str) and path for name, path in value.items()
    ):
        raise check.stop(
            f"settings key pyorbit.field_maps is {value!r}",
            "state field_maps as a map of each fieldMapFile name to its file, relative to the deck",
        )
    return value


def prepare(deck: DeckPath, settings: Any, *, model: str | None = None) -> Prepared:
    """Check a deck against a model's settings and normalise the ``pyorbit`` block.

    Args:
        deck: The ``.xdxf`` deck.
        settings: The model's settings, ``{pyorbit: {...}}`` as the module
            docstring states.
        model: The model name the stop names; the deck's file stem when
            omitted.

    Returns:
        The normalised block, the path's end in deck s as ``length_m``.

    Raises:
        FacilityBuildError: ``engine-invalid`` naming the model for a missing
            or malformed block: an unknown key, a ``solve`` other than
            ``single_pass``, no ``path`` or ``beam``, a value out of range,
            a field-map cavity on the path whose ``fieldMapFile`` name
            ``field_maps`` does not list, or a listed file that does not
            exist; naming the path for one the deck does not hold or whose
            sequences are not contiguous, listing the deck's paths; naming
            the deck when it cannot be read.
        ElementStop: the path crosses an element of non-zero length no
            engine models.
    """
    check = _Checker(deck, _model_id(deck, model))
    block = field(settings, "pyorbit")
    if block is None:
        raise check.stop(
            "the settings state no pyorbit block",
            "state settings.pyorbit with solve: single_pass, a path and a beam",
        )
    block = check.keys(block, "pyorbit", SETTINGS_KEYS)
    solve = check.required(block, "solve", "pyorbit")
    if solve != SOLVE:
        raise check.stop(f"settings key pyorbit.solve is {solve!r}", f"set solve to {SOLVE}")
    path = _path(check, check.required(block, "path", "pyorbit"))
    field_maps = _field_maps(check, block.get("field_maps", {}))
    beam = _beam(check, check.required(block, "beam", "pyorbit"))
    particles = check.integer(
        block.get("particles", defaults.PARTICLES), "pyorbit.particles", minimum=1
    )
    current = check.number(block.get("current_ma", defaults.CURRENT_MA), "pyorbit.current_ma")
    space_charge = block.get("space_charge", defaults.SPACE_CHARGE)
    if space_charge not in SPACE_CHARGE_MODES:
        raise check.stop(
            f"settings key pyorbit.space_charge is {space_charge!r}",
            f"set space_charge to one of {', '.join(SPACE_CHARGE_MODES)}",
        )
    seed = check.integer(block.get("seed", defaults.SEED), "pyorbit.seed", minimum=0)
    aperture = check.number(
        block.get("aperture_m", defaults.APERTURE_M), "pyorbit.aperture_m", positive=True
    )

    loaded = read_deck(deck)
    loaded.resolve_path(path)
    s_start, s_end = loaded.path_span(path)
    for cavity in loaded.cavities_on(path):
        name = cavity.field_map_file
        if name is not None and name not in field_maps:
            raise check.stop(
                f"cavity {cavity.id} reads field map {name}, which"
                " settings key pyorbit.field_maps does not list",
                f"list {name} in field_maps with its file, relative to the deck",
            )
    directory = Path(deck).absolute().parent
    resolved: dict[str, Path] = {}
    for name, stated in field_maps.items():
        file = (directory / stated).resolve()
        if not file.is_file():
            raise check.stop(
                f"field map {name} names file {stated}, which does not exist beside the deck",
                f"put {stated} beside the deck, or list the file the deck's {name} is",
            )
        resolved[name] = file
    return Prepared(
        solve=SOLVE,
        length_m=float(s_end),
        path=path,
        s_start=float(s_start),
        beam=beam,
        particles=particles,
        current_ma=current,
        space_charge=space_charge,
        seed=seed,
        aperture_m=aperture,
        field_maps=MappingProxyType(resolved),
    )


# -- the records ---------------------------------------------------------------------


def _description(role: str, plane: str | None, kind: str | None) -> Mapping[str, Any]:
    return {"engine_role": role, "plane": plane, "refresh": "pass", "kind": kind}


def describe(wiring_record: Any) -> Mapping[str, Any]:
    """Say what a wiring record is, reading the record alone, never the deck.

    * a record naming an element and a writable ``attribute`` (``amp``,
      ``phase``, ``field``) is a ``setpoint`` when it writes, else a
      ``readback``; its plane is its ``axis`` (a corrector's), else none;
      its kind ``rf`` for a cavity attribute, ``kick`` for a corrector's
      field and ``strength`` for a quadrupole's;
    * a read naming an element, no attribute and an ``axis`` ``x``, ``y``,
      ``phase`` or ``phase_advance`` is a ``monitor`` of kind ``monitor``, its
      plane the axis, none for ``phase`` and ``phase_advance``;
    * a read naming no element whose attribute is ``energy`` or ``s``, or
      ``size`` with an ``axis`` ``x``, ``y`` or ``z``, is an ``output`` with
      no kind, its plane the transverse axis, else none.

    Every record refreshes ``pass``, with each write's re-track.

    A record with more than one input, or a weighted one, is refused: this
    engine sets an element from one channel's value and sums no inputs, so the
    record would be served without its sum.

    Args:
        wiring_record: One wiring record, read by key or by attribute.

    Returns:
        ``{engine_role, plane, refresh, kind}``.

    Raises:
        ValueError: naming the record's address, for a record none of the
            rules describes or one with more than one input.
    """
    return describe_channel(described_channel(wiring_record))


def describe_channel(wiring_record: Any) -> Mapping[str, Any]:
    """Say what one channel of a wiring record is.

    Args:
        wiring_record: One entry of
            :func:`~osprey_facility.wiring_records.one_input_channels`: a
            channel with the element and engine block of its record.

    Returns:
        What :func:`describe` returns for the channel's record.

    Raises:
        ValueError: As :func:`describe`.
    """
    block = field(wiring_record, "engine")
    attribute = field(block, "attribute")
    axis = field(block, "axis")
    names_element = field(wiring_record, "element") is not None
    if (
        field(wiring_record, "held")
        or field(wiring_record, "mixed")
        or len(field(wiring_record, "inputs") or ()) > 1
    ):
        raise ValueError(
            f"{field(wiring_record, 'address')} is one of several inputs; the pyorbit engine"
            " sums no inputs: give the record one input of weight 1, or serve the model on"
            " an engine that does"
        )
    writes = field(wiring_record, "direction") == "write"
    if names_element and attribute in (*CAVITY_ATTRIBUTES, FIELD) and axis in (None, *PLANES):
        if attribute in CAVITY_ATTRIBUTES:
            kind = _CAVITY_KIND
        else:
            kind = _KICK_KIND if axis is not None else _STRENGTH_KIND
        return _description("setpoint" if writes else "readback", axis, kind)
    if not writes:
        if names_element and attribute is None and axis in MONITOR_AXES:
            return _description("monitor", axis if axis in PLANES else None, "monitor")
        if not names_element and attribute in OUTPUTS and axis in OUTPUTS[attribute]:
            return _description("output", axis if axis in PLANES else None, None)
    raise ValueError(
        f"{field(wiring_record, 'address')} is no setpoint, readback, monitor or whole-path"
        " output of the pyorbit engine"
    )


def _design(loaded: Deck, record: Any, record_id: str) -> float:
    """The deck's design value of the element attribute a record writes or reads back."""
    block = field(record, "engine")
    attribute = field(block, "attribute")
    axis = field(block, "axis")
    element = str(field(record, "element"))
    found = _lookup(loaded, element, record_id, "wiring")

    def refuse(detail: str, remedy: str) -> FacilityBuildError:
        return _stop(loaded.path, record_id, "wiring", detail, remedy)

    if attribute in CAVITY_ATTRIBUTES:
        if not isinstance(found, Cavity):
            raise refuse(
                f"element {element} is no cavity; {attribute} is a cavity's",
                "name the cavity's sequence id",
            )
        if axis is not None:
            raise refuse(
                f"cavity {element}'s {attribute} states axis {axis}",
                "drop the axis; a cavity steers no plane",
            )
        return float(found.amp if attribute == "amp" else found.phase)
    if isinstance(found, Cavity) or found.kind not in (QUADRUPOLE, *_CORRECTOR_PLANES):
        what = "a cavity" if isinstance(found, Cavity) else f"a {found.kind}"
        raise refuse(
            f"element {element} is {what}; {FIELD} is a quadrupole's or a corrector's",
            "name a quadrupole or a corrector",
        )
    plane = _CORRECTOR_PLANES.get(found.kind)
    if axis != plane:
        stated = f"axis {axis}" if axis is not None else "no axis"
        wanted = f"axis: {plane}" if plane is not None else "no axis"
        raise refuse(
            f"{found.kind} {element}'s {FIELD} states {stated}",
            f"state {wanted} for the plane the deck's {found.kind} acts in",
        )
    if found.field is None:
        raise refuse(
            f"{found.kind} {element} states no dfltMagFld in the deck",
            "give the element a dfltMagFld",
        )
    return float(found.field)


def _hardware(loaded: Deck, record: Any, record_id: str, physics: float) -> float:
    calibration = field(record, "calibration")
    curve = curve_from_record(field(calibration, "curve"))
    inverse = curve_from_record(field(calibration, "inverse"))
    try:
        return to_hardware(curve, inverse, physics)
    except NoInverse as error:
        remedy = (
            "add calibration.inverse"
            if error.reason == "table"
            else "give the calibration a non-zero gain"
        )
        raise _stop(
            loaded.path,
            record_id,
            "wiring",
            f"{field(record, 'address')}: {error}, so no start value is derived",
            remedy,
        ) from None


def _s_grid(prepared: Prepared, samples: int) -> np.ndarray:
    """The deck s of a whole-path waveform's samples: evenly spaced over the path."""
    return np.linspace(prepared.s_start, prepared.length_m, samples)


def start_values(
    deck: DeckPath,
    wiring: Iterable[Any],
    settings: Any,
    *,
    readbacks: Mapping[str, str | None] | None = None,
    value_types: Mapping[str, str] | None = None,
    shapes: Mapping[str, Iterable[int]] | None = None,
) -> dict[str, float | list[Any]]:
    """Derive each wired channel's operating point from the deck.

    A setpoint and a readback start at the deck's design value of the
    element attribute they name -- a cavity's ``rfcavity@amp`` or
    ``rfcavity@phase``, a magnet's ``dfltMagFld`` -- mapped to hardware
    through the record's ``calibration.inverse`` when present, else the
    algebraic inverse of a ``linear`` curve; with no calibration the physics
    value is the hardware value. A monitor starts at a physics 0 mapped the
    same way, the ``s`` output at the deck-s grid of its ``shape`` the
    prepared path spans, and every other whole-path output as zeros of its
    ``shape``.

    Args:
        deck: The ``.xdxf`` deck.
        wiring: The model's wiring records.
        settings: The model's settings, prepared only for the path an ``s``
            output spans; every other start value is the deck's design.
        readbacks: Each readback address mapped to its paired setpoint; not
            read, a readback starting at the design value its element holds.
        value_types: Each wired channel's ``value_type``; float when absent.
        shapes: Each wired waveform channel's ``shape``.

    Returns:
        ``{address: value}`` sorted by address.

    Raises:
        ValueError: a record :func:`describe` refuses.
        FacilityBuildError: ``engine-invalid`` for anything :func:`prepare`
            refuses when an ``s`` output is wired; naming the wiring id for a
            setpoint, readback or monitor whose channel is not float, an
            output whose channel is not a waveform, a cavity attribute on
            an element that is no cavity, a ``field`` on an element that is
            no quadrupole or corrector or that states no ``dfltMagFld``, an
            ``axis`` other than the corrector's own plane (none on a
            quadrupole or a cavity), a monitor on an element that is no BPM,
            or a calibration with no way back to hardware.
        ElementStop: a record names an element the deck does not hold
            exactly once.
    """
    del readbacks
    value_types = value_types or {}
    shapes = shapes or {}
    loaded = read_deck(deck)
    prepared: Prepared | None = None
    values: dict[str, float | list[Any]] = {}
    for record in one_input_channels(wiring, engine=ENGINE):
        address = str(field(record, "address"))
        record_id = str(field(record, "id") or address)
        role = describe_channel(record)["engine_role"]
        value_type = value_types.get(address, "float")
        if role == "output":
            if value_type != "waveform":
                raise _stop(
                    loaded.path,
                    record_id,
                    "wiring",
                    f"{address} is {value_type}; a whole-path output is a waveform",
                    "wire the output to a waveform channel",
                )
            shape = tuple(int(size) for size in shapes.get(address, ()))
            if not shape:
                values[address] = []
            elif field(field(record, "engine"), "attribute") == _S_OUTPUT and len(shape) == 1:
                if prepared is None:
                    prepared = prepare(deck, settings)
                values[address] = _s_grid(prepared, shape[0]).tolist()
            else:
                values[address] = np.zeros(shape).tolist()
            continue
        if value_type != "float":
            raise _stop(
                loaded.path,
                record_id,
                "wiring",
                f"{address} is {value_type}; a pyorbit {role} is a float channel",
                "wire a float channel",
            )
        if role == "monitor":
            element = str(field(record, "element"))
            found = _lookup(loaded, element, record_id, "wiring")
            if isinstance(found, Cavity) or found.kind != BPM:
                raise _stop(
                    loaded.path,
                    record_id,
                    "wiring",
                    f"element {element} is no BPM; a monitor reads a BPM",
                    "name a BPM",
                )
            physics = 0.0
        else:
            physics = _design(loaded, record, record_id)
        values[address] = _hardware(loaded, record, record_id, physics)
    return dict(sorted(values.items()))


def served_settings(settings: Any, carry: Callable[[str], str]) -> Any:
    """The settings a served view holds, each listed field-map file carried beside the deck.

    Args:
        settings: The model's settings, as authored. They are not changed.
        carry: Takes a file's path as stated, relative to the directory of
            the model's deck, and returns the path the view serves it under,
            relative to the directory of the view's copy of the deck.

    Returns:
        ``settings`` itself when ``pyorbit.field_maps`` lists no file, else
        a copy whose ``field_maps`` names the carried files. An entry that
        is not a non-empty path is left as it is; :func:`prepare` refuses it.
    """
    block = field(settings, "pyorbit")
    listed = field(block, "field_maps") if isinstance(block, Mapping) else None
    if not isinstance(listed, Mapping):
        return settings
    carried = {
        name: carry(path) if isinstance(path, str) and path else path
        for name, path in listed.items()
    }
    if carried == dict(listed):
        return settings
    return {**settings, "pyorbit": {**block, "field_maps": carried}}


# -- the model -----------------------------------------------------------------------


def build(
    model: str,
    wiring: Iterable[Any],
    deck: Any,
    settings: Any,
    active: Mapping[str, Any] | None = None,
) -> Any:
    """Build the LUME model that serves one model's wiring along its deck path.

    Each wiring record becomes one variable named by its address, as
    :mod:`osprey_pyorbit.model` states: setpoints written in hardware units
    through their calibration, readbacks, BPM monitors and whole-path
    waveforms. The design beam is tracked on the deck's values first; each
    ``active`` value is then applied as a deviation from it.

    Args:
        model: The model's name, which a refusal names.
        wiring: The model's wiring records.
        deck: The ``.xdxf`` deck, or the deck read from it.
        settings: The model's settings, ``{pyorbit: {...}}``.
        active: Setpoint addresses mapped to the hardware value each starts at.

    Returns:
        A ``lume.model.LUMEModel``.

    Raises:
        ValueError: an ``active`` key naming no setpoint, or a record
            :func:`describe` refuses.
        FacilityBuildError: ``engine-invalid`` for settings, a record or an
            element the engine refuses.
        BeamSolveError: the start state's beam has no solve.
    """
    from osprey_pyorbit.model import build_model

    return build_model(model, wiring, deck, settings, active)


def error_text(exc: BaseException) -> str:
    """The one line a failed build or write is reported with.

    Args:
        exc: What the build or the write raised.

    Returns:
        A :class:`BeamSolveError`'s own message, which names the cause; any
        other exception's type name and message. Whitespace runs collapse to
        one space.
    """
    text = " ".join(str(exc).split())
    if isinstance(exc, BeamSolveError) and text:
        return text
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


# -- the orbit response --------------------------------------------------------------


@dataclass(frozen=True)
class ResponseMatrix:
    """The wired BPMs' response to stepped correctors, in hardware units.

    Attributes:
        rows: Every wired BPM ``x`` or ``y`` address, in path order, ``x``
            before ``y`` at one BPM.
        columns: The correctors whose two arms both solved, in the order
            asked.
        matrix: ``len(rows)`` by ``len(columns)``: each BPM's hardware
            reading per hardware unit of the corrector.
        unsolved: Each corrector with an arm the beam has no solve for, mapped
            to the one line saying why.
        row_positions: Each row's BPM, as its element index from the path's
            first element.
        column_positions: Each column's corrector, as its element index from
            the path's first element.
    """

    rows: list[str]
    columns: list[str]
    matrix: np.ndarray
    unsolved: dict[str, str]
    row_positions: list[int]
    column_positions: list[int]


def _corrector(record: Any | None) -> bool:
    """Whether *record* is a corrector's field setpoint."""
    if record is None:
        return False
    try:
        described = describe_channel(record)
    except ValueError:
        return False
    return bool(described["engine_role"] == "setpoint" and described["kind"] == _KICK_KIND)


def _orbit_monitor(record: Any) -> str | None:
    """The plane a BPM's ``x`` or ``y`` record reads, else ``None``."""
    try:
        described = describe_channel(record)
    except ValueError:
        return None
    if described["engine_role"] == "monitor" and described["plane"] in PLANES:
        return str(described["plane"])
    return None


def response_matrix(
    deck: Any,
    wiring: Iterable[Any],
    settings: Any,
    correctors: list[str],
    step: Mapping[str, float],
    *,
    kind: str = ORBIT,
) -> ResponseMatrix:
    """Step each corrector by central difference and read every wired BPM.

    A model of its own is built from the wiring, so no served model moves.
    Each corrector is held at ``start + step/2`` and ``start - step/2`` in
    turn, the BPMs read in their hardware units, and the corrector put back.
    A corrector with an arm the beam has no solve for is left out of the
    columns and named in ``unsolved``; the next corrector is stepped from the
    start state.

    Args:
        deck: The ``.xdxf`` deck, or the deck read from it.
        wiring: The model's wiring records.
        settings: The model's settings, ``{pyorbit: {...}}``.
        correctors: The corrector setpoint addresses to step, each once.
        step: Each corrector's full step width in its hardware unit.
        kind: The response asked for; only ``orbit``.

    Returns:
        The :class:`ResponseMatrix`.

    Raises:
        REFUSAL_ERRORS: a kind other than ``orbit``; a corrector that is no
            wired corrector setpoint, or is named twice; a step that is
            missing, not finite, or zero.
        FacilityBuildError: ``engine-invalid`` for settings, a record or an
            element the engine refuses.
        BeamSolveError: the start state's beam has no solve.
    """
    if kind != ORBIT:
        raise _RequestRefused(
            f"response kind {kind!r} is not one this engine answers; ask for {ORBIT}"
        )
    records = one_input_channels(wiring, engine=ENGINE)
    by_address = {field(record, "address"): record for record in records}
    widths: dict[str, float] = {}
    for address in correctors:
        if not _corrector(by_address.get(address)):
            raise _RequestRefused(f"corrector {address} is not a wired corrector setpoint")
        if address in widths:
            raise _RequestRefused(f"corrector {address} is named twice")
        width = step.get(address)
        try:
            usable = width is not None and math.isfinite(float(width)) and float(width) != 0.0
        except (TypeError, ValueError):
            usable = False
        if not usable:
            raise _RequestRefused(
                f"corrector {address} has step {width!r}; give a finite non-zero step"
            )
        widths[address] = float(width)  # type: ignore[arg-type]

    loaded = deck if isinstance(deck, Deck) else read_deck(deck)
    order = loaded.resolve_path(prepare(loaded.path, settings).path)
    place: dict[str, int] = {}
    for index, element in enumerate(order):
        place.setdefault(element.id, index)

    def build_copy() -> Any:
        return build("", wiring, loaded, settings)

    model = build_copy()
    planes = {
        field(record, "address"): plane
        for record in records
        if (plane := _orbit_monitor(record)) is not None
    }
    rows = sorted(
        planes,
        key=lambda address: (
            place[field(by_address[address], "element")],
            PLANES.index(planes[address]),
        ),
    )

    matrix = np.empty((len(rows), len(widths)), dtype=np.float64)
    solved: list[int] = []
    unsolved: dict[str, str] = {}
    for column, (address, width) in enumerate(widths.items()):
        held = float(model.get(address))
        arms: list[np.ndarray] = []
        try:
            for value in (held + 0.5 * width, held - 0.5 * width):
                model.set({address: value})
                readings = model.get(rows) if rows else {}
                arms.append(np.array([readings[row] for row in rows], dtype=np.float64))
            model.set({address: held})
        except SOLVE_ERRORS as exc:
            unsolved[address] = f"{error_text(exc)} (while stepping {address})"
            model = build_copy()
            continue
        matrix[:, column] = (arms[0] - arms[1]) / width
        solved.append(column)
    columns = list(widths)
    return ResponseMatrix(
        rows=rows,
        columns=[columns[column] for column in solved],
        matrix=matrix[:, solved],
        unsolved=unsolved,
        row_positions=[place[field(by_address[row], "element")] for row in rows],
        column_positions=[
            place[field(by_address[columns[column]], "element")] for column in solved
        ],
    )
