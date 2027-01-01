"""The pyat engine's plug-in contract.

These functions read a deck -- a lattice file pyAT loads with
``at.load_lattice`` -- and a model's settings and wiring:

* :func:`locate` gives an element's entrance and length along the lattice;
* :func:`prepare` checks the deck against the model's ``pyat`` settings block
  and normalises that block once;
* :func:`start_values` derives each wired channel's start value from the
  deck;
* :func:`describe` says what a wiring record is: its role, the transverse
  plane it steers or reads, and how often it refreshes;
* :func:`describe_input` checks one input's engine block: a turn-by-turn
  ring takes the ``shot``, ``charge`` and ``stored_current`` signals;
* :func:`build` builds the LUME model that serves the wiring;
* :func:`take_inputs` stores a turn-by-turn ring's delivered inputs, and
  :func:`advance`, :func:`client_write`, :func:`next_deadline` and
  :func:`emitted` run its shots: a client write to an ``arm`` record arms its
  monitor, a rise of the ``shot`` input tracks once for the armed monitors,
  and their armed flags drop on the first advance after the arrays are
  drained. On any other ring they do nothing;
* :func:`response_matrix` steps wired correctors and returns the orbit
  response -- or, on a turn-by-turn ring, the first-turn trajectory
  response -- at the wired monitors, naming each corrector whose step has no
  solve;
* :data:`deck_format` says the deck is a pyAT lattice file, and
  :func:`polynomial_kicks` copies a deck so named kick elements carry their
  kicks as dipole polynomials;
* :func:`error_text` gives the one line a failed build or solve reports;
* :func:`undefined` says why a built model has no solve as it stands, and
  which readings have no value meanwhile;
* :func:`readout` turns solved monitor positions into what each monitor
  reports;
* :func:`served_settings` names the files a model's settings state beside
  the deck, so a served view carries them with its copy of the deck.
* :func:`error_variables` names every error a model built from a wiring and
  its settings declares, without building it.

A wiring record is read by key or by attribute: ``id``, ``address``,
``element`` or ``slices`` (each ``element``, ``weight``), the ``engine`` block
in pyAT's words (``attribute``, ``index``, ``axis``) and ``calibration``
(``curve``, ``inverse``). Every refusal is a ``FacilityBuildError`` of kind
``engine-invalid``; a request with no solve raises one of
:data:`SOLVE_ERRORS`. A refusal of an element the deck does not hold exactly
once is an :class:`ElementStop`, whose ``element`` and ``count`` let the build
name the wiring record that asked for it. pyAT, numpy and the LUME models are
imported on first use; lume-pyat's exceptions, which import nothing, at
import.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from lume_pyat.exceptions import AmbiguousElementError, OrbitSolveError, UnknownElementError

from osprey.simulation.engines import pyat_turn_settings as turn_settings
from osprey.simulation.engines.pyat_errors import (
    CIRCUMFERENCE_ERROR,
    ELEMENT_SCOPE,
    ERROR_ELEMENTS_KEY,
    ERROR_SEPARATOR,
    MULTIPOLE_PREFIXES,
    ErrorSlot,
    error_elements,
    error_variables,
    lengthen,
    multipole_attribute,
    multipole_field,
    readout,
)
from osprey_connectors.simulation.engines import (
    NoInverse,
    curve_from_record,
    field,
    to_hardware,
    to_physics,
    wired_channels,
)
from osprey_facility import PYAT_DECK
from osprey_facility.errors import FacilityBuildError
from osprey_facility.wiring_records import described_channel

if TYPE_CHECKING:
    import numpy as np
    from lume.model import LUMEModel

__all__ = [
    "ElementStop",
    "Prepared",
    "REFUSAL_ERRORS",
    "RequestRefused",
    "ResponseMatrix",
    "SOLVE_ERRORS",
    "advance",
    "build",
    "client_write",
    "deck_format",
    "deck_length",
    "element_index",
    "error_text",
    "error_variables",
    "describe",
    "describe_input",
    "emitted",
    "locate",
    "next_deadline",
    "polynomial_kicks",
    "prepare",
    "readout",
    "response_matrix",
    "served_settings",
    "start_values",
    "steered_planes",
    "take_inputs",
    "undefined",
]

#: The deck is a lattice file ``at.load_lattice`` reads.
deck_format = PYAT_DECK

#: The ``pyat`` settings key that makes the model's copy of the deck radiate.
RADIATION_KEY = "radiation"

#: The keys the ``pyat`` settings block may carry.
SETTINGS_KEYS: frozenset[str] = frozenset(
    {
        "solve",
        "twiss_in",
        "rest_mass_gev",
        RADIATION_KEY,
        ERROR_ELEMENTS_KEY,
        turn_settings.BLOCK_KEY,
    }
)

#: The pass-method families :func:`radiate` turns to their radiating twin:
#: ``enable_6d`` keywords, each ``auto``. The cavities, collective effects
#: and quantum diffusion are left as the deck states them.
_RADIATING_PASSES: tuple[str, ...] = (
    "dipole_pass",
    "quadrupole_pass",
    "sextupole_pass",
    "octupole_pass",
    "multipole_pass",
    "wiggler_pass",
)

#: The ``solve`` values, the first one the default.
SOLVES: tuple[str, ...] = ("periodic", "single_pass")

#: The kinds of response :func:`response_matrix` answers, the first one the default.
RESPONSE_KINDS: tuple[str, ...] = ("orbit", "trajectory")

# Stand-in until lume-base states SolveError, the base of every LUME engine's no-solve exception.
#: The exceptions with which this engine says a request has no solve.
SOLVE_ERRORS: tuple[type[Exception], ...] = (OrbitSolveError,)


class RequestRefused(ValueError):
    """A request this engine does not answer: its text names what to change."""


# Stand-in until lume-base states the base of every LUME engine's request refusal.
#: The exceptions with which this engine says a request is not one it answers.
REFUSAL_ERRORS: tuple[type[Exception], ...] = (RequestRefused,)

#: Each ``twiss_in`` key and the lengths it may take; the first length is
#: the one ``prepare`` normalises to.
TWISS_LENGTHS: dict[str, tuple[int, ...]] = {
    "beta": (2,),
    "alpha": (2,),
    "dispersion": (4,),
    "closed_orbit": (6, 4),
}

#: The ``twiss_in`` keys pyAT cannot default.
TWISS_REQUIRED: tuple[str, ...] = ("beta", "alpha")

#: The engine-block attributes that name a property of the whole deck rather
#: than of an element, each with its reader: ``energy`` is the deck energy in
#: electron-volts, pyAT's unit.
DECK_PROPERTIES: dict[str, Callable[[Any], float]] = {
    "energy": lambda lattice: float(lattice.energy),
}

#: The engine-block attributes a record naming no element reads off the
#: solved deck, each with the optics output it reads one plane of.
OPTICS_ATTRIBUTES: dict[str, str] = {"tune": "tunes", "chromaticity": "chromaticity"}

#: The ``axis`` words an optics record may name, each with the plane it reads.
OPTICS_AXES: dict[str, int] = {"x": 0, "y": 1}

#: The plane each ``index`` 0 and 1 names, for a kick and for an optics output.
_INDEX_PLANES: dict[int, str] = {0: "x", 1: "y"}

#: How near, relative to the larger, the two parts of a rolled element's kick
#: are for it to steer no one plane: 0.3 degrees of roll either side of an even
#: split, which only a deck that means an even split comes near.
_EVEN_SPLIT = 0.01

#: The kind of device an element attribute drives, for the attributes that
#: are not a strength's polynomial coefficient.
_ATTRIBUTE_KINDS: dict[str, str] = {
    "KickAngle": "kick",
    "Frequency": "rf",
    "Voltage": "rf",
    "TimeLag": "rf",
}

#: The kind :func:`describe` gives a held input: a further input of a record,
#: a written channel that names no element, no engine attribute and no signal.
INPUT_KIND = "input"

Deck = str | os.PathLike[str]

_NOTHING_ACTIVE: Mapping[str, Any] = MappingProxyType({})


@dataclass(frozen=True)
class Prepared:
    """A model's ``pyat`` settings block, checked against its deck.

    Attributes:
        solve: ``periodic`` or ``single_pass``.
        twiss_in: pyAT's initial conditions, every value a float ndarray and
            ``closed_orbit`` six long (dp = 0 when four were given); ``None``
            when the block states none.
        rest_mass_gev: The particle's rest energy: ``rest_mass_gev`` when the
            block states it, else the deck's particle.
        length_m: The end of the deck's s axis, the axis ``locate`` reports
            on: one pass through the elements as written, never multiplied
            by the deck's periodicity.
        turn_by_turn: The turn-by-turn block, checked and defaulted; ``None``
            on a ring that is not a turn-by-turn ring.
        radiation: Whether the model's copy of the deck is made to radiate
            (:func:`radiate`); ``False`` leaves the deck's own pass methods.
    """

    solve: str
    twiss_in: dict[str, np.ndarray] | None
    rest_mass_gev: float
    length_m: float
    turn_by_turn: turn_settings.TurnSettings | None = None
    radiation: bool = False


@dataclass(frozen=True)
class ResponseMatrix:
    """The response of a model's wired monitors to its stepped correctors.

    The closed-orbit (or single-pass) response for the ``orbit`` kind, the
    first-turn trajectory response for the ``trajectory`` kind. The two kinds
    differ in their rows and in where positions are counted from.

    A position is a lattice element index. For the ``orbit`` kind it is
    counted from the deck's first element, as :func:`element_index` counts.
    For the ``trajectory`` kind it is counted from the injection element,
    ``(index - injection index) mod elements``: the order the bunch meets the
    elements on its first turn, the injection element itself at 0.

    Attributes:
        rows: One address per row, ordered by (position, ``x`` before ``y``).
            For the ``orbit`` kind the wired monitor readbacks, in their
            hardware unit. For the ``trajectory`` kind the monitors' turn-buffer
            records, the wiring signals ``turn_x`` and ``turn_y``, in metres as
            the arrays are.
        columns: The correctors whose two arms solved, in the order asked.
        matrix: One row per address of ``rows`` and one column per corrector
            of ``columns``.
        unsolved: Each corrector whose step has no solve, in the order asked,
            mapped to :func:`error_text` of the failure followed by
            ``(while stepping <address>)``.
        row_positions: The position of each row's monitor element, aligned
            with ``rows``; never falling, and strictly rising within a plane
            that has one record per monitor.
        column_positions: The position of each column's corrector element,
            aligned with ``columns``; a corrector on slices is placed at the
            first of them. In the order asked, so not sorted.
    """

    rows: list[str]
    columns: list[str]
    matrix: np.ndarray
    unsolved: dict[str, str]
    row_positions: list[int] | None = None
    column_positions: list[int] | None = None


@dataclass(frozen=True)
class _Loaded:
    lattice: Any
    indices: dict[str, tuple[int, ...]]
    s_pos: tuple[float, ...]
    length_m: float


def _load(deck: Deck) -> _Loaded:
    path = Path(deck).resolve()
    stat = path.stat()
    return _load_cached(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _load_cached(path: str, mtime_ns: int, size: int) -> _Loaded:
    """Load a deck once per (path, modification time, size) triple."""
    del mtime_ns, size
    import at

    lattice = at.load_lattice(path)
    indices: dict[str, list[int]] = {}
    for index, element in enumerate(lattice):
        indices.setdefault(element.FamName, []).append(index)
    s_pos = lattice.get_s_pos(range(len(lattice)))
    return _Loaded(
        lattice=lattice,
        indices={name: tuple(found) for name, found in indices.items()},
        s_pos=tuple(float(s) for s in s_pos),
        length_m=float(lattice.get_s_pos(len(lattice))[0]),
    )


class ElementStop(FacilityBuildError):
    """An element the deck does not hold exactly once.

    Attributes:
        element: The element's name.
        count: How often the deck holds it: 0 when absent, above 1 when
            repeated.

    ``named_by`` says where the element is named when no wiring record names
    it, and leads the stop's detail.
    """

    def __init__(
        self,
        deck: Deck,
        element: str,
        count: int,
        record_id: str,
        record_kind: str,
        *,
        named_by: str | None = None,
    ) -> None:
        if count == 0:
            detail = f"element {element} is not in the deck"
            remedy = "name an element the deck holds"
        else:
            detail = f"element {element} appears {count} times in the deck"
            remedy = "give the element a unique name in the deck"
        if named_by is not None:
            detail = f"{named_by}: {detail}"
        super().__init__(
            "engine-invalid",
            record_id,
            [str(deck)],
            remedy,
            record_kind=record_kind,
            detail=detail,
        )
        self.element = element
        self.count = count


def _model_id(deck: Deck, model: str | None) -> str:
    return model if model is not None else Path(deck).stem


def _stop(
    deck: Deck, record_id: str, record_kind: str, detail: str, remedy: str
) -> FacilityBuildError:
    return FacilityBuildError(
        "engine-invalid", record_id, [str(deck)], remedy, record_kind=record_kind, detail=detail
    )


def _element_index(
    loaded: _Loaded, deck: Deck, element: str, record_id: str, record_kind: str
) -> int:
    found = loaded.indices.get(element, ())
    if len(found) != 1:
        raise ElementStop(deck, element, len(found), record_id, record_kind)
    return found[0]


def locate(deck: Deck, element: str, *, model: str | None = None) -> tuple[float, float]:
    """Return an element's entrance and length along the deck.

    Args:
        deck: The lattice file.
        element: The element's name (``FamName``), unique in the deck.
        model: The model name the stop names; the deck's file stem when
            omitted.

    Returns:
        ``(s_entrance_m, length_m)``.

    Raises:
        ElementStop: ``engine-invalid`` when the element is absent from the
            deck or named more than once.
    """
    loaded = _load(deck)
    index = _element_index(loaded, deck, element, _model_id(deck, model), "model")
    return loaded.s_pos[index], float(loaded.lattice[index].Length)


def element_index(deck: Deck, element: str, *, model: str | None = None) -> int:
    """Return an element's index in the deck's lattice, its place in ring order.

    Co-located elements (a monitor and a corrector at one ``s``) differ here
    where :func:`locate` places them together.

    Args:
        deck: The lattice file.
        element: The element's name (``FamName``), unique in the deck.
        model: The model name the stop names; the deck's file stem when
            omitted.

    Returns:
        The element's index, counted from the deck's first element.

    Raises:
        ElementStop: ``engine-invalid`` when the element is absent from the
            deck or named more than once.
    """
    return _element_index(_load(deck), deck, element, _model_id(deck, model), "model")


def deck_length(deck: Deck, *, model: str | None = None) -> float:
    """Return the length of the deck's lattice, in metres: a ring's circumference.

    Args:
        deck: The lattice file.
        model: The model the deck serves; accepted for the plug-in contract's
            shape, no stop names it.
    """
    del model
    return _load(deck).length_m


def _normalise_twiss(twiss: Any, deck: Deck, model_id: str) -> dict[str, np.ndarray]:
    import numpy as np

    if not isinstance(twiss, Mapping):
        raise _stop(
            deck,
            model_id,
            "model",
            "settings key pyat.twiss_in is not a map",
            "state twiss_in as a map of beta, alpha, dispersion, closed_orbit",
        )
    unknown = sorted(set(twiss) - set(TWISS_LENGTHS))
    if unknown:
        raise _stop(
            deck,
            model_id,
            "model",
            f"settings key pyat.twiss_in carries unknown keys {', '.join(unknown)}",
            "use only beta, alpha, dispersion, closed_orbit",
        )
    missing = [key for key in TWISS_REQUIRED if key not in twiss]
    if missing:
        raise _stop(
            deck,
            model_id,
            "model",
            f"settings key pyat.twiss_in lacks {', '.join(missing)}",
            "state beta and alpha in twiss_in",
        )
    normalised: dict[str, np.ndarray] = {}
    for key, lengths in TWISS_LENGTHS.items():
        raw = twiss.get(key)
        if raw is None:
            normalised[key] = np.zeros(lengths[0])
            continue
        try:
            values = np.asarray(raw, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            values = None
        if values is None or values.size not in lengths or not np.all(np.isfinite(values)):
            wanted = " or ".join(str(n) for n in sorted(lengths))
            raise _stop(
                deck,
                model_id,
                "model",
                f"settings key pyat.twiss_in.{key} must be {wanted} finite numbers",
                f"give twiss_in.{key} {wanted} numbers",
            )
        if values.size < lengths[0]:
            values = np.concatenate([values, np.zeros(lengths[0] - values.size)])
        normalised[key] = values
    return normalised


def prepare(deck: Deck, settings: Any, *, model: str | None = None) -> Prepared:
    """Check a deck against a model's settings and normalise the ``pyat`` block.

    Args:
        deck: The lattice file.
        settings: The model's settings, ``{pyat: {solve?, twiss_in?,
            rest_mass_gev?, radiation?, error_elements?, turn_by_turn?}}``,
            or ``None``.
        model: The model name the stop names; the deck's file stem when
            omitted.

    Returns:
        The normalised block and the deck's length.

    Raises:
        FacilityBuildError: ``engine-invalid`` for an unknown settings key or
            ``solve`` value, repeated monitor names, a periodic deck holding a
            cavity without longitudinal motion, ``single_pass`` without
            ``twiss_in``, ``twiss_in`` on a periodic model, a ``twiss_in``
            value of the wrong length, a
            ``rest_mass_gev`` that is not a finite non-negative number, a
            ``radiation`` that is not ``true`` or ``false`` or is ``true`` on
            a ``single_pass`` model, or an
            ``error_elements`` list that is malformed, names an element
            twice, or states ``multipoles`` on an element with no polynomial;
            or a ``turn_by_turn`` block :func:`pyat_turn_settings.normalise`
            refuses.
        ElementStop: an ``error_elements`` item or the ``turn_by_turn``
            injection element names an element the deck does not hold
            exactly once.
    """
    import at

    model_id = _model_id(deck, model)
    block = field(settings, "pyat")
    if block is None:
        block = {}
    if not isinstance(block, Mapping):
        raise _stop(
            deck,
            model_id,
            "model",
            "settings key pyat is not a map",
            "state the pyat settings as a map",
        )
    unknown = sorted(set(block) - SETTINGS_KEYS)
    if unknown:
        raise _stop(
            deck,
            model_id,
            "model",
            f"settings key pyat carries unknown keys {', '.join(unknown)}",
            f"use only solve, twiss_in, rest_mass_gev, {RADIATION_KEY}, {ERROR_ELEMENTS_KEY}, "
            f"{turn_settings.BLOCK_KEY}",
        )
    solve = block.get("solve", SOLVES[0])
    if solve not in SOLVES:
        raise _stop(
            deck,
            model_id,
            "model",
            f"settings key pyat.solve is {solve!r}",
            "set solve to periodic or single_pass",
        )

    loaded = _load(deck)
    lattice = loaded.lattice
    monitor_names: dict[str, int] = {}
    for element in lattice:
        if isinstance(element, at.Monitor):
            monitor_names[element.FamName] = monitor_names.get(element.FamName, 0) + 1
    repeated = sorted(name for name, count in monitor_names.items() if count > 1)
    if repeated:
        raise _stop(
            deck,
            model_id,
            "model",
            f"monitor names repeat in the deck: {', '.join(repeated)}",
            "give every monitor a unique name in the deck",
        )
    if solve == "periodic":
        frozen = sorted(
            {
                element.FamName
                for element in lattice
                if isinstance(element, at.RFCavity) and not element.longt_motion
            }
        )
        if frozen:
            raise _stop(
                deck,
                model_id,
                "model",
                f"cavity {', '.join(frozen)} has no longitudinal motion in a periodic deck",
                "give the cavity a longitudinal pass method such as RFCavityPass",
            )

    twiss = block.get("twiss_in")
    if twiss is not None and solve == "periodic":
        raise _stop(
            deck,
            model_id,
            "model",
            "settings key pyat.twiss_in is set on a periodic model",
            "remove twiss_in or set solve to single_pass",
        )
    if twiss is None and solve == "single_pass":
        raise _stop(
            deck,
            model_id,
            "model",
            "settings key pyat.twiss_in is required when solve is single_pass",
            "state twiss_in with beta and alpha",
        )
    twiss_in = None if twiss is None else _normalise_twiss(twiss, deck, model_id)

    rest_mass = block.get("rest_mass_gev")
    if rest_mass is None:
        rest_mass_gev = float(lattice.particle.rest_energy) / 1e9
    else:
        if (
            isinstance(rest_mass, bool)
            or not isinstance(rest_mass, int | float)
            or not math.isfinite(rest_mass)
            or rest_mass < 0
        ):
            raise _stop(
                deck,
                model_id,
                "model",
                f"settings key pyat.rest_mass_gev is {rest_mass!r}",
                "give rest_mass_gev as a finite non-negative number",
            )
        rest_mass_gev = float(rest_mass)
    radiation = block.get(RADIATION_KEY, False)
    if not isinstance(radiation, bool):
        raise _stop(
            deck,
            model_id,
            "model",
            f"settings key pyat.{RADIATION_KEY} is {radiation!r}",
            f"set {RADIATION_KEY} to true or false",
        )
    if radiation and solve == "single_pass":
        raise _stop(
            deck,
            model_id,
            "model",
            f"settings key pyat.{RADIATION_KEY} is set on a single_pass model",
            f"remove {RADIATION_KEY}; write the radiating pass methods into the deck instead",
        )
    _check_error_elements(loaded, deck, settings, model_id)
    return Prepared(
        solve=solve,
        twiss_in=twiss_in,
        rest_mass_gev=rest_mass_gev,
        length_m=loaded.length_m,
        turn_by_turn=_turn_block(loaded, deck, settings, model_id),
        radiation=radiation,
    )


def radiate(lattice: Any) -> None:
    """Give every magnet of ``lattice`` its radiating pass method, in place.

    Bends, quadrupoles, sextupoles, octupoles, higher multipoles and wigglers
    take pyAT's radiating twin of the pass method they have
    (``...Pass`` to ``...RadPass``). The cavities keep theirs, an element
    with no radiating twin (a corrector, a drift) is left alone, and one that
    already radiates stays as it is. The radiation is the classical energy
    loss: no quantum diffusion element is added.

    Args:
        lattice: The model's own copy of the deck.
    """
    lattice.enable_6d(
        cavity_pass=None,
        collective_pass=None,
        diffusion_pass=None,
        **dict.fromkeys(_RADIATING_PASSES, "auto"),
    )


def _setting_overrides(entry: Mapping[str, Any], active: Mapping[str, Any]) -> dict[str, Any]:
    """A setting's ``value_range`` and its active scenario's value as its default."""
    overrides: dict[str, Any] = {}
    if "value_range" in entry:
        overrides["value_range"] = tuple(entry["value_range"])
    address = str(entry["address"])
    if address in active:
        value = active[address]
        if (labels := turn_settings.switch_labels(entry)) is not None:
            value = turn_settings.switch_number(value, labels)
        overrides["default_value"] = float(value)
    return overrides


def _turn_block(
    loaded: _Loaded, deck: Deck, settings: Any, model_id: str
) -> turn_settings.TurnSettings | None:
    """The model's turn-by-turn block, its injection element looked up in the deck."""

    def index_of(element: str) -> int:
        found = loaded.indices.get(element, ())
        if len(found) != 1:
            raise ElementStop(
                deck,
                element,
                len(found),
                model_id,
                "model",
                named_by=f"settings key pyat.{turn_settings.BLOCK_KEY}.injection_element",
            )
        return found[0]

    def select(selector: str, value: Any) -> tuple[int, ...]:
        import at

        lattice = loaded.lattice
        lengths = [float(getattr(element, "Length", 0.0)) for element in lattice]
        if selector == "element":
            found: tuple[int, ...] = loaded.indices.get(value, ())
            what = f"element {value}"
        elif selector == "class":
            kind = getattr(at, value, None)
            if not (isinstance(kind, type) and issubclass(kind, at.Element)):
                raise ValueError(f"class {value} is no element class of pyAT")
            found = tuple(
                index
                for index, element in enumerate(lattice)
                if isinstance(element, kind) and lengths[index] > 0.0
            )
            what = f"class {value}"
        else:
            start, end = value
            if end > loaded.length_m:
                raise ValueError(
                    f"s range [{start:g}, {end:g}] ends beyond the deck's {loaded.length_m:g} m"
                )
            found = tuple(
                index
                for index, length in enumerate(lengths)
                if length > 0.0 and start <= loaded.s_pos[index] + length / 2.0 <= end
            )
            what = f"s range [{start:g}, {end:g}]"
        if not found:
            raise ValueError(f"{what} selects no element of the deck")
        return found

    return turn_settings.normalise(settings, str(deck), model_id, index_of, select)


def _check_error_elements(loaded: _Loaded, deck: Deck, settings: Any, model_id: str) -> None:
    """Hold the settings' ``error_elements`` list to its shape and to the deck.

    Raises:
        FacilityBuildError: ``engine-invalid`` for a malformed list, an
            element named twice, or ``multipoles`` on an element that carries
            no ``PolynomB`` or ``PolynomA``.
        ElementStop: a declared element is absent from the deck or repeated
            in it.
    """
    key = f"settings key pyat.{ERROR_ELEMENTS_KEY}"
    declared, problems = error_elements(settings)
    if problems:
        raise _stop(
            deck,
            model_id,
            "model",
            problems[0],
            f"state {ERROR_ELEMENTS_KEY} as a list of {{element: <name>, multipoles: "
            "true|false}, each element once",
        )
    for element, multipoles in declared.items():
        found = loaded.indices.get(element, ())
        if len(found) != 1:
            raise ElementStop(deck, element, len(found), model_id, "model", named_by=key)
        if not multipoles:
            continue
        missing = [
            attribute
            for attribute in MULTIPOLE_PREFIXES.values()
            if not hasattr(loaded.lattice[found[0]], attribute)
        ]
        if missing:
            raise _stop(
                deck,
                model_id,
                "model",
                f"{key} states multipoles on element {element}, which carries no "
                f"{' or '.join(missing)}",
                f"drop multipoles from {element}, or name an element with polynomials",
            )


def _read_element(loaded: _Loaded, deck: Deck, record: Any, record_id: str) -> float | None:
    """A record's physics start value: its first element's attribute over the first weight.

    A slice's ``factor`` is no part of it: the deck states the design, and the
    factor is what the magnet makes of it.
    """
    from osprey.simulation.engines.pyat_variables import slice_factors

    try:
        slice_factors(record)
    except ValueError as refused:
        detail = str(refused).partition(": ")[2]
        stated, _, remedy = detail.partition("; ")
        raise _stop(deck, record_id, "wiring", stated, remedy) from None
    slices = field(record, "slices")
    if slices:
        first = slices[0]
        element = field(first, "element")
        weight = field(first, "weight")
        weight = 1.0 if weight is None else float(weight)
    else:
        element = field(record, "element")
        weight = 1.0
    block = field(record, "engine")
    attribute = field(block, "attribute")
    if element is None:
        reader = DECK_PROPERTIES.get(attribute) if isinstance(attribute, str) else None
        return None if reader is None else reader(loaded.lattice)
    index = _element_index(loaded, deck, element, record_id, "wiring")
    if attribute is None:
        raise _stop(
            deck,
            record_id,
            "wiring",
            "the engine block names no attribute to read a start value from",
            "name the element attribute in the engine block",
        )
    raw = getattr(loaded.lattice[index], attribute, None)
    if raw is None:
        raise _stop(
            deck,
            record_id,
            "wiring",
            f"element {element} has no attribute {attribute}",
            "name an attribute the element carries",
        )
    position = field(block, "index")
    try:
        value = float(raw[int(position)]) if position is not None else float(raw)
    except (IndexError, TypeError, ValueError):
        raise _stop(
            deck,
            record_id,
            "wiring",
            f"element {element} attribute {attribute} index {position} does not hold a number",
            "give the index of one number in the attribute",
        ) from None
    return value / weight


#: What a monitor's and a setpoint's way back to hardware units serves, as a
#: stop names it.
_SERVE_READING = "serve the reading"
_DERIVE_START = "derive the start value"


def _hardware(
    physics: float, calibration: Any, deck: Deck, record_id: str, purpose: str = _DERIVE_START
) -> float:
    curve = curve_from_record(field(calibration, "curve"))
    inverse = curve_from_record(field(calibration, "inverse"))
    try:
        return to_hardware(curve, inverse, physics)
    except NoInverse as missing:
        if missing.reason == "table":
            raise _stop(
                deck,
                record_id,
                "wiring",
                f"a table calibration has no inverse to {purpose}",
                "add calibration.inverse",
            ) from None
        raise _stop(
            deck,
            record_id,
            "wiring",
            "the linear calibration's gain is 0, so it has no inverse",
            "give the calibration a non-zero gain",
        ) from None


def start_values(
    deck: Deck,
    wiring: Iterable[Any],
    settings: Any,
    *,
    readbacks: Mapping[str, str | None] | None = None,
    value_types: Mapping[str, str] | None = None,
    shapes: Mapping[str, Iterable[int]] | None = None,
) -> dict[str, float | list[float]]:
    """Derive each wired channel's start value from the deck.

    A setpoint's value is its first slice's element attribute (the
    ``element`` when the record has no slices) divided by that slice's
    weight, or, for a record naming no element whose engine attribute is one
    of :data:`DECK_PROPERTIES`, that property of the deck; it is mapped to
    hardware through ``calibration.inverse`` when present, else through the
    algebraic inverse of a ``linear`` curve; with no calibration the physics
    value is the hardware value. A turn-by-turn record (its engine block names
    a ``signal``) starts at its signal's value: a turn array as
    ``trigger_sample + turns`` zeros, ``rf_switch`` at 1 (on), every other
    signal at 0. A readback takes its paired setpoint's value
    when that setpoint is in ``wiring``, else zero. The built model serves a
    readback from the setpoint record on its elements, attribute and index,
    whatever weights that setpoint states, and two readbacks start there: one stating another calibration
    than that setpoint takes the setpoint's physics value through its own (a
    readback of a deck property such as ``energy`` takes the value of that
    setpoint's curve at the setpoint's start value), and
    one ``readbacks`` maps to no setpoint (no setpoint names it as its pair, or
    the simulation does not follow the pair) takes it through the setpoint's
    (a readback of a deck property takes that setpoint's start value itself).
    A waveform readback wired to a whole optics output starts as one zero per
    plane. A held input (a further input of some record, naming no
    element, no engine attribute and no signal) starts at 0. Any other record
    that names no element has no start value in the deck and is left out.

    Args:
        deck: The lattice file.
        wiring: The model's wiring records.
        settings: The model's settings; only the ``turn_by_turn`` block is
            read.
        readbacks: Each readback address among the records, mapped to the
            address of its paired setpoint or ``None``; every other record is
            a setpoint.
        value_types: Each wired channel's ``value_type``; an address it
            does not name is float. pyat drives float channels only, but for
            a readback wired to a whole optics output.
        shapes: Each wired waveform channel's ``shape``; a readback wired to
            a whole optics output is as long as the deck has planes.

    Returns:
        ``{address: value}`` sorted by address.

    Raises:
        FacilityBuildError: ``engine-invalid`` naming the wiring id for the
            first record, in record order, whose channel is a non-float
            setpoint, or a non-float readback that is not a waveform reading
            an optics output (raised before the deck is read); for an element
            absent from or repeated in the deck (an ``ElementStop``), an
            unreadable attribute, or a setpoint's or monitor's (a record whose
            engine block names an ``axis``) table calibration without an
            inverse or linear gain of 0, and the same of a readback stating
            its own calibration; for a readback of a deck property whose own
            calibration states an ``energy_scaling`` other than ``none``; for
            a waveform readback that names an
            ``axis`` or ``index``, or whose shape is not the deck's planes;
            for a turn-by-turn record on a ring whose settings state no
            ``turn_by_turn`` block, a turn array that is not a waveform of
            shape ``[trigger_sample + turns]``, any other turn-by-turn record
            of a type :func:`pyat_turn_settings.value_types` does not name for
            its signal, or a monitor signal whose element is not a
            monitor (an ``ElementStop`` when the deck does not hold it once);
            naming the model, for a ``turn_by_turn`` block
            :func:`pyat_turn_settings.normalise` refuses, or one whose
            ``levels`` state a level for an element no turn array is wired
            to; for a readback that names a setpoint's elements with weights
            other than that setpoint's.
    """
    readbacks = readbacks or {}
    value_types = value_types or {}
    records = wired_channels(wiring)
    turn_records = [record for record in records if turn_settings.signal_of(record) is not None]
    records = [record for record in records if turn_settings.signal_of(record) is None]
    _check_turn_types(deck, turn_records, settings, value_types)
    _check_single_settings(deck, turn_records)
    for record in records:
        address = field(record, "address")
        value_type = value_types.get(address, "float")
        whole = value_type == "waveform" and address in readbacks and _reads_an_output(record)
        if value_type != "float" and not whole:
            raise _stop(
                deck,
                field(record, "id") or address,
                "wiring",
                f"{address} is {value_type}; pyat drives float channels only",
                "wire a float channel, or leave the channel unwired",
            )
    from osprey.simulation.engines.pyat_model import tune_planes

    loaded = _load(deck)
    planes = tune_planes(loaded.lattice)
    whole_outputs: set[str] = set()
    for record in records:
        address = field(record, "address")
        if value_types.get(address, "float") == "waveform":
            _check_whole_output(record, (shapes or {}).get(address, ()), deck, planes)
            whole_outputs.add(address)
    values: dict[str, float | list[float]] = {}
    pending: list[str] = []
    summed = _summed(records)
    setpoints: dict[tuple[Any, ...], list[Any]] = {}
    for record in records:
        if field(record, "address") not in readbacks:
            setpoints.setdefault(_target(record), []).append(record)
    through: dict[str, tuple[Any, Any, Any]] = {}
    for record in records:
        address = field(record, "address")
        record_id = field(record, "id") or address
        if field(field(record, "engine"), "axis") is not None:
            _hardware(0.0, field(record, "calibration"), deck, record_id, _SERVE_READING)
        pair = readbacks.get(address)
        if address in readbacks and pair != address:
            pending.append(address)
            try:
                driver = _driver(record, setpoints)
            except _Unpaired as unpaired:
                raise _stop(deck, record_id, "wiring", unpaired.detail, unpaired.remedy) from None
            if driver is None:
                continue
            if not _states_its_own_calibration(record, driver):
                if pair is None:
                    # Followed from no setpoint by the channels, and still the
                    # readback of the setpoint on its target: it starts where
                    # the model serves it, on that setpoint's own way back.
                    through[address] = (driver, driver, _DERIVE_START)
                continue
            if not _names_element(record) and (
                scaled := _scaled_on_a_deck_property(record, driver)
            ):
                raise _stop(deck, record_id, "wiring", f"{address} {scaled}", _SCALED_REMEDY)
            through[address] = (record, driver, _SERVE_READING)
            continue
        if address in summed and _is_input(record):
            values[address] = 0.0
            continue
        physics = _read_element(loaded, deck, record, record_id)
        if physics is None:
            continue
        values[address] = _hardware(physics, field(record, "calibration"), deck, record_id)
    for address in pending:
        pair = readbacks[address]
        if address in whole_outputs:
            values[address] = [0.0] * planes
        elif address in through:
            back, driver, purpose = through[address]
            held = values[field(driver, "address")]
            if back is driver and not _names_element(driver):
                # A deck property's setpoint is read back at the value it holds.
                values[address] = held
                continue
            physics = to_physics(_stated_calibration(driver)[0], float(held))  # type: ignore[arg-type]
            values[address] = _hardware(
                physics, field(back, "calibration"), deck, field(back, "id") or address, purpose
            )
        else:
            values[address] = values.get(pair, 0.0) if pair is not None else 0.0
    values.update(
        _turn_start_values(loaded, deck, turn_records, settings, shapes or {}, value_types)
    )
    return dict(sorted(values.items()))


def _check_turn_types(
    deck: Deck, records: list[Any], settings: Any, value_types: Mapping[str, str]
) -> None:
    """Refuse turn-by-turn records on a ring without the block, or of the wrong value type.

    Raised before the deck is read, in record order.
    """
    for record in records:
        address = field(record, "address")
        record_id = str(field(record, "id") or address)
        signal = turn_settings.signal_of(record)
        if not turn_settings.is_turn_by_turn(settings):
            raise _stop(
                deck,
                record_id,
                "wiring",
                f"{address} carries signal {signal}, but the model's settings state no "
                f"pyat.{turn_settings.BLOCK_KEY} block",
                f"state pyat.{turn_settings.BLOCK_KEY} with the injection_element, "
                "or unwire the record",
            )
        value_type = value_types.get(address, "float")
        if signal in turn_settings.ARRAY_SIGNALS and value_type != "waveform":
            raise _stop(
                deck,
                record_id,
                "wiring",
                f"{address} is {value_type}; a turn array is a waveform",
                "wire the channel as a waveform of trigger_sample + turns samples",
            )
        allowed = turn_settings.value_types(str(signal))
        if value_type not in allowed:
            raise _stop(
                deck,
                record_id,
                "wiring",
                f"{address} is {value_type}; signal {signal} drives "
                f"{' and '.join(allowed)} channels only",
                f"wire a {' or '.join(allowed)} channel, or leave the channel unwired",
            )


def _check_single_settings(deck: Deck, records: list[Any]) -> None:
    """Refuse a shot fault that would hold for nothing, and a second record of a single setting.

    A shot fault is one per element, the delivery delay and the turns a shot
    tracks one per model.

    Raised before the deck is read, in record order.
    """
    reads = turn_settings.MONITOR_SIGNALS | {turn_settings.ELEMENT_CHARGE}
    shot = {
        field(record, "element") for record in records if turn_settings.signal_of(record) in reads
    }
    held: dict[tuple[str, Any], str] = {}
    for record in records:
        signal = turn_settings.signal_of(record)
        if signal not in (
            turn_settings.SHOT_FAULT,
            turn_settings.DELIVERY_DELAY,
            turn_settings.SHOT_TURNS,
        ):
            continue
        address, element = str(field(record, "address")), field(record, "element")
        record_id = str(field(record, "id") or address)
        if signal == turn_settings.SHOT_FAULT and element not in shot:
            raise _stop(
                deck,
                record_id,
                "wiring",
                f"{address} carries signal {signal} for {element}, which "
                "neither a monitor record nor an element_charge record names",
                "wire the monitor's records or the element's charge, or unwire the fault",
            )
        if (signal, element) in held:
            raise _stop(
                deck,
                record_id,
                "wiring",
                f"{held[signal, element]} and {address} both carry signal {signal}"
                + ("" if element is None else f" for {element}"),
                f"unwire {address}",
            )
        held[signal, element] = address


def _turn_start_values(
    loaded: _Loaded,
    deck: Deck,
    records: list[Any],
    settings: Any,
    shapes: Mapping[str, Iterable[int]],
    value_types: Mapping[str, str],
) -> dict[str, float | list[float]]:
    """Each turn-by-turn record's start value, checking its monitor and its array length."""
    import at

    if not records:
        return {}
    model_id = _model_id(deck, None)
    block = _turn_block(loaded, deck, settings, model_id)
    assert block is not None  # _check_turn_types refused every record on a ring without it
    values: dict[str, float | list[float]] = {}
    for record in records:
        address = field(record, "address")
        record_id = str(field(record, "id") or address)
        signal = str(turn_settings.signal_of(record))
        if signal in turn_settings.MONITOR_SIGNALS:
            element = field(record, "element")
            index = _element_index(loaded, deck, element, record_id, "wiring")
            if not isinstance(loaded.lattice[index], at.Monitor):
                raise _stop(
                    deck,
                    record_id,
                    "wiring",
                    f"{address} carries signal {signal}, but element {element} is not a monitor",
                    "name a monitor element of the deck",
                )
        elif signal in ("stored", turn_settings.ELEMENT_CHARGE) and (
            field(record, "element") is not None
        ):
            _element_index(loaded, deck, field(record, "element"), record_id, "wiring")
        elif signal == turn_settings.PULSED_KICK:
            from osprey.simulation.engines.pyat_turns import applies_kick_angle

            element = field(record, "element")
            index = _element_index(loaded, deck, element, record_id, "wiring")
            if not applies_kick_angle(loaded.lattice[index]):
                raise _stop(
                    deck,
                    record_id,
                    "wiring",
                    f"{address} carries signal {signal}, but element {element} applies no "
                    "kick angle",
                    "name a corrector or a magnet element of the deck, not a drift or a marker",
                )
        elif signal == turn_settings.SHOT_TURNS:
            try:
                turn_settings.shot_turns_start(record, block.turns)
            except ValueError as error:
                raise _stop(
                    deck,
                    record_id,
                    "wiring",
                    str(error),
                    f"state a start from 1 to {block.turns}, or none for {block.turns}",
                ) from None
        if signal in turn_settings.ARRAY_SIGNALS:
            shape = list(shapes.get(address, ()))
            if shape != [block.samples]:
                raise _stop(
                    deck,
                    record_id,
                    "wiring",
                    f"{address} is a turn array of shape {shape}; it holds "
                    f"{block.samples} samples, trigger_sample {block.trigger_sample} + turns "
                    f"{block.turns}"
                    + ("" if block.samples == block.trigger_sample + block.turns else " or more"),
                    f"declare the channel's shape as [{block.samples}]",
                )
        values[address] = turn_settings.start_value(
            signal, block, record, value_types.get(address, "float")
        )
    read = {
        str(field(record, "element"))
        for record in records
        if turn_settings.signal_of(record) in turn_settings.ARRAY_SIGNALS
    }
    for element, _ in block.levels:
        if element not in read:
            key = f"pyat.{turn_settings.BLOCK_KEY}.{turn_settings.LEVELS_KEY}"
            raise _stop(
                deck,
                model_id,
                "model",
                f"settings key {key} states a level for {element}, but no turn array "
                "is wired to that element",
                "name the deck element of a monitor whose turn arrays are wired, or drop the level",
            )
    return values


def _reads_an_output(record: Any) -> bool:
    """Whether a record reads an optics output: no element, an optics attribute."""
    return (
        field(record, "element") is None
        and not field(record, "slices")
        and field(field(record, "engine"), "attribute") in OPTICS_ATTRIBUTES
    )


def _check_whole_output(record: Any, shape: Iterable[int], deck: Deck, planes: int) -> None:
    """Refuse a waveform record that does not read the whole of its optics output.

    A waveform names neither ``axis`` nor ``index``, and its ``shape`` is the
    deck's number of planes.

    Raises:
        FacilityBuildError: ``engine-invalid`` naming the record otherwise.
    """
    block = field(record, "engine")
    axis = field(block, "axis")
    index = field(block, "index")
    shape = list(shape)
    if axis is None and index is None and shape == [planes]:
        return
    address = field(record, "address")
    raise _stop(
        deck,
        str(field(record, "id") or address),
        "wiring",
        f"{address} is a waveform naming axis {axis!r}, index {index!r} and shape {shape}; "
        f"a waveform reads the whole of {field(block, 'attribute')} on the deck's {planes} planes",
        f"wire the waveform with no axis or index and shape [{planes}]",
    )


def describe(wiring_record: Any) -> Mapping[str, Any]:
    """Say what a wiring record is, in words that name no engine attribute.

    The description reads the record alone, never the deck:

    * ``direction: write`` is a ``setpoint``;
    * a read naming an element (or slices) with an engine ``axis`` and no
      ``attribute`` is a ``monitor``, its plane the axis;
    * a read naming an element (or slices) and an engine ``attribute`` is a
      ``readback``;
    * a read naming no element is a ``readback`` of a deck property such as
      ``energy``, else an ``output`` of the tunes or the chromaticity, its
      plane the ``axis``, else the ``index`` (0 is ``x``, 1 is ``y``); a
      whole-output waveform has no plane.

    A record whose engine block names a ``signal`` is a turn-by-turn record,
    described by :func:`pyat_turn_settings.describe_signal`: ``arm``,
    ``rf_switch``, ``pilot_tone``, ``stored``, ``shot_turns`` and the injected beam's
    ``offset_<coordinate>`` and ``mismatch_<plane>`` are setpoints refreshing
    ``pass``; ``armed``, ``armed_word``, ``record_count``, ``turn_x``,
    ``turn_y``, ``turn_sum``, ``element_charge`` and the shot read-outs
    (``turns_tracked``, ``turns_survived``, ``monitors_reached``,
    ``shot_status``) are outputs refreshing ``event``; none has a plane, and
    the kind is the signal.

    A setpoint naming no element, no engine attribute and no signal is the
    input of a sum: its kind is ``input`` and it has no plane. A record's
    further inputs are no part of its description.

    A setpoint or readback has a plane only when it steers one: ``KickAngle``
    index 0 is ``x`` and index 1 is ``y``. A chromaticity output refreshes
    ``periodic``, published by the periodic solve alone; every other record
    refreshes ``pass``, with each write's solve.

    The ``kind`` is the device a setpoint or readback drives or reads back:
    ``kick`` for ``KickAngle``, ``rf`` for ``Frequency``, ``energy`` for the
    deck energy, ``strength`` for any other element attribute. A monitor's
    kind is ``monitor``; an optics output has none.

    Args:
        wiring_record: One wiring record, read by key or by attribute.

    Returns:
        ``{role, plane, refresh, kind}``: ``role`` one of ``setpoint``,
        ``readback``, ``monitor``, ``output``; ``plane`` ``x``, ``y`` or
        ``None``; ``refresh`` ``pass``, ``periodic`` or ``event``; ``kind``
        one of ``kick``, ``strength``, ``rf``, ``energy``, ``monitor``, a
        turn-by-turn signal, or ``None``.

    Raises:
        ValueError: naming the record's address, for a record none of the
            rules describes, or a turn-by-turn record wired against its
            signal's rules.
    """
    wiring_record = described_channel(wiring_record)
    if turn_settings.signal_of(wiring_record) is not None:
        return turn_settings.describe_signal(wiring_record)
    block = field(wiring_record, "engine")
    attribute = field(block, "attribute")
    if field(wiring_record, "direction") == "write":
        if _is_input(wiring_record):
            return _description("setpoint", None, INPUT_KIND)
        return _description("setpoint", _steered_plane(block), _setting_kind(wiring_record))
    if _names_element(wiring_record):
        if _is_monitor_reading(wiring_record):
            axis = field(block, "axis")
            return _description("monitor", axis if axis in OPTICS_AXES else None, "monitor")
        if attribute is not None:
            return _description("readback", _steered_plane(block), _setting_kind(wiring_record))
    elif attribute in DECK_PROPERTIES:
        return _description("readback", None, _setting_kind(wiring_record))
    elif attribute in OPTICS_ATTRIBUTES:
        refresh = "periodic" if OPTICS_ATTRIBUTES[attribute] == "chromaticity" else "pass"
        return _description("output", _output_plane(block), None, refresh)
    raise ValueError(
        f"{field(wiring_record, 'address')} is no setpoint, monitor, readback or optics output"
    )


def steered_planes(deck: Deck, wiring: Iterable[Any]) -> dict[str, str | None]:
    """The plane each kick acts in where the deck's roll turns it out of its own.

    :func:`describe` states a kick's own axis, ``KickAngle`` index 0 ``x`` and
    index 1 ``y``. The kick of a rolled element leaves it turned by the
    element's exit rotation ``R2``: a quarter turn steers the other plane.
    The plane is the one that takes the larger part of the kick: the element's
    own axis up to a roll of 45 degrees and the other beyond it. That holds for
    a corrector and for a bend of any strength rolled with its reference frame,
    one that bends out of the plane. A bend rolled as an alignment error
    (``tilt``, the frame level) carries its own angle in ``R2``, so its coils
    change later and not together: index 0 at 45.6 and index 1 at 45.3 degrees
    on a bend of 0.3 rad, at 52.6 and 48.7 on one of 1 rad. In between both
    steer ``x``. A kick whose two parts are equal within :data:`_EVEN_SPLIT` steers no one
    plane. The parts of a kick over several elements are summed by the size of
    each element's weight; one whose every weight is zero kicks in neither
    plane and keeps its own. Only the element's own rotation is read: a kick
    turned by separate elements around it keeps the plane :func:`describe`
    states.

    Args:
        deck: The lattice file.
        wiring: The model's wiring records, each element once in the deck.

    Returns:
        ``{record id: plane}`` for each record whose plane is not the one
        :func:`describe` states, ``None`` for one that steers no one plane.

    Raises:
        ElementStop: ``engine-invalid`` when a kicked element is absent from
            the deck or named more than once.
    """
    loaded = _load(deck)
    turned: dict[str, str | None] = {}
    for record in wiring:
        block = field(record, "engine")
        own = _steered_plane(block)
        if own is None:
            continue
        axis = int(field(block, "index"))
        record_id = str(field(record, "id"))
        parts = [0.0, 0.0]
        for element, weight in zip(_target(record)[0], _weights(record), strict=True):
            index = _element_index(loaded, deck, element, record_id, "wiring")
            horizontal, vertical = _turned_kick(loaded.lattice[index], axis)
            parts[0] += abs(weight * horizontal)
            parts[1] += abs(weight * vertical)
        if not any(parts):
            continue
        if math.isclose(*parts, rel_tol=_EVEN_SPLIT):
            turned[record_id] = None
        elif (plane := _INDEX_PLANES[parts.index(max(parts))]) != own:
            turned[record_id] = plane
    return turned


def _turned_kick(element: Any, axis: int) -> tuple[float, float]:
    """A unit kick along an element's own ``axis``, as horizontal and vertical parts outside it."""
    rotation = getattr(element, "R2", None)
    if rotation is None:
        return (1.0, 0.0) if axis == 0 else (0.0, 1.0)
    # R2 turns (x, x', y, y', ...) from the element's axes to the deck's.
    column = 2 * axis + 1
    return float(rotation[1][column]), float(rotation[3][column])


def served_settings(settings: Any, carry: Callable[[str], str]) -> Any:
    """The settings a served view holds, every file they name carried beside the deck.

    Args:
        settings: The model's settings, as authored.
        carry: Takes a file's path as stated, relative to the directory of
            the model's deck, and returns the path the view serves it under,
            relative to the directory of the view's copy of the deck.

    Returns:
        The settings, naming the carried files: the tables of the
        ``turn_by_turn`` block's pickups
        (:func:`pyat_turn_settings.served_settings`).
    """
    return turn_settings.served_settings(settings, carry)


def describe_input(input_record: Any) -> Mapping[str, Any]:
    """Check one model input's engine block.

    A turn-by-turn ring takes inputs whose engine block is exactly ``{signal}``,
    the signal one of ``shot``, ``charge`` and ``stored_current``. Each signal
    is declared at most once, and ``shot`` and ``charge`` both once any is;
    one input alone cannot show that, so
    :func:`pyat_turn_settings.input_signals` checks the whole list.

    Args:
        input_record: ``{address, engine}``.

    Returns:
        ``{signal}``.

    Raises:
        ValueError: naming the input's address, for an engine block that is
            not a map, states no signal or an unknown one, or carries another
            key.
    """
    return turn_settings.describe_input(input_record)


def take_inputs(
    model: LUMEModel, inputs: Iterable[tuple[Any, Any]], t_s: float, *, baseline: bool
) -> None:
    """Store a turn-by-turn ring's delivered inputs; the next :func:`advance` acts on them.

    Args:
        model: A built pyat model; any other ring ignores the call.
        inputs: ``(input_record, value)`` pairs, the record's engine block
            naming the input's ``signal``.
        t_s: The epoch second of the delivery.
        baseline: The delivery is a starting point: nothing is compared
            against the one before it.
    """
    del t_s
    from osprey.simulation.engines.pyat_turn_state import TurnByTurnModel

    if not isinstance(model, TurnByTurnModel):
        return
    values = {
        str(field(field(record, "engine"), "signal")): float(value) for record, value in inputs
    }
    model.take_inputs(values, baseline=baseline)


def advance(model: LUMEModel, t_s: float) -> None:
    """Apply a turn-by-turn ring's pending drop, then track a delivered shot, by ``t_s``."""
    from osprey.simulation.engines.pyat_turn_state import TurnByTurnModel

    if isinstance(model, TurnByTurnModel):
        model.advance(t_s)


def client_write(model: LUMEModel, values: Mapping[str, Any], t_s: float) -> None:
    """Tell a turn-by-turn ring a client wrote ``values``; an ``arm`` record arms its monitor."""
    from osprey.simulation.engines.pyat_turn_state import TurnByTurnModel

    if isinstance(model, TurnByTurnModel):
        model.client_write(values, t_s)


def next_deadline(model: LUMEModel) -> float | None:
    """The shot's time while a turn-by-turn ring's handshake is pending, else ``None``."""
    from osprey.simulation.engines.pyat_turn_state import TurnByTurnModel

    return model.next_deadline() if isinstance(model, TurnByTurnModel) else None


def emitted(model: LUMEModel) -> list[str]:
    """A turn-by-turn ring's event channels changed since the last call, cleared."""
    from osprey.simulation.engines.pyat_turn_state import TurnByTurnModel

    return model.emitted() if isinstance(model, TurnByTurnModel) else []


def undefined(model: LUMEModel) -> tuple[str | None, frozenset[str]] | None:
    """Why the model as it stands has no solve, and the readings with no value meanwhile.

    Returns:
        ``None`` while the model's last solve stands. Without a closed orbit,
        what the closed-orbit solve said and the addresses of every monitor
        reading and every readback of the tunes or the chromaticity, each NaN
        until a write brings the closed orbit back. A turn-by-turn ring, which
        is built to serve without a closed orbit, gives ``None`` for the
        reason: its status stays as it is, and the same readings are named.
    """
    from osprey.simulation.engines.pyat_model import PyATLatticeModel

    return model.undefined() if isinstance(model, PyATLatticeModel) else None


def _description(
    role: str, plane: str | None, kind: str | None, refresh: str = "pass"
) -> Mapping[str, Any]:
    return {"engine_role": role, "plane": plane, "refresh": refresh, "kind": kind}


def _setting_kind(record: Any) -> str:
    """The device a setting record drives: a deck property by its name, else by attribute."""
    attribute = field(field(record, "engine"), "attribute")
    if not isinstance(attribute, str):
        return "strength"
    if attribute in DECK_PROPERTIES:
        return attribute
    return _ATTRIBUTE_KINDS.get(attribute, "strength")


def _steered_plane(block: Any) -> str | None:
    """The transverse plane a kick steers: ``KickAngle`` index 0 ``x``, 1 ``y``."""
    if field(block, "attribute") != "KickAngle":
        return None
    return _index_plane(field(block, "index"))


def _output_plane(block: Any) -> str | None:
    """The plane an optics output reads: its axis, else its index; none for the whole output."""
    axis = field(block, "axis")
    if axis is not None:
        return axis if axis in OPTICS_AXES else None
    return _index_plane(field(block, "index"))


def _index_plane(index: Any) -> str | None:
    if isinstance(index, bool) or not isinstance(index, int):
        return None
    return _INDEX_PLANES.get(index)


def _target(record: Any) -> tuple[Any, ...]:
    """What a record drives: its elements, and its engine attribute and index.

    The elements are its slices' in order, or its one ``element``. The weights
    are no part of it: how a value is split between the elements is the
    setpoint's to state (:func:`_driver`).
    """
    slices = field(record, "slices")
    elements = (
        tuple(field(piece, "element") for piece in slices)
        if slices
        else (field(record, "element"),)
    )
    block = field(record, "engine")
    return (elements, field(block, "attribute"), field(block, "index"))


def _weights(record: Any) -> tuple[float, ...]:
    """A record's weight on each of its elements; an element stating none weighs 1."""
    slices = field(record, "slices") or (None,)
    return tuple(
        1.0 if (weight := field(piece, "weight")) is None else float(weight) for piece in slices
    )


class _Unpaired(ValueError):
    """A reading on a setpoint's elements that no setpoint there is the driver of."""

    def __init__(self, detail: str, remedy: str) -> None:
        super().__init__(f"{detail}; {remedy}")
        self.detail = detail
        self.remedy = remedy


def _driver(reading: Any, setpoints: Mapping[tuple[Any, ...], list[Any]]) -> Any:
    """The setpoint record a reading reads back, or ``None`` when none drives its target.

    A reading is paired with the setpoint on the same elements, attribute and
    index. The weights are the setpoint's: a reading states none (each of its
    elements then weighs 1), or the ones of the setpoint it reads.

    Raises:
        _Unpaired: the reading states weights no setpoint on its elements
            has, or states none where the setpoints there are split in more
            than one way.
    """
    candidates = setpoints.get(_target(reading), [])
    if not candidates:
        return None
    own = _weights(reading)
    for candidate in candidates:
        if _weights(candidate) == own:
            return candidate

    def stated(weights: tuple[float, ...]) -> str:
        return ", ".join(f"{weight:g}" for weight in weights)

    address = field(reading, "address")
    splits = {_weights(candidate) for candidate in candidates}
    names = ", ".join(str(field(candidate, "address")) for candidate in candidates)
    if any(weight != 1.0 for weight in own):
        detail = (
            f"{address} names the elements of setpoint {names} with weights {stated(own)}, "
            f"where the setpoint states {' and '.join(stated(split) for split in sorted(splits))}"
        )
        raise _Unpaired(
            detail,
            "drop the reading's weights, which are its setpoint's to state, "
            "or state the setpoint's own",
        )
    if len(splits) > 1:
        raise _Unpaired(
            f"{address} names the elements of setpoints {names}, which split them differently",
            "state the weights of the setpoint it reads",
        )
    return candidates[0]


def _stated_calibration(record: Any) -> tuple[Any, Any, str]:
    """A record's calibration as it compares: its curve, its inverse and its energy scaling."""
    calibration = field(record, "calibration")
    return (
        curve_from_record(field(calibration, "curve")),
        curve_from_record(field(calibration, "inverse")),
        str(field(calibration, "energy_scaling") or "none"),
    )


def _states_its_own_calibration(readback: Any, setpoint: Any) -> bool:
    """Whether a readback record states a calibration other than its setpoint's.

    A readback stating none, or the one its setpoint states, reads as the
    setpoint's calibration says. One stating another curve, another inverse or
    another energy scaling reads the setpoint's physics value through its own.
    """
    own = _stated_calibration(readback)
    return own[0] is not None and own != _stated_calibration(setpoint)


_SCALED_ON_A_DECK_PROPERTY = (
    "states energy_scaling {scaling} on its own calibration; a readback of a deck "
    "property reads the curve value of its setpoint {setpoint}, which no rigidity scales"
)
_SCALED_REMEDY = "state energy_scaling: none on the readback"


def _scaled_on_a_deck_property(readback: Any, setpoint: Any) -> str | None:
    """What is wrong with a deck-property readback's own calibration, if it scales.

    The setpoint of a deck property hands its readback the value of its own
    curve, which is no strength a rigidity carries from one energy to another,
    so the readback's calibration can only be read at ``energy_scaling: none``.

    Returns:
        The stop's detail without the address it opens with, or ``None`` for a
        calibration that does not scale.
    """
    scaling = _stated_calibration(readback)[2]
    if scaling == "none":
        return None
    return _SCALED_ON_A_DECK_PROPERTY.format(scaling=scaling, setpoint=field(setpoint, "address"))


def _names_element(record: Mapping[str, Any]) -> bool:
    return field(record, "element") is not None or bool(field(record, "slices"))


def _sums_on_its_elements(record: Any) -> bool:
    """Whether a record may sum: a setpoint on an element or slices, of no deck property."""
    return (
        field(record, "direction") == "write"
        and _names_element(record)
        and turn_settings.signal_of(record) is None
        and field(field(record, "engine"), "attribute") not in DECK_PROPERTIES
        and field(field(record, "engine"), "axis") is None
    )


def _summed(records: Iterable[Any]) -> frozenset[str]:
    """Every held input: a written channel a record sums or weighs by, that sets no quantity itself."""
    return frozenset(str(field(record, "address")) for record in records if field(record, "held"))


def _is_input(record: Any) -> bool:
    """Whether a record is a held input: naming no element, no engine attribute and no signal."""
    return (
        not _names_element(record)
        and field(field(record, "engine"), "attribute") is None
        and turn_settings.signal_of(record) is None
    )


def _is_waveform(record: Mapping[str, Any]) -> bool:
    return bool(field(record, "value_type") == "waveform")


def _optics_source(record: Mapping[str, Any], deck: Deck, planes: int) -> tuple[str, int | None]:
    """The optics output an element-free record reads, and the plane it reads.

    A scalar record reads one plane, named by exactly one of ``axis`` and
    ``index``. A ``waveform`` record reads the whole output: it names neither,
    and its ``shape`` is the output's length; its plane is ``None``.

    Raises:
        FacilityBuildError: ``engine-invalid`` naming the record when its
            engine block names no optics attribute; a scalar record naming
            both or neither of ``axis`` and ``index``, an unknown axis, or a
            plane the deck does not have; a waveform record naming either, or
            whose shape is not the output's length.
    """
    block = field(record, "engine")
    attribute = field(block, "attribute")
    axis = field(block, "axis")
    index = field(block, "index")
    record_id = str(field(record, "id") or field(record, "address"))
    output = OPTICS_ATTRIBUTES.get(attribute) if isinstance(attribute, str) else None
    planes_text = ", ".join(str(plane) for plane in range(planes))
    if output is not None and _is_waveform(record):
        _check_whole_output(record, field(record, "shape") or (), deck, planes)
        return output, None
    if output is None or (axis is None) == (index is None):
        raise _stop(
            deck,
            record_id,
            "wiring",
            f"the engine block names attribute {attribute!r}, axis {axis!r} and index "
            f"{index!r}; a record naming no element reads tune or chromaticity on one of "
            f"axis or index",
            f"wire attribute tune or chromaticity with axis x or y, or with index {planes_text}",
        )
    if axis is not None:
        if axis not in OPTICS_AXES:
            raise _stop(
                deck,
                record_id,
                "wiring",
                f"the engine block names axis {axis!r}",
                "name axis x or y",
            )
        return output, OPTICS_AXES[axis]
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < planes:
        raise _stop(
            deck,
            record_id,
            "wiring",
            f"the engine block names index {index!r}; the deck has tune planes {planes_text}",
            f"name index {planes_text}",
        )
    return output, index


def build(
    model: str,
    wiring: Iterable[Mapping[str, Any]],
    deck: Deck,
    settings: Any,
    active: Mapping[str, Any] = _NOTHING_ACTIVE,
) -> LUMEModel:
    """Build the LUME model that serves one model's wiring over its deck.

    Each wiring entry becomes one variable, named by its address:

    * a setpoint (``direction: write``) is written through its calibration,
      bounded by the entry's ``value_range`` when it carries one; its default
      is the active value when ``active`` names it, else the entry's
      ``default``;
    * a monitor reading (an engine ``axis`` and no ``attribute``) is read off
      the solved orbit;
    * a readback naming an element and an engine ``attribute`` reads back the
      setpoint that drives the same elements, attribute and index, or its own
      ``default`` when no setpoint does. The weights are the setpoint's: the
      readback states none, or that setpoint's. It reads through that
      setpoint's calibration; where its record states another -- another
      curve, inverse or energy scaling -- the setpoint's physics value is read
      through the readback's own, so several readbacks may show one quantity
      each in its own unit. A readback of a deck
      property such as ``energy`` reads back the setpoint of that property,
      at that setpoint's value; where its record states another calibration,
      it reads the value of the setpoint's curve -- the curve's own, not the
      normalised lattice energy -- through its own, which states
      ``energy_scaling: none``. So no readback is ever writable;
    * a record naming no element reads one plane of the deck's ``tune`` or
      ``chromaticity`` -- its ``axis`` (``x`` 0, ``y`` 1) or its ``index`` --
      unless its attribute is a deck property such as ``energy``; a
      ``value_type: waveform`` record names neither and reads the whole
      output, read-only, its ``shape`` the deck's number of planes;
    * a setpoint's elements take the weighted sum of its record's inputs,
      each times its weight (1 where it states none);
      a read of the record reads that sum, and the setpoint itself
      what was written to it; a further input of a record, which names no
      element, no engine attribute and no signal, is a held input
      (:class:`~osprey.simulation.engines.pyat_variables.InputVariable`),
      starting at its ``default``;
    * the ring's RF switch (``signal: rf_switch``, a setpoint on a
      turn-by-turn ring only) zeroes every cavity's voltage when written
      zero and restores the deck's otherwise
      (:class:`~osprey.simulation.engines.pyat_variables.RFSwitchVariable`);
      it starts on;
    * every other turn-by-turn record (an engine ``signal``, on a turn-by-turn
      ring only): ``arm``, ``pilot_tone``, ``stored`` and ``shot_turns`` are
      settings that hold what is written; ``armed``, a monitor's status word and record
      count, the turn arrays, an element's charge and the shot read-outs are
      read-only model state, read from the ring's turn state
      (:class:`~osprey.simulation.engines.pyat_turn_state.TurnState`), which
      a turn-by-turn ring is built to hold
      (:class:`~osprey.simulation.engines.pyat_turn_state.TurnByTurnModel`).

    The settings' ``solve`` picks the solve: ``periodic`` solves the closed
    orbit; ``single_pass`` tracks one pass through the line from
    ``twiss_in`` and serves no tunes or chromaticity. A ``periodic`` model
    takes every write: a lattice with no closed orbit, as with the RF off or
    part-way through a load, is a state it holds and serves -- its orbit,
    optics and chromaticity read NaN, its settings stay writable, and
    :func:`undefined` names the reason and the readings with no value. Only
    the start state is held to a closed orbit, and only on a ring that is not
    a turn-by-turn ring (one whose settings state a ``turn_by_turn`` block),
    whose particle is tracked from its launch whatever the lattice does.

    The model drives its own copy of the deck, so the deck a later call loads
    is never the one a model has written to. Every other key of ``active``
    is an error, ``<address>/<field>``, written onto its element before the
    model adopts the variables, or an element error, ``<element>/<field>``,
    on an element the wiring binds or the settings' ``error_elements`` declare
    (:func:`~osprey.simulation.engines.pyat_errors.error_variables`): a
    misalignment (``dx``, ``dy``, ``roll``) becomes the element's entrance and
    exit transforms, a multipole error (``dB<n>``, ``dA<n>``) is added to the
    element's polynomial coefficient and held there across every later write
    of a setpoint on the same coefficient. The ring-length error,
    ``lattice/circumference_error``, scales every drift of a ``periodic``
    model's copy by one factor. The model is then reset once -- one batch, one
    solve -- so the lattice holds every setpoint's default, and a later
    :meth:`reset` returns to the active scenario rather than to the deck.

    Args:
        model: The model's name, which a refusal names.
        wiring: The model's wiring entries, as
            :func:`~osprey.facility.views.simulator.simulator_wiring` gives
            them.
        deck: The lattice file.
        settings: The model's settings, ``{pyat: {...}}``, or ``None``.
        active: The active scenario's writes: setpoint address -> hardware
            value, and error name -> stated value.

    Returns:
        The model, at the active scenario.

    Raises:
        FacilityBuildError: ``engine-invalid`` for settings :func:`prepare`
            refuses, an ``error_elements`` element the deck does not hold
            exactly once among them, or for a record naming no element that
            reads no plane of the tunes or the chromaticity.
        ValueError: an entry cannot be built as a variable, a readback names
            a setpoint's elements with weights other than that setpoint's, a
            default or an
            active value lies outside its ``value_range``, a key of
            ``active`` names no setpoint and no error of the model, an
            element error or the ring-length error lies outside its bounds
            or is not finite, the ring-length error is seeded on a deck
            with no drift, an
            ``error_elements`` element is a wired monitor's or is named like
            a wired address
            (:class:`~osprey.simulation.engines.pyat_errors.ErrorElementsError`),
            a ``single_pass`` model wires a tune or
            chromaticity record, or a ring that is not a turn-by-turn ring
            wires an RF switch or another turn-by-turn record, or a turn
            record's element is not a monitor; a readback of a deck property
            states its own calibration with an ``energy_scaling`` other than
            ``none``, or a readback's own calibration has no way back to its
            unit.
        pydantic.ValidationError: an error's stated value lies outside its bounds.
        UnknownElementError: an element error names an element the deck does
            not hold exactly once, or a multipole error one with no such
            polynomial.
        OrbitSolveError: the deck, or the deck at the active scenario, has no
            stable solve on a ring that is not a turn-by-turn ring, or loses the single-pass particle; with element
            errors seeded, the message says so and names them.
    """
    from osprey.simulation.engines.pyat_model import (
        ArrayReadbackVariable,
        PyATLatticeModel,
        ReadbackVariable,
        tune_planes,
    )
    from osprey.simulation.engines.pyat_turn_state import TurnByTurnModel
    from osprey.simulation.engines.pyat_variables import (
        EV_PER_GEV,
        RF_SWITCH_SIGNAL,
        InputVariable,
        ReadbackCalibration,
        RFSwitchVariable,
        turn_variable_from_wiring,
        variable_from_wiring,
    )

    prepared = prepare(deck, settings, model=model)
    lattice = _load(deck).lattice.deepcopy()
    if prepared.radiation:
        radiate(lattice)
    deck_energy_gev = float(lattice.energy) / EV_PER_GEV
    planes = tune_planes(lattice)
    records = list(wiring)
    entries = wired_channels(records)

    writes = {str(entry["address"]) for entry in entries if entry.get("direction") == "write"}
    setpoints: dict[tuple[Any, ...], list[Any]] = {}
    for entry in entries:
        if entry.get("direction") == "write":
            setpoints.setdefault(_target(entry), []).append(entry)

    summed = _summed(entries)
    channels: list[Any] = []
    for entry in entries:
        address = str(entry["address"])
        several = entry.get("mixed") or len(entry.get("inputs") or ()) > 1
        if several and not _sums_on_its_elements(entry):
            raise ValueError(
                f"model {model}: {address} states several inputs; only a setpoint on an "
                "element or slices sums inputs"
            )
        if address in summed and address in writes and _is_input(entry):
            channels.append(InputVariable.from_wiring(entry, **_setting_overrides(entry, active)))
            continue
        if turn_settings.signal_of(entry) == RF_SWITCH_SIGNAL:
            if prepared.turn_by_turn is None:
                raise ValueError(
                    f"model {model}: {address} is an RF switch, which only a turn-by-turn "
                    "ring serves; state a turn_by_turn block in its pyat settings"
                )
            channels.append(
                RFSwitchVariable.from_wiring(
                    entry, lattice=lattice, **_setting_overrides(entry, active)
                )
            )
            continue
        if turn_settings.signal_of(entry) is not None:
            if prepared.turn_by_turn is None:
                raise ValueError(
                    f"model {model}: {address} is a turn-by-turn record, which only a "
                    "turn-by-turn ring serves; state a turn_by_turn block in its pyat settings"
                )
            overrides = _setting_overrides(entry, active) if address in writes else {}
            channels.append(
                turn_variable_from_wiring(entry, samples=prepared.turn_by_turn.samples, **overrides)
            )
            continue
        attribute = field(entry.get("engine"), "attribute")
        deck_property = not _names_element(entry) and attribute in DECK_PROPERTIES
        if not _names_element(entry) and not deck_property:
            output, component = _optics_source(entry, deck, planes)
            if component is None:
                channels.append(
                    ArrayReadbackVariable(
                        name=address, source=output, shape=(planes,), unit=entry.get("unit")
                    )
                )
                continue
            channels.append(
                ReadbackVariable(
                    name=address, source=output, component=component, unit=entry.get("unit")
                )
            )
            continue
        if entry.get("direction") == "read" and (
            deck_property or (_names_element(entry) and attribute is not None)
        ):
            try:
                driver = _driver(entry, setpoints)
            except _Unpaired as unpaired:
                raise ValueError(f"model {model}: {unpaired}") from None
            source = None if driver is None else str(driver["address"])
            own = None
            if driver is not None and _states_its_own_calibration(entry, driver):
                if deck_property and (scaled := _scaled_on_a_deck_property(entry, driver)):
                    raise ValueError(f"model {model}: {address} {scaled}; {_SCALED_REMEDY}")
                own = ReadbackCalibration.from_wiring(entry)
            channels.append(
                ReadbackVariable(
                    name=address,
                    source=source,
                    calibration=own,
                    default_value=None if source is not None else float(entry["default"]),
                    unit=entry.get("unit"),
                )
            )
            continue
        overrides = _setting_overrides(entry, active) if address in writes else {}
        variable = variable_from_wiring(entry, deck_energy_gev=deck_energy_gev, **overrides)
        if variable is not None:
            channels.append(variable)

    errors = {name: float(value) for name, value in active.items() if name not in writes}
    slots = error_variables(records, settings)
    element_slots = {name: slot for name, slot in slots.items() if slot.scope == ELEMENT_SCOPE}
    element_errors = {name: errors.pop(name) for name in sorted(errors) if name in element_slots}
    misalignments, multipoles = _element_errors(element_errors, element_slots)
    _seed_multipoles(lattice, multipoles)
    if CIRCUMFERENCE_ERROR in slots and CIRCUMFERENCE_ERROR in errors:
        element_errors[CIRCUMFERENCE_ERROR] = errors.pop(CIRCUMFERENCE_ERROR)
        _check_seed(
            CIRCUMFERENCE_ERROR, element_errors[CIRCUMFERENCE_ERROR], slots[CIRCUMFERENCE_ERROR]
        )
        lengthen(lattice, element_errors[CIRCUMFERENCE_ERROR])
    try:
        if prepared.turn_by_turn is None:
            built = PyATLatticeModel(
                lattice,
                channels,
                errors=errors,
                element_misalignments=misalignments or None,
                solve=prepared.solve,
                twiss_in=prepared.twiss_in,
            )
        else:
            built = TurnByTurnModel(
                lattice,
                channels,
                turn_settings=prepared.turn_by_turn,
                model_id=str(model),
                errors=errors,
                element_misalignments=misalignments or None,
                solve=prepared.solve,
                twiss_in=prepared.twiss_in,
            )
        built.reset()
        if prepared.turn_by_turn is None and (lost := built.undefined()) is not None:
            # A write may lose the closed orbit; a start state without one is
            # a deck or a seed to fix, and only a turn-by-turn ring, whose
            # particle is tracked from its launch, has something to serve.
            raise OrbitSolveError(lost[0])
    except SOLVE_ERRORS as exc:
        if not element_errors:
            raise
        raise OrbitSolveError(_seeded_failure(model, exc, element_errors)) from exc
    return built


def _element_errors(
    errors: Mapping[str, float], slots: Mapping[str, ErrorSlot]
) -> tuple[dict[str, dict[str, float]], dict[str, dict[tuple[str, int], float]]]:
    """Split element errors into misalignments and multipole deltas, each held to its bounds.

    Returns:
        ``{element: {dx|dy|roll: value}}`` and
        ``{element: {(PolynomB|PolynomA, n): delta}}``.

    Raises:
        ValueError: a value is not finite or lies outside its slot's range.
    """
    misalignments: dict[str, dict[str, float]] = {}
    multipoles: dict[str, dict[tuple[str, int], float]] = {}
    for name, value in errors.items():
        slot = slots[name]
        _check_seed(name, value, slot)
        polynomial = multipole_field(slot.field)
        if polynomial is None:
            misalignments.setdefault(slot.address, {})[slot.field] = value
        else:
            multipoles.setdefault(slot.address, {})[polynomial] = value
    return misalignments, multipoles


def _check_seed(name: str, value: float, slot: ErrorSlot) -> None:
    """Hold one element or lattice error to its slot.

    Raises:
        ValueError: the value is not finite or lies outside the slot's range.
    """
    if not math.isfinite(value):
        raise ValueError(f"element error {name} is {value!r}; write a finite value")
    low, high = slot.value_range or (-math.inf, math.inf)
    if not low <= value <= high:
        raise ValueError(
            f"element error {name} is {value:g}, outside its range [{low:g}, {high:g}]"
        )


def _seed_multipoles(
    lattice: Any, multipoles: Mapping[str, Mapping[tuple[str, int], float]]
) -> None:
    """Add each multipole delta to its element's coefficient and record it on the element.

    A coefficient past the element's polynomials pads both with zeros and
    raises ``MaxOrder`` to reach it. Every element is resolved before any is
    written.

    Raises:
        UnknownElementError: an element is absent from the deck or carries
            no polynomial to add to.
        AmbiguousElementError: the deck repeats the element's name.
    """
    if not multipoles:
        return
    import numpy as np

    found: dict[str, list[Any]] = {}
    for element in lattice:
        if element.FamName in multipoles:
            found.setdefault(element.FamName, []).append(element)
    for name in multipoles:
        held = found.get(name, [])
        if not held:
            raise UnknownElementError(f"the lattice has no element {name!r} for element errors")
        if len(held) > 1:
            raise AmbiguousElementError(
                f"{len(held)} lattice elements are named {name!r}; an element error names one"
            )
        missing = [
            attribute
            for attribute in MULTIPOLE_PREFIXES.values()
            if not hasattr(held[0], attribute)
        ]
        if missing:
            raise UnknownElementError(
                f"element {name!r} carries no {' or '.join(missing)} for a multipole error"
            )
    for name, deltas in multipoles.items():
        element = found[name][0]
        reach = max(index for _, index in deltas) + 1
        order = int(getattr(element, "MaxOrder", 0))
        length = max(reach, order + 1)
        for attribute in MULTIPOLE_PREFIXES.values():
            coefficients = np.asarray(getattr(element, attribute), dtype=float)
            if coefficients.size < length:
                coefficients = np.concatenate([coefficients, np.zeros(length - coefficients.size)])
            setattr(element, attribute, coefficients)
        element.MaxOrder = max(order, reach - 1)
        for (attribute, index), delta in sorted(deltas.items()):
            getattr(element, attribute)[index] += delta
            setattr(element, multipole_attribute(attribute, index), float(delta))


def _seeded_failure(model: str, exc: BaseException, errors: Mapping[str, float]) -> str:
    """The solve failure of a model built with element errors, naming them."""
    elements = sorted({name.split(ERROR_SEPARATOR, 1)[0] for name in errors})
    shown = ", ".join(elements[:5]) + (
        f" and {len(elements) - 5} more" if len(elements) > 5 else ""
    )
    detail = " ".join(str(exc).split()) or type(exc).__name__
    return (
        f"model {model} has no solve with the element errors on {len(elements)} "
        f"element(s) ({shown}): {detail}"
    )


def _is_monitor_reading(record: Any) -> bool:
    block = field(record, "engine")
    return field(block, "attribute") is None and field(block, "axis") is not None


def response_matrix(
    deck: Deck,
    wiring: Iterable[Any],
    settings: Any,
    correctors: list[str],
    step: Mapping[str, float],
    *,
    kind: str = RESPONSE_KINDS[0],
) -> ResponseMatrix:
    """Compute the response of the wired monitors to the named correctors.

    Each corrector is stepped by central difference, ``held ± step/2`` in its
    hardware unit about the value the deck holds, each arm converted to the
    deck's attribute through the corrector's calibration and solved on a copy
    of the deck: the closed orbit for a ``periodic`` model, one tracked pass
    from ``twiss_in`` for a ``single_pass`` one. Each reading is mapped to its
    readback's hardware unit through the way back its calibration states, so
    an entry is hardware readback per hardware setpoint. The deck a later call
    loads is never written to. A corrector whose step has no solve has no
    column; it is named in ``unsolved`` and the other correctors are still
    stepped.

    The ``trajectory`` kind answers on a turn-by-turn ring only. Each arm
    tracks one particle, without jitter, from the declared launch offsets for
    one turn from the injection element, through the declared apertures; a
    monitor upstream of the injection reads the end of that turn. A pulsed
    magnet kicks that particle by its record's start value, so a ring whose
    launch needs the kick is answered at the state it starts in. Its rows
    are the monitors' turn-buffer records, the wiring signals ``turn_x`` and
    ``turn_y``, in the order the bunch meets them and in metres, whatever the
    arrays' ``position_scale``; a monitor wiring neither has no row, and one
    wiring one of them has that row alone. A ring wiring no such record at
    all is refused. A corrector whose kicked particle is lost before a monitor is named in ``unsolved``
    with where it was lost. When the particle is lost with no corrector
    stepped, every corrector is named in ``unsolved`` with that loss and the
    matrix has no column; nothing raises.

    Args:
        deck: The lattice file.
        wiring: The model's wiring records.
        settings: The model's settings, ``{pyat: {...}}``, or ``None``.
        correctors: The setpoint addresses to step, one column each, in this
            order.
        step: Each corrector's full step width in its hardware unit.
        kind: ``orbit`` (the default) or ``trajectory``.

    Returns:
        The :class:`ResponseMatrix`, every row and column with its position:
        a monitor no record wires has no row, a corrector whose step has no
        solve has no column and is named in ``unsolved``.

    Raises:
        FacilityBuildError: ``engine-invalid`` for settings :func:`prepare`
            refuses, or a monitor or corrector element the deck does not hold
            exactly once.
        RequestRefused: a corrector is not a wired setpoint naming an
            element, is named twice, or has no finite non-zero step; the kind
            is not one of :data:`RESPONSE_KINDS`; or the kind is
            ``trajectory`` and the ring is not a turn-by-turn ring or wires
            no ``turn_x`` or ``turn_y`` record.
        ValueError: a monitor record cannot be built as a reading, a defect
            of the wiring rather than of the request.
    """
    import numpy as np
    from lume_pyat.simulator import PyATSimulator

    from osprey.simulation.engines.pyat_single_pass import SinglePassSimulator
    from osprey.simulation.engines.pyat_variables import (
        EV_PER_GEV,
        CalibratedSetpoint,
        MonitorVariable,
        variable_from_wiring,
    )

    if kind not in RESPONSE_KINDS:
        raise RequestRefused(
            f"response kind {kind!r} is not one this engine answers; "
            f"ask for {' or '.join(RESPONSE_KINDS)}"
        )
    prepared = prepare(deck, settings)
    trajectory = kind == RESPONSE_KINDS[1]
    turns = prepared.turn_by_turn
    if trajectory and turns is None:
        raise RequestRefused(
            "the trajectory response is answered on a turn-by-turn ring only; "
            f"this model's settings state no pyat.{turn_settings.BLOCK_KEY} block"
        )
    loaded = _load(deck)
    lattice = loaded.lattice.deepcopy()
    if prepared.radiation:
        radiate(lattice)
    deck_energy_gev = float(lattice.energy) / EV_PER_GEV
    records = wired_channels(wiring)
    _deliver_factors(loaded, lattice, deck, records)

    origin = turns.injection_index if trajectory and turns is not None else 0

    def position(index: int) -> int:
        """A lattice index counted from the kind's origin, in the order the beam meets it."""
        return (index - origin) % len(lattice)

    monitors: list[MonitorVariable] = []
    turn_rows: list[tuple[int, str, str]] = []
    if trajectory:
        for record in records:
            axis = _TURN_BUFFER_AXES.get(turn_settings.signal_of(record) or "")
            if axis is None:
                continue
            address = str(field(record, "address"))
            record_id = str(field(record, "id") or address)
            index = _element_index(loaded, deck, str(field(record, "element")), record_id, "wiring")
            turn_rows.append((position(index), axis, address))
        if not turn_rows:
            raise RequestRefused(
                "the trajectory response's rows are the monitors' turn-buffer records, and "
                "this model wires none: wire each monitor's turn_x and turn_y signals"
            )
        turn_rows.sort()
        rows = [address for _, _, address in turn_rows]
        row_positions = [place for place, _, _ in turn_rows]
    else:
        readings: list[tuple[tuple[int, str], MonitorVariable]] = []
        for record in records:
            if not _is_monitor_reading(record):
                continue
            reading = MonitorVariable.from_wiring(record)
            record_id = str(field(record, "id") or reading.name)
            index = _element_index(loaded, deck, reading.element_name, record_id, "wiring")
            readings.append(((index, reading.axis), reading))
        readings.sort(key=lambda item: item[0])
        monitors = [reading for _, reading in readings]
        rows = [reading.name for reading in monitors]
        row_positions = [place for (place, _), _ in readings]

    setpoints = {
        str(field(record, "address")): record
        for record in records
        if field(record, "direction") == "write" and _names_element(record)
    }
    columns: list[tuple[CalibratedSetpoint, float]] = []
    for address in correctors:
        wired = setpoints.get(address)
        variable = (
            None if wired is None else variable_from_wiring(wired, deck_energy_gev=deck_energy_gev)
        )
        if not isinstance(variable, CalibratedSetpoint):
            raise RequestRefused(f"corrector {address} is not a wired setpoint on an element")
        if any(variable.name == other.name for other, _ in columns):
            raise RequestRefused(f"corrector {address} is named twice")
        width = step.get(address)
        if width is None or not math.isfinite(float(width)) or float(width) == 0.0:
            raise RequestRefused(
                f"corrector {address} has step {width!r}; give a finite non-zero step"
            )
        columns.append((variable, float(width)))
    places = [
        min(
            position(_element_index(loaded, deck, binding.element_name, variable.name, "wiring"))
            for binding in variable.bindings
        )
        for variable, _ in columns
    ]

    if trajectory and turns is not None:
        from osprey.simulation.engines.pyat_turns import write_declared_apertures

        write_declared_apertures(lattice, turns.aperture, turns.apertures)
        simulator = PyATSimulator(lattice)
        turn_places = [(place + origin) % len(lattice) for place, _, _ in turn_rows]
        turn_axes = [axis for _, axis, _ in turn_rows]

        pulsed = _start_kicks(loaded, deck, records)

        def measure() -> np.ndarray:
            return _first_turn(lattice, turns, turn_places, turn_axes, pulsed)

        try:
            measure()
        except SOLVE_ERRORS as exc:
            text = error_text(exc)
            return ResponseMatrix(
                rows=rows,
                columns=[],
                matrix=np.empty((len(rows), 0), dtype=np.float64),
                unsolved={
                    variable.name: f"{text} (with no corrector stepped, before stepping "
                    f"{variable.name})"
                    for variable, _ in columns
                },
                row_positions=row_positions,
                column_positions=[],
            )
    else:
        simulator = (
            PyATSimulator(lattice)
            if prepared.solve == SOLVES[0]
            else SinglePassSimulator(lattice, twiss_in=prepared.twiss_in)  # type: ignore[arg-type]
        )

        def measure() -> np.ndarray:
            simulator.solve()
            return np.array([reading._get(simulator) for reading in monitors])

    matrix = np.empty((len(rows), len(columns)), dtype=np.float64)
    solved: list[int] = []
    unsolved: dict[str, str] = {}
    for column, (variable, width) in enumerate(columns):
        elements = [simulator.element(binding.element_name) for binding in variable.bindings]
        held_fields = [
            np.array(getattr(element, binding.attribute), copy=True)
            for binding, element in zip(variable.bindings, elements, strict=True)
        ]
        held = variable._get(simulator)
        arms: list[np.ndarray] = []
        try:
            for value in (held + 0.5 * width, held - 0.5 * width):
                variable._set(simulator, value)
                arms.append(measure())
        except SOLVE_ERRORS as exc:
            unsolved[variable.name] = f"{error_text(exc)} (while stepping {variable.name})"
            continue
        finally:
            for binding, element, saved in zip(
                variable.bindings, elements, held_fields, strict=True
            ):
                setattr(element, binding.attribute, saved if saved.ndim else float(saved))
        matrix[:, column] = (arms[0] - arms[1]) / width
        solved.append(column)
    return ResponseMatrix(
        rows=rows,
        columns=[columns[column][0].name for column in solved],
        matrix=matrix[:, solved],
        unsolved=unsolved,
        row_positions=row_positions,
        column_positions=[places[column] for column in solved],
    )


def _deliver_factors(loaded: _Loaded, lattice: Any, deck: Deck, records: list[Any]) -> None:
    """Put every setpoint slice's ``factor`` on the field its element holds in ``lattice``.

    The deck states each magnet's design; a built model holds it through the
    factors once its setpoints are written. This makes a freshly loaded copy
    that same lattice.
    """
    from osprey.simulation.engines.pyat_variables import slice_factors

    for record in records:
        if field(record, "direction") != "write" or not _names_element(record):
            continue
        block = field(record, "engine")
        attribute, index = field(block, "attribute"), field(block, "index")
        if attribute is None or turn_settings.signal_of(record) is not None:
            continue
        factors = slice_factors(record)
        if all(factor == 1.0 for factor in factors):
            continue
        record_id = str(field(record, "id") or field(record, "address"))
        names = [field(piece, "element") for piece in field(record, "slices")]
        for name, factor in zip(names, factors, strict=True):
            element = lattice[_element_index(loaded, deck, str(name), record_id, "wiring")]
            held = getattr(element, str(attribute))
            if index is None:
                setattr(element, str(attribute), held * factor)
            else:
                held[int(index)] *= factor


#: The turn-buffer signals the trajectory response's rows are, and the plane each reads.
_TURN_BUFFER_AXES = {"turn_x": "x", "turn_y": "y"}


def _start_kicks(loaded: Any, deck: Deck, records: Iterable[Any]) -> list[Any]:
    """Each pulsed magnet's kick at its record's start value, by lattice index.

    A record that starts at 0 kicks nothing and is left out.
    """
    from osprey.simulation.engines.pyat_turns import PulsedKick

    kicks = []
    for record in records:
        if turn_settings.signal_of(record) != turn_settings.PULSED_KICK:
            continue
        start = turn_settings.kick_start(record)
        if start == 0.0:
            continue
        plane, scale, pulse = turn_settings.kick_words(record)
        record_id = str(field(record, "id") or field(record, "address"))
        index = _element_index(loaded, deck, str(field(record, "element")), record_id, "wiring")
        kicks.append(PulsedKick(index, plane, scale * start, pulse))
    return kicks


def _first_turn(
    lattice: Any,
    turns: turn_settings.TurnSettings,
    places: list[int],
    axes: list[str],
    pulsed: Sequence[Any] = (),
) -> np.ndarray:
    """One particle's first-turn position at each lattice index and plane, in metres.

    ``pulsed`` are the kicks the particle meets on that turn, by lattice index.

    Raises:
        OrbitSolveError: the particle is lost before a monitor; its text says
            where.
    """
    import at
    import numpy as np

    from osprey.simulation.engines.pyat_turns import single_particle

    elements = sorted(set(places))
    row = {place: position for position, place in enumerate(elements)}
    try:
        reading = single_particle(
            lattice, turns.injection_index, elements, turns.launch, pulsed=pulsed
        )
    except at.AtError as exc:
        raise OrbitSolveError(
            f"first-turn tracking from {turns.injection_element} failed: {error_text(exc)}"
        ) from exc
    alive = reading.alive[:, 0]
    if np.any(alive < 1.0):
        raise OrbitSolveError(_loss_text(lattice, turns, elements, alive, pulsed))
    return np.array(
        [
            float((reading.x if axis == "x" else reading.y)[row[place], 0])
            for place, axis in zip(places, axes, strict=True)
        ]
    )


def _loss_text(
    lattice: Any,
    turns: turn_settings.TurnSettings,
    elements: list[int],
    alive: Any,
    pulsed: Sequence[Any] = (),
) -> str:
    """Where the first-turn particle was lost, and the first monitor it did not reach."""
    import at
    import numpy as np

    from osprey.simulation.engines.pyat_turns import pulsed_lattices

    start = turns.injection_index
    length = len(lattice)
    reached = sorted(
        ((place - start) % length, place)
        for place, survived in zip(elements, alive, strict=True)
        if survived < 1.0
    )
    missed = lattice[reached[0][1]].FamName
    where = ""
    try:
        launch = np.asarray(turns.launch, dtype=np.float64).reshape(6, 1)
        kicked = pulsed_lattices(lattice, pulsed, 1)
        ring = kicked[0] if kicked else lattice
        _, _, data = at.lattice_track(ring.rotate(start), launch, nturns=1, losses=True)
        loss = data["loss_map"]
        if bool(loss.islost[0]):
            index = (int(loss.elem[0]) + start) % length
            where = f" at element {index} ({lattice[index].FamName})"
    except at.AtError:
        where = ""
    return (
        f"particle launched at {turns.injection_element} lost on the first turn{where}, "
        f"before monitor {missed}"
    )


# Stand-in until pyAML reads a dipole kick held in KickAngle; polynomial_kicks and its EnginePlugin row go with it.
def polynomial_kicks(deck: Deck, elements: Iterable[str]) -> str:
    """Copy a deck so each named element carries its kick as its dipole polynomials.

    The copy is :func:`osprey_facility.layers.pyaml.kicks.polynomial_kicks`
    of the deck's lattice, elements named by ``FamName``. The deck's file is
    never written to.

    Args:
        deck: The lattice file.
        elements: The element names whose kick to carry as polynomials.

    Returns:
        The copy as pyAT's JSON, two-space indented, without pyAT's version
        key, ending in a newline.
    """
    from osprey_facility.layers.pyaml.kicks import polynomial_kicks as carry_kicks

    return carry_kicks(_load(deck).lattice, elements)


def error_text(exc: BaseException) -> str:
    """The one line a failed build or solve is reported with.

    Args:
        exc: What the build or the solve raised.

    Returns:
        An ``OrbitSolveError``'s own message, which names the solve that
        failed; any other exception's type name and message. Whitespace runs
        collapse to one space.
    """
    text = " ".join(str(exc).split())
    if isinstance(exc, OrbitSolveError) and text:
        return text
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__
