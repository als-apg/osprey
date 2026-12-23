"""The ``dt4acc`` engine plug-in: dt4acc-lib's pyAT simulator behind OSPREY's engine contract.

The module is the plug-in the ``osprey_connectors.simulation.engines`` group
registers as ``dt4acc``. The facility-build functions -- :func:`prepare`,
:func:`locate`, :func:`element_index`, :func:`deck_length`, :func:`describe`
and :func:`start_values` -- check the deck (:mod:`osprey_dt4acc.deck`) and
the wiring (:mod:`osprey_dt4acc.vocabulary`). :func:`build` serves a model's
wiring as a :class:`~osprey_dt4acc.model.Dt4accModel`, :func:`undefined`
says when its ring has no closed orbit, and :func:`error_text` reports a
failed build in one line. :func:`error_variables` declares each element
wired with a strength setpoint displaceable by ``dx`` and ``dy``
(:mod:`osprey_dt4acc.faults`). :func:`response_matrix` steps every wired kick,
on a corrector or inside a magnet, and reads the closed orbit at every wired
monitor (:mod:`osprey_dt4acc.response`).

The deck is a pyAT lattice file that states its energy (:data:`deck_format`
``pyat``); the ring is solved periodically. :func:`polynomial_kicks` copies it
with named elements carrying their kicks as dipole polynomials, for the pyAML
view. The engine takes no settings. dt4acc-lib is imported only by the calls
that solve: :func:`start_values`, :func:`build` and :func:`response_matrix`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from osprey_dt4acc.deck import (
    Deck,
    deck_length,
    element_id,
    element_index,
    invalid,
    load_deck,
    locate,
    model_id,
)
from osprey_dt4acc.faults import ErrorSlot, displaced, error_variables, split_active
from osprey_dt4acc.library import ENGINE
from osprey_dt4acc.model import (
    Dt4accModel,
    NoClosedOrbit,
    RequestRefused,
    channels,
    error_text,
    refuse_settings,
)
from osprey_dt4acc.response import ResponseMatrix, response_matrix
from osprey_dt4acc.vocabulary import describe
from osprey_facility import PYAT_DECK
from osprey_facility.layers.pyaml.kicks import polynomial_kicks as carry_kicks

__all__ = [
    "ENGINE",
    "REFUSAL_ERRORS",
    "SOLVE",
    "SOLVE_ERRORS",
    "ErrorSlot",
    "NoClosedOrbit",
    "Prepared",
    "RequestRefused",
    "ResponseMatrix",
    "build",
    "deck_format",
    "deck_length",
    "describe",
    "element_index",
    "error_text",
    "error_variables",
    "locate",
    "polynomial_kicks",
    "prepare",
    "response_matrix",
    "start_values",
    "undefined",
]

#: How the engine solves a deck: as a ring, periodically.
SOLVE = "periodic"

#: The deck is a lattice file ``at.load_lattice`` reads.
deck_format = PYAT_DECK

# Stand-in until lume-base states SolveError, the base of every LUME engine's no-solve exception.
#: The exceptions with which this engine says a request has no solve.
SOLVE_ERRORS: tuple[type[Exception], ...] = (NoClosedOrbit,)

# Stand-in until lume-base states the base of every LUME engine's request refusal.
#: The exceptions with which this engine says a request is not one it answers.
REFUSAL_ERRORS: tuple[type[Exception], ...] = (RequestRefused,)


@dataclass(frozen=True)
class Prepared:
    """What :func:`prepare` states about a model's deck.

    Attributes:
        solve: Always ``periodic``.
        length_m: The ring's circumference in metres.
    """

    solve: str
    length_m: float


def prepare(deck: Deck, settings: Any, *, model: str | None = None) -> Prepared:
    """Check a model's deck and settings: a ring solved periodically.

    Args:
        deck: The lattice file.
        settings: The model's settings; the engine takes none, so only an
            empty block is accepted.
        model: The model's name, which a stop names; the deck's file stem
            when omitted.

    Returns:
        The :class:`Prepared` facts.

    Raises:
        FacilityBuildError: ``engine-invalid`` for a deck
            :func:`~osprey_dt4acc.deck.load_deck` refuses, or settings that
            state anything.
    """
    loaded = load_deck(deck, model=model)
    refuse_settings(loaded, settings, model_id(deck, model))
    return Prepared(solve=SOLVE, length_m=loaded.length_m)


def start_values(
    deck: Deck,
    wiring: Iterable[Any],
    settings: Any,
    *,
    readbacks: Mapping[str, str | None] | None = None,
    value_types: Mapping[str, str] | None = None,
    shapes: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Each wired channel's value on the deck as written, in hardware units.

    Every record is checked against the vocabulary and the deck first
    (:func:`~osprey_dt4acc.vocabulary.check_record`); the deck is then solved
    once with dt4acc-lib, and every channel read through its calibration:
    setpoints and readbacks the deck's property values, orbit, twiss and tune
    the solved ring's.

    Args:
        deck: The lattice file.
        wiring: The model's wiring records.
        settings: The model's settings; not read.
        readbacks: Not read: a readback reads the property its element holds.
        value_types: Not read: every channel is a float.
        shapes: Not read.

    Returns:
        ``{address: value}`` for every wired address, sorted by address.

    Raises:
        FacilityBuildError: ``engine-invalid`` naming the wiring record for a
            record the vocabulary or the deck refuses, or a calibration with no
            way back to hardware; naming the deck when its ring has no closed
            orbit as written; ``engine-missing`` when dt4acc-lib is absent.
        ElementStop: a record's element id is held by no element or several;
            the stop names the record.
    """
    del settings, readbacks, value_types, shapes
    loaded = load_deck(deck)
    model = Dt4accModel(lattice=loaded.lattice, channels=channels(wiring, loaded))
    undefined = model.undefined()
    if undefined is not None:
        raise invalid(
            loaded.path,
            loaded.path.stem,
            f"the deck as written: {undefined[0]}",
            "give the deck a stable ring: a closed orbit at its own values",
        )
    values = model.get(list(model.supported_variables))
    return {address: float(values[address]) for address in sorted(values)}


def build(
    model: str,
    wiring: Iterable[Any],
    deck: Deck,
    settings: Any,
    active: Mapping[str, Any] | None = None,
) -> Dt4accModel:
    """Build the model that serves one ring's wiring.

    The deck's lattice is shared by every caller and never changed: the model
    solves its own copy. Each setpoint starts at the deck's value, or at the
    hardware value ``active`` names for it. Each displacement ``active``
    seeds (``<element>/dx``, ``<element>/dy``, :func:`error_variables`) is
    applied to that copy, so a reset keeps it; an element no seed names keeps
    the deck's own alignment. A start state with no closed orbit is built all
    the same and reports itself through :func:`undefined`.

    Args:
        model: The model's name, which a stop names.
        wiring: The model's wiring records.
        deck: The lattice file.
        settings: The model's settings; :func:`prepare` checks them.
        active: Setpoint addresses mapped to the hardware value each starts
            at, and error names mapped to the displacement in metres.

    Returns:
        The :class:`~osprey_dt4acc.model.Dt4accModel`.

    Raises:
        RequestRefused: an ``active`` key that names neither a wired setpoint
            nor a declared error; an ``active`` value that is not a number; a
            seed that is not finite or lies outside its range; a seed on an element whose deck entrance and exit
            shifts are not opposite.
        FacilityBuildError: as :func:`start_values`, for a record or the deck.
        ElementStop: a record's element id is held by no element or several.
    """
    del settings
    wiring = list(wiring)
    loaded = load_deck(deck, model=model)
    wired = channels(wiring, loaded)
    setpoints = {channel.address for channel in wired if channel.record.engine_role == "setpoint"}
    held, seeds = split_active(model, active, setpoints, error_variables(wiring))
    indices = {
        channel.record.element: channel.record.index
        for channel in wired
        if channel.record.element is not None and channel.record.index is not None
    }
    lattice = displaced(model, loaded.lattice, seeds, indices)
    return Dt4accModel(lattice=lattice, channels=wired, held=held)


def undefined(model: Any) -> tuple[str, frozenset[str]] | None:
    """Why the model's ring has no closed orbit as it stands, and the readings without a value.

    Returns:
        ``None`` while the ring has a closed orbit, or for a model this
        engine did not build; else the cause and the address of every orbit,
        twiss and tune reading, each NaN until a write brings the solve back.
    """
    return model.undefined() if isinstance(model, Dt4accModel) else None


# Stand-in until pyAML reads a dipole kick held in KickAngle; polynomial_kicks and its EnginePlugin row go with it.
def polynomial_kicks(deck: Deck, elements: Iterable[str]) -> str:
    """Copy a deck so each named element carries its kick as its dipole polynomials.

    The copy is :func:`osprey_facility.layers.pyaml.kicks.polynomial_kicks`
    of the deck's lattice, each element named by its dt4acc id (its ``UUID``,
    else its ``FamName``). A kick inside a magnet, such as a steerer in a
    sextupole, is folded into the magnet's dipole terms. The deck's file is
    never written to.

    Args:
        deck: The lattice file.
        elements: The ids of the elements whose kick to carry as polynomials.

    Returns:
        The copy as pyAT's JSON, two-space indented, without pyAT's version
        key, ending in a newline.

    Raises:
        FacilityBuildError: ``engine-invalid`` for a deck
            :func:`~osprey_dt4acc.deck.load_deck` refuses.
    """
    return carry_kicks(load_deck(deck).lattice, elements, element_id=element_id)
