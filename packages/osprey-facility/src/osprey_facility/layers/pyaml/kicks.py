"""A pyAT lattice copied so pyAML reads its kicks: the polynomial-kick copy.

An engine whose deck ``at.load_lattice`` reads answers
``polynomial_kicks(deck, elements)`` by loading its deck its own way and
handing the lattice to :func:`polynomial_kicks` here, so the conversion has one
implementation.

pyAT (``at``) is imported only when a lattice is copied, and pyAML never: an
engine that calls this needs pyAT alone, not the ``pyaml`` extra.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

__all__ = ["polynomial_kicks"]

#: The pass method of an element that applies its ``KickAngle`` and no polynomial.
_KICK_PASS = "CorrectorPass"  # noqa: S105 -- names a tracking pass method, holds no secret

#: The attributes a kick element's polynomial replacement does not carry over.
_KICK_ONLY_ATTRIBUTES = frozenset(
    {"FamName", "Length", "PassMethod", "KickAngle", "PolynomA", "PolynomB", "MaxOrder"}
)


def _family_name(element: Any) -> str:
    return str(element.FamName)


# Stand-in until pyAML reads a dipole kick held in KickAngle; polynomial_kicks and its EnginePlugin row go with it.
def polynomial_kicks(
    lattice: Any,
    elements: Iterable[str],
    *,
    element_id: Callable[[Any], str] | None = None,
) -> str:
    """Copy a lattice so each named element carries its kick as its dipole polynomials.

    A reader that takes a corrector's strength as ``PolynomB[0]`` (horizontal,
    the kick's negative) and ``PolynomA[0]`` (vertical) times the element's
    length, or as the terms themselves for a zero-length element, reads
    nothing off an element that kicks by ``KickAngle``. The convention is the
    one pyAT's passes apply: a zero-length element's dipole terms are its
    integrated kick. In the copy each named element holding a ``KickAngle``
    carries the same integrated kick as polynomials, so stepping them moves
    the orbit the deck's kick moves:

    * an element that applies its kick alone becomes a multipole of the same
      length with ``PolynomB = [-KickAngle[0] / L]`` and
      ``PolynomA = [KickAngle[1] / L]``; one of zero length becomes a thin
      multipole with ``PolynomB = [-KickAngle[0]]`` and
      ``PolynomA = [KickAngle[1]]``;
    * an element whose pass applies its polynomials and adds its kick to them
      (``sin(KickAngle)``, over its length when it has one), such as a
      sextupole carrying a steerer, has the kick folded into ``PolynomB[0]``
      and ``PolynomA[0]`` and its ``KickAngle`` zeroed; its other terms stay.

    Every element keeps its length and place. An element the lattice does not
    hold, or one holding no ``KickAngle``, is copied as it is. The lattice
    handed in is never changed.

    Args:
        lattice: The deck's pyAT lattice.
        elements: The ids of the elements whose kick to carry as polynomials.
        element_id: An element's id as ``elements`` names it; its ``FamName``
            when omitted.

    Returns:
        The copy as pyAT's JSON, two-space indented, without pyAT's version
        key, ending in a newline.
    """
    import at
    import numpy as np

    identify = element_id or _family_name
    lattice = lattice.deepcopy()
    wanted = set(elements)
    for index in range(len(lattice)):
        element = lattice[index]
        kick = getattr(element, "KickAngle", None)
        if kick is None or identify(element) not in wanted:
            continue
        name = str(element.FamName)
        horizontal, vertical = (float(value) for value in np.ravel(kick)[:2])
        length = float(element.Length)
        if element.PassMethod != _KICK_PASS:
            _fold_kick(element, horizontal, vertical, length or 1.0)
        elif length == 0.0:
            kept = {
                key: value
                for key, value in vars(element).items()
                if key not in _KICK_ONLY_ATTRIBUTES
            }
            lattice[index] = at.ThinMultipole(name, [vertical], [-horizontal], **kept)
        else:
            lattice[index] = _polynomial_kick(element, horizontal, vertical, length)
    return _json_text(lattice)


def _polynomial_kick(element: Any, horizontal: float, vertical: float, length: float) -> Any:
    """A multipole of ``length`` applying ``element``'s kick, its other attributes kept."""
    import at

    kept = {key: value for key, value in vars(element).items() if key not in _KICK_ONLY_ATTRIBUTES}
    return at.Multipole(
        element.FamName, length, [vertical / length], [-horizontal / length], **kept
    )


def _fold_kick(element: Any, horizontal: float, vertical: float, length: float) -> None:
    """Move a multipole's ``KickAngle`` into its dipole polynomial terms, as its pass adds it.

    ``length`` is the element's length, or 1 for a zero-length element, whose
    terms are the integrated kick its thin pass applies.
    """
    import numpy as np

    for name, term in (
        ("PolynomB", -math.sin(horizontal) / length),
        ("PolynomA", math.sin(vertical) / length),
    ):
        polynomial = np.array(getattr(element, name, np.zeros(1)), dtype=float, copy=True)
        if polynomial.size == 0:
            polynomial = np.zeros(1)
        polynomial[0] += term
        setattr(element, name, polynomial)
    element.KickAngle = np.zeros(2)


def _json_text(lattice: Any) -> str:
    """``lattice`` as pyAT's JSON without its version key, so equal decks give equal text."""
    import contextlib
    import io
    import json

    import at

    rendered = io.StringIO()
    with contextlib.redirect_stdout(rendered):
        at.save_json(lattice)
    document = json.loads(rendered.getvalue())
    document.pop("at_version", None)
    return json.dumps(document, indent=2) + "\n"
