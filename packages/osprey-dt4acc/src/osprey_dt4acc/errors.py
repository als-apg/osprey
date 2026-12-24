"""The errors a dt4acc model declares: horizontal and vertical displacement of a magnet.

An element wired with a strength setpoint (a ``main_strength`` or a multipole
component) carries two errors, ``dx`` and ``dy``, its displacement in metres,
named ``<element>/dx`` and ``<element>/dy`` by the element's dt4acc id.
Nothing else carries an error: a corrector or a magnet wired only for its
kick, a monitor and an element wired only for its readback declare none, so a
scenario that displaces one stops the facility build as an undeclared error.

:func:`split_active` separates a build's ``active`` map into setpoint start
values and displacement seeds; :func:`displaced` applies the seeds to a copy
of the deck's lattice, which the model then solves, so a reset keeps them. A
seed sets its axis's component of the element's entrance shift ``T1`` to
minus the displacement and of its exit shift ``T2`` to plus it, as
``at.shift_elem`` does for an element that is not rolled; every other
component, the other axis included, keeps the deck's value. (pyAT 0.8.0's
``shift_elem`` recomputes both vectors and drops a deck shift it did not
write, so it is not called.) An element whose deck entrance and exit shifts (``T1``, ``T2``)
are not opposite states a shift that is no displacement, and an error naming
it is refused rather than overwriting it.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from typing import Any

from osprey_dt4acc.model import RequestRefused
from osprey_dt4acc.vocabulary import parse
from osprey_facility.wiring_records import one_input_channels

__all__ = [
    "FIELDS",
    "MAX_OFFSET_M",
    "SCOPE",
    "SEPARATOR",
    "ErrorSlot",
    "displaced",
    "error_variables",
    "split_active",
]

#: The error fields of a displaced element, in metres.
FIELDS: tuple[str, ...] = ("dx", "dy")

#: The largest displacement an error may state, in metres.
MAX_OFFSET_M = 0.01

#: Separates the element id from the field in an error name.
SEPARATOR = "/"

#: The scope of every error this engine declares: keyed by an element.
SCOPE = "element"

#: How far, in metres, an entrance shift may differ from the negated exit shift
#: and still count as opposite: dt4acc-lib's own tolerance.
_SHIFT_TOLERANCE_M = 1e-8

#: The component of a pyAT ``T1``/``T2`` vector each field sets.
_AXIS_INDEX = {"dx": 0, "dy": 2}


@dataclass(frozen=True)
class ErrorSlot:
    """One error a model declares.

    Attributes:
        address: The element's dt4acc id: a displacement is keyed by its element.
        field: ``dx`` or ``dy``.
        value_range: The inclusive ``(min, max)`` in metres.
        options: Always ``None``: a displacement is no enumeration.
        element: The element's dt4acc id.
        scope: Always ``element``.
    """

    address: str
    field: str
    value_range: tuple[float, float]
    options: tuple[float, ...] | None = None
    element: str | None = None
    scope: str = SCOPE


def error_variables(wiring: Iterable[Any], settings: Any = None) -> dict[str, ErrorSlot]:
    """Every error a model built from ``wiring`` declares, by error name.

    Each element a strength setpoint record names (``main_strength`` or a
    multipole component) carries ``dx`` and
    ``dy``, once however many records name it. No deck is read and nothing is
    imported. A record the vocabulary refuses declares nothing: describing
    the wiring stops the build on it.

    Args:
        wiring: The model's wiring records, each with its ``direction``.
        settings: The model's settings; not read, the engine takes none.

    Returns:
        ``<element>/<field>`` -> its slot, sorted by name.
    """
    del settings
    elements: set[str] = set()
    for wiring_record in one_input_channels(wiring, engine="dt4acc"):
        try:
            entry = parse(wiring_record)
        except ValueError:
            continue
        if entry.kind == "strength" and entry.engine_role == "setpoint":
            elements.add(str(entry.element))
    slots = {
        f"{element}{SEPARATOR}{name}": ErrorSlot(
            address=element,
            field=name,
            value_range=(-MAX_OFFSET_M, MAX_OFFSET_M),
            element=element,
        )
        for element in elements
        for name in FIELDS
    }
    return dict(sorted(slots.items()))


def split_active(
    model: str,
    active: Mapping[str, Any] | None,
    setpoints: Set[str],
    slots: Mapping[str, ErrorSlot],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Separate a build's ``active`` map into setpoint start values and displacement seeds.

    Args:
        model: The model's name, which a refusal names.
        active: Setpoint addresses and error names, each mapped to its value.
        setpoints: The model's wired setpoint addresses.
        slots: The model's errors (:func:`error_variables`).

    Returns:
        ``({address: hardware value}, {element: {dx|dy: metres}})``.

    Raises:
        RequestRefused: a key that is neither a wired setpoint nor a declared
            error; a value that is not a number; a seed that is not finite or
            lies outside its range.
    """
    held: dict[str, float] = {}
    seeds: dict[str, dict[str, float]] = {}
    for key, value in (active or {}).items():
        if key in setpoints:
            held[key] = _number(model, key, value)
            continue
        slot = slots.get(key)
        if slot is None:
            raise RequestRefused(
                f"model {model}: active value {key} names no wired setpoint of the model"
                f" and no error it declares; the dt4acc engine displaces, by dx and dy, only"
                f" an element wired with a strength setpoint"
            )
        number = _number(model, key, value)
        low, high = slot.value_range
        if not (math.isfinite(number) and low <= number <= high):
            raise RequestRefused(
                f"model {model}: error {key} is {number!r}; write a value inside"
                f" [{low:g}, {high:g}] m"
            )
        seeds.setdefault(slot.address, {})[slot.field] = number
    return held, seeds


def _number(model: str, key: str, value: Any) -> float:
    """*value* as a float, or a refusal naming the model, the key and the value."""
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise RequestRefused(
            f"model {model}: active value {key} is {value!r}; write a number"
        ) from error


def displaced(
    model: str, lattice: Any, seeds: Mapping[str, Mapping[str, float]], indices: Mapping[str, int]
) -> Any:
    """The lattice with every seeded element displaced; the lattice itself when nothing is.

    A copy is displaced, so the lattice handed in is never changed. A seeded
    field sets that axis's displacement; the other axis keeps the deck's own.

    Args:
        model: The model's name, which a refusal names.
        lattice: The deck's pyAT lattice.
        seeds: ``{element: {dx|dy: metres}}`` (:func:`split_active`).
        indices: Each seeded element's lattice index, by element id.

    Returns:
        The displaced copy, or ``lattice`` when ``seeds`` is empty.

    Raises:
        RequestRefused: a seeded element's deck entrance and exit shifts are
            not opposite.
    """
    if not seeds:
        return lattice
    import numpy as np

    shifts: dict[int, tuple[Any, Any]] = {}
    for element_id, fields in sorted(seeds.items()):
        element = lattice[indices[element_id]]
        entrance = np.array(getattr(element, "T1", np.zeros(6)), dtype=float)
        exit_ = np.array(getattr(element, "T2", np.zeros(6)), dtype=float)
        if not np.all(np.abs(entrance + exit_) <= 2 * _SHIFT_TOLERANCE_M):
            raise RequestRefused(
                f"model {model}: element {element_id} is displaced by an error, and its deck"
                f" entrance and exit shifts T1 {entrance.tolist()} and T2 {exit_.tolist()} are"
                f" not opposite, so they state no displacement an error can replace; make T2"
                f" equal -T1 in the deck, or remove the error"
            )
        for name, offset in fields.items():
            entrance[_AXIS_INDEX[name]] = -offset
            exit_[_AXIS_INDEX[name]] = offset
        shifts[indices[element_id]] = (entrance, exit_)
    shifted = copy.deepcopy(lattice)
    for index, (entrance, exit_) in shifts.items():
        shifted[index].T1, shifted[index].T2 = entrance, exit_
    return shifted
