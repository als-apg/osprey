"""The wiring vocabulary of the dt4acc engine and what each record describes.

A wiring record's ``engine`` block is exactly one of:

* ``{property: x_kick | y_kick}`` on a corrector, ``{property: main_strength}``
  on a quadrupole, sextupole or octupole, ``{property: frequency | voltage}`` on
  an RF cavity. A ``write`` record is a ``setpoint``, any other a ``readback``.
* ``{result: orbit, axis: x | y}`` on any element: a ``monitor`` on that axis.
* ``{result: twiss, parameter: beta | alpha | nu, axis: x | y}`` on any
  element, and ``{result: tune, axis: x | y}`` with no element: an ``output``
  on that axis.

Every record refreshes ``pass``. :func:`describe` checks what the record alone
shows; :func:`check_record` checks it against the deck too: the element is
there once, its type takes the property (by its pyAT class name, as dt4acc-lib
picks an element's properties), and an RF setpoint is wired only on a deck
solved in 6D.

Neither pyAT nor dt4acc-lib is imported here.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from osprey_connectors.simulation.engines import field
from osprey_dt4acc.deck import LoadedDeck, invalid, is_6d
from osprey_facility.wiring_records import described_channel

__all__ = [
    "AXES",
    "PROPERTIES",
    "RESULTS",
    "TWISS_PARAMETERS",
    "WiredRecord",
    "check_record",
    "describe",
    "parse",
]

#: The element properties a record may name, with the pyAT element types that take each.
PROPERTIES: Mapping[str, tuple[str, ...]] = {
    "x_kick": ("Corrector",),
    "y_kick": ("Corrector",),
    "main_strength": ("Quadrupole", "Sextupole", "Octupole"),
    "frequency": ("RFCavity",),
    "voltage": ("RFCavity",),
}
#: The results a record may read.
RESULTS = ("orbit", "twiss", "tune")
#: The Twiss parameters a ``twiss`` record may read.
TWISS_PARAMETERS = ("beta", "alpha", "nu")
#: The axes a result is read on.
AXES = ("x", "y")

_RF = ("frequency", "voltage")
_PLANES = {"x_kick": "x", "y_kick": "y"}
_KINDS = {
    "x_kick": "kick",
    "y_kick": "kick",
    "main_strength": "strength",
    "frequency": "rf",
    "voltage": "rf",
}
_BLOCK_KEYS = ("property", "result", "parameter", "axis")
_REFRESH = "pass"


@dataclass(frozen=True)
class WiredRecord:
    """One wiring record in the engine's words.

    Attributes:
        record_id: The wiring record's id.
        address: The record's address.
        element: The element id, or ``None`` for a tune.
        engine_role: ``setpoint``, ``readback``, ``monitor`` or ``output``.
        plane: ``x``, ``y`` or ``None``.
        kind: The engine-internal kind: ``kick``, ``strength``, ``rf``,
            ``monitor`` or ``None``.
        property: The element property a setpoint or readback names.
        result: ``orbit``, ``twiss`` or ``tune`` for a result record.
        axis: The axis a result is read on.
        parameter: The Twiss parameter a ``twiss`` record reads.
        index: The element's lattice index once :func:`check_record` found it.
    """

    record_id: str | None
    address: str
    element: str | None
    engine_role: str
    plane: str | None
    kind: str | None
    property: str | None
    result: str | None
    axis: str | None
    parameter: str | None
    index: int | None = None


def describe(wiring_record: Any) -> Mapping[str, Any]:
    """Say what a wiring record is, reading the record alone, never the deck.

    Args:
        wiring_record: One wiring record, read by key or by attribute.

    Returns:
        ``{engine_role, plane, refresh, kind}``.

    Raises:
        ValueError: naming the record's address, for a record outside the
            vocabulary; the message lists the words allowed where one is unknown.
    """
    entry = parse(described_channel(wiring_record))
    return {
        "engine_role": entry.engine_role,
        "plane": entry.plane,
        "refresh": _REFRESH,
        "kind": entry.kind,
    }


def parse(wiring_record: Any) -> WiredRecord:
    """Read the ``engine`` block of one channel of a wiring record against the vocabulary.

    Args:
        wiring_record: One entry of
            :func:`~osprey_facility.wiring_records.one_input_channels`: a
            channel with the element and engine block of its record.

    Raises:
        ValueError: as :func:`describe`.
    """
    address = str(field(wiring_record, "address"))
    record_id = field(wiring_record, "id")
    element = field(wiring_record, "element")
    writes = field(wiring_record, "direction") == "write"

    def refuse(reason: str) -> ValueError:
        return ValueError(f"{address}: {reason}")

    if (
        field(wiring_record, "held")
        or field(wiring_record, "mixed")
        or len(field(wiring_record, "inputs") or ()) > 1
    ):
        raise refuse(
            "states several inputs; the dt4acc engine sets an element from one channel"
            " and sums no inputs: give the record one input of weight 1, or serve the"
            " model on an engine that does"
        )
    block = field(wiring_record, "engine")
    if not isinstance(block, Mapping):
        raise refuse(
            "the dt4acc engine needs an engine block of `property`, or `result` with `axis`"
        )
    unknown = sorted(str(key) for key in block if key not in _BLOCK_KEYS)
    if unknown:
        raise refuse(
            f"the engine block states {', '.join(unknown)}; it takes {_words(_BLOCK_KEYS)}"
        )
    prop, result = block.get("property"), block.get("result")
    axis, parameter = block.get("axis"), block.get("parameter")
    if (prop is None) == (result is None):
        raise refuse("the engine block names exactly one of `property` or `result`")
    element = None if element is None else str(element)
    if prop is not None:
        if prop not in PROPERTIES:
            raise refuse(f"unknown property {prop!r}; the dt4acc engine takes {_words(PROPERTIES)}")
        if axis is not None or parameter is not None:
            raise refuse(f"a property record states no axis or parameter; {prop} is one value")
        if element is None:
            raise refuse(f"property {prop} names no element; name the element that carries it")
        return WiredRecord(
            record_id=None if record_id is None else str(record_id),
            address=address,
            element=element,
            engine_role="setpoint" if writes else "readback",
            plane=_PLANES.get(prop),
            kind=_KINDS[prop],
            property=prop,
            result=None,
            axis=None,
            parameter=None,
        )
    if result not in RESULTS:
        raise refuse(f"unknown result {result!r}; the dt4acc engine reads {_words(RESULTS)}")
    if axis not in AXES:
        raise refuse(f"result {result} needs an axis of {_words(AXES)}; it states {axis!r}")
    if result == "twiss":
        if parameter not in TWISS_PARAMETERS:
            raise refuse(
                f"result twiss needs a parameter of {_words(TWISS_PARAMETERS)};"
                f" it states {parameter!r}"
            )
    elif parameter is not None:
        raise refuse(f"result {result} states a parameter; only twiss takes one")
    if result == "tune" and element is not None:
        raise refuse("result tune is the ring's; remove the element")
    if result != "tune" and element is None:
        raise refuse(f"result {result} is read at an element; name the element")
    if writes:
        raise refuse(
            f"result {result} is read only, and the record's direction is write: make it read"
        )
    return WiredRecord(
        record_id=None if record_id is None else str(record_id),
        address=address,
        element=element,
        engine_role="monitor" if result == "orbit" else "output",
        plane=axis,
        kind="monitor" if result == "orbit" else None,
        property=None,
        result=result,
        axis=axis,
        parameter=parameter,
    )


def check_record(wiring_record: Any, deck: LoadedDeck) -> WiredRecord:
    """Check a wiring record against the vocabulary and the deck it is served on.

    Args:
        wiring_record: One wiring record, read by key or by attribute.
        deck: The loaded deck (:func:`osprey_dt4acc.deck.load_deck`).

    Returns:
        The record in the engine's words, ``index`` set to its element's
        lattice index (``None`` for a tune).

    Raises:
        FacilityBuildError: ``engine-invalid`` naming the wiring record, for a
            record outside the vocabulary, a property on an element type that
            does not take it, or an RF setpoint on a deck not solved in 6D.
        ElementStop: when no element or several carry the record's element id.
    """
    record_id = str(field(wiring_record, "id") or field(wiring_record, "address"))
    try:
        entry = parse(wiring_record)
    except ValueError as error:
        raise invalid(
            deck.path,
            record_id,
            str(error),
            "write the engine block in the dt4acc vocabulary",
            record_kind="wiring",
        ) from error
    if entry.element is None:
        return entry
    index = deck.index(entry.element, record_id=record_id, record_kind="wiring")
    if entry.property is not None:
        type_name = type(deck.lattice[index]).__name__
        takes = PROPERTIES[entry.property]
        if type_name not in takes:
            raise invalid(
                deck.path,
                record_id,
                f"{entry.address} names property {entry.property} on {entry.element}, a"
                f" {type_name}; the dt4acc engine serves {entry.property} on {_words(takes)}",
                f"wire {entry.property} on an element of type {_words(takes)}",
                record_kind="wiring",
            )
        if entry.property in _RF and entry.engine_role == "setpoint" and not is_6d(deck.lattice):
            raise invalid(
                deck.path,
                record_id,
                f"{entry.address} writes the {entry.property} of cavity {entry.element}, and"
                " the deck is not solved in 6D, so the setpoint would move nothing",
                "solve the deck in 6D (an active cavity, radiation on), or wire the"
                f" {entry.property} as a readback",
                record_kind="wiring",
            )
    return dataclasses.replace(entry, index=index)


def _words(words: Any) -> str:
    return ", ".join(str(word) for word in words)
