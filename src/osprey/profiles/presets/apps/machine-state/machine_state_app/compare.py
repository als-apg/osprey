"""Two moments of the list compared, channel by channel.

Nothing is read here: the values come in and the comparison goes out. Swapping the
sides never changes a row's result or its place.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal

from osprey_connectors.v2.record import Record

from .shapes import (
    AbsoluteLimit,
    Cell,
    ComparedSide,
    Comparison,
    Counts,
    Kind,
    Limit,
    ListEntry,
    Number,
    Result,
    Row,
    SavedState,
)

#: The alarm severity with which the control system calls a value invalid.
INVALID = 3
_NOT_IN_LIST = Cell(missing="not_in_list")
_KIND_ORDER: tuple[Kind, ...] = ("switch", "setting", "reading")


class ListedChannel(Record):
    """A channel of the list, with the label and unit the facility gives it."""

    entry: ListEntry
    name: str | None
    unit: str | None


@dataclass(frozen=True)
class Moment:
    """One side of a comparison and its values.

    ``values`` is a saved state, or what was read for this comparison: the cell of
    every channel of the list that is compared, by address.
    """

    side: ComparedSide
    values: SavedState | Mapping[str, Cell]


def compare(
    listed: Iterable[ListedChannel],
    a: Moment,
    b: Moment,
    *,
    systems: Collection[str] | None = None,
) -> Comparison:
    """*a* and *b* compared over the list and every channel a saved state adds to it.

    The entry in *listed* decides how a channel is compared. For a channel that is no
    longer listed it is the entry of the state that holds it, the one saved later when
    both do.

    Args:
        listed: The facility's list, in its order.
        a: The side a change starts from.
        b: The side a change leads to.
        systems: Compare the channels of these systems only.

    Raises:
        KeyError: A side that was read has no cell for a listed channel.
        ValueError: No channel is in one of *systems*.
    """
    channels = {channel.entry.channel: channel for channel in listed}
    in_list = frozenset(channels)
    states = [side.values for side in (a, b) if isinstance(side.values, SavedState)]
    for state in sorted(states, key=lambda state: (state.saved_at, state.id), reverse=True):
        for address, saved in state.channels.items():
            channels.setdefault(
                address, ListedChannel(entry=saved.entry, name=None, unit=saved.unit)
            )
    order = list(dict.fromkeys(channel.entry.system for channel in channels.values()))
    for system in systems or ():
        if system not in order:
            raise ValueError(f"no channel is in the system {system!r}")

    found: list[tuple[Row, float]] = []
    for address, channel in channels.items():
        if systems is None or channel.entry.system in systems:
            was, now = (_value(side, channel, address in in_list) for side in (a, b))
            found.append(_row(channel, was, now))
    found.sort(
        key=lambda item: (
            order.index(item[0].system),
            _KIND_ORDER.index(item[0].kind),
            item[0].limit is None,
            -item[1],
        )
    )
    rows = tuple(row for row, _ in found)
    return Comparison(
        a=a.side,
        b=b.side,
        systems=None if systems is None else tuple(systems),
        counts=Counts.of(rows),
        rows=rows,
    )


def _value(side: Moment, channel: ListedChannel, in_list: bool) -> tuple[Cell, str | None]:
    """The cell of *channel* on *side*, and the unit its value is in."""
    address = channel.entry.channel
    if isinstance(side.values, SavedState):
        saved = side.values.channels.get(address)
        return (_NOT_IN_LIST, None) if saved is None else (saved.cell, saved.unit)
    # A KeyError here is a reader that lost a channel, which is not a missing value.
    return (side.values[address], channel.unit) if in_list else (_NOT_IN_LIST, None)


def _row(
    channel: ListedChannel, was: tuple[Cell, str | None], now: tuple[Cell, str | None]
) -> tuple[Row, float]:
    """The row of *channel*, and the size of its change for the order of the rows."""
    entry = channel.entry
    (a, _), (b, _) = was, now
    result: Result
    reason: str | None = None
    change: Number | None = None
    size = 0.0
    if a.absent or b.absent:
        result = "no_value"
    elif reason := _not_comparable(was, now):
        result = "not_comparable"
    else:
        assert a.value is not None and b.value is not None  # ruled out above
        differs, size = _difference(a.value, b.value, entry.limit)
        result = "different" if differs else "same"
        if entry.kind == "switch":
            size = 0.0  # the distance between two options means nothing
        else:
            change = _change(a.value, b.value)
    row = Row(
        channel=entry.channel,
        system=entry.system,
        kind=entry.kind,
        name=channel.name,
        unit=channel.unit,
        limit=entry.limit,
        a=a,
        b=b,
        change=change,
        result=result,
        reason=reason,
    )
    return row, size


def _not_comparable(was: tuple[Cell, str | None], now: tuple[Cell, str | None]) -> str | None:
    """Why two answers cannot be compared, or ``None`` when they can."""
    (a, unit_a), (b, unit_b) = was, now
    reasons = []
    for side, cell in (("a", a), ("b", b)):
        if cell.missing == "not_a_value":
            reasons.append(f"side {side} holds not-a-number or an array")
        if cell.severity == INVALID:
            reasons.append(f"the control system calls the value of side {side} invalid")
    if a.value is not None and b.value is not None:
        texts = isinstance(a.value, str), isinstance(b.value, str)
        if texts[0] != texts[1]:
            of_a, of_b = ("text" if text else "a number" for text in texts)
            reasons.append(f"side a is {of_a} and side b is {of_b}")
        elif not texts[0] and unit_a and unit_b and unit_a != unit_b:
            reasons.append(f"side a is in {unit_a} and side b in {unit_b}")
    return "; ".join(reasons) or None


def _difference(a: Number | str, b: Number | str, limit: Limit | None) -> tuple[bool, float]:
    """Whether *a* and *b* differ, and how large the difference is.

    The size is a multiple of the limit or, without one, a fraction of the larger
    value. A text that differs has none and comes before every number.
    """
    if isinstance(a, str) or isinstance(b, str):
        return a != b, 0.0 if a == b else math.inf
    distance = abs(_exact(b) - _exact(a))
    if not distance:
        return False, 0.0
    larger = max(abs(_exact(a)), abs(_exact(b)))
    if limit is None:
        return not (_rounds_to(a, b) or _rounds_to(b, a)), float(distance / larger)
    allowed = (
        _exact(limit.absolute)
        if isinstance(limit, AbsoluteLimit)
        else _exact(limit.relative) * larger
    )
    return distance > allowed, float(distance / allowed)


def _change(a: Number | str, b: Number | str) -> Number | None:
    """*b* less *a*, or ``None`` between texts and where no finite number holds it."""
    if isinstance(a, str) or isinstance(b, str):
        return None
    if isinstance(a, int) and isinstance(b, int):
        return b - a
    change = float(_exact(b) - _exact(a))
    return change if math.isfinite(change) else None


def _exact(value: Number) -> Decimal:
    """*value* as it is written, so that 1.1 is 0.1 more than 1.0 and not a trace more."""
    return Decimal(str(value))


def _rounds_to(value: Number, stored: Number) -> bool:
    """Whether *stored* is the single-precision form of *value*, as an archive may keep it."""
    if isinstance(stored, int):
        return False
    try:
        return bool(struct.unpack("f", struct.pack("f", value))[0] == stored)
    except (OverflowError, struct.error):  # beyond a float; beyond a double, for an int
        return False
