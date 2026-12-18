"""The marks of a change line.

A mark is computed, never chosen: ``loosens`` or ``tightens`` from the
setting's direction, and ``acts_outside`` for a change to an action that
reaches beyond OSPREY. This module is the one place they are computed; the page
shows the marks the server serves and never re-derives them.

* :func:`mark_of` marks a change to one setting from its change fields — a
  config key's come from :meth:`osprey.settings_registry.SettingsRegistry.change_fields`,
  a switch handle's from :func:`handle_fields`.
* :func:`mark_of_limit` marks a change to one channel's limits entry: a field
  changed, the entry added or the entry removed.

A mark is shown, never enforced here: a line's reason is always optional, and
the manifest's ``change_rules`` (read by the admin routes) only names the marks
"accept all" leaves for the admin to decide one by one.

Every rule reads registry fields and the handle table only; nothing here does
I/O.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from osprey.settings_changes.handles import LIMITS, Handle
from osprey.settings_registry import (
    CHANGE_MARKS,
    ChangeFields,
    Direction,
    DirectionKind,
)

__all__ = [
    "ACTS_OUTSIDE",
    "LOOSENS",
    "NEVER_RUNS",
    "TIGHTENS",
    "MarkContext",
    "handle_fields",
    "mark_of",
    "mark_of_limit",
]

LOOSENS, TIGHTENS, ACTS_OUTSIDE = CHANGE_MARKS

#: The approval policy under which an action never runs: on a row whose values
#: offer it (an approval policy), a move to it reaches nothing outside OSPREY,
#: so it is never marked ``acts_outside``. No other row's values carry it.
NEVER_RUNS = "refuse"

#: The limits entry fields a change is marked on, and the value an entry that
#: leaves one out holds (the limits loader's own defaults).
_LIMIT_FIELD_DEFAULTS: Mapping[str, Any] = {
    "min_value": None,
    "max_value": None,
    "max_step": None,
    "writable": None,
    "confirm": True,
}


@dataclass(frozen=True, slots=True)
class MarkContext:
    """What a direction needs beside the change fields to order two values.

    Attributes:
        values: The setting's allowed values, strictest first; a
            ``strict-first`` direction orders by position in it.
    """

    values: tuple[Any, ...] = ()


def _direction_marks(direction: Direction, old: Any, new: Any, ctx: MarkContext) -> set[str]:
    """The loosening or tightening of ``old -> new`` under one direction."""
    kind, value = direction.kind, direction.value
    if kind == DirectionKind.STRICT_FIRST:
        order = list(ctx.values)
        for name, given in (("old", old), ("new", new)):
            if given not in order:
                raise ValueError(f"{name} value {given!r} is not one of {order}")
        step = order.index(new) - order.index(old)
        return {LOOSENS} if step > 0 else {TIGHTENS} if step < 0 else set()
    if kind == DirectionKind.SAFE:
        if old == value and new != value:
            return {LOOSENS}
        if old != value and new == value:
            return {TIGHTENS}
        return set()
    if kind == DirectionKind.RANGE:
        return _range_marks(value, old, new)
    if kind == DirectionKind.MEMBERS:
        safe = set(value)
        before, after = set(old or ()), set(new or ())
        marks = set()
        if (before - after) & safe:
            marks.add(LOOSENS)
        if (after - before) & safe:
            marks.add(TIGHTENS)
        return marks
    raise ValueError(f"unknown direction {kind!r}")


def _range_marks(end: str, old: Any, new: Any) -> set[str]:
    """A number moving under a ``range`` direction; no value is the loosest end."""
    if old == new:
        return set()
    if new is None:
        return {LOOSENS}
    if old is None:
        return {TIGHTENS}
    looser = new > old if end == "low-safe" else new < old
    return {LOOSENS} if looser else {TIGHTENS}


def mark_of(fields: ChangeFields | None, old: Any, new: Any, ctx: MarkContext) -> set[str]:
    """The marks of changing one setting from ``old`` to ``new``.

    A change that leaves the value as it is carries no mark. Otherwise the
    setting's direction gives ``loosens`` or ``tightens`` (a ``members`` change
    that drops one safe member and adds another gets both), and a setting whose
    action reaches beyond OSPREY adds ``acts_outside`` — except on a move to
    :data:`NEVER_RUNS` on a ``strict-first`` row whose values offer it, under
    which the action reaches nothing. A setting with no change fields, or no
    direction, is marked only for acting outside.

    Raises:
        ValueError: A ``strict-first`` value that is not one of ``ctx.values``.
    """
    if fields is None or old == new:
        return set()
    marks = set() if fields.direction is None else _direction_marks(fields.direction, old, new, ctx)
    if fields.acts_outside and not _never_runs(fields, new, ctx):
        marks.add(ACTS_OUTSIDE)
    return marks


def _never_runs(fields: ChangeFields, new: Any, ctx: MarkContext) -> bool:
    """Whether ``new`` is :data:`NEVER_RUNS` on an approval-policy row that offers it."""
    return (
        new == NEVER_RUNS
        and fields.direction is not None
        and fields.direction.kind == DirectionKind.STRICT_FIRST
        and NEVER_RUNS in ctx.values
    )


def handle_fields(handle: Handle, name: str) -> ChangeFields:
    """The change fields of a switch handle for one argument.

    A watchdog's switch is safe on. A skill switch loosens when it turns on a
    skill the handle names as loosening and carries no mark for any other
    skill. A text body has no direction, so a text line carries no mark: a
    typo fix is not loosening, and the handle table, not a mark, keeps every
    text line from "accept all". A limits entry is not one switch: mark it
    with :func:`mark_of_limit`.

    Raises:
        ValueError: ``handle`` is the limits handle.
    """
    if handle is LIMITS:
        raise ValueError("a limits entry is marked by mark_of_limit")
    if handle.direction is not None:
        return ChangeFields(proposable=True, direction=handle.direction)
    if name in handle.loosening_on:
        return ChangeFields(proposable=True, direction=Direction(DirectionKind.SAFE, False))
    return ChangeFields(proposable=True)


def _limit_field(row: Any, name: str) -> Any:
    """One field of a limits entry given as a mapping or as a parsed entry."""
    found = row.get(name) if isinstance(row, Mapping) else getattr(row, name, None)
    return _LIMIT_FIELD_DEFAULTS[name] if found is None else found


def mark_of_limit(old_row: Any | None, new_row: Any | None, mode: str) -> set[str]:
    """The marks of changing one channel's limits entry.

    ``None`` on one side is an added (``old_row``) or removed (``new_row``)
    entry; ``mode`` is the deployment's limits mode. A removed entry loosens.
    An added entry loosens in the mode where a channel with no entry is refused
    and tightens in any other. A changed entry is marked field by field by the
    limits handle's field directions: a wider range, a larger or removed step,
    writes allowed or the readback check off loosen; the opposites tighten.
    """
    if old_row is None and new_row is None:
        return set()
    if new_row is None:
        return {LOOSENS}
    if old_row is None:
        return {LOOSENS} if mode == LIMITS.add_loosens_in_mode else {TIGHTENS}
    marks: set[str] = set()
    for name, direction in LIMITS.field_directions.items():
        old, new = _limit_field(old_row, name), _limit_field(new_row, name)
        if old != new:
            marks |= _direction_marks(direction, old, new, MarkContext())
    return marks
