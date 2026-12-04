"""The limits file edit behind a prepared limit change.

A Machine data request asks for a value the write limits exclude. When the
limits file holds a record for the channel with both bounds, and the asked
value lies above ``max_value`` or below ``min_value``, the change that would
admit it moves that one bound to the asked value. :func:`prepare_limit_change`
makes that edit on the text of the file and returns the new text, or says why
the request is not preparable. It reads and writes nothing: the record service
takes the text from the limits repository, and ``osprey requests prepare`` from
the deployment's working tree.

The edit replaces the bound's number where it stands in the text, found by a
round-trip parse that keeps each value's position. Every
other byte of the file is kept: comments, blank lines, key order, block or flow
style, indentation and the other records. A full re-dump would re-indent the
file, so the text is never re-emitted. The new text is
parsed again and must hold the same data with only that one field changed, and
the changed record must pass the facility schema's ``LimitRecord``.

The number is written the way the file writes the bound it replaces: an
integral value against an integer bound is written as an integer (``14``, not
``14.0``), anything else as a float with a decimal point.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeGuard

from pydantic import ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from osprey_facility.schema import core

__all__ = ["LimitChange", "NotPreparable", "prepare_limit_change"]

Bound = Literal["max_value", "min_value"]

#: A plain scalar as it stands in the text: up to whitespace, a flow
#: separator or the end of the line.
_PLAIN_SCALAR = re.compile(r"[^\s,\]}#]+")


@dataclass(frozen=True)
class LimitChange:
    """The edited limits file and the one bound it moves."""

    text: str
    field: Bound
    old: int | float
    new: int | float


@dataclass(frozen=True)
class NotPreparable:
    """Why no change is prepared, in words an operator can read.

    Attributes:
        reason: The reason.
        file_unusable: The reason lies in the file as a whole (not YAML, no
            list of records), not in the channel's record or the value; the
            same file refuses every request until it is fixed.
    """

    reason: str
    file_unusable: bool = False


def _load(text: str) -> Any:
    """Parse *text* keeping positions. A parser per call: it holds state while it reads."""
    return YAML(typ="rt").load(text)


def prepare_limit_change(
    limits_yaml_text: str, channel: str, value: object
) -> LimitChange | NotPreparable:
    """Move the bound of ``channel`` that excludes ``value`` to ``value``.

    ``limits_yaml_text`` is the text of a facility ``limits.yaml``. The record
    whose ``address`` is ``channel`` must state both ``min_value`` and
    ``max_value`` and must not say ``writable: false``. A value above
    ``max_value`` moves ``max_value``; one below ``min_value`` moves
    ``min_value``; a value on or between the bounds is already admitted.
    ``max_step``, ``writable`` and ``confirm`` are never touched.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return NotPreparable("the asked value is not a number")
    if not math.isfinite(value):
        return NotPreparable("the asked value is not a finite number")

    try:
        data = _load(limits_yaml_text)
    except YAMLError as exc:
        return NotPreparable(
            f"the limits file is not valid YAML: {_first_line(exc)}", file_unusable=True
        )

    records = data.get("records") if isinstance(data, Mapping) else None
    if not isinstance(records, list):
        return NotPreparable("the limits file holds no list of records", file_unusable=True)

    matches = [
        (index, record)
        for index, record in enumerate(records)
        if isinstance(record, Mapping) and record.get("address") == channel
    ]
    if not matches:
        return NotPreparable(f"the limits file has no record for {channel}")
    if len(matches) > 1:
        return NotPreparable(f"the limits file lists {channel} more than once")
    index, record = matches[0]

    if record.get("writable") is False:
        return NotPreparable(f"the record for {channel} marks it not writable")
    low, high = record.get("min_value"), record.get("max_value")
    if not (_is_number(low) and _is_number(high)):
        return NotPreparable(
            f"the record for {channel} does not state both min_value and max_value"
        )

    field: Bound
    if value > high:
        field, old = "max_value", high
    elif value < low:
        field, old = "min_value", low
    else:
        return NotPreparable(
            f"the limits already admit {value!r} (min_value {low!r}, max_value {high!r})"
        )

    new, written = _number_for(value, old)
    text = _replace_scalar(limits_yaml_text, record, field, written)
    if text is None or not _only_field_changed(data, text, index, field, new):
        return NotPreparable(f"the {field} of {channel} could not be edited in place")

    changed = _load(text)["records"][index]
    try:
        core.LimitRecord.model_validate(_plain(changed))
    except ValidationError as exc:
        return NotPreparable(
            f"the changed record does not pass the facility schema: {_schema_error(exc)}"
        )

    return LimitChange(text=text, field=field, old=_plain(old), new=new)


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _number_for(value: int | float, old: Any) -> tuple[int | float, str]:
    """The value to write against the bound ``old``, and its text."""
    if isinstance(old, int) and float(value).is_integer():
        return int(value), str(int(value))
    number = float(value)
    text = repr(number)
    mantissa, _, exponent = text.partition("e")
    if exponent and "." not in mantissa:
        # YAML 1.1 readers take ``1e+20`` for a string; ``1.0e+20`` is a float.
        text = f"{mantissa}.0e{exponent}"
    return number, text


def _replace_scalar(text: str, record: Any, field: Bound, written: str) -> str | None:
    """``text`` with the scalar of ``record[field]`` replaced by ``written``."""
    try:
        line, column = record.lc.value(field)
    except (AttributeError, KeyError, TypeError):
        return None
    lines = text.splitlines(keepends=True)
    if line >= len(lines):
        return None
    match = _PLAIN_SCALAR.match(lines[line], column)
    if match is None:
        return None
    start = sum(len(previous) for previous in lines[:line]) + column
    end = start + (match.end() - column)
    return text[:start] + written + text[end:]


def _only_field_changed(data: Any, text: str, index: int, field: Bound, new: int | float) -> bool:
    """Whether ``text`` holds ``data`` with only ``records[index][field]`` now ``new``."""
    try:
        reparsed = _plain(_load(text))
    except YAMLError:
        return False
    expected = _plain(data)
    expected["records"][index][field] = new
    changed = reparsed["records"][index].get(field) if isinstance(reparsed, dict) else None
    return reparsed == expected and type(changed) is type(new)


def _plain(node: Any) -> Any:
    """``node`` with the parser's mapping, sequence and scalar types made plain."""
    if isinstance(node, Mapping):
        return {_plain(key): _plain(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_plain(item) for item in node]
    if isinstance(node, bool) or node is None:
        return node
    if isinstance(node, int):
        return int(node)
    if isinstance(node, float):
        return float(node)
    if isinstance(node, str):
        return str(node)
    return node


def _first_line(exc: Exception) -> str:
    """The first line of a parser error, which names the problem."""
    message = str(getattr(exc, "problem", None) or exc).strip()
    return message.splitlines()[0] if message else type(exc).__name__


def _schema_error(exc: ValidationError) -> str:
    """The first schema error as ``field: message``."""
    error = exc.errors()[0]
    where = ".".join(str(part) for part in error.get("loc", ())) or "record"
    return f"{where}: {error.get('msg', 'invalid')}"
