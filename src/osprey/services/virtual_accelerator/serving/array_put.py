"""A put of fewer elements than a numeric array channel holds.

A channel served as a numeric array has one fixed length. A client may put
fewer elements than that: an array record takes such a put, and a client that
then reads the channel's full element count over Channel Access reads the put
elements with zeros after them. :func:`filled` gives a put that form, so the
model takes it and the client reads it back as that read would show it.

A put to an array of an integer type is never wrapped into it: whole numbers
outside the type's range are filled in their own type, and the model refuses
the put for its value.

Two things are left as they were. A put of no element and a put of more
elements than the channel holds are handed on unchanged, and the model refuses
each whole. And the array keeps its fixed length: a client that reads the
element count a short put left reads the full length here, zeros included.

The module imports no server library, so it is tested wherever the suite runs.
"""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np

__all__ = ["filled", "miscount"]


def filled(value: Any, length: int, dtype: Any) -> Any:
    """``value`` as a put to a numeric array of ``length`` elements.

    Args:
        value: What the client put: a sequence, an array, or one bare number,
            which counts as a put of one element.
        length: The element count of the channel.
        dtype: The dtype of the channel's array.

    Returns:
        A new array of ``length`` elements and ``dtype``, the put elements
        first and zeros after them, when ``value`` is one to ``length - 1``
        numbers in one dimension. Whole numbers outside the range of an
        integer ``dtype`` keep their own dtype in the new array, so none is
        wrapped. Otherwise ``value`` itself, unchanged: the model judges it as
        it judges any put.
    """
    if isinstance(value, bool | str | bytes):
        return value
    if isinstance(value, numbers.Real):
        items = np.asarray([value])
    elif isinstance(value, list | tuple | np.ndarray):
        try:
            items = np.asarray(value)
        except ValueError:  # a ragged sequence is no array
            return value
    else:
        return value
    if items.ndim != 1 or not 0 < items.size < length:
        return value
    target = np.dtype(dtype)
    whole = np.issubdtype(items.dtype, np.integer)
    if not (whole or np.issubdtype(items.dtype, np.floating)):
        return value
    if whole and np.issubdtype(target, np.integer):
        # Signed to unsigned is no cast of one kind, and a cast inside a kind
        # wraps: the put fills the array's type only when every element fits.
        span = np.iinfo(target)
        if not (span.min <= int(items.min()) and int(items.max()) <= span.max):
            target = items.dtype
    elif not np.can_cast(items.dtype, target, casting="same_kind"):
        return value
    out = np.zeros(length, dtype=target)
    out[: items.size] = items
    return out


def miscount(value: Any, length: int) -> str | None:
    """Why an array put cannot be held by a channel of ``length`` elements.

    A put that reaches the server over PVAccess is an array already, and one of
    another element count than the channel's cannot be given the channel's
    shape. This names that case before the put is queued, so the client is
    told and the server goes on.

    Returns:
        The cause, for an array of another element count than ``length``;
        ``None`` for an array of ``length`` elements and for what is no array.
    """
    if not isinstance(value, np.ndarray) or value.size == length:
        return None
    return f"expected {length} values, got {value.size}"
