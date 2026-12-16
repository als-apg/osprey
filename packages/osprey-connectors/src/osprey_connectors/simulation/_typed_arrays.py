"""The stored representation of a waveform channel that states its element type.

A waveform channel that states ``element_type`` holds a flat, row-major NumPy
array of that type, never a list: a camera frame of a million elements costs
its bytes, and a list of its numbers costs some twenty times as much. A
waveform channel that states none holds the ``list[float]`` that
:mod:`~osprey_connectors.simulation.values` describes.

A stored array is read-only. A model never changes one in place: a write
holds another array in its stead. So one array may be held by any number of
channels, and by every read of them, at the cost of one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from osprey_connectors.simulation import values

#: A typed waveform in its stored representation: flat, read-only, of the element type.
StoredArray: TypeAlias = "npt.NDArray[np.generic[object]]"

_WAVEFORM = "waveform"


def is_typed(channel: Mapping[str, object]) -> bool:
    """Whether ``channel`` is a waveform that states its element type.

    Args:
        channel: The channel's record.

    Returns:
        ``True`` for a waveform channel whose record has an ``element_type``.
    """
    stated = channel.get("value_type")
    return (
        isinstance(stated, str)
        and values.is_waveform(stated)
        and channel.get("element_type") is not None
    )


def frozen(array: StoredArray) -> StoredArray:
    """``array`` flat and read-only, without a copy.

    Args:
        array: An array no other holder writes to.

    Returns:
        A flat view of ``array``; it, ``array`` and every array ``array``
        views are read-only from here on.
    """
    held: object = array
    while isinstance(held, np.ndarray):
        held.flags.writeable = False
        held = held.base
    return array.reshape(-1)


def zeros(shape: Sequence[int] | None, element_type: str) -> StoredArray:
    """The zero value of a typed waveform channel.

    Args:
        shape: The channel's ``shape``.
        element_type: The channel's ``element_type``.

    Returns:
        ``product(shape)`` zeros of the element type, read-only.

    Raises:
        ValueError: ``shape`` is missing or ``element_type`` is none of the eight.
    """
    values._element_span(element_type)
    return frozen(np.zeros(values._size(shape), dtype=np.dtype(element_type)))


def stored(value: object, shape: Sequence[int] | None, element_type: str) -> StoredArray:
    """Coerce ``value`` to the stored array of a typed waveform channel.

    A list is checked as :func:`~osprey_connectors.simulation.values.coerce`
    checks it. An array is checked whole, without a Python number per
    element, and refused in the same words. An array of the element type that
    no holder can write to is held as it is, without a copy.

    Args:
        value: A numeric list, nested or flat, or an array.
        shape: The channel's ``shape``.
        element_type: The channel's ``element_type``.

    Returns:
        The flat, read-only array of ``element_type``.

    Raises:
        ValueError: The value is refused for the channel; an element its
            ``element_type`` does not take is named alone, without the array.
    """
    dtype = np.dtype(element_type)
    if not isinstance(value, np.ndarray):
        checked = values.coerce(value, _WAVEFORM, None, shape, element_type)
        return frozen(np.asarray(checked, dtype=dtype))
    size = values._size(shape)
    if value.dtype.kind not in "iuf":
        raise values._refuse(value, _WAVEFORM, "expected finite numbers only")
    if value.dtype.kind == "f" and not np.isfinite(value).all():
        raise values._refuse(value, _WAVEFORM, "expected finite numbers only")
    if value.size != size:
        raise values._refuse(
            value, _WAVEFORM, f"expected {size} values for shape {list(shape or ())}"
        )
    if value.dtype == dtype:
        return value.reshape(-1) if _is_frozen(value) else frozen(value.copy())
    if element_type != "float64":
        _check_elements(value, element_type)
    return frozen(value.astype(dtype))


def _is_frozen(array: StoredArray) -> bool:
    """Whether no holder can write to ``array``.

    It and every array it views are read-only, and the memory under them is
    an array's own or a ``bytes`` object, not a buffer another holder writes.
    """
    held: object = array
    while isinstance(held, np.ndarray):
        if held.flags.writeable:
            return False
        held = held.base
    return held is None or isinstance(held, bytes)


def _check_elements(value: npt.NDArray[np.generic[object]], element_type: str) -> None:
    """Refuse ``value`` for the first element ``element_type`` does not take.

    Raises:
        ValueError: An element is no whole number for an integer type, or is
            outside the type's range.
    """
    low, high, whole = values._element_span(element_type)
    fractional = whole and value.dtype.kind == "f"
    if value.size == 0 or (
        low <= value.min()
        and value.max() <= high
        and not (fractional and bool((np.trunc(value) != value).any()))
    ):
        return
    refused = np.less(value, low) | np.greater(value, high)
    if fractional:
        refused |= np.trunc(value) != value
    number = float(value.reshape(-1)[int(np.argmax(refused))])
    if whole and not number.is_integer():
        raise ValueError(
            f"a waveform of {element_type} takes whole numbers, and {number!r} is no whole number"
        )
    raise ValueError(
        f"a waveform of {element_type} takes {low} to {high}, and "
        f"{int(number) if whole else number!r} is outside {element_type}"
    )


def as_stored(value: object, element_type: str) -> StoredArray:
    """A model's output of a typed waveform channel, as the stored array.

    Args:
        value: The array a model returned for the channel.
        element_type: The channel's ``element_type``.

    Returns:
        ``value`` flat, read-only and of the element type; a copy unless
        ``value`` is of that type already and no holder can write to it.
    """
    dtype = np.dtype(element_type)
    if isinstance(value, np.ndarray) and value.dtype == dtype and _is_frozen(value):
        return value.reshape(-1)
    return frozen(np.array(value, dtype=dtype))


__all__ = ["StoredArray", "as_stored", "frozen", "is_typed", "stored", "zeros"]
