"""A waveform's element type, and the file its seed names as its start value.

A waveform channel states the type of its elements as ``element_type``, one of
:data:`ELEMENT_BYTES`; one that states none holds 64-bit floats.

The seed names the file as ``nominal_file``. The path is relative to the
facility tree and stays inside it.

A file whose name does not end in ``.npy`` is text in UTF-8: finite numbers
separated by commas or white space, in the order an inline ``nominal`` list
has. A line whose first character that is no white space is ``#`` is skipped.

A file whose name ends in ``.npy`` is a NumPy array file. :func:`array_header`
reads its shape and element type from the file's header, as the format states
it, and loads no data: the array is in C order and in this machine's byte
order, its elements of one of :data:`ELEMENT_BYTES`. The data are read where
NumPy is present.

The module imports only the standard library.
"""

from __future__ import annotations

import ast
import math
import struct
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

__all__ = [
    "ArrayHeader",
    "array_header",
    "element_problem",
    "is_float_type",
    "is_array_file",
    "DEFAULT_ELEMENT_TYPE",
    "ELEMENT_BYTES",
    "ELEMENT_TYPE",
    "NOMINAL_FILE",
    "element_type",
    "read_numbers",
    "tree_file",
]

#: The seed slot that names the file.
NOMINAL_FILE = "nominal_file"

#: The channel slot that states the type of a waveform's elements.
ELEMENT_TYPE = "element_type"

#: The element type of a waveform channel that states none.
DEFAULT_ELEMENT_TYPE = "float64"

#: The element types a waveform channel may state, each with the bytes of one element.
ELEMENT_BYTES: dict[str, int] = {
    "float64": 8,
    "float32": 4,
    "uint8": 1,
    "int8": 1,
    "uint16": 2,
    "int16": 2,
    "uint32": 4,
    "int32": 4,
}


#: The first bytes of a NumPy array file.
_MAGIC = b"\x93NUMPY"

#: The bytes of the header length, by the format's major version, and its packing.
_LENGTH_FIELD = {1: (2, "<H"), 2: (4, "<I"), 3: (4, "<I")}

#: The kind letter and bytes of a NumPy type string, for each element type.
_KINDS = {
    f"{'f' if name.startswith('float') else name[0]}{size}": name
    for name, size in ELEMENT_BYTES.items()
}

#: The byte-order marks of a type string that state this machine's order.
_NATIVE_ORDER = ("<" if sys.byteorder == "little" else ">", "=")


class ArrayHeader(NamedTuple):
    """What the header of a NumPy array file states.

    Attributes:
        shape: The array's dimensions.
        element_type: The type of one element, one of :data:`ELEMENT_BYTES`.
        data_offset: The byte of the file its data start at.
    """

    shape: tuple[int, ...]
    element_type: str
    data_offset: int


def is_array_file(relative: str) -> bool:
    """Whether the name *relative* is that of a NumPy array file: it ends in ``.npy``."""
    return relative.lower().endswith(".npy")


def _stated_type(descr: object) -> str:
    """The element type a header's ``descr`` states.

    Raises:
        ValueError: ``descr`` is no number type of this machine's byte order
            that a waveform states.
    """
    if isinstance(descr, list):
        raise ValueError("it holds records, not numbers")
    if not isinstance(descr, str) or len(descr) < 2:
        raise ValueError("its header is not readable")
    order, kind = descr[0], descr[1:]
    if kind == "O":
        raise ValueError("it holds Python objects")
    name = _KINDS.get(kind)
    if name is None:
        raise ValueError(f"its elements are {descr}, none of the element types a waveform states")
    # One byte has no order, whatever mark its type string carries.
    if ELEMENT_BYTES[name] > 1 and order not in _NATIVE_ORDER:
        raise ValueError(f"its elements are {descr}, not in this machine's byte order")
    return name


def array_header(path: Path) -> ArrayHeader:
    """The shape and element type the NumPy array file at *path* states.

    Only the header is read, as a literal, and the file's length is held to
    it; no data are loaded and nothing is unpickled.

    Raises:
        ValueError: The file is no NumPy array file of format version 1 to 3,
            its header is cut short or no literal, it is in Fortran order, in
            another byte order than this machine's, of an element type no
            waveform states, or of another length than its header states. The
            message is one clause that says which.
    """
    with path.open("rb") as handle:
        start = handle.read(len(_MAGIC) + 2)
        if not start.startswith(_MAGIC) or len(start) < len(_MAGIC) + 2:
            raise ValueError("it is no NumPy array file")
        major = start[len(_MAGIC)]
        if major not in _LENGTH_FIELD:
            raise ValueError(f"it is of NumPy format version {major}, not 1 to 3")
        width, packing = _LENGTH_FIELD[major]
        field = handle.read(width)
        if len(field) < width:
            raise ValueError("its header is cut short")
        (length,) = struct.unpack(packing, field)
        raw = handle.read(length)
        if len(raw) < length:
            raise ValueError("its header is cut short")
    data_offset = len(start) + width + length
    try:
        stated = ast.literal_eval(raw.decode("utf-8" if major == 3 else "latin-1"))
        descr, fortran, shape = stated["descr"], stated["fortran_order"], stated["shape"]
    except (ValueError, SyntaxError, TypeError, KeyError, MemoryError, RecursionError):
        raise ValueError("its header is not readable") from None
    if (
        not isinstance(shape, tuple)
        or not isinstance(fortran, bool)
        or any(type(size) is not int or size < 0 for size in shape)
    ):
        raise ValueError("its header is not readable")
    name = _stated_type(descr)
    if fortran:
        raise ValueError("it is in Fortran order")
    held = path.stat().st_size - data_offset
    wanted = math.prod(shape) * ELEMENT_BYTES[name]
    if held != wanted:
        raise ValueError(f"it holds {held} bytes of data, and its header states {wanted}")
    return ArrayHeader(shape, name, data_offset)


#: The largest finite 32-bit float.
_FLOAT32_MAX = 3.4028234663852886e38


def is_float_type(stated: str) -> bool:
    """Whether the element type *stated* is a float type."""
    return stated.startswith("float")


def _bounds(stated: str) -> tuple[int, int]:
    """The least and the greatest value of the integer element type *stated*."""
    bits = 8 * ELEMENT_BYTES[stated]
    if stated.startswith("u"):
        return 0, 2**bits - 1
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def _written(number: float) -> str:
    """*number* as a message states it: a whole number without its decimal point."""
    if float(number).is_integer() and abs(number) < 1e16:
        return str(int(number))
    return repr(float(number))


def element_problem(numbers: Iterable[float], stated: str) -> str | None:
    """Why *numbers* are not all elements of type *stated*, or ``None`` when they are.

    An integer type takes whole numbers inside its range, ``float32`` numbers
    a 32-bit float holds as finite, and ``float64`` every finite number.

    Args:
        numbers: Finite numbers.
        stated: An element type, one of :data:`ELEMENT_BYTES`.

    Returns:
        One clause that names the first number the type does not take.
    """
    if stated == DEFAULT_ELEMENT_TYPE:
        return None
    if is_float_type(stated):
        for number in numbers:
            if abs(number) > _FLOAT32_MAX:
                return f"it holds {_written(number)}, outside {stated}"
        return None
    low, high = _bounds(stated)
    for number in numbers:
        if not float(number).is_integer():
            return f"it holds {_written(number)}, and {stated} takes whole numbers"
        if not low <= number <= high:
            return f"it holds {_written(number)}, outside {stated} ({low} to {high})"
    return None


def element_type(channel: Mapping[str, Any]) -> str:
    """The element type the waveform *channel* states, or ``float64`` when it states none."""
    stated = channel.get(ELEMENT_TYPE)
    return DEFAULT_ELEMENT_TYPE if stated is None else str(stated)


def tree_file(facility_dir: Path, relative: object) -> Path | None:
    """The path *relative* names inside *facility_dir*, or ``None`` when it names none.

    A path names none when it is no text, is empty or absolute, or leaves the
    tree through ``..``. The file itself need not exist.
    """
    if not isinstance(relative, str) or not relative:
        return None
    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts:
        return None
    return facility_dir / parts


def read_numbers(path: Path) -> list[float]:
    """The numbers of the file at *path*, in file order.

    Raises:
        ValueError: The file is no UTF-8 text, or holds a word that is no
            finite number; the message names the line and the word.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError("it is not UTF-8 text") from None
    numbers: list[float] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("#"):
            continue
        for word in line.replace(",", " ").split():
            try:
                value = float(word)
            except ValueError:
                value = math.nan
            if not math.isfinite(value):
                raise ValueError(f"line {number} holds {word!r}, not a finite number")
            numbers.append(value)
    return numbers
