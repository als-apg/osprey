"""A waveform's element type, and the file its seed names as its start value.

A waveform channel states the type of its elements as ``element_type``, one of
:data:`ELEMENT_BYTES`; one that states none holds 64-bit floats.

The seed names the file as ``nominal_file``.

The file is text in UTF-8: finite numbers separated by commas or white space,
in the order an inline ``nominal`` list has. A line whose first character
that is no white space is ``#`` is skipped. The path is relative to the
facility tree and stays inside it.

The module imports only the standard library.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

__all__ = [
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
