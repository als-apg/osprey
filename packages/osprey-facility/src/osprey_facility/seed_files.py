"""The file a waveform's seed names as its start value: ``nominal_file``.

The file is text in UTF-8: finite numbers separated by commas or white space,
in the order an inline ``nominal`` list has. A line whose first character
that is no white space is ``#`` is skipped. The path is relative to the
facility tree and stays inside it.

The module imports only the standard library.
"""

from __future__ import annotations

import math
from pathlib import Path, PurePosixPath

__all__ = ["NOMINAL_FILE", "read_numbers", "tree_file"]

#: The seed slot that names the file.
NOMINAL_FILE = "nominal_file"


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
