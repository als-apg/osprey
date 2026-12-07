"""Read a TraceWin envelope output file (``tracewin.N.out``).

The file has ten header lines: line 1 names the run's scalars, line 2 holds
them, lines 3 to 9 state units in prose, and line 10 starts with ``##`` and
names every column, the first (``##``) being the row number. Every following
line is one row with exactly as many whitespace-separated numbers as line 10
has names. Units are TraceWin's own and are never converted here: ``z(m)`` in
m from the run's first element, sizes and positions in mm, phases in deg,
energies in MeV.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Lines before the first row, the column names being the last of them.
HEADER_LINES = 10

#: Name of the row-number column on line 10.
ROW_COLUMN = "##"


class TraceWinFormatError(ValueError):
    """The file is not a TraceWin envelope output this reader understands."""


@dataclass(frozen=True)
class TraceWinRun:
    """One TraceWin run: its header scalars and its rows by column name.

    Attributes:
        path: The file read.
        scalars: Line 2's values keyed by line 1's names, e.g. ``I(mA)``.
        columns: Line 10's column names, in file order, ``##`` first.
        rows: One row per data line, one column per name, as floats.
    """

    path: Path
    scalars: dict[str, float]
    columns: tuple[str, ...]
    rows: np.ndarray

    def column(self, name: str) -> np.ndarray:
        """The values of column *name* over every row.

        Raises:
            KeyError: *name* is not a column of the file.
        """
        try:
            index = self.columns.index(name)
        except ValueError:
            raise KeyError(
                f"{self.path.name} has no column {name!r}; its columns are {', '.join(self.columns)}"
            ) from None
        return self.rows[:, index]

    @property
    def current_ma(self) -> float:
        """The beam current the run states, in mA."""
        return self.scalars["I(mA)"]


def read_tracewin(path: str | Path) -> TraceWinRun:
    """Read the TraceWin envelope output at *path*.

    Raises:
        TraceWinFormatError: The header is short, line 10 does not name the
            columns, line 1 and line 2 disagree, a row has the wrong number of
            fields or a field that is not a number, or there is no row.
    """
    path = Path(path)
    lines = path.read_text(encoding="ascii").splitlines()
    if len(lines) <= HEADER_LINES:
        raise TraceWinFormatError(
            f"{path.name}: {len(lines)} lines, fewer rows than a {HEADER_LINES}-line header needs"
        )
    names, values = lines[0].split(), lines[1].split()
    if len(names) != len(values):
        raise TraceWinFormatError(
            f"{path.name}: line 1 names {len(names)} scalars but line 2 holds {len(values)}"
        )
    columns = tuple(lines[HEADER_LINES - 1].split())
    if not columns or columns[0] != ROW_COLUMN:
        raise TraceWinFormatError(
            f"{path.name}: line {HEADER_LINES} does not start with {ROW_COLUMN!r} column names"
        )
    if len(set(columns)) != len(columns):
        raise TraceWinFormatError(f"{path.name}: line {HEADER_LINES} repeats a column name")
    rows = []
    for number, line in enumerate(lines[HEADER_LINES:], start=HEADER_LINES + 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != len(columns):
            raise TraceWinFormatError(
                f"{path.name}: line {number} has {len(fields)} fields, the header names"
                f" {len(columns)}"
            )
        try:
            rows.append([float(field) for field in fields])
        except ValueError as error:
            raise TraceWinFormatError(f"{path.name}: line {number}: {error}") from None
    if not rows:
        raise TraceWinFormatError(f"{path.name}: no rows after the header")
    try:
        scalars = {name: float(value) for name, value in zip(names, values, strict=True)}
    except ValueError as error:
        raise TraceWinFormatError(f"{path.name}: line 2: {error}") from None
    return TraceWinRun(path=path, scalars=scalars, columns=columns, rows=np.array(rows))
