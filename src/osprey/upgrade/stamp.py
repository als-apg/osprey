"""The deployment stamp: which format number a deployment repository is at.

The ``deployment`` row of the format-stamp table lives in
:data:`DEPLOYMENT_STAMP` inside the repository. It is read with the shared
stamp parser, :func:`osprey_facility.format_stamp.read_stamp_file`, so both
stamp files follow one set of reading rules. The number the installed
framework reaches is the largest numbered entry folder it ships under
:data:`DEPLOYMENT_ENTRIES`, or 1 when it ships none.

:func:`evaluate` places one row against that number by the file's own row
alone: keys of other, newer rows are handed back by the reader for the caller
to report and never change the row's state.

This module reads files and nothing else; it imports nothing from the build.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from osprey import repo_layout
from osprey_facility.format_stamp import StampRead, read_stamp_file
from osprey_facility.ledger import format_reached

__all__ = [
    "DEPLOYMENT_ENTRIES",
    "DEPLOYMENT_STAMP",
    "RowState",
    "current_deployment_format",
    "evaluate",
    "read_deployment_stamp",
]

_ROW = "deployment"
_STAMP_FILE = "format"

DEPLOYMENT_STAMP = f"{repo_layout.entry('.osprey').path}/{_STAMP_FILE}"
"""The deployment stamp's path relative to the repository root, POSIX."""

DEPLOYMENT_ENTRIES: Path = Path(__file__).parent / "entries"
"""The directory of deployment entry folders the framework ships.

Each entry folder is named ``<format:03d>-<slug>``. The directory may be
absent, which means the framework ships no entry and the deployment format
is 1.
"""


class RowState(StrEnum):
    """Where one row of the stamp table stands against the installed release."""

    CURRENT = "current"
    """The row is at the number the installed release reaches."""
    OLDER = "older"
    """The row is below it: entries are waiting to be applied."""
    NEWER = "newer"
    """The row is above it: a newer release wrote the stamp."""
    UNKNOWN_ROW = "unknown_row"
    """The stamp holds a row this release does not know."""
    UNREADABLE = "unreadable"
    """The stamp file cannot be read as a stamp."""
    NO_TREE = "no_tree"
    """The repository holds no tree for the row to number."""
    TREE_MISSING = "tree_missing"
    """A stated tree root holds nothing."""


def current_deployment_format(entries: Path | None = None) -> int:
    """The deployment format number the entry folders in ``entries`` reach.

    ``entries`` defaults to :data:`DEPLOYMENT_ENTRIES`; the number is
    :func:`~osprey_facility.ledger.format_reached` of that directory.
    """
    return format_reached(DEPLOYMENT_ENTRIES if entries is None else entries)


def read_deployment_stamp(repo_root: Path) -> StampRead:
    """Read the ``deployment`` row of the stamp in the repository at ``repo_root``."""
    return read_stamp_file(repo_root / DEPLOYMENT_STAMP, _ROW)


def evaluate(read: StampRead, current: int) -> RowState:
    """Place the file's own row against ``current``, the installed release's number.

    An unreadable file is :attr:`RowState.UNREADABLE`. An absent file, or a
    file without its own row, is at format 1. Keys of other rows never change
    the result; this function returns only ``current``, ``older``, ``newer``
    or ``unreadable``.
    """
    if read.error is not None:
        return RowState.UNREADABLE
    number = 1 if read.number is None else read.number
    if number < current:
        return RowState.OLDER
    if number > current:
        return RowState.NEWER
    return RowState.CURRENT
