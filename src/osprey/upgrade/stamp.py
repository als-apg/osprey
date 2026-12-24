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

:func:`write_deployment_stamp` sets the row through the shared writer,
:func:`osprey_facility.format_stamp.write_stamp_file`, and records the OSPREY
release that wrote it, which a deployment's CI reads to install exactly that
release.

This module imports nothing from the build.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

from osprey import repo_layout
from osprey.version import get_release_version, get_running_version, is_release
from osprey_facility import format_stamp
from osprey_facility.format_stamp import (
    StampRead,
    StampWriteError,
    read_stamp_file,
    write_stamp_file,
)
from osprey_facility.ledger import format_reached

__all__ = [
    "DEPLOYMENT_ENTRIES",
    "DEPLOYMENT_STAMP",
    "OK_STATES",
    "PACKAGE_OF_ROW",
    "ReleaseRecorded",
    "RowState",
    "UNSTAMPED_FORMAT",
    "current_deployment_format",
    "evaluate",
    "ledger_directory",
    "read_deployment_stamp",
    "row_format",
    "write_deployment_stamp",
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


UNSTAMPED_FORMAT: Final = 1
"""The format of a row whose stamp file is absent, or holds no such row."""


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


OK_STATES: Final = frozenset({RowState.CURRENT, RowState.NO_TREE})
"""The row states that leave a repository needing nothing, as ``osprey upgrade --check`` judges."""

PACKAGE_OF_ROW: Final = {"deployment": "osprey-framework", "facility": "osprey-facility"}
"""The package whose code reads each row, named when a remedy is to install or reinstall it."""


def ledger_directory(row: str, ledgers: Mapping[str, Path] | None = None) -> Path:
    """The entry directory of ``row``: ``ledgers[row]`` when given, else the shipped one."""
    if ledgers is not None and row in ledgers:
        return ledgers[row]
    if row == _ROW:
        return DEPLOYMENT_ENTRIES
    return format_stamp.FACILITY_ENTRIES


def current_deployment_format(entries: Path | None = None) -> int:
    """The deployment format number the entry folders in ``entries`` reach.

    ``entries`` defaults to :data:`DEPLOYMENT_ENTRIES`; the number is
    :func:`~osprey_facility.ledger.format_reached` of that directory.
    """
    return format_reached(DEPLOYMENT_ENTRIES if entries is None else entries)


def read_deployment_stamp(repo_root: Path) -> StampRead:
    """Read the ``deployment`` row of the stamp in the repository at ``repo_root``."""
    return read_stamp_file(repo_root / DEPLOYMENT_STAMP, _ROW)


def row_format(read: StampRead) -> int:
    """The format a stamp that can be read gives its own row, :data:`UNSTAMPED_FORMAT` when none."""
    return UNSTAMPED_FORMAT if read.number is None else read.number


def evaluate(read: StampRead, current: int) -> RowState:
    """Place the file's own row against ``current``, the installed release's number.

    An unreadable file is :attr:`RowState.UNREADABLE`; any other is at its
    :func:`row_format`. Keys of other rows never change
    the result; this function returns only ``current``, ``older``, ``newer``
    or ``unreadable``.
    """
    if read.error is not None:
        return RowState.UNREADABLE
    number = row_format(read)
    if number < current:
        return RowState.OLDER
    if number > current:
        return RowState.NEWER
    return RowState.CURRENT


class _Auto:
    """The type of :data:`_AUTO`: resolve the release from the running build."""

    def __repr__(self) -> str:
        return "_AUTO"


_AUTO: Final = _Auto()


@dataclass(frozen=True)
class ReleaseRecorded:
    """The OSPREY release the deployment stamp records, before and after a write."""

    before: str | None
    """The release the stamp recorded before the write, or None when it recorded none."""
    after: str | None
    """The release the stamp records now, or None when it records none."""
    unreleased_reason: str | None = None
    """Why the running build recorded nothing, when it is not a released build."""


def write_deployment_stamp(
    repo_root: Path,
    number: int,
    *,
    current: int | None = None,
    release: str | None | _Auto = _AUTO,
) -> ReleaseRecorded:
    """Set the ``deployment`` row of the stamp in the repository at ``repo_root``.

    ``current`` defaults to :func:`current_deployment_format`. The ``.osprey``
    directory is created when missing and removed again when the write is
    refused. Every refusal is a
    :class:`~osprey_facility.format_stamp.StampWriteError`: the one of
    :func:`~osprey_facility.format_stamp.write_stamp_file`, or the sentence
    saying the ``.osprey`` directory cannot be created.

    ``release`` is the OSPREY release to record. By default it is resolved from
    the running build: a released build records exactly its own release, newer
    or older than the one recorded, since the stamp names the release that last
    wrote it; any other build keeps the recorded release (possibly none) and
    says why in :attr:`ReleaseRecorded.unreleased_reason`. ``None`` keeps the
    recorded release and records nothing.
    """
    if not repo_root.is_dir():
        raise StampWriteError(f"{repo_root}: the repository does not exist; nothing to stamp")
    path = repo_root / DEPLOYMENT_STAMP
    read = read_stamp_file(path, _ROW)
    if read.error is not None:
        raise StampWriteError(read.error)
    before = read.release
    reason: str | None = None
    if isinstance(release, _Auto):
        if is_release():
            release = get_release_version()
        else:
            release = None
            reason = (
                f"OSPREY {get_running_version()} is not a released build, so it records no release"
            )
    created = not path.parent.exists()
    try:
        path.parent.mkdir(exist_ok=True)
    except OSError as exc:
        raise StampWriteError(
            f"{path.parent}: the directory cannot be created ({exc.strerror or exc}); "
            f"make {repo_root} writable"
        ) from exc
    try:
        write_stamp_file(
            path,
            _ROW,
            number,
            current=current_deployment_format() if current is None else current,
            release=release,
        )
    except StampWriteError:
        if created:
            with contextlib.suppress(OSError):
                path.parent.rmdir()
        raise
    return ReleaseRecorded(
        before=before,
        after=before if release is None else release,
        unreleased_reason=reason,
    )
