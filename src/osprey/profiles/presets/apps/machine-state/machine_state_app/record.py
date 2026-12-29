"""The record of who saved, marked and deleted the saved states, and the lock on them.

:data:`RECORD_NAME` holds one JSON line per save, deletion and reference mark. The line
is written first and taken back when the change itself fails, so no change is without
one. The reference is the state the last mark names.

The record is also the lock. A change holds it alone and a reader shares it, so nobody
sees half a change.
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import time
from collections.abc import Callable, Iterator, Sequence
from io import FileIO
from pathlib import Path
from typing import Literal, Self

from pydantic import ValidationError, model_validator

from machine_state_app.shapes import StateId, StateName, Text
from osprey_connectors.safety_file import SHARED_FILE_MODE
from osprey_connectors.v2.record import Instant, Record

logger = logging.getLogger(__name__)

RECORD_NAME = "record.jsonl"
_LOCK_TIMEOUT_S = 5.0
_LOCK_POLL_S = 0.02


class StoreUnavailableError(Exception):
    """The saved states cannot be read or written now; the message says why."""


class RecordLine(Record):
    """One line of the record: who did what to which state, and when."""

    at: Instant
    person: Text
    #: The person asked the agent to do it.
    by_agent: bool
    action: Literal["save", "delete", "mark"]
    #: ``None`` only for a mark: no state is the reference any more.
    id: StateId | None
    #: The state's name, on the line that saves it.
    name: StateName | None = None

    @model_validator(mode="after")
    def _names_its_state(self) -> Self:
        if self.id is None and self.action != "mark":
            raise ValueError("a save or a deletion names its state")
        if (self.name is not None) != (self.action == "save"):
            raise ValueError("a save, and no other, states the name")
        return self


class HeldRecord:
    """The record while a request holds it: what it said when it was opened, and one more line.

    Raises:
        StoreUnavailableError: a line cannot be read. It could be the mark in force, so
            what the others say is not enough.
    """

    def __init__(self, file: FileIO) -> None:
        self._file = file
        lines = _lines(file)
        #: The mark in force, which names no state once the reference was unmarked.
        self.mark = _mark(lines)
        #: The line that saved each state, by id, without the states deleted since.
        self.saves = _saves(lines)

    @property
    def marked(self) -> str | None:
        """The id of the reference, or ``None`` when no state is marked."""
        return self.mark.id if self.mark else None

    def append(self, line: RecordLine, apply: Callable[[], None] | None = None) -> None:
        """Write *line*, then make the change; take the line back when that fails."""
        size = len(_complete(self._file))
        self._file.truncate(size)
        try:
            rest = memoryview(line.model_dump_json().encode() + b"\n")
            while rest:
                rest = rest[self._file.write(rest) :]
            os.fsync(self._file.fileno())
            if apply is not None:
                apply()
        except OSError:
            self._file.truncate(size)
            raise


@contextlib.contextmanager
def hold_record(directory: Path, *, alone: bool) -> Iterator[HeldRecord]:
    """The record in *directory*, made if need be, held until the caller is done.

    *alone* keeps out every other request, which a change needs; without it only the
    changes are kept out. The lock is on an open file, so it holds between threads as
    between processes.

    Raises:
        StoreUnavailableError: the record cannot be opened, read or had in time, or the
            caller's own work on the files failed.
    """
    how = fcntl.LOCK_EX if alone else fcntl.LOCK_SH
    try:
        with FileIO(directory / RECORD_NAME, "a+", opener=_open_record) as file:
            deadline = time.monotonic() + _LOCK_TIMEOUT_S
            while True:
                try:
                    fcntl.flock(file, how | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise StoreUnavailableError(
                            "Another change to the saved states does not finish; try again"
                        ) from None
                    time.sleep(_LOCK_POLL_S)
            yield HeldRecord(file)
    except OSError as e:
        logger.warning("The saved states in %s cannot be used: %s", directory, e)
        raise StoreUnavailableError(
            f"The saved states in {directory} cannot be read or written: {e.strerror}"
        ) from e


def first_fault(error: ValidationError) -> str:
    """The first thing wrong, in one line."""
    first = error.errors()[0]
    where = ".".join(map(str, first["loc"]))
    return f"{where}: {first['msg']}" if where else first["msg"]


def _open_record(path: str, flags: int) -> int:
    return os.open(path, flags | os.O_NOFOLLOW, SHARED_FILE_MODE)


def _complete(record: FileIO) -> bytes:
    """The record's whole lines. A crash can cut the last one short: its change never began."""
    record.seek(0)
    data = record.readall()
    return data[: data.rfind(b"\n") + 1]


def _lines(record: FileIO) -> list[RecordLine]:
    lines = []
    for number, text in enumerate(_complete(record).splitlines(), 1):
        try:
            lines.append(RecordLine.model_validate_json(text))
        except ValidationError as e:
            raise StoreUnavailableError(
                f"Line {number} of the record of saved states ({record.name}) "
                f"cannot be read: {first_fault(e)}"
            ) from e
    return lines


def _mark(lines: Sequence[RecordLine]) -> RecordLine | None:
    return next((line for line in reversed(lines) if line.action == "mark"), None)


def _saves(lines: Sequence[RecordLine]) -> dict[str, RecordLine]:
    saves: dict[str, RecordLine] = {}
    for line in lines:
        if line.id is not None and line.action == "save":
            saves[line.id] = line
        elif line.id is not None and line.action == "delete":
            saves.pop(line.id, None)
    return saves
