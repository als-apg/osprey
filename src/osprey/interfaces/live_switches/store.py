"""The live-switch store rules: one login directory's records, moves and expiries.

A login directory holds :data:`~osprey.interfaces.live_switches.RECORD_NAME`, a
JSON object mapping a switch name to its record, and
:data:`~osprey.interfaces.live_switches.HISTORY_NAME`, one JSON object a line
for every move and every expiry. Both are written mode 0o644 whatever the
umask, so the admin terminal's own user can read them through its read-only
bind, and only ever by the service, under the directory's ``.lock``.

Reading is pure: :func:`read_record` validates and answers, it never writes and
never applies an expiry. A provisioned directory with no record yet means every
switch on; a missing or unreadable directory, or a record that fails
validation, answers ``unreadable`` so a reader keeps every switch on. A move
re-reads the record under the lock and refuses (409) to overwrite one that
fails validation, leaving it byte-identical for a person to repair.

:func:`parse_move` is the one validator of a move, shared by the service and
the terminal's in-memory backend. Standard library and ``safety_file`` only:
the terminal imports this module without FastAPI.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import math
import os
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from osprey.interfaces.live_switches import HISTORY_NAME, RECORD_NAME, SWITCHABLE
from osprey_connectors.safety_file import atomic_replace

__all__ = [
    "EXPIRY_BY",
    "FILE_MODE",
    "LOCK_NAME",
    "MAX_REASON",
    "UNREADABLE",
    "Applied",
    "Expired",
    "Move",
    "Record",
    "Records",
    "Refused",
    "apply_move",
    "expire_due",
    "parse_move",
    "read_history",
    "saved_detail",
    "read_record",
]

logger = logging.getLogger(__name__)

#: Mode of every file the service writes: the terminal's dropped user reads them.
FILE_MODE: Final = 0o644

#: The lock file every write of one login directory holds.
LOCK_NAME: Final = ".lock"

#: Who a switch that came back on by itself is recorded as set by.
EXPIRY_BY: Final = "expiry"

#: The longest reason a move may carry, in characters.
MAX_REASON: Final = 500

#: What a refused move says when the record could not be read.
UNREADABLE: Final = "The live switches could not be read, so nothing was changed."

_ON: Final = "on"
_OFF: Final = "off"
_SECONDS_PER_HOUR: Final = 3600.0


class Refused(Exception):
    """A move the store will not take. Carries the HTTP status and one sentence."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


@dataclass(frozen=True)
class Record:
    """One switch's state: who set it, when, until when, and why."""

    state: str
    by: str | None
    at: float | None
    until: float | None = None
    reason: str | None = None

    @property
    def on(self) -> bool:
        return self.state == _ON

    def to_json(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "state": self.state,
            "by": self.by,
            "at": self.at,
            "reason": self.reason,
        }
        if self.until is not None:
            doc["until"] = self.until
        return doc


@dataclass(frozen=True)
class Records:
    """One login's records by switch name; ``unreadable`` when they could not be read."""

    by_name: Mapping[str, Record] = field(default_factory=dict)
    unreadable: bool = False


@dataclass(frozen=True)
class Move:
    """A validated move: the switch, its new state, an optional reason and duration."""

    name: str
    state: str
    reason: str | None = None
    hours: float | None = None

    def until(self, now: float) -> float | None:
        """When an off with ``hours`` ends; ``None`` for an open-ended off or an on."""
        if self.state != _OFF or self.hours is None:
            return None
        return now + self.hours * _SECONDS_PER_HOUR


@dataclass(frozen=True)
class Applied:
    """The record a move wrote, and whether it changed the switch's state."""

    record: Record
    changed: bool


@dataclass(frozen=True)
class Expired:
    """A switch that came back on by itself, and the end time it reached."""

    name: str
    until: float


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _representable(epoch: float) -> bool:
    try:
        datetime.fromtimestamp(epoch, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return False
    return True


def _text_or_null(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _record_of(doc: Any) -> Record | None:
    if not isinstance(doc, Mapping):
        return None
    state = doc.get("state")
    if state not in (_ON, _OFF):
        return None
    by, reason = doc.get("by"), doc.get("reason")
    if not _text_or_null(by) or not _text_or_null(reason):
        return None
    at = doc.get("at")
    if at is not None and not _finite(at):
        return None
    if "until" in doc:
        until = doc["until"]
        if not _finite(until):
            return None
    else:
        until = None
    return Record(state=state, by=by, at=at, until=until, reason=reason)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not a number")


def _parse(text: str) -> Records:
    try:
        doc = json.loads(text, parse_constant=_reject_constant)
    except ValueError:
        return Records(unreadable=True)
    if not isinstance(doc, Mapping):
        return Records(unreadable=True)
    by_name: dict[str, Record] = {}
    for name, value in doc.items():
        if name not in SWITCHABLE:
            continue
        record = _record_of(value)
        if record is None:
            return Records(unreadable=True)
        by_name[name] = record
    return Records(by_name=by_name)


def read_record(login_dir: Path | str) -> Records:
    """One login's records. Never writes, never applies an expiry.

    A provisioned directory with no record yet answers every switch on with
    ``unreadable`` false; a missing or unreadable directory, or a record that
    fails validation, answers ``unreadable``.
    """
    directory = Path(login_dir)
    if not directory.is_dir():
        return Records(unreadable=True)
    path = directory / RECORD_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if os.access(directory, os.R_OK | os.X_OK):
            return Records()
        return Records(unreadable=True)
    except (OSError, UnicodeDecodeError):
        return Records(unreadable=True)
    return _parse(text)


def parse_move(body: Any, name: str | None = None) -> Move:
    """Validate one move; the switch is ``name`` when given, else the body's ``name``.

    Only the switches in :data:`~osprey.interfaces.live_switches.SWITCHABLE`
    move (404 otherwise). ``state`` is ``on`` or ``off``; ``reason`` is
    optional; ``hours`` is absent for an open-ended off, else a finite number
    above zero giving an end time a clock can represent, and only with an off
    (422 otherwise). Nothing is saved before this answers.
    """
    if not isinstance(body, Mapping):
        raise Refused(422, "The move is not a JSON object, so nothing was changed.")
    named = body.get("name")
    if name is None:
        name = named
    elif named is not None and named != name:
        raise Refused(422, "The move names two different switches, so nothing was changed.")
    if not isinstance(name, str) or name not in SWITCHABLE:
        raise Refused(404, "There is no live switch by that name, so nothing was changed.")
    state = body.get("state")
    if state not in (_ON, _OFF):
        raise Refused(422, "The move must turn the switch on or off, so nothing was changed.")
    reason = body.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise Refused(422, "The reason must be text, so nothing was changed.")
    reason = (reason or "").strip() or None
    if reason is not None and len(reason) > MAX_REASON:
        raise Refused(
            422,
            f"The reason is longer than {MAX_REASON} characters, so nothing was changed.",
        )
    hours = body.get("hours")
    if hours is not None:
        if state != _OFF:
            raise Refused(422, "Only a switch-off takes a number of hours, so nothing was changed.")
        if not _finite(hours) or hours <= 0:
            raise Refused(
                422, "The number of hours must be a number above zero, so nothing was changed."
            )
        hours = float(hours)
        if not _representable(time.time() + hours * _SECONDS_PER_HOUR):
            raise Refused(422, "That number of hours is too large, so nothing was changed.")
    return Move(name=name, state=state, reason=reason, hours=hours)


def saved_detail(gesture: str, *, changed: bool, until: float | None, reason: str | None) -> str:
    """The audit detail of a saved move, the same whichever store saved it."""
    return (
        f"{gesture} outcome=switch_set changed={changed}"
        f" until={until if until is not None else '-'}"
        f" reason={json.dumps(reason, ensure_ascii=False)}"
    )


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _locked(directory: Path) -> Iterator[None]:
    """Hold the exclusive lock of one login directory."""
    path = directory / LOCK_NAME
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, FILE_MODE)
    except OSError as exc:
        if exc.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
            raise
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _encode(doc: Any, *, indent: int | None = 2) -> bytes:
    text = json.dumps(doc, indent=indent, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def _write_records(directory: Path, by_name: Mapping[str, Record]) -> None:
    doc = {name: record.to_json() for name, record in by_name.items()}
    atomic_replace(directory / RECORD_NAME, _encode(doc), mode=FILE_MODE)


def _append_history(directory: Path, entry: Mapping[str, Any]) -> None:
    data = _encode(dict(entry), indent=None)
    fd = os.open(
        directory / HISTORY_NAME,
        os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW,
        FILE_MODE,
    )
    try:
        os.fchmod(fd, FILE_MODE)
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def apply_move(login_dir: Path | str, move: Move, *, by: str, now: float) -> Applied:
    """Write one move to a login directory and list it in its history.

    The record is re-read under the directory's lock; one that fails
    validation (or a directory that is missing) refuses the move with 409 and
    is left byte-identical.
    """
    directory = Path(login_dir)
    if not directory.is_dir():
        raise Refused(409, UNREADABLE)
    with _locked(directory):
        records = read_record(directory)
        if records.unreadable:
            raise Refused(409, UNREADABLE)
        previous = records.by_name.get(move.name)
        record = Record(state=move.state, by=by, at=now, until=move.until(now), reason=move.reason)
        _write_records(directory, {**records.by_name, move.name: record})
        _append_history(directory, {"kind": "move", "name": move.name, **record.to_json()})
    was_on = previous is None or previous.on
    return Applied(record=record, changed=was_on != record.on)


def expire_due(
    login_dir: Path | str,
    *,
    now: float,
    name: str | None = None,
    until: float | None = None,
) -> list[Expired]:
    """Turn back on every off whose end time has passed; each once only.

    Each such record is rewritten to on (``by: expiry``, ``at`` its end time)
    and gets one ``expiry`` history entry. ``name`` and ``until`` narrow it to
    the one switch a timer was scheduled for, and only while it is still off
    with that same end time. An unreadable record is left as it is.
    """
    directory = Path(login_dir)
    if not directory.is_dir():
        return []

    def due_in(records: Records) -> list[tuple[str, Record]]:
        return [
            (key, record)
            for key, record in records.by_name.items()
            if not record.on
            and record.until is not None
            and record.until <= now
            and (name is None or key == name)
            and (until is None or record.until == until)
        ]

    # Nothing due: leave the directory untouched, lock file included.
    if not due_in(read_record(directory)):
        return []
    with _locked(directory):
        records = read_record(directory)
        if records.unreadable:
            logger.warning("Live switches in %s could not be read; none expired", directory)
            return []
        due = due_in(records)
        if not due:
            return []
        updated = dict(records.by_name)
        for key, record in due:
            updated[key] = Record(state=_ON, by=EXPIRY_BY, at=record.until)
        _write_records(directory, updated)
        for key, _record in due:
            _append_history(directory, {"kind": "expiry", "name": key, **updated[key].to_json()})
    return [
        Expired(name=key, until=record.until) for key, record in due if record.until is not None
    ]


def read_history(login_dir: Path | str) -> list[dict[str, Any]]:
    """One login's moves and expiries, oldest first; a line that does not parse is skipped."""
    path = Path(login_dir) / HISTORY_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    entries: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line, parse_constant=_reject_constant)
        except ValueError:
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries
