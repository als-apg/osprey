"""The daily removal of arrival days past the retention window.

:func:`run_retention` is the scheduler's second daily job, run only after
:func:`osprey.agent_record.archive.run_export` returned
(:mod:`osprey.agent_record.scheduler`), which looks it up on this module by
name at every run.

The window is ``retention_days`` UTC days before the run's day: an arrival day
before ``today - retention_days`` is past retention. A day past retention is
removed only when the archive holds it, that is when it is in
:func:`osprey.agent_record.archive.exported_days`; the removal stops before the
oldest day the archive does not hold, so an export outage longer than the
window removes nothing and an unexported day is never skipped over. Removal
drops whole arrival days through
:meth:`~osprey.agent_record.contract.RecordBackend.delete_arrived_before`; the
ingest state is never removed.

The entries of a request are dropped by the request's close day, not their
arrival day: every ``request`` entry of a request that is still open, or that
closed on or after the window's first day, is spared by the removal. So are the
entries of the session the sender attached, up to the request's ``filed_at``
(D9): the receiver reads them for as long as the request is in the record.
Entries of that session after ``filed_at`` go by their arrival day as before.
The cutoff is kept in the record's state
(:data:`~osprey.agent_record.contract.RETENTION_STATE`).

A removed day stays out of the record: the transcript tailer's retention floor
is never later than the oldest arrival day the record still holds whole, so a
rewritten transcript's expired lines are skipped rather than inserted again,
and the export never revisits a day before it. A day before the kept cutoff
holds only spared entries and is not held whole
(:func:`~osprey.agent_record.contract.oldest_whole_day`), so a request waiting
for months moves neither.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from osprey.agent_record.archive import exported_days, oldest_arrival_day
from osprey.agent_record.contract import (
    KIND_REQUEST,
    REQUEST_ID_FIELD,
    RETENTION_BEFORE_FIELD,
    RETENTION_STATE,
    STATE_TIME_FIELD,
    UNSPLIT,
    Entry,
    Query,
    RecordBackend,
    ScopeFilter,
    reassemble,
    state_time,
)
from osprey.requests import state as request_state

__all__ = ["run_retention", "spared_keys"]

_FOLD_KINDS = frozenset({KIND_REQUEST})


def run_retention(
    record: RecordBackend, now: datetime, retention_days: int, archive_root: Path
) -> int:
    """Remove the exported arrival days of *record* that are past retention as of *now*.

    The entries of requests open, or closed within the window, and of the
    sessions they attached up to their filing, are spared (:func:`spared_keys`). The days removed run from the record's oldest arrival day up to, not
    including, the earlier of ``retention_days`` days before *now*'s UTC day
    and the oldest day in that span the archive does not hold.

    Args:
        record: The record backend the service runs.
        now: The scheduler's clock reading for this run (aware UTC).
        retention_days: The retention window in days (at least 1).
        archive_root: The archive root whose exported days retention may remove.

    Returns:
        The number of entries removed.

    Raises:
        ValueError: If *retention_days* is below 1.
        RecordBackendError: If the record cannot say which days it holds, or
            the removal fails.
        OSError: If a manifest of the archive cannot be read.
    """
    if retention_days < 1:
        raise ValueError(f"retention_days must be at least 1, not {retention_days}")
    oldest = oldest_arrival_day(record)
    if oldest is None:
        return 0
    window = now.astimezone(UTC).date() - timedelta(days=retention_days)
    done = exported_days(archive_root)
    cutoff = oldest
    while cutoff < window and cutoff in done:
        cutoff += timedelta(days=1)
    if cutoff <= oldest:
        return 0
    removed = record.delete_arrived_before(cutoff, spared_keys(record, now, window))
    record.put_state(
        RETENTION_STATE,
        {RETENTION_BEFORE_FIELD: cutoff.isoformat(), STATE_TIME_FIELD: state_time(now)},
    )
    return removed


def spared_keys(record: RecordBackend, now: datetime, window: date) -> frozenset[str]:
    """The keys retention spares as of *now*, for a window starting on *window*.

    A request is kept while it is open as of *now* or closed on or after
    *window*. Its entries are its ``filed`` entry, keyed by the request's id,
    and every ``request`` entry naming it. A kept request that attached a
    session also keeps that session's entries up to and including its
    ``filed_at`` (D9); when several kept requests attached one session, the
    latest ``filed_at`` bounds it. An entry whose chunk set is incomplete folds
    to nothing and is not spared.

    Raises:
        RecordBackendError: If the record cannot be read.
    """
    rows = record.select(ScopeFilter(kinds=_FOLD_KINDS), Query())
    groups: dict[str, list[Entry]] = {}
    seen: set[tuple[str, int]] = set()
    for row in rows:
        if row.unique_key not in seen:
            seen.add(row.unique_key)
            groups.setdefault(row.key, []).append(row)
    entries: list[Entry] = []
    for chunks in groups.values():
        whole = reassemble(chunks)
        if whole.body is None:
            continue
        entries.append(replace(whole.first, body=whole.body, chunk=UNSPLIT))
    kept = [
        request
        for request in request_state.fold(entries, now=now).values()
        if request.closed_at is None or request.closed_at.astimezone(UTC).date() >= window
    ]
    kept_ids = {request.id for request in kept}
    spared = {entry.key for entry in entries if entry.key in kept_ids or _names(entry) in kept_ids}
    spared |= _attached(record, kept)
    return frozenset(spared)


def _attached(record: RecordBackend, kept: list[request_state.Request]) -> set[str]:
    """The keys of the attached sessions' entries up to the filing of each request in *kept*."""
    until: dict[str, datetime] = {}
    for request in kept:
        if request.session_id:
            bound = until.get(request.session_id)
            if bound is None or request.filed_at > bound:
                until[request.session_id] = request.filed_at
    if not until:
        return set()
    rows = record.select(ScopeFilter(session_ids=frozenset(until)), Query())
    return {row.key for row in rows if row.session_id in until and row.ts <= until[row.session_id]}


def _names(entry: Entry) -> str | None:
    """The request a ``request`` entry names, or ``None``."""
    request_id = entry.body.get(REQUEST_ID_FIELD)
    return request_id if isinstance(request_id, str) else None
