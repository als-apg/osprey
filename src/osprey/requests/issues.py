"""The issue pass: posts a receiver's confirmed tracker draft (D15).

**Where it runs.** Inside the record service, as its own task on a short
interval (:data:`ISSUES_INTERVAL_S`), apart from the daily job run. The
terminal never posts: Confirm writes an ``issue`` event to the receiver's
spool, and this pass is the one route from that event to the tracker, so the
tracker token stays in the record service.

**Off until both are set (D18).** A pass does nothing unless
``requests.tracker.url`` names a tracker and the variable named by
``requests.tracker.token_env`` holds a non-empty token (:func:`issues_on`).

**What a pass posts.** For each thread it posts the thread's standing issue
(the newest ``issue`` event the fold accepts) when no successful ``posted``
answers it and no permanent failure has stopped it. Only that event's title,
body and labels are sent: no session, transcript, scrollback, request text or
link back into the deployment. A thread with no ``issue`` event posts nothing,
so filing a request posts nothing.

**What a pass writes.** Each attempt appends one ``posted`` event to the
backend directly, under :data:`~osprey.agent_record.contract.RECORD_SERVICE_IDENTITY`
with a :func:`~osprey.agent_record.contract.record_service_key`. It names the
request and, in ``issue``, the key of the ``issue`` event it answers, and
carries the item's ``url``, or ``error`` and ``permanent``. This module is the
one writer of ``posted`` events the writer inventory allows. Nothing else is
written.

**Failures.** A tracker that does not answer, answers 5xx, 408 or 429 failed
for now: the failure is recorded and the issue is posted again on the next
pass. A failure equal to the one last recorded for that issue appends
nothing, so a tracker that stays down adds a bounded number of entries. Any
other 4xx is permanent: ``posted{error, permanent: true}`` stops the
retries, and the receiver may draft again. Nothing a pass meets, the backend
included, raises into the record service: :func:`run_pass` logs and returns.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, Protocol

from osprey.agent_record.contract import (
    KIND_REQUEST,
    RECORD_SERVICE_IDENTITY,
    REQUEST_EVENT_FIELD,
    REQUEST_ID_FIELD,
    REQUEST_ISSUE_FIELD,
    REQUEST_POSTED,
    UNSPLIT,
    Entry,
    Query,
    RecordBackend,
    ScopeFilter,
    reassemble,
    record_service_key,
)
from osprey.requests.config import RequestsSettings, Tracker
from osprey.requests.state import Request, fold
from osprey.requests.tracker import TrackerClient, TrackerError

logger = logging.getLogger(__name__)

__all__ = [
    "ISSUES_INTERVAL_S",
    "IssueTracker",
    "TrackerFactory",
    "issues_on",
    "request_entries",
    "run",
    "run_pass",
    "tracker_token",
]

#: Seconds between two issue passes.
ISSUES_INTERVAL_S = 60.0

#: Statuses below 500 that still mean "try again later".
_TRANSIENT_4XX = frozenset({408, 429})


class IssueTracker(Protocol):
    """What a pass needs of a tracker client (:class:`~osprey.requests.tracker.TrackerClient`)."""

    def open_item(self, title: str, body: str, labels: Sequence[str] = ()) -> str: ...

    def close(self) -> None: ...


#: Builds a tracker client from the tracker and the token; tests inject a fake.
TrackerFactory = Callable[[Tracker, str], IssueTracker]


def tracker_token(settings: RequestsSettings, env: Mapping[str, str]) -> str | None:
    """The tracker's token from *env*, or ``None`` when no tracker or no token is set."""
    if settings.tracker is None or not settings.token_env:
        return None
    return env.get(settings.token_env) or None


def issues_on(settings: RequestsSettings, env: Mapping[str, str]) -> bool:
    """Whether a tracker is named and the variable ``token_env`` names is non-empty in *env*."""
    return tracker_token(settings, env) is not None


def request_entries(record: RecordBackend) -> list[Entry]:
    """Every whole ``request`` entry; a chunk set with a missing chunk is left out."""
    rows = record.select(ScopeFilter(kinds=frozenset({KIND_REQUEST})), Query())
    groups: dict[str, list[Entry]] = {}
    seen: set[tuple[str, int]] = set()
    for row in rows:
        if row.unique_key in seen:
            continue
        seen.add(row.unique_key)
        groups.setdefault(row.key, []).append(row)
    entries: list[Entry] = []
    for chunks in groups.values():
        whole = reassemble(chunks)
        if whole.body is None:
            continue
        entries.append(replace(whole.first, body=whole.body, chunk=UNSPLIT))
    return entries


def run_pass(
    record: RecordBackend,
    settings: RequestsSettings,
    env: Mapping[str, str],
    *,
    now: datetime | None = None,
    tracker_factory: TrackerFactory = TrackerClient,
) -> int:
    """Post every standing issue that is neither posted nor stopped; never raises.

    Args:
        record: The backend to read requests from and append ``posted`` events to.
        settings: The deployment's ``requests:`` settings.
        env: The environment holding the token variable.
        now: The time the pass folds by and stamps its events with; the wall
            clock when ``None``.
        tracker_factory: Builds the tracker client.

    Returns:
        The number of ``posted`` events appended (0 when the pass is off).
    """
    token = tracker_token(settings, env)
    if token is None or settings.tracker is None:
        return 0
    try:
        moment = now if now is not None else datetime.now(UTC)
        pending = _pending(fold(request_entries(record), now=moment))
        if not pending:
            return 0
        tracker = tracker_factory(settings.tracker, token)
        try:
            return sum(_post_one(record, tracker, request, moment) for request in pending)
        finally:
            tracker.close()
    except Exception:  # a pass never raises into the record service
        logger.exception("the issue pass failed; it is retried on the next pass")
        return 0


async def run(
    record: RecordBackend,
    settings: RequestsSettings,
    env: Mapping[str, str],
    *,
    interval: float = ISSUES_INTERVAL_S,
    tracker_factory: TrackerFactory = TrackerClient,
) -> None:
    """Run :func:`run_pass` now and then every *interval* seconds, until cancelled.

    Each pass runs in a worker thread; on cancel the task waits for a pass in
    flight, so the backend is never closed under it.
    """
    while True:
        future = asyncio.get_running_loop().run_in_executor(
            None,
            lambda: run_pass(record, settings, env, tracker_factory=tracker_factory),
        )
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            await asyncio.wait({future})
            raise
        await asyncio.sleep(interval)


# ---------------------------------------------------------------------------
# One pass
# ---------------------------------------------------------------------------


def _pending(requests: Mapping[str, Request]) -> list[Request]:
    """The requests whose standing issue still needs posting, oldest issue first."""
    kept = [
        r
        for r in requests.values()
        if r.issue is not None
        and (r.posted is None or ("url" not in r.posted and r.posted.get("permanent") is not True))
    ]
    kept.sort(key=lambda r: (r.issue["at"], r.issue["key"]))
    return kept


def _post_one(record: RecordBackend, tracker: IssueTracker, request: Request, now: datetime) -> int:
    """Post *request*'s standing issue; the number of events appended (0 or 1)."""
    issue = request.issue
    if issue is None:  # _pending keeps only requests with an issue
        return 0
    try:
        url = tracker.open_item(issue["title"], issue["body"], tuple(issue["labels"]))
    except Exception as exc:  # every failure is recorded, never raised
        error, permanent = _failure(exc)
        logger.warning(
            "posting the issue of request %s failed (%s): %s",
            request.id,
            "permanent" if permanent else "retried",
            error,
        )
        last = request.posted or {}
        if not permanent and last.get("error") == error and last.get("permanent") is not True:
            return 0
        _append(record, request.id, issue["key"], now, error=error, permanent=permanent)
        return 1
    _append(record, request.id, issue["key"], now, url=url)
    return 1


def _failure(exc: Exception) -> tuple[str, bool]:
    """A short reason for *exc*, and whether retrying cannot help."""
    if not isinstance(exc, TrackerError):
        return f"the issue pass failed ({type(exc).__name__})", False
    status = exc.status
    permanent = status is not None and 400 <= status < 500 and status not in _TRANSIENT_4XX
    return exc.reason, permanent


def _append(
    record: RecordBackend,
    request_id: str,
    issue_key: str,
    now: datetime,
    *,
    url: str | None = None,
    error: str | None = None,
    permanent: bool = False,
) -> None:
    body: dict[str, Any] = {
        REQUEST_EVENT_FIELD: REQUEST_POSTED,
        REQUEST_ID_FIELD: request_id,
        REQUEST_ISSUE_FIELD: issue_key,
    }
    if url is not None:
        body["url"] = url
    else:
        body["error"] = error
        body["permanent"] = permanent
    record.append(
        [
            Entry(
                key=record_service_key(uuid.uuid4().hex),
                kind=KIND_REQUEST,
                ts=now,
                identity=RECORD_SERVICE_IDENTITY,
                body=body,
            )
        ]
    )
