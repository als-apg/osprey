"""The tracker mirror: a one-way copy of each request on the deployment's tracker.

**Where it runs (D14).** Inside the record service, as its own task on a short
interval (:data:`MIRROR_INTERVAL_S`), apart from the daily job run. The pass
reads the backend directly, folds the ``request`` entries and posts what the
tracker has not seen yet. It never runs in a terminal or a dispatch worker.

**Off until both are set (D15).** A pass does nothing unless
``requests.mirror.tracker`` names a tracker and the variable named by
``requests.mirror.token_env`` holds a non-empty token (:func:`mirror_on`).

**What a pass posts.** For each request with no successful ``opened`` mirror
event it opens one item; for each mirrored request whose outcome (accepted,
live, declined, withdrawn, closed) is not yet noted it adds that outcome to the
item. What is already posted is read from :attr:`Request.mirror
<osprey.requests.state.Request.mirror>`, so the record alone remembers it.
Problems filed through Feedback and seeded requests are never mirrored.

**What a pass writes (D7).** Each attempt appends one ``mirror`` event to the
backend directly, under :data:`~osprey.agent_record.contract.RECORD_SERVICE_IDENTITY`
with a :func:`~osprey.agent_record.contract.record_service_key`, naming the
request, ``status`` (``ok`` or ``failed``), ``posted`` (``opened`` or the
outcome) and ``url`` or ``error``. This module is the one writer the writer
inventory allows to do so. A failure equal to the last one recorded on the
request appends nothing, so a tracker that stays down adds a bounded number of
entries.

**Failures.** A tracker failure is recorded on the request and retried on the
next pass. Nothing a pass meets, the backend included, raises into the
record service: :func:`run_pass` logs and returns.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, Protocol

from osprey.agent_record.contract import (
    KIND_REQUEST,
    RECORD_SERVICE_IDENTITY,
    REQUEST_EVENT_FIELD,
    REQUEST_ID_FIELD,
    REQUEST_MIRROR,
    REQUEST_POSTED_FIELD,
    UNSPLIT,
    Entry,
    Query,
    RecordBackend,
    ScopeFilter,
    reassemble,
    record_service_key,
)
from osprey.requests.config import MirrorTracker, RequestsSettings
from osprey.requests.state import (
    MIRROR_FAILED,
    MIRROR_OK,
    MIRROR_OPENED,
    ORIGIN_FEEDBACK,
    STATE_LIVE,
    STATE_WAITING,
    Request,
    fold,
)
from osprey.requests.tracker import TrackerClient, TrackerError

logger = logging.getLogger(__name__)

__all__ = [
    "MIRROR_INTERVAL_S",
    "Tracker",
    "mirror_on",
    "run",
    "run_pass",
]

#: Seconds between two mirror passes.
MIRROR_INTERVAL_S = 60.0


class Tracker(Protocol):
    """What a pass needs of a tracker client (:class:`~osprey.requests.tracker.TrackerClient`)."""

    def open_item(self, title: str, body: str) -> str: ...

    def add_note(self, item_url: str, body: str) -> str: ...

    def close(self) -> None: ...


#: Builds the tracker client of one pass from the tracker and the token.
TrackerFactory = Callable[[MirrorTracker, str], Tracker]


def _token(settings: RequestsSettings, env: Mapping[str, str]) -> str | None:
    if settings.mirror is None or not settings.token_env:
        return None
    return env.get(settings.token_env) or None


def mirror_on(settings: RequestsSettings, env: Mapping[str, str]) -> bool:
    """Whether a tracker is named and the variable ``token_env`` names is non-empty in *env*."""
    return _token(settings, env) is not None


def run_pass(
    record: RecordBackend,
    settings: RequestsSettings,
    env: Mapping[str, str],
    *,
    now: datetime | None = None,
    tracker_factory: TrackerFactory = TrackerClient,
) -> int:
    """Post every new request and every unnoted outcome; never raises.

    Args:
        record: The backend to read requests from and append ``mirror`` events to.
        settings: The deployment's ``requests:`` settings.
        env: The environment holding the token variable.
        now: The time the pass judges Notice expiry by and stamps its events
            with; the wall clock when ``None``.
        tracker_factory: Builds the tracker client; tests inject a fake.

    Returns:
        The number of ``mirror`` events appended (0 when the mirror is off).
    """
    token = _token(settings, env)
    if token is None or settings.mirror is None:
        return 0
    try:
        moment = now if now is not None else datetime.now(UTC)
        requests = _mirrorable(fold(_request_entries(record), now=moment))
        if not requests:
            return 0
        tracker = tracker_factory(settings.mirror, token)
        try:
            appended = 0
            for request in requests:
                appended += _mirror_one(record, tracker, request, moment)
            return appended
        finally:
            tracker.close()
    except Exception:  # a pass never raises into the record service
        logger.exception("the tracker mirror pass failed; it is retried on the next pass")
        return 0


async def run(
    record: RecordBackend,
    settings: RequestsSettings,
    env: Mapping[str, str],
    *,
    interval: float = MIRROR_INTERVAL_S,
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


def _request_entries(record: RecordBackend) -> list[Entry]:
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


def _mirrorable(requests: Mapping[str, Request]) -> list[Request]:
    """The requests the mirror posts, oldest filed first."""
    kept = [r for r in requests.values() if r.origin != ORIGIN_FEEDBACK and not r.seeded]
    kept.sort(key=lambda r: (r.filed_at, r.id))
    return kept


def _mirror_one(record: RecordBackend, tracker: Tracker, request: Request, now: datetime) -> int:
    """Post what *request* still lacks on the tracker; the number of events appended."""
    mirror = request.mirror or {}
    last_error = mirror.get("error") if mirror.get("status") == MIRROR_FAILED else None
    url = mirror.get("url")
    appended = 0
    if not url:
        try:
            url = tracker.open_item(_item_title(request), _item_body(request))
        except Exception as exc:  # every failure is recorded, never raised
            return _failed(record, request, MIRROR_OPENED, _reason(exc), last_error, now)
        _append(record, request, now, status=MIRROR_OK, posted=MIRROR_OPENED, url=url)
        appended += 1
        last_error = None
    outcome = request.state
    if outcome == STATE_WAITING or outcome in mirror.get("noted", ()):
        return appended
    try:
        tracker.add_note(url, _outcome_note(request))
    except Exception as exc:  # every failure is recorded, never raised
        return appended + _failed(record, request, outcome, _reason(exc), last_error, now)
    _append(record, request, now, status=MIRROR_OK, posted=outcome, url=url)
    return appended + 1


def _failed(
    record: RecordBackend,
    request: Request,
    posted: str,
    error: str,
    last_error: str | None,
    now: datetime,
) -> int:
    """Record a failed post unless it repeats the last failure recorded on *request*."""
    logger.warning("mirroring request %s (%s) failed: %s", request.id, posted, error)
    if error == last_error:
        return 0
    _append(record, request, now, status=MIRROR_FAILED, posted=posted, error=error)
    return 1


def _reason(exc: Exception) -> str:
    if isinstance(exc, TrackerError):
        return exc.reason
    return f"the mirror pass failed ({type(exc).__name__})"


def _append(
    record: RecordBackend,
    request: Request,
    now: datetime,
    *,
    status: str,
    posted: str,
    url: str | None = None,
    error: str | None = None,
) -> None:
    body: dict[str, Any] = {
        REQUEST_EVENT_FIELD: REQUEST_MIRROR,
        REQUEST_ID_FIELD: request.id,
        "status": status,
        REQUEST_POSTED_FIELD: posted,
    }
    if url is not None:
        body["url"] = url
    if error is not None:
        body["error"] = error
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


# ---------------------------------------------------------------------------
# What is posted
# ---------------------------------------------------------------------------


def _item_title(request: Request) -> str:
    return f"[{request.kind}] {request.title}".strip()


def _item_body(request: Request) -> str:
    lines = [
        request.text,
        "",
        f"- Kind: {request.kind}",
        f"- From: {request.sender}",
        f"- Filed: {request.filed_at.isoformat()}",
    ]
    if request.origin:
        lines.append(f"- Origin: {request.origin}")
    for name, value in request.facts.items():
        lines.append(f"- {name}: {value}")
    lines += ["", f"Request {request.id} in the agent record."]
    return "\n".join(lines)


def _outcome_note(request: Request) -> str:
    if request.state == STATE_LIVE:
        # Who marked it live and when: the live event, not the acceptance.
        by, at = request.live_by, request.closed_at
    else:
        by, at = request.decided_by, request.decided_at or request.closed_at
    who = f" by {by}" if by else ""
    when = f" at {at.isoformat()}" if at is not None else ""
    note = f"{request.state.capitalize()}{who}{when}."
    if request.reason:
        note += f"\n\nReason: {request.reason}"
    return note
