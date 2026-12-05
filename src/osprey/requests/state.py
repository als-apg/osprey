"""What a request is: the fold of its record entries.

A request is never stored as a row that changes. It is the fold of appended
``request`` entries (an event log, D1) plus, for a Problem filed through
Feedback, the one feedback entry stamped ``request_kind`` (D4). :func:`fold` is
the only place that turns entries into :class:`Request` values, and it is pure:
the same entries and the same ``now`` always give the same answer.

**Authority (D2).** A spool proves only who wrote a line, never that the writer
was allowed to. So the record service stamps each arriving entry with its
author's ``standing`` at that moment (``person``, ``receiver``, ``host``, or
absent for none), and the fold reads only that stamp, never a roster. It
ignores, and so never shows:

* a filing whose author had no standing (a shared card, a service);
* a Notice filed by an author who was neither receiver nor host;
* a decision (``accepted``, ``declined``) or ``live`` by an author who was
  neither receiver nor host, which includes a sender answering their own
  request;
* a withdrawal of a request by anyone but its sender, and of a Notice by anyone
  who was neither receiver nor host;
* a reply by anyone who is neither the sender, a receiver nor the host;
* a ``mirror`` or ``change`` event not written under
  :data:`RECORD_SERVICE_IDENTITY`.

The host has a receiver's rights for every event.

**Order (D3).** Every entry of a request is collected before any rule runs, so
an event that arrived before its filing still counts. Among the authorised
``accepted``, ``declined`` and ``withdrawn`` events the earliest by arrival
order (:func:`~osprey.agent_record.contract.arrival_order`) is the outcome; the
rest are ignored. Arrival order decides nothing else: the thread and every time
on a request are the entries' own times. A Notice takes no decision; its one
outcome is a withdrawal. ``live`` counts on an accepted request only.

**Notices (D17).** An open Notice reads ``waiting`` and closes
:data:`NOTICE_LIFETIME` after it was posted, judged against ``now``. A
withdrawal written after that moment does not reopen or re-close it.

**Feedback (D4).** A feedback entry is heavy: it carries the rendered session
context and the scrollback. The fold reads only its light fields (the stamp,
``excerpt`` and ``text``), so a reader may hand it entries without the heavy
ones.

**Prepared changes (D34).** ``change`` events fold to :attr:`Request.change`:
the first ``prepared`` and its ``field``, ``old`` and ``new``, the first
``skipped``, the first ``closed``, and the ``error`` of the last event when that
event is a failure. They never alter the state or the outcome.

**Read state.** :func:`unread_for` judges a ``seen`` event by its own time: it
covers everything on the request at or before that time.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Any

from osprey.agent_record.contract import (
    FEEDBACK_REQUEST_KIND_FIELD,
    KIND_FEEDBACK,
    KIND_REQUEST,
    RECORD_SERVICE_IDENTITY,
    REQUEST_ACCEPTED,
    REQUEST_CHANGE,
    REQUEST_CLIENT_TOKEN_FIELD,
    REQUEST_DECLINED,
    REQUEST_EVENT_FIELD,
    REQUEST_FILED,
    REQUEST_ID_FIELD,
    REQUEST_LIVE,
    REQUEST_MIRROR,
    REQUEST_POSTED_FIELD,
    REQUEST_REPLY,
    REQUEST_SEEDED_FIELD,
    REQUEST_SEEN,
    REQUEST_SUBJECT_KEY_FIELD,
    REQUEST_VIA_FIELD,
    REQUEST_WITHDRAWN,
    STANDING_FIELD,
    Entry,
    arrival_order,
)

__all__ = [
    "CHANGE_CLOSED",
    "CHANGE_ERROR",
    "CHANGE_HELD_BY",
    "CHANGE_PREPARED",
    "CHANGE_SKIPPED",
    "KINDS",
    "LIVE_CAUSE_FIELD",
    "LIVE_CAUSE_LIMITS",
    "MIRROR_OPENED",
    "NOTICE_LIFETIME",
    "RECORD_SERVICE_IDENTITY",
    "STANDINGS",
    "STATES",
    "Message",
    "Request",
    "duplicate_of",
    "fold",
    "unread_for",
]

KIND_PUBLISH = "publish"
KIND_ACCESS = "access"
KIND_MACHINE_DATA = "machine_data"
KIND_ENVIRONMENT = "environment"
KIND_PROBLEM = "problem"
KIND_AGENT = "agent"
KIND_NOTICE = "notice"
#: Every kind of request, in the order every surface lists them.
KINDS: tuple[str, ...] = (
    KIND_PUBLISH,
    KIND_ACCESS,
    KIND_MACHINE_DATA,
    KIND_ENVIRONMENT,
    KIND_PROBLEM,
    KIND_AGENT,
    KIND_NOTICE,
)

STATE_WAITING = "waiting"
STATE_ACCEPTED = "accepted"
STATE_LIVE = "live"
STATE_DECLINED = "declined"
STATE_WITHDRAWN = "withdrawn"
#: A Notice past :data:`NOTICE_LIFETIME`; no other kind reads ``closed``.
STATE_CLOSED = "closed"
#: Every state a request can be in.
STATES: tuple[str, ...] = (
    STATE_WAITING,
    STATE_ACCEPTED,
    STATE_LIVE,
    STATE_DECLINED,
    STATE_WITHDRAWN,
    STATE_CLOSED,
)

STANDING_PERSON = "person"
STANDING_RECEIVER = "receiver"
STANDING_HOST = "host"
#: The standings the record service stamps at ingest; an absent stamp is none.
STANDINGS: tuple[str, ...] = (STANDING_PERSON, STANDING_RECEIVER, STANDING_HOST)

#: How long a Notice stays open without a withdrawal.
NOTICE_LIFETIME = timedelta(days=30)

#: The ``posted`` value of a ``mirror`` event that opened the tracker item; any
#: other value names the outcome it noted.
MIRROR_OPENED = "opened"
MIRROR_OK = "ok"
MIRROR_FAILED = "failed"

#: The body fields of a ``change`` event, one per event: the pull or merge
#: request opened (with ``field``, ``old``, ``new``), why the request is not
#: preparable, what closing it found, and why an attempt failed. A skip
#: because another request holds the channel's change also names that
#: request in ``held_by``.
CHANGE_PREPARED = "prepared"
CHANGE_SKIPPED = "skipped"
CHANGE_HELD_BY = "held_by"
CHANGE_CLOSED = "closed"
CHANGE_ERROR = "error"

#: The body field of a ``live`` event that says why it was written, and its
#: one value: the start step (or ``osprey requests answered``) found the
#: built limits admit the asked value. A ``live`` without it is a receiver's
#: or the host's own word.
LIVE_CAUSE_FIELD = "cause"
LIVE_CAUSE_LIMITS = "limits_admit"

#: The origin of a Problem filed through Feedback.
ORIGIN_FEEDBACK = "feedback"

_ANSWERING = frozenset({STANDING_RECEIVER, STANDING_HOST})
_OUTCOMES = frozenset({REQUEST_ACCEPTED, REQUEST_DECLINED, REQUEST_WITHDRAWN})
_EMPTY: Mapping[str, Any] = MappingProxyType({})


@dataclass(frozen=True)
class Message:
    """One reply on a request's thread."""

    author: str
    at: datetime
    text: str
    via: str | None = None


@dataclass(frozen=True)
class Request:
    """A request as its entries fold to it."""

    id: str
    kind: str
    title: str
    text: str
    sender: str
    filed_at: datetime
    origin: str
    facts: Mapping[str, Any] = field(hash=False)
    subject_key: str | None
    client_token: str | None
    state: str
    decided_by: str | None
    decided_at: datetime | None
    reason: str | None
    closed_at: datetime | None
    thread: tuple[Message, ...]
    mirror: Mapping[str, Any] | None = field(hash=False)
    seeded: bool
    change: Mapping[str, Any] | None = field(default=None, hash=False)
    #: Who wrote the ``live`` event that made the request live, and its
    #: :data:`LIVE_CAUSE_FIELD`; ``None`` for a request that is not live.
    live_by: str | None = None
    live_cause: str | None = None


# ---------------------------------------------------------------------------
# Reading one entry
# ---------------------------------------------------------------------------


def _standing(entry: Entry) -> str | None:
    value = entry.body.get(STANDING_FIELD)
    return value if value in STANDINGS else None


def _str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _opt_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


@dataclass(frozen=True)
class _Filing:
    entry: Entry
    kind: str
    title: str
    text: str
    origin: str
    facts: Mapping[str, Any]
    subject_key: str | None
    client_token: str | None
    seeded: bool


def _filing(entry: Entry) -> _Filing | None:
    """The filing *entry* makes, or ``None`` when it is none or is not authorised."""
    standing = _standing(entry)
    if standing is None:
        return None
    body = entry.body
    if entry.kind == KIND_FEEDBACK:
        if body.get(FEEDBACK_REQUEST_KIND_FIELD) != KIND_PROBLEM:
            return None
        excerpt = _str(body.get("excerpt"))
        return _Filing(
            entry=entry,
            kind=KIND_PROBLEM,
            title=excerpt,
            text=_str(body.get("text")) or excerpt,
            origin=ORIGIN_FEEDBACK,
            facts=_EMPTY,
            subject_key=None,
            client_token=None,
            seeded=False,
        )
    kind = body.get("kind")
    if kind not in KINDS:
        return None
    if kind == KIND_NOTICE and standing not in _ANSWERING:
        return None
    facts = body.get("facts")
    return _Filing(
        entry=entry,
        kind=kind,
        title=_str(body.get("title")),
        text=_str(body.get("text")),
        origin=_str(body.get("origin")),
        facts=MappingProxyType(dict(facts)) if isinstance(facts, Mapping) else _EMPTY,
        subject_key=_opt_str(body.get(REQUEST_SUBJECT_KEY_FIELD)),
        client_token=_opt_str(body.get(REQUEST_CLIENT_TOKEN_FIELD)),
        seeded=body.get(REQUEST_SEEDED_FIELD) is True,
    )


def _authorised(entry: Entry, name: str, filing: _Filing) -> bool:
    """Whether the author of event *name* in *entry* had the right to write it (D2)."""
    if name in (REQUEST_MIRROR, REQUEST_CHANGE):
        return entry.identity == RECORD_SERVICE_IDENTITY
    standing = _standing(entry)
    is_sender = entry.identity == filing.entry.identity
    notice = filing.kind == KIND_NOTICE
    if name == REQUEST_REPLY:
        return is_sender or standing in _ANSWERING
    if name in (REQUEST_ACCEPTED, REQUEST_DECLINED, REQUEST_LIVE):
        return not notice and standing in _ANSWERING
    if name == REQUEST_WITHDRAWN:
        return standing in _ANSWERING if notice else is_sender
    return False


# ---------------------------------------------------------------------------
# The fold
# ---------------------------------------------------------------------------


def fold(entries: Iterable[Entry], *, now: datetime) -> dict[str, Request]:
    """Every request *entries* hold, keyed by id, with its state as of *now*.

    Entries of other kinds, unstamped feedback entries, ``seen`` events, events
    naming no known filing and events their author had no right to write are
    ignored.
    """
    filings: dict[str, _Filing] = {}
    events: dict[str, list[tuple[str, Entry]]] = {}
    for entry in entries:
        if entry.kind == KIND_FEEDBACK:
            if entry.key not in filings and (found := _filing(entry)) is not None:
                filings[entry.key] = found
            continue
        if entry.kind != KIND_REQUEST:
            continue
        name = entry.body.get(REQUEST_EVENT_FIELD)
        if name == REQUEST_FILED:
            if entry.key not in filings and (found := _filing(entry)) is not None:
                filings[entry.key] = found
        elif name in (
            REQUEST_REPLY,
            REQUEST_ACCEPTED,
            REQUEST_DECLINED,
            REQUEST_LIVE,
            REQUEST_WITHDRAWN,
            REQUEST_MIRROR,
            REQUEST_CHANGE,
        ):
            request_id = entry.body.get(REQUEST_ID_FIELD)
            if isinstance(request_id, str) and request_id:
                events.setdefault(request_id, []).append((name, entry))
    return {
        request_id: _request(filing, events.get(request_id, ()), now)
        for request_id, filing in filings.items()
    }


def _request(filing: _Filing, events: Iterable[tuple[str, Entry]], now: datetime) -> Request:
    allowed = [(n, e) for n, e in events if _authorised(e, n, filing)]
    by_arrival = sorted(allowed, key=lambda item: arrival_order(item[1]))

    outcome = next(((n, e) for n, e in by_arrival if n in _OUTCOMES), None)
    state, decided_by, decided_at, reason, closed_at = STATE_WAITING, None, None, None, None
    live_by, live_cause = None, None
    if outcome is not None:
        name, entry = outcome
        state = name
        decided_by, decided_at = entry.identity, entry.ts
        reason = _opt_str(entry.body.get("reason"))
        if name != REQUEST_ACCEPTED:
            closed_at = entry.ts
        else:
            lives = [e for n, e in allowed if n == REQUEST_LIVE]
            if lives:
                first = min(lives, key=lambda e: (e.ts, e.key))
                state, closed_at = STATE_LIVE, first.ts
                live_by, live_cause = first.identity, _opt_str(first.body.get(LIVE_CAUSE_FIELD))

    filed_at = filing.entry.ts
    if filing.kind == KIND_NOTICE:
        expires = filed_at + NOTICE_LIFETIME
        withdrawn_in_time = (
            state == STATE_WITHDRAWN and decided_at is not None and (decided_at < expires)
        )
        if not withdrawn_in_time and now >= expires:
            state, closed_at = STATE_CLOSED, expires
            decided_by, decided_at, reason = None, None, None

    replies = sorted((e for n, e in allowed if n == REQUEST_REPLY), key=lambda e: (e.ts, e.key))
    thread = tuple(
        Message(
            author=e.identity,
            at=e.ts,
            text=_str(e.body.get("text")),
            via=_opt_str(e.body.get(REQUEST_VIA_FIELD)),
        )
        for e in replies
    )

    return Request(
        id=filing.entry.key,
        kind=filing.kind,
        title=filing.title,
        text=filing.text,
        sender=filing.entry.identity,
        filed_at=filed_at,
        origin=filing.origin,
        facts=filing.facts,
        subject_key=filing.subject_key,
        client_token=filing.client_token,
        state=state,
        decided_by=decided_by,
        decided_at=decided_at,
        reason=reason,
        closed_at=closed_at,
        thread=thread,
        mirror=_mirror([e for n, e in by_arrival if n == REQUEST_MIRROR]),
        seeded=filing.seeded,
        change=_change([e for n, e in by_arrival if n == REQUEST_CHANGE]),
        live_by=live_by,
        live_cause=live_cause,
    )


def _mirror(entries: list[Entry]) -> Mapping[str, Any] | None:
    """``{"status", "url", "error", "noted"}`` from the mirror events in arrival order."""
    if not entries:
        return None
    url: str | None = None
    noted: list[str] = []
    for entry in entries:
        body = entry.body
        if body.get("status") != MIRROR_OK:
            continue
        posted = body.get(REQUEST_POSTED_FIELD)
        if posted == MIRROR_OPENED:
            url = _opt_str(body.get("url")) or url
        elif isinstance(posted, str) and posted and posted not in noted:
            noted.append(posted)
    last = entries[-1].body
    status = MIRROR_OK if last.get("status") == MIRROR_OK else MIRROR_FAILED
    return {
        "status": status,
        "url": url,
        "error": _opt_str(last.get("error")) if status == MIRROR_FAILED else None,
        "noted": noted,
    }


def _change(entries: list[Entry]) -> Mapping[str, Any] | None:
    """``{"prepared", "field", "old", "new", "skipped", "held_by", "closed", "error"}``.

    The first ``prepared`` and the first ``closed`` stand; ``skipped`` and
    ``held_by`` are the last skip's, ``error`` the last event's.
    """
    if not entries:
        return None
    change: dict[str, Any] = dict.fromkeys(
        (
            CHANGE_PREPARED,
            "field",
            "old",
            "new",
            CHANGE_SKIPPED,
            CHANGE_HELD_BY,
            CHANGE_CLOSED,
            CHANGE_ERROR,
        )
    )
    for entry in entries:
        body = entry.body
        prepared = _opt_str(body.get(CHANGE_PREPARED))
        if prepared is not None and change[CHANGE_PREPARED] is None:
            change[CHANGE_PREPARED] = prepared
            change["field"] = _opt_str(body.get("field"))
            change["old"], change["new"] = _number(body.get("old")), _number(body.get("new"))
        skipped = _opt_str(body.get(CHANGE_SKIPPED))
        if skipped is not None:
            change[CHANGE_SKIPPED] = skipped
            change[CHANGE_HELD_BY] = _opt_str(body.get(CHANGE_HELD_BY))
        if change[CHANGE_CLOSED] is None:
            change[CHANGE_CLOSED] = _opt_str(body.get(CHANGE_CLOSED))
    change[CHANGE_ERROR] = _opt_str(entries[-1].body.get(CHANGE_ERROR))
    return change


def _number(value: Any) -> int | float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


# ---------------------------------------------------------------------------
# Questions asked of folded requests
# ---------------------------------------------------------------------------


def duplicate_of(
    requests: Iterable[Request], sender: str, kind: str, subject_key: str | None
) -> Request | None:
    """The earliest waiting request of *sender* with the same *kind* and *subject_key* (D10).

    A request without a subject key (the form, Feedback) and a Notice are never
    duplicates.
    """
    if not subject_key or kind == KIND_NOTICE:
        return None
    matches = [
        r
        for r in requests
        if r.state == STATE_WAITING
        and r.sender == sender
        and r.kind == kind
        and r.subject_key == subject_key
    ]
    return min(matches, key=lambda r: (r.filed_at, r.id)) if matches else None


def _activity_by_others(request: Request, person: str) -> list[datetime]:
    times: list[datetime] = []
    if request.sender != person:
        times.append(request.filed_at)
    times.extend(m.at for m in request.thread if m.author != person)
    if request.decided_at is not None and request.decided_by != person:
        times.append(request.decided_at)
    if request.state == STATE_LIVE and request.closed_at is not None:
        times.append(request.closed_at)
    return times


def unread_for(request: Request, person: str, seen: Iterable[Entry]) -> bool:
    """Whether *request* holds something by someone else *person* has not opened.

    *seen* may hold any entries; only ``seen`` events *person* wrote for this
    request count, each covering everything at or before its own time.
    """
    activity = _activity_by_others(request, person)
    if not activity:
        return False
    last_seen = max(
        (
            e.ts
            for e in seen
            if e.kind == KIND_REQUEST
            and e.identity == person
            and e.body.get(REQUEST_EVENT_FIELD) == REQUEST_SEEN
            and e.body.get(REQUEST_ID_FIELD) == request.id
        ),
        default=None,
    )
    return last_seen is None or max(activity) > last_seen
