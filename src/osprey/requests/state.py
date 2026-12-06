"""What a request is: the fold of its record entries.

A request is a thread with two states, ``open`` and ``closed``. It is never
stored as a row that changes: it is the fold of appended ``request`` entries
(an event log, D1). :func:`fold` is the only place that turns entries into
:class:`Request` values, and it is pure: the same entries and the same ``now``
always give the same answer.

**Closing.** One ``closed`` event ends a thread, and its ``cause`` says how
(:data:`CAUSES`): ``lifted`` (a start found the refusal lifted),
``library_added`` / ``library_rejected`` (the CANOPY host review),
``declined`` (a receiver, with a reason), ``closed`` (a receiver, with a note),
``withdrawn`` (the sender; for a Notice, a receiver or the host). ``expired``
is never written: the fold gives it to a Notice past :data:`NOTICE_LIFETIME`.
A closed thread is final: no reopening, no reply after it.

**Checkability.** :func:`checkable` says from the request's facts alone what
can close it on its own: ``"start"`` (a limit refusal naming a channel and an
asked value, or an Access request for write access on the sender's login,
:data:`SUBJECT_WRITE_ACCESS`), ``"canopy"`` (a Publish
request naming its push) or ``None`` (nothing; a receiver closes it with a
note). A seeded request is checkable as a filed one with the same facts and
subject would be; one marked ``stale`` (the host: the check can no longer
fire) never is.

**Authority (D2, D24).** A spool proves only who wrote a line, never that the
writer was allowed to. So the record service stamps each arriving entry with
its author's ``standing`` at that moment (``person``, ``receiver``, ``host``, or
absent for none), and the fold reads only that stamp, never a roster. A
``closed`` event counts only when cause, standing and checkability agree:

* ``lifted``: the host, on a thread checkable at start;
* ``library_added`` / ``library_rejected``: the host, on a thread checkable in
  the CANOPY review;
* ``declined``: a receiver or the host, on a checkable thread;
* ``closed``: a receiver or the host, on a thread nothing checks (or stale);
* ``withdrawn``: the sender of a request; a receiver or the host for a Notice.

The host's close of a seeded thread is the scenario's account of how it ended,
so it counts whatever the cause. A Notice takes only ``withdrawn``. Checkability is judged as of the
close: a ``stale`` that arrived after it does not change it. Further rules:

* a filing whose author had no standing (a shared card, a service) is ignored,
  and so is a Notice filed by an author who was neither receiver nor host;
* a reply counts from the sender, a receiver or the host, never on a Notice,
  and never after the close;
* ``stale`` counts from the host only;
* ``issue`` counts from a receiver or the host on a thread that is still open
  and has no live issue (:func:`has_live_issue`): the first one stands, and a
  later one only after a permanent ``posted`` failure of the one before it;
* ``posted`` and ``change`` count only under :data:`RECORD_SERVICE_IDENTITY`,
  and ``posted`` only for the ``issue`` its key names.

**Order (D3).** Every entry of a request is collected before any rule runs, so
an event that arrived before its filing still counts. Among the authorised
``closed`` events the earliest by arrival order
(:func:`~osprey.agent_record.contract.arrival_order`) wins; the rest are
ignored. Arrival order also decides what came "after the close". The thread
and every time on a request are the entries' own times.

**Notices (D17).** An open Notice closes ``expired`` :data:`NOTICE_LIFETIME`
after it was posted, judged against ``now``. A withdrawal written after that
moment does not re-close it.

**Prepared changes (D34).** ``change`` events fold to :attr:`Request.change`:
the first ``prepared`` and its ``field``, ``old`` and ``new``, the first
``skipped``, the first ``closed``, and the ``error`` of the last event when that
event is a failure. They never alter the state.

**Read state.** :func:`unread_for` judges a ``seen`` event by its own time: it
covers everything on the request at or before that time.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Any

from osprey.agent_record.contract import (
    KIND_REQUEST,
    RECORD_SERVICE_IDENTITY,
    REQUEST_CAUSE_FIELD,
    REQUEST_CHANGE,
    REQUEST_CLIENT_TOKEN_FIELD,
    REQUEST_CLOSED,
    REQUEST_EVENT_FIELD,
    REQUEST_FILED,
    REQUEST_ID_FIELD,
    REQUEST_ISSUE,
    REQUEST_ISSUE_FIELD,
    REQUEST_POSTED,
    REQUEST_REPLY,
    REQUEST_SEEDED_FIELD,
    REQUEST_SEEN,
    REQUEST_SESSION_FIELD,
    REQUEST_STALE,
    REQUEST_SUBJECT_KEY_FIELD,
    REQUEST_VIA_FIELD,
    STANDING_FIELD,
    Entry,
    arrival_order,
)

__all__ = [
    "CAUSES",
    "CHANGE_CLOSED",
    "CHANGE_ERROR",
    "CHANGE_HELD_BY",
    "CHANGE_PREPARED",
    "CHANGE_SKIPPED",
    "CHECK_CANOPY",
    "CHECK_START",
    "KINDS",
    "LIFTABLE_VIOLATIONS",
    "NOTICE_LIFETIME",
    "RECORD_SERVICE_IDENTITY",
    "STANDINGS",
    "STATES",
    "SUBJECT_WRITE_ACCESS",
    "VIA_HOST",
    "WRITTEN_CAUSES",
    "Message",
    "Request",
    "checkable",
    "duplicate_of",
    "fold",
    "has_live_issue",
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

STATE_OPEN = "open"
STATE_CLOSED = "closed"
#: Every state a request can be in.
STATES: tuple[str, ...] = (STATE_OPEN, STATE_CLOSED)

CAUSE_LIFTED = "lifted"
CAUSE_LIBRARY_ADDED = "library_added"
CAUSE_LIBRARY_REJECTED = "library_rejected"
CAUSE_DECLINED = "declined"
CAUSE_CLOSED = "closed"
CAUSE_WITHDRAWN = "withdrawn"
#: A Notice past :data:`NOTICE_LIFETIME`; the fold's own cause, never written.
CAUSE_EXPIRED = "expired"
#: The causes a ``closed`` event may carry.
WRITTEN_CAUSES: tuple[str, ...] = (
    CAUSE_LIFTED,
    CAUSE_LIBRARY_ADDED,
    CAUSE_LIBRARY_REJECTED,
    CAUSE_DECLINED,
    CAUSE_CLOSED,
    CAUSE_WITHDRAWN,
)
#: Every cause a closed request can show.
CAUSES: tuple[str, ...] = (*WRITTEN_CAUSES, CAUSE_EXPIRED)

#: What can close a request on its own (:func:`checkable`).
CHECK_START = "start"
CHECK_CANOPY = "canopy"

STANDING_PERSON = "person"
STANDING_RECEIVER = "receiver"
STANDING_HOST = "host"
#: The standings the record service stamps at ingest; an absent stamp is none.
STANDINGS: tuple[str, ...] = (STANDING_PERSON, STANDING_RECEIVER, STANDING_HOST)

#: The ``via`` mark on an event the host identity writes: an answer from
#: ``osprey requests``, a start's close, a CANOPY review outcome, a seeded
#: host event. The fold honours it only on an entry stamped with the host's
#: standing (:func:`_via`).
VIA_HOST = "host"

#: How long a Notice stays open without a withdrawal.
NOTICE_LIFETIME = timedelta(days=30)

#: The facts :func:`checkable` reads: a limit refusal's channel, the value
#: asked for and the refusal's ``violation_type``. ``reason`` is the refusal
#: reason an Access request offered by a refused call carries.
FACT_CHANNEL = "channel"
FACT_ASKED_VALUE = "attempted_value"
FACT_VIOLATION = "violation_type"
FACT_REASON = "reason"
#: The limit refusals a start can find lifted: the built limits decide them.
#: A step-size or limits-database refusal is not among them.
LIFTABLE_VIOLATIONS: frozenset[str] = frozenset(
    {"MIN_EXCEEDED", "MAX_EXCEEDED", "UNLISTED_CHANNEL", "READ_ONLY_CHANNEL"}
)
#: The refusal of a write on a login whose tier writes nothing.
ACCESS_TIER_NEVER = "tier_never"
#: The subject key of an Access request for write access on the sender's own
#: login. It alone makes an Access request checkable at a start, however the
#: request was filed (a refused call, the form, the agent): the start closes it
#: once the sender's roster tier writes. Such a request carries no facts.
SUBJECT_WRITE_ACCESS = "write_access"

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

_ANSWERING = frozenset({STANDING_RECEIVER, STANDING_HOST})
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
    #: ``open`` or ``closed``.
    state: str
    #: How it closed (:data:`CAUSES`), who closed it (``None`` for ``expired``),
    #: when, and the reason or note the close carried; all ``None`` while open.
    cause: str | None
    closed_by: str | None
    closed_at: datetime | None
    close_text: str | None
    thread: tuple[Message, ...]
    seeded: bool
    change: Mapping[str, Any] | None = field(default=None, hash=False)
    #: The transcript the sender attached at filing; ``None`` when none.
    session_id: str | None = None
    #: Why a check can no longer fire, and when the host said so (D7).
    stale: str | None = None
    stale_at: datetime | None = None
    #: The standing ``issue``: ``{key, title, body, labels, by, at}``.
    issue: Mapping[str, Any] | None = field(default=None, hash=False)
    #: What posting that issue gave: ``{url}`` or ``{error, permanent}``, and when.
    posted: Mapping[str, Any] | None = field(default=None, hash=False)
    posted_at: datetime | None = None
    #: How the close was written: ``host`` when the host wrote it (a start, the
    #: CANOPY review, or ``osprey requests`` on the host); ``None`` otherwise.
    closed_via: str | None = None


# ---------------------------------------------------------------------------
# Reading one entry
# ---------------------------------------------------------------------------


def _standing(entry: Entry) -> str | None:
    value = entry.body.get(STANDING_FIELD)
    return value if value in STANDINGS else None


def _via(entry: Entry) -> str | None:
    """:data:`VIA_HOST` when *entry* says it and its stamped standing is the host's.

    The body is the writer's own word; the standing is the record service's
    stamp. A receiver who writes ``via: host`` is not shown as the host.
    """
    if entry.body.get(REQUEST_VIA_FIELD) == VIA_HOST and _standing(entry) == STANDING_HOST:
        return VIA_HOST
    return None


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
    session_id: str | None


def _filing(entry: Entry) -> _Filing | None:
    """The filing *entry* makes, or ``None`` when it is none or is not authorised."""
    standing = _standing(entry)
    if standing is None:
        return None
    body = entry.body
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
        session_id=None if kind == KIND_NOTICE else _opt_str(body.get(REQUEST_SESSION_FIELD)),
    )


# ---------------------------------------------------------------------------
# Checkability
# ---------------------------------------------------------------------------


def _asked_value(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_of(kind: str, facts: Mapping[str, Any], subject_key: str | None) -> str | None:
    """What can close a request of *kind* with *facts* on its own, before any ``stale``."""
    if kind == KIND_MACHINE_DATA:
        channel = facts.get(FACT_CHANNEL)
        if (
            isinstance(channel, str)
            and channel.strip()
            and _asked_value(facts.get(FACT_ASKED_VALUE))
            and facts.get(FACT_VIOLATION) in LIFTABLE_VIOLATIONS
        ):
            return CHECK_START
        return None
    if kind == KIND_ACCESS:
        return CHECK_START if subject_key == SUBJECT_WRITE_ACCESS else None
    if kind == KIND_PUBLISH:
        return CHECK_CANOPY if subject_key else None
    return None


def checkable(request: Request) -> str | None:
    """``"start"``, ``"canopy"`` or ``None``: what can close *request* on its own.

    A pure function of the request's facts: ``"start"`` for Machine data naming
    a channel, a numeric asked value and a liftable ``violation_type``
    (:data:`LIFTABLE_VIOLATIONS`), and for Access about write access on the
    sender's login (``subject_key`` :data:`SUBJECT_WRITE_ACCESS`);
    ``"canopy"`` for Publish naming its push (``subject_key``); ``None`` for
    everything else, and once the host marked it stale. A seeded request is
    judged by the same facts and subject as a filed one.
    A channel absent from the built limits is not a reason to stop checking.
    """
    if request.stale is not None:
        return None
    return _check_of(request.kind, request.facts, request.subject_key)


# ---------------------------------------------------------------------------
# Authority
# ---------------------------------------------------------------------------


def _authorised(entry: Entry, name: str, filing: _Filing) -> bool:
    """Whether the author of event *name* in *entry* may write it at all (D2).

    Closes, issues and replies are judged further against the thread in
    :func:`_request`.
    """
    if name in (REQUEST_POSTED, REQUEST_CHANGE):
        return entry.identity == RECORD_SERVICE_IDENTITY
    standing = _standing(entry)
    notice = filing.kind == KIND_NOTICE
    if name == REQUEST_REPLY:
        return not notice and (entry.identity == filing.entry.identity or standing in _ANSWERING)
    if name == REQUEST_STALE:
        return standing == STANDING_HOST
    if name == REQUEST_ISSUE:
        return not notice and standing in _ANSWERING
    return name == REQUEST_CLOSED


def _close_counts(entry: Entry, filing: _Filing, check: str | None) -> bool:
    """Whether a ``closed`` *entry* agrees in cause, standing and checkability (D24)."""
    cause = entry.body.get(REQUEST_CAUSE_FIELD)
    standing = _standing(entry)
    answering = standing in _ANSWERING
    if filing.kind == KIND_NOTICE:
        return cause == CAUSE_WITHDRAWN and answering
    if filing.seeded and standing == STANDING_HOST:
        return cause in WRITTEN_CAUSES
    if cause == CAUSE_WITHDRAWN:
        return entry.identity == filing.entry.identity
    if cause == CAUSE_LIFTED:
        return standing == STANDING_HOST and check == CHECK_START
    if cause in (CAUSE_LIBRARY_ADDED, CAUSE_LIBRARY_REJECTED):
        return standing == STANDING_HOST and check == CHECK_CANOPY
    if cause == CAUSE_DECLINED:
        return answering and check is not None
    if cause == CAUSE_CLOSED:
        return answering and check is None
    return False


# ---------------------------------------------------------------------------
# The fold
# ---------------------------------------------------------------------------

_THREAD_EVENTS = frozenset(
    {REQUEST_REPLY, REQUEST_CLOSED, REQUEST_STALE, REQUEST_ISSUE, REQUEST_POSTED, REQUEST_CHANGE}
)


def fold(entries: Iterable[Entry], *, now: datetime) -> dict[str, Request]:
    """Every request *entries* hold, keyed by id, with its state as of *now*.

    Entries of other kinds, ``seen`` events, events naming no known filing and
    events their author had no right to write are ignored.
    """
    filings: dict[str, _Filing] = {}
    events: dict[str, list[tuple[str, Entry]]] = {}
    for entry in entries:
        if entry.kind != KIND_REQUEST:
            continue
        name = entry.body.get(REQUEST_EVENT_FIELD)
        if name == REQUEST_FILED:
            if entry.key not in filings and (found := _filing(entry)) is not None:
                filings[entry.key] = found
        elif name in _THREAD_EVENTS:
            request_id = entry.body.get(REQUEST_ID_FIELD)
            if isinstance(request_id, str) and request_id:
                events.setdefault(request_id, []).append((name, entry))
    return {
        request_id: _request(filing, events.get(request_id, ()), now)
        for request_id, filing in filings.items()
    }


def _posted_for(key: str, posts: list[Entry]) -> tuple[Mapping[str, Any] | None, datetime | None]:
    """What posting the ``issue`` keyed *key* gave, from *posts* in arrival order.

    A success stands once written; otherwise the last failure.
    """
    mine = [e for e in posts if e.body.get(REQUEST_ISSUE_FIELD) == key]
    for entry in mine:
        url = _opt_str(entry.body.get("url"))
        if url is not None:
            return MappingProxyType({"url": url}), entry.ts
    if not mine:
        return None, None
    last = mine[-1]
    error = _opt_str(last.body.get("error")) or "posting failed"
    permanent = last.body.get("permanent") is True
    return MappingProxyType({"error": error, "permanent": permanent}), last.ts


def _issue_of(entry: Entry) -> Mapping[str, Any]:
    body = entry.body
    labels = body.get("labels")
    return MappingProxyType(
        {
            "key": entry.key,
            "title": _str(body.get("title")),
            "body": _str(body.get("body")),
            "labels": tuple(x for x in labels if isinstance(x, str) and x)
            if isinstance(labels, (list, tuple))
            else (),
            "by": entry.identity,
            "at": entry.ts,
        }
    )


def _request(filing: _Filing, events: Iterable[tuple[str, Entry]], now: datetime) -> Request:
    allowed = [(n, e) for n, e in events if _authorised(e, n, filing)]
    by_arrival = sorted(allowed, key=lambda item: arrival_order(item[1]))
    base = _check_of(filing.kind, filing.facts, filing.subject_key)

    # The close: the earliest that agrees with the thread as it stood then.
    stales: list[Entry] = []
    close: Entry | None = None
    for name, entry in by_arrival:
        if name == REQUEST_STALE:
            stales.append(entry)
        elif name == REQUEST_CLOSED and _close_counts(entry, filing, None if stales else base):
            close = entry
            break
    close_order = arrival_order(close) if close is not None else None

    def before_close(entry: Entry) -> bool:
        return close_order is None or arrival_order(entry) < close_order

    state, cause, closed_by, closed_at, close_text = STATE_OPEN, None, None, None, None
    closed_via: str | None = None
    if close is not None:
        state, cause = STATE_CLOSED, close.body.get(REQUEST_CAUSE_FIELD)
        closed_by, closed_at = close.identity, close.ts
        close_text = _opt_str(close.body.get("reason")) or _opt_str(close.body.get("note"))
        closed_via = _via(close)

    filed_at = filing.entry.ts
    if filing.kind == KIND_NOTICE:
        expires = filed_at + NOTICE_LIFETIME
        withdrawn_in_time = closed_at is not None and closed_at < expires
        if not withdrawn_in_time and now >= expires:
            state, cause, closed_at = STATE_CLOSED, CAUSE_EXPIRED, expires
            closed_by, close_text, closed_via = None, None, None

    stale = stales[0] if stales else None

    # The issue: the first from a receiver or the host while open; a later
    # one only once the one before it failed for good (D15).
    posts = [e for n, e in by_arrival if n == REQUEST_POSTED]
    issue: Entry | None = None
    for name, entry in by_arrival:
        if name != REQUEST_ISSUE or not before_close(entry):
            continue
        if issue is not None:
            earlier = [p for p in posts if arrival_order(p) < arrival_order(entry)]
            outcome, _ = _posted_for(issue.key, earlier)
            if outcome is None or outcome.get("permanent") is not True:
                continue
        issue = entry
    posted, posted_at = _posted_for(issue.key, posts) if issue is not None else (None, None)

    replies = sorted(
        (e for n, e in allowed if n == REQUEST_REPLY and before_close(e)),
        key=lambda e: (e.ts, e.key),
    )
    thread = tuple(
        Message(
            author=e.identity,
            at=e.ts,
            text=_str(e.body.get("text")),
            via=_via(e),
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
        cause=cause,
        closed_by=closed_by,
        closed_at=closed_at,
        close_text=close_text,
        closed_via=closed_via,
        thread=thread,
        seeded=filing.seeded,
        change=_change([e for n, e in by_arrival if n == REQUEST_CHANGE]),
        session_id=filing.session_id,
        stale=(_opt_str(stale.body.get("reason")) or "the check can no longer fire")
        if stale is not None
        else None,
        stale_at=stale.ts if stale is not None else None,
        issue=_issue_of(issue) if issue is not None else None,
        posted=posted,
        posted_at=posted_at,
    )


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


def has_live_issue(request: Request) -> bool:
    """Whether *request* has an issue that has not failed for good (D15).

    Draft, Confirm, the issue route and the dialog's actions all test this one
    predicate: after a permanent ``posted`` failure a new issue may be drafted.
    """
    if request.issue is None:
        return False
    return not (request.posted is not None and request.posted.get("permanent") is True)


def duplicate_of(
    requests: Iterable[Request], sender: str, kind: str, subject_key: str | None
) -> Request | None:
    """The earliest open request of *sender* with the same *kind* and *subject_key* (D10).

    A request without a subject key (the form) and a Notice are never
    duplicates.
    """
    if not subject_key or kind == KIND_NOTICE:
        return None
    matches = [
        r
        for r in requests
        if r.state == STATE_OPEN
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
    if request.closed_at is not None and request.closed_by not in (None, person):
        times.append(request.closed_at)
    if request.stale_at is not None:
        times.append(request.stale_at)
    if request.issue is not None and request.issue["by"] != person:
        times.append(request.issue["at"])
    if request.posted_at is not None:
        times.append(request.posted_at)
    return times


def unread_for(request: Request, person: str, seen: Iterable[Entry]) -> bool:
    """Whether *request* holds something by someone else *person* has not opened.

    Someone else's filing, reply, close or issue, the host's ``stale`` and the
    record service's ``posted`` count; a Notice's expiry does not. *seen* may
    hold any entries; only ``seen`` events *person* wrote for this request
    count, each covering everything at or before its own time.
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
