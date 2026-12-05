"""Filing: build one ``request`` entry, check its rule, write it to a spool.

Every surface that files or answers a request (the routes, the agent's tool,
the host command, seeding) calls this module, and nothing else writes
``request`` entries to a spool (the writer inventory pins it).

**Rules (D2).** Each function takes the request as the caller last read it and
checks the rule its event needs, so a prompt error reaches the caller before
anything is written: a decline needs a reason; a decision and ``live`` need a
receiver; ``live`` follows an acceptance; a request is withdrawn by its sender
while it waits; a Notice (D17) is withdrawn by any receiver while it is open. A
broken rule raises :class:`~osprey.requests.errors.RequestRefused`. These checks
only answer early: the fold, reading the standing the record stamped on each
entry, is what enforces the rules. Nothing here reads the record.

**Where a line goes (D7).** The sender is the identity of the spool the line
lands in. :class:`Target` names that spool: with no directory the line goes to
the acting identity's own spool through :func:`~osprey.agent_record.writer.write`;
with one (a route passes its app instance's spool, seeding a login's) the line
is written there as one sealed segment. The directory name is the identity, so
a filing's request id is :func:`~osprey.agent_record.contract.spool_key` of
that name and the entry id.

**Seeding (D19).** A :class:`Target` also carries, for seeding only, the time
to back-date the entry to, a stable entry id and the ``seeded`` mark, which is
written on a ``filed`` event only. A seeded filing has no subject key.

**A write that did not land.** The writer never raises; it answers ``None``
when the record is off or the write failed. Filing turns that into
:class:`~osprey.requests.errors.RequestNotWritten`, so no caller reports a send
the record never got.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from osprey.agent_record import writer
from osprey.agent_record.contract import (
    KIND_REQUEST,
    REQUEST_ACCEPTED,
    REQUEST_CLIENT_TOKEN_FIELD,
    REQUEST_DECLINED,
    REQUEST_EVENT_FIELD,
    REQUEST_FILED,
    REQUEST_ID_FIELD,
    REQUEST_LIVE,
    REQUEST_REPLY,
    REQUEST_SEEDED_FIELD,
    REQUEST_SEEN,
    REQUEST_SUBJECT_KEY_FIELD,
    REQUEST_VIA_FIELD,
    REQUEST_WITHDRAWN,
    SpoolLine,
    is_token,
    spool_key,
)
from osprey.requests.errors import (
    REASON_NOT_ACCEPTED,
    REASON_NOT_RECEIVER,
    REASON_NOT_SENDER,
    REASON_NOT_WAITING,
    REASON_NOTICE_NOT_ANSWERED,
    REASON_REQUIRED,
    REASON_UNKNOWN_KIND,
    RequestNotWritten,
    RequestRefused,
)
from osprey.requests.state import (
    KIND_NOTICE,
    KINDS,
    LIVE_CAUSE_FIELD,
    LIVE_CAUSE_LIMITS,
    STATE_ACCEPTED,
    STATE_WAITING,
    Request,
)

__all__ = [
    "SEEN_UPTO_FIELD",
    "VIA_HOST",
    "RequestNotWritten",
    "RequestRefused",
    "Target",
    "decide",
    "file",
    "mark_live",
    "mark_seen",
    "reply",
    "withdraw",
]

#: The ``via`` mark on an event the host identity writes: an answer from
#: ``osprey requests``, a CANOPY review outcome, a seeded host event.
VIA_HOST = "host"

#: The ``seen`` body field naming the last entry the reader had on screen. The
#: fold judges a ``seen`` event by its own time; this field is informational.
SEEN_UPTO_FIELD = "upto"

_KIND_FIELD = "kind"
_TITLE_FIELD = "title"
_TEXT_FIELD = "text"
_ORIGIN_FIELD = "origin"
_FACTS_FIELD = "facts"
_REASON_FIELD = "reason"

_DECISIONS = frozenset({REQUEST_ACCEPTED, REQUEST_DECLINED})


@dataclass(frozen=True)
class Target:
    """Where, and as of when, an entry is written.

    ``spool_dir`` is the sender's spool directory; ``None`` is the acting
    identity's own. ``ts`` (an aware time), ``entry_id`` (a contract token) and
    ``seeded`` are for first-start seeding only.
    """

    spool_dir: Path | None = None
    ts: datetime | None = None
    entry_id: str | None = None
    seeded: bool = False


_DEFAULT = Target()


# ---------------------------------------------------------------------------
# Writing one line
# ---------------------------------------------------------------------------


def _check_target(target: Target) -> None:
    if target.entry_id is not None and not is_token(target.entry_id):
        raise ValueError(f"target entry_id {target.entry_id!r} is not a contract token")
    if target.ts is not None and (target.ts.tzinfo is None or target.ts.utcoffset() is None):
        raise ValueError(f"target time {target.ts!r} must be timezone-aware")


def _write(body: Mapping[str, Any], target: Target) -> str:
    """Write *body* as one ``request`` line where *target* says; its entry id."""
    _check_target(target)
    if target.spool_dir is None:
        ids: dict[str, Any] = {}
        if target.entry_id is not None:
            ids["entry_id"] = target.entry_id
        if target.ts is not None:
            ids["ts"] = target.ts
        entry_id = writer.write(KIND_REQUEST, body, **ids)
    elif writer.record_off():
        entry_id = None
    else:
        line = SpoolLine(
            entry_id=target.entry_id or uuid.uuid4().hex,
            kind=KIND_REQUEST,
            ts=(target.ts or datetime.now(UTC)).isoformat(),
            body=body,
        )
        written = writer.write_batch(target.spool_dir, [line])
        entry_id = written[0] if written else None
    if not entry_id:
        raise RequestNotWritten(f"the {body[REQUEST_EVENT_FIELD]} event was not written")
    return entry_id


def _event(name: str, request: Request, *, via: str | None = None, **fields: Any) -> dict:
    body: dict[str, Any] = {REQUEST_EVENT_FIELD: name, REQUEST_ID_FIELD: request.id}
    body.update(fields)
    if via is not None:
        body[REQUEST_VIA_FIELD] = via
    return body


def _require_receiver(caller_is_receiver: bool) -> None:
    if not caller_is_receiver:
        raise RequestRefused(REASON_NOT_RECEIVER)


def _require_answerable(request: Request) -> None:
    if request.kind == KIND_NOTICE:
        raise RequestRefused(
            REASON_NOTICE_NOT_ANSWERED, "A Notice is not answered. Withdraw it instead."
        )


def _require_state(request: Request, state: str, reason: str) -> None:
    if request.state != state:
        raise RequestRefused(reason, f"the request is {request.state}")


# ---------------------------------------------------------------------------
# The events
# ---------------------------------------------------------------------------


def file(
    kind: str,
    title: str,
    text: str,
    *,
    origin: str,
    facts: Mapping[str, Any],
    subject_key: str | None = None,
    client_token: str | None = None,
    target: Target = _DEFAULT,
) -> str:
    """File a request; its id (the record key of the ``filed`` entry).

    Raises:
        RequestRefused: ``unknown_kind``.
        RequestNotWritten: the spool did not store the entry.
        ValueError: a bad target, or a subject key on a seeded filing.
    """
    if kind not in KINDS:
        raise RequestRefused(REASON_UNKNOWN_KIND, repr(kind))
    if target.seeded and subject_key is not None:
        raise ValueError("a seeded filing carries no subject key")
    body: dict[str, Any] = {
        REQUEST_EVENT_FIELD: REQUEST_FILED,
        _KIND_FIELD: kind,
        _TITLE_FIELD: title,
        _TEXT_FIELD: text,
        _ORIGIN_FIELD: origin,
        _FACTS_FIELD: dict(facts),
    }
    if subject_key is not None:
        body[REQUEST_SUBJECT_KEY_FIELD] = subject_key
    if client_token is not None:
        body[REQUEST_CLIENT_TOKEN_FIELD] = client_token
    if target.seeded:
        body[REQUEST_SEEDED_FIELD] = True
    # Resolve the sender before writing, so a write never lands without an id.
    directory = target.spool_dir if target.spool_dir is not None else writer.spool_dir()
    identity = Path(directory).name
    return spool_key(identity, _write(body, target))


def reply(
    request: Request, text: str, *, via: str | None = None, target: Target = _DEFAULT
) -> None:
    """Add a message to *request*'s thread."""
    _write(_event(REQUEST_REPLY, request, via=via, **{_TEXT_FIELD: text}), target)


def decide(
    request: Request,
    outcome: str,
    reason: str | None,
    *,
    caller_is_receiver: bool,
    via: str | None = None,
    target: Target = _DEFAULT,
) -> None:
    """Accept or decline a waiting request.

    Raises:
        RequestRefused: ``not_receiver``, ``notice_not_answered``, ``not_waiting``
            or ``reason_required``.
        ValueError: *outcome* is neither ``accepted`` nor ``declined``.
    """
    if outcome not in _DECISIONS:
        raise ValueError(f"a decision is accepted or declined, not {outcome!r}")
    _require_receiver(caller_is_receiver)
    _require_answerable(request)
    _require_state(request, STATE_WAITING, REASON_NOT_WAITING)
    reason = reason.strip() if isinstance(reason, str) else ""
    if outcome == REQUEST_DECLINED and not reason:
        raise RequestRefused(REASON_REQUIRED)
    fields = {_REASON_FIELD: reason} if reason else {}
    _write(_event(outcome, request, via=via, **fields), target)


def mark_live(
    request: Request,
    *,
    caller_is_receiver: bool,
    via: str | None = None,
    cause: str | None = None,
    target: Target = _DEFAULT,
) -> None:
    """Say an accepted request is now in effect.

    *cause* is :data:`~osprey.requests.state.LIVE_CAUSE_LIMITS` when the
    built limits were found to admit the asked value; ``None`` for a
    receiver's own word.

    Raises:
        RequestRefused: ``not_receiver``, ``notice_not_answered`` or ``not_accepted``.
        ValueError: *cause* is not ``None`` or ``LIVE_CAUSE_LIMITS``.
    """
    if cause not in (None, LIVE_CAUSE_LIMITS):
        raise ValueError(f"a live cause is {LIVE_CAUSE_LIMITS!r} or none, not {cause!r}")
    _require_receiver(caller_is_receiver)
    _require_answerable(request)
    _require_state(request, STATE_ACCEPTED, REASON_NOT_ACCEPTED)
    fields = {LIVE_CAUSE_FIELD: cause} if cause is not None else {}
    _write(_event(REQUEST_LIVE, request, via=via, **fields), target)


def withdraw(
    request: Request,
    *,
    caller: str,
    caller_is_receiver: bool,
    target: Target = _DEFAULT,
) -> None:
    """Withdraw a waiting request (its sender) or an open Notice (any receiver).

    Raises:
        RequestRefused: ``not_receiver`` (a Notice), ``not_sender`` or ``not_waiting``.
    """
    if request.kind == KIND_NOTICE:
        _require_receiver(caller_is_receiver)
    elif caller != request.sender:
        raise RequestRefused(REASON_NOT_SENDER)
    _require_state(request, STATE_WAITING, REASON_NOT_WAITING)
    _write(_event(REQUEST_WITHDRAWN, request), target)


def mark_seen(request: Request, upto_entry_id: str, *, target: Target = _DEFAULT) -> None:
    """Record that the writer has read *request* up to *upto_entry_id*."""
    _write(_event(REQUEST_SEEN, request, **{SEEN_UPTO_FIELD: upto_entry_id}), target)
