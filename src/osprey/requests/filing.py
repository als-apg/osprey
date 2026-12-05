"""Filing: build one ``request`` entry, check its rule, write it to a spool.

Every surface that files or answers a request (the routes, the agent's tool,
the host command, the start step, the CANOPY review, seeding) calls this
module, and nothing else writes ``request`` entries to a spool (the writer
inventory pins it).

**Rules.** Each function takes the request as the caller last read it and
checks the rule its event needs, so a prompt error reaches the caller before
anything is written. A closed thread takes nothing more: no reply, no close,
no issue (D5). A Notice is only withdrawn, by a receiver or the host. Every
close is one ``closed`` event with a cause:

* :func:`close` writes what a person answers: ``declined`` (a receiver, with
  a reason, on a thread a start or the CANOPY review checks), ``closed`` (a
  receiver, with a note, on a thread nothing checks or one marked stale) and
  ``withdrawn`` (the sender while open; for a Notice, a receiver or the host);
* :func:`close_by_host` writes what the host observed (D24): ``lifted`` on a
  thread a start checks, ``library_added`` / ``library_rejected`` on one the
  CANOPY review checks; on a seeded thread, which nothing checks, any cause.

:func:`mark_stale` (the host: a check can no longer fire, D7) and
:func:`confirm_issue` (a receiver's confirmed tracker draft, D15) complete the
events. A broken rule raises :class:`~osprey.requests.errors.RequestRefused`.
These checks only answer early: the fold, reading the standing the record
stamped on each entry, is what enforces the rules. Nothing here reads the
record.

**Where a line goes.** The sender is the identity of the spool the line lands
in. :class:`Target` names that spool: with no directory the line goes to the
acting identity's own spool through :func:`~osprey.agent_record.writer.write`;
with one (a route passes its app instance's spool, seeding a login's) the line
is written there as one sealed segment. The directory name is the identity, so
a filing's request id is :func:`~osprey.agent_record.contract.spool_key` of
that name and the entry id.

**Seeding.** A :class:`Target` also carries, for seeding only, the time to
back-date the entry to, a stable entry id and the ``seeded`` mark, which is
written on a ``filed`` event only. A seeded filing has no subject key.

**A write that did not land.** The writer never raises; it answers ``None``
when the record is off or the write failed. Filing turns that into
:class:`~osprey.requests.errors.RequestNotWritten`, so no caller reports a send
the record never got.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from osprey.agent_record import writer
from osprey.agent_record.contract import (
    KIND_REQUEST,
    REQUEST_CAUSE_FIELD,
    REQUEST_CLIENT_TOKEN_FIELD,
    REQUEST_CLOSED,
    REQUEST_EVENT_FIELD,
    REQUEST_FILED,
    REQUEST_ID_FIELD,
    REQUEST_ISSUE,
    REQUEST_REPLY,
    REQUEST_SEEDED_FIELD,
    REQUEST_SEEN,
    REQUEST_SESSION_FIELD,
    REQUEST_STALE,
    REQUEST_SUBJECT_KEY_FIELD,
    REQUEST_VIA_FIELD,
    SpoolLine,
    is_token,
    spool_key,
)
from osprey.requests.errors import (
    REASON_CHECKABLE,
    REASON_CLOSED,
    REASON_HAS_ISSUE,
    REASON_NOT_CHECKABLE,
    REASON_NOT_RECEIVER,
    REASON_NOT_SENDER,
    REASON_NOTE_REQUIRED,
    REASON_NOTICE_NOT_ANSWERED,
    REASON_REQUIRED,
    REASON_UNKNOWN_KIND,
    RequestNotWritten,
    RequestRefused,
)
from osprey.requests.state import (
    CAUSE_CLOSED,
    CAUSE_DECLINED,
    CAUSE_LIBRARY_ADDED,
    CAUSE_LIBRARY_REJECTED,
    CAUSE_LIFTED,
    CAUSE_WITHDRAWN,
    CHECK_CANOPY,
    CHECK_START,
    KIND_NOTICE,
    KINDS,
    STATE_OPEN,
    WRITTEN_CAUSES,
    Request,
    checkable,
    has_live_issue,
)

__all__ = [
    "ANSWER_CAUSES",
    "HOST_CAUSES",
    "SEEN_UPTO_FIELD",
    "VIA_HOST",
    "RequestNotWritten",
    "RequestRefused",
    "Target",
    "close",
    "close_by_host",
    "confirm_issue",
    "file",
    "mark_seen",
    "mark_stale",
    "reply",
    "withdraw",
]

#: The ``via`` mark on an event the host identity writes: an answer from
#: ``osprey requests``, a start's close, a CANOPY review outcome, a seeded
#: host event.
VIA_HOST = "host"

#: The ``seen`` body field naming the last entry the reader had on screen. The
#: fold judges a ``seen`` event by its own time; this field is informational.
SEEN_UPTO_FIELD = "upto"

#: The causes a person's answer writes (:func:`close`).
ANSWER_CAUSES: tuple[str, ...] = (CAUSE_DECLINED, CAUSE_CLOSED, CAUSE_WITHDRAWN)
#: The causes only the host observes (:func:`close_by_host`), with the check
#: each needs the thread to have.
HOST_CAUSES: Mapping[str, str] = {
    CAUSE_LIFTED: CHECK_START,
    CAUSE_LIBRARY_ADDED: CHECK_CANOPY,
    CAUSE_LIBRARY_REJECTED: CHECK_CANOPY,
}

_KIND_FIELD = "kind"
_TITLE_FIELD = "title"
_TEXT_FIELD = "text"
_ORIGIN_FIELD = "origin"
_FACTS_FIELD = "facts"
_REASON_FIELD = "reason"
_NOTE_FIELD = "note"
_BODY_FIELD = "body"
_LABELS_FIELD = "labels"

#: The causes whose text is a reason (a refusal); every other cause's text is a note.
_REASON_CAUSES = frozenset({CAUSE_DECLINED, CAUSE_LIBRARY_REJECTED})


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


def _text(value: str | None) -> str:
    return value.strip() if isinstance(value, str) else ""


def _require_receiver(caller_is_receiver: bool) -> None:
    if not caller_is_receiver:
        raise RequestRefused(REASON_NOT_RECEIVER)


def _require_answerable(request: Request) -> None:
    if request.kind == KIND_NOTICE:
        raise RequestRefused(
            REASON_NOTICE_NOT_ANSWERED, "A Notice is not answered. Withdraw it instead."
        )


def _require_open(request: Request) -> None:
    if request.state != STATE_OPEN:
        detail = f"the request is closed ({request.cause})" if request.cause else ""
        raise RequestRefused(REASON_CLOSED, detail)


def _closed_body(request: Request, cause: str, text: str, via: str | None) -> dict:
    fields: dict[str, Any] = {REQUEST_CAUSE_FIELD: cause}
    if text:
        fields[_REASON_FIELD if cause in _REASON_CAUSES else _NOTE_FIELD] = text
    return _event(REQUEST_CLOSED, request, via=via, **fields)


def _require_text(cause: str, text: str) -> None:
    if cause == CAUSE_DECLINED and not text:
        raise RequestRefused(REASON_REQUIRED)
    if cause == CAUSE_CLOSED and not text:
        raise RequestRefused(REASON_NOTE_REQUIRED)


# ---------------------------------------------------------------------------
# Filing and the thread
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
    session_id: str | None = None,
    target: Target = _DEFAULT,
) -> str:
    """File a request; its id (the record key of the ``filed`` entry).

    *session_id* is the transcript the sender attached; a Notice attaches none.

    Raises:
        RequestRefused: ``unknown_kind``.
        RequestNotWritten: the spool did not store the entry.
        ValueError: a bad target, a subject key on a seeded filing or a
            session attached to a Notice.
    """
    if kind not in KINDS:
        raise RequestRefused(REASON_UNKNOWN_KIND, repr(kind))
    if target.seeded and subject_key is not None:
        raise ValueError("a seeded filing carries no subject key")
    if session_id and kind == KIND_NOTICE:
        raise ValueError("a Notice attaches no session")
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
    if session_id:
        body[REQUEST_SESSION_FIELD] = session_id
    if target.seeded:
        body[REQUEST_SEEDED_FIELD] = True
    # Resolve the sender before writing, so a write never lands without an id.
    directory = target.spool_dir if target.spool_dir is not None else writer.spool_dir()
    identity = Path(directory).name
    return spool_key(identity, _write(body, target))


def reply(
    request: Request, text: str, *, via: str | None = None, target: Target = _DEFAULT
) -> None:
    """Add a message to *request*'s thread while it is open.

    Raises:
        RequestRefused: ``notice_not_answered`` or ``closed``.
    """
    _require_answerable(request)
    _require_open(request)
    _write(_event(REQUEST_REPLY, request, via=via, **{_TEXT_FIELD: text}), target)


def mark_seen(request: Request, upto_entry_id: str, *, target: Target = _DEFAULT) -> None:
    """Record that the writer has read *request* up to *upto_entry_id*."""
    _write(_event(REQUEST_SEEN, request, **{SEEN_UPTO_FIELD: upto_entry_id}), target)


# ---------------------------------------------------------------------------
# Closing
# ---------------------------------------------------------------------------


def close(
    request: Request,
    cause: str,
    text: str | None,
    *,
    caller_is_receiver: bool,
    caller: str | None = None,
    via: str | None = None,
    target: Target = _DEFAULT,
) -> None:
    """Close an open *request* with a person's answer: decline, close or withdraw.

    * ``declined``: a receiver (or the host), with a reason, on a thread a
      start or the CANOPY review checks;
    * ``closed``: a receiver (or the host), with a note, on a thread nothing
      checks or one marked stale;
    * ``withdrawn``: the sender (*caller*) of a request; a receiver or the
      host for a Notice. *text* is an optional note.

    Raises:
        RequestRefused: ``notice_not_answered``, ``not_receiver``,
            ``not_sender``, ``closed``, ``not_checkable``, ``checkable``,
            ``reason_required`` or ``note_required``.
        ValueError: *cause* is not one of :data:`ANSWER_CAUSES`.
    """
    if cause not in ANSWER_CAUSES:
        raise ValueError(f"a person closes with one of {ANSWER_CAUSES}, not {cause!r}")
    text = _text(text)
    if cause == CAUSE_WITHDRAWN:
        if request.kind == KIND_NOTICE:
            _require_receiver(caller_is_receiver)
        elif caller is None or caller != request.sender:
            raise RequestRefused(REASON_NOT_SENDER)
        _require_open(request)
    else:
        _require_answerable(request)
        _require_receiver(caller_is_receiver)
        _require_open(request)
        check = checkable(request)
        if cause == CAUSE_DECLINED and check is None:
            raise RequestRefused(
                REASON_NOT_CHECKABLE, "nothing checks this thread; close it with a note"
            )
        if cause == CAUSE_CLOSED and check is not None:
            raise RequestRefused(
                REASON_CHECKABLE, f"the {check} check closes this thread; decline it instead"
            )
        _require_text(cause, text)
    _write(_closed_body(request, cause, text, via), target)


def withdraw(
    request: Request,
    *,
    caller: str,
    caller_is_receiver: bool,
    via: str | None = None,
    target: Target = _DEFAULT,
) -> None:
    """Withdraw an open request (its sender) or an open Notice (a receiver or the host).

    The same as :func:`close` with ``withdrawn``.
    """
    close(
        request,
        CAUSE_WITHDRAWN,
        None,
        caller_is_receiver=caller_is_receiver,
        caller=caller,
        via=via,
        target=target,
    )


def close_by_host(
    request: Request, cause: str, text: str | None = None, *, target: Target = _DEFAULT
) -> None:
    """Close an open *request* with what the host observed (D24).

    ``lifted`` needs a thread a start checks; ``library_added`` and
    ``library_rejected`` one the CANOPY review checks. A seeded thread, which
    nothing checks, takes any cause from the host; ``declined`` and ``closed``
    then still need their reason or note. *text* says what the host observed
    (written as ``reason`` for ``library_rejected`` and ``declined``, as
    ``note`` otherwise). The event is marked ``via: host``.

    Raises:
        RequestRefused: ``notice_not_answered`` (only a withdrawal closes a
            Notice), ``closed``, ``not_checkable``, ``reason_required`` or
            ``note_required``.
        ValueError: *cause* is not a cause the host writes on this thread.
    """
    text = _text(text)
    if request.kind == KIND_NOTICE and cause != CAUSE_WITHDRAWN:
        _require_answerable(request)
    if request.seeded or request.kind == KIND_NOTICE:
        if cause not in WRITTEN_CAUSES:
            raise ValueError(f"a close cause is one of {WRITTEN_CAUSES}, not {cause!r}")
        _require_open(request)
        _require_text(cause, text)
    else:
        needed = HOST_CAUSES.get(cause)
        if needed is None:
            raise ValueError(f"the host observes one of {tuple(HOST_CAUSES)}, not {cause!r}")
        _require_open(request)
        if checkable(request) != needed:
            raise RequestRefused(
                REASON_NOT_CHECKABLE, f"{cause} needs a thread the {needed} check reads"
            )
    _write(_closed_body(request, cause, text, VIA_HOST), target)


def mark_stale(request: Request, reason: str, *, target: Target = _DEFAULT) -> None:
    """Say, as the host, that the check on an open *request* can no longer fire (D7).

    From then on the thread is not checkable and a receiver closes it with a note.

    Raises:
        RequestRefused: ``notice_not_answered``, ``closed``, ``not_checkable``
            (nothing checks the thread, or it is already stale) or
            ``reason_required``.
    """
    _require_answerable(request)
    _require_open(request)
    if checkable(request) is None:
        raise RequestRefused(REASON_NOT_CHECKABLE, "nothing checks this thread")
    reason = _text(reason)
    if not reason:
        raise RequestRefused(REASON_REQUIRED)
    _write(_event(REQUEST_STALE, request, via=VIA_HOST, **{_REASON_FIELD: reason}), target)


# ---------------------------------------------------------------------------
# The tracker issue
# ---------------------------------------------------------------------------


def confirm_issue(
    request: Request,
    title: str,
    body: str,
    labels: Iterable[str] = (),
    *,
    caller_is_receiver: bool,
    via: str | None = None,
    target: Target = _DEFAULT,
) -> None:
    """Write a receiver's confirmed tracker draft as an ``issue`` event (D15).

    Only on an open thread with no live issue
    (:func:`~osprey.requests.state.has_live_issue`): after a permanent
    posting failure a new draft may be confirmed. The record service posts it;
    nothing else is sent.

    Raises:
        RequestRefused: ``notice_not_answered``, ``not_receiver``, ``closed``
            or ``has_issue``.
        ValueError: a blank *title*.
    """
    _require_answerable(request)
    _require_receiver(caller_is_receiver)
    _require_open(request)
    if has_live_issue(request):
        raise RequestRefused(REASON_HAS_ISSUE)
    title = _text(title)
    if not title:
        raise ValueError("an issue needs a title")
    kept = [label.strip() for label in labels if isinstance(label, str) and label.strip()]
    fields = {_TITLE_FIELD: title, _BODY_FIELD: body or "", _LABELS_FIELD: kept}
    _write(_event(REQUEST_ISSUE, request, via=via, **fields), target)
