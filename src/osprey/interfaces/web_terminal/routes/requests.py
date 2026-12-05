"""Request routes: read, file and answer requests under the session's login.

All under ``/api/terminal/requests``::

    GET  ""                the caller's list and standing (the record's answer)
    GET  /{id}             one request
    GET  /{id}/session     the session its sender attached, up to the filing
    GET  /{id}/duplicates  tracker items like it (a receiver)
    POST ""                file a request          {kind, title, text, origin, facts,
                                                    subject_key, client_token, turn_key,
                                                    attach_session, session_key}
    POST /{id}/reply       add to the thread       {text}
    POST /{id}/close       close it (a receiver)   {cause: declined|closed, text}
    POST /{id}/draft       draft a tracker issue   {note}  (a receiver; nothing written)
    POST /{id}/issue       confirm a tracker draft {title, body, labels}
    POST /{id}/withdraw    withdraw it
    POST /{id}/seen        mark it read            {upto}
    GET  /count            the sidebar count, from memory   {count, newest}
    GET  /attachable       whether a filing attaches the key's session
                                                   ?session_key=   {attachable}

Rules these handlers keep, each easy to undo by accident:

* **404 when the feature is not here.** Every route answers 404 when
  ``requests.enabled`` is off in the render, when the terminal's record client
  was never configured, or when the record says no person is behind the login. A record that cannot be asked answers 503, never 404,
  so the browser keeps what it shows.
* **Standing is the record's.** ``caller_is_receiver`` is read from the
  caller's ``requests_list`` answer on every write, never from the terminal's
  tier.
* **The rules are filing's.** Every write calls :mod:`osprey.requests.filing`,
  and a rule it breaks answers 409 with the
  :class:`~osprey.requests.errors.RequestRefused` reason; the routes add no
  rule of their own. A close or issue that finds the thread already answered
  by someone else (it is closed, or it has a live issue) answers 409
  ``already_answered`` with the standing request; the caller's own retry of
  the same answer answers that request, 200.
* **One record login and one spool per app instance.** The record client and
  the spool directory are read from ``app.state`` (set once at start), never
  from the process environment, so several terminal apps can run in one
  process under different logins.
* **A write starts from drained reads.** The caller's list, the request a
  write answers and an Agent request's turn are read with ``wait=Drain()``, so
  a retry or a duplicate still in the caller's spool, or a turn the tailer has
  not committed yet, is seen before anything is written.
* **A send is read back** through :mod:`osprey.requests.submit`, which the
  agent's filing tool also calls. A duplicate answers 200 with the open
  request and ``duplicate: true``; a retry with the same client token answers
  the request that landed.
* **An Agent request names a turn, not its content.** The browser sends the
  turn key; the server reads that entry under the caller's login and copies
  its text or tool call into the request's facts.
* **An attached session is the caller's own transcript (D17).** The browser
  sends its session key; the server validates it, resolves it through the
  transcript map (a ``/clear`` moves a key to a new transcript) and refuses a
  transcript that is not this operator's. Only that transcript id is filed.
* **Machine data is classified here (D8).** A Machine data request naming a
  channel and a value is judged against the deployment's built limits with
  :func:`~osprey.requests.submit.classify_limit`; the liftable
  ``violation_type`` it answers replaces whatever the browser sent, so only a
  value the limits refuse makes the request checkable at a start.
* **The count is served from memory.** ``GET /count`` never reads the
  record: :func:`run_count_refresher` refreshes one count per app instance
  every :data:`COUNT_REFRESH_S`, and each write route has it refreshed at once
  after it lands. A record outage keeps the last count, so the sidebar row
  does not vanish while the record is away.
* **Sync ``def`` handlers.** Reads wait on the record; the event loop these
  routes share pumps the PTY WebSocket. The one exception is the draft route,
  which awaits a model for up to two minutes: it is ``async``, and its record
  reads go through ``asyncio.to_thread`` (D21).
* **A draft writes nothing (D14).** The draft route reads the thread, the
  attached session and the duplicates, sends one completion with no tools
  (read from ``app.state.request_draft_completion`` when set, a stub in tests
  and screenshot hubs) and answers ``{title, body, labels, duplicate_of}``.
  A model failure, an unparsable answer and a timeout each answer 503 with a
  reason; only Confirm (``/issue``) writes.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from osprey.agent_record.contract import TRANSCRIPT_KEY_PREFIX, Drain, is_token
from osprey.interfaces.web_terminal import transcript_map
from osprey.interfaces.web_terminal.config_view import UNREADABLE, section_of, terminal_config
from osprey.requests import drafting, filing, submit
from osprey.requests.config import requests_enabled
from osprey.requests.errors import (
    REASON_CLOSED,
    REASON_HAS_ISSUE,
    REASON_NOTICE_NOT_ANSWERED,
    RequestNotWritten,
    RequestRefused,
)
from osprey.requests.state import (
    CAUSE_WITHDRAWN,
    FACT_ASKED_VALUE,
    FACT_CHANNEL,
    FACT_VIOLATION,
    KIND_AGENT,
    KIND_MACHINE_DATA,
    KIND_NOTICE,
    LIFTABLE_VIOLATIONS,
    STATE_CLOSED,
    STATE_OPEN,
    has_live_issue,
)
from osprey.requests.state import (
    Request as FoldedRequest,
)

router = APIRouter(prefix="/api/terminal/requests")
logger = logging.getLogger(__name__)

#: The origins a browser may name; the agent, Feedback and seeding file
#: through their own paths and are never claimed by a browser.
BROWSER_ORIGINS = ("chip", "limits", "interface", "turn", "canopy", "form")

#: The ``facts`` member an Agent request's turn is copied into.
TURN_FACT = "turn"

#: The refusal of a close or an issue that lost to an earlier answer.
ALREADY_ANSWERED = "already_answered"
#: The refusal of an issue where no tracker is configured.
NO_TRACKER = "no_tracker"
#: The refusals of an attached session: no key, a malformed key, a Notice,
#: a transcript that is not the caller's.
SESSION_REQUIRED = "session_required"
INVALID_SESSION = "invalid_session"
NOTICE_ATTACHES_NONE = "notice_attaches_none"
SESSION_NOT_YOURS = "session_not_yours"
#: The refusals of a draft the model did not give (D21): the call failed, its
#: answer was not the JSON asked for, it took longer than the timeout.
MODEL_FAILED = "model_failed"
UNPARSABLE = "unparsable"
TIMEOUT = "timeout"

#: The ``app.state`` attribute a draft's completion is read from: an async
#: ``(system, user) -> str``. Unset, :func:`_draft_completion` is used.
DRAFT_COMPLETION_STATE = "request_draft_completion"

_MAX_TITLE = 200
_MAX_TEXT = 20_000
_MAX_REASON = 2_000
_MAX_LABELS = 20
_MAX_LABEL = 100


class FileBody(BaseModel):
    kind: str
    title: str = Field(min_length=1, max_length=_MAX_TITLE)
    text: str = Field(default="", max_length=_MAX_TEXT)
    origin: str
    facts: dict[str, Any] = Field(default_factory=dict)
    subject_key: str | None = Field(default=None, max_length=1_000)
    client_token: str | None = Field(default=None, max_length=200)
    turn_key: str | None = Field(default=None, max_length=1_000)
    attach_session: bool = False
    session_key: str | None = Field(default=None, max_length=100)


class ReplyBody(BaseModel):
    text: str = Field(min_length=1, max_length=_MAX_TEXT)


class CloseBody(BaseModel):
    cause: Literal["declined", "closed"]
    text: str | None = Field(default=None, max_length=_MAX_REASON)


class IssueBody(BaseModel):
    title: str = Field(min_length=1, max_length=_MAX_TITLE)
    body: str = Field(default="", max_length=_MAX_TEXT)
    labels: list[str] = Field(default_factory=list, max_length=_MAX_LABELS)


class DraftBody(BaseModel):
    note: str | None = Field(default=None, max_length=_MAX_REASON)


class SeenBody(BaseModel):
    upto: str = Field(min_length=1, max_length=1_000)


# ---------------------------------------------------------------------------
# What every route asks first
# ---------------------------------------------------------------------------


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Not Found")


def _unavailable(why: str) -> HTTPException:
    return HTTPException(status_code=503, detail={"reason": "record_unavailable", "detail": why})


def requests_offered(app: Any) -> bool:
    """Whether *app* offers Requests at all: ``requests.enabled`` in its render
    (an unreadable render is off), with a configured record client.

    The page stamps the answer on ``<html>`` so a terminal without the feature
    never polls the count. Whether a person is behind the login is the
    record's answer, read by the poll.
    """
    if not _record_configured(app):
        return False
    view = terminal_config(app)
    config = view.render()
    if config is UNREADABLE:
        return view.path is None and requests_enabled(None)
    return requests_enabled(config if isinstance(config, Mapping) else None)


def _record_configured(app: Any) -> bool:
    """False for a record client the environment never configured.

    Such a terminal has no record login, so no person can be behind it: the
    feature is not here (404), not out (503). A missing client is left to
    :func:`_client`.
    """
    client = getattr(app.state, "record_client", None)
    return client is None or not getattr(client, "_unconfigured", "")


def _client(request: Request) -> Any:
    client = getattr(request.app.state, "record_client", None)
    if client is None:
        raise _unavailable("this terminal has no record client")
    return client


def _spool(request: Request) -> Path:
    spool = getattr(request.app.state, "request_spool_dir", None)
    if spool is None:
        raise _unavailable("this terminal has no spool to write to")
    return Path(spool)


def _listing(request: Request, *, wait: Drain | None = None) -> tuple[Any, submit.Listing]:
    """The caller's record client and list; 404 or 503 when the route is not open.

    A write passes ``wait=Drain()``: what it decides from the list (a retry, a
    duplicate, standing) must include what the caller's spool already holds.
    """
    if not requests_offered(request.app):
        raise _not_found()
    client = _client(request)
    try:
        listing = submit.read_listing(client, wait=wait)
    except submit.RecordUnavailable as exc:
        raise _unavailable(str(exc)) from exc
    if not listing.caller_is_person:
        raise _not_found()
    return client, listing


def _read(client: Any, request_id: str, *, wait: Drain | None = None) -> Mapping[str, Any]:
    """One request as the caller may read it (JSON); 404 when they may not,
    503 on no answer."""
    try:
        data = submit.read_request(client, request_id, wait=wait)
    except submit.RecordUnavailable as exc:
        raise _unavailable(str(exc)) from exc
    if data is None:
        raise _not_found()
    return data


def _one(client: Any, request_id: str) -> tuple[Mapping[str, Any], FoldedRequest]:
    """The request a write answers, read drained, as JSON and folded; 404 or 503 as
    :func:`_read`."""
    data = _read(client, request_id, wait=Drain())
    try:
        return data, submit.request_from_json(data)
    except ValueError as exc:
        raise _not_found() from exc


@contextmanager
def _answered_as_http() -> Iterator[None]:
    """Answer each way a send or a write can fail with its status.

    No person behind the login 404; record unavailable 503; a rule refused
    409 with its reason; not stored 500; not read back in time 504.
    """
    try:
        yield
    except submit.NotAPerson as exc:
        raise _not_found() from exc
    except submit.RecordUnavailable as exc:
        raise _unavailable(str(exc)) from exc
    except RequestRefused as exc:
        raise HTTPException(
            status_code=409, detail={"reason": exc.reason, "detail": exc.detail}
        ) from exc
    except RequestNotWritten as exc:
        logger.warning("A request write was not stored: %s", exc)
        raise HTTPException(
            status_code=500, detail={"reason": "not_written", "detail": str(exc)}
        ) from exc
    except submit.NotConfirmed as exc:
        raise HTTPException(
            status_code=504,
            detail={
                "reason": "not_confirmed",
                "detail": "the record did not show the write in time; retry to check",
                "request_id": exc.request_id,
            },
        ) from exc


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


@router.get("")
def list_requests(request: Request) -> Mapping[str, Any]:
    """The caller's list answer: requests, standing, posture, mirror tracker."""
    _, listing = _listing(request)
    return listing.data


def _proxied(answer: Any) -> Mapping[str, Any]:
    """A record read the caller's login made, as the route answers it: 503 when
    the record could not answer, 404 when it answered nothing for this login."""
    if not answer.available:
        raise _unavailable(answer.unavailable or "the record did not answer")
    if not isinstance(answer.data, Mapping):
        raise _not_found()
    return answer.data


@router.get("/{request_id}/session")
def get_session(request_id: str, request: Request) -> Mapping[str, Any]:
    """The session the request's sender attached, up to its filing (D9, D17).

    The record answers it to the sender and a receiver only; anyone else, and
    a request with no session attached, is 404.
    """
    client, _ = _listing(request)
    try:
        answer = client.request_session(request_id)
    except Exception as exc:  # a transport the client did not wrap
        raise _unavailable(f"the session could not be read: {exc}") from exc
    return _proxied(answer)


@router.get("/{request_id}/duplicates")
def get_duplicates(request_id: str, request: Request) -> Mapping[str, Any]:
    """Tracker items like the request, ``{duplicates: [...]}`` (D16); a receiver only.

    Empty without a tracker; 404 for a login the record does not answer it to.
    """
    client, _ = _listing(request)
    try:
        answer = client.request_duplicates(request_id)
    except Exception as exc:  # a transport the client did not wrap
        raise _unavailable(f"the duplicates could not be read: {exc}") from exc
    return _proxied(answer)


@router.get("/count")
def get_count(request: Request) -> Mapping[str, Any]:
    """``{count, newest}`` from memory; never a record read.

    404 when Requests are off or the last answer said no person is behind the
    login; 503 only while the terminal has never had an answer.
    """
    if not requests_offered(request.app):
        raise _not_found()
    known = count_keeper(request.app).known
    if known is None:
        raise _unavailable("the count has not been read yet")
    if not known.person:
        raise _not_found()
    return {"count": known.count, "newest": known.newest}


@router.get("/attachable")
def get_attachable(request: Request, session_key: str = "") -> Mapping[str, Any]:
    """``{attachable}``: whether a filing naming *session_key* attaches a session (D17).

    True only when the key resolves to a transcript of the caller's own, as a
    filing would attach it. A key with no conversation yet, a malformed key
    and a transcript that is not the caller's are false. The form offers its
    attach switch on this answer.
    """
    if not requests_offered(request.app):
        raise _not_found()
    try:
        transcript = _transcript_of_key(request.app, session_key)
    except ValueError:
        return {"attachable": False}
    return {"attachable": _session_is_mine(request.app, transcript)}


@router.get("/{request_id}")
def get_request(request_id: str, request: Request) -> Mapping[str, Any]:
    """One request with ``unread`` and, for a Problem a receiver reads, its context."""
    client, _ = _listing(request)
    return _read(client, request_id)


# ---------------------------------------------------------------------------
# Filing
# ---------------------------------------------------------------------------


def _turn_drain(turn_key: str) -> Drain:
    """A drain that also waits for the turn's session transcript when the key
    names one (``cc:<identity>:<session>:<uuid>:<block>``)."""
    parts = turn_key.split(":")
    if len(parts) == 5 and parts[0] == TRANSCRIPT_KEY_PREFIX and is_token(parts[2]):
        return Drain(session_id=parts[2])
    return Drain()


def _turn(client: Any, turn_key: str) -> dict[str, Any]:
    """The turn *turn_key* names, as an Agent request's facts carry it.

    Read drained: the turn a person reports is often the one that just ended,
    which the tailer may not have committed yet. 422 only for a turn still
    missing after that.
    """
    try:
        answer = client.full_entry(turn_key, wait=_turn_drain(turn_key))
    except Exception as exc:  # a transport the client did not wrap
        raise _unavailable(f"the turn could not be read: {exc}") from exc
    if not answer.available:
        raise _unavailable(answer.unavailable or "the turn could not be read")
    entry = answer.data
    body = entry.get("body") if isinstance(entry, Mapping) else None
    if not isinstance(body, Mapping):
        raise HTTPException(
            status_code=422, detail={"reason": "unknown_turn", "detail": "no such turn"}
        )
    turn: dict[str, Any] = {"key": turn_key, "at": entry.get("ts")}
    if isinstance(body.get("text"), str):
        turn["text"] = body["text"]
    if isinstance(body.get("name"), str):
        turn["tool_call"] = {"name": body["name"], "input": body.get("input")}
    return turn


def _refused_session(status: int, reason: str, detail: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"reason": reason, "detail": detail})


def _session_is_mine(app: Any, transcript_id: str) -> bool:
    """Whether *transcript_id* is one of this operator's sessions (``routes/session.py``)."""
    from osprey.interfaces.web_terminal.routes.session import _is_mine

    return _is_mine(app, transcript_id)


def _transcript_of_key(app: Any, session_key: str) -> str:
    """The transcript *session_key* is on: the key validated and resolved
    through the transcript map (``/clear`` moves a key to a new transcript, and
    the one the operator was in is the one they mean). ``ValueError`` for a
    malformed key or transcript."""
    from osprey.interfaces.web_terminal.feedback_composer import validate_session_id

    return validate_session_id(transcript_map.get(app, validate_session_id(session_key)))


def _attached_session(request: Request, body: FileBody) -> str | None:
    """The transcript id a filing attaches, or ``None`` when it attaches none (D17).

    The browser's session key is resolved by :func:`_transcript_of_key` and
    refused unless that transcript is this operator's.
    """
    if not body.attach_session:
        return None
    if body.kind == KIND_NOTICE:
        raise _refused_session(422, NOTICE_ATTACHES_NONE, "a Notice attaches no session")
    if not body.session_key:
        raise _refused_session(422, SESSION_REQUIRED, "attaching a session names its key")
    try:
        transcript = _transcript_of_key(request.app, body.session_key)
    except ValueError as exc:
        raise _refused_session(422, INVALID_SESSION, str(exc)) from exc
    if not _session_is_mine(request.app, transcript):
        raise _refused_session(403, SESSION_NOT_YOURS, "No session of yours under this key.")
    return transcript


def _built_limits(app: Any) -> Mapping[str, Any] | None:
    """The deployment's limits by channel, as the next write would be judged;
    ``None`` with no readable render or no limits database."""
    view = terminal_config(app)
    config = view.render()
    if config is UNREADABLE or not isinstance(config, Mapping):
        return None
    from osprey.write_authorization import ApprovalRefused, load_limits

    try:
        return load_limits(config, view.path)
    except ApprovalRefused:
        return None


def _classified(app: Any, facts: dict[str, Any]) -> dict[str, Any]:
    """Machine data *facts* with the limit refusal the built limits give (D8).

    Facts naming a channel and an asked value get the liftable
    ``violation_type`` :func:`~osprey.requests.submit.classify_limit` answers,
    in place of any the browser sent; a value the limits admit, or no limits,
    keeps no liftable type, so nothing closes the request at a start. A type a
    start cannot lift (a step size) is kept as the refusal said it.
    """
    if FACT_CHANNEL not in facts or FACT_ASKED_VALUE not in facts:
        return facts
    found = submit.classify_limit(
        _built_limits(app), facts.get(FACT_CHANNEL), facts.get(FACT_ASKED_VALUE)
    )
    if found is not None:
        facts[FACT_VIOLATION] = found
    elif facts.get(FACT_VIOLATION) in LIFTABLE_VIOLATIONS:
        del facts[FACT_VIOLATION]
    return facts


@router.post("")
def file_request(body: FileBody, request: Request) -> dict[str, Any]:
    """File a request; the request as the record then holds it."""
    client, listing = _listing(request, wait=Drain())
    spool = _spool(request)
    if body.origin not in BROWSER_ORIGINS:
        raise HTTPException(
            status_code=422,
            detail={"reason": "unknown_origin", "detail": f"origin is one of {BROWSER_ORIGINS}"},
        )
    session_id = _attached_session(request, body)
    facts = dict(body.facts)
    if body.kind == KIND_MACHINE_DATA:
        facts = _classified(request.app, facts)
    subject_key = body.subject_key
    if body.kind == KIND_AGENT:
        if not body.turn_key:
            raise HTTPException(
                status_code=422,
                detail={"reason": "turn_required", "detail": "an Agent request names a turn"},
            )
        facts[TURN_FACT] = _turn(client, body.turn_key)
        subject_key = body.turn_key
    with _answered_as_http():
        sent = submit.submit(
            client,
            spool_dir=spool,
            kind=body.kind,
            title=body.title,
            text=body.text,
            origin=body.origin,
            facts=facts,
            subject_key=subject_key,
            client_token=body.client_token,
            session_id=session_id,
            listing=listing,
            control_system=section_of(terminal_config(request.app).render()),
        )
    _after_write(request)
    return {"request": dict(sent.request), "duplicate": sent.duplicate}


# ---------------------------------------------------------------------------
# Answering
# ---------------------------------------------------------------------------


def _answer(
    request: Request,
    request_id: str,
    write: Callable[[FoldedRequest, submit.Listing, Path], None],
    until: Callable[[Mapping[str, Any]], bool],
) -> Mapping[str, Any]:
    """Read the caller's standing and the request, write, read back until *until*."""
    client, listing = _listing(request, wait=Drain())
    spool = _spool(request)
    _, folded = _one(client, request_id)
    with _answered_as_http():
        write(folded, listing, spool)
        standing = submit.read_back(client, request_id, until)
    _after_write(request)
    return standing


def _target(spool: Path) -> filing.Target:
    return filing.Target(spool_dir=spool)


def _already_answered(standing: Mapping[str, Any]) -> HTTPException:
    return HTTPException(
        status_code=409, detail={"reason": ALREADY_ANSWERED, "request": dict(standing)}
    )


def _settled(
    request: Request, client: Any, request_id: str, mine: Callable[[Mapping[str, Any]], bool]
) -> Mapping[str, Any]:
    """The answer to a write filing refused because the thread is already answered.

    The caller's own earlier answer (a retry after a read-back that timed out)
    answers the standing request; anyone else's is 409 ``already_answered``.
    """
    standing = _read(client, request_id, wait=Drain())
    if not mine(standing):
        raise _already_answered(standing)
    _after_write(request)
    return standing


def _answer_once(
    request: Request,
    request_id: str,
    write: Callable[[FoldedRequest, submit.Listing, Path], None],
    *,
    lost_to: str,
    landed: Callable[[FoldedRequest, Mapping[str, Any]], bool],
    mine: Callable[[str, Mapping[str, Any]], bool],
) -> Mapping[str, Any]:
    """Write an answer only one can give (a close, an issue) and read it back.

    Filing's refusal *lost_to* (the thread is closed, it has a live issue) and
    an answer that landed after someone else's both answer
    :func:`_settled`: 200 for the caller's own answer, else 409
    ``already_answered``. *landed* says when the record shows an answer to the
    write, *mine* whether it is the caller's.
    """
    client, listing = _listing(request, wait=Drain())
    spool = _spool(request)
    _, folded = _one(client, request_id)
    me = spool.name
    with _answered_as_http():
        try:
            write(folded, listing, spool)
        except RequestRefused as exc:
            if exc.reason != lost_to:
                raise
            return _settled(request, client, request_id, lambda d: mine(me, d))
        standing = submit.read_back(client, request_id, lambda d: landed(folded, d))
    if not mine(me, standing):
        raise _already_answered(standing)
    _after_write(request)
    return standing


@router.post("/{request_id}/reply")
def reply(request_id: str, body: ReplyBody, request: Request) -> Mapping[str, Any]:
    """Add a message to an open thread."""
    holder: dict[str, Any] = {}

    def write(folded: FoldedRequest, _listing: submit.Listing, spool: Path) -> None:
        holder["author"] = spool.name
        holder["before"] = sum(1 for m in folded.thread if m.author == spool.name)
        filing.reply(folded, body.text, target=_target(spool))

    def until(data: Mapping[str, Any]) -> bool:
        mine = [
            m
            for m in data.get("thread") or ()
            if isinstance(m, Mapping) and m.get("author") == holder["author"]
        ]
        return bool(len(mine) > holder["before"])

    return _answer(request, request_id, write, until)


def _closed(_folded: FoldedRequest, data: Mapping[str, Any]) -> bool:
    return data.get("state") == STATE_CLOSED


def _closed_with(cause: str) -> Callable[[str, Mapping[str, Any]], bool]:
    def mine(me: str, data: Mapping[str, Any]) -> bool:
        return (
            data.get("state") == STATE_CLOSED
            and data.get("closed_by") == me
            and data.get("cause") == cause
        )

    return mine


@router.post("/{request_id}/close")
def close(request_id: str, body: CloseBody, request: Request) -> Mapping[str, Any]:
    """Close an open thread as a receiver: ``declined`` with a reason on a thread
    a start or the host review checks, ``closed`` with a note otherwise.

    A close that lost to an earlier one answers 409 ``already_answered`` with
    the standing request; a retry of the caller's own close answers it, 200.
    """

    def write(folded: FoldedRequest, listing: submit.Listing, spool: Path) -> None:
        filing.close(
            folded,
            body.cause,
            body.text,
            caller_is_receiver=listing.caller_is_receiver,
            caller=spool.name,
            target=_target(spool),
        )

    return _answer_once(
        request,
        request_id,
        write,
        lost_to=REASON_CLOSED,
        landed=_closed,
        mine=_closed_with(body.cause),
    )


@router.post("/{request_id}/withdraw")
def withdraw(request_id: str, request: Request) -> Mapping[str, Any]:
    """Withdraw an open request (its sender) or an open Notice (a receiver)."""

    def write(folded: FoldedRequest, listing: submit.Listing, spool: Path) -> None:
        filing.withdraw(
            folded,
            caller=spool.name,
            caller_is_receiver=listing.caller_is_receiver,
            target=_target(spool),
        )

    return _answer_once(
        request,
        request_id,
        write,
        lost_to=REASON_CLOSED,
        landed=_closed,
        mine=_closed_with(CAUSE_WITHDRAWN),
    )


def _issue_key(data: Mapping[str, Any] | FoldedRequest) -> Any:
    issue = data.issue if isinstance(data, FoldedRequest) else data.get("issue")
    return issue.get("key") if isinstance(issue, Mapping) else None


@router.post("/{request_id}/issue")
def confirm_issue(request_id: str, body: IssueBody, request: Request) -> Mapping[str, Any]:
    """Confirm a receiver's tracker draft (D15): an ``issue`` event the record
    service posts. Nothing is posted from here.

    409 ``no_tracker`` without a configured tracker; filing's refusals
    otherwise (``has_issue`` is tested with ``has_live_issue``). An issue that
    lost to another receiver's answers 409 ``already_answered``.
    """
    title = body.title.strip()

    def write(folded: FoldedRequest, listing: submit.Listing, spool: Path) -> None:
        if listing.data.get("tracker_configured") is not True:
            raise HTTPException(
                status_code=409,
                detail={"reason": NO_TRACKER, "detail": "no tracker is configured"},
            )
        try:
            filing.confirm_issue(
                folded,
                title,
                body.body,
                body.labels,
                caller_is_receiver=listing.caller_is_receiver,
                target=_target(spool),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail={"reason": "title_required", "detail": str(exc)}
            ) from exc

    def landed(folded: FoldedRequest, data: Mapping[str, Any]) -> bool:
        return data.get("state") == STATE_CLOSED or _issue_key(data) not in (
            None,
            _issue_key(folded),
        )

    def mine(me: str, data: Mapping[str, Any]) -> bool:
        issue = data.get("issue")
        posted = data.get("posted")
        return (
            data.get("state") == STATE_OPEN
            and isinstance(issue, Mapping)
            and issue.get("by") == me
            and issue.get("title") == title
            and not (isinstance(posted, Mapping) and posted.get("permanent"))
        )

    return _answer_once(
        request, request_id, write, lost_to=REASON_HAS_ISSUE, landed=landed, mine=mine
    )


# ---------------------------------------------------------------------------
# The tracker draft (D14, D21)
# ---------------------------------------------------------------------------


def _refused_draft(status: int, reason: str, detail: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"reason": reason, "detail": detail})


async def _draft_completion(system: str, user: str) -> str:
    """One completion on logbook compose's provider and model (D14); no tools.

    Raises whatever resolving the provider or the call raises; the route
    answers each as ``model_failed``.
    """
    from osprey.interfaces.artifacts.logbook import _resolve_composition_model
    from osprey.models.completion import aget_chat_completion
    from osprey.models.messages import ChatCompletionRequest, ChatMessage

    provider, model_id = _resolve_composition_model(None)
    answer = await aget_chat_completion(
        chat_request=ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content=system),
                ChatMessage(role="user", content=user),
            ]
        ),
        provider=provider,
        model_id=model_id,
    )
    return answer if isinstance(answer, str) else str(answer)


def _draft_context(
    request: Request, request_id: str
) -> tuple[FoldedRequest, Mapping[str, Any] | None, list[Mapping[str, Any]]]:
    """The thread, its attached session and the duplicates a draft is fed.

    404 for a caller who is not a receiver or may not read the request; 409
    ``no_tracker``, ``closed``, ``notice_not_answered`` or ``has_issue`` for a
    thread no draft is for; 503 when the record does not answer.
    """
    client, listing = _listing(request, wait=Drain())
    if not listing.caller_is_receiver:
        raise _not_found()
    _, folded = _one(client, request_id)
    if listing.data.get("tracker_configured") is not True:
        raise _refused_draft(409, NO_TRACKER, "no tracker is configured")
    if folded.state != STATE_OPEN:
        raise _refused_draft(409, REASON_CLOSED, "the request is closed")
    if folded.kind == KIND_NOTICE:
        raise _refused_draft(409, REASON_NOTICE_NOT_ANSWERED, "a Notice takes no answer")
    if has_live_issue(folded):
        raise _refused_draft(409, REASON_HAS_ISSUE, "the request already has an issue")

    session: Mapping[str, Any] | None = None
    if folded.session_id is not None:
        try:
            answer = client.request_session(request_id)
        except Exception as exc:  # a transport the client did not wrap
            raise _unavailable(f"the session could not be read: {exc}") from exc
        if not answer.available:
            raise _unavailable(answer.unavailable or "the record did not answer")
        session = answer.data if isinstance(answer.data, Mapping) else None

    try:
        answer = client.request_duplicates(request_id)
    except Exception as exc:  # a transport the client did not wrap
        raise _unavailable(f"the duplicates could not be read: {exc}") from exc
    if not answer.available:
        raise _unavailable(answer.unavailable or "the record did not answer")
    found = answer.data.get("duplicates") if isinstance(answer.data, Mapping) else None
    duplicates = [d for d in found if isinstance(d, Mapping)] if isinstance(found, list) else []
    return folded, session, duplicates


@router.post("/{request_id}/draft")
async def draft(
    request_id: str, request: Request, body: DraftBody | None = None
) -> Mapping[str, Any]:
    """Draft a tracker issue from the thread for a receiver (D14); nothing is written.

    Answers ``{title, body, labels, duplicate_of}``; ``duplicate_of`` is one of
    the duplicate search's URLs or ``None``. 503 ``model_failed``,
    ``unparsable`` or ``timeout`` when the model gave no draft.
    """
    folded, session, duplicates = await asyncio.to_thread(_draft_context, request, request_id)
    prompt = drafting.user_prompt(
        folded, session=session, duplicates=duplicates, note=body.note if body else None
    )
    complete = getattr(request.app.state, DRAFT_COMPLETION_STATE, None) or _draft_completion
    try:
        text = await asyncio.wait_for(
            complete(drafting.SYSTEM_PROMPT, prompt), drafting.DRAFT_TIMEOUT_S
        )
    except TimeoutError as exc:
        raise _refused_draft(
            503, TIMEOUT, f"no draft within {drafting.DRAFT_TIMEOUT_S:.0f} s"
        ) from exc
    except HTTPException as exc:
        raise _refused_draft(503, MODEL_FAILED, _detail_line(exc.detail)) from exc
    except Exception as exc:
        logger.warning("A request draft failed: %s", exc)
        raise _refused_draft(503, MODEL_FAILED, f"the model call failed: {exc}") from exc
    try:
        parsed = drafting.parse_draft(
            text, duplicate_urls=[str(d.get("url")) for d in duplicates if d.get("url")]
        )
    except drafting.DraftUnparsable as exc:
        raise _refused_draft(503, UNPARSABLE, str(exc)) from exc
    return parsed.as_json()


def _detail_line(detail: Any) -> str:
    if isinstance(detail, Mapping):
        return str(detail.get("detail") or detail)
    return str(detail)


@router.post("/{request_id}/seen")
def seen(request_id: str, body: SeenBody, request: Request) -> dict[str, Any]:
    """Record that the caller has read the request up to ``upto``."""
    client, _ = _listing(request, wait=Drain())
    spool = _spool(request)
    _, folded = _one(client, request_id)
    with _answered_as_http():
        filing.mark_seen(folded, body.upto, target=_target(spool))
    _after_write(request)
    return {"ok": True}


# ---------------------------------------------------------------------------
# The count
# ---------------------------------------------------------------------------

#: How often the background task refreshes the count. Well inside the 10 s in
#: which a change made in another terminal must show, with room for the read.
COUNT_REFRESH_S = 3.0

#: Why an item counts, as ``newest.cause`` names it: an open thread waiting
#: on a receiver, a sender's thread closed by someone else, a reply by
#: someone else, an open Notice.
CAUSE_WAITING = "waiting"
CAUSE_ANSWER = "answer"
CAUSE_REPLY = "reply"
CAUSE_NOTICE = "notice"


@dataclass(frozen=True)
class Count:
    """One count answer: whether a person is behind the login, the count and
    the kind and cause of its newest item (``None`` when the count is 0)."""

    person: bool
    count: int = 0
    newest: Mapping[str, str] | None = None


def _when(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _counted(
    item: Mapping[str, Any], login: str | None, receiver: bool
) -> tuple[datetime, str] | None:
    """``(time, cause)`` when *item* counts for the caller, else ``None``."""
    kind = item.get("kind")
    filed = _when(item.get("filed_at"))
    if filed is None:
        return None
    mine = login is not None and item.get("sender") == login
    if kind == KIND_NOTICE:
        if item.get("unread") is True and item.get("state") == STATE_OPEN and not mine:
            return filed, CAUSE_NOTICE
        return None
    if receiver:
        # A receiver counts open threads only; replies mark rows unread.
        if item.get("state") == STATE_OPEN and not mine:
            return filed, CAUSE_WAITING
        return None
    if not mine or item.get("unread") is not True:
        return None
    activity: list[tuple[datetime, str]] = []
    closed = _when(item.get("closed_at"))
    if (
        item.get("state") == STATE_CLOSED
        and closed is not None
        and item.get("closed_by") not in (None, login)
    ):
        activity.append((closed, CAUSE_ANSWER))
    for message in item.get("thread") or ():
        if isinstance(message, Mapping) and message.get("author") != login:
            at = _when(message.get("at"))
            if at is not None:
                activity.append((at, CAUSE_REPLY))
    return max(activity, key=lambda a: a[0]) if activity else None


def count_of(listing: submit.Listing, login: str | None) -> Count:
    """The count *listing* gives the caller *login*.

    A receiver counts open threads; a sender counts their own threads with an
    unopened close or reply by someone else; everyone counts unopened open
    Notices.
    """
    if not listing.caller_is_person:
        return Count(person=False)
    items = [
        (hit, item)
        for item in listing.data.get("requests") or ()
        if isinstance(item, Mapping)
        and (hit := _counted(item, login, listing.caller_is_receiver)) is not None
    ]
    if not items:
        return Count(person=True)
    (_, cause), item = max(items, key=lambda pair: pair[0][0])
    return Count(
        person=True, count=len(items), newest={"kind": str(item.get("kind")), "cause": cause}
    )


class CountKeeper:
    r"""The count one terminal app serves, refreshed off the request path.

    Only :func:`run_count_refresher` reads the record for it. A write route
    :meth:`poke`\ s the refresher, which then reads at once (drained, so the
    write is in it) instead of waiting out its interval; the write's answer
    never waits on that read.
    """

    def __init__(self) -> None:
        self.known: Count | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None

    def refresh(self, app: Any, *, wait: Drain | None = None) -> Count | None:
        """Read the caller's list once and keep its count.

        With Requests off nothing is read. A record outage keeps the last
        count.
        """
        if not requests_offered(app):
            return self.known
        client = getattr(app.state, "record_client", None)
        if client is None:
            return self.known
        spool = getattr(app.state, "request_spool_dir", None)
        try:
            listing = submit.read_listing(client, wait=wait)
        except submit.RecordUnavailable as exc:
            logger.debug("The request count kept its last answer: %s", exc)
            return self.known
        self.known = count_of(listing, Path(spool).name if spool is not None else None)
        return self.known

    def poke(self) -> None:
        """Ask the running refresher to read now; safe from any thread."""
        loop, wake = self._loop, self._wake
        if loop is None or wake is None:
            return
        with suppress(RuntimeError):  # the loop has closed
            loop.call_soon_threadsafe(wake.set)


def count_keeper(app: Any) -> CountKeeper:
    """The app's :class:`CountKeeper`, made on first use."""
    keeper = getattr(app.state, "request_count", None)
    if keeper is None:
        keeper = CountKeeper()
        app.state.request_count = keeper
    return keeper


def _after_write(request: Request) -> None:
    """Have the count refreshed at once after this terminal's own write."""
    count_keeper(request.app).poke()


async def run_count_refresher(app: Any, interval: float = COUNT_REFRESH_S) -> None:
    """Refresh *app*'s count every *interval* seconds, and at once when a
    write pokes it, until cancelled."""
    keeper = count_keeper(app)
    wake = asyncio.Event()
    keeper._loop, keeper._wake = asyncio.get_running_loop(), wake
    wait: Drain | None = None
    try:
        while True:
            try:
                await asyncio.to_thread(keeper.refresh, app, wait=wait)
            except asyncio.CancelledError:
                raise
            except Exception:  # one bad cycle must not stop the count
                logger.warning("The request count refresh failed", exc_info=True)
            try:
                await asyncio.wait_for(wake.wait(), interval)
                wait = Drain()
            except TimeoutError:
                wait = None
            wake.clear()
    finally:
        keeper._loop = keeper._wake = None
