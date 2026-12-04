"""Request routes: read, file and answer requests under the session's login.

All under ``/api/terminal/requests``::

    GET  ""                the caller's list and standing (the record's answer)
    GET  /{id}             one request
    POST ""                file a request          {kind, title, text, origin, facts,
                                                    subject_key, client_token, turn_key}
    POST /{id}/reply       add to the thread       {text}
    POST /{id}/decision    accept or decline       {outcome, reason}
    POST /{id}/live        say it is in effect
    POST /{id}/withdraw    withdraw it
    POST /{id}/seen        mark it read            {upto}
    GET  /count            the sidebar count, from memory   {count, newest}

Rules these handlers keep, each easy to undo by accident:

* **404 when the feature is not here.** Every route answers 404 when
  ``requests.enabled`` is off in the render, when the terminal's record client
  was never configured, or when the record says no person is behind the login. A record that cannot be asked answers 503, never 404,
  so the browser keeps what it shows.
* **Standing is the record's (D5).** ``caller_is_receiver`` is read from the
  caller's ``requests_list`` answer on every write, never from the terminal's
  tier. A rule a write breaks answers 409 with the
  :class:`~osprey.requests.errors.RequestRefused` reason.
* **One record login and one spool per app instance.** The record client and
  the spool directory are read from ``app.state`` (set once at start), never
  from the process environment, so several terminal apps can run in one
  process under different logins.
* **A write starts from drained reads.** The caller's list, the request a
  write answers and an Agent request's turn are read with ``wait=Drain()``, so
  a retry or a duplicate still in the caller's spool, or a turn the tailer has
  not committed yet, is seen before anything is written.
* **A send is read back (D8)** through :mod:`osprey.requests.submit`, which the
  agent's filing tool also calls. A duplicate answers 200 with the waiting
  request and ``duplicate: true``; a retry with the same client token answers
  the request that landed. A decision that lost to an earlier one answers 409
  ``already_answered`` with the standing request.
* **An Agent request names a turn, not its content.** The browser sends the
  turn key; the server reads that entry under the caller's login and copies
  its text or tool call into the request's facts.
* **The count is served from memory (D11).** ``GET /count`` never reads the
  record: :func:`run_count_refresher` refreshes one count per app instance
  every :data:`COUNT_REFRESH_S`, and each write route has it refreshed at once
  after it lands. A record outage keeps the last count, so the sidebar row
  does not vanish while the record is away.
* **A prepared change is answered by its merge (D35).** For a request whose
  ``change`` holds a prepared pull or merge request that is not closed, a
  receiver's accept and live answer 409 ``change_prepared``
  (:data:`CHANGE_PREPARED_DETAIL`); decline stays open. The host command is not
  bound by this.
* **Sync ``def`` handlers.** Reads wait on the record; the event loop these
  routes share pumps the PTY WebSocket.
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
from osprey.interfaces.web_terminal.config_view import UNREADABLE, terminal_config
from osprey.requests import filing, submit
from osprey.requests.config import requests_enabled
from osprey.requests.errors import RequestNotWritten, RequestRefused
from osprey.requests.state import (
    CHANGE_CLOSED,
    CHANGE_PREPARED,
    KIND_AGENT,
    KIND_NOTICE,
    STATE_ACCEPTED,
    STATE_DECLINED,
    STATE_LIVE,
    STATE_WAITING,
    STATE_WITHDRAWN,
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

#: The refusal of accept and live for a request with a prepared change.
CHANGE_PREPARED_REASON = "change_prepared"
CHANGE_PREPARED_DETAIL = "this request is answered by merging its prepared change"

_MAX_TITLE = 200
_MAX_TEXT = 20_000
_MAX_REASON = 2_000


class FileBody(BaseModel):
    kind: str
    title: str = Field(min_length=1, max_length=_MAX_TITLE)
    text: str = Field(default="", max_length=_MAX_TEXT)
    origin: str
    facts: dict[str, Any] = Field(default_factory=dict)
    subject_key: str | None = Field(default=None, max_length=1_000)
    client_token: str | None = Field(default=None, max_length=200)
    turn_key: str | None = Field(default=None, max_length=1_000)


class ReplyBody(BaseModel):
    text: str = Field(min_length=1, max_length=_MAX_TEXT)


class DecisionBody(BaseModel):
    outcome: Literal["accepted", "declined"]
    reason: str | None = Field(default=None, max_length=_MAX_REASON)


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


def _refuse_prepared_change(data: Mapping[str, Any]) -> None:
    """409 ``change_prepared`` when *data* holds a prepared change that is not closed."""
    change = data.get("change")
    if not isinstance(change, Mapping):
        return
    if change.get(CHANGE_PREPARED) and not change.get(CHANGE_CLOSED):
        raise HTTPException(
            status_code=409,
            detail={
                "reason": CHANGE_PREPARED_REASON,
                "detail": CHANGE_PREPARED_DETAIL,
                "change": dict(change),
            },
        )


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
    facts = dict(body.facts)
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
            listing=listing,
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
    *,
    receiver_check: Callable[[Mapping[str, Any]], None] | None = None,
) -> Mapping[str, Any]:
    """Read the caller's standing and the request, write, read back until *until*.

    *receiver_check* runs on the request before the write when the caller is
    a receiver; it refuses by raising.
    """
    client, listing = _listing(request, wait=Drain())
    spool = _spool(request)
    data, folded = _one(client, request_id)
    if receiver_check is not None and listing.caller_is_receiver:
        receiver_check(data)
    with _answered_as_http():
        write(folded, listing, spool)
        standing = submit.read_back(client, request_id, until)
    _after_write(request)
    return standing


def _target(spool: Path) -> filing.Target:
    return filing.Target(spool_dir=spool)


@router.post("/{request_id}/reply")
def reply(request_id: str, body: ReplyBody, request: Request) -> Mapping[str, Any]:
    """Add a message to the thread."""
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


@router.post("/{request_id}/decision")
def decide(request_id: str, body: DecisionBody, request: Request) -> Mapping[str, Any]:
    """Accept or decline a waiting request; 409 ``already_answered`` when it lost.

    A retry of a decision the caller already won (the first answer timed out
    before it showed) answers the standing request, 200. Accepting a request
    with a prepared change is 409 ``change_prepared``.
    """
    client, listing = _listing(request, wait=Drain())
    spool = _spool(request)
    data, folded = _one(client, request_id)
    if folded.state in (STATE_ACCEPTED, STATE_DECLINED, STATE_LIVE) and listing.caller_is_receiver:
        if folded.decided_by == spool.name and folded.state == body.outcome:
            _after_write(request)
            return _read(client, request_id, wait=Drain())
        raise _already_answered(client, request_id)
    if body.outcome == STATE_ACCEPTED and listing.caller_is_receiver:
        _refuse_prepared_change(data)
    with _answered_as_http():
        filing.decide(
            folded,
            body.outcome,
            body.reason,
            caller_is_receiver=listing.caller_is_receiver,
            target=_target(spool),
        )
        standing = submit.read_back(client, request_id, lambda d: d.get("state") != STATE_WAITING)
    if standing.get("decided_by") != spool.name or standing.get("state") != body.outcome:
        raise HTTPException(
            status_code=409, detail={"reason": "already_answered", "request": dict(standing)}
        )
    _after_write(request)
    return standing


def _already_answered(client: Any, request_id: str) -> HTTPException:
    return HTTPException(
        status_code=409,
        detail={
            "reason": "already_answered",
            "request": dict(_read(client, request_id, wait=Drain())),
        },
    )


@router.post("/{request_id}/live")
def live(request_id: str, request: Request) -> Mapping[str, Any]:
    """Say an accepted request is now in effect; 409 ``change_prepared`` for one with a
    prepared change."""

    def write(folded: FoldedRequest, listing: submit.Listing, spool: Path) -> None:
        filing.mark_live(
            folded, caller_is_receiver=listing.caller_is_receiver, target=_target(spool)
        )

    return _answer(
        request,
        request_id,
        write,
        lambda d: d.get("state") == STATE_LIVE,
        receiver_check=_refuse_prepared_change,
    )


@router.post("/{request_id}/withdraw")
def withdraw(request_id: str, request: Request) -> Mapping[str, Any]:
    """Withdraw a waiting request (its sender) or an open Notice (a receiver)."""

    def write(folded: FoldedRequest, listing: submit.Listing, spool: Path) -> None:
        filing.withdraw(
            folded,
            caller=spool.name,
            caller_is_receiver=listing.caller_is_receiver,
            target=_target(spool),
        )

    return _answer(request, request_id, write, lambda d: d.get("state") == STATE_WITHDRAWN)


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
# The count (D11, D12)
# ---------------------------------------------------------------------------

#: How often the background task refreshes the count. Well inside the 10 s in
#: which a change made in another terminal must show, with room for the read.
COUNT_REFRESH_S = 3.0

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
        if item.get("unread") is True and item.get("state") == STATE_WAITING and not mine:
            return filed, CAUSE_NOTICE
        return None
    if receiver:
        # D12: a receiver counts waiting requests only; replies mark rows unread.
        if item.get("state") == STATE_WAITING and not mine:
            return filed, CAUSE_WAITING
        return None
    if not mine or item.get("unread") is not True:
        return None
    activity: list[tuple[datetime, str]] = []
    decided = _when(item.get("decided_at"))
    if decided is not None and item.get("decided_by") not in (None, login):
        activity.append((decided, CAUSE_ANSWER))
    for message in item.get("thread") or ():
        if isinstance(message, Mapping) and message.get("author") != login:
            at = _when(message.get("at"))
            if at is not None:
                activity.append((at, CAUSE_REPLY))
    return max(activity, key=lambda a: a[0]) if activity else None


def count_of(listing: submit.Listing, login: str | None) -> Count:
    """The count *listing* gives the caller *login* (D11, D12).

    A receiver counts waiting requests; a sender counts their own requests
    with an unopened answer or reply; everyone counts unopened open Notices.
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
        count (D11).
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
