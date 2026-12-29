"""The web terminal's approve card: a person approving, seeing and stopping a program's writes.

A program that writes through the connector with no person at a prompt — an
optimizer run — asks for a bounded **write authorization** by writing a
request into its ledger directory (:func:`osprey_connectors.write_authorization.write_request`).
This terminal reads the holders' requests from a read-only bind
(``OSPREY_WRITE_REQUESTS_DIR``) and shows the signed-in login the ones that
name it as owner; approving one issues the grant into this login's own
``authorizations`` directory, beside its control-context record.

Routes, every one answering for the login this terminal acts as
(:func:`~osprey_connectors.identity.acting_identity`), and every refusal in the
posture route's envelope, ``{detail: {reason, phrase?, ceiling?}}``:

* ``GET /api/terminal/write-authorizations`` — the pending requests for this
  login (not expired, not yet approved) and this login's authorizations, each
  marked ``in_force``, ``self_issued`` and ``revocable``. Grants that ended
  more than an hour ago are pruned here. A program's self-issued grant at
  ``allowed`` naming this login is listed from the holders' ledger directory
  this terminal sees read-only, not ``revocable``: moving the switch off
  ``allowed`` ends it.
* ``GET /api/terminal/write-authorizations/requests/{id}`` — one request as the
  approve card shows it (:func:`osprey.write_authorization.card`): channels,
  ranges, each channel's limits or that none are known, current values read through
  this terminal's own connector, steps, expiry, lease, holder, label, the
  completion the run will perform, and that a write the limits refuse still
  costs its step; plus the locks that would refuse the approval.
* ``POST /api/terminal/write-authorizations`` ``{request_id, view_id, session_id?}`` —
  approve, on the card that carried ``view_id``: a card from before the login's
  record last changed, by a stop or otherwise, approves nothing, and neither
  does one whose request the program has written again since. Shaped like
  ``POST /api/terminal/posture``:
  the login is the acting identity, the login's ceiling is checked (``tier_caps`` for ``never`` or
  ``unknown``), then the locks no gesture lifts (``tier_never``,
  ``readonly_run``), then every channel against its limits on the target (422
  ``writes_refused`` / ``not_writable`` / ``not_numeric`` / ``outside_limits``,
  503 ``limits_unavailable``), then the grant is issued under the record lock,
  refusing 409 ``auth_overlap`` against another program's live grant on the
  same channel of the same machine: one in this login's directory, or a
  self-issued one in the holders' ledger this terminal sees.
* ``POST /api/terminal/write-authorizations/{id}/revoke`` ``{session_id?}`` —
  mark one of this login's grants revoked. The chip's off control for the
  machine does the same for every grant on it, through the switch's own writer.
  A declined request's grant is answered as declined, not as missing.
* ``POST /api/terminal/write-authorizations/requests/{id}/decline``
  ``{session_id?}`` — refuse one request that names this login: the grant it
  waits for is written already revoked
  (:func:`osprey_connectors.write_authorization.decline_request`), so the
  request leaves the pending list and the holder's wait ends with
  ``auth_revoked`` rather than at the request's expiry. Like a revoke, it is
  never refused for tier or a lock: it allows nothing. It is refused for a
  request naming a machine this deployment does not configure, as an
  approval is, and it never creates or changes this login's record.

``GET /api/terminal/posture`` reports how many requests wait on this login
(``write_requests_waiting``), counted by :func:`waiting_requests` as the
listing counts them.

Every gesture files one audit line, as the posture route's do.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from osprey import control_view
from osprey import write_authorization as approval
from osprey.interfaces.web_terminal.config_view import (
    TIER_UNKNOWN,
    UNREADABLE,
    login_tier,
    rendered_config,
    section_of,
)
from osprey.interfaces.web_terminal.routes import websocket as posture_routes
from osprey_connectors import control_context, posture_store
from osprey_connectors import write_authorization as wa
from osprey_connectors.identity import acting_identity
from osprey_connectors.refusals import refusal_phrase

logger = logging.getLogger(__name__)

router = APIRouter()

#: The audit subjects of the three gestures.
AUDIT_SUBJECT_APPROVE = "write_authorization_approve"
AUDIT_SUBJECT_REVOKE = "write_authorization_revoke"
AUDIT_SUBJECT_DECLINE = "write_authorization_decline"

#: Route outcomes that are not write-verdict reasons: answers about the request.
REASON_INVALID_ID = "invalid_request_id"
REASON_REQUEST_MISSING = "request_missing"
REASON_REQUEST_UNREADABLE = "request_unreadable"
REASON_OWNER_MISMATCH = "owner_mismatch"
REASON_ALREADY_APPROVED = "already_approved"
REASON_ALREADY_ANSWERED = "already_answered"
REASON_NOT_TAKEN = "not_taken"
REASON_GRANT_MISSING = "authorization_missing"
#: The word the switch route refuses with for the same cause.
REASON_STOPPED_SINCE = "stopped_since"
REASON_REQUEST_CHANGED = "request_changed"

#: An approval on a card from before the record last changed.
CARD_OUTDATED_PHRASE = (
    "This card is out of date, for example because of a stop. Nothing was approved. "
    "Select the request again to review it."
)
#: An approval of a request that is not the one the card showed.
REQUEST_CHANGED_PHRASE = (
    "The program changed this request after the card was read. Nothing was approved. "
    "Select the request again to review it."
)
#: An approval that such a change overtook while it was being written.
APPROVAL_WITHDRAWN_PHRASE = (
    "A change arrived during the approval, for example a stop, so the approval was withdrawn. "
    "The program must ask again."
)

#: How long reading the current values for a card or an approval may take, in
#: all: a machine that does not answer leaves them without values, not waiting.
VALUES_TIMEOUT_S: Final = 3.0
#: How long one channel's read may take.
VALUE_READ_TIMEOUT_S: Final = 2.0

#: Value reads given up on, kept referenced until their pools have closed.
_closing: set[asyncio.Future[Any]] = set()

_ID = re.compile(r"[0-9a-f]{32}")

_ENVELOPE_FIELDS = frozenset({"phrase", "ceiling"})


class ApproveRequest(BaseModel):
    """``POST /api/terminal/write-authorizations``: which request, on which view of it."""

    request_id: str
    session_id: str | None = None
    #: The card's ``view_id``, sent back as it was.
    view_id: str | None = None


class RevokeRequest(BaseModel):
    """``POST /api/terminal/write-authorizations/{id}/revoke``."""

    session_id: str | None = None


class DeclineRequest(BaseModel):
    """``POST /api/terminal/write-authorizations/requests/{id}/decline``."""

    session_id: str | None = None


# -- reading ----------------------------------------------------------------------


async def read_current_values(
    config_path: Path | None, target: str, addresses: list[str]
) -> dict[str, Any]:
    """The current value of each address on *target*, read through this terminal's connector.

    A connector-host pool for the read alone, closed afterwards; the channels
    are read together. A channel that does not answer is ``None``, and so is
    everything when the read as a whole fails or exceeds
    :data:`VALUES_TIMEOUT_S`: a value not read is shown as not read, never
    guessed. The caller waits :data:`VALUES_TIMEOUT_S` at most: a read still
    going then is cancelled, and its pool closes in the background.
    """
    section = section_of(rendered_config(config_path))
    if not isinstance(section, dict) or not addresses:
        return dict.fromkeys(addresses)
    values: dict[str, Any] = dict.fromkeys(addresses)

    async def read_one(connector: Any, address: str) -> None:
        try:
            reading = await connector.read_channel(address, timeout=VALUE_READ_TIMEOUT_S)
            values[address] = reading.value
        except Exception:  # one channel unread is shown as unread
            logger.debug("Could not read %s for the approve card", address, exc_info=True)

    async def read_all() -> None:
        from osprey_connectors.ipc import ConnectorHostPool

        async with ConnectorHostPool(section, config_file=str(config_path)) as pool:
            connector = await pool.connector(target)
            await asyncio.gather(*(read_one(connector, address) for address in addresses))

    task = asyncio.ensure_future(read_all())
    done, _pending = await asyncio.wait({task}, timeout=VALUES_TIMEOUT_S)
    if task in done and task.exception() is None:
        return values
    if task in done:
        logger.warning("Could not read current values on %s for the approve card", target)
    else:
        # Not awaited: the card is answered now, and the pool's close runs on.
        _closing.add(task)
        task.add_done_callback(_closing.discard)
        task.cancel()
        logger.warning("Current values on %s took over %ss; the card shows none", target,
                       VALUES_TIMEOUT_S)  # fmt: skip
    return dict.fromkeys(addresses)


def _json_value(value: Any) -> Any:
    """*value* as JSON can carry it: a number or a string, else its ``repr``."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return repr(value)


@dataclass
class _Facts:
    """What an approval or a card decides on, read in one worker-thread hop."""

    login: str
    config: Any
    configured: tuple[str, ...]
    ceiling: str
    view_id: str | None
    lock: posture_store.WriteVerdict | None = None
    request: wa.WriteRequest | None = None
    request_problem: str | None = None
    answered: dict[str, str] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _unique(paths: list[Path | None]) -> list[Path]:
    kept: dict[str, Path] = {}
    for path in paths:
        if path is not None:
            kept.setdefault(os.path.normpath(path), path)
    return list(kept.values())


def _request_directories() -> list[Path]:
    """Where a request naming this login is filed: the holders' directory, then this login's own.

    A program run on the host with no ledger bound files its request in its
    owner's grants directory, and keeps its ledger beside the grant.
    """
    own = wa.authorizations_dir()
    return _unique([wa.requests_dir(), None if own is None else own / wa.REQUESTS_DIR_NAME])


def _ledger_directories() -> list[Path]:
    """Where the holders' ledgers are, as this terminal sees them: theirs, then this login's own."""
    return _unique([*wa.self_issued_directories(), wa.authorizations_dir()])


def _read_request(request_id: str) -> tuple[wa.WriteRequest | None, str | None]:
    """The request *request_id*, or why there is none to show."""
    places = [directory / f"{request_id}.json" for directory in _request_directories()]
    if not places:
        return None, REASON_REQUEST_MISSING
    path = next((place for place in places if place.exists()), places[0])
    try:
        return wa.read_request(path), None
    except FileNotFoundError:
        return None, REASON_REQUEST_MISSING
    except Exception:  # every failure on a present request refuses it
        logger.warning("The write request %s cannot be read", request_id, exc_info=True)
        return None, REASON_REQUEST_UNREADABLE


def _request_digest(request: wa.WriteRequest) -> str:
    """The name of what *request* asks for: every field of it.

    A holder can write its request file again under the same id. The card's
    ``view_id`` is the record's and this one, joined by a dot.
    """
    text = json.dumps(request.to_payload(), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _declined_phrase(grant: wa.Grant | None) -> str | None:
    """``Declined by <login>.`` for a declined request's grant; ``None`` for any other."""
    by = approval.declined_by(grant)
    return None if by is None else f"Declined by {by}."


def _own_answer(request_id: str) -> dict[str, str] | None:
    """How this login answered *request_id* already, as a refusal's fields; ``None`` if not.

    A declined request is ``already_answered`` with who declined it; any other
    grant file under its id, readable or not, is ``already_approved``.
    """
    directory = wa.authorizations_dir()
    if directory is None or not (directory / f"{request_id}.json").exists():
        return None
    phrase = _declined_phrase(approval.grant_by_id(directory, request_id))
    if phrase is not None:
        return {"reason": REASON_ALREADY_ANSWERED, "phrase": phrase}
    return {"reason": REASON_ALREADY_APPROVED}


def _configured_targets(config_path: Path | None) -> tuple[str, ...]:
    """The control targets this terminal's render configures; ``()`` when unreadable. BLOCKING."""
    return posture_routes._configured_target_names(section_of(rendered_config(config_path)))


def _facts(config_path: Path | None, request_id: str) -> _Facts:
    """Render, ceiling, locks and the request. BLOCKING."""
    seen = control_view.view_id()  # before everything else a card shows
    login = acting_identity()
    config = rendered_config(config_path)
    section = section_of(config)
    facts = _Facts(
        login=login,
        config=config,
        configured=posture_routes._configured_target_names(section),
        ceiling=login_tier(section, login),
        view_id=seen,
    )
    facts.request, facts.request_problem = _read_request(request_id)
    if facts.request is None:
        return facts
    target = facts.request.target
    if target in facts.configured:
        verdict = posture_store.write_verdict(
            None if section is UNREADABLE else section,
            target,
            owner=login,
            ignore_launch_pin=True,
        )
        if verdict.reason in posture_routes._TURN_ON_LOCKS:
            facts.lock = verdict
    facts.answered = _own_answer(request_id)
    return facts


def _locks(facts: _Facts) -> dict[str, Any] | None:
    """The first lock that refuses an approval by this login, as the envelope's fields."""
    if facts.ceiling in ("never", TIER_UNKNOWN):
        return {"status": 403, "reason": posture_routes.POSTURE_REASON_TIER_CAPS,
                "ceiling": facts.ceiling}  # fmt: skip
    if facts.lock is not None:
        reason = str(facts.lock.reason)
        return {"status": 403, "reason": reason,
                "phrase": refusal_phrase(reason, facts.lock.kind)}  # fmt: skip
    return None


# -- refusing -----------------------------------------------------------------------


def _gesture(login: str, what: str, request_id: str) -> str:
    return f"login={login} {what}={request_id}"


def _refuse(
    session_id: str | None,
    *,
    subject: str,
    gesture: str,
    status_code: int,
    reason: str,
    **fields: Any,
) -> HTTPException:
    """File one refusal line and build the posture-shaped answer."""
    unknown = set(fields) - _ENVELOPE_FIELDS
    if unknown:
        raise TypeError(f"Not an approval refusal field: {sorted(unknown)}")
    from osprey.audit.envelope import DECISION_REFUSED

    posture_routes._record_control_gesture(
        session_id,
        subject=subject,
        decision=DECISION_REFUSED,
        reason=reason,
        detail=f"{gesture} outcome={reason}",
    )
    return HTTPException(status_code=status_code, detail={"reason": reason, **fields})


def _check_ids(session_id: str | None, request_id: str) -> None:
    try:
        posture_routes._require_session_uuid(session_id)
    except HTTPException as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"reason": posture_routes.POSTURE_REASON_INVALID_SESSION},
        ) from exc
    if _ID.fullmatch(request_id) is None:
        raise HTTPException(status_code=400, detail={"reason": REASON_INVALID_ID})


# -- the routes ----------------------------------------------------------------------


def waiting_requests(
    login: str, answered: Iterable[str], *, now_ns: int
) -> tuple[list[wa.WriteRequest], int]:
    """The requests that wait on *login*, and how many request files could not be read.

    Waiting: filed where this terminal reads requests, naming *login* as owner,
    not answered by a grant of this login (one of *answered*, the ids of its
    grants: approved, declined or self-issued) and not expired. Each id once.
    BLOCKING; a directory that cannot be listed counts as one unreadable file.
    """
    seen = set(answered)
    pending: list[wa.WriteRequest] = []
    unreadable = 0
    for directory in _request_directories():
        try:
            requests, broken = wa.list_requests(directory)
        except OSError:
            requests, broken = (), (directory,)
        unreadable += len(broken)
        for request in requests:
            if request.owner != login or request.id in seen or now_ns >= request.expires_at_ns:
                continue
            seen.add(request.id)
            pending.append(request)
    return pending, unreadable


def _listing() -> dict[str, Any]:
    """Pending requests for this login, and this login's grants. BLOCKING."""
    login = acting_identity()
    now = time.time_ns()
    record, _status = control_context.read_record_status()
    own = wa.authorizations_dir()
    if own is not None:
        try:
            wa.prune_grants(own, now_ns=now)
        except Exception:  # a listing that could not prune still lists
            logger.warning("Could not prune the authorizations in %s", own, exc_info=True)
    # This login's own grants, and the holders' self-issued grants naming it,
    # seen read-only: those end by moving the switch off ``allowed``, never by
    # a revoke from here. The ledgers are the holders', in the same view, and
    # a program on the host keeps its ledger beside the grant.
    found, unlisted = wa.listed_grants([] if own is None else [own], wa.self_issued_directories())
    ledgers = _ledger_directories()
    unreadable = len(unlisted)
    grants: list[dict[str, Any]] = []
    for grant, found_in in found:
        if grant.owner != login:
            continue
        standing = wa.grant_standing(grant, record, ledgers, now_ns=now)
        row = approval.grant_summary(grant, used=standing.used, now_ns=now)
        row["in_force"] = standing.in_force
        row["self_issued"] = grant.approver.surface == wa.SELF_ISSUE_SURFACE
        row["revocable"] = found_in == own
        grants.append(row)
    requests, broken = waiting_requests(login, (row["id"] for row in grants), now_ns=now)
    pending = [
        approval.card(request, [], now_ns=now) | {"channels": [
            {"address": address, "min": bound.min, "max": bound.max}
            for address, bound in request.channels.items()
        ]}
        for request in requests
    ]  # fmt: skip
    unreadable += broken
    return {
        "login": login,
        "requests": pending,
        "authorizations": grants,
        "unreadable": unreadable,
        "limits_note": approval.LIMITS_COST_SENTENCE,
    }


@router.get("/api/terminal/write-authorizations")
async def list_write_authorizations():
    """The pending requests that name this login, and this login's authorizations."""
    return await run_in_threadpool(_listing)


@router.get("/api/terminal/write-authorizations/requests/{request_id}")
async def get_write_request(request_id: str, request: Request):
    """One request as the approve card shows it, with current values and the locks."""
    _check_ids(None, request_id)
    config_path = request.app.state.config_path
    facts: _Facts = await run_in_threadpool(_facts, config_path, request_id)
    if facts.request is None:
        status = 404 if facts.request_problem == REASON_REQUEST_MISSING else 422
        raise HTTPException(status_code=status, detail={"reason": facts.request_problem})
    if facts.request.owner != facts.login:
        raise HTTPException(status_code=403, detail={"reason": REASON_OWNER_MISMATCH})
    addresses = list(facts.request.channels)
    current = {
        address: _json_value(value)
        for address, value in (
            await read_current_values(config_path, facts.request.target, addresses)
        ).items()
    }
    checks = await run_in_threadpool(
        approval.check_channels,
        facts.request,
        config=facts.config,
        config_path=config_path,
        current=current,
    )
    body = approval.card(facts.request, checks, current=current)
    body["view_id"] = facts.view_id and f"{facts.view_id}.{_request_digest(facts.request)}"
    refusal = None
    if facts.request.target not in facts.configured:
        refusal = {"reason": posture_routes.POSTURE_REASON_UNKNOWN_TARGET}
    elif (lock := _locks(facts)) is not None:
        refusal = {key: value for key, value in lock.items() if key != "status"}
    elif facts.answered is not None:
        refusal = dict(facts.answered)
    if refusal is not None:
        body["approvable"] = False
        body["refusal"] = refusal
    return body


@router.post("/api/terminal/write-authorizations")
async def approve_write_authorization(body: ApproveRequest, request: Request):
    """Approve one request for this login: the grant is issued into this login's directory.

    The ladder, in order (every non-200 is ``{detail: {reason, ...}}``):

    * **400** ``invalid_session_id``, ``invalid_request_id``, ``unknown_target``.
    * **404** ``request_missing``; **422** ``request_unreadable``.
    * **403** ``owner_mismatch`` — the request names another login.
    * **409** ``request_changed`` with ``phrase`` — the request is not the one
      the card showed: the program wrote it again.
    * **403** ``tier_caps`` with ``ceiling`` — the login's ceiling is
      ``never`` or ``unknown``; ``tier_never`` / ``readonly_run`` with
      ``phrase`` — a lock no gesture lifts.
    * **503** ``limits_unavailable``; **422** ``writes_refused`` /
      ``not_writable`` / ``not_numeric`` / ``outside_limits`` with ``phrase``.
    * **409** ``stopped_since`` with ``phrase`` — the login's record was written
      after the card was read, by a stop or otherwise; **422** ``page_outdated``
      with ``phrase`` — no ``view_id`` at all.
    * **409** ``auth_overlap`` (another program holds a channel of it),
      ``already_approved``, ``already_answered`` with ``phrase`` (declined
      already); **410** ``auth_expired``.
    * **503** ``record_unavailable``, ``not_taken`` (nothing was written).
    * **200** ``{authorization: {...}}``.
    """
    from osprey.audit.envelope import DECISION_ALLOWED

    app = request.app
    session_id = body.session_id
    _check_ids(session_id, body.request_id)
    login = acting_identity()
    gesture = _gesture(login, "request", body.request_id)

    def refuse(status_code: int, reason: str, **fields: Any) -> HTTPException:
        return _refuse(
            session_id,
            subject=AUDIT_SUBJECT_APPROVE,
            gesture=gesture,
            status_code=status_code,
            reason=reason,
            **fields,
        )

    config_path = app.state.config_path
    facts: _Facts = await run_in_threadpool(_facts, config_path, body.request_id)
    if facts.request is None:
        missing = facts.request_problem == REASON_REQUEST_MISSING
        raise refuse(404 if missing else 422, str(facts.request_problem))
    wanted = facts.request
    if wanted.owner != login:
        raise refuse(403, REASON_OWNER_MISMATCH)
    record_seen, _, request_seen = (body.view_id or "").partition(".")
    if body.view_id is not None and request_seen != _request_digest(wanted):
        raise refuse(409, REASON_REQUEST_CHANGED, phrase=REQUEST_CHANGED_PHRASE)
    # Judged on the one parsed request the grant is then issued from, so
    # nothing the holder writes after this read reaches the grant.
    if wanted.target not in facts.configured:
        raise refuse(400, posture_routes.POSTURE_REASON_UNKNOWN_TARGET)
    lock = _locks(facts)
    if lock is not None:
        status = lock.pop("status")
        reason = lock.pop("reason")
        raise refuse(status, reason, **lock)
    current = await read_current_values(config_path, wanted.target, list(wanted.channels))
    checks = await run_in_threadpool(
        approval.check_channels,
        wanted,
        config=facts.config,
        config_path=config_path,
        current=current,
    )
    problem = approval.refusal(checks)
    if problem is not None:
        status = 503 if problem.reason == approval.LIMITS_UNAVAILABLE else 422
        raise refuse(status, problem.reason, phrase=problem.detail)

    try:
        grant = await run_in_threadpool(
            lambda: approval.approve_on_view(wanted, seen=record_seen or None, surface="chip")
        )
    except approval.ViewOutdated as exc:
        if exc.withdrawn:
            posture_routes._push_control_context(app)
            raise refuse(409, REASON_STOPPED_SINCE, phrase=APPROVAL_WITHDRAWN_PHRASE) from exc
        if "view_id" not in body.model_fields_set:
            raise refuse(
                422,
                posture_routes.REASON_PAGE_OUTDATED,
                phrase=posture_routes.PAGE_OUTDATED_PHRASE,
            ) from exc
        raise refuse(409, REASON_STOPPED_SINCE, phrase=CARD_OUTDATED_PHRASE) from exc
    except wa.AuthorizationRefused as exc:
        status = {"auth_overlap": 409, "auth_expired": 410}.get(exc.reason, 503)
        phrase = refusal_phrase(exc.reason)
        raise refuse(
            status, exc.reason, phrase=f"{phrase} {exc.detail}" if exc.detail else phrase
        ) from exc
    except FileExistsError as exc:
        answered = await run_in_threadpool(_own_answer, body.request_id)
        fields = answered or {"reason": REASON_ALREADY_APPROVED}
        raise refuse(409, **fields) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("The approval %s was not taken", gesture, exc_info=True)
        raise refuse(503, REASON_NOT_TAKEN) from exc

    posture_routes._push_control_context(app)
    posture_routes._record_control_gesture(
        session_id,
        subject=AUDIT_SUBJECT_APPROVE,
        decision=DECISION_ALLOWED,
        reason="authorization_issued",
        detail=(
            f"{gesture} outcome=authorization_issued holder={grant.holder} "
            f"target={grant.target} steps={grant.steps} channels={','.join(grant.channels)}"
        ),
    )
    logger.info("Write authorization %s approved by %s for %s", grant.id, login, grant.holder)
    summary = approval.grant_summary(grant)
    summary["in_force"] = True
    return {"authorization": summary}


def _revoke(authorization: str, login: str) -> tuple[bool, wa.Grant | None]:
    """Whether *authorization* was marked revoked now, and when not, its grant as it stands."""
    directory = wa.authorizations_dir()
    if directory is None:
        raise RuntimeError("No authorizations directory is reachable")
    if wa.revoke_grants(by=login, directory=directory, ids=[authorization]):
        return True, None
    return False, approval.grant_by_id(directory, authorization)


@router.post("/api/terminal/write-authorizations/{authorization}/revoke")
async def revoke_write_authorization(authorization: str, body: RevokeRequest, request: Request):
    """Mark one of this login's authorizations revoked: the holder's next write refuses.

    **200** ``{id, revoked}`` (``revoked`` false when it was already stopped or
    is not this login's; for a declined request, with ``reason``
    ``already_answered`` and ``phrase`` ``Declined by <login>.``); **400** for
    a malformed id; **503** ``not_taken``. A stop is never refused for tier,
    lock or a run in flight.
    """
    from osprey.audit.envelope import DECISION_ALLOWED

    session_id = body.session_id
    _check_ids(session_id, authorization)
    login = acting_identity()
    gesture = _gesture(login, "authorization", authorization)
    try:
        revoked, standing = await run_in_threadpool(_revoke, authorization, login)
    except (OSError, RuntimeError) as exc:
        logger.warning("The revocation %s was not taken", gesture, exc_info=True)
        raise _refuse(
            session_id,
            subject=AUDIT_SUBJECT_REVOKE,
            gesture=gesture,
            status_code=503,
            reason=REASON_NOT_TAKEN,
            phrase=posture_routes.STOP_NOT_TAKEN_PHRASE,
        ) from exc
    declined = None if revoked else _declined_phrase(standing)
    if revoked:
        outcome = "authorization_revoked"
    elif declined is not None:
        outcome = REASON_ALREADY_ANSWERED
    else:
        outcome = REASON_GRANT_MISSING
    posture_routes._push_control_context(request.app)
    posture_routes._record_control_gesture(
        session_id,
        subject=AUDIT_SUBJECT_REVOKE,
        decision=DECISION_ALLOWED,
        reason=outcome,
        detail=f"{gesture} outcome={outcome}",
    )
    answer: dict[str, Any] = {"id": authorization, "revoked": revoked}
    if declined is not None:
        answer |= {"reason": REASON_ALREADY_ANSWERED, "phrase": declined}
    return answer


@router.post("/api/terminal/write-authorizations/requests/{request_id}/decline")
async def decline_write_request(request_id: str, body: DeclineRequest, request: Request):
    """Refuse one request that names this login: it leaves the list and its holder stops waiting.

    The grant the holder waits for is written already revoked
    (:func:`osprey_connectors.write_authorization.decline_request`); the
    holder's next poll answers ``auth_revoked``. Every non-200 is
    ``{detail: {reason, phrase?}}``:

    * **400** ``invalid_session_id``, ``invalid_request_id``, ``unknown_target``
      (the request names a machine this deployment does not configure).
    * **404** ``request_missing``; **422** ``request_unreadable``.
    * **403** ``owner_mismatch`` — the request names another login.
    * **409** ``already_answered`` — approved or declined already.
    * **410** ``auth_expired``; **503** ``record_unavailable``, ``not_taken``
      (nothing was written).
    * **200** ``{id, declined: true}``.

    Never refused for tier, a lock or the limits database: a decline allows nothing.
    """
    from osprey.audit.envelope import DECISION_ALLOWED

    session_id = body.session_id
    _check_ids(session_id, request_id)
    login = acting_identity()
    gesture = _gesture(login, "request", request_id)

    def refuse(status_code: int, reason: str, **fields: Any) -> HTTPException:
        return _refuse(
            session_id,
            subject=AUDIT_SUBJECT_DECLINE,
            gesture=gesture,
            status_code=status_code,
            reason=reason,
            **fields,
        )

    wanted, problem = await run_in_threadpool(_read_request, request_id)
    if wanted is None:
        raise refuse(404 if problem == REASON_REQUEST_MISSING else 422, str(problem))
    if wanted.owner != login:
        raise refuse(403, REASON_OWNER_MISMATCH)
    configured = await run_in_threadpool(_configured_targets, request.app.state.config_path)
    if wanted.target not in configured:
        raise refuse(400, posture_routes.POSTURE_REASON_UNKNOWN_TARGET)
    try:
        await run_in_threadpool(lambda: wa.decline_request(wanted, surface="chip"))
    except wa.AuthorizationRefused as exc:
        status = {"auth_expired": 410, "owner_foreign": 403}.get(exc.reason, 503)
        phrase = refusal_phrase(exc.reason)
        raise refuse(
            status, exc.reason, phrase=f"{phrase} {exc.detail}" if exc.detail else phrase
        ) from exc
    except FileExistsError as exc:
        raise refuse(409, REASON_ALREADY_ANSWERED) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("The decline %s was not taken", gesture, exc_info=True)
        raise refuse(503, REASON_NOT_TAKEN) from exc

    posture_routes._push_control_context(request.app)
    posture_routes._record_control_gesture(
        session_id,
        subject=AUDIT_SUBJECT_DECLINE,
        decision=DECISION_ALLOWED,
        reason="request_declined",
        detail=f"{gesture} outcome=request_declined holder={wanted.holder} target={wanted.target}",
    )
    logger.info("Write request %s declined by %s for %s", request_id, login, wanted.holder)
    return {"id": request_id, "declined": True}
