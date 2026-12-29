"""The safety-switch routes: which safety features run, and the admin's off.

``GET /api/safety-switches`` lists this process's switchable features
(:mod:`osprey.interfaces.web_terminal.safety_switches`) for any operator, so a
person whose watchdog an admin turned off can see that it is off and who did it,
plus ``can_change`` for whether this terminal may move them.

``POST /api/safety-switches/{name}`` moves one, and only on the admin tier. The
admin tier is the login ``web.config_panel.enabled`` marks; the handler calls
the admin gate (:mod:`osprey.interfaces.web_terminal.routes.admin_gate`) first,
as the audit route does, so there is one switch and one wording. Neither route
is in ``PANEL_TIER_ROUTES``, and the mover refuses a request admitted on the
panel token besides, so an agent can never turn off what watches it.

A move is ``{state, reason?, hours?}``: no reason is needed, and an off with no
``hours`` stays off until it is turned back on. It is validated once, by the
store's own validator, before any backend sees it. A terminal whose switches
live in the live-switches service hands the move to that service through the
door-service relay; nothing here changes until the service has saved, and the
registry then re-reads the record. A bare launch moves its memory store.

Each move files one audit line: the service files it for every move it
answered, the terminal for everything else (refusals before the backend, a
service that did not answer, every memory-store move, with reason and end
time). A move that changed something broadcasts a ``safety_switch`` frame so
open tabs re-read the list. The terminal's line stands in for the audit
middleware's, so it carries what the middleware's would: the forwarded account
and role beside the mover.
The mover is the owner the gate minted from the credential it matched, which is
what the watchdog's answer route names too; the process identity only without one.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from osprey.interfaces.common_middleware import (
    HTTP_MUTATION_POSTURE,
    HTTP_MUTATION_SURFACE,
    OWNER_STATE_KEY,
    PANEL_ADMISSION_STATE_KEY,
    forwarded_identity,
)
from osprey.interfaces.live_switches import SERVICE_NAME, SWITCHES_ROUTE
from osprey.interfaces.live_switches.store import Move, Refused, parse_move, saved_detail
from osprey.interfaces.web_terminal.door_service import (
    NoService,
    PanelTokenRefused,
    Unreachable,
    call_door_service,
)
from osprey.interfaces.web_terminal.routes.admin_gate import _require_config_panel
from osprey.interfaces.web_terminal.safety_switches import (
    SAFETY_SWITCH_FRAME,
    SafetySwitches,
    switches_of,
)
from osprey.interfaces.web_terminal.settings_page.payload import live_switch_words
from osprey_connectors.identity import acting_identity

logger = logging.getLogger(__name__)

router = APIRouter()

#: Audit subject for an attempt to move a safety switch.
AUDIT_SUBJECT_SAFETY_SWITCH = "safety_switch_set"

#: The refusal for a request admitted on the panel token: an agent never moves a switch.
AGENT_REFUSAL = "the panel token may not move a safety switch"


class SwitchMove(BaseModel):
    """Body of ``POST /api/safety-switches/{name}``.

    Every field is taken as sent and judged by
    :func:`~osprey.interfaces.live_switches.store.parse_move`, the one validator
    the service applies too, so a bad move answers the same sentence either way.
    """

    state: Any = Field(default=None, description="'on' or 'off'.")
    reason: Any = Field(default=None, description="Why, optional.")
    hours: Any = Field(
        default=None,
        description="For an off: hours until it comes back on by itself; absent = until turned on.",
    )


def _mover(request: Request) -> str:
    """Who is moving the switch: the gate-minted owner, else this process's identity."""
    owner = getattr(request.state, OWNER_STATE_KEY, None)
    return owner if isinstance(owner, str) and owner else acting_identity()


def _record(request: Request, decision: str, reason: str, detail: str) -> None:
    """File the move's audit line and claim the decision. Never raises."""
    try:
        forwarded = forwarded_identity(request.headers)
        account = forwarded.account if forwarded.account is not None else forwarded.subject
        if account is not None:
            detail = f"{detail} account={account}"
        from osprey.audit.dedup import record_and_mark
        from osprey.audit.envelope import POSTURE_SOURCE_APP

        record_and_mark(
            decision=decision,
            reason=reason,
            surface=HTTP_MUTATION_SURFACE,
            posture=HTTP_MUTATION_POSTURE,
            posture_source=POSTURE_SOURCE_APP,
            session=None,
            subject=AUDIT_SUBJECT_SAFETY_SWITCH,
            detail=detail,
            role=forwarded.role,
        )
    except Exception:  # the audit trail degrades; the move does not
        logger.warning("Could not record a safety-switch move for audit", exc_info=True)


@router.get("/api/safety-switches")
async def get_switches(request: Request) -> dict[str, Any]:
    """This process's switchable safety features and whether this tier may move them.

    ``copy`` carries the banner words a switch held off is told in, so the
    chat's notice and the Settings banner say it in the same words.
    """
    switches = switches_of(request.app)
    return {
        "switches": switches.snapshot() if switches is not None else [],
        "can_change": bool(getattr(request.app.state, "config_panel_enabled", False)),
        "copy": dict(live_switch_words()["banner"]),
    }


def _broadcast(request: Request, name: str, on: bool) -> None:
    broadcaster = getattr(request.app.state, "broadcaster", None)
    if broadcaster is None:
        return
    try:
        broadcaster.broadcast({"type": SAFETY_SWITCH_FRAME, "name": name, "on": on})
    except Exception:  # a missed notice costs a re-read, not the move
        logger.warning("Could not push the safety-switch frame", exc_info=True)


def _move_in_memory(
    request: Request, switches: SafetySwitches, move: Move, login: str, gesture: str
) -> bool:
    """Apply *move* to the memory store and file its audit line; whether it changed."""
    from osprey.audit.envelope import DECISION_ALLOWED

    until = move.until(time.time())
    changed = switches.set(
        move.name, on=move.state == "on", by=login, reason=move.reason, until=until
    )
    _record(
        request,
        DECISION_ALLOWED,
        "switch_set",
        saved_detail(gesture, changed=changed, until=until, reason=move.reason),
    )
    return changed


async def _move_through_service(
    request: Request, switches: SafetySwitches, move: Move, gesture: str
) -> bool:
    """Hand *move* to the live-switches service; whether it changed.

    The service validates, saves and audits the move itself, so an answer it
    gave files no second line here; only a call that never got an answer is
    this terminal's to record. The registry re-reads the record once the
    service has saved it, and not before.
    """
    from osprey.audit.dedup import mark_recorded
    from osprey.audit.envelope import DECISION_ALLOWED, DECISION_REFUSED

    payload: dict[str, Any] = {"state": move.state, "reason": move.reason}
    if move.hours is not None:
        payload["hours"] = move.hours
    try:
        answer = await call_door_service(
            request, SERVICE_NAME, "POST", f"{SWITCHES_ROUTE}/{move.name}", payload
        )
    except PanelTokenRefused:
        _record(request, DECISION_REFUSED, "panel_token", f"{gesture} outcome=panel_token")
        raise HTTPException(status_code=403, detail=AGENT_REFUSAL) from None
    except (NoService, Unreachable) as exc:
        if isinstance(exc, Unreachable) and exc.reached:
            # The move may have arrived; show whatever the service saved.
            switches.refresh()
        _record(request, DECISION_REFUSED, "unreachable", f"{gesture} outcome=unreachable")
        raise HTTPException(
            status_code=503, detail=live_switch_words()["refused"]["unreachable"]
        ) from None
    if 200 <= answer.status < 300 and isinstance(answer.body, Mapping):
        mark_recorded(DECISION_ALLOWED, "switch_set")
        switches.refresh()
        return bool(answer.body.get("changed"))
    detail = answer.detail
    if not isinstance(detail, str) or not detail:
        _record(request, DECISION_REFUSED, "unreachable", f"{gesture} outcome=unreachable")
        raise HTTPException(status_code=503, detail=live_switch_words()["refused"]["unreachable"])
    mark_recorded(DECISION_REFUSED, "service_refused")
    raise HTTPException(status_code=answer.status, detail=detail)


@router.post("/api/safety-switches/{name}")
async def set_switch(name: str, body: SwitchMove, request: Request) -> dict[str, Any]:
    """Turn one safety feature off, or back to the profile's on. Admin tier only.

    403 off the admin tier and for a request admitted on the panel token, 404
    for a feature this process does not run, 422 for a move
    :func:`~osprey.interfaces.live_switches.store.parse_move` refuses, all
    before any backend is touched. Then the move goes to the backend: the
    live-switches service (its refusal relayed with its own sentence, 503 when
    it does not answer) or the memory store. 200 ``{name, on, changed}``
    otherwise. Async and inline throughout, so the audit marker is set on the
    task the audit middleware awaits.
    """
    from osprey.audit.envelope import DECISION_REFUSED

    login = _mover(request)
    gesture = f"switch={name} by={login}"
    try:
        _require_config_panel(request)
    except HTTPException:
        _record(request, DECISION_REFUSED, "not_admin_tier", f"{gesture} outcome=not_admin_tier")
        raise
    if getattr(request.state, PANEL_ADMISSION_STATE_KEY, False) is True:
        _record(request, DECISION_REFUSED, "panel_token", f"{gesture} outcome=panel_token")
        raise HTTPException(status_code=403, detail=AGENT_REFUSAL)
    switches = switches_of(request.app)
    if switches is None or name not in switches:
        _record(request, DECISION_REFUSED, "unknown_switch", f"{gesture} outcome=unknown_switch")
        raise HTTPException(status_code=404, detail="unknown_switch")
    try:
        move = parse_move(body.model_dump(exclude_unset=True), name)
    except Refused as exc:
        outcome = "unknown_switch" if exc.status == 404 else "invalid_move"
        _record(request, DECISION_REFUSED, outcome, f"{gesture} outcome={outcome}")
        raise HTTPException(status_code=exc.status, detail=exc.detail) from None
    gesture = f"switch={name} state={move.state} by={login}"
    if switches.in_memory:
        changed = _move_in_memory(request, switches, move, login, gesture)
    else:
        changed = await _move_through_service(request, switches, move, gesture)
    on = move.state == "on"
    if changed:
        logger.warning("Safety feature %r turned %s by %s", name, move.state, login)
        _broadcast(request, name, on)
    return {"name": name, "on": on, "changed": changed}
