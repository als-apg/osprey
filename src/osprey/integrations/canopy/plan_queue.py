"""A screen's press that queues a plan: who may, on which lane, and the record of it.

The viewer sends one request per press, ``{plan, args, origin, binding,
confirmed?}``, to the terminal that hosts it. The press queues: it puts one
item into the plan queue of the lane that serves the control target the
terminal is on. It starts no queue and writes to no control system. Each write
the plan later makes is judged where every write of a plan is, by the
connector, for the item's owner, at the moment of the write.

The press itself is held to the rule of a write of the same screen
(:func:`osprey.runtime.session.judge_action`): the binding the screen was
opened on must still stand, the write state of the target must allow writes,
and at ``asked`` the press must carry a person's confirmation. A press that
passes is recorded before it leaves the terminal, and its outcome after.

Imports nothing from CANOPY, so the terminal reads it without the viewer
installed.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from osprey.apps.sdk import bridges_for_target
from osprey.bluesky_bridge_connection import resolve_launch_token
from osprey.integrations.canopy import AUDIT_SURFACE
from osprey.runtime.session import SessionKeys, judge_action
from osprey.runtime.session_outcomes import (
    ABSENT,
    DECISION_ALLOWED,
    DECISION_REFUSED,
    REASON_APPROVAL_MISSING,
    REASON_AUDIT_UNAVAILABLE,
    REASON_CONTEXT_UNAVAILABLE,
    REASON_RECORD_UNAVAILABLE,
    REASON_SWITCHING,
    SESSIONS_TOKEN_CHARS,
    identifier_token,
    origin_token,
)

__all__ = [
    "DECISION_ALLOWED",
    "MAX_PLAN_NAME_CHARS",
    "REASON_BAD_REQUEST",
    "REASON_BRIDGE_UNREACHABLE",
    "REASON_NO_LANE",
    "REASON_PLAN_QUEUED",
    "REASON_PLAN_QUEUE_ATTEMPT",
    "SUBJECT",
    "Admitted",
    "Press",
    "PressRefused",
    "admit",
    "attempt_record",
    "file_record",
    "parse_press",
    "refused_record",
    "serving_lane",
]

logger = logging.getLogger("osprey.integrations.canopy.plan_queue")

#: The audit ``subject`` of every record a press files.
SUBJECT = "canopy_plan_queue"

#: The record filed before an admitted press leaves the terminal.
REASON_PLAN_QUEUE_ATTEMPT = "plan_queue_attempt"

#: The record filed once the lane's bridge has queued the plan.
REASON_PLAN_QUEUED = "plan_queued"

#: The request is not a press: a missing or mistyped field.
REASON_BAD_REQUEST = "bad_request"

#: No single plan lane serves the control target the terminal is on.
REASON_NO_LANE = "no_plan_lane"

#: The lane's bridge did not answer, so whether the plan was queued is not known.
REASON_BRIDGE_UNREACHABLE = "bluesky_bridge_unreachable"

#: The longest plan name a press may carry.
MAX_PLAN_NAME_CHARS = 256

_FIELDS = frozenset({"plan", "args", "origin", "binding", "confirmed"})


class PressRefused(Exception):
    """A press that queued nothing.

    Attributes:
        status: The HTTP status the refusal is answered with.
        reason: The machine-readable reason, also the audit record's.
        detail: One sentence for the person who pressed.
    """

    def __init__(self, status: int, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class Press:
    """One press, as the viewer sent it.

    Attributes:
        plan: The plan's name.
        args: The plan's arguments.
        origin: The screen's ``{screen, rev}``, for the record.
        binding: The ``<target>@<generation>`` the screen was opened on.
        confirmed: Whether a person confirmed this very press.
    """

    plan: str
    args: dict[str, Any]
    origin: Mapping[str, Any] | None
    binding: str
    confirmed: bool


@dataclass(frozen=True)
class Admitted:
    """A press that may leave the terminal.

    Attributes:
        target: The control target the press is for.
        lane: The plan lane serving it.
        bridge_url: That lane's bridge.
        launch_token: That lane's launch token, or ``None`` when the terminal
            holds none; the bridge then accepts the press only into a queue
            that waits for a start.
        position: The write state's position the press was judged under.
    """

    target: str
    lane: str
    bridge_url: str
    launch_token: str | None
    position: str | None


def parse_press(body: object) -> Press:
    """The press *body* states.

    Raises:
        PressRefused: *body* is not a press. ``confirmed`` counts only as the
            boolean ``true``; a field this host does not know is refused, so a
            misspelt one never passes as a press without it.
    """

    def bad(sentence: str) -> PressRefused:
        return PressRefused(422, REASON_BAD_REQUEST, sentence)

    if not isinstance(body, dict) or not set(body) <= _FIELDS:
        raise bad("A plan press names its plan, arguments, screen and binding, and nothing else.")
    plan = body.get("plan")
    if not isinstance(plan, str) or not 0 < len(plan) <= MAX_PLAN_NAME_CHARS:
        raise bad("A plan press names its plan.")
    args = body.get("args", {})
    if not isinstance(args, dict):
        raise bad("A plan press states its arguments by name.")
    origin = body.get("origin")
    if origin is not None and not isinstance(origin, dict):
        raise bad("A plan press names its screen as an object.")
    binding = body.get("binding")
    if not isinstance(binding, str) or not binding:
        raise bad("A plan press names the control target its screen was opened on.")
    confirmed = body.get("confirmed", False)
    if not isinstance(confirmed, bool):
        raise bad("A plan press is confirmed with true or false.")
    return Press(plan=plan, args=args, origin=origin, binding=binding, confirmed=confirmed)


def serving_lane(target: str) -> tuple[str, str] | None:
    """The one plan lane serving *target* as ``(lane, bridge URL)``, or ``None``.

    ``None`` when no lane serves it and when more than one does: a press never
    chooses between two queues. Never raises.
    """
    try:
        bridges = bridges_for_target(target)
    except Exception:
        logger.warning("The plan lanes for %s could not be read", target, exc_info=True)
        return None
    if len(bridges) != 1:
        return None
    ((lane, url),) = bridges.items()
    return lane, url


def admit(press: Press, session_keys: SessionKeys) -> Admitted:
    """Judge *press* by the rule of a write, and name the lane it goes to.

    Args:
        press: The press.
        session_keys: Names the sessions this terminal runs, whose hold a
            press is under.

    Raises:
        PressRefused: Nothing may be queued; the sentence says why.
    """
    judgement = judge_action(press.binding, confirmed=press.confirmed, session_keys=session_keys)
    refusal = judgement.refusal
    if refusal is not None:
        reason = str(refusal.reason)
        if reason == REASON_CONTEXT_UNAVAILABLE:
            raise PressRefused(
                503, reason, "This terminal has no control target record, so nothing was queued."
            )
        if judgement.verdict is None:
            raise PressRefused(
                409,
                reason,
                "The control target changed since this screen was opened, so nothing was "
                "queued. Open the screen again.",
            )
        if reason == REASON_APPROVAL_MISSING:
            raise PressRefused(
                409, reason, "Queueing this plan needs your confirmation; nothing was queued."
            )
        if reason == REASON_RECORD_UNAVAILABLE:
            status = 503
        elif reason == REASON_SWITCHING:
            status = 409
        else:
            status = 403
        raise PressRefused(status, reason, f"Nothing was queued. {refusal.message}")

    target = str(judgement.target)
    lane = serving_lane(target)
    if lane is None:
        raise PressRefused(
            409,
            REASON_NO_LANE,
            "No plan queue serves the control target this terminal is on, so nothing was queued.",
        )
    try:
        token = resolve_launch_token(lane[0])
    except Exception:
        logger.warning("The launch token of lane %s could not be read", lane[0], exc_info=True)
        token = None
    verdict = judgement.verdict
    return Admitted(
        target=target,
        lane=lane[0],
        bridge_url=lane[1],
        launch_token=token,
        position=verdict.position if verdict is not None else None,
    )


def file_record(
    decision: str,
    reason: str,
    press: Press,
    *,
    owner: str | None,
    sessions: Sequence[str] = (),
    lane: str | None = None,
    position: str | None = None,
    run_id: str | None = None,
) -> bool:
    """File one audit record of *press*. ``True`` when it was stored. Never raises.

    The detail is ``plan= screen= rev= lane= position= confirmed= sessions=
    run=``, every token an identifier. The plan's arguments are not in it: the
    queued item carries them.
    """
    try:
        from osprey.audit import posture
        from osprey.audit.writer import record

        detail = " ".join(
            (
                f"plan={identifier_token(press.plan)}",
                f"screen={origin_token(press.origin, 'screen')}",
                f"rev={origin_token(press.origin, 'rev')}",
                f"lane={identifier_token(lane or ABSENT)}",
                f"position={identifier_token(position or ABSENT)}",
                f"confirmed={'yes' if press.confirmed else 'no'}",
                f"sessions={identifier_token(','.join(sessions) or ABSENT, SESSIONS_TOKEN_CHARS)}",
                f"run={identifier_token(run_id or ABSENT)}",
            )
        )
        stored = record(
            surface=AUDIT_SURFACE,
            posture=posture.posture(),
            posture_source=posture.posture_source(),
            session=None,
            subject=SUBJECT,
            decision=decision,
            reason=reason,
            on_behalf_of=owner,
            detail=detail,
        )
    except Exception:
        logger.warning("Could not record a plan press for audit", exc_info=True)
        return False
    return stored is not None


def refused_record(refusal: PressRefused, press: Press, **facts: Any) -> None:
    """File the record of a press that queued nothing."""
    file_record(DECISION_REFUSED, refusal.reason, press, **facts)


def attempt_record(press: Press, **facts: Any) -> None:
    """File the record of a press about to leave the terminal.

    Raises:
        PressRefused: The record could not be stored. A press that cannot be
            recorded is not sent, as a write that cannot be recorded is not made.
    """
    if not file_record(DECISION_ALLOWED, REASON_PLAN_QUEUE_ATTEMPT, press, **facts):
        raise PressRefused(
            503,
            REASON_AUDIT_UNAVAILABLE,
            "The audit ledger is unavailable, so nothing was queued.",
        )
