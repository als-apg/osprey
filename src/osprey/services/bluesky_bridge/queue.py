"""The bridge's queue surface: REST + SSE over the queueserver-backed queue.

Transport shape mirrors `draft.py`: an `APIRouter` of REST routes plus a
`GET /queue/events` SSE stream with
hello/heartbeat/disconnect-on-overflow semantics. Unlike the draft, the state
itself lives in the RE manager (and the Redis it persists to) — this module
owns NO queue state beyond `_last_summary`, the summary of the last frame the
SSE poller sent, which it diffs against, and `_devices_allowed_cache`, the
add-time pre-check's device-name set keyed on the manager's own
`devices_allowed_uid`. Everything the routes report is fetched through the stateless
:class:`~.queue_backend.QueueBackend` at request time.

**Arming policy.** Nothing here moves hardware directly, but two
operations arm hardware motion and are gated on the launch token
(`security.verify_launch_token`):

- ``POST /queue/start`` — always token-gated; the arming action. It switches
  the manager's autostart mode ON (the queue drains what it holds and whatever
  arrives, until a halt disarms it) and kicks a ``queue_start`` for anything
  already waiting. The bridge applies the deployment's configured posture
  (``bluesky.queue_autostart``) at startup, so a deployment whose queue is
  meant to be running by default comes up armed, unless the queue holds plans
  or the manager kept running: a restart never starts a queued plan. A caller
  may additionally bind the start to the queue it approved by sending that
  queue's ``expected_plan_queue_uid``; a queue that has moved since earns a 409
  instead of an arm (`_refuse_queue_changed`).
- ``POST /queue/items`` while the manager is running, starting, or armed
  (`_requires_arming` — autostart is read off the manager, never assumed) —
  an item added to an armed queue will execute without any further human
  action, so it needs the same token. Enqueuing onto a *stopped* queue is
  ungated: the item just sits there until an armed start.
- ``POST /queue/stop`` with ``cancel: true`` — withdrawing a pending stop
  reverses a human's halt and lets the queue keep draining, so it carries the
  same token; the plain stop half stays ungated (halting is always allowed).

``POST /queue/abort`` — the emergency halt for a plan ALREADY moving hardware
— is ungated on the same principle as the plain stop, and more strictly: it
declares no token header at all, so there is nothing here for a later edit to
gate by accident. A halt that can be refused for a policy reason is a halt with
a failure mode. It is also deliberately not capability-gated: a deployment that
somehow has a plan running is a deployment that must be able to stop it,
whatever its capability record says.

The gate is race-free by construction, twice over. First, ``_arming_lock``
serializes the enqueue critical section {status-check + add + re-check}, the
start critical section {uid compare + idle-check + interruption-gate +
session-gate + start}, the startup's {empty-check + arm}, and each of the
routes that move, remove or clear items, so a bridge-side start can never land
between an unarmed caller's status check and its add, and no mutation can land
inside a start's critical section (environment open runs before the lock — it
starts nothing and can take tens of seconds).
Second — defense in depth against anything that starts the queue outside this
process — an unarmed add re-checks the manager state *after* the add with
``status(reload=True)`` (the client caches status for ~0.5 s; a stale read
here would be a safety bug, not a cosmetic one) and, if the manager
transitioned, removes the just-added item and refuses (403/503, no item).

**Enqueue-from-pinned-draft.** ``POST /queue/items`` is the successor of the
direct launch-from-draft flow and keeps its guarantees unchanged: the body
pins a ``draft_revision``; `draft.check_launchable` snapshots and RESERVES
that revision once per process lifetime (concurrent duplicates 409); the
validation gate (`validation._validate_launchable_request` — session plans
need a current passing record) runs before anything reaches the manager; any
failure releases the reservation so the revision stays enqueueable; success
consumes it via `draft.record_and_broadcast_launch`. An add the manager does
not answer is not yet a failure: the queue is read for the item's run id, and
the add counts when the item is there. When the queue cannot be read either,
the reservation is kept, because the item may be queued. The enqueue reads the
plan registry once, and every step that judges the plan judges that one
reading. The draft's arguments are resolved against the plan's own model
(`plan_fields.resolve_plan_args`) into the complete set, defaults included:
that set is what the device check judges, what the item carries, what its
identity stamp records and what the worker validates, so a set the bridge
queued leaves the worker no default to fill. The OSPREY run id is
threaded through the item's metadata (`queue_backend.RUN_ID_META_KEY`) so
start documents, live rows, and Tiled results all key back to it. One check is
new rather than inherited: a plan whose role-typed channel parameters name
something the worker's namespace lacks is refused at add time
(`_check_devices_exist`), because that mistake would otherwise only surface as
a failed run. Session-plan validation holds the channels its sample arguments
name to the same check (`_check_channel_names_built`), so a validated plan run
with those arguments is never refused for a missing device.

A deployment whose capability record says it cannot execute (mock connector,
unreadable config, no manager) refuses enqueue outright — a browse-only
deployment must never hold queue items it can never run.

**Who a write is for.** ``X-Osprey-Owner`` names the person a request is made
for, read through `owner_from_header` and never from a body field. The add
stamps it onto the item, so the plan runs under that person's tier and switch. The
three routes that take work off the queue — the single removal, the clear and
the abort — record it instead, in `queue_removals.py`, and `GET
/queue/removals` serves that log: the manager keeps no record of a removal at
all, so without this a withdrawn row simply stops existing. Recording happens
only after the manager has acted, and can never fail the write. The header
gates nothing anywhere: attribution is not authorization, and no route here
does more, less, or anything different because a request named somebody.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import uuid
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Any, NoReturn, cast

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from osprey.utils.call_attribution import (
    CONVERSATION_HEADER,
    TOOL_USE_HEADER,
    attribution_from_headers,
)
from osprey.utils.owner_header import OWNER_HEADER, owner_from_header

from . import document_plane, draft, runs
from .history_removals import removed_runs
from .plan_fields import (
    MOVABLE_ROLE,
    READABLE_ROLE,
    TRIGGERED_ROLE,
    collect_channels,
    resolve_plan_args,
)
from .plan_types import PlanSpec
from .queue_backend import (
    PLAN_META_KEY,
    REASON_CONFIRMATION_REQUIRED,
    REASON_DRAFT_REVISION_ALREADY_LAUNCHED,
    REASON_ENQUEUE_OUTCOME_UNKNOWN,
    REASON_INTERRUPTED_ITEM_IN_QUEUE,
    REASON_INVALID_ITEM,
    REASON_MANAGER_NOT_IDLE,
    REASON_PLAN_REGISTRY_UNREADABLE,
    REASON_QUEUE_CHANGED_SINCE_APPROVAL,
    REASON_QUEUE_CHANGED_WHILE_READ,
    REASON_UNKNOWN_DEVICE,
    REFUSAL_REASONS,
    ExecutionUnavailableError,
    QueueBackend,
    QueueBackendError,
    QueueRequestRejectedError,
    QueueUnavailableError,
    is_queue_active,
    run_id_of,
    split_owner,
)
from .queue_removals import ACTION_ABORT, ACTION_CLEAR, ACTION_REMOVE, removal_log
from .refusals import refusal
from .security import verify_launch_token
from .session_upload import (
    SessionPlanNotReadyError,
    check_session_plan_ready,
    check_session_plans_ready,
)
from .validation import _validate_launchable_request
from .write_grant import awaiting_approval

if TYPE_CHECKING:
    from .plan_loader import FacilityPlans

logger = logging.getLogger("osprey.services.bluesky_bridge.queue")

router = APIRouter()

# Same SSE plumbing constants as `draft.py` (see that module for rationale).
_QUEUE_MAXSIZE = 64
_HEARTBEAT_INTERVAL_S = 15.0
_DISCONNECT = object()

# How often the SSE poller re-reads manager status while subscribers exist.
# 1 s matches the panel freshness target: a queue change is visible in ≤ 1 s.
_POLL_INTERVAL_S = 1.0

# The status-document keys the SSE poller diffs on and every route reports.
# Any queue mutation moves `plan_queue_uid`, any history append moves
# `plan_history_uid`, and state transitions move `manager_state` /
# `running_item_uid` — so a summary-equality check is a complete change
# detector without ever caching the item list itself.
_SUMMARY_KEYS = (
    "manager_state",
    "worker_environment_exists",
    "items_in_queue",
    "items_in_history",
    "running_item_uid",
    "plan_queue_uid",
    "plan_history_uid",
    "queue_stop_pending",
    # Observed, never assumed: the bridge keeps autostart disabled, so a True
    # here is an out-of-band arming panels and MCP tools should surface —
    # and the enqueue pre-check treats it as armed (see `_requires_arming`).
    "queue_autostart_enabled",
)

# ---------------------------------------------------------------------------
# Module state: SSE plumbing plus the one lock the arming policy needs.
# The backend itself is NOT held here — `app.py`'s `get_queue_backend()` is
# the process's single backend accessor (shared with the capability surface),
# fetched lazily per call to avoid a module-level import cycle with `app.py`.
# `_last_summary` is the ONLY queue-shaped thing this module ever caches —
# the diff baseline for SSE frames, never served to a client as truth.
# ---------------------------------------------------------------------------
_arming_lock = asyncio.Lock()
_subscribers: set[asyncio.Queue[Any]] = set()
_poller_task: asyncio.Task[None] | None = None
_change_event = asyncio.Event()
_last_summary: dict[str, Any] | None = None

# The add-time pre-check's device names, as ``(devices_allowed_uid, names)``.
# Not queue state: the worker's namespace, which the manager itself versions
# with that uid. See `_built_device_names` for why it is cached at all.
_devices_allowed_cache: tuple[str, frozenset[str]] | None = None


def _get_backend() -> QueueBackend:
    """The process's single `QueueBackend`, via `app.py`'s shared accessor.

    Imported lazily because `app.py` imports this module at load time to
    mount the router; a module-level back-import would be a cycle.
    """
    from .app import get_queue_backend

    return get_queue_backend()


def _clear() -> None:
    """Reset all module state (test isolation only; mirrors `draft._clear`).

    Recreates the asyncio primitives rather than merely resetting them:
    a lock or event that saw contention binds to the event loop that awaited
    it, and the next test may run on a fresh loop. The backend singleton
    lives in `app.py` (`set_queue_backend(None)` resets it) — not here.
    """
    global _last_summary, _arming_lock, _change_event, _devices_allowed_cache
    _stop_poller()
    _last_summary = None
    _devices_allowed_cache = None
    _subscribers.clear()
    _arming_lock = asyncio.Lock()
    _change_event = asyncio.Event()


async def shutdown() -> None:
    """Stop the SSE poller (lifespan shutdown). The backend is closed by its owner."""
    _stop_poller()


def _http_error(exc: QueueBackendError, *, extra: Mapping[str, Any] | None = None) -> HTTPException:
    """Map one typed backend failure to the HTTP refusal the wire contract promises.

    The status and ``retryable`` both come from the reason's row in
    `REFUSAL_REASONS`; the body is ``{code, detail, retryable}``.
    `ExecutionUnavailableError` also carries the capability record, so the
    caller sees the same reason and remedy the status surface publishes.

    *extra* carries caller-side facts the backend exception cannot, merged into
    the body beside ``code`` and ``detail``.
    """
    facts: dict[str, Any] = dict(extra or {})
    if isinstance(exc, ExecutionUnavailableError):
        facts["capability"] = exc.capability.to_dict()
    return refusal(exc.reason, str(exc), **facts)


def _token_is_valid(header: str) -> bool:
    """Whether ``header`` carries the armed launch token (never raises)."""
    try:
        verify_launch_token(header)
    except HTTPException:
        return False
    return True


def _require_arming_token(header: str, action: str, extra: Mapping[str, Any] | None = None) -> None:
    """`verify_launch_token`, with ``action`` named in the refusal's sentence.

    The shared check already raises the queue surface's refusal shape — a dict
    whose ``code`` is the machine-readable branch key (panels read
    ``body.detail.code``, MCP tools ``body["detail"]["code"]``). Its code and
    status pass through untouched — 503 ``launch_token_required`` when no token
    is configured at all, 403 ``launch_token_invalid`` on a missing/wrong
    header — and only the sentence gains ``action``, so it reads on its own.
    *extra* carries caller-side facts merged into the body after those two.
    """
    try:
        verify_launch_token(header)
    except HTTPException as exc:
        refused = cast(Mapping[str, Any], exc.detail)
        raise refusal(
            refused["code"],
            f"{action} requires the launch token: {refused['detail']}",
            **(extra or {}),
        ) from exc


def _requires_arming(status: dict[str, Any]) -> bool:
    """Whether adding an item right now is an armed operation.

    True while a plan is under way (or about to be), and ALSO whenever the
    manager reports autostart enabled — the queue is STARTED, and an item
    added to even an idle armed queue drains without any further human
    action. The flag is read off the manager rather than inferred from config
    or from this bridge's own last start: whatever armed the manager (this
    bridge at startup, an operator's Start, a facility tool out of band), the
    manager's word is what decides what the add does next.
    """
    return is_queue_active(status) or bool(status.get("queue_autostart_enabled"))


def _refuse_unarmed(
    header: str, status: dict[str, Any], *, stranded_uid: str | None = None
) -> NoReturn:
    """Raise the machine-readable enqueue-while-armed refusal (403 or 503).

    `_require_arming_token`, naming why this add was armed and carrying the
    ``manager_state`` behind it: 503 ``launch_token_required`` when no token is
    configured at all, 403 ``launch_token_invalid`` on a missing/wrong header.

    ``stranded_uid`` names an item this refusal tried and FAILED to withdraw
    (`_remove_item_best_effort` returned False): the refusal then carries
    ``item_left_behind: true`` + ``item_uid`` so the wire — not only a
    container log — witnesses that an unarmed item remains in an armed queue.
    """
    extra: dict[str, Any] = {"manager_state": status.get("manager_state")}
    if stranded_uid is not None:
        extra["item_left_behind"] = True
        extra["item_uid"] = stranded_uid
    _require_arming_token(
        header,
        "the queue is running, starting, or set to autostart, so adding an item",
        extra,
    )
    raise RuntimeError("_refuse_unarmed called with a valid token")  # pragma: no cover


def _refuse_interrupted_item(item: dict[str, Any]) -> NoReturn:
    """Raise the 409 that stops an emergency-aborted plan from silently re-running.

    Upstream does not simply discard a plan the worker interrupted: it records
    the run in history AND pushes a copy back to the FRONT of the queue under a
    new ``item_uid``, keeping the ``result`` block (see
    `runs.is_requeued_after_interruption`). Nothing in that mechanism is
    configurable. So the queue an operator leaves behind after hitting the
    emergency Abort is a queue whose HEAD is the plan they just stopped — and
    the next armed start would put it straight back on the hardware, with no
    fresh human decision anywhere in the loop.

    Refusing the start is deliberately where this is closed, not the abort:
    the halt itself stays completely ungated (a halt with a failure mode is not
    a halt), and the arming action — which already requires the launch token —
    is the one that must not proceed on an ambiguous queue.

    There is exactly ONE way out, and the refusal says so: this gate is
    stateless and re-reads the queue on every start, so it refuses EVERY start
    while the requeued copy carries its ``result``. Removing that copy is the
    only thing that unblocks the queue. Re-running the plan is a SECOND step
    taken after the removal — enqueue the draft again (a revision whose run
    was aborted through this bridge is accepted once more unchanged) — never
    an alternative to it.

    409, not 503: nothing is broken and retrying unchanged will not help — a
    human has to choose.
    """
    result = item.get("result")
    exit_status = result.get("exit_status") if isinstance(result, dict) else None
    uid = item.get("item_uid")
    name = item.get("name")
    raise refusal(
        REASON_INTERRUPTED_ITEM_IN_QUEUE,
        f"the queue still holds {name!r}, a plan that already ran and ended "
        f"{exit_status!r}; the queue server puts an interrupted plan back at the "
        "front of the queue, so starting now would re-run it. Every start is "
        "refused while that copy is queued, so removing it with "
        f"DELETE /queue/items/{uid} is the only way on. To run the plan again, "
        "remove it first and then enqueue the draft again, to run it deliberately; "
        "a revision whose run was aborted is accepted again unchanged.",
        item_uid=uid,
        plan=name,
        exit_status=exit_status,
    )


def _refuse_manager_not_idle(running_item: dict[str, Any]) -> NoReturn:
    """Raise the 409 that refuses a start while a plan is already in motion.

    Behaviour-preserving on its face: the RE manager accepts ``queue_start``
    only from an idle state, so a start issued while an item is running was
    already going to be refused — as an opaque ``queue_request_rejected``
    relayed from upstream. Answering it here instead costs nothing and buys a
    machine-readable code (and a round trip).

    The reason it EXISTS, though, is `_refuse_interrupted_item`'s residual
    race. That gate reads one snapshot and asks whether any item in it carries
    a ``result`` from an earlier interruption. A RUNNING item never does — it
    has not finished — so a snapshot holding one passes that check, and if the
    plan then aborts or fails in the gap before ``backend.start()``, upstream
    requeues the result-bearing copy to the FRONT and the start drains exactly
    the item the gate exists to stop.

    Refusing every snapshot that holds a running item closes that structurally
    rather than by narrowing the window: after this check, no snapshot that
    reaches ``start()`` has anything in flight that could become an interrupted
    requeue while the arming lock is held. The interruption check is then
    exhaustive over every snapshot that can reach a start.

    409, not 503: nothing is broken, and the queue is already doing the thing a
    start would ask for.
    """
    uid = running_item.get("item_uid")
    name = running_item.get("name")
    raise refusal(
        REASON_MANAGER_NOT_IDLE,
        f"the queue is already running {name!r}, so there is nothing for a start "
        "to do — the queue moves on to the next item by itself when this one "
        "finishes. Poll GET /queue to follow it, or POST /queue/abort to halt "
        "the plan in motion.",
        item_uid=uid,
        plan=name,
    )


def _refuse_queue_changed(expected_uid: str, current_uid: Any) -> NoReturn:
    """Raise the 409 that refuses a start bound to a queue that has since moved.

    A start is approved against a LIST: the human (or the hook that rendered
    the prompt for them) read the queue, decided that those plans in that order
    should run, and said yes. Between that decision and the start arriving, the
    queue can be re-ordered, added to, or emptied — and nothing in the start
    itself carries any trace of which queue was approved, so the arm would
    simply drain whatever happens to be there.

    Quoting the manager's ``plan_queue_uid`` back closes that. The manager
    moves that uid on every queue mutation, so "the uid I was shown still
    stands" is exactly "no item has been added, removed or re-ordered since I
    looked". When it no longer stands, the approval no longer describes
    anything and the start is refused rather than re-bound to the new queue:
    re-binding would be the bridge deciding, on the operator's behalf, that
    they would have approved the queue they were never shown.

    The refusal carries the CURRENT uid, so the one way out is a single cheap
    round trip — re-read the queue, look at what it now holds, and start again
    quoting that uid. 409, not 503: nothing is broken and an unchanged retry
    would be refused identically; a human has to look again.
    """
    raise refusal(
        REASON_QUEUE_CHANGED_SINCE_APPROVAL,
        "the queue has changed since it was approved: the start named queue "
        f"{expected_uid!r}, but the manager now holds {current_uid!r}. An item "
        "has been added, removed or re-ordered in between, so the approved list "
        "is not the list this start would run. Re-read GET /queue, check what it "
        "now holds, and start again with the plan_queue_uid it reports.",
        plan_queue_uid=current_uid,
        expected_plan_queue_uid=expected_uid,
    )


def _session_refusal(exc: SessionPlanNotReadyError) -> HTTPException:
    """The 409 a non-admissible session plan earns on any armed path.

    Same dict-detail convention as every other queue refusal (``code`` is the
    machine-readable branch key); ``plan`` names the offending item so a
    queue-start refusal is actionable without re-deriving which item blocked
    it. Caller-fixable (re-validate), so 409 — never 503. The error's native
    ``to_dict()`` keys (``reason``/``detail``/``plan``) ride along verbatim,
    with the same value repeated under the queue surface's canonical ``code``
    key so clients branch on one name everywhere.
    """
    facts = {key: value for key, value in exc.to_dict().items() if key != "detail"}
    return refusal(exc.reason, exc.detail, **facts)


# ---------------------------------------------------------------------------
# Add-time channel pre-check
# ---------------------------------------------------------------------------
# A plan resolves its channel parameters by string name against the worker's
# namespace, and it does so on the run's FIRST iteration — so a name the worker
# has no device for is not caught by any schema, and surfaces only as a failed
# run after an enqueue and a start. Checking the names against the worker's own
# `devices_allowed` before the add turns that into one legible refusal at the
# moment the name was chosen. The walk is over the resolved set the item will
# carry, so a channel only a default names is checked like a typed one.
# Session-plan validation runs the same check on the channels its sample
# arguments name, so the two points refuse the same mistake with the same body.
#
# WHICH strings in the params are channel names is the plan's own declaration,
# never a guess this module makes: an author annotates each channel field with
# the role the plan gives it (movable / triggered / readable), the loader
# records what the schema declared on `PlanSpec.roles`, and `plan_fields.collect_channels` reads
# the supplied names back out of one params dict for one role. Field names match
# EXACTLY — a field named ``setpoint`` supplies channels only from ``setpoint``
# — so nothing here has to know, or approximate, any plan's parameter shape.


def _referenced_channel_names(spec: PlanSpec[Any], plan_args: Any) -> tuple[set[str], set[str]]:
    """The written and read channel names ``plan_args`` supplies, as two sets.

    Written is every movable and triggered name (a plan writes to both), read
    every readable one. All come from `plan_fields.collect_channels`, whose
    matching rule is the NEAREST enclosing field name: the enclosing name is
    rebound at every mapping level and carried unchanged across list levels, so
    a string is a channel name only when the field *immediately* above it
    declared a role. Nesting is
    found (`grid_scan` carries a movable channel as ``axes[].setpoint``) without
    this module knowing that shape.

    That "nearest" is a safety property, not a style choice. For a plan whose
    role-typed field holds objects — ``{"axes": [{"setpoint": "COR1", "mode":
    "fast"}]}`` — a sticky "anywhere under a role-typed field" rule would collect
    ``"fast"`` too and refuse a perfectly good enqueue over a mode string: a
    false refusal no agent can fix, since nothing it changes about the channel
    name makes ``"fast"`` a device. The rebinding rule makes that shape a MISS
    instead, and a miss leaves the worker as the enforcement point — which is
    the direction this check must always be wrong in.

    The two sets are kept apart rather than merged because they are not the
    same mistake: a written name the worker lacks is the one the refusal is
    built around (it would have armed hardware against nothing), and it is the
    name the sentence leads with when both sets carry an unknown one.
    """
    return (
        set(collect_channels(spec.schema, plan_args, MOVABLE_ROLE))
        | set(collect_channels(spec.schema, plan_args, TRIGGERED_ROLE)),
        set(collect_channels(spec.schema, plan_args, READABLE_ROLE)),
    )


# How many device names the refusal SENTENCE lists before summarizing the
# rest. A real facility worker builds hundreds, and the sentence is prose an
# agent and an operator read. It is a ceiling, not the only one: the sentence
# never names more devices than a single device page holds either, so the
# effective cap is this limit or `device_page_size()`, whichever is smaller.
# Capping the readable copy loses nothing — the names it drops are either in
# the body's own ``available_devices`` (a namespace that fits in one page) or
# one ``GET /devices`` away (one that does not).
_SENTENCE_DEVICE_LIMIT = 20

#: Env var carrying the one number that bounds this bridge's device surfaces.
#: Authored per facility in the build profile, rendered into the compose file;
#: the container cannot read `config.yml`, so the env var is the whole channel.
DEVICE_PAGE_SIZE_ENV = "BLUESKY_DEVICE_PAGE_SIZE"

#: Used when the variable is unset — large enough that a facility whose worker
#: builds a normal namespace never notices a bound at all.
DEFAULT_DEVICE_PAGE_SIZE = 500


def device_page_size() -> int:
    """How many device names this bridge publishes at once.

    ONE number bounds both device surfaces: the page `GET /devices` returns,
    and the inline threshold in the 400 `unknown_device` refusal body. A
    facility that raises it raises both together, so the two can never
    disagree about how much of a namespace is reasonable to hand over.

    Read from `os.environ` on every call — never cached at import — so a test
    (and a re-exec'd process) sees the value its environment declares.

    Raises:
        ValueError: if the variable is set to something that is not an
            integer, or to an integer below 1. A bound of zero publishes
            nothing, which is a misconfiguration, not a policy.
    """
    raw = os.environ.get(DEVICE_PAGE_SIZE_ENV)
    if raw is None:
        return DEFAULT_DEVICE_PAGE_SIZE
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(
            f"{DEVICE_PAGE_SIZE_ENV}={raw!r} is not an integer; "
            f"set it to a whole number >= 1 (default {DEFAULT_DEVICE_PAGE_SIZE})"
        ) from None
    if value < 1:
        raise ValueError(
            f"{DEVICE_PAGE_SIZE_ENV}={raw!r} must be >= 1; "
            f"a bound below 1 would publish no devices at all"
        )
    return value


def _available_devices_phrase(available: AbstractSet[str], page_size: int) -> str:
    """The refusal sentence's device list, capped for readability.

    The cap is `_SENTENCE_DEVICE_LIMIT` or *page_size*, whichever is smaller —
    the sentence is prose, and it never names more devices than one page of
    `GET /devices` would hand over. When it summarizes, it says where the rest
    of the names actually are: in this same body's ``available_devices`` when
    the namespace fits in one page, and behind ``GET /devices`` when it does
    not, which is exactly when the body omits the inline list.
    """
    names = sorted(available)
    cap = min(_SENTENCE_DEVICE_LIMIT, page_size)
    if len(names) <= cap:
        return f"{names}"
    shown = names[:cap]
    where = "in available_devices" if len(names) <= page_size else "via GET /devices"
    return f"{shown} (+{len(names) - len(shown)} more; full list {where})"


def _refuse_unknown_devices(
    plan_name: str,
    unknown_written: set[str],
    unknown_read: set[str],
    available: AbstractSet[str],
    *,
    session_tier: bool,
) -> NoReturn:
    """Raise the 400 for an enqueue naming a device this worker did not build.

    The sentence is the worker's own (`qserver_startup.py`'s plan wrapper and
    `session_upload.py`'s raise it when the name reaches the RunEngine), down
    to which noun it opens with: the session-plan wrapper says "session plan
    {name}", the catalog wrapper says "plan {name}", and this refusal matches
    whichever one would have raised. Whichever layer catches the mistake, the
    operator and the agent read the same sentence about the same event.

    Three deliberate differences from the run-time version, all additive:
    ``devices`` carries EVERY unknown name across every role (the run-time raise
    can only ever report the first one it tripped over), the in-sentence device
    list is capped, and the one name the sentence quotes is drawn from the
    written (movable or triggered) names when there are any, because that is
    the reading under which a start would have written to a channel the worker
    never built.

    How much of the namespace rides in the body is decided by one threshold,
    `device_page_size()`, read per request. At or below it the body carries
    ``available_devices``, every built name sorted — the common case, and the
    one a caller picks a correction straight out of. Above it the body carries
    ``available_count`` and ``available_devices_url`` instead, and the caller
    pages the names from `GET /devices`. The same number bounds that page, so
    a refusal never promises more names in one response than the route serves.

    400, not 409: the request itself names something that does not exist, and
    the fix is in the caller's hands — pick a name `GET /devices` lists.
    """
    unknown = unknown_written | unknown_read
    first = min(unknown_written or unknown_read)
    label = "session plan" if session_tier else "plan"
    cap = device_page_size()
    facts: dict[str, Any] = {"plan": plan_name, "devices": sorted(unknown)}
    if len(available) <= cap:
        facts["available_devices"] = sorted(available)
    else:
        facts["available_count"] = len(available)
        facts["available_devices_url"] = "/devices"
    raise refusal(
        REASON_UNKNOWN_DEVICE,
        f"{label} {plan_name!r} referenced device {first!r}, which this worker "
        f"did not build; available devices: {_available_devices_phrase(available, cap)}",
        **facts,
    )


async def _built_device_names(
    backend: QueueBackend, status: Mapping[str, Any]
) -> frozenset[str] | None:
    """The names the worker's namespace holds, refetched only when they change.

    ``devices_allowed`` returns the whole device tree — one entry per built
    device, with its description — and a facility whose roster comes from its
    channel authority ships thousands of them, so fetching it on every enqueue
    would put a large, entirely redundant round trip in the add path. The
    manager versions that tree itself: `devices_allowed_uid` moves whenever the
    worker rebuilds the namespace, and it rides in the status document. So the
    tree is refetched only when the uid says the cached names are no longer
    the worker's.

    ``status`` is the document the caller already read; only its uid is used,
    to key the cache. The enqueue hands it the ``reload=True`` read it made
    under the arming lock — the manager's current answer rather than the
    client's ~0.5 s cache or whatever the SSE poller last left behind — so the
    add path makes no second round trip for the same document. Session-plan
    validation hands it a plain read: a stale uid costs at most one refetch of
    the tree, never a wrong answer about it.

    Returns the built names, or ``None`` when there is nothing certain to check
    against: a status carrying no uid just costs the fetch this cache saves
    (exactly the behaviour before it existed), but an unreadable or empty tree
    leaves the pre-check with no opinion at all.
    """
    global _devices_allowed_cache

    status_uid = status.get("devices_allowed_uid")
    uid = status_uid if isinstance(status_uid, str) else None

    cached = _devices_allowed_cache
    if uid is not None and cached is not None and cached[0] == uid:
        return cached[1]

    try:
        reply = await backend.devices_allowed()
    except Exception as exc:
        # Availability over the pre-check: the manager being unreachable is
        # already reported by the add itself, and a convenience gate must not
        # be the thing that refuses an enqueue.
        logger.warning("device pre-check skipped; the worker's device list is unreadable: %s", exc)
        return None

    allowed = reply.get("devices_allowed")
    if not isinstance(allowed, dict) or not allowed:
        # A worker reporting no devices at all is a worker whose environment is
        # not up yet, not a worker on which every name is wrong. Not cached:
        # there is nothing here worth serving a later enqueue.
        return None

    built = frozenset(allowed)
    # The tree's own uid names the tree that came back; the status uid only
    # names what the manager held a moment earlier, so a rebuild racing this
    # fetch would key the new names under the old uid.
    reply_uid = reply.get("devices_allowed_uid")
    key = reply_uid if isinstance(reply_uid, str) else uid
    if key is not None:
        _devices_allowed_cache = (key, built)
    return built


async def _check_devices_exist(
    backend: QueueBackend,
    spec: PlanSpec[Any] | None,
    plan_args: Mapping[str, Any],
    status: Mapping[str, Any],
) -> None:
    """Refuse the enqueue if it names a device the worker's namespace lacks.

    ``spec`` is the plan as the enqueue's one registry reading holds it, and
    ``plan_args`` the arguments the item will carry: the resolved set, so a
    channel a default supplies is checked like a typed one.

    Deliberately narrow, and fail-open at every step where the answer is not
    certain: a plan the registry does not hold, a plan whose schema declares no
    channel roles at all, params carrying nothing under a role-typed field, a
    manager that will not answer, and a manager reporting no devices at all
    all pass straight through. The worker remains the enforcement point — this
    only moves the *legible* cases earlier, and an availability failure here
    must never cost an operator an enqueue that would have run.

    **Every role is checked.** A written (movable or triggered) name the worker
    lacks is the refusal's reason for existing: the plan would have been armed
    to write a channel that does not exist. A readable name the worker lacks is
    refused on exactly the same certainty — the run's very first read would
    raise on it. The written and read sets stay apart because the refusal
    sentence leads with a written name when there is one; see
    `_refuse_unknown_devices`.

    The names themselves come from `_built_device_names`, which keeps the
    worker's device tree across enqueues and refetches it only when the
    manager's `devices_allowed_uid` says it changed. ``status`` is the manager
    document the enqueue read for its arming decision; the uid is taken from
    it rather than from a second status read.
    """
    if spec is None or not spec.roles:
        # No declaration, nothing to say: which params are channel names is the
        # plan's to state, and a plan that states nothing is one this check has
        # no honest opinion about. (`roles` is what the loader recorded off the
        # schema, so this costs no re-walk.)
        return

    written, read = _referenced_channel_names(spec, plan_args)
    await _check_channel_names_built(
        backend,
        spec.name,
        written,
        read,
        status,
        session_tier=spec.provenance in ("session", "unreviewed"),
    )


async def _check_channel_names_built(
    backend: QueueBackend,
    plan_name: str,
    written: AbstractSet[str],
    read: AbstractSet[str],
    status: Mapping[str, Any],
    *,
    session_tier: bool,
) -> None:
    """Refuse (400 ``unknown_device``) channel names the worker did not build.

    The one check both the enqueue (`_check_devices_exist`, over the resolved
    arguments the item carries) and session-plan validation (over its sample arguments) run, so
    the two refuse the same mistake with the same body and sentence
    (`_refuse_unknown_devices`). ``written`` (movable and triggered) and
    ``read`` (readable) are the names the plan's declared roles collected;
    ``session_tier`` picks the sentence's noun.

    Fail-open where the answer is not certain: no names to check, or a worker
    whose device tree cannot be read or is empty (`_built_device_names`),
    returns without a refusal.
    """
    if not written and not read:
        return

    built = await _built_device_names(backend, status)
    if built is None:
        return

    unknown_written = set(written) - built
    unknown_read = set(read) - built
    if unknown_written or unknown_read:
        _refuse_unknown_devices(
            plan_name, unknown_written, unknown_read, built, session_tier=session_tier
        )


# ---------------------------------------------------------------------------
# Status summaries + SSE plumbing
# ---------------------------------------------------------------------------


def _status_summary(status: dict[str, Any]) -> dict[str, Any]:
    """The bounded, diffable projection of a manager status document.

    Two keys are the bridge's, not the manager's, and both are here for the
    same reason: a change the manager's own uids do not move still has to reach
    every subscriber, and the summary diff is what wakes them.

    - ``runs_removed`` — how many history runs `DELETE /runs/{id}` has hidden
      from the OSPREY view.
    - ``queue_removals`` — how many withdrawals the removal log holds. A queue
      removal does move the manager's queue uid, but a panel listing those
      withdrawals beside the completed runs watches the HISTORY keys, which a
      removal from the pending queue leaves exactly where they were.
    - ``awaiting_approval`` — the write request the running plan waits on
      (:func:`~osprey.services.bluesky_bridge.write_grant.awaiting_approval`),
      or ``None``. The manager reports such a plan as executing; without this
      key a queue waiting for a person reads exactly like one moving the
      machine.
    """
    summary: dict[str, Any] = {"available": True}
    for key in _SUMMARY_KEYS:
        summary[key] = status.get(key)
    summary["runs_removed"] = len(removed_runs())
    summary["queue_removals"] = len(removal_log())
    summary["awaiting_approval"] = awaiting_approval()
    return summary


def _unavailable_summary(reason: str, detail: str) -> dict[str, Any]:
    """The summary published when the queue cannot be read whole.

    That is a status the manager did not give, or a list it did not give or
    that names another queue than the status (`_read_items`). ``detail`` is the
    backend's own sentence where it gave one, so a reader is told the cause the
    backend stated and nothing it could not tell apart. Every manager key is
    ``None``, ``plan_queue_uid`` with them, so nothing here names a queue a
    start could be bound to.
    """
    summary: dict[str, Any] = {
        "available": False,
        "reason": reason,
        "retryable": REFUSAL_REASONS[reason].retryable,
        "detail": detail,
    }
    for key in _SUMMARY_KEYS:
        summary[key] = None
    summary["runs_removed"] = None
    summary["queue_removals"] = None
    summary["awaiting_approval"] = None
    return summary


async def _current_summary() -> dict[str, Any]:
    try:
        # reload=True: the poller exists to make ≤1 s freshness true, and the
        # client's ~0.5 s status cache would quietly halve that.
        return _status_summary(await _get_backend().status(reload=True))
    except QueueBackendError as exc:
        return _unavailable_summary(exc.reason, str(exc))


def _with_progress(running_item: Any) -> Any:
    """Attach the running item's progress record, when known.

    ``progress`` keys on the OSPREY run id the enqueue path threaded into the
    item's metadata; an item without one (enqueued out-of-band) or with no
    recorded rows/denominator passes through untouched — never a fabricated
    ``0.0``.
    """
    if not isinstance(running_item, dict) or not running_item:
        return None
    run_id = run_id_of(running_item)
    if run_id is None:
        return running_item
    progress = document_plane.progress(run_id)
    if progress is None:
        return running_item
    return {**running_item, "progress": progress}


def _public_item(item: Any) -> Any:
    """One queue item as the bridge relays it: two strips, and a name lifted out.

    The enqueue path stamps the plan's own name and kwargs into the item's
    metadata (`queue_backend.PLAN_META_KEY`) so that a run's figure can be
    rendered as the plan it was, from the run's start document alone. On a
    queue READ that stamp is pure duplication — the item already carries its
    ``name`` and ``kwargs`` at top level — and the queue is the one surface
    panels both poll and stream continuously, so it is dropped here rather
    than doubling every item's params on every frame.

    The person who enqueued the item rides as the reserved kwarg on a lane this
    deployment deploys — the only path by which the plan wrapper learns an
    owner — and as the metadata stamp on an external-worker lane, whose
    facility manager validates every add against the plan's own signature and
    would refuse a kwarg the plan does not declare.
    `queue_backend.split_owner` reads both shapes; the reserved kwarg is not a
    plan argument, so it never reaches a client, and the name it carried is
    lifted to ``owner``. That key is present only for an item that named
    somebody: the queue port is the facility's, so a plan can reach it from
    outside OSPREY, and such an item is attributed to nobody.

    ``RUN_ID_META_KEY`` stays, because it is what joins a queue row to its run
    (`itemRunId()` in `queue-client.js` reads it). The two call-attribution
    stamps (`SESSION_META_KEY`, `TOOL_USE_META_KEY`) stay for the same reason:
    they join a queue row to the audit record of the tool call that queued it.
    Any other metadata is somebody else's — an item enqueued out of band keeps
    it.
    """
    if not isinstance(item, dict):
        return item
    public, owner = split_owner(item)
    if owner is not None:
        public["owner"] = owner
    meta = public.get("meta")
    if isinstance(meta, dict) and PLAN_META_KEY in meta:
        public["meta"] = {key: value for key, value in meta.items() if key != PLAN_META_KEY}
    # An item with neither strip nor owner is relayed as the manager's own
    # object, not as a copy of it.
    return item if public == item else public


async def _read_items(summary: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The list *summary* describes, with the summary that describes it.

    An empty list says "nothing is queued", so it is returned only when the
    manager said so. A list that could not be read, or that names another queue
    than the summary, comes back as an unavailable summary and no list.

    The queue can move between the two reads in ordinary use (a start takes the
    first item off it), so a list that names another queue is read once more,
    with a fresh summary, before it is reported as unknown.
    """
    for reread in (False, True):
        if reread:
            summary = await _current_summary()
        if not summary["available"]:
            return summary, {}
        try:
            queue_state = await _get_backend().items()
        except QueueBackendError as exc:
            return _unavailable_summary(exc.reason, str(exc)), {}
        listed_uid = queue_state.get("plan_queue_uid")
        if listed_uid is None or listed_uid == summary["plan_queue_uid"]:
            return summary, queue_state
    return _unavailable_summary(
        REASON_QUEUE_CHANGED_WHILE_READ,
        "The queue changed while it was being read, so its contents are not known yet.",
    ), {}


async def _frame_from(summary: dict[str, Any], frame_type: str) -> dict[str, Any]:
    """A full snapshot frame: the current items, freshly fetched, and their summary.

    The frame's ``status`` is the summary that belongs to its list, which is not
    always *summary*: see `_read_items`.
    """
    summary, queue_state = await _read_items(summary)
    return {
        "type": frame_type,
        "status": summary,
        "items": [_public_item(item) for item in (queue_state.get("items") or [])],
        "running_item": _public_item(_with_progress(queue_state.get("running_item"))),
    }


def _format_sse(frame: dict[str, Any]) -> str:
    return f"data: {json.dumps(frame)}\n\n"


def _broadcast(frame: dict[str, Any]) -> None:
    """Push *frame* to every subscriber; disconnect-on-overflow like `draft.py`."""
    for subscriber in list(_subscribers):
        try:
            subscriber.put_nowait(frame)
        except asyncio.QueueFull:
            _subscribers.discard(subscriber)
            while True:
                try:
                    subscriber.get_nowait()
                except asyncio.QueueEmpty:
                    break
            # defensive only: the drain above left room for the sentinel
            with contextlib.suppress(asyncio.QueueFull):
                subscriber.put_nowait(_DISCONNECT)


def _notify_change() -> None:
    """Wake the SSE poller early: a bridge-side mutation just changed the queue."""
    _change_event.set()


async def _poll_once() -> None:
    """Send one frame if the queue differs from the last frame sent.

    The baseline is the status the last frame CARRIED, never the one read
    before its list: after a frame that reported an unread list as unknown, a
    status that has not changed still differs from the baseline, so the list is
    read again on every tick until it goes out.
    """
    global _last_summary
    summary = await _current_summary()
    if summary == _last_summary:
        return
    frame = await _frame_from(summary, "queue")
    if frame["status"] == _last_summary:
        return
    _last_summary = frame["status"]
    _broadcast(frame)


async def _poll_loop() -> None:
    while True:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(_change_event.wait(), timeout=_POLL_INTERVAL_S)
        _change_event.clear()
        try:
            await _poll_once()
        except asyncio.CancelledError:  # pragma: no cover - shutdown path
            raise
        except Exception:  # pragma: no cover - keep the poller alive
            logger.exception("queue SSE poller iteration failed")


def _ensure_poller() -> None:
    global _poller_task
    if _poller_task is None or _poller_task.done():
        _poller_task = asyncio.get_running_loop().create_task(_poll_loop())


def _stop_poller() -> None:
    global _poller_task
    if _poller_task is not None:
        _poller_task.cancel()
        _poller_task = None


async def _subscribe() -> tuple[asyncio.Queue[Any], dict[str, Any]]:
    """Register a new SSE subscriber and build its hello frame.

    Resets the diff cache so the poller re-broadcasts a full snapshot on its
    next tick — the cheap way to close the register/hello race window: any
    change that lands while the hello is being fetched reaches the new
    subscriber (and everyone else, as one duplicate full-snapshot frame,
    which full-snapshot clients absorb idempotently) within one poll tick.
    """
    global _last_summary
    subscriber: asyncio.Queue[Any] = asyncio.Queue(maxsize=_QUEUE_MAXSIZE)
    _subscribers.add(subscriber)
    _last_summary = None
    _ensure_poller()
    hello = await _frame_from(await _current_summary(), "hello")
    return subscriber, hello


async def _unsubscribe(subscriber: asyncio.Queue[Any]) -> None:
    _subscribers.discard(subscriber)
    if not _subscribers:
        _stop_poller()


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


class QueueAddRequest(BaseModel):
    """Body for `POST /queue/items`: enqueue the shared draft at a pinned revision.

    The enqueued ``plan_name``/``plan_args`` come exclusively from the
    server-side draft snapshot taken at exactly ``draft_revision`` — never
    from this body (same contract as the launch-from-draft flow it replaces).
    """

    draft_revision: int


class QueuePlanRequest(BaseModel):
    """Body for `POST /queue/plans`: one named plan and the arguments it runs with.

    ``confirmed`` is the caller's statement that a person confirmed this very
    request. Only the boolean ``true`` says so: a string or a number that
    merely reads as true is refused with the rest of the body, as is a field
    this route does not know, so a misspelt ``confirmed`` is never an
    unconfirmed request that happens to pass.
    """

    model_config = ConfigDict(extra="forbid")

    plan: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    confirmed: StrictBool = False


class QueueMoveRequest(BaseModel):
    """Body for `POST /queue/items/{uid}/move`: exactly one destination.

    Per queueserver: ``pos_dest`` is ``"front"``, ``"back"``, or an index;
    ``before_uid``/``after_uid`` place relative to another item.
    """

    pos_dest: int | str | None = None
    before_uid: str | None = None
    after_uid: str | None = None


class QueueStopRequest(BaseModel):
    """Body for `POST /queue/stop`. ``cancel: true`` withdraws a pending stop."""

    cancel: bool = False


class QueueStartRequest(BaseModel):
    """Body for `POST /queue/start`: optionally bind the start to a queue.

    ``expected_plan_queue_uid`` is the manager's own ``plan_queue_uid`` as the
    caller last read it — off `GET /queue`'s status summary, or off the last
    SSE status frame. It is the queue the approver actually looked at, quoted
    back, and sending it turns a start into "start THIS queue". The field is
    optional: omitting it means "start whatever is queued now", so a caller
    with no queue to name is not forced to invent one.
    """

    expected_plan_queue_uid: str | None = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get("/queue")
async def get_queue() -> dict[str, Any]:
    """The queue as the manager holds it: pending items, running item, status summary.

    Items are relayed through `_public_item`, which drops the enqueue path's
    plan-identity stamp — it duplicates the item's own name and kwargs — and
    the reserved owner kwarg, lifting the name it carried to ``owner``. The
    run id panels join on rides through untouched.

    The summary is read fresh and BEFORE the items, so the ``plan_queue_uid``
    it carries names a queue no newer than the list beside it. That is what
    makes the uid quotable back to `POST /queue/start` as the queue an approver
    was shown.
    """
    backend = _get_backend()
    try:
        # reload=True: this uid is the token a bound start is compared against,
        # so a cached one would refuse a queue that never moved.
        status = await backend.status(reload=True)
        queue_state = await backend.items()
    except QueueBackendError as exc:
        raise _http_error(exc) from exc
    return {
        "status": _status_summary(status),
        "items": [_public_item(item) for item in (queue_state.get("items") or [])],
        "running_item": _public_item(_with_progress(queue_state.get("running_item"))),
    }


@router.post("/queue/items")
async def add_queue_item(
    body: QueueAddRequest,
    x_launch_token: str = Header(default=""),
    x_osprey_owner: str | None = Header(default=None, alias=OWNER_HEADER),
    x_osprey_conversation: str | None = Header(default=None, alias=CONVERSATION_HEADER),
    x_osprey_tool_use_id: str | None = Header(default=None, alias=TOOL_USE_HEADER),
) -> dict[str, Any]:
    """Enqueue the shared draft at a pinned revision.

    Sequence, and why each step sits where it does (module docstring has the
    full arming rationale):

    1. Capability refusal first: a deployment that cannot execute plans never
       holds queue items, and never consumes the caller's draft revision.
    2. `draft.check_launchable` reserves the pinned revision (409 on a stale
       or already-consumed revision — same dict-detail shape as the draft
       routes). A revision whose run was aborted may be added once more
       (`draft.record_abort`), but only once that run's item is neither
       queued nor running (409 ``draft_revision_already_launched`` naming
       the item). Every later failure releases the reservation, so a refused
       enqueue never burns the revision. An add the manager does not answer
       is not a failure until the queue shows the item is absent: see
       `_find_unanswered_add`.
    3. ONE reading of the plan registry, off the loop. An unreadable
       registry refuses the enqueue (503 ``plan_registry_unreadable``,
       retryable) before any other check answers: the bridge never queues a
       set it could not resolve. Every later step that judges the plan judges
       this one reading.
    4. The validation gate (session plans need a current passing record; sync
       file I/O, so it runs in a thread) before anything reaches the manager.
    5. The draft's arguments are resolved against the plan's own model into
       the complete set (`plan_fields.resolve_plan_args`): defaults filled,
       factories called once, cross-field rules judged. A set the model
       refuses is a 400 ``invalid_item``. The item is built from the resolved
       set, so the device check, the queue, the identity stamp and the worker
       all read one argument set. Two cases pass the typed arguments on as
       they are: a name the registry no longer holds (the manager refuses a
       name outside its namespace), and an external-worker lane, whose
       facility manager binds the item against its own plan signature.
    6. Under ``_arming_lock``: ONE ``status(reload=True)`` read, then the
       arming pre-check on it (active + unarmed → refuse before adding), then
       `_check_devices_exist` — refusing (400) a plan whose role-typed channel
       parameters, in the resolved set, name something the worker's namespace
       lacks, the one class
       of mistake the schema cannot catch and the run would otherwise report
       on its first iteration, after a start. The device check keys its
       cached device tree on the ``devices_allowed_uid`` of that same status
       document, so it costs no manager round trip of its own unless the
       worker rebuilt its namespace. Then the session-plan admissibility
       re-check (`session_upload.check_session_plan_ready` — 409 for a
       session plan with no current passing record in the live namespace),
       the add itself, and — for unarmed callers only — the post-add
       ``status(reload=True)`` re-check that removes the item and refuses if
       the manager transitioned underneath the add.
    7. Everything inside the lock happens after the arming refusal, so the
       call sequence a concurrent start observes is fixed: a refused unarmed
       add makes exactly one manager read after the capability probe.
    8. Only then is the reservation consumed and the draft's ``launched`` frame
       broadcast; the SSE poller is nudged so panels see the new item
       immediately. Nothing here records a progress denominator: a run declares
       its own point count in its start document, which `document_plane` reads
       when the run begins. A queued item that has not started therefore has no
       denominator — an accepted gap, and an honest one, since the number a plan
       will actually produce is the plan's to state and not this route's to
       infer from the enqueued parameters.

    Who the item belongs to is read from the ``X-Osprey-Owner`` header and
    from nowhere else — never a body field, and a missing header is an
    owner-less add. The value goes through `owner_from_header`, the single
    allowlist for this name, so a claim that reader refuses costs the
    attribution rather than the enqueue. The header is not a credential and
    gates nothing: what an add may do is decided by the launch token and the
    manager's state, so naming an owner neither earns a caller anything nor
    costs it anything.

    The tool call that sent the add — its conversation id and ``tool_use_id``
    — is read the same way from the ``X-Osprey-Conversation`` and
    ``X-Osprey-Tool-Use-Id`` headers through `attribution_from_headers`, and
    stamped into the item's metadata. Attribution only: a malformed value
    costs the stamp, never the add.

    The response's ``armed`` says whether this add sent the plan toward
    hardware: true when the status the arming pre-check was decided on had
    the queue draining or autostart on (the item runs with no further
    action), false when the item waits for a start. Decided once, under the
    lock, on the same read that decided whether the token was required — so
    a caller learns which of the two happened without a second manager read
    that could already disagree with the first.
    """
    backend = await _executing_backend()

    checked = await draft.check_launchable(body.draft_revision)
    if isinstance(checked, draft.LaunchRejected):
        raise refusal(checked.code, checked.detail, revision=checked.revision)

    enqueued = False
    keep_reservation = False
    try:
        if checked.rearms_run_id is not None:
            await _refuse_while_run_is_held(backend, checked.rearms_run_id, checked.revision)
        try:
            added = await _enqueue(
                backend,
                checked.plan_name,
                checked.plan_args,
                launch_token=x_launch_token,
                owner=owner_from_header(x_osprey_owner),
                attribution=attribution_from_headers(x_osprey_conversation, x_osprey_tool_use_id),
                if_unknown=(
                    "this draft revision stays reserved, so edit the draft to add it again "
                    "if the item is not there."
                ),
            )
        except HTTPException as exc:
            keep_reservation = _outcome_is_unknown(exc)
            raise
        enqueued = True
    finally:
        if not enqueued and not keep_reservation:
            await draft.release_launch(checked.revision)

    # Post-enqueue bookkeeping. The item is already in the queue here, so a
    # failure in this block must not strand the revision in the in-flight
    # reservation set forever — release it, log loudly, and surface the error.
    try:
        await draft.record_and_broadcast_launch(run_id=added.run_id, revision=checked.revision)
    except Exception:
        logger.exception("post-enqueue bookkeeping failed for run %s", added.run_id)
        await draft.release_launch(checked.revision)
        raise
    _notify_change()

    return {
        "run_id": added.run_id,
        "revision": checked.revision,
        "item": added.item,
        "armed": added.armed,
    }


async def _refuse_while_run_is_held(backend: QueueBackend, run_id: str, revision: int) -> None:
    """Refuse adding an aborted run's revision again while that run is still held.

    After an abort upstream pushes a copy of the stopped item back to the front
    of the queue. Adding the revision again beside it would put the same plan
    on the queue twice, so the copy has to go first (`DELETE
    /queue/items/{uid}`); an abort that has not yet ended its run is waited out
    the same way.

    Raises:
        HTTPException: 409 ``draft_revision_already_launched`` naming the item,
            or the manager's own error when the queue cannot be read.
    """
    try:
        held = await backend.held_item(run_id)
    except QueueBackendError as exc:
        raise _http_error(exc) from exc
    if held is None:
        return
    uid = held.get("item_uid")
    raise refusal(
        REASON_DRAFT_REVISION_ALREADY_LAUNCHED,
        f"draft revision {revision} launched run {run_id}, which was aborted, and its "
        f"item {uid} is still in the queue or running; remove that item (or wait for the "
        "run to end), then add the revision again",
        revision=revision,
        item_uid=uid,
    )


@router.post("/queue/plans")
async def add_queue_plan(
    body: QueuePlanRequest,
    x_launch_token: str = Header(default=""),
    x_osprey_owner: str | None = Header(default=None, alias=OWNER_HEADER),
    x_osprey_conversation: str | None = Header(default=None, alias=CONVERSATION_HEADER),
    x_osprey_tool_use_id: str | None = Header(default=None, alias=TOOL_USE_HEADER),
) -> dict[str, Any]:
    """Enqueue one named plan with the arguments the request states.

    For a caller that holds a plan and its arguments already and has no
    business with the draft every plan panel shares: a button of an operator
    screen. The draft is neither read nor changed, and nothing here starts the
    queue.

    The enqueue is the one `add_queue_item` makes (`_enqueue`): the same
    reading of the plan registry, the same resolution of the arguments by the
    plan's own model, the same device and session-plan checks, the same lock
    and the same launch-token rule. Two things differ, both because no draft
    stands between the request and the queue:

    - The name must be a plan this lane holds. The draft refuses an unknown
      name when it is staged; here the route does (400 ``invalid_item``),
      except on an external-worker lane, whose manager is the judge of its
      own names.
    - An add into a queue that runs by itself (running, starting, or set to
      autostart) sends the plan toward hardware with no further step, so it
      needs ``confirmed: true`` besides the launch token: 409
      ``confirmation_required`` without it. An unconfirmed add that the queue
      starts under is withdrawn again, as an unarmed one is.

    The owner and the call that sent the request are read from the headers
    exactly as `add_queue_item` reads them.
    """
    backend = await _executing_backend()
    added = await _enqueue(
        backend,
        body.plan,
        body.args,
        launch_token=x_launch_token,
        owner=owner_from_header(x_osprey_owner),
        attribution=attribution_from_headers(x_osprey_conversation, x_osprey_tool_use_id),
        if_unknown="add the plan again only if the item is not there.",
        registered_only=True,
        confirmed=body.confirmed,
    )
    _notify_change()
    return {"run_id": added.run_id, "item": added.item, "armed": added.armed}


async def _executing_backend() -> QueueBackend:
    """The backend, once the deployment is known to execute plans.

    A deployment that cannot execute plans never holds queue items, so this
    answers before anything else of an enqueue does.
    """
    backend = _get_backend()
    try:
        capability = await backend.capability()
    except QueueBackendError as exc:
        raise _http_error(exc) from exc
    if not capability.can_execute:
        raise _http_error(ExecutionUnavailableError(capability))
    return backend


@dataclasses.dataclass(frozen=True)
class _Enqueued:
    """What one enqueue did.

    Attributes:
        run_id: The run id minted for the item.
        item: The item as the queue surface shows it, when the manager returned one.
        armed: Whether the add sent the plan toward hardware: the status the
            add was decided on had the queue running or set to autostart.
    """

    run_id: str
    item: Any
    armed: bool


def _outcome_is_unknown(exc: HTTPException) -> bool:
    """Whether *exc* says the add may have happened (`_find_unanswered_add`)."""
    detail = exc.detail
    return isinstance(detail, Mapping) and detail.get("code") == REASON_ENQUEUE_OUTCOME_UNKNOWN


def _refuse_arming_add(
    launch_token: str,
    status: dict[str, Any],
    *,
    armed: bool,
    stranded_uid: str | None = None,
) -> NoReturn:
    """Refuse an add into a queue that runs by itself.

    The launch-token refusal when the caller holds no token
    (`_refuse_unarmed`); otherwise the caller holds it and did not state a
    confirmation: 409 ``confirmation_required``, carrying ``manager_state``
    and, like the token refusal, the item a failed withdrawal left behind.
    """
    if not armed:
        _refuse_unarmed(launch_token, status, stranded_uid=stranded_uid)
    extra: dict[str, Any] = {"manager_state": status.get("manager_state")}
    if stranded_uid is not None:
        extra["item_left_behind"] = True
        extra["item_uid"] = stranded_uid
    raise refusal(
        REASON_CONFIRMATION_REQUIRED,
        "The queue is running, starting, or set to autostart, so this plan would run "
        "with no further step. Confirm the request to add it.",
        **extra,
    )


async def _enqueue(
    backend: QueueBackend,
    plan_name: str,
    plan_args: Mapping[str, Any],
    *,
    launch_token: str,
    owner: str | None,
    attribution: tuple[str | None, str | None],
    if_unknown: str,
    registered_only: bool = False,
    confirmed: bool = True,
) -> _Enqueued:
    """Put one plan with its arguments into the queue: the body every add route shares.

    Steps 3 to 7 of `add_queue_item`'s docstring, which states why each sits
    where it does. Nothing here knows the draft.

    Args:
        backend: The backend of a deployment that executes plans.
        plan_name: The plan's name.
        plan_args: Its arguments as the caller holds them.
        launch_token: The caller's launch-token header.
        owner: Whose item this is, or ``None``.
        attribution: The conversation and tool call that sent the add.
        if_unknown: What the caller does when neither the add nor the queue
            answered; closes the ``enqueue_outcome_unknown`` sentence.
        registered_only: Refuse a name the registry does not hold, on a lane
            whose worker is the bridge's own.
        confirmed: Whether the caller states a confirmation. An add into a
            queue that runs by itself needs the launch token and this.

    Raises:
        HTTPException: Every refusal, in the queue surface's shape. Only the
            one `_outcome_is_unknown` recognises can leave an item behind
            without saying which.
    """
    armed = _token_is_valid(launch_token)
    may_arm = armed and confirmed
    session_id, tool_use_id = attribution
    run_id = uuid.uuid4().hex

    # One reading of the plan registry, taken first: the session-plan gate,
    # the resolution and the device check below all judge this one.
    facility_plans = await _read_plan_registry()

    # Session-plan passing record; the gate reads the name alone.
    await asyncio.to_thread(
        _validate_launchable_request, {"plan_name": plan_name}, facility_plans.plans
    )

    # Before the lock: resolution reads no manager state and holds none.
    spec = facility_plans.plans.get(plan_name)
    if spec is None and registered_only and not backend.external_worker:
        raise refusal(
            REASON_INVALID_ITEM,
            f"no plan named {plan_name!r} is registered on this lane, so nothing was queued.",
            plan=plan_name,
            field=None,
        )
    resolved = _resolve_item_args(
        spec, plan_name, plan_args, external_worker=backend.external_worker
    )
    item = {"item_type": "plan", "name": plan_name, "kwargs": resolved}

    try:
        async with _arming_lock:
            status = await backend.status(reload=True)
            arming_add = _requires_arming(status)
            if arming_add and not may_arm:
                _refuse_arming_add(launch_token, status, armed=armed)

            # Channel names resolve to devices in the worker, on the run's
            # first iteration, so an unresolvable one is checked here or
            # not at all until a failed run. After the arming refusal and
            # on the status it was decided on: the device tree is versioned
            # by that document's `devices_allowed_uid`, and reading status
            # a second time for it would double the add path's round trips.
            await _check_devices_exist(backend, spec, resolved, status)

            # Session-plan re-check, inside the lock so
            # the admissibility answer and the add are atomic relative to
            # starts. A no-op for catalog plans; for a session plan it
            # requires a current passing record AND the validated bytes in
            # the live worker namespace — refusing, never repairing.
            try:
                await check_session_plan_ready(plan_name)
            except SessionPlanNotReadyError as exc:
                raise _session_refusal(exc) from exc

            try:
                result = await backend.add_item(
                    item,
                    run_id=run_id,
                    owner=owner,
                    session_id=session_id,
                    tool_use_id=tool_use_id,
                )
            except QueueUnavailableError as exc:
                result = await _find_unanswered_add(backend, run_id, exc, if_unknown)

            if not may_arm:
                added_uid = _added_item_uid(result)
                try:
                    recheck = await backend.status(reload=True)
                except QueueBackendError as exc:
                    # Fail closed: with the manager state unknowable, an
                    # item that may not arm must not stay behind — and if the
                    # withdrawal itself fails, the wire says so.
                    removed = await _remove_item_best_effort(backend, added_uid)
                    raise _http_error(
                        exc,
                        extra=None
                        if removed
                        else {"item_left_behind": True, "item_uid": added_uid},
                    ) from exc
                if _requires_arming(recheck):
                    removed = await _remove_item_best_effort(backend, added_uid)
                    _refuse_arming_add(
                        launch_token,
                        recheck,
                        armed=armed,
                        stranded_uid=None if removed else added_uid,
                    )
    except QueueBackendError as exc:
        raise _http_error(exc) from exc

    returned_item = result.get("item")
    return _Enqueued(
        run_id=run_id,
        item=_public_item(returned_item) if isinstance(returned_item, dict) else None,
        armed=arming_add,
    )


async def _read_plan_registry() -> FacilityPlans:
    """The enqueue's one reading of the plan registry.

    `get_facility_plans()` re-scans the session-plan directory on every call,
    so it runs off the loop (`draft._resolve_plan_schema` states the house
    rule). A reading that fails refuses the enqueue: the arguments cannot be
    resolved without it, and a set the bridge did not resolve is never queued.
    The refusal is retryable, since the same request can succeed once the
    directory reads again.
    """
    from .plan_loader import get_facility_plans

    try:
        return await asyncio.to_thread(get_facility_plans)
    except Exception as exc:
        logger.warning("enqueue refused; the plan registry is unreadable: %s", exc)
        raise refusal(
            REASON_PLAN_REGISTRY_UNREADABLE,
            f"the plan registry could not be read, so nothing was queued: {exc}",
        ) from exc


def _resolve_item_args(
    spec: PlanSpec[Any] | None,
    plan_name: str,
    plan_args: Mapping[str, Any],
    *,
    external_worker: bool,
) -> dict[str, Any]:
    """The arguments the queued item carries: the complete set the plan runs with.

    Resolved by the plan's own model (`plan_fields.resolve_plan_args`), so the
    item states every parameter, defaults included, and the worker's own
    validation of it fills nothing. Two cases pass *plan_args* on as typed:
    *spec* is ``None`` (the name left the registry after the draft was made;
    the manager refuses a name outside its namespace), and an external-worker
    lane, where the facility's manager binds the item against its own plan
    signature and the bridge's model is not the judge.

    A set the model refuses is a 400 ``invalid_item``: the caller composed it
    and only the caller can correct it. ``field`` names the first field the
    model objected to, and is ``None`` for a rule over the set as a whole.
    """
    if spec is None or external_worker:
        return dict(plan_args)
    try:
        return resolve_plan_args(spec.schema, plan_args)
    except ValidationError as exc:
        error = exc.errors()[0]
        field = ".".join(str(part) for part in error["loc"]) or None
        reason = f"{field}: {error['msg']}" if field else error["msg"]
    except ValueError as exc:
        field, reason = None, str(exc)
    raise refusal(
        REASON_INVALID_ITEM,
        f"plan {plan_name!r} arguments are not valid: {reason}",
        plan=plan_name,
        field=field,
    )


def _added_item_uid(add_result: dict[str, Any]) -> str | None:
    """The server-assigned uid off an ``item_add`` response, if it carried one."""
    item = add_result.get("item")
    uid = item.get("item_uid") if isinstance(item, dict) else None
    return uid if isinstance(uid, str) and uid else None


async def _find_unanswered_add(
    backend: QueueBackend, run_id: str, unanswered: QueueUnavailableError, if_unknown: str
) -> dict[str, Any]:
    """Settle an add the manager did not answer by looking for its item.

    No answer does not mean no item: the manager can apply the add and answer
    after the client has stopped waiting. The item carries the run id this
    request minted, so the queue says which of the two happened.

    Returns:
        An add result whose ``item`` is the queued item: the add happened.

    Raises:
        QueueUnavailableError: *unanswered* itself, when the manager was read
            and holds no item with this run id. Nothing was added, so the
            caller releases the revision and may retry.
        HTTPException: ``enqueue_outcome_unknown`` when the manager could not
            be read either. The item may be queued, so the caller keeps the
            revision reserved, and a retry of it is refused.
    """
    try:
        landed = await backend.find_run_item(run_id)
    except QueueBackendError as exc:
        raise refusal(
            REASON_ENQUEUE_OUTCOME_UNKNOWN,
            f"The queue server did not answer the add of run {run_id}, and the queue "
            "could not be read to see whether the item arrived. Check the queue before "
            f"adding this plan again: {if_unknown}",
            run_id=run_id,
        ) from exc
    if landed is None:
        raise unanswered
    logger.warning("item_add for run %s got no answer, but the manager holds the item", run_id)
    return {"item": landed}


async def _remove_item_best_effort(backend: QueueBackend, uid: str | None) -> bool:
    """Undo an unarmed add the re-check refused. Never raises.

    Not an operator withdrawing work, so it appends nothing to the removal log:
    the item it drops is one this same request added moments earlier and the
    caller is told the enqueue was refused. A record of it would report a
    removal nobody made, of work nobody ever had.

    Returns True only when the item is verifiably gone. False means an
    unarmed item may remain in an armed queue — the lock guarantees no
    *bridge*-side start raced this add, so reaching that state implies an
    out-of-band actor. The refusal still stands; the caller puts
    ``item_left_behind`` on the wire so the stranded item has a witness
    beyond this log line.
    """
    if not uid:
        logger.error(
            "cannot undo an unarmed enqueue: the manager's add response carried no item_uid"
        )
        return False
    try:
        await backend.remove(uid)
    except QueueBackendError as exc:
        logger.error("failed to remove item %s after the arming re-check refused it: %s", uid, exc)
        return False
    return True


def _record_removal(action: str, owner: str | None, item: Any = None) -> None:
    """Append one withdrawal to the removal log. Never raises.

    Recording is what the deployment learns from a removal, not part of
    performing it: the manager has already dropped the item by the time this
    runs, and a log that could turn a delivered removal into an HTTP failure
    would be worse than a log with a gap in it. A failure is therefore a
    warning and the route answers success.
    """
    try:
        removal_log().append(action, owner, item)
    except Exception as exc:  # a record must not fail the write
        logger.warning("could not record a %s on the queue removal log: %s", action, exc)


async def _pending_items_best_effort(backend: QueueBackend) -> list[Any] | None:
    """The pending items as the manager holds them, or ``None`` if it did not say.

    Read for the removal log alone, so every failure answers ``None`` rather
    than raising: a clear that the manager will perform must not be refused
    because the list it is about to drop could not be listed first.
    """
    try:
        state = await backend.items()
    except QueueBackendError as exc:
        logger.warning("queue read before a clear failed, so the clear is recorded bare: %s", exc)
        return None
    items = state.get("items")
    return list(items) if isinstance(items, list) else None


@router.get("/queue/removals")
async def list_queue_removals() -> list[dict[str, Any]]:
    """The queue work that has been withdrawn, newest first.

    Reads the bridge's own log (`queue_removals.py`) and nothing else — the
    manager keeps no record of a removal, which is the whole reason this
    surface exists. Bounded by the log itself, so the response size does not
    grow with the deployment's age, and served without touching the manager,
    so it answers while the manager is down.
    """
    return removal_log().records()


@router.post("/queue/items/{uid}/move")
async def move_queue_item(uid: str, body: QueueMoveRequest) -> dict[str, Any]:
    """Move one queued item. Ungated: reordering pending work arms nothing.

    Held under ``_arming_lock`` all the same. Reordering arms nothing, but it
    does change the list a start is about to drain, and a start bound to a uid
    is only as good as the list staying put between its compare and its start.
    So the reorder waits for an arming decision in flight to finish, and a
    start that began after it sees it.
    """
    backend = _get_backend()
    try:
        async with _arming_lock:
            result = await backend.reorder(
                uid, pos_dest=body.pos_dest, before_uid=body.before_uid, after_uid=body.after_uid
            )
    except QueueBackendError as exc:
        raise _http_error(exc) from exc
    _notify_change()
    moved_item = result.get("item")
    return {
        "moved": True,
        "item": _public_item(moved_item) if isinstance(moved_item, dict) else None,
    }


@router.delete("/queue/items/{uid}")
async def remove_queue_item(
    uid: str,
    x_osprey_owner: str | None = Header(default=None, alias=OWNER_HEADER),
) -> dict[str, Any]:
    """Drop one queued item. Ungated: removing pending work arms nothing.

    Held under ``_arming_lock`` for the reason a move is: a removal changes the
    list a bound start named, so it may not land inside that start's critical
    section.

    Who asked is read from ``X-Osprey-Owner``, through `owner_from_header` and
    from nowhere else, exactly as an enqueue reads it — a name refused there
    costs the attribution and not the removal, and a missing header is the
    ordinary owner-less call. The record is appended after the manager has
    answered, so a refused or failed removal records nothing: this log says
    what happened to the queue, and a removal that did not happen is not it.
    """
    owner = owner_from_header(x_osprey_owner)
    backend = _get_backend()
    try:
        async with _arming_lock:
            result = await backend.remove(uid)
    except QueueBackendError as exc:
        raise _http_error(exc) from exc
    removed_item = result.get("item")
    _record_removal(ACTION_REMOVE, owner, removed_item)
    _notify_change()
    return {
        "removed": True,
        "item": _public_item(removed_item) if isinstance(removed_item, dict) else None,
    }


@router.post("/queue/start")
async def start_queue(
    body: QueueStartRequest | None = None, x_launch_token: str = Header(default="")
) -> dict[str, Any]:
    """Start draining the queue. Token-gated — this is the arming action.

    `verify_launch_token` runs before ANY state is touched (503
    ``launch_token_required`` unarmed, 403 ``launch_token_invalid`` mismatch).
    `ensure_environment_for_execute` runs next, OUTSIDE the lock: it refuses
    browse-only deployments outright (capability record on the wire) and brings the worker environment up when this deployment should be
    able to execute but the environment is closed — which can take tens of
    seconds on a cold worker, and opening an environment starts nothing, so
    holding the arming lock across it would only park every concurrent
    enqueue for no safety gain. The critical section — shared with the
    enqueue path so an unarmed add can never interleave between its status
    check and this start — is {idle check + interrupted-item check +
    session-plan re-check + start}, in that order:

    - a queue with a plan already in motion is refused outright (409
      ``manager_not_idle`` — see `_refuse_manager_not_idle`), which is also
      what makes the next check exhaustive;
    - every item the start would drain is checked for a ``result`` left by an
      earlier interruption (409 ``interrupted_item_in_queue`` — see
      `_refuse_interrupted_item`; this is what stops an emergency-aborted plan
      re-running by itself);
    - and re-checked for admissibility (`check_session_plans_ready`; one stale
      session plan refuses the whole start, all-or-nothing).

    Only then does the queue START, in two calls whose order is load-bearing:
    a ``queue_start`` for anything already waiting (the manager refuses a
    start on an empty queue, and an empty stopped queue is a legitimate thing
    to arm, so this call is skipped when nothing is pending), and THEN
    autostart on, so the manager keeps draining whatever arrives until a halt
    disarms it. Arming first would not work: the manager begins draining a
    non-empty queue the moment autostart flips on, and a ``queue_start``
    landing after that is refused as "RE Manager is busy". If the environment
    closes again in the gap, the manager refuses the start (409/503) —
    fail-closed either way.

    A caller may also bind the start to the queue it approved, by sending that
    queue's ``expected_plan_queue_uid`` (see `_refuse_queue_changed`). The uid
    is compared inside the same critical section, against a fresh
    ``status(reload=True)`` taken beside the ``items()`` read — and first, so a
    start naming a queue the manager no longer holds is refused before it costs
    a session-plan round trip. A start that names no queue makes no status read
    and is unbound: it arms whatever is queued now.

    What a matching uid certifies is the client's read ordering. Both read
    orders that hand a client a uid take the summary BEFORE the items
    (`get_queue` awaits ``status(reload=True)`` then ``items()``; `_frame_from`
    is handed the poller's summary and then reads items), so the uid a client
    holds is never NEWER than the list it rendered — only ever older. A stream
    frame also carries no uid at all unless its list was read. A uid
    that still matches therefore covers the list the approver looked at, and a
    uid that moved only between those two reads costs a 409 on a queue nobody
    changed — answered by re-reading and starting again.

    The compare is atomic against every other way this bridge changes the
    queue: starts, arming adds, and the move, remove and clear routes all take
    this same lock. So a start bound to a uid cannot interleave with a
    mutation — the list the compare accepted is the list ``backend.start()``
    drains, and a mutation arriving mid-start lands after it, against the
    queue the start produced.
    """
    _require_arming_token(x_launch_token, "starting the queue")
    backend = _get_backend()
    try:
        await backend.ensure_environment_for_execute()
        async with _arming_lock:
            # The approved queue, if the caller named one, before anything
            # else, with `reload=True` because a ~0.5 s cached uid could match a
            # queue that has already moved, which is the one direction of
            # staleness this check must not have.
            expected_uid = body.expected_plan_queue_uid if body is not None else None
            if expected_uid is not None:
                current_uid = (await backend.status(reload=True)).get("plan_queue_uid")
                if current_uid != expected_uid:
                    _refuse_queue_changed(expected_uid, current_uid)

            queue_state = await backend.items()

            # Nothing may already be in motion (see `_refuse_manager_not_idle`).
            # First, because everything below reasons about a queue that is not
            # moving: this is what makes the interruption check exhaustive
            # rather than merely likely.
            running_item = queue_state.get("running_item")
            if isinstance(running_item, dict) and running_item:
                _refuse_manager_not_idle(running_item)

            # An interrupted plan is still sitting in this queue (see
            # `_refuse_interrupted_item`). Checked before the session gate and
            # before the start, inside the same critical section, so the answer
            # cannot go stale between the look and the start.
            drained = list(queue_state.get("items") or [])
            for item in drained:
                if runs.is_requeued_after_interruption(item):
                    _refuse_interrupted_item(item)

            # Session-plan re-check over EVERY item this start would drain — a
            # queue holding one stale session plan does not start. One
            # allowed-plan round trip for the whole queue. The pending items ARE
            # the whole drain set here: a running item would already have been
            # refused above.
            names = [
                item["name"]
                for item in drained
                if isinstance(item, dict) and isinstance(item.get("name"), str)
            ]
            try:
                await check_session_plans_ready(names)
            except SessionPlanNotReadyError as exc:
                raise _session_refusal(exc) from exc

            result = await backend.start() if drained else {}
            await backend.autostart(True)
    except QueueBackendError as exc:
        raise _http_error(exc) from exc
    _notify_change()
    return {"started": True, "armed": True, "msg": str(result.get("msg") or "")}


@router.post("/queue/stop")
async def stop_queue(
    body: QueueStopRequest | None = None, x_launch_token: str = Header(default="")
) -> dict[str, Any]:
    """Stop the queue after the running item finishes.

    Deliberately asymmetric. A plain stop (``cancel`` false or absent) is
    ungated — halting is always allowed. ``cancel: true`` WITHDRAWS a pending
    stop and lets the queue keep draining toward hardware: that reverses a
    human's halt, which on a shared loopback port (see `security.py`'s threat
    model) is an arming action, so it requires the launch token exactly like
    a start (503 unarmed / 403 mismatch, before anything is touched).

    A plain stop DISARMS first: autostart is switched off before the manager
    is asked to stop after the running item, so nothing added meanwhile can
    start a fresh drain — and an idle armed queue, which has nothing to stop
    after, is simply disarmed. The manager's own refusal of a ``queue_stop``
    on a queue that is not running is therefore not a failed halt: the halt
    is the disarm, and the response says ``stop_pending: false``. Withdrawing
    a stop re-arms in the same order reversed (withdraw, then autostart on),
    so the queue an operator un-halted keeps draining past the current item.

    This route does NOT touch the item already in motion — that is
    `POST /queue/abort`.
    """
    cancel = bool(body.cancel) if body is not None else False
    if cancel:
        _require_arming_token(x_launch_token, "withdrawing a pending stop")
    backend = _get_backend()
    try:
        if cancel:
            result = await backend.stop(cancel=True)
            await backend.autostart(True)
            stop_pending = False
        else:
            await backend.autostart(False)
            try:
                result = await backend.stop()
                stop_pending = True
            except QueueRequestRejectedError as exc:
                # Nothing was running to stop after; the disarm above is the
                # whole halt. Said in the response, never dressed up as pending.
                logger.debug("queue_stop refused on a queue that is not running: %s", exc)
                result = {"msg": "The queue is not running; it is now disarmed."}
                stop_pending = False
    except QueueBackendError as exc:
        raise _http_error(exc) from exc
    _notify_change()
    return {"stop_pending": stop_pending, "armed": cancel, "msg": str(result.get("msg") or "")}


@router.post("/queue/abort")
async def abort_running_plan(
    x_osprey_owner: str | None = Header(default=None, alias=OWNER_HEADER),
) -> dict[str, Any]:
    """Abort the plan running RIGHT NOW. Completely ungated.

    The emergency halt, and the only OSPREY surface that stops a plan already
    moving hardware (`POST /queue/stop` halts the queue only after the running
    item finishes). No launch token, no capability check, no arming lock: this
    route declares no token header at all, so it cannot be gated by a later
    edit that adds one "for consistency", and it takes no body, so there is no
    parameter whose validation could refuse a halt.

    The composition — immediate pause, bounded poll for the paused state, then
    abort — lives in `QueueBackend.abort`, which documents why each step is
    where it is. Every outcome is machine-readable and honest about what did
    and did not happen:

    - 200 ``{aborted: true, abort_pending, paused_first, manager_state, msg}``.
      ``abort_pending`` true means the manager accepted the abort but was still
      active when the bridge stopped waiting for the run to end: the plan may
      still be running.
    - 409 ``nothing_running`` — no plan was under way (or it ended while the
      abort was being prepared). Nothing was stopped because there was nothing
      to stop.
    - 503 ``abort_pause_timeout`` — the Run Engine never paused, so NOTHING was
      aborted and the plan may still be running. Never dressed up as a halt.
    - 503 ``manager_unreachable`` — the manager did not answer at all.
    - 409 ``manager_not_configured`` — this deployment names no queue server;
      only an operator can fix that.
    - 409 ``queue_request_rejected`` — the manager refused the abort itself.

    WHERE THE ABORTED PLAN ENDS UP, which is not where the wording above might
    suggest: the queue is left stopped, but the ITEM is not discarded. Upstream
    records the run in history with ``exit_status: "aborted"`` AND pushes a copy
    of the item back to the FRONT of the queue under a new ``item_uid``, so an
    operator can decide whether to run it again. That is not configurable. Two
    consequences, both handled rather than hidden:

    - `GET /runs` reports that run as ``stopped``, not ``pending``, because
      `runs._queue_status` projects a queued item's own ``result`` through the
      history mapping — the requeued copy would otherwise shadow the history
      entry and publish a just-aborted plan as work still to come.
    - `POST /queue/start` REFUSES while such an item is in the queue (409
      ``interrupted_item_in_queue``), so the plan a human emergency-stopped
      cannot go back on the hardware without a fresh, explicit decision. The
      abort itself stays ungated; the arming action is where the ambiguity is
      resolved.

    The SSE poller is nudged as usual; an abort moves ``manager_state``,
    ``running_item_uid`` and the history keys, so the change reaches panels
    within one tick either way.

    WHO STOPPED IT is read from ``X-Osprey-Owner`` like every other queue
    write, and recorded once the manager has accepted the abort — a refused
    abort stopped nothing and records nothing. WHAT was stopped comes back as
    ``stopped_item``, which `QueueBackend.abort` reads between the pause and
    the discard, where the hardware is already held and nothing can be delayed
    but the unwind. Nothing on this route precedes the pause.

    ``stopped_item`` is the manager's own object and still carries the plan's
    arguments and the reserved owner kwarg, so it is popped off before the
    result becomes the response body: it feeds the record and reaches no
    client. The response shape is the one `queue_relay` and the panels already
    read, unchanged.
    """
    owner = owner_from_header(x_osprey_owner)
    backend = _get_backend()
    try:
        result = await backend.abort()
    except QueueBackendError as exc:
        # Even a refusal changed nothing but may have moved the manager (a
        # pause can land before the plan ends); let the poller re-read.
        _notify_change()
        raise _http_error(exc) from exc
    stopped_item = result.pop("stopped_item", None)
    _record_removal(ACTION_ABORT, owner, stopped_item)
    # The stopped run's draft revision may now be added again unchanged.
    await draft.record_abort(run_id_of(stopped_item) if isinstance(stopped_item, dict) else None)
    # The manager disarms itself when a plan is aborted; this is the same
    # disarm said explicitly, so the requeued copy of the aborted plan cannot
    # be picked up by an autostart the manager had not yet cleared. Best
    # effort: the abort above is the halt, and it has already happened.
    try:
        await backend.autostart(False)
    except QueueBackendError as exc:
        logger.warning("could not disarm the queue after the abort: %s", exc)
    _notify_change()
    return result


@router.delete("/queue/items")
async def clear_queue_items(
    x_osprey_owner: str | None = Header(default=None, alias=OWNER_HEADER),
) -> dict[str, Any]:
    """Drop every PENDING item. Ungated: removing pending work arms nothing.

    The running item, if any, is untouched — halting it is `POST /queue/abort`.

    Held under ``_arming_lock`` for the reason a move and a removal are: an
    emptied queue is the largest change a bound start's named list can undergo,
    and it may not land inside that start's critical section.

    The manager's own reply to a clear names nothing it dropped, so the items
    are read INSIDE the lock, immediately before the clear, and the removal log
    gets one record per item — a clear reads as the several withdrawals it is,
    not as one event whose contents an operator has to reconstruct. The lock is
    what makes that read honest: every bridge-side add, move, remove and start
    waits behind it, so nothing this bridge does can change the list between
    the read and the clear. A read the manager refuses costs the detail and not
    the clear: one record is then written naming the action alone.
    """
    owner = owner_from_header(x_osprey_owner)
    backend = _get_backend()
    try:
        async with _arming_lock:
            dropped = await _pending_items_best_effort(backend)
            result = await backend.clear()
    except QueueBackendError as exc:
        raise _http_error(exc) from exc
    if dropped is None:
        _record_removal(ACTION_CLEAR, owner)
    else:
        for item in dropped:
            _record_removal(ACTION_CLEAR, owner, item)
    _notify_change()
    return {"cleared": True, "msg": str(result.get("msg") or "")}


@router.delete("/history")
async def clear_history() -> dict[str, Any]:
    """Drop every completed run from the manager's history. Ungated: arms nothing.

    The running item and the pending queue are untouched. The runs' data stays
    in Tiled — this forgets the manager's record of them, nothing more. The
    OSPREY-side removals (`DELETE /runs/{id}`) are emptied with it, since the
    entries they masked are gone. So is the queue removal log, for the reason
    that makes this route worth pressing: it empties the history an operator is
    looking at, and a panel that listed withdrawn work beside the completed runs
    would go on listing it after the list was cleared.
    """
    backend = _get_backend()
    try:
        result = await backend.clear_history()
    except QueueBackendError as exc:
        raise _http_error(exc) from exc
    removed_runs().clear()
    removal_log().clear()
    _notify_change()
    return {"cleared": True, "msg": str(result.get("msg") or "")}


@router.get("/queue/events")
async def queue_events() -> StreamingResponse:
    """SSE stream of queue changes: a hello snapshot on connect, then live frames.

    Frame types: ``hello`` (full snapshot, once on connect) and ``queue``
    (full snapshot on every detected change — the poller diffs the status
    summary, so every add/move/remove/start/stop/history append yields one
    frame). Bridge-side mutations wake the poller immediately; out-of-band
    changes (the manager draining the queue) surface within one poll tick
    (~1 s). A frame whose list could not be read, or was read from another
    queue than its status, says ``available: false`` with no
    ``plan_queue_uid``; the list follows as soon as it is read. Heartbeats and
    the disconnect-on-overflow slow-consumer policy are exactly `draft.py`'s.
    """
    subscriber, hello = await _subscribe()

    async def _generate():
        try:
            yield _format_sse(hello)
            while True:
                try:
                    frame = await asyncio.wait_for(subscriber.get(), timeout=_HEARTBEAT_INTERVAL_S)
                except TimeoutError:
                    yield ": heartbeat\n\n"
                    continue
                if frame is _DISCONNECT:
                    break
                yield _format_sse(frame)
        finally:
            await _unsubscribe(subscriber)

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
