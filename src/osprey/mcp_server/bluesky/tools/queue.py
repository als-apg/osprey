"""MCP tools: the agent's side of the bridge's plan queue.

The queue is either ARMED or STOPPED. ``queue_add`` puts the pinned draft into
the queue — on an armed queue that runs it at once, on a stopped queue it
waits — and ``queue_start`` arms a stopped queue, which runs everything waiting
and everything added after. Either halt disarms it. Whichever call sends a plan
toward the machine is the armed one, so the arming gate sits there rather than
on composition, and composing a draft never needs anything.

==========================  =================================================
Tool                        Bridge endpoint
==========================  =================================================
queue_status                GET    /health   (capability record)
queue_list                  GET    /queue
queue_add                   POST   /queue/items
queue_start                 POST   /queue/start
queue_stop                  POST   /queue/stop
queue_remove                DELETE /queue/items/{uid}
==========================  =================================================

``stop_run`` (``tools/stop.py``) completes the halting surface with
``POST /queue/abort`` — the emergency stop for a plan already in motion. It
lives in its own module but shares this one's refusal relay and hint table, so
the two answer the same bridge code the same way.

**Arming.** Two operations can put hardware in motion. Two local safety layers
guard them, both enforced BEFORE any HTTP call — but only the first is carried
everywhere:

1. The write verdict for the control target the BOUND LANE serves
   (``osprey_connectors.posture_store.execution_verdict``), the one verdict every
   OSPREY write path shares: a read-only run, the deployment's tier, the session's
   hold, the target,
   the owner, the record and the owner's switch, in one order, first refusal
   wins. It is the same verdict ``ControlSystemConnector``'s reference monitor
   asks, so the queue agrees with every other write path about which machines
   may be written. A refusal is the verdict's phrase
   (``osprey_connectors.refusals.refusal_phrase``), which says who can lift it
   and names no config key. Asked fresh on every call, never cached, so a
   hook-bypassed invocation carrying a valid launch token is still refused and
   a switch turned off reaches the next call. Per target is the point of it: a
   deployment whose real machine is switched off still runs plans on its
   simulator lane, and the lane a call binds to is what decides which verdict
   applies to it.
2. A client-side launch-token presence check, so an unarmed server refuses
   locally with no network call.

3. A control-target check, on ``queue_add`` and ``queue_start`` only. A
   deployment's plan lane is wired at build time to one control target, while
   the deployment can be switched to the other one at run time
   (``control_target_set``). Queuing or starting a Bluesky PLAN while the two
   disagree would run it against a machine the deployment is not pointed at. This
   layer is enforced HERE rather than at the bridge because this login's target
   is host state: a bridge serves its lane's target and never learns which
   target the deployment is on. Halting is never gated by it, for the same reason
   it is never gated by the kill switch.

   What that check DOES depends on how many lanes the deployment renders, and
   the lane count is the only branch point (see ``bluesky/lanes.py``):

   * **One lane** — every deployment until ``bluesky.second_lane`` is opted
     into. There is no other lane to route to, so a switched session is refused
     outright: the blanket refusal this module has always carried, unchanged.
   * **Two lanes** — one per control target. The switch stops being a refusal
     and becomes an ADDRESS: the operation is routed to the lane serving the
     deployment's target, ``queue_add`` returns the lane it bound the item to, and
     ``queue_start`` must name that lane and is refused when it no longer
     matches the active one (a session that switched between the add and the
     start). It still refuses when NO single rendered lane serves the session's
     target, which is a misrendered deployment rather than a switch.

   Both branches come out of one resolved fact — ``LaneSituation.active``, the
   lane whose target equals the session's — so the refusal and the routing
   decision can never drift apart.

``queue_start`` binds its lane FIRST, carries layer 1 for that lane's target
unconditionally, and then delegates the token decision to the bridge: it posts
with its launch token when it holds one and with no token header when it does
not, and the bridge answers for itself: ``launch_token_required`` when it has
no token configured, ``launch_token_invalid`` when the caller's is missing or
does not match. That order is the contract — lane binding, then posture, then token —
and it is forced rather than chosen: there is no target to read a posture for
until the lane is bound, so a two-lane deployment that named no lane hears
``lane_required`` before anything else. Keeping the token verdict in one place
is equally deliberate — a local presence check would let the agent hear a
different answer from the tool than the bridge would have given.

``queue_add`` is armed only *sometimes* — enqueuing onto an idle queue moves
nothing, while enqueuing onto a queue that is already draining hands the item
straight to hardware — so it too binds its lane, reads layer 1 for that lane's
target, and then attaches the launch token to the request only when that target
is armed, leaving the bridge (which alone knows the manager's live state, under
a lock, with a post-add re-check) to decide whether this particular enqueue
needed it. A deployment whose lane is unarmed therefore keeps composing queues
and is refused exactly at the point where composing would become executing.

``queue_stop`` inverts the asymmetry: a plain stop is ungated in every layer
because halting is always allowed, while ``cancel=True`` withdraws a human's
pending halt and is gated like a start — it is the one operation that carries
layer 2. Its layer 1 is the UNION over the targets this deployment's RENDERED
LANES serve, rather than one lane's answer, because a withdrawal is addressed
to whichever lane is actually draining and that lane is found by asking the
bridges, over the network, after this local gate has had to decide. The
per-lane half is layer 2, which is per lane by construction: the launch token
is.

**Refusals are relayed, never rewritten.** Every refusal the bridge issues is
an HTTP 4xx/5xx whose ``detail`` is ``{"code", "detail", ...extras}``, where
``code`` is the machine-readable branch key. These tools surface the bridge's
``code`` as the envelope's ``error_type``, its sentence as the
``error_message``, and the entire detail object — including extras like
``capability``, ``manager_state``, ``revision``, ``plan`` and
``item_left_behind`` — as ``details``. Nothing is reworded or reclassified: a
tool that renamed a refusal would put the agent and the panel on different
vocabularies for the same event. The only envelopes minted here are the three
local refusals (``writes_disabled``, ``launch_token_invalid``,
``control_target_mismatch``), the two approval-record refusals
(``approval_missing``, ``approval_config_invalid``) and a last-resort ``bluesky_bridge_error`` for a
bridge response that carried no structured detail at all.

**The refusal vocabulary is declared once, in the bridge.** Every code, with
its status and ``retryable``, is a key of ``REFUSAL_REASONS`` in
``osprey.services.bluesky_bridge.queue_backend``, which pulls in
``bluesky-queueserver-api`` and the runner wiring; importing it would break this
server's standing invariant of making no bluesky/ophyd/tiled imports (see
``bluesky/server.py``). These tools pass the whole capability record through
and look a code up only to choose hints (:func:`_code_of`). The two launch-token
codes, ``launch_token_required`` and ``launch_token_invalid``, are imported from
``osprey.utils.launch_token``, the one check every arming service shares.
:data:`REASON_CONTROL_TARGET_MISMATCH` (``control_target_mismatch``) is spelled
here and pinned equal to the constant in ``queue_backend.py`` by
tests/services/test_single_lane_switch_refusal.py::test_the_tool_modules_reason_code_is_the_queue_backend_constant.
``_REFUSAL_HINTS`` is keyed on the two imported launch-token constants, on
:data:`REASON_CONTROL_TARGET_MISMATCH` and otherwise on string literals, all
pinned as a subset of ``REFUSAL_REASONS`` by
tests/mcp_server/bluesky/test_queue_tools.py::test_every_hint_row_is_a_declared_refusal_code.
The docstrings below name the codes as prose, for the agent reading them.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
import time
from typing import Annotated, Any, NoReturn

import anyio
from fastmcp.exceptions import ToolError
from pydantic_core import core_schema

from osprey.audit.posture import posture_session
from osprey.bluesky_bridge_connection import unwrap_bridge_conflict_detail
from osprey.mcp_server.bluesky.lanes import (
    LANE_ONE,
    REASON_LANE_MISMATCH,
    REASON_LANE_REQUIRED,
    REASON_UNKNOWN_LANE,
    Lane,
    LaneSituation,
    compose_lane_capability,
    discover_lanes,
    lane_roster,
    resolve_lane_situation,
)
from osprey.mcp_server.bluesky.server import mcp
from osprey.mcp_server.bluesky.server_context import (
    _http_delete_json,
    _http_get_json,
    _http_post_json,
    _with_owner,
    bridge_error_message,
    get_server_context,
)
from osprey.mcp_server.control_system import target_state
from osprey.mcp_server.control_system.target_banner import (
    TargetSituation,
    baseline_refusal,
)
from osprey.mcp_server.errors import make_error
from osprey.mcp_server.http import notify_agent_activity_async
from osprey.utils.launch_token import LAUNCH_TOKEN_INVALID, LAUNCH_TOKEN_REQUIRED
from osprey.utils.session_hold_api import execution_verdict, refusal_detail
from osprey_connectors import posture_store

# The capability reason code for "the deployment is on a control target
# its single plan lane does not serve". Defined as a constant in
# `osprey.services.bluesky_bridge.queue_backend` beside the codes the bridge
# mints; spelled again here because this module may not import that one (see
# the module docstring), and pinned equal to it by
# `tests/services/test_single_lane_switch_refusal.py`.
#
# Deliberately NOT `target_banner.BASELINE_REFUSAL_ERROR_TYPE`, which is the
# generic "you are switched away" category every baseline-pinned holder refuses
# with. The queue surface has its own machine-readable vocabulary — the
# capability reason codes — and panels, the JS queue client and the MCP tools
# all branch on THAT. A queue refusal that arrived under a code outside the
# vocabulary would fall through every consumer's capability branch. The wording
# is shared with the phoebus refusal all the same, because a user meets the same
# fact in both places.
REASON_CONTROL_TARGET_MISMATCH = "control_target_mismatch"

logger = logging.getLogger("osprey.mcp_server.bluesky.tools.queue")

# Who is speaking in the refusal. A deployment renders exactly one plan lane,
# bound at build time to one control target; serving both takes a second lane,
# which is an opt-in deployment change.
_LANE_SUBJECT = "This deployment's single Bluesky plan lane"

# Remediation guidance per bridge refusal code, kept in one table so every
# tool answers the same code with the same next step. Codes absent here get
# the tool's own generic hints — an unknown code is relayed, never dropped.
# A row states the remedy only: whether retrying can help is the refusal's own
# `retryable`, which `_relay_refusal` turns into `_RETRY_HINT`.
_REFUSAL_HINTS: dict[str, list[str]] = {
    LAUNCH_TOKEN_INVALID: [
        "This operation arms hardware motion and needs the bridge's launch token, "
        "which this agent does not hold here — this deployment either withholds it "
        "or the token this agent holds does not match the bridge's.",
        "Hand the action to the operator: they can arm the queue from the BLUESKY "
        "queue panel. A launch token reaches this agent only from the operator; "
        "do not go looking for one.",
    ],
    LAUNCH_TOKEN_REQUIRED: [
        "This operation arms hardware motion, and the bridge has no launch token "
        "configured at all, so nobody can arm it through this route.",
        "Hand the action to the operator: they can arm the queue from the BLUESKY "
        "queue panel. Setting a launch token for the deployment is operator work, "
        "not yours — do not go looking for one.",
    ],
    "stale_draft_revision": [
        "The draft changed after you pinned this revision; re-read it with get_draft "
        "and add the revision it reports now.",
    ],
    "draft_revision_already_launched": [
        "This revision was already queued. To queue a changed plan, edit the draft with "
        "set_draft and add the new revision.",
        "After stop_run aborted this revision's run, add the same revision again; no "
        "draft edit is needed. If details.item_uid is set, the aborted item is still in "
        "the queue or running: remove it with queue_remove first.",
    ],
    # Raised by queue_add's device pre-check and by validate_plan's. The name
    # is wrong, not the draft — so the hint must NOT send the agent back to
    # re-read a revision that was never the problem; it points at the device
    # list and at the place the name was supplied.
    "unknown_device": [
        "A device name is not one this worker built. Call list_devices with a prefix "
        "for the names it has, then correct the name where you supplied it: in "
        "validate_plan's sample_args, then validate again; or with set_draft (a new "
        "revision), then add that revision.",
        "The error's details carry available_devices when the worker's namespace fits "
        "one page; a larger namespace reports available_count and available_devices_url "
        "instead. Either way, list_devices is what reads the names — pick one from "
        "there rather than guessing a spelling or a nearby name.",
    ],
    # The item as composed is not one the plan accepts: its staged arguments
    # are the fix, and a corrected draft is a new revision.
    "invalid_item": [
        "The staged arguments are not a valid set for the plan; details.field names the "
        "first parameter it objected to, or is null for a rule over the whole set. Correct "
        "the draft with set_draft, which mints a new revision, then add that revision.",
    ],
    # The bridge could not read its plans, so it judged nothing: the draft is
    # not the fault and its revision is still unused.
    "plan_registry_unreadable": [
        "The bridge could not read its plan registry, so nothing was queued. The draft "
        "needs no change and its revision is still unused.",
    ],
    "session_plan_unvalidated": [
        "Session plans need a current passing validation; run validate_plan on the plan "
        "and add it again once it passes.",
    ],
    "session_plan_not_in_namespace": [
        "The validated plan is not loaded in the worker's namespace; re-run validate_plan "
        "so the validated file is uploaded, then add it again.",
    ],
    "browse_only_connector": [
        "This deployment cannot execute plans, so the queue never accepts items.",
        "The capability detail in this error names the exact command that flips it.",
    ],
    "unsupported_connector": [
        "This deployment's control-system connector cannot execute plans; the capability "
        "detail explains what would be needed.",
    ],
    "config_unreadable": [
        "The bridge could not read the project config to determine what it may execute; "
        "this needs an operator.",
    ],
    # Minted locally by `_check_control_target`, which names both
    # targets. This static entry is the fallback for the same code arriving
    # from a lane-aware bridge, so the two answers stay the same shape.
    REASON_CONTROL_TARGET_MISMATCH: [
        "This login is on a control target its plan lane does not serve, so a "
        "Bluesky PLAN queued here would run somewhere else.",
        "Switch the deployment back to its default target with control_target_set, or do "
        "this work with the control-system tools, which follow this login's target.",
    ],
    "manager_not_configured": [
        "No queue manager is deployed for this bridge; this needs an operator.",
    ],
    "manager_unreachable": [
        "The queue manager did not answer; it may be starting up.",
    ],
    "enqueue_outcome_unknown": [
        "The queue manager did not answer the add and the queue could not be read; "
        "the plan may already be queued.",
        "Read the queue with queue_list and look for an item whose meta.osprey_run_id is "
        "details.run_id, and ask get_run for that run id, before adding again.",
    ],
    "environment_unavailable": [
        "The worker environment could not be brought up.",
    ],
    "queue_request_rejected": [
        "The queue manager answered and refused; read the detail for what it objected to.",
    ],
    # Abort-path codes (stop_run). Shared table so the abort tool answers a
    # code the same way every other queue tool does.
    "nothing_running": [
        "Nothing was stopped because nothing was running — that is the answer, not a "
        "failure. Check queue_list for what the manager is actually doing.",
    ],
    "abort_pause_timeout": [
        "NOTHING WAS ABORTED and the plan may still be running — report that plainly "
        "and immediately; never describe this as a halt.",
        "If the abort does not take, the human needs whatever out-of-band means their "
        "facility provides, now.",
    ],
    # Raised by queue_start when a plan is already in motion. Not a failure of
    # anything the agent did — the queue is simply already doing the thing
    # queue_start asks for — so the hint points at waiting, not at remediation.
    "manager_not_idle": [
        "A plan is already running, so there is nothing for a start to do — the queue "
        "will move on to the next item by itself when this one finishes.",
        "Poll queue_list to follow it. Only if the human wants the plan in motion "
        "STOPPED is there an action here, and that is stop_run, not another start.",
    ],
    # Raised by queue_start when the queue moved between the approval prompt
    # and the call it authorized. The remediation is deliberately NOT "read the
    # uid the refusal carries and start again with that one": the token exists
    # to name a list a HUMAN looked at, and re-quoting the bridge's current uid
    # would hand the start a binding nobody was ever shown.
    "queue_changed_since_approval": [
        "NOTHING STARTED. An item was added, removed or re-ordered between the "
        "approval prompt and this call, so the queue this start would have run is "
        "not the queue that was approved.",
        "Re-read it with queue_list and tell the human what the queue holds NOW — "
        "naming what changed if you can see it — then start again, which puts a "
        "fresh prompt in front of them.",
        "Never quote the uid this refusal reports: it would arm a queue no human has looked at.",
    ],
    # Raised by queue_start, but caused by an earlier interruption — which is
    # why the remediation is a HUMAN choice rather than anything to retry.
    # The removal tool exists precisely for this recovery, and it is
    # approval-gated: calling it is what puts the choice in front of the human,
    # so the hint sends the agent there rather than to a dead end.
    "interrupted_item_in_queue": [
        "A plan that already ran and was interrupted (aborted, halted, or failed) is "
        "back at the front of the queue — the queue server puts it there so a human "
        "can decide what to do with it. Starting now would re-run it.",
        "Removing that queued copy is the ONLY thing that unblocks the queue: the "
        "bridge re-reads the queue on every start and refuses while the copy is there.",
        "Name the plan and its exit status from this error, then remove the copy with "
        "queue_remove(uid=<details.item_uid>) — the removal is approval-gated, so the "
        "human decides at that prompt. Only if they want the plan to run again, add "
        "the draft with queue_add and start the queue. A revision whose run stop_run "
        "aborted is accepted again unchanged; otherwise edit the draft first.",
    ],
}


def _lane_verdict(lane_target: str | None) -> posture_store.WriteVerdict:
    """The write verdict for ONE lane's control target, read fresh on every call.

    *lane_target* is the target the bound lane declares
    (:attr:`~osprey.mcp_server.bluesky.lanes.Lane.target`), so a deployment that
    renders two lanes gets two answers: switching the simulator on does not arm
    the real machine, and a real machine left off does not stop plans running
    on the simulator. ``None``, a lane that declares no target, is asked as
    it is: the verdict refuses it ``target_unknown``, after the terms that name
    no machine (a read-only run, a tier that allows nothing, a held session),
    so an unknown target never masks those.

    Asks the ONE verdict every OSPREY write path shares, with the session's hold,
    :func:`osprey_connectors.posture_store.execution_verdict`, over the deployment's
    ``control_system`` section, with the owner left to the verdict's own ladder
    (:func:`~osprey_connectors.posture_store.current_owner`). So the queue's
    arming gate refuses for the same reason, in the same order, as the
    connector's reference monitor, the executor's gate and the PreToolUse hook:
    a read-only run, a tier that allows nothing, a held session, a target this deployment does
    not know, an owner it cannot name, a record it cannot read, a switch that
    is off.

    Deliberately NOT cached on the BridgeContext singleton — the whole point is
    a fresh read on every call, so a hook-bypassed invocation holding a valid
    launch token is still refused, and a switch turned off reaches this server
    at its next arming call.

    Never raises. ``execution_verdict`` never raises by contract; reading the
    section can, and a verdict that cannot be reached
    refuses as ``record_unavailable``.
    """
    try:
        from osprey_connectors.config import get_config_value

        section = get_config_value("control_system", {})
        return execution_verdict(section, lane_target)
    except Exception:  # unknown posture must not arm hardware
        logger.warning("Write verdict for lane target %r could not be reached", lane_target)
        return posture_store.WriteVerdict(
            allowed=False, reason="record_unavailable", target=lane_target, kind=None
        )


#: The verdict's refusals that do not depend on the machine a write lands on,
#: in :func:`osprey_connectors.posture_store.execution_verdict`'s order.
_MACHINE_FREE_REFUSALS = frozenset({"readonly_run", "tier_never", "session_held"})


def _halt_lane_target(halt_lane: str | None) -> str | None:
    """The control target the lane a halt is addressed to serves, or ``None``.

    *halt_lane* is :func:`resolve_halt_lane`'s answer. A lane key is looked up
    among the lanes this deployment RENDERS; ``None`` — the single-lane answer —
    maps to the one lane there is. ``None`` comes back when nothing maps: a key
    no rendered lane carries, or ``None`` on a deployment that renders more than
    one lane. The caller refuses then, because a withdrawal whose machine cannot
    be named cannot be given that machine's verdict.

    Never raises: a config that cannot be read maps nothing.
    """
    try:
        lanes = discover_lanes()
    except Exception:
        logger.debug("Could not map the halt lane %r to a target", halt_lane, exc_info=True)
        return None
    if halt_lane is None:
        return lanes[0].target if len(lanes) == 1 else None
    for lane in lanes:
        if lane.key == halt_lane:
            return lane.target
    return None


def _refusal_text(verdict: posture_store.WriteVerdict) -> tuple[str, str]:
    """The verdict's reason, and the phrase an operator reads for it.

    A refused verdict always carries a reason; ``record_unavailable`` stands in
    for one that somehow does not, so a refusal is never worded as nothing.
    """
    from osprey_connectors.refusals import refusal_phrase

    reason = verdict.reason or "record_unavailable"
    phrase = refusal_phrase(reason, verdict.kind)
    return reason, refusal_detail(phrase, verdict) or phrase


def _refuse_writes_disabled(
    refused: str, verdict: posture_store.WriteVerdict, *, lane: str | None = None
) -> NoReturn:
    """The local write-verdict refusal: the verdict refused, so this arms nothing.

    The message ends with the verdict's refusal text
    (:func:`osprey_connectors.refusals.refusal_text`: the phrase, which says who
    can lift the refusal, then the ``[osprey-refusal: <reason>]`` trailer) and
    names no config key, file or command: every reason the verdict can give is
    lifted by a person (the chip, the deployment admin), never by an edit the
    agent could attempt. ``details`` carries the reason and the target the
    verdict was asked about, and the lane when one was bound, so a caller
    branches on the reason rather than on the wording.
    """
    from osprey_connectors.refusals import refusal_text

    reason, _phrase = _refusal_text(verdict)
    make_error(
        "writes_disabled",
        refusal_text(
            reason,
            verdict.kind,
            detail=refusal_detail(f"{refused} was refused before reaching the bridge.", verdict),
        ),
        [
            f"Hand the action to the operator, who can perform {refused} from the "
            f"BLUESKY queue panel.",
        ],
        details={"reason": reason, "target": verdict.target, "lane": lane},
    )


def _require_approval_record(tool: str, *, lane: str | None) -> None:
    """Refuse an arming call its approval prompt left no record of.

    Stage 1 of approval
    (:func:`~osprey.mcp_server.approval_record.require_approval_record`): where
    *tool* is ask-capable (:func:`~osprey.cli.build_posture_check.ask_capable`
    — always for a governed tool, whatever ``approval.*`` says), the call runs
    only on the ask stamp the approval hook filed for it, whichever approver
    filed it (``human`` at ``asked``, ``write_switch`` at ``allowed``), so a
    call that reached this server without
    passing the prompt is refused here before the bridge is called. The rendered
    ``config.yml`` is read fresh on every call, as the verdict is. The refusal's
    ``error_type`` is the record's (``approval_missing`` or
    ``approval_config_invalid``) and its message the record's sentence.
    """
    from osprey.mcp_server.approval_record import require_approval_record
    from osprey_connectors.workspace import load_osprey_config

    refusal = require_approval_record(tool, load_osprey_config())
    if refusal is None:
        return
    make_error(
        refusal.error_type,
        f"{refusal.message} {tool} was refused before reaching the bridge.",
        [
            f"Call {tool} again so the approval prompt can ask the human, or hand the "
            f"action to the operator on the BLUESKY queue panel.",
        ],
        details={"lane": lane},
    )


def _refuse_unarmed(tool: str) -> NoReturn:
    """The local no-token refusal, raised before any network call.

    Uses the code the bridge answers a missing token with,
    ``launch_token_invalid``, so the agent branches on one name whether the
    missing token is caught here or at the bridge.

    ``queue_stop(cancel=True)`` is the sole caller. ``queue_start`` no longer
    refuses here: it posts to the bridge with no token header and relays the
    bridge's own answer.

    The wording states the situation without settling it. A missing token means
    this deployment did not grant one to this agent — which may be deliberate,
    or may be a misconfiguration — so the refusal points at the operator and
    never at config surgery, without telling the agent which of the two it is.
    """
    make_error(
        LAUNCH_TOKEN_INVALID,
        f"This Bluesky MCP server holds no launch token, so {tool} is refused "
        f"client-side before contacting the bridge. This deployment either withheld "
        f"the token from this agent or has none configured; only the operator can "
        f"say which, and only they can change it.",
        [
            f"Ask the operator to perform this from the BLUESKY queue panel — "
            f"{tool} is an arming action reserved for the launch-token holder.",
            "A launch token reaches this agent only from the operator; do not go looking for one.",
        ],
        details={"code": LAUNCH_TOKEN_INVALID},
    )


def _check_control_target(action: str, lanes: LaneSituation) -> None:
    """Refuse *action* unless this login is on the target this lane serves.

    The SINGLE-LANE branch, and only that one — a deployment with two lanes
    routes instead of refusing (see :func:`_bind_lane`).

    The message and the first two suggestions come from the shared
    baseline-pinned wording (``target_banner``), so this refusal and the
    ``phoebus_drive`` one read as the same fact rather than as two unrelated
    problems. What is added here is the part specific to the plan stack: a
    second lane is a deployment change, so there is nothing to retry and nothing
    for the agent to fix.

    ``details`` carries the capability record this server composes from the
    state file — the bridge cannot compose it, since it never learns the control
    target — in the same ``{"code", "detail", "retryable", "capability"}`` shape every other
    queue refusal arrives in, so a consumer branching on ``details.code``
    handles this one without a special case.

    Returns normally — permitting the operation — only when the lane is active:
    the machine its wiring reaches, as the build declared it, is this
    login's target. Every way this login's target can fail to be
    readable (no state file, a corrupt one, one owned by another session)
    reads as the baseline, as ``target_banner`` collapses it. A lane wired to
    another machine than the baseline, or to none the build could name, is
    refused even when nothing has switched: a plan would run elsewhere than
    where the session is.

    Args:
        action: What is being refused, as a capitalised noun phrase, e.g.
            ``"Queuing a Bluesky PLAN"``.
        lanes: The rendered lane and the session/baseline pair, resolved once
            by the caller so the refusal and the routing decision read the same
            facts.
    """
    refusal = _single_lane_refusal(action, lanes)
    if refusal is None:
        return
    message, suggestions = refusal
    situation = lanes.target_situation
    lane = lanes.lanes[0]
    make_error(
        REASON_CONTROL_TARGET_MISMATCH,
        message,
        [
            *suggestions,
            "Retrying changes nothing and no token is involved: serving both targets at "
            "once needs a second plan lane, which only an operator can add to the "
            "deployment.",
        ],
        details={
            "code": REASON_CONTROL_TARGET_MISMATCH,
            "detail": message,
            "control_target": situation.control_target,
            "default_target": situation.default_target,
            "retryable": False,
            "capability": {
                "can_execute": False,
                "reason": REASON_CONTROL_TARGET_MISMATCH,
                "detail": message,
                "retryable": False,
                "lane": lane.key,
                "lane_target": lane.target,
            },
        },
    )


def _single_lane_refusal(action: str, lanes: LaneSituation) -> tuple[str, list[str]] | None:
    """Message and suggestions refusing *action* on the one lane, or ``None`` when it is active.

    A lane on the baseline, with the session switched away, gets the shared
    baseline-pinned wording; a lane wired elsewhere gets :func:`_off_wiring_refusal`.
    """
    if lanes.active is not None:
        return None
    situation = lanes.target_situation
    lane = lanes.lanes[0]
    if lane.target == situation.default_target:
        refusal = baseline_refusal(_LANE_SUBJECT, action, situation)
        if refusal is not None:
            return refusal
    return _off_wiring_refusal(action, lane, situation)


def _off_wiring_refusal(
    action: str, lane: Lane, situation: TargetSituation
) -> tuple[str, list[str]]:
    """The refusal for a single lane wired elsewhere than the deployment's baseline.

    Names the machine the lane's wiring reaches, or says the build named none,
    and the target the session is on.
    """
    if lane.target is None:
        message = (
            f"{action} is refused: the {lane.key!r} plan lane has no Channel Access "
            f"address in this deployment, so the machine it would run plans on is not "
            f"known. This session is on the '{situation.control_target}' target."
        )
        return message, [
            "Hand it to the operator: the lane needs a machine to address, which is a "
            "deployment change.",
        ]
    message = (
        f"{action} is refused: the {lane.key!r} plan lane runs plans on the "
        f"'{lane.target}' target, and this session is on the "
        f"'{situation.control_target}' target."
    )
    return message, [
        f"Switch to the lane's machine first: control_target_set(target='{lane.target}').",
    ]


def _lane_details(code: str, message: str, situation: LaneSituation) -> dict:
    """The details object every lane refusal carries.

    Same ``{"code", "detail", "retryable", "capability"}`` shape as every other queue
    refusal — so a consumer branching on ``details.code`` and rendering
    ``capability.detail`` needs no special case — plus the lane board:
    ``lanes`` (every rendered lane, its target, and whether it is active) and
    ``active_lane``. Whoever reads the refusal can then see WHY it happened
    without a second call.
    """
    return {
        "code": code,
        "detail": message,
        "control_target": situation.control_target,
        "default_target": situation.default_target,
        "lanes": lane_roster(situation),
        "active_lane": situation.active.key if situation.active else None,
        "retryable": False,
        "capability": {"can_execute": False, "reason": code, "detail": message, "retryable": False},
    }


def _refuse_unknown_lane(requested: str, situation: LaneSituation) -> NoReturn:
    """The named lane is not one this deployment renders.

    Refused rather than served from lane 1: answering about a different machine
    than the one asked about is the confusion the lane axis exists to remove.
    """
    rendered = ", ".join(f"{lane.key!r} ({lane.target})" for lane in situation.lanes)
    message = (
        f"{requested!r} is not a Bluesky plan lane this deployment renders. It renders {rendered}."
    )
    make_error(
        REASON_UNKNOWN_LANE,
        message,
        [
            "A lane id is not a control target name: pass the lane get_draft, set_draft "
            "or queue_add reported in its own lane field.",
            "Call queue_status for the lanes this deployment has and which one is active.",
            "Adding a lane is a deployment change (bluesky.second_lane in the build "
            "profile, then rebuild and redeploy), not something to retry.",
        ],
        details=_lane_details(REASON_UNKNOWN_LANE, message, situation),
    )


def _rendered_lane_key(value: str) -> str:
    """*value* if this deployment renders a lane of that key, else the refusal."""
    situation = resolve_lane_situation()
    if situation.lane(value) is None:
        _refuse_unknown_lane(value, situation)
    return value


class _RenderedLane:
    """What makes a tool's ``lane`` argument one of the lanes this deployment renders.

    Two halves of one fact, both read from :func:`resolve_lane_situation`:

    * the input schema lists the rendered lane keys as the argument's only
      values, so whoever reads the tool sees which lanes there are. It is built
      when the tool is registered, which ``create_server`` does after the
      config is loaded; the lane set is a render-time fact, so it cannot move
      under a running server;
    * a call naming anything else is refused while its arguments are
      validated, before the tool body runs, with the ``unknown_bluesky_lane``
      envelope that names the rendered lanes (:func:`_refuse_unknown_lane`).

    The same on both deployment shapes: a single-lane deployment lists its one
    lane, which is the value every result reports in its ``lane`` field.
    """

    def __get_pydantic_core_schema__(self, source: Any, handler: Any) -> core_schema.CoreSchema:
        return core_schema.no_info_after_validator_function(_rendered_lane_key, handler(source))

    def __get_pydantic_json_schema__(self, schema: Any, handler: Any) -> dict[str, Any]:
        json_schema: dict[str, Any] = handler(schema)
        json_schema["enum"] = list(resolve_lane_situation().lane_keys)
        return json_schema


#: A plan lane's service key, as a tool argument. See :class:`_RenderedLane`.
LaneKey = Annotated[str, _RenderedLane()]


def _refuse_lane_required(action: str, situation: LaneSituation) -> NoReturn:
    """A two-lane deployment was not told which lane to act on.

    Not defaulted to the active lane on purpose. ``queue_start`` is the arming
    action, and the lane it names is what pins the start to the same lane the
    item was queued on: a start that silently took whichever lane happened to
    be active would run a queue composed for one machine on whichever machine
    the session had drifted to.
    """
    active = situation.active.key if situation.active else None
    message = (
        f"This deployment renders {len(situation.lanes)} Bluesky plan lanes, so "
        f"{action.lower()} has to name which one. The lane the item was queued on is "
        f"in the queue_add result; the lane this login is on right now is "
        f"{active!r}."
    )
    make_error(
        REASON_LANE_REQUIRED,
        message,
        [
            "Pass lane=<the lane id queue_add returned> so the start applies to the "
            "queue that item was added to.",
            "queue_status lists every lane, the control target each drives, and which "
            "one the deployment is currently on.",
        ],
        details=_lane_details(REASON_LANE_REQUIRED, message, situation),
    )


def _refuse_lane_mismatch(requested: str, action: str, situation: LaneSituation) -> NoReturn:
    """The named lane is real, but it is not the one the deployment is on now.

    The case this exists for is a session that switched between the add and the
    start: the item is bound to the lane it was queued on, and starting it now
    would drive a machine the session has left.
    """
    lane = situation.lane(requested)
    lane_target = lane.target if lane else "unknown"
    active = situation.active
    message = (
        f"{action} on the {requested!r} lane would act on the '{lane_target}' target, "
        f"while this login is on the '{situation.control_target}' target"
    )
    message += f", which the {active.key!r} lane serves." if active else ", which no lane serves."
    make_error(
        REASON_LANE_MISMATCH,
        message,
        [
            f"Switch the session back to the '{lane_target}' target with "
            f"control_target_set(target='{lane_target}'), then start the "
            f"{requested!r} lane's queue — that is the target its queued items "
            f"were composed for.",
            *(
                [
                    f"Or start the {active.key!r} lane instead, which serves the "
                    f"target this login is on — but only if its queue is what "
                    f"should run."
                ]
                if active
                else []
            ),
        ],
        details=_lane_details(REASON_LANE_MISMATCH, message, situation),
    )


def _refuse_no_active_lane(action: str, situation: LaneSituation) -> NoReturn:
    """No single rendered lane serves the target this login is on.

    Unreachable in a correctly rendered two-lane deployment, whose lanes cover
    both targets by construction — this is the misrender (two lanes for one
    target, or a lane whose declared target is neither). It fails closed, under
    the control-target vocabulary every consumer already branches on, because
    the alternative is choosing a machine on the agent's behalf. A login with
    no control target (its own targets leave out where its record sits) lands
    here too, and is told so in the start's words.
    """
    no_target = situation.target_situation.no_target
    if no_target is not None:
        message = f"{action} is refused. {no_target.sentence}"
        make_error(
            REASON_CONTROL_TARGET_MISMATCH,
            message,
            [
                "Do not queue the plan on another lane: this login may not use the "
                "target that lane serves.",
                "Ask control_target for the start's state.",
            ],
            details=_lane_details(REASON_CONTROL_TARGET_MISMATCH, message, situation),
        )
    rendered = ", ".join(f"{lane.key!r} ({lane.target})" for lane in situation.lanes)
    message = (
        f"{action} is refused: this login is on the '{situation.control_target}' "
        f"target, and no single Bluesky plan lane in this deployment serves it "
        f"(rendered lanes: {rendered})."
    )
    make_error(
        REASON_CONTROL_TARGET_MISMATCH,
        message,
        [
            f"Switch the deployment to a target one of the rendered lanes serves, e.g. "
            f"control_target_set(target='{situation.lanes[0].target}').",
            "Or do this work with the control-system tools, which follow this login's target.",
            "A lane pair that does not cover this login's target is a deployment "
            "problem, not something to retry: only an operator can re-render it.",
        ],
        details=_lane_details(REASON_CONTROL_TARGET_MISMATCH, message, situation),
    )


def _bind_lane(action: str, *, requested: str | None = None, require: bool = False) -> Lane:
    """The plan lane this operation binds to — or a refusal.

    ONE code path, branching on the lane count and nothing else:

    * **Single lane.** ``_check_control_target`` decides, exactly as it has
      since the plan stack shipped: a session on the baseline proceeds, a
      switched session is refused. The returned lane is then the only lane there
      is, and ``require`` is ignored — a lane parameter is not something a
      single-lane deployment can ask an agent for, and demanding one would
      change behavior no second lane exists to justify.
    * **Two lanes.** The active lane — the one serving this login's target — is
      the address. ``require`` (``queue_start``) makes naming it mandatory, and a
      named lane must be both rendered and currently active.

    Args:
        action: What is being bound, as a capitalised noun phrase, e.g.
            ``"Queuing a Bluesky PLAN"``.
        requested: The lane the caller named, or ``None``.
        require: Whether a multi-lane deployment must be told the lane.

    Returns:
        The :class:`~osprey.mcp_server.bluesky.lanes.Lane` to address.
    """
    situation = resolve_lane_situation()

    if not situation.multi_lane:
        _check_control_target(action, situation)
        only = situation.lanes[0]
        if requested is not None and requested != only.key:
            _refuse_unknown_lane(requested, situation)
        return only

    if requested is not None and situation.lane(requested) is None:
        _refuse_unknown_lane(requested, situation)
    if situation.active is None:
        _refuse_no_active_lane(action, situation)
    if requested is None:
        if require:
            _refuse_lane_required(action, situation)
        return situation.active
    if requested != situation.active.key:
        _refuse_lane_mismatch(requested, action, situation)
    return situation.active


# The one retry sentence, added only to a refusal whose `retryable` is true.
_RETRY_HINT = "Retrying shortly can help; a persistent failure needs an operator."


def _code_of(body: object) -> str | None:
    """The bridge's machine-readable refusal code, or ``None`` if it sent none."""
    detail = unwrap_bridge_conflict_detail(body)
    code = detail.get("code") if isinstance(detail, dict) else None
    return code if isinstance(code, str) and code else None


def _relay_refusal(
    body: object, status: int, *, fallback_hints: list[str], extra_hints: list[str] | None = None
) -> NoReturn:
    """Re-raise one bridge refusal as an error envelope, verbatim.

    The bridge nests ``{"code", "detail", ...extras}`` under FastAPI's
    top-level ``detail`` key (``unwrap_bridge_conflict_detail`` performs that
    unwrap for every status, not only 409). When that structure is present the
    envelope's ``error_type`` IS the bridge's ``code``, ``error_message`` IS
    the bridge's sentence, and ``details`` is the whole detail object — extras
    included, so a caller sees ``capability`` / ``manager_state`` /
    ``revision`` / ``plan`` / ``item_left_behind`` exactly as the bridge sent
    them. A response with no structured detail (an unhandled 500, a proxy
    error page) has no code to relay, so it falls back to the generic
    ``bluesky_bridge_error`` rather than inventing one.

    ``extra_hints`` appends caller-side context that the bridge cannot know —
    it never replaces or reclassifies what the bridge said. ``_RETRY_HINT`` is
    appended iff the bridge's detail says ``retryable: true``; a missing field
    gets no retry advice.
    """
    code = _code_of(body)
    detail = unwrap_bridge_conflict_detail(body)
    if code is None or not isinstance(detail, dict):
        make_error(
            "bluesky_bridge_error",
            bridge_error_message(body, status),
            [*fallback_hints, *(extra_hints or [])],
        )

    sentence = detail.get("detail")
    message = (
        str(sentence)
        if isinstance(sentence, str) and sentence
        else f"The Bluesky bridge refused the request: {code}."
    )
    hints = [*_REFUSAL_HINTS.get(code, fallback_hints), *(extra_hints or [])]
    if detail.get("retryable") is True:
        hints.append(_RETRY_HINT)
    make_error(code, message, hints, details=detail)


# Manager states that mean this lane's queue is draining toward hardware. A copy
# of `queue_backend.QUEUE_ACTIVE_MANAGER_STATES`, forced by this server's
# no-bluesky-imports invariant and kept in step by name — the JS client
# (`queue-client.js`) carries the same copy for the same reason. A lane in one
# of these is a lane with something to halt.
_MOVING_MANAGER_STATES = frozenset(
    {"executing_queue", "starting_queue", "executing_task", "paused"}
)


def _queue_in_motion(body: object) -> bool:
    """Whether this lane's queue has something a halt would act on."""
    if not isinstance(body, dict):
        return False
    if body.get("running_item"):
        return True
    status = body.get("status")
    if not isinstance(status, dict):
        return False
    if status.get("running_item_uid") or status.get("queue_stop_pending"):
        return True
    return str(status.get("manager_state") or "") in _MOVING_MANAGER_STATES


async def resolve_halt_lane() -> str | None:
    """Which lane a HALT is addressed to: the one with a plan actually in motion.

    Halting deliberately does NOT follow the session. Every other lane decision
    here asks "where is this deployment pointed"; a halt asks "where is the
    hardware moving", and those are different questions the moment an operator
    switches targets while a plan runs. Gating a halt behind the session's
    position would mean an agent that switched away could no longer stop the
    plan it started — a halt with a failure mode, which is the one thing this
    path must never have. So the lanes are probed for a queue that is running,
    paused, or holding a pending stop, and that lane is the address.

    Never raises and never refuses: a lane that cannot be read is skipped, and
    when no lane reports motion (nothing is running anywhere, or every bridge is
    unreachable) the answer falls back to the lane this login is on, whose
    bridge then gives the honest ``nothing_running``. ``None`` means "the only
    lane there is" — the single-lane deployment, which resolves nothing and
    probes nothing, and equally a process with no resolved context at all: a
    halt must never fail over its own lane bookkeeping.
    """
    try:
        multi_lane = get_server_context().multi_lane
    except RuntimeError:
        return None
    if not multi_lane:
        return None

    situation = resolve_lane_situation()
    for lane in situation.lanes:
        try:
            status, body = await anyio.to_thread.run_sync(
                functools.partial(_http_get_json, "/queue", lane=lane.key)
            )
        except ToolError:
            # An unreachable lane cannot be the lane we halt on, and it must not
            # stop us from finding the lane we can.
            continue
        if status == 200 and _queue_in_motion(body):
            return lane.key
    return situation.active.key if situation.active else LANE_ONE


def _envelope_message(exc: ToolError) -> str:
    """The human sentence out of a raised error envelope, or the raw message.

    ``make_error`` puts a JSON envelope in the exception message. A caller that
    is CATCHING one — the lane board, which turns another lane's failure into a
    field rather than into its own refusal — wants the sentence, not the JSON.
    """
    try:
        envelope = json.loads(str(exc))
    except (TypeError, ValueError):
        return str(exc)
    if isinstance(envelope, dict) and envelope.get("error_message"):
        return str(envelope["error_message"])
    return str(exc)


def _single_lane_status(body: object, situation: LaneSituation) -> object:
    """The one lane's ``/health`` answer with the host's facts about the lane put on.

    The lane's machine is the one its wiring reaches, as the build declared it,
    not the bridge's own reading; and a lane the session is not on cannot
    execute for it, whatever the bridge can do.
    """
    if not isinstance(body, dict):
        return body
    lane = situation.lanes[0]
    capability = dict(body["capability"]) if isinstance(body.get("capability"), dict) else {}
    capability["lane_target"] = lane.target
    capability["active"] = situation.active is not None
    refusal = _single_lane_refusal("Running a Bluesky plan", situation)
    if refusal is not None:
        capability.update(
            can_execute=False,
            reason=REASON_CONTROL_TARGET_MISMATCH,
            detail=refusal[0],
            retryable=False,
        )
    return {**body, "capability": capability}


async def _lane_status_view(situation: LaneSituation) -> dict:
    """Every lane's capability, with the host's active/inactive view composed on.

    The producer split made concrete: each lane's bridge is asked for its own
    static record, and the ONE field it cannot supply — whether the deployment
    is pointed at that lane — is added here. An inactive lane that cannot be read
    degrades to an ``error`` on its own entry rather than failing the whole
    answer: a healthy active lane is the thing the caller most needs, and it is
    still there.
    """
    entries: list[dict] = []
    active_entry: dict | None = None
    for lane in situation.lanes:
        active = situation.active is not None and lane.key == situation.active.key
        entry: dict = {"lane": lane.key, "lane_target": lane.target, "active": active}
        try:
            status, body = await anyio.to_thread.run_sync(
                functools.partial(_http_get_json, "/health", lane=lane.key)
            )
        except ToolError as exc:
            # A bridge that could not be reached at all, or a lane that cannot
            # be addressed, raises out of the HTTP boundary. On the BOARD that
            # is one lane's bad news, not the whole answer's: a downed inactive
            # lane must not hide a healthy active one.
            entry["error"] = _envelope_message(exc)
        else:
            if status != 200 or not isinstance(body, dict):
                entry["error"] = bridge_error_message(body, status)
            else:
                entry["status"] = body.get("status")
                entry["capability"] = compose_lane_capability(body.get("capability"), active=active)
        entries.append(entry)
        if active:
            active_entry = entry

    if active_entry is not None and "error" in active_entry:
        # The active lane is the one the deployment is on; an unreadable
        # capability there is the same refusal a single-lane deployment gives.
        return make_error(
            "bluesky_bridge_error",
            active_entry["error"],
            [
                "The active lane's execution capability could not be read; treat it as "
                "unable to execute until this check succeeds.",
            ],
        )

    view: dict = {
        "lanes": entries,
        "active_lane": situation.active.key if situation.active else None,
        "control_target": situation.control_target,
        "default_target": situation.default_target,
    }
    if active_entry is not None:
        view["status"] = active_entry.get("status")
        view["capability"] = active_entry.get("capability")
    else:
        # No lane serves this login's target, so there is no capability to
        # report as the deployment's — say so in the vocabulary every consumer
        # already branches on rather than borrowing another lane's answer.
        detail = (
            f"This login is on the '{situation.control_target}' target, which no "
            f"Bluesky plan lane in this deployment serves."
        )
        view["status"] = "ok"
        view["capability"] = {
            "can_execute": False,
            "reason": REASON_CONTROL_TARGET_MISMATCH,
            "detail": detail,
            "retryable": False,
            "active": False,
        }
    return view


# ---------------------------------------------------------------------------
# Tool 1: capability — can this deployment execute at all?
# ---------------------------------------------------------------------------
@mcp.tool()
async def queue_status() -> str:
    """Whether this deployment can execute plans at all. Reaches NO hardware.

    Ask this BEFORE composing a plan you intend to run. A browse-only
    deployment can list plans, author them, validate them and fill the
    draft, but it cannot execute — and the queue refuses to hold items it
    could never run, so ``queue_add`` fails there rather than at start time.
    Knowing that up front is the difference between telling the human "this
    deployment is browse-only, here is the command that flips it" and
    discovering it after composing a whole plan.

    This is the deployment's execution capability, not the queue's contents —
    use queue_list for the items and the manager's live state.

    Returns:
        JSON ``{"status", "capability"}``. ``status`` is bridge liveness and is
        deliberately independent of capability: a browse-only deployment is a
        healthy deployment, so ``"ok"`` never implies executability.
        ``capability`` is ``{"can_execute", "reason", "detail", "retryable"}`` —
        ``can_execute`` is the answer, ``reason`` is the machine-readable code
        (``executable``, ``browse_only_connector``, ``unsupported_connector``,
        ``config_unreadable``, ``manager_not_configured``,
        ``manager_unreachable``), ``detail`` is the operator-facing
        sentence, which for a browse-only deployment names the exact command
        that makes it executable, and ``retryable`` says whether the reason can
        clear on its own. Relay ``detail`` to the human verbatim.
        ``manager_not_configured`` means this deployment has no queue server:
        hand it to the operator and never retry. ``manager_unreachable`` is
        worth a later re-check only when ``retryable`` is true.

        On a single lane, ``capability`` also carries ``lane_target``, the
        machine the lane runs plans on (``null`` when the build could name
        none), and ``active``. A lane the session is not on cannot execute, with
        reason ``control_target_mismatch``.

        On a deployment that renders TWO plan lanes the answer also carries
        ``lanes`` — one entry per lane, each with its ``lane``, ``lane_target``,
        ``status``, its own ``capability``, and ``active``: whether the session
        is currently pointed at that lane's target. Exactly one lane is active
        at a time (none, only if the rendered lanes do not cover the session's
        target, which is a misrendered deployment). ``active_lane`` names it,
        and the top-level ``status``/``capability`` are the ACTIVE lane's, so a
        reader that ignores ``lanes`` still sees the deployment the session is
        actually on. The ``lane``/``lane_target`` inside each capability are the
        bridge's own render-time facts; ``active`` is the one field the host
        adds, because only the host can see this login's target. A lane that
        could not be read at all carries ``error`` instead of a capability —
        one lane's bad news never hides the others.

    Refusals:
        - bluesky_bridge_error / bluesky_bridge_unreachable: the capability
          could not be read. Treat an unreadable capability as CANNOT EXECUTE
          — never assume executability from a failed check. On a two-lane
          deployment this is raised for the ACTIVE lane; an inactive lane that
          cannot be read contributes an ``error`` to its own entry instead of
          hiding the active lane's answer.
    """
    # The lane COUNT comes off the context's cached render-time answer, so a
    # single-lane deployment reads no session state here at all — the
    # short-circuit is literal, not merely equivalent.
    if not get_server_context().multi_lane:
        status, body = await anyio.to_thread.run_sync(_http_get_json, "/health")
        if status != 200:
            return make_error(
                "bluesky_bridge_error",
                bridge_error_message(body, status),
                [
                    "The deployment's execution capability could not be read; treat it as "
                    "unable to execute until this check succeeds.",
                ],
            )
        return json.dumps(_single_lane_status(body, resolve_lane_situation()))

    return json.dumps(await _lane_status_view(resolve_lane_situation()))


# ---------------------------------------------------------------------------
# Tool 2: read the queue
# ---------------------------------------------------------------------------
@mcp.tool()
async def queue_list() -> str:
    """Read the queue: what is pending, what is running, what the manager is doing.

    Reaches NO hardware and changes nothing. This is the queue as the manager
    itself holds it — the same view the human's queue panel shows, so what you
    report here is what they see.

    Returns:
        JSON ``{"status", "items", "running_item"}``.

        ``status`` carries ``available`` (always true on this read: a manager
        that cannot be read is a refusal, below), ``manager_state``,
        ``worker_environment_exists``, ``items_in_queue``, ``items_in_history``,
        ``running_item_uid``, ``queue_stop_pending`` and
        ``queue_autostart_enabled``. A ``manager_state`` of ``executing_queue``,
        ``starting_queue``, ``executing_task`` or ``paused`` means the queue is
        already draining toward hardware — adding to it then is an armed
        operation.

        ``plan_queue_uid`` and ``plan_history_uid`` are the manager's change
        tokens for the pending queue and the history: opaque, and different
        whenever that list has changed since the last read.

        Two keys are OSPREY's own rather than the manager's. ``runs_removed``
        is how many completed runs have been removed from OSPREY's history
        view: they still count in ``items_in_history``, but ``get_run`` no
        longer finds them. ``queue_removals`` is how many withdrawals the
        removal record holds — pending plans removed or cleared, running
        plans aborted — and the human's History panel lists them beside the
        completed runs. The record keeps only the most recent withdrawals, so
        this is a recent count, not a lifetime total.

        ``awaiting_approval`` is ``null``, or the write request the running
        plan waits on: ``owner``, ``target``, ``steps``, ``channels`` and
        ``label``. The manager still says ``executing_queue``, but such a plan
        has moved nothing: it waits for ``owner`` to approve those writes from
        the web terminal's write switch (Programs → Review). Tell the person
        that, never that the plan is running; you cannot approve it.

        ``items`` are the pending items in execution order, each with its
        ``item_uid``, plan ``name`` and ``kwargs``. ``kwargs`` states every
        parameter the plan will run with. ``running_item`` is the item
        under way (``null`` when idle) and carries ``progress`` when the point
        count is known: ``fraction`` may be ``null`` for a plan whose total
        points cannot be derived, which means indeterminate — report it as "N
        points so far", never as 0%.

        Two keys appear only on a summary whose ``available`` is false, which
        the human's live queue panel receives; this read refuses instead.
        ``retryable`` says whether retrying can help, and ``detail`` is the
        bridge's own sentence — relay it verbatim.

    Refusals:
        - manager_not_configured: this deployment has no queue server. Hand it
          to the operator; never retry.
        - manager_unreachable: the queue could not be read. The bridge is up;
          the manager behind it is not. Retry only if the refusal says
          ``retryable``.
    """
    status, body = await anyio.to_thread.run_sync(_http_get_json, "/queue")
    if status != 200:
        return _relay_refusal(
            body,
            status,
            fallback_hints=["Check queue_status for whether this deployment can execute at all."],
        )
    return json.dumps(body)


# ---------------------------------------------------------------------------
# Tool 3: enqueue the pinned draft
# ---------------------------------------------------------------------------
@mcp.tool()
async def queue_add(draft_revision: int, lane: LaneKey | None = None) -> str:
    """Add the shared plan draft, at a pinned revision, to the queue. Starts NOTHING.

    Step one of two. This queues exactly the draft the human can see in their
    plan panel at revision ``draft_revision`` — never anything you pass here —
    and then stops. Nothing moves until a start: either your ``queue_start`` or
    the human's own start control. Confirm the draft is complete and correct
    with get_draft before adding it.

    Adding is normally unarmed, because an item sitting in an idle queue moves
    nothing. It becomes an arming action when the queue is already draining
    (``manager_state`` running/starting, or autostart observed on): the item
    would then execute with no further human action. In that case the bridge
    requires the launch token, and this tool attaches the token only while
    the write verdict allows writes to the control target the bound lane
    serves, asked fresh on every call. So on a lane whose machine is switched
    off you can still compose a queue: the item is added unarmed, the result
    carries ``writes_refused`` with the verdict's reason and phrase, and you are
    refused precisely at the point where adding would mean executing. A
    deployment with one machine on and the other off gets that answer per lane,
    not once for the whole deployment.

    A revision is consumable exactly once. Queuing the same plan twice — a
    repeat plan, a retry — needs a draft edit (set_draft) to mint a new
    revision first; re-adding the spent one is refused, by design, so a
    duplicated call cannot silently double-queue a plan. The exception is an
    abort: after stop_run aborted the run a revision launched, that revision
    can be added once more unchanged, after the aborted item has left the
    queue (queue_remove). Running it still needs a queue_start like any
    other launch.

    Args:
        draft_revision: The draft revision to queue, as returned by get_draft
            or set_draft. The bridge queues the draft snapshot pinned at this
            exact revision.
        lane: The lane the revision was read from, as ``get_draft``/
            ``set_draft`` report in their own ``lane`` field: a lane id, never
            a control target name. A revision number alone does NOT identify a
            draft on a deployment with two lanes: each lane's bridge holds its
            own draft and counts its own revisions, so revision 4 exists on
            both and means two different plans. The pin is therefore ``(lane, revision)`` — pass the lane
            you read the revision from and a switch in between is refused
            (``lane_mismatch``) instead of silently queueing the other
            target's draft. Omitted, the add goes to whichever lane this
            login is on now.

    Returns:
        JSON ``{"run_id", "revision", "item", "lane", "armed"}`` — ``run_id``
        is OSPREY's id for the eventual run (use it with get_run for its
        status and get_run_data for its rows once it executes), and
        ``item.item_uid`` is the queue handle for this item. ``armed`` is the
        bridge's word on what this add did: true, the queue was armed or already draining and the plan is on
        its way with no further action of yours; false, the item waits for a
        start. ``lane`` is the plan lane the item was queued on, and on a
        deployment with two lanes it is what ``queue_start(lane=...)`` must be
        given: it pins the start to the machine this item was composed for,
        even if the session switches targets in between. A single-lane
        deployment reports its one lane, ``"bluesky"``.

    Refusals (nothing is queued, and the pinned revision stays usable):
        - launch_token_invalid / launch_token_required: the queue is already
          draining and this add needed the launch token — it was missing or
          wrong (invalid), or the bridge has none configured (required).
          ``details.manager_state`` names the state that made it armed. Either this server was not granted a token in
          this deployment, or the token it holds does not match the bridge's —
          hand the add to the operator either way — or this
          server withheld it because the write verdict refuses the bound lane's
          target (then the suggestions carry the verdict's phrase, which says
          who can lift it). Neither is
          agent-recoverable, and neither is a config
          edit for you to attempt. If ``details.item_left_behind`` is
          true, an item could NOT be withdrawn and is sitting in an armed queue
          — ``details.item_uid`` names it and a human must deal with it.
        - approval_missing / approval_config_invalid: the write verdict
          allows this add, so it may arm the queue, and it needs an approval
          record, but the approval hook left none (or the approval switch is
          malformed). Refused before the bridge is called;
          call again so the prompt can ask. An add the verdict refuses is
          posted unarmed and is never refused for this.
        - stale_draft_revision: the draft changed after you pinned it. Re-read
          get_draft and add the revision it reports now.
        - draft_revision_already_launched: this revision was already queued.
          Edit the draft to mint a new revision. After an abort of its run, add
          the same revision again; when ``details.item_uid`` is set, the
          aborted item is still queued or running, so remove it first.
        - unknown_device: a device name in the staged plan is not one this
          worker built, caught before the item was queued rather than as a
          failed run. ``details.available_devices`` lists the names it does
          have when the worker's namespace fits one page; a larger namespace
          reports ``details.available_count`` and
          ``details.available_devices_url`` instead. Read the names with
          list_devices (pass a prefix), then correct the name with set_draft,
          which mints a new revision, and add that one.
        - invalid_item: the staged arguments are not a valid set for the plan
          (a required parameter is missing, or two values contradict each
          other); ``details.field`` names the first parameter it objected to,
          or is null for a rule over the whole set. Correct with set_draft,
          which mints a new revision.
        - plan_registry_unreadable: the bridge could not read its plan
          registry, so it could not resolve the arguments. Retryable.
        - session_plan_unvalidated / session_plan_not_in_namespace: the plan is
          a session plan with no current passing validation, or its validated
          bytes are not in the worker's namespace. Run validate_plan again.
        - browse_only_connector / unsupported_connector / config_unreadable:
          this deployment cannot execute plans, so the queue holds none.
          ``details.capability.detail`` names the flip; relay it verbatim.
        - manager_not_configured: this deployment has no queue server. Hand it
          to the operator; never retry.
        - manager_unreachable / environment_unavailable: the manager or its
          worker environment is not available right now. Retry only if the
          refusal says ``retryable``.
        - queue_request_rejected: the manager answered and refused the item.
        - control_target_mismatch: this login is on a control target no plan
          lane in this deployment serves, so the PLAN would run against another
          machine. On a single-lane deployment that is any switch away from the
          baseline; on a two-lane one it means the rendered pair does not cover
          this login's target, which is a deployment problem. Refused before
          the bridge is called. ``details.control_target`` /
          ``details.default_target`` name both targets, and ``details.lanes``
          lists what this deployment renders. Switch back with
          control_target_set, or do the work with the control-system tools,
          which follow this login's target.
        - unknown_bluesky_lane: the named lane is not one this deployment
          renders. ``details.lanes`` lists the ones it does.

    Outcome unknown (the item MAY be queued, and the pinned revision is used up):
        - enqueue_outcome_unknown: the manager did not answer the add, and the
          queue could not be read after it, so the plan may already be in the
          queue. ``details.run_id`` is the run id the item would carry. Never
          retry: read the queue with queue_list and look for an item whose
          ``meta.osprey_run_id`` is that run id, and ask get_run for it in
          case it already ran. If neither finds it, edit the draft with
          set_draft to mint a new revision and add that one.
    """
    # Before anything else: bind this add to a lane. On a single-lane
    # deployment that is the switch refusal — a PLAN queued while the session
    # is switched away would run against the lane's target, not the session's,
    # and nothing is composed, sent, or spent, so the pinned revision stays
    # usable. On a two-lane deployment it is the ADDRESS: the lane serving the
    # deployment's target, which is the lane this item is then bound to and the
    # lane id the result reports back. A caller that names the lane its
    # revision came from is checked against that address, which is what makes
    # (lane, revision) the pin rather than the revision alone.
    bound = _bind_lane("Queuing a Bluesky PLAN", requested=lane)

    # Ask the verdict ONCE, for the target the bound lane serves, and reuse the
    # answer so the header decision and the wording can never disagree about it.
    verdict = _lane_verdict(bound.target)
    token = get_server_context().launch_token_for(bound.key)
    # The token is withheld while the verdict refuses, whatever the reason: the
    # bridge then treats this as an unarmed add, permitting it onto an idle
    # queue and refusing it (launch_token_invalid) the moment the queue is
    # draining. That is the verdict applied to exactly the armed half of
    # enqueue, with the live manager state read under the bridge's own lock
    # rather than guessed here from a stale status. An unarmed add moves
    # nothing, so it is still posted.
    headers = _with_owner({"X-Launch-Token": token} if token and verdict.allowed else None)
    # Stage 1 applies only to the add the verdict allows: an add it refuses is
    # posted unarmed, and an unarmed add moves nothing, so it is not a write
    # whose prompt must have run.
    if verdict.allowed:
        _require_approval_record("queue_add", lane=bound.key)

    status, body = await anyio.to_thread.run_sync(
        lambda: _http_post_json(
            "/queue/items",
            {"draft_revision": draft_revision},
            headers=headers,
            lane=bound.key,
        )
    )
    if status != 200:
        # The bridge's code and sentence are relayed untouched, including when
        # the refusal is the armed-add one. What this server adds is the piece
        # the bridge cannot know: the token was withheld by THIS lane's verdict,
        # so chasing a token would change nothing — the phrase says who can.
        extra_hints = None
        # Both launch-token codes: the bridge answers `invalid` when a token is
        # configured and this request carried none, `required` when it has none
        # at all. Either way this server sent no header because of the verdict,
        # and that is the piece the bridge cannot say; on `required` the bridge's
        # own hint (no token configured) is relayed first, so both blockers are
        # heard.
        if not verdict.allowed and _code_of(body) in (LAUNCH_TOKEN_INVALID, LAUNCH_TOKEN_REQUIRED):
            _reason, phrase = _refusal_text(verdict)
            extra_hints = [
                f"This server withheld the launch token for the {bound.key!r} plan lane: "
                f"{phrase} A different token does not unblock adding to a running queue.",
            ]
        return _relay_refusal(
            body,
            status,
            fallback_hints=["Re-read the draft with get_draft before adding it again."],
            extra_hints=extra_hints,
        )

    # The lane this item is BOUND to, reported on every deployment — including
    # the single-lane one, where it is always `bluesky`. A field that appeared
    # only on two-lane deployments would be a field every consumer has to
    # handle the absence of, and `queue_start` would have no stable place to
    # read the lane it must name back.
    if isinstance(body, dict):
        body["lane"] = bound.key
        if not verdict.allowed:
            # Added unarmed: the item waits for a start, and the start is refused
            # for the same reason until someone lifts it. Saying so here keeps
            # the agent from reporting a plan that is on its way.
            reason, phrase = _refusal_text(verdict)
            body["writes_refused"] = {
                "reason": reason,
                "target": verdict.target,
                "message": f"Added without the launch token. {phrase}",
            }

    run_id = body.get("run_id") if isinstance(body, dict) else None
    await notify_agent_activity_async(
        "queue_add", "run", detail=str(run_id) if run_id is not None else None
    )
    return json.dumps(body)


# ---------------------------------------------------------------------------
# The queue a start was approved against
# ---------------------------------------------------------------------------
# A start carries at most a lane id, so what a human approves is the queue they
# were SHOWN — and any add, move or remove landing between the click and this
# call replaces it. The PreToolUse approval hook lists the queue and stamps its
# `plan_queue_uid` beside the control-context record; this tool quotes that
# token back as `expected_plan_queue_uid`, and the bridge refuses a start whose
# queue has moved since (`queue_changed_since_approval`).
#
# Every derivation below is the HOOK's, restated. The hook runs outside this
# venv and can import nothing from it — the same duplication the write-approval
# stamps already carry — so the two spellings are pinned against each other by
# the tests instead of by an import.

#: Queue-start stamps live beside the write-approval stamps under their own
#: prefix: they bind a different thing (which queue was listed, not which target
#: was named) and are read by a different tool, so neither kind's sweep may
#: touch the other's files.
QUEUE_START_APPROVAL_PREFIX = "queue_start_approval_"
QUEUE_START_APPROVAL_SUFFIX = ".json"

#: How long a stamped binding may be quoted for. The hook's own housekeeping TTL
#: (``WRITE_APPROVAL_TTL_S``), read here as a rule rather than as sweeping: an
#: hour-old stamp that survived the prune describes a queue the approver stopped
#: looking at long ago, and a start bound to it would be bound to a list nobody
#: is watching. Expiring it sends no token, which is how every deployment
#: rendered before this existed behaves — never a refusal.
QUEUE_START_APPROVAL_TTL_S = 3600.0


def _queue_start_stamp_name(session: str, lane: str) -> str:
    """The file the approval prompt for *lane* under *session* stamped.

    One file per (session, lane), because two lanes can be prompted in the same
    turn: Claude Code runs the hook for every call of a parallel block before
    any of those tools run, so one file per session would let the second prompt
    overwrite the first lane's token.

    The session component is a hash rather than the id itself — a session id is
    a ``kernel:<uuid>`` or whatever the web terminal minted and was never
    constrained to characters a file name may carry — and the lane has
    everything outside the safe set substituted away, so a config that smuggles
    in something else names a strange file in this directory rather than a file
    outside it. That substitution is exactly why the stamp also carries its lane
    in the payload: two lane ids can land on one name, and only the payload says
    which one the prompt was rendered for.
    """
    slug = hashlib.sha256(session.encode("utf-8")).hexdigest()[:16]
    lane_component = re.sub(r"[^A-Za-z0-9_.-]", "-", lane)
    return f"{QUEUE_START_APPROVAL_PREFIX}{slug}_{lane_component}{QUEUE_START_APPROVAL_SUFFIX}"


def _approved_queue_uid(lane: str) -> str | None:
    """The queue token this start's own approval prompt listed, or ``None``.

    ``None`` is the unbound start — the behaviour of every deployment rendered
    before this mechanism existed — and it is the answer to every uncertainty
    here: no audit session, no stamp, an unreadable one, a stamp the hook
    nulled because the prompt showed no queue at all, one that has aged out, or
    one rendered for a different lane. A token invented or borrowed on any of
    those paths would bind this start to a queue its approver never saw, which
    is the single outcome the mechanism exists to prevent; sending nothing only
    leaves the start as unbound as it always was.

    A session-less call sends nothing for a reason the write stamps do not
    share. Their sessionless file name collides harmlessly, because the name is
    the write's own payload hash and every process landing on it stamped the
    same write. A queue token is not: two unattributed processes looking at two
    different queues would hand each other bindings.

    The lane in the PAYLOAD is what is compared, not the one in the file name,
    and a mismatch is warned about rather than passed over: it means this file
    was written for another lane, and the only way that happens is a name
    collision or a hook and a tool that disagree — both of which leave every
    start on this deployment silently unbound, the one failure mode nothing else
    would surface.
    """
    session = posture_session()
    if not session:
        return None
    name = _queue_start_stamp_name(session, lane)
    try:
        stamp = target_state.read_file(target_state.state_dir() / name)
    except Exception:  # pragma: no cover - defensive: reading must not fail a start
        logger.debug("Could not read the queue-start approval stamp %s", name, exc_info=True)
        return None
    if not isinstance(stamp, dict):
        logger.debug("No queue-start approval stamp at %s; starting unbound", name)
        return None
    ts = stamp.get("ts")
    if not isinstance(ts, (int, float)) or time.time() - ts > QUEUE_START_APPROVAL_TTL_S:
        logger.debug("The queue-start approval stamp %s has expired; starting unbound", name)
        return None
    stamped_lane = stamp.get("lane")
    if stamped_lane != lane:
        logger.warning(
            "The queue-start approval stamp %s was rendered for lane %r, but this start "
            "is for lane %r, so its queue token is not quoted and this start is unbound. "
            "Two lane ids whose names substitute to one file, or an approval hook and a "
            "queue tool deriving the file name differently, both look like this.",
            name,
            stamped_lane,
            lane,
        )
        return None
    uid = stamp.get("plan_queue_uid")
    if not isinstance(uid, str) or not uid:
        logger.debug("The queue-start approval stamp %s names no queue; starting unbound", name)
        return None
    return uid


# ---------------------------------------------------------------------------
# Tool 4: start draining the queue (the arming action)
# ---------------------------------------------------------------------------
@mcp.tool()
async def queue_start(lane: LaneKey | None = None) -> str:
    """Start draining the queue. THE arming action — real motion follows.

    Needed only while the queue is STOPPED (queue_status says so): a deployment
    whose queue runs by default (``bluesky.queue_autostart``) comes up armed,
    and there queue_add alone runs the plan. Starting ARMS the queue — it runs
    the queue as it stands (every pending item, in order, not just the one you
    added) and keeps running whatever is added until a stop or abort disarms
    it — so read queue_list first and be sure the whole queue is what should
    run.

    Three local gates run in this order, and the order is the contract: the
    LANE is bound first, so a two-lane deployment that named no lane hears
    ``lane_required`` before anything else; then that lane's WRITE VERDICT is
    asked fresh — never cached, so a hook-bypassed invocation holding a valid
    token is still refused while the lane's machine is switched off; and only
    then does the start go to the bridge behind your approval prompt, carrying
    this server's launch TOKEN. The verdict is per target, so a deployment can
    run its simulator lane while its real machine is switched off, and which
    lane you name is what decides which answer you get. The bridge then
    re-verifies the token, re-checks every queued session plan's validation,
    and opens the worker environment if needed.

    The start is also BOUND to the queue the approval prompt listed, with
    nothing for you to pass: the prompt records which queue it showed, this tool
    quotes that back, and the bridge refuses the start if an item was added,
    removed or re-ordered in between (``queue_changed_since_approval``). A start
    nothing bound — a deployment without the approval hook, or a prompt that
    listed no queue — runs the queue as it stands, exactly as before.

    Args:
        lane: Which plan lane to start, as returned by ``queue_add`` in its
            ``lane`` field: a lane id, never a control target name. REQUIRED
            on a deployment that renders two lanes, where it pins the start to
            the lane the item was queued on: if the session switched targets
            between the add and the start, the mismatch is refused rather than
            starting a queue composed for one machine against the other. On a single-lane deployment there is
            nothing to choose, so it may be omitted (naming that one lane is
            accepted too).

    Returns:
        JSON ``{"started": true, "msg"}`` once the bridge has accepted the
        start — the queue then drains asynchronously (poll queue_list for
        progress and get_run_data for the running item's data). There is no
        other success shape: this tool either arms the queue or refuses.

    Refusals (nothing started):
        - writes_disabled: the write verdict refuses the control target the
          named lane serves — its switch is off, the session is read-only, the
          tier allows nothing, or the target, owner or record cannot be named.
          ``details.reason`` is the verdict's reason and the message its phrase,
          which says who can lift it. Refused before the bridge is called at
          all, and refused per LANE: the other lane may well be startable. Not
          agent-recoverable.
        - approval_missing: this start needs an approval record and the
          approval hook left none — the call did not pass the approval
          prompt. Refused before the bridge is called; call again so
          the prompt can ask.
        - approval_config_invalid: the deployment's ``approval.enabled`` is
          neither true nor false, so no call it guards runs. Not
          agent-recoverable; tell the operator.
        - launch_token_invalid: this deployment did not grant the agent a
          launch token, or the token it holds does not match the bridge's.
          Not agent-recoverable; contact the operator.
        - launch_token_required: the bridge itself has no launch token
          configured. Not agent-recoverable; contact the operator.
        - session_plan_unvalidated / session_plan_not_in_namespace: a plan
          somewhere in the queue is a session plan without a current passing
          validation. One stale plan refuses the whole start, all-or-nothing;
          ``details.plan`` names it. Re-validate it, or remove that item.
        - interrupted_item_in_queue: a plan that already ran and was
          interrupted — aborted, halted or failed — is back at the front of
          the queue. The queue server puts it there rather than discarding it,
          so starting now would re-run something a human stopped.
          ``details.plan``/``details.exit_status`` name it. Not
          agent-recoverable and not retryable: EVERY start is refused while
          that copy is queued, so the operator has to remove it on the BLUESKY
          panel first. Only after that can it be re-staged through the draft
          and enqueued again, if they want it to run on purpose. Tell them what
          is queued; do not choose for them.
        - queue_changed_since_approval: the queue moved between the approval
          prompt and this call — an item was added, removed or re-ordered — so
          the list this start would run is not the list that was approved.
          Nothing started. Not retryable: re-read the queue with queue_list,
          tell the human what it holds now, and start again, which puts a fresh
          prompt in front of them. Never start again quoting the uid this
          refusal reports.
        - manager_not_idle: a plan is already running, so there is nothing to
          start. Wait for the queue to drain (poll queue_list), or stop_run to
          halt the plan in motion if that is what the human wants.
        - browse_only_connector / unsupported_connector / config_unreadable:
          this deployment cannot execute plans at all.
        - manager_not_configured: this deployment has no queue server. Hand it
          to the operator; never retry.
        - manager_unreachable / environment_unavailable: the manager or its
          worker environment is unavailable. Retry only if the refusal says
          ``retryable``.
        - queue_request_rejected: the manager refused the start (e.g. it is
          already running).
        - control_target_mismatch: this login is on a control target that
          this deployment's single plan lane does not serve, so starting would
          run the queue against the other machine. Refused before the bridge is
          called; nothing started. ``details.control_target`` /
          ``details.default_target`` name both targets.
        - lane_required (two-lane deployments only): this deployment renders
          two plan lanes and the start named neither. Pass the ``lane`` the
          ``queue_add`` result reported.
        - lane_mismatch (two-lane deployments only): the named lane is not the
          one this login is on — typically because the login switched
          targets after the item was queued. Starting it would drive a target
          the login has left. ``details.lanes`` shows every lane and which is
          active; switch back with control_target_set, or start the active
          lane's own queue if that is what should run.
        - unknown_bluesky_lane: the named lane is not one this deployment
          renders at all. Refused before anything else is read, and never
          answered from another lane's bridge.
    """
    # The queue drains against a LANE's target, not the deployment's. On a
    # single-lane deployment a start issued while the two differ is refused
    # outright; on a two-lane one the named lane must still be the lane the
    # deployment is on, so an item queued before a switch cannot be started after
    # it. The terms of the posture gate that name no machine (a read-only run,
    # a tier that allows nothing, a held session) refuse whatever the lane, so
    # a lane on another or an unknown target must not mask them: when one
    # holds and the lane cannot be bound, the start is refused for it. A lane
    # that binds is refused below with its machine named.
    action = "Starting the Bluesky plan queue"
    unbound = _lane_verdict(None)
    if unbound.reason in _MACHINE_FREE_REFUSALS:
        try:
            bound = _bind_lane(action, requested=lane, require=True)
        except ToolError:
            return _refuse_writes_disabled("queue_start", unbound)
    else:
        bound = _bind_lane(action, requested=lane, require=True)

    verdict = _lane_verdict(bound.target)
    if not verdict.allowed:
        return _refuse_writes_disabled("queue_start", verdict, lane=bound.key)
    # Stage 1, after the verdict so an off lane is refused for being off: a
    # start that needs a record (a governed one always does) runs only on the
    # record the approval hook left, whichever approver filed it.
    _require_approval_record("queue_start", lane=bound.key)

    # A server without a token still goes to the bridge, sending no header:
    # the bridge is the one authority on arming, and it answers
    # launch_token_invalid (or launch_token_required, unconfigured) either way.
    token = get_server_context().launch_token_for(bound.key)
    headers = _with_owner({"X-Launch-Token": token} if token else None)

    # The queue the approval prompt listed, quoted back so the bridge can refuse
    # a start whose queue moved in between. Absent whenever nothing bound this
    # start to a list (see `_approved_queue_uid`), which leaves the request
    # exactly as it was before the binding existed.
    payload: dict[str, str] = {}
    expected_uid = _approved_queue_uid(bound.key)
    if expected_uid is not None:
        payload["expected_plan_queue_uid"] = expected_uid

    # anyio's run_sync only forwards positional args, and `headers` is
    # keyword-only on `_http_post_json`, hence the lambda.
    status, body = await anyio.to_thread.run_sync(
        lambda: _http_post_json("/queue/start", payload, headers=headers, lane=bound.key)
    )
    if status != 200:
        return _relay_refusal(
            body,
            status,
            fallback_hints=["Check queue_list for the queue's current state."],
        )

    if isinstance(body, dict):
        body["lane"] = bound.key

    await notify_agent_activity_async("queue_start", "run", detail="queue")
    return json.dumps(body)


# ---------------------------------------------------------------------------
# Tool 5: stop the queue (asymmetric: halting is free, un-halting is armed)
# ---------------------------------------------------------------------------
@mcp.tool()
async def queue_stop(cancel: bool = False) -> str:
    """Stop the queue after the running item finishes — or withdraw a pending stop.

    Deliberately asymmetric, because the two directions are not equally safe.

    A plain stop (``cancel`` false, the default) is ungated everywhere: no
    writes check, no launch token, at this tool and at the bridge. Halting is
    the safe direction and must stay reachable even when the kill switch has
    disabled writes.

    Know its limit before you rely on it: it stops the queue AFTER the running
    item finishes, so a plan already moving hardware keeps going. If someone
    needs THAT stopped now, ``stop_run`` is the tool — it aborts the running
    plan immediately and is ungated for the same reason this one is. Say which
    of the two you are doing rather than letting "stop" cover both.

    ``cancel=True`` is the opposite operation: it WITHDRAWS a stop that a human
    (or you) already requested and lets the queue keep draining toward
    hardware. Reversing someone's halt is an arming action, so it is gated
    twice over locally: the lane being halted is found first, and that lane's
    write verdict is asked fresh, then a missing launch token is refused here
    as well, both before any POST — then the bridge checks both again. Finding
    the lane reads the bridges (GETs only, and nothing on a single-lane
    deployment); a withdrawal whose lane maps to no rendered target is refused,
    since there is no machine to ask the verdict about. That local token
    check is MORE than ``queue_start`` does: a tokenless start goes to the
    bridge and relays the bridge's refusal, while a tokenless withdrawal never
    leaves this process. Only withdraw a stop when you know why it was
    requested.

    Args:
        cancel: False (default) requests the stop. True withdraws a pending
            stop, which is an arming action.

    On a deployment with two plan lanes this goes to the lane whose queue is
    actually draining, not to the lane the session happens to be on. A stop is
    about the hardware that is moving, and an operator who switched targets
    mid-run must still be able to halt what they started.

    Returns:
        JSON ``{"stop_pending", "msg"}`` — ``stop_pending`` is true after a
        stop request, false after a withdrawal.

    Refusals:
        - writes_disabled (cancel=True only): the write verdict refuses the
          machine the halted lane serves (``details.reason``; the message is
          the verdict's phrase), or no rendered lane could be found for the
          halt (``target_unknown``), so a pending stop cannot be withdrawn. A
          plain stop is never refused for this reason.
        - launch_token_invalid / launch_token_required (cancel=True only): no
          launch token here or the two do not match (invalid), or none at the
          bridge (required). This deployment did not grant
          this agent a usable token — ask the operator to withdraw the stop
          from their queue panel instead; never chase the token in config.
        - manager_not_configured: this deployment has no queue server. The
          queue was NOT stopped — say so plainly; hand it to the operator and
          never retry.
        - manager_unreachable: the manager could not be reached. The queue was
          NOT stopped — say so plainly; do not report an unconfirmed halt as
          done. Retry only if the refusal says ``retryable``.
        - queue_request_rejected: the manager refused (e.g. no stop is pending
          to withdraw).
    """
    # Halting follows the RUN, not the session: on a two-lane deployment the
    # stop is addressed to the lane whose queue is actually draining, so a stop
    # still reaches a plan started before the session switched targets. Never
    # gated by that comparison — see `resolve_halt_lane`.
    #
    # The lane is found FIRST, then a withdrawal is given THAT lane's verdict,
    # because withdrawing a halt resumes motion on exactly that lane's machine.
    # The order costs nothing local: finding the lane reads bridge state with
    # GETs only (and nothing at all on a single-lane deployment), and both the
    # verdict refusal and `_refuse_unarmed` still come before any POST. A
    # withdrawal whose lane maps to no rendered target is refused
    # `target_unknown` by the verdict, after a held session.
    halt_lane = await resolve_halt_lane()

    if cancel:
        verdict = _lane_verdict(_halt_lane_target(halt_lane))
        if not verdict.allowed:
            return _refuse_writes_disabled("queue_stop(cancel=True)", verdict, lane=halt_lane)

    headers = None
    if cancel:
        token = get_server_context().launch_token_for(halt_lane)
        if not token:
            return _refuse_unarmed("queue_stop(cancel=True)")
        headers = {"X-Launch-Token": token}
    headers = _with_owner(headers)

    status, body = await anyio.to_thread.run_sync(
        lambda: _http_post_json("/queue/stop", {"cancel": cancel}, headers=headers, lane=halt_lane)
    )
    if status != 200:
        return _relay_refusal(
            body,
            status,
            fallback_hints=["Check queue_list for whether a stop is already pending."],
        )

    # The two directions are opposite operations, so they must not share a
    # label: rendering a withdrawal as "stop" would tell the operator the queue
    # is halting when it has just been released to keep draining.
    await notify_agent_activity_async(
        "queue_stop", "run", detail="stop-withdrawn" if cancel else "stop"
    )
    return json.dumps(body)


# ---------------------------------------------------------------------------
# Tool 6: drop one pending item from the queue
# ---------------------------------------------------------------------------


@mcp.tool()
async def queue_remove(uid: str, lane: LaneKey | None = None) -> str:
    """Remove ONE pending item from the queue. Never touches the running plan.

    Removing queued work arms nothing — the item is discarded before it could
    move hardware — so like a plain ``queue_stop`` this carries no writes
    check and no launch token, at this tool and at the bridge. It is
    approval-gated instead: the prompt is where the human decides, which is
    exactly what the queue server wants after an interruption.

    The one situation that REQUIRES this tool: a plan that was aborted,
    halted, or failed comes back at the FRONT of the queue (the queue server
    puts it there so a human can decide), and every ``queue_start`` is refused
    with ``interrupted_item_in_queue`` until that copy is removed. Removing it
    with the ``item_uid`` from that refusal — or from ``queue_list`` — is the
    only way on. To run the plan again afterwards, re-stage it through the
    draft and enqueue it afresh, deliberately; removal alone re-runs nothing.

    To stop a plan already in motion this is the wrong tool — that is
    ``stop_run`` (abort now) or ``queue_stop`` (halt after the running item).

    Args:
        uid: The queue item's ``item_uid``, as ``queue_list`` reports it and
            as ``queue_add`` returned it (``item.item_uid``). This is the
            queue handle, not the OSPREY run id.
        lane: The plan lane holding the item, as ``queue_list``/``queue_add``
            report in their own ``lane`` field: a lane id, never a control
            target name. Omitted, the removal goes to the lane the deployment
            is on now — each lane's manager holds its own queue, so on a
            two-lane deployment pass the lane the uid came from.

    Returns:
        JSON ``{"removed": true, "item"}`` — ``item`` is the removed item as
        the manager last held it (``null`` when the manager reported none).

    Refusals (the queue is unchanged):
        - queue_request_rejected: the manager answered and refused — most
          often the uid is not in the queue (already removed, already
          running, or mistyped). Re-read queue_list for what is actually
          pending.
        - manager_not_configured: this deployment has no queue server. Hand it
          to the operator; never retry.
        - manager_unreachable: the queue could not be reached at all. Retry
          only if the refusal says ``retryable``.
        - unknown_bluesky_lane: the named lane is not one this deployment
          renders. ``details.lanes`` lists the ones it does.
    """
    from urllib.parse import quote

    # Attribution, not authorization: the removal is ungated and stays ungated,
    # and the stamp names who withdrew the work in the deployment's record of
    # it. The web relay stamps its removals the same way, so a queue row
    # withdrawn from the agent and one withdrawn from a panel reach the bridge
    # as the same request.
    headers = _with_owner(None)

    status, body = await anyio.to_thread.run_sync(
        lambda: _http_delete_json(f"/queue/items/{quote(uid, safe='')}", headers=headers, lane=lane)
    )
    if status != 200:
        return _relay_refusal(
            body,
            status,
            fallback_hints=[
                "Re-read queue_list — the uid must be a PENDING item's item_uid; a "
                "running plan is stopped with stop_run, never removed."
            ],
        )

    await notify_agent_activity_async("queue_remove", "run", detail="item-removed")
    return json.dumps(body)
