"""Stateless adapter over bluesky-queueserver's RE manager.

The bridge is the sole facade in front of the queue server: panels, MCP tools,
and the agent never see a qserver API. This module is the one place that speaks
it. Everything here is a thin, typed translation of
``bluesky-queueserver-api``'s ``REManagerAPI`` — the manager (and the Redis it
persists to) is the single source of truth for queue and history, so this class
deliberately caches nothing about them. The only state it owns is the client
handle, the resolved connector type, and the environment-lifecycle policy.

Two responsibilities beyond pass-through:

**Environment ownership.** Queueserver's worker environment is opened and closed
by the bridge and nobody else — it is never exposed to panels or MCP. The bridge
opens it at startup (with bounded retry; connecting devices can take tens of
seconds) when the resolved connector speaks Channel Access, and never on a
deployment serving the simulator in process, where a closed environment is the correct, healthy steady
state. :meth:`QueueBackend.ensure_environment` is both the startup call and the
re-open path when something else closed the environment underneath a deployment
that is supposed to be able to execute.

**Capability derivation.** :meth:`QueueBackend.capability` answers "can plans
actually execute in this deployment, and if not, why not" as a machine-readable
record. It is fail-closed in every direction: an unreadable project config, an
unconfigured manager, and an unreachable manager all yield
``can_execute: False`` with distinct reason codes, so no deployment can ever
advertise an execution ability it does not have. The reason codes are also the
vocabulary every consumer branches on, which is why one of them
(:data:`REASON_CONTROL_TARGET_MISMATCH`) is defined here even though only the
host-side MCP server can mint it — see the comment on that constant.

**Emergency abort.** :meth:`QueueBackend.abort` is the one place where this
module composes several manager calls into a single operator-facing operation,
because upstream's Run Engine will not abort a plan that is still running — it
must be paused first. Everything that composition needs to get right (which
pause option, how long to wait, what "already paused" and "it finished while we
were pausing" mean) is stated in that method's docstring.

All failures leave this module as one of the :class:`QueueBackendError`
subclasses below, each carrying a stable ``reason`` code. :data:`REFUSAL_REASONS`
gives every such code its HTTP status and whether retrying can help; the route
layer reads both from it and puts the code on the wire.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from bluesky_queueserver_api.comm_base import RequestFailedError, RequestTimeoutError

from osprey.utils.launch_token import LAUNCH_TOKEN_INVALID, LAUNCH_TOKEN_REQUIRED
from osprey_connectors.posture_store import RESERVED_OWNER_KWARG

logger = logging.getLogger("osprey.services.bluesky_bridge.queue_backend")

# Read by `bluesky_queueserver_api` itself when `REManagerAPI` is constructed
# with no explicit address (see `comm_base`), so the compose spec is the only
# place these are set. Named here because `from_env` gates on the control
# address: no address means no manager was deployed at all, which is a
# different — and differently actionable — failure than a deployed manager that
# will not answer.
QSERVER_CONTROL_ADDRESS_ENV = "QSERVER_ZMQ_CONTROL_ADDRESS"

# What a bridge with no queue server says on every surface: the fact and the
# operator's remedy.
MANAGER_NOT_CONFIGURED_DETAIL = (
    "No queue server is configured for this deployment "
    f"({QSERVER_CONTROL_ADDRESS_ENV} is unset), so plans cannot be executed. "
    "Redeploy so the rendered bridge names its queue server."
)

EXTERNAL_WORKER_ENV = "BLUESKY_EXTERNAL_WORKER"
"""Set (to ``"1"``) by the compose render when this lane fronts a facility-run
RE Manager (``bluesky.external:`` in the profile). Environment ownership
follows the flag: an external worker's environment is opened, closed, and
rebuilt by whoever runs it — never by this bridge, whose role there is a
client of the manager, not its supervisor."""


def _external_worker_from_env() -> bool:
    """Whether the compose render declared this lane's worker external."""
    return os.environ.get(EXTERNAL_WORKER_ENV, "").strip() not in ("", "0")


EXTERNAL_PARAM_SCHEMAS_ENV = "BLUESKY_EXTERNAL_PARAM_SCHEMAS"
"""JSON mapping ``"<plan>.<parameter>"`` → in-container path of a
facility-published JSON Schema file, written by the compose render from
``bluesky.external.parameter_schemas``. Consumed by
:meth:`QueueBackend.external_plan_catalog` to graft each schema onto its
parameter, so a document-shaped parameter (a GEECS ``ScanRequest``, say)
reaches the panel as a real nested form rather than one opaque field."""


def _external_parameter_schemas() -> dict[str, dict[str, Any]]:
    """The grafted-schema documents, keyed ``"<plan>.<parameter>"``.

    Read from :data:`EXTERNAL_PARAM_SCHEMAS_ENV` and loaded per call — the
    files are small, mounted read-only, and a catalog fetch is rare. Fail-open
    per entry: a missing or unparseable file is logged and skipped, and the
    catalog serves that parameter un-grafted — a degraded form is honest, a
    missing plan is not. (The build validates these files exist and parse, so
    a failure here means the mount itself moved underneath the container.)
    """
    raw = os.environ.get(EXTERNAL_PARAM_SCHEMAS_ENV, "").strip()
    if not raw:
        return {}
    try:
        mapping = json.loads(raw)
    except ValueError:
        logger.warning(
            "%s is not valid JSON; serving un-grafted schemas", EXTERNAL_PARAM_SCHEMAS_ENV
        )
        return {}
    schemas: dict[str, dict[str, Any]] = {}
    for key, path in mapping.items() if isinstance(mapping, dict) else []:
        try:
            with open(path) as fh:
                document = json.load(fh)
            if isinstance(document, dict):
                schemas[str(key)] = document
            else:
                raise ValueError("top level is not a JSON object")
        except Exception as exc:
            logger.warning("parameter schema for %r unreadable (%s); serving un-grafted", key, exc)
    return schemas


def _decoded_default(text: Any) -> dict[str, Any]:
    """The schema keywords stating a manager-encoded default, or none.

    The manager sends each default as Python literal text. A string, boolean
    or number decodes to its value and JSON type, so a form shows and sends
    what the plan declared. Anything else — text that is not a literal, a
    value that is not text, ``None`` or a container — states nothing, and the
    plan applies its own default when the field is left blank.
    """
    if not isinstance(text, str):
        return {}
    try:
        value = ast.literal_eval(text)
    except Exception:
        return {}
    if isinstance(value, bool):
        return {"default": value, "type": "boolean"}
    if isinstance(value, int | float):
        return {"default": value, "type": "number"}
    if isinstance(value, str):
        return {"default": value, "type": "string"}
    return {}


# The item-metadata key carrying OSPREY's own run id through queueserver and
# into the RunEngine's start documents, which is how live rows and Tiled results
# are matched back to the run the operator enqueued.
RUN_ID_META_KEY = "osprey_run_id"

# The item-metadata key carrying the plan's own identity — its name and the
# kwargs it was enqueued with — along the same path. Start documents are the
# only place a completed run's plan identity survives into Tiled, so this stamp
# is what lets results be rendered as the plan the operator actually asked for.
PLAN_META_KEY = "osprey_plan"

# The item-metadata key carrying the owner who enqueued the item. The owner
# reaches the worker as a reserved kwarg, which is stripped before anything
# renders or replays the item's plan arguments; this stamp is the copy that
# stays readable on the item itself, so a queue row and a history entry still
# name their owner once the enqueuing process is gone.
OWNER_META_KEY = "osprey_owner"

# The item-metadata keys carrying the conversation id and the ``tool_use_id`` of
# the tool call that enqueued the item. Metadata only, never plan kwargs: an
# external worker's manager binds kwargs against the plan's signature. Item
# metadata rides into the run's start document, so a finished run names the
# tool call that queued it.
SESSION_META_KEY = "osprey_session_id"
TOOL_USE_META_KEY = "osprey_tool_use_id"

# Manager states in which a plan is under way (or about to be). Enqueuing during
# one of these is an armed operation — the item joins a queue that is already
# draining toward hardware — so the route layer gates it behind the launch
# token. Transitional environment states are deliberately absent: opening or
# closing the environment moves nothing.
QUEUE_ACTIVE_MANAGER_STATES = frozenset(
    {"starting_queue", "executing_queue", "executing_task", "paused"}
)

# The manager state in which the Run Engine is paused and therefore abortable.
# Upstream's `re_abort`/`re_stop`/`re_halt` all require it (see
# `QueueBackend.abort`), so the abort composition targets this state by name.
PAUSED_MANAGER_STATE = "paused"

# The manager state meaning nothing is under way. Reaching it while an abort is
# being prepared means the plan ended on its own — there is nothing left to
# abort, which is a different (and honest) answer from "the abort failed".
IDLE_MANAGER_STATE = "idle"

# Pause option for the abort composition. "deferred" (upstream's default) runs
# the plan on to its next checkpoint, and past the LAST checkpoint it runs the
# plan to completion — the exact opposite of what someone asking for an
# emergency abort wants. "immediate" rolls back to the previous checkpoint and
# pauses now.
ABORT_PAUSE_OPTION = "immediate"

# The polling budget for one worker-namespace function call. It is checked
# between result polls, so the call answers within this budget plus at most one
# in-flight round trip — the client bounds that one itself (`timeout_recv`), and
# a deployment that raises the client's timeout raises this ceiling with it.
# Short by design — the only caller is the read-only pre-flight, whose answer a
# human is waiting on before approving a run, and an answer that never comes is
# worse for them than "no summary available".
FUNCTION_TIMEOUT_S = 10.0

# How often the result of a submitted function is polled for. Well below the
# budget above, so a fast function (the common case: a plan walked in
# milliseconds) is reported back promptly rather than at a coarse tick.
FUNCTION_POLL_INTERVAL_S = 0.1

# Capability reason codes. `can_execute: True` carries `executable`; every other
# code is a distinct, machine-readable "no" that panels and MCP tools branch on
# and that the operator-facing detail text explains.
REASON_EXECUTABLE = "executable"
REASON_BROWSE_ONLY_CONNECTOR = "browse_only_connector"
REASON_UNSUPPORTED_CONNECTOR = "unsupported_connector"
REASON_CONFIG_UNREADABLE = "config_unreadable"
REASON_MANAGER_NOT_CONFIGURED = "manager_not_configured"
REASON_MANAGER_UNREACHABLE = "manager_unreachable"

# The one reason in this vocabulary that this module never mints itself.
#
# A bridge serves exactly one plan lane, wired at render time to one control
# target, and it does not know — must not know — which target the agent session
# is currently pointed at: that lives in a state file written by the controls
# MCP server on the host, which a bridge container cannot see. So the host-side
# bluesky MCP server is what compares the recorded control target against the
# target this deployment's lane serves, and what refuses `queue_add` and
# `queue_start` while the two differ on a single-lane deployment (every
# deployment, until a second lane is opted into).
#
# The code lives here anyway, beside the reasons it stands with, because this
# module is where the capability vocabulary is defined: panels, the JS queue
# client and the MCP tools all branch on these strings, and a code minted in one
# layer but unknown to the others is as useless to them as no code at all. The
# host-side tool module spells the string again rather than importing it (this
# module pulls in `bluesky-queueserver-api`, which that server refuses to
# depend on) and a test pins the two spellings equal.
REASON_CONTROL_TARGET_MISMATCH = "control_target_mismatch"

# The reasons a backend failure carries beyond the capability vocabulary.
REASON_QUEUE_BACKEND_ERROR = "queue_backend_error"
REASON_QUEUE_REQUEST_REJECTED = "queue_request_rejected"
REASON_INVALID_ITEM = "invalid_item"
REASON_ENVIRONMENT_UNAVAILABLE = "environment_unavailable"
REASON_NOTHING_RUNNING = "nothing_running"
REASON_ABORT_PAUSE_TIMEOUT = "abort_pause_timeout"
REASON_FUNCTION_TIMEOUT = "function_timeout"
REASON_FUNCTION_FAILED = "function_failed"

# The codes the bridge's routes mint themselves, declared here beside the
# backend's because every surface — panels, the JS queue client, the MCP tools —
# branches on these strings, and a code minted in one layer but unknown to the
# others is a code nobody can answer.
REASON_INTERRUPTED_ITEM_IN_QUEUE = "interrupted_item_in_queue"
REASON_MANAGER_NOT_IDLE = "manager_not_idle"
REASON_QUEUE_CHANGED_SINCE_APPROVAL = "queue_changed_since_approval"
# A list that names another queue than the status read beside it: the queue moved
# between the two reads, so neither describes what the manager holds now.
REASON_QUEUE_CHANGED_WHILE_READ = "queue_changed_while_read"
REASON_UNKNOWN_DEVICE = "unknown_device"
REASON_PLAN_REGISTRY_UNREADABLE = "plan_registry_unreadable"
REASON_STALE_DRAFT_REVISION = "stale_draft_revision"
REASON_DRAFT_REVISION_ALREADY_LAUNCHED = "draft_revision_already_launched"
# An add the manager did not answer, on a queue that could not be read after
# it: the item may or may not be queued, so the revision stays reserved.
REASON_ENQUEUE_OUTCOME_UNKNOWN = "enqueue_outcome_unknown"
# An add into a queue that runs by itself, from a caller that holds the launch
# token and did not state that a person confirmed the request.
REASON_CONFIRMATION_REQUIRED = "confirmation_required"
REASON_SESSION_PLAN_UNVALIDATED = "session_plan_unvalidated"
REASON_SESSION_PLAN_NOT_IN_NAMESPACE = "session_plan_not_in_namespace"
REASON_PLAN_NAME_MISMATCH = "plan_name_mismatch"
REASON_NO_DRAFT = "no_draft"
REASON_USE_THE_QUEUE = "use_the_queue"
REASON_RUN_NOT_FINISHED = "run_not_finished"
REASON_UNSUPPORTED_FORMAT = "unsupported_format"
REASON_TILED_NOT_CONFIGURED = "tiled_not_configured"
REASON_TILED_UNAVAILABLE = "tiled_unavailable"
REASON_UNKNOWN_RUN = "unknown_run"
REASON_NOTHING_STORED = "nothing_stored"
REASON_AMBIGUOUS_TABLE = "ambiguous_table"
REASON_EXPORT_FAILED = "export_failed"


@dataclass(frozen=True)
class ReasonRecord:
    """How the queue surface answers one refusal reason.

    Attributes:
        status: The HTTP status the refusal is answered with.
        retryable: True only when the same request can succeed unchanged later.
    """

    status: int
    retryable: bool


# Every refusal reason has exactly one row: each `REASON_*` constant except
# `REASON_EXECUTABLE`, which is not a refusal, the `reason` of every
# `QueueBackendError` subclass except `ExecutionUnavailableError`, whose
# instances carry their capability's reason, every code the routes mint, and
# the two launch-token codes `osprey.utils.launch_token` owns. Every surface
# that answers a refusal reads its status and retryability here.
REFUSAL_REASONS: Mapping[str, ReasonRecord] = MappingProxyType(
    {
        REASON_BROWSE_ONLY_CONNECTOR: ReasonRecord(409, False),
        REASON_UNSUPPORTED_CONNECTOR: ReasonRecord(409, False),
        REASON_CONFIG_UNREADABLE: ReasonRecord(409, False),
        REASON_MANAGER_NOT_CONFIGURED: ReasonRecord(409, False),
        REASON_MANAGER_UNREACHABLE: ReasonRecord(503, True),
        REASON_CONTROL_TARGET_MISMATCH: ReasonRecord(409, False),
        REASON_ENVIRONMENT_UNAVAILABLE: ReasonRecord(503, True),
        REASON_ABORT_PAUSE_TIMEOUT: ReasonRecord(503, True),
        REASON_QUEUE_REQUEST_REJECTED: ReasonRecord(409, False),
        REASON_NOTHING_RUNNING: ReasonRecord(409, False),
        REASON_INVALID_ITEM: ReasonRecord(400, False),
        REASON_FUNCTION_TIMEOUT: ReasonRecord(500, False),
        REASON_FUNCTION_FAILED: ReasonRecord(500, False),
        REASON_QUEUE_BACKEND_ERROR: ReasonRecord(500, False),
        LAUNCH_TOKEN_REQUIRED: ReasonRecord(503, False),
        LAUNCH_TOKEN_INVALID: ReasonRecord(403, False),
        REASON_INTERRUPTED_ITEM_IN_QUEUE: ReasonRecord(409, False),
        REASON_MANAGER_NOT_IDLE: ReasonRecord(409, False),
        REASON_QUEUE_CHANGED_SINCE_APPROVAL: ReasonRecord(409, False),
        REASON_QUEUE_CHANGED_WHILE_READ: ReasonRecord(503, True),
        REASON_UNKNOWN_DEVICE: ReasonRecord(400, False),
        REASON_PLAN_REGISTRY_UNREADABLE: ReasonRecord(503, True),
        REASON_STALE_DRAFT_REVISION: ReasonRecord(409, False),
        REASON_DRAFT_REVISION_ALREADY_LAUNCHED: ReasonRecord(409, False),
        REASON_ENQUEUE_OUTCOME_UNKNOWN: ReasonRecord(504, False),
        REASON_CONFIRMATION_REQUIRED: ReasonRecord(409, False),
        REASON_SESSION_PLAN_UNVALIDATED: ReasonRecord(409, False),
        REASON_SESSION_PLAN_NOT_IN_NAMESPACE: ReasonRecord(409, False),
        REASON_PLAN_NAME_MISMATCH: ReasonRecord(409, False),
        REASON_NO_DRAFT: ReasonRecord(409, False),
        REASON_USE_THE_QUEUE: ReasonRecord(410, False),
        REASON_RUN_NOT_FINISHED: ReasonRecord(409, False),
        REASON_UNSUPPORTED_FORMAT: ReasonRecord(400, False),
        REASON_TILED_NOT_CONFIGURED: ReasonRecord(409, False),
        REASON_TILED_UNAVAILABLE: ReasonRecord(503, True),
        REASON_UNKNOWN_RUN: ReasonRecord(404, False),
        REASON_NOTHING_STORED: ReasonRecord(409, False),
        REASON_AMBIGUOUS_TABLE: ReasonRecord(409, False),
        REASON_EXPORT_FAILED: ReasonRecord(502, False),
    }
)

# The env var naming which plan LANE this bridge process is — the service key
# of its own config block (`bluesky`, `bluesky_va`, `bluesky_live`), written
# into the lane's compose environment at render time.
#
# It exists because a two-lane deployment mounts ONE config.yml in both
# bridges: `control_system.type` is the same string in both containers, so the
# config alone cannot tell a bridge which of the two lanes it is. The container
# knows; this is how it says so. Unset means the single-lane deployment every
# project has rendered so far, whose block has always been `services.bluesky`.
LANE_ENV = "OSPREY_BLUESKY_LANE"

# The lane every deployment has until a second one is opted into.
DEFAULT_LANE = "bluesky"

# The one-line flip that turns a browse-only deployment into an executing one.
# Carried in the capability detail so the refusal tells the operator exactly
# what to do rather than only what went wrong.
FLIP_COMMAND = "osprey set config.control_system.connector.virtual_accelerator.serving=container"

# Same exception set `_resolve_control_system_type` treats as "no readable
# config" — see `_resolve_connector_type` for why this module probes for it
# separately instead of accepting that helper's fail-safe type, the simulator in
# process.
_CONFIG_READ_ERRORS = (FileNotFoundError, KeyError, RuntimeError)


def _resolve_control_system_type() -> str:
    """Read ``control_system.type`` from the bridge's mounted project config.

    Single source of truth (Connector = the single control-system interface):
    the type and the simulator's ``serving`` leaf decide whether the Bluesky
    stack runs over real Channel Access (the simulator served from its container,
    or live hardware) or browses the simulator in process — see the
    ``demo`` preset's ``config.control_system.type`` comment.

    Fail-SAFE default: the factory's own fallback,
    ``resolve_control_system_type(None)``, whenever the config can't be read at
    all (no project config context — most unit-test environments — or a
    transient lookup failure). That is the simulator, which an unreadable config
    serves in process (:func:`_resolve_lane_transport`), so it never touches
    Channel Access and can never silently be reported as able to move hardware.
    """
    from osprey_connectors.config import get_config_value
    from osprey_connectors.types import resolve_control_system_type

    fallback = resolve_control_system_type(None)
    try:
        control_system_type = get_config_value("control_system.type", None)
    except _CONFIG_READ_ERRORS:
        return fallback

    if not isinstance(control_system_type, str) or not control_system_type:
        return fallback
    return control_system_type


def _resolve_lane_transport(connector_type: str) -> str | None:
    """The wire this lane's worker speaks, for the lane's *connector_type*.

    In process when the config cannot be read, or when its ``serving`` leaf
    holds a value no reader accepts: the fail-safe side, which never claims a
    lane can move hardware.
    """
    from osprey_connectors.types import TRANSPORT_IN_PROCESS, connector_transport

    try:
        return connector_transport(_control_system_section(), connector_type)
    except ValueError:
        return TRANSPORT_IN_PROCESS


def _control_system_section() -> dict[str, Any]:
    """The mounted config's ``control_system:`` mapping, or an empty one.

    Empty is the same answer :func:`_resolve_control_system_type` fails safe to:
    a deployment whose config cannot be read has declared nothing, and every
    resolver that takes this section already reads "nothing declared" as the
    fail-closed side.
    """
    from osprey_connectors.config import get_config_value

    try:
        section = get_config_value("control_system", {})
    except _CONFIG_READ_ERRORS:
        return {}
    return section if isinstance(section, dict) else {}


def _declared_lane_target(lane: str) -> str | None:
    """The target ``services.<lane>.target`` declares, or ``None`` when it says nothing.

    ``None`` covers both an unreadable config and the single-lane deployment
    every project has rendered so far, whose block has never carried the key —
    the two want the same answer, which is "this lane declares no target".
    """
    from osprey_connectors.config import get_config_value

    try:
        declared = get_config_value(f"services.{lane}.target", None)
    except _CONFIG_READ_ERRORS:
        return None
    return declared if isinstance(declared, str) and declared else None


def resolve_lane_connector_type() -> tuple[str, str | None]:
    """The connector type this lane's queueserver worker builds, and how it degraded.

    A resolution ladder, top rung wins, because a lane's declared target and the
    deployment's own ``control_system.type`` are two different facts and a
    two-lane deployment is exactly where they disagree:

    1. The lane declares NO target — an older render, or a config the bridge
       cannot read — so ``control_system.type`` is the answer. Such a lane
       cannot execute plans (see :func:`require_lane_target`).
    2. The lane declares a target that RESOLVES on this deployment: that type.
       It is also the key of the block the connector's settings come from, so
       a VA lane beside a live baseline is built from
       ``control_system.connector.virtual_accelerator`` alone.
    3. The lane declares a target this deployment cannot resolve. The LIVE lane
       of a virtual-accelerator baseline is the shipped case: it declares
       ``live`` and the config carries no live connector block, because its
       gateway is a facility address no build can verify and
       ``${EPICS_CA_NAME_SERVERS:?}`` is what supplies it at ``osprey up``. The
       answer stays ``control_system.type`` — what that lane has always built —
       so it keeps reading, but its writes are refused: the connector's verdict
       answers each one ``target_unknown``, because the declared target does
       not resolve. The mismatch is *reported* rather than absorbed: the lane
       addresses one machine with a type the config tied to another.
    4. Nothing usable at all: the fail-safe type, the simulator, which an
       unreadable config serves in process, so it never touches Channel Access.

    Never raises, for the same reason :func:`resolve_lane_identity` does not.

    Returns:
        ``(connector_type, lane_degraded)``. ``lane_degraded`` is ``None``
        except on rung 3, where it is the operator-facing sentence naming the
        target the lane declared against the type it actually built.
    """
    from osprey_connectors.types import EPICS, resolve_target

    lane = os.environ.get(LANE_ENV) or DEFAULT_LANE
    baseline_type = _resolve_control_system_type()

    declared = _declared_lane_target(lane)
    if declared is None:
        return baseline_type, None

    try:
        return resolve_target(_control_system_section(), declared), None
    except ValueError:
        return baseline_type, (
            f"Lane {lane!r} declares the {declared!r} target, which this deployment "
            f"cannot resolve to a control system, so its worker is built as "
            f"{baseline_type!r} — the deployment baseline — and its writes are "
            f"refused because its target does not resolve. Configure the connector "
            f"block for the machine this lane addresses "
            f"(control_system.connector.{EPICS}, say) to make the lane concrete."
        )


def lane_tier_allows(section: Any) -> bool:
    """Whether this lane's worker could be allowed to write at all.

    The startup half of the write verdict, the half that does not move while
    the process runs: :func:`osprey_connectors.posture_store.backstop_verdict`
    allows (not a read-only run, and a login tier of ``asked`` or ``allowed``, in
    that verdict's own order), and the lane is not degraded. The tier is
    target-blind — a tier that arms writes arms them for every machine, and the
    person's switch picks which one — so it is the tier, not any one connector
    block, that decides.

    A degraded lane (rung 3 of :func:`resolve_lane_connector_type`) is never
    allowed: it addresses a machine this deployment cannot resolve, so the
    connector's verdict refuses each of its writes as ``target_unknown``, and
    this answer agrees with it.

    Each write is still decided on its own, by the connector's verdict for the
    owner the plan wrapper bound. This never reads a record. Never raises.
    """
    from osprey_connectors.posture_store import backstop_verdict

    return backstop_verdict(section).allowed and resolve_lane_connector_type()[1] is None


def resolve_lane_identity() -> tuple[str, str | None]:
    """This bridge's lane and the control target that lane serves.

    STATIC, and deliberately so. Both halves come from things fixed when the
    deployment was rendered — the container's own env var and its own
    ``services.<lane>.target`` block — and NEITHER may come from session state.
    The bridge cannot read that state even if this function wanted to: the
    deployment's target lives in the control-context record on the HOST,
    outside every bridge container's filesystem. Which is the whole
    producer split: each lane publishes what it is, and the host composes the
    active/inactive view by comparing that against the deployment's target,
    which it alone can see. A lane identity that moved on a switch would make
    the two layers disagree about a fact only one of them is entitled to.

    The build writes every lane's target or refuses the render, so a lane with
    none is an older render or an unreadable config. Its target is ``None``,
    never a guess: :func:`require_lane_target` refuses what needs one.

    Never raises: a lane identity is part of a fail-closed record, so an
    unreadable config yields a lane with no target rather than a half-built
    capability.

    Returns:
        ``(lane, lane_target)`` — the lane's service key, and the target its
        block declares, or ``None`` when it declares none.
    """
    lane = os.environ.get(LANE_ENV) or DEFAULT_LANE
    return lane, _declared_lane_target(lane)


def require_lane_target(action: str) -> str:
    """This lane's target, or a refusal of *action* naming the missing key.

    Raises:
        RuntimeError: The lane's block declares no target.
    """
    lane, target = resolve_lane_identity()
    if target is None:
        raise RuntimeError(
            f"refusing to {action}: services.{lane}.target is not set, so the machine "
            f"this lane runs plans on is not known. Rebuild the project."
        )
    return target


class QueueBackendError(Exception):
    """Base class for every failure this adapter reports.

    ``reason`` is the stable, machine-readable code the route layer puts on the
    wire; the message is the human half.
    """

    reason = REASON_QUEUE_BACKEND_ERROR


class QueueUnavailableError(QueueBackendError):
    """The RE manager could not be reached at all (unconfigured or not answering)."""

    reason = REASON_MANAGER_UNREACHABLE


class ManagerNotConfiguredError(QueueUnavailableError):
    """This deployment names no queue server, so there is no manager to reach.

    A :class:`QueueUnavailableError` by kind, so every caller that treats "no
    manager to talk to" as one case keeps doing so; its own reason tells a
    client that only an operator can fix it.
    """

    reason = REASON_MANAGER_NOT_CONFIGURED


class QueueRequestRejectedError(QueueBackendError):
    """The manager was reached and refused the request (bad state, unknown uid, ...)."""

    reason = REASON_QUEUE_REQUEST_REJECTED


class QueueItemInvalidError(QueueBackendError):
    """The item itself is malformed, so the manager is never asked to hold it.

    Distinct from :class:`QueueRequestRejectedError` because the two send the
    caller to different places: a rejection is the manager's answer about the
    queue's state, which a re-read explains, while this one is about the
    request the caller composed, which only the caller can correct.
    """

    reason = REASON_INVALID_ITEM


class EnvironmentUnavailableError(QueueBackendError):
    """The worker environment is not open and could not be opened."""

    reason = REASON_ENVIRONMENT_UNAVAILABLE


class NothingRunningError(QueueBackendError):
    """An abort was asked for while no plan was under way.

    Not a failure of the halt path: the manager was reached and answered, and
    the honest answer is that there is nothing to stop. Distinct from
    :class:`QueueRequestRejectedError` so callers can say "nothing is running"
    rather than relaying a generic manager refusal.
    """

    reason = REASON_NOTHING_RUNNING


class AbortPauseTimeoutError(QueueBackendError):
    """The Run Engine never reached the paused state an abort requires.

    The plan may well still be running. This is the one abort outcome that must
    never be reported as a halt: whoever asked is entitled to know immediately
    that the machine did not stop, so they can reach for their facility's own
    means.
    """

    reason = REASON_ABORT_PAUSE_TIMEOUT


class FunctionTimeoutError(QueueBackendError):
    """A worker-namespace function did not finish inside its budget.

    The manager accepted the call and may well still be running it; what timed
    out is this process's willingness to wait. Distinct from
    :class:`QueueUnavailableError` because the manager is answering perfectly
    well — the caller learns "no result yet", not "no queue server".
    """

    reason = REASON_FUNCTION_TIMEOUT


class FunctionFailedError(QueueBackendError):
    """The manager ran a worker-namespace function and the task itself failed.

    The manager was reached, accepted the call, ran it, and reported back that
    it did not succeed — a function that raised, one whose return value could
    not be serialized, or a result the manager no longer holds. The message
    carries whatever the manager said about it.
    """

    reason = REASON_FUNCTION_FAILED


class ExecutionUnavailableError(QueueBackendError):
    """This deployment cannot execute plans; carries the capability's reason code."""

    reason = "execution_unavailable"

    def __init__(self, capability: Capability) -> None:
        super().__init__(capability.detail)
        self.capability = capability
        self.reason = capability.reason


@dataclass(frozen=True)
class Capability:
    """Whether plans can execute in this deployment, and why not when they cannot.

    Attributes:
        can_execute: True only when a reachable manager is backed by a connector
            that can drive real Channel Access, and exactly when ``reason`` is
            :data:`REASON_EXECUTABLE`.
        reason: Machine-readable code — :data:`REASON_EXECUTABLE` or a key of
            :data:`REFUSAL_REASONS`. Construction fails on any other code.
        detail: Operator-facing explanation. For a browse-only in-process
            deployment it names the exact command that flips it.
        lane: The plan lane this bridge is — its own service key
            (``bluesky``/``bluesky_va``/``bluesky_live``).
        lane_target: The control target that lane serves, one of
            :data:`~osprey_connectors.types.CONTROL_TARGETS`, or ``None`` when its
            block declares none (and then the lane cannot execute). Fixed at
            render time; see :func:`resolve_lane_identity` for why it can never
            be the DEPLOYMENT's target.
        lane_degraded: ``None`` on a lane whose declared target resolves to a
            connector type this deployment configured, which is every lane that
            is fully described. Otherwise the sentence naming what the lane
            declared against what its worker was actually built as — see rung 3
            of :func:`resolve_lane_connector_type`. Independent of
            ``can_execute``: such a lane executes plans perfectly well, against
            a machine the config never tied to its target.
        worker_open: Whether the manager reports an open worker environment,
            ``None`` when ``can_execute`` is False and it was not asked. A
            closed worker does not change ``can_execute``: every Start opens it.
        worker_error: Why this bridge's last attempt to open the worker failed,
            ``None`` when it did not fail or the worker is open.
    """

    can_execute: bool
    reason: str
    detail: str
    lane: str
    lane_target: str | None
    lane_degraded: str | None = None
    worker_open: bool | None = None
    worker_error: str | None = None

    def __post_init__(self) -> None:
        executable = self.reason == REASON_EXECUTABLE
        if not executable and self.reason not in REFUSAL_REASONS:
            raise ValueError(f"capability reason {self.reason!r} is not a declared reason")
        if self.can_execute != executable:
            raise ValueError(
                f"can_execute={self.can_execute} contradicts capability reason {self.reason!r}"
            )

    @property
    def retryable(self) -> bool:
        """Whether asking again can help: never when executable, else the reason's record."""
        if self.can_execute:
            return False
        return REFUSAL_REASONS[self.reason].retryable

    def to_dict(self) -> dict[str, Any]:
        """The capability as the JSON object the status surface publishes."""
        return {
            "can_execute": self.can_execute,
            "reason": self.reason,
            "detail": self.detail,
            "lane": self.lane,
            "lane_target": self.lane_target,
            "lane_degraded": self.lane_degraded,
            "retryable": self.retryable,
            "worker_open": self.worker_open,
            "worker_error": self.worker_error,
        }


def _resolve_connector_type() -> str | None:
    """The deployment's ``control_system.type``, or ``None`` when it can't be read.

    Delegates the actual lookup to :func:`_resolve_control_system_type`, which
    fails safe to the simulator in process when the project config is
    unreadable. That is the right *safety* answer — an unreadable config must
    never connect to hardware — but it collapses two situations the capability
    record needs to keep apart: a deployment that deliberately serves the
    simulator in process (serve it from its container to fix it) and one whose
    config the bridge simply could not read (fix the mount). So read the config
    once to learn whether it is readable at all, then let the shared helper
    produce the value.
    """
    from osprey_connectors.config import get_config_value

    try:
        get_config_value("control_system.type", None)
    except _CONFIG_READ_ERRORS:
        return None
    return _resolve_control_system_type()


def is_environment_open(status: dict[str, Any]) -> bool:
    """True if the manager reports a live worker environment."""
    return bool(status.get("worker_environment_exists"))


def is_queue_active(status: dict[str, Any]) -> bool:
    """True if the manager is running a plan or on its way to running one."""
    return status.get("manager_state") in QUEUE_ACTIVE_MANAGER_STATES


def run_id_of(item: dict[str, Any]) -> str | None:
    """The OSPREY run id carried in a queue or history item's metadata, if any.

    Queueserver's ``meta`` is whatever the enqueuer put there, so this tolerates
    items that predate — or simply lack — the key.
    """
    meta = item.get("meta")
    if isinstance(meta, dict):
        run_id = meta.get(RUN_ID_META_KEY)
        if isinstance(run_id, str):
            return run_id
    return None


class QueueBackend:
    """Typed, stateless adapter over one queueserver RE manager.

    Args:
        manager: A connected ``bluesky_queueserver_api`` ``REManagerAPI`` (the
            ``zmq.aio`` flavour in production), or ``None`` when no manager is
            deployed. Injected rather than constructed so tests can drive a
            mocked client; use :meth:`from_env` for the production path.
        env_open_attempts: How many times to ask the manager to open the
            environment before giving up.
        env_open_polls: Status polls to wait per attempt for the environment to
            come up. Connecting devices can take tens of seconds, so the default
            window is generous.
        env_poll_interval: Seconds between those polls.
        abort_pause_polls: Status polls to wait for the Run Engine to reach the
            paused state during an abort. Multiplied by ``abort_poll_interval``
            this is one window's SLEEP budget only (10s at the defaults; the
            wait for the run to end after ``re_abort`` gets the same) — it
            excludes the manager round trips, so it is not the whole abort's
            latency. The true worst case adds every call the composition makes,
            each bounded by the queueserver client's own per-request timeout
            (2.0s by default): 1 initial status + 1 initial ``re_pause`` + 20
            poll statuses + 19 ``re_pause`` re-issues + ``queue_get`` +
            ``queue_autostart`` + ``re_abort`` + 20 settle statuses, i.e. 64
            round trips, for ~148s in total at the defaults. That figure, and
            the one disarm that the route adds, are what
            the layered clients budget against (the bluesky-web sidecar's
            ``queue_relay._ABORT_TIMEOUT`` and the MCP ``stop_run`` tool both
            allow 180s); change these defaults and those two must move with
            them. The sleep budget stays deliberately short regardless — an
            operator waiting on a halt must get an answer, one way or the
            other, in seconds.
        abort_poll_interval: Seconds between those polls.
        function_timeout: Polling budget for :meth:`function_execute`, in
            seconds. Unlike the abort budget above it counts the whole call
            rather than only the sleeps — but it is checked between polls, so
            the ceiling is this budget plus one in-flight round trip, which the
            client bounds on its own (``timeout_recv``).
        function_poll_interval: Seconds between those result polls.
    """

    def __init__(
        self,
        manager: Any | None,
        *,
        env_open_attempts: int = 3,
        env_open_polls: int = 30,
        env_poll_interval: float = 1.0,
        abort_pause_polls: int = 20,
        abort_poll_interval: float = 0.5,
        function_timeout: float = FUNCTION_TIMEOUT_S,
        function_poll_interval: float = FUNCTION_POLL_INTERVAL_S,
        external_worker: bool = False,
    ) -> None:
        self._manager = manager
        self._external_worker = external_worker
        # Why the last attempt to open the worker environment failed.
        self._environment_error: str | None = None
        self._env_open_attempts = env_open_attempts
        self._env_open_polls = env_open_polls
        self._env_poll_interval = env_poll_interval
        self._abort_pause_polls = abort_pause_polls
        self._abort_poll_interval = abort_poll_interval
        self._function_timeout = function_timeout
        self._function_poll_interval = function_poll_interval

    @classmethod
    def from_env(cls, **kwargs: Any) -> QueueBackend:
        """Build a backend against the manager the compose spec points at.

        Returns a backend with no manager — every call fail-closed, capability
        ``manager_not_configured`` — when ``QSERVER_ZMQ_CONTROL_ADDRESS`` is
        unset, which is the normal shape of a browse-only deployment that ships
        no queue server at all. The address and CurveZMQ public key are read by
        ``REManagerAPI`` itself from the environment.
        """
        kwargs.setdefault("external_worker", _external_worker_from_env())

        if not os.environ.get(QSERVER_CONTROL_ADDRESS_ENV):
            logger.info(
                "%s unset - queue backend running without a manager (browse-only)",
                QSERVER_CONTROL_ADDRESS_ENV,
            )
            return cls(None, **kwargs)

        from bluesky_queueserver_api.zmq.aio import REManagerAPI

        if kwargs.get("external_worker"):
            logger.info(
                "%s set - fronting an externally-run RE Manager at %s; this bridge "
                "will not open, close, or rebuild its worker environment",
                EXTERNAL_WORKER_ENV,
                os.environ.get(QSERVER_CONTROL_ADDRESS_ENV),
            )
        return cls(REManagerAPI(), **kwargs)

    # ---------------------------------------------------------------- plumbing

    def _require_manager(self) -> Any:
        if self._manager is None:
            raise ManagerNotConfiguredError(MANAGER_NOT_CONFIGURED_DETAIL)
        return self._manager

    async def _call(self, method: str, /, **kwargs: Any) -> dict[str, Any]:
        """Invoke one manager method, translating its errors into ours.

        A timeout means the manager is unreachable (down, wrong address, or the
        CurveZMQ handshake failed) and is retryable; an explicit failure means
        the manager answered and said no, which is not.
        """
        manager = self._require_manager()
        try:
            result = await getattr(manager, method)(**kwargs)
        except RequestTimeoutError as exc:
            raise QueueUnavailableError(f"Queue server did not answer {method!r}: {exc}") from exc
        except RequestFailedError as exc:
            raise QueueRequestRejectedError(f"Queue server refused {method!r}: {exc}") from exc
        return dict(result) if result is not None else {}

    async def close(self) -> None:
        """Release the client's transport. Safe to call with no manager."""
        if self._manager is not None:
            await self._manager.close()

    @property
    def external_worker(self) -> bool:
        """Whether this backend fronts an externally-run RE Manager."""
        return self._external_worker

    async def external_plan_catalog(self) -> list[dict[str, Any]]:
        """The external manager's ``plans_allowed``, in ``GET /plans``' dict shape.

        The facility's startup profile — not this deployment's plan
        directories — decides what an external worker runs, so the catalog the
        panel composes against is downloaded from the manager rather than
        scanned from disk. Upstream *describes* parameters (name, default,
        per-parameter docs) but publishes no typed model, so the schema here
        is derived: an object whose properties carry those descriptions, with
        a parameter that declares no default listed as required. Upstream
        sends each default as Python literal text, decoded here into a value
        and its type; a default the form cannot carry is left to the plan,
        and that parameter stays optional. Provenance is
        ``"facility"`` — the facility authored these plans, whatever host they
        run on.

        Sorted by name so the catalog is stable across calls; entries the
        manager describes with anything other than a mapping are carried
        name-only rather than dropped — the name is the part an enqueue needs.
        """
        result = await self._call("plans_allowed")
        allowed = result.get("plans_allowed") or {}
        grafts = _external_parameter_schemas()
        catalog: list[dict[str, Any]] = []
        for name in sorted(allowed):
            desc = allowed[name] if isinstance(allowed[name], dict) else {}
            properties: dict[str, Any] = {}
            required: list[str] = []
            for param in desc.get("parameters") or []:
                if not isinstance(param, dict) or not param.get("name"):
                    continue
                pname = str(param["name"])
                prop: dict[str, Any] = {"title": pname}
                if param.get("description"):
                    prop["description"] = str(param["description"])
                if "default" in param:
                    prop.update(_decoded_default(param["default"]))
                else:
                    required.append(pname)
                properties[pname] = prop
            schema: dict[str, Any] = {"title": name, "type": "object", "properties": properties}
            if required:
                schema["required"] = required
            for pname in list(properties):
                graft = grafts.get(f"{name}.{pname}")
                if graft is None:
                    continue
                # The facility-published schema replaces the derived property,
                # keeping the manager's description when the artifact carries
                # none. Its ``$defs`` are hoisted to the top level: internal
                # ``$ref``\s are root-anchored ("#/$defs/..."), so leaving
                # them nested under the property would break every reference.
                grafted = dict(graft)
                hoisted = grafted.pop("$defs", None)
                grafted.setdefault("title", properties[pname].get("title", pname))
                if "description" not in grafted and properties[pname].get("description"):
                    grafted["description"] = properties[pname]["description"]
                properties[pname] = grafted
                if hoisted:
                    schema.setdefault("$defs", {}).update(hoisted)
            catalog.append(
                {
                    "name": name,
                    "description": str(desc.get("description") or ""),
                    "schema": schema,
                    "metadata": None,
                    "provenance": "facility",
                }
            )
        return catalog

    # ------------------------------------------------------------- queue reads

    async def status(self, *, reload: bool = False) -> dict[str, Any]:
        """The manager's status document.

        Args:
            reload: Bypass the client's short-lived status cache. Required
                wherever a stale read would be a safety question rather than a
                cosmetic one — the enqueue/start arming checks and the
                environment-open polling loop.
        """
        return await self._call("status", reload=reload)

    async def items(self) -> dict[str, Any]:
        """The queue as the manager holds it: pending ``items`` plus ``running_item``."""
        return await self._call("queue_get")

    async def history(self) -> dict[str, Any]:
        """Recent completed items, newest last, as the manager holds them."""
        return await self._call("history_get")

    async def find_run_item(self, run_id: str) -> dict[str, Any] | None:
        """The item that carries *run_id*, wherever the manager holds it, or ``None``.

        Looks through the pending items, the running item and then the
        history, each read with ``reload=True`` so a cached answer cannot hide
        an item. The queue is read first: an item that leaves it before the
        history is read was already in it when the queue was read.

        Raises:
            QueueBackendError: The manager could not be read, so whether it
                holds the item is not known.
        """
        queue_state = await self._call("queue_get", reload=True)
        candidates = [*(queue_state.get("items") or []), queue_state.get("running_item")]
        history = await self._call("history_get", reload=True)
        candidates.extend(history.get("items") or [])
        for item in candidates:
            if isinstance(item, dict) and run_id_of(item) == run_id:
                return item
        return None

    async def held_item(self, run_id: str) -> dict[str, Any] | None:
        """The pending or running item that carries *run_id*, or ``None``.

        Read with ``reload=True``. History is not searched: a finished or
        aborted run's history entry is not held by the queue.

        Raises:
            QueueBackendError: The manager could not be read.
        """
        queue_state = await self._call("queue_get", reload=True)
        for item in [*(queue_state.get("items") or []), queue_state.get("running_item")]:
            if isinstance(item, dict) and run_id_of(item) == run_id:
                return item
        return None

    async def clear_history(self) -> dict[str, Any]:
        """Drop every history entry. The running item and the queue are untouched.

        Whole-list only: the manager can also trim from an entry back to the
        oldest, but it cannot drop one entry from the middle — that is why a
        single-run removal is recorded on the OSPREY side instead
        (``history_removals.py``).
        """
        return await self._call("history_clear")

    # ---------------------------------------------------------- queue mutation

    async def add_item(
        self,
        item: Any,
        *,
        run_id: str | None = None,
        owner: str | None = None,
        session_id: str | None = None,
        tool_use_id: str | None = None,
        pos: Any = None,
        before_uid: str | None = None,
        after_uid: str | None = None,
    ) -> dict[str, Any]:
        """Append (or insert) one item into the queue.

        When a run id is given, the item also carries the plan's identity — its
        name and kwargs — under :data:`PLAN_META_KEY`, so a finished run can be
        rendered as the plan it was without consulting the queue.

        An owner rides the item twice, because the two carriers answer two
        different questions. The reserved kwarg
        (:data:`~osprey_connectors.posture_store.RESERVED_OWNER_KWARG`) is the
        only channel that reaches the worker's plan wrapper, which binds it for
        the duration of the run; :data:`OWNER_META_KEY` is the stamp that keeps
        the item itself attributable on a queue row or in history, where no
        plan is running to ask. The plan-identity copy is built WITHOUT the
        reserved key: that copy is the one that travels into the run's start
        document, where it is read back as the plan a run's results are
        rendered as, and the owner is not one of the plan's arguments. The
        item's own ``kwargs`` keep it — that is the copy the worker binds.

        *owner* is the only source of that kwarg: the key is dropped from the
        top level of the kwargs the item arrived with and re-added from this
        argument alone. An item carrying the key already would otherwise bind
        its run to a name the caller never stamped, and be judged against that
        name's switch. Top level is where the drop belongs because that is
        the only depth the wrapper binds from: the same key nested inside a
        plan argument is one of that argument's own values and names nobody.

        A plan whose ``kwargs`` is present but is not a mapping is refused, and
        nothing is queued. The only other way to stamp an owner onto such an
        item is to replace those arguments with the stamp alone, which queues a
        plan nobody composed and attributes it to the person whose name
        triggered the replacement. The refusal does not depend on the add
        naming an owner: one malformed request, one answer, whichever door it
        arrives at.

        Two items take the metadata stamp alone, because neither has a kwargs
        surface the owner may ride: an item enqueued onto a lane whose worker
        is external, where the facility's RE Manager binds against the plan's
        own signature and would refuse a parameter it has no name for, and an
        item that is not a plan, where a kwargs mapping the manager does not
        expect would turn an attribution into a refused enqueue.

        Args:
            item: A queueserver item — a plain dict, or a ``BItem``/``BPlan``.
            run_id: OSPREY's run id for this item. Threaded through the item's
                metadata so the RunEngine's start document carries it and live
                rows and Tiled results can be matched back to the enqueued run.
            owner: Who enqueued the item, or ``None`` for an owner-less add.
                A name reaches this service by one channel only, the
                ``X-Osprey-Owner`` header
                (:data:`osprey.utils.owner_header.OWNER_HEADER`) minted from
                the credential the caller authenticated with; no request body
                names an owner. The caller has already decided what counts as a
                name — this stamps the value it was handed and judges nothing
                but emptiness.
            session_id: The conversation id of the tool call that enqueued the
                item, stamped under :data:`SESSION_META_KEY`, or ``None``.
            tool_use_id: That call's ``tool_use_id``, stamped under
                :data:`TOOL_USE_META_KEY`, or ``None``.
            pos: Queue position, per queueserver (``"front"``, ``"back"``, or an
                index). Defaults to the manager's own default (back).
            before_uid: Insert ahead of this item.
            after_uid: Insert behind this item.

        Returns:
            The manager's response, including the created ``item`` with its
            server-assigned ``item_uid``.
        """
        payload = self._as_item_dict(item)
        arriving_kwargs = payload.get("kwargs")
        is_plan = payload.get("item_type") == "plan"
        if is_plan and arriving_kwargs is not None and not isinstance(arriving_kwargs, dict):
            raise QueueItemInvalidError(
                "Plan arguments must be a mapping of argument names to values."
            )
        # Filtered, not merely un-injected: the reserved key is reserved
        # whoever put it there, so both the copy the worker binds and the copy
        # the start document republishes are built from these plan arguments.
        plan_kwargs = (
            {key: value for key, value in arriving_kwargs.items() if key != RESERVED_OWNER_KWARG}
            if isinstance(arriving_kwargs, dict)
            else {}
        )
        stamps_kwarg = bool(owner) and is_plan and not self.external_worker
        if isinstance(arriving_kwargs, dict) or stamps_kwarg:
            payload["kwargs"] = (
                {**plan_kwargs, RESERVED_OWNER_KWARG: owner} if stamps_kwarg else plan_kwargs
            )
        if run_id is not None or owner or session_id or tool_use_id:
            meta = dict(payload.get("meta") or {})
            if run_id is not None:
                meta[RUN_ID_META_KEY] = run_id
                meta[PLAN_META_KEY] = {
                    "name": payload.get("name"),
                    "kwargs": dict(plan_kwargs),
                }
            if owner:
                meta[OWNER_META_KEY] = owner
            if session_id:
                meta[SESSION_META_KEY] = session_id
            if tool_use_id:
                meta[TOOL_USE_META_KEY] = tool_use_id
            payload["meta"] = meta

        kwargs: dict[str, Any] = {"item": payload}
        if pos is not None:
            kwargs["pos"] = pos
        if before_uid is not None:
            kwargs["before_uid"] = before_uid
        if after_uid is not None:
            kwargs["after_uid"] = after_uid
        return await self._call("item_add", **kwargs)

    async def reorder(
        self,
        uid: str,
        *,
        pos_dest: Any = None,
        before_uid: str | None = None,
        after_uid: str | None = None,
    ) -> dict[str, Any]:
        """Move one queued item.

        Exactly one destination must be given: ``pos_dest`` (``"front"``,
        ``"back"``, or an index), ``before_uid``, or ``after_uid``.
        """
        destinations = [pos_dest, before_uid, after_uid]
        if sum(dest is not None for dest in destinations) != 1:
            raise QueueRequestRejectedError(
                "reorder needs exactly one of pos_dest, before_uid, after_uid."
            )

        kwargs: dict[str, Any] = {"uid": uid}
        if pos_dest is not None:
            kwargs["pos_dest"] = pos_dest
        if before_uid is not None:
            kwargs["before_uid"] = before_uid
        if after_uid is not None:
            kwargs["after_uid"] = after_uid
        return await self._call("item_move", **kwargs)

    async def remove(self, uid: str) -> dict[str, Any]:
        """Drop one queued item. The running item is not removable — stop it instead."""
        return await self._call("item_remove", uid=uid)

    async def start(self) -> dict[str, Any]:
        """Start draining the queue as it stands.

        The environment must already be open; callers on the armed path go
        through :meth:`ensure_environment` first. The manager refuses an empty
        queue ("Queue is empty."), so the armed route sends this only when
        there is something to drain and relies on :meth:`autostart` for what
        arrives later.
        """
        return await self._call("queue_start")

    async def autostart(self, enable: bool) -> dict[str, Any]:
        """Arm or disarm the queue: in autostart mode the manager drains whatever
        it holds, and whatever arrives, without a further start.

        The manager clears the flag by itself when a plan is stopped, aborted,
        halted or fails, and when a pending stop drains the queue — so a halt
        leaves the queue disarmed whether or not the bridge got to say so. It
        does that a moment after it goes idle. A manager process that has just
        started comes up with the flag off.
        """
        return await self._call("queue_autostart", enable=enable)

    async def clear(self) -> dict[str, Any]:
        """Drop every PENDING item. The running item, if any, is untouched."""
        return await self._call("queue_clear")

    async def stop(self, *, cancel: bool = False) -> dict[str, Any]:
        """Stop the queue after the running item finishes, or cancel a pending stop.

        Args:
            cancel: Withdraw a stop request that has not taken effect yet,
                leaving the queue draining.
        """
        return await self._call("queue_stop_cancel" if cancel else "queue_stop")

    async def abort(self) -> dict[str, Any]:
        """Abort the plan that is running RIGHT NOW, leaving the queue stopped.

        This is the emergency halt, and the only operation in this module that
        composes several manager calls. Upstream will not abort a plan that is
        still running: ``re_abort`` (like ``re_stop``/``re_halt``) acts only on
        a Run Engine that is already **paused**, so the sequence is

        1. ``status(reload=True)`` — fresh, never the client's ~0.5 s cache. The
           whole decision below turns on the manager's live state, and acting on
           a half-second-old read is exactly the class of bug that makes a halt
           lie.
        2. If the Run Engine is already paused, skip straight to step 4 (a human
           may have paused it from qserver's own console).
        3. Otherwise, if the queue is active, ``re_pause(option="immediate")``
           and then poll ``status(reload=True)`` every ``abort_poll_interval``
           for up to ``abort_pause_polls`` polls, re-issuing the pause on each
           poll that still shows an active-but-unpaused manager. Re-issuing
           covers the ``starting_queue`` window, where the first pause is
           refused because the plan has not begun yet; an immediate pause that
           already landed is not re-applied, because the loop exits the moment
           the state reads ``paused``.
        4. ``queue_get`` — the running item, read so the caller can say WHICH
           plan was stopped. It sits HERE and nowhere earlier: the Run Engine
           is paused by now, so the hardware is already held and this read can
           only delay the unwind, never the halt. Best-effort — a refusal or an
           answer with nothing running yields ``None`` and the abort goes on
           unnamed, because what is being stopped is never worth the stop. It
           costs the abort nothing it did not already risk: a manager that
           would not answer this read would not answer ``re_abort`` either.
        5. ``queue_autostart(False)`` — the disarm. After ``re_abort`` the
           manager puts the plan back at the front of its queue and goes idle a
           moment BEFORE it turns its own autostart off; an armed manager can
           start the aborted plan again in that moment. Off before the abort,
           it cannot. Best-effort: refused or not answered, the abort goes on.
           Not sent when the read of step 4 got no answer, so a manager that
           does not answer is not waited for twice.
        6. ``re_abort`` — the plan's remaining points are discarded and the
           queue is left stopped. If the manager refuses it, the plan stays
           paused and the queue stays disarmed.
        7. ``status(reload=True)`` polled over the same bounded window until
           the manager leaves the active state, purely to report it. An
           ordinary unwind settles inside the window; a manager still active
           at its end is still running the plan (one that swallowed the abort,
           say), and the answer reports that rather than a settled abort. A
           failed read is swallowed: the abort has already been accepted, and
           turning a reporting failure into a 503 would tell the operator the
           machine did not stop when it did.

        Not active at all (idle, or an environment-lifecycle state) raises
        :class:`NothingRunningError` rather than issuing anything — an honest
        "there is nothing to stop", not a failure. If the plan ENDS while the
        pause is being chased, the poll sees ``idle`` and raises the same error,
        which is again the truth: nothing is running now.

        Returns:
            ``{"aborted": True, "abort_pending", "paused_first", "manager_state",
            "msg", "stopped_item"}``. ``abort_pending`` is True when the manager
            was still active when the window of step 7 closed, or its state
            could not be read: the abort was accepted but the plan has not
            been seen to end, and it may still be running.
            ``msg`` is the manager's own sentence, relayed rather than
            rewritten. ``stopped_item`` is the manager's own object for the
            plan this abort stopped, or ``None`` when step 4 did not name one;
            it still carries the plan's arguments and the reserved owner kwarg,
            so it is for the caller's own use and never for a client — a route
            that answers with it shapes it first.

        Raises:
            NothingRunningError: No plan was under way (409 at the route layer).
            AbortPauseTimeoutError: The Run Engine never paused, so nothing was
                aborted and the plan may still be running.
            QueueUnavailableError: The manager stopped answering.
            QueueRequestRejectedError: The manager reached the paused state but
                refused the abort itself.
        """
        status = await self.status(reload=True)
        state = status.get("manager_state")

        paused_first = False
        if state != PAUSED_MANAGER_STATE:
            if not is_queue_active(status):
                raise NothingRunningError(
                    f"No plan is running, so there is nothing to abort (manager state {state!r})."
                )
            paused_first = True
            state = await self._pause_for_abort()
            if state is None:
                raise AbortPauseTimeoutError(
                    "The Run Engine did not reach the paused state an abort requires "
                    f"within {self._abort_pause_polls * self._abort_poll_interval:g}s, so "
                    "NOTHING WAS ABORTED and the plan may still be running."
                )
            if state == IDLE_MANAGER_STATE:
                raise NothingRunningError(
                    "The plan ended while the abort was being prepared, so there was "
                    "nothing left to abort; the queue is idle."
                )

        stopped_item, manager_answered = await self._running_item_for_abort()
        if manager_answered:
            try:
                await self.autostart(False)
            except QueueBackendError as exc:
                logger.warning("could not disarm the queue before the abort: %s", exc)

        result = await self._call("re_abort")

        final_state = await self._settle_after_abort()

        return {
            "aborted": True,
            "abort_pending": final_state is None or final_state != IDLE_MANAGER_STATE,
            "paused_first": paused_first,
            "manager_state": final_state,
            "msg": str(result.get("msg") or ""),
            "stopped_item": stopped_item,
        }

    async def _settle_after_abort(self) -> str | None:
        """Wait for the manager to leave the active state after ``re_abort``.

        Polls ``status(reload=True)`` every ``abort_poll_interval`` for up to
        ``abort_pause_polls`` polls, the same bounded window the pause gets.
        An ordinary unwind settles inside it; a manager still active at its
        end is still running the plan, and the answer must say so rather than
        read as a settled abort.

        Returns:
            The first non-active manager state seen, the last state read when
            the window closed with the manager still active, or ``None`` when
            a status read failed. A failure is logged, never raised: the abort
            is already accepted, and a raise here would report a delivered
            halt as a failure.
        """
        state: str | None = None
        for _ in range(self._abort_pause_polls):
            await asyncio.sleep(self._abort_poll_interval)
            try:
                status = await self.status(reload=True)
            except QueueBackendError as exc:
                logger.warning("abort accepted but the follow-up status read failed: %s", exc)
                return None
            state = status.get("manager_state")
            if not is_queue_active(status):
                return state
        if state is not None:
            logger.warning(
                "abort accepted but the manager is still %r after %gs; the plan may still be running",
                state,
                self._abort_pause_polls * self._abort_poll_interval,
            )
        return state

    async def _running_item_for_abort(self) -> tuple[dict[str, Any] | None, bool]:
        """The paused plan, for naming it afterwards, and whether the manager answered.

        Never raises.

        Called between the pause and ``re_abort``, where the Run Engine is
        already held: the cost of this read is paid by the unwind, not by the
        stop. A manager that refuses, and an answer carrying no running item,
        both give ``None``, so the abort that follows is never conditional on
        the read having worked. A refusal is an answer; a timeout is not.

        It waits as long as any other call in the composition does, bounded by
        the client's own receive timeout, and is deliberately NOT wrapped in a
        shorter cancellable wait. The client holds one request socket under a
        lock and restores it after ITS OWN timeout, not after a cancellation:
        abandoning a request early leaves that socket waiting for a reply
        nobody will collect, and the next call — ``re_abort``, the discard
        itself — fails on a socket the library must then rebuild. A shorter
        bound would trade a slow halt for a failed one. Nothing is given up by
        waiting, either: a manager that will not answer this read is a manager
        that will not answer the discard.
        """
        try:
            state = await self.items()
        except QueueBackendError as exc:
            logger.warning("could not read the plan being aborted, so it is unnamed: %s", exc)
            return None, not isinstance(exc, QueueUnavailableError)
        running_item = state.get("running_item")
        return (running_item if isinstance(running_item, dict) and running_item else None), True

    async def _pause_for_abort(self) -> str | None:
        """Drive the Run Engine to ``paused`` (or observe it go ``idle``).

        Returns the settling manager state, or ``None`` when the bounded window
        closed with the manager still active and unpaused. A refused pause is
        logged, never raised: the manager refuses one whenever no plan is
        running *yet*, and the poll below is what settles whether that was a
        transient window or a genuine nothing-to-abort.
        """
        await self._request_pause()
        for _ in range(self._abort_pause_polls):
            await asyncio.sleep(self._abort_poll_interval)
            status = await self.status(reload=True)
            state = status.get("manager_state")
            if state == PAUSED_MANAGER_STATE:
                return PAUSED_MANAGER_STATE
            if not is_queue_active(status):
                # Includes `idle`: the plan finished on its own. Anything else
                # non-active means the queue is no longer draining either.
                return IDLE_MANAGER_STATE
            await self._request_pause()
        return None

    async def _request_pause(self) -> None:
        """Ask for an immediate pause, tolerating the manager's refusal."""
        try:
            await self._call("re_pause", option=ABORT_PAUSE_OPTION)
        except QueueRequestRejectedError as exc:
            logger.debug("re_pause refused while preparing an abort: %s", exc)

    # -------------------------------------------------------- worker namespace

    async def upload_script(self, script: str, *, update_lists: bool = True) -> dict[str, Any]:
        """Execute a script in the worker namespace, defining the plans it declares.

        How validated session plans reach the worker: the namespace is rebuilt
        from the startup script on every environment cycle, so the bridge
        re-uploads its validated set after each open. The manager runs the
        script as a background task and answers immediately with a
        ``task_uid`` — poll :meth:`task_result` for the outcome.

        Args:
            script: Python source to execute in the worker's namespace.
            update_lists: Refresh the existing/allowed plan and device lists
                afterwards, so a newly defined plan becomes enqueueable.
        """
        return await self._call("script_upload", script=script, update_lists=update_lists)

    async def task_result(self, task_uid: str) -> dict[str, Any]:
        """The status and result of a background manager task, e.g. a script upload."""
        return await self._call("task_result", task_uid=task_uid)

    async def function_execute(self, name: str, *args: Any) -> Any:
        """Run one function that already exists in the worker namespace, and
        return what it returned.

        The manager only *starts* a function: it answers with a task id and the
        return value is collected afterwards. This method hides that two-step
        behind one await, polling until ``function_timeout`` closes, so no
        caller can be left waiting on a worker that never finishes. The budget
        is checked between polls, which puts the real ceiling at the budget plus
        one in-flight round trip; the client bounds that one itself.

        Submitted with ``run_in_background=True``, which is what makes the call
        possible at all while a plan is running: a foreground task is accepted
        only by an idle manager, and a read-only summary an operator asks for
        mid-queue is exactly the case that would otherwise be refused. The
        function itself must therefore be one that is safe to run beside a plan;
        upstream runs background tasks on their own thread and guarantees
        nothing about them.

        Which functions may be called at all is the manager's permissions to
        decide, not this module's — an unpermitted name is refused by the
        manager and arrives here as a rejection like any other.

        Args:
            name: The function's name in the worker namespace.
            *args: Positional arguments for it. Must be JSON-serializable, as
                must its return value; the manager fails the task otherwise.

        Returns:
            The function's own return value, as the manager deserialized it.

        Raises:
            FunctionTimeoutError: The budget closed with the task unfinished.
            FunctionFailedError: The manager ran it and reported a failure, no
                longer holds its result, or accepted it without naming a task —
                all three are the call going wrong after it was taken, not a
                refusal to take it.
            QueueUnavailableError: The manager stopped answering.
            QueueRequestRejectedError: The manager refused the call — an
                unpermitted function name, or a worker that cannot take it
                right now.
        """
        deadline = time.monotonic() + self._function_timeout
        item = {"item_type": "function", "name": name, "args": list(args), "kwargs": {}}
        reply = await self._call("function_execute", item=item, run_in_background=True)

        task_uid = reply.get("task_uid")
        if not isinstance(task_uid, str) or not task_uid:
            # An acceptance with nowhere to read the result from is a protocol
            # anomaly, not a refusal: the manager said yes. Classified as a
            # failure so nobody reading the reason goes looking for a
            # permission that was never denied.
            raise FunctionFailedError(
                f"The queue server accepted {name!r} without naming a task to read its "
                "result from, so there is no result to wait for."
            )

        while True:
            reply = await self.task_result(task_uid)
            state = reply.get("status")
            result = reply.get("result")
            result = result if isinstance(result, dict) else {}

            if state == "completed":
                if result.get("success"):
                    return result.get("return_value")
                raise FunctionFailedError(
                    f"The worker ran {name!r} and it failed: "
                    f"{result.get('msg') or result.get('return_value') or 'no detail reported'}"
                )
            if state == "not_found":
                # Results expire after a retention window far longer than this
                # method's budget, so reaching this is a manager that never held
                # the task — not a result this call waited too long for.
                raise FunctionFailedError(
                    f"The queue server holds no task {task_uid!r} for {name!r}, so its "
                    "result cannot be read."
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise FunctionTimeoutError(
                    f"{name!r} had not finished after {self._function_timeout:g}s, so no "
                    "result was read; the worker may still be running it."
                )
            await asyncio.sleep(min(self._function_poll_interval, remaining))

    async def plans_allowed(self) -> dict[str, Any]:
        """The plans the worker namespace currently exposes.

        The authority on whether an enqueued plan name still exists — an
        environment cycle that dropped a session plan shows up here before it
        shows up as a failed run.
        """
        return await self._call("plans_allowed")

    async def devices_allowed(self) -> dict[str, Any]:
        """The devices the worker namespace currently exposes.

        The authority on which device *names* a plan's parameters can carry:
        every plan resolves its device fields by string name against the
        worker's namespace, so a name absent here fails the run on its first
        iteration. Reading it is how a caller learns the set instead of
        guessing at it.
        """
        return await self._call("devices_allowed")

    # ---------------------------------------------- environment lifecycle

    async def open_environment(self) -> dict[str, Any]:
        """Ask the manager to spawn the RE worker. Returns as soon as it accepts.

        Callers that need the environment to actually be up want
        :meth:`ensure_environment`, which waits.
        """
        return await self._call("environment_open")

    async def ensure_environment(self) -> bool:
        """Make sure the worker environment is open, opening it if it is not.

        This is both the bridge's startup call and its self-healing path: any
        time the bridge finds the environment closed on a deployment whose
        capability says it should be able to execute, it comes back through
        here. On a browse-only deployment it opens nothing and returns False —
        a closed environment is that deployment's healthy steady state.

        Returns:
            True if the environment is open when this returns.

        Raises:
            EnvironmentUnavailableError: The manager accepted the open requests
                but the environment never came up within the bounded window.
            QueueUnavailableError: The manager stopped answering.
        """
        capability = await self.capability()
        if not capability.can_execute:
            logger.debug(
                "not opening the worker environment: %s (%s)",
                capability.reason,
                capability.detail,
            )
            return False

        if self._external_worker:
            # Environment ownership stays with whoever runs the manager: an
            # external worker's environment is never opened from here. Report
            # the state as it stands — a closed environment is the facility's
            # to open, and the armed path's guard says so to the operator.
            status = await self.status(reload=True)
            open_now = is_environment_open(status)
            if not open_now:
                logger.info(
                    "external worker environment is closed; waiting for the "
                    "facility side to open it (this bridge never will)"
                )
            return open_now

        for attempt in range(1, self._env_open_attempts + 1):
            status = await self.status(reload=True)
            if is_environment_open(status):
                self._environment_error = None
                return True

            if status.get("manager_state") != "creating_environment":
                try:
                    await self.open_environment()
                except QueueRequestRejectedError as exc:
                    # A concurrent opener won the race, or the manager is busy
                    # with something else; the poll below settles which.
                    logger.debug("environment_open refused on attempt %d: %s", attempt, exc)

            if await self._await_environment():
                self._environment_error = None
                return True

            logger.warning(
                "worker environment did not come up on attempt %d/%d",
                attempt,
                self._env_open_attempts,
            )

        self._environment_error = (
            f"The worker environment did not open after {self._env_open_attempts} attempts."
        )
        raise EnvironmentUnavailableError(self._environment_error)

    async def ensure_environment_for_execute(self) -> None:
        """Guard the armed path: refuse unless plans can actually run right now.

        Raises:
            ExecutionUnavailableError: This deployment cannot execute plans at
                all; the exception carries the capability record.
            EnvironmentUnavailableError: It should be able to, but the worker
                environment will not come up.
        """
        capability = await self.capability()
        if not capability.can_execute:
            raise ExecutionUnavailableError(capability)
        if not await self.ensure_environment():
            if self._external_worker:
                raise EnvironmentUnavailableError(
                    "The external worker's environment is not open. This bridge "
                    "fronts a facility-run RE Manager and never opens its "
                    "environment — open it on the facility side (e.g. `qserver "
                    "environment open` against that manager) and retry."
                )
            raise EnvironmentUnavailableError("The worker environment is not open.")

    async def _await_environment(self) -> bool:
        """Poll the manager until the environment exists or the window closes."""
        for _ in range(self._env_open_polls):
            await asyncio.sleep(self._env_poll_interval)
            if is_environment_open(await self.status(reload=True)):
                return True
        return False

    # ------------------------------------------------------------- capability

    async def capability(self) -> Capability:
        """Whether this deployment can execute plans, and why not when it cannot.

        Fail-closed at every step, and ordered so the operator gets the most
        actionable answer: the connector is checked before the manager, so a
        deployment serving the simulator in process is told to serve it from its
        container rather than that some queue server it was never meant to have
        is unreachable.

        The lane identity rides on every branch, including the refusals: a
        consumer looking at a "no" needs to know WHICH lane said it. It is
        resolved once, up here, from render-time facts alone — nothing below
        can make it depend on what the manager answered.

        The connector type below is the LANE's, not the deployment's: the
        queueserver container beside this bridge builds its worker by
        :func:`resolve_lane_connector_type`, and a record naming a different
        connector than the one plans will actually run against would be a
        capability describing some other lane.
        """
        from osprey_connectors.types import TRANSPORT_CA, TRANSPORT_IN_PROCESS

        lane, lane_target = resolve_lane_identity()
        if lane_target is None:
            return Capability(
                can_execute=False,
                reason=REASON_CONFIG_UNREADABLE,
                lane=lane,
                lane_target=None,
                detail=(
                    f"services.{lane}.target is not set, so the bridge does not know "
                    "which machine this lane runs plans on. Rebuild the project."
                ),
            )
        if _resolve_connector_type() is None:
            return Capability(
                can_execute=False,
                reason=REASON_CONFIG_UNREADABLE,
                lane=lane,
                lane_target=lane_target,
                detail=(
                    "The bridge cannot read the project's control_system.type, so it will "
                    "not claim plans can execute. Check the config mount on the bridge "
                    "container."
                ),
            )
        connector_type, lane_degraded = resolve_lane_connector_type()
        transport = _resolve_lane_transport(connector_type)

        if transport == TRANSPORT_IN_PROCESS:
            return Capability(
                can_execute=False,
                reason=REASON_BROWSE_ONLY_CONNECTOR,
                lane=lane,
                lane_target=lane_target,
                lane_degraded=lane_degraded,
                detail=(
                    "This deployment serves the simulator in process, which speaks no "
                    "Channel Access, so plans can be composed and validated but not "
                    "executed. To execute plans, serve it from its container "
                    f"(`{FLIP_COMMAND}`) and redeploy."
                ),
            )

        if transport != TRANSPORT_CA:
            return Capability(
                can_execute=False,
                reason=REASON_UNSUPPORTED_CONNECTOR,
                lane=lane,
                lane_target=lane_target,
                lane_degraded=lane_degraded,
                detail=(
                    f"This connector type does not execute plans: the queue worker "
                    f"builds its devices over Channel Access and {connector_type!r} "
                    "does not speak it, so plans can be composed and validated here "
                    "but not run. That is a property of the worker's device layer "
                    "rather than of the plan stack — what executing them needs is a "
                    "device layer for this protocol."
                ),
            )

        if self._manager is None:
            return Capability(
                can_execute=False,
                reason=REASON_MANAGER_NOT_CONFIGURED,
                lane=lane,
                lane_target=lane_target,
                lane_degraded=lane_degraded,
                detail=MANAGER_NOT_CONFIGURED_DETAIL,
            )

        try:
            status = await self.status()
        except QueueBackendError as exc:
            return Capability(
                can_execute=False,
                reason=REASON_MANAGER_UNREACHABLE,
                lane=lane,
                lane_target=lane_target,
                lane_degraded=lane_degraded,
                detail=f"The queue server is not answering, so plans cannot be executed: {exc}",
            )

        worker_open = is_environment_open(status)
        return Capability(
            can_execute=True,
            reason=REASON_EXECUTABLE,
            lane=lane,
            lane_target=lane_target,
            lane_degraded=lane_degraded,
            worker_open=worker_open,
            worker_error=None if worker_open else self._environment_error,
            detail=f"Plans execute against the {connector_type!r} connector.",
        )

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _as_item_dict(item: Any) -> dict[str, Any]:
        """Normalize a ``BItem``/``BPlan`` or plain mapping to the wire dict.

        Working in dicts keeps the metadata injection in :meth:`add_item` honest
        about the shape that actually reaches the manager, and copies so a
        caller's item is never mutated.
        """
        to_dict = getattr(item, "to_dict", None)
        if callable(to_dict):
            return dict(to_dict())
        if isinstance(item, dict):
            return dict(item)
        raise QueueRequestRejectedError(f"Not a queue item: {type(item).__name__}")


def split_owner(item: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """An item without its reserved owner kwarg, plus the owner it carried.

    The owner reaches an item two ways. The reserved kwarg
    (:data:`~osprey_connectors.posture_store.RESERVED_OWNER_KWARG`) is what the
    plan wrapper binds, and it is not a plan argument: nothing may render it,
    replay it, or hand it to a plan's signature. :data:`OWNER_META_KEY` is the
    stamp on the item's own metadata. The kwarg wins when an item carries both,
    because it is the value the worker will actually bind.

    Queueserver's ``kwargs`` and ``meta`` are whatever the enqueuer put there,
    so both reads tolerate any shape, and an owner that is not a non-empty
    string is no owner at all. The returned item is a copy — its ``kwargs``
    included — so a caller's item is never mutated, which is the same rule
    :meth:`QueueBackend._as_item_dict` follows on the write side.
    """
    stripped = dict(item)
    kwarg_owner: Any = None
    kwargs = item.get("kwargs")
    if isinstance(kwargs, dict):
        kwarg_owner = kwargs.get(RESERVED_OWNER_KWARG)
        stripped["kwargs"] = {
            key: value for key, value in kwargs.items() if key != RESERVED_OWNER_KWARG
        }
    meta_owner: Any = None
    meta = item.get("meta")
    if isinstance(meta, dict):
        meta_owner = meta.get(OWNER_META_KEY)
    for candidate in (kwarg_owner, meta_owner):
        if isinstance(candidate, str) and candidate:
            return stripped, candidate
    return stripped, None
