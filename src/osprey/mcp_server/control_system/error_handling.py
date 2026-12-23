"""Shared error handling for control-system MCP tools.

Provides an async context manager that renders every failure of
channel_read, channel_write and archiver_read as the envelope its class is
answered with. It only reports: whatever was done about a failure, the
supervisor that owns the connector did it before the failure arrived here,
and the envelope carries that record under ``details.recovery``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastmcp.exceptions import ToolError

from osprey.mcp_server.errors import (
    RECOVERY_KEY,
    NothingAnsweredError,
    answer_map,
    make_error,
    refuse_nothing_answered,
)
from osprey_connectors.errors import (
    ChannelLimitsViolationError,
    ChannelNotFoundError,
    ChannelUnreachableError,
    ChannelWriteBlockedError,
    RefusalReason,
)
from osprey_connectors.ipc import ChildUnresponsiveError

if TYPE_CHECKING:
    from osprey.services.channel_directory.service import Listing

logger = logging.getLogger("osprey.mcp_server.control_system.error_handling")


__all__ = [
    "ToolError",
    "connector_error_handler",
    "describe_active_target",
    "look_up_in_directory",
    "measure_active_target",
    "shared_typed_cause",
]


def describe_active_target() -> dict[str, str] | None:
    """Identify the control-system target the deployment is on, or ``None``.

    A failure envelope that says "the write to ``SR:...:SP`` timed out" is a
    materially different situation on the real machine than on the simulator,
    and the operator should not have to reconstruct which one it was from
    session memory. This resolves ``{name, label, endpoint}`` for the active
    target from the supervisor alone: its target of record, and the endpoint
    the writer last rendered for that target. Re-deriving that endpoint from
    config here would name the write gateway no matter which one the session
    is actually talking through, so the envelope reads the writer's rendering
    instead of forming a second opinion beside it.

    Fail-soft by construction: an envelope that raises while describing a
    failure is worse than one that omits the target, so every problem here —
    no server context yet, a config the deriver rejects, anything — collapses
    to ``None`` and the envelope renders exactly as it did before this existed.
    """
    try:
        from osprey.mcp_server.control_system.server_context import get_server_context

        context = get_server_context()
        target = context.connector_hosts.active_target()
        meta = context.connector_hosts.display_metadata().get(target) or {}
        identity = {"name": target, "label": str(meta.get("label") or target)}
        endpoint = str(meta.get("endpoint") or "")
        if endpoint:
            identity["endpoint"] = endpoint
        return identity
    except Exception:  # see docstring: never fail an envelope
        return None


#: Where a ``channel_unreachable`` envelope states the active target's
#: reachability: ``{"state", "gateway", "detail"}``, the last two where known.
REACHABILITY_KEY = "target_reachability"

#: The target's gateway accepted a connection when the channel failed.
REACHABILITY_REACHED = "reached"
#: The target's gateway did not.
REACHABILITY_DOWN = "down"
#: Nothing was measured, so neither of the above is claimed.
REACHABILITY_UNMEASURED = "unmeasured"

_UNMEASURED = {
    "state": REACHABILITY_UNMEASURED,
    "detail": "No gateway a reachability probe can dial is known for this target.",
}


async def measure_active_target(identity: dict[str, str] | None) -> dict[str, str]:
    """Whether the active target's gateway answers right now.

    One silent channel does not say whether the machine is up, and the
    background prober's last row may predate the outage that silenced it. So
    the gateway the session is talking through — the endpoint *identity*
    names — is probed at the moment of the failure, with the prober's own
    instrument and its connect timeout as the bound on the tool reply.

    Unmeasured, rather than either state, whenever the instrument cannot
    answer: no identity or no endpoint (the mock connector, the simulator
    served in-process), an address-list gateway (CA search there is UDP, and
    the prober declines to claim anything from a TCP connect), or a
    measurement that raised. Fail-soft for the reason
    :func:`describe_active_target` is.

    Args:
        identity: The active target as :func:`describe_active_target` gives it.

    Returns:
        ``{"state": ...}`` with ``gateway`` when one was dialled or declined
        and ``detail`` when the instrument gave one.
    """
    if not identity or not identity.get("endpoint"):
        return dict(_UNMEASURED)
    try:
        from osprey.mcp_server.control_system import endpoint_prober
        from osprey.mcp_server.control_system.server_context import get_server_context

        prober = endpoint_prober.EndpointProber(get_server_context().config.raw, targets=())
        row = await prober.measure(identity["name"], identity["endpoint"])
        if row is None:
            return dict(_UNMEASURED)
        state = {
            endpoint_prober.STATUS_OK: REACHABILITY_REACHED,
            endpoint_prober.STATUS_UNREACHABLE: REACHABILITY_DOWN,
        }.get(row.endpoint_tcp, REACHABILITY_UNMEASURED)
        measured = {"state": state, "gateway": row.gateway}
        if row.detail:
            measured["detail"] = row.detail
        return measured
    except Exception as exc:  # never fail an envelope
        logger.debug("Target reachability measurement failed", exc_info=True)
        return {
            "state": REACHABILITY_UNMEASURED,
            "detail": f"The reachability measurement failed: {type(exc).__name__}: {exc}",
        }


#: Where a ``channel_unreachable`` envelope states that the active target's
#: channel directory does not list the name: ``{"listed", "names_ending_with_it", "more"}``.
DIRECTORY_KEY = "channel_directory"

#: The most listed names an envelope offers for one unlisted name.
LISTED_NAMES_CAP = 5

#: How long the directory may take before the envelope goes out without it.
_LISTING_TIMEOUT_S = 2.0


async def look_up_in_directory(channel: str, identity: dict[str, str] | None) -> Listing | None:
    """What the active target's channel directory says of the name *channel*.

    A name that does not answer is a channel that is down or a name that is not
    a channel, and the directory tells the two apart. It is asked through the
    server's one directory service, which reads the directory and never the
    channel.

    ``None``, so the envelope claims nothing, whenever the directory cannot
    say: no identity, no directory on the target, a directory following a
    target other than the one *identity* names, no answer within the bound, or
    a lookup that raised. Fail-soft for the reason
    :func:`describe_active_target` is.

    Args:
        channel: The name that did not answer, as it was typed.
        identity: The active target as :func:`describe_active_target` gives it.

    Returns:
        The listing, with at most :data:`LISTED_NAMES_CAP` names ending with
        *channel*, or ``None``.
    """
    if not identity:
        return None
    try:
        from osprey.mcp_server.control_system.server_context import get_server_context

        directory = get_server_context().channel_directory

        async def _ask() -> Listing | None:
            if await directory.target() != identity["name"]:
                return None
            return await directory.listing(channel, limit=LISTED_NAMES_CAP)

        return await asyncio.wait_for(_ask(), _LISTING_TIMEOUT_S)
    except Exception:  # never fail an envelope
        logger.debug("Channel directory lookup failed", exc_info=True)
        return None


async def _measured_for(
    exc: BaseException, connector_name: str
) -> tuple[dict[str, str] | None, Listing | None]:
    """What an unreachable channel's envelope states: reachability and the listing."""
    if not isinstance(exc, ChannelUnreachableError) or connector_name != "control_system":
        return None, None
    identity = describe_active_target()
    reachability, listing = await asyncio.gather(
        measure_active_target(identity), look_up_in_directory(exc.channel_address, identity)
    )
    return reachability, listing


def _unlisted(channel: str, listing: Listing) -> tuple[str, str, dict[str, object]]:
    """The sentence, the suggestion and the details of a name the directory does not list."""
    stated = f" The channel directory of the active target does not list {channel}"
    if listing.ending:
        counted = ", the first " + str(len(listing.ending)) if listing.more else ""
        stated += f". Listed names ending with it{counted}: {', '.join(listing.ending)}."
        suggestion = "If one of the listed names is the channel meant, use that name."
    else:
        stated += ", and no listed name ends with it."
        suggestion = LOOK_IT_UP
    details = {
        "listed": False,
        "names_ending_with_it": list(listing.ending),
        "more": listing.more,
    }
    return stated, suggestion, details


#: What an answer for an address outside the facility tells the agent first.
NOT_READ_OR_WRITTEN = "Nothing was read from or written to this address."

#: Where the agent finds a real address instead.
LOOK_IT_UP = (
    "Look the channel up among the facility's channels (the channel finder, where this "
    "deployment has one) instead of guessing an address."
)


def _target_clause(identity: dict[str, str] | None) -> str:
    """The human half: `` (active target: Live — writes move hardware at <endpoint>)``.

    Renders the label the controls server published for the active target —
    its machine kind's banner (``osprey_connectors.write_target.KIND_BANNERS``,
    D4) — and never a word of its own, so a tool error names the machine in the
    same words as the roster, the chip and the identity line: this deployment's
    stand-in reads ``Rehearsal — nothing moves``, and a ``standin`` target
    pointing anywhere else reads as the real machine. Total: no identity
    renders ``""``.
    """
    if not identity:
        return ""
    where = f" at {identity['endpoint']}" if identity.get("endpoint") else ""
    return f" (active target: {identity['label']}{where})"


#: One rendered envelope: ``(error_type, error_message, suggestions, details)``.
_Envelope = tuple[str, str, list[str], dict | None]


def _not_a_channel(tool_name: str, address: str, connector_name: str) -> _Envelope:
    """Answer an address that is not a channel of the facility as ``not_found``.

    The one rendering for both triggers: a read that raised
    :class:`ChannelNotFoundError` and a write refused with its reason. Nothing
    was denied, so the answer names no refuser.
    """
    identity = describe_active_target() if connector_name == "control_system" else None
    error_type = "not_found"
    return (
        error_type,
        f"Unknown channel during {tool_name}{_target_clause(identity)}: "
        f"{ChannelNotFoundError(address)}",
        [NOT_READ_OR_WRITTEN, LOOK_IT_UP],
        {"channel": address, **({"active_target": identity} if identity else {})},
    )


#: The errors the handler renders with an envelope of their own, in the order
#: it tests them. A request whose every item failed with one of these, all of
#: the same one, is answered with that error's envelope.
TYPED_CAUSES: tuple[type[BaseException], ...] = (
    ChannelUnreachableError,
    ConnectionError,
    ChildUnresponsiveError,
    TimeoutError,
    ChannelNotFoundError,
)


def shared_typed_cause(errors: list[BaseException]) -> BaseException | None:
    """The first of ``errors`` when every one is the same typed cause, else ``None``.

    "The same" is the first entry of :data:`TYPED_CAUSES` each error is an
    instance of, so a ``ChildUnresponsiveError`` is never grouped with a plain
    ``TimeoutError``. An error the handler renders only as ``internal_error`` is
    never a cause.
    """

    def typed(exc: BaseException) -> type[BaseException] | None:
        return next((kind for kind in TYPED_CAUSES if isinstance(exc, kind)), None)

    kinds = {typed(exc) for exc in errors}
    if not errors or len(kinds) != 1 or None in kinds:
        return None
    return errors[0]


def _recovery_of(exc: BaseException) -> list[dict[str, str]]:
    """The records the supervisor attached to *exc*, in the order it did them."""
    return [dict(record) for record in getattr(exc, "recovery", ()) or ()]


def _merged_recovery(errors: Iterable[BaseException]) -> list[dict[str, str]]:
    """Every record the failed items carry, one per action, in first-seen order."""
    merged: dict[str, dict[str, str]] = {}
    for error in errors:
        for record in _recovery_of(error):
            merged.setdefault(record["action"], record)
    return list(merged.values())


@asynccontextmanager
async def connector_error_handler(
    tool_name: str,
    connector_name: str = "control_system",
) -> AsyncIterator[None]:
    """Wrap a control-system tool body with standardized error handling.

    Usage::

        async with connector_error_handler("channel_read"):
            registry = get_server_context()
            connector = await registry.control_system()
            # ... tool logic ...
            return CallToolResult(...)

    On known errors (Connection / Timeout / unknown channel / limits
    violation / write refusal / unhandled exception), ``make_error()`` raises a ``fastmcp.ToolError`` carrying the
    structured envelope. fastmcp converts that into a wire-level
    ``CallToolResult(isError=True)``.

    For the ``control_system`` connector, every envelope rendered here also
    carries the active target's identity — ``details["active_target"]`` with
    ``name``/``label`` (and ``endpoint`` where config knows one), plus a
    human clause in the message where the machine matters — so a dead-IOC
    timeout on the real machine can never be mistaken for one on the
    simulator. The archiver has no machine axis, so its envelopes carry none.

    A :class:`~osprey.mcp_server.errors.NothingAnsweredError` is answered with
    its cause's envelope, the tool's map added under the key
    :data:`~osprey.mcp_server.errors.MAP_KEYS` declares for it, and with
    ``nothing_answered`` when it has no cause. Nothing here recovers anything:
    the supervisor that owns the connector already did, and attached what it
    did to each failure as ``recovery``. Every connection or timeout envelope
    reports those records under ``details.recovery``; without a cause, the
    records of every failed item are merged, one per action, in first-seen
    order.
    """
    try:
        yield
    except ToolError:
        raise  # Already a formatted envelope — propagate as-is
    except NothingAnsweredError as exc:
        if exc.cause is None:
            identity = describe_active_target() if connector_name == "control_system" else None
            refuse_nothing_answered(
                tool_name,
                "channels",
                exc.missing,
                details={"active_target": identity} if identity else None,
                recovery=_merged_recovery(exc.errors),
                results=exc.results,
            )
        error_type, message, suggestions, details = _envelope(
            exc.cause, tool_name, connector_name, *await _measured_for(exc.cause, connector_name)
        )
        if error_type == "write_refused" and exc.results:
            # A refused batch suggests the remedy of every reason its rows
            # name, not only the remedy of the row that stands for the batch.
            suggestions = _refusal_suggestions(row.get("refusal_reason") for row in exc.results)
        details = {
            **(details or {}),
            **answer_map(tool_name, missing=exc.missing, results=exc.results),
        }
        make_error(error_type, message, suggestions, details=details)
    except Exception as exc:
        error_type, message, suggestions, details = _envelope(
            exc, tool_name, connector_name, *await _measured_for(exc, connector_name)
        )
        make_error(error_type, message, suggestions, details=details)


def _refusal_suggestions(reasons: Iterable[str | None]) -> list[str]:
    """Suggest the remedy of each refusal reason, in order and each sentence once.

    The list always ends with the one sentence every refusal carries; a reason
    with no remedy of its own, or none at all, contributes nothing before it.
    """
    remedies = (ChannelWriteBlockedError.remedy(reason) for reason in reasons)
    return [
        *dict.fromkeys(sentence for remedy in remedies for sentence in remedy),
        "Do NOT attempt to work around the refusal.",
    ]


def _recovery_clause(records: list[dict[str, str]]) -> str:
    """The sentences of what the supervisor did, to close a message with."""
    return "".join(f" {record['text']}" for record in records)


def _envelope(
    exc: BaseException,
    tool_name: str,
    connector_name: str,
    reachability: dict[str, str] | None = None,
    listing: Listing | None = None,
) -> _Envelope:
    """Render ``exc`` as the envelope its class is answered with.

    An unreachable channel is that channel's failure and carries no recovery.
    It states ``reachability``, what :func:`measure_active_target` found when
    the channel failed, and reads as unmeasured without one. Where *listing*
    says the target's directory does not list the name, the envelope says so
    and offers the listed names ending with it; a listed name, or no
    *listing*, adds nothing.
    A connection or timeout failure carries what the supervisor did about it,
    from ``exc.recovery``, under ``details.recovery``, and its sentences close
    the message.
    """
    if isinstance(exc, ChannelUnreachableError):
        identity = describe_active_target() if connector_name == "control_system" else None
        error_type = "channel_unreachable"
        machine = identity["label"] if identity else connector_name.replace("_", " ")
        measured = reachability or dict(_UNMEASURED)
        channel = exc.channel_address
        if measured["state"] == REACHABILITY_DOWN:
            stated = f"the {machine} at {measured['gateway']} is not answering"
            report = f"Report that the {machine} is not answering, so {channel} could not be read."
        elif measured["state"] == REACHABILITY_REACHED:
            stated = f"the {machine} at {measured['gateway']} answers; only this channel is silent"
            report = f"Report that {channel} did not answer while the {machine} itself answers."
        else:
            stated = f"whether the {machine} is answering was not measured"
            report = (
                f"Report that {channel} did not answer and that whether the {machine} is "
                "answering is unmeasured."
            )
        unlisted, suggestions, directory = "", [report], {}
        if listing is not None and not listing.listed:
            unlisted, check_name, directory[DIRECTORY_KEY] = _unlisted(channel, listing)
            suggestions = [check_name, report]
        return (
            error_type,
            f"Channel {channel} did not answer during {tool_name}"
            f"{_target_clause(identity)}: {str(exc).rstrip('.')}. Measured when the channel "
            f"failed: {stated}.{unlisted}",
            suggestions,
            {
                "channel": channel,
                **({"active_target": identity} if identity else {}),
                REACHABILITY_KEY: measured,
                **directory,
            },
        )
    if isinstance(exc, ConnectionError):
        recovery = _recovery_of(exc)
        identity = describe_active_target() if connector_name == "control_system" else None
        if identity:
            where = f" at {identity['endpoint']}" if identity.get("endpoint") else ""
            reach_suggestion = f"Check that the {identity['label']}{where} is reachable."
        else:
            reach_suggestion = f"Check that the {connector_name.replace('_', ' ')} is running."
        error_type = "connection_error"
        return (
            error_type,
            f"Failed to connect to the {connector_name.replace('_', ' ')}"
            f"{_target_clause(identity)}: {exc}.{_recovery_clause(recovery)}",
            [
                reach_suggestion,
                f"If the {connector_name} settings are wrong, fix them in the build profile "
                "(profile.yml on the host), then rebuild and redeploy.",
            ],
            {
                **({"active_target": identity} if identity else {}),
                **({RECOVERY_KEY: recovery} if recovery else {}),
            }
            or None,
        )
    if isinstance(exc, TimeoutError):
        recovery = _recovery_of(exc)
        identity = describe_active_target() if connector_name == "control_system" else None
        error_type = "timeout_error"
        return (
            error_type,
            f"{tool_name} timed out{_target_clause(identity)}: {exc}"
            + (f".{_recovery_clause(recovery)}" if recovery else ""),
            ["Check network connectivity.", "Try a smaller request."],
            {
                **({"active_target": identity} if identity else {}),
                **({RECOVERY_KEY: recovery} if recovery else {}),
            }
            or None,
        )
    if isinstance(exc, ChannelNotFoundError):
        return _not_a_channel(tool_name, exc.channel_address, connector_name)
    if isinstance(exc, ChannelLimitsViolationError):
        violation = {
            "channel": exc.channel_address,
            "attempted_value": exc.attempted_value,
            "violation_type": exc.violation_type,
            "reason": exc.violation_reason,
        }
        if exc.min_value is not None:
            violation["min_value"] = exc.min_value
        if exc.max_value is not None:
            violation["max_value"] = exc.max_value
        if exc.max_step is not None:
            violation["max_step"] = exc.max_step
        if exc.current_value is not None:
            violation["current_value"] = exc.current_value
        identity = describe_active_target() if connector_name == "control_system" else None
        if identity:
            violation["active_target"] = identity

        msg = f"Channel limits violated during {tool_name}: {exc.violation_reason}"
        if exc.min_value is not None or exc.max_value is not None:
            msg += f" (allowed range: [{exc.min_value}, {exc.max_value}])"

        error_type = "limits_violation"
        return (
            error_type,
            msg,
            [
                "Do NOT attempt to work around this limit.",
                "Report the violation to the operator with the allowed range.",
            ],
            violation,
        )
    if isinstance(exc, ChannelWriteBlockedError):
        if exc.reason == ChannelNotFoundError.reason:
            return _not_a_channel(tool_name, exc.channel_address, connector_name)
        # Every refusal put no value on the channel, but who refused decides
        # where the operator goes next: the refuser and the remedy both come
        # from the reason's entry in RefusalReason. A reason that names no
        # refuser is reported without one and with no remedy of its own. A
        # control-system denial was sent, so its message also names the target
        # that denied it.
        identity = describe_active_target() if connector_name == "control_system" else None
        refuser = ChannelWriteBlockedError.refuser(exc.reason)
        suggestions = _refusal_suggestions([exc.reason])
        where = ""
        if exc.reason == RefusalReason.CONTROL_SYSTEM_REFUSED:
            where = _target_clause(identity)
        by_refuser = f" by {refuser}" if refuser else ""
        message = f"Write refused{by_refuser} during {tool_name}{where}: {exc}"
        refusal_details: dict = {"channel": exc.channel_address, "reason": exc.reason}
        if identity:
            refusal_details["active_target"] = identity
        error_type = "write_refused"
        return error_type, message, suggestions, refusal_details
    logger.exception("%s failed", tool_name, exc_info=exc)
    identity = describe_active_target() if connector_name == "control_system" else None
    error_type = "internal_error"
    return (
        error_type,
        f"Unexpected error during {tool_name}{_target_clause(identity)}: {exc}",
        ["Check the MCP server logs for details."],
        {"active_target": identity} if identity else None,
    )
