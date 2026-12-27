"""A write authorization of its own for each manual write the API makes.

The API's routes that move hardware — the results restore, ``PUT
/environments/{name}/variables`` and ``POST /environments/{name}/evaluate`` —
are the optimizer service writing as a program, so each goes out under a write
authorization of its own (:mod:`osprey_connectors.write_authorization`), as a
run does. A restore and a run therefore meet one mechanism and one check, and a
manual write never rides a person's switch alone.

**What it allows.** Exactly the channels the call writes, each at exactly the
value it writes (``min == max``), once. A knob that travels
(:func:`~osprey_optimizer.environments.connector_env.travels`, and it has a
largest change per write) is allowed the values between the setpoint it is read
at and the requested one, and the grant the writes that way may take. The move
reads the setpoints again before each write, and the grant judges every value it
writes: a write outside that interval is refused, wherever the knob was found.

**One call.** The route issues that grant itself, which the owner's switch for
the machine allows only while it stands at ``allowed``; it makes its move, whose
lease it renews, and revokes the grant. Below ``allowed`` nothing is written: the
call answers ``403`` with the refusal's reason and asks the operator to set the
switch to allowed. There is no request to approve and no call to repeat.

**The owner** is the ``X-Osprey-Owner`` header, the one a run's start reads:
the connector child that writes is stamped with it, so the write is judged by
that login's tier and record, and a call naming nobody is ``owner_unknown``.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TypeVar

from fastapi import HTTPException, status

from osprey_optimizer.environments.connector_env import _numeric, travels
from osprey_optimizer.environments.travel import writes_needed
from osprey_optimizer.environments.write_authority import WriteAuthority, use_write_authority
from osprey_optimizer.models.config import ControlTarget, ExecutionMode
from osprey_optimizer.models.exceptions import AUTHORIZATION_TOO_MANY_STEPS
from osprey_optimizer.models.protocols import EnvironmentProtocol
from osprey_optimizer.services.write_authorization import (
    keep_lease,
    longest_life_s,
    most_writes,
    retire_self_issued,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AUTHORIZATION_TOO_LONG",
    "CALLS_S",
    "LEASE_S",
    "SET_ALLOWED",
    "SWITCH_NOT_ALLOWED",
    "authorize_manual_write",
    "refused",
    "setpoint_channels",
]

_T = TypeVar("_T")

#: The lease of a manual write's grant, and its life when it is one write: long
#: enough to bring its connector child up and write once.
LEASE_S = 120.0

#: What the calls of one write on the way (its setpoint read, its put) are given in
#: the grant's life, beside the wait for the readbacks.
CALLS_S = 2.0

#: The reason a move is refused with when one authorization cannot last long enough.
AUTHORIZATION_TOO_LONG = "authorization_too_long"

#: The reason a manual write is refused with while the switch is on but not at
#: ``allowed`` (at ``asked``). The connectors' self-issue answers ``auth_revoked``
#: there, which reads as "an authorization this program held has ended"; a
#: manual write held none, so its caller is told what stands in its way. Local
#: to the optimizer: :mod:`osprey_connectors.refusals` names no such reason.
SWITCH_NOT_ALLOWED = "switch_not_allowed"

#: The refusals of a self-issue that mean the switch stands below ``allowed``.
_BELOW_ALLOWED = frozenset({"auth_revoked", "switch_off", "stopped_since", SWITCH_NOT_ALLOWED})

#: What a refusal below ``allowed`` asks of the operator.
SET_ALLOWED = (
    "A manual write goes out only while the write switch for this machine is at "
    "allowed: set it to allowed from the chip, then repeat this call."
)


#: What a refused move that is too long asks of its caller.
_GO_PART_OF_THE_WAY = "Set the variables to a point on the way first."


def setpoint_channels(env: EnvironmentProtocol, variables: Mapping[str, float]) -> dict[str, float]:
    """``{setpoint channel: value}`` for *variables*, as the environment writes them.

    422 for a variable the environment does not have, or a value that is not a
    finite number inside the variable's range: nothing is asked for a write
    that cannot be made.
    """
    known = env.variables
    channels: dict[str, float] = {}
    for name, value in variables.items():
        meta = known.get(name)
        if meta is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unknown variable(s): [{name!r}]",
            )
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Variable {name} value {value} is not finite",
            )
        if not meta.min_value <= value <= meta.max_value:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Variable {name} value {value} is outside bounds "
                    f"[{meta.min_value}, {meta.max_value}]"
                ),
            )
        channel = meta.setpoint_pv
        if channel in channels and channels[channel] != float(value):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Two variables write {channel} with different values",
            )
        channels[channel] = float(value)
    return channels


def refused(reason: str | None, detail: str | None) -> HTTPException:
    """The answer to a write that is refused: ``403``, its reason and words in the detail.

    ``409`` for a lease that lapsed.
    """
    from osprey_connectors.refusals import refusal_phrase

    phrase: str | None = None
    if reason in _BELOW_ALLOWED:
        phrase = SET_ALLOWED
    elif reason is not None:
        with contextlib.suppress(ValueError):  # not a reason of the write verdict
            phrase = refusal_phrase(reason)
    if phrase is not None and detail is not None and phrase in detail:
        phrase = None  # the connector's own words carry it
    return HTTPException(
        status_code=(
            status.HTTP_409_CONFLICT if reason == "auth_lease_lapsed" else status.HTTP_403_FORBIDDEN
        ),
        detail={
            "reason": reason,
            "message": " ".join(p for p in (phrase, detail) if p) or reason,
        },
    )


@dataclass(frozen=True)
class _Ask:
    """What the grant of one manual write allows, and how long it lasts."""

    channels: dict[str, tuple[float, float]]
    writes: int = 1
    life_s: float = LEASE_S


def _ask(env: EnvironmentProtocol, variables: Mapping[str, float], owner: str | None) -> _Ask:
    """What setting *variables* on *env* needs; reads the setpoints of the knobs that travel.

    Raises:
        HTTPException: ``422`` as :func:`setpoint_channels`; ``503`` for a setpoint
            that cannot be read; ``403`` for a move one authorization cannot cover.
    """
    channels = {
        channel: (value, value) for channel, value in setpoint_channels(env, variables).items()
    }
    if not travels(env):
        return _Ask(channels)
    knobs = env.variables
    max_steps = {name: step for name in variables if (step := knobs[name].max_step) is not None}
    if not max_steps:
        return _Ask(channels)
    for name, step in max_steps.items():
        if step <= 0:
            raise refused(
                "LIMITS", f"The largest change per write of {name} is {step}, which allows none."
            )

    found = _setpoints(env, list(max_steps), owner)
    for name, setpoint in found.items():
        value = float(variables[name])
        channels[knobs[name].setpoint_pv] = (min(setpoint, value), max(setpoint, value))
    writes = writes_needed(
        {name: abs(variables[name] - setpoint) for name, setpoint in found.items()}, max_steps
    )
    if writes > (most := most_writes(channels)):
        raise refused(
            AUTHORIZATION_TOO_MANY_STEPS,
            f"The move needs up to {writes} writes; one authorization for its channels allows "
            f"at most {most}. Nothing was written. {_GO_PART_OF_THE_WAY}",
        )
    takes_s = writes * (env._spec.readback_timeout_seconds + CALLS_S)
    if takes_s > (longest := longest_life_s()):
        raise refused(
            AUTHORIZATION_TOO_LONG,
            f"The move needs up to {writes} writes, which may take {takes_s / 3600:.1f} h; one "
            f"authorization lasts at most {longest / 3600:.1f} h. Nothing was written. "
            f"{_GO_PART_OF_THE_WAY}",
        )
    return _Ask(channels, writes, min(LEASE_S + takes_s, longest))


def _setpoints(env: EnvironmentProtocol, names: list[str], owner: str | None) -> dict[str, float]:
    """The setpoint each of *names* is at now; ``503`` when one gives no number."""
    try:
        # A read needs no authorization, but goes to the owner's connector child.
        with use_write_authority(WriteAuthority(owner=owner, required=False)):
            readings = env.get_setpoints(names)
    except Exception as e:
        logger.exception("Could not read the setpoints before a manual write")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"The setpoints could not be read, nothing was written: {e}",
        ) from e
    found = {name: _numeric(readings[name]) for name in names}
    if missing := [
        f"{name} ({env.variables[name].setpoint_pv})" for name, v in found.items() if v is None
    ]:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"The setpoint of {', '.join(missing)} could not be read, nothing was written.",
        )
    return {name: v for name, v in found.items() if v is not None}


def _control_system_section() -> object:
    from osprey_connectors.config import get_config_value

    return get_config_value("control_system", None)


def authorize_manual_write(
    *,
    env: EnvironmentProtocol,
    variables: Mapping[str, float],
    target: ControlTarget,
    execution_mode: ExecutionMode | None,
    owner: str | None,
    label: str,
    write: Callable[[], _T],
) -> _T:
    """Run *write*, which sets *variables* on *env*, under an authorization for exactly that.

    The grant is issued here, used for this one move and revoked. A readonly
    call needs none: its writes are refused ``readonly_run`` whatever it holds.

    Raises:
        HTTPException: What *write* raises; ``422`` for a write that cannot be made
            (:func:`setpoint_channels`); ``503`` for a travelling knob whose setpoint
            cannot be read; ``403`` for a refusal, its reason in the detail (below
            ``allowed``, with :data:`SET_ALLOWED`); ``409`` for a lease that lapsed.
    """
    from osprey_connectors import write_authorization as wa

    if execution_mode is not None:
        with use_write_authority(WriteAuthority(owner=owner, required=False)):
            return write()
    ask = _ask(env, variables, owner)
    try:
        grant = wa.self_issue(
            _control_system_section(),
            target,
            ask.channels,
            steps=ask.writes,
            expires_at_ns=time.time_ns() + int(ask.life_s * 1e9),
            lease_s=LEASE_S,
            label=label,
            owner=owner,
        )
    except wa.AuthorizationRefused as no:
        # A self-issue's auth_revoked means the switch was not at allowed (or
        # left it during the issue): no authorization of this call has ended.
        reason = SWITCH_NOT_ALLOWED if no.reason == "auth_revoked" else no.reason
        raise refused(reason, no.detail) from no
    try:
        wa.start_lease(grant.id, owner=owner)
    except wa.AuthorizationRefused as no:
        retire_self_issued(grant)
        raise refused(no.reason, no.detail) from no
    authority = WriteAuthority(owner=owner, authorization=grant.id)
    heartbeat = keep_lease(
        authority,
        LEASE_S,
        owner=owner,
        lost="The lease could not be renewed; no further write is made.",
    )
    try:
        with use_write_authority(authority):
            return write()
    finally:
        heartbeat.stop(timeout=5)
        authority.end("released")
        retire_self_issued(grant)
        _retire(target, owner, grant.id)


def _retire(target: str, owner: str | None, authorization: str) -> None:
    """Stop the connector child that named *authorization*. Never raises."""
    from osprey_optimizer.environments.interface import existing_bridge

    bridge = existing_bridge()
    if bridge is None:
        return
    try:
        bridge.retire(target, None, owner=owner, authorization=authorization)
    except Exception:  # its grant is revoked; it can write nothing more
        logger.warning("Could not stop the connector child of %s", authorization, exc_info=True)
