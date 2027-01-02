"""The person's side of a program's write authorization: what an approval checks and shows.

:mod:`osprey_connectors.write_authorization` owns the files — the holder's
request, the grant, the ledger — and the writer that issues a grant under the
owner's record lock. What it cannot check, because it sits below the
control-system connectors and reads no config, is checked here, once, for the
two surfaces a person approves from: the web terminal's card
(``POST /api/terminal/write-authorizations``) and ``osprey write-authorization
approve``.

**What an approval refuses.** Each channel is judged by what a write to it on
the request's target is held to
(:func:`~osprey_connectors.v2.limits.limits_verdicts`): a channel the
connector would refuse is refused with the connector's reason, and limits that
cannot be read refuse every approval. Known limits bind on the side they
state, also where limits checking is off, and a listed channel with no numeric
range (an enum, a string) is not authorizable. A channel with no known limits
that the connector would write is approvable, and marked. The surfaces add the
login's tier, the read-only run, and (on the card) a current value that is not
a number.

**What the person is shown** (:func:`card`): every channel with its range, its
limits or that none are known, and its current value when the surface read one;
the steps, the expiry, the lease, the holder, the label and the completion the
run will perform; and that a write the limits refuse still costs its step,
because the step is spent before the connector's own checks run.

**On which view it counts** (:func:`approve_on_view`): only on one that was read
after the owner's record last changed. A stop pressed while the person was
reading is a change.
"""

from __future__ import annotations

import math
import numbers
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from osprey import control_view
from osprey_connectors import control_context
from osprey_connectors.identity import acting_identity
from osprey_connectors.write_authorization import (
    AUTHORIZATIONS_DIR_NAME,
    AuthorizationRefused,
    ChannelRange,
    Grant,
    WriteRequest,
    approve_request,
    list_grants,
    revoke_grants,
)

if TYPE_CHECKING:
    from osprey_connectors.v2.limits import LimitsVerdict

__all__ = [
    "LIMITS_COST_SENTENCE",
    "ApprovalRefused",
    "ChannelCheck",
    "ViewOutdated",
    "approve_on_view",
    "card",
    "check_channels",
    "declined_by",
    "grant_by_id",
    "grant_summary",
    "load_limits",
    "refusal",
]

#: Said on every approval surface: the step is spent before the limits run.
LIMITS_COST_SENTENCE: Final = (
    "A write the limits database refuses still costs its step: the step is "
    "spent before the connector's own checks run."
)

#: Why a channel cannot be approved, as each surface names it.
WRITES_REFUSED: Final = "writes_refused"
NOT_WRITABLE: Final = "not_writable"
NOT_NUMERIC: Final = "not_numeric"
OUTSIDE_LIMITS: Final = "outside_limits"
LIMITS_UNAVAILABLE: Final = "limits_unavailable"


class ApprovalRefused(Exception):
    """An approval surface refused, for *reason*, with a sentence a person can act on.

    Attributes:
        reason: One of this module's reason words, or a refusal reason of
            :data:`~osprey_connectors.refusals.REASONS`.
        detail: The sentence.
    """

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True)
class ChannelCheck:
    """One requested channel against its limits on the request's target.

    Attributes:
        address: The channel, spelled as the holder will write it.
        min: The requested lower bound.
        max: The requested upper bound.
        limit_min: The lowest value its limits allow, or ``None`` for no such limit.
        limit_max: The highest value its limits allow, or ``None`` for no such limit.
        limits_state: What is known of its limits: ``known``; ``none`` for a
            channel with no known limits that may be written; ``refused`` for one
            no write goes to; ``unreadable``.
        problem: Why it cannot be approved, or ``None``.
        detail: *problem* in words, without the address; ``None`` without one.
    """

    address: str
    min: float
    max: float
    limit_min: float | None
    limit_max: float | None
    limits_state: Literal["known", "none", "refused", "unreadable"]
    problem: str | None
    detail: str | None

    def to_payload(self) -> dict[str, Any]:
        return {
            "address": self.address,
            "min": self.min,
            "max": self.max,
            "limit_min": self.limit_min,
            "limit_max": self.limit_max,
            "limits_state": self.limits_state,
            "problem": self.problem,
        }


def load_limits(config: Mapping[str, Any], config_path: Path | str | None) -> dict[str, Any]:
    """The deployment's limits database, ``{address: ChannelLimitsConfig}``.

    Read through the one loader every surface uses
    (:meth:`~osprey_connectors.control_system.LimitsValidator.load_configured_database`).

    Raises:
        ApprovalRefused: ``limits_unavailable`` — not configured, or unreadable.
    """
    from osprey_connectors.control_system import LimitsValidator, mapping_config_lookup

    loaded, reason = LimitsValidator.load_configured_database(
        config_lookup=mapping_config_lookup(config),
        config_path=None if config_path is None else str(config_path),
    )
    if loaded is None:
        raise ApprovalRefused(
            LIMITS_UNAVAILABLE,
            f"No approval without the limits database: {reason}.",
        )
    return dict(loaded[0])


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def check_channels(
    request: WriteRequest,
    *,
    config: object,
    config_path: Path | str,
    current: Mapping[str, Any] | None = None,
) -> list[ChannelCheck]:
    """Every requested channel judged on the request's target, in the request's order.

    BLOCKING: reads the limits database *config* names.

    Args:
        request: The request a person is asked to approve.
        config: The loaded configuration. Anything but a mapping is one that
            could not be read, and refuses every channel.
        config_path: The file *config* was loaded from.
        current: ``{address: value}`` as a surface read it. A value that was read
            and is not a finite number makes its channel :data:`NOT_NUMERIC`; one
            not read (absent, or ``None``) says nothing.
    """
    from osprey_connectors.v2.limits import limits_verdicts

    verdicts = limits_verdicts(
        request.channels, target=request.target, config=config, config_path=config_path
    )
    values = {} if current is None else current
    checks: list[ChannelCheck] = []
    for address, bound in request.channels.items():
        verdict = verdicts[address]
        problem, detail = _problem(bound, verdict, values.get(address)) or (None, None)
        checks.append(
            ChannelCheck(
                address=address,
                min=bound.min,
                max=bound.max,
                limit_min=_finite(verdict.low),
                limit_max=_finite(verdict.high),
                limits_state=verdict.state,
                problem=problem,
                detail=detail,
            )
        )
    return checks


def _problem(bound: ChannelRange, verdict: LimitsVerdict, value: Any) -> tuple[str, str] | None:
    """Why a write inside *bound* cannot be approved, as a reason and its words; ``None`` if it can."""
    if verdict.reason is not None:
        reason = {"known": NOT_WRITABLE, "unreadable": LIMITS_UNAVAILABLE}.get(
            verdict.state, WRITES_REFUSED
        )
        return reason, verdict.reason
    if verdict.state == "known":
        if _finite(verdict.low) is None and _finite(verdict.high) is None:
            return NOT_NUMERIC, "the limits database states no numeric range"
        if (verdict.low is not None and bound.min < verdict.low) or (
            verdict.high is not None and bound.max > verdict.high
        ):
            return OUTSIDE_LIMITS, "the range asked for is outside its limits"
    if value is not None and _finite(value) is None:
        return NOT_NUMERIC, "the current value is not a number"
    return None


def refusal(checks: list[ChannelCheck]) -> ApprovalRefused | None:
    """The refusal the channels with a problem make, or ``None`` when every one passes.

    The reason is the first one's; the text names every one, so a person fixes
    the request once, and says once what several share.
    """
    failing = [check for check in checks if check.problem is not None]
    if not failing:
        return None
    addresses: dict[str, list[str]] = {}
    for check in failing:
        addresses.setdefault(str(check.detail), []).append(check.address)
    return ApprovalRefused(
        str(failing[0].problem),
        " ".join(
            f"{', '.join(names)}: {detail.rstrip('.')}." for detail, names in addresses.items()
        ),
    )


class ViewOutdated(Exception):
    """The owner's record changed after the view an approval was made on.

    Attributes:
        withdrawn: Whether the change landed during the approval, so that a
            grant was written and is revoked: the program must ask again.
            ``False`` when nothing was written.
    """

    def __init__(self, *, withdrawn: bool) -> None:
        self.withdrawn = withdrawn
        super().__init__("The control-context record changed after this view of it")


def approve_on_view(
    request: WriteRequest,
    *,
    seen: str | None,
    surface: Literal["chip", "cli"],
    record_file: Path | None = None,
    peers: Iterable[Path] | None = None,
) -> Grant:
    """Issue the grant for *request* if *seen* is still the owner's record. BLOCKING.

    Every approval by a person goes through here. *seen* is the
    :func:`~osprey.control_view.view_id` the surface read before it showed the
    request; the other arguments are
    :func:`~osprey_connectors.write_authorization.approve_request`'s. That
    function takes the record lock itself, so the record is looked at again
    after the grant is written, and a change in between revokes the grant.

    Raises:
        ViewOutdated: *seen* is not the record on disk.
        As :func:`~osprey_connectors.write_authorization.approve_request`.
    """
    try:
        epoch = control_view.epoch_if_current(seen, request.target, record_file)
    except control_context.RecordUnavailable as exc:
        raise AuthorizationRefused("record_unavailable") from exc
    if epoch is None:
        raise ViewOutdated(withdrawn=False)
    grant = approve_request(request, surface=surface, record_file=record_file, peers=peers)
    if control_view.view_id(record_file) != seen:
        directory = None if record_file is None else record_file.parent / AUTHORIZATIONS_DIR_NAME
        revoke_grants(by=acting_identity(), directory=directory, ids=[grant.id])
        raise ViewOutdated(withdrawn=True)
    return grant


def _clock(at_ns: int) -> str:
    return datetime.fromtimestamp(at_ns / 1e9, tz=UTC).isoformat(timespec="seconds")


def card(
    request: WriteRequest,
    checks: list[ChannelCheck],
    *,
    current: Mapping[str, Any] | None = None,
    now_ns: int | None = None,
) -> dict[str, Any]:
    """What a person approving *request* is shown, as JSON.

    Channels with ranges, limits, current values (``None`` where none
    was read) and problems; steps, expiry, lease, holder, owner, label,
    completion; whether it can be approved and, if not, why; and
    :data:`LIMITS_COST_SENTENCE`.
    """
    now = time.time_ns() if now_ns is None else now_ns
    refused = refusal(checks)
    channels = []
    for check in checks:
        row = check.to_payload()
        row["current"] = None if current is None else current.get(check.address)
        channels.append(row)
    return {
        "id": request.id,
        "owner": request.owner,
        "holder": request.holder,
        "target": request.target,
        "label": request.label,
        "completion": request.completion,
        "steps": request.steps,
        "lease_s": request.lease_s,
        "requested_at": _clock(request.requested_at_ns),
        "expires_at": _clock(request.expires_at_ns),
        "expires_in_s": max(0.0, round((request.expires_at_ns - now) / 1e9, 1)),
        "channels": channels,
        "approvable": refused is None and now < request.expires_at_ns,
        "refusal": None
        if refused is None
        else {"reason": refused.reason, "phrase": refused.detail},
        "limits_note": LIMITS_COST_SENTENCE,
    }


def grant_summary(
    grant: Grant, *, used: int | None = None, now_ns: int | None = None
) -> dict[str, Any]:
    """One grant as a surface lists it: who holds it, on what, how much is left, until when.

    *used* is the steps spent, where the surface can read the holder's ledger.
    """
    now = time.time_ns() if now_ns is None else now_ns
    return {
        "id": grant.id,
        "owner": grant.owner,
        "holder": grant.holder,
        "target": grant.target,
        "label": grant.label,
        "steps": grant.steps,
        "used": used,
        "lease_s": grant.lease_s,
        "expires_at": _clock(grant.expires_at_ns),
        "expires_in_s": max(0.0, round((grant.expires_at_ns - now) / 1e9, 1)),
        "approver": {"identity": grant.approver.identity, "surface": grant.approver.surface},
        "channels": {
            address: {"min": bound.min, "max": bound.max}
            for address, bound in grant.channels.items()
        },
        "revoked": None
        if grant.revoked is None
        else {"by": grant.revoked.by, "at": _clock(grant.revoked.at_ns)},
    }


def grant_by_id(directory: Path, authorization: str) -> Grant | None:
    """The grant *authorization* among those readable in *directory*; ``None`` for any other case.

    For a surface that names how a request was answered. A grant that is
    absent or unreadable, a directory that cannot be listed and a name that is
    not an id all answer ``None``.
    """
    try:
        grants, _unreadable = list_grants(directory)
    except OSError:
        return None
    return next((grant for grant in grants if grant.id == authorization), None)


def declined_by(grant: Grant | None) -> str | None:
    """Who declined the request *grant* answers; ``None`` for any other grant.

    A decline writes the grant already revoked, at its issue time
    (:func:`osprey_connectors.write_authorization.decline_request`); a stop
    marks a grant later. So a declined grant is a revoked grant whose
    ``revoked.at_ns`` equals its ``issued_at_ns``. It is a refusal, not an
    approval that ended.
    """
    if grant is None or grant.revoked is None or grant.revoked.at_ns != grant.issued_at_ns:
        return None
    return grant.revoked.by
