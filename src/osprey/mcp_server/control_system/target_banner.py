"""Shared wording for holders that stay pinned to the deployment baseline.

Most of the system follows the deployment's control-system target. A few holders
cannot, because they are bound to something the switch does not move:

* the **Phoebus bridge** talks to one running Phoebus product, whose PV context
  was established when that product started — a target switch does not
  re-address it;
* the **health runtime** reports on the deployment as configured, not on
  whatever target has since been selected.

A holder in that position must never be silent about it. Two agent-facing
strings come out of this module, and both are rendered from the same computed
facts so a refusal and a label can never disagree:

* :func:`baseline_pinned_line` — the informational line a *read* tool prepends
  to its normal output while the deployment is switched away from the baseline;
* :func:`baseline_refusal` — the message + suggestions an *action* tool refuses
  with, so a write is never quietly applied to the target the deployment left.

Both render nothing (``None``) while this login is on the baseline, which is
what keeps unswitched output byte-identical to what it was before this module
existed.

Why this module lives here
--------------------------
:mod:`osprey_connectors.control_context` owns the record contract, and this
module is the one place that turns that record plus the deployment config into
the sentence a user reads. Keeping the two together means there is exactly one
in-venv answer to "which target is this deployment on, and which one is its
baseline". The phoebus MCP server and the health runtime are each a *different
process* from the controls server, and both import this module rather than
restating the rule. Claude Code hooks, which run outside the venv and cannot
import any of this, restate it stdlib-only — see the ``control_context``
docstring for that contract.

Reuse
-----
The API is deliberately holder-agnostic so the HealthRuntime row can be built
from it without a second implementation:

* :func:`resolve_target_situation` returns the three facts
  (``control_target`` / ``default_target`` / ``switched``) and never raises;
* every renderer takes a *subject* (``"Phoebus"``, ``"HealthRuntime"``, …) and
  an optional pre-computed :class:`TargetSituation`, so a caller that needs
  several strings resolves the state once and renders many.

A holder that wants different phrasing than :func:`baseline_pinned_line` should
still take its facts from :func:`resolve_target_situation` — re-deriving the
deployment's target from config is how two holders start telling a user two
different things.

A surface that needs several published facts at once — the target, its label,
the switch outcome, the reachability sweep — reads
:func:`osprey_connectors.control_context.read_record` directly rather than
asking here fact by fact. This module renders wording; the record is the source.

Failure posture
---------------
Every failure mode collapses to "on the baseline": no record, an unreadable or
corrupt one, a payload from another schema, an unreadable config. That means a
broken read produces no refusal and no label rather than a wrong one — the same
fail-closed direction the record's own reader takes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from osprey.mcp_server.control_system.login_start import (
    NoControlTarget,
    from_record,
    login_targets,
    no_control_target_at,
)
from osprey.mcp_server.control_system.target_state import TARGET_LIVE
from osprey_connectors import control_context
from osprey_connectors import types as connector_types
from osprey_connectors.workspace import load_osprey_config

logger = logging.getLogger("osprey.mcp_server.control_system.target_banner")

#: Subject string for the phoebus holder. Spelled once so the refusal and the
#: read-tool label cannot drift apart across two modules.
PHOEBUS_SUBJECT = "Phoebus"

#: Error type carried by a baseline-pinned refusal envelope. Machine-readable
#: category shared by every holder that refuses for this reason, so a caller can
#: recognise "you are switched away" without matching on prose.
BASELINE_REFUSAL_ERROR_TYPE = "target_switched"

__all__ = [
    "BASELINE_REFUSAL_ERROR_TYPE",
    "PHOEBUS_SUBJECT",
    "TargetSituation",
    "baseline_pinned_line",
    "baseline_refusal",
    "prepend_line",
    "resolve_default_target",
    "resolve_control_target",
    "resolve_target_situation",
]


@dataclass(frozen=True)
class TargetSituation:
    """The two targets a baseline-pinned holder has to talk about.

    Attributes:
        control_target: The target the deployment is on (``live`` / ``va``), or
            ``None`` when the login has no control target (:attr:`no_target`).
        default_target: The target the deployment config declares.
        no_target: Set while this login's record sits outside the targets its
            login file lists (:func:`~osprey.mcp_server.control_system.login_start.no_control_target`).
    """

    control_target: str | None
    default_target: str
    no_target: NoControlTarget | None = None

    @property
    def switched(self) -> bool:
        """Whether the deployment has moved off its baseline, or this login has no target.

        A login outside its own targets is treated as switched by every
        baseline-pinned holder: the default target is not a machine it may use.
        """
        return self.no_target is not None or self.control_target != self.default_target


# -- resolution ------------------------------------------------------------


def resolve_default_target() -> str:
    """The deployment baseline: ``va`` for a virtual accelerator, else ``live``.

    The mapping comes from :func:`osprey_connectors.types.default_target` —
    the same predicate the connector-host supervisor and the switch-capability
    check read. Re-implementing it here would be a second opinion about what the
    deployment is, which is exactly the bug this module exists to prevent.
    """
    config = load_osprey_config()
    section = config.get("control_system") if isinstance(config, dict) else None
    return connector_types.default_target(section)


def resolve_control_target(default_target: str) -> str | None:
    """The deployment's current target, or *default_target* when unknowable.

    ``None`` when the record says the login has no control target.

    Read from :func:`osprey_connectors.control_context.read_record` — the one
    record every surface reads, so a refusal, a label and a chip cannot name
    three different machines. No record, an unreadable or corrupt one, and a
    payload from another schema all answer the same way: the baseline, so an
    unknown state produces no refusal and no label rather than a guess.
    """
    record = control_context.read_record()
    return default_target if record is None else record.target


def resolve_target_situation() -> TargetSituation:
    """Resolve both targets. Never raises; every failure reads as "on baseline"."""
    try:
        baseline = resolve_default_target()
    except Exception:  # pragma: no cover - config layer is defensive already
        logger.debug("Could not resolve the deployment default target", exc_info=True)
        return TargetSituation(control_target=TARGET_LIVE, default_target=TARGET_LIVE)

    try:
        control_target: str | None = resolve_control_target(baseline)
    except Exception:
        logger.debug("Could not resolve this login's target; assuming baseline", exc_info=True)
        control_target = baseline

    return TargetSituation(
        control_target=control_target,
        default_target=baseline,
        no_target=_no_target(control_target),
    )


def _no_target(control_target: str | None) -> NoControlTarget | None:
    """This login's no-target state. Never raises.

    The record's own statement first, which needs no config: a record on no
    target says so whatever the config read finds. Otherwise a login whose file
    lists its own targets is judged as standing on *control_target*.
    """
    try:
        record = control_context.read_record()
    except Exception:
        record = None
    if record is not None and record.no_target is not None:
        return from_record(record)
    if control_target is None:
        # The record named no target a moment ago and cannot be re-read: still none.
        return NoControlTarget(on=None, targets=(), start=None, reason=None, detail=None)
    try:
        config = load_osprey_config()
        if login_targets(config) is None:
            return None
        try:
            record = control_context.read_record()
        except Exception:
            record = None
        return no_control_target_at(config, control_target, record)
    except Exception:
        logger.debug("Could not read this login's own targets", exc_info=True)
        return None


def refuse_without_a_target(situation: TargetSituation | None = None, *, subject: str) -> None:
    """Refuse a tool call with ``no_control_target`` while the login has no control target.

    The one envelope every surface that answers about a machine raises in that
    state, so the agent reads the same sentence from a channel read, an archive
    read, a Phoebus screen, a health check or a plan lane. Returns quietly when
    the login is on a target.

    Args:
        situation: The resolved situation; resolved here when omitted.
        subject: What was refused, as a sentence's subject ("The archive read").

    Raises:
        ToolError: The login has no control target.
    """
    situation = resolve_target_situation() if situation is None else situation
    if situation.no_target is None:
        return
    raise_no_control_target(situation.no_target, subject=subject)


def refuse_off_the_default(situation: TargetSituation | None = None, *, subject: str) -> None:
    """Refuse a baseline-pinned call the login may not make on the default target.

    A holder pinned to the deployment's default target answers from that
    target whatever the login is on. For a login whose file lists its own
    targets and leaves the default out, that is a machine it may not use, so
    the call is refused with ``no_control_target`` as it is while the login has
    no control target at all. Every other login is refused only in the second
    case, exactly as :func:`refuse_without_a_target` refuses it.

    Args:
        situation: The resolved situation; resolved here when omitted.
        subject: What was refused, as a sentence's subject ("Phoebus").

    Raises:
        ToolError: The login has no control target, or the default target is
            not one of its own.
    """
    situation = resolve_target_situation() if situation is None else situation
    refuse_without_a_target(situation, subject=subject)
    try:
        config = load_osprey_config()
        if login_targets(config) is None:
            return
        try:
            record = control_context.read_record()
        except Exception:
            record = None
        bound = no_control_target_at(config, situation.default_target, record)
    except Exception:
        logger.debug("Could not read this login's own targets", exc_info=True)
        return
    if bound is not None:
        raise_no_control_target(bound, subject=subject)


def raise_no_control_target(no_target: NoControlTarget, *, subject: str) -> None:
    """Raise the ``no_control_target`` envelope for *no_target*. Always raises."""
    from osprey.mcp_server.control_system.login_start import REASON_NO_CONTROL_TARGET
    from osprey.mcp_server.errors import make_error

    make_error(
        REASON_NO_CONTROL_TARGET,
        f"{subject} is refused. {no_target.sentence}",
        [
            "Do not read, write or report this on another target: this login is kept "
            "off every target its login file does not list.",
            "Ask control_target for the start's state, and try again once the login is "
            "on one of its targets.",
        ],
        details=no_target.as_dict(),
    )


# -- rendering -------------------------------------------------------------


def baseline_pinned_line(subject: str, situation: TargetSituation | None = None) -> str | None:
    """The informational line a baseline-pinned read tool prepends, or ``None``.

    ``None`` — not an empty string — while this login is on the baseline, so a
    caller cannot accidentally prepend a blank line to unswitched output.

    Args:
        subject: The holder speaking, e.g. ``"Phoebus"``.
        situation: Pre-resolved facts; resolved here when omitted.
    """
    situation = resolve_target_situation() if situation is None else situation
    if not situation.switched:
        return None
    if situation.no_target is not None:
        return f"{subject} is not available to this login. {situation.no_target.sentence}"
    return (
        f"{subject} is pinned to the deployment baseline "
        f"({situation.default_target}); this login is on the "
        f"{situation.control_target} target"
    )


def baseline_refusal(
    subject: str,
    action: str,
    situation: TargetSituation | None = None,
) -> tuple[str, list[str]] | None:
    """Refusal message + suggestions for an action tool, or ``None`` on baseline.

    The message opens with the same sentence :func:`baseline_pinned_line`
    renders, so a user who has already seen the label on a read tool recognises
    the refusal as the same fact rather than a new one.

    Args:
        subject: The holder speaking, e.g. ``"Phoebus"``.
        action: What was refused, as a capitalised noun phrase — e.g.
            ``"Driving a Phoebus widget"``.
        situation: Pre-resolved facts; resolved here when omitted.

    Returns:
        ``(message, suggestions)``, or ``None`` when nothing is refused.
    """
    situation = resolve_target_situation() if situation is None else situation
    line = baseline_pinned_line(subject, situation)
    if line is None:
        return None
    if situation.no_target is not None:
        return (
            f"{action} is refused. {line}",
            [
                "Do not act on the deployment's default target instead: this login may not use it.",
                "Ask control_target for the start's state.",
            ],
        )
    message = (
        f"{line}. {action} would act on the '{situation.default_target}' target, "
        f"not the '{situation.control_target}' one."
    )
    suggestions = [
        f"Switch back to the deployment's default target: "
        f"control_target_set(target='{situation.default_target}').",
        f"Or act on the '{situation.control_target}' target through the control-system "
        f"tools, which follow this login's target.",
    ]
    return message, suggestions


def prepend_line(line: str | None, payload: str) -> str:
    """Put *line* above *payload*, or return *payload* untouched when there is none.

    The untouched branch is the contract that keeps an unswitched tool's output
    byte-identical to what it produced before the holder was labelled.
    """
    return payload if not line else f"{line}\n{payload}"
