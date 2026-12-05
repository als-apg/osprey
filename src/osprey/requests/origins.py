"""Which dead end offers which request: the one table, kept on the server.

A refused write carries a *reason*. :data:`ORIGINS` maps each reason to the kind
of request the refusal offers, or to ``None`` when it offers nothing. The keys are
the connectors' closed list (:data:`osprey_connectors.refusals.REASONS`) plus the
terminal-side :data:`LIMITS_REASON`; a test pins that every connectors reason is
present, so a reason added there must be placed here.

A refusal offers nothing when no request could lift it: a write authorization is
answered by the operator, a retry may clear the refusal by itself, and a scheduled
run has no person behind it. Access is offered where the deployment admin decides,
Machine data where the channel limits refused a value.

:func:`offer` builds the ``request`` member of the refusal frame:
``{"kind", "facts", "subject_key"}`` or ``None``. Per kind, :data:`_FACTS` says
which facts of the refusal become the request's facts and its subject key (the key
duplicates are found by): the channel for Machine data; for Access refused
``tier_never``, the write-access subject
(:data:`~osprey.requests.state.SUBJECT_WRITE_ACCESS`) and no facts, the same
request the filing form and the agent file for write access; for any other Access
refusal, the refused tool plus reason. The tool is not part of the refusal; the
caller passes it from the tool call the refusal answers.

The facts are named as :func:`osprey.requests.state.checkable` reads them, so an
offered request is checkable at a start exactly when its refusal is one a start
can find lifted: Machine data with the refused channel, a numeric asked value and
a liftable ``violation_type``, and write access. Every other offered request is
closed by a receiver with a note.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from osprey.requests.state import (
    ACCESS_TIER_NEVER,
    FACT_ASKED_VALUE,
    FACT_CHANNEL,
    FACT_REASON,
    FACT_VIOLATION,
    KIND_ACCESS,
    KIND_MACHINE_DATA,
    SUBJECT_WRITE_ACCESS,
)
from osprey_connectors.refusals import REASONS

__all__ = ["LIMITS_REASON", "ORIGINS", "offer", "offer_kind"]

#: The terminal-side reason of a write the limits database refused. Spelled here
#: rather than imported from the web terminal; a test pins the two equal.
LIMITS_REASON = "limits_violation"

#: Reasons that offer Access: the deployment admin decides who may write.
_ACCESS_REASONS: frozenset[str] = frozenset({"readonly_run", ACCESS_TIER_NEVER, "owner_unknown"})

#: Refusal reason to the kind of request it offers, or ``None`` for nothing.
ORIGINS: Mapping[str, str | None] = MappingProxyType(
    {
        **{reason: (KIND_ACCESS if reason in _ACCESS_REASONS else None) for reason in REASONS},
        LIMITS_REASON: KIND_MACHINE_DATA,
    }
)

#: The fields of one refused write that a Machine data request carries, named as
#: the refusal names them and as :func:`~osprey.requests.state.checkable` reads them.
_VIOLATION_FIELDS = (FACT_CHANNEL, FACT_ASKED_VALUE, FACT_VIOLATION)


def _access(refusal: Mapping[str, Any], tool: str | None) -> tuple[dict[str, Any], str] | None:
    reason = refusal["reason"]
    if reason == ACCESS_TIER_NEVER:
        return {}, SUBJECT_WRITE_ACCESS
    key = f"{tool}:{reason}" if tool else reason
    return {"tool": tool, FACT_REASON: reason}, key


def _machine_data(
    refusal: Mapping[str, Any],
    tool: str | None,  # noqa: ARG001 -- one signature for every kind in _FACTS
) -> tuple[dict[str, Any], str] | None:
    violations = refusal.get("violations")
    if not isinstance(violations, list):
        return None
    for item in violations:
        if isinstance(item, Mapping) and item.get(FACT_CHANNEL) is not None:
            facts = {field: item.get(field) for field in _VIOLATION_FIELDS}
            return facts, str(item[FACT_CHANNEL])
    return None


#: Per offered kind: the refusal's facts and subject key, or ``None`` when the
#: refusal lacks what the request needs.
_FACTS: Mapping[
    str, Callable[[Mapping[str, Any], str | None], tuple[dict[str, Any], str] | None]
] = MappingProxyType({KIND_ACCESS: _access, KIND_MACHINE_DATA: _machine_data})


def offer_kind(reason: str) -> str | None:
    """The kind of request *reason* offers; ``None`` for nothing or an unknown reason."""
    return ORIGINS.get(reason)


def offer(refusal: Mapping[str, Any] | None, *, tool: str | None) -> dict[str, Any] | None:
    """The ``request`` member of a refusal frame, or ``None`` when it offers nothing.

    *refusal* is the ``{reason, phrase, ...}`` dict the terminal reads off a tool
    result; *tool* is the name of the tool call it answers.
    """
    if not isinstance(refusal, Mapping):
        return None
    reason = refusal.get("reason")
    kind = ORIGINS.get(reason) if isinstance(reason, str) else None
    if kind is None:
        return None
    taken = _FACTS[kind](refusal, tool)
    if taken is None:
        return None
    facts, subject_key = taken
    return {"kind": kind, "facts": facts, "subject_key": subject_key}
