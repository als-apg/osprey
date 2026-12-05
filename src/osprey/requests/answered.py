"""What a start finds about the requests it checks (D7, D12).

A request is start-checkable (:func:`~osprey.requests.state.checkable`
answers ``"start"``) when a build can lift the refusal it was filed from:
Machine data refused by the write limits' bounds, an unlisted or a read-only
channel, and Access refused ``tier_never``. After a start, and on
``osprey requests answered``, each open one is judged against what the build
wrote, never against a source file:

* **Machine data** closes ``lifted`` when the built limits database
  (``data/channel_limits.json`` of the render, parsed by the write limits' own
  loader) admits the asked value on the channel: the channel is listed,
  writable, and no stated bound excludes the value
  (:func:`~osprey.requests.submit.classify_limit` finds nothing to lift). A
  channel still absent from the limits leaves the thread open and checkable:
  an unlisted channel is absent until its change is built. No limits file
  leaves every Machine data thread as it is.
* **Access** closes ``lifted`` when the sender's tier in the built
  deployment (``build_login_tiers``) writes. The check can no longer fire,
  and the thread is marked ``stale`` with the reason, only when the sender is
  off the roster or on a card whose tier a sign-in decides. A sender on the
  roster whose render could not be read stays open and checkable. The Access
  check needs no limits file.

:func:`start_findings` decides this from the folded requests and the built
facts; it reads and writes nothing. The caller writes each finding as the
host (:func:`~osprey.requests.filing.close_by_host` for ``lifted``,
:func:`~osprey.requests.filing.mark_stale` for ``stale``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from osprey.requests.state import (
    CHECK_START,
    FACT_ASKED_VALUE,
    FACT_CHANNEL,
    KIND_ACCESS,
    KIND_MACHINE_DATA,
    STATE_OPEN,
    Request,
    checkable,
)
from osprey.requests.submit import classify_limit
from osprey_connectors.control_system import ChannelLimitsConfig

__all__ = ["FINDING_LIFTED", "FINDING_STALE", "Finding", "Roster", "start_findings"]

#: A finding that closes the thread with cause ``lifted``.
FINDING_LIFTED = "lifted"
#: A finding that marks the thread ``stale``: its check can no longer fire.
FINDING_STALE = "stale"

#: The tier words under which a login's writes are not refused ``tier_never``.
_WRITING_TIERS = frozenset({"asked", "allowed"})


@dataclass(frozen=True)
class Roster:
    """The built deployment's roster facts the Access check reads.

    ``tiers`` is ``build_login_tiers`` of the build: each login whose tier the
    build decides, at its tier word. ``people`` names every person card on the
    roster; ``signed_in`` those of them whose tier a sign-in decides.
    """

    tiers: Mapping[str, str]
    people: frozenset[str]
    signed_in: frozenset[str]


@dataclass(frozen=True)
class Finding:
    """What a start observed about one open, start-checkable request.

    ``outcome`` is :data:`FINDING_LIFTED` or :data:`FINDING_STALE`; ``text``
    says what was observed, in the words the thread shows after
    "Lifted by a start:" or as the stale reason.
    """

    request: Request
    outcome: str
    text: str


def start_findings(
    requests: Iterable[Request],
    *,
    limits: Mapping[str, ChannelLimitsConfig] | None,
    roster: Roster | None,
) -> list[Finding]:
    """The findings a start makes on *requests*, in order.

    Args:
        requests: Folded requests; any kind and state. Only open, start-checkable
            ones are judged.
        limits: The built limits database by channel address, or ``None`` when
            the build holds none (or it could not be read): Machine data is
            then left as it is.
        roster: The built roster facts, or ``None`` when they could not be
            read: Access is then left as it is.
    """
    findings: list[Finding] = []
    for request in requests:
        if request.state != STATE_OPEN or checkable(request) != CHECK_START:
            continue
        finding: Finding | None = None
        if request.kind == KIND_MACHINE_DATA and limits is not None:
            finding = _limit_finding(request, limits)
        elif request.kind == KIND_ACCESS and roster is not None:
            finding = _access_finding(request, roster)
        if finding is not None:
            findings.append(finding)
    return findings


def _limit_finding(request: Request, limits: Mapping[str, ChannelLimitsConfig]) -> Finding | None:
    channel = request.facts.get(FACT_CHANNEL)
    value = request.facts.get(FACT_ASKED_VALUE)
    if not isinstance(channel, str) or channel not in limits:
        # Unlisted until its change is built: still checkable, never stale.
        return None
    if classify_limit(limits, channel, value) is not None:
        return None
    return Finding(request, FINDING_LIFTED, f"limits admit {value} on {channel}")


def _access_finding(request: Request, roster: Roster) -> Finding | None:
    sender = request.sender
    tier = roster.tiers.get(sender)
    if tier in _WRITING_TIERS:
        return Finding(request, FINDING_LIFTED, f"tier of {sender} now writes")
    if tier is not None:
        # The build decides this login's tier; a later build can still lift it.
        return None
    if sender not in roster.people:
        return Finding(request, FINDING_STALE, f"{sender} is not on the roster")
    if sender in roster.signed_in:
        return Finding(request, FINDING_STALE, f"the tier of {sender} is decided at sign-in")
    # On the roster with a tier the build could not read: leave it checkable.
    return None
