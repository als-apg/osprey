"""The Machine data requests the deployment's built limits now admit.

A Machine data request asks for a value the write limits excluded when the
write was tried. Once the limits the stack runs with admit that value, by a
prepared change that was merged and built or by a hand edit and a build, the
request is answered: the host marks it accepted (when it still waits) and
live. :func:`admitted_requests` decides which requests that is, from the
built limits database (``data/channel_limits.json`` of the render, parsed by
the write limits' own loader) and the folded requests. It reads and writes
nothing; ``osprey up``, ``osprey restart`` and ``osprey requests answered``
read the database and the record and write the answers.

A request is answered when all of these hold:

* its kind is Machine data, it is waiting or accepted, and it is not seeded;
* its ``subject_key`` names a channel and its ``attempted_value`` is a number
  (:func:`~osprey.requests.changes.asked_value`);
* when it was filed from a refused write (it carries a ``violation_type``
  fact), the limits database could have caused that refusal: a value below
  the minimum or above the maximum, an unlisted channel or a read-only one.
  A refusal for the step size, a failed step check or an unreadable
  database is already in range and is never answered here;
* the database has an entry for the channel that is writable and states
  both ``min_value`` and ``max_value``;
* ``min_value <= value <= max_value``, inclusive as the write limits check it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from osprey.requests.changes import asked_value
from osprey.requests.state import KIND_MACHINE_DATA, STATE_ACCEPTED, STATE_WAITING, Request
from osprey_connectors.control_system import ChannelLimitsConfig

__all__ = ["Admitted", "admitted_requests"]

#: The fact a request filed from a refused write carries: the limits
#: validator's violation type.
_VIOLATION_TYPE = "violation_type"
#: The violation types a change to the built limits database can lift.
_LIMITS_VIOLATIONS = frozenset(
    {"MIN_EXCEEDED", "MAX_EXCEEDED", "UNLISTED_CHANNEL", "READ_ONLY_CHANNEL"}
)


@dataclass(frozen=True)
class Admitted:
    """A request whose asked value the limits now admit."""

    request: Request
    channel: str
    value: int | float


def admitted_requests(
    limits: Mapping[str, ChannelLimitsConfig], requests: Iterable[Request]
) -> list[Admitted]:
    """The requests among *requests* whose asked value *limits* admits, in order.

    Args:
        limits: The built limits database by channel address, as
            :class:`~osprey_connectors.control_system.LimitsValidator` loads it.
        requests: Folded requests; any kind and state.
    """
    admitted: list[Admitted] = []
    for request in requests:
        channel = _channel(request)
        value = asked_value(request) if channel else None
        if channel is None or value is None:
            continue
        entry = limits.get(channel)
        if entry is None or not entry.writable:
            continue
        low, high = entry.min_value, entry.max_value
        if low is not None and high is not None and low <= value <= high:
            admitted.append(Admitted(request=request, channel=channel, value=value))
    return admitted


def _channel(request: Request) -> str | None:
    if (
        request.kind != KIND_MACHINE_DATA
        or request.state not in (STATE_WAITING, STATE_ACCEPTED)
        or request.seeded
    ):
        return None
    if _VIOLATION_TYPE in request.facts and (
        request.facts[_VIOLATION_TYPE] not in _LIMITS_VIOLATIONS
    ):
        return None
    return request.subject_key or None
