"""The alarm log: which alarms a channel raised, and how its alarm was last configured."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from osprey_connectors.v2.record import FrozenTuple, Instant, Record
from osprey_connectors.v2.service import Unavailable

__all__ = ["AlarmConfig", "AlarmDetail", "AlarmLog", "AlarmPage", "AlarmRow"]


class AlarmRow(Record):
    """One logged change of a channel's alarm.

    ``at`` is when the alarm system logged it, not the channel's own time stamp.
    ``severity`` and ``message`` are the alarm's, which may be latched; ``status``
    is what the channel itself reported then.
    """

    at: Instant
    severity: str
    status: str | None = None
    message: str | None = None


class AlarmPage(Record):
    """The logged alarms of one channel, newest first.

    No rows means nothing is logged, not that the channel never alarmed.
    ``truncated`` says the log may hold more than the page.
    """

    rows: FrozenTuple[AlarmRow] = ()
    truncated: bool = False


class AlarmDetail(Record):
    """One titled entry an alarm offers its operator: an instruction, or a display to open."""

    title: str
    details: str


class AlarmConfig(Record):
    """How a channel's alarm was configured when it was last edited, by *user*, *at* that time.

    ``path`` is its place in the alarm tree. ``disabled_until`` is when a disabled
    alarm is to come back, as the alarm system words it: a local time with no zone.
    """

    at: Instant
    user: str | None = None
    path: str
    description: str
    enabled: bool
    disabled_until: str | None = None
    latching: bool
    guidance: FrozenTuple[AlarmDetail] = ()
    displays: FrozenTuple[AlarmDetail] = ()


class AlarmLog(ABC):
    """Read a log of alarms."""

    @abstractmethod
    async def history(
        self, channel: str, *, since: datetime | None, limit: int, deadline: float
    ) -> AlarmPage | Unavailable:
        """The alarms of *channel* logged from *since* on, at most *limit*.

        Raises:
            ValueError: *since* states no zone, or *limit* is below 1.
        """

    @abstractmethod
    async def configs(
        self, channel: str, *, deadline: float
    ) -> tuple[AlarmConfig, ...] | Unavailable:
        """Every configuration of *channel* the log last saw in force, the last edited first.

        There is one for each place in an alarm tree that holds the channel, and none
        when the log holds none or saw each deleted. It does not say what the alarm
        system holds now.
        """

    @abstractmethod
    async def probe(self, deadline: float) -> str | Unavailable:
        """Whether the service answers: the evidence in plain words, or why not."""
