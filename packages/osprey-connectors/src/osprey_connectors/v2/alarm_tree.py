"""The alarm tree: which channels an alarm system watches, and what each alarm is now."""

from __future__ import annotations

from abc import ABC, abstractmethod

from osprey_connectors.v2.alarm_log import AlarmConfig
from osprey_connectors.v2.record import Instant, Record
from osprey_connectors.v2.service import Unavailable

__all__ = ["Alarm", "AlarmState", "AlarmTree"]


class AlarmState(Record):
    """What an alarm is now, and what its channel is now: the two can differ.

    ``severity``, ``message`` and ``at`` are the alarm's: the worst it reached and
    when, kept until someone acknowledges it. ``current_severity`` and
    ``current_message`` are what the channel itself reports.
    """

    at: Instant
    severity: str
    message: str
    acknowledged: bool
    current_severity: str
    current_message: str


class Alarm(Record):
    """One place in the alarm tree that watches a channel.

    ``state`` is ``None`` when the alarm system has reported none yet. What it
    reported in a form that cannot be read is :class:`Unavailable`, in that field
    alone.
    """

    path: str
    config: AlarmConfig | Unavailable
    state: AlarmState | Unavailable | None


class AlarmTree(ABC):
    """Follow a live alarm tree.

    Every answer is what the alarm system says now. One that has gone silent, or
    whose tree has not been read yet, is :class:`Unavailable`.
    """

    @abstractmethod
    async def alarms(self, *, deadline: float) -> tuple[Alarm, ...] | Unavailable:
        """Every alarm in the tree, the ones that are OK included, by path."""

    @abstractmethod
    async def alarms_of(self, channel: str, *, deadline: float) -> tuple[Alarm, ...] | Unavailable:
        """The alarms that watch *channel*, named as the tree names it, by path.

        There is one for each place that holds it. None means the tree does not.
        """

    @abstractmethod
    async def probe(self, deadline: float) -> str | Unavailable:
        """Whether the alarm system speaks: the evidence in plain words, or why not."""
