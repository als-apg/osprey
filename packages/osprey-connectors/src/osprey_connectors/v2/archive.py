"""The archive: what a channel's value was."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta

from osprey_connectors.v2.record import FrozenTuple, Instant, Record
from osprey_connectors.v2.service import Unavailable

__all__ = ["Archive", "Bin", "Gap", "History", "NoValue", "Sample"]


class Gap(Record):
    """A time without a connection to the channel, so its value then is not known.

    ``start`` or ``end`` is ``None`` when the archive does not say.
    """

    start: Instant | None
    end: Instant | None


class Sample(Record):
    """One recorded value, and the *gap* it ended, if any.

    ``at`` is the channel's own time stamp, to the microsecond. ``severity`` is the
    number the archive gives: 0 no alarm, 1 minor, 2 major, 3 invalid.
    """

    at: Instant
    value: int | float | str | FrozenTuple[int | float | str]
    severity: int
    gap: Gap | None = None


class History(Record):
    """The samples of one channel in a period, oldest first.

    ``before`` is the last one from before the period: what the archive knows of the
    value at its start. No samples means none were recorded, not that the value held.
    """

    before: Sample | None = None
    samples: FrozenTuple[Sample] = ()


class NoValue(Record):
    """The channel is archived, but the archive gave no sample from the time looked at."""


class Bin(Record):
    """What the samples from *start* on, one width long, come to.

    ``count`` is how many are numbers. When none is, the rest are not numbers either.
    ``deviation`` is the sample standard deviation, ``severity`` the highest one, and
    ``gap`` says whether the connection was lost before one of the samples.
    """

    start: Instant
    count: int
    mean: float
    deviation: float
    minimum: float
    maximum: float
    severity: int
    gap: bool


class Archive(ABC):
    """Read what an archive recorded."""

    @abstractmethod
    async def history(
        self, channel: str, *, since: datetime, until: datetime, deadline: float
    ) -> History | None | Unavailable:
        """Every sample of *channel* from *since* to *until*, ``None`` if it is not archived.

        A channel the archive is still being set up for is not archived yet.

        Raises:
            ValueError: *channel* is no channel's name, *since* or *until* states no
                zone, or *until* is before *since*.
        """

    @abstractmethod
    async def values_at(
        self, channels: Sequence[str], at: datetime, *, lookback: timedelta, deadline: float
    ) -> Mapping[str, Sample | NoValue | None | Unavailable] | Unavailable:
        """The last sample of each of *channels* up to *at*, which is read to the millisecond.

        Every name in *channels* is a key. Its answer is :class:`NoValue` when the archive
        gave no sample from the *lookback* before *at*, ``None`` when the channel is not
        archived, and :class:`Unavailable` when it is not known which. When the archive did
        not answer at all, that is the one answer.

        A value the archive has no number for is not-a-number. A ``gap`` can be left out
        here: :meth:`history` has it.

        Raises:
            ValueError: One of *channels* is no channel's name, *at* states no zone, or
                *lookback* is not a whole number of days.
        """

    @abstractmethod
    async def bins(
        self,
        channel: str,
        *,
        since: datetime,
        until: datetime,
        width: timedelta,
        deadline: float,
    ) -> tuple[Bin, ...] | None | Unavailable:
        """The samples of *channel* summed up in bins of *width*, oldest first.

        ``None`` is for a channel that is not archived, as for :meth:`history`.

        The bins are the whole ones that hold *since* to *until*, counted from 1970 in
        UTC, so the first can start before *since* and the last end after *until*. One
        without a sample is not there. A channel of text or of arrays has none, which
        is :class:`Unavailable`; the states of an enumeration count as their numbers.

        Raises:
            ValueError: As for :meth:`history`, or *width* is one the archive does not
                have.
        """

    @abstractmethod
    async def probe(self, deadline: float) -> str | Unavailable:
        """Whether the archive answers: the evidence in plain words, or why not."""
