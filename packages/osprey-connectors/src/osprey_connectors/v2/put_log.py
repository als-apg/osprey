"""The put log: who wrote a channel, when, and what."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from osprey_connectors.v2.record import FrozenTuple, Instant, Record
from osprey_connectors.v2.service import Unavailable

__all__ = ["PutLog", "PutPage", "PutRow"]


class PutRow(Record):
    """One logged write.

    ``at_text`` is the time as the log recorded it. ``at`` is the instant that
    text states, or ``None`` when it states no zone or cannot be read: a time
    that cannot be placed is shown as recorded, never guessed.

    ``channel`` is what was written, and ``field`` the part of it past the
    channel asked about: ``.HIHI`` for an EPICS field put, else ``None``.
    """

    channel: str
    field: str | None = None
    at: Instant | None = None
    at_text: str | None = None
    old: object = None
    new: object = None
    user: str | None = None
    client: str | None = None


class PutPage(Record):
    """The logged writes of one channel, newest first; those with no ``at`` come last.

    No rows means nothing is logged, not that nothing was written. ``truncated``
    says the log holds more than the page.
    """

    rows: FrozenTuple[PutRow] = ()
    truncated: bool = False


class PutLog(ABC):
    """Read a log of channel writes."""

    @abstractmethod
    async def history(
        self, channel: str, *, since: datetime | None, limit: int, deadline: float
    ) -> PutPage | Unavailable:
        """The writes of *channel* from *since* on, field puts included.

        A row whose time cannot be placed is kept whatever *since* is.

        Raises:
            ValueError: *since* states no zone.
        """

    @abstractmethod
    async def probe(self, deadline: float) -> str | Unavailable:
        """Whether the service answers: the evidence in plain words, or why not."""
