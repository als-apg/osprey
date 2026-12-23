"""The channel directory: which channels a control system has, and what serves each."""

from __future__ import annotations

from abc import ABC, abstractmethod

from osprey_connectors.v2.record import FrozenDict, FrozenTuple, Record
from osprey_connectors.v2.service import Unavailable

__all__ = ["Channel", "ChannelDirectory", "ChannelPage", "ChannelQuery", "Server"]


class Channel(Record):
    """One channel, as the directory lists it.

    ``server`` is the process that serves it, ``host`` the machine that runs on, and
    ``channel_type`` its type there: an EPICS IOC and record type, a Tango device
    server and class. ``active`` is whether the server announces it now. A field the
    directory does not state is ``None``. ``properties`` is what else it holds of the
    channel, under its own names.
    """

    name: str
    description: str | None = None
    channel_type: str | None = None
    server: str | None = None
    host: str | None = None
    active: bool | None = None
    properties: FrozenDict[str, str] = {}
    tags: FrozenTuple[str] = ()


class ChannelQuery(Record):
    """Which channels to find: those that match everything stated here.

    Each text is a pattern for the whole value, in which ``*`` stands for any text
    and ``?`` for any one character. A field with several matches any one of them.
    """

    name: str | None = None
    description: str | None = None
    channel_type: FrozenTuple[str] = ()
    server: FrozenTuple[str] = ()
    active: bool | None = None
    properties: FrozenDict[str, str] = {}


class ChannelPage(Record):
    """Some of the channels a query matches, in the directory's order of names.

    ``total`` is how many it matches in all. ``truncated`` says more follow the last
    one here: ask again with *after* set to its name.
    """

    channels: FrozenTuple[Channel] = ()
    total: int
    truncated: bool = False


class Server(Record):
    """One process that serves channels, with how many the directory lists for it.

    ``hosts`` are the machines its active channels name: normally one, none when no
    channel is active. ``inactive`` is how many channels the directory marks so.
    """

    name: str
    hosts: FrozenTuple[str] = ()
    channels: int
    inactive: int


class ChannelDirectory(ABC):
    """Read the control system's own directory of channels."""

    @abstractmethod
    async def search(
        self, query: ChannelQuery, *, after: str | None = None, limit: int, deadline: float
    ) -> ChannelPage | Unavailable:
        """At most *limit* channels *query* matches, those that follow the name *after*.

        Raises:
            ValueError: *limit* is below 1, or the directory cannot ask for *query*.
        """

    @abstractmethod
    async def find(self, name: str, *, deadline: float) -> Channel | None | Unavailable:
        """The channel called exactly *name*, ``None`` when the directory lists none."""

    @abstractmethod
    async def servers(self, *, deadline: float) -> tuple[Server, ...] | Unavailable:
        """Every server the directory names, by name: all of them, or ``Unavailable``."""

    @abstractmethod
    async def property_values(
        self, name: str, *, matching: str = "*", deadline: float
    ) -> tuple[str, ...] | Unavailable:
        """Every value of the property *name* that matches a pattern: all, or ``Unavailable``.

        Raises:
            ValueError: The directory cannot ask for such a property or pattern.
        """

    @abstractmethod
    async def probe(self, deadline: float) -> str | Unavailable:
        """Whether the service answers: the evidence in plain words, or why not."""
