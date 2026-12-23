"""The channel directory a ChannelFinder service (4.7.3 or newer) keeps, filled by RecSync.

These points were read in the service's source, from 4.7.3 to 5.2.1, and seen in both:

- ``GET /resources/channels/combined`` answers a page of channels, in name order, and
  with ``~track_total_hits`` how many match in all.
- ``~search_after`` continues after a name. Paging by ``~from`` stops at the service's
  result window, 10,000 channels unless a facility changes it, so it is not used. A
  single page as large as the window is answered HTTP 400.
- A value is a wildcard pattern for the whole text, matched without regard to case.
  It is split on ``,``, ``|`` and ``;`` and any piece may match. Nothing escapes that,
  so a pattern that holds one is refused rather than sent as another question.
- Any other parameter is a pattern for a property's name, so a page can hold a
  channel whose property differs in case. A name that starts with ``~`` is an option,
  and one that ends in ``!`` turns its meaning round.
- No route lists a property's values, or the IOCs, so both read every channel that
  has the property.

RecSync's ``time`` states no zone unless the facility turns that on, so it is left
among the properties, as text.
"""

from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Mapping

from pydantic import Field
from typing_extensions import override

from osprey_connectors.v2.channel_directory import (
    Channel,
    ChannelDirectory,
    ChannelPage,
    ChannelQuery,
    Server,
)
from osprey_connectors.v2.http import HttpReader, HttpService
from osprey_connectors.v2.record import ForeignRecord, FrozenTuple
from osprey_connectors.v2.service import Unavailable

__all__ = ["ChannelFinder"]

_SERVER = "iocName"
_HOST = "hostName"
_TYPE = "recordType"
_STATUS = "pvStatus"
_STATUSES = {"Active": True, "Inactive": False}

#: What the service splits a value on.
_SEPARATORS = ",|;"

#: The channels read at a time when all are, inside the service's result window.
_SWEEP = 5000


class _Property(ForeignRecord):
    name: str
    value: str | None = None


class _Tag(ForeignRecord):
    name: str


class _Channel(ForeignRecord):
    name: str
    properties: FrozenTuple[_Property] = ()
    tags: FrozenTuple[_Tag] = ()

    def values(self) -> dict[str, str]:
        return {held.name: held.value for held in self.properties if held.value is not None}


class _Reply(ForeignRecord):
    channels: FrozenTuple[_Channel]
    total: int = Field(alias="count")


class ChannelFinder(ChannelDirectory):
    """Read a ChannelFinder service.

    *description_property* is the property that holds a channel's description, which
    RecSync copies only where the facility configures it.
    """

    def __init__(self, service: HttpService, *, description_property: str = "recordDesc") -> None:
        self._http = HttpReader(service)
        self._description = description_property

    @override
    async def search(
        self, query: ChannelQuery, *, after: str | None = None, limit: int, deadline: float
    ) -> ChannelPage | Unavailable:
        if limit < 1:
            raise ValueError(f"limit must be at least 1, not {limit}")
        # One channel more than asked for tells whether any follow.
        reply = await self._read(self._params(query), after, limit + 1, deadline)
        if isinstance(reply, Unavailable):
            return reply
        return ChannelPage(
            channels=tuple(self._channel(found) for found in reply.channels[:limit]),
            total=reply.total,
            truncated=len(reply.channels) > limit,
        )

    @override
    async def find(self, name: str, *, deadline: float) -> Channel | None | Unavailable:
        # A separator is asked for as any one character, and the answer checked.
        pattern = name.translate(dict.fromkeys(map(ord, _SEPARATORS), "?"))
        reply = await self._read({"~name": pattern}, None, _SWEEP, deadline)
        if isinstance(reply, Unavailable):
            return reply
        return next((self._channel(found) for found in reply.channels if found.name == name), None)

    @override
    async def servers(self, *, deadline: float) -> tuple[Server, ...] | Unavailable:
        channels: Counter[str] = Counter()
        inactive: Counter[str] = Counter()
        hosts: defaultdict[str, Counter[tuple[bool, str]]] = defaultdict(Counter)
        async for page in self._sweep({_SERVER: "*"}, deadline):
            if isinstance(page, Unavailable):
                return page
            for found in page:
                values = found.values()
                server = values.get(_SERVER)
                if server is None:
                    continue
                active = values.get(_STATUS) != "Inactive"
                channels[server] += 1
                inactive[server] += not active
                if _HOST in values:
                    hosts[server][active, values[_HOST]] += 1
        return tuple(
            Server(
                name=name, host=_main(hosts[name]), channels=channels[name], inactive=inactive[name]
            )
            for name in sorted(channels)
        )

    @override
    async def property_values(
        self, name: str, *, matching: str = "*", deadline: float
    ) -> tuple[str, ...] | Unavailable:
        values: set[str] = set()
        async for page in self._sweep({_property(name): _pattern(matching)}, deadline):
            if isinstance(page, Unavailable):
                return page
            held = (found.values().get(name) for found in page)
            values.update(value for value in held if value is not None)
        return tuple(sorted(values))

    @override
    async def probe(self, deadline: float) -> str | Unavailable:
        page = await self.search(ChannelQuery(), limit=1, deadline=deadline)
        return page if isinstance(page, Unavailable) else f"search answered: {page.total} channels"

    def _params(self, query: ChannelQuery) -> dict[str, str]:
        """The request for *query*, without its paging."""
        own = {
            "~name": _any_of(query.name),
            self._description: _any_of(query.description),
            _TYPE: _any_of(query.channel_type),
            _SERVER: _any_of(query.server),
            _STATUS: {None: None, True: "Active", False: "Inactive"}[query.active],
        }
        for name in query.properties:
            if _property(name) in own:
                raise ValueError(f"{name!r} is a field of the query, not one of its properties")
        asked = {name: _pattern(text) for name, text in query.properties.items()}
        return asked | {name: text for name, text in own.items() if text is not None}

    def _channel(self, found: _Channel) -> Channel:
        rest = found.values()
        active = _STATUSES.get(rest.get(_STATUS, ""))
        if active is not None:
            del rest[_STATUS]
        return Channel(
            name=found.name,
            description=rest.pop(self._description, None),
            channel_type=rest.pop(_TYPE, None),
            server=rest.pop(_SERVER, None),
            host=rest.pop(_HOST, None),
            active=active,
            properties=rest,
            tags=tuple(tag.name for tag in found.tags),
        )

    async def _read(
        self, params: Mapping[str, str], after: str | None, size: int, deadline: float
    ) -> _Reply | Unavailable:
        paging = {"~size": str(size), "~track_total_hits": "true"}
        if after is not None:
            paging["~search_after"] = after
        return await self._http.get(
            "resources",
            "channels",
            "combined",
            params={**params, **paging},
            reply=_Reply,
            deadline=deadline,
        )

    async def _sweep(
        self, params: Mapping[str, str], deadline: float
    ) -> AsyncIterator[tuple[_Channel, ...] | Unavailable]:
        """Every channel that matches, a page at a time, or what cut the reading short."""
        ends = time.monotonic() + deadline
        after, seen = None, 0
        while True:
            reply = await self._read(params, after, _SWEEP, ends - time.monotonic())
            if isinstance(reply, Unavailable):
                yield Unavailable(reason=f"only {seen} channels were read: {reply.reason}")
                return
            yield reply.channels
            if len(reply.channels) < _SWEEP:
                return
            after = reply.channels[-1].name
            seen += len(reply.channels)


def _pattern(text: str) -> str:
    if any(separator in text for separator in _SEPARATORS):
        raise ValueError(f"{text!r} holds one of {_SEPARATORS!r}, which ChannelFinder splits on")
    return text


def _any_of(texts: str | tuple[str, ...] | None) -> str | None:
    """The patterns as the one value that matches any of them; ``None`` asks nothing."""
    if isinstance(texts, str):
        texts = (texts,)
    return "|".join(map(_pattern, texts)) if texts else None


def _property(name: str) -> str:
    """*name*, when a parameter called that asks for the property."""
    if not re.fullmatch(r"(?!~)[^\s*?]([^*?]*[^\s*?!])?", name):
        raise ValueError(f"{name!r} does not name a ChannelFinder property")
    return name


def _main(hosts: Counter[tuple[bool, str]]) -> str | None:
    """The host most channels name, those of active ones first, then by name."""
    ranked = sorted(hosts, key=lambda seen: (not seen[0], -hosts[seen], seen[1]))
    return ranked[0][1] if ranked else None
