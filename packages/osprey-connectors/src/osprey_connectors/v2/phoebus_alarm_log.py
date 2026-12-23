"""The alarm log a Phoebus alarm logger (4.7.1 or newer) keeps.

These points were read in the logger's source, from 4.7.1 to 5.0.5, and seen in a
running one, a 7.0.0 snapshot:

- ``GET /search/alarm`` answers a list, newest first by ``message_time``, the time
  the alarm server's message was logged. It holds at most ``size`` rows, and never
  more than the service's own maximum, 1000 unless a facility changes it.
- ``pv`` is not matched against the PV. It is a wildcard pattern, open at both
  ends, on ``config``: ``state:`` or ``config:`` and the path in the alarm tree. So
  ``state:*/NAME`` asks for the alarms alone, and a page can hold other PVs whose
  names begin with the one asked about. Those rows are dropped here.
- A path is stored without the backslashes that escape a slash inside a name, so a
  path is this PV's when it ends in ``/NAME``.
- An unknown ``start`` reads as now, and which spellings are known differs between
  versions. None is sent: the newest rows come first, so ``since`` ends the page.
- A deletion is logged without its ``delete`` mark, as a configuration of nothing
  but defaults. A PV's own always has a description, so a row with none is one.
- A move logs the new path first and then the deletion of the old one, so the
  newest row alone does not say what is in force. One logger can record several
  alarm trees, so a PV can be in force at several paths.
- A search the database failed can answer an empty list, with a success status.
  The root says whether the database is connected, so an empty list is asked about.

The logger still answers when it no longer receives alarms, so nothing here proves
that new ones are being logged.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Literal, TypeVar

from pydantic import Field, Json
from typing_extensions import override

from osprey_connectors.v2.alarm_log import AlarmConfig, AlarmDetail, AlarmLog, AlarmPage, AlarmRow
from osprey_connectors.v2.http import HttpReader, HttpService
from osprey_connectors.v2.record import ForeignRecord, FrozenTuple, Instant
from osprey_connectors.v2.service import Unavailable

__all__ = ["PhoebusAlarmLog"]

#: The most rows the service answers with, as it is delivered.
_MAX_ROWS = 1000


class _Row(ForeignRecord):
    """What every row says: which item of the alarm tree it is about, and when it was logged."""

    item: str = Field(alias="config")
    message_time: Instant


class _State(_Row):
    severity: str
    message: str | None = None
    current_message: str | None = None


class _Detail(ForeignRecord):
    title: str
    details: str


class _Body(ForeignRecord):
    """The configuration itself, which the service keeps as JSON text."""

    description: str | None = None
    enabled: bool
    latching: bool
    guidance: FrozenTuple[_Detail] = ()
    displays: FrozenTuple[_Detail] = ()


class _Config(_Row):
    user: str | None = None
    body: Json[_Body] = Field(alias="config_msg")


class _Database(ForeignRecord):
    status: str


class _Root(ForeignRecord):
    name: str
    version: str
    elastic: _Database


_RowT = TypeVar("_RowT", bound=_Row)


class PhoebusAlarmLog(AlarmLog):
    """Read one PV's logged alarms and its last logged alarm configurations."""

    def __init__(self, service: HttpService) -> None:
        self._http = HttpReader(service)

    @override
    async def history(
        self, channel: str, *, since: datetime | None, limit: int, deadline: float
    ) -> AlarmPage | Unavailable:
        if since is not None and since.utcoffset() is None:
            raise ValueError("since states no zone")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, not {limit}")
        # One row more than asked for tells a full page from the end of the log.
        size = min(limit + 1, _MAX_ROWS)
        found = await self._search("state", channel, size, tuple[_State, ...], deadline)
        if isinstance(found, Unavailable):
            return found
        recent = [row for row in found if since is None or row.message_time >= since]
        rows = [
            AlarmRow(
                at=row.message_time,
                severity=row.severity,
                status=row.current_message,
                message=row.message,
            )
            for row in recent
            if row.item.endswith(f"/{channel}")
        ]
        return AlarmPage(rows=tuple(rows[:limit]), truncated=len(recent) >= size)

    @override
    async def configs(
        self, channel: str, *, deadline: float
    ) -> tuple[AlarmConfig, ...] | Unavailable:
        found = await self._search("config", channel, _MAX_ROWS, tuple[_Config, ...], deadline)
        if isinstance(found, Unavailable):
            return found
        if len(found) >= _MAX_ROWS:
            return Unavailable(reason=f"the log holds {_MAX_ROWS} or more rows for such a name")
        latest: dict[str, _Config] = {}
        for row in found:
            if row.item.endswith(f"/{channel}"):
                latest.setdefault(row.item, row)
        return tuple(
            AlarmConfig(
                at=row.message_time,
                user=row.user,
                path=item.removeprefix("config:"),
                description=row.body.description,
                enabled=row.body.enabled,
                latching=row.body.latching,
                guidance=_details(row.body.guidance),
                displays=_details(row.body.displays),
            )
            for item, row in latest.items()
            if row.body.description is not None
        )

    @override
    async def probe(self, deadline: float) -> str | Unavailable:
        root = await self._root(deadline)
        if isinstance(root, Unavailable):
            return root
        return f"{root.name} {root.version} answered; this does not prove alarms are being logged"

    async def _search(
        self,
        kind: Literal["state", "config"],
        channel: str,
        size: int,
        reply: type[tuple[_RowT, ...]],
        deadline: float,
    ) -> tuple[_RowT, ...] | Unavailable:
        """The newest *size* rows of *kind* whose path names *channel* or a name it begins."""
        started = time.monotonic()
        params = {"pv": f"{kind}:*/{channel}", "size": str(size)}
        found = await self._http.get(
            "search", "alarm", params=params, reply=reply, deadline=deadline
        )
        if found == ():
            root = await self._root(deadline - (time.monotonic() - started))
            if isinstance(root, Unavailable):
                return Unavailable(reason=f"found nothing, and may not have looked: {root.reason}")
        return found

    async def _root(self, deadline: float) -> _Root | Unavailable:
        """What the service says of itself, when its database is connected."""
        root = await self._http.get(reply=_Root, deadline=deadline)
        if isinstance(root, _Root) and root.elastic.status != "Connected":
            return Unavailable(reason=f"its database: {root.elastic.status}")
        return root


def _details(entries: tuple[_Detail, ...]) -> tuple[AlarmDetail, ...]:
    return tuple(AlarmDetail(title=entry.title, details=entry.details) for entry in entries)
