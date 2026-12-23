"""The put log a facility's caPutLog search service keeps.

The service is an Elastic Search-UI proxy, and these points of its query were
measured against one, so they stay as they are:

- The search is ``POST /search``; every GET spelling answers 404.
- Only ``queryConfig.search_fields`` filters by PV. ``state.searchTerm`` alone
  leaves the total unfiltered, and a ``state.filters`` entry on ``pv`` returns
  nothing because the field is text-analysed.
- No time range or sort is proven through the proxy, so ``since`` and the newest
  first order are applied here, to the page the service returned.
- ``wasSearched`` is false on a success, so ``results`` says whether this is an
  answer.

The match is on analysed text, so a page can hold other PVs that share words with
the one asked about. Those rows are not its history and are dropped here.

Retention is not known, and a change made by an IOC's own logic or a sequencer
leaves no entry, so an empty page is never evidence that the value did not change.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, TypeAlias

from pydantic import BeforeValidator, Field, ValidationError
from typing_extensions import override

from osprey_connectors.v2.put_log import PutLog, PutPage, PutRow
from osprey_connectors.v2.record import ForeignRecord, FrozenTuple, parse_instant
from osprey_connectors.v2.service import Transport, Unavailable

__all__ = ["CaPutLog"]

#: The most rows one call returns, because a page ends up in a tool result.
_MAX_ROWS = 200

_EARLIEST = datetime.min.replace(tzinfo=UTC)


def _unboxed(value: object) -> object:
    """A field's value, out of the ``{"raw": value}`` box the service wraps it in."""
    return value["raw"] if isinstance(value, dict) and "raw" in value else value


_Raw: TypeAlias = Annotated[object, BeforeValidator(_unboxed)]


class _Hit(ForeignRecord):
    """One search result."""

    pv: _Raw = None
    old: _Raw = None
    new: _Raw = None
    user: _Raw = None
    client: _Raw = None
    ioc_time: _Raw = Field(default=None, alias="ioctimestamp")
    index_time: _Raw = Field(default=None, alias="@timestamp")
    timestamp: _Raw = None

    def row(self, channel: str) -> PutRow | None:
        """This hit as a write to *channel* or a field of it; ``None`` for any other PV."""
        pv = _text(self.pv)
        if pv is None or not (pv == channel or pv.startswith(f"{channel}.")):
            return None
        # The IOC's own stamp is when the put happened; the index's is when it was stored.
        stamps = (self.ioc_time, self.index_time, self.timestamp)
        at_text = _text(next((stamp for stamp in stamps if stamp is not None), None))
        return PutRow(
            channel=pv,
            field=pv[len(channel) :] or None,
            at=_instant(at_text),
            at_text=at_text,
            old=self.old,
            new=self.new,
            user=_text(self.user),
            client=_text(self.client),
        )


class _Reply(ForeignRecord):
    """What a search answers."""

    results: FrozenTuple[_Hit]
    total: object = Field(default=None, alias="totalResults")


class CaPutLog(PutLog):
    """Read one PV's logged writes, its field puts included."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    @override
    async def history(
        self, channel: str, *, since: datetime | None, limit: int, deadline: float
    ) -> PutPage | Unavailable:
        if since is not None and since.utcoffset() is None:
            raise ValueError("since states no zone")
        limit = max(1, min(limit, _MAX_ROWS))
        # One row past the limit, so a full page differs from one that just fills.
        reply = await self._search(f"{channel}.*", limit + 1, deadline)
        if isinstance(reply, Unavailable):
            return reply

        rows = [row for hit in reply.results if (row := hit.row(channel)) is not None]
        if since is not None:
            rows = [row for row in rows if row.at is None or row.at >= since]
        rows.sort(key=lambda row: row.at or _EARLIEST, reverse=True)

        read = len(reply.results)
        unread = reply.total > read if isinstance(reply.total, int) else read > limit
        return PutPage(rows=tuple(rows[:limit]), truncated=len(rows) > limit or unread)

    @override
    async def probe(self, deadline: float) -> str | Unavailable:
        # The root's status is not a request this backend may send, so it searches.
        reply = await self._search("", 1, deadline)
        return reply if isinstance(reply, Unavailable) else "search answered"

    async def _search(self, term: str, rows: int, deadline: float) -> _Reply | Unavailable:
        body = {
            "state": {"searchTerm": term, "current": 1, "resultsPerPage": rows},
            "queryConfig": {"search_fields": {"pv": {}}},
        }
        answer = await self._transport.request("POST", "/search", json_body=body, deadline=deadline)
        if isinstance(answer, Unavailable):
            return answer
        try:
            return _Reply.model_validate(answer)
        except ValidationError:
            return Unavailable(reason="malformed response")


def _text(recorded: object) -> str | None:
    """A recorded value a row holds as text; any other is not that field's."""
    return recorded if isinstance(recorded, str) else None


def _instant(text: str | None) -> datetime | None:
    """The instant *text* states, or ``None`` for a time it does not place, such as IOC local time."""
    if text is None:
        return None
    try:
        return parse_instant(text)
    except ValueError:
        return None
