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

from datetime import datetime
from typing import Generic, TypeVar

from pydantic import Field, ValidationError
from typing_extensions import override

from osprey_connectors.v2.put_log import PutLog, PutPage, PutRow
from osprey_connectors.v2.record import ForeignRecord, FrozenTuple, Instant
from osprey_connectors.v2.service import Transport, Unavailable

__all__ = ["CaPutLog"]

_T = TypeVar("_T")


class _Box(ForeignRecord, Generic[_T]):
    """How the service wraps each field of a hit."""

    raw: _T


class _Hit(ForeignRecord):
    """One search result.

    ``ioctimestamp`` is when the put happened; the service's ``@timestamp`` is
    when it was indexed.
    """

    ioctimestamp: _Box[Instant]
    pv: _Box[str]
    old: _Box[object] = _Box(raw=None)
    new: _Box[object] = _Box(raw=None)
    user: _Box[str | None] = _Box(raw=None)
    client: _Box[str | None] = _Box(raw=None)


class _Reply(ForeignRecord):
    """What a search answers: one page of hits, and how many the service holds."""

    results: FrozenTuple[_Hit]
    total: int = Field(alias="totalResults")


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
        if limit < 1:
            raise ValueError(f"limit must be at least 1, not {limit}")
        reply = await self._search(f"{channel}.*", limit, deadline)
        if isinstance(reply, Unavailable):
            return reply
        rows = [
            PutRow(
                at=hit.ioctimestamp.raw,
                channel=hit.pv.raw,
                field=hit.pv.raw[len(channel) :] or None,
                old=hit.old.raw,
                new=hit.new.raw,
                user=hit.user.raw,
                client=hit.client.raw,
            )
            for hit in reply.results
            if (hit.pv.raw == channel or hit.pv.raw.startswith(f"{channel}."))
            and (since is None or hit.ioctimestamp.raw >= since)
        ]
        rows.sort(key=lambda row: row.at, reverse=True)
        return PutPage(rows=tuple(rows), truncated=reply.total > len(reply.results))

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
        except ValidationError as e:
            first = e.errors()[0]
            where = ".".join(map(str, first["loc"])) or "the reply"
            return Unavailable(reason=f"malformed response: {where}: {first['msg']}")
