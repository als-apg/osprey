"""Who wrote a channel, from the facility's caPutLog search service.

The V1 face of :class:`osprey_connectors.v2.caputlog.CaPutLog`, which holds the
query and the reading of its answer. This module builds the read-only HTTP path
from the spec and states the answer in V1's records.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from typing_extensions import override

from osprey_connectors._service_http import ReadOnlyTransport, Transport
from osprey_connectors.put_log._contract import PutLog, PutRow
from osprey_connectors.service_answers import BackendSpec, HistoryPage, Outcome, Unavailable
from osprey_connectors.v2 import caputlog, service


class _V2Transport:
    """A V1 transport as V2 takes one: an unanswered request is V2's ``Unavailable``."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    async def request(
        self, method: str, path: str, *, json_body: Mapping[str, object], deadline: float
    ) -> object:
        answer = await self._transport.request(method, path, json_body=json_body, deadline=deadline)
        if isinstance(answer, Unavailable):
            return service.Unavailable(reason=answer.reason)
        return answer


class CaPutLog(PutLog):
    """Read one PV's logged writes, its field puts included.

    Args:
        spec: The backend's spec; ``settings`` holds the connection block.
        project_dir: Unused; every backend takes it.
        transport: What sends the requests; by default the read-only one built from
            ``spec.settings``.
    """

    ALLOWED_REQUESTS = (("POST", "/search"),)

    def __init__(
        self,
        spec: BackendSpec,
        *,
        project_dir: Path | None = None,
        transport: Transport | None = None,
        **seams: object,
    ) -> None:
        super().__init__(spec, project_dir=project_dir, **seams)
        if transport is None:
            transport = ReadOnlyTransport(
                spec.settings, self.ALLOWED_REQUESTS, where=spec.settings_key
            )
        self._log = caputlog.CaPutLog(_V2Transport(transport))

    @override
    async def history(
        self, channel: str, since: datetime | None, limit: int, deadline: float
    ) -> HistoryPage[PutRow]:
        """The logged writes of *channel*, newest first within the page the service returned."""
        if since is not None and since.tzinfo is None:
            since = since.replace(tzinfo=UTC)
        page = await self._log.history(channel, since=since, limit=limit, deadline=deadline)
        if isinstance(page, service.Unavailable):
            return HistoryPage(outcome=Outcome.UNAVAILABLE, source=self.source, reason=page.reason)
        rows = [
            PutRow(
                at=row.at_text,
                channel=row.channel,
                field=row.field,
                old=row.old,
                new=row.new,
                user=row.user,
                client=row.client,
            )
            for row in page.rows
        ]
        return HistoryPage(
            outcome=Outcome.FOUND if rows else Outcome.NO_MATCH,
            source=self.source,
            rows=rows,
            truncated=page.truncated,
            reason=None if rows else "no logged puts",
        )

    @override
    async def probe(self, deadline: float) -> str | Unavailable:
        """Whether a search answers."""
        answer = await self._log.probe(deadline)
        return Unavailable(answer.reason) if isinstance(answer, service.Unavailable) else answer
