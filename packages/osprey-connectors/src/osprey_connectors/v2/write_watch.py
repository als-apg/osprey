"""Following the authorization server from another interface, such as OSPREY's.

Such an interface shows what waits and what is in force, links to the page where a person
decides, and may stop everything. Nothing here can allow a write.
"""

from __future__ import annotations

import hashlib
from typing import Annotated

from pydantic import Field

from osprey_connectors.v2.broker_writer import HELD_S
from osprey_connectors.v2.http import HttpReader, HttpService
from osprey_connectors.v2.record import FrozenTuple, Record
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.writer import Authorization, Declined, Request

__all__ = ["Answered", "StopFor", "StopSaid", "Watch", "WriteState", "WriteWatcher"]


class Answered(Record):
    """What a person said to the request with the id ``request``."""

    request: str
    answer: Authorization | Declined


class WriteState(Record):
    """All there is to show. A request's own page is ``page``, ``/requests/`` and its id.

    ``answered`` goes back only as far as the server still knows. ``in_force`` is what this
    server allowed and the broker still takes, which only the broker can say.
    """

    page: str
    waiting: FrozenTuple[Request]
    answered: FrozenTuple[Answered]
    in_force: FrozenTuple[Authorization] | Unavailable

    @property
    def version(self) -> str:
        """The same for the same state, also from a server that has restarted."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class Watch(Record):
    """Tell me the state, once it is not ``seen`` any more."""

    seen: str | None


class StopFor(Record):
    """Stop all writes, for *login* of the interface that asks."""

    login: Annotated[str, Field(min_length=1, max_length=200)]


class StopSaid(Record):
    """``problem`` is what went wrong, ``None`` when everything is stopped and recorded."""

    problem: str | None


class WriteWatcher:
    """Follow *authorization_server*, whose settings name the same token as its login here."""

    def __init__(self, authorization_server: HttpService) -> None:
        self._server = HttpReader(authorization_server)

    async def watch(self, seen: WriteState | None) -> WriteState | Unavailable:
        """The present state: at once when it is not *seen*, else when it changes.

        Without a change it comes after some 20 seconds all the same.
        """
        question = Watch(seen=None if seen is None else seen.version)
        # The server may also have to wait for the broker, before and after.
        return await self._server.post("watch", question, reply=WriteState, deadline=3 * HELD_S)

    async def stop(self, login: str, *, deadline: float) -> Unavailable | None:
        """Stop all writes. ``None`` says that they are stopped; anything else may not be."""
        said = await self._server.post(
            "watch/stop", StopFor(login=login), reply=StopSaid, deadline=deadline
        )
        if isinstance(said, Unavailable):
            return said
        return None if said.problem is None else Unavailable(reason=said.problem)
