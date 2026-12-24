"""Writing without a broker of its own: the same rules, inside this process.

They guard against mistakes. They do not stop code of this process that goes around them,
an approval does not reach another process, and neither does a stop.
"""

from __future__ import annotations

import asyncio
import getpass
import secrets
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime, timedelta

from typing_extensions import override

from osprey_connectors.v2._machine import ChannelAccessMachine, Machine, PvAccessMachine
from osprey_connectors.v2.broker import Broker, Log, Look
from osprey_connectors.v2.epics import EpicsNetwork
from osprey_connectors.v2.limits import Limits
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.signing import Signed, SigningKey
from osprey_connectors.v2.writer import (
    Allowed,
    Authorization,
    Call,
    Declined,
    Outcome,
    Request,
    Setting,
    Unconfirmed,
    WriteMessage,
    Writer,
)

__all__ = ["Ask", "LocalWriter"]

#: Shows a person the request and the channels, and gives their answer.
Ask = Callable[[Request, Look], Awaitable[bool]]


class LocalWriter(Writer):
    """Write from this process, once *ask* says that a person agreed.

    ``pv_access`` is for the PV Access protocol in place of Channel Access.
    """

    def __init__(
        self,
        name: str,
        network: EpicsNetwork,
        limits: Limits,
        log: Log,
        ask: Ask,
        *,
        pv_access: bool = False,
        channel_deadline: float = 5.0,
    ) -> None:
        machine: Machine = (PvAccessMachine if pv_access else ChannelAccessMachine)(network)
        self._key = SigningKey()
        self._broker = Broker(
            name, machine, limits, self._key.public, log, deadline=channel_deadline
        )
        self._ask = ask
        self._held: dict[str, Signed] = {}

    @override
    async def authorize(
        self,
        channels: Mapping[str, Allowed],
        *,
        purpose: str,
        period_s: int,
        writes: int | None = None,
        deadline: float,
    ) -> Authorization | Declined | Unavailable:
        user = getpass.getuser()
        request = Request(
            id=secrets.token_hex(16),
            key=self._key.public,
            channels=channels,
            writes=writes,
            period_s=period_s,
            asked_by=user,
            purpose=purpose,
        )
        look = await self._broker.look(request.channels)
        try:
            async with asyncio.timeout(deadline):
                agreed = await self._ask(request, look)
        except TimeoutError:
            return Unavailable(reason=f"nobody answered within {deadline:g} s")
        if not agreed:
            return Declined(by=user)
        authorization = Authorization(
            id=request.id,
            machine=look.machine,
            run=look.run,
            key=request.key,
            channels=request.channels,
            writes=writes,
            until=datetime.now(UTC) + timedelta(seconds=period_s),
            asked_by=user,
            purpose=purpose,
            approved_by=user,
        )
        self._held[authorization.id] = self._key.sign(authorization)
        return authorization

    @override
    async def write(
        self, authorization: Authorization, settings: Mapping[str, Setting], *, deadline: float
    ) -> Outcome | Unavailable:
        if authorization.id not in self._held:
            raise ValueError("this writer was not given that authorization")
        call = Call(id=secrets.token_hex(16), authorization=authorization.id, settings=settings)
        message = WriteMessage(
            authorization=self._held[authorization.id], call=self._key.sign(call)
        )
        try:
            async with asyncio.timeout(deadline):
                return await self._broker.write(message)
        except TimeoutError:
            return Unconfirmed(reason=f"not done within {deadline:g} s", written=())

    async def stop(self) -> None:
        """End every authorization of this writer."""
        await self._broker.stop_now(getpass.getuser())
