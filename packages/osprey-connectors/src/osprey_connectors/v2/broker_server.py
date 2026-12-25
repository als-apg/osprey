"""The write broker as a server: ``python -m osprey_connectors.v2.broker_server SETTINGS``.

``SETTINGS`` is a JSON file with the fields of :class:`BrokerSettings`. A SIGHUP stops every
authorization, for when the authorization server cannot be reached.
"""

from __future__ import annotations

import asyncio
import signal
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat
from starlette.applications import Starlette
from starlette.routing import Route

from osprey_connectors.v2._machine import ChannelAccessMachine, Machine, PvAccessMachine
from osprey_connectors.v2._serving import json_route, serve, settings
from osprey_connectors.v2.broker import Broker, Log, Look
from osprey_connectors.v2.broker_writer import Done
from osprey_connectors.v2.epics import EpicsNetwork
from osprey_connectors.v2.limits import read_limits
from osprey_connectors.v2.record import FrozenTuple, Record
from osprey_connectors.v2.signing import PublicKey, Signed
from osprey_connectors.v2.writer import WriteMessage

__all__ = ["BrokerSettings", "Names", "Stopped", "broker_app"]


class BrokerSettings(Record):
    """``trusted_key`` is the public key of the authorization server."""

    machine: str
    protocol: Literal["channel_access", "pv_access"]
    network: EpicsNetwork
    limits: Annotated[Path, Field(strict=False)]
    trusted_key: PublicKey
    log: Annotated[Path, Field(strict=False)]
    channel_deadline_s: Annotated[FiniteFloat, Field(gt=0)] = 5.0
    host: str
    port: int
    certificate: Annotated[Path | None, Field(strict=False)] = None
    certificate_key: Annotated[Path | None, Field(strict=False)] = None


class Names(Record):
    """The channels a person is about to decide on."""

    channels: Annotated[FrozenTuple[str], Field(max_length=1000)]


class Stopped(Record):
    """The stop has taken hold."""


def broker_app(broker: Broker) -> Starlette:
    async def write(message: WriteMessage) -> Done:
        return Done(outcome=await broker.write(message))

    async def look(names: Names) -> Look:
        return await broker.look(names.channels)

    async def stop(signed: Signed) -> Stopped:
        await broker.stop(signed)
        return Stopped()

    @asynccontextmanager
    async def life(_: Starlette) -> AsyncIterator[None]:
        loop = asyncio.get_running_loop()
        stopping: set[asyncio.Task[None]] = set()

        def hang_up() -> None:
            task = loop.create_task(broker.stop_now("the broker's host"))
            stopping.add(task)
            task.add_done_callback(stopping.discard)

        loop.add_signal_handler(signal.SIGHUP, hang_up)
        yield

    return Starlette(
        routes=[
            Route("/write", json_route(WriteMessage, write), methods=["POST"]),
            Route("/look", json_route(Names, look), methods=["POST"]),
            Route("/stop", json_route(Signed, stop), methods=["POST"]),
        ],
        lifespan=life,
    )


def main() -> None:
    chosen = settings(BrokerSettings, Path(sys.argv[1]))
    channel_access = chosen.protocol == "channel_access"
    machine: Machine = (ChannelAccessMachine if channel_access else PvAccessMachine)(chosen.network)
    broker = Broker(
        chosen.machine,
        machine,
        read_limits(chosen.limits),
        chosen.trusted_key,
        Log(chosen.log),
        deadline=chosen.channel_deadline_s,
    )
    serve(broker_app(broker), chosen.host, chosen.port, chosen.certificate, chosen.certificate_key)


if __name__ == "__main__":
    main()
