"""Channels over EPICS PV Access.

These points were seen with p4p 4.3, a soft IOC and p4p's own server:

- A server is asked for some fields and may send all, or leave out those it lacks.
- p4p calls back on a thread of its own, for a watch possibly before ``monitor`` has
  returned what the callback is to read from.
- p4p keeps the last few updates of a watch, and says nothing of those it drops.
- After a lost connection it searches less and less often, so it can take half a
  minute to find a server that is back when that sends no beacons.
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Protocol, cast

import numpy as np
from p4p import Value
from p4p.client.raw import Context, Disconnected, Finished
from typing_extensions import override

from osprey_connectors.v2.channels import Array, Channels, Details, Range, Reading, Update
from osprey_connectors.v2.epics import EpicsNetwork, check_name
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.updates import Updates

__all__ = ["PvAccess"]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

_READING = "field(value,alarm,timeStamp,dimension,codec)"
_DETAILS = "field(value.choices,alarm,timeStamp,display,control,valueAlarm)"


class _Said(Protocol):
    """A p4p structure: ``get`` gives the field at a dotted path, None when it has none."""

    def get(self, path: str) -> object: ...

    def getID(self) -> str: ...


class Holding(_Said, Protocol):
    """A structure to be filled in before it is sent."""

    def __setitem__(self, path: str, value: object) -> None: ...


class _Closable(Protocol):
    def close(self) -> None: ...


class _Subscription(_Closable, Protocol):
    """``pop`` gives the next update, an exception for a loss, and None when it has none."""

    def pop(self) -> _Said | Exception | None: ...


class _Client(Protocol):
    """What is used of p4p's ``Context``."""

    def get(
        self, name: str, handler: Callable[[_Said | Exception], object], request: str
    ) -> _Closable: ...

    def monitor(self, name: str, handler: Callable[[], None], request: str) -> _Subscription: ...

    def put(
        self,
        name: str,
        handler: Callable[[object], object],
        builder: Callable[[Holding], None],
        request: str,
    ) -> _Closable: ...


class PvAccess(Channels):
    """Read EPICS channels over PV Access. Each has connections of its own."""

    def __init__(self, network: EpicsNetwork) -> None:
        addresses = " ".join(network.addresses)
        self._pid = os.getpid()
        self._shared: _Client = Context(
            "pva",
            conf={
                "EPICS_PVA_AUTO_ADDR_LIST": "NO",
                "EPICS_PVA_ADDR_LIST": "" if network.tcp else addresses,
                "EPICS_PVA_NAME_SERVERS": addresses if network.tcp else "",
            },
            useenv=False,
            nt=False,
        )

    @override
    async def read(self, channel: str, *, deadline: float) -> Reading | Unavailable:
        said = await self._get(channel, _READING, deadline)
        return said if isinstance(said, Unavailable) else _reading(said)

    @override
    async def describe(self, channel: str, *, deadline: float) -> Details | Unavailable:
        said = await self._get(channel, _DETAILS, deadline)
        return said if isinstance(said, Unavailable) else _details(said)

    @override
    @asynccontextmanager
    async def watch(self, channel: str) -> AsyncIterator[AsyncIterator[Update]]:
        check_name(channel)
        updates = Updates()
        lock = threading.Lock()
        opened: list[_Subscription] = []

        def drain() -> None:
            with lock:
                while opened and (said := opened[0].pop()) is not None:
                    if isinstance(said, Finished):
                        updates.put(Unavailable(reason="the server ended it"), ended=True)
                    elif isinstance(said, Disconnected):
                        updates.put(Unavailable(reason="the connection was lost"))
                    elif isinstance(said, Exception):
                        updates.put(Unavailable(reason=str(said)), ended=True)
                    else:
                        updates.put(_reading(said))

        subscription = self._context().monitor(channel, drain, request=_READING)
        try:
            opened.append(subscription)
            drain()  # what came before there was anything to read it from
            yield updates
        finally:
            updates.close()
            subscription.close()

    async def _get(self, channel: str, request: str, deadline: float) -> _Said | Unavailable:
        check_name(channel)
        loop = asyncio.get_running_loop()
        answered: asyncio.Future[_Said | Exception] = loop.create_future()

        def settle(said: _Said | Exception) -> None:
            if not answered.done():
                answered.set_result(said)

        operation = self._context().get(
            channel, lambda said: loop.call_soon_threadsafe(settle, said), request=request
        )
        try:
            async with asyncio.timeout(deadline):
                said = await answered
        except TimeoutError:
            return Unavailable(reason=f"no answer within {deadline:g} s")
        finally:
            operation.close()
        return Unavailable(reason=str(said)) if isinstance(said, Exception) else said

    def _context(self) -> _Client:
        if os.getpid() != self._pid:
            raise RuntimeError("PV Access does not work in a forked process: spawn it")
        return self._shared


def _reading(said: _Said) -> Reading | Unavailable:
    seconds = cast("int | None", said.get("timeStamp.secondsPastEpoch"))
    nanos = cast("int | None", said.get("timeStamp.nanoseconds")) or 0
    try:
        return Reading(
            at=None
            if seconds is None
            else _EPOCH + timedelta(seconds=seconds, microseconds=nanos // 1000),
            value=_value(said),
            severity=cast("int | None", said.get("alarm.severity")),
            alarm=cast("str | None", said.get("alarm.message")),
        )
    except (ValueError, OverflowError) as e:
        return Unavailable(reason=f"what it says cannot be read: {e}")


def _value(said: _Said) -> bool | int | float | str | Array:
    states = _enumeration(said)
    value = states.get("index") if states else said.get("value")
    if isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list) and all(isinstance(each, str) for each in value):
        return np.array(value, dtype=np.str_)
    if not isinstance(value, np.ndarray):
        raise ValueError(f"{said.getID()} has no single value")
    if codec := said.get("codec.name"):
        raise ValueError(f"the image is compressed with {codec}")
    # An image: its sizes come with the fastest changing first, numpy's with it last.
    sizes = [each.get("size") for each in cast("Sequence[_Said]", said.get("dimension") or ())]
    return value.reshape(cast("list[int]", sizes[::-1])) if sizes else value


def _enumeration(said: _Said) -> _Said | None:
    value = said.get("value")
    return value if isinstance(value, Value) and value.getID() == "enum_t" else None


def _details(said: _Said) -> Details:
    def limits(low: str, high: str) -> Range | None:
        lowest = cast("float | None", said.get(low))
        highest = cast("float | None", said.get(high))
        return None if lowest is None or highest is None else Range(low=lowest, high=highest)

    states = _enumeration(said)
    return Details(
        units=cast("str | None", said.get("display.units")),
        precision=cast("int | None", said.get("display.precision")),
        states=tuple(cast("list[str]", states.get("choices"))) if states else None,
        display=limits("display.limitLow", "display.limitHigh"),
        control=limits("control.limitLow", "control.limitHigh"),
        warning=limits("valueAlarm.lowWarningLimit", "valueAlarm.highWarningLimit"),
        alarm=limits("valueAlarm.lowAlarmLimit", "valueAlarm.highAlarmLimit"),
        writable=None,
    )
