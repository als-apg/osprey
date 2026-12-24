"""Channels over EPICS Channel Access.

libca reads its settings once, when a process first uses it, and shares one set of
connections among all that use it there. So a process has one :class:`CaNetwork`, and
a second one is refused: no channel ever moves to another machine under its reader.

aioca ties a connection to the event loop that made it. One loop, on a thread of its
own, makes them all, so they outlast the loops of the callers.

These points were read in aioca 2.1 and seen with a soft IOC:

- A subscription the server refuses to serve is closed with a line on stderr and no
  word to its callback; ``close`` is where that shows.
- A lost connection is told through the loop, but a value straight from libca's
  thread. So the first value of the next connection can come before the loss.
- A subscription keeps the type and length it began with, whatever the server has
  after a restart.
- An array is asked for at its present length, which is a count of 0. Asked so, an
  empty array of at most one element reads as whatever the memory held.
- aioca destroys a context it made itself at exit, and that waits half a minute for a
  name server that is gone. One it finds on its thread it leaves alone.
"""

from __future__ import annotations

import asyncio
import atexit
import os
import re
import threading
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated, ClassVar, Never, Protocol, TypeVar, cast

import aioca
from epicscorelibs.ca import cadef
from pydantic import AfterValidator, Field
from typing_extensions import override

from osprey_connectors.v2.channels import Array, Channels, Details, Range, Reading, Update
from osprey_connectors.v2.record import FrozenTuple, Record
from osprey_connectors.v2.service import Unavailable

__all__ = ["CaNetwork", "ChannelAccess"]

_T = TypeVar("_T")

_Work = Coroutine[object, Never, _T]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

#: What aioca and libca raise in place of an answer.
_REFUSALS = (aioca.CANothing, cadef.CAException, cadef.Disconnected)

#: The alarm conditions by number, as in EPICS ``alarm.h``.
_ALARMS = (
    "NO_ALARM",
    "READ",
    "WRITE",
    "HIHI",
    "HIGH",
    "LOLO",
    "LOW",
    "STATE",
    "COS",
    "COMM",
    "TIMEOUT",
    "HW_LIMIT",
    "CALC",
    "SCAN",
    "LINK",
    "SOFT",
    "BAD_SUB",
    "UDF",
    "DISABLE",
    "SIMM",
    "READ_ACCESS",
    "WRITE_ACCESS",
)


class _Said(Protocol):
    """What aioca puts on the number, text or array it gives."""

    raw_stamp: tuple[int, int]
    severity: int
    status: int


def _address(text: str) -> str:
    _, colon, port = text.partition(":")
    if colon and not 0 < int(port) < 65536:
        raise ValueError(f"{port} is no port")
    return text


class CaNetwork(Record):
    """Where a process looks for its channels: at these addresses and nowhere else.

    An address is a host, with ``:port`` when that is not 5064. With ``tcp`` each is a
    name server, reached over TCP, which passes an SSH tunnel; otherwise each is sent
    the UDP search.
    """

    addresses: Annotated[
        FrozenTuple[
            Annotated[str, Field(pattern=r"^[^\s:]+(:[0-9]{1,5})?$"), AfterValidator(_address)]
        ],
        Field(min_length=1),
    ]
    tcp: bool = False


class _Client:
    """The one Channel Access client of a process: its settings, its loop and its thread."""

    _lock: ClassVar[threading.Lock] = threading.Lock()
    _only: ClassVar[_Client | None] = None

    def __init__(self, network: CaNetwork) -> None:
        self.network = network
        self._pid = os.getpid()
        addresses = " ".join(network.addresses)
        os.environ["EPICS_CA_AUTO_ADDR_LIST"] = "NO"
        os.environ["EPICS_CA_ADDR_LIST"] = "" if network.tcp else addresses
        os.environ["EPICS_CA_NAME_SERVERS"] = addresses if network.tcp else ""
        os.environ.pop("EPICS_CA_SERVER_PORT", None)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="ca", daemon=True)
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._start(), self._loop).result()
        # aioca closes its channels at exit, and none may be in use then. What is
        # registered last runs first, so this comes after aioca's own.
        atexit.register(self._stop)

    @classmethod
    def of(cls, network: CaNetwork) -> _Client:
        with cls._lock:
            if cls._only is None:
                cls._only = cls(network)
            if cls._only.network != network:
                raise RuntimeError(
                    f"this process reads Channel Access at {cls._only.network}, not {network}: "
                    "use another process"
                )
            return cls._only

    async def _start(self) -> None:
        cadef.ca_context_create(1)  # 1: callbacks come on libca's own threads
        mine = cadef.ca_current_context()
        aioca.get_channel_infos()  # has aioca take a context: this one, unless it had another
        if cadef.ca_current_context() != mine:
            raise RuntimeError("something else in this process already uses Channel Access")

    def _stop(self) -> None:
        if os.getpid() == self._pid:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(2.0)

    def loop(self) -> asyncio.AbstractEventLoop:
        if os.getpid() != self._pid:
            raise RuntimeError("Channel Access does not work in a forked process: spawn it")
        return self._loop


class _Subscription(aioca.Subscription):  # type: ignore[misc, no-any-unimported]  # untyped
    """One subscription, for as long as its connection lasts.

    ``over`` is done when it ends: with the reason when no other can follow, and with
    None when the connection was lost.
    """

    def __init__(self, channel: str, count: int, put: Callable[[Reading], None]) -> None:
        self.over: asyncio.Future[Unavailable | None] = asyncio.get_running_loop().create_future()
        self._put = put
        super().__init__(
            channel,
            self._take,
            events=aioca.DBE_VALUE | aioca.DBE_ALARM,
            datatype=None,
            format=aioca.FORMAT_TIME,
            count=count,
            all_updates=True,
            notify_disconnect=True,
            connect_timeout=None,
        )

    def _take(self, said: object) -> None:
        if self.over.done():
            return
        if isinstance(said, aioca.CANothing):
            self.over.set_result(None)
        else:
            self._put(_reading(said))

    @override
    def close(self, exc_info: tuple[object, object, object] | None = None) -> None:
        if exc_info and not self.over.done():
            # aioca gives the server's refusal by its number.
            number = re.search(r"bad status (\d+)$", str(exc_info[1]))
            why = cadef.ca_message(int(number[1])) if number else str(exc_info[1])
            self.over.set_result(Unavailable(reason=why))
        super().close(exc_info)


class _Updates(AsyncIterator[Update]):
    """The updates of one channel: filled on the client's loop, read on the caller's.

    It holds one loss and one reading that followed it, so it stays small.
    """

    def __init__(self, client: _Client, channel: str) -> None:
        self._caller = asyncio.get_running_loop()
        self._filled = asyncio.Event()
        self._lock = threading.Lock()
        self._loss: Unavailable | None = None
        self._reading: Reading | None = None
        self._skipped = 0
        self._ended = False
        self._closed = False
        self._following = asyncio.run_coroutine_threadsafe(self._follow(channel), client.loop())

    async def _follow(self, channel: str) -> None:
        """Subscribe anew after each loss: the channel may come back as another type."""
        try:
            while True:
                subscription = _Subscription(channel, await _count(channel), self._put)
                try:
                    refused = await subscription.over
                finally:
                    subscription.close()
                if refused:
                    break
                self._put(Unavailable(reason="the connection was lost"))
        except _REFUSALS as e:
            refused = Unavailable(reason=str(e))
        self._put(refused, ended=True)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._following.cancel()

    def _put(self, now: Reading | Unavailable, *, ended: bool = False) -> None:
        with self._lock:
            if self._closed:  # and the caller's loop may be closed too
                return
            self._skipped += self._reading is not None
            self._reading = None
            if isinstance(now, Reading):
                self._reading = now
            else:
                self._loss = now
            self._ended = ended
            self._caller.call_soon_threadsafe(self._filled.set)

    @override
    async def __anext__(self) -> Update:
        while True:
            with self._lock:
                now = self._loss or self._reading
                if now is not None:
                    if self._loss is not None:
                        self._loss = None
                    else:
                        self._reading = None
                    skipped, self._skipped = self._skipped, 0
                    return Update(now=now, skipped=skipped)
                if self._ended:
                    raise StopAsyncIteration
                self._filled.clear()
            await self._filled.wait()


class ChannelAccess(Channels):
    """Read EPICS channels over Channel Access.

    Building one starts the client of the process, or joins the one that runs.

    Raises:
        RuntimeError: This process reads another network already, or something else in
            it uses Channel Access.
    """

    def __init__(self, network: CaNetwork) -> None:
        self._client = _Client.of(network)

    @override
    async def read(self, channel: str, *, deadline: float) -> Reading | Unavailable:
        async def ask() -> Reading:
            count = await _count(channel)
            return _reading(
                await aioca.caget(channel, format=aioca.FORMAT_TIME, count=count, timeout=None)
            )

        return await self._ask(channel, ask, deadline)

    @override
    async def describe(self, channel: str, *, deadline: float) -> Details | Unavailable:
        async def ask() -> Details:
            said = await aioca.caget(channel, format=aioca.FORMAT_CTRL, count=1, timeout=None)
            info = await aioca.cainfo(channel, timeout=None)
            return _details(said, bool(info.write))

        return await self._ask(channel, ask, deadline)

    @override
    @asynccontextmanager
    async def watch(self, channel: str) -> AsyncIterator[AsyncIterator[Update]]:
        _check(channel)
        updates = _Updates(self._client, channel)
        try:
            yield updates
        finally:
            updates.close()

    async def _ask(
        self, channel: str, ask: Callable[[], _Work[_T]], deadline: float
    ) -> _T | Unavailable:
        _check(channel)
        client = self._client.loop()
        connected = False

        async def answer() -> _T | Unavailable:
            nonlocal connected
            try:
                await aioca.connect(channel, timeout=None)
                connected = True
                return await ask()
            except _REFUSALS as e:
                return Unavailable(reason=str(e))

        waiting = asyncio.run_coroutine_threadsafe(answer(), client)
        try:
            async with asyncio.timeout(deadline):
                return await asyncio.wrap_future(waiting)
        except TimeoutError:
            what = "answer" if connected else "server has it"
            return Unavailable(reason=f"no {what} within {deadline:g} s")


def _check(channel: str) -> None:
    if not channel or "\0" in channel:
        raise ValueError(f"{channel!r} is not a channel's name")


async def _count(channel: str) -> int:
    """How many elements to ask for: 0 is as many as there are now."""
    info = await aioca.cainfo(channel, timeout=None)
    return 1 if info.count == 1 else 0


def _reading(said: object) -> Reading:
    """What aioca gave as a record, which holds the plain number, text or array."""
    more = cast(_Said, said)
    seconds, nanos = more.raw_stamp
    return Reading(
        at=_EPOCH + timedelta(seconds=seconds, microseconds=nanos // 1000),
        value=cast("int | float | str | Array", said),
        severity=more.severity,
        alarm=_ALARMS[more.status] if 0 <= more.status < len(_ALARMS) else str(more.status),
    )


def _details(said: object, writable: bool) -> Details:
    def limits(kind: str) -> Range | None:
        low = getattr(said, f"lower_{kind}_limit", None)
        return None if low is None else Range(low=low, high=getattr(said, f"upper_{kind}_limit"))

    return Details(
        units=getattr(said, "units", None),
        precision=getattr(said, "precision", None),
        states=getattr(said, "enums", None),
        display=limits("disp"),
        control=limits("ctrl"),
        warning=limits("warning"),
        alarm=limits("alarm"),
        writable=writable,
    )
