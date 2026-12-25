"""The one place that puts a value on the machine. Only the broker's own forms import it."""

from __future__ import annotations

import asyncio
from abc import abstractmethod
from typing import cast

import aioca
from p4p import Value
from typing_extensions import override

from osprey_connectors.v2.channel_access import REFUSALS, ChannelAccess
from osprey_connectors.v2.channels import Channels
from osprey_connectors.v2.epics import check_name
from osprey_connectors.v2.pv_access import Holding, PvAccess
from osprey_connectors.v2.writer import Refused, Setting, Unconfirmed

__all__ = ["ChannelAccessMachine", "Machine", "PvAccessMachine"]

_TEXT = "it holds a number, not a text"
_NUMBER = "it holds a text, not a number"


class Machine(Channels):
    """Channels that can be written."""

    @abstractmethod
    async def put(
        self, channel: str, setting: Setting, *, deadline: float
    ) -> Refused | Unconfirmed | None:
        """Write *setting*, and wait until the server is done with it: then ``None``."""


class ChannelAccessMachine(ChannelAccess, Machine):
    """Write EPICS channels over Channel Access."""

    @override
    async def put(
        self, channel: str, setting: Setting, *, deadline: float
    ) -> Refused | Unconfirmed | None:
        check_name(channel)
        sent = False

        async def write() -> Refused | Unconfirmed | None:
            nonlocal sent
            try:
                info = await aioca.cainfo(channel, timeout=None)
                kind = info.datatype_strings[info.datatype]
                if not info.write:
                    return Refused(reason="the server denies write access")
                if info.count != 1:
                    return Refused(reason="it is an array, which cannot be written yet")
                if isinstance(setting, str) and kind not in ("string", "enum"):
                    return Refused(reason=_TEXT)
                if not isinstance(setting, str) and kind == "string":
                    return Refused(reason=_NUMBER)
                sent = True
                await aioca.caput(channel, setting, wait=True, timeout=None)
            except REFUSALS as e:
                if sent:
                    return Unconfirmed(reason=str(e), written=())
                return Refused(reason=str(e))
            return None

        waiting = asyncio.run_coroutine_threadsafe(write(), self._client.loop())
        try:
            async with asyncio.timeout(deadline):
                return await asyncio.wrap_future(waiting)
        except TimeoutError:
            return _late(sent, deadline)


class PvAccessMachine(PvAccess, Machine):
    """Write EPICS channels over PV Access."""

    @override
    async def put(
        self, channel: str, setting: Setting, *, deadline: float
    ) -> Refused | Unconfirmed | None:
        check_name(channel)
        loop = asyncio.get_running_loop()
        done: asyncio.Future[object] = loop.create_future()
        sent = False

        def fill(value: Holding) -> None:
            """Called with what the channel holds, to be changed into what is sent."""
            nonlocal sent
            _set(value, setting)
            sent = True

        def settle(said: object) -> None:
            if not done.done():
                done.set_result(said)

        operation = self._context().put(
            channel,
            lambda said: loop.call_soon_threadsafe(settle, said),
            builder=fill,
            request="field(value)record[block=true]",
        )
        try:
            async with asyncio.timeout(deadline):
                said = await done
        except TimeoutError:
            return _late(sent, deadline)
        finally:
            operation.close()
        if not isinstance(said, Exception):
            return None
        reason = str(said) or type(said).__name__
        return Unconfirmed(reason=reason, written=()) if sent else Refused(reason=reason)


def _late(sent: bool, deadline: float) -> Refused | Unconfirmed:
    if sent:
        return Unconfirmed(reason=f"the server was not done within {deadline:g} s", written=())
    return Refused(reason=f"no server has it within {deadline:g} s")


def _set(value: Holding, setting: Setting) -> None:
    held = value.get("value")
    if isinstance(held, Value) and held.getID() == "enum_t":
        states = cast("list[str]", held.get("choices"))
        if isinstance(setting, str):
            if setting not in states:
                raise ValueError(f"it has no state {setting!r}")
            setting = states.index(setting)
        value["value.index"] = setting
        return
    if not isinstance(held, bool | int | float | str):
        raise ValueError("it is an array, which cannot be written yet")
    if isinstance(setting, str) != isinstance(held, str):
        raise ValueError(_TEXT if isinstance(setting, str) else _NUMBER)
    value["value"] = setting
