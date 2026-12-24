"""The write broker: every write is checked here, made here and recorded here.

It keeps nothing across a restart. Each start, and each stop, begins a new ``run``, and
an authorization names the run it was given for, so all that came before is over.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
from collections import defaultdict
from collections.abc import Iterable
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import Field

from osprey_connectors.v2._machine import Machine
from osprey_connectors.v2.limits import ChannelLimits, Limits
from osprey_connectors.v2.record import FrozenDict, Record
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.signing import PublicKey, Signed
from osprey_connectors.v2.writer import (
    Authorization,
    Call,
    Outcome,
    Refused,
    Setting,
    Unconfirmed,
    WriteMessage,
    Written,
    beyond,
)

__all__ = ["Broker", "Log", "Look", "Seen", "Stop"]

_logger = logging.getLogger(__name__)

#: How long an outcome is kept after its authorization ended, for a late second try.
_KEPT = timedelta(hours=1)


class Seen(Record):
    """What a person should know of a channel before they allow a write to it."""

    now: str
    limits: ChannelLimits | None


class Look(Record):
    """The present run, and the channels asked about."""

    machine: str
    run: str
    channels: FrozenDict[str, Seen]


class Stop(Record):
    """End *run*. One that is over already is not ended again."""

    run: str
    by: Annotated[str, Field(min_length=1)]


class Log:
    """A file with one JSON object a line, each on the disk before :meth:`add` returns."""

    def __init__(self, path: Path) -> None:
        self._file = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o640)

    async def add(self, event: str, **facts: object) -> None:
        """Raises ``OSError`` when the line could not be kept."""
        line = {"at": datetime.now(UTC).isoformat(), "event": event, **facts}
        await asyncio.to_thread(self._keep, (json.dumps(line) + "\n").encode())

    def _keep(self, line: bytes) -> None:
        if os.write(self._file, line) != len(line):
            raise OSError("the line was cut short: the disk may be full")
        os.fsync(self._file)


class _Made:
    """A call that was taken on: what it was, and what comes of it."""

    def __init__(self, call: Call, until: datetime, outcome: asyncio.Task[Outcome]) -> None:
        self.call = call
        self.until = until
        self.outcome = outcome


class Broker:
    """Make the writes that *trusted*, the key of the authorization server, has signed for.

    ``deadline`` is how long, in seconds, the machine may take over one channel.
    """

    def __init__(
        self,
        name: str,
        machine: Machine,
        limits: Limits,
        trusted: PublicKey,
        log: Log,
        *,
        deadline: float,
    ) -> None:
        self._name = name
        self._machine = machine
        self._limits = limits
        self._trusted = trusted
        self._log = log
        self._deadline = deadline
        self._run = secrets.token_hex(16)
        self._used: defaultdict[str, int] = defaultdict(int)
        self._made: dict[tuple[PublicKey, str], _Made] = {}
        self._turns: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def look(self, channels: Iterable[str]) -> Look:
        names = list(channels)
        now = await asyncio.gather(*map(self._now, names))
        seen = {
            name: Seen(now=text, limits=self._limits.get(name))
            for name, text in zip(names, now, strict=True)
        }
        return Look(machine=self._name, run=self._run, channels=seen)

    async def stop(self, signed: Signed) -> None:
        """Stop as the authorization server asks.

        Raises:
            ValueError: It did not ask.
        """
        stop = signed.open(Stop, self._trusted)
        if stop.run == self._run:
            await self.stop_now(stop.by)

    async def stop_now(self, by: str) -> None:
        """End every authorization there is. What was sent to the machine stays sent."""
        self._run = secrets.token_hex(16)  # first, whatever becomes of the log
        self._used.clear()
        await self._note("stop", by=by)

    async def write(self, message: WriteMessage) -> Outcome:
        try:
            granted = message.authorization.open(Authorization, self._trusted)
            call = message.call.open(Call, granted.key)
        except ValueError as e:
            return Refused(reason=str(e))
        if call.authorization != granted.id:
            return Refused(reason="the call is for another authorization")
        self._forget()
        made = self._made.get((granted.key, call.id))
        if made is None:
            work = asyncio.create_task(self._make(granted, call))
            made = self._made[granted.key, call.id] = _Made(call, granted.until, work)
        elif made.call != call:
            return Refused(reason="another call had this id")
        # A caller that goes away does not break off a write.
        return await asyncio.shield(made.outcome)

    async def _make(self, granted: Authorization, call: Call) -> Outcome:
        facts: dict[str, object] = {
            "call": call.id,
            "authorization": granted.id,
            "approved_by": granted.approved_by,
            "asked_by": granted.asked_by,
            "settings": dict(call.settings),
        }
        why = self._over(granted) or self._not_allowed(granted, call)
        if why is None:
            async with AsyncExitStack() as turns:
                for channel in sorted(call.settings):
                    await turns.enter_async_context(self._turns[channel])
                why = await self._too_far(call) or self._over(granted)
                if why is None:
                    return await self._send(granted, call, facts)
        await self._note("refused", **facts, reason=why)
        return Refused(reason=why)

    def _over(self, granted: Authorization) -> str | None:
        """Why *granted* no longer holds."""
        if granted.machine != self._name:
            return f"the authorization is for {granted.machine}, and this is {self._name}"
        if granted.run != self._run:
            return "the authorization was ended by a stop or a restart"
        if granted.until <= datetime.now(UTC):
            return f"the authorization ended at {granted.until.isoformat()}"
        return None

    def _not_allowed(self, granted: Authorization, call: Call) -> str | None:
        for channel, setting in call.settings.items():
            if channel not in granted.channels:
                return f"{channel}: not in the authorization"
            if beyond(granted.channels[channel], setting):
                return f"{channel}: {setting!r} is not within the authorization"
            if channel not in self._limits:
                return f"{channel}: the facility's limits do not name it"
            if why := self._limits[channel].refusal(setting):
                return f"{channel}: {why}"
        return None

    async def _too_far(self, call: Call) -> str | None:
        """Why a setting is too large a step from what its channel says now."""
        for channel, setting in call.settings.items():
            step = self._limits[channel].max_step
            if step is None or isinstance(setting, str):
                continue
            said = await self._machine.read(channel, deadline=self._deadline)
            if isinstance(said, Unavailable):
                return f"{channel}: its step cannot be checked: {said.reason}"
            if not isinstance(said.value, int | float):
                return f"{channel}: its step cannot be checked: it holds no number"
            if not abs(setting - said.value) <= step:  # also when it says NaN
                return f"{channel}: from {said.value:g} to {setting:g} is a step above {step:g}"
        return None

    async def _send(self, granted: Authorization, call: Call, facts: dict[str, object]) -> Outcome:
        if granted.writes is not None and self._used[granted.id] >= granted.writes:
            why = f"all {granted.writes} writes of the authorization are used"
            await self._note("refused", **facts, reason=why)
            return Refused(reason=why)
        self._used[granted.id] += 1
        try:
            await self._log.add("sending", **facts)
        except OSError as e:
            return Refused(reason=f"the write cannot be recorded: {e}")
        outcome = await self._put_all(granted, call)
        await self._note(
            "done", call=call.id, outcome=type(outcome).__name__, **outcome.model_dump(mode="json")
        )
        return outcome

    async def _put_all(self, granted: Authorization, call: Call) -> Outcome:
        now: dict[str, int | float | str | None] = {}
        for channel, setting in call.settings.items():
            why = self._over(granted)
            result: Refused | Unconfirmed | None = Refused(reason=why) if why else None
            if result is None:
                result = await self._machine.put(channel, setting, deadline=self._deadline)
            if result is None and self._limits[channel].confirm:
                said = await self._confirmed(channel, setting)
                if isinstance(said, Unconfirmed):
                    result = said
                else:
                    now[channel] = said
            elif result is None:
                now[channel] = None
            if result is not None:
                reason = f"{channel}: {result.reason}"
                if isinstance(result, Refused) and not now:
                    return Refused(reason=reason)
                return Unconfirmed(reason=reason, written=tuple(now))
        return Written(now=now)

    async def _confirmed(self, channel: str, setting: Setting) -> int | float | str | Unconfirmed:
        """What *channel* says after the write, when that is *setting*."""
        said = await self._machine.read(channel, deadline=self._deadline)
        if isinstance(said, Unavailable):
            return Unconfirmed(reason=f"it could not be read back: {said.reason}", written=())
        value = said.value
        if isinstance(value, np.ndarray):
            return Unconfirmed(reason="it reads as an array", written=())
        same = value == setting
        if isinstance(setting, str) and not isinstance(value, str):
            what = await self._machine.describe(channel, deadline=self._deadline)
            states = () if isinstance(what, Unavailable) else what.states or ()
            same = 0 <= value < len(states) and states[int(value)] == setting
        elif isinstance(value, float) and isinstance(setting, int | float):
            same = same or value == float(np.float32(setting))  # a single-precision channel
        if not same:
            return Unconfirmed(reason=f"it says {value!r} after {setting!r}", written=())
        return int(value) if isinstance(value, bool) else value

    async def _note(self, event: str, **facts: object) -> None:
        """Record what has happened, which a full disk does not undo."""
        try:
            await self._log.add(event, **facts)
        except OSError:
            _logger.exception("not recorded: %s %s", event, facts)

    async def _now(self, channel: str) -> str:
        try:
            said = await self._machine.read(channel, deadline=self._deadline)
        except ValueError as e:
            return str(e)
        return said.reason if isinstance(said, Unavailable) else str(said.value)

    def _forget(self) -> None:
        long_ago = datetime.now(UTC) - _KEPT
        for key in [key for key, made in self._made.items() if made.until < long_ago]:
            del self._made[key]
