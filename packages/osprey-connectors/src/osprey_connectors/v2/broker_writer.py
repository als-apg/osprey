"""Writing through the write broker, which alone can reach the machine."""

from __future__ import annotations

import asyncio
import getpass
import secrets
import time
from collections.abc import Mapping
from pathlib import Path

from typing_extensions import override

from osprey_connectors.v2.http import HttpReader, HttpService, Unreached
from osprey_connectors.v2.record import Record
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.signing import Signed, SigningKey
from osprey_connectors.v2.writer import (
    Allowed,
    Authorization,
    Call,
    Declined,
    Outcome,
    Refused,
    Request,
    Setting,
    Unconfirmed,
    WriteMessage,
    Writer,
)

__all__ = ["Answer", "BrokerWriter", "Done", "Granted", "Waiting"]

#: How long the authorization server holds a question before it says "still waiting".
HELD_S = 20.0


class Waiting(Record):
    """Nobody has answered yet: ask again."""

    waiting: bool = True


class Granted(Record):
    """An authorization, and the signed form the broker takes."""

    authorization: Authorization
    signed: Signed


class Answer(Record):
    """What the authorization server says to a request."""

    answer: Granted | Declined | Waiting


class Done(Record):
    """What the broker says to a write."""

    outcome: Outcome


class BrokerWriter(Writer):
    """Ask *authorization_server*, and write through *broker*.

    ``key_file`` holds the key of this login, and is made when missing. Every program of
    the login shares it, and so shares what a person allowed.
    """

    def __init__(
        self, authorization_server: HttpService, broker: HttpService, key_file: Path
    ) -> None:
        self._server = HttpReader(authorization_server)
        self._broker = HttpReader(broker)
        self._key = SigningKey(key_file)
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
        request = Request(
            id=secrets.token_hex(16),
            key=self._key.public,
            channels=channels,
            writes=writes,
            period_s=period_s,
            asked_by=getpass.getuser(),
            purpose=purpose,
        )
        end = time.monotonic() + deadline
        last = Unavailable(reason=f"nobody answered within {deadline:g} s")
        while (left := end - time.monotonic()) > 0:
            said = await self._server.post(
                "requests", request, reply=Answer, deadline=min(left, 2 * HELD_S)
            )
            if isinstance(said, Unavailable):
                if time.monotonic() < end:  # else it is only our own time that ran out
                    last = said
                await asyncio.sleep(min(1.0, max(0.0, end - time.monotonic())))
            elif isinstance(said.answer, Granted):
                granted = said.answer.authorization
                self._held[granted.id] = said.answer.signed
                return granted
            elif isinstance(said.answer, Declined):
                return said.answer
            else:
                last = Unavailable(reason=f"nobody answered within {deadline:g} s")
        return last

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
        end = time.monotonic() + deadline
        lost: Unavailable | None = None
        while (left := end - time.monotonic()) > 0:
            # The broker makes a call once, however often it is sent.
            said = await self._broker.post("write", message, reply=Done, deadline=left)
            if isinstance(said, Done):
                if lost and isinstance(said.outcome, Refused):
                    # A broker that started anew does not know what the last one did.
                    reason = f"{lost.reason}, and then: {said.outcome.reason}"
                    return Unconfirmed(reason=reason, written=())
                return said.outcome
            if isinstance(said, Unreached) and lost is None:
                return said
            if not isinstance(said, Unreached):
                lost = said
            await asyncio.sleep(min(0.5, max(0.0, end - time.monotonic())))
        reason = lost.reason if lost else f"no answer within {deadline:g} s"
        return Unconfirmed(reason=reason, written=())
