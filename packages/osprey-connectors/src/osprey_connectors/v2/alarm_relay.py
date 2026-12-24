"""The alarm tree over HTTP, for a reader the alarm system's own protocol does not reach.

Run the relay on a host that reaches the Kafka broker, with a YAML file that states
an :class:`AlarmRelay`::

    python -m osprey_connectors.v2.alarm_relay relay.yml

Elsewhere, :class:`RelayedAlarmTree` is the same tree, one hop later. What crosses
is the V2 records themselves, so both ends run the same release: a reply that lacks
a field, or has one more, is no answer.

The relay answers ``GET /alarms``, ``GET /alarms?channel=<name>`` and ``GET /``, the
probe, and refuses every other request. "No answer" is itself an answer with status
200, because a front end may replace the body of an error.
"""

from __future__ import annotations

import asyncio
import hmac
import signal
import sys
from collections.abc import AsyncIterator, Hashable
from contextlib import asynccontextmanager
from http import HTTPStatus
from pathlib import Path
from typing import Annotated
from urllib.parse import parse_qs, urlsplit

import yaml
from pydantic import AfterValidator, Field
from pydantic_core import to_json
from typing_extensions import override

from osprey_connectors.v2.alarm_tree import Alarm, AlarmTree
from osprey_connectors.v2.http import HttpReader, HttpService, TokenLogin, authorization
from osprey_connectors.v2.phoebus_alarm_tree import PhoebusAlarmServer, follow_phoebus_alarm_tree
from osprey_connectors.v2.record import ForeignRecord, FrozenTuple, Record
from osprey_connectors.v2.service import Unavailable

__all__ = ["AlarmRelay", "RelayedAlarmTree", "serve_alarm_tree"]

#: The longest request head read.
_MAX_HEAD_BYTES = 16 * 1024

#: Seconds one client has to send its request and take the reply.
_EXCHANGE = 30.0


class AlarmRelay(Record):
    """The alarm server a relay follows, where it listens, and who may read it.

    ``auth`` is stated, never assumed: ``None`` serves whoever reaches the port. The
    relay speaks plain HTTP, so TLS is for the front end before it.
    """

    alarm_server: PhoebusAlarmServer
    host: Annotated[str, Field(min_length=1)]
    port: Annotated[int, Field(ge=1, le=65535)]
    auth: TokenLogin | None


def _whole(alarm: Alarm) -> Alarm:
    """*alarm*, when the relay stated every field: a default is not something it said."""
    for record in (alarm, alarm.config, alarm.state):
        if record is not None and record.model_fields_set != type(record).model_fields.keys():
            raise ValueError("a field is missing: the relay runs another release")
    return alarm


class _Alarms(ForeignRecord):
    alarms: FrozenTuple[Annotated[Alarm, AfterValidator(_whole)]] | Unavailable


class _Probe(ForeignRecord):
    probe: str | Unavailable


class RelayedAlarmTree(AlarmTree):
    """The alarm tree a relay follows, read from the relay.

    Raises:
        ValueError: The login's variable holds no usable secret, or the CA file
            cannot be loaded.
    """

    def __init__(self, relay: HttpService) -> None:
        self._relay = HttpReader(relay)

    @override
    async def alarms(self, *, deadline: float) -> tuple[Alarm, ...] | Unavailable:
        reply = await self._relay.get("alarms", reply=_Alarms, deadline=deadline)
        return reply if isinstance(reply, Unavailable) else reply.alarms

    @override
    async def alarms_of(self, channel: str, *, deadline: float) -> tuple[Alarm, ...] | Unavailable:
        reply = await self._relay.get(
            "alarms", reply=_Alarms, params={"channel": channel}, deadline=deadline
        )
        return reply if isinstance(reply, Unavailable) else reply.alarms

    @override
    async def probe(self, deadline: float) -> str | Unavailable:
        reply = await self._relay.get(reply=_Probe, deadline=deadline)
        return reply if isinstance(reply, Unavailable) else reply.probe


@asynccontextmanager
async def serve_alarm_tree(
    tree: AlarmTree, *, host: str, port: int, auth: TokenLogin | None
) -> AsyncIterator[asyncio.Server]:
    """Serve *tree* on *host*:*port* for as long as the block runs.

    Raises:
        OSError: The address cannot be listened on.
        ValueError: The login's variable holds no usable secret.
    """
    expected = authorization(auth).get("Authorization")

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        late = asyncio.get_running_loop().call_later(_EXCHANGE, writer.transport.abort)
        try:
            status, body = await _answer(tree, expected, reader)
            content = to_json(body)
            writer.write(
                f"HTTP/1.1 {status.value} {status.phrase}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(content)}\r\n"
                "Cache-Control: no-store\r\n"
                "Connection: close\r\n\r\n".encode()
                + content
            )
            writer.close()
            await writer.wait_closed()
        except OSError:
            pass  # The client left.
        finally:
            late.cancel()
            writer.close()

    server = await asyncio.start_server(handle, host, port, limit=_MAX_HEAD_BYTES)
    try:
        yield server
    finally:
        server.close()


async def _answer(
    tree: AlarmTree, expected: str | None, reader: asyncio.StreamReader
) -> tuple[HTTPStatus, dict[str, object]]:
    """The status and body of the reply to the one request *reader* holds."""
    try:
        head = await reader.readuntil(b"\r\n\r\n")
        request, *headers = head.decode("latin-1").split("\r\n")
        method, target, _ = request.split(" ")
        url = urlsplit(target)
        query = parse_qs(url.query, keep_blank_values=True, errors="strict")
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError):
        return HTTPStatus.BAD_REQUEST, {"error": "not a request this relay reads"}
    if expected is not None and not _logged_in(headers, expected):
        return HTTPStatus.UNAUTHORIZED, {"error": "the token is missing or wrong"}
    if method != "GET":
        return HTTPStatus.METHOD_NOT_ALLOWED, {"error": "this relay only answers GET"}
    match url.path, list(query.items()):
        case "/", []:
            return HTTPStatus.OK, {"probe": await tree.probe(0)}
        case "/alarms", []:
            return HTTPStatus.OK, {"alarms": await tree.alarms(deadline=0)}
        case "/alarms", [("channel", [channel])]:
            return HTTPStatus.OK, {"alarms": await tree.alarms_of(channel, deadline=0)}
        case _:
            says = "this relay answers /, /alarms and /alarms?channel="
            return HTTPStatus.NOT_FOUND, {"error": says}


def _logged_in(headers: list[str], expected: str) -> bool:
    fields = (header.partition(":") for header in headers)
    sent = [value.strip() for name, _, value in fields if name.lower() == "authorization"]
    return len(sent) == 1 and hmac.compare_digest(sent[0].encode(), expected.encode())


class _OneOfEach(yaml.SafeLoader):
    """YAML in which a key given twice is an error, not the last one given."""

    @override
    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> dict[Hashable, object]:
        keys = [key.value for key, _ in node.value]
        for key in keys:
            if keys.count(key) > 1:
                raise ValueError(f"{key} is given twice")
        return super().construct_mapping(node, deep)


async def _run(relay: AlarmRelay) -> None:
    stop = asyncio.Event()
    for number in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(number, stop.set)
    async with (
        follow_phoebus_alarm_tree(relay.alarm_server) as tree,
        serve_alarm_tree(tree, host=relay.host, port=relay.port, auth=relay.auth),
    ):
        sys.stderr.write(f"alarm relay: {relay.alarm_server.tree} on {relay.host}:{relay.port}\n")
        await stop.wait()


def main(arguments: list[str]) -> None:
    """Run the relay the one file in *arguments* states, until it is told to stop."""
    if len(arguments) != 1:
        sys.exit("usage: python -m osprey_connectors.v2.alarm_relay <settings.yml>")
    try:
        with Path(arguments[0]).open("rb") as file:
            relay = AlarmRelay.model_validate(yaml.load(file, _OneOfEach))
        asyncio.run(_run(relay))
    except (ImportError, OSError, ValueError, yaml.YAMLError) as e:
        sys.exit(f"alarm relay: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
