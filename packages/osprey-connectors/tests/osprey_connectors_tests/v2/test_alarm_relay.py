"""``osprey_connectors.v2.alarm_relay``: the relay and its reader, over a real connection."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from osprey_connectors.v2 import alarm_relay
from osprey_connectors.v2.alarm_log import AlarmConfig, AlarmDetail
from osprey_connectors.v2.alarm_relay import AlarmRelay, RelayedAlarmTree, serve_alarm_tree
from osprey_connectors.v2.alarm_tree import Alarm, AlarmState, AlarmTree
from osprey_connectors.v2.http import HttpService, TokenLogin
from osprey_connectors.v2.service import Unavailable
from osprey_connectors_tests._harness._ports import reserved_port

AT = datetime(2026, 12, 23, 19, 22, 24, 199000, tzinfo=UTC)
STATE = AlarmState(
    at=AT,
    severity="MAJOR",
    message="HIHI",
    acknowledged=True,
    current_severity="OK",
    current_message="None",
)
CONFIG = AlarmConfig(
    at=AT,
    user="root",
    path="/Demo/RF/A",
    description="Forward power é",
    enabled=False,
    disabled_until="2026-12-24T08:00:00",
    latching=True,
    guidance=[AlarmDetail(title="Do", details="Check it")],
    displays=[AlarmDetail(title="Panel", details="rf.bob")],
)
BARE = AlarmConfig(at=AT, path="/Demo/B", description="", enabled=True, latching=False)
ALARMS = (
    Alarm(path="/Demo/B", config=BARE, state=None),
    Alarm(path="/Demo/C", config=Unavailable(reason="malformed message"), state=STATE),
    Alarm(path="/Demo/RF/A", config=CONFIG, state=Unavailable(reason="malformed message")),
)
#: More than a connection holds, so the relay waits for its client to take it.
MANY = tuple(
    Alarm(path=f"/Demo/{n}", config=Unavailable(reason="x" * 1000), state=None)
    for n in range(20_000)
)
SILENT = Unavailable(reason="no message from the alarm server yet")
TOKEN = TokenLogin(token_env="RELAY_TOKEN")
SETTINGS = """\
alarm_server: {brokers: ["127.0.0.1:1"], tree: Demo, tls: false}
host: 127.0.0.1
port: 8082
auth: null
"""


class Tree(AlarmTree):
    """Answers the same to every question, and records what it was asked."""

    def __init__(self, answer: tuple[Alarm, ...] | Unavailable = ALARMS) -> None:
        self.answer = answer
        self.asked: list[tuple[str | None, float]] = []

    async def alarms(self, *, deadline: float) -> tuple[Alarm, ...] | Unavailable:
        self.asked.append((None, deadline))
        return self.answer

    async def alarms_of(self, channel: str, *, deadline: float) -> tuple[Alarm, ...] | Unavailable:
        self.asked.append((channel, deadline))
        return self.answer

    async def probe(self, deadline: float) -> str | Unavailable:
        self.asked.append(("probe", deadline))
        return self.answer if isinstance(self.answer, Unavailable) else "spoke"


@asynccontextmanager
async def _served(tree: AlarmTree, auth: TokenLogin | None = None) -> AsyncIterator[int]:
    """The port *tree* is served on. The relay may not fail at a request, whatever it was."""
    failures: list[dict[str, object]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, failure: failures.append(failure))
    async with serve_alarm_tree(tree, host="127.0.0.1", port=0, auth=auth) as server:
        yield server.sockets[0].getsockname()[1]
        await asyncio.sleep(0.01)
    assert failures == []


def _reader(port: int, **settings: object) -> RelayedAlarmTree:
    url = f"http://127.0.0.1:{port}"
    return RelayedAlarmTree(HttpService.model_validate({"url": url, **settings}))


async def _send(port: int, request: bytes) -> bytes:
    """What the relay sends back, up to its closing the connection."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request)
    async with asyncio.timeout(5):
        reply = await reader.read()
    writer.close()
    return reply


def _status(reply: bytes) -> int:
    return int(reply.split(b" ")[1])


# --- the same tree, one hop later ---------------------------------------------------


@pytest.mark.parametrize(
    "answer", [ALARMS, (), SILENT, MANY], ids=["some", "none", "silent", "many"]
)
async def test_the_reader_gets_what_the_relays_tree_answers(answer):
    tree = Tree(answer)
    async with _served(tree) as port:
        assert await _reader(port).alarms(deadline=5.0) == answer
        assert await _reader(port).alarms_of("A", deadline=5.0) == answer
    assert tree.asked == [(None, 0), ("A", 0)]


@pytest.mark.parametrize("channel", ["SR:PV", "sim://sine(-10,10,0.5)", "a b+c&channel=d#é%41", ""])
async def test_a_channel_arrives_as_named(channel):
    tree = Tree()
    async with _served(tree) as port:
        await _reader(port).alarms_of(channel, deadline=5.0)
    assert tree.asked == [(channel, 0)]


@pytest.mark.parametrize(("answer", "said"), [(ALARMS, "spoke"), (SILENT, SILENT)])
async def test_the_probe_is_the_relays_own(answer, said):
    tree = Tree(answer)
    async with _served(tree) as port:
        assert await _reader(port).probe(5.0) == said
    assert tree.asked == [("probe", 0)]


async def test_a_relay_that_is_gone_is_no_answer():
    async with _served(Tree()) as port:
        pass
    for answer in (
        await _reader(port).alarms(deadline=5.0),
        await _reader(port).alarms_of("A", deadline=5.0),
        await _reader(port).probe(5.0),
    ):
        assert isinstance(answer, Unavailable)
        assert "could not reach" in answer.reason


# --- a relay of another release -----------------------------------------------------


def _wire() -> dict:
    alarm = Alarm(path="/Demo/RF/A", config=CONFIG, state=STATE)
    return {"alarms": [alarm.model_dump(mode="json")]}


async def test_the_records_cross_as_they_are(web):
    web.answer(_wire())
    alarms = await RelayedAlarmTree(HttpService(url=web.url)).alarms(deadline=5.0)
    assert alarms == (Alarm(path="/Demo/RF/A", config=CONFIG, state=STATE),)


@pytest.mark.parametrize(
    ("part", "field"),
    [
        *((None, name) for name in Alarm.model_fields),
        *(("config", name) for name in AlarmConfig.model_fields),
        *(("state", name) for name in AlarmState.model_fields),
    ],
)
async def test_a_field_the_relay_does_not_state_is_no_answer(web, part, field):
    reply = _wire()
    alarm = reply["alarms"][0]
    del (alarm if part is None else alarm[part])[field]
    web.answer(reply)
    answer = await RelayedAlarmTree(HttpService(url=web.url)).alarms(deadline=5.0)
    assert isinstance(answer, Unavailable)
    assert "malformed response" in answer.reason


@pytest.mark.parametrize("part", [None, "config", "state"])
async def test_a_field_this_release_does_not_know_is_no_answer(web, part):
    reply = _wire()
    alarm = reply["alarms"][0]
    (alarm if part is None else alarm[part])["latched"] = True
    web.answer(reply)
    answer = await RelayedAlarmTree(HttpService(url=web.url)).alarms(deadline=5.0)
    assert isinstance(answer, Unavailable)
    assert "malformed response" in answer.reason


async def test_another_service_at_the_url_is_no_answer(web):
    relay = RelayedAlarmTree(HttpService(url=web.url))
    assert isinstance(await relay.alarms(deadline=5.0), Unavailable)
    assert isinstance(await relay.alarms_of("A", deadline=5.0), Unavailable)
    assert isinstance(await relay.probe(5.0), Unavailable)


# --- who may read, and what is answered ---------------------------------------------


async def test_a_token_opens_the_relay(monkeypatch):
    monkeypatch.setenv("RELAY_TOKEN", "hunter2")
    async with _served(Tree(), TOKEN) as port:
        assert await _reader(port, auth=TOKEN).alarms(deadline=5.0) == ALARMS


@pytest.mark.parametrize(
    "header",
    [
        b"",
        b"Authorization: Bearer hunter3\r\n",
        b"Authorization: hunter2\r\n",
        b"Authorization: Basic aHVudGVyMg==\r\n",
        b"Authorization: Bearer hunter2\xe9\r\n",
        b"Authorization: Bearer hunter3\r\nAuthorization: Bearer hunter2\r\n",
        b"Authorization: Bearer hunter2\r\nAuthorization: Bearer hunter3\r\n",
        b"X-Authorization: Bearer hunter2\r\n",
    ],
)
@pytest.mark.parametrize("path", [b"/", b"/alarms", b"/alarms?channel=A", b"/other"])
async def test_without_the_token_nothing_is_told(monkeypatch, path, header):
    monkeypatch.setenv("RELAY_TOKEN", "hunter2")
    tree = Tree()
    async with _served(tree, TOKEN) as port:
        reply = await _send(port, b"GET " + path + b" HTTP/1.1\r\n" + header + b"\r\n")
    assert _status(reply) == 401
    assert b"hunter2" not in reply
    assert tree.asked == []


async def test_a_token_that_is_not_set_stops_the_relay(monkeypatch):
    monkeypatch.delenv("RELAY_TOKEN", raising=False)
    with pytest.raises(ValueError, match="RELAY_TOKEN is not set"):
        async with _served(Tree(), TOKEN):
            pass


@pytest.mark.parametrize(
    ("request_line", "status"),
    [
        (b"POST /alarms HTTP/1.1", 405),
        (b"DELETE / HTTP/1.1", 405),
        (b"GET /other HTTP/1.1", 404),
        (b"GET /?channel=A HTTP/1.1", 404),
        (b"GET /alarms?chanel=A HTTP/1.1", 404),
        (b"GET /alarms?channel=A&channel=B HTTP/1.1", 404),
        (b"GET /alarms?channel=A&page=2 HTTP/1.1", 404),
        (b"GET /alarms?channel=%ff HTTP/1.1", 400),
        (b"GET http://[ HTTP/1.1", 400),
        (b"hello", 400),
    ],
)
async def test_any_other_request_is_refused(request_line, status):
    tree = Tree()
    async with _served(tree) as port:
        assert _status(await _send(port, request_line + b"\r\n\r\n")) == status
    assert tree.asked == []


async def test_a_client_that_never_finishes_is_dropped(monkeypatch):
    monkeypatch.setattr(alarm_relay, "_EXCHANGE", 0.05)
    async with _served(Tree()) as port:
        assert await _send(port, b"GET /alarms HTTP/1.1\r\n") == b""


async def test_a_client_that_does_not_take_its_reply_is_dropped(monkeypatch):
    monkeypatch.setattr(alarm_relay, "_EXCHANGE", 0.3)
    async with _served(Tree(MANY)) as port:
        reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=1024)
        writer.write(b"GET /alarms HTTP/1.1\r\n\r\n")
        head = await reader.readuntil(b"\r\n\r\n")
        size = int(head.partition(b"Content-Length: ")[2].split(b"\r\n")[0])
        await asyncio.sleep(1.0)
        taken = 0
        async with asyncio.timeout(5):
            with suppress(ConnectionError):
                while part := await reader.read(65536):
                    taken += len(part)
        writer.transport.abort()
    assert taken < size


async def test_a_reply_taken_in_time_is_over(monkeypatch):
    monkeypatch.setattr(alarm_relay, "_EXCHANGE", 1.0)
    async with _served(Tree(MANY)) as port:
        assert _status(await _send(port, b"GET /alarms HTTP/1.1\r\n\r\n")) == 200
        await asyncio.sleep(1.1)


async def test_a_client_that_leaves_early_is_let_go():
    async with _served(Tree(MANY)) as port:
        _, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET /alarms HTTP/1.1\r\n\r\n")
        await writer.drain()
        writer.transport.abort()
        await asyncio.sleep(0.3)


async def test_a_head_without_an_end_is_not_kept():
    async with _served(Tree()) as port:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET /alarms HTTP/1.1\r\nX: " + b"a" * 200_000)
        async with asyncio.timeout(5):
            try:
                reply = await reader.read()
            except ConnectionError:
                reply = b""
        writer.close()
    assert reply == b"" or _status(reply) == 400


# --- the settings file --------------------------------------------------------------


def _main(tmp_path, settings: str) -> None:
    file = tmp_path / "relay.yml"
    file.write_text(settings)
    alarm_relay.main([str(file)])


@pytest.mark.parametrize(
    ("settings", "why"),
    [
        (SETTINGS.replace("auth: null\n", ""), "auth"),
        (SETTINGS.replace("auth: null", "auth: hunter2"), "auth"),
        (SETTINGS.replace("tls: false", ""), "tls"),
        (SETTINGS.replace("8082", "0"), "port"),
        (SETTINGS.replace("127.0.0.1\n", "''\n"), "host"),
        (SETTINGS + "hots: 0.0.0.0\n", "hots"),
        (SETTINGS + "auth: {token_env: RELAY_TOKEN}\n", "auth is given twice"),
        (SETTINGS.replace("tls: false", "tls: true, tls: false"), "tls is given twice"),
        ("", "AlarmRelay"),
        ("a: [", "relay"),
    ],
)
def test_settings_that_do_not_state_a_relay_are_refused(tmp_path, monkeypatch, settings, why):
    monkeypatch.setattr(alarm_relay, "_run", None)
    with pytest.raises(SystemExit, match=why) as refused:
        _main(tmp_path, settings)
    assert "hunter2" not in str(refused.value)


@pytest.mark.parametrize("arguments", [[], ["a.yml", "b.yml"]])
def test_the_relay_takes_one_file(arguments):
    with pytest.raises(SystemExit, match="usage"):
        alarm_relay.main(arguments)


def test_a_file_that_is_not_there_is_named(tmp_path):
    with pytest.raises(SystemExit, match="absent.yml"):
        alarm_relay.main([str(tmp_path / "absent.yml")])


@pytest.mark.parametrize(
    ("settings", "why"),
    [
        (SETTINGS, "aiokafka"),
        (SETTINGS.replace("null", "{token_env: RELAY_TOKEN}"), "RELAY_TOKEN is not set"),
    ],
)
def test_a_relay_that_cannot_start_says_why(tmp_path, monkeypatch, settings, why):
    missing = None if why == "aiokafka" else SimpleNamespace(AIOKafkaConsumer=None)
    monkeypatch.setitem(sys.modules, "aiokafka", missing)
    monkeypatch.delenv("RELAY_TOKEN", raising=False)
    # Signals are the program's; the test process keeps its own.
    monkeypatch.setattr(asyncio.SelectorEventLoop, "add_signal_handler", lambda *_: None)
    with pytest.raises(SystemExit, match=why):
        _main(tmp_path, settings)


def test_the_file_states_every_setting():
    given = {"alarm_server": {"brokers": ["k:1"], "tree": "Demo", "tls": False}, "host": "h"}
    with pytest.raises(ValidationError):
        AlarmRelay.model_validate({**given, "port": 1})
    assert AlarmRelay.model_validate({**given, "port": 1, "auth": None}).auth is None


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
async def test_the_program_serves_until_it_is_told_to_stop(tmp_path, number):
    pytest.importorskip("aiokafka")
    with reserved_port() as port:
        file = tmp_path / "relay.yml"
        file.write_text(SETTINGS.replace("8082", str(port)))
        program = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "osprey_connectors.v2.alarm_relay",
            str(file),
            stderr=asyncio.subprocess.PIPE,
            env=dict(os.environ),
        )
        assert program.stderr is not None
        try:
            async with asyncio.timeout(30):
                # The Kafka client may say first that nothing listens at the broker's address.
                started = f"alarm relay: Demo on 127.0.0.1:{port}\n".encode()
                while (line := await program.stderr.readline()) != started:
                    assert line, "the relay ended"
                reply = json.loads(
                    (await _send(port, b"GET / HTTP/1.1\r\n\r\n")).split(b"\r\n\r\n")[1]
                )
                assert list(reply["probe"]) == ["reason"]
                program.send_signal(number)
                _, errors = await program.communicate()
        finally:
            if program.returncode is None:
                program.kill()
        assert program.returncode == 0
        assert b"Traceback" not in errors
