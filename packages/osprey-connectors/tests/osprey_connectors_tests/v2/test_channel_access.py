"""``osprey_connectors.v2.channel_access``, against a real EPICS soft IOC.

A process has one Channel Access network for good, so everything here runs in a child
process: the soft IOC with it, and each test's ``here(...)`` is a coroutine it runs.
"""

from __future__ import annotations

import asyncio
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from multiprocessing import get_context

import aioca
import pytest
from aioca import _catools
from pydantic import ValidationError

from osprey_connectors.v2.channel_access import ChannelAccess, _reading
from osprey_connectors.v2.channels import Details, Range, Update
from osprey_connectors.v2.epics import EpicsNetwork
from osprey_connectors.v2.service import Unavailable
from osprey_connectors_tests._soft_ioc import (
    RecordSpec,
    SoftIOC,
    ai_record,
    enum_record,
    render_db,
)

LOST = Unavailable(reason="the connection was lost")

#: LOCKED can be read while KEY is 1, and FIXED can be read only.
ACCESS = """
ASG(DEFAULT) { RULE(1, READ) RULE(1, WRITE) }
ASG(FIXED) { RULE(1, READ) }
ASG(LOCKED) { INPA(KEY) RULE(1, READ) { CALC("A=1") } }
"""


def _wave(name: str, of: str, length: int, holds: str = "") -> RecordSpec:
    fields = {"FTVL": of, "NELM": str(length)}
    return RecordSpec(
        name, "waveform", {**fields, "INP": holds, "PINI": "YES"} if holds else fields
    )


#: A record before and after its server restarts.
TURNED = (_wave("TURNED", "LONG", 1, "[1]"), _wave("TURNED", "DOUBLE", 3, "[1.5, 2.5]"))

RECORDS = [
    TURNED[0],
    ai_record("AI", 4.5, limits=(-10, 10), warning=(-5, 5), alarm=(-9, 9)),
    enum_record("STATE", ["Off", "On", "Fault"], 1),
    RecordSpec("LONG", "longin", {"VAL": "7", "PINI": "YES"}),
    RecordSpec("TEXT", "stringin", {"VAL": "hello", "PINI": "YES"}),
    RecordSpec("NEVER", "ai", {}),
    RecordSpec("DEGREES", "ai", {"EGU": "°C"}),
    _wave("PAIR", "DOUBLE", 5, "[1.5, 2.5]"),
    _wave("WORDS", "STRING", 3, r"[\"a\", \"bc\"]"),
    _wave("EMPTY", "DOUBLE", 5),
    _wave("EMPTY1", "LONG", 1),
    *(ai_record(f"WATCHED{i}", 1.0, warning=(-5, 5)) for i in range(4)),
    ai_record("KEY", 1.0),
    RecordSpec("LOCKED", "ao", {"VAL": "3", "PINI": "YES", "ASG": "LOCKED"}),
    RecordSpec(
        "FIXED",
        "ao",
        {"VAL": "3", "PINI": "YES", "ASG": "FIXED"}
        | {"LOPR": "-9", "HOPR": "9", "DRVL": "-5", "DRVH": "5"},
    ),
]


# --- in the child -------------------------------------------------------------------

_ioc: SoftIOC
_channels: ChannelAccess


def _begin(tcp: bool) -> None:
    global _ioc, _channels
    _ioc = SoftIOC(RECORDS, access=ACCESS).start()
    _channels = ChannelAccess(EpicsNetwork(addresses=(_ioc.ca_address,), tcp=tcp))


def _run(work: Callable[..., object], *args: object) -> object:
    return asyncio.run(asyncio.wait_for(work(*args), 50))


def _end() -> None:
    _ioc.stop()


async def _read(channel: str, deadline: float = 10.0) -> object:
    return await _channels.read(channel, deadline=deadline)


async def _describe(channel: str, deadline: float = 10.0) -> object:
    return await _channels.describe(channel, deadline=deadline)


# --- in the test --------------------------------------------------------------------


@pytest.fixture(scope="module")
def here() -> Iterator[Callable[..., object]]:
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as child:
        child.submit(_begin, False).result(60)
        yield lambda work, *args: child.submit(_run, work, *args).result(60)
        child.submit(_end).result(30)


@pytest.mark.parametrize(
    ("channel", "value"),
    [
        ("AI", 4.5),
        ("LONG", 7),
        ("TEXT", "hello"),
        ("STATE", 1),
        ("AI.EGU", "mm"),
        ("AI.NAME$", "AI"),
    ],
)
def test_a_reading_is_what_the_channel_says(here, channel, value):
    reading = here(_read, channel)
    assert reading.value == value
    assert type(reading.value) is type(value)
    assert (reading.severity, reading.alarm) == (0, "NO_ALARM")
    assert abs(datetime.now(UTC) - reading.at) < timedelta(minutes=5)


def test_a_time_is_kept_to_the_microsecond_and_a_new_alarm_by_its_number():
    class Said(float):
        raw_stamp = (1, 2_500)
        severity = 1
        status = 22

    reading = _reading(Said(1.5))
    assert reading.at == datetime(1970, 1, 1, 0, 0, 1, 2, tzinfo=UTC)
    assert reading.alarm == "22"
    assert type(reading.value) is float


@pytest.mark.parametrize(
    ("channel", "value", "kind"),
    [("PAIR", [1.5, 2.5], "f"), ("WORDS", ["a", "bc"], "U"), ("EMPTY", [], "f")],
)
def test_an_array_has_its_present_length(here, channel, value, kind):
    reading = here(_read, channel)
    assert reading.value.tolist() == value
    assert reading.value.dtype.kind == kind


def test_a_channel_that_never_got_a_value_says_so(here):
    for channel in ("NEVER", "EMPTY1"):
        reading = here(_read, channel)
        assert (reading.value, reading.severity, reading.alarm) == (0, 3, "UDF")
        assert reading.at == datetime(1990, 1, 1, tzinfo=UTC)


def test_details_are_what_the_server_states(here):
    assert here(_describe, "AI") == Details(
        units="mm",
        precision=3,
        states=None,
        display=Range(low=-10.0, high=10.0),
        control=Range(low=-10.0, high=10.0),
        warning=Range(low=-5.0, high=5.0),
        alarm=Range(low=-9.0, high=9.0),
        writable=True,
    )
    long = here(_describe, "LONG")
    assert (long.units, long.precision, long.alarm) == ("", None, Range(low=0, high=0))
    never = here(_describe, "NEVER")
    assert never.display == Range(low=0.0, high=0.0)
    assert math.isnan(never.alarm.low)
    assert here(_describe, "DEGREES").units == "°C"


def test_details_have_none_for_what_a_type_does_not_have(here):
    nothing = dict.fromkeys(
        ("units", "precision", "states", "display", "control", "warning", "alarm")
    )
    assert here(_describe, "TEXT") == Details(**nothing, writable=True)
    states = {**nothing, "states": ("Off", "On", "Fault")}
    assert here(_describe, "STATE") == Details(**states, writable=True)


def test_writable_is_what_the_server_allows(here):
    fixed = here(_describe, "FIXED")
    assert fixed.writable is False
    assert (fixed.display, fixed.control) == (Range(low=-9, high=9), Range(low=-5, high=5))
    assert here(_read, "FIXED").value == 3.0


async def _changed_units() -> list[object]:
    before = await _describe("WATCHED0")
    _ioc.shell("dbpf WATCHED0.EGU volt")
    while (await _read("WATCHED0.EGU")).value != "volt":
        await asyncio.sleep(0.02)
    return [before.units, (await _describe("WATCHED0")).units]


def test_details_are_fresh(here):
    assert here(_changed_units) == ["mm", "volt"]


def test_a_channel_nobody_serves_is_no_answer(here):
    missing = Unavailable(reason="no server has it within 0.3 s")
    assert here(_read, "NOBODY", 0.3) == missing
    assert here(_describe, "NOBODY", 0.3) == missing


async def _slow() -> object:
    await _read("AI")
    _channels._client.loop().call_soon_threadsafe(time.sleep, 0.5)
    return await _read("AI", 0.1)


async def _stuck_server() -> object:
    await _read("AI")
    _ioc._proc.send_signal(signal.SIGSTOP)
    os.waitpid(_ioc.pid, os.WUNTRACED)  # until it has stopped
    try:
        return await _read("AI", 0.3)
    finally:
        _ioc._proc.send_signal(signal.SIGCONT)


def test_a_deadline_holds_whatever_is_slow(here):
    assert isinstance(here(_slow), Unavailable)
    assert here(_stuck_server) == Unavailable(reason="no answer within 0.3 s")


async def _left_over() -> tuple[int, int]:
    loop = _channels._client.loop()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(_read("NOBODY"), 0.1)
    async with _channels.watch("NOBODY"):
        await asyncio.sleep(0.1)
    async with _channels.watch("AI") as updates:
        await anext(updates)
    await asyncio.sleep(0.2)
    tasks = len(asyncio.all_tasks(loop))

    async def subscriptions() -> int:
        return sum(channel.subscriber_count for channel in aioca.get_channel_infos())

    return tasks, await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(subscriptions(), loop))


def test_nothing_is_left_running(here):
    assert here(_left_over) == (0, 0)


async def _refused(channel: str) -> list[str]:
    said = []
    for ask in (_read, _describe):
        try:
            await ask(channel)
        except ValueError as e:
            said.append(str(e))
    try:
        async with _channels.watch(channel):
            pass
    except ValueError as e:
        said.append(str(e))
    return said


@pytest.mark.parametrize("channel", ["", "AI\0X"])
def test_what_is_no_name_is_refused(here, channel):
    assert here(_refused, channel) == [f"{channel!r} is not a channel's name"] * 3


# --- watching -----------------------------------------------------------------------


def _said(update: Update) -> tuple[object, int]:
    now = update.now
    return (now if isinstance(now, Unavailable) else now.value, update.skipped)


async def _first(updates: AsyncIterator[Update], channel: str) -> Update:
    """The first update, once the server follows the channel too.

    An EPICS server sends a new watch the present value and only then starts to follow
    the channel, so it never tells a change made in between. It answers a connection's
    requests in turn: once it answers a read, it follows.
    """
    first = await anext(updates)
    await _read(channel)
    return first


async def _follow() -> list[object]:
    async with _channels.watch("WATCHED1") as updates:
        first = await _first(updates, "WATCHED1")
        _ioc.shell("dbpf WATCHED1 7")
        second = await anext(updates)
        _ioc.shell("dbpf WATCHED1.HIGH 8")
        third = await anext(updates)
        return [(*_said(each), each.now.alarm) for each in (first, second, third)]


def test_a_watch_tells_the_present_value_then_each_change_of_value_or_alarm(here):
    assert here(_follow) == [(1.0, 0, "NO_ALARM"), (7.0, 0, "HIGH"), (7.0, 0, "NO_ALARM")]


async def _fall_behind() -> list[object]:
    async with _channels.watch("WATCHED2") as updates:
        said = [_said(await _first(updates, "WATCHED2"))]
        for value in (2, 3, 4):
            _ioc.shell(f"dbpf WATCHED2 {value}")
        while updates._reading is None or updates._reading.value != 4:
            await asyncio.sleep(0.02)
        said.append(_said(await anext(updates)))
        _ioc.shell("dbpf WATCHED2 5")
        return [*said, _said(await anext(updates))]


def test_a_slow_reader_gets_the_newest_and_how_many_it_skipped(here):
    assert here(_fall_behind) == [(1.0, 0), (4.0, 2), (5.0, 0)]


async def _lose() -> list[object]:
    async with _channels.watch("TURNED") as updates:
        said = [_said(await _first(updates, "TURNED"))]
        _ioc.shell("dbpf TURNED 2")
        while updates._reading is None:
            await asyncio.sleep(0.02)
        before, after = (render_db([record]) for record in TURNED)
        _ioc.db_text = _ioc.db_text.replace(before, after)
        await asyncio.to_thread(_ioc.restart)
        while updates._loss is None or updates._reading is None:
            await asyncio.sleep(0.02)
        lost, back = await anext(updates), await anext(updates)
        return [*said, _said(lost), back.now.value.tolist(), back.skipped]


def test_a_lost_connection_is_told_and_what_comes_back_is_whole(here):
    assert here(_lose) == [(1, 0), (LOST, 1), [1.5, 2.5], 0]


async def _lose_late() -> list[object]:
    """The loss is told after the first value of the next connection."""
    async with _channels.watch("WATCHED3") as updates:
        said = [_said(await anext(updates))]

        def lose() -> None:
            (subscription,) = _catools.get_channel("WATCHED3")._Channel__subscriptions
            subscription._on_connect(False)

        _channels._client.loop().call_soon_threadsafe(lose)
        return [*said, _said(await anext(updates)), _said(await anext(updates))]


def test_a_loss_told_late_is_followed_by_the_present_value(here):
    assert here(_lose_late) == [(1.0, 0), (LOST, 0), (1.0, 0)]


async def _leave() -> bool:
    """A value comes when the watcher has left and its loop is closed."""

    async def watch() -> object:
        async with _channels.watch("AI") as updates:
            return updates, (await anext(updates)).now

    updates, reading = await asyncio.to_thread(asyncio.run, watch())
    updates.put(reading)
    return updates._reading is None


def test_a_value_after_the_watch_is_dropped(here):
    assert here(_leave) is True


async def _too_long() -> list[object]:
    name = "X" * 100_000
    async with _channels.watch(name) as updates:
        return [await _read(name), *[update.now async for update in updates]]


def test_a_name_libca_refuses_is_no_answer(here):
    read, watched = here(_too_long)
    assert isinstance(read, Unavailable)
    assert watched == read


async def _lock_out() -> list[object]:
    async with _channels.watch("LOCKED") as updates:
        said = [_said(await anext(updates))]
        _ioc.shell("dbpf KEY 0")
        said += [_said(update) async for update in updates]
    said += [await _read("LOCKED"), await _describe("LOCKED")]
    _ioc.shell("dbpf KEY 1")
    while isinstance(again := await _read("LOCKED"), Unavailable):
        await asyncio.sleep(0.02)
    return [*said, again.value]


def test_a_watch_the_server_ends_says_why(here):
    first, ended, read, described, again = here(_lock_out)
    assert first == (3.0, 0)
    assert ended == (Unavailable(reason="Read access denied"), 0)
    assert "Read access denied" in read.reason
    assert "Read access denied" in described.reason
    assert again == 3.0


# --- one network in a process -------------------------------------------------------


async def _others() -> list[str]:
    said = []
    same = ChannelAccess(_channels._client.network)
    said.append(str(same._client is _channels._client))
    for network in (
        EpicsNetwork(addresses=("elsewhere",)),
        _channels._client.network.model_copy(update={"tcp": True}),
    ):
        try:
            ChannelAccess(network)
        except RuntimeError as e:
            said.append(str(e))
    client = _channels._client
    client._pid += 1
    try:
        await _read("AI")
    except RuntimeError as e:
        said.append(str(e))
    finally:
        client._pid -= 1
    return said


def test_a_process_has_one_network_and_a_fork_has_none(here):
    same, elsewhere, tcp, forked = here(_others)
    assert same == "True"
    assert "elsewhere" in elsewhere
    assert "use another process" in elsewhere
    assert "use another process" in tcp
    assert "forked process" in forked


def _python(program: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=60, check=False
    )


def test_a_process_that_uses_channel_access_already_is_refused():
    done = _python(
        "import asyncio, os\n"
        "os.environ.update(EPICS_CA_AUTO_ADDR_LIST='NO', EPICS_CA_ADDR_LIST='127.0.0.1')\n"
        "import aioca\n"
        "asyncio.run(aioca.connect('X', wait=False))\n"
        "from osprey_connectors.v2.channel_access import ChannelAccess\n"
        "from osprey_connectors.v2.epics import EpicsNetwork\n"
        "ChannelAccess(EpicsNetwork(addresses=('127.0.0.1',)))\n"
    )
    assert "something else in this process already uses Channel Access" in done.stderr


def test_a_process_over_tcp_reads_and_ends_at_once():
    with SoftIOC([ai_record("AI", 4.5)]) as ioc:
        done = _python(
            "import asyncio, os\n"
            "os.environ.update(EPICS_CA_ADDR_LIST='127.0.0.1', EPICS_CA_SERVER_PORT='1')\n"
            "from osprey_connectors.v2.channel_access import ChannelAccess\n"
            "from osprey_connectors.v2.epics import EpicsNetwork\n"
            # The second name server is an address that never answers.
            f"network = EpicsNetwork(addresses=('{ioc.ca_address}', '192.0.2.1'), tcp=True)\n"
            "async def go():\n"
            "    ca = ChannelAccess(network)\n"
            "    print((await ca.read('AI', deadline=20)).value)\n"
            "    await ca.watch('AI').__aenter__()\n"
            "    print([os.environ.get('EPICS_CA_' + name) for name in (\n"
            "        'AUTO_ADDR_LIST', 'ADDR_LIST', 'SERVER_PORT')])\n"
            "    return ca._client._thread\n"
            "thread = asyncio.run(go())\n"
            "import atexit, time; began = time.monotonic()\n"
            "atexit._run_exitfuncs(); print(time.monotonic() - began < 5)\n"
            "print(thread.is_alive())\n"
        )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["4.5", "['NO', '', None]", "True", "False"]


@pytest.mark.parametrize(
    "addresses",
    [(), ("",), ("a b",), ("a:",), ("a:0",), ("a:65536",), ("a:b",), ("a:1:2",), "a"],
)
def test_an_address_is_a_host_with_a_port_or_none(addresses):
    with pytest.raises(ValidationError):
        EpicsNetwork(addresses=addresses)
    assert EpicsNetwork(addresses=("gateway", "10.0.0.1:5066")).tcp is False
