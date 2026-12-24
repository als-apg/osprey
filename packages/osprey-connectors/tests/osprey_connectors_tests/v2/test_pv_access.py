"""``osprey_connectors.v2.pv_access``, against a real EPICS soft IOC and a p4p server.

The p4p server serves what no soft IOC does: images, tables, and values without a time
or an alarm.
"""

from __future__ import annotations

import asyncio
import math
import os
import signal
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from p4p import Type, Value
from p4p.client.raw import Finished
from p4p.nt import NTNDArray, NTScalar, NTTable
from p4p.server import Server, StaticProvider
from p4p.server.thread import SharedPV

from osprey_connectors.v2.channels import Details, Range, Update
from osprey_connectors.v2.epics import EpicsNetwork
from osprey_connectors.v2.pv_access import PvAccess
from osprey_connectors.v2.service import Unavailable
from osprey_connectors_tests._soft_ioc import RecordSpec, SoftIOC, ai_record, enum_record

LOST = Unavailable(reason="the connection was lost")

RECORDS = [
    ai_record("AI", 4.5, limits=(-10, 10), warning=(-5, 5), alarm=(-9, 9)),
    ai_record("WATCHED", 1.0, warning=(-5, 5)),
    enum_record("STATE", ["Off", "On", "Fault"], 1),
    RecordSpec("LONG", "int64in", {"VAL": "9007199254740993", "PINI": "YES"}),
    RecordSpec("TEXT", "stringin", {"VAL": "hello", "PINI": "YES"}),
    RecordSpec("NEVER", "ai", {}),
    RecordSpec("DRIVEN", "ao", {"LOPR": "-9", "HOPR": "9", "DRVL": "-5", "DRVH": "5", "EGU": "°C"}),
    RecordSpec(
        "PAIR", "waveform", {"FTVL": "DOUBLE", "NELM": "5", "INP": "[1.5, 2.5]", "PINI": "YES"}
    ),
    RecordSpec(
        "WORDS",
        "waveform",
        {"FTVL": "STRING", "NELM": "3", "INP": r"[\"a\", \"bc\"]", "PINI": "YES"},
    ),
    RecordSpec("EMPTY", "waveform", {"FTVL": "DOUBLE", "NELM": "5"}),
]


@pytest.fixture(scope="module")
def ioc() -> Iterator[SoftIOC]:
    with SoftIOC(RECORDS) as running:
        yield running


@pytest.fixture(scope="module")
def channels(ioc: SoftIOC) -> PvAccess:
    return PvAccess(EpicsNetwork(addresses=(f"{ioc.host}:{ioc.ports.pva_broadcast}",)))


def _image(**more: object) -> Value:
    image = NTNDArray().wrap(np.arange(6, dtype=np.uint16).reshape(2, 3))
    for path, value in more.items():
        image[path.replace("__", ".")] = value
    return image


COUNT = NTScalar("i")

SERVED = {
    "BARE": Value(Type([("value", "i")]), {"value": 5}),
    "FLAG": NTScalar("?").wrap(True),
    "UNSIGNED": NTScalar("L").wrap(2**64 - 1),
    "IMAGE": _image(),
    "SQUEEZED": _image(codec__name="jpeg"),
    "TORN": _image(dimension=[{"size": 4}, {"size": 5}]),
    "TABLE": NTTable([("index", "i"), ("choices", "s")]).wrap([{"index": 1, "choices": "x"}]),
    "NOTHING": Value(Type([("other", "i")]), {"other": 5}),
    "FAR": NTScalar("d").wrap({"value": 1.0, "timeStamp.secondsPastEpoch": 2**60}),
    "HOT": NTScalar("d", display=True).wrap(
        {
            "value": 1.0,
            "alarm": {"severity": 2, "status": 3, "message": "too hot"},
            "timeStamp": {"secondsPastEpoch": 1, "nanoseconds": 2_500},
        }
    ),
}


@pytest.fixture(scope="module")
def served() -> Iterator[dict[str, SharedPV]]:
    served = {name: SharedPV(initial=value) for name, value in SERVED.items()}
    served["TURNED"] = SharedPV(initial=COUNT.wrap(1))
    served["BURST"] = SharedPV(initial=COUNT.wrap(0))
    provider = StaticProvider("served")
    for name, channel in served.items():
        provider.add(name, channel)
    conf = {
        "EPICS_PVAS_INTF_ADDR_LIST": "127.0.0.1",
        "EPICS_PVAS_SERVER_PORT": "0",
        "EPICS_PVAS_BROADCAST_PORT": "0",
        "EPICS_PVAS_AUTO_BEACON_ADDR_LIST": "NO",
    }
    with Server(providers=[provider], conf=conf) as server:
        served["port"] = server.conf()["EPICS_PVAS_SERVER_PORT"]
        yield served


@pytest.fixture(scope="module")
def others(served: dict[str, SharedPV]) -> PvAccess:
    """The p4p server's channels, found over TCP."""
    return PvAccess(EpicsNetwork(addresses=(f"127.0.0.1:{served['port']}",), tcp=True))


# --- reading ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("channel", "value"),
    [
        ("AI", 4.5),
        ("LONG", 2**53 + 1),
        ("TEXT", "hello"),
        ("STATE", 1),
        ("AI.EGU", "mm"),
    ],
)
async def test_a_reading_is_what_the_channel_says(channels, channel, value):
    reading = await channels.read(channel, deadline=10)
    assert reading.value == value
    assert type(reading.value) is type(value)
    assert (reading.severity, reading.alarm) == (0, "NO_ALARM")
    assert abs(datetime.now(UTC) - reading.at) < timedelta(minutes=5)


@pytest.mark.parametrize(
    ("channel", "value", "kind"),
    [("PAIR", [1.5, 2.5], "f"), ("WORDS", ["a", "bc"], "U"), ("EMPTY", [], "f")],
)
async def test_an_array_has_its_present_length(channels, channel, value, kind):
    reading = await channels.read(channel, deadline=10)
    assert reading.value.tolist() == value
    assert reading.value.dtype.kind == kind


async def test_a_channel_that_never_got_a_value_says_so(channels):
    reading = await channels.read("NEVER", deadline=10)
    assert (reading.value, reading.severity, reading.alarm) == (0, 3, "UDF")
    assert reading.at == datetime(1990, 1, 1, tzinfo=UTC)


async def test_a_time_an_alarm_and_a_value_are_the_servers_own(others):
    hot = await others.read("HOT", deadline=10)
    assert (hot.severity, hot.alarm) == (2, "too hot")
    assert hot.at == datetime(1970, 1, 1, 0, 0, 1, 2, tzinfo=UTC)
    flag = await others.read("FLAG", deadline=10)
    assert (flag.value, flag.at) == (True, datetime(1970, 1, 1, tzinfo=UTC))
    assert type(flag.value) is bool
    assert (await others.read("UNSIGNED", deadline=10)).value == 2**64 - 1


async def test_what_the_server_leaves_out_is_none(others):
    bare = await others.read("BARE", deadline=10)
    assert (bare.value, bare.at, bare.severity, bare.alarm) == (5, None, None, None)


async def test_an_image_has_its_rows_and_its_type(others):
    image = (await others.read("IMAGE", deadline=10)).value
    assert image.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert image.dtype == np.uint16


@pytest.mark.parametrize(
    ("channel", "why"),
    [
        ("SQUEEZED", "the image is compressed with jpeg"),
        ("TORN", "cannot reshape array of size 6"),
        ("TABLE", "NTTable:1.0 has no single value"),
        ("FAR", "what it says cannot be read"),
    ],
)
async def test_what_is_no_reading_is_no_answer(others, channel, why):
    said = await others.read(channel, deadline=10)
    assert isinstance(said, Unavailable)
    assert why in said.reason
    async with others.watch(channel) as updates:
        assert await asyncio.wait_for(anext(updates), 10) == Update(now=said, skipped=0)


async def test_what_the_server_refuses_is_no_answer_and_ends_a_watch(others):
    said = await others.read("NOTHING", deadline=10)
    assert said == Unavailable(reason="pvRequest must select at least one field")
    async with others.watch("NOTHING") as updates:
        assert [type(update.now) async for update in updates] == [Unavailable]


# --- describing ---------------------------------------------------------------------


async def test_details_are_what_the_server_states(channels):
    assert await channels.describe("AI", deadline=10) == Details(
        units="mm",
        precision=3,
        states=None,
        display=Range(low=-10.0, high=10.0),
        control=Range(low=-10.0, high=10.0),
        warning=Range(low=-5.0, high=5.0),
        alarm=Range(low=-9.0, high=9.0),
        writable=None,
    )
    driven = await channels.describe("DRIVEN", deadline=10)
    assert driven.units == "°C"
    assert (driven.display, driven.control) == (Range(low=-9, high=9), Range(low=-5, high=5))
    assert math.isnan(driven.alarm.low)


async def test_details_have_none_for_what_the_server_does_not_send(channels, others):
    nothing = dict.fromkeys(Details.model_fields)
    states = {**nothing, "states": ("Off", "On", "Fault")}
    assert await channels.describe("STATE", deadline=10) == Details(**states)
    for channel in ("BARE", "IMAGE", "TABLE"):
        assert await others.describe(channel, deadline=10) == Details(**nothing)


# --- no answer ----------------------------------------------------------------------


async def test_a_channel_nobody_serves_is_no_answer(channels):
    missing = Unavailable(reason="no answer within 0.3 s")
    assert await channels.read("NOBODY", deadline=0.3) == missing
    assert await channels.describe("NOBODY", deadline=0.3) == missing


async def test_a_deadline_holds_when_the_server_is_stuck(ioc, channels):
    await channels.read("AI", deadline=10)
    os.kill(ioc.pid, signal.SIGSTOP)
    os.waitpid(ioc.pid, os.WUNTRACED)  # until it has stopped
    try:
        stuck = await channels.read("AI", deadline=0.3)
    finally:
        os.kill(ioc.pid, signal.SIGCONT)
    assert stuck == Unavailable(reason="no answer within 0.3 s")


@pytest.mark.parametrize("channel", ["", "AI\0X"])
async def test_what_is_no_name_is_refused(channels, channel):
    with pytest.raises(ValueError, match="is not a channel's name"):
        await channels.read(channel, deadline=1)
    with pytest.raises(ValueError, match="is not a channel's name"):
        await channels.describe(channel, deadline=1)
    with pytest.raises(ValueError, match="is not a channel's name"):
        async with channels.watch(channel):
            pass


async def test_a_forked_process_is_refused(channels, monkeypatch):
    monkeypatch.setattr(channels, "_pid", channels._pid + 1)
    with pytest.raises(RuntimeError, match="forked process"):
        await channels.read("AI", deadline=1)


async def test_the_environment_says_nothing(monkeypatch):
    monkeypatch.setenv("EPICS_PVA_ADDR_LIST", "10.0.0.1")
    monkeypatch.setenv("EPICS_PVA_NAME_SERVERS", "10.0.0.1")
    udp = PvAccess(EpicsNetwork(addresses=("127.0.0.1:5", "127.0.0.2:6")))._context().conf()
    tcp = PvAccess(EpicsNetwork(addresses=("127.0.0.1:5",), tcp=True))._context().conf()
    for conf, addresses, servers in (
        (udp, "127.0.0.1:5 127.0.0.2:6", ""),
        (tcp, "", "127.0.0.1:5"),
    ):
        assert conf["EPICS_PVA_ADDR_LIST"] == addresses
        assert conf["EPICS_PVA_NAME_SERVERS"] == servers
        assert conf["EPICS_PVA_AUTO_ADDR_LIST"] == "NO"


# --- watching -----------------------------------------------------------------------


async def _next(updates) -> tuple[object, int]:
    update = await asyncio.wait_for(anext(updates), 30)
    now = update.now
    return (now if isinstance(now, Unavailable) else now.value, update.skipped)


async def test_a_watch_tells_the_present_value_each_change_and_each_loss(ioc, channels):
    async with channels.watch("WATCHED") as updates:
        assert await _next(updates) == (1.0, 0)
        ioc.shell("dbpf WATCHED 7")
        high = await asyncio.wait_for(anext(updates), 10)
        assert (high.now.value, high.now.severity, high.now.alarm) == (7.0, 1, "HIGH")
        await asyncio.to_thread(ioc.restart)
        assert await _next(updates) == (LOST, 0)
        assert await _next(updates) == (1.0, 0)


async def test_what_comes_back_as_another_type_is_whole(served, others):
    async with others.watch("TURNED") as updates:
        assert await _next(updates) == (1, 0)
        served["TURNED"].close()
        assert await _next(updates) == (LOST, 0)
        served["TURNED"].open(NTScalar("ad").wrap([1.5, 2.5]))
        back = await asyncio.wait_for(anext(updates), 30)
        assert back.now.value.tolist() == [1.5, 2.5]


async def test_a_slow_reader_gets_the_newest(served, others):
    async with others.watch("BURST") as updates:
        assert await _next(updates) == (0, 0)
        for value in range(1, 4):
            served["BURST"].post(COUNT.wrap(value))
            while updates._reading is None or updates._reading.value != value:
                time.sleep(0.01)  # the reader does nothing else meanwhile
        assert await _next(updates) == (3, 2)


async def test_a_watch_the_server_ends_says_so(others, monkeypatch):
    class Ended:
        said = [Finished()]

        def pop(self) -> object:
            return self.said.pop() if self.said else None

        def close(self) -> None:
            pass

    monkeypatch.setattr(others._shared, "monitor", lambda *_, **__: Ended())
    async with others.watch("BARE") as updates:
        said = [update.now async for update in updates]
    assert said == [Unavailable(reason="the server ended it")]


async def test_everything_opened_is_closed(others, monkeypatch):
    opened, closed = [], []

    def kept(begin):
        def beginning(*args, **more):
            handle = begin(*args, **more)
            opened.append(handle)
            end = handle.close
            handle.close = lambda: (closed.append(handle), end())
            return handle

        return beginning

    for name in ("get", "monitor"):
        monkeypatch.setattr(others._shared, name, kept(getattr(others._shared, name)))
    await others.read("BARE", deadline=10)
    await others.read("NOBODY", deadline=0.1)
    async with others.watch("BURST") as updates:
        await anext(updates)
    assert closed == opened
    assert len(closed) == 3
    updates.put(LOST)
    assert updates._loss is None


async def test_a_thousand_reads_at_once(channels):
    before = threading.active_count()
    said = await asyncio.gather(*(channels.read("AI", deadline=20) for _ in range(1000)))
    assert {reading.value for reading in said} == {4.5}
    assert threading.active_count() == before
