"""``osprey_connectors.v2.broker``, on a machine that is a dictionary."""

from __future__ import annotations

import asyncio
import json
import secrets
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from osprey_connectors.v2._machine import Machine
from osprey_connectors.v2.broker import Broker, Log, Stop
from osprey_connectors.v2.channels import Details, Reading, Update
from osprey_connectors.v2.limits import ChannelLimits
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.signing import SigningKey
from osprey_connectors.v2.writer import (
    Allowed,
    Authorization,
    Call,
    Outcome,
    Refused,
    Setting,
    Span,
    Unconfirmed,
    WriteMessage,
    Written,
)

SERVER, LOGIN = SigningKey(), SigningKey()

LIMITS = {
    "A": ChannelLimits(writable=True, min_value=0, max_value=10),
    "B": ChannelLimits(writable=True),
    "STEP": ChannelLimits(writable=True, max_step=2),
    "BLIND": ChannelLimits(writable=True, confirm=False),
    "FIXED": ChannelLimits(writable=False),
}


# ruff: noqa: ARG002  # the fakes take what the real ones do


class FakeMachine(Machine):
    """Holds what is put, unless told otherwise. ``gate`` holds back every put."""

    def __init__(self) -> None:
        self.holds: dict[str, Setting | Unavailable] = dict.fromkeys(LIMITS, 0.0)
        self.puts: list[tuple[str, Setting]] = []
        self.answers: dict[str, Refused | Unconfirmed] = {}
        self.sticks: set[str] = set()
        self.gate = asyncio.Event()
        self.gate.set()

    async def read(self, channel: str, *, deadline: float) -> Reading | Unavailable:
        value = self.holds[channel]
        if isinstance(value, Unavailable):
            return value
        return Reading(at=None, value=value, severity=None, alarm=None)

    async def describe(self, channel: str, *, deadline: float) -> Details | Unavailable:
        return Unavailable(reason="not here")

    @asynccontextmanager
    async def watch(self, channel: str) -> AsyncIterator[AsyncIterator[Update]]:
        raise NotImplementedError
        yield

    async def put(
        self, channel: str, setting: Setting, *, deadline: float
    ) -> Refused | Unconfirmed | None:
        self.puts.append((channel, setting))
        await self.gate.wait()
        if channel in self.answers:
            return self.answers[channel]
        if channel not in self.sticks:
            self.holds[channel] = setting
        return None


class Bench:
    def __init__(self, tmp_path: Path) -> None:
        self.machine = FakeMachine()
        self.log = tmp_path / "log"
        self.broker = Broker("M", self.machine, LIMITS, SERVER.public, Log(self.log), deadline=1.0)

    async def allowed(self, **changes: object) -> Authorization:
        channels: dict[str, Allowed] = dict.fromkeys(LIMITS, Span(low=-100, high=100))
        base = Authorization(
            id=secrets.token_hex(16),
            machine="M",
            run=(await self.broker.look([])).run,
            key=LOGIN.public,
            channels={**channels, "NOWHERE": Span(low=0, high=1)},
            writes=None,
            until=datetime.now(UTC) + timedelta(minutes=5),
            asked_by="a program",
            purpose="a test",
            approved_by="alice",
        )
        return base.model_copy(update=changes)

    def message(
        self, granted: Authorization, settings: Mapping[str, Setting], call: str | None = None
    ) -> WriteMessage:
        made = Call(id=call or secrets.token_hex(16), authorization=granted.id, settings=settings)
        return WriteMessage(authorization=SERVER.sign(granted), call=LOGIN.sign(made))

    async def write(self, granted: Authorization, **settings: Setting) -> Outcome:
        return await self.broker.write(self.message(granted, settings))

    def lines(self) -> list[dict[str, object]]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]


@pytest.fixture
async def bench(tmp_path: Path) -> Bench:
    return Bench(tmp_path)


async def test_a_write_is_made_read_back_and_recorded(bench: Bench) -> None:
    assert await bench.write(await bench.allowed(), B=2, A=1.5) == Written(now={"B": 2, "A": 1.5})
    assert bench.machine.puts == [("B", 2), ("A", 1.5)]
    sending, done = bench.lines()
    assert sending["event"] == "sending"
    assert sending["settings"] == {"B": 2, "A": 1.5}
    assert (sending["approved_by"], sending["asked_by"]) == ("alice", "a program")
    assert (done["event"], done["outcome"], done["call"]) == ("done", "Written", sending["call"])


@pytest.mark.parametrize(
    ("changes", "settings", "reason"),
    [
        ({"machine": "OTHER"}, {"A": 1}, "is for OTHER, and this is M"),
        ({"run": "0" * 32}, {"A": 1}, "ended by a stop or a restart"),
        ({"until": datetime(2026, 1, 1, tzinfo=UTC)}, {"A": 1}, "the authorization ended at 2026"),
        ({"channels": {"B": Span(low=0, high=1)}}, {"A": 1}, "A: not in the authorization"),
        ({}, {"B": 101}, "B: 101 is not within the authorization"),
        ({}, {"B": "On"}, "B: 'On' is not within the authorization"),
        ({}, {"NOWHERE": 1}, "NOWHERE: the facility's limits do not name it"),
        ({}, {"FIXED": 1}, "FIXED: the facility's limits do not let it be written"),
        ({}, {"A": 11}, "A: 11 is above the facility's limit of 10"),
        ({}, {"STEP": 2.5}, "STEP: from 0 to 2.5 is a step above 2"),
        ({}, {"B": 1, "A": 11}, "A: 11 is above"),
    ],
)
async def test_refused_whole_and_recorded(
    bench: Bench, changes: dict[str, object], settings: dict[str, Setting], reason: str
) -> None:
    said = await bench.write(await bench.allowed(**changes), **settings)
    assert isinstance(said, Refused)
    assert reason in said.reason
    assert bench.machine.puts == []
    assert [line["event"] for line in bench.lines()] == ["refused"]


async def test_a_signature_of_somebody_else_is_refused(bench: Bench) -> None:
    granted = await bench.allowed()
    call = Call(id="1" * 32, authorization=granted.id, settings={"A": 1})
    other = SigningKey()
    for message, what in [
        (WriteMessage(authorization=other.sign(granted), call=LOGIN.sign(call)), "Authorization"),
        (WriteMessage(authorization=SERVER.sign(granted), call=other.sign(call)), "Call"),
    ]:
        said = await bench.broker.write(message)
        assert said == Refused(reason=f"the signature on the {what} is wrong")
    assert bench.machine.puts == []


async def test_a_call_is_for_one_authorization(bench: Bench) -> None:
    first, second = await bench.allowed(), await bench.allowed()
    message = bench.message(first, {"A": 1})
    mixed = message.model_copy(update={"authorization": SERVER.sign(second)})
    assert await bench.broker.write(mixed) == Refused(
        reason="the call is for another authorization"
    )


async def test_a_step_that_cannot_be_measured_is_refused(bench: Bench) -> None:
    for held in (Unavailable(reason="gone"), float("nan"), "text"):
        bench.machine.holds["STEP"] = held
        assert isinstance(await bench.write(await bench.allowed(), STEP=0), Refused)
    assert bench.machine.puts == []


async def test_the_step_is_from_what_the_write_before_left(bench: Bench) -> None:
    granted = await bench.allowed()
    bench.machine.gate.clear()
    both = asyncio.gather(bench.write(granted, STEP=2), bench.write(granted, STEP=4))
    await asyncio.sleep(0.05)
    assert bench.machine.puts == [("STEP", 2)]
    bench.machine.gate.set()
    assert await both == [Written(now={"STEP": 2}), Written(now={"STEP": 4})]


async def test_the_budget_counts_calls_that_are_sent(bench: Bench) -> None:
    granted = await bench.allowed(writes=2)
    assert isinstance(await bench.write(granted, A=99), Refused)
    said = await asyncio.gather(*(bench.write(granted, B=n) for n in range(4)))
    assert [type(each) for each in said].count(Written) == 2
    assert [each for each in said if isinstance(each, Refused)] == [
        Refused(reason="all 2 writes of the authorization are used")
    ] * 2


async def test_the_same_call_is_written_once(bench: Bench) -> None:
    message = bench.message(await bench.allowed(), {"A": 1})
    first, second = await asyncio.gather(bench.broker.write(message), bench.broker.write(message))
    await bench.broker.stop_now("alice")
    assert first == second == await bench.broker.write(message) == Written(now={"A": 1})
    assert bench.machine.puts == [("A", 1)]


async def test_another_call_with_a_used_id_is_refused(bench: Bench) -> None:
    granted = await bench.allowed()
    await bench.broker.write(bench.message(granted, {"A": 1}, "1" * 32))
    said = await bench.broker.write(bench.message(granted, {"A": 2}, "1" * 32))
    assert said == Refused(reason="another call had this id")


async def test_a_caller_that_leaves_does_not_break_off_the_write(bench: Bench) -> None:
    message = bench.message(await bench.allowed(), {"A": 1, "B": 2})
    bench.machine.gate.clear()
    caller = asyncio.create_task(bench.broker.write(message))
    await asyncio.sleep(0.05)
    caller.cancel()
    bench.machine.gate.set()
    assert await bench.broker.write(message) == Written(now={"A": 1, "B": 2})
    assert bench.machine.puts == [("A", 1), ("B", 2)]


async def test_a_stop_ends_what_was_allowed_and_what_is_under_way(bench: Bench) -> None:
    granted = await bench.allowed()
    bench.machine.gate.clear()
    under_way = asyncio.create_task(bench.write(granted, A=1, B=2))
    await asyncio.sleep(0.05)
    run = (await bench.broker.look([])).run
    await bench.broker.stop(SERVER.sign(Stop(run=run, by="rita")))
    bench.machine.gate.set()
    ended = "the authorization was ended by a stop or a restart"
    assert await under_way == Unconfirmed(reason=f"B: {ended}", written=("A",))
    assert await bench.write(granted, A=3) == Refused(reason=ended)
    assert bench.machine.puts == [("A", 1)]
    assert ("stop", "rita") in [(line["event"], line.get("by")) for line in bench.lines()]


async def test_an_old_stop_does_not_stop_again(bench: Bench) -> None:
    run = (await bench.broker.look([])).run
    stop = SERVER.sign(Stop(run=run, by="rita"))
    await bench.broker.stop(stop)
    granted = await bench.allowed()
    await bench.broker.stop(stop)
    assert await bench.write(granted, A=1) == Written(now={"A": 1})


async def test_only_the_authorization_server_stops(bench: Bench) -> None:
    run = (await bench.broker.look([])).run
    with pytest.raises(ValueError, match="signature on the Stop"):
        await bench.broker.stop(LOGIN.sign(Stop(run=run, by="rita")))
    assert (await bench.broker.look([])).run == run


async def test_nothing_is_written_that_cannot_be_recorded(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    granted = await bench.allowed()

    async def full(*_: object, **__: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Log, "add", full)
    said = await bench.write(granted, A=1)
    assert said == Refused(reason="the write cannot be recorded: disk full")
    assert bench.machine.puts == []
    await bench.broker.stop_now("rita")  # a stop holds all the same
    assert (await bench.broker.look([])).run != granted.run


async def test_what_the_channel_does_not_take_is_unconfirmed_and_ends_the_call(
    bench: Bench,
) -> None:
    bench.machine.sticks.add("A")
    said = await bench.write(await bench.allowed(), B=1, A=5, STEP=1)
    assert said == Unconfirmed(reason="A: it says 0.0 after 5", written=("B",))
    assert bench.machine.puts == [("B", 1), ("A", 5)]


async def test_a_put_that_did_not_go_through(bench: Bench) -> None:
    bench.machine.answers["A"] = Refused(reason="no write access")
    granted = await bench.allowed()
    assert await bench.write(granted, A=1) == Refused(reason="A: no write access")
    assert await bench.write(granted, B=1, A=1) == Unconfirmed(
        reason="A: no write access", written=("B",)
    )
    bench.machine.answers["A"] = Unconfirmed(reason="slow", written=())
    assert await bench.write(granted, A=1) == Unconfirmed(reason="A: slow", written=())


async def test_a_channel_not_to_be_confirmed_is_not_read(bench: Bench) -> None:
    bench.machine.holds["BLIND"] = Unavailable(reason="write only")
    bench.machine.sticks.add("BLIND")
    assert await bench.write(await bench.allowed(), BLIND=1) == Written(now={"BLIND": None})


async def test_a_single_precision_channel_is_confirmed(bench: Bench) -> None:
    bench.machine.holds["B"] = 0.10000000149011612
    bench.machine.sticks.add("B")
    said = await bench.write(await bench.allowed(), B=0.1)
    assert said == Written(now={"B": 0.10000000149011612})


async def test_look_says_what_a_person_should_know(bench: Bench) -> None:
    bench.machine.holds["B"] = Unavailable(reason="gone")
    look = await bench.broker.look(["A", "B"])
    assert look.machine == "M"
    assert (look.channels["A"].now, look.channels["A"].limits) == ("0.0", LIMITS["A"])
    assert look.channels["B"].now == "gone"
