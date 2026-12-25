"""The whole write path: a program, a person at the page, both servers and a soft IOC."""

from __future__ import annotations

import asyncio
import json
import re
import signal
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from osprey_connectors.v2.broker_writer import BrokerWriter
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.writer import (
    Allowed,
    Authorization,
    Declined,
    Refused,
    Span,
    Unconfirmed,
    Written,
)
from osprey_connectors_tests.v2.write_stand import Stand, end

STOPPED = Refused(reason="the authorization was ended by a stop or a restart")


@pytest.fixture(scope="module", params=["channel_access", "pv_access"])
def stand(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stand]:  # fmt: skip
    home = tmp_path_factory.mktemp("stand")
    with Stand(home, pv_access=request.param == "pv_access") as running:
        yield running


class Person:
    """Somebody at the page, with a browser."""

    def __init__(self, stand: Stand, browser: httpx.AsyncClient) -> None:
        self._stand = stand
        self.browser = browser

    async def page(self) -> str:
        return (await self.browser.get("/")).text

    async def press(self, button: str, **form: str) -> httpx.Response:
        origin = {"Origin": self._stand.server_url}
        return await self.browser.post(button, data=form, headers=origin)

    async def form(self, purpose: str) -> dict[str, str]:
        """The form of the request for *purpose*, as the page fills it in, once it is there."""
        async with asyncio.timeout(15):
            while True:
                for form in (await self.page()).split('<form class="card"')[1:]:
                    if f"<strong>{purpose}</strong>" in form:
                        return dict(re.findall(r'<input[^>]*? name="(\w+)" value="([^"]*)"', form))
                await asyncio.sleep(0.05)


@asynccontextmanager
async def person(stand: Stand, name: str) -> AsyncIterator[Person]:
    async with httpx.AsyncClient(
        base_url=stand.server_url, follow_redirects=True, timeout=30
    ) as browser:
        asked = await browser.get("/login")
        await browser.get(f"{asked.url}&person={name}")
        yield Person(stand, browser)


async def allowed(
    stand: Stand,
    channels: Mapping[str, Allowed],
    purpose: str,
    *,
    writer: BrokerWriter | None = None,
    writes: int | None = None,
    changes: Mapping[str, str] | None = None,
) -> tuple[BrokerWriter, Authorization]:
    """What alice allows of *channels*, after *changes* to the form."""
    writer = writer or stand.writer(purpose.replace(" ", "-"))
    asking = asyncio.create_task(
        writer.authorize(channels, purpose=purpose, period_s=600, writes=writes, deadline=30)
    )
    async with person(stand, "alice") as alice:
        form = await alice.form(purpose)
        answer = await alice.press("/allow", **{**form, **(changes or {})})
        assert answer.status_code == 200, answer.text
    granted = await asking
    assert isinstance(granted, Authorization), granted
    return writer, granted


async def test_a_person_allows_and_the_program_writes(stand: Stand) -> None:
    channels: dict[str, Allowed] = {
        "MAGNET": Span(low=0, high=8),
        "STATE": ("Off", "On"),
        "TEXT": ("hi",),
        "COUNT": Span(low=0, high=9),
    }
    writer, granted = await allowed(stand, channels, "all kinds")
    assert granted.approved_by == "alice"
    settings = {"MAGNET": 2.5, "STATE": "On", "TEXT": "hi", "COUNT": 7}
    assert await writer.write(granted, settings, deadline=20) == Written(
        now={"MAGNET": 2.5, "STATE": 1, "TEXT": "hi", "COUNT": 7}
    )
    said = await writer.write(granted, {"MAGNET": 9}, deadline=20)
    assert said == Refused(reason="MAGNET: 9 is not within the authorization")


async def test_what_the_machine_makes_of_it(stand: Stand) -> None:
    wide = Span(low=0, high=100)
    channels = dict.fromkeys(["CLAMPED", "ARRAY", "UNLISTED", "FIXED", "STEPPED", "COUNT"], wide)
    writer, granted = await allowed(stand, {**channels, "TEXT": wide}, "odd channels")

    async def write(channel: str, value: float) -> object:
        return await writer.write(granted, {channel: value}, deadline=20)

    assert await write("CLAMPED", 7) == Unconfirmed(
        reason="CLAMPED: it says 5.0 after 7", written=()
    )
    assert await write("COUNT", 2.5) == Unconfirmed(reason="COUNT: it says 2 after 2.5", written=())
    assert await write("ARRAY", 1) == Refused(
        reason="ARRAY: it is an array, which cannot be written yet"
    )
    assert await write("TEXT", 1) == Refused(reason="TEXT: it holds a text, not a number")
    for channel, value in [("UNLISTED", 1), ("FIXED", 1), ("STEPPED", 50)]:
        assert isinstance(await write(channel, value), Refused)


async def test_a_person_may_allow_less_but_not_more(stand: Stand) -> None:
    asked = {"MAGNET": Span(low=0, high=8)}
    _, granted = await allowed(
        stand, asked, "less", writes=5, changes={"high0": "4", "writes": "2", "minutes": "1"}
    )
    assert (granted.channels, granted.writes) == ({"MAGNET": Span(low=0, high=4)}, 2)

    asking = asyncio.create_task(
        stand.writer("more").authorize(asked, purpose="more", period_s=60, writes=5, deadline=30)
    )
    async with person(stand, "alice") as alice:
        form = await alice.form("more")
        for change in ({"high0": "9"}, {"low0": "-1"}, {"writes": "6"}, {"writes": ""},
                       {"minutes": "2"}, {"minutes": "0"}, {"high0": "nan"}):  # fmt: skip
            assert (await alice.press("/allow", **{**form, **change})).status_code == 409, change
        await alice.press("/decline", id=form["id"])
    assert await asking == Declined(by="alice")


async def test_the_page_says_whose_programs_may_already_write_a_channel(stand: Stand) -> None:
    channels: dict[str, Allowed] = {"MAGNET": Span(low=0, high=8), "STATE": ("Off", "On")}
    _, granted = await allowed(stand, channels, "the first")
    asking = asyncio.create_task(
        stand.writer("second").authorize(channels, purpose="second", period_s=60, deadline=30)
    )
    async with person(stand, "alice") as alice:
        form = await alice.form("second")
        rows = re.findall(r"<td>(.*?)</td>", await alice.page(), re.DOTALL)
        entry = f"{granted.asked_by} until {granted.until:%H:%M} UTC"
        assert sum(entry in row for row in rows) >= 2  # other tests' may be listed beside it
        assert "no range" in [row.strip() for row in rows]  # STATE has no limits of its own
        await alice.press("/decline", id=form["id"])
    assert await asking == Declined(by="alice")


async def test_who_is_not_a_writer_allows_nothing_and_may_stop(stand: Stand) -> None:
    writer, granted = await allowed(stand, {"MAGNET": Span(low=0, high=8)}, "before the stop")
    asking = asyncio.create_task(
        stand.writer("x").authorize({"MAGNET": Span(low=0, high=1)}, purpose="by rita",
                                    period_s=60, deadline=30)
    )  # fmt: skip
    async with person(stand, "rita") as rita, person(stand, "bob") as bob:
        form = await rita.form("by rita")
        for button in ("/allow", "/decline"):
            said = await rita.press(button, **form)
            assert "rita is not one of the writers" in said.text
        old = await bob.form("by rita")
        assert (await rita.press("/stop")).status_code == 200
        assert await writer.write(granted, {"MAGNET": 1}, deadline=20) == STOPPED
        # Whoever allows it now has to have seen that there was a stop.
        assert "everything was stopped since" in (await bob.press("/allow", **old)).text
        await bob.press("/allow", **await bob.form("by rita"))
    assert isinstance(await asking, Authorization)


async def test_the_page_listens_only_to_itself_and_to_who_has_signed_in(stand: Stand) -> None:
    async with person(stand, "alice") as alice:
        for headers in ({}, {"Origin": "https://elsewhere.example"}):
            assert (await alice.browser.post("/stop", headers=headers)).status_code == 403
    async with httpx.AsyncClient(base_url=stand.server_url) as stranger:
        said = await stranger.post("/stop", headers={"Origin": stand.server_url})
        assert said.status_code == 303
        page = await stranger.get("/")
        assert "Sign in" in page.text
        assert "MAGNET" not in page.text


async def test_the_list_of_writers_is_read_at_each_decision(stand: Stand) -> None:
    asking = asyncio.create_task(
        stand.writer("y").authorize({"MAGNET": Span(low=0, high=1)}, purpose="the list",
                                    period_s=60, deadline=30)
    )  # fmt: skip
    async with person(stand, "alice") as alice:
        form = await alice.form("the list")
        stand.settings["writers"] = ["bob"]
        stand.save()
        try:
            assert "alice is not one of the writers" in (await alice.press("/allow", **form)).text
        finally:
            stand.settings["writers"] = ["alice", "bob"]
            stand.save()
        await alice.press("/allow", **form)
    assert isinstance(await asking, Authorization)


async def test_the_programs_of_a_login_share_what_was_allowed_for_a_period(stand: Stand) -> None:
    channels = {"MAGNET": Span(low=0, high=8)}
    _, granted = await allowed(stand, channels, "the panel", writer=stand.writer("shared"))
    notebook = stand.writer("shared")
    narrower = {"MAGNET": Span(low=1, high=2)}
    said = await notebook.authorize(narrower, purpose="the notebook", period_s=60, deadline=5)
    assert said == granted
    assert isinstance(await notebook.write(granted, {"MAGNET": 1}, deadline=20), Written)
    # Another login, or more than was allowed, is a question of its own.
    for writer, high in [(stand.writer("other"), 2), (notebook, 9)]:
        wider = {"MAGNET": Span(low=1, high=high)}
        waited = await writer.authorize(wider, purpose="unanswered", period_s=60, deadline=1)
        assert waited == Unavailable(reason="nobody answered within 1 s")


async def test_a_hang_up_signal_stops(stand: Stand) -> None:
    writer, granted = await allowed(stand, {"MAGNET": Span(low=0, high=8)}, "hang up")
    assert stand.broker is not None
    stand.broker.send_signal(signal.SIGHUP)
    async with asyncio.timeout(10):
        while await writer.write(granted, {"MAGNET": 1}, deadline=20) != STOPPED:
            await asyncio.sleep(0.05)
    assert stand.broker.poll() is None


async def test_a_broker_that_is_down_or_starts_anew(stand: Stand) -> None:
    writer, granted = await allowed(stand, {"MAGNET": Span(low=0, high=8)}, "a restart")
    end(stand.broker)
    try:
        said = await writer.write(granted, {"MAGNET": 1}, deadline=5)
        assert isinstance(said, Unavailable)
        async with person(stand, "alice") as alice:
            assert "write broker does not answer" in await alice.page()
            assert "NOT stopped" in (await alice.press("/stop")).text
    finally:
        stand.start_broker()
    assert await writer.write(granted, {"MAGNET": 1}, deadline=20) == STOPPED


async def test_an_answer_that_is_lost_is_asked_for_again_or_unconfirmed(stand: Stand) -> None:
    writer, granted = await allowed(stand, {"MAGNET": Span(low=0, high=8)}, "a lost answer")
    assert stand.broker is not None
    stand.broker.send_signal(signal.SIGSTOP)
    writing = asyncio.create_task(writer.write(granted, {"MAGNET": 3}, deadline=20))
    await asyncio.sleep(0.5)
    end(stand.broker)
    stand.start_broker()
    said = await writing
    assert isinstance(said, Unconfirmed)
    assert STOPPED.reason in said.reason


async def test_a_restarted_authorization_server_is_asked_again(stand: Stand) -> None:
    asking = asyncio.create_task(
        stand.writer("z").authorize({"MAGNET": Span(low=0, high=1)}, purpose="still here",
                                    period_s=60, deadline=40)
    )  # fmt: skip
    async with person(stand, "alice") as alice:
        await alice.form("still here")
    end(stand.server)
    stand.start_server()
    async with person(stand, "alice") as alice:
        await alice.press("/allow", **await alice.form("still here"))
    assert isinstance(await asking, Authorization)


async def test_both_servers_record_who_did_what(stand: Stand) -> None:
    writer, granted = await allowed(stand, {"MAGNET": Span(low=0, high=8)}, "for the record")
    await writer.write(granted, {"MAGNET": 6}, deadline=20)

    def lines(name: str) -> list[dict[str, object]]:
        text = (stand.home / f"{name}.jsonl").read_text()
        return [json.loads(line) for line in text.splitlines()]

    assert lines("server")[-1]["approved_by"] == "alice"
    sending, done = lines("broker")[-2:]
    assert (sending["settings"], sending["approved_by"]) == ({"MAGNET": 6}, "alice")
    assert done["outcome"] == "Written"


LOCAL = """
import asyncio, sys
from pathlib import Path
from osprey_connectors.v2.broker import Log
from osprey_connectors.v2.epics import EpicsNetwork
from osprey_connectors.v2.limits import read_limits
from osprey_connectors.v2.local_writer import LocalWriter
from osprey_connectors.v2.writer import Declined, Refused, Span, Written

home, address = Path(sys.argv[1]), sys.argv[2]
answers = [False, True]

async def ask(request, look):
    assert look.channels["MAGNET"].limits.max_value == 10
    return answers.pop(0)

async def main():
    network = EpicsNetwork(addresses=(address,))
    limits = read_limits(home / "limits.json")
    writer = LocalWriter("HERE", network, limits, Log(home / "local.jsonl"), ask)
    async def authorize():
        channels = {"MAGNET": Span(low=0, high=8)}
        return await writer.authorize(channels, purpose="p", period_s=60, deadline=5)
    assert isinstance(await authorize(), Declined)
    granted = await authorize()
    assert await writer.write(granted, {"MAGNET": 4}, deadline=9) == Written(now={"MAGNET": 4.0})
    assert isinstance(await writer.write(granted, {"MAGNET": 9}, deadline=9), Refused)
    await writer.stop()
    assert isinstance(await writer.write(granted, {"MAGNET": 4}, deadline=9), Refused)

asyncio.run(main())
loaded = {"starlette", "uvicorn", "authlib"} & sys.modules.keys()
assert not loaded, loaded
"""


def test_the_same_rules_in_one_process(stand: Stand) -> None:
    done = subprocess.run(
        [sys.executable, "-c", LOCAL, str(stand.home), stand.ioc.ca_address],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert (Path(stand.home) / "local.jsonl").exists()
