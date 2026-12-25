"""Following the authorization server, as OSPREY's interface does, and the page it links to."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager

import httpx
import pytest

from osprey_connectors.v2.http import HttpService, TokenLogin
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.write_watch import WriteState, WriteWatcher
from osprey_connectors.v2.writer import Authorization, Declined, Span
from osprey_connectors_tests.v2.test_write_path import STOPPED, allowed, person
from osprey_connectors_tests.v2.write_stand import TOKEN, Stand, end

LOW = {"MAGNET": Span(low=0, high=1)}


@pytest.fixture(scope="module")
def stand(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stand]:
    with Stand(tmp_path_factory.mktemp("stand")) as running:
        yield running


@pytest.fixture
def watcher(stand: Stand, monkeypatch: pytest.MonkeyPatch) -> WriteWatcher:
    monkeypatch.setenv("WATCH_TOKEN", TOKEN)
    return WriteWatcher(HttpService(url=stand.server_url, auth=TokenLogin(token_env="WATCH_TOKEN")))


async def until(watcher: WriteWatcher, there: Callable[[WriteState], object]) -> WriteState:
    """The first state in which *there* is so."""
    seen: WriteState | None = None
    async with asyncio.timeout(30):
        while True:
            said = await watcher.watch(seen)
            if isinstance(said, Unavailable):
                await asyncio.sleep(0.1)
                continue
            if there(said):
                return said
            seen = said


@asynccontextmanager
async def told_at_once(
    watcher: WriteWatcher, there: Callable[[WriteState], object]
) -> AsyncIterator[None]:
    """What is done inside makes *there* so, and a question that is held says it."""
    seen = await watcher.watch(None)
    assert isinstance(seen, WriteState)
    assert not there(seen)
    held = asyncio.create_task(watcher.watch(seen))
    await asyncio.sleep(0.5)
    assert not held.done()
    yield
    async with asyncio.timeout(3):  # it would come after 20 s in any case
        said = await held
    assert isinstance(said, WriteState)
    assert there(said)


def waits(purpose: str) -> Callable[[WriteState], bool]:
    return lambda state: purpose in [each.purpose for each in state.waiting]


def ask(stand: Stand, purpose: str) -> asyncio.Task[Authorization | Declined | Unavailable]:
    writer = stand.writer(purpose.replace(" ", "-"))
    return asyncio.create_task(writer.authorize(LOW, purpose=purpose, period_s=60, deadline=40))


def in_force(purpose: str) -> Callable[[WriteState], bool]:
    return lambda state: (
        isinstance(state.in_force, tuple) and purpose in [each.purpose for each in state.in_force]
    )


async def test_each_change_is_told_at_once(stand: Stand, watcher: WriteWatcher) -> None:
    async with person(stand, "alice") as alice:
        async with told_at_once(watcher, waits("a change")):
            asking = ask(stand, "a change")
        form = await alice.form("a change")
        async with told_at_once(watcher, in_force("a change")):
            await alice.press("/allow", **form)
        granted = await asking
        state = await watcher.watch(None)
        assert isinstance(state, WriteState)
        assert state.page == stand.server_url
        assert [each.answer for each in state.answered if each.request == form["id"]] == [granted]

        asking = ask(stand, "to decline")
        form = await alice.form("to decline")
        no = Declined(by="alice")
        async with told_at_once(watcher, lambda s: no in [each.answer for each in s.answered]):
            await alice.press("/decline", id=form["id"])
        assert await asking == no


async def test_a_stop_ends_all_and_names_the_login(stand: Stand, watcher: WriteWatcher) -> None:
    writer, granted = await allowed(stand, LOW, "stopped from afar")
    async with told_at_once(watcher, lambda state: state.in_force == ()):
        assert await watcher.stop("operator7", deadline=20) is None
    assert await writer.write(granted, {"MAGNET": 1}, deadline=20) == STOPPED
    for name in ("server", "broker"):
        assert "OSPREY, for operator7" in (stand.home / f"{name}.jsonl").read_text()


async def test_a_broker_that_is_down_is_not_nothing_in_force(
    stand: Stand, watcher: WriteWatcher
) -> None:
    end(stand.broker)
    try:
        state = await watcher.watch(None)
        assert isinstance(state, WriteState)
        assert isinstance(state.in_force, Unavailable)
        said = await watcher.stop("operator7", deadline=20)
        assert isinstance(said, Unavailable)
        assert "NOT stopped" in said.reason
    finally:
        stand.start_broker()


async def test_it_goes_on_after_a_restart_of_the_server(
    stand: Stand, watcher: WriteWatcher
) -> None:
    asking = ask(stand, "across a restart")
    before = await until(watcher, waits("across a restart"))
    end(stand.server)
    assert isinstance(await watcher.watch(before), Unavailable)
    stand.start_server()
    await until(watcher, waits("across a restart"))
    async with person(stand, "alice") as alice:
        await alice.press("/allow", **await alice.form("across a restart"))
    assert isinstance(await asking, Authorization)


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer other"}])
async def test_only_the_token_opens_it(stand: Stand, headers: dict[str, str]) -> None:
    async with httpx.AsyncClient(base_url=stand.server_url, headers=headers) as stranger:
        assert (await stranger.post("/watch", json={"seen": None})).status_code == 401
        assert (await stranger.post("/watch/stop", json={"login": "x"})).status_code == 401


async def test_without_a_token_in_the_settings_it_is_not_there(
    stand: Stand, watcher: WriteWatcher
) -> None:
    token = stand.settings.pop("watch_token_env")
    stand.save()
    end(stand.server)
    stand.start_server()
    try:
        said = await watcher.watch(None)
        assert isinstance(said, Unavailable)
        assert "HTTP 404" in said.reason
    finally:
        stand.settings["watch_token_env"] = token
        stand.save()
        end(stand.server)
        stand.start_server()


async def test_the_token_allows_nothing(stand: Stand, watcher: WriteWatcher) -> None:
    asking = ask(stand, "by token")
    state = await until(watcher, waits("by token"))
    [request] = [each for each in state.waiting if each.purpose == "by token"]
    headers = {"Authorization": f"Bearer {TOKEN}", "Origin": stand.server_url}
    form = {"id": request.id, "run": "0" * 32, "low0": "0", "high0": "1", "minutes": "1"}
    async with httpx.AsyncClient(base_url=stand.server_url, headers=headers) as program:
        for button in ("/allow", "/decline"):
            said = await program.post(button, data={**form, "writes": ""})
            assert (said.status_code, said.headers["location"]) == (303, "/")
        page = (await program.get(f"/requests/{request.id}")).text
        assert "by token" not in page
    after = await watcher.watch(None)
    assert isinstance(after, WriteState)
    assert request in after.waiting
    asking.cancel()


async def test_the_page_of_one_request(stand: Stand, watcher: WriteWatcher) -> None:
    asking = [ask(stand, "this one"), ask(stand, "the other")]
    await until(watcher, waits("the other"))
    state = await until(watcher, waits("this one"))
    [request] = [each for each in state.waiting if each.purpose == "this one"]
    address = f"/requests/{request.id}"
    async with httpx.AsyncClient(
        base_url=stand.server_url, follow_redirects=True, timeout=30
    ) as browser:
        assert f'href="/login?request={request.id}"' in (await browser.get(address)).text
        asked = await browser.get("/login", params={"request": request.id})
        page = await browser.get(f"{asked.url}&person=alice")
        assert page.url.path == address
        assert "this one" in page.text
        assert "the other" not in page.text

        origin = {"Origin": stand.server_url}
        said = await browser.post("/allow", data={"id": request.id}, headers=origin)
        assert (said.status_code, "the form lacks" in said.text) == (409, True)
        assert "the other" not in said.text
        said = await browser.post("/decline", data={"id": request.id}, headers=origin)
        assert said.url.path == address
        assert "Declined by alice. You can close this window." in said.text

        for wrong in ("x", "0" * 31, "0" * 33, "https:%2F%2Felsewhere.example", "%0a" + "0" * 32):
            assert (await browser.get(f"/login?request={wrong}")).status_code == 404, wrong
            assert (await browser.get(f"/requests/{wrong}")).status_code == 404, wrong
        assert "is not waiting" in (await browser.get("/requests/" + "0" * 32)).text
    assert await asking[0] == Declined(by="alice")
    asking[1].cancel()
