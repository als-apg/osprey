"""What waits on the V2 authorization server, as this terminal's pages are told it.

Against the real servers of the connectors' write stand, each a process of its own.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from osprey.interfaces.web_auth import PANEL_TIER_ROUTES
from osprey.interfaces.web_terminal import write_watch
from osprey.interfaces.web_terminal.write_watch import WRITE_WATCH_FRAME, WriteWatch
from osprey_connectors.identity import acting_identity
from osprey_connectors.v2.broker_writer import BrokerWriter
from osprey_connectors.v2.service import Unavailable
from osprey_connectors.v2.writer import Authorization, Declined, Refused, Span
from osprey_connectors_tests.v2.test_write_path import person
from osprey_connectors_tests.v2.write_stand import TOKEN, Stand, end
from tests.interfaces.web_terminal._started_app import terminal_client

API = "/api/terminal/write-watch"
VARIABLE = "STAND_WATCH_TOKEN"

Said = dict[str, Any]


@pytest.fixture(scope="module")
def stand(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stand]:
    with Stand(tmp_path_factory.mktemp("stand")) as running:
        yield running


@pytest.fixture
def client(stand: Stand, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv(VARIABLE, TOKEN)
    monkeypatch.setattr(write_watch, "RETRY_S", 0.2)
    server = {"url": stand.server_url, "auth": {"token_env": VARIABLE}}
    config = tmp_path / "config.yml"
    config.write_text(yaml.safe_dump({"control_system": {"authorization_server": server}}))
    with terminal_client(tmp_path, config_path=config) as running:
        until(running, lambda said: said["state"])
        yield running


@pytest.fixture
def programs() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor() as pool:
        yield pool


def until(client: TestClient, there: Callable[[Said], object], within: float = 30) -> Said:
    """What the route says once *there* is so."""
    end_by = time.monotonic() + within
    while True:
        said: Said = client.get(API).json()
        if there(said):
            return said
        assert time.monotonic() < end_by, said
        time.sleep(0.05)


def ask(
    pool: ThreadPoolExecutor, writer: BrokerWriter, purpose: str
) -> Future[Authorization | Declined | Unavailable]:
    asked = writer.authorize(
        {"MAGNET": Span(low=0, high=1)}, purpose=purpose, period_s=60, deadline=40
    )
    return pool.submit(asyncio.run, asked)


async def decide(stand: Stand, purpose: str, button: str) -> None:
    async with person(stand, "alice") as alice:
        await alice.press(button, **await alice.form(purpose))


def waits(purpose: str) -> Callable[[Said], bool]:
    return lambda said: (
        said["state"] is not None
        and purpose in [each["purpose"] for each in said["state"]["waiting"]]
    )


def in_force(said: Said) -> list[str]:
    held = said["state"]["in_force"] if said["state"] else []
    return [each["purpose"] for each in held] if isinstance(held, list) else []


def test_a_request_its_answer_and_a_stop_reach_the_pages(
    client: TestClient, stand: Stand, programs: ThreadPoolExecutor
) -> None:
    frames = client.app.state.broadcaster.subscribe()  # type: ignore[attr-defined]
    writer = stand.writer()
    asking = ask(programs, writer, "a beam study")
    said = until(client, waits("a beam study"), within=5)
    assert (said["page"], said["login"], said["problem"]) == (
        stand.server_url,
        acting_identity(),
        None,
    )
    assert {"type": WRITE_WATCH_FRAME} in [frames.get_nowait() for _ in range(frames.qsize())]

    asyncio.run(decide(stand, "a beam study", "/allow"))
    said = until(client, lambda said: "a beam study" in in_force(said), within=5)
    assert not waits("a beam study")(said)
    granted = asking.result(30)
    assert isinstance(granted, Authorization)

    assert client.post(f"{API}/stop").status_code == 200
    until(client, lambda said: said["state"] and not in_force(said), within=5)
    assert isinstance(asyncio.run(writer.write(granted, {"MAGNET": 1}, deadline=20)), Refused)
    assert f"OSPREY, for {acting_identity()}" in (stand.home / "server.jsonl").read_text()


def test_without_the_server_no_old_list_is_shown_and_a_stop_says_so(
    client: TestClient, stand: Stand, programs: ThreadPoolExecutor
) -> None:
    asking = ask(programs, stand.writer(), "asked before the end")
    until(client, waits("asked before the end"))
    end(stand.server)
    try:
        said = until(client, lambda said: said["problem"], within=5)
        assert said["state"] is None
        assert said["page"] == stand.server_url
        answer = client.post(f"{API}/stop")
        assert answer.status_code == 502
        assert answer.json()["detail"]["reason"] == "not_stopped"
    finally:
        stand.start_server()
    # The program asks again by itself, so its request is there again.
    until(client, waits("asked before the end"))
    asyncio.run(decide(stand, "asked before the end", "/decline"))
    asking.result(30)


def test_a_terminal_without_such_a_server_says_nothing(tmp_path: Path) -> None:
    config = tmp_path / "config.yml"
    config.write_text(yaml.safe_dump({"control_system": {}}))
    with terminal_client(tmp_path, config_path=config) as client:
        said = client.get(API).json()
        assert (said["page"], said["state"], said["problem"]) == (None, None, None)
        assert client.post(f"{API}/stop").status_code == 502


def test_the_agent_reaches_neither_route() -> None:
    assert not [route for route in PANEL_TIER_ROUTES if "write-watch" in str(route)]


@pytest.mark.parametrize(
    ("settings", "why"),
    [
        ({"url": "http://user:hidden@host"}, "carries no login"),
        ({"url": "http://host"}, "auth must name the watch token's variable"),
        ({"url": "http://host", "auth": {"token_env": "MY_TOKEN"}}, "must end in _WATCH_TOKEN"),
        ({"url": "http://host", "auth": {"token_env": "UNSET_WATCH_TOKEN"}}, "UNSET_WATCH_TOKEN"),
        ("http://host", "HttpService"),
    ],
)
def test_settings_that_cannot_be_used_are_a_reason_and_not_a_crash(
    settings: object, why: str
) -> None:
    state = WriteWatch(settings).state
    assert isinstance(state, Unavailable)
    assert why in state.reason
    assert "hidden" not in state.reason


async def test_what_was_heard_is_forgotten_when_the_asking_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VARIABLE, TOKEN)
    watch = WriteWatch({"url": "http://host", "auth": {"token_env": VARIABLE}})

    async def broken(_seen: object) -> None:
        raise RuntimeError("a bug")

    monkeypatch.setattr(watch._watcher, "watch", broken)
    told: list[dict[str, Any]] = []
    await watch.follow(told.append)
    assert watch.state == Unavailable(reason="this terminal stopped asking")
    assert told == [{"type": WRITE_WATCH_FRAME}]
