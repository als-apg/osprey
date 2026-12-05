"""The sidebar count under ``GET /api/terminal/requests/count``.

The count is kept in memory per terminal app and refreshed off the request
path: by a background task on an interval, and at once after the terminal's
own writes. The fake record here answers ``unread`` the way the record does
(:func:`osprey.requests.state.unread_for` over the caller's ``seen`` events),
which :class:`~tests.requests.test_submit.FoldRecord` leaves ``False``.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.agent_record import contract as c
from osprey.agent_record.client import ClientAnswer
from osprey.agent_record.reader import _request_json
from osprey.interfaces.web_terminal import app as app_module
from osprey.interfaces.web_terminal.config_view import TerminalConfigView
from osprey.interfaces.web_terminal.routes import requests as routes
from osprey.requests import state as st
from osprey.requests import submit
from tests.requests.test_submit import ALICE, BOB, CARD, CAROL, FoldRecord

BASE = "/api/terminal/requests"
COUNT = f"{BASE}/count"
#: A receiver's close of a thread nothing checks.
CLOSE = {"cause": "closed", "text": "done by hand"}


class UnreadRecord(FoldRecord):
    """:class:`FoldRecord` that answers ``unread`` per request for its login."""

    def requests_list(self, *, wait: Any = None) -> ClientAnswer:
        self.calls.append(("requests_list", {"wait": wait}))
        if self.unavailable:
            return ClientAnswer.failed(self.unavailable)
        standing = self.standings.get(self.login)
        seen = list(self.entries())
        return ClientAnswer(
            data={
                "requests": [
                    _request_json(r, unread=st.unread_for(r, self.login, seen))
                    for r in self._visible(wait)
                ],
                "caller_is_person": standing in (st.STANDING_PERSON, st.STANDING_RECEIVER),
                "caller_is_receiver": standing == st.STANDING_RECEIVER,
                "receiver_posture": "present",
                "tracker_configured": False,
            },
            complete=True,
        )


@pytest.fixture(autouse=True)
def _record_on(monkeypatch):
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "spool"


def _config(tmp_path: Path, enabled: bool | None = True) -> Path:
    path = tmp_path / f"config-{enabled}.yml"
    config: dict[str, Any] = {"project_name": "requests-count"}
    if enabled is not None:
        config["requests"] = {"enabled": enabled}
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture
def config(tmp_path) -> Path:
    return _config(tmp_path)


def terminal(root: Path, login: str, *, config: Path) -> tuple[TestClient, UnreadRecord]:
    record = UnreadRecord(root, login)
    app = FastAPI()
    app.include_router(routes.router)
    app.state.terminal_config = TerminalConfigView(config)
    app.state.record_client = record
    app.state.request_spool_dir = root / login
    return TestClient(app), record


def refresh(client: TestClient) -> None:
    routes.count_keeper(client.app).refresh(client.app)


@contextmanager
def running(client: TestClient, interval: float) -> Iterator[None]:
    """Run *client*'s count refresher on its own loop until the block ends."""
    loop = asyncio.new_event_loop()
    task = loop.create_task(routes.run_count_refresher(client.app, interval=interval))

    def serve() -> None:
        with suppress(asyncio.CancelledError):
            loop.run_until_complete(task)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        until(lambda: routes.count_keeper(client.app).known is not None)
        yield
    finally:
        loop.call_soon_threadsafe(task.cancel)
        thread.join(5)
        loop.close()


def until(condition: Callable[[], bool], within: float = 5.0) -> float:
    """Seconds until *condition* holds; fails after *within*."""
    start = time.monotonic()
    while not condition():
        assert time.monotonic() - start < within, "the condition never held"
        time.sleep(0.01)
    return time.monotonic() - start


def count(client: TestClient) -> dict[str, Any]:
    response = client.get(COUNT)
    assert response.status_code == 200, response.text
    return response.json()


def _filed(client: TestClient, **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "kind": st.KIND_ACCESS,
        "title": "Write the RF setpoint",
        "text": "for the conditioning run",
        "origin": "chip",
        "facts": {"tool": "channel_write", "reason": "tier"},
        "subject_key": "channel_write:tier",
        "client_token": "tok-1",
    }
    body.update(overrides)
    response = client.post(BASE, json=body)
    assert response.status_code == 200, response.text
    return response.json()["request"]


def _notice(client: TestClient) -> dict[str, Any]:
    return _filed(
        client,
        kind=st.KIND_NOTICE,
        title="Beam off at 14:00",
        subject_key=None,
        origin="form",
        client_token="notice-1",
    )


# -- served from memory -------------------------------------------------------


def test_many_count_reads_cause_no_record_read(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    _filed(alice)
    carol, record = terminal(root, CAROL, config=config)
    refresh(carol)
    before = len(record.calls)
    answers = [count(carol) for _ in range(50)]
    assert record.calls[before:] == []
    assert all(
        a == {"count": 1, "newest": {"kind": st.KIND_ACCESS, "cause": "waiting"}} for a in answers
    )


def test_the_count_route_is_not_taken_for_a_request_id(root, config):
    carol, _ = terminal(root, CAROL, config=config)
    refresh(carol)
    assert count(carol) == {"count": 0, "newest": None}


def test_the_refresh_interval_is_inside_the_ten_second_bound():
    assert 0 < routes.COUNT_REFRESH_S < 10


def test_the_count_follows_another_logins_write_within_the_bound(root, config):
    """The background task alone carries bob's request into carol's count."""
    carol, _ = terminal(root, CAROL, config=config)
    bob, _ = terminal(root, BOB, config=config)
    with running(carol, interval=0.05):
        assert count(carol)["count"] == 0
        _filed(bob)
        took = until(lambda: count(carol)["count"] == 1)
    assert took < 5
    assert count(carol) == {"count": 1, "newest": {"kind": st.KIND_ACCESS, "cause": "waiting"}}


def test_an_own_write_refreshes_the_count_at_once_not_on_the_interval(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    filed = _filed(alice)
    carol, record = terminal(root, CAROL, config=config)
    with running(carol, interval=600):
        assert count(carol)["count"] == 1
        response = carol.post(f"{BASE}/{filed['id']}/close", json=CLOSE)
        assert response.status_code == 200, response.text
        until(lambda: count(carol)["count"] == 0, within=2)
    # The refresh after the write is drained, so the write is in it.
    assert isinstance(record.calls_to("requests_list")[-1]["wait"], c.Drain)


def test_a_write_without_a_running_refresher_reads_nothing_extra(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    filed = _filed(alice)
    carol, record = terminal(root, CAROL, config=config)
    carol.post(f"{BASE}/{filed['id']}/seen", json={"upto": filed["id"]})
    assert len(record.calls_to("requests_list")) == 1


def test_the_refresher_survives_a_failing_cycle(root, config, monkeypatch):
    carol, _ = terminal(root, CAROL, config=config)
    keeper = routes.count_keeper(carol.app)
    real = keeper.refresh
    calls = {"n": 0}

    def flaky(app: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("one bad cycle")
        return real(app, **kwargs)

    monkeypatch.setattr(keeper, "refresh", flaky)

    async def scenario() -> None:
        task = asyncio.create_task(routes.run_count_refresher(carol.app, interval=0.01))
        try:
            for _ in range(500):
                if keeper.known is not None:
                    return
                await asyncio.sleep(0.01)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(scenario())
    assert calls["n"] >= 2
    assert count(carol) == {"count": 0, "newest": None}


def test_the_app_runs_the_refresher_and_stops_it():
    source = Path(app_module.__file__).read_text()
    assert "asyncio.create_task(run_count_refresher(app))" in source
    assert "(reaper_task, loop_watch_task, request_count_task)" in source


# -- what counts --------------------------------------------------------------


def test_a_receiver_counts_open_threads(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    bob, _ = terminal(root, BOB, config=config)
    first = _filed(alice)
    _filed(bob, kind=st.KIND_PUBLISH, subject_key="publish:x", client_token="tok-2")
    carol, record = terminal(root, CAROL, config=config)
    refresh(carol)
    assert count(carol) == {"count": 2, "newest": {"kind": st.KIND_PUBLISH, "cause": "waiting"}}

    response = carol.post(f"{BASE}/{first['id']}/close", json=CLOSE)
    assert response.status_code == 200, response.text
    refresh(carol)
    assert count(carol) == {"count": 1, "newest": {"kind": st.KIND_PUBLISH, "cause": "waiting"}}


def test_a_receiver_is_not_counted_for_a_closed_thread(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    filed = _filed(alice)
    carol, _ = terminal(root, CAROL, config=config)
    assert carol.post(f"{BASE}/{filed['id']}/reply", json={"text": "which?"}).status_code == 200
    assert carol.post(f"{BASE}/{filed['id']}/close", json=CLOSE).status_code == 200
    refresh(carol)
    assert count(carol) == {"count": 0, "newest": None}


def test_a_sender_counts_an_unopened_close_until_seen(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    filed = _filed(alice)
    refresh(alice)
    assert count(alice) == {"count": 0, "newest": None}

    carol, _ = terminal(root, CAROL, config=config)
    assert carol.post(f"{BASE}/{filed['id']}/close", json=CLOSE).status_code == 200
    refresh(alice)
    assert count(alice) == {"count": 1, "newest": {"kind": st.KIND_ACCESS, "cause": "answer"}}

    response = alice.post(f"{BASE}/{filed['id']}/seen", json={"upto": filed["id"]})
    assert response.status_code == 200, response.text
    refresh(alice)
    assert count(alice) == {"count": 0, "newest": None}


def test_a_sender_counts_a_reply_by_someone_else(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    filed = _filed(alice)
    carol, _ = terminal(root, CAROL, config=config)
    assert (
        carol.post(f"{BASE}/{filed['id']}/reply", json={"text": "which cavity?"}).status_code == 200
    )
    refresh(alice)
    assert count(alice) == {"count": 1, "newest": {"kind": st.KIND_ACCESS, "cause": "reply"}}


def test_a_senders_own_reply_does_not_count(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    filed = _filed(alice)
    assert (
        alice.post(f"{BASE}/{filed['id']}/reply", json={"text": "also cavity 2"}).status_code == 200
    )
    refresh(alice)
    assert count(alice) == {"count": 0, "newest": None}


def test_a_senders_own_withdrawal_does_not_count(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    filed = _filed(alice)
    assert alice.post(f"{BASE}/{filed['id']}/withdraw").status_code == 200
    refresh(alice)
    assert count(alice) == {"count": 0, "newest": None}
    carol, _ = terminal(root, CAROL, config=config)
    refresh(carol)
    assert count(carol) == {"count": 0, "newest": None}


def test_a_withdrawn_notice_does_not_count(root, config):
    carol, _ = terminal(root, CAROL, config=config)
    notice = _notice(carol)
    assert carol.post(f"{BASE}/{notice['id']}/withdraw").status_code == 200
    alice, _ = terminal(root, ALICE, config=config)
    refresh(alice)
    assert count(alice) == {"count": 0, "newest": None}


def test_everyone_counts_an_unopened_notice_but_not_their_own(root, config):
    carol, _ = terminal(root, CAROL, config=config)
    notice = _notice(carol)
    refresh(carol)
    assert count(carol) == {"count": 0, "newest": None}

    alice, _ = terminal(root, ALICE, config=config)
    refresh(alice)
    assert count(alice) == {"count": 1, "newest": {"kind": st.KIND_NOTICE, "cause": "notice"}}
    assert alice.post(f"{BASE}/{notice['id']}/seen", json={"upto": notice["id"]}).status_code == 200
    refresh(alice)
    assert count(alice) == {"count": 0, "newest": None}


def test_newest_names_the_latest_counted_item(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    filed = _filed(alice)
    carol, _ = terminal(root, CAROL, config=config)
    assert (
        carol.post(f"{BASE}/{filed['id']}/reply", json={"text": "which cavity?"}).status_code == 200
    )
    _notice(carol)
    refresh(alice)
    assert count(alice) == {"count": 2, "newest": {"kind": st.KIND_NOTICE, "cause": "notice"}}


def test_count_of_ignores_malformed_items():
    listing = submit.Listing(
        data={
            "requests": [
                "not a mapping",
                {"kind": st.KIND_ACCESS, "state": st.STATE_OPEN},  # no filing time
                {
                    "kind": st.KIND_ACCESS,
                    "state": st.STATE_OPEN,
                    "sender": ALICE,
                    "filed_at": datetime(2026, 12, 1, tzinfo=UTC).isoformat(),
                },
            ]
        },
        requests=(),
        caller_is_person=True,
        caller_is_receiver=True,
    )
    assert routes.count_of(listing, CAROL) == routes.Count(
        person=True, count=1, newest={"kind": st.KIND_ACCESS, "cause": "waiting"}
    )


# -- when the count is not here -----------------------------------------------


def test_404_with_requests_off_and_no_record_read(root, tmp_path):
    carol, record = terminal(root, CAROL, config=_config(tmp_path, False))
    refresh(carol)
    assert carol.get(COUNT).status_code == 404
    assert record.calls_to("requests_list") == []


def test_404_when_no_person_is_behind_the_login(root, config):
    card, _ = terminal(root, CARD, config=config)
    refresh(card)
    assert card.get(COUNT).status_code == 404


def test_503_while_the_count_was_never_read(root, config):
    carol, record = terminal(root, CAROL, config=config)
    response = carol.get(COUNT)
    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "record_unavailable"
    assert record.calls == []


def test_a_record_outage_keeps_the_last_answer(root, config):
    alice, _ = terminal(root, ALICE, config=config)
    _filed(alice)
    carol, record = terminal(root, CAROL, config=config)
    refresh(carol)
    record.unavailable = "record down"
    refresh(carol)
    assert count(carol) == {"count": 1, "newest": {"kind": st.KIND_ACCESS, "cause": "waiting"}}
