"""The tracker mirror pass (D14).

A pass reads the record's ``request`` entries, opens one tracker item per
request and notes each outcome once, appending a ``mirror`` event under the
record service's own identity for every attempt. It is off unless a tracker
and a non-empty token are both set, skips Feedback-born Problems and seeded
requests, records a failure (once per distinct failure) and retries it on the
next pass, and never raises.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from osprey.agent_record import contract as c
from osprey.agent_record.backends.embedded import EmbeddedBackend
from osprey.requests import mirror
from osprey.requests.config import MirrorTracker, RequestsSettings
from osprey.requests.state import STANDING_PERSON, STANDING_RECEIVER, fold
from osprey.requests.tracker import TrackerClient, TrackerError

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
NOW = T0 + timedelta(hours=1)
ALICE = "alice"
CAROL = "carol"
TOKEN_ENV = "OSPREY_MIRROR_TOKEN"  # a variable name, not a token
ENV = {TOKEN_ENV: "tok"}
SETTINGS = RequestsSettings(
    mirror=MirrorTracker(kind="github", target="facility/requests"), token_env=TOKEN_ENV
)


class FakeTracker:
    """Records every call; fails while ``error`` is set."""

    def __init__(self) -> None:
        self.opened: list[tuple[str, str]] = []
        self.notes: list[tuple[str, str]] = []
        self.error: Exception | None = None
        self.closed = 0

    def factory(self, tracker: MirrorTracker, token: str) -> FakeTracker:
        assert tracker == SETTINGS.mirror
        assert token == "tok"
        return self

    def open_item(self, title: str, body: str) -> str:
        if self.error is not None:
            raise self.error
        self.opened.append((title, body))
        return f"https://github.com/facility/requests/issues/{len(self.opened)}"

    def add_note(self, item_url: str, body: str) -> str:
        if self.error is not None:
            raise self.error
        self.notes.append((item_url, body))
        return item_url

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def record(tmp_path):
    with EmbeddedBackend(tmp_path / "record.duckdb") as backend:
        yield backend


@pytest.fixture
def tracker() -> FakeTracker:
    return FakeTracker()


def _entry(identity: str, name: str, minutes: int, body: dict) -> c.Entry:
    return c.Entry(
        key=c.spool_key(identity, name),
        kind=c.KIND_REQUEST,
        ts=T0 + timedelta(minutes=minutes),
        identity=identity,
        body=body,
    )


def _file(record, name: str = "r1", *, minutes: int = 0, **extra) -> str:
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": "access",
        "title": "Read the RF archive",
        "text": "I need the RF archive for the cavity study.",
        "origin": "form",
        "facts": {"tool": "archiver_read"},
        c.STANDING_FIELD: STANDING_PERSON,
        **extra,
    }
    record.append([_entry(ALICE, name, minutes, body)])
    return c.spool_key(ALICE, name)


def _decide(record, request_id: str, event: str, name: str, minutes: int, **extra) -> None:
    body = {
        c.REQUEST_EVENT_FIELD: event,
        c.REQUEST_ID_FIELD: request_id,
        c.STANDING_FIELD: STANDING_RECEIVER,
        **extra,
    }
    record.append([_entry(CAROL, name, minutes, body)])


def _mirror_events(record) -> list[c.Entry]:
    rows = record.select(c.ScopeFilter(kinds=frozenset({c.KIND_REQUEST})), c.Query())
    return [r for r in rows if r.body.get(c.REQUEST_EVENT_FIELD) == c.REQUEST_MIRROR]


def _request(record, request_id: str):
    rows = record.select(c.ScopeFilter(kinds=frozenset({c.KIND_REQUEST})), c.Query())
    return fold(rows, now=NOW)[request_id]


def _pass(record, tracker: FakeTracker, *, settings=SETTINGS, env=ENV) -> int:
    return mirror.run_pass(record, settings, env, now=NOW, tracker_factory=tracker.factory)


# ---------------------------------------------------------------------------
# Off by default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("settings", "env"),
    [
        (RequestsSettings(), ENV),
        (RequestsSettings(mirror=SETTINGS.mirror), ENV),
        (SETTINGS, {}),
        (SETTINGS, {TOKEN_ENV: ""}),
        (RequestsSettings(token_env=TOKEN_ENV), ENV),
    ],
    ids=["nothing-set", "no-token-env", "token-unset", "token-empty", "no-tracker"],
)
def test_a_pass_does_nothing_unless_tracker_and_token_are_set(record, tracker, settings, env):
    _file(record)
    assert not mirror.mirror_on(settings, env)
    assert _pass(record, tracker, settings=settings, env=env) == 0
    assert tracker.opened == [] and tracker.notes == []
    assert _mirror_events(record) == []


def test_mirror_is_on_with_tracker_and_token():
    assert mirror.mirror_on(SETTINGS, ENV)


# ---------------------------------------------------------------------------
# One item per request, outcome noted once
# ---------------------------------------------------------------------------


def test_one_item_per_request(record, tracker):
    r1 = _file(record, "r1")
    r2 = _file(record, "r2", minutes=1, title="Write the bump setpoints")
    assert _pass(record, tracker) == 2
    assert len(tracker.opened) == 2
    assert _pass(record, tracker) == 0
    assert _pass(record, tracker) == 0
    assert len(tracker.opened) == 2

    events = _mirror_events(record)
    assert {e.body[c.REQUEST_ID_FIELD] for e in events} == {r1, r2}
    for event in events:
        assert event.identity == c.RECORD_SERVICE_IDENTITY
        assert event.key.startswith(f"{c.RECORD_SERVICE_KEY_PREFIX}:{c.RECORD_SERVICE_IDENTITY}:")
        assert event.body["status"] == "ok"
        assert event.body[c.REQUEST_POSTED_FIELD] == "opened"
    assert _request(record, r1).mirror == {
        "status": "ok",
        "url": "https://github.com/facility/requests/issues/1",
        "error": None,
        "noted": [],
    }
    title, body = tracker.opened[0]
    assert "Read the RF archive" in title
    assert "alice" in body and "archiver_read" in body


def test_waiting_request_gets_no_note(record, tracker):
    _file(record)
    _pass(record, tracker)
    _pass(record, tracker)
    assert tracker.notes == []


def test_outcome_is_noted_once(record, tracker):
    r1 = _file(record)
    _pass(record, tracker)
    _decide(record, r1, c.REQUEST_ACCEPTED, "d1", 5)
    assert _pass(record, tracker) == 1
    assert _pass(record, tracker) == 0
    assert len(tracker.notes) == 1
    url, note = tracker.notes[0]
    assert url == "https://github.com/facility/requests/issues/1"
    assert "Accepted" in note and "carol" in note
    assert _request(record, r1).mirror["noted"] == ["accepted"]

    _decide(record, r1, c.REQUEST_LIVE, "l1", 10)
    assert _pass(record, tracker) == 1
    assert _pass(record, tracker) == 0
    assert len(tracker.notes) == 2
    assert _request(record, r1).mirror["noted"] == ["accepted", "live"]


def test_the_live_note_names_who_marked_it_live_and_when(record, tracker):
    r1 = _file(record)
    _pass(record, tracker)
    _decide(record, r1, c.REQUEST_ACCEPTED, "d1", 5)
    _pass(record, tracker)
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_LIVE,
        c.REQUEST_ID_FIELD: r1,
        c.STANDING_FIELD: STANDING_RECEIVER,
    }
    record.append([_entry("dave", "l1", 10, body)])
    assert _pass(record, tracker) == 1
    accepted, live = (note for _url, note in tracker.notes)
    assert accepted == f"Accepted by carol at {(T0 + timedelta(minutes=5)).isoformat()}."
    assert live == f"Live by dave at {(T0 + timedelta(minutes=10)).isoformat()}."


def test_a_request_answered_before_its_first_pass_is_opened_and_noted(record, tracker):
    r1 = _file(record)
    _decide(record, r1, c.REQUEST_DECLINED, "d1", 5, reason="No beam time this week")
    assert _pass(record, tracker) == 2
    assert len(tracker.opened) == 1 and len(tracker.notes) == 1
    assert "No beam time this week" in tracker.notes[0][1]
    assert _pass(record, tracker) == 0


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------


def test_failure_is_recorded_and_retried(record, tracker):
    r1 = _file(record)
    tracker.error = TrackerError("facility/requests answered HTTP 502", status=502)
    assert _pass(record, tracker) == 1
    request = _request(record, r1)
    assert request.mirror == {
        "status": "failed",
        "url": None,
        "error": "facility/requests answered HTTP 502",
        "noted": [],
    }
    (event,) = _mirror_events(record)
    assert event.body[c.REQUEST_POSTED_FIELD] == "opened"
    assert event.body["status"] == "failed"

    tracker.error = None
    assert _pass(record, tracker) == 1
    assert len(tracker.opened) == 1
    assert _request(record, r1).mirror["status"] == "ok"
    assert _request(record, r1).mirror["url"] == "https://github.com/facility/requests/issues/1"


def test_a_failed_note_is_retried(record, tracker):
    r1 = _file(record)
    _pass(record, tracker)
    _decide(record, r1, c.REQUEST_ACCEPTED, "d1", 5)
    tracker.error = TrackerError("cannot reach facility/requests (ConnectError)")
    assert _pass(record, tracker) == 1
    mirrored = _request(record, r1).mirror
    assert mirrored["status"] == "failed" and mirrored["noted"] == []
    assert mirrored["url"] == "https://github.com/facility/requests/issues/1"

    tracker.error = None
    assert _pass(record, tracker) == 1
    assert len(tracker.opened) == 1 and len(tracker.notes) == 1
    assert _request(record, r1).mirror["noted"] == ["accepted"]


def test_many_failing_passes_leave_a_bounded_number_of_entries(record, tracker):
    _file(record, "r1")
    _file(record, "r2", minutes=1)
    tracker.error = TrackerError("facility/requests refused the token (HTTP 401)", status=401)
    for _ in range(25):
        _pass(record, tracker)
    assert len(_mirror_events(record)) == 2

    tracker.error = TrackerError("facility/requests did not answer within 10s")
    for _ in range(25):
        _pass(record, tracker)
    assert len(_mirror_events(record)) == 4


def test_a_pass_never_raises(record, tracker, monkeypatch):
    _file(record)

    def broken(*_args, **_kwargs):
        raise RuntimeError("backend gone")

    monkeypatch.setattr(record, "select", broken)
    assert _pass(record, tracker) == 0


def test_an_unexpected_tracker_error_is_recorded(record, tracker):
    r1 = _file(record)
    tracker.error = ValueError("odd")
    assert _pass(record, tracker) == 1
    assert _request(record, r1).mirror["status"] == "failed"


# ---------------------------------------------------------------------------
# Skips
# ---------------------------------------------------------------------------


def test_seeded_requests_are_skipped(record, tracker):
    _file(record, "s1", **{c.REQUEST_SEEDED_FIELD: True})
    assert _pass(record, tracker) == 0
    assert tracker.opened == []
    assert _mirror_events(record) == []


def test_feedback_born_problems_are_skipped(record, tracker):
    feedback = c.Entry(
        key=c.spool_key(ALICE, "fb1"),
        kind=c.KIND_FEEDBACK,
        ts=T0,
        identity=ALICE,
        body={
            "excerpt": "The orbit plot froze",
            "text": "The orbit plot froze",
            c.FEEDBACK_REQUEST_KIND_FIELD: "problem",
            c.STANDING_FIELD: STANDING_PERSON,
        },
    )
    record.append([feedback])
    # A filed Problem whose origin is Feedback is skipped the same way.
    _file(record, "p1", kind="problem", origin="feedback")
    _decide(record, c.spool_key(ALICE, "fb1"), c.REQUEST_ACCEPTED, "d1", 5)
    assert _pass(record, tracker) == 0
    assert tracker.opened == [] and tracker.notes == []
    assert _mirror_events(record) == []


# ---------------------------------------------------------------------------
# The real tracker client, and the service loop
# ---------------------------------------------------------------------------


def test_a_pass_through_the_tracker_client(record):
    posted: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        posted.append(req)
        return httpx.Response(
            201, json={"html_url": "https://github.com/facility/requests/issues/7"}
        )

    def factory(tracker: MirrorTracker, token: str) -> TrackerClient:
        return TrackerClient(
            tracker, token, client=httpx.Client(transport=httpx.MockTransport(handler))
        )

    r1 = _file(record)
    assert mirror.run_pass(record, SETTINGS, ENV, now=NOW, tracker_factory=factory) == 1
    assert len(posted) == 1
    assert posted[0].url.path == "/repos/facility/requests/issues"
    assert posted[0].headers["Authorization"] == "Bearer tok"
    assert _request(record, r1).mirror["url"] == "https://github.com/facility/requests/issues/7"


def test_run_passes_on_an_interval_until_cancelled(record, tracker):
    _file(record)
    calls: list[int] = []
    real = tracker.factory

    def counting(t: MirrorTracker, token: str) -> FakeTracker:
        calls.append(1)
        return real(t, token)

    async def drive() -> None:
        task = asyncio.create_task(
            mirror.run(record, SETTINGS, ENV, interval=0.01, tracker_factory=counting)
        )
        for _ in range(200):
            await asyncio.sleep(0.01)
            if len(calls) >= 3:
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(drive())
    assert len(calls) >= 3
    assert len(tracker.opened) == 1
