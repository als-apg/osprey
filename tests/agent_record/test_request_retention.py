"""Retention keeps the entries of open requests (D9): which entries it spares.

The backend cases run on every backend in
``tests/agent_record/contract_suite/test_retention_requests.py``; these pin
:func:`osprey.agent_record.retention.spared_keys` (a request is open while
waiting or accepted; live, declined, withdrawn and an expired Notice are
closed), the retention cutoff kept in the record's state, and the transcript
tailer's floor when that state cannot be read.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from osprey.agent_record import contract as c
from osprey.agent_record import retention, scheduler
from osprey.agent_record.backends.embedded import EmbeddedBackend
from osprey.agent_record.ingest.tailer import TranscriptTailer
from osprey.requests.state import STANDING_PERSON, STANDING_RECEIVER

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
ALICE = "alice"
CAROL = "carol"


def _at(day: int, second: int = 0) -> datetime:
    return T0 + timedelta(days=day, seconds=second)


def _entry(identity: str, name: str, kind: str, day: int, body: dict) -> c.Entry:
    when = _at(day, 5)
    return c.Entry(
        key=c.spool_key(identity, name),
        kind=kind,
        ts=when,
        identity=identity,
        body=body,
        inserted_at=when,
    )


def _filed(identity: str, name: str, day: int, kind: str = "access", standing=STANDING_PERSON):
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": kind,
        "title": name,
        "text": name,
        "origin": "form",
        "facts": {},
        c.STANDING_FIELD: standing,
    }
    return _entry(identity, name, c.KIND_REQUEST, day, body)


def _event(identity: str, name: str, day: int, event: str, request_id, standing, **extra):
    body = {
        c.REQUEST_EVENT_FIELD: event,
        c.REQUEST_ID_FIELD: request_id,
        c.STANDING_FIELD: standing,
        **extra,
    }
    return _entry(identity, name, c.KIND_REQUEST, day, body)


def _key(identity: str, name: str) -> str:
    return c.spool_key(identity, name)


@pytest.fixture
def backend(tmp_path: Path):
    with EmbeddedBackend(tmp_path / "record.duckdb") as store:
        yield store


def _spared(backend, entries: list[c.Entry], today: int, retention_days: int = 14) -> set[str]:
    backend.append(entries)
    window = _at(today).date() - timedelta(days=retention_days)
    return set(retention.spared_keys(backend, _at(today), window))


def test_waiting_and_accepted_requests_are_spared_whole(backend):
    entries = [
        _filed(ALICE, "w", 0),
        _event(CAROL, "w-reply", 1, c.REQUEST_REPLY, _key(ALICE, "w"), STANDING_RECEIVER, text="x"),
        _filed(ALICE, "a", 0),
        _event(
            CAROL, "a-ok", 2, c.REQUEST_ACCEPTED, _key(ALICE, "a"), STANDING_RECEIVER, reason="y"
        ),
        _event(ALICE, "a-seen", 3, c.REQUEST_SEEN, _key(ALICE, "a"), STANDING_PERSON),
    ]
    assert _spared(backend, entries, today=60) == {e.key for e in entries}


@pytest.mark.parametrize(
    "event",
    [c.REQUEST_LIVE, c.REQUEST_DECLINED],
)
def test_a_request_closed_before_the_window_is_not_spared(backend, event):
    entries = [
        _filed(ALICE, "x", 0),
        _event(CAROL, "x-end", 10, event, _key(ALICE, "x"), STANDING_RECEIVER, reason="r"),
    ]
    if event == c.REQUEST_LIVE:
        # A request goes live only once it was accepted; accepted alone it stays open.
        entries.append(
            _event(CAROL, "x-ok", 5, c.REQUEST_ACCEPTED, _key(ALICE, "x"), STANDING_RECEIVER)
        )
    # Closed on day 10; a 14-day window on day 25 starts at day 11.
    assert _spared(backend, entries, today=25) == set()


def test_a_request_closed_on_the_windows_first_day_is_spared(backend):
    entries = [
        _filed(ALICE, "x", 0),
        _event(ALICE, "x-gone", 10, c.REQUEST_WITHDRAWN, _key(ALICE, "x"), STANDING_PERSON),
    ]
    assert _spared(backend, entries, today=24) == {e.key for e in entries}


def test_a_notice_is_spared_until_it_expired_past_the_window(backend):
    old = _filed(CAROL, "n-old", 0, kind="notice", standing=STANDING_RECEIVER)
    young = _filed(CAROL, "n-young", 30, kind="notice", standing=STANDING_RECEIVER)
    # Day 50, window from day 36: the first expired on day 30, the second runs to day 60.
    assert _spared(backend, [old, young], today=50) == {young.key}


def test_a_problem_from_feedback_is_spared_and_plain_feedback_is_not(backend):
    problem = _entry(
        ALICE,
        "p",
        c.KIND_FEEDBACK,
        0,
        {
            "excerpt": "e",
            "text": "t",
            "context": "big",
            c.FEEDBACK_REQUEST_KIND_FIELD: "problem",
            c.STANDING_FIELD: STANDING_PERSON,
        },
    )
    plain = _entry(ALICE, "f", c.KIND_FEEDBACK, 0, {"excerpt": "e", "text": "t"})
    assert _spared(backend, [problem, plain], today=60) == {problem.key}


def test_events_naming_no_kept_request_are_not_spared(backend):
    kept = _filed(ALICE, "w", 0)
    entries = [
        kept,
        # An event its author had no right to write still belongs to the request.
        _event(ALICE, "w-self", 1, c.REQUEST_ACCEPTED, kept.key, STANDING_PERSON, reason="me"),
        _event(CAROL, "orphan", 1, c.REQUEST_REPLY, _key(ALICE, "nope"), STANDING_RECEIVER),
        _event(CAROL, "odd", 1, c.REQUEST_REPLY, {"not": "an id"}, STANDING_RECEIVER),
    ]
    assert _spared(backend, entries, today=60) == {kept.key, _key(ALICE, "w-self")}


# --- the cutoff kept in state -------------------------------------------------------------


class _State:
    def __init__(self, value=None, *, fail: bool = False):
        self.value = value
        self.fail = fail

    def get_state(self, name):
        assert name == c.RETENTION_STATE
        if self.fail:
            raise c.RecordBackendUnavailable("down")
        return self.value


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ({c.RETENTION_BEFORE_FIELD: "2026-01-20"}, date(2026, 1, 20)),
        ({c.RETENTION_BEFORE_FIELD: "garbage"}, None),
        ({c.RETENTION_BEFORE_FIELD: 7}, None),
        ({}, None),
    ],
)
def test_the_kept_cutoff_reads_back_or_counts_as_none(value, expected):
    assert c.retained_before(_State(value)) == expected


def test_the_oldest_whole_day_is_never_before_the_cutoff():
    state = _State({c.RETENTION_BEFORE_FIELD: "2026-01-20"})
    assert c.oldest_whole_day(None, state) is None
    assert c.oldest_whole_day(date(2026, 1, 2), state) == date(2026, 1, 20)
    assert c.oldest_whole_day(date(2026, 2, 2), state) == date(2026, 2, 2)
    assert c.oldest_whole_day(date(2026, 1, 2), _State()) == date(2026, 1, 2)


def test_retention_keeps_its_cutoff_and_the_scheduled_jobs_spare_open_requests(backend, tmp_path):
    root = tmp_path / "archive"
    root.mkdir(mode=0o700)
    waiting = _filed(ALICE, "w", 0)
    other = _entry(ALICE, "f", c.KIND_FEEDBACK, 0, {"text": "t"})
    backend.append([waiting, other])

    scheduler.run_jobs(backend, _at(30), archive_root=root, retention_days=14)

    assert {row.key for row in backend.select(c.ScopeFilter(), c.Query())} == {waiting.key}
    assert c.retained_before(backend) == _at(16).date()


class _StateDown:
    """A record whose health answers but whose state cannot be read."""

    def __init__(self, inner):
        self.inner = inner

    def append(self, entries):
        return self.inner.append(entries)

    def health(self):
        return self.inner.health()

    def get_state(self, name):
        if name == c.RETENTION_STATE:
            raise c.RecordBackendUnavailable("state down")
        return self.inner.get_state(name)

    def put_state(self, name, value):
        self.inner.put_state(name, value)

    def count_state(self, prefix, since=None):
        return self.inner.count_state(prefix, since)


def test_the_tailer_keeps_its_floor_when_the_cutoff_cannot_be_read(backend):
    backend.append([_filed(ALICE, "w", 0)])
    backend.put_state(c.RETENTION_STATE, {c.RETENTION_BEFORE_FIELD: _at(20).date().isoformat()})
    tailer = TranscriptTailer(backend, {}, {}, retention_days=14)
    now = _at(40)
    floor = tailer._retention_floor(now)
    assert floor == datetime.combine(_at(20).date(), datetime.min.time(), tzinfo=UTC)

    tailer.backend = _StateDown(backend)
    # Unknown: the last known floor stays rather than widening to day 0.
    assert tailer._retention_floor(now + timedelta(days=1)) == floor
