"""Retention keeps the entries of open requests (D9): which entries it spares.

The backend cases run on every backend in
``tests/agent_record/contract_suite/test_retention_requests.py``; these pin
:func:`osprey.agent_record.retention.spared_keys` (a request is spared while
open or closed inside the window, with the entries of the session it attached
up to its filing; a feedback entry is never spared, D6), the retention cutoff
kept in the record's state, and the transcript tailer's floor when that state
cannot be read.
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


def _filed(
    identity: str,
    name: str,
    day: int,
    kind: str = "access",
    standing=STANDING_PERSON,
    session: str | None = None,
):
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": kind,
        "title": name,
        "text": name,
        "origin": "form",
        "facts": {},
        c.STANDING_FIELD: standing,
    }
    if session is not None:
        body[c.REQUEST_SESSION_FIELD] = session
    return _entry(identity, name, c.KIND_REQUEST, day, body)


def _turn(identity: str, session: str, n: int, day: int, second: int) -> c.Entry:
    """A transcript entry of *session* at *second* past noon of *day*."""
    when = _at(day, second)
    return c.Entry(
        key=f"cc:{identity}:{session}:u{n}:0",
        kind=c.KIND_PROMPT,
        ts=when,
        identity=identity,
        body={"text": "q"},
        session_id=session,
        inserted_at=when,
    )


def _closed(identity: str, name: str, day: int, request_id, standing, cause: str) -> c.Entry:
    return _event(
        identity, name, day, c.REQUEST_CLOSED, request_id, standing, cause=cause, text="done"
    )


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


def test_open_requests_are_spared_whole(backend):
    entries = [
        _filed(ALICE, "w", 0),
        _event(CAROL, "w-reply", 1, c.REQUEST_REPLY, _key(ALICE, "w"), STANDING_RECEIVER, text="x"),
        _filed(ALICE, "a", 0),
        _event(ALICE, "a-reply", 2, c.REQUEST_REPLY, _key(ALICE, "a"), STANDING_PERSON, text="y"),
        _event(ALICE, "a-seen", 3, c.REQUEST_SEEN, _key(ALICE, "a"), STANDING_PERSON),
    ]
    assert _spared(backend, entries, today=60) == {e.key for e in entries}


@pytest.mark.parametrize(
    ("identity", "standing", "cause"),
    [
        (CAROL, STANDING_RECEIVER, "closed"),
        (ALICE, STANDING_PERSON, "withdrawn"),
    ],
    ids=["closed", "withdrawn"],
)
def test_a_request_closed_before_the_window_is_not_spared(backend, identity, standing, cause):
    entries = [
        _filed(ALICE, "x", 0),
        _closed(identity, "x-end", 10, _key(ALICE, "x"), standing, cause),
    ]
    # Closed on day 10; a 14-day window on day 25 starts at day 11.
    assert _spared(backend, entries, today=25) == set()


def test_a_request_closed_on_the_windows_first_day_is_spared(backend):
    entries = [
        _filed(ALICE, "x", 0),
        _closed(ALICE, "x-gone", 10, _key(ALICE, "x"), STANDING_PERSON, "withdrawn"),
    ]
    assert _spared(backend, entries, today=24) == {e.key for e in entries}


def test_a_notice_is_spared_until_it_expired_past_the_window(backend):
    old = _filed(CAROL, "n-old", 0, kind="notice", standing=STANDING_RECEIVER)
    young = _filed(CAROL, "n-young", 30, kind="notice", standing=STANDING_RECEIVER)
    # Day 50, window from day 36: the first expired on day 30, the second runs to day 60.
    assert _spared(backend, [old, young], today=50) == {young.key}


def test_a_feedback_entry_is_never_spared(backend):
    # A Problem files through the requests route (D6): a feedback entry stamped the
    # old way is plain feedback to retention.
    stamped = _entry(
        ALICE,
        "p",
        c.KIND_FEEDBACK,
        0,
        {"excerpt": "e", "text": "t", "request_kind": "problem", c.STANDING_FIELD: STANDING_PERSON},
    )
    plain = _entry(ALICE, "f", c.KIND_FEEDBACK, 0, {"excerpt": "e", "text": "t"})
    assert _spared(backend, [stamped, plain], today=60) == set()


def test_an_open_request_spares_its_session_up_to_filed_at(backend):
    filed = _filed(ALICE, "w", 3, session="s1")  # filed at day 3, second 5
    before = [_turn(ALICE, "s1", 1, 0, 0), _turn(ALICE, "s1", 2, 3, 5)]
    after = [_turn(ALICE, "s1", 3, 3, 6), _turn(ALICE, "s1", 4, 9, 0)]
    other = _turn(ALICE, "s2", 1, 0, 0)
    spared = _spared(backend, [filed, *before, *after, other], today=60)
    # Up to and including filed_at; later turns of that session and other sessions are not.
    assert spared == {filed.key} | {e.key for e in before}


def test_the_latest_filing_bounds_a_session_attached_twice(backend):
    early = _filed(ALICE, "a", 2, session="s1")
    late = _filed(ALICE, "b", 5, session="s1")
    turns = [_turn(ALICE, "s1", 1, 1, 0), _turn(ALICE, "s1", 2, 4, 0), _turn(ALICE, "s1", 3, 6, 0)]
    spared = _spared(backend, [early, late, *turns], today=60)
    assert spared == {early.key, late.key, turns[0].key, turns[1].key}


def test_a_closed_requests_session_is_not_spared_past_the_window(backend):
    closed = [
        _filed(ALICE, "x", 3, session="s1"),
        _closed(CAROL, "x-end", 10, _key(ALICE, "x"), STANDING_RECEIVER, "closed"),
    ]
    turn = _turn(ALICE, "s1", 1, 1, 0)
    assert _spared(backend, [*closed, turn], today=25) == set()
    # Closed inside the window: the attached session stays with the request.
    assert _spared(backend, [], today=24) == {e.key for e in closed} | {turn.key}


def test_a_notice_attaches_no_session(backend):
    notice = _filed(CAROL, "n", 3, kind="notice", standing=STANDING_RECEIVER, session="s1")
    turn = _turn(CAROL, "s1", 1, 1, 0)
    assert _spared(backend, [notice, turn], today=10) == {notice.key}


def test_events_naming_no_kept_request_are_not_spared(backend):
    kept = _filed(ALICE, "w", 0)
    entries = [
        kept,
        # An event its author had no right to write still belongs to the request.
        _closed(ALICE, "w-self", 1, kept.key, STANDING_PERSON, "lifted"),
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
