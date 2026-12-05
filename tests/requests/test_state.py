"""What a request is: the fold of its entries.

Pins D2 (an event counts only when its author's stamped standing allowed it;
the host has a receiver's rights; a ``mirror`` event counts only from the record
service's own identity), D3 (every entry of a request is collected first; the
earliest authorised outcome by arrival order stands; the thread and every time
follow the entries' own times), D4 (a feedback entry is a filing only when it is
stamped ``request_kind``, and the fold reads none of its heavy fields), D10
(duplicates per kind) and D17 (a Notice closes 30 days after it was posted).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from osprey.agent_record.contract import (
    KIND_FEEDBACK,
    KIND_REQUEST,
    RECORD_SERVICE_IDENTITY,
    Entry,
    record_service_key,
    spool_key,
)
from osprey.requests import state as st

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
NOW = T0 + timedelta(days=1)

ALICE = "alice"  # a person
BOB = "bob"  # another person
CAROL = "carol"  # a receiver
DAVE = "dave"  # a second receiver
HOST = "host"  # the host identity
CARD = "card-shared"  # a shared card: no standing

_counter = iter(range(1, 10_000))


def _entry(
    identity: str,
    body: Mapping[str, Any],
    *,
    at: datetime,
    arrived: datetime | None = None,
    kind: str = KIND_REQUEST,
    key: str | None = None,
) -> Entry:
    return Entry(
        key=key or spool_key(identity, f"e{next(_counter)}"),
        kind=kind,
        ts=at,
        identity=identity,
        body=body,
        inserted_at=arrived or at,
    )


def filed(
    identity: str,
    standing: str | None,
    *,
    kind: str = "access",
    at: datetime = T0,
    arrived: datetime | None = None,
    **extra: Any,
) -> Entry:
    body: dict[str, Any] = {
        "event": "filed",
        "kind": kind,
        "title": f"{kind} please",
        "text": "details",
        "origin": "form",
        "facts": {"tool": "write_channel"},
    }
    if standing is not None:
        body["standing"] = standing
    body.update(extra)
    return _entry(identity, body, at=at, arrived=arrived)


def event(
    request: Entry | str,
    name: str,
    identity: str,
    standing: str | None,
    *,
    at: datetime,
    arrived: datetime | None = None,
    **extra: Any,
) -> Entry:
    rid = request if isinstance(request, str) else request.key
    body: dict[str, Any] = {"event": name, "request_id": rid}
    if standing is not None:
        body["standing"] = standing
    body.update(extra)
    if name in ("mirror", "change") and identity == RECORD_SERVICE_IDENTITY:
        return _entry(
            identity,
            body,
            at=at,
            arrived=arrived,
            key=record_service_key(f"m{next(_counter)}"),
        )
    return _entry(identity, body, at=at, arrived=arrived)


def at(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


def fold_one(*entries: Entry, now: datetime = NOW) -> st.Request:
    folded = st.fold(entries, now=now)
    assert len(folded) == 1, folded
    return next(iter(folded.values()))


# -- vocabulary ----------------------------------------------------------------


def test_kinds_states_standings_spellings():
    assert st.KINDS == (
        "publish",
        "access",
        "machine_data",
        "environment",
        "problem",
        "agent",
        "notice",
    )
    assert st.STATES == ("waiting", "accepted", "live", "declined", "withdrawn", "closed")
    assert st.STANDINGS == ("person", "receiver", "host")
    assert st.RECORD_SERVICE_IDENTITY == RECORD_SERVICE_IDENTITY


# -- state paths ---------------------------------------------------------------


def test_filed_request_is_waiting_with_its_fields():
    f = filed(
        ALICE,
        "person",
        kind="machine_data",
        subject_key="SR:BPM1",
        client_token="tok-1",
        facts={"channel": "SR:BPM1", "attempted_value": 3.5},
        origin="limits",
    )
    r = fold_one(f)
    assert r.id == f.key
    assert r.kind == "machine_data"
    assert r.title == "machine_data please"
    assert r.text == "details"
    assert r.sender == ALICE
    assert r.filed_at == T0
    assert r.origin == "limits"
    assert dict(r.facts) == {"channel": "SR:BPM1", "attempted_value": 3.5}
    assert r.subject_key == "SR:BPM1"
    assert r.client_token == "tok-1"
    assert r.state == "waiting"
    assert (r.decided_by, r.decided_at, r.reason, r.closed_at) == (None, None, None, None)
    assert r.thread == ()
    assert r.mirror is None
    assert r.seeded is False


def test_accepted():
    f = filed(ALICE, "person")
    r = fold_one(f, event(f, "accepted", CAROL, "receiver", at=at(5), reason="ok"))
    assert r.state == "accepted"
    assert (r.decided_by, r.decided_at, r.reason) == (CAROL, at(5), "ok")
    assert r.closed_at is None


def test_declined():
    f = filed(ALICE, "person")
    r = fold_one(f, event(f, "declined", CAROL, "receiver", at=at(5), reason="not now"))
    assert r.state == "declined"
    assert (r.decided_by, r.decided_at, r.reason, r.closed_at) == (CAROL, at(5), "not now", at(5))


def test_accepted_then_live():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "accepted", CAROL, "receiver", at=at(5), reason="ok"),
        event(f, "live", DAVE, "receiver", at=at(9)),
    )
    assert r.state == "live"
    assert (r.decided_by, r.decided_at, r.reason) == (CAROL, at(5), "ok")
    assert r.closed_at == at(9)
    assert (r.live_by, r.live_cause) == (DAVE, None)


def test_the_first_live_names_who_and_why():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "accepted", CAROL, "receiver", at=at(5)),
        event(f, "live", DAVE, "receiver", at=at(12)),
        event(f, "live", "builder", "host", at=at(9), cause=st.LIVE_CAUSE_LIMITS),
    )
    assert (r.closed_at, r.live_by, r.live_cause) == (at(9), "builder", st.LIVE_CAUSE_LIMITS)


def test_a_request_that_is_not_live_names_no_live_author():
    f = filed(ALICE, "person")
    r = fold_one(f, event(f, "accepted", CAROL, "receiver", at=at(5)))
    assert (r.live_by, r.live_cause) == (None, None)


def test_live_without_acceptance_is_ignored():
    f = filed(ALICE, "person")
    r = fold_one(f, event(f, "live", CAROL, "receiver", at=at(5)))
    assert r.state == "waiting"


def test_live_from_a_person_is_ignored():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "accepted", CAROL, "receiver", at=at(5)),
        event(f, "live", ALICE, "person", at=at(9)),
    )
    assert r.state == "accepted"


def test_sender_withdraws_waiting_request():
    f = filed(ALICE, "person")
    r = fold_one(f, event(f, "withdrawn", ALICE, "person", at=at(3)))
    assert r.state == "withdrawn"
    assert (r.decided_by, r.decided_at, r.closed_at) == (ALICE, at(3), at(3))


def test_withdrawal_by_someone_else_is_ignored():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "withdrawn", BOB, "person", at=at(3)),
        event(f, "withdrawn", CAROL, "receiver", at=at(4)),
    )
    assert r.state == "waiting"


def test_withdrawal_after_acceptance_does_not_stand():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "accepted", CAROL, "receiver", at=at(3)),
        event(f, "withdrawn", ALICE, "person", at=at(4)),
    )
    assert r.state == "accepted"


def test_host_decides_with_a_receivers_rights():
    f = filed(ALICE, "person")
    r = fold_one(f, event(f, "declined", HOST, "host", at=at(3), reason="no", via="host"))
    assert r.state == "declined"
    assert r.decided_by == HOST


def test_seeded_mark():
    r = fold_one(filed(ALICE, "person", seeded=True, origin="scenario"))
    assert r.seeded is True
    assert r.origin == "scenario"


# -- authority (D2) ------------------------------------------------------------


def test_forged_notice_from_a_non_receiver_is_ignored():
    assert st.fold([filed(ALICE, "person", kind="notice")], now=NOW) == {}


def test_notice_from_receiver_and_host():
    folded = st.fold(
        [filed(CAROL, "receiver", kind="notice"), filed(HOST, "host", kind="notice", at=at(1))],
        now=NOW,
    )
    assert sorted(r.sender for r in folded.values()) == [CAROL, HOST]
    assert {r.state for r in folded.values()} == {"waiting"}


def test_sender_accepting_their_own_request_is_ignored():
    f = filed(ALICE, "person")
    r = fold_one(f, event(f, "accepted", ALICE, "person", at=at(1)))
    assert r.state == "waiting"
    assert r.decided_by is None


@pytest.mark.parametrize("standing", [None, "bogus"])
def test_filing_from_a_non_person_is_ignored(standing):
    assert st.fold([filed(CARD, standing)], now=NOW) == {}


def test_filing_of_an_unknown_kind_is_ignored():
    assert st.fold([filed(ALICE, "person", kind="coffee")], now=NOW) == {}


def test_events_for_an_unknown_request_are_ignored():
    stray = event(spool_key(ALICE, "nope"), "accepted", CAROL, "receiver", at=at(1))
    assert st.fold([stray], now=NOW) == {}


def test_mirror_event_from_a_login_is_ignored():
    f = filed(ALICE, "person")
    forged = event(f, "mirror", CAROL, "receiver", at=at(1), status="ok", posted="opened", url="x")
    r = fold_one(f, forged)
    assert r.mirror is None


# -- ordering (D3) -------------------------------------------------------------


def test_late_second_decision_is_ignored():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "declined", DAVE, "receiver", at=at(4), arrived=at(6), reason="late"),
        event(f, "accepted", CAROL, "receiver", at=at(5), arrived=at(5), reason="first"),
    )
    # Arrival decides the outcome, not the event's own time.
    assert r.state == "accepted"
    assert (r.decided_by, r.reason, r.decided_at) == (CAROL, "first", at(5))


def test_unauthorised_earlier_outcome_does_not_block_the_authorised_one():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "accepted", BOB, "person", at=at(1)),
        event(f, "declined", CAROL, "receiver", at=at(2), reason="no"),
    )
    assert r.state == "declined"


def test_decision_and_reply_before_their_filing_are_kept():
    f = filed(ALICE, "person", at=at(0), arrived=at(10))
    decision = event(f, "accepted", CAROL, "receiver", at=at(5), arrived=at(6))
    reply = event(f, "reply", CAROL, "receiver", at=at(4), arrived=at(7), text="on it")
    # The fold sees them before the filing.
    r = fold_one(decision, reply, f)
    assert r.state == "accepted"
    assert [m.text for m in r.thread] == ["on it"]


def test_thread_follows_entry_times_not_arrival():
    f = filed(ALICE, "person")
    later = event(f, "reply", ALICE, "person", at=at(9), arrived=at(10), text="second")
    earlier = event(f, "reply", CAROL, "receiver", at=at(3), arrived=at(20), text="first")
    r = fold_one(f, later, earlier)
    assert [(m.author, m.at, m.text) for m in r.thread] == [
        (CAROL, at(3), "first"),
        (ALICE, at(9), "second"),
    ]


# -- thread ----------------------------------------------------------------------


def test_host_reply_carries_via():
    f = filed(ALICE, "person")
    r = fold_one(f, event(f, "reply", HOST, "host", at=at(2), text="from the host", via="host"))
    assert r.thread == (st.Message(author=HOST, at=at(2), text="from the host", via="host"),)


def test_reply_after_an_answer_is_kept():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "declined", CAROL, "receiver", at=at(2), reason="no"),
        event(f, "reply", ALICE, "person", at=at(3), text="why?"),
    )
    assert r.state == "declined"
    assert [m.text for m in r.thread] == ["why?"]


def test_reply_by_a_stranger_is_ignored():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "reply", BOB, "person", at=at(2), text="me too"),
        event(f, "reply", CARD, None, at=at(3), text="spam"),
    )
    assert r.thread == ()


def test_seen_events_do_not_change_the_request():
    f = filed(ALICE, "person")
    r = fold_one(f, event(f, "seen", CAROL, "receiver", at=at(2)))
    assert r.state == "waiting"
    assert r.thread == ()


# -- feedback filings (D4) -------------------------------------------------------


class _LightOnly(Mapping[str, Any]):
    """A feedback body whose heavy fields fail the test when read."""

    HEAVY = ("context", "scrollback", "refs")

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> Any:
        if key in self.HEAVY:
            raise AssertionError(f"the fold read the heavy field {key!r}")
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def feedback(identity: str, *, stamped: bool, standing: str | None = "person") -> Entry:
    body: dict[str, Any] = {
        "id": "fb1",
        "identity": identity,
        "created_at": T0.isoformat(),
        "channel": "record",
        "excerpt": "the orbit plot is blank",
        "text": "the orbit plot is blank since this morning",
        "context": "HEAVY",
        "scrollback": "HEAVY",
        "refs": ["HEAVY"],
    }
    if stamped:
        body["request_kind"] = "problem"
    if standing is not None:
        body["standing"] = standing
    return _entry(identity, _LightOnly(body), at=T0, kind=KIND_FEEDBACK)


def test_stamped_feedback_is_a_problem_filing():
    fb = feedback(ALICE, stamped=True)
    r = fold_one(fb)
    assert r.id == fb.key
    assert r.kind == "problem"
    assert r.origin == "feedback"
    assert r.sender == ALICE
    assert r.title == "the orbit plot is blank"
    assert r.text == "the orbit plot is blank since this morning"
    assert r.subject_key is None
    assert r.state == "waiting"


def test_stamped_feedback_without_its_text_falls_back_to_the_excerpt():
    body = {"excerpt": "short", "request_kind": "problem", "standing": "person"}
    r = fold_one(_entry(ALICE, body, at=T0, kind=KIND_FEEDBACK))
    assert (r.title, r.text) == ("short", "short")


def test_unstamped_feedback_is_not_a_request():
    assert st.fold([feedback(ALICE, stamped=False)], now=NOW) == {}


def test_stamped_feedback_from_a_non_person_is_not_a_request():
    assert st.fold([feedback(CARD, stamped=True, standing=None)], now=NOW) == {}


def test_feedback_stamped_with_another_kind_is_not_a_request():
    body = {"excerpt": "x", "request_kind": "notice", "standing": "receiver"}
    assert st.fold([_entry(CAROL, body, at=T0, kind=KIND_FEEDBACK)], now=NOW) == {}


def test_problem_from_feedback_takes_decisions():
    fb = feedback(ALICE, stamped=True)
    r = fold_one(fb, event(fb, "accepted", CAROL, "receiver", at=at(2)))
    assert r.state == "accepted"


def test_other_kinds_are_ignored():
    other = _entry(
        ALICE, {"event": "filed", "kind": "access", "standing": "person"}, at=T0, kind="audit"
    )
    assert st.fold([other], now=NOW) == {}


# -- Notices (D17) ---------------------------------------------------------------


def test_notice_withdrawn_by_a_second_receiver():
    n = filed(CAROL, "receiver", kind="notice")
    r = fold_one(n, event(n, "withdrawn", DAVE, "receiver", at=at(5)))
    assert r.state == "withdrawn"
    assert (r.decided_by, r.closed_at) == (DAVE, at(5))


def test_notice_withdrawn_by_the_host():
    n = filed(CAROL, "receiver", kind="notice")
    r = fold_one(n, event(n, "withdrawn", HOST, "host", at=at(5)))
    assert r.state == "withdrawn"


def test_notice_withdrawal_by_a_person_is_ignored():
    n = filed(CAROL, "receiver", kind="notice")
    r = fold_one(n, event(n, "withdrawn", ALICE, "person", at=at(5)))
    assert r.state == "waiting"


def test_notice_withdrawal_by_its_sender_who_lost_the_receiver_flag_is_ignored():
    n = filed(CAROL, "receiver", kind="notice")
    r = fold_one(n, event(n, "withdrawn", CAROL, "person", at=at(5)))
    assert r.state == "waiting"


def test_notice_takes_no_decision():
    n = filed(CAROL, "receiver", kind="notice")
    r = fold_one(
        n,
        event(n, "accepted", DAVE, "receiver", at=at(1)),
        event(n, "declined", DAVE, "receiver", at=at(2), reason="x"),
        event(n, "live", DAVE, "receiver", at=at(3)),
    )
    assert r.state == "waiting"
    assert r.decided_by is None


def test_notice_closes_thirty_days_after_posting():
    n = filed(CAROL, "receiver", kind="notice")
    just_before = T0 + st.NOTICE_LIFETIME - timedelta(seconds=1)
    assert fold_one(n, now=just_before).state == "waiting"
    r = fold_one(n, now=T0 + st.NOTICE_LIFETIME)
    assert r.state == "closed"
    assert r.closed_at == T0 + timedelta(days=30)


def test_notice_withdrawn_before_expiry_stays_withdrawn():
    n = filed(CAROL, "receiver", kind="notice")
    r = fold_one(n, event(n, "withdrawn", DAVE, "receiver", at=at(5)), now=T0 + timedelta(days=90))
    assert r.state == "withdrawn"


def test_notice_withdrawn_after_expiry_reads_closed():
    n = filed(CAROL, "receiver", kind="notice")
    late = T0 + timedelta(days=31)
    r = fold_one(n, event(n, "withdrawn", DAVE, "receiver", at=late), now=T0 + timedelta(days=40))
    assert r.state == "closed"
    assert r.closed_at == T0 + timedelta(days=30)


def test_waiting_request_never_expires():
    r = fold_one(filed(ALICE, "person"), now=T0 + timedelta(days=400))
    assert r.state == "waiting"


# -- mirror ------------------------------------------------------------------------


def mirror(f: Entry, minutes: int, **body: Any) -> Entry:
    return event(f, "mirror", RECORD_SERVICE_IDENTITY, None, at=at(minutes), **body)


def test_mirror_opened_and_noted_outcomes():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        mirror(f, 1, status="ok", posted="opened", url="https://t/1"),
        event(f, "accepted", CAROL, "receiver", at=at(2)),
        mirror(f, 3, status="ok", posted="accepted", url="https://t/1"),
        event(f, "live", CAROL, "receiver", at=at(4)),
        mirror(f, 5, status="failed", posted="live", error="HTTP 502"),
    )
    assert r.mirror == {
        "status": "failed",
        "url": "https://t/1",
        "error": "HTTP 502",
        "noted": ["accepted"],
    }


def test_mirror_retry_after_failure_reads_ok():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        mirror(f, 1, status="failed", posted="opened", error="timeout"),
        mirror(f, 2, status="ok", posted="opened", url="https://t/9"),
    )
    assert r.mirror == {"status": "ok", "url": "https://t/9", "error": None, "noted": []}


def test_mirror_notes_an_outcome_once():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        mirror(f, 1, status="ok", posted="opened", url="u"),
        mirror(f, 2, status="ok", posted="declined"),
        mirror(f, 3, status="ok", posted="declined"),
    )
    assert r.mirror["noted"] == ["declined"]


# -- change (D34) ----------------------------------------------------------------


def change(f: Entry, minutes: int, **body: Any) -> Entry:
    return event(f, "change", RECORD_SERVICE_IDENTITY, None, at=at(minutes), **body)


NO_CHANGE = {
    "prepared": None,
    "field": None,
    "old": None,
    "new": None,
    "skipped": None,
    "held_by": None,
    "closed": None,
    "error": None,
}


def test_no_change_event_folds_to_none():
    assert fold_one(filed(ALICE, "person", kind="machine_data")).change is None


def test_a_prepared_change_after_a_failure():
    f = filed(ALICE, "person", kind="machine_data")
    r = fold_one(
        f,
        change(f, 1, error="cannot reach acme/machine (ConnectError)"),
        change(f, 2, prepared="https://f/pull/1", field="max_value", old=12.0, new=14),
    )
    assert r.change == {
        **NO_CHANGE,
        "prepared": "https://f/pull/1",
        "field": "max_value",
        "old": 12.0,
        "new": 14,
    }


def test_the_last_failure_shows_until_an_attempt_succeeds():
    f = filed(ALICE, "person", kind="machine_data")
    first = change(f, 1, error="HTTP 502")
    second = change(f, 2, error="HTTP 401")
    assert fold_one(f, first, second).change == {**NO_CHANGE, "error": "HTTP 401"}


def test_skipped_and_closed_fold_once_and_never_alter_the_state():
    f = filed(ALICE, "person", kind="machine_data")
    r = fold_one(
        f,
        change(f, 1, prepared="u", field="min_value", old=0, new=-3),
        event(f, "declined", CAROL, "receiver", at=at(2), reason="no"),
        change(f, 3, error="HTTP 503"),
        change(f, 4, closed="closed"),
        change(f, 5, closed="was_merged"),
    )
    assert r.state == "declined" and r.decided_by == CAROL and r.reason == "no"
    assert r.change["closed"] == "closed"
    assert r.change["error"] is None


def test_the_last_skip_stands_with_its_holder():
    """A skip for a held channel is retried; the retry's skip replaces it."""
    f = filed(ALICE, "person", kind="machine_data")
    held = change(f, 1, skipped="already prepared by request r1", held_by="r1")
    s = fold_one(f, held)
    assert s.state == "waiting"
    assert s.change == {**NO_CHANGE, "skipped": "already prepared by request r1", "held_by": "r1"}

    t = fold_one(f, held, change(f, 2, skipped="the limits already admit 13.0"))
    assert t.change == {**NO_CHANGE, "skipped": "the limits already admit 13.0"}

    u = fold_one(f, held, change(f, 2, prepared="u", field="max_value", old=12, new=15))
    assert (u.change["prepared"], u.change["held_by"]) == ("u", "r1")


def test_the_first_prepared_change_stands():
    f = filed(ALICE, "person", kind="machine_data")
    r = fold_one(
        f,
        change(f, 1, prepared="first", field="max_value", old=1, new=2),
        change(f, 2, prepared="second", field="min_value", old=0, new=-1),
    )
    assert (r.change["prepared"], r.change["field"]) == ("first", "max_value")


@pytest.mark.parametrize(
    ("identity", "standing"),
    [(CAROL, "receiver"), (ALICE, "person"), ("host", "host")],
)
def test_a_change_event_from_anyone_but_the_record_service_is_ignored(identity, standing):
    f = filed(ALICE, "person", kind="machine_data")
    forged = event(f, "change", identity, standing, at=at(1), prepared="https://evil/pull/1")
    r = fold_one(f, forged)
    assert r.change is None
    assert r.state == "waiting"


def test_change_values_of_the_wrong_type_are_dropped():
    f = filed(ALICE, "person", kind="machine_data")
    r = fold_one(f, change(f, 1, prepared="u", field=3, old="12", new=True, closed=7))
    assert r.change == {**NO_CHANGE, "prepared": "u"}


# -- duplicate_of (D10) ------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "subject_key"),
    [
        ("machine_data", "SR:BPM1"),
        ("publish", "push-42"),
        ("access", "write_channel:readonly_run"),
        ("environment", "pip_install:tier_never"),
        ("agent", "turn-7"),
    ],
)
def test_duplicate_of_per_keyed_kind(kind, subject_key):
    waiting = filed(ALICE, "person", kind=kind, subject_key=subject_key)
    other_sender = filed(BOB, "person", kind=kind, subject_key=subject_key)
    requests = st.fold([waiting, other_sender], now=NOW).values()
    dup = st.duplicate_of(requests, ALICE, kind, subject_key)
    assert dup is not None and dup.id == waiting.key
    assert st.duplicate_of(requests, ALICE, kind, subject_key + "-x") is None
    other_kind = "access" if kind != "access" else "publish"
    assert st.duplicate_of(requests, ALICE, other_kind, subject_key) is None
    assert st.duplicate_of(requests, CAROL, kind, subject_key) is None


@pytest.mark.parametrize("kind", ["problem", "notice", "access"])
def test_no_subject_key_is_never_a_duplicate(kind):
    standing = "receiver" if kind == "notice" else "person"
    sender = CAROL if kind == "notice" else ALICE
    requests = st.fold([filed(sender, standing, kind=kind)], now=NOW).values()
    assert st.duplicate_of(requests, sender, kind, None) is None


def test_notice_is_never_a_duplicate_even_with_a_key():
    requests = st.fold([filed(CAROL, "receiver", kind="notice", subject_key="k")], now=NOW)
    assert st.duplicate_of(requests.values(), CAROL, "notice", "k") is None


def test_answered_request_is_not_a_duplicate():
    f = filed(ALICE, "person", kind="machine_data", subject_key="SR:BPM1")
    requests = st.fold(
        [f, event(f, "declined", CAROL, "receiver", at=at(1), reason="no")], now=NOW
    ).values()
    assert st.duplicate_of(requests, ALICE, "machine_data", "SR:BPM1") is None


# -- unread_for --------------------------------------------------------------------


def seen(f: Entry, who: str, minutes: int) -> Entry:
    return event(f, "seen", who, "person", at=at(minutes))


def test_unread_for_a_receiver_until_opened():
    f = filed(ALICE, "person")
    r = fold_one(f)
    assert st.unread_for(r, CAROL, []) is True
    assert st.unread_for(r, CAROL, [seen(f, CAROL, 1)]) is False


def test_own_waiting_request_is_not_unread_for_its_sender():
    f = filed(ALICE, "person")
    assert st.unread_for(fold_one(f), ALICE, []) is False


def test_answer_marks_unread_for_the_sender_until_opened():
    f = filed(ALICE, "person")
    r = fold_one(f, event(f, "accepted", CAROL, "receiver", at=at(5)))
    assert st.unread_for(r, ALICE, [seen(f, ALICE, 1)]) is True
    assert st.unread_for(r, ALICE, [seen(f, ALICE, 6)]) is False


def test_senders_reply_marks_unread_for_a_receiver_who_had_seen_it():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "declined", CAROL, "receiver", at=at(2), reason="no"),
        event(f, "reply", ALICE, "person", at=at(8), text="why?"),
    )
    assert st.unread_for(r, CAROL, [seen(f, CAROL, 3)]) is True
    assert st.unread_for(r, CAROL, [seen(f, CAROL, 9)]) is False


def test_seen_by_someone_else_or_for_another_request_does_not_count():
    f = filed(ALICE, "person")
    g = filed(BOB, "person", at=at(1))
    r = st.fold([f, g], now=NOW)[f.key]
    assert st.unread_for(r, CAROL, [seen(f, DAVE, 5), seen(g, CAROL, 5)]) is True


def test_notice_unread_for_every_person_until_opened():
    n = filed(CAROL, "receiver", kind="notice")
    r = fold_one(n)
    assert st.unread_for(r, ALICE, []) is True
    assert st.unread_for(r, BOB, [seen(n, BOB, 1)]) is False
    assert st.unread_for(r, CAROL, []) is False
