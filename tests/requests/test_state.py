"""What a request is: the fold of its entries.

A thread with two states. Pins the closing causes and who may write each
(cause x standing x checkability, D24), :func:`checkable` per fact set, the
issue and ``posted`` rules (D15), ``stale`` (D7), D3 (every entry of a request
is collected first; the earliest valid close by arrival order wins; the thread
and every time follow the entries' own times), D6 (a feedback entry is never a
request), D10 (duplicates per kind) and D17 (a Notice ends 30 days after it was
posted).
"""

from __future__ import annotations

from collections.abc import Mapping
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
    if name in ("posted", "change") and identity == RECORD_SERVICE_IDENTITY:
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


LIMIT = {"channel": "SR01:HCM1:SP", "attempted_value": 13.0, "violation_type": "MAX_EXCEEDED"}
WRITE_ACCESS = st.SUBJECT_WRITE_ACCESS


def close(
    f: Entry, who: str, standing: str | None, minutes: int, cause: str | None, **extra: Any
) -> Entry:
    if cause is not None:
        extra["cause"] = cause
    return event(f, "closed", who, standing, at=at(minutes), **extra)


def limit_thread(**extra: Any) -> Entry:
    return filed(ALICE, "person", kind="machine_data", facts=dict(LIMIT), **extra)


def tier_thread(**extra: Any) -> Entry:
    return filed(ALICE, "person", kind="access", subject_key=WRITE_ACCESS, **extra)


def publish_thread(**extra: Any) -> Entry:
    return filed(ALICE, "person", kind="publish", subject_key="push-42", **extra)


# -- vocabulary ----------------------------------------------------------------


def test_kinds_states_causes_standings_spellings():
    assert st.KINDS == (
        "publish",
        "access",
        "machine_data",
        "environment",
        "problem",
        "agent",
        "notice",
    )
    assert st.STATES == ("open", "closed")
    assert st.WRITTEN_CAUSES == (
        "lifted",
        "library_added",
        "library_rejected",
        "declined",
        "closed",
        "withdrawn",
    )
    assert st.CAUSES == (*st.WRITTEN_CAUSES, "expired")
    assert st.STANDINGS == ("person", "receiver", "host")
    assert (st.CHECK_START, st.CHECK_CANOPY) == ("start", "canopy")
    assert st.RECORD_SERVICE_IDENTITY == RECORD_SERVICE_IDENTITY


# -- a filed request -----------------------------------------------------------


def test_filed_request_is_open_with_its_fields():
    f = filed(
        ALICE,
        "person",
        kind="machine_data",
        subject_key="SR:BPM1",
        client_token="tok-1",
        facts={"channel": "SR:BPM1", "attempted_value": 3.5},
        origin="limits",
        session_id="t-123",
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
    assert r.session_id == "t-123"
    assert r.state == "open"
    assert (r.cause, r.closed_by, r.closed_at, r.close_text) == (None, None, None, None)
    assert (r.stale, r.issue, r.posted) == (None, None, None)
    assert r.thread == ()
    assert r.change is None
    assert r.seeded is False


def test_no_session_attached_reads_none():
    assert fold_one(filed(ALICE, "person")).session_id is None
    assert fold_one(filed(ALICE, "person", session_id="")).session_id is None


def test_a_notice_attaches_no_session():
    assert fold_one(filed(CAROL, "receiver", kind="notice", session_id="t-9")).session_id is None


def test_seeded_mark():
    assert fold_one(filed(ALICE, "person", seeded=True)).seeded is True
    assert fold_one(filed(ALICE, "person", seeded="yes")).seeded is False


@pytest.mark.parametrize("standing", [None, "bogus"])
def test_filing_from_a_non_person_is_ignored(standing):
    assert st.fold([filed(CARD, standing)], now=NOW) == {}


def test_filing_of_an_unknown_kind_is_ignored():
    assert st.fold([filed(ALICE, "person", kind="coffee")], now=NOW) == {}


def test_forged_notice_from_a_non_receiver_is_ignored():
    assert st.fold([filed(ALICE, "person", kind="notice")], now=NOW) == {}


def test_notice_from_receiver_and_host():
    for who, standing in ((CAROL, "receiver"), (HOST, "host")):
        assert fold_one(filed(who, standing, kind="notice")).kind == "notice"


def test_events_for_an_unknown_request_are_ignored():
    stray = close(spool_key(ALICE, "nope"), CAROL, "receiver", 1, "closed", note="x")
    assert st.fold([stray], now=NOW) == {}


def test_a_stamped_feedback_entry_is_no_request():
    """D6: a Problem files as a plain request; the Feedback path files none."""
    body = {"request_kind": "problem", "standing": "person", "excerpt": "e", "text": "t"}
    stamped = _entry(ALICE, body, at=T0, kind=KIND_FEEDBACK)
    assert st.fold([stamped], now=NOW) == {}


def test_other_kinds_are_ignored():
    f = filed(ALICE, "person")
    other = _entry(ALICE, {"event": "closed", "request_id": f.key, "cause": "withdrawn"},
                   at=at(1), kind="audit")  # fmt: skip
    assert fold_one(f, other).state == "open"


# -- checkable -----------------------------------------------------------------


def _checkable(kind: str = "machine_data", facts: Mapping[str, Any] | None = None, **extra):
    standing = "receiver" if kind == "notice" else "person"
    sender = CAROL if kind == "notice" else ALICE
    return st.checkable(fold_one(filed(sender, standing, kind=kind, facts=facts or {}, **extra)))


@pytest.mark.parametrize(
    "violation", ["MIN_EXCEEDED", "MAX_EXCEEDED", "UNLISTED_CHANNEL", "READ_ONLY_CHANNEL"]
)
def test_a_liftable_limit_refusal_with_channel_and_value_is_start_checkable(violation):
    assert _checkable(facts={**LIMIT, "violation_type": violation}) == "start"


@pytest.mark.parametrize("value", [13, -2.5, 0])
def test_any_finite_number_is_an_asked_value(value):
    assert _checkable(facts={**LIMIT, "attempted_value": value}) == "start"


@pytest.mark.parametrize(
    "facts",
    [
        {**LIMIT, "violation_type": "MAX_STEP_EXCEEDED"},
        {**LIMIT, "violation_type": "STEP_CHECK_FAILED"},
        {**LIMIT, "violation_type": "LIMITS_DATABASE_UNAVAILABLE"},
        {k: v for k, v in LIMIT.items() if k != "violation_type"},
        {k: v for k, v in LIMIT.items() if k != "attempted_value"},
        {k: v for k, v in LIMIT.items() if k != "channel"},
        {**LIMIT, "channel": "  "},
        {**LIMIT, "channel": 7},
        {**LIMIT, "attempted_value": "13"},
        {**LIMIT, "attempted_value": True},
        {**LIMIT, "attempted_value": float("nan")},
        {**LIMIT, "attempted_value": float("inf")},
        {},
    ],
    ids=[
        "step",
        "step-check",
        "limits-db",
        "no-violation",
        "no-value",
        "no-channel",
        "blank-channel",
        "channel-not-text",
        "value-text",
        "value-bool",
        "value-nan",
        "value-inf",
        "no-facts",
    ],
)
def test_a_limit_thread_without_a_liftable_refusal_is_not_checkable(facts):
    assert _checkable(facts=facts) is None


def test_write_access_is_start_checkable_and_other_access_is_not():
    """The subject decides, never a fact: a refusal reason in the facts is not read."""
    assert _checkable("access", subject_key=WRITE_ACCESS) == "start"
    assert _checkable("access", {"reason": "tier_never"}, subject_key=WRITE_ACCESS) == "start"
    assert _checkable("access", {"tool": "write_channel", "reason": "tier_never"}) is None
    for key in ("readonly_run", "write_channel:owner_unknown", None):
        assert _checkable("access", subject_key=key) is None


def test_write_access_on_another_kind_is_not_checkable():
    assert _checkable("environment", subject_key=WRITE_ACCESS) is None


def test_publish_with_a_push_is_canopy_checkable():
    assert _checkable("publish", subject_key="push-42") == "canopy"
    assert _checkable("publish") is None


@pytest.mark.parametrize("kind", ["environment", "problem", "agent", "notice"])
def test_other_kinds_are_never_checkable(kind):
    assert _checkable(kind, dict(LIMIT), subject_key="k") is None


@pytest.mark.parametrize("thread", [limit_thread, tier_thread, publish_thread])
def test_a_seeded_thread_is_checked_as_a_filed_one(thread):
    assert st.checkable(fold_one(thread(seeded=True))) == st.checkable(fold_one(thread()))
    assert st.checkable(fold_one(thread(seeded=True))) is not None


def test_checkable_reads_no_limits_so_an_unlisted_channel_stays_checkable():
    """A channel absent from the built limits never makes a thread stale (D7)."""
    f = filed(ALICE, "person", kind="machine_data",
              facts={**LIMIT, "channel": "NOT:IN:LIMITS", "violation_type": "UNLISTED_CHANNEL"})  # fmt: skip
    r = fold_one(f)
    assert st.checkable(r) == "start"
    assert r.stale is None


# -- stale (D7) ----------------------------------------------------------------


def test_the_host_marks_a_check_stale():
    f = tier_thread()
    r = fold_one(f, event(f, "stale", HOST, "host", at=at(3), reason="bob is off the roster"))
    assert r.state == "open"
    assert (r.stale, r.stale_at) == ("bob is off the roster", at(3))
    assert st.checkable(r) is None


def test_a_stale_without_a_reason_still_says_why():
    f = tier_thread()
    r = fold_one(f, event(f, "stale", HOST, "host", at=at(3)))
    assert r.stale and st.checkable(r) is None


@pytest.mark.parametrize(("who", "standing"), [(CAROL, "receiver"), (ALICE, "person")])
def test_stale_from_anyone_but_the_host_is_ignored(who, standing):
    f = tier_thread()
    r = fold_one(f, event(f, "stale", who, standing, at=at(3), reason="x"))
    assert r.stale is None and st.checkable(r) == "start"


def test_the_first_stale_stands():
    f = tier_thread()
    r = fold_one(
        f,
        event(f, "stale", HOST, "host", at=at(3), reason="first"),
        event(f, "stale", HOST, "host", at=at(4), reason="second"),
    )
    assert r.stale == "first"


# -- closing: cause x standing x checkability (D24) ----------------------------


def test_the_host_lifts_a_start_checkable_thread():
    for f in (limit_thread(), tier_thread()):
        r = fold_one(f, close(f, HOST, "host", 5, "lifted", note="limits admit 13.0", via="host"))
        assert (r.state, r.cause, r.closed_by, r.closed_at) == ("closed", "lifted", HOST, at(5))
        assert r.close_text == "limits admit 13.0"
        assert r.closed_via == "host"


def test_a_receivers_close_names_no_via():
    f = filed(ALICE, "person", kind="problem")
    r = fold_one(f, close(f, CAROL, "receiver", 5, "closed", note="fixed"))
    assert r.closed_via is None


def test_via_host_counts_only_on_a_host_stamped_entry():
    f = filed(ALICE, "person", kind="problem")
    r = fold_one(
        f,
        event(f, "reply", CAROL, "receiver", at=at(2), text="as the host", via="host"),
        close(f, CAROL, "receiver", 5, "closed", note="fixed", via="host"),
    )
    assert r.state == "closed" and r.closed_by == CAROL
    assert r.closed_via is None
    assert r.thread == (st.Message(author=CAROL, at=at(2), text="as the host", via=None),)


def test_a_receiver_written_lift_is_ignored():
    f = limit_thread()
    r = fold_one(f, close(f, CAROL, "receiver", 5, "lifted"))
    assert r.state == "open" and r.cause is None


@pytest.mark.parametrize("thread", [publish_thread, lambda: filed(ALICE, "person")])
def test_a_lift_of_a_thread_no_start_checks_is_ignored(thread):
    f = thread()
    assert fold_one(f, close(f, HOST, "host", 5, "lifted")).state == "open"


def test_the_host_review_closes_a_publish_thread():
    f = publish_thread()
    added = fold_one(f, close(f, HOST, "host", 5, "library_added"))
    assert (added.state, added.cause, added.closed_by) == ("closed", "library_added", HOST)
    rejected = fold_one(f, close(f, HOST, "host", 5, "library_rejected", reason="duplicate"))
    assert (rejected.cause, rejected.close_text) == ("library_rejected", "duplicate")


@pytest.mark.parametrize("cause", ["library_added", "library_rejected"])
def test_a_library_close_from_a_receiver_or_on_another_thread_is_ignored(cause):
    f = publish_thread()
    assert fold_one(f, close(f, CAROL, "receiver", 5, cause)).state == "open"
    g = limit_thread()
    assert fold_one(g, close(g, HOST, "host", 5, cause)).state == "open"


@pytest.mark.parametrize("thread", [limit_thread, tier_thread, publish_thread])
@pytest.mark.parametrize(("who", "standing"), [(CAROL, "receiver"), (HOST, "host")])
def test_a_receiver_or_the_host_declines_a_checkable_thread(thread, who, standing):
    f = thread()
    r = fold_one(f, close(f, who, standing, 5, "declined", reason="not this run"))
    assert (r.state, r.cause, r.closed_by, r.close_text) == (
        "closed",
        "declined",
        who,
        "not this run",
    )


def test_a_decline_of_a_thread_nothing_checks_is_ignored():
    f = filed(ALICE, "person")
    assert fold_one(f, close(f, CAROL, "receiver", 5, "declined", reason="no")).state == "open"


@pytest.mark.parametrize(("who", "standing"), [(CAROL, "receiver"), (HOST, "host")])
def test_a_receiver_or_the_host_closes_a_thread_nothing_checks(who, standing):
    f = filed(ALICE, "person", kind="problem")
    r = fold_one(f, close(f, who, standing, 5, "closed", note="fixed in 0.12"))
    assert (r.state, r.cause, r.closed_by, r.close_text) == (
        "closed",
        "closed",
        who,
        "fixed in 0.12",
    )


@pytest.mark.parametrize("thread", [limit_thread, tier_thread, publish_thread])
def test_a_close_with_a_note_of_a_checkable_thread_is_ignored(thread):
    f = thread()
    assert fold_one(f, close(f, CAROL, "receiver", 5, "closed", note="x")).state == "open"


def test_a_stale_thread_is_closed_with_a_note_and_not_declined():
    f = tier_thread()
    stale = event(f, "stale", HOST, "host", at=at(2), reason="sign-in decides the tier")
    assert (
        fold_one(f, stale, close(f, CAROL, "receiver", 5, "declined", reason="x")).state == "open"
    )
    r = fold_one(f, stale, close(f, CAROL, "receiver", 5, "closed", note="granted another way"))
    assert (r.cause, r.close_text) == ("closed", "granted another way")


def test_checkability_is_judged_as_of_the_close():
    """A stale that arrived after a decline does not undo it."""
    f = tier_thread()
    r = fold_one(
        f,
        close(f, CAROL, "receiver", 2, "declined", reason="no"),
        event(f, "stale", HOST, "host", at=at(5), reason="later"),
    )
    assert (r.state, r.cause) == ("closed", "declined")
    assert r.stale is None


@pytest.mark.parametrize("cause", ["declined", "closed", "lifted", "library_added"])
def test_a_persons_close_is_ignored(cause):
    for f in (limit_thread(), filed(ALICE, "person"), publish_thread()):
        assert fold_one(f, close(f, BOB, "person", 5, cause, reason="r", note="n")).state == "open"


def test_a_sender_answering_their_own_request_is_ignored():
    f = limit_thread()
    assert fold_one(f, close(f, ALICE, "person", 5, "declined", reason="x")).state == "open"


def test_the_sender_withdraws():
    for f in (limit_thread(), filed(ALICE, "person")):
        r = fold_one(f, close(f, ALICE, "person", 4, "withdrawn"))
        assert (r.state, r.cause, r.closed_by, r.closed_at) == ("closed", "withdrawn", ALICE, at(4))


@pytest.mark.parametrize(
    ("who", "standing"), [(CAROL, "receiver"), (HOST, "host"), (BOB, "person")]
)
def test_a_withdrawal_by_anyone_but_the_sender_is_ignored(who, standing):
    f = filed(ALICE, "person")
    assert fold_one(f, close(f, who, standing, 4, "withdrawn")).state == "open"


@pytest.mark.parametrize("cause", [None, "expired", "accepted", "live", "coffee"])
def test_a_close_with_no_written_cause_is_ignored(cause):
    f = filed(ALICE, "person")
    r = fold_one(
        f, close(f, HOST, "host", 4, cause, note="x"), close(f, CAROL, "receiver", 6, cause)
    )
    assert r.state == "open"


@pytest.mark.parametrize("cause", st.WRITTEN_CAUSES)
@pytest.mark.parametrize("thread", [limit_thread, tier_thread, publish_thread])
def test_a_seeded_host_close_of_each_cause_lands(cause, thread):
    f = thread(seeded=True)
    r = fold_one(f, close(f, HOST, "host", 4, cause, reason="seed"))
    assert (r.state, r.cause, r.closed_by, r.close_text) == ("closed", cause, HOST, "seed")


def test_a_receiver_answers_a_seeded_checkable_thread_as_a_filed_one():
    f = tier_thread(seeded=True)
    assert fold_one(f, close(f, CAROL, "receiver", 4, "declined", reason="x")).cause == "declined"
    assert fold_one(f, close(f, CAROL, "receiver", 4, "closed", note="x")).state == "open"
    assert fold_one(f, close(f, CAROL, "receiver", 4, "lifted")).state == "open"


def test_a_start_lifts_a_seeded_write_access_thread():
    f = tier_thread(seeded=True)
    r = fold_one(f, close(f, HOST, "host", 4, "lifted", note="login alice may now write"))
    assert (r.state, r.cause, r.closed_by) == ("closed", "lifted", HOST)


# -- order (D3) ----------------------------------------------------------------


def test_the_earliest_valid_close_by_arrival_wins():
    f = limit_thread()
    r = fold_one(
        f,
        close(f, DAVE, "receiver", 4, "declined", arrived=at(6), reason="late"),
        close(f, HOST, "host", 5, "lifted", arrived=at(5), note="first"),
    )
    assert (r.cause, r.closed_by, r.close_text, r.closed_at) == ("lifted", HOST, "first", at(5))


def test_an_invalid_earlier_close_does_not_block_a_valid_one():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        close(f, BOB, "person", 1, "closed", note="nope"),
        close(f, CAROL, "receiver", 2, "declined", reason="not checkable"),
        close(f, CAROL, "receiver", 3, "closed", note="done"),
    )
    assert (r.cause, r.close_text) == ("closed", "done")


def test_a_close_and_reply_before_their_filing_are_kept():
    f = filed(ALICE, "person", at=at(0), arrived=at(10))
    closing = close(f, CAROL, "receiver", 5, "closed", arrived=at(6), note="done")
    reply = event(f, "reply", CAROL, "receiver", at=at(4), arrived=at(5), text="on it")
    r = fold_one(closing, reply, f)
    assert r.state == "closed"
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


# -- thread (D5) ---------------------------------------------------------------


def test_host_reply_carries_via():
    f = filed(ALICE, "person")
    r = fold_one(f, event(f, "reply", HOST, "host", at=at(2), text="from the host", via="host"))
    assert r.thread == (st.Message(author=HOST, at=at(2), text="from the host", via="host"),)


def test_a_reply_after_the_close_is_ignored():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "reply", CAROL, "receiver", at=at(1), text="looking"),
        close(f, CAROL, "receiver", 2, "closed", note="done"),
        event(f, "reply", ALICE, "person", at=at(3), text="why?"),
    )
    assert r.state == "closed"
    assert [m.text for m in r.thread] == ["looking"]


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
    assert r.state == "open"
    assert r.thread == ()


# -- Notices (D4, D17) ---------------------------------------------------------


@pytest.mark.parametrize(
    ("who", "standing"), [(CAROL, "receiver"), (DAVE, "receiver"), (HOST, "host")]
)
def test_a_receiver_or_the_host_withdraws_a_notice(who, standing):
    n = filed(CAROL, "receiver", kind="notice")
    r = fold_one(n, close(n, who, standing, 3, "withdrawn"))
    assert (r.state, r.cause, r.closed_by) == ("closed", "withdrawn", who)


def test_notice_withdrawal_by_a_person_is_ignored():
    n = filed(CAROL, "receiver", kind="notice")
    assert fold_one(n, close(n, ALICE, "person", 3, "withdrawn")).state == "open"


def test_notice_withdrawal_by_its_sender_who_lost_the_receiver_flag_is_ignored():
    n = filed(CAROL, "receiver", kind="notice")
    assert fold_one(n, close(n, CAROL, "person", 3, "withdrawn")).state == "open"


@pytest.mark.parametrize("cause", ["declined", "closed", "lifted", "library_added"])
def test_a_notice_takes_no_answer_but_a_withdrawal(cause):
    n = filed(CAROL, "receiver", kind="notice", seeded=True)
    for f in (n, filed(CAROL, "receiver", kind="notice")):
        r = fold_one(f, close(f, HOST, "host", 3, cause, reason="r", note="n"))
        assert r.state == "open"


def test_a_notice_takes_no_reply_and_no_issue():
    n = filed(CAROL, "receiver", kind="notice")
    r = fold_one(
        n,
        event(n, "reply", CAROL, "receiver", at=at(1), text="also"),
        event(n, "reply", ALICE, "person", at=at(2), text="ok"),
        event(n, "issue", CAROL, "receiver", at=at(3), title="t", body="b", labels=[]),
    )
    assert r.thread == () and r.issue is None


def test_notice_expires_thirty_days_after_posting():
    n = filed(CAROL, "receiver", kind="notice")
    assert fold_one(n, now=T0 + st.NOTICE_LIFETIME - timedelta(seconds=1)).state == "open"
    r = fold_one(n, now=T0 + st.NOTICE_LIFETIME)
    assert (r.state, r.cause, r.closed_by, r.closed_at, r.close_text) == (
        "closed",
        "expired",
        None,
        T0 + st.NOTICE_LIFETIME,
        None,
    )


def test_notice_withdrawn_before_expiry_stays_withdrawn():
    n = filed(CAROL, "receiver", kind="notice")
    r = fold_one(n, close(n, HOST, "host", 3, "withdrawn"), now=T0 + timedelta(days=90))
    assert (r.cause, r.closed_by, r.closed_at) == ("withdrawn", HOST, at(3))


def test_notice_withdrawn_after_expiry_reads_expired():
    n = filed(CAROL, "receiver", kind="notice")
    late = T0 + st.NOTICE_LIFETIME + timedelta(days=1)
    w = event(n, "closed", CAROL, "receiver", at=late, cause="withdrawn")
    r = fold_one(n, w, now=late + timedelta(days=1))
    assert (r.cause, r.closed_by, r.closed_at) == ("expired", None, T0 + st.NOTICE_LIFETIME)


def test_an_open_request_never_expires():
    r = fold_one(filed(ALICE, "person"), now=T0 + timedelta(days=400))
    assert r.state == "open"


# -- issue and posted (D1, D15) ------------------------------------------------


def issue(
    f: Entry, minutes: int, who: str = CAROL, standing: str = "receiver", **body: Any
) -> Entry:
    body = {"title": f"draft {minutes}", "body": "what happened", "labels": ["bug"], **body}
    return event(f, "issue", who, standing, at=at(minutes), **body)


def posted(i: Entry, minutes: int, f: Entry, **body: Any) -> Entry:
    return event(f, "posted", RECORD_SERVICE_IDENTITY, None, at=at(minutes), issue=i.key, **body)


def test_a_receivers_issue_stands_on_an_open_thread():
    f = filed(ALICE, "person", kind="problem")
    i = issue(f, 3, labels=["bug", "", 7, "ui"])
    r = fold_one(f, i)
    assert r.state == "open"
    assert dict(r.issue) == {
        "key": i.key,
        "title": "draft 3",
        "body": "what happened",
        "labels": ("bug", "ui"),
        "by": CAROL,
        "at": at(3),
    }
    assert r.posted is None
    assert st.has_live_issue(r) is True


def test_the_host_may_write_an_issue():
    f = filed(ALICE, "person")
    assert fold_one(f, issue(f, 3, who=HOST, standing="host")).issue["by"] == HOST


def test_an_issue_from_a_person_or_the_sender_is_ignored():
    f = filed(ALICE, "person")
    r = fold_one(
        f, issue(f, 1, who=ALICE, standing="person"), issue(f, 2, who=BOB, standing="person")
    )
    assert r.issue is None and st.has_live_issue(r) is False


def test_an_issue_after_the_close_is_ignored():
    f = filed(ALICE, "person")
    r = fold_one(f, close(f, CAROL, "receiver", 2, "closed", note="done"), issue(f, 3))
    assert r.issue is None


def test_an_issue_before_the_close_stays_after_it():
    f = filed(ALICE, "person")
    i = issue(f, 2)
    r = fold_one(f, i, close(f, CAROL, "receiver", 3, "closed", note="done"))
    assert r.issue["key"] == i.key


def test_the_first_issue_stands_while_it_is_live():
    f = filed(ALICE, "person")
    first, second = issue(f, 2), issue(f, 3, who=DAVE)
    assert fold_one(f, first, second).issue["key"] == first.key
    # A transient failure keeps the first one live: the pass retries it.
    failing = posted(first, 2, f, error="HTTP 503", permanent=False)
    r = fold_one(f, first, failing, second)
    assert r.issue["key"] == first.key
    assert dict(r.posted) == {"error": "HTTP 503", "permanent": False}
    assert st.has_live_issue(r) is True


def test_a_second_issue_is_accepted_only_after_a_permanent_failure():
    f = filed(ALICE, "person")
    first = issue(f, 2)
    failed = posted(first, 3, f, error="HTTP 422 label missing", permanent=True)
    r = fold_one(f, first, failed)
    assert dict(r.posted) == {"error": "HTTP 422 label missing", "permanent": True}
    assert st.has_live_issue(r) is False

    second = issue(f, 4, title="again")
    r = fold_one(f, first, failed, second)
    assert r.issue["key"] == second.key and r.posted is None
    assert st.has_live_issue(r) is True


def test_a_permanent_failure_arriving_after_the_second_issue_does_not_admit_it():
    f = filed(ALICE, "person")
    first, second = issue(f, 2), issue(f, 3)
    failed = posted(first, 4, f, error="HTTP 404", permanent=True)
    assert fold_one(f, first, second, failed).issue["key"] == first.key


def test_a_posted_url_stands_once_written():
    f = filed(ALICE, "person")
    i = issue(f, 2)
    r = fold_one(
        f,
        i,
        posted(i, 3, f, error="HTTP 502", permanent=False),
        posted(i, 4, f, url="https://forge/issues/7"),
        posted(i, 5, f, error="late", permanent=False),
    )
    assert dict(r.posted) == {"url": "https://forge/issues/7"}
    assert r.posted_at == at(4)
    assert st.has_live_issue(r) is True


@pytest.mark.parametrize(("who", "standing"), [(CAROL, "receiver"), (HOST, "host")])
def test_posted_from_anyone_but_the_record_service_is_ignored(who, standing):
    f = filed(ALICE, "person")
    i = issue(f, 2)
    forged = event(f, "posted", who, standing, at=at(3), issue=i.key, url="https://evil")
    assert fold_one(f, i, forged).posted is None


def test_posted_for_another_issue_key_is_ignored():
    f = filed(ALICE, "person")
    i = issue(f, 2)
    other = event(f, "posted", RECORD_SERVICE_IDENTITY, None, at=at(3), issue="sp:x:y", url="u")
    assert fold_one(f, i, other).posted is None


def test_no_issue_means_no_live_issue():
    assert st.has_live_issue(fold_one(filed(ALICE, "person"))) is False


# -- prepared changes (D34) ----------------------------------------------------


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
        event(f, "closed", CAROL, "receiver", at=at(2), cause="closed", note="no"),
        change(f, 3, error="HTTP 503"),
        change(f, 4, closed="closed"),
        change(f, 5, closed="was_merged"),
    )
    assert (r.state, r.closed_by, r.close_text) == ("closed", CAROL, "no")
    assert r.change["closed"] == "closed"
    assert r.change["error"] is None


def test_the_last_skip_stands_with_its_holder():
    """A skip for a held channel is retried; the retry's skip replaces it."""
    f = filed(ALICE, "person", kind="machine_data")
    held = change(f, 1, skipped="already prepared by request r1", held_by="r1")
    s = fold_one(f, held)
    assert s.state == "open"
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
    assert r.state == "open"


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


def test_a_closed_request_is_not_a_duplicate():
    f = filed(ALICE, "person", kind="machine_data", subject_key="SR:BPM1")
    requests = st.fold([f, close(f, ALICE, "person", 1, "withdrawn")], now=NOW).values()
    assert st.duplicate_of(requests, ALICE, "machine_data", "SR:BPM1") is None


# -- unread_for --------------------------------------------------------------------


def seen(f: Entry, who: str, minutes: int) -> Entry:
    return event(f, "seen", who, "person", at=at(minutes))


def test_unread_for_a_receiver_until_opened():
    f = filed(ALICE, "person")
    r = fold_one(f)
    assert st.unread_for(r, CAROL, []) is True
    assert st.unread_for(r, CAROL, [seen(f, CAROL, 1)]) is False


def test_own_open_request_is_not_unread_for_its_sender():
    f = filed(ALICE, "person")
    assert st.unread_for(fold_one(f), ALICE, []) is False


def test_a_close_by_someone_else_marks_unread_for_the_sender_until_opened():
    f = filed(ALICE, "person")
    r = fold_one(f, close(f, CAROL, "receiver", 5, "closed", note="done"))
    assert st.unread_for(r, ALICE, [seen(f, ALICE, 1)]) is True
    assert st.unread_for(r, ALICE, [seen(f, ALICE, 6)]) is False


def test_own_withdrawal_marks_nothing_unread_for_the_sender():
    f = filed(ALICE, "person")
    r = fold_one(f, close(f, ALICE, "person", 5, "withdrawn"))
    assert st.unread_for(r, ALICE, []) is False


def test_a_lift_by_the_host_marks_unread_for_the_sender():
    f = limit_thread()
    r = fold_one(f, close(f, HOST, "host", 5, "lifted"))
    assert st.unread_for(r, ALICE, [seen(f, ALICE, 1)]) is True


def test_senders_reply_marks_unread_for_a_receiver_who_had_seen_it():
    f = filed(ALICE, "person")
    r = fold_one(
        f,
        event(f, "reply", CAROL, "receiver", at=at(2), text="which channel?"),
        event(f, "reply", ALICE, "person", at=at(8), text="SR01"),
    )
    assert st.unread_for(r, CAROL, [seen(f, CAROL, 3)]) is True
    assert st.unread_for(r, CAROL, [seen(f, CAROL, 9)]) is False


def test_an_issue_and_its_posting_mark_unread():
    f = filed(ALICE, "person")
    i = issue(f, 4)
    r = fold_one(f, i)
    assert st.unread_for(r, ALICE, [seen(f, ALICE, 3)]) is True
    assert st.unread_for(r, CAROL, [seen(f, CAROL, 3)]) is False  # her own issue
    r = fold_one(f, i, posted(i, 6, f, url="https://forge/issues/1"))
    assert st.unread_for(r, CAROL, [seen(f, CAROL, 5)]) is True
    assert st.unread_for(r, CAROL, [seen(f, CAROL, 7)]) is False


def test_a_stale_marks_unread():
    f = tier_thread()
    r = fold_one(f, event(f, "stale", HOST, "host", at=at(4), reason="off the roster"))
    assert st.unread_for(r, ALICE, [seen(f, ALICE, 3)]) is True
    assert st.unread_for(r, CAROL, [seen(f, CAROL, 5)]) is False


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


def test_a_notices_expiry_marks_nothing_unread():
    n = filed(CAROL, "receiver", kind="notice")
    r = fold_one(n, now=T0 + st.NOTICE_LIFETIME + timedelta(days=1))
    assert st.unread_for(r, ALICE, [seen(n, ALICE, 1)]) is False
