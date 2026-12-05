"""The reader's request reads on every backend (D4, D6) and the wire contract.

``requests_list`` folds every ``request`` entry and returns what
:func:`osprey.requests.access.visible` lets the caller read, each with
``unread``; ``request_get`` returns one request. Pinned here: no existing read
method hands bob, who reads ``Own(bob)``, any of alice's request or feedback
entries; a sender reads her own requests and every Notice, a receiver and an
``All`` caller read everything; a login that lost the receiver flag reads only
its own requests and Notices while the closes it wrote still stand; every
request answers exactly the wire fields of the record model, with the attached
session only as ``session_attached`` (its id never leaves the record service);
a feedback entry is never a request (D6), so a heavy one never cuts the list
short.
"""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from osprey.agent_record import contract as c
from osprey.agent_record import reader as rd
from osprey.requests.state import STANDING_PERSON, STANDING_RECEIVER

from . import _kit as k

CAROL = "carol"
S_ALICE = "sess-alice"

A1 = c.spool_key(k.ALICE, "r1")  # alice: Access, closed by carol with a note
FB1 = c.spool_key(k.ALICE, "fb1")  # alice: feedback naming a request kind: no request (D6)
F0 = c.spool_key(k.ALICE, "fb0")  # alice: plain feedback, no request
P1 = c.spool_key(k.ALICE, "p1")  # alice: a Problem with her session attached
B1 = c.spool_key(k.BOB, "r2")  # bob: Machine data, open
N1 = c.spool_key(CAROL, "n1")  # carol: a Notice
D1 = c.spool_key(CAROL, "d1")  # carol's close of A1
I1 = c.spool_key(CAROL, "i1")  # carol's confirmed issue on P1
SEEN = c.spool_key(k.ALICE, "s1")  # alice opened A1 after carol's close

#: A feedback entry's context: far heavier than every request together.
CONTEXT = "x" * 40_000

#: Every field a request read answers (the wire contract of the record model).
WIRE_FIELDS = {
    "id", "kind", "title", "text", "sender", "filed_at", "origin", "facts",
    "subject_key", "client_token", "state", "cause", "closed_by", "closed_at",
    "close_text", "closed_via", "checkable", "stale", "session_attached", "thread", "issue",
    "posted", "seeded", "change", "unread",
}  # fmt: skip


def _filed(
    identity: str, name: str, t: float, kind: str, title: str, standing: str, **extra
) -> c.Entry:
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": kind,
        "title": title,
        "text": f"{title}, please",
        "origin": "form",
        "facts": {"tool": "channel_write"},
        c.STANDING_FIELD: standing,
        **extra,
    }
    return k.entry(identity, c.spool_key(identity, name), c.KIND_REQUEST, t, body)


def _event(identity: str, name: str, t: float, event: str, request_id: str, standing: str, **extra):
    body = {
        c.REQUEST_EVENT_FIELD: event,
        c.REQUEST_ID_FIELD: request_id,
        c.STANDING_FIELD: standing,
        **extra,
    }
    return k.entry(identity, c.spool_key(identity, name), c.KIND_REQUEST, t, body)


def _feedback(name: str, t: float, *, stamped: bool) -> c.Entry:
    body: dict = {"excerpt": f"{name} excerpt", "text": f"{name} text"}
    if stamped:
        body["request_kind"] = "problem"
        body[c.STANDING_FIELD] = STANDING_PERSON
    body["context"] = CONTEXT
    body["scrollback"] = "scrollback " + name
    return k.entry(
        k.ALICE, c.spool_key(k.ALICE, name), c.KIND_FEEDBACK, t, body, session_id=S_ALICE
    )


def _seed() -> list[c.Entry]:
    posted = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_POSTED,
        c.REQUEST_ID_FIELD: P1,
        c.REQUEST_ISSUE_FIELD: I1,
        "url": "https://forge/issues/7",
    }
    return [
        k.cc(k.ALICE, S_ALICE, 1, c.KIND_PROMPT, 1, {"text": "alice asks"}),
        _filed(k.ALICE, "r1", 10, "access", "Read the RF archive", STANDING_PERSON),
        _feedback("fb1", 11, stamped=True),
        _feedback("fb0", 12, stamped=False),
        _filed(k.BOB, "r2", 13, "machine_data", "Raise SR01 limit", STANDING_PERSON),
        _filed(CAROL, "n1", 14, "notice", "Beam study tonight", STANDING_RECEIVER),
        _filed(
            k.ALICE,
            "p1",
            15,
            "problem",
            "Orbit panel freezes",
            STANDING_PERSON,
            **{c.REQUEST_SESSION_FIELD: S_ALICE},
        ),
        _event(CAROL, "d1", 20, c.REQUEST_CLOSED, A1, STANDING_RECEIVER, cause="closed", note="ok"),
        _event(
            CAROL,
            "i1",
            21,
            c.REQUEST_ISSUE,
            P1,
            STANDING_RECEIVER,
            title="Orbit panel freezes",
            body="Steps: open the panel.",
            labels=["bug"],
        ),
        k.entry(c.RECORD_SERVICE_IDENTITY, c.record_service_key("p1"), c.KIND_REQUEST, 22, posted),
    ]


@pytest.fixture
def seeded(backend, settle):
    backend.append(_seed())
    settle()
    return backend


def _ids(answer: rd.ReadAnswer) -> set[str]:
    assert answer.available, answer.reason
    return {r["id"] for r in answer.data["requests"]}


def _by_id(answer: rd.ReadAnswer) -> dict[str, dict]:
    return {r["id"]: r for r in answer.data["requests"]}


# --- existing read methods keep their scope ---------------------------------------------


def _keys(answer: rd.ReadAnswer) -> set[str]:
    assert answer.available, answer.reason
    data = answer.data
    if data is None:
        return set()
    if isinstance(data, rd.RecordItem):
        return {data.key}
    keys: set[str] = set()
    for value in data:
        if isinstance(value, rd.RecordItem):
            keys.add(value.key)
        elif isinstance(value, rd.TimelineNode):
            keys.update(i.key for i in value.walk())
        elif isinstance(value, dict):
            keys.update(str(v) for v in value.values() if isinstance(v, str))
    return keys


def test_no_existing_read_method_gives_bob_alices_request_or_feedback_entries(seeded):
    reader = k.reader(seeded, now=k.NOW)
    bob = c.Own(k.BOB)
    alices = {A1, P1, FB1, F0, SEEN}
    seen: set[str] = set()
    for kind in (c.KIND_REQUEST, c.KIND_FEEDBACK):
        seen |= _keys(reader.entries(bob, kind))
    for key in alices:
        seen |= _keys(reader.full_entry(bob, key))
    seen |= _keys(reader.timeline(bob, S_ALICE))
    seen |= _keys(reader.recent_audit(bob))
    sessions = reader.list_sessions(bob)
    assert sessions.available
    assert S_ALICE not in {row["session_id"] for row in sessions.data}
    assert not seen & alices
    # alice still reads her own, so the cases above are not vacuous.
    assert A1 in _keys(reader.entries(c.Own(k.ALICE), c.KIND_REQUEST))
    assert FB1 in _keys(reader.full_entry(c.Own(k.ALICE), FB1))


# --- visibility -------------------------------------------------------------------------


def test_a_sender_reads_her_own_requests_and_every_notice(seeded):
    answer = k.reader(seeded, now=k.NOW).requests_list(c.Own(k.ALICE))
    assert answer.complete, answer.reason
    assert _ids(answer) == {A1, P1, N1}
    rows = _by_id(answer)
    assert rows[A1]["state"] == "closed" and rows[A1]["closed_by"] == CAROL
    assert rows[P1]["kind"] == "problem" and rows[P1]["state"] == "open"


def test_a_person_without_the_flag_reads_neither_another_persons_request_nor_problem(seeded):
    assert _ids(k.reader(seeded, now=k.NOW).requests_list(c.Own(k.BOB))) == {B1, N1}


def test_a_receiver_and_an_all_caller_read_every_request(seeded):
    reader = k.reader(seeded, now=k.NOW)
    assert _ids(reader.requests_list(c.Own(CAROL), receiver=True)) == {A1, P1, B1, N1}
    assert _ids(reader.requests_list(c.All(), person="operator")) == {A1, P1, B1, N1}


def test_a_login_that_lost_the_flag_reads_only_its_own_and_its_closes_stand(seeded):
    reader = k.reader(seeded, now=k.NOW)
    assert _ids(reader.requests_list(c.Own(CAROL), receiver=False)) == {N1}
    alice = _by_id(reader.requests_list(c.Own(k.ALICE)))
    assert (alice[A1]["state"], alice[A1]["cause"]) == ("closed", "closed")
    assert (alice[A1]["closed_by"], alice[A1]["close_text"]) == (CAROL, "ok")


def test_a_source_or_named_reader_scope_reads_no_requests(seeded):
    reader = k.reader(seeded, now=k.NOW)
    with pytest.raises(ValueError):
        reader.requests_list(c.Source(k.W1))
    with pytest.raises(ValueError):
        reader.request_get(c.Reader("auditor", frozenset({c.KIND_REQUEST})), A1)


# --- the wire contract ------------------------------------------------------------------


def test_every_request_answers_exactly_the_wire_fields(seeded):
    rows = k.reader(seeded, now=k.NOW).requests_list(c.All()).data["requests"]
    assert rows
    for row in rows:
        assert set(row) == WIRE_FIELDS, row["id"]
        for gone in ("decided_by", "decided_at", "reason", "mirror", "live_by", "live_cause"):
            assert gone not in row


def test_a_closed_request_on_the_wire(seeded):
    row = _by_id(k.reader(seeded, now=k.NOW).requests_list(c.All()))[A1]
    assert row["state"] == "closed"
    assert (row["cause"], row["closed_by"], row["close_text"]) == ("closed", CAROL, "ok")
    assert datetime.fromisoformat(row["closed_at"]) == k.at(20)
    assert row["checkable"] is None and row["stale"] is None
    assert row["session_attached"] is False
    assert (row["issue"], row["posted"]) == (None, None)


def test_an_open_request_on_the_wire(seeded):
    row = _by_id(k.reader(seeded, now=k.NOW).requests_list(c.All()))[B1]
    assert row["state"] == "open"
    assert (row["cause"], row["closed_by"], row["closed_at"], row["close_text"]) == (
        None,
        None,
        None,
        None,
    )


def test_the_attached_session_is_a_flag_and_its_id_never_leaves(seeded):
    rows = _by_id(k.reader(seeded, now=k.NOW).requests_list(c.Own(CAROL), receiver=True))
    assert rows[P1]["session_attached"] is True
    assert S_ALICE not in json.dumps(rows[P1])
    got = k.reader(seeded, now=k.NOW).request_get(c.Own(CAROL), P1, receiver=True).data
    assert got["session_attached"] is True
    assert S_ALICE not in json.dumps({k_: v for k_, v in got.items() if k_ != "context"})


def test_the_issue_and_its_posting_on_the_wire(seeded):
    row = _by_id(k.reader(seeded, now=k.NOW).requests_list(c.All()))[P1]
    issue = dict(row["issue"])
    assert datetime.fromisoformat(issue.pop("at")) == k.at(21)
    assert issue == {
        "key": I1,
        "title": "Orbit panel freezes",
        "body": "Steps: open the panel.",
        "labels": ["bug"],
        "by": CAROL,
    }
    assert row["posted"] == {"url": "https://forge/issues/7"}
    json.dumps(row)  # the answer is plain JSON


# --- unread -----------------------------------------------------------------------------


def test_unread_follows_the_callers_own_seen_events(seeded, settle):
    reader = k.reader(seeded, now=k.NOW)
    alice = _by_id(reader.requests_list(c.Own(k.ALICE)))
    assert alice[A1]["unread"] is True  # carol closed it, alice has not opened it
    seeded.append([_event(k.ALICE, "s1", 30, c.REQUEST_SEEN, A1, STANDING_PERSON)])
    settle()
    alice = _by_id(reader.requests_list(c.Own(k.ALICE)))
    assert alice[A1]["unread"] is False
    # alice's seen event marks nothing read for carol.
    carol = _by_id(reader.requests_list(c.Own(CAROL), receiver=True))
    assert carol[B1]["unread"] is True


# --- one request --------------------------------------------------------------------------


def test_a_receiver_and_the_sender_read_one_request(seeded):
    reader = k.reader(seeded, now=k.NOW)
    for scope, receiver in ((c.Own(CAROL), True), (c.Own(k.ALICE), False), (c.All(), False)):
        answer = reader.request_get(scope, P1, receiver=receiver)
        assert answer.complete, answer.reason
        got = answer.data
        assert got["id"] == P1 and got["kind"] == "problem"
        assert WIRE_FIELDS <= set(got)


def test_a_non_receiver_reads_no_one_elses_request(seeded):
    reader = k.reader(seeded, now=k.NOW)
    assert reader.request_get(c.Own(k.BOB), P1).data is None
    assert reader.request_get(c.Own(CAROL), P1, receiver=False).data is None


def test_a_request_read_alone(seeded):
    reader = k.reader(seeded, now=k.NOW)
    got = reader.request_get(c.Own(k.ALICE), A1).data
    assert got["id"] == A1
    assert got["thread"] == [] and got["unread"] is True


def test_a_feedback_entry_is_never_a_request(seeded):
    reader = k.reader(seeded, now=k.NOW)
    assert reader.request_get(c.All(), FB1).data is None
    assert reader.request_get(c.All(), F0).data is None
    assert reader.request_get(c.All(), c.spool_key(k.ALICE, "nothing")).data is None
    with pytest.raises(ValueError):
        reader.request_get(c.All(), "")


# --- the list's own bound -------------------------------------------------------------------


def test_a_heavy_feedback_entry_never_cuts_the_list_short(seeded):
    clock = k.Clock()
    reader = rd.RecordReader(
        seeded,
        k.CONFIG,
        clock=clock,
        sleep=clock.sleep,
        now=lambda: k.NOW,
        limits=rd.Limits(bytes=len(CONTEXT) // 2),
    )
    answer = reader.requests_list(c.All())
    assert answer.complete, answer.reason
    assert _ids(answer) == {A1, P1, B1, N1}
    assert CONTEXT not in str(answer.data)
    # The same byte bound does cut a read that carries the feedback body.
    assert not reader.entries(c.All(), c.KIND_FEEDBACK).complete


def test_the_list_holds_at_most_its_bound_newest_filed_first(seeded):
    clock = k.Clock()
    reader = rd.RecordReader(
        seeded,
        k.CONFIG,
        clock=clock,
        sleep=clock.sleep,
        now=lambda: k.NOW,
        limits=rd.Limits(requests=2),
    )
    answer = reader.requests_list(c.All())
    assert answer.more is True
    assert [r["id"] for r in answer.data["requests"]] == [P1, N1]
