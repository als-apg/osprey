"""Filing: the one module that writes ``request`` entries.

Pins every caller-side rule: a closed thread takes no reply, close or issue
(D5); a Notice is only withdrawn, by a receiver or the host; a decline needs a
reason and a checkable thread, a close a note and a thread nothing checks (or
a stale one); a request is withdrawn by its sender; the host's own causes need
the matching check, except on a seeded thread (D24); a stale mark needs a
check to go stale; an issue needs a receiver and no live issue (D15). Also the
body each event writes (field names from the record contract; ``via`` only
when given; ``standing`` never), the ``Target`` seam (a named spool directory;
back-dated time, stable entry id and ``seeded`` on a seeded filing) and that a
write the spool did not store is reported, never answered as sent.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from osprey.agent_record import contract as c
from osprey.requests import filing
from osprey.requests import state as st
from osprey.requests.errors import RequestNotWritten, RequestRefused

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)

ALICE = "alice"  # a person, the sender
BOB = "bob"  # another person
CAROL = "carol"  # a receiver

REQUEST_ID = c.spool_key(ALICE, "e1")


@pytest.fixture(autouse=True)
def _spool(tmp_path, monkeypatch) -> Path:
    """The acting identity's spool for the default Target; the record is on."""
    directory = tmp_path / "spool" / ALICE
    monkeypatch.setenv(c.SPOOL_DIR_ENV, str(directory))
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    return directory


def lines(directory: Path) -> list[dict[str, Any]]:
    """Every spool line in *directory*, open and sealed segments alike."""
    out: list[dict[str, Any]] = []
    if not directory.is_dir():
        return out
    for path in sorted(directory.iterdir()):
        if path.suffix in (c.OPEN_SUFFIX, c.SEALED_SUFFIX):
            out.extend(json.loads(raw) for raw in path.read_text().splitlines() if raw)
    return out


def only_line(directory: Path) -> dict[str, Any]:
    found = lines(directory)
    assert len(found) == 1, found
    assert found[0]["kind"] == c.KIND_REQUEST
    return found[0]


def request(
    *,
    kind: str = st.KIND_ACCESS,
    state: str = st.STATE_OPEN,
    sender: str = ALICE,
    facts: dict[str, Any] | None = None,
    subject_key: str | None = None,
    seeded: bool = False,
    stale: str | None = None,
    issue: dict[str, Any] | None = None,
    posted: dict[str, Any] | None = None,
) -> st.Request:
    closed = state == st.STATE_CLOSED
    return st.Request(
        id=REQUEST_ID,
        kind=kind,
        title="Read the RF archive",
        text="for the lifetime study",
        sender=sender,
        filed_at=T0,
        origin="form",
        facts=MappingProxyType(facts or {}),
        subject_key=subject_key,
        client_token=None,
        state=state,
        cause=st.CAUSE_CLOSED if closed else None,
        closed_by=CAROL if closed else None,
        closed_at=T0 if closed else None,
        close_text="done" if closed else None,
        thread=(),
        seeded=seeded,
        stale=stale,
        issue=MappingProxyType(issue) if issue is not None else None,
        posted=MappingProxyType(posted) if posted is not None else None,
    )


#: A thread a start checks: Access for write access on the sender's login.
START = request(subject_key=st.SUBJECT_WRITE_ACCESS)
#: A Machine data thread a start checks.
LIMIT = request(
    kind=st.KIND_MACHINE_DATA,
    facts={"channel": "SR:RF:V", "attempted_value": 5.0, "violation_type": "MAX_EXCEEDED"},
)
#: A Publish thread the CANOPY review checks.
CANOPY = request(kind=st.KIND_PUBLISH, subject_key="push-7")
#: A thread nothing checks.
PLAIN = request()
CLOSED = request(state=st.STATE_CLOSED)
ISSUE = {"key": "sp:carol:i1", "title": "t", "body": "b", "labels": (), "by": CAROL, "at": T0}
NOTICE = request(kind=st.KIND_NOTICE, sender=CAROL)


# -- errors ------------------------------------------------------------------


def test_refused_carries_its_reason_and_filing_re_exports_it():
    err = RequestRefused("not_sender")
    assert err.reason == "not_sender"
    assert filing.RequestRefused is RequestRefused


def test_refused_takes_only_a_known_reason():
    with pytest.raises(ValueError):
        RequestRefused("because")


# -- file ---------------------------------------------------------------------


def test_file_writes_the_filed_body_and_answers_the_request_id(_spool):
    rid = filing.file(
        "access",
        "Read the RF archive",
        "for the lifetime study",
        origin="form",
        facts={"system": "RF"},
    )
    line = only_line(_spool)
    assert line["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": "access",
        "title": "Read the RF archive",
        "text": "for the lifetime study",
        "origin": "form",
        "facts": {"system": "RF"},
    }
    assert rid == c.spool_key(ALICE, line["entry_id"])


def test_file_writes_subject_key_and_client_token_when_given(_spool):
    filing.file(
        "publish", "t", "x", origin="canopy", facts={}, subject_key="push-7", client_token="tok-1"
    )
    body = only_line(_spool)["body"]
    assert body[c.REQUEST_SUBJECT_KEY_FIELD] == "push-7"
    assert body[c.REQUEST_CLIENT_TOKEN_FIELD] == "tok-1"
    assert c.REQUEST_SEEDED_FIELD not in body
    assert c.STANDING_FIELD not in body


def test_file_refuses_an_unknown_kind(_spool):
    with pytest.raises(RequestRefused) as err:
        filing.file("coffee", "t", "x", origin="form", facts={})
    assert err.value.reason == "unknown_kind"
    assert lines(_spool) == []


@pytest.mark.parametrize("kind", st.KINDS)
def test_file_takes_every_kind(_spool, kind):
    filing.file(kind, "t", "x", origin="form", facts={})
    assert only_line(_spool)["body"]["kind"] == kind


def test_file_writes_the_attached_session(_spool):
    filing.file("problem", "t", "x", origin="form", facts={}, session_id="sess-42")
    assert only_line(_spool)["body"][c.REQUEST_SESSION_FIELD] == "sess-42"


@pytest.mark.parametrize("session_id", [None, ""])
def test_file_without_a_session_writes_none(_spool, session_id):
    filing.file("problem", "t", "x", origin="form", facts={}, session_id=session_id)
    assert c.REQUEST_SESSION_FIELD not in only_line(_spool)["body"]


def test_a_notice_attaches_no_session(_spool):
    with pytest.raises(ValueError):
        filing.file("notice", "t", "x", origin="form", facts={}, session_id="sess-42")
    assert lines(_spool) == []


def test_decide_and_mark_live_are_gone():
    assert not hasattr(filing, "decide")
    assert not hasattr(filing, "mark_live")


# -- reply --------------------------------------------------------------------


def test_reply_writes_text_and_names_the_request(_spool):
    filing.reply(request(), "any update?")
    assert only_line(_spool)["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_REPLY,
        c.REQUEST_ID_FIELD: REQUEST_ID,
        "text": "any update?",
    }


def test_reply_writes_via_when_given(_spool):
    filing.reply(request(), "on it", via="host")
    assert only_line(_spool)["body"][c.REQUEST_VIA_FIELD] == "host"


# -- reply ------------------------------------------------------------------


def test_reply_on_a_closed_thread_is_refused(_spool):
    with pytest.raises(RequestRefused) as err:
        filing.reply(CLOSED, "one more thing")
    assert err.value.reason == "closed"
    assert lines(_spool) == []


def test_reply_on_a_notice_is_refused(_spool):
    with pytest.raises(RequestRefused) as err:
        filing.reply(NOTICE, "thanks")
    assert err.value.reason == "notice_not_answered"
    assert lines(_spool) == []


# -- close: decline -----------------------------------------------------------


@pytest.mark.parametrize("thread", [START, LIMIT, CANOPY], ids=["access", "limit", "canopy"])
def test_a_receiver_declines_a_checkable_thread_with_a_reason(_spool, thread):
    filing.close(thread, "declined", "  not this run  ", caller_is_receiver=True)
    assert only_line(_spool)["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_CLOSED,
        c.REQUEST_ID_FIELD: REQUEST_ID,
        c.REQUEST_CAUSE_FIELD: "declined",
        "reason": "not this run",
    }


def test_a_decline_writes_via_when_given(_spool):
    filing.close(START, "declined", "no", caller_is_receiver=True, via="host")
    assert only_line(_spool)["body"][c.REQUEST_VIA_FIELD] == "host"


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_a_decline_without_reason_is_refused(_spool, reason):
    with pytest.raises(RequestRefused) as err:
        filing.close(START, "declined", reason, caller_is_receiver=True)
    assert err.value.reason == "reason_required"
    assert lines(_spool) == []


@pytest.mark.parametrize(
    "thread",
    [
        PLAIN,
        request(subject_key=st.SUBJECT_WRITE_ACCESS, stale="off the roster"),
        request(seeded=True),
    ],
    ids=["plain", "stale", "seeded"],
)
def test_a_receiver_cannot_decline_a_thread_nothing_checks(_spool, thread):
    with pytest.raises(RequestRefused) as err:
        filing.close(thread, "declined", "no", caller_is_receiver=True)
    assert err.value.reason == "not_checkable"
    assert lines(_spool) == []


# -- close: close -------------------------------------------------------------


@pytest.mark.parametrize(
    "thread",
    [PLAIN, request(subject_key=st.SUBJECT_WRITE_ACCESS, stale="off the roster")],
    ids=["plain", "stale"],
)
def test_a_receiver_closes_a_thread_nothing_checks_with_a_note(_spool, thread):
    filing.close(thread, "closed", "added to the RF group", caller_is_receiver=True)
    assert only_line(_spool)["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_CLOSED,
        c.REQUEST_ID_FIELD: REQUEST_ID,
        c.REQUEST_CAUSE_FIELD: "closed",
        "note": "added to the RF group",
    }


@pytest.mark.parametrize("note", [None, "", "  "])
def test_a_close_without_note_is_refused(_spool, note):
    with pytest.raises(RequestRefused) as err:
        filing.close(PLAIN, "closed", note, caller_is_receiver=True)
    assert err.value.reason == "note_required"
    assert lines(_spool) == []


@pytest.mark.parametrize("thread", [START, LIMIT, CANOPY], ids=["access", "limit", "canopy"])
def test_a_receiver_cannot_close_a_checkable_thread(_spool, thread):
    with pytest.raises(RequestRefused) as err:
        filing.close(thread, "closed", "done", caller_is_receiver=True)
    assert err.value.reason == "checkable"
    assert lines(_spool) == []


@pytest.mark.parametrize(("cause", "thread"), [("declined", START), ("closed", PLAIN)])
def test_only_a_receiver_declines_or_closes(_spool, cause, thread):
    with pytest.raises(RequestRefused) as err:
        filing.close(thread, cause, "why", caller_is_receiver=False, caller=ALICE)
    assert err.value.reason == "not_receiver"
    assert lines(_spool) == []


@pytest.mark.parametrize("cause", ["declined", "closed", "withdrawn"])
def test_a_closed_thread_takes_no_close(_spool, cause):
    with pytest.raises(RequestRefused) as err:
        filing.close(CLOSED, cause, "why", caller_is_receiver=True, caller=ALICE)
    assert err.value.reason == "closed"
    assert lines(_spool) == []


@pytest.mark.parametrize("cause", ["lifted", "library_added", "expired", "accepted"])
def test_close_takes_only_a_persons_causes(_spool, cause):
    with pytest.raises(ValueError):
        filing.close(START, cause, "x", caller_is_receiver=True)
    assert lines(_spool) == []


# -- close: withdraw ----------------------------------------------------------


def test_the_sender_withdraws_an_open_request(_spool):
    filing.withdraw(START, caller=ALICE, caller_is_receiver=False)
    assert only_line(_spool)["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_CLOSED,
        c.REQUEST_ID_FIELD: REQUEST_ID,
        c.REQUEST_CAUSE_FIELD: "withdrawn",
    }


def test_withdraw_is_close_with_withdrawn_and_keeps_a_note(_spool):
    filing.close(PLAIN, "withdrawn", "no longer needed", caller_is_receiver=False, caller=ALICE)
    body = only_line(_spool)["body"]
    assert (body[c.REQUEST_CAUSE_FIELD], body["note"]) == ("withdrawn", "no longer needed")


@pytest.mark.parametrize(("caller", "receiver"), [(BOB, False), (CAROL, True), (None, True)])
def test_only_the_sender_withdraws_a_request(_spool, caller, receiver):
    with pytest.raises(RequestRefused) as err:
        filing.close(PLAIN, "withdrawn", None, caller=caller, caller_is_receiver=receiver)
    assert err.value.reason == "not_sender"
    assert lines(_spool) == []


@pytest.mark.parametrize("via", [None, "host"])
def test_a_receiver_or_the_host_withdraws_a_notice(_spool, via):
    filing.withdraw(NOTICE, caller="dave", caller_is_receiver=True, via=via)
    body = only_line(_spool)["body"]
    assert body[c.REQUEST_CAUSE_FIELD] == "withdrawn"
    assert body.get(c.REQUEST_VIA_FIELD) == via


def test_a_person_does_not_withdraw_a_notice(_spool):
    with pytest.raises(RequestRefused) as err:
        filing.withdraw(NOTICE, caller=ALICE, caller_is_receiver=False)
    assert err.value.reason == "not_receiver"
    assert lines(_spool) == []


def test_a_closed_notice_is_not_withdrawn(_spool):
    notice = request(kind=st.KIND_NOTICE, sender=CAROL, state=st.STATE_CLOSED)
    with pytest.raises(RequestRefused) as err:
        filing.withdraw(notice, caller=CAROL, caller_is_receiver=True)
    assert err.value.reason == "closed"


# -- a Notice takes nothing but a withdrawal ----------------------------------


@pytest.mark.parametrize(
    "act",
    [
        lambda: filing.reply(NOTICE, "hi"),
        lambda: filing.close(NOTICE, "declined", "no", caller_is_receiver=True),
        lambda: filing.close(NOTICE, "closed", "done", caller_is_receiver=True),
        lambda: filing.confirm_issue(NOTICE, "t", "b", caller_is_receiver=True),
        lambda: filing.mark_stale(NOTICE, "gone"),
        lambda: filing.close_by_host(NOTICE, "lifted", "x"),
    ],
    ids=["reply", "decline", "close", "issue", "stale", "host"],
)
def test_any_answer_on_a_notice_but_withdraw_is_refused(_spool, act):
    with pytest.raises(RequestRefused) as err:
        act()
    assert err.value.reason == "notice_not_answered"
    assert lines(_spool) == []


# -- close_by_host --------------------------------------------------------------


@pytest.mark.parametrize(
    ("thread", "cause", "text", "field"),
    [
        (LIMIT, "lifted", "the built limits admit 5.0 on SR:RF:V", "note"),
        (START, "lifted", "the tier of alice now writes", "note"),
        (CANOPY, "library_added", None, None),
        (CANOPY, "library_rejected", "duplicate of an existing panel", "reason"),
    ],
)
def test_the_host_closes_with_what_it_observed(_spool, thread, cause, text, field):
    filing.close_by_host(thread, cause, text)
    body = only_line(_spool)["body"]
    expected = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_CLOSED,
        c.REQUEST_ID_FIELD: REQUEST_ID,
        c.REQUEST_CAUSE_FIELD: cause,
        c.REQUEST_VIA_FIELD: filing.VIA_HOST,
    }
    if field is not None:
        expected[field] = text
    assert body == expected


@pytest.mark.parametrize(
    ("thread", "cause"),
    [
        (PLAIN, "lifted"),
        (CANOPY, "lifted"),
        (LIMIT, "library_added"),
        (PLAIN, "library_rejected"),
        (request(subject_key=st.SUBJECT_WRITE_ACCESS, stale="off the roster"), "lifted"),
    ],
)
def test_a_host_cause_needs_the_matching_check(_spool, thread, cause):
    with pytest.raises(RequestRefused) as err:
        filing.close_by_host(thread, cause, "x")
    assert err.value.reason == "not_checkable"
    assert lines(_spool) == []


@pytest.mark.parametrize("cause", ["declined", "closed", "withdrawn", "expired"])
def test_the_host_writes_only_its_own_causes_on_an_unseeded_thread(_spool, cause):
    with pytest.raises(ValueError):
        filing.close_by_host(START, cause, "x")
    assert lines(_spool) == []


@pytest.mark.parametrize("cause", st.WRITTEN_CAUSES)
def test_the_host_closes_a_seeded_thread_with_any_cause(_spool, cause):
    filing.close_by_host(request(seeded=True), cause, "seeded answer")
    body = only_line(_spool)["body"]
    assert body[c.REQUEST_CAUSE_FIELD] == cause
    assert body[c.REQUEST_VIA_FIELD] == filing.VIA_HOST


def test_a_seeded_decline_still_needs_its_reason(_spool):
    with pytest.raises(RequestRefused) as err:
        filing.close_by_host(request(seeded=True), "declined", None)
    assert err.value.reason == "reason_required"


def test_the_host_does_not_close_a_closed_thread(_spool):
    with pytest.raises(RequestRefused) as err:
        filing.close_by_host(
            request(subject_key=st.SUBJECT_WRITE_ACCESS, state=st.STATE_CLOSED), "lifted"
        )
    assert err.value.reason == "closed"


def test_a_host_close_folds_to_the_cause(tmp_path):
    """What close_by_host writes is what the fold accepts from the host."""
    host = tmp_path / "host"
    filing.close_by_host(LIMIT, "lifted", "admitted", target=filing.Target(spool_dir=host))
    filed = c.Entry(
        key=REQUEST_ID,
        kind=c.KIND_REQUEST,
        ts=T0,
        identity=ALICE,
        body={
            c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
            "kind": LIMIT.kind,
            "title": "t",
            "text": "x",
            "origin": "form",
            "facts": dict(LIMIT.facts),
            c.STANDING_FIELD: st.STANDING_PERSON,
        },
    )
    [line] = lines(host)
    closed = c.Entry(
        key=c.spool_key("host", line["entry_id"]),
        kind=c.KIND_REQUEST,
        ts=T0 + timedelta(hours=1),
        identity="host",
        body={**line["body"], c.STANDING_FIELD: st.STANDING_HOST},
    )
    folded = st.fold([filed, closed], now=T0 + timedelta(days=1))[REQUEST_ID]
    assert (folded.state, folded.cause, folded.close_text) == ("closed", "lifted", "admitted")


# -- mark_stale ---------------------------------------------------------------


def test_the_host_marks_a_checkable_thread_stale(_spool):
    filing.mark_stale(START, "  alice is off the roster ")
    assert only_line(_spool)["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_STALE,
        c.REQUEST_ID_FIELD: REQUEST_ID,
        "reason": "alice is off the roster",
        c.REQUEST_VIA_FIELD: filing.VIA_HOST,
    }


@pytest.mark.parametrize(
    ("thread", "reason"),
    [
        (PLAIN, "not_checkable"),
        (request(subject_key=st.SUBJECT_WRITE_ACCESS, stale="already"), "not_checkable"),
        (request(subject_key=st.SUBJECT_WRITE_ACCESS, state=st.STATE_CLOSED), "closed"),
    ],
)
def test_a_stale_mark_needs_an_open_checkable_thread(_spool, thread, reason):
    with pytest.raises(RequestRefused) as err:
        filing.mark_stale(thread, "gone")
    assert err.value.reason == reason
    assert lines(_spool) == []


def test_a_stale_mark_needs_a_reason(_spool):
    with pytest.raises(RequestRefused) as err:
        filing.mark_stale(START, " ")
    assert err.value.reason == "reason_required"


# -- confirm_issue --------------------------------------------------------------


def test_a_receiver_confirms_an_issue(_spool):
    filing.confirm_issue(
        PLAIN, " RF archive access ", "body text", ["access", " ", "rf"], caller_is_receiver=True
    )
    assert only_line(_spool)["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_ISSUE,
        c.REQUEST_ID_FIELD: REQUEST_ID,
        "title": "RF archive access",
        "body": "body text",
        "labels": ["access", "rf"],
    }


def test_only_a_receiver_confirms_an_issue(_spool):
    with pytest.raises(RequestRefused) as err:
        filing.confirm_issue(PLAIN, "t", "b", caller_is_receiver=False)
    assert err.value.reason == "not_receiver"
    assert lines(_spool) == []


def test_a_closed_thread_takes_no_issue(_spool):
    with pytest.raises(RequestRefused) as err:
        filing.confirm_issue(CLOSED, "t", "b", caller_is_receiver=True)
    assert err.value.reason == "closed"


@pytest.mark.parametrize(
    "posted", [None, {"url": "https://x/1"}, {"error": "busy", "permanent": False}]
)
def test_a_live_issue_refuses_a_second(_spool, posted):
    thread = request(issue=ISSUE, posted=posted)
    assert st.has_live_issue(thread)
    with pytest.raises(RequestRefused) as err:
        filing.confirm_issue(thread, "t", "b", caller_is_receiver=True)
    assert err.value.reason == "has_issue"
    assert lines(_spool) == []


def test_an_issue_after_a_permanent_posting_failure_is_accepted(_spool):
    thread = request(issue=ISSUE, posted={"error": "422 labels", "permanent": True})
    filing.confirm_issue(thread, "again", "b", ["rf"], caller_is_receiver=True)
    assert only_line(_spool)["body"]["title"] == "again"


def test_an_issue_needs_a_title(_spool):
    with pytest.raises(ValueError):
        filing.confirm_issue(PLAIN, "  ", "b", caller_is_receiver=True)
    assert lines(_spool) == []


# -- mark_seen ----------------------------------------------------------------


def test_mark_seen_writes_the_seen_event(_spool):
    filing.mark_seen(request(), "e9")
    assert only_line(_spool)["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_SEEN,
        c.REQUEST_ID_FIELD: REQUEST_ID,
        filing.SEEN_UPTO_FIELD: "e9",
    }


# -- the Target seam ----------------------------------------------------------


def test_a_target_directory_takes_the_line_and_names_the_sender(tmp_path, _spool):
    bob = tmp_path / "app" / BOB
    rid = filing.file("access", "t", "x", origin="form", facts={}, target=filing.Target(bob))
    line = only_line(bob)
    assert rid == c.spool_key(BOB, line["entry_id"])
    assert lines(_spool) == []


@pytest.mark.parametrize(
    "act",
    [
        lambda t: filing.reply(request(), "hi", target=t),
        lambda t: filing.close(START, "declined", "no", caller_is_receiver=True, target=t),
        lambda t: filing.close(PLAIN, "closed", "done", caller_is_receiver=True, target=t),
        lambda t: filing.withdraw(request(), caller=ALICE, caller_is_receiver=False, target=t),
        lambda t: filing.close_by_host(LIMIT, "lifted", "admitted", target=t),
        lambda t: filing.mark_stale(START, "gone", target=t),
        lambda t: filing.confirm_issue(PLAIN, "t", "b", caller_is_receiver=True, target=t),
        lambda t: filing.mark_seen(request(), "e9", target=t),
    ],
)
def test_every_event_writes_to_the_target_directory(tmp_path, _spool, act):
    host = tmp_path / "app" / "host"
    act(filing.Target(spool_dir=host))
    assert only_line(host)["body"][c.REQUEST_ID_FIELD] == REQUEST_ID
    assert lines(_spool) == []


def test_a_seeded_filing_is_back_dated_with_a_stable_id_and_marked(tmp_path, _spool):
    login = tmp_path / "seed" / BOB
    at = T0 - timedelta(days=3)
    target = filing.Target(spool_dir=login, ts=at, entry_id="seed-scenario-1", seeded=True)
    rid = filing.file("problem", "t", "x", origin="scenario", facts={}, target=target)
    line = only_line(login)
    assert line["entry_id"] == "seed-scenario-1"
    assert datetime.fromisoformat(line["ts"]) == at
    assert line["body"][c.REQUEST_SEEDED_FIELD] is True
    assert rid == c.spool_key(BOB, "seed-scenario-1")


def test_time_and_entry_id_reach_the_default_spool_too(_spool):
    target = filing.Target(ts=T0, entry_id="fixed-1")
    rid = filing.file("access", "t", "x", origin="form", facts={}, target=target)
    line = only_line(_spool)
    assert (line["entry_id"], datetime.fromisoformat(line["ts"])) == ("fixed-1", T0)
    assert rid == c.spool_key(ALICE, "fixed-1")


def test_a_seeded_filing_carries_its_subject_key(tmp_path):
    login = tmp_path / BOB
    target = filing.Target(spool_dir=login, seeded=True)
    filing.file(
        "access",
        "t",
        "x",
        origin="scenario",
        facts={},
        subject_key=st.SUBJECT_WRITE_ACCESS,
        target=target,
    )
    body = only_line(login)["body"]
    assert body[c.REQUEST_SUBJECT_KEY_FIELD] == st.SUBJECT_WRITE_ACCESS
    assert body[c.REQUEST_SEEDED_FIELD] is True


def test_seeded_marks_only_a_filing(tmp_path):
    host = tmp_path / "host"
    filing.reply(request(), "hi", target=filing.Target(spool_dir=host, seeded=True))
    assert c.REQUEST_SEEDED_FIELD not in only_line(host)["body"]


@pytest.mark.parametrize(
    "target",
    [
        filing.Target(entry_id="has space"),
        filing.Target(ts=datetime(2026, 12, 1, 9, 0)),  # naive
    ],
)
def test_a_bad_target_is_a_caller_error(_spool, target):
    with pytest.raises(ValueError):
        filing.file("access", "t", "x", origin="form", facts={}, target=target)
    assert lines(_spool) == []


# -- a write the spool did not store ------------------------------------------


@pytest.mark.parametrize("to_dir", [False, True])
def test_record_off_is_not_a_send(tmp_path, monkeypatch, to_dir):
    monkeypatch.setenv(c.RECORD_OFF_ENV, c.RECORD_OFF_VALUE)
    target = filing.Target(spool_dir=tmp_path / BOB) if to_dir else filing.Target()
    with pytest.raises(RequestNotWritten):
        filing.file("access", "t", "x", origin="form", facts={}, target=target)
    with pytest.raises(RequestNotWritten):
        filing.reply(request(), "hi", target=target)
    assert lines(tmp_path / BOB) == []


def test_a_failed_write_is_not_a_send(tmp_path):
    blocker = tmp_path / "file-not-dir"
    blocker.write_text("")
    with pytest.raises(RequestNotWritten):
        filing.reply(request(), "hi", target=filing.Target(spool_dir=blocker / BOB))
