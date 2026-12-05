"""Filing: the one module that writes ``request`` entries.

Pins every caller-side rule (D2: decline needs a reason; decisions, ``live`` and
Notice withdrawals need a receiver; a request is withdrawn only by its sender
while it waits; ``live`` only follows an acceptance), the body each event
writes (D1, field names from the record contract; ``via`` only when given;
``standing`` never), the ``Target`` seam (D7: a named spool directory; D19:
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
    *, kind: str = st.KIND_ACCESS, state: str = st.STATE_WAITING, sender: str = ALICE
) -> st.Request:
    return st.Request(
        id=REQUEST_ID,
        kind=kind,
        title="Read the RF archive",
        text="for the lifetime study",
        sender=sender,
        filed_at=T0,
        origin="form",
        facts=MappingProxyType({}),
        subject_key=None,
        client_token=None,
        state=state,
        decided_by=None,
        decided_at=None,
        reason=None,
        closed_at=None,
        thread=(),
        mirror=None,
        seeded=False,
    )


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


# -- decide -------------------------------------------------------------------


def test_accept_writes_the_outcome_and_reason(_spool):
    filing.decide(request(), "accepted", "granted for a month", caller_is_receiver=True)
    assert only_line(_spool)["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_ACCEPTED,
        c.REQUEST_ID_FIELD: REQUEST_ID,
        "reason": "granted for a month",
    }


@pytest.mark.parametrize("reason", [None, ""])
def test_accept_needs_no_reason(_spool, reason):
    filing.decide(request(), "accepted", reason, caller_is_receiver=True)
    body = only_line(_spool)["body"]
    assert body[c.REQUEST_EVENT_FIELD] == c.REQUEST_ACCEPTED
    assert "reason" not in body


def test_decline_writes_the_reason_and_via(_spool):
    filing.decide(request(), "declined", "not this run", caller_is_receiver=True, via="host")
    assert only_line(_spool)["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_DECLINED,
        c.REQUEST_ID_FIELD: REQUEST_ID,
        "reason": "not this run",
        c.REQUEST_VIA_FIELD: "host",
    }


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_decline_needs_a_reason(_spool, reason):
    with pytest.raises(RequestRefused) as err:
        filing.decide(request(), "declined", reason, caller_is_receiver=True)
    assert err.value.reason == "reason_required"
    assert lines(_spool) == []


@pytest.mark.parametrize("outcome", ["accepted", "declined"])
def test_decide_needs_a_receiver(_spool, outcome):
    with pytest.raises(RequestRefused) as err:
        filing.decide(request(), outcome, "why", caller_is_receiver=False)
    assert err.value.reason == "not_receiver"
    assert lines(_spool) == []


@pytest.mark.parametrize(
    "state", [st.STATE_ACCEPTED, st.STATE_LIVE, st.STATE_DECLINED, st.STATE_WITHDRAWN]
)
def test_decide_needs_a_waiting_request(_spool, state):
    with pytest.raises(RequestRefused) as err:
        filing.decide(request(state=state), "accepted", None, caller_is_receiver=True)
    assert err.value.reason == "not_waiting"
    assert lines(_spool) == []


def test_decide_takes_only_accepted_or_declined(_spool):
    with pytest.raises(ValueError):
        filing.decide(request(), "withdrawn", "x", caller_is_receiver=True)
    assert lines(_spool) == []


# -- mark_live ----------------------------------------------------------------


def test_mark_live_writes_the_live_event(_spool):
    filing.mark_live(request(state=st.STATE_ACCEPTED), caller_is_receiver=True, via="host")
    assert only_line(_spool)["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_LIVE,
        c.REQUEST_ID_FIELD: REQUEST_ID,
        c.REQUEST_VIA_FIELD: "host",
    }


def test_mark_live_needs_a_receiver(_spool):
    with pytest.raises(RequestRefused) as err:
        filing.mark_live(request(state=st.STATE_ACCEPTED), caller_is_receiver=False)
    assert err.value.reason == "not_receiver"
    assert lines(_spool) == []


@pytest.mark.parametrize(
    "state", [st.STATE_WAITING, st.STATE_LIVE, st.STATE_DECLINED, st.STATE_WITHDRAWN]
)
def test_mark_live_needs_an_accepted_request(_spool, state):
    with pytest.raises(RequestRefused) as err:
        filing.mark_live(request(state=state), caller_is_receiver=True)
    assert err.value.reason == "not_accepted"
    assert lines(_spool) == []


def test_mark_live_writes_the_limits_cause_when_given(_spool):
    filing.mark_live(
        request(state=st.STATE_ACCEPTED),
        caller_is_receiver=True,
        via="host",
        cause=st.LIVE_CAUSE_LIMITS,
    )
    assert only_line(_spool)["body"][st.LIVE_CAUSE_FIELD] == st.LIVE_CAUSE_LIMITS


def test_mark_live_takes_only_the_limits_cause(_spool):
    with pytest.raises(ValueError):
        filing.mark_live(request(state=st.STATE_ACCEPTED), caller_is_receiver=True, cause="hunch")
    assert lines(_spool) == []


# -- a Notice is withdrawn, never answered -------------------------------------


@pytest.mark.parametrize("outcome", ["accepted", "declined"])
def test_a_notice_is_not_decided(_spool, outcome):
    with pytest.raises(RequestRefused) as err:
        filing.decide(NOTICE, outcome, "why", caller_is_receiver=True)
    assert err.value.reason == "notice_not_answered"
    assert err.value.detail == "A Notice is not answered. Withdraw it instead."
    assert lines(_spool) == []


@pytest.mark.parametrize("state", [st.STATE_WAITING, st.STATE_ACCEPTED])
def test_a_notice_is_not_marked_live(_spool, state):
    with pytest.raises(RequestRefused) as err:
        filing.mark_live(
            request(kind=st.KIND_NOTICE, sender=CAROL, state=state), caller_is_receiver=True
        )
    assert err.value.reason == "notice_not_answered"
    assert lines(_spool) == []


# -- withdraw -----------------------------------------------------------------


def test_sender_withdraws_a_waiting_request(_spool):
    filing.withdraw(request(), caller=ALICE, caller_is_receiver=False)
    assert only_line(_spool)["body"] == {
        c.REQUEST_EVENT_FIELD: c.REQUEST_WITHDRAWN,
        c.REQUEST_ID_FIELD: REQUEST_ID,
    }


@pytest.mark.parametrize("caller,receiver", [(BOB, False), (CAROL, True)])
def test_only_the_sender_withdraws_a_request(_spool, caller, receiver):
    with pytest.raises(RequestRefused) as err:
        filing.withdraw(request(), caller=caller, caller_is_receiver=receiver)
    assert err.value.reason == "not_sender"
    assert lines(_spool) == []


@pytest.mark.parametrize("state", [st.STATE_ACCEPTED, st.STATE_LIVE, st.STATE_DECLINED])
def test_withdraw_needs_a_waiting_request(_spool, state):
    with pytest.raises(RequestRefused) as err:
        filing.withdraw(request(state=state), caller=ALICE, caller_is_receiver=False)
    assert err.value.reason == "not_waiting"
    assert lines(_spool) == []


def test_any_receiver_withdraws_a_notice(_spool):
    filing.withdraw(NOTICE, caller="dave", caller_is_receiver=True)
    assert only_line(_spool)["body"][c.REQUEST_EVENT_FIELD] == c.REQUEST_WITHDRAWN


def test_a_person_does_not_withdraw_a_notice(_spool):
    with pytest.raises(RequestRefused) as err:
        filing.withdraw(NOTICE, caller=ALICE, caller_is_receiver=False)
    assert err.value.reason == "not_receiver"
    assert lines(_spool) == []


@pytest.mark.parametrize("state", [st.STATE_CLOSED, st.STATE_WITHDRAWN])
def test_a_closed_notice_is_not_withdrawn(_spool, state):
    notice = request(kind=st.KIND_NOTICE, sender=CAROL, state=state)
    with pytest.raises(RequestRefused) as err:
        filing.withdraw(notice, caller=CAROL, caller_is_receiver=True)
    assert err.value.reason == "not_waiting"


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
        lambda t: filing.decide(request(), "accepted", None, caller_is_receiver=True, target=t),
        lambda t: filing.mark_live(
            request(state=st.STATE_ACCEPTED), caller_is_receiver=True, target=t
        ),
        lambda t: filing.withdraw(request(), caller=ALICE, caller_is_receiver=False, target=t),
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


def test_a_seeded_filing_carries_no_subject_key(tmp_path):
    target = filing.Target(spool_dir=tmp_path / BOB, seeded=True)
    with pytest.raises(ValueError):
        filing.file("access", "t", "x", origin="scenario", facts={}, subject_key="k", target=target)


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
