"""The send sequence: standing from the record, duplicates, read-back, attachment.

:class:`FoldRecord` stands in for the record service: it reads every spool line
the test's logins wrote, stamps each with its author's standing as ingest
would, folds them with :func:`osprey.requests.state.fold` and answers the two
request reads under one login. The route tests reuse it.

Also pins :func:`osprey.requests.submit.request_from_json` (every wire field
round-trips) and :func:`osprey.requests.submit.classify_limit` (D8).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from osprey.agent_record import contract as c
from osprey.agent_record.client import ClientAnswer
from osprey.agent_record.reader import _request_json
from osprey.requests import filing, submit
from osprey.requests import state as st
from osprey.requests.access import visible
from osprey.requests.errors import RequestNotWritten, RequestRefused
from osprey_connectors.control_system import ChannelLimitsConfig
from tests.fixtures.web_terminal_render import terminal_render

ALICE = "alice"  # a person
BOB = "bob"  # a person
CAROL = "carol"  # a receiver
CARD = "card"  # a shared card: no person

STANDINGS: dict[str, str | None] = {
    ALICE: st.STANDING_PERSON,
    BOB: st.STANDING_PERSON,
    CAROL: st.STANDING_RECEIVER,
    CARD: None,
}


def spool_lines(directory: Path) -> list[dict[str, Any]]:
    """Every spool line in *directory*."""
    out: list[dict[str, Any]] = []
    if not directory.is_dir():
        return out
    for path in sorted(directory.iterdir()):
        if path.suffix in (c.OPEN_SUFFIX, c.SEALED_SUFFIX):
            out.extend(json.loads(raw) for raw in path.read_text().splitlines() if raw)
    return out


class FoldRecord:
    """The record's request reads for *login*, folded from the spools under *root*.

    ``hidden`` request ids are not answered yet (ingest has not got there);
    ``lagging`` request ids and turn keys are still pending ingest, so only a
    read that waits with a :class:`~osprey.agent_record.contract.Drain` sees
    them; ``unavailable`` makes every read answer unavailable; ``turns`` are
    the entries :meth:`full_entry` answers.
    """

    def __init__(self, root: Path, login: str, standings: Mapping[str, str | None] = STANDINGS):
        self.root = root
        self.login = login
        self.standings = dict(standings)
        self.hidden: set[str] = set()
        self.lagging: set[str] = set()
        self.unavailable: str | None = None
        self.turns: dict[str, Any] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def calls_to(self, name: str) -> list[dict[str, Any]]:
        return [kwargs for called, kwargs in self.calls if called == name]

    def entries(self) -> Iterable[c.Entry]:
        if not self.root.is_dir():
            return
        for directory in sorted(p for p in self.root.iterdir() if p.is_dir()):
            standing = self.standings.get(directory.name)
            for line in spool_lines(directory):
                body = dict(line["body"])
                body.pop(c.STANDING_FIELD, None)
                if standing is not None:
                    body[c.STANDING_FIELD] = standing
                yield c.Entry(
                    key=c.spool_key(directory.name, line["entry_id"]),
                    kind=line["kind"],
                    ts=datetime.fromisoformat(line["ts"]),
                    identity=directory.name,
                    body=body,
                )

    def _visible(self, wait: Any = None) -> list[st.Request]:
        receiver = self.standings.get(self.login) == st.STANDING_RECEIVER
        drained = isinstance(wait, c.Drain)
        folded = st.fold(self.entries(), now=datetime.now(UTC))
        return sorted(
            (
                r
                for r in folded.values()
                if r.id not in self.hidden
                and (drained or r.id not in self.lagging)
                and visible(r, self.login, receiver=receiver)
            ),
            key=lambda r: r.filed_at,
            reverse=True,
        )

    def requests_list(self, *, wait: Any = None) -> ClientAnswer:
        self.calls.append(("requests_list", {"wait": wait}))
        if self.unavailable:
            return ClientAnswer.failed(self.unavailable)
        standing = self.standings.get(self.login)
        return ClientAnswer(
            data={
                "requests": [_request_json(r, unread=False) for r in self._visible(wait)],
                "caller_is_person": standing in (st.STANDING_PERSON, st.STANDING_RECEIVER),
                "caller_is_receiver": standing == st.STANDING_RECEIVER,
                "receiver_posture": "present",
                "tracker_configured": False,
            },
            complete=True,
        )

    def request_get(self, request_id: str, *, wait: Any = None) -> ClientAnswer:
        self.calls.append(("request_get", {"request_id": request_id, "wait": wait}))
        if self.unavailable:
            return ClientAnswer.failed(self.unavailable)
        found = next((r for r in self._visible(wait) if r.id == request_id), None)
        data = None if found is None else {**_request_json(found, unread=False), "context": None}
        return ClientAnswer(data=data, complete=True)

    def full_entry(self, key: str, *, wait: Any = None, **_: Any) -> ClientAnswer:
        self.calls.append(("full_entry", {"key": key, "wait": wait}))
        if self.unavailable:
            return ClientAnswer.failed(self.unavailable)
        if key in self.lagging and not isinstance(wait, c.Drain):
            return ClientAnswer(data=None, complete=True)
        return ClientAnswer(data=self.turns.get(key), complete=True)


@pytest.fixture(autouse=True)
def _record_on(monkeypatch):
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "spool"


def send(record: FoldRecord, root: Path, **overrides: Any) -> submit.Sent:
    fields: dict[str, Any] = {
        "kind": st.KIND_ACCESS,
        "title": "Write the RF setpoint",
        "text": "for the conditioning run",
        "origin": "chip",
        "facts": {"tool": "channel_write"},
        "subject_key": "channel_write:tier",
    }
    fields.update(overrides)
    return submit.submit(record, spool_dir=root / record.login, **fields)


# -- the happy path ------------------------------------------------------------


def test_a_send_files_once_and_answers_the_request_read_back(root):
    record = FoldRecord(root, ALICE)
    sent = send(record, root, client_token="t1")

    assert sent.duplicate is False
    assert sent.request["sender"] == ALICE
    assert sent.request["state"] == st.STATE_OPEN
    assert sent.request["client_token"] == "t1"
    assert sent.request["facts"] == {"tool": "channel_write"}
    [line] = spool_lines(root / ALICE)
    assert line["body"]["event"] == c.REQUEST_FILED
    assert sent.request["id"] == c.spool_key(ALICE, line["entry_id"])


def test_read_back_waits_for_ingest_of_the_callers_spool(root):
    record = FoldRecord(root, ALICE)
    send(record, root)
    [get] = record.calls_to("request_get")
    assert isinstance(get["wait"], c.Drain)


def test_the_list_read_first_decides_standing(root):
    record = FoldRecord(root, ALICE)
    send(record, root)
    assert record.calls[0][0] == "requests_list"


# -- standing ------------------------------------------------------------------


def test_a_login_with_no_person_files_nothing(root):
    record = FoldRecord(root, CARD)
    with pytest.raises(submit.NotAPerson):
        send(record, root)
    assert spool_lines(root / CARD) == []


def test_a_notice_from_a_person_who_is_no_receiver_is_refused(root):
    record = FoldRecord(root, ALICE)
    with pytest.raises(RequestRefused) as refused:
        send(record, root, kind=st.KIND_NOTICE, subject_key=None)
    assert refused.value.reason == "not_receiver"
    assert spool_lines(root / ALICE) == []


def test_a_receiver_posts_a_notice(root):
    record = FoldRecord(root, CAROL)
    sent = send(record, root, kind=st.KIND_NOTICE, subject_key=None, origin="form")
    assert sent.request["kind"] == st.KIND_NOTICE


def test_an_unknown_kind_is_refused(root):
    record = FoldRecord(root, ALICE)
    with pytest.raises(RequestRefused) as refused:
        send(record, root, kind="coffee")
    assert refused.value.reason == "unknown_kind"


def test_a_record_that_cannot_be_asked_raises_before_writing(root):
    record = FoldRecord(root, ALICE)
    record.unavailable = "agent-record is unreachable"
    with pytest.raises(submit.RecordUnavailable, match="unreachable"):
        send(record, root)
    assert spool_lines(root / ALICE) == []


# -- duplicates and retries ----------------------------------------------------


def test_a_second_send_with_the_same_subject_answers_the_waiting_request(root):
    record = FoldRecord(root, ALICE)
    first = send(record, root)
    again = send(record, root, title="Write it, please")

    assert again.duplicate is True
    assert again.request["id"] == first.request["id"]
    assert len(spool_lines(root / ALICE)) == 1


def test_another_persons_waiting_request_is_no_duplicate(root):
    bob = FoldRecord(root, BOB)
    send(bob, root)
    alice = FoldRecord(root, ALICE)
    mine = send(alice, root)
    assert mine.duplicate is False
    assert mine.request["sender"] == ALICE


def test_a_request_without_subject_key_is_never_a_duplicate(root):
    record = FoldRecord(root, ALICE)
    send(record, root, subject_key=None, origin="form")
    again = send(record, root, subject_key=None, origin="form")
    assert again.duplicate is False
    assert len(spool_lines(root / ALICE)) == 2


def test_a_retry_with_the_same_client_token_answers_what_landed(root):
    record = FoldRecord(root, ALICE)
    original = record.request_get

    def never_shows(request_id: str, *, wait: Any = None) -> ClientAnswer:
        original(request_id, wait=wait)
        return ClientAnswer(data=None, complete=True)

    record.request_get = never_shows  # type: ignore[method-assign]
    with pytest.raises(submit.NotConfirmed) as lost:
        send(record, root, subject_key=None, origin="form", client_token="tok-1")
    assert len(record.calls_to("request_get")) == submit.READ_BACK_ATTEMPTS

    record.request_get = original  # type: ignore[method-assign]
    retry = send(record, root, subject_key=None, origin="form", client_token="tok-1")
    assert retry.request["id"] == lost.value.request_id
    assert retry.duplicate is False
    assert len(spool_lines(root / ALICE)) == 1


def test_a_retry_while_ingest_lags_still_finds_what_landed(root):
    """The retry after a 504 is the case where ingest is behind: the request is
    in the spool but not in an undrained list. The send reads the list drained."""
    record = FoldRecord(root, ALICE)
    first = send(record, root, subject_key=None, origin="form", client_token="tok-lag")
    record.lagging.add(first.request["id"])

    retry = send(record, root, subject_key=None, origin="form", client_token="tok-lag")
    assert retry.request["id"] == first.request["id"]
    assert len(spool_lines(root / ALICE)) == 1
    assert isinstance(record.calls_to("requests_list")[-1]["wait"], c.Drain)


def test_a_duplicate_while_ingest_lags_is_still_a_duplicate(root):
    record = FoldRecord(root, ALICE)
    first = send(record, root)
    record.lagging.add(first.request["id"])

    again = send(record, root, title="Write it, please")
    assert again.duplicate is True
    assert again.request["id"] == first.request["id"]
    assert len(spool_lines(root / ALICE)) == 1


def test_a_token_of_another_sender_does_not_match(root):
    bob = FoldRecord(root, CAROL)
    send(bob, root, subject_key=None, origin="form", client_token="same")
    alice = FoldRecord(root, ALICE)
    mine = send(alice, root, subject_key=None, origin="form", client_token="same")
    assert mine.request["sender"] == ALICE


# -- failures ------------------------------------------------------------------


def test_a_write_the_spool_did_not_store_is_reported(root, monkeypatch):
    monkeypatch.setenv(c.RECORD_OFF_ENV, c.RECORD_OFF_VALUE)
    record = FoldRecord(root, ALICE)
    with pytest.raises(RequestNotWritten):
        send(record, root)


def test_read_back_counts_an_unavailable_read_as_not_shown(root):
    record = FoldRecord(root, ALICE)
    answers = iter(
        [ClientAnswer.failed("down"), ClientAnswer(data={"id": "x", "state": "waiting"})]
    )
    record.request_get = lambda request_id, *, wait=None: next(answers)  # type: ignore[method-assign]
    assert submit.read_back(record, "x", lambda d: True)["id"] == "x"


def test_read_back_gives_up_at_the_bound(root):
    record = FoldRecord(root, ALICE)
    with pytest.raises(submit.NotConfirmed) as lost:
        submit.read_back(record, "sp:alice:missing", lambda d: True, attempts=3)
    assert lost.value.request_id == "sp:alice:missing"
    assert len(record.calls_to("request_get")) == 3


# -- the JSON a read answers ---------------------------------------------------


def test_request_from_json_round_trips_the_record_shape(root):
    record = FoldRecord(root, ALICE)
    sent = send(record, root)
    folded = submit.request_from_json(sent.request)
    assert folded.id == sent.request["id"]
    assert folded.filed_at.tzinfo is not None
    assert dict(folded.facts) == {"tool": "channel_write"}
    assert folded.thread == ()


def test_request_from_json_refuses_what_is_no_request():
    with pytest.raises(ValueError):
        submit.request_from_json({"title": "no id"})


def test_a_send_attaches_the_session_and_the_record_says_so(root):
    record = FoldRecord(root, ALICE)
    sent = send(record, root, session_id="sess-42")
    [line] = spool_lines(root / ALICE)
    assert line["body"][c.REQUEST_SESSION_FIELD] == "sess-42"
    assert sent.request["session_attached"] is True
    assert submit.request_from_json(sent.request).session_id == submit.SESSION_WITHHELD


def test_a_send_without_a_session_attaches_none(root):
    record = FoldRecord(root, ALICE)
    sent = send(record, root)
    [line] = spool_lines(root / ALICE)
    assert c.REQUEST_SESSION_FIELD not in line["body"]
    assert sent.request["session_attached"] is False
    assert submit.request_from_json(sent.request).session_id is None


def _entry(login: str, entry_id: str, at: datetime, body: dict[str, Any], standing: str) -> c.Entry:
    return c.Entry(
        key=c.spool_key(login, entry_id),
        kind=c.KIND_REQUEST,
        ts=at,
        identity=login,
        body={**body, c.STANDING_FIELD: standing},
    )


def test_request_from_json_round_trips_every_wire_field():
    """A request with every field set reads back to the same JSON."""
    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    rid = c.spool_key(ALICE, "f1")
    ev = {c.REQUEST_ID_FIELD: rid}
    entries = [
        _entry(
            ALICE,
            "f1",
            t0,
            {
                c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
                "kind": st.KIND_ACCESS,
                "title": "Write the RF setpoint",
                "text": "for conditioning",
                "origin": "chip",
                "facts": {"reason": "tier_never", "tool": "channel_write"},
                c.REQUEST_SUBJECT_KEY_FIELD: "channel_write:tier",
                c.REQUEST_CLIENT_TOKEN_FIELD: "tok-1",
                c.REQUEST_SESSION_FIELD: "sess-42",
            },
            st.STANDING_PERSON,
        ),
        _entry(
            CAROL,
            "r1",
            t0 + timedelta(minutes=1),
            {**ev, c.REQUEST_EVENT_FIELD: c.REQUEST_REPLY, "text": "looking", "via": "host"},
            st.STANDING_RECEIVER,
        ),
        _entry(
            "host",
            "s1",
            t0 + timedelta(minutes=2),
            {**ev, c.REQUEST_EVENT_FIELD: c.REQUEST_STALE, "reason": "alice is off the roster"},
            st.STANDING_HOST,
        ),
        _entry(
            CAROL,
            "i1",
            t0 + timedelta(minutes=3),
            {
                **ev,
                c.REQUEST_EVENT_FIELD: c.REQUEST_ISSUE,
                "title": "RF access",
                "body": "b",
                "labels": ["access"],
            },
            st.STANDING_RECEIVER,
        ),
        c.Entry(
            key=c.spool_key(c.RECORD_SERVICE_IDENTITY, "p1"),
            kind=c.KIND_REQUEST,
            ts=t0 + timedelta(minutes=4),
            identity=c.RECORD_SERVICE_IDENTITY,
            body={
                **ev,
                c.REQUEST_EVENT_FIELD: c.REQUEST_POSTED,
                c.REQUEST_ISSUE_FIELD: c.spool_key(CAROL, "i1"),
                "url": "https://tracker/1",
            },
        ),
        c.Entry(
            key=c.spool_key(c.RECORD_SERVICE_IDENTITY, "c1"),
            kind=c.KIND_REQUEST,
            ts=t0 + timedelta(minutes=5),
            identity=c.RECORD_SERVICE_IDENTITY,
            body={**ev, c.REQUEST_EVENT_FIELD: c.REQUEST_CHANGE, "skipped": "no limits repo"},
        ),
        _entry(
            CAROL,
            "x1",
            t0 + timedelta(minutes=6),
            {**ev, c.REQUEST_EVENT_FIELD: c.REQUEST_CLOSED, "cause": "closed", "note": "done"},
            st.STANDING_RECEIVER,
        ),
    ]
    folded = st.fold(entries, now=t0 + timedelta(days=1))[rid]
    assert (folded.state, folded.stale, folded.posted) == (
        "closed",
        "alice is off the roster",
        {"url": "https://tracker/1"},
    )
    wire = json.loads(json.dumps(_request_json(folded, unread=True)))
    assert wire["issue"] is not None and wire["change"] is not None and wire["thread"]
    back = submit.request_from_json(wire)
    assert _request_json(back, unread=True) == wire
    assert back.stale == "alice is off the roster"
    assert back.issue["at"] == t0 + timedelta(minutes=3)
    assert back.cause == "closed" and back.closed_by == CAROL


def test_request_from_json_of_an_open_request_round_trips(root):
    record = FoldRecord(root, ALICE)
    sent = send(record, root, client_token="t1")
    wire = json.loads(json.dumps(dict(sent.request)))
    wire.pop("context", None)
    assert _request_json(submit.request_from_json(wire), unread=wire["unread"]) == wire


def test_a_request_read_back_from_json_takes_the_filing_rules(root):
    """A route answers from the JSON it read: the rules hold on that request."""
    record = FoldRecord(root, ALICE)
    sent = send(record, root, kind=st.KIND_PROBLEM, subject_key=None, origin="form")
    request = submit.request_from_json(sent.request)
    with pytest.raises(RequestRefused) as err:
        filing.close(request, "declined", "no", caller_is_receiver=True)
    assert err.value.reason == "not_checkable"


# -- classify_limit (D8) ---------------------------------------------------------

LIMITS = {
    "SR:RF:V": ChannelLimitsConfig(
        "SR:RF:V", min_value=0.0, max_value=10.0, max_step=0.5, writable=True
    ),
    "SR:RF:RO": ChannelLimitsConfig("SR:RF:RO", min_value=0.0, max_value=10.0, writable=False),
    "SR:RF:ENUM": ChannelLimitsConfig("SR:RF:ENUM", writable=True),
}


@pytest.mark.parametrize(
    ("channel", "value", "expected"),
    [
        ("SR:RF:V", 12.0, "MAX_EXCEEDED"),
        ("SR:RF:V", -1, "MIN_EXCEEDED"),
        ("SR:RF:NEW", 1.0, "UNLISTED_CHANNEL"),
        ("SR:RF:RO", 5.0, "READ_ONLY_CHANNEL"),
    ],
)
def test_a_value_the_built_limits_refuse_classifies_liftable(channel, value, expected):
    assert submit.classify_limit(LIMITS, channel, value) == expected
    assert expected in st.LIFTABLE_VIOLATIONS


@pytest.mark.parametrize("value", [0.0, 10.0, 5, 9.99])
def test_a_value_the_built_limits_admit_is_not_liftable(value):
    assert submit.classify_limit(LIMITS, "SR:RF:V", value) is None


def test_a_step_size_refusal_is_not_liftable():
    """A big jump inside the bounds is refused only by max_step, which needs a
    live readback: the filing check never runs it."""
    assert submit.classify_limit(LIMITS, "SR:RF:V", 9.5) is None


def test_a_channel_with_no_numeric_limit_admits_any_number():
    assert submit.classify_limit(LIMITS, "SR:RF:ENUM", 1e9) is None


def test_no_limits_file_is_not_liftable():
    assert submit.classify_limit(None, "SR:RF:V", 12.0) is None
    assert submit.classify_limit(None, "SR:RF:NEW", 1.0) is None


@pytest.mark.parametrize(
    ("channel", "value"),
    [
        (None, 12.0),
        ("", 12.0),
        ("  ", 12.0),
        ("SR:RF:V", None),
        ("SR:RF:V", "12"),
        ("SR:RF:V", True),
        ("SR:RF:V", math.inf),
        ("SR:RF:V", math.nan),
    ],
)
def test_no_channel_or_no_numeric_value_is_not_liftable(channel, value):
    assert submit.classify_limit(LIMITS, channel, value) is None


def test_a_classified_filing_is_start_checkable(root):
    """Facts carrying the classification fold to a thread a start checks."""
    violation = submit.classify_limit(LIMITS, "SR:RF:V", 12.0)
    record = FoldRecord(root, ALICE)
    facts = {"channel": "SR:RF:V", "attempted_value": 12.0, "violation_type": violation}
    sent = send(record, root, kind=st.KIND_MACHINE_DATA, facts=facts, subject_key="SR:RF:V")
    assert sent.request["checkable"] == st.CHECK_START


# -- write access: one subject, however it is filed -----------------------------


@pytest.mark.parametrize("origin", ["chip", "form", "agent"])
def test_write_access_is_start_checkable_whatever_files_it(root, origin):
    """The subject alone decides: no fact, no refusal, no origin is read."""
    record = FoldRecord(root, ALICE)
    sent = send(
        record,
        root,
        origin=origin,
        title="Write access for login alice",
        facts={},
        subject_key=st.SUBJECT_WRITE_ACCESS,
    )
    assert sent.request["checkable"] == st.CHECK_START
    assert sent.request["origin"] == origin


def test_write_access_is_filed_with_no_facts(root):
    """A requested value or tier is no part of the request: the start reads none."""
    record = FoldRecord(root, ALICE)
    sent = send(
        record,
        root,
        facts={"channel": "SR:Q1", "requested_value_a": 2, "requested_tier": "asked"},
        subject_key=st.SUBJECT_WRITE_ACCESS,
    )
    assert sent.request["facts"] == {}
    [line] = spool_lines(root / ALICE)
    assert line["body"]["facts"] == {}


def test_write_access_filed_twice_from_two_places_is_one_request(root):
    record = FoldRecord(root, ALICE)
    first = send(record, root, origin="chip", facts={}, subject_key=st.SUBJECT_WRITE_ACCESS)
    again = send(record, root, origin="form", facts={}, subject_key=st.SUBJECT_WRITE_ACCESS)
    assert again.duplicate is True
    assert again.request["id"] == first.request["id"]


def test_another_access_request_is_not_start_checkable(root):
    record = FoldRecord(root, ALICE)
    sent = send(record, root, facts={"reason": "tier_never"}, subject_key="a panel")
    assert sent.request["checkable"] is None


@pytest.mark.parametrize("tier", ["asked", "allowed"])
def test_write_access_is_refused_for_a_login_whose_roster_tier_writes(root, tier):
    """A start would close it at once, so it is never filed."""
    record = FoldRecord(root, ALICE)
    with pytest.raises(RequestRefused) as exc:
        send(
            record,
            root,
            facts={},
            subject_key=st.SUBJECT_WRITE_ACCESS,
            config={"control_system": {"login_tiers": {ALICE: tier}}},
        )
    assert exc.value.reason == "already_writes"
    assert exc.value.detail == "This login already writes."
    assert spool_lines(root / ALICE) == []


@pytest.mark.parametrize(
    "config",
    [
        {"control_system": {"login_tiers": {ALICE: "never"}}},
        {"control_system": {"login_tiers": {"bob": "allowed"}}},
        None,
    ],
    ids=["never", "decided-at-sign-in", "no-render"],
)
def test_write_access_files_for_a_login_whose_roster_tier_does_not_write(root, config):
    """Tier never, a tier a sign-in decides (not on the map), no render: filed."""
    record = FoldRecord(root, ALICE)
    sent = send(record, root, facts={}, subject_key=st.SUBJECT_WRITE_ACCESS, config=config)
    assert sent.request["checkable"] == st.CHECK_START


@pytest.mark.parametrize("tier", ["asked", "allowed"])
def test_a_terminal_whose_own_tier_writes_refuses_write_access(root, tier):
    """A terminal's render has no roster map: its own tier is the login's."""
    record = FoldRecord(root, ALICE)
    with pytest.raises(RequestRefused) as exc:
        send(
            record,
            root,
            facts={},
            subject_key=st.SUBJECT_WRITE_ACCESS,
            config=terminal_render(tier),
        )
    assert exc.value.reason == "already_writes"
    assert spool_lines(root / ALICE) == []


def test_a_terminal_whose_own_tier_writes_nothing_files_write_access(root):
    record = FoldRecord(root, ALICE)
    sent = send(
        record, root, facts={}, subject_key=st.SUBJECT_WRITE_ACCESS, config=terminal_render("never")
    )
    assert sent.request["checkable"] == st.CHECK_START


def test_a_terminal_login_whose_tier_a_sign_in_decides_files_write_access(root):
    """Its terminal may write now, but a start cannot check it: filed as before."""
    record = FoldRecord(root, ALICE)
    config = terminal_render("asked", oidc=True, roles={"bob": "operator"})
    sent = send(record, root, facts={}, subject_key=st.SUBJECT_WRITE_ACCESS, config=config)
    assert sent.request["state"] == st.STATE_OPEN


@pytest.mark.parametrize("title", ["Write access for this login", "", "please"])
def test_write_access_is_titled_by_the_login_whatever_the_caller_sends(root, title):
    record = FoldRecord(root, ALICE)
    sent = send(record, root, title=title, facts={}, subject_key=st.SUBJECT_WRITE_ACCESS)
    assert sent.request["title"] == "Write access for login alice"
    [line] = spool_lines(root / ALICE)
    assert line["body"]["title"] == "Write access for login alice"


def test_another_access_request_files_whatever_the_tier(root):
    record = FoldRecord(root, ALICE)
    sent = send(record, root, config=terminal_render("allowed"))
    assert sent.duplicate is False
    assert sent.request["title"] == "Write the RF setpoint"


def test_the_refusal_and_the_start_check_read_the_same_tiers():
    from osprey.requests import answered

    assert answered.WRITING_TIERS is submit.WRITING_TIERS
