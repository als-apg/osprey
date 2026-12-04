"""The send sequence (D5, D8, D10): standing from the record, duplicates, read-back.

:class:`FoldRecord` stands in for the record service: it reads every spool line
the test's logins wrote, stamps each with its author's standing as ingest
would, folds them with :func:`osprey.requests.state.fold` and answers the two
request reads under one login. The route tests reuse it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from osprey.agent_record import contract as c
from osprey.agent_record.client import ClientAnswer
from osprey.agent_record.reader import _request_json
from osprey.requests import state as st
from osprey.requests import submit
from osprey.requests.access import visible
from osprey.requests.errors import RequestNotWritten, RequestRefused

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
                "mirror_tracker": None,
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
    assert sent.request["state"] == st.STATE_WAITING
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
