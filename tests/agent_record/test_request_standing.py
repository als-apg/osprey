"""The record service stamps ``standing`` on request entries as they arrive (D2).

Pinned, on every backend, through the real spool consumer: a ``request`` entry
and a feedback entry stamped ``request_kind`` get the standing of the grant of
the identity whose spool held them, as that grant is when the line arrives
(``receiver``, ``person``, ``host`` for the host identity, or none); whatever
the line said in that field is discarded; no other entry is touched; and a
stored standing survives a change of the grant table and a restart of the
service.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path

import pytest

from osprey.agent_record import contract as c
from osprey.agent_record.ingest.spool import SpoolConsumer
from osprey.requests.state import STANDING_HOST, STANDING_PERSON, STANDING_RECEIVER
from tests.agent_record.contract_suite.conftest import (  # noqa: F401 -- fixture re-used
    _DOCKER_BACKENDS,
    OPENERS,
    clickhouse_store,
)
from tests.agent_record.test_identities import _config

ALICE = "alice"
BOB = "bob"
HOST = "builder"
WORKER = "dispatch-worker-1"

_ids = count(1)


# -- backends ------------------------------------------------------------------


@pytest.fixture(
    params=[
        pytest.param(name, marks=pytest.mark.xdist_group("docker"))
        if name in _DOCKER_BACKENDS
        else name
        for name in sorted(OPENERS)
    ],
    ids=sorted(OPENERS),
)
def backend(request, tmp_path: Path) -> Iterator[object]:
    with OPENERS[request.param](request, tmp_path) as opened:
        yield opened.backend


@pytest.fixture
def root(tmp_path) -> Path:
    path = tmp_path / "spool"
    path.mkdir()
    return path


# -- builders ------------------------------------------------------------------


def _grants(**standing: tuple[bool, bool]) -> dict:
    """Terminals alice and bob, one dispatch worker, host ``builder``, and *standing*."""
    config = copy.deepcopy(_config(workers=1))
    config["deployment"]["request_standing"] = {
        login: {"person": person, "request_receiver": receiver}
        for login, (person, receiver) in standing.items()
    }
    return config


WHEN = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)


def _line(kind: str, body: dict) -> c.SpoolLine:
    return c.SpoolLine(entry_id=f"e{next(_ids)}", kind=kind, ts=WHEN.isoformat(), body=dict(body))


def _filed(**extra) -> c.SpoolLine:
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": "access",
        "title": "Read the RF archive",
        "text": "for the lifetime study",
        "origin": "form",
        "facts": {},
        **extra,
    }
    return _line(c.KIND_REQUEST, body)


def _spool(root: Path, identity: str, *lines: c.SpoolLine) -> None:
    directory = root / identity
    directory.mkdir(parents=True, exist_ok=True)
    name = c.SegmentName("h", 7, next(_ids), sealed=True).name
    (directory / name).write_bytes(b"".join((ln.to_json() + "\n").encode() for ln in lines))


def _consume(backend, root: Path, config: dict) -> None:
    report = SpoolConsumer(backend, root, config=config).consume()
    assert report.refused == 0  # every line here is admissible
    assert report.appended >= 1


def _stored(backend, identity: str, line: c.SpoolLine) -> c.Entry:
    rows = backend.select(c.ScopeFilter(), c.Query())
    key = c.spool_key(identity, line.entry_id)
    (entry,) = [row for row in rows if row.key == key]
    return entry


# -- the stamp comes from the grant, never the line ----------------------------


def test_a_person_claiming_receiver_is_stored_as_a_person(backend, root):
    line = _filed(**{c.STANDING_FIELD: STANDING_RECEIVER})
    _spool(root, ALICE, line)
    _consume(backend, root, _grants(alice=(True, False)))
    assert _stored(backend, ALICE, line).body[c.STANDING_FIELD] == STANDING_PERSON


def test_a_receiver_is_stored_as_a_receiver(backend, root):
    line = _filed()
    _spool(root, ALICE, line)
    _consume(backend, root, _grants(alice=(True, True)))
    assert _stored(backend, ALICE, line).body[c.STANDING_FIELD] == STANDING_RECEIVER


@pytest.mark.parametrize("claim", [None, STANDING_RECEIVER, STANDING_HOST, "junk"])
def test_a_shared_cards_line_gets_no_standing(backend, root, claim):
    extra = {} if claim is None else {c.STANDING_FIELD: claim}
    line = _filed(**extra)
    _spool(root, BOB, line)
    _consume(backend, root, _grants(alice=(True, True)))
    assert c.STANDING_FIELD not in _stored(backend, BOB, line).body


def test_the_host_identity_is_stored_as_the_host(backend, root):
    line = _filed(**{c.STANDING_FIELD: STANDING_PERSON})
    _spool(root, HOST, line)
    _consume(backend, root, _grants(alice=(True, True)))
    assert _stored(backend, HOST, line).body[c.STANDING_FIELD] == STANDING_HOST


def test_every_request_event_is_stamped_not_only_the_filing(backend, root):
    reply = _line(
        c.KIND_REQUEST,
        {
            c.REQUEST_EVENT_FIELD: c.REQUEST_REPLY,
            c.REQUEST_ID_FIELD: c.spool_key(BOB, "e0"),
            "text": "on it",
            c.STANDING_FIELD: STANDING_HOST,
        },
    )
    _spool(root, ALICE, reply)
    _consume(backend, root, _grants(alice=(True, True)))
    assert _stored(backend, ALICE, reply).body[c.STANDING_FIELD] == STANDING_RECEIVER


# -- feedback: only the stamped entry is a request -----------------------------


def test_a_stamped_feedback_entry_gets_the_writers_standing(backend, root):
    line = _line(
        c.KIND_FEEDBACK,
        {
            "text": "the orbit panel freezes",
            c.FEEDBACK_REQUEST_KIND_FIELD: "problem",
            c.STANDING_FIELD: STANDING_RECEIVER,
        },
    )
    _spool(root, ALICE, line)
    _consume(backend, root, _grants(alice=(True, False)))
    assert _stored(backend, ALICE, line).body[c.STANDING_FIELD] == STANDING_PERSON


def test_a_stamped_feedback_entry_from_a_service_gets_no_standing(backend, root):
    line = _line(
        c.KIND_FEEDBACK,
        {"text": "x", c.FEEDBACK_REQUEST_KIND_FIELD: "problem", c.STANDING_FIELD: "receiver"},
    )
    _spool(root, WORKER, line)
    _consume(backend, root, _grants(alice=(True, True)))
    assert c.STANDING_FIELD not in _stored(backend, WORKER, line).body


@pytest.mark.parametrize(
    ("kind", "body"),
    [
        (c.KIND_FEEDBACK, {"text": "plain feedback"}),
        (c.KIND_FEEDBACK, {"text": "plain feedback", c.STANDING_FIELD: "receiver"}),
        (c.KIND_AUDIT, {"what": "x"}),
        (c.KIND_AUDIT, {"what": "x", c.STANDING_FIELD: "receiver"}),
    ],
    ids=["feedback", "feedback-claiming", "audit", "audit-claiming"],
)
def test_no_other_entry_is_touched(backend, root, kind, body):
    line = _line(kind, body)
    _spool(root, ALICE, line)
    _consume(backend, root, _grants(alice=(True, True)))
    assert dict(_stored(backend, ALICE, line).body) == body


# -- the stamp is the grant at arrival, kept for good --------------------------


def test_a_stored_standing_survives_a_grant_change_and_a_restart(backend, root):
    first = _filed()
    _spool(root, ALICE, first)
    _consume(backend, root, _grants(alice=(True, True)))

    # The tier changes: alice is no longer a receiver; the service restarts
    # (a fresh consumer over the same record) and her next line arrives.
    second = _filed()
    _spool(root, ALICE, second)
    _consume(backend, root, _grants(alice=(True, False)))

    assert _stored(backend, ALICE, first).body[c.STANDING_FIELD] == STANDING_RECEIVER
    assert _stored(backend, ALICE, second).body[c.STANDING_FIELD] == STANDING_PERSON


def test_a_grant_removed_before_arrival_stamps_nothing(backend, root):
    # Written while alice was a receiver, arrived after the roster dropped her standing.
    line = _filed()
    _spool(root, ALICE, line)
    _consume(backend, root, _grants())
    assert c.STANDING_FIELD not in _stored(backend, ALICE, line).body
