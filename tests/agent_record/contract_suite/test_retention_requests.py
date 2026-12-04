"""Retention keeps the entries of open requests, on every backend (D9).

The entries of a request (its ``request`` entries and a stamped feedback
entry) are dropped by the request's close day, not their arrival day: never
while it is waiting or accepted, together once it closed more than
``retention_days`` ago. Other entries of the same days go as before. A day
that still holds spared entries moves neither the transcript tailer's floor nor
the export's start.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from osprey.agent_record import archive, retention
from osprey.agent_record import contract as c
from osprey.agent_record.ingest.tailer import TranscriptTailer
from osprey.requests.state import STANDING_PERSON, STANDING_RECEIVER
from osprey.services.archive.manifest import MANIFEST_NAME

from . import _kit as k

DAY = 24 * 3600
D0 = k.T0.date()
CAROL = "carol"
RETENTION = 14
TODAY = 75  # the window starts at day 61

W = c.spool_key(k.ALICE, "w")  # alice: filed day 15, still waiting
P = c.spool_key(k.ALICE, "p")  # alice: a Problem from Feedback, day 15, waiting
D = c.spool_key(k.BOB, "d")  # bob: filed day 50, declined day 60 (15 days ago)
R = c.spool_key(k.BOB, "r")  # bob: filed day 20, declined day 65 (inside the window)


def _day(n: int) -> date:
    return D0 + timedelta(days=n)


def _now(n: int) -> datetime:
    """Noon UTC of day *n*: every earlier day is closed."""
    return k.T0 + timedelta(days=n)


def _t(day: int, second: int = 5) -> float:
    return day * DAY + second


def _filed(identity: str, name: str, day: int, kind: str = "machine_data") -> c.Entry:
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": kind,
        "title": f"{name} title",
        "text": f"{name} text",
        "origin": "form",
        "facts": {},
        c.STANDING_FIELD: STANDING_PERSON,
    }
    t = _t(day)
    return k.entry(identity, c.spool_key(identity, name), c.KIND_REQUEST, t, body, arrived=t)


def _event(identity: str, name: str, day: int, event: str, request_id: str, standing: str, **extra):
    body = {
        c.REQUEST_EVENT_FIELD: event,
        c.REQUEST_ID_FIELD: request_id,
        c.STANDING_FIELD: standing,
        **extra,
    }
    t = _t(day, 7)
    return k.entry(identity, c.spool_key(identity, name), c.KIND_REQUEST, t, body, arrived=t)


def _feedback(name: str, day: int, *, stamped: bool) -> c.Entry:
    body: dict = {"excerpt": f"{name} excerpt", "text": f"{name} text", "context": "x" * 2000}
    if stamped:
        body[c.FEEDBACK_REQUEST_KIND_FIELD] = "problem"
        body[c.STANDING_FIELD] = STANDING_PERSON
    t = _t(day, 9)
    return k.entry(k.ALICE, c.spool_key(k.ALICE, name), c.KIND_FEEDBACK, t, body, arrived=t)


def _prompt(n: int, day: int) -> c.Entry:
    t = _t(day, 11)
    return k.entry(k.ALICE, f"cc:{k.ALICE}:s:u{n}:0", c.KIND_PROMPT, t, {"text": "q"}, arrived=t)


#: The waiting request's whole thread: its filing, a receiver's reply, the sender's read.
W_THREAD = {W, c.spool_key(CAROL, "w-reply"), c.spool_key(k.ALICE, "w-seen")}
#: The request declined 15 days ago, with its thread.
D_THREAD = {D, c.spool_key(CAROL, "d-reply"), c.spool_key(CAROL, "d-no")}
#: The request declined inside the window: kept with its filing of day 20.
R_THREAD = {R, c.spool_key(CAROL, "r-no")}
#: Entries of other kinds on the same old days.
OTHERS_OLD = {c.spool_key(k.ALICE, "plain"), f"cc:{k.ALICE}:s:u1:0", f"cc:{k.ALICE}:s:u2:0"}
#: Entries inside the window.
YOUNG = {f"cc:{k.ALICE}:s:u3:0", f"cc:{k.ALICE}:s:u4:0"}


def _seed(*, request: bool = True, problem: bool = True) -> list[c.Entry]:
    entries = [
        _event(CAROL, "d-reply", 52, c.REQUEST_REPLY, D, STANDING_RECEIVER, text="looking"),
        _filed(k.BOB, "d", 50),
        _event(CAROL, "d-no", 60, c.REQUEST_DECLINED, D, STANDING_RECEIVER, reason="no"),
        _filed(k.BOB, "r", 20),
        _event(CAROL, "r-no", 65, c.REQUEST_DECLINED, R, STANDING_RECEIVER, reason="no"),
        _feedback("plain", 15, stamped=False),
        _prompt(1, 15),
        _prompt(2, 60),
        _prompt(3, 61),
        _prompt(4, TODAY - 1),
    ]
    if request:
        entries += [
            _filed(k.ALICE, "w", 15),
            _event(CAROL, "w-reply", 16, c.REQUEST_REPLY, W, STANDING_RECEIVER, text="soon"),
            _event(k.ALICE, "w-seen", 17, c.REQUEST_SEEN, W, STANDING_PERSON),
        ]
    if problem:
        entries.append(_feedback("p", 15, stamped=True))
    return entries


def _keys(backend) -> set[str]:
    return {row.key for row in k.rows(backend)}


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "archive"
    root.mkdir()
    os.chmod(root, 0o700)
    return root


def _purge(root: Path, day: date) -> None:
    manifest = root / day.isoformat() / MANIFEST_NAME
    with manifest.open("a") as handle:
        handle.write(json.dumps({"kind": "agent_record_purged", "day": day.isoformat()}) + "\n")


def _retain(backend, settle, root: Path, today: int) -> int:
    archive.run_export(backend, _now(today), root)
    removed = retention.run_retention(backend, _now(today), RETENTION, root)
    settle()
    return removed


def test_open_requests_are_kept_whole_and_closed_ones_go_with_their_thread(
    backend, settle, tmp_path
):
    backend.append(_seed())
    settle()
    root = _root(tmp_path)

    removed = _retain(backend, settle, root, TODAY)

    # The request waiting 60 days and the Problem from Feedback stay whole; the one
    # declined 15 days ago is gone with its thread; the one declined inside the
    # window keeps its filing of day 20; every other entry of the old days goes.
    assert _keys(backend) == W_THREAD | {P} | R_THREAD | YOUNG
    assert removed == len(D_THREAD | OTHERS_OLD)
    # A second run the same day finds nothing more to remove.
    assert retention.run_retention(backend, _now(TODAY), RETENTION, root) == 0

    # The request comes back whole from a read.
    reader = k.reader(backend, now=_now(TODAY))
    answer = reader.request_get(c.All(), W, person=CAROL, receiver=True)
    assert answer.available, answer.reason
    assert answer.data["state"] == "waiting"
    assert [m["text"] for m in answer.data["thread"]] == ["soon"]


def test_a_spared_request_goes_once_it_closed_past_the_window(backend, settle, tmp_path):
    backend.append(_seed())
    settle()
    root = _root(tmp_path)
    _retain(backend, settle, root, TODAY)

    later = TODAY + 1
    backend.append(
        [
            _event(CAROL, "w-no", later, c.REQUEST_DECLINED, W, STANDING_RECEIVER, reason="no"),
            _prompt(5, later),
        ]
    )
    settle()
    # Inside the window the declined request is still kept whole.
    _retain(backend, settle, root, later + RETENTION)
    assert W_THREAD | {c.spool_key(CAROL, "w-no")} <= _keys(backend)

    # A day later it closed more than the window ago: its thread goes together.
    _retain(backend, settle, root, later + RETENTION + 1)
    assert not (W_THREAD | {c.spool_key(CAROL, "w-no")}) & _keys(backend)
    assert P in _keys(backend)


@pytest.mark.parametrize(
    ("waiting", "problem"), [(True, False), (False, True)], ids=["request", "problem"]
)
def test_spared_entries_move_neither_the_tailer_floor_nor_the_export_start(
    backend, settle, tmp_path, waiting, problem
):
    backend.append(_seed(request=waiting, problem=problem))
    settle()
    root = _root(tmp_path)
    _retain(backend, settle, root, TODAY)
    assert backend.health().oldest_arrival_day == _day(15)
    assert archive.oldest_arrival_day(backend) == _day(61)

    # A transcript read again from its first line: the line of day 30 is past
    # retention and is skipped, not inserted again.
    mounts = tmp_path / "mounts"
    session = "s-old"
    k.write_transcript(
        mounts,
        k.ALICE,
        session,
        k.user_line(session, "old", uuid="o1", when=_now(30))
        + k.user_line(session, "young", uuid="o2", when=_now(TODAY - 2)),
    )
    tailer = TranscriptTailer(
        backend, {k.ROOTS[k.ALICE]: mounts / k.ROOTS[k.ALICE]}, k.CONFIG, retention_days=RETENTION
    )
    report = tailer.poll_once(_now(TODAY))
    assert not report.errors, report.errors
    assert (report.appended, report.skipped_retention) == (1, 1)

    # The archive forgets the spared day: the export does not write it again.
    _purge(root, _day(15))
    assert _day(15) not in archive.exported_days(root)
    assert archive.run_export(backend, _now(TODAY + 1), root) == [_day(TODAY)]


def test_a_delete_spares_exactly_the_keys_given(backend, settle):
    backend.append(_seed())
    settle()
    kept = {W, P, f"cc:{k.ALICE}:s:u2:0"}
    held = _keys(backend)
    old = {row.key for row in k.rows(backend) if row.inserted_at < _now(61)}

    removed = backend.delete_arrived_before(_day(61), kept)
    settle()

    assert removed == len(old - kept)
    assert _keys(backend) == held - (old - kept)
    # With nothing to spare, the old days go whole.
    assert backend.delete_arrived_before(_day(61)) == len(kept)
    settle()
    assert _keys(backend) == held - old
