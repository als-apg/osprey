"""Retention keeps the entries of open requests, on every backend (D9).

The entries of a request (its ``request`` entries, and the entries of the
session it attached up to its ``filed_at``) are dropped by the request's close
day, not their arrival day: never while it is open, together once it closed
more than ``retention_days`` ago. Entries of the attached session after
``filed_at``, a feedback entry (D6) and every other entry of the same days go
as before. A day that still holds spared entries moves neither the transcript
tailer's floor nor the export's start.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path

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

W = c.spool_key(k.ALICE, "w")  # alice: filed day 15 attaching session "att", still open
P = c.spool_key(k.ALICE, "p")  # alice: a feedback entry stamped as a Problem, day 15
D = c.spool_key(k.BOB, "d")  # bob: filed day 50, closed day 60 (15 days ago)
R = c.spool_key(k.BOB, "r")  # bob: filed day 20, closed day 65 (inside the window)


def _day(n: int) -> date:
    return D0 + timedelta(days=n)


def _now(n: int) -> datetime:
    """Noon UTC of day *n*: every earlier day is closed."""
    return k.T0 + timedelta(days=n)


def _t(day: int, second: int = 5) -> float:
    return day * DAY + second


def _filed(
    identity: str, name: str, day: int, kind: str = "machine_data", session: str | None = None
) -> c.Entry:
    body = {
        c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
        "kind": kind,
        "title": f"{name} title",
        "text": f"{name} text",
        "origin": "form",
        "facts": {},
        c.STANDING_FIELD: STANDING_PERSON,
    }
    if session is not None:
        body[c.REQUEST_SESSION_FIELD] = session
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
        body["request_kind"] = "problem"
        body[c.STANDING_FIELD] = STANDING_PERSON
    t = _t(day, 9)
    return k.entry(k.ALICE, c.spool_key(k.ALICE, name), c.KIND_FEEDBACK, t, body, arrived=t)


def _prompt(n: int, day: int) -> c.Entry:
    t = _t(day, 11)
    return k.entry(k.ALICE, f"cc:{k.ALICE}:s:u{n}:0", c.KIND_PROMPT, t, {"text": "q"}, arrived=t)


def _turn(n: int, day: int, second: int) -> c.Entry:
    """A turn of the session the waiting request attached."""
    t = _t(day, second)
    return k.cc(k.ALICE, "att", n, c.KIND_PROMPT, t, {"text": "q"}, arrived=t)


#: The open request's whole thread: its filing, a receiver's reply, the sender's read.
W_THREAD = {W, c.spool_key(CAROL, "w-reply"), c.spool_key(k.ALICE, "w-seen")}
#: The attached session up to the filing (day 15, second 5): day 14 and day 15 second 5.
ATTACHED = {f"cc:{k.ALICE}:att:u1:0", f"cc:{k.ALICE}:att:u2:0"}
#: The attached session after the filing, on old days: not spared.
ATTACHED_LATER = {f"cc:{k.ALICE}:att:u3:0", f"cc:{k.ALICE}:att:u4:0"}
#: The request closed 15 days ago, with its thread.
D_THREAD = {D, c.spool_key(CAROL, "d-reply"), c.spool_key(CAROL, "d-no")}
#: The request closed inside the window: kept with its filing of day 20.
R_THREAD = {R, c.spool_key(CAROL, "r-no")}
#: Entries of other kinds on the same old days.
OTHERS_OLD = {
    c.spool_key(k.ALICE, "plain"),
    P,
    f"cc:{k.ALICE}:s:u1:0",
    f"cc:{k.ALICE}:s:u2:0",
} | ATTACHED_LATER
#: Entries inside the window.
YOUNG = {f"cc:{k.ALICE}:s:u3:0", f"cc:{k.ALICE}:s:u4:0"}


def _seed() -> list[c.Entry]:
    return [
        _event(CAROL, "d-reply", 52, c.REQUEST_REPLY, D, STANDING_RECEIVER, text="looking"),
        _filed(k.BOB, "d", 50),
        _event(
            CAROL, "d-no", 60, c.REQUEST_CLOSED, D, STANDING_RECEIVER, cause="closed", text="no"
        ),
        _filed(k.BOB, "r", 20),
        _event(
            CAROL, "r-no", 65, c.REQUEST_CLOSED, R, STANDING_RECEIVER, cause="closed", text="no"
        ),
        _feedback("plain", 15, stamped=False),
        _prompt(1, 15),
        _prompt(2, 60),
        _prompt(3, 61),
        _prompt(4, TODAY - 1),
        _filed(k.ALICE, "w", 15, session="att"),
        _event(CAROL, "w-reply", 16, c.REQUEST_REPLY, W, STANDING_RECEIVER, text="soon"),
        _event(k.ALICE, "w-seen", 17, c.REQUEST_SEEN, W, STANDING_PERSON),
        _feedback("p", 15, stamped=True),
        _turn(1, 14, 0),
        _turn(2, 15, 5),
        _turn(3, 15, 6),
        _turn(4, 40, 0),
    ]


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

    # The request open for 60 days stays whole with its session up to its filing;
    # the one declined 15 days ago is gone with its thread; the one declined inside
    # the window keeps its filing of day 20; every other entry of the old days goes,
    # the later turns of the attached session and the stamped feedback entry too.
    assert _keys(backend) == W_THREAD | ATTACHED | R_THREAD | YOUNG
    assert removed == len(D_THREAD | OTHERS_OLD)
    # A second run the same day finds nothing more to remove.
    assert retention.run_retention(backend, _now(TODAY), RETENTION, root) == 0

    # The request comes back whole from a read.
    reader = k.reader(backend, now=_now(TODAY))
    answer = reader.request_get(c.All(), W, person=CAROL, receiver=True)
    assert answer.available, answer.reason
    assert answer.data["state"] == "open"
    assert [m["text"] for m in answer.data["thread"]] == ["soon"]


def test_a_spared_request_goes_once_it_closed_past_the_window(backend, settle, tmp_path):
    backend.append(_seed())
    settle()
    root = _root(tmp_path)
    _retain(backend, settle, root, TODAY)

    later = TODAY + 1
    backend.append(
        [
            _event(
                CAROL,
                "w-no",
                later,
                c.REQUEST_CLOSED,
                W,
                STANDING_RECEIVER,
                cause="closed",
                text="no",
            ),
            _prompt(5, later),
        ]
    )
    settle()
    # Inside the window the closed request is still kept whole, its session with it.
    _retain(backend, settle, root, later + RETENTION)
    assert W_THREAD | {c.spool_key(CAROL, "w-no")} | ATTACHED <= _keys(backend)

    # A day later it closed more than the window ago: its thread and session go together.
    _retain(backend, settle, root, later + RETENTION + 1)
    assert not (W_THREAD | {c.spool_key(CAROL, "w-no")} | ATTACHED) & _keys(backend)


def test_spared_entries_move_neither_the_tailer_floor_nor_the_export_start(
    backend, settle, tmp_path
):
    backend.append(_seed())
    settle()
    root = _root(tmp_path)
    _retain(backend, settle, root, TODAY)
    assert backend.health().oldest_arrival_day == _day(14)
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

    # The archive forgets the spared days: the export does not write them again.
    for day in (_day(14), _day(15)):
        _purge(root, day)
        assert day not in archive.exported_days(root)
    assert archive.run_export(backend, _now(TODAY + 1), root) == [_day(TODAY)]


def test_a_delete_spares_exactly_the_keys_given(backend, settle):
    backend.append(_seed())
    settle()
    kept = {W, P, f"cc:{k.ALICE}:s:u2:0", f"cc:{k.ALICE}:att:u1:0"}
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
