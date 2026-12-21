"""The live-switch store rules: validation, reads, moves, expiry, file modes."""

from __future__ import annotations

import json
import math
import os
import stat
from pathlib import Path

import pytest

from osprey.interfaces.live_switches import (
    CODE_REVIEW_SWITCH,
    HISTORY_NAME,
    RECORD_NAME,
    SWITCHABLE,
    WATCHDOG_SWITCH,
)
from osprey.interfaces.live_switches.store import (
    EXPIRY_BY,
    UNREADABLE,
    Move,
    Record,
    Refused,
    apply_move,
    expire_due,
    parse_move,
    read_history,
    read_record,
)

NOW = 1_800_000_000.0


@pytest.fixture
def login_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "carol"
    directory.mkdir()
    return directory


def _write(directory: Path, doc: object) -> None:
    (directory / RECORD_NAME).write_text(json.dumps(doc), encoding="utf-8")


# ---------------------------------------------------------------------------
# parse_move
# ---------------------------------------------------------------------------


def test_only_code_review_and_watchdog_are_switchable() -> None:
    assert SWITCHABLE == frozenset({CODE_REVIEW_SWITCH, WATCHDOG_SWITCH})
    for name in ("limits", "../carol", "", "Code_Review"):
        with pytest.raises(Refused) as caught:
            parse_move({"state": "off"}, name)
        assert caught.value.status == 404


def test_reason_is_optional_and_blank_reads_as_none() -> None:
    assert parse_move({"state": "off"}, WATCHDOG_SWITCH) == Move(WATCHDOG_SWITCH, "off")
    assert parse_move({"state": "off", "reason": "  "}, WATCHDOG_SWITCH).reason is None
    move = parse_move({"state": "off", "reason": " beam study "}, WATCHDOG_SWITCH)
    assert move.reason == "beam study"


@pytest.mark.parametrize("hours", [math.inf, -math.inf, math.nan, 0, 0.0, -1, 1e12, "2", True, [1]])
def test_bad_hours_are_refused(hours: object) -> None:
    with pytest.raises(Refused) as caught:
        parse_move({"state": "off", "hours": hours}, CODE_REVIEW_SWITCH)
    assert caught.value.status == 422


def test_hours_give_an_end_time_and_absent_hours_are_open_ended() -> None:
    timed = parse_move({"state": "off", "hours": 2}, CODE_REVIEW_SWITCH)
    assert timed.until(NOW) == NOW + 7200
    assert parse_move({"state": "off"}, CODE_REVIEW_SWITCH).until(NOW) is None


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        {},
        {"state": "maybe"},
        {"state": "on", "hours": 1},
        {"state": "off", "reason": 3},
        {"state": "off", "reason": "x" * 501},
        {"state": "off", "name": WATCHDOG_SWITCH},
    ],
)
def test_malformed_moves_are_refused(body: object) -> None:
    with pytest.raises(Refused) as caught:
        parse_move(body, CODE_REVIEW_SWITCH)
    assert caught.value.status == 422


def test_the_name_may_come_from_the_body() -> None:
    assert parse_move({"name": WATCHDOG_SWITCH, "state": "on"}).name == WATCHDOG_SWITCH


# ---------------------------------------------------------------------------
# read_record
# ---------------------------------------------------------------------------


def test_a_provisioned_dir_with_no_record_reads_all_on(login_dir: Path) -> None:
    records = read_record(login_dir)
    assert records.by_name == {} and records.unreadable is False


def test_a_missing_dir_is_unreadable(tmp_path: Path) -> None:
    assert read_record(tmp_path / "nobody").unreadable is True


@pytest.mark.parametrize(
    "text",
    [
        "{not json",
        "[]",
        '{"watchdog": {"state": "paused", "by": "carol", "at": 1}}',
        '{"watchdog": {"state": "off", "by": 3, "at": 1}}',
        '{"watchdog": {"state": "off", "by": "carol", "at": 1, "reason": []}}',
        '{"watchdog": {"state": "off", "by": "carol", "at": 1, "until": "soon"}}',
        '{"watchdog": {"state": "off", "by": "carol", "at": 1, "until": Infinity}}',
        '{"watchdog": {"state": "off", "by": "carol", "at": 1, "until": null}}',
        '{"watchdog": "off"}',
    ],
)
def test_a_record_failing_validation_is_unreadable(login_dir: Path, text: str) -> None:
    (login_dir / RECORD_NAME).write_text(text, encoding="utf-8")
    assert read_record(login_dir).unreadable is True


def test_a_valid_record_reads_back(login_dir: Path) -> None:
    _write(
        login_dir,
        {
            "watchdog": {"state": "off", "by": "carol", "at": NOW, "reason": None},
            "code_review": {
                "state": "off",
                "by": "carol",
                "at": NOW,
                "until": NOW + 60,
                "reason": "study",
            },
        },
    )
    records = read_record(login_dir)
    assert not records.unreadable
    assert records.by_name[WATCHDOG_SWITCH] == Record("off", "carol", NOW)
    assert records.by_name[CODE_REVIEW_SWITCH].until == NOW + 60


# ---------------------------------------------------------------------------
# apply_move
# ---------------------------------------------------------------------------


def test_a_move_writes_the_record_and_one_history_entry(login_dir: Path) -> None:
    move = parse_move({"state": "off", "hours": 1, "reason": "study"}, WATCHDOG_SWITCH)
    applied = apply_move(login_dir, move, by="carol", now=NOW)
    assert applied.changed is True
    assert applied.record == Record("off", "carol", NOW, NOW + 3600, "study")
    assert read_record(login_dir).by_name[WATCHDOG_SWITCH] == applied.record
    [entry] = read_history(login_dir)
    assert entry["kind"] == "move" and entry["name"] == WATCHDOG_SWITCH
    assert entry["until"] == NOW + 3600 and entry["reason"] == "study"


def test_a_move_keeps_the_other_switch(login_dir: Path) -> None:
    apply_move(login_dir, parse_move({"state": "off"}, WATCHDOG_SWITCH), by="carol", now=NOW)
    apply_move(login_dir, parse_move({"state": "off"}, CODE_REVIEW_SWITCH), by="carol", now=NOW)
    again = apply_move(
        login_dir, parse_move({"state": "off"}, CODE_REVIEW_SWITCH), by="carol", now=NOW + 1
    )
    assert again.changed is False
    assert set(read_record(login_dir).by_name) == {WATCHDOG_SWITCH, CODE_REVIEW_SWITCH}
    assert len(read_history(login_dir)) == 3


def test_a_corrupt_record_refuses_a_move_and_stays_byte_identical(login_dir: Path) -> None:
    (login_dir / RECORD_NAME).write_bytes(b'{"watchdog": {"state": "of')
    before = (login_dir / RECORD_NAME).read_bytes()
    with pytest.raises(Refused) as caught:
        apply_move(login_dir, parse_move({"state": "off"}, WATCHDOG_SWITCH), by="c", now=NOW)
    assert caught.value.status == 409 and caught.value.detail == UNREADABLE
    assert (login_dir / RECORD_NAME).read_bytes() == before
    assert not (login_dir / HISTORY_NAME).exists()


def test_a_move_into_a_missing_dir_is_refused(tmp_path: Path) -> None:
    with pytest.raises(Refused) as caught:
        apply_move(tmp_path / "x", parse_move({"state": "off"}, WATCHDOG_SWITCH), by="c", now=NOW)
    assert caught.value.status == 409
    assert not (tmp_path / "x").exists()


def test_files_are_0o644_under_umask_077(login_dir: Path) -> None:
    previous = os.umask(0o077)
    try:
        apply_move(
            login_dir,
            parse_move({"state": "off", "hours": 1}, WATCHDOG_SWITCH),
            by="carol",
            now=NOW,
        )
        expire_due(login_dir, now=NOW + 7200)
    finally:
        os.umask(previous)
    for name in (RECORD_NAME, HISTORY_NAME):
        assert stat.S_IMODE((login_dir / name).stat().st_mode) == 0o644


def test_the_record_is_strict_json(login_dir: Path) -> None:
    apply_move(login_dir, parse_move({"state": "off"}, WATCHDOG_SWITCH), by="carol", now=NOW)
    text = (login_dir / RECORD_NAME).read_text(encoding="utf-8")
    json.loads(text, parse_constant=lambda name: pytest.fail(name))


# ---------------------------------------------------------------------------
# expire_due
# ---------------------------------------------------------------------------


def test_a_passed_end_is_turned_on_once(login_dir: Path) -> None:
    apply_move(
        login_dir, parse_move({"state": "off", "hours": 1}, WATCHDOG_SWITCH), by="carol", now=NOW
    )
    apply_move(login_dir, parse_move({"state": "off"}, CODE_REVIEW_SWITCH), by="carol", now=NOW)
    assert expire_due(login_dir, now=NOW + 10) == []
    [expired] = expire_due(login_dir, now=NOW + 3600)
    assert expired.name == WATCHDOG_SWITCH and expired.until == NOW + 3600
    records = read_record(login_dir).by_name
    assert records[WATCHDOG_SWITCH] == Record("on", EXPIRY_BY, NOW + 3600)
    assert records[CODE_REVIEW_SWITCH].state == "off"
    assert expire_due(login_dir, now=NOW + 99999) == []
    kinds = [entry["kind"] for entry in read_history(login_dir)]
    assert kinds == ["move", "move", "expiry"]


def test_a_timer_for_an_old_end_is_a_no_op(login_dir: Path) -> None:
    apply_move(
        login_dir, parse_move({"state": "off", "hours": 1}, WATCHDOG_SWITCH), by="carol", now=NOW
    )
    apply_move(
        login_dir, parse_move({"state": "off", "hours": 2}, WATCHDOG_SWITCH), by="carol", now=NOW
    )
    assert expire_due(login_dir, now=NOW + 7200, name=WATCHDOG_SWITCH, until=NOW + 3600) == []
    assert read_record(login_dir).by_name[WATCHDOG_SWITCH].state == "off"


def test_an_unreadable_record_expires_nothing(login_dir: Path) -> None:
    (login_dir / RECORD_NAME).write_bytes(b"garbage")
    assert expire_due(login_dir, now=NOW) == []
    assert (login_dir / RECORD_NAME).read_bytes() == b"garbage"


def test_history_skips_lines_that_do_not_parse(login_dir: Path) -> None:
    (login_dir / HISTORY_NAME).write_text('{"kind": "move"}\nbroken\n\n[1]\n', encoding="utf-8")
    assert read_history(login_dir) == [{"kind": "move"}]
    assert read_history(login_dir / "missing") == []
