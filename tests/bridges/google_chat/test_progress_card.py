"""The progress card: what a space sees while a run is in flight.

Two layers. :mod:`~osprey.bridges.google_chat.progress_card` alone — the card for a
given progress mapping, bounded and defensive. Then
:meth:`~osprey.bridges.google_chat.ops.GoogleChatOps.post_progress` over a mock Chat
service — the ack turned into that card, how often it is touched, and that no fault in
any of it reaches the caller.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any
from unittest.mock import MagicMock

import pytest

from osprey.bridges.core import ProgressReporter
from osprey.bridges.google_chat import client as client_module
from osprey.bridges.google_chat import ops as ops_module
from osprey.bridges.google_chat.events import GC_MESSAGE_NAME
from osprey.bridges.google_chat.ops import PROGRESS_INTERVAL, STASH_LIMIT
from osprey.bridges.google_chat.progress_card import (
    BUSY_LABEL,
    CARD_ID,
    DONE_TITLE,
    MAX_ROWS,
    ROW_LIMIT,
    RUNNING_TITLE,
    STOPPED_TITLE,
    build_progress_card,
    elapsed_label,
    tool_label,
)
from tests.bridges.conftest import FakeClock
from tests.bridges.google_chat.test_posting import CFG, CREATED, ENTRY, make_ops

ACK_NAME = CREATED["name"]
QUESTION = {**ENTRY, GC_MESSAGE_NAME: "spaces/AAAA/messages/QQQQ"}


def rows(card: dict[str, Any]) -> list[str]:
    return [w["decoratedText"]["text"] for w in card["card"]["sections"][0]["widgets"]]


def header(card: dict[str, Any]) -> dict[str, str]:
    return card["card"]["header"]


# --- the card alone ----------------------------------------------------------


def test_a_running_card_names_the_time_the_steps_and_the_tool():
    card = build_progress_card({"status": "running", "steps": 3, "tool": "Read"}, elapsed=40)

    assert card["cardId"] == CARD_ID
    assert header(card) == {"title": RUNNING_TITLE, "subtitle": "0:40 · 3 steps"}
    assert rows(card) == ["⚙️ Reading a file"]


def test_the_last_line_of_prose_is_shown_above_the_tool():
    card = build_progress_card(
        {"status": "running", "steps": 1, "tool": "Grep", "text": "I look up the channels first."},
        elapsed=5,
    )

    assert header(card)["subtitle"] == "0:05 · 1 step"
    assert rows(card) == ["I look up the channels first.", "⚙️ Searching files"]


def test_a_checklist_replaces_the_prose_line():
    card = build_progress_card(
        {
            "status": "running",
            "steps": 9,
            "tool": "mcp__archive__read_history",
            "text": "Reading.",
            "todos": [
                {"content": "Find the channels", "status": "completed"},
                {"content": "Read the history", "status": "in_progress"},
                {"content": "Make a plot", "status": "pending"},
            ],
        },
        elapsed=125,
    )

    assert header(card)["subtitle"] == "2:05 · 9 steps"
    assert rows(card) == [
        "✅ Find the channels",
        "⏳ Read the history",
        "▪️ Make a plot",
        "⚙️ Read history",
    ]


def test_a_completed_run_reads_done_and_drops_the_tool_row():
    card = build_progress_card(
        {
            "status": "completed",
            "steps": 14,
            "tool": "Read",
            "todos": [{"content": "Make a plot", "status": "completed"}],
        },
        elapsed=228,
    )

    assert header(card) == {"title": DONE_TITLE, "subtitle": "3:48 · 14 steps"}
    assert rows(card) == ["✅ Make a plot"]


@pytest.mark.parametrize("status", ["error", "cancelled", None, 7])
def test_a_run_that_did_not_complete_reads_stopped(status):
    card = build_progress_card({"status": status, "steps": 2}, elapsed=10)

    assert header(card)["title"] == STOPPED_TITLE


def test_an_ended_run_that_showed_nothing_still_has_one_row():
    card = build_progress_card({"status": "completed", "steps": 4}, elapsed=10)

    assert rows(card) == ["4 steps"]


def test_a_long_checklist_ends_in_a_count_of_the_rows_left_out():
    todos = [{"content": f"item {i}", "status": "pending"} for i in range(MAX_ROWS + 4)]

    drawn = rows(build_progress_card({"status": "completed", "todos": todos}, elapsed=1))

    assert len(drawn) == MAX_ROWS
    assert drawn[-2] == f"▪️ item {MAX_ROWS - 2}"
    assert drawn[-1] == "▪️ … and 5 more"


def test_a_long_row_is_cut():
    drawn = rows(build_progress_card({"status": "completed", "text": "x" * 500}, elapsed=1))

    assert len(drawn[0]) == ROW_LIMIT
    assert drawn[0].endswith("…")


@pytest.mark.parametrize(
    "progress",
    [
        {},
        {"status": "running"},
        {"status": "running", "steps": "many", "tool": {"a": 1}, "text": ["x"], "todos": "no"},
        {"status": "running", "steps": True, "todos": [None, "bare", {"content": 5}, {}]},
        {"status": "running", "steps": -3, "todos": [{"content": "ok", "status": ["x"]}]},
    ],
)
def test_a_malformed_mapping_still_draws_a_card(progress):
    card = build_progress_card(progress, elapsed=-5)

    assert header(card)["subtitle"].startswith("0:00 · ")
    assert rows(card)


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("Read", "Reading a file"),
        ("TodoWrite", "Planning"),
        ("mcp__archive__read_history", "Read history"),
        ("mcp__plots__make-plot", "Make plot"),
        ("SomethingNew", "Somethingnew"),
        ("", BUSY_LABEL),
        (None, BUSY_LABEL),
        (["Read"], BUSY_LABEL),
        ("mcp__server__", BUSY_LABEL),
    ],
)
def test_tool_label(name, label):
    assert tool_label(name) == label


@pytest.mark.parametrize(
    ("seconds", "label"), [(0, "0:00"), (40.9, "0:40"), (60, "1:00"), (725, "12:05"), (-1, "0:00")]
)
def test_elapsed_label(seconds, label):
    assert elapsed_label(seconds) == label


# --- post_progress over a mock Chat service ----------------------------------


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """One clock for the adapter's card timing and the client's write pacing."""
    fake = FakeClock(1000.0)
    monkeypatch.setattr(ops_module, "_clock", fake)
    monkeypatch.setattr(client_module, "_clock", fake)
    return fake


def patches(service: MagicMock) -> Any:
    """The ``messages.patch`` mock, whose call list is the record of card updates."""
    return service.spaces.return_value.messages.return_value.patch


def cards(service: MagicMock) -> list[dict[str, Any]]:
    """The card of every update, in order."""
    return [c.kwargs["body"]["cardsV2"][0] for c in patches(service).call_args_list]


def running(**progress: Any) -> dict[str, Any]:
    return {"status": "running", "steps": 1, "tool": "Read", **progress}


def test_the_adapter_implements_the_optional_port():
    ops, _service = make_ops()

    assert isinstance(ops, ProgressReporter)
    assert ops_module._static_progress_conformance(ops) is ops


def test_the_first_progress_turns_the_ack_into_a_card(clock):
    ops, service = make_ops()
    ops.post_ack(QUESTION)
    clock.advance(4)

    ops.post_progress(QUESTION, running())

    call = patches(service).call_args
    assert call.kwargs["name"] == ACK_NAME
    assert call.kwargs["updateMask"] == "cardsV2"  # the ack's text stays as posted
    assert set(call.kwargs["body"]) == {"cardsV2"}
    assert header(cards(service)[0]) == {"title": RUNNING_TITLE, "subtitle": "0:04 · 1 step"}


def test_progress_inside_the_interval_is_not_posted(clock):
    ops, service = make_ops()
    ops.post_ack(QUESTION)
    ops.post_progress(QUESTION, running())

    clock.advance(PROGRESS_INTERVAL - 1)
    ops.post_progress(QUESTION, running(steps=2))
    assert patches(service).call_count == 1

    clock.advance(1)
    ops.post_progress(QUESTION, running(steps=3))
    assert [header(card)["subtitle"] for card in cards(service)] == [
        "0:00 · 1 step",
        f"0:{int(PROGRESS_INTERVAL):02d} · 3 steps",
    ]


def test_a_changed_checklist_is_posted_at_once(clock):
    ops, service = make_ops()
    ops.post_ack(QUESTION)
    ops.post_progress(QUESTION, running(todos=[{"content": "Read", "status": "in_progress"}]))

    clock.advance(2)
    ops.post_progress(QUESTION, running(todos=[{"content": "Read", "status": "in_progress"}]))
    assert patches(service).call_count == 1  # the same list: wait for the interval

    ops.post_progress(QUESTION, running(todos=[{"content": "Read", "status": "completed"}]))
    assert rows(cards(service)[-1])[0] == "✅ Read"


def test_the_end_of_the_run_is_posted_at_once_and_ends_the_card(clock):
    ops, service = make_ops()
    ops.post_ack(QUESTION)
    ops.post_progress(QUESTION, running())

    clock.advance(1)
    ops.post_progress(QUESTION, {"status": "completed", "steps": 5})
    assert header(cards(service)[-1])["title"] == DONE_TITLE

    ops.post_progress(QUESTION, running(steps=6))  # nothing left to update
    assert patches(service).call_count == 2


def test_a_run_that_showed_no_card_leaves_the_ack_as_it_is():
    ops, service = make_ops()
    ops.post_ack(QUESTION)

    ops.post_progress(QUESTION, {"status": "completed"})

    assert patches(service).call_count == 0


def test_two_conversations_keep_their_own_cards():
    ops, service = make_ops()
    other = {**QUESTION, GC_MESSAGE_NAME: "spaces/AAAA/messages/OTHER"}
    create = service.spaces.return_value.messages.return_value.create.return_value.execute
    create.side_effect = [
        {"name": "spaces/AAAA/messages/ACK1"},
        {"name": "spaces/AAAA/messages/ACK2"},
    ]
    ops.post_ack(QUESTION)
    ops.post_ack(other)

    ops.post_progress(other, running())
    ops.post_progress(QUESTION, running())

    assert [c.kwargs["name"] for c in patches(service).call_args_list] == [
        "spaces/AAAA/messages/ACK2",
        "spaces/AAAA/messages/ACK1",
    ]


def test_progress_with_no_ack_of_this_process_posts_nothing():
    ops, service = make_ops()

    ops.post_progress(QUESTION, running())

    assert patches(service).call_count == 0


def test_an_ack_that_failed_leaves_no_card_to_update():
    ops, service = make_ops()
    create = service.spaces.return_value.messages.return_value.create.return_value.execute
    create.side_effect = RuntimeError("chat api 500")
    ops.post_ack(QUESTION)

    ops.post_progress(QUESTION, running())

    assert patches(service).call_count == 0


def test_the_setting_turns_the_card_off():
    ops, service = make_ops(dataclasses.replace(CFG, progress_card=False))
    ops.post_ack(QUESTION)

    ops.post_progress(QUESTION, running())

    assert patches(service).call_count == 0


def test_a_refused_update_never_raises_and_waits_out_the_interval(clock, caplog):
    ops, service = make_ops()
    ops.post_ack(QUESTION)
    patches(service).return_value.execute.side_effect = RuntimeError("card refused")

    with caplog.at_level(logging.WARNING, logger="osprey.bridges.google_chat.ops"):
        ops.post_progress(QUESTION, running())
        clock.advance(2)
        ops.post_progress(QUESTION, running(steps=2))

    assert patches(service).call_count == 1  # not hammered on every poll
    assert any("progress card" in rec.message for rec in caplog.records)

    patches(service).return_value.execute.side_effect = None
    clock.advance(PROGRESS_INTERVAL)
    ops.post_progress(QUESTION, running(steps=3))
    assert patches(service).call_count == 2


def test_a_throttled_update_is_not_waited_out(clock, chat_sleeps):
    ops, service = make_ops()
    ops.post_ack(QUESTION)
    throttled = RuntimeError("quota")
    throttled.resp = MagicMock(status=429)  # type: ignore[attr-defined]
    patches(service).return_value.execute.side_effect = throttled
    clock.advance(5)  # past the write spacing, so any wait would be the 429's

    ops.post_progress(QUESTION, running())

    assert patches(service).return_value.execute.call_count == 1
    assert chat_sleeps == []


def test_an_entry_with_no_message_name_is_left_alone():
    ops, service = make_ops()
    ops.post_ack(ENTRY)

    ops.post_progress(ENTRY, running())

    assert patches(service).call_count == 0


def test_cards_of_runs_that_never_ended_are_bounded():
    ops, service = make_ops()
    for index in range(STASH_LIMIT + 5):
        ops.post_ack({**QUESTION, GC_MESSAGE_NAME: f"spaces/AAAA/messages/Q{index}"})

    ops.post_progress({**QUESTION, GC_MESSAGE_NAME: "spaces/AAAA/messages/Q0"}, running())
    assert patches(service).call_count == 0  # the oldest was dropped

    newest = f"spaces/AAAA/messages/Q{STASH_LIMIT + 4}"
    ops.post_progress({**QUESTION, GC_MESSAGE_NAME: newest}, running())
    assert patches(service).call_count == 1
