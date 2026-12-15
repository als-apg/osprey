"""Tests for the channel-agnostic per-message pipeline (``handle_event``).

This suite DEFINES the pipeline's ordering contract — it is not a port. The dedup store
is the real ``DedupStore`` (tmp-file backed) and the history the real
``ConversationHistory`` over an in-memory record
(:class:`~tests.bridges.record_double.MemoryRecord`), each subclassed only to ``mark``
their calls into the ``RecordingChannelOps`` timeline; the dispatcher is a stub that
records its payload, records its run's answer into that record the way a dispatch
worker does, and returns a canned terminal result; the retry-queue park defaults to the
REAL :func:`osprey.bridges.core.retry_queue.park` unless a test injects a seam.

The load-bearing invariants, each with a named test:

* claim precedes dispatch            — ``test_claim_precedes_dispatch``
* ack precedes dispatch              — ``test_ack_precedes_dispatch``
* history only after successful post — ``test_failed_post_answer_keeps_entry_queued_and_skips_history``
* ONE memoized probe per dispatch    — ``test_capability_probe_runs_once_for_all_three_consumers``
* downgrade seen on NEXT dispatch    — ``test_probe_downgrade_observed_on_next_dispatch``
* no-op InputDownload is invisible   — ``test_noop_input_download_leaves_payload_byte_identical``
* duplicate fires nothing            — ``test_duplicate_delivery_returns_duplicate_and_fires_nothing``
* unparseable event never claims     — ``test_unparseable_event_is_ignored_and_never_claims``
"""

from __future__ import annotations

import base64
import copy
import json
import logging
import uuid
from collections.abc import Mapping
from typing import Any

import pytest

from osprey.bridges.core import pipeline
from osprey.bridges.core.artifacts import FetchedArtifact
from osprey.bridges.core.config import CoreConfig
from osprey.bridges.core.dedup import DedupStore
from osprey.bridges.core.errors import UndeliverableError
from osprey.bridges.core.history import FAILED_TURN_ANSWER, RECORD_INCOMPLETE, TURN_FAILED
from osprey.bridges.core.people import MENTION_RULE
from osprey.bridges.core.pipeline import (
    EXPIRED_NOTE,
    HISTORY_RECORD_KEY,
    OVER_BUDGET_REASON,
    REINJECT_MAX_IMAGE_BYTES,
    SERVER_TOO_OLD_REASON,
    TOO_MANY_FILES_REASON,
    PipelineDeps,
    handle_event,
)
from osprey.bridges.core.ports import (
    InboundEvent,
    InputDownload,
    ReplyContext,
    RoomMember,
    RoomPeople,
)
from tests.bridges.conftest import RecordingChannelOps, RosterChannelOps
from tests.bridges.record_double import MemoryRecord, RecordHistory

MSG = "spaces/AAA/messages/1"
MSG2 = "spaces/AAA/messages/2"
QUESTION = "what is the orbit doing?"
HISTORY_KEY = "spaces/AAA"
ASKER = {"id": "users/7", "name": "Pat"}

COMPLETED = {
    "status": "completed",
    "text_output": "The orbit is stable.",
    "run_id": "run-1",
    "num_tool_calls": 3,
}


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def make_event(**over: Any) -> InboundEvent:
    fields: dict[str, Any] = {
        "message_id": MSG,
        "text": QUESTION,
        "sender_id": "users/7",
        "sender_display": "Pat",
        "history_key": HISTORY_KEY,
        "claim_meta": {"space": "spaces/AAA", "thread": "spaces/AAA/threads/T"},
    }
    fields.update(over)
    return InboundEvent(**fields)


def make_file(filename: str, data: bytes, mime: str = "image/png") -> dict[str, Any]:
    return {"filename": filename, "mime": mime, "content_b64": b64(data), "ingest": True}


class MarkingDedup(DedupStore):
    """Real dedup store that marks ``claim`` into the shared timeline."""

    def __init__(self, path: str, ops: RecordingChannelOps) -> None:
        super().__init__(path)
        self._ops = ops

    def claim(self, message_id: str, **meta: Any) -> bool:
        claimed = super().claim(message_id, **meta)
        self._ops.mark("claim", message_id=message_id, claimed=claimed)
        return claimed


class StubDispatcher:
    """Records each dispatch payload (deep-copied at call time) and marks the shared
    timeline; fires ``on_run_id`` before returning the canned terminal result, the
    way the real client persists the run id mid-handshake."""

    def __init__(
        self,
        ops: RecordingChannelOps,
        result: dict[str, Any] | None = None,
        record: MemoryRecord | None = None,
    ) -> None:
        self._ops = ops
        self.result = dict(COMPLETED if result is None else result)
        self.record = record
        self.calls: list[dict[str, Any]] = []

    def run(self, question: str, extra: dict | None = None, *, on_run_id=None) -> dict[str, Any]:
        self.calls.append({"question": question, "extra": copy.deepcopy(extra)})
        self._ops.mark("dispatch", question=question)
        run_id = self.result.get("run_id")
        if on_run_id is not None and run_id:
            on_run_id(run_id)
        if self.record is not None and run_id:
            # The worker records its run, final answer included, before it answers.
            self.record.answer(run_id, self.result.get("text_output"))
        return dict(self.result)


class CountingProbe:
    """A ``probe_capability`` double: counts calls, returns scripted verdicts."""

    def __init__(self, *verdicts: bool) -> None:
        self.verdicts = list(verdicts) or [True]
        self.calls = 0

    def __call__(self, _cfg: Any, capability: str) -> bool:
        assert capability == "input_files"
        self.calls += 1
        return self.verdicts[min(self.calls - 1, len(self.verdicts) - 1)]


class CapabilityProbe:
    """A ``probe_capability`` double: a verdict per capability, calls counted per capability."""

    def __init__(self, **verdicts: bool) -> None:
        self.verdicts = verdicts
        self.calls: dict[str, int] = {}

    def __call__(self, _cfg: Any, capability: str) -> bool:
        self.calls[capability] = self.calls.get(capability, 0) + 1
        return self.verdicts.get(capability, True)


def _prior(data: bytes, content_type: str | None = None):
    """A ``fetch_prior_artifact`` seam serving *data* under *content_type*."""
    return lambda cfg, rid, desc, mb: FetchedArtifact(data=data, content_type=content_type)


def make_deps(
    tmp_path,
    ops: RecordingChannelOps,
    *,
    result: dict[str, Any] | None = None,
    history: bool = True,
    probe=None,
    fetch_prior=None,
    park=None,
    cfg: CoreConfig | None = None,
) -> PipelineDeps:
    record = MemoryRecord()
    kwargs: dict[str, Any] = {
        "cfg": cfg if cfg is not None else CoreConfig(),
        "ops": ops,
        "dedup": MarkingDedup(str(tmp_path / "dedup.json"), ops),
        "dispatcher": StubDispatcher(ops, result=result, record=record),
        "history": RecordHistory(record, ops) if history else None,
        "probe_capability": probe if probe is not None else CountingProbe(True),
        "fetch_prior_artifact": (
            fetch_prior if fetch_prior is not None else lambda cfg, rid, desc, mb: None
        ),
    }
    if park is not None:
        kwargs["park"] = park
    return PipelineDeps(**kwargs)


# --- ignore / duplicate -------------------------------------------------------------


def test_unparseable_event_is_ignored_and_never_claims(tmp_path):
    ops = RecordingChannelOps()  # parse_result=None -> ignore
    deps = make_deps(tmp_path, ops)

    assert handle_event({"type": "MEMBERSHIP"}, deps) == "ignored"

    assert ops.names == ["parse_event"]  # no claim, no ack, no dispatch, nothing
    assert deps.dedup.get(MSG) is None


def test_duplicate_delivery_returns_duplicate_and_fires_nothing(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops)
    assert handle_event({}, deps) == "handled"
    entry_before = deps.dedup.get(MSG)
    first_pass = len(ops.names)

    assert handle_event({}, deps) == "duplicate"

    # The redelivery paid for the parse and the losing claim, nothing else.
    assert ops.names[first_pass:] == ["parse_event", "claim"]
    assert len(deps.dispatcher.calls) == 1
    assert ops.count("post_ack") == 1
    assert ops.count("resolve_reply_context") == 1
    assert deps.dedup.get(MSG) == entry_before


# --- claim / ack / dispatch ordering ------------------------------------------------


def test_claim_precedes_dispatch(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops)

    handle_event({}, deps)

    ops.assert_never_before("dispatch", "claim")


def test_ack_precedes_dispatch(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops)

    handle_event({}, deps)

    ops.assert_never_before("post_ack", "claim")
    ops.assert_never_before("dispatch", "post_ack")


def test_ack_precedes_reply_context(tmp_path):
    # The ack exists to eliminate latency: resolve_reply_context may cost the
    # adapter network round-trips, so the user's "on it" signal must never wait
    # on it. Strict check — no resolve may occur before the first ack.
    reply = ReplyContext(reply_to={"sender": "Sam", "text": "the original question"})
    ops = RecordingChannelOps(parse_result=make_event(), reply_context=reply)
    deps = make_deps(tmp_path, ops)

    handle_event({}, deps)

    ops.assert_never_before("resolve_reply_context", "post_ack")
    assert ops.count("post_ack") == 1
    assert ops.count("resolve_reply_context") == 1


def test_claim_persists_full_meta_before_anything_fires(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops)

    handle_event({}, deps)

    # The ack — the very first thing fired — already sees the fully persisted claim:
    # first-class fields AND the adapter's claim_meta, so a crash at any later point
    # can re-dispatch and re-address from the store alone.
    ack_entry = ops.of("post_ack")[0]["entry"]
    assert ack_entry["text"] == QUESTION
    assert ack_entry["sender_id"] == "users/7"
    assert ack_entry["sender_display"] == "Pat"
    assert ack_entry["history_key"] == HISTORY_KEY
    assert ack_entry["space"] == "spaces/AAA"
    assert ack_entry["thread"] == "spaces/AAA/threads/T"
    assert ack_entry["status"] == "pending"


# --- reply context ------------------------------------------------------------------


def test_reply_context_resolved_after_claim_and_persisted(tmp_path):
    reply = ReplyContext(
        reply_to={"sender": "Sam", "text": "the original question"},
        meta={"quoted_attachments": [{"resource_name": "r1", "content_name": "q.png"}]},
    )
    ops = RecordingChannelOps(parse_result=make_event(), reply_context=reply)
    deps = make_deps(tmp_path, ops)

    handle_event({}, deps)

    # After the claim (duplicates never pay for it), before the dispatch.
    ops.assert_order("claim", "post_ack", "resolve_reply_context", "dispatch")
    # Persisted for every re-dispatch path: base reply_to plus the reply meta.
    entry = deps.dedup.get(MSG)
    assert entry["reply_to"] == {"sender": "Sam", "text": "the original question"}
    assert entry["quoted_attachments"] == [{"resource_name": "r1", "content_name": "q.png"}]
    # Shipped with the dispatch.
    extra = deps.dispatcher.calls[0]["extra"]
    assert extra["reply_to"] == {"sender": "Sam", "text": "the original question"}
    # download_inputs ran off the REFRESHED entry, so it can fetch the quoted refs.
    assert ops.of("download_inputs")[0]["entry"]["quoted_attachments"] == [
        {"resource_name": "r1", "content_name": "q.png"}
    ]


# --- history in the payload ---------------------------------------------------------


def test_history_rides_the_payload(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops)
    deps.history.seed(HISTORY_KEY, "prior question", "prior answer", run_id="run-0")

    handle_event({}, deps)

    turns = deps.dispatcher.calls[0]["extra"]["conversation_so_far"]
    assert [t["question"] for t in turns] == ["prior question"]
    # And the settled exchange became the next turn.
    assert [t["answer"] for t in deps.history.recent(HISTORY_KEY)] == [
        "prior answer",
        "The orbit is stable.",
    ]


def test_the_second_question_sees_the_first_answer(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops)

    handle_event({}, deps)
    ops.parse_result = make_event(message_id=MSG2, text="and yesterday?")
    handle_event({}, deps)

    first, second = (call["extra"] for call in deps.dispatcher.calls)
    assert "conversation_so_far" not in first and HISTORY_RECORD_KEY not in first
    (turn,) = second["conversation_so_far"]
    assert (turn["question"], turn["answer"], turn["run_id"]) == (
        QUESTION,
        COMPLETED["text_output"],
        "run-1",
    )
    assert HISTORY_RECORD_KEY not in second


def test_each_dispatch_reads_its_conversation_once_with_a_drain(tmp_path):
    from osprey.agent_record.contract import Drain

    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, probe=CapabilityProbe(prior_answers=False))
    deps.history.seed(HISTORY_KEY, "long one", LONG_ANSWER, run_id="run-0")

    handle_event({}, deps)

    # The capability fallback re-cuts the same read rather than reading again.
    assert deps.history.record.reads == [
        {"conversation": HISTORY_KEY, "limit": deps.history.max_turns, "wait": Drain()}
    ]


@pytest.mark.parametrize(
    ("knob", "state"), [("unavailable", "unavailable"), ("incomplete", RECORD_INCOMPLETE)]
)
def test_a_history_read_the_record_cannot_answer_dispatches_without_history(tmp_path, knob, state):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops)
    deps.history.seed(HISTORY_KEY, "prior question", "prior answer", run_id="run-0")
    setattr(deps.history.record, knob, "agent-record is unreachable")

    assert handle_event({}, deps) == "handled"

    extra = deps.dispatcher.calls[0]["extra"]
    assert "conversation_so_far" not in extra
    assert extra[HISTORY_RECORD_KEY] == state
    assert extra["asker"] == ASKER
    # The answer still lands and the turn is still recorded.
    assert ops.count("post_answer") == 1
    assert [b["question"] for b in deps.history.record.bodies(HISTORY_KEY)] == [
        "prior question",
        QUESTION,
    ]


def test_an_answered_turn_is_one_bridge_turn_naming_its_run(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops)

    handle_event({}, deps)

    (turn,) = deps.history.record.turns
    assert turn["run_id"] == "run-1"
    assert turn["body"] == {
        "conversation": HISTORY_KEY,
        "run_id": "run-1",
        "question": QUESTION,
        "artifacts": [],
        "status": "answered",
        "asked_by": ASKER,
    }


def test_a_failed_turn_names_no_run_and_replays_the_marker(tmp_path):
    result = {"status": "error", "failure_class": "fatal", "run_id": "run-1"}
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, result=result)

    handle_event({}, deps)

    (turn,) = deps.history.record.turns
    assert turn["run_id"] is None
    assert turn["body"]["status"] == TURN_FAILED and turn["body"]["run_id"] == "run-1"
    deps.history.record.runs.clear()  # its replay needs no run lookup
    (replayed,) = deps.history.recent(HISTORY_KEY)
    assert replayed["answer"] == FAILED_TURN_ANSWER and replayed["run_id"] is None


def test_empty_history_key_skips_history_entirely(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event(history_key=""))
    deps = make_deps(tmp_path, ops)

    assert handle_event({}, deps) == "handled"

    assert ops.count("history_read") == 0
    assert ops.count("history_append") == 0
    assert deps.dispatcher.calls[0]["extra"] == {"asker": ASKER}


# --- who asked ----------------------------------------------------------------------


def test_the_asker_rides_the_payload(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops)

    handle_event({}, deps)

    assert deps.dispatcher.calls[0]["extra"]["asker"] == ASKER


def test_an_event_with_no_sender_ships_no_asker(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event(sender_id="", sender_display=""))
    deps = make_deps(tmp_path, ops, history=False)

    handle_event({}, deps)

    assert deps.dispatcher.calls[0]["extra"] is None


def test_the_history_turn_records_who_asked(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops)

    handle_event({}, deps)

    [turn] = deps.history.recent(HISTORY_KEY)
    assert turn["answer"] == "The orbit is stable."
    assert turn["asked_by"] == ASKER


def test_a_failed_turn_records_who_asked(tmp_path):
    result = {"status": "error", "failure_class": "fatal", "run_id": "run-1"}
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, result=result)

    handle_event({}, deps)

    [turn] = deps.history.recent(HISTORY_KEY)
    assert turn["question"] == QUESTION
    assert turn["asked_by"] == ASKER


# --- who is in the room -------------------------------------------------------------

ROOM = RoomPeople(members=(RoomMember("users/7", "Pat"), RoomMember("users/9")), mentions=True)


def test_the_room_rides_the_payload_beside_the_asker(tmp_path):
    ops = RosterChannelOps(parse_result=make_event(), room_people=ROOM)
    deps = make_deps(tmp_path, ops, history=False)

    handle_event({}, deps)

    assert deps.dispatcher.calls[0]["extra"] == {
        "asker": ASKER,
        "room": {
            "members": [{"id": "users/7", "name": "Pat"}, {"id": "users/9", "name": None}],
            "mentions": MENTION_RULE,
        },
    }


def test_a_roster_that_raises_dispatches_with_the_asker_only(tmp_path, caplog):
    ops = RosterChannelOps(parse_result=make_event(), room_people=RuntimeError("boom"))
    deps = make_deps(tmp_path, ops, history=False)

    with caplog.at_level(logging.WARNING, logger="osprey.bridges.core.pipeline"):
        assert handle_event({}, deps) == "handled"

    assert deps.dispatcher.calls[0]["extra"] == {"asker": ASKER}
    assert any("room roster failed" in rec.message for rec in caplog.records)


def test_a_roster_that_answers_none_ships_no_room(tmp_path):
    ops = RosterChannelOps(parse_result=make_event(), room_people=None)
    deps = make_deps(tmp_path, ops, history=False)

    handle_event({}, deps)

    assert deps.dispatcher.calls[0]["extra"] == {"asker": ASKER}
    assert ops.count("room_people") == 1


def test_an_adapter_without_a_roster_ships_no_room(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, history=False)

    handle_event({}, deps)

    assert "room" not in deps.dispatcher.calls[0]["extra"]


def test_the_roster_is_asked_after_the_claim_and_the_ack(tmp_path):
    ops = RosterChannelOps(parse_result=make_event(), room_people=ROOM)
    deps = make_deps(tmp_path, ops, history=False)

    handle_event({}, deps)

    ops.assert_order("claim", "post_ack", "room_people", "dispatch")
    ops.assert_never_before("room_people", "post_ack")


# --- progress while the run is in flight --------------------------------------------


class ProgressChannelOps(RecordingChannelOps):
    """A :class:`RecordingChannelOps` that also implements the optional
    :class:`~osprey.bridges.core.ports.ProgressReporter` port; ``fail`` is raised by
    every call, after it is recorded."""

    def __init__(self, *, fail: BaseException | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.fail = fail

    def post_progress(self, entry: Mapping[str, Any], progress: Mapping[str, Any]) -> None:
        self._record("post_progress", {"entry": entry, "progress": dict(progress)})
        if self.fail is not None:
            raise self.fail

    @property
    def shown(self) -> list[dict[str, Any]]:
        return [call.details["progress"] for call in self.calls if call.op == "post_progress"]


class ProgressDispatcher(StubDispatcher):
    """A :class:`StubDispatcher` whose run states ``progress`` while it is polled, and
    keeps whether it was asked to report at all."""

    def __init__(self, ops: RecordingChannelOps, *progress: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(ops, **kwargs)
        self.progress = progress
        self.asked_to_report: list[bool] = []

    def run(self, question, extra=None, *, on_run_id=None, on_progress=None):
        self.asked_to_report.append(on_progress is not None)
        for progress in self.progress:
            on_progress(progress)
        return super().run(question, extra, on_run_id=on_run_id)


def test_a_reporter_is_shown_each_step_and_then_how_the_run_ended(tmp_path):
    ops = ProgressChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, history=False)
    deps.dispatcher = ProgressDispatcher(
        ops, {"steps": 1, "tool": "Read"}, {"steps": 2, "tool": "Grep", "text": "Plotting."}
    )

    assert handle_event({}, deps) == "handled"

    assert ops.shown == [
        {"steps": 1, "tool": "Read", "status": "running"},
        {"steps": 2, "tool": "Grep", "text": "Plotting.", "status": "running"},
        {"steps": 2, "tool": "Grep", "text": "Plotting.", "status": "completed"},
    ]
    ops.assert_order("post_ack", "dispatch", "post_progress", "post_answer")
    ops.assert_never_before("post_progress", "post_ack")


def test_progress_is_shown_for_the_persisted_entry(tmp_path):
    ops = ProgressChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, history=False)
    deps.dispatcher = ProgressDispatcher(ops, {"steps": 1})

    handle_event({}, deps)

    entries = [call.details["entry"] for call in ops.calls if call.op == "post_progress"]
    assert all(entry["text"] == make_event().text for entry in entries)
    assert len(entries) == 2


def test_a_run_that_stated_no_progress_is_still_reported_ended(tmp_path):
    ops = ProgressChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, history=False)
    deps.dispatcher = ProgressDispatcher(ops)

    handle_event({}, deps)

    assert ops.shown == [{"status": "completed"}]


def test_a_run_that_failed_is_reported_with_its_own_status(tmp_path):
    ops = ProgressChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, history=False, park=lambda *a, **k: None)
    deps.dispatcher = ProgressDispatcher(
        ops, {"steps": 4}, result={**COMPLETED, "status": "error", "error": "boom"}
    )

    handle_event({}, deps)

    assert ops.shown[-1] == {"steps": 4, "status": "error"}


def test_a_reporter_that_raises_never_costs_the_answer(tmp_path, caplog):
    ops = ProgressChannelOps(parse_result=make_event(), fail=RuntimeError("card refused"))
    deps = make_deps(tmp_path, ops, history=False)
    deps.dispatcher = ProgressDispatcher(ops, {"steps": 1}, {"steps": 2})

    with caplog.at_level(logging.WARNING, logger="osprey.bridges.core.pipeline"):
        assert handle_event({}, deps) == "handled"

    assert ops.count("post_progress") == 3  # every step and the end were still offered
    assert ops.count("post_answer") == 1
    assert any("progress report failed" in rec.message for rec in caplog.records)


def test_an_adapter_without_the_port_dispatches_as_before(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, history=False)
    deps.dispatcher = ProgressDispatcher(ops)

    assert handle_event({}, deps) == "handled"

    assert deps.dispatcher.asked_to_report == [False]


# --- terminal settle ----------------------------------------------------------------


def test_settle_order_answer_then_files_then_history(tmp_path):
    result = dict(
        COMPLETED,
        artifacts=[{"artifact_id": "art-1", "filename": "plot.png", "delivered_mime": "image/png"}],
    )
    ops = RecordingChannelOps(
        parse_result=make_event(), file_urls={"art-1": "https://pub/art-1.png"}
    )
    deps = make_deps(tmp_path, ops, result=result)

    assert handle_event({}, deps) == "handled"

    # Strict "only ever after" checks: nothing history- or file-shaped may occur
    # before the first successful post (greedy subsequence matching would miss a
    # stray earlier occurrence).
    ops.assert_never_before("history_append", "post_answer")
    ops.assert_never_before("history_append", "deliver_files")
    ops.assert_never_before("deliver_files", "post_answer")
    entry = deps.dedup.get(MSG)
    assert entry["status"] == "completed"
    assert entry["run_id"] == "run-1"
    # The deliver_files return was stamped onto this turn's OUTPUT descriptor.
    (turn,) = deps.history.recent(HISTORY_KEY)
    assert turn["artifacts"] == [
        {
            "entry_id": "art-1",
            "filename": "plot.png",
            "delivered_mime": "image/png",
            "origin": "output",
            "public_url": "https://pub/art-1.png",
        }
    ]


def test_settle_survives_a_raising_file_delivery(tmp_path):
    """``deliver_files`` never raises by contract, but the answer has already landed: a
    misbehaving adapter must not cost the terminal mark or the history turn — the same
    guarantee the drain and reconcile delivery paths give."""
    ops = RecordingChannelOps(parse_result=make_event())
    ops.fail_next("deliver_files", RuntimeError("upload exploded"))
    deps = make_deps(tmp_path, ops)

    assert handle_event({}, deps) == "handled"

    assert deps.dedup.get(MSG)["status"] == "completed"
    assert [turn["answer"] for turn in deps.history.recent(HISTORY_KEY)] == [
        COMPLETED["text_output"]
    ]


def test_an_undeliverable_post_answer_settles_terminal_instead_of_queueing(tmp_path):
    """Parking an answer the channel permanently refuses would only hand the drain the
    same refusal later; the entry settles now with the refusal on record."""
    ops = RecordingChannelOps(parse_result=make_event())
    ops.fail_next("post_answer", UndeliverableError("not a member of the space"))
    deps = make_deps(tmp_path, ops)

    assert handle_event({}, deps) == "handled"

    entry = deps.dedup.get(MSG)
    assert entry["status"] == "error"
    assert entry["give_up_reason"] == "undeliverable: not a member of the space"
    assert ops.count("deliver_files") == 0
    assert deps.history.recent(HISTORY_KEY) == []


def test_failed_post_answer_keeps_entry_queued_and_skips_history(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    ops.fail_next("post_answer", RuntimeError("channel 500"))
    deps = make_deps(tmp_path, ops)

    assert handle_event({}, deps) == "handled"

    # No terminal mark, no file delivery, no history of any kind.
    assert ops.count("deliver_files") == 0
    assert ops.count("history_append") == 0
    assert ops.count("history_append_failed") == 0
    assert deps.history.recent(HISTORY_KEY) == []
    # The entry stays QUEUED with its run id intact, so the drain's re-attach path
    # re-delivers the already-computed answer next cycle instead of dropping it.
    entry = deps.dedup.get(MSG)
    assert entry["status"] == "queued"
    assert entry["run_id"] == "run-1"
    assert entry["queued_at"] > 0
    assert entry["first_queued_at"] > 0


def test_error_result_posts_wording_and_appends_failed_marker(tmp_path):
    result = {"status": "error", "failure_class": "fatal", "run_id": "run-1"}
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, result=result)

    assert handle_event({}, deps) == "handled"

    # Non-retryable: the channel posts its error wording (post_answer), the entry is
    # terminal, and the QUESTION is kept with the failed-turn marker — the raw error
    # text is never replayed into history.
    assert ops.count("post_answer") == 1
    assert ops.count("post_queued") == 0
    assert deps.dedup.get(MSG)["status"] == "error"
    assert ops.of("history_append_failed") == [{"key": HISTORY_KEY, "question": QUESTION}]


# --- retryable failures park --------------------------------------------------------

RETRYABLE = {
    "status": "error",
    "failure_class": "infrastructure",
    "num_tool_calls": 0,
    "run_id": "run-1",
}


def test_retryable_failure_parks_via_real_retry_queue(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, result=RETRYABLE)  # default park = retry_queue.park

    assert handle_event({}, deps) == "handled"

    # Parked, not settled: queued notice instead of an answer, no history.
    assert ops.count("post_answer") == 0
    assert ops.count("post_queued") == 1
    assert ops.count("history_append") == 0
    assert deps.history.recent(HISTORY_KEY) == []
    entry = deps.dedup.get(MSG)
    assert entry["status"] == "queued"
    assert entry["attempts"] == 0
    assert entry["failure_class"] == "infrastructure"
    assert entry["queued_at"] > 0


def test_injected_park_seam_receives_persisted_entry_and_result(tmp_path):
    parked: list[tuple[str, str, str]] = []

    def park(_ops, _dedup, message_id, entry, result):
        parked.append((message_id, entry["text"], result["failure_class"]))

    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, result=RETRYABLE, park=park)

    assert handle_event({}, deps) == "handled"

    assert parked == [(MSG, QUESTION, "infrastructure")]
    assert ops.count("post_answer") == 0


# --- the single memoized capability probe -------------------------------------------


def test_capability_probe_runs_once_for_all_three_consumers(tmp_path):
    # All three probe consumers in one dispatch: the message's own attachment, a
    # quoted-message attachment (both via download_inputs), and a prior-image
    # re-injection from history.
    inputs = InputDownload(files=(make_file("own.png", b"OWN"), make_file("quoted.png", b"QUOTED")))
    ops = RecordingChannelOps(parse_result=make_event(), inputs=inputs)
    probe = CountingProbe(True)
    deps = make_deps(tmp_path, ops, probe=probe, fetch_prior=_prior(b"PRIOR"))
    deps.history.seed(
        HISTORY_KEY,
        "plot it",
        "done",
        run_id="run-0",
        artifacts=[
            {
                "entry_id": "art-0",
                "filename": "prior.png",
                "delivered_mime": "image/png",
                "origin": "output",
            }
        ],
    )

    handle_event({}, deps)

    assert probe.calls == 1
    files = deps.dispatcher.calls[0]["extra"]["input_files"]
    # Own file first, quoted after (list order from download_inputs), re-injected
    # prior last — fresh files ingest=True, replayed prior ingest=False.
    assert [f["filename"] for f in files] == ["own.png", "quoted.png", "prior.png"]
    assert [f["ingest"] for f in files] == [True, True, False]
    assert files[2]["content_b64"] == b64(b"PRIOR")


def test_probe_downgrade_observed_on_next_dispatch(tmp_path):
    inputs = InputDownload(files=(make_file("own.png", b"OWN"),))
    ops = RecordingChannelOps(parse_result=make_event(), inputs=inputs)
    probe = CountingProbe(True, False)
    deps = make_deps(tmp_path, ops, probe=probe, history=False)

    handle_event({}, deps)
    ops.parse_result = make_event(message_id=MSG2)
    handle_event({}, deps)

    # The memo is per-dispatch, never global: the second dispatch re-probed and
    # observed the downgrade — no bytes shipped, an honest skip note instead.
    assert probe.calls == 2
    first, second = (call["extra"] for call in deps.dispatcher.calls)
    assert [f["filename"] for f in first["input_files"]] == ["own.png"]
    assert "input_files" not in second
    assert second["skipped_attachments"] == [
        {"filename": "own.png", "reason": SERVER_TOO_OLD_REASON}
    ]


def test_probe_is_lazy_when_nothing_would_ship(tmp_path):
    # Skip notes alone ship without ever probing: there are no bytes to gate.
    inputs = InputDownload(skipped=({"filename": "big.bin", "reason": "too large"},))
    ops = RecordingChannelOps(parse_result=make_event(), inputs=inputs)
    probe = CountingProbe(True)
    deps = make_deps(tmp_path, ops, probe=probe, history=False)

    handle_event({}, deps)

    assert probe.calls == 0
    assert deps.dispatcher.calls[0]["extra"] == {
        "asker": ASKER,
        "skipped_attachments": [{"filename": "big.bin", "reason": "too large"}],
    }


# --- the no-op InputDownload invariant ----------------------------------------------


def test_noop_input_download_leaves_payload_byte_identical(tmp_path):
    # A text-only message: the adapter returns the empty InputDownload(), which adds
    # no key to the payload — the dispatch carries only who asked, exactly as the
    # no-attachment path does, and the probe never fires.
    ops = RecordingChannelOps(parse_result=make_event())  # inputs = InputDownload()
    probe = CountingProbe(True)
    deps = make_deps(tmp_path, ops, probe=probe, history=False)

    assert handle_event({}, deps) == "handled"

    assert ops.count("download_inputs") == 1
    assert deps.dispatcher.calls[0] == {"question": QUESTION, "extra": {"asker": ASKER}}
    assert probe.calls == 0


# --- the engine-owned fresh-file budget ---------------------------------------------


def test_fresh_budget_count_cap_in_list_order(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_FILES", 2)
    inputs = InputDownload(
        files=(make_file("f1", b"aa"), make_file("f2", b"b"), make_file("f3", b"cc"))
    )
    ops = RecordingChannelOps(parse_result=make_event(), inputs=inputs)
    deps = make_deps(tmp_path, ops, history=False)

    handle_event({}, deps)

    extra = deps.dispatcher.calls[0]["extra"]
    assert [f["filename"] for f in extra["input_files"]] == ["f1", "f2"]
    assert extra["skipped_attachments"] == [{"filename": "f3", "reason": TOO_MANY_FILES_REASON}]


def test_fresh_budget_bytes_cap_can_decline_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_TOTAL_BYTES", 1)
    inputs = InputDownload(files=(make_file("f1", b"too-big"),))
    ops = RecordingChannelOps(parse_result=make_event(), inputs=inputs)
    probe = CountingProbe(True)
    deps = make_deps(tmp_path, ops, probe=probe, history=False)

    handle_event({}, deps)

    # Everything declined -> skips-only payload, and no probe (nothing to send).
    assert probe.calls == 0
    assert deps.dispatcher.calls[0]["extra"] == {
        "asker": ASKER,
        "skipped_attachments": [{"filename": "f1", "reason": OVER_BUDGET_REASON}],
    }


# --- quoted-bucket provenance routing -----------------------------------------------


def make_reply(**meta: Any) -> ReplyContext:
    return ReplyContext(reply_to={"sender": "Sam", "text": "the original question"}, **meta)


def test_quoted_files_deliver_into_reply_to_provenance(tmp_path):
    inputs = InputDownload(
        files=(make_file("own.png", b"OWN"),),
        quoted_files=(make_file("quoted.png", b"QUOTED"),),
    )
    ops = RecordingChannelOps(parse_result=make_event(), reply_context=make_reply(), inputs=inputs)
    deps = make_deps(tmp_path, ops, history=False)

    handle_event({}, deps)

    extra = deps.dispatcher.calls[0]["extra"]
    # Bytes ride input_files own-first; provenance splits: own top-level, quoted
    # inside reply_to (delivered filenames), exactly the worker payload contract.
    assert [f["filename"] for f in extra["input_files"]] == ["own.png", "quoted.png"]
    assert extra["skipped_attachments"] == []
    assert extra["reply_to"]["attachments"] == ["quoted.png"]
    assert "skipped_attachments" not in extra["reply_to"]


def test_quoted_file_trimmed_by_budget_skips_into_reply_to_bucket(tmp_path, monkeypatch):
    # The shared budget runs across files THEN quoted_files: with room for one file,
    # the own attachment wins and the quoted one is trimmed — and its skip note lands
    # in reply_to["skipped_attachments"], NOT the top-level own bucket.
    monkeypatch.setattr(pipeline, "MAX_FILES", 1)
    inputs = InputDownload(
        files=(make_file("own.png", b"OWN"),),
        quoted_files=(make_file("quoted.png", b"QUOTED"),),
    )
    ops = RecordingChannelOps(parse_result=make_event(), reply_context=make_reply(), inputs=inputs)
    deps = make_deps(tmp_path, ops, history=False)

    handle_event({}, deps)

    extra = deps.dispatcher.calls[0]["extra"]
    assert [f["filename"] for f in extra["input_files"]] == ["own.png"]
    assert extra["skipped_attachments"] == []
    assert extra["reply_to"]["skipped_attachments"] == [
        {"filename": "quoted.png", "reason": TOO_MANY_FILES_REASON}
    ]
    assert "attachments" not in extra["reply_to"]
    # The persisted reply_to is untouched — provenance notes ride the payload only.
    assert deps.dedup.get(MSG)["reply_to"] == {"sender": "Sam", "text": "the original question"}


def test_budget_bytes_shared_across_own_then_quoted(tmp_path, monkeypatch):
    # The byte cap is one budget over both buckets, consumed in own-then-quoted
    # order: own fits, the quoted file would bust the remainder and is trimmed into
    # its own bucket with the over-budget reason.
    monkeypatch.setattr(pipeline, "MAX_TOTAL_BYTES", 4)
    inputs = InputDownload(
        files=(make_file("own.png", b"abc"),),
        quoted_files=(make_file("quoted.png", b"de"),),
    )
    ops = RecordingChannelOps(parse_result=make_event(), reply_context=make_reply(), inputs=inputs)
    deps = make_deps(tmp_path, ops, history=False)

    handle_event({}, deps)

    extra = deps.dispatcher.calls[0]["extra"]
    assert [f["filename"] for f in extra["input_files"]] == ["own.png"]
    assert extra["reply_to"]["skipped_attachments"] == [
        {"filename": "quoted.png", "reason": OVER_BUDGET_REASON}
    ]


def test_non_capable_pair_routes_skips_to_matching_buckets(tmp_path):
    # Non-capable pair: no bytes ship anywhere, and each undeliverable file's
    # SERVER_TOO_OLD note joins the adapter's own skips in the MATCHING bucket.
    inputs = InputDownload(
        files=(make_file("own.png", b"OWN"),),
        skipped=({"filename": "own-huge.bin", "reason": "too large"},),
        quoted_files=(make_file("quoted.png", b"QUOTED"),),
        quoted_skipped=({"filename": "quoted-drive.doc", "reason": "drive file"},),
    )
    ops = RecordingChannelOps(parse_result=make_event(), reply_context=make_reply(), inputs=inputs)
    deps = make_deps(tmp_path, ops, probe=CountingProbe(False), history=False)

    handle_event({}, deps)

    extra = deps.dispatcher.calls[0]["extra"]
    assert "input_files" not in extra
    assert extra["skipped_attachments"] == [
        {"filename": "own-huge.bin", "reason": "too large"},
        {"filename": "own.png", "reason": SERVER_TOO_OLD_REASON},
    ]
    assert extra["reply_to"]["skipped_attachments"] == [
        {"filename": "quoted-drive.doc", "reason": "drive file"},
        {"filename": "quoted.png", "reason": SERVER_TOO_OLD_REASON},
    ]
    assert "attachments" not in extra["reply_to"]


def test_quoted_skips_alone_ride_reply_to_without_probing(tmp_path):
    # Skip notes alone (both buckets) ship without probing: nothing to send.
    inputs = InputDownload(
        skipped=({"filename": "own.bin", "reason": "too large"},),
        quoted_skipped=({"filename": "quoted.bin", "reason": "too large"},),
    )
    ops = RecordingChannelOps(parse_result=make_event(), reply_context=make_reply(), inputs=inputs)
    probe = CountingProbe(True)
    deps = make_deps(tmp_path, ops, probe=probe, history=False)

    handle_event({}, deps)

    assert probe.calls == 0
    extra = deps.dispatcher.calls[0]["extra"]
    assert extra["skipped_attachments"] == [{"filename": "own.bin", "reason": "too large"}]
    assert extra["reply_to"]["skipped_attachments"] == [
        {"filename": "quoted.bin", "reason": "too large"}
    ]


def test_quoted_bucket_without_reply_context_is_dropped_with_warning(tmp_path, caplog):
    # Quoted files with no resolved reply are an adapter contract violation: there is
    # no reply_to to fold their provenance into, so the bucket is dropped loudly and
    # the dispatch proceeds.
    inputs = InputDownload(quoted_files=(make_file("quoted.png", b"QUOTED"),))
    ops = RecordingChannelOps(parse_result=make_event(), inputs=inputs)  # no reply_context
    deps = make_deps(tmp_path, ops, history=False)

    with caplog.at_level(logging.WARNING, logger="osprey.bridges.core.pipeline"):
        assert handle_event({}, deps) == "handled"

    assert deps.dispatcher.calls[0]["extra"] == {"asker": ASKER}
    assert any("quoted" in rec.message for rec in caplog.records)


# --- reserved-key collision detection -----------------------------------------------


def test_claim_meta_reserved_key_collision_fails_before_anything_fires(tmp_path):
    # A Talk adapter stamping claim_meta["reply_to"] would have it clobbered by the
    # engine's persisted reply context — the collision must fail fast, before the
    # claim, so nothing is half-processed.
    event = make_event(claim_meta={"space": "spaces/AAA", "reply_to": {"sender": "x"}})
    ops = RecordingChannelOps(parse_result=event)
    deps = make_deps(tmp_path, ops)

    with pytest.raises(ValueError, match="reply_to"):
        handle_event({}, deps)

    assert ops.names == ["parse_event"]  # no claim, no ack, no dispatch
    assert deps.dedup.get(MSG) is None


def test_reply_meta_reserved_key_collision_is_stripped_loudly(tmp_path, caplog):
    # The claim has already committed when reply meta arrives, so a colliding key
    # cannot fail the message — it is stripped (the drain's bookkeeping stays
    # uncorrupted) and logged as an error, while legitimate meta persists.
    reply = ReplyContext(
        reply_to={"sender": "Sam", "text": "the original question"},
        meta={"attempts": 99, "quoted_attachments": [{"resource_name": "r1"}]},
    )
    ops = RecordingChannelOps(parse_result=make_event(), reply_context=reply)
    deps = make_deps(tmp_path, ops)

    with caplog.at_level(logging.ERROR, logger="osprey.bridges.core.pipeline"):
        assert handle_event({}, deps) == "handled"

    entry = deps.dedup.get(MSG)
    assert "attempts" not in entry  # the drain give-up ceiling field survived intact
    assert entry["quoted_attachments"] == [{"resource_name": "r1"}]
    assert any("attempts" in rec.getMessage() for rec in caplog.records)


# --- prior-image re-injection edge cases --------------------------------------------


def _seed_prior_image(deps: PipelineDeps) -> None:
    deps.history.seed(
        HISTORY_KEY,
        "plot it",
        "done",
        run_id="run-0",
        artifacts=[
            {
                "entry_id": "art-0",
                "filename": "prior.png",
                "delivered_mime": "image/png",
                "origin": "output",
            }
        ],
    )


def test_unfetchable_prior_flagged_expired_without_store_pollution(tmp_path):
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, fetch_prior=lambda cfg, rid, d, mb: None)
    _seed_prior_image(deps)

    assert handle_event({}, deps) == "handled"

    extra = deps.dispatcher.calls[0]["extra"]
    assert "input_files" not in extra
    # The outgoing payload's descriptor carries the note...
    (turn,) = extra["conversation_so_far"]
    assert turn["artifacts"][0]["note"] == EXPIRED_NOTE
    # ...but the recorded turn was never changed (the settled exchange recorded a
    # second turn behind it; the seeded turn is the first).
    stored = deps.history.recent(HISTORY_KEY)[0]
    assert "note" not in stored["artifacts"][0]


def test_reinjected_prior_dedupes_against_own_attachment(tmp_path):
    # The user re-attached the very plot they are asking about: the prior fetch
    # returns identical bytes, which must not ship twice.
    inputs = InputDownload(files=(make_file("own-copy.png", b"SAME-BYTES"),))
    ops = RecordingChannelOps(parse_result=make_event(), inputs=inputs)
    deps = make_deps(tmp_path, ops, fetch_prior=_prior(b"SAME-BYTES"))
    _seed_prior_image(deps)

    handle_event({}, deps)

    files = deps.dispatcher.calls[0]["extra"]["input_files"]
    assert [f["filename"] for f in files] == ["own-copy.png"]


def test_a_prior_whose_bytes_are_not_an_image_is_not_reinjected(tmp_path):
    # osprey #503: the descriptor predicted image/png, but the render failed and
    # the byte route served the original CSV. Shipping those bytes labelled
    # image/png would hand the model a file that is not the image it is told to
    # look at; the descriptor still rides conversation_so_far either way.
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, fetch_prior=_prior(b"x,sin_x\n0,0\n", "text/csv"))
    _seed_prior_image(deps)

    assert handle_event({}, deps) == "handled"

    extra = deps.dispatcher.calls[0]["extra"]
    assert "input_files" not in extra
    (turn,) = extra["conversation_so_far"]
    assert turn["artifacts"][0]["delivered_mime"] == "image/png"


def test_a_prior_over_the_worker_image_cap_is_not_reinjected(tmp_path):
    # A plot inside the re-injection total but over the worker's per-image cap would
    # make the worker refuse the whole follow-up; the engine asks the fetch for no
    # more than the cap and drops anything bigger a seam hands back anyway.
    limits: list[int] = []

    def fetch(_cfg, _rid, _desc, max_bytes):
        limits.append(max_bytes)
        return FetchedArtifact(data=b"x" * (REINJECT_MAX_IMAGE_BYTES + 1), content_type="image/png")

    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, fetch_prior=fetch)
    _seed_prior_image(deps)

    assert handle_event({}, deps) == "handled"

    assert limits == [REINJECT_MAX_IMAGE_BYTES]
    extra = deps.dispatcher.calls[0]["extra"]
    assert "input_files" not in extra
    (turn,) = extra["conversation_so_far"]
    assert turn["artifacts"][0]["note"] == EXPIRED_NOTE


def test_a_reinjected_prior_is_labelled_with_the_served_type(tmp_path):
    # The prediction said PNG, the byte route served JPEG: the model is told what
    # it actually got.
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, fetch_prior=_prior(b"JPEG-BYTES", "image/jpeg"))
    _seed_prior_image(deps)

    handle_event({}, deps)

    (file,) = deps.dispatcher.calls[0]["extra"]["input_files"]
    assert file["mime"] == "image/jpeg"


def test_a_prior_served_without_a_content_type_keeps_the_predicted_mime(tmp_path):
    # An older worker sends no Content-Type; the prediction is all there is.
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(tmp_path, ops, fetch_prior=_prior(b"PRIOR"))
    _seed_prior_image(deps)

    handle_event({}, deps)

    (file,) = deps.dispatcher.calls[0]["extra"]["input_files"]
    assert file["mime"] == "image/png"


# --- long earlier answers -----------------------------------------------------------

LONG_ANSWER = ("| PV:NAME | 1.2345 | ok |\n" * 500)[:10_000]


def _follow_up_after_a_long_answer(tmp_path, *, probe=None, cfg=None, answer=LONG_ANSWER):
    """Dispatch 1 answers ``answer`` under a fresh run id; dispatch 2 is the follow-up."""
    run = str(uuid.uuid4())
    ops = RecordingChannelOps(parse_result=make_event())
    deps = make_deps(
        tmp_path,
        ops,
        result={"status": "completed", "text_output": answer, "run_id": run},
        probe=probe if probe is not None else CapabilityProbe(),
        cfg=cfg,
    )
    handle_event({}, deps)
    ops.parse_result = make_event(message_id=MSG2)
    handle_event({}, deps)
    return deps, run, deps.dispatcher.calls[1]["extra"]


def test_a_follow_up_dispatch_replays_a_long_answer_shortened(tmp_path):
    deps, run, extra = _follow_up_after_a_long_answer(tmp_path / "short")
    _, _, full = _follow_up_after_a_long_answer(
        tmp_path / "full", cfg=CoreConfig(history_answer_limit=0)
    )

    turn = extra["conversation_so_far"][0]
    assert len(turn["answer"]) < 3000
    assert run in turn["answer"]
    assert turn["answer_chars"] == 10_000
    assert extra["prior_answer_runs"] == [run]
    assert len(json.dumps(extra)) < len(json.dumps(full))
    assert deps.history.recent(HISTORY_KEY)[0]["answer"] == LONG_ANSWER


def test_a_pair_without_prior_answers_gets_every_answer_in_full(tmp_path):
    probe = CapabilityProbe(prior_answers=False)
    _, _, extra = _follow_up_after_a_long_answer(tmp_path, probe=probe)

    turn = extra["conversation_so_far"][0]
    assert turn["answer"] == LONG_ANSWER
    assert "answer_chars" not in turn
    assert "prior_answer_runs" not in extra
    assert probe.calls["prior_answers"] == 1


def test_the_prior_answers_probe_runs_only_when_an_answer_would_be_shortened(tmp_path):
    probe = CapabilityProbe()
    _, _, extra = _follow_up_after_a_long_answer(tmp_path, probe=probe, answer="short answer")

    assert extra["conversation_so_far"][0]["answer"] == "short answer"
    assert "prior_answer_runs" not in extra
    assert probe.calls.get("prior_answers", 0) == 0


def test_a_zero_limit_replays_every_answer_in_full_and_never_probes(tmp_path):
    probe = CapabilityProbe()
    _, _, extra = _follow_up_after_a_long_answer(
        tmp_path, probe=probe, cfg=CoreConfig(history_answer_limit=0)
    )

    assert extra["conversation_so_far"][0]["answer"] == LONG_ANSWER
    assert "prior_answer_runs" not in extra
    assert probe.calls.get("prior_answers", 0) == 0
