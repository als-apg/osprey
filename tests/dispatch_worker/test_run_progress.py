"""What a run in flight is doing: the digest a pending status body carries.

Covers the ``run_progress`` module alone (which events move the digest, how it is
bounded, that raw model output never raises), the event queue that feeds it, and the
status body: ``progress`` rides a pending answer only, with the step count read from
``run_stats`` rather than kept twice.
"""

from __future__ import annotations

import time

import pytest

from osprey.mcp_server.dispatch_worker import dispatch_api, run_progress, run_stats


@pytest.fixture(autouse=True)
def _clean():
    """Isolate the module-level maps between tests."""
    run_progress._progress.clear()
    run_stats._run_stats.clear()
    yield
    run_progress._progress.clear()
    run_stats._run_stats.clear()


def _todo_write(*rows: object) -> dict[str, object]:
    return {"type": "tool_start", "name": run_progress.TODO_TOOL, "input": {"todos": list(rows)}}


# ---------------------------------------------------------------------------
# the digest alone
# ---------------------------------------------------------------------------


def test_a_run_with_no_event_has_no_digest():
    assert run_progress.snapshot("r1") is None


def test_a_tool_start_names_the_tool_the_run_is_in():
    run_progress.note("r1", {"type": "tool_start", "name": "Read", "input": {}})
    run_progress.note("r1", {"type": "tool_start", "name": "mcp__files__search", "input": {}})

    assert run_progress.snapshot("r1") == {"tool": "mcp__files__search", "text": "", "todos": []}


def test_text_keeps_the_last_line_that_says_something():
    run_progress.note(
        "r1", {"type": "text", "content": "First I read the file.\n\nThen I plot.\n\n"}
    )

    assert run_progress.snapshot("r1")["text"] == "Then I plot."


def test_text_with_no_words_leaves_the_earlier_line():
    run_progress.note("r1", {"type": "text", "content": "Reading the file."})
    run_progress.note("r1", {"type": "text", "content": "\n  \n"})

    assert run_progress.snapshot("r1")["text"] == "Reading the file."


def test_a_long_line_is_cut_to_the_limit():
    run_progress.note("r1", {"type": "text", "content": "x" * (run_progress.TEXT_LIMIT + 50)})

    text = run_progress.snapshot("r1")["text"]
    assert len(text) == run_progress.TEXT_LIMIT
    assert text.endswith("…")


def test_the_plan_tool_replaces_the_checklist():
    run_progress.note("r1", _todo_write({"content": "Read", "status": "in_progress"}))
    run_progress.note(
        "r1",
        _todo_write(
            {"content": "Read", "status": "completed"},
            {"content": "Plot", "status": "in_progress"},
        ),
    )

    assert run_progress.snapshot("r1")["todos"] == [
        {"content": "Read", "status": "completed"},
        {"content": "Plot", "status": "in_progress"},
    ]


def test_the_checklist_is_capped_and_its_rows_cut():
    rows = [{"content": "y" * 500, "status": "pending"} for _ in range(run_progress.MAX_TODOS + 5)]
    run_progress.note("r1", _todo_write(*rows))

    todos = run_progress.snapshot("r1")["todos"]
    assert len(todos) == run_progress.MAX_TODOS
    assert all(len(row["content"]) == run_progress.TEXT_LIMIT for row in todos)


@pytest.mark.parametrize(
    "event",
    [
        {"type": "tool_start", "name": None, "input": None},
        {"type": "tool_start", "name": {"not": "a name"}, "input": []},
        {"type": "tool_start", "name": run_progress.TODO_TOOL, "input": ["no", "mapping"]},
        {"type": "tool_start", "name": run_progress.TODO_TOOL, "input": {"todos": "one string"}},
        {"type": "text", "content": [{"type": "text", "text": "blocks"}]},
        {"type": "text"},
        {"type": "tool_result", "name": "Read", "result": "..."},
        {"type": "result", "cost_usd": 0.1, "num_turns": 2},
        {"type": "done"},
        {},
        "not an event",
        None,
    ],
)
def test_raw_model_output_never_raises(event):
    run_progress.note("r1", event)

    digest = run_progress.snapshot("r1")
    assert digest is None or set(digest) == {"tool", "text", "todos"}


def test_checklist_rows_of_any_shape_become_plain_rows():
    run_progress.note(
        "r1",
        _todo_write(
            "a bare string",
            None,
            {"content": "", "activeForm": "Plotting", "status": 7},
            {"content": "   "},
            {"content": 12, "status": "completed"},
        ),
    )

    assert run_progress.snapshot("r1")["todos"] == [
        {"content": "a bare string", "status": "pending"},
        {"content": "Plotting", "status": "pending"},
        {"content": "12", "status": "completed"},
    ]


def test_a_snapshot_is_a_copy():
    run_progress.note("r1", _todo_write({"content": "Read", "status": "pending"}))
    first = run_progress.snapshot("r1")
    first["todos"].append({"content": "mine", "status": "pending"})
    first["text"] = "mine"

    assert run_progress.snapshot("r1") == {
        "tool": run_progress.TODO_TOOL,
        "text": "",
        "todos": [{"content": "Read", "status": "pending"}],
    }


def test_pop_forgets_the_run_and_may_be_repeated():
    run_progress.note("r1", {"type": "text", "content": "hello"})
    run_progress.pop("r1")
    run_progress.pop("r1")

    assert run_progress.snapshot("r1") is None


# ---------------------------------------------------------------------------
# the event queue feeds it, the status body carries it
# ---------------------------------------------------------------------------


@pytest.fixture
def _run(monkeypatch):
    """One pending run in the worker's memory; yields its id."""
    monkeypatch.setattr(dispatch_api, "_runs", {})
    run_id = "run-progress-1"
    dispatch_api._runs[run_id] = {
        "status": "pending",
        "created_at": time.time(),
        "prompt": "why",
        "session_id": None,
        "owner": None,
    }
    return run_id


def test_every_queued_event_reaches_the_digest(_run):
    queue = dispatch_api._RunEventQueue(_run)

    queue.put_nowait({"type": "text", "content": "Looking it up."})
    queue.put_nowait({"type": "tool_start", "name": "Read", "input": {}})

    assert run_progress.snapshot(_run) == {"tool": "Read", "text": "Looking it up.", "todos": []}
    assert queue.qsize() == 2  # the stream's reader still gets every event


@pytest.mark.asyncio
async def test_a_pending_status_body_carries_progress_with_the_one_step_count(_run):
    queue = dispatch_api._RunEventQueue(_run)
    queue.put_nowait({"type": "tool_start", "name": "Read", "input": {}})
    run_stats.increment_tool_calls(_run)
    run_stats.increment_tool_calls(_run)

    body = await dispatch_api.get_dispatch_result(_run)

    assert body["status"] == "pending"
    assert body["progress"] == {"steps": 2, "tool": "Read", "text": "", "todos": []}
    assert "progress" not in dispatch_api._runs[_run]  # never part of the run's record


@pytest.mark.asyncio
async def test_a_pending_run_that_has_done_nothing_yet_states_no_progress(_run):
    body = await dispatch_api.get_dispatch_result(_run)

    assert "progress" not in body
