"""The agent at a view of a plotting tool, on a deployed demo stack.

The operator's agent, scripted, works with the Waveform tab the operator has open
the way it is told to. It logs a paused view: the draft holds the picture and the
record of that tab, with the frozen data. It adds another view to the draft the
operator has open. It reads a logged view from its entry in parts and opens it
again, live and with the recorded data, by the ``source`` the entry gave.

At a recorded view the agent sends the tab's own query back with a live curve and
without the subtraction, and both are still there after a reload. A record that
does not exist and one whose settings the tool cannot read are rejected with the
reason.

Every read of the window and every opened record is a row in the operator's list of
agent activity. Only the draft asks the operator; no call to CANOPY does.

The stack, the operator and the scripted agent are this directory's shared
fixtures (``conftest.py``). The module runs off the hosted CI lanes
(``E2E_OFF_CI`` in ``scripts/repo_checks.py``), under ``-p no_skips``.

CONTAINER SAFETY: see ``conftest.py``; nothing here starts or removes a container.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.browser.conftest import (
    CANOPY,
    RECORD_TOOL,
    Operator,
    container_file,
    scripted_agent,
)
from tests.e2e.browser.test_screen_log import ADD, _ariel, _draft_holds, _open_window, _send
from tests.e2e.browser.test_screen_restore import _ALLOWING_CHAT_JS, _entry_of
from tests.e2e.browser.test_tool_log import (
    ELEMENTS,
    SEPTUM,
    WAVEFORM,
    _cards,
    _curve,
    _drawn,
    _log_view,
    _pause,
    _show_panel,
    _show_tool,
    _text_of,
    _tool_record,
)
from tests.e2e.browser.test_tool_reopen import (
    ROLLING,
    SNAPSHOT,
    UNREADABLE,
    _bar,
    _exported,
    _kept,
    _landing_a,
    _live_drawn,
    _logged,
    _measured,
    _points,
    _reload,
    _same,
    _shown_name,
    _subtracting_view,
    _subtracts,
)

pytestmark = [
    pytest.mark.browser,
    pytest.mark.slow,
    pytest.mark.model_free,
    pytest.mark.harness_benchmark,
]

GET_WORKSPACE = f"mcp__{CANOPY}__get_workspace"
SET_WORKSPACE = f"mcp__{CANOPY}__set_workspace"
ENTRY_RECORD = "mcp__ariel__entry_screen_record"
ENTRY_CREATE = "mcp__ariel__entry_create"

#: How long the operator's view is paused before the agent looks at it.
PAUSE_S = 3
#: Fewer numbers than a column has, so that it comes in more than one page.
PAGE_ITEMS = 200

#: The fewest points a curve can be asked for, which is less than the channel has.
FEWER = 256

#: The page with the list of agent activity.
ACTIVITY_PAGE = "/static/session.html"
#: What its rows on the SCREENS panel begin with.
READ, SENT = "agent read Screens", "agent sent Screens"


# --------------------------------------------------------------------------- #
# The agent
# --------------------------------------------------------------------------- #


def _call(operator: Operator, name: str, **arguments: Any) -> dict[str, Any]:
    """What *name* answers the agent, in a turn that does not ask the operator."""
    with scripted_agent(operator.stack, [{"name": name, "input": arguments}]) as run:
        events = operator.chat("Work with the open tool.")
    assert [e for e in events if e.get("type") == "permission_request"] == []
    (call,) = run.calls
    assert call.objects(), call.texts
    return call.objects()[0]


def _draft_by_agent(operator: Operator, **arguments: Any) -> str:
    """Let the agent make or extend a draft, which the operator allows; return its id."""
    call = {"name": ENTRY_CREATE, "input": arguments}
    with scripted_agent(operator.stack, [call]) as run:
        turn = operator.driver.evaluate(
            _ALLOWING_CHAT_JS, {"prompt": "Log the open tool.", "chat_id": str(uuid.uuid4())}
        )
    assert turn == {"error": None, "asked": [ENTRY_CREATE]}
    (answer,) = run.calls[0].objects()
    return json.loads(answer["result"])["draft_id"]


def _read_window(operator: Operator, mode: str) -> dict[str, Any]:
    """The agent's read of the open Waveform view, which is in *mode*."""
    read = _call(operator, RECORD_TOOL)
    assert read["available"] is True, read
    assert read["header"]["tool"]["id"] == WAVEFORM
    assert read["header"]["mode"] == mode
    return read


def _captured(operator: Operator, read: dict[str, Any]) -> tuple[bytes, bytes]:
    """The record and the picture the agent was given with *read*."""
    capture = read["capture"]
    record, picture = (
        container_file(operator.stack, capture[name]) for name in ("record_path", "image_path")
    )
    return record, picture


def _files(operator: Operator, draft: str, suffix: str) -> list[bytes]:
    """The contents of the files of *draft* that end in *suffix*, in its order."""
    paths = _ariel(operator, f"drafts/{draft}")["attachment_paths"]
    return [container_file(operator.stack, p) for p in paths if Path(p).suffix == suffix]


def _read_entry(operator: Operator, entry: str) -> tuple[str, dict[str, Any]]:
    """Record 1 of *entry* as the agent reads it, part by part, and its ``source``."""
    first = _call(operator, ENTRY_RECORD, entry_id=entry)
    record = first["header"]
    record["channels"] = _paged(operator, entry, part="channels")
    record["curves"] = _paged(operator, entry, part="curves")
    ids = sorted({column for curve in record["curves"] for column in curve["data"].values()})
    record["columns"] = {
        column: _paged(operator, entry, part="column", column=column, limit=PAGE_ITEMS)
        for column in ids
    }
    return first["source"], record


def _paged(operator: Operator, entry: str, **page: Any) -> list[Any]:
    """Every item of one part of record 1 of *entry*, following each ``next``."""
    items: list[Any] = []
    limit = {"limit": page["limit"]} if "limit" in page else {}
    while page:
        reply = _call(operator, ENTRY_RECORD, entry_id=entry, record=1, **{**limit, **page})
        items += reply["items"]
        page = reply.get("next", {})
    assert len(items) == reply["total"]
    return items


def _command(operator: Operator, cmd: str, **args: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """The result of one command to the operator's window, and the state after it."""
    # A tool has 10 s to open a record.
    reply = _call(operator, SET_WORKSPACE, commands=[{"cmd": cmd, "args": args}], wait_s=10)
    assert reply["batch"]["status"] == "done", reply
    (result,) = reply["batch"]["results"]
    return result, reply["state"]


def _logged_by_agent(
    operator: Operator, tool: str, subject: str, details: str
) -> tuple[str, dict[str, Any]]:
    """Let the agent log the view of *tool* on view; return the entry's id and its record.

    Draft and entry hold the very record and picture the agent was given.
    """
    read = _call(operator, RECORD_TOOL)
    assert read["available"] is True, read
    assert read["header"]["tool"]["id"] == tool
    text, picture = _captured(operator, read)
    paths = [read["capture"][name] for name in ("record_path", "image_path")]
    draft = _draft_by_agent(operator, subject=subject, details=details, file_paths=paths)
    ariel = _draft_holds(operator, draft, 1)
    assert _files(operator, draft, ".json") == [text]
    assert _files(operator, draft, ".png") == [picture]
    entry = _send(operator, ariel)
    record = _tool_record(operator, entry)
    assert record == json.loads(text)
    return entry, record


def _open_record(operator: Operator, tool: str, source: str, show: str) -> str:
    """Let the agent open the record *source* of *tool*; return the key of its tab, on view."""
    result, state = _command(operator, "open_tool", tool=tool, record=source, show=show)
    assert result["status"] == "applied", result
    assert state["active"] == result["key"]
    assert state["instances"][result["key"]]["record"] == {"source": source, "show": show}
    return result["key"]


def _open_waveform(operator: Operator, source: str, show: str) -> str:
    """Open a Waveform record as :func:`_open_record` does, and wait until its tab draws it."""
    key = _open_record(operator, WAVEFORM, source, show)
    _drawn(operator, key)
    return key


def _tab(operator: Operator, key: str) -> dict[str, Any]:
    """The tab *key* as the agent finds it in the operator's window."""
    return _call(operator, GET_WORKSPACE)["state"]["instances"][key]


# --------------------------------------------------------------------------- #
# The list of agent activity
# --------------------------------------------------------------------------- #


def _newest(operator: Operator) -> float:
    """The time of the newest row."""
    return max((row["ts"] for row in operator.activity()), default=0)


def _rows_since(operator: Operator, before: float) -> list[tuple[str, str]]:
    """The rows on SCREENS newer than *before* as the operator reads them, oldest first."""
    from playwright.sync_api import expect

    from tests.interfaces._browser import wait_for_page_ready

    count = sum(row["ts"] > before for row in operator.activity())
    page = operator.context.new_page()
    page.goto(f"{operator.stack.terminal}{ACTIVITY_PAGE}", wait_until="load")
    wait_for_page_ready(page)
    # Without a row of its own the strip is there for the keyboard only.
    page.locator("#activity-strip").press("Enter")
    rows = page.locator(".activity-history-popover .activity-history-row")
    expect(rows.first).to_be_visible(timeout=30_000)
    shown = rows.evaluate_all(
        "(rows) => rows.map((row) => ['verb', 'subject'].map("
        "(part) => row.querySelector(`.activity-history-${part}`)?.textContent ?? ''))"
    )
    page.close()
    return [(verb, said) for verb, said in reversed(shown[:count]) if verb in (READ, SENT)]


def _read_row(read: dict[str, Any]) -> tuple[str, str]:
    header = read["header"]
    name = f"{header['tool']['title']} ({WAVEFORM})"
    return READ, f"{name}, recorded data" if header["mode"] == "recorded" else name


def _opened_row(entry: str, show: str) -> tuple[str, str]:
    return SENT, f"open tool waveform from record 1 of entry {entry} with {show} data (done)"


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_the_agent_logs_the_view_the_operator_paused(operator: Operator) -> None:
    _open_window(operator)
    key = _show_tool(operator, WAVEFORM, f"pv={SEPTUM}")
    _drawn(operator, key)
    _pause(operator, on=True)
    # The channel has a new shot about every second.
    time.sleep(PAUSE_S)
    frozen = _exported(operator)[SEPTUM]
    before = _newest(operator)

    read = _read_window(operator, "paused")
    record, picture = _captured(operator, read)
    draft = _draft_by_agent(
        operator,
        subject="The septum current",
        details="One shot of the septum",
        file_paths=[read["capture"]["record_path"], read["capture"]["image_path"]],
    )
    ariel = _draft_holds(operator, draft, 1)
    assert _text_of(ariel) == ("The septum current", ["One shot of the septum"])
    assert _files(operator, draft, ".json") == [record]
    assert _files(operator, draft, ".png") == [picture]
    assert _rows_since(operator, before) == [_read_row(read)]

    # The operator logs the same tab, which is still paused, into that draft.
    _show_panel(operator)
    # The page asks for the open draft when its window gets the focus.
    operator.canopy.evaluate("() => window.dispatchEvent(new Event('focus'))")
    assert _log_view(operator, ADD) == draft
    entry = _send(operator, _draft_holds(operator, draft, 2))
    agents, operators = (_tool_record(operator, entry, n) for n in (1, 2))
    assert agents == json.loads(record)
    at = [datetime.fromisoformat(r["capturedAt"]) for r in (agents, operators)]
    assert at[0] < at[1]
    assert agents | {"capturedAt": operators["capturedAt"]} == operators
    curve = _curve(agents, SEPTUM)
    _same(_points(agents, curve), frozen)
    waited = at[0] - datetime.fromisoformat(curve["time"]["at"])
    assert waited.total_seconds() >= PAUSE_S


def test_the_agent_adds_a_view_to_the_operators_draft(operator: Operator) -> None:
    _open_window(operator)
    _drawn(operator, _show_tool(operator, WAVEFORM, f"pv={SEPTUM}"))
    draft = _log_view(operator)
    text = _text_of(_draft_holds(operator, draft, 1))
    # Fewer points than the channel has, so that the two views differ.
    _drawn(operator, _show_tool(operator, WAVEFORM, f"pv={SEPTUM}&dec={FEWER}"))

    read = _read_window(operator, "live")
    record, picture = _captured(operator, read)
    paths = [read["capture"]["record_path"], read["capture"]["image_path"]]
    assert _draft_by_agent(operator, add_to_open_draft=True, file_paths=paths) == draft
    ariel = _draft_holds(operator, draft, 2)
    assert _text_of(ariel) == text, "a draft keeps its text"
    assert _files(operator, draft, ".json")[1] == record
    assert _files(operator, draft, ".png")[1] == picture

    entry = _send(operator, ariel)
    _cards(ariel, 2)
    first, second = (_tool_record(operator, entry, n) for n in (1, 2))
    assert second == json.loads(record)
    assert _curve(first, SEPTUM)["counts"]["drawn"] == ELEMENTS
    assert _curve(second, SEPTUM)["counts"]["drawn"] <= FEWER


def test_the_agent_opens_the_record_it_read(operator: Operator) -> None:
    _open_window(operator)
    entry = _logged(operator, [_subtracting_view(operator, SNAPSHOT)])
    stored = _tool_record(operator, entry)
    captured = _curve(stored, SEPTUM)
    source, record = _read_entry(operator, entry)
    assert source == f"1-{entry}"
    assert {name: record[name] for name in stored} == stored

    _show_panel(operator)
    before = _newest(operator)
    recorded = _open_waveform(operator, source, "recorded")
    ((name, drawn),) = _exported(operator).items()
    assert name == f"Δ {_shown_name(captured)}"
    _same(drawn, _points(stored, captured))
    read_recorded = _read_window(operator, "recorded")

    live = _open_waveform(operator, source, "live")
    assert live != recorded
    _live_drawn(operator, live)
    _subtracts(operator, live, on=True)
    read_live = _read_window(operator, "live")
    assert _rows_since(operator, before) == [
        _opened_row(entry, "recorded"),
        _read_row(read_recorded),
        _opened_row(entry, "live"),
        _read_row(read_live),
    ]


@pytest.mark.parametrize("reference", [ROLLING, SNAPSHOT])
def test_the_agent_changes_a_recorded_view(operator: Operator, reference: str) -> None:
    _open_window(operator)
    entry = _logged(operator, [_subtracting_view(operator, reference)])
    record = _tool_record(operator, entry)
    captured = _curve(record, SEPTUM)
    assert captured["reference"]["kind"] == reference
    name = _shown_name(captured)
    _show_panel(operator)
    key = _open_waveform(operator, f"1-{entry}", "recorded")
    _subtracts(operator, key, on=True)

    # The tab's query is its whole state, so the agent changes it and sends it back.
    reported = _tab(operator, key)["query"]
    settings = reported.split("&")
    assert "delta=1" in settings
    assert [s for s in settings if s.startswith("pv=")] == []
    changed = [f"pv={SEPTUM}", *("delta=0" if s == "delta=1" else s for s in settings)]
    result, _ = _command(operator, "set_query", key=key, query="&".join(changed))
    assert result["status"] == "applied", result
    assert result["previous_query"] == reported

    def holds() -> dict[int, float]:
        """The recorded curve as drawn, beside a live one and with nothing subtracted."""
        _live_drawn(operator, key)
        _subtracts(operator, key, on=False)
        drawn = _exported(operator)
        assert set(drawn) == {SEPTUM, name}
        assert len(drawn[SEPTUM]) == ELEMENTS
        _same(drawn[name], _measured(record, captured))
        tab = _tab(operator, key)
        assert tab["record"] == {"source": f"1-{entry}", "show": "recorded"}
        assert {f"pv={SEPTUM}", "delta=0"} <= set(tab["query"].split("&"))
        _read_window(operator, "recorded")
        return drawn[name]

    drawn = holds()
    _kept(operator, key, f"pv={SEPTUM}", "delta=0")
    _reload(operator, key)
    assert holds() == drawn


@pytest.mark.parametrize(
    ("reason", "said"),
    [
        ("not_found", "The record was not found."),
        ("settings_version", "The tool cannot read the version of its settings in this record."),
    ],
    ids=["not_found", "settings_version"],
)
def test_a_record_that_cannot_be_opened_is_rejected(
    operator: Operator, reason: str, said: str
) -> None:
    from playwright.sync_api import expect

    _open_window(operator)
    entry = "no-such-entry"
    if reason == "settings_version":
        record = _landing_a()
        record["tool"]["settingsVersion"] = UNREADABLE
        entry = _entry_of(operator, record)
    _show_panel(operator)
    before = _newest(operator)
    for show in ("recorded", "live"):
        result, _ = _command(operator, "open_tool", tool=WAVEFORM, record=f"1-{entry}", show=show)
        assert (result["status"], result["reason"]) == ("rejected", reason)
        # Its tab is there and tells the operator why it is empty.
        expect(_bar(operator)).to_contain_text(said)
    assert _rows_since(operator, before) == [
        _opened_row(entry, "recorded"),
        _opened_row(entry, "live"),
    ]
