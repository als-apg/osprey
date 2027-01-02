"""Logging a view of a plotting tool into the logbook, on a deployed demo stack.

The operator presses "Log this view" on a Waveform tab: the logbook panel opens a
draft with a picture, a tool record and a text that states what was drawn. A demo
screen joins it with "Add to open draft", and the sent entry shows a card for each,
is found by the tool's channel and serves the record as it was drawn.

A paused view is logged with its frozen data and their time. An empty view and a
disconnected channel are logged too and say so. A ninth record is refused with a
sentence. Exactly the tools the payload's ``tool-records.json`` lists have the log
actions, and a login without the logbook panel has none of them.

The stack, the operator and the scripted agent are this directory's shared
fixtures (``conftest.py``). The module runs off the hosted CI lanes
(``E2E_OFF_CI`` in ``scripts/repo_checks.py``), under ``-p no_skips``.

CONTAINER SAFETY: see ``conftest.py``. The last test redeploys the lane's own
project with ``osprey build`` and ``osprey up``; nothing here removes a container.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import jsonschema
import pytest
import yaml

from osprey.interfaces.common_middleware import FORM_UPLOAD_HEADER
from tests.e2e.browser.conftest import CANOPY, DemoStack, Operator, scripted_agent, sign_in
from tests.e2e.browser.test_screen_log import (
    ADD,
    ARIEL_FRAME,
    CANOPY_FRAME,
    LOG_TIMEOUT_MS,
    SCHEMA,
    SECOND,
    _ariel,
    _draft_holds,
    _filtered,
    _open_log_menu,
    _open_window,
    _press,
    _record_text,
    _same_screen,
    _searched,
    _send,
    _show,
)

pytestmark = [
    pytest.mark.browser,
    pytest.mark.slow,
    pytest.mark.model_free,
    pytest.mark.harness_benchmark,
]

_REPO = Path(__file__).resolve().parents[3]
#: A valid record of a Waveform view, one of the schema's examples.
EXAMPLE = _REPO / "tests/services/ariel_search/fixtures/tool-records/waveform.json"

#: The viewer's tools, by the id its config and the payload's manifest name them.
TOOLS = ("correlation", "trace", "waveform")
WAVEFORM = "waveform"
#: 500 elements in A, a new shot about every second.
SEPTUM = "SR:MAG:SEPTUM:01:CURRENT:WAVEFORM"
ELEMENTS = 500
#: No channel of the demo.
UNSERVED = "SR:NO:SUCH:WAVEFORM"

LOG_VIEW = "Log this view"
#: The most records one entry holds.
MAX_RECORDS = 8

#: OSPREY's bar above the SCREENS panel, which holds the open tool's controls.
TILE_BAR = f'#dock-root .tile-tab[data-panel-key="{CANOPY}"]'
#: The menu of that bar, once open, and one row of it.
MENU, MENU_ROW = ".rail-context-menu", ".rail-context-item"


# --------------------------------------------------------------------------- #
# The operator at a tool
# --------------------------------------------------------------------------- #


def _show_tool(operator: Operator, tool: str, query: str | None = None) -> str:
    """Open *tool* in the operator's window by the agent; return its tab's key."""
    from playwright.sync_api import expect

    # The logbook may have opened over the screens, and the agent opens a tool
    # only in a window that shows them.
    _show_panel(operator)
    args = {"tool": tool} if query is None else {"tool": tool, "query": query}
    call = {
        "name": f"mcp__{CANOPY}__set_workspace",
        # A window that just opened may still be drawing its first screen.
        "input": {"commands": [{"cmd": "open_tool", "args": args}], "wait_s": 10},
    }
    with scripted_agent(operator.stack, [call]) as run:
        events = operator.chat("Open the tool.")
    assert [e for e in events if e.get("type") == "permission_request"] == []
    (answer,) = run.calls[0].objects()
    assert answer["batch"]["status"] == "done", answer
    key = answer["state"]["active"]
    assert key and key.startswith(f"@{tool}"), answer
    expect(operator.canopy.locator(f'iframe[data-tab-key="{key}"]')).to_be_visible()
    return key


def _show_panel(operator: Operator) -> None:
    """Bring the SCREENS panel into view, over which the logbook may have opened."""
    from playwright.sync_api import expect

    frame = operator.page.locator(CANOPY_FRAME)
    if not frame.is_visible():
        operator.page.click(f'.panel-rail-button[data-panel-id="{CANOPY}"]')
    expect(frame).to_be_visible()


def _tool_page(operator: Operator, key: str) -> Any:
    """The page of the tool in the tab *key*."""
    return operator.canopy.frame_locator(f'iframe[data-tab-key="{key}"]')


def _drawn(operator: Operator, key: str) -> None:
    """Wait until the Waveform tab *key* draws data."""
    from playwright.sync_api import expect

    page = _tool_page(operator, key)
    expect(page.get_by_test_id("waveform-chart")).to_be_visible(timeout=60_000)
    # Shown in place of the data while there is none.
    expect(page.get_by_test_id("waveform-canvas-message")).to_have_count(0, timeout=60_000)


def _control(operator: Operator, label: str) -> Any:
    """The button *label* of the open tool, in OSPREY's bar above the panel."""
    bar = operator.page.locator(TILE_BAR)
    return bar.locator(".contrib-btn:visible").filter(has_text=re.compile(f"^{label}$"))


def _menu(operator: Operator) -> dict[str, bool]:
    """The rows of the panel's menu, which holds the tool's own actions, and whether each is on.

    An open menu keeps the rows it was opened with, so this opens and closes it.
    """
    from playwright.sync_api import expect

    operator.page.locator(f"{TILE_BAR} .tile-tab-more").click()
    menu = operator.page.locator(MENU)
    expect(menu).to_be_visible()
    rows = menu.locator(MENU_ROW).evaluate_all(
        "(rows) => rows.map((row) => [row.querySelector('.rail-context-label').textContent,"
        " row.getAttribute('aria-checked')])"
    )
    operator.page.keyboard.press("Escape")
    expect(menu).to_have_count(0)
    return {label: checked == "true" for label, checked in rows}


def _pause(operator: Operator, *, on: bool) -> None:
    """Press Pause in the panel's menu and wait until the menu has it *on*."""
    assert _menu(operator)["Pause"] is not on
    operator.page.locator(f"{TILE_BAR} .tile-tab-more").click()
    operator.page.locator(f"{MENU} {MENU_ROW}").filter(has_text="Pause").click()
    _wait(lambda: _menu(operator)["Pause"] is on, f"Pause is not {'on' if on else 'off'}")


def _wait(done: Callable[[], bool], otherwise: str, timeout_s: float = 60) -> None:
    deadline = time.monotonic() + timeout_s
    while not done():
        assert time.monotonic() < deadline, otherwise
        time.sleep(0.3)


def _log_view(operator: Operator, label: str = LOG_VIEW) -> str:
    """Press *label* above the open tool; return the id of the draft the host answers with."""
    from playwright.sync_api import expect

    _show_panel(operator)
    button = _control(operator, label)
    # "Add to open draft" appears once the logbook has named the open draft.
    expect(button).to_be_enabled(timeout=30_000)
    with operator.page.expect_response(
        lambda r: r.url.endswith("/panel/canopy/screen-log") and r.request.method == "POST",
        timeout=LOG_TIMEOUT_MS,
    ) as sent:
        button.click()
    assert sent.value.ok, sent.value.text()
    post = sent.value.json()["post"]
    assert (post["type"], post["panel"]) == ("osprey:navigate", "ariel"), post
    return post["url"].partition("#create?draft=")[2]


# --------------------------------------------------------------------------- #
# Drafts, records and cards
# --------------------------------------------------------------------------- #


def _text_of(ariel: Any) -> tuple[str, list[str]]:
    """The subject and the lines of the details in the open draft."""
    details = ariel.locator("#entry-details").input_value()
    return ariel.locator("#entry-subject").input_value(), details.splitlines()


def _shows_a_picture(ariel: Any) -> None:
    """Assert that the open draft has one picture, which the browser can draw."""
    picture = ariel.locator("#file-preview .card img")
    assert picture.evaluate("(img) => img.decode().then(() => img.naturalWidth)") > 0


def _line(lines: list[str], name: str) -> str:
    """The text of the one line *name* in a draft's details."""
    found = [line.partition(": ")[2] for line in lines if line.startswith(f"{name}: ")]
    assert len(found) == 1, (name, lines)
    return found[0]


def _stated(stack: DemoStack, at: str) -> str:
    """The time *at* of a record as a draft states it: to the second, in the facility's zone."""
    config = yaml.safe_load((stack.repo / "build" / "config.yml").read_text(encoding="utf-8"))
    zone = ZoneInfo(config["system"]["timezone"])
    return datetime.fromisoformat(at).astimezone(zone).strftime("%Y-%m-%d %H:%M:%S %Z")


def _tool_record(operator: Operator, entry: str, n: int = 1) -> dict[str, Any]:
    """The valid tool record *n* of *entry*."""
    record = json.loads(_record_text(operator, entry, n))
    jsonschema.Draft202012Validator(SCHEMA).validate(record)
    assert record["kind"] == "tool"
    return record


def _curve(record: dict[str, Any], channel: str) -> dict[str, Any]:
    curves = [c for c in record["curves"] if c["channel"] == channel]
    assert len(curves) == 1, [c["id"] for c in record["curves"]]
    return curves[0]


def _values(record: dict[str, Any], channel: str) -> list[float]:
    """What *record* keeps of the drawn values of *channel*."""
    return record["columns"][_curve(record, channel)["data"]["y"]]


def _cards(ariel: Any, count: int) -> list[Any]:
    """The *count* record cards of the entry the logbook shows."""
    from playwright.sync_api import expect

    cards = ariel.locator("[data-screen-record]")
    expect(cards).to_have_count(count, timeout=30_000)
    return [cards.nth(i) for i in range(count)]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_a_tool_view_and_a_screen_go_into_one_entry(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_window(operator)
    # Fewer points than the channel has, so that the counts differ.
    key = _show_tool(operator, WAVEFORM, f"pv={SEPTUM}&dec=256")
    _drawn(operator, key)
    expect(_control(operator, LOG_VIEW)).to_be_visible()
    expect(_control(operator, ADD), "no draft is open").to_have_count(0)
    draft = _log_view(operator)
    ariel = _draft_holds(operator, draft, 1)
    _shows_a_picture(ariel)
    subject, details = _text_of(ariel)

    mounted = _show(operator, SECOND)
    assert _open_log_menu(operator, SECOND) == draft
    assert _press(operator, ADD) == draft
    ariel = _draft_holds(operator, draft, 2)
    assert _text_of(ariel) == (subject, details), "a draft keeps its text"

    entry = _send(operator, ariel)
    tool_card, screen_card = _cards(ariel, 2)
    record = _tool_record(operator, entry, 1)
    _same_screen(json.loads(_record_text(operator, entry, 2)), mounted)

    curve = _curve(record, SEPTUM)
    counts = curve["counts"]
    assert record["mode"] == "live"
    assert counts["source"] == ELEMENTS
    assert 0 < counts["kept"] <= counts["drawn"] < ELEMENTS
    assert len(_values(record, SEPTUM)) == counts["kept"]
    drawn = f"{ELEMENTS} points at the source, {counts['drawn']} drawn"
    at = _stated(operator.stack, curve["time"]["at"])
    assert subject == f"Waveform: {SEPTUM}"
    assert details == [
        "Tool: Waveform",
        f"Control target: {record['target']['label']}",
        f"Data: {at}",
        f"Logged: {_stated(operator.stack, record['capturedAt'])}",
        f"Signal: {SEPTUM}, {drawn}, {counts['kept']} kept in the record",
        "Settings: X axis: element",
    ]

    expect(tool_card.locator("[data-record-title]")).to_have_text("Waveform")
    expect(tool_card.locator("[data-record-target]")).to_have_text(record["target"]["label"])
    row = tool_card.locator("[data-record-signals] tbody tr")
    expect(row).to_have_count(1)
    expect(row.locator("[data-signal-name]")).to_have_text(SEPTUM)
    assert row.locator("td").all_inner_texts()[2:] == [
        str(counts[name]) for name in ("source", "drawn", "kept")
    ]
    expect(tool_card.locator("[data-record-writes]")).to_have_count(0)
    expect(screen_card.locator("[data-record-title]")).to_have_text(mounted["screen"]["title"])

    assert entry in _filtered(operator, SEPTUM)
    assert entry in _searched(operator, SEPTUM)
    # The same two ways in the panel.
    frame = operator.page.query_selector(ARIEL_FRAME).content_frame()
    listed = ariel.locator(f'#ariel-list [data-entry-id="{entry}"]')
    by_filter = "f=" + quote(json.dumps({"channel": [SEPTUM]}, separators=(",", ":")))
    for state in (by_filter, f"q={quote(SEPTUM)}&mode=keyword"):
        frame.evaluate("(hash) => { location.hash = hash; }", state)
        expect(listed).to_be_visible(timeout=30_000)


def test_a_paused_view_keeps_its_data_and_their_time(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_window(operator)
    key = _show_tool(operator, WAVEFORM, f"pv={SEPTUM}")
    _drawn(operator, key)
    _pause(operator, on=True)
    # The channel has a new shot about every second.
    time.sleep(3)
    draft = _log_view(operator)
    _, details = _text_of(_draft_holds(operator, draft, 1))
    assert _log_view(operator, ADD) == draft
    _draft_holds(operator, draft, 2)
    _show_panel(operator)
    _pause(operator, on=False)
    time.sleep(3)
    assert _log_view(operator, ADD) == draft
    ariel = _draft_holds(operator, draft, 3)

    entry = _send(operator, ariel)
    cards = _cards(ariel, 3)
    paused, again, live = (_tool_record(operator, entry, n) for n in (1, 2, 3))
    assert [r["mode"] for r in (paused, again, live)] == ["paused", "paused", "live"]
    frozen = _curve(paused, SEPTUM)["time"]["at"]
    assert _curve(again, SEPTUM)["time"]["at"] == frozen
    assert _values(again, SEPTUM) == _values(paused, SEPTUM)
    assert _curve(live, SEPTUM)["time"]["at"] > paused["capturedAt"] > frozen
    assert _values(live, SEPTUM) != _values(paused, SEPTUM)

    data, logged = (_stated(operator.stack, at) for at in (frozen, paused["capturedAt"]))
    assert data != logged
    assert (_line(details, "Data"), _line(details, "Logged")) == (data, logged)
    # Both paused cards state the time of the data, the live one its own.
    times = [card.locator("[data-record-data]").inner_text() for card in cards]
    assert times[0] == times[1] != times[2]
    expect(cards[0].locator("[data-record-captured]")).not_to_have_text(times[0])


def test_an_empty_view_is_logged_and_says_so(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_window(operator)
    key = _show_tool(operator, WAVEFORM)
    message = _tool_page(operator, key).get_by_test_id("waveform-canvas-message")
    expect(message).to_be_visible(timeout=60_000)
    draft = _log_view(operator)
    ariel = _draft_holds(operator, draft, 1)
    subject, details = _text_of(ariel)

    entry = _send(operator, ariel)
    (card,) = _cards(ariel, 1)
    record = _tool_record(operator, entry)
    assert (record["curves"], record["channels"]) == ([], [])
    assert subject == "Waveform: no signals"
    assert _line(details, "Data") == "none drawn"
    assert [line for line in details if line.startswith("Signal")] == []
    expect(card.locator("[data-record-data]")).to_have_text("none drawn")
    expect(card.locator("[data-record-signals]")).to_have_text("No signals recorded")


def test_a_disconnected_channel_is_logged_and_says_so(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_window(operator)
    key = _show_tool(operator, WAVEFORM, f"pv={SEPTUM}&pv={UNSERVED}")
    _drawn(operator, key)
    # Before the channel's state is reported, the record could not state it.
    row = _tool_page(operator, key).locator(f'[data-row-id="live:{UNSERVED}"]')
    expect(row.get_by_role("img", name="Status: disconnected")).to_be_visible(timeout=30_000)
    draft = _log_view(operator)
    ariel = _draft_holds(operator, draft, 1)
    subject, details = _text_of(ariel)

    entry = _send(operator, ariel)
    (card,) = _cards(ariel, 1)
    record = _tool_record(operator, entry)
    connected = {c["name"]: c["connected"] for c in record["channels"]}
    assert connected == {SEPTUM: True, UNSERVED: False}
    assert _curve(record, UNSERVED)["time"] is None
    assert subject == f"Waveform: {SEPTUM}, {UNSERVED}"
    assert [line for line in details if line.startswith("Signal")] == [
        f"Signal: {SEPTUM}",
        f"Signal: {UNSERVED}, disconnected, no data drawn",
    ]
    served, unserved = card.locator("[data-record-signals] tbody tr").all()
    expect(served.locator("[data-signal-note]")).to_have_count(0)
    expect(unserved.locator("[data-signal-note]")).to_have_text("Disconnected")
    expect(unserved.locator("td").nth(1)).to_have_text("no data drawn")
    assert entry in _filtered(operator, UNSERVED)


def test_a_ninth_record_is_refused(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_window(operator)
    key = _show_tool(operator, WAVEFORM, f"pv={SEPTUM}")
    _drawn(operator, key)
    draft = _full_draft(operator)
    # The page asks for the open draft when its window gets the focus.
    operator.canopy.evaluate("() => window.dispatchEvent(new Event('focus'))")
    button = _control(operator, ADD)
    expect(button).to_be_enabled(timeout=30_000)
    with operator.page.expect_response(
        lambda r: r.url.endswith("/panel/canopy/screen-log") and r.request.method == "POST",
        timeout=LOG_TIMEOUT_MS,
    ) as sent:
        button.click()
    assert sent.value.status == 409, sent.value.text()
    said = f"{ADD} failed: an entry holds 1 to 8 screen and tool records, not 9"
    expect(operator.canopy.get_by_role("status").filter(has_text=said)).to_be_visible()
    expect(operator.page.locator(CANOPY_FRAME)).to_be_visible()

    held = _ariel(operator, f"drafts/{draft}")["attachment_paths"]
    assert len(held) == MAX_RECORDS, held


def _full_draft(operator: Operator) -> str:
    """A new draft of the operator's with as many records as one entry holds."""
    from playwright.sync_api import FormData

    form = FormData().set("subject", "Eight views")
    for n in range(MAX_RECORDS):
        file = {"name": f"{n}.json", "mimeType": "application/json", "buffer": EXAMPLE.read_bytes()}
        form.append("records", file)
    made = _ariel(
        operator,
        "drafts/screen",
        method="POST",
        multipart=form,
        # What the logbook's page sends with a form.
        headers={"Origin": operator.stack.origin, FORM_UPLOAD_HEADER: "1"},
    )
    return made["draft_id"]


@pytest.mark.parametrize("tool", TOOLS)
def test_exactly_the_listed_tools_have_the_log_actions(operator: Operator, tool: str) -> None:
    """The payload's manifest decides, and the relay of the tools' own log is unset."""
    from playwright.sync_api import expect

    payload = operator.stack.repo / "build" / "canopy_payload"
    listed = json.loads((payload / "trace" / "tool-records.json").read_text(encoding="utf-8"))
    assert listed and set(listed) <= set(TOOLS), listed
    answer = operator.context.request.get(f"{operator.stack.terminal}/panel/canopy/config.json")
    assert answer.ok, answer.text()
    config = answer.json()
    assert config["screenLog"] == {"path": "screen-log"}
    assert config[tool].get("records") == listed.get(tool)

    _open_window(operator)
    _show_tool(operator, tool)
    # The tool's own actions are there once its page has loaded.
    _wait(lambda: "Export CSV" in _menu(operator), f"{tool} has no actions")
    assert [label for label in _menu(operator) if "E-Log" in label] == []
    expect(_control(operator, "Save view")).to_be_visible()
    expect(_control(operator, LOG_VIEW)).to_have_count(1 if tool in listed else 0)


def _alone(operator: Operator, terminal: str) -> Any:
    """Waveform in a page of its own on *terminal*, where the viewer draws the header."""
    from playwright.sync_api import expect

    page = operator.context.new_page()
    page.goto(  # page-ready: the viewer is CANOPY's page, not one OSPREY dresses
        f"{terminal}/panel/canopy/embed/@{WAVEFORM}", wait_until="load"
    )
    expect(page.get_by_role("button", name="Save view", exact=True)).to_be_visible(timeout=60_000)
    return page


# Last, because it deploys the stack again.
def test_a_login_without_the_logbook_has_no_log_action(
    no_logbook_terminal: str, operator: Operator
) -> None:
    from playwright.sync_api import expect

    sign_in(operator.context.new_page(), no_logbook_terminal)
    url = f"{no_logbook_terminal}/panel/canopy/config.json"
    request = operator.context.request
    _wait(lambda: request.get(url).ok, f"{url} is not served", timeout_s=120)
    config = request.get(url).json()
    assert "screenLog" not in config
    # The tool itself keeps records; only the login lacks the log.
    assert "records" in config[WAVEFORM]

    # The menu with the log actions, which the operator's own terminal has.
    name = "Log"
    own = _alone(operator, operator.stack.terminal)
    expect(own.get_by_role("button", name=name, exact=True)).to_be_visible()
    other = _alone(operator, no_logbook_terminal)
    expect(other.get_by_role("button", name=name, exact=True)).to_have_count(0)
