"""Opening a logged Waveform view from its logbook entry, on a deployed demo stack.

A card in the logbook has two buttons for a tool's view. "Show recorded" draws the
captured curve from the record, also when a rolling mean or a snapshot was subtracted
from it. "Reopen live" brings back the settings and the snapshot on live curves. Both
views survive a reload, the recorded one with a live curve and a switch the operator
changed. A recorded view that is logged again names where each curve came from.

After a change of the control target the card and the live tab say that the target
differs. A view with recorded curves only stays as it is; one with a live curve reads
the new target, and logging it gives a record on two targets. A record whose settings
version the tool cannot read is refused with the reason, and a stored screen record
beside a tool record still restores its setpoints.

``fixtures/tool-record-landing-a.json`` is a view this lane logged: the record
route's answer plus one newline. Later releases must open it.

The stack, the operator and the scripted agent are this directory's shared
fixtures (``conftest.py``). The module runs off the hosted CI lanes
(``E2E_OFF_CI`` in ``scripts/repo_checks.py``), under ``-p no_skips``.

CONTAINER SAFETY: see ``conftest.py``. This module only runs commands inside the
operator's own web-terminal container, and every write goes to the demo stack's
simulated target.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

from osprey.interfaces.common_middleware import FORM_UPLOAD_HEADER
from tests.e2e.browser.conftest import CANOPY, DemoStack, Operator, scripted_agent
from tests.e2e.browser.test_screen_log import (
    ADD,
    ARIEL_FRAME,
    CANOPY_FRAME,
    LANDING_B,
    SCHEMA,
    _draft_holds,
    _open_window,
    _send,
)
from tests.e2e.browser.test_screen_restore import (
    _STORE_SCREEN,
    SIMULATED,
    SIMULATED_NAME,
    TUNER_1,
    TUNER_2,
    VOLTAGE_1,
    VOLTAGE_2,
    _card,
    _confirm,
    _entry_of,
    _in_container,
    _node,
    _open_restore,
    _open_writable,
    _raw,
    _rows,
    _screen_id,
    _set,
)
from tests.e2e.browser.test_tool_log import (
    ELEMENTS,
    LOG_VIEW,
    MENU,
    MENU_ROW,
    SEPTUM,
    TILE_BAR,
    WAVEFORM,
    _curve,
    _drawn,
    _line,
    _log_view,
    _show_panel,
    _show_tool,
    _text_of,
    _tool_page,
    _tool_record,
    _wait,
)

pytestmark = [
    pytest.mark.browser,
    pytest.mark.slow,
    pytest.mark.model_free,
    pytest.mark.harness_benchmark,
]

LANDING_A = Path(__file__).parent / "fixtures" / "tool-record-landing-a.json"

#: The button that brings the SCREENS panel to the front.
RAIL_BUTTON = f'.panel-rail-button[data-panel-id="{CANOPY}"]'

ROLLING, SNAPSHOT = "rolling", "snapshot"
#: The card's buttons, by what the opened view shows.
ACTIONS = {"recorded": "show", "live": "reopen"}

#: The demo's stand-in for the machine, the target these tests change to.
OTHER, OTHER_NAME = "standin", "Rehearsal"
#: The septum's trace is proportional to this setpoint, which is 3000 at start.
SETPOINT = "SR:MAG:SEPTUM:01:CURRENT:SP"
LOW = 1000
#: A settings version no tool has.
UNREADABLE = 99


# --------------------------------------------------------------------------- #
# The operator at a Waveform view
# --------------------------------------------------------------------------- #


def _subtracting_view(operator: Operator, reference: str, more: str = "") -> str:
    """Open the septum's trace with a *reference* subtracted from it; return the tab's key."""
    query = f"pv={SEPTUM}{more}"
    if reference == ROLLING:
        key = _show_tool(operator, WAVEFORM, f"{query}&roll=60&delta=1")
        _drawn(operator, key)
    else:
        key = _show_tool(operator, WAVEFORM, query)
        _drawn(operator, key)
        _choose(operator, "Snapshot → reference")
        _subtract(operator, key, on=True)
    # The difference is 0 until the next shot, a second later.
    _wait(lambda: _peak(_exported(operator)[f"Δ {SEPTUM}"]) > 0, "nothing but 0 is drawn")
    return key


def _choose(operator: Operator, label: str) -> None:
    """Press *label* in the menu of the open tool, and wait until the menu is gone."""
    from playwright.sync_api import expect

    operator.page.locator(f"{TILE_BAR} .tile-tab-more").click()
    menu = operator.page.locator(MENU)
    menu.locator(MENU_ROW).filter(has_text=label).click()
    expect(menu).to_have_count(0)


def _exported(operator: Operator) -> dict[str, dict[int, float]]:
    """What the chart draws: the values by element of each column of its CSV export."""
    with operator.page.expect_download() as download:
        _choose(operator, "Export CSV")
    text = download.value.path().read_text(encoding="utf-8")
    head, *rows = csv.reader(line for line in text.splitlines() if not line.startswith("#"))
    return {
        name: {int(row[0]): float(row[k]) for row in rows if row[k]}
        for k, name in enumerate(head)
        if k > 0
    }


def _peak(points: dict[int, float]) -> float:
    return max(map(abs, points.values()), default=0)


def _switch(operator: Operator, key: str) -> Any:
    """The "Subtract reference" field of the view in the tab *key*."""
    return _tool_page(operator, key).locator('.wb-outline [data-field="subtract-reference"]')


def _subtracts(operator: Operator, key: str, on: bool) -> None:
    """Assert that the view in the tab *key* has its subtraction *on* or off."""
    from playwright.sync_api import expect

    state = _switch(operator, key).get_by_role("switch")
    expect(state).to_have_attribute("aria-checked", str(on).lower(), timeout=30_000)


def _subtract(operator: Operator, key: str, *, on: bool) -> None:
    _subtracts(operator, key, not on)
    # Carbon's label covers the switch.
    _switch(operator, key).locator('label[for="subtract-reference"]').click()
    _subtracts(operator, key, on)


def _add_live(operator: Operator, key: str) -> None:
    """Add the live curve of the septum to the view in the tab *key*."""
    field = _tool_page(operator, key).locator('.wb-outline-add[data-section="live"] input')
    field.fill(SEPTUM)
    field.press("Enter")
    _live_drawn(operator, key)


def _live_drawn(operator: Operator, key: str) -> None:
    """Wait until the tab *key* draws the septum's live curve, subtracted or not."""
    from playwright.sync_api import expect

    row = _tool_page(operator, key).locator(f'.wb-outline-row[data-row-id="live:{SEPTUM}"]')
    expect(row).to_be_visible(timeout=60_000)

    def drawn() -> bool:
        columns = _exported(operator)
        return any(columns.get(name) for name in (SEPTUM, f"Δ {SEPTUM}"))

    _wait(drawn, "the live curve is not drawn")


def _logged(operator: Operator, keys: list[str]) -> str:
    """Log the views in the tabs *keys* into one entry, in this order; return its id."""
    for n, key in enumerate(keys, start=1):
        _turn_to(operator, key)
        draft = _log_view(operator, LOG_VIEW if n == 1 else ADD)
        ariel = _draft_holds(operator, draft, n)
    return _send(operator, ariel)


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #


def _tabs(operator: Operator) -> set[str]:
    """The keys of the open tool tabs."""
    frames = operator.canopy.locator("iframe[data-tab-key]")
    return set(frames.evaluate_all("(all) => all.map((frame) => frame.dataset.tabKey)"))


def _turn_to(operator: Operator, key: str) -> None:
    from playwright.sync_api import expect

    _show_panel(operator)
    frame = operator.canopy.locator(f'iframe[data-tab-key="{key}"]')
    if not frame.is_visible():
        operator.canopy.locator(f'[role="tab"][data-tab-key="{key}"]').click()
    expect(frame).to_be_visible()


def _entry_card(operator: Operator, entry: str, n: int = 1) -> Any:
    """The card of record *n*, once the logbook shows *entry*.

    A logbook that just came to the front again may put its earlier entry back.
    """

    ariel = operator.page.frame_locator(ARIEL_FRAME)

    def shown() -> bool:
        _card(operator, entry, n)
        return ariel.locator(".entry-id").all_inner_texts() == [entry]

    _wait(shown, f"the logbook does not show {entry}")
    return ariel.locator(f'[data-screen-record="{n}"]')


def _open_tab(operator: Operator, entry: str, show: str, n: int = 1) -> str:
    """Open record *n* of *entry* with the card's button; return the key of its new tab."""
    before = _tabs(operator)
    _entry_card(operator, entry, n).locator(f'[data-record-action="{ACTIONS[show]}"]').click(
        timeout=60_000
    )
    # The reader navigates the panel, which may give it a new document.
    _find_canopy(operator)
    _wait(lambda: len(_tabs(operator) - before) == 1, f"{show} opened no tab of its own")
    (key,) = _tabs(operator) - before
    return key


def _open_view(operator: Operator, entry: str, show: str, n: int = 1) -> str:
    """Open a Waveform record as :func:`_open_tab` does, and wait until its tab draws it."""
    from playwright.sync_api import expect

    key = _open_tab(operator, entry, show, n)
    expect(operator.canopy.locator(f'iframe[data-tab-key="{key}"]')).to_be_visible()
    _drawn(operator, key)
    return key


def _find_canopy(operator: Operator) -> None:
    """Take the CANOPY frame again, once its page runs."""
    frame = operator.page.wait_for_selector(CANOPY_FRAME, timeout=60_000).content_frame()
    frame.wait_for_function("() => !!window.__canopy", timeout=60_000)
    operator.canopy = frame


def _reload(operator: Operator, key: str) -> None:
    """Reload the operator's window; the tab *key* must be the open one again."""
    from tests.interfaces._browser import wait_for_page_ready

    operator.page.reload(wait_until="domcontentloaded")
    wait_for_page_ready(operator.page)
    panel = operator.page.locator(CANOPY_FRAME)
    tab = operator.page.frame_locator(CANOPY_FRAME).locator(f'iframe[data-tab-key="{key}"]')

    def back() -> bool:
        # The window's layout comes back a moment after the page, and the logbook
        # may be in front in it.
        if not panel.is_visible():
            operator.page.locator(RAIL_BUTTON).click()
            return False
        return tab.is_visible()

    _wait(back, f"the tab {key} did not come back")
    _find_canopy(operator)
    _drawn(operator, key)


def _kept(operator: Operator, key: str, *settings: str) -> None:
    """Wait until CANOPY keeps *settings* for the tab *key*, half a second after a change."""

    def kept() -> bool:
        tabs = operator.canopy.evaluate(
            "() => Object.entries(sessionStorage)"
            ".filter(([name]) => name.startsWith('canopy-viewer:tabs:'))"
            ".map(([, state]) => JSON.parse(state).instances)"
        )
        queries = [tab[key]["query"].split("&") for tab in tabs if key in tab]
        return any(set(settings) <= set(query) for query in queries)

    _wait(kept, f"CANOPY does not keep {settings}")


def _bar(operator: Operator) -> Any:
    """The notice CANOPY shows above the open tab for its record."""
    return operator.canopy.locator('[data-testid="canopy-record-bar"]:visible')


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


def _points(record: dict[str, Any], curve: dict[str, Any]) -> dict[int, float]:
    """The drawn values of *curve* that *record* keeps, by element."""
    columns, data = record["columns"], curve["data"]
    return dict(zip(columns[data["i"]], columns[data["y"]], strict=True))


def _signals(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The curves of *record* without a reference that is drawn as a line of its own."""
    return [curve for curve in record["curves"] if curve["role"] == "curve"]


def _measured(record: dict[str, Any], curve: dict[str, Any]) -> dict[int, float]:
    """The values of *curve* as they were measured, without a reference subtracted."""
    points = _points(record, curve)
    if not curve["subtracted"]:
        return points
    ref = record["columns"][curve["data"]["ref"]]
    return {i: y + r for (i, y), r in zip(points.items(), ref, strict=True)}


def _same(drawn: dict[int, float], points: dict[int, float]) -> None:
    assert list(drawn) == list(points)
    assert list(drawn.values()) == pytest.approx(list(points.values()), abs=1e-6)


def _shown_name(curve: dict[str, Any]) -> str:
    """What the tool calls *curve*, a signal from a record: its channel and time."""
    at = datetime.fromisoformat(curve["time"]["at"]).astimezone(UTC)
    return f"{curve['channel']}, {at:%Y-%m-%d %H:%M:%S} UTC"


def _card_time(operator: Operator, at: str) -> str:
    """The time *at* of a record as a card states it: to the second, in the facility's zone."""
    config = yaml.safe_load((operator.stack.repo / "build/config.yml").read_text(encoding="utf-8"))
    return operator.page.evaluate(
        "([at, timeZone]) => new Intl.DateTimeFormat(undefined, {timeZone, year: 'numeric',"
        " month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',"
        " second: '2-digit'}).format(new Date(at))",
        [at, config["system"]["timezone"]],
    )


def _names_origins(operator: Operator, entry: str, record: dict[str, Any], first: str) -> None:
    """Assert that the card of *entry* states time and origin of each curve of its *record*.

    A recorded curve was logged in the entry *first*, with live values of the simulated target.
    """
    from playwright.sync_api import expect

    rows = _entry_card(operator, entry).locator("[data-record-signals] tbody tr")
    expect(rows).to_have_count(len(record["curves"]))
    origin = f"From record 1 of entry {first}, control target {SIMULATED_NAME}, live values"
    for row, curve in zip(rows.all(), record["curves"], strict=True):
        named = row.get_by_text(origin, exact=True)
        expect(named).to_have_count(0 if curve["recorded"] is None else 1)
        time = curve["time"]
        start, end = (_card_time(operator, time.get("at") or time[at]) for at in ("from", "to"))
        stated = f"^{re.escape(start)}" + ("$" if start == end else " to ")
        expect(row.locator("td").nth(1)).to_have_text(re.compile(stated))


def _landing_a() -> dict[str, Any]:
    return json.loads(LANDING_A.read_text(encoding="utf-8"))


def _entry_with(operator: Operator, *paths: Path) -> str:
    """The id of a new entry with the records *paths*, sent on the logbook's upload route."""
    from playwright.sync_api import FormData

    form = FormData().set("subject", "Stored records").set("details", "Of an earlier release")
    for path in paths:
        file = {"name": path.name, "mimeType": "application/json", "buffer": path.read_bytes()}
        form.append("files", file)
    sent = operator.context.request.post(
        f"{operator.stack.terminal}/panel/ariel/api/entries/upload",
        multipart=form,
        # What the logbook's page sends with a form.
        headers={"Origin": operator.stack.origin, FORM_UPLOAD_HEADER: "1"},
    )
    assert sent.ok, sent.text()
    return sent.json()["entry_id"]


# --------------------------------------------------------------------------- #
# The control target
# --------------------------------------------------------------------------- #

_SIZE = {"width": 300, "height": 60}
#: A screen of the module's own with the septum's setpoint, which no demo screen lets one type.
SEPTUM_SCREEN = "library/reopen-test/septum"
_SEPTUM_SCREEN = {
    "schemaVersion": "1.1",
    "kind": "screen",
    "id": SEPTUM_SCREEN.partition("/")[2],
    "metadata": {"title": "Reopen test", "source": {"type": "native"}, "size": _SIZE},
    "macros": [],
    "formulas": [],
    "root": {
        "id": "root",
        "type": "absolute-canvas",
        "props": _SIZE,
        "geometry": {"x": 0, "y": 0, **_SIZE},
        "children": [_node("current", "pv-text-input", 10, pv=SETPOINT, kind="number")],
    },
}


@pytest.fixture(scope="module")
def septum_screen(demo_stack: DemoStack) -> str:
    """The module's own screen, stored in the library the operator's terminal serves."""
    name = f"{_SEPTUM_SCREEN['id']}.screen.json"
    _in_container(demo_stack, _STORE_SCREEN, name, stdin=json.dumps(_SEPTUM_SCREEN))
    return SEPTUM_SCREEN


@pytest.fixture
def simulated_again(operator: Operator) -> Iterator[None]:
    """Put the login back on the simulated target, which outlives the browser."""
    yield
    url = f"{operator.stack.terminal}/api/terminal/target"
    headers = {"Origin": operator.stack.origin}

    def asked() -> bool:
        body = {"target": SIMULATED}
        return operator.context.request.post(url, data=body, headers=headers).ok

    _wait(asked, f"the target cannot go back to {SIMULATED}", timeout_s=120)
    _wait(lambda: _serves(operator, SIMULATED), "CANOPY does not come back", timeout_s=120)


def _serves(operator: Operator, target: str) -> bool:
    """Whether the operator's CANOPY server runs on *target*."""
    answer = operator.context.request.get(f"{operator.stack.terminal}/panel/canopy/config.json")
    return answer.ok and (answer.json().get("binding") or "").startswith(f"{target}@")


def _change_target(operator: Operator, target: str) -> None:
    """Change the control target in its chip, and wait until the open screens are on it."""
    from playwright.sync_api import expect

    page = operator.page
    page.locator("#control-target-chip").click()
    switch = page.locator(f'.ctc-row[data-target="{target}"] .ctc-switch')
    # Off while a target is probed.
    expect(switch).to_be_enabled(timeout=90_000)
    switch.click()
    page.locator(".posture-modal-overlay:not([data-closing]) .posture-modal-confirm").click()
    card = page.locator(f'.ctc-card[data-target="{target}"]')
    expect(card).to_be_visible(timeout=60_000)
    page.keyboard.press("Escape")
    expect(card).to_be_hidden()
    _wait(lambda: _serves(operator, target), f"CANOPY does not serve {target}", timeout_s=120)
    operator.canopy.wait_for_function(
        "(target) => { const at = window.__canopy.backend;"
        " return at.link === 'up' && (at.binding ?? '').startsWith(`${target}@`); }",
        arg=target,
        timeout=120_000,
    )


def _document(operator: Operator, key: str) -> Any:
    """The document in the tab *key*, which a rebuilt tab does not keep."""
    frame = operator.canopy.locator(f'iframe[data-tab-key="{key}"]').element_handle()
    return frame.content_frame()


def _set_septum(operator: Operator, screen: str, value: float) -> None:
    """Enter *value* as the septum's setpoint on the module's own *screen*."""
    if not operator.page.locator(CANOPY_FRAME).is_visible():
        # Right after writes were turned on every channel of the start screen is
        # disconnected, and drawing that holds the whole page for half a minute.
        operator.page.locator(RAIL_BUTTON).click(timeout=120_000)
    command = {"cmd": "open", "args": {"ref": screen}}
    call = {"name": f"mcp__{CANOPY}__set_workspace", "input": {"commands": [command]}}
    with scripted_agent(operator.stack, [call]):
        events = operator.chat("Open the screen.")
    assert [e for e in events if e.get("type") == "permission_request"] == []
    operator.page_record(_screen_id(screen))
    _set(operator, screen, SETPOINT, value)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("reference", [ROLLING, SNAPSHOT])
def test_show_recorded_draws_the_captured_curve(operator: Operator, reference: str) -> None:
    _open_window(operator)
    entry = _logged(operator, [_subtracting_view(operator, reference)])
    record = _tool_record(operator, entry)
    captured = _curve(record, SEPTUM)
    assert captured["subtracted"]
    assert captured["reference"]["kind"] == reference
    name = _shown_name(captured)

    key = _open_view(operator, entry, "recorded")
    drawn = _exported(operator)
    assert list(drawn) == [f"Δ {name}"]
    assert _peak(drawn[f"Δ {name}"]) > 0
    _same(drawn[f"Δ {name}"], _points(record, captured))

    # What the operator changes in the view returns with the recorded curve.
    _add_live(operator, key)
    _subtract(operator, key, on=False)
    changed = _exported(operator)
    assert set(changed) == {SEPTUM, name}
    _same(changed[name], _measured(record, captured))
    _kept(operator, key, f"pv={SEPTUM}", "delta=0")
    _reload(operator, key)
    _live_drawn(operator, key)
    _subtracts(operator, key, on=False)
    returned = _exported(operator)
    assert set(returned) == {SEPTUM, name}
    assert returned[name] == changed[name]
    assert len(returned[SEPTUM]) == ELEMENTS

    # That view, logged again, names where each of its recorded curves came from.
    again = _logged(operator, [key])
    view = _tool_record(operator, again)
    old, new = _signals(view)
    assert old["recorded"] == {
        "source": f"1-{entry}",
        "target": record["target"],
        "valueSource": "live",
        "capturedAt": record["capturedAt"],
    }
    assert (old["time"], old["counts"]) == (captured["time"], captured["counts"])
    assert new["recorded"] is None
    assert new["time"]["at"] > record["capturedAt"]
    _names_origins(operator, again, view, entry)


@pytest.mark.parametrize("reference", [ROLLING, SNAPSHOT])
def test_reopen_live_brings_back_the_settings(operator: Operator, reference: str) -> None:
    _open_window(operator)
    # Settings that are not the tool's defaults.
    key = _subtracting_view(operator, reference, "&dec=200&stats=1&persist=2")
    entry = _logged(operator, [key])
    record = _tool_record(operator, entry)

    key = _open_view(operator, entry, "live")
    _live_drawn(operator, key)
    draft = _log_view(operator)
    _draft_holds(operator, draft, 1)
    _reload(operator, key)
    _live_drawn(operator, key)
    assert _log_view(operator, ADD) == draft
    again = _send(operator, _draft_holds(operator, draft, 2))

    for view in (_tool_record(operator, again, n) for n in (1, 2)):
        assert view["mode"] == "live"
        assert view["tool"]["settings"] == record["tool"]["settings"]
        (shown,), (captured,) = _signals(view), _signals(record)
        assert shown["recorded"] is None
        assert shown["time"]["at"] > record["capturedAt"]
        assert shown["subtracted"]
        if reference == SNAPSHOT:
            assert shown["reference"]["time"] == captured["reference"]["time"]
            assert shown["reference"]["recorded"]["source"] == f"1-{entry}"
            ref = [r["columns"][c["data"]["ref"]] for r, c in ((view, shown), (record, captured))]
            assert ref[0] == ref[1]


@pytest.mark.usefixtures("simulated_again")
def test_a_change_of_the_control_target(operator: Operator, septum_screen: str) -> None:
    from playwright.sync_api import expect

    _open_writable(operator)
    # The two targets run one simulator; the setpoint tells their traces apart.
    _set_septum(operator, septum_screen, LOW)
    views = [_subtracting_view(operator, reference) for reference in (ROLLING, SNAPSHOT)]
    entry = _logged(operator, views)
    captured = _curve(_tool_record(operator, entry, 2), SEPTUM)
    recorded = _open_view(operator, entry, "recorded", 1)
    live = _open_view(operator, entry, "live", 2)
    _live_drawn(operator, live)
    expect(_bar(operator)).to_have_count(0)
    mixed = _open_view(operator, entry, "recorded", 2)
    _add_live(operator, mixed)
    _subtract(operator, mixed, on=False)
    assert 0 < _peak(_exported(operator)[SEPTUM]) < 1.5 * LOW
    for key in (recorded, live, mixed):
        _document(operator, key).evaluate("() => { window.before = true; }")

    _change_target(operator, OTHER)
    kept = {
        key: _document(operator, key).evaluate("() => window.before === true")
        for key in (recorded, live, mixed)
    }
    assert kept == {recorded: True, live: False, mixed: False}

    _turn_to(operator, recorded)
    expect(_bar(operator)).to_contain_text(f"This view shows data recorded on {SIMULATED_NAME},")
    _turn_to(operator, live)
    expect(_bar(operator)).to_have_text(
        f"This view was recorded on {SIMULATED_NAME}. The target now is {OTHER_NAME}."
    )
    _live_drawn(operator, live)

    _turn_to(operator, mixed)
    _live_drawn(operator, mixed)
    drawn = _exported(operator)
    assert set(drawn) == {SEPTUM, _shown_name(captured)}
    assert _peak(drawn[SEPTUM]) > 2 * LOW
    assert _peak(drawn[_shown_name(captured)]) < 1.5 * LOW

    draft = _log_view(operator)
    ariel = _draft_holds(operator, draft, 1)
    _, details = _text_of(ariel)
    assert _line(details, "Control target") == f"{SIMULATED_NAME}, {OTHER_NAME}"
    both = _send(operator, ariel)
    record = _tool_record(operator, both)
    old, new = _signals(record)
    assert record["target"]["label"] == OTHER_NAME
    assert record["target"]["binding"].startswith(f"{OTHER}@")
    assert old["recorded"]["target"]["label"] == SIMULATED_NAME
    assert new["recorded"] is None
    card = _entry_card(operator, both)
    expect(card.locator("[data-record-target]")).to_have_text(f"{SIMULATED_NAME}, {OTHER_NAME}")
    differs = "Not all data was recorded on the current control target"
    expect(card.locator("[data-record-notice]").filter(has_text=differs)).to_have_count(1)
    _open_view(operator, both, "recorded")
    expect(_bar(operator)).to_contain_text(
        f"This view shows data recorded on {SIMULATED_NAME} and {OTHER_NAME},"
    )
    drawn = _exported(operator)
    for curve in (old, new):
        _same(drawn[_shown_name(curve)], _measured(record, curve))

    card = _entry_card(operator, entry)
    differs = f"Recorded on {SIMULATED_NAME}, not the current control target"
    expect(card.locator("[data-record-notice]").filter(has_text=differs)).to_have_count(1)
    expect(card.locator("[data-record-action]")).to_have_count(2)


def test_an_unknown_settings_version_shows_the_reason(operator: Operator) -> None:
    from playwright.sync_api import expect

    record = _landing_a()
    record["tool"]["settingsVersion"] = UNREADABLE
    _open_window(operator)
    entry = _entry_of(operator, record)
    card = _entry_card(operator, entry)
    reason = "Cannot be opened: the tool cannot read the version of its settings in this record"
    expect(card.locator("[data-record-notice]").filter(has_text=reason)).to_have_count(1)
    expect(card.locator("[data-record-action]")).to_have_count(0)
    # The host keeps the record from the viewer too.
    url = f"{operator.stack.terminal}/panel/canopy/record-restore/1-{entry}"
    answer = operator.context.request.get(url)
    assert answer.ok, answer.text()
    assert answer.json()["refused"] == "settings_version"
    assert "record" not in answer.json()


def test_stored_records_of_a_tool_and_a_screen_open(operator: Operator) -> None:
    text = LANDING_A.read_text(encoding="utf-8")
    assert text.endswith("}\n"), "the stored record is the route's answer plus one newline"
    stored, screen = _landing_a(), json.loads(LANDING_B.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(SCHEMA).validate(stored)
    captured = _curve(stored, SEPTUM)
    assert captured["reference"]["kind"] == SNAPSHOT
    values = {}
    for channel in (VOLTAGE_1, TUNER_1, VOLTAGE_2, TUNER_2):
        (values[channel],) = _raw(screen, channel)

    _open_writable(operator)
    entry = _entry_with(operator, LANDING_A, LANDING_B)
    _open_view(operator, entry, "recorded", 1)
    ((name, drawn),) = _exported(operator).items()
    assert name == f"Δ {_shown_name(captured)}"
    _same(drawn, _points(stored, captured))
    key = _open_view(operator, entry, "live", 1)
    _live_drawn(operator, key)
    _subtracts(operator, key, on=True)

    dialog = _open_restore(operator, entry, 2)
    assert _rows(dialog) == set(values)
    assert sorted(_confirm(operator, dialog)) == sorted(values.items())
