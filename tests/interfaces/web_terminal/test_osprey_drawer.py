"""Browser Playwright suite for web_terminal's ``<osprey-drawer>`` superset.

Exercises the opt-in features as actually wired into web_terminal: resizable
and the unsaved-changes guard, opened by ``settings.js``, neither of which
ariel's base-only drawer (``tests/interfaces/design_system/test_osprey_drawer.py``)
exercises.

Covers:
  - the drawer holds the settings panel: opening it reads ``/api/settings`` and
    shows the overview beside the tree pane, a row opens its detail and the
    path line's Settings (or the header's) returns to the overview, and
    closing resets the panel so a reopen starts on the overview again
  - the Checks detail reads the safety switches, the Notes detail the
    notebook listing, and a listing that lands after close leaves nothing loaded
  - the panel opens at 920px over the dimmed terminal, whatever the shared
    ``osprey-drawer-width`` key holds; its drag persists under its own key and
    clamps to its own 480px/90vw bounds; below a ~1080px window it takes the
    whole width, whatever width it remembers; below a 760px panel the tree
    folds behind Browse with the selection's path in the header
  - a drawer without the panel's rules keeps the shared 480px width
  - the unsaved-changes guard blocks close via BOTH backdrop click and Escape,
    and releases once the guard allows it
  - the More-menu Settings trigger's ``.active`` class tracks open/close
  - the web_terminal skin (CRT glow, backdrop keyed off `[open]`)
  - the trigger opens the drawer directly, with no warning dialog

The walks over real deployment renders live in ``test_settings_page.py``.

Follows the harness pattern from ``_launchers.py``'s ``launch_web_terminal``:
a real uvicorn web_terminal server on a free port, over an empty ``tmp_path``,
with the companion-backend spawns (artifact server, panel/web config loaders)
patched out exactly as the smoke suite does, and a real chromium page via the
shared ``chromium_browser`` fixture.

Run:
    .venv/bin/pytest tests/interfaces/web_terminal/test_osprey_drawer.py -v

Skips cleanly when the chromium headless binary is not installed.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest

from tests.interfaces._browser import rail_entry, wait_for_page_ready
from tests.interfaces._hub import hub_server

if TYPE_CHECKING:
    from collections.abc import Iterator

    from playwright.sync_api import Page

try:
    from playwright.sync_api import expect

    _PLAYWRIGHT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PLAYWRIGHT_AVAILABLE = False

pytestmark = [pytest.mark.browser, pytest.mark.slow]

# ---------------------------------------------------------------------------
# Selectors
# ---------------------------------------------------------------------------

# The settings trigger intentionally carries `data-drawer-trigger`, not the
# component's own `[data-drawer]` marker: this keeps the component's delegated
# handler from ever matching (and toggling) this button directly, so
# settings.js's openSettings() is the sole open path
# with no propagation tampering.
#
# It is the Settings row of the sidebar's ☰ More menu, so every click on it
# goes through `_click_settings_trigger` below, which opens the menu first.
TRIGGER_SELECTOR = '#more-settings[data-drawer-trigger="settings-drawer"]'
MORE_BTN_SELECTOR = "#more-btn"
MORE_MENU_SELECTOR = "#more-menu"
DRAWER_SELECTOR = "#settings-drawer"
BACKDROP_SELECTOR = "#drawer-backdrop"
CLOSE_BTN_SELECTOR = ".drawer-close-btn"
RESIZE_HANDLE_SELECTOR = ".drawer-resize-handle"
WARNING_OVERLAY_SELECTOR = ".settings-warning-overlay"
PAGE_ROWS_SELECTOR = "#settings-page .settings-overview .settings-rows button.row[data-section]"
PAGE_BACK_SELECTOR = "#settings-page .vhead .settings-path button.back"
HEADER_HOME_SELECTOR = "#settings-drawer .drawer-header .settings-home"
TREE_PANE_SELECTOR = "#settings-page .settings-tree-pane"
BROWSE_SELECTOR = "#settings-drawer .drawer-header .settings-browse"
HEADER_PATH_SELECTOR = "#settings-drawer .drawer-header .settings-header-path"

#: The panel's own width key (``width-key`` in index.html) and the shared one
#: every other drawer uses, which the panel never reads.
OWN_WIDTH_KEY = "osprey-settings-width"
SHARED_WIDTH_KEY = "osprey-drawer-width"

VIEWPORT = {"width": 1280, "height": 800}


# ---------------------------------------------------------------------------
# Live server launcher (mirrors _launchers.py's launch_web_terminal)
# ---------------------------------------------------------------------------


@contextmanager
def _launch_web_terminal(tmp_path, monkeypatch) -> Iterator[str]:
    monkeypatch.chdir(tmp_path)
    with hub_server(tmp_path) as (base_url, _app):
        yield base_url


def _goto(page: Page, base_url: str) -> None:
    """Navigate to the hub and wait for its boot to wire the sidebar.

    The More menu is wired after boot's first server read, in the same task
    that starts the rail render, so an enabled Agent rail entry means the
    menu's button answers; a click before then is lost.
    """
    page.goto(base_url, wait_until="domcontentloaded")
    wait_for_page_ready(page)
    expect(rail_entry(page, "terminal", enabled_only=True)).to_be_attached(timeout=15_000)


def _click_settings_trigger(page: Page) -> None:
    """Open the sidebar's More menu and click its Settings row.

    The settings trigger is a row of the More menu, so the menu has to be
    opened first -- the real operator path, and the only one Playwright's
    actionability checks accept (the row is not visible while the menu is
    closed). The menu closes on that click, so callers that reopen the drawer
    later must call this again rather than reuse a still-open menu.
    """
    page.click(MORE_BTN_SELECTOR)
    expect(page.locator(MORE_MENU_SELECTOR)).to_be_visible(timeout=2_000)
    page.click(TRIGGER_SELECTOR)


def _open_settings_drawer(page: Page) -> None:
    """Click the real More-menu trigger -- the realistic end-to-end path, not a
    direct ``.open()`` API bypass.

    Also waits for the slide-in CSS transition (``transform: translateX``,
    250ms) to settle before returning: raw ``page.mouse`` drag simulations
    (unlike ``.click()``) skip Playwright's actionability/stability wait, so
    a resize drag started mid-transition targets a handle that has already
    moved by the time the drag's mousemove events fire.
    """
    _click_settings_trigger(page)
    drawer = page.locator(DRAWER_SELECTOR)
    expect(drawer).to_have_attribute("open", "", timeout=5_000)
    expect(drawer).to_have_css("transform", "matrix(1, 0, 0, 1, 0, 0)", timeout=5_000)


def _drag_resize_handle(page: Page, dx: int) -> None:
    """Drag ``.drawer-resize-handle`` horizontally by ``dx`` pixels.

    The drawer is right-anchored, so dragging left (negative dx) grows it and
    dragging right (positive dx) shrinks it -- which is what the shared
    splitter's ``anchor: 'end'`` means, so a caller passing a *negative* dx
    here should widen the drawer.
    """
    handle = page.locator(RESIZE_HANDLE_SELECTOR)
    box = handle.bounding_box()
    assert box is not None, "resize handle has no bounding box -- is it rendered?"
    start_x = box["x"] + box["width"] / 2
    start_y = box["y"] + box["height"] / 2
    page.mouse.move(start_x, start_y)
    page.mouse.down()
    # osprey-drawer.js computes width from clientX deltas on 'mousemove', not
    # from a single jump -- move in a couple of steps for a realistic drag.
    # Final mouse clientX = start_x + dx, so the component's own
    # `dx_js = startX - moveEvent.clientX` works out to exactly `-dx` here --
    # i.e. a negative `dx` (mouse moves left) widens, matching the docstring.
    page.mouse.move(start_x + dx / 2, start_y)
    page.mouse.move(start_x + dx, start_y)
    page.mouse.up()


# ---------------------------------------------------------------------------
# Test 1: the drawer holds the settings page
# ---------------------------------------------------------------------------


def _open_section(page: Page, section: str):
    """Click the overview's *section* row; return its detail body.

    The open detail is proven by its head and an attached body, not by the
    body's visibility: a body whose payload lists nothing (the hub fixture's
    Permissions has no governed actions) is empty once its read lands, and an
    empty element has no box, so it reads as visible only while it still
    shows its loading state.
    """
    page.click(f"{PAGE_ROWS_SELECTOR}[data-section='{section}']")
    detail = page.locator(f"#settings-page .settings-detail[data-section='{section}']")
    expect(detail).to_be_attached(timeout=5_000)
    expect(page.locator("#settings-page .vhead .t-title")).to_be_visible(timeout=5_000)
    return detail


def test_a_row_opens_its_detail_and_settings_returns_to_the_overview(
    tmp_path, monkeypatch, chromium_browser
):
    """The overview's five rows beside the tree pane; a row opens its detail
    under the path line, whose Settings returns to the rows, and so does the
    header's word Settings."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        with page.expect_request(lambda req: req.url.endswith("/api/settings")):
            _open_settings_drawer(page)
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(5, timeout=5_000)
        expect(page.locator(TREE_PANE_SELECTOR)).to_have_count(1)
        assert page.locator(".drawer-tab").count() == 0

        _open_section(page, "permissions")
        expect(page.locator("#settings-page .vhead .t-title")).to_have_text("Permissions")
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(0)

        page.click(PAGE_BACK_SELECTOR)
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(5, timeout=5_000)
        expect(page.locator("#settings-page .settings-detail")).to_have_count(0)

        _open_section(page, "notes")
        page.click(HEADER_HOME_SELECTOR)
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(5, timeout=5_000)
        expect(page.locator("#settings-page .settings-detail")).to_have_count(0)
        page.close()


# ---------------------------------------------------------------------------
# Test 2: the panel's own width, persisted under its own key
# ---------------------------------------------------------------------------


def _stored_width(page: Page, base: str):
    """The size stored under *base* (possibly scoped as ``<base>--<scope>``)."""
    return page.evaluate(
        """(base) => {
            for (let i = 0; i < localStorage.length; i++) {
                const key = localStorage.key(i);
                if (key === base || key.startsWith(base + '--')) {
                    return JSON.parse(localStorage.getItem(key)).size;
                }
            }
            return null;
        }""",
        base,
    )


def _seed_width(page: Page, base: str, size: int) -> None:
    """Store *size* under *base* exactly as the splitter writes it."""
    page.evaluate(
        """([base, size]) => localStorage.setItem(
            base, JSON.stringify({ size, collapsed: false }))""",
        [base, size],
    )


def test_opens_at_920_while_the_shared_key_holds_480(tmp_path, monkeypatch, chromium_browser):
    """Settings opens at its own 920px even though the shared drawer key holds
    480, and a drag persists under its own key, leaving the shared one alone.
    The width survives a reload.
    """
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)
        _seed_width(page, SHARED_WIDTH_KEY, 480)

        _open_settings_drawer(page)
        drawer = page.locator(DRAWER_SELECTOR)
        initial_width = drawer.bounding_box()["width"]
        assert initial_width == pytest.approx(920, abs=1), (
            f"expected the 920px panel whatever the shared key holds, got {initial_width}"
        )

        _drag_resize_handle(page, dx=-100)  # drag left -> widen
        widened_width = drawer.bounding_box()["width"]
        assert widened_width == pytest.approx(initial_width + 100, abs=2), (
            f"expected ~{initial_width + 100}px after the drag, got {widened_width}"
        )
        persisted = _stored_width(page, OWN_WIDTH_KEY)
        assert persisted == pytest.approx(round(widened_width), abs=1), (
            f"expected the drag to persist under {OWN_WIDTH_KEY!r}, got {persisted!r}"
        )
        assert _stored_width(page, SHARED_WIDTH_KEY) == 480, (
            "the panel must never write the shared drawer width"
        )

        page.reload(wait_until="domcontentloaded")
        wait_for_page_ready(page)
        _open_settings_drawer(page)
        restored_width = page.locator(DRAWER_SELECTOR).bounding_box()["width"]
        assert restored_width == pytest.approx(widened_width, abs=2), (
            f"expected the persisted width ~{widened_width}px to survive reload, "
            f"got {restored_width}"
        )
        page.close()


# ---------------------------------------------------------------------------
# Test 3: the drag clamps to the panel's own 480px / 90vw bounds
# ---------------------------------------------------------------------------


def test_resize_clamps_to_bounds(tmp_path, monkeypatch, chromium_browser):
    """Dragging past either bound clamps to 480px (floor) or 90vw (ceiling)."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        _open_settings_drawer(page)
        drawer = page.locator(DRAWER_SELECTOR)

        # Drag far right (shrinking) well past the 480px floor.
        _drag_resize_handle(page, dx=1000)
        floor_width = drawer.bounding_box()["width"]
        assert floor_width == pytest.approx(480, abs=1), (
            f"expected the 480px floor, got {floor_width}"
        )

        # Drag far left (widening) well past the 90vw ceiling (1280 * 0.9 = 1152).
        _drag_resize_handle(page, dx=-3000)
        ceiling_width = drawer.bounding_box()["width"]
        assert ceiling_width == pytest.approx(1152, abs=1), (
            f"expected the 90vw ceiling (1152px at {VIEWPORT['width']}px viewport), "
            f"got {ceiling_width}"
        )
        page.close()


# ---------------------------------------------------------------------------
# Test 3a: a narrow window gives the panel its whole width
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stored", [1000, 600])
def test_a_narrow_window_takes_the_whole_width_over_a_stored_width(
    tmp_path, monkeypatch, chromium_browser, stored
):
    """In a 1000px window (narrower than the panel plus a strip) the panel
    takes the whole width, whatever width it remembers."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport={"width": 1000, "height": 800})
        _goto(page, base_url)
        _seed_width(page, OWN_WIDTH_KEY, stored)

        _open_settings_drawer(page)
        box = page.locator(DRAWER_SELECTOR).bounding_box()
        assert box["width"] == pytest.approx(1000, abs=1), (
            f"expected the whole 1000px window with {stored} stored, got {box['width']}"
        )
        assert box["x"] == pytest.approx(0, abs=1)
        page.close()


# ---------------------------------------------------------------------------
# Test 3b: a narrow panel folds the tree behind Browse
# ---------------------------------------------------------------------------


def test_a_narrow_panel_folds_the_tree_behind_browse(tmp_path, monkeypatch, chromium_browser):
    """Below a 760px panel the tree pane folds; Browse and the selection's path
    show in the header; Browse opens the tree over the selection, and choosing
    something folds it again. A wide panel shows the tree and no Browse."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        _open_settings_drawer(page)
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(5, timeout=5_000)
        expect(page.locator(TREE_PANE_SELECTOR)).to_be_visible()
        expect(page.locator(BROWSE_SELECTOR)).to_be_hidden()
        expect(page.locator(HEADER_PATH_SELECTOR)).to_be_hidden()

        _drag_resize_handle(page, dx=300)  # 920 -> 620
        assert page.locator(DRAWER_SELECTOR).bounding_box()["width"] == pytest.approx(620, abs=2)
        expect(page.locator(TREE_PANE_SELECTOR)).to_be_hidden()
        expect(page.locator(BROWSE_SELECTOR)).to_be_visible()
        expect(page.locator(BROWSE_SELECTOR)).to_have_text("Browse")

        _open_section(page, "checks")
        expect(page.locator(HEADER_PATH_SELECTOR)).to_be_visible()
        expect(page.locator(HEADER_PATH_SELECTOR)).to_have_text(
            re.compile(r"Settings\s*\u203a\s*Checks")
        )

        page.click(BROWSE_SELECTOR)
        expect(page.locator(TREE_PANE_SELECTOR)).to_be_visible()
        expect(page.locator(BROWSE_SELECTOR)).to_have_attribute("aria-expanded", "true")
        tree = page.locator(TREE_PANE_SELECTOR).bounding_box()
        pane = page.locator("#settings-page").bounding_box()
        assert tree["width"] == pytest.approx(pane["width"], abs=1), (
            "the opened tree lies over the whole selection"
        )

        page.click(f"{HEADER_PATH_SELECTOR} .back")
        expect(page.locator(TREE_PANE_SELECTOR)).to_be_hidden()
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(5, timeout=5_000)
        expect(page.locator(BROWSE_SELECTOR)).to_have_attribute("aria-expanded", "false")
        page.close()


# ---------------------------------------------------------------------------
# Test 3c: the panel sits over the dimmed terminal; other drawers unchanged
# ---------------------------------------------------------------------------


def test_the_panel_sits_over_the_dimmed_terminal(tmp_path, monkeypatch, chromium_browser):
    """The strip left of the panel is the dimming backdrop over the terminal;
    the panel's own area is the panel, above the backdrop and anything the
    terminal page draws at its edge."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        _open_settings_drawer(page)
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(5, timeout=5_000)
        hits = page.evaluate(
            """() => {
                const drawer = document.getElementById('settings-drawer');
                const box = drawer.getBoundingClientRect();
                const y = Math.round(box.top + box.height / 2);
                const strip = document.elementFromPoint(Math.round(box.left / 2), y);
                const inside = document.elementFromPoint(Math.round(box.right - 4), y);
                return {
                    strip: strip && strip.id,
                    inside: !!inside && drawer.contains(inside),
                };
            }"""
        )
        assert hits == {"strip": "drawer-backdrop", "inside": True}, hits
        page.close()


def test_a_drawer_without_the_panel_rules_keeps_the_shared_width(
    tmp_path, monkeypatch, chromium_browser
):
    """Every rule of the panel is the panel's own: another drawer on the same
    page opens at the shared 480px, at the right edge."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)
        page.evaluate(
            """() => {
                const other = document.createElement('osprey-drawer');
                other.id = 'other-drawer';
                other.className = 'drawer';
                other.innerHTML = '<div class="drawer-header">'
                    + '<span class="drawer-title">Other</span>'
                    + '<button class="drawer-close-btn">x</button></div>';
                document.body.appendChild(other);
                other.open();
            }"""
        )
        other = page.locator("#other-drawer")
        expect(other).to_have_attribute("open", "", timeout=5_000)
        expect(other).to_have_css("transform", "matrix(1, 0, 0, 1, 0, 0)", timeout=5_000)
        box = other.bounding_box()
        assert box["width"] == pytest.approx(480, abs=1), box
        assert box["x"] + box["width"] == pytest.approx(VIEWPORT["width"], abs=1), box
        page.close()


# ---------------------------------------------------------------------------
# Test 4: unsaved-changes guard blocks close via backdrop AND Escape, and
# releases once the guard allows it
# ---------------------------------------------------------------------------


def test_unsaved_guard_blocks_close_via_backdrop_and_escape(
    tmp_path, monkeypatch, chromium_browser
):
    """A guard returning false blocks close via both the backdrop and Escape;
    once the guard allows it, the same paths close normally.

    Safety-adjacent: this drawer gates safety-hook configuration, so a
    pending edit must not be silently discardable either way.
    """
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        _open_settings_drawer(page)
        page.evaluate(
            "window.__allowClose = false;"
            "document.getElementById('settings-drawer')"
            ".registerUnsavedGuard(() => window.__allowClose)"
        )

        page.locator(BACKDROP_SELECTOR).click(position={"x": 10, "y": 10})
        expect(page.locator(DRAWER_SELECTOR)).to_have_attribute("open", "", timeout=2_000)

        page.keyboard.press("Escape")
        expect(page.locator(DRAWER_SELECTOR)).to_have_attribute("open", "", timeout=2_000)

        # The guard allows it now -- Escape (and by the same code path, the
        # backdrop) closes normally again.
        page.evaluate("window.__allowClose = true;")
        page.keyboard.press("Escape")
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)
        page.close()


# ---------------------------------------------------------------------------
# Test 5: the Checks detail reads the safety switches
# ---------------------------------------------------------------------------


def test_checks_detail_reads_the_safety_switches(tmp_path, monkeypatch, chromium_browser):
    """Opening Checks reads ``/api/safety-switches``; nothing the drawer opens
    asks for the config file.
    """
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        requests: list[str] = []
        page.on("request", lambda req: requests.append(req.url))
        _goto(page, base_url)

        _open_settings_drawer(page)
        with page.expect_request(lambda req: "/api/safety-switches" in req.url):
            _open_section(page, "checks")
        assert not any("/api/config" in u for u in requests)
        page.close()


# ---------------------------------------------------------------------------
# Test 6: closing resets the panel; a reopen starts on the overview
# ---------------------------------------------------------------------------


def test_reopening_rereads_settings_and_starts_on_the_overview(
    tmp_path, monkeypatch, chromium_browser
):
    """Closing on a detail resets the panel: the reopen reads ``/api/settings``
    afresh and shows the overview, not the detail it was closed on.
    """
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        _open_settings_drawer(page)
        _open_section(page, "assistant")
        page.click(CLOSE_BTN_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)

        with page.expect_request(lambda req: req.url.endswith("/api/settings")):
            _open_settings_drawer(page)
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(5, timeout=5_000)
        expect(page.locator("#settings-page .settings-detail")).to_have_count(0)
        page.close()


# ---------------------------------------------------------------------------
# Test 7: the Notes detail reads the notebook listing
# ---------------------------------------------------------------------------

NOTES_LISTING = "/api/settings/notes"


def _is_notes_listing(request) -> bool:
    return request.url.endswith(NOTES_LISTING)


def test_notes_detail_reads_the_notebook_and_reopen_rereads_it(
    tmp_path, monkeypatch, chromium_browser
):
    """Opening Notes fetches the notebook listing; after a close, opening Notes
    again fetches it afresh rather than reusing the earlier notebook."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        requests: list[str] = []
        page.on("request", lambda req: requests.append(req.url))
        _goto(page, base_url)

        _open_settings_drawer(page)
        with page.expect_request(_is_notes_listing):
            _open_section(page, "notes")
        first_count = sum(u.endswith(NOTES_LISTING) for u in requests)

        page.click(CLOSE_BTN_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)

        _open_settings_drawer(page)
        with page.expect_request(_is_notes_listing):
            _open_section(page, "notes")
        second_count = sum(u.endswith(NOTES_LISTING) for u in requests)
        assert second_count > first_count, (
            f"expected reopening Notes to fetch {NOTES_LISTING} afresh"
        )
        page.close()


def test_a_notebook_that_lands_after_close_leaves_the_page_unloaded(
    tmp_path, monkeypatch, chromium_browser
):
    """A close while the Notes listing is still in flight resets the page; the
    listing landing afterwards must not render a notebook into the page, and
    opening Notes again fetches the listing again."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        held: list = []
        page.route(
            f"**{NOTES_LISTING}",
            lambda route: held.append(route) if not held else route.continue_(),
        )
        _goto(page, base_url)

        _open_settings_drawer(page)
        with page.expect_request(_is_notes_listing):
            _open_section(page, "notes")
        page.click(CLOSE_BTN_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)

        # The first listing lands only now, after the reset.
        assert held, "the first listing was never intercepted"
        with page.expect_response(_is_notes_listing):
            held[0].continue_()
        expect(page.locator("#settings-page .settings-detail")).to_have_count(0)
        expect(page.locator("#settings-page .notes-footer")).to_have_count(0)

        _open_settings_drawer(page)
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(5, timeout=5_000)
        with page.expect_request(_is_notes_listing):
            _open_section(page, "notes")
        expect(page.locator("#settings-page .notes-footer")).to_have_count(1, timeout=5_000)
        page.close()


# ---------------------------------------------------------------------------
# Test 8: the More-menu Settings trigger's .active tracks open/close
# ---------------------------------------------------------------------------


def test_active_trigger_highlight_tracks_open_close(tmp_path, monkeypatch, chromium_browser):
    """The System Settings row gains ``.active`` on open, loses it on close.

    app.js's initDrawerTriggerHighlight() wires this via the drawer:open/
    close events (osprey-drawer.js itself deliberately doesn't manage a
    trigger's .active state -- see its module docstring). The highlight
    survived the trigger's move into the More menu because that wiring
    matches on `[data-drawer-trigger]`, not on where the button sits.
    """
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        trigger = page.locator(TRIGGER_SELECTOR)
        expect(trigger).not_to_have_class(re.compile(r"\bactive\b"))

        _open_settings_drawer(page)
        expect(trigger).to_have_class(re.compile(r"\bactive\b"))

        page.click(CLOSE_BTN_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)
        expect(trigger).not_to_have_class(re.compile(r"\bactive\b"))
        page.close()


# ---------------------------------------------------------------------------
# Test 9: web_terminal skin (920px panel, CRT glow, backdrop keyed off [open])
# ---------------------------------------------------------------------------


def test_skin_is_the_920px_panel_with_glow(tmp_path, monkeypatch, chromium_browser):
    """The Settings panel is 920px wide with the web_terminal ``::before`` CRT glow,
    and the shared backdrop keys off the canonical ``[open]`` attribute state
    (not a class), matching the A.3 ariel-migration retarget pattern.
    """
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        _open_settings_drawer(page)

        width = page.locator(DRAWER_SELECTOR).bounding_box()["width"]
        assert width == pytest.approx(920, abs=1), f"expected the 920px panel, got {width}"

        background_image = page.evaluate(
            """() => {
                const el = document.getElementById('settings-drawer');
                return getComputedStyle(el, '::before').backgroundImage;
            }"""
        )
        assert "gradient" in background_image, (
            f"expected the CRT-glow gradient on ::before, got {background_image!r}"
        )

        expect(page.locator(BACKDROP_SELECTOR)).to_have_attribute("open", "", timeout=2_000)
        page.click(CLOSE_BTN_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)
        expect(page.locator(BACKDROP_SELECTOR)).not_to_have_attribute("open", "", timeout=2_000)
        page.close()


# ---------------------------------------------------------------------------
# Test 10: the trigger opens the drawer directly, with no warning dialog
# ---------------------------------------------------------------------------


def test_settings_trigger_opens_the_drawer_with_no_warning_dialog(
    tmp_path, monkeypatch, chromium_browser
):
    """The first click opens the drawer; no first-time warning overlay is shown."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        _click_settings_trigger(page)
        expect(page.locator(DRAWER_SELECTOR)).to_have_attribute("open", "", timeout=5_000)
        expect(page.locator(WARNING_OVERLAY_SELECTOR)).to_have_count(0)
        page.close()
