"""Browser Playwright suite for web_terminal's ``<osprey-drawer>`` superset.

Exercises the opt-in features as actually wired into web_terminal: resizable,
the unsaved-changes guard, and the settings-specific first-time warning gate
layered on top by ``settings.js``, none of which ariel's base-only drawer
(``tests/interfaces/design_system/test_osprey_drawer.py``) exercises.

Covers:
  - the drawer holds the settings page: opening it reads ``/api/settings`` and
    shows the first screen, a row opens its detail and ``< Settings`` returns,
    and closing resets the page so a reopen starts on the first screen again
  - the Checks detail reads the safety switches, the Notes detail the memory
    listing, and a listing that lands after close leaves nothing loaded
  - resize persists across reload (same ``osprey-drawer-width`` localStorage
    key) and clamps to the 320px/90vw bounds
  - the unsaved-changes guard blocks close via BOTH backdrop click and Escape,
    and releases once the guard allows it
  - the More-menu Settings trigger's ``.active`` class tracks open/close
  - the web_terminal skin (480px width, CRT glow, backdrop keyed off `[open]`)
  - ``showSettingsWarning`` gates the drawer once per server session, and a
    rapid second click never spawns a second dialog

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
# settings.js's openSettings() and its warning gate are the sole open path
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
WARNING_PROCEED_SELECTOR = ".settings-warning-proceed"
WARNING_CANCEL_SELECTOR = ".settings-warning-cancel"
WARNING_OVERLAY_SELECTOR = ".settings-warning-overlay"
PAGE_ROWS_SELECTOR = "#settings-page .settings-rows button.row[data-section]"
PAGE_BACK_SELECTOR = "#settings-page .vhead button.back"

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
    """Click the real More-menu trigger, proceeding past the first-time warning
    dialog if it appears (already-acked sessions skip straight to open) --
    the realistic end-to-end path, not a direct ``.open()`` API bypass.

    Also waits for the slide-in CSS transition (``transform: translateX``,
    250ms) to settle before returning: raw ``page.mouse`` drag simulations
    (unlike ``.click()``) skip Playwright's actionability/stability wait, so
    a resize drag started mid-transition targets a handle that has already
    moved by the time the drag's mousemove events fire.
    """
    _click_settings_trigger(page)
    proceed = page.locator(WARNING_PROCEED_SELECTOR)
    try:
        expect(proceed).to_be_visible(timeout=2_000)
        proceed.click()
    except AssertionError:
        pass  # already acked this server session -- drawer opened directly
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
    """Click the first screen's *section* row; return its detail body.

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


def test_a_row_opens_its_detail_and_back_returns_to_the_first_screen(
    tmp_path, monkeypatch, chromium_browser
):
    """The first screen's five rows; a row opens its detail under ``< Settings``,
    which returns to the rows."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        with page.expect_request(lambda req: req.url.endswith("/api/settings")):
            _open_settings_drawer(page)
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(5, timeout=5_000)
        assert page.locator(".drawer-tab").count() == 0

        _open_section(page, "permissions")
        expect(page.locator("#settings-page .vhead .t-title")).to_have_text("Permissions")
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(0)

        page.click(PAGE_BACK_SELECTOR)
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(5, timeout=5_000)
        expect(page.locator("#settings-page .settings-detail")).to_have_count(0)
        page.close()


# ---------------------------------------------------------------------------
# Test 2: resize persists across reload
# ---------------------------------------------------------------------------


def test_resize_persists_width_across_reload(tmp_path, monkeypatch, chromium_browser):
    """Dragging the resize handle changes the width (persisted under the same
    ``osprey-drawer-width`` localStorage key as the old drawer.js); it
    survives a reload.
    """
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        _open_settings_drawer(page)

        drawer = page.locator(DRAWER_SELECTOR)
        initial_width = drawer.bounding_box()["width"]
        assert initial_width == pytest.approx(480, abs=1), (
            f"expected the default 480px web_terminal skin, got {initial_width}"
        )

        _drag_resize_handle(page, dx=-100)  # drag left -> widen
        widened_width = drawer.bounding_box()["width"]
        assert widened_width == pytest.approx(initial_width + 100, abs=2), (
            f"expected ~{initial_width + 100}px after the drag, got {widened_width}"
        )
        # The shared splitter persists a {size, collapsed} record under the same
        # legacy key -- a collapse has to remember what width to restore to.
        persisted = page.evaluate("JSON.parse(localStorage.getItem('osprey-drawer-width')).size")
        assert persisted == pytest.approx(round(widened_width), abs=1), (
            f"expected the drag to persist under the legacy 'osprey-drawer-width' key, "
            f"got {persisted!r}"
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
# Test 3: resize clamps to the 320px / 90vw bounds
# ---------------------------------------------------------------------------


def test_resize_clamps_to_bounds(tmp_path, monkeypatch, chromium_browser):
    """Dragging past either bound clamps to 320px (floor) or 90vw (ceiling)."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        _open_settings_drawer(page)
        drawer = page.locator(DRAWER_SELECTOR)

        # Drag far right (shrinking) well past the 320px floor.
        _drag_resize_handle(page, dx=1000)
        floor_width = drawer.bounding_box()["width"]
        assert floor_width == pytest.approx(320, abs=1), (
            f"expected the 320px floor, got {floor_width}"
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
# Test 6: closing resets the page; a reopen starts on the first screen
# ---------------------------------------------------------------------------


def test_reopening_rereads_settings_and_starts_on_the_first_screen(
    tmp_path, monkeypatch, chromium_browser
):
    """Closing on a detail resets the page: the reopen reads ``/api/settings``
    afresh and shows the first screen, not the detail it was closed on.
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
# Test 7: the Notes detail reads the memory listing
# ---------------------------------------------------------------------------


def _is_memory_listing(request) -> bool:
    return "/api/claude-memory" in request.url


def test_notes_detail_reads_the_memory_listing_and_reopen_rereads_it(
    tmp_path, monkeypatch, chromium_browser
):
    """Opening Notes fetches the listing; after a close, opening Notes again
    fetches it afresh rather than reusing the earlier gallery."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        requests: list[str] = []
        page.on("request", lambda req: requests.append(req.url))
        _goto(page, base_url)

        _open_settings_drawer(page)
        with page.expect_request(_is_memory_listing):
            _open_section(page, "notes")
        first_count = sum("/api/claude-memory" in u for u in requests)

        page.click(CLOSE_BTN_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)

        _open_settings_drawer(page)
        with page.expect_request(_is_memory_listing):
            _open_section(page, "notes")
        second_count = sum("/api/claude-memory" in u for u in requests)
        assert second_count > first_count, (
            "expected reopening Notes to fetch /api/claude-memory afresh"
        )
        page.close()


def test_a_listing_that_lands_after_close_leaves_the_gallery_unloaded(
    tmp_path, monkeypatch, chromium_browser
):
    """A close while the Notes listing is still in flight resets the page; the
    listing landing afterwards must not leave a loaded gallery behind, and
    opening Notes again fetches the listing again."""
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        held: list = []
        page.route(
            "**/api/claude-memory",
            lambda route: held.append(route) if not held else route.continue_(),
        )
        _goto(page, base_url)

        _open_settings_drawer(page)
        with page.expect_request(_is_memory_listing):
            _open_section(page, "notes")
        page.click(CLOSE_BTN_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)

        # The first listing lands only now, after the reset.
        assert held, "the first listing was never intercepted"
        held[0].continue_()
        expect(page.locator("#settings-page .memory-loading")).to_have_count(0)

        _open_settings_drawer(page)
        expect(page.locator(PAGE_ROWS_SELECTOR)).to_have_count(5, timeout=5_000)
        with page.expect_request(_is_memory_listing):
            _open_section(page, "notes")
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
# Test 9: web_terminal skin unchanged (480px, CRT glow, backdrop keyed off [open])
# ---------------------------------------------------------------------------


def test_skin_matches_web_terminal_480px_with_glow(tmp_path, monkeypatch, chromium_browser):
    """The web_terminal skin (480px width, ``::before`` CRT glow) is intact,
    and the shared backdrop keys off the canonical ``[open]`` attribute state
    (not a class), matching the A.3 ariel-migration retarget pattern.
    """
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        _open_settings_drawer(page)

        width = page.locator(DRAWER_SELECTOR).bounding_box()["width"]
        assert width == pytest.approx(480, abs=1), (
            f"expected the 480px web_terminal skin, got {width}"
        )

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
# Test 10: showSettingsWarning gates the drawer, once per server session
# ---------------------------------------------------------------------------


def test_settings_warning_gates_first_open_and_acks_for_session(
    tmp_path, monkeypatch, chromium_browser
):
    """First open shows the warning and the drawer never has `[open]` until
    Proceed; Cancel leaves it closed; Proceed opens it and acknowledges, so a
    later open in the same server session skips the dialog entirely.
    """
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        # First click: the warning dialog appears, drawer stays closed.
        _click_settings_trigger(page)
        overlay = page.locator(WARNING_OVERLAY_SELECTOR)
        expect(overlay).to_be_visible(timeout=5_000)
        expect(page.locator(".settings-warning-title")).to_have_text("Advanced Configuration Area")
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=2_000)

        # Cancel: dialog dismissed, drawer never opened.
        page.click(WARNING_CANCEL_SELECTOR)
        expect(overlay).not_to_be_visible(timeout=5_000)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=2_000)

        # Click again, this time Proceed: dialog dismissed, drawer opens, ack persisted.
        _click_settings_trigger(page)
        expect(overlay).to_be_visible(timeout=5_000)
        page.click(WARNING_PROCEED_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).to_have_attribute("open", "", timeout=5_000)

        page.click(CLOSE_BTN_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)

        # Same server session, reopen: no warning dialog this time.
        _click_settings_trigger(page)
        expect(page.locator(DRAWER_SELECTOR)).to_have_attribute("open", "", timeout=5_000)
        expect(overlay).not_to_be_visible()
        page.close()


# ---------------------------------------------------------------------------
# Test 12 (M1 regression pin): a rapid second click never spawns a second dialog
# ---------------------------------------------------------------------------


def test_settings_warning_double_click_yields_one_dialog(tmp_path, monkeypatch, chromium_browser):
    """Two rapid trigger clicks must show exactly one warning dialog -- pins
    the B.2 review's M1 fix (`warningGatePending`).

    Dispatches both clicks via a single ``page.evaluate()`` (two synchronous
    ``.click()`` calls in one JS turn) rather than two separate Playwright
    ``page.click()`` actions: once the first click's dialog is up, it is a
    full-screen overlay that legitimately covers the trigger, so a second
    *Playwright* click action would just get stuck retrying against real
    actionability semantics -- that isn't the race this test is after. Two
    native ``.click()`` calls back-to-back in one script guarantee both DOM
    click events fire before either handler's async continuation (or the
    resulting dialog) can interleave, which is precisely "rapid double
    click": JS's synchronous, in-dispatch-order event handling -- not network
    timing -- is what the `warningGatePending` fix relies on.
    """
    with _launch_web_terminal(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=VIEWPORT)
        _goto(page, base_url)

        # Open the More menu first so the row starts from its real visible
        # state; the two native clicks then fire back-to-back in one JS turn,
        # before the menu's own close can matter to the gate.
        page.click(MORE_BTN_SELECTOR)
        expect(page.locator(MORE_MENU_SELECTOR)).to_be_visible(timeout=2_000)
        page.evaluate(
            f"""() => {{
                const trigger = document.querySelector('{TRIGGER_SELECTOR}');
                trigger.click();
                trigger.click();
            }}"""
        )

        expect(page.locator(WARNING_OVERLAY_SELECTOR)).to_have_count(1, timeout=5_000)
        page.close()
