"""Browser Playwright suite for ``<osprey-drawer>``: base behavior + dialog a11y.

Exercises the shared drawer component
(``design_system/static/js/components/osprey-drawer.js``) against a real
consumer with no opt-in features: ARIEL's Status drawer. Covers: custom-element
upgrade; open/close via trigger, close-button, backdrop click and Escape;
single-active exclusivity; and the dialog accessibility contract (focus
enter/trap/restore, `role`/`aria-modal`/`aria-labelledby`, background
`inert`). web_terminal's superset (resizable, the unsaved-changes guard) has
its own suite, ``tests/interfaces/web_terminal/test_osprey_drawer.py``. The
one resizable contract proven here is the width-storage split between hosts:
two stand-in resizable drawers added to the same ARIEL page, one with the
``width-key`` attribute and one without, show that a host with its own key
neither reads nor writes the shared ``osprey-drawer-width`` and takes its
bounds from its own custom properties, while a host without it behaves
exactly as every resizable drawer always has.

Placement rationale: the component itself lives under ``design_system``, and
this package already owns the pattern for browser-proving design-system
modules against a live consumer app (see ``test_behavioral.py`` for
``theme-manager.js``); ARIEL here plays the same "real consumer, driven live"
role that the hub does there.

Launches through ``test_load_smokes.py``'s ``launch_ariel``: a real uvicorn
ARIEL server on a free port, monkeypatched into an empty ``tmp_path``, and a
real chromium page via the shared ``chromium_browser`` fixture. Opening the
drawer loads the service status; the suite answers that request with an error,
so the drawer body holds the error state, which carries no focusable element
and keeps the drawer's focusable set to its close and Refresh buttons.

Run:
    .venv/bin/pytest tests/interfaces/design_system/test_osprey_drawer.py -v

Skips cleanly when the chromium headless binary is not installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.interfaces._browser import assert_page_loads_clean, wait_for_page_ready
from tests.interfaces._launchers import launch_ariel

if TYPE_CHECKING:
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

# `<osprey-drawer>` installs a document-wide delegated trigger; ARIEL's page has
# no control carrying it, so _open_status_drawer adds one.
TRIGGER_SELECTOR = '[data-drawer="status-drawer"]'
DRAWER_SELECTOR = "#status-drawer"
BACKDROP_SELECTOR = "#drawer-backdrop"
CLOSE_BTN_SELECTOR = "#status-drawer .drawer-close-btn"
# Last focusable descendant in DOM order (see the drawer markup in
# ariel/static/index.html): the Refresh button. The status body below it holds
# the error state _open_status_drawer arranges, which has nothing focusable.
LAST_FOCUSABLE_SELECTOR = "#refresh-status"


def _fail_status_requests(page: Page) -> None:
    """Answer the drawer's status load with an error, so its body is static."""
    page.route("**/api/status", lambda route: route.fulfill(status=503, json={"detail": "down"}))


def _open_status_drawer(page: Page) -> None:
    """Add a trigger for the drawer, click it, await the drawer."""
    page.evaluate(
        """() => {
            const trigger = document.createElement('button');
            trigger.textContent = 'Status';
            trigger.dataset.drawer = 'status-drawer';
            trigger.style.position = 'fixed';
            trigger.style.top = '0';
            trigger.style.left = '0';
            document.body.append(trigger);
        }"""
    )
    page.click(TRIGGER_SELECTOR)
    expect(page.locator(DRAWER_SELECTOR)).to_have_attribute("open", "", timeout=5_000)


# ---------------------------------------------------------------------------
# Test 1: custom-element upgrade + clean load
# ---------------------------------------------------------------------------


def test_custom_element_upgrades_and_page_loads_clean(tmp_path, monkeypatch, chromium_browser):
    """``status-drawer`` upgrades to the real class; the page loads with no error."""
    with launch_ariel(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page()
        assert_page_loads_clean(page, base_url)

        is_upgraded = page.evaluate(
            """() => {
                const el = document.getElementById('status-drawer');
                const ctor = customElements.get('osprey-drawer');
                return !!el && !!ctor && el instanceof ctor;
            }"""
        )
        assert is_upgraded, "status-drawer did not upgrade to the osprey-drawer class"
        page.close()


# ---------------------------------------------------------------------------
# Test 2: open via trigger, close via close button
# ---------------------------------------------------------------------------


def test_open_via_trigger_and_close_via_close_button(tmp_path, monkeypatch, chromium_browser):
    """A drawer trigger opens the drawer; the close button closes it."""
    with launch_ariel(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page()
        _fail_status_requests(page)
        page.goto(base_url, wait_until="domcontentloaded")
        wait_for_page_ready(page)

        _open_status_drawer(page)

        page.click(CLOSE_BTN_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)
        page.close()


# ---------------------------------------------------------------------------
# Test 3: close via backdrop click
# ---------------------------------------------------------------------------


def test_close_via_backdrop_click(tmp_path, monkeypatch, chromium_browser):
    """Clicking the shared backdrop closes the open drawer."""
    with launch_ariel(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page()
        _fail_status_requests(page)
        page.goto(base_url, wait_until="domcontentloaded")
        wait_for_page_ready(page)

        _open_status_drawer(page)

        # Click a corner of the full-viewport backdrop clearly outside the
        # right-anchored 560px drawer, so the click actually lands on the
        # backdrop rather than the drawer sitting above it in stacking order.
        page.locator(BACKDROP_SELECTOR).click(position={"x": 10, "y": 10})
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)
        expect(page.locator(BACKDROP_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)
        page.close()


# ---------------------------------------------------------------------------
# Test 4: close via Escape
# ---------------------------------------------------------------------------


def test_close_via_escape_key(tmp_path, monkeypatch, chromium_browser):
    """Pressing Escape while a drawer is open closes it."""
    with launch_ariel(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page()
        _fail_status_requests(page)
        page.goto(base_url, wait_until="domcontentloaded")
        wait_for_page_ready(page)

        _open_status_drawer(page)

        page.keyboard.press("Escape")
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)
        page.close()


# ---------------------------------------------------------------------------
# Test 5: single-active exclusivity
# ---------------------------------------------------------------------------


def test_single_active_exclusivity(tmp_path, monkeypatch, chromium_browser):
    """Opening a second drawer closes any other open drawer (module-level exclusivity)."""
    with launch_ariel(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page()
        _fail_status_requests(page)
        page.goto(base_url, wait_until="domcontentloaded")
        wait_for_page_ready(page)

        _open_status_drawer(page)

        # Inject a second, independent <osprey-drawer> and open it
        # programmatically — proves exclusivity holds for any drawer pair,
        # not just a hardcoded second instance in the page's own markup.
        page.evaluate(
            """() => {
                const el = document.createElement('osprey-drawer');
                el.id = 'second-drawer';
                document.body.appendChild(el);
                el.open();
            }"""
        )

        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)
        expect(page.locator("#second-drawer")).to_have_attribute("open", "", timeout=5_000)
        page.close()


# ---------------------------------------------------------------------------
# Test 6: focus enters, is trapped, and is restored on close
# ---------------------------------------------------------------------------


def test_focus_enters_traps_and_restores_on_close(tmp_path, monkeypatch, chromium_browser):
    """Opening moves focus in and traps Tab; closing restores focus to the trigger."""
    with launch_ariel(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page()
        _fail_status_requests(page)
        page.goto(base_url, wait_until="domcontentloaded")
        wait_for_page_ready(page)

        _open_status_drawer(page)

        # Focus enters: the first focusable descendant is the close button.
        expect(page.locator(CLOSE_BTN_SELECTOR)).to_be_focused(timeout=5_000)

        # Shift+Tab from the first focusable wraps to the last.
        page.keyboard.press("Shift+Tab")
        expect(page.locator(LAST_FOCUSABLE_SELECTOR)).to_be_focused(timeout=5_000)

        # Tab from the last focusable wraps forward back to the first.
        page.keyboard.press("Tab")
        expect(page.locator(CLOSE_BTN_SELECTOR)).to_be_focused(timeout=5_000)

        # Closing restores focus to the trigger that opened the drawer.
        page.click(CLOSE_BTN_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)
        expect(page.locator(TRIGGER_SELECTOR)).to_be_focused(timeout=5_000)
        page.close()


# ---------------------------------------------------------------------------
# Test 7: dialog ARIA semantics
# ---------------------------------------------------------------------------


def test_dialog_aria_semantics(tmp_path, monkeypatch, chromium_browser):
    """The open drawer exposes role=dialog/aria-modal and a resolvable accessible name."""
    with launch_ariel(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page()
        _fail_status_requests(page)
        page.goto(base_url, wait_until="domcontentloaded")
        wait_for_page_ready(page)

        _open_status_drawer(page)

        drawer = page.locator(DRAWER_SELECTOR)
        expect(drawer).to_have_attribute("role", "dialog")
        expect(drawer).to_have_attribute("aria-modal", "true")
        expect(drawer).to_have_attribute("tabindex", "-1")

        labelledby = drawer.get_attribute("aria-labelledby")
        assert labelledby, "expected aria-labelledby to resolve to the drawer's title"
        title_text = page.evaluate(
            "(id) => document.getElementById(id)?.textContent?.trim()", labelledby
        )
        assert title_text == "System Status", (
            f"aria-labelledby resolved to unexpected text: {title_text!r}"
        )
        page.close()


# ---------------------------------------------------------------------------
# Test 8: background inert while open, including pre-existing overlays
# ---------------------------------------------------------------------------


# A one-pixel PNG: the lightbox only needs an image response, not a picture.
_PIXEL_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c63f8cfc0f01f0005000201e221bc33"
    "0000000049454e44ae426082"
)
_ENTRY_ID = "E-LIGHTBOX"
_ATTACHMENT_ID = "A-LIGHTBOX"


def _route_entry_with_picture(page: Page) -> None:
    """Serve one entry with one viewable picture, and the picture itself."""
    entry = {
        "entry_id": _ENTRY_ID,
        "source_system": "test",
        "timestamp": "2026-01-01T12:00:00Z",
        "author": "tester",
        "subject": "Entry with a picture",
        "raw_text": "See the attached picture.",
        "attachments": [
            {
                "attachment_id": _ATTACHMENT_ID,
                "filename": "beam.png",
                "type": "image/png",
                "viewable": True,
                "display_url": f"/attachments/{_ATTACHMENT_ID}",
            }
        ],
        "keywords": [],
        "metadata": {},
    }
    page.route(f"**/api/entries/{_ENTRY_ID}", lambda route: route.fulfill(json=entry))
    page.route(
        f"**/attachments/{_ATTACHMENT_ID}",
        lambda route: route.fulfill(body=_PIXEL_PNG, content_type="image/png"),
    )


def test_background_inert_while_open_including_preexisting_modal(
    tmp_path, monkeypatch, chromium_browser
):
    """While the drawer is open, every other top-level body child is inert.

    Includes ariel's image lightbox, a pre-existing top-level overlay that is
    not a drawer — intended dialog semantics (only one modal-like surface may
    be interactive at a time), confirmed during the component's A.2 review.
    ``osprey-drawer`` never inerts another drawer, so the overlay has to be a
    plain body child. The lightbox (z-index 10000) covers the header, so the
    drawer is opened through the store rather than a click that would land on
    the scrim and dismiss the lightbox.
    """
    with launch_ariel(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page()
        _fail_status_requests(page)
        _route_entry_with_picture(page)
        page.goto(
            f"{base_url}/#entry?id={_ENTRY_ID}&attachment={_ATTACHMENT_ID}",
            wait_until="domcontentloaded",
        )
        wait_for_page_ready(page)

        lightbox = page.locator("#image-lightbox")
        expect(lightbox).to_be_visible(timeout=10_000)

        page.evaluate("import('/static/js/store.js').then(m => m.setState({ drawer: 'status' }))")
        expect(page.locator(DRAWER_SELECTOR)).to_have_attribute("open", "", timeout=5_000)

        app_container = page.locator(".app-container")
        expect(app_container).to_have_attribute("inert", "", timeout=5_000)
        expect(app_container).to_have_attribute("aria-hidden", "true")
        expect(lightbox).to_have_attribute("inert", "", timeout=5_000)
        expect(lightbox).to_have_attribute("aria-hidden", "true")

        page.click(CLOSE_BTN_SELECTOR)
        expect(page.locator(DRAWER_SELECTOR)).not_to_have_attribute("open", "", timeout=5_000)
        expect(app_container).not_to_have_attribute("inert", "", timeout=5_000)
        expect(lightbox).not_to_have_attribute("inert", "", timeout=5_000)
        expect(lightbox).not_to_have_attribute("aria-hidden", "true")
        page.close()


# ---------------------------------------------------------------------------
# Width storage: `width-key` hosts against the shared `osprey-drawer-width`
# ---------------------------------------------------------------------------

SHARED_WIDTH_KEY = "osprey-drawer-width"
OWN_WIDTH_KEY = "test-own-drawer-width"
#: The width the shared key holds in every test below; neither drawer's own
#: stylesheet width, so a drawer showing it has read the shared key.
SHARED_WIDTH_PX = 480
#: Wide enough that the shared 90vw ceiling (1152px) sits well clear of the
#: own-key host's 70vw one (896px).
WIDTH_VIEWPORT = {"width": 1280, "height": 800}

#: The own-key host's stylesheet: its opening width and its three bounds, in
#: both units the attribute accepts.
_OWN_DRAWER_CSS = """
    #own-drawer, #shared-drawer {
        position: fixed; top: 0; right: 0; height: 100vh;
        z-index: var(--z-modal);
        background: var(--bg-primary, #fff);
    }
    #own-drawer {
        width: 700px;
        --osprey-drawer-width-min: 500px;
        --osprey-drawer-width-max: 70vw;
        --osprey-drawer-width-collapsed: 560px;
    }
    #shared-drawer { width: 400px; }
    .test-handle {
        position: absolute; top: 0; left: -3px; width: 6px; height: 100%;
    }
"""


def _add_resizable_drawers(page: Page) -> None:
    """Add two closed resizable drawers: one with ``width-key``, one without."""
    page.evaluate(
        """([css, ownKey]) => {
            const style = document.createElement('style');
            style.textContent = css;
            document.head.append(style);
            const make = (id, key) => {
                const drawer = document.createElement('osprey-drawer');
                drawer.id = id;
                drawer.setAttribute('resizable', '');
                if (key !== null) drawer.setAttribute('width-key', key);
                drawer.innerHTML =
                    '<div class="drawer-resize-handle osprey-splitter test-handle"'
                    + ' role="separator" aria-orientation="vertical" tabindex="0"></div>'
                    + `<h2 class="drawer-title">${id}</h2>`
                    + '<button class="drawer-close-btn" type="button">Close</button>';
                document.body.append(drawer);
            };
            make('own-drawer', ownKey);
            make('shared-drawer', null);
        }""",
        [_OWN_DRAWER_CSS, OWN_WIDTH_KEY],
    )


def _open_drawer(page: Page, drawer_id: str) -> None:
    page.evaluate("(id) => document.getElementById(id).open()", drawer_id)
    expect(page.locator(f"#{drawer_id}")).to_have_attribute("open", "", timeout=5_000)


def _close_drawer(page: Page, drawer_id: str) -> None:
    page.evaluate("(id) => document.getElementById(id).close()", drawer_id)
    expect(page.locator(f"#{drawer_id}")).not_to_have_attribute("open", "", timeout=5_000)


def _width(page: Page, drawer_id: str) -> float:
    return page.evaluate(
        "(id) => document.getElementById(id).getBoundingClientRect().width", drawer_id
    )


def _drag(page: Page, drawer_id: str, dx: int) -> None:
    """Drag the drawer's handle by ``dx`` px; negative widens (right-anchored)."""
    box = page.locator(f"#{drawer_id} .drawer-resize-handle").bounding_box()
    assert box is not None, "resize handle has no bounding box -- is it rendered?"
    x = box["x"] + box["width"] / 2
    y = box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx / 2, y)
    page.mouse.move(x + dx, y)
    page.mouse.up()


def _stored(page: Page, key: str) -> str | None:
    return page.evaluate("(key) => localStorage.getItem(key)", key)


def _seed_shared_width(page: Page, base_url: str) -> str:
    """Load ARIEL with the shared key holding 480px; return the stored string."""
    page.goto(base_url, wait_until="domcontentloaded")
    wait_for_page_ready(page)
    seeded = f'{{"size":{SHARED_WIDTH_PX},"collapsed":false}}'
    page.evaluate(
        "([key, value]) => { localStorage.clear(); localStorage.setItem(key, value); }",
        [SHARED_WIDTH_KEY, seeded],
    )
    page.reload(wait_until="domcontentloaded")
    wait_for_page_ready(page)
    _add_resizable_drawers(page)
    return seeded


def test_width_key_host_opens_at_its_own_width_and_never_writes_the_shared_key(
    tmp_path, monkeypatch, chromium_browser
):
    """S2-M1: a ``width-key`` host ignores the shared 480px and keeps its own record.

    It opens at its stylesheet width although ``osprey-drawer-width`` holds
    480, its drag lands under its own key and leaves the shared key exactly as
    seeded, and its next open (after a reload) restores its own width.
    """
    with launch_ariel(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=WIDTH_VIEWPORT)
        _fail_status_requests(page)
        seeded = _seed_shared_width(page, base_url)

        _open_drawer(page, "own-drawer")
        assert _width(page, "own-drawer") == 700

        _drag(page, "own-drawer", -100)
        assert _width(page, "own-drawer") == pytest.approx(800, abs=2)
        assert _stored(page, SHARED_WIDTH_KEY) == seeded
        own = page.evaluate("(key) => JSON.parse(localStorage.getItem(key))", OWN_WIDTH_KEY)
        assert own["size"] == pytest.approx(800, abs=2)
        assert own["collapsed"] is False

        page.reload(wait_until="domcontentloaded")
        wait_for_page_ready(page)
        _add_resizable_drawers(page)
        _open_drawer(page, "own-drawer")
        assert _width(page, "own-drawer") == pytest.approx(800, abs=2)
        assert _stored(page, SHARED_WIDTH_KEY) == seeded
        page.close()


def test_width_key_host_takes_its_bounds_from_its_custom_properties(
    tmp_path, monkeypatch, chromium_browser
):
    """The host's min (px), max (vw) and collapsed width replace the shared ones."""
    with launch_ariel(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=WIDTH_VIEWPORT)
        _fail_status_requests(page)
        seeded = _seed_shared_width(page, base_url)
        _open_drawer(page, "own-drawer")
        handle = page.locator("#own-drawer .drawer-resize-handle")

        _drag(page, "own-drawer", 600)
        assert _width(page, "own-drawer") == 500
        expect(handle).to_have_attribute("aria-valuemin", "500")

        _drag(page, "own-drawer", -900)
        assert _width(page, "own-drawer") == 896
        expect(handle).to_have_attribute("aria-valuemax", "896")

        handle.focus()
        page.keyboard.press("Enter")
        assert _width(page, "own-drawer") == 560
        page.keyboard.press("Enter")
        assert _width(page, "own-drawer") == 896
        assert _stored(page, SHARED_WIDTH_KEY) == seeded
        page.close()


def test_host_without_width_key_keeps_the_shared_width_and_bounds(
    tmp_path, monkeypatch, chromium_browser
):
    """No attribute: the shared key is read and written, 320px / 90vw bound it.

    It also leaves the ``width-key`` host's record alone, the other half of
    "never another drawer's width".
    """
    with launch_ariel(tmp_path, monkeypatch) as base_url:
        page = chromium_browser.new_page(viewport=WIDTH_VIEWPORT)
        _fail_status_requests(page)
        _seed_shared_width(page, base_url)

        _open_drawer(page, "shared-drawer")
        assert _width(page, "shared-drawer") == SHARED_WIDTH_PX

        _drag(page, "shared-drawer", 600)
        assert _width(page, "shared-drawer") == 320
        _drag(page, "shared-drawer", -1200)
        assert _width(page, "shared-drawer") == 1152
        shared = page.evaluate("(key) => JSON.parse(localStorage.getItem(key))", SHARED_WIDTH_KEY)
        assert shared["size"] == 1152
        assert _stored(page, OWN_WIDTH_KEY) is None

        page.locator("#shared-drawer .drawer-resize-handle").focus()
        page.keyboard.press("Enter")
        assert _width(page, "shared-drawer") == 320
        _close_drawer(page, "shared-drawer")

        _open_drawer(page, "own-drawer")
        assert _width(page, "own-drawer") == 700
        page.close()
