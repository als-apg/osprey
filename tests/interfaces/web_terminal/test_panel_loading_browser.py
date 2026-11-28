"""Browser tests: the loading indicator of a panel tile, end to end.

A panel's tile shows that it is loading from the moment its frame is created
until the panel says it can be driven (``panel-loading.js``). The steps and
their timers are pinned in ``panel-loading.test.mjs``; what only a real
browser can show is pinned here:

  * the real frame, its real document and the real message a panel's
    ``page-ready.js`` posts to the terminal drive the indicator through its
    steps, on a page the terminal proxies;
  * a page that is parsed and on view is uncovered while its ``load`` event
    is still held back by an image that has not arrived;
  * the indicator sits over the tile body, takes no pointer event, and its
    bar is the start-up screen's bar: same height, same colours, same sweep;
  * a page that never arrives hands the tile to the not-answering notice,
    and the two are never on the tile together;
  * a reload of the panel runs the indicator again.

The panel's backend is a stub whose page, one image in it and its first data
are each held behind a gate, so every step is on screen for as long as the test needs it.
The waits are the indicator's own (0.4 s, 8 s, 15 s): faking the page clock
would also fake the dock's timers.

Run:
    uv run pytest tests/interfaces/web_terminal/test_panel_loading_browser.py -q

Skips cleanly when the chromium headless binary is not installed.
"""

from __future__ import annotations

import re
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from osprey.interfaces._serving import run_app_server
from tests.interfaces._browser import open_hub_page
from tests.interfaces._hub import hub_app
from tests.interfaces._panel_launch import UNSERVED, publish_artifact_url

try:
    from playwright.sync_api import Page, expect

    _PLAYWRIGHT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PLAYWRIGHT_AVAILABLE = False

pytestmark = [pytest.mark.browser, pytest.mark.slow]

SLOW_TEXT = "Still loading. This is taking longer than usual."

# A late page, as the panel rules ask for one: ``pending`` in the markup, the
# page-ready writer first, and ``markPageReady()`` once the first data is in.
# The writer is the terminal's own file, so the message it posts is the real one.
_PANEL_HTML = b"""<!doctype html>
<html data-page-ready="pending"><head>
<script type="module" src="/design-system/js/page-ready.js"></script>
<script type="module">
  import { markPageReady } from '/design-system/js/page-ready.js';
  const rows = document.getElementById('rows');
  await fetch('first-data');
  rows.textContent = 'first data';
  markPageReady();
</script>
</head><body style="margin:0;font:14px sans-serif;color:#888">
<p id="layout" style="margin:16px">Slow panel layout</p><p id="rows" style="margin:16px"></p>
<img src="held-image" alt="" width="1" height="1">
<button id="under" style="position:fixed;inset:40% 40%" onclick="this.dataset.hit='1'">Under</button>
</body></html>"""


_PIXEL = (
    b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00"
    b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
)


class _Gates:
    """The stub's gates: the page itself, an image in it, and the page's first data."""

    def __init__(self) -> None:
        self.page = threading.Event()
        self.image = threading.Event()
        self.data = threading.Event()

    def open(self) -> None:
        self.page.set()
        self.image.set()
        self.data.set()


@contextmanager
def _slow_panel_backend(gates: _Gates):
    """Serve the panel page once ``gates.page`` opens, its data once ``gates.data`` does."""

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/first-data"):
                gates.data.wait(timeout=60)
                body, kind = b"{}", "application/json"
            elif self.path.startswith("/held-image"):
                gates.image.wait(timeout=60)
                body, kind = _PIXEL, "image/gif"
            else:
                gates.page.wait(timeout=60)
                body, kind = _PANEL_HTML, "text/html"
            try:
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:  # the browser gave up on a held request
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        gates.open()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextmanager
def _hub_with_slow_panel(tmp_path, gates: _Gates):
    """A live terminal with one config-defined (first-party) panel, ``slow``."""
    workspace = tmp_path / "_agent_data"
    workspace.mkdir()
    with _slow_panel_backend(gates) as backend_url:
        panel = {
            "id": "slow",
            "label": "SLOW",
            "url": backend_url,
            "healthEndpoint": None,
            "path": "/",
            "configDefined": True,
        }
        with hub_app(
            workspace,
            enabled_panels={"artifacts"},
            custom_panels=[panel],
            launch=publish_artifact_url(UNSERVED),
        ) as app:
            with run_app_server(app) as base_url:
                app.state.visible_panels = ["artifacts", "slow"]
                yield base_url


def _open_slow_panel(page: Page) -> None:
    """Click the panel's sidebar row: its frame is created at this moment."""
    row = page.locator('button.panel-rail-button[data-panel-id="slow"]:not(.disabled)')
    expect(row).to_have_count(1, timeout=15_000)
    row.click()


def _indicator(page: Page):
    return page.locator('.tile-notice[data-panel="slow"] > .tile-loading')


def _frame(page: Page):
    return page.locator('.dock-iframe-overlay iframe[data-panel-id="slow"]')


def test_tile_shows_the_load_until_the_panel_reports(tmp_path, chromium_browser):
    """Bar at once; mark and text on a blank tile; bar alone over the panel; gone."""
    gates = _Gates()
    with _hub_with_slow_panel(tmp_path, gates) as base_url:
        page = open_hub_page(chromium_browser, base_url)

        # The start-up screen's bar, measured before the tile's for comparison.
        boot_bar = page.evaluate(
            """() => {
              const bar = document.querySelector('#boot-veil [data-boot-bar]');
              const probe = bar.cloneNode();
              probe.removeAttribute('data-progress');
              document.body.append(probe);
              const cs = getComputedStyle(probe), sweep = getComputedStyle(probe, '::after');
              const look = { height: cs.height, fill: sweep.backgroundColor,
                animation: sweep.animationName, duration: sweep.animationDuration,
                timing: sweep.animationTimingFunction, count: sweep.animationIterationCount };
              probe.remove();
              return look;
            }"""
        )
        assert boot_bar["height"] == "2px", boot_bar
        assert boot_bar["animation"] == "osprey-loading-sweep", boot_bar

        _open_slow_panel(page)

        # 1. The bar is there with the frame; the tile says nothing yet.
        indicator = _indicator(page)
        expect(indicator).to_have_attribute("data-phase", "blank", timeout=5_000)
        bar = indicator.locator(".tile-loading-bar")
        expect(bar).to_be_visible()
        frame = _frame(page)
        expect(frame).to_have_attribute("aria-busy", "true")

        # 2. Still blank after 0.4 s: the mark and the text, centred on the tile.
        veil = indicator.locator(".tile-loading-veil")
        expect(veil).to_be_visible(timeout=3_000)
        expect(veil.locator(".osprey-loading-text")).to_have_text("Loading Slow")
        expect(veil.locator(".osprey-loading-mark")).to_be_visible()

        ibox, fbox, bbox = indicator.bounding_box(), frame.bounding_box(), bar.bounding_box()
        assert ibox is not None and fbox is not None and bbox is not None
        for key in ("x", "y", "width", "height"):
            assert abs(ibox[key] - fbox[key]) <= 1, (key, ibox, fbox)
        # The bar is the top edge of the tile body, edge to edge.
        assert abs(bbox["y"] - fbox["y"]) <= 1 and abs(bbox["width"] - fbox["width"]) <= 1, bbox

        tile_bar = bar.evaluate(
            """(el) => { const cs = getComputedStyle(el), sweep = getComputedStyle(el, '::after');
              return { height: cs.height, fill: sweep.backgroundColor,
                animation: sweep.animationName, duration: sweep.animationDuration,
                timing: sweep.animationTimingFunction, count: sweep.animationIterationCount,
                pointer: cs.pointerEvents }; }"""
        )
        assert tile_bar.pop("pointer") == "none", tile_bar
        assert tile_bar == boot_bar, (tile_bar, boot_bar)

        # 3. The document arrives and is parsed: mark and text go, the bar stays
        #    over the panel. Its image is still held, so the frame has not
        #    fired `load`; the page is on view all the same.
        gates.page.set()
        expect(indicator).to_have_attribute("data-phase", "painted", timeout=10_000)
        expect(veil).to_be_hidden(timeout=3_000)
        expect(bar).to_be_visible()
        expect(frame).not_to_have_class(re.compile(r"\bloaded\b"))
        panel = page.frame_locator('.dock-iframe-overlay iframe[data-panel-id="slow"]')
        expect(panel.locator("#layout")).to_be_visible()
        expect(panel.locator("#rows")).to_have_text("")
        expect(frame).to_have_attribute("aria-busy", "true")
        gates.image.set()
        expect(frame).to_have_class(re.compile(r"\bloaded\b"), timeout=10_000)
        expect(indicator).to_have_attribute("data-phase", "painted")

        # The indicator never takes a click meant for the panel under it.
        under = panel.locator("#under")
        ubox = under.bounding_box()
        assert ubox is not None
        page.mouse.click(ubox["x"] + ubox["width"] / 2, ubox["y"] + ubox["height"] / 2)
        expect(under).to_have_attribute("data-hit", "1")

        # 4. Past eight seconds with no first data: still the bar alone. The
        #    slow line is for a blank tile, never drawn over a page on view.
        page.wait_for_timeout(8_500)
        slow = indicator.locator(".tile-loading-slow")
        expect(slow).to_be_hidden()
        expect(slow).to_have_text("")
        expect(bar).to_be_visible()
        expect(page.locator('.tile-notice[data-panel="slow"][data-unreachable]')).to_have_count(0)

        # 5. First data: page-ready.js tells the terminal, and the indicator goes.
        gates.data.set()
        expect(panel.locator("#rows")).to_have_text("first data", timeout=10_000)
        expect(_indicator(page)).to_have_count(0, timeout=5_000)
        expect(frame).not_to_have_attribute("aria-busy", "true")

        # Closing the tile and opening the panel again shows the live frame: no indicator.
        page.locator('.tile-tab[aria-label="Slow"] .tile-tab-close').click()
        expect(frame).to_be_hidden(timeout=5_000)
        page.locator('button.panel-rail-button[data-panel-id="slow"]').click()
        expect(frame).to_be_visible(timeout=5_000)
        page.wait_for_timeout(600)
        expect(page.locator(".tile-loading")).to_have_count(0)

        # A reload runs it again, to the same end.
        gates.data.clear()
        page.evaluate("async () => (await import('/static/js/dock-iframe.js')).reloadPanel('slow')")
        expect(_indicator(page)).to_have_attribute("data-phase", "painted", timeout=10_000)
        expect(_indicator(page).locator(".tile-loading-bar")).to_be_visible()
        gates.data.set()
        expect(_indicator(page)).to_have_count(0, timeout=10_000)

        page.close()


def test_a_page_that_never_arrives_hands_the_tile_to_the_notice(tmp_path, chromium_browser):
    """At 15 s the not-answering notice replaces the indicator, slow line included."""
    gates = _Gates()
    with _hub_with_slow_panel(tmp_path, gates) as base_url:
        page = open_hub_page(chromium_browser, base_url)
        _open_slow_panel(page)

        indicator = _indicator(page)
        slow = indicator.locator(".tile-loading-slow")
        expect(slow).to_be_visible(timeout=12_000)
        expect(slow).to_have_text(SLOW_TEXT)

        notice = page.locator('.tile-notice[data-panel="slow"][data-unreachable]')
        expect(notice).to_be_visible(timeout=12_000)
        expect(notice.locator(".tile-notice-text")).to_contain_text("Backend not answering")
        expect(page.locator(".tile-loading")).to_have_count(0)
        expect(_frame(page)).not_to_have_attribute("aria-busy", "true")

        # The page arrives after all: the notice clears and no indicator returns.
        gates.open()
        expect(page.locator(".tile-notice[data-unreachable]")).to_have_count(0, timeout=15_000)
        expect(page.locator(".tile-loading")).to_have_count(0)

        page.close()
