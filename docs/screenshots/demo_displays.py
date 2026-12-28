"""The two converted displays of the ``demo`` preset, as ``demo_displays`` shows them.

Each driver takes the web terminal's page, its Screens panel open, and opens one
display from the panel's *Demo* collection. It returns once the display is drawn
with live values.
"""

from __future__ import annotations

from typing import Any

from docs.screenshots.capture import ScreenshotSkip

#: The panel that shows the screens.
PANEL = "canopy"

#: The screen on view, without the browser and the tabs around it.
SCREEN = ".canopy-screen:visible"

#: The caQtDM display's strip chart spans five minutes and starts empty.
CHART_SPAN_MS = 300_000

_DRAWN_JS = "() => window.__canopy?.screenStatus === 'drawn'"


def open_phoebus(page: Any) -> None:
    """Open the storage ring RF display, converted from Phoebus."""
    _open(page, "Storage ring RF (Phoebus)", "storage-ring-rf")


def open_caqtdm(page: Any) -> None:
    """Open the storage ring vacuum display, converted from caQtDM, its chart full."""
    _open(page, "Storage ring vacuum (caQtDM)", "storage-ring-vacuum")
    page.wait_for_timeout(CHART_SPAN_MS)


def _open(page: Any, title: str, screen: str) -> None:
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    panel = page.wait_for_selector(
        f'iframe.panel-iframe[data-panel-id="{PANEL}"]', state="attached", timeout=60_000
    ).content_frame()
    try:
        panel.get_by_text(title, exact=True).first.click(timeout=60_000)
    except PlaywrightTimeout as exc:
        raise ScreenshotSkip(
            f"the Screens panel lists no {title!r}: it needs a CANOPY payload on the "
            "host (docs/README.md)"
        ) from exc
    # The browser folds away, so the screen has the panel's whole width.
    panel.get_by_role("button", name="Collapse screen browser").click()
    panel.locator(f'{SCREEN}[data-screen-id="{screen}"]').wait_for(timeout=30_000)
    panel.wait_for_function(_DRAWN_JS, timeout=60_000)
    page.wait_for_timeout(5_000)  # the first value of every channel
