"""The Logbook says it is loading before anything of it is built.

Nothing of the screen is drawn until the capabilities answer, so a slow
answer used to leave three empty panes. The capabilities request is held by
the browser here, which keeps that moment on view.

Run:
    uv run pytest tests/interfaces/ariel/test_boot_loading.py -m browser -v
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.interfaces._launchers import launch_ariel

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.sync_api import Browser, Route

pytestmark = [pytest.mark.browser, pytest.mark.slow]


def test_the_list_pane_shows_loading_while_capabilities_are_awaited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chromium_browser: Browser
) -> None:
    held: list[Route] = []
    with launch_ariel(tmp_path, monkeypatch) as url:
        page = chromium_browser.new_page()
        try:
            page.route("**/api/capabilities", lambda route: held.append(route))
            # The subject is what the page shows before it is ready.
            page.goto(url, wait_until="domcontentloaded")  # page-ready: the state before it

            state = page.locator("#ariel-list > .osprey-loading.osprey-state")
            state.wait_for(state="visible", timeout=10_000)
            assert state.inner_text().strip() == "Loading entries"

            for route in held:
                route.continue_()
            # The list builds itself over the placeholder: one pane, one state.
            page.locator("#ariel-list-body").wait_for(state="attached", timeout=10_000)
            assert page.locator("#ariel-list > .osprey-loading").count() == 0
        finally:
            page.close()
