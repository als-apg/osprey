"""Browser test: the ``settings_frame`` recipe captured end to end.

The recipe's own hub (the demo deployment built with change proposals, a request
waiting from another login and a change of the admin's own proposed) serves the
admin's terminal, and each view's driver takes a real page into its view through
the runner. Every view must be reached and written, with no script error on the
page.

Skips cleanly when the Chromium headless binary is not installed; it never downloads one.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from docs.screenshots import capture
from docs.screenshots.recipes import REGISTRY, SETTINGS_VIEWS

from tests._playwright import chromium_available

pytestmark = [pytest.mark.browser, pytest.mark.slow]


def test_every_settings_view_is_driven_and_written(tmp_path, monkeypatch) -> None:
    if not chromium_available():
        pytest.skip("Playwright Chromium is not installed")
    monkeypatch.setattr(capture, "output_dir", lambda: tmp_path)
    shot = next(s for s in REGISTRY if s.name == "settings_frame")
    errors: list[str] = []
    new_page = None

    def watched(browser):
        nonlocal new_page
        new_page = browser.new_page

        def opened(*args, **kwargs):
            page = new_page(*args, **kwargs)
            page.on("pageerror", lambda error: errors.append(str(error)))
            return page

        browser.new_page = opened
        return browser

    with capture.chromium_context() as browser:
        paths = capture._capture_hermetic_hub(watched(browser), replace(shot, themes=("light",)))

    assert paths == [tmp_path / f"{view}.png" for view in SETTINGS_VIEWS]
    assert all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in paths)
    assert errors == [], errors
