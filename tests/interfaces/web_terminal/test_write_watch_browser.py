"""Browser test: from a program's request to the person's answer and the stop.

One hub, the real V2 servers of the connectors' write stand, and a sign-in system that asks no
password. The person clicks in OSPREY, signs in and decides in the window that opens, and
OSPREY says what they decided.

Run:
    uv run pytest tests/interfaces/web_terminal/test_write_watch_browser.py -m browser -q

Skips cleanly when the chromium headless binary is not installed.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

import pytest

from osprey_connectors.v2.writer import Authorization
from osprey_connectors_tests.v2.write_stand import TOKEN, Stand, end
from tests.interfaces.web_terminal._posture_chip import (
    CHIP,
    POPOVER,
    TIMEOUT,
    chip_hub,
    settled_chip,
)
from tests.interfaces.web_terminal.test_write_watch import VARIABLE, ask

# without playwright, the chromium_browser fixture skips the suite
with suppress(ImportError):
    from playwright.sync_api import Browser, expect

pytestmark = [pytest.mark.browser, pytest.mark.slow]


def test_from_the_request_to_the_answer_and_the_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chromium_browser: Browser
) -> None:
    monkeypatch.setenv(VARIABLE, TOKEN)
    with Stand(tmp_path) as stand, ThreadPoolExecutor() as pool:
        server = {"url": stand.server_url, "auth": {"token_env": VARIABLE}}
        with chip_hub(tmp_path, monkeypatch, authorization_server=server) as (base_url, _app, _):
            page, _session = settled_chip(chromium_browser, base_url)
            waiting = page.locator(".sidebar-target-requests")
            expect(waiting).to_be_hidden()

            asking = ask(pool, stand.writer(), "a beam study")
            expect(waiting).to_contain_text("1 write request waiting", timeout=5000)
            toast = page.locator(".osprey-toast-host")
            expect(toast).to_contain_text("A program of yours asks to write: a beam study")
            # No style of the terminal's own may fade it before its time is up.
            expect(toast.locator(".osprey-toast")).to_have_css("animation-name", "osprey-toast-in")

            waiting.click()
            popover = page.locator(POPOVER)
            expect(popover).to_contain_text("asks for 1 channel, for 1 min")
            expect(popover).to_contain_text("MAGNET 0 to 1")
            expect(page.locator(CHIP)).to_have_attribute("aria-expanded", "true")

            with page.expect_popup() as opened:
                popover.get_by_role("button", name="Review and allow").click()
            window = opened.value
            assert window.evaluate("window.opener") is None
            window.get_by_role("link", name="Sign in").click()
            window.get_by_role("link", name="alice").click()
            expect(window.locator("form.card")).to_have_count(1)
            expect(window.locator("form.card")).to_contain_text("a beam study")
            window.get_by_role("button", name="Allow").click()
            expect(window.locator("body")).to_contain_text("You can close this window")
            window.close()

            assert isinstance(asking.result(30), Authorization)
            expect(toast).to_contain_text("Allowed by alice: a beam study", timeout=TIMEOUT)
            expect(waiting).to_be_hidden()
            if not popover.is_visible():  # the window that opened took the focus
                page.locator(CHIP).click()
            expect(popover).to_contain_text("allowed by alice")

            popover.get_by_role("button", name="Stop all writes").click()
            expect(popover.locator(".wa-held")).to_have_count(0, timeout=TIMEOUT)

            end(stand.server)
            expect(popover).to_contain_text("The write requests are not known", timeout=TIMEOUT)
            popover.get_by_role("button", name="Stop all writes").click()
            expect(popover).to_contain_text("Writes may NOT be stopped", timeout=20000)
