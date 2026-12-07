"""Browser test: the tour invite is answered once, in a real page.

Under the default ``once`` policy the invite card opens a short while after
every page load until this browser has answered it. The card sits on a scrim
that takes every click, so an invite that comes back is not a repeated offer
but a shell the operator cannot use until they answer it again. What is pinned
here is the whole life of one answer: Skip or Take the tour, then a new
session, then a reload — the card stays away and the shell takes clicks — and
that the answer belongs to the user who gave it, not to the browser profile
two users of one multi-user origin share.

Every other browser suite runs with the invite seeded away
(``conftest._DISMISS_TOUR``); these pages opt back in with
``conftest.OFFER_TOUR``.

Run:
    uv run pytest tests/interfaces/web_terminal/test_tour_invite_browser.py -m browser -v

Skips cleanly when the chromium headless binary is not installed.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.interfaces._browser import wait_for_page_ready, wait_for_pointer
from tests.interfaces.conftest import OFFER_TOUR
from tests.interfaces.web_terminal._chat_server import live_chat_server

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page

try:
    from playwright.sync_api import expect

    _PLAYWRIGHT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PLAYWRIGHT_AVAILABLE = False

pytestmark = [pytest.mark.browser, pytest.mark.slow]

_CARD = ".tour-card"
_INVITE_TITLE = "New here?"

_TOUR_JS = (
    Path(__file__).resolve().parents[3] / "src/osprey/interfaces/web_terminal/static/js/tour.js"
)


def _read_invite_delay_ms() -> int:
    """The delay tour.js waits after start-up before it opens the invite."""
    match = re.search(r"INVITE_DELAY_MS = (\d+);", _TOUR_JS.read_text(encoding="utf-8"))
    assert match, f"INVITE_DELAY_MS not found in {_TOUR_JS}"
    return int(match.group(1))


#: How long a ready page is given to open an invite before it is called absent:
#: the page's own delay, and as much again for a loaded runner.
_ABSENT_AFTER_MS = 2 * _read_invite_delay_ms() + 300


def _open(browser: Browser, base_url: str) -> Page:
    """Open the hub on a page that has not had the invite seeded away."""
    page = browser.new_page()
    page.add_init_script(OFFER_TOUR)
    page.goto(base_url, wait_until="domcontentloaded")
    wait_for_page_ready(page)
    return page


def _expect_invite(page: Page) -> None:
    expect(page.locator(f"{_CARD} .tour-title")).to_have_text(_INVITE_TITLE, timeout=10_000)


def _expect_no_invite_and_a_usable_shell(page: Page) -> None:
    """No card arrives, and a click on the shell lands.

    The click is the assertion that matters to the operator: Playwright refuses
    to click through the scrim, so a returned invite fails here even if the
    card's own selector had changed.
    """
    page.wait_for_timeout(_ABSENT_AFTER_MS)
    expect(page.locator(_CARD)).to_have_count(0)
    expect(page.locator(".tour-veil, .tour-blocker")).to_have_count(0)
    html = page.locator("html")
    page.locator("#sidebar-toggle").click(timeout=5_000)
    expect(html).to_have_attribute("data-sidebar", "collapsed")
    page.locator("#sidebar-toggle").click(timeout=5_000)
    expect(html).to_have_attribute("data-sidebar", "expanded")


def _start_new_session(page: Page) -> None:
    before = wait_for_pointer(page)
    page.locator("#sidebar-new-session").click()
    wait_for_pointer(page, other_than=before)


def _reload(page: Page) -> None:
    page.reload(wait_until="domcontentloaded")
    wait_for_page_ready(page)


def _skip(page: Page) -> None:
    page.locator(f"{_CARD} .tour-invite-actions").get_by_role("button", name="Skip").click()


def _take_and_finish(page: Page) -> None:
    card = page.locator(_CARD)
    card.get_by_role("button", name="Take the tour").click()
    for _ in range(20):
        button = card.locator(".tour-nav .tour-btn.primary")
        expect(button).to_be_visible()
        last = button.inner_text() == "Done"
        button.click()
        if last:
            return
    raise AssertionError("the tour never reached its Done button")


def _take_and_leave_midway(page: Page) -> None:
    card = page.locator(_CARD)
    card.get_by_role("button", name="Take the tour").click()
    expect(card.locator(".tour-kicker")).to_contain_text("Step 1")
    card.locator(".tour-x").click()


@pytest.mark.parametrize(
    "answer",
    [_skip, _take_and_finish, _take_and_leave_midway],
    ids=["skipped", "taken", "taken-and-left"],
)
def test_an_answered_invite_stays_away(tmp_path, chromium_browser, answer):
    """One answer covers the new session and the reload that follow it."""
    with live_chat_server(tmp_path) as (base_url, _app):
        page = _open(chromium_browser, base_url)
        _expect_invite(page)

        answer(page)
        expect(page.locator(_CARD)).to_have_count(0)

        _start_new_session(page)
        _expect_no_invite_and_a_usable_shell(page)

        _reload(page)
        _expect_no_invite_and_a_usable_shell(page)

        _start_new_session(page)
        _expect_no_invite_and_a_usable_shell(page)
        page.close()


def test_an_unanswered_invite_is_offered_again(tmp_path, chromium_browser):
    """A reload over an open invite is not an answer: the card returns."""
    with live_chat_server(tmp_path) as (base_url, _app):
        page = _open(chromium_browser, base_url)
        _expect_invite(page)

        _reload(page)
        _expect_invite(page)
        page.close()


def test_each_user_of_one_origin_answers_their_own_invite(tmp_path, chromium_browser):
    """One user's answer does not answer for the next user of the same browser.

    A multi-user deployment serves every user from one origin, so they share a
    ``localStorage``; the page keeps its answer under the storage scope the
    server stamps for the mount's user. One context stands for the one browser
    profile, and the served user is changed between pages.
    """
    with live_chat_server(tmp_path) as (base_url, app):
        context = chromium_browser.new_context()

        def open_as(user: str) -> Page:
            app.state.terminal_user = user
            page = context.new_page()
            page.add_init_script(OFFER_TOUR)
            page.goto(base_url, wait_until="domcontentloaded")
            wait_for_page_ready(page)
            expect(page.locator("html")).to_have_attribute("data-osprey-storage-scope", user)
            return page

        alice = open_as("alice")
        _expect_invite(alice)
        _skip(alice)
        expect(alice.locator(_CARD)).to_have_count(0)
        alice.close()

        bob = open_as("bob")
        _expect_invite(bob)
        bob.close()

        alice = open_as("alice")
        _expect_no_invite_and_a_usable_shell(alice)
        alice.close()
        context.close()
