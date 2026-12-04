"""Browser wall-clock bounds: the Requests dialog opens with 200 requests in
under 1 s, and a request filed elsewhere shows in a receiver's count within 10 s.

carol, a receiver, opens the dialog from the sidebar row against 200 waiting
requests alice filed into one real record (the harness of
``test_requests_browser.py``). The time is taken inside the page, from the click
to the last of the 200 rows on screen, so no Playwright round-trip is counted.

The bound is a time, so this file runs alone: CI runs it serially in its own
step of the job that has the browser installed, never in the parallel browser
lane (``tests/deployment/test_ci_workflow_wiring.py`` pins both).

Skips cleanly when the chromium headless binary is not installed.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from osprey.agent_record import contract as c
from osprey.requests import filing
from osprey.requests import state as st
from tests.interfaces.web_terminal.test_requests_browser import (
    _PLAYWRIGHT_AVAILABLE,
    ALICE,
    BADGE,
    CAROL,
    COUNT_BOUND_MS,
    ROW_BUTTON,
    deployment,
    open_terminal,
)

pytestmark = [pytest.mark.browser, pytest.mark.slow]

if _PLAYWRIGHT_AVAILABLE:
    from playwright.sync_api import expect


@pytest.fixture(autouse=True)
def _record_on(monkeypatch):
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)


#: How many requests the dialog opens against.
REQUESTS = 200
#: The bound, in milliseconds.
OPEN_BOUND_MS = 1_000

_TIME_THE_OPEN = """
async ([selector, rows, ceiling]) => {
  const row = document.querySelector(selector);
  const started = performance.now();
  row.click();
  return await new Promise((resolve, reject) => {
    const check = () => {
      const shown = document.querySelectorAll(".osprey-list-detail [role='option']").length;
      const spent = performance.now() - started;
      if (shown >= rows) resolve(spent);
      else if (spent > ceiling) reject(new Error(`${shown} of ${rows} rows after ${spent} ms`));
      else requestAnimationFrame(check);
    };
    check();
  });
}
"""


@pytest.mark.skipif(not _PLAYWRIGHT_AVAILABLE, reason="playwright not installed")
def test_the_dialog_opens_with_200_requests_in_under_a_second(tmp_path, chromium_browser):
    with deployment(tmp_path, (CAROL,)) as (record, urls):
        start = datetime.now(UTC) - timedelta(hours=1)
        for n in range(REQUESTS):
            filing.file(
                st.KIND_ACCESS,
                f"Request {n:03d}",
                "",
                origin="form",
                facts={},
                target=filing.Target(
                    spool_dir=record.spool(ALICE), ts=start + timedelta(seconds=n)
                ),
            )
        # A drained read waits on the reader's own spool: alice's first, so
        # every filing is in the record before carol's terminal reads it.
        assert len(record.listed(ALICE)) == REQUESTS
        assert len(record.listed(CAROL)) == REQUESTS

        carol = open_terminal(chromium_browser, urls[CAROL])
        expect(carol.locator("#panel-requests-badge")).to_have_text(
            str(REQUESTS), timeout=COUNT_BOUND_MS
        )
        spent = carol.evaluate(_TIME_THE_OPEN, [ROW_BUTTON, REQUESTS, 10 * OPEN_BOUND_MS])
        assert spent < OPEN_BOUND_MS, f"the dialog took {spent:.0f} ms to show {REQUESTS} requests"


_TIME_THE_COUNT = """
([selector, text, ceiling]) => {
  const started = performance.now();
  window.__countSpent = new Promise((resolve, reject) => {
    const check = () => {
      const badge = document.querySelector(selector);
      const spent = performance.now() - started;
      if (badge && !badge.hidden && badge.textContent.trim() === text) resolve(spent);
      else if (spent > ceiling) reject(new Error(`count not ${text} after ${spent} ms`));
      else setTimeout(check, 50);
    };
    check();
  });
}
"""

_COUNT_SPENT = "() => window.__countSpent"


@pytest.mark.skipif(not _PLAYWRIGHT_AVAILABLE, reason="playwright not installed")
def test_a_filed_request_reaches_an_open_receivers_count_within_the_bound(
    tmp_path, chromium_browser
):
    with deployment(tmp_path, (CAROL,)) as (record, urls):
        carol = open_terminal(chromium_browser, urls[CAROL])
        expect(carol.locator(BADGE)).to_be_hidden(timeout=COUNT_BOUND_MS)
        # The clock starts in the page before the filing, so the filing's own
        # time is inside the measured span.
        carol.evaluate(_TIME_THE_COUNT, [BADGE, "1", 3 * COUNT_BOUND_MS])
        filing.file(
            st.KIND_ACCESS,
            "Open the injector panel",
            "",
            origin="form",
            facts={},
            target=filing.Target(spool_dir=record.spool(ALICE), ts=datetime.now(UTC)),
        )
        spent = carol.evaluate(_COUNT_SPENT)
        assert spent < COUNT_BOUND_MS, f"the count took {spent:.0f} ms to show the request"
