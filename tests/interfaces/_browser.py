"""General-purpose "did this page load clean" assertion for Playwright suites.

``assert_page_loads_clean`` is the shared negative-space check that browser
suites reach for after navigating to a page: no uncaught JS exceptions, and no
same-origin script/stylesheet subresource came back 4xx/5xx (the classic
"module path typo'd, page silently half-loads" failure mode). It is
intentionally narrow by default — see the module-breakage rationale below —
with an opt-in ``console.error`` arm and an ``allowlist`` escape hatch for
known-benign noise.

``wait_for_dock_settled`` is the other shared wait: it blocks until the dock has
finished arranging the shell, for any suite that drives or photographs the
web-terminal hub. ``wait_for_page_ready`` is the one wait every browser test
makes after it navigates: it returns once the page sets its ready mark
(``html[data-page-ready="true"]``), whatever the page, frame or popped-out
window, and fails at once when the writer marked the page ``failed``.
``wait_for_last_active`` waits until the server's last-active answer names the
key a test expects, so a reload or an overwrite never races the page's own
debounced write. ``wait_for_pointer`` waits until the tab's session pointer
holds a key (one other than a given key, when asked) and returns it, since the
page stores it after a connect, not with the render. ``record_toasts`` installs
a recorder that keeps every shared toast a page shows, since a toast hides
itself after ``TOAST_TIMEOUT_MS``: ``wait_for_toast`` waits until the record
holds a message, and ``toasts`` reads the record, for a test that asserts none
was shown once the page has reached its end state. ``send_prompt`` sends one
prompt from the operator composer and waits until the composer has taken it.
``open_hub_page`` is the
hub's own entry point — it opens the page and waits through it — and
``rail_entry`` builds the locator for one of that rail's buttons.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect

from osprey.interfaces.design_system.panels.page_ready import FAILED

if TYPE_CHECKING:
    from collections.abc import Callable

    from playwright.sync_api import Browser, BrowserContext, Frame, FrameLocator, Page

    from tests.interfaces._panel_host import PanelHost

# Bounded settle wait after `load` fires. Some interfaces (e.g. the web
# terminal's SSE-backed panels) hold long-lived connections, so `networkidle`
# may never fire; this is best-effort settling, not a correctness gate.
_NETWORK_IDLE_TIMEOUT_MS = 5000

_SCRIPT_STYLESHEET_RESOURCE_TYPES = ("script", "stylesheet")
_SCRIPT_STYLESHEET_EXTENSIONS = (".js", ".css")

# Bounds a page's start-up up to its ready mark -- for the hub, the rail's fetch
# chain (/api/panels, then each panel's config endpoint) and the dockview grid's
# first group -- on a loaded runner. Not a correctness gate: a bound on a wait
# that would otherwise hang the suite.
_PAGE_READY_TIMEOUT_MS = 10_000


def _same_origin(url: str, origin: tuple[str, str | None, int | None]) -> bool:
    parsed = urlparse(url)
    return (parsed.scheme, parsed.hostname, parsed.port) == origin


def _is_script_or_stylesheet(response) -> bool:
    request = getattr(response, "request", None)
    resource_type = getattr(request, "resource_type", None) if request is not None else None
    if resource_type in _SCRIPT_STYLESHEET_RESOURCE_TYPES:
        return True
    path = urlparse(response.url).path
    return path.endswith(_SCRIPT_STYLESHEET_EXTENSIONS)


def assert_page_loads_clean(
    page: Page,
    url: str,
    *,
    capture_console: bool = False,
    allowlist: Callable[[str, str], bool] | None = None,
) -> None:
    """Navigate to ``url`` and assert the page loaded without breakage.

    Gates on two signals by default:

    - ``pageerror``: any uncaught JS exception thrown while the page ran.
    - failed same-origin subresource responses: any same-origin response with
      ``status >= 400`` whose request is a script or stylesheet (matched via
      Playwright's ``resource_type`` or a ``.js``/``.css`` URL path suffix).
      This is the reliable, low-noise module-breakage detector — a 404 on a
      ``<script type="module" src="...">`` means the page silently didn't run
      the code it depends on.

    Args:
        page: An open Playwright ``Page`` (not yet navigated to ``url``;
            listeners are attached before navigation so nothing is missed).
        url: The URL to navigate to.
        capture_console: If True, also gate on ``console.error`` messages.
            Off by default: in Chromium, a failed subresource load *also*
            emits a browser-generated console error ("Failed to load
            resource: the server responded with a status of 404 ()") that is
            indistinguishable from a genuine ``console.error()`` call from
            page script. Gating on it by default would fail a page for any
            backend hiccup already caught by the response-arm above, and
            would double-count (or mask, depending on ordering) the very
            ``dom.js`` 404 the guard test relies on. Enable this arm only
            when a suite wants to catch app code that explicitly logs via
            ``console.error`` without also throwing.
        allowlist: Optional predicate ``(kind, detail) -> bool`` called for
            every collected item; return True to suppress it as known-benign.
            ``kind`` is one of ``"pageerror"``, ``"response"``, ``"console"``.
            ``detail`` is the exception message / response URL / console
            text, respectively. Default (None) suppresses nothing.

    Raises:
        AssertionError: If any non-allowlisted item survived, listing each
            surviving item (kind + detail) for diagnosability.
    """
    origin = (urlparse(url).scheme, urlparse(url).hostname, urlparse(url).port)
    collected: list[tuple[str, str]] = []

    def _on_pageerror(error) -> None:
        collected.append(("pageerror", str(error)))

    def _on_response(response) -> None:
        try:
            if response.status < 400:
                return
            if not _same_origin(response.url, origin):
                return
            if not _is_script_or_stylesheet(response):
                return
        except Exception:  # pragma: no cover - defensive against odd responses
            return
        collected.append(("response", response.url))

    def _on_console(msg) -> None:
        if getattr(msg, "type", None) == "error":
            collected.append(("console", msg.text))

    page.on("pageerror", _on_pageerror)
    page.on("response", _on_response)
    if capture_console:
        page.on("console", _on_console)

    # The subject is whether the page loads at all: a page whose module 404s never
    # reaches its ready mark, and waiting for it would hide the 404 behind a timeout.
    page.goto(url, wait_until="load")  # page-ready: the subject is the load itself
    # best-effort settle only — see module docstring
    with contextlib.suppress(PlaywrightTimeoutError):
        page.wait_for_load_state("networkidle", timeout=_NETWORK_IDLE_TIMEOUT_MS)

    if allowlist is not None:
        surviving = [item for item in collected if not allowlist(item[0], item[1])]
    else:
        surviving = collected

    if surviving:
        lines = "\n".join(f"  - [{kind}] {detail}" for kind, detail in surviving)
        raise AssertionError(f"Page did not load clean at {url}:\n{lines}")


#: Resolves once the dock has finished arranging the shell: the boot layout is
#: announced final AND the console has held its place for a frame after it. The
#: announcement lands in the same frame as the last re-parent, so the flag alone
#: is the boundary rather than the far side of it.
DOCK_SETTLED_JS = """
async (budgetMs) => {
  const dock = await import('/static/js/dock-workspace.js');
  const place = () => {
    let out = '';
    for (let n = document.querySelector('#operator-container'); n; n = n.parentElement) {
      out += '>' + (n.id || n.className || n.tagName);
    }
    return out;
  };
  const frame = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));
  const deadline = Date.now() + budgetMs;
  let previous = null;
  while (Date.now() < deadline) {
    await frame();
    const current = place();
    if (dock.bootLayoutSettled() && current === previous) return true;
    previous = current;
  }
  return false;
}
"""


def wait_for_dock_settled(page: Page, *, budget_ms: int = 10_000) -> None:
    """Block until the dock has finished arranging the shell.

    The terminal card carrying both ``#terminal-container`` and
    ``#operator-container`` is server-rendered into ``#dock-panel-sources`` and
    re-parented twice on the way to its tile: once when the dock adopts the
    subtree, and again when the boot layout is applied over the default
    arrangement. The console mounts independently of either, so its textarea is
    on screen and actionable before the shell is still.

    Typing into it there is lost rather than delayed. Playwright checks
    actionability and then writes, and a re-parent between those two steps takes
    focus off the element, so the text is never inserted: the box reads empty,
    ``submit`` finds no prompt and returns, and the turn never starts. The
    equivalent hazard for a keystroke is the event landing on whatever the
    detached node left behind.

    Both moves are boot-only, so waiting for them here puts every re-parent
    ahead of every interaction rather than between two of them.

    Call this AFTER the page's own mount check, never before. The wait reads the
    dock's state by importing its module, and a caller that has not yet waited
    for anything makes that a cold fetch of a module graph still being loaded --
    which fails outright rather than waiting, and reports a fetch error in place
    of whatever the test was doing.
    """
    assert page.evaluate(DOCK_SETTLED_JS, budget_ms), (
        "the dock never settled: the boot layout was not announced final, or the "
        "console was still being re-parented when the wait ran out"
    )


def rail_entry(page: Page, panel_id: str, *, enabled_only: bool = False):
    """The panel rail's button for *panel_id*.

    Args:
        page: An open hub page.
        panel_id: The panel's id, as the rail stamps it on ``data-panel-id``.
        enabled_only: Match only once the entry's health poll has settled
            healthy. The rail signals availability with the ``disabled``
            CSS class rather than the HTML attribute (``panel-rail.js``
            ``setEntryEnabled``), so the enabled state is a class condition
            on the selector, not an attribute one.

    Returns:
        A locator for the button, which may match nothing.
    """
    selector = f'button.panel-rail-button[data-panel-id="{panel_id}"]'
    return page.locator(f"{selector}:not(.disabled)" if enabled_only else selector)


def wait_for_page_ready(target: Page | Frame | FrameLocator) -> None:
    """Wait until a page OSPREY serves says it can be driven.

    Every such page sets ``data-page-ready="true"`` on its ``<html>`` once, from
    one writer (``design-system/js/page-ready.js``): the shared start-up for a
    plain page, the page itself for one with late dressing (the hub once its
    rail, direct visit and dock grid are up; a popped-out window once the hub
    has dressed it). Ready means "can be driven", not "has data": a test that
    needs data waits for the data after this.

    The wait returns on ``true`` and fails at once on ``failed``, the writer's
    mark for a pending page that met an uncaught error, an unhandled rejection
    or a script of its own that failed to load, before it marked itself ready.

    Args:
        target: The page, frame or frame locator to wait on.

    Raises:
        AssertionError: The page was marked ``failed``.
    """
    root = target.locator("html")
    expect(root).to_have_attribute(
        "data-page-ready", re.compile(rf"^(true|{FAILED})$"), timeout=_PAGE_READY_TIMEOUT_MS
    )
    if root.get_attribute("data-page-ready") != "true":
        raise AssertionError(
            f'the page set data-page-ready="{FAILED}": an uncaught error, an unhandled '
            "rejection or a script of its own that failed to load, before it marked itself "
            "ready"
        )


_SESSION_MODEL_JS = (
    Path(__file__).resolve().parents[2]
    / "src/osprey/interfaces/web_terminal/static/js/session-model.js"
)


def _read_last_active_debounce_ms() -> int:
    source = _SESSION_MODEL_JS.read_text(encoding="utf-8")
    match = re.search(r"^export const LAST_ACTIVE_DEBOUNCE_MS = (\d+);$", source, re.M)
    if match is None:
        raise RuntimeError(f"LAST_ACTIVE_DEBOUNCE_MS not found in {_SESSION_MODEL_JS}")
    return int(match.group(1))


#: The page's debounce of its last-active write, read from the page's own source.
LAST_ACTIVE_DEBOUNCE_MS = _read_last_active_debounce_ms()

#: How long the server may take to hold a key: the debounce plus a write
#: persisted on a loaded host.
_LAST_ACTIVE_TIMEOUT_MS = 20 * LAST_ACTIVE_DEBOUNCE_MS

#: The server's last-active key, read as the page reads it: under the page's
#: mount prefix, with its own credentials, never from cache.
_LAST_ACTIVE_JS = """
async () => {
  const url = (window.__OSPREY_PREFIX__ || '') + '/api/sessions/last-active';
  const response = await fetch(url, { cache: 'no-store' });
  if (!response.ok) return `HTTP ${response.status}`;
  return (await response.json()).session_key;
}
"""

#: Resolves true once the server's last-active key equals ``key``, false when
#: ``budgetMs`` runs out first. Reads are paced by animation frames, as
#: ``DOCK_SETTLED_JS`` paces its own.
_LAST_ACTIVE_IS_JS = f"""
async ([key, budgetMs]) => {{
  const read = {_LAST_ACTIVE_JS.strip()};
  const frame = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));
  const deadline = Date.now() + budgetMs;
  while (Date.now() < deadline) {{
    try {{
      if ((await read()) === key) return true;
    }} catch (err) {{
      // A read the network refused is not an answer; the next frame reads again.
    }}
    await frame();
  }}
  return false;
}}
"""


def wait_for_last_active(page: Page, key: str) -> None:
    """Wait until the server's last-active session is *key*.

    The page records the key it is on with a debounced
    ``PUT /api/sessions/last-active``; a test that reloads, opens a fresh
    context or writes its own key must first see that write land, or it reads
    a stale answer. The wait polls the server's ``GET`` from inside *page*, so
    it carries the page's own mount prefix and credentials, and gives up after
    a ceiling scaled from ``LAST_ACTIVE_DEBOUNCE_MS``.

    Args:
        page: A page on the app whose last-active answer is read.
        key: The session key the server is expected to hold.

    Raises:
        ValueError: *key* is empty.
        AssertionError: The server did not name *key* within the ceiling; the
            message names *key* and the server's last answer.
    """
    if not key:
        raise ValueError("wait_for_last_active needs a non-empty key")
    if page.evaluate(_LAST_ACTIVE_IS_JS, [key, _LAST_ACTIVE_TIMEOUT_MS]):
        return
    answer = page.evaluate(_LAST_ACTIVE_JS)
    raise AssertionError(
        f"the server's last-active session is {answer!r}, not {key!r}, "
        f"{_LAST_ACTIVE_TIMEOUT_MS} ms after the wait began"
    )


#: A hang ceiling for the page's pointer write after a connect or a
#: confirmation. No product constant bounds that step; the debounce is the
#: nearest one the page states.
_POINTER_TIMEOUT_MS = 50 * LAST_ACTIVE_DEBOUNCE_MS

#: The tab's session pointer, read as the page reads it: ``osprey-pty-session``,
#: suffixed ``--<scope>`` when ``<html data-osprey-storage-scope>`` is set and
#: never the bare key when it is (the rule ``storage-scope.js`` defines).
_POINTER_JS = """
() => {
  const scope = document.documentElement.getAttribute('data-osprey-storage-scope') || null;
  const key = scope === null ? 'osprey-pty-session' : `osprey-pty-session--${scope}`;
  return { key, value: localStorage.getItem(key) };
}
"""

#: Resolves ``{ok, last}`` once the pointer holds a key other than
#: ``otherThan``, or when ``budgetMs`` runs out; ``last`` is the final read.
#: Reads are paced by animation frames, as ``_LAST_ACTIVE_IS_JS`` paces its own.
_POINTER_SET_JS = f"""
async ([otherThan, budgetMs]) => {{
  const read = {_POINTER_JS.strip()};
  const frame = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));
  const deadline = Date.now() + budgetMs;
  const ok = (pointer) => pointer.value !== null && pointer.value !== otherThan;
  let last = read();
  while (!ok(last) && Date.now() < deadline) {{
    await frame();
    last = read();
  }}
  return {{ ok: ok(last), last }};
}}
"""


def wait_for_pointer(page: Page, *, other_than: str | None = None) -> str:
    """Wait until the tab's session pointer holds a key, and return it.

    The page stores the pointer after a connect or a confirmation, not with the
    render a test waits on, so a single read can see no key or the previous
    one. The wait reads the pointer from inside *page* under the page's own
    storage scope, and gives up after a ceiling scaled from
    ``LAST_ACTIVE_DEBOUNCE_MS``.

    Args:
        page: A web-terminal page whose pointer is read.
        other_than: A key the pointer must have moved off; ``None`` accepts
            any stored key.

    Raises:
        AssertionError: No such key was stored within the ceiling; the message
            names the storage key, its last value and *other_than*.
    """
    answer = page.evaluate(_POINTER_SET_JS, [other_than, _POINTER_TIMEOUT_MS])
    last = answer["last"]
    if answer["ok"]:
        return last["value"]
    wanted = "a key" if other_than is None else f"a key other than {other_than!r}"
    raise AssertionError(
        f"the page's pointer {last['key']!r} holds {last['value']!r}, not {wanted}, "
        f"{_POINTER_TIMEOUT_MS} ms after the wait began"
    )


_TOAST_JS = (
    Path(__file__).resolve().parents[2] / "src/osprey/interfaces/design_system/static/js/toast.js"
)


def _read_toast_timeout_ms() -> int:
    source = _TOAST_JS.read_text(encoding="utf-8")
    match = re.search(r"^export const TOAST_TIMEOUT_MS = (\d+);$", source, re.M)
    if match is None:
        raise RuntimeError(f"TOAST_TIMEOUT_MS not found in {_TOAST_JS}")
    return int(match.group(1))


#: How long a shared toast shows when its caller names no timeout, read from
#: the toast layer's own source.
TOAST_TIMEOUT_MS = _read_toast_timeout_ms()

#: How long a toast may take to enter the page: one toast shows at a time, so a
#: toast queued behind others shows only after theirs have timed out.
_TOAST_SHOWN_TIMEOUT_MS = 4 * TOAST_TIMEOUT_MS

#: Installed before any page script. ``__toasts`` lists every ``.osprey-toast``
#: added to the document as ``{message, kind}``; the toast layer sets both
#: before it appends the element, so the record is whole when it is taken.
#: A toast appended in the same task as its host is seen twice in one batch
#: (inside the added host, and as an added node itself) and recorded once.
TOAST_RECORDER_JS = """
(function () {
  window.__toasts = [];
  const seen = new WeakSet();
  function record(el) {
    if (seen.has(el)) return;
    seen.add(el);
    window.__toasts.push({ message: el.textContent, kind: el.dataset.kind || null });
  }
  new MutationObserver(function (muts) {
    for (const m of muts) {
      for (const node of m.addedNodes) {
        if (node.nodeType !== Node.ELEMENT_NODE) continue;
        if (node.matches('.osprey-toast')) record(node);
        for (const inner of node.querySelectorAll('.osprey-toast')) record(inner);
      }
    }
  }).observe(document, { childList: true, subtree: true });
})();
"""

#: True once the record holds a toast whose message contains ``message`` and,
#: when ``kind`` is not null, whose kind is ``kind``.
_TOAST_SHOWN_JS = """
([message, kind]) => (window.__toasts || []).some(
  (t) => (t.message || '').includes(message) && (kind === null || t.kind === kind)
)
"""


def record_toasts(target: Page | BrowserContext) -> None:
    """Record every shared toast *target* shows from its next navigation on.

    Call it before the navigation whose toasts the test reads: the recorder is
    an init script, so it runs only in documents loaded after it is added.
    Playwright runs it in every frame, iframes included, and each frame keeps
    its own record.

    Args:
        target: The page, or the context whose pages are recorded.
    """
    target.add_init_script(TOAST_RECORDER_JS)


def toasts(target: Page | Frame | PanelHost) -> list[dict]:
    """Every toast *target* has shown since it loaded, in the order shown.

    Args:
        target: The page or frame whose record is read.

    Returns:
        One ``{"message": str, "kind": str | None}`` per toast.

    Raises:
        AssertionError: *target* has no recorder (``record_toasts`` was not
            called before it loaded), so its record cannot say "no toast".
    """
    record = target.evaluate("() => (window.__toasts || null)")
    if record is None:
        raise AssertionError("the toast recorder is not installed in this frame")
    return record


def wait_for_toast(
    target: Page | Frame | PanelHost, message: str, *, kind: str | None = None
) -> None:
    """Wait until *target* has shown a toast whose message contains *message*.

    The record keeps a toast after it hides, so the wait holds however long the
    test took to look; it gives up after a ceiling scaled from
    ``TOAST_TIMEOUT_MS``.

    Args:
        target: The page or frame whose record is read.
        message: Text the toast's message contains.
        kind: The toast's kind (``info``, ``success``, ``warning``, ``error``);
            ``None`` accepts any.

    Raises:
        AssertionError: *target* has no recorder, or no such toast was shown
            within the ceiling; the message names *message* and the record.
    """
    toasts(target)
    try:
        target.wait_for_function(
            _TOAST_SHOWN_JS, arg=[message, kind], timeout=_TOAST_SHOWN_TIMEOUT_MS
        )
    except PlaywrightTimeoutError:
        wanted = repr(message) if kind is None else f"{message!r} of kind {kind!r}"
        raise AssertionError(
            f"no toast {wanted} was shown {_TOAST_SHOWN_TIMEOUT_MS} ms after the wait "
            f"began; the page showed {toasts(target)!r}"
        ) from None


#: The operator composer's message box.
COMPOSER = '#operator-container textarea[aria-label="Message the agent"]'
#: The composer's Stop button, on screen while a turn streams.
STOP_BUTTON = "#operator-container .op-stop-btn"


def send_prompt(page: Page, text: str, *, timeout_ms: int) -> None:
    """Send *text* from the operator composer and wait until the composer takes it.

    The composer is disabled while a hand-off binds, so the send waits for it to
    be enabled. A slash command stays in the box while a turn streams, so one is
    sent only once the Stop button has hidden. A command that is one token is
    typed with a trailing space, the shape accepting a suggestion leaves, so the
    suggestion list (which opens once its commands load) never takes the Enter;
    the composer trims the space. Enter is pressed once; the composer has taken
    the text when its box is empty.

    Args:
        page: The web-terminal page.
        text: The prompt or slash command.
        timeout_ms: The ceiling of each wait, from the caller's own page-settling
            constant.

    Raises:
        AssertionError: The box did not clear within *timeout_ms*; the message
            names *text*, what the box holds, whether it is disabled and whether
            a turn is streaming.
    """
    box = page.locator(COMPOSER)
    stop = page.locator(STOP_BUTTON)
    expect(box).to_be_enabled(timeout=timeout_ms)
    typed = text
    if text.startswith("/"):
        expect(stop).to_be_hidden(timeout=timeout_ms)
        if not any(c.isspace() for c in text):
            typed = f"{text} "
    box.fill(typed)
    box.press("Enter")
    try:
        expect(box).to_have_value("", timeout=timeout_ms)
    except AssertionError:
        state = box.evaluate("(el) => ({value: el.value, disabled: el.disabled})")
        turn = "streaming" if stop.is_visible() else "not streaming"
        raise AssertionError(
            f"the composer did not take {text!r} within {timeout_ms} ms: the box holds "
            f"{state['value']!r}, disabled={state['disabled']}, a turn is {turn}"
        ) from None


def open_hub_page(browser: Browser, base_url: str, *, viewport: dict | None = None) -> Page:
    """Open the web terminal and wait until it is ready to drive.

    Args:
        browser: The function-scoped chromium fixture. The page it hands back
            already has the onboarding tour dismissed — see
            ``conftest._DISMISS_TOUR`` — so nothing here seeds it.
        base_url: The live server's address.
        viewport: Page size, for a suite whose subject needs one. Omit it and
            the browser's default is used.

    Returns:
        A page whose panel manager has finished start-up and whose dockview
        grid is on screen (``wait_for_page_ready``).
    """
    page = browser.new_page(viewport=viewport) if viewport else browser.new_page()
    page.goto(base_url, wait_until="domcontentloaded")
    wait_for_page_ready(page)
    return page
