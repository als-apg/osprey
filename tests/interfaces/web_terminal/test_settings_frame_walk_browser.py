"""The Settings frame walked in a real browser, as the regular login and the admin.

The owner-walk deployment (:mod:`tests.fixtures.settings_walk`) is served one
terminal per login over one request store, with the change-proposals service
and its fake forge, and another person on the shared login (``bob``) has a
change on the always-on safety text waiting before the walk starts. The walk:

- the overview's rows and summaries, every way in (the More menu, Cmd/Ctrl+,
  the palette's Settings command and a palette Settings answer) landing on its
  row, choosing a row selecting it in the tree, and the word Settings in the
  header returning to the overview;
- the tree's row rules on every screen and every text, folded and unfolded:
  one upright name per line, at most one quiet mark, nothing beside a row but
  its mark or count, no brackets or italics, a title no smaller than the
  captions, every greyed row's reason in its tooltip, none of the removed chip
  words; and the tree worked from the keyboard alone;
- a text's header at most two lines and never cut, at every window width; the
  text column at 70 to 90 characters a line; a heading chosen in the tree
  scrolling the text there, and scrolling moving the highlight; the narrow
  fold behind Browse; search answers with headings; Formatted | Markdown kept
  per login;
- every helper, skill and Instructions part opening for both logins, in both
  views, never an empty box, each part's caption carrying every caption kind
  the payload holds for it (filled-in values named in plain words among them);
- a deployment's text holding a script tag and raw HTML rendering inert;
- the folded dot: a folded group holding a safety rule with no change shows
  none, a change below shows one, and another person's waiting request on the
  safety text counts for the admin;
- the text-request flow: a part changed in place (its raw Markdown, fill-ins as
  written), its row marked, the tray's marked one-column diff, the send, the admin's incoming row, the typed name a safety line needs, and the
  prepared pull request's label and readers;
- Accept all with a text line and a limit line waiting: the limit line is
  accepted and the text line stays;
- a channel the table does not list and a name nothing knows, both staged as
  limit lines, the unknown one with its flag.

The tests share one served deployment and run in file order: the folded
dot's admin check needs bob's safety request still waiting, which the
text-request flow later accepts.

No screen names a tool id, a config key, a file path or a Claude Code name;
and the words "piece", "pieces" and "parts" appear nowhere outside the texts.

Run:
    uv run pytest tests/interfaces/web_terminal/test_settings_frame_walk_browser.py \
        -m browser -p no:xdist

Skips cleanly when the chromium headless binary is not installed.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from tests.fixtures.settings_walk import (
    ADMIN,
    INERT_RULE,
    PERMISSION_ROW,
    REGULAR,
    SHARED,
    Walk,
)
from tests.fixtures.settings_walk.serve import serving
from tests.interfaces._browser import wait_for_page_ready
from tests.interfaces.conftest import _launched_browser
from tests.interfaces.web_terminal.settings_page.conftest import walk  # noqa: F401
from tests.interfaces.web_terminal.test_settings_page import _leaks

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Locator, Page

with contextlib.suppress(ImportError):  # the browser items skip without it
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import expect

pytestmark = [pytest.mark.browser, pytest.mark.slow]


@pytest.fixture(scope="module")
def chromium_browser() -> Iterator[Browser]:
    """One Chromium for the module; every test opens its own signed-in context."""
    with _launched_browser("chromium") as browser:
        yield browser


# ---------------------------------------------------------------------------
# Selectors and fixed facts
# ---------------------------------------------------------------------------

VIEWPORT = {"width": 1280, "height": 800}
DRAWER = "#settings-drawer"
PAGE = "#settings-page"
HOME = f"{DRAWER} .settings-home"
BROWSE = f"{DRAWER} .settings-browse"
TREE_PANE = f"{PAGE} .settings-tree-pane"
TREE = f"{PAGE} .settings-tree"
FIND = f"{TREE_PANE} .settings-find input[type='search']"
FIND_ANSWERS = f"{TREE_PANE} .settings-find-answers"
PANE = f"{PAGE} .settings-pane"
ROWS = f"{PANE} .settings-rows button.row[data-section]"
SELECTED = f"{TREE} .tr[aria-selected='true']"
TEXT = f"{PANE} .settings-text"
TRAY_BAR = f"{DRAWER} .tray-bar"

#: The safety text, an always-on part every login reads.
SAFETY_PART = "safety"
#: The helper whose part the request flow changes, and that part.
FLOW_HELPER = "channel-finder"
FLOW_PART = "helper-channel-finder-guidelines"
#: The fill-in the flow part holds, as written in its source.
FLOW_FILL = "{facility_name}"
#: The part whose text line Accept all leaves waiting.
ACCEPT_ALL_PART = "helper-channel-finder"
#: The other person on the shared login, whose request waits on the safety text.
OTHER_PERSON = "bob"
#: A channel name no render's table or channel database has.
UNKNOWN_CHANNEL = "WALK:NOWHERE:SETPOINT"
#: A limit line's value.
LIMIT = {"min_value": -1.0, "max_value": 1.0, "max_step": 0.25, "writable": True}
#: The settings-changes routes.
CHANGES = "/api/settings-changes"
#: What a page or panel says when the terminal refuses it as signed out.
SIGNED_OUT = "This session is not signed in"

#: The tree's row rules, the text's caption and header rules and the removed
#: words, checked in the page; returns every breach found. ``notHere`` is the
#: served lead-in a greyed row's tooltip gives its reason after.
CHECK = r"""
(notHere) => {
  const bad = [];
  const pane = document.querySelector('#settings-page .settings-pane');
  const tree = document.querySelector('#settings-page .settings-tree');
  pane.querySelectorAll('textarea.text-edit').forEach((t) => {
    if (!t.value.trim()) bad.push('empty editor');
  });
  pane.querySelectorAll('.text-part').forEach((p) => {
    if (p.querySelector('textarea')) return;
    const body = p.querySelector('.text-md, .text-raw');
    if (!body || !body.textContent.trim()) bad.push('empty part: ' + p.dataset.part);
  });
  pane.querySelectorAll('.text-part.made').forEach((p) => {
    const cap = p.querySelector(':scope > .text-cap .cw');
    if (!cap || !cap.textContent.trim()) bad.push('made part without its settings: ' + p.dataset.part);
  });
  const column = pane.querySelector('.settings-text');
  let capPx = 0;
  if (column) {
    const probe = document.createElement('div');
    probe.className = 'text-cap';
    column.appendChild(probe);
    capPx = parseFloat(getComputedStyle(probe).fontSize);
    probe.remove();
  }
  tree.querySelectorAll('.tr').forEach((t) => {
    if (!t.checkVisibility()) return;
    const tt = t.querySelector('.tt');
    const name = (tt ? tt.textContent : t.textContent).trim().slice(0, 50);
    if (!tt || !tt.textContent.trim()) { bad.push('tree row without a name: ' + t.dataset.node); return; }
    const st = getComputedStyle(tt);
    const lh = parseFloat(st.lineHeight) || parseFloat(st.fontSize) * 1.4;
    if (tt.getClientRects().length > 1 || tt.getBoundingClientRect().height > lh * 1.5 || st.whiteSpace !== 'nowrap')
      bad.push('tree row wraps: ' + name);
    if (t.getBoundingClientRect().height > lh * 2) bad.push('tree row taller than one line: ' + name);
    [...t.children].forEach((c) => {
      if (!c.matches('.dis, .tt, .mk, .cnt')) bad.push('text beside a tree row: ' + name + ' / ' + c.textContent.trim().slice(0, 40));
    });
    if (t.querySelectorAll('.mk').length > 1) bad.push('tree row with more than one mark: ' + name);
    if (st.fontStyle === 'italic' || /[\[\]]/.test(tt.textContent)
        || !['none', 'normal'].includes(getComputedStyle(tt, '::before').content)
        || !['none', 'normal'].includes(getComputedStyle(tt, '::after').content))
      bad.push('bracketed or italic tree title: ' + name);
    if (parseFloat(st.fontSize) < capPx) bad.push(`tree title smaller (${st.fontSize}) than the captions (${capPx}px): ` + name);
    if (t.classList.contains('absent') && !(tt.title || '').includes(notHere + ' '))
      bad.push('greyed tree row without its reason in the tooltip: ' + name);
  });
  const chips = tree.cloneNode(true);
  chips.querySelectorAll('.tr[data-node*="|"]:not(.absent) .tt').forEach((x) => x.remove());
  const chip = chips.textContent.match(/.{0,30}(\binside\b|\bshared\b|switched by settings|fills in settings|list made from settings|made from settings|not here for this login|\bfrom: |\b\d+ change requests?\b|\bparts?\b).{0,30}/i);
  if (chip) bad.push('a removed chip word in the tree: ' + chip[0].replace(/\s+/g, ' '));
  pane.querySelectorAll('.text-head > div').forEach((d) => {
    if (getComputedStyle(d).textOverflow === 'ellipsis' || d.scrollWidth > d.clientWidth + 1)
      bad.push('a header line is cut: ' + d.textContent.slice(0, 60));
  });
  pane.querySelectorAll('.text-cap, .text-gap').forEach((c) => {
    if (getComputedStyle(c).fontStyle === 'italic' || /[\[\]]/.test(c.textContent)
        || !['none', 'normal'].includes(getComputedStyle(c, '::before').content))
      bad.push('bracketed or italic caption: ' + c.textContent.slice(0, 50));
  });
  for (const root of [pane, tree, document.querySelector('#settings-drawer .tray-bar'), document.querySelector('.settings-review-dialog')]) {
    if (!root) continue;
    const c = root.cloneNode(true);
    c.querySelectorAll('.text-md, .text-raw, textarea, script, .settings-diff, .mono, .settings-item .lbl, .settings-item .val, .settings-item .line, .tr[data-node*="|"] .tt').forEach((x) => x.remove());
    c.querySelectorAll('.text-gap').forEach((x) => { x.textContent = x.textContent.slice(x.textContent.indexOf(notHere)); });
    const m = c.textContent.match(/.{0,40}(\bpieces?\b|\bparts\b|switched by settings|fills in settings).{0,40}/i);
    if (m) bad.push('a removed word: ' + m[0].replace(/\s+/g, ' '));
  }
  return bad;
}
"""

#: A text's header lines that are cut with an ellipsis or clipped.
HEADCUT = r"""
() => [...document.querySelectorAll('#settings-page .text-head > div')]
  .filter((d) => getComputedStyle(d).textOverflow === 'ellipsis' || d.scrollWidth > d.clientWidth + 1)
  .map((d) => 'a header line is cut: ' + d.textContent.slice(0, 60))
"""

#: How many lines the shown text's header runs to.
HEAD_LINES = r"""
() => {
  const h = document.querySelector('#settings-page .text-head');
  return [...h.children].reduce((s, c) => {
    const lh = parseFloat(getComputedStyle(c).lineHeight);
    return s + Math.round(c.getBoundingClientRect().height / lh);
  }, 0);
}
"""

#: Characters per line of the longest paragraphs in the text column.
CPL = r"""
() => {
  const ps = [...document.querySelectorAll('#settings-page .text-md p')]
    .filter((p) => p.textContent.length > 300 && !p.querySelector('code'));
  if (!ps.length) return null;
  const per = ps.slice(0, 5).map((p) => {
    const lh = parseFloat(getComputedStyle(p).lineHeight);
    return p.textContent.length / Math.round(p.getBoundingClientRect().height / lh);
  });
  return Math.round(per.reduce((a, b) => a + b, 0) / per.length);
}
"""

#: The scrolling box the text sits in, and an anchor's offset from its top.
ANCHOR_OFFSET = r"""
(anchor) => {
  const target = [...document.querySelectorAll('#settings-page [data-toc]')].find((x) => x.dataset.toc === anchor);
  let box = target.parentElement;
  while (box && !/(auto|scroll)/.test(getComputedStyle(box).overflowY)) box = box.parentElement;
  return target.getBoundingClientRect().top - box.getBoundingClientRect().top;
}
"""

#: Every heading row of a text sits under its own part's opening row: the part
#: row comes before it, and nothing between them belongs elsewhere. Returns the
#: breaches and how many heading rows were checked.
NESTING = r"""
(prefix) => {
  const rows = [...document.querySelectorAll('#settings-page .settings-tree .tr[data-node]')]
    .map((r) => r.dataset.node);
  const out = [];
  let checked = 0;
  rows.forEach((node, i) => {
    if (!node.startsWith(prefix)) return;
    const m = node.match(/^(.*\|p:[^|]+)\|/);
    if (!m) return;
    checked += 1;
    const at = rows.indexOf(m[1]);
    if (at < 0 || at > i) { out.push(`${node} does not sit under ${m[1]}`); return; }
    const stray = rows.slice(at + 1, i).find((x) => !x.startsWith(m[1] + '|'));
    if (stray) out.push(`${node} is parted from ${m[1]} by ${stray}`);
  });
  return [out, checked];
}
"""

SCROLL_TEXT = r"""
(fraction) => {
  let box = document.querySelector('#settings-page .settings-text');
  while (box && !/(auto|scroll)/.test(getComputedStyle(box).overflowY)) box = box.parentElement;
  box.scrollTop = box.scrollHeight * fraction;
  box.dispatchEvent(new Event('scroll'));
}
"""

#: Each part of the shown text against the payload's caption for it; the breaches.
CAPTIONS = r"""
([parts, leads]) => {
  const bad = [];
  const shown = new Map([...document.querySelectorAll('#settings-page .settings-text [data-part]')].map((x) => [x.dataset.part, x]));
  for (const part of parts) {
    const node = shown.get(part.name);
    if (!node) { bad.push('part not shown: ' + part.name); continue; }
    const words = node.matches('.text-gap') ? node.textContent : (node.querySelector(':scope > .text-cap')?.textContent ?? '');
    const c = part.caption || {};
    const want = [];
    if (c.origin) want.push(c.origin);
    if (c.only_with) want.push(c.only_with);
    if (part.shown === 'settings') want.push(...c.settings);
    for (const fill of c.fills || []) want.push(fill);
    if ((c.fills || []).length) want.push(leads.fills);
    for (const other of c.also_read_by || []) want.push(other.name ?? other.audience);
    if ((c.also_read_by || []).length) want.push(leads.also_read_by);
    if (part.shown === 'gap') {
      // One line: the folded row's name in the text, each reason in its tooltip.
      const tip = [node, ...node.querySelectorAll('[title]')].map((x) => x.title || '').join(' ');
      if (!words.includes(part.gap.label)) bad.push(`${part.name}: greyed line lacks ${JSON.stringify(part.gap.label)}`);
      for (const r of part.gap.reasons) if (r && !tip.includes(r)) bad.push(`${part.name}: tooltip lacks ${JSON.stringify(r)}`);
    } else if (part.title && !(part.outline || []).length) want.push(part.title);
    for (const w of want) if (w && !words.includes(w)) bad.push(`${part.name}: caption lacks ${JSON.stringify(w)}`);
  }
  return bad;
}
"""


# ---------------------------------------------------------------------------
# Serving the walk
# ---------------------------------------------------------------------------


def _ask(door: dict[str, str], login: str, method: str, path: str, **kwargs: Any) -> Any:
    """One request through ``door`` with ``login``'s operator secret; its JSON."""
    headers = {"x-osprey-terminal-secret": door.get("operator_secret") or _secret(login)}
    response = httpx.request(method, f"{door['url']}{path}", headers=headers, timeout=60, **kwargs)
    assert response.status_code == 200, response.text
    return response.json()


def _secret(login: str) -> str:
    from tests.fixtures.settings_walk.harness import operator_secret

    return operator_secret(login)


def _current(door: dict[str, str], login: str, handle: str) -> str:
    rows = {row["handle"]: row for row in _ask(door, login, "GET", f"{CHANGES}/draftable")["rows"]}
    return rows[handle]["current"]


def _stage(door: dict[str, str], login: str, handle: str, new: Any) -> None:
    _ask(door, login, "POST", f"{CHANGES}/draft-line", json={"handle": handle, "new": new})


def _send(door: dict[str, str], login: str) -> None:
    _ask(door, login, "POST", f"{CHANGES}/send")


@pytest.fixture(scope="module")
def served(walk: Walk) -> Iterator[dict]:  # noqa: F811
    """Every login's terminal, with another person's request on the safety text waiting."""
    from tests.interfaces.change_proposals.fakes import FakeForge

    forge = FakeForge(walk.repository)
    with serving(walk, forge) as running:
        running["forge"] = forge
        bob = running["logins"][SHARED]["people"][OTHER_PERSON]
        handle = f"text:{SAFETY_PART}"
        now = _current(bob, SHARED, handle)
        _stage(bob, SHARED, handle, now.rstrip("\n") + "\n\nRead every value back.\n")
        _send(bob, SHARED)
        yield running


def _door(served: dict, login: str) -> dict[str, str]:
    return served["logins"][login]


def _api(served: dict, login: str, path: str) -> Any:
    return _ask(_door(served, login), login, "GET", path)


def _hotkey(page: Page, key: str) -> str:
    mac = page.evaluate(
        "() => /Mac/i.test(navigator.userAgentData?.platform || navigator.platform)"
    )
    return f"{'Meta' if mac else 'Control'}+{key}"


@contextmanager
def _signed_in(browser: Browser, served: dict, login: str, viewport=VIEWPORT) -> Iterator[Page]:
    """A page signed in as ``login`` on its terminal; fails on any script error."""
    context = browser.new_context(viewport=viewport)
    context.set_default_timeout(15_000)
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("dialog", lambda dialog: dialog.accept())
    try:
        page.goto(_door(served, login)["login_url"], wait_until="domcontentloaded")
        wait_for_page_ready(page)
        expect(page.locator("#more-btn")).to_be_enabled(timeout=15_000)
        yield page
        assert errors == [], errors
        assert _signed_out(page) == [], "behind the panel, not signed in"
    finally:
        context.close()


def _signed_out(page: Page) -> list[str]:
    """Every frame of the page, the terminal's panels included, refused as signed out."""
    return [
        frame.url
        for frame in page.frames
        if frame.url.startswith("http") and SIGNED_OUT in frame.content()
    ]


def _open(page: Page) -> None:
    """Open Settings from the More menu; it opens on the overview."""
    page.click("#more-btn")
    page.click("#more-settings")
    _opened(page)


def _opened(page: Page) -> None:
    drawer = page.locator(DRAWER)
    expect(drawer).to_have_attribute("open", "", timeout=5_000)
    expect(drawer).to_have_css("transform", "matrix(1, 0, 0, 1, 0, 0)", timeout=5_000)
    expect(page.locator(ROWS).first).to_be_visible(timeout=10_000)
    expect(page.locator(f"{TREE} .tr").first).to_be_attached(timeout=10_000)


def _close(page: Page) -> None:
    page.click(f"{DRAWER} .drawer-close-btn")
    expect(page.locator(DRAWER)).not_to_have_attribute("open", "", timeout=5_000)


def _row(page: Page, node: str) -> Locator:
    return page.locator(f"{TREE} .tr[data-node='{node}']")


def _unfold(page: Page, *nodes: str) -> None:
    for node in nodes:
        row = _row(page, node)
        expect(row).to_be_visible(timeout=10_000)
        if row.get_attribute("aria-expanded") == "false":
            row.locator(".dis").click()
        expect(row).to_have_attribute("aria-expanded", "true")


def _fold(page: Page, node: str) -> None:
    row = _row(page, node)
    if row.get_attribute("aria-expanded") == "true":
        row.locator(".dis").click()
    expect(row).to_have_attribute("aria-expanded", "false")


def _text_node(kind: str, name: str) -> str:
    return f"t:{kind}:{name}"


def _ancestors(kind: str) -> tuple[str, ...]:
    return ("s:assistant",) if kind == "instructions" else ("s:assistant", f"a:{kind}s")


def _select_text(page: Page, kind: str, name: str) -> Locator:
    """Select a whole text in the tree; its column once every part is drawn."""
    _unfold(page, *_ancestors(kind))
    _row(page, _text_node(kind, name)).locator(".tt").click()
    column = page.locator(f"{TEXT}[data-text='{kind}:{name}']")
    expect(column).to_be_visible(timeout=10_000)
    expect(column.locator("[data-part]").first).to_be_visible(timeout=10_000)
    expect(page.locator(SELECTED)).to_have_attribute("data-node", _text_node(kind, name))
    return column


def _check(page: Page, served: dict, login: str, where: str) -> list[str]:
    not_here = _assistant(served, login)["captions"]["not_here"]
    return [f"{where}: {breach}" for breach in page.evaluate(CHECK, not_here)]


_PAYLOADS: dict[tuple[int, str], Any] = {}


def _assistant(served: dict, login: str) -> dict:
    key = (id(served), login)
    if key not in _PAYLOADS:
        _PAYLOADS[key] = _api(served, login, "/api/settings/assistant")
    return _PAYLOADS[key]


def _texts(served: dict, login: str) -> list[dict]:
    return _assistant(served, login)["texts"]


def _part_group(served: dict, login: str, part: str) -> str:
    instructions = next(t for t in _texts(served, login) if t["kind"] == "instructions")
    return next(p["group"] for p in instructions["parts"] if p["name"] == part)


def _instructions_node(served: dict, login: str) -> str:
    instructions = next(t for t in _texts(served, login) if t["kind"] == "instructions")
    return _text_node("instructions", instructions["name"])


def _view(page: Page, view: str) -> None:
    button = page.locator(f"{PANE} .text-view button[data-view='{view}']")
    button.click()
    expect(button).to_have_attribute("aria-pressed", "true")


# ---------------------------------------------------------------------------
# Opening, the overview and every way in
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("login", [REGULAR, ADMIN])
def test_the_overview_and_every_way_in(served, chromium_browser, login):
    overview = _api(served, login, "/api/settings")
    with _signed_in(chromium_browser, served, login) as page:
        _open(page)
        rows = page.locator(ROWS)
        expect(rows.locator(".lbl")).to_have_count(rows.count())
        served_ids = [row["id"] for row in overview["rows"]]
        shown = [rows.nth(i).get_attribute("data-section") for i in range(rows.count())]
        assert [s for s in shown if s in served_ids] == [s for s in served_ids if s in shown]
        for i in range(rows.count()):
            expect(rows.nth(i).locator(".val")).not_to_be_empty()
        expect(page.locator(SELECTED)).to_have_count(0)
        assert _leaks(page) == []
        breaches = _check(page, served, login, "overview")

        # Choosing a row selects it in the tree; the word Settings returns.
        page.click(f"{ROWS}[data-section='permissions']")
        expect(page.locator(SELECTED)).to_have_attribute("data-node", "s:permissions")
        page.click(HOME)
        expect(page.locator(ROWS).first).to_be_visible()
        expect(page.locator(SELECTED)).to_have_count(0)
        _close(page)

        # Cmd/Ctrl+, opens it on the overview.
        page.locator("body").click(position={"x": 5, "y": 5})
        page.keyboard.press(_hotkey(page, "Comma"))
        _opened(page)
        _close(page)

        # The palette's Settings command, and a palette Settings answer.
        page.keyboard.press(_hotkey(page, "k"))
        palette = page.locator(".command-palette-input")
        expect(palette).to_be_visible(timeout=5_000)
        palette.fill("Open settings")
        page.locator(".command-palette-item", has_text="Open settings").first.click()
        _opened(page)
        _close(page)
        page.keyboard.press(_hotkey(page, "k"))
        expect(palette).to_be_visible(timeout=5_000)
        palette.fill(FLOW_HELPER)
        answer = page.locator(".command-palette-item", has_text=FLOW_HELPER).first
        expect(answer).to_be_visible(timeout=10_000)
        answer.click()
        expect(page.locator(DRAWER)).to_have_attribute("open", "", timeout=5_000)
        expect(page.locator(SELECTED)).to_have_attribute(
            "data-node", _text_node("helper", FLOW_HELPER), timeout=10_000
        )
    assert not breaches, "\n".join(breaches)


# ---------------------------------------------------------------------------
# The tree
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("login", [REGULAR, ADMIN])
def test_the_tree_rules_hold_on_every_screen(served, chromium_browser, login):
    overview = _api(served, login, "/api/settings")
    breaches: list[str] = []
    with _signed_in(chromium_browser, served, login) as page:
        _open(page)
        for row in overview["rows"]:
            node = f"s:{row['id']}"
            if not _row(page, node).count():
                continue
            _row(page, node).locator(".tt").click()
            expect(page.locator(SELECTED)).to_have_attribute("data-node", node)
            if _row(page, node).get_attribute("aria-expanded") == "false":
                _unfold(page, node)
            expect(page.locator(f"{PANE} .osprey-loading-text:visible")).to_have_count(0)
            breaches += _check(page, served, login, f"screen {row['id']}")
            if row["id"] != "notes":
                breaches += [f"screen {row['id']}: {leak}" for leak in _leaks(page)]
        headings = 0
        for text in _texts(served, login):
            _select_text(page, text["kind"], text["name"])
            text_node = _text_node(text["kind"], text["name"])
            _unfold(page, text_node)
            breaches += _check(page, served, login, f"{text['kind']} {text['name']}")
            # Unfolded to its headings, every heading sits under its own part.
            folded = page.locator(f"{TREE} .tr[data-node^='{text_node}|'][aria-expanded='false']")
            for _ in range(500):
                if not folded.count():
                    break
                _unfold(page, folded.first.get_attribute("data-node"))
            breaches += _check(page, served, login, f"{text['kind']} {text['name']} unfolded")
            wrong, checked = page.evaluate(NESTING, text_node + "|")
            breaches += wrong
            headings += checked
        assert headings, "no text showed a heading row under a part"
    assert not breaches, "\n".join(breaches)


def test_the_tree_works_from_the_keyboard_alone(served, chromium_browser):
    login = REGULAR
    with _signed_in(chromium_browser, served, login) as page:
        _open(page)
        first = page.locator(f"{TREE} .tr[tabindex='0']")
        expect(first).to_have_count(1)
        first.focus()
        expect(first).to_have_attribute("data-node", "s:assistant")
        page.keyboard.press("ArrowLeft")
        expect(_row(page, "s:assistant")).to_have_attribute("aria-expanded", "false")
        page.keyboard.press("ArrowRight")
        expect(_row(page, "s:assistant")).to_have_attribute("aria-expanded", "true")
        page.keyboard.press("ArrowRight")
        focused = page.locator(f"{TREE} .tr:focus")
        expect(focused).to_have_attribute("data-node", _instructions_node(served, login))
        page.keyboard.press("ArrowDown")
        expect(focused).to_have_attribute("data-node", "a:helpers")
        page.keyboard.press("ArrowRight")
        expect(_row(page, "a:helpers")).to_have_attribute("aria-expanded", "true")
        page.keyboard.press("ArrowRight")
        helper = next(t for t in _texts(served, login) if t["kind"] == "helper")["name"]
        expect(focused).to_have_attribute("data-node", _text_node("helper", helper))
        page.keyboard.press("Enter")
        expect(page.locator(f"{TEXT}[data-text='helper:{helper}']")).to_be_visible(timeout=10_000)
        expect(page.locator(SELECTED)).to_have_attribute("data-node", _text_node("helper", helper))
        page.keyboard.press("End")
        last = page.locator(f"{TREE} .tr").last
        expect(focused).to_have_attribute("data-node", last.get_attribute("data-node"))
        page.keyboard.press(" ")
        expect(page.locator(SELECTED)).to_have_attribute(
            "data-node", last.get_attribute("data-node")
        )
        page.keyboard.press("Home")
        expect(focused).to_have_attribute("data-node", "s:assistant")


def test_a_jump_to_the_last_group_keeps_its_row_selected(served, chromium_browser):
    """The pane cannot bring the last group to its top; the clicked row stays selected."""
    with _signed_in(chromium_browser, served, REGULAR) as page:
        _open(page)
        _row(page, "s:permissions").locator(".tt").click()
        _unfold(page, "s:permissions")
        groups = page.locator(f"{TREE} .tr[data-node^='s:permissions'][aria-level='2']")
        if not groups.count():
            groups = page.locator(
                f"{TREE} .tr[data-node^='s:permissions']:not([data-node='s:permissions'])"
            )
        assert groups.count() > 1, "Permissions has fewer than two groups to jump between"
        last = groups.last
        node = last.get_attribute("data-node")
        last.locator(".tt").click()
        page.wait_for_timeout(800)
        expect(page.locator(SELECTED)).to_have_attribute("data-node", node)


# ---------------------------------------------------------------------------
# Reading a text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("login", [REGULAR, ADMIN])
def test_reading_a_text(served, chromium_browser, login):
    """The column's measure, heading and scroll in step, and the header never cut
    and at most two lines."""
    with _signed_in(chromium_browser, served, login) as page:
        _open(page)
        _select_text(page, "helper", FLOW_HELPER)
        if login == REGULAR:
            cpl = page.evaluate(CPL)
            assert cpl is not None and 70 <= cpl <= 90, (
                f"the text column reads {cpl} characters a line"
            )
        tree_width = page.locator(TREE_PANE).bounding_box()["width"]
        assert tree_width > 200 and page.locator(TREE).is_visible()

        headings = page.locator(
            f"{TREE} .tr[data-node^='t:helper:{FLOW_HELPER}|'][data-node*='|h:']"
        )
        if not headings.count():
            parts = page.locator(f"{TREE} .tr[data-node^='t:helper:{FLOW_HELPER}|p:']:not(.absent)")
            _unfold(page, parts.nth(parts.count() // 2).get_attribute("data-node"))
        rows = page.locator(f"{TREE} .tr[data-node^='t:helper:{FLOW_HELPER}|']:not(.absent)")
        target = rows.nth(rows.count() // 2)
        node = target.get_attribute("data-node")
        target.locator(".tt").click()
        expect(page.locator(SELECTED)).to_have_attribute("data-node", node)
        toc = page.locator(f"{TEXT} [data-toc]").evaluate_all(
            "(xs) => xs.map((x) => x.dataset.toc)"
        )
        title = target.locator(".tt").inner_text()
        wanted = next((t for t in toc if t.endswith("/" + title)), None) or next(
            t for t in toc if t == "part:" + node.split("|p:")[1].split("|")[0]
        )
        try:
            page.wait_for_function(
                f"(a) => {{ const o = ({ANCHOR_OFFSET})(a); return o >= 0 && o <= 90; }}",
                arg=wanted,
                timeout=10_000,
            )
        except PlaywrightTimeout:
            offset = page.evaluate(ANCHOR_OFFSET, wanted)
            pytest.fail(f"choosing {node} left its text {offset} px from the top")

        page.evaluate(SCROLL_TEXT, 0.85)
        expect(page.locator(SELECTED)).not_to_have_attribute("data-node", node, timeout=5_000)
        expect(page.locator(SELECTED)).to_have_count(1)

        breaches = []
        for width in (1280, 1100, 1024, 900, 800):
            page.set_viewport_size({"width": width, "height": 800})
            for text in _texts(served, login):
                if page.locator(BROWSE).is_visible() and not page.locator(TREE).is_visible():
                    page.click(BROWSE)
                _select_text(page, text["kind"], text["name"])
                breaches += [f"{width} px {text['name']}: {x}" for x in page.evaluate(HEADCUT)]
                if width == VIEWPORT["width"] and (lines := page.evaluate(HEAD_LINES)) > 2:
                    breaches.append(f"{text['kind']} {text['name']}: {lines} header lines")
        assert not breaches, "\n".join(breaches)


def test_a_narrow_panel_folds_the_tree_behind_browse(served, chromium_browser):
    with _signed_in(chromium_browser, served, REGULAR, {"width": 720, "height": 800}) as page:
        _open(page)
        expect(page.locator(BROWSE)).to_be_visible()
        expect(page.locator(TREE)).to_be_hidden()
        page.click(BROWSE)
        expect(page.locator(TREE)).to_be_visible()
        _row(page, "s:checks").locator(".tt").click()
        expect(page.locator(TREE)).to_be_hidden()
        expect(page.locator(f"{DRAWER} .settings-header-path")).to_contain_text(
            _row(page, "s:checks").locator(".tt").inner_text()
        )


def test_search_answers_headings_and_gives_the_tree_back(served, chromium_browser):
    overview = _api(served, REGULAR, "/api/settings")
    words = overview["search"]["copy"]
    heading = next(h for h in overview["search"]["headings"] if len(h["name"].split()) > 1)
    with _signed_in(chromium_browser, served, REGULAR) as page:
        _open(page)
        page.fill(FIND, heading["name"])
        answers = page.locator(FIND_ANSWERS)
        expect(answers).to_be_visible()
        expect(page.locator(TREE)).to_be_hidden()
        groups = answers.locator(".fhead").all_inner_texts()
        assert words["groups"]["headings"] in groups, groups
        page.fill(FIND, "channel")
        expect(answers.locator(".fhead")).not_to_have_count(0)
        assert len(answers.locator(".fhead").all_inner_texts()) >= 3
        page.fill(FIND, heading["name"])
        answer = answers.locator("button.fans[data-kind='heading']").first
        expect(answer).to_be_visible()
        answer.click()
        expect(page.locator(SELECTED)).to_have_count(1)
        expect(page.locator(SELECTED).locator(".tt")).to_have_text(heading["name"])
        page.fill(FIND, "")
        expect(answers).to_be_hidden()
        expect(page.locator(TREE)).to_be_visible()


def test_formatted_or_markdown_is_kept_per_login(served, chromium_browser):
    with _signed_in(chromium_browser, served, REGULAR) as page:
        _open(page)
        _select_text(page, "helper", FLOW_HELPER)
        _view(page, "markdown")
        expect(page.locator(f"{TEXT} .text-raw").first).to_be_visible()
        page.reload()
        wait_for_page_ready(page)
        _open(page)
        _select_text(page, "helper", FLOW_HELPER)
        expect(page.locator(f"{PANE} .text-view button[data-view='markdown']")).to_have_attribute(
            "aria-pressed", "true"
        )
        with _signed_in(chromium_browser, served, ADMIN) as other:
            _open(other)
            _select_text(other, "helper", FLOW_HELPER)
            expect(
                other.locator(f"{PANE} .text-view button[data-view='formatted']")
            ).to_have_attribute("aria-pressed", "true")
            expect(other.locator(f"{TEXT} .text-raw")).to_have_count(0)
        _view(page, "formatted")


# ---------------------------------------------------------------------------
# Every text, both logins
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("login", [REGULAR, ADMIN])
def test_every_text_opens_with_its_captions(served, chromium_browser, login):
    payload = _assistant(served, login)
    leads = payload["captions"]
    breaches: list[str] = []
    with _signed_in(chromium_browser, served, login) as page:
        _open(page)
        for view in ("formatted", "markdown"):
            for text in payload["texts"]:
                column = _select_text(page, text["kind"], text["name"])
                if (
                    page.locator(f"{PANE} .text-view button[data-view='{view}']").get_attribute(
                        "aria-pressed"
                    )
                    != "true"
                ):
                    _view(page, view)
                expect(column.locator(".text-head .text-does")).to_have_text(text["header"]["does"])
                expect(column.locator(".text-head .text-who")).to_contain_text(
                    text["header"]["who"]
                )
                where = f"{login} {view} {text['kind']} {text['name']}"
                breaches += [
                    f"{where}: {x}" for x in page.evaluate(CAPTIONS, [text["parts"], leads])
                ]
                breaches += _check(page, served, login, where)
        _view(page, "formatted")
    assert not breaches, "\n".join(breaches)


#: Parts holding a filled-in value, by the text that shows them: the time zone,
#: the deep-research opening and setup mode's common issues.
FILLED_IN = (
    ("instructions", "Instructions", "timezone"),
    ("helper", "logbook-deep-research", "helper-logbook-deep-research"),
    ("skill", "setup-mode", "skill-setup-mode-common-issues-catalog"),
)


def test_filled_in_values_name_their_setting(served, chromium_browser):
    payload = _assistant(served, ADMIN)
    with _signed_in(chromium_browser, served, ADMIN) as page:
        _open(page)
        for kind, name, part in FILLED_IN:
            text = next(t for t in payload["texts"] if (t["kind"], t["name"]) == (kind, name))
            fills = next(p for p in text["parts"] if p["name"] == part)["caption"]["fills"]
            assert fills, f"{part} names no setting it is filled in from"
            column = _select_text(page, kind, name)
            caption = column.locator(f".text-part[data-part='{part}'] > .text-cap")
            for fill in fills:
                expect(caption).to_contain_text(f"{payload['captions']['fills']} {fill}")


def test_a_text_holding_script_and_raw_html_renders_inert(served, chromium_browser):
    with _signed_in(chromium_browser, served, REGULAR) as page:
        _open(page)
        column = _select_text(page, "instructions", "Instructions")
        part = column.locator(f".text-part[data-part='{INERT_RULE}']")
        part.scroll_into_view_if_needed()
        body = part.locator(".text-md")
        expect(body).to_contain_text("Read every value back after a write.")
        assert body.locator("script, img[onerror], [onclick]").count() == 0
        if body.locator(".walk-raw-block").count():
            body.locator(".walk-raw-block").click()
        # A negative check: give any handler the click might have fired a
        # moment to run before reading the flags it would set.
        page.wait_for_timeout(300)
        ran = page.evaluate("() => [window.__walkScriptRan, window.__walkHandlerRan]")
        assert ran == [None, None]
        _view(page, "markdown")
        expect(part.locator(".text-raw")).to_contain_text("<script>")
        _view(page, "formatted")


# ---------------------------------------------------------------------------
# The folded dot
# ---------------------------------------------------------------------------


def _discard_tray(page: Page) -> None:
    """Throw away every proposed line with Discard all."""
    view = page.locator(f"{PANE} .tray-view")
    if not view.count():
        page.locator(f"{TRAY_BAR} button").last.click()
    expect(view).to_be_visible(timeout=10_000)
    lines = view.locator(".sl")
    expect(lines).not_to_have_count(0)
    discard = view.locator(".tray-acts button.discard")
    expect(discard).to_be_enabled()
    discard.click()
    expect(lines).to_have_count(0, timeout=10_000)
    # Nothing a late read of the tray answers brings a discarded line back.
    page.wait_for_timeout(500)
    expect(lines).to_have_count(0)
    expect(view.locator(".tray-error")).to_have_count(0)


def _spans(inner: Locator, outer: Locator, share: float = 0.9) -> None:
    """``inner`` is drawn at least ``share`` of ``outer``'s width, as the
    sketch draws it: the browser's default size is never the layout."""
    inside, around = inner.bounding_box(), outer.bounding_box()
    assert inside and around, "not on screen"
    assert inside["width"] >= share * around["width"], (
        f"{inside['width']:.0f} px of {around['width']:.0f} px"
    )


def _edit_in_place(page: Page, part: str, change) -> None:
    """Open ``part``'s editor, change its source and add the change to the tray."""
    section = page.locator(f"{TEXT} .text-part[data-part='{part}']")
    section.scroll_into_view_if_needed()
    section.hover()
    section.locator(".text-open").click()
    area = section.locator("textarea.text-edit")
    expect(area).to_be_visible()
    # The editor spans the text column, its buttons under it.
    _spans(area, page.locator(f"{TEXT} .text-doc").first)
    acts = section.locator(".text-edit-acts").bounding_box()
    assert acts["y"] >= area.bounding_box()["y"] + area.bounding_box()["height"] - 1
    area.fill(change(area.input_value()))
    section.locator("button.add-change").click()
    expect(area).to_have_count(0, timeout=10_000)


def test_the_folded_dot(served, chromium_browser):
    group = _part_group(served, REGULAR, SAFETY_PART)
    instructions = _instructions_node(served, REGULAR)
    group_node = f"{instructions}|g:{group}"
    dot = f"{TREE} .tr[data-node='{group_node}'] .mk.dot"
    with _signed_in(chromium_browser, served, REGULAR) as page:
        _open(page)
        # A folded group holding a safety rule with no change shows no dot.
        _select_text(page, "instructions", "Instructions")
        _unfold(page, instructions)
        _fold(page, group_node)
        expect(page.locator(dot)).to_have_count(0)
        # A change on a helper's part dots its folded text.
        _select_text(page, "helper", FLOW_HELPER)
        _edit_in_place(page, FLOW_PART, lambda text: text + "\nName the channel you found.\n")
        part_node = f"t:helper:{FLOW_HELPER}|p:{FLOW_PART}"
        part_row = _row(page, part_node)
        expect(part_row.locator(".mk")).to_have_count(1)
        # A heading inside the proposed part carries no mark of its own.
        _unfold(page, part_node)
        inside = page.locator(f"{TREE} .tr[data-node^='{part_node}|']")
        expect(inside).not_to_have_count(0)
        expect(inside.locator(".mk")).to_have_count(0)
        _fold(page, _text_node("helper", FLOW_HELPER))
        expect(_row(page, _text_node("helper", FLOW_HELPER)).locator(".mk.dot")).to_have_count(1)
        # A change on the safety rule dots its folded group.
        _select_text(page, "instructions", "Instructions")
        _unfold(page, group_node)
        _edit_in_place(page, SAFETY_PART, lambda text: text + "\nRead the value back.\n")
        _fold(page, group_node)
        expect(page.locator(dot)).to_have_count(1)
        _discard_tray(page)
    # The admin: another person's waiting request on the safety text counts.
    with _signed_in(chromium_browser, served, ADMIN) as page:
        _open(page)
        _select_text(page, "instructions", "Instructions")
        _unfold(page, instructions)
        _fold(page, group_node)
        expect(page.locator(dot)).to_have_count(1)
        _unfold(page, group_node)
        safety = _row(page, f"{instructions}|p:{SAFETY_PART}")
        expect(safety.locator(".mk")).to_have_count(1)


# ---------------------------------------------------------------------------
# Channels the table does not list
# ---------------------------------------------------------------------------


def test_an_unlisted_and_an_unknown_channel_are_staged(served, chromium_browser):
    not_listed = _api(served, REGULAR, "/api/settings/channel-limits/not-listed?q=&offset=0")[
        "rows"
    ][0]
    with _signed_in(chromium_browser, served, REGULAR) as page:
        _open(page)
        # Found by the tree's search.
        page.fill(FIND, not_listed["name"])
        answer = page.locator(f"{FIND_ANSWERS} button.fans[data-kind='channel']").filter(
            has=page.locator(".ft", has_text=re.compile(rf"^{re.escape(not_listed['name'])}$"))
        )
        expect(answer).to_have_count(1, timeout=10_000)
        answer.click()
        # The answer lands on its row in the Not listed table; the row opens
        # to the same editor, empty.
        found = page.locator(f"{PANE} tr.limits-row[data-name='{not_listed['name']}']")
        expect(found).to_be_visible(timeout=10_000)
        # The table fills the detail, whatever its rows hold.
        _spans(page.locator(f"{PANE} .limits-table"), page.locator(f"{PANE} .settings-detail"))
        found.click()
        editor = page.locator(f"{PANE} .limit-editor[data-name='{not_listed['name']}']")
        expect(editor).to_be_visible(timeout=10_000)
        _fill_limit(editor)
        # Entered through Add a channel: a name nothing knows, with its flag.
        page.fill(FIND, "")
        _row(page, "s:channel-limits").locator(".tt").click()
        page.locator(f"{PANE} .limits-add button.add-channel").click()
        page.fill(f"{PANE} .limits-add input[name='channel']", UNKNOWN_CHANNEL)
        unknown = page.locator(f"{PANE} .limit-editor[data-name='{UNKNOWN_CHANNEL}']")
        expect(unknown.locator(".flag")).to_be_visible(timeout=10_000)
        _fill_limit(unknown)
        # Both wait in the tray, the unknown one flagged.
        page.locator(f"{TRAY_BAR} button").last.click()
        view = page.locator(f"{PANE} .tray-view")
        expect(view.locator(f".sl[data-handle='limits:{not_listed['name']}']")).to_be_visible()
        line = view.locator(f".sl[data-handle='limits:{UNKNOWN_CHANNEL}']")
        expect(line.locator(".flag.unknown")).to_be_visible()
        assert _leaks(page) == []
        _discard_tray(page)


def _fill_limit(editor: Locator) -> None:
    for name in ("min_value", "max_value", "max_step"):
        editor.locator(f"input[name='{name}']").fill(str(LIMIT[name]))
    editor.locator("button.add-change").click()
    expect(editor).to_have_count(0, timeout=10_000)


# ---------------------------------------------------------------------------
# Requests: accept all, and the text-request flow
# ---------------------------------------------------------------------------


def _incoming(page: Page) -> Locator:
    page.click(HOME)
    page.click(f"{ROWS}[data-section='incoming']")
    detail = page.locator(f"{PANE} .settings-detail[data-section='incoming']")
    expect(detail).to_be_visible(timeout=10_000)
    expect(detail.locator(".sl").first).to_be_visible(timeout=10_000)
    return detail


def _accept_all(served: dict, chromium_browser, channel: str) -> None:
    """Send a limit line on ``channel`` and a text line; the admin accepts all."""
    alice = _door(served, REGULAR)
    text_handle = f"text:{ACCEPT_ALL_PART}"
    _stage(alice, REGULAR, f"limits:{channel}", LIMIT)
    _stage(
        alice,
        REGULAR,
        text_handle,
        _current(alice, REGULAR, text_handle).rstrip("\n") + "\n\nSay which list you read.\n",
    )
    _send(alice, REGULAR)
    with _signed_in(chromium_browser, served, ADMIN) as page:
        _open(page)
        detail = _incoming(page)
        limit_line = detail.locator(f".sl[data-handle='limits:{channel}']")
        # The text line just sent: an earlier Accept all may have left one too.
        text_line = detail.locator(f".sl[data-handle='{text_handle}']").last
        expect(limit_line).to_be_visible()
        expect(text_line).to_be_visible()
        text_id = text_line.get_attribute("data-line")
        waiting_texts = detail.locator(f".sl[data-handle='{text_handle}']").count()
        detail.locator(".incoming-bar button.accept-all").click()
        expect(detail.locator(".incoming-note")).to_be_visible(timeout=10_000)
        # Every waiting text line is left, an earlier one too; the limit line is not.
        skipped = detail.locator(".incoming-skipped .skipped-line")
        expect(skipped.and_(page.locator(f"[data-line='{text_id}']"))).to_have_count(waiting_texts)
        expect(skipped.and_(page.locator(f"[data-line='limits:{channel}']"))).to_have_count(0)
    states = {
        line["handle"]: line["state"]
        for item in _api(served, ADMIN, f"{CHANGES}/admin/incoming")["requests"]
        for line in item["lines"]
    }
    assert states[f"limits:{channel}"] == "accepted", states
    assert states[text_handle] != "accepted", states


def test_accept_all_accepts_the_limit_line_and_leaves_the_text_line(served, chromium_browser):
    not_listed = _api(served, REGULAR, "/api/settings/channel-limits/not-listed?q=&offset=0")
    _accept_all(served, chromium_browser, not_listed["rows"][1]["name"])


def test_accept_all_accepts_a_listed_channels_limit_line(served, chromium_browser):
    listed = _api(served, REGULAR, "/api/settings/channel-limits")["rows"][0]["name"]
    _accept_all(served, chromium_browser, listed)


#: The approval policy behind "Never runs".
NEVER_RUNS = "refuse"


def _pick_never_runs(page: Page, served: dict, login: str) -> tuple[Locator, str]:
    """Pick "Never runs" on the walk's permission row.

    Returns the tray view, opened, and the words the row showed before the pick.
    """
    rows = [
        row
        for group in _api(served, login, "/api/settings/permissions")["groups"]
        for row in group["rows"]
        if (row.get("change") or {}).get("handle") == PERMISSION_ROW
    ]
    assert len(rows) == 1, rows
    (row,) = rows
    assert NEVER_RUNS in row["change"]["values"], row["change"]
    assert row["change"]["current"] != NEVER_RUNS, row["change"]
    _open(page)
    _row(page, "s:permissions").locator(".tt").click()
    select = page.locator(f"{PANE} div.row[data-name='{row['label']}'] select")
    expect(select).to_be_visible(timeout=10_000)
    expect(select.locator(f"option[value='{NEVER_RUNS}']")).to_have_text("Never runs")
    select.select_option(NEVER_RUNS)
    expect(select).to_have_class(re.compile(r"\bis-proposed\b"), timeout=10_000)
    page.locator(f"{TRAY_BAR} button").last.click()
    view = page.locator(f"{PANE} .tray-view")
    line = view.locator(f".sl[data-handle='{PERMISSION_ROW}']")
    expect(line).to_be_visible(timeout=10_000)
    # The line reads each side in the row's own words.
    expect(line.locator(".vals")).to_have_text(f"{row['value']} → Never runs")
    # A move to "Never runs" only tightens: never loosens, never acts outside.
    expect(line.locator(".mark")).to_have_count(1)
    expect(line.locator(".mark.mark-tightens")).to_have_count(1)
    return view, row["value"]


def _assert_never_runs_words(lines: list[dict], was: str) -> None:
    """Every served line on the walk's permission row reads ``was -> Never runs``."""
    for line in lines:
        assert (line["old_word"], line["new_word"]) == (was, "Never runs"), line


def _permission_lines(served: dict) -> list[dict]:
    """The lines on the walk's permission row to "Never runs", as the admin is served them."""
    return [
        line
        for item in _api(served, ADMIN, f"{CHANGES}/admin/incoming")["requests"]
        for line in item["lines"]
        if line["handle"] == PERMISSION_ROW
    ]


def test_never_runs_picked_by_a_regular_login_is_a_request(served, chromium_browser):
    with _signed_in(chromium_browser, served, REGULAR) as page:
        view, was = _pick_never_runs(page, served, REGULAR)
        view.locator("button.send").click()
        dialog = page.locator(".settings-review-dialog")
        expect(dialog).to_be_visible()
        dialog.locator("button.primary").last.click()
        expect(dialog).to_be_hidden(timeout=10_000)
    lines = _permission_lines(served)
    assert len(lines) == 1, lines
    assert lines[0]["state"] != "accepted", lines
    _assert_never_runs_words(lines, was)


def test_never_runs_picked_by_the_admin_goes_straight_to_accepted(served, chromium_browser):
    with _signed_in(chromium_browser, served, ADMIN) as page:
        view, was = _pick_never_runs(page, served, ADMIN)
        view.locator("button.accept").click()
        expect(view.locator(f".sl[data-handle='{PERMISSION_ROW}']")).to_have_count(
            0, timeout=10_000
        )
        detail = _incoming(page)
        expect(
            detail.locator(f".incoming-accepted [data-handle='{PERMISSION_ROW}']")
        ).not_to_have_count(0, timeout=10_000)
    lines = _permission_lines(served)
    states = sorted(line["state"] for line in lines)
    assert len(states) == 2 and states.count("accepted") == 1, states
    accepted = [line for line in lines if line["state"] == "accepted"]
    _assert_never_runs_words(accepted, was)


def test_the_text_request_flow(served, chromium_browser):
    with _signed_in(chromium_browser, served, REGULAR) as page:
        _open(page)
        _select_text(page, "helper", FLOW_HELPER)
        section = page.locator(f"{TEXT} .text-part[data-part='{FLOW_PART}']")
        section.scroll_into_view_if_needed()
        section.hover()
        opener = section.locator(".text-open")
        expect(opener).to_be_visible()
        opener.click()
        area = section.locator("textarea.text-edit")
        source = area.input_value()
        assert FLOW_FILL in source, "the editor does not hold the part's raw Markdown"
        word = re.search(r"\b[a-z]{6,}\b", source.split("\n", 2)[-1]).group(0)
        area.fill(source.replace(word, word.upper(), 1))
        editing = _check(page, served, REGULAR, "editor open")
        section.locator("button.add-change").click()
        expect(_row(page, f"t:helper:{FLOW_HELPER}|p:{FLOW_PART}").locator(".mk")).to_have_count(1)
        expect(page.locator(TRAY_BAR)).to_be_visible()
        page.locator(f"{TRAY_BAR} button").last.click()
        view = page.locator(f"{PANE} .tray-view")
        line = view.locator(f".sl[data-handle='text:{FLOW_PART}']")
        expect(line).to_be_visible(timeout=10_000)
        expect(line.locator(".settings-diff mark")).not_to_have_count(0)
        expect(line.locator(".lbl")).not_to_be_empty()
        label = line.locator(".lbl").inner_text()
        breaches = editing + _check(page, served, REGULAR, "tray")
        view.locator("button.send").click()
        dialog = page.locator(".settings-review-dialog")
        expect(dialog).to_be_visible()
        breaches += _check(page, served, REGULAR, "send dialog")
        dialog.locator("button.primary").last.click()
        expect(dialog).to_be_hidden(timeout=10_000)
        assert not breaches, "\n".join(breaches)

    with _signed_in(chromium_browser, served, ADMIN) as page:
        _open(page)
        detail = _incoming(page)
        mine = (
            detail.locator(f".sl[data-handle='text:{FLOW_PART}']")
            .filter(has=page.locator("button.accept"))
            .last
        )
        expect(mine.locator(".lbl")).to_have_text(label)
        expect(mine.locator(".settings-diff mark")).not_to_have_count(0)
        mine.locator("button.accept").click()
        expect(mine.locator("button.accept")).to_have_count(0, timeout=10_000)

        # The safety line needs its typed name: its opening heading.
        safety = detail.locator(f".sl[data-handle='text:{SAFETY_PART}']")
        expect(safety.locator(".readers")).not_to_be_empty()
        safety.locator("button.accept").click()
        typed = safety.locator("input.typed-name")
        expect(typed).to_be_visible()
        waiting = _safety_line(served)
        assert waiting["typed_name"], waiting
        typed.fill(waiting["typed_name"])
        safety.locator("button.accept").click()
        expect(safety.locator("button.accept")).to_have_count(0, timeout=10_000)
        assert _check(page, served, ADMIN, "incoming") == []
        assert _leaks(page) == []

        # The prepared pull request names the line by its label, with its readers.
        detail.locator(".incoming-accepted button.prepare").click()
        prepare = page.locator(".incoming-prepare")
        expect(prepare).to_be_visible(timeout=10_000)
        expect(prepare.locator(".prepare-file").first).to_be_visible()
        expect(prepare).to_contain_text(label)
        expect(prepare).to_contain_text(waiting["label"])
        prepare.locator("button.prepare-go").click()
        expect(prepare.locator("a.prepare-open")).to_be_visible(timeout=20_000)
    # The pull request itself: each text line by its label, naming its readers.
    (pull,) = served["forge"].requests_created
    for shown in (label, waiting["label"]):
        assert shown in pull["description"], pull["description"]
    for reader in waiting["readers"]:
        assert (reader["name"] or reader["audience"]) in pull["description"], pull["description"]


def _safety_line(served: dict) -> dict:
    """Another person's waiting line on the safety text, as the admin is served it."""
    return next(
        line
        for item in _api(served, ADMIN, f"{CHANGES}/admin/incoming")["requests"]
        for line in item["lines"]
        if line["handle"] == f"text:{SAFETY_PART}"
    )
