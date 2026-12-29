"""Frame screenshots of every state the approved sketch's walk draws, for alice and carol.

Usage::

    python -m tests.fixtures.settings_walk.pairs OUT [--serve SERVE_JSON]

With ``--serve`` it drives a walk already served by ``python -m
tests.fixtures.settings_walk.serve`` (the path of its ``serve.json``); without
it, it builds and serves a fresh walk under a temporary directory. For each of
the sketch's 31 Show states (its ``TOUR``, numbered as the sketch numbers
them) it writes ``frame-NN-alice.png`` and ``frame-NN-carol.png`` into OUT,
full window at the sketch's 1440 x 900, the narrow states with the panel
dragged to the sketch's 620 px. Every state starts from a fresh load, so the
tree's folds and scroll never carry over; what the walk sends and stages does. The sketch's own shots of the same states come from the sketch's
``src/walk.py`` (``tNN.png``), so the two sit side by side state by state.

A state the frame draws for one login only (the admin's live switches and
incoming requests, the regular login's own requests) is shot for the other
login as that login's same screen, which says it has nothing there or is
absent from the tree; the printed table says which.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

from tests.fixtures.settings_walk import ADMIN, REGULAR, build_walk, walk_rows
from tests.fixtures.settings_walk.serve import serving
from tests.interfaces._browser import wait_for_page_ready
from tests.interfaces.conftest import _DISMISS_TOUR

WINDOW = {"width": 1440, "height": 900}
NARROW_PANEL = 620
DRAWER = "#settings-drawer"
PAGE = "#settings-page"
TREE = f"{PAGE} .settings-tree"
PANE = f"{PAGE} .settings-pane"
TEXT = f"{PANE} .settings-text"
FIND = f"{PAGE} .settings-tree-pane .settings-find input[type='search']"
TRAY_BAR = f"{DRAWER} .tray-bar"
HELPER = "t:helper:channel-finder"
PART = "helper-channel-finder-guidelines"
SIGNED_OUT = "This session is not signed in"


#: The part each page's state left under the pointer, by page id: the shot
#: puts the pointer back on it after the rest that clears stray hovers.
_HOVER: dict[int, str] = {}


def _rest(page, ms: int = 400) -> None:
    page.mouse.move(0, 0)
    page.wait_for_timeout(ms)
    part = _HOVER.get(id(page))
    if part and page.locator(f"{TEXT} [data-part='{part}']").count():
        _hover(page, part)


def _row(page, node: str):
    return page.locator(f"{TREE} .tr[data-node='{node}']")


def _home(page) -> None:
    if page.locator(f"{DRAWER}[open]").count() == 0:
        page.click("#more-btn")
        page.click("#more-settings")
    else:
        if page.locator(FIND).is_visible():
            page.fill(FIND, "")
        page.click(f"{DRAWER} .settings-home")
    page.locator(f"{PANE} .settings-overview").wait_for(timeout=10_000)
    page.locator(f"{TREE} .tr").first.wait_for(state="attached", timeout=10_000)


def _unfold(page, *nodes: str) -> None:
    for node in nodes:
        row = _row(page, node)
        row.wait_for(timeout=10_000)
        if row.get_attribute("aria-expanded") == "false":
            row.locator(".dis").first.click()
            page.wait_for_timeout(150)


def _unfold_all(page, prefix: str) -> None:
    """Unfold every folded row under ``prefix`` until none is left."""
    for _ in range(6):
        folded = page.locator(f"{TREE} .tr[data-node^='{prefix}'][aria-expanded='false']")
        if not folded.count():
            return
        for i in range(folded.count() - 1, -1, -1):
            folded.nth(i).locator(".dis").first.click()
        page.wait_for_timeout(150)


def _select(page, node: str, *ancestors: str) -> None:
    _unfold(page, *ancestors)
    _row(page, node).locator(".tt").first.click()
    page.locator(f"{TREE} .tr[data-node='{node}'][aria-selected='true']").wait_for(timeout=10_000)
    page.wait_for_timeout(300)


def _text(page, kind: str, name: str) -> None:
    ancestors = ("s:assistant",) if kind == "instructions" else ("s:assistant", f"a:{kind}s")
    _select(page, f"t:{kind}:{name}", *ancestors)
    page.locator(f"{TEXT}[data-text='{kind}:{name}'] [data-part]").first.wait_for(timeout=10_000)


def _instructions(page) -> str:
    _unfold(page, "s:assistant")
    node = page.locator(f"{TREE} .tr[data-node^='t:instructions:']").first.get_attribute(
        "data-node"
    )
    _text(page, "instructions", node.split(":", 2)[2])
    return node


def _section(page, section: str) -> bool:
    row = _row(page, f"s:{section}")
    try:
        row.wait_for(state="attached", timeout=10_000)
    except Exception:
        return False
    row.locator(".tt").first.click()
    page.locator(f"{PANE} .settings-detail").first.wait_for(timeout=10_000)
    page.wait_for_timeout(400)
    return True


def _hover(page, part: str) -> None:
    section = page.locator(f"{TEXT} [data-part='{part}']").first
    section.scroll_into_view_if_needed()
    section.hover()
    page.wait_for_timeout(300)


def _focus(page, part: str) -> None:
    """Put the pointer on *part*, and keep it there for the shot."""
    _HOVER[id(page)] = part
    _hover(page, part)


def _child(page, parent: str, words: str) -> bool:
    _unfold(page, parent)
    child = page.locator(f"{TREE} .tr[data-node^='{parent}|']").filter(has_text=words)
    if not child.count():
        return False
    child.first.locator(".tt").first.click()
    page.wait_for_timeout(400)
    return True


def _view(page, view: str) -> None:
    page.locator(f"{PANE} .text-view button[data-view='{view}']").click()
    page.wait_for_timeout(300)


# --- the states, numbered as the sketch's TOUR -------------------------------


def s_overview(page):
    _home(page)


def s_helper(page):
    _home(page)
    _text(page, "helper", "channel-finder")


def s_jump(page):
    s_helper(page)
    _unfold_all(page, HELPER)
    rows = page.locator(f"{TREE} .tr[data-node^='{HELPER}|']")
    rows.locator(".tt").get_by_text("Terminology Mapping", exact=True).first.click()
    page.wait_for_timeout(500)


def s_scroll(page):
    s_helper(page)
    _unfold_all(page, HELPER)
    page.evaluate(
        """(sel) => {
          let el = document.querySelector(sel);
          while (el && !(el.scrollHeight > el.clientHeight + 4 &&
                 /(auto|scroll)/.test(getComputedStyle(el).overflowY))) el = el.parentElement;
          if (el) el.scrollTop = 0.62 * (el.scrollHeight - el.clientHeight);
        }""",
        TEXT,
    )
    page.wait_for_timeout(500)


def s_markdown(page):
    s_helper(page)
    _view(page, "markdown")


def s_pointer(page):
    s_helper(page)
    _focus(page, PART)


def _editor(page):
    section = page.locator(f"{TEXT} .text-part[data-part='{PART}']")
    _focus(page, PART)
    section.locator(".text-open").click()
    area = section.locator("textarea.text-edit")
    area.wait_for(timeout=10_000)
    return section, area


def s_inline(page):
    s_helper(page)
    section, area = _editor(page)
    area.fill(area.input_value().rstrip("\n") + "\n\nGive single channel addresses, not ranges.\n")
    area.focus()


def s_staged(page):
    s_helper(page)
    if not page.locator(f"{TREE} .tr[data-node^='{HELPER}|'] .mk").count():
        section, area = _editor(page)
        area.fill(
            area.input_value().rstrip("\n") + "\n\nGive single channel addresses, not ranges.\n"
        )
        section.locator("button.add-change").click()
        area.wait_for(state="detached", timeout=10_000)
    _unfold(page, HELPER)
    _focus(page, PART)


def s_tray(page):
    s_staged(page)
    _HOVER.pop(id(page), None)
    page.locator(f"{TRAY_BAR} button").last.click()
    page.locator(f"{PANE} .tray-view .sl").first.wait_for(timeout=10_000)
    page.wait_for_timeout(300)


def s_setup_mode(page):
    _home(page)
    _unfold(page, "s:assistant", "a:skills")
    if not _row(page, "t:skill:setup-mode").count():
        _select(page, "a:skills", "s:assistant")
        return "no /setup-mode for this login: its skills group"
    _text(page, "skill", "setup-mode")
    _unfold_all(page, "t:skill:setup-mode")


def s_pyaml(page):
    _home(page)
    _text(page, "skill", "pyaml-tools")
    _unfold_all(page, "t:skill:pyaml-tools")


def s_instructions(page):
    _home(page)
    _instructions(page)


def s_instructions_open(page):
    _home(page)
    node = _instructions(page)
    _unfold_all(page, node)
    _focus(page, "error-handling")


def s_timezone(page):
    _home(page)
    _instructions(page)
    part = page.locator(f"{TEXT} [data-part*='timezone']").first.get_attribute("data-part")
    _focus(page, part)


def s_permissions(page):
    _home(page)
    if not _child(page, "s:permissions", "Bluesky"):
        _section(page, "permissions")
        return "no Bluesky group: Permissions"


def s_permissions_fixed(page):
    _home(page)
    _section(page, "permissions")
    fixed = page.locator(f"{PANE} .settings-detail").get_by_text("Fixed", exact=False).first
    if fixed.count():
        fixed.click()
        page.wait_for_timeout(300)


def s_limits(page):
    _home(page)
    _section(page, "channel-limits")


def s_limit_open(page):
    s_limits(page)
    row = page.locator(f"{PANE} tr.limits-row[data-name='BR:MAG:HCM:01:CURRENT:SP']")
    if not row.count():
        row = page.locator(f"{PANE} tr.limits-row").first
    row.click()
    page.wait_for_timeout(400)


def s_checks(page):
    _home(page)
    _section(page, "checks")


def s_checks_switch(page):
    _home(page)
    if not _child(page, "s:checks", "review"):
        _section(page, "checks")
        return "no code-review check row: Checks"


def s_notes(page):
    _home(page)
    _section(page, "notes")


def _switch_off(page) -> str | None:
    """Turn code review off with a reason from under its check on Checks, unless it is off.

    Code review only, as the sketch draws: never a watchdog. Returns what
    refused it, if anything did; a build with code review off offers no switch.
    """
    row = page.locator(f"{PANE} .live-control[data-switch='code_review']")
    try:
        row.wait_for(timeout=10_000)
    except Exception:
        return "no code review switch: code review is off in this build, Checks as it is"
    page.wait_for_timeout(300)
    # By its exact words: the section's (?) tip also says "turn off".
    off = row.locator("button.osprey-btn").get_by_text("Turn off", exact=True).first
    if not off.count():
        return None
    off.click()
    dialog = page.locator(".live-switch-dialog")
    try:
        dialog.wait_for(timeout=10_000)
    except Exception:
        return "Turn off opened no dialog: the switches as they are"
    dialog.locator("input").first.fill("Notebook rerun during the owl shift")
    dialog.locator("button.primary").last.click()
    try:
        dialog.wait_for(state="detached", timeout=10_000)
    except Exception:
        refused = dialog.inner_text().replace("\n", " ")[-160:]
        page.keyboard.press("Escape")
        return f"switch-off refused: {refused}"
    page.wait_for_timeout(400)
    return None


def s_overview_off(page):
    _home(page)
    if _section(page, "checks"):
        refused = _switch_off(page)
        _home(page)
        return refused
    return "no Checks for this login: the overview"


def s_my_requests(page):
    _home(page)
    if not _section(page, "requests"):
        return "no change requests of this login: the overview"


def s_incoming(page):
    _home(page)
    if not _section(page, "incoming"):
        return "no incoming requests for this login: the overview"


def s_prepare(page):
    if s_incoming(page):
        return "no incoming requests for this login: the overview"
    detail = page.locator(f"{PANE} .settings-detail")
    accept = detail.locator(".sl button.accept")
    if accept.count() and not detail.locator(".incoming-accepted button.prepare").count():
        accept.first.click()
        page.wait_for_timeout(800)
    prepare = detail.locator(".incoming-accepted button.prepare")
    if not prepare.count():
        return "nothing accepted to prepare"
    prepare.click()
    page.locator(".incoming-prepare").wait_for(timeout=10_000)
    # The scrim fades in: shoot it once it is fully drawn, never mid-fade.
    page.wait_for_function(
        "() => getComputedStyle(document.querySelector('.settings-review-overlay')).opacity === '1'",
        timeout=10_000,
    )
    page.wait_for_timeout(500)


def s_search(page):
    _home(page)
    page.fill(FIND, "write")
    page.locator(f"{PAGE} .settings-find-answers .fans").first.wait_for(timeout=10_000)


def s_narrow(page):
    """The sketch's narrow window: a 620 px panel in the 1440 x 900 window,
    dragged there by the drawer's own resize handle."""
    s_helper(page)
    handle = page.locator(f"{DRAWER} .drawer-resize-handle")
    box = handle.bounding_box()
    y = box["y"] + box["height"] / 2
    page.mouse.move(box["x"] + box["width"] / 2, y)
    page.mouse.down()
    page.mouse.move(WINDOW["width"] - NARROW_PANEL, y, steps=12)
    page.mouse.up()
    page.wait_for_timeout(500)
    width = page.locator(DRAWER).bounding_box()["width"]
    if abs(width - NARROW_PANEL) > 8:
        return f"the panel narrows to {width:.0f} px, not {NARROW_PANEL}"


def s_narrow_open(page):
    note = s_narrow(page)
    page.click(f"{DRAWER} .settings-browse")
    page.wait_for_timeout(400)
    return note


def s_moved(page):
    s_helper(page)
    _unfold(page, HELPER)
    _focus(page, PART)
    return "no merged deployment in the walk: the text before the merge"


#: (sketch Show index, title, state)
STATES: list[tuple[int, str, Callable]] = [
    (0, "Opening Settings (alice)", s_overview),
    (1, "Opening Settings (carol)", s_overview),
    (2, "A helper: channel finder", s_helper),
    (3, "Heading in the tree scrolls the text", s_jump),
    (4, "Scrolling moves the highlight", s_scroll),
    (5, "Markdown", s_markdown),
    (6, "A part under the pointer", s_pointer),
    (7, "Changing one part, in place", s_inline),
    (10, "A long skill: /setup-mode (carol)", s_setup_mode),
    (11, "A skill with a part made from settings", s_pyaml),
    (12, "Instructions (alice)", s_instructions),
    (13, "Instructions (carol), unfolded", s_instructions_open),
    (14, "A rule with a filled-in value", s_timezone),
    (15, "Permissions (alice)", s_permissions),
    (16, "Permissions (carol)", s_permissions_fixed),
    (17, "Channel limits (alice)", s_limits),
    (18, "Channel limits: one row open (carol)", s_limit_open),
    (19, "Checks (alice)", s_checks),
    (20, "Checks with live switches (carol)", s_checks_switch),
    (21, "Notes", s_notes),
    (27, "Search above the tree", s_search),
    (28, "Narrow window: the tree folded", s_narrow),
    (29, "Narrow window: the tree open", s_narrow_open),
    (30, "Changed by this deployment, OSPREY moved", s_moved),
    # the states that change what the deployment holds come last
    (8, "A proposed change: tree mark and tray bar", s_staged),
    (9, "Proposed changes: one text change", s_tray),
    (23, "The overview with a switch off (carol)", s_overview_off),
    (24, "Your change requests (alice)", s_my_requests),
    (25, "Incoming change requests (carol)", s_incoming),
    (26, "Pull request (carol)", s_prepare),
]


def _ready(page) -> None:
    wait_for_page_ready(page)
    page.locator("#more-btn:enabled").wait_for(timeout=15_000)


def _load(page) -> None:
    page.reload(wait_until="domcontentloaded")
    _ready(page)


def _send(page) -> None:
    """Send the regular login's staged change, so carol has a request waiting."""
    s_tray(page)
    page.locator(f"{PANE} .tray-view button.send").click()
    dialog = page.locator(".settings-review-dialog")
    dialog.wait_for(timeout=10_000)
    dialog.locator("button.primary").last.click()
    dialog.wait_for(state="hidden", timeout=10_000)
    page.locator(f"{PANE} .tray-view .sl").first.wait_for(state="detached", timeout=10_000)


def _fresh(page) -> None:
    """Load the page again with the panel at its own width: the tree starts
    folded and at its top, as every state of the sketch does."""
    page.evaluate(
        """() => { for (const key of Object.keys(localStorage))
                     if (key.includes('settings-width')) localStorage.removeItem(key); }"""
    )
    _load(page)


def shoot(served: dict, out: Path, only: set[int] | None = None) -> list[tuple[int, str, str, str]]:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    table: list[tuple[int, str, str, str]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        pages = {}
        try:
            for login in (REGULAR, ADMIN):
                context = browser.new_context(viewport=WINDOW)
                context.add_init_script(_DISMISS_TOUR)
                context.set_default_timeout(15_000)
                page = context.new_page()
                page.on("dialog", lambda d: d.accept())
                page.goto(served["logins"][login]["login_url"], wait_until="domcontentloaded")
                _ready(page)
                pages[login] = page
            sent = False
            for index, title, state in STATES:
                if index in (24, 25, 26) and not sent and (not only or index in only):
                    sent = True
                    # Sent, the request is listed under Your change requests,
                    # a section the page lists from its next load on.
                    _send(pages[REGULAR])
                    _load(pages[REGULAR])
                if only and index not in only:
                    continue
                for login in (REGULAR, ADMIN):
                    page = pages[login]
                    page.set_viewport_size(WINDOW)
                    _HOVER.pop(id(page), None)
                    _fresh(page)
                    try:
                        note = state(page) or ""
                    except Exception as error:
                        note = f"FAILED: {str(error).splitlines()[0]}"
                    _rest(page)
                    signed_out = [
                        f.url for f in page.frames if SIGNED_OUT in (f.content() if f.url else "")
                    ]
                    if signed_out:
                        note += f" SIGNED OUT in {signed_out}"
                    path = out / f"frame-{index:02d}-{login}.png"
                    page.screenshot(path=str(path))
                    table.append((index, title, login, note))
                    print(f"{index:2} {login:5} {title}: {note or 'ok'}", flush=True)
                    if state is s_markdown:
                        _view(page, "formatted")
        finally:
            browser.close()
    return sorted(table)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="where the frame screenshots go")
    parser.add_argument("--serve", type=Path, help="serve.json of a walk already served")
    parser.add_argument(
        "--only", type=int, nargs="+", help="shoot only these sketch states (by its number)"
    )
    args = parser.parse_args(argv)
    with ExitStack() as stack:
        if args.serve:
            served = json.loads(args.serve.read_text(encoding="utf-8"))
        else:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="settings-pairs-")))
            walk = build_walk(root, service=True)
            walk_rows(walk)
            served = stack.enter_context(serving(walk))
        table = shoot(served, args.out, set(args.only or ()))
    return 1 if any(note.startswith("FAILED") or "SIGNED OUT" in note for *_, note in table) else 0


if __name__ == "__main__":
    sys.exit(main())
