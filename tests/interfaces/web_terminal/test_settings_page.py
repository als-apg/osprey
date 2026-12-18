"""Browser walks over the settings page, served from real fixture renders.

Each walk serves a copy of one fixture render through a real uvicorn web
terminal (the render is the hub's project and its ``config.yml`` the hub's
config, so the admin flag comes from the render itself), opens the Settings
drawer the operator's way and walks the page:

- regular: the first screen's five rows; search answers for a listed and a
  refused channel, a permission, a helper and a skill, each opening its
  detail; a channel the table does not list, found under the Not listed
  filter; every detail; no safety switch anywhere.
- admin: the same five rows; a switch turned off and on from Checks with its
  live state following; the settings-editing skill listed.
- person: the person's own approval choice and extra skill, each marked
  ``this login only``.
- no limits file: the empty state worded by the limits mode.

Every screen the walks reach is checked for page-written text that names a
tool id, a config key, a file path or a Claude Code name. Text that quotes the
render (channel names, helper and skill names and descriptions, authored
bodies, channel descriptions) and the Notes detail are not page-written and
are left out.

Expected names and values come from the payload functions over the same
render, never from hardcoded demo data.

Run:
    .venv/bin/pytest tests/interfaces/web_terminal/test_settings_page.py -p no:xdist -v

Skips cleanly when the chromium headless binary is not installed.
"""

# ruff: noqa: F811
from __future__ import annotations

import contextlib
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from osprey.interfaces.web_terminal.settings_page import payload
from osprey.interfaces.web_terminal.settings_page.render_reader import RenderFacts, read_render
from osprey.settings_registry import registry
from tests.interfaces._hub import hub_server
from tests.interfaces.conftest import _launched_browser
from tests.interfaces.web_terminal.settings_page.conftest import (  # noqa: F401
    PERSON_CHOICE,
    PERSON_SKILL,
    FixtureRenders,
    fixture_renders,
)
from tests.interfaces.web_terminal.settings_page.test_no_ids_on_page import (
    _CLAUDE_CODE,
    _FILE_EXTENSION,
    _LEADING_SLASH,
    _TOKEN,
    _TOOL_ID,
)
from tests.interfaces.web_terminal.test_osprey_drawer import (
    VIEWPORT,
    _goto,
    _open_settings_drawer,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from playwright.sync_api import Locator, Page

with contextlib.suppress(ImportError):  # the browser items skip without it
    from playwright.sync_api import expect

pytestmark = [pytest.mark.browser, pytest.mark.slow]


@pytest.fixture(scope="module")
def chromium_browser() -> Iterator[Any]:
    """One Chromium for the module; every walk opens its own page."""
    with _launched_browser("chromium") as browser:
        yield browser


# ---------------------------------------------------------------------------
# Selectors
# ---------------------------------------------------------------------------

PAGE = "#settings-page"
ROWS = f"{PAGE} .settings-rows button.row[data-section]"
BACK = f"{PAGE} .vhead button.back"
TITLE = f"{PAGE} .vhead .t-title"
TREE = f"{PAGE} .settings-tree-pane"
FIND_INPUT = f"{TREE} .settings-find input[type='search']"
FIND_ANSWERS = f"{TREE} .settings-find-answers"
HOME = "#settings-drawer .settings-home"

#: The five rows of the first screen, in order.
SECTIONS = ("assistant", "channel-limits", "permissions", "checks", "notes")

#: The admin's first screen: the same five rows; its live switches sit under their checks.
ADMIN_SECTIONS = SECTIONS

#: The config key naming the limits-checking mode.
LIMITS_MODE = "control_system.limits_checking.mode"

#: The config key turning code review on; its switch is the one the admin walk moves.
CODE_REVIEW = "code_review.enabled"

#: The skill that edits the deployment's settings; only the admin login has it.
SETTINGS_SKILL = "setup-mode"

#: Nodes whose text quotes the render as written, or the Notes detail: the
#: leak check leaves them out. A text's rendered body (``.text-md``) quotes the
#: render too; the Markdown view's body is already ``.mono``. Nothing the page
#: writes itself may sit inside a body (see ``PAGE_WRITTEN_IN_BODY``). A
#: description line inside an opened helper or instruction piece carries the
#: class ``line`` alone, and is matched in the script below rather than here.
QUOTED = ", ".join(
    (
        ".mono",
        ".settings-item .lbl",
        ".settings-item .val",
        "tr.limits-open",
        ".settings-detail[data-section='notes']",
        ".text-md",
    )
)

#: Page-written nodes (captions, edges, group heads, lines) that must never be
#: nested inside an exempted text body, where the leak check would miss them.
PAGE_WRITTEN_IN_BODY = (
    f"{PAGE} :is(.text-md, .text-raw) :is(.text-cap, .text-edge, .text-group, .line, .sec)"
)

_VISIBLE_TEXT = """
([root, quoted]) => {
  const mount = document.querySelector(root);
  if (!mount) return [];
  const found = [];
  const walker = document.createTreeWalker(mount, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const text = node.data.trim();
    const parent = node.parentElement;
    if (!text || !parent) continue;
    if (parent.closest(quoted)) continue;
    const describes = parent.closest('.settings-open > .line');
    if (describes && describes.className === 'line') continue;
    if (!parent.checkVisibility()) continue;
    found.push(text);
  }
  return found;
}
"""


# ---------------------------------------------------------------------------
# Serving a render
# ---------------------------------------------------------------------------


def _set_config(render: Path, dotted: str, value: Any) -> None:
    """Set one key of the render's ``config.yml``, by its dotted path."""
    config_path = render / "config.yml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    *parents, leaf = dotted.split(".")
    node = config
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


@contextmanager
def _serve(
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: dict[str, Any] | None = None,
) -> Iterator[tuple[str, RenderFacts]]:
    """Serve a copy of *source* as the hub's project; yield its URL and facts.

    The session's renders are shared, and the hub's start-up may write into
    its project, so each walk serves its own copy, with *config*'s dotted keys
    set in it.
    """
    render = tmp_path / "render"
    shutil.copytree(source, render, symlinks=True)
    for dotted, value in (config or {}).items():
        _set_config(render, dotted, value)
    config_path = str(render / "config.yml")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OSPREY_CONFIG", config_path)
    with hub_server(tmp_path, config_path=config_path, project_dir=str(render)) as (base_url, _):
        yield base_url, read_render(render)


@contextmanager
def _settings_page(
    chromium_browser: Any, base_url: str, sections: tuple[str, ...] = SECTIONS
) -> Iterator[Page]:
    """A page with the Settings drawer open on its first screen of *sections*."""
    page = chromium_browser.new_page(viewport=VIEWPORT)
    try:
        _goto(page, base_url)
        _open_settings_drawer(page)
        expect(page.locator(ROWS)).to_have_count(len(sections), timeout=10_000)
        yield page
    finally:
        page.close()


# ---------------------------------------------------------------------------
# Walking the page
# ---------------------------------------------------------------------------


def _detail(page: Page, section: str) -> Locator:
    return page.locator(f"{PAGE} .settings-detail[data-section='{section}']")


def _open_row(page: Page, section: str) -> Locator:
    """Open *section* from the first screen and return its detail body."""
    page.click(f"{ROWS}[data-section='{section}']")
    detail = _detail(page, section)
    expect(detail).to_be_visible(timeout=10_000)
    expect(detail.locator(".osprey-loading-text:visible")).to_have_count(0, timeout=10_000)
    return detail


def _clear_find(page: Page) -> None:
    """Empty the search above the tree, which gives the tree back."""
    page.fill(FIND_INPUT, "")
    expect(page.locator(FIND_ANSWERS)).to_be_hidden()
    expect(page.locator(f"{TREE} .settings-tree")).to_be_visible()


def _back(page: Page) -> None:
    """Go back to the first screen; empty the search above the tree."""
    page.click(BACK)
    expect(page.locator(f"{PAGE} .settings-detail")).to_have_count(0, timeout=10_000)
    _clear_find(page)
    expect(page.locator(ROWS).first).to_be_visible()


def _home(page: Page) -> None:
    """Return to the overview from a screen that has no back step; empty the search."""
    page.click(HOME)
    expect(page.locator(ROWS).first).to_be_visible(timeout=10_000)
    _clear_find(page)


def _search(page: Page, query: str) -> Locator:
    """Type *query* in the search above the tree; return the answers in its place."""
    page.fill(FIND_INPUT, query)
    answers = page.locator(FIND_ANSWERS)
    expect(answers).to_be_visible()
    expect(page.locator(f"{TREE} .settings-tree")).to_be_hidden()
    return answers


def _answer(page: Page, kind: str, title: str) -> Locator:
    """The one search answer of *kind* whose title is *title*."""
    answer = page.locator(f"{FIND_ANSWERS} button.fans[data-kind='{kind}']").filter(
        has=page.locator(".ft", has_text=title)
    )
    matching = [
        i
        for i in range(answer.count())
        if answer.nth(i).locator(".ft").first.inner_text().strip() == title
    ]
    assert matching, f"no {kind} answer titled {title!r}"
    return answer.nth(matching[0])


def _leaks(page: Page) -> list[str]:
    """Page-written visible text naming a tool id, config key, file path or
    Claude Code name; asserts some page-written text was read at all."""
    texts = page.evaluate(_VISIBLE_TEXT, [PAGE, QUOTED])
    assert texts, "the leak check read no page-written text"
    assert page.locator(PAGE_WRITTEN_IN_BODY).count() == 0, (
        "page-written text sits inside a text body the leak check leaves out"
    )
    dotted_keys = {key for key in registry().keys if "." in key}
    found = []
    for text in texts:
        reasons = []
        if _TOOL_ID.search(text):
            reasons.append("tool id")
        if _FILE_EXTENSION.search(text) or _LEADING_SLASH.search(text):
            reasons.append("file path")
        if _CLAUDE_CODE.search(text):
            reasons.append("Claude Code name")
        if any(token.rstrip(".") in dotted_keys for token in _TOKEN.findall(text)):
            reasons.append("config key")
        if reasons:
            found.append(f"{text!r} ({', '.join(reasons)})")
    return found


def registry_copy(section: str) -> dict[str, Any]:
    """The registry's page words for *section*."""
    return next(s for s in registry().sections if s.id == section).copy


def _assert_no_leaks(page: Page) -> None:
    assert _leaks(page) == []


def _assert_first_screen(
    page: Page, facts: RenderFacts, sections: tuple[str, ...] = SECTIONS
) -> None:
    """The rows of *sections*, in order, with the labels the overview names."""
    rows = page.locator(ROWS)
    assert [rows.nth(i).get_attribute("data-section") for i in range(rows.count())] == list(
        sections
    )
    labels = [row["label"] for row in payload.overview(facts, notes_count=0)["rows"]]
    expect(rows.locator(".lbl")).to_have_text(labels)
    _assert_no_leaks(page)


def _walk_every_detail(page: Page) -> None:
    """Open each row's detail, check its text, and come back."""
    for section in SECTIONS:
        _open_row(page, section)
        expect(page.locator(TITLE)).not_to_be_empty()
        if section != "notes":
            _assert_no_leaks(page)
        _back(page)


def _no_switches(page: Page) -> None:
    checks = _open_row(page, "checks")
    expect(checks.locator(".settings-check")).to_have_count(3)
    expect(checks.locator(".safety-switch-row")).to_have_count(0)
    expect(checks.locator("input[type='checkbox']")).to_have_count(0)
    _back(page)


# ---------------------------------------------------------------------------
# The regular login
# ---------------------------------------------------------------------------


def test_regular_walk(fixture_renders: FixtureRenders, tmp_path, monkeypatch, chromium_browser):
    """The regular login's first screen, its search answers and every detail."""
    with (
        _serve(fixture_renders.regular, tmp_path, monkeypatch) as (base_url, facts),
        _settings_page(chromium_browser, base_url) as page,
    ):
        limits = payload.channel_limits(facts)
        listed = next(row["name"] for row in limits["rows"] if row["writable"])
        refused = next(row["name"] for row in limits["rows"] if not row["writable"])
        not_listed = payload.not_listed(facts, "", 0)["rows"][0]["name"]
        permission = payload.permissions(facts)["groups"][0]["rows"][0]
        helper = facts.helpers[0].name
        skill = facts.skills[0].name
        refused_word = registry_copy("channel-limits")["refused"]

        assert page.evaluate("fetch('/api/settings').then(r => r.json())")["admin"] is False
        _assert_first_screen(page, facts)

        # A listed channel opens the table at its row.
        _search(page, listed)
        _assert_no_leaks(page)
        _answer(page, "channel", listed).click()
        detail = _detail(page, "channel-limits")
        expect(detail.locator(f"tr.limits-row[data-name='{listed}']")).to_be_visible()
        _assert_no_leaks(page)
        _back(page)

        # A refused channel says so in its answer and in its row.
        _search(page, refused)
        answer = _answer(page, "channel", refused)
        expect(answer.locator(".fd.warn")).to_have_text(re.compile(re.escape(refused_word), re.I))
        _assert_no_leaks(page)
        answer.click()
        row = _detail(page, "channel-limits").locator(f"tr.limits-row[data-name='{refused}']")
        expect(row).to_be_visible()
        expect(row.locator("td.warn")).to_have_text(re.compile(re.escape(refused_word), re.I))
        _back(page)

        # A channel the table does not list is found under the Not listed filter.
        detail = _open_row(page, "channel-limits")
        detail.locator("button[data-chip='not-listed']").click()
        detail.locator(".search input").fill(not_listed)
        expect(detail.locator(f"tr.limits-row[data-name='{not_listed}']")).to_be_visible()
        _assert_no_leaks(page)
        _back(page)

        # A permission opens its row in Permissions, with its value.
        _search(page, permission["label"])
        _answer(page, "permission", permission["label"]).click()
        row = _detail(page, "permissions").locator(f"div.row[data-name='{permission['label']}']")
        expect(row).to_have_attribute("aria-current", "true")
        expect(row.locator(".val")).to_have_text(permission["value"])
        _assert_no_leaks(page)
        _back(page)

        # A helper and a skill open their own text, selected in the tree: an
        # instruction text may share a skill's name.
        for name, kind in ((helper, "helper"), (skill, "skill")):
            _search(page, name)
            _answer(page, kind, name).click()
            expect(page.locator(f"{PAGE} .settings-text[data-text='{kind}:{name}']")).to_be_visible(
                timeout=10_000
            )
            expect(
                page.locator(f"{TREE} .tr[data-node='t:{kind}:{name}'][aria-selected='true']")
            ).to_have_count(1)
            _assert_no_leaks(page)
            _home(page)

        # The demo table pages 25 rows at a time.
        detail = _open_row(page, "channel-limits")
        footer = detail.locator(".limits-footer")
        expect(footer.locator("span")).to_have_text(f"25 of {limits['count']}")
        footer.locator("button").click()
        expect(footer.locator("span")).to_have_text(f"50 of {limits['count']}")
        _back(page)

        assert SETTINGS_SKILL not in {s.name for s in facts.skills}
        _walk_every_detail(page)
        _no_switches(page)


# ---------------------------------------------------------------------------
# The admin login
# ---------------------------------------------------------------------------


def test_admin_walk(fixture_renders: FixtureRenders, tmp_path, monkeypatch, chromium_browser):
    """The admin sees the five rows, turns a switch off and on from under its check on
    Checks with the check's one state following, and has the settings-editing skill.

    The demo turns on no switchable check, so the admin's copy turns code
    review on.
    """
    with (
        _serve(fixture_renders.admin, tmp_path, monkeypatch, {CODE_REVIEW: True}) as (
            base_url,
            facts,
        ),
        _settings_page(chromium_browser, base_url, ADMIN_SECTIONS) as page,
    ):
        assert page.evaluate("fetch('/api/settings').then(r => r.json())")["admin"] is True
        _assert_first_screen(page, facts, ADMIN_SECTIONS)

        checks = _open_row(page, "checks")
        review = checks.locator(".settings-check[data-check='code-review']")
        # The admin's live switch: one inline line under its check, never a card.
        switch = review.locator(".live-control[data-switch='code_review']")
        state = review.locator(".row").first.locator(".val:not(.ctl)")
        state_words = registry_copy("checks")["state"]
        expect(switch).to_be_visible()
        expect(review.locator(".safety-switch-row")).to_have_count(0)
        expect(review.locator(".live-off")).to_have_count(0)
        expect(state).to_have_text(state_words["on"])
        expect(switch.locator("button")).to_have_text("Turn off")
        _assert_no_leaks(page)

        switch.locator("button").click()
        # The one switch-off dialog: no reason and no hours keep it off until turned back on.
        page.click(".live-switch-dialog .osprey-btn.primary")
        # One state: off for your login, set by the admin; no second sentence beside it.
        expect(state).to_have_text(
            re.compile(rf"^{re.escape(state_words['login'])}, {re.escape(state_words['set_by'])} "),
            timeout=10_000,
        )
        expect(state).to_have_class(re.compile(r"\bwarn\b"))
        expect(review.locator(".live-off")).to_have_count(0)
        expect(switch.locator("button")).to_have_text("Turn back on", timeout=10_000)
        _assert_no_leaks(page)

        switch.locator("button").click()
        expect(state).to_have_text(state_words["on"], timeout=10_000)
        expect(switch.locator("button")).to_have_text("Turn off")
        _back(page)

        assistant = _open_row(page, "assistant")
        assistant.locator(".assistant-tabs button[data-value='skills']").click()
        expect(assistant.locator(f".settings-item[data-name='{SETTINGS_SKILL}']")).to_be_visible()
        _back(page)

        _walk_every_detail(page)


# ---------------------------------------------------------------------------
# A person's own render
# ---------------------------------------------------------------------------


def test_person_walk(fixture_renders: FixtureRenders, tmp_path, monkeypatch, chromium_browser):
    """The person's skip choice and extra skill are each marked ``this login only``."""
    with (
        _serve(fixture_renders.person, tmp_path, monkeypatch) as (base_url, facts),
        _settings_page(chromium_browser, base_url) as page,
    ):
        login_only = registry_copy("permissions")["login_only"]
        own = [
            row
            for group in payload.permissions(facts)["groups"]
            for row in group["rows"]
            if row["login_only"]
        ]
        assert own, f"the person render marks no permission as its own ({PERSON_CHOICE})"
        _assert_first_screen(page, facts)

        permissions = _open_row(page, "permissions")
        for row in own:
            node = permissions.locator(f"div.row[data-name='{row['label']}']")
            expect(node.locator(".val")).to_have_text(row["value"])
            expect(node.locator(".login-only")).to_have_text(login_only)
        _assert_no_leaks(page)
        _back(page)

        assistant = _open_row(page, "assistant")
        assistant.locator(".assistant-tabs button[data-value='skills']").click()
        skill = assistant.locator(f"div.row.settings-item[data-name='{PERSON_SKILL}']")
        expect(skill.locator(".state")).to_have_text(f"On, {login_only}")
        _assert_no_leaks(page)
        _back(page)


# ---------------------------------------------------------------------------
# Channel limits: none
# ---------------------------------------------------------------------------


def test_no_limits_walk(fixture_renders: FixtureRenders, tmp_path, monkeypatch, chromium_browser):
    """No limits file shows the empty state, worded by the limits mode."""
    mode = "optional"
    with (
        _serve(fixture_renders.no_limits, tmp_path, monkeypatch, {LIMITS_MODE: mode}) as (
            base_url,
            facts,
        ),
        _settings_page(chromium_browser, base_url) as page,
    ):
        empty = registry_copy("channel-limits")["empty"][mode]
        assert payload.channel_limits(facts)["empty"] == empty
        expect(page.locator(f"{ROWS}[data-section='channel-limits'] .val")).to_have_text(empty)
        _assert_no_leaks(page)

        detail = _open_row(page, "channel-limits")
        expect(detail.locator(".limits-empty")).to_have_text(empty)
        expect(detail.locator("table")).to_have_count(0)
        expect(detail.locator(".limits-footer")).to_have_count(0)
        _assert_no_leaks(page)


# ---------------------------------------------------------------------------
# The leak check itself
# ---------------------------------------------------------------------------


def test_the_page_text_check_catches_each_kind_and_skips_quoted_text(chromium_browser):
    """Page-written text naming a file, a config key, a tool id or a Claude Code
    name is caught; the same text inside a quoted node, or hidden, is not."""
    page = chromium_browser.new_page(viewport=VIEWPORT)
    try:
        page.set_content(
            """
            <div id="settings-page">
              <div class="line">Set in config.yml</div>
              <div class="line">approval.default_policy decides</div>
              <div class="line">Runs mcp__python__execute</div>
              <div class="line">A PreToolUse rule</div>
              <div class="line">Writes refused.</div>
              <div class="mono">quoted.yml</div>
              <div class="settings-item"><span class="lbl">mcp__a__b</span></div>
              <div class="settings-open"><div class="line">see notes.md</div></div>
              <div class="settings-detail" data-section="notes">memory.md</div>
              <div hidden>hidden.json</div>
            </div>
            """
        )
        found = _leaks(page)
    finally:
        page.close()
    assert [entry.split(" (")[0] for entry in found] == [
        "'Set in config.yml'",
        "'approval.default_policy decides'",
        "'Runs mcp__python__execute'",
        "'A PreToolUse rule'",
    ]
