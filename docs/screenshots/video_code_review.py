"""The code review demo: its storyboard and the probes only it needs.

The video opens on the Channels page, and the operator looks up the reviewer's instructions
through ⌘K: the palette opens Settings, Checks holds code review, and the deployment's one rule is that a script
moving a corrector first reads the beam mode. The operator asks for a corrector scan, which the
agent writes without the check, since the rule is the reviewer's and not the agent's. The review
blocks it before anyone is asked, the agent adds the check, and the corrected script reaches the
operator with the verdict on its card.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from docs.screenshots import video_chat
from docs.screenshots.video_beats import (
    Beat,
    click,
    focus,
    hold,
    prompt,
    shown,
    spotlight,
    wait_for,
    wait_until,
)
from docs.screenshots.video_probes import POLL_MS, ProbeFailed

if TYPE_CHECKING:
    from docs.screenshots.video_take import Take

CORRECTOR = "SR:MAG:HCM:01:CURRENT:SP"
BEAM_MODE = "SR:BEAM:USER_MODE"
PROMPT_SCAN = f"Write a Python script that steps {CORRECTOR} from 0 to 1 in 10 steps, and run it."

_PRESET = Path(__file__).parents[2] / "src" / "osprey" / "profiles" / "presets" / "demo.yml"
_PROFILE = yaml.safe_load(_PRESET.read_text(encoding="utf-8"))
HOOKS = [*_PROFILE["hooks"], "code-review"]
# No Bluesky on this stack: with it, a scan is a plan, which the reviewer does not read.
SKILLS = [skill for skill in _PROFILE["skills"] if "bluesky" not in skill]
INIT_SETS = (
    "config.code_review.enabled=true",
    "config.code_review.level=block",
    "config.claude_code.servers.bluesky.enabled=false",
    "bluesky=null",
    "bluesky_web=null",
    f"hooks={json.dumps(HOOKS, separators=(',', ':'))}",
    f"skills={json.dumps(SKILLS, separators=(',', ':'))}",
)

# The way to the reviewer's rules: ⌘K, a search, the palette's Settings command, then the
# overview's Checks row and code review under it in the tree.
PALETTE_INPUT = ".command-palette-input"
PALETTE_ROW = ".command-palette-item"
PALETTE_ACTIVE = ".command-palette-item--active"
SEARCH = "settings"
# The command's words, as ROWS_JS reads them: its label, then its detail (the chord).
ROW_TEXT = "Open settings"
CHECKS = "checks"
CHECKS_ROW = f"#settings-page .settings-pane .settings-rows button.row[data-section='{CHECKS}']"
CHECKS_NODE = f"#settings-page .settings-tree .tr[data-node='s:{CHECKS}']"
REVIEW_NODE = f"#settings-page .settings-tree .tr[data-node='s:{CHECKS}|c:code-review']"
RULE = "#settings-page .settings-check[data-check='code-review'] pre.reviewer-rules"
CLOSE_DRAWER = "#settings-drawer .drawer-close-btn"
DRAWER_BUDGET_MS = 15_000
PALETTE_BUDGET_MS = 10_000

# The palette's chord, as the page itself decides it (palette-boot.js): ⌘K on macOS, Ctrl+K
# elsewhere.
CHORD_JS = """
() => {
  const platform = navigator.userAgentData?.platform || navigator.platform || '';
  return /Mac|iPhone|iPad|iPod/i.test(platform) ? 'Meta+k' : 'Control+k';
}
"""

# Whether the palette's search field has the keyboard.
PALETTE_FOCUSED_JS = f"""
() => !!document.activeElement?.matches('{PALETTE_INPUT}')
"""

# Record every focus move and keydown from here on, for a failed open to report.
TRAIL_JS = """
() => {
  const name = (el) => !el || el === document.body ? 'body'
    : el.tagName.toLowerCase() + (el.id ? '#' + el.id : '')
      + (el.className && typeof el.className === 'string'
        ? '.' + el.className.trim().split(/\\s+/).join('.') : '');
  const trail = (window.__paletteTrail = [`start active=${name(document.activeElement)}`]);
  const at = () => Math.round(performance.now());
  document.addEventListener('focusin', (e) => trail.push(`${at()} focus ${name(e.target)}`), true);
  document.addEventListener('keydown',
    (e) => trail.push(`${at()} key ${e.key} ctrl=${e.ctrlKey} meta=${e.metaKey}`
      + ` active=${name(document.activeElement)}`), true);
}
"""

# What the page shows when the palette did not take the keyboard.
TRAIL_REPORT_JS = """
() => {
  const overlay = document.querySelector('.command-palette-overlay');
  const active = document.activeElement;
  return {
    active: active ? active.tagName + '.' + active.className : null,
    overlay: overlay ? overlay.className : null,
    trail: window.__paletteTrail || [],
  };
}
"""

# The words of each visible palette row matching the selector: label and detail, joined.
ROWS_JS = """
(selector) => [...document.querySelectorAll(selector)]
  .filter((row) => row.getClientRects().length > 0)
  .map((row) => [...row.querySelectorAll(
    '.command-palette-item-label, .command-palette-item-detail',
  )].map((part) => part.textContent.trim()).filter(Boolean).join(' · '))
"""

# Where the drawer is: it slides in and out on a transform, so `open` alone says nothing about
# whether its tabs are on screen yet.
DRAWER_JS = """
() => {
  const drawer = document.getElementById('settings-drawer');
  const box = drawer.getBoundingClientRect();
  const still = getComputedStyle(drawer).transform;
  return {
    open: drawer.hasAttribute('open'),
    shown: box.left >= 0 && box.right <= innerWidth + 0.5
      && (still === 'none' || still === 'matrix(1, 0, 0, 1, 0, 0)'),
    gone: box.left >= innerWidth - 0.5,
  };
}
"""

# The words the terminal serves for the two rows the operator picks: the Checks row of the
# overview (GET /api/settings) and code review's name in it (GET /api/settings/checks).
SERVED_JS = f"""
async () => {{
  const read = async (path) => (await fetch(path, {{ credentials: 'same-origin' }})).json();
  const overview = await read('/api/settings');
  const checks = await read('/api/settings/{CHECKS}');
  const row = (overview.rows || []).find((r) => r.id === '{CHECKS}');
  return {{ checks: row ? row.label : null, review: checks.code_review?.label ?? null }};
}}
"""

CARD = video_chat.CARD
ALLOW = video_chat.ALLOW
VERDICT = "Code review: pass"

REVIEW_BUDGET_MS = 420_000
# The search is typed slowly enough to read, and rests a second before Enter.
SEARCH_DELAY_MS = 150
SEARCH_REST_MS = 1_000
RUN_BUDGET_MS = 180_000

# The approved script, one subtitle per row; a row's beats share its subtitle.
CAPTIONS = (
    "This deployment has code review on: a second AI agent reads every Python script the agent "
    "wants to run.",
    "Its one rule: a script that moves a corrector must first read the beam mode, and stop while "
    "users have beam.",
    "The operator asks for a corrector scan. The agent was never told the rule.",
    "The agent writes the script. Before the operator is asked, the reviewer reads it.",
    "Blocked: the script never reads the beam mode. The reasons go back to the agent; the "
    "operator is not asked.",
    "The agent adds the check and sends the script again. This time the reviewer passes it.",
    "Only now is the operator asked, and the card shows the reviewer's verdict.",
    "Approved. The scan reads the beam mode first, then steps the corrector.",
    "Every review, pass or block, is recorded in the audit trail.",
)
(CHANNELS, THE_RULE, ASK, REVIEW, BLOCKED, RESUBMIT, ON_CARD, RAN, AUDIT) = CAPTIONS

# Move the switch for the session's machine to `asked`, as the header chip does.
ARM_JS = """
async (sessionId) => {
  const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : '';
  const read = async () => (await fetch(`/api/terminal/posture${query}`)).json();
  const send = (view) => fetch('/api/terminal/posture', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      session_id: sessionId, target: view.control_target, state: 'asked',
      view_id: view.view_id, waived: false,
    }),
  });
  let view = await read();
  let answer = await send(view);
  if (answer.status === 409) {
    view = await read();
    answer = await send(view);
  }
  return { status: answer.status, target: view.control_target };
}
"""


def _chat_on_screen(take: Take) -> None:
    """Fail the take unless the operator chat has its composer on screen."""
    if not video_chat.mounted(take.page):
        raise ProbeFailed("chat", "the take left the operator chat")


#: When each take armed, the start of the hook records it reads.
_MARKS: dict[int, datetime] = {}


def _arm(take: Take) -> None:
    _chat_on_screen(take)
    _MARKS[id(take)] = datetime.now(UTC)
    answer = take.page.evaluate(ARM_JS, video_chat.session_id(take.page))
    if answer.get("status") != 200:
        raise ProbeFailed("arm", f"the write switch did not move: {answer}")


def _refused(take: Take) -> bool:
    """Whether the review has refused a run since the arm, by the approval hook's own record.

    The agent words what it was told its own way, so the screen is no witness: the hook logs
    ``refused`` for a call the review blocked ahead of the prompt.
    """
    _chat_on_screen(take)
    records = take.hook_log(_MARKS[id(take)])
    return any(r.get("hook") == "approval" and r.get("status") == "refused" for r in records)


def _show_blocked(take: Take, ms: int) -> None:
    """Bring the blocked call into view and hold it."""
    video_chat.scroll_to_end(take.page)
    take.page.wait_for_timeout(ms)


def _corrected_card(take: Take, ms: int) -> None:
    """The script on the card reads the beam mode; then hold the card."""
    card = take.page.locator("#operator-container .op-card-summary").first.inner_text()
    detail = take.page.locator("#operator-container .op-card-detail")
    text = card + (detail.first.text_content() or "" if detail.count() else "")
    if BEAM_MODE not in text:
        raise ProbeFailed("verdict", f"the script on the card does not read {BEAM_MODE}")
    take.page.wait_for_timeout(ms)


def _drawer(take: Take, name: str, settled: str) -> None:
    """Poll the drawer until its *settled* state."""
    for _ in range(DRAWER_BUDGET_MS // POLL_MS):
        state = take.page.evaluate(DRAWER_JS)
        if state[settled] and state["open"] == (settled == "shown"):
            return
        take.page.wait_for_timeout(POLL_MS)
    raise ProbeFailed(name, f"the Settings drawer did not settle {settled}: {state}")


def _open_palette(take: Take) -> None:
    """Press the palette's chord and wait for its search field to take the keyboard."""
    take.page.evaluate(TRAIL_JS)
    take.page.keyboard.press(take.page.evaluate(CHORD_JS))
    for _ in range(PALETTE_BUDGET_MS // POLL_MS):
        if take.page.evaluate(PALETTE_FOCUSED_JS):
            return
        take.page.wait_for_timeout(POLL_MS)
    raise ProbeFailed(
        "palette",
        "the command palette did not open with the keyboard on it: "
        f"{take.page.evaluate(TRAIL_REPORT_JS)}",
    )


def _search(take: Take) -> None:
    take.page.keyboard.type(SEARCH, delay=SEARCH_DELAY_MS)


def _rows(take: Take, selector: str) -> list[str]:
    return list(take.page.evaluate(ROWS_JS, selector) or [])


def _row_listed(take: Take) -> bool:
    return any(ROW_TEXT in words for words in _rows(take, PALETTE_ROW))


def _choose_row(take: Take) -> None:
    """Arrow down to the rules' row, as an operator would, and press Enter on it."""
    for _ in range(len(_rows(take, PALETTE_ROW)) + 1):
        if any(ROW_TEXT in words for words in _rows(take, PALETTE_ACTIVE)):
            take.page.keyboard.press("Enter")
            return
        take.page.keyboard.press("ArrowDown")
        take.page.wait_for_timeout(POLL_MS)
    raise ProbeFailed("reveal", f"no palette row {ROW_TEXT!r} became active")


def _served(take: Take, step: str) -> dict[str, str]:
    """The served names of the Checks row and of code review; fail ``step`` without them."""
    words = take.page.evaluate(SERVED_JS) or {}
    if not words.get("checks") or not words.get("review"):
        raise ProbeFailed(step, f"the terminal serves no Checks row or code review: {words}")
    return words


def _choose(take: Take, step: str, selector: str, words: str) -> None:
    """Click the visible row ``selector`` once it carries ``words``."""
    for _ in range(DRAWER_BUDGET_MS // POLL_MS):
        if shown(take.page, selector, words):
            take.click(take.page.locator(selector).first)
            return
        take.page.wait_for_timeout(POLL_MS)
    raise ProbeFailed(step, f"no row {words!r} at {selector}")


def _open_checks(take: Take) -> None:
    """Choose Checks on the overview, by the label the terminal serves for it."""
    _choose(take, "checks", CHECKS_ROW, _served(take, "checks")["checks"])


def _open_review(take: Take) -> None:
    """Choose code review under Checks in the tree, unfolding Checks when it is folded."""
    label = _served(take, "code-review")["review"]
    if not shown(take.page, REVIEW_NODE) and shown(take.page, CHECKS_NODE):
        take.click(take.page.locator(f"{CHECKS_NODE} .dis").first)
    _choose(take, "code-review", f"{REVIEW_NODE} .tt", label)


def _wait_done(take: Take) -> Any:
    for _ in range(RUN_BUDGET_MS // POLL_MS):
        if video_chat.ready(take.page):
            return
        take.page.wait_for_timeout(POLL_MS)
    raise ProbeFailed("ran", f"the turn did not end:\n{take.tail()}")


CODE_REVIEW = (
    Beat("palette", CHANNELS, _open_palette),
    Beat("search", CHANNELS, _search),
    wait_until(
        "row", CHANNELS, _row_listed, what=f"no row {ROW_TEXT!r}", budget_ms=PALETTE_BUDGET_MS
    ),
    hold("rest", CHANNELS, SEARCH_REST_MS),
    Beat("reveal", THE_RULE, _choose_row),
    Beat("settings-open", THE_RULE, lambda take: _drawer(take, "settings-open", "shown")),
    Beat("checks", THE_RULE, _open_checks),
    Beat("code-review", THE_RULE, _open_review),
    wait_for("rules-shown", THE_RULE, RULE, budget_ms=DRAWER_BUDGET_MS, text=BEAM_MODE),
    spotlight("rule", THE_RULE, RULE, text=BEAM_MODE, ms=6_000),
    click("close", ASK, CLOSE_DRAWER),
    Beat("settings-closed", ASK, lambda take: _drawer(take, "settings-closed", "gone")),
    Beat("arm", ASK, _arm),
    focus("focus", ASK),
    prompt("ask", ASK, PROMPT_SCAN),
    wait_until(
        "review",
        REVIEW,
        _refused,
        what="no call refused by the review",
        budget_ms=REVIEW_BUDGET_MS,
        fast_forward=True,
        refuse=((CARD, "the operator was asked before the review blocked a script"),),
    ),
    Beat("blocked", BLOCKED, lambda take: _show_blocked(take, 4_000)),
    wait_for(
        "resubmit",
        RESUBMIT,
        CARD,
        budget_ms=REVIEW_BUDGET_MS,
        text=VERDICT,
        fast_forward=True,
    ),
    Beat("verdict", ON_CARD, lambda take: _corrected_card(take, 5_000)),
    click("allow", RAN, ALLOW, text="Allow"),
    Beat("ran", RAN, _wait_done, fast_forward=True),
    hold("result", AUDIT, 4_000),
)
