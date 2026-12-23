"""The proposal demo: a screen built by chat and proposed for the shared library.

The video opens on the Screens tab, whose Drafts section is empty. The operator
asks for a small screen and for it to be proposed for the library. The agent
starts a draft; the first draft edit asks, and the operator allows draft edits
for the session. The draft appears under Drafts, the operator opens it, and the
screen takes shape beside the chat. The agent then calls ``propose_panel``,
which asks again, on every login: the card says what is proposed and where. The
operator allows it, the app opens one request on the forge, and the draft's row
says it is in review and where in the library it will land.

The forge is the stand-in of :mod:`docs.screenshots.video_forge`. A beat reads
what arrived there, so the take is judged by the request the app opened and not
by what the agent says about it. Two more things fail a take: a screen that is
not open and drawn when the proposal asks, and an agent that says it could not
see what it built (:data:`NOT_SEEN`). A recording of an agent proposing a screen
it never saw is not a demo of this.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from docs.screenshots import video_chat, video_forge, video_layout, video_overlay
from docs.screenshots.video_beats import Beat, click, focus, hold, prompt, shown, wait_until
from docs.screenshots.video_probes import ProbeFailed

if TYPE_CHECKING:
    from docs.screenshots.video_take import Take

SCREEN = "beam-status"
AREA = "diagnostics"
# Two channels the demo machine has, and nothing the viewer cannot draw: a request
# the agent cannot meet in full ends in a question instead of a proposal.
PROMPT = (
    f"Build a screen named {SCREEN} with two large readouts: the storage ring beam current "
    f"and the beam lifetime. Then propose it for the library under the area {AREA}."
)
#: The operator the recorded terminal names, where a page shows one (a
#: proposal's author): a placeholder, never the account that happens to record.
OPERATOR = "alice"
#: The demo preset carries the app; the take names the variables the stand-in
#: forge is handed to its container by.
INIT_SETS = (
    "apps.panel-builder.services.panel-builder.env="
    "[PANEL_BUILDER_FORGE, PANEL_BUILDER_FORGE_URL, PANEL_BUILDER_PROJECT, PANEL_BUILDER_TOKEN]",
    f"config.deployment.host_identity={OPERATOR}",
)
PANEL = "canopy"

PENDING = '#operator-container .op-card.op-approval[data-state="pending"]'
SESSION = f"{PENDING} .op-btn"
SESSION_TEXT = "for this session"
ALLOW = f"{PENDING} .op-btn-primary"
DETAILS = ".op-card-toggle"
DETAIL = ".op-card-detail"
QUESTION = '#operator-container .op-card.op-question[data-state="pending"]'
PROPOSE_TITLE = "Propose Panel"
DELETE_TITLE = "Delete Draft"
RAIL = f'button.panel-rail-button[data-panel-id="{PANEL}"]'
FRAME = f'.dock-iframe-overlay iframe[data-panel-id="{PANEL}"]'
SECTION = "[data-drafts-section]"
ROW = f'[data-draft-row="drafts/{SCREEN}"]'
REFRESH = "Refresh Drafts"
NOTHING_LISTED = "No drafts."
IN_REVIEW = "In review"
#: The built screen's tab in the Screens tile, and whether it is the one showing.
TAB = f'[role="tab"][data-tab-key*="{SCREEN}"]'
DRAWN_JS = "() => (window.__canopy && window.__canopy.screenStatus) || null"
#: What an agent says when it did not see the screen it built. Any of these in
#: the conversation fails the take.
NOT_SEEN = (
    "blank",
    "came back empty",
    "is empty",
    "not render",
    "n't render",
    "rendered is false",
    "rendered: false",
    "no_window",
    "no canopy window",
    "not connected",
    "did not run",
    "insufficient_module_access",
)

BUILD_BUDGET_MS = 600_000
SEND_BUDGET_MS = 180_000
LIST_BUDGET_MS = 30_000
DRAWN_BUDGET_MS = 20_000

# The titles of the approval cards that wait for an answer.
TITLES_JS = f"""
() => [...document.querySelectorAll('{PENDING} .op-card-title')]
  .filter((title) => title.getClientRects().length > 0)
  .map((title) => title.textContent.trim())
"""

CAPTIONS = (
    "The Drafts section of the Screens tab is empty. The operator asks for a screen, and for "
    "it to be proposed for the shared library.",
    "The agent finds the channels and starts a draft. A draft edit asks first; the operator "
    "allows draft edits for this session.",
    "The new draft is listed under Drafts. The operator opens it and watches the agent build "
    "and check it.",
    "The screen is finished and reading the machine.",
    "Proposing asks again, on every login: the card says what is proposed and where.",
    "Allowed. The app opens one request on the deployment's forge: the screen and its menu entry.",
    "The draft is now in review, with its place in the library. Nothing is in the library "
    "until a maintainer merges it.",
)
(ASK, DRAFT, BUILD, OPEN, ASKED, SENT, LISTED) = CAPTIONS

REFUSE = ((QUESTION, "the agent asked a question instead of proposing the screen"),)


def _titles(take: Take) -> list[str]:
    return list(take.page.evaluate(TITLES_JS) or [])


def _draft_card(take: Take) -> bool:
    """Whether a draft edit waits for an answer."""
    return shown(take.page, SESSION, SESSION_TEXT)


def _propose_card(take: Take) -> bool:
    """Whether the proposal waits for an answer.

    Deleting a draft asks on its own, whatever the session allows: an agent that
    tidies a draft it started over is allowed to, in the fast-forward. Any other
    card fails the take.
    """
    titles = _titles(take)
    if not titles:
        return False
    if any(PROPOSE_TITLE in title for title in titles):
        return True
    if all(DELETE_TITLE in title for title in titles):
        take.page.locator(ALLOW).first.click()
        return False
    raise ProbeFailed("propose-card", f"an approval the story does not have: {titles}")


def _open_details(take: Take) -> None:
    """The card names the draft; open its details, which name the area and the note."""
    video_chat.scroll_to_end(take.page)
    card = take.page.locator(PENDING).first
    if SCREEN not in card.inner_text():
        raise ProbeFailed("card", f"the card does not name {SCREEN!r}")
    take.click(card.locator(DETAILS).first)
    words = card.locator(DETAIL).first.inner_text()
    if AREA not in words:
        raise ProbeFailed("card", f"the card's details do not name {AREA!r}:\n{words}")
    video_chat.scroll_to_end(take.page)


def _proposed(take: Take) -> bool:
    """Whether the forge holds the request and the agent's turn is over."""
    project = video_forge.current().project
    requests = project.open_requests()
    if not requests or not video_chat.ready(take.page):
        return False
    if len(requests) > 1:
        raise ProbeFailed("sent", f"{len(requests)} requests were opened, not one")
    files = project.committed(requests[0]["source_branch"])
    screens = [path for path in files if path.endswith(".screen.json") and f"/{AREA}/" in path]
    if not screens or video_forge.NAVIGATION_PATH not in files:
        raise ProbeFailed("sent", f"the request holds {sorted(files)}")
    return True


def _screens(take: Take) -> Any:
    """The Screens tile's page, brought forward if the agent moved it."""
    if not take.page.locator(FRAME).first.is_visible():
        take.click(take.page.locator(RAIL).first)
        video_layout.await_tiles(take.page, video_layout.Layout("chat", PANEL, (PANEL,)))
    return take.page.frame_locator(FRAME)


def _frame(take: Take) -> Any:
    element = take.page.query_selector(FRAME)
    frame = element.content_frame() if element else None
    if frame is None:
        raise ProbeFailed("screens", "the Screens tile has no page")
    return frame


def _seen(take: Take, step: str) -> None:
    """Fail the take if the agent said it could not see the screen it built."""
    said = video_chat.text(take.page).lower()
    for phrase in NOT_SEEN:
        if phrase in said:
            at = said.index(phrase)
            raise ProbeFailed(
                step,
                f"the agent did not see its screen ({phrase!r}): "
                f"...{said[max(0, at - 160) : at + 160]}...",
            )


def _screen_open(take: Take) -> None:
    """The built screen is the tab showing in the Screens tile, and it is drawn."""
    _seen(take, "open")
    tab = _screens(take).locator(TAB).first
    if tab.count() == 0:
        raise ProbeFailed("open", f"the agent did not open {SCREEN} in the Screens panel")
    if tab.get_attribute("aria-selected") != "true":
        take.click(tab)
    deadline = time.monotonic() + DRAWN_BUDGET_MS / 1000
    while _frame(take).evaluate(DRAWN_JS) != "drawn":
        if time.monotonic() > deadline:
            raise ProbeFailed("open", f"{SCREEN} is open but not drawn")
        take.page.wait_for_timeout(200)


def _refresh(take: Take) -> None:
    """Press the Drafts section's refresh, with the built screen still showing."""
    _seen(take, "refresh")
    _screen_open(take)
    section = _screens(take).locator(SECTION).first
    take.click(section.get_by_role("button", name=REFRESH).first)


def _drafted(take: Take) -> bool:
    """Whether the Drafts section lists the screen the agent started."""
    return _screens(take).locator(ROW).count() > 0


def _watch(take: Take) -> None:
    """Open the new draft from its Drafts row, as the operator would."""
    take.click(_screens(take).locator(ROW).first)


def _listed(take: Take) -> bool:
    """Whether the draft's row says it is in review."""
    row = _screens(take).locator(ROW).first
    return (
        row.count() > 0
        and row.get_attribute("data-draft-state") == "annotated"
        and IN_REVIEW in row.inner_text()
    )


def _point(take: Take) -> None:
    """Rest the cursor under the draft's row, off its words."""
    box = _screens(take).locator(ROW).first.bounding_box()
    if not box:
        raise ProbeFailed("point", "the draft's row has no place on screen")
    video_overlay.move_cursor(take.page, box["x"] + 96, box["y"] + box["height"] + 10)


def _nothing_listed(take: Take) -> None:
    if NOTHING_LISTED not in video_layout.tile_text(take.page, PANEL):
        raise ProbeFailed("empty", "the Drafts section does not open empty")


PROPOSAL = (
    Beat("empty", ASK, _nothing_listed),
    focus("focus", ASK),
    prompt("ask", ASK, PROMPT),
    wait_until(
        "draft-card",
        DRAFT,
        _draft_card,
        what="no draft edit asked",
        budget_ms=BUILD_BUDGET_MS,
        fast_forward=True,
        refuse=REFUSE,
    ),
    hold("draft-ask", DRAFT, 4_000),
    click("session", DRAFT, SESSION, text=SESSION_TEXT),
    wait_until(
        "drafted",
        BUILD,
        _drafted,
        what="no draft listed under Drafts",
        budget_ms=BUILD_BUDGET_MS,
        fast_forward=True,
        refuse=REFUSE,
    ),
    Beat("watch", BUILD, _watch),
    wait_until(
        "propose-card",
        BUILD,
        _propose_card,
        what="no proposal asked",
        budget_ms=BUILD_BUDGET_MS,
        fast_forward=True,
        refuse=REFUSE,
    ),
    Beat("open", OPEN, _screen_open),
    hold("screen", OPEN, 4_000),
    hold("card", ASKED, 2_000),
    Beat("details", ASKED, _open_details),
    hold("what", ASKED, 6_000),
    click("allow", SENT, ALLOW, text="Allow"),
    wait_until(
        "sent",
        SENT,
        _proposed,
        what="no request on the forge and a finished turn",
        budget_ms=SEND_BUDGET_MS,
        fast_forward=True,
        refuse=REFUSE,
    ),
    hold("answer", SENT, 3_000),
    Beat("refresh", LISTED, _refresh),
    wait_until(
        "listed",
        LISTED,
        _listed,
        what="the draft is not marked in review",
        budget_ms=LIST_BUDGET_MS,
    ),
    Beat("point", LISTED, _point),
    hold("result", LISTED, 6_000),
)
