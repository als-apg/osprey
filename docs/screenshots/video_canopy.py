"""The CANOPY demo: from the facility overview to an analysis of a live pulse.

The video opens on the facility overview in the Screens tab. The operator clicks
the injection area, which opens sector 01, and right-clicks the septum's current
to see the channel's menu. They ask the agent for the septum's live waveform,
which it opens in CANOPY's waveform viewer below the screen, and then for the
rolling mean to be taken out, which the viewer does live. The screen stays on top
until then. Last they ask for the waveform to be put in the logbook: the agent
asks before it writes the draft, the operator allows it, and the Logbook panel
opens the draft in the tile. The operator submits it, and the video ends on the
entry's logged view. The seconds between the click on Submit and the entry at
rest, with the logbook's note on the saved entry, are cut.

The clicks are pointer clicks on the screen itself, found by the widget ids of
the demo's screen files. Each answer passes when the viewer is open below the
screen on the septum's channel, its curve is redrawn, and the viewer subtracts a
rolling mean or not as asked, over the window the operator names. A plot made in
its place fails the take.

The logbook part allows one approval, the draft's, and fails on any other. The
draft passes when it holds one picture and one record, and the record is the
waveform viewer's, of the septum's channel with its rolling mean subtracted. The
entry passes when it serves that record and its card offers to open the view
again, recorded and live.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from docs.screenshots import (
    capture,
    video_chat,
    video_check_approval,
    video_check_plot,
    video_check_stall,
    video_landing,
    video_overlay,
    video_probes,
    video_take,
)
from docs.screenshots.video_beats import Beat, click, focus, hold, prompt, shown, wait_until
from docs.screenshots.video_landing import SCREENS_FRAME
from docs.screenshots.video_probes import ProbeFailed

if TYPE_CHECKING:
    from docs.screenshots.video_take import Take, TakeContext

PROMPT_PULSE = (
    "Show me the live current waveform of the storage ring injection septum below this screen"
)
#: The window the operator names, so every take subtracts the same mean.
ROLL_S = 30
PROMPT_RESIDUAL = f"Subtract its rolling mean over {ROLL_S} s and show me what is left"
PROMPT_LOG = "Put this waveform in the logbook"

#: The operator the recorded session names, where a page shows one (the draft's
#: session context): a placeholder, never the account that happens to record.
OPERATOR = "alice"
INIT_SETS = (f"config.deployment.host_identity={OPERATOR}",)

SECTOR = "library/storage-ring/sectors/sector-01"
#: The overview's clickable area over the injection straight.
INJECTION = '[data-screen-id="facility/overview"] [data-node-id="w-749"]'
SEPTUM = "SR:MAG:SEPTUM:01:CURRENT:RB"
SECTOR_SCREEN = '[data-screen-id="storage-ring/sectors/sector-01"]'
READBACK = f'{SECTOR_SCREEN} [data-pv="{SEPTUM}"]'
PULSE = "SR:MAG:SEPTUM:01:CURRENT:WAVEFORM"
#: The waveform viewer's page in the Screens tile.
VIEWER = 'iframe[data-tab-key^="@waveform"]'
MENU = '[data-testid="canopy-pv-menu"]'
COLLAPSE = "Collapse screen browser"

#: The tiles that show artifacts: the Artifacts panel and any artifact on its own.
ARTIFACT_TILES = 'iframe.panel-iframe[data-panel-id="artifacts"], iframe.panel-iframe[data-panel-id^="artifact:"]'
PENDING = '#operator-container .op-card[data-state="pending"]'
REFUSE = ((PENDING, "the agent asked for something; the story has no approval here"),)

#: The one tool call the story allows: the logbook draft.
APPROVED_TOOL = "entry_create"
#: The label of the approval card's button that lets the call run.
ALLOW_TEXT = "Allow"
#: The waveform viewer, as a record names its tool.
VIEWER_TOOL = "waveform"
#: What a draft of one view holds: its picture and its record.
VIEW_FILES = {".png": 1, ".json": 1}
#: In the Logbook panel: the draft's button, its list of files, the card of a logged
#: view and the card's buttons.
SUBMIT = "#create-entry-form button[type=submit]"
DRAFT_FILES = "#file-preview"
CARD = "[data-screen-record]"
CARD_ACTIONS = f"{CARD} [data-record-action]"
#: What the card of a logged view offers: to open it live, and as recorded.
VIEW_ACTIONS = {"reopen", "show"}

# The simulator refreshes the pulse about once a second.
REDRAW_BUDGET_MS = 8_000
SCREEN_BUDGET_MS = 20_000
MENU_BUDGET_MS = 5_000
ANSWER_BUDGET_MS = 600_000
APPROVAL_BUDGET_MS = 180_000
# How long the approved call may take to appear in the transcript, the chat to
# show its card, and the card to leave once it is allowed.
CARD_BUDGET_MS = 15_000
DRAFT_BUDGET_MS = 120_000
ENTRY_BUDGET_MS = 30_000
# The logbook's notes leave by themselves after three seconds.
TOAST_BUDGET_MS = 8_000
# How long the cursor rests on Submit before the cut, and how long the entry is
# at rest before the video comes back to it.
SUBMIT_REST_MS = 800
ENTRY_REST_MS = 500
ENTRY_HOLD_MS = 2_500
ACTIONS_HOLD_MS = 3_500
LOGBOOK_TIMEOUT_S = 20.0

OVERVIEW = "A screen shows the machine live"
DRILL = "Click an area to open its screen"
CHANNEL = "Right-click a value for its channel"
ASK = "Ask the agent about what you see"
READ = "The agent finds the channel and opens it live"
LIVE = "The live waveform, below the screen"
REFINE = "Ask for the next step"
WORK = "The agent sets the viewer to subtract it"
LEFT = "What is left, live"
KEEP = "Ask for a logbook entry"
READS = "The agent reads the view and drafts the entry"
APPROVE = "It asks before it writes the draft"
DRAFT = "The draft holds the picture and the view's data"
SEND = "Submit puts it in the logbook"
LOGGED = "The entry opens the view again, recorded or live"


def _screens(page: Any) -> Any:
    return page.frame_locator(SCREENS_FRAME)


def overview_alone(ctx: TakeContext) -> None:
    """Off camera: fold the screen browser away, then wait for the overview drawn."""
    video_landing.overview_drawn(ctx)
    _screens(ctx.page).get_by_role("button", name=COLLAPSE).click()
    video_landing.overview_drawn(ctx)


def _point(take: Take) -> None:
    """Rest the cursor on the injection area, which highlights it."""
    box = _screens(take.page).locator(INJECTION).first.bounding_box()
    if not box:
        raise ProbeFailed("point", "the overview shows no injection area")
    video_overlay.move_cursor(
        take.page, box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=16
    )
    take.page.wait_for_timeout(600)


def _drill(take: Take) -> None:
    """Click the injection area and wait until its screen is drawn."""
    take.click(_screens(take.page).locator(INJECTION).first)
    if not video_take.poll(
        take.page,
        lambda: video_landing.is_drawn(video_landing.screen_state(take.page, SECTOR)),
        SCREEN_BUDGET_MS,
    ):
        state = video_landing.screen_state(take.page, SECTOR)
        raise ProbeFailed("drill", f"the click did not open {SECTOR}: {state}")


def _menu(take: Take) -> None:
    """Right-click the septum's current and wait for its channel's menu."""
    take.click(_screens(take.page).locator(READBACK).first, button="right")
    menu = _screens(take.page).locator(MENU)
    if not video_take.poll(take.page, lambda: menu.count() > 0, MENU_BUDGET_MS):
        raise ProbeFailed("menu", "the right-click opened no channel menu")
    if SEPTUM not in menu.first.inner_text():
        raise ProbeFailed("menu", f"the menu does not name {SEPTUM}")


def _menu_close(take: Take) -> None:
    take.page.keyboard.press("Escape")
    menu = _screens(take.page).locator(MENU)
    if not video_take.poll(take.page, lambda: menu.count() == 0, MENU_BUDGET_MS):
        raise ProbeFailed("menu-close", "the channel menu did not close")


# ---------------------------------------------------------------------------
# The live waveform
# ---------------------------------------------------------------------------

_VIEWER_JS = """() => {
  const health = document.querySelector('[data-testid="waveform-health"]');
  const message = document.querySelector('[data-testid="waveform-canvas-message"]');
  const canvas = document.querySelector('[data-testid="waveform-chart"] canvas');
  return {
    connected: !!health && health.dataset.kind === 'connected',
    message: message ? message.innerText : null,
    drawn: canvas ? canvas.toDataURL() : null,
  };
}"""


def shows_pulse(address: str) -> bool:
    """Whether a viewer page at *address* plots the septum's waveform."""
    return PULSE in _query(address).get("pv", ())


def subtracts_mean(address: str) -> bool:
    """Whether a viewer page at *address* plots what is left without the mean over the window asked for."""
    query = _query(address)
    return query.get("roll") == [str(ROLL_S)] and query.get("delta") == ["1"]


def _query(address: str) -> dict[str, list[str]]:
    return urllib.parse.parse_qs(urllib.parse.urlsplit(address).query)


def _viewer(page: Any) -> Any | None:
    """The frame of the waveform viewer on view below the sector's screen, or ``None``.

    The viewer keeps what it shows in its own page address; the address it was
    opened with stays behind on the ``iframe``.
    """
    screens = page.query_selector(SCREENS_FRAME)
    frame = screens.content_frame() if screens is not None else None
    screen = frame.query_selector(SECTOR_SCREEN) if frame is not None else None
    if screen is None or not screen.is_visible():
        return None
    top = screen.bounding_box()
    for element in frame.query_selector_all(VIEWER):
        box = element.bounding_box() if element.is_visible() else None
        viewer = element.content_frame() if box and top and box["y"] > top["y"] else None
        if viewer is not None and shows_pulse(viewer.url):
            return viewer
    return None


def _drawn(page: Any, shows: Callable[[str], bool]) -> str | None:
    """The picture the viewer draws now, or ``None`` unless its address *shows* what is asked."""
    from playwright.sync_api import Error as PlaywrightError

    try:
        viewer = _viewer(page)
        if viewer is None or not shows(viewer.url):
            return None
        state = viewer.evaluate(_VIEWER_JS)
    except PlaywrightError:
        return None  # the viewer was moved or replaced mid-read
    return state["drawn"] if state["connected"] and not state["message"] else None


def _require_live(take: Take, step: str, shows: Callable[[str], bool], what: str) -> None:
    """Fail unless the viewer below the screen shows *what* and redraws it."""
    seen: set[str] = set()

    def redrawn() -> bool:
        picture = _drawn(take.page, shows)
        if picture is not None:
            seen.add(picture)
        return len(seen) > 1

    if not video_take.poll(take.page, redrawn, REDRAW_BUDGET_MS):
        why = "does not update" if seen else "is not on view below the screen"
        raise ProbeFailed(step, f"{what} {why}; the agent said:\n{take.tail()}")


def _made_plot(take: Take) -> bool:
    """Whether a plot was made since the recording began."""
    artifacts = capture.fetch_artifacts(
        take.ctx.stack.artifact_port, take.ctx.stack.operator_secret
    )
    return any(
        a.get("artifact_type") == video_check_plot.PLOT_ARTIFACT_TYPE
        and a.get("id") not in take.ctx.before_ids
        for a in artifacts
    )


def _answered(step: str, shows: Callable[[str], bool], what: str) -> Callable[[Take], bool]:
    """A check that the agent's turn is over and the viewer shows *what* live."""

    def done(take: Take) -> bool:
        if take.turn() != "ended":
            return False
        if _made_plot(take):
            raise ProbeFailed(step, "the agent made a plot instead of using the waveform viewer")
        if any(tile.is_visible() for tile in take.page.query_selector_all(ARTIFACT_TILES)):
            raise ProbeFailed(step, "an artifact's tile is open beside the screen")
        _require_live(take, step, shows, what)
        return True

    return done


# ---------------------------------------------------------------------------
# The logbook entry
# ---------------------------------------------------------------------------


def view_problem(record: Any) -> str | None:
    """Why *record* is not the viewer's view of the septum's waveform without its rolling mean."""
    if not isinstance(record, dict) or record.get("kind") != "tool":
        return "it is not the record of a tool's view"
    tool = (record.get("tool") or {}).get("id")
    if tool != VIEWER_TOOL:
        return f"it is the record of the tool {tool!r}, not of the waveform viewer"
    curves = [c for c in record.get("curves") or [] if c.get("role") == "curve"]
    channels = [c.get("channel") for c in curves]
    if channels != [PULSE]:
        return f"its curves are of {channels}, not of {PULSE} alone"
    reference = curves[0].get("reference") or {}
    if not curves[0].get("subtracted") or reference.get("kind") != "rolling":
        return "its curve does not have a rolling mean subtracted"
    return None


def files_problem(paths: Any) -> str | None:
    """Why the files *paths* are not one picture and one record."""
    held = Counter(Path(str(p)).suffix for p in paths or [])
    if held == VIEW_FILES:
        return None
    return f"it holds {dict(held) or 'no files'}, not one picture and one record"


def _logbook(take: Take, step: str, path: str) -> bytes:
    """What the operator's logbook answers at *path* of its API."""
    stack = take.ctx.stack
    request = urllib.request.Request(
        f"{stack.base_url}/panel/ariel/api/{path}",
        headers={capture.OPERATOR_SECRET_HEADER: stack.operator_secret},
    )
    try:
        with urllib.request.urlopen(request, timeout=LOGBOOK_TIMEOUT_S) as answer:  # loopback
            return answer.read()
    except (urllib.error.URLError, OSError) as exc:
        raise ProbeFailed(step, f"the logbook did not answer {path}: {exc}") from exc


def _record(step: str, text: bytes, where: str) -> None:
    """Fail *step* unless *text* is the record of the view on screen."""
    try:
        record = json.loads(text)
    except ValueError:
        raise ProbeFailed(step, f"the record of {where} is not JSON") from None
    why = view_problem(record)
    if why:
        raise ProbeFailed(step, f"the record of {where} is not the view on screen: {why}")


def _asks(take: Take, step: str) -> list[video_check_approval.Ask]:
    """The approvals asked since the logbook prompt; fails on any but the draft's one."""
    records = take.hook_log(take.memo["log-mark"])
    asks = video_check_approval.asks_in(records)
    if len(video_check_approval.ask_records(records)) > len(asks):
        raise ProbeFailed(step, "an approval prompt without a tool name was logged")
    foreign = [ask.name for ask in asks if ask.name != APPROVED_TOOL]
    if foreign:
        raise ProbeFailed(step, f"unexpected approval prompt for {', '.join(foreign)}")
    if len({ask.tool_use_id for ask in asks}) > 1:
        raise ProbeFailed(step, f"the agent asked to write {len(asks)} drafts; the story has one")
    return asks


def _ask_to_log(take: Take) -> None:
    """Type the logbook prompt; approvals count from here."""
    take.memo["log-mark"] = video_check_approval.log_mark()
    take.submit("prompt-3", PROMPT_LOG)


def _asked(take: Take) -> None:
    """Wait for the draft's approval card; fail on any other card or a turn without one.

    The call is read before it is allowed, so a draft that is not the view's
    picture and record is never written.
    """
    watch = take.watch("ask", video_check_stall.PLOT_DIALOGS)
    ask = None
    for _ in range(max(1, -(-APPROVAL_BUDGET_MS // video_probes.POLL_MS))):
        # The card is looked for first: a hook logs its ask before the chat shows it.
        card = shown(take.page, PENDING)
        asks = _asks(take, "ask")
        if asks:
            ask = asks[0]
            break
        if card:
            raise ProbeFailed("ask", "the agent asked for something else than the logbook draft")
        state = take.turn()
        if state == "errored":
            raise ProbeFailed("ask", "the agent's turn ended in an API error")
        if state == "ended":
            raise ProbeFailed("ask", f"the turn ended without asking; it said:\n{take.tail()}")
        watch()
        take.page.wait_for_timeout(video_probes.POLL_MS)
    if ask is None:
        raise ProbeFailed("ask", f"no approval card within {APPROVAL_BUDGET_MS} ms")

    given: dict | None = None

    def called() -> bool:
        nonlocal given
        given = video_check_approval.tool_input(take.transcript, ask.tool_use_id)
        return given is not None

    if not video_take.poll(take.page, called, CARD_BUDGET_MS) or given is None:
        raise ProbeFailed("ask", f"no {APPROVED_TOOL} call {ask.tool_use_id} in the transcript")
    why = files_problem(given.get("file_paths"))
    if why:
        raise ProbeFailed("ask", f"the draft the agent asks to write is not the view's: {why}")
    if not video_take.poll(
        take.page, lambda: shown(take.page, video_chat.ALLOW, ALLOW_TEXT), CARD_BUDGET_MS
    ):
        raise ProbeFailed("ask", f"no approval card to allow; the chat shows:\n{take.tail()}")


def _drafts(take: Take, step: str) -> list[dict]:
    try:
        return list(json.loads(_logbook(take, step, "drafts"))["drafts"])
    except (ValueError, KeyError, TypeError):
        raise ProbeFailed(step, "the logbook's list of drafts is unreadable") from None


def _require_draft(take: Take, step: str) -> None:
    """Fail *step* unless the one draft holds the view's picture and record."""
    drafts = _drafts(take, step)
    if len(drafts) != 1:
        raise ProbeFailed(step, f"the logbook holds {len(drafts)} drafts; the story has one")
    draft = drafts[0]["draft_id"]
    try:
        paths = json.loads(_logbook(take, step, f"drafts/{draft}"))["attachment_paths"]
    except (ValueError, KeyError, TypeError):
        raise ProbeFailed(step, f"the draft {draft} is unreadable") from None
    why = files_problem(paths)
    if why:
        raise ProbeFailed(step, f"the draft is not the view's: {why}")
    (record,) = (Path(p).name for p in paths if Path(p).suffix == ".json")
    _record(step, _logbook(take, step, f"drafts/{draft}/attachments/{record}"), "the draft")


def _drafted(take: Take) -> None:
    """Wait for the turn to end with the draft open in the Logbook panel, then check the draft."""
    if not video_take.poll(take.page, lambda: not shown(take.page, PENDING), CARD_BUDGET_MS):
        raise ProbeFailed("draft", "the approval card did not leave after it was allowed")
    watch = take.watch("draft", video_check_stall.PLOT_DIALOGS)
    for _ in range(max(1, -(-DRAFT_BUDGET_MS // video_probes.POLL_MS))):
        if shown(take.page, PENDING):
            raise ProbeFailed(
                "draft", "the agent asked for something more; the story has one approval"
            )
        _asks(take, "draft")
        # The chat's log goes back to its top when a tile opens in the dock, and
        # stops following the turn. Put it on the newest line on every tick, so
        # the request and the agent's answer stay on screen.
        video_chat.scroll_to_end(take.page)
        state = take.turn()
        if state == "errored":
            raise ProbeFailed("draft", "the agent's turn ended in an API error")
        form = video_probes.open_draft(take.page)
        if state == "ended":
            if not _drafts(take, "draft"):
                raise ProbeFailed(
                    "draft", f"the turn ended without a draft; it said:\n{take.tail()}"
                )
            if form.get("open") and form.get("picture"):
                break
        watch()
        take.page.wait_for_timeout(video_probes.POLL_MS)
    else:
        raise ProbeFailed(
            "draft",
            f"no draft with its picture in the Logbook panel and end of the turn within "
            f"{DRAFT_BUDGET_MS} ms; the panel shows {video_probes.open_draft(take.page)}",
        )
    if form.get("files") != sum(VIEW_FILES.values()):
        raise ProbeFailed("draft", f"the draft lists {form.get('files')} files, not two")
    _require_draft(take, "draft")
    video_chat.scroll_to_end(take.page)


def _show_draft(take: Take) -> None:
    """Bring the draft's picture and record into view."""
    if not video_probes.reveal_in_logbook(take.page, DRAFT_FILES):
        raise ProbeFailed("picture", "the draft's files do not come into view")


def _reach_submit(take: Take) -> None:
    """Rest the cursor on Submit."""
    box = take.page.frame_locator(video_probes.ARIEL_IFRAME).locator(SUBMIT).first.bounding_box()
    if not box:
        raise ProbeFailed("submit", "the draft's Submit button is not on screen")
    video_overlay.move_cursor(take.page, box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    take.page.wait_for_timeout(SUBMIT_REST_MS)


def _submit(take: Take) -> None:
    """Press Submit; keep the id of the entry the logbook answers with."""
    logbook = take.page.frame_locator(video_probes.ARIEL_IFRAME)
    with take.page.expect_response(
        lambda r: r.url.endswith("/api/entries/upload") and r.request.method == "POST",
        timeout=ENTRY_BUDGET_MS,
    ) as sent:
        logbook.locator(SUBMIT).first.click(timeout=video_take.CLICK_TIMEOUT_MS)
    if not sent.value.ok:
        raise ProbeFailed("save", f"the logbook refused the entry: HTTP {sent.value.status}")
    take.memo["entry"] = sent.value.json()["entry_id"]


def _save(take: Take) -> None:
    """Off camera: press Submit and wait for the entry at rest."""
    _submit(take)
    _entry(take)
    take.page.wait_for_timeout(ENTRY_REST_MS)


def _entry(take: Take) -> None:
    """Wait for the entry's card, check the record the entry serves, bring the card into view.

    Ends when the logbook's note on the saved entry is gone.
    """
    entry = take.memo["entry"]
    seen: dict = {}

    def carded() -> bool:
        nonlocal seen
        seen = video_probes.logged_views(take.page)
        cards = seen.get("cards") or []
        return (
            seen.get("selected") == entry
            and len(cards) == 1
            and set(cards[0]["actions"]) == VIEW_ACTIONS
        )

    if not video_take.poll(take.page, carded, ENTRY_BUDGET_MS):
        raise ProbeFailed(
            "save",
            f"the Logbook panel does not show entry {entry} with one logged view that "
            f"opens recorded and live: {seen}",
        )
    if seen["cards"][0]["signals"] != [PULSE]:
        raise ProbeFailed("save", f"the card lists {seen['cards'][0]['signals']}, not {PULSE}")
    if _drafts(take, "save"):
        raise ProbeFailed("save", "a draft is left after Submit")
    _record("save", _logbook(take, "save", f"entries/{entry}/screen-records/1"), "the entry")
    if not video_probes.reveal_in_logbook(take.page, CARD):
        raise ProbeFailed("save", "the card of the logged view does not come into view")
    if not video_take.poll(
        take.page, lambda: not video_probes.logbook_toast(take.page), TOAST_BUDGET_MS
    ):
        raise ProbeFailed("save", "the logbook's note on the saved entry stays on screen")


def _point_at_actions(take: Take) -> None:
    """Outline the card's two buttons for a moment."""
    logbook = take.page.frame_locator(video_probes.ARIEL_IFRAME)
    boxes = [button.bounding_box() for button in logbook.locator(CARD_ACTIONS).all()]
    if len(boxes) != len(VIEW_ACTIONS) or not all(boxes):
        raise ProbeFailed("actions", f"the card's buttons are not on screen: {boxes}")
    left = min(b["x"] for b in boxes)
    top = min(b["y"] for b in boxes)
    video_overlay.set_spotlight(
        take.page,
        {
            "x": left,
            "y": top,
            "width": max(b["x"] + b["width"] for b in boxes) - left,
            "height": max(b["y"] + b["height"] for b in boxes) - top,
        },
    )
    try:
        take.page.wait_for_timeout(ACTIONS_HOLD_MS)
    finally:
        video_overlay.set_spotlight(take.page, None)


CANOPY = (
    hold("overview", OVERVIEW, 1_600),
    Beat("point", DRILL, _point),
    Beat("drill", DRILL, _drill),
    hold("sector", DRILL, 1_400),
    Beat("menu", CHANNEL, _menu),
    hold("channel", CHANNEL, 2_000),
    Beat("menu-close", CHANNEL, _menu_close),
    focus("focus-1", ASK),
    prompt("prompt-1", ASK, PROMPT_PULSE),
    wait_until(
        "live",
        READ,
        _answered("live", lambda address: not subtracts_mean(address), "the live waveform"),
        what="no live waveform and end of the turn",
        budget_ms=ANSWER_BUDGET_MS,
        fast_forward=True,
        refuse=REFUSE,
        dialogs=video_check_stall.PLOT_DIALOGS,
    ),
    hold("below", LIVE, 2_500),
    # No caption over a curve at rest: the bar would cover its axis.
    hold("pulse", None, 3_000),
    focus("focus-2", REFINE),
    prompt("prompt-2", REFINE, PROMPT_RESIDUAL),
    wait_until(
        "residual",
        WORK,
        _answered("residual", subtracts_mean, "the waveform without its rolling mean"),
        what="no waveform without its rolling mean and end of the turn",
        budget_ms=ANSWER_BUDGET_MS,
        fast_forward=True,
        refuse=REFUSE,
        dialogs=video_check_stall.PLOT_DIALOGS,
    ),
    hold("left", LEFT, 2_500),
    # Long enough to watch several pulses arrive.
    hold("result", None, 7_000),
    focus("focus-3", KEEP),
    Beat("prompt-3", KEEP, _ask_to_log),
    Beat("ask", READS, _asked, fast_forward=True),
    hold("approval", APPROVE, 2_000),
    click("approve", APPROVE, video_chat.ALLOW, text=ALLOW_TEXT),
    Beat("draft", DRAFT, _drafted, fast_forward=True),
    Beat("picture", DRAFT, _show_draft),
    hold("draft-held", DRAFT, 3_000),
    Beat("submit", SEND, _reach_submit),
    # The click, the wait for the entry and the logbook's note on it are left out.
    Beat("save", SEND, _save, cut=True),
    hold("entry", SEND, ENTRY_HOLD_MS),
    Beat("actions", LOGGED, _point_at_actions),
    # Long enough to read the card.
    hold("logged", LOGGED, 3_000),
)
