"""The CANOPY demo: from the facility overview to an analysis of a live pulse.

The video opens on the facility overview in the Screens tab. The operator clicks
the injection area, which opens sector 01, and right-clicks the septum's current
to see the channel's menu. They ask the agent for the septum's live waveform,
which it opens in CANOPY's waveform viewer below the screen, and then for the
rolling mean to be taken out, which the viewer does live. The screen stays on top
throughout.

The clicks are pointer clicks on the screen itself, found by the widget ids of
the demo's screen files. Each answer passes when the viewer is open below the
screen on the septum's channel, its curve is redrawn, and the viewer subtracts a
rolling mean or not as asked. A plot made in its place fails the take.
"""

from __future__ import annotations

import urllib.parse
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from docs.screenshots import (
    capture,
    video_check_plot,
    video_check_stall,
    video_landing,
    video_overlay,
    video_take,
)
from docs.screenshots.video_beats import Beat, focus, hold, prompt, wait_until
from docs.screenshots.video_landing import SCREENS_FRAME
from docs.screenshots.video_probes import ProbeFailed

if TYPE_CHECKING:
    from docs.screenshots.video_take import Take, TakeContext

PROMPT_PULSE = (
    "Show me the live current waveform of the storage ring injection septum below this screen"
)
PROMPT_RESIDUAL = "Subtract its rolling mean and show me what is left"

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
REFUSE = ((PENDING, "the agent asked for something; the story has no approval"),)

# The simulator refreshes the pulse about once a second.
REDRAW_BUDGET_MS = 8_000
SCREEN_BUDGET_MS = 20_000
MENU_BUDGET_MS = 5_000
ANSWER_BUDGET_MS = 600_000

OVERVIEW = "A screen shows the machine live"
DRILL = "Click an area to open its screen"
CHANNEL = "Right-click a value for its channel"
ASK = "Ask the agent about what you see"
READ = "The agent finds the channel and opens it live"
LIVE = "The live waveform, below the screen"
REFINE = "Ask for the next step"
WORK = "The agent sets the viewer to subtract it"
LEFT = "What is left, live"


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
    """Whether a viewer page at *address* plots what is left without the rolling mean."""
    query = _query(address)
    return bool(query.get("roll")) and query.get("delta") == ["1"]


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
)
