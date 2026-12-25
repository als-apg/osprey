"""The CANOPY demo: from the facility overview to an analysis of a live pulse.

The video opens on the facility overview in the Screens tab. The operator clicks
the injection area, which opens sector 01, and right-clicks the septum's current
to see the channel's menu. They ask the agent for the septum's live waveform,
which it opens in CANOPY's waveform viewer below the screen. They drag the viewer
onto the screen's tile to give it the room, and ask for the rolling mean to be
taken out. That plot goes under the waveform, which keeps updating.

The clicks are pointer clicks on the screen itself, found by the widget ids of
the demo's screen files. The waveform passes when the viewer is open on the
septum's channel and its curve is redrawn; a static plot in its place fails the
take. The second plot is found by what it draws: a new interactive plot with a
curve as long as a waveform and a figure that says what was taken out.
"""

from __future__ import annotations

import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from docs.screenshots import (
    capture,
    video_check_plot,
    video_check_stall,
    video_landing,
    video_overlay,
    video_probes,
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
# "One pulse" and "a new plot": the viewer can take out a rolling mean itself, over
# the last pulses, and would answer the bare question there.
PROMPT_RESIDUAL = "Take one pulse, subtract its rolling mean and show me what is left in a new plot"

SECTOR = "library/storage-ring/sectors/sector-01"
#: The overview's clickable area over the injection straight.
INJECTION = '[data-screen-id="facility/overview"] [data-node-id="w-749"]'
SEPTUM = "SR:MAG:SEPTUM:01:CURRENT:RB"
SECTOR_SCREEN = '[data-screen-id="storage-ring/sectors/sector-01"]'
READBACK = f'{SECTOR_SCREEN} [data-pv="{SEPTUM}"]'
PULSE = "SR:MAG:SEPTUM:01:CURRENT:WAVEFORM"
#: The waveform viewer's page in the Screens tile, and its tab there.
VIEWER = 'iframe[data-tab-key^="@waveform"]'
VIEWER_TAB = '[role="tab"][data-tab-key^="@waveform"]'
MENU = '[data-testid="canopy-pv-menu"]'
COLLAPSE = "Collapse screen browser"

#: The Artifacts tile's panel id; a plot dragged into the dock has a tile of its own.
ARTIFACTS = "artifacts"
PENDING = '#operator-container .op-card[data-state="pending"]'
REFUSE = ((PENDING, "the agent asked for something; the story has no approval"),)

# The simulator refreshes the pulse about once a second.
REDRAW_BUDGET_MS = 8_000
# The waveform holds 500 samples; a plot of part of it still counts.
MIN_POINTS = 200
#: Words a figure uses for what is left without its rolling mean.
RESIDUAL_WORDS = ("rolling", "moving", "residual", "ripple", "detrend", "subtract", "minus")

SCREEN_BUDGET_MS = 20_000
MENU_BUDGET_MS = 5_000
PLOT_BUDGET_MS = 600_000
ROW_BUDGET_MS = 15_000
OPEN_BUDGET_MS = 30_000
# Where on the Screens tile a plot is dropped: its lower half, above the strip
# along the dock's edge that would span the chat as well.
DROP_HEIGHT = 0.78
DROP_HOLD_MS = 700

OVERVIEW = "A screen shows the machine live"
DRILL = "Click an area to open its screen"
CHANNEL = "Right-click a value for its channel"
ASK = "Ask the agent about what you see"
READ = "The agent finds the channel and opens it live"
LIVE = "The live waveform, below the screen"
ROOM = "Drag its tab to give it the room"
REFINE = "Ask for the next step"
WORK = "The agent works on one pulse of it"
BESIDE = "The plot goes under the live waveform"
LEFT = "What is left after the rolling mean"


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
    return PULSE in urllib.parse.parse_qs(urllib.parse.urlsplit(address).query).get("pv", ())


def _viewer(page: Any) -> Any | None:
    """The frame of the waveform viewer on view in the Screens tile, or ``None``."""
    screens = page.query_selector(SCREENS_FRAME)
    frame = screens.content_frame() if screens is not None else None
    if frame is None:
        return None
    for element in frame.query_selector_all(VIEWER):
        if element.is_visible() and shows_pulse(element.get_attribute("src") or ""):
            return element.content_frame()
    return None


def _drawn(page: Any) -> str | None:
    """The picture of the live pulse the viewer shows now, or ``None`` without one."""
    from playwright.sync_api import Error as PlaywrightError

    try:
        viewer = _viewer(page)
        state = viewer.evaluate(_VIEWER_JS) if viewer is not None else {}
    except PlaywrightError:
        return None  # the viewer was moved or replaced mid-read
    return state.get("drawn") if state.get("connected") and not state.get("message") else None


def _require_live(take: Take, step: str) -> None:
    """Fail unless the viewer shows the septum's waveform and redraws it."""
    seen: set[str] = set()

    def redrawn() -> bool:
        picture = _drawn(take.page)
        if picture is not None:
            seen.add(picture)
        return len(seen) > 1

    if not video_take.poll(take.page, redrawn, REDRAW_BUDGET_MS):
        why = "shows it but does not update" if seen else f"does not show {PULSE}"
        raise ProbeFailed(step, f"the waveform viewer {why}; the agent said:\n{take.tail()}")


def _live(take: Take) -> bool:
    """Whether the agent's turn is over, with the live waveform below the screen."""
    if take.turn() != "ended":
        return False
    if _new_plot(take, lambda _html: True) is not None:
        raise ProbeFailed("live", "the agent made a static plot, not the live waveform")
    _require_live(take, "live")
    if not _screens(take.page).locator(SECTOR_SCREEN).first.is_visible():
        raise ProbeFailed("live", "the waveform covers the screen instead of sitting below it")
    return True


def _drag(take: Take, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Drag from *start* to *end*, resting there so the drop target shows."""
    video_overlay.move_cursor(take.page, *start)
    take.page.mouse.down()
    video_overlay.move_cursor(take.page, *end, steps=40)
    take.page.wait_for_timeout(DROP_HOLD_MS)
    take.page.mouse.up()


def _give_room(take: Take) -> None:
    """Drag the viewer's tab onto the screen's tile, which it then fills."""
    screens = _screens(take.page)
    tab = screens.locator(VIEWER_TAB).first.bounding_box()
    screen = screens.locator(SECTOR_SCREEN).first
    tile = screen.bounding_box()
    if not tab or not tile:
        raise ProbeFailed("room", "the viewer's tab or the screen is not in view")
    _drag(
        take,
        (tab["x"] + tab["width"] / 3, tab["y"] + tab["height"] / 2),
        # The screen runs on under the viewer, so its own middle is not the tile's.
        (tile["x"] + tile["width"] / 2, (tile["y"] + tab["y"]) / 2),
    )
    if not video_take.poll(take.page, lambda: not screen.is_visible(), OPEN_BUDGET_MS):
        raise ProbeFailed("room", "the viewer did not take the screen's tile")
    _require_live(take, "room")


# ---------------------------------------------------------------------------
# The plot
# ---------------------------------------------------------------------------


def is_waveform(html: str) -> bool:
    """Whether *html* plots a curve as long as a waveform."""
    return video_check_plot.longest_curve(html) >= MIN_POINTS


def is_residual(html: str) -> bool:
    """Whether *html* plots a waveform and says its rolling mean was taken out."""
    drawn = video_check_plot.drawn_text(html).lower()
    return is_waveform(html) and any(word in drawn for word in RESIDUAL_WORDS)


def _new_plot(take: Take, matches: Callable[[str], bool]) -> str | None:
    """The newest plot made since the recording began that *matches*."""
    port, secret = take.ctx.stack.artifact_port, take.ctx.stack.operator_secret

    def fetch(path: str) -> str:
        request = capture.artifact_request(port, path, secret)
        with urllib.request.urlopen(
            request, timeout=video_landing.ARTIFACT_FETCH_TIMEOUT_S
        ) as resp:
            return resp.read().decode("utf-8", "replace")

    newest_first = sorted(
        capture.fetch_artifacts(port, secret),
        key=lambda a: str(a.get("timestamp") or ""),
        reverse=True,
    )
    return video_check_plot.find_plot_artifact(newest_first, take.ctx.before_ids, fetch, matches)


def _plotted(take: Take) -> bool:
    """Whether the agent's turn is over, with the plot of what is left."""
    if take.turn() != "ended":
        return False
    plot = _new_plot(take, is_residual)
    if plot is None:
        raise ProbeFailed("residual", f"the turn ended without the plot; it said:\n{take.tail()}")
    take.memo["plot"] = plot
    return True


def _tile(panel_id: str) -> str:
    return f'iframe.panel-iframe[data-panel-id="{panel_id}"]'


def _shown_in(page: Any, panel_id: str, plot: str) -> bool:
    """Whether the tile *panel_id* is on screen and has drawn *plot*."""
    element = page.query_selector(_tile(panel_id))
    if element is None or not element.is_visible():
        return False
    panel = element.content_frame()
    return panel is not None and video_probes.preview_rendered(panel, plot)


def _open_under(take: Take) -> None:
    """Drag the plot's row onto the lower half of the Screens tile.

    An agent that opened the Artifacts tile itself has already made the room:
    the row is then clicked, which shows the plot there.
    """
    plot = take.memo["plot"]
    if not video_take.poll(
        take.page, lambda: video_probes.card_shown(take.page, plot), ROW_BUDGET_MS
    ):
        raise ProbeFailed("open-plot", f"plot {plot} has no row in the sidebar")
    row = take.page.locator(video_probes.artifact_row(plot)).first
    artifacts = take.page.query_selector(_tile(ARTIFACTS))
    if artifacts is not None and artifacts.is_visible():
        take.click(row)
        panel_id = ARTIFACTS
    else:
        start = row.bounding_box()
        tile = take.page.locator(SCREENS_FRAME).first.bounding_box()
        if not start or not tile:
            raise ProbeFailed("open-plot", "the plot's row or the Screens tile is not on screen")
        _drag(
            take,
            (start["x"] + start["width"] / 3, start["y"] + start["height"] / 2),
            (tile["x"] + tile["width"] / 2, tile["y"] + tile["height"] * DROP_HEIGHT),
        )
        # Off the curve, onto the new tile's title bar.
        video_overlay.move_cursor(
            take.page, tile["x"] + tile["width"] * 0.6, tile["y"] + tile["height"] / 2 + 25
        )
        panel_id = f"artifact:{plot}"
    if not video_take.poll(take.page, lambda: _shown_in(take.page, panel_id, plot), OPEN_BUDGET_MS):
        raise ProbeFailed("open-plot", f"plot {plot} did not render in the tile {panel_id!r}")
    _require_live(take, "open-plot")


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
        _live,
        what="no live waveform and end of the turn",
        budget_ms=PLOT_BUDGET_MS,
        fast_forward=True,
        refuse=REFUSE,
        dialogs=video_check_stall.PLOT_DIALOGS,
    ),
    hold("below", LIVE, 3_000),
    Beat("room", ROOM, _give_room),
    # No caption over a plot at rest: the bar would cover its axis.
    hold("pulse", None, 3_000),
    focus("focus-2", REFINE),
    prompt("prompt-2", REFINE, PROMPT_RESIDUAL),
    wait_until(
        "residual",
        WORK,
        _plotted,
        what="no plot without the rolling mean and end of the turn",
        budget_ms=PLOT_BUDGET_MS,
        fast_forward=True,
        refuse=REFUSE,
        dialogs=video_check_stall.PLOT_DIALOGS,
    ),
    Beat("open-plot", BESIDE, _open_under),
    hold("left", LEFT, 2_500),
    hold("result", None, 5_000),
)
