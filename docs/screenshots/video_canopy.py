"""The CANOPY demo: from the facility overview to an analysis of one pulse.

The video opens on the facility overview in the Screens tab. The operator clicks
the injection area, which opens sector 01, and right-clicks the septum's current
to see the channel's menu. They ask the agent for the septum's waveform, drag the
plot under the screen, and ask for the rolling mean to be taken out. The screen
stays in view throughout.

The clicks are pointer clicks on the screen itself, found by the widget ids of
the demo's screen files. The plots are found by what they draw: a new
interactive plot with a curve as long as a waveform, and for the second one a
figure that says what was taken out.
"""

from __future__ import annotations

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

PROMPT_PULSE = "Plot the current waveform of the storage ring injection septum"
PROMPT_RESIDUAL = "Subtract its rolling mean and show me what is left"

SECTOR = "library/storage-ring/sectors/sector-01"
#: The overview's clickable area over the injection straight.
INJECTION = '[data-screen-id="facility/overview"] [data-node-id="w-749"]'
SEPTUM = "SR:MAG:SEPTUM:01:CURRENT:RB"
READBACK = f'[data-screen-id="storage-ring/sectors/sector-01"] [data-pv="{SEPTUM}"]'
MENU = '[data-testid="canopy-pv-menu"]'
COLLAPSE = "Collapse screen browser"

#: The Artifacts tile's panel id; a plot dragged into the dock has a tile of its own.
ARTIFACTS = "artifacts"
PENDING = '#operator-container .op-card[data-state="pending"]'
REFUSE = ((PENDING, "the agent asked for something; the story has no approval"),)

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
READ = "The agent finds the channel and plots it"
BESIDE = "Drag the plot under the screen"
REFINE = "Ask for the next step"
WORK = "The agent works on the same data"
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
        take.page, box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=40
    )
    take.page.wait_for_timeout(1_200)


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
# The plots
# ---------------------------------------------------------------------------


def is_waveform(html: str) -> bool:
    """Whether *html* plots a curve as long as a waveform."""
    return video_check_plot.longest_curve(html) >= MIN_POINTS


def is_residual(html: str) -> bool:
    """Whether *html* plots a waveform and says its rolling mean was taken out."""
    drawn = video_check_plot.drawn_text(html).lower()
    return is_waveform(html) and any(word in drawn for word in RESIDUAL_WORDS)


def _new_plot(take: Take, matches: Callable[[str], bool]) -> str | None:
    """The newest plot made since the recording began, not found before, that *matches*."""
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
    known = take.ctx.before_ids | set(take.memo.get("plots", ()))
    return video_check_plot.find_plot_artifact(newest_first, known, fetch, matches)


def _plotted(step: str, matches: Callable[[str], bool]) -> Callable[[Take], bool]:
    """A check that the agent's turn is over and left a plot that *matches*."""

    def done(take: Take) -> bool:
        if take.turn() != "ended":
            return False
        plot = _new_plot(take, matches)
        if plot is None:
            raise ProbeFailed(step, f"the turn ended without the plot; it said:\n{take.tail()}")
        take.memo.setdefault("plots", []).append(plot)
        return True

    return done


def _tile(panel_id: str) -> str:
    return f'iframe.panel-iframe[data-panel-id="{panel_id}"]'


def _shown_in(page: Any, panel_id: str, plot: str) -> bool:
    """Whether the tile *panel_id* is on screen and has drawn *plot*."""
    element = page.query_selector(_tile(panel_id))
    if element is None or not element.is_visible():
        return False
    panel = element.content_frame()
    return panel is not None and video_probes.preview_rendered(panel, plot)


def _await_plot(take: Take, step: str, panel_id: str, plot: str) -> None:
    """Wait until *plot* is drawn in its tile, with the screen still in view."""
    if not video_take.poll(take.page, lambda: _shown_in(take.page, panel_id, plot), OPEN_BUDGET_MS):
        raise ProbeFailed(step, f"plot {plot} did not render in the tile {panel_id!r}")
    if not take.page.locator(SCREENS_FRAME).first.is_visible():
        raise ProbeFailed(step, "the plot took the screen's place instead of a tile of its own")


def _row(take: Take, step: str, plot: str) -> Any:
    """The plot's row in the sidebar's session tree, once it is listed."""
    if not video_take.poll(
        take.page, lambda: video_probes.card_shown(take.page, plot), ROW_BUDGET_MS
    ):
        raise ProbeFailed(step, f"plot {plot} has no row in the sidebar")
    return take.page.locator(video_probes.artifact_row(plot)).first


def _open_beside(take: Take) -> None:
    """Drag the plot's row onto the lower half of the Screens tile.

    An agent that opened the Artifacts tile itself has already made the room:
    the row is then clicked, which shows the plot there.
    """
    plot = take.memo["plots"][-1]
    row = _row(take, "open-plot", plot)
    artifacts = take.page.query_selector(_tile(ARTIFACTS))
    if artifacts is not None and artifacts.is_visible():
        take.click(row)
        _await_plot(take, "open-plot", ARTIFACTS, plot)
        return
    start = row.bounding_box()
    tile = take.page.locator(SCREENS_FRAME).first.bounding_box()
    if not start or not tile:
        raise ProbeFailed("open-plot", "the plot's row or the Screens tile is not on screen")
    video_overlay.move_cursor(
        take.page, start["x"] + start["width"] / 3, start["y"] + start["height"] / 2
    )
    take.page.mouse.down()
    video_overlay.move_cursor(
        take.page,
        tile["x"] + tile["width"] / 2,
        tile["y"] + tile["height"] * DROP_HEIGHT,
        steps=40,
    )
    take.page.wait_for_timeout(DROP_HOLD_MS)
    take.page.mouse.up()
    _await_plot(take, "open-plot", f"artifact:{plot}", plot)


def _open_next(take: Take) -> None:
    """Click the second plot's row: it takes the first plot's tile."""
    plot = take.memo["plots"][-1]
    take.click(_row(take, "open-residual", plot))
    _await_plot(take, "open-residual", ARTIFACTS, plot)


CANOPY = (
    hold("overview", OVERVIEW, 3_000),
    Beat("point", DRILL, _point),
    Beat("drill", DRILL, _drill),
    hold("sector", DRILL, 2_500),
    Beat("menu", CHANNEL, _menu),
    hold("channel", CHANNEL, 3_500),
    Beat("menu-close", CHANNEL, _menu_close),
    focus("focus-1", ASK),
    prompt("prompt-1", ASK, PROMPT_PULSE),
    wait_until(
        "plot",
        READ,
        _plotted("plot", is_waveform),
        what="no waveform plot and end of the turn",
        budget_ms=PLOT_BUDGET_MS,
        fast_forward=True,
        refuse=REFUSE,
        dialogs=video_check_stall.PLOT_DIALOGS,
    ),
    Beat("open-plot", BESIDE, _open_beside),
    # No caption over a plot at rest: the bar would cover its axis.
    hold("pulse", None, 4_000),
    focus("focus-2", REFINE),
    prompt("prompt-2", REFINE, PROMPT_RESIDUAL),
    wait_until(
        "residual",
        WORK,
        _plotted("residual", is_residual),
        what="no plot without the rolling mean and end of the turn",
        budget_ms=PLOT_BUDGET_MS,
        fast_forward=True,
        refuse=REFUSE,
        dialogs=video_check_stall.PLOT_DIALOGS,
    ),
    Beat("open-residual", LEFT, _open_next),
    hold("left", LEFT, 2_500),
    hold("result", None, 5_000),
)
