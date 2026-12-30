"""The Correlation plot in the logbook, on a deployed demo stack.

A paused plot of two channels against a third is logged; draft and card name the signals,
what each is plotted against, the period and the counts. A search for the channel on the X
axis finds the entry. "Show recorded" draws the points, the fit lines and the statistics of
the capture. The live points of a recorded pair, added from a screen's channel menu, are
drawn beside the recorded ones and return after a reload. That view, logged again, keeps
the time, the control target and the source entry of its recorded points, also after a
change of the target. "Reopen live" brings back every setting and collects up to the
present.

The agent logs the tab, opens the entry and adds the live points. One entry holds a
screen and a view of each of the three tools. A record of the first release with tool
records still opens.

What a chart draws is read from its canvas: the marks and lines from the pixels, the
legend from the texts written to it.

The stack, the operator and the scripted agent are this directory's shared
fixtures (``conftest.py``). The module runs off the hosted CI lanes
(``E2E_OFF_CI`` in ``scripts/repo_checks.py``), under ``-p no_skips``.

CONTAINER SAFETY: see ``conftest.py``. This module only runs commands inside the
operator's own web-terminal container, and its one write goes to the demo stack's
simulated target.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from math import hypot, log10
from typing import Any
from urllib.parse import quote

import pytest

from tests.e2e.browser.conftest import RECORD_TOOL, Operator
from tests.e2e.browser.test_screen_log import (
    ADD,
    SECOND,
    _draft_holds,
    _filtered,
    _open_log_menu,
    _open_window,
    _press,
    _record_text,
    _same_screen,
    _searched,
    _send,
    _show,
)
from tests.e2e.browser.test_screen_restore import SIMULATED_NAME, _open_writable
from tests.e2e.browser.test_tool_agent import (
    _call,
    _captured,
    _command,
    _draft_by_agent,
    _files,
    _tab,
)
from tests.e2e.browser.test_tool_log import (
    SEPTUM as SEPTUM_TRACE,
)
from tests.e2e.browser.test_tool_log import (
    WAVEFORM,
    _cards,
    _curve,
    _drawn,
    _line,
    _log_view,
    _pause,
    _show_panel,
    _show_tool,
    _stated,
    _text_of,
    _tool_page,
    _tool_record,
    _wait,
)
from tests.e2e.browser.test_tool_reopen import (
    ACTIONS,
    LANDING_A,
    LOW,
    OTHER,
    OTHER_NAME,
    SEPTUM_SCREEN,
    _bar,
    _card_time,
    _change_target,
    _document,
    _entry_card,
    _entry_with,
    _exported,
    _find_canopy,
    _landing_a,
    _live_drawn,
    _open_view,
    _points,
    _same,
    _set_septum,
    _shown_name,
    _tabs,
    _turn_to,
    septum_screen,  # noqa: F401
    simulated_again,  # noqa: F401
)
from tests.e2e.browser.test_tool_trace import (
    TRACE,
    _facts,
    _lacks,
    _live,
    _log,
    _origin_in,
    _origins,
    _query_of,
    _reload,
    _rgb,
    _shows,
    _span,
)

pytestmark = [
    pytest.mark.browser,
    pytest.mark.slow,
    pytest.mark.model_free,
    pytest.mark.harness_benchmark,
]

CORRELATION = "correlation"
#: The channel on the X axis. It follows its setpoint, 3000 A at start.
X = "SR:MAG:SEPTUM:01:CURRENT:RB"
#: Two correctors of the transfer line, whose currents differ by a few mA.
Y, OTHER_Y = "BTS:MAG:VCM:02:CURRENT:RB", "BTS:MAG:VCM:03:CURRENT:RB"
#: A channel that is no curve of the plot.
TRIGGER = "SR:MAG:SEPTUM:02:CURRENT:RB"
#: A screen of the demo that shows all of them.
SHOWN = "library/injector/bts/bts"

#: Fewer rows than the lookback has seconds, so that the counts differ.
ROWS, LOOKBACK = 60, timedelta(minutes=5)
#: Axis ranges that hold the noise of the channels.
RANGES = {"xauto": 0, "xmin": 2999.5, "xmax": 3000.5, "yauto": 0, "ymin": 1.02, "ymax": 1.037}
#: The size in px of the logged marks, large enough to see whether one is hollow.
MARK = 8

#: The size of the operator's window that gives the plot room.
WINDOW = {"width": 2600, "height": 1200}
#: The same with the logbook beside the screens, as after the agent opened a tool.
WINDOW_BESIDE = {"width": 4600, "height": 1200}


# --------------------------------------------------------------------------- #
# The operator at a Correlation view
# --------------------------------------------------------------------------- #


def _query(*settings: str, **ranges: float) -> str:
    """The query of the two correctors against the septum, with the given and more settings."""
    roles = [f"x={X}", f"y={Y}", f"y={OTHER_Y}"]
    return "&".join([*roles, *(f"{k}={v}" for k, v in (RANGES | ranges).items()), *settings])


#: A plot of the last minute with its statistics. The curves state no colours, so the live
#: points of a recorded pair have the colour of the recorded ones.
PLOT = _query(
    f"n={ROWS}",
    f"lookback={LOOKBACK.seconds // 60}m",
    "readout=1",
    f"m1=circle,{MARK},1",
    f"m2=diamond,{MARK},1",
)

#: Keeps the texts each canvas shows; a clear starts its list afresh.
_KEEP_TEXTS_JS = """
(() => {
  const drawn = new WeakMap();
  const proto = CanvasRenderingContext2D.prototype;
  const {fillText, clearRect} = proto;
  proto.fillText = function (...args) {
    drawn.set(this.canvas, [...(drawn.get(this.canvas) ?? []), String(args[0])]);
    return fillText.apply(this, args);
  };
  proto.clearRect = function (...args) {
    drawn.set(this.canvas, []);
    return clearRect.apply(this, args);
  };
  window.drawnTexts = (canvas) => drawn.get(canvas) ?? [];
})();
"""


def _prepare(operator: Operator) -> None:
    """Have every window that opens from here on keep the texts its charts show."""
    operator.context.add_init_script(_KEEP_TEXTS_JS)


def _open_wide(operator: Operator) -> None:
    _prepare(operator)
    _open_window(operator)
    operator.page.set_viewport_size(WINDOW)


def _collected(view: dict[str, Any]) -> bool:
    """Whether every curve of *view* that is not hidden has points, enough for a fit if it has one."""
    settings, fitted = view["tool"]["settings"], {fit["curve"] for fit in view["fits"]}
    shown = [c for c in view["curves"] if c["recorded"] or c["channel"] not in settings["hidden"]]
    return bool(shown) and all(
        c["data"] is not None and (c["id"] in fitted or not settings["fit"]) for c in shown
    )


def _plot(operator: Operator, query: str = PLOT) -> str:
    """Open a plot and wait until it has all its rows; return the tab's key."""
    key = _show_tool(operator, CORRELATION, query)
    _shows(
        operator, key, lambda v: _collected(v) and all(len(_rows(v, c)) >= 40 for c in v["curves"])
    )
    return key


def _paused_plot(operator: Operator) -> str:
    """Open the plot and pause it; return the tab's key."""
    key = _plot(operator)
    _pause(operator, on=True)
    _shows(operator, key, lambda view: view["mode"] == "paused")
    return key


def _open(operator: Operator, entry: str, show: str) -> str:
    """Open the logged view of *entry* with the card's button; return the key of its new tab."""
    before = _tabs(operator)
    button = f'[data-record-action="{ACTIONS[show]}"]'
    _entry_card(operator, entry).locator(button).click(timeout=60_000)
    # The reader navigates the panel, which may give it a new document.
    _find_canopy(operator)
    _wait(lambda: len(_tabs(operator) - before) == 1, f"{show} opened no tab of its own")
    (key,) = _tabs(operator) - before
    return key


def _hide_drawings(operator: Operator, key: str, *, on: bool) -> None:
    """Hide the drawings on the plot in the tab *key*, or show them again."""
    _tool_page(operator, key).locator('[data-drawing-toggle="hide"]').click()
    _shows(operator, key, lambda view: view["tool"]["settings"]["drawingsHidden"] is on)


def _in_menu(operator: Operator, channel: str, label: str) -> None:
    """Choose *label* in the channel menu of *channel* on the open screen."""
    from playwright.sync_api import expect

    menu = operator.canopy.get_by_test_id("canopy-pv-menu")
    operator.canopy.locator(f'[data-pv~="{channel}"]:visible').first.click(button="right")
    expect(menu).to_contain_text(channel)
    menu.get_by_role("menuitem", name=label).click()
    # The menu stays open after the choice of an X.
    operator.page.keyboard.press("Escape")
    expect(menu).to_have_count(0)


def _add_from_screen(operator: Operator, key: str) -> None:
    """Add the first pair's live points to the tab *key*, with a screen's channel menu."""
    _show(operator, SHOWN)
    _in_menu(operator, X, "Correlation: use as X")
    _in_menu(operator, Y, "Correlation: plot against")
    _turn_to(operator, key)
    _wait(lambda: Y in _query_of(operator, key), "CANOPY does not keep the live points")


def _statistics(operator: Operator, key: str, recorded: bool) -> list[list[str]]:
    """The table of the *recorded* or the live curves' statistics, a list for each curve."""
    page = _tool_page(operator, key)
    table = page.get_by_test_id("recorded-statistics")
    if not recorded:
        table = page.get_by_test_id("stats-panel").locator("table").first
    rows = table.locator("tbody tr").evaluate_all(
        "(rows) => rows.map((row) => [...row.querySelectorAll('td')]"
        ".map((cell) => cell.textContent.replace(/\\\\s+/g, ' ').trim()))"
    )
    return rows


# --------------------------------------------------------------------------- #
# Views and records
# --------------------------------------------------------------------------- #


def _compares(view: dict[str, Any]) -> bool:
    """Whether *view* has live points of the first pair beside its recorded ones."""
    return _collected(view) and [c["channel"] for c in _live(view)] == [Y]


def _rows(view: dict[str, Any], curve: dict[str, Any]) -> list[tuple[float, float]]:
    """The points of *curve*: the rows with both an X and a Y."""
    x, y = (view["columns"][curve["data"][use]] for use in ("x", "y"))
    return [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]


def _of(view: dict[str, Any], part: str, curve: dict[str, Any]) -> list[dict[str, Any]]:
    """The ``statistics`` or ``fits`` of *view* for *curve*, without its id."""
    return [
        {name: value for name, value in item.items() if name != "curve"}
        for item in view[part]
        if item["curve"] == curve["id"]
    ]


def _keeps(view: dict[str, Any], record: dict[str, Any]) -> None:
    """Assert that the recorded curves of *view* are those of *record*, with fit and statistics."""
    assert _facts(view) == _facts(record)
    kept = [curve for curve in view["curves"] if curve["recorded"] is not None]
    for now, then in zip(kept, record["curves"], strict=True):
        for part in ("fits", "statistics"):
            assert _of(record, part, then), (part, then["label"])
            assert _of(view, part, now) == _of(record, part, then)


def _is_present(curve: dict[str, Any]) -> None:
    """Assert that the live *curve* ends at the present."""
    _, last = _span(curve)
    assert abs(datetime.now(UTC) - last) < timedelta(minutes=2)


def _settings(view: dict[str, Any]) -> dict[str, Any]:
    """The settings of *view* without the ids of its drawings."""
    settings = json.loads(json.dumps(view["tool"]["settings"]))
    for drawing in settings["drawings"]:
        del drawing["id"]
    return settings


# --------------------------------------------------------------------------- #
# What the chart draws
# --------------------------------------------------------------------------- #

#: How far a colour value of the ink may be from the curve's, of 255.
NEAR = 12
#: Keeps the chart as it is drawn now for ``_INK_JS``; the size of the plot's grid in px,
#: or null when there is no grid yet.
_KEEP_CHART_JS = """
(chart) => {
  const grid = chart.querySelector('svg[data-annotation-layer]')?.getBoundingClientRect();
  // The chart draws in layers, one canvas over the other.
  const layers = [...chart.querySelectorAll('.correlation-plot__chart canvas')];
  if (!grid || layers.length === 0) return null;
  const [{width, height}] = layers;
  const whole = new OffscreenCanvas(width, height).getContext('2d');
  layers.forEach((layer) => whole.drawImage(layer, 0, 0));
  const box = layers[0].getBoundingClientRect();
  chart.kept = {
    image: whole.getImageData(0, 0, width, height),
    scale: width / box.width, left: grid.left - box.left, top: grid.top - box.top,
  };
  return [grid.width, grid.height];
}
"""
#: Whether the kept chart has ink of ``color`` within ``reach`` px of each point ``[x, y]``,
#: in px from the top left corner of the plot's grid.
_INK_JS = """
(chart, {points, color, reach, near}) => {
  const {image: {data, width}, scale, left, top} = chart.kept;
  const far = Math.round(reach * scale);
  return points.map(([x, y]) => {
    const [px, py] = [Math.round((left + x) * scale), Math.round((top + y) * scale)];
    for (let dx = -far; dx <= far; dx++) {
      for (let dy = -far; dy <= far; dy++) {
        const at = 4 * ((py + dy) * width + px + dx);
        // The canvas is clear where nothing is drawn, and marks may let it through.
        if (data[at + 3] > 40 && color.every((v, k) => Math.abs(data[at + k] - v) < near)) {
          return true;
        }
      }
    }
    return false;
  });
}
"""


def _chart(operator: Operator, key: str) -> Any:
    return _tool_page(operator, key).locator(".correlation-plot__box")


class _Axis:
    """An axis with a fixed range, linear or logarithmic."""

    def __init__(self, scale: dict[str, Any]) -> None:
        self.log = scale.get("log", False)
        self.low, self.high = (self._placed(scale[end]) for end in ("min", "max"))

    def _placed(self, value: float) -> float:
        return log10(value) if self.log else value

    def part(self, value: float) -> float:
        """Where *value* is, in parts of the axis from its low end."""
        return (self._placed(value) - self.low) / (self.high - self.low)


class _Drawing:
    """What *view* says the chart draws, in px of the plot's grid."""

    def __init__(self, view: dict[str, Any], grid: list[float]) -> None:
        settings = view["tool"]["settings"]
        self.x, self.y = (_Axis(settings[scale]) for scale in ("xScale", "yScale"))
        self.grid = grid
        self.curves = [curve for curve in view["curves"] if curve["data"] is not None]
        self.marks = {
            c["id"]: sorted({self.at(*row) for row in _rows(view, c)}) for c in self.curves
        }
        self.radius = {c["id"]: c["look"]["size"] / 2 for c in self.curves}
        self.lines = {
            fit["curve"]: self._line(fit, [x for x, _ in _rows(view, curve)])
            for fit in view["fits"]
            for curve in self.curves
            if curve["id"] == fit["curve"]
        }

    def at(self, x: float, y: float) -> tuple[float, float]:
        width, height = self.grid
        return self.x.part(x) * width, (1 - self.y.part(y)) * height

    def _line(self, fit: dict[str, Any], xs: list[float]) -> list[tuple[float, float]]:
        """The points of a fit line, a px or less apart from left to right."""
        first, last = min(xs), max(xs)
        steps = int(self.grid[0])
        each = (first + (last - first) * n / steps for n in range(steps + 1))
        return [self.at(x, fit["intercept"] + fit["slope"] * x) for x in each]

    def uncovered(self, curve: str) -> list[tuple[float, float]]:
        """The marks of *curve* that no mark of another curve can hide."""
        others = [at for c, marks in self.marks.items() if c != curve for at in marks]
        near = self.radius[curve]
        return [
            (x, y)
            for x, y in self.marks[curve]
            if all(hypot(x - a, y - b) > near for a, b in others)
        ]

    def alone(self, curve: str) -> list[tuple[float, float]]:
        """The marks of *curve* that neither another mark nor a line touches."""
        own = self.radius[curve]
        others = [(c, at, self.radius[c]) for c, marks in self.marks.items() for at in marks]
        lines = [at for line in self.lines.values() for at in line]
        return [
            (x, y)
            for x, y in self.marks[curve]
            if all(
                (c, (a, b)) == (curve, (x, y)) or hypot(x - a, y - b) > own + r + 3
                for c, (a, b), r in others
            )
            and all(hypot(x - a, y - b) > own + 3 for a, b in lines)
        ]

    def free(self, curve: str) -> list[tuple[float, float]]:
        """The points of the fit line of *curve* that no mark and no other line touches."""
        marks = [(at, self.radius[c]) for c, marks in self.marks.items() for at in marks]
        others = [at for c, line in self.lines.items() if c != curve for at in line]
        return [
            (x, y)
            for x, y in self.lines[curve]
            if all(hypot(x - at[0], y - at[1]) > r + 3 for at, r in marks)
            and all(hypot(x - a, y - b) > 4 for a, b in others)
        ]


def _drawing(operator: Operator, key: str) -> _Drawing:
    """The view of the tab *key* on its plot, once it has points; keeps the chart as it is then."""
    drawing: list[_Drawing] = []

    def kept() -> bool:
        view = _shows(operator, key, _collected)
        grid = _chart(operator, key).evaluate(_KEEP_CHART_JS)
        drawing[:] = [_Drawing(view, grid)] if grid else []
        return bool(drawing)

    _wait(kept, f"the tab {key} has no chart")
    return drawing[0]


def _inked(
    operator: Operator, key: str, curve: dict[str, Any], points: list[Any], reach: float
) -> list[bool]:
    """Which of *points* have ink in the colour of *curve* within *reach* px, on the kept chart."""
    color = _rgb(curve["look"]["color"])
    asked = {"points": points, "color": color, "reach": reach, "near": NEAR}
    return _chart(operator, key).evaluate(_INK_JS, asked)


def _missing(operator: Operator, key: str, drawing: _Drawing) -> list[str]:
    """The curves of *drawing* with marks that the chart in the tab *key* lacks, in words."""
    wrong = []
    for curve in drawing.curves:
        marks, reach = drawing.uncovered(curve["id"]), drawing.radius[curve["id"]] + 1
        lacking = _inked(operator, key, curve, marks, reach).count(False)
        if lacking or not marks:
            wrong.append(f"{curve['label']}: {lacking} of {len(marks)} marks are missing")
    return wrong


def _misdrawn(operator: Operator, key: str, drawing: _Drawing) -> list[str]:
    """How the chart in the tab *key* differs from *drawing*, in words."""
    wrong = _missing(operator, key, drawing)
    for curve in drawing.curves:
        name, recorded, r = curve["id"], curve["recorded"] is not None, drawing.radius[curve["id"]]
        alone, free = drawing.alone(name), drawing.free(name)
        # Too few would prove nothing.
        if len(alone) < 3 or len(free) < 20:
            wrong.append(
                f"{curve['label']}: {len(alone)} marks and {len(free)} px of line are free"
            )
            continue
        edges = [(x + dx * r, y + dy * r) for x, y in alone for dx, dy in ((1, 0), (-1, 0), (0, 1))]
        if not all(_inked(operator, key, curve, edges, 2)):
            wrong.append(f"{curve['label']}: a mark is smaller than it should be")
        filled = _inked(operator, key, curve, alone, 0)
        if any(filled) if recorded else not all(filled):
            wrong.append(f"{curve['label']}: a mark is {'filled' if recorded else 'hollow'}")
        share = _inked(operator, key, curve, free, 0).count(True) / len(free)
        if not (0.4 < share < 0.85 if recorded else share > 0.9):
            wrong.append(f"{curve['label']}: {share:.0%} of the free fit line has ink")
    return wrong


def _draws(operator: Operator, key: str) -> None:
    """Wait until the chart in the tab *key* has the marks and fit lines of its view.

    A recorded curve has hollow marks and a dashed line, a live one filled marks and a
    solid line, which tells them apart where they have one colour.
    """
    wrong: list[str] = []

    def drawn() -> bool:
        wrong[:] = _misdrawn(operator, key, _drawing(operator, key))
        return not wrong

    try:
        _wait(drawn, "")
    except AssertionError as late:
        raise AssertionError(f"the tab {key} draws wrongly: {wrong}") from late


def _draws_density(operator: Operator, key: str) -> None:
    """Wait until the chart in the tab *key* has the cells of the chosen Y, and of it alone."""

    def drawn() -> bool:
        drawing, share = _drawing(operator, key), {}
        for curve in drawing.curves:
            marks = drawing.marks[curve["id"]]
            assert len(marks) > ROWS / 2, curve["label"]
            inked = _inked(operator, key, curve, marks, 2)
            share[curve["channel"]] = inked.count(True) / len(marks)
        return share == {Y: 0, OTHER_Y: 1}

    _wait(drawn, f"the tab {key} does not draw the density of {OTHER_Y} alone")


def _texts(operator: Operator, key: str) -> list[str]:
    """Every text on the chart: the legend, the names of the axes and their ticks."""
    canvases = _chart(operator, key).locator(".correlation-plot__chart canvas")
    return canvases.evaluate_all("(all) => all.flatMap((canvas) => window.drawnTexts(canvas))")


def _says(operator: Operator, key: str, *texts: str) -> None:
    """Wait until the chart in the tab *key* shows each of *texts*, whole."""
    _wait(
        lambda: set(texts) <= set(_texts(operator, key)),
        f"the tab {key} does not show one of {texts}",
    )


def _period(curve: dict[str, Any]) -> str:
    """The period of *curve* as the tool states it."""
    first, last = (at.astimezone(UTC) for at in _span(curve))
    end = f"{last:%H:%M:%S}" if first.date() == last.date() else f"{last:%Y-%m-%d %H:%M:%S}"
    return f"{first:%Y-%m-%d %H:%M:%S} to {end} UTC"


def _legend(record: dict[str, Any]) -> list[str]:
    """What the legend says of the curves of *record* and their fits, once they are recorded."""
    names = {c["id"]: f"{c['label']}, {_period(c)} vs {X}" for c in record["curves"]}
    fits = [f"Fit from the capture: {f['text']}, {names[f['curve']]}" for f in record["fits"]]
    assert len(fits) == len(names)
    return [*names.values(), *fits]


def _from_capture(record: dict[str, Any]) -> list[list[str]]:
    """What the table says of the statistics of *record*, once its curves are recorded."""
    return [
        [f"{stat['text']} from the capture" for stat in _of(record, "statistics", curve)]
        for curve in record["curves"]
    ]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_a_paused_plot_is_logged(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_wide(operator)
    key = _paused_plot(operator)
    _draws(operator, key)
    shown = _statistics(operator, key, recorded=False)
    draft = _log_view(operator)
    ariel = _draft_holds(operator, draft, 1)
    picture = ariel.locator("#file-preview .card img")
    assert picture.evaluate("(img) => img.decode().then(() => img.naturalWidth)") > 0
    subject, details = _text_of(ariel)
    entry = _send(operator, ariel)
    record = _tool_record(operator, entry)

    assert (record["tool"]["id"], record["mode"]) == (CORRELATION, "paused")
    assert [c["channel"] for c in record["curves"]] == [Y, OTHER_Y]
    assert {c["xChannel"]["name"] for c in record["curves"]} == {X}
    roles = {(channel["name"], channel["role"]) for channel in record["channels"]}
    assert {name for name, _ in roles} == {X, Y, OTHER_Y}
    assert {name for name, role in roles if role == "curve"} == {Y, OTHER_Y}
    assert [[s["text"] for s in _of(record, "statistics", c)] for c in record["curves"]] == shown
    ((start, end),) = {tuple(c["time"][at] for at in ("from", "to")) for c in record["curves"]}
    counts = record["curves"][0]["counts"]
    assert counts["source"] > counts["drawn"] == counts["kept"] == ROWS
    assert record["curves"][1]["counts"] == counts

    assert subject == f"Correlation: {Y}, {OTHER_Y}"
    assert _line(details, "Tool") == "Correlation"
    assert _line(details, "Control target") == SIMULATED_NAME
    first, last = (_stated(operator.stack, at) for at in (start, end))
    day, _, zone = last.split(" ", 2)
    short = f"{first.removesuffix(f' {zone}')} to {last.split(' ', 1)[1]}"
    assert _line(details, "Data") == (short if first.startswith(day) else f"{first} to {last}")
    points = f"{counts['source']} points at the source, {ROWS} drawn, {ROWS} kept in the record"
    assert [line for line in details if line.startswith("Signal")] == [
        f"Signal: {channel} against {X}, {points}" for channel in (Y, OTHER_Y)
    ]
    settings = f"Lookback: {LOOKBACK.seconds // 60}m, up to {ROWS} rows; Trigger: every 1 s"
    assert _line(details, "Settings").startswith(f"{settings}; Fit line for each curve")

    (card,) = _cards(ariel, 1)
    expect(card.locator("[data-record-title]")).to_have_text("Correlation")
    expect(card.locator("[data-record-target]")).to_have_text(SIMULATED_NAME)
    first, last = (_card_time(operator, at) for at in (start, end))
    time = re.compile(f"^{re.escape(first)} to .*{re.escape(last.rpartition(', ')[2])}$")
    expect(card.locator("[data-record-data]")).to_have_text(time)
    rows = card.locator("[data-record-signals] tbody tr")
    expect(rows).to_have_count(2)
    for row, channel in zip(rows.all(), (Y, OTHER_Y), strict=True):
        expect(row.locator("[data-signal-name]")).to_have_text(channel)
        expect(row.locator("[data-signal-note]")).to_have_text(f"Against {X}")
        expect(row.locator("td").nth(1)).to_have_text(time)
        said = [str(counts[name]) for name in ("source", "drawn", "kept")]
        assert row.locator("td").all_inner_texts()[2:] == said
    for channel in (X, Y):
        assert entry in _filtered(operator, channel)
        assert entry in _searched(operator, channel)


def test_show_recorded_draws_the_points_of_the_capture(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_wide(operator)
    entry = _log(operator, _paused_plot(operator))
    record = _tool_record(operator, entry)

    key = _open(operator, entry, "recorded")
    for reloaded in (False, True):
        if reloaded:
            _reload(operator, key)
        view = _shows(operator, key, _collected)
        assert (view["mode"], _live(view)) == ("recorded", [])
        _keeps(view, record)
        assert _origins(view) == [_origin_in(record, entry)] * 2
        _draws(operator, key)
        _says(operator, key, *_legend(record), f"{X} [A]")
        assert _statistics(operator, key, recorded=True) == _from_capture(record)
        said = f"This view shows data recorded on {SIMULATED_NAME},"
        expect(_bar(operator)).to_contain_text(said)
        mark = _tool_page(operator, key).get_by_test_id("correlation-record-mark")
        expect(mark).to_have_text(f"Recorded data: {_period(record['curves'][0])}")


def test_live_points_from_a_screens_channel_menu_are_logged_beside_the_recorded_ones(
    operator: Operator,
) -> None:
    from playwright.sync_api import expect

    _open_wide(operator)
    entry = _log(operator, _paused_plot(operator))
    record = _tool_record(operator, entry)
    logged = datetime.fromisoformat(record["capturedAt"])
    key = _open(operator, entry, "recorded")
    _shows(operator, key, _collected)
    _add_from_screen(operator, key)
    for reloaded in (False, True):
        if reloaded:
            _reload(operator, key)
        view = _shows(operator, key, _compares)
        (live,) = _live(view)
        assert live["xChannel"]["name"] == X
        _is_present(live)
        _keeps(view, record)
        _draws(operator, key)
        _says(operator, key, f"{Y} vs {X}", *_legend(record))
        assert _statistics(operator, key, recorded=True) == _from_capture(record)

    again = _log(operator, key)
    second = _tool_record(operator, again)
    assert second["mode"] == "recorded"
    _keeps(second, record)
    assert _origins(second) == [_origin_in(record, entry)] * 2
    (live,) = _live(second)
    assert (live["channel"], live["xChannel"]["name"]) == (Y, X)
    assert _span(live)[1] > logged
    rows = _entry_card(operator, again).locator("[data-record-signals] tbody tr")
    expect(rows).to_have_count(3)
    origin = f"From record 1 of entry {entry}, control target {SIMULATED_NAME}, live values"
    for row, curve in zip(rows.all(), second["curves"], strict=True):
        named = row.get_by_text(origin, exact=True)
        expect(named).to_have_count(0 if curve["recorded"] is None else 1)
        at = _card_time(operator, curve["time"]["from"])
        expect(row.locator("td").nth(1)).to_have_text(re.compile(f"^{re.escape(at)} to "))

    # Opened once more, the points of both entries are recorded, each from its own.
    twice = _open(operator, again, "recorded")
    view = _shows(operator, twice, _collected)
    assert _live(view) == []
    assert _origins(view) == [*_origins(second), _origin_in(second, again)]
    _draws(operator, twice)


#: A line and a box above all points, as a query states them.
DRAWINGS = quote(
    json.dumps(
        {
            "r": [Y],
            "b": [{"x": X}],
            "d": [
                [0, [1.036], 0, None, "#123456"],
                [4, [2999.6, 1.034, 2999.8, 1.035], 0, None, "#123456", "inside", "", 0],
            ],
        },
        separators=(",", ":"),
    )
)
#: Settings that are not the tool's defaults, by what is drawn, and what they are called.
SCATTER = (
    _query(
        *(f"trig={TRIGGER}", "n=50", "lookback=10m", "axes=overlay", "xl=Current", "l1=Corrector"),
        *("c1=%23ff8800", "m1=diamond,8,0.5", "hide=2", "cross=1", "fade=1", "drag=pan"),
        *("m=mean", "m=max", "m=~std", f"m={quote('range=max(y)-min(y)=y')}", f"ann={DRAWINGS}"),
        "readout=1",
    ),
    {
        "trigger": {"mode": "pv", "pv": TRIGGER},
        "n": 50,
        "lookback": "10m",
        "axes": "overlay",
        "labels": {X: "Current", Y: "Corrector"},
        "colors": {Y: "#ff8800"},
        "hidden": {OTHER_Y: True},
        "markers": {Y: {"shape": "diamond", "size": 8, "opacity": 0.5}},
        "crosshair": True,
        "fade": True,
        "drag": "pan",
        "readout": True,
        "xScale": {"auto": False, "min": RANGES["xmin"], "max": RANGES["xmax"]},
        "yScale": {"auto": False, "min": RANGES["ymin"], "max": RANGES["ymax"]},
        "drawingsHidden": True,
    },
)
DENSITY = (
    _query(
        *("view=density", f"dy={OTHER_Y}", "xlog=1", "ylog=1", "fire=rising", f"trig={TRIGGER}"),
        *("fit=0", "legend=0", "grid=0", "tip=0", "dist=1", "rail=0", "readout=1", "lookback=1h"),
    ),
    {
        "view": "density",
        "dy": OTHER_Y,
        "fire": "rising",
        "lookback": "1h",
        **dict.fromkeys(("fit", "legend", "grid", "tooltip", "drawingTools"), False),
        "dist": True,
        "xScale": {"auto": False, "min": RANGES["xmin"], "max": RANGES["xmax"], "log": True},
        "yScale": {"auto": False, "min": RANGES["ymin"], "max": RANGES["ymax"], "log": True},
    },
)


@pytest.mark.parametrize(("query", "asked"), [SCATTER, DENSITY], ids=["scatter", "density"])
def test_reopen_live_brings_back_every_setting(
    operator: Operator, query: str, asked: dict[str, Any]
) -> None:
    from playwright.sync_api import expect

    _open_wide(operator)
    key = _show_tool(operator, CORRELATION, query)
    _shows(operator, key, _collected)
    if asked.get("drawingsHidden"):
        expect(_tool_page(operator, key).locator("[data-annotation-kind]")).to_have_count(2)
        _hide_drawings(operator, key, on=True)
    entry = _log(operator, key)
    record = _tool_record(operator, entry)
    assert _lacks(_settings(record), asked) == []
    logged = datetime.fromisoformat(record["capturedAt"])

    key = _open(operator, entry, "live")
    for reloaded in (False, True):
        if reloaded:
            _reload(operator, key)
        view = _shows(
            operator,
            key,
            lambda view: (
                _collected(view)
                and all(_span(c)[1] > logged for c in view["curves"] if c["data"] is not None)
            ),
        )
        assert (view["mode"], _origins(view)) == ("live", [])
        assert _settings(view) == _settings(record)
        assert [c["data"] is None for c in view["curves"]] == [
            c["data"] is None for c in record["curves"]
        ]
        expect(_bar(operator)).to_have_count(0)
        mark = _tool_page(operator, key).get_by_test_id("correlation-record-mark")
        expect(mark).to_have_count(0)
        if asked.get("view") == "density":
            _draws_density(operator, key)
            continue
        drawings = _tool_page(operator, key).locator("[data-annotation-kind]")
        expect(drawings).to_have_count(0)
        # The lines and marks can be told from the drawings only once these are shown too.
        _hide_drawings(operator, key, on=False)
        expect(drawings).to_have_count(2)
        _draws(operator, key)
        _hide_drawings(operator, key, on=True)
        expect(drawings).to_have_count(0)
        _wait(lambda: "'dhide': '0'" in _query_of(operator, key), "CANOPY does not keep the switch")


def test_the_agent_adds_live_points_to_a_logged_plot(operator: Operator) -> None:
    _open_wide(operator)
    _paused_plot(operator)
    read = _call(operator, RECORD_TOOL)
    assert read["available"] is True, read
    assert read["header"]["tool"]["id"] == CORRELATION
    text, picture = _captured(operator, read)
    paths = [read["capture"][name] for name in ("record_path", "image_path")]
    draft = _draft_by_agent(
        operator, subject="Correctors and septum", details="A minute of each", file_paths=paths
    )
    ariel = _draft_holds(operator, draft, 1)
    assert _files(operator, draft, ".json") == [text]
    assert _files(operator, draft, ".png") == [picture]
    entry = _send(operator, ariel)
    record = _tool_record(operator, entry)
    assert record == json.loads(text)
    assert [c["channel"] for c in record["curves"]] == [Y, OTHER_Y]

    operator.page.set_viewport_size(WINDOW_BESIDE)
    _show_panel(operator)
    opening = {"tool": CORRELATION, "record": f"1-{entry}", "show": "recorded"}
    opened, state = _command(operator, "open_tool", **opening)
    assert opened["status"] == "applied", opened
    key = opened["key"]
    assert state["instances"][key]["record"] == {"source": f"1-{entry}", "show": "recorded"}
    view = _shows(operator, key, _collected)
    assert (view["mode"], _live(view)) == ("recorded", [])
    _keeps(view, record)

    # The tab's query is its whole state, so the agent adds to it and sends it back.
    reported = _tab(operator, key)["query"]
    assert f"&y={quote(Y, safe='')}" not in reported
    result, _ = _command(operator, "set_query", key=key, query=f"{reported}&y={Y}")
    assert result["status"] == "applied", result
    assert result["previous_query"] == reported
    for reloaded in (False, True):
        if reloaded:
            _reload(operator, key)
        view = _shows(operator, key, _compares)
        _is_present(_live(view)[0])
        _keeps(view, record)
        _draws(operator, key)
        assert _tab(operator, key)["record"] == {"source": f"1-{entry}", "show": "recorded"}
        read = _call(operator, RECORD_TOOL)
        assert (read["header"]["mode"], read["header"]["curveCount"]) == ("recorded", 3)


def test_a_screen_and_a_view_of_each_tool_go_into_one_entry(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_wide(operator)
    waveform = _show_tool(operator, WAVEFORM, f"pv={SEPTUM_TRACE}")
    _drawn(operator, waveform)
    trace = _show_tool(operator, TRACE, f"pv={X}&range=-10m")
    _shows(operator, trace, lambda view: any(c["data"] for c in view["curves"]))
    tabs = [_plot(operator), trace, waveform]
    draft = None
    for n, key in enumerate(tabs, start=1):
        _turn_to(operator, key)
        made = _log_view(operator, ADD) if draft else _log_view(operator)
        assert draft in (None, made)
        draft = made
        _draft_holds(operator, draft, n)
    mounted = _show(operator, SECOND)
    assert _open_log_menu(operator, SECOND) == draft
    assert _press(operator, ADD) == draft
    ariel = _draft_holds(operator, draft, 4)
    entry = _send(operator, ariel)

    *tools, screen = _cards(ariel, 4)
    channels = [[Y, OTHER_Y], [X], [SEPTUM_TRACE]]
    titles = ["Correlation", "Data Browser", "Waveform"]
    for n, (card, title, named) in enumerate(zip(tools, titles, channels, strict=True), start=1):
        record = _tool_record(operator, entry, n)
        assert record["tool"]["id"] == [CORRELATION, TRACE, WAVEFORM][n - 1]
        assert [c["channel"] for c in record["curves"]] == named
        expect(card.locator("[data-record-title]")).to_have_text(title)
        expect(card.locator("[data-signal-name]")).to_have_text(named)
        # The buttons of both ways to open the view, once the terminal said that it can.
        expect(card.locator("[data-record-action]")).to_have_count(2, timeout=30_000)
    _same_screen(json.loads(_record_text(operator, entry, 4)), mounted)
    expect(screen.locator("[data-record-title]")).to_have_text(mounted["screen"]["title"])


def test_a_record_of_the_first_release_opens(operator: Operator) -> None:
    stored = _landing_a()
    captured = _curve(stored, SEPTUM_TRACE)
    _open_window(operator)
    entry = _entry_with(operator, LANDING_A)
    _open_view(operator, entry, "recorded")
    ((name, drawn),) = _exported(operator).items()
    assert name == f"Δ {_shown_name(captured)}"
    _same(drawn, _points(stored, captured))
    _live_drawn(operator, _open_view(operator, entry, "live"))


# Last, because it leaves the septum's setpoint changed.
@pytest.mark.usefixtures("simulated_again", "septum_screen")
def test_a_change_of_the_control_target(operator: Operator) -> None:
    from playwright.sync_api import expect

    _prepare(operator)
    _open_writable(operator)
    operator.page.set_viewport_size(WINDOW)
    # The two targets run one simulator; the setpoint tells their septa apart.
    _set_septum(operator, SEPTUM_SCREEN, LOW)
    settings = ("n=20", "lookback=1m", "readout=1")
    logged = _show_tool(operator, CORRELATION, _query(*settings, xmin=0.9 * LOW, xmax=3.1 * LOW))

    def reads(level: Callable[[float], bool]) -> Callable[[dict[str, Any]], bool]:
        """Whether every live point of a view has *level* as its X."""
        return lambda view: (
            _collected(view)
            and all(level(x) for curve in _live(view) for x, _ in _rows(view, curve))
        )

    low, high = reads(lambda x: x < 1.5 * LOW), reads(lambda x: x > 2 * LOW)
    _shows(operator, logged, low)
    entry = _log(operator, logged)
    record = _tool_record(operator, entry)
    assert low(record)
    mixed = _open(operator, entry, "recorded")
    _shows(operator, mixed, _collected)
    _add_from_screen(operator, mixed)
    _shows(operator, mixed, lambda view: _compares(view) and low(view))
    _document(operator, mixed).evaluate("() => { window.before = true; }")

    _change_target(operator, OTHER)
    assert not _document(operator, mixed).evaluate("() => window.before === true")
    _turn_to(operator, mixed)
    view = _shows(operator, mixed, lambda view: _compares(view) and high(view))
    _keeps(view, record)
    _wait(
        lambda: _missing(operator, mixed, _drawing(operator, mixed)) == [],
        f"the tab {mixed} does not draw the points of both targets",
    )

    both = _log(operator, mixed)
    second = _tool_record(operator, both)
    assert high(second)
    assert second["target"]["label"] == OTHER_NAME
    assert second["target"]["binding"].startswith(f"{OTHER}@")
    _keeps(second, record)
    assert _origins(second) == [_origin_in(record, entry)] * 2
    card = _entry_card(operator, both)
    expect(card.locator("[data-record-target]")).to_have_text(f"{SIMULATED_NAME}, {OTHER_NAME}")
