"""The Data Browser in the logbook, on a deployed demo stack.

A tab with two plots and a formula curve is logged; the draft and the entry's card
name the period, the signals and their counts, and a search for the channel a formula
is computed from finds the entry. "Show recorded" draws both plots as they were. A
live curve added to the plot in front, in the tool or from a screen's channel menu, is
laid over the recorded period, returns after a reload and reads the new control target
after a change of it.
The comparison is logged with the origin of each recorded curve. "Reopen live" brings
back every setting: a fixed range on the same period, a relative one on the present.
The formula curve covers the whole period of its plot, whatever was asked for before.

The agent logs the tab, opens the entry and adds a live curve to its second plot. A
record of the first release with tool records still opens.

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
from itertools import pairwise
from typing import Any
from urllib.parse import parse_qsl, quote

import pytest

from tests.e2e.browser.conftest import RECORD_TOOL, Operator
from tests.e2e.browser.test_screen_log import (
    CANOPY_FRAME,
    _draft_holds,
    _filtered,
    _open_window,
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
from tests.e2e.browser.test_tool_log import SEPTUM as SEPTUM_TRACE
from tests.e2e.browser.test_tool_log import (
    _cards,
    _curve,
    _line,
    _log_view,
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
    _choose,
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

pytestmark = [
    pytest.mark.browser,
    pytest.mark.slow,
    pytest.mark.model_free,
    pytest.mark.harness_benchmark,
]

TRACE = "trace"
#: The channel the formula is computed from, about 500 mA.
BEAM = "SR:DIAG:DCCT:01:CURRENT:RB"
#: The formula, whose curve is that of the beam upside down and never crosses it.
MIRROR, MIRRORED = "1001 - {a}", "Beam upside down"
#: The channel of the second plot. It follows its setpoint, 3000 A at start.
SEPTUM = "SR:MAG:SEPTUM:01:CURRENT:RB"
#: A screen of the demo that shows that channel.
SEPTUM_SHOWN = "library/injector/bts/bts"
FIRST_PLOT, SECOND_PLOT = 0, 1

#: The logged period, in minutes before now. The stack's archive has it from its start.
FROM_MIN, TO_MIN = 90, 30
RELATIVE = timedelta(minutes=10)
#: Fewer than the archive has points in that hour, so that the counts differ.
BINS = 100

#: The size of the operator's window that gives two plots beside each other room.
WINDOW = {"width": 2200, "height": 1100}


# --------------------------------------------------------------------------- #
# The operator at a Data Browser view
# --------------------------------------------------------------------------- #


def _json(value: Any) -> str:
    return quote(json.dumps(value, separators=(",", ":")))


def _look(**more: Any) -> dict[str, Any]:
    return {"lineType": "direct", "showExtensionLine": False, **more}


def _plot(title: str, low: float, high: float, *traces: dict[str, Any]) -> dict[str, Any]:
    axis = {"min": low, "max": high, "autoScale": False}
    return {"v": 1, "title": title, "axes": [axis], "traces": list(traces)}


def _query(first_range: dict[str, str], second_range: dict[str, str]) -> str:
    """The query of two plots over their ranges, with a formula curve on the first.

    The septum's curve states no colour: it gets the one that a curve added to an empty
    plot would get, so a live curve beside the recorded one has to take another.
    """
    first = _plot("Beam", 498, 502, _look(color="#b00020"))
    second = _plot("Septum", 2999, 3001, _look(optimizedDataBins=BINS))
    formula = {"plot": FIRST_PLOT, "expression": MIRROR, "inputs": {"a": BEAM}}
    others = {
        "v": 1,
        "plots": [{**second_range, "pvs": [SEPTUM], "plot": second}],
        "formulas": [{**formula, "displayName": MIRRORED, **_look(color="#007a3d")}],
    }
    times = "&".join(f"{key}={value}" for key, value in first_range.items())
    return f"pv={BEAM}&{times}&plot={_json(first)}&plots={_json(others)}"


def _fixed(from_min: int = FROM_MIN) -> tuple[dict[str, str], dict[str, str]]:
    """The ranges of the two plots: a quarter of an hour of the past, and the hour it begins."""
    start = datetime.now(UTC).replace(second=0, microsecond=0) - timedelta(minutes=from_min)
    ends = (start + timedelta(minutes=minutes) for minutes in (15, FROM_MIN - TO_MIN))
    first, second = (
        {"range": "custom", "from": f"{start:%FT%TZ}", "to": f"{end:%FT%TZ}"} for end in ends
    )
    return first, second


def _open_wide(operator: Operator) -> None:
    _open_window(operator)
    operator.page.set_viewport_size(WINDOW)


def _two_plots(operator: Operator, first: dict[str, str], second: dict[str, str]) -> str:
    """Open the view of :func:`_query` as a grid with plot 2 in front; return the tab's key."""
    key = _show_tool(operator, TRACE, _query(first, second))
    _shows(operator, key, _complete)
    _choose(operator, "Plots as grid")
    _plot_at(operator, key, SECOND_PLOT).click(position={"x": 5, "y": 5})
    _shows(operator, key, lambda view: _arranged(view) and _complete(view))
    return key


def _plot_at(operator: Operator, key: str, n: int) -> Any:
    return _tool_page(operator, key).locator("[data-plot-id]").nth(n)


def _arranged(view: dict[str, Any]) -> bool:
    settings = view["tool"]["settings"]
    return (settings["view"], settings["active"]) == ("grid", SECOND_PLOT)


#: Asks the tool in the tab ``key`` for its view, as the viewer does to log it: its part
#: of the record, or ``{error}`` with the reason why there is none.
_CAPTURE_JS = """
(key) => new Promise((resolve) => {
  const tool = document.querySelector(`iframe[data-tab-key="${key}"]`)?.contentWindow;
  if (!tool) return resolve({error: 'no such tab'});
  const id = `test-${Math.random()}`;
  const answered = (event) => {
    if (event.source !== tool || event.data?.id !== id) return;
    removeEventListener('message', answered);
    resolve(event.data.part ?? {error: event.data.error});
  };
  addEventListener('message', answered);
  setTimeout(() => { removeEventListener('message', answered); resolve({error: 'no answer'}); }, 5000);
  tool.postMessage(
    {type: 'canopy:tool-capture', version: 1, id, maxBytes: 1000000}, location.origin);
})
"""


def _shows(operator: Operator, key: str, right: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    """Wait until the tool in the tab *key* shows a view that is *right*; return the view.

    A view has the fields of a record that the tool fills in.
    """
    view: dict[str, Any] = {}

    def shown() -> bool:
        nonlocal view
        view = operator.canopy.evaluate(_CAPTURE_JS, key)
        return "error" not in view and right(view)

    try:
        _wait(shown, "")
    except AssertionError:
        curves = [(c["label"], c["plot"], c["time"]) for c in view.get("curves", [])]
        raise AssertionError(f"the tab {key} shows {view.get('error', curves)}") from None
    return view


def _complete(view: dict[str, Any]) -> bool:
    """Whether every curve of *view* has its data, a channel's with what the archive has."""
    return bool(view["curves"]) and all(
        curve["data"] is not None and (curve["channel"] is None or curve["archivedUntil"])
        for curve in view["curves"]
    )


def _log(operator: Operator, key: str) -> str:
    """Log the view in the tab *key* into an entry of its own; return the entry's id."""
    _turn_to(operator, key)
    return _send(operator, _draft_holds(operator, _log_view(operator), 1))


def _open(operator: Operator, entry: str, show: str) -> str:
    """Open the logged view of *entry* with the card's button; return the key of its new tab."""
    before = _tabs(operator)
    button = f'[data-record-action="{ACTIONS[show]}"]'
    _entry_card(operator, entry).locator(button).click(timeout=60_000)
    # The reader navigates the panel, which may give it a new document.
    _find_canopy(operator)
    _wait(lambda: len(_tabs(operator) - before) == 1, f"{show} opened no tab of its own")
    (key,) = _tabs(operator) - before
    _shows(operator, key, _complete)
    return key


def _reload(operator: Operator, key: str) -> None:
    """Reload the operator's window; the tab *key*, which is in front, must come back so."""
    from playwright.sync_api import expect

    from tests.interfaces._browser import wait_for_page_ready

    operator.page.reload(wait_until="domcontentloaded")
    wait_for_page_ready(operator.page)
    tab = operator.page.frame_locator(CANOPY_FRAME).locator(f'iframe[data-tab-key="{key}"]')
    expect(tab).to_be_visible(timeout=60_000)
    _find_canopy(operator)


def _add_live(operator: Operator, key: str) -> None:
    """Add the septum's live curve to the plot in front, in the tool itself."""
    field = _tool_page(operator, key).locator(".wb-outline-add input").first
    field.fill(SEPTUM)
    field.press("Enter")


def _add_from_screen(operator: Operator, key: str) -> None:
    """Add the septum's live curve to the plot in front, with a screen's channel menu."""
    _show(operator, SEPTUM_SHOWN)
    widget = operator.canopy.locator(f'[data-pv~="{SEPTUM}"]:visible').first
    widget.click(button="right")
    menu = operator.canopy.get_by_test_id("canopy-pv-menu")
    menu.get_by_role("menuitem", name="Add to history plot").click()
    _turn_to(operator, key)


def _query_of(operator: Operator, key: str) -> str:
    """The query CANOPY keeps for the tab *key*, decoded."""
    kept = operator.canopy.evaluate(
        "(key) => Object.entries(sessionStorage)"
        ".filter(([name]) => name.startsWith('canopy-viewer:tabs:'))"
        ".map(([, state]) => JSON.parse(state).instances[key]?.query ?? '').join('&')",
        key,
    )
    return str(dict(parse_qsl(kept)))


# --------------------------------------------------------------------------- #
# Views and records
# --------------------------------------------------------------------------- #


def _live(view: dict[str, Any]) -> list[dict[str, Any]]:
    return [curve for curve in view["curves"] if curve["recorded"] is None]


def _compares(view: dict[str, Any]) -> bool:
    """Whether *view* has a live curve with data beside its recorded ones."""
    return len(_live(view)) == 1 and _live(view)[0]["data"] is not None


def _rgb(color: str) -> list[int]:
    """The red, green and blue of *color*, ``#rrggbb`` or ``rgb(r, g, b)``."""
    if re.fullmatch("#[0-9a-fA-F]{6}", color):
        return list(bytes.fromhex(color[1:]))
    parts = re.fullmatch(r"rgb\((\d+), (\d+), (\d+)\)", color)
    assert parts, color
    return [int(part) for part in parts.groups()]


def _told_apart(view: dict[str, Any]) -> None:
    """Assert that the live curve of *view* has another colour than the recorded ones."""
    (live,) = _live(view)
    for curve in view["curves"]:
        if curve["recorded"] is not None:
            pairs = zip(_rgb(live["look"]["color"]), _rgb(curve["look"]["color"]), strict=True)
            # More than _INK_JS allows, which can then tell the two as well.
            assert max(abs(a - b) for a, b in pairs) > 2 * NEAR, curve["label"]


def _facts(view: dict[str, Any]) -> list[dict[str, Any]]:
    """The curves of *view* that a record brought along, or else all, with their data.

    Without what a curve gets by being recorded: its origin, and a name with its time.
    """
    curves = [c for c in view["curves"] if c["recorded"] is not None] or view["curves"]
    own = ("id", "label", "recorded")
    return [
        {name: value for name, value in curve.items() if name not in own}
        | {"data": {use: view["columns"][column] for use, column in curve["data"].items()}}
        for curve in curves
    ]


def _origins(view: dict[str, Any]) -> list[dict[str, Any]]:
    return [curve["recorded"] for curve in view["curves"] if curve["recorded"] is not None]


def _origin_in(record: dict[str, Any], entry: str) -> dict[str, Any]:
    """The origin of the curves that were measured in *record*, the first of *entry*."""
    kept = {name: record[name] for name in ("target", "valueSource", "capturedAt")}
    return {"source": f"1-{entry}", **kept}


def _by_origin(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The curves of *record* as if none was recorded, those that were first."""
    recorded = [curve for curve in record["curves"] if curve["recorded"] is not None]
    return [curve | {"recorded": None} for curve in [*recorded, *_live(record)]]


def _latest(view: dict[str, Any], curve: dict[str, Any]) -> float:
    """The last value of *curve*."""
    return [y for y in view["columns"][curve["data"]["y"]] if y is not None][-1]


def _ends(period: dict[str, str]) -> tuple[datetime, datetime]:
    first, last = (datetime.fromisoformat(period[end]) for end in ("from", "to"))
    return first, last


def _span(curve: dict[str, Any]) -> tuple[datetime, datetime]:
    return _ends(curve["time"])


#: How far apart samples may be in ms, about three times the demo's step.
_NEAR_MS = 30_000


def _times(view: dict[str, Any], curve: dict[str, Any], start: float, end: float) -> list[float]:
    """When *curve* has values from *start* to *end*, in ms. A record also has points next to its period."""
    t, y = (view["columns"][curve["data"][use]] for use in ("t", "y"))
    return [at for at, value in zip(t, y, strict=True) if value is not None and start <= at <= end]


def _covers_its_period(view: dict[str, Any], *, whole: bool = False) -> None:
    """Assert that the formula curve of *view* is there wherever its input's is, and nowhere else.

    The input's curve can have a hole: the demo's archive begins to record a few minutes
    after the last sample it was filled with. *whole* also asserts that there is none, as in
    every period before that.
    """
    beam = _curve(view, BEAM)
    (mirror,) = (curve for curve in view["curves"] if curve["expression"] == MIRROR)
    start, end = (at.timestamp() * 1000 for at in _span(beam))
    formula, samples = (_times(view, curve, start, end) for curve in (mirror, beam))
    assert formula and samples
    for have, want in ((formula, samples), (samples, formula)):
        far = [t for t in want if min(abs(t - at) for at in have) >= _NEAR_MS]
        assert not far, [f"{datetime.fromtimestamp(t / 1000, UTC):%FT%TZ}" for t in far]
    if whole:
        apart = max(b - a for a, b in pairwise([start, *samples, end]))
        assert apart < _NEAR_MS, f"a hole of {apart / 1000:.0f} s in the input's curve"


def _laid_over(curve: dict[str, Any], end: str) -> None:
    """Assert that the live *curve* ends at the present and is drawn at *end*, that of its plot."""
    _, last = _span(curve)
    now = datetime.now(UTC)
    assert abs(now - last) < timedelta(minutes=2)
    drawn = last + timedelta(seconds=curve["shift"])
    assert abs(drawn - datetime.fromisoformat(end)) < timedelta(minutes=2)
    assert abs(curve["shift"]) > timedelta(minutes=TO_MIN - 1).total_seconds()


def _reads_other(view: dict[str, Any]) -> None:
    """Assert that the live curve of *view*, on plot 2, has values of the other target only."""
    (live,) = _live(view)
    assert (live["channel"], live["plot"]) == (SEPTUM, SECOND_PLOT)
    # The demo archives the simulated target only, and shows no other one's past.
    assert live["archivedUntil"] is None
    assert min(y for y in view["columns"][live["data"]["y"]] if y is not None) > 2 * LOW


def _settings(view: dict[str, Any]) -> dict[str, Any]:
    """The settings of *view* without the time they were taken and the ids of its curves."""
    settings = json.loads(json.dumps(view["tool"]["settings"]))
    del settings["workspace"]["savedAt"]
    for plot in settings["workspace"]["plots"]:
        channels = {trace.pop("id"): trace["pvName"] for trace in plot["traces"]}
        for trace in plot["traces"]:
            inputs = trace.get("bindings", {})
            trace["bindings"] = {name: channels[curve] for name, curve in inputs.items()}
    return settings


def _lacks(have: Any, want: Any, at: str = "settings") -> list[str]:
    """Where *have* differs from *want*; it may state more."""
    if isinstance(want, dict) and isinstance(have, dict):
        return [x for k, v in want.items() for x in _lacks(have.get(k), v, f"{at}.{k}")]
    if isinstance(want, list) and isinstance(have, list) and len(want) == len(have):
        pairs = enumerate(zip(have, want, strict=True))
        return [x for k, (h, w) in pairs for x in _lacks(h, w, f"{at}[{k}]")]
    return [] if have == want else [f"{at}: {have!r}, not {want!r}"]


#: How far a colour value of the ink may be from the curve's, of 255.
NEAR = 40
#: How many of the points ``[x, y]``, in parts of the plot's grid from its top left
#: corner, have ink of one of the ``colors`` within 3 px.
_INK_JS = """
(plot, {points, colors, near}) => {
  const layer = plot.querySelector('svg[data-annotation-layer]');
  if (!layer) return 0;  // The chart is not drawn yet.
  const grid = layer.getBoundingClientRect();
  const canvas = plot.querySelector('canvas');
  const box = canvas.getBoundingClientRect();
  const scale = canvas.width / box.width;
  const {data, width} = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height);
  const reach = Math.ceil(3 * scale);
  return points.filter(([x, y]) => {
    const [px, py] = [
      Math.round((grid.left - box.left + x * grid.width) * scale),
      Math.round((grid.top - box.top + y * grid.height) * scale),
    ];
    for (let dx = -reach; dx <= reach; dx++) {
      for (let dy = -reach; dy <= reach; dy++) {
        const at = 4 * ((py + dy) * width + px + dx);
        const has = (color) => color.every((v, k) => Math.abs(data[at + k] - v) < near);
        if (colors.some(has)) return true;
      }
    }
    return false;
  }).length;
}
"""


def _draws(operator: Operator, key: str, record: dict[str, Any] | None = None) -> None:
    """Wait until the charts in the tab *key* have ink where *record* has its points.

    Without a record, where the view has them that the tool shows at the time: a live
    curve moves on. The live curve is drawn on top and may hide parts of a recorded one.
    """
    for curve in record["curves"] if record else []:
        assert len(_on_plot(record, curve)) > BINS / 2, curve["label"]
    missing: list[str] = []

    def inked(view: dict[str, Any], curve: dict[str, Any]) -> bool:
        points = _on_plot(view, curve)
        above = [c for c in _live(view) if c["plot"] == curve["plot"] and curve["recorded"]]

        def seen(*curves: dict[str, Any]) -> int:
            colors = [_rgb(c["look"]["color"]) for c in curves]
            asked = {"points": points, "colors": colors, "near": NEAR}
            return _plot_at(operator, key, curve["plot"]).evaluate(_INK_JS, asked)

        # A live curve has more points than its plot is wide, and the chart leaves some out.
        whole = 0.9 if curve in _live(view) and _origins(view) else 1
        return seen(curve, *above) >= whole * len(points) and seen(curve) > len(points) / 4

    def drawn() -> bool:
        view = record or _shows(operator, key, _complete)
        missing[:] = [curve["label"] for curve in view["curves"] if not inked(view, curve)]
        return not missing

    try:
        _wait(drawn, "")
    except AssertionError as late:
        raise AssertionError(f"the tab {key} does not draw {missing}") from late


def _on_plot(view: dict[str, Any], curve: dict[str, Any]) -> list[list[float]]:
    """The points of *curve* in its plot, in parts of the plot's grid from its top left corner."""
    settings, n = view["tool"]["settings"], curve["plot"]
    start, end = (at.timestamp() for at in _ends(settings["plotViews"][n]["window"]))
    axis = settings["workspace"]["plots"][n]["axes"][0]
    low, high = axis["min"], axis["max"]
    t, y = (view["columns"][curve["data"][use]] for use in ("t", "y"))
    points = [
        [(at / 1000 + curve["shift"] - start) / (end - start), (high - value) / (high - low)]
        for at, value in zip(t, y, strict=True)
        if value is not None
    ]
    return [[x, y] for x, y in points if 0 < x < 1 and 0 < y < 1]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_a_view_of_two_plots_is_logged(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_wide(operator)
    ranges = _fixed()
    key = _two_plots(operator, *ranges)
    draft = _log_view(operator)
    ariel = _draft_holds(operator, draft, 1)
    picture = ariel.locator("#file-preview .card img")
    assert picture.evaluate("(img) => img.decode().then(() => img.naturalWidth)") > 0
    subject, details = _text_of(ariel)
    entry = _send(operator, ariel)
    record = _tool_record(operator, entry)

    beam, mirror, septum = record["curves"]
    assert (record["tool"]["id"], record["mode"]) == (TRACE, "paused")
    assert [c["plot"] for c in (beam, mirror, septum)] == [FIRST_PLOT, FIRST_PLOT, SECOND_PLOT]
    assert (mirror["expression"], mirror["inputs"]) == (MIRROR, {"a": BEAM})
    roles = {(channel["name"], channel["role"]) for channel in record["channels"]}
    assert roles == {(BEAM, "curve"), (BEAM, "input"), (SEPTUM, "curve")}
    assert [_span(beam), _span(septum)] == [_ends(plot) for plot in ranges]
    _covers_its_period(record)
    counts = septum["counts"]
    assert counts["source"] > counts["drawn"] >= counts["kept"] > BINS / 2

    start, end = (_stated(operator.stack, at) for at in (ranges[1]["from"], ranges[1]["to"]))
    assert subject == f"Data Browser: {BEAM}, {MIRRORED}, {SEPTUM}"
    assert _line(details, "Tool") == "Data Browser"
    assert _line(details, "Control target") == SIMULATED_NAME
    # The date and the zone are said once when both ends share them.
    day, clock, zone = end.split(" ", 2)
    short = f"{start.removesuffix(f' {zone}')} to {clock} {zone}"
    assert _line(details, "Data") == (short if start.startswith(day) else f"{start} to {end}")
    assert [line for line in details if line.startswith("Signal")] == [
        f"Signal: {BEAM}",
        f"Signal: {MIRRORED} (formula of {BEAM})",
        f"Signal: {SEPTUM}, {counts['source']} points at the source, {counts['drawn']} drawn,"
        f" {counts['kept']} kept in the record",
    ]
    assert "Plots: 2, in a grid" in _line(details, "Settings")

    (card,) = _cards(ariel, 1)
    expect(card.locator("[data-record-title]")).to_have_text("Data Browser")
    expect(card.locator("[data-record-target]")).to_have_text(SIMULATED_NAME)
    first, last = (_card_time(operator, ranges[1][end]) for end in ("from", "to"))
    shown = re.compile(f"^{re.escape(first)} to .*{re.escape(last.rpartition(', ')[2])}$")
    expect(card.locator("[data-record-data]")).to_have_text(shown)
    rows = card.locator("[data-record-signals] tbody tr")
    expect(rows).to_have_count(3)
    for row, curve in zip(rows.all(), record["curves"], strict=True):
        expect(row.locator("[data-signal-name]")).to_have_text(curve["label"])
        source = curve["counts"]["source"]
        assert row.locator("td").all_inner_texts()[2:] == [
            "unknown" if source is None else str(source),
            str(curve["counts"]["drawn"]),
            str(curve["counts"]["kept"]),
        ]
    # The formula's input is a curve of the plot as well. That an input alone is found is
    # tested in tests/services/ariel_search/integration/test_screen_record_search.py.
    for channel in (BEAM, SEPTUM):
        assert entry in _filtered(operator, channel)
        assert entry in _searched(operator, channel)

    _turn_to(operator, key)
    _draws(operator, key, record)


def test_a_formula_covers_every_period_it_is_asked_for(operator: Operator) -> None:
    """A later period, then an earlier one that ends before the first begins."""
    for from_min in (FROM_MIN - 20, FROM_MIN):
        _open_wide(operator)
        ranges = _fixed(from_min)
        key = _two_plots(operator, *ranges)
        view = _shows(operator, key, _complete)
        assert _span(_curve(view, BEAM)) == _ends(ranges[0])
        _covers_its_period(view, whole=True)
        _draws(operator, key, view)
        # Two open windows would take all connections a browser has to one host.
        operator.page.close()


def test_show_recorded_draws_both_plots(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_wide(operator)
    entry = _log(operator, _two_plots(operator, *_fixed()))
    record = _tool_record(operator, entry)

    key = _open(operator, entry, "recorded")
    for reloaded in (False, True):
        if reloaded:
            _reload(operator, key)
        view = _shows(operator, key, lambda view: _arranged(view) and _complete(view))
        assert view["mode"] == "recorded"
        assert _live(view) == []
        assert _facts(view) == _facts(record)
        assert _origins(view) == [_origin_in(record, entry)] * 3
        expect(_tool_page(operator, key).locator("[data-plot-id]")).to_have_count(2)
        _draws(operator, key, record)
        said = f"This view shows data recorded on {SIMULATED_NAME},"
        expect(_bar(operator)).to_contain_text(said)
        mark = _tool_page(operator, key).get_by_test_id("trace-record-mark")
        expect(mark).to_have_text(re.compile("^Recorded data: "))


def test_a_screens_channel_menu_adds_a_live_curve_to_the_plot_in_front(
    operator: Operator,
) -> None:
    _open_wide(operator)
    ranges = _fixed()
    entry = _log(operator, _two_plots(operator, *ranges))
    record = _tool_record(operator, entry)
    key = _open(operator, entry, "recorded")
    _shows(operator, key, _arranged)
    _add_from_screen(operator, key)
    _wait(lambda: SEPTUM in _query_of(operator, key), "CANOPY does not keep the live curve")
    for reloaded in (False, True):
        if reloaded:
            _reload(operator, key)
        view = _shows(operator, key, lambda view: _compares(view) and _complete(view))
        (live,) = _live(view)
        assert (live["channel"], live["plot"]) == (SEPTUM, SECOND_PLOT)
        assert len(_on_plot(view, live)) > BINS / 2
        _told_apart(view)
        _laid_over(live, ranges[1]["to"])
        assert _arranged(view)
        assert _facts(view) == _facts(record)
        _draws(operator, key)


def test_a_comparison_is_logged_with_the_origin_of_its_curves(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_wide(operator)
    ranges = _fixed()
    entry = _log(operator, _two_plots(operator, *ranges))
    record = _tool_record(operator, entry)
    key = _open(operator, entry, "recorded")
    _shows(operator, key, _arranged)
    _add_live(operator, key)
    before = _shows(operator, key, lambda view: _compares(view) and _complete(view))
    (live,) = _live(before)
    assert (live["channel"], live["plot"]) == (SEPTUM, SECOND_PLOT)
    assert len(_on_plot(before, live)) > BINS / 2
    _told_apart(before)
    _draws(operator, key)
    _wait(lambda: SEPTUM in _query_of(operator, key), "CANOPY does not keep the live curve")
    _reload(operator, key)
    view = _shows(operator, key, lambda view: _compares(view) and _complete(view))
    (live,) = _live(view)
    assert (live["channel"], live["plot"]) == (SEPTUM, SECOND_PLOT)
    assert len(_on_plot(view, live)) > BINS / 2
    _told_apart(view)
    _laid_over(live, ranges[1]["to"])
    assert _facts(view) == _facts(record)
    _draws(operator, key)

    again = _log(operator, key)
    second = _tool_record(operator, again)
    assert second["mode"] == "recorded"
    (live,) = _live(second)
    _laid_over(live, ranges[1]["to"])
    assert _facts(second) == _facts(record)
    assert _origins(second) == [_origin_in(record, entry)] * 3
    rows = _entry_card(operator, again).locator("[data-record-signals] tbody tr")
    expect(rows).to_have_count(4)
    origin = f"From record 1 of entry {entry}, control target {SIMULATED_NAME}, live values"
    for row, curve in zip(rows.all(), second["curves"], strict=True):
        named = row.get_by_text(origin, exact=True)
        expect(named).to_have_count(0 if curve["recorded"] is None else 1)
        at = _card_time(operator, curve["time"]["from"])
        expect(row.locator("td").nth(1)).to_have_text(re.compile(f"^{re.escape(at)} to "))

    # Opened once more, the curves of both entries are recorded, each from its own.
    twice = _shows(operator, _open(operator, again, "recorded"), _complete)
    assert _live(twice) == []
    assert _facts(twice) == _facts(second | {"curves": _by_origin(second)})
    assert _origins(twice) == [*_origins(second), _origin_in(second, again)]


def test_reopen_live_shows_the_same_period_of_a_fixed_range(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_wide(operator)
    ranges = _fixed()
    entry = _log(operator, _two_plots(operator, *ranges))
    record = _tool_record(operator, entry)

    key = _open(operator, entry, "live")
    for reloaded in (False, True):
        if reloaded:
            _reload(operator, key)
        view = _shows(operator, key, lambda view: _arranged(view) and _complete(view))
        assert view["mode"] == record["mode"]
        assert _origins(view) == []
        assert _lacks(_settings(view), _settings(record)) == []
        for now, then in zip(_facts(view), _facts(record), strict=True):
            assert now["time"] == then["time"]
            until = _ends(ranges[then["plot"]])[1].timestamp() * 1000
            read = [
                [(t, y) for t, y in zip(c["data"]["t"], c["data"]["y"], strict=True) if t < until]
                for c in (now, then)
            ]
            assert read[0] == read[1]
        _draws(operator, key, record)
        expect(_bar(operator)).to_have_count(0)


def test_reopen_live_shows_the_present_of_a_relative_range(operator: Operator) -> None:
    _open_wide(operator)
    minutes = int(RELATIVE.total_seconds() // 60)
    relative = {"range": f"-{minutes}m"}
    entry = _log(operator, _two_plots(operator, relative, relative))
    record = _tool_record(operator, entry)
    assert record["mode"] == "live"
    logged = datetime.fromisoformat(record["capturedAt"])

    key = _open(operator, entry, "live")
    # The view has data that was taken after the logging.
    view = _shows(
        operator,
        key,
        lambda view: _complete(view) and all(_span(curve)[1] > logged for curve in view["curves"]),
    )
    assert view["mode"] == "live"
    assert _arranged(view)
    assert _origins(view) == []
    wanted, shown = _settings(record), _settings(view)
    for settings in (wanted, shown):
        for plot in settings["plotViews"]:
            start, end = _ends(plot["window"])
            assert end - start == RELATIVE
            plot["end"] = plot.pop("window")["to"]
    ends = [
        [datetime.fromisoformat(plot.pop("end")) for plot in settings["plotViews"]]
        for settings in (wanted, shown)
    ]
    assert min(ends[1]) > max(ends[0])
    assert _lacks(shown, wanted) == []
    _covers_its_period(record)
    _covers_its_period(view)
    _draws(operator, key)


def test_the_agent_compares_a_logged_view(operator: Operator) -> None:
    _open_wide(operator)
    ranges = _fixed()
    _two_plots(operator, *ranges)
    read = _call(operator, RECORD_TOOL)
    assert read["available"] is True, read
    assert read["header"]["tool"]["id"] == TRACE
    text, picture = _captured(operator, read)
    paths = [read["capture"][name] for name in ("record_path", "image_path")]
    draft = _draft_by_agent(
        operator, subject="Beam and septum", details="An hour of both", file_paths=paths
    )
    ariel = _draft_holds(operator, draft, 1)
    assert _files(operator, draft, ".json") == [text]
    assert _files(operator, draft, ".png") == [picture]
    entry = _send(operator, ariel)
    record = _tool_record(operator, entry)
    assert record == json.loads(text)
    axes = [plot["xAxis"] for plot in record["tool"]["settings"]["workspace"]["plots"]]
    assert [axis["timeRange"] for axis in axes] == ["custom", "custom"]
    fixed = [_ends({"from": axis["timeFrom"], "to": axis["timeTo"]}) for axis in axes]
    assert fixed == [_ends(plot) for plot in ranges]

    _show_panel(operator)
    opening = {"tool": TRACE, "record": f"1-{entry}", "show": "recorded"}
    opened, state = _command(operator, "open_tool", **opening)
    assert opened["status"] == "applied", opened
    key = opened["key"]
    assert state["instances"][key]["record"] == {"source": f"1-{entry}", "show": "recorded"}
    view = _shows(operator, key, _complete)
    assert (view["mode"], _live(view)) == ("recorded", [])
    assert _facts(view) == _facts(record)

    # The tab's query is its whole state, so the agent changes it and sends it back.
    reported = _tab(operator, key)["query"]
    settings = reported.split("&")
    ((at, others),) = [
        (n, dict(parse_qsl(setting))["plots"])
        for n, setting in enumerate(settings)
        if setting.startswith("plots=")
    ]
    plots = json.loads(others)
    assert plots["plots"][0]["pvs"] == []
    plots["plots"][0]["pvs"] = [SEPTUM]
    settings[at] = f"plots={_json(plots)}"
    result, _ = _command(operator, "set_query", key=key, query="&".join(settings))
    assert result["status"] == "applied", result
    assert result["previous_query"] == reported

    for reloaded in (False, True):
        if reloaded:
            _reload(operator, key)
        view = _shows(operator, key, lambda view: _compares(view) and _complete(view))
        (live,) = _live(view)
        assert (live["channel"], live["plot"]) == (SEPTUM, SECOND_PLOT)
        _told_apart(view)
        _laid_over(live, ranges[1]["to"])
        assert _facts(view) == _facts(record)
        tab = _tab(operator, key)
        assert tab["record"] == {"source": f"1-{entry}", "show": "recorded"}
        read = _call(operator, RECORD_TOOL)
        assert (read["header"]["mode"], read["header"]["curveCount"]) == ("recorded", 4)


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

    _open_writable(operator)
    operator.page.set_viewport_size(WINDOW)
    # The two targets run one simulator; the setpoint tells their septa apart.
    _set_septum(operator, SEPTUM_SCREEN, LOW)
    logged = _two_plots(operator, *_fixed())
    # The viewer opens one tab of a record, so the two tabs need a record each.
    entry, other = (_log(operator, logged) for _ in range(2))
    record = _tool_record(operator, entry)
    mixed = _open(operator, entry, "recorded")
    _shows(operator, mixed, _arranged)
    _add_from_screen(operator, mixed)

    def reads(level: Callable[[float], bool]) -> Callable[[dict[str, Any]], bool]:
        """Whether a view's live curve has *level* as its last value."""
        return lambda view: _compares(view) and level(_latest(view, _live(view)[0]))

    view = _shows(operator, mixed, reads(lambda value: value < 1.5 * LOW))
    assert _live(view)[0]["plot"] == SECOND_PLOT
    _told_apart(view)
    _wait(lambda: SEPTUM in _query_of(operator, mixed), "CANOPY does not keep the live curve")
    recorded = _open(operator, other, "recorded")
    for key in (recorded, mixed):
        _document(operator, key).evaluate("() => { window.before = true; }")

    _change_target(operator, OTHER)
    kept = {
        key: _document(operator, key).evaluate("() => window.before === true")
        for key in (recorded, mixed)
    }
    assert kept == {recorded: True, mixed: False}
    _turn_to(operator, recorded)
    view = _shows(operator, recorded, _complete)
    assert (view["mode"], _live(view)) == ("recorded", [])
    assert _facts(view) == _facts(_tool_record(operator, other))
    assert _document(operator, recorded).evaluate("() => window.before === true")
    _turn_to(operator, mixed)
    view = _shows(operator, mixed, reads(lambda value: value > 2 * LOW))
    _reads_other(view)
    _told_apart(view)
    assert _facts(view) == _facts(record)

    both = _log(operator, mixed)
    second = _tool_record(operator, both)
    # Logging took seconds, in which an answer of the archive would have come.
    _reads_other(second)
    assert second["target"]["label"] == OTHER_NAME
    assert second["target"]["binding"].startswith(f"{OTHER}@")
    assert _origins(second) == [_origin_in(record, entry)] * 3
    card = _entry_card(operator, both)
    expect(card.locator("[data-record-target]")).to_have_text(f"{SIMULATED_NAME}, {OTHER_NAME}")
