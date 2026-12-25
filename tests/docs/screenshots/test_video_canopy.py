"""The CANOPY video: its story, the widgets it clicks and the plots it accepts.

No browser and no stack: the pages are fakes, and the widgets are read off the
demo's own screen files.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from docs.screenshots import capture, video_canopy, video_landing, video_probes
from docs.screenshots.video_beats import Beat
from docs.screenshots.video_check_plot import longest_curve
from docs.screenshots.video_layout import Layout
from docs.screenshots.video_probes import ProbeFailed
from docs.screenshots.videos import validate_videos, video_named

import osprey

VIDEO = video_named("canopy")
_SCREENS = Path(osprey.__file__).parent / "templates/apps/demo/web/canopy/library/screens"


def _nodes(screen: str) -> list[dict]:
    """Every node of a demo screen file, nested ones included."""
    found: list[dict] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            if "props" in node:
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.loads((_SCREENS / f"{screen}.screen.json").read_text(encoding="utf-8")))
    return found


# --- the story ----------------------------------------------------------------


def test_the_video_opens_on_the_overview_in_the_chat() -> None:
    validate_videos([VIDEO])
    assert VIDEO.layout == Layout(surface="chat", active="canopy", tiles=("canopy",))
    assert VIDEO.before_record is video_canopy.overview_alone


def test_the_beats_tell_the_story_in_order() -> None:
    beats = [b.name for b in VIDEO.storyboard if isinstance(b, Beat)]
    order = ["overview", "drill", "menu", "menu-close", "prompt-1", "live", "room"]
    order += ["prompt-2", "residual", "open-plot", "result"]
    assert [beats.index(name) for name in order] == sorted(beats.index(name) for name in order)
    assert beats[-1] == VIDEO.poster_step


def test_only_the_agents_work_is_sped_up() -> None:
    assert [b.name for b in VIDEO.storyboard if b.fast_forward] == ["live", "residual"]


def test_the_prompts_name_no_channel() -> None:
    for text in (video_canopy.PROMPT_PULSE, video_canopy.PROMPT_RESIDUAL):
        assert not re.search(r"\w:\w", text)


def test_the_first_prompt_asks_for_a_live_waveform() -> None:
    assert "live" in video_canopy.PROMPT_PULSE


# --- the widgets the pointer goes to ------------------------------------------


def test_the_injection_area_opens_the_sector_the_video_waits_for() -> None:
    node_id = re.search(r'data-node-id="([^"]+)"', video_canopy.INJECTION).group(1)
    (node,) = [n for n in _nodes("facility/overview") if n["id"] == node_id]
    (action,) = node["props"]["actions"]
    assert action["type"] == "open_display"
    opened = (_SCREENS / "facility" / action["file"]).resolve()
    assert (
        opened
        == (_SCREENS / f"{video_canopy.SECTOR.removeprefix('library/')}.screen.json").resolve()
    )


def test_the_sector_shows_the_septum_current_once() -> None:
    nodes = _nodes("storage-ring/sectors/sector-01")
    assert [n["props"].get("pv") for n in nodes].count(video_canopy.SEPTUM) == 1


# --- the plots ----------------------------------------------------------------


def _html(y: object, title: str = "Septum pulse", template: str = "") -> str:
    data = json.dumps([{"type": "scatter", "y": y}])
    layout = json.dumps({"title": {"text": title}, "template": {"x": template}})
    return f'<script>Plotly.newPlot("id", {data}, {layout}, {{}})</script>'


def _typed(count: int) -> dict:
    return {"dtype": "f8", "bdata": base64.b64encode(bytes(8 * count)).decode()}


@pytest.mark.parametrize(
    ("html", "points"),
    [
        (_html([0.0] * 500), 500),
        (_html(_typed(500)), 500),
        (_html([]), 0),
        ("<p>no figure</p>", 0),
    ],
)
def test_longest_curve_counts_lists_and_typed_arrays(html, points) -> None:
    assert longest_curve(html) == points


def test_a_waveform_plot_is_told_from_a_short_one() -> None:
    assert video_canopy.is_waveform(_html(_typed(500)))
    assert not video_canopy.is_waveform(_html([1, 2, 3]))


def test_a_residual_plot_says_what_was_taken_out() -> None:
    assert video_canopy.is_residual(_html([0.0] * 500, "Pulse minus its rolling mean"))
    assert not video_canopy.is_residual(_html([0.0] * 500, "Septum pulse"))
    assert not video_canopy.is_residual(_html([0.0] * 500, "Septum pulse", template="rolling"))


def _take(turn: str = "ended", before: tuple[str, ...] = ()) -> SimpleNamespace:
    return SimpleNamespace(
        turn=lambda: turn,
        tail=lambda: "the last lines",
        memo={},
        ctx=SimpleNamespace(
            before_ids=set(before), stack=SimpleNamespace(artifact_port=1, operator_secret="s")
        ),
    )


@pytest.fixture
def plots(monkeypatch) -> list[str]:
    """The ids of the plots the fake artifact server lists, oldest first."""
    ids: list[str] = []
    monkeypatch.setattr(
        capture,
        "fetch_artifacts",
        lambda _port, _secret: [
            {
                "id": plot,
                "filename": "p.html",
                "timestamp": str(at),
                "artifact_type": "plot_html",
                "tool_source": "create_interactive_plot",
            }
            for at, plot in enumerate(ids)
        ],
    )

    class Page:
        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def read(self) -> bytes:
            return _html([0.0] * 500, "Residual").encode()

    monkeypatch.setattr(video_canopy.urllib.request, "urlopen", lambda *_a, **_k: Page())
    return ids


def test_the_wait_goes_on_while_the_agent_works(plots) -> None:
    plots.append("a")
    take = _take(turn="running")
    assert video_canopy._plotted(take) is False
    assert video_canopy._live(take) is False
    assert take.memo == {}


def test_the_plot_is_the_newest_one_made_in_the_take(plots) -> None:
    plots += ["old", "a", "b"]
    take = _take(before=("old",))
    assert video_canopy._plotted(take) is True
    assert take.memo["plot"] == "b"


def test_a_turn_that_leaves_no_plot_fails_the_take(plots) -> None:
    plots.append("old")
    with pytest.raises(ProbeFailed, match="without the plot"):
        video_canopy._plotted(_take(before=("old",)))


# --- the live waveform --------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "shown"),
    [
        (f"pv={video_canopy.PULSE}&persist=10", True),
        (f"pv={video_canopy.PULSE.replace(':', '%3A')}", True),
        (f"pv={video_canopy.SEPTUM}", False),
        (f"ref={video_canopy.PULSE}", False),
        ("", False),
    ],
)
def test_the_viewer_is_known_by_the_channel_it_plots(query, shown) -> None:
    assert video_canopy.shows_pulse(f"/panel/canopy/trace/waveform.html?{query}") is shown


@pytest.fixture
def viewer(monkeypatch):
    """A viewer that shows the given pictures in turn, the screen in view or not."""

    def run(*pictures: str | None, screen: bool = True) -> SimpleNamespace:
        shown = list(pictures)
        monkeypatch.setattr(
            video_canopy, "_drawn", lambda _page: shown.pop(0) if len(shown) > 1 else shown[0]
        )
        monkeypatch.setattr(video_canopy, "REDRAW_BUDGET_MS", 1)
        sector = SimpleNamespace(first=SimpleNamespace(is_visible=lambda: screen))
        monkeypatch.setattr(
            video_canopy, "_screens", lambda _page: SimpleNamespace(locator=lambda _s: sector)
        )
        monkeypatch.setattr(
            video_canopy.video_take,
            "poll",
            lambda _page, check, _ms: any(check() for _ in range(5)),
        )
        take = _take()
        take.page = None
        return take

    return run


@pytest.mark.usefixtures("plots")
def test_a_waveform_that_is_redrawn_below_the_screen_passes(viewer) -> None:
    assert video_canopy._live(viewer(None, "one", "one", "two")) is True


@pytest.mark.usefixtures("plots")
@pytest.mark.parametrize(
    ("pictures", "screen", "why"),
    [
        (("one",), True, "does not update"),
        ((None,), True, "does not show"),
        (("one", "two"), False, "covers the screen"),
    ],
)
def test_a_waveform_that_is_not_live_beside_the_screen_fails(viewer, pictures, screen, why) -> None:
    with pytest.raises(ProbeFailed, match=why):
        video_canopy._live(viewer(*pictures, screen=screen))


def test_a_static_plot_in_place_of_the_waveform_fails(plots, viewer) -> None:
    plots.append("a")
    with pytest.raises(ProbeFailed, match="static plot"):
        video_canopy._live(viewer("one", "two"))


# --- the tiles ----------------------------------------------------------------


class _Dock:
    """A page with the Screens tile and the tiles named in *shown*; it logs the pointer."""

    def __init__(self, shown=()) -> None:
        self.shown = set(shown)
        self.log: list = []
        self.mouse = SimpleNamespace(
            down=lambda: self.log.append("down"), up=self._drop, move=lambda *_a, **_k: None
        )

    def _drop(self) -> None:
        self.log.append("up")
        self.shown.add("artifact:b")

    def query_selector(self, selector):
        panel = re.search(r'data-panel-id="([^"]+)"', selector).group(1)
        if panel not in self.shown:
            return None
        return SimpleNamespace(is_visible=lambda: True, content_frame=lambda: panel)

    def locator(self, selector):
        screens = selector == video_landing.SCREENS_FRAME
        box = {"x": 240, "y": 40, "width": 1000, "height": 1000} if screens else None
        row = {"x": 10, "y": 200, "width": 200, "height": 24}
        return SimpleNamespace(
            first=SimpleNamespace(bounding_box=lambda: box or row, is_visible=lambda: True)
        )

    def wait_for_timeout(self, _ms) -> None:
        return None


@pytest.fixture
def dock(monkeypatch):
    """Open *plots* on a fake dock; returns the opener."""
    moves: list = []
    monkeypatch.setattr(video_canopy, "_require_live", lambda _take, _step: None)
    monkeypatch.setattr(video_probes, "card_shown", lambda _page, _plot: True)
    monkeypatch.setattr(video_probes, "preview_rendered", lambda _panel, _plot: True)
    monkeypatch.setattr(
        video_canopy.video_overlay, "move_cursor", lambda _p, x, y, steps=20: moves.append((x, y))
    )

    def run(page, action):
        take = SimpleNamespace(
            page=page, memo={"plot": "b"}, click=lambda _row: page.log.append("click")
        )
        action(take)
        return moves

    return run


def test_the_plot_is_dragged_onto_the_lower_half_of_the_screens_tile(dock) -> None:
    page = _Dock()
    moves = dock(page, video_canopy._open_under)
    assert page.log == ["down", "up"]
    assert (740, pytest.approx(820)) in moves


def test_a_tile_the_agent_already_opened_is_used(dock) -> None:
    page = _Dock(shown=("artifacts",))
    dock(page, video_canopy._open_under)
    assert page.log == ["click"]
