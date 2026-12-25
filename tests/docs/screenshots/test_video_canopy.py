"""The CANOPY video: its story, the widgets it clicks and the answers it accepts.

No browser and no stack: the pages are fakes, and the widgets are read off the
demo's own screen files.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from docs.screenshots import capture, video_canopy, video_landing
from docs.screenshots.video_beats import Beat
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
    order = ["overview", "drill", "menu", "menu-close", "prompt-1", "live", "pulse"]
    order += ["prompt-2", "residual", "result"]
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


# --- what the viewer shows ----------------------------------------------------

_PULSE = f"pv={video_canopy.PULSE}"


@pytest.mark.parametrize(
    ("query", "shown"),
    [
        (f"{_PULSE}&persist=10", True),
        (_PULSE.replace(":", "%3A"), True),
        (f"pv={video_canopy.SEPTUM}", False),
        (f"ref={video_canopy.PULSE}", False),
        ("", False),
    ],
)
def test_the_viewer_is_known_by_the_channel_it_plots(query, shown) -> None:
    assert video_canopy.shows_pulse(f"/trace/waveform.html?{query}") is shown


@pytest.mark.parametrize(
    ("query", "subtracted"),
    [
        (f"{_PULSE}&roll=30&delta=1", True),
        (f"{_PULSE}&roll=30", False),  # the mean is drawn over the curve, not taken out
        (f"{_PULSE}&ref=A&delta=1", False),  # another curve is taken out
        (_PULSE, False),
    ],
)
def test_only_a_subtracted_rolling_mean_counts(query, subtracted) -> None:
    assert video_canopy.subtracts_mean(f"/trace/waveform.html?{query}") is subtracted


# --- the agent's answers ------------------------------------------------------


class _Page:
    """The Screens tile with the sector's screen and a viewer that redraws its curve."""

    def __init__(self, query: str, *, top=600, screen=True, pictures=("one", "two"), tile=False):
        self.pictures = list(pictures)
        viewer = SimpleNamespace(url=f"/trace/waveform.html?{query}", evaluate=self._read)
        self.viewer = SimpleNamespace(
            is_visible=lambda: True,
            bounding_box=lambda: {"x": 0, "y": top, "width": 900, "height": 400},
            content_frame=lambda: viewer,
        )
        self.screen = SimpleNamespace(
            is_visible=lambda: screen,
            bounding_box=lambda: {"x": 0, "y": 100, "width": 900, "height": 900},
        )
        self.tiles = [SimpleNamespace(is_visible=lambda: True)] if tile else []

    def _read(self, _js: str) -> dict:
        drawn = self.pictures.pop(0) if len(self.pictures) > 1 else self.pictures[0]
        return {"connected": True, "message": None, "drawn": drawn}

    def query_selector(self, selector: str):
        if selector == video_canopy.SECTOR_SCREEN:
            return self.screen
        assert selector == video_landing.SCREENS_FRAME
        return SimpleNamespace(content_frame=lambda: self)

    def query_selector_all(self, selector: str):
        return [self.viewer] if selector == video_canopy.VIEWER else self.tiles


@pytest.fixture
def ask(monkeypatch):
    """Run the check of one waiting beat on a page; *made* lists the artifacts there are."""
    checks = {}
    monkeypatch.setattr(
        video_canopy.video_take, "poll", lambda _page, check, _ms: any(check() for _ in range(5))
    )

    def run(step: str, page: _Page, *, turn: str = "ended", made=()) -> bool:
        monkeypatch.setattr(capture, "fetch_artifacts", lambda _port, _secret: list(made))
        take = SimpleNamespace(
            page=page,
            turn=lambda: turn,
            tail=lambda: "the last lines",
            ctx=SimpleNamespace(
                before_ids={"old"}, stack=SimpleNamespace(artifact_port=1, operator_secret="s")
            ),
        )
        return checks[step](take)

    checks["live"] = video_canopy._answered(
        "live", lambda address: not video_canopy.subtracts_mean(address), "the live waveform"
    )
    checks["residual"] = video_canopy._answered(
        "residual", video_canopy.subtracts_mean, "the waveform without its rolling mean"
    )
    return run


_LEFT = f"{_PULSE}&roll=30&delta=1"
_PLOT = {"id": "new", "artifact_type": "plot_html"}


def test_the_wait_goes_on_while_the_agent_works(ask) -> None:
    assert ask("live", _Page(_PULSE), turn="running", made=[_PLOT]) is False


@pytest.mark.parametrize(("step", "query"), [("live", _PULSE), ("residual", _LEFT)])
def test_a_curve_redrawn_below_the_screen_passes(ask, step, query) -> None:
    others = [{"id": "old", "artifact_type": "plot_html"}, {"id": "n", "artifact_type": "text"}]
    assert ask(step, _Page(query), made=others) is True


@pytest.mark.parametrize(
    ("page", "why"),
    [
        (_Page(_PULSE), "not on view"),
        (_Page(f"{_PULSE}&roll=30"), "not on view"),
        (_Page(_LEFT, screen=False), "not on view"),
        (_Page(_LEFT, top=50), "not on view"),
        (_Page(_LEFT, pictures=("one",)), "does not update"),
        (_Page(_LEFT, tile=True), "artifact's tile"),
    ],
    ids=["whole pulse", "mean only drawn", "screen covered", "above screen", "still", "tile open"],
)
def test_anything_else_fails_the_take(ask, page, why) -> None:
    with pytest.raises(ProbeFailed, match=why):
        ask("residual", page)


@pytest.mark.parametrize("step", ["live", "residual"])
def test_a_plot_in_place_of_the_viewer_fails(ask, step) -> None:
    with pytest.raises(ProbeFailed, match="made a plot"):
        ask(step, _Page(_LEFT if step == "residual" else _PULSE), made=[_PLOT])
