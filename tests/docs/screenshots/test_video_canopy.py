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
from docs.screenshots import (
    capture,
    video_canopy,
    video_chat,
    video_check_approval,
    video_landing,
    video_probes,
)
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
    order += ["prompt-3", "ask", "approve", "draft", "submit", "save", "entry", "logged"]
    assert [beats.index(name) for name in order] == sorted(beats.index(name) for name in order)
    assert beats[-1] == VIDEO.poster_step


def test_only_the_agents_work_is_sped_up() -> None:
    sped_up = [b.name for b in VIDEO.storyboard if b.fast_forward]
    assert sped_up == ["live", "residual", "ask", "draft"]


def test_only_the_wait_for_the_saved_entry_is_left_out() -> None:
    # The click on Submit, the wait for the entry and the logbook's note on it.
    assert [b.name for b in VIDEO.storyboard if b.cut] == ["save"]
    save = next(b for b in VIDEO.storyboard if b.name == "save")
    assert save.run is video_canopy._save


def test_the_session_names_a_placeholder_operator() -> None:
    assert VIDEO.init_sets == (f"config.deployment.host_identity={video_canopy.OPERATOR}",)


def test_the_second_prompt_names_the_window() -> None:
    assert f"{video_canopy.ROLL_S} s" in video_canopy.PROMPT_RESIDUAL


def test_the_video_is_cut_to_a_length_inside_its_window() -> None:
    low, high = VIDEO.window_s
    assert low < VIDEO.target_s < high


def test_the_prompts_name_no_channel() -> None:
    for text in (video_canopy.PROMPT_PULSE, video_canopy.PROMPT_RESIDUAL, video_canopy.PROMPT_LOG):
        assert not re.search(r"\w:\w", text)


def test_the_logbook_prompt_names_no_tool() -> None:
    said = video_canopy.PROMPT_LOG.lower()
    for word in (video_canopy.APPROVED_TOOL, "entry", "draft", "record", "screenshot", "tool"):
        assert word not in said


def test_the_waits_before_the_logbook_refuse_any_approval() -> None:
    assert video_canopy.REFUSE[0][0] == video_canopy.PENDING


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
        (f"{_PULSE}&roll=10&delta=1", False),  # another window than the one asked for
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


# --- the logbook entry --------------------------------------------------------

_TOOL_RECORDS = Path(__file__).parents[2] / "services/ariel_search/fixtures/tool-records"


def _view(**changes) -> dict:
    """The record of the view the video logs, with *changes* to its one curve."""
    curve = {
        "role": "curve",
        "channel": video_canopy.PULSE,
        "subtracted": True,
        "reference": {"kind": "rolling", "seconds": 30},
    }
    return {"kind": "tool", "tool": {"id": "waveform"}, "curves": [{**curve, **changes}]}


def test_the_view_on_screen_is_accepted() -> None:
    assert video_canopy.view_problem(_view()) is None
    # A trail of earlier shots is drawn with the curve and is no curve of its own.
    trailed = _view()
    trailed["curves"].append({**trailed["curves"][0], "role": "trail"})
    assert video_canopy.view_problem(trailed) is None


@pytest.mark.parametrize(
    ("record", "why"),
    [
        ({"kind": "screen", "widgets": []}, "not the record of a tool"),
        ({**_view(), "tool": {"id": "trace"}}, "'trace'"),
        (_view(channel=video_canopy.SEPTUM), "not of"),
        ({**_view(), "curves": []}, "not of"),
        ({**_view(), "curves": [*_view()["curves"], *_view(channel="A:B")["curves"]]}, "alone"),
        (_view(subtracted=False), "rolling mean"),
        (_view(reference={"kind": "snapshot"}), "rolling mean"),
        (_view(reference=None), "rolling mean"),
        ("text", "not the record of a tool"),
    ],
    ids=["screen", "tool", "channel", "empty", "two", "whole", "snapshot", "plain", "text"],
)
def test_any_other_record_is_named(record, why) -> None:
    assert why in video_canopy.view_problem(record)


def test_a_record_of_another_view_of_the_tool_is_refused() -> None:
    # The schema's own example of a Waveform record: valid, and of other channels.
    example = json.loads((_TOOL_RECORDS / "waveform.json").read_text(encoding="utf-8"))
    assert "not of" in video_canopy.view_problem(example)


@pytest.mark.parametrize(
    ("paths", "why"),
    [
        (["/c/1/record.json", "/c/1/view.png"], None),
        (["/c/1/view.png"], "not one picture and one record"),
        (["/c/1/record.json"], "not one picture and one record"),
        (["/c/1/record.json", "/c/1/view.png", "/c/2/plot.png"], "not one picture and one record"),
        ([], "no files"),
        (None, "no files"),
    ],
    ids=["view", "picture only", "record only", "second picture", "empty", "none"],
)
def test_a_draft_is_one_picture_and_one_record(paths, why) -> None:
    problem = video_canopy.files_problem(paths)
    assert problem is None if why is None else why in problem


def _ask(tool: str, call: str = "toolu_1") -> dict:
    return {"status": "ask", "tool": f"mcp__ariel__{tool}", "tool_use_id": call}


class _Chat:
    """The page of a take: the chat's cards, by what is on screen."""

    def __init__(self, *, pending: bool = False, allow: bool = False) -> None:
        self.pending, self.allow = pending, allow

    def evaluate(self, _js: str, argument: list) -> bool:
        selector, _text = argument
        if selector == video_canopy.PENDING:
            return self.pending
        assert selector == video_chat.ALLOW
        return self.allow

    def wait_for_timeout(self, _ms: int) -> None:
        pass


@pytest.fixture
def logging(monkeypatch, tmp_path):
    """A take after the logbook prompt: *records* is what the hooks logged since."""
    monkeypatch.setattr(
        video_canopy.video_take, "poll", lambda _page, check, _ms: any(check() for _ in range(3))
    )

    scrolled: list = []
    monkeypatch.setattr(video_chat, "scroll_to_end", scrolled.append)

    def take(records, *, page=None, turn="running", given=None, drafts=()):
        transcript = tmp_path / "session.jsonl"
        block = {"type": "tool_use", "id": "toolu_1", "input": given or {}}
        transcript.write_text(json.dumps({"message": {"content": [block]}}) + "\n")
        monkeypatch.setattr(video_canopy, "_drafts", lambda _take, _step: list(drafts))
        return SimpleNamespace(
            page=page or _Chat(),
            hook_log=lambda _since: list(records),
            memo={"log-mark": video_check_approval.log_mark()},
            transcript=transcript,
            turn=lambda: turn,
            tail=lambda: "the last lines",
            watch=lambda _step, _dialogs: lambda: None,
            scrolled=scrolled,
        )

    return take


_VIEW_FILES = {"file_paths": ["/captures/7/record.json", "/captures/7/view.png"]}


def test_the_one_approval_of_the_draft_is_awaited(logging) -> None:
    take = logging([_ask("entry_create")], page=_Chat(pending=True, allow=True), given=_VIEW_FILES)
    video_canopy._asked(take)


@pytest.mark.parametrize(
    ("records", "why"),
    [
        ([_ask("entry_create"), _ask("channel_write", "toolu_2")], "channel_write"),
        ([_ask("channel_write")], "channel_write"),
        ([_ask("entry_create"), _ask("entry_create", "toolu_2")], "2 drafts"),
        ([{"status": "ask"}], "without a tool name"),
    ],
    ids=["a second tool", "another tool", "a second draft", "unnamed"],
)
@pytest.mark.parametrize("beat", ["_asked", "_drafted"])
def test_any_other_approval_fails_the_take(logging, beat, records, why) -> None:
    take = logging(records, page=_Chat(allow=True), given=_VIEW_FILES)
    with pytest.raises(ProbeFailed, match=why):
        getattr(video_canopy, beat)(take)


def test_a_card_the_hooks_did_not_log_fails_the_take(logging) -> None:
    with pytest.raises(ProbeFailed, match="something else"):
        video_canopy._asked(logging([], page=_Chat(pending=True)))


def test_a_turn_that_ends_without_asking_fails_the_take(logging) -> None:
    with pytest.raises(ProbeFailed, match="without asking"):
        video_canopy._asked(logging([], turn="ended"))


@pytest.mark.parametrize(
    "given",
    [{"file_paths": ["/captures/7/view.png"]}, {"artifact_ids": ["plot-1"]}, {}],
    ids=["picture only", "an artifact", "text only"],
)
def test_a_draft_without_the_views_files_is_not_allowed(logging, given) -> None:
    take = logging([_ask("entry_create")], page=_Chat(pending=True, allow=True), given=given)
    with pytest.raises(ProbeFailed, match="not the view's"):
        video_canopy._asked(take)


def test_a_card_after_the_approval_fails_the_take(logging) -> None:
    class Later(_Chat):
        """The allowed card leaves, then another one comes."""

        def __init__(self) -> None:
            super().__init__()
            self.looks = 0

        def evaluate(self, _js: str, _argument: list) -> bool:
            self.looks += 1
            return self.looks > 1

    with pytest.raises(ProbeFailed, match="something more"):
        video_canopy._drafted(logging([_ask("entry_create")], page=Later()))


def test_the_chat_is_kept_on_its_newest_line_while_the_draft_is_written(
    logging, monkeypatch
) -> None:
    # The chat's log goes back to its top when the Logbook tile opens.
    monkeypatch.setattr(video_probes, "open_draft", lambda _page: {})
    take = logging([_ask("entry_create")], turn="ended")
    with pytest.raises(ProbeFailed, match="without a draft"):
        video_canopy._drafted(take)
    assert take.scrolled == [take.page]


def test_a_turn_that_ends_without_a_draft_fails_the_take(logging, monkeypatch) -> None:
    monkeypatch.setattr(video_probes, "open_draft", lambda _page: {})
    with pytest.raises(ProbeFailed, match="without a draft"):
        video_canopy._drafted(logging([_ask("entry_create")], turn="ended"))


class _Logbook:
    """A take whose logbook answers from *answers*, by API path."""

    def __init__(self, answers: dict) -> None:
        self.answers = answers
        self.memo = {"entry": "entry-1"}
        self.page = SimpleNamespace(wait_for_timeout=lambda _ms: None)


def _serve(monkeypatch) -> None:
    """Let the logbook of a :class:`_Logbook` take answer, and polls give up at once."""

    def serve(take, _step, path):
        answer = take.answers[path]
        return answer if isinstance(answer, bytes) else json.dumps(answer).encode()

    monkeypatch.setattr(video_canopy, "_logbook", serve)
    monkeypatch.setattr(
        video_canopy.video_take, "poll", lambda _page, check, _ms: any(check() for _ in range(3))
    )


@pytest.fixture
def logbook(monkeypatch) -> None:
    _serve(monkeypatch)


def _draft(record=None, files=("view.png", "record.json")) -> dict:
    return {
        "drafts": {"drafts": [{"draft_id": "d1"}]},
        "drafts/d1": {"attachment_paths": [f"/drafts/d1/{name}" for name in files]},
        "drafts/d1/attachments/record.json": _view() if record is None else record,
    }


@pytest.mark.usefixtures("logbook")
def test_the_draft_with_the_views_picture_and_record_passes() -> None:
    video_canopy._require_draft(_Logbook(_draft()), "draft")


@pytest.mark.parametrize(
    ("answers", "why"),
    [
        ({**_draft(), "drafts": {"drafts": []}}, "0 drafts"),
        ({**_draft(), "drafts": {"drafts": [{"draft_id": "d1"}, {"draft_id": "d2"}]}}, "2 drafts"),
        (_draft(files=("record.json",)), "not one picture and one record"),
        (_draft(record=_view(subtracted=False)), "rolling mean"),
        (_draft(record=_view(channel=video_canopy.SEPTUM)), "not of"),
        (_draft(record=b"not json"), "not JSON"),
    ],
    ids=["none", "two", "no picture", "whole pulse", "another channel", "garbled"],
)
@pytest.mark.usefixtures("logbook")
def test_any_other_draft_fails_the_take(answers, why) -> None:
    with pytest.raises(ProbeFailed, match=why):
        video_canopy._require_draft(_Logbook(answers), "draft")


_CARD = {"actions": ["reopen", "show"], "signals": [video_canopy.PULSE]}


@pytest.fixture
def entry(monkeypatch):
    """Run the entry beat on what the Logbook panel shows and the logbook serves."""
    _serve(monkeypatch)

    def run(*, cards=(_CARD,), selected="entry-1", record=None, drafts=(), on_screen=True) -> None:
        shown = {"selected": selected, "cards": list(cards)}
        monkeypatch.setattr(video_probes, "logged_views", lambda _page: shown)
        monkeypatch.setattr(video_probes, "reveal_in_logbook", lambda _page, _sel: on_screen)
        monkeypatch.setattr(video_probes, "logbook_toast", lambda _page: False)
        answers = {
            "drafts": {"drafts": list(drafts)},
            "entries/entry-1/screen-records/1": _view() if record is None else record,
        }
        video_canopy._entry(_Logbook(answers))

    return run


def test_the_entry_with_the_logged_view_passes(entry) -> None:
    entry()


@pytest.mark.parametrize(
    ("shown", "why"),
    [
        ({"cards": ()}, "does not show entry"),
        ({"cards": (_CARD, _CARD)}, "does not show entry"),
        ({"selected": "entry-0"}, "does not show entry"),
        ({"cards": ({**_CARD, "actions": ["reopen"]},)}, "does not show entry"),
        ({"cards": ({**_CARD, "actions": ["reopen", "show", "restore"]},)}, "does not show entry"),
        ({"cards": ({**_CARD, "signals": [video_canopy.SEPTUM]},)}, "the card lists"),
        ({"record": _view(subtracted=False)}, "rolling mean"),
        ({"drafts": ({"draft_id": "d1"},)}, "a draft is left"),
        ({"on_screen": False}, "does not come into view"),
    ],
    ids=[
        "no card",
        "two cards",
        "another entry",
        "live only",
        "a screen's card",
        "another signal",
        "another record",
        "draft left",
        "off screen",
    ],
)
def test_any_other_entry_fails_the_take(entry, shown, why) -> None:
    with pytest.raises(ProbeFailed, match=why):
        entry(**shown)
