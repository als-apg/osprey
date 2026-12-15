"""Unit tests for the docs-video registry and recording every registered video.

CI-safe: the browser, the tutorial stack, the recorder and the encoder are faked.
"""

from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from docs.screenshots import __main__ as cli
from docs.screenshots import capture, video_manifest, video_take
from docs.screenshots.__main__ import main
from docs.screenshots.video_beats import hold
from docs.screenshots.video_layout import Layout
from docs.screenshots.video_timeline import Timeline
from docs.screenshots.videos import VIDEOS, validate_videos, video_named

from tests.docs.screenshots.video_fixture import SECOND

DOCS_SOURCE = Path(cli.__file__).resolve().parents[1] / "source"
LANDING = video_named("landing")

# --- the registry -------------------------------------------------------------


def test_the_registry_validates() -> None:
    validate_videos()


def test_names_and_stems_are_unique() -> None:
    assert len({v.name for v in VIDEOS}) == len(VIDEOS)
    assert len({v.stem for v in VIDEOS}) == len(VIDEOS)


def test_video_named_finds_a_video_and_names_the_known_ones_otherwise() -> None:
    videos = (LANDING, SECOND)
    assert video_named("second", videos) is SECOND
    with pytest.raises(KeyError, match="landing, second"):
        video_named("nope", videos)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"themes": ()}, "themes"),
        ({"themes": ("dark", "sepia")}, "themes"),
        ({"storyboard": ()}, "empty storyboard"),
        ({"poster_step": "nope"}, "poster_step"),
        ({"init_sets": ("x.enabled",)}, "KEY=VALUE"),
        ({"layout": None}, "has no layout"),
        ({"layout": Layout(surface="tui", active="okf", tiles=())}, "layout surface"),
        ({"layout": Layout(surface="terminal", active="okf", tiles=())}, "layout surface"),
        ({"layout": Layout(surface="chat", active="", tiles=())}, "no active sidebar entry"),
    ],
)
def test_validate_videos_rejects_a_malformed_entry(change, message) -> None:
    with pytest.raises(ValueError, match=message):
        validate_videos([dataclasses.replace(SECOND, **change)])


def test_validate_videos_rejects_a_poster_step_that_is_only_a_plain_callable() -> None:
    video = dataclasses.replace(SECOND, storyboard=(lambda take: None,), poster_step="x")
    with pytest.raises(ValueError, match="poster_step"):
        validate_videos([video])
    validate_videos([dataclasses.replace(video, storyboard=(hold("x", None, 1),))])


def test_validate_videos_rejects_a_duplicate_name() -> None:
    with pytest.raises(ValueError, match="duplicate video name"):
        validate_videos([LANDING, dataclasses.replace(SECOND, name="landing")])


def test_validate_videos_rejects_a_duplicate_stem() -> None:
    with pytest.raises(ValueError, match="duplicate video stem"):
        validate_videos([LANDING, dataclasses.replace(SECOND, stem=LANDING.stem)])


@pytest.mark.parametrize(
    ("stem", "page"),
    [(v.stem, page) for v in VIDEOS for page in v.pages],
)
def test_every_page_a_video_names_embeds_it(stem, page) -> None:
    path = DOCS_SOURCE / page
    assert path.is_file(), path
    assert f"_static/demo/{stem}-light.mp4" in path.read_text(encoding="utf-8")


# --- the committed manifest ---------------------------------------------------


def test_the_committed_manifest_names_only_registered_videos_with_their_stems() -> None:
    manifest = video_manifest.load()
    assert set(manifest["videos"]) <= {v.name for v in VIDEOS}
    for video in VIDEOS:
        entry = manifest["videos"].get(video.name)
        if entry is None:
            continue  # pending: not recorded yet
        assert set(entry["themes"]) <= set(video.themes)
        for theme, take in entry["themes"].items():
            assert video_manifest.missing_fields(take) == []
            assert take["mp4"]["name"] == f"{video.stem}-{theme}.mp4"
            assert take["poster"]["name"] == f"{video.stem}-{theme}-poster.jpg"


def test_the_landing_entry_names_a_release_and_both_complete_themes() -> None:
    landing = video_manifest.video(video_manifest.load(), "landing")
    assert landing["release"].startswith("docs-media-v")
    assert set(landing["themes"]) == {"dark", "light"}
    for take in landing["themes"].values():
        assert video_manifest.missing_fields(take) == []


def test_the_committed_manifest_round_trips_byte_for_byte(tmp_path) -> None:
    committed = video_manifest.MANIFEST_PATH.read_bytes()
    copy = tmp_path / "manifest.json"
    video_manifest.save(video_manifest.load(), copy)
    assert copy.read_bytes() == committed
    assert video_manifest.load(copy) == video_manifest.load()


# --- recording every video ----------------------------------------------------


@pytest.fixture
def recorder(monkeypatch, tmp_path):
    """Fake the browser, the stack, the recorder and the encoder; log what each saw."""
    log = SimpleNamespace(stacks=[], records=[], encodes=[])
    monkeypatch.setattr(cli, "OUTPUT_DIR", tmp_path / "demo-video")
    monkeypatch.setattr(cli, "_preflight", lambda: None)

    @contextmanager
    def chromium_context():
        yield "BROWSER"

    @contextmanager
    def tutorial_stack(sets=()):
        log.stacks.append(tuple(sets))
        yield tmp_path / f"project-{len(log.stacks)}"

    @contextmanager
    def web_terminal(_project_dir):
        yield SimpleNamespace(
            base_url="http://127.0.0.1:1", operator_secret="s", claude_config_dir=None
        )

    monkeypatch.setattr(capture, "chromium_context", chromium_context)
    monkeypatch.setattr(capture, "tutorial_stack", tutorial_stack)
    monkeypatch.setattr(capture, "web_terminal", web_terminal)
    monkeypatch.setattr(capture, "rendered_artifact_port", lambda _project_dir: 1)

    def record_theme(stack, theme, storyboard, **_kw):
        video = next(v for v in cli.VIDEOS if v.storyboard is storyboard)
        log.records.append((video.name, theme, stack.project_dir))
        return SimpleNamespace(close=lambda: None), Timeline(
            theme=theme, version="1", recorded_at=0.0
        )

    def encode(video, theme, _take, _timeline, out):
        log.encodes.append((video.name, theme))
        return {
            "mp4": out / f"{video.stem}-{theme}.mp4",
            "poster": out / f"{video.stem}-{theme}-poster.jpg",
            "timeline": Timeline.path_for(out / video.name, theme),
            "size": 1_000_000,
            "duration": video.window_s[0] + 1,
        }

    monkeypatch.setattr(video_take, "record_theme", record_theme)
    monkeypatch.setattr(cli, "_encode_theme", encode)
    return log


@pytest.mark.usefixtures("second_registered")
def test_record_all_plays_every_video_in_registry_order_each_take_on_a_fresh_stack(
    recorder, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("DOCS_VIDEO_TEST_KEY", "dummy")

    assert main(["video"]) == 0

    assert [(name, theme) for name, theme, _ in recorder.records] == [
        ("landing", "dark"),
        ("landing", "light"),
        ("second", "dark"),
        ("second", "light"),
    ]
    assert recorder.encodes == [(n, t) for n, t, _ in recorder.records]
    assert recorder.stacks == [(), (), SECOND.init_sets, SECOND.init_sets]
    assert len({project for _, _, project in recorder.records}) == 4
    out, err = capsys.readouterr()
    assert "osprey-second-light.mp4" in out and "WARNING" not in out
    assert err == ""


@pytest.mark.usefixtures("second_registered")
def test_one_named_video_records_only_it(recorder, monkeypatch) -> None:
    monkeypatch.setenv("DOCS_VIDEO_TEST_KEY", "dummy")

    assert main(["video", "--video", "second"]) == 0

    assert [(n, t) for n, t, _ in recorder.records] == [("second", "dark"), ("second", "light")]
    assert recorder.stacks == [SECOND.init_sets] * 2


@pytest.mark.usefixtures("second_registered")
def test_an_unset_needs_env_skips_only_that_video(recorder, monkeypatch, capsys) -> None:
    monkeypatch.delenv("DOCS_VIDEO_TEST_KEY", raising=False)

    assert main(["video"]) == 0

    assert [(n, t) for n, t, _ in recorder.records] == [("landing", "dark"), ("landing", "light")]
    err = capsys.readouterr().err
    assert err.splitlines() == ["skipped video: second needs DOCS_VIDEO_TEST_KEY"]


def test_an_entry_cannot_be_declared_without_a_layout() -> None:
    fields = {f.name: getattr(SECOND, f.name) for f in dataclasses.fields(SECOND)}
    del fields["layout"]
    with pytest.raises(TypeError, match="layout"):
        type(SECOND)(**fields)


def test_the_watchdog_starts_in_the_chat_with_knowledge_open() -> None:
    watchdog = video_named("watchdog")
    assert watchdog.layout == Layout(surface="chat", active="okf", tiles=("okf",))


def test_the_landing_starts_in_the_chat_beside_the_screens_tile() -> None:
    """The take opens on the Screens tile; the first artifact opened takes its place."""
    assert LANDING.layout == Layout(surface="chat", active="canopy", tiles=("canopy",))
    validate_videos([LANDING])


def test_the_landing_records_only_once_the_facility_overview_is_drawn() -> None:
    from docs.screenshots.video_landing import overview_drawn

    assert LANDING.before_record is overview_drawn


class _OverviewPage:
    """A page whose Screens tile answers each read with the next of *states*."""

    def __init__(self, states, frame=True) -> None:
        self.states = list(states)
        self.frame = frame
        self.waits = 0

    def query_selector(self, selector):
        assert 'data-panel-id="canopy"' in selector
        if not self.frame:
            return None
        page = self
        return SimpleNamespace(
            content_frame=lambda: SimpleNamespace(
                evaluate=lambda _js: page.states.pop(0) if len(page.states) > 1 else page.states[0]
            )
        )

    def wait_for_timeout(self, _ms) -> None:
        self.waits += 1


def test_overview_drawn_waits_for_the_overview_tab_selected_and_drawn() -> None:
    from docs.screenshots.video_landing import overview_drawn

    page = _OverviewPage(
        [
            {"selected": True, "status": "loading"},
            {"selected": False, "status": "drawn"},
            {"selected": True, "status": "drawn"},
        ]
    )
    overview_drawn(SimpleNamespace(page=page))
    assert page.waits == 2


@pytest.mark.parametrize(
    "page",
    [
        _OverviewPage([{"selected": True, "status": "loading"}]),
        _OverviewPage([], frame=False),
    ],
)
def test_overview_drawn_fails_the_take_when_the_overview_never_draws(page) -> None:
    from docs.screenshots import video_landing
    from docs.screenshots.video_probes import ProbeFailed

    with pytest.raises(ProbeFailed, match="facility overview"):
        video_landing.overview_drawn(SimpleNamespace(page=page))


def test_the_code_review_video_shows_the_rule_before_the_mark_and_the_prompt() -> None:
    """Channels, ⌘K to the rules, spotlit, then the drawer closes before the arm."""
    beats = [b.name for b in video_named("code-review").storyboard]
    opening = [
        "palette",
        "search",
        "row",
        "rest",
        "reveal",
        "settings-open",
        "rules-shown",
    ]
    assert beats[: len(opening)] == opening
    order = ["rule", "close", "settings-closed", "arm", "ask"]
    order += ["review", "blocked", "resubmit", "verdict", "allow", "ran", "result"]
    assert [beats.index(name) for name in order] == sorted(beats.index(name) for name in order)


def test_the_code_review_warning_is_acknowledged_before_recording() -> None:
    from docs.screenshots.video_code_review import acknowledge_settings

    assert video_named("code-review").before_record is acknowledge_settings
