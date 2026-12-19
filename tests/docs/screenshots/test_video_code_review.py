"""The code review video's own beats: ⌘K to Settings, Checks, code review, and the drawer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from docs.screenshots import video_code_review
from docs.screenshots.video_beats import _SHOWN_JS
from docs.screenshots.video_code_review import (
    CHECKS_NODE,
    CHECKS_ROW,
    CHORD_JS,
    DRAWER_JS,
    PALETTE_ACTIVE,
    PALETTE_FOCUSED_JS,
    PALETTE_ROW,
    REVIEW_NODE,
    ROW_TEXT,
    ROWS_JS,
    SEARCH,
    SERVED_JS,
    TRAIL_JS,
    TRAIL_REPORT_JS,
)
from docs.screenshots.video_probes import ProbeFailed

STORYBOARD = {beat.name: beat for beat in video_code_review.CODE_REVIEW}


class FakeKeyboard:
    def __init__(self, page):
        self.page = page

    def press(self, key):
        self.page.keys.append(key)
        if key == "ArrowDown":
            self.page.active = (self.page.active + 1) % len(self.page.rows)

    def type(self, text, delay):
        self.page.keys.append(("type", text, delay))


class FakeLocator:
    def __init__(self, page, selector):
        self.page = page
        self.selector = selector
        self.first = self


class FakePage:
    """``states`` are the drawer readings in order; the last one repeats."""

    def __init__(
        self, states=(), rows=(), platform="mac", focus_after=0, served=None, visible=None
    ):
        self.states = list(states)
        self.rows = list(rows)
        self.active = 0
        self.platform = platform
        self.focus_after = focus_after
        self.keys: list = []
        self.waits = 0
        self.keyboard = FakeKeyboard(self)
        # The served words, and each visible selector with the words it carries.
        self.served = served if served is not None else SERVED
        self.visible = dict(visible or {})
        self.clicked: list[str] = []

    def evaluate(self, js, arg=None):
        if js == DRAWER_JS:
            return self.states[0] if len(self.states) == 1 else self.states.pop(0)
        if js == CHORD_JS:
            return "Meta+k" if self.platform == "mac" else "Control+k"
        if js == PALETTE_FOCUSED_JS:
            return self.waits >= self.focus_after
        if js == TRAIL_JS:
            return None
        if js == TRAIL_REPORT_JS:
            return {"active": "BUTTON.tour-btn primary", "trail": ["396 key k"]}
        if js == ROWS_JS and arg == PALETTE_ROW:
            return list(self.rows)
        if js == ROWS_JS and arg == PALETTE_ACTIVE:
            return [self.rows[self.active]] if self.rows else []
        if js == SERVED_JS:
            return self.served
        if js == _SHOWN_JS:
            selector, text = arg
            return selector in self.visible and (not text or text in self.visible[selector])
        raise AssertionError(js)

    def locator(self, selector):
        return FakeLocator(self, selector)

    def wait_for_timeout(self, _ms):
        self.waits += 1


def _take(page):
    return SimpleNamespace(page=page, click=lambda locator: page.clicked.append(locator.selector))


SERVED = {"checks": "Checks", "review": "Code review"}
REVIEW_TITLE = f"{REVIEW_NODE} .tt"


CLOSED = {"open": False, "shown": False, "gone": True}
SLIDING_IN = {"open": True, "shown": False, "gone": False}
OPEN = {"open": True, "shown": True, "gone": False}
SLIDING_OUT = {"open": False, "shown": False, "gone": False}


def test_settings_open_waits_for_the_slide() -> None:
    page = FakePage([CLOSED, SLIDING_IN, OPEN])
    STORYBOARD["settings-open"].run(_take(page))
    assert page.waits == 2


def test_settings_closed_waits_until_the_drawer_is_off_screen() -> None:
    page = FakePage([{**OPEN, "open": False}, SLIDING_OUT, CLOSED])
    STORYBOARD["settings-closed"].run(_take(page))
    assert page.waits == 2


def test_a_drawer_that_never_opens_fails_its_beat() -> None:
    with pytest.raises(ProbeFailed) as failed:
        STORYBOARD["settings-open"].run(_take(FakePage([CLOSED])))
    assert failed.value.step == "settings-open" and "shown" in failed.value.detail


@pytest.mark.parametrize(("platform", "chord"), [("mac", "Meta+k"), ("linux", "Control+k")])
def test_the_palette_opens_on_the_pages_own_chord(platform, chord) -> None:
    page = FakePage(platform=platform, focus_after=2)
    STORYBOARD["palette"].run(_take(page))
    assert page.keys == [chord]
    assert page.waits == 2


def test_a_palette_that_never_takes_the_keyboard_fails_its_beat() -> None:
    with pytest.raises(ProbeFailed) as failed:
        STORYBOARD["palette"].run(_take(FakePage(focus_after=10**6)))
    assert failed.value.step == "palette"
    # The page's own account of where the keyboard went rides on the failure.
    assert "tour-btn" in failed.value.detail and "396 key k" in failed.value.detail


def test_the_search_is_typed_at_reading_speed() -> None:
    page = FakePage()
    STORYBOARD["search"].run(_take(page))
    ((kind, text, delay),) = page.keys
    assert (kind, text) == ("type", SEARCH) and delay == video_code_review.SEARCH_DELAY_MS


def test_the_reveal_arrows_down_to_the_settings_command_and_presses_enter() -> None:
    page = FakePage(rows=["Code review · Checks", f"{ROW_TEXT} · ⌘,", "Other"])
    STORYBOARD["reveal"].run(_take(page))
    assert page.keys == ["ArrowDown", "Enter"]


def test_the_reveal_without_the_settings_command_fails_and_presses_no_enter() -> None:
    page = FakePage(rows=["Code review · Checks", "Other"])
    with pytest.raises(ProbeFailed) as failed:
        STORYBOARD["reveal"].run(_take(page))
    assert failed.value.step == "reveal" and "Enter" not in page.keys


def test_every_row_of_the_script_has_its_own_subtitle() -> None:
    captions = [b.caption for b in video_code_review.CODE_REVIEW]
    assert None not in captions
    shown = [c for i, c in enumerate(captions) if i == 0 or captions[i - 1] != c]
    assert shown == list(video_code_review.CAPTIONS)


def test_the_settings_command_is_listed_by_its_label() -> None:
    listed = video_code_review._row_listed
    assert listed(_take(FakePage(rows=["Other", f"{ROW_TEXT} · ⌘,"])))
    assert not listed(_take(FakePage(rows=["Settings · Checks"])))


def test_checks_is_chosen_on_the_overview_by_its_served_label() -> None:
    page = FakePage(visible={CHECKS_ROW: "Checks Code review on"})
    STORYBOARD["checks"].run(_take(page))
    assert page.clicked == [CHECKS_ROW]


def test_checks_under_another_served_label_is_not_clicked() -> None:
    page = FakePage(
        served={"checks": "Safety checks", "review": "Code review"},
        visible={CHECKS_ROW: "Checks Code review on"},
    )
    with pytest.raises(ProbeFailed) as failed:
        STORYBOARD["checks"].run(_take(page))
    assert failed.value.step == "checks" and page.clicked == []


def test_a_terminal_serving_no_code_review_fails_the_beat_before_any_click() -> None:
    page = FakePage(served={"checks": "Checks", "review": None}, visible={REVIEW_TITLE: "x"})
    with pytest.raises(ProbeFailed) as failed:
        STORYBOARD["code-review"].run(_take(page))
    assert failed.value.step == "code-review" and page.clicked == []


def test_code_review_is_chosen_in_the_tree_when_checks_is_unfolded() -> None:
    page = FakePage(visible={REVIEW_NODE: "Code review", REVIEW_TITLE: "Code review"})
    STORYBOARD["code-review"].run(_take(page))
    assert page.clicked == [REVIEW_TITLE]


def test_a_folded_checks_is_unfolded_before_code_review_is_chosen() -> None:
    page = FakePage(visible={CHECKS_NODE: "Checks", REVIEW_TITLE: "Code review"})
    STORYBOARD["code-review"].run(_take(page))
    assert page.clicked == [f"{CHECKS_NODE} .dis", REVIEW_TITLE]
