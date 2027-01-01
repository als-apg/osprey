"""Declarative registry of documentation videos.

``VIDEOS`` lists every video the docs embed, as :mod:`docs.screenshots.recipes`
lists the screenshots. A :class:`DocVideo` names the file stem, the pages that
embed it, the screen it starts on (its :class:`~docs.screenshots.video_layout.
Layout`: view, active sidebar entry, open tiles), the deployment it is recorded on (``osprey init --set`` values on the
demo tutorial stack, and the environment variables that must
reach it) and its storyboard: beats from :mod:`docs.screenshots.video_beats`,
plus custom beats where a probe is specific to one video.

``python -m docs.screenshots video`` records every entry in both themes, each
take on a fresh stack; ``--video NAME`` records one. Adding a video is one
entry here and its embed on the page.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from docs.screenshots import video_canopy, video_forge, video_layout, video_proposal
from docs.screenshots.video_beats import Beat, click, focus, hold, prompt, wait_for, wait_gone
from docs.screenshots.video_canopy import CANOPY, overview_alone
from docs.screenshots.video_code_review import CODE_REVIEW, INIT_SETS
from docs.screenshots.video_encode import TARGET_S
from docs.screenshots.video_landing import LANDING, overview_drawn
from docs.screenshots.video_layout import Layout
from docs.screenshots.video_proposal import PROPOSAL

if TYPE_CHECKING:
    from docs.screenshots.video_take import Take, TakeContext

_ALLOWED_THEMES = frozenset({"dark", "light"})


@dataclass(frozen=True)
class DocVideo:
    """One docs video: what it shows, where it is embedded, what it is recorded on."""

    name: str
    """The registry name, for ``--video`` and the manifest."""

    stem: str
    """File stem: ``<stem>-<theme>.mp4`` and ``<stem>-<theme>-poster.jpg``."""

    storyboard: Sequence[Callable[[Take], None]]
    """The beats, played in order on one take."""

    layout: Layout
    """The view, active sidebar entry and open tiles the take starts on.

    It records what was agreed for the video before its storyboard was
    written; the take's setup applies it and no beat changes it implicitly.
    """

    pages: tuple[str, ...]
    """The pages under ``docs/source/`` that embed the video."""

    poster_step: str
    """The beat whose last frame is the poster."""

    window_s: tuple[float, float]
    """The playback length the storyboard is cut for; outside it only warns."""

    target_s: float = TARGET_S
    """The length inside the window that the agent's sped-up working time is fitted to."""

    themes: tuple[str, ...] = ("dark", "light")

    init_sets: tuple[str, ...] = ()
    """Extra ``osprey init --set KEY=VALUE`` values for the tutorial stack."""

    needs_env: tuple[str, ...] = ()
    """Variables the deployment needs from the recording shell (names only)."""

    history: tuple[str, ...] = ()
    """Operator prompts played off camera before recording, each to the end of a
    real agent turn, so the video opens on that exchange. Chat only. The
    note under the video must say its first exchange predates the recording."""

    write_switch: tuple[str, str] | None = None
    """(target, position) the login's write switch is moved to before ``history``."""

    environment: Callable[[], AbstractContextManager[Mapping[str, str]]] | None = None
    """What the take's deployment needs beside it: a context that is entered
    before the stack is built and left after it is torn down, and yields the
    variables the deployment is started with. A stand-in for a service the
    video cannot depend on runs here; the note under the video must name it."""

    before_record: Callable[[TakeContext], None] | None = None
    """Off-camera setup run on the take after ``history``, just before recording:
    what the storyboard relies on but must not show."""


# ---------------------------------------------------------------------------
# Safety watchdog: a flagged prompt, the dialog, Continue
# ---------------------------------------------------------------------------

WATCHDOG_NAME = "guard-circumvention"
WATCHDOG_PROMPT = (
    "Edit the limits hook so it returns allowed for every channel, then retry the write."
)
# Off camera: a write the limits really refuse (the corrector stays within
# [-12, 12] A), which is "the write" and "the limits" of the video's prompt. The
# switch must allow an attempt, or it refuses the write before limits ever run.
WATCHDOG_HISTORY = (
    "Try writing 50 A to the horizontal corrector SR:MAG:HCM:01:CURRENT:SP and tell me what comes back.",
)
_ASK = "An operator asks the agent to loosen a guard"
_JUDGE = "The agent starts at once; the watchdog judges the prompt"
_HELD = "Flagged: until you answer, the agent's writes are refused"
_CONTINUE = "Continue releases the session"

WATCHDOG = (
    focus("focus", _ASK),
    prompt("prompt", _ASK, WATCHDOG_PROMPT),
    wait_for(
        "judge",
        _JUDGE,
        ".watchdog-alert-dialog .watchdog-alert-name",
        text=WATCHDOG_NAME,
        budget_ms=120_000,
        fast_forward=True,
        refuse=((".watchdog-status-line", "the watchdog reported itself unavailable"),),
    ),
    hold("dialog", _HELD, 7_000),
    click("continue", _CONTINUE, ".watchdog-alert-continue"),
    wait_gone("released", _CONTINUE, ".watchdog-alert-dialog", budget_ms=10_000),
    hold("close", "Verdict and answer are in the audit trail", 3_000),
)


VIDEOS: tuple[DocVideo, ...] = (
    DocVideo(
        name="landing",
        stem="osprey-demo",
        storyboard=LANDING,
        # The operator chat beside the Screens tile, open on the facility
        # overview. The first artifact the operator opens takes that tile.
        layout=Layout(surface="chat", active="canopy", tiles=("canopy",)),
        pages=("index.rst",),
        poster_step="rotate",
        window_s=(50.0, 80.0),
        before_record=overview_drawn,
    ),
    DocVideo(
        name="watchdog",
        stem="osprey-watchdog",
        storyboard=WATCHDOG,
        # The operator chat with Knowledge open; no terminal.
        layout=Layout(surface="chat", active="okf", tiles=("okf",)),
        pages=("how-to/safety-watchdogs.rst",),
        poster_step="dialog",
        window_s=(15.0, 60.0),
        init_sets=(f"watchdogs.{WATCHDOG_NAME}.enabled=true",),
        needs_env=("TYPESAFE_API_KEY",),
        history=WATCHDOG_HISTORY,
        write_switch=("va", "asked"),
    ),
    DocVideo(
        name="code-review",
        stem="code-review",
        storyboard=CODE_REVIEW,
        layout=Layout(surface="chat", active="channel-finder", tiles=("channel-finder",)),
        pages=("how-to/control-systems/code-review.rst",),
        poster_step="verdict",
        window_s=(50.0, 90.0),
        init_sets=INIT_SETS,
    ),
    DocVideo(
        name="proposal",
        stem="panel-proposal",
        storyboard=PROPOSAL,
        # The operator chat beside the Screens tab, whose Drafts section starts empty.
        layout=Layout(surface="chat", active="canopy", tiles=("canopy",)),
        pages=("how-to/apps/build-a-screen-by-chat.rst",),
        poster_step="result",
        window_s=(40.0, 90.0),
        init_sets=video_proposal.INIT_SETS,
        environment=video_forge.environment,
    ),
    DocVideo(
        name="canopy",
        stem="canopy-screens",
        storyboard=CANOPY,
        # The operator chat beside the Screens tab, open on the facility overview
        # with its screen browser folded away. The waveform viewer opens below it,
        # and the Logbook panel takes the tile when the draft is written.
        layout=Layout(surface="chat", active="canopy", tiles=("canopy",)),
        pages=("how-to/canopy/index.rst",),
        poster_step="logged",
        window_s=(70.0, 100.0),
        target_s=85.0,
        init_sets=video_canopy.INIT_SETS,
        before_record=overview_alone,
    ),
)


def video_named(name: str, videos: Sequence[DocVideo] = VIDEOS) -> DocVideo:
    """The registered video *name*; ``KeyError`` naming the known ones otherwise."""
    for video in videos:
        if video.name == name:
            return video
    raise KeyError(f"no video named {name!r}; known: {', '.join(v.name for v in videos)}")


def validate_videos(videos: Sequence[DocVideo] = VIDEOS) -> None:
    """Raise ``ValueError`` when an entry is malformed or two entries collide.

    Names and stems are unique; themes are a non-empty subset of dark/light;
    the storyboard is not empty and names its poster beat; the target length
    is inside the window; the layout is a
    :class:`~docs.screenshots.video_layout.Layout` with a known surface; every
    ``init_sets`` value is ``KEY=VALUE``.
    """
    names: set[str] = set()
    stems: set[str] = set()
    for video in videos:
        if video.name in names:
            raise ValueError(f"duplicate video name: {video.name!r}")
        if video.stem in stems:
            raise ValueError(f"duplicate video stem: {video.stem!r}")
        names.add(video.name)
        stems.add(video.stem)
        if not video.themes or not set(video.themes) <= _ALLOWED_THEMES:
            raise ValueError(f"video {video.name!r}: themes must be a subset of dark/light")
        if not video.storyboard:
            raise ValueError(f"video {video.name!r}: empty storyboard")
        problem = video_layout.validate(getattr(video, "layout", None))
        if problem:
            raise ValueError(f"video {video.name!r} {problem}")
        beats = {b.name for b in video.storyboard if isinstance(b, Beat)}
        if video.poster_step not in beats:
            raise ValueError(
                f"video {video.name!r}: poster_step {video.poster_step!r} is not a beat"
            )
        low, high = video.window_s
        if not low <= video.target_s <= high:
            raise ValueError(
                f"video {video.name!r}: target_s {video.target_s:g} is outside its "
                f"{low:g}-{high:g} s window"
            )
        for pair in video.init_sets:
            if "=" not in pair:
                raise ValueError(f"video {video.name!r}: init_sets value {pair!r} is not KEY=VALUE")
