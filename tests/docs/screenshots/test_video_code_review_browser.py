"""Browser test: the code review video's way into Settings, played on a live terminal.

The video's settings beats run as the storyboard has them, from the palette's chord to the
closed panel, against a real web terminal built from the demo preset with the video's own
code review settings (on, at ``block``). They pass only when the palette serves the
Settings command, the overview serves a Checks row, the tree serves code review under it,
and the reviewer's rules quote the beam mode.

Skips cleanly when the Chromium headless binary is not installed; it never downloads one.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from docs.screenshots import video_code_review, video_overlay
from docs.screenshots.capture import WEB_TOUR_ENV

from osprey_connectors_tests._harness._ports import reserved_port
from tests._playwright import chromium_available

pytestmark = [pytest.mark.browser, pytest.mark.slow]

_REPO = Path(__file__).resolve().parents[3]
_SECRET = "video-code-review-operator-" + "s" * 32
_PANEL = "video-code-review-panel-" + "p" * 32
_START_S = 90

#: The beats from the palette's chord to the closed panel, in storyboard order.
_NAMES = [beat.name for beat in video_code_review.CODE_REVIEW]
SETTINGS_BEATS = video_code_review.CODE_REVIEW[: _NAMES.index("settings-closed") + 1]


#: The tree row the operator has chosen.
_SELECTED = "#settings-page .settings-tree .tr[aria-selected='true']"


def _answers(url: str) -> bool:
    try:
        response = httpx.get(
            f"{url}/api/settings", headers={"x-osprey-terminal-secret": _SECRET}, timeout=5.0
        )
    except httpx.HTTPError:
        return False
    return response.status_code == 200


@contextmanager
def _terminal(render: Path, home: Path) -> Iterator[str]:
    """Serve ``render``'s web terminal on a free port; yield its URL once it answers."""
    from osprey.agent_runner.project_paths import CLAUDE_CONFIG_DIR_ENV
    from osprey.interfaces.web_auth import OPERATOR_SECRET_ENV, PANEL_TOKEN_ENV
    from osprey.services.auth_sidecar.revocation import STATE_DIR_ENV

    state, claude = home / "state", home / "claude"
    state.mkdir(parents=True)
    claude.mkdir(parents=True)
    env = {
        **{k: v for k, v in os.environ.items() if k != "OSPREY_TERMINAL_USER"},
        "PYTHONPATH": os.pathsep.join(filter(None, [str(_REPO), os.environ.get("PYTHONPATH")])),
        OPERATOR_SECRET_ENV: _SECRET,
        PANEL_TOKEN_ENV: _PANEL,
        "CONFIG_FILE": str(render / "config.yml"),
        "OSPREY_CONFIG": str(render / "config.yml"),
        STATE_DIR_ENV: str(state),
        CLAUDE_CONFIG_DIR_ENV: str(claude),
        # As the take runs it: the first-visit tour invite would take the keyboard mid-beat.
        WEB_TOUR_ENV: "never",
    }
    log_path = home / "terminal.log"
    with reserved_port() as port, log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "tests.fixtures.settings_walk.terminal", str(render), str(port)],
            cwd=home,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + _START_S
            while not _answers(url):
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"the terminal did not answer:\n{log_path.read_text()}")
                time.sleep(0.5)
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


@pytest.fixture(scope="module")
def code_review_render(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The demo deployment's render, built with the video's code review settings."""
    from tests._builds import init_project, run_build

    builds = tmp_path_factory.mktemp("video-code-review")
    # Code review on, and its hook selected; the video's stack-only settings stay out.
    review = [
        s for s in video_code_review.INIT_SETS if s.startswith(("config.code_review.", "hooks="))
    ]
    assert review, "the video sets no code review"
    repo = init_project(builds, "demo", "demo", *review)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OSPREY_CANOPY_PAYLOAD_CHECK", "0")
        result = run_build(repo)
    assert result.exit_code == 0, result.output
    return repo / "build"


def _take(page) -> SimpleNamespace:
    """What the settings beats use of a take: the page, a click, and a quiet step."""
    return SimpleNamespace(
        page=page,
        step=lambda *_args, **_kwargs: nullcontext(),
        click=lambda locator: locator.click(timeout=10_000),
        watch=lambda *_args: lambda: None,
        turn=lambda: "idle",
        tail=lambda: "",
    )


def test_the_settings_beats_run_from_the_palette_to_the_closed_panel(
    code_review_render: Path, tmp_path: Path
) -> None:
    if not chromium_available():
        pytest.skip("Playwright Chromium is not installed")
    from playwright.sync_api import sync_playwright

    from tests.interfaces._browser import wait_for_page_ready

    with _terminal(code_review_render, tmp_path) as url, sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            context = browser.new_context(viewport={"width": 1280, "height": 800})
            context.add_init_script(video_overlay.OVERLAY_JS)
            page = context.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"{url}/?token={_SECRET}", wait_until="domcontentloaded")
            wait_for_page_ready(page)
            page.wait_for_selector("#more-btn:not([disabled])", timeout=15_000)
            take = _take(page)
            played = []
            selected = None
            for beat in SETTINGS_BEATS:
                beat(take)
                played.append(beat.name)
                if beat.name == "code-review":
                    selected = page.locator(_SELECTED).get_attribute("data-node", timeout=5_000)
        finally:
            browser.close()
    assert played[0] == "palette" and played[-1] == "settings-closed"
    assert {"checks", "code-review", "rules-shown", "rule", "close"} <= set(played)
    assert selected == f"s:{video_code_review.CHECKS}|c:code-review"
    assert errors == [], errors
