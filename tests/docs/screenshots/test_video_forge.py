"""The stand-in forge of the proposal video, called as the panel-builder app calls GitLab.

CI-safe: the stand-in is an HTTP server on loopback and holds its one project
in memory.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace
from typing import Any

import pytest
from docs.screenshots import __main__ as cli
from docs.screenshots import video_forge
from docs.screenshots.videos import video_named

PROJECT = urllib.parse.quote(video_forge.PROJECT, safe="")
SCREEN = "web/canopy/library/screens/panels/rf/overview.screen.json"


def _call(base: str, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    request = urllib.request.Request(
        f"{base}/api/v4/projects/{PROJECT}{path}",
        method=method,
        data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=5) as answer:
        raw = answer.read()
    return json.loads(raw) if raw else None


def _status(base: str, method: str, path: str, body: dict[str, Any] | None = None) -> int:
    try:
        _call(base, method, path, body)
    except urllib.error.HTTPError as error:
        return error.code
    return 200


def _commit(branch: str) -> dict[str, Any]:
    return {
        "branch": branch,
        "start_branch": video_forge.BASE_BRANCH,
        "commit_message": "Propose a screen",
        "actions": [{"action": "create", "file_path": SCREEN, "content": "{}"}],
    }


@pytest.fixture
def forge():
    with video_forge.serving(host="127.0.0.1") as stand_in:
        yield stand_in.environment["PANEL_BUILDER_FORGE_URL"], stand_in.project


def test_a_proposal_is_a_commit_on_a_new_branch_and_one_open_request(forge):
    base, project = forge
    _call(base, "POST", "/repository/commits", _commit("panels/alice/overview"))
    made = _call(
        base,
        "POST",
        "/merge_requests",
        {"source_branch": "panels/alice/overview", "target_branch": "main", "title": "Overview"},
    )

    assert project.committed("panels/alice/overview") == {SCREEN: b"{}"}
    assert made["web_url"].endswith("/-/merge_requests/1")
    assert [row["title"] for row in _call(base, "GET", "/merge_requests?state=opened")] == [
        "Overview"
    ]


def test_the_library_starts_with_a_menu_and_without_the_screen(forge):
    base, _ = forge
    menu = urllib.parse.quote(video_forge.NAVIGATION_PATH, safe="")
    there = _status(base, "HEAD", f"/repository/files/{menu}?ref=main")
    missing = _status(
        base, "HEAD", f"/repository/files/{urllib.parse.quote(SCREEN, safe='')}?ref=main"
    )

    assert (there, missing) == (200, 404)


def test_a_branch_that_exists_is_refused_as_gitlab_refuses_it(forge):
    base, _ = forge
    _call(base, "POST", "/repository/commits", _commit("panels/alice/overview"))

    assert _status(base, "POST", "/repository/commits", _commit("panels/alice/overview")) == 400


def test_a_removed_branch_holds_nothing(forge):
    base, project = forge
    _call(base, "POST", "/repository/commits", _commit("panels/alice/overview"))
    _status(
        base,
        "DELETE",
        f"/repository/branches/{urllib.parse.quote('panels/alice/overview', safe='')}",
    )

    assert project.committed("panels/alice/overview") == {}


def test_the_running_stand_in_is_the_one_a_storyboard_reads():
    with pytest.raises(RuntimeError):
        video_forge.current()
    with video_forge.serving(host="127.0.0.1") as stand_in:
        assert video_forge.current() is stand_in
    with pytest.raises(RuntimeError):
        video_forge.current()


def test_a_videos_environment_is_set_for_its_stack_and_put_back(monkeypatch):
    monkeypatch.setenv("PANEL_BUILDER_PROJECT", "the/shell's own")
    monkeypatch.delenv("PANEL_BUILDER_TOKEN", raising=False)
    video = video_named("proposal")

    with cli._environment(video):
        during = (os.environ["PANEL_BUILDER_PROJECT"], os.environ["PANEL_BUILDER_TOKEN"])

    assert during == (video_forge.PROJECT, video_forge.STAND_IN_TOKEN)
    assert os.environ["PANEL_BUILDER_PROJECT"] == "the/shell's own"
    assert "PANEL_BUILDER_TOKEN" not in os.environ


def test_a_video_without_an_environment_changes_nothing(monkeypatch):
    monkeypatch.setenv("PANEL_BUILDER_PROJECT", "the/shell's own")

    with cli._environment(replace(video_named("proposal"), environment=None)):
        assert os.environ["PANEL_BUILDER_PROJECT"] == "the/shell's own"
