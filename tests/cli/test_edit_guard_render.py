"""What a build renders when a profile lifts ``Edit``: the framework's guard.

The guard follows ``claude_code.permissions.remove_deny``, whatever the
profile's ``hooks:`` list says: a render with a reachable ``Edit`` carries the
hook file and its ``PreToolUse`` row, and a render that keeps the deny carries
neither.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.templates.claude_code import (
    EDIT_GUARD_HOOK,
    edit_guard_hook_selection,
    lifts_edit,
)
from tests._preset_data import bundle_source_root
from tests.cli._lifecycle_build import invoke_build

GUARD = "osprey_edit_guard.py"
HOOKS = ["approval", "turn-state", "memory-guard", "writes-check"]

POSTURE = {
    "control_system.type": "virtual_accelerator",
    "control_system.connector.virtual_accelerator.serving": "in_process",
    "archiver.type": "mock_archiver",
    "approval.enabled": False,
    "approval.default_policy": "always",
    "hooks.debug": False,
}


def _repo(tmp_path: Path, config: dict[str, Any], *, hooks: list[str] | None = None) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copytree(bundle_source_root("hello_world"), repo, dirs_exist_ok=True)
    profile = {
        "name": "e",
        "project_name": "e",
        "provider": "anthropic",
        "model": "claude-haiku-4-5",
        "channel_finder_mode": "hierarchical",
        "hooks": HOOKS if hooks is None else hooks,
        "config": {**POSTURE, **config},
    }
    (repo / "profile.yml").write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    return repo


def _build(repo: Path) -> Path:
    result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    return repo / "build"


def _settings(build: Path) -> dict[str, Any]:
    return json.loads((build / ".claude/settings.json").read_text(encoding="utf-8"))


def _guard_rows(build: Path) -> list[dict[str, Any]]:
    return [
        rule
        for rule in _settings(build)["hooks"].get("PreToolUse", [])
        if any(GUARD in hook.get("command", "") for hook in rule.get("hooks", []))
    ]


# -- The selection -------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "lifted"),
    [
        ({"claude_code": {"permissions": {"remove_deny": ["Edit"]}}}, True),
        ({"claude_code": {"permissions": {"remove_deny": ["WebSearch", "Edit"]}}}, True),
        ({"claude_code": {"permissions": {"remove_deny": ["WebSearch"]}}}, False),
        # Exact membership, as the render's own subtraction is.
        ({"claude_code": {"permissions": {"remove_deny": ["Edit(/a/**)"]}}}, False),
        ({"claude_code": {"permissions": {"remove_deny": ["edit"]}}}, False),
        ({"claude_code": {"permissions": {"remove_deny": ["NotebookEdit"]}}}, False),
        ({"claude_code": {"permissions": {"remove_ask": ["Edit"]}}}, False),
        ({"claude_code": {"permissions": {}}}, False),
        ({"claude_code": {"permissions": None}}, False),
        ({"claude_code": None}, False),
        ({}, False),
        (None, False),
    ],
)
def test_only_an_exact_remove_deny_entry_lifts_edit(config: Any, lifted: bool) -> None:
    assert lifts_edit(config) is lifted


def test_the_selection_follows_the_lift_not_the_list() -> None:
    assert edit_guard_hook_selection(["approval"], True) == ["approval", EDIT_GUARD_HOOK]
    assert edit_guard_hook_selection([], True) == [EDIT_GUARD_HOOK]
    assert edit_guard_hook_selection(["approval"], False) == ["approval"]
    # Naming it does not render it, and naming it twice does not double it.
    assert edit_guard_hook_selection([EDIT_GUARD_HOOK, "approval"], False) == ["approval"]
    assert edit_guard_hook_selection([EDIT_GUARD_HOOK, "approval"], True) == [
        "approval",
        EDIT_GUARD_HOOK,
    ]


# -- The render ----------------------------------------------------------------


def test_lifting_edit_renders_the_guard(tmp_path: Path) -> None:
    build = _build(_repo(tmp_path, {"claude_code.permissions.remove_deny": ["Edit"]}))

    assert "Edit" not in _settings(build)["permissions"]["deny"]
    hook_file = build / ".claude/hooks" / GUARD
    assert hook_file.is_file()
    assert os.access(hook_file, os.X_OK)
    [row] = _guard_rows(build)
    assert row["matcher"] == "Edit"


def test_the_guard_is_rendered_whatever_the_hook_list_says(tmp_path: Path) -> None:
    """A profile cannot lift ``Edit`` and leave the guard out of its selection."""
    repo = _repo(
        tmp_path,
        {"claude_code.permissions.remove_deny": ["Edit"]},
        hooks=["approval", "writes-check", "memory-guard"],
    )

    build = _build(repo)

    assert (build / ".claude/hooks" / GUARD).is_file()
    assert len(_guard_rows(build)) == 1


def test_a_render_that_keeps_the_deny_carries_no_guard(tmp_path: Path) -> None:
    build = _build(_repo(tmp_path, {}))

    assert "Edit" in _settings(build)["permissions"]["deny"]
    assert not (build / ".claude/hooks" / GUARD).exists()
    assert _guard_rows(build) == []


def test_restoring_the_deny_removes_the_guard(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"claude_code.permissions.remove_deny": ["Edit"]})
    build = _build(repo)
    assert (build / ".claude/hooks" / GUARD).is_file()

    profile = yaml.safe_load((repo / "profile.yml").read_text(encoding="utf-8"))
    del profile["config"]["claude_code.permissions.remove_deny"]
    (repo / "profile.yml").write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    build = _build(repo)

    assert "Edit" in _settings(build)["permissions"]["deny"]
    assert not (build / ".claude/hooks" / GUARD).exists()
    assert _guard_rows(build) == []
