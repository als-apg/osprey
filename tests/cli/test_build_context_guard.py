"""The web-terminal context convention: read by the build, never copied into it.

``agent/context/base.md`` and each person's ``agent/context/<user>/extra.md``
are instruction pieces the build places into ``CLAUDE.md``
(:func:`~osprey.cli.profile_conventions.load_deployment_pieces`), so applying
the convention directories copies none of them into the rendered project and
leaves no ``docker/web-terminal-context/`` tree behind. These tests pin that,
pin that a departed user's directory is reported and never deleted from the
profile, and pin the error a profile gets when it puts any other loose file
where a per-user directory belongs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.cli.build_persistence import _apply_conventions
from osprey.cli.templates.manager import TemplateManager
from osprey_connectors.errors import BuildProfileError
from tests._preset_data import create_project_as_built

CONTEXT_DIR = "docker/web-terminal-context"


def _built_project(tmp_path: Path, name: str) -> Path:
    """Render a minimal project the way the build pipeline does."""
    return create_project_as_built(
        TemplateManager(),
        project_name=name,
        output_dir=tmp_path,
        data_bundle="hello_world",
    )


def _profile_with_user_dir(tmp_path: Path, user: str) -> Path:
    """Profile directory holding ``agent/context/<user>/extra.md`` and its person file."""
    profile_dir = tmp_path / "profile"
    user_dir = profile_dir / "agent" / "context" / user
    user_dir.mkdir(parents=True)
    (user_dir / "extra.md").write_text(f"# {user}'s notes\n", encoding="utf-8")
    (profile_dir / "users").mkdir()
    (profile_dir / "users" / f"{user}.yml").write_text("", encoding="utf-8")
    return profile_dir


def test_a_built_project_carries_no_context_tree(tmp_path: Path) -> None:
    """The shared base is a bundled piece, not a file the render installs."""
    project_path = _built_project(tmp_path, "context-none")

    assert not (project_path / CONTEXT_DIR).exists()


def test_per_user_context_and_base_stay_in_the_profile(tmp_path: Path) -> None:
    """A person's text and the shared base are read from the profile, not copied."""
    project_path = _built_project(tmp_path, "context-per-user")
    profile_dir = _profile_with_user_dir(tmp_path, "alice")
    authored = "# Facility baseline\n\nOur own ground rules.\n"
    (profile_dir / "agent" / "context" / "base.md").write_text(authored, encoding="utf-8")

    applied = _apply_conventions(profile_dir, project_path, ["alice"])

    assert not (project_path / CONTEXT_DIR).exists()
    assert "web-terminal-context" not in applied.by_category
    assert (profile_dir / "agent" / "context" / "base.md").read_text() == authored
    assert (profile_dir / "agent" / "context" / "alice" / "extra.md").is_file()


def test_loose_file_in_context_dir_is_rejected(tmp_path: Path) -> None:
    """The context convention holds per-user directories, never loose files.

    A structural guard: a loose file there is neither the shared base nor a
    person's text, and it is rejected before anything is copied.
    """
    project_path = _built_project(tmp_path, "context-loose-file")
    profile_dir = _profile_with_user_dir(tmp_path, "alice")
    (profile_dir / "agent" / "context" / "everyone.md").write_text("# all\n", encoding="utf-8")

    with pytest.raises(BuildProfileError) as excinfo:
        _apply_conventions(profile_dir, project_path, ["alice"])

    message = str(excinfo.value)
    assert "agent/context/everyone.md" in message
    assert "one directory per web-terminal user" in message


def test_departed_user_context_is_reported_and_kept(tmp_path: Path) -> None:
    """Context for someone off the roster is reported and left in the profile."""
    project_path = _built_project(tmp_path, "context-departed")
    profile_dir = _profile_with_user_dir(tmp_path, "alice")
    departed = profile_dir / "agent" / "context" / "bob"
    departed.mkdir()
    (departed / "extra.md").write_text("# bob\n", encoding="utf-8")

    applied = _apply_conventions(profile_dir, project_path, ["alice"])

    assert applied.departed_users == ["bob"]
    assert not (project_path / CONTEXT_DIR).exists()
    # Never deleted from the profile — the operator decides that.
    assert (departed / "extra.md").is_file()
