"""Pins that the image context's ``.dockerignore`` excludes Claude Code
WORKING state, not just its deployment source.

The repo root's own ``.claude/`` never enters an image context:
``_stage_source_zone`` (``osprey.cli.build_cmd``) leaves it out. These patterns
guard the ``.claude/`` trees a context does hold — the render's own under
``build/``, which the ``**/``-anchored patterns reach. Four of those subtrees
are host-side working state, not deployment source an image's runtime ever
reads: ``.claude/plans/`` (open planning artifacts), ``.claude/epics/``
(epic/phase state), ``.claude/worktrees/`` (nested git worktrees), and
``.claude/.logs/`` (agent logs and receipts). This module pins that the shipped
``.dockerignore`` template names all four, and that the two functions that turn
a ``.dockerignore`` into an actual pruned tree
(``_write_image_context_dockerignore`` and ``_prune_ignored_entries``) remove
them from an image context while leaving deployment source — including other
``.claude/`` subtrees a running agent does read, like ``.claude/skills/`` and
``.claude/settings.json`` — untouched.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import pytest

from osprey.cli.build_cmd import (
    _excluding_pattern,
    _prune_ignored_entries,
    _read_ignore_patterns,
    _write_image_context_dockerignore,
)
from osprey.utils.workspace import IMAGE_DIR_NAME
from osprey_connectors.workspace import BUILD_DIR_NAME
from tests._builds import BuiltProject, copy_build, run_build

#: The four working-state subtrees this module pins. Stated literally rather
#: than read off the template, so a future edit to the template's wording (or
#: an accidental deletion of an entry) is caught by comparing against this
#: independent list, not against itself.
_EXCLUDED_WORKING_STATE = (
    ".claude/plans/",
    ".claude/epics/",
    ".claude/worktrees/",
    ".claude/.logs/",
)


def _seed_image_context(image_root: Path) -> None:
    # Arrange: a minimal image context with the shipped .dockerignore staged
    # at build/.dockerignore, exactly where _write_image_context_dockerignore
    # reads it from.
    shipped = resources.files("osprey").joinpath("templates/project/dockerignore").read_text()
    (image_root / BUILD_DIR_NAME).mkdir(parents=True)
    (image_root / BUILD_DIR_NAME / ".dockerignore").write_text(shipped, encoding="utf-8")

    # Working state that must be pruned, in the render's own .claude/ tree.
    render_claude = image_root / BUILD_DIR_NAME / ".claude"
    (render_claude / "plans").mkdir(parents=True)
    (render_claude / "plans" / "x.md").write_text("plan\n", encoding="utf-8")
    (render_claude / "epics" / "e").mkdir(parents=True)
    (render_claude / "epics" / "e" / "STATE.json").write_text("{}\n", encoding="utf-8")
    (render_claude / "worktrees" / "w").mkdir(parents=True)
    (render_claude / "worktrees" / "w" / "profile.yml").write_text(
        "project_name: w\n", encoding="utf-8"
    )
    (render_claude / ".logs" / "receipts").mkdir(parents=True)
    (render_claude / ".logs" / "receipts" / "r.json").write_text("{}\n", encoding="utf-8")

    # Deployment source that must survive: the render's agent-readable
    # .claude/ subtree, its settings, and the repo marker.
    (render_claude / "skills" / "foo").mkdir(parents=True)
    (render_claude / "skills" / "foo" / "SKILL.md").write_text("# foo\n", encoding="utf-8")
    (render_claude / "settings.json").write_text("{}\n", encoding="utf-8")
    (image_root / "profile.yml").write_text("project_name: fixture\n", encoding="utf-8")


def test_working_state_pruned_deployment_source_kept(tmp_path: Path) -> None:
    image_root = tmp_path / "image"
    _seed_image_context(image_root)

    # Act
    patterns = _write_image_context_dockerignore(image_root)
    _prune_ignored_entries(image_root, patterns)

    # Assert: none of the four working-state subtrees survive.
    render_claude = image_root / BUILD_DIR_NAME / ".claude"
    assert not (render_claude / "plans").exists()
    assert not (render_claude / "epics").exists()
    assert not (render_claude / "worktrees").exists()
    assert not (render_claude / ".logs").exists()

    # Assert: deployment source is untouched.
    assert (render_claude / "skills" / "foo" / "SKILL.md").is_file()
    assert (render_claude / "settings.json").is_file()
    assert (image_root / "profile.yml").is_file()


def test_context_root_dockerignore_names_all_four_working_state_entries(
    tmp_path: Path,
) -> None:
    image_root = tmp_path / "image"
    _seed_image_context(image_root)

    # Act
    _write_image_context_dockerignore(image_root)

    # Assert: each pattern is present, re-spelled `**/`-anchored for the
    # context-root depth (see _write_image_context_dockerignore).
    emitted = (image_root / ".dockerignore").read_text(encoding="utf-8")
    for entry in _EXCLUDED_WORKING_STATE:
        assert f"**/{entry}" in emitted, f"{entry!r} missing from the context-root .dockerignore"


@pytest.mark.parametrize(
    "patterns,path,excluded",
    [
        (["*.h5"], "x.h5", True),
        (["*.h5"], "a/x.h5", False),
        (["**/*.h5"], "x.h5", True),
        (["**/*.h5"], "a/x.h5", True),
        (["notebooks"], "notebooks/a/b.ipynb", True),
        (["notebooks/"], "notebooks/a/b.ipynb", True),
        (["/docs"], "docs", True),
        (["/docs"], "docs/guide.md", True),
        (["docs"], "docs/guide.md", True),
        (["docs", "!docs/keep.md"], "docs/keep.md", False),
        (["docs", "!docs/keep.md"], "docs/other.md", True),
        (["!docs/keep.md", "docs"], "docs/keep.md", True),
        (["a/**/b"], "a/b", True),
        (["a/**/b"], "a/x/y/b", True),
        (["a/**/b"], "a/x/y/c", False),
        (["data?.csv"], "data1.csv", True),
        (["data?.csv"], "data10.csv", False),
        (["[ab].txt"], "a.txt", True),
        (["[ab].txt"], "c.txt", False),
        (["*.H5"], "x.h5", False),
    ],
)
def test_one_matcher_reads_dockerignore_patterns_as_docker_does(
    patterns: list[str], path: str, excluded: bool
) -> None:
    """Root-anchored patterns, one-segment globs, ``**`` across segments, last match wins."""
    assert (_excluding_pattern(path, patterns) is not None) is excluded


def test_ignore_file_text_carries_no_pattern_on_blank_or_comment_lines() -> None:
    text = "# keep these out\n\nnotebooks/\n  *.h5  \n!keep.h5\n"
    assert _read_ignore_patterns(text) == ["notebooks/", "*.h5", "!keep.h5"]


def test_the_repos_own_dockerignore_keeps_its_paths_out_of_every_context(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    repo = copy_build(built_demo.repo, tmp_path)
    scripts = repo / "ops" / "scripts"
    (scripts / "private").mkdir(parents=True)
    (scripts / "private" / "token.txt").write_text("not for the image\n", encoding="utf-8")
    (scripts / "verify.sh").write_text("true\n", encoding="utf-8")
    (repo / ".dockerignore").write_text("ops/scripts/private/\n", encoding="utf-8")

    built = run_build(repo)

    assert built.exit_code == 0, built.output
    contexts = sorted(path for path in (repo / "build" / IMAGE_DIR_NAME).iterdir() if path.is_dir())
    assert contexts, built.output
    for context in contexts:
        assert (context / "ops" / "scripts" / "verify.sh").is_file(), context
        assert not (context / "ops" / "scripts" / "private").exists(), context
        assert not (context / "var").exists(), context
