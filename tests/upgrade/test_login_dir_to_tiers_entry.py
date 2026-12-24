"""The entries moving the retired layer directory's login files into ``tiers/``.

The entries' own examples cover the plain cases. These cover what a checked-in
example cannot hold (a git repository inside the tree, a link, a macOS Finder
file) and the previous release's repository, and hold the guided entry to
naming whatever the automatic one leaves.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function
from tests.upgrade.entry_steps import apply_step

REPO_ROOT = Path(__file__).resolve().parents[2]
OLD = "personas"  # retired-spelling
LOGIN = "config:\n  control_system.writes: never\n"

plan = load_entry_function(DEPLOYMENT_ENTRIES / f"006-{OLD}-dir-to-tiers" / "step.py", "plan")
remaining = load_entry_function(
    DEPLOYMENT_ENTRIES / f"007-{OLD}-dir-to-tiers-by-hand" / "check.py", "remaining"
)


def _write(path: Path, text: str = LOGIN) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir())


def test_the_previous_releases_logins_all_move_with_their_bytes(tmp_path: Path) -> None:
    source = REPO_ROOT / "tests" / "fixtures" / "previous_release_repo" / OLD
    shutil.copytree(source, tmp_path / OLD)

    apply_step(plan, tmp_path)

    assert not (tmp_path / OLD).exists()
    moved = {p.name: p.read_bytes() for p in (tmp_path / "tiers").iterdir()}
    assert moved == {p.name: p.read_bytes() for p in source.iterdir()}
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []


def test_files_join_the_logins_tiers_already_holds(tmp_path: Path) -> None:
    _write(tmp_path / OLD / "admin.yml")
    _write(tmp_path / "tiers" / "readonly.yml")

    apply_step(plan, tmp_path)

    assert _files(tmp_path) == ["tiers/admin.yml", "tiers/readonly.yml"]


def test_a_clash_leaves_both_files_and_moves_the_rest(tmp_path: Path) -> None:
    _write(tmp_path / OLD / "readonly.yml", "old: 1\n")
    _write(tmp_path / OLD / "admin.yml")
    _write(tmp_path / "tiers" / "readonly.yml", "new: 1\n")

    apply_step(plan, tmp_path)

    assert (tmp_path / OLD / "readonly.yml").read_text(encoding="utf-8") == "old: 1\n"
    assert (tmp_path / "tiers" / "readonly.yml").read_text(encoding="utf-8") == "new: 1\n"
    assert (tmp_path / "tiers" / "admin.yml").is_file()
    (sentence,) = remaining(tmp_path)
    assert f"`{OLD}/readonly.yml` and `tiers/readonly.yml` both exist" in sentence


@pytest.mark.parametrize("name", ["README.md", "admin.yaml"])
def test_a_file_that_is_no_login_is_named_not_moved_into_tiers(tmp_path: Path, name: str) -> None:
    _write(tmp_path / OLD / name)
    _write(tmp_path / OLD / "readonly.yml")

    apply_step(plan, tmp_path)

    assert _files(tmp_path) == [f"{OLD}/{name}", "tiers/readonly.yml"]
    (sentence,) = remaining(tmp_path)
    assert sentence.startswith(f"`{OLD}/{name}` is not a login file")


@pytest.mark.parametrize("held", [OLD, "tiers"])
@pytest.mark.parametrize("git_is_a_file", [True, False], ids=["submodule", "clone"])
def test_a_directory_in_another_git_repository_is_left_and_named(
    tmp_path: Path, held: str, git_is_a_file: bool
) -> None:
    _write(tmp_path / OLD / "readonly.yml")
    _write(tmp_path / "tiers" / "admin.yml")
    if git_is_a_file:
        _write(tmp_path / held / ".git", "gitdir: ../.git/modules/x\n")
    else:
        (tmp_path / held / ".git").mkdir()

    assert plan(tmp_path) == {}
    (sentence,) = remaining(tmp_path)
    assert (
        "is a separate git repository" in sentence
        if held == OLD
        else "move it to `tiers/readonly.yml`" in sentence
    )


def test_a_linked_directory_is_left_and_named(tmp_path: Path) -> None:
    _write(tmp_path / "tiers" / "readonly.yml")
    (tmp_path / OLD).symlink_to("tiers")

    assert plan(tmp_path) == {}
    (sentence,) = remaining(tmp_path)
    assert sentence.startswith(f"`{OLD}` is a link")


def test_a_linked_tiers_takes_no_file(tmp_path: Path) -> None:
    _write(tmp_path / OLD / "readonly.yml")
    (tmp_path / "logins").mkdir()
    (tmp_path / "tiers").symlink_to("logins")

    assert plan(tmp_path) == {}
    assert len(remaining(tmp_path)) == 1


def test_a_login_that_is_a_link_moves_as_the_link(tmp_path: Path) -> None:
    _write(tmp_path / "shared.yml")
    (tmp_path / OLD).mkdir()
    (tmp_path / OLD / "readonly.yml").symlink_to("../shared.yml")

    apply_step(plan, tmp_path)

    link = tmp_path / "tiers" / "readonly.yml"
    assert link.is_symlink()
    assert link.read_text(encoding="utf-8") == LOGIN


def test_a_dangling_login_link_is_left_and_named(tmp_path: Path) -> None:
    (tmp_path / OLD).mkdir()
    (tmp_path / OLD / "readonly.yml").symlink_to("gone.yml")

    assert plan(tmp_path) == {}
    assert len(remaining(tmp_path)) == 1


def test_a_finder_file_never_keeps_the_directory(tmp_path: Path) -> None:
    _write(tmp_path / OLD / ".DS_Store", "x")
    _write(tmp_path / OLD / "readonly.yml")
    _write(tmp_path / "tiers" / ".DS_Store", "y")

    apply_step(plan, tmp_path)

    assert _files(tmp_path) == ["tiers/.DS_Store", "tiers/readonly.yml"]
    assert remaining(tmp_path) == []


def test_an_empty_directory_and_a_tree_without_one_have_no_work(tmp_path: Path) -> None:
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []
    (tmp_path / OLD).mkdir()
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []
