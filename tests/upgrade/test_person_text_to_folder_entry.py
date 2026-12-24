"""The entries moving each person's own text into that person's folder.

The entries' own examples cover the plain cases. These cover what a checked-in
example cannot hold (a link, a git repository inside the tree), run the move on
a whole deployment, and hold the guided entry to naming whatever the automatic
one leaves.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function
from tests.fixtures.lifecycle_repo import build_exemplar_repo
from tests.upgrade.entry_steps import apply_step

TEXT = b"Alice reads every current in milliamperes.\r\n"
OTHER = b"Newer words.\n"

plan = load_entry_function(DEPLOYMENT_ENTRIES / "017-person-text-to-folder" / "step.py", "plan")
remaining = load_entry_function(
    DEPLOYMENT_ENTRIES / "027-person-text-to-folder-by-hand" / "check.py", "remaining"
)


def _write(path: Path, data: bytes = TEXT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A deployment where alice has a person file and text in the retired place."""
    _write(tmp_path / "users" / "alice.yml", b"skills: []\n")
    _write(tmp_path / "agent" / "context" / "alice.md")
    return tmp_path


def _flat(root: Path) -> Path:
    return root / "agent" / "context" / "alice.md"


def _slot(root: Path) -> Path:
    return root / "agent" / "context" / "alice" / "extra.md"


def test_a_persons_flat_text_moves_to_her_own_folder(tmp_path: Path) -> None:
    root = build_exemplar_repo(tmp_path / "als-exemplar")
    _write(root / "users" / "alice.yml", b"skills: []\n")
    _write(_flat(root))

    apply_step(plan, root)

    assert not _flat(root).exists()
    assert _slot(root).read_bytes() == TEXT
    assert plan(root) == {}
    assert remaining(root) == []


def test_the_same_text_already_in_the_folder_takes_the_moves_place(root: Path) -> None:
    _write(_slot(root))

    apply_step(plan, root)

    assert not _flat(root).exists()
    assert _slot(root).read_bytes() == TEXT
    assert remaining(root) == []


@pytest.mark.parametrize("held", [OTHER, b""], ids=["other", "empty"])
def test_other_text_in_the_folder_is_left_to_merge_by_hand(root: Path, held: bytes) -> None:
    _write(_slot(root), held)

    assert plan(root) == {}
    (sentence,) = remaining(root)
    assert "`agent/context/alice.md` and `agent/context/alice/extra.md` both exist" in sentence


def test_text_for_a_name_without_a_person_file_is_neither_moved_nor_listed(root: Path) -> None:
    (root / "users" / "alice.yml").unlink()

    assert plan(root) == {}
    assert remaining(root) == []


def test_the_shared_text_and_hidden_files_are_nobodys(root: Path) -> None:
    _flat(root).unlink()
    for name in ("base", ".alice"):
        _write(root / "users" / f"{name}.yml", b"skills: []\n")
        _write(root / "agent" / "context" / f"{name}.md")

    assert plan(root) == {}
    assert remaining(root) == []


def test_each_person_is_decided_alone(root: Path) -> None:
    _write(_slot(root), OTHER)
    _write(root / "users" / "bob.yml", b"skills: []\n")
    _write(root / "agent" / "context" / "bob.md")

    apply_step(plan, root)

    assert (root / "agent" / "context" / "bob" / "extra.md").read_bytes() == TEXT
    assert _flat(root).read_bytes() == TEXT
    assert _slot(root).read_bytes() == OTHER
    assert len(remaining(root)) == 1


def test_a_linked_text_arrives_as_a_file_holding_it(root: Path) -> None:
    notes = _write(root / "agent" / "notes.md")
    _flat(root).unlink()
    _flat(root).symlink_to("../notes.md")

    apply_step(plan, root)

    assert not _flat(root).is_symlink()
    assert not _slot(root).is_symlink()
    assert _slot(root).read_bytes() == TEXT
    assert notes.read_bytes() == TEXT
    assert remaining(root) == []


def test_a_slot_linking_back_to_the_old_file_never_loses_the_text(root: Path) -> None:
    _slot(root).parent.mkdir()
    _slot(root).symlink_to("../alice.md")

    assert plan(root) == {}
    assert len(remaining(root)) == 1


def test_a_link_to_nothing_is_left_and_named(root: Path) -> None:
    _flat(root).unlink()
    _flat(root).symlink_to("gone.md")

    assert plan(root) == {}
    assert len(remaining(root)) == 1


def test_a_plain_file_or_link_in_the_folders_place_is_left_and_named(root: Path) -> None:
    folder = _write(root / "agent" / "context" / "alice")
    assert plan(root) == {}
    assert len(remaining(root)) == 1

    folder.unlink()
    (root / "elsewhere").mkdir()
    folder.symlink_to("../../elsewhere")
    assert plan(root) == {}
    (sentence,) = remaining(root)
    assert "is still in the retired place" in sentence


@pytest.mark.parametrize("held", ["agent", "agent/context", "agent/context/alice"])
def test_a_directory_in_another_git_repository_is_left_and_named(root: Path, held: str) -> None:
    _write(root / held / ".git", b"gitdir: ../.git/modules/x\n")

    assert plan(root) == {}
    assert len(remaining(root)) == 1


def test_a_linked_context_directory_is_left_and_named(root: Path) -> None:
    (root / "agent" / "context").rename(root / "texts")
    (root / "agent" / "context").symlink_to("../texts")

    assert plan(root) == {}
    assert len(remaining(root)) == 1


def test_a_deployment_without_texts_or_person_files_has_no_work(tmp_path: Path) -> None:
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []
    _write(_flat(tmp_path))
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []
