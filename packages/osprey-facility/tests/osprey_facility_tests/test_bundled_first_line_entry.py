"""The entry that gives imported files the first line the facility import writes today.

The former line counts where a file's header sits and nowhere else, and only
its own characters change. Trees holding a link or another git repository are
made here, because no checked-in example can hold them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.layers import HEADER, LAYER_ROOT
from osprey_facility.ledger import (
    LedgerEntry,
    apply_plan,
    check_plan,
    load_entry_function,
    load_ledger,
    verify_examples,
)
from osprey_facility_tests._entry_trees import write_file

FORMER = "# Seeded once by the mml import; edit this file by hand."

plan = load_entry_function(FACILITY_ENTRIES / "020-bundled-file-first-line" / "step.py", "plan")


def _run(root: Path) -> None:
    """Apply the step under the engine's rules; it then finds no more work."""
    apply_plan(check_plan(plan(root), root))
    assert plan(root) == {}


def _entry() -> LedgerEntry:
    entries, problems = load_ledger(FACILITY_ENTRIES, "facility")
    assert problems == []
    [entry] = [entry for entry in entries if entry.slug == "bundled-file-first-line"]
    return entry


def test_the_entry_examples_hold() -> None:
    entry = _entry()
    assert (entry.format, entry.kind, entry.warn_from) == (20, "automatic", None)
    assert verify_examples(entry) == []


def test_the_note_states_both_lines_and_what_is_left() -> None:
    note = _entry().note
    assert FORMER in note
    assert HEADER in note
    assert "another git repository" in note


@pytest.mark.parametrize(
    "rel",
    [
        "identity.yaml",
        "limits.yaml",
        "simulation/behaviours.yaml",
        "simulation/measurement/ring.yaml",
        "simulation/scenarios/readout.yaml",
        "vocabulary/classes.yaml",
        "records/notes.yml",
        "knowledge/page.md",
        "records/.draft.yaml",
        "records/imported/kept.yaml",
        "records/index.md",
    ],
)
def test_a_file_under_the_former_line_opens_with_the_one_written_today(
    tmp_path: Path, rel: str
) -> None:
    path = write_file(tmp_path, rel, f"{FORMER}\n# Kept.\nkey: 1  # also kept\n")
    _run(tmp_path)
    assert path.read_bytes() == f"{HEADER}\n# Kept.\nkey: 1  # also kept\n".encode()


@pytest.mark.parametrize("end", ["\n", "\r\n", "\r", ""])
@pytest.mark.parametrize("opening", ["", "---"])
def test_the_line_keeps_its_ending(tmp_path: Path, end: str, opening: str) -> None:
    before = opening + (end or "\n") if opening else ""
    path = write_file(tmp_path, "knowledge/page.md", f"{before}{FORMER}{end}")
    _run(tmp_path)
    assert path.read_bytes() == f"{before}{HEADER}{end}".encode()


@pytest.mark.parametrize("rest", [b"a: [unclosed\n", b"name: \xff\xfe\n", b"a: 1\x0cb\r\n\n"])
def test_a_file_that_does_not_read_as_yaml_keeps_its_other_bytes(
    tmp_path: Path, rest: bytes
) -> None:
    path = write_file(tmp_path, "limits.yaml", f"{FORMER}\n".encode() + rest)
    _run(tmp_path)
    assert path.read_bytes() == f"{HEADER}\n".encode() + rest


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        ("limits.yaml", f"{HEADER}\nkey: 1\n"),
        ("limits.yaml", f"# Ours.\n{FORMER}\n"),
        ("limits.yaml", f"---\n{FORMER}\n"),
        ("limits.yaml", f"\n{FORMER}\n"),
        ("limits.yaml", f"\ufeff{FORMER}\n"),
        ("limits.yaml", f" {FORMER}\n"),
        ("limits.yaml", f"{FORMER} \n"),
        ("limits.yaml", f"{FORMER} Checked.\n"),
        ("limits.yaml", f"{FORMER}\x0c\n"),
        ("limits.yaml", f"{FORMER}\u2028\n"),
        ("limits.yaml", FORMER.replace("mml", "pyaml") + "\n"),
        ("limits.yaml", ""),
        ("knowledge/page.md", f"--- \n{FORMER}\n"),
        ("knowledge/page.md", f"---\n\n{FORMER}\n"),
        ("knowledge/page.md", f"---\ntitle: A page\n{FORMER}\n---\n"),
        ("knowledge/page.md", f"# A page\n{FORMER}\n"),
    ],
)
def test_the_line_counts_only_whole_and_where_a_header_sits(
    tmp_path: Path, rel: str, text: str
) -> None:
    write_file(tmp_path, rel, text)
    assert plan(tmp_path) == {}


@pytest.mark.parametrize(
    "rel",
    [
        f"{LAYER_ROOT}/mml/channels.yaml",
        f"{LAYER_ROOT}/mml/mapping.yaml",
        "knowledge/index.md",
        "knowledge/devices/index.md",
        "simulation/decks/ring.json",
        "simulation/decks/ring.txt",
        ".git/config.yaml",
    ],
)
def test_a_file_whose_first_line_proves_nothing_is_left(tmp_path: Path, rel: str) -> None:
    write_file(tmp_path, rel, f"{FORMER}\nkey: 1\n")
    assert plan(tmp_path) == {}


@pytest.mark.parametrize("through", ["file", "directory"])
def test_a_file_reached_through_a_link_is_named(tmp_path: Path, through: str) -> None:
    root = tmp_path / "facility"
    root.mkdir()
    elsewhere = write_file(tmp_path, "elsewhere/limits.yaml", f"{FORMER}\nkey: 1\n")
    if through == "file":
        (root / "limits.yaml").symlink_to(elsewhere)
    else:
        (root / "records").symlink_to(elsewhere.parent, target_is_directory=True)
    named = "limits.yaml" if through == "file" else "records/limits.yaml"
    with pytest.raises(ValueError, match=f"^`{named}` opens with .* through a symbolic link"):
        plan(root)
    write_file(tmp_path, "elsewhere/limits.yaml", f"{HEADER}\nkey: 1\n")
    assert plan(root) == {}


def test_a_link_to_a_file_of_the_tree_leaves_the_file_itself_to_the_step(tmp_path: Path) -> None:
    write_file(tmp_path, "limits.yaml", f"{HEADER}\n")
    (tmp_path / "again").symlink_to(tmp_path, target_is_directory=True)
    assert plan(tmp_path) == {}


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_a_file_in_another_git_repository_is_left(tmp_path: Path, kind: str) -> None:
    write_file(tmp_path, "knowledge/manual/deep/page.md", f"{FORMER}\n")
    git = tmp_path / "knowledge" / "manual" / ".git"
    if kind == "file":
        git.write_text("gitdir: ../../.git/modules/manual\n", encoding="utf-8")
    else:
        git.mkdir()
    assert plan(tmp_path) == {}


def test_a_tree_that_is_a_repository_of_its_own_is_upgraded(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    write_file(tmp_path, "limits.yaml", f"{FORMER}\n")
    assert plan(tmp_path) == {"limits.yaml": f"{HEADER}\n".encode()}


def test_an_empty_or_missing_tree_has_no_work(tmp_path: Path) -> None:
    assert plan(tmp_path) == {}
    assert plan(tmp_path / "none") == {}
