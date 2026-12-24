"""The entries that bring the behaviours file and its keys to their current names.

``behaviours-file`` renames ``simulation/seeds.yaml`` and ``behaviours-keys``
renames ``nominal`` to ``start``; what either leaves, its by-hand entry names.
Trees holding a link or another git repository are made here, because no
checked-in example can hold them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey_facility import source_tree
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import (
    apply_plan,
    check_plan,
    load_entry_function,
    load_ledger,
    verify_examples,
)
from osprey_facility.sources import load_sources

SEEDS = "simulation/seeds.yaml"
BEHAVIOURS = "simulation/behaviours.yaml"
CHANNELS = "records/channels.yaml"

plan_file = load_entry_function(FACILITY_ENTRIES / "005-behaviours-file" / "step.py", "plan")
file_left = load_entry_function(
    FACILITY_ENTRIES / "006-behaviours-file-by-hand" / "check.py", "remaining"
)
plan_keys = load_entry_function(FACILITY_ENTRIES / "007-behaviours-keys" / "step.py", "plan")
keys_left = load_entry_function(
    FACILITY_ENTRIES / "010-behaviours-keys-by-hand" / "check.py", "remaining"
)


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def _run(plan, root: Path) -> None:
    """Apply *plan* to *root* under the engine's rules; it then finds no more work."""
    apply_plan(check_plan(plan(root), root))
    assert plan(root) == {}


def _renamed(root: Path, text: str, rel: str = BEHAVIOURS) -> str:
    path = _write(root, rel, text)
    _run(plan_keys, root)
    return path.read_bytes().decode("utf-8")


@pytest.mark.parametrize(
    ("number", "slug", "kind"),
    [
        (5, "behaviours-file", "automatic"),
        (6, "behaviours-file-by-hand", "guided"),
        (7, "behaviours-keys", "automatic"),
        (10, "behaviours-keys-by-hand", "guided"),
    ],
)
def test_the_entry_examples_hold(number: int, slug: str, kind: str) -> None:
    entries, _problems = load_ledger(FACILITY_ENTRIES, "facility")
    [entry] = [e for e in entries if e.slug == slug]
    assert (entry.format, entry.kind) == (number, kind)
    assert verify_examples(entry) == []


def test_the_upgraded_tree_reads_as_each_channels_behaviour(tmp_path: Path) -> None:
    _write(tmp_path, SEEDS, "SR:X:\n  nominal: 1.5\n")

    _run(plan_file, tmp_path)
    _run(plan_keys, tmp_path)

    assert source_tree.path("behaviours") == BEHAVIOURS
    loaded = load_sources(tmp_path)
    assert loaded.errors == []
    assert loaded.sources.seeds == {"SR:X": {"start": 1.5}}
    assert file_left(tmp_path) == keys_left(tmp_path) == []


# -- the file -------------------------------------------------------------------


def test_the_file_moves_with_its_bytes(tmp_path: Path) -> None:
    text = "# mine\r\nSR:X: {nominal: 1.0}"
    _write(tmp_path, SEEDS, text)

    assert plan_file(tmp_path) == {BEHAVIOURS: SEEDS}
    _run(plan_file, tmp_path)

    assert (tmp_path / BEHAVIOURS).read_bytes() == text.encode()
    assert not (tmp_path / SEEDS).exists()


def test_a_link_at_the_old_path_moves_as_the_link(tmp_path: Path) -> None:
    shared = _write(tmp_path, "shared.yaml", "SR:X: {start: 1.0}\n")
    (tmp_path / "simulation").mkdir()
    (tmp_path / SEEDS).symlink_to("../shared.yaml")

    _run(plan_file, tmp_path)

    assert (tmp_path / BEHAVIOURS).is_symlink()
    assert (tmp_path / BEHAVIOURS).read_bytes() == shared.read_bytes()


def test_a_file_at_both_paths_is_left_and_named(tmp_path: Path) -> None:
    _write(tmp_path, SEEDS, "SR:X: {nominal: 1.0}\n")
    _write(tmp_path, BEHAVIOURS, "SR:X: {start: 1.0}\n")

    assert plan_file(tmp_path) == {}
    [left] = file_left(tmp_path)
    assert SEEDS in left and BEHAVIOURS in left and "both exist" in left


@pytest.mark.parametrize("held", ["another-repository", "link", "directory"])
def test_a_file_the_step_cannot_move_is_left_and_named(tmp_path: Path, held: str) -> None:
    root = tmp_path / "facility"
    root.mkdir()
    if held == "link":
        _write(tmp_path, "elsewhere/seeds.yaml", "SR:X: {nominal: 1.0}\n")
        (root / "simulation").symlink_to(tmp_path / "elsewhere")
    elif held == "directory":
        _write(root, f"{SEEDS}/a.yaml", "SR:X: {nominal: 1.0}\n")
    else:
        _write(root, SEEDS, "SR:X: {nominal: 1.0}\n")
        _write(root, "simulation/.git", "gitdir: elsewhere\n")

    assert plan_file(root) == {}
    [left] = file_left(root)
    assert SEEDS in left and BEHAVIOURS in left


# -- the keys -------------------------------------------------------------------


def test_only_a_behaviours_own_key_is_renamed(tmp_path: Path) -> None:
    """An address, a value, a comment or a nested key that holds the word is left alone."""
    before = (
        "SR:X:\n  nominal: 1.0  # nominal: 1\n"
        "SR:Y: {nominal: 2.0, noise: {nominal: 0.1}}\n"
        "SR:nominal:Z:\n  start: 'a, nominal: b'\n"
        "nominal:\n  start: 3.0\n"
    )
    assert _renamed(tmp_path, before) == (
        "SR:X:\n  start: 1.0  # nominal: 1\n"
        "SR:Y: {start: 2.0, noise: {nominal: 0.1}}\n"
        "SR:nominal:Z:\n  start: 'a, nominal: b'\n"
        "nominal:\n  start: 3.0\n"
    )
    assert keys_left(tmp_path) == []


def test_a_channel_records_simulation_is_renamed_and_nothing_else_in_it(tmp_path: Path) -> None:
    before = (
        "- id: SR:V\n  nominal: other\n  simulation:\n    nominal: 4.0\n"
        "- {id: SR:U, simulation: {nominal: 5.0}}\n- id: SR:T\n"
    )
    assert _renamed(tmp_path, before, CHANNELS) == (
        "- id: SR:V\n  nominal: other\n  simulation:\n    start: 4.0\n"
        "- {id: SR:U, simulation: {start: 5.0}}\n- id: SR:T\n"
    )
    assert keys_left(tmp_path) == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param("A: {nominal: 1}\r\nB: {}\r\n", "A: {start: 1}\r\nB: {}\r\n", id="crlf"),
        pytest.param("\ufeffA:\n  nominal: 1", "\ufeffA:\n  start: 1", id="bom-no-final-newline"),
        pytest.param("A: {'nominal': 1}\n", "A: {'start': 1}\n", id="single-quotes"),
        pytest.param('A: {"nominal":1}\n', 'A: {"start":1}\n', id="double-quotes"),
        pytest.param("A:\n  nominal : 1\n", "A:\n  start : 1\n", id="space-before-the-colon"),
        pytest.param("A:\n  nominal:\n  - 1\n", "A:\n  start:\n  - 1\n", id="waveform"),
        pytest.param(
            "Ä: &a {nominal: 1}\nB: *a\n", "Ä: &a {start: 1}\nB: *a\n", id="aliased-behaviour"
        ),
    ],
)
def test_the_key_is_renamed_in_place(tmp_path: Path, before: str, after: str) -> None:
    assert _renamed(tmp_path, before) == after
    assert keys_left(tmp_path) == []


@pytest.mark.parametrize(
    ("text", "says"),
    [
        pytest.param("A: {nominal: 1, start: 2}\n", ["both"], id="both-keys"),
        pytest.param("A: {nominal: 1, nominal: 2}\n", ["rename", "rename"], id="twice"),
        pytest.param("A: {&k nominal: 1}\n", ["rename"], id="anchored-key"),
        pytest.param("A: {<<: {nominal: 1}}\n", ["rename"], id="merged-in"),
        pytest.param("A: {<<: [{nominal: 1}], start: 2}\n", ["both"], id="merged-in-both"),
    ],
)
def test_a_key_the_step_leaves_is_named(tmp_path: Path, text: str, says: list[str]) -> None:
    assert _renamed(tmp_path, text) == text
    left = keys_left(tmp_path)
    assert len(left) == len(says)
    for sentence, word in zip(left, says, strict=True):
        assert sentence.startswith(f"`{BEHAVIOURS}` line 1: `A` states")
        assert word in sentence


@pytest.mark.parametrize("rel", [BEHAVIOURS, CHANNELS])
@pytest.mark.parametrize("held", ["file-link", "directory-link", "another-repository"])
def test_a_file_that_is_not_this_repositorys_is_named_not_rewritten(
    tmp_path: Path, rel: str, held: str
) -> None:
    text = (
        "SR:X: {nominal: 1.0}\n"
        if rel == BEHAVIOURS
        else "- {id: SR:X, simulation: {nominal: 1.0}}\n"
    )
    root = tmp_path / "facility"
    folder, name = rel.split("/")
    root.mkdir()
    if held == "another-repository":
        target = _write(root, rel, text)
        (root / folder / ".git").mkdir()
    else:
        target = _write(tmp_path, f"elsewhere/{name}", text)
        if held == "directory-link":
            (root / folder).symlink_to(target.parent)
        else:
            (root / folder).mkdir()
            (root / rel).symlink_to(target)

    assert plan_keys(root) == {}
    assert target.read_text(encoding="utf-8") == text
    [left] = keys_left(root)
    assert left.startswith(f"`{rel}` line 1: `SR:X` states `nominal`")


@pytest.mark.parametrize(
    "text", ["", "- nominal: 1\n", "nominal: 1\n", "A: [nominal: 1\n", "A: {nominal: }}\n"]
)
def test_a_file_of_another_shape_is_left_alone(tmp_path: Path, text: str) -> None:
    assert _renamed(tmp_path, text) == text
    assert keys_left(tmp_path) == []


def test_one_file_that_does_not_parse_does_not_keep_the_other(tmp_path: Path) -> None:
    (tmp_path / "simulation").mkdir()
    (tmp_path / BEHAVIOURS).write_bytes(b"A: {nominal: \xff}\n")
    _write(tmp_path, CHANNELS, "- {id: A, simulation: {nominal: 1}}\n")

    assert plan_keys(tmp_path) == {CHANNELS: b"- {id: A, simulation: {start: 1}}\n"}
