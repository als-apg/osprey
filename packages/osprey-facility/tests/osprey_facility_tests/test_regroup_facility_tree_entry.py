"""The automatic facility regroup: what its step moves and rewrites, and what it leaves.

Every plan is held to the engine's rules and applied to a tree under
``tmp_path``, then the step runs again and finds nothing. What it leaves, the
by-hand entry names. Trees holding another git repository or a link are made
here, because no checked-in example can hold them.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import load_entry_function
from osprey_facility_tests._entry_trees import apply_step, write_files

plan = load_entry_function(FACILITY_ENTRIES / "002-regroup-facility-tree" / "step.py", "plan")
remaining = load_entry_function(
    FACILITY_ENTRIES / "003-regroup-facility-tree-by-hand" / "check.py", "remaining"
)

#: The regroup's moves, written out so the test does not read them from the entry.
MOVES = [
    ("classes.yaml", "vocabulary/classes.yaml"),
    ("signals.yaml", "vocabulary/signals.yaml"),
    ("models.yaml", "simulation/models.yaml"),
    ("seeds.yaml", "simulation/seeds.yaml"),
    ("fixes.yaml", "provenance/fixes.yaml"),
    ("documents.yaml", "provenance/documents.yaml"),
    ("policy.yaml", "provenance/policy.yaml"),
    ("scenarios", "simulation/scenarios"),
    ("measurement", "simulation/measurement"),
    ("decks", "simulation/decks"),
    ("benchmarks/cross_paradigm/queries", "benchmarks/channel_finder"),
]

_MODELS = (
    "# One model per lattice deck.\r\n"
    "- name: SR   # the storage ring\r\n"
    "  deck: decks/sr.json   # exported from the lattice\r\n"
    "  settings: {deck: decks/inner.json}\r\n"
    "- deck: 'decks/br.json'\r\n"
    '- {name: BTS, deck: "decks/bts.json"}  # transfer line\r\n'
    "- deck: elsewhere/decks/x.json\r\n"
)
_NEW_MODELS = (
    _MODELS.replace("deck: decks/sr", "deck: simulation/decks/sr")
    .replace("'decks/", "'simulation/decks/")
    .replace('"decks/', '"simulation/decks/')
)


def _files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): (
            f"-> {os.readlink(path)}" if path.is_symlink() else path.read_bytes().decode()
        )
        for path in sorted(root.rglob("*"))
        if (path.is_symlink() or path.is_file()) and ".git" not in path.relative_to(root).parts
    }


def _upgrade(root: Path) -> dict[str, str]:
    """Apply the step to *root*, prove a second run plans nothing, and list the files."""
    apply_step(plan, root)
    return _files(root)


def _git_repository(path: Path) -> None:
    (path / ".git").mkdir(parents=True)


@pytest.mark.parametrize(("old", "new"), MOVES)
def test_each_move_is_made(tmp_path: Path, old: str, new: str) -> None:
    inner = "" if old.endswith(".yaml") else "/a/b.yaml"
    root = write_files(tmp_path / "tree", {f"{old}{inner}": "[]\n"})
    assert _upgrade(root) == {f"{new}{inner}": "[]\n"}


def test_deck_values_change_in_place_and_every_other_byte_stays(tmp_path: Path) -> None:
    root = write_files(tmp_path / "tree", {"models.yaml": _MODELS, "decks/sr.json": "{}\n"})
    assert _upgrade(root) == {
        "simulation/models.yaml": _NEW_MODELS,
        "simulation/decks/sr.json": "{}\n",
    }


def test_deck_values_change_in_a_models_file_already_moved(tmp_path: Path) -> None:
    root = write_files(tmp_path / "tree", {"simulation/models.yaml": _MODELS})
    assert plan(root) == {"simulation/models.yaml": _NEW_MODELS.encode()}


@pytest.mark.parametrize("text", ["deck: decks/a.json\n", "- deck: decks/a.json\n  x: [\n", ""])
def test_a_models_file_that_is_no_list_moves_as_it_is(tmp_path: Path, text: str) -> None:
    root = write_files(tmp_path / "tree", {"models.yaml": text})
    assert _upgrade(root) == {"simulation/models.yaml": text}


def test_a_directory_merges_into_its_new_path_file_by_file(tmp_path: Path) -> None:
    root = write_files(
        tmp_path / "tree",
        {
            "scenarios/a.yaml": "a\n",
            "scenarios/.keep": "",
            "scenarios/.DS_Store": "finder\n",
            "simulation/scenarios/b.yaml": "b\n",
        },
    )
    assert set(_upgrade(root)) == {
        "simulation/scenarios/.keep",
        "simulation/scenarios/a.yaml",
        "simulation/scenarios/b.yaml",
    }
    assert not (root / "scenarios").exists()


def test_a_directory_holding_only_hidden_files_is_no_old_path(tmp_path: Path) -> None:
    root = write_files(tmp_path / "tree", {"decks/.keep": "", "scenarios/.cache/x.yaml": "x\n"})
    assert plan(root) == {}
    assert remaining(root) == []


def test_a_clash_stays_with_every_value_naming_it(tmp_path: Path) -> None:
    root = write_files(
        tmp_path / "tree",
        {
            "classes.yaml": "old\n",
            "vocabulary/classes.yaml": "new\n",
            "models.yaml": _MODELS,
            "decks/sr.json": "old\n",
            "decks/bts.json": "{}\n",
            "simulation/decks/sr.json": "new\n",
        },
    )
    files = _upgrade(root)
    assert files["classes.yaml"] == files["decks/sr.json"] == "old\n"
    assert files["vocabulary/classes.yaml"] == files["simulation/decks/sr.json"] == "new\n"
    assert files["simulation/decks/bts.json"] == "{}\n"
    assert files["simulation/models.yaml"] == _NEW_MODELS.replace(
        "deck: simulation/decks/sr", "deck: decks/sr"
    )
    assert [sentence.split("`")[1] for sentence in remaining(root)] == [
        "classes.yaml",
        "decks/sr.json",
        "simulation/models.yaml",
    ]


@pytest.mark.parametrize("nested", ["decks", "decks/shared/lattices"])
def test_a_directory_holding_another_repository_stays_whole(tmp_path: Path, nested: str) -> None:
    root = write_files(
        tmp_path / "tree",
        {"models.yaml": _MODELS, "decks/sr.json": "{}\n", "scenarios/a.yaml": "a\n"},
    )
    _git_repository(root / nested)
    files = _upgrade(root)
    assert files["decks/sr.json"] == "{}\n"
    assert files["simulation/models.yaml"] == _MODELS
    assert "simulation/scenarios/a.yaml" in files
    left = remaining(root)
    assert f"`{nested}` is another git repository; move it to `simulation/decks`" in left[0]
    assert len(left) == 4


def test_nothing_moves_into_another_repository(tmp_path: Path) -> None:
    root = write_files(tmp_path / "tree", {"classes.yaml": "x\n", "seeds.yaml": "x\n"})
    _git_repository(root / "simulation")
    assert set(_upgrade(root)) == {"vocabulary/classes.yaml", "seeds.yaml"}


def test_a_relative_link_that_would_lose_its_target_stays(tmp_path: Path) -> None:
    root = write_files(tmp_path / "tree", {"decks/a.json": "{}\n", "records/b.json": "{}\n"})
    (root / "decks" / "b.json").symlink_to("../records/b.json")
    (root / "scenarios").symlink_to("records")
    files = _upgrade(root)
    assert files["decks/b.json"] == "-> ../records/b.json"
    assert files["scenarios"] == "-> records"
    assert "simulation/decks/a.json" in files
    assert len(remaining(root)) == 2


def test_an_old_and_a_new_models_file_both_stay_and_are_named(tmp_path: Path) -> None:
    text = "- name: SR\n  engine: pyat\n"
    root = write_files(tmp_path / "tree", {"models.yaml": text, "simulation/models.yaml": text})
    assert plan(root) == {}
    assert remaining(root) == [
        "`models.yaml` and `simulation/models.yaml` both exist; keep the one you mean at "
        "`simulation/models.yaml` and delete `models.yaml`"
    ]


def test_imported_layers_are_never_examined(tmp_path: Path) -> None:
    root = write_files(
        tmp_path / "tree",
        {
            "imported/mml/models.yaml": "- name: SR\n  deck: decks/SR.json\n",
            "imported/mml/decks/SR.json": "x\n",
            "imported/mml/scenarios/a.yaml": "x\n",
        },
    )
    assert plan(root) == {}
    assert remaining(root) == []


@pytest.mark.parametrize(
    ("files", "clash"),
    [
        pytest.param(
            {"classes.yaml": "x\n", "vocabulary/classes.yaml/inner": "x\n"},
            ("classes.yaml", "vocabulary/classes.yaml"),
            id="a-file-onto-a-directory",
        ),
        pytest.param(
            {"scenarios/a.yaml": "x\n", "simulation/scenarios": "a file\n"},
            ("scenarios", "simulation/scenarios"),
            id="a-directory-onto-a-file",
        ),
    ],
)
def test_two_kinds_at_one_place_stay_and_are_named(
    tmp_path: Path, files: dict[str, str], clash: tuple[str, str]
) -> None:
    root = write_files(tmp_path / "tree", files)
    assert plan(root) == {}
    [sentence] = remaining(root)
    assert sentence.startswith("`{}` and `{}` both exist".format(*clash))


def test_a_file_where_a_merged_directory_is_needed_holds_back_only_what_lies_below(
    tmp_path: Path,
) -> None:
    held = {"scenarios/sub/a.yaml": "a\n", "scenarios/sub/deeper/b.yaml": "b\n"}
    root = write_files(
        tmp_path / "tree",
        {**held, "scenarios/c.yaml": "c\n", "simulation/scenarios/sub": "a file\n"},
    )
    assert _upgrade(root) == {
        **held,
        "simulation/scenarios/c.yaml": "c\n",
        "simulation/scenarios/sub": "a file\n",
    }
    left = remaining(root)
    assert left and all("scenarios/sub" in sentence for sentence in left), left


@pytest.mark.parametrize(
    "text",
    ["- name: [unclosed\n", "name: SR\n", "", "- just a string\n", "- deck: 3\n"],
    ids=["invalid", "mapping", "empty", "scalar-entry", "non-string-deck"],
)
def test_a_models_file_without_deck_entries_is_left_as_it_is(tmp_path: Path, text: str) -> None:
    root = write_files(tmp_path / "tree", {"simulation/models.yaml": text})
    assert plan(root) == {}
    assert remaining(root) == []


def test_a_deck_a_merge_brings_in_is_respelled_where_it_stands(tmp_path: Path) -> None:
    models = "- {<<: {deck: decks/a.json}, name: A}\n- {<<: {deck: decks/b.json}, deck: x.json, name: B}\n"
    write_files(tmp_path, {"models.yaml": models})
    assert len(remaining(tmp_path)) == 2  # the file, and the deck in force
    apply_step(plan, tmp_path)
    text = (tmp_path / "simulation/models.yaml").read_text(encoding="utf-8")
    assert text == models.replace("decks/a", "simulation/decks/a")
    assert remaining(tmp_path) == []
