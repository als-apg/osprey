"""The retired-layout detector: what an old facility tree still holds.

Old trees are laid out from literal paths here, so a declaration that stops
naming a retired path fails these tests rather than silently shrinking them.
"""

from __future__ import annotations

import dataclasses
import subprocess
from pathlib import Path

import pytest

from osprey_facility.retired import (
    Clash,
    KeyRename,
    LineEdit,
    Move,
    RetiredLayout,
    find_retired,
    move_script,
    place_moves,
)
from osprey_facility_tests._harness import REPO_ROOT

BUNDLED_EXAMPLE = REPO_ROOT / "src/osprey/templates/facilities/example"


def _write(root: Path, relative: str, text: str = "x\n") -> Path:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def test_a_new_layout_tree_holds_nothing_retired(tmp_path: Path) -> None:
    _write(tmp_path, "identity.yaml")
    _write(tmp_path, "vocabulary/classes.yaml")
    _write(tmp_path, "simulation/decks/SR.json")
    _write(tmp_path, "simulation/models.yaml", "- name: SR\n  deck: simulation/decks/SR.json\n")
    _write(tmp_path, "benchmarks/channel_finder/tree_queries.json")

    found = find_retired(tmp_path)

    assert found == RetiredLayout(moves=(), deck_edits=(), clashes=())
    assert found.empty


def test_the_bundled_example_holds_nothing_retired() -> None:
    assert (BUNDLED_EXAMPLE / "identity.yaml").is_file()
    assert find_retired(BUNDLED_EXAMPLE).empty


def test_a_missing_tree_holds_nothing_retired(tmp_path: Path) -> None:
    assert find_retired(tmp_path / "absent").empty


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("classes.yaml", "vocabulary/classes.yaml"),
        ("signals.yaml", "vocabulary/signals.yaml"),
        ("documents.yaml", "provenance/documents.yaml"),
        ("policy.yaml", "provenance/policy.yaml"),
        ("fixes.yaml", "provenance/fixes.yaml"),
        ("seeds.yaml", "simulation/behaviours.yaml"),
    ],
    ids=lambda value: value,
)
def test_a_retired_file_moves_whole(tmp_path: Path, old: str, new: str) -> None:
    _write(tmp_path, old)

    found = find_retired(tmp_path)

    assert found.moves == (Move(root=tmp_path, old=old, new=new, is_dir=False, merge=False),)
    assert not found.empty


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("decks", "simulation/decks"),
        ("measurement", "simulation/measurement"),
        ("scenarios", "simulation/scenarios"),
        ("benchmarks/cross_paradigm/queries", "benchmarks/channel_finder"),
    ],
    ids=lambda value: value,
)
def test_a_retired_directory_moves_whole_when_its_successor_is_absent(
    tmp_path: Path, old: str, new: str
) -> None:
    _write(tmp_path, f"{old}/a.yaml")
    _write(tmp_path, f"{old}/nested/b.yaml")

    found = find_retired(tmp_path)

    assert found.moves == (Move(root=tmp_path, old=old, new=new, is_dir=True, merge=False),)
    assert found.clashes == ()


def test_moves_follow_declaration_order(tmp_path: Path) -> None:
    for old in ("scenarios/s.yaml", "decks/SR.json", "policy.yaml", "classes.yaml"):
        _write(tmp_path, old)

    assert [move.old for move in find_retired(tmp_path).moves] == [
        "classes.yaml",
        "policy.yaml",
        "scenarios",
        "decks",
    ]


def test_a_retired_directory_merges_file_by_file_into_an_existing_successor(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "scenarios/b.yaml")
    _write(tmp_path, "scenarios/a/plot.png")
    _write(tmp_path, "simulation/scenarios/c.yaml")

    found = find_retired(tmp_path)

    assert found.moves == (
        Move(
            root=tmp_path,
            old="scenarios/a/plot.png",
            new="simulation/scenarios/a/plot.png",
            is_dir=False,
            merge=True,
        ),
        Move(
            root=tmp_path,
            old="scenarios/b.yaml",
            new="simulation/scenarios/b.yaml",
            is_dir=False,
            merge=True,
        ),
    )
    assert found.clashes == ()


def test_a_same_named_file_at_both_locations_is_a_clash(tmp_path: Path) -> None:
    _write(tmp_path, "measurement/SR.yaml")
    _write(tmp_path, "measurement/BTS.yaml")
    _write(tmp_path, "simulation/measurement/SR.yaml")

    found = find_retired(tmp_path)

    assert found.clashes == (
        Clash(
            old=tmp_path / "measurement/SR.yaml",
            new=tmp_path / "simulation/measurement/SR.yaml",
        ),
    )
    assert [move.old for move in found.moves] == ["measurement/BTS.yaml"]
    assert not found.empty


def test_an_old_and_a_new_file_both_present_is_a_clash(tmp_path: Path) -> None:
    _write(tmp_path, "classes.yaml")
    _write(tmp_path, "vocabulary/classes.yaml")

    found = find_retired(tmp_path)

    assert found.clashes == (
        Clash(old=tmp_path / "classes.yaml", new=tmp_path / "vocabulary/classes.yaml"),
    )
    assert found.moves == ()


def test_an_old_and_a_new_models_file_both_present_is_a_clash(tmp_path: Path) -> None:
    _write(tmp_path, "models.yaml", "- name: SR\n  engine: pyat\n")
    _write(tmp_path, "simulation/models.yaml", "- name: SR\n  engine: pyat\n")

    found = find_retired(tmp_path)

    assert found.clashes == (
        Clash(old=tmp_path / "models.yaml", new=tmp_path / "simulation/models.yaml"),
    )


def test_an_empty_leftover_directory_is_ignored(tmp_path: Path) -> None:
    (tmp_path / "benchmarks/cross_paradigm").mkdir(parents=True)
    (tmp_path / "decks/sub").mkdir(parents=True)
    _write(tmp_path, "scenarios/.gitkeep")
    _write(tmp_path, "measurement/.cache/SR.yaml")
    _write(tmp_path, ".classes.yaml")

    assert find_retired(tmp_path).empty


def test_hidden_files_are_not_merged(tmp_path: Path) -> None:
    _write(tmp_path, "scenarios/.DS_Store")
    _write(tmp_path, "scenarios/a.yaml")
    _write(tmp_path, "simulation/scenarios/b.yaml")

    assert [move.old for move in find_retired(tmp_path).moves] == ["scenarios/a.yaml"]


def test_deck_values_under_the_retired_prefix_are_edited_at_the_new_models_path(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "models.yaml",
        "# header comment\n"
        "- name: BTS\n"
        "  engine: pyat\n"
        "  deck: decks/BTS.json\n"
        "- deck: 'decks/LTB.json'\n"
        "  name: LTB\n"
        '- {name: SR, deck: "decks/SR.json"}\n'
        "- name: MML\n"
        "  deck: imported/mml/decks/ring.json\n"
        "- name: NODECK\n"
        "  engine: pyat\n"
        "  settings:\n"
        "    deck: decks/not-top-level.json\n",
    )

    found = find_retired(tmp_path)

    new_file = tmp_path / "simulation/models.yaml"
    assert found.deck_edits == (
        LineEdit(file=new_file, line=4, old="decks/BTS.json", new="simulation/decks/BTS.json"),
        LineEdit(file=new_file, line=5, old="decks/LTB.json", new="simulation/decks/LTB.json"),
        LineEdit(file=new_file, line=7, old="decks/SR.json", new="simulation/decks/SR.json"),
    )
    assert found.moves == (
        Move(
            root=tmp_path,
            old="models.yaml",
            new="simulation/models.yaml",
            is_dir=False,
            merge=False,
        ),
    )


def test_deck_values_are_found_in_an_already_moved_models_file(tmp_path: Path) -> None:
    _write(tmp_path, "simulation/models.yaml", "- name: SR\n  deck: decks/SR.json\n")

    found = find_retired(tmp_path)

    assert found.deck_edits == (
        LineEdit(
            file=tmp_path / "simulation/models.yaml",
            line=2,
            old="decks/SR.json",
            new="simulation/decks/SR.json",
        ),
    )
    assert found.moves == ()
    assert not found.empty


@pytest.mark.parametrize(
    "text",
    ["- name: [unclosed\n", "name: SR\n", "", "- just a string\n", "- deck: 3\n"],
    ids=["invalid", "mapping", "empty", "scalar-entry", "non-string-deck"],
)
def test_a_models_file_without_deck_entries_yields_no_edits(tmp_path: Path, text: str) -> None:
    _write(tmp_path, "simulation/models.yaml", text)

    assert find_retired(tmp_path).empty


def test_imported_layers_are_never_examined(tmp_path: Path) -> None:
    _write(tmp_path, "imported/mml/models.yaml", "- name: SR\n  deck: decks/SR.json\n")
    _write(tmp_path, "imported/mml/decks/SR.json")
    _write(tmp_path, "imported/mml/scenarios/a.yaml")

    assert find_retired(tmp_path).empty


def test_content_retired_paths_are_searched_in_the_content_root_when_mounted(
    tmp_path: Path,
) -> None:
    machine = tmp_path / "machine"
    content = tmp_path / "content"
    _write(machine, "benchmarks/cross_paradigm/queries/tree_queries.json")
    _write(content, "benchmarks/cross_paradigm/queries/tree_queries.json")
    _write(content, "classes.yaml")

    found = find_retired(machine, content)

    assert found.moves == (
        Move(
            root=content,
            old="benchmarks/cross_paradigm/queries",
            new="benchmarks/channel_finder",
            is_dir=True,
            merge=False,
        ),
    )


def test_machine_retired_paths_stay_in_the_machine_root_when_mounted(tmp_path: Path) -> None:
    machine = tmp_path / "machine"
    content = tmp_path / "content"
    _write(machine, "decks/SR.json")
    content.mkdir()

    found = find_retired(machine, content)

    assert found.moves == (
        Move(root=machine, old="decks", new="simulation/decks", is_dir=True, merge=False),
    )


def test_the_result_is_frozen(tmp_path: Path) -> None:
    found = find_retired(tmp_path)

    with pytest.raises(dataclasses.FrozenInstanceError):
        found.moves = ()  # type: ignore[misc]


# --- placing moves under any root ---------------------------------------------------------


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param(
            ("old/a.txt", "single.txt"),
            [("old", "group/new", True), ("single.txt", "group/one", False)],
            id="a_path_whose_successor_is_absent",
        ),
        pytest.param(
            (".runtime/state.json", ".env"),
            [(".runtime", "var/runtime", True), (".env", "config/env", False)],
            id="an_explicitly_listed_dot_named_path",
        ),
    ],
)
def test_placement_moves_a_path_whole(
    tmp_path: Path, files: tuple[str, ...], expected: list[tuple[str, str, bool]]
) -> None:
    for file in files:
        _write(tmp_path, file)

    moves, clashes = place_moves(tmp_path, [(old, new) for old, new, _ in expected])

    assert moves == [
        Move(root=tmp_path, old=old, new=new, is_dir=is_dir, merge=False)
        for old, new, is_dir in expected
    ]
    assert clashes == []


def test_placement_merges_per_file_and_clashes_on_overlap(tmp_path: Path) -> None:
    _write(tmp_path, "old/a.txt")
    _write(tmp_path, "old/sub/b.txt")
    _write(tmp_path, "new/a.txt")

    moves, clashes = place_moves(tmp_path, [("old", "new")])

    assert moves == [
        Move(root=tmp_path, old="old/sub/b.txt", new="new/sub/b.txt", is_dir=False, merge=True),
    ]
    assert clashes == [Clash(old=tmp_path / "old/a.txt", new=tmp_path / "new/a.txt")]


def test_placement_ignores_a_path_holding_no_source(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    _write(tmp_path, "hidden/.keep")

    assert place_moves(tmp_path, [("empty", "e"), ("hidden", "h"), ("absent", "a")]) == ([], [])


def test_placement_skips_dot_names_below_the_path_unless_hidden_ones_count(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "old/a.txt")
    _write(tmp_path, "old/.gitkeep")
    _write(tmp_path, "old/.hooks/pre")
    (tmp_path / "new").mkdir()

    plain, _ = place_moves(tmp_path, [("old", "new")])
    hidden, _ = place_moves(tmp_path, [("old", "new")], hidden=True)

    assert [move.old for move in plain] == ["old/a.txt"]
    assert [move.old for move in hidden] == ["old/.gitkeep", "old/.hooks/pre", "old/a.txt"]


def test_placement_counts_a_directory_holding_only_dot_files_when_hidden_ones_count(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "old/.gitkeep")

    moves, _ = place_moves(tmp_path, [("old", "new")], hidden=True)

    assert moves == [Move(root=tmp_path, old="old", new="new", is_dir=True, merge=False)]


def test_a_file_onto_an_existing_path_is_a_clash(tmp_path: Path) -> None:
    _write(tmp_path, "old.txt")
    (tmp_path / "new").mkdir()

    moves, clashes = place_moves(tmp_path, [("old.txt", "new")])

    assert moves == []
    assert clashes == [Clash(old=tmp_path / "old.txt", new=tmp_path / "new")]


@pytest.mark.parametrize(
    ("blocking", "successor"),
    [
        pytest.param("new", "new", id="a_directory_onto_a_file"),
        pytest.param("group", "group/new", id="a_file_where_a_successor_parent_is_expected"),
    ],
)
def test_a_file_in_a_directorys_way_is_a_clash(
    tmp_path: Path, blocking: str, successor: str
) -> None:
    _write(tmp_path, "old/a.txt")
    _write(tmp_path, blocking)

    moves, clashes = place_moves(tmp_path, [("old", successor)])

    assert moves == []
    assert clashes == [Clash(old=tmp_path / "old", new=tmp_path / blocking)]


def test_a_file_where_a_merged_directory_is_expected_is_one_clash(tmp_path: Path) -> None:
    _write(tmp_path, "old/sub/a.txt")
    _write(tmp_path, "old/sub/deeper/b.txt")
    _write(tmp_path, "old/c.txt")
    _write(tmp_path, "new/sub")

    moves, clashes = place_moves(tmp_path, [("old", "new")])

    assert moves == [
        Move(root=tmp_path, old="old/c.txt", new="new/c.txt", is_dir=False, merge=True),
    ]
    assert clashes == [Clash(old=tmp_path / "old/sub", new=tmp_path / "new/sub")]


# --- moves placed against each other ----------------------------------------------------


def test_two_moves_to_one_successor_are_a_clash(tmp_path: Path) -> None:
    _write(tmp_path, "first/a.txt")
    _write(tmp_path, "second/b.txt")

    moves, clashes = place_moves(tmp_path, [("first", "joined"), ("second", "joined")])

    assert [(move.old, move.new) for move in moves] == [("first", "joined")]
    assert clashes == [Clash(old=tmp_path / "second", new=tmp_path / "first")]


def test_a_move_to_one_successor_with_no_source_beside_it_is_no_clash(tmp_path: Path) -> None:
    _write(tmp_path, "second/b.txt")

    moves, clashes = place_moves(tmp_path, [("first", "joined"), ("second", "joined")])

    assert [(move.old, move.new) for move in moves] == [("second", "joined")]
    assert clashes == []


def test_a_move_into_another_moves_successor_runs_after_it_and_merges_flat(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "data/curve/b.pem")
    _write(tmp_path, "data/.runtime/curve/a.pem")
    _write(tmp_path, "data/.runtime/other.txt")

    moves, clashes = place_moves(
        tmp_path,
        [("data/curve", "var/runtime/curve"), ("data/.runtime", "var/runtime")],
        hidden=True,
    )

    assert clashes == []
    assert [(move.old, move.new, move.merge) for move in moves] == [
        ("data/.runtime", "var/runtime", False),
        ("data/curve/b.pem", "var/runtime/curve/b.pem", True),
    ]


def test_a_file_both_moves_bring_is_a_clash_named_where_it_lies_now(tmp_path: Path) -> None:
    _write(tmp_path, "data/curve/a.pem")
    _write(tmp_path, "data/curve/b.pem")
    _write(tmp_path, "data/.runtime/curve/a.pem")

    moves, clashes = place_moves(
        tmp_path,
        [("data/.runtime", "var/runtime"), ("data/curve", "var/runtime/curve")],
        hidden=True,
    )

    assert [(move.old, move.new) for move in moves] == [
        ("data/.runtime", "var/runtime"),
        ("data/curve/b.pem", "var/runtime/curve/b.pem"),
    ]
    assert clashes == [
        Clash(old=tmp_path / "data/curve/a.pem", new=tmp_path / "data/.runtime/curve/a.pem")
    ]


def test_a_nested_move_with_nothing_brought_beside_it_moves_whole(tmp_path: Path) -> None:
    _write(tmp_path, "data/curve/b.pem")
    _write(tmp_path, "data/.runtime/other.txt")

    moves, clashes = place_moves(
        tmp_path,
        [("data/.runtime", "var/runtime"), ("data/curve", "var/runtime/curve")],
        hidden=True,
    )

    assert clashes == []
    assert [(move.old, move.new, move.merge) for move in moves] == [
        ("data/.runtime", "var/runtime", False),
        ("data/curve", "var/runtime/curve", False),
    ]


def test_retired_behaviour_keys_are_renamed_once_per_file_and_key(tmp_path: Path) -> None:
    """A behaviour's ``nominal`` and ``nominal_file`` are now ``start`` and ``start_file``,
    in the behaviours file (still at its retired path here) and in a channel record's
    ``simulation`` mapping; an address that holds the word is left alone."""
    behaviours = _write(
        tmp_path,
        "seeds.yaml",
        "SR:X:\n  nominal: 1.0\nSR:Y: {nominal: 2.0, noise: {absolute: 0.1}}\n"
        "SR:nominal:Z:\n  nominal_file: z.npy\nSR:W:\n  start: 3.0\n",
    )
    records = _write(
        tmp_path,
        "records/channels.yaml",
        "- id: SR:V\n  simulation:\n    nominal: 4.0\n- id: SR:U\n",
    )

    found = find_retired(tmp_path)

    new_file = tmp_path / "simulation/behaviours.yaml"
    assert found.key_edits == (
        KeyRename(file=records, old="nominal", new="start"),
        KeyRename(file=new_file, old="nominal", new="start"),
        KeyRename(file=new_file, old="nominal_file", new="start_file"),
    )
    renamed = behaviours.read_text(encoding="utf-8")
    for rename in found.key_edits[1:]:
        renamed = rename.apply(renamed)
    assert renamed == (
        "SR:X:\n  start: 1.0\nSR:Y: {start: 2.0, noise: {absolute: 0.1}}\n"
        "SR:nominal:Z:\n  start_file: z.npy\nSR:W:\n  start: 3.0\n"
    )


def test_the_move_script_renames_the_keys_after_the_move(tmp_path: Path) -> None:
    """The pasted commands move the file, then rename each key in one pass over the file."""
    _write(tmp_path, "seeds.yaml", "SR:X:\n  nominal: 1.0\nSR:Y: {nominal: 2.0}\n")

    script = move_script(find_retired(tmp_path))
    for line in script:
        if line.startswith("cd "):
            continue
        subprocess.run(line, shell=True, cwd=tmp_path, check=True)

    assert not (tmp_path / "seeds.yaml").exists()
    assert (tmp_path / "simulation/behaviours.yaml").read_text(encoding="utf-8") == (
        "SR:X:\n  start: 1.0\nSR:Y: {start: 2.0}\n"
    )
    assert sum(line.startswith("perl ") for line in script) == 1, script
    assert find_retired(tmp_path).empty


def test_an_imported_layer_and_a_scenario_are_covered(tmp_path: Path) -> None:
    """An imported layer's channel records are renamed as the authored ones are, and a
    scenario's ``faults``, which ``errors`` replaced in another shape, is left by hand."""
    imported = _write(
        tmp_path,
        "imported/mml/channels.yaml",
        "- id: SR:V\n  simulation: {nominal: 4.0}\n- id: SR:W\n  simulation:\n"
        "    nominal_file: w.npy\n",
    )
    _write(tmp_path, "scenarios/warm.yaml", "faults: {SR: {}}\ndescription: Warm.\n")

    found = find_retired(tmp_path)

    assert found.key_edits == (
        KeyRename(file=imported, old="nominal", new="start"),
        KeyRename(file=imported, old="nominal_file", new="start_file"),
    )
    (reshape,) = found.reshapes
    assert (reshape.file, reshape.key) == (tmp_path / "simulation/scenarios/warm.yaml", "faults")
    assert "`errors`" in reshape.remedy


def test_the_move_script_renames_an_imported_layers_keys(tmp_path: Path) -> None:
    _write(tmp_path, "imported/mml/channels.yaml", "- id: SR:V\n  simulation: {nominal: 4.0}\n")

    for line in move_script(find_retired(tmp_path)):
        if not line.startswith("cd "):
            subprocess.run(line, shell=True, cwd=tmp_path, check=True)

    assert (tmp_path / "imported/mml/channels.yaml").read_text(encoding="utf-8") == (
        "- id: SR:V\n  simulation: {start: 4.0}\n"
    )
    assert find_retired(tmp_path).empty


#: Where the reader looks for each class's retired keys, as a facility-relative
#: file and the text that states *key* there.
_RETIRED_KEY_PLACES = {
    "Behaviour": {
        "simulation/behaviours.yaml": "A:RB:\n  {key}: 1.0\n",
        "records/channels.yaml": "- id: A:RB\n  simulation:\n    {key}: 1.0\n",
        "imported/mml/channels.yaml": "- id: A:RB\n  simulation:\n    {key}: 1.0\n",
    },
    "Scenario": {"simulation/scenarios/warm.yaml": "{key}: true\n"},
}


def _retired_keys() -> list[tuple[str, str, str]]:
    from osprey_facility.sources import _RETIRED_SLOTS, REFUSED_KEYS

    tables = {class_name: set(keys) for class_name, keys in _RETIRED_SLOTS.items()}
    for class_name, keys in REFUSED_KEYS.items():
        tables.setdefault(class_name, set()).update(keys)
    assert set(tables) <= set(_RETIRED_KEY_PLACES), "a class with retired keys has no place here"
    return [
        (class_name, rel, key)
        for class_name, keys in sorted(tables.items())
        for key in sorted(keys)
        for rel in _RETIRED_KEY_PLACES[class_name]
    ]


def _refuses(root: Path, key: str) -> bool:
    """Whether the build's reader refuses the tree at *root*, as retired or naming *key*."""
    from osprey_facility.errors import RetiredLayoutRefused
    from osprey_facility.validate import run_stages

    try:
        report = run_stages(root, project_name="proj", extra_checks=())
    except RetiredLayoutRefused:
        return True
    return any(f"`{key}`" in error.format_message() for error in report.errors)


@pytest.mark.parametrize(("class_name", "rel", "key"), _retired_keys())
def test_every_key_the_reader_retires_is_rewritten_or_left_by_hand(
    tmp_path: Path, class_name: str, rel: str, key: str
) -> None:
    """Each retired key the reader refuses, wherever it reads it, is a rename or a step by hand;
    once the renames are made, the reader refuses no retired key."""
    _write(tmp_path, "records/channels.yaml", "- id: A:RB\n")
    path = _write(tmp_path, rel, _RETIRED_KEY_PLACES[class_name][rel].format(key=key))
    assert _refuses(tmp_path, key)

    found = find_retired(tmp_path)

    renames = [rename for rename in found.key_edits if (rename.file, rename.old) == (path, key)]
    by_hand = [step for step in found.reshapes if (step.file, step.key) == (path, key)]
    assert len(renames) + len(by_hand) == 1, found
    for rename in renames:
        path.write_text(rename.apply(path.read_text(encoding="utf-8")), encoding="utf-8")
        assert not _refuses(tmp_path, key)
