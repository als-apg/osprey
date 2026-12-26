"""The two facility roots and the predicates every walk of the machine root uses.

A deployment either has one facility tree playing both roles, or mounts a
machine root beside its content root. These tests pin the path arithmetic in
``osprey_facility.roots``: which relative paths are version-control metadata
or tree metadata (the root stamp), which are machine entries, single-tree and
mounted, and when a tree on disk holds a machine fact at all.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path, PurePath, PurePosixPath

import pytest

from osprey_facility.format_stamp import FORMAT_STAMP_NAME
from osprey_facility.roots import (
    DEPLOYMENT_CONTENT_DIRS,
    FacilityRoots,
    holds_machine_facts,
    is_machine_entry,
    is_tree_metadata,
    is_vcs_metadata,
)

SINGLE = FacilityRoots.single(Path("/repo/facility"))
MOUNTED = FacilityRoots(machine=Path("/repo/machine/facility"), content=Path("/repo/facility"))


def test_the_content_directories_are_exactly_the_three_deployment_ones() -> None:
    assert DEPLOYMENT_CONTENT_DIRS == ("knowledge", "ariel", "benchmarks")


def test_single_names_one_tree_in_both_roles() -> None:
    roots = FacilityRoots.single(Path("/x/facility"))
    assert roots.machine == roots.content == Path("/x/facility")
    assert not roots.mounted


def test_distinct_roots_are_mounted() -> None:
    assert MOUNTED.mounted


def test_roots_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        MOUNTED.machine = Path("/elsewhere")  # type: ignore[misc]


@pytest.mark.parametrize(
    "rel",
    [".git", ".git/config", ".git/objects/ab/cd", "imported/x/.git", "a/b/.git/HEAD"],
)
def test_git_metadata_at_any_depth_is_vcs_metadata(rel: str) -> None:
    assert is_vcs_metadata(PurePosixPath(rel))


@pytest.mark.parametrize(
    "rel",
    [
        ".gitignore",
        ".github",
        ".github/workflows/ci.yml",
        "knowledge/.gitkeep",
        "records.yaml",
        "git/x",
        "a.git",
        "imported/x/.gitattributes",
    ],
)
def test_lookalikes_are_not_vcs_metadata(rel: str) -> None:
    assert not is_vcs_metadata(PurePosixPath(rel))


def test_vcs_metadata_accepts_any_pure_path() -> None:
    assert is_vcs_metadata(PurePath(".git") / "config")


@pytest.mark.parametrize("roots", [SINGLE, MOUNTED])
def test_vcs_metadata_is_never_a_machine_entry(roots: FacilityRoots) -> None:
    assert not is_machine_entry(roots, PurePosixPath(".git"))
    assert not is_machine_entry(roots, PurePosixPath("imported/x/.git/HEAD"))


@pytest.mark.parametrize("name", DEPLOYMENT_CONTENT_DIRS)
def test_a_single_tree_keeps_its_content_directories(name: str) -> None:
    assert is_machine_entry(SINGLE, PurePosixPath(name))
    assert is_machine_entry(SINGLE, PurePosixPath(name) / "a.yaml")


@pytest.mark.parametrize("name", DEPLOYMENT_CONTENT_DIRS)
def test_a_mounted_machine_root_skips_top_level_content_directories(name: str) -> None:
    assert not is_machine_entry(MOUNTED, PurePosixPath(name))
    assert not is_machine_entry(MOUNTED, PurePosixPath(name) / "sub" / "a.yaml")


def test_a_nested_content_name_stays_a_machine_entry_when_mounted() -> None:
    assert is_machine_entry(MOUNTED, PurePosixPath("imported/x/knowledge/a.yaml"))


@pytest.mark.parametrize(
    "rel",
    [
        "identity.yaml",
        "records.yaml",
        "simulation/scenarios/warm.yaml",
        "knowledge.yaml",
        "ariel-notes/a.md",
        ".gitignore",
    ],
)
def test_ordinary_machine_files_are_machine_entries(rel: str) -> None:
    assert is_machine_entry(MOUNTED, PurePosixPath(rel))
    assert is_machine_entry(SINGLE, PurePosixPath(rel))


# --- declared engine packages ------------------------------------------------------------

ENGINE_PATHS = (PurePosixPath("engines/tao"), PurePosixPath("wheels/eng-1.0-py3-none-any.whl"))
SINGLE_DECLARING = FacilityRoots.single(Path("/repo/facility"), ENGINE_PATHS)
MOUNTED_DECLARING = FacilityRoots(
    machine=Path("/repo/machine/facility"),
    content=Path("/repo/facility"),
    engine_paths=ENGINE_PATHS,
)


def test_roots_declare_no_engine_paths_by_default() -> None:
    assert SINGLE.engine_paths == () and MOUNTED.engine_paths == ()


def test_engine_paths_do_not_change_whether_roots_are_mounted() -> None:
    assert not SINGLE_DECLARING.mounted
    assert MOUNTED_DECLARING.mounted


@pytest.mark.parametrize("roots", [SINGLE_DECLARING, MOUNTED_DECLARING])
@pytest.mark.parametrize(
    "rel",
    [
        "engines/tao",
        "engines/tao/pyproject.toml",
        "engines/tao/src/tao/__init__.py",
        "wheels/eng-1.0-py3-none-any.whl",
    ],
)
def test_a_declared_engine_path_is_never_a_machine_entry(roots: FacilityRoots, rel: str) -> None:
    assert not is_machine_entry(roots, PurePosixPath(rel))


@pytest.mark.parametrize("roots", [SINGLE_DECLARING, MOUNTED_DECLARING])
@pytest.mark.parametrize(
    "rel",
    [
        "engines",
        "engines/tao-other/pyproject.toml",
        "engines/taox",
        "wheels",
        "wheels/other-1.0-py3-none-any.whl",
        "simulation/engines.yaml",
        "imported/x/engines/tao/a.py",
    ],
)
def test_what_lies_beside_a_declared_engine_path_stays_a_machine_entry(
    roots: FacilityRoots, rel: str
) -> None:
    assert is_machine_entry(roots, PurePosixPath(rel))


# --- the facility stamp ------------------------------------------------------------------


@pytest.mark.parametrize("rel", [FORMAT_STAMP_NAME, ".git", ".git/config", "imported/x/.git/HEAD"])
def test_vcs_metadata_and_the_root_stamp_are_tree_metadata(rel: str) -> None:
    assert is_tree_metadata(PurePosixPath(rel))


@pytest.mark.parametrize(
    "rel",
    [
        f"records/{FORMAT_STAMP_NAME}",
        f"imported/x/{FORMAT_STAMP_NAME}",
        f"{FORMAT_STAMP_NAME}.yaml",
        "osprey-format",
        "identity.yaml",
        ".gitignore",
    ],
)
def test_a_stamp_name_below_the_root_and_lookalikes_are_not_tree_metadata(rel: str) -> None:
    assert not is_tree_metadata(PurePosixPath(rel))


@pytest.mark.parametrize("roots", [SINGLE, MOUNTED])
def test_the_root_stamp_is_never_a_machine_entry(roots: FacilityRoots) -> None:
    assert not is_machine_entry(roots, PurePosixPath(FORMAT_STAMP_NAME))
    assert is_machine_entry(roots, PurePosixPath("imported/x") / FORMAT_STAMP_NAME)


# --- holds_machine_facts -----------------------------------------------------------------


def _plant(root: Path, *rels: str) -> Path:
    for rel in rels:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x: 1\n", encoding="utf-8")
    return root


def _single_root(tmp_path: Path) -> Path:
    return tmp_path / "facility"


def _mounted_root(tmp_path: Path) -> Path:
    (tmp_path / "facility" / "knowledge").mkdir(parents=True)
    return tmp_path / "machine" / "facility"


TREES = [pytest.param(_single_root, id="single"), pytest.param(_mounted_root, id="mounted")]


@pytest.mark.parametrize("tree", TREES)
def test_a_missing_tree_holds_no_machine_facts(tmp_path: Path, tree) -> None:
    assert not holds_machine_facts(tree(tmp_path))


@pytest.mark.parametrize("tree", TREES)
def test_an_empty_tree_holds_no_machine_facts(tmp_path: Path, tree) -> None:
    root = tree(tmp_path)
    (root / "records").mkdir(parents=True)
    assert not holds_machine_facts(root)


@pytest.mark.parametrize("tree", TREES)
@pytest.mark.parametrize(
    "rels",
    [
        pytest.param((".git/HEAD", ".git/objects/ab/cd"), id="vcs-only"),
        pytest.param((".git",), id="vcs-pointer-file"),
        pytest.param((FORMAT_STAMP_NAME,), id="stamp-only"),
        pytest.param(("knowledge/notes.md", "ariel/vocab.yaml", "benchmarks/q.json"), id="content"),
        pytest.param((FORMAT_STAMP_NAME, ".git/HEAD", "knowledge/a/b.md"), id="all-three"),
    ],
)
def test_metadata_and_content_alone_hold_no_machine_facts(
    tmp_path: Path, tree, rels: tuple[str, ...]
) -> None:
    assert not holds_machine_facts(_plant(tree(tmp_path), *rels))


@pytest.mark.parametrize("tree", TREES)
@pytest.mark.parametrize(
    "rel",
    [
        "identity.yaml",
        "records/x.yaml",
        f"imported/x/{FORMAT_STAMP_NAME}",
        "imported/x/knowledge/a.yaml",
        ".gitignore",
    ],
)
def test_one_machine_entry_is_enough(tmp_path: Path, tree, rel: str) -> None:
    root = _plant(tree(tmp_path), FORMAT_STAMP_NAME, ".git/HEAD", "knowledge/notes.md")
    assert not holds_machine_facts(root)

    _plant(root, rel)

    assert holds_machine_facts(root)


@pytest.mark.skipif(os.geteuid() == 0, reason="root looks into every directory")
@pytest.mark.parametrize("tree", TREES)
def test_a_closed_folder_neither_holds_a_fact_nor_hides_one(tmp_path: Path, tree) -> None:
    root = _plant(tree(tmp_path), "records/x.yaml")
    closed = root / "records"
    closed.chmod(0o600)  # its names can be listed, its files not looked at
    try:
        assert not holds_machine_facts(root)
        for name in ("a", "z"):
            fact = _plant(root, f"{name}/x.yaml") / name / "x.yaml"
            assert holds_machine_facts(root)
            fact.unlink()
    finally:
        closed.chmod(0o700)
