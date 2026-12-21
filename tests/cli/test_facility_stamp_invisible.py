"""The facility stamp at a facility tree's root is never a machine fact.

``.osprey-format`` numbers the tree; it is not part of it. Adding the stamp or
changing its number therefore moves nothing a build derives from the tree: the
facility digest, the profile-input hash and the rendered ``data/`` stay as they
were, no ``.osprey-format`` reaches the render, and a mounted deployment's
content root holding one is not refused as a restated machine fact. Both a
single tree and a mounted machine root are pinned; the exclusion is the tree
root's file only, so the same name deeper down stays an ordinary file.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from osprey import repo_layout
from osprey.cli.build_profile import compute_profile_hash
from osprey.cli.profile_conventions import machine_restated_violation
from osprey.cli.templates.scaffolding import copy_template_data
from osprey.facility.bundled import classify
from osprey_facility.format_stamp import FORMAT_STAMP_NAME
from osprey_facility.render import facility_digest
from osprey_facility.roots import FacilityRoots

FACILITY = Path(repo_layout.entry("facility").path)
STAMP = "# Written by OSPREY; never edit by hand.\nfacility: {n}\n"


def _write(path: Path, text: str = "x: 1\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _single(tmp_path: Path) -> tuple[Path, FacilityRoots, Path]:
    """A single-tree deployment; returns its profile, its roots and where its stamp sits."""
    repo = tmp_path / "repo"
    tree = repo / FACILITY
    _write(tree / "identity.yaml", "code: m\nname: M\n")
    _write(tree / "records" / "x.yaml")
    _write(tree / "knowledge" / "notes.md", "notes\n")
    profile = _write(repo / "profile.yml", "name: Single\n")
    return profile, FacilityRoots.single(tree), tree


def _mounted(tmp_path: Path) -> tuple[Path, FacilityRoots, Path]:
    """A mounted deployment; its stamp sits at the machine root."""
    repo = tmp_path / "repo"
    machine = repo / "machine"
    _write(machine / "identity.yaml", "code: m\nname: M\n")
    _write(machine / "records" / "x.yaml")
    content = repo / FACILITY
    _write(content / "knowledge" / "notes.md", "notes\n")
    profile = _write(repo / "profile.yml", "name: Mounted\nmachine: machine\n")
    return profile, FacilityRoots(machine=machine, content=content), machine


def _mounted_content_stamp(tmp_path: Path) -> tuple[Path, FacilityRoots, Path]:
    """A mounted deployment carrying a stamp at its content root as well."""
    profile, roots, _ = _mounted(tmp_path)
    return profile, roots, roots.content


LAYOUTS = [
    pytest.param(_single, id="single"),
    pytest.param(_mounted, id="mounted"),
    pytest.param(_mounted_content_stamp, id="mounted-content-root"),
]

Layout = Callable[[Path], tuple[Path, FacilityRoots, Path]]


def _digest(roots: FacilityRoots) -> str:
    return facility_digest(roots.machine, content_dir=roots.content)


def _render(tmp_path: Path, roots: FacilityRoots, repo: Path) -> dict[str, bytes]:
    project = tmp_path / f"build-{len(list(tmp_path.glob('build-*')))}"
    project.mkdir()
    copy_template_data(
        tmp_path / "templates",
        project,
        "pkg",
        "demo",
        {},
        repo_root=repo,
        facility_roots=roots,
    )
    return _files(project)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_adding_the_stamp_moves_no_digest(tmp_path: Path, layout: Layout) -> None:
    _, roots, stamp_dir = layout(tmp_path)
    before = _digest(roots)

    _write(stamp_dir / FORMAT_STAMP_NAME, STAMP.format(n=1))
    assert _digest(roots) == before

    _write(stamp_dir / FORMAT_STAMP_NAME, STAMP.format(n=2))
    assert _digest(roots) == before


@pytest.mark.parametrize("layout", LAYOUTS)
def test_adding_the_stamp_moves_no_profile_input_hash(tmp_path: Path, layout: Layout) -> None:
    profile, _, stamp_dir = layout(tmp_path)
    before = compute_profile_hash(profile)
    assert before is not None

    _write(stamp_dir / FORMAT_STAMP_NAME, STAMP.format(n=1))
    assert compute_profile_hash(profile) == before

    _write(stamp_dir / FORMAT_STAMP_NAME, STAMP.format(n=2))
    assert compute_profile_hash(profile) == before


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_stamp_never_reaches_the_render(tmp_path: Path, layout: Layout) -> None:
    profile, roots, stamp_dir = layout(tmp_path)
    before = _render(tmp_path, roots, profile.parent)
    assert any(rel.endswith("identity.yaml") for rel in before)

    _write(stamp_dir / FORMAT_STAMP_NAME, STAMP.format(n=1))
    first = _render(tmp_path, roots, profile.parent)
    _write(stamp_dir / FORMAT_STAMP_NAME, STAMP.format(n=2))
    second = _render(tmp_path, roots, profile.parent)

    assert first == before
    assert second == before
    assert not any(Path(rel).name == FORMAT_STAMP_NAME for rel in second)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_stamp_raises_no_stray_file_refusal(tmp_path: Path, layout: Layout) -> None:
    _, roots, stamp_dir = layout(tmp_path)
    _write(stamp_dir / FORMAT_STAMP_NAME, STAMP.format(n=1))

    assert machine_restated_violation(roots) is None


def test_a_stamp_named_file_below_the_root_is_an_ordinary_fact(tmp_path: Path) -> None:
    profile, roots, tree = _single(tmp_path)
    digest = _digest(roots)
    profile_hash = compute_profile_hash(profile)

    _write(tree / "imported" / "x" / FORMAT_STAMP_NAME, STAMP.format(n=1))

    assert _digest(roots) != digest
    assert compute_profile_hash(profile) != profile_hash
    rendered = _render(tmp_path, roots, profile.parent)
    assert any(rel.endswith(f"imported/x/{FORMAT_STAMP_NAME}") for rel in rendered)


def test_the_stamp_is_no_file_of_the_bundled_classification(tmp_path: Path) -> None:
    tree = tmp_path / "facility"
    _write(tree / FORMAT_STAMP_NAME, STAMP.format(n=1))
    (tmp_path / "templates").mkdir()

    classification = classify(tree, tmp_path / "templates")

    assert classification.authored == ()
    assert classification.bundled == classification.seeded == classification.layer == ()


def test_a_deeper_stamp_named_file_is_classified(tmp_path: Path) -> None:
    tree = tmp_path / "facility"
    _write(tree / "records" / FORMAT_STAMP_NAME, STAMP.format(n=1))
    (tmp_path / "templates").mkdir()

    classification = classify(tree, tmp_path / "templates")

    assert classification.authored == (f"records/{FORMAT_STAMP_NAME}",)
