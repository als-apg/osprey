"""The build names the watchdogs a render ships switched off, and changes nothing else.

A profile that declares a watchdog whose ``enabled`` is not ``true`` gets a
``watchdogs_off`` section in each render's ``settings-sources.json``, naming the
watchdog with the line of the profile's ``watchdogs:`` block. A profile whose
watchdogs are all on, or that declares none, gets the sources file it got before
the section existed. The demo preset declares one watchdog, off, so its renders
are the only part of the person-layer golden the section moves; the confinement
test below pins that the section is the whole of the move.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from osprey.cli.build_profile_watchdogs import disabled_watchdogs
from osprey.settings_sources import (
    KEYS_SECTION,
    SETTINGS_SOURCES_FILENAME,
    SETTINGS_SOURCES_SCHEMA,
    WATCHDOGS_OFF_SECTION,
    read_settings_sources,
)
from tests._builds import BuiltProject
from tests.cli.test_person_layer_baseline import (
    MANIFEST_NAME,
    load_golden,
    make_deployment,
    tree_digests,
)

#: The demo preset's one watchdog, which ``osprey init`` writes switched off.
_WATCHDOG = "guard-circumvention"

#: The golden digest, before the section existed, of every demo render's sources
#: file. Each, with its ``watchdogs_off`` section taken out, hashes to it again.
_BEFORE_THE_SECTION: dict[str, str] = {
    ".image/demo-admin/build/settings-sources.json": (
        "b96932635ba43a5f68f3c6f82f5a45e25a74138a65e4ef3f3d86f2799f28b2e1"
    ),
    ".image/demo-channel-finder/build/settings-sources.json": (
        "4c26d39daa57553a78b6fd62af6d00dd3713019534c18b0e58786a630635c29f"
    ),
    ".image/demo-knowledge/build/settings-sources.json": (
        "5d8712e58906f1875a97bee688d0b71e408af4fd02d995c7beb372ba6fc5d486"
    ),
    ".image/demo-logbook/build/settings-sources.json": (
        "1c9ed3a18d26c6b668d90f15701467b97f8b34835a0ae7f2773b091f44bf5be4"
    ),
    ".image/demo-readonly/build/settings-sources.json": (
        "6b90d4564ee23ec8e60c8076318812b9f7e1380b997ab37b32de7c5f8f96b1ed"
    ),
    ".image/demo-readwrite/build/settings-sources.json": (
        "96e87f1b9157e3413f1414d98bf34199d9c1e021bab5cc60ef755704d774e416"
    ),
    ".image/demo/build/settings-sources.json": (
        "b92c5ea2ec995b5ff164fe04509722398ef0102af7b351c3ba89080f7e4041ee"
    ),
    "demo-admin/settings-sources.json": (
        "b96932635ba43a5f68f3c6f82f5a45e25a74138a65e4ef3f3d86f2799f28b2e1"
    ),
    "demo-channel-finder/settings-sources.json": (
        "4c26d39daa57553a78b6fd62af6d00dd3713019534c18b0e58786a630635c29f"
    ),
    "demo-knowledge/settings-sources.json": (
        "5d8712e58906f1875a97bee688d0b71e408af4fd02d995c7beb372ba6fc5d486"
    ),
    "demo-logbook/settings-sources.json": (
        "1c9ed3a18d26c6b668d90f15701467b97f8b34835a0ae7f2773b091f44bf5be4"
    ),
    "demo-readonly/settings-sources.json": (
        "6b90d4564ee23ec8e60c8076318812b9f7e1380b997ab37b32de7c5f8f96b1ed"
    ),
    "demo-readwrite/settings-sources.json": (
        "96e87f1b9157e3413f1414d98bf34199d9c1e021bab5cc60ef755704d774e416"
    ),
    "settings-sources.json": ("b92c5ea2ec995b5ff164fe04509722398ef0102af7b351c3ba89080f7e4041ee"),
}


def _profile_watchdogs_line(repo: Path) -> int:
    lines = (repo / "profile.yml").read_text(encoding="utf-8").splitlines()
    return lines.index("watchdogs:") + 1


def _document(render: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(
        (render / SETTINGS_SOURCES_FILENAME).read_text(encoding="utf-8")
    )
    return document


def _renders(build: Path) -> list[Path]:
    return sorted(path.parent for path in build.rglob(SETTINGS_SOURCES_FILENAME))


# ── the helper ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        (None, []),
        ([], []),
        ({}, []),
        ({"a": {"enabled": True}}, []),
        ({"a": {"enabled": False}}, ["a"]),
        ({"a": {"engine": "decision"}}, ["a"]),
        ({"a": {"enabled": "true"}}, ["a"]),
        ({"b": {"enabled": False}, "a": {"enabled": True}, "c": {}}, ["b", "c"]),
        ({"a": "not a mapping"}, []),
    ],
)
def test_disabled_watchdogs_are_the_declared_entries_not_switched_on(
    block: Any, expected: list[str]
) -> None:
    assert disabled_watchdogs(block) == expected


# ── the reader refuses a malformed section ──────────────────────────────────


@pytest.mark.parametrize(
    "section",
    [{"x": 3}, {"x": None}, {"x": ["profile.yml:1"]}, ["x"], "x", None],
)
def test_a_malformed_watchdogs_off_section_reads_as_none(tmp_path: Path, section: Any) -> None:
    document = {"schema": SETTINGS_SOURCES_SCHEMA, KEYS_SECTION: {}, WATCHDOGS_OFF_SECTION: section}
    (tmp_path / SETTINGS_SOURCES_FILENAME).write_text(json.dumps(document), encoding="utf-8")
    assert read_settings_sources(tmp_path) is None


def test_a_well_formed_section_reads_and_its_absence_reads_empty(tmp_path: Path) -> None:
    path = tmp_path / SETTINGS_SOURCES_FILENAME
    path.write_text(json.dumps({"schema": 1, KEYS_SECTION: {}}), encoding="utf-8")
    absent = read_settings_sources(tmp_path)
    assert absent is not None and dict(absent.watchdogs_off) == {}
    path.write_text(
        json.dumps({"schema": 1, KEYS_SECTION: {}, WATCHDOGS_OFF_SECTION: {"a": "profile.yml:9"}}),
        encoding="utf-8",
    )
    present = read_settings_sources(tmp_path)
    assert present is not None and dict(present.watchdogs_off) == {"a": "profile.yml:9"}
    with pytest.raises(TypeError):
        present.watchdogs_off["b"] = "x"  # type: ignore[index]


# ── real builds ─────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_a_switched_off_watchdog_is_named_with_its_profile_line(built_demo: BuiltProject) -> None:
    expected = {_WATCHDOG: f"profile.yml:{_profile_watchdogs_line(built_demo.repo)}"}
    renders = _renders(built_demo.build_dir)
    assert built_demo.build_dir in renders
    for render in renders:
        assert _document(render)[WATCHDOGS_OFF_SECTION] == expected, render
    # The render itself still carries nothing of the watchdog.
    assert not (built_demo.build_dir / "watchdogs" / _WATCHDOG).exists()


@pytest.mark.slow
def test_a_render_whose_watchdogs_are_all_on_has_no_section(
    built_demo_watchdog_on: Path,
) -> None:
    renders = _renders(built_demo_watchdog_on / "build")
    assert renders
    for render in renders:
        assert set(_document(render)) == {"schema", KEYS_SECTION}, render


def _strip_the_section(build: Path) -> set[str]:
    """Rewrite every sources file without its section, as the build wrote it before.

    Each manifest that checksums a rewritten file is given the new checksum, so a
    manifest's digest moves only by what the section moved. Returns the
    ``build/``-relative paths of the sources files that held a section.
    """
    renamed: dict[str, str] = {}
    held = set()
    for path in sorted(build.rglob(SETTINGS_SOURCES_FILENAME)):
        before = path.read_bytes()
        document = json.loads(before)
        if WATCHDOGS_OFF_SECTION not in document:
            continue
        del document[WATCHDOGS_OFF_SECTION]
        after = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
        path.write_bytes(after)
        renamed[f"sha256:{hashlib.sha256(before).hexdigest()}"] = (
            f"sha256:{hashlib.sha256(after).hexdigest()}"
        )
        held.add(path.relative_to(build).as_posix())
    for manifest in build.rglob(MANIFEST_NAME):
        document = json.loads(manifest.read_text(encoding="utf-8"))
        checksums = document.get("file_checksums")
        if not isinstance(checksums, dict):
            continue
        moved = {name: renamed[value] for name, value in checksums.items() if value in renamed}
        if moved:
            checksums.update(moved)
            manifest.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return held


@pytest.mark.slow
def test_the_section_is_the_whole_of_what_moves_in_the_golden(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Taking the section out of a demo build restores every other byte it moved.

    The paths that move are the renders' sources files and the manifests that
    checksum them, nothing else; each sources file without its section hashes to
    its digest from before the section existed.
    """
    repo = make_deployment(tmp_path_factory.mktemp("watchdogs-off-demo"), "demo")
    live = tree_digests(repo)
    held = _strip_the_section(repo / "build")
    stripped = tree_digests(repo)
    moved = {path for path in live if live[path] != stripped[path]}

    moved_sources = {path for path in moved if Path(path).name == SETTINGS_SOURCES_FILENAME}
    assert moved_sources == held == set(_BEFORE_THE_SECTION)
    assert moved - moved_sources == {
        str(Path(path).parent / MANIFEST_NAME).removeprefix("./") for path in moved_sources
    }
    assert {path: stripped[path] for path in moved_sources} == _BEFORE_THE_SECTION
    # The golden records the demo's sources files with the section in.
    golden = load_golden()["deployments"]["demo"]["files"]
    assert {path: golden[path] for path in moved_sources} == {
        path: live[path] for path in moved_sources
    }
