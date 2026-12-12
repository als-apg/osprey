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
        "f202bf73cf3082a7490d68d321166cc58259b62934e656a59f83145ad78c5026"
    ),
    ".image/demo-channel-finder/build/settings-sources.json": (
        "0001519d3b73e1729adca4349e13431950302371b4e6c7f3d60a1ba643b888c6"
    ),
    ".image/demo-knowledge/build/settings-sources.json": (
        "8ff126eb13dd16a4df7555161e016446542257e5a88c4dc76b941a516f37745a"
    ),
    ".image/demo-logbook/build/settings-sources.json": (
        "bcba43624f366a28aa1c3e7e994f02a4c5bc31daf23f422b7a75538792c36ede"
    ),
    ".image/demo-readonly/build/settings-sources.json": (
        "65a5dafb8145c4dbea299feab52fa69ac8820d4017ef51bb42c16e1cffd2d44d"
    ),
    ".image/demo-readwrite/build/settings-sources.json": (
        "eece48b29723e117d07134cb053ce5b0ecbfd6501c04b89e8d0ab0e8bfb30e41"
    ),
    ".image/demo/build/settings-sources.json": (
        "7ee31ac02720c127b247e6c74fd11e01e993c526dfdcc2f5cec72bfc3c0c62a3"
    ),
    "demo-admin/settings-sources.json": (
        "f202bf73cf3082a7490d68d321166cc58259b62934e656a59f83145ad78c5026"
    ),
    "demo-channel-finder/settings-sources.json": (
        "0001519d3b73e1729adca4349e13431950302371b4e6c7f3d60a1ba643b888c6"
    ),
    "demo-knowledge/settings-sources.json": (
        "8ff126eb13dd16a4df7555161e016446542257e5a88c4dc76b941a516f37745a"
    ),
    "demo-logbook/settings-sources.json": (
        "bcba43624f366a28aa1c3e7e994f02a4c5bc31daf23f422b7a75538792c36ede"
    ),
    "demo-readonly/settings-sources.json": (
        "65a5dafb8145c4dbea299feab52fa69ac8820d4017ef51bb42c16e1cffd2d44d"
    ),
    "demo-readwrite/settings-sources.json": (
        "eece48b29723e117d07134cb053ce5b0ecbfd6501c04b89e8d0ab0e8bfb30e41"
    ),
    "settings-sources.json": ("7ee31ac02720c127b247e6c74fd11e01e993c526dfdcc2f5cec72bfc3c0c62a3"),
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
