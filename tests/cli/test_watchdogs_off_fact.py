"""The build names the watchdogs a render ships switched off.

A profile that declares a watchdog whose ``enabled`` is not ``true`` gets a
``watchdogs_off`` section in each render's ``settings-sources.json``, naming the
watchdog with the line of the profile's ``watchdogs:`` block. A profile whose
watchdogs are all on, or that declares none, gets no section.
"""

from __future__ import annotations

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

#: The demo preset's one watchdog, which ``osprey init`` writes switched off.
_WATCHDOG = "guard-circumvention"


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
