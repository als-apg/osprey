"""The deployment stamp: where it lives, how it is read, and how a row is placed.

Stamps are written as literal text with :mod:`tests.upgrade.stamp_files`; the
current number comes from the fixture entry directories under ``fixtures/``.
These tests pin the path built from the repo layout, the read through the
shared parser, :func:`current_deployment_format` on those directories, and
:func:`evaluate` over every state a file's own row can be in.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey import repo_layout
from osprey.upgrade.stamp import (
    DEPLOYMENT_ENTRIES,
    DEPLOYMENT_STAMP,
    RowState,
    current_deployment_format,
    evaluate,
    read_deployment_stamp,
)
from osprey_facility.format_stamp import StampRead
from tests._fresh_import import modules_added_by_import
from tests.upgrade.stamp_files import HEADER, write_deployment_stamp, write_stamp_text

FIXTURES = Path(__file__).resolve().parent / "fixtures"
THREE = FIXTURES / "entries" / "three"
"""Entry folders 002 and 003, beside an unnumbered folder and a numbered file."""
UNNUMBERED = FIXTURES / "entries" / "unnumbered"
"""Only folders whose names carry no three-digit prefix."""


# --- where the stamp lives ---------------------------------------------------


def test_the_deployment_stamp_is_format_inside_the_osprey_directory() -> None:
    assert DEPLOYMENT_STAMP == ".osprey/format"
    assert DEPLOYMENT_STAMP == f"{repo_layout.entry('.osprey').path}/format"


def test_the_shipped_entries_sit_beside_the_module() -> None:
    import osprey.upgrade.stamp as stamp

    assert DEPLOYMENT_ENTRIES == Path(stamp.__file__).parent / "entries"


# --- reading -----------------------------------------------------------------


def test_a_stamp_in_the_osprey_directory_is_read_back(tmp_path: Path) -> None:
    path = write_deployment_stamp(tmp_path, "deployment: 2\n")
    assert path == tmp_path / ".osprey" / "format"
    assert path.read_text(encoding="utf-8") == HEADER + "deployment: 2\n"
    assert read_deployment_stamp(tmp_path) == StampRead(
        present=True, number=2, unknown_rows={}, error=None
    )


def test_a_repo_without_a_stamp_reads_absent(tmp_path: Path) -> None:
    assert read_deployment_stamp(tmp_path) == StampRead(
        present=False, number=None, unknown_rows={}, error=None
    )


def test_unknown_keys_are_handed_back_beside_the_own_row(tmp_path: Path) -> None:
    write_deployment_stamp(tmp_path, "deployment: 1\ntool_names: 4\n")
    assert read_deployment_stamp(tmp_path) == StampRead(
        present=True, number=1, unknown_rows={"tool_names": 4}, error=None
    )


def test_the_facility_row_in_the_deployment_file_is_an_error(tmp_path: Path) -> None:
    write_deployment_stamp(tmp_path, "deployment: 2\nfacility: 2\n")
    read = read_deployment_stamp(tmp_path)
    assert read.error is not None
    assert "facility" in read.error
    assert str(tmp_path / ".osprey" / "format") in read.error


# --- the current number ------------------------------------------------------


def test_the_current_number_is_the_largest_entry_folder_prefix() -> None:
    assert current_deployment_format(THREE) == 3


def test_a_directory_without_numbered_folders_is_format_one() -> None:
    assert current_deployment_format(UNNUMBERED) == 1


def test_a_missing_entries_directory_is_format_one_and_stays_missing(tmp_path: Path) -> None:
    missing = tmp_path / "entries"
    assert current_deployment_format(missing) == 1
    assert not missing.exists()


def test_the_default_reads_the_shipped_entries() -> None:
    assert current_deployment_format() == current_deployment_format(DEPLOYMENT_ENTRIES)


# --- evaluate ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(None, RowState.OLDER, id="absent-file-reads-as-one"),
        pytest.param("tool_names: 1\n", RowState.OLDER, id="own-row-missing-reads-as-one"),
        pytest.param("deployment: 3\n", RowState.CURRENT, id="current"),
        pytest.param("deployment: 2\n", RowState.OLDER, id="older"),
        pytest.param("deployment: 1\n", RowState.OLDER, id="older-at-one"),
        pytest.param("deployment: 4\n", RowState.NEWER, id="newer"),
        pytest.param("deployment: [2\n", RowState.UNREADABLE, id="unparseable"),
        pytest.param("deployment: two\n", RowState.UNREADABLE, id="not-a-number"),
        pytest.param("deployment: true\n", RowState.UNREADABLE, id="bool-is-not-a-number"),
        pytest.param("deployment: 0\n", RowState.UNREADABLE, id="zero"),
        pytest.param("- deployment\n", RowState.UNREADABLE, id="not-a-mapping"),
        pytest.param("deployment: 3\nfacility: 3\n", RowState.UNREADABLE, id="other-known-row"),
    ],
)
def test_evaluate_places_the_own_row_against_the_entry_fixture(
    tmp_path: Path, body: str | None, expected: RowState
) -> None:
    if body is not None:
        write_deployment_stamp(tmp_path, body)
    assert evaluate(read_deployment_stamp(tmp_path), current_deployment_format(THREE)) is expected


def test_an_empty_file_is_unreadable(tmp_path: Path) -> None:
    write_stamp_text(tmp_path / DEPLOYMENT_STAMP, "")
    assert evaluate(read_deployment_stamp(tmp_path), 1) is RowState.UNREADABLE


def test_an_absent_stamp_is_current_when_no_entry_ships(tmp_path: Path) -> None:
    current = current_deployment_format(UNNUMBERED)
    assert evaluate(read_deployment_stamp(tmp_path), current) is RowState.CURRENT


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param("deployment: 2\ntool_names: 9\n", RowState.OLDER, id="older"),
        pytest.param("deployment: 3\ntool_names: 9\n", RowState.CURRENT, id="current"),
        pytest.param("deployment: 4\ntool_names: 9\n", RowState.NEWER, id="newer"),
        pytest.param("tool_names: 9\n", RowState.OLDER, id="own-row-missing"),
    ],
)
def test_an_unknown_key_never_changes_the_own_row(
    tmp_path: Path, body: str, expected: RowState
) -> None:
    write_deployment_stamp(tmp_path, body)
    read = read_deployment_stamp(tmp_path)
    assert read.unknown_rows == {"tool_names": 9}
    assert evaluate(read, current_deployment_format(THREE)) is expected


def test_evaluate_returns_only_the_own_row_states() -> None:
    reads = [
        StampRead(present=False, number=None),
        StampRead(present=True, number=None, unknown_rows={"x": 1}),
        StampRead(present=True, number=5),
        StampRead(present=True, number=None, error="bad"),
    ]
    produced = {evaluate(read, current) for read in reads for current in (1, 5, 9)}
    assert produced <= {RowState.CURRENT, RowState.OLDER, RowState.NEWER, RowState.UNREADABLE}


def test_the_row_states_are_their_names() -> None:
    assert [state.value for state in RowState] == [
        "current",
        "older",
        "newer",
        "unknown_row",
        "unreadable",
        "no_tree",
        "tree_missing",
    ]


# --- import fence ------------------------------------------------------------


def test_the_stamp_module_imports_nothing_from_the_build() -> None:
    added = modules_added_by_import("osprey.upgrade.stamp")
    build = sorted(
        name
        for name in added
        if name.split(".")[:2] in (["osprey", "cli"], ["osprey", "facility"], ["osprey", "apps"])
    )
    assert build == []
    assert "osprey_facility.format_stamp" in added
