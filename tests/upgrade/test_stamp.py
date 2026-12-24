"""The deployment stamp: where it lives, how it is read, written, and placed.

Stamps a reading test needs byte for byte are written as literal text with
:mod:`tests.upgrade.stamp_files`; the current number comes from the fixture
entry directories under ``fixtures/``. These tests pin the path built from the
repo layout, the read through the shared parser, :func:`write_deployment_stamp`
and the release it records, :func:`current_deployment_format` on those
directories, and :func:`evaluate` over every state a file's own row can be in.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import osprey.upgrade.stamp as stamp
from osprey import repo_layout
from osprey.upgrade.stamp import (
    DEPLOYMENT_ENTRIES,
    DEPLOYMENT_STAMP,
    ReleaseRecorded,
    RowState,
    current_deployment_format,
    evaluate,
    read_deployment_stamp,
    write_deployment_stamp,
)
from osprey_facility.format_stamp import StampRead, StampWriteError
from tests._fresh_import import modules_added_by_import
from tests.upgrade.stamp_files import HEADER, write_deployment_stamp_text, write_stamp_text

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
    path = write_deployment_stamp_text(tmp_path, "deployment: 2\n")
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
    write_deployment_stamp_text(tmp_path, "deployment: 1\ntool_names: 4\n")
    assert read_deployment_stamp(tmp_path) == StampRead(
        present=True, number=1, unknown_rows={"tool_names": 4}, error=None
    )


def test_the_facility_row_in_the_deployment_file_is_an_error(tmp_path: Path) -> None:
    write_deployment_stamp_text(tmp_path, "deployment: 2\nfacility: 2\n")
    read = read_deployment_stamp(tmp_path)
    assert read.error is not None
    assert "facility" in read.error
    assert str(tmp_path / ".osprey" / "format") in read.error


# --- writing ------------------------------------------------------------------


def _released(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    """Make the writer see the released build ``version``."""
    monkeypatch.setattr(stamp, "is_release", lambda: True)
    monkeypatch.setattr(stamp, "get_release_version", lambda: version)


def _unreleased(monkeypatch: pytest.MonkeyPatch, running: str) -> None:
    """Make the writer see the development build ``running``."""
    monkeypatch.setattr(stamp, "is_release", lambda: False)
    monkeypatch.setattr(stamp, "get_running_version", lambda: running)


def _text(repo_root: Path) -> str:
    return (repo_root / DEPLOYMENT_STAMP).read_text(encoding="utf-8")


def test_the_writer_creates_the_osprey_directory_and_the_row(tmp_path: Path) -> None:
    result = write_deployment_stamp(tmp_path, 2, current=3)
    assert _text(tmp_path) == HEADER + "deployment: 2\n"
    assert read_deployment_stamp(tmp_path) == StampRead(present=True, number=2)
    assert result.before is None and result.after is None


def test_the_writer_defaults_current_to_the_shipped_entries(tmp_path: Path) -> None:
    write_deployment_stamp(tmp_path, current_deployment_format())
    assert read_deployment_stamp(tmp_path).number == current_deployment_format()
    with pytest.raises(StampWriteError):
        write_deployment_stamp(tmp_path, current_deployment_format() + 1)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read-only directory")
def test_an_osprey_directory_that_cannot_be_created_is_refused_with_its_sentence(
    tmp_path: Path,
) -> None:
    tmp_path.chmod(0o555)
    try:
        with pytest.raises(StampWriteError, match=r"\.osprey: the directory cannot be created"):
            write_deployment_stamp(tmp_path, 2, current=3)
        assert not (tmp_path / DEPLOYMENT_STAMP).parent.exists()
    finally:
        tmp_path.chmod(0o755)


def test_a_release_build_records_exactly_its_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _released(monkeypatch, "2026.12.0")
    result = write_deployment_stamp(tmp_path, 2, current=3)
    assert result == ReleaseRecorded(before=None, after="2026.12.0", unreleased_reason=None)
    assert _text(tmp_path) == HEADER + 'deployment: 2\nosprey_release: "2026.12.0"\n'
    assert read_deployment_stamp(tmp_path).release == "2026.12.0"


@pytest.mark.parametrize(
    ("recorded", "running"),
    [
        pytest.param("2026.11.0", "2026.12.0", id="newer-build"),
        pytest.param("2027.1.0", "2026.12.0", id="older-build-over-newer-record"),
    ],
)
def test_a_release_build_replaces_the_recorded_release_and_names_the_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: str, running: str
) -> None:
    write_deployment_stamp(tmp_path, 2, current=3, release=recorded)
    _released(monkeypatch, running)
    result = write_deployment_stamp(tmp_path, 3, current=3)
    assert result == ReleaseRecorded(before=recorded, after=running, unreleased_reason=None)
    assert _text(tmp_path) == HEADER + f'deployment: 3\nosprey_release: "{running}"\n'


def test_a_dev_build_keeps_the_recorded_release_and_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_deployment_stamp(tmp_path, 2, current=3, release="2026.12.0")
    _unreleased(monkeypatch, "2026.12.0.post4+g1234567")
    result = write_deployment_stamp(tmp_path, 3, current=3)
    assert result.before == result.after == "2026.12.0"
    assert result.unreleased_reason is not None
    assert "2026.12.0.post4+g1234567" in result.unreleased_reason
    assert _text(tmp_path) == HEADER + 'deployment: 3\nosprey_release: "2026.12.0"\n'


def test_a_dev_build_on_a_fresh_file_writes_no_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _unreleased(monkeypatch, "2026.12.0.post4+g1234567")
    result = write_deployment_stamp(tmp_path, 2, current=3)
    assert result.before is None and result.after is None
    assert result.unreleased_reason is not None
    assert _text(tmp_path) == HEADER + "deployment: 2\n"
    assert read_deployment_stamp(tmp_path).release is None


def test_release_none_keeps_the_recorded_release_and_records_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_deployment_stamp(tmp_path, 2, current=3, release="2026.11.0")
    _released(monkeypatch, "2026.12.0")
    result = write_deployment_stamp(tmp_path, 3, current=3, release=None)
    assert result == ReleaseRecorded(before="2026.11.0", after="2026.11.0", unreleased_reason=None)
    assert _text(tmp_path) == HEADER + 'deployment: 3\nosprey_release: "2026.11.0"\n'


def test_release_none_on_a_fresh_file_records_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _released(monkeypatch, "2026.12.0")
    result = write_deployment_stamp(tmp_path, 2, current=3, release=None)
    assert result == ReleaseRecorded(before=None, after=None, unreleased_reason=None)
    assert _text(tmp_path) == HEADER + "deployment: 2\n"


def test_the_tests_see_an_unreleased_build_by_default(tmp_path: Path) -> None:
    write_deployment_stamp(tmp_path, 2, current=3)
    assert "osprey_release" not in _text(tmp_path)


def test_a_refused_write_leaves_no_osprey_directory(tmp_path: Path) -> None:
    with pytest.raises(StampWriteError, match="newer than the 3"):
        write_deployment_stamp(tmp_path, 4, current=3)
    assert not (tmp_path / ".osprey").exists()


def test_a_refused_write_keeps_an_existing_osprey_directory(tmp_path: Path) -> None:
    (tmp_path / ".osprey").mkdir()
    with pytest.raises(StampWriteError):
        write_deployment_stamp(tmp_path, 4, current=3)
    assert (tmp_path / ".osprey").is_dir()


def test_an_unreadable_stamp_is_refused_and_left_alone(tmp_path: Path) -> None:
    path = write_deployment_stamp_text(tmp_path, "deployment: [2\n")
    with pytest.raises(StampWriteError, match=str(path)):
        write_deployment_stamp(tmp_path, 2, current=3)
    assert path.read_text(encoding="utf-8") == HEADER + "deployment: [2\n"


def test_a_missing_repository_is_refused_never_created(tmp_path: Path) -> None:
    missing = tmp_path / "nowhere"
    with pytest.raises(StampWriteError, match="does not exist"):
        write_deployment_stamp(missing, 1, current=3)
    assert not missing.exists()


def test_other_keys_survive_a_write(tmp_path: Path) -> None:
    write_deployment_stamp_text(tmp_path, "deployment: 1\ntool_names: 4\n")
    write_deployment_stamp(tmp_path, 2, current=3)
    assert read_deployment_stamp(tmp_path) == StampRead(
        present=True, number=2, unknown_rows={"tool_names": 4}, error=None
    )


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
        write_deployment_stamp_text(tmp_path, body)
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
    write_deployment_stamp_text(tmp_path, body)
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
    assert "osprey.version" in added
