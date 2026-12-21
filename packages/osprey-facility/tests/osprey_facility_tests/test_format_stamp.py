"""The format stamp: every reading rule on literal stamp text, and the current number.

A stamp file is a YAML mapping of ``<row>: <int>``. These tests write stamp
files as literal text and pin what :func:`read_stamp_file` reports for each
shape a file can take, then pin how :func:`current_facility_format` derives the
number from the entry folders it is pointed at.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey_facility.format_stamp import (
    FACILITY_ENTRIES,
    FORMAT_STAMP_NAME,
    StampRead,
    current_facility_format,
    read_facility_stamp,
    read_stamp_file,
)

HEADER = "# Written by OSPREY; never edit by hand.\n"


def _stamp(tmp_path: Path, text: str) -> Path:
    path = tmp_path / FORMAT_STAMP_NAME
    path.write_text(text, encoding="utf-8")
    return path


def test_the_stamp_file_name_is_the_hidden_osprey_format() -> None:
    assert FORMAT_STAMP_NAME == ".osprey-format"


def test_a_missing_file_is_absent_without_an_error(tmp_path: Path) -> None:
    read = read_stamp_file(tmp_path / FORMAT_STAMP_NAME, "facility")
    assert read == StampRead(present=False, number=None, unknown_rows={}, error=None)


def test_a_file_without_its_own_row_reads_as_no_number_and_no_error(tmp_path: Path) -> None:
    read = read_stamp_file(_stamp(tmp_path, HEADER + "tool_names: 3\n"), "facility")
    assert read.present
    assert read.number is None
    assert read.error is None
    assert read.unknown_rows == {"tool_names": 3}


def test_a_valid_own_row_is_read(tmp_path: Path) -> None:
    read = read_stamp_file(_stamp(tmp_path, HEADER + "facility: 2\n"), "facility")
    assert read == StampRead(present=True, number=2, unknown_rows={}, error=None)


def test_every_unknown_key_is_collected(tmp_path: Path) -> None:
    text = HEADER + "facility: 4\ntool_names: 2\nfuture_row: [1, 2]\n"
    read = read_stamp_file(_stamp(tmp_path, text), "facility")
    assert read.number == 4
    assert read.error is None
    assert read.unknown_rows == {"tool_names": 2, "future_row": [1, 2]}


def test_the_row_argument_selects_the_own_row(tmp_path: Path) -> None:
    path = tmp_path / "format"
    path.write_text(HEADER + "deployment: 3\ntool_names: 1\n", encoding="utf-8")
    read = read_stamp_file(path, "deployment")
    assert read.number == 3
    assert read.unknown_rows == {"tool_names": 1}
    assert read.error is None


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("facility: true\n", id="bool"),
        pytest.param("facility: yes\n", id="yaml-1.1-bool"),
        pytest.param("facility: 2.0\n", id="float"),
        pytest.param("facility: '2'\n", id="quoted-string"),
        pytest.param("facility: two\n", id="word"),
        pytest.param("facility: 0\n", id="zero"),
        pytest.param("facility: -1\n", id="negative"),
        pytest.param("facility:\n", id="null"),
        pytest.param("facility: [2]\n", id="list"),
    ],
)
def test_an_own_row_that_is_not_a_positive_int_is_an_error(tmp_path: Path, text: str) -> None:
    read = read_stamp_file(_stamp(tmp_path, HEADER + text), "facility")
    assert read.present
    assert read.number is None
    assert read.error
    assert "`facility`" in read.error


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param(HEADER, id="comment-only"),
        pytest.param("   \n\n", id="blank"),
    ],
)
def test_an_empty_file_is_an_error(tmp_path: Path, text: str) -> None:
    read = read_stamp_file(_stamp(tmp_path, text), "facility")
    assert read.present
    assert read.number is None
    assert read.error
    assert "empty" in read.error


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("- facility\n- 2\n", id="list"),
        pytest.param("2\n", id="scalar"),
        pytest.param("facility\n", id="word"),
    ],
)
def test_a_non_mapping_document_is_an_error(tmp_path: Path, text: str) -> None:
    read = read_stamp_file(_stamp(tmp_path, HEADER + text), "facility")
    assert read.present
    assert read.number is None
    assert read.error
    assert "mapping" in read.error


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("facility: [2\n", id="unclosed-flow"),
        pytest.param("facility: 2\n  bad: indent\n", id="bad-indent"),
        pytest.param("facility: 2\n---\nfacility: 3\n", id="two-documents"),
        pytest.param("facility: @2\n", id="reserved-indicator"),
    ],
)
def test_an_unparseable_file_is_an_error(tmp_path: Path, text: str) -> None:
    read = read_stamp_file(_stamp(tmp_path, HEADER + text), "facility")
    assert read.present
    assert read.number is None
    assert read.error
    assert "YAML" in read.error


def test_a_file_that_is_not_utf8_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / FORMAT_STAMP_NAME
    path.write_bytes(b"facility: \xff\xfe\n")
    read = read_stamp_file(path, "facility")
    assert read.present
    assert read.number is None
    assert read.error


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("facility: 2\n1: 2\n", id="int-key"),
        pytest.param("facility: 2\nnull: 2\n", id="null-key"),
        pytest.param("facility: 2\ntrue: 2\n", id="bool-key"),
        pytest.param("facility: 2\n[a]: 2\n", id="list-key"),
        pytest.param("facility: 2\n<<: {a: 1}\n", id="merge-key"),
    ],
)
def test_a_non_string_key_is_an_error(tmp_path: Path, text: str) -> None:
    read = read_stamp_file(_stamp(tmp_path, HEADER + text), "facility")
    assert read.present
    assert read.number is None
    assert read.error
    assert "key" in read.error


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("facility: 2\nfacility: 3\n", id="own-row"),
        pytest.param("facility: 2\ntool_names: 1\ntool_names: 2\n", id="unknown-row"),
        pytest.param("facility: 2\n'facility': 2\n", id="quoted-twin"),
    ],
)
def test_a_key_that_appears_twice_is_an_error(tmp_path: Path, text: str) -> None:
    read = read_stamp_file(_stamp(tmp_path, HEADER + text), "facility")
    assert read.present
    assert read.number is None
    assert read.error
    assert "twice" in read.error


def test_a_non_string_key_inside_an_unknown_rows_value_is_kept(tmp_path: Path) -> None:
    read = read_stamp_file(_stamp(tmp_path, HEADER + "facility: 2\nlater: {1: 2}\n"), "facility")
    assert read.error is None
    assert read.unknown_rows == {"later": {1: 2}}


def test_the_deployment_row_in_the_facility_file_is_an_error(tmp_path: Path) -> None:
    read = read_stamp_file(_stamp(tmp_path, HEADER + "facility: 2\ndeployment: 2\n"), "facility")
    assert read.present
    assert read.number is None
    assert read.error is not None
    assert "`deployment` belongs in" in read.error
    assert ".osprey/format" in read.error
    assert "remove it" in read.error


def test_the_facility_row_in_the_deployment_file_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "format"
    path.write_text(HEADER + "deployment: 2\nfacility: 2\n", encoding="utf-8")
    read = read_stamp_file(path, "deployment")
    assert read.number is None
    assert read.error is not None
    assert "`facility` belongs in" in read.error
    assert FORMAT_STAMP_NAME in read.error
    assert "remove it" in read.error


def test_a_directory_where_the_file_belongs_is_an_error(tmp_path: Path) -> None:
    (tmp_path / FORMAT_STAMP_NAME).mkdir()
    read = read_stamp_file(tmp_path / FORMAT_STAMP_NAME, "facility")
    assert read.present
    assert read.number is None
    assert read.error


def test_every_error_names_the_file(tmp_path: Path) -> None:
    path = _stamp(tmp_path, HEADER + "facility: true\n")
    read = read_stamp_file(path, "facility")
    assert read.error is not None
    assert str(path) in read.error


def test_the_facility_stamp_is_read_from_the_tree_root(tmp_path: Path) -> None:
    _stamp(tmp_path, HEADER + "facility: 5\n")
    assert read_facility_stamp(tmp_path) == StampRead(
        present=True, number=5, unknown_rows={}, error=None
    )


def test_a_tree_without_a_stamp_reads_absent(tmp_path: Path) -> None:
    assert read_facility_stamp(tmp_path).present is False


def test_a_missing_entries_directory_is_format_1_and_is_not_created(tmp_path: Path) -> None:
    entries = tmp_path / "entries"
    assert current_facility_format(entries) == 1
    assert not entries.exists()


def test_an_empty_entries_directory_is_format_1(tmp_path: Path) -> None:
    assert current_facility_format(tmp_path) == 1


def test_the_largest_entry_folder_prefix_is_the_current_format(tmp_path: Path) -> None:
    (tmp_path / "002-a").mkdir()
    (tmp_path / "003-b").mkdir()
    assert current_facility_format(tmp_path) == 3


def test_only_numbered_entry_folders_count(tmp_path: Path) -> None:
    (tmp_path / "002-a").mkdir()
    (tmp_path / "009-a-file").write_text("not a folder", encoding="utf-8")
    (tmp_path / "07-short").mkdir()
    (tmp_path / "0010-long").mkdir()
    (tmp_path / "004-").mkdir()
    (tmp_path / "README.md").write_text("notes", encoding="utf-8")
    assert current_facility_format(tmp_path) == 2


def test_entry_folders_are_never_read(tmp_path: Path) -> None:
    folder = tmp_path / "002-broken"
    folder.mkdir()
    (folder / "entry.yml").write_text("format: [not yaml\n", encoding="utf-8")
    assert current_facility_format(tmp_path) == 2


def test_the_default_entries_directory_sits_in_the_package() -> None:
    assert FACILITY_ENTRIES.name == "entries"
    assert FACILITY_ENTRIES.parent.name == "osprey_facility"
    assert current_facility_format() == current_facility_format(FACILITY_ENTRIES)
