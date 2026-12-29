"""The format stamp: every reading rule on literal stamp text, and the current number.

A stamp file is a YAML mapping of ``<row>: <int>``. These tests write stamp
files as literal text and pin what :func:`read_stamp_file` reports for each
shape a file can take, then pin how :func:`current_facility_format` derives the
number from the entry folders it is pointed at, then pin every rule of
:func:`write_stamp_file` and the recorded release it keeps in the deployment
stamp.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

import osprey_facility.format_stamp as format_stamp
from osprey_facility.format_stamp import (
    _RELEASE_KEY,
    FACILITY_ENTRIES,
    FORMAT_STAMP_NAME,
    StampRead,
    StampWriteError,
    current_facility_format,
    read_facility_stamp,
    read_stamp_file,
    write_facility_stamp,
    write_stamp_file,
)
from osprey_facility_tests._harness import REPO_ROOT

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


#: Lines on which PyYAML raises something other than a parse error, with what the error says.
UNREADABLE_VALUES = [
    pytest.param("later: 2026-13-45\n", "month must be in 1..12", id="impossible-date"),
    pytest.param("later: !!int foo\n", "invalid literal for int()", id="tagged-int"),
    pytest.param("later: !!int ''\n", "does not fit its tag", id="tagged-empty-int"),
    pytest.param("later: !!bool foo\n", "does not fit its tag", id="tagged-bool"),
    pytest.param("later: !!timestamp foo\n", "does not fit its tag", id="tagged-timestamp"),
    pytest.param("later: {[a]: 1}\n", "found unhashable key", id="unhashable-key"),
    pytest.param("later: " + "[" * 5000 + "]" * 5000 + "\n", "nests too deeply", id="deep"),
    pytest.param(
        'later: "\\UFFFFFFFF"\n', "character that does not exist", id="impossible-character"
    ),
]


@pytest.mark.parametrize(("line", "problem"), UNREADABLE_VALUES)
def test_a_value_that_cannot_be_read_is_reported_as_invalid_yaml(
    tmp_path: Path, line: str, problem: str
) -> None:
    path = _stamp(tmp_path, HEADER + "facility: 2\n" + line)
    read = read_stamp_file(path, "facility")
    assert read.present
    assert read.number is None
    assert read.unknown_rows == {}
    assert read.error is not None
    assert read.error.startswith(f"{path}: the stamp is not valid YAML (")
    assert problem in read.error
    assert read.error.endswith("; write it as `facility: <number>`")
    assert "\n" not in read.error


def test_an_own_row_whose_tag_does_not_fit_is_an_error(tmp_path: Path) -> None:
    path = _deployment(tmp_path, HEADER + "deployment: !!int foo\n")
    read = read_stamp_file(path, "deployment")
    assert read.number is None
    assert read.error is not None
    assert read.error.startswith(f"{path}: the stamp is not valid YAML (")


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


# --- the recorded release -------------------------------------------------

DEPLOYMENT = Path(".osprey") / "format"

#: The ``sed`` script the generated pipeline reads the recorded release with.
SED_READ = r's/^osprey_release: "\(.*\)"$/\1/p'
PIPELINE = REPO_ROOT / "src/osprey/templates/deploy/gitlab-ci.yml.j2"


def _deployment(tmp_path: Path, text: str | None = None) -> Path:
    path = tmp_path / DEPLOYMENT
    path.parent.mkdir(exist_ok=True)
    if text is not None:
        path.write_text(text, encoding="utf-8")
    return path


def test_the_release_key_is_osprey_release_and_not_exported() -> None:
    assert _RELEASE_KEY == "osprey_release"
    assert not hasattr(format_stamp, "RELEASE_KEY")
    assert "_RELEASE_KEY" not in format_stamp.__all__


@pytest.mark.parametrize(
    "line",
    [
        'osprey_release: "2026.12.0"\n',
        "osprey_release: '2026.12.0'\n",
        "osprey_release: 2026.12.0\n",
        "osprey_release: !!str 2026.12.0\n",
    ],
)
def test_the_release_is_read_from_any_yaml_string_form(tmp_path: Path, line: str) -> None:
    path = _deployment(tmp_path, HEADER + "deployment: 2\n" + line)
    read = read_stamp_file(path, "deployment")
    assert read == StampRead(
        present=True, number=2, unknown_rows={}, error=None, release="2026.12.0"
    )


def test_a_pre_release_is_a_release(tmp_path: Path) -> None:
    path = _deployment(tmp_path, HEADER + 'osprey_release: "2026.12.0rc1"\n')
    assert read_stamp_file(path, "deployment").release == "2026.12.0rc1"


@pytest.mark.parametrize(
    "value",
    ["2026.12", '"not a version"', "[2026, 12]", '""', "null", '" 2026.12.0"'],
)
def test_a_release_that_is_not_a_pep440_string_is_an_error(tmp_path: Path, value: str) -> None:
    path = _deployment(tmp_path, HEADER + f"deployment: 2\nosprey_release: {value}\n")
    read = read_stamp_file(path, "deployment")
    assert read.number is None
    assert read.release is None
    assert read.error is not None
    assert read.error.startswith(f"{path}: `osprey_release` must be an OSPREY release")
    assert "run osprey upgrade" in read.error


def test_the_release_is_never_an_unknown_row_of_the_deployment_stamp(tmp_path: Path) -> None:
    path = _deployment(tmp_path, HEADER + 'deployment: 2\nosprey_release: "2026.12.0"\nx: 1\n')
    assert read_stamp_file(path, "deployment").unknown_rows == {"x": 1}


def test_the_release_in_the_facility_stamp_is_an_unknown_row(tmp_path: Path) -> None:
    path = _stamp(tmp_path, HEADER + 'facility: 2\nosprey_release: "not checked"\n')
    read = read_stamp_file(path, "facility")
    assert read == StampRead(
        present=True,
        number=2,
        unknown_rows={"osprey_release": "not checked"},
        error=None,
        release=None,
    )


def test_a_stamp_without_the_release_reads_none(tmp_path: Path) -> None:
    path = _deployment(tmp_path, HEADER + "deployment: 2\n")
    assert read_stamp_file(path, "deployment").release is None


# --- the writer -----------------------------------------------------------


def test_a_fresh_file_gets_the_header_and_its_row(tmp_path: Path) -> None:
    path = tmp_path / FORMAT_STAMP_NAME
    write_stamp_file(path, "facility", 2, current=2)
    assert path.read_text(encoding="utf-8") == HEADER + "facility: 2\n"


def test_the_written_file_reads_back_with_the_same_row_and_number(tmp_path: Path) -> None:
    path = _deployment(tmp_path)
    write_stamp_file(path, "deployment", 3, current=4, release="2026.12.0")
    assert read_stamp_file(path, "deployment") == StampRead(
        present=True, number=3, unknown_rows={}, error=None, release="2026.12.0"
    )


def test_an_existing_row_is_raised(tmp_path: Path) -> None:
    path = _stamp(tmp_path, HEADER + "facility: 1\n")
    write_stamp_file(path, "facility", 2, current=2)
    assert read_stamp_file(path, "facility").number == 2


def test_unknown_keys_are_kept(tmp_path: Path) -> None:
    path = _stamp(tmp_path, HEADER + "tool_names: 3\nfacility: 1\nfuture_row: [1, 2]\n")
    write_stamp_file(path, "facility", 2, current=2)
    read = read_stamp_file(path, "facility")
    assert read.number == 2
    assert read.unknown_rows == {"tool_names": 3, "future_row": [1, 2]}
    assert path.read_text(encoding="utf-8").startswith(HEADER)


def test_an_existing_unreadable_file_is_refused_with_the_readers_sentence(
    tmp_path: Path,
) -> None:
    path = _stamp(tmp_path, HEADER + "facility: [1\n")
    before = path.read_bytes()
    expected = read_stamp_file(path, "facility").error
    with pytest.raises(StampWriteError) as caught:
        write_stamp_file(path, "facility", 2, current=2)
    assert str(caught.value) == expected
    assert path.read_bytes() == before


@pytest.mark.parametrize(("line", "problem"), UNREADABLE_VALUES)
def test_an_existing_file_with_an_unreadable_value_is_refused_and_kept(
    tmp_path: Path, line: str, problem: str
) -> None:
    path = _stamp(tmp_path, HEADER + "facility: 1\n" + line)
    before = path.read_bytes()
    with pytest.raises(StampWriteError) as caught:
        write_stamp_file(path, "facility", 2, current=2)
    assert str(caught.value) == read_stamp_file(path, "facility").error
    assert problem in str(caught.value)
    assert path.read_bytes() == before


def test_the_write_error_is_a_value_error() -> None:
    assert issubclass(StampWriteError, ValueError)


def test_a_number_above_current_is_refused(tmp_path: Path) -> None:
    path = tmp_path / FORMAT_STAMP_NAME
    with pytest.raises(StampWriteError, match="newer than the 2 this OSPREY knows"):
        write_stamp_file(path, "facility", 3, current=2)
    assert not path.exists()


@pytest.mark.parametrize("number", [0, -1, True])
def test_a_number_that_is_not_a_positive_int_is_refused(tmp_path: Path, number: int) -> None:
    with pytest.raises(StampWriteError, match="positive whole number"):
        write_stamp_file(tmp_path / FORMAT_STAMP_NAME, "facility", number, current=5)


def test_an_existing_row_above_current_is_refused_and_never_lowered(tmp_path: Path) -> None:
    path = _stamp(tmp_path, HEADER + "facility: 5\n")
    before = path.read_bytes()
    with pytest.raises(StampWriteError, match="never lowered"):
        write_stamp_file(path, "facility", 2, current=3)
    assert path.read_bytes() == before


def test_an_unknown_row_name_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StampWriteError, match="not a stamp row"):
        write_stamp_file(tmp_path / "x", "tool_names", 1, current=1)


def test_a_missing_directory_is_refused_and_never_created(tmp_path: Path) -> None:
    path = tmp_path / DEPLOYMENT
    with pytest.raises(StampWriteError, match="does not exist"):
        write_stamp_file(path, "deployment", 1, current=1)
    assert not path.parent.exists()


def test_a_failing_write_leaves_the_old_file_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _stamp(tmp_path, HEADER + "facility: 1\n")
    before = path.read_bytes()

    def refuse(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", refuse)
    with pytest.raises(StampWriteError, match="No space left on device") as caught:
        write_stamp_file(path, "facility", 2, current=2)
    assert isinstance(caught.value.__cause__, OSError)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [FORMAT_STAMP_NAME]


def test_an_existing_file_keeps_its_mode(tmp_path: Path) -> None:
    path = _stamp(tmp_path, HEADER + "facility: 1\n")
    path.chmod(0o600)
    write_stamp_file(path, "facility", 2, current=2)
    assert path.stat().st_mode & 0o777 == 0o600


def test_an_unchanged_write_leaves_the_file_untouched(tmp_path: Path) -> None:
    path = _deployment(tmp_path)
    write_stamp_file(path, "deployment", 2, current=2, release="2026.12.0")
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    inode = path.stat().st_ino
    write_stamp_file(path, "deployment", 2, current=2, release="2026.12.0")
    write_stamp_file(path, "deployment", 2, current=2)
    assert path.stat().st_mtime_ns == 1_000_000_000
    assert path.stat().st_ino == inode


def test_a_hand_formatted_stamp_is_rewritten_canonical(tmp_path: Path) -> None:
    path = _deployment(tmp_path, "deployment:   2\nosprey_release: '2026.12.0'\n")
    write_stamp_file(path, "deployment", 2, current=2)
    assert path.read_text(encoding="utf-8") == (
        HEADER + 'deployment: 2\nosprey_release: "2026.12.0"\n'
    )


# --- the writer and the recorded release ------------------------------------


def test_the_release_is_written_as_the_canonical_double_quoted_line(tmp_path: Path) -> None:
    path = _deployment(tmp_path)
    write_stamp_file(path, "deployment", 1, current=1, release="2026.12.0")
    assert path.read_text(encoding="utf-8") == (
        HEADER + 'deployment: 1\nosprey_release: "2026.12.0"\n'
    )


@pytest.mark.parametrize(
    "line", ["osprey_release: '2026.12.0rc1'\n", "osprey_release: 2026.12.0rc1\n"]
)
def test_a_kept_release_is_kept_byte_for_byte_on_the_canonical_line(
    tmp_path: Path, line: str
) -> None:
    path = _deployment(tmp_path, HEADER + "deployment: 1\n" + line)
    write_stamp_file(path, "deployment", 2, current=2)
    assert 'osprey_release: "2026.12.0rc1"\n' in path.read_text(encoding="utf-8")
    assert read_stamp_file(path, "deployment").release == "2026.12.0rc1"


def test_a_given_release_replaces_the_recorded_one_newer_or_older(tmp_path: Path) -> None:
    path = _deployment(tmp_path, HEADER + 'deployment: 2\nosprey_release: "2026.12.0"\n')
    write_stamp_file(path, "deployment", 2, current=2, release="2026.11.1")
    assert read_stamp_file(path, "deployment").release == "2026.11.1"
    assert path.read_text(encoding="utf-8").count("osprey_release") == 1


def test_no_release_given_and_none_recorded_writes_none(tmp_path: Path) -> None:
    path = _deployment(tmp_path)
    write_stamp_file(path, "deployment", 1, current=1)
    assert "osprey_release" not in path.read_text(encoding="utf-8")


def test_a_release_for_the_facility_stamp_is_refused(tmp_path: Path) -> None:
    path = tmp_path / FORMAT_STAMP_NAME
    with pytest.raises(StampWriteError, match="recorded only in .osprey/format"):
        write_stamp_file(path, "facility", 1, current=1, release="2026.12.0")
    assert not path.exists()


@pytest.mark.parametrize("release", ["not a version", "", " 2026.12.0", '2026.12.0"'])
def test_a_release_that_is_not_pep440_is_refused(tmp_path: Path, release: str) -> None:
    path = _deployment(tmp_path)
    with pytest.raises(StampWriteError, match="must be an OSPREY release"):
        write_stamp_file(path, "deployment", 1, current=1, release=release)
    assert not path.exists()


def test_the_release_in_a_facility_stamp_is_kept_as_an_unknown_row(tmp_path: Path) -> None:
    path = _stamp(tmp_path, HEADER + 'facility: 1\nosprey_release: "x"\n')
    write_stamp_file(path, "facility", 2, current=2)
    assert read_stamp_file(path, "facility").unknown_rows == {"osprey_release": "x"}


def test_the_generated_pipeline_reads_the_release_with_this_script() -> None:
    assert f"sed -n '{SED_READ}' {DEPLOYMENT}" in PIPELINE.read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("sed") is None, reason="needs sed")
@pytest.mark.parametrize("release", ["2026.12.0", "2026.12.0rc1", "2027.1.3.post1"])
def test_the_written_release_is_what_the_pipelines_sed_reads(tmp_path: Path, release: str) -> None:
    path = _deployment(tmp_path, HEADER + "deployment: 1\nfuture_row: 2\n")
    write_stamp_file(path, "deployment", 2, current=2, release=release)
    read = subprocess.run(
        ["sed", "-n", SED_READ, str(path)], capture_output=True, text=True, check=True
    )
    assert read.stdout == release + "\n"
    # A later write without a release keeps the line the pipeline reads.
    write_stamp_file(path, "deployment", 2, current=3)
    read = subprocess.run(
        ["sed", "-n", SED_READ, str(path)], capture_output=True, text=True, check=True
    )
    assert read.stdout == release + "\n"


# --- write_facility_stamp ---------------------------------------------------


def test_the_facility_stamp_is_written_at_the_tree_root(tmp_path: Path) -> None:
    write_facility_stamp(tmp_path, 2, current=2)
    assert read_facility_stamp(tmp_path).number == 2


def test_the_facility_writer_defaults_current_to_the_shipped_format(tmp_path: Path) -> None:
    write_facility_stamp(tmp_path, current_facility_format())
    with pytest.raises(StampWriteError, match="newer than"):
        write_facility_stamp(tmp_path, current_facility_format() + 1)


def test_a_missing_facility_root_is_refused_and_never_created(tmp_path: Path) -> None:
    root = tmp_path / "facility"
    with pytest.raises(StampWriteError, match="facility tree does not exist"):
        write_facility_stamp(root, 1, current=1)
    assert not root.exists()
