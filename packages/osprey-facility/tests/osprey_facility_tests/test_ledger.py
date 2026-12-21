"""The ledger entry format: every rule :func:`load_ledger` enforces.

The fixture directories under ``fixtures/ledger/`` are whole ledgers: ``good``
loads clean, and each other one breaks a rule. Single-rule cases start from a
copy of ``good`` in ``tmp_path`` and change one thing, so each error is pinned
to the one change that causes it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import LedgerEntry, entries_between, load_ledger

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ledger"
GOOD = FIXTURES / "good"
AUTOMATIC = "002-rename-machine-key"
GUIDED = "003-move-agent-prompts"
NOTICE = "004-retired-flags-ignored"


def _copy(tmp_path: Path) -> Path:
    directory = tmp_path / "entries"
    shutil.copytree(GOOD, directory)
    return directory


def _edit(directory: Path, folder: str, old: str, new: str) -> None:
    path = directory / folder / "entry.yml"
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{old!r} not in {path}"
    path.write_text(text.replace(old, new), encoding="utf-8")


def _only_error(directory: Path, row: str = "facility") -> str:
    entries, errors = load_ledger(directory, row)
    assert len(errors) == 1, errors
    return errors[0]


# --- the good ledger --------------------------------------------------------


def test_the_good_ledger_loads_clean_in_format_order() -> None:
    entries, errors = load_ledger(GOOD, "facility")

    assert errors == []
    assert entries == [
        LedgerEntry(
            slug="rename-machine-key",
            row="facility",
            format=2,
            kind="automatic",
            warn_from="2026.9",
            refuse_from="2026.10",
            files=("profile.yml",),
            note="The profile names its machine under `machine:`; the step renames the key.",
            path=GOOD / AUTOMATIC,
        ),
        LedgerEntry(
            slug="move-agent-prompts",
            row="facility",
            format=3,
            kind="guided",
            warn_from=None,
            refuse_from="2026.12",
            files=("agent/**",),
            note="Agent prompts move under `agent/`; the guide says which prompt goes where.",
            path=GOOD / GUIDED,
        ),
        LedgerEntry(
            slug="retired-flags-ignored",
            row="facility",
            format=4,
            kind="notice",
            warn_from=None,
            refuse_from="2026.12",
            files=(),
            note="Retired flags are ignored from this release on.",
            path=GOOD / NOTICE,
        ),
    ]


def test_a_month_compares_as_a_number_so_2026_9_warns_before_2026_10() -> None:
    # As strings "2026.9" > "2026.10"; as (year, month) it comes first.
    entries, errors = load_ledger(GOOD, "facility")
    assert errors == []
    assert (entries[0].warn_from, entries[0].refuse_from) == ("2026.9", "2026.10")


def test_a_missing_directory_holds_no_entry(tmp_path: Path) -> None:
    assert load_ledger(tmp_path / "absent", "facility") == ([], [])


def test_an_empty_directory_holds_no_entry(tmp_path: Path) -> None:
    assert load_ledger(tmp_path, "deployment") == ([], [])


def test_hidden_names_beside_the_entries_are_skipped(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    (directory / ".DS_Store").write_text("", encoding="utf-8")
    (directory / ".cache").mkdir()
    entries, errors = load_ledger(directory, "facility")
    assert errors == []
    assert [entry.format for entry in entries] == [2, 3, 4]


def test_an_unknown_row_is_a_caller_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="row must be one of"):
        load_ledger(tmp_path, "tool_names")


# --- the fixture ledgers that break a rule ---------------------------------


def test_an_unquoted_date_is_refused_with_quote_the_date() -> None:
    directory = FIXTURES / "unquoted-date"
    entries, errors = load_ledger(directory, "facility")
    assert entries == []
    assert len(errors) == 1, errors
    assert errors[0].startswith(f"{directory / AUTOMATIC}: ")
    assert "`refuse_from`" in errors[0]
    assert "quote the date" in errors[0]


def test_an_example_slot_holding_only_a_hidden_file_is_empty() -> None:
    directory = FIXTURES / "empty-example"
    entries, errors = load_ledger(directory, "facility")
    assert entries == []
    assert len(errors) == 1, errors
    assert errors[0].startswith(f"{directory / '002-move-agent-prompts'}: ")
    assert "`example/before/`" in errors[0]


def test_a_directory_with_three_faults_reports_all_three() -> None:
    directory = FIXTURES / "three-faults"
    entries, errors = load_ledger(directory, "facility")

    assert [entry.format for entry in entries] == [5]
    assert len(errors) == 3, errors
    unknown, warned_notice, gap = errors
    assert unknown.startswith(f"{directory / AUTOMATIC}: ")
    assert "`owner` is not an entry field" in unknown
    assert warned_notice.startswith(f"{directory / '003-retired-flags-ignored'}: ")
    assert "`warn_from`" in warned_notice
    assert gap.startswith(f"{directory}: ")
    assert "no entry folder has format 4" in gap


# --- one rule at a time ----------------------------------------------------


@pytest.mark.parametrize(
    ("folder", "old", "new", "says"),
    [
        pytest.param(
            AUTOMATIC, "row: facility", "row: deployment", "`row` is 'deployment'", id="row"
        ),
        pytest.param(
            AUTOMATIC, "format: 2", "format: 7", "folder prefix is 002", id="format-prefix"
        ),
        pytest.param(
            AUTOMATIC, "format: 2", 'format: "2"', "`format` must be a whole", id="format-str"
        ),
        pytest.param(
            AUTOMATIC, "format: 2", "format: true", "`format` must be a whole", id="format-bool"
        ),
        pytest.param(
            AUTOMATIC, "kind: automatic", "kind: manual", "`kind` must be one of", id="kind"
        ),
        pytest.param(
            AUTOMATIC, 'warn_from: "2026.9"', "warn_from: 2026.9", "quote the date", id="warn-float"
        ),
        pytest.param(
            AUTOMATIC,
            'refuse_from: "2026.10"',
            'refuse_from: "2026.13"',
            "<year>.<month>",
            id="month-13",
        ),
        pytest.param(
            AUTOMATIC,
            'refuse_from: "2026.10"',
            'refuse_from: "2026.09"',
            "<year>.<month>",
            id="month-09",
        ),
        pytest.param(
            AUTOMATIC,
            'refuse_from: "2026.10"',
            'refuse_from: "26.10"',
            "<year>.<month>",
            id="year-short",
        ),
        pytest.param(
            AUTOMATIC,
            'refuse_from: "2026.10"',
            'refuse_from: "2026.8"',
            "`refuse_from` comes before `warn_from`",
            id="refuse-before-warn",
        ),
        pytest.param(
            AUTOMATIC,
            'refuse_from: "2026.10"',
            'refuse_from: "2025.12"',
            "`refuse_from` comes before `warn_from`",
            id="refuse-year-before-warn",
        ),
        pytest.param(
            AUTOMATIC, 'files: ["profile.yml"]', "files: []", "`files` must be", id="files-empty"
        ),
        pytest.param(
            AUTOMATIC,
            'files: ["profile.yml"]',
            "files: profile.yml",
            "`files` must be",
            id="files-str",
        ),
        pytest.param(
            AUTOMATIC, 'files: ["profile.yml"]', "files: [1]", "`files` must be", id="files-int"
        ),
        pytest.param(
            GUIDED, 'files: ["agent/**"]\n', "", "`files` is required", id="files-missing"
        ),
        pytest.param(
            AUTOMATIC,
            "note: The",
            "nope: 1\nnote: The",
            "`nope` is not an entry field",
            id="unknown",
        ),
        pytest.param(
            NOTICE,
            "note: Retired flags are ignored from this release on.",
            "note: 3",
            "`note`",
            id="note-int",
        ),
        pytest.param(
            NOTICE,
            "kind: notice",
            'kind: notice\nwarn_from: "2026.9"',
            "takes no `warn_from`",
            id="notice-warn",
        ),
        pytest.param(AUTOMATIC, "kind: automatic\n", "", "`kind` is required", id="kind-missing"),
        pytest.param(
            NOTICE, 'refuse_from: "2026.12"\n', "", "`refuse_from` is required", id="refuse-missing"
        ),
        pytest.param(
            GUIDED,
            "kind: guided",
            "kind: guided\nkind: guided",
            "appears twice",
            id="duplicate-key",
        ),
        pytest.param(GUIDED, "row: facility", "1: facility", "must be a field name", id="int-key"),
        pytest.param(GUIDED, "row: facility", "row: [facility", "not valid YAML", id="bad-yaml"),
    ],
)
def test_each_rule_names_the_folder_and_the_rule(
    tmp_path: Path, folder: str, old: str, new: str, says: str
) -> None:
    directory = _copy(tmp_path)
    _edit(directory, folder, old, new)
    error = _only_error(directory)
    assert error.startswith(f"{directory / folder}: ")
    assert says in error


def test_an_empty_note_is_refused(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    _edit(directory, NOTICE, "note: Retired flags are ignored from this release on.", "note: '  '")
    error = _only_error(directory)
    assert "`note` must be a paragraph" in error


def test_an_entry_file_that_is_not_a_mapping_is_refused(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    (directory / NOTICE / "entry.yml").write_text("- a list\n", encoding="utf-8")
    assert "must be a mapping" in _only_error(directory)


def test_a_folder_without_an_entry_file_is_refused(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    (directory / NOTICE / "entry.yml").unlink()
    error = _only_error(directory)
    assert error.startswith(f"{directory / NOTICE}: ")
    assert "`entry.yml`" in error


def test_a_notice_may_list_files(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    _edit(directory, NOTICE, "kind: notice", 'kind: notice\nfiles: ["flags.yml"]')
    entries, errors = load_ledger(directory, "facility")
    assert errors == []
    assert entries[2].files == ("flags.yml",)


# --- slots by kind ---------------------------------------------------------


@pytest.mark.parametrize(
    ("folder", "remove", "says"),
    [
        pytest.param(AUTOMATIC, "step.py", "`step.py`; add it", id="automatic-without-step"),
        pytest.param(GUIDED, "guide.md", "`guide.md`; add it", id="guided-without-guide"),
        pytest.param(AUTOMATIC, "example/after", "`example/after/`", id="automatic-without-after"),
        pytest.param(GUIDED, "example/before", "`example/before/`", id="guided-without-before"),
    ],
)
def test_a_missing_slot_is_refused(tmp_path: Path, folder: str, remove: str, says: str) -> None:
    directory = _copy(tmp_path)
    target = directory / folder / remove
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    error = _only_error(directory)
    assert error.startswith(f"{directory / folder}: ")
    assert says in error


@pytest.mark.parametrize(
    ("folder", "add", "says"),
    [
        pytest.param(
            GUIDED, "step.py", "`step.py` belongs only to an automatic", id="guided-with-step"
        ),
        pytest.param(NOTICE, "step.py", "`step.py` belongs only", id="notice-with-step"),
        pytest.param(AUTOMATIC, "guide.md", "`guide.md` belongs only", id="automatic-with-guide"),
        pytest.param(NOTICE, "guide.md", "`guide.md` belongs only", id="notice-with-guide"),
        pytest.param(
            NOTICE, "example/before/x.yml", "a notice holds no `example/`", id="notice-with-example"
        ),
    ],
)
def test_a_slot_of_another_kind_is_refused(
    tmp_path: Path, folder: str, add: str, says: str
) -> None:
    directory = _copy(tmp_path)
    target = directory / folder / add
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("x\n", encoding="utf-8")
    error = _only_error(directory)
    assert error.startswith(f"{directory / folder}: ")
    assert says in error


def test_an_example_file_deep_in_the_slot_counts(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    # The guided example/before holds only prompts/system.md, one level down.
    entries, errors = load_ledger(directory, "facility")
    assert errors == []
    assert (directory / GUIDED / "example" / "before" / "prompts" / "system.md").is_file()


# --- the directory and the sequence ----------------------------------------


def test_a_folder_without_a_number_prefix_is_refused(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    (directory / "rename-things").mkdir()
    error = _only_error(directory)
    assert error.startswith(f"{directory / 'rename-things'}: ")
    assert "`<format:03d>-<slug>`" in error


def test_a_two_digit_prefix_is_not_a_format_folder(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    shutil.copytree(directory / NOTICE, directory / "04-retired-flags-ignored")
    shutil.rmtree(directory / NOTICE)
    entries, errors = load_ledger(directory, "facility")
    assert len(errors) == 1, errors
    assert "`<format:03d>-<slug>`" in errors[0]


def test_a_loose_file_beside_the_entries_is_refused(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    (directory / "README.md").write_text("notes\n", encoding="utf-8")
    error = _only_error(directory)
    assert error.startswith(f"{directory / 'README.md'}: ")


def test_two_folders_with_one_format_each_name_the_clash(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    shutil.copytree(directory / NOTICE, directory / "004-other-notice")
    entries, errors = load_ledger(directory, "facility")
    assert len(errors) == 2, errors
    for error, folder in zip(errors, ("004-other-notice", NOTICE), strict=True):
        assert error.startswith(f"{directory / folder}: ")
        assert "format 4 is used by `004-other-notice`, `004-retired-flags-ignored`" in error


def test_formats_start_at_2(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    shutil.copytree(directory / NOTICE, directory / "001-first")
    _edit(directory, "001-first", "format: 4", "format: 1")
    entries, errors = load_ledger(directory, "facility")
    assert len(errors) == 1, errors
    assert errors[0].startswith(f"{directory / '001-first'}: ")
    assert "formats start at 2" in errors[0]


def test_a_gap_in_the_formats_is_named(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    shutil.copytree(directory / GUIDED, directory / "005-move-agent-prompts")
    shutil.rmtree(directory / GUIDED)
    _edit(directory, "005-move-agent-prompts", "format: 3", "format: 5")
    error = _only_error(directory)
    assert error.startswith(f"{directory}: ")
    assert "no entry folder has format 3" in error


def test_a_broken_entry_still_holds_its_place_in_the_sequence(tmp_path: Path) -> None:
    # A broken entry 3 is one error, not also a gap between 2 and 4.
    directory = _copy(tmp_path)
    _edit(directory, GUIDED, "kind: guided", "kind: manual")
    entries, errors = load_ledger(directory, "facility")
    assert [entry.format for entry in entries] == [2, 4]
    assert len(errors) == 1, errors


def test_every_fault_of_one_entry_is_reported(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    _edit(directory, AUTOMATIC, "row: facility", "row: deployment")
    _edit(directory, AUTOMATIC, 'refuse_from: "2026.10"', "refuse_from: 2026.10")
    (directory / AUTOMATIC / "step.py").unlink()
    entries, errors = load_ledger(directory, "facility")
    assert len(errors) == 3, errors
    assert all(error.startswith(f"{directory / AUTOMATIC}: ") for error in errors)


# --- entries_between -------------------------------------------------------


@pytest.mark.parametrize(
    ("after", "upto", "formats"),
    [
        pytest.param(1, 4, [2, 3, 4], id="all"),
        pytest.param(2, 4, [3, 4], id="after-is-done"),
        pytest.param(1, 3, [2, 3], id="upto-is-included"),
        pytest.param(4, 4, [], id="current"),
        pytest.param(5, 4, [], id="newer"),
    ],
)
def test_entries_between_takes_after_exclusive_and_upto_inclusive(
    after: int, upto: int, formats: list[int]
) -> None:
    entries, _ = load_ledger(GOOD, "facility")
    assert [entry.format for entry in entries_between(reversed(entries), after, upto)] == formats


# --- the entries this package ships ----------------------------------------


def test_the_facility_entries_this_package_ships_meet_the_format() -> None:
    if not FACILITY_ENTRIES.is_dir():
        pytest.skip("osprey-facility ships no facility entry yet")
    entries, errors = load_ledger(FACILITY_ENTRIES, "facility")
    assert errors == []
    assert entries, f"{FACILITY_ENTRIES} holds no entry folder"
