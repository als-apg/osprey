"""The ledger entry format: every rule :func:`check_ledger` enforces, and what loading leaves out.

The fixture directories under ``fixtures/ledger/`` are whole ledgers: ``good``
loads clean, and each other one breaks a rule. Single-rule cases start from a
copy of ``good`` in ``tmp_path`` and change one thing, so each error is pinned
to the one change that causes it.
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

import osprey_facility.ledger as ledger
from osprey_connectors.safety_file import atomic_replace
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import (
    LedgerEntry,
    check_ledger,
    entries_between,
    load_ledger,
    verify_examples,
)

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
    entries, errors = check_ledger(directory, row)
    assert len(errors) == 1, errors
    return errors[0]


# --- loading a ledger to judge a repository ----------------------------------


def _without_an_example(directory: Path) -> None:
    shutil.rmtree(directory / AUTOMATIC / "example" / "after")


def _with_an_import_no_entry_may_make(directory: Path) -> None:
    path = directory / AUTOMATIC / "step.py"
    path.write_text(
        "import osprey_facility.ledger\n" + path.read_text(encoding="utf-8"), encoding="utf-8"
    )


@pytest.mark.parametrize("fault", [_without_an_example, _with_an_import_no_entry_may_make])
def test_loading_reads_the_entry_file_and_leaves_examples_and_code_to_the_check(
    tmp_path: Path, fault: Callable[[Path], None]
) -> None:
    directory = _copy(tmp_path)
    sound, _ = check_ledger(directory, "facility")
    fault(directory)

    assert load_ledger(directory, "facility") == (sound, [])
    entries, errors = check_ledger(directory, "facility")
    assert [error.split(": ")[0] for error in errors] == [str(directory / AUTOMATIC)]
    assert AUTOMATIC not in [entry.path.name for entry in entries]


def test_loading_reports_an_entry_file_the_check_reports(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    _edit(directory, AUTOMATIC, "row: facility", "row: deployment")

    assert load_ledger(directory, "facility") == check_ledger(directory, "facility")
    assert load_ledger(directory, "facility")[1]


# --- the good ledger --------------------------------------------------------


def test_the_good_ledger_loads_clean_in_format_order() -> None:
    entries, errors = check_ledger(GOOD, "facility")

    assert errors == []
    assert entries == [
        LedgerEntry(
            slug="rename-machine-key",
            row="facility",
            format=2,
            kind="automatic",
            # As text "2026.9" comes after "2026.10"; as a month it comes before.
            warn_from="2026.9",
            refuse_from="2026.10",
            files=("profile.yml",),
            title="The machine is named under `machine:`",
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
            title="Move the agent prompts",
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
            title="Retired flags are ignored",
            note="Retired flags are ignored from this release on.",
            path=GOOD / NOTICE,
        ),
    ]


def test_a_missing_directory_holds_no_entry(tmp_path: Path) -> None:
    assert check_ledger(tmp_path / "absent", "facility") == ([], [])


def test_an_empty_directory_holds_no_entry(tmp_path: Path) -> None:
    assert check_ledger(tmp_path, "deployment") == ([], [])


def test_hidden_names_beside_the_entries_are_skipped(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    (directory / ".DS_Store").write_text("", encoding="utf-8")
    (directory / ".cache").mkdir()
    entries, errors = check_ledger(directory, "facility")
    assert errors == []
    assert [entry.format for entry in entries] == [2, 3, 4]


def test_an_unknown_row_is_a_caller_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="row must be one of"):
        check_ledger(tmp_path, "tool_names")


# --- the fixture ledgers that break a rule ---------------------------------


def test_an_unquoted_date_is_refused_with_quote_the_date() -> None:
    directory = FIXTURES / "unquoted-date"
    entries, errors = check_ledger(directory, "facility")
    assert entries == []
    assert len(errors) == 1, errors
    assert errors[0].startswith(f"{directory / AUTOMATIC}: ")
    assert "`refuse_from`" in errors[0]
    assert "quote the date" in errors[0]


def test_an_example_slot_holding_only_a_hidden_file_is_empty() -> None:
    directory = FIXTURES / "empty-example"
    entries, errors = check_ledger(directory, "facility")
    assert entries == []
    assert len(errors) == 1, errors
    assert errors[0].startswith(f"{directory / '002-move-agent-prompts'}: ")
    assert "`example/before/`" in errors[0]


def test_a_directory_with_three_faults_reports_all_three() -> None:
    directory = FIXTURES / "three-faults"
    entries, errors = check_ledger(directory, "facility")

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
        pytest.param(AUTOMATIC, "title: ", "# title: ", "`title` is required", id="title-missing"),
        pytest.param(NOTICE, "flags are ignored'", "flags go.'", "no full stop", id="title-stop"),
        pytest.param(
            NOTICE, "flags are ignored'", f"{'flags ' * 12}'", "at most 72", id="title-long"
        ),
        pytest.param(
            GUIDED, "kind: guided", "kind: guided\ntitle: x", "remove `title`", id="title-guided"
        ),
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
    entries, errors = check_ledger(directory, "facility")
    assert errors == []
    assert entries[2].files == ("flags.yml",)


# --- slots by kind ---------------------------------------------------------


@pytest.mark.parametrize(
    ("folder", "remove", "says"),
    [
        pytest.param(AUTOMATIC, "step.py", "`step.py`; add it", id="automatic-without-step"),
        pytest.param(GUIDED, "guide.md", "`guide.md`; add it", id="guided-without-guide"),
        pytest.param(GUIDED, "check.py", "`check.py`; add it", id="guided-without-check"),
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
        pytest.param(
            AUTOMATIC, "check.py", "`check.py` belongs only to a guided", id="automatic-with-check"
        ),
        pytest.param(NOTICE, "check.py", "`check.py` belongs only", id="notice-with-check"),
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


# --- entry code, read statically --------------------------------------------


def _write_code(directory: Path, folder: str, source: str) -> Path:
    slot = "step.py" if folder == AUTOMATIC else "check.py"
    path = directory / folder / slot
    path.write_text(source, encoding="utf-8")
    return path


def _deployment_copy(tmp_path: Path) -> Path:
    directory = _copy(tmp_path)
    for folder in (AUTOMATIC, GUIDED, NOTICE):
        _edit(directory, folder, "row: facility", "row: deployment")
    return directory


PLAN = "def plan(root):\n    return {}\n"
REMAINING = "def remaining(root):\n    return []\n"


@pytest.mark.parametrize(
    ("folder", "source"),
    [
        pytest.param(AUTOMATIC, f"import os.path\nimport json\n{PLAN}", id="stdlib"),
        pytest.param(AUTOMATIC, f"from __future__ import annotations\n{PLAN}", id="future"),
        pytest.param(AUTOMATIC, f"import yaml\n{PLAN}", id="yaml"),
        pytest.param(GUIDED, f"from yaml import safe_load\n{REMAINING}", id="from-yaml"),
        pytest.param(
            AUTOMATIC, "def plan(root):\n    import re\n    return {}\n", id="nested-stdlib"
        ),
    ],
)
def test_entry_code_may_import_the_standard_library_and_yaml(
    tmp_path: Path, folder: str, source: str
) -> None:
    directory = _copy(tmp_path)
    _write_code(directory, folder, source)
    assert check_ledger(directory, "facility")[1] == []


@pytest.mark.parametrize(
    ("folder", "source", "says"),
    [
        pytest.param(
            AUTOMATIC, f"import osprey\n{PLAN}", "imports `osprey`; an entry never", id="osprey"
        ),
        pytest.param(
            GUIDED,
            f"from osprey_facility.ledger import load_ledger\n{REMAINING}",
            "imports `osprey_facility.ledger`; an entry never",
            id="osprey-facility",
        ),
        pytest.param(
            AUTOMATIC,
            "def plan(root):\n    import osprey.cli\n    return {}\n",
            "imports `osprey.cli`",
            id="nested-osprey",
        ),
        pytest.param(
            AUTOMATIC,
            f"import requests\n{PLAN}",
            "imports only the standard library and `yaml`",
            id="third-party",
        ),
        pytest.param(
            AUTOMATIC,
            f"import ruamel.yaml\n{PLAN}",
            "a facility entry imports only the standard library and `yaml`",
            id="ruamel-in-facility",
        ),
        pytest.param(AUTOMATIC, f"from . import helper\n{PLAN}", "relative import", id="relative"),
        pytest.param(AUTOMATIC, "def plan(root:\n", "is not valid Python", id="syntax"),
        pytest.param(AUTOMATIC, "def run(root):\n    return {}\n", "`plan(root)`", id="no-plan"),
        pytest.param(
            AUTOMATIC,
            "class Step:\n    def plan(self, root):\n        return {}\n",
            "`plan(root)`",
            id="plan-in-class",
        ),
        pytest.param(AUTOMATIC, "plan = dict\n", "`plan(root)`", id="plan-not-a-def"),
        pytest.param(GUIDED, PLAN, "`remaining(root)`", id="no-remaining"),
    ],
)
def test_entry_code_breaking_the_static_rules_is_refused(
    tmp_path: Path, folder: str, source: str, says: str
) -> None:
    directory = _copy(tmp_path)
    path = _write_code(directory, folder, source)
    error = _only_error(directory)
    assert error.startswith(f"{directory / folder}: ")
    assert f"`{path.name}`" in error
    assert says in error


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(f"import ruamel.yaml\n{PLAN}", id="import"),
        pytest.param(f"from ruamel.yaml import YAML\n{PLAN}", id="from"),
        pytest.param(f"from ruamel import yaml\n{PLAN}", id="from-ruamel"),
    ],
)
def test_a_deployment_entry_may_also_import_ruamel_yaml(tmp_path: Path, source: str) -> None:
    directory = _deployment_copy(tmp_path)
    _write_code(directory, AUTOMATIC, source)
    assert check_ledger(directory, "deployment")[1] == []


def test_a_deployment_entry_imports_no_other_ruamel_module(tmp_path: Path) -> None:
    directory = _deployment_copy(tmp_path)
    _write_code(directory, AUTOMATIC, f"import ruamel.other\n{PLAN}")
    error = _only_error(directory, "deployment")
    assert "imports `ruamel.other`" in error
    assert "`yaml` and `ruamel.yaml`" in error


def test_every_bad_import_of_one_file_is_reported(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    _write_code(directory, AUTOMATIC, f"import osprey\nimport requests\n{PLAN}")
    entries, errors = check_ledger(directory, "facility")
    assert len(errors) == 2, errors


def test_loading_never_executes_entry_code(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    marker = tmp_path / "ran"
    for folder in (AUTOMATIC, GUIDED):
        path = _write_code(directory, folder, "")
        slot_function = PLAN if folder == AUTOMATIC else REMAINING
        path.write_text(f"open({str(marker)!r}, 'w').close()\n{slot_function}", encoding="utf-8")
    entries, errors = check_ledger(directory, "facility")
    assert errors == []
    assert len(entries) == 3
    assert not marker.exists()


# --- verify_examples: entry code run on its examples ------------------------


def _entry(directory: Path, folder: str) -> LedgerEntry:
    entries, errors = check_ledger(directory, "facility")
    assert errors == [], errors
    return next(entry for entry in entries if entry.path == directory / folder)


def test_the_good_entries_meet_their_examples() -> None:
    entries, _ = check_ledger(GOOD, "facility")
    assert [verify_examples(entry) for entry in entries] == [[], [], []]


def test_the_entry_code_runners_are_public_names() -> None:
    assert {"verify_examples", "load_entry_function", "EntryCodeUnloadable"} <= set(ledger.__all__)


@pytest.mark.parametrize(
    ("source", "says"),
    [
        pytest.param(
            "def plan(root):\n    return {'profile.yml': b'machine: LINAC\\n'}\n",
            "`profile.yml` differs",
            id="wrong-bytes",
        ),
        pytest.param(
            "def plan(root):\n    return {}\n",
            "`profile.yml` differs",
            id="does-nothing",
        ),
        pytest.param(
            "def plan(root):\n    return {'profile.yml': None, 'machine.yml': b'machine: SR\\n'}\n",
            "`profile.yml` is missing; `machine.yml` should not be there",
            id="wrong-file",
        ),
        pytest.param(
            "def plan(root):\n    return {'profile.yml': b'machine: SR\\n'}\n",
            "`plan(example/after)` returns `profile.yml`, not `{}`",
            id="not-idempotent",
        ),
        pytest.param(
            "def plan(root):\n    raise ValueError('no profile')\n",
            "`plan(example/before)` raises ValueError: no profile",
            id="raises",
        ),
        pytest.param("def plan(root):\n    return []\n", "not a dict", id="not-a-dict"),
        pytest.param(
            "def plan(root):\n    return {'/etc/passwd': b''}\n",
            "`plan` returns `/etc/passwd`",
            id="absolute",
        ),
        pytest.param(
            "def plan(root):\n    return {'../escape.yml': b''}\n",
            "`plan` returns `../escape.yml`",
            id="dot-dot",
        ),
        pytest.param(
            "def plan(root):\n    return {'profile.yml': 'machine: SR\\n'}\n",
            "give bytes, or None",
            id="text-for-bytes",
        ),
        pytest.param(
            "def plan(root):\n    return {'profile.yml': 'absent.yml'}\n",
            "moves `profile.yml` from `absent.yml`, which does not exist",
            id="move-from-absent",
        ),
        pytest.param(
            "def plan(root):\n    return {'absent.yml': None}\n",
            "deletes `absent.yml`",
            id="delete-absent",
        ),
        pytest.param("raise RuntimeError('boom')\n", "fails to load (RuntimeError", id="load"),
    ],
)
def test_a_step_that_misses_its_examples_is_reported(
    tmp_path: Path, source: str, says: str
) -> None:
    directory = _copy(tmp_path)
    entry = _entry(directory, AUTOMATIC)
    (entry.path / "step.py").write_text(source, encoding="utf-8")
    errors = verify_examples(entry)
    assert errors, "the step was expected to miss its examples"
    assert all(error.startswith(f"{entry.path}: ") for error in errors)
    assert any(says in error for error in errors), errors


def test_a_plan_key_through_a_symlink_out_of_the_root_is_refused(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    entry = _entry(directory, AUTOMATIC)
    (entry.path / "example" / "before" / "out").symlink_to(tmp_path)
    (entry.path / "step.py").write_text(
        "def plan(root):\n    return {'out/escape.yml': b''}\n", encoding="utf-8"
    )
    errors = verify_examples(entry)
    assert any("resolves outside the root" in error for error in errors), errors
    assert not (tmp_path / "escape.yml").exists()


def test_a_plan_writing_through_a_leaf_symlink_inside_the_root_is_refused(
    tmp_path: Path,
) -> None:
    directory = _copy(tmp_path)
    entry = _entry(directory, AUTOMATIC)
    for side, text in (("before", "old\n"), ("after", "new\n")):
        example = entry.path / "example" / side
        shutil.rmtree(example)
        example.mkdir()
        (example / "profile.yml").write_text(text, encoding="utf-8")
        (example / "link.yml").symlink_to("profile.yml")
    (entry.path / "step.py").write_text(
        "def plan(root):\n"
        "    done = (root / 'link.yml').read_bytes() == b'new\\n'\n"
        "    return {} if done else {'link.yml': b'new\\n'}\n",
        encoding="utf-8",
    )
    errors = verify_examples(entry)
    assert any("`link.yml`" in error for error in errors), errors


def test_a_plan_the_example_tree_cannot_take_is_reported_not_raised(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    entry = _entry(directory, AUTOMATIC)
    (entry.path / "step.py").write_text(
        "def plan(root):\n    return {'profile.yml/inner.yml': b''}\n", encoding="utf-8"
    )
    errors = verify_examples(entry)
    assert any("`profile.yml/inner.yml`" in error for error in errors), errors


@pytest.mark.parametrize(
    ("source", "says"),
    [
        pytest.param(REMAINING, "`remaining(example/before)` is empty", id="never-lists"),
        pytest.param(
            "def remaining(root):\n    return ['Move the prompts.']\n",
            "`remaining(example/after)` lists ['Move the prompts.']",
            id="always-lists",
        ),
        pytest.param(
            "def remaining(root):\n    return 'done'\n", "not a list of sentences", id="a-str"
        ),
        pytest.param(
            "def remaining(root):\n    raise OSError('gone')\n",
            "`remaining(example/before)` raises OSError: gone",
            id="raises",
        ),
    ],
)
def test_a_check_that_misses_its_examples_is_reported(
    tmp_path: Path, source: str, says: str
) -> None:
    directory = _copy(tmp_path)
    entry = _entry(directory, GUIDED)
    (entry.path / "check.py").write_text(source, encoding="utf-8")
    errors = verify_examples(entry)
    assert all(error.startswith(f"{entry.path}: ") for error in errors)
    assert any(says in error for error in errors), errors


def test_verify_examples_never_touches_the_examples(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    entry = _entry(directory, AUTOMATIC)
    (entry.path / "step.py").write_text(
        "def plan(root):\n"
        "    (root / 'profile.yml').write_text('scribbled')\n"
        "    (root / 'litter.txt').write_text('x')\n"
        "    return {}\n",
        encoding="utf-8",
    )
    verify_examples(entry)
    before = entry.path / "example" / "before"
    assert (before / "profile.yml").read_text(encoding="utf-8") == "ring: SR\n"
    assert sorted(path.name for path in before.iterdir()) == ["profile.yml"]


def test_verify_examples_leaves_no_module_and_no_bytecode_behind(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    modules_before = set(sys.modules)
    for folder in (AUTOMATIC, GUIDED):
        assert verify_examples(_entry(directory, folder)) == []
    assert set(sys.modules) - modules_before == set()
    assert not list(directory.rglob("__pycache__"))


def test_two_entries_with_one_function_name_never_collide(tmp_path: Path) -> None:
    # Both steps are `step.py` defining `plan`; each runs as its own module.
    directory = _copy(tmp_path)
    shutil.copytree(directory / AUTOMATIC, directory / "005-rename-machine-key-again")
    _edit(directory, "005-rename-machine-key-again", "format: 2", "format: 5")
    entries, errors = check_ledger(directory, "facility")
    assert errors == []
    assert [verify_examples(entry) for entry in entries] == [[], [], [], []]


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
    entries, errors = check_ledger(directory, "facility")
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
    entries, errors = check_ledger(directory, "facility")
    assert len(errors) == 2, errors
    for error, folder in zip(errors, ("004-other-notice", NOTICE), strict=True):
        assert error.startswith(f"{directory / folder}: ")
        assert "format 4 is used by `004-other-notice`, `004-retired-flags-ignored`" in error


def test_formats_start_at_2(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    shutil.copytree(directory / NOTICE, directory / "001-first")
    _edit(directory, "001-first", "format: 4", "format: 1")
    entries, errors = check_ledger(directory, "facility")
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
    entries, errors = check_ledger(directory, "facility")
    assert [entry.format for entry in entries] == [2, 4]
    assert len(errors) == 1, errors


def test_every_fault_of_one_entry_is_reported(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    _edit(directory, AUTOMATIC, "row: facility", "row: deployment")
    _edit(directory, AUTOMATIC, 'refuse_from: "2026.10"', "refuse_from: 2026.10")
    (directory / AUTOMATIC / "step.py").unlink()
    entries, errors = check_ledger(directory, "facility")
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
    entries, _ = check_ledger(GOOD, "facility")
    assert [entry.format for entry in entries_between(reversed(entries), after, upto)] == formats


# --- the entries this package ships ----------------------------------------


def test_the_facility_entries_this_package_ships_meet_the_format() -> None:
    entries, errors = check_ledger(FACILITY_ENTRIES, "facility")
    assert errors == []
    assert entries, f"{FACILITY_ENTRIES} holds no entry folder"
    assert [error for entry in entries for error in verify_examples(entry)] == []


# --- example cases: one folder per case ------------------------------------


def _as_cases(directory: Path, folder: str, cases: dict[str, dict[str, dict[str, str]]]) -> None:
    """Replace ``folder``'s example with one folder per case, each side's files as given."""
    example = directory / folder / "example"
    shutil.rmtree(example)
    for case, sides in cases.items():
        for side, files in sides.items():
            if side == "remaining.yml":
                (example / case).mkdir(parents=True, exist_ok=True)
                (example / case / side).write_text(str(files), encoding="utf-8")
                continue
            for name, text in files.items():
                path = example / case / side / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")


_RENAMED = {"before": {"profile.yml": "ring: SR\n"}, "after": {"profile.yml": "machine: SR\n"}}
_UNTOUCHED = {"before": {"other.yml": "x: 1\n"}, "after": {"other.yml": "x: 1\n"}}


def test_an_automatic_entry_meets_every_example_case(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    _as_cases(directory, AUTOMATIC, {"renamed": _RENAMED, "no-profile": _UNTOUCHED})
    assert verify_examples(_entry(directory, AUTOMATIC)) == []


def test_a_case_the_step_misses_is_named(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    wrong = {"before": {"profile.yml": "ring: SR\n"}, "after": {"profile.yml": "ring: SR\n"}}
    _as_cases(directory, AUTOMATIC, {"renamed": _RENAMED, "kept": wrong})
    errors = verify_examples(_entry(directory, AUTOMATIC))
    assert any(
        "`plan(example/kept/before)` applied to `example/kept/before/` does not give "
        "`example/kept/after/`: `profile.yml` differs" in error
        for error in errors
    ), errors
    assert not any("example/renamed" in error for error in errors), errors


def test_a_guided_case_gives_the_sentences_its_remaining_file_lists(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    _as_cases(
        directory,
        GUIDED,
        {
            "unmoved": {
                "before": {"prompts/system.md": "Be brief.\n"},
                "remaining.yml": (
                    '- "Move `prompts/system.md` to `agent/system.md`."\n'
                    '- "Write the system prompt at `agent/system.md`."\n'
                ),
            },
            "done": {"before": {"agent/system.md": "Be brief.\n"}, "remaining.yml": "[]\n"},
        },
    )
    assert verify_examples(_entry(directory, GUIDED)) == []


def test_a_guided_case_giving_other_sentences_is_reported(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    _as_cases(
        directory,
        GUIDED,
        {"done": {"before": {"prompts/system.md": "Be brief.\n"}, "remaining.yml": "[]\n"}},
    )
    errors = verify_examples(_entry(directory, GUIDED))
    assert any(
        "`remaining(example/done/before)` lists" in error
        and "but `example/done/remaining.yml` holds []" in error
        for error in errors
    ), errors


@pytest.mark.parametrize(
    ("folder", "cases", "says"),
    [
        pytest.param(
            GUIDED,
            {"case": {"before": {"prompts/system.md": "x\n"}}},
            "`example/case/remaining.yml` is the YAML list of sentences",
            id="guided-without-remaining",
        ),
        pytest.param(
            GUIDED,
            {"case": {"before": {"prompts/system.md": "x\n"}, "remaining.yml": "a: b\n"}},
            "`example/case/remaining.yml` is the YAML list of sentences",
            id="remaining-not-a-list",
        ),
        pytest.param(
            AUTOMATIC,
            {"case": {"before": {"profile.yml": "ring: SR\n"}}},
            "`example/case/after/` holds at least one file",
            id="automatic-case-without-after",
        ),
        pytest.param(
            AUTOMATIC,
            {"case": {**_RENAMED, "notes": {"n.md": "x\n"}}},
            "`example/case/notes` is not part of a automatic case",
            id="stray-in-a-case",
        ),
    ],
)
def test_a_case_missing_its_slots_is_refused(
    tmp_path: Path, folder: str, cases: dict, says: str
) -> None:
    directory = _copy(tmp_path)
    _as_cases(directory, folder, cases)
    error = _only_error(directory)
    assert error.startswith(f"{directory / folder}: ")
    assert says in error


def test_a_pair_beside_case_folders_is_refused(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    shutil.copytree(
        directory / AUTOMATIC / "example" / "before",
        directory / AUTOMATIC / "example" / "case" / "before",
    )
    error = _only_error(directory)
    assert "either `before/` and `after/`, or one folder per case" in error


# --- trees compare hidden files and directories -----------------------------


def test_a_hidden_file_the_step_leaves_behind_is_a_difference(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    entry = _entry(directory, AUTOMATIC)
    step = entry.path / "step.py"
    source = step.read_text(encoding="utf-8")
    rewrite = 'return {"profile.yml": '
    assert rewrite in source
    step.write_text(source.replace(rewrite, 'return {".left": b"x", "profile.yml": '), "utf-8")
    errors = verify_examples(entry)
    assert any("`.left` should not be there" in error for error in errors), errors


def test_the_format_stamps_and_git_are_not_part_of_a_tree(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    entry = _entry(directory, AUTOMATIC)
    before = entry.path / "example" / "before"
    (before / ".osprey-format").write_text("facility: 1\n", encoding="utf-8")
    (before / ".osprey").mkdir()
    (before / ".osprey" / "format").write_text("deployment: 1\n", encoding="utf-8")
    (entry.path / "example" / "after" / ".osprey").mkdir()
    assert verify_examples(entry) == []


def test_an_empty_directory_counts_in_a_tree(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    entry = _entry(directory, AUTOMATIC)
    (entry.path / "example" / "after" / "empty").mkdir()
    errors = verify_examples(entry)
    assert any("`empty/` is missing" in error for error in errors), errors


def test_a_moving_step_meets_its_example_with_the_emptied_directory_gone(tmp_path: Path) -> None:
    directory = _copy(tmp_path)
    _as_cases(
        directory,
        AUTOMATIC,
        {
            "moved": {
                "before": {"old/deep/profile.yml": "ring: SR\n"},
                "after": {"new/profile.yml": "ring: SR\n"},
            }
        },
    )
    entry = _entry(directory, AUTOMATIC)
    (entry.path / "step.py").write_text(
        "def plan(root):\n"
        "    if not (root / 'old/deep/profile.yml').exists():\n"
        "        return {}\n"
        "    return {'new/profile.yml': 'old/deep/profile.yml'}\n",
        encoding="utf-8",
    )
    assert verify_examples(entry) == []


# --- check_plan and apply_plan ----------------------------------------------


def _state(root: Path) -> dict[str, tuple[bytes | None, int]]:
    """Every directory, file and link under ``root``, with bytes (or link target) and mode."""
    found: dict[str, tuple[bytes | None, int]] = {}
    for path in sorted(root.rglob("*")):
        key = path.relative_to(root).as_posix()
        if path.is_symlink():
            found[key] = (str(path.readlink()).encode(), path.lstat().st_mode)
        elif path.is_dir():
            found[key + "/"] = (None, path.lstat().st_mode)
        else:
            found[key] = (path.read_bytes(), path.lstat().st_mode)
    return found


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "tree"
    (root / "data" / "deep").mkdir(parents=True)
    (root / "data" / "deep" / "seeds.yaml").write_text("seeds\n", encoding="utf-8")
    (root / "data" / "deep").chmod(0o750)
    (root / "profile.yml").write_text("name: demo\n", encoding="utf-8")
    (root / "profile.yml").chmod(0o600)
    return root


def test_a_move_and_a_write_inside_its_destination_apply_in_order(tree: Path) -> None:
    checked = ledger.check_plan(
        {"simulation": "data", "simulation/deep/extra.yml": b"extra\n"}, tree
    )
    assert checked.shown() == ["data → simulation", "simulation/deep/extra.yml"]
    ledger.apply_plan(checked)
    assert (tree / "simulation" / "deep" / "seeds.yaml").read_text() == "seeds\n"
    assert (tree / "simulation" / "deep" / "extra.yml").read_text() == "extra\n"
    assert not (tree / "data").exists()


def test_directories_a_move_or_delete_leaves_empty_are_removed_up_to_the_root(
    tree: Path,
) -> None:
    ledger.apply_plan(
        ledger.check_plan({"seeds.yaml": "data/deep/seeds.yaml", "profile.yml": None}, tree)
    )
    assert sorted(path.name for path in tree.iterdir()) == ["seeds.yaml"]


def test_restore_puts_back_every_file_mode_and_removed_directory(tree: Path) -> None:
    (tree / "link.yml").symlink_to("profile.yml")
    before = _state(tree)
    undo = ledger.apply_plan(
        ledger.check_plan(
            {
                "moved/seeds.yaml": "data/deep/seeds.yaml",
                "profile.yml": b"rewritten\n",
                "link.yml": None,
                "new/made.yml": b"made\n",
            },
            tree,
        )
    )
    assert not (tree / "data").exists()
    assert undo.restore() == []
    assert _state(tree) == before


def test_a_plan_failing_part_way_is_restored_and_names_where(tree: Path) -> None:
    (tree / "blocker").write_text("a file\n", encoding="utf-8")
    before = _state(tree)
    checked = ledger.check_plan(
        {
            "moved/seeds.yaml": "data/deep/seeds.yaml",
            "profile.yml": b"rewritten\n",
            "blocker/child.yml": b"cannot\n",
        },
        tree,
    )
    with pytest.raises(ledger.PlanApplyFailed, match="writing `blocker/child.yml` fails") as failed:
        ledger.apply_plan(checked)
    assert _state(tree) == before
    assert failed.value.not_restored == []
    assert str(failed.value).endswith("; its changes were undone")


def _full_disk(*full: bytes):
    """A ``replace`` that writes every file but those whose new bytes are in ``full``."""

    def replace(path: Path, data: bytes, *, mode: int) -> None:
        if data in full:
            raise OSError(28, "No space left on device")
        atomic_replace(path, data, mode=mode)

    return replace


def test_restore_names_the_one_file_it_could_not_put_back(tree: Path) -> None:
    (tree / "other.yml").write_text("other\n", encoding="utf-8")
    before = _state(tree)
    undo = ledger.apply_plan(
        ledger.check_plan(
            {
                "moved/seeds.yaml": "data/deep/seeds.yaml",
                "other.yml": b"rewritten\n",
                "profile.yml": b"rewritten\n",
            },
            tree,
        ),
        replace=_full_disk(b"name: demo\n"),
    )
    assert undo.restore() == ["profile.yml"]
    after = _state(tree)
    assert after.pop("profile.yml")[0] == b"rewritten\n"
    before.pop("profile.yml")
    assert after == before
    assert undo.restore() == ["profile.yml"]


def test_a_failing_plan_names_the_file_it_could_not_put_back(tree: Path) -> None:
    (tree / "other.yml").write_text("other\n", encoding="utf-8")
    checked = ledger.check_plan({"profile.yml": b"one\n", "other.yml": b"two\n"}, tree)
    with pytest.raises(ledger.PlanApplyFailed) as failed:
        ledger.apply_plan(checked, replace=_full_disk(b"two\n", b"name: demo\n"))
    assert failed.value.not_restored == ["profile.yml"]
    says = str(failed.value)
    assert says.startswith("writing `other.yml` fails (OSError: ")
    assert says.endswith(
        f"its changes could not all be undone; not as before in `{tree}`: `profile.yml`"
    )
    assert "were undone" not in says


def test_a_file_the_plan_never_changed_is_not_named_when_it_cannot_be_written(tree: Path) -> None:
    before = _state(tree)
    checked = ledger.check_plan({"profile.yml": b"rewritten\n"}, tree)
    with pytest.raises(ledger.PlanApplyFailed) as failed:
        ledger.apply_plan(checked, replace=_full_disk(b"rewritten\n", b"name: demo\n"))
    assert failed.value.not_restored == []
    assert _state(tree) == before


def test_restore_names_a_created_directory_it_could_not_remove(tree: Path) -> None:
    before = _state(tree)
    undo = ledger.apply_plan(
        ledger.check_plan(
            {
                "moved/deep/seeds.yaml": "data/deep/seeds.yaml",
                "made/new.yml": b"made\n",
                "gone/new.yml": b"made\n",
            },
            tree,
        )
    )
    (tree / "made" / "stray.txt").write_text("stray\n", encoding="utf-8")
    (tree / "moved" / "stray.txt").write_text("stray\n", encoding="utf-8")
    assert undo.restore() == ["made", "moved"]
    after = _state(tree)
    assert {key for key in after if key not in before} == {
        "made/",
        "made/stray.txt",
        "moved/",
        "moved/stray.txt",
    }
    assert {key: after[key] for key in before} == before


def test_a_file_left_changed_in_a_moved_directory_is_named_where_it_lies(tree: Path) -> None:
    undo = ledger.apply_plan(
        ledger.check_plan({"simulation": "data", "simulation/deep/seeds.yaml": b"new\n"}, tree),
        replace=_full_disk(b"seeds\n"),
    )
    assert undo.restore() == ["data/deep/seeds.yaml"]
    assert (tree / "data" / "deep" / "seeds.yaml").read_bytes() == b"new\n"


def test_a_move_that_cannot_be_undone_names_both_places(tree: Path) -> None:
    undo = ledger.apply_plan(ledger.check_plan({"new/profile.yml": "profile.yml"}, tree))
    (tree / "profile.yml").mkdir()
    assert undo.restore() == ["new", "new/profile.yml", "profile.yml"]
    assert (tree / "new" / "profile.yml").read_text() == "name: demo\n"


def test_a_removed_directory_that_cannot_be_made_again_is_named_with_its_file(tree: Path) -> None:
    undo = ledger.apply_plan(ledger.check_plan({"data/deep/seeds.yaml": None}, tree))
    (tree / "data").write_text("in the way\n", encoding="utf-8")
    assert undo.restore() == ["data", "data/deep", "data/deep/seeds.yaml"]


def test_a_leaf_symlink_moves_as_the_link_itself(tree: Path) -> None:
    (tree / "link.yml").symlink_to("profile.yml")
    ledger.apply_plan(ledger.check_plan({"moved.yml": "link.yml"}, tree))
    assert (tree / "moved.yml").is_symlink()
    assert str((tree / "moved.yml").readlink()) == "profile.yml"


def test_deleting_a_link_leaves_its_target(tree: Path) -> None:
    (tree / "link.yml").symlink_to("profile.yml")
    held = (tree / "profile.yml").read_bytes()
    ledger.apply_plan(ledger.check_plan({"link.yml": None}, tree))
    assert not (tree / "link.yml").is_symlink()
    assert (tree / "profile.yml").read_bytes() == held


def _refusal(tree: Path, plan: dict) -> str:
    before = _state(tree)
    with pytest.raises(ledger.PlanRefused) as refused:
        ledger.check_plan(plan, tree)
    assert _state(tree) == before
    return str(refused.value)


@pytest.mark.parametrize(
    ("plan", "says"),
    [
        pytest.param({"profile.yml": "absent.yml"}, "which does not exist", id="no-source"),
        pytest.param({"profile.yml": "data"}, "but `profile.yml` already exists", id="taken"),
        pytest.param({"data/inner": "data"}, "whose paths overlap", id="into-itself"),
        pytest.param(
            {"one": "data", "two": "one"}, "whose paths overlap", id="source-is-a-destination"
        ),
        pytest.param(
            {"simulation": "data", "data/deep/x.yml": b"x"},
            "lies in or holds the move source `data`",
            id="write-in-a-source",
        ),
        pytest.param(
            {"simulation/deep": "data/deep", "simulation": None},
            "holds the move destination `simulation/deep`",
            id="delete-holding-a-destination",
        ),
        pytest.param(
            {"x.yml": "/etc/passwd"}, "give bytes, or None to delete", id="absolute-source"
        ),
        pytest.param({"x.yml": "../out.yml"}, "give bytes, or None to delete", id="dotdot-source"),
        pytest.param({"x.yml": 3}, "maps `x.yml` to int", id="not-a-value"),
        pytest.param({"data": b"x"}, "which is a directory, not a file", id="write-a-directory"),
        pytest.param({"data": None}, "which is a directory, not a file", id="delete-a-directory"),
    ],
)
def test_a_plan_breaking_a_move_rule_is_refused_before_any_write(
    tree: Path, plan: dict, says: str
) -> None:
    assert says in _refusal(tree, plan)


def test_a_move_out_of_a_symlinked_directory_is_refused(tree: Path) -> None:
    (tree / "linked").symlink_to("data", target_is_directory=True)
    says = _refusal(tree, {"seeds.yaml": "linked/deep/seeds.yaml"})
    assert "passes through the symlinked directory `linked`" in says


def test_a_directory_move_carrying_a_git_repository_is_refused(tree: Path) -> None:
    (tree / "data" / "deep" / ".git").mkdir()
    says = _refusal(tree, {"simulation": "data"})
    assert "a directory holding `data/deep/.git`" in says


def test_a_key_inside_a_nested_repository_is_refused(tree: Path) -> None:
    (tree / "data" / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    says = _refusal(tree, {"data/deep/seeds.yaml": b"x"})
    assert "lies in a different git repository than the root" in says


def test_a_write_inside_a_destination_is_judged_where_the_move_takes_it(tree: Path) -> None:
    (tree / "data" / "deep" / "link.yml").symlink_to("seeds.yaml")
    says = _refusal(tree, {"simulation": "data", "simulation/deep/link.yml": b"x"})
    assert "writes `simulation/deep/link.yml`, which is a symlink" in says


@pytest.mark.parametrize("first", ["Move the prompts.", "## Move the prompts", "# "])
def test_a_guide_starts_with_the_title_of_its_entry(tmp_path: Path, first: str) -> None:
    directory = tmp_path / "ledger"
    shutil.copytree(GOOD, directory)
    guide = directory / GUIDED / "guide.md"
    guide.write_text(f"{first}\n\nThe rest.\n", encoding="utf-8")
    entries, errors = check_ledger(directory, "facility")
    assert GUIDED not in {entry.path.name for entry in entries}
    assert any("starts with its title" in error for error in errors), errors
