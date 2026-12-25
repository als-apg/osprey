"""Released ledger entries and corpus snapshots stay as they were.

The module is ``scripts/check_upgrade_history.py``. Each fixture is a small
tagged repository under ``tmp_path``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests._by_path import load_module
from tests.scripts._tagged_repo import commit, git
from tests.upgrade.entry_steps import write_files

REPO_ROOT = Path(__file__).resolve().parents[2]
history = load_module("check_upgrade_history", REPO_ROOT / "scripts" / "check_upgrade_history.py")
Extension = history.Extension

ROWS = tuple(history.ENTRIES)
TAGS = {"deployment": "v2026.10.0", "facility": "osprey-facility-v2026.10.0"}
CORPUS = "tests/upgrade/fixtures"
OLD = f"{CORPUS}/from_2026_10"
NEW = f"{CORPUS}/from_2026_12"

ENTRY = 'row: any\nrefuse_from: "2026.12"\nnote: >-\n  The refuse_from: "2026.12" stays.\n'
LATER = ENTRY.replace('refuse_from: "2026.12"\nnote', 'refuse_from: "2027.6"\nnote')


def _tag(repo: Path, version: str) -> None:
    for tag in TAGS.values():
        git(repo, "tag", tag.replace("2026.10.0", version))


def _entry(folder: str) -> dict[str, str]:
    """The same entry folder in both rows."""
    return {
        f"{directory}/{folder}/{name}": text
        for directory in history.ENTRIES.values()
        for name, text in {
            "entry.yml": ENTRY,
            "step.py": "x = 1\n",
            "example/before/a.yml": "a: 1\n",
        }.items()
    }


def _snapshots(directory: str, version: str) -> dict[str, str]:
    return {
        f"{directory}/{preset}-{version}{suffix}": f"{preset} {version} {suffix}"
        for preset in ("demo", "hello-world")
        for suffix in (".tar.gz", ".sha256")
    }


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """One final release holding ``001-first`` and its snapshots; ``002-new`` is in none.

    HEAD is on the branch ``work``, cut from ``trunk``.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "trunk")
    write_files(repo, {".gitignore": "__pycache__/\n", **_entry("001-first")})
    commit(repo)
    _tag(repo, "2026.10.0")
    write_files(repo, {**_entry("002-new"), **_snapshots(OLD, "2026.10.0")})
    commit(repo)
    git(repo, "checkout", "-q", "-b", "work")
    return repo


@pytest.fixture(params=["in the working tree", "committed"])
def settle(repo: Path, request: pytest.FixtureRequest):
    """Leaves a change in the working tree, or commits it: the answer is the same."""
    return (lambda: commit(repo)) if request.param == "committed" else (lambda: None)


def _folder(row: str, folder: str = "001-first") -> str:
    return f"{history.ENTRIES[row]}/{folder}"


# --- released entries ----------------------------------------------------------------


def test_an_unchanged_history_passes(repo: Path) -> None:
    assert history.entry_problems(repo, {}) == []


@pytest.mark.parametrize("row", ROWS)
def test_an_entry_no_release_holds_may_change(repo: Path, settle, row: str) -> None:
    write_files(repo, {f"{_folder(row, '002-new')}/step.py": "x = 2\n"})
    settle()
    assert history.entry_problems(repo, {}) == []


def test_the_first_release_that_holds_an_entry_freezes_it(repo: Path) -> None:
    _tag(repo, "2026.11.0")
    path = f"{_folder('deployment', '002-new')}/step.py"
    write_files(repo, {path: "x = 2\n"})
    commit(repo)
    _tag(repo, "2026.12.0")
    [problem] = history.entry_problems(repo, {})
    assert "step.py (edited) since it was released with v2026.11.0" in problem


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("entry.yml", ENTRY.replace("stays", "goes")),
        ("entry.yml", LATER),
        ("step.py", "x  =  1\n"),
        ("example/before/a.yml", "a: 1\r\n"),
    ],
    ids=["note", "date without a row", "step", "line ending"],
)
def test_an_edited_released_entry_fails(repo: Path, settle, row: str, name: str, text: str) -> None:
    write_files(repo, {f"{_folder(row)}/{name}": text})
    settle()
    [problem] = history.entry_problems(repo, {})
    assert problem.startswith(f"{_folder(row)}: {name} (edited) since")
    assert TAGS[row] in problem
    assert "[tool.ruff.lint.per-file-ignores]" in problem
    assert "EXTENSIONS" in problem


def test_a_changed_file_mode_fails(repo: Path, settle) -> None:
    (repo / _folder("deployment") / "step.py").chmod(0o755)
    settle()
    [problem] = history.entry_problems(repo, {})
    assert "step.py (file mode changed)" in problem


def test_a_file_added_to_or_removed_from_a_released_entry_fails(repo: Path, settle) -> None:
    folder = _folder("facility")
    write_files(repo, {f"{folder}/extra.txt": "x\n", f"{folder}/__pycache__/step.pyc": "x"})
    (repo / folder / "step.py").unlink()
    settle()
    [problem] = history.entry_problems(repo, {})
    assert "extra.txt (added)" in problem
    assert "step.py (removed)" in problem
    assert "__pycache__" not in problem


@pytest.mark.parametrize("row", ROWS)
def test_a_removed_released_entry_fails(repo: Path, settle, row: str) -> None:
    git(repo, "rm", "-rq", _folder(row))
    settle()
    [problem] = history.entry_problems(repo, {})
    assert problem.startswith(f"{_folder(row)}: removed, but it was released with {TAGS[row]}")


@pytest.mark.parametrize("row", ROWS)
def test_a_renumbered_released_entry_fails(repo: Path, settle, row: str) -> None:
    git(repo, "mv", _folder(row), _folder(row, "003-first"))
    settle()
    [problem] = history.entry_problems(repo, {})
    assert problem.startswith(f"{_folder(row)}: renumbered to 003-first, but")


# --- extensions ----------------------------------------------------------------------


def _extended(row: str, date: str = "2027.6", reason: str = "facilities asked") -> dict:
    return {f"{row}/001-first": Extension(date, reason)}


@pytest.mark.parametrize("row", ROWS)
def test_an_extension_allows_the_later_date(repo: Path, settle, row: str) -> None:
    write_files(repo, {f"{_folder(row)}/entry.yml": LATER})
    settle()
    assert history.entry_problems(repo, _extended(row)) == []


def test_a_later_release_with_the_extended_date_changes_nothing(repo: Path) -> None:
    write_files(repo, {f"{_folder('deployment')}/entry.yml": LATER})
    commit(repo)
    _tag(repo, "2026.11.0")
    assert history.entry_problems(repo, _extended("deployment")) == []


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("entry.yml", LATER.replace("stays", "goes")),
        ("entry.yml", LATER.replace("2027.6", "2027.7")),
        ("entry.yml", LATER.replace("\n", "\r\n")),
        ("step.py", "x = 2\n"),
    ],
    ids=["note", "another date", "line endings", "step"],
)
def test_an_extension_allows_nothing_else(repo: Path, name: str, text: str) -> None:
    folder = _folder("deployment")
    write_files(repo, {f"{folder}/entry.yml": LATER})
    write_files(repo, {f"{folder}/{name}": text})
    [problem] = history.entry_problems(repo, _extended("deployment"))
    assert problem.startswith(f"{folder}: {name} (edited) since")


def test_an_extension_does_not_allow_a_file_mode(repo: Path) -> None:
    path = repo / _folder("deployment") / "entry.yml"
    path.write_text(LATER, encoding="utf-8")
    path.chmod(0o755)
    [problem] = history.entry_problems(repo, _extended("deployment"))
    assert "entry.yml (file mode changed)" in problem


def test_an_unused_extension_row_fails(repo: Path) -> None:
    [problem] = history.entry_problems(repo, _extended("deployment"))
    assert problem.startswith("EXTENSIONS row deployment/001-first: the entry still has the date")


@pytest.mark.parametrize("name", ["deployment/002-new", "deployment/009-gone"])
def test_an_extension_row_for_an_unreleased_entry_fails(repo: Path, name: str) -> None:
    [problem] = history.entry_problems(repo, {name: Extension("2027.6", "asked")})
    assert problem.startswith(f"EXTENSIONS row {name}: no final release holds this entry")


@pytest.mark.parametrize(
    ("date", "reason", "said"),
    [
        ("2027.6", " ", "it gives no reason"),
        ("2026.12", "asked", "2026.12 is not later than the released 2026.12"),
        ("2026.9", "asked", "2026.9 is not later"),
        ("2027.06", "asked", "'2027.06' is no release"),
    ],
)
def test_an_extension_row_states_a_later_date_and_a_reason(
    repo: Path, date: str, reason: str, said: str
) -> None:
    write_files(repo, {f"{_folder('deployment')}/entry.yml": ENTRY.replace("2026.12", date, 1)})
    problems = history.entry_problems(repo, _extended("deployment", date, reason))
    assert problems[0].startswith("EXTENSIONS row deployment/001-first: ")
    assert said in problems[0]


# --- snapshots -----------------------------------------------------------------------


def test_an_unchanged_corpus_passes_before_and_after_a_new_release(repo: Path) -> None:
    assert history.snapshot_problems(repo, "trunk") == []
    _tag(repo, "2026.12.0")
    assert history.snapshot_problems(repo, "trunk") == []


def test_an_added_snapshot_passes(repo: Path, settle) -> None:
    write_files(repo, _snapshots(OLD, "2026.10.1"))
    settle()
    assert history.snapshot_problems(repo, "trunk") == []


def test_other_fixtures_may_change(repo: Path) -> None:
    write_files(repo, {f"{CORPUS}/entries/a": "x"})
    commit(repo)
    git(repo, "branch", "-f", "trunk")
    write_files(repo, {f"{CORPUS}/entries/a": "y"})
    assert history.snapshot_problems(repo, "trunk") == []


@pytest.mark.parametrize("suffix", [".tar.gz", ".sha256"])
def test_a_modified_snapshot_fails(repo: Path, settle, suffix: str) -> None:
    path = f"{OLD}/demo-2026.10.0{suffix}"
    write_files(repo, {path: "other"})
    settle()
    [problem] = history.snapshot_problems(repo, "trunk")
    assert problem.startswith(f"{path}: edited, but")


def test_a_changed_mode_of_a_snapshot_fails(repo: Path, settle) -> None:
    path = f"{OLD}/demo-2026.10.0.sha256"
    (repo / path).chmod(0o755)
    settle()
    [problem] = history.snapshot_problems(repo, "trunk")
    assert problem.startswith(f"{path}: file mode changed, but")


def test_a_removed_snapshot_fails(repo: Path, settle) -> None:
    path = f"{OLD}/demo-2026.10.0.tar.gz"
    (repo / path).unlink()
    settle()
    [problem] = history.snapshot_problems(repo, "trunk")
    assert problem.startswith(f"{path}: removed, but")
    assert "the last final release, 2026.10.0;" in problem


@pytest.mark.parametrize("target", [f"{NEW}/demo-2026.10.0.tar.gz", f"{OLD}/new-2026.10.0.tar.gz"])
def test_a_moved_or_renamed_snapshot_fails(repo: Path, settle, target: str) -> None:
    (repo / NEW).mkdir()
    git(repo, "mv", f"{OLD}/demo-2026.10.0.tar.gz", target)
    settle()
    [problem] = history.snapshot_problems(repo, "trunk")
    assert "demo-2026.10.0.tar.gz: removed, but" in problem


def test_after_a_new_release_an_unrelated_edit_still_fails(repo: Path, settle) -> None:
    _tag(repo, "2026.12.0")
    write_files(repo, {f"{OLD}/demo-2026.10.0.tar.gz": "other"})
    (repo / OLD / "hello-world-2026.10.0.tar.gz").unlink()
    settle()
    edited, removed = history.snapshot_problems(repo, "trunk")
    assert "demo-2026.10.0.tar.gz: edited, but" in edited
    assert "hello-world-2026.10.0.tar.gz: removed, but" in removed


def test_the_refresh_after_a_new_release_passes(repo: Path, settle) -> None:
    _tag(repo, "2026.12.0")
    git(repo, "rm", "-rq", OLD)
    write_files(repo, _snapshots(NEW, "2026.12.0"))
    settle()
    assert history.snapshot_problems(repo, "trunk") == []


def test_the_refresh_does_not_cover_an_edit(repo: Path, settle) -> None:
    _tag(repo, "2026.12.0")
    write_files(repo, {**_snapshots(NEW, "2026.12.0"), f"{OLD}/demo-2026.10.0.tar.gz": "other"})
    settle()
    [problem] = history.snapshot_problems(repo, "trunk")
    assert "demo-2026.10.0.tar.gz: edited, but" in problem


def test_snapshots_of_a_release_that_is_not_the_last_do_not_allow_a_removal(
    repo: Path, settle
) -> None:
    _tag(repo, "2026.12.0")
    _tag(repo, "2026.12.1")
    git(repo, "rm", "-rq", OLD)
    write_files(repo, _snapshots(NEW, "2026.12.0"))
    settle()
    problems = history.snapshot_problems(repo, "trunk")
    assert len(problems) == 4
    assert all("the last final release, 2026.12.1;" in problem for problem in problems)


def test_what_the_base_gained_since_the_branch_left_is_no_removal(repo: Path) -> None:
    git(repo, "checkout", "-q", "trunk")
    write_files(repo, _snapshots(OLD, "2026.10.1"))
    commit(repo)
    git(repo, "checkout", "-q", "work")
    assert history.snapshot_problems(repo, "trunk") == []


# --- the command ---------------------------------------------------------------------


def test_the_command_prints_each_problem_and_exits_1(repo: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(history, "REPO_ROOT", repo)
    monkeypatch.setattr(history, "EXTENSIONS", {})
    assert history.main(["entries"]) == 0
    assert history.main(["snapshots", "--base", "trunk"]) == 0
    assert capsys.readouterr().err == ""

    write_files(repo, {f"{_folder(row)}/step.py": "x = 2\n" for row in ROWS})
    write_files(repo, {f"{OLD}/demo-2026.10.0.tar.gz": "other"})
    assert history.main(["entries"]) == 1
    assert len(capsys.readouterr().err.splitlines()) == len(ROWS)
    assert history.main(["snapshots", "--base", "trunk"]) == 1
    assert len(capsys.readouterr().err.splitlines()) == 1


def test_a_history_that_cannot_answer_exits_2(repo: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(history, "REPO_ROOT", repo)
    assert history.main(["snapshots", "--base", "no-such-branch"]) == 2
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", repo.as_uri(), str(shallow))
    monkeypatch.setattr(history, "REPO_ROOT", shallow)
    assert history.main(["entries"]) == 2


# --- ruff ----------------------------------------------------------------------------


def _ruff(verb: str, path: str, text: str) -> str:
    # Ruff matches an exclusion of piped text by the absolute path alone.
    name = str(REPO_ROOT / path)
    return subprocess.run(
        [sys.executable, "-m", "ruff", verb, "--force-exclude", "--stdin-filename", name, "-"],
        cwd=REPO_ROOT,
        input=text,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize("name", ["step.py", "example/before/tool.py"])
def test_ruff_lints_an_entry_and_does_not_format_it(row: str, name: str) -> None:
    directory = history.ENTRIES[row]
    text = "import os\nx  =  1\n"
    assert _ruff("format", f"{directory}/001-first/{name}", text) == text
    assert _ruff("format", f"{Path(directory).parent}/engine.py", text) == "import os\n\nx = 1\n"
    assert "F401" in _ruff("check", f"{directory}/001-first/{name}", text)
