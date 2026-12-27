"""Which releases the upgrade ledger and its corpus are ready for.

The module is ``scripts/check_upgrade_release.py``. Each fixture is a small
tagged repository under ``tmp_path`` with a corpus test of its own. Every answer
is asked for twice, before the judged tag exists and with it at HEAD.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest

from tests._by_path import load_module
from tests.scripts._tagged_repo import commit, git
from tests.upgrade.conftest import CORPUS_RELEASE
from tests.upgrade.entry_steps import write_files

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_upgrade_release.py"
release_check = load_module("check_upgrade_release", SCRIPT)

RUN_CORPUS = release_check.corpus_problems
FRAMEWORK_TAG = "v2026.12.0"
FACILITY_TAG = "osprey-facility-v2026.12.0"
ROWS = ("deployment", "facility")
PYPROJECT = "packages/osprey-facility/pyproject.toml"
SNAPSHOTS = "tests/upgrade/fixtures/from_2026_10"
CORPUS_TEST = "tests/upgrade/test_upgrade_from_2026_10.py"

#: A corpus test that passes for every release before 2027.
CORPUS = f"""\
import os


def test_the_corpus():
    assert os.environ["{CORPUS_RELEASE}"].startswith("2026.")
"""


def _folder(row: str, folder: str) -> str:
    return f"{release_check.ENTRIES[row]}/{folder}"


def _notice(row: str, folder: str, date: str) -> dict[str, str]:
    text = (
        f"row: {row}\nformat: {int(folder[:3])}\nkind: notice\ntitle: A change\n"
        f'refuse_from: "{date}"\nnote: Something changed.\n'
    )
    return {f"{_folder(row, folder)}/entry.yml": text}


def _windowed(row: str, folder: str, warn_from: str, refuse_from: str) -> dict[str, str]:
    entry = (
        f"row: {row}\nformat: {int(folder[:3])}\nkind: automatic\ntitle: A file goes\n"
        f'warn_from: "{warn_from}"\nrefuse_from: "{refuse_from}"\n'
        'files: ["*.txt"]\nnote: A file goes.\n'
    )
    files = {
        "entry.yml": entry,
        "step.py": 'def plan(root):\n    return {"old.txt": None}\n',
        "example/before/old.txt": "old\n",
        "example/before/kept.txt": "kept\n",
        "example/after/kept.txt": "kept\n",
    }
    return {f"{_folder(row, folder)}/{name}": text for name, text in files.items()}


def _compat(next_framework: str | None) -> dict[str, str]:
    stated = "" if next_framework is None else f"next-framework = {next_framework}\n"
    return {PYPROJECT: f"[tool.osprey-facility.compat]\nframeworks = []\n{stated}"}


def _snapshots(release: str) -> dict[str, str]:
    return {
        f"{SNAPSHOTS}/{preset}-{release}{suffix}": "packed"
        for preset in ("demo", "hello-world")
        for suffix in (".tar.gz", ".sha256")
    }


@pytest.fixture()
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository ready for 2026.12, whose last final release is 2026.10 with two patches.

    ``002-old`` is released, ``003-new`` is not. The release before, 2026.9.0,
    is a final one the corpus no longer holds.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    presets = {
        f"{release_check.PRESETS}/{name}": "name: x\n"
        for name in ("demo.yml", "hello-world.yml", "_shared.yml", "tiers/admin.yml")
    }
    commit(repo, {**presets, "pytest.ini": "[pytest]\n", ".gitignore": "__pycache__/\n"})
    git(repo, "tag", "v2026.9.0")
    commit(repo, {name: text for row in ROWS for name, text in _old(row).items()})
    for tag in ("v2026.10.0", "v2026.10.1", "osprey-facility-v2026.10.0"):
        git(repo, "tag", tag)
    commit(
        repo,
        {
            **_notice("deployment", "003-new", "2026.12"),
            **_notice("facility", "003-new", "2026.12"),
            **_compat('"2026.12.0"'),
            **_snapshots("2026.10.0"),
            **_snapshots("2026.10.1"),
            CORPUS_TEST: CORPUS,
        },
    )
    monkeypatch.setattr(release_check, "REPO_ROOT", repo)
    return repo


def _old(row: str) -> dict[str, str]:
    return _notice(row, "002-old", "2026.10")


@pytest.fixture(autouse=True)
def rows(repo: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """The allow list of the retired-names check, empty, over the ledgers of ``repo``."""
    retired = importlib.import_module("check_retired_names")
    for row, name in (("deployment", "DEPLOYMENT_ENTRIES"), ("facility", "FACILITY_ENTRIES")):
        monkeypatch.setattr(retired, name, repo / release_check.ENTRIES[row])
    allowed: dict = {}
    monkeypatch.setattr(retired, "ALLOWED_NAMES", allowed)
    return allowed


@pytest.fixture(autouse=True)
def _corpus_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Spare each test two sessions of the corpus; :func:`corpus_runs` puts them back."""
    monkeypatch.setattr(release_check, "corpus_problems", lambda root, release: [])


@pytest.fixture()
def corpus_runs(_corpus_passes: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The corpus test of ``repo`` runs in a session of its own, as the script starts it."""
    monkeypatch.setattr(release_check, "corpus_problems", RUN_CORPUS)


class Answer(NamedTuple):
    code: int
    notes: list[str]
    problems: list[str]


@pytest.fixture()
def judge(repo: Path, capsys: pytest.CaptureFixture[str]) -> Callable[[str], Answer]:
    """The answer for a tag, the same before the tag exists and with it at HEAD."""

    def ask(tag: str) -> Answer:
        code = release_check.main(["--tag", tag])
        said = capsys.readouterr()
        return Answer(code, said.out.splitlines(), said.err.splitlines())

    def judge(tag: str) -> Answer:
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "--allow-empty", "-m", "the release")
        before = ask(tag)
        git(repo, "tag", tag)
        assert ask(tag) == before
        return before

    return judge


READY = Answer(0, [], [])


@pytest.mark.parametrize(
    "tag", [FRAMEWORK_TAG, "v2026.12.3", "v2026.12.0b1", FACILITY_TAG, "osprey-facility-v2026.11.4"]
)
def test_a_ready_repository_passes(judge, tag: str) -> None:
    assert judge(tag) == READY


# --- the first dates -----------------------------------------------------------------


@pytest.mark.parametrize("tag", [FRAMEWORK_TAG, FACILITY_TAG])
@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize("date", ["2026.11", "2027.1"])
def test_an_unreleased_entry_with_another_date_fails(
    repo: Path, judge, tag: str, row: str, date: str
) -> None:
    write_files(repo, _notice(row, "003-new", date))
    answer = judge(tag)
    assert answer.code == 1
    (problem,) = answer.problems
    assert problem.startswith(f'{_folder(row, "003-new")}/entry.yml: `refuse_from` is "{date}"')
    assert problem.endswith('write `refuse_from: "2026.12"`')


def test_every_entry_with_another_date_is_named(repo: Path, judge) -> None:
    write_files(repo, {**_notice("deployment", "004-newer", "2026.12"), **_compat('"2027.1.0"')})
    answer = judge("v2027.1.0")
    assert answer.code == 1
    assert [problem.partition("/entry.yml: ")[0] for problem in answer.problems] == [
        _folder("deployment", "003-new"),
        _folder("deployment", "004-newer"),
        _folder("facility", "003-new"),
    ]


def test_an_entry_that_starts_to_warn_in_the_release_passes(repo: Path, judge) -> None:
    write_files(repo, _windowed("deployment", "004-windowed", "2026.12", "2027.6"))
    assert judge(FRAMEWORK_TAG) == READY


def test_an_entry_that_only_starts_to_refuse_in_the_release_fails(repo: Path, judge) -> None:
    write_files(repo, _windowed("deployment", "004-windowed", "2026.11", "2026.12"))
    (problem,) = judge(FRAMEWORK_TAG).problems
    assert problem.startswith(f"{_folder('deployment', '004-windowed')}/entry.yml: `warn_from` is")


def test_an_entry_that_breaks_the_format_is_not_passed_over(repo: Path, judge) -> None:
    write_files(repo, {f"{_folder('deployment', '004-broken')}/entry.yml": "row: deployment\n"})
    answer = judge(FRAMEWORK_TAG)
    assert answer.code == 1
    assert all(p.startswith(f"{_folder('deployment', '004-broken')}: ") for p in answer.problems)


def test_a_facility_entry_released_with_another_date_is_only_reported(repo: Path, judge) -> None:
    commit(repo, _notice("facility", "004-early", "2026.11"))
    git(repo, "tag", "osprey-facility-v2026.11.0")
    answer = judge(FRAMEWORK_TAG)
    assert (answer.code, answer.problems) == (0, [])
    (note,) = answer.notes
    assert note.startswith(f"note: {_folder('facility', '004-early')}/entry.yml: ")
    assert '"2026.11"' in note and "osprey-facility-v2026.11.0" in note


# --- the spellings past their date ---------------------------------------------------


@pytest.mark.parametrize("tag", [FRAMEWORK_TAG, FACILITY_TAG])
@pytest.mark.parametrize(
    ("refuse_from", "overdue"), [("2026.11", True), ("2026.12", True), ("2027.1", False)]
)
def test_a_spelling_is_refused_in_the_release_its_entry_names(
    repo: Path, rows: dict, judge, tag: str, refuse_from: str, overdue: bool
) -> None:
    commit(repo, _windowed("deployment", "004-windowed", "2026.10", refuse_from))
    git(repo, "tag", "v2026.10.2")
    commit(repo, _snapshots("2026.10.2"))
    retired = importlib.import_module("check_retired_names")
    rows["src/osprey/reader.py", "read"] = retired.Allowed(
        "waits", frozenset({"old.txt"}), waits_for=frozenset({"deployment/004-windowed"})
    )
    answer = judge(tag)
    if not overdue:
        assert answer == READY
        return
    assert answer.code == 1
    (problem,) = answer.problems
    assert problem.startswith("src/osprey/reader.py: `read` still accepts what ")
    assert f"deployment/004-windowed refuses from {refuse_from} on" in problem


def test_a_row_that_waits_for_no_entry_fails(rows: dict, judge) -> None:
    retired = importlib.import_module("check_retired_names")
    rows["src/osprey/reader.py", "read"] = retired.Allowed(
        "waits", frozenset({"old.txt"}), waits_for=frozenset({"deployment/009-gone"})
    )
    answer = judge(FRAMEWORK_TAG)
    assert answer.code == 1
    (problem,) = answer.problems
    assert problem.startswith("src/osprey/reader.py: ") and "deployment/009-gone" in problem


# --- the corpus ----------------------------------------------------------------------


@pytest.mark.parametrize("tag", [FRAMEWORK_TAG, FACILITY_TAG])
@pytest.mark.parametrize("release", ["2026.10.0", "2026.10.1"])
@pytest.mark.parametrize("suffix", [".tar.gz", ".sha256"])
def test_a_missing_snapshot_of_any_patch_fails(
    repo: Path, judge, tag: str, release: str, suffix: str
) -> None:
    name = f"hello-world-{release}{suffix}"
    (repo / SNAPSHOTS / name).unlink()
    answer = judge(tag)
    assert answer.code == 1
    (problem,) = answer.problems
    assert problem.startswith(f"{SNAPSHOTS}: holds no {name}; ")
    assert f"make_upgrade_snapshot.py presets {release} " in problem


def test_the_judged_release_needs_no_snapshots_of_itself(repo: Path, judge) -> None:
    write_files(repo, _compat('"2026.10.2"'))
    assert judge("v2026.10.2").problems == [
        f'{_folder(row, "003-new")}/entry.yml: `refuse_from` is "2026.12", but no final release '
        'holds this entry and it would first ship in 2026.10; write `refuse_from: "2026.10"`'
        for row in ROWS
    ]


def test_a_final_release_after_the_corpus_makes_it_incomplete(repo: Path, judge) -> None:
    git(repo, "tag", "v2026.11.0")
    (problem,) = judge(FRAMEWORK_TAG).problems
    assert problem.startswith("tests/upgrade/fixtures/from_2026_11: holds no demo-2026.11.0.tar.gz")
    assert "_shared" not in problem and "admin" not in problem


@pytest.mark.usefixtures("corpus_runs")
@pytest.mark.parametrize("tag", [FRAMEWORK_TAG, FACILITY_TAG])
def test_a_corpus_that_passes_as_that_release_passes(judge, tag: str) -> None:
    assert judge(tag) == READY


@pytest.mark.usefixtures("corpus_runs")
@pytest.mark.parametrize("tag", [FRAMEWORK_TAG, FACILITY_TAG])
def test_a_corpus_that_fails_as_that_release_fails(repo: Path, judge, tag: str) -> None:
    write_files(repo, {CORPUS_TEST: CORPUS.replace('startswith("2026.")', 'startswith("2027.")')})
    answer = judge(tag)
    assert answer.code == 1
    (problem,) = answer.problems
    assert problem.startswith(f"{CORPUS_TEST}: fails when it judges as 2026.12; ")
    assert f"`{CORPUS_RELEASE}=2026.12 uv run pytest {CORPUS_TEST}`" in problem


@pytest.mark.usefixtures("corpus_runs")
def test_options_meant_for_another_run_do_not_reach_the_corpus(
    judge, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k nothing")
    assert judge(FRAMEWORK_TAG) == READY


# --- the planned framework release ---------------------------------------------------


@pytest.mark.parametrize(
    ("stated", "says"),
    [
        (None, "states no `next-framework`"),
        ('"2026.12"', "is '2026.12', not a final release"),
        ('"2026.13.0"', "is '2026.13.0', not a final release"),
        ('"2026.12.0b1"', "is '2026.12.0b1', not a final release"),
        ("2026.12", "is 2026.12, not a final release"),
        ('"2026.10.1"', "is 2026.10.1, but v2026.10.1 is already released"),
        ('"2026.9.4"', "is 2026.9.4, but v2026.10.1 is already released"),
    ],
)
def test_a_facility_tag_needs_a_planned_framework_release(
    repo: Path, judge, stated: str | None, says: str
) -> None:
    write_files(repo, _compat(stated))
    answer = judge(FACILITY_TAG)
    assert answer.code == 1
    (problem,) = answer.problems
    assert problem.startswith(f"{PYPROJECT}: [tool.osprey-facility.compat] ") and says in problem


@pytest.mark.parametrize(
    ("tag", "stated", "release"),
    [
        (FRAMEWORK_TAG, None, "2026.12.0"),
        (FRAMEWORK_TAG, '"2026.12"', "2026.12.0"),
        (FRAMEWORK_TAG, '"2027.1.0"', "2026.12.0"),
        (FRAMEWORK_TAG, '"2025.12.0"', "2026.12.0"),
        ("v2026.12.3", '"2027.1.0"', "2026.12.3"),
        ("v2026.12.0rc1", '"2026.11.0"', "2026.12.0"),
    ],
)
def test_a_framework_tag_needs_its_own_month_as_the_planned_release(
    repo: Path, judge, tag: str, stated: str | None, release: str
) -> None:
    write_files(repo, _compat(stated))
    answer = judge(tag)
    assert answer.code == 1
    (problem,) = answer.problems
    assert problem.startswith(f"{PYPROJECT}: [tool.osprey-facility.compat] ")
    assert f'write `next-framework = "{release}"`' in problem


def test_a_framework_tag_is_judged_in_full_whatever_is_planned(repo: Path, judge) -> None:
    write_files(repo, {**_compat('"2027.1.0"'), **_notice("deployment", "003-new", "2027.1")})
    planned, date = judge(FRAMEWORK_TAG).problems
    assert planned.startswith(f"{PYPROJECT}: ")
    assert date.startswith(f"{_folder('deployment', '003-new')}/entry.yml: ")


def test_a_facility_tag_is_judged_as_the_planned_release(repo: Path, judge) -> None:
    write_files(repo, _compat('"2026.10.2"'))
    problems = judge(FACILITY_TAG).problems
    assert len(problems) == len(ROWS)
    assert all(problem.endswith('write `refuse_from: "2026.10"`') for problem in problems)


# --- what is not judged --------------------------------------------------------------


def test_a_connectors_tag_passes_without_an_installed_project() -> None:
    done = subprocess.run(
        [sys.executable, "-S", str(SCRIPT), "--tag", "osprey-connectors-v2026.12.6"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode, done.stderr) == (0, "")
    assert "nothing to check" in done.stdout


@pytest.mark.parametrize(
    "tag", ["2026.12.0", "v2026.12", "v2026.13.0", "osprey-facility-v2026.12", "osprey-panels-v1"]
)
def test_what_is_no_release_tag_cannot_be_judged(
    tag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert release_check.main(["--tag", tag]) == 2
    assert f"{tag!r} is no release tag" in capsys.readouterr().err


def test_a_clone_without_its_tags_cannot_be_judged(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for tag in ("v2026.9.0", "v2026.10.0", "v2026.10.1"):
        git(repo, "tag", "-d", tag)
    assert release_check.main(["--tag", FRAMEWORK_TAG]) == 2
    assert "fetch the tags" in capsys.readouterr().err


def test_a_release_without_a_known_preset_cannot_be_judged(repo: Path, judge) -> None:
    git(repo, "rm", "-rq", release_check.PRESETS)
    commit(repo, {})
    git(repo, "tag", "v2026.11.0")
    answer = judge(FRAMEWORK_TAG)
    assert answer.code == 2
    assert "v2026.11.0 holds no preset" in answer.problems[-1]


@pytest.mark.usefixtures("corpus_runs")
@pytest.mark.parametrize("corpus", [None, "raise SystemExit\n", "x = 1\n"])
def test_a_corpus_that_did_not_run_judges_nothing(repo: Path, judge, corpus: str | None) -> None:
    write_files(repo, _notice("deployment", "003-new", "2027.1"))
    if corpus is None:
        (repo / CORPUS_TEST).unlink()
    else:
        write_files(repo, {CORPUS_TEST: corpus})
    answer = judge(FRAMEWORK_TAG)
    assert answer.code == 2
    date, reason = answer.problems
    assert date.startswith(_folder("deployment", "003-new"))
    assert reason.startswith(f"{FRAMEWORK_TAG} cannot be judged: ")


# --- this repository -----------------------------------------------------------------


def test_the_variable_the_corpus_reads_is_the_one_that_is_set() -> None:
    assert release_check.CORPUS_RELEASE == CORPUS_RELEASE
    assert sorted(REPO_ROOT.glob(release_check.CORPUS_TESTS))


def test_this_repository_states_a_framework_release_it_can_plan() -> None:
    stated = release_check.next_framework(REPO_ROOT)
    assert release_check._CALENDAR_VERSION.fullmatch(stated)
