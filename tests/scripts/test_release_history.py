"""What git says about past releases: final tags, the entries they hold, their files.

The module is ``scripts/release_history.py``. Each fixture is a small tagged
repository under ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.format_stamp import FACILITY_ENTRIES
from tests._by_path import load_module
from tests.scripts._tagged_repo import commit, git

REPO_ROOT = Path(__file__).resolve().parents[2]
history = load_module("release_history", REPO_ROOT / "scripts" / "release_history.py")

PREFIX = {"deployment": "v", "facility": "osprey-facility-v"}
ROWS = tuple(PREFIX)
#: The release the tests judge, before its tags exist and with them at HEAD.
JUDGED = "2026.11.0"


def _entry(folder: str, note: str) -> dict[str, str]:
    """The same entry folder in both rows."""
    return {f"{history.ENTRIES[row]}/{folder}/entry.yml": f"note: {note}\n" for row in ROWS}


def _tag(repo: Path, version: str) -> None:
    """``version`` tagged for the framework and for the facility package."""
    for prefix in PREFIX.values():
        git(repo, "tag", f"{prefix}{version}")


def _tree(repo: Path, revision: str, row: str, folder: str) -> str:
    return git(repo, "rev-parse", f"{revision}:{history.ENTRIES[row]}/{folder}")


@pytest.fixture()
def beta_only(tmp_path: Path) -> Path:
    """A repository whose one release is a beta that holds one entry."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    commit(repo, {"CHANGELOG.md": "beta\n", **_entry("002-first", "beta")})
    _tag(repo, "2026.9.0b1")
    return repo


@pytest.fixture()
def repo(beta_only: Path) -> Path:
    """Two finals after the beta, a tag off the branch, and an entry no release holds.

    2026.9.0 holds ``002-first``; 2026.10.0 holds it edited, and ``003-second``.
    ``004-elsewhere`` is only at the tag off the branch, ``005-new`` only at HEAD.
    """
    commit(beta_only, {"CHANGELOG.md": "nine\r\n", **_entry("002-first", "final")})
    _tag(beta_only, "2026.9.0")
    git(beta_only, "checkout", "-q", "-b", "side")
    commit(beta_only, _entry("004-elsewhere", "side"))
    _tag(beta_only, "2026.12.0")
    git(beta_only, "checkout", "-q", "-")
    commit(
        beta_only,
        {"CHANGELOG.md": "ten\n", **_entry("002-first", "edited"), **_entry("003-second", "x")},
    )
    _tag(beta_only, "2026.10.0")
    commit(beta_only, _entry("005-new", "x"))
    return beta_only


@pytest.fixture(params=["before the tag exists", "with the tag at HEAD"])
def judged(repo: Path, request: pytest.FixtureRequest) -> Path:
    if request.param == "with the tag at HEAD":
        _tag(repo, JUDGED)
    return repo


def test_the_newest_final_release_is_the_highest_version_on_the_branch(repo: Path) -> None:
    assert history.last_final_release(repo) == "v2026.10.0"


def test_a_tag_at_head_counts_unless_it_is_the_judged_one(repo: Path) -> None:
    _tag(repo, JUDGED)
    assert history.last_final_release(repo) == f"v{JUDGED}"
    assert history.last_final_release(repo, before=f"v{JUDGED}") == "v2026.10.0"


def test_the_last_final_release_does_not_depend_on_the_judged_tag(judged: Path) -> None:
    assert history.last_final_release(judged, before=f"v{JUDGED}") == "v2026.10.0"


@pytest.mark.parametrize("row", ROWS)
def test_final_releases_run_from_the_oldest(repo: Path, row: str) -> None:
    prefix = PREFIX[row]
    git(repo, "tag", f"{prefix}2026.10.1rc1")
    git(repo, "tag", f"{prefix}2026.10.0.post1")
    assert history.final_releases(repo, row) == [f"{prefix}2026.9.0", f"{prefix}2026.10.0"]


@pytest.mark.parametrize("row", ROWS)
def test_an_entry_is_released_by_the_first_final_tag_that_holds_it(judged: Path, row: str) -> None:
    prefix = PREFIX[row]
    nine, ten = f"{prefix}2026.9.0", f"{prefix}2026.10.0"
    assert history.released_entries(judged, row, before=f"{prefix}{JUDGED}") == {
        "002-first": (nine, _tree(judged, nine, row, "002-first")),
        "003-second": (ten, _tree(judged, ten, row, "003-second")),
    }


@pytest.mark.parametrize("row", ROWS)
def test_the_tag_at_head_releases_the_new_entry(repo: Path, row: str) -> None:
    _tag(repo, JUDGED)
    released = history.released_entries(repo, row)
    assert released["005-new"] == (f"{PREFIX[row]}{JUDGED}", _tree(repo, "HEAD", row, "005-new"))


def test_each_row_reads_the_tags_of_its_own_package(repo: Path) -> None:
    git(repo, "tag", f"osprey-facility-v{JUDGED}")
    assert "005-new" in history.released_entries(repo, "facility")
    assert "005-new" not in history.released_entries(repo, "deployment")
    assert history.last_final_release(repo) == "v2026.10.0"


def test_a_removed_entry_stays_released(repo: Path) -> None:
    git(repo, "rm", "-rq", f"{history.ENTRIES['deployment']}/002-first")
    git(repo, "commit", "-q", "-m", "drop")
    _tag(repo, JUDGED)
    assert history.released_entries(repo, "deployment")["002-first"][0] == "v2026.9.0"


@pytest.mark.parametrize("row", ROWS)
def test_entry_trees_are_the_folders_at_the_tag(repo: Path, row: str) -> None:
    tag = f"{PREFIX[row]}2026.10.0"
    assert history.entry_trees(repo, tag, row) == {
        folder: _tree(repo, tag, row, folder) for folder in ("002-first", "003-second")
    }


def test_a_mode_change_changes_the_tree_id(repo: Path) -> None:
    before = history.entry_trees(repo, "v2026.10.0", "deployment")["003-second"]
    entry = f"{history.ENTRIES['deployment']}/003-second/entry.yml"
    git(repo, "update-index", "--chmod=+x", entry)
    git(repo, "commit", "-q", "-m", "mode")
    _tag(repo, JUDGED)
    assert history.entry_trees(repo, f"v{JUDGED}", "deployment")["003-second"] != before


def test_a_release_without_entries_holds_none(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    commit(tmp_path, {f"{history.ENTRIES['deployment']}/README.md": "x\n"})
    _tag(tmp_path, "2026.9.0")
    for row in ROWS:
        assert history.entry_trees(tmp_path, f"{PREFIX[row]}2026.9.0", row) == {}
        assert history.released_entries(tmp_path, row) == {}


def test_text_is_what_the_file_said_at_the_tag(repo: Path) -> None:
    assert history.text_at(repo, "v2026.9.0", "CHANGELOG.md") == "nine\r\n"
    assert history.text_at(repo, "v2026.10.0", "CHANGELOG.md") == "ten\n"


def test_a_path_that_is_no_file_at_the_tag_has_no_text(repo: Path) -> None:
    assert history.text_at(repo, "v2026.10.0", "missing.md") is None
    assert history.text_at(repo, "v2026.10.0", "src") is None


def test_a_branch_named_like_the_tag_is_not_read(repo: Path) -> None:
    git(repo, "branch", "v2026.9.0")
    assert history.text_at(repo, "v2026.9.0", "CHANGELOG.md") == "nine\r\n"


def _answers(repo: Path, tag: str) -> list:
    return [
        lambda: history.last_final_release(repo),
        lambda: history.final_releases(repo, "deployment"),
        lambda: history.released_entries(repo, "deployment"),
        lambda: history.entry_trees(repo, tag, "deployment"),
        lambda: history.text_at(repo, tag, "CHANGELOG.md"),
    ]


def test_a_shallow_clone_answers_nothing(repo: Path, tmp_path: Path) -> None:
    _tag(repo, JUDGED)
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow))
    for answer in _answers(shallow, f"v{JUDGED}"):
        with pytest.raises(history.HistoryUnavailable, match="shallow"):
            answer()


@pytest.mark.parametrize("tag", ["v2026.8.0", "v2026.12.0"], ids=["absent", "off the branch"])
def test_a_tag_this_history_lacks_is_refused(repo: Path, tag: str) -> None:
    for answer in _answers(repo, tag)[3:]:
        with pytest.raises(history.HistoryUnavailable, match=tag):
            answer()


@pytest.mark.parametrize("row", ROWS)
def test_a_beta_is_no_final_release(beta_only: Path, row: str) -> None:
    for answer in (history.final_releases, history.released_entries):
        with pytest.raises(history.HistoryUnavailable, match=f"{PREFIX[row]}YYYY.M.P"):
            answer(beta_only, row)
    with pytest.raises(history.HistoryUnavailable, match="final release"):
        history.last_final_release(beta_only)


def test_the_first_final_release_judged_has_none_before_it(beta_only: Path) -> None:
    _tag(beta_only, "2026.9.0")
    assert history.last_final_release(beta_only) == "v2026.9.0"
    with pytest.raises(history.HistoryUnavailable):
        history.last_final_release(beta_only, before="v2026.9.0")


def test_a_directory_outside_git_is_refused(tmp_path: Path) -> None:
    with pytest.raises(history.HistoryUnavailable):
        history.last_final_release(tmp_path)


def test_the_entries_are_read_where_each_row_keeps_them() -> None:
    assert REPO_ROOT / history.ENTRIES["deployment"] == DEPLOYMENT_ENTRIES
    assert REPO_ROOT / history.ENTRIES["facility"] == FACILITY_ENTRIES
