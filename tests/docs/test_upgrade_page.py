"""The "Upgrading to <release>" page tells the whole step, and nothing else.

The module is ``docs/source/_ext/upgrade_page.py``. The fixture is a small tagged
repository under ``tmp_path``; the last tests read this repository.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests._by_path import load_module
from tests.scripts._tagged_repo import commit, git
from tests.upgrade.entry_steps import write_files

REPO_ROOT = Path(__file__).resolve().parents[2]
upgrade_page = load_module("upgrade_page", REPO_ROOT / "docs/source/_ext/upgrade_page.py")
page_source = upgrade_page.page_source
ENTRIES = upgrade_page.ENTRIES
MARKER = upgrade_page.MARKER

FACILITY = "packages/osprey-facility"
MARK = "may need you"
ROW = (FACILITY, "2026.11.5", "the module `parts`")

GUIDE = """# Finish the move

Prose of the guide.

## Where each path goes

Paths are relative to the root.

| Old path | New path |
| --- | --- |
| `old/`, `older/` | `new/<same>/` |
| `gone/` | not tracked |

A later step renames `new/`.

## How to finish

1. Move the rest.
"""


def _entry(
    row: str, folder: str, kind: str, note: str, guide: str = "# Do it\n\nProse.\n"
) -> dict[str, str]:
    """The files of a valid entry folder."""
    root = f"{ENTRIES[row]}/{folder}"
    files = {
        f"{root}/entry.yml": f"row: {row}\nformat: {int(folder[:3])}\nkind: {kind}\n"
        f'refuse_from: "2026.12"\nnote: >-\n  {note}\n'
        + ("" if kind == "guided" else f"title: The `{folder[4:]}` title\n")
        + ("" if kind == "notice" else 'files: ["a.yml"]\n')
    }
    if kind != "notice":
        files[f"{root}/example/one/before/a.yml"] = "a: 1\n"
    if kind == "automatic":
        files[f"{root}/example/one/after/a.yml"] = "a: 2\n"
        files[f"{root}/step.py"] = "def plan(root):\n    return {}\n"
    if kind == "guided":
        files[f"{root}/example/one/remaining.yml"] = "[]\n"
        files[f"{root}/check.py"] = "def remaining(root):\n    return []\n"
        files[f"{root}/guide.md"] = guide
    return files


def _fragment(name: str, text: str, line: str) -> dict[str, str]:
    return {f"changelog.d/{name}.changed.md": f"{MARKER} {text}\n\nUpgrade entry: {line}\n"}


@pytest.fixture()
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository on its way from 2026.11 to 2026.12, one entry of each row released."""
    row = SimpleNamespace(entries=(), reason="Python API, and a log event")
    monkeypatch.setattr(upgrade_page, "BULLET_ROWS", {ROW: row})
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    commit(
        repo,
        {
            "CHANGELOG.md": f"## [Unreleased]\n\n## [2026.11.1] - 2026-11-20\n\n- {MARKER} long ago.\n",
            "packages/osprey-connectors/CHANGELOG.md": "## [Unreleased]\n",
            f"{FACILITY}/CHANGELOG.md": "## [Unreleased]\n",
            f"{FACILITY}/pyproject.toml": "[tool.osprey-facility.compat]\n"
            'next-framework = "2026.12.0"\n',
            **_entry("deployment", "002-released-key", "notice", "Released."),
            **_entry("facility", "002-released-fact", "notice", "Released."),
        },
    )
    git(repo, "tag", "v2026.11.1")
    commit(
        repo,
        {
            **_entry(
                "deployment", "003-move-files", "automatic", "Files move, see `renamed-host`."
            ),
            **_entry(
                "deployment",
                "004-move-files-by-hand",
                "guided",
                "What `move-files` leaves to you.",
                GUIDE,
            ),
            **_entry("deployment", "005-drop-key", "automatic", "The key `a_key` goes."),
            **_entry("deployment", "006-renamed-host", "notice", "A host is renamed."),
            **_entry("facility", "003-choose-fact", "guided", "Choose, after `drop-key`."),
            **_entry("facility", "004-tidy-facts", "automatic", "See `choose-fact` for the rest."),
            **_fragment("moved", "files move.", "deployment/003-move-files"),
            **_fragment("command", "the command `x` is gone.", "none (command removed)"),
            **_fragment("built", "a built file is new.", "none (written by the build)"),
            **_fragment("example", "an example is new.", "none (example data)"),
            "changelog.d/quiet.fixed.md": "A quiet change.\n",
            f"{FACILITY}/CHANGELOG.md": "## [Unreleased]\n\n## [2026.11.5] - 2026-11-25\n\n"
            f"- {MARKER} the module\n  `parts` is `pieces`.\n",
        },
    )
    return repo


def _topic(page: str, label: str) -> str:
    """The text of one topic, from its label to the next label or section."""
    [_, after] = page.split(f".. _upgrade-{label}:\n")
    return re.split(r"^\.\. _|^[^\n]+\n-+$", after, maxsplit=1, flags=re.MULTILINE)[0]


def _section(page: str, heading: str) -> str:
    [_, after] = page.split(f"{heading}\n{'-' * len(heading)}\n")
    return re.split(r"^[^\n]+\n-+$", after, maxsplit=1, flags=re.MULTILINE)[0]


# --- what is on the page ------------------------------------------------------------


def test_the_page_is_for_the_planned_release(repo: Path) -> None:
    page = page_source(repo, None)
    assert "\nUpgrading to 2026.12\n====================\n" in page
    assert "Only the upgrade from OSPREY 2026.11 is guaranteed." in page
    assert page == page_source(repo, "2026.12.0")


def test_a_patch_release_still_shows_the_whole_step(repo: Path) -> None:
    page = page_source(repo, "2026.12.0")
    git(repo, "tag", "v2026.12.0")
    assert page_source(repo, "2026.12.0") == page
    commit(repo, {"a.txt": "a\n"})
    git(repo, "tag", "v2026.12.1")
    assert page_source(repo, "2026.12.1") == page


def test_the_next_feature_release_starts_over(repo: Path) -> None:
    git(repo, "tag", "v2026.12.0")
    write_files(repo, {"changelog.d/command.changed.md": "The command is gone.\n"})
    page = page_source(repo, "2027.1.0")
    assert "Only the upgrade from OSPREY 2026.12 is guaranteed." in page
    assert "-move-files" not in page
    assert "`parts`" not in page


def test_only_the_entries_the_baseline_lacks_are_shown(repo: Path) -> None:
    page = page_source(repo, None)
    assert re.findall(r"``(\d{3}-[a-z-]+ \([a-z]+\))``", page) == [
        "003-move-files (deployment)",
        "004-move-files-by-hand (deployment)",
        "005-drop-key (deployment)",
        "004-tidy-facts (facility)",
        "003-choose-fact (facility)",
        "006-renamed-host (deployment)",
    ]
    assert "released-" not in page


def test_an_entry_added_to_the_folder_appears(repo: Path) -> None:
    write_files(repo, _entry("facility", "005-new-notice", "notice", "Something new."))
    topic = _topic(page_source(repo, None), "facility-new-notice")
    title = "The ``new-notice`` title"
    assert topic.startswith(f"\n{title}\n{'^' * len(title)}\n\nSomething new.\n")
    assert "In the output of the command: ``005-new-notice (facility)``" in topic


def test_each_kind_has_its_section(repo: Path) -> None:
    page = page_source(repo, None)
    labels = {
        heading: re.findall(r"^\.\. _upgrade-(.+):$", _section(page, heading), re.MULTILINE)
        for heading in ("Done for you", "You do this", "Know this")
    }
    assert labels == {
        "Done for you": ["deployment-move-files", "deployment-drop-key", "facility-tidy-facts"],
        "You do this": ["facility-choose-fact"],
        "Know this": ["deployment-renamed-host"],
    }


def test_a_twin_joins_its_topic_and_marks_the_title(repo: Path) -> None:
    page = page_source(repo, None)
    topic = _topic(page, "deployment-move-files")
    assert f".. dropdown:: The ``move-files`` title ({MARK})\n" in topic
    names = "``003-move-files (deployment)``, ``004-move-files-by-hand (deployment)``"
    assert f"\n   In the output of the command: {names}\n" in topic
    assert "What the step leaves to you." in topic
    assert "move-files-by-hand:" not in page


def test_a_topic_that_leaves_nothing_has_no_mark(repo: Path) -> None:
    topic = _topic(page_source(repo, None), "deployment-drop-key")
    assert ".. dropdown:: The ``drop-key`` title\n" in topic
    assert MARK not in topic


def test_a_note_that_names_a_guided_entry_marks_the_title(repo: Path) -> None:
    topic = _topic(page_source(repo, None), "facility-tidy-facts")
    assert f".. dropdown:: The ``tidy-facts`` title ({MARK})\n" in topic


def test_each_row_has_its_heading(repo: Path) -> None:
    done = _section(page_source(repo, None), "Done for you")
    order = [
        "The deployment repository\n~",
        "_upgrade-deployment-drop-key:",
        "The facility files\n~",
    ]
    assert [done.index(one) for one in order] == sorted(done.index(one) for one in order)
    # A section about one of the two has no heading for it.
    alone = _section(page_source(repo, None), "Know this")
    assert "The deployment repository" not in alone
    title = "The ``renamed-host`` title"
    assert f"{title}\n{'~' * len(title)}\n" in alone


def test_a_slug_in_backticks_becomes_a_link(repo: Path) -> None:
    page = page_source(repo, None)
    link = ":ref:`The renamed-host title <upgrade-deployment-renamed-host>`"
    assert link in _topic(page, "deployment-move-files")
    # An entry of the other row as well.
    link = ":ref:`The drop-key title <upgrade-deployment-drop-key>`"
    assert link in _topic(page, "facility-choose-fact")
    assert "``a_key``" in _topic(page, "deployment-drop-key")


def test_the_table_of_paths_is_all_that_is_shown_of_a_guide(repo: Path) -> None:
    page = page_source(repo, None)
    assert _topic(page, "deployment-move-files").endswith("""\
   .. rubric:: Where each path goes

   Paths are relative to the root.

   .. list-table::
      :header-rows: 1

      * - Old path
        - New path
      * - ``old/``, ``older/``
        - ``new/<same>/``
      * - ``gone/``
        - not tracked

   A later step renames ``new/``.

   In the output of the command: ``003-move-files (deployment)``, ``004-move-files-by-hand (deployment)``

""")
    for other in ("Prose of the guide", "How to finish", "Move the rest", "Do it."):
        assert other not in page


# --- the breaks without an entry ----------------------------------------------------


def test_a_break_without_an_entry_is_under_its_reason(repo: Path) -> None:
    breaks = _section(page_source(repo, None), "Other breaking changes")
    assert "\nCommand removed\n~~~~~~~~~~~~~~~\n\n- The command ``x`` is gone.\n" in breaks
    # The reason of a row says more; the page does not.
    assert "\nPython API only\n~~~~~~~~~~~~~~~\n\n- The module\n  ``parts`` is" in breaks
    assert "Runtime behaviour" not in breaks
    for other in ("Files move", "built file", "example is new", "quiet", "long ago", MARKER):
        assert other not in breaks
    assert "Upgrade entry" not in breaks


def test_a_released_bullet_with_a_row_stays_through_the_patch_releases(repo: Path) -> None:
    git(repo, "tag", "v2026.12.0")
    commit(repo, {"a.txt": "a\n"})
    assert "``parts`` is ``pieces``." in page_source(repo, "2026.12.1")


def test_a_bullet_whose_row_names_an_entry_is_told_by_the_entry(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = SimpleNamespace(entries=("facility/003-choose-fact",), reason="")
    monkeypatch.setattr(upgrade_page, "BULLET_ROWS", {ROW: row})
    assert "``parts``" not in page_source(repo, None)


def test_a_released_bullet_with_neither_a_line_nor_a_row_raises(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(upgrade_page, "BULLET_ROWS", {})
    with pytest.raises(upgrade_page.PageError, match=rf"^{FACILITY}/CHANGELOG\.md:5: "):
        page_source(repo, None)


@pytest.mark.parametrize("end", ["", "\n\nUpgrade entry:"])
def test_a_fragment_with_no_answer_raises(repo: Path, end: str) -> None:
    path = "changelog.d/open.changed.md"
    write_files(repo, {path: f"{MARKER} a door is shut.{end}\n"})
    with pytest.raises(upgrade_page.PageError, match=f"^{path}: "):
        page_source(repo, None)


@pytest.mark.parametrize("line", ["none (nobody cares)", "none"])
def test_an_unknown_reason_raises(repo: Path, line: str) -> None:
    write_files(repo, _fragment("open", "a door is shut.", line))
    with pytest.raises(upgrade_page.PageError, match="does not know the reason"):
        page_source(repo, None)


def test_the_text_of_a_change_keeps_its_shape(repo: Path) -> None:
    text = (
        "a **Move** button; 2*3 `code that\nwraps`s.\n\n- one\n  more\n- two_\n\nThe `drop-key` end"
    )
    write_files(repo, _fragment("shape", text, "none (runtime behaviour)"))
    assert page_source(repo, None).endswith("""
- A **Move** button; 2\\*3 ``code that wraps``\\ s.

  - one
    more
  - two\\_

  The :ref:`The drop-key title <upgrade-deployment-drop-key>` end
""")


# --- what stops the build -----------------------------------------------------------


@pytest.mark.parametrize("other", [None, "v2026.12.0"])
def test_missing_tags_raise_and_name_the_command(repo: Path, other: str | None) -> None:
    git(repo, "tag", "-d", "v2026.11.1")
    if other:
        git(repo, "tag", other)
    with pytest.raises(upgrade_page.HistoryUnavailable, match=r"git fetch --tags"):
        page_source(repo, None)


def test_an_entry_that_does_not_load_raises(repo: Path) -> None:
    (repo / ENTRIES["facility"] / "003-choose-fact" / "guide.md").unlink()
    with pytest.raises(upgrade_page.PageError, match="003-choose-fact.*guide.md"):
        page_source(repo, None)


def test_a_fragment_that_cannot_be_read_raises(repo: Path) -> None:
    write_files(repo, {"changelog.d/other.broken.md": f"{MARKER} shut.\n"})
    with pytest.raises(upgrade_page.PageError, match="other.broken.md"):
        page_source(repo, None)


# --- the extension ------------------------------------------------------------------


@pytest.mark.parametrize(("released", "expected"), [(True, "2026.12.1"), (False, None)])
def test_sphinx_reads_the_page_in_place_of_its_file(
    monkeypatch: pytest.MonkeyPatch, released: bool, expected: str | None
) -> None:
    monkeypatch.setattr(upgrade_page, "is_release", lambda: released)
    monkeypatch.setattr(upgrade_page, "page_source", lambda repo, release: f"{repo} {release}")
    app = Mock()
    app.config.release = "2026.12.1" if released else "dev"
    assert upgrade_page.setup(app)["parallel_read_safe"] is True
    handlers = dict(call.args for call in app.connect.call_args_list)

    source = ["a comment"]
    handlers["source-read"](app, "how-to/other", source)
    assert source == ["a comment"]
    handlers["source-read"](app, upgrade_page.DOCNAME, source)
    assert source == [f"{REPO_ROOT} {expected}"]

    outdated = handlers["env-get-outdated"]
    env = SimpleNamespace(found_docs={upgrade_page.DOCNAME})
    assert outdated(app, env, set(), set(), set()) == [upgrade_page.DOCNAME]
    assert outdated(app, SimpleNamespace(found_docs=set()), set(), set(), set()) == []


# --- this repository ----------------------------------------------------------------


@pytest.fixture(scope="module")
def baseline() -> str:
    release = upgrade_page.next_framework(REPO_ROOT)
    found = upgrade_page.release_before(REPO_ROOT, release)
    assert found is not None
    return found


@pytest.fixture(scope="module")
def page() -> str:
    return page_source(REPO_ROOT, None)


def test_every_new_entry_is_named_once_and_no_other(baseline: str, page: str) -> None:
    expected = [
        f"{path.parent.name} ({row})"
        for row, directory in ENTRIES.items()
        for path in (REPO_ROOT / directory).glob("*/entry.yml")
        if path.parent.name not in upgrade_page.entry_trees(REPO_ROOT, baseline, row)
    ]
    assert sorted(re.findall(r"``(\d{3}-\S+ \(\w+\))``", page)) == sorted(expected)


def test_every_link_to_a_topic_has_its_label(page: str) -> None:
    labels = re.findall(r"^\.\. _(upgrade-.+):$", page, re.MULTILINE)
    assert len(labels) == len(set(labels))
    assert set(re.findall(r"<(upgrade-[^>]+)>`", page)) <= set(labels)


def test_the_retired_paths_of_each_new_guide_are_shown(baseline: str, page: str) -> None:
    guides = [
        path
        for row, directory in ENTRIES.items()
        for path in (REPO_ROOT / directory).glob("*/guide.md")
        if path.parent.name not in upgrade_page.entry_trees(REPO_ROOT, baseline, row)
        and "\n## Where each path goes\n" in path.read_text(encoding="utf-8")
    ]
    assert page.count(".. rubric:: Where each path goes\n") == len(guides)
    assert page.count(".. list-table::\n") == len(guides)


def test_every_break_without_an_entry_is_shown_or_has_a_reason_to_be_left_out(
    baseline: str, page: str
) -> None:
    def plain(text: str) -> str:
        return re.sub(r"[`\\]", "", " ".join(text.split())).lower()

    shown = plain(page)
    changes, unreadable = upgrade_page.read_changes(REPO_ROOT, baseline)
    assert unreadable == []
    for change in changes:
        if not change.marked:
            continue
        line = upgrade_page.entry_line(change.text)
        answer = line or upgrade_page.row_for(change, upgrade_page.BULLET_ROWS)
        if answer.entries:
            continue
        reason = line.reasons[0] if line else answer.reason
        left_out = reason in {
            "written by the build",
            "example data",
            "no final framework release read the file names it replaces",
            "the framework's changelog says the same",
        }
        message = plain(change.message.split("Upgrade entry:")[0])
        assert (message in shown) is not left_out, change.where


def test_a_change_that_two_changelogs_tell_is_on_the_page_once(page: str) -> None:
    changelog = (REPO_ROOT / "packages/osprey-connectors/CHANGELOG.md").read_text(encoding="utf-8")
    assert "`simulation.status.STATUS_NO_DECK` is" in changelog
    assert page.count("no_deck") == 1


def test_a_renamed_name_that_a_notice_covers_is_not_among_the_changes_no_step_covers(
    page: str,
) -> None:
    covered, uncovered = page.split("No upgrade step covers these", 1)
    assert "published_machine_kind" in covered
    assert "published_machine_kind" not in uncovered
