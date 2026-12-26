"""Every breaking change names its upgrade entry, and every lost key has one.

The module is ``scripts/check_breaking_changes.py``. Each fixture is a small
tagged repository under ``tmp_path``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests._by_path import load_module
from tests.scripts._tagged_repo import commit, git
from tests.upgrade.entry_steps import write_files

REPO_ROOT = Path(__file__).resolve().parents[2]
breaking = load_module(
    "check_breaking_changes", REPO_ROOT / "scripts" / "check_breaking_changes.py"
)
Row = breaking.Row
EntryLine = breaking.EntryLine

RELEASED = "v2026.10.0"
CONNECTORS = "packages/osprey-connectors"
FACILITY = "packages/osprey-facility"

AUTOMATIC = "deployment/002-drop-colour"
GUIDED = "deployment/003-size-by-hand"
FACILITY_ENTRY = "facility/002-new-paths"

FRAGMENT = "changelog.d/colour.removed.md"
CHANGES = f"{FACILITY}/CHANGELOG.md"

#: The bullet a package released without a line, and the key only a guided entry retires.
BULLET = (FACILITY, "2026.11.0", "a facility tree is read")
BULLET_ROWS = {BULLET: Row((FACILITY_ENTRY,))}
KEY_ROWS = {"web.size": Row((GUIDED,))}


def _manifest(*keys: str) -> dict[str, str]:
    return {breaking.KEY_MANIFEST: "keys:\n" + "".join(f"  {key}: {{}}\n" for key in keys)}


def _entry(entry: str, kind: str, **example: str) -> dict[str, str]:
    """An entry folder; *example* gives the profile of its ``before`` and ``after`` trees."""
    folder = breaking._folder(entry)
    return {
        f"{folder}/entry.yml": f"kind: {kind}\n",
        **{f"{folder}/example/one/{side}/profile.yml": text for side, text in example.items()},
    }


def _fragment(line: str | None = f"Upgrade entry: {AUTOMATIC}, {GUIDED}") -> dict[str, str]:
    body = f"{breaking.MARKER} a panel has no colour and no\nsize.\n"
    return {FRAGMENT: body if line is None else f"{body}\n{line}\n"}


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """A repository in which everything since 2026.10.0 is accounted for.

    Two keys left: ``web.colour`` by an automatic entry, ``web.size`` by a
    guided one. The facility package has published a break without a line.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    write_files(
        repo,
        {
            "CHANGELOG.md": "## [Unreleased]\n\n## [2026.10.0] - 2026-10-01\n\n"
            f"- {breaking.MARKER} settled long ago.\n",
            f"{CONNECTORS}/CHANGELOG.md": "## [Unreleased]\n",
            **_manifest("web.colour", "web.size", "web.port"),
            **_entry("deployment/001-released", "automatic"),
        },
    )
    commit(repo)
    git(repo, "tag", RELEASED)
    write_files(
        repo,
        {
            **_manifest("web.port"),
            **_entry(
                AUTOMATIC,
                "automatic",
                before="config:\n  web.colour: red\n  web:\n    port: 1\n",
                after="config:\n  web:\n    port: 1\n",
            ),
            **_entry(GUIDED, "guided", before="config: {web: {size: 2}}\n"),
            **_entry(FACILITY_ENTRY, "guided"),
            **_fragment(),
            "changelog.d/quiet.fixed.md": "A panel opens again.\n",
            CHANGES: "## [Unreleased]\n\n## [2026.11.0] - 2026-11-01\n\n### Changed\n\n"
            f"- {breaking.MARKER} a facility tree\n  is read from new paths.\n"
            "- A quiet change.\n",
        },
    )
    # The fold works on the checkout its own script lies in.
    (repo / "scripts").mkdir()
    shutil.copy(REPO_ROOT / "scripts/changelog_fragments.py", repo / "scripts")
    commit(repo)
    return repo


def _check(repo: Path, bullet_rows=BULLET_ROWS, key_rows=KEY_ROWS) -> list[str]:
    problems, settled = breaking.check(repo, bullet_rows, key_rows)
    assert settled == []
    return problems


def _append(repo: Path, path: str, text: str) -> None:
    (repo / path).write_text((repo / path).read_text(encoding="utf-8") + text, encoding="utf-8")


# --- the line -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("last", "expected"),
    [
        ("Upgrade entry: deployment/002-a", EntryLine(("deployment/002-a",), ())),
        (
            "Upgrade entry: deployment/002-a, facility/003-b",
            EntryLine(("deployment/002-a", "facility/003-b"), ()),
        ),
        (
            "Upgrade entry: deployment/002-a <!-- retired-spelling -->",
            EntryLine(("deployment/002-a",), ()),
        ),
        ("Upgrade entry: none (example data)", EntryLine((), ("example data",))),
        ("Upgrade entry: none", EntryLine((), ("",))),
        ("Upgrade entry:", EntryLine((), ())),
        # A merged bullet keeps the line of every change in it.
        (
            "Upgrade entry: deployment/002-a\nUpgrade entry: none (example data)",
            EntryLine(("deployment/002-a",), ("example data",)),
        ),
        ("The upgrade entry is deployment/002-a.", None),
        ("Upgrade entry: deployment/002-a,\ndeployment/003-b", None),
    ],
)
def test_the_last_paragraph_is_the_entry_line(last: str, expected) -> None:
    assert breaking.entry_line(f"A change.\n\n{last}\n") == expected


@pytest.mark.parametrize(
    "text",
    [
        "A change.\nUpgrade entry: deployment/002-a",
        "A change.\n\nUpgrade entry: deployment/002-a\n\nMore words.",
    ],
)
def test_a_line_that_is_not_the_last_paragraph_is_none(text: str) -> None:
    assert breaking.entry_line(text) is None


# --- the changes -------------------------------------------------------------------


def test_a_repository_that_accounts_for_everything_passes(repo: Path) -> None:
    assert _check(repo) == []


@pytest.mark.parametrize("tree", ["", f"{CONNECTORS}/", f"{FACILITY}/"])
def test_a_breaking_fragment_without_a_line_fails(repo: Path, tree: str) -> None:
    path = f"{tree}changelog.d/other.changed.md"
    write_files(repo, {path: f"{breaking.MARKER} a door is shut.\n"})
    [problem] = _check(repo)
    assert problem.startswith(f"{path}: this breaking change does not say how")
    for word in ("`Upgrade entry: <row>/<folder>", "none (<reason>)", *breaking.REASONS):
        assert word in problem
    assert "versioned-things.rst" in problem
    assert "BULLET_ROWS" not in problem


def test_a_fragment_without_the_marker_needs_no_line(repo: Path) -> None:
    write_files(repo, {"changelog.d/other.changed.md": "A door shuts by itself.\n"})
    assert _check(repo) == []


def test_a_fragment_that_cannot_be_read_fails(repo: Path) -> None:
    write_files(repo, {f"{CONNECTORS}/changelog.d/other.broken.md": f"{breaking.MARKER} shut.\n"})
    [problem] = _check(repo)
    assert problem.startswith(f"{CONNECTORS}/changelog.d/other.broken.md: unknown type")


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Upgrade entry: deployment/002-drop-color", f"is no entry (is it `{AUTOMATIC}`?)"),
        ("Upgrade entry: 002-drop-colour", "`002-drop-colour`, which is no entry"),
        ("Upgrade entry: zzz", "`zzz`, which is no entry. Write"),
        ("Upgrade entry: none", "says `none` with no reason"),
        ("Upgrade entry: none (nobody cares)", "with the reason `nobody cares`"),
        ("Upgrade entry:", "line is empty"),
    ],
)
def test_a_line_that_names_no_entry_and_no_known_reason_fails(
    repo: Path, line: str, expected: str
) -> None:
    path = "changelog.d/other.changed.md"
    write_files(repo, {path: f"{breaking.MARKER} a door is shut.\n\n{line}\n"})
    [problem] = _check(repo)
    assert problem.startswith(f"{path}: its `Upgrade entry:` line")
    assert expected in problem


@pytest.mark.parametrize("reason", breaking.REASONS)
def test_each_reason_for_no_entry_passes(repo: Path, reason: str) -> None:
    text = f"{breaking.MARKER} a door is shut.\n\nUpgrade entry: none ({reason})\n"
    write_files(repo, {"changelog.d/other.changed.md": text})
    assert _check(repo) == []


def test_the_readme_lists_the_same_reasons() -> None:
    readme = (REPO_ROOT / "changelog.d/README.md").read_text(encoding="utf-8")
    assert tuple(re.findall(r"^\| `([^`]+)` \|", readme, re.MULTILINE)) == breaking.REASONS


def test_a_released_bullet_without_a_line_or_a_row_fails(repo: Path) -> None:
    line, entry = _check(repo, bullet_rows={})
    assert line.startswith(f"{CHANGES}:7: this breaking change")
    assert "If 2026.11.0 is already published, add a row to BULLET_ROWS" in line
    assert FACILITY_ENTRY in entry


def test_a_released_bullet_with_its_own_line_passes(repo: Path) -> None:
    text = (repo / CHANGES).read_text(encoding="utf-8")
    text = text.replace("new paths.\n", f"new paths.\n\n  Upgrade entry: {FACILITY_ENTRY}\n")
    write_files(repo, {CHANGES: text})
    assert _check(repo, bullet_rows={}) == []


def test_the_fold_keeps_the_line(repo: Path) -> None:
    subprocess.run(
        [sys.executable, str(repo / "scripts/changelog_fragments.py"), "apply"],
        check=True,
        capture_output=True,
        timeout=60,
    )
    assert not (repo / FRAGMENT).exists()
    assert f"  Upgrade entry: {AUTOMATIC}" in (repo / "CHANGELOG.md").read_text(encoding="utf-8")
    assert _check(repo) == []


def test_a_section_the_last_release_holds_is_not_judged(repo: Path) -> None:
    _append(repo, "CHANGELOG.md", f"- {breaking.MARKER} settled as well.\n")
    assert _check(repo) == []


def test_a_pre_release_settles_nothing(repo: Path) -> None:
    git(repo, "tag", "v2026.11.0b1")
    assert len(_check(repo, bullet_rows={})) == 2


# --- the entries -------------------------------------------------------------------


def test_an_entry_nobody_names_fails(repo: Path) -> None:
    write_files(repo, _entry("facility/003-lone", "notice"))
    [problem] = _check(repo)
    assert problem.startswith(f"{breaking._folder('facility/003-lone')}: no breaking change names")
    assert "`Upgrade entry: facility/003-lone`" in problem
    assert f"`{breaking.MARKER}`" in problem


def test_an_entry_only_an_unmarked_change_names_fails(repo: Path) -> None:
    path = "changelog.d/lone.changed.md"
    write_files(repo, _entry("facility/003-lone", "notice"))
    write_files(repo, {path: "A lone change.\n\nUpgrade entry: facility/003-lone\n"})
    [problem] = _check(repo)
    assert f"{path} has the line and lacks the start" in problem


def test_an_entry_the_last_release_holds_needs_no_name(repo: Path) -> None:
    assert (repo / breaking._folder("deployment/001-released")).is_dir()
    assert _check(repo) == []


def test_a_key_row_names_its_entry(repo: Path) -> None:
    write_files(repo, _fragment(f"Upgrade entry: {AUTOMATIC}"))
    assert _check(repo) == []


# --- the keys ----------------------------------------------------------------------


def test_a_key_that_left_without_an_entry_fails(repo: Path) -> None:
    write_files(repo, _manifest("web.new"))
    [problem] = _check(repo)
    assert problem.startswith(f"`web.port`: {RELEASED} reads this `config:` key")
    for word in ("before/", "after/", "KEY_ROWS", "versioned-things.rst"):
        assert word in problem


def test_a_guided_example_proves_nothing(repo: Path) -> None:
    [problem] = _check(repo, key_rows={})
    assert problem.startswith("`web.size`:")


def test_an_example_that_keeps_the_key_proves_nothing(repo: Path) -> None:
    kept = "config: {web: {colour: red}}\n"
    write_files(repo, _entry(AUTOMATIC, "automatic", before=kept, after=kept))
    [problem] = _check(repo)
    assert problem.startswith("`web.colour`:")


def test_an_example_shows_only_the_keys_under_config(repo: Path) -> None:
    write_files(repo, _entry(AUTOMATIC, "automatic", before="web: {colour: red}\n", after="{}\n"))
    [problem] = _check(repo)
    assert problem.startswith("`web.colour`:")


def test_a_released_entry_proves_nothing_for_a_key_that_left_since(repo: Path) -> None:
    folder = f"{breaking.ENTRIES['deployment']}/001-released/example/one"
    write_files(
        repo,
        {
            f"{folder}/before/profile.yml": "config: {web: {port: 1}}\n",
            f"{folder}/after/profile.yml": "{}\n",
            **_manifest("web.new"),
        },
    )
    [problem] = _check(repo)
    assert problem.startswith("`web.port`:")


@pytest.mark.parametrize("stated", ["web.colour.<name>.deep", "web.<part>.panel.deep"])
def test_a_placeholder_in_a_key_stands_for_any_name(repo: Path, stated: str) -> None:
    write_files(repo, _manifest("web.port", stated))
    commit(repo)
    git(repo, "tag", "v2026.11.0")
    before = "config: {web: {colour: {panel: {deep: 1}}}}\n"
    write_files(repo, _manifest("web.port"))
    write_files(repo, _entry("deployment/004-deep", "automatic", before=before, after="{}\n"))
    write_files(repo, _fragment("Upgrade entry: deployment/004-deep"))
    assert breaking.check(repo, {}, {}) == ([], [])


def test_a_key_row_answers_for_the_keys_below_it(repo: Path) -> None:
    write_files(repo, _manifest("web.port", "web.size.width", "web.sizes"))
    commit(repo)
    git(repo, "tag", "v2026.11.0")
    write_files(repo, _manifest("web.port"))
    [problem], _settled = breaking.check(repo, {}, KEY_ROWS)
    assert problem.startswith("`web.sizes`:")


# --- the rows ----------------------------------------------------------------------


def test_a_bullet_row_whose_bullet_is_gone_fails(repo: Path) -> None:
    rows = {**BULLET_ROWS, (FACILITY, "2026.11.0", "no such words"): Row(reason="example data")}
    [problem] = _check(repo, bullet_rows=rows)
    assert problem.startswith(f'BULLET_ROWS row "no such words" ({CHANGES}, 2026.11.0): no bullet')


def test_a_bullet_row_whose_bullet_has_its_own_line_fails(repo: Path) -> None:
    text = (repo / CHANGES).read_text(encoding="utf-8")
    text = text.replace("new paths.\n", f"new paths.\n\n  Upgrade entry: {FACILITY_ENTRY}\n")
    write_files(repo, {CHANGES: text})
    [problem] = _check(repo)
    assert f"{CHANGES}:7 ends with its own `Upgrade entry:` line; delete the row" in problem


def test_a_bullet_row_that_fits_two_bullets_fails(repo: Path) -> None:
    _append(repo, CHANGES, f"- {breaking.MARKER} a facility tree is read twice.\n")
    [problem] = _check(repo)
    assert "2 bullets start with these words" in problem


def test_a_key_row_whose_key_is_back_fails(repo: Path) -> None:
    write_files(repo, _manifest("web.port", "web.size"))
    [problem] = _check(repo)
    assert problem.startswith("KEY_ROWS row `web.size`:")
    assert "lists `web.size`, so the key is not gone; delete the row" in problem


@pytest.mark.parametrize("row", [Row(), Row((GUIDED,), "example data"), Row(reason=" ")])
def test_a_row_gives_entries_or_a_reason(repo: Path, row) -> None:
    problems = _check(repo, key_rows={"web.size": row})
    assert problems == [
        "KEY_ROWS row `web.size`: give it either entries or a reason in "
        "scripts/check_breaking_changes.py"
    ]


def test_a_row_with_a_reason_passes(repo: Path) -> None:
    assert _check(repo, key_rows={"web.size": Row(reason="no profile could state it")}) == []


def test_a_row_that_names_no_entry_fails(repo: Path) -> None:
    rows = {BULLET: Row((FACILITY_ENTRY, "facility/002-old-paths"))}
    [problem] = _check(repo, bullet_rows=rows)
    assert "`facility/002-old-paths`, which is no entry" in problem


# --- the next release --------------------------------------------------------------


_KEY_SETTLED = (
    "KEY_ROWS row `web.size`: {} settled it; delete the row in scripts/check_breaking_changes.py"
)


@pytest.mark.parametrize("tags", [["v2026.11.0"], ["v2026.11.0", "v2026.11.1"]])
def test_the_releases_of_one_month_do_not_settle_a_bullet_row(repo: Path, tags: list[str]) -> None:
    assert _check(repo) == []
    for tag in tags:
        git(repo, "tag", tag)
    problems, settled = breaking.check(repo, BULLET_ROWS, KEY_ROWS)
    assert problems == []
    assert settled == [_KEY_SETTLED.format(tags[-1])]


def test_the_first_release_of_a_later_month_settles_a_bullet_row(repo: Path) -> None:
    git(repo, "tag", "v2026.11.0")
    git(repo, "tag", "v2026.12.0")
    problems, settled = breaking.check(repo, BULLET_ROWS, KEY_ROWS)
    assert problems == []
    assert settled == [
        f'BULLET_ROWS row "{BULLET[2]}" ({CHANGES}, 2026.11.0): v2026.11.0 settled it; '
        "delete the row in scripts/check_breaking_changes.py",
        _KEY_SETTLED.format("v2026.12.0"),
    ]


def test_without_a_release_of_an_earlier_month_no_bullet_row_is_settled(repo: Path) -> None:
    git(repo, "tag", "v2026.11.0")
    git(repo, "tag", "-d", RELEASED)
    problems, settled = breaking.check(repo, BULLET_ROWS, KEY_ROWS)
    assert problems == []
    assert settled == [_KEY_SETTLED.format("v2026.11.0")]


@pytest.mark.parametrize("tag", ["v2026.11.0", "v2026.12.0"])
def test_a_row_of_a_released_section_passes_whatever_became_of_its_bullet_and_key(
    repo: Path, tag: str
) -> None:
    git(repo, "tag", "v2026.11.0")
    if tag != "v2026.11.0":
        git(repo, "tag", tag)
    text = (repo / CHANGES).read_text(encoding="utf-8")
    write_files(repo, {CHANGES: text.replace("a facility tree", "the facility tree")})
    write_files(repo, _manifest("web.port", "web.size"))
    problems, _settled = breaking.check(repo, BULLET_ROWS, KEY_ROWS)
    assert problems == []


# --- the command -------------------------------------------------------------------


def _main(repo: Path, monkeypatch: pytest.MonkeyPatch, key_rows=KEY_ROWS) -> int:
    monkeypatch.setattr(breaking, "REPO_ROOT", repo)
    monkeypatch.setattr(breaking, "BULLET_ROWS", BULLET_ROWS)
    monkeypatch.setattr(breaking, "KEY_ROWS", key_rows)
    return breaking.main(["check"])


def test_the_command_reports_each_problem_and_exits_1(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _main(repo, monkeypatch) == 0
    assert _main(repo, monkeypatch, {}) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("`web.size`:")
    assert err.count("\n") == 1


def test_the_command_reports_a_settled_row_and_exits_0(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    git(repo, "tag", "v2026.11.0")
    assert _main(repo, monkeypatch) == 0
    out, err = capsys.readouterr()
    assert out.count("settled it; delete the row") == 1
    assert err == ""


def test_the_command_exits_2_without_the_tags(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    git(repo, "tag", "-d", RELEASED)
    assert _main(repo, monkeypatch) == 2
    assert "fetch the tags" in capsys.readouterr().err


def test_a_release_without_the_manifest_cannot_answer(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    git(repo, "rm", "-q", breaking.KEY_MANIFEST)
    commit(repo)
    git(repo, "tag", "v2026.11.0")
    write_files(repo, _manifest("web.port"))
    assert _main(repo, monkeypatch) == 2
    assert f"v2026.11.0 holds no {breaking.KEY_MANIFEST}" in capsys.readouterr().err
