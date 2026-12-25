"""The note of each automatic entry a run applied, in the report and as printed.

A note tells the person who runs the upgrade what a step changed and what it
leaves to check, so it stands under its entry, before the files. An entry that
had no work changed nothing, so its note is not shown.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

import osprey.upgrade.stamp as deployment_stamp
import osprey_facility.format_stamp as facility_stamp
from osprey.cli.main import cli
from osprey.upgrade.engine import run_upgrade
from osprey.upgrade.stamp import ledger_directory
from osprey_facility.ledger import load_ledger

_NO_WORK = "def plan(_root):\n    return {}\n"

#: Refused by the check of the plan: a step never writes outside its root.
_REFUSED = 'def plan(_root):\n    return {"../outside.txt": b"x"}\n'


def _replace(rel: str, old: str, new: str) -> str:
    """The code of a step that replaces ``old`` with ``new`` in ``rel``."""
    return (
        "def plan(root):\n"
        f"    text = (root / {rel!r}).read_text()\n"
        f"    if {old!r} not in text:\n"
        "        return {}\n"
        f"    return {{{rel!r}: text.replace({old!r}, {new!r}).encode()}}\n"
    )


def _entry(ledgers: Path, row: str, number: int, slug: str, code: str) -> None:
    """An automatic entry of ``row`` at ``number``; its note is folded over two lines."""
    folder = ledgers / row / f"{number:03d}-{slug}"
    folder.mkdir(parents=True)
    (folder / "entry.yml").write_text(
        f"row: {row}\nformat: {number}\nkind: automatic\n"
        'refuse_from: "2026.12"\nfiles: ["*"]\n'
        f"note: >-\n  What {slug} changed,\n  and what it leaves.\n",
        encoding="utf-8",
    )
    (folder / "step.py").write_text(code, encoding="utf-8")
    for side in ("before", "after"):
        (folder / "example" / side).mkdir(parents=True)
        (folder / "example" / side / "a.txt").write_text(f"{side}\n", encoding="utf-8")


def _note(slug: str) -> str:
    return f"What {slug} changed, and what it leaves."


@pytest.fixture
def ledgers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Empty entry directories, one per row, read in place of the shipped ones."""
    found = tmp_path / "ledgers"
    for row in ("deployment", "facility"):
        (found / row).mkdir(parents=True)
    monkeypatch.setattr(deployment_stamp, "DEPLOYMENT_ENTRIES", found / "deployment")
    monkeypatch.setattr(facility_stamp, "FACILITY_ENTRIES", found / "facility")
    return found


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "facility").mkdir(parents=True)
    (root / "profile.yml").write_text("name: demo\n", encoding="utf-8")
    (root / "facility" / "identity.yaml").write_text("code: DEMO\n", encoding="utf-8")
    return root


def _printed(repo: Path) -> str:
    result = CliRunner().invoke(cli, ["upgrade", "--repo", str(repo)])
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    return result.output


def test_each_applied_entry_prints_its_note_once_before_its_files(
    repo: Path, ledgers: Path
) -> None:
    _entry(ledgers, "deployment", 2, "title", _replace("profile.yml", "demo", "example"))
    _entry(ledgers, "facility", 2, "rename", _replace("identity.yaml", "code:", "name:"))
    printed = _printed(repo)
    assert (
        "Applied automatically:\n"
        "  002-title (deployment)\n"
        f"    {_note('title')}\n"
        "    profile.yml\n"
        "  002-rename (facility)\n"
        f"    {_note('rename')}\n"
        "    identity.yaml\n"
    ) in printed
    for slug in ("title", "rename"):
        assert printed.count(_note(slug)) == 1

    # Applied once, so a second run has nothing to say about them.
    again = _printed(repo)
    assert "Applied automatically:" not in again
    assert _note("title") not in again
    assert _note("rename") not in again


def test_an_entry_without_work_prints_nothing(repo: Path, ledgers: Path) -> None:
    _entry(ledgers, "facility", 2, "idle", _NO_WORK)
    _entry(ledgers, "facility", 3, "rename", _replace("identity.yaml", "code:", "name:"))
    printed = _printed(repo)
    assert _note("rename") in printed
    assert "idle" not in printed


def test_an_entry_whose_step_is_refused_prints_no_note(repo: Path, ledgers: Path) -> None:
    _entry(ledgers, "facility", 2, "outside", _REFUSED)
    printed = _printed(repo)
    assert "`002-outside`" in printed
    assert _note("outside") not in printed


def test_the_report_as_json_carries_the_note(repo: Path, ledgers: Path) -> None:
    _entry(ledgers, "facility", 2, "rename", _replace("identity.yaml", "code:", "name:"))
    report = run_upgrade(repo)
    (applied,) = report.applied
    assert applied.note == _note("rename")
    document = json.loads(json.dumps([item._asdict() for item in report.applied]))
    assert document == [
        {
            "row": "facility",
            "format": 2,
            "slug": "rename",
            "note": _note("rename"),
            "files": ["identity.yaml"],
        }
    ]


@pytest.mark.parametrize("row", ["deployment", "facility"])
def test_every_shipped_note_of_an_automatic_entry_is_one_line(row: str) -> None:
    """The run prints a note as one indented line, so a line break would leave the entry."""
    entries, errors = load_ledger(ledger_directory(row), row)
    assert not errors
    notes = {entry.slug: entry.note for entry in entries if entry.kind == "automatic"}
    assert notes
    assert [slug for slug, note in notes.items() if len(note.splitlines()) != 1] == []
