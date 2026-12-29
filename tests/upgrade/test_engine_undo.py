"""What ``run_upgrade`` says of a failed step whose changes could not all be undone.

Each test runs one synthetic facility entry on a fixture repository, makes the
step fail and one part of the undo fail with it, and holds the row's sentence
to what the tree looks like afterwards.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.upgrade import engine
from osprey.upgrade.engine import RowOutcome, run_upgrade
from osprey.upgrade.locate import RowState
from osprey_facility.format_stamp import FORMAT_STAMP_NAME, StampWriteError
from tests.upgrade.entry_steps import write_files

#: A step that rewrites two files and writes a third in a new directory.
_STEP = """\
def plan(_root):
    return {
        "first.yaml": b"first: new\\n",
        "made/new.yaml": b"made: true\\n",
        "second.yaml": b"second: new\\n",
    }
"""

_BEFORE = {
    "identity.yaml": "code: DEMO\n",
    "first.yaml": "first: old\n",
    "second.yaml": "second: old\n",
}


@pytest.fixture
def facility(tmp_path: Path) -> Path:
    """The facility tree of a small deployment repository."""
    repo = tmp_path / "repo"
    write_files(repo, {"profile.yml": "name: demo\n"})
    return write_files(repo / "facility", _BEFORE)


@pytest.fixture
def ledgers(tmp_path: Path) -> dict[str, Path]:
    """An empty deployment ledger, and a facility ledger holding the one step."""
    found = {row: tmp_path / "ledgers" / row for row in ("deployment", "facility")}
    found["deployment"].mkdir(parents=True)
    write_files(
        found["facility"] / "002-three-files",
        {
            "entry.yml": "row: facility\nformat: 2\nkind: automatic\ntitle: Three files\n"
            'refuse_from: "2026.12"\nfiles: ["*"]\nnote: Three files.\n',
            "step.py": _STEP,
            "example/before/a.txt": "before\n",
            "example/after/a.txt": "after\n",
        },
    )
    return found


def _files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in root.rglob("*")
        if path.is_file()
    }


def _full_disk(monkeypatch: pytest.MonkeyPatch, *full: bytes) -> None:
    """Refuse every write whose new bytes are in ``full``."""
    real = engine.atomic_replace

    def replace(path: Path, data: bytes, *, mode: int) -> None:
        if data in full:
            raise OSError("disk full")
        real(path, data, mode=mode)

    monkeypatch.setattr(engine, "atomic_replace", replace)


def _stopped(facility: Path, ledgers: dict[str, Path]) -> RowOutcome:
    """The facility row of a run the step stopped, its stamp not raised."""
    report = run_upgrade(facility.parent, ledgers=ledgers)
    row = next(outcome for outcome in report.rows if outcome.row == "facility")
    assert (row.before, row.after, row.state) == (1, 1, RowState.OLDER)
    assert not (facility / FORMAT_STAMP_NAME).exists()
    assert report.applied == [] and report.moved_to == [] and not report.ok
    return row


def _not_as_before(facility: Path, *paths: str) -> str:
    named = ", ".join(f"`{path}`" for path in paths)
    return (
        f"its changes could not all be undone; not as before in `{facility}`: {named}; "
        "put these back by hand, then run `osprey upgrade` again"
    )


def test_a_step_that_fails_and_is_undone_says_so(
    facility: Path, ledgers: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _full_disk(monkeypatch, b"second: new\n")
    row = _stopped(facility, ledgers)
    assert row.sentence == (
        "facility entry `002-three-files`: applying the step fails (OSError: disk full); "
        "its changes were undone"
    )
    assert _files(facility) == _BEFORE
    assert not (facility / "made").exists()


def test_a_file_that_cannot_be_put_back_after_a_failed_step_is_named(
    facility: Path, ledgers: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _full_disk(monkeypatch, b"second: new\n", b"first: old\n")
    row = _stopped(facility, ledgers)
    assert row.sentence == (
        "facility entry `002-three-files`: applying the step fails (OSError: disk full); "
        + _not_as_before(facility, "first.yaml")
    )
    assert _files(facility) == _BEFORE | {"first.yaml": "first: new\n"}


def test_what_a_refused_stamp_leaves_changed_is_named(
    facility: Path, ledgers: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One file cannot be written back, and one created directory cannot be removed."""
    _full_disk(monkeypatch, b"second: old\n")

    def refuse(root: Path, *_args: object, **_kwargs: object) -> None:
        (root / "made" / "stray.txt").write_text("stray\n", encoding="utf-8")
        raise StampWriteError("the stamp refuses")

    monkeypatch.setattr(engine, "write_facility_stamp", refuse)
    row = _stopped(facility, ledgers)
    assert row.sentence == (
        "facility entry `002-three-files`: the stamp refuses; "
        + _not_as_before(facility, "made", "second.yaml")
    )
    assert _files(facility) == _BEFORE | {
        "second.yaml": "second: new\n",
        "made/stray.txt": "stray\n",
    }
