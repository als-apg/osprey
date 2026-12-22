"""``run_upgrade`` on fixture repositories with synthetic ledgers.

Every ledger here is built in the test's own directory and handed to the
engine through ``ledgers=``, so each entry's code is the test's own. Byte
comparisons walk the whole tree, directories included.
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

import osprey.upgrade.stamp as stamp
from osprey.upgrade import engine
from osprey.upgrade.engine import UpgradeReport, run_upgrade
from osprey.upgrade.stamp import DEPLOYMENT_STAMP, RowState, read_deployment_stamp
from osprey_facility.format_stamp import (
    FORMAT_STAMP_NAME,
    StampWriteError,
    read_facility_stamp,
    write_facility_stamp,
)
from tests.fixtures.machine_repository import git_init
from tests.upgrade.stamp_files import write_deployment_stamp_text, write_facility_stamp_text

# --- fixtures ----------------------------------------------------------------------------

_NO_WORK = "def plan(_root):\n    return {}\n"
_DONE = "def remaining(_root):\n    return []\n"


def _entry(
    directory: Path, row: str, number: int, kind: str, slug: str, code: str | None = None
) -> Path:
    """One valid entry folder of ``row`` at ``number``, running ``code``."""
    folder = directory / f"{number:03d}-{slug}"
    folder.mkdir(parents=True)
    lines = [f"row: {row}", f"format: {number}", f"kind: {kind}", 'refuse_from: "2026.12"']
    if kind != "notice":
        lines.append('files: ["*"]')
    lines.append(f"note: Note of {slug}.")
    (folder / "entry.yml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if kind == "automatic":
        (folder / "step.py").write_text(textwrap.dedent(code or _NO_WORK), encoding="utf-8")
    if kind == "guided":
        (folder / "guide.md").write_text(f"Guide of {slug}.\n", encoding="utf-8")
        (folder / "check.py").write_text(textwrap.dedent(code or _DONE), encoding="utf-8")
    if kind != "notice":
        for side in ("before", "after"):
            (folder / "example" / side).mkdir(parents=True)
            (folder / "example" / side / "a.txt").write_text(f"{side}\n")
    return folder


@pytest.fixture
def ledgers(tmp_path: Path) -> dict[str, Path]:
    """Empty ledger directories for both rows; each test adds its entries."""
    found = {
        "deployment": tmp_path / "ledgers" / "deployment",
        "facility": tmp_path / "ledgers" / "facility",
    }
    for directory in found.values():
        directory.mkdir(parents=True)
    return found


def _repo(root: Path, profile: str = "name: demo\n", *, facts: bool = True) -> Path:
    root.mkdir(parents=True)
    (root / "profile.yml").write_text(profile, encoding="utf-8")
    if facts:
        (root / "facility").mkdir()
        (root / "facility" / "identity.yaml").write_text("code: DEMO\n", encoding="utf-8")
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return _repo(tmp_path / "repo")


def _snapshot(root: Path) -> dict[str, tuple[bytes | None, int]]:
    """Every directory, file and link under ``root``, with bytes and mode."""
    found: dict[str, tuple[bytes | None, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        for name in dirnames:
            path = here / name
            link = os.readlink(path).encode() if path.is_symlink() else None
            found[path.relative_to(root).as_posix() + "/"] = (link, path.lstat().st_mode)
        for name in filenames:
            path = here / name
            data = os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
            found[path.relative_to(root).as_posix()] = (data, path.lstat().st_mode)
    return found


def _row(report: UpgradeReport, name: str):
    found = [outcome for outcome in report.rows if outcome.row == name]
    assert len(found) == 1, report.rows
    return found[0]


def _released(monkeypatch: pytest.MonkeyPatch, version: str = "2026.12.0") -> None:
    monkeypatch.setattr(stamp, "is_release", lambda: True)
    monkeypatch.setattr(stamp, "get_release_version", lambda: version)


_RENAME = """\
def plan(root):
    path = root / "identity.yaml"
    text = path.read_text()
    if "code:" not in text:
        return {}
    return {"identity.yaml": text.replace("code:", "name:").encode()}
"""

_HAND = """\
def remaining(root):
    return [] if (root / "done.txt").exists() else ["create done.txt"]
"""


# --- walking the rows --------------------------------------------------------------------


def test_an_automatic_step_is_applied_and_the_stamp_raised(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)
    report = run_upgrade(repo, ledgers=ledgers)
    assert report.ok
    assert [tuple(item) for item in report.applied] == [
        ("facility", 2, "rename", ["identity.yaml"])
    ]
    assert (repo / "facility" / "identity.yaml").read_text() == "name: DEMO\n"
    assert read_facility_stamp(repo / "facility").number == 2
    assert _row(report, "facility")[1:4] == (1, 2, RowState.CURRENT)


def test_a_rewritten_file_keeps_its_mode_and_a_new_file_gets_0644(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    script = repo / "facility" / "run.sh"
    script.write_text("old\n")
    script.chmod(0o750)
    _entry(
        ledgers["facility"],
        "facility",
        2,
        "automatic",
        "edit",
        """\
        def plan(root):
            if (root / "made" / "new.txt").exists():
                return {}
            return {"run.sh": b"new\\n", "made/new.txt": b"x\\n"}
        """,
    )
    report = run_upgrade(repo, ledgers=ledgers)
    assert report.ok, report.rows
    assert script.read_bytes() == b"new\n"
    assert script.stat().st_mode & 0o7777 == 0o750
    assert (repo / "facility" / "made" / "new.txt").stat().st_mode & 0o7777 == 0o644
    assert report.applied[0].files == ["made/new.txt", "run.sh"]


def test_a_no_work_older_stamp_is_raised_without_touching_other_files(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    _entry(ledgers["deployment"], "deployment", 2, "automatic", "nothing")
    _entry(ledgers["facility"], "facility", 2, "guided", "done")
    before = _snapshot(repo)
    report = run_upgrade(repo, ledgers=ledgers)
    after = _snapshot(repo)
    assert report.ok and report.applied == [] and report.left == []
    changed = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
    assert changed == {".osprey/", DEPLOYMENT_STAMP, f"facility/{FORMAT_STAMP_NAME}"}
    assert read_deployment_stamp(repo).number == 2
    assert read_facility_stamp(repo / "facility").number == 2


def test_a_notice_is_listed_and_raised_past(repo: Path, ledgers: dict[str, Path]) -> None:
    _entry(ledgers["facility"], "facility", 2, "notice", "heads-up")
    _entry(ledgers["facility"], "facility", 3, "automatic", "rename", _RENAME)
    report = run_upgrade(repo, ledgers=ledgers)
    assert [tuple(n) for n in report.notices] == [("facility", 2, "heads-up", "Note of heads-up.")]
    assert report.applied[0].format == 3
    assert read_facility_stamp(repo / "facility").number == 3
    assert report.ok


def test_steps_run_in_format_order_each_on_the_tree_the_one_before_left(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)
    _entry(
        ledgers["facility"],
        "facility",
        3,
        "automatic",
        "follow",
        """\
        def plan(root):
            text = (root / "identity.yaml").read_text()
            if "name:" not in text or "!" in text:
                return {}
            return {"identity.yaml": text.replace("DEMO", "DEMO!").encode()}
        """,
    )
    report = run_upgrade(repo, ledgers=ledgers)
    assert [item.format for item in report.applied] == [2, 3]
    assert (repo / "facility" / "identity.yaml").read_text() == "name: DEMO!\n"


def test_a_guided_entry_with_work_stops_the_run_and_a_rerun_after_the_hand_fix_continues(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    _entry(ledgers["deployment"], "deployment", 2, "guided", "by-hand", _HAND)
    _entry(ledgers["deployment"], "deployment", 3, "automatic", "later")
    _entry(ledgers["facility"], "facility", 2, "notice", "heads-up")
    before = _snapshot(repo)
    stopped = run_upgrade(repo, ledgers=ledgers)
    assert _snapshot(repo) == before
    assert not stopped.ok
    assert stopped.release is None
    assert [tuple(item) for item in stopped.left] == [
        ("deployment", 2, "by-hand", "Guide of by-hand.\n", ["create done.txt"])
    ]
    assert [tuple(item) for item in stopped.not_reached] == [
        ("deployment", 3, "later", "automatic"),
        ("facility", 2, "heads-up", "notice"),
    ]
    assert _row(stopped, "deployment")[1:4] == (1, 1, RowState.OLDER)
    assert _row(stopped, "facility").sentence == engine._NOT_REACHED

    (repo / "done.txt").write_text("done\n")
    report = run_upgrade(repo, ledgers=ledgers)
    assert report.ok
    assert report.left == [] and report.not_reached == []
    assert [n.slug for n in report.notices] == ["heads-up"]
    assert read_deployment_stamp(repo).number == 3
    assert read_facility_stamp(repo / "facility").number == 2


def test_a_facility_row_that_cannot_be_located_reads_not_reached(
    tmp_path: Path, ledgers: dict[str, Path]
) -> None:
    repo = _repo(tmp_path / "repo", facts=False)
    _entry(ledgers["deployment"], "deployment", 2, "guided", "by-hand", _HAND)
    _entry(ledgers["facility"], "facility", 2, "notice", "heads-up")
    report = run_upgrade(repo, ledgers=ledgers)
    facility = _row(report, "facility")
    assert facility.sentence == engine._NOT_REACHED
    assert facility.before is None


def test_a_rerun_on_a_current_repo_applies_nothing_and_changes_no_file(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    _entry(ledgers["deployment"], "deployment", 2, "automatic", "nothing")
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)
    _entry(ledgers["facility"], "facility", 3, "notice", "heads-up")
    assert run_upgrade(repo, ledgers=ledgers).ok
    before = _snapshot(repo)
    report = run_upgrade(repo, ledgers=ledgers)
    assert _snapshot(repo) == before
    assert report.ok
    assert report.applied == report.left == report.notices == report.not_reached == []
    assert [(o.row, o.before, o.after) for o in report.rows] == [
        ("deployment", 2, 2),
        ("facility", 3, 3),
    ]


# --- automatic steps that fail -----------------------------------------------------------


def _escaping_key(kind: str, facility: Path, outside: Path) -> str:
    if kind == "absolute":
        return str(outside / "x.txt")
    if kind == "dotdot":
        return "../x.txt"
    if kind == "symlink":
        (facility / "link").symlink_to(outside, target_is_directory=True)
        return "link/x.txt"
    git_init(facility / "nested")
    (facility / "nested" / "keep.txt").write_text("keep\n")
    return "nested/keep.txt"


@pytest.mark.parametrize("kind", ["absolute", "dotdot", "symlink", "nested-git"])
def test_a_plan_key_escaping_the_root_or_into_a_nested_repository_writes_nothing(
    tmp_path: Path, repo: Path, ledgers: dict[str, Path], kind: str
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    key = _escaping_key(kind, repo / "facility", outside)
    _entry(
        ledgers["facility"],
        "facility",
        2,
        "automatic",
        "escape",
        f"def plan(_root):\n    return {{'identity.yaml': b'changed', {key!r}: b'x'}}\n",
    )
    before, outside_before = _snapshot(repo / "facility"), _snapshot(outside)
    report = run_upgrade(repo, ledgers=ledgers)
    assert _snapshot(repo / "facility") == before
    assert _snapshot(outside) == outside_before
    facility = _row(report, "facility")
    assert facility.state is RowState.OLDER and facility.after == 1
    assert "nothing was written" in facility.sentence
    assert key in facility.sentence
    assert report.applied == [] and not report.ok


def test_a_step_failing_mid_apply_restores_every_file_byte_for_byte(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    facility = repo / "facility"
    (facility / "keep.txt").write_text("keep\n")
    (facility / "keep.txt").chmod(0o600)
    (facility / "gone.txt").write_text("gone\n")
    (facility / "blocker").write_text("a file, not a directory\n")
    _entry(
        ledgers["facility"],
        "facility",
        2,
        "automatic",
        "breaks",
        """\
        def plan(_root):
            return {
                "keep.txt": b"rewritten",
                "new/deep/made.txt": b"made",
                "gone.txt": None,
                "blocker/child.txt": b"cannot be written",
            }
        """,
    )
    _entry(ledgers["facility"], "facility", 3, "notice", "after")
    before = _snapshot(repo / "facility")
    report = run_upgrade(repo, ledgers=ledgers)
    assert _snapshot(repo / "facility") == before
    facility_row = _row(report, "facility")
    assert "facility entry `002-breaks`" in facility_row.sentence
    assert "undone" in facility_row.sentence
    assert [n.slug for n in report.not_reached] == ["after"]
    assert report.applied == []


def test_a_failing_stamp_raise_restores_the_step(
    repo: Path, ledgers: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise StampWriteError("the stamp refuses")

    monkeypatch.setattr(engine, "write_facility_stamp", refuse)
    before = _snapshot(repo / "facility")
    report = run_upgrade(repo, ledgers=ledgers)
    assert _snapshot(repo / "facility") == before
    assert "the stamp refuses" in _row(report, "facility").sentence
    assert report.applied == [] and not report.ok


def test_a_plan_that_raises_changes_nothing(repo: Path, ledgers: dict[str, Path]) -> None:
    _entry(
        ledgers["facility"],
        "facility",
        2,
        "automatic",
        "boom",
        "def plan(_root):\n    raise RuntimeError('kaput')\n",
    )
    before = _snapshot(repo / "facility")
    report = run_upgrade(repo, ledgers=ledgers)
    assert _snapshot(repo / "facility") == before
    assert "RuntimeError: kaput" in _row(report, "facility").sentence
    assert not report.ok


# --- rows that stop before any entry -----------------------------------------------------


def test_a_newer_unreadable_or_unknown_row_stamp_stops_its_row(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)
    facility = repo / "facility"
    cases = {
        "facility: 9\n": (RowState.NEWER, "install a newer osprey-facility"),
        "facility: [\n": (RowState.UNREADABLE, str(facility / FORMAT_STAMP_NAME)),
        "facility: 1\nfuture: 1\n": (
            RowState.UNKNOWN_ROW,
            f"the stamp at facility/{FORMAT_STAMP_NAME} holds a `future` row this release "
            "does not know; install a newer osprey-facility",
        ),
    }
    for body, (state, sentence) in cases.items():
        write_facility_stamp_text(facility, body)
        before = _snapshot(repo / "facility")
        report = run_upgrade(repo, ledgers=ledgers)
        assert _snapshot(repo / "facility") == before
        row = _row(report, "facility")
        assert row.state is state, body
        assert sentence in row.sentence, body
        assert report.applied == [] and not report.ok


def test_an_unloadable_ledger_stops_its_row_with_reinstall(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    (ledgers["facility"] / "stray.txt").write_text("not an entry\n")
    report = run_upgrade(repo, ledgers=ledgers)
    row = _row(report, "facility")
    assert row.state is RowState.UNREADABLE
    assert row.sentence.startswith("reinstall osprey-facility: ")
    assert not report.ok


def test_a_deployment_row_stopped_by_a_newer_stamp_records_no_release_and_reaches_nothing(
    repo: Path, ledgers: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _released(monkeypatch)
    _entry(ledgers["facility"], "facility", 2, "notice", "heads-up")
    write_deployment_stamp_text(repo, 'deployment: 5\nosprey_release: "2026.11.0"\n')
    before = _snapshot(repo)
    report = run_upgrade(repo, ledgers=ledgers)
    assert _snapshot(repo) == before
    assert report.release is None
    assert "install a newer osprey-framework" in _row(report, "deployment").sentence
    assert [n.slug for n in report.not_reached] == ["heads-up"]


def test_unknown_key_exit_status_matches_check(
    repo: Path, ledgers: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import osprey_facility.format_stamp as facility_stamp
    from osprey.cli.upgrade_cmd import check_document

    monkeypatch.setattr(stamp, "DEPLOYMENT_ENTRIES", ledgers["deployment"])
    monkeypatch.setattr(facility_stamp, "FACILITY_ENTRIES", ledgers["facility"])
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)

    clean = run_upgrade(repo, ledgers=ledgers)
    assert clean.ok is check_document(repo)["ok"] is True

    write_deployment_stamp_text(repo, "deployment: 1\nfuture: 1\n")
    report = run_upgrade(repo, ledgers=ledgers)
    assert report.ok is check_document(repo)["ok"] is False
    assert _row(report, "deployment").state is RowState.UNKNOWN_ROW
    assert "install a newer osprey-framework" in _row(report, "deployment").sentence


# --- the recorded release ----------------------------------------------------------------


def test_the_release_is_recorded_on_a_run_that_ends_the_deployment_row_current(
    repo: Path, ledgers: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _released(monkeypatch)
    _entry(ledgers["deployment"], "deployment", 2, "automatic", "nothing")
    report = run_upgrade(repo, ledgers=ledgers)
    assert report.release is not None
    assert (report.release.before, report.release.after) == (None, "2026.12.0")
    read = read_deployment_stamp(repo)
    assert (read.number, read.release) == (2, "2026.12.0")


def test_a_no_op_run_records_the_release_and_a_second_one_writes_no_bytes(
    repo: Path, ledgers: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _entry(ledgers["deployment"], "deployment", 2, "automatic", "nothing")
    assert run_upgrade(repo, ledgers=ledgers).ok  # an unreleased build records none
    _released(monkeypatch)
    before = _snapshot(repo)
    report = run_upgrade(repo, ledgers=ledgers)
    after = _snapshot(repo)
    assert report.applied == [] and report.release is not None
    assert (report.release.before, report.release.after) == (None, "2026.12.0")
    assert {k for k in after if before.get(k) != after[k]} == {DEPLOYMENT_STAMP}
    stamp_file = repo / DEPLOYMENT_STAMP
    mtime = stamp_file.stat().st_mtime_ns
    again = run_upgrade(repo, ledgers=ledgers)
    assert _snapshot(repo) == after
    assert stamp_file.stat().st_mtime_ns == mtime
    assert (again.release.before, again.release.after) == ("2026.12.0", "2026.12.0")


def test_an_unreleased_build_records_nothing_and_says_why(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    write_deployment_stamp_text(repo, 'deployment: 1\nosprey_release: "2026.11.0"\n')
    report = run_upgrade(repo, ledgers=ledgers)
    assert report.release is not None
    assert report.release.after == "2026.11.0"
    assert "is not a released build" in report.release.unreleased_reason


def test_a_rollback_release_lowers_the_recorded_release_and_the_report_names_it(
    repo: Path, ledgers: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _released(monkeypatch, "2026.12.0")
    write_deployment_stamp_text(repo, 'deployment: 1\nosprey_release: "2027.1.0"\n')
    report = run_upgrade(repo, ledgers=ledgers)
    assert (report.release.before, report.release.after) == ("2027.1.0", "2026.12.0")
    assert read_deployment_stamp(repo).release == "2026.12.0"


def test_no_release_is_recorded_when_the_deployment_row_stops(
    repo: Path, ledgers: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _released(monkeypatch)
    _entry(ledgers["deployment"], "deployment", 2, "guided", "by-hand", _HAND)
    report = run_upgrade(repo, ledgers=ledgers)
    assert report.release is None
    assert not (repo / DEPLOYMENT_STAMP).exists()


# --- where the trees lie -----------------------------------------------------------------


def test_a_foreign_root_is_never_written_and_gets_its_command(
    tmp_path: Path, ledgers: dict[str, Path]
) -> None:
    repo = _repo(tmp_path / "deploy", "name: demo\nmachine: ../machine\n", facts=False)
    machine = tmp_path / "machine"
    machine.mkdir()
    (machine / "identity.yaml").write_text("code: M\n")
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)
    before = _snapshot(machine)
    report = run_upgrade(repo, ledgers=ledgers)
    assert _snapshot(machine) == before
    assert len(report.foreign) == 1
    foreign = report.foreign[0]
    assert foreign.root.resolve() == machine.resolve()
    assert foreign.command == f"cd {machine.resolve()} && osprey upgrade"
    assert [(p.entry.slug, p.has_work) for p in foreign.pending] == [("rename", True)]
    assert report.applied == [] and not report.ok
    assert foreign.command in _row(report, "facility").sentence

    there = run_upgrade(machine, ledgers=ledgers)
    assert there.ok and there.foreign == [] and there.release is None
    assert [r.row for r in there.rows] == ["facility"]
    assert (machine / "identity.yaml").read_text() == "name: M\n"


def test_a_missing_mounted_tree_is_reported_and_never_created(
    tmp_path: Path, ledgers: dict[str, Path]
) -> None:
    repo = _repo(tmp_path / "deploy", "name: demo\nmachine: ../absent\n", facts=False)
    report = run_upgrade(repo, ledgers=ledgers)
    row = _row(report, "facility")
    assert row.state is RowState.TREE_MISSING and row.sentence
    assert not (tmp_path / "absent").exists()
    assert not report.ok


def test_a_tree_older_only_because_it_moved_writes_no_stamp_and_says_so_twice(
    tmp_path: Path, ledgers: dict[str, Path]
) -> None:
    repo = _repo(tmp_path / "repo", facts=False)
    old = repo / "data" / "facility"
    old.mkdir(parents=True)
    (old / "identity.yaml").write_text("code: DEMO\n")
    before = _snapshot(repo)
    first = run_upgrade(repo, ledgers=ledgers)
    after_first = _snapshot(repo)
    assert {k for k in after_first if before.get(k) != after_first[k]} <= {
        ".osprey/",
        DEPLOYMENT_STAMP,
    }
    assert not (old / FORMAT_STAMP_NAME).exists()
    assert len(first.left) == 1
    left = first.left[0]
    assert left.row == "facility" and "data/facility/" in left.guide_text and left.remaining
    assert not first.ok
    second = run_upgrade(repo, ledgers=ledgers)
    assert _snapshot(repo) == after_first
    assert second.left == first.left and second.rows == first.rows


def test_a_profile_less_machine_repository_runs_its_facility_row_only(
    tmp_path: Path, ledgers: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _released(monkeypatch)
    machine = tmp_path / "machine"
    machine.mkdir()
    (machine / "identity.yaml").write_text("code: M\n")
    write_facility_stamp(machine, 1, current=1)
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)
    report = run_upgrade(machine, ledgers=ledgers)
    assert [r.row for r in report.rows] == ["facility"]
    assert report.release is None and report.ok
    assert read_facility_stamp(machine).number == 2
