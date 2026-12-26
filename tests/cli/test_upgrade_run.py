"""A bare ``osprey upgrade`` on fixture repositories and entry ledgers.

Both rows' entry directories are pointed at empty fixture ledgers, in every
module that reads them, so each test states exactly the entries it runs.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from osprey.cli.main import cli
from osprey.upgrade.stamp import DEPLOYMENT_STAMP, read_deployment_stamp, write_deployment_stamp
from osprey_facility.format_stamp import read_facility_stamp, write_facility_stamp
from tests.upgrade.stamp_files import write_deployment_stamp_text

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

_NO_WORK = "def plan(_root):\n    return {}\n"


def _entry(
    directory: Path, row: str, number: int, kind: str, slug: str, code: str | None = None
) -> None:
    """One valid entry folder of ``row`` at ``number``, running ``code``."""
    folder = directory / f"{number:03d}-{slug}"
    folder.mkdir(parents=True)
    lines = [f"row: {row}", f"format: {number}", f"kind: {kind}", 'refuse_from: "2026.12"']
    if kind != "notice":
        lines.append('files: ["*"]')
    if kind != "guided":
        lines.append(f"title: Title of {slug}")
    lines.append(f"note: Note of {slug}.")
    (folder / "entry.yml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if kind == "automatic":
        (folder / "step.py").write_text(code or _NO_WORK, encoding="utf-8")
    if kind == "guided":
        (folder / "guide.md").write_text(f"# Guide of {slug}\n", encoding="utf-8")
        (folder / "check.py").write_text(code or _HAND, encoding="utf-8")
    if kind != "notice":
        for side in ("before", "after"):
            (folder / "example" / side).mkdir(parents=True)
            (folder / "example" / side / "a.txt").write_text(f"{side}\n")


@pytest.fixture(autouse=True)
def ledgers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Empty entry directories for both rows, seen by discovery and the engine alike."""
    import osprey.upgrade.stamp as deployment_stamp
    import osprey_facility.format_stamp as facility_stamp

    found = {
        "deployment": tmp_path / "ledgers" / "deployment",
        "facility": tmp_path / "ledgers" / "facility",
    }
    for directory in found.values():
        directory.mkdir(parents=True)
    monkeypatch.setattr(deployment_stamp, "DEPLOYMENT_ENTRIES", found["deployment"])
    monkeypatch.setattr(facility_stamp, "FACILITY_ENTRIES", found["facility"])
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


def _released(monkeypatch: pytest.MonkeyPatch, version: str = "2026.12.0") -> None:
    import osprey.upgrade.stamp as stamp

    monkeypatch.setattr(stamp, "is_release", lambda: True)
    monkeypatch.setattr(stamp, "get_release_version", lambda: version)


def _upgrade(*args: str, cwd: Path | None = None) -> Result:
    runner = CliRunner()
    previous = Path.cwd()
    if cwd is not None:
        os.chdir(cwd)
    try:
        result = runner.invoke(cli, ["upgrade", *args])
    finally:
        os.chdir(previous)
    assert not isinstance(result.exception, Exception) or isinstance(
        result.exception, SystemExit
    ), result.output
    assert "Traceback" not in result.output
    return result


# --- what the run did --------------------------------------------------------------------


def test_an_automatic_step_is_listed_with_its_files_and_the_row_raised(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)
    result = _upgrade("--repo", str(repo))
    assert result.exit_code == 0, result.output
    assert "Applied automatically:" in result.output
    assert "002-rename (facility)" in result.output
    assert "identity.yaml" in result.output
    assert "facility: format 1 → 2 (current)" in result.output
    assert (repo / "facility" / "identity.yaml").read_text() == "name: DEMO\n"
    assert read_facility_stamp(repo / "facility").number == 2


def test_raising_a_facility_row_prints_the_lock_step_note(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)
    result = _upgrade("--repo", str(repo))
    assert (
        "Deployments mounting this facility tree need an OSPREY release "
        "that reads facility format 2." in result.output
    )


def test_a_run_that_raises_no_facility_row_prints_no_lock_step_note(repo: Path) -> None:
    write_facility_stamp(repo / "facility", 1, current=1)
    write_deployment_stamp(repo, 1, current=1)
    result = _upgrade("--repo", str(repo))
    assert result.exit_code == 0, result.output
    assert "Deployments mounting" not in result.output


def test_a_guided_step_is_left_with_its_guide_and_what_is_left(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    _entry(ledgers["deployment"], "deployment", 2, "guided", "by-hand")
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)
    result = _upgrade("--repo", str(repo))
    assert result.exit_code == 1
    assert "Left for you:" in result.output
    assert "002-by-hand (deployment)" in result.output
    assert "# Guide of by-hand" in result.output
    assert "create done.txt" in result.output
    assert "Not reached:" in result.output
    assert "002-rename (facility, automatic)" in result.output
    assert "Deployments mounting" not in result.output
    assert "CI installs" not in result.output and "records no OSPREY release" not in result.output


def test_a_notice_is_printed_with_its_note(repo: Path, ledgers: dict[str, Path]) -> None:
    _entry(ledgers["deployment"], "deployment", 2, "notice", "flags-ignored")
    result = _upgrade("--repo", str(repo))
    assert result.exit_code == 0, result.output
    assert "Notices:" in result.output
    assert "002-flags-ignored (deployment): Note of flags-ignored." in result.output
    assert "deployment: format 1 → 2 (current)" in result.output


def test_a_finished_guided_step_lets_the_run_pass(repo: Path, ledgers: dict[str, Path]) -> None:
    _entry(ledgers["deployment"], "deployment", 2, "guided", "by-hand")
    (repo / "done.txt").write_text("")
    result = _upgrade("--repo", str(repo))
    assert result.exit_code == 0, result.output
    assert read_deployment_stamp(repo).number == 2


# --- the release CI installs -------------------------------------------------------------


def test_a_dev_build_says_ci_fails_until_a_release_is_recorded(repo: Path) -> None:
    result = _upgrade("--repo", str(repo))
    assert result.exit_code == 0, result.output
    assert f"{DEPLOYMENT_STAMP} records no OSPREY release:" in result.output
    assert "CI fails until a released `osprey upgrade` records one." in result.output


def test_a_dev_build_keeps_the_recorded_release_and_says_so(repo: Path) -> None:
    write_deployment_stamp_text(repo, 'deployment: 1\nosprey_release: "2026.11.0"\n')
    result = _upgrade("--repo", str(repo))
    assert result.exit_code == 0, result.output
    assert "osprey-framework==2026.11.0" in result.output
    assert "CI keeps installing it" in result.output
    assert read_deployment_stamp(repo).release == "2026.11.0"


def test_a_released_build_names_what_ci_installs_and_the_change(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _released(monkeypatch, "2026.12.0")
    write_deployment_stamp_text(repo, 'deployment: 1\nosprey_release: "2026.11.0"\n')
    result = _upgrade("--repo", str(repo))
    assert result.exit_code == 0, result.output
    assert "CI installs osprey-framework==2026.12.0 (was 2026.11.0)" in result.output
    assert read_deployment_stamp(repo).release == "2026.12.0"


def test_an_unmoved_release_is_named_without_a_change(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _released(monkeypatch, "2026.12.0")
    write_deployment_stamp_text(repo, 'deployment: 1\nosprey_release: "2026.12.0"\n')
    result = _upgrade("--repo", str(repo))
    assert result.exit_code == 0, result.output
    assert "CI installs osprey-framework==2026.12.0" in result.output
    assert "(was" not in result.output


# --- where the trees lie -----------------------------------------------------------------


def test_a_foreign_tree_gets_the_command_to_run_there(
    tmp_path: Path, ledgers: dict[str, Path]
) -> None:
    repo = _repo(tmp_path / "deploy", "name: demo\nmachine: ../machine\n", facts=False)
    machine = tmp_path / "machine"
    machine.mkdir()
    (machine / "identity.yaml").write_text("code: M\n")
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)
    result = _upgrade("--repo", str(repo))
    assert result.exit_code == 1
    assert "002-rename (automatic): Note of rename." in result.output
    assert f"run `cd {machine.resolve()} && osprey upgrade`" in result.output
    assert (machine / "identity.yaml").read_text() == "code: M\n"


def test_a_profile_less_machine_repository_is_upgraded_with_the_lock_step_note(
    tmp_path: Path, ledgers: dict[str, Path]
) -> None:
    machine = tmp_path / "machine"
    machine.mkdir()
    (machine / "identity.yaml").write_text("code: M\n")
    write_facility_stamp(machine, 1, current=1)
    _entry(ledgers["facility"], "facility", 2, "automatic", "rename", _RENAME)
    result = _upgrade(cwd=machine)
    assert result.exit_code == 0, result.output
    assert "facility: format 1 → 2 (current)" in result.output
    assert "deployment:" not in result.output
    assert "that reads facility format 2." in result.output
    assert "CI installs" not in result.output and DEPLOYMENT_STAMP not in result.output


# --- refusals ----------------------------------------------------------------------------


def test_json_without_check_is_a_usage_error(repo: Path) -> None:
    result = _upgrade("--json", "--repo", str(repo))
    assert result.exit_code == 2
    assert "--check" in result.output
    assert not (repo / DEPLOYMENT_STAMP).exists()


def test_outside_a_repo_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "nowhere"
    outside.mkdir()
    result = _upgrade(cwd=outside)
    assert result.exit_code == 1
    assert "No OSPREY deployment repo found" in result.output


# --- the import fence --------------------------------------------------------------------

#: Modules a bare run must not load: the build pipeline and the facility validator.
FENCED = (
    "osprey.cli.build_cmd",
    "osprey.cli.build_profile",
    "osprey.cli.profile_conventions",
    "osprey.cli.templates",
    "osprey.cli.init_revalidate",
    "osprey.facility.views",
    "osprey_facility.build",
    "osprey_facility.validate",
    "osprey_facility.render",
)


def test_the_run_imports_no_build_pipeline_module(repo: Path) -> None:
    script = textwrap.dedent(
        f"""
        import sys
        from click.testing import CliRunner
        from osprey.cli.main import cli
        result = CliRunner().invoke(cli, ["upgrade", "--repo", {str(repo)!r}])
        assert result.exception is None or isinstance(result.exception, SystemExit), result.output
        fenced = {FENCED!r}
        print("\\n".join(sorted(m for m in sys.modules if m.startswith(fenced))))
        """
    )
    loaded = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout.split()
    assert loaded == []


def test_the_engine_is_imported_only_when_the_command_runs() -> None:
    script = "import sys, osprey.cli.upgrade_cmd\nprint('osprey.upgrade.engine' in sys.modules)\n"
    loaded = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert loaded == "False"
