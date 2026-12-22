"""``osprey init`` and the format stamps.

A first init stamps the deployment row at this release's number and records
the OSPREY release CI installs, and stamps the facility row of a single
``facility/`` tree holding machine facts. ``--force`` and ``--reset`` carry the
deployment stamp across byte for byte and say when the release it records is
not the running one. ``--revalidate`` writes no stamp.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli.init_cmd import _repo_gitignore, _stamp_written_repo
from osprey.cli.main import cli
from osprey.upgrade.stamp import (
    DEPLOYMENT_STAMP,
    current_deployment_format,
    read_deployment_stamp,
)
from osprey_facility.format_stamp import (
    FORMAT_STAMP_NAME,
    current_facility_format,
    read_facility_stamp,
)
from tests.upgrade.stamp_files import write_deployment_stamp_text

pytestmark = [pytest.mark.slow]

FACILITY = repo_layout.entry("facility").path
PROFILE = repo_layout.entry("profile.yml").path


def _released(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    """Make the stamp writer and init see the released build ``version``."""
    import osprey.upgrade.stamp as stamp

    monkeypatch.setattr(stamp, "is_release", lambda: True)
    monkeypatch.setattr(stamp, "get_release_version", lambda: version)


def _unreleased(monkeypatch: pytest.MonkeyPatch) -> None:
    import osprey.upgrade.stamp as stamp

    monkeypatch.setattr(stamp, "is_release", lambda: False)


def _init(target: Path, *args: str) -> Result:
    result = CliRunner().invoke(
        cli, ["init", str(target), "--preset", "hello-world", "--no-git", *args]
    )
    assert result.exit_code == 0, result.output
    assert "Traceback" not in result.output
    return result


# --- a first init --------------------------------------------------------------------


def test_a_first_init_by_a_release_records_that_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _released(monkeypatch, "2026.12.0")
    repo = tmp_path / "repo"
    result = _init(repo)

    read = read_deployment_stamp(repo)
    assert read.number == current_deployment_format()
    assert read.release == "2026.12.0"
    assert 'osprey_release: "2026.12.0"' in (repo / DEPLOYMENT_STAMP).read_text("utf-8")
    assert "records no OSPREY release" not in result.output


def test_a_first_init_by_a_dev_build_records_none_and_says_so(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    result = _init(repo)

    read = read_deployment_stamp(repo)
    assert read.number == current_deployment_format()
    assert read.release is None
    assert f"{DEPLOYMENT_STAMP} records no OSPREY release" in result.output
    assert "is not a released version" in result.output
    assert "until a released `osprey upgrade` records one" in result.output


def test_a_first_init_stamps_the_facility_tree_it_wrote(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init(repo)

    assert read_facility_stamp(repo / FACILITY).number == current_facility_format()


# --- which facility trees are stamped ------------------------------------------------


def _profile(repo: Path, *lines: str) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / PROFILE).write_text(
        "\n".join(["extends: hello-world", "name: x", "project_name: x", *lines]) + "\n",
        encoding="utf-8",
    )


def test_a_single_tree_holding_machine_facts_is_stamped(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _profile(repo)
    (repo / FACILITY / "machine").mkdir(parents=True)
    (repo / FACILITY / "machine" / "lattice.yaml").write_text("a: 1\n", encoding="utf-8")

    _stamp_written_repo(repo, first_ever=True)

    assert read_facility_stamp(repo / FACILITY).number == current_facility_format()


def test_a_tree_holding_no_machine_facts_is_not_stamped(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _profile(repo)
    (repo / FACILITY).mkdir(parents=True)

    _stamp_written_repo(repo, first_ever=True)

    assert not (repo / FACILITY / FORMAT_STAMP_NAME).exists()
    assert read_deployment_stamp(repo).number == current_deployment_format()


def test_no_facility_tree_stamps_only_the_deployment(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _profile(repo)

    _stamp_written_repo(repo, first_ever=True)

    assert not (repo / FACILITY).exists()
    assert read_deployment_stamp(repo).number == current_deployment_format()


def test_a_content_tree_mounting_a_machine_root_is_not_stamped(tmp_path: Path) -> None:
    machine = tmp_path / "machine-repo" / "facility"
    (machine / "machine").mkdir(parents=True)
    (machine / "machine" / "lattice.yaml").write_text("a: 1\n", encoding="utf-8")
    repo = tmp_path / "repo"
    _profile(repo, "machine: ../machine-repo/facility")
    (repo / FACILITY / "machine").mkdir(parents=True)
    (repo / FACILITY / "machine" / "lattice.yaml").write_text("a: 1\n", encoding="utf-8")

    _stamp_written_repo(repo, first_ever=True)

    assert not (repo / FACILITY / FORMAT_STAMP_NAME).exists()
    assert not (machine / FORMAT_STAMP_NAME).exists()


# --- --force and --reset -------------------------------------------------------------


@pytest.fixture
def no_runtime_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    from osprey.deployment.reset import ResetOutcome

    monkeypatch.setattr(
        "osprey.deployment.reset.reset_for_reinit", lambda repo_root, **kw: ResetOutcome.COMPLETED
    )


@pytest.mark.usefixtures("no_runtime_reset")
@pytest.mark.parametrize("flag", ["--force", "--reset"])
def test_the_stamp_survives_byte_for_byte_release_included(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    repo = tmp_path / "repo"
    _init(repo)
    # An older row and a recorded release: neither is raised nor rewritten.
    stamp = write_deployment_stamp_text(
        repo, 'deployment: 1\nosprey_release: "2026.11.0"\n', header=False
    )
    before = stamp.read_bytes()
    _released(monkeypatch, "2026.11.0")

    result = _init(repo, flag)

    assert stamp.read_bytes() == before
    assert "CI keeps installing" not in result.output


@pytest.mark.usefixtures("no_runtime_reset")
@pytest.mark.parametrize("flag", ["--force", "--reset"])
def test_a_missing_stamp_stays_missing(tmp_path: Path, flag: str) -> None:
    repo = tmp_path / "repo"
    _init(repo)
    (repo / DEPLOYMENT_STAMP).unlink()

    _init(repo, flag)

    assert not (repo / DEPLOYMENT_STAMP).exists()


@pytest.mark.usefixtures("no_runtime_reset")
@pytest.mark.parametrize("flag", ["--force", "--reset"])
def test_another_recorded_release_is_named_with_the_running_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    repo = tmp_path / "repo"
    _released(monkeypatch, "2026.11.0")
    _init(repo)
    before = (repo / DEPLOYMENT_STAMP).read_bytes()
    _released(monkeypatch, "2026.12.0")

    result = _init(repo, flag)

    assert (repo / DEPLOYMENT_STAMP).read_bytes() == before
    assert "CI keeps installing 2026.11.0 until `osprey upgrade` records 2026.12.0." in " ".join(
        result.output.split()
    )


@pytest.mark.usefixtures("no_runtime_reset")
@pytest.mark.parametrize("flag", ["--force", "--reset"])
def test_a_stamp_recording_no_release_is_named_under_a_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    repo = tmp_path / "repo"
    _init(repo)
    _released(monkeypatch, "2026.12.0")

    result = _init(repo, flag)

    assert read_deployment_stamp(repo).release is None
    assert (
        f"{DEPLOYMENT_STAMP} records no OSPREY release, so CI fails until `osprey upgrade` "
        "records 2026.12.0." in " ".join(result.output.split())
    )


@pytest.mark.usefixtures("no_runtime_reset")
def test_a_dev_build_force_says_nothing_about_the_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _released(monkeypatch, "2026.11.0")
    _init(repo)
    _unreleased(monkeypatch)

    result = _init(repo, "--force")

    assert read_deployment_stamp(repo).release == "2026.11.0"
    assert "CI keeps installing" not in result.output
    assert "records no OSPREY release" not in result.output


def test_force_restamps_the_facility_tree_it_copies_again(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init(repo)
    (repo / FACILITY / FORMAT_STAMP_NAME).unlink()

    _init(repo, "--force")

    assert read_facility_stamp(repo / FACILITY).number == current_facility_format()


# --- --revalidate and git ------------------------------------------------------------


def test_revalidate_writes_no_stamp(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init(repo)
    (repo / DEPLOYMENT_STAMP).unlink()
    (repo / FACILITY / FORMAT_STAMP_NAME).unlink()

    result = CliRunner().invoke(cli, ["init", str(repo), "--revalidate"])

    assert "Traceback" not in result.output, result.output
    assert not (repo / DEPLOYMENT_STAMP).exists()
    assert not (repo / FACILITY / FORMAT_STAMP_NAME).exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_gitignore_template_does_not_ignore_the_deployment_stamp(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".gitignore").write_text(_repo_gitignore(), encoding="utf-8")

    ignored = subprocess.run(
        ["git", "-C", str(repo), "check-ignore", "-q", "--no-index", DEPLOYMENT_STAMP],
        check=False,
    )

    assert ignored.returncode == 1  # 1: not ignored
