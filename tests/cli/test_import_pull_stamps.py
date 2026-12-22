"""The facility imports and ``scaffold pull`` stamp a tree they give its first machine facts.

Before writing, the command locates the facility row in the deployment it
already resolved, never by discovery from the working directory, and refuses
a stamp it cannot read before any byte is written. After a successful write,
a tree that held no machine facts before and holds some now is stamped at the
format this release writes. The stamp goes where the row lives: a single
``facility/`` tree, or a mounted machine root inside the repository. A
``foreign`` root (a submodule, a sibling) is never stamped, while the import
still writes its facts there.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli.main import cli
from osprey_facility.format_stamp import (
    FORMAT_STAMP_NAME,
    current_facility_format,
    read_facility_stamp,
)
from osprey_facility.roots import DEPLOYMENT_CONTENT_DIRS
from tests._builds import init_machineless, init_project
from tests.fixtures.machine_repository import git_init
from tests.upgrade.stamp_files import write_facility_stamp_text

pytestmark = [pytest.mark.slow]

#: The deployment's facility content root, relative to the repo.
FACILITY = repo_layout.entry("facility").path

#: The listing every import here writes.
LISTING = "address,device\nSR:BPM1:X,BPM1\n"

#: A stamp body the reader cannot read.
UNREADABLE = "facility: [not, a, number]\n"


@pytest.fixture(scope="module")
def machineless(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A demo repo whose ``facility/`` holds no machine fact."""
    return init_machineless(tmp_path_factory.mktemp("machineless"), "demo")


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A demo repo whose ``facility/`` holds the bundled machine."""
    return init_project(tmp_path_factory.mktemp("demo"), "demo", "demo")


def _copy(source: Path, tmp_path: Path) -> Path:
    repo = tmp_path / "work" / source.name
    shutil.copytree(source, repo, symlinks=True)
    return repo


def _listing(tmp_path: Path) -> Path:
    listing = tmp_path / "channels.csv"
    listing.write_text(LISTING, encoding="utf-8")
    return listing


def _import_list(listing: Path, *repo: Path) -> Result:
    args = ["facility", "import", "list", str(listing)]
    if repo:
        args += ["--repo", str(repo[0])]
    return CliRunner().invoke(cli, args)


def _pull(repo: Path, spec: str, *extra: str) -> Result:
    return CliRunner().invoke(cli, ["scaffold", "pull", spec, *extra, "--repo", str(repo)])


def _ok(result: Result) -> None:
    assert result.exit_code == 0, result.output
    assert "Traceback" not in result.output


def _snapshot(root: Path) -> dict[str, bytes | None]:
    return {
        path.relative_to(root).as_posix(): (None if path.is_dir() else path.read_bytes())
        for path in sorted(root.rglob("*"))
    }


def _mount(repo: Path, machine: Path) -> None:
    """Move the machine facts of ``repo``'s ``facility/`` into ``machine`` and mount it there.

    The stamp init wrote moves out of the way: the tests ask whether the
    command writes one.
    """
    facility = repo / FACILITY
    machine.mkdir(parents=True)
    for entry in sorted(facility.iterdir()):
        if entry.name not in DEPLOYMENT_CONTENT_DIRS:
            shutil.move(str(entry), machine / entry.name)
    (machine / FORMAT_STAMP_NAME).unlink(missing_ok=True)
    assert (machine / "identity.yaml").is_file()
    profile = repo / "profile.yml"
    data = yaml.safe_load(profile.read_text(encoding="utf-8"))
    data["machine"] = machine.relative_to(repo).as_posix()
    profile.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_an_import_into_a_single_tree_without_facts_stamps_it_current(
    machineless: Path, tmp_path: Path
) -> None:
    repo = _copy(machineless, tmp_path)
    facility = repo / FACILITY
    assert read_facility_stamp(facility).present is False

    _ok(_import_list(_listing(tmp_path), repo))

    assert read_facility_stamp(facility).number == current_facility_format()


def test_an_import_into_a_single_tree_that_held_facts_writes_no_new_stamp(
    demo: Path, tmp_path: Path
) -> None:
    repo = _copy(demo, tmp_path)
    stamp = repo / FACILITY / FORMAT_STAMP_NAME
    stamp.unlink(missing_ok=True)

    _ok(_import_list(_listing(tmp_path), repo))

    assert not stamp.exists()


@pytest.mark.parametrize("facts", [True, False], ids=["with-facts", "without-facts"])
def test_an_unreadable_stamp_is_refused_before_anything_is_written(
    demo: Path, machineless: Path, tmp_path: Path, facts: bool
) -> None:
    repo = _copy(demo if facts else machineless, tmp_path)
    write_facility_stamp_text(repo / FACILITY, UNREADABLE)
    before = _snapshot(repo)

    result = _import_list(_listing(tmp_path), repo)

    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output
    assert FORMAT_STAMP_NAME in result.output
    assert _snapshot(repo) == before


def test_a_mounted_in_repo_root_that_held_facts_is_not_restamped(
    demo: Path, tmp_path: Path
) -> None:
    repo = _copy(demo, tmp_path)
    machine = repo / "machine"
    _mount(repo, machine)

    _ok(_import_list(_listing(tmp_path), repo))

    assert (machine / "imported" / "list").is_dir()
    assert not (machine / FORMAT_STAMP_NAME).exists()
    assert not (repo / FACILITY / FORMAT_STAMP_NAME).exists()


@pytest.mark.parametrize("from_inside", [False, True], ids=["repo-option", "cwd-in-submodule"])
def test_an_import_into_a_submodule_mount_writes_its_facts_and_no_stamp(
    demo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, from_inside: bool
) -> None:
    repo = _copy(demo, tmp_path)
    machine = repo / "vendor" / "machine"
    _mount(repo, machine)
    git_init(repo)
    git_init(repo / "vendor")
    listing = _listing(tmp_path)

    if from_inside:
        monkeypatch.chdir(machine)
        result = _import_list(listing)
    else:
        result = _import_list(listing, repo)

    _ok(result)
    assert (machine / "imported" / "list").is_dir()
    assert not (machine / FORMAT_STAMP_NAME).exists()
    assert not (repo / FACILITY / FORMAT_STAMP_NAME).exists()


def test_a_pull_that_gives_a_tree_its_first_facts_stamps_it_current(
    machineless: Path, tmp_path: Path
) -> None:
    repo = _copy(machineless, tmp_path)
    facility = repo / FACILITY

    _ok(_pull(repo, "demo:facility", "--force"))

    assert read_facility_stamp(facility).number == current_facility_format()


def test_a_pull_of_deployment_content_alone_writes_no_stamp(
    machineless: Path, tmp_path: Path
) -> None:
    repo = _copy(machineless, tmp_path)

    _ok(_pull(repo, "demo:facility/knowledge", "--force"))

    assert read_facility_stamp(repo / FACILITY).present is False


def test_a_pull_refuses_an_unreadable_stamp_before_anything_is_written(
    machineless: Path, tmp_path: Path
) -> None:
    repo = _copy(machineless, tmp_path)
    write_facility_stamp_text(repo / FACILITY, UNREADABLE)
    before = _snapshot(repo)

    result = _pull(repo, "demo:facility", "--force")

    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output
    assert _snapshot(repo) == before
