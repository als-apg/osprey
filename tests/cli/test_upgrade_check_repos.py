"""``osprey upgrade --check`` end to end on real-shaped repositories.

The repositories are the ones OSPREY makes or meets: a fresh ``osprey init``,
which stamps both rows current,
the previous release's repo, deployments mounting one machine repository and
a deployment with no facility tree. The entry ledgers are the shipped ones, so
the numbers asserted are this release's. Every run goes through
:func:`_check`, which asserts every repository it is given is byte-for-byte
unchanged afterwards.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli.main import cli
from osprey.upgrade.stamp import (
    DEPLOYMENT_ENTRIES,
    DEPLOYMENT_STAMP,
    current_deployment_format,
    write_deployment_stamp,
)
from osprey_facility.format_stamp import (
    FACILITY_ENTRIES,
    FORMAT_STAMP_NAME,
    current_facility_format,
    write_facility_stamp,
)
from tests._builds import init_project
from tests.fixtures import previous_release
from tests.fixtures.machine_repository import FACILITY_PATH, make_machine_repository
from tests.fixtures.previous_release import previous_release_repo

pytestmark = [pytest.mark.slow]

#: The facility tree, relative to the deployment.
FACILITY = repo_layout.entry("facility").path

#: The entries that name the breaks the repositories here meet.
DEPLOYMENT_ENTRY = "regroup-deployment-root"
FLOOR_ENTRY = "retire-requires-osprey-version"
FACILITY_ENTRY = "regroup-facility-tree"
HEADERS_ENTRY = "retire-source-headers"


def _shipped(directory: Path) -> list[str]:
    """The slug of every entry folder in ``directory``, in format order."""
    return [path.name[4:] for path in sorted(directory.glob("[0-9][0-9][0-9]-*"))]


def _snapshot(root: Path) -> dict[str, bytes | None]:
    """Every directory, file and symlink under ``root``, with file bytes and link targets."""
    found: dict[str, bytes | None] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        for name in dirnames:
            path = here / name
            found[path.relative_to(root).as_posix() + "/"] = (
                os.readlink(path).encode() if path.is_symlink() else None
            )
        for name in filenames:
            path = here / name
            rel = path.relative_to(root).as_posix()
            found[rel] = os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
    return found


def _check(roots: list[Path], *args: str) -> Result:
    """Run ``osprey upgrade`` with ``args``; assert every one of ``roots`` is unchanged."""
    before = [_snapshot(root) for root in roots]
    result = CliRunner().invoke(cli, ["upgrade", *args])
    for root, snapshot in zip(roots, before, strict=True):
        assert _snapshot(root) == snapshot, f"osprey upgrade changed {root}"
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    assert "Traceback" not in result.output
    return result


def _document(repo: Path, *also: Path) -> tuple[dict, int]:
    """The ``--check --json`` document of ``repo`` and the exit code."""
    result = _check([repo, *also], "--check", "--json", "--repo", str(repo))
    return json.loads(result.stdout), result.exit_code


def _row(document: dict, name: str) -> dict:
    (row,) = [row for row in document["rows"] if row["row"] == name]
    return row


@pytest.fixture
def fresh(tmp_path: Path) -> Path:
    """A fresh hello-world deployment, as ``osprey init`` writes it."""
    return init_project(tmp_path, "hello-world", "fresh")


# --- a fresh init --------------------------------------------------------------------


def test_a_fresh_init_is_stamped_current_and_exits_0_showing_every_row(fresh: Path) -> None:
    document, code = _document(fresh)
    assert code == 0
    assert document["ok"] is True
    deployment = _row(document, "deployment")
    facility = _row(document, "facility")
    for row, current in (
        (deployment, current_deployment_format()),
        (facility, current_facility_format()),
    ):
        assert row["state"] == "current"
        assert row["present"] is True
        assert row["stamp"] == current == row["current"]
        assert row["entries"] == []
    assert deployment["path"] == DEPLOYMENT_STAMP
    assert facility["path"] == f"{FACILITY}/{FORMAT_STAMP_NAME}"

    result = _check([fresh], "--check", "--repo", str(fresh))
    assert result.exit_code == 0, result.output
    for row in document["rows"]:
        assert row["row"] in result.output
        assert row["path"] in result.output
    assert result.output.count("current") >= len(document["rows"])


# --- the previous release's repo -----------------------------------------------------


def test_a_2026_11_repo_with_a_retired_profile_key_lists_both_format_breaks(
    tmp_path: Path,
) -> None:
    repo = previous_release_repo(tmp_path / "als-exemplar")
    profile = repo / repo_layout.entry("profile.yml").path
    profile.write_text(profile.read_text(encoding="utf-8") + "data: data\n", encoding="utf-8")
    former = repo_layout.FORMER_FACILITY_DIR

    document, code = _document(repo)
    assert code == 1
    assert document["ok"] is False
    deployment = _row(document, "deployment")
    facility = _row(document, "facility")
    assert deployment["state"] == facility["state"] == "older"
    assert facility["path"] == f"{former}/{FORMAT_STAMP_NAME}"
    deployment_slugs = [entry["slug"] for entry in deployment["entries"]]
    facility_slugs = [entry["slug"] for entry in facility["entries"]]
    assert deployment_slugs == _shipped(DEPLOYMENT_ENTRIES)
    assert facility_slugs == _shipped(FACILITY_ENTRIES)
    assert {DEPLOYMENT_ENTRY, FLOOR_ENTRY} <= set(deployment_slugs)
    assert {FACILITY_ENTRY, HEADERS_ENTRY} <= set(facility_slugs)

    result = _check([repo], "--check", "--repo", str(repo))
    assert result.exit_code == 1
    assert DEPLOYMENT_ENTRY in result.output
    assert FACILITY_ENTRY in result.output


# --- one machine repository, two deployments -----------------------------------------


def _mounting(parent: Path, name: str, machine_root: Path) -> Path:
    """A deployment whose ``machine:`` names ``machine_root`` and whose facility is empty."""
    repo = parent / name
    (repo / FACILITY).mkdir(parents=True)
    (repo / repo_layout.entry("profile.yml").path).write_text(
        "extends: hello-world\n"
        f"name: {name}\n"
        f"project_name: {name}\n"
        f"machine: {os.path.relpath(machine_root, repo)}\n",
        encoding="utf-8",
    )
    return repo


def test_two_deployments_mounting_one_machine_read_the_same_facility_number(
    tmp_path: Path,
) -> None:
    top = make_machine_repository(tmp_path / "machine-repo")
    machine_root = top / FACILITY_PATH
    write_facility_stamp(machine_root, current_facility_format())
    first = _mounting(tmp_path, "first", machine_root)
    second = _mounting(tmp_path, "second", machine_root)

    rows = []
    for repo in (first, second):
        document, _ = _document(repo, top)
        rows.append(_row(document, "facility"))
    assert rows[0] == rows[1]
    assert rows[0]["state"] == "current"
    assert rows[0]["stamp"] == current_facility_format()
    assert rows[0]["path"] == str(machine_root.resolve() / FORMAT_STAMP_NAME)


# --- no facility tree ----------------------------------------------------------------


def test_a_deployment_with_no_facility_and_no_machine_is_no_tree(tmp_path: Path) -> None:
    repo = tmp_path / "bare"
    repo.mkdir()
    (repo / repo_layout.entry("profile.yml").path).write_text(
        "extends: hello-world\nname: bare\nproject_name: bare\n", encoding="utf-8"
    )
    assert not (repo / FACILITY).exists()

    document, code = _document(repo)
    facility = _row(document, "facility")
    assert facility["state"] == "no_tree"
    assert facility["path"] is None
    assert code == 1  # the deployment row is still older

    write_deployment_stamp(repo, current_deployment_format())
    document, code = _document(repo)
    assert _row(document, "facility")["state"] == "no_tree"
    assert code == 0


# --- the previous release's repo, as the tests lay it ------------------------------------


def test_a_swap_whose_exemplar_text_moved_names_that_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = previous_release.exemplar_source_files()
    tier_line = "    default_tier: readonly   # used for any user below with no tier\n"
    assert files["profile.yml"].count(tier_line) == 1
    files["profile.yml"] = files["profile.yml"].replace(tier_line, "    default_tier: operator\n")
    monkeypatch.setattr(previous_release, "exemplar_source_files", lambda: files)

    with pytest.raises(AssertionError, match=re.escape(tier_line.strip())):
        previous_release_repo(tmp_path / "als-exemplar")
