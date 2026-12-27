"""``osprey upgrade`` end to end, one scenario per success criterion of the command.

Every scenario starts from a repository OSPREY makes or meets and runs the
shipped entry ledgers through the real CLI:

* a fresh ``osprey init`` already reads current on both rows;
* an unstamped deployment in the regrouped layout that still carries the
  retired ``requires_osprey_version:`` key and the retired source ``schema:``
  headers is upgraded to current on both rows, and then builds;
* a source left at its old root path is moved back and git's index stays as it
  was, with the line that stages the move printed;
* a file at both its old and its new root path stops the run with the by-hand
  entry's guide, and a re-run after the hand fix completes;
* a step that fails while it is applied leaves the tree byte-identical to the
  tree before that step;
* a deployment mounting a machine repository held as a git submodule never
  writes into it, and ``osprey upgrade`` run inside the submodule raises the
  facility row and prints the lock-step note.
"""

from __future__ import annotations

import contextlib
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli.main import cli
from osprey.upgrade import engine
from osprey.upgrade.stamp import (
    DEPLOYMENT_STAMP,
    current_deployment_format,
    ledger_directory,
    read_deployment_stamp,
)
from osprey_facility.format_stamp import (
    FORMAT_STAMP_NAME,
    current_facility_format,
    read_facility_stamp,
)
from osprey_facility.ledger import load_ledger
from tests._builds import init_project
from tests.cli._lifecycle_build import invoke_build
from tests.fixtures.machine_repository import (
    FACILITY_PATH,
    add_repository_files,
    commit_all,
    git,
    git_init,
    make_machine_repository,
)
from tests.upgrade.entry_steps import snapshot

pytestmark = [pytest.mark.slow]

PROJECT = "scenario"

#: The facility tree, relative to the deployment.
FACILITY = repo_layout.entry("facility").path

#: The profile, relative to the deployment.
PROFILE = repo_layout.entry("profile.yml").path

#: The shipped entries, as the run names them.
DEPLOYMENT_REGROUP = "002-regroup-deployment-root"
DEPLOYMENT_BY_HAND = "004-regroup-deployment-root-by-hand"
DEPLOYMENT_FLOOR = "005-retire-requires-osprey-version"
FACILITY_REGROUP = "002-regroup-facility-tree"
FACILITY_HEADERS = "004-retire-source-headers"

#: The facility format a run stops at when the header entry fails.
BEFORE_FACILITY_HEADERS = int(FACILITY_HEADERS[:3]) - 1

#: The retired profile key, as a deployment of the previous release states it.
FLOOR_LINE = 'requires_osprey_version: "2026.11"\n'

#: The retired source header, and the facility files that carried it.
HEADER_LINE = "schema: 1\n"
HEADED_FILES = ("identity.yaml", "limits.yaml", "simulation/behaviours.yaml")

#: The machine repository's mount in the deployment that holds it as a submodule.
SUBMODULE_MOUNT = "vendor/example-machine"

LOCK_STEP_NOTE = (
    "Deployments mounting this facility tree need an OSPREY release that reads facility format {}."
)


# --- helpers -------------------------------------------------------------------------


def _upgrade(*args: str, cwd: Path | None = None) -> Result:
    """Run ``osprey upgrade`` with ``args``, from ``cwd`` when given."""
    with contextlib.chdir(cwd) if cwd is not None else contextlib.nullcontext():
        result = CliRunner().invoke(cli, ["upgrade", *args])
    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    assert "Traceback" not in result.output
    return result


def _assert_current(repo: Path, facility_root: Path) -> None:
    """Both stamps read the formats this release reads."""
    assert read_deployment_stamp(repo).number == current_deployment_format()
    assert read_facility_stamp(facility_root).number == current_facility_format()


def _note(row: str, name: str) -> str:
    """The note of the shipped entry ``name`` of ``row``."""
    entries, _errors = load_ledger(ledger_directory(row), row)
    (note,) = [entry.note for entry in entries if f"{entry.format:03d}-{entry.slug}" == name]
    return note


def _moved(before: int | str, after: int) -> str:
    return f"format {before} → {after} (current)"


# --- repositories --------------------------------------------------------------------


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A hello-world deployment as ``osprey init`` writes it, stamped current."""
    return init_project(tmp_path_factory.mktemp("upgrade-scenarios"), "hello-world", PROJECT)


@pytest.fixture
def fresh(initialised: Path, tmp_path: Path) -> Path:
    """A fresh copy of the initialised deployment."""
    copy = tmp_path / PROJECT
    shutil.copytree(initialised, copy, symlinks=True)
    return copy


@pytest.fixture
def previous(fresh: Path) -> Path:
    """The copy as the previous release left it: regrouped, unstamped, key and headers kept.

    It carries none of the later spellings (``seeds.yaml``, ``live_standin``),
    so the shipped entries are the only change it needs.
    """
    (fresh / DEPLOYMENT_STAMP).unlink()
    (fresh / FACILITY / FORMAT_STAMP_NAME).unlink()
    profile = fresh / PROFILE
    profile.write_text(profile.read_text(encoding="utf-8") + FLOOR_LINE, encoding="utf-8")
    for name in HEADED_FILES:
        path = fresh / FACILITY / name
        path.write_text(HEADER_LINE + path.read_text(encoding="utf-8"), encoding="utf-8")
    return fresh


# --- (a) a fresh init ----------------------------------------------------------------


def test_a_fresh_init_reads_current_on_both_rows_and_an_upgrade_changes_nothing(
    fresh: Path,
) -> None:
    _assert_current(fresh, fresh / FACILITY)
    check = _upgrade("--check", "--repo", str(fresh))
    assert check.exit_code == 0, check.output

    before = snapshot(fresh)
    result = _upgrade("--repo", str(fresh))
    assert result.exit_code == 0, result.output
    assert f"deployment: format {current_deployment_format()} (current)" in result.output
    assert f"facility: format {current_facility_format()} (current)" in result.output
    assert "Applied automatically:" not in result.output
    assert "Left for you:" not in result.output
    assert "Deployments mounting this facility tree" not in result.output
    assert snapshot(fresh) == before


# --- (b) the previous release's deployment --------------------------------------------


def test_an_unstamped_regrouped_deployment_with_key_and_headers_upgrades_and_builds(
    previous: Path,
) -> None:
    refused = invoke_build(previous)
    assert refused.exit_code == 1, refused.output
    assert "needs upgrading before this release reads it" in refused.output

    before = snapshot(previous)
    result = _upgrade("--repo", str(previous))
    assert result.exit_code == 0, result.output
    assert f"deployment: {_moved(1, current_deployment_format())}" in result.output
    assert f"facility: {_moved(1, current_facility_format())}" in result.output
    applied = result.output.split("Applied automatically:", 1)[1]
    note = _note("deployment", DEPLOYMENT_FLOOR)
    assert f"  {DEPLOYMENT_FLOOR} (deployment)\n    {note}\n    {PROFILE}\n" in applied
    assert f"  {FACILITY_HEADERS} (facility)\n" in applied
    for name in HEADED_FILES:
        assert f"    {name}\n" in applied
    assert "Left for you:" not in result.output
    assert "Not reached:" not in result.output
    assert LOCK_STEP_NOTE.format(current_facility_format()) in result.output
    _assert_current(previous, previous / FACILITY)

    after = snapshot(previous)
    added = sorted(set(after) - set(before))
    assert added == sorted([DEPLOYMENT_STAMP, f"{FACILITY}/{FORMAT_STAMP_NAME}"])
    assert set(before) - set(after) == set()
    changed = sorted(rel for rel in before if before[rel] != after[rel])
    assert changed == sorted([PROFILE, *(f"{FACILITY}/{name}" for name in HEADED_FILES)])
    assert FLOOR_LINE.encode() not in after[PROFILE][0]
    for name in HEADED_FILES:
        rel = f"{FACILITY}/{name}"
        assert before[rel][0] == HEADER_LINE.encode() + after[rel][0]

    built = invoke_build(previous)
    assert built.exit_code == 0, built.output


# --- (c) unfinished guided work --------------------------------------------------------


def test_a_source_left_at_its_old_path_is_moved_and_the_staging_line_printed(
    fresh: Path,
) -> None:
    before = snapshot(fresh)
    (fresh / DEPLOYMENT_STAMP).unlink()
    (fresh / "agent" / "rules").rename(fresh / "rules")
    git_init(fresh)
    commit_all(fresh, "a rule directory at its old path")

    result = _upgrade("--repo", str(fresh))
    assert result.exit_code == 0, result.output
    note = _note("deployment", DEPLOYMENT_REGROUP)
    assert (
        f"  {DEPLOYMENT_REGROUP} (deployment)\n    {note}\n    rules → agent/rules\n"
    ) in result.output
    assert (
        "Stage the moves from the top of the git work tree:\n"
        "  git rm -rq --cached --ignore-unmatch -- rules && git add -A -- agent/rules\n"
    ) in result.output
    notice = result.output.partition("003-regroup-host-steps (deployment):")[2].partition("\n  0")[
        0
    ]
    for place in ("`ops/ci-extra.yml`", "`ops/services/<name>/Dockerfile`", "`ops/scripts/`"):
        assert place in notice, notice
    assert "the paths written inside them are not rewritten" in " ".join(notice.split())
    assert git("diff", "--cached", "--name-only", cwd=fresh).stdout == ""
    after = snapshot(fresh)
    assert {rel: held for rel, held in after.items() if not rel.startswith(".git/")} == before
    _assert_current(fresh, fresh / FACILITY)


def test_a_clash_stops_with_its_guide_and_a_rerun_after_the_fix_completes(fresh: Path) -> None:
    (fresh / DEPLOYMENT_STAMP).unlink()
    (kept,) = (fresh / "agent" / "rules").iterdir()
    old = fresh / "rules" / kept.name
    old.parent.mkdir()
    old.write_text("# The old copy.\n", encoding="utf-8")
    before = snapshot(fresh)

    stopped = _upgrade("--repo", str(fresh))
    assert stopped.exit_code == 1, stopped.output
    assert f"deployment: format 1 → {int(DEPLOYMENT_BY_HAND[:3]) - 1} (older)" in stopped.output
    left = stopped.output.split("Left for you:", 1)[1]
    assert f"  {DEPLOYMENT_BY_HAND} (deployment)\n" in left
    assert "    # Finish regrouping the deployment root\n" in left
    assert "    What is left:\n" in left
    name = kept.name
    assert f"      - `rules/{name}` and `agent/rules/{name}` both exist" in left
    not_reached = stopped.output.split("Not reached:", 1)[1]
    assert f"  {DEPLOYMENT_FLOOR} (deployment, automatic)" in not_reached
    assert "Applied automatically:" not in stopped.output
    after = snapshot(fresh)
    del after[DEPLOYMENT_STAMP]
    assert after == before

    old.unlink()
    old.parent.rmdir()
    finished = _upgrade("--repo", str(fresh))
    assert finished.exit_code == 0, finished.output
    stopped_at = int(DEPLOYMENT_BY_HAND[:3]) - 1
    assert f"deployment: {_moved(stopped_at, current_deployment_format())}" in finished.output
    assert f"facility: format {current_facility_format()} (current)" in finished.output
    assert "Left for you:" not in finished.output
    _assert_current(fresh, fresh / FACILITY)


# --- (d) a failing step ----------------------------------------------------------------


@pytest.fixture
def failing_second_header(
    previous: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[dict[str, dict]]:
    """Make the header step fail on its second file, after the first was written.

    The tree is snapshotted as the step starts, before its first write, so the
    test compares against the tree the step was handed. Only the step's own
    write fails; the restore that follows writes through.
    """
    real = engine.atomic_replace
    seen: dict[str, dict] = {}
    first, second = (previous / FACILITY / name for name in HEADED_FILES[:2])

    def replace(target: Path, data: bytes, **kw: object) -> None:
        if Path(target) == first and "before step" not in seen:
            seen["before step"] = snapshot(previous)
        if Path(target) == second and "failed" not in seen:
            seen["failed"] = {}
            raise OSError("disk full")
        real(target, data, **kw)

    monkeypatch.setattr(engine, "atomic_replace", replace)
    yield seen


def test_a_step_failing_part_way_restores_its_tree_byte_identically(
    previous: Path, failing_second_header: dict[str, dict]
) -> None:
    result = _upgrade("--repo", str(previous))
    assert result.exit_code == 1, result.output
    assert "before step" in failing_second_header
    assert snapshot(previous) == failing_second_header["before step"]
    assert f"deployment: {_moved(1, current_deployment_format())}" in result.output
    assert f"facility: format 1 → {BEFORE_FACILITY_HEADERS} (older)" in result.output
    assert (
        f"facility entry `{FACILITY_HEADERS}`: applying the step fails (OSError: disk full); "
        "its changes were undone"
    ) in result.output
    applied = result.output.split("Applied automatically:", 1)[1]
    assert f"{FACILITY_HEADERS} (facility)" not in applied
    for name in HEADED_FILES:
        assert (previous / FACILITY / name).read_text(encoding="utf-8").startswith(HEADER_LINE)
    assert read_facility_stamp(previous / FACILITY).number == BEFORE_FACILITY_HEADERS


# --- (e) a machine repository held as a submodule --------------------------------------


@pytest.fixture
def mounted(tmp_path: Path) -> Path:
    """A committed deployment mounting the machine repository as a git submodule."""
    source = make_machine_repository(tmp_path / "upstream" / "example-machine")
    repo = tmp_path / "mounted"
    (repo / FACILITY_PATH).mkdir(parents=True)
    (repo / FACILITY_PATH / ".gitkeep").write_text("", encoding="utf-8")
    (repo / PROFILE).write_text(
        "extends: hello-world\n"
        "name: Mounted Deployment\n"
        "project_name: mounted\n"
        f"machine: {SUBMODULE_MOUNT}/{FACILITY_PATH}\n",
        encoding="utf-8",
    )
    git_init(repo)
    commit_all(repo, "the deployment")
    git("submodule", "add", "-q", str(source), SUBMODULE_MOUNT, cwd=repo)
    commit_all(repo, "mount the machine")
    add_repository_files(repo / SUBMODULE_MOUNT)
    return repo


def test_a_deployment_never_writes_into_its_submodule_machine_and_the_machine_upgrades_itself(
    mounted: Path,
) -> None:
    machine = mounted / SUBMODULE_MOUNT
    machine_facility = (machine / FACILITY_PATH).resolve()
    machine_before = snapshot(machine)
    outer_before = snapshot(mounted)

    outer = _upgrade("--repo", str(mounted))
    assert outer.exit_code == 1, outer.output
    assert f"deployment: {_moved(1, current_deployment_format())}" in outer.output
    assert "facility: format 1 (older)" in outer.output
    assert f"  {machine_facility} lies outside this repository" in outer.output
    assert f"  {FACILITY_REGROUP} (automatic)" in outer.output
    assert f"  {FACILITY_HEADERS} (automatic)" in outer.output
    assert f"  → run `cd {machine_facility} && osprey upgrade`" in outer.output
    assert "Deployments mounting this facility tree" not in outer.output
    assert snapshot(machine) == machine_before
    outer_after = snapshot(mounted)
    changed = sorted(
        rel
        for rel in set(outer_before) | set(outer_after)
        if outer_before.get(rel) != outer_after.get(rel)
    )
    assert changed == [str(Path(DEPLOYMENT_STAMP).parent) + "/", DEPLOYMENT_STAMP]

    inside = _upgrade(cwd=machine)
    assert inside.exit_code == 0, inside.output
    assert f"facility: {_moved(1, current_facility_format())}" in inside.output
    assert LOCK_STEP_NOTE.format(current_facility_format()) in inside.output
    assert read_facility_stamp(machine_facility).number == current_facility_format()

    rerun = _upgrade("--repo", str(mounted))
    assert rerun.exit_code == 0, rerun.output
    assert f"facility: format {current_facility_format()} (current)" in rerun.output
