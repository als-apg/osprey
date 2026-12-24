"""``osprey build`` of a deployment that mounts its machine from a machine root.

``machine: <dir>`` names the facility directory of a machine repository inside
the deployment repo. The build reads every machine fact from it and only the
deployment's own content (``knowledge/``, ``ariel/``, ``benchmarks/``) from
its ``facility/`` tree. The render assembles the two into one ``data/facility``,
so the runtime sees one tree as it does for a single-tree deployment.

The guards that protect deployment files keep checking the deployment; only
their remedies name the machine. A deployment file restating a machine fact
stops the build before the venv. The start set is the deployment's own, the one
the preset states, and a machine scenario that still marks itself
``start: true`` stops the build.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

import pytest
import yaml

from osprey.cli.build_profile_resolve import resolve_build_document
from osprey.cli.build_protected_paths import emit_protected_paths, root_entry_names
from osprey.upgrade.stamp import current_deployment_format, write_deployment_stamp
from osprey_connectors.workspace import BUILD_DIR_NAME
from osprey_facility.format_stamp import current_facility_format, write_facility_stamp
from osprey_facility.roots import DEPLOYMENT_CONTENT_DIRS, is_tree_metadata
from tests._builds import run_build
from tests._preset_data import bundle_source_root
from tests.fixtures.lifecycle_repo import EXEMPLAR_DIRNAME, build_exemplar_repo

pytestmark = [pytest.mark.slow]

#: The project name, and the repo's directory name.
PROJECT = EXEMPLAR_DIRNAME

#: Where the machine root is mounted, relative to the repo.
MACHINE_DIR = "machine"

#: A knowledge page the machine repository ships for its own VA-only setup.
MACHINE_KNOWLEDGE = "knowledge/machine-only-note.md"

#: The start set the exemplar states.
START_SET = ["rf-thermal", "demo-history"]

#: The start-set key the exemplar states.
DEFAULT_SCENARIOS_KEY = "simulation.default_scenarios"


def _git_init(directory: Path) -> None:
    subprocess.run(["git", "init", "-q", str(directory)], check=True)


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The exemplar with its machine facts in a mounted machine root.

    The machine root is a git repository (it holds ``.git``) and ships its
    own knowledge page. The deployment's ``facility/`` keeps only its content
    directories.
    """
    repo = build_exemplar_repo(tmp_path_factory.mktemp("mounted") / PROJECT)
    facility = repo / "facility"
    # A machine fact held in one file, which the exemplar leaves out.
    shutil.copy2(bundle_source_root("hello_world") / "facility" / "identity.yaml", facility)
    machine = repo / MACHINE_DIR
    machine.mkdir()
    for entry in sorted(facility.iterdir()):
        if entry.name not in DEPLOYMENT_CONTENT_DIRS:
            shutil.move(str(entry), machine / entry.name)
    _git_init(machine)
    note = machine / MACHINE_KNOWLEDGE
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("# The machine repository's own note\n", encoding="utf-8")
    _edit_profile(repo, machine=MACHINE_DIR)
    write_deployment_stamp(repo, current_deployment_format(), release=None)
    write_facility_stamp(machine, current_facility_format())
    return repo


def _edit_profile(repo: Path, **top: Any) -> None:
    profile = repo / "profile.yml"
    data = yaml.safe_load(profile.read_text(encoding="utf-8"))
    data.update(top)
    profile.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@pytest.fixture
def repo(initialised: Path, tmp_path: Path) -> Path:
    """A fresh copy of the mounted repo, so each test edits its own."""
    copy = tmp_path / PROJECT
    shutil.copytree(initialised, copy, symlinks=True)
    return copy


def _files(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


def _rendered_start_set(repo: Path) -> Any:
    config = yaml.safe_load((repo / BUILD_DIR_NAME / "config.yml").read_text(encoding="utf-8"))
    if DEFAULT_SCENARIOS_KEY in config:
        return config[DEFAULT_SCENARIOS_KEY]
    return config["simulation"]["default_scenarios"]


# --- a mounted build ----------------------------------------------------------------


@pytest.fixture(scope="module")
def built(initialised: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any]:
    """The mounted repo, built once as the preset gives it."""
    repo = tmp_path_factory.mktemp("built") / PROJECT
    shutil.copytree(initialised, repo, symlinks=True)
    result = run_build(repo)
    assert result.exit_code == 0, result.output
    return repo, result


def test_the_render_holds_the_machine_files_and_the_deployment_knowledge(
    built: tuple[Path, Any],
) -> None:
    repo, _result = built
    rendered = _files(repo / BUILD_DIR_NAME / "data" / "facility")
    machine = repo / MACHINE_DIR
    machine_facts = {
        rel
        for rel in _files(machine)
        if not is_tree_metadata(PurePosixPath(rel))
        and rel.split("/", 1)[0] not in DEPLOYMENT_CONTENT_DIRS
    }
    knowledge = {rel for rel in _files(repo / "facility") if rel.split("/", 1)[0] == "knowledge"}

    assert machine_facts and knowledge
    assert machine_facts <= rendered
    assert knowledge <= rendered
    assert (repo / BUILD_DIR_NAME / "data" / "facility" / "identity.yaml").read_bytes() == (
        machine / "identity.yaml"
    ).read_bytes()


def test_the_render_carries_no_vcs_metadata_and_no_machine_side_knowledge(
    built: tuple[Path, Any],
) -> None:
    repo, _result = built
    rendered = repo / BUILD_DIR_NAME / "data" / "facility"

    assert (repo / MACHINE_DIR / ".git").exists()
    assert not any(".git" in Path(rel).parts for rel in _files(rendered))
    assert not (rendered / ".git").exists()
    assert not (rendered / MACHINE_KNOWLEDGE).exists()


def test_a_mounted_build_renders_the_start_set_the_profile_states(
    built: tuple[Path, Any],
) -> None:
    repo, _result = built

    assert _rendered_start_set(repo) == START_SET


def test_a_mounted_build_prints_no_unrecognized_root_entry_warning(
    built: tuple[Path, Any],
) -> None:
    _repo, result = built

    assert "unrecognized top-level" not in result.output


def test_the_machine_root_is_a_known_root_entry(initialised: Path) -> None:
    loaded = resolve_build_document(initialised / "profile.yml", None, ())
    emitted = emit_protected_paths(
        [loaded], deployment_root=initialised, agent_data_root=Path("var/agent_data")
    )

    assert Path(MACHINE_DIR).parts[0] in root_entry_names(emitted.entries)


# --- stops ----------------------------------------------------------------------------


def test_a_machine_scenario_marked_start_stops_the_build(repo: Path) -> None:
    scenario = repo / MACHINE_DIR / "simulation" / "scenarios" / "rf-thermal.yaml"
    scenario.write_text("start: true\n", encoding="utf-8")

    result = run_build(repo)

    assert result.exit_code == 1, result.output
    assert "unknown key `start`" in result.stderr
    assert "simulation/scenarios/rf-thermal.yaml" in result.stderr


def test_a_shipped_limits_file_stops_with_the_machine_limits_remedy(repo: Path) -> None:
    shipped = repo / "ops" / "project" / "data" / "channel_limits.json"
    shipped.parent.mkdir(parents=True, exist_ok=True)
    shipped.write_text('{"_version": "4.0"}\n', encoding="utf-8")

    result = run_build(repo)

    assert result.exit_code == 1, result.output
    assert result.stderr == (
        "facility: profile-invalid: path ops/project/data/channel_limits.json — the build "
        "writes data/channel_limits.json from machine/limits.yaml; fix: move its limits into "
        "machine/limits.yaml and remove ops/project/data/channel_limits.json\n"
    )


def test_a_restated_record_stops_before_the_venv(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from click.testing import CliRunner

    from osprey.cli import build_cmd

    def venv_spy(*args: Any, **kwargs: Any) -> NoReturn:
        raise AssertionError("the project venv was created before the machine-restated stop")

    monkeypatch.setattr(build_cmd, "_create_project_venv", venv_spy)
    restated = repo / "facility" / "identity.yaml"
    shutil.copy2(repo / MACHINE_DIR / "identity.yaml", restated)

    from osprey.cli.main import cli

    result = CliRunner().invoke(cli, ["build", "--repo", str(repo), "--skip-lifecycle"])

    assert result.exit_code == 1, result.output
    assert result.stderr == (
        "facility: machine-restated: path facility/identity.yaml — the mounted machine "
        "states machine/identity.yaml, and a mounted deployment's facility/ holds only "
        "knowledge/, ariel/, benchmarks/; fix: remove facility/identity.yaml; edit "
        "machine/identity.yaml in the machine repository instead\n"
    )
    assert not (repo / BUILD_DIR_NAME / "config.yml").exists()
