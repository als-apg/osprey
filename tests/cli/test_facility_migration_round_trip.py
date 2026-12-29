"""A demo deployment on the retired facility layout upgrades to what a fresh one builds.

The retired layout is laid from the table below, written out here rather than
read from the upgrade entries, so the test holds them to the layout they
replaced. The old-layout deployment is a fresh ``osprey init`` of the demo with
every source moved back to its old path, every authored ``deck:`` value naming
the old decks directory, the behaviour keys under their old names and no format
stamp, committed to its own git repository.

``osprey upgrade`` leaves the files a fresh demo has, and the build that follows
writes the same facility file, benchmark dataset and views, byte for byte.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from osprey import repo_layout
from osprey.upgrade.engine import UpgradeReport, run_upgrade
from osprey.upgrade.stamp import DEPLOYMENT_STAMP
from osprey_facility.format_stamp import FORMAT_STAMP_NAME
from tests._builds import init_project, run_build

pytestmark = [pytest.mark.slow]

#: The project name, and each repo's directory name: equal names give equal
#: build outputs.
PROJECT = "demo"

#: The facility tree, relative to a deployment.
FACILITY = repo_layout.entry("facility").path

#: Every retired path of the facility tree and where its source lives now,
#: relative to the facility root.
R1 = (
    ("classes.yaml", "vocabulary/classes.yaml"),
    ("signals.yaml", "vocabulary/signals.yaml"),
    ("documents.yaml", "provenance/documents.yaml"),
    ("policy.yaml", "provenance/policy.yaml"),
    ("fixes.yaml", "provenance/fixes.yaml"),
    ("models.yaml", "simulation/models.yaml"),
    ("seeds.yaml", "simulation/behaviours.yaml"),
    ("decks", "simulation/decks"),
    ("measurement", "simulation/measurement"),
    ("scenarios", "simulation/scenarios"),
    ("benchmarks/cross_paradigm/queries", "benchmarks/channel_finder"),
)

#: The directories only the current layout has; the retired one has none of them.
CURRENT_ONLY = ("vocabulary", "provenance", "simulation", "benchmarks/channel_finder")

#: An authored ``deck:`` value in the current layout, and in the retired one.
DECK_NOW = "deck: simulation/decks/"
DECK_RETIRED = "deck: decks/"

#: What a build writes beside its own render that a migration never touches,
#: and git's own directory.
NOT_SOURCES = (".git", "build", "var")

#: A file a build writes that is not byte-reproducible: a database imported
#: from a view whose own bytes are compared.
UNREPRODUCIBLE_SUFFIX = ".duckdb"

#: A git identity and no developer config (signing, templates, hooks).
GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
    "GIT_AUTHOR_NAME": "OSPREY",
    "GIT_COMMITTER_NAME": "OSPREY",
    "GIT_AUTHOR_EMAIL": "osprey@example.org",
    "GIT_COMMITTER_EMAIL": "osprey@example.org",
}


@pytest.fixture(scope="module")
def _git_env() -> Iterator[None]:
    """Hold :data:`GIT_ENV` for every git a module fixture or test runs."""
    with pytest.MonkeyPatch.context() as patch:
        for name, value in GIT_ENV.items():
            patch.setenv(name, value)
        yield


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout


def _facility(repo: Path) -> Path:
    return repo / FACILITY


def _retire_decks(models: Path) -> None:
    """Point every authored ``deck:`` value in *models* at the retired decks directory."""
    text = models.read_text(encoding="utf-8")
    assert DECK_NOW in text, models
    models.write_text(text.replace(DECK_NOW, DECK_RETIRED), encoding="utf-8")


def _retire_behaviour_keys(behaviours: Path) -> None:
    """Write every behaviour's ``start`` and ``start_file`` under their retired names."""
    text = behaviours.read_text(encoding="utf-8")
    assert "\n  start:" in text, behaviours
    text = text.replace("\n  start:", "\n  nominal:").replace(
        "\n  start_file:", "\n  nominal_file:"
    )
    behaviours.write_text(text, encoding="utf-8")


def _old_layout(parent: Path) -> Path:
    """An unstamped demo deployment on the retired layout, committed to its own repository."""
    repo = init_project(parent, "demo", PROJECT)
    facility = _facility(repo)
    for old, new in R1:
        if (facility / new).exists():
            (facility / old).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(facility / new), str(facility / old))
    for directory in sorted(CURRENT_ONLY, key=lambda path: path.count("/"), reverse=True):
        if (facility / directory).is_dir():
            (facility / directory).rmdir()
    _retire_decks(facility / "models.yaml")
    _retire_behaviour_keys(facility / "seeds.yaml")
    (repo / DEPLOYMENT_STAMP).unlink()
    (facility / FORMAT_STAMP_NAME).unlink()
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "retired layout")
    return repo


def _sources(repo: Path) -> dict[str, bytes]:
    """Every file of the deployment a migration may touch, with its bytes."""
    files: dict[str, bytes] = {}
    for path in sorted(repo.rglob("*")):
        relative = path.relative_to(repo)
        if relative.parts[0] in NOT_SOURCES or not path.is_file():
            continue
        files[relative.as_posix()] = path.read_bytes()
    return files


def _rendered(repo: Path) -> dict[str, bytes]:
    """The facility file and every file under the render's ``data/``, with their bytes."""
    build = repo / "build"
    files = {"facility.json": (build / "facility.json").read_bytes()}
    for path in sorted((build / "data").rglob("*")):
        if path.is_file() and path.suffix != UNREPRODUCIBLE_SUFFIX:
            files[path.relative_to(build).as_posix()] = path.read_bytes()
    return files


@dataclass(frozen=True)
class Built:
    """A deployment's source files before its build, and what the build rendered."""

    sources: dict[str, bytes]
    rendered: dict[str, bytes]


def _built(repo: Path) -> Built:
    sources = _sources(repo)
    result = run_build(repo)
    assert result.exit_code == 0, result.output
    return Built(sources, _rendered(repo))


@pytest.fixture(scope="module")
def fresh(tmp_path_factory: pytest.TempPathFactory) -> Built:
    """A fresh demo deployment, built."""
    return _built(init_project(tmp_path_factory.mktemp("fresh"), "demo", PROJECT))


@pytest.fixture(scope="module")
def upgrade(
    tmp_path_factory: pytest.TempPathFactory, _git_env: None
) -> tuple[UpgradeReport, Built]:
    """An old-layout deployment upgraded, then built."""
    repo = _old_layout(tmp_path_factory.mktemp("upgraded"))
    report = run_upgrade(repo)
    assert report.ok, report
    return report, _built(repo)


def test_the_old_layout_holds_no_current_path(tmp_path: Path, _git_env: None) -> None:
    facility = _facility(_old_layout(tmp_path))

    for directory in CURRENT_ONLY:
        assert not (facility / directory).exists(), directory
    for old in ("classes.yaml", "models.yaml", "seeds.yaml", "decks", "scenarios"):
        assert (facility / old).exists(), old
    assert (facility / "benchmarks" / "cross_paradigm" / "queries").is_dir()
    assert DECK_NOW not in (facility / "models.yaml").read_text(encoding="utf-8")
    assert "\n  start:" not in (facility / "seeds.yaml").read_text(encoding="utf-8")


def test_the_upgrade_leaves_the_files_a_fresh_demo_has(
    upgrade: tuple[UpgradeReport, Built], fresh: Built
) -> None:
    report, upgraded = upgrade
    applied = {step.slug for step in report.applied}

    assert {"regroup-facility-tree", "behaviours-file", "behaviours-keys"} <= applied
    assert sorted(upgraded.sources) == sorted(fresh.sources)
    # A stamp records how the repository got here; every other file is the preset's.
    stamps = {DEPLOYMENT_STAMP, f"{FACILITY}/{FORMAT_STAMP_NAME}"}
    assert [
        name
        for name, held in fresh.sources.items()
        if upgraded.sources[name] != held and name not in stamps
    ] == []


def test_the_upgraded_build_renders_what_a_fresh_demo_does(
    upgrade: tuple[UpgradeReport, Built], fresh: Built
) -> None:
    rendered = upgrade[1].rendered

    assert rendered["facility.json"] == fresh.rendered["facility.json"]
    assert any(name.startswith("data/benchmarks/") for name in fresh.rendered)
    assert any(name.startswith("data/simulator/") for name in fresh.rendered)
    assert sorted(rendered) == sorted(fresh.rendered)
    assert [n for n, held in fresh.rendered.items() if rendered[n] != held] == []
