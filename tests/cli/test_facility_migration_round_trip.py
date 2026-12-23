"""A demo deployment on the retired facility layout migrates to what a fresh one builds.

The retired layout is laid from the table below, written out here rather than
read from :func:`osprey_facility.source_tree.retired_moves`, so the test holds
the declaration to the layout it replaced instead of to itself. Each old-layout
deployment is a fresh ``osprey init`` of the demo with every source moved back
to its old path and every authored ``deck:`` value naming the old decks
directory, committed to its own git repository.

``osprey build`` refuses such a deployment and prints the commands that move
it. ``osprey init --revalidate`` migrates one copy into the tree of a fresh demo,
byte for byte, so a build reads the same deployment. A second copy, migrated by
running the printed commands through ``sh``, ends in the same tree as the
revalidated one.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey import repo_layout
from osprey.cli.init_cmd import init
from osprey_facility.errors import _revalidate_command
from osprey_facility.retired import find_retired
from tests._builds import init_project, run_build

pytestmark = [pytest.mark.slow]

#: The console script of the ``osprey`` under test: a pasted block's ``osprey``
#: must be this one, not whichever install the host puts first on ``PATH``.
OSPREY = Path(sys.executable).parent / "osprey"


def _paste(block: str) -> None:
    """Run *block* under ``sh``, as a user pastes it, with :data:`OSPREY` first on ``PATH``."""
    env = {**os.environ, "PATH": f"{OSPREY.parent}{os.pathsep}{os.environ['PATH']}"}
    subprocess.run(["sh"], input=block, text=True, check=True, timeout=120, env=env)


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

#: The first line of the refusal: the block a user pastes, which closes with
#: :func:`_revalidate_command` for the deployment.
REFUSAL_OPENS = "# The facility tree at "

#: What a build writes beside its own render that a migration never touches,
#: and git's own directory.
NOT_SOURCES = (".git", "build", "var")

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


def _deck_lines(models: Path) -> int:
    """How many lines of *models* name a deck at its current path: one edit each."""
    return sum(DECK_NOW in line for line in models.read_text(encoding="utf-8").splitlines())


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
    """A demo deployment on the retired layout, committed to its own repository."""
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


def _refusal_block(output: str) -> str:
    """The refusal's lines, from its first comment through its closing command."""
    lines = output.rstrip("\n").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(REFUSAL_OPENS))
    return "\n".join(lines[start:]) + "\n"


def _assert_refused(repo: Path, output: str, exit_code: int) -> None:
    assert exit_code == 1, output
    assert REFUSAL_OPENS + str(_facility(repo).resolve()) in output, output
    assert _refusal_block(output).splitlines()[-1] == _revalidate_command(repo.resolve()), output
    assert "Traceback" not in output, output
    assert not (repo / "build").exists()


@dataclass(frozen=True)
class Migrated:
    """An old-layout deployment taken through refusal and ``--revalidate``.

    Attributes:
        repo: The deployment.
        refusal: What the build before the migration printed.
        refusal_code: That build's exit code.
        sources: The deployment's files just after the migration.
        tracked: ``git status`` just after the migration.
    """

    repo: Path
    refusal: str
    refusal_code: int
    sources: dict[str, bytes]
    tracked: str


@pytest.fixture(scope="module")
def revalidated(tmp_path_factory: pytest.TempPathFactory, _git_env: None) -> Migrated:
    """An old-layout deployment migrated by ``osprey init --revalidate``."""
    repo = _old_layout(tmp_path_factory.mktemp("revalidated"))
    refused = run_build(repo)
    _assert_refused(repo, refused.output, refused.exit_code)
    result = CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return Migrated(
        repo=repo,
        refusal=refused.output,
        refusal_code=refused.exit_code,
        sources=_sources(repo),
        tracked=_git(repo, "status", "--porcelain=v1", "-uall"),
    )


def test_the_old_layout_holds_no_current_path(tmp_path: Path, _git_env: None) -> None:
    facility = _facility(_old_layout(tmp_path))

    for directory in CURRENT_ONLY:
        assert not (facility / directory).exists(), directory
    for old in ("classes.yaml", "models.yaml", "seeds.yaml", "decks", "scenarios"):
        assert (facility / old).exists(), old
    assert (facility / "benchmarks" / "cross_paradigm" / "queries").is_dir()
    assert DECK_NOW not in (facility / "models.yaml").read_text(encoding="utf-8")
    assert "\n  start:" not in (facility / "seeds.yaml").read_text(encoding="utf-8")


def test_build_refuses_the_old_layout_with_every_move(revalidated: Migrated) -> None:
    output = revalidated.refusal.splitlines()
    facility = _facility(revalidated.repo)
    moved = [(old, new) for old, new in R1 if (facility / new).exists()]
    assert len(moved) >= 8, moved
    for old, new in moved:
        assert f"git mv {FACILITY}/{old} {FACILITY}/{new}" in output, (old, output)
    edits = [line for line in output if line.startswith("perl -pi -e 's{decks/}")]
    assert len(edits) == _deck_lines(facility / "simulation" / "models.yaml") > 0, output


def test_the_revalidated_tree_is_a_fresh_demos(revalidated: Migrated, tmp_path: Path) -> None:
    fresh = _sources(init_project(tmp_path, "demo", PROJECT))

    assert any(name.startswith(f"{FACILITY}/benchmarks/") for name in fresh)
    assert sorted(revalidated.sources) == sorted(fresh)
    assert [name for name in fresh if revalidated.sources[name] != fresh[name]] == []


def test_stale_deck_values_alone_are_refused_with_the_edit(tmp_path: Path) -> None:
    repo = init_project(tmp_path, "demo", PROJECT)
    models = _facility(repo) / "simulation" / "models.yaml"
    decks = _deck_lines(models)
    _retire_decks(models)

    result = run_build(repo)

    _assert_refused(repo, result.output, result.exit_code)
    block = _refusal_block(result.output)
    edits = [line for line in block.splitlines() if line.startswith("perl -pi -e ")]
    assert len(edits) == decks > 0, block
    assert all(line.endswith(" simulation/models.yaml") for line in edits), block
    assert not [line for line in block.splitlines() if " mv " in f" {line}"], block

    _paste(block)

    assert DECK_RETIRED not in models.read_text(encoding="utf-8")
    assert find_retired(_facility(repo)).empty


def test_the_printed_commands_end_where_revalidate_does(
    revalidated: Migrated, tmp_path: Path, _git_env: None
) -> None:
    repo = _old_layout(tmp_path)
    refused = run_build(repo)
    _assert_refused(repo, refused.output, refused.exit_code)

    _paste(_refusal_block(refused.output))

    assert _sources(repo) == revalidated.sources
    assert _git(repo, "status", "--porcelain=v1", "-uall") == revalidated.tracked
