"""The previous release's deployment is refused by every command, before any write.

The tree is the previous release's repo
(:func:`~tests.fixtures.previous_release.previous_release_repo`: its root
entries at their retired paths and its facility tree at ``data/facility`` with
the old facility slots), extended here with what a deployment in service also
holds and the shared fixture does not: a generated CI pair, a generated systemd
unit and boot hook, an operator script and service, a ``.dockerignore`` line and
a profile value naming retired paths, certificates under ``data/.runtime`` and
canopy staging left at the root. It is committed to its own git repository.

Every command that reads the source zone stops at the upgrade gate, which names
``osprey upgrade`` because the previous release carries no stamp.

A machine submodule still on the previous layout belongs to its own repository:
the deployment mounting it builds.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey import repo_layout
from osprey.cli.deploy_scaffold import scaffold_systemd_unit
from osprey.cli.main import cli
from tests._builds import run_build
from tests._former_root_layout import DISSOLVED, FORMER_LOGIN_DIR
from tests.cli.test_gate_every_reader import GATED, _invocation
from tests.fixtures.lifecycle_repo import exemplar_source_files
from tests.fixtures.machine_repository import commit_all, git, git_init, make_machine_repository
from tests.fixtures.previous_release import previous_release_repo

pytestmark = [pytest.mark.slow]

#: The repo's directory name, as the previous release's fixture names it.
PROJECT = "als-exemplar"

#: The facility tree, relative to the deployment, and where the previous release kept it.
FACILITY = repo_layout.entry("facility").path
RETIRED_FACILITY = "data/facility"  # retired-spelling

#: The generated CI pipeline and its health check, at their retired paths.
CI_FILES = {".gitlab-ci.yml": ".gitlab-ci.yml", "ops/scripts/verify.sh": "scripts/verify.sh"}

#: The generated pipeline names the current paths; the previous release's
#: pipeline named the retired ones.
PIPELINE_SPELLINGS = (
    ("ops/ci-extra.yml", "ci-extra.yml"),
    ("ops/scripts/verify.sh", "scripts/verify.sh"),
)

#: The pipeline's include, as the previous release wrote it.
RETIRED_INCLUDE = "- local: ci-extra.yml"

#: The generated unit and boot hook: where the scaffolder writes them now, and
#: where the previous release kept them.
SCAFFOLDED = {
    "ops/osprey.service": "osprey.service",
    "ops/scripts/osprey-boot-hook.sh": "scripts/osprey-boot-hook.sh",
}

#: Operator files at retired paths, with no counterpart in the fixture.
OPERATOR_FILES = {
    "scripts/private/token.txt": "not for the image\n",
    "services/worker/Dockerfile": "FROM python:3.12\n",
    "data/code_review/reviewer.md": "# The reviewer's prompt.\n",
}

#: A certificate set as a lane minted it under the data tree.
CERTIFICATES = (
    "data/.runtime/bluesky_curve/bridge/proxy.key_secret",
    "data/.runtime/bluesky_curve/queueserver/publisher.key",
)

#: Canopy staging a previous build left at the root.
CANOPY = (
    "canopy_payload/index.json",
    "canopy-1.0-py3-none-any.whl",
    "pydmconverter-1.0-py3-none-any.whl",
)

#: A ``.dockerignore`` naming a path under a moved entry.
DOCKERIGNORE = "scripts/private/\n"

#: A profile value naming a retired path, added under ``config:``.
PROFILE_VALUE = "  code_review:\n    prompt: ./data/code_review/reviewer.md\n"

#: The previous release's profile names a CANOPY home screen, and its repo
#: holds no application and so no screen library: no build of it passes with
#: the key, migrated or not.
HOME_SCREEN = "  web.panels.canopy.home_screen: facility/overview\n"


#: The upgrade gate's refusal of a repository, after the repository's path.
GATE_SAYS = " needs upgrading before this release reads it; nothing was read."


#: Where the machine submodule is mounted in its deployment.
SUBMODULE_MOUNT = "vendor/example-machine"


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
    # No detached auto-gc: it repacks the objects a test is copying.
    return subprocess.run(
        [
            "git",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "gc.auto=0",
            "-c",
            "maintenance.auto=false",
            *args,
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout


def _commit_all(root: Path, message: str) -> None:
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _extend(repo: Path) -> None:
    """Add to the previous release's repo what a deployment in service also holds."""
    ci = exemplar_source_files(with_ci=True)
    pipeline = ci[".gitlab-ci.yml"]
    for current, retired in PIPELINE_SPELLINGS:
        assert current in pipeline, current
        pipeline = pipeline.replace(current, retired)
    assert RETIRED_INCLUDE in pipeline
    ci[".gitlab-ci.yml"] = pipeline
    _write(repo, {old: ci[new] for new, old in CI_FILES.items()})
    # The scaffolder writes the current paths; the previous release kept the
    # same files at the retired ones. The scaffolder reads the profile, which
    # the loader refuses in its previous-release spelling, so it reads the
    # current one, with the retired layer directory set aside.
    profile = repo / "profile.yml"
    retired_text = profile.read_text(encoding="utf-8")
    layers = [path for path in repo.iterdir() if path.name == FORMER_LOGIN_DIR]
    for path in layers:
        path.rename(repo.parent / f"{path.name}.aside")
    profile.write_text(exemplar_source_files()["profile.yml"], encoding="utf-8")
    scaffold_systemd_unit(repo)
    profile.write_text(retired_text, encoding="utf-8")
    for path in layers:
        (repo.parent / f"{path.name}.aside").rename(path)
    for new, old in SCAFFOLDED.items():
        (repo / new).rename(repo / old)
    shutil.rmtree(repo / "ops")
    _write(repo, OPERATOR_FILES)
    _write(repo, {rel: f"minted {rel}\n" for rel in CERTIFICATES})
    _write(repo, dict.fromkeys(CANOPY, "staged\n"))
    _write(repo, {".dockerignore": DOCKERIGNORE})
    text = profile.read_text(encoding="utf-8")
    assert text.count("\nconfig:\n") == 1
    assert text.count(HOME_SCREEN) == 1
    text = text.replace(HOME_SCREEN, "").replace("\nconfig:\n", f"\nconfig:\n{PROFILE_VALUE}")
    profile.write_text(text, encoding="utf-8")


def _retired_tree(parent: Path) -> Path:
    """The extended previous-release repo, committed to its own repository."""
    repo = previous_release_repo(parent / PROJECT)
    _extend(repo)
    _git(repo, "init", "-q")
    _commit_all(repo, "previous release, in service")
    return repo


def _copy(repo: Path, parent: Path) -> Path:
    return Path(shutil.copytree(repo, parent / PROJECT, symlinks=True))


def _snapshot(repo: Path) -> dict[str, bytes | None]:
    """Every path in the deployment, git's directory and the state zone included."""
    return {
        path.relative_to(repo).as_posix(): (
            path.read_bytes() if path.is_file() and not path.is_symlink() else None
        )
        for path in sorted(repo.rglob("*"))
    }


#: The entry that names a root the regroup has not finished.
REGROUP = "002-regroup-deployment-root (automatic)"


def _assert_gated(repo: Path, output: str, exit_code: int) -> None:
    """*output* is the upgrade gate's one refusal of *repo*, which built nothing."""
    root = repo.resolve()
    assert exit_code == 1, output
    assert output.count(GATE_SAYS) == 1, output
    assert f"The repository at {root}{GATE_SAYS}" in output, output
    assert REGROUP in output, output
    assert f"run `cd {root} && osprey upgrade`" in output, output
    assert "Traceback" not in output, output
    assert not (repo / "build").exists()


@pytest.fixture(scope="module")
def retired(tmp_path_factory: pytest.TempPathFactory, _git_env: None) -> Path:
    """The extended previous-release repo every test copies; never changed itself."""
    return _retired_tree(tmp_path_factory.mktemp("retired"))


# ── every command refuses before any write ──────────────────────────────


_CASES = [pytest.param(args, id=" ".join(args[:4])) for forms in GATED.values() for args in forms]


@pytest.mark.parametrize("args", _CASES)
def test_every_command_refuses_before_any_write(
    retired: Path, tmp_path: Path, args: list[str]
) -> None:
    repo = _copy(retired, tmp_path)
    invocation = _invocation(repo, tmp_path, args)
    before = _snapshot(repo)

    result = CliRunner().invoke(cli, invocation)

    _assert_gated(repo, result.output, result.exit_code)
    assert "Traceback" not in result.output
    assert _snapshot(repo) == before
    assert not (tmp_path / "render").exists()


# ── a machine submodule on the previous layout ──────────────────────────


@pytest.fixture(scope="module")
def previous_layout_submodule(tmp_path_factory: pytest.TempPathFactory, _git_env: None) -> Path:
    """A deployment mounting, as a submodule, a machine repository on the previous layout.

    The machine repository keeps its facility at ``data/facility``, as the
    previous release laid it; the deployment's own ``facility/`` holds no
    content directory.
    """
    parent = tmp_path_factory.mktemp("submodule")
    source = make_machine_repository(parent / "example-machine")
    (source / DISSOLVED).mkdir()
    git("mv", FACILITY, RETIRED_FACILITY, cwd=source)
    commit_all(source, "the machine, on the previous layout")
    repo = parent / "deployment"
    (repo / FACILITY).mkdir(parents=True)
    (repo / FACILITY / ".gitkeep").write_text("", encoding="utf-8")
    (repo / "profile.yml").write_text(
        "extends: hello-world\n"
        "name: Mounted Deployment\n"
        "project_name: deployment\n"
        f"machine: {SUBMODULE_MOUNT}/{RETIRED_FACILITY}\n",
        encoding="utf-8",
    )
    git_init(repo)
    commit_all(repo, "the deployment")
    git("submodule", "add", "-q", str(source), SUBMODULE_MOUNT, cwd=repo)
    commit_all(repo, "mount the machine")
    return repo


def test_a_machine_submodule_on_the_previous_layout_builds(
    previous_layout_submodule: Path, _git_env: None
) -> None:
    repo = previous_layout_submodule

    built = run_build(repo)

    assert built.exit_code == 0, built.output
    assert "Traceback" not in built.output, built.output
    machine = repo / SUBMODULE_MOUNT / RETIRED_FACILITY
    assert (machine / "identity.yaml").is_file()
