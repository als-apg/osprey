"""``osprey validate`` judges a machine's engine declaration statically.

With ``simulation/engines.yaml`` in the facility tree, the verb refuses what the
build would refuse before it runs any engine — a malformed or unbuildable entry,
a declared wheel the virtual-accelerator image cannot install, a local
``dependencies`` entry registering an engine — each by name with a remedy. It
starts no container and calls no engine either way.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli.main import cli
from osprey.deployment.image_facts import IMAGE_PYTHON, VA_IMAGE_PYTHON
from osprey_connectors.simulation.engines import ENGINE_GROUP
from osprey_facility.engine_packages import DECLARATION_FILE
from tests._builds import init_project
from tests._scoped_stdlib import no_child_process

pytestmark = [pytest.mark.slow]

PROJECT = "demo"


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return init_project(tmp_path_factory.mktemp("engines"), "demo", PROJECT)


@pytest.fixture
def repo(initialised: Path, tmp_path: Path) -> Path:
    copy = tmp_path / PROJECT
    shutil.copytree(initialised, copy, symlinks=True)
    return copy


@pytest.fixture
def child_processes() -> Iterator[list[Any]]:
    """Every child process osprey validate would start, recorded and refused."""
    with no_child_process() as started:
        yield started


def _machine(repo: Path) -> Path:
    return repo / repo_layout.entry("facility").path


def _declare(repo: Path, *entries: str) -> None:
    file = _machine(repo) / DECLARATION_FILE
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("packages:\n" + "".join(f"  - {entry}\n" for entry in entries))


def _engine_source(where: Path, name: str) -> None:
    where.mkdir(parents=True)
    (where / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "1.0"\n\n'
        f'[project.entry-points."{ENGINE_GROUP}"]\n{name} = "{name}:Engine"\n'
    )


def _depend_on(repo: Path, *entries: str) -> None:
    profile = repo / "profile.yml"
    data = yaml.safe_load(profile.read_text(encoding="utf-8"))
    data.setdefault("dependencies", []).extend(entries)
    profile.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _validate(repo: Path) -> Result:
    return CliRunner().invoke(cli, ["validate", "--repo", str(repo)])


def test_a_sound_declaration_validates_without_a_container_call(
    repo: Path, child_processes: list[Any]
) -> None:
    _engine_source(_machine(repo) / "engines" / "tao", "tao")
    _declare(repo, "path: engines/tao", "requirement: pytao==0.4.1")

    result = _validate(repo)

    assert result.exit_code == 0, result.output
    assert "Profile is valid" in result.output
    assert child_processes == []


def test_a_missing_declared_path_is_refused_by_entry_with_a_remedy(
    repo: Path, child_processes: list[Any]
) -> None:
    _declare(repo, "path: engines/absent")

    result = _validate(repo)

    assert result.exit_code != 0
    text = f"{result.output}{result.exception}"
    assert "packages[0]" in text
    assert "'engines/absent' does not exist" in text
    assert "add the source directory at engines/absent" in text
    assert child_processes == []


def test_a_declared_wheel_unfit_for_the_va_image_is_refused(
    repo: Path, child_processes: list[Any]
) -> None:
    project = f"cp{IMAGE_PYTHON[0]}{IMAGE_PYTHON[1]}"
    name = f"eng-1.0-{project}-{project}-manylinux_2_17_x86_64.whl"
    wheels = _machine(repo) / "wheels"
    wheels.mkdir()
    (wheels / name).write_bytes(b"")
    _declare(repo, f"wheel: wheels/{name}")

    result = _validate(repo)

    assert result.exit_code != 0
    text = f"{result.output}{result.exception}"
    python = f"{VA_IMAGE_PYTHON[0]}.{VA_IMAGE_PYTHON[1]}"
    assert "packages[0]" in text
    assert f"does not fit the virtual-accelerator image (CPython {python}" in text
    assert f"build the wheel for CPython {python}" in text
    assert child_processes == []


def test_a_dependency_registering_an_engine_is_refused_toward_the_declaration(
    repo: Path, child_processes: list[Any]
) -> None:
    _engine_source(_machine(repo) / "engines" / "tao", "tao")
    _declare(repo, "path: engines/tao")
    _engine_source(repo / "pkgs" / "rogue", "rogue")
    _depend_on(repo, "./pkgs/rogue")

    result = _validate(repo)

    assert result.exit_code == 2, result.output
    assert "'./pkgs/rogue' (engine 'rogue')" in result.output
    assert f"facility/{DECLARATION_FILE}" in result.output
    assert child_processes == []


def test_with_nothing_declared_an_engine_dependency_is_not_judged(repo: Path) -> None:
    _engine_source(repo / "pkgs" / "rogue", "rogue")
    _depend_on(repo, "./pkgs/rogue")

    result = _validate(repo)

    assert result.exit_code == 0, result.output
