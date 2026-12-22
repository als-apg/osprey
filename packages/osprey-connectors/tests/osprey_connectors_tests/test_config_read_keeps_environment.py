"""Reading a project's config does not touch ``os.environ``; loading the chain is explicit.

:func:`~osprey_connectors.config.load_project_config` is the reader library code
calls. It used to load the env chain of the working directory with override as a
side effect, so a caller reading one project's config got another directory's
chain in its environment. The chain is loaded by a process entry point, from the
directory it names (:func:`~osprey_connectors.config.load_project_dotenv`).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from osprey_connectors.config import load_project_config, load_project_dotenv
from osprey_connectors.dotenv import ENV_CHAIN_APPLIED_ENV

PROBE = "OSPREY_CONFIG_READ_ENV_PROBE"


@pytest.fixture(autouse=True)
def restored_environ(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Put ``os.environ`` back whole, so a leak fails one test, not the session."""
    monkeypatch.delenv(PROBE, raising=False)
    monkeypatch.delenv(ENV_CHAIN_APPLIED_ENV, raising=False)
    saved = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _chain(directory: Path, value: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ".env.shared").write_text(f"{PROBE}={value}\n", encoding="utf-8")
    return directory


def _config(project: Path) -> Path:
    path = project / "build" / "config.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"project_name: probe\nprobe: ${{{PROBE}}}\n", encoding="utf-8")
    return path


def test_reading_a_config_leaves_the_environment_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_chain(tmp_path / "cwd", "from-cwd"))
    project = _chain(tmp_path / "project", "from-project")
    before = dict(os.environ)

    load_project_config(_config(project))

    assert dict(os.environ) == before


def test_a_config_expands_against_the_chain_its_entry_point_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_chain(tmp_path / "cwd", "from-cwd"))
    project = _chain(tmp_path / "project", "from-project")

    load_project_dotenv(project)

    assert load_project_config(_config(project))["probe"] == "from-project"


def test_the_chain_comes_from_the_directory_named_not_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_chain(tmp_path / "cwd", "from-cwd"))

    load_project_dotenv(_chain(tmp_path / "project", "from-project"))

    assert os.environ[PROBE] == "from-project"


def test_naming_no_directory_reads_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(_chain(tmp_path / "cwd", "from-cwd"))

    load_project_dotenv()

    assert os.environ[PROBE] == "from-cwd"
