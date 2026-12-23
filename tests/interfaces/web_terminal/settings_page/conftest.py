"""Fixture renders for the settings page's server model, built once per run.

Two deployments are built for real, once per run and shared by every worker: a
copy of the run's stock ``demo`` build (its deployment render and its ``admin``
login render) and the checked-in two-person ``person_layer`` deployment with
one person file for ``alice`` (one approval choice set to
``skip``, one skill her access level does not carry). Each render the tests read
is copied out of its repo, and the repo is then deleted, so every test here
reads a render whose source tree is absent. Each worker reads its own copy.

The renders:

- ``regular``: the demo deployment's render.
- ``admin``: the demo ``admin`` login's render.
- ``person``: alice's render; ``person_login``: her access level's render.
- ``three_limits``: ``regular`` with a three-entry limits database.
- ``no_limits``: ``regular`` with its limits database file gone.
- ``no_channels``: a render with no channel database (``person_login``,
  hello-world, whose facility file lists no channel).

The owner-walk fixture deployment (:mod:`tests.fixtures.settings_walk`) is built
once per run too, and each worker serves its own copy: ``walk`` declares the
change-proposals service and ``walk_no_service`` does not. Each is checked to
open on the rows the walk stages first.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest

from tests._builds import BuiltProject, _built_once, copy_build, run_build
from tests.fixtures.settings_walk import Walk, build_walk, walk_rows

#: The person, the choice and the skill of the person fixture.
PERSON = "alice"
PERSON_CHOICE = "approval.tools.draft_concept"
PERSON_SKILL = "session-report"
PERSON_FILE_TEXT = f"config:\n  {PERSON_CHOICE}: skip\nskills:\n  - {PERSON_SKILL}\n"

#: The person-layer fixture and its project and access level.
PERSON_FIXTURE = Path(__file__).resolve().parents[3] / "cli" / "fixtures" / "person_layer"
PERSON_PROJECT = "pl"
PERSON_LEVEL = "readonly"

#: The render-relative limits database every fixture render names.
LIMITS_FILE = "data/channel_limits.json"

#: The three channels of the ``three_limits`` render.
THREE_LIMITS = {
    "SR:MAG:QF:01:CURRENT:SP": {"min_value": 0.0, "max_value": 120.0, "writable": True},
    "BR:MAG:HCM:01:CURRENT:SP": {
        "min_value": -6.0,
        "max_value": 6.0,
        "max_step": 0.5,
        "writable": True,
    },
    "LN:RF:KLY:01:PHASE:SP": {"writable": False},
}


@dataclass(frozen=True)
class FixtureRenders:
    """The fixture renders, and the repos they were built in (since deleted)."""

    regular: Path
    admin: Path
    person: Path
    person_login: Path
    three_limits: Path
    no_limits: Path
    no_channels: Path
    repos: tuple[Path, ...]


def _build(repo: Path) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OSPREY_CANOPY_PAYLOAD_CHECK", "0")
        result = run_build(repo)
    assert result.exit_code == 0, result.output


def _copy_render(render: Path, destination: Path, project: str) -> Path:
    """Copy one render, leaving out the login renders and image contexts it holds."""

    def skip(directory: str, names: list[str]) -> set[str]:
        if Path(directory) != render:
            return set()
        return {name for name in names if name == ".image" or name.startswith(f"{project}-")}

    shutil.copytree(render, destination, ignore=skip, symlinks=True)
    return destination


def _built_renders(stock_demo: Path, builds: Path) -> tuple[dict[str, Path], tuple[Path, ...]]:
    """Copy out the renders of a copy of *stock_demo* and of the person deployment, both deleted after.

    Returns:
        The renders by name, and the repos they were built in.
    """
    renders = builds / "renders"
    demo = copy_build(stock_demo, builds)
    built = {
        "regular": _copy_render(demo / "build", renders / "regular", "demo"),
        "admin": _copy_render(demo / "build" / "demo-admin", renders / "admin", "demo"),
    }

    person_repo = builds / PERSON_PROJECT
    shutil.copytree(PERSON_FIXTURE, person_repo)
    (person_repo / "users").mkdir()
    (person_repo / "users" / f"{PERSON}.yml").write_text(PERSON_FILE_TEXT, encoding="utf-8")
    _build(person_repo)
    build = person_repo / "build"
    built["person"] = _copy_render(
        build / f"{PERSON_PROJECT}-{PERSON}", renders / "person", PERSON_PROJECT
    )
    built["person_login"] = _copy_render(
        build / f"{PERSON_PROJECT}-{PERSON_LEVEL}", renders / "person-login", PERSON_PROJECT
    )

    shutil.rmtree(demo)
    shutil.rmtree(person_repo)
    return built, (demo, person_repo)


@pytest.fixture(scope="session")
def fixture_renders(
    tmp_path_factory: pytest.TempPathFactory, built_demo: BuiltProject
) -> FixtureRenders:
    """Every fixture render, built once per run, its source tree deleted, copied for this worker."""
    built, repos = _built_once(
        tmp_path_factory,
        "settings-page-builds",
        "settings-page-renders.pickle",
        partial(_built_renders, built_demo.repo),
    )
    renders = tmp_path_factory.mktemp("settings-page-renders")
    own = {
        name: Path(shutil.copytree(render, renders / render.name, symlinks=True))
        for name, render in built.items()
    }
    regular = own["regular"]

    three_limits = _copy_render(regular, renders / "three-limits", "demo")
    (three_limits / LIMITS_FILE).write_text(
        json.dumps({"_version": "4.0", **THREE_LIMITS}, indent=2), encoding="utf-8"
    )
    no_limits = _copy_render(regular, renders / "no-limits", "demo")
    (no_limits / LIMITS_FILE).unlink()

    return FixtureRenders(
        regular=regular,
        admin=own["admin"],
        person=own["person"],
        person_login=own["person_login"],
        three_limits=three_limits,
        no_limits=no_limits,
        no_channels=own["person_login"],
        repos=repos,
    )


def _walk(tmp_path_factory: pytest.TempPathFactory, name: str, *, service: bool) -> Walk:
    """The walk built once per run, copied into a directory of this worker's own."""
    built: Walk = _built_once(
        tmp_path_factory, name, f"{name}.pickle", lambda root: build_walk(root, service=service)
    )
    own = tmp_path_factory.mktemp(name)
    shutil.rmtree(own)
    shutil.copytree(built.root, own, symlinks=True)
    copied = build_walk(own, service=service)
    walk_rows(copied)
    return copied


@pytest.fixture(scope="session")
def walk(tmp_path_factory: pytest.TempPathFactory) -> Walk:
    """The owner-walk deployment with the change-proposals service declared."""
    return _walk(tmp_path_factory, "settings-walk", service=True)


@pytest.fixture(scope="session")
def walk_no_service(tmp_path_factory: pytest.TempPathFactory) -> Walk:
    """The owner-walk deployment without the change-proposals service."""
    return _walk(tmp_path_factory, "settings-walk-no-service", service=False)
