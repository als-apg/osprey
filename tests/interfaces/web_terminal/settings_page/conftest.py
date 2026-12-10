"""Fixture renders for the settings page's server model, built once per run.

Two deployments are built for real with the demo build helpers: the ``demo``
preset (its deployment render and its ``admin`` login render) and the checked-in
two-person ``person_layer`` deployment with one person file for ``alice`` (one
approval choice set to ``skip``, one skill her access level does not carry). Each
render the tests read is copied out of its repo, and the repo is then deleted, so
every test here reads a render whose source tree is absent.

The renders:

- ``regular``: the demo deployment's render.
- ``admin``: the demo ``admin`` login's render.
- ``person``: alice's render; ``person_login``: her access level's render.
- ``three_limits``: ``regular`` with a three-entry limits database.
- ``no_limits``: ``regular`` with its limits database file gone.
- ``no_channels``: a render with no channel database (``person_login``,
  hello-world, whose facility file lists no channel).

The owner-walk fixture deployment (:mod:`tests.fixtures.settings_walk`) is built
once per run too: ``walk`` declares the change-proposals service and
``walk_no_service`` does not. Each is checked on build to open on the rows the
walk stages first.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests._builds import init_project, run_build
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


@pytest.fixture(scope="session")
def fixture_renders(tmp_path_factory: pytest.TempPathFactory) -> FixtureRenders:
    """Every fixture render, built once per run, its source tree deleted."""
    builds = tmp_path_factory.mktemp("settings-page-builds")
    renders = tmp_path_factory.mktemp("settings-page-renders")

    demo = init_project(builds, "demo", "demo")
    _build(demo)
    regular = _copy_render(demo / "build", renders / "regular", "demo")
    admin = _copy_render(demo / "build" / "demo-admin", renders / "admin", "demo")

    person_repo = builds / PERSON_PROJECT
    shutil.copytree(PERSON_FIXTURE, person_repo)
    (person_repo / "users").mkdir()
    (person_repo / "users" / f"{PERSON}.yml").write_text(PERSON_FILE_TEXT, encoding="utf-8")
    _build(person_repo)
    build = person_repo / "build"
    person = _copy_render(build / f"{PERSON_PROJECT}-{PERSON}", renders / "person", PERSON_PROJECT)
    person_login = _copy_render(
        build / f"{PERSON_PROJECT}-{PERSON_LEVEL}", renders / "person-login", PERSON_PROJECT
    )

    three_limits = _copy_render(regular, renders / "three-limits", "demo")
    (three_limits / LIMITS_FILE).write_text(
        json.dumps({"_version": "4.0", **THREE_LIMITS}, indent=2), encoding="utf-8"
    )
    no_limits = _copy_render(regular, renders / "no-limits", "demo")
    (no_limits / LIMITS_FILE).unlink()

    shutil.rmtree(demo)
    shutil.rmtree(person_repo)
    return FixtureRenders(
        regular=regular,
        admin=admin,
        person=person,
        person_login=person_login,
        three_limits=three_limits,
        no_limits=no_limits,
        no_channels=person_login,
        repos=(demo, person_repo),
    )


@pytest.fixture(scope="session")
def walk(tmp_path_factory: pytest.TempPathFactory) -> Walk:
    """The owner-walk deployment with the change-proposals service declared."""
    built = build_walk(tmp_path_factory.mktemp("settings-walk"), service=True)
    walk_rows(built)
    return built


@pytest.fixture(scope="session")
def walk_no_service(tmp_path_factory: pytest.TempPathFactory) -> Walk:
    """The owner-walk deployment without the change-proposals service."""
    built = build_walk(tmp_path_factory.mktemp("settings-walk-no-service"), service=False)
    walk_rows(built)
    return built
