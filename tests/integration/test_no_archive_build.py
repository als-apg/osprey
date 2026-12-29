"""A served simulator whose profile states that the deployment keeps no history."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from osprey.deployment.compose_generator import archive_job_rendered, archiver_store_deployed
from osprey.deployment.staleness import BUILD_DIRNAME
from osprey_connectors import types
from tests._builds import init_project, run_build

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not hasattr(types, "NO_ARCHIVER"), reason="the floor has no such type yet"),
]

#: What the recorder, the store and the seed job are called where they are rendered.
ARCHIVE_PARTS = ("mongodb", "archiver_recorder", "archiver-recorder", "archiver-mongodb")


def _state_no_archive(repo: Path, *, type_: str | None, services: dict | None = None) -> None:
    """Drop the profile's ``va_archiver:`` block and state *type_* as the archiver."""
    path = repo / "profile.yml"
    profile = yaml.safe_load(path.read_text(encoding="utf-8"))
    profile.pop("va_archiver", None)
    config = profile.setdefault("config", {})
    for key in [key for key in config if str(key).startswith("archiver")]:
        del config[key]
    if type_ is not None:
        config["archiver.type"] = type_
    profile.setdefault("services", {}).update(services or {})
    path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")


def _rendered(repo: Path) -> dict:
    return yaml.safe_load((repo / BUILD_DIRNAME / "config.yml").read_text(encoding="utf-8"))


def test_a_served_simulator_with_no_archive_builds_without_store_recorder_or_seed_job(
    tmp_path: Path,
) -> None:
    repo = init_project(tmp_path, "demo", "plant")
    _state_no_archive(repo, type_="no_archiver")

    result = run_build(repo)

    assert result.exit_code == 0, result.output
    config = _rendered(repo)
    assert config["control_system"]["type"] == "virtual_accelerator"
    assert "virtual_accelerator" in config["deployed_services"]
    assert config["archiver"]["type"] == "no_archiver"
    assert "va_archiver" not in config
    for part in ARCHIVE_PARTS:
        assert part not in config["deployed_services"]
        assert part not in config["services"]
    assert not (repo / BUILD_DIRNAME / "services" / "mongodb").exists()
    assert archiver_store_deployed(config) is False
    assert archive_job_rendered(config, repo / BUILD_DIRNAME) is False


def test_without_the_stated_type_the_same_profile_is_refused_as_before(tmp_path: Path) -> None:
    repo = init_project(tmp_path, "demo", "plant")
    _state_no_archive(repo, type_=None)

    result = run_build(repo)

    assert result.exit_code != 0
    assert "mock" in result.output
    assert "no_archiver" in result.output


def test_a_database_service_beside_no_archive_is_kept_and_is_no_archive_store(
    tmp_path: Path,
) -> None:
    """The bundled ``mongodb`` template, declared by the profile for another database."""
    repo = init_project(tmp_path, "demo", "plant")
    database = {"template": "osprey.mongodb", "config": {"port_host": 27117, "username": "osprey"}}
    _state_no_archive(repo, type_="no_archiver", services={"mongodb": database})

    result = run_build(repo)

    assert result.exit_code == 0, result.output
    config = _rendered(repo)
    assert "mongodb" in config["deployed_services"]
    assert (repo / BUILD_DIRNAME / "services" / "mongodb" / "docker-compose.yml").is_file()
    assert "archiver_recorder" not in config["deployed_services"]
    assert archiver_store_deployed(config) is False
    assert archive_job_rendered(config, repo / BUILD_DIRNAME) is False
