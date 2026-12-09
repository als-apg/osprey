"""The archive job's compose service: what it runs on, and why no start starts it.

The job (``osprey.simulation.archive_job``) writes the archiver store's history
from the deployment's model, so it runs the virtual accelerator's image, on the
deployment's compose network, reading the render. Its service is rendered
beside the store's fragment into a compose file of its own:

* the image line is the virtual accelerator's own, override and all, so the job
  and the machine it archives can never run different engines;
* it is handed what the archiver recorder is handed to reach the store, and the
  render read-only, and nothing else;
* the file is not one of the files a start hands to compose, which is what
  keeps ``up`` from starting the service on every compose provider — no
  ``profiles:``, which podman-compose versions disagree about.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.deployment import compose_generator
from osprey.deployment.archive_job import (
    ARCHIVE_JOB_COMPOSE_FILENAME,
    ARCHIVE_JOB_SERVICE,
    archive_job_compose_file,
)
from tests.deployment.test_compose_generator import _render_service_template

JOB_TEMPLATE = f"mongodb/{ARCHIVE_JOB_COMPOSE_FILENAME}.j2"
RECORDER_TEMPLATE = "archiver_recorder/docker-compose.yml.j2"
VA_TEMPLATE = "virtual_accelerator/docker-compose.yml.j2"
STORE_TEMPLATE = "mongodb/docker-compose.yml.j2"

DEPLOYED = ["mongodb", "archiver_recorder", "virtual_accelerator"]

TEMPLATES = Path(compose_generator.__file__).resolve().parents[1] / "templates" / "services"


def _render(template: str = JOB_TEMPLATE, **overrides: Any) -> dict[str, Any]:
    overrides.setdefault("deployed_services", DEPLOYED)
    overrides.setdefault("connection_ca_bundles", [])
    return yaml.safe_load(_render_service_template(template, "proj-a", **overrides))


def _job(**overrides: Any) -> dict[str, Any]:
    return _render(**overrides)["services"][ARCHIVE_JOB_SERVICE]


def test_the_job_runs_the_virtual_accelerators_image() -> None:
    """One image line for the machine, its recorder and its archive job."""
    va = _render(VA_TEMPLATE)["services"]["virtual-accelerator"]["image"]
    recorder = _render(RECORDER_TEMPLATE)["services"]["archiver-recorder"]["image"]

    assert _job()["image"] == va == recorder
    assert _job()["image"].startswith("${OSPREY_VA_IMAGE:-")


def test_a_configured_image_moves_the_job_with_the_machine() -> None:
    services = {"virtual_accelerator": {"port": 5064, "image": "registry.example/va:1"}}

    assert _job(services=services)["image"] == "${OSPREY_VA_IMAGE:-registry.example/va:1}"


def test_without_a_co_deployed_machine_the_image_has_to_be_named() -> None:
    """Nothing in such a deploy builds the image, so the variable is required
    rather than defaulted to a tag nobody pushed."""
    image = _job(deployed_services=["mongodb", "archiver_recorder"])["image"]

    assert image.startswith("${OSPREY_VA_IMAGE:?")


def test_the_job_builds_nothing_of_its_own() -> None:
    """Two services building one tag race each other; the machine owns the build."""
    assert "build" not in _job()


def test_the_request_is_an_argument_to_the_job_module() -> None:
    job = _job()

    assert job["entrypoint"] == ["python", "-u", "-m", "osprey.simulation.archive_job"]
    assert "command" not in job
    assert job["restart"] == "no"


def test_every_run_is_a_container_of_its_own() -> None:
    """A fixed name would make two runs contend for it."""
    assert "container_name" not in _job()


def test_the_job_reaches_the_store_as_the_recorder_does() -> None:
    recorder = _render(RECORDER_TEMPLATE)["services"]["archiver-recorder"]["environment"]
    environment = _job()["environment"]

    for name in (
        "CONFIG_FILE",
        "OSPREY_ARCHIVER_MONGODB_HOST",
        "OSPREY_ARCHIVER_MONGODB_PORT",
        "MONGO_ROOT_PASSWORD",
    ):
        assert environment[name] == recorder[name], name
    assert environment["OSPREY_ARCHIVER_MONGODB_HOST"] == "archiver-mongodb"
    assert environment["CONFIG_FILE"] == "/app/project/build/config.yml"
    # The store's own alias, on the store's own network.
    store = _render(STORE_TEMPLATE)["services"]["mongodb"]
    assert "archiver-mongodb" in store["networks"]["osprey-network"]["aliases"]
    assert _job()["networks"] == ["osprey-network"]


def test_the_job_reads_the_render_and_nothing_else_of_the_repo() -> None:
    """``./build`` read-only, never the repo root: the root holds the secret files,
    and the scenario state outside the render travels in the request."""
    assert _job()["volumes"] == ["./build:/app/project/build:ro"]
    assert "env_file" not in _job()


def test_a_store_ca_bundle_is_mounted_where_the_config_names_it() -> None:
    volumes = _job(connection_ca_bundles=["/etc/ssl/site-ca.pem"])["volumes"]

    assert {
        "type": "bind",
        "source": "/etc/ssl/site-ca.pem",
        "target": "/etc/ssl/site-ca.pem",
        "read_only": True,
    } in volumes


def test_the_store_fragment_is_handed_the_stores_ca_bundles(tmp_path: Path) -> None:
    """The job is rendered from the store's context, so that context names the CA
    file ``archiver.mongodb_archiver.tls.ca_bundle`` states."""
    bundle = tmp_path / "ca.pem"
    bundle.write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    config = {"archiver": {"mongodb_archiver": {"host": "h", "tls": {"ca_bundle": str(bundle)}}}}

    assert compose_generator._connection_ca_bundles(config, "services/mongodb") == [str(bundle)]
    assert compose_generator._connection_ca_bundles(config, "services/postgresql") == []


def test_the_job_declares_no_compose_profile() -> None:
    """Whether ``up`` skips a profiled service differs between podman-compose
    versions. The job is kept out of a start by its file, not by a profile."""
    assert "profiles" not in _job()
    assert "profiles:" not in (TEMPLATES / JOB_TEMPLATE).read_text(encoding="utf-8")


def test_the_stores_own_fragment_does_not_define_the_job() -> None:
    """The store's ``docker-compose.yml`` is one of the files a start hands to
    compose. A job defined there would be started by ``up``."""
    assert set(_render(STORE_TEMPLATE)["services"]) == {"mongodb"}


@pytest.fixture
def rendered_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    """A repo whose build rendered the store's fragment directory as a build does."""
    import shutil

    repo = tmp_path / "repo"
    (repo / "services").mkdir(parents=True)
    shutil.copytree(TEMPLATES / "mongodb", repo / "services" / "mongodb")
    for shared in TEMPLATES.glob("_*.j2"):
        shutil.copy(shared, repo / "services" / shared.name)
    monkeypatch.chdir(repo)
    config: dict[str, Any] = {
        "build_dir": "./build",
        "project_name": "proj-a",
        "project_root": str(repo),
        "deployed_services": ["mongodb", "virtual_accelerator"],
        "services": {
            "mongodb": {"path": "services/mongodb"},
            "virtual_accelerator": {"path": "services/virtual_accelerator", "port": 5064},
        },
        "deployment": {},
        "system": {"timezone": "UTC"},
    }
    out_dir = repo / "build" / "services" / "mongodb"
    context = compose_generator.service_render_context(config, "services/mongodb", str(out_dir))
    context = compose_generator._inject_project_metadata(context)
    compose_generator.render_template(
        "services/mongodb/docker-compose.yml.j2", context, str(out_dir)
    )
    compose_generator.render_service_templates("services/mongodb", context, str(out_dir))
    return repo, config


def test_a_build_renders_the_job_beside_the_store(rendered_store) -> None:
    repo, config = rendered_store
    job_file = repo / "build" / "services" / "mongodb" / ARCHIVE_JOB_COMPOSE_FILENAME

    assert job_file.is_file()
    services = yaml.safe_load(job_file.read_text(encoding="utf-8"))["services"]
    assert set(services) == {ARCHIVE_JOB_SERVICE}
    found = archive_job_compose_file(config, repo)
    assert found is not None
    assert (repo / found).resolve() == job_file.resolve()


def test_no_start_is_handed_the_jobs_file(rendered_store) -> None:
    """``up`` runs over the files this lookup returns. The job's file is not one
    of them, so no ``up`` — docker's or podman's — can start the job."""
    repo, config = rendered_store

    files = compose_generator.find_existing_compose_files(
        config, config["deployed_services"], quiet=True, base=repo
    )

    assert files, "the store's own fragment must still be found"
    assert all(Path(name).name == "docker-compose.yml" for name in files)
    for name in files:
        defined = yaml.safe_load((repo / name).read_text(encoding="utf-8"))["services"]
        assert ARCHIVE_JOB_SERVICE not in defined


def test_the_job_is_handed_what_the_machines_engines_read_from_the_host() -> None:
    """A host variable declared on the virtual accelerator's block is one its
    model's engines read. The job solves that model, so it is handed the same."""
    services = {"virtual_accelerator": {"port": 5064, "env": ["ENGINE_LICENSE"]}}

    environment = _job(services=services)["environment"]

    assert environment["ENGINE_LICENSE"] == "${ENGINE_LICENSE}"
    assert "ENGINE_LICENSE" not in _job()["environment"]
