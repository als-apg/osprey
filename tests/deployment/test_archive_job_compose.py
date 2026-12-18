"""The archive job's compose services: where they render, what they run on, and
why no start starts them.

The job (``osprey.simulation.archive_job``) does the work that takes the
deployment's model, so it runs the virtual accelerator's image and depends on
nothing else of the deployment. Its compose file is a fragment of its own:

* it is rendered wherever there is work for the job — a store the deployment
  runs, or a session history that declares a plot — whether or not a virtual
  accelerator container is deployed, and that is read from the facility's own
  simulator view, not from a config key;
* ``archive-plots`` needs the image and the render alone: no network, no store,
  nothing running. ``archive-job`` is rendered with the store and is handed
  what the archiver recorder is handed to reach it;
* the image line is the virtual accelerator's own, override and all, so the job
  and the machine it archives can never run different engines;
* the file is not one of the files a start hands to compose, which is what
  keeps ``up`` from starting a job on every compose provider — no
  ``profiles:``, which podman-compose versions disagree about.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.deployment import compose_generator
from osprey.deployment.archive_job import (
    ARCHIVE_JOB_SERVICE,
    ARCHIVE_PLOTS_SERVICE,
    archive_job_compose_file,
)
from osprey.deployment.compose_generator import (
    ARCHIVE_JOB_TEMPLATE_DIR,
    archive_job_rendered,
    declares_session_plots,
)
from tests._simulator_view import write_texture_view
from tests.deployment.test_compose_generator import _render_service_template

JOB_TEMPLATE = f"{ARCHIVE_JOB_TEMPLATE_DIR}/docker-compose.yml.j2"
RECORDER_TEMPLATE = "archiver_recorder/docker-compose.yml.j2"
VA_TEMPLATE = "virtual_accelerator/docker-compose.yml.j2"
STORE_TEMPLATE = "mongodb/docker-compose.yml.j2"

DEPLOYED = ["mongodb", "archiver_recorder", "virtual_accelerator"]

TEMPLATES = Path(compose_generator.__file__).resolve().parents[1] / "templates" / "services"
EXAMPLE_FACILITY = TEMPLATES.parent / "facilities" / "example"

CHANNEL = "SR:VAC:IP07:PRESSURE"


def _render(template: str = JOB_TEMPLATE, **overrides: Any) -> dict[str, Any]:
    overrides.setdefault("deployed_services", DEPLOYED)
    overrides.setdefault("connection_ca_bundles", [])
    return yaml.safe_load(_render_service_template(template, "proj-a", **overrides))


def _services(**overrides: Any) -> dict[str, Any]:
    return _render(**overrides)["services"]


def _job(**overrides: Any) -> dict[str, Any]:
    return _services(**overrides)[ARCHIVE_JOB_SERVICE]


def _plots(**overrides: Any) -> dict[str, Any]:
    return _services(**overrides)[ARCHIVE_PLOTS_SERVICE]


# -- what the services run on ---------------------------------------------------------


def test_both_services_run_the_virtual_accelerators_image() -> None:
    """One image line for the machine, its recorder and its archive job."""
    va = _render(VA_TEMPLATE)["services"]["virtual-accelerator"]["image"]
    recorder = _render(RECORDER_TEMPLATE)["services"]["archiver-recorder"]["image"]

    assert _job()["image"] == _plots()["image"] == va == recorder
    assert _job()["image"].startswith("${OSPREY_VA_IMAGE:-")


def test_a_configured_image_moves_the_job_with_the_machine() -> None:
    services = {"virtual_accelerator": {"port": 5064, "image": "registry.example/va:1"}}

    assert _plots(services=services)["image"] == "${OSPREY_VA_IMAGE:-registry.example/va:1}"


def test_the_image_is_named_without_a_virtual_accelerator_container() -> None:
    """A deployment that serves its simulator in process runs no such container.
    The job still names the image of that machine: OSPREY builds it for the job."""
    image = _plots(deployed_services=[], services={})["image"]

    assert image.startswith("${OSPREY_VA_IMAGE:-")
    assert image == _plots()["image"]


def test_the_job_builds_nothing_through_compose() -> None:
    """Two services building one tag race each other; the machine owns the build."""
    assert all("build" not in service for service in _services().values())


def test_the_request_is_an_argument_to_the_job_module() -> None:
    for service in _services().values():
        assert service["entrypoint"] == ["python", "-u", "-m", "osprey.simulation.archive_job"]
        assert "command" not in service
        assert service["restart"] == "no"
        # A fixed name would make two runs contend for it.
        assert "container_name" not in service


def test_the_plots_need_the_image_and_the_render_and_nothing_else() -> None:
    """No network, no store address, no password: a plot is read from the model.
    That is what lets it run with nothing of the deployment up."""
    plots = _plots()

    assert plots["network_mode"] == "none"
    assert "networks" not in plots
    assert plots["volumes"] == ["./build:/app/project/build:ro"]
    assert set(plots["environment"]) == {"CONFIG_FILE", "TZ"}
    assert plots["environment"]["CONFIG_FILE"] == "/app/project/build/config.yml"
    assert "env_file" not in plots and "depends_on" not in plots


def test_the_plots_service_is_all_a_deployment_without_the_store_renders() -> None:
    document = _render(deployed_services=["virtual_accelerator"])

    assert set(document["services"]) == {ARCHIVE_PLOTS_SERVICE}
    # Nothing in the file names a network, so running it creates none.
    assert "networks" not in document


def test_the_store_job_reaches_the_store_as_the_recorder_does() -> None:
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
    # The store's own alias, on the store's own network.
    store = _render(STORE_TEMPLATE)["services"]["mongodb"]
    assert "archiver-mongodb" in store["networks"]["osprey-network"]["aliases"]
    assert _job()["networks"] == ["osprey-network"]
    assert _job()["volumes"] == ["./build:/app/project/build:ro"]
    assert "env_file" not in _job()


def test_a_store_ca_bundle_is_mounted_where_the_config_names_it() -> None:
    bundles = ["/etc/ssl/site-ca.pem"]
    mount = {
        "type": "bind",
        "source": "/etc/ssl/site-ca.pem",
        "target": "/etc/ssl/site-ca.pem",
        "read_only": True,
    }

    assert mount in _job(connection_ca_bundles=bundles)["volumes"]
    # The plots open no store, so they are handed no CA for one.
    assert mount not in _plots(connection_ca_bundles=bundles)["volumes"]


def test_the_jobs_fragment_is_handed_the_stores_ca_bundles(tmp_path: Path) -> None:
    bundle = tmp_path / "ca.pem"
    bundle.write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    config = {"archiver": {"mongodb_archiver": {"host": "h", "tls": {"ca_bundle": str(bundle)}}}}

    assert compose_generator._connection_ca_bundles(config, "services/archive_job") == [str(bundle)]
    assert compose_generator._connection_ca_bundles(config, "services/mongodb") == []


def test_the_job_is_handed_what_the_machines_engines_read_from_the_host() -> None:
    """A host variable declared on the virtual accelerator's block is one its
    model's engines read. The job solves that model, so it is handed the same."""
    services = {"virtual_accelerator": {"port": 5064, "env": ["ENGINE_LICENSE"]}}

    for service in _services(services=services).values():
        assert service["environment"]["ENGINE_LICENSE"] == "${ENGINE_LICENSE}"
    assert "ENGINE_LICENSE" not in _plots()["environment"]


def test_no_service_declares_a_compose_profile() -> None:
    """Whether ``up`` skips a profiled service differs between podman-compose
    versions. The jobs are kept out of a start by their file, not by a profile."""
    assert all("profiles" not in service for service in _services().values())
    assert "profiles:" not in (TEMPLATES / JOB_TEMPLATE).read_text(encoding="utf-8")


def test_the_stores_own_fragment_does_not_define_the_job() -> None:
    """The store's ``docker-compose.yml`` is one of the files a start hands to
    compose. A job defined there would be started by ``up``."""
    assert set(_render(STORE_TEMPLATE)["services"]) == {"mongodb"}


# -- where there is work for the job ----------------------------------------------------

PLOT_SESSION = [
    {
        "slug": "burst-review",
        "title": "Reviewing the burst",
        "when": {"days_ago": 1, "time": "14:00:00"},
        "parts": [
            {
                "title": "The burst",
                "turns": [
                    {
                        "prompt": "Plot the pressure.",
                        "at_offset_s": 0,
                        "channels": [CHANNEL],
                        "steps": [{"answer": "It is in the gallery."}],
                        "artifacts": [
                            {
                                "slug": "pressure",
                                "form": "plot",
                                "title": "Pressure",
                                "source": "burst/plots/pressure.json",
                            }
                        ],
                    }
                ],
            }
        ],
    }
]


def _view(root: Path, scenarios: dict[str, Any] | None = None) -> Path:
    return write_texture_view(root, {CHANNEL: {"nominal": 1e-9}}, scenarios or {})


def test_a_declared_plot_is_read_from_the_facilitys_own_simulator_view() -> None:
    """The bundled example facility's ``demo-history`` scenario declares plots.
    Whether a deployment has that work is the facility's to say."""
    import osprey_facility.sessions as sessions

    raw = yaml.safe_load(
        (EXAMPLE_FACILITY / "simulation" / "scenarios" / "demo-history.yaml").read_text("utf-8")
    )["sessions"]
    forms = {
        artifact.form
        for session in sessions.parse_sessions(raw)
        for part in session.parts
        for turn in part.turns
        for artifact in turn.artifacts
    }
    assert "plot" in forms


def test_a_view_whose_sessions_hold_a_plot_declares_one(tmp_path: Path) -> None:
    view = _view(tmp_path, {"burst": {"sessions": PLOT_SESSION}})

    assert declares_session_plots(view) is True


def test_a_note_alone_is_no_work_for_the_job(tmp_path: Path) -> None:
    session = yaml.safe_load(yaml.safe_dump(PLOT_SESSION))
    session[0]["parts"][0]["turns"][0]["artifacts"][0]["form"] = "note"
    view = _view(tmp_path, {"burst": {"sessions": session}})

    assert declares_session_plots(view) is False


def test_a_render_without_a_view_or_without_sessions_declares_none(tmp_path: Path) -> None:
    assert declares_session_plots(tmp_path / "nowhere") is False
    assert declares_session_plots(_view(tmp_path, {"burst": {}})) is False


@pytest.mark.parametrize(
    ("deployed", "plots", "rendered"),
    [
        (["mongodb", "virtual_accelerator"], False, True),
        ([], True, True),
        (["virtual_accelerator"], True, True),
        (["virtual_accelerator"], False, False),
        ([], False, False),
    ],
    ids=["store", "plots-in-process", "plots-with-va", "va-alone", "nothing"],
)
def test_the_job_is_rendered_wherever_there_is_work_for_it(
    tmp_path: Path, deployed: list[str], plots: bool, rendered: bool
) -> None:
    """A store to seed, or a session history that declares a plot. Not the
    virtual accelerator container: the job depends on its image alone."""
    view = _view(tmp_path, {"burst": {"sessions": PLOT_SESSION}} if plots else {})

    assert archive_job_rendered({"deployed_services": deployed}, view) is rendered


def test_a_deployment_that_keeps_no_history_has_no_store_to_seed(tmp_path: Path) -> None:
    """A ``mongodb`` service beside ``archiver.type: no_archiver`` serves another
    database: no job is rendered for it, and the deploy stages and seeds nothing."""
    from osprey.deployment import container_lifecycle

    config = {"deployed_services": ["mongodb"], "archiver": {"type": "no_archiver"}}
    stored = {"deployed_services": ["mongodb"], "archiver": {"type": "mongodb_archiver"}}

    assert archive_job_rendered(config, _view(tmp_path, {})) is False
    assert container_lifecycle._archiver_store_deployed(config) is False
    assert container_lifecycle._archiver_store_deployed(stored) is True
    assert container_lifecycle._archiver_store_deployed({"deployed_services": ["mongodb"]}) is True


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo holding the job's and the store's templates, with its cwd at the root."""
    root = tmp_path / "repo"
    (root / "services").mkdir(parents=True)
    for name in (ARCHIVE_JOB_TEMPLATE_DIR, "mongodb"):
        shutil.copytree(TEMPLATES / name, root / "services" / name)
    for shared in TEMPLATES.glob("_*.j2"):
        shutil.copy(shared, root / "services" / shared.name)
    monkeypatch.chdir(root)
    return root


def _config(root: Path, deployed: list[str]) -> dict[str, Any]:
    return {
        "build_dir": "./build",
        "project_name": "proj-a",
        "project_root": str(root),
        "deployed_services": deployed,
        "services": {"mongodb": {"path": "services/mongodb"}},
        "deployment": {},
        "system": {"timezone": "UTC"},
    }


def test_a_build_renders_the_job_for_plots_without_a_store_or_a_container(repo: Path) -> None:
    """The simulator served in process, no stored archive, a plot declared: the
    render holds the job, with the plots service and no store service."""
    _view(repo / "build", {"burst": {"sessions": PLOT_SESSION}})
    config = _config(repo, [])

    rendered = compose_generator._render_archive_job(config)

    assert rendered is not None
    services = yaml.safe_load(Path(rendered).read_text(encoding="utf-8"))["services"]
    assert set(services) == {ARCHIVE_PLOTS_SERVICE}
    found = archive_job_compose_file(config, repo)
    assert found is not None and (repo / found).resolve() == Path(rendered).resolve()


def test_a_build_renders_both_services_for_a_deployment_that_runs_the_store(repo: Path) -> None:
    _view(repo / "build")

    rendered = compose_generator._render_archive_job(_config(repo, ["mongodb"]))

    assert rendered is not None
    services = yaml.safe_load(Path(rendered).read_text(encoding="utf-8"))["services"]
    assert set(services) == {ARCHIVE_PLOTS_SERVICE, ARCHIVE_JOB_SERVICE}


def test_a_build_renders_no_job_where_there_is_no_work_for_it(repo: Path) -> None:
    _view(repo / "build")
    config = _config(repo, [])

    assert compose_generator._render_archive_job(config) is None
    assert archive_job_compose_file(config, repo) is None
    assert not (repo / "build" / "services" / ARCHIVE_JOB_TEMPLATE_DIR).exists()


def test_no_start_is_handed_the_jobs_file(repo: Path) -> None:
    """``up`` runs over the files this lookup returns. The job's file is not one
    of them, so no ``up`` — docker's or podman's — can start a job."""
    _view(repo / "build", {"burst": {"sessions": PLOT_SESSION}})
    config = _config(repo, ["mongodb"])
    out_dir = os.path.join("build", "services", "mongodb")
    compose_generator.render_template("services/mongodb/docker-compose.yml.j2", config, out_dir)
    job_file = compose_generator._render_archive_job(config)
    assert job_file is not None

    files = compose_generator.find_existing_compose_files(
        config, ["mongodb"], quiet=True, base=repo
    )

    assert files, "the store's own fragment must still be found"
    assert Path(job_file).resolve() not in {(repo / name).resolve() for name in files}
    for name in files:
        defined = yaml.safe_load((repo / name).read_text(encoding="utf-8"))["services"]
        assert not {ARCHIVE_JOB_SERVICE, ARCHIVE_PLOTS_SERVICE} & set(defined)
    assert ARCHIVE_JOB_TEMPLATE_DIR not in compose_generator.derived_compose_dirs(config)
