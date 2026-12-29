"""The host half of the archive job: how it is started, and how its answer is read.

The job runs in the virtual accelerator's image
(``osprey.simulation.archive_job``); the host only orchestrates it. What is
pinned here is the orchestration:

* the argv — one ``run`` of the job's service over the deployment's compose
  files plus the job's own, in the shape each compose provider takes;
* the answer — progress relayed as it arrives, the result returned, a job's
  refusal raised in the job's words, and an invocation that never answered
  raised with what to check;
* the image — a start builds the virtual accelerator's image before the first
  run, because it stages the store ahead of its own builds;
* the refusal of a render that holds no job, rather than a solve on the host.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli import phase_reporter
from osprey.deployment import archive_job as runner
from osprey.deployment import container_lifecycle
from osprey.deployment.archive_job import (
    ARCHIVE_JOB_SERVICE,
    ARCHIVE_PLOTS_SERVICE,
    ArchiveJobError,
    ArchiveJobInvocation,
    archive_job_argv,
    archive_job_compose_file,
    run_archive_job,
)
from osprey.deployment.compose_merge import MERGED_COMPOSE_FILENAME
from osprey.deployment.runtime_helper import ComposeProvider

REQUEST = {"op": "seed-base", "names": ["nominal"], "applied_at_s": None}
PLOTS = {
    "op": "session-plots",
    "names": ["nominal"],
    "scenarios": [],
    "applied_at": "x",
    "zone": None,
}

STORE_FRAGMENT = "build/services/mongodb"
JOB_FILE = "build/services/archive_job/docker-compose.yml"
STORE_FILE = f"{STORE_FRAGMENT}/docker-compose.yml"
VA_FILE = "build/services/virtual_accelerator/docker-compose.yml"

CONFIG: dict[str, Any] = {
    "build_dir": "./build",
    "deployed_services": ["mongodb", "virtual_accelerator"],
    "services": {
        "mongodb": {"path": "services/mongodb"},
        "virtual_accelerator": {"path": "services/virtual_accelerator"},
    },
}


def _repo(
    root: Path,
    *,
    job: bool = True,
    va: bool = True,
    va_image: str = "${OSPREY_VA_IMAGE:-demo-va:local}",
) -> Path:
    """A deployment repo holding the rendered store and job files.

    ``va`` also renders a virtual accelerator container, whose service builds
    the image; without it the deployment serves its simulator in process.
    """
    (root / STORE_FRAGMENT).mkdir(parents=True)
    (root / STORE_FILE).write_text("services:\n  mongodb:\n    image: mongo:8\n", encoding="utf-8")
    if va:
        (root / VA_FILE).parent.mkdir(parents=True)
        (root / VA_FILE).write_text(
            yaml.safe_dump(
                {
                    "services": {
                        "virtual-accelerator": {
                            "image": va_image,
                            "build": {"context": "./build/services/virtual_accelerator"},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
    if job:
        (root / JOB_FILE).parent.mkdir(parents=True)
        (root / JOB_FILE).write_text(
            yaml.safe_dump(
                {
                    "services": {
                        ARCHIVE_PLOTS_SERVICE: {"image": va_image, "network_mode": "none"},
                        ARCHIVE_JOB_SERVICE: {"image": va_image},
                    }
                }
            ),
            encoding="utf-8",
        )
    (root / "build" / "config.yml").write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    return root


# -- the argv ----------------------------------------------------------------------


def test_the_job_is_one_run_of_its_service_with_the_request_as_its_argument() -> None:
    argv = archive_job_argv(["docker", "compose", "-f", "a.yml"], REQUEST)

    assert argv[:4] == ["docker", "compose", "-f", "a.yml"]
    assert argv[4:-1] == ["run", "--rm", "--no-deps", "-T", ARCHIVE_JOB_SERVICE]
    assert json.loads(argv[-1]) == REQUEST


def test_the_plots_run_a_service_of_their_own() -> None:
    """The plots need no store and no network; the service that has neither runs them."""
    argv = archive_job_argv(["docker", "compose"], PLOTS)

    assert argv[2:-1] == ["run", "--rm", "--no-deps", "-T", ARCHIVE_PLOTS_SERVICE]
    assert runner.needs_store(REQUEST) and not runner.needs_store(PLOTS)
    assert runner.needs_store({"op": "rewrite-windows"})


def test_the_job_file_is_the_jobs_own_fragment(tmp_path: Path) -> None:
    repo = _repo(tmp_path)

    found = archive_job_compose_file(CONFIG, repo)

    assert found is not None
    assert Path(found) == Path(JOB_FILE)
    assert (repo / found).is_file()


def test_the_job_file_is_found_whatever_the_deployment_deploys(tmp_path: Path) -> None:
    """The build decided whether there is work for the job. A render that holds
    the file has a job, store or no store, container or none."""
    repo = _repo(tmp_path)

    for config in ({**CONFIG, "deployed_services": []}, {"build_dir": "./build"}):
        found = archive_job_compose_file(config, repo)
        assert found is not None and Path(found) == Path(JOB_FILE)


def test_a_render_without_the_job_has_none(tmp_path: Path) -> None:
    assert archive_job_compose_file(CONFIG, _repo(tmp_path, job=False)) is None


# -- the answer --------------------------------------------------------------------


def _fake_compose(tmp_path: Path, body: str) -> ArchiveJobInvocation:
    """An invocation whose "compose" is a script that answers as ``body`` says."""
    script = tmp_path / "compose.py"
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    return ArchiveJobInvocation((sys.executable, str(script)), {}, tmp_path)


def test_progress_is_relayed_and_the_result_returned(tmp_path: Path) -> None:
    invocation = _fake_compose(
        tmp_path,
        """
        import json, sys
        assert sys.argv[1:6] == ["run", "--rm", "--no-deps", "-T", "archive-job"], sys.argv
        request = json.loads(sys.argv[6])
        print("Container archive-job Creating", file=sys.stderr)
        print(json.dumps({"event": "progress", "documents": 10, "channels": 2}), flush=True)
        print("a line compose wrote on stdout", flush=True)
        print(json.dumps({"event": "progress", "documents": 20, "channels": 2}), flush=True)
        print(json.dumps({"event": "result", "documents": 20, "op": request["op"]}), flush=True)
        """,
    )
    seen: list[int] = []

    result = run_archive_job(
        invocation, REQUEST, on_progress=lambda event: seen.append(event["documents"])
    )

    assert result == {"documents": 20, "op": "seed-base"}
    assert seen == [10, 20]
    (spool,) = (tmp_path / "var" / "logs").glob("archive-job-seed-base-*.log")
    spooled = spool.read_text(encoding="utf-8")
    # Diagnostics, wherever they were printed, are kept; the answer is not noise.
    assert "Container archive-job Creating" in spooled
    assert "a line compose wrote on stdout" in spooled
    assert '"event"' not in spooled


def test_a_failing_progress_callback_does_not_cost_the_job(tmp_path: Path) -> None:
    invocation = _fake_compose(
        tmp_path,
        """
        import json
        print(json.dumps({"event": "progress", "documents": 1, "channels": 1}), flush=True)
        print(json.dumps({"event": "result", "documents": 1}), flush=True)
        """,
    )

    def _broken(event: Any) -> None:
        raise KeyError(f"a reporter's own bug on {event!r}")

    assert run_archive_job(invocation, REQUEST, on_progress=_broken) == {"documents": 1}


def test_a_refusal_by_the_job_is_raised_in_the_jobs_words(tmp_path: Path) -> None:
    invocation = _fake_compose(
        tmp_path,
        """
        import json, sys
        print(json.dumps({"event": "error", "kind": "ValueError",
                          "message": "Archiver event positioned by window fraction"}))
        sys.exit(1)
        """,
    )

    with pytest.raises(ValueError, match="^Archiver event positioned by window fraction$"):
        run_archive_job(invocation, REQUEST)


def test_a_failure_in_the_job_names_its_cause_and_where_the_output_went(tmp_path: Path) -> None:
    invocation = _fake_compose(
        tmp_path,
        """
        import json, sys
        print("Traceback (most recent call last): ...", file=sys.stderr)
        print(json.dumps({"event": "error", "kind": "RuntimeError",
                          "message": "GATE_A: engine pyorbit could not track"}))
        sys.exit(1)
        """,
    )

    with pytest.raises(RuntimeError, match="GATE_A: engine pyorbit could not track") as caught:
        run_archive_job(invocation, REQUEST)

    assert not isinstance(caught.value, ArchiveJobError)
    (spool,) = (tmp_path / "var" / "logs").glob("archive-job-*.log")
    assert str(spool) in str(caught.value)
    assert "Traceback" in spool.read_text(encoding="utf-8")


def test_a_job_that_could_not_be_started_says_what_to_check(tmp_path: Path) -> None:
    """Compose exits non-zero before the job ever answers: no image, no network,
    a deployment that is down. The error is the host's, with the remedy."""
    invocation = _fake_compose(
        tmp_path,
        """
        import sys
        print("Error response from daemon: No such image: demo-va:local", file=sys.stderr)
        sys.exit(125)
        """,
    )

    with pytest.raises(ArchiveJobError, match="exited 125 without an answer") as caught:
        run_archive_job(invocation, REQUEST)

    message = str(caught.value)
    assert "seed-base" in message
    assert "`osprey up`" in message
    assert "`osprey status`" in message
    (spool,) = (tmp_path / "var" / "logs").glob("archive-job-*.log")
    assert str(spool) in message


def test_a_job_that_ends_without_a_result_is_not_taken_for_a_success(tmp_path: Path) -> None:
    invocation = _fake_compose(
        tmp_path,
        """
        import json
        print(json.dumps({"event": "progress", "documents": 5, "channels": 1}))
        """,
    )

    with pytest.raises(ArchiveJobError, match="ended without a result"):
        run_archive_job(invocation, REQUEST)


def test_the_answer_is_read_under_verbose_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--verbose`` moves the diagnostics to the terminal; the result is still data."""
    monkeypatch.setattr(phase_reporter, "is_verbose", lambda: True)
    monkeypatch.setattr("osprey.deployment.subprocess_capture.is_verbose", lambda: True)
    invocation = _fake_compose(
        tmp_path,
        """
        import json
        print(json.dumps({"event": "result", "documents": 3}))
        """,
    )

    assert run_archive_job(invocation, REQUEST) == {"documents": 3}
    assert not (tmp_path / "var" / "logs").exists()


# -- a start's job -----------------------------------------------------------------


class _Recorded:
    """What a start's archive job ran, in order."""

    def __init__(self) -> None:
        self.builds: list[list[str]] = []
        self.jobs: list[tuple[list[str], dict[str, str]]] = []
        self.site_ca: list[str] = []
        self.images: dict[str, str] = {}
        self.outside_compose: list[bool] = []


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> _Recorded:
    """Record the image build and the job run of a start, running neither."""
    record = _Recorded()
    monkeypatch.delenv("OSPREY_PREBUILT_IMAGES", raising=False)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config=None: ["docker", "compose"]
    )
    monkeypatch.setattr(
        container_lifecycle, "run_image_build", lambda cmd, run: record.builds.append(list(cmd))
    )
    # The host holds no image yet, as on a first start.
    monkeypatch.setattr(
        container_lifecycle,
        "get_image_id",
        lambda runtime, image, env=None: record.images.get(image),
    )
    monkeypatch.setattr(
        container_lifecycle,
        "stage_service_site_ca",
        lambda config, files, root: record.site_ca.append("staged"),
    )
    monkeypatch.setattr(
        container_lifecycle,
        "clear_staged_service_site_ca",
        lambda files, root: record.site_ca.append("cleared"),
    )

    monkeypatch.setattr(
        "osprey.deployment.engine_image.build_va_image",
        lambda root, config, *, dev_mode: record.outside_compose.append(dev_mode) or "tag",
    )

    def _run(invocation: ArchiveJobInvocation, request: Any, *, on_progress: Any = None):
        del on_progress
        record.jobs.append((archive_job_argv(invocation.base_cmd, request), dict(invocation.env)))
        return {"documents": 0}

    monkeypatch.setattr(runner, "run_archive_job", _run)
    return record


def _deploy_job(
    repo: Path, env: dict[str, str] | None = None, provider: Any = None, dev_mode: bool = False
):
    files = [name for name in (STORE_FILE, VA_FILE) if (repo / name).is_file()]
    job = container_lifecycle._deploy_archive_job(
        dict(CONFIG), files, env or {}, repo, provider, dev_mode=dev_mode
    )
    assert job is not None
    return job


def test_a_start_runs_the_job_over_its_own_files_plus_the_jobs(
    tmp_path: Path, recorded: _Recorded
) -> None:
    repo = _repo(tmp_path)

    assert _deploy_job(repo)(REQUEST) == {"documents": 0}

    ((argv, env),) = recorded.jobs
    files = [argv[index + 1] for index, arg in enumerate(argv) if arg == "-f"]
    assert files[:3] == [str(repo / STORE_FILE), str(repo / VA_FILE), str(repo / JOB_FILE)]
    assert argv[argv.index("--project-directory") + 1] == str(repo)
    assert argv[argv.index("run") :][:5] == ["run", "--rm", "--no-deps", "-T", ARCHIVE_JOB_SERVICE]
    assert env["COMPOSE_PROJECT_NAME"]


def test_the_plots_run_over_the_jobs_file_alone(tmp_path: Path, recorded: _Recorded) -> None:
    """Nothing of the deployment has to be defined, let alone running, for a
    plot: the invocation names the job's file and the service with no network."""
    repo = _repo(tmp_path)

    _deploy_job(repo)(PLOTS)

    ((argv, _env),) = recorded.jobs
    files = [argv[index + 1] for index, arg in enumerate(argv) if arg == "-f"]
    assert [name for name in files if "/services/" in name] == [str(repo / JOB_FILE)]
    assert argv[argv.index("run") :][:5] == [
        "run",
        "--rm",
        "--no-deps",
        "-T",
        ARCHIVE_PLOTS_SERVICE,
    ]


def test_a_deployment_without_the_container_has_its_image_built_outside_compose(
    tmp_path: Path, recorded: _Recorded
) -> None:
    """The simulator served in process: no service of the render builds the
    image the job runs, so OSPREY builds it from the same recipe, once."""
    job = _deploy_job(_repo(tmp_path, va=False), dev_mode=True)

    job(PLOTS)
    job(PLOTS)

    assert recorded.builds == []
    assert recorded.outside_compose == [True]
    assert len(recorded.jobs) == 2


def test_an_image_the_host_holds_is_not_rebuilt_outside_compose(
    tmp_path: Path, recorded: _Recorded
) -> None:
    recorded.images["demo-va:local"] = "0123abcd"

    _deploy_job(_repo(tmp_path, va=False))(PLOTS)

    assert recorded.outside_compose == []
    assert len(recorded.jobs) == 1


def test_declared_engines_without_the_container_leave_the_image_to_the_build(
    tmp_path: Path, recorded: _Recorded
) -> None:
    """A deployment that declares engine packages has `osprey build` make its
    image and check it against the declaration. The job runs that image."""
    repo = _repo(tmp_path, va=False)
    (repo / "build" / "engine-packages.json").write_text("{}", encoding="utf-8")

    _deploy_job(repo)(PLOTS)

    assert recorded.builds == [] and recorded.outside_compose == []
    assert len(recorded.jobs) == 1


def test_on_podman_compose_the_job_rides_in_the_one_merged_document(
    tmp_path: Path, recorded: _Recorded
) -> None:
    """No podman-compose version takes ``--project-directory`` or several ``-f``:
    the job's service has to be in the merged file its ``run`` names."""
    repo = _repo(tmp_path)

    _deploy_job(repo, provider=ComposeProvider.PODMAN_COMPOSE)(REQUEST)

    ((argv, env),) = recorded.jobs
    assert "--project-directory" not in argv
    assert [arg for arg in argv if arg.endswith(".yml")] == [str(repo / MERGED_COMPOSE_FILENAME)]
    merged = yaml.safe_load((repo / MERGED_COMPOSE_FILENAME).read_text(encoding="utf-8"))
    assert {"mongodb", "virtual-accelerator", ARCHIVE_JOB_SERVICE} <= set(merged["services"])
    assert env["COMPOSE_PROJECT_DIR"] == str(repo)
    assert argv[argv.index("run") :][:5] == ["run", "--rm", "--no-deps", "-T", ARCHIVE_JOB_SERVICE]


def test_the_first_run_of_a_start_builds_the_image_the_job_runs(
    tmp_path: Path, recorded: _Recorded
) -> None:
    """A start stages the store ahead of its image builds, and the job runs the
    virtual accelerator's image: it is built before the first run, once."""
    job = _deploy_job(_repo(tmp_path))

    job(REQUEST)
    job(REQUEST)

    (build,) = recorded.builds
    assert build[-2:] == ["build", "virtual-accelerator"]
    assert recorded.site_ca == ["staged", "cleared"]
    assert len(recorded.jobs) == 2


def test_an_image_the_host_holds_is_run_as_it_is(tmp_path: Path, recorded: _Recorded) -> None:
    """Compose's own build-on-up builds a missing image and leaves a present one;
    the job's step ahead of it follows the same rule."""
    recorded.images["demo-va:local"] = "0123abcd"

    _deploy_job(_repo(tmp_path))(REQUEST)

    assert recorded.builds == []
    assert len(recorded.jobs) == 1


def test_a_dev_start_builds_the_image_even_when_the_host_holds_one(
    tmp_path: Path, recorded: _Recorded
) -> None:
    """--dev bakes the checkout into a fresh wheel on every start, and the job
    is part of that checkout: the image it runs has to be the one just built."""
    recorded.images["demo-va:local"] = "0123abcd"

    _deploy_job(_repo(tmp_path), dev_mode=True)(REQUEST)

    (build,) = recorded.builds
    assert build[-2:] == ["build", "virtual-accelerator"]


def test_a_prebuilt_host_builds_nothing(
    tmp_path: Path, recorded: _Recorded, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")

    _deploy_job(_repo(tmp_path))(REQUEST)

    assert recorded.builds == []
    assert len(recorded.jobs) == 1


def test_an_overridden_image_is_run_as_named_and_not_built(
    tmp_path: Path, recorded: _Recorded
) -> None:
    """``OSPREY_VA_IMAGE`` names another image: building the recipe under that
    name would overwrite it, so the job runs what the override names."""
    _deploy_job(_repo(tmp_path), env={"OSPREY_VA_IMAGE": "registry.example/va:pinned"})(REQUEST)

    assert recorded.builds == []
    assert len(recorded.jobs) == 1


def test_a_start_without_the_job_file_has_no_job(tmp_path: Path) -> None:
    repo = _repo(tmp_path, job=False)

    assert (
        container_lifecycle._deploy_archive_job(dict(CONFIG), [STORE_FILE], {}, repo, None) is None
    )


def test_the_engine_image_check_reads_the_jobs_image_line(tmp_path: Path) -> None:
    """The job runs the virtual accelerator's image, so a start that checks which
    image carries the declared engines has to see the job's file too."""
    repo = _repo(tmp_path)

    files = container_lifecycle._with_archive_job_file(CONFIG, [STORE_FILE, VA_FILE], repo)

    assert [Path(name) for name in files] == [Path(STORE_FILE), Path(VA_FILE), Path(JOB_FILE)]
    assert container_lifecycle._with_archive_job_file(
        CONFIG, [VA_FILE], _repo(tmp_path / "bare", job=False)
    ) == [VA_FILE]


# -- a built project's job (a host verb) ------------------------------------------------


@pytest.fixture
def docker_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        container_lifecycle, "_compose_provider", lambda config=None, **_: ComposeProvider.DOCKER_V2
    )


@pytest.mark.usefixtures("docker_host")
def test_a_built_projects_store_job_runs_over_the_as_built_files(
    tmp_path: Path, recorded: _Recorded
) -> None:
    repo = _repo(tmp_path)
    (repo / ".env").write_text("MONGO_ROOT_PASSWORD=minted\n", encoding="utf-8")
    recorded.images["demo-va:local"] = "0123abcd"

    job = container_lifecycle.project_archive_job(repo, CONFIG)
    assert recorded.jobs == [], "building the job must start nothing"
    assert job(REQUEST) == {"documents": 0}

    ((argv, _env),) = recorded.jobs
    files = [argv[index + 1] for index, arg in enumerate(argv) if arg == "-f"]
    assert str(repo / STORE_FILE) in files
    assert str(repo / VA_FILE) in files
    assert files.index(str(repo / JOB_FILE)) > files.index(str(repo / VA_FILE))
    assert argv[argv.index("--env-file") + 1] == str(repo / ".env")
    assert recorded.builds == []


@pytest.mark.usefixtures("docker_host")
def test_a_built_projects_plots_need_nothing_but_the_image(
    tmp_path: Path, recorded: _Recorded
) -> None:
    """A built project with nothing running and no image on the host yet: the
    image is built from the context the render staged, then the plots run over
    the job's file alone. No store, no network, no `.env`."""
    repo = _repo(tmp_path)

    container_lifecycle.project_archive_job(repo, CONFIG)(PLOTS)

    (build,) = recorded.builds
    assert build[-2:] == ["build", "virtual-accelerator"]
    ((argv, _env),) = recorded.jobs
    files = [argv[index + 1] for index, arg in enumerate(argv) if arg == "-f"]
    assert [name for name in files if "/services/" in name] == [str(repo / JOB_FILE)]
    assert "--env-file" not in argv
    assert ARCHIVE_PLOTS_SERVICE in argv


@pytest.mark.usefixtures("docker_host")
def test_a_render_without_the_job_is_refused_with_the_remedy(tmp_path: Path) -> None:
    """No job in the render means no way to reach the model's image. That is a
    refusal naming the rebuild, never a solve in this process."""
    repo = _repo(tmp_path, job=False)

    with pytest.raises(ArchiveJobError, match="holds no archive job") as caught:
        container_lifecycle.project_archive_job(repo, CONFIG)

    message = str(caught.value)
    assert "`osprey build`" in message
    assert "`osprey up`" in message


def test_the_plots_remedy_does_not_ask_for_a_running_deployment(tmp_path: Path) -> None:
    """The plots need the image, not the stack: an invocation that never answered
    names the image, and does not send the operator to start a deployment."""
    invocation = _fake_compose(tmp_path, "import sys; sys.exit(125)")

    with pytest.raises(ArchiveJobError, match="exited 125") as caught:
        run_archive_job(invocation, PLOTS)

    message = str(caught.value)
    assert "needs nothing of the deployment running" in message
    assert "osprey status" not in message


def test_a_build_that_failed_is_tried_again_by_the_next_run(
    tmp_path: Path, recorded: _Recorded, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session history's plots are rendered before the store is staged, and a
    failure there is only a warning. The seed that follows must not find the
    image marked built when it was not."""
    job = _deploy_job(_repo(tmp_path))

    def _fails(cmd: list[str], *args: Any) -> None:
        raise RuntimeError(f"the build of {cmd[-1]} failed")

    monkeypatch.setattr(container_lifecycle, "run_image_build", _fails)
    with pytest.raises(RuntimeError, match="virtual-accelerator failed"):
        job(REQUEST)
    assert recorded.jobs == []

    monkeypatch.setattr(
        container_lifecycle, "run_image_build", lambda cmd, run: recorded.builds.append(list(cmd))
    )
    job(REQUEST)

    assert len(recorded.builds) == 1
    assert len(recorded.jobs) == 1
    # The staged CA is given back by the failed build too.
    assert recorded.site_ca == ["staged", "cleared", "staged", "cleared"]
