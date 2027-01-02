"""Tests for the unified Jobs API endpoints.

Canonical home for the Jobs API surface: GET /jobs, GET /jobs/{id} (status
and ?detail=summary|full), POST /jobs/{id}/{cancel,start,pause,resume}, PUT
/jobs/{id}/config, GET/PUT /jobs/current, and POST /optimizations (job
creation) — consolidated from the former test_api.py. Also owns the
optimization-summary (``?detail=summary`` result_summary population)
endpoint tests, moved from the former test_api_endpoints.py.
"""

import json
import logging
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import ANY, MagicMock, patch

import polars as pl
import pytest
import redis.exceptions
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from osprey_optimizer.api.dependencies import get_environment_registry, get_job_tracker
from osprey_optimizer.api.job_tracker import ACTIVE_JOB_KEY, JobEnd, JobMeta, JobTracker
from osprey_optimizer.api.main import app
from osprey_optimizer.api.optimization_lifecycle import draft_revision
from osprey_optimizer.models.api import EnvironmentInfo, JobResponse
from osprey_optimizer.models.config import OptimizationConfig, VariableOverride
from osprey_optimizer.models.enums import AlgorithmType, JobStatus, JobType
from osprey_optimizer.models.exceptions import MachineSettingsError
from osprey_optimizer.optimization.state import (
    get_optimization_reader,
    get_optimization_writer,
)
from osprey_optimizer.services.draft_resolution import draft_max_steps, draft_writes
from osprey_optimizer.utils.job_keys import (
    config_key,
    meta_key,
    state_prefix,
)
from osprey_optimizer.utils.redis_client import get_redis_client
from osprey_optimizer.utils.redis_state_store import CREATED_STATE_TTL_SECONDS
from osprey_optimizer.utils.serialization import deserialize_obj, serialize_obj

from ._fakes import MockEnvironment
from .conftest import make_snapshot

_INJECTOR = EnvironmentInfo(id="als_injector_sim", name="als_injector_sim", display_name="Injector")

_JOBS = "osprey_optimizer.api.routers.jobs"
_JS = "osprey_optimizer.api.job_status"
_OS = "osprey_optimizer.api.optimization_status"


def make_opt_reader(**overrides: object) -> MagicMock:
    """Return a configured optimization-reader mock; override only what varies.

    Defaults describe a RUNNING optimization with a 3-row frame and a MAXIMIZE
    objective. Keyword overrides map 1:1 to the reader getters (``status`` ->
    ``get_status`` etc.); pass ``None`` explicitly to null a field out.
    """
    defaults: dict[str, object] = {
        "status": JobStatus.RUNNING,
        "error_message": None,
        "last_results_path": None,
        "logs": "",
        "data": pl.DataFrame({"var1": [1.0, 2.0, 3.0], "obj": [0.5, 0.9, 0.7]}),
        "data_version": 0,
        "environment_name": "test_env",
        "objective_name": "obj",
        "variable_names": ["var1"],
        "variable_bounds": None,
        "total_evaluations": 0,
        "write_authorization": None,
        "start_notice": None,
        "interrupted_move": None,
        "available_snapshots": {
            "initial": {"var1": 0.0, "obj": 0.3},
            "target": {"obj": 1.0},
        },
        "objective_direction": "MAXIMIZE",
        "metadata": {
            "variables": {"var1": {"description": "Var 1", "units": "V", "step_size": 0.1}},
            "observables": {
                "obj": {
                    "description": "Observable 1",
                    "units": "mA",
                    "direction": "MAXIMIZE",
                    "target_value": 1.0,
                }
            },
        },
    }
    defaults.update(overrides)
    reader = MagicMock()
    for field, value in defaults.items():
        getattr(reader, f"get_{field}").return_value = value
    return reader


def job_meta(
    job_id: str = "test-job-id",
    status: JobStatus = JobStatus.RUNNING,
) -> JobMeta:
    """A tracker job-meta record, as ``JobTracker.get_job`` returns it."""
    return JobMeta(job_id=job_id, pid=1234, status=status, created_at=1712000000.0)


def corrupt_meta_error() -> ValidationError:
    """The real ValidationError a corrupt ``job:{id}:meta`` record parses into."""
    with pytest.raises(ValidationError) as exc:
        JobMeta.model_validate_json(json.dumps({"job_id": "corrupt-id", "status": "bogus"}))
    return exc.value


@contextmanager
def patched_control_seams(
    source: JobStatus, cas_ok: bool = False
) -> Generator[tuple[MagicMock, MagicMock]]:
    """Patch the pause/resume control seams, yielding ``(token_factory, writer)``.

    The writer reports *source* as the job's current status and *cas_ok* as the
    outcome of its compare-and-swap.
    """
    writer = MagicMock()
    writer.get_status.return_value = source
    writer.set_status_cas.return_value = cas_ok
    with (
        patch(f"{_JOBS}.get_cancellation_token") as token_f,
        patch(f"{_JOBS}.get_optimization_writer", return_value=writer),
    ):
        yield token_f, writer


@contextmanager
def patched_job_state(status: JobStatus, logs: str = "") -> Generator[MagicMock]:
    """Patch the job-status seam's ``get_optimization_reader`` with a reader serving
    *status* and *logs* (and no error message), yielding that reader."""
    reader = MagicMock()
    reader.get_status.return_value = status
    reader.get_logs.return_value = logs
    reader.get_error_message.return_value = None
    reader.get_write_authorization.return_value = None
    reader.get_start_notice.return_value = None
    reader.get_interrupted_move.return_value = None
    with patch(f"{_JS}.get_optimization_reader", return_value=reader):
        yield reader


def make_gate_config(**overrides: Any) -> OptimizationConfig:
    """A resolved single-variable config that passes the start gates."""
    config = OptimizationConfig(
        environment_revision="r1",
        environment_name="als_injector_sim",
        control_target="va",
        objective_name="obs1",
        variables=["var1"],
        variable_overrides={"var1": VariableOverride(min=0.0, max=10.0, step_size=0.1)},
        **overrides,
    )
    env = MockEnvironment()
    config.max_steps = draft_max_steps(config, env)
    config.writes = draft_writes(config, env)
    return config


@contextmanager
def created_job_client(
    job_id: str,
    config: OptimizationConfig,
    registry: MagicMock,
    *,
    spawn_seam: str = "osprey_optimizer.api.optimization_lifecycle.launch_job",
) -> Generator[tuple[TestClient, MagicMock]]:
    """Seed a real-Redis CREATED optimization job (meta + status + stored config)
    and yield ``(client, launch)`` —
    a client wired to that tracker and *registry*, plus the stubbed spawn seam
    (``launch_job``, or *spawn_seam* to run the real launch up to the spawn).
    Flushes on exit."""
    tracker = JobTracker()
    redis = tracker._get_redis()
    redis.flushdb()
    tracker.register_created_job(job_id)
    get_optimization_writer(job_id).set_status(JobStatus.CREATED)
    redis.set(config_key(job_id), config.model_dump_json())

    app.dependency_overrides[get_job_tracker] = lambda: tracker
    app.dependency_overrides[get_environment_registry] = lambda: registry
    try:
        with (
            patch(spawn_seam) as launch,
            TestClient(app) as test_client,
        ):
            yield test_client, launch
    finally:
        app.dependency_overrides.clear()
        redis.flushdb()


@pytest.fixture
def client(seam_redis_mock: MagicMock, mock_job_tracker: MagicMock) -> Generator[TestClient]:
    del seam_redis_mock  # wanted for the Redis it patches, not its value
    app.dependency_overrides[get_job_tracker] = lambda: mock_job_tracker
    with TestClient(app) as test_client:
        yield test_client


class TestListJobs:
    def test_no_active_job(self, client: TestClient, mock_job_tracker: MagicMock) -> None:
        mock_job_tracker.list_job_metas.return_value = []
        resp = client.get("/jobs")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_active_job(self, client: TestClient, mock_job_tracker: MagicMock) -> None:
        logs = "iteration 5\n"
        meta = job_meta()
        mock_job_tracker.list_job_metas.return_value = [meta]
        mock_job_tracker.get_job.return_value = meta

        with patched_job_state(JobStatus.RUNNING, logs):
            resp = client.get("/jobs")

        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["job_id"] == "test-job-id"
        assert data[0]["job_type"] == "optimization"
        assert data[0]["status"] == "running"
        assert data[0]["logs"] == logs
        # meta created_at 1712000000.0 rendered as UTC ISO-8601
        assert data[0]["created_at"] == "2024-04-01T19:33:20+00:00"

    def test_meta_with_empty_job_id_is_skipped(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        """A meta record with an empty job_id is silently skipped."""
        mock_job_tracker.list_job_metas.return_value = [job_meta(job_id="")]
        resp = client.get("/jobs")
        assert resp.status_code == 200
        assert resp.json() == []

    @pytest.mark.parametrize(
        "read_side_effect",
        [
            pytest.param(lambda job_id: None, id="missing-metadata"),
            pytest.param(corrupt_meta_error(), id="corrupt-metadata"),
        ],
    )
    def test_corrupt_or_missing_job_is_skipped(
        self, client: TestClient, mock_job_tracker: MagicMock, read_side_effect: object
    ) -> None:
        """A listed job whose per-job read finds the metadata gone (TTL race,
        regression guard for #40) or corrupt is skipped rather than erroring the
        whole listing."""
        mock_job_tracker.list_job_metas.return_value = [job_meta(job_id="job-x")]
        mock_job_tracker.get_job.side_effect = read_side_effect
        resp = client.get("/jobs")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_systemic_read_failure_returns_503(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        """A non-HTTPException from list_job_metas (e.g. redis down) maps to 503."""
        mock_job_tracker.list_job_metas.side_effect = redis.exceptions.ConnectionError("redis down")
        resp = client.get("/jobs")
        assert resp.status_code == 503
        assert "Failed to read job state" in resp.json()["detail"]
        assert "redis down" in resp.json()["detail"]


@pytest.mark.parametrize(
    "verb,suffix", [("get", ""), ("post", "/cancel")], ids=["get_status", "cancel"]
)
@pytest.mark.parametrize(
    ("read_side_effect", "expected_status", "detail_token"),
    [
        # An unknown job and one whose metadata expired out from under the read
        # (TTL race) are indistinguishable and share one 404 wording — the
        # dependency's single read is the only existence check.
        # (regression guard for #40)
        pytest.param(lambda job_id: None, 404, "Job test-job-id not found", id="metadata_missing"),
        pytest.param(corrupt_meta_error(), 500, "Corrupt job metadata", id="metadata_corrupt"),
    ],
)
def test_job_lookup_guards(
    client: TestClient,
    mock_job_tracker: MagicMock,
    verb: str,
    suffix: str,
    read_side_effect: object,
    expected_status: int,
    detail_token: str,
) -> None:
    """Both the status and cancel routes guard job lookup identically, through
    the require_job_meta dependency: missing metadata is a 404, corrupt a 500."""
    mock_job_tracker.get_job.side_effect = read_side_effect
    resp = getattr(client, verb)(f"/jobs/test-job-id{suffix}")
    assert resp.status_code == expected_status
    assert detail_token in resp.json()["detail"]


class TestGetJobStatus:
    def test_get_job(self, client: TestClient, mock_job_tracker: MagicMock) -> None:
        job_id, logs = "test-job-id", "running...\n"
        mock_job_tracker.get_job.return_value = job_meta(job_id)

        with patched_job_state(JobStatus.RUNNING, logs):
            resp = client.get(f"/jobs/{job_id}")

        assert resp.status_code == 200
        data = resp.json()
        assert data["job_id"] == job_id
        assert data["job_type"] == "optimization"
        assert data["status"] == "running"
        assert data["logs"] == logs

    def test_a_read_of_a_finished_job_writes_nothing(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        with patched_job_state(JobStatus.COMPLETED):
            resp = client.get("/jobs/test-job-id")

        assert resp.status_code == 200
        mock_job_tracker.end_job.assert_not_called()
        mock_job_tracker.expire_job.assert_not_called()

    @pytest.mark.usefixtures("mock_job_tracker")
    def test_returns_503_when_real_reader_hits_redis_error(
        self, client: TestClient, seam_redis_mock: MagicMock
    ) -> None:
        """Real OptimizationState propagates redis.exceptions.ConnectionError
        from get() through the jobs router wrapper, yielding 503."""
        seam_redis_mock.get.side_effect = redis.exceptions.ConnectionError("boom")
        resp = client.get("/jobs/test-job-id")

        assert resp.status_code == 503
        assert "Failed to read job state" in resp.json()["detail"]
        assert "boom" in resp.json()["detail"]

    @pytest.mark.usefixtures("mock_job_tracker")
    def test_running_job_returns_200_before_first_log_flush(
        self, client: TestClient, seam_redis_mock: MagicMock
    ) -> None:
        """Polling a freshly-launched job before its first log flush must return
        200 with empty logs — not 503.

        Repro: ``POST /scripts/{id}/run`` (and similarly for optimization) pre-
        initializes state with ``status=RUNNING`` but leaves the ``logs`` Redis
        key unset until the spawned process's first flush. In that window the
        state reader sees ``None`` for the ``logs`` key and raises ``TypeError``,
        which bubbles up as 503. Absent-key is a legitimate early-lifecycle
        state, not a Redis failure.
        """

        def _get_by_key(key: str) -> bytes | None:
            if key.endswith(":status"):
                return serialize_obj(JobStatus.RUNNING)
            # ``:logs`` and ``:error_message`` haven't been written yet
            return None

        seam_redis_mock.get.side_effect = _get_by_key

        resp = client.get("/jobs/test-job-id")

        assert resp.status_code == 200, resp.json()
        data = resp.json()
        assert data["status"] == "running"
        assert data["logs"] == ""
        assert data["error_message"] is None


class TestCancelJob:
    def test_cancelling_a_running_job_leaves_its_end_to_the_worker(
        self, client: TestClient, mock_job_tracker: MagicMock, seam_redis_mock: MagicMock
    ) -> None:
        """A running worker may be mid-write: the cancel marks the job CANCELLING
        and keeps the active slot, so nothing else can start until the worker
        has stopped and ends the job itself."""
        seam_redis_mock.get.return_value = serialize_obj(JobStatus.RUNNING)
        # CAS (Lua EVAL) wins: the status is still RUNNING when the swap runs.
        seam_redis_mock.register_script.return_value.return_value = 1
        with patch(f"{_JOBS}.read_job_status") as read_f:
            read_f.return_value = JobResponse(
                job_id="test-job-id", job_type=JobType.OPTIMIZATION, status=JobStatus.CANCELLING
            )
            resp = client.post("/jobs/test-job-id/cancel")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "cancelling"
        assert data["job_id"] == "test-job-id"
        script = seam_redis_mock.register_script.return_value
        swapped_to = [deserialize_obj(c.kwargs["args"][1]) for c in script.call_args_list]
        assert swapped_to == [JobStatus.CANCELLING]
        mock_job_tracker.end_job.assert_not_called()

    def test_cancelling_a_created_draft_ends_it(
        self, client: TestClient, mock_job_tracker: MagicMock, seam_redis_mock: MagicMock
    ) -> None:
        """A CREATED draft has no worker to end it, so the cancel does, in one step."""
        seam_redis_mock.get.return_value = serialize_obj(JobStatus.CREATED)
        mock_job_tracker.end_job.return_value = JobEnd.ENDED
        with patch(f"{_JOBS}.read_job_status") as read_f:
            read_f.return_value = JobResponse(
                job_id="test-job-id", job_type=JobType.OPTIMIZATION, status=JobStatus.CANCELLED
            )
            resp = client.post("/jobs/test-job-id/cancel")
        assert resp.status_code == 200
        seam_redis_mock.register_script.return_value.assert_not_called()
        mock_job_tracker.end_job.assert_called_once_with(
            "test-job-id", JobStatus.CANCELLED, None, expect=JobStatus.CREATED
        )

    # Footprint bounding is asserted in test_job_tracker.py; here the contract is only
    # that cancelling a draft ends it (see test_cancelling_a_created_draft_ends_it).

    @pytest.mark.parametrize(
        "terminal", [JobStatus.COMPLETED, JobStatus.ERROR, JobStatus.CANCELLED]
    )
    def test_cancel_rejects_terminal_job_with_409(
        self,
        client: TestClient,
        mock_job_tracker: MagicMock,
        seam_redis_mock: MagicMock,
        terminal: JobStatus,
    ) -> None:
        """Cancelling a finished job must 409, not overwrite its terminal outcome."""
        seam_redis_mock.get.return_value = serialize_obj(terminal)
        resp = client.post("/jobs/test-job-id/cancel")
        assert resp.status_code == 409
        assert terminal.value in resp.json()["detail"]
        mock_job_tracker.end_job.assert_not_called()

    @pytest.mark.parametrize("terminal", [JobStatus.COMPLETED, JobStatus.ERROR])
    def test_cancel_rechecks_status_before_write_and_409s_on_concurrent_completion(
        self,
        client: TestClient,
        mock_job_tracker: MagicMock,
        seam_redis_mock: MagicMock,
        terminal: JobStatus,
    ) -> None:
        """A job that goes terminal between the endpoint guard and the status
        write must 409, not have its terminal outcome overwritten with CANCELLED.

        The worker sets its own terminal status when a run ends. The endpoint
        guard read sees RUNNING, but ``cancel_with_reread`` re-reads just before
        the CAS and sees the worker's terminal status, so it aborts before the
        swap ever runs — no SET, no Lua EVAL, no end.
        """
        # First get_status() (endpoint guard) → RUNNING; second (re-check) → terminal.
        seam_redis_mock.get.side_effect = [
            serialize_obj(JobStatus.RUNNING),
            serialize_obj(terminal),
        ]
        resp = client.post("/jobs/test-job-id/cancel")
        assert resp.status_code == 409
        assert terminal.value in resp.json()["detail"]
        seam_redis_mock.set.assert_not_called()
        seam_redis_mock.register_script.return_value.assert_not_called()
        mock_job_tracker.end_job.assert_not_called()

    @pytest.mark.usefixtures("mock_job_tracker")
    def test_cancel_returns_500_when_real_writer_hits_redis_error(
        self, client: TestClient, seam_redis_mock: MagicMock
    ) -> None:
        """Real OptimizationState.set_status_cas propagates
        redis.exceptions.ConnectionError from the CAS Lua EVAL through the cancel
        wrapper, yielding 500."""
        seam_redis_mock.get.return_value = serialize_obj(JobStatus.RUNNING)
        seam_redis_mock.register_script.return_value.side_effect = redis.exceptions.ConnectionError(
            "boom"
        )
        resp = client.post("/jobs/test-job-id/cancel")

        assert resp.status_code == 500
        assert "boom" in resp.json()["detail"]

    @pytest.mark.usefixtures("redis_server", "no_channel_limits")
    def test_cancel_cas_loses_to_worker_terminal_write(self) -> None:
        """A5: status goes COMPLETED between the cancel op's initial read and its
        CAS. The CAS fails, the op 409s, and the final status stays COMPLETED."""
        tracker = JobTracker()
        redis = tracker._get_redis()
        redis.flushdb()

        job_id = "race-job"
        redis.set(meta_key(job_id), job_meta(job_id).model_dump_json())
        writer = get_optimization_writer(job_id)
        writer.set_status(JobStatus.RUNNING)

        # Patch the endpoint's *initial* read to return RUNNING once, while the
        # real Redis status is flipped COMPLETED before the CAS — deterministic
        # interleave, no sleeps. The CAS reads the real (COMPLETED) bytes.
        def racing_get_status(_self: object) -> JobStatus:
            # Worker reaches terminal in the gap between this read and the CAS.
            get_optimization_writer(job_id).set_status(JobStatus.COMPLETED)
            return JobStatus.RUNNING

        app.dependency_overrides[get_job_tracker] = lambda: tracker
        try:
            with (
                patch.object(type(writer), "get_status", racing_get_status),
                TestClient(app) as test_client,
            ):
                resp = test_client.post(f"/jobs/{job_id}/cancel")
            assert resp.status_code == 409, resp.json()
            raw_status = get_redis_client(binary=True).get(f"{state_prefix(job_id)}:status")
            assert raw_status is not None
            final = deserialize_obj(raw_status)
            assert final is JobStatus.COMPLETED
        finally:
            app.dependency_overrides.clear()
            redis.flushdb()


class TestStartJob:
    def test_start_dispatches_optimization(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        mock_job_tracker.get_job.return_value = job_meta()
        with (
            # This test targets only the type-based dispatch; start_gates coverage
            # (machine-check + drift) lives in test_start_gates.py and the 412
            # endpoint test below, so the config/gate seams are stubbed out here.
            patch(f"{_JOBS}.read_optimization_draft") as read_draft,
            patch(f"{_JOBS}.run_start_gates") as gates,
            patch(f"{_JOBS}.draft_revision", return_value="r"),
            patch(
                f"{_JOBS}.start_optimization_job",
                return_value=JobResponse(
                    job_id="test-job-id", job_type=JobType.OPTIMIZATION, status=JobStatus.RUNNING
                ),
            ) as start,
        ):
            # load_environment (unpatched here) really loads "als_injector_sim" for
            # the gate env; environment_config must be a real (empty) dict for that
            # construction to succeed, not the MagicMock the bare config double
            # would otherwise supply.
            config = MagicMock(
                environment_config={},
                environment_name="als_injector_sim",
                control_target="va",
                execution_mode=None,
            )
            read_draft.return_value = (config, "stored-json")
            resp = client.post("/jobs/test-job-id/start", params={"config_revision": "r"})
        assert resp.status_code == 200
        assert resp.json()["status"] == "running"
        assert resp.json()["job_id"] == "test-job-id"
        gates.assert_called_once_with(
            config,
            ANY,
            ANY,
            env_name="als_injector_sim",
            target="va",
            override_unhealthy=False,
        )
        # The start runs on the config it gated and the exact stored JSON it read.
        start.assert_called_once_with(
            "test-job-id", mock_job_tracker, config, "stored-json", environment=ANY, owner=None
        )
        assert start.call_args.kwargs["environment"].name == "als_injector_sim"

    @pytest.mark.usefixtures("mock_job_tracker")
    def test_start_missing_job_404(self, client: TestClient) -> None:
        no_config = MagicMock()
        no_config.get.return_value = None
        with patch(
            "osprey_optimizer.api.job_control._redis_client.get_redis_client",
            return_value=no_config,
        ):
            resp = client.post("/jobs/missing/start", params={"config_revision": "r"})
        assert resp.status_code == 404
        assert "No stored config" in resp.json()["detail"]

    @pytest.mark.parametrize("missing", ["control_target", "environment_name"])
    def test_start_without_a_target_or_environment_is_refused(
        self, client: TestClient, mock_job_tracker: MagicMock, missing: str
    ) -> None:
        """A run never lands on a machine nobody named: 409 before any guard runs."""
        mock_job_tracker.get_job.return_value = job_meta()
        config = make_gate_config().model_copy(update={missing: None})
        with (
            patch(
                f"{_JOBS}.read_optimization_draft",
                return_value=(config, config.model_dump_json()),
            ),
            patch(f"{_JOBS}.start_optimization_job") as start,
        ):
            resp = client.post(
                "/jobs/test-job-id/start", params={"config_revision": draft_revision(config)}
            )
        assert resp.status_code == 409
        assert "control_target" in resp.json()["detail"]
        start.assert_not_called()

    def test_start_without_a_revision_is_unprocessable(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        """``config_revision`` is a required query parameter: FastAPI answers 422."""
        mock_job_tracker.get_job.return_value = job_meta()
        with patch(f"{_JOBS}.start_optimization_job") as start:
            resp = client.post("/jobs/test-job-id/start")
        assert resp.status_code == 422
        assert resp.json()["detail"][0]["loc"] == ["query", "config_revision"]
        start.assert_not_called()

    def test_a_stale_start_runs_no_gate(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        """The revision is checked before the environment is loaded and the start
        gates read the machine: a stale start reaches neither."""
        mock_job_tracker.get_job.return_value = job_meta()
        config = make_gate_config()
        with (
            patch(
                f"{_JOBS}.read_optimization_draft",
                return_value=(config, config.model_dump_json()),
            ),
            patch(f"{_JOBS}.load_run_environment") as load,
            patch(f"{_JOBS}.run_start_gates") as gates,
            patch(f"{_JOBS}.start_optimization_job") as start,
        ):
            resp = client.post("/jobs/test-job-id/start", params={"config_revision": "stale"})
        assert resp.status_code == 409, resp.text
        assert "changed since it was shown" in resp.json()["detail"]
        load.assert_not_called()
        gates.assert_not_called()
        start.assert_not_called()

    @pytest.mark.usefixtures("redis_server", "no_channel_limits")
    def test_start_runs_only_the_revision_the_config_read_showed(self) -> None:
        """End to end on Redis: the revision GET /config sends is the one start
        takes; a draft edited since is refused with 409, and its new revision starts."""
        job_id = "revision-job"
        registry = MagicMock()
        registry.list_environments.return_value = [_INJECTOR]
        registry.load_environment.return_value = MockEnvironment()
        registry.get_revision.return_value = "r1"
        registry.snapshot.return_value = make_snapshot("als_injector_sim")
        draft = make_gate_config()
        with (
            patch(f"{_JOBS}.run_start_gates"),
            created_job_client(job_id, draft, registry) as (test_client, launch),
        ):
            stale = test_client.get(f"/jobs/{job_id}/config").headers["X-Config-Revision"]
            assert stale == draft_revision(draft)

            edit = draft.model_copy(update={"n_iterations": draft.n_iterations + 1})
            put = test_client.put(f"/jobs/{job_id}/config", json=edit.model_dump(mode="json"))
            assert put.status_code == 200, put.text

            resp = test_client.post(f"/jobs/{job_id}/start", params={"config_revision": stale})
            assert resp.status_code == 409, resp.text
            assert "changed since it was shown" in resp.json()["detail"]
            launch.assert_not_called()

            shown = test_client.get(f"/jobs/{job_id}/config")
            current = shown.headers["X-Config-Revision"]
            assert current != stale
            assert shown.json()["n_iterations"] == edit.n_iterations
            resp = test_client.post(f"/jobs/{job_id}/start", params={"config_revision": current})
            assert resp.status_code == 200, resp.text
            launch.assert_called_once()
            assert launch.call_args.kwargs["config_json"] == JobTracker()._get_redis().get(
                config_key(job_id)
            )

    @pytest.mark.usefixtures("redis_server", "no_channel_limits")
    @pytest.mark.parametrize("edit_wins", [True, False], ids=["edit_first", "start_first"])
    def test_an_edit_during_a_start_either_wins_or_is_refused(
        self, edit_wins: bool, tmp_path: Path
    ) -> None:
        """An edit landing while the start is in its gates: exactly one of the two
        succeeds, and the stored config is the one that runs (or stays a draft)."""
        job_id = "edit-race-job"
        registry = MagicMock()
        registry.list_environments.return_value = [_INJECTOR]
        registry.load_environment.return_value = MockEnvironment()
        registry.get_revision.return_value = "r1"
        draft = make_gate_config()
        edit = draft.model_copy(update={"n_iterations": draft.n_iterations + 1})
        edits: list[int] = []

        with created_job_client(
            job_id, draft, registry, spawn_seam="osprey_optimizer.api.job_control.multiprocessing"
        ) as (test_client, mp):

            def put_edit() -> None:
                edits.append(
                    test_client.put(
                        f"/jobs/{job_id}/config", json=edit.model_dump(mode="json")
                    ).status_code
                )

            def start_gates(*_: object, **__: object) -> None:
                if edit_wins:
                    put_edit()

            with (
                patch(f"{_JOBS}.run_start_gates", side_effect=start_gates),
                patch(
                    "osprey_optimizer.api.optimization_lifecycle.initialize_results_dir",
                    return_value=tmp_path,
                ),
                patch("osprey_optimizer.api.job_control._start_launch_keep_alive"),
                patch("osprey_optimizer.api.job_control._start_worker_watch"),
            ):
                resp = test_client.post(
                    f"/jobs/{job_id}/start", params={"config_revision": draft_revision(draft)}
                )
            if not edit_wins:
                put_edit()

            spawn = mp.get_context.return_value.Process
            stored = OptimizationConfig.model_validate_json(
                JobTracker()._get_redis().get(config_key(job_id))
            )
            status = get_optimization_reader(job_id).get_status()
            if edit_wins:
                assert (resp.status_code, edits) == (409, [200]), resp.text
                assert "changed since it was shown" in resp.json()["detail"]
                spawn.assert_not_called()
                assert stored.n_iterations == edit.n_iterations
                assert status is JobStatus.CREATED
                assert JobTracker().get_job(job_id).status is JobStatus.CREATED
                assert JobTracker().get_active_job() is None
            else:
                assert (resp.status_code, edits) == (200, [409]), resp.text
                spawn.assert_called_once()
                assert spawn.call_args.kwargs["args"][1] == stored.model_dump()
                assert stored == draft
                assert status is JobStatus.RUNNING

    @pytest.mark.usefixtures("redis_server", "no_channel_limits")
    def test_a_cancel_during_a_start_wins_and_nothing_runs(self, tmp_path: Path) -> None:
        """A cancel landing while the start is in its gates: the start answers
        409, the draft stays CANCELLED, and no worker is spawned."""
        job_id = "cancel-race-job"
        registry = MagicMock()
        registry.load_environment.return_value = MockEnvironment()
        registry.get_revision.return_value = "r1"
        draft = make_gate_config()
        cancels: list[int] = []

        with created_job_client(
            job_id, draft, registry, spawn_seam="osprey_optimizer.api.job_control.multiprocessing"
        ) as (test_client, mp):

            def start_gates(*_: object, **__: object) -> None:
                cancels.append(test_client.post(f"/jobs/{job_id}/cancel").status_code)

            with (
                patch(f"{_JOBS}.run_start_gates", side_effect=start_gates),
                patch(
                    "osprey_optimizer.api.optimization_lifecycle.initialize_results_dir",
                    return_value=tmp_path,
                ),
            ):
                resp = test_client.post(
                    f"/jobs/{job_id}/start", params={"config_revision": draft_revision(draft)}
                )

            assert cancels == [200]
            assert resp.status_code == 409, resp.text
            mp.get_context.return_value.Process.assert_not_called()
            assert get_optimization_reader(job_id).get_status() is JobStatus.CANCELLED
            assert JobTracker().get_job(job_id).status is JobStatus.COMPLETED
            assert JobTracker().get_active_job() is None

    @pytest.mark.usefixtures("redis_server", "no_channel_limits")
    def test_contended_start_preserves_created_job_then_succeeds(self) -> None:
        """A1/A2: with the slot occupied, starting a CREATED job 409s and leaves
        it intact; once the slot frees, the same start succeeds."""
        real_tracker = JobTracker()
        redis = real_tracker._get_redis()
        redis.flushdb()

        # Occupy the slot with a foreign RUNNING job.
        redis.set(ACTIVE_JOB_KEY, "holder")
        redis.set(meta_key("holder"), job_meta("holder").model_dump_json())

        # Register a real CREATED optimization job: meta + status + stored config.
        created = "created-opt"
        real_tracker.register_created_job(created)
        get_optimization_writer(created).set_status(JobStatus.CREATED)
        config = OptimizationConfig(
            environment_name="als_injector_sim",
            control_target="va",
            objective_name="charge_gtl",
        )
        redis.set(config_key(created), config.model_dump_json())

        app.dependency_overrides[get_job_tracker] = lambda: real_tracker
        try:
            # This test targets slot-contention semantics, not the start-gates
            # precondition, and the config above is deliberately an unresolved
            # draft (no variables/overrides) -- stub the gate out so it doesn't
            # 409 for a reason unrelated to this test's contention scenario.
            with patch(f"{_JOBS}.run_start_gates"), TestClient(app) as test_client:
                revision = {"config_revision": draft_revision(config)}
                resp = test_client.post(f"/jobs/{created}/start", params=revision)
                assert resp.status_code == 409, resp.json()

                get_resp = test_client.get(f"/jobs/{created}")
                assert get_resp.status_code == 200, get_resp.json()
                assert get_resp.json()["status"] == "created"
                # All three key families still present.
                assert redis.exists(meta_key(created))
                assert redis.exists(config_key(created))
                assert redis.exists(f"job:{created}:state:status")

                redis.delete(ACTIVE_JOB_KEY)
                redis.delete(meta_key("holder"))
                resp2 = test_client.post(f"/jobs/{created}/start", params=revision)
                assert resp2.status_code == 200, resp2.json()
                assert resp2.json()["status"] == "running"
        finally:
            app.dependency_overrides.clear()
            redis.flushdb()

    @pytest.mark.usefixtures("redis_server", "no_channel_limits")
    def test_start_412_on_machine_check_failure_leaves_job_created_and_no_spawn(self) -> None:
        """A machine-settings failure at start must 412, never mutate job state
        (status stays CREATED), and never reach the spawn seam (launch_job)."""
        job_id = "gate-fail-job"

        def _refuse() -> None:
            raise MachineSettingsError("no", failures=["GATE:A: locked out"])

        env = MockEnvironment()
        env.check_machine_settings = _refuse  # type: ignore[method-assign]
        registry = MagicMock()
        registry.load_environment.return_value = env
        registry.get_revision.return_value = "r1"

        config = make_gate_config()
        with created_job_client(job_id, config, registry) as (test_client, launch):
            resp = test_client.post(
                f"/jobs/{job_id}/start", params={"config_revision": draft_revision(config)}
            )

            assert resp.status_code == 412, resp.json()
            assert "GATE:A" in resp.json()["detail"]
            launch.assert_not_called()
            assert get_optimization_reader(job_id).get_status() is JobStatus.CREATED

    @pytest.mark.usefixtures("redis_server", "no_channel_limits")
    def test_start_builds_gate_env_with_job_environment_config(self) -> None:
        """The gate env is loaded with the job's stored ``environment_config``,
        not an empty dict -- matching what draft resolution and the worker
        itself use it for (regression guard for the start-gate/resolution/worker
        env mismatch)."""
        job_id = "gate-env-config-job"
        env_config = {"sim_seed": 7}
        registry = MagicMock()
        registry.load_environment.return_value = MockEnvironment()
        registry.get_revision.return_value = "r1"

        config = make_gate_config(environment_config=env_config)
        with created_job_client(job_id, config, registry) as (test_client, _):
            test_client.post(
                f"/jobs/{job_id}/start", params={"config_revision": draft_revision(config)}
            )

        # The job's target rides into the gate environment beside its own config.
        registry.load_environment.assert_called_once_with(
            "als_injector_sim", {**env_config, "control_target": "va", "execution_mode": None}
        )


class TestPauseResumeOnJobs:
    def test_pause_optimization_ok(self, client: TestClient, mock_job_tracker: MagicMock) -> None:
        mock_job_tracker.get_job.return_value = job_meta()
        with (
            patched_control_seams(JobStatus.RUNNING, cas_ok=True) as (token_f, writer),
            patch(f"{_JOBS}.read_job_status") as read_f,
        ):
            read_f.return_value = JobResponse(
                job_id="test-job-id", job_type=JobType.OPTIMIZATION, status=JobStatus.PAUSED
            )
            resp = client.post("/jobs/test-job-id/pause")
        assert resp.status_code == 200
        assert resp.json()["status"] == "paused"
        token_f.return_value.pause.assert_called_once()
        writer.set_status_cas.assert_called_once_with(JobStatus.RUNNING, JobStatus.PAUSED)

    def test_resume_optimization_ok(self, client: TestClient, mock_job_tracker: MagicMock) -> None:
        mock_job_tracker.get_job.return_value = job_meta()
        with (
            patched_control_seams(JobStatus.PAUSED, cas_ok=True) as (token_f, writer),
            patch(f"{_JOBS}.read_job_status") as read_f,
        ):
            read_f.return_value = JobResponse(
                job_id="test-job-id", job_type=JobType.OPTIMIZATION, status=JobStatus.RUNNING
            )
            resp = client.post("/jobs/test-job-id/resume")
        assert resp.status_code == 200
        assert resp.json()["status"] == "running"
        token_f.return_value.resume.assert_called_once()
        writer.set_status_cas.assert_called_once_with(JobStatus.PAUSED, JobStatus.RUNNING)

    @pytest.mark.parametrize("endpoint", ["pause", "resume"])
    def test_pause_resume_not_found_returns_404(
        self, client: TestClient, mock_job_tracker: MagicMock, endpoint: str
    ) -> None:
        """require_job_meta raises 404 when the job does not exist."""
        mock_job_tracker.get_job.return_value = None
        resp = client.post(f"/jobs/missing-job/{endpoint}")
        assert resp.status_code == 404
        assert "missing-job not found" in resp.json()["detail"]

    def test_internal_failure_maps_to_500(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        """A non-HTTPException inside _control_action (e.g. backend down) maps to 500."""
        mock_job_tracker.get_job.return_value = job_meta()
        with patch(
            f"{_JOBS}.get_optimization_writer",
            side_effect=redis.exceptions.ConnectionError("backend boom"),
        ):
            resp = client.post("/jobs/test-job-id/pause")
        assert resp.status_code == 500
        assert "backend boom" in resp.json()["detail"]

    @pytest.mark.usefixtures("redis_server", "no_channel_limits")
    @pytest.mark.parametrize("action", ["pause", "resume"])
    def test_a_refused_pause_or_resume_leaves_a_draft_no_cancel_key(self, action: str) -> None:
        """The token is built only once the CAS commits: a draft owns no cancel
        key, which would outlive its TTL."""
        job_id = "control-draft"
        with created_job_client(job_id, make_gate_config(), MagicMock()) as (test_client, _):
            resp = test_client.post(f"/jobs/{job_id}/{action}")
            assert resp.status_code == 409, resp.text
            assert not JobTracker()._get_redis().exists(f"job:{job_id}:cancel")

    @pytest.mark.parametrize(
        "source",
        [JobStatus.CREATED, JobStatus.PAUSED, JobStatus.SUBMITTED],
    )
    def test_pause_rejects_non_running_source(
        self, client: TestClient, mock_job_tracker: MagicMock, source: JobStatus
    ) -> None:
        """pause is only legal from RUNNING; any other non-terminal source 409s
        and does not write status."""
        mock_job_tracker.get_job.return_value = job_meta()
        with patched_control_seams(source) as (token_f, writer):
            resp = client.post("/jobs/test-job-id/pause")
        assert resp.status_code == 409
        assert source.value in resp.json()["detail"]
        writer.set_status.assert_not_called()
        token_f.return_value.pause.assert_not_called()

    @pytest.mark.parametrize(
        "source",
        [JobStatus.CREATED, JobStatus.RUNNING, JobStatus.SUBMITTED],
    )
    def test_resume_rejects_non_paused_source(
        self, client: TestClient, mock_job_tracker: MagicMock, source: JobStatus
    ) -> None:
        """resume is only legal from PAUSED; a non-paused running job 409s."""
        mock_job_tracker.get_job.return_value = job_meta()
        with patched_control_seams(source) as (token_f, writer):
            resp = client.post("/jobs/test-job-id/resume")
        assert resp.status_code == 409
        assert source.value in resp.json()["detail"]
        writer.set_status.assert_not_called()
        token_f.return_value.resume.assert_not_called()


class TestGetJobDetail:
    """Tests for the ?detail= query param on GET /jobs/{id}."""

    def test_get_job_detail_summary_optimization_dispatches_builder(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        """Optimization jobs with detail=summary go through build_optimization_response."""
        with patch(f"{_JOBS}.build_optimization_response") as mock_build:
            mock_build.return_value = JobResponse(
                job_id="test-job-id",
                job_type=JobType.OPTIMIZATION,
                status=JobStatus.RUNNING,
            )
            resp = client.get("/jobs/test-job-id?detail=summary")

        assert resp.status_code == 200
        body = resp.json()
        assert body["job_type"] == "optimization"
        mock_build.assert_called_once_with("test-job-id", "summary", mock_job_tracker)

    @pytest.mark.usefixtures("mock_job_tracker")
    def test_get_job_detail_full_serializes_nan_objective_as_null(self, client: TestClient) -> None:
        """A NaN objective (failed read) must serialize as JSON null, not 500.

        Starlette renders with ``json.dumps(allow_nan=False)``, so a NaN that
        reaches ``data`` would raise and degrade the response into a 500 (the
        web UI then polls a broken endpoint). NaN must surface as ``null``.
        """
        reader = make_opt_reader(
            data=pl.DataFrame({"charge_ltb": [float("nan")], "LTB:HCM1:Setpoint": [1.0]}),
            objective_name=None,  # keeps result_summary out of this test
            environment_name="corrector_tuning_sim",
            objective_direction=None,
            variable_names=["LTB:HCM1:Setpoint"],
            total_evaluations=1,
            available_snapshots={},
        )

        with patch(f"{_OS}.get_optimization_reader", return_value=reader):
            resp = client.get("/jobs/test-job-id?detail=full")

        assert resp.status_code == 200
        body = resp.json()
        assert body["data"] == [{"charge_ltb": None, "LTB:HCM1:Setpoint": 1.0}]

    @pytest.mark.usefixtures("mock_job_tracker")
    def test_get_job_detail_full_drops_nan_snapshot_entry(self, client: TestClient) -> None:
        """A NaN inside a captured snapshot (e.g. initial objective unreadable)
        must not 500. Snapshots are sparse reference points, so the non-finite
        entry is dropped (mirroring summary.py), leaving finite entries intact."""
        reader = make_opt_reader(
            data=None,
            objective_name=None,
            environment_name="corrector_tuning_sim",
            objective_direction=None,
            variable_names=["LTB:HCM1:Setpoint"],
            total_evaluations=1,
            available_snapshots={"initial": {"charge_ltb": float("nan"), "LTB:HCM1:Setpoint": 1.0}},
        )

        with patch(f"{_OS}.get_optimization_reader", return_value=reader):
            resp = client.get("/jobs/test-job-id?detail=full")

        assert resp.status_code == 200
        body = resp.json()
        assert body["snapshots"] == {"initial": {"LTB:HCM1:Setpoint": 1.0}}


class TestOptimizationEndpoint:
    """Tests for GET /jobs/{job_id}?detail=... endpoint (optimization reads).

    Consolidated from the former test_api.py.
    """

    @pytest.mark.parametrize(
        (
            "job_id",
            "job_status",
            "err_msg",
            "results_path",
            "expected_status",
            "expected_results_path",
            "expected_message",
        ),
        [
            pytest.param(
                "test-job-id",
                JobStatus.RUNNING,
                None,
                None,
                "running",
                None,
                None,
                id="returns_reader_status",
            ),
            pytest.param(
                "completed-job",
                JobStatus.COMPLETED,
                None,
                Path("/app/results/test_env/2026-02-05_23-50-01"),
                "completed",
                "test_env/2026-02-05_23-50-01",
                None,
                id="with_completed_job",
            ),
            pytest.param(
                "error-job",
                JobStatus.ERROR,
                "Something went wrong",
                None,
                "error",
                None,
                "Something went wrong",
                id="with_error_status",
            ),
        ],
    )
    def test_summary_status_variants(
        self,
        client: TestClient,
        mock_job_tracker: MagicMock,
        job_id: str,
        job_status: JobStatus,
        err_msg: str | None,
        results_path: Path | None,
        expected_status: str,
        expected_results_path: str | None,
        expected_message: str | None,
    ) -> None:
        """Summary surfaces status, results path, and error message from the reader."""
        mock_job_tracker.get_job.return_value = job_meta(job_id)
        mock_reader = make_opt_reader(
            status=job_status, error_message=err_msg, last_results_path=results_path, data=None
        )

        with patch(f"{_OS}.get_optimization_reader", return_value=mock_reader):
            response = client.get(f"/jobs/{job_id}?detail=summary")

        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == job_id
        assert data["status"] == expected_status
        assert data["results_path"] == expected_results_path
        assert data["error_message"] == expected_message
        mock_job_tracker.end_job.assert_not_called()

    @pytest.mark.parametrize(
        ("get_side_effect", "detail_tokens"),
        [
            pytest.param(
                redis.exceptions.ConnectionError("boom"),
                ("Failed to read job state", "boom"),
                id="redis_connection_error",
            ),
            pytest.param(
                lambda *_a, **_k: "unexpected string",
                ("invalid type",),
                id="corrupt_non_bytes_value",
            ),
        ],
    )
    def test_returns_503_when_real_reader_fails(
        self,
        client: TestClient,
        mock_job_tracker: MagicMock,
        seam_redis_mock: MagicMock,
        get_side_effect: object,
        detail_tokens: tuple[str, ...],
    ) -> None:
        """Real OptimizationState propagates both a redis.exceptions.ConnectionError
        out of get() and the ValueError it raises on a non-bytes Redis value; the
        router wrapper turns each into a 503.

        Distinct from ``TestGetJobStatus``'s connection-error test: this one hits
        ``?detail=summary``, which routes through ``build_optimization_response``
        rather than the plain ``read_job_status`` path."""
        mock_job_tracker.get_job.return_value = job_meta()
        seam_redis_mock.get.side_effect = get_side_effect
        response = client.get("/jobs/test-job-id?detail=summary")

        assert response.status_code == 503
        for token in detail_tokens:
            assert token in response.json()["detail"]

    def test_full_returns_comprehensive_state(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        """detail=full returns comprehensive state including data and snapshots."""
        mock_job_tracker.get_job.return_value = job_meta()
        mock_reader = make_opt_reader(
            last_results_path=Path("/app/results/test_env/2026-02-05_23-50-01"),
            logs="Test logs",
            data_version=5,
            objective_name="test_objective",
            environment_name="test_environment",
            data=pl.DataFrame({"x": [1, 2], "test_objective": [3, 4]}),
            available_snapshots={"initial": {"var1": 1.0}},
            objective_direction="MINIMIZE",
            variable_names=["x"],
            variable_bounds={"x": [0.0, 5.0]},
            total_evaluations=36,
            metadata=None,
        )

        with patch(f"{_OS}.get_optimization_reader", return_value=mock_reader):
            response = client.get("/jobs/test-job-id?detail=full")

        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == "test-job-id"
        assert data["status"] == "running"
        assert data["logs"] == "Test logs"
        assert data["data_version"] == 5
        assert data["objective_name"] == "test_objective"
        assert data["environment_name"] == "test_environment"
        assert data["results_path"] == "test_env/2026-02-05_23-50-01"
        assert data["data"] == [{"x": 1, "test_objective": 3}, {"x": 2, "test_objective": 4}]
        assert data["snapshots"] == {"initial": {"var1": 1.0}}
        assert data["objective_direction"] == "MINIMIZE"
        assert data["total_evaluations"] == 36
        assert data["variable_bounds"] == {"x": [0.0, 5.0]}


class TestOptimizationSummary:
    """Verify result_summary is populated in the summary status response."""

    def test_summary_contains_best_points(self, client: TestClient) -> None:
        mock_reader = make_opt_reader()
        with patch(
            "osprey_optimizer.api.optimization_status.get_optimization_reader",
            return_value=mock_reader,
        ):
            resp = client.get("/jobs/test-job-id?detail=summary")

        assert resp.status_code == 200
        body = resp.json()
        assert body["result_summary"] is not None
        summary = body["result_summary"]
        assert len(summary["best_points"]) == 3
        # Best point first (0.9)
        assert summary["best_points"][0]["values"]["obj"] == 0.9
        assert summary["best_points"][0]["delta_vs_initial"]["obj"] == pytest.approx(0.6)
        assert summary["best_points"][0]["delta_vs_target"]["obj"] == pytest.approx(-0.1)
        assert summary["initial_point"] == {"var1": 0.0, "obj": 0.3}
        assert summary["target_value"] == {"obj": 1.0}

        # Enriched context fields on the same payload.
        assert summary["objective_name"] == "obj"
        assert summary["direction"] == "MAXIMIZE"
        assert summary["total_iterations"] == 3
        assert summary["best_objective_value"] == 0.9
        assert summary["initial_objective_value"] == 0.3
        assert summary["improved_over_initial"] is True
        assert summary["text_summary"] is not None
        assert len(summary["text_summary"]) > 0
        ann = summary["best_points"][0].get("annotated_values")
        assert ann is not None
        assert ann["var1"]["description"] == "Var 1"
        assert ann["obj"]["units"] == "mA"

    @pytest.mark.parametrize(
        "reader_overrides",
        [
            pytest.param({"data": None}, id="no-data"),
            pytest.param({"status": JobStatus.IDLE}, id="idle-status"),
        ],
    )
    def test_result_summary_is_none(
        self, client: TestClient, reader_overrides: dict[str, object]
    ) -> None:
        """result_summary is omitted when there's no data or the job is idle. (The
        unresolvable-direction case is owned by
        ``TestDirectionFallbackToMaximize::test_none_direction_logs_warning_and_omits_summary``,
        which asserts the same omission plus the warning it logs.)"""
        with patch("osprey_optimizer.api.optimization_status.get_optimization_reader") as mk_reader:
            mk_reader.return_value = make_opt_reader(**reader_overrides)
            resp = client.get("/jobs/test-job-id?detail=summary")
        assert resp.status_code == 200
        assert resp.json()["result_summary"] is None

    @pytest.mark.parametrize(
        ("job_status", "expected"),
        [
            pytest.param(JobStatus.CREATED, "notice", id="draft"),
            pytest.param(JobStatus.RUNNING, None, id="running"),
            pytest.param(JobStatus.COMPLETED, None, id="completed"),
        ],
    )
    @pytest.mark.parametrize("query", ["", "?detail=summary"], ids=["plain", "summary"])
    def test_start_notice_is_read_only_for_a_draft(
        self, client: TestClient, job_status: JobStatus, expected: str | None, query: str
    ) -> None:
        """The notice describes a draft; a job polled once it has started or
        ended never shows it, though its key may outlive the draft."""
        reader = make_opt_reader(status=job_status, start_notice="notice")
        with (
            patch(f"{_OS}.get_optimization_reader", return_value=reader),
            patch(f"{_JS}.get_optimization_reader", return_value=reader),
        ):
            resp = client.get(f"/jobs/test-job-id{query}")
        assert resp.status_code == 200, resp.text
        assert resp.json()["start_notice"] == expected

    @pytest.mark.parametrize(
        ("write_model", "expected_model_file"),
        [
            pytest.param(True, "model.joblib", id="with_model_file"),
            pytest.param(False, None, id="without_model_file"),
        ],
    )
    def test_model_file_reported_from_last_results_dir(
        self, client: TestClient, tmp_path: Path, write_model: bool, expected_model_file: str | None
    ) -> None:
        """Summary reports model.joblib when the last_results dir holds one, and
        leaves model_file None when it does not."""
        run_dir = tmp_path / "parent" / "run"
        run_dir.mkdir(parents=True)
        if write_model:
            (run_dir / "model.joblib").write_bytes(b"x")
        data = pl.DataFrame({"var1": [0.0, 1.0], "obj": [0.5, 0.9]})
        with patch("osprey_optimizer.api.optimization_status.get_optimization_reader") as mk_reader:
            mk_reader.return_value = make_opt_reader(
                status=JobStatus.COMPLETED,
                last_results_path=run_dir,
                data=data,
                available_snapshots={},
                metadata=None,
            )
            resp = client.get("/jobs/test-job-id?detail=summary")
        assert resp.status_code == 200
        body = resp.json()
        assert body["result_summary"] is not None
        assert body["result_summary"]["model_file"] == expected_model_file

    @pytest.mark.parametrize(
        "bad_section",
        [
            pytest.param({"variables": ["not", "a", "dict"]}, id="variables_not_a_dict"),
            pytest.param({"variables": {"var1": "junk"}}, id="variable_entry_not_a_dict"),
            pytest.param({"observables": None}, id="observables_absent"),
            pytest.param({"observables": {"obj": 42}}, id="observable_entry_not_a_dict"),
        ],
    )
    def test_corrupt_metadata_section_is_dropped_with_warning(
        self, client: TestClient, caplog: pytest.LogCaptureFixture, bad_section: dict[str, object]
    ) -> None:
        """Only the outer metadata container is type-checked on read; a corrupt
        ``variables``/``observables`` section used to reach ``SummaryContext`` and
        500 the status endpoint (#85). It is dropped with a warning naming the key;
        the intact section still annotates the best points. An absent section is
        the normal legacy case and must not warn."""
        metadata: dict[str, object] = {
            "variables": {"var1": {"description": "Var 1", "units": "V", "step_size": 0.1}},
            "observables": {"obj": {"description": "Observable 1", "units": "mA"}},
        }
        metadata.update(bad_section)
        with (
            caplog.at_level(logging.WARNING, logger="osprey_optimizer.api.optimization_status"),
            patch(
                f"{_OS}.get_optimization_reader", return_value=make_opt_reader(metadata=metadata)
            ),
        ):
            resp = client.get("/jobs/test-job-id?detail=summary")
        assert resp.status_code == 200
        summary = resp.json()["result_summary"]
        assert summary is not None
        assert summary["best_points"][0]["annotated_values"] is not None
        (key,) = bad_section
        if bad_section[key] is None:
            assert not any(f"'{key}'" in msg for msg in caplog.messages)
        else:
            assert any(f"'{key}'" in msg and "test-job-id" in msg for msg in caplog.messages)


class TestDirectionFallbackToMaximize:
    """get_objective_direction() returning None logs a warning and omits
    result_summary from the status response rather than fabricating a
    MAXIMIZE direction. (regression guard for #38, #48)"""

    def test_none_direction_logs_warning_and_omits_summary(
        self, client: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        """When direction is None, a warning is logged and result_summary is None."""
        mock_reader = make_opt_reader(
            data=pl.DataFrame({"x": [1.0, 2.0, 3.0], "obj": [10.0, 5.0, 1.0]}),
            variable_names=["x"],
            available_snapshots={},
            objective_direction=None,
            metadata=None,
        )

        with (
            caplog.at_level(logging.WARNING, logger="osprey_optimizer.api.optimization_status"),
            patch(f"{_OS}.get_optimization_reader", return_value=mock_reader),
        ):
            response = client.get("/jobs/test-job-id?detail=summary")

        assert response.status_code == 200
        assert response.json().get("result_summary") is None
        assert any("Objective direction not set" in msg for msg in caplog.messages)

    def test_explicit_direction_is_used(
        self, client: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        """When direction IS set, it's used correctly and no warning is logged."""
        mock_reader = make_opt_reader(
            data=pl.DataFrame({"x": [1.0, 2.0, 3.0], "obj": [10.0, 5.0, 1.0]}),
            variable_names=["x"],
            available_snapshots={},
            objective_direction="MINIMIZE",
            metadata=None,
        )

        with (
            caplog.at_level(logging.WARNING, logger="osprey_optimizer.api.optimization_status"),
            patch(f"{_OS}.get_optimization_reader", return_value=mock_reader),
        ):
            response = client.get("/jobs/test-job-id?detail=summary")

        assert response.status_code == 200
        summary = response.json().get("result_summary")
        assert summary is not None
        assert summary["direction"] == "MINIMIZE"
        assert not any("Objective direction not set" in msg for msg in caplog.messages)


class TestListJobsIncludesCreated:
    def test_lists_created_and_running_excludes_terminal(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        mock_job_tracker.list_job_metas.return_value = [
            job_meta("c", status=JobStatus.CREATED),
            job_meta("r", status=JobStatus.RUNNING),
            job_meta("done", status=JobStatus.COMPLETED),
        ]

        def fake_read(_tracker, job_id):
            status_map = {
                "c": JobStatus.CREATED,
                "r": JobStatus.RUNNING,
                "done": JobStatus.COMPLETED,
            }
            return JobResponse(
                job_id=job_id, job_type=JobType.OPTIMIZATION, status=status_map[job_id]
            )

        with patch(f"{_JOBS}.read_job_status", side_effect=fake_read):
            resp = client.get("/jobs")

        assert resp.status_code == 200
        ids = {row["job_id"] for row in resp.json()}
        assert ids == {"c", "r"}  # terminal "done" excluded


class TestUpdateJobConfig:
    def test_update_job_config_returns_status(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        with patch("osprey_optimizer.api.routers.jobs.update_optimization_config") as upd:
            upd.return_value = JobResponse(
                job_id="j1", job_type=JobType.OPTIMIZATION, status=JobStatus.CREATED
            )
            resp = client.put(
                "/jobs/j1/config",
                json={"environment_name": "sim", "objective_name": "obj"},
            )

        assert resp.status_code == 200
        assert resp.json()["status"] == "created"
        # The router must forward the parsed body + the exact job_id/tracker/registry;
        # a bare assert_called_once would pass even with a wrong job_id or config.
        upd.assert_called_once_with(
            "j1",
            OptimizationConfig(environment_name="sim", objective_name="obj"),
            mock_job_tracker,
            app.state.environment_registry,
        )

    def test_get_job_config_returns_config(
        self, client: TestClient, seam_redis_mock: MagicMock
    ) -> None:
        # Drive the REAL read_optimization_config against the redis seam so this
        # covers the GET route wiring + parse, not FastAPI echoing a mock's return.
        # (The pure-function read path is also covered by
        # test_read_config_returns_stored_config in test_api_optimization_lifecycle.)
        stored = OptimizationConfig(
            environment_name="sim", control_target="va", objective_name="obj"
        )
        seam_redis_mock.get.return_value = stored.model_dump_json()
        resp = client.get("/jobs/j1/config")

        assert resp.status_code == 200
        assert resp.json()["environment_name"] == "sim"
        assert resp.json()["objective_name"] == "obj"


class TestCurrentJob:
    @pytest.mark.parametrize("pointer", [None, "job-7"], ids=["unset", "set"])
    def test_get_current_job(
        self, client: TestClient, mock_job_tracker: MagicMock, pointer: str | None
    ) -> None:
        # "current" must resolve to the current-job handler, not GET /jobs/{job_id}:
        # this is the CurrentJobResponse shape, not a 404 "Job current not found".
        mock_job_tracker.get_current_job.return_value = pointer
        resp = client.get("/jobs/current")
        assert resp.status_code == 200
        assert resp.json() == {"job_id": pointer}

    def test_put_current_job_sets_pointer(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        mock_job_tracker.job_exists.return_value = True
        resp = client.put("/jobs/current", json={"job_id": "job-7"})
        assert resp.status_code == 200
        assert resp.json() == {"job_id": "job-7"}
        mock_job_tracker.set_current_job.assert_called_once_with("job-7")

    def test_put_current_job_404_for_unknown(
        self, client: TestClient, mock_job_tracker: MagicMock
    ) -> None:
        mock_job_tracker.job_exists.return_value = False
        resp = client.put("/jobs/current", json={"job_id": "ghost"})
        assert resp.status_code == 404
        mock_job_tracker.set_current_job.assert_not_called()


def _stub_optimization_start(
    monkeypatch: pytest.MonkeyPatch,
    mock_job_tracker: MagicMock,
    *,
    target: str = "va",
    env: Any = None,
) -> dict[str, str]:
    """Make an optimization start on ``target`` run its gates on ``env`` and launch nothing.

    Returns the start's query params: the stubbed draft's revision.
    """
    mock_job_tracker.get_job.return_value = job_meta("job-1")
    jobs = "osprey_optimizer.api.routers.jobs"
    config = make_gate_config().model_copy(update={"control_target": target})
    registry = MagicMock()
    registry.get_revision.return_value = "r1"
    app.dependency_overrides[get_environment_registry] = lambda: registry
    monkeypatch.setattr(
        f"{jobs}.read_optimization_draft", lambda job_id: (config, config.model_dump_json())
    )
    monkeypatch.setattr(f"{jobs}.load_run_environment", lambda *a, **k: env or MockEnvironment())
    monkeypatch.setattr(
        f"{jobs}.start_optimization_job",
        lambda jid, _tracker, _config, _config_json, *, environment, owner=None: JobResponse(
            job_id=jid, job_type=JobType.OPTIMIZATION, status=JobStatus.RUNNING
        ),
    )
    return {"config_revision": draft_revision(config)}


@pytest.mark.usefixtures("no_channel_limits")
def test_start_on_the_simulator_skips_the_health_probe(
    client: TestClient, mock_job_tracker: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = MockEnvironment()

    def probe() -> bool:
        raise AssertionError("the simulator is never health-probed")

    env.check_connection = probe  # type: ignore[method-assign]
    params = _stub_optimization_start(monkeypatch, mock_job_tracker, target="va", env=env)
    resp = client.post("/jobs/job-1/start", params=params)
    assert resp.status_code == 200, resp.text


@pytest.mark.usefixtures("no_channel_limits")
def test_start_override_unhealthy_query_param_skips_the_connection_check(
    client: TestClient, mock_job_tracker: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``?override_unhealthy=true`` must reach the start gates: an unhealthy real
    target refuses a plain start, but the query param lets the start proceed."""
    env = MockEnvironment()
    env._check_connection_result = False
    params = _stub_optimization_start(monkeypatch, mock_job_tracker, target="live", env=env)

    # Without the override the unhealthy non-sim env refuses the start.
    resp = client.post("/jobs/job-1/start", params=params)
    assert resp.status_code == 412
    assert "not reachable on 'live'" in resp.json()["detail"]

    # With the override the check is skipped and the start dispatches.
    resp = client.post("/jobs/job-1/start", params={**params, "override_unhealthy": "true"})
    assert resp.status_code == 200, resp.text


def test_create_optimization_returns_created_and_sets_current_job(
    client: TestClient, mock_job_tracker: MagicMock
) -> None:
    with (
        patch(
            "osprey_optimizer.api.routers.optimization.create_optimization_job",
            return_value="new-id",
        ),
        patch("osprey_optimizer.api.routers.optimization.read_job_status") as read_f,
    ):
        read_f.return_value = JobResponse(
            job_id="new-id", job_type=JobType.OPTIMIZATION, status=JobStatus.CREATED
        )
        resp = client.post(
            "/optimizations", json={"environment_name": "sim", "objective_name": "obj"}
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["job_id"] == "new-id"
    assert body["status"] == "created"
    assert body["job_type"] == "optimization"
    # New Run must point the server-side current-job at the freshly created job,
    # atomically with creation. Otherwise the web follow-poll can read the stale
    # pointer and revert the selection before Start, starting the wrong job.
    mock_job_tracker.set_current_job.assert_called_once_with("new-id")


@pytest.mark.usefixtures("redis_server", "no_channel_limits")
def test_a_draft_that_may_not_move_says_so_until_an_edit_fixes_it() -> None:
    """Create returns the start notice and GET /jobs/{id} keeps it, with the
    draft's lifetime; an edit that can move clears it. It stays out of the
    config, whose hash is the revision a start names."""
    tracker = JobTracker()
    redis = tracker._get_redis()
    redis.flushdb()
    registry = MagicMock()
    registry.list_environments.return_value = [_INJECTOR]
    registry.load_environment.return_value = MockEnvironment()
    registry.get_revision.return_value = "r1"
    # var1's setpoint reads 5.0, and Nelder-Mead's first move is 5% of it: under
    # half of a 1.0 step, but not of a 0.1 step.
    movable = make_gate_config(algorithm=AlgorithmType.NELDER_MEAD)
    stuck = movable.model_copy(
        update={"variable_overrides": {"var1": VariableOverride(min=0.0, max=10.0, step_size=1.0)}}
    )
    app.dependency_overrides[get_job_tracker] = lambda: tracker
    app.dependency_overrides[get_environment_registry] = lambda: registry
    try:
        with TestClient(app) as test_client:
            created = test_client.post("/optimizations", json=stuck.model_dump(mode="json"))
            assert created.status_code == 200, created.text
            job_id = created.json()["job_id"]
            notice = created.json()["start_notice"]
            assert notice is not None
            assert notice.startswith("Nelder-Mead may not move from the current setpoints")

            assert test_client.get(f"/jobs/{job_id}").json()["start_notice"] == notice
            assert redis.ttl(f"job:{job_id}:state:start_notice") > CREATED_STATE_TTL_SECONDS - 10
            assert "start_notice" not in test_client.get(f"/jobs/{job_id}/config").json()

            put = test_client.put(f"/jobs/{job_id}/config", json=movable.model_dump(mode="json"))
            assert put.status_code == 200, put.text
            assert put.json()["start_notice"] is None
            assert test_client.get(f"/jobs/{job_id}").json()["start_notice"] is None
            assert redis.exists(f"job:{job_id}:state:start_notice") == 0

            again = test_client.put(f"/jobs/{job_id}/config", json=stuck.model_dump(mode="json"))
            assert again.json()["start_notice"] == notice
    finally:
        app.dependency_overrides.clear()
        redis.flushdb()


@pytest.mark.usefixtures("redis_server", "no_channel_limits")
def test_a_start_check_that_fails_never_fails_the_draft() -> None:
    """The notice is advice: when the check itself breaks, create and update
    still succeed, with no notice."""
    tracker = JobTracker()
    redis = tracker._get_redis()
    redis.flushdb()
    registry = MagicMock()
    registry.list_environments.return_value = [_INJECTOR]
    registry.load_environment.return_value = MockEnvironment()
    registry.get_revision.return_value = "r1"
    config = make_gate_config(algorithm=AlgorithmType.NELDER_MEAD)
    app.dependency_overrides[get_job_tracker] = lambda: tracker
    app.dependency_overrides[get_environment_registry] = lambda: registry
    try:
        with (
            patch(
                "osprey_optimizer.optimization.xopt_backend._start_cannot_move",
                side_effect=RuntimeError("boom"),
            ) as check,
            TestClient(app) as test_client,
        ):
            created = test_client.post("/optimizations", json=config.model_dump(mode="json"))
            assert created.status_code == 200, created.text
            assert created.json()["start_notice"] is None
            job_id = created.json()["job_id"]

            put = test_client.put(f"/jobs/{job_id}/config", json=config.model_dump(mode="json"))
            assert put.status_code == 200, put.text
            assert put.json()["start_notice"] is None
        assert check.call_count == 2
    finally:
        app.dependency_overrides.clear()
        redis.flushdb()


def test_create_optimization_rejects_typoed_field(client: TestClient) -> None:
    # 'objectve_name' is a typo of 'objective_name'. Pre-fix this body created
    # a job with no objective; post-fix it must 422 with extra_forbidden.
    resp = client.post(
        "/optimizations",
        json={"environment_name": "sim", "objectve_name": "charge_gtl"},
    )
    assert resp.status_code == 422
    assert any(err["type"] == "extra_forbidden" for err in resp.json()["detail"])


def test_old_start_route_is_gone(client: TestClient) -> None:
    resp = client.post("/optimization/start", json={"environment_name": "sim"})
    assert resp.status_code == 404


def test_start_optimization_missing_environment_name_422(client: TestClient) -> None:
    """optimization_lifecycle.py: missing environment_name -> 422."""
    resp = client.post("/optimizations", json={"objective_name": "obj"})
    assert resp.status_code == 422
    assert "environment_name is required" in resp.json()["detail"]


# -- model_file is read only under the results root ---------------------------------


@pytest.fixture
def results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "results"
    (root / "env" / "run").mkdir(parents=True)
    (root / "env" / "run" / "model.joblib").write_bytes(b"")
    monkeypatch.setenv("OPTIMIZER_RESULTS_DIR", str(root))
    return root


@pytest.mark.parametrize(
    "model_file",
    [
        pytest.param("/etc/model.joblib", id="absolute_outside"),
        pytest.param("../elsewhere/model.joblib", id="relative_escape"),
        pytest.param("env/../../model.joblib", id="dotdot_inside_out"),
        pytest.param("env/link/model.joblib", id="link_out"),
    ],
)
def test_a_model_file_outside_the_results_root_is_refused_at_draft_and_start(
    client: TestClient,
    mock_job_tracker: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    results_dir: Path,
    tmp_path: Path,
    model_file: str,
) -> None:
    from osprey_optimizer.api.optimization_lifecycle import _prepare_draft

    (tmp_path / "outside").mkdir()
    (results_dir / "env" / "link").symlink_to(tmp_path / "outside")
    config = make_gate_config().model_copy(update={"model_file": model_file})
    registry = MagicMock()
    with pytest.raises(HTTPException) as caught:
        _prepare_draft(config, registry)
    assert caught.value.status_code == 422
    assert "not under the results directory" in str(caught.value.detail)
    registry.assert_not_called()

    _stub_optimization_start(monkeypatch, mock_job_tracker)
    started: list[Any] = []
    monkeypatch.setattr(
        "osprey_optimizer.api.routers.jobs.read_optimization_draft",
        lambda job_id: (config, config.model_dump_json()),
    )
    monkeypatch.setattr(
        "osprey_optimizer.api.routers.jobs.start_optimization_job",
        lambda *args, **kwargs: started.append(args),
    )
    resp = client.post("/jobs/job-1/start", params={"config_revision": draft_revision(config)})
    assert resp.status_code == 422, resp.text
    assert started == []


@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
def test_a_model_file_under_the_results_root_is_pinned_to_its_resolved_path(
    results_dir: Path, absolute: bool
) -> None:
    from osprey_optimizer.api.optimization_lifecycle import require_model_file_under_results

    model = results_dir / "env" / "run" / "model.joblib"
    named = str(model) if absolute else "env/run/model.joblib"
    config = make_gate_config().model_copy(update={"model_file": named})
    require_model_file_under_results(config)
    assert config.model_file == str(model.resolve())
