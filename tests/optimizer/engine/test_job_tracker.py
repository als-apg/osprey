"""Tests for api/job_tracker.py — JobTracker and JobLifecycle.

Canonical home for api/job_tracker.py, covering JobTracker methods,
claim_active_job, and the JobLifecycle context manager
(heartbeat loop, __enter__/__exit__ status transitions, and real-Redis
integration), consolidating what was previously split out into
test_job_lifecycle.py. Also covers the small api/ job-lifecycle ops that sit
next to the tracker: launch (job_control.launch_job) and status read
(job_status), folded in from test_job_ops.py, and the service-shutdown stop of
launched jobs (job_control.stop_launched_jobs) with the worker's signal handler.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import signal
import time
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from redis import exceptions as redis_exceptions

from osprey_optimizer.api import job_control
from osprey_optimizer.api import job_status as js
from osprey_optimizer.api.job_control import (
    CHECK_THE_MACHINE,
    KILL_WAIT_SECONDS,
    SHUTDOWN_KILLED_MESSAGE,
    TERMINATE_WAIT_SECONDS,
    WORKER_EXITED_MESSAGE,
    cancel_with_reread,
    end_exited_worker_job,
    launch_job,
    persist_created_job,
    stop_launched_jobs,
)
from osprey_optimizer.api.job_tracker import (
    ACTIVE_JOB_KEY,
    CANCELLED_MESSAGE,
    CURRENT_JOB_KEY,
    HEARTBEAT_INTERVAL_SECONDS,
    JobEnd,
    JobLifecycle,
    JobMeta,
    JobRecordLostError,
    JobSlotLostError,
    JobTracker,
)
from osprey_optimizer.api.optimization_status import build_optimization_response
from osprey_optimizer.models.enums import JobStatus, JobType
from osprey_optimizer.models.exceptions import CancellationError
from osprey_optimizer.models.state import MoveReport
from osprey_optimizer.optimization.state import get_optimization_writer
from osprey_optimizer.utils import cancellation
from osprey_optimizer.utils.cancellation import get_cancellation_token
from osprey_optimizer.utils.job_keys import (
    cancellation_key,
    heartbeat_key,
    job_scan_pattern,
    meta_key,
    state_prefix,
)
from osprey_optimizer.utils.process import (
    DEFAULT_SHUTDOWN_GRACE_SECONDS,
    SHUTDOWN_GRACE_ENV,
    install_worker_signal_handlers,
    shutdown_grace_seconds,
)
from osprey_optimizer.utils.redis_client import get_redis_client
from osprey_optimizer.utils.redis_state_store import (
    RUNNING_STATE_TTL_SECONDS,
    TERMINAL_STATE_TTL_SECONDS,
)
from osprey_optimizer.utils.serialization import deserialize_obj

from . import _shutdown_workers

_JC = "osprey_optimizer.api.job_control"
_JS = "osprey_optimizer.api.job_status"

_REPORT = MoveReport(
    known=True, between_points=True, cause="cancelled", knobs=[], detail="The move stopped."
)


def meta_json(
    job_id: str = "j1",
    *,
    status: JobStatus = JobStatus.RUNNING,
    pid: int = 1,
) -> str:
    """A serialized ``JobMeta``, exactly as the tracker writes ``job:{id}:meta``."""
    return JobMeta(job_id=job_id, pid=pid, status=status, created_at=1712000000.0).model_dump_json()


def _corrupt_meta_error() -> ValidationError:
    """The real ValidationError a corrupt ``job:{id}:meta`` record parses into."""
    with pytest.raises(ValidationError) as exc:
        JobMeta.model_validate_json(json.dumps({"job_id": "j1", "status": "bogus"}))
    return exc.value


@pytest.mark.parametrize(
    ("second_value", "expected_ids"),
    [
        # A key that expired between the scan and the MGET comes back as None
        # and is silently skipped.
        pytest.param(None, {"a"}, id="skips_key_with_no_value"),
        # An unparsable record is skipped too, so one corrupt job cannot sink
        # the whole GET /jobs listing.
        pytest.param(
            json.dumps({"job_id": "b", "status": "bogus"}), {"a"}, id="skips_unparsable_record"
        ),
    ],
)
def test_list_job_metas(
    seam_redis_mock: MagicMock, second_value: str | None, expected_ids: set[str]
) -> None:
    seam_redis_mock.scan_iter.return_value = ["job:a:meta", "job:b:meta"]
    seam_redis_mock.mget.return_value = [meta_json("a", status=JobStatus.CREATED), second_value]
    metas = JobTracker().list_job_metas()

    seam_redis_mock.scan_iter.assert_called_once_with(match="job:*:meta")
    # Scanned keys are fetched in one round trip, not one GET per key.
    seam_redis_mock.mget.assert_called_once_with(["job:a:meta", "job:b:meta"])
    assert {m.job_id for m in metas} == expected_ids


def test_register_created_job_writes_created_meta_without_claiming_slot(
    seam_redis_mock: MagicMock,
) -> None:
    JobTracker().register_created_job("job-1")

    set_calls = {c.args[0]: c for c in seam_redis_mock.set.call_args_list}
    meta = json.loads(set_calls["job:job-1:meta"].args[1])
    assert meta["status"] == JobStatus.CREATED.value
    # The active slot must NOT be claimed (non-reserving).
    assert ACTIVE_JOB_KEY not in set_calls


@pytest.fixture
def tracker(redis_server: str) -> JobTracker:
    """Real-Redis-backed tracker; flush the DB so each test starts clean."""
    del redis_server  # wanted for the server it starts, not its URL
    t = JobTracker()
    t._get_redis().flushdb()
    return t


class TestJobTrackerMissing:
    """Tests for JobTracker methods not covered in test_jobs_api.py."""

    @pytest.mark.parametrize(
        "stored",
        [
            pytest.param(None, id="missing"),
            pytest.param(meta_json("j1", pid=1234), id="found"),
        ],
    )
    def test_get_job(self, redis_mocks, stored: str | None):
        mock_redis, _ = redis_mocks
        mock_redis.get.return_value = stored
        tracker = JobTracker()
        expected = None if stored is None else JobMeta.model_validate_json(stored)
        assert tracker.get_job("j1") == expected

    def test_get_job_raises_on_corrupt_record(self, redis_mocks):
        """A record that no longer parses raises rather than returning a partial
        job — the job_status read seam maps that to a 500."""
        mock_redis, _ = redis_mocks
        mock_redis.get.return_value = json.dumps({"job_id": "j1", "status": "bogus"})
        with pytest.raises(ValidationError):
            JobTracker().get_job("j1")

    def test_meta_serializes_enums_as_canonical_value_strings(self):
        """The stored JSON must keep the exact field names and enum value strings
        the tracker has always written (Redis records survive a redeploy)."""
        stored = json.loads(meta_json("j1", pid=1234))
        assert stored["status"] == JobStatus.RUNNING.value == "running"
        assert stored["job_id"] == "j1"
        assert stored["pid"] == 1234

    def test_heartbeat_applies_the_running_ttl_to_the_whole_namespace(self, redis_mocks):
        """The heartbeat re-applies the running TTL across the whole job:{id}:*
        namespace (meta + state + cancel), not just metadata — so a live job's
        state/cancel keys never lapse between beats. It runs on the tracker's str
        client in one pass and is value-encoding-agnostic. The EXPIREs go out in
        one pipelined batch."""
        mock_redis, _ = redis_mocks
        mock_redis.scan_iter.return_value = ["job:j1:meta", "job:j1:state:status", "job:j1:cancel"]
        JobTracker().refresh_heartbeat("j1")
        mock_redis.scan_iter.assert_called_once_with(match=job_scan_pattern("j1"))
        pipe = mock_redis.pipeline.return_value
        assert pipe.expire.call_args_list == [
            call("job:j1:meta", RUNNING_STATE_TTL_SECONDS),
            call("job:j1:state:status", RUNNING_STATE_TTL_SECONDS),
            call("job:j1:cancel", RUNNING_STATE_TTL_SECONDS),
        ]
        pipe.execute.assert_called_once()


class TestClaimActiveJob:
    """claim_active_job at both fidelities: the mocked atomic-Lua call shape and
    the real-Redis end state. Both layers are intentional — neither subsumes the
    other (mock proves the call contract, real Redis proves the slot outcome)."""

    @pytest.mark.parametrize(
        ("lua_result", "claimed"),
        [
            pytest.param(1, True, id="claim_won"),  # Lua: NX claim won, meta written
            pytest.param(0, False, id="claim_lost"),  # Lua: slot already held, nothing written
            pytest.param(-1, False, id="not_a_draft"),  # Lua: job started or ended, nothing written
        ],
    )
    def test_claim_active_job_uses_atomic_script(self, redis_mocks, lua_result: int, claimed: bool):
        """The active slot is claimed via the atomic Lua script (KEYS = active +
        meta) so concurrent starts are mutually exclusive; the Lua return decides
        the outcome. Either way no metadata is deleted, so a pre-existing CREATED
        meta at the meta key survives a lost race (H3)."""
        mock_redis, _ = redis_mocks
        mock_redis.get.return_value = None  # no stale slot to clear first
        script = mock_redis.register_script.return_value
        script.return_value = lua_result
        tracker = JobTracker()
        assert tracker.claim_active_job("j1", 0) is claimed
        call_kwargs = script.call_args.kwargs
        assert call_kwargs["keys"] == [ACTIVE_JOB_KEY, meta_key("j1")]
        assert call_kwargs["args"][0] == "j1"
        # args[1] is the RUNNING meta the winner writes — decode it, don't trust the shape.
        meta = json.loads(call_kwargs["args"][1])
        assert meta["job_id"] == "j1"
        assert meta["status"] == JobStatus.RUNNING.value
        assert meta["pid"] == 0
        assert call_kwargs["args"][2] == RUNNING_STATE_TTL_SECONDS
        assert call_kwargs["args"][3] == JobStatus.CREATED.value
        mock_redis.delete.assert_not_called()

    def test_claim_failure_preserves_created_meta(self, tracker: JobTracker) -> None:
        """A CREATED job whose start loses the slot race keeps its metadata."""
        # Another job already holds the slot, with RUNNING meta.
        other = "other-running-job"
        redis = tracker._get_redis()
        redis.set(ACTIVE_JOB_KEY, other)
        redis.set(meta_key(other), meta_json(other))

        # Our job is registered CREATED (the launch_job pre-condition).
        created = "created-job"
        tracker.register_created_job(created)
        assert tracker.job_exists(created)

        # Contended claim loses the race.
        claimed = tracker.claim_active_job(created, 0)

        assert claimed is False
        # The CREATED meta must still be present and unchanged.
        assert tracker.job_exists(created) is True
        meta = tracker.get_job(created)
        assert meta is not None
        assert meta.status is JobStatus.CREATED
        # The pre-existing slot holder is untouched.
        assert redis.get(ACTIVE_JOB_KEY) == other

    def test_claim_takes_the_slot_of_a_job_that_died_holding_it(self, tracker: JobTracker) -> None:
        """A job killed mid-run leaves the slot set and its keys expire; the next start still claims."""
        tracker._get_redis().set(ACTIVE_JOB_KEY, "killed-job")  # no meta: it expired
        tracker.register_created_job("next-job")

        assert tracker.claim_active_job("next-job", 0) is True
        assert tracker._get_redis().get(ACTIVE_JOB_KEY) == "next-job"

    def test_the_claim_takes_nothing_from_an_ended_job(self, tracker: JobTracker) -> None:
        """A job that has ended is no draft: the claim takes no slot and keeps its record."""
        redis = tracker._get_redis()
        job = _draft(tracker, "ended-draft")
        _cancel(tracker, job)
        before = redis.get(meta_key(job))

        assert tracker.claim_active_job(job, 0) is False

        assert redis.get(ACTIVE_JOB_KEY) is None
        assert redis.get(meta_key(job)) == before

    def test_claim_success_sets_active_and_running_meta(self, tracker: JobTracker) -> None:
        """An uncontended claim takes the slot and writes RUNNING meta atomically."""
        job_id = "fresh-job"
        tracker.register_created_job(job_id)

        claimed = tracker.claim_active_job(job_id, 123)

        assert claimed is True
        redis = tracker._get_redis()
        assert redis.get(ACTIVE_JOB_KEY) == job_id
        meta = tracker.get_job(job_id)
        assert meta is not None
        assert meta.status is JobStatus.RUNNING
        assert meta.pid == 123
        # TTL applied (RUNNING window), not persistent.
        assert 0 < redis.ttl(meta_key(job_id)) <= 60


def test_set_and_get_current_job_round_trip(tracker: JobTracker) -> None:
    tracker.register_created_job("job-1")
    tracker.set_current_job("job-1")
    assert tracker.get_current_job() == "job-1"


def test_get_current_job_none_when_unset_or_target_gone(tracker: JobTracker) -> None:
    assert tracker.get_current_job() is None  # pointer never set
    tracker.set_current_job("ghost-job")  # never registered → job_exists False
    assert tracker.get_current_job() is None
    # pointer was cleared, so a second call is still None
    assert tracker.get_current_job() is None


class TestJobTrackerRedisOps:
    """Tests for JobTracker Redis operations (single-mock seam style)."""

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            pytest.param(None, None, id="no_active_job"),
            pytest.param("running", "job-123", id="running_job_returned"),
            pytest.param("error", None, id="stale_error_cleared"),
            pytest.param("completed", None, id="stale_completed_cleared"),
        ],
    )
    def test_get_active_job(self, seam_redis_mock, status: str | None, expected: str | None):
        """get_active_job returns the running job, and clears the active key when
        the pointed-at job is no longer running."""
        if status is None:
            seam_redis_mock.get.return_value = None
        else:
            seam_redis_mock.get.side_effect = [
                "job-123",
                meta_json("job-123", status=JobStatus(status), pid=1234),
            ]

        tracker = JobTracker()
        result = tracker.get_active_job()

        assert result == expected
        if status in ("error", "completed"):
            seam_redis_mock.delete.assert_called_once_with(ACTIVE_JOB_KEY)

    @pytest.mark.parametrize(
        ("exists_result", "expected"),
        [pytest.param(1, True, id="existing_job"), pytest.param(0, False, id="missing_job")],
    )
    def test_job_exists(self, seam_redis_mock, exists_result: int, expected: bool):
        """job_exists mirrors Redis EXISTS on the job's meta key."""
        seam_redis_mock.exists.return_value = exists_result

        tracker = JobTracker()
        result = tracker.job_exists("job-123")

        assert result is expected
        seam_redis_mock.exists.assert_called_once_with(meta_key("job-123"))


class TestJobLifecycle:
    """Tests for JobLifecycle context manager."""

    @pytest.fixture(autouse=True)
    def _patch_pid(self):
        """Patch os.getpid for all lifecycle tests."""
        with patch("osprey_optimizer.api.job_tracker.os.getpid", return_value=12345):
            yield

    @pytest.fixture(autouse=True)
    def _job_holds_the_slot(self, request: pytest.FixtureRequest) -> None:
        """The slot-checked registration script answers "still holds the slot"."""
        if "redis_mocks" in request.fixturenames:
            str_client, _ = request.getfixturevalue("redis_mocks")
            str_client.register_script.return_value.return_value = 1

    def test_enter_registers_the_pid_and_leaves_the_status_as_found(self, redis_mocks):
        mock_redis_str, mock_redis_bin = redis_mocks
        lc = JobLifecycle("job-1")
        lc.__enter__()

        # register_worker ran the slot- and record-checked script: RUNNING meta
        # and the heartbeat key under the running TTL, only if job-1 still holds
        # the slot -- asserted on the decoded payload, not shapes. It never
        # writes the slot itself.
        script = mock_redis_str.register_script.return_value
        script.assert_called_once()
        assert script.call_args.kwargs["keys"] == [
            ACTIVE_JOB_KEY,
            meta_key("job-1"),
            heartbeat_key("job-1"),
        ]
        job_id_arg, meta_arg, ttl_arg = script.call_args.kwargs["args"]
        assert job_id_arg == "job-1"
        meta = json.loads(meta_arg)
        assert meta["status"] == JobStatus.RUNNING.value
        assert meta["pid"] == 12345
        assert ttl_arg == RUNNING_STATE_TTL_SECONDS
        assert not any(c.args[0] == ACTIVE_JOB_KEY for c in mock_redis_str.set.call_args_list)

        # The launcher set RUNNING before spawning, and a pause or cancel may
        # have landed since: the worker does not write the status on entry.
        status_writes = [
            c for c in mock_redis_bin.set.call_args_list if str(c.args[0]).endswith(":status")
        ]
        assert status_writes == []
        lc._heartbeat.stop(timeout=1)

    def test_enter_refuses_a_job_that_lost_the_slot(self, redis_mocks):
        mock_redis_str, mock_redis_bin = redis_mocks
        script = mock_redis_str.register_script.return_value
        script.side_effect = [0, 1]  # registration refused, then the job ended
        lc = JobLifecycle("job-1")

        with pytest.raises(JobSlotLostError, match="lost the active-job slot") as exc:
            lc.__enter__()

        end_call = script.call_args_list[1]
        assert end_call.kwargs["keys"][:2] == [meta_key("job-1"), f"{state_prefix('job-1')}:status"]
        args = end_call.kwargs["args"]
        assert deserialize_obj(args[1]) is JobStatus.ERROR
        assert deserialize_obj(args[2]) == str(exc.value)
        assert args[6] == ""  # a lapsed record is not re-created
        assert mock_redis_bin.set.call_args_list == []
        assert not lc._heartbeat.is_alive()

    def test_enter_refuses_a_job_whose_record_lapsed(self, redis_mocks):
        mock_redis_str, mock_redis_bin = redis_mocks
        script = mock_redis_str.register_script.return_value
        script.side_effect = [-1, 1]  # registration refused, then the record written
        lc = JobLifecycle("job-1")

        with pytest.raises(JobRecordLostError, match="record expired before its worker started"):
            lc.__enter__()

        record_call = script.call_args_list[1]
        assert record_call.kwargs["keys"] == [
            meta_key("job-1"),
            f"{state_prefix('job-1')}:status",
            f"{state_prefix('job-1')}:error_message",
            ACTIVE_JOB_KEY,
            CURRENT_JOB_KEY,
            f"{state_prefix('job-1')}:interrupted_move",
        ]
        args = record_call.kwargs["args"]
        assert args[0] == "job-1"
        assert deserialize_obj(args[1]) is JobStatus.ERROR
        assert deserialize_obj(args[2]) == "The job's record expired before its worker started."
        assert args[3] == TERMINAL_STATE_TTL_SECONDS
        created = json.loads(args[6])
        assert created["status"] == JobStatus.COMPLETED.value
        assert created["pid"] == 12345
        status_writes = [
            c for c in mock_redis_bin.set.call_args_list if str(c.args[0]).endswith(":status")
        ]
        assert status_writes == []
        assert not lc._heartbeat.is_alive()

    @staticmethod
    def _enter_with_mock_tracker(lc: JobLifecycle) -> MagicMock:
        """Enter the lifecycle, then swap in a mock tracker.

        Returns the mock tracker so a test can assert the end __exit__ records.
        """
        lc.__enter__()
        lc.tracker = MagicMock()
        return lc.tracker

    @pytest.mark.parametrize(
        "job_id,exc_type,exc_value,expected_status,expected_message",
        [
            pytest.param(
                "cancel-1",
                CancellationError,
                CancellationError("user cancelled"),
                JobStatus.CANCELLED,
                CANCELLED_MESSAGE,
                id="cancellation_sets_cancelled_with_shared_message",
            ),
            pytest.param(
                "err-1",
                ValueError,
                ValueError("boom detail"),
                JobStatus.ERROR,
                "boom detail",
                id="generic_exception_sets_error_with_str_message",
            ),
            pytest.param(
                "err-2",
                ValueError,
                ValueError(""),
                JobStatus.ERROR,
                "ValueError",
                id="empty_message_falls_back_to_type_name",
            ),
        ],
    )
    @pytest.mark.usefixtures("redis_mocks")
    def test_exit_sets_terminal_status_and_message(
        self,
        job_id: str,
        exc_type: type[BaseException],
        exc_value: BaseException,
        expected_status: JobStatus,
        expected_message: str,
    ):
        """__exit__'s terminal status/message on an exception: a CancellationError
        → CANCELLED + the shared cancel message (both job types); any other
        exception → ERROR with the cleaned str(exc) message (not a raw
        traceback); an exception with an empty message records its type name,
        never a blank."""
        lc = JobLifecycle(job_id)
        tracker = self._enter_with_mock_tracker(lc)

        lc.__exit__(exc_type, exc_value, None)

        tracker.end_job.assert_called_once_with(job_id, expected_status, expected_message)

    @pytest.mark.usefixtures("redis_mocks")
    @pytest.mark.parametrize(
        ("refresh_error", "wait_results", "beats", "warnings"),
        [
            pytest.param(None, [False, False, True], 2, 0, id="refreshes_until_stopped"),
            pytest.param(
                RuntimeError("redis down"), [False, True], 1, 1, id="logs_and_continues_on_failure"
            ),
        ],
    )
    def test_heartbeat_loop(
        self,
        refresh_error: Exception | None,
        wait_results: list[bool],
        beats: int,
        warnings: int,
    ):
        """The loop refreshes once per non-stop tick and exits when stopped —
        deterministic via a stubbed stop event (no real timing). A refresh that
        raises is caught and logged so the background thread survives, and the
        loop keeps beating."""
        lc = JobLifecycle("hb-1")
        lc.tracker = MagicMock()
        lc.tracker.refresh_heartbeat.side_effect = refresh_error
        stop = MagicMock()
        stop.wait.side_effect = wait_results
        lc._heartbeat._stop_event = stop

        with patch("osprey_optimizer.utils.interval_thread.logger") as mock_logger:
            lc._heartbeat._loop()

        assert lc.tracker.refresh_heartbeat.call_count == beats
        lc.tracker.refresh_heartbeat.assert_called_with("hb-1")
        stop.wait.assert_called_with(HEARTBEAT_INTERVAL_SECONDS)
        assert mock_logger.warning.call_count == warnings

    @pytest.mark.usefixtures("redis_mocks")
    def test_enter_starts_heartbeat_and_exit_stops_it(self):
        """__enter__ launches the daemon heartbeat thread; __exit__ signals stop
        and joins it so no heartbeat survives the lifecycle."""
        lc = JobLifecycle("hb-2")
        lc.__enter__()
        assert lc._heartbeat.is_alive()

        lc.__exit__(None, None, None)
        assert not lc._heartbeat.is_alive()

    def test_exit_exception_still_ends_the_job(self, redis_mocks):
        mock_redis_str, _ = redis_mocks
        script = mock_redis_str.register_script.return_value

        with pytest.raises(RuntimeError), JobLifecycle("job-6"):
            raise RuntimeError("boom")

        # The end script ran despite the exception, with the ERROR outcome.
        end_call = script.call_args_list[-1]
        assert end_call.kwargs["keys"][0] == meta_key("job-6")
        assert deserialize_obj(end_call.kwargs["args"][1]) is JobStatus.ERROR
        assert deserialize_obj(end_call.kwargs["args"][2]) == "boom"

    @pytest.mark.usefixtures("redis_mocks")
    def test_exit_does_not_suppress_exception(self):
        with pytest.raises(ValueError, match="propagate me"), JobLifecycle("job-7"):
            raise ValueError("propagate me")

    def test_exit_cleanup_error_logged_not_raised(self, redis_mocks, caplog):
        mock_redis_str, _ = redis_mocks
        # The registration succeeds, then the end script fails.
        mock_redis_str.register_script.return_value.side_effect = [1, Exception("Redis down")]

        with (
            pytest.raises(ValueError, match="original"),
            caplog.at_level("ERROR"),
            JobLifecycle("job-8"),
        ):
            raise ValueError("original")

        assert "Error during lifecycle cleanup" in caplog.text


def _launched(job_id: str) -> str:
    """Do what the launcher does before spawning: claim the slot, set RUNNING."""
    assert JobTracker().claim_active_job(job_id, 0)
    get_optimization_writer(job_id).set_status(JobStatus.RUNNING)
    return job_id


NEVER_STARTED_MESSAGE = "The job's record expired before its worker started."


def _lapse(job_id: str) -> None:
    """Drop every key of the job, as a lapse of their TTL does; the slot stays."""
    str_client = get_redis_client(binary=False)
    str_client.delete(*str_client.scan_iter(match=job_scan_pattern(job_id)))


def _refused_after_lapse(tracker: JobTracker, job_id: str) -> str:
    """Launch a job, lapse its keys while a panel tick clears the pointer, and
    let its worker refuse to start."""
    _launched(job_id)
    tracker.set_current_job(job_id)
    _lapse(job_id)
    assert tracker.get_current_job() is None
    lc = JobLifecycle(job_id)
    with pytest.raises(JobRecordLostError, match="record expired before its worker started"):
        lc.__enter__()
    assert not lc._heartbeat.is_alive()
    return job_id


@pytest.mark.usefixtures("tracker")
class TestRecordNeverStartedIntegration:
    """The terminal record of a job whose worker found its record gone, over real Redis."""

    def test_a_late_keep_alive_leaves_the_terminal_record(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _refused_after_lapse(tracker, "late-tick")

        assert not job_control.keep_launch_alive(tracker, job)

        assert str_client.ttl(meta_key(job)) > RUNNING_STATE_TTL_SECONDS
        assert tracker.get_active_job() is None
        assert js.read_job_status(tracker, job).status == JobStatus.ERROR

    def test_the_launchers_pid_write_never_recreates_a_lapsed_record(self, tracker: JobTracker):
        job = _launched("pid-late")
        _lapse(job)

        assert not tracker.register_job(job, 4242)

        assert tracker.get_job(job) is None

    def test_the_launchers_pid_write_after_the_refusal_changes_nothing(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _refused_after_lapse(tracker, "pid-after")
        before = str_client.get(meta_key(job))

        assert not tracker.register_job(job, 4242)

        assert str_client.get(meta_key(job)) == before


def _draft(tracker: JobTracker, job_id: str) -> str:
    """A CREATED draft, as POST /jobs leaves it."""
    persist_created_job(
        tracker=tracker, job_id=job_id, payload_json="{}", make_writer=get_optimization_writer
    )
    return job_id


def _cancel(tracker: JobTracker, job_id: str) -> None:
    """Cancel a job through the cancel path POST /jobs/{id}/cancel takes."""
    job_control.cancel_with_reread(
        job_id, get_optimization_writer(job_id), get_cancellation_token(job_id), tracker
    )


def _redis_down(*_args: object, **_kwargs: object) -> None:
    raise redis_exceptions.ConnectionError("injected")


def _end_the_worker(tracker: JobTracker, job_id: str) -> None:
    del tracker
    with JobLifecycle(job_id):
        pass


def _end_the_draft(tracker: JobTracker, job_id: str) -> None:
    with contextlib.suppress(redis_exceptions.ConnectionError):
        _cancel(tracker, job_id)


@pytest.mark.usefixtures("tracker")
class TestOneEndStepIntegration:
    """Every ender writes a job's end in one step, over real Redis."""

    def test_a_worker_entering_an_ended_job_keeps_its_end(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _launched("ended-then-entered")
        get_cancellation_token(job)
        with pytest.raises(CancellationError), JobLifecycle(job):
            raise CancellationError()
        writer = get_optimization_writer(job)
        assert writer.get_status() == JobStatus.CANCELLED
        assert str_client.get(ACTIVE_JOB_KEY) is None
        tracker.register_created_job("other")
        assert tracker.claim_active_job("other", 0)

        with pytest.raises(JobSlotLostError):
            JobLifecycle(job).__enter__()

        assert writer.get_status() == JobStatus.CANCELLED
        assert writer.get_error_message() == CANCELLED_MESSAGE
        assert str_client.get(ACTIVE_JOB_KEY) == "other"

    @pytest.mark.parametrize(
        ("setup", "end"),
        [
            pytest.param(lambda t, j: _launched(j), _end_the_worker, id="worker_exit"),
            pytest.param(_draft, _end_the_draft, id="draft_cancel"),
        ],
    )
    def test_an_end_that_fails_part_way_leaves_every_key_bounded(
        self, tracker: JobTracker, monkeypatch: pytest.MonkeyPatch, setup, end
    ):
        str_client = get_redis_client(binary=False)
        job = "fails-part-way"
        setup(tracker, job)
        monkeypatch.setattr(JobTracker, "expire_job", _redis_down)

        end(tracker, job)

        ttls = {key: str_client.ttl(key) for key in _job_keys(job)}
        assert ttls and all(ttl > 0 for ttl in ttls.values()), ttls
        meta = tracker.get_job(job)
        assert meta is not None
        pair = (get_optimization_writer(job).get_status(), meta.status)
        assert pair in {
            (JobStatus.CREATED, JobStatus.CREATED),
            (JobStatus.RUNNING, JobStatus.RUNNING),
        } or (pair[0].is_terminal and pair[1] is JobStatus.COMPLETED), pair

    def test_starting_a_cancelled_draft_twice_writes_nothing(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _draft(tracker, "cancelled-draft")
        _cancel(tracker, job)
        keys = _age_to(job, 100)
        before = str_client.get(meta_key(job))
        spawn_target = MagicMock()

        for _ in range(2):
            with pytest.raises(HTTPException) as exc:
                launch_job(
                    tracker=tracker,
                    job_id=job,
                    config_json="{}",
                    make_writer=get_optimization_writer,
                    spawn_target=spawn_target,
                    spawn_args=(),
                )
            assert exc.value.status_code == 409

        assert str_client.get(meta_key(job)) == before
        _assert_ttls_within(keys, 100)
        spawn_target.assert_not_called()
        assert tracker.get_active_job() is None


def _status_and_message(job_id: str) -> tuple[JobStatus, str | None]:
    writer = get_optimization_writer(job_id)
    return writer.get_status(), writer.get_error_message()


@pytest.mark.usefixtures("tracker")
class TestEndJobIntegration:
    """JobTracker.end_job, the one step that ends a job, over real Redis."""

    def test_an_end_is_written_once(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _launched("end-once")
        get_cancellation_token(job)

        assert tracker.end_job(job, JobStatus.ERROR, "first") is JobEnd.ENDED
        first = str_client.get(meta_key(job))
        keys = _age_to(job, 100)
        assert tracker.end_job(job, JobStatus.CANCELLED, "second") is JobEnd.ALREADY_ENDED

        assert _status_and_message(job) == (JobStatus.ERROR, "first")
        assert str_client.get(meta_key(job)) == first
        _assert_ttls_within(keys, 100)

    def test_an_end_bounds_every_key_and_releases_the_slot(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _launched("end-bounds")
        get_cancellation_token(job)

        assert tracker.end_job(job, JobStatus.COMPLETED, None) is JobEnd.ENDED

        meta = tracker.get_job(job)
        assert meta is not None and meta.status is JobStatus.COMPLETED
        assert meta.completed_at is not None
        assert _status_and_message(job) == (JobStatus.COMPLETED, None)
        for key in _job_keys(job):
            assert RUNNING_STATE_TTL_SECONDS < str_client.ttl(key) <= TERMINAL_STATE_TTL_SECONDS
        assert str_client.get(ACTIVE_JOB_KEY) is None

    def test_an_outcome_recorded_without_the_record_completed_is_kept(self, tracker: JobTracker):
        job = _launched("end-outcome-kept")
        writer = get_optimization_writer(job)
        writer.set_status(JobStatus.CANCELLED)
        writer.set_error_message(CANCELLED_MESSAGE)

        assert tracker.end_job(job, JobStatus.ERROR, "late") is JobEnd.RECORD_COMPLETED

        assert _status_and_message(job) == (JobStatus.CANCELLED, CANCELLED_MESSAGE)
        meta = tracker.get_job(job)
        assert meta is not None and meta.status is JobStatus.COMPLETED

    @pytest.mark.parametrize("held", [JobStatus.PAUSED, JobStatus.CANCELLING])
    def test_a_job_that_is_not_running_ends_as_given(self, tracker: JobTracker, held: JobStatus):
        job = _launched(f"end-{held.value}")
        get_optimization_writer(job).set_status(held)

        assert tracker.end_job(job, JobStatus.CANCELLED, "stopped") is JobEnd.ENDED

        assert _status_and_message(job) == (JobStatus.CANCELLED, "stopped")

    def test_a_lapsed_record_is_not_recreated(self, tracker: JobTracker):
        job = _launched("end-lapsed")
        _lapse(job)

        assert tracker.end_job(job, JobStatus.ERROR, "late") is JobEnd.RECORD_GONE

        assert _job_keys(job) == []
        assert get_redis_client(binary=False).get(ACTIVE_JOB_KEY) == job

    def test_a_lapsed_record_is_written_once_when_asked(self, tracker: JobTracker):
        job = _launched("once")
        _lapse(job)

        first_end = tracker.end_job(job, JobStatus.ERROR, "first", create_if_missing=True)
        first = tracker.get_job(job)
        second_end = tracker.end_job(job, JobStatus.ERROR, "second", create_if_missing=True)

        assert (first_end, second_end) == (JobEnd.ENDED, JobEnd.ALREADY_ENDED)
        assert js.read_job_status(tracker, job).error_message == "first"
        again = tracker.get_job(job)
        assert first is not None and again is not None
        assert first.status is JobStatus.COMPLETED
        assert again.completed_at == first.completed_at
        assert tracker.get_active_job() is None
        assert tracker.get_current_job() == job

    def test_a_created_record_leaves_a_slot_and_a_pointer_another_job_holds(
        self, tracker: JobTracker
    ):
        str_client = get_redis_client(binary=False)
        job = _launched("mine")
        _lapse(job)
        str_client.set(ACTIVE_JOB_KEY, "other")
        tracker.register_created_job("other-draft")
        tracker.set_current_job("other-draft")

        assert (
            tracker.end_job(job, JobStatus.ERROR, NEVER_STARTED_MESSAGE, create_if_missing=True)
            is JobEnd.ENDED
        )

        assert str_client.get(ACTIVE_JOB_KEY) == "other"
        assert tracker.get_current_job() == "other-draft"

    def test_an_end_leaves_a_slot_another_job_holds(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _launched("end-not-mine")
        str_client.set(ACTIVE_JOB_KEY, "other")

        assert tracker.end_job(job, JobStatus.ERROR, "late") is JobEnd.ENDED

        assert str_client.get(ACTIVE_JOB_KEY) == "other"

    def test_an_unexpected_status_writes_nothing(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _launched("end-unexpected")
        before = {key: str_client.dump(key) for key in _job_keys(job)}
        ttls = {key: str_client.ttl(key) for key in before}

        assert (
            tracker.end_job(job, JobStatus.CANCELLED, None, expect=JobStatus.CREATED)
            is JobEnd.NOT_EXPECTED
        )

        assert {key: str_client.dump(key) for key in _job_keys(job)} == before
        assert all(str_client.ttl(key) <= ttl for key, ttl in ttls.items())
        assert str_client.get(ACTIVE_JOB_KEY) == job

    def test_a_status_that_is_not_terminal_is_refused(self, tracker: JobTracker):
        job = _launched("end-not-terminal")

        with pytest.raises(ValueError, match="terminal"):
            tracker.end_job(job, JobStatus.PAUSED, None)

        assert get_optimization_writer(job).get_status() == JobStatus.RUNNING

    @pytest.mark.parametrize("cleared", [True, False], ids=["cleared at the start", "never set"])
    def test_an_end_stores_the_report_it_is_given(self, tracker: JobTracker, cleared: bool):
        job = _launched("end-report")
        writer = get_optimization_writer(job)
        if cleared:
            writer.set_interrupted_move(None)

        lost = MoveReport.worker_ended()
        assert tracker.end_job(job, JobStatus.ERROR, "gone", interrupted_move=lost) is JobEnd.ENDED

        assert writer.get_interrupted_move() == lost
        ttl = get_redis_client(binary=False).ttl(f"{state_prefix(job)}:interrupted_move")
        assert RUNNING_STATE_TTL_SECONDS < ttl <= TERMINAL_STATE_TTL_SECONDS

    def test_an_end_keeps_the_report_the_worker_stored(self, tracker: JobTracker):
        job = _launched("end-report-kept")
        writer = get_optimization_writer(job)
        writer.set_interrupted_move(_REPORT)

        lost = MoveReport.worker_ended()
        assert tracker.end_job(job, JobStatus.ERROR, "gone", interrupted_move=lost) is JobEnd.ENDED

        assert writer.get_interrupted_move() == _REPORT

    def test_a_job_that_has_its_outcome_gets_no_report(self, tracker: JobTracker):
        job = _launched("end-report-late")
        writer = get_optimization_writer(job)
        writer.set_status(JobStatus.COMPLETED)

        lost = MoveReport.worker_ended()
        outcomes = [
            tracker.end_job(job, JobStatus.ERROR, "late", interrupted_move=lost) for _ in range(2)
        ]

        assert outcomes == [JobEnd.RECORD_COMPLETED, JobEnd.ALREADY_ENDED]
        assert writer.get_interrupted_move() is None


def _age_to(job_id: str, seconds: int) -> list[str]:
    """Leave every key of the job ``seconds`` to live, as after that much of its hour."""
    str_client = get_redis_client(binary=False)
    keys = _job_keys(job_id)
    assert keys
    for key in keys:
        assert str_client.expire(key, seconds)
    return keys


def _finished(job_id: str) -> str:
    """A job whose worker ran and exited through its own lifecycle."""
    _launched(job_id)
    with JobLifecycle(job_id):
        get_cancellation_token(job_id)
    return job_id


def _assert_ttls_within(keys: list[str], seconds: int) -> None:
    str_client = get_redis_client(binary=False)
    ttls = {key: str_client.ttl(key) for key in keys}
    assert all(0 < ttl <= seconds for ttl in ttls.values()), ttls


@pytest.mark.usefixtures("tracker")
class TestTerminalRecordLifetimeIntegration:
    """A finished job's record expires counted from its end; a read never renews it."""

    def test_a_full_read_of_a_finished_job_keeps_its_expiry(self, tracker: JobTracker):
        job = _finished("ttl-full")
        keys = _age_to(job, 100)

        assert build_optimization_response(job, "full", tracker).status == JobStatus.COMPLETED

        _assert_ttls_within(keys, 100)

    def test_a_plain_and_a_summary_read_keep_the_expiry(self, tracker: JobTracker):
        job = _finished("ttl-plain")
        keys = _age_to(job, 100)

        js.read_job_status(tracker, job)
        build_optimization_response(job, "summary", tracker)

        _assert_ttls_within(keys, 100)

    def test_a_read_of_a_never_started_job_keeps_its_expiry(self, tracker: JobTracker):
        job = _refused_after_lapse(tracker, "ttl-never")
        keys = _age_to(job, 100)

        response = build_optimization_response(job, "full", tracker)

        assert response.status == JobStatus.ERROR
        assert response.error_message == NEVER_STARTED_MESSAGE
        _assert_ttls_within(keys, 100)

    def test_a_read_does_not_finish_a_job_its_worker_left_unmarked(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _launched("ttl-unmarked")
        # The worker recorded its outcome and died before ending its record.
        get_optimization_writer(job).set_status(JobStatus.COMPLETED)

        build_optimization_response(job, "full", tracker)

        meta = tracker.get_job(job)
        assert meta is not None and meta.status is JobStatus.RUNNING
        _assert_ttls_within(_job_keys(job), RUNNING_STATE_TTL_SECONDS)
        assert str_client.get(ACTIVE_JOB_KEY) == job

        _lapse(job)

        assert tracker.get_active_job() is None
        assert str_client.get(ACTIVE_JOB_KEY) is None
        assert tracker.claim_active_job("ttl-next", 0)

    def test_a_lapsed_finished_job_reads_as_not_found(self, tracker: JobTracker):
        job = _finished("ttl-gone")
        tracker.set_current_job(job)
        _lapse(job)

        for read in (
            lambda: js.read_job_status(tracker, job),
            lambda: build_optimization_response(job, "full", tracker),
        ):
            with pytest.raises(HTTPException) as exc:
                read()
            assert exc.value.status_code == 404
            assert exc.value.detail == f"Job {job} not found"
        assert tracker.get_current_job() is None


@pytest.mark.usefixtures("tracker")
class TestJobLifecycleIntegration:
    """Integration tests with real Redis.

    Shares the module-level ``tracker`` fixture (real Redis via ``redis_server``,
    flushed per test) rather than depending on ``redis_server`` directly, so
    there is a single real-Redis setup path for this file.
    """

    def test_full_lifecycle_happy_path_bounds_every_job_key(self):
        """A clean run: RUNNING while the body executes, COMPLETED meta after exit,
        and then EVERY key the job owns — meta, state, and the cancellation token —
        carries a positive TTL. This is the authoritative "nothing leaks" check, and
        it exercises the real path the mocks can't: the tracker's str client
        sweeping the binary-valued state keys."""
        str_client = get_redis_client(binary=False)
        bin_client = get_redis_client(binary=True)

        job_id = _launched("integ-happy-1")
        with JobLifecycle(job_id):
            raw = bin_client.get(f"{state_prefix(job_id)}:status")
            assert raw is not None
            assert deserialize_obj(raw) == JobStatus.RUNNING
            # Touch the cancellation token so its job:{id}:cancel key exists too
            # — it was the key that previously leaked with no TTL.
            get_cancellation_token(job_id)

        job_raw = str_client.get(meta_key(job_id))
        assert job_raw is not None
        job_data = json.loads(job_raw)
        assert job_data["status"] == "completed"

        keys = list(str_client.scan_iter(match=job_scan_pattern(job_id)))
        assert keys, "expected the job to own at least its meta + state keys"
        for k in keys:
            assert str_client.ttl(k) > 0, f"{k} has no TTL after the terminal sweep"

    def test_full_lifecycle_error_path(self):
        bin_client = get_redis_client(binary=True)

        job_id = _launched("integ-error-1")
        with (
            pytest.raises(RuntimeError, match="injected"),
            JobLifecycle(job_id),
        ):
            raise RuntimeError("injected failure")

        error_raw = bin_client.get(f"{state_prefix(job_id)}:error_message")
        assert error_raw is not None
        error_msg = deserialize_obj(error_raw)
        assert "injected failure" in error_msg

    def test_running_keys_are_bounded(self):
        """While a job RUNS, every key it owns carries a positive, bounded TTL —
        so a hard-killed worker (which never reaches the terminal sweep) leaks
        nothing: its whole footprint lapses once the heartbeat stops beating.
        Write-time TTL bounds meta + state inline; one heartbeat beat bounds the
        cancellation token (its TTL comes from the namespace refresh, not inline)."""
        str_client = get_redis_client(binary=False)
        job_id = _launched("integ-running-1")
        with JobLifecycle(job_id) as lc:
            get_cancellation_token(job_id)
            # Drive one beat synchronously (no sleep) so the cancel key is swept too.
            lc.tracker.refresh_heartbeat(job_id)

            keys = list(str_client.scan_iter(match=job_scan_pattern(job_id)))
            assert keys, "expected the running job to own meta + state + cancel keys"
            for k in keys:
                ttl = str_client.ttl(k)
                assert 0 < ttl <= RUNNING_STATE_TTL_SECONDS, (
                    f"{k} unbounded/invalid TTL {ttl} while running"
                )


class TestJobLifecycleBranches:
    """__exit__ branch coverage (hand-mocked collaborators)."""

    @pytest.mark.usefixtures("seam_redis_mock")
    def test_exit_no_exception_sets_completed_without_heartbeat_thread(self) -> None:
        """__exit__ is the single owner of terminal status: no exception → COMPLETED
        and no error message. With no heartbeat thread there is nothing to join, and
        the terminal status is still written."""
        lc = JobLifecycle("no-thread")
        lc.tracker = MagicMock()
        assert not lc._heartbeat.is_alive()  # never started — nothing to join

        lc.__exit__(None, None, None)

        lc.tracker.end_job.assert_called_once_with("no-thread", JobStatus.COMPLETED, None)


def _call(
    tracker: MagicMock,
    make_writer: MagicMock,
    spawn_target: MagicMock | None = None,
    keep_alive: MagicMock | None = None,
    watch: MagicMock | None = None,
) -> int | None:
    """Run ``launch_job`` with the keep-alive and watch threads patched, so none outlives a test."""
    with (
        patch(f"{_JC}._start_launch_keep_alive", MagicMock() if keep_alive is None else keep_alive),
        patch(f"{_JC}._start_worker_watch", MagicMock() if watch is None else watch),
    ):
        return launch_job(
            tracker=tracker,
            job_id="job-1",
            config_json="{}",
            make_writer=make_writer,
            spawn_target=spawn_target or MagicMock(),
            spawn_args=("a",),
        )


@pytest.mark.parametrize(
    ("current", "detail"),
    [
        pytest.param(JobStatus.CREATED, "A job is already running", id="slot_held"),
        pytest.param(JobStatus.CANCELLED, "expected status 'created'", id="not_a_draft"),
    ],
)
def test_claim_failure_raises_409_without_spawning(current: JobStatus, detail: str) -> None:
    tracker = MagicMock()
    tracker.claim_active_job.return_value = False
    make_writer = MagicMock()
    make_writer.return_value.get_status.return_value = current

    with patch(f"{_JC}.multiprocessing") as mp, pytest.raises(HTTPException) as exc:
        _call(tracker, make_writer)

    assert exc.value.status_code == 409
    assert detail in exc.value.detail
    tracker.start_claimed_job.assert_not_called()
    tracker.end_job.assert_not_called()
    mp.get_context.assert_not_called()


def test_a_failed_start_ends_the_job_as_error_and_503() -> None:
    tracker = MagicMock()
    tracker.claim_active_job.return_value = True
    tracker.start_claimed_job.side_effect = RuntimeError("redis down")
    make_writer = MagicMock()

    with pytest.raises(HTTPException) as exc:
        _call(tracker, make_writer)

    assert exc.value.status_code == 503
    tracker.end_job.assert_called_once_with(
        "job-1", JobStatus.ERROR, "Failed to initialize job state: redis down"
    )


def test_a_failed_spawn_ends_the_job_as_error_and_500() -> None:
    tracker = MagicMock()
    tracker.claim_active_job.return_value = True
    make_writer = MagicMock()

    with patch(f"{_JC}.reap_finished_children"), patch(f"{_JC}.multiprocessing") as mp:
        proc = MagicMock()
        proc.start.side_effect = OSError("no fork")
        mp.get_context.return_value.Process.return_value = proc
        with pytest.raises(HTTPException) as exc:
            _call(tracker, make_writer)

    assert exc.value.status_code == 500
    tracker.end_job.assert_called_once_with(
        "job-1", JobStatus.ERROR, "Failed to start job process: no fork"
    )


@pytest.mark.parametrize(
    "pid",
    [
        pytest.param(4321, id="pid_registered_and_returned"),
        pytest.param(None, id="no_pid_skips_registration"),
    ],
)
def test_success_returns_pid_and_registers_only_when_present(pid: int | None) -> None:
    tracker = MagicMock()
    tracker.claim_active_job.return_value = True
    make_writer = MagicMock()

    with patch(f"{_JC}.reap_finished_children"), patch(f"{_JC}.multiprocessing") as mp:
        proc = MagicMock()
        proc.pid = pid
        mp.get_context.return_value.Process.return_value = proc
        result = _call(tracker, make_writer)

    assert result == pid
    if pid is None:
        tracker.register_job.assert_not_called()
    else:
        tracker.register_job.assert_called_once_with("job-1", pid)


def _armed_watch(job_id: str) -> None:
    """Register an armed watch for the job, as ``launch_job`` does, with no thread running."""
    job_control._watches[job_id] = job_control._WorkerWatch(thread=MagicMock())


@pytest.fixture
def lost_run(tmp_path) -> Generator[MagicMock, None, None]:
    """The state job_control reads of a job whose worker is gone: never granted its writes."""
    reader = MagicMock()
    reader.get_write_authorization.return_value = None
    reader.get_interrupted_move.return_value = None
    reader.get_last_results_path.return_value = tmp_path
    with patch(f"{_JC}.get_optimization_reader", return_value=reader):
        yield reader


@pytest.mark.usefixtures("lost_run")
class TestWorkerWatch:
    """The launcher's watch of a worker it spawned (mocked collaborators)."""

    def test_launch_starts_the_watch_for_the_worker_it_recorded(self):
        tracker = MagicMock()
        tracker.claim_active_job.return_value = True
        watch = MagicMock()
        recorded: list[object] = []
        watch.side_effect = lambda *_: recorded.append(job_control._launched.get("job-1"))

        with patch(f"{_JC}.reap_finished_children"), patch(f"{_JC}.multiprocessing") as mp:
            proc = mp.get_context.return_value.Process.return_value
            proc.pid = 4321
            _call(tracker, MagicMock(), watch=watch)

        watch.assert_called_once_with(tracker, "job-1", proc)
        assert recorded == [proc]

    def test_a_failed_spawn_starts_no_watch(self):
        tracker = MagicMock()
        tracker.claim_active_job.return_value = True
        watch = MagicMock()

        with patch(f"{_JC}.reap_finished_children"), patch(f"{_JC}.multiprocessing") as mp:
            mp.get_context.return_value.Process.return_value.start.side_effect = OSError("no fork")
            with pytest.raises(HTTPException):
                _call(tracker, MagicMock(), watch=watch)

        watch.assert_not_called()
        assert "job-1" not in job_control._watches

    def test_the_watch_ends_the_job_of_a_worker_that_exited(self):
        tracker = MagicMock()
        tracker.end_job.return_value = JobEnd.ENDED
        process = _FakeProcess(exits_on="join", exitcode=-9)
        process.join()
        _armed_watch("j1")

        end_exited_worker_job(tracker, "j1", process)
        end_exited_worker_job(tracker, "j1", process)

        tracker.end_job.assert_called_once_with(
            "j1", JobStatus.ERROR, WORKER_EXITED_MESSAGE, interrupted_move=None
        )

    @pytest.mark.parametrize(
        ("authorization", "lost"),
        [
            pytest.param(None, False, id="never asked"),
            pytest.param({"state": "requesting", "id": None, "approver": None}, False, id="asking"),
            pytest.param({"state": "awaiting", "id": "r", "approver": None}, False, id="waiting"),
            pytest.param({"state": "granted", "id": "r", "approver": "web"}, True, id="held"),
            pytest.param({"state": "ended", "id": "r", "approver": "web"}, True, id="held, ended"),
        ],
    )
    @pytest.mark.parametrize("by", ["watch", "shutdown"])
    @pytest.mark.usefixtures("shutdown_seams")
    def test_a_run_lost_while_it_could_write_says_its_knobs_are_unknown(
        self, lost_run, tmp_path, by, authorization, lost
    ):
        lost_run.get_write_authorization.return_value = authorization
        tracker = MagicMock()

        def end_job(*_args, interrupted_move):
            lost_run.get_interrupted_move.return_value = interrupted_move
            return JobEnd.ENDED

        tracker.end_job.side_effect = end_job
        process = _FakeProcess(exits_on="join", exitcode=-9)
        if by == "watch":
            process.join()
            _armed_watch("j1")
            end_exited_worker_job(tracker, "j1", process)
        else:
            _record("j1", process)
            stop_launched_jobs(tracker, grace_s=0)

        expected = MoveReport.worker_ended() if lost else None
        tracker.end_job.assert_called_once()
        assert tracker.end_job.call_args.kwargs == {"interrupted_move": expected}
        kept = tmp_path / "interrupted_move.json"
        assert kept.exists() is lost
        if lost:
            assert MoveReport.model_validate_json(kept.read_text()) == expected

    def test_the_results_keep_the_report_the_worker_stored(self, lost_run, tmp_path):
        lost_run.get_write_authorization.return_value = {"approver": "web"}
        lost_run.get_interrupted_move.return_value = _REPORT
        tracker = MagicMock()
        tracker.end_job.return_value = JobEnd.ENDED
        _armed_watch("j1")

        end_exited_worker_job(tracker, "j1", _FakeProcess(exits_on="join"))

        kept = (tmp_path / "interrupted_move.json").read_text()
        assert MoveReport.model_validate_json(kept) == _REPORT

    def test_a_job_that_had_ended_leaves_its_results_alone(self, lost_run, tmp_path):
        lost_run.get_write_authorization.return_value = {"approver": "web"}
        lost_run.get_interrupted_move.return_value = _REPORT
        tracker = MagicMock()
        tracker.end_job.return_value = JobEnd.ALREADY_ENDED
        _armed_watch("j1")

        end_exited_worker_job(tracker, "j1", _FakeProcess(exits_on="join"))

        assert list(tmp_path.iterdir()) == []

    def test_a_state_that_cannot_be_read_does_not_keep_the_job_from_ending(self, lost_run):
        lost_run.get_write_authorization.side_effect = TypeError("corrupt")
        tracker = MagicMock()
        tracker.end_job.return_value = JobEnd.ENDED
        _armed_watch("j1")

        end_exited_worker_job(tracker, "j1", _FakeProcess(exits_on="join"))

        tracker.end_job.assert_called_once_with(
            "j1", JobStatus.ERROR, WORKER_EXITED_MESSAGE, interrupted_move=None
        )

    def test_a_job_the_shutdown_took_is_left_to_the_shutdown(self, shutdown_seams):
        tracker = MagicMock()
        tracker.end_job.return_value = JobEnd.ENDED
        process = _FakeProcess(exits_on="terminate")
        _record("j1", process)
        _armed_watch("j1")
        shutdown_seams["make_writer"].side_effect = [_writer()]

        stop_launched_jobs(tracker, grace_s=0)
        end_exited_worker_job(tracker, "j1", process)

        assert tracker.end_job.call_args_list == [
            call("j1", JobStatus.CANCELLED, SHUTDOWN_KILLED_MESSAGE, interrupted_move=None)
        ]

    def test_a_failed_write_is_logged_and_not_raised(self, caplog):
        tracker = MagicMock()
        tracker.end_job.side_effect = redis_exceptions.ConnectionError("redis down")
        process = _FakeProcess(exits_on="join", exitcode=-9)
        process.join()
        _armed_watch("j1")

        end_exited_worker_job(tracker, "j1", process)

        assert "Could not record the end of job j1; its keys expire" in caplog.text

    def test_the_worker_exit_message_states_the_exit_and_the_shutdowns_hint(self):
        assert WORKER_EXITED_MESSAGE == (
            "The worker process exited before the run ended; check the machine before the next run."
        )
        assert SHUTDOWN_KILLED_MESSAGE.endswith(CHECK_THE_MACHINE)


class TestLaunchKeepAlive:
    """The launcher's keep-alive of a spawning job's keys (mocked collaborators)."""

    def test_the_keep_alive_thread_ends_itself(self):
        with (
            patch(f"{_JC}.keep_launch_alive", return_value=False) as keep,
            patch(f"{_JC}.HEARTBEAT_INTERVAL_SECONDS", 0),
            patch("osprey_optimizer.utils.interval_thread.logger") as thread_logger,
        ):
            keep_alive = job_control._start_launch_keep_alive(MagicMock(), "job-1")
            assert keep_alive._thread is not None
            keep_alive._thread.join(timeout=HEARTBEAT_INTERVAL_SECONDS)

        assert not keep_alive.is_alive()
        keep.assert_called_once()
        thread_logger.warning.assert_not_called()

    def test_launch_starts_the_keep_alive_before_the_spawn(self):
        tracker = MagicMock()
        tracker.claim_active_job.return_value = True
        keep_alive = MagicMock()
        parent = MagicMock()
        parent.attach_mock(keep_alive, "keep_alive")

        with patch(f"{_JC}.reap_finished_children"), patch(f"{_JC}.multiprocessing") as mp:
            proc = mp.get_context.return_value.Process.return_value
            proc.pid = 4321
            parent.attach_mock(proc.start, "spawn")
            _call(tracker, MagicMock(), keep_alive=keep_alive)

        assert parent.mock_calls[:2] == [call.keep_alive(tracker, "job-1"), call.spawn()]

    def test_spawn_oserror_stops_the_keep_alive(self):
        tracker = MagicMock()
        tracker.claim_active_job.return_value = True
        keep_alive = MagicMock()
        parent = MagicMock()
        parent.attach_mock(keep_alive.return_value.stop, "stop")
        parent.attach_mock(tracker.end_job, "end_job")

        with patch(f"{_JC}.reap_finished_children"), patch(f"{_JC}.multiprocessing") as mp:
            mp.get_context.return_value.Process.return_value.start.side_effect = OSError("no")
            with pytest.raises(HTTPException):
                _call(tracker, MagicMock(), keep_alive=keep_alive)

        assert [name for name, _, _ in parent.mock_calls] == ["stop", "end_job"]


def test_read_job_status_builds_response_from_meta_and_state() -> None:
    tracker = MagicMock()
    tracker.get_job.return_value = JobMeta(
        job_id="job-1",
        pid=1,
        status=JobStatus.RUNNING,
        created_at=1700000000.0,
    )
    reader = MagicMock()
    reader.get_status.return_value = JobStatus.RUNNING
    reader.get_logs.return_value = "log line"
    reader.get_error_message.return_value = None
    awaiting = {"state": "awaiting", "id": "req-1", "owner": "alice"}
    reader.get_write_authorization.return_value = awaiting
    reader.get_start_notice.return_value = "Nelder-Mead may not move"
    reader.get_interrupted_move.return_value = _REPORT
    with patch(f"{_JS}.get_optimization_reader", return_value=reader) as create_state:
        resp = js.read_job_status(tracker, "job-1")

    # Meta-derived fields exercise the coercion + ISO formatting (the real logic).
    assert resp.job_id == "job-1"
    assert resp.job_type is JobType.OPTIMIZATION
    assert resp.created_at == "2023-11-14T22:13:20+00:00"  # 1700000000.0 as UTC ISO
    # The live reader is built for the requested job.
    create_state.assert_called_once_with("job-1")
    # Reader values are surfaced onto the response, using distinguishable values so a
    # hardcoded status or a status/logs field swap fails.
    assert resp.status is JobStatus.RUNNING
    assert resp.logs == "log line"
    # A run waiting on an approval says so on the plain read, not only with detail=.
    assert resp.write_authorization == awaiting
    assert resp.interrupted_move == _REPORT
    # The start notice describes a draft: a running job no longer carries it.
    assert resp.start_notice is None


def test_read_job_status_carries_a_drafts_start_notice() -> None:
    tracker = MagicMock()
    tracker.get_job.return_value = JobMeta(
        job_id="job-1", pid=0, status=JobStatus.CREATED, created_at=1700000000.0
    )
    reader = MagicMock()
    reader.get_status.return_value = JobStatus.CREATED
    reader.get_logs.return_value = ""
    reader.get_error_message.return_value = None
    reader.get_write_authorization.return_value = None
    reader.get_start_notice.return_value = "Nelder-Mead may not move"
    reader.get_interrupted_move.return_value = None
    with patch(f"{_JS}.get_optimization_reader", return_value=reader):
        resp = js.read_job_status(tracker, "job-1")
    assert resp.start_notice == "Nelder-Mead may not move"


def test_read_job_status_404_when_meta_missing() -> None:
    tracker = MagicMock()
    tracker.get_job.return_value = None
    with pytest.raises(HTTPException) as exc:
        js.read_job_status(tracker, "missing")
    assert exc.value.status_code == 404
    assert exc.value.detail == "Job missing not found"


def test_load_job_meta_500_on_corrupt_meta() -> None:
    """The tracker's ValidationError is mapped to a 500 at this single read seam."""
    tracker = MagicMock()
    tracker.get_job.side_effect = _corrupt_meta_error()
    with pytest.raises(HTTPException) as exc:
        js.load_job_meta(tracker, "job-1")
    assert exc.value.status_code == 500
    assert "Corrupt job metadata for job job-1" in str(exc.value.detail)


@pytest.mark.usefixtures("tracker")
class TestJobLifecycleSlotIntegration:
    """The single active slot over real Redis: a worker never takes it back."""

    def test_a_worker_that_lost_the_slot_does_not_take_it_from_the_new_holder(self):
        str_client = get_redis_client(binary=False)
        tracker = JobTracker()
        old = _launched("slot-old")
        tracker.end_job(old, JobStatus.CANCELLED, None)  # ended before its worker got going
        assert tracker.claim_active_job("slot-new", 0)

        with pytest.raises(JobSlotLostError):
            JobLifecycle(old).__enter__()

        assert str_client.get(ACTIVE_JOB_KEY) == "slot-new"

    def test_a_worker_whose_job_record_lapsed_leaves_a_terminal_error_record(
        self, tracker: JobTracker
    ):
        """The job's keys lapsed during a slow spawn while the slot stayed: the
        worker refuses to start and the job ends as a readable error."""
        str_client = get_redis_client(binary=False)
        job = _refused_after_lapse(tracker, "lapsed")

        meta = tracker.get_job(job)
        assert meta is not None
        assert meta.status is JobStatus.COMPLETED
        for read in (
            js.read_job_status(tracker, job),
            build_optimization_response(job, "full", tracker),
        ):
            assert read.status == JobStatus.ERROR
            assert read.error_message == NEVER_STARTED_MESSAGE
        for key in (
            meta_key(job),
            f"{state_prefix(job)}:status",
            f"{state_prefix(job)}:error_message",
        ):
            assert RUNNING_STATE_TTL_SECONDS < str_client.ttl(key) <= TERMINAL_STATE_TTL_SECONDS
        assert str_client.get(ACTIVE_JOB_KEY) != job
        assert tracker.get_current_job() == job
        assert not str_client.exists(heartbeat_key(job))

    def test_a_pause_landed_during_the_spawn_survives_the_worker_starting(self):
        job_id = _launched("slot-paused")
        writer = get_optimization_writer(job_id)
        assert writer.set_status_cas(JobStatus.RUNNING, JobStatus.PAUSED)

        lc = JobLifecycle(job_id)
        lc.__enter__()
        try:
            assert writer.get_status() == JobStatus.PAUSED
        finally:
            lc.__exit__(None, None, None)


def _job_keys(job_id: str) -> list[str]:
    return list(get_redis_client(binary=False).scan_iter(match=job_scan_pattern(job_id)))


def _lapse_to_one_second(job_id: str) -> list[str]:
    """Leave every key of the job one second to live, as after 59 s without upkeep."""
    str_client = get_redis_client(binary=False)
    keys = _job_keys(job_id)
    for key in keys:
        assert str_client.pexpire(key, 1000)
    return keys


@pytest.mark.usefixtures("tracker")
class TestLaunchKeepAliveIntegration:
    """The launcher keeps a spawning job's keys alive until the worker's heartbeat does."""

    def test_the_launcher_keeps_a_spawning_jobs_keys_alive(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _launched("keepalive-spawning")
        get_cancellation_token(job)
        keys = _lapse_to_one_second(job)
        assert {meta_key(job), cancellation_key(job)} <= set(keys)

        assert job_control.keep_launch_alive(tracker, job) is True

        for key in keys:
            assert 1000 < str_client.pttl(key) <= RUNNING_STATE_TTL_SECONDS * 1000, key

    def test_the_keep_alive_hands_over_to_the_worker_heartbeat(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _launched("keepalive-handover")
        lc = JobLifecycle(job)
        lc.__enter__()
        try:
            keys = _lapse_to_one_second(job)

            assert job_control.keep_launch_alive(tracker, job) is False

            for key in keys:
                assert str_client.pttl(key) <= 1000, key
        finally:
            lc._heartbeat.stop(timeout=HEARTBEAT_INTERVAL_SECONDS + 1)

    def test_the_keep_alive_never_shortens_a_terminal_job(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _launched("keepalive-terminal")
        assert tracker.end_job(job, JobStatus.COMPLETED, None) is JobEnd.ENDED

        assert job_control.keep_launch_alive(tracker, job) is False

        assert str_client.ttl(meta_key(job)) > RUNNING_STATE_TTL_SECONDS

    def test_the_keep_alive_stops_for_a_worker_that_died_before_registering(
        self, tracker: JobTracker
    ):
        str_client = get_redis_client(binary=False)
        job = _launched("keepalive-dead-worker")
        dead = _FakeProcess(exits_on="join")
        dead.join()
        _record(job, dead)
        keys = _lapse_to_one_second(job)

        assert job_control.keep_launch_alive(tracker, job) is False

        for key in keys:
            assert str_client.pttl(key) <= 1000, key

    def test_the_keep_alive_stops_once_the_job_keys_are_gone(self, tracker: JobTracker):
        str_client = get_redis_client(binary=False)
        job = _launched("keepalive-gone")
        str_client.delete(*_job_keys(job))

        assert job_control.keep_launch_alive(tracker, job) is False


# --- Service shutdown: job_control.stop_launched_jobs -----------------------------

_SPAWN = multiprocessing.get_context("spawn")


class _FakeProcess:
    """A worker process that exits at a chosen point of the shutdown.

    ``exits_on``: "join" (within the grace), "terminate", "kill", or "never".
    """

    def __init__(self, exits_on: str, exitcode: int = 0) -> None:
        self._exits_on = exits_on
        self._alive = True
        self._exitcode = exitcode
        self.pid = 4321
        self.calls: list[str] = []

    def is_alive(self) -> bool:
        return self._alive

    @property
    def exitcode(self) -> int | None:
        return None if self._alive else self._exitcode

    def _event(self, name: str) -> None:
        self.calls.append(name)
        if name == self._exits_on:
            self._alive = False

    def join(self, timeout: float | None = None) -> None:
        del timeout
        if self.calls and self.calls[-1] in ("terminate", "kill"):
            return
        self._event("join")

    def terminate(self) -> None:
        self._event("terminate")

    def kill(self) -> None:
        self._event("kill")


def _writer(*statuses: JobStatus) -> MagicMock:
    """A state writer whose successive ``get_status`` reads return ``statuses``."""
    writer = MagicMock()
    writer.get_status.side_effect = list(statuses)
    writer.set_status_cas.return_value = True
    return writer


@pytest.fixture
def shutdown_seams() -> Generator[dict[str, MagicMock], None, None]:
    """Patch the cancel path's collaborators where job_control looks them up."""
    with (
        patch(f"{_JC}.cancel_with_reread") as cancel,
        patch(f"{_JC}.get_optimization_writer") as make_writer,
        patch(f"{_JC}.get_cancellation_token") as get_token,
    ):
        yield {"cancel": cancel, "make_writer": make_writer, "get_token": get_token}


def _record(job_id: str, process: object) -> None:
    job_control._launched[job_id] = process  # type: ignore[assignment]


@pytest.mark.usefixtures("lost_run")
class TestStopLaunchedJobs:
    """Mocked collaborators: what the shutdown calls, and in what order."""

    def test_running_job_is_cancelled_through_the_cancel_path(self, shutdown_seams):
        """The shutdown cancels like POST /jobs/{id}/cancel: cancel_with_reread with the
        job's own writer and token. A worker that then stops on its own recorded its
        terminal status itself, so it is left as is and never terminated."""
        tracker = MagicMock()
        tracker.end_job.return_value = JobEnd.RECORD_COMPLETED
        process = _FakeProcess(exits_on="join")
        _record("j1", process)
        cancel_writer = _writer()
        shutdown_seams["make_writer"].side_effect = [cancel_writer]

        stop_launched_jobs(tracker, grace_s=5)

        shutdown_seams["cancel"].assert_called_once_with(
            "j1", cancel_writer, shutdown_seams["get_token"].return_value, tracker
        )
        shutdown_seams["get_token"].assert_called_once_with("j1")
        assert process.calls == ["join"]
        # The end step keeps the CANCELLED the worker recorded (the script's guard).
        tracker.end_job.assert_called_once()
        assert tracker.end_job.call_args.args[:2] == ("j1", JobStatus.ERROR)
        assert "j1" not in job_control._launched

    @pytest.mark.parametrize("exits_on", ["terminate", "kill"])
    def test_worker_past_the_grace_is_ended_and_the_job_cancelled(
        self, shutdown_seams, exits_on: str
    ):
        """A worker still running after the grace is terminated, then killed if that
        does not end it; the job is ended CANCELLED with the shutdown reason and its
        slot released at once (end_job), not when the heartbeat TTL lapses."""
        tracker = MagicMock()
        process = _FakeProcess(exits_on=exits_on)
        _record("j1", process)
        shutdown_seams["make_writer"].side_effect = [_writer()]

        stop_launched_jobs(tracker, grace_s=0)

        expected = ["join", "terminate"] + (["kill"] if exits_on == "kill" else [])
        assert process.calls == expected
        tracker.end_job.assert_called_once_with(
            "j1", JobStatus.CANCELLED, SHUTDOWN_KILLED_MESSAGE, interrupted_move=None
        )

    def test_worker_that_exits_without_an_outcome_ends_the_job_as_error(self, shutdown_seams):
        tracker = MagicMock()
        _record("j1", _FakeProcess(exits_on="join", exitcode=-11))
        shutdown_seams["make_writer"].side_effect = [_writer()]

        stop_launched_jobs(tracker, grace_s=5)

        tracker.end_job.assert_called_once()
        job_id, new, message = tracker.end_job.call_args.args
        assert (job_id, new) == ("j1", JobStatus.ERROR)
        assert "code -11" in message

    def test_a_worker_that_survives_the_kill_keeps_its_slot(self, shutdown_seams):
        """Freeing the slot under a live process could let a second job drive the
        machine beside it, so that one is left to the heartbeat TTL."""
        tracker = MagicMock()
        _record("j1", _FakeProcess(exits_on="never"))
        shutdown_seams["make_writer"].side_effect = [_writer()]

        stop_launched_jobs(tracker, grace_s=0)

        tracker.end_job.assert_not_called()

    def test_a_failed_cancel_still_stops_the_worker(self, shutdown_seams):
        """Redis down at shutdown: the cancel raises, and the worker is still waited
        for and ended rather than left running past the service."""
        tracker = MagicMock()
        process = _FakeProcess(exits_on="terminate")
        _record("j1", process)
        shutdown_seams["cancel"].side_effect = RuntimeError("redis down")
        shutdown_seams["make_writer"].side_effect = [_writer()]

        stop_launched_jobs(tracker, grace_s=0)

        assert process.calls == ["join", "terminate"]
        tracker.end_job.assert_called_once_with(
            "j1", JobStatus.CANCELLED, SHUTDOWN_KILLED_MESSAGE, interrupted_move=None
        )

    def test_only_running_workers_are_stopped(self, shutdown_seams):
        tracker = MagicMock()
        finished = _FakeProcess(exits_on="join")
        finished.join()
        _record("done", finished)

        stop_launched_jobs(tracker, grace_s=0)

        shutdown_seams["cancel"].assert_not_called()
        tracker.end_job.assert_not_called()

    def test_shutdown_writes_no_setpoint(self, shutdown_seams):
        """No automatic restore: a stopped run holds the machine where it is. The
        shutdown loads no environment, so it cannot write one."""
        tracker = MagicMock()
        _record("j1", _FakeProcess(exits_on="terminate"))
        shutdown_seams["make_writer"].side_effect = [_writer()]

        with (
            patch(
                "osprey_optimizer.services.plugin_registry.EnvironmentRegistry.load_environment"
            ) as load_env,
            patch(
                "osprey_optimizer.services.execution.ExecutionService._restore_on_completion"
            ) as restore,
        ):
            stop_launched_jobs(tracker, grace_s=0)

        load_env.assert_not_called()
        restore.assert_not_called()

    def test_launch_records_the_worker_and_drops_finished_ones(self):
        tracker = MagicMock()
        tracker.claim_active_job.return_value = True
        _record("old", _FakeProcess(exits_on="join"))
        job_control._launched["old"].join()

        with patch(f"{_JC}.reap_finished_children"), patch(f"{_JC}.multiprocessing") as mp:
            proc = mp.get_context.return_value.Process.return_value
            proc.pid = 4321
            _call(tracker, MagicMock())

        assert job_control._launched == {"job-1": proc}

    def test_grace_defaults_to_the_env_setting(self, shutdown_seams, monkeypatch):
        monkeypatch.setenv(SHUTDOWN_GRACE_ENV, "0")
        process = _FakeProcess(exits_on="terminate")
        _record("j1", process)
        shutdown_seams["make_writer"].side_effect = [_writer()]

        stop_launched_jobs(MagicMock())

        assert process.calls == ["join", "terminate"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(None, DEFAULT_SHUTDOWN_GRACE_SECONDS, id="unset"),
        pytest.param("", DEFAULT_SHUTDOWN_GRACE_SECONDS, id="empty"),
        pytest.param("2.5", 2.5, id="number"),
        pytest.param("0", 0.0, id="zero"),
        pytest.param("soon", DEFAULT_SHUTDOWN_GRACE_SECONDS, id="not_a_number"),
        pytest.param("-1", DEFAULT_SHUTDOWN_GRACE_SECONDS, id="negative"),
        pytest.param("inf", DEFAULT_SHUTDOWN_GRACE_SECONDS, id="unbounded"),
    ],
)
def test_shutdown_grace_from_env(monkeypatch, raw: str | None, expected: float) -> None:
    if raw is None:
        monkeypatch.delenv(SHUTDOWN_GRACE_ENV, raising=False)
    else:
        monkeypatch.setenv(SHUTDOWN_GRACE_ENV, raw)
    assert shutdown_grace_seconds() == expected


def test_default_grace_fits_dockers_stop_grace() -> None:
    """Grace + terminate + kill waits stay under Docker's default 10 s stop grace."""
    assert DEFAULT_SHUTDOWN_GRACE_SECONDS + TERMINATE_WAIT_SECONDS + KILL_WAIT_SECONDS < 10


def _spawn(target, *args, ready_timeout: float = 60.0):  # type: ignore[no-untyped-def]
    """Start a spawn-context daemon worker and wait for it to report ready."""
    ready = _SPAWN.Event()
    process = _SPAWN.Process(target=target, args=(*args, ready), daemon=True)
    process.start()
    if not ready.wait(ready_timeout):
        process.kill()
        pytest.fail("worker never became ready")
    return process


class TestWorkerSignalHandler:
    """The worker's SIGTERM/SIGINT handler, in real spawn children (no Redis)."""

    def test_sigterm_cancels_the_run_through_its_token(self):
        """A worker signalled directly stops through the cancel path: its token
        raises CancellationError, the run returns, and the process exits 0 instead
        of dying of the signal."""
        process = _spawn(_shutdown_workers.signalled_token_loop)
        process.terminate()
        process.join(10)
        assert process.exitcode == 0

    def test_a_worker_that_never_stops_is_ended_by_the_deadline(self, monkeypatch):
        """After the first signal the kernel ends a worker that does not stop within
        the grace (SIGALRM at its default action), so multiprocessing's exit hook,
        which joins terminated daemon children without a timeout, stays bounded."""
        monkeypatch.setenv(SHUTDOWN_GRACE_ENV, "1")
        process = _spawn(_shutdown_workers.signalled_but_stuck)
        started = time.monotonic()
        process.terminate()
        process.join(10)
        assert process.exitcode == -signal.SIGALRM
        assert time.monotonic() - started < 5

    def test_a_second_signal_ends_the_worker_at_once(self, monkeypatch):
        monkeypatch.setenv(SHUTDOWN_GRACE_ENV, "30")
        process = _spawn(_shutdown_workers.signalled_but_stuck)
        process.terminate()
        # The handler resets SIGTERM to its default before it returns; poll briefly
        # until the second one is the one that lands on the default action.
        deadline = time.monotonic() + 5
        while process.is_alive() and time.monotonic() < deadline:
            process.terminate()
            process.join(0.1)
        assert process.exitcode == -signal.SIGTERM

    def test_not_installed_outside_a_worker(self):
        """The API process (and a test running a job in-process) keeps its handlers."""
        before = signal.getsignal(signal.SIGTERM)
        install_worker_signal_handlers()
        assert signal.getsignal(signal.SIGTERM) is before

    def test_a_signalled_cancel_reads_as_cancelled(self, monkeypatch):
        """The handler's flag makes every token in the worker report a cancel,
        whatever Redis holds, so check_cancellation and wait_if_paused both stop."""
        monkeypatch.setattr(cancellation, "_cancel_signalled", False)
        redis = MagicMock()
        redis.hgetall.return_value = {"cancelled": "0", "paused": "1"}
        token = cancellation.CancellationToken(redis_client=redis, redis_key="k")
        assert not token.is_cancelled()

        cancellation.cancel_on_signal()

        assert token.is_cancelled()
        with pytest.raises(CancellationError):
            token.wait_if_paused()


def _launch_worker(target, job_id: str):  # type: ignore[no-untyped-def]
    """Create and start a job as the API does, with a real spawn worker running ``target``."""
    tracker = JobTracker()
    ready = _SPAWN.Event()
    persist_created_job(
        tracker=tracker,
        job_id=job_id,
        payload_json="{}",
        make_writer=get_optimization_writer,
    )
    launch_job(
        tracker=tracker,
        job_id=job_id,
        config_json="{}",
        make_writer=get_optimization_writer,
        spawn_target=target,
        spawn_args=(job_id, ready),
    )
    assert ready.wait(60), "worker never became ready"
    return tracker, job_control._launched[job_id]


def _watch_settled(job_id: str) -> None:
    """Wait until the launcher's watch of the job's worker has done its work."""
    watch = getattr(job_control, "_watches", {}).get(job_id)
    assert watch is not None, f"the launcher started no watch for job {job_id}"
    watch.thread.join(30)
    assert not watch.thread.is_alive(), f"the watch of job {job_id} never ended"


@pytest.mark.usefixtures("tracker")
class TestStopLaunchedJobsIntegration:
    """Real Redis and real spawn workers: the shutdown end to end."""

    def test_a_cooperative_worker_records_its_own_cancel(self):
        tracker, process = _launch_worker(_shutdown_workers.cooperative_job, "shutdown-coop")

        stop_launched_jobs(tracker, grace_s=30)
        _watch_settled("shutdown-coop")

        assert process.exitcode == 1  # the CancellationError propagates out of the run
        writer = get_optimization_writer("shutdown-coop")
        assert writer.get_status() == JobStatus.CANCELLED
        assert writer.get_error_message() == CANCELLED_MESSAGE
        assert tracker.get_active_job() is None

    def test_a_stuck_worker_is_killed_and_its_slot_freed(self):
        tracker, process = _launch_worker(_shutdown_workers.stubborn_job, "shutdown-stuck")
        started = time.monotonic()

        stop_launched_jobs(tracker, grace_s=0.5)
        _watch_settled("shutdown-stuck")

        elapsed = time.monotonic() - started
        assert process.exitcode == -signal.SIGKILL
        assert elapsed < 0.5 + TERMINATE_WAIT_SECONDS + KILL_WAIT_SECONDS + 2
        writer = get_optimization_writer("shutdown-stuck")
        assert writer.get_status() == JobStatus.CANCELLED
        assert writer.get_error_message() == SHUTDOWN_KILLED_MESSAGE
        str_client = get_redis_client(binary=False)
        assert str_client.get(ACTIVE_JOB_KEY) is None
        assert tracker.claim_active_job("next-job", 0)


def _kill_mid_run(job_id: str, *, results_dir: Path | None = None) -> JobTracker:
    """Launch a real worker, make it the current job, and SIGKILL it mid-run.

    With *results_dir* its run held a write authorization and keeps its results there.
    """
    tracker, process = _launch_worker(_shutdown_workers.cooperative_job, job_id)
    if results_dir is not None:
        writer = get_optimization_writer(job_id)
        writer.set_write_authorization({"state": "granted", "id": "g", "approver": "web"})
        writer.set_last_results_path(results_dir)
    tracker.set_current_job(job_id)
    os.kill(process.pid, signal.SIGKILL)
    process.join(30)
    assert process.exitcode == -signal.SIGKILL
    _watch_settled(job_id)
    return tracker


@pytest.mark.usefixtures("tracker")
class TestWorkerWatchIntegration:
    """Real Redis and real spawn workers: the launcher ends the job of a worker that died."""

    def test_a_worker_killed_mid_run_ends_its_job_as_a_readable_error(self):
        job = "killed-mid-run"
        tracker = _kill_mid_run(job)

        status = js.read_job_status(tracker, job)
        assert status.status is JobStatus.ERROR
        expected = (
            "The worker process exited before the run ended; check the machine before the next run."
        )
        assert status.error_message == WORKER_EXITED_MESSAGE == expected
        full = build_optimization_response(job, "full", tracker)
        assert full.status is JobStatus.ERROR
        assert full.error_message == expected
        meta = tracker.get_job(job)
        assert meta is not None
        assert meta.status is JobStatus.COMPLETED
        str_client = get_redis_client(binary=False)
        keys = _job_keys(job)
        assert keys
        for key in keys:
            assert RUNNING_STATE_TTL_SECONDS < str_client.ttl(key) <= TERMINAL_STATE_TTL_SECONDS, (
                key
            )
        assert str_client.get(ACTIVE_JOB_KEY) is None
        assert tracker.claim_active_job("next-job", 0)
        assert tracker.get_current_job() == job

    def test_a_worker_killed_while_it_could_write_leaves_its_knobs_unknown(self, tmp_path):
        job = "killed-while-writing"
        tracker = _kill_mid_run(job, results_dir=tmp_path)

        lost = MoveReport.worker_ended()
        assert js.read_job_status(tracker, job).interrupted_move == lost
        assert build_optimization_response(job, "full", tracker).interrupted_move == lost
        kept = (tmp_path / "interrupted_move.json").read_text()
        assert MoveReport.model_validate_json(kept) == lost
        ttl = get_redis_client(binary=False).ttl(f"{state_prefix(job)}:interrupted_move")
        assert RUNNING_STATE_TTL_SECONDS < ttl <= TERMINAL_STATE_TTL_SECONDS

    def test_a_worker_that_recorded_its_own_cancel_is_left_as_it_ended(self):
        job = "cancelled-then-exited"
        tracker, process = _launch_worker(_shutdown_workers.cooperative_job, job)

        cancel_with_reread(job, get_optimization_writer(job), get_cancellation_token(job), tracker)
        process.join(30)
        _watch_settled(job)

        writer = get_optimization_writer(job)
        assert writer.get_status() is JobStatus.CANCELLED
        assert writer.get_error_message() == CANCELLED_MESSAGE

    def test_a_cancel_after_the_watch_ended_the_job_is_refused(self):
        job = "killed-then-cancelled"
        tracker = _kill_mid_run(job)
        writer = get_optimization_writer(job)
        assert writer.get_status() is JobStatus.ERROR

        with pytest.raises(HTTPException) as refused:
            cancel_with_reread(job, writer, get_cancellation_token(job), tracker)

        assert refused.value.status_code == 409
        assert "already error" in refused.value.detail
        assert writer.get_error_message() == WORKER_EXITED_MESSAGE

    def test_the_launchers_pid_write_after_the_watch_ended_the_job_changes_nothing(self):
        """The watch can end a job before the launcher writes its worker's PID."""
        job = _launched("ended-before-pid")
        tracker = JobTracker()
        assert tracker.end_job(job, JobStatus.ERROR, WORKER_EXITED_MESSAGE) is JobEnd.ENDED
        str_client = get_redis_client(binary=False)
        ended = str_client.get(meta_key(job))

        assert tracker.register_job(job, 4242) is False
        assert str_client.get(meta_key(job)) == ended
