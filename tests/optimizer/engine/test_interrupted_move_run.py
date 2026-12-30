"""A run stopped inside a move that takes several writes: how it ends and what it leaves on record.

The worker's own function runs in this process on an environment file, with the real
engine, state, results and job lifecycle. The control system, Redis, the job tracker
and the write authorization are stand-ins.
"""

import functools
import json
import math
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import joblib
import numpy as np
import polars as pl
import pytest
import yaml
from sklearn.ensemble import RandomForestRegressor

from osprey_optimizer.api import job_status, optimization_status, runner
from osprey_optimizer.api.job_tracker import CANCELLED_MESSAGE, JobMeta, WorkerRegistration
from osprey_optimizer.environments.spec import EnvironmentFile
from osprey_optimizer.environments.travel import TRAVEL_FRACTION
from osprey_optimizer.events import EventType
from osprey_optimizer.models.config import OptimizationConfig
from osprey_optimizer.models.enums import JobStatus
from osprey_optimizer.models.exceptions import ConnectionError as OptimizerConnectionError
from osprey_optimizer.models.exceptions import (
    ControlSystemUnreachableError,
    OptimizerServiceError,
)
from osprey_optimizer.models.protocols import PVReading
from osprey_optimizer.models.state import MoveReport
from osprey_optimizer.optimization.state import get_optimization_reader, get_optimization_writer
from osprey_optimizer.optimization.surrogate.constructor import (
    pack_model_bundle,
    write_model_metadata,
)
from osprey_optimizer.optimization.xopt_backend import XoptOptimizer
from osprey_optimizer.results import build_run_details, initialize_results_dir
from osprey_optimizer.services import execution
from osprey_optimizer.services.draft_resolution import draft_max_steps, draft_writes
from osprey_optimizer.services.orchestration import hold_to_plan
from osprey_optimizer.services.plugin_registry import EnvironmentSnapshot
from osprey_optimizer.services.write_authorization import WritePlan, write_plan
from osprey_optimizer.utils.cancellation import get_cancellation_token

STEP = 1.0
"""The largest change per write of knob ``a``."""

WAY = TRAVEL_FRACTION * STEP

FAR = 3.0
"""Where the search sends knob ``a`` from 0: four writes away."""

SPEC = {
    "name": "knobs",
    "variables": {
        "a": {"setpoint": "A:SP", "readback": "A:RB", "min": -10, "max": 10, "step_size": 0.5},
        "b": {"setpoint": "B:SP", "readback": "B:RB", "min": -10, "max": 10, "step_size": 0.5},
    },
    "observables": {"obj": {"channel": "OBJ", "direction": "MINIMIZE"}},
    "readback_timeout_seconds": 0.1,
}


class Machine:
    """Knobs whose readback follows the setpoint; ``before_write`` is given each write's number."""

    def __init__(self) -> None:
        self.values = {"A:SP": 0.0, "A:RB": 0.0, "B:SP": 2.0, "B:RB": 2.0, "OBJ": 7.0}
        self.writes: list[dict[str, float]] = []
        self.attempts = 0
        """Every write sent, the ones that failed included."""
        self.before_write: Callable[[int], None] = lambda _number: None

    def read_one(self, channel: str) -> PVReading:
        return PVReading(value=self.values[channel])

    def read_many(self, channel_names: list[str]) -> dict[str, PVReading]:
        return {channel: self.read_one(channel) for channel in channel_names}

    def set_values(self, channel_inputs: dict[str, float]) -> None:
        self.attempts += 1
        self.before_write(len(self.writes) + 1)
        for channel, value in channel_inputs.items():
            if channel == "A:SP":
                assert abs(value - self.values[channel]) <= STEP, "the connector would refuse this"
        self.writes.append(dict(channel_inputs))
        for channel, value in channel_inputs.items():
            self.values[channel] = self.values[channel.replace(":SP", ":RB")] = value

    def check_connection(self, pv_name: str | None = None) -> bool:
        del pv_name
        return True


class MemoryRedis:
    """The few commands the job's state and its cancellation token use."""

    def __init__(self) -> None:
        self.data: dict[str, Any] = {}

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> bytes | None:
        return self.data.get(key)

    def set(self, key: str, value: Any, ex: int | None = None) -> None:
        del ex
        self.data[key] = value

    def delete(self, key: str) -> None:
        self.data.pop(key, None)

    def exists(self, key: str) -> bool:
        return key in self.data

    def incr(self, key: str) -> None:
        self.data[key] = str(int(self.data.get(key, b"0")) + 1).encode()

    def hset(self, key: str, field: str = "", value: Any = None, mapping: Any = None) -> None:
        fields = mapping if mapping is not None else {field: value}
        self.data.setdefault(key, {}).update(
            {k.encode(): v if isinstance(v, bytes) else str(v).encode() for k, v in fields.items()}
        )

    def hgetall(self, key: str) -> dict[bytes, bytes]:
        return self.data.get(key, {})


@pytest.fixture(autouse=True)
def redis(monkeypatch: pytest.MonkeyPatch) -> MemoryRedis:
    memory = MemoryRedis()
    monkeypatch.setattr("osprey_optimizer.utils.redis_client.get_redis_client", lambda **_: memory)
    return memory


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch) -> Machine:
    fake = Machine()
    monkeypatch.setattr(
        "osprey_optimizer.environments.interface.ConnectorInterface", lambda *_: fake
    )
    return fake


@pytest.fixture(autouse=True)
def limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """The channel limits; called, it gives knob ``a`` another largest change per write."""

    def make(max_step: float) -> None:
        channel = {"writable": True, "min_value": -10.0, "max_value": 10.0, "max_step": max_step}
        (tmp_path / "limits.json").write_text(json.dumps({"A:SP": channel}))

    section = {
        "type": "epics",
        "writes": "allowed",
        "limits_checking": {"enabled": True, "mode": "optional", "database_path": "limits.json"},
        "connector": {"epics": {}, "virtual_accelerator": {}},
    }
    (tmp_path / "config.yml").write_text(yaml.safe_dump({"control_system": section}))
    monkeypatch.setenv("CONFIG_FILE", str(tmp_path / "config.yml"))
    monkeypatch.setenv("OPTIMIZER_RESULTS_DIR", str(tmp_path / "results"))
    make(STEP)
    return make


@pytest.fixture
def snapshot() -> EnvironmentSnapshot:
    return EnvironmentSnapshot(
        name="knobs",
        revision="r1",
        channels={"a": "A:SP", "b": "B:SP"},
        content=EnvironmentFile.model_validate(SPEC),
    )


@pytest.fixture
def plans(monkeypatch: pytest.MonkeyPatch) -> list[WritePlan]:
    """Grants every plan a run asks for, and lists them."""
    asked: list[WritePlan] = []

    class Granted:
        def __init__(self, authority: Any, **_: Any) -> None:
            self._authority = authority

        def acquire(self, plan: WritePlan) -> None:
            asked.append(plan)
            self._authority.authorization = "0" * 32

        def release(self) -> None:
            self._authority.end("released")

    monkeypatch.setattr(execution, "RunAuthorization", Granted)
    return asked


@pytest.fixture
def draft(snapshot: EnvironmentSnapshot) -> Callable[..., OptimizationConfig]:
    """A resolved draft that tunes ``a`` within [-FAR, FAR]: two first evaluations, one more."""

    def make(**fields: Any) -> OptimizationConfig:
        config = OptimizationConfig(
            **{
                "environment_name": "knobs",
                "control_target": "va",
                "objective_name": "obj",
                "algorithm": "random",
                "variables": ["a"],
                "variable_overrides": {"a": {"min": -FAR, "max": FAR, "step_size": 0.5}},
                "n_initial_samples": 2,
                "n_iterations": 1,
                "on_complete": "hold",
                **fields,
            }
        )
        env = snapshot.build({"control_target": "va"})
        config.max_steps = draft_max_steps(config, env)
        config.writes = draft_writes(config, env)
        return config

    return make


@pytest.fixture
def run(
    machine: Machine, plans: list, snapshot: EnvironmentSnapshot, monkeypatch: pytest.MonkeyPatch
) -> Callable[[OptimizationConfig], SimpleNamespace]:
    """Runs a draft as the worker does; how its job ended, its report and its run directory.

    The search evaluates where the machine stands, then goes to ``a = FAR`` and stays.
    """
    del machine, plans  # wanted for what they stand in for
    monkeypatch.setattr("osprey_optimizer.optimization.runner.random.uniform", lambda _lo, hi: hi)
    monkeypatch.setattr(XoptOptimizer, "suggest", lambda _self: [{"a": FAR}])
    for name in ("stamp_owner", "setup_logging", "install_worker_signal_handlers"):
        monkeypatch.setattr(runner, name, lambda *_, **__: None)
    tracker = MagicMock()
    tracker.register_worker.return_value = WorkerRegistration.REGISTERED
    tracker.get_job.return_value = JobMeta(
        job_id="job", pid=1, status=JobStatus.RUNNING, created_at=0.0
    )
    monkeypatch.setattr("osprey_optimizer.api.job_tracker.JobTracker", lambda: tracker)

    def start(config: OptimizationConfig) -> SimpleNamespace:
        run_dir = initialize_results_dir(config, "job", environment=snapshot)
        error = None
        try:
            runner.run_optimization_process(
                "job",
                config.model_dump(),
                str(run_dir),
                environment=snapshot.model_dump(mode="json"),
            )
        except Exception as exc:
            error = exc
        tracker.end_job.assert_called_once()
        _job, status, message = tracker.end_job.call_args.args
        return SimpleNamespace(
            status=status,
            message=message,
            error=error,
            report=get_optimization_reader("job").get_interrupted_move(),
            dir=run_dir,
            details=build_run_details(str(run_dir)),
            tracker=tracker,
        )

    return start


def _cancel_at(number: int) -> Callable[[int], None]:
    """A cancel that arrives while write *number* goes out."""

    def hook(write: int) -> None:
        if write == number:
            get_cancellation_token("job").cancel()

    return hook


def _fail_at(number: int, error: Exception | None = None) -> Callable[[int], None]:
    def hook(write: int) -> None:
        if write == number:
            raise error or OptimizerConnectionError("gateway down")

    return hook


def _measured(run_dir: Path) -> list[float]:
    """The values of ``a`` the saved results hold."""
    return pl.read_parquet(run_dir / "results.parquet")["a"].to_list()


_SUGGEST = XoptOptimizer.suggest
"""The engine's own proposal, which the ``run`` fixture replaces."""

SEARCH = 1 + math.ceil(FAR / WAY)
"""The writes of the search: one where the machine stands, then the way to FAR; the next
evaluation is at FAR too and takes one more."""


# -- stopped in the search ---------------------------------------------------------------


def test_a_cancel_in_a_search_move_stops_it_between_the_points(run, draft, machine) -> None:
    machine.before_write = _cancel_at(3)
    ended = run(draft())

    assert (ended.status, ended.message) == (JobStatus.CANCELLED, CANCELLED_MESSAGE)
    assert len(machine.writes) == 3
    assert 0.5 < machine.values["A:SP"] < FAR - 0.5
    assert (ended.report.cause, ended.report.known, ended.report.between_points) == (
        "cancelled",
        True,
        True,
    )
    [knob] = ended.report.knobs
    assert (knob.name, knob.uncertain) == ("a", False)
    assert knob.last_written == pytest.approx(machine.values["A:SP"])
    assert ended.details.interrupted_move == ended.report
    assert _measured(ended.dir) == pytest.approx([0.0])


def test_a_failed_write_in_a_search_move_keeps_its_error_and_the_results(
    run, draft, machine
) -> None:
    machine.before_write = _fail_at(3)
    ended = run(draft())

    assert (ended.status, ended.message) == (JobStatus.ERROR, "gateway down")
    assert isinstance(ended.error, OptimizerConnectionError)
    assert ended.report.cause == "write_failed"
    assert ended.details.interrupted_move == ended.report
    assert _measured(ended.dir) == pytest.approx([0.0])
    # The failed write is the last one sent: none is tried again.
    assert (machine.attempts, len(machine.writes)) == (3, 2)


@pytest.mark.parametrize(
    ("hook", "failures"),
    [
        pytest.param(_cancel_at(3), 0, id="cancel"),
        pytest.param(_fail_at(3, ControlSystemUnreachableError("no answer")), 1, id="failure"),
    ],
)
def test_only_a_failure_is_told_as_a_failed_phase(
    draft, machine, plans, snapshot, tmp_path, monkeypatch, hook, failures
) -> None:
    del plans
    monkeypatch.setattr("osprey_optimizer.optimization.runner.random.uniform", lambda _lo, hi: hi)
    machine.before_write = hook
    config = draft()
    events: list[Any] = []
    service = execution.ExecutionService(
        results_dir=tmp_path / "results",
        control_key="job",
        environment_factory=functools.partial(snapshot.build_checked, max_steps=config.max_steps),
    )
    with pytest.raises(OptimizerServiceError):
        service.start_optimization(config, on_event=events.append)

    failed = [e.data.error_message for e in events if e.type == EventType.PHASE_FAILED]
    assert failed == ["no answer"] * failures


def test_the_results_that_cannot_be_saved_do_not_change_how_the_run_ends(
    run, draft, machine, monkeypatch
) -> None:
    machine.before_write = _cancel_at(3)
    monkeypatch.setattr(
        execution, "save_optimization_results", MagicMock(side_effect=OSError("disk full"))
    )
    ended = run(draft())
    assert ended.status is JobStatus.CANCELLED
    assert ended.details.interrupted_move == ended.report
    assert ended.report.cause == "cancelled"


# -- stopped in the last move --------------------------------------------------------------


def test_a_cancel_in_the_restore_ends_the_job_cancelled(run, draft, machine) -> None:
    machine.before_write = _cancel_at(SEARCH + 1 + 2)
    ended = run(draft(on_complete="restore"))

    assert (ended.status, ended.message) == (JobStatus.CANCELLED, CANCELLED_MESSAGE)
    assert len(machine.writes) == SEARCH + 1 + 2
    assert (ended.report.cause, ended.report.between_points) == ("cancelled", True)
    assert ended.details.interrupted_move == ended.report
    # The whole search was saved before the restore began, and stands.
    assert _measured(ended.dir) == pytest.approx([0.0, FAR, FAR])


def test_a_failed_write_in_the_restore_ends_the_job_as_a_failed_restore(
    run, draft, machine
) -> None:
    machine.before_write = _fail_at(SEARCH + 1 + 2)
    ended = run(draft(on_complete="restore"))

    assert ended.status is JobStatus.ERROR
    assert "writing its starting setpoints back failed: gateway down" in ended.message
    assert isinstance(ended.error.__cause__, OptimizerConnectionError)
    assert ended.report.cause == "write_failed"
    assert (machine.attempts, len(machine.writes)) == (SEARCH + 3, SEARCH + 2)


def test_the_restore_is_held_to_the_granted_ranges(run, draft, machine) -> None:
    def move(write: int) -> None:
        if write == SEARCH + 1:
            moved = {**machine.values, "A:SP": FAR + 2}
            machine.read_many = lambda channels: {c: PVReading(value=moved[c]) for c in channels}

    machine.before_write = move
    ended = run(draft(on_complete="restore"))

    assert ended.status is JobStatus.ERROR
    assert ended.report.cause == "moved_by_others"
    assert len(machine.writes) == SEARCH + 1


def test_a_cancel_while_the_best_point_is_applied_ends_the_job_cancelled(
    run, draft, machine
) -> None:
    # The start is the best point, so the last move goes back to it.
    def hook(write: int) -> None:
        machine.values["OBJ"] = 7.0 if write == 1 else 9.0
        _cancel_at(SEARCH + 1 + 2)(write)

    machine.before_write = hook
    ended = run(draft(on_complete="apply_best"))

    assert ended.status is JobStatus.CANCELLED
    assert (ended.report.cause, ended.report.between_points) == ("cancelled", True)
    assert _measured(ended.dir) == pytest.approx([0.0, FAR, FAR])


# -- not stopped ---------------------------------------------------------------------------


@pytest.mark.parametrize("changed_to", [0.2, 5.0])
def test_limits_changed_after_the_draft_change_neither_the_writes_nor_the_budget(
    run, draft, machine, plans, limits, changed_to
) -> None:
    config = draft(on_complete="restore")
    limits(changed_to)
    # A run starts without the report an earlier one left under its job.
    get_optimization_writer("job").set_interrupted_move(MoveReport.worker_ended())
    ended = run(config)

    assert (ended.status, ended.report, ended.details.interrupted_move) == (
        JobStatus.COMPLETED,
        None,
        None,
    )
    path = [0.0, *(write["A:SP"] for write in machine.writes)]
    largest = max(abs(b - a) for a, b in zip(path, path[1:], strict=False))
    assert largest == pytest.approx(FAR / math.ceil(FAR / WAY))
    [plan] = plans
    assert plan.steps == config.writes
    assert len(machine.writes) == SEARCH + 1 + math.ceil(FAR / WAY) <= plan.steps
    assert path[-1] == pytest.approx(0.0)


# -- what a read of the job says -----------------------------------------------------------


def test_every_read_of_the_job_carries_the_report(run, draft, machine) -> None:
    machine.before_write = _cancel_at(3)
    ended = run(draft())
    # The tracker, a stand-in here, would have written the status.
    get_optimization_writer("job").set_status(ended.status)

    assert job_status.read_job_status(ended.tracker, "job").interrupted_move == ended.report
    for detail in ("summary", "full"):
        answer = optimization_status.build_optimization_response("job", detail, ended.tracker)
        assert answer.interrupted_move == ended.report


# -- held knobs ----------------------------------------------------------------------------


def test_the_environment_is_held_to_the_window_and_to_the_held_value(snapshot, machine) -> None:
    env = snapshot.build({"control_target": "va"}, max_steps={"a": STEP, "b": STEP})
    plan = write_plan(
        env,
        {"a": (-FAR, FAR)},
        target="va",
        evaluations=3,
        on_complete="hold",
        fixed={"b": 2.0},
    )
    hold_to_plan(env, plan)

    machine.values["B:SP"] = 2.0 + 1e-9  # a record's rounding
    env.set_variables({"a": FAR, "b": 2.0})
    assert {write["B:SP"] for write in machine.writes} == {2.0}


def test_a_run_whose_model_holds_knobs_reaches_its_first_write(
    run, draft, machine, plans, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(XoptOptimizer, "suggest", _SUGGEST)
    model = RandomForestRegressor(n_estimators=2, random_state=0)
    model.fit(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]), np.array([0.0, 1.0, 2.0]))
    path = tmp_path / "results" / "model.joblib"
    path.parent.mkdir(exist_ok=True)
    bundle = pack_model_bundle(model, ["a", "b"])
    joblib.dump(bundle, path)
    write_model_metadata(path, bundle)

    ended = run(
        draft(
            algorithm="expected_improvement",
            model_file=str(path),
            n_initial_samples=None,
            held_variables={"b": machine.values["B:SP"]},
        )
    )
    assert (ended.status, ended.error) == (JobStatus.COMPLETED, None)
    # The grant holds b at the draft's value, and the run writes it nowhere else.
    assert plans[0].channels["B:SP"] == (2.0, 2.0)
    with_b = [write["B:SP"] for write in machine.writes if "B:SP" in write]
    assert with_b
    assert set(with_b) == {2.0}
