"""The worker's run and its write authorization: the budget asked for, and what an end writes.

The fake environment stands in for the machine and records every write. The
run's :class:`RunAuthorization` is replaced by a recorder, so these rows see
exactly what the worker asks for (the channels, the steps, the completion) and
what it writes when the authorization ends, is never had, or the run is
cancelled. What the connector child does with a grant is
``test_write_authorization_run.py``'s.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from osprey_optimizer.environments.write_authority import current_write_authority
from osprey_optimizer.models.config import OptimizationConfig
from osprey_optimizer.models.enums import AlgorithmType
from osprey_optimizer.models.exceptions import AuthorizationEndedError, CancellationError
from osprey_optimizer.services import execution
from osprey_optimizer.services.draft_resolution import resolve_draft_config
from osprey_optimizer.services.execution import ExecutionService
from osprey_optimizer.services.write_authorization import WritePlan

from .conftest import from_registry

VARIABLES = ["LN______MASTPH_AC00", "LN______AS2_PH_AC00"]
N_INITIAL = 3
N_ITERATIONS = 2


class Recorder:
    """A run's write authorization that records the plan and grants it, or ends at a write."""

    plans: list[WritePlan]
    released: int
    authorities: list[Any]
    refuse: AuthorizationEndedError | None = None

    def __init__(self, authority: Any, **_kwargs: Any) -> None:
        self._authority = authority
        type(self).authorities.append(authority)

    def acquire(self, plan: WritePlan) -> None:
        type(self).plans.append(plan)
        if type(self).refuse is not None:
            raise type(self).refuse
        self._authority.authorization = "f" * 32

    def release(self) -> None:
        type(self).released += 1
        self._authority.end("released")


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> type[Recorder]:
    recording = type("RecordingAuthorization", (Recorder,), {})
    recording.plans, recording.released, recording.authorities = [], 0, []
    monkeypatch.setattr(execution, "RunAuthorization", recording)
    return recording


@pytest.fixture
def deploy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Writes the config the service runs from: its write tier and the limits it names."""

    def _deploy(writes: str = "allowed", limits: dict[str, Any] | None = None) -> None:
        checking: dict[str, Any] = {"enabled": True, "mode": "optional"}
        if limits is not None:
            (tmp_path / "limits.json").write_text(json.dumps(limits))
            checking["database_path"] = "limits.json"
        section = {
            "type": "epics",
            "writes": writes,
            "limits_checking": checking,
            "connector": {"epics": {}, "virtual_accelerator": {}},
        }
        config = tmp_path / "config.yml"
        config.write_text(yaml.safe_dump({"control_system": section}))
        monkeypatch.setenv("CONFIG_FILE", str(config))

    return _deploy


@pytest.fixture
def service(mock_redis: MagicMock, tmp_path: Path, deploy: Callable[..., None]) -> ExecutionService:
    del mock_redis  # wanted for the Redis it patches
    deploy()
    return ExecutionService(
        results_dir=tmp_path / "results", control_key="auth-job", environment_factory=from_registry
    )


@pytest.fixture
def writes(mock_plugin_env: Any, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, float]]:
    """Every write the run makes, in order."""
    recorded: list[dict[str, float]] = []
    real_set = mock_plugin_env.set_variables

    def recording_set(values: dict[str, float], **kwargs: Any) -> None:
        recorded.append(dict(values))
        real_set(values, **kwargs)

    monkeypatch.setattr(mock_plugin_env, "set_variables", recording_set)
    return recorded


def _config(env: Any, **overrides: Any) -> OptimizationConfig:
    config = OptimizationConfig(
        environment_name="test_plugin",
        control_target="va",
        objective_name="charge_ltb",
        algorithm=AlgorithmType.RANDOM,
        variables=VARIABLES,
        n_initial_samples=N_INITIAL,
        n_iterations=N_ITERATIONS,
        **overrides,
    )
    with env:
        resolve_draft_config(config, env)
    return config


# -- what is asked for ----------------------------------------------------------


@pytest.mark.parametrize(
    ("on_complete", "completion", "completion_steps"),
    [
        pytest.param("apply_best", "apply_best", 1, id="apply_best"),
        pytest.param("restore", "restore", 1, id="restore"),
        pytest.param("hold", "none", 0, id="hold"),
    ],
)
def test_the_budget_is_the_resolved_evaluations_plus_the_completion_write(
    service: ExecutionService,
    mock_plugin_env: Any,
    writes: list[dict[str, float]],
    recorder: type[Recorder],
    on_complete: str,
    completion: str,
    completion_steps: int,
) -> None:
    config = _config(mock_plugin_env, on_complete=on_complete)
    service.start_optimization(config)

    [plan] = recorder.plans
    evaluations = N_INITIAL + N_ITERATIONS
    assert plan.evaluations == evaluations
    assert plan.completion == completion
    assert plan.steps == evaluations + completion_steps
    assert config.writes == plan.steps
    # Exactly what the budget pays for was written: one write per evaluation
    # and one for the completion.
    assert len(writes) == plan.steps
    assert plan.target == "va"
    # What the run is, and the job id the operator correlates it by.
    assert plan.label == "test_plugin optimization (auth-job)"
    metadata = mock_plugin_env.variables
    assert set(plan.channels) == {metadata[name].setpoint_pv for name in VARIABLES}
    overrides = _config(mock_plugin_env).variable_overrides or {}
    for name in VARIABLES:
        low, high = plan.channels[metadata[name].setpoint_pv]
        assert overrides[name].min <= low <= high <= overrides[name].max
        assert metadata[name].min_value <= low and high <= metadata[name].max_value
    assert recorder.released == 1


def test_every_write_of_the_run_goes_out_under_the_authorization_and_none_after(
    service: ExecutionService,
    mock_plugin_env: Any,
    monkeypatch: pytest.MonkeyPatch,
    recorder: type[Recorder],
) -> None:
    seen: list[tuple[str | None, bool, str | None]] = []
    real_set = mock_plugin_env.set_variables

    def observing_set(values: dict[str, float], **kwargs: Any) -> None:
        authority = current_write_authority()
        assert authority is not None
        seen.append((authority.authorization, authority.required, authority.ended))
        real_set(values, **kwargs)

    monkeypatch.setattr(mock_plugin_env, "set_variables", observing_set)
    service.start_optimization(_config(mock_plugin_env))
    assert seen and set(seen) == {("f" * 32, True, None)}
    [authority] = recorder.authorities
    assert authority.ended == "released"


def test_a_readonly_run_asks_for_nothing(
    service: ExecutionService, mock_plugin_env: Any, recorder: type[Recorder]
) -> None:
    service.start_optimization(
        _config(mock_plugin_env, execution_mode="readonly", on_complete="hold")
    )
    assert recorder.plans == []
    [authority] = recorder.authorities
    assert authority.required is False


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        pytest.param({"writable": True, "max_value": -1e6}, "at most -1000000.0", id="range"),
        pytest.param({"writable": False}, "not writable", id="not_writable"),
    ],
)
def test_a_run_its_limits_refuse_never_asks_and_writes_nothing(
    service: ExecutionService,
    deploy: Callable[..., None],
    mock_plugin_env: Any,
    writes: list[dict[str, float]],
    recorder: type[Recorder],
    entry: dict[str, Any],
    reason: str,
) -> None:
    """The limits of a plugin's knob bind too, and as they are when the run starts."""
    config = _config(mock_plugin_env)
    deploy(limits={VARIABLES[0]: entry})
    with pytest.raises(ValueError, match=f"{VARIABLES[0]}.*{reason}"):
        service.start_optimization(config)
    assert recorder.plans == []
    assert writes == []


def test_a_readonly_run_is_not_refused_over_limits_with_the_writes_off(
    service: ExecutionService,
    deploy: Callable[..., None],
    mock_plugin_env: Any,
    recorder: type[Recorder],
) -> None:
    deploy(writes="never", limits={VARIABLES[0]: {"writable": False, "max_value": -1e6}})
    service.start_optimization(
        _config(mock_plugin_env, execution_mode="readonly", on_complete="hold")
    )
    assert recorder.plans == []


# -- what an end writes -----------------------------------------------------------


def test_a_run_never_granted_writes_nothing(
    service: ExecutionService,
    mock_plugin_env: Any,
    writes: list[dict[str, float]],
    recorder: type[Recorder],
) -> None:
    recorder.refuse = AuthorizationEndedError("owner_unknown")
    with pytest.raises(AuthorizationEndedError) as caught:
        service.start_optimization(_config(mock_plugin_env, on_complete="restore"))
    assert caught.value.reason == "owner_unknown"
    assert writes == []
    assert recorder.released == 1


@pytest.mark.parametrize("on_complete", ["apply_best", "restore"])
def test_an_authorization_that_ends_mid_run_ends_it_with_no_completion_write(
    service: ExecutionService,
    mock_plugin_env: Any,
    monkeypatch: pytest.MonkeyPatch,
    recorder: type[Recorder],
    on_complete: str,
) -> None:
    """Budget spent, a stop, a lapsed lease: the run stops there, saves what it
    measured, and neither applies its best point nor restores."""
    recorded: list[dict[str, float]] = []
    real_set = mock_plugin_env.set_variables

    def ending_set(values: dict[str, float], **kwargs: Any) -> None:
        if len(recorded) == 2:
            authority = current_write_authority()
            assert authority is not None
            authority.end("auth_exhausted")
            raise AuthorizationEndedError("auth_exhausted")
        recorded.append(dict(values))
        real_set(values, **kwargs)

    monkeypatch.setattr(mock_plugin_env, "set_variables", ending_set)
    save_partial = MagicMock(return_value=None)
    monkeypatch.setattr(service, "_save_partial_results", save_partial)
    with pytest.raises(AuthorizationEndedError):
        service.start_optimization(_config(mock_plugin_env, on_complete=on_complete))
    assert len(recorded) == 2
    # What it measured so far is kept as the run's record, as on a cancel.
    save_partial.assert_called_once()
    assert recorder.released == 1


def test_a_cancel_releases_the_authorization_and_writes_nothing_after(
    service: ExecutionService,
    mock_plugin_env: Any,
    monkeypatch: pytest.MonkeyPatch,
    recorder: type[Recorder],
) -> None:
    recorded: list[dict[str, float]] = []
    real_set = mock_plugin_env.set_variables

    def cancelling_set(values: dict[str, float], **kwargs: Any) -> None:
        recorded.append(dict(values))
        real_set(values, **kwargs)
        if len(recorded) == 2:
            raise CancellationError("cancelled by operator")

    monkeypatch.setattr(mock_plugin_env, "set_variables", cancelling_set)
    with pytest.raises(CancellationError):
        service.start_optimization(_config(mock_plugin_env, on_complete="restore"))
    assert len(recorded) == 2
    assert recorder.released == 1
    [authority] = recorder.authorities
    assert authority.ended == "released"


# -- the plan's ranges --------------------------------------------------------------


def _env(**ranges: tuple[float, float]) -> Any:
    from osprey_optimizer.models.protocols import VariableMetadata

    env = MagicMock()
    env.variables = {
        name: VariableMetadata(
            min_value=low, max_value=high, readback_pv=f"{name}:RB", setpoint_pv=f"{name}:SP"
        )
        for name, (low, high) in ranges.items()
    }
    return env


def _plan(env: Any, windows: dict[str, tuple[float, float]], **asked: Any) -> WritePlan:
    from osprey_optimizer.services.write_authorization import write_plan

    return write_plan(env, windows, target="standin", evaluations=7, on_complete="hold", **asked)


def test_the_plan_asks_for_the_windows_and_the_fixed_values_as_they_are(
    deploy: Callable[..., None],
) -> None:
    deploy(limits={"y:SP": {"writable": True, "min_value": -10.0, "max_value": 10.0}})
    plan = _plan(
        _env(x=(-3.0, 3.0), y=(-10.0, 10.0), z=(0.0, 5.0)),
        {"x": (-3.0, 3.0), "y": (-4.0, 4.0)},
        fixed={"z": 2.5},
    )
    assert dict(plan.channels) == {"x:SP": (-3.0, 3.0), "y:SP": (-4.0, 4.0), "z:SP": (2.5, 2.5)}
    assert (plan.steps, plan.completion) == (7, "none")


def test_every_value_outside_the_environments_range_is_refused_not_narrowed(
    deploy: Callable[..., None],
) -> None:
    deploy()
    with pytest.raises(ValueError, match=r"Variable 'x': \[-5.0, 3.0\].*Fixed feature 'z': \[9.0"):
        _plan(_env(x=(-3.0, 3.0), z=(0.0, 5.0)), {"x": (-5.0, 3.0)}, fixed={"z": 9.0})


def test_two_variables_on_one_setpoint_ask_for_what_both_allow(
    deploy: Callable[..., None],
) -> None:
    deploy()
    env = _env(x=(-3.0, 3.0), y=(-3.0, 3.0))
    env.variables["y"] = env.variables["x"]
    assert dict(_plan(env, {"x": (-3.0, 1.0), "y": (-1.0, 3.0)}).channels) == {"x:SP": (-1.0, 1.0)}
    with pytest.raises(ValueError, match="no value the run may write"):
        _plan(env, {"x": (-3.0, -1.0), "y": (1.0, 3.0)})


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        pytest.param({"writable": False}, "not writable", id="not_writable"),
        pytest.param(
            {"writable": True, "min_value": -1.0, "max_value": 6.0}, "goes beyond", id="range"
        ),
    ],
)
@pytest.mark.parametrize("written_as", ["window", "fixed"])
def test_a_knob_the_limits_refuse_is_never_asked_for(
    deploy: Callable[..., None], entry: dict[str, Any], reason: str, written_as: str
) -> None:
    """Refused, not narrowed, whether the run searches the knob or holds it for its model."""
    deploy(limits={"x:SP": entry})
    env = _env(x=(-3.0, 3.0), y=(-3.0, 3.0))
    windows = {"x": (0.0, 1.0)} if written_as == "window" else {"y": (0.0, 1.0)}
    fixed = {"x": 0.5} if written_as == "fixed" else None
    with pytest.raises(ValueError, match=f"knob 'x'.*{reason}"):
        _plan(env, windows, fixed=fixed)
