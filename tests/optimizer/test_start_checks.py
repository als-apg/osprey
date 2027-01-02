"""What a draft and a start refuse: a window, a channel limit, a changed environment, a model.

The machine is a fake that records every write; each refusal is checked to have
made none. The routes run on the real registry, configuration and limits file.
"""

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from osprey_optimizer.environments.connector_env import ConnectorEnvironment
from osprey_optimizer.environments.spec import EnvironmentFile
from osprey_optimizer.models.config import OptimizationConfig, VariableOverride
from osprey_optimizer.models.protocols import PVReading, VariableMetadata
from osprey_optimizer.services import plugin_registry
from osprey_optimizer.services.draft_resolution import resolve_draft_config, resolve_window
from osprey_optimizer.services.plugin_registry import EnvironmentRegistry

ENV: dict[str, Any] = {
    "name": "alpha",
    "variables": {
        "a": {"setpoint": "A:SP", "min": -5, "max": 5, "step_size": 0.5},
        "b": {"setpoint": "B:SP", "min": -5, "max": 5, "step_size": 0.5},
    },
    "observables": {"obj": {"channel": "OBJ", "direction": "MINIMIZE"}},
}
LIMITS: dict[str, Any] = {
    channel: {"writable": True, "min_value": -5.0, "max_value": 5.0} for channel in ("A:SP", "B:SP")
}


class _Machine:
    """Channels in a dict, with every write recorded."""

    def __init__(self) -> None:
        self.values: dict[str, float] = {"A:SP": 1.0, "B:SP": 2.0, "OBJ": 0.0}
        self.writes: list[dict[str, float]] = []
        self.connected = True

    def read_many(self, channel_names: list[str]) -> dict[str, PVReading]:
        return {
            channel: PVReading(value=self.values.get(channel), connected=channel in self.values)
            for channel in channel_names
        }

    def set_values(self, channel_inputs: dict[str, float]) -> None:
        self.writes.append(channel_inputs)

    def check_connection(self, pv_name: str | None = None) -> bool:
        del pv_name
        return self.connected


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch) -> _Machine:
    fake = _Machine()
    monkeypatch.setattr(
        "osprey_optimizer.environments.interface.ConnectorInterface", lambda *_: fake
    )
    return fake


@pytest.fixture
def deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Writes the service's configuration and the limits file it names; again to change them."""

    def make(
        limits: object = LIMITS,
        *,
        mode: str = "optional",
        writes: str = "allowed",
        connector: dict[str, Any] | None = None,
    ) -> None:
        (tmp_path / "limits.json").write_text(
            limits if isinstance(limits, str) else json.dumps(limits)
        )
        section = {
            "type": "epics",
            "writes": writes,
            "limits_checking": {"enabled": True, "mode": mode, "database_path": "limits.json"},
            "connector": {"epics": {}, "virtual_accelerator": {}, **(connector or {})},
        }
        config = tmp_path / "config.yml"
        config.write_text(yaml.safe_dump({"control_system": section}))
        monkeypatch.setenv("CONFIG_FILE", str(config))

    make()
    return make


@pytest.fixture
def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., None]]:
    """Writes the environment ``alpha`` the registry serves; again to change it, None to remove it."""
    directory = tmp_path / "environments"
    directory.mkdir()
    monkeypatch.setenv("OPTIMIZER_ENVIRONMENTS_DIR", str(directory))
    monkeypatch.delenv("OPTIMIZER_PLUGINS", raising=False)
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [])

    def make(content: dict[str, Any] | None = ENV) -> None:
        path = directory / "alpha.yml"
        if content is None:
            path.unlink()
        else:
            path.write_text(yaml.safe_dump(content))
        EnvironmentRegistry.reset()

    make()
    yield make
    EnvironmentRegistry.reset()


def _config(**fields: Any) -> OptimizationConfig:
    return OptimizationConfig(
        **{
            "environment_name": "alpha",
            "control_target": "live",
            "objective_name": "obj",
            **fields,
        }
    )


# -- the window of a draft ------------------------------------------------------------


def _knob(low: float = -5.0, high: float = 5.0, step: float = 0.5) -> VariableMetadata:
    return VariableMetadata(
        min_value=low, max_value=high, step_size=step, setpoint_pv="A:SP", readback_pv="A:RB"
    )


@pytest.mark.parametrize(
    ("override", "stray"),
    [
        pytest.param({"min": -6.0}, "min -6.0 of", id="below"),
        pytest.param({"min": 0.0, "max": 5.1}, "max 5.1 of", id="above"),
        pytest.param({"min": 7.0, "max": 9.0}, "min 7.0 and max 9.0 of", id="apart"),
    ],
)
def test_an_explicit_bound_outside_the_range_is_refused(override, stray) -> None:
    with pytest.raises(ValueError, match=f"'a': {stray} its window is outside its range"):
        resolve_window("a", _knob(), VariableOverride(**override), 1.0)


def test_a_window_round_the_current_value_is_cut_at_the_range() -> None:
    bounds = resolve_window("a", _knob(), VariableOverride(window_abs=3.0), 4.0)
    assert (bounds.min, bounds.max, bounds.was_clamped) == (1.0, 5.0, True)


def test_a_resolved_window_is_accepted_again() -> None:
    """A client reads the draft and sends it back. The last grid point here is
    0.30000000000000004, above the range it was computed from."""
    knob = _knob(0.0, 0.3, 0.1)
    first = resolve_window("a", knob, None, 0.1)
    assert (first.min, first.max) == (0.0, 0.3)
    again = resolve_window("a", knob, VariableOverride(min=first.min, max=first.max), 0.1)
    assert (again.min, again.max) == (0.0, 0.3)


def test_every_refused_window_is_told_at_once(deployment) -> None:
    del deployment  # wanted for its configuration
    env = ConnectorEnvironment(
        {"spec": EnvironmentFile.model_validate(ENV), "control_target": "live"},
        interface_factory=lambda *_: _Machine(),
    )
    config = _config(variable_overrides={"a": {"min": -9}, "b": {"max": 9}})
    with pytest.raises(ValueError, match="'a': min -9.0.*; .*'b': max 9.0"):
        resolve_draft_config(config, env)
    assert config.variables is None


# -- the draft and the start, over the API ------------------------------------------------


@pytest.fixture
def service(machine: _Machine, monkeypatch, request) -> Iterator[Any]:
    """``draft(config)`` makes a draft, ``start(draft)`` starts it; ``launched`` holds what ran."""
    request.getfixturevalue("deployment")
    request.getfixturevalue("environment")
    for extra in ("xopt", "torch", "polars"):
        pytest.importorskip(extra, reason="needs the optimizer's service extra")
    from fastapi import HTTPException
    from fastapi.testclient import TestClient

    from osprey_optimizer.api import optimization_lifecycle as lifecycle
    from osprey_optimizer.api.dependencies import get_environment_registry, get_job_tracker
    from osprey_optimizer.api.job_tracker import JobMeta, JobTracker
    from osprey_optimizer.api.main import app
    from osprey_optimizer.api.routers import jobs
    from osprey_optimizer.api.security import require_launch_token
    from osprey_optimizer.models.api import JobResponse
    from osprey_optimizer.models.enums import JobStatus, JobType

    stored: dict[str, OptimizationConfig] = {}
    launched: list[OptimizationConfig] = []
    tracker = MagicMock(spec=JobTracker)
    tracker.get_job.return_value = JobMeta(
        job_id="job", pid=1, status=JobStatus.CREATED, created_at=0.0
    )

    def store(*, payload_json: str, **_: Any) -> None:
        stored["draft"] = OptimizationConfig.model_validate_json(payload_json)

    def launch(_job_id: str, _tracker: Any, config: OptimizationConfig, *_: Any, **__: Any) -> Any:
        launched.append(config)
        return JobResponse(job_id="job", job_type=JobType.OPTIMIZATION, status=JobStatus.RUNNING)

    monkeypatch.setattr(lifecycle, "persist_created_job", store)
    monkeypatch.setattr(jobs, "start_optimization_job", launch)
    monkeypatch.setattr(
        jobs,
        "read_optimization_draft",
        lambda _: (stored["draft"], stored["draft"].model_dump_json()),
    )
    monkeypatch.setitem(app.dependency_overrides, get_job_tracker, lambda: tracker)
    monkeypatch.setitem(app.dependency_overrides, get_environment_registry, EnvironmentRegistry)
    monkeypatch.setitem(app.dependency_overrides, require_launch_token, lambda: None)
    client = TestClient(app, raise_server_exceptions=False)

    def draft(**fields: Any) -> OptimizationConfig:
        lifecycle.create_optimization_job(_config(**fields), tracker, EnvironmentRegistry())
        return stored["draft"]

    def refused_draft(**fields: Any) -> str:
        with pytest.raises(HTTPException) as caught:
            draft(**fields)
        assert caught.value.status_code == 422
        return caught.value.detail

    def start(config: OptimizationConfig, **query: Any) -> Any:
        stored["draft"] = config
        return client.post(
            "/jobs/job/start",
            params={"config_revision": lifecycle.draft_revision(config), **query},
        )

    def refused_start(config: OptimizationConfig, status: int = 412) -> str:
        response = start(config)
        assert response.status_code == status, response.text
        assert launched == []
        assert machine.writes == []
        return response.json()["detail"]

    yield SimpleNamespace(
        draft=draft,
        refused_draft=refused_draft,
        start=start,
        refused_start=refused_start,
        launched=launched,
        client=client,
    )


def test_an_unchanged_draft_starts_and_the_checks_write_nothing(service, machine) -> None:
    draft = service.draft()
    assert service.start(draft).status_code == 200
    assert service.launched == [draft]
    assert machine.writes == []


def test_the_draft_records_the_environment_it_was_made_from(service) -> None:
    """Whatever the client sent: only the service says which environment this is."""
    [info] = EnvironmentRegistry().list_environments()
    draft = service.draft(environment_id="mine", environment_revision="r0")
    assert (draft.environment_id, draft.environment_revision) == (info.id, info.revision)
    assert None not in (info.id, info.revision)
    details = service.client.get("/environments/alpha").json()
    assert (details["id"], details["revision"]) == (info.id, info.revision)


def test_a_start_against_a_changed_environment_answers_review_again(service, environment) -> None:
    draft = service.draft()
    environment({**ENV, "description": "changed"})
    assert "review again" in service.refused_start(draft, 409)
    # The draft made again carries the new revision, and starts.
    assert service.start(service.draft()).status_code == 200


def test_a_draft_that_names_no_revision_is_to_be_reviewed_again(service) -> None:
    draft = service.draft().model_copy(update={"environment_revision": None})
    assert "review again" in service.refused_start(draft, 409)


_NARROW = {**LIMITS, "A:SP": {"writable": True, "min_value": -1.0, "max_value": 2.0}}


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        pytest.param(_NARROW, "goes beyond the limits of A:SP, -1.0 to 2.0", id="range"),
        pytest.param(
            {**LIMITS, "A:SP": {**LIMITS["A:SP"], "writable": False}},
            "A:SP cannot be written",
            id="not_writable",
        ),
        pytest.param("{ not json", "A:SP cannot be written", id="unreadable"),
    ],
)
def test_limits_tightened_after_drafting_refuse_the_start(
    service, deployment, limits, reason
) -> None:
    draft = service.draft()
    deployment(limits)
    assert reason in service.refused_start(draft)
    # A new draft is refused for the same reason.
    assert reason in service.refused_draft()


def _with_max_step(value: float | None) -> dict[str, Any]:
    stated = {} if value is None else {"max_step": value}
    return {**LIMITS, "A:SP": {**LIMITS["A:SP"], **stated}}


@pytest.mark.parametrize(
    ("drafted", "now"),
    [
        pytest.param(None, 2.0, id="new"),
        pytest.param(2.0, 1.0, id="smaller"),
        pytest.param(1.0, 2.0, id="larger"),
        pytest.param(2.0, None, id="gone"),
    ],
)
def test_a_largest_change_per_write_other_than_the_drafts_refuses_the_start(
    service, deployment, drafted, now
) -> None:
    """The window is wider than any of them; only a draft that shows the one in force starts."""
    deployment(_with_max_step(drafted))
    draft = service.draft()
    deployment(_with_max_step(now))
    detail = service.refused_start(draft)
    assert (
        f"Variable 'a': its largest change per write is now {now or 'none'}, the draft shows "
        f"{drafted or 'none'}; update the draft and review again"
    ) in detail
    assert "Variable 'b'" not in detail
    assert service.start(service.draft()).status_code == 200


def test_a_draft_that_records_no_writes_is_to_be_reviewed_again(service) -> None:
    for left_out in ({"max_steps": None}, {"writes": None}, {"max_steps": None, "writes": None}):
        draft = service.draft().model_copy(update=left_out)
        assert service.refused_start(draft, 409) == (
            "This draft does not record the largest change per write of its variables and the "
            "number of writes; update the draft and review again."
        )


def test_only_the_knobs_the_run_writes_are_held_to_the_limits(service, deployment) -> None:
    deployment(_NARROW)
    assert service.start(service.draft(variables=["b"])).status_code == 200


def test_a_start_on_a_target_that_refuses_the_channel_is_refused(service, deployment) -> None:
    """Fine on the virtual accelerator; on the machine only listed channels are written."""
    deployment(
        {"B:SP": LIMITS["B:SP"]},
        mode="exclusive",
        connector={
            "virtual_accelerator": {"limits_checking": {"enabled": True, "mode": "optional"}}
        },
    )
    draft = service.draft(control_target="va")
    on_live = draft.model_copy(update={"control_target": "live"})
    assert "A:SP cannot be written" in service.refused_start(on_live)
    assert "A:SP cannot be written" in service.refused_draft()
    assert service.start(draft).status_code == 200


def test_a_readonly_draft_and_start_are_not_refused_over_a_channel(service, deployment) -> None:
    deployment({"A:SP": {"writable": False, "min_value": -1.0, "max_value": 1.0}}, writes="never")
    assert service.start(service.draft(execution_mode="readonly")).status_code == 200
    assert "A:SP" in service.refused_draft()


def test_the_failures_of_a_start_come_back_together(service, deployment, machine) -> None:
    draft = service.draft(variable_overrides={"b": {"window_abs": 1.0}})
    deployment(_NARROW)
    machine.values["B:SP"] = 4.5
    detail = service.refused_start(draft)
    assert "goes beyond the limits of A:SP" in detail
    assert "b: current value 4.5 outside resolved bounds" in detail


def test_a_machine_that_does_not_answer_is_told_with_the_limits(
    service, deployment, machine
) -> None:
    draft = service.draft()
    deployment(_NARROW)
    machine.connected = False
    detail = service.refused_start(draft)
    assert "goes beyond the limits of A:SP" in detail
    assert "not reachable on 'live'" in detail


def test_an_environment_gone_since_the_draft_is_a_refusal(service, environment) -> None:
    draft = service.draft()
    environment(None)
    assert service.refused_start(draft).startswith(
        "Environment 'alpha' cannot be loaded: Environment 'alpha' not found"
    )


def _broken(*_: Any, **__: Any) -> Any:
    raise RuntimeError("the driver is gone")


@pytest.mark.parametrize(
    "broken",
    ["load_environment", "get_revision", "_Machine.read_many", "_Machine.check_connection"],
)
def test_whatever_breaks_is_a_refusal_with_its_reason(service, monkeypatch, broken) -> None:
    """Plugin and connector code may raise anything; none of it is a server error."""
    draft = service.draft()
    owner = _Machine if broken.startswith("_Machine") else EnvironmentRegistry
    monkeypatch.setattr(owner, broken.rpartition(".")[2], _broken)
    assert "the driver is gone" in service.refused_start(draft)
    if broken != "_Machine.check_connection":  # a draft reads setpoints, it probes nothing
        assert "the driver is gone" in service.refused_draft()


def test_a_start_loads_its_environment_once(service, monkeypatch) -> None:
    draft = service.draft()
    loads: list[str] = []
    real = EnvironmentRegistry.load_environment

    def counted(self: EnvironmentRegistry, name: str, config: dict[str, Any]) -> Any:
        loads.append(name)
        return real(self, name, config)

    monkeypatch.setattr(EnvironmentRegistry, "load_environment", counted)
    assert service.start(draft).status_code == 200
    assert loads == ["alpha"]


# -- the knobs a pre-trained model adds ---------------------------------------------------


@pytest.fixture
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., dict[str, Any]]:
    """Saves a model trained on the given variables; the draft fields that use it."""
    monkeypatch.setenv("OPTIMIZER_RESULTS_DIR", str(tmp_path / "results"))
    (tmp_path / "results").mkdir()

    def make(*variables: str, metadata: bool = True) -> dict[str, Any]:
        import joblib

        from osprey_optimizer.optimization.surrogate.constructor import (
            pack_model_bundle,
            write_model_metadata,
        )

        path = tmp_path / "results" / "model.joblib"
        bundle = pack_model_bundle("a model", list(variables))
        joblib.dump(bundle, path)
        if metadata:
            write_model_metadata(path, bundle)
        return {
            "model_file": str(path),
            "algorithm": "upper_confidence_bound",
            "variables": ["a"],
        }

    return make


def test_the_knobs_a_model_adds_are_recorded_in_the_draft(service, model) -> None:
    uses = model("a", "b")
    draft = service.draft(**uses, held_variables={"a": 9.0, "b": 9.0})
    assert draft.held_variables == {"b": 2.0}
    assert draft.variables == ["a"]
    assert service.start(draft).status_code == 200


def test_only_a_model_that_is_used_adds_knobs(service, model) -> None:
    """A value a client sends for them is dropped, never kept."""
    sent = {"held_variables": {"b": 9.0}}
    assert service.draft(**sent).held_variables is None
    assert service.draft(**model("a", "b") | {"algorithm": "random"}, **sent).held_variables is None
    assert service.draft(**model("a"), **sent).held_variables is None


def test_a_knob_the_model_adds_is_held_to_its_limits(service, deployment, model) -> None:
    uses = model("a", "b")
    draft = service.draft(**uses)
    deployment({**LIMITS, "B:SP": {**LIMITS["B:SP"], "writable": False}})
    assert "B:SP cannot be written" in service.refused_start(draft)
    assert "B:SP cannot be written" in service.refused_draft(**uses)


def test_a_model_changed_since_the_draft_is_to_be_reviewed_again(service, model) -> None:
    draft = service.draft(**model("a", "b"))
    model("a")
    assert "review again" in service.refused_start(draft)


@pytest.mark.parametrize(
    ("setpoint", "reason"),
    [
        pytest.param(2.5, "the draft shows it held at 2.0", id="moved"),
        pytest.param(6.0, "outside its range -5.0 to 5.0", id="outside_its_range"),
        pytest.param(None, "b: setpoint unavailable", id="unreadable"),
    ],
)
def test_a_held_knob_that_moved_refuses_the_start(
    service, model, machine, setpoint, reason
) -> None:
    draft = service.draft(**model("a", "b"))
    machine.values["B:SP"] = 2.0001  # a reading's last digits are no move
    assert service.start(draft).status_code == 200
    service.launched.clear()
    del machine.values["B:SP"]
    if setpoint is not None:
        machine.values["B:SP"] = setpoint
    assert reason in service.refused_start(draft)


@pytest.mark.parametrize(
    ("variables", "metadata", "reason"),
    [
        pytest.param(("b",), True, "was not trained on ['a']", id="active_knob_not_covered"),
        pytest.param(("a", "c"), True, "the environment does not have", id="unknown_knob"),
        pytest.param(("a", "b"), False, "has no metadata sidecar", id="never_opened"),
    ],
)
def test_a_model_the_draft_cannot_use_is_refused(
    service, model, variables, metadata, reason
) -> None:
    assert reason in service.refused_draft(**model(*variables, metadata=metadata))
