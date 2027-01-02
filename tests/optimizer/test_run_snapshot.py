"""A run works from the environment its start checked, and a restore writes where the run wrote.

The control system is a fake that records every write by channel. The registry,
the environment files, the store and the results are real; so is the worker,
apart from Redis, its logging and the write authorization.
"""

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from osprey_optimizer.environments.spec import EnvironmentFile
from osprey_optimizer.models.config import OptimizationConfig
from osprey_optimizer.models.enums import EnvironmentType
from osprey_optimizer.models.protocols import (
    PVObservable,
    PVReading,
    VariableMetadata,
)
from osprey_optimizer.services import plugin_registry
from osprey_optimizer.services.environment_store import EnvironmentStore
from osprey_optimizer.services.plugin_registry import (
    EnvironmentRegistry,
    EnvironmentSnapshot,
    UnusableEnvironmentError,
)

TARGET = {"control_target": "va"}


def _content(**changes: Any) -> dict[str, Any]:
    return {
        "name": "alpha",
        "variables": {
            "a": {"setpoint": "A:SP", "min": -5, "max": 5, "step_size": 0.5},
            "b": {"setpoint": "B:SP", "min": -5, "max": 5, "step_size": 0.5},
        },
        "observables": {"obj": {"channel": "OBJ", "direction": "MINIMIZE"}},
        **changes,
    }


#: The same names on other channels, with other ranges and another settle time.
CHANGED = _content(
    settle_seconds=30,
    variables={
        "a": {"setpoint": "OTHER:A", "min": -1, "max": 1, "step_size": 0.5},
        "b": {"setpoint": "OTHER:B", "min": -1, "max": 1, "step_size": 0.5},
    },
)


class _Machine:
    """Channels in a dict; every write is recorded, and ``on_write`` runs after each."""

    def __init__(self) -> None:
        self.values: dict[str, float] = {"A:SP": 1.0, "B:SP": 2.0, "OBJ": 0.0}
        self.writes: list[dict[str, float]] = []
        self.on_write: Callable[[], None] = lambda: None
        self.connected = True

    def read_one(self, channel: str) -> PVReading:
        return PVReading(value=self.values.get(channel), connected=channel in self.values)

    def read_many(self, channel_names: list[str]) -> dict[str, PVReading]:
        return {channel: self.read_one(channel) for channel in channel_names}

    def set_values(self, channel_inputs: dict[str, float]) -> None:
        self.writes.append(dict(channel_inputs))
        self.values.update(channel_inputs)
        self.on_write()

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


@pytest.fixture(autouse=True)
def limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[dict[str, Any]], None]:
    """The service's configuration; called, it writes other channel limits."""

    def make(channels: dict[str, Any]) -> None:
        (tmp_path / "limits.json").write_text(json.dumps(channels))

    section = {
        "type": "epics",
        "writes": "allowed",
        "limits_checking": {"enabled": True, "mode": "optional", "database_path": "limits.json"},
        "connector": {"epics": {}, "virtual_accelerator": {}},
    }
    (tmp_path / "config.yml").write_text(yaml.safe_dump({"control_system": section}))
    monkeypatch.setenv("CONFIG_FILE", str(tmp_path / "config.yml"))
    make({"A:SP": {"writable": True, "min_value": -5.0, "max_value": 5.0}})
    return make


@pytest.fixture(autouse=True)
def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Writes the environment file ``alpha``; again to change it, None to remove it."""
    directory, state = tmp_path / "environments", tmp_path / "state"
    directory.mkdir()
    state.mkdir()
    monkeypatch.setenv("OPTIMIZER_ENVIRONMENTS_DIR", str(directory))
    monkeypatch.setenv("OSPREY_STATE_DIR", str(state))
    monkeypatch.setenv("OPTIMIZER_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.delenv("OPTIMIZER_PLUGINS", raising=False)
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [])

    def make(content: dict[str, Any] | None) -> None:
        path = directory / "alpha.yml"
        if content is None:
            path.unlink()
        else:
            path.write_text(yaml.safe_dump(content))
        EnvironmentRegistry.reset()

    make(_content())
    yield make
    EnvironmentRegistry.reset()


class _Plugin:
    """A plugin that writes its knobs' channels through the connector interface."""

    environment_type = EnvironmentType.PRODUCTION
    variables = {
        "a": VariableMetadata(
            min_value=-5, max_value=5, step_size=0.5, setpoint_pv="A:SP", readback_pv="A:RB"
        )
    }
    observables = {"obj": PVObservable(readback_pv="OBJ")}
    get_variables = get_setpoints = None

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def __enter__(self) -> "_Plugin":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def check_connection(self) -> bool:
        return True

    def set_variables(self, values: dict[str, float]) -> None:
        from osprey_optimizer.environments import interface

        interface.ConnectorInterface("va", None).set_values(
            {self.variables[name].setpoint_pv: value for name, value in values.items()}
        )


def _knob(**changes: Any) -> dict[str, VariableMetadata]:
    return {"a": _Plugin.variables["a"].model_copy(update=changes)}


@pytest.fixture
def plugin(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Installs the plugin ``plug``, its class members replaced by those given."""

    def install(**changes: Any) -> None:
        cls = type("Plugin", (_Plugin,), changes)
        entry_point = SimpleNamespace(name="plug", load=lambda: cls, dist=None)
        monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [entry_point])
        monkeypatch.setenv("OPTIMIZER_PLUGINS", "plug")
        EnvironmentRegistry.reset()

    return install


def _snapshot(name: str = "alpha") -> EnvironmentSnapshot:
    """The snapshot of ``name`` as it is now, after the JSON it is handed over and kept in."""
    registry = EnvironmentRegistry()
    snapshot = registry.snapshot(name, registry.load_environment(name, dict(TARGET)))
    return EnvironmentSnapshot.model_validate_json(snapshot.model_dump_json())


@pytest.fixture
def no_registry(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """From the call on, listing the environments fails."""

    def refuse() -> list[Any]:
        raise AssertionError("the registry was read again")

    return lambda: monkeypatch.setattr(plugin_registry, "_entries", refuse)


# -- the snapshot --------------------------------------------------------------------


def test_a_file_environment_is_built_as_it_was_checked(environment, machine, no_registry) -> None:
    content = _content(settle_seconds=0.25)
    environment(content)
    snapshot = _snapshot()
    assert snapshot.channels == {"a": "A:SP", "b": "B:SP"}
    assert snapshot.content == EnvironmentFile.model_validate(content)
    built = EnvironmentRegistry().load_environment("alpha", dict(TARGET))
    environment(CHANGED)
    no_registry()

    env = snapshot.build_checked("alpha", dict(TARGET))
    assert env.variables == built.variables
    env.set_variables({"a": 3.0})
    assert machine.writes == [{"A:SP": 3.0}]


def test_a_stored_environment_outlives_its_removal(environment) -> None:
    environment(None)
    store = EnvironmentStore(EnvironmentRegistry())
    info = store.create(EnvironmentFile.model_validate(_content()), login="ann")
    snapshot = _snapshot()
    assert snapshot.revision == info.revision
    store.delete(info.id, revision=info.revision, login="ann")
    assert set(snapshot.build_checked("alpha", dict(TARGET)).variables) == {"a", "b"}


def test_an_unchanged_plugin_is_built_without_the_registry(plugin, no_registry) -> None:
    plugin()
    snapshot = _snapshot("plug")
    assert (snapshot.channels, snapshot.content) == ({"a": "A:SP"}, None)
    no_registry()
    assert snapshot.build_checked("plug", dict(TARGET)).variables == _Plugin.variables


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"variables": _knob(setpoint_pv="OTHER:A")}, id="channel"),
        pytest.param({"variables": _knob(max_value=9)}, id="range"),
        pytest.param({"PRESETS": {"quick": {"n_iterations": 5}}}, id="preset"),
    ],
)
def test_a_changed_plugin_is_not_run(plugin, changes) -> None:
    plugin()
    snapshot = _snapshot("plug")
    plugin(**changes)
    with pytest.raises(UnusableEnvironmentError, match="not the one the start checked"):
        snapshot.build_checked("plug", dict(TARGET))


def test_a_plugin_no_longer_enabled_is_not_run(plugin, monkeypatch) -> None:
    plugin()
    snapshot = _snapshot("plug")
    monkeypatch.delenv("OPTIMIZER_PLUGINS")
    EnvironmentRegistry.reset()
    with pytest.raises(UnusableEnvironmentError, match="not enabled or not installed"):
        snapshot.build_checked("plug", dict(TARGET))


def test_a_file_environment_takes_the_runs_largest_changes_and_not_the_limits(limits) -> None:
    limits({"A:SP": {"writable": True, "min_value": -5.0, "max_value": 5.0, "max_step": 0.5}})
    snapshot = _snapshot()
    of_run = snapshot.build_checked("alpha", dict(TARGET), max_steps={"a": 2.0, "b": None})
    assert {n: v.max_step for n, v in of_run.variables.items()} == {"a": 2.0, "b": None}
    now = snapshot.build(dict(TARGET))
    assert {n: v.max_step for n, v in now.variables.items()} == {"a": 0.5, "b": None}


def test_a_plugin_is_built_from_an_unchanged_configuration(plugin) -> None:
    plugin(variables=_knob(max_step=1.0))
    env = _snapshot("plug").build_checked("plug", dict(TARGET), max_steps={"a": 0.1})
    assert env.config == TARGET
    assert env.variables["a"].max_step == 1.0


def test_a_snapshot_serves_no_other_name() -> None:
    with pytest.raises(ValueError, match="checked on environment 'alpha', not 'beta'"):
        _snapshot().build_checked("beta", dict(TARGET))


# -- the start and the worker ----------------------------------------------------------


@pytest.fixture
def api(machine: _Machine, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The service: ``client``, its ``tracker``, and ``start(draft)``, which answers the
    arguments the worker process would be spawned with."""
    for extra in ("xopt", "torch", "polars"):
        pytest.importorskip(extra, reason="needs the optimizer's service extra")
    from fastapi.testclient import TestClient

    from osprey_optimizer.api import optimization_lifecycle as lifecycle
    from osprey_optimizer.api.dependencies import get_environment_registry, get_job_tracker
    from osprey_optimizer.api.job_tracker import JobMeta, JobTracker
    from osprey_optimizer.api.main import app
    from osprey_optimizer.api.routers import jobs, results
    from osprey_optimizer.api.security import require_launch_token
    from osprey_optimizer.models.api import JobResponse
    from osprey_optimizer.models.enums import JobStatus, JobType

    del machine  # wanted for the control system it stands in for
    tracker = MagicMock(spec=JobTracker)
    tracker.get_active_job.return_value = None
    tracker.get_job.return_value = JobMeta(
        job_id="job", pid=1, status=JobStatus.CREATED, created_at=0.0
    )
    stored: dict[str, OptimizationConfig] = {}
    spawned: list[tuple[Any, ...]] = []

    def store(*, payload_json: str, **_: Any) -> None:
        stored["draft"] = OptimizationConfig.model_validate_json(payload_json)

    def launch(*, spawn_args: tuple[Any, ...], **_: Any) -> int:
        spawned.append(spawn_args)
        return 1

    reader = MagicMock()
    reader.return_value.get_status.return_value = JobStatus.CREATED
    monkeypatch.setattr(lifecycle, "persist_created_job", store)
    monkeypatch.setattr(lifecycle, "get_optimization_reader", reader)
    monkeypatch.setattr(lifecycle, "get_optimization_writer", MagicMock())
    monkeypatch.setattr(lifecycle, "launch_job", launch)
    monkeypatch.setattr(
        lifecycle,
        "read_job_status",
        lambda *_: JobResponse(
            job_id="job", job_type=JobType.OPTIMIZATION, status=JobStatus.RUNNING
        ),
    )
    monkeypatch.setattr(
        jobs,
        "read_optimization_draft",
        lambda _: (stored["draft"], stored["draft"].model_dump_json()),
    )
    monkeypatch.setattr(results, "authorize_manual_write", lambda *, write, **_: write())
    monkeypatch.setitem(app.dependency_overrides, get_job_tracker, lambda: tracker)
    monkeypatch.setitem(app.dependency_overrides, get_environment_registry, EnvironmentRegistry)
    monkeypatch.setitem(app.dependency_overrides, require_launch_token, lambda: None)
    client = TestClient(app, raise_server_exceptions=False)

    def start(**fields: Any) -> tuple[Any, ...]:
        config = OptimizationConfig(
            **{
                "environment_name": "alpha",
                "objective_name": "obj",
                "n_initial_samples": 3,
                "n_iterations": 1,
                "on_complete": "restore",
                **TARGET,
                **fields,
            }
        )
        lifecycle.create_optimization_job(config, tracker, EnvironmentRegistry())
        response = client.post(
            "/jobs/job/start", params={"config_revision": lifecycle.draft_revision(stored["draft"])}
        )
        assert response.status_code == 200, response.text
        return spawned[-1]

    return SimpleNamespace(client=client, tracker=tracker, start=start)


@pytest.fixture
def worker(api: Any, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """The worker process's target, in this process: granted its writes, without Redis."""
    del api  # wanted for the extra it needs
    from osprey_optimizer.api import runner
    from osprey_optimizer.services import execution

    class Granted:
        def __init__(self, authority: Any, **_: Any) -> None:
            self._authority = authority

        def acquire(self, _plan: Any) -> None:
            self._authority.authorization = "0" * 32

        def release(self) -> None:
            self._authority.end("released")

    def redis(**_: Any) -> MagicMock:
        client = MagicMock()
        client.get.return_value = None
        client.hgetall.return_value = {}
        return client

    monkeypatch.setattr("osprey_optimizer.utils.redis_client.get_redis_client", redis)
    monkeypatch.setattr(execution, "RunAuthorization", Granted)
    for name in ("stamp_owner", "setup_logging", "install_worker_signal_handlers"):
        monkeypatch.setattr(runner, name, lambda *_, **__: None)
    lifecycle = MagicMock()
    lifecycle.return_value.__exit__.return_value = False
    monkeypatch.setattr(runner, "JobLifecycle", lifecycle)
    return runner.run_optimization_process


def _run_id(results_dir: str) -> str:
    return "/".join(Path(results_dir).parts[-2:])


@pytest.mark.parametrize("lands", ["after the checks", "during the run"])
def test_a_change_after_the_checks_does_not_reach_the_run(
    api, worker, machine, environment, monkeypatch, lands
) -> None:
    """Its search, its settle time and its last write are those of the reviewed environment."""
    from osprey_optimizer.api.routers import jobs

    if lands == "after the checks":
        checked = jobs.run_start_gates

        def then_change(*args: Any, **kwargs: Any) -> None:
            checked(*args, **kwargs)
            environment(CHANGED)

        monkeypatch.setattr(jobs, "run_start_gates", then_change)
    else:
        machine.on_write = lambda: environment(CHANGED)
    settled: list[float] = []
    monkeypatch.setattr(
        "osprey_optimizer.environments.connector_env.ConnectorEnvironment._settle",
        lambda self, _check: settled.append(self._spec.settle_seconds),
    )

    spawn_args = api.start()
    assert machine.writes == []
    worker(*spawn_args)

    assert EnvironmentRegistry().get_spec("alpha") == EnvironmentFile.model_validate(CHANGED)
    assert {frozenset(write) for write in machine.writes} == {frozenset({"A:SP", "B:SP"})}
    assert max(abs(v) for write in machine.writes for v in write.values()) > 1.0
    assert set(settled) == {0.0}
    assert machine.writes[-1] == {"A:SP": 1.0, "B:SP": 2.0}

    [run] = api.client.get("/results").json()
    assert (run["environment"], run["environment_id"]) == ("alpha", "alpha")
    details = api.client.get(f"/results/{run['run_id']}").json()
    assert (details["environment_id"], details["channels"]) == ("alpha", {"a": "A:SP", "b": "B:SP"})


@pytest.fixture
def connector_plugin(plugin, monkeypatch) -> list[dict[str, Any]]:
    """Installs a plugin built on the core's environment; the configurations it is made from."""
    from osprey_optimizer.environments.connector_env import ConnectorEnvironment

    seen: list[dict[str, Any]] = []
    knob = {"setpoint": "A:SP", "min": -5, "max": 5, "step_size": 0.5, "max_step": 0.5}
    spec = EnvironmentFile.model_validate(_content(name="plug", variables={"a": knob}))

    class OnTheCore(ConnectorEnvironment):
        def __init__(self, config: dict[str, Any]) -> None:
            seen.append(dict(config))
            super().__init__({**config, "spec": spec})

    plugin()
    entry_point = SimpleNamespace(name="plug", load=lambda: OnTheCore, dist=None)
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [entry_point])
    EnvironmentRegistry.reset()
    return seen


@pytest.mark.parametrize("on_complete", ["restore", "apply_best"])
def test_a_plugin_run_makes_one_write_per_move(
    worker, machine, connector_plugin, tmp_path, on_complete
) -> None:
    """Also of a move farther than the plugin's own largest change per write."""
    snapshot = _snapshot("plug")
    connector_plugin.clear()
    config = OptimizationConfig(
        environment_name="plug",
        objective_name="obj",
        algorithm="random",
        variables=["a"],
        variable_overrides={"a": {"min": -5, "max": 5, "step_size": 0.5}},
        n_initial_samples=3,
        n_iterations=2,
        on_complete=on_complete,
        max_steps={"a": 0.5},
        writes=6,
        **TARGET,
    )
    run_dir = tmp_path / "results" / "plug" / "run"
    run_dir.mkdir(parents=True)
    worker("job", config.model_dump(), str(run_dir), None, snapshot.model_dump(mode="json"))

    # Three first evaluations, two more, and the last move.
    assert len(machine.writes) == 6
    assert connector_plugin == [{**TARGET, "execution_mode": None}] * 3


def test_a_worker_handed_no_environment_writes_nothing(api, worker, machine) -> None:
    job_id, config, results_dir, owner, _environment = api.start()
    with pytest.raises(ValueError, match="EnvironmentSnapshot"):
        worker(job_id, config, results_dir, owner)
    assert machine.writes == []


# -- the restore -----------------------------------------------------------------------


@pytest.fixture
def saved(api: Any) -> Callable[..., str]:
    """Saves a run that started at a=1.0, b=2.0 on the environment as it is now; its run id."""
    del api  # wanted for the extra it needs
    from osprey_optimizer.results import initialize_results_dir

    def save(
        name: str = "alpha",
        *,
        snapshot: bool = True,
        start: dict[str, float] | None = None,
        **f: Any,
    ) -> str:
        values = {"a": 1.0, "b": 2.0} if start is None else start
        config = OptimizationConfig(
            environment_name=name, objective_name="obj", variables=list(values), **{**TARGET, **f}
        )
        run_dir = initialize_results_dir(
            config, "job", environment=_snapshot(name) if snapshot else None
        )
        (run_dir / "initial_point.json").write_text(json.dumps({**values, "obj": 0.0}))
        return _run_id(str(run_dir))

    return save


def _refused(api: Any, run_id: str, *, preview: bool = True) -> str:
    """The reason both the restore and its preview answer 409 with."""
    restore = api.client.post(f"/results/{run_id}/restore")
    assert restore.status_code == 409, restore.text
    if preview:
        answer = api.client.get(f"/results/{run_id}/restore-preview")
        assert (answer.status_code, answer.json()) == (409, restore.json())
    return restore.json()["detail"]


@pytest.mark.parametrize(
    "now",
    [
        pytest.param(CHANGED, id="its knobs are other channels"),
        pytest.param(_content(variables={"c": CHANGED["variables"]["a"]}), id="its knobs are gone"),
        pytest.param(None, id="removed"),
    ],
)
def test_a_restore_writes_the_channels_the_run_wrote(api, saved, machine, environment, now) -> None:
    run_id = saved()
    environment(now)
    assert api.client.get(f"/results/{run_id}/restore-preview").status_code == 200
    response = api.client.post(f"/results/{run_id}/restore")
    assert response.status_code == 200, response.text
    assert machine.writes == [{"A:SP": 1.0, "B:SP": 2.0}]


def test_a_run_that_kept_no_environment_is_not_restored(api, saved, machine) -> None:
    run_id = saved(snapshot=False)
    assert "does not record which channels it wrote" in _refused(api, run_id)
    assert machine.writes == []
    assert api.client.get(f"/results/{run_id}").json()["channels"] is None


def test_a_run_whose_environment_is_damaged_is_not_restored(api, saved, machine, tmp_path) -> None:
    run_id = saved()
    (tmp_path / "results" / run_id / "environment.json").write_text('{"name": "alpha"}')
    assert "its environment cannot be read" in _refused(api, run_id)
    assert machine.writes == []
    # Its other results are still shown.
    details = api.client.get(f"/results/{run_id}")
    assert (details.status_code, details.json()["channels"]) == (200, None)


def test_a_plugin_that_maps_a_knob_elsewhere_is_not_restored(api, saved, machine, plugin) -> None:
    plugin()
    run_id = saved("plug", start={"a": 1.0})
    plugin(variables=_knob(setpoint_pv="OTHER:A"))
    assert "a was A:SP in the run and is OTHER:A now" in _refused(api, run_id)
    plugin(variables={"z": _Plugin.variables["a"]})
    assert "a was A:SP in the run and is no knob now" in _refused(api, run_id)
    assert machine.writes == []


def test_a_plugin_that_keeps_the_channel_is_restored(api, saved, machine, plugin) -> None:
    plugin()
    run_id = saved("plug", start={"a": 1.0})
    plugin(variables=_knob(max_value=9))
    assert api.client.post(f"/results/{run_id}/restore").status_code == 200
    assert machine.writes == [{"A:SP": 1.0}]


def test_a_restore_is_held_to_the_limits_of_today(api, saved, machine, limits) -> None:
    """One value outside them refuses the whole restore: ``b`` alone would be allowed."""
    run_id = saved()
    limits({"A:SP": {"writable": True, "min_value": 2.0, "max_value": 5.0}})
    reason = _refused(api, run_id, preview=False)
    assert "limits of A:SP, 2.0 to 5.0" in reason
    assert "B:SP" not in reason
    limits({"A:SP": {"writable": False}})
    assert "A:SP" in _refused(api, run_id, preview=False)
    assert machine.writes == []


def test_a_restore_makes_the_checks_of_a_manual_write(api, saved, machine, environment) -> None:
    """On the run's environment: the one that has the name now is not looked at."""
    run_id = saved(control_target="live")
    environment(None)
    machine.connected = False
    url = f"/results/{run_id}/restore"
    response = api.client.post(url)
    assert response.status_code == 503
    assert "'alpha' is not reachable on 'live'" in response.json()["detail"]
    assert api.client.post(url, params={"override_unhealthy": True}).status_code == 428
    api.tracker.get_active_job.return_value = "another"
    assert "A job is active" in _refused(api, run_id, preview=False)
    assert machine.writes == []


# -- the results of an environment -------------------------------------------------------


def test_results_are_listed_by_the_environment_they_were_made_from(api, saved, environment) -> None:
    """Three environments that had one name: a file twice, and a stored one."""

    def listed(environment_id: str) -> set[str]:
        runs = api.client.get("/results", params={"environment_id": environment_id}).json()
        return {run["run_id"] for run in runs}

    old = saved(snapshot=False)
    of_file = saved(environment_id="alpha")
    environment(None)
    store = EnvironmentStore(EnvironmentRegistry())
    stored = store.create(EnvironmentFile.model_validate(_content()), login="ann")
    of_stored = saved(environment_id=stored.id)

    assert listed("alpha") == {old, of_file}
    assert listed(stored.id) == {of_stored}
    runs = {run["run_id"]: run["environment_id"] for run in api.client.get("/results").json()}
    # What the old run does not say is not filled in.
    assert runs == {old: None, of_file: "alpha", of_stored: stored.id}
