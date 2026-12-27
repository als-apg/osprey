"""The service routes that create, change, copy and delete environments, and the reads they come with.

The routes run on the real store, registry, configuration and limits file; the
machine is a fake. The read itself is tested on a fake connector.
"""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from osprey_optimizer.environments.interface import ConnectorInterface
from osprey_optimizer.models.config import OptimizationConfig
from osprey_optimizer.services import plugin_registry
from osprey_optimizer.services.environment_store import EnvironmentStore
from osprey_optimizer.services.plugin_registry import EnvironmentRegistry

TOKEN = "launch-token"
NO_ID = "0" * 32
CONTENT: dict[str, Any] = {
    "name": "alpha",
    "variables": {
        "a": {"setpoint": "A:SP", "readback": "A:RB", "min": -5, "max": 5, "step_size": 1}
    },
    "observables": {
        "obj": {"channel": "OBJ"},
        "orbit": {"reduce": "rms", "channels": ["BPM:{1..2}"]},
    },
}
CHANNELS = ["A:SP", "A:RB", "OBJ", "BPM:1", "BPM:2"]
LIMITS = {
    "A:SP": {"writable": True, "min_value": -5.0, "max_value": 5.0},
    "LOCKED": {"writable": False},
}


def _content(**changes: Any) -> dict[str, Any]:
    return {**CONTENT, **changes}


def _range(low: float, high: float) -> dict[str, Any]:
    return _content(variables={"a": {**CONTENT["variables"]["a"], "min": low, "max": high}})


# -- the read of several channels, each with its reason -----------------------------------


class _Control:
    """A connector whose channels are values, or the exception their read raises."""

    def __init__(self, channels: dict[str, Any]) -> None:
        self.channels = channels
        self.reads: list[str] = []
        self._together = 0
        self.most_together = 0

    async def read_channel(self, channel: str) -> Any:
        self.reads.append(channel)
        self._together += 1
        self.most_together = max(self.most_together, self._together)
        await asyncio.sleep(0)
        self._together -= 1
        value = self.channels[channel]
        if isinstance(value, BaseException):
            raise value
        return SimpleNamespace(value=value, metadata=None, timestamp=None)


class _Bridge:
    """Stands in for the process's connector pool."""

    def __init__(self, control: _Control) -> None:
        self._control = control

    def connector(self, target: str, execution_mode: str | None, **_: Any) -> _Control:
        del target, execution_mode
        return self._control

    def run(self, coro: Any) -> Any:
        return asyncio.run(coro)


def _interface(control: _Control) -> ConnectorInterface:
    return ConnectorInterface("live", bridge=_Bridge(control))  # type: ignore[arg-type]


def test_every_channel_is_read_and_a_failed_one_says_why() -> None:
    control = _Control(
        {
            "GOOD": 1.5,
            "GONE": ConnectionError("GONE did not answer"),
            "SLOW": TimeoutError(),
            "EMPTY": None,
        }
    )
    read = _interface(control).read_each(["GONE", "GOOD", "SLOW", "EMPTY", "GOOD"])
    assert {name: reading.value for name, reading in read.readings.items()} == {"GOOD": 1.5}
    assert read.unanswered == {
        "GONE": "GONE did not answer",
        "SLOW": "TimeoutError",
        "EMPTY": "the read returned no value",
    }
    assert control.reads == ["GONE", "GOOD", "SLOW", "EMPTY"]


def test_the_channels_are_read_at_once() -> None:
    """Many silent channels cost one timeout, not one each."""
    control = _Control({f"C{i}": TimeoutError() for i in range(20)})
    _interface(control).read_each(control.channels)
    assert control.most_together == 20


# -- the routes ---------------------------------------------------------------------------


class _Machine:
    """Reads through the real ``read_each``; ``refuses`` keeps the target from coming up."""

    def __init__(self) -> None:
        self.control = _Control(dict.fromkeys([*CHANNELS, "X"], 1.0))
        self.refuses: Exception | None = None
        self.targets: list[tuple[str, str | None]] = []

    def __call__(self, target: str, execution_mode: str | None = None) -> ConnectorInterface:
        self.targets.append((target, execution_mode))
        if self.refuses is not None:
            raise self.refuses
        return _interface(self.control)


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The service's state directory, beside its configuration and limits file."""
    (tmp_path / "limits.json").write_text(json.dumps(LIMITS))
    section = {
        "type": "epics",
        "writes": "allowed",
        "limits_checking": {"enabled": True, "mode": "optional", "database_path": "limits.json"},
        "connector": {"epics": {}, "virtual_accelerator": {}},
    }
    config = tmp_path / "config.yml"
    config.write_text(yaml.safe_dump({"control_system": section}))
    monkeypatch.setenv("CONFIG_FILE", str(config))
    path = tmp_path / "state"
    path.mkdir()
    monkeypatch.setenv("OSPREY_STATE_DIR", str(path))
    return path


@pytest.fixture
def configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The deployment's own environment files, here one named ``shipped`` beyond the limits."""
    path = tmp_path / "configured"
    path.mkdir()
    (path / "shipped.yml").write_text(yaml.safe_dump({**_range(-9, 9), "name": "shipped"}))
    monkeypatch.setenv("OPTIMIZER_ENVIRONMENTS_DIR", str(path))
    monkeypatch.delenv("OPTIMIZER_PLUGINS", raising=False)
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [])
    EnvironmentRegistry.reset()
    yield path
    EnvironmentRegistry.reset()


@pytest.fixture
def service(state: Path, configured: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """``call`` sends a request as the panel's sidecar does; ``jobs`` is the job tracker."""
    del configured  # wanted for its files
    for extra in ("xopt", "torch", "polars"):
        pytest.importorskip(extra, reason="needs the optimizer's service extra")
    from fastapi.testclient import TestClient

    from osprey_optimizer.api.dependencies import (
        get_environment_registry,
        get_environment_store,
        get_job_tracker,
    )
    from osprey_optimizer.api.job_tracker import JobTracker
    from osprey_optimizer.api.main import app
    from osprey_optimizer.api.routers import environments

    registry = EnvironmentRegistry()
    jobs = MagicMock(spec=JobTracker)
    jobs.get_active_job.return_value = None
    machine = _Machine()
    monkeypatch.setattr("osprey_optimizer.environments.interface.ConnectorInterface", machine)
    monkeypatch.setenv("OPTIMIZER_LAUNCH_TOKEN", TOKEN)
    for dependency, value in (
        (get_environment_registry, registry),
        (get_environment_store, EnvironmentStore(registry)),
        (get_job_tracker, jobs),
    ):
        monkeypatch.setitem(app.dependency_overrides, dependency, lambda value=value: value)
    client = TestClient(app, raise_server_exceptions=False)

    def call(
        method: str,
        path: str,
        *,
        login: str | None = "ann",
        token: str | None = TOKEN,
        **kwargs: Any,
    ) -> Any:
        headers = {"X-Launch-Token": token, "X-Osprey-Owner": login}
        return client.request(
            method,
            f"/environments{path}",
            headers={name: value for name, value in headers.items() if value is not None},
            **kwargs,
        )

    def create(content: dict[str, Any] = CONTENT, target: str = "live") -> dict[str, Any]:
        response = call("POST", "", params={"target": target}, json=content)
        assert response.status_code == 201, response.text
        return response.json()["environment"]

    def runs_on(environment_id: str | None) -> None:
        """A job is active, on the environment with this id."""
        config = OptimizationConfig(
            environment_name="alpha",
            environment_id=environment_id,
            control_target="live",
            objective_name="obj",
        )
        jobs.get_active_job.return_value = "job"
        monkeypatch.setattr(environments, "read_optimization_config", lambda _: config)

    return SimpleNamespace(
        call=call,
        create=create,
        runs_on=runs_on,
        jobs=jobs,
        machine=machine,
        list=lambda: {e["name"]: e for e in client.get("/environments").json()},
        record=lambda: [
            json.loads(line)
            for line in (state / "environments" / "record.jsonl").read_text().splitlines()
        ],
    )


def _changing(environment: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """Every request that changes what is stored, each one valid."""
    at = {"revision": environment["revision"]}
    return [
        ("POST", "", {"params": {"target": "live"}, "json": _content(name="beta")}),
        (
            "PUT",
            f"/{environment['id']}",
            {"params": {"target": "live", **at}, "json": _range(0, 1)},
        ),
        ("POST", "/alpha/copy", {"json": {"name": "beta"}}),
        ("DELETE", f"/{environment['id']}", {"params": at}),
    ]


@pytest.mark.parametrize("token", [None, "wrong"])
def test_without_the_launch_token_every_changing_route_is_refused(service, token) -> None:
    before = service.create()
    listed = service.list()
    for method, path, request in _changing(before):
        response = service.call(method, path, token=token, **request)
        assert response.status_code == 403, (method, path)
    assert service.list() == listed
    assert len(service.record()) == 1


def test_a_change_without_a_login_is_refused(service) -> None:
    before = service.create()
    for method, path, request in _changing(before):
        for login in (None, "../ann"):
            response = service.call(method, path, login=login, **request)
            assert response.status_code == 422, (method, path)
            assert "X-Osprey-Owner" in response.json()["detail"]
    assert service.list()["alpha"] == before


def test_each_change_is_recorded_with_its_login(service) -> None:
    for number, (method, path, request) in enumerate(_changing(service.create())):
        if (method, path) == ("POST", "/alpha/copy"):
            request["json"] = {"name": "gamma"}  # beta is there by now
        if method == "DELETE":
            request["params"] = {"revision": service.list()["alpha"]["revision"]}
        response = service.call(method, path, login=f"login{number}", **request)
        assert response.is_success, response.text
    assert [(line["login"], line["action"]) for line in service.record()] == [
        ("ann", "create"),
        ("login0", "create"),
        ("login1", "change"),
        ("login2", "create"),
        ("login3", "delete"),
    ]


# -- create and change --------------------------------------------------------------------


def test_a_created_environment_is_in_the_list_at_once(service) -> None:
    assert set(service.list()) == {"shipped"}
    created = service.create()
    assert service.list()["alpha"] == created
    assert (created["source"], created["valid"]) == ("stored", True)
    assert service.call("GET", "/alpha").json()["revision"] == created["revision"]


def test_a_change_answers_with_the_new_revision(service) -> None:
    before = service.create()
    response = service.call(
        "PUT",
        f"/{before['id']}",
        params={"target": "live", "revision": before["revision"]},
        json={**_range(0, 1), "name": "renamed"},
    )
    assert response.status_code == 200, response.text
    after = response.json()["environment"]
    assert (after["id"], after["name"]) == (before["id"], "renamed")
    assert after["revision"] != before["revision"]
    assert service.list()["renamed"] == after


def test_a_change_of_a_version_not_seen_is_refused(service) -> None:
    before = service.create()
    for revision in ({}, {"revision": "older"}):
        for method, body in (("PUT", {"json": _range(0, 1)}), ("DELETE", {})):
            response = service.call(
                method, f"/{before['id']}", params={"target": "live", **revision}, **body
            )
            assert response.status_code == 409
            assert "load it again" in response.json()["detail"]
    assert service.list()["alpha"] == before


@pytest.mark.parametrize("environment_id", [NO_ID, "shipped"], ids=["unknown", "a file"])
def test_only_a_stored_environment_is_changed(service, environment_id) -> None:
    for method, body in (("PUT", {"json": CONTENT}), ("DELETE", {})):
        response = service.call(method, f"/{environment_id}", params={"target": "live"}, **body)
        assert response.status_code == 404
        assert response.json()["detail"] == f"No stored environment has the id {environment_id!r}"


def test_a_range_beyond_the_limits_is_refused_with_the_channel_and_the_numbers(service) -> None:
    before = service.create()
    for method, path in (("POST", ""), ("PUT", f"/{before['id']}")):
        response = service.call(
            method,
            path,
            params={"target": "live", "revision": before["revision"]},
            json={**_range(-5, 9), "name": "wide"},
        )
        assert response.status_code == 422
        for part in ("A:SP", "-5.0 to 9.0", "-5.0 to 5.0"):
            assert part in response.json()["detail"]
    assert service.list()["alpha"] == before
    assert "wide" not in service.list()


def test_a_knob_that_cannot_be_written_here_is_saved(service) -> None:
    variables = {"a": {**CONTENT["variables"]["a"], "setpoint": "LOCKED"}}
    assert service.create(_content(variables=variables))["valid"]


@pytest.mark.parametrize(
    ("content", "said"),
    [
        pytest.param(_content(variables={}), "at least one knob", id="no knob"),
        pytest.param(_content(observables={"o": {"channel": " "}}), "blank", id="blank channel"),
        pytest.param(_content(surplus=1), "Extra inputs", id="unknown field"),
        pytest.param(_content(name="shipped"), "already used", id="name in use"),
    ],
)
def test_content_that_breaks_a_rule_is_refused(service, content, said) -> None:
    response = service.call("POST", "", params={"target": "live"}, json=content)
    assert response.status_code == 422
    assert said in response.text
    assert set(service.list()) == {"shipped"}


def test_a_number_that_is_none_is_refused(service) -> None:
    body = json.dumps(_range(0, float("inf")))
    response = service.call("POST", "", params={"target": "live"}, content=body)
    assert response.status_code == 422
    assert set(service.list()) == {"shipped"}


def test_saving_names_the_channels_that_did_not_answer_and_still_saves(service) -> None:
    service.machine.control.channels |= {
        "A:RB": ConnectionError("A:RB did not answer"),
        "BPM:2": TimeoutError("no answer in 5 s"),
    }
    silent = {"A:RB": "A:RB did not answer", "BPM:2": "no answer in 5 s"}
    created = service.call("POST", "", params={"target": "va"}, json=CONTENT).json()
    assert created["unanswered"] == silent
    assert service.list()["alpha"] == created["environment"]
    assert sorted(service.machine.control.reads) == sorted(CHANNELS)
    assert service.machine.targets == [("va", None)]

    changed = service.call(
        "PUT",
        f"/{created['environment']['id']}",
        params={"target": "live", "revision": created["environment"]["revision"]},
        json=_range(0, 1),
    )
    assert changed.status_code == 200
    assert changed.json()["unanswered"] == silent


def test_saving_for_a_target_that_does_not_come_up_still_saves(service) -> None:
    service.machine.refuses = ConnectionError("the gateway is down")
    response = service.call("POST", "", params={"target": "live"}, json=CONTENT)
    assert response.status_code == 201
    assert response.json()["unanswered"] == dict.fromkeys(CHANNELS, "the gateway is down")
    assert "alpha" in service.list()


def test_saving_names_its_target(service) -> None:
    assert service.call("POST", "", json=CONTENT).status_code == 422
    assert set(service.list()) == {"shipped"}


def test_without_a_place_to_store_nothing_is_changed(service, monkeypatch) -> None:
    monkeypatch.delenv("OSPREY_STATE_DIR")
    response = service.call("POST", "", params={"target": "live"}, json=CONTENT)
    assert response.status_code == 503
    assert "OSPREY_STATE_DIR" in response.json()["detail"]
    assert service.machine.control.reads == []


# -- the content a change is made from ----------------------------------------------------


def test_the_stored_content_is_what_a_change_takes(service) -> None:
    created = service.create()
    stored = service.call("GET", f"/{created['id']}/content")
    assert stored.json() == {"revision": created["revision"], "content": CONTENT, "error": None}
    again = service.call(
        "PUT",
        f"/{created['id']}",
        params={"target": "live", "revision": created["revision"]},
        json=stored.json()["content"],
    )
    assert again.json()["environment"] == created
    assert service.call("GET", f"/{NO_ID}/content").status_code == 404


def test_a_damaged_environment_says_why_and_can_be_deleted(service, state) -> None:
    created = service.create()
    (state / "environments" / f"{created['id']}.yml").write_text("name: [")
    stored = service.call("GET", f"/{created['id']}/content").json()
    assert stored["content"] is None
    assert "YAML" in stored["error"]
    deleted = service.call("DELETE", f"/{created['id']}", params={"revision": stored["revision"]})
    assert deleted.status_code == 204
    assert set(service.list()) == {"shipped"}


# -- copy ---------------------------------------------------------------------------------


def test_a_file_is_copied_with_its_range_beyond_the_limits(service) -> None:
    response = service.call("POST", "/shipped/copy", json={"name": "mine"})
    assert response.status_code == 201, response.text
    copy = response.json()
    assert copy == {"environment": service.list()["mine"], "left_out": []}
    assert copy["environment"]["source"] == "stored"
    content = service.call("GET", f"/{copy['environment']['id']}/content").json()["content"]
    assert content == {**_range(-9, 9), "name": "mine"}


@pytest.mark.parametrize(
    ("source", "name", "status"),
    [("nowhere", "mine", 404), ("shipped", "shipped", 422), ("shipped", "not a name", 422)],
)
def test_a_copy_that_cannot_be_made_is_refused(service, source, name, status) -> None:
    response = service.call("POST", f"/{source}/copy", json={"name": name})
    assert response.status_code == status
    assert isinstance(response.json()["detail"], str)
    assert set(service.list()) == {"shipped"}


# -- delete -------------------------------------------------------------------------------


def _delete(service: Any, environment: dict[str, Any]) -> Any:
    return service.call(
        "DELETE", f"/{environment['id']}", params={"revision": environment["revision"]}
    )


def test_a_deleted_environment_is_gone_from_the_list(service) -> None:
    created = service.create()
    assert _delete(service, created).status_code == 204
    assert set(service.list()) == {"shipped"}


def test_an_environment_with_an_active_job_is_not_deleted(service) -> None:
    """A paused job is active too: the tracker keeps it so until it ends."""
    created = service.create()
    service.runs_on(created["id"])
    response = _delete(service, created)
    assert response.status_code == 409
    assert "running or paused" in response.json()["detail"]
    assert service.list()["alpha"] == created


@pytest.mark.parametrize("other", [NO_ID, None])
def test_a_job_on_another_environment_does_not_keep_this_one(service, other) -> None:
    created = service.create()
    service.runs_on(other)
    assert _delete(service, created).status_code == 204


def test_nothing_is_deleted_while_the_jobs_environment_cannot_be_told(service, monkeypatch) -> None:
    from fastapi import HTTPException

    from osprey_optimizer.api.routers import environments

    created = service.create()
    service.jobs.get_active_job.return_value = "job"
    gone = MagicMock(side_effect=HTTPException(404, "No stored config for job"))
    monkeypatch.setattr(environments, "read_optimization_config", gone)
    response = _delete(service, created)
    assert response.status_code == 503
    assert "No stored config for job" in response.json()["detail"]
    assert service.list()["alpha"] == created


# -- the state of a channel, and its value ------------------------------------------------


def test_the_state_of_channels_no_environment_names(service) -> None:
    response = service.call(
        "GET",
        "/channels/states",
        token=None,
        params={"target": "live", "names": ["A:SP", "X", "LOCKED"]},
    )
    states = response.json()
    assert {name: state["state"] for name, state in states.items()} == {
        "A:SP": "known",
        "X": "none",
        "LOCKED": "known",
    }
    assert (states["A:SP"]["low"], states["A:SP"]["high"]) == (-5.0, 5.0)
    assert states["LOCKED"]["writable"] is False
    assert states["LOCKED"]["reason"]
    assert service.machine.targets == []


def test_the_states_of_the_channels_of_an_environment(service) -> None:
    states = service.call("GET", "/shipped/channel-states", params={"target": "live"}).json()
    assert list(states) == CHANNELS
    assert states.pop("A:SP")["state"] == "known"
    assert set(states.values()) == {None}
    unknown = service.call("GET", "/nowhere/channel-states", params={"target": "live"})
    assert unknown.status_code == 404


def test_channels_are_read_without_an_environment(service) -> None:
    service.machine.control.channels["GONE"] = ConnectionError("GONE did not answer")
    params = {"target": "standin", "execution_mode": "readonly", "names": ["X", "GONE"]}
    response = service.call("GET", "/channels/readings", token=None, params=params)
    assert response.status_code == 200
    read = response.json()
    assert read["readings"]["X"]["value"] == 1.0
    assert read["unanswered"] == {"GONE": "GONE did not answer"}
    assert service.machine.targets == [("standin", "readonly")]


def test_a_read_on_a_target_that_does_not_come_up_says_so_for_each_channel(service) -> None:
    service.machine.refuses = RuntimeError("no such machine here")
    params = {"target": "live", "names": ["X", "A:SP"]}
    response = service.call("GET", "/channels/readings", params=params)
    assert response.json() == {
        "readings": {},
        "unanswered": dict.fromkeys(["X", "A:SP"], "no such machine here"),
    }
