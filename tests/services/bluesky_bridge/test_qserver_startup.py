"""Unit tests for the queueserver RE-worker startup script.

No queueserver process, no Redis, no IOC and no Tiled server is involved: the
startup script is a plain module, so its three products — the device set, the
plan namespace, and the document-plane subscriptions — are each built and
inspected directly.

Two doubles carry the suite. ``FakeConnector`` stands in for the OSPREY
control-system connector so real ``ConnectorSettable``/``ConnectorReadable``
instances can be built without Channel Access (the same idiom
``test_connector_devices.py`` uses). ``FakeRunEngine`` stands in for the
RunEngine wherever only ``subscribe`` matters; the one test that needs a real
event loop uses a real ``RunEngine``.

The namespace-shape test runs the actual queueserver namespace scanner
(``existing_plans_and_devices_from_nspace``) over the namespace this module
builds. That is the contract that matters — a plan the scanner does not
recognize is silently invisible to the manager, not an error — and
``bluesky_queueserver`` is a hard dependency of ``bluesky-queueserver-api``,
which OSPREY depends on directly, so the check always runs.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import os
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, Field, ValidationError

from osprey.services.bluesky_bridge import plan_loader, preflight, qserver_startup
from osprey.services.bluesky_bridge.devices.connector import ConnectorReadable, ConnectorSettable
from osprey.services.bluesky_bridge.plan_fields import (
    MovableChannel,
    MovableChannels,
    ReadableChannels,
    channel_roles,
    resolve_plan_args,
)
from osprey.services.bluesky_bridge.plan_types import PlanSpec
from osprey.services.bluesky_bridge.plan_writes import ChannelWrite
from osprey_connectors_tests._harness import (
    isolate_verdict_environment,
    reset_verdict_state,
    write_control_context,
)
from tests.facility.served_tree import served_tree
from tests.services.bluesky_bridge._fake_connector import FakeConnector as SharedFakeConnector

_PLAN_DIRS_ENV = "BLUESKY_PLAN_DIRS"

_CORRECTOR_ENTRY = {
    "name": "corrector_01",
    "setpoint": "SR:MAG:HCM:01:CUR:SP",
    "readback": "SR:MAG:HCM:01:CUR:RB",
}
"""The suite's stock settable entry, as it appears in a device file."""

_BPM_ENTRY = {"name": "bpm_01", "pv": "SR:DIAG:BPM:01:X:RB"}
"""The suite's stock readable entry."""


def _write_devices_file(tmp_path: Path, document: Any, name: str = "devices.yaml") -> Path:
    """Write ``document`` as a worker device file and return the path to it."""
    path = tmp_path / name
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def _devices_env(tmp_path: Path, document: Any, name: str = "devices.yaml") -> dict[str, str]:
    """The worker env for a device file holding ``document``.

    The file's presence is the substrate switch, so the env this returns is the
    whole of what turns a worker from browse-only into one that builds devices.
    """
    return {qserver_startup.DEVICES_FILE_ENV: str(_write_devices_file(tmp_path, document, name))}


def _stock_devices_env(tmp_path: Path) -> dict[str, str]:
    """The worker env for a device file holding one settable and one readable."""
    return _devices_env(tmp_path, {"settables": [_CORRECTOR_ENTRY], "readables": [_BPM_ENTRY]})


class FakeChannelValue:
    """Stand-in for ``osprey_connectors.control_system._base.ChannelValue``."""

    def __init__(self, value: Any) -> None:
        self.value = value
        self.timestamp = time.time()


class FakeWriteResult:
    """Stand-in for ``ChannelWriteResult``: only the owned ``outcome`` word.

    ``write_channel_checked`` raises on every outcome but ``confirmed`` and
    ``unrequested``, so a double that returns is a double that confirmed.
    """

    def __init__(self, address: str, value: Any) -> None:
        self.channel_address = address
        self.value_written = value
        self.outcome = "confirmed"
        self.observed_value = value


class FakeConnector:
    """A minimal async double for ``ControlSystemConnector``."""

    def __init__(self) -> None:
        self.reads: list[str] = []
        self.writes: list[tuple[str, Any]] = []

    async def read_channel(self, address: str) -> FakeChannelValue:
        self.reads.append(address)
        return FakeChannelValue(0.0)

    async def write_channel_checked(self, address: str, value: Any, **_: Any) -> FakeWriteResult:
        self.writes.append((address, value))
        return FakeWriteResult(address, value)


class FakeRunEngine:
    """Records every callback subscribed to it and every preprocessor appended."""

    def __init__(self) -> None:
        self.subscriptions: list[Any] = []
        self.preprocessors: list[Any] = []
        self.state_hook: Any = None

    def subscribe(self, callback: Any) -> int:
        self.subscriptions.append(callback)
        return len(self.subscriptions)


def _plan_source(name: str) -> str:
    """A catalog plan file that records what it was called with.

    Both of its channel fields declare a role — one movable, on a nested model
    reached through a list, and one readable list at the top level — so this is
    also the fixture that shows a fully declared plan resolving normally.

    ``build_plan`` resolves those names against the mapping it is handed and
    returns a generator yielding one message carrying the resolved devices, the
    keys of the mapping it was offered, and the validated ``PARAMS`` instance —
    enough to assert on kwargs reconstruction, on device resolution, and on
    which devices the wrapper let through, without a RunEngine.
    """
    return (
        "from pydantic import BaseModel, Field\n\n"
        "from osprey.services.bluesky_bridge.plan_fields import (\n"
        "    MovableChannel,\n"
        "    ReadableChannels,\n"
        ")\n\n\n"
        "PLAN_METADATA = {\n"
        f'    "name": {name!r},\n'
        '    "description": "A sample catalog plan.",\n'
        '    "writes": True,\n'
        "}\n\n\n"
        "class Axis(BaseModel):\n"
        "    setpoint: MovableChannel\n"
        "    start: float\n"
        "    stop: float\n"
        "    points: int = Field(..., ge=2)\n\n\n"
        "class PARAMS(BaseModel):\n"
        "    monitors: ReadableChannels = Field(..., min_length=1)\n"
        "    axes: list[Axis] = Field(..., min_length=1)\n\n\n"
        "def build_plan(devices, params):\n"
        "    resolved = [devices[a.setpoint] for a in params.axes]\n"
        "    resolved += [devices[m] for m in params.monitors]\n"
        "    def _gen():\n"
        "        yield {'devices': resolved, 'offered': sorted(devices), 'params': params}\n"
        "    return _gen()\n"
    )


def _undeclared_field_plan_source(name: str) -> str:
    """A catalog plan naming one channel through a field that declares no role.

    ``corrector`` is declared movable; ``knob`` is a bare ``str`` that happens
    to hold a channel name. Both are resolved by ``build_plan``, so one plan
    file exercises both sides of the filter at once.
    """
    return (
        "from pydantic import BaseModel\n\n"
        "from osprey.services.bluesky_bridge.plan_fields import MovableChannel\n\n\n"
        "PLAN_METADATA = {\n"
        f'    "name": {name!r},\n'
        '    "description": "A plan reaching for an undeclared channel.",\n'
        '    "writes": True,\n'
        "}\n\n\n"
        "class PARAMS(BaseModel):\n"
        "    corrector: MovableChannel\n"
        "    knob: str\n\n\n"
        "def build_plan(devices, params):\n"
        "    resolved = [devices[params.corrector], devices[params.knob]]\n"
        "    def _gen():\n"
        "        yield {'devices': resolved}\n"
        "    return _gen()\n"
    )


def _write_plan_dir(tmp_path: Path, name: str = "sample_scan", source: Any = None) -> Path:
    """A one-file facility-tier plan directory exposing ``name``."""
    directory = tmp_path / "plans"
    directory.mkdir(parents=True, exist_ok=True)
    build_source = _plan_source if source is None else source
    (directory / f"{name}.py").write_text(build_source(name))
    return directory


def _catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str = "sample_scan",
    source: Any = None,
) -> dict:
    """Load a catalog containing exactly the one sample plan named ``name``."""
    monkeypatch.setattr(plan_loader, "_SHIPPED_PLANS_DIR", tmp_path / "no-shipped-dir")
    monkeypatch.setenv(_PLAN_DIRS_ENV, str(_write_plan_dir(tmp_path, name, source)))
    plans = dict(plan_loader.get_facility_plans().plans)
    assert name in plans, f"the sample plan did not load: {sorted(plans)}"
    return plans


def _sample_kwargs() -> dict[str, Any]:
    """JSON-shaped queue-item kwargs for the sample plan (nested models included)."""
    return {
        "monitors": ["bpm_01"],
        "axes": [{"setpoint": "corrector_01", "start": 0.0, "stop": 1.0, "points": 3}],
    }


# ---------------------------------------------------------------------------
# Device construction from the device file
# ---------------------------------------------------------------------------


def test_no_devices_file_env_builds_no_devices_and_does_not_raise() -> None:
    assert asyncio.run(qserver_startup.build_devices(env={})) == {}


def test_a_device_file_nothing_points_at_builds_no_devices(tmp_path: Path) -> None:
    """The env var, not the file lying on disk, is what enables the substrate.

    A deploy that stages a device file but never mounts its path into the
    worker's env is browse-only — the worker has no way to find the file and
    must not go looking for one.
    """
    _write_devices_file(tmp_path, {"settables": [_CORRECTOR_ENTRY], "readables": [_BPM_ENTRY]})

    assert asyncio.run(qserver_startup.build_devices(env={})) == {}


def test_devices_file_naming_a_missing_path_warns_and_builds_no_devices(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    env = {qserver_startup.DEVICES_FILE_ENV: str(tmp_path / "not-mounted.yaml")}

    with caplog.at_level("WARNING"):
        devices = asyncio.run(qserver_startup.build_devices(env=env))

    assert devices == {}
    # A path that names nothing is a mount that did not happen, so it is worth
    # a warning rather than the quiet info an unset var gets.
    assert "cannot read as a file" in caplog.text


def test_devices_file_naming_a_directory_warns_and_builds_no_devices(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A bind mount that lands a directory where the file should be is the
    classic compose typo, and it must not read as an enabled substrate."""
    directory = tmp_path / "devices.yaml"
    directory.mkdir()
    env = {qserver_startup.DEVICES_FILE_ENV: str(directory)}

    with caplog.at_level("WARNING"):
        devices = asyncio.run(qserver_startup.build_devices(env=env))

    assert devices == {}
    assert "cannot read as a file" in caplog.text


def test_unreadable_devices_file_warns_and_builds_no_devices(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A file the worker's uid cannot open is disabled, not half-enabled."""
    env = _stock_devices_env(tmp_path)
    path = Path(env[qserver_startup.DEVICES_FILE_ENV])
    path.chmod(0o000)
    if os.access(path, os.R_OK):  # pragma: no cover - only when running as root
        pytest.skip("this uid can read a mode-000 file; permissions are not enforced here")

    try:
        with caplog.at_level("WARNING"):
            devices = asyncio.run(qserver_startup.build_devices(env=env))
    finally:
        path.chmod(0o644)

    assert devices == {}
    assert "cannot read as a file" in caplog.text


def test_devices_file_with_no_entries_warns_and_builds_no_devices(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    env = _devices_env(tmp_path, {})

    with caplog.at_level("WARNING"):
        devices = asyncio.run(qserver_startup.build_devices(env=env))

    assert devices == {}
    assert "this worker will expose no plans" in caplog.text


@pytest.mark.parametrize(
    ("env_var", "value"),
    [
        ("BLUESKY_SETTLE_TIMEOUT_S", "soon"),
        ("BLUESKY_SETTLE_TOLERANCE", "-1"),
    ],
    ids=["timeout-not-a-number", "negative-tolerance"],
)
def test_an_unusable_settle_budget_fails_the_worker_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_var: str, value: str
) -> None:
    """A settle budget the move loop cannot use must not reach a plan.

    Both are read inside the RunEngine, once per move, so a worker that came up
    on a bad value would abort the first write of the first plan an operator
    ran instead of refusing to start.
    """
    monkeypatch.setenv(env_var, value)
    env = _stock_devices_env(tmp_path)

    with pytest.raises(ValueError, match=env_var):
        asyncio.run(qserver_startup.build_devices(env=env, connector=FakeConnector()))


def test_build_devices_builds_connector_mediated_devices_from_the_device_file(
    tmp_path: Path,
) -> None:
    connector = FakeConnector()
    env = _stock_devices_env(tmp_path)

    devices = asyncio.run(qserver_startup.build_devices(env=env, connector=connector))

    assert sorted(devices) == ["bpm_01", "corrector_01"]
    assert isinstance(devices["corrector_01"], ConnectorSettable)
    assert isinstance(devices["bpm_01"], ConnectorReadable)
    # Every device delegates to the one connector handed in — no raw Channel
    # Access is constructed anywhere in this path.
    assert devices["corrector_01"]._osprey_connector is connector
    assert devices["bpm_01"]._osprey_connector is connector


@pytest.mark.parametrize(
    ("control_system_type", "simulated"),
    [("virtual_accelerator", True), ("epics", False), ("standin", False)],
)
def test_the_worker_passes_its_lane_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control_system_type: str, simulated: bool
) -> None:
    monkeypatch.setattr(qserver_startup, "resolve_control_system_type", lambda: control_system_type)
    env = _stock_devices_env(tmp_path)

    devices = asyncio.run(qserver_startup.build_devices(env=env, connector=FakeConnector()))

    assert devices["corrector_01"]._simulated is simulated


def test_address_named_devices_build_and_stay_visible_to_queueserver(tmp_path: Path) -> None:
    """A device named by its own channel address survives the whole worker path.

    A device file may name each device after the address it drives or reads, so
    the worker namespace is keyed by colon-bearing names that are not Python
    identifiers. Nothing in this path may quietly drop them: the plan
    functions' identifier filter applies to plan names only, and the manager's
    namespace scan — which decides what the manager will accept in a queue item
    — reports devices by their namespace key.
    """
    from bluesky_queueserver.manager.profile_ops import existing_plans_and_devices_from_nspace

    connector = FakeConnector()
    setpoint = "SR:MAG:HCM:01:CURRENT:SP"
    readback = "SR:MAG:HCM:01:CURRENT:RB"
    bpm = "SR:DIAG:BPM:01:POSITION:X"
    env = _devices_env(
        tmp_path,
        {
            "settables": [{"name": setpoint, "setpoint": setpoint, "readback": readback}],
            "readables": [{"name": bpm, "pv": bpm}],
        },
    )

    devices = asyncio.run(qserver_startup.build_devices(env=env, connector=connector))

    assert sorted(devices) == [bpm, setpoint]
    assert isinstance(devices[setpoint], ConnectorSettable)
    assert isinstance(devices[bpm], ConnectorReadable)
    # ophyd-async takes the colon name verbatim — it is also the event-data key.
    assert devices[setpoint].name == setpoint

    namespace = qserver_startup.build_namespace(
        env={}, run_engine=FakeRunEngine(), devices=devices, plans={}
    )
    _plans, existing_devices, _, _ = existing_plans_and_devices_from_nspace(nspace=namespace)

    assert {setpoint, bpm} <= set(existing_devices)


def test_built_devices_read_through_the_connector(tmp_path: Path) -> None:
    connector = FakeConnector()
    env = _devices_env(tmp_path, {"readables": [_BPM_ENTRY]})
    devices = asyncio.run(qserver_startup.build_devices(env=env, connector=connector))

    asyncio.run(devices["bpm_01"].read())

    assert connector.reads == ["SR:DIAG:BPM:01:X:RB"]


def test_a_readables_only_device_file_builds_that_half_alone(tmp_path: Path) -> None:
    """Both sections are optional: a file listing only readables is a valid
    monitoring-only worker, not an empty one."""
    env = _devices_env(tmp_path, {"readables": [_BPM_ENTRY]})

    devices = asyncio.run(qserver_startup.build_devices(env=env, connector=FakeConnector()))

    assert sorted(devices) == ["bpm_01"]


# ---------------------------------------------------------------------------
# Connector selection
# ---------------------------------------------------------------------------


def test_control_system_type_falls_back_to_the_simulator_when_config_is_unreadable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import osprey_connectors.config as config_module

    def _raise(*_: Any, **__: Any) -> Any:
        raise FileNotFoundError("no project config context")

    monkeypatch.setattr(config_module, "get_config_value", _raise)

    assert qserver_startup.resolve_control_system_type() == "virtual_accelerator"


@pytest.mark.parametrize("control_system_type", ["virtual_accelerator", "epics", "standin"])
def test_epics_like_types_get_a_gateway_less_type_config(control_system_type: str) -> None:
    config = qserver_startup.build_connector_config(control_system_type, {"type": "epics"})

    assert config["type"] == control_system_type
    assert config["connector"][control_system_type] == {"timeout_s": 5.0}
    assert "gateways" not in config["connector"][control_system_type]


def test_other_types_are_forwarded_through_untouched() -> None:
    assert qserver_startup.build_connector_config("doocs", {"type": "doocs"}) == {
        "type": "doocs",
        "connector": {"doocs": {}},
    }


def test_the_simulator_in_process_keeps_its_venue_and_gets_no_timeout() -> None:
    """No Channel Access, so no CA timeout block; the venue travels with the type."""
    section = {
        "type": "virtual_accelerator",
        "connector": {"virtual_accelerator": {"serving": "in_process"}},
    }
    assert qserver_startup.build_connector_config("virtual_accelerator", section) == {
        "type": "virtual_accelerator",
        "connector": {"virtual_accelerator": {"serving": "in_process"}},
    }


# ---------------------------------------------------------------------------
# Degraded-lane posture
# ---------------------------------------------------------------------------

_DEPLOYMENT_WIDE_MODE_KEY = "control_system.limits_checking.mode"
"""The deployment-wide limits key a degraded lane must be answered by."""

_PER_TYPE_MODE_KEY = "control_system.connector.virtual_accelerator.limits_checking.mode"
"""The per-type key a lane that resolved its own target is answered by."""


def _posture_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Config whose in-process simulator block relaxes what the deployment-wide keys refuse.

    The tier allows writes; the two limits postures disagree on purpose: the
    connector block allows unlisted channels, the deployment-wide keys do not.
    Which one a built connector ends up reading is then observable on the
    connector itself, which is what the degraded lane turns on. The loaded config sits in the
    render of a built tree, beside the simulator view the connector serves.
    """
    database = tmp_path / "limits.json"
    database.write_text(
        json.dumps(
            {"SR:MAG:HCM:01:CUR:SP": {"writable": True, "min_value": -1.0, "max_value": 1.0}}
        ),
        encoding="utf-8",
    )
    section: dict[str, Any] = {
        "type": "virtual_accelerator",
        "writes": "allowed",
        "limits_checking": {
            "enabled": True,
            "mode": "exclusive",
            "database_path": str(database),
        },
        "connector": {
            "virtual_accelerator": {
                "serving": "in_process",
                "limits_checking": {"enabled": True, "mode": "optional"},
            }
        },
    }
    values: dict[str, Any] = {
        "control_system": section,
        "control_system.limits_checking.database_path": str(database),
        "services.bluesky.target": "va",
    }

    monkeypatch.setattr(
        "osprey_connectors.config.get_config_value",
        lambda key, default=None: values.get(key, default),
    )
    render = served_tree(tmp_path / "served", ["SR:MAG:HCM:01:CUR:SP"]).parent.parent
    monkeypatch.setattr(
        "osprey_connectors.config.default_config_path", lambda: str(render / "config.yml")
    )
    # The write posture is refused outright in a readonly run, which would make
    # both lanes agree for a reason that has nothing to do with the stamp.
    monkeypatch.delenv("OSPREY_EXECUTION_MODE", raising=False)


def _pin_lane(monkeypatch: pytest.MonkeyPatch, lane_degraded: str | None) -> None:
    """Pin the lane resolver to an in-process simulator worker, degraded or not."""
    from osprey.services.bluesky_bridge import queue_backend

    monkeypatch.setattr(
        queue_backend, "resolve_lane_connector_type", lambda: ("virtual_accelerator", lane_degraded)
    )


def test_a_degraded_lane_is_built_unstamped_before_its_validator_is_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The stamp has to be gone BEFORE ``connect()``, not after it.

    A connector loads its limits validator inside ``connect()``, keyed on the
    stamp the factory left. Clearing the stamp afterwards therefore fixes the
    write posture (read live off the attribute) while leaving the validator
    already built against the baseline type's block — a lane addressing a
    machine that block never described, running with that machine's limits
    policy. Both halves have to land on the deployment-wide pair.
    """
    _posture_config(monkeypatch, tmp_path)
    _pin_lane(
        monkeypatch, "Lane 'live' declares the 'live' target, which this deployment cannot resolve"
    )

    connector = asyncio.run(qserver_startup.create_connector())

    assert connector._connector_type is None
    assert connector.limits_validator.policy["mode_key"] == (_DEPLOYMENT_WIDE_MODE_KEY)
    assert connector.limits_validator.policy["mode"] == "exclusive"
    assert connector._writes_enabled is False
    assert qserver_startup.worker_writes_enabled() is False


def test_a_degraded_live_lane_refuses_each_worker_write_target_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The degraded lane's left-alone target stamp is what refuses its writes.

    The lane declares ``live`` on a deployment with no live connector block, so
    it is built as the baseline simulator while stamped with a target nothing
    resolves. The tier allows writes and the owner's record has ``live``
    switched on, so the only term left to refuse is the target: the connector's
    verdict answers ``target_unknown``, and the simulator never sees the put.
    """
    from osprey.services.bluesky_bridge import queue_backend
    from osprey_connectors import config as connector_config
    from osprey_connectors.errors import ChannelWriteBlockedError
    from osprey_connectors.refusals import refusal_phrase

    _posture_config(monkeypatch, tmp_path)
    configured = connector_config.get_config_value

    def with_live_lane(key: str, default: Any = None) -> Any:
        if key == f"services.{queue_backend.DEFAULT_LANE}.target":
            return "live"
        return configured(key, default)

    monkeypatch.setattr("osprey_connectors.config.get_config_value", with_live_lane)
    monkeypatch.delenv(queue_backend.LANE_ENV, raising=False)
    root = tmp_path / "agent-data"
    isolate_verdict_environment(monkeypatch, root)
    write_control_context(root, target="live", switch={"live": "on"})
    reset_verdict_state()

    assert queue_backend.resolve_lane_connector_type()[1] is not None
    connector = asyncio.run(qserver_startup.create_connector())
    channel = "SR:MAG:HCM:01:CUR:SP"
    before = asyncio.run(connector.read_channel(channel)).value

    with pytest.raises(ChannelWriteBlockedError) as refused:
        asyncio.run(connector.write_channel_checked(channel, before + 0.5))

    assert refusal_phrase("target_unknown", None) in str(refused.value)
    assert asyncio.run(connector.read_channel(channel)).value == before
    assert qserver_startup.worker_writes_enabled() is False


def test_a_resolved_lane_keeps_its_own_types_posture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The non-degraded lane is the control: it reads the block for its type.

    Its writes are decided by the verdict for the target it is stamped with,
    so this login's record has that target switched on: what the connector
    answers is then the tier and the stamp, not a switch left off.
    """
    _posture_config(monkeypatch, tmp_path)
    _pin_lane(monkeypatch, None)
    root = tmp_path / "agent-data"
    isolate_verdict_environment(monkeypatch, root)
    write_control_context(root, target="va", switch={"va": "on"})
    reset_verdict_state()

    connector = asyncio.run(qserver_startup.create_connector())

    assert connector._connector_type == "virtual_accelerator"
    assert connector.limits_validator.policy["mode_key"] == _PER_TYPE_MODE_KEY
    assert connector.limits_validator.policy["mode"] == "optional"
    assert connector._writes_enabled is True
    assert qserver_startup.worker_writes_enabled() is True


# ---------------------------------------------------------------------------
# Plan namespace construction
# ---------------------------------------------------------------------------


def test_each_catalog_plan_becomes_a_named_generator_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans = _catalog(tmp_path, monkeypatch)

    functions = qserver_startup.build_plan_functions({}, plans)

    assert sorted(functions) == ["sample_scan"]
    plan_function = functions["sample_scan"]
    # Queueserver's namespace scan only recognizes generator functions as
    # plans; anything else is silently invisible to the manager.
    assert inspect.isgeneratorfunction(plan_function)
    assert plan_function.__name__ == "sample_scan"
    assert plan_function.__doc__ == "A sample catalog plan."


def test_plan_namespace_is_loaded_from_the_plan_dirs_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(plan_loader, "_SHIPPED_PLANS_DIR", tmp_path / "no-shipped-dir")
    monkeypatch.setenv(_PLAN_DIRS_ENV, str(_write_plan_dir(tmp_path, "env_sourced_scan")))

    functions = qserver_startup.build_plan_functions({})

    assert "env_sourced_scan" in functions


def test_plan_function_reconstructs_the_params_model_from_json_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans = _catalog(tmp_path, monkeypatch)
    devices = {"corrector_01": object(), "bpm_01": object()}

    plan_function = qserver_startup.build_plan_functions(devices, plans)["sample_scan"]
    message = next(plan_function(**_sample_kwargs()))

    params = message["params"]
    assert params.__class__ is plans["sample_scan"].schema
    assert params.monitors == ["bpm_01"]
    # The nested JSON object came back as the plan's own nested model, with
    # its declared types — not as the raw dict the queue item carried.
    assert params.axes[0].setpoint == "corrector_01"
    assert params.axes[0].points == 3
    assert isinstance(params.axes[0].start, float)


def test_plan_function_resolves_device_names_against_the_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans = _catalog(tmp_path, monkeypatch)
    corrector = object()
    detector = object()
    devices = {"corrector_01": corrector, "bpm_01": detector}

    plan_function = qserver_startup.build_plan_functions(devices, plans)["sample_scan"]
    message = next(plan_function(**_sample_kwargs()))

    assert message["devices"] == [corrector, detector]


def test_plan_function_rejects_kwargs_that_fail_the_params_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans = _catalog(tmp_path, monkeypatch)
    plan_function = qserver_startup.build_plan_functions({}, plans)["sample_scan"]

    bad_kwargs = _sample_kwargs()
    bad_kwargs["axes"][0]["points"] = 1  # schema requires >= 2

    with pytest.raises(ValidationError):
        next(plan_function(**bad_kwargs))


def test_unknown_device_name_names_the_device_and_what_the_worker_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans = _catalog(tmp_path, monkeypatch)
    plan_function = qserver_startup.build_plan_functions({"bpm_01": object()}, plans)["sample_scan"]

    with pytest.raises(KeyError) as excinfo:
        next(plan_function(**_sample_kwargs()))

    message = str(excinfo.value)
    assert "corrector_01" in message
    assert "bpm_01" in message


def test_unknown_device_error_bounds_the_available_devices_phrase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A roster of thousands must not blow the KeyError message up with it.

    The device list is interpolated straight into a KeyError the worker
    ships back over 0MQ into an operator's plan-submission error; it has to
    stay bounded prose, not enumerate a namespace that can run into the
    thousands.
    """
    plans = _catalog(tmp_path, monkeypatch)
    devices = {f"bpm_{i:04d}": object() for i in range(500)}
    plan_function = qserver_startup.build_plan_functions(devices, plans)["sample_scan"]

    with pytest.raises(KeyError) as excinfo:
        next(plan_function(**_sample_kwargs()))

    message = str(excinfo.value)
    omitted = len(devices) - preflight.DEVICE_NAME_LIMIT
    assert len(message) < 2000
    assert f"+{omitted} more" in message
    assert "GET /devices" in message
    # Bounded means bounded: most of the 500 names must not appear at all.
    assert message.count("bpm_") <= preflight.DEVICE_NAME_LIMIT


def test_available_devices_phrase_lists_everything_within_the_cap() -> None:
    available = {"bpm_01", "corrector_01"}

    phrase = preflight.available_devices_phrase(available)

    assert phrase == "['bpm_01', 'corrector_01']"


def test_available_devices_phrase_caps_and_counts_a_large_set() -> None:
    available = {f"bpm_{i:04d}" for i in range(500)}

    phrase = preflight.available_devices_phrase(available)

    assert phrase.count("bpm_") == preflight.DEVICE_NAME_LIMIT
    assert f"+{500 - preflight.DEVICE_NAME_LIMIT} more" in phrase
    assert "GET /devices" in phrase


def test_plan_whose_name_is_not_an_identifier_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    plans = _catalog(tmp_path, monkeypatch)
    plans["not an identifier"] = plans["sample_scan"]

    with caplog.at_level("WARNING"):
        functions = qserver_startup.build_plan_functions({}, plans)

    assert sorted(functions) == ["sample_scan"]
    assert "not an identifier" in caplog.text


# ---------------------------------------------------------------------------
# The declared contract: what a plan is allowed to resolve
# ---------------------------------------------------------------------------
#
# A plan's params declare, field by field, which channels it moves and which it
# reads. That declaration is also its bound: the wrapper hands `build_plan`
# only the declared channels, so nothing else the worker happens to hold is
# reachable from inside a run.


def test_a_plan_receives_only_the_channels_its_params_declare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans = _catalog(tmp_path, monkeypatch)
    corrector = object()
    monitor = object()
    devices = {
        "corrector_01": corrector,
        "bpm_01": monitor,
        # Built by this worker, named by nothing in these params.
        "corrector_02": object(),
        "bpm_02": object(),
    }

    plan_function = qserver_startup.build_plan_functions(devices, plans)["sample_scan"]
    message = next(plan_function(**_sample_kwargs()))

    # Both roles come through — the movable one from a nested model reached
    # through a list, the readable one from a top-level list.
    assert message["offered"] == ["bpm_01", "corrector_01"]
    assert message["devices"] == [corrector, monitor]


def test_a_channel_named_by_an_undeclared_field_is_not_resolvable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A role-less field's channel is out of reach even when the worker has it.

    This is the whole point of declaring: a plan reaches what its contract
    names, and a device it never declared is absent from the mapping however
    many devices the worker built. The failure says so — including that the
    device does exist here — rather than reading as a missing device.
    """
    plans = _catalog(tmp_path, monkeypatch, "undeclared_scan", source=_undeclared_field_plan_source)
    devices = {"corrector_01": object(), "bpm_01": object()}

    plan_function = qserver_startup.build_plan_functions(devices, plans)["undeclared_scan"]

    with pytest.raises(KeyError) as excinfo:
        next(plan_function(corrector="corrector_01", knob="bpm_01"))

    message = str(excinfo.value)
    assert "bpm_01" in message
    assert "do not declare as a movable, triggered or readable channel" in message
    # And it still names what this worker actually has, which is what tells an
    # author the device is there and the declaration is what is missing.
    assert "corrector_01" in message


class _StatesATriggerWrite:
    """A device whose trigger states one write: a device a plan triggers."""

    def trigger_writes(self) -> tuple[ChannelWrite, ...]:
        return (ChannelWrite("ES1:MCA01:ACQ", 1),)


def test_a_triggerable_named_as_readable_is_refused_before_the_plan_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans = _catalog(tmp_path, monkeypatch)
    built: list[Any] = []
    spec = plans["sample_scan"]
    plans["sample_scan"] = dataclasses.replace(
        spec, plan=lambda devices, params: built.append(params) or spec.plan(devices, params)
    )
    devices = {"corrector_01": object(), "bpm_01": _StatesATriggerWrite()}

    plan_function = qserver_startup.build_plan_functions(devices, plans)["sample_scan"]

    with pytest.raises(ValueError) as raised:
        next(plan_function(**_sample_kwargs()))
    assert str(raised.value) == (
        "plan 'sample_scan' names 'bpm_01' as a readable channel; 'bpm_01' is triggered, "
        "not read — declare it under a triggered field"
    )
    assert built == []


class _Records:
    """A device that records the data keys it states."""

    def __init__(self, *keys: str) -> None:
        self.keys = keys

    def data_keys(self) -> tuple[str, ...]:
        return self.keys


#: The refusal ``sample_scan`` meets when its two devices record one key.
_COLLISION = (
    "refusing plan 'sample_scan' before it writes anything: devices 'corrector_01' and "
    "'bpm_01' both record 'SR:BPM:01:X'; declare one of them"
)


def test_a_colliding_plan_is_refused_before_the_probe_and_before_the_plan_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans = _catalog(tmp_path, monkeypatch)
    built: list[Any] = []
    spec = plans["sample_scan"]
    plans["sample_scan"] = dataclasses.replace(
        spec, plan=lambda devices, params: built.append(params) or spec.plan(devices, params)
    )
    devices = {"corrector_01": _Records("SR:BPM:01:X"), "bpm_01": _Records("SR:BPM:01:X")}

    plan_function = qserver_startup.build_plan_functions(devices, plans)["sample_scan"]

    with pytest.raises(ValueError) as raised:
        next(plan_function(**_sample_kwargs()))
    assert str(raised.value) == _COLLISION
    assert built == []


def test_filtering_leaves_the_wrapper_annotations_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Narrowing the device mapping must not disturb the manager's signature read.

    The wrapper's rebound ``__annotations__`` are what let upstream build this
    plan's validation model at all (see the PEP 563 pin below); they are a
    property of the wrapper, not of the devices it closes over.
    """
    plans = _catalog(tmp_path, monkeypatch)

    plan_function = qserver_startup.build_plan_functions({"bpm_01": object()}, plans)["sample_scan"]

    assert plan_function.__annotations__ == {"kwargs": Any, "return": Generator[Any, Any, Any]}
    assert inspect.signature(plan_function).parameters["kwargs"].kind is (
        inspect.Parameter.VAR_KEYWORD
    )


def test_the_wrapper_stamps_no_metadata_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wrapper narrows devices; it stamps no metadata of its own.

    Run identity is stamped on the enqueue path, as the queue item's metadata.
    A wrapper that also injected metadata here would be a second, competing
    source of it, so the documents a run carries are the ones ``build_plan``
    asked for and nothing else.

    Not a transparency claim about the message stream as a whole: over
    connector-backed devices the wrapper prepends one ``wait_for`` message, the
    pre-flight probe (see the pre-flight section below). These devices are bare
    objects carrying no address, so there is nothing to probe and the stream
    here is the plan's own.
    """
    plans = _catalog(tmp_path, monkeypatch)
    devices = {"corrector_01": object(), "bpm_01": object()}

    plan_function = qserver_startup.build_plan_functions(devices, plans)["sample_scan"]
    messages = list(plan_function(**_sample_kwargs()))

    assert len(messages) == 1
    assert sorted(messages[0]) == ["devices", "offered", "params"]


# ---------------------------------------------------------------------------
# Pre-flight reachability: the per-run probe
# ---------------------------------------------------------------------------
#
# These run a REAL ``RunEngine`` over the wrapper. The probe rides on a
# ``wait_for`` message so that it runs on the RunEngine's own loop, and whether
# the RunEngine actually creates the awaitable and hands the finished task back
# is the whole mechanism — a double that answered the message the way this
# module hopes it is answered would prove nothing about it. The plan the
# RunEngine is given moves a real connector-mediated device, so "refused before
# anything moved" is asserted against the connector's own write log.

_SETPOINT_ADDRESS = _CORRECTOR_ENTRY["setpoint"]
_READBACK_ADDRESS = _CORRECTOR_ENTRY["readback"]
_MONITOR_ADDRESS = _BPM_ENTRY["pv"]


class ProbeConnector(FakeConnector):
    """``FakeConnector`` plus the reachability probe the pre-flight asks for.

    An address in ``dead`` never answers. An address in ``flaky`` fails its
    first probe and answers every one after it — the gateway-under-load case
    the probe's one serial retry exists for. Every probe is recorded, so a test
    can assert both which addresses were asked and how often.
    """

    def __init__(self, dead: Any = (), flaky: Any = ()) -> None:
        super().__init__()
        self.dead = set(dead)
        self.flaky = set(flaky)
        self.probed: list[str] = []

    async def validate_channel(self, address: str) -> bool:
        self.probed.append(address)
        if address in self.dead:
            return False
        if address in self.flaky:
            self.flaky.discard(address)
            return False
        return True


def _moving_plan_source(name: str) -> str:
    """A catalog plan the RunEngine can actually run, and that moves a channel.

    Declares one movable and one readable — so the declared set covers both
    halves of a settable and a readable's single channel — and drives the
    movable to the value ``FakeConnector`` reads back, so the move settles
    immediately instead of polling for a readback that never arrives.
    """
    return (
        "from bluesky.utils import Msg\n"
        "from pydantic import BaseModel\n\n"
        "from osprey.services.bluesky_bridge.plan_fields import (\n"
        "    MovableChannel,\n"
        "    ReadableChannel,\n"
        ")\n\n\n"
        "PLAN_METADATA = {\n"
        f'    "name": {name!r},\n'
        '    "description": "A sample catalog plan that moves one channel.",\n'
        '    "writes": True,\n'
        "}\n\n\n"
        "class PARAMS(BaseModel):\n"
        "    movable: MovableChannel\n"
        "    readable: ReadableChannel\n\n\n"
        "def build_plan(devices, params):\n"
        "    movable, _readable = devices[params.movable], devices[params.readable]\n"
        "    def _gen():\n"
        "        yield Msg('open_run', None)\n"
        "        yield Msg('set', movable, 0.0, group='move')\n"
        "        yield Msg('wait', None, group='move')\n"
        "        yield Msg('close_run', None)\n"
        "    return _gen()\n"
    )


def _moving_plan_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connector: ProbeConnector
) -> Any:
    """The wrapper for a runnable plan over real connector-mediated devices."""
    plans = _catalog(tmp_path, monkeypatch, "moving_scan", source=_moving_plan_source)
    devices = asyncio.run(
        qserver_startup.build_devices(env=_stock_devices_env(tmp_path), connector=connector)
    )
    return qserver_startup.build_plan_functions(devices, plans)["moving_scan"]


def _moving_kwargs() -> dict[str, Any]:
    return {"movable": "corrector_01", "readable": "bpm_01"}


def test_a_run_probes_every_address_its_declared_devices_touch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both halves of the settable and the readable's channel, then the plan runs.

    A settable's readback is probed alongside its setpoint because the move
    itself reads it to settle — an unreachable readback fails the run just as
    an unreachable setpoint does.
    """
    from bluesky import RunEngine

    connector = ProbeConnector()
    plan_function = _moving_plan_function(tmp_path, monkeypatch, connector)

    RunEngine()(plan_function(**_moving_kwargs()))

    assert sorted(connector.probed) == sorted(
        [_SETPOINT_ADDRESS, _READBACK_ADDRESS, _MONITOR_ADDRESS]
    )
    # Every address answered first time, so the plan built and ran: the move it
    # carries reached the connector.
    assert connector.writes == [(_SETPOINT_ADDRESS, 0.0)]


@pytest.mark.parametrize("dead_address", [_SETPOINT_ADDRESS, _READBACK_ADDRESS, _MONITOR_ADDRESS])
def test_one_dead_address_refuses_the_run_before_anything_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dead_address: str
) -> None:
    """The refusal names the address, the bound it was given, and the machine.

    Whichever of the three declared addresses is dead, the run is refused
    before the plan is even built — so the connector was never asked to write,
    which is exactly the mid-run partial application this pre-flight replaces.
    """
    from bluesky import RunEngine

    from osprey.services.bluesky_bridge import queue_backend

    monkeypatch.setenv(queue_backend.LANE_ENV, "bluesky_va")
    connector = ProbeConnector(dead=[dead_address])
    plan_function = _moving_plan_function(tmp_path, monkeypatch, connector)

    with pytest.raises(ConnectionError) as excinfo:
        RunEngine()(plan_function(**_moving_kwargs()))

    lane, target = queue_backend.resolve_lane_identity()
    message = str(excinfo.value)
    assert lane == "bluesky_va"
    assert f"lane {lane} (target {target})" in message
    assert f"1 declared channel did not respond within 5 s: {dead_address}" in message
    assert connector.writes == []


def test_a_channel_that_answers_the_retry_runs_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dropped first probe is not a dead channel.

    A gateway under load drops probes for channels that are perfectly healthy,
    and refusing those runs would be worse than the failure being fixed — so
    the address is asked once more, serially, and answering that is enough.
    """
    from bluesky import RunEngine

    connector = ProbeConnector(flaky=[_SETPOINT_ADDRESS])
    plan_function = _moving_plan_function(tmp_path, monkeypatch, connector)

    RunEngine()(plan_function(**_moving_kwargs()))

    assert connector.probed.count(_SETPOINT_ADDRESS) == 2
    assert connector.writes == [(_SETPOINT_ADDRESS, 0.0)]


def test_previewing_a_plan_probes_no_channel_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only walk moves nothing, so it has nothing to refuse.

    ``walk_launch`` consumes the wrapper's messages without executing
    any of them and with no RunEngine behind it, so the probe is never awaited
    — a preview must not turn into control-system traffic on the strength of a
    question about a run that is not happening.
    """
    connector = ProbeConnector(dead=[_SETPOINT_ADDRESS])
    plan_function = _moving_plan_function(tmp_path, monkeypatch, connector)

    preview = qserver_startup.preview_plan_in_namespace(
        "moving_scan", _moving_kwargs(), {"moving_scan": plan_function}
    )

    assert preview["ok"] is True
    assert preview["total_moves"] == 1
    assert connector.probed == []
    assert connector.writes == []


def test_the_probe_runs_per_run_not_once_per_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same plan function, run twice, asks again the second time.

    This is why the seam is here and not at enqueue: what a run needs is that
    its channels are alive *now*, and an IOC can go down between two runs of
    the same queued plan.
    """
    from bluesky import RunEngine

    connector = ProbeConnector()
    plan_function = _moving_plan_function(tmp_path, monkeypatch, connector)

    RunEngine()(plan_function(**_moving_kwargs()))
    connector.dead = {_SETPOINT_ADDRESS}

    with pytest.raises(ConnectionError):
        RunEngine()(plan_function(**_moving_kwargs()))

    # One write from the first run, none from the second.
    assert connector.writes == [(_SETPOINT_ADDRESS, 0.0)]


def test_devices_that_expose_no_address_run_unprobed_and_say_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A device set that is not connector-mediated has nothing to probe.

    In the worker every device is a ``ConnectorSettable``/``ConnectorReadable``,
    so this is unreachable there — but a run that silently skips its own gate
    is exactly the thing an operator must not have to guess at, so the skip is
    logged rather than merely allowed.
    """
    plans = _catalog(tmp_path, monkeypatch)
    devices = {"corrector_01": object(), "bpm_01": object()}
    plan_function = qserver_startup.build_plan_functions(devices, plans)["sample_scan"]

    with caplog.at_level("WARNING"):
        message = next(plan_function(**_sample_kwargs()))

    assert sorted(message["offered"]) == ["bpm_01", "corrector_01"]
    assert "without a reachability pre-flight" in caplog.text


def test_a_probe_that_raises_still_refuses_the_run_before_any_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail closed: a probe that errors is not an address that answered.

    A connector whose ``validate_channel`` raises says nothing about whether
    the channel is there, and a gate that reads "no answer" as "go ahead" is
    not a gate.
    """
    from bluesky import RunEngine

    class RaisingProbeConnector(ProbeConnector):
        async def validate_channel(self, address: str) -> bool:
            self.probed.append(address)
            raise RuntimeError("the gateway is not answering")

    connector = RaisingProbeConnector()
    plan_function = _moving_plan_function(tmp_path, monkeypatch, connector)

    with pytest.raises(ConnectionError) as excinfo:
        RunEngine()(plan_function(**_moving_kwargs()))

    assert _SETPOINT_ADDRESS in str(excinfo.value)
    assert connector.writes == []


def test_a_refusal_over_a_large_declared_set_stays_bounded_prose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan may declare hundreds of channels; the refusal may not list them all.

    This text crosses a 0MQ hop into an operator's plan-submission failure, the
    same trip the unresolved-device message makes, and a roster-derived plan
    that names a whole subsystem would otherwise push tens of kilobytes of
    addresses through it.
    """
    from bluesky import RunEngine

    monitors = [
        {"name": f"bpm_{index:03d}", "pv": f"SR:DIAG:BPM:{index:03d}:X:RB"} for index in range(250)
    ]
    env = _devices_env(tmp_path, {"settables": [_CORRECTOR_ENTRY], "readables": monitors})
    plans = _catalog(tmp_path, monkeypatch)
    connector = ProbeConnector(
        dead=[_SETPOINT_ADDRESS, _READBACK_ADDRESS, *(entry["pv"] for entry in monitors)]
    )
    devices = asyncio.run(qserver_startup.build_devices(env=env, connector=connector))
    plan_function = qserver_startup.build_plan_functions(devices, plans)["sample_scan"]
    kwargs = {
        "monitors": [entry["name"] for entry in monitors],
        "axes": [{"setpoint": "corrector_01", "start": 0.0, "stop": 1.0, "points": 3}],
    }

    with pytest.raises(ConnectionError) as excinfo:
        RunEngine()(plan_function(**kwargs))

    message = str(excinfo.value)
    assert len(message) < 2000
    assert f"+{252 - preflight.DEVICE_NAME_LIMIT} more" in message
    assert "252 declared channels did not respond" in message
    assert connector.writes == []


def test_a_budget_exhausted_sweep_refuses_without_claiming_the_channels_are_dead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the wrapper says when the pre-flight ran out of time.

    Nothing here answered a probe, so nothing may be reported as having failed
    one — the refusal says the channels were left unchecked, and names the
    budget that ran out rather than a per-probe timeout no probe ever reached.
    """
    from bluesky import RunEngine

    monkeypatch.setattr(preflight, "PROBE_BUDGET_S", 0.05)
    monkeypatch.setattr(preflight, "PROBE_BUDGET_MAX_S", 0.05)

    # The stall is far longer than any bound below, so finishing under the bound
    # proves the budget ended the probe, with room for a loaded runner's
    # RunEngine set-up and teardown inside the bound.
    stall_s = 60.0

    class StallingProbeConnector(ProbeConnector):
        async def validate_channel(self, address: str) -> bool:
            self.probed.append(address)
            await asyncio.sleep(stall_s)
            return True

    connector = StallingProbeConnector()
    plan_function = _moving_plan_function(tmp_path, monkeypatch, connector)

    started = time.monotonic()
    with pytest.raises(ConnectionError) as excinfo:
        RunEngine()(plan_function(**_moving_kwargs()))
    elapsed = time.monotonic() - started

    message = str(excinfo.value)
    assert elapsed < stall_s / 4, f"the pre-flight ran {elapsed:.2f}s against a 0.05s budget"
    assert "3 further channels were still unchecked when the 0.05 s pre-flight budget expired" in (
        message
    )
    assert "did not respond within" not in message
    assert len(message) < 2000
    assert connector.writes == []


# ---------------------------------------------------------------------------
# Namespace assembly
# ---------------------------------------------------------------------------


def test_namespace_holds_the_run_engine_the_devices_and_the_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans = _catalog(tmp_path, monkeypatch)
    run_engine = FakeRunEngine()
    devices = {"corrector_01": object(), "bpm_01": object()}

    namespace = qserver_startup.build_namespace(
        env={}, run_engine=run_engine, devices=devices, plans=plans
    )

    assert namespace["RE"] is run_engine
    assert namespace["corrector_01"] is devices["corrector_01"]
    assert callable(namespace["sample_scan"])


def test_a_worker_with_plans_runs_each_under_the_lanes_run_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.services.bluesky_bridge import queue_backend, run_lock

    monkeypatch.setattr(queue_backend, "resolve_lane_connector_type", lambda: ("epics", None))
    monkeypatch.setattr(queue_backend, "resolve_lane_identity", lambda: ("bluesky_va", "va"))
    taken: list[str] = []
    real_preprocessor = run_lock.run_lock_preprocessor

    def preprocessor(target: str, **kwargs: Any) -> Any:
        taken.append(target)
        return real_preprocessor(target, **kwargs)

    monkeypatch.setattr(run_lock, "run_lock_preprocessor", preprocessor)
    run_engine = FakeRunEngine()

    qserver_startup.build_namespace(
        env={},
        run_engine=run_engine,
        devices={"corrector_01": object()},
        plans=_catalog(tmp_path, monkeypatch),
    )

    assert taken == ["va"]
    assert len(run_engine.preprocessors) == 1
    assert callable(run_engine.state_hook), "the lock is released when the engine is done"


def test_a_degraded_lane_and_a_device_less_worker_take_no_run_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.services.bluesky_bridge import queue_backend

    monkeypatch.setattr(
        queue_backend, "resolve_lane_connector_type", lambda: ("epics", "target unknown")
    )
    degraded = FakeRunEngine()
    qserver_startup.build_namespace(
        env={},
        run_engine=degraded,
        devices={"corrector_01": object()},
        plans=_catalog(tmp_path, monkeypatch),
    )
    browse_only = FakeRunEngine()
    qserver_startup.build_namespace(env={}, run_engine=browse_only, devices={}, plans={})

    assert degraded.preprocessors == []
    assert browse_only.preprocessors == []


def test_a_device_less_worker_registers_no_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    plans = _catalog(tmp_path, monkeypatch)
    run_engine = FakeRunEngine()

    with caplog.at_level("WARNING"):
        namespace = qserver_startup.build_namespace(
            env={}, run_engine=run_engine, devices={}, plans=plans
        )

    # Browse-only: exposing plans here would advertise executable work that
    # could only fail at run time against devices that were never built.
    assert list(namespace) == ["RE"]
    assert "registering no plans" in caplog.text


def test_namespace_builds_devices_on_the_run_engine_loop_when_none_are_supplied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The async device build must be awaited on the RunEngine's own loop.

    Devices bind their I/O to whichever loop awaits them, so building them on
    a throwaway loop would leave the run driving devices bound to a loop it
    never touches. Uses a real ``RunEngine`` (its loop runs in a background
    thread from construction) rather than a double, since the loop is the
    point.
    """
    from bluesky import RunEngine

    plans = _catalog(tmp_path, monkeypatch)
    connector = FakeConnector()
    env = _stock_devices_env(tmp_path)
    monkeypatch.setattr(
        qserver_startup,
        "create_connector",
        lambda: asyncio.sleep(0, result=connector),
    )

    run_engine = RunEngine()
    namespace = qserver_startup.build_namespace(env=env, run_engine=run_engine, plans=plans)

    assert isinstance(namespace["corrector_01"], ConnectorSettable)
    assert namespace["corrector_01"]._osprey_connector is connector
    assert callable(namespace["sample_scan"])


def test_the_connect_limit_leaves_the_device_build_its_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The limit is for a control system that does not answer. A facility's
    device file can take longer than that to read and build, on a machine that
    answers at once, and the worker still opens."""
    from osprey.services.bluesky_bridge.devices import _specs_from_file

    plans = _catalog(tmp_path, monkeypatch)
    env = _stock_devices_env(tmp_path)
    connector = FakeConnector()
    monkeypatch.setattr(
        qserver_startup, "create_connector", lambda: asyncio.sleep(0, result=connector)
    )
    monkeypatch.setattr(qserver_startup, "CONNECT_TIMEOUT", 0.05)
    read = _specs_from_file.specs_from_file

    def slow_read(path: Path) -> Any:
        time.sleep(0.3)
        return read(path)

    monkeypatch.setattr(_specs_from_file, "specs_from_file", slow_read)

    namespace = qserver_startup.build_namespace(env=env, plans=plans)

    assert isinstance(namespace["corrector_01"], ConnectorSettable)


def test_a_connect_that_never_answers_fails_the_worker_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A dead control system fails the open; it never leaves the manager waiting."""
    from osprey_connectors.factory import ConnectorFactory

    class Silent:
        async def connect(self, config: dict[str, Any]) -> None:  # noqa: ARG002
            await asyncio.Event().wait()

    _posture_config(monkeypatch, tmp_path)
    _pin_lane(monkeypatch, None)
    monkeypatch.setattr(
        ConnectorFactory,
        "build_control_system_connector",
        lambda *args, **kwargs: (Silent(), {}),
    )
    monkeypatch.setattr(qserver_startup, "CONNECT_TIMEOUT", 0.05)

    with pytest.raises(TimeoutError, match="control system did not connect within"):
        asyncio.run(qserver_startup.create_connector())


def test_queueserver_recognizes_every_plan_and_device_in_the_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The manager's own namespace scan is the contract that decides visibility.

    A plan queueserver does not recognize is silently absent from the allowed
    list rather than an error, so this asserts against the real scanner
    (``bluesky_queueserver`` ships as a hard dependency of
    ``bluesky-queueserver-api``) instead of re-implementing its rules.
    """
    from bluesky_queueserver.manager.profile_ops import existing_plans_and_devices_from_nspace

    plans = _catalog(tmp_path, monkeypatch)
    connector = FakeConnector()
    env = _stock_devices_env(tmp_path)
    devices = asyncio.run(qserver_startup.build_devices(env=env, connector=connector))
    namespace = qserver_startup.build_namespace(
        env={}, run_engine=FakeRunEngine(), devices=devices, plans=plans
    )

    existing_plans, existing_devices, _, _ = existing_plans_and_devices_from_nspace(
        nspace=namespace
    )

    assert "sample_scan" in existing_plans
    assert existing_plans["sample_scan"]["properties"]["is_generator"] is True
    assert {"corrector_01", "bpm_01"} <= set(existing_devices)


# ---------------------------------------------------------------------------
# Document plane
# ---------------------------------------------------------------------------


def test_no_tiled_uri_means_no_tiled_writer() -> None:
    assert qserver_startup.build_tiled_writer(env={}) is None


def test_the_tiled_writer_keeps_every_array_in_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """The writer is built from the URI and API key, and keeps every array reading
    in the run's table, the one part the data route reads."""
    import bluesky.callbacks.tiled_writer as tiled_writer_module

    calls: list[tuple[str, Any]] = []

    class _FakeTiledWriter:
        @staticmethod
        def from_uri(uri: str, **kwargs: Any) -> str:
            calls.append((uri, kwargs.pop("api_key", None)))
            assert kwargs == {"max_array_size": -1}
            return "writer"

    monkeypatch.setattr(tiled_writer_module, "TiledWriter", _FakeTiledWriter)

    writer = qserver_startup.build_tiled_writer(
        env={"BLUESKY_TILED_URI": "http://tiled:8000", "BLUESKY_TILED_API_KEY": "secret"}
    )

    assert writer == "writer"
    assert calls == [("http://tiled:8000", "secret")]


def test_no_publish_address_means_no_publisher() -> None:
    assert qserver_startup.build_zmq_publisher(env={}) is None


def test_publisher_carries_the_client_curve_config(monkeypatch: pytest.MonkeyPatch) -> None:
    import bluesky.callbacks.zmq as zmq_module

    captured: dict[str, Any] = {}

    class _FakePublisher:
        def __init__(self, address: str, *, curve_config: Any = None) -> None:
            captured["address"] = address
            captured["curve_config"] = curve_config

    monkeypatch.setattr(zmq_module, "Publisher", _FakePublisher)

    qserver_startup.build_zmq_publisher(
        env={
            "BLUESKY_ZMQ_PUBLISH_ADDR": "tcp://bridge:5567",
            "BLUESKY_ZMQ_CURVE_SECRET_KEY": "/keys/worker.key_secret",
            "BLUESKY_ZMQ_CURVE_SERVER_PUBLIC_KEY": "/keys/bridge.key",
        }
    )

    assert captured["address"] == "tcp://bridge:5567"
    assert captured["curve_config"].secret_path == Path("/keys/worker.key_secret")
    assert captured["curve_config"].server_public_key == Path("/keys/bridge.key")


@pytest.mark.parametrize(
    "curve_env",
    [
        {"BLUESKY_ZMQ_CURVE_SECRET_KEY": "/keys/worker.key_secret"},
        {"BLUESKY_ZMQ_CURVE_SERVER_PUBLIC_KEY": "/keys/bridge.key"},
    ],
)
def test_half_configured_curve_auth_is_refused(curve_env: dict[str, str]) -> None:
    """Publishing in the clear because one env var was misspelled is exactly
    what this key auth exists to prevent, so a half-set pair raises rather
    than falling back to an unauthenticated socket."""
    env = {"BLUESKY_ZMQ_PUBLISH_ADDR": "tcp://bridge:5567", **curve_env}

    with pytest.raises(ValueError, match="must be set together"):
        qserver_startup.build_zmq_publisher(env=env)


def test_only_configured_document_streams_are_subscribed(monkeypatch: pytest.MonkeyPatch) -> None:
    import bluesky.callbacks.zmq as zmq_module

    monkeypatch.setattr(zmq_module, "Publisher", lambda address, **_: "publisher")
    run_engine = FakeRunEngine()

    subscribed = qserver_startup.subscribe_document_callbacks(
        run_engine, env={"BLUESKY_ZMQ_PUBLISH_ADDR": "tcp://bridge:5567"}
    )

    assert sorted(subscribed) == ["zmq"]
    assert len(run_engine.subscriptions) == 1


def test_a_document_callback_that_raises_degrades_instead_of_aborting_the_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import bluesky.callbacks.zmq as zmq_module

    def _explode(_name: str, _doc: dict[str, Any]) -> None:
        raise RuntimeError("proxy is gone")

    monkeypatch.setattr(zmq_module, "Publisher", lambda address, **_: _explode)
    run_engine = FakeRunEngine()

    subscribed = qserver_startup.subscribe_document_callbacks(
        run_engine, env={"BLUESKY_ZMQ_PUBLISH_ADDR": "tcp://bridge:5567"}
    )
    callback = run_engine.subscriptions[0]

    with caplog.at_level("ERROR"):
        callback("start", {"uid": "abc"})
        callback("event", {"seq_num": 1})

    assert subscribed["zmq"].degraded is True
    assert "degraded" in caplog.text


def test_a_publisher_that_cannot_be_built_never_fails_the_environment_open(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import bluesky.callbacks.zmq as zmq_module

    def _raise(address: str, **_: Any) -> Any:  # noqa: ARG001 - the bluesky zmq Publisher signature
        raise RuntimeError("cannot bind")

    monkeypatch.setattr(zmq_module, "Publisher", _raise)
    run_engine = FakeRunEngine()

    with caplog.at_level("ERROR"):
        subscribed = qserver_startup.subscribe_document_callbacks(
            run_engine, env={"BLUESKY_ZMQ_PUBLISH_ADDR": "tcp://bridge:5567"}
        )

    assert subscribed == {}
    assert run_engine.subscriptions == []
    assert "could not build the zmq document callback" in caplog.text


# ---------------------------------------------------------------------------
# Production-execution-context pins.
#
# Everything above imports this module NORMALLY. In production it is never
# imported at all: it is the RE manager's `--startup-script`, which upstream
# `exec`s. Two whole-stack defects lived in exactly that gap -- green here,
# dead in a container -- so these two pins assert the properties that only the
# exec'd-as-a-script context can violate. Both were found by
# `tests/e2e/test_bluesky_queue_e2e.py`, against real containers.
# ---------------------------------------------------------------------------


def test_startup_script_contains_no_relative_imports_anywhere() -> None:
    """A relative import here takes the whole worker environment down.

    `load_startup_script` runs `exec(code, nspace, nspace)` with `__name__`
    patched to `"__main__"` and NO `__package__`, so `from .devices import ...`
    raises `ImportError: attempted relative import with no known parent
    package` -- and the manager reports only "Failed to start RE Worker
    environment", leaving the deploy with no devices and no plans.

    An AST walk over the WHOLE file, not a grep and not an import-time check:
    the three that shipped were lazy imports nested inside functions, invisible
    to both. Note the file was HALF converted when the defect landed -- its
    `if __name__ == "__main__":` guard already used the absolute form -- so
    "the convention exists in this file" is not evidence that every site
    follows it.
    """
    import ast

    source = Path(qserver_startup.__file__).read_text(encoding="utf-8")
    offenders = [
        f"line {node.lineno}: from {'.' * node.level}{node.module or ''} import "
        + ", ".join(alias.name for alias in node.names)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and node.level > 0
    ]
    assert not offenders, (
        "qserver_startup.py is exec'd as a script with no package context, so it "
        "may never use a relative import -- spell these absolutely "
        "(`from osprey.services.bluesky_bridge... import`):\n  " + "\n  ".join(offenders)
    )


_WORKER_DRIVER = """
import json
import os
import sys
from pathlib import Path

from bluesky_queueserver.manager.profile_ops import (
    load_script_into_existing_nspace,
    load_startup_script,
)
from osprey_connectors.factory import ConnectorFactory


class _Value:
    def __init__(self, value):
        self.value = value
        self.timestamp = 0.0


class _Connector:
    async def connect(self, _config):
        return None

    async def read_channel(self, _address, **_kwargs):
        return _Value(0.0)


ConnectorFactory.build_control_system_connector = staticmethod(
    lambda *_args, **_kwargs: (_Connector(), {})
)

script = Path(sys.argv[1])
namespace = load_startup_script(str(script))
plan_args = {"movable": "corrector_01", "readable": "bpm_01", "targets": [0.0, 0.5]}
catalog = namespace["preview_plan"]("trajectory_scan", plan_args)
source = Path(os.environ["SESSION_PLAN_FILE"]).read_text(encoding="utf-8")
from osprey.services.bluesky_bridge.session_upload import build_upload_script

load_script_into_existing_nspace(
    script=build_upload_script("session_scan", source),
    nspace=namespace,
    script_root_path=str(script.parent),
)
session = namespace["preview_plan"]("session_scan", plan_args)
print(json.dumps({"catalog": catalog, "session": session}))
"""
"""Opens a worker environment the way the manager does and previews one catalog
plan and one uploaded session plan in it: upstream's ``load_startup_script``
on the script at ``argv[1]``, then the bridge's own upload script through
upstream's ``load_script_into_existing_nspace``. Only the connector is a
double, and nothing of the bridge is imported before the script runs, as in
the worker. Run in a fresh interpreter, because the loader edits
``sys.modules``."""


def test_a_worker_opened_from_the_staged_script_previews_catalog_and_session_plans(
    tmp_path: Path,
) -> None:
    """The worker keeps one copy of the bridge modules it built its devices from.

    Upstream drops from ``sys.modules`` every module loaded from the startup
    script's directory once the script has run, and again after every upload.
    Run in place, the script's directory is the bridge package: the pre-flight
    walk and a session plan's upload would then import a second copy of
    ``plan_writes``, whose ``ChannelWrite`` the devices' stated writes are no
    instance of, and both previews would refuse a declared write as unstated.
    The staged copy, in a directory of its own, is what the manager loads.
    """
    import subprocess
    import sys

    plans = tmp_path / "plans"
    plans.mkdir()
    (plans / "trajectory_scan.py").write_text(_trajectory_plan_source("trajectory_scan"))
    session_plan = tmp_path / "session_scan.py"
    session_plan.write_text(_trajectory_plan_source("session_scan"))
    # The render's config, as far as the worker reads it: its lane's target.
    config = tmp_path / "config.yml"
    config.write_text("services:\n  bluesky:\n    target: va\n", encoding="utf-8")
    env = {
        **os.environ,
        **_stock_devices_env(tmp_path),
        _PLAN_DIRS_ENV: str(plans),
        "SESSION_PLAN_FILE": str(session_plan),
        "OSPREY_CONFIG": str(config),
    }

    script = qserver_startup.stage_startup_script()
    try:
        assert script.read_bytes() == Path(qserver_startup.__file__).read_bytes()
        assert [path.name for path in script.parent.iterdir()] == [script.name]
        completed = subprocess.run(
            [sys.executable, "-c", _WORKER_DRIVER, str(script)],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    finally:
        script.unlink()
        script.parent.rmdir()

    assert completed.returncode == 0, completed.stderr[-4000:]
    previews = json.loads(completed.stdout.strip().splitlines()[-1])
    for kind in ("catalog", "session"):
        preview = previews[kind]
        assert preview["ok"] is True, f"the {kind} plan's preview failed: {preview}"
        assert preview["total_writes"] == 2, preview
        assert [write["channel"] for write in preview["writes"]] == [
            _CORRECTOR_ENTRY["setpoint"]
        ], preview


def test_plan_function_annotations_are_real_objects_not_pep563_strings() -> None:
    """The manager builds each plan's validation model off `inspect.signature`.

    This module uses `from __future__ import annotations`, so every annotation
    it writes is a STRING. Upstream wraps a VAR_KEYWORD parameter's annotation
    as `typing.Dict[str, <annotation>]` and hands it to
    `pydantic.create_model`; a string there is an unresolvable forward
    reference in pydantic's namespace, and the manager then refuses EVERY
    enqueue with "`Model` is not fully defined; you should define `Any`" -- a
    failure that reads like a plan problem and is really an
    annotation-representation problem. The wrapper therefore rebinds
    `__annotations__` to real objects.

    Asserted on the objects rather than on `inspect.signature`'s repr: the repr
    of a resolved annotation is not stable across Python versions, while "is
    not a string" is exactly the property upstream needs.

    THIS FILE COVERS ONE FACTORY. The same defect then shipped again in the
    OTHER one (`session_upload._make_session_plan`, which hands session plans
    to the same manager for the same reason), because fixing the site a failure
    points at is not the same as fixing the pattern. The enumerating pin that
    covers BOTH — and forces a third to declare itself — is
    ``test_session_upload.py::test_no_plan_wrapper_ships_pep563_string_annotations``.
    Keep this one as the local guard; add new factories THERE.
    """
    import pydantic

    plans = plan_loader.get_facility_plans().plans
    assert plans, "no catalog plans to build a wrapper from"
    spec = plans[sorted(plans)[0]]

    plan_function = qserver_startup._make_plan_function(spec, devices={})

    annotations = plan_function.__annotations__
    assert annotations, "the wrapper carries no annotations at all"
    for name, annotation in annotations.items():
        assert not isinstance(annotation, str), (
            f"{name!r} is the PEP 563 string {annotation!r}; upstream cannot build a "
            "pydantic model from it and every enqueue would be refused"
        )

    # The property upstream actually exercises, end to end: the VAR_KEYWORD
    # annotation must survive being parameterized into a mapping generic and
    # handed to `create_model`. Upstream spells that `typing.Dict[str, ...]`;
    # `dict[str, ...]` is the same object at runtime and is what this repo's
    # lint allows.
    kwargs_param = inspect.signature(plan_function).parameters["kwargs"]
    model = pydantic.create_model("Model", kwargs=(dict[str, kwargs_param.annotation], {}))
    assert model(kwargs={"anything": 1}).kwargs == {"anything": 1}


# ---------------------------------------------------------------------------
# Read-only pre-flight: preview_plan
# ---------------------------------------------------------------------------
#
# The preview walks a plan's message stream with no RunEngine, so these tests
# assert two things at once: that the reported trajectory is the one the plan
# would drive, and that walking it drives nothing — `FakeConnector` records
# every read and write the device layer would perform.


def _trajectory_plan_source(name: str, *, writes: bool = True, moves: bool = True) -> str:
    """A catalog plan whose message stream drives one movable channel.

    Targets are numpy scalars, as every stock bluesky scan's are: the preview
    has to reduce them to plain JSON numbers on the way out. ``writes`` is the
    plan's declaration; ``moves`` False drops the ``set`` messages, leaving a
    launch that only triggers and reads.
    """
    return (
        "import numpy\n"
        "from bluesky.utils import Msg\n"
        "from pydantic import BaseModel, Field\n\n"
        "from osprey.services.bluesky_bridge.plan_fields import (\n"
        "    MovableChannel,\n"
        "    ReadableChannel,\n"
        ")\n\n\n"
        "PLAN_METADATA = {\n"
        f'    "name": {name!r},\n'
        '    "description": "A sample catalog plan that moves one channel.",\n'
        f'    "writes": {writes!r},\n'
        "}\n\n\n"
        "class PARAMS(BaseModel):\n"
        "    movable: MovableChannel\n"
        "    readable: ReadableChannel\n"
        "    targets: list[float] = Field(..., min_length=1)\n\n\n"
        "def build_plan(devices, params):\n"
        "    movable = devices[params.movable]\n"
        "    readable = devices[params.readable]\n"
        "    def _gen():\n"
        "        yield Msg('open_run', None)\n"
        "        for target in params.targets:\n"
        + (
            "            yield Msg('set', movable, numpy.float64(target))\n"
            if moves
            else "            numpy.float64(target)\n"
        )
        + "            yield Msg('trigger', readable)\n"
        "            yield Msg('read', readable)\n"
        "        yield Msg('close_run', None)\n"
        "    return _gen()\n"
    )


def _trajectory_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str = "trajectory_scan",
    *,
    writes: bool = True,
    moves: bool = True,
    extra_devices: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], FakeConnector]:
    """A worker namespace holding the moving plan and the real devices it drives."""
    monkeypatch.setattr(plan_loader, "_SHIPPED_PLANS_DIR", tmp_path / "no-shipped-dir")
    directory = tmp_path / "preview-plans"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.py").write_text(_trajectory_plan_source(name, writes=writes, moves=moves))
    monkeypatch.setenv(_PLAN_DIRS_ENV, str(directory))

    plans = dict(plan_loader.get_facility_plans().plans)
    assert name in plans, f"the sample plan did not load: {sorted(plans)}"

    connector = FakeConnector()
    devices = asyncio.run(
        qserver_startup.build_devices(env=_stock_devices_env(tmp_path), connector=connector)
    )
    devices.update(extra_devices or {})
    namespace: dict[str, Any] = dict(devices)
    namespace.update(qserver_startup.build_plan_functions(devices, plans))
    return namespace, connector


def _trajectory_kwargs(targets: tuple[float, ...] = (0.0, 0.5, 1.0)) -> dict[str, Any]:
    return {"movable": "corrector_01", "readable": "bpm_01", "targets": list(targets)}


def test_preview_lists_the_moves_a_plan_would_make_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace, _connector = _trajectory_namespace(tmp_path, monkeypatch)

    preview = qserver_startup.preview_plan_in_namespace(
        "trajectory_scan", _trajectory_kwargs(), namespace
    )

    assert preview["ok"] is True
    assert preview["plan"] == "trajectory_scan"
    # Only the moves, in plan order — the reads and the run boundaries the same
    # stream carries change nothing and are not reported.
    assert preview["moves"] == [
        {"channel": "corrector_01", "target": 0.0},
        {"channel": "corrector_01", "target": 0.5},
        {"channel": "corrector_01", "target": 1.0},
    ]
    assert preview["total_moves"] == 3
    assert preview["truncated"] is False


def test_preview_counts_every_move_past_the_cap_and_flags_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cap bounds the payload, never the count: the total stays exact."""
    namespace, _connector = _trajectory_namespace(tmp_path, monkeypatch)
    kwargs = _trajectory_kwargs(targets=(0.0, 1.0, 2.0, 3.0, 4.0))

    preview = qserver_startup.preview_plan_in_namespace("trajectory_scan", kwargs, namespace, cap=2)

    assert preview["ok"] is True
    assert [move["target"] for move in preview["moves"]] == [0.0, 1.0]
    assert preview["total_moves"] == 5
    assert preview["truncated"] is True
    assert preview["move_cap"] == 2
    # The shipped cap the bridge route and the approval prompt are bounded by.
    # Deliberately small: the approval prompt names only a few moves from each
    # end, and the end-to-end proof of this same contract has to walk a plan of
    # just over this many moves, so the number is what that walk costs.
    assert qserver_startup.PREVIEW_MOVE_CAP == 200


def test_preview_lists_every_write_per_channel_with_value_and_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writes list names the channel address each device states it writes.

    The plan also triggers ``bpm_01``, a readable with no ``trigger``: the
    RunEngine refuses that message itself, so it writes nothing.
    """
    namespace, _connector = _trajectory_namespace(tmp_path, monkeypatch)

    preview = qserver_startup.preview_plan_in_namespace(
        "trajectory_scan", _trajectory_kwargs(), namespace
    )

    assert preview["ok"] is True
    assert preview["writes"] == [
        {
            "channel": _CORRECTOR_ENTRY["setpoint"],
            "device": "corrector_01",
            "value": None,
            "count": 3,
        }
    ]
    assert preview["total_writes"] == 3
    assert preview["stop_writes"] == []


def test_preview_of_a_writing_plan_never_takes_the_run_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock is the RunEngine's preprocessor; the preview walks the plan function alone."""
    from osprey_connectors import run_lock

    def no_lock(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a preview took the run lock")

    monkeypatch.setattr(run_lock, "lock", no_lock)
    namespace, _connector = _trajectory_namespace(tmp_path, monkeypatch)

    preview = qserver_startup.preview_plan_in_namespace(
        "trajectory_scan", _trajectory_kwargs(), namespace
    )

    assert preview["ok"] is True, preview
    assert preview["total_writes"] == 3


class _StageWithCommand:
    """A plan device whose ``set`` writes its setpoint and then a go command."""

    name = "stage_01"

    def set(self, value: Any) -> None:  # noqa: ARG002 - the bluesky verb signature
        raise AssertionError("a preview never drives a device")

    def set_writes(self, value: Any) -> tuple[Any, ...]:
        from osprey.services.bluesky_bridge.plan_writes import ChannelWrite

        return (ChannelWrite("ES:STAGE:SP", value), ChannelWrite("ES:STAGE:GO", 1))


def test_preview_counts_a_device_command_write_beside_its_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace, _connector = _trajectory_namespace(
        tmp_path, monkeypatch, extra_devices={"stage_01": _StageWithCommand()}
    )
    kwargs = _trajectory_kwargs()
    kwargs["movable"] = "stage_01"

    preview = qserver_startup.preview_plan_in_namespace("trajectory_scan", kwargs, namespace)

    assert preview["ok"] is True, preview.get("error")
    assert preview["moves"] == [
        {"channel": "stage_01", "target": 0.0},
        {"channel": "stage_01", "target": 0.5},
        {"channel": "stage_01", "target": 1.0},
    ]
    assert preview["writes"] == [
        {"channel": "ES:STAGE:SP", "device": "stage_01", "value": None, "count": 3},
        {"channel": "ES:STAGE:GO", "device": "stage_01", "value": 1, "count": 3},
    ]
    assert preview["total_writes"] == 2 * preview["total_moves"]


def test_a_positioners_launch_states_what_its_stop_may_write_apart_from_its_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.services.bluesky_bridge.devices import connector as connector_module
    from osprey_connectors.command import CommandAct

    stage = connector_module.ConnectorPositioner(
        FakeConnector(),
        "ES:STAGE:POS:SP",
        "ES:STAGE:POS:RB",
        started_by=CommandAct("ES:STAGE:MOVE", "ES:STAGE:STATUS", 0, 5.0),
        stopped_by="ES:STAGE:STOP",
        name="stage_01",
    )
    namespace, _connector = _trajectory_namespace(
        tmp_path, monkeypatch, extra_devices={"stage_01": stage}
    )
    kwargs = _trajectory_kwargs()
    kwargs["movable"] = "stage_01"

    preview = qserver_startup.preview_plan_in_namespace("trajectory_scan", kwargs, namespace)

    assert preview["ok"] is True, preview.get("error")
    assert preview["stop_writes"] == [
        {"channel": "ES:STAGE:STOP", "device": "stage_01", "value": connector_module.PRESS_VALUE}
    ]
    assert "ES:STAGE:STOP" not in {entry["channel"] for entry in preview["writes"]}
    assert preview["total_writes"] == 2 * preview["total_moves"]


def test_preview_of_a_launch_that_writes_nothing_states_zero_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace, _connector = _trajectory_namespace(tmp_path, monkeypatch, moves=False)

    preview = qserver_startup.preview_plan_in_namespace(
        "trajectory_scan", _trajectory_kwargs(), namespace
    )

    assert preview["ok"] is True
    assert preview["writes"] == []
    assert preview["total_writes"] == 0
    assert preview["total_moves"] == 0


def test_preview_refuses_a_launch_that_writes_under_writes_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace, connector = _trajectory_namespace(tmp_path, monkeypatch, writes=False)

    preview = qserver_startup.preview_plan_in_namespace(
        "trajectory_scan", _trajectory_kwargs(), namespace
    )

    assert preview["ok"] is False
    assert (
        "plan 'trajectory_scan' does not declare writes: true and this launch writes "
        f"{_CORRECTOR_ENTRY['setpoint']}"
    ) in preview["error"]
    assert preview["writes"] == []
    assert preview["total_writes"] is None
    assert connector.writes == []


class _SilentStage:
    """A plan device that can be set but states nothing about what that writes."""

    name = "stage_01"

    def set(self, value: Any) -> None:  # noqa: ARG002 - the bluesky verb signature
        raise AssertionError("a preview never drives a device")


def test_preview_refuses_a_device_that_does_not_state_its_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace, _connector = _trajectory_namespace(
        tmp_path, monkeypatch, extra_devices={"stage_01": _SilentStage()}
    )
    kwargs = _trajectory_kwargs()
    kwargs["movable"] = "stage_01"

    preview = qserver_startup.preview_plan_in_namespace("trajectory_scan", kwargs, namespace)

    assert preview["ok"] is False
    assert "device 'stage_01' does not state the channels its set writes" in preview["error"]
    assert preview["total_writes"] is None


def test_preview_payload_is_json_serializable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The response crosses a 0MQ hop, so nothing exotic may survive in it."""
    import json

    namespace, _connector = _trajectory_namespace(tmp_path, monkeypatch)

    preview = qserver_startup.preview_plan_in_namespace(
        "trajectory_scan", _trajectory_kwargs(), namespace
    )

    assert json.loads(json.dumps(preview)) == preview
    # The plan yielded numpy scalars; what comes back is plain Python.
    for move in preview["moves"]:
        assert type(move["target"]) is float
        assert type(move["channel"]) is str


def test_preview_reports_kwargs_the_params_schema_rejects_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace, _connector = _trajectory_namespace(tmp_path, monkeypatch)
    bad_kwargs = _trajectory_kwargs()
    bad_kwargs["targets"] = []  # the schema requires at least one

    preview = qserver_startup.preview_plan_in_namespace("trajectory_scan", bad_kwargs, namespace)

    assert preview["ok"] is False
    assert "targets" in preview["error"]
    # A failed preview describes no trajectory at all, so the total keeps one
    # meaning: the exact move count of a walk that completed.
    assert preview["moves"] == []
    assert preview["total_moves"] == 0
    assert preview["truncated"] is False


def test_preview_of_a_shipped_plan_that_locates_its_correctors_says_what_it_could_not_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``orm`` kicks each corrector about the setpoint it locates first.

    A walk reads no device, so the plan gets nothing back for that locate. The
    report names the message and the device, and carries the plan's own error
    behind them rather than as the whole answer.
    """
    monkeypatch.delenv(_PLAN_DIRS_ENV, raising=False)
    plans = dict(plan_loader.get_facility_plans().plans)
    connector = FakeConnector()
    devices = asyncio.run(
        qserver_startup.build_devices(env=_stock_devices_env(tmp_path), connector=connector)
    )
    namespace: dict[str, Any] = dict(devices)
    namespace.update(qserver_startup.build_plan_functions(devices, plans))

    preview = qserver_startup.preview_plan_in_namespace(
        "orm",
        {"correctors": ["corrector_01"], "readbacks": ["bpm_01"], "span": 0.5, "num": 3},
        namespace,
    )

    assert preview["ok"] is False
    assert preview["error"] == (
        "a pre-flight reads no device, so the plan's 'locate' of 'corrector_01' was "
        "answered with nothing; the walk then ended with TypeError: 'NoneType' object "
        "is not subscriptable"
    )
    assert preview["moves"] == []
    assert preview["total_writes"] is None
    assert connector.writes == []
    assert json.loads(json.dumps(preview)) == preview


def test_a_walk_keeps_a_plans_own_error_when_it_asked_no_device_anything() -> None:
    from bluesky.utils import Msg

    def plan():
        yield Msg("checkpoint")
        raise KeyError("unrelated")

    with pytest.raises(KeyError, match="unrelated"):
        qserver_startup.walk_launch(plan())


def test_a_walk_passes_a_plan_that_takes_nothing_for_an_answer() -> None:
    from bluesky.utils import Msg

    def plan():
        reading = yield Msg("read", None)
        assert reading is None
        yield Msg("checkpoint")

    moves, total, writes, total_writes, stops = qserver_startup.walk_launch(plan())

    assert (moves, total, writes, total_writes, stops) == ([], 0, [], 0, [])


def test_preview_reports_a_device_this_worker_never_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace, _connector = _trajectory_namespace(tmp_path, monkeypatch)
    kwargs = _trajectory_kwargs()
    kwargs["movable"] = "corrector_99"

    preview = qserver_startup.preview_plan_in_namespace("trajectory_scan", kwargs, namespace)

    assert preview["ok"] is False
    assert "corrector_99" in preview["error"]


def test_preview_of_an_unknown_plan_names_what_the_worker_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace, _connector = _trajectory_namespace(tmp_path, monkeypatch)

    preview = qserver_startup.preview_plan_in_namespace("no_such_scan", {}, namespace)

    assert preview["ok"] is False
    assert "no_such_scan" in preview["error"]
    assert "trajectory_scan" in preview["error"]


def test_preview_refuses_a_namespace_entry_that_is_not_a_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only plans are previewable — the entry point cannot call anything else.

    The worker namespace also holds this module's own module-level functions
    (upstream ``exec``s the startup script into it), so "callable and in the
    namespace" would be a far wider surface than a pre-flight needs.
    """
    namespace, _connector = _trajectory_namespace(tmp_path, monkeypatch)
    calls: list[str] = []
    namespace["not_a_plan"] = lambda: calls.append("called")

    preview = qserver_startup.preview_plan_in_namespace("not_a_plan", {}, namespace)

    assert preview["ok"] is False
    assert calls == []


def test_previewing_a_plan_never_reads_or_writes_a_single_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The safety property the whole pre-flight rests on.

    These are the real connector-mediated devices, so a walk that executed any
    part of the plan would show up as a connector read or write.
    """
    namespace, connector = _trajectory_namespace(tmp_path, monkeypatch)

    preview = qserver_startup.preview_plan_in_namespace(
        "trajectory_scan", _trajectory_kwargs(), namespace
    )

    assert preview["total_moves"] == 3
    assert connector.writes == []
    assert connector.reads == []


def test_preview_plan_reads_the_live_worker_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``preview_plan`` resolves against this module's globals.

    In production that dict IS the worker namespace: upstream ``exec``s the
    startup script into it and the ``__main__`` guard updates it with the
    devices and the plan functions, so the devices a preview resolves are the
    connected, mock-free ones the run itself would use.
    """
    namespace, connector = _trajectory_namespace(tmp_path, monkeypatch)
    for key, value in namespace.items():
        monkeypatch.setitem(qserver_startup.__dict__, key, value)

    preview = qserver_startup.preview_plan("trajectory_scan", _trajectory_kwargs())

    assert preview["ok"] is True
    assert preview["total_moves"] == 3
    assert connector.writes == []


def test_preview_plan_is_a_function_the_manager_executes_not_a_plan_it_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upstream classifies namespace callables by whether they are generators.

    A generator function is a plan — handed to the RunEngine, and refused
    outright by ``prepare_function``; a plain function is a callable
    ``function_execute`` invokes directly. The pre-flight has to be the second,
    and the namespace it is looked up in is the one ``exec``ing this module
    produces: module globals, updated with the devices and plans.
    """
    from bluesky_queueserver.manager.profile_ops import (
        existing_plans_and_devices_from_nspace,
        prepare_function,
    )

    plan_namespace, _connector = _trajectory_namespace(tmp_path, monkeypatch)
    namespace = dict(vars(qserver_startup))
    namespace.update(plan_namespace)

    assert not inspect.isgeneratorfunction(qserver_startup.preview_plan)
    prepared = prepare_function(
        func_info={"name": "preview_plan", "user_group": "primary"},
        nspace=namespace,
        user_group_permissions=None,
    )
    assert prepared["callable"] is qserver_startup.preview_plan

    # And it is never advertised as a plan the queue could be asked to run.
    existing_plans, _devices, _plans_ns, _devices_ns = existing_plans_and_devices_from_nspace(
        nspace=namespace
    )
    assert "trajectory_scan" in existing_plans
    assert "preview_plan" not in existing_plans


# ---------------------------------------------------------------------------
# A queued item states every parameter: the worker fills no default
# ---------------------------------------------------------------------------


class _Counted:
    """A default factory that answers a new channel name on every call."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> list[str]:
        self.calls += 1
        return [f"DEV_{self.calls}"]


def _counted_spec(where: str, factory: _Counted, seen: list[Any]) -> PlanSpec[Any]:
    """A catalog plan whose one factory default sits at the top level or nested."""

    class _Axis(BaseModel):
        setpoint: MovableChannel
        monitors: ReadableChannels = (
            Field(default_factory=factory) if where == "nested" else Field(default_factory=list)
        )

    class _Params(BaseModel):
        correctors: MovableChannels = (
            Field(default_factory=factory) if where == "top" else Field(default_factory=list)
        )
        axes: list[_Axis] = Field(default_factory=list)

    def _plan(_devices: Any, params: Any) -> Generator[Any, Any, Any]:
        seen.append(params)
        yield from ()

    return PlanSpec(
        name="counted_scan", plan=_plan, schema=_Params, roles=tuple(channel_roles(_Params))
    )


@pytest.mark.parametrize("where", ["top", "nested"])
def test_a_queued_factory_default_is_not_made_again_at_run_time(where: str) -> None:
    factory = _Counted()
    seen: list[Any] = []
    spec = _counted_spec(where, factory, seen)
    resolved = resolve_plan_args(spec.schema, {"axes": [{"setpoint": "COR1"}]})
    assert factory.calls == 1
    devices = {"COR1": object(), "DEV_1": object(), "DEV_2": object()}

    plan_function = qserver_startup.build_plan_functions(devices, {spec.name: spec})[spec.name]
    with pytest.raises(StopIteration):
        next(plan_function(**resolved))

    assert factory.calls == 1
    (params,) = seen
    queued = params.correctors if where == "top" else params.axes[0].monitors
    assert queued == ["DEV_1"]


def test_preview_of_a_resolved_set_calls_no_factory() -> None:
    factory = _Counted()
    spec = _counted_spec("top", factory, [])
    resolved = resolve_plan_args(spec.schema, {})
    plan_function = qserver_startup.build_plan_functions({"DEV_1": object()}, {spec.name: spec})[
        spec.name
    ]

    preview = qserver_startup.preview_plan_in_namespace(
        spec.name, resolved, {spec.name: plan_function}
    )

    assert preview["ok"] is True, preview
    assert factory.calls == 1


# ---------------------------------------------------------------------------
# A command the plan triggers: an abort ends it before its write
# ---------------------------------------------------------------------------

_ACT_TIMEOUT_S = 5.0
"""The act bound the device file states for the triggered command."""

_TRIGGERABLE_ENTRY = {
    "name": "mca_01",
    "command": "ES1:MCA01:ACQ",
    "status": "ES1:MCA01:ACQ_STATUS",
    "idle": 0,
    "timeout_s": _ACT_TIMEOUT_S,
}


class _TriggerConnector(SharedFakeConnector):
    """The shared fake, answering the pre-flight's probe for every address."""

    async def validate_channel(self, address: str) -> bool:  # noqa: ARG002 - the probe signature
        return True


def _triggering_plan_source(name: str) -> str:
    """A catalog plan that triggers one declared command and waits for its act."""
    return (
        "from bluesky.utils import Msg\n"
        "from pydantic import BaseModel\n\n"
        "from osprey.services.bluesky_bridge.plan_fields import TriggeredChannel\n\n\n"
        "PLAN_METADATA = {\n"
        f'    "name": {name!r},\n'
        '    "description": "A sample catalog plan that triggers one command.",\n'
        '    "writes": True,\n'
        "}\n\n\n"
        "class PARAMS(BaseModel):\n"
        "    detector: TriggeredChannel\n\n\n"
        "def build_plan(devices, params):\n"
        "    detector = devices[params.detector]\n"
        "    def _gen():\n"
        "        yield Msg('open_run', None)\n"
        "        yield Msg('checkpoint', None)\n"
        "        yield Msg('trigger', detector, group='shot')\n"
        "        yield Msg('wait', None, group='shot')\n"
        "        yield Msg('close_run', None)\n"
        "    return _gen()\n"
    )


def test_an_abort_cancels_an_unfinished_trigger_and_nothing_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OSPREY aborts a run by pausing it and aborting the paused run. A trigger
    still reading its status when the pause lands is cancelled there, and the
    command is never written."""
    import threading

    from bluesky import RunEngine
    from bluesky.utils import RunEngineInterrupted

    connector = _TriggerConnector(readbacks={_TRIGGERABLE_ENTRY["status"]: 0})
    connector.responses[_TRIGGERABLE_ENTRY["command"]] = (_TRIGGERABLE_ENTRY["status"], [1, 0])
    connector.hold_reads.add(_TRIGGERABLE_ENTRY["status"])
    plans = _catalog(tmp_path, monkeypatch, "shot", source=_triggering_plan_source)
    devices = asyncio.run(
        qserver_startup.build_devices(
            env=_devices_env(tmp_path, {"triggerables": [_TRIGGERABLE_ENTRY]}),
            connector=connector,
        )
    )
    plan_function = qserver_startup.build_plan_functions(devices, plans)["shot"]
    run_engine = RunEngine(context_managers=[])
    ended: list[BaseException] = []

    def _run() -> None:
        try:
            run_engine(plan_function(detector="mca_01"))
        except BaseException as exc:
            ended.append(exc)

    run = threading.Thread(target=_run)

    run.start()
    assert connector.read_held.wait(timeout=2 * _ACT_TIMEOUT_S), "the trigger never read"
    run_engine.request_pause(defer=False)
    run.join(timeout=2 * _ACT_TIMEOUT_S)
    assert not run.is_alive()
    assert [type(exc) for exc in ended] == [RunEngineInterrupted]
    assert run_engine.state == "paused"
    assert connector.held_read_cancelled.wait(timeout=2 * _ACT_TIMEOUT_S), (
        "the pause left the trigger running"
    )
    run_engine.abort()

    assert run_engine.state == "idle"
    assert connector.write_calls == []


class _CountsItsCancels(_StatesATriggerWrite):
    """A device a plan triggers, counting how often its trigger is cancelled."""

    def __init__(self) -> None:
        self.cancels = 0

    def cancel_trigger(self) -> None:
        self.cancels += 1


def test_the_catalog_wrapper_cancels_on_every_end_but_the_plans_own_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans = _catalog(tmp_path, monkeypatch, "shot", source=_triggering_plan_source)
    detector = _CountsItsCancels()
    plan_function = qserver_startup.build_plan_functions({"mca_01": detector}, plans)["shot"]

    # The plan's own return cancels nothing.
    assert [message.command for message in plan_function(detector="mca_01")] == [
        "open_run",
        "checkpoint",
        "trigger",
        "wait",
        "close_run",
    ]
    assert detector.cancels == 0

    # An exception thrown into the run, and a run closed early, each cancel once.
    run = plan_function(detector="mca_01")
    next(run)
    with pytest.raises(RuntimeError):
        run.throw(RuntimeError("aborted"))
    assert detector.cancels == 1

    run = plan_function(detector="mca_01")
    next(run)
    run.close()
    assert detector.cancels == 2


# ---------------------------------------------------------------------------
# describe_devices: what each plan device is and records, reading nothing
# ---------------------------------------------------------------------------


class _RefusingConnector:
    """A connector every read and write of which fails the test."""

    async def read_channel(self, address: str) -> Any:
        raise AssertionError(f"describe_devices read {address}")

    async def write_channel_checked(self, address: str, value: Any, **_: Any) -> Any:
        raise AssertionError(f"describe_devices wrote {value!r} to {address}")


def _described_namespace() -> dict[str, Any]:
    from osprey.services.bluesky_bridge.devices.connector import (
        ConnectorDetector,
        ConnectorPositioner,
        ConnectorTriggerable,
    )
    from osprey.services.bluesky_bridge.devices.specs import ReadableSpec
    from osprey_connectors.command import CommandAct

    connector = _RefusingConnector()
    results = (
        ReadableSpec("DET:COUNTS", "DET:COUNTS", unit="counts"),
        ReadableSpec("DET:STATE", "DET:STATE", value_type="enum", options=("OK", "LOW")),
        ReadableSpec("DET:SPECTRUM", "DET:SPECTRUM", shape=(4,), value_type="waveform"),
    )
    return {
        "RE": object(),
        "sp1": ConnectorSettable(connector, "SP1:SP", "SP1:RB", name="sp1", unit="mm"),
        "stage": ConnectorPositioner(
            connector,
            "STAGE:SP",
            "STAGE:RB",
            name="stage",
            started_by=CommandAct("STAGE:GO", "STAGE:STATUS", 0, 5.0),
        ),
        "rb1": ConnectorReadable(connector, "RB1", name="rb1"),
        "shutter": ConnectorTriggerable(
            connector, "SHUT:CMD", "SHUT:STATUS", 0, 5.0, name="shutter"
        ),
        "det": ConnectorDetector(
            connector, "DET:ACQ", "DET:STATUS", 0, 5.0, results=results, name="det"
        ),
    }


def test_describe_devices_states_each_kind_and_its_keys_and_reads_nothing() -> None:
    """Each device's kind is its class's, and what it records is its own
    ``describe()``, in recorded order; the refusing connector proves nothing
    is read or written."""
    namespace = _described_namespace()
    names = ["sp1", "stage", "rb1", "shutter", "det"]

    described = qserver_startup.describe_devices_in_namespace(names, namespace)

    assert {name: entry["kind"] for name, entry in described.items()} == {
        "sp1": "settable",
        "stage": "settable",
        "rb1": "readable",
        "shutter": "triggerable",
        "det": "detector",
    }
    for name in names:
        device = namespace[name]
        assert list(described[name]["data_keys"]) == list(device.data_keys())
        assert described[name]["data_keys"] == asyncio.run(device.describe())
    assert described["det"]["data_keys"]["DET:STATE"]["choices"] == ["OK", "LOW"]
    assert json.loads(json.dumps(described)) == described


def test_describe_devices_leaves_out_a_name_it_does_not_hold() -> None:
    namespace = _described_namespace()

    described = qserver_startup.describe_devices_in_namespace(
        ["det", "nowhere", "RE", 3, "det"], namespace
    )

    assert list(described) == ["det"]
    assert qserver_startup.describe_devices_in_namespace("det", namespace) == {}


def test_every_connector_device_class_has_a_kind() -> None:
    """The kind table names every plan-device class the worker builds."""
    from osprey.services.bluesky_bridge.devices import connector
    from osprey.services.bluesky_bridge.plan_fields import DEVICE_KINDS

    built = {
        name
        for name, value in vars(connector).items()
        if inspect.isclass(value)
        and value.__module__ == connector.__name__
        and callable(getattr(value, "data_keys", None))
    }

    assert built == set(DEVICE_KINDS)
