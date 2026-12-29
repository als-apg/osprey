"""The public spellings of what callers used to read through private names.

Each name here is reached by its public import path and read for the value it
answers in each case a caller meets; the properties are read-only. The last
test holds the conftest and its guards to public names only.
"""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors import control_context, types
from osprey_connectors.control_system import (
    LimitsValidator,
    clear_long_lived_session_mark,
    mark_long_lived_session,
)
from osprey_connectors.factory import ConnectorFactory
from osprey_connectors.logger import QUIET_THIRD_PARTY_LOGGERS, configure_logging
from osprey_connectors.posture_store import STATE_DIR_NAME
from osprey_connectors.simulation.channel_faults import CHANNEL_FAULTS, STUCK
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.view import SCHEMAS
from osprey_connectors_tests._fake_connector import FakeConnector
from osprey_connectors_tests._harness import isolated_connector_registries
from osprey_connectors_tests._paths import REPO_ROOT

TYPE_MODE_KEY = "control_system.connector.epics.limits_checking.mode"
DEPLOYMENT_MODE_KEY = "control_system.limits_checking.mode"


def _section(*, deployment_enabled: bool) -> dict[str, Any]:
    """An EPICS deployment whose own limits block is on and whose deployment-wide one may not be."""
    return {
        "type": types.EPICS,
        "limits_checking": {"enabled": deployment_enabled, "mode": "optional"},
        "connector": {
            types.EPICS: {"limits_checking": {"enabled": True, "mode": "optional"}},
        },
    }


@pytest.fixture
def deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Serve a config holding *section* and build ``epics`` as the in-memory fake.

    Yields a function that writes the config and returns its section.
    """

    def serve(section: dict[str, Any]) -> dict[str, Any]:
        path = tmp_path / "config.yml"
        path.write_text(yaml.safe_dump({"control_system": section}), encoding="utf-8")
        monkeypatch.setenv("OSPREY_CONFIG", str(path))
        return section

    with isolated_connector_registries():
        ConnectorFactory.register_control_system(types.EPICS, FakeConnector)
        yield serve


# -- ControlSystemConnector.control_target ----------------------------------


@pytest.mark.parametrize("target", [types.TARGET_VA, None])
def test_control_target_is_the_target_the_factory_was_given(target: str | None) -> None:
    with isolated_connector_registries():
        ConnectorFactory.register_control_system(types.EPICS, FakeConnector)
        connector, _ = ConnectorFactory.build_control_system_connector(
            {"type": types.EPICS}, control_target=target
        )

    assert connector.control_target == target


def test_control_target_is_none_off_the_factory() -> None:
    assert FakeConnector().control_target is None


def test_control_target_is_read_only() -> None:
    with pytest.raises(AttributeError):
        FakeConnector().control_target = types.TARGET_LIVE  # type: ignore[misc]


# -- ControlSystemConnector.limits_validator --------------------------------


async def test_limits_validator_is_the_one_connect_installed(deployment) -> None:
    section = deployment(_section(deployment_enabled=False))
    connector, type_config = ConnectorFactory.build_control_system_connector(section)
    assert connector.limits_validator is None

    await connector.connect(type_config)

    assert isinstance(connector.limits_validator, LimitsValidator)
    assert connector.limits_validator.policy["mode_key"] == TYPE_MODE_KEY


async def test_limits_validator_is_none_when_limits_checking_is_off(deployment) -> None:
    section = _section(deployment_enabled=False)
    section["connector"][types.EPICS]["limits_checking"]["enabled"] = False
    deployment(section)
    connector, type_config = ConnectorFactory.build_control_system_connector(section)

    await connector.connect(type_config)

    assert connector.limits_validator is None


def test_limits_validator_is_read_only() -> None:
    with pytest.raises(AttributeError):
        FakeConnector().limits_validator = None  # type: ignore[misc]


# -- build_control_system_connector(per_type_limits=False) ---------------------


async def test_no_per_type_limits_reads_the_deployment_wide_limits(deployment) -> None:
    section = deployment(_section(deployment_enabled=True))
    stamped, stamped_config = ConnectorFactory.build_control_system_connector(
        section, control_target=types.TARGET_VA
    )
    unstamped, unstamped_config = ConnectorFactory.build_control_system_connector(
        section, control_target=types.TARGET_VA, per_type_limits=False
    )

    await stamped.connect(stamped_config)
    await unstamped.connect(unstamped_config)

    assert stamped.limits_validator is not None
    assert stamped.limits_validator.policy["mode_key"] == TYPE_MODE_KEY
    assert unstamped.limits_validator is not None
    assert unstamped.limits_validator.policy["mode_key"] == DEPLOYMENT_MODE_KEY
    # Only the type posture moves: the other stamps and the type config do not.
    assert unstamped.control_target == stamped.control_target == types.TARGET_VA
    assert unstamped.transport == stamped.transport == types.connector_transport(section)
    assert unstamped_config == stamped_config


async def test_no_per_type_limits_takes_a_deployment_wide_off(deployment) -> None:
    section = deployment(_section(deployment_enabled=False))

    connector = await ConnectorFactory.create_control_system_connector(
        section, per_type_limits=False
    )

    assert connector.limits_validator is None


async def test_the_per_type_limits_is_the_default(deployment) -> None:
    section = deployment(_section(deployment_enabled=False))

    connector = await ConnectorFactory.create_control_system_connector(section)

    assert connector.limits_validator is not None
    assert connector.limits_validator.policy["mode_key"] == TYPE_MODE_KEY


# -- LimitsValidator.database_version ---------------------------------------


@pytest.mark.parametrize(
    ("raw_db", "version"),
    [({"_version": "2.1", "A:B": {"writable": True}}, "2.1"), ({"A:B": {}}, None), (None, None)],
    ids=["stated", "unstated", "no-database"],
)
def test_database_version_is_the_databases_own(raw_db: Any, version: str | None) -> None:
    assert LimitsValidator({}, {}, raw_db).database_version == version


def test_database_version_is_read_only() -> None:
    with pytest.raises(AttributeError):
        LimitsValidator({}, {}).database_version = "3"  # type: ignore[misc]


# -- Composite.faulted ------------------------------------------------------

SETPOINT = "T:SP"
READING = "T:RD"


def _faultable_view(path: Path) -> Path:
    """A texture-served view whose ``faulty`` scenario faults its reading and its setpoint."""
    documents = {
        "simulated_models.json": {"models": ["texture"]},
        "addresses.json": {"channels": [READING, SETPOINT], "status": []},
        "variables.json": {
            "code": "T",
            "models": [
                {
                    "name": "texture",
                    "engine": "texture",
                    "simulated": True,
                    "settings": {},
                    "deck": None,
                    "wiring": [],
                }
            ],
            "channels": [
                {
                    "address": SETPOINT,
                    "owner": "texture",
                    "role": "setpoint",
                    "value_type": "float",
                    "writable": True,
                },
                {
                    "address": READING,
                    "owner": "texture",
                    "role": "none",
                    "value_type": "float",
                    "writable": False,
                },
            ],
        },
        "behaviours.json": {"behaviours": {SETPOINT: {"start": 5.0}, READING: {"start": 1.0}}},
        "scenarios.json": {
            "scenarios": [
                {"name": "nominal"},
                {
                    "name": "faulty",
                    "channel_faults": {READING: "frozen", SETPOINT: STUCK},
                },
            ]
        },
    }
    view = path / "simulator"
    view.mkdir(parents=True)
    for name, document in documents.items():
        (view / name).write_text(
            json.dumps({"schema": SCHEMAS[name], **document}), encoding="utf-8"
        )
    return view


def test_faulted_holds_the_active_channel_faults(tmp_path: Path) -> None:
    composite = Composite(_faultable_view(tmp_path), state_dir=tmp_path / "state", model_log=False)
    composite.get(READING)
    assert dict(composite.faulted) == {}

    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "active_scenarios").write_text("faulty\n", encoding="utf-8")
    composite.get(READING)

    # The setpoint's stuck holds its writes and serves no faulted read, so it
    # is not among them: what is here is what the composite serves faulted.
    assert dict(composite.faulted) == {READING: CHANNEL_FAULTS["frozen"]}


def test_faulted_cannot_be_changed_through(tmp_path: Path) -> None:
    composite = Composite(_faultable_view(tmp_path), state_dir=tmp_path / "state", model_log=False)

    with pytest.raises(TypeError):
        composite.faulted[READING] = CHANNEL_FAULTS["frozen"]  # type: ignore[index]
    with pytest.raises(AttributeError):
        composite.faulted = {}  # type: ignore[misc]


# -- the module-level names -------------------------------------------------


async def test_clear_long_lived_session_mark_restores_the_script_wording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OSPREY_EXECUTION_MODE", "readonly")
    connector = FakeConnector()

    async def names_the_script() -> bool:
        result = await connector.write_channel("A:SP", 1.0)
        assert result.error_message is not None
        return "execution_mode='readwrite'" in result.error_message

    assert await names_the_script()
    mark_long_lived_session()
    assert not await names_the_script()

    clear_long_lived_session_mark()

    assert await names_the_script()


def test_reset_second_real_block_warnings_says_it_again(caplog: pytest.LogCaptureFixture) -> None:
    section = {
        "type": types.EPICS,
        "connector": {types.EPICS: {}, types.TANGO: {}},
    }

    def warned() -> bool:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="osprey_connectors.types"):
            types.resolve_target(section, types.TARGET_LIVE)
        return any("no control target reaches" in r.getMessage() for r in caplog.records)

    assert warned()
    assert not warned()
    types.reset_second_real_block_warnings()
    assert warned()


def test_quiet_third_party_loggers_are_the_ones_configure_logging_raises() -> None:
    saved = {name: logging.getLogger(name).level for name in QUIET_THIRD_PARTY_LOGGERS}
    try:
        for name in QUIET_THIRD_PARTY_LOGGERS:
            logging.getLogger(name).setLevel(logging.DEBUG)
        configure_logging()
        assert {logging.getLogger(name).level for name in QUIET_THIRD_PARTY_LOGGERS} == {
            logging.WARNING
        }
    finally:
        for name, level in saved.items():
            logging.getLogger(name).setLevel(level)


def test_record_path_under_names_the_record_this_process_reads(
    control_context_root: Path,
) -> None:
    path = control_context.record_path_under(control_context_root)

    assert path == control_context.record_path()
    assert path.parent.parent == control_context_root / STATE_DIR_NAME


# -- the conftest reaches the package through public names only --------------

_CONFTEST_FILES = (
    REPO_ROOT / "packages/osprey-connectors/tests/conftest.py",
    REPO_ROOT / "packages/osprey-connectors/tests/osprey_connectors_tests/_harness/_guards.py",
)


def _private_connector_names(source: str) -> list[str]:
    """Every dotted ``osprey_connectors`` name *source* reaches that has a private part."""
    tree = ast.parse(source)
    reached: set[str] = set()
    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module:
            if node.module.split(".")[0] != "osprey_connectors":
                continue
            for alias in node.names:
                dotted = f"{node.module}.{alias.name}"
                reached.add(dotted)
                bound[alias.asname or alias.name] = dotted
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "osprey_connectors":
                    reached.add(alias.name)
                    bound[alias.asname or "osprey_connectors"] = (
                        alias.name if alias.asname else "osprey_connectors"
                    )
    for node in ast.walk(tree):
        chain: list[str] = []
        value: ast.expr = node if isinstance(node, ast.Attribute) else ast.Constant(None)
        while isinstance(value, ast.Attribute):
            chain.append(value.attr)
            value = value.value
        if isinstance(value, ast.Name) and value.id in bound:
            reached.add(".".join([bound[value.id], *reversed(chain)]))
    return sorted(name for name in reached if any(part.startswith("_") for part in name.split(".")))


@pytest.mark.parametrize("path", _CONFTEST_FILES, ids=lambda path: path.name)
def test_the_conftest_reaches_no_private_connector_name(path: Path) -> None:
    assert _private_connector_names(path.read_text(encoding="utf-8")) == []


def test_the_scan_finds_a_private_name() -> None:
    source = (
        "from osprey_connectors.logger import _QUIET\n"
        "from osprey_connectors import types as t\n"
        "t._MEMO.clear()\n"
    )
    assert _private_connector_names(source) == [
        "osprey_connectors.logger._QUIET",
        "osprey_connectors.types._MEMO",
        "osprey_connectors.types._MEMO.clear",
    ]
