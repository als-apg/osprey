"""Tests for the MCP Server Registry.

Covers: initialization, singleton access, connector caching, invalidation,
config validation warnings, the one config the server refuses to start on,
shutdown, channel_finder_config, and dot-path access.
"""

import asyncio
import inspect
import logging
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from osprey.mcp_server.control_system.server_context import (
    ControlSystemContext,
    MCPServerConfig,
    get_server_context,
    initialize_server_context,
    reset_server_context,
)
from osprey_connectors.errors import (
    ChannelUnreachableError,
    ConfigurationError,
    ConnectorUnavailableError,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


#: A deployment whose only connector is the in-process virtual accelerator.
_VA_IN_PROCESS = {
    "control_system": {
        "type": "virtual_accelerator",
        "connector": {"virtual_accelerator": {"serving": "in_process"}},
    }
}


def _write_config(tmp_path, config_dict):
    """Write a config.yml to tmp_path and return the path."""
    config_file = tmp_path / "config.yml"
    config_file.write_text(yaml.dump(config_dict))
    return config_file


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def test_initialize_loads_config(tmp_path, monkeypatch):
    """Registry reads config.yml and exposes sections."""
    monkeypatch.chdir(tmp_path)
    _write_config(
        tmp_path,
        {
            "control_system": {
                "type": "virtual_accelerator",
                "connector": {"virtual_accelerator": {"serving": "in_process"}},
                "writes_enabled": True,
            },
            "archiver": {"type": "mock_archiver"},
            "channel_finder": {"db_path": "/data/channels.db"},
        },
    )

    registry = initialize_server_context()

    assert registry.config.control_system["type"] == "virtual_accelerator"
    assert registry.config.archiver["type"] == "mock_archiver"
    assert registry.config.channel_finder["db_path"] == "/data/channels.db"


def test_initialize_missing_config(tmp_path, monkeypatch):
    """Registry initializes with empty config when config.yml is missing."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OSPREY_CONFIG", raising=False)

    registry = initialize_server_context()

    assert registry.config.raw == {}
    assert registry.config.control_system == {}


def test_initialize_idempotent(tmp_path, monkeypatch):
    """Calling initialize() multiple times is a no-op after the first."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, _VA_IN_PROCESS)

    registry = ControlSystemContext()
    registry.initialize()
    registry.initialize()  # Second call should be a no-op

    assert registry.config.control_system["type"] == "virtual_accelerator"


def test_config_not_initialized_raises():
    """Accessing config before initialization raises RuntimeError."""
    registry = ControlSystemContext()
    with pytest.raises(RuntimeError, match="not initialized"):
        _ = registry.config


# ---------------------------------------------------------------------------
# Singleton access
# ---------------------------------------------------------------------------


def test_singleton_access(tmp_path, monkeypatch):
    """get_server_context() returns the same instance."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, _VA_IN_PROCESS)

    initialize_server_context()
    r1 = get_server_context()
    r2 = get_server_context()

    assert r1 is r2


def test_get_before_initialize_raises():
    """get_server_context() raises before initialize_server_context()."""
    with pytest.raises(RuntimeError, match="not initialized"):
        get_server_context()


def test_reset_clears_singleton(tmp_path, monkeypatch):
    """reset_server_context() clears the singleton so get raises again."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, _VA_IN_PROCESS)

    initialize_server_context()
    reset_server_context()

    with pytest.raises(RuntimeError, match="not initialized"):
        get_server_context()


# ---------------------------------------------------------------------------
# Connector caching
# ---------------------------------------------------------------------------


async def test_connector_caching(tmp_path, monkeypatch):
    """Two calls to registry.control_system() return the same instance."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, _VA_IN_PROCESS)
    registry = initialize_server_context()

    mock_connector = AsyncMock()
    with patch(
        "osprey_connectors.factory.ConnectorFactory.create_control_system_connector",
        new_callable=AsyncMock,
        return_value=mock_connector,
    ):
        c1 = await registry.control_system()
        c2 = await registry.control_system()

    assert c1 is c2
    # Factory should only be called once (cached after first call)
    assert c1.connector is mock_connector


async def test_archiver_connector_caching(tmp_path, monkeypatch):
    """Two calls to registry.archiver() return the same instance."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {"archiver": {"type": "mock_archiver"}})
    registry = initialize_server_context()

    mock_connector = AsyncMock()
    with patch(
        "osprey_connectors.factory.ConnectorFactory.create_archiver_connector",
        new_callable=AsyncMock,
        return_value=mock_connector,
    ):
        a1 = await registry.archiver()
        a2 = await registry.archiver()

    assert a1 is a2


# ---------------------------------------------------------------------------
# Connector invalidation
# ---------------------------------------------------------------------------


async def test_connector_invalidation(tmp_path, monkeypatch):
    """After invalidate_connector(), next call creates a fresh instance."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, _VA_IN_PROCESS)
    registry = initialize_server_context()

    mock_c1 = AsyncMock()
    mock_c2 = AsyncMock()

    with patch(
        "osprey_connectors.factory.ConnectorFactory.create_control_system_connector",
        new_callable=AsyncMock,
        side_effect=[mock_c1, mock_c2],
    ):
        c1 = await registry.control_system()
        first = c1.connector
        await registry.invalidate_connector("control_system")
        c2 = await registry.control_system()

    # One handle, bound to the key; the connector it reaches is rebuilt.
    assert c1 is c2
    assert first is mock_c1
    assert c2.connector is mock_c2
    mock_c1.disconnect.assert_called_once()


def _in_process_registry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_config(
        tmp_path,
        {
            "control_system": {
                "type": "virtual_accelerator",
                "connector": {"virtual_accelerator": {"serving": "in_process"}},
            }
        },
    )
    return initialize_server_context()


async def test_an_in_process_connector_is_dropped_once_per_instance(tmp_path, monkeypatch):
    """A batch that finds its connector unavailable drops it once and every failure says so."""
    registry = _in_process_registry(tmp_path, monkeypatch)
    mock_c1 = AsyncMock()
    mock_c1.read_channel.side_effect = ConnectorUnavailableError("the transport is gone")
    mock_c2 = AsyncMock()

    with patch(
        "osprey_connectors.factory.ConnectorFactory.create_control_system_connector",
        new_callable=AsyncMock,
        side_effect=[mock_c1, mock_c2],
    ):
        connector = await registry.control_system()
        failures = await asyncio.gather(
            *(connector.read_channel(f"SR:CH{n}") for n in range(20)), return_exceptions=True
        )
        await connector.read_channel("SR:CH0")

    assert all(isinstance(failure, ConnectorUnavailableError) for failure in failures)
    assert {failure.recovery[0]["action"] for failure in failures} == {"connector_dropped"}
    mock_c1.disconnect.assert_awaited_once()
    assert connector.connector is mock_c2
    mock_c2.read_channel.assert_awaited_once_with("SR:CH0")


async def test_a_bare_connection_error_is_the_connectors_own_loss(tmp_path, monkeypatch):
    registry = _in_process_registry(tmp_path, monkeypatch)
    mock_c1 = AsyncMock()
    lost = ConnectionError("socket closed")
    mock_c1.read_channel.side_effect = lost

    with patch(
        "osprey_connectors.factory.ConnectorFactory.create_control_system_connector",
        new_callable=AsyncMock,
        return_value=mock_c1,
    ):
        connector = await registry.control_system()
        with pytest.raises(ConnectorUnavailableError, match="socket closed") as raised:
            await connector.read_channel("SR:CH")

    assert raised.value.__cause__ is lost
    assert [record["action"] for record in raised.value.recovery] == ["connector_dropped"]
    mock_c1.disconnect.assert_awaited_once()


async def test_one_unreachable_channel_keeps_the_in_process_connector(tmp_path, monkeypatch):
    registry = _in_process_registry(tmp_path, monkeypatch)
    mock_c1 = AsyncMock()
    mock_c1.read_channel.side_effect = ChannelUnreachableError("SR:DEAD")

    with patch(
        "osprey_connectors.factory.ConnectorFactory.create_control_system_connector",
        new_callable=AsyncMock,
        return_value=mock_c1,
    ):
        connector = await registry.control_system()
        with pytest.raises(ChannelUnreachableError):
            await connector.read_channel("SR:DEAD")

    mock_c1.disconnect.assert_not_awaited()
    assert connector.connector is mock_c1


async def test_a_handle_with_no_connector_serving_offers_only_the_contracts_calls(
    tmp_path, monkeypatch
):
    """With nothing serving, the handle offers the contract's calls and no other name."""
    registry = _in_process_registry(tmp_path, monkeypatch)
    mock_c1 = AsyncMock()
    mock_c1.target = "va"

    with patch(
        "osprey_connectors.factory.ConnectorFactory.create_control_system_connector",
        new_callable=AsyncMock,
        return_value=mock_c1,
    ):
        connector = await registry.control_system()
        await registry.invalidate_connector("control_system")

    assert connector.connector is None
    assert not hasattr(connector, "target")
    assert not hasattr(connector, "no_such_call")
    assert inspect.iscoroutinefunction(connector.read_channel)


@pytest.mark.parametrize(
    "name",
    [
        # Invalidating a non-existent connector is a no-op. Should not raise.
        pytest.param("nonexistent", id="unknown-connector"),
        # Invalidating a connector that was never created is a no-op. Should not
        # raise (no instance to disconnect).
        pytest.param("control_system", id="unconnected"),
    ],
)
async def test_invalidating_a_connector_that_is_not_live_is_a_no_op(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, _VA_IN_PROCESS)
    registry = initialize_server_context()

    await registry.invalidate_connector(name)


# ---------------------------------------------------------------------------
# Config validation warnings
# ---------------------------------------------------------------------------


def test_config_validation_warnings_unknown_type(tmp_path, monkeypatch, caplog):
    """Unknown connector types emit warnings."""
    monkeypatch.chdir(tmp_path)
    _write_config(
        tmp_path,
        {
            "control_system": {"type": "unknown_system"},
            "archiver": {"type": "unknown_archiver"},
        },
    )

    with caplog.at_level(logging.WARNING, logger="osprey.mcp_server.control_system.server_context"):
        initialize_server_context()

    assert "Unknown control_system.type: unknown_system" in caplog.text
    assert "Unknown archiver.type: unknown_archiver" in caplog.text


#: A connector an application registry registers under a short name.
_REGISTERED_NAME = "site_controls"
_REGISTERED_CLASS = "osprey_connectors.control_system._va_in_process_connector.VAInProcessConnector"

_REGISTRY_MODULE = f"""
from osprey.registry import RegistryConfigProvider, extend_framework_registry
from osprey.registry.base import ConnectorRegistration


class SiteRegistry(RegistryConfigProvider):
    def get_registry_config(self):
        return extend_framework_registry(
            connectors=[
                ConnectorRegistration(
                    name="{_REGISTERED_NAME}",
                    connector_type="control_system",
                    module_path="{_REGISTERED_CLASS.rsplit(".", 1)[0]}",
                    class_name="{_REGISTERED_CLASS.rsplit(".", 1)[1]}",
                    description="A site control system",
                )
            ]
        )
"""


def test_a_connector_the_registry_names_is_known_to_the_server_and_its_child(
    tmp_path, monkeypatch, caplog
):
    """The controls server loads the application registry's connectors, and hands
    each one it registered beyond the built-ins to its connector-host child."""
    from osprey_connectors.factory import ConnectorFactory

    monkeypatch.setattr(
        ConnectorFactory,
        "_control_system_connectors",
        dict(ConnectorFactory._control_system_connectors),
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "registry.py").write_text(_REGISTRY_MODULE)
    _write_config(
        tmp_path,
        {
            "registry_path": "app/registry.py",
            "control_system": {"type": _REGISTERED_NAME, "connector": {_REGISTERED_NAME: {}}},
            "archiver": {"type": "mock_archiver"},
        },
    )

    with caplog.at_level(logging.WARNING, logger="osprey.mcp_server.control_system.server_context"):
        context = initialize_server_context()

    assert _REGISTERED_NAME in ConnectorFactory.list_control_systems()
    assert "Unknown control_system.type" not in caplog.text
    init = context.connector_hosts._init_kwargs("live", _REGISTERED_NAME)
    assert init["connectors"] == {_REGISTERED_NAME: _REGISTERED_CLASS}


def test_config_validation_warnings_missing_sections(tmp_path, monkeypatch, caplog):
    """Missing config sections emit warnings."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {})

    with caplog.at_level(logging.WARNING, logger="osprey.mcp_server.control_system.server_context"):
        initialize_server_context()

    assert "No control_system section" in caplog.text
    assert "No archiver section" in caplog.text


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------


async def test_shutdown_disconnects_all(tmp_path, monkeypatch):
    """shutdown() disconnects all cached connectors."""
    monkeypatch.chdir(tmp_path)
    _write_config(
        tmp_path,
        {
            "control_system": {
                "type": "virtual_accelerator",
                "connector": {"virtual_accelerator": {"serving": "in_process"}},
            },
            "archiver": {"type": "mock_archiver"},
        },
    )
    registry = initialize_server_context()

    mock_cs = AsyncMock()
    mock_arch = AsyncMock()

    with (
        patch(
            "osprey_connectors.factory.ConnectorFactory.create_control_system_connector",
            new_callable=AsyncMock,
            return_value=mock_cs,
        ),
        patch(
            "osprey_connectors.factory.ConnectorFactory.create_archiver_connector",
            new_callable=AsyncMock,
            return_value=mock_arch,
        ),
    ):
        await registry.control_system()
        await registry.archiver()

    await registry.shutdown()

    mock_cs.disconnect.assert_called_once()
    mock_arch.disconnect.assert_called_once()


# ---------------------------------------------------------------------------
# Channel finder config
# ---------------------------------------------------------------------------


def test_channel_finder_config(tmp_path, monkeypatch):
    """channel_finder_config() returns the correct section."""
    monkeypatch.chdir(tmp_path)
    _write_config(
        tmp_path,
        {
            "channel_finder": {
                "db_path": "/data/channels.db",
                "model_config": {"model": "bge-small"},
            },
        },
    )

    registry = initialize_server_context()
    cf_config = registry.channel_finder_config()

    assert cf_config["db_path"] == "/data/channels.db"
    assert cf_config["model_config"]["model"] == "bge-small"


def test_channel_finder_config_empty(tmp_path, monkeypatch):
    """channel_finder_config() returns empty dict when section is missing."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {})

    registry = initialize_server_context()
    assert registry.channel_finder_config() == {}


# ---------------------------------------------------------------------------
# Dot-path access
# ---------------------------------------------------------------------------


def test_dot_path_access(tmp_path, monkeypatch):
    """registry.get('control_system.type') navigates nested config."""
    monkeypatch.chdir(tmp_path)
    _write_config(
        tmp_path,
        {
            "control_system": {
                "type": "virtual_accelerator",
                "connector": {"virtual_accelerator": {"serving": "in_process"}},
                "writes_enabled": True,
            },
        },
    )

    registry = initialize_server_context()

    assert registry.get("control_system.type") == "virtual_accelerator"
    assert registry.get("control_system.writes_enabled") is True
    assert registry.get("nonexistent.key") is None
    assert registry.get("nonexistent.key", "default") == "default"
    assert registry.get("control_system.nonexistent", 42) == 42


# ---------------------------------------------------------------------------
# MCPServerConfig properties
# ---------------------------------------------------------------------------


def test_mcp_server_config_properties(tmp_path, monkeypatch):
    """MCPServerConfig exposes all expected properties."""
    monkeypatch.chdir(tmp_path)
    _write_config(
        tmp_path,
        {
            "control_system": {
                "type": "virtual_accelerator",
                "connector": {"virtual_accelerator": {"serving": "in_process"}},
                "writes_enabled": False,
            },
            "archiver": {"type": "mock_archiver"},
            "channel_finder": {"db_path": "/test"},
            "ariel": {"api_url": "https://ariel.test"},
        },
    )

    registry = initialize_server_context()
    cfg = registry.config

    assert cfg.control_system["type"] == "virtual_accelerator"
    assert cfg.archiver["type"] == "mock_archiver"
    assert cfg.channel_finder["db_path"] == "/test"
    assert cfg.ariel["api_url"] == "https://ariel.test"


async def test_unknown_connector_raises(tmp_path, monkeypatch):
    """Requesting an unknown connector type raises ValueError."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, _VA_IN_PROCESS)
    registry = initialize_server_context()

    with pytest.raises(ValueError, match="Unknown connector"):
        await registry._get_connector("nonexistent")


# ---------------------------------------------------------------------------
# The honesty rule at runtime: the server refuses to serve invented history
# ---------------------------------------------------------------------------

_VA_MOCK_NESTED = {
    "control_system": {"type": "virtual_accelerator", "writes_enabled": False},
    "archiver": {"type": "mock_archiver"},
}
_VA_UNSET_ARCHIVER = {"control_system": {"type": "virtual_accelerator"}}

# A hand-edited config.yml can carry a top-level dotted line that LOOKS like it
# sets the key. MCPServerConfig reads nested sections only (raw.get("archiver")),
# and the factory then sees no type and falls back to the mock -- so each of
# these runs a VA against invented history while appearing configured.
_FLAT_ARCHIVER_OVER_NESTED_MOCK = _VA_MOCK_NESTED | {"archiver.type": "mongodb_archiver"}
_FLAT_ARCHIVER_ONLY = _VA_UNSET_ARCHIVER | {"archiver.type": "mongodb_archiver"}
_FLAT_CONTROL_SYSTEM_OVER_NESTED_VA = _VA_MOCK_NESTED | {
    "control_system.type": "virtual_accelerator",
    "control_system.connector.virtual_accelerator.serving": "in_process",
}


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(_VA_MOCK_NESTED, id="nested-mock"),
        pytest.param(_VA_UNSET_ARCHIVER, id="archiver-unset"),
        pytest.param(_FLAT_ARCHIVER_OVER_NESTED_MOCK, id="inert-flat-archiver-over-mock"),
        pytest.param(_FLAT_ARCHIVER_ONLY, id="inert-flat-archiver-only"),
        pytest.param(_FLAT_CONTROL_SYSTEM_OVER_NESTED_VA, id="inert-flat-control-system"),
    ],
)
def test_a_virtual_accelerator_with_invented_history_refuses_to_start(
    tmp_path, monkeypatch, config
):
    """Every tool in this server would answer, and the archiver's answers would
    be invented -- a failure no single call can show. So the server does not
    start: whether the mock is named or fallen back to, and whether or not an
    inert top-level dotted line makes the file look configured.
    """
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, config)

    with pytest.raises(ConfigurationError) as excinfo:
        initialize_server_context()

    assert "virtual_accelerator" in str(excinfo.value)


_STANDIN_MOCK_NESTED = {
    "control_system": {"type": "live_standin", "writes_enabled": False},
    "archiver": {"type": "mock_archiver"},
}
_STANDIN_UNSET_ARCHIVER = {"control_system": {"type": "live_standin"}}


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(_STANDIN_MOCK_NESTED, id="standin-nested-mock"),
        pytest.param(_STANDIN_UNSET_ARCHIVER, id="standin-archiver-unset"),
    ],
)
def test_a_stand_in_with_invented_history_is_refused_under_its_own_name(
    tmp_path, monkeypatch, config
):
    """The stand-in is the other machine this deployment stands up for itself,
    so it reaches the same refusal — and whoever reads it at a launcher's stderr
    has no virtual accelerator to go looking for."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, config)

    with pytest.raises(ConfigurationError) as excinfo:
        initialize_server_context()
    message = str(excinfo.value)

    assert "'live_standin'" in message
    # The shared reason sentence names both machines in prose; the *type* named
    # back must be the one this config carries.
    assert "'virtual_accelerator'" not in message


def test_the_virtual_accelerator_is_still_named_when_it_is_the_invented_machine(
    tmp_path, monkeypatch
):
    """The type is read from the config rather than assumed, so the case that
    motivated the rule keeps the message it had."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, _VA_MOCK_NESTED)

    with pytest.raises(ConfigurationError) as excinfo:
        initialize_server_context()
    message = str(excinfo.value)

    assert "'virtual_accelerator'" in message
    assert "'live_standin'" not in message


def test_the_refusal_explains_an_inert_flat_line_rather_than_calling_it_unset(
    tmp_path, monkeypatch
):
    """Someone who typed `archiver.type: mongodb_archiver` at the top level is
    owed better than "unset" -- the reason it did nothing IS the fix."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, _FLAT_ARCHIVER_ONLY)

    with pytest.raises(ConfigurationError) as excinfo:
        initialize_server_context()
    message = str(excinfo.value)

    assert "configures nothing" in message
    assert "nested sections" in message


def test_a_flat_only_control_system_is_a_mock_deployment_not_a_refusal(tmp_path, monkeypatch):
    """The mirror of the rule. With no `control_system:` section the factory
    falls back to the mock, so this is a mock machine with a mock archive --
    honest, however little the inert line achieved."""
    monkeypatch.chdir(tmp_path)
    _write_config(
        tmp_path,
        {"control_system.type": "virtual_accelerator", "archiver": {"type": "mock_archiver"}},
    )

    registry = initialize_server_context()

    assert registry.config.control_system == {}


def test_the_refusal_names_the_config_and_both_ways_out(tmp_path, monkeypatch):
    """A refusal at MCP startup reaches someone reading a launcher's stderr, who
    needs the file to open and the edit to make."""
    monkeypatch.chdir(tmp_path)
    config_file = _write_config(tmp_path, _VA_MOCK_NESTED)

    with pytest.raises(ConfigurationError) as excinfo:
        initialize_server_context()
    message = str(excinfo.value)

    assert str(config_file) in message
    assert "mongodb_archiver" in message
    assert "control_system.connector.virtual_accelerator.serving: in_process" in message


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(
            {
                "control_system": {"type": "virtual_accelerator"},
                "archiver": {"type": "mongodb_archiver"},
            },
            id="va-with-store",
        ),
        pytest.param(
            {
                "control_system": {
                    "type": "virtual_accelerator",
                    "connector": {"virtual_accelerator": {"serving": "in_process"}},
                },
                "archiver": {"type": "mock_archiver"},
            },
            id="mock-with-mock",
        ),
        pytest.param(
            {"control_system": {"type": "epics"}, "archiver": {"type": "mock_archiver"}},
            id="epics-with-mock",
        ),
    ],
)
def test_every_honest_pairing_still_starts(tmp_path, monkeypatch, config):
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, config)

    registry = initialize_server_context()

    assert registry.config.raw == config


def test_an_empty_server_section_reads_as_an_empty_mapping():
    """A bare ``control_system:`` section reads as no settings."""
    assert MCPServerConfig(raw={"control_system": None}).control_system == {}
