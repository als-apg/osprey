"""``ConnectorFactory``: what it builds, registers and refuses, through its public calls.

The factory is the one place a configured connector comes from. Pinned here,
as V1 has it: the built-in names :func:`register_builtin_connectors` registers
(and that calling it again changes nothing), the type stamp a build leaves
(:attr:`ControlSystemConnector.transport`), the fail-closed default for a section
that names no type, dotted and registered types for control systems, archivers
and the four service kinds, and the class every refusal raises (``ValueError``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey_connectors import types
from osprey_connectors.archiver import ArchiverConnector
from osprey_connectors.control_system import ControlSystemConnector
from osprey_connectors.directory import ChannelDirectory
from osprey_connectors.factory import (
    BUILTIN_CONNECTORS,
    BuiltinConnector,
    ConnectorFactory,
    register_builtin_connectors,
)
from osprey_connectors.service_answers import BackendSpec

from .facility import FacilityArchiver, FacilityConnector, FacilityDirectory

# Registrations made here stay for the process (V1 has no public unregister); each
# name is unique to this package, and registering it again is a no-op.

# ``opcua`` is an addition the maintainer accepted into V1 after the contract tag.
BUILTIN_CONTROL_SYSTEMS = {
    "epics",
    "virtual_accelerator",
    "doocs",
    "tango",
    "opcua",
    "live_standin",
}
BUILTIN_ARCHIVERS = {
    "mock_archiver",
    "epics_archiver",
    "mongodb_archiver",
    "doocs_archiver",
    "mya_archiver",
}


def _dotted(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


# -- the built-ins ---------------------------------------------------------------


def test_register_builtin_connectors_registers_every_builtin_and_converges() -> None:
    register_builtin_connectors()
    first = (ConnectorFactory.list_control_systems(), ConnectorFactory.list_archivers())
    register_builtin_connectors()

    assert BUILTIN_CONTROL_SYSTEMS <= set(ConnectorFactory.list_control_systems())
    assert BUILTIN_ARCHIVERS <= set(ConnectorFactory.list_archivers())
    assert (ConnectorFactory.list_control_systems(), ConnectorFactory.list_archivers()) == first


def test_the_builtin_table_names_each_builtin_and_loads_its_class() -> None:
    by_kind: dict[str, set[str]] = {"control_system": set(), "archiver": set()}
    for builtin in BUILTIN_CONNECTORS:
        assert isinstance(builtin, BuiltinConnector)
        by_kind[builtin.kind].add(builtin.name)
        loaded = builtin.load()
        base = ControlSystemConnector if builtin.kind == "control_system" else ArchiverConnector
        assert issubclass(loaded, base)
        assert loaded.__name__ == builtin.class_name

    assert by_kind == {"control_system": BUILTIN_CONTROL_SYSTEMS, "archiver": BUILTIN_ARCHIVERS}


@pytest.mark.parametrize(
    ("section", "transport"),
    [
        ({"type": "epics"}, types.TRANSPORT_CA),
        ({"type": "live_standin"}, types.TRANSPORT_CA),
        ({"type": "virtual_accelerator"}, types.TRANSPORT_CA),
        (
            {
                "type": "virtual_accelerator",
                "connector": {"virtual_accelerator": {"serving": "in_process"}},
            },
            types.TRANSPORT_IN_PROCESS,
        ),
        ({}, types.TRANSPORT_IN_PROCESS),
    ],
    ids=["epics", "live_standin", "va-served", "va-in-process", "no-type"],
)
def test_a_build_stamps_the_wire_it_speaks_without_connecting(
    section: dict[str, object], transport: str
) -> None:
    """A section with no type builds the simulator in process: it never reaches hardware."""
    register_builtin_connectors()

    connector, type_config = ConnectorFactory.build_control_system_connector(
        section, control_target="va"
    )

    assert isinstance(connector, ControlSystemConnector)
    assert connector.transport == transport
    blocks = section.get("connector", {})
    assert isinstance(blocks, dict)
    assert type_config == blocks.get(types.resolve_control_system_type(section), {})


def test_build_hands_back_the_type_block_connect_takes() -> None:
    register_builtin_connectors()
    block = {"timeout_s": 3.0, "gateways": {"read_only": {"address": "gw.example", "port": 5064}}}

    _connector, type_config = ConnectorFactory.build_control_system_connector(
        {"type": "epics", "connector": {"epics": block, "tango": {"timeout_s": 1.0}}}
    )

    assert type_config == block


def test_a_custom_type_has_no_wire_of_its_own() -> None:
    connector, _ = ConnectorFactory.build_control_system_connector(
        {"type": _dotted(FacilityConnector)}
    )

    assert isinstance(connector, FacilityConnector)
    assert connector.transport is None


# -- control-system refusals ------------------------------------------------------


@pytest.mark.parametrize(
    "section",
    [
        {"type": "no_such_control_system"},
        {"type": "mock"},
        {"type": "osprey_connectors_contract_v1_absent.module.Connector"},
        {"type": f"{FacilityConnector.__module__}.NoSuchClass"},
        {"type": _dotted(FacilityArchiver)},
        {"type": "epics", "connector": ["not", "a", "mapping"]},
        {"type": "epics", "connector": {"epics": "not a mapping"}},
    ],
    ids=[
        "unknown",
        "retired",
        "module-missing",
        "class-missing",
        "not-a-control-system",
        "connector-not-a-mapping",
        "block-not-a-mapping",
    ],
)
def test_build_refuses_with_value_error(section: dict[str, object]) -> None:
    register_builtin_connectors()

    with pytest.raises(ValueError):
        ConnectorFactory.build_control_system_connector(section)


async def test_create_refuses_an_unknown_type_with_value_error() -> None:
    with pytest.raises(ValueError):
        await ConnectorFactory.create_control_system_connector({"type": "no_such_control_system"})


def test_a_registered_control_system_is_listed_and_built() -> None:
    ConnectorFactory.register_control_system("contract_v1_factory_cs", FacilityConnector)

    connector, _ = ConnectorFactory.build_control_system_connector(
        {"type": "contract_v1_factory_cs"}
    )

    assert "contract_v1_factory_cs" in ConnectorFactory.list_control_systems()
    assert isinstance(connector, FacilityConnector)


# -- archivers ---------------------------------------------------------------------


async def test_a_dotted_archiver_is_built_and_connected_with_its_settings() -> None:
    settings = {"server": "history.facility.example"}

    archiver = await ConnectorFactory.create_archiver_connector(
        {"type": _dotted(FacilityArchiver), "settings": settings}
    )

    assert isinstance(archiver, FacilityArchiver)
    assert archiver.settings == settings


async def test_a_registered_archiver_reads_its_own_name_block_when_settings_is_absent() -> None:
    ConnectorFactory.register_archiver("contract_v1_archiver", FacilityArchiver)

    archiver = await ConnectorFactory.create_archiver_connector(
        {"type": "contract_v1_archiver", "contract_v1_archiver": {"server": "own-block.example"}}
    )

    assert isinstance(archiver, FacilityArchiver)
    assert archiver.settings == {"server": "own-block.example"}


@pytest.mark.parametrize(
    "section",
    [
        {"type": "no_such_archiver"},
        {"type": _dotted(FacilityConnector)},
        {
            "type": "contract_v1_archiver",
            "settings": {"server": "a"},
            "contract_v1_archiver": {"server": "b"},
        },
    ],
    ids=["unknown", "not-an-archiver", "two-settings-homes"],
)
async def test_create_archiver_refuses_with_value_error(section: dict[str, object]) -> None:
    ConnectorFactory.register_archiver("contract_v1_archiver", FacilityArchiver)

    with pytest.raises(ValueError):
        await ConnectorFactory.create_archiver_connector(section)


# -- services ------------------------------------------------------------------------


def _spec(kind: str, backend_type: str) -> BackendSpec:
    return BackendSpec(
        kind=kind,  # type: ignore[arg-type]
        type=backend_type,
        target="live",
        settings={"url": "https://directory.example"},
        rehearsal=False,
    )


async def test_a_registered_service_is_built_from_its_spec() -> None:
    ConnectorFactory.register_service("directory", "contract_v1_directory", FacilityDirectory)
    spec = _spec("directory", "contract_v1_directory")

    backend = await ConnectorFactory.create_service(spec)

    assert isinstance(backend, FacilityDirectory)
    assert backend.spec == spec
    assert backend.project_dir is None


async def test_a_dotted_service_is_built_from_its_spec(tmp_path: Path) -> None:
    spec = _spec("directory", _dotted(FacilityDirectory))

    backend = await ConnectorFactory.create_service(spec, project_dir=tmp_path)

    assert isinstance(backend, ChannelDirectory)
    assert backend.project_dir == tmp_path


def test_register_service_refuses_an_unknown_kind() -> None:
    with pytest.raises(ValueError):
        ConnectorFactory.register_service("logbook", "contract_v1_logbook", FacilityDirectory)


@pytest.mark.parametrize(
    ("kind", "backend_type"),
    [
        ("logbook", "anything"),
        ("directory", "no_such_directory"),
        ("directory", _dotted(FacilityConnector)),
    ],
    ids=["unknown-kind", "unknown-type", "not-a-service"],
)
async def test_create_service_refuses_with_value_error(kind: str, backend_type: str) -> None:
    with pytest.raises(ValueError):
        await ConnectorFactory.create_service(_spec(kind, backend_type))
