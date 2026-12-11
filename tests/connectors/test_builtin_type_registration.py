"""Tests for the ``doocs`` / ``doocs_archiver`` / ``tango`` / ``opcua`` connector type surface.

These connectors ship in-tree, so each name has to agree across every layer
that speaks it: the type constants, the factory's built-in registration, the
framework registry, and the CLI entry points. The DOOCS connectors were once
reachable only through a dotted class path because no name had been minted for
them; these tests pin the name in every layer.

No driver (``doocs4py``, PyTango, asyncua) is imported here -- each connector defers that
import to ``connect()``, which is what makes registering them unconditionally
safe on machines without that control system. That property is pinned in a
fresh interpreter by
``test_import_isolation.py::test_builtin_registration_needs_no_driver``.
"""

from dataclasses import dataclass
from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey_connectors import factory, types
from osprey_connectors.factory import (
    ConnectorFactory,
    register_builtin_connectors,
)
from osprey_connectors_tests._harness import isolated_connector_registries
from tests.connectors._opcua_floor import HAS_OPCUA, NEEDS_OPCUA


@dataclass(frozen=True)
class _Row:
    type_name: str
    value: str
    class_name: str
    module_path: str
    kind: str  # "control_system" or "archiver"


_ROWS = [
    _Row(
        types.DOOCS,
        "doocs",
        "DOOCSConnector",
        "osprey_connectors.control_system._doocs_connector",
        "control_system",
    ),
    _Row(
        types.DOOCS_ARCHIVER,
        "doocs_archiver",
        "DOOCSArchiverConnector",
        "osprey_connectors.archiver._doocs_archiver_connector",
        "archiver",
    ),
    _Row(
        types.TANGO,
        "tango",
        "TangoConnector",
        "osprey_connectors.control_system._tango_connector",
        "control_system",
    ),
    _Row(
        getattr(types, "OPCUA", None),
        "opcua",
        "OPCUAConnector",
        "osprey_connectors.control_system._opcua_connector",
        "control_system",
    ),
]
_CONTROL_SYSTEM_ROWS = [row for row in _ROWS if row.kind == "control_system"]


def _params(rows):
    return [
        pytest.param(row, id=row.value, marks=NEEDS_OPCUA if row.value == "opcua" else ())
        for row in rows
    ]


def test_the_opcua_rows_run_against_the_connectors_in_this_tree():
    """``NEEDS_OPCUA`` skips for an older release, never for the package beside this suite."""
    tree = Path(__file__).resolve().parents[2] / "packages" / "osprey-connectors"
    if Path(types.__file__).resolve().is_relative_to(tree):
        assert HAS_OPCUA
    if HAS_OPCUA:
        assert types.OPCUA in types.CLI_CONTROL_SYSTEM_TYPES
        assert "opcua" in {row.name for row in factory.BUILTIN_CONNECTORS}


@pytest.fixture
def cli_runner():
    return CliRunner()


class TestTypeConstants:
    """``types.py`` is the single source of truth for the name strings."""

    @pytest.mark.parametrize("row", _params(_ROWS))
    def test_constant_value(self, row):
        assert row.type_name == row.value

    @pytest.mark.parametrize("row", _params(_CONTROL_SYSTEM_ROWS))
    def test_constant_appears_in_cli_choice_list(self, row):
        assert row.type_name in types.CLI_CONTROL_SYSTEM_TYPES

    @pytest.mark.parametrize("row", _params(_CONTROL_SYSTEM_ROWS))
    def test_type_is_live_capable(self, row):
        """A deployment's own block of this type is its ``live`` machine.

        ``resolve_target`` refuses to derive ``live`` from simulated or
        stand-in types; these types name real hardware and must resolve as
        written, exactly as ``epics`` does.
        """
        assert types.resolve_target({"type": row.type_name}, types.TARGET_LIVE) == row.type_name


class TestBuiltinRegistration:
    """``register_builtin_connectors()`` mints each name."""

    @pytest.mark.parametrize("row", _params(_ROWS))
    def test_registers_as_builtin(self, row):
        with isolated_connector_registries(clear=True):
            register_builtin_connectors()

            if row.kind == "control_system":
                assert row.type_name in ConnectorFactory.list_control_systems()
                registered = ConnectorFactory._control_system_connectors[row.type_name]
            else:
                assert row.type_name in ConnectorFactory.list_archivers()
                registered = ConnectorFactory._archiver_connectors[row.type_name]
            assert registered.__name__ == row.class_name


@pytest.mark.skipif(
    not hasattr(factory, "_SERVICE_BUILTINS"), reason="connectors floor has no service kinds"
)
class TestDirectoryBuiltins:
    """The directory kinds register beside the connectors, and name nothing here."""

    def test_each_registers_under_its_kind(self):
        with isolated_connector_registries(clear=True):
            register_builtin_connectors()

            for row in factory._SERVICE_BUILTINS:
                registry = ConnectorFactory._service_backends[row.kind]
                assert registry[row.name].__name__ == row.class_name

    def test_none_is_selectable_as_a_connector(self):
        names = {row.name for row in factory._SERVICE_BUILTINS}

        assert not names & set(types.SET_CONTROL_SYSTEM_TYPES)
        assert not names & set(types.CLI_CONTROL_SYSTEM_TYPES)
        assert not names & {connector.name for connector in factory.BUILTIN_CONNECTORS}


class TestFrameworkRegistryEntries:
    """The registry provider carries a matching entry for discovery/export."""

    @pytest.mark.parametrize("row", _params(_ROWS))
    def test_registry_lists_the_connector(self, row):
        from osprey.registry.builtins import FrameworkRegistryProvider

        connectors = FrameworkRegistryProvider().get_registry_config().connectors
        by_name = {c.name: c for c in connectors}

        assert by_name[row.type_name].connector_type == row.kind
        assert by_name[row.type_name].class_name == row.class_name
        assert by_name[row.type_name].module_path == row.module_path


class TestCliSurface:
    """The CLI can select the type, so a registered connector is reachable.

    Registration alone does not make a connector usable: an operator turns one
    on with ``osprey set connector=<type>``, which folds the shorthand into
    ``config.control_system.type`` in the deployment's own profile. A type the
    registry knows and the CLI refuses is a connector nobody can select.
    """

    @pytest.mark.parametrize("row", _params(_CONTROL_SYSTEM_ROWS))
    def test_the_shorthand_reads_the_registered_type_list(self, row):
        """``SET_CONTROL_SYSTEM_TYPES`` is what the shorthand validates
        against, so a connector missing from it cannot be selected however
        well it is registered underneath."""
        assert row.type_name in types.SET_CONTROL_SYSTEM_TYPES

    @pytest.mark.parametrize("row", _params(_CONTROL_SYSTEM_ROWS))
    def test_set_connector_writes_the_type_into_the_profile(self, row, cli_runner, tmp_path):
        """End to end through the verb: the shorthand lands as the dotted
        config key a build renders from, in the source the facility owns."""
        from osprey.cli.set_cmd import set as set_command

        repo = tmp_path / f"{row.value}-deployment"
        repo.mkdir()
        (repo / "profile.yml").write_text(
            f"name: {row.value.upper()} Test\nprovider: anthropic\n",
            encoding="utf-8",
        )

        result = cli_runner.invoke(
            set_command,
            ["--repo", str(repo), f"connector={row.type_name}"],
            catch_exceptions=False,
        )

        assert result.exit_code == 0, result.output
        profile = (repo / "profile.yml").read_text(encoding="utf-8")
        assert f"control_system.type: {row.type_name}" in profile
