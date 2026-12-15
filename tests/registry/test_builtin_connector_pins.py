"""The framework registry advertises exactly the connectors the factory ships.

Three independent tables name the built-in connectors, and each is load-bearing
because a different consumer reads it:

* ``register_builtin_connectors()`` walks the factory's own
  ``_BUILTIN_CONTROL_SYSTEMS`` / ``_BUILTIN_ARCHIVERS`` tuples. The MCP
  control-system server, the health runtime and the queueserver startup all
  call it.
* ``initialize_registry()`` walks
  :class:`~osprey.registry.builtins.FrameworkRegistryProvider`'s
  ``connectors`` list and registers nothing else. That is the setup step every
  python-executor sandbox runs before any agent code, so a connector missing
  from the provider is a connector no sandbox can build — the factory answers
  ``Unknown control system type`` with a list that simply lacks it.
* :mod:`osprey_connectors.types` carries the choice lists
  (``SET_CONTROL_SYSTEM_TYPES``, ``CLI_CONTROL_SYSTEM_TYPES``) — a copy, because ``types`` is imported by the
  factory and cannot import it back. The ``connector:`` shorthand validates
  against them, ``osprey init --help`` prints them, and
  ``tests/profiles/test_preset_connector_prose.py`` holds the preset comments
  and the ``osprey config --defaults`` notes to them.

Pinning those lists to the factory tuples is what carries a new built-in from
the factory into every text that enumerates them.

A name in one table and not the other is therefore not a tidiness problem: it
is a connector that works on some entry points and not others. ``live_standin``
was exactly that — registered by the factory's tuple since the stand-in shipped
as a third control target, absent from the provider, and so unreachable from
any sandbox stamped ``OSPREY_CONTROL_TARGET=standin``.

The archiver half of this parity is also pinned from the connector side in
``tests/connectors/test_connector_factory.py``; it is restated here because the
provider is this package's file and the control-system half had no pin at all.
"""

from __future__ import annotations

import pytest

from osprey.registry.builtins import FrameworkRegistryProvider
from osprey_connectors import factory, types
from osprey_connectors.factory import (
    _BUILTIN_ARCHIVERS,
    _BUILTIN_CONTROL_SYSTEMS,
    ConnectorFactory,
)
from osprey_connectors_tests._harness import isolated_connector_registries


def _provider_names(connector_type: str) -> set[str]:
    """Names the framework registry provider advertises for one kind."""
    return {
        registration.name
        for registration in FrameworkRegistryProvider().get_registry_config().connectors
        if registration.connector_type == connector_type
    }


def _provider_entry(name: str):
    """The provider's single registration for *name*."""
    matches = [
        registration
        for registration in FrameworkRegistryProvider().get_registry_config().connectors
        if registration.name == name
    ]
    assert len(matches) == 1, f"expected exactly one registry entry for {name!r}"
    return matches[0]


class TestBuiltinConnectorParity:
    """The provider's connector table and the factory's built-in tuples agree."""

    def test_control_system_names_match_the_factory_builtins(self) -> None:
        """Every shipped control system is advertised, and nothing else is.

        The direction that bit: a type the factory registers but the provider
        omits is unreachable from ``initialize_registry()``. The other
        direction is a type the registry advertises and
        ``register_builtin_connectors()`` never heals into a partially
        populated factory.
        """
        assert _provider_names("control_system") == set(_BUILTIN_CONTROL_SYSTEMS)

    def test_archiver_names_match_the_factory_builtins(self) -> None:
        assert _provider_names("archiver") == set(_BUILTIN_ARCHIVERS)

    def test_the_stand_in_is_among_them(self) -> None:
        """Named on its own, so the parity pin cannot go green while empty."""
        assert types.LIVE_STANDIN in _provider_names("control_system")

    def test_the_stand_in_entry_names_the_epics_connector(self) -> None:
        """Served by ``EPICSConnector``, keyed apart from ``epics``.

        The stand-in is a soft IOC, so Channel Access reaches it — but the
        registration *name* is what the factory stamps as ``_connector_type``,
        and that stamp selects the connector block and the write posture read
        out of it. An entry named ``epics`` would hand the stand-in the
        facility's authored block and the facility's arming.
        """
        entry = _provider_entry(types.LIVE_STANDIN)

        assert entry.connector_type == "control_system"
        assert entry.module_path == "osprey_connectors.control_system._epics_connector"
        assert entry.class_name == "EPICSConnector"
        assert entry.name != types.EPICS

    def test_the_provider_entry_loads_the_class_the_factory_registers(self) -> None:
        """The entry's loader resolves, and to the same class
        ``register_builtin_connectors()`` puts under that key."""
        entry = _provider_entry(types.LIVE_STANDIN)
        assert entry.loader is not None
        loaded = entry.loader()

        with isolated_connector_registries(clear=True):
            from osprey_connectors.factory import register_builtin_connectors

            register_builtin_connectors()
            assert ConnectorFactory._control_system_connectors[types.LIVE_STANDIN] is loaded

    def test_every_entry_loads_the_class_its_names_describe(self) -> None:
        """The relayed module path and class name (export, debug log) are the
        loaded class's own, row by row."""
        entries = FrameworkRegistryProvider().get_registry_config().connectors

        assert entries
        for entry in entries:
            assert entry.loader is not None, entry.name
            loaded = entry.loader()
            assert (loaded.__module__, loaded.__name__) == (entry.module_path, entry.class_name)

    def test_an_entry_survives_a_pickle_round_trip_equal(self) -> None:
        """The loader is a bound method, compared by identity; it is not part of
        the registration's value."""
        import pickle

        entry = _provider_entry(types.EPICS)

        assert pickle.loads(pickle.dumps(entry)) == entry


class TestChoiceListsMatchTheFactoryBuiltins:
    """The connector choice lists and the factory's built-in tuples agree.

    The choice lists are what users are shown and what the shorthand accepts;
    the factory tuples are what gets registered. A name in one and not the
    other is a connector the text omits, or a name the shorthand accepts that
    nothing can build.
    """

    def test_settable_control_systems_are_the_factory_builtins(self) -> None:
        assert sorted(types.SET_CONTROL_SYSTEM_TYPES) == sorted(_BUILTIN_CONTROL_SYSTEMS)

    def test_the_stand_in_is_the_only_builtin_init_does_not_offer(self) -> None:
        """A new built-in that is initable must enter ``CLI_CONTROL_SYSTEM_TYPES``.

        That is the list the presets' "every type ``osprey init`` will
        materialize" and the manifest note are measured against; only the
        stand-in is settable and not initable.
        """
        assert set(_BUILTIN_CONTROL_SYSTEMS) - set(types.CLI_CONTROL_SYSTEM_TYPES) == {
            types.LIVE_STANDIN
        }


class TestRegistryInitializationRegistersTheStandIn:
    """The sandbox path: ``initialize_registry()`` and nothing else.

    ``register_builtin_connectors()`` is deliberately not called here. It is
    the other entry point, and calling it would register the stand-in for
    reasons that have nothing to do with the provider — which is the failure
    mode this class exists to catch.
    """

    @pytest.fixture
    def framework_registry(self, tmp_path, monkeypatch):
        """Run a framework-only registry initialization over a clean factory.

        The global singleton is reset either side so no other test inherits
        this registry, and the connector registries are snapshot/restored so
        registrations made elsewhere in the process survive teardown.
        """
        from osprey.registry import manager

        config_file = tmp_path / "config.yml"
        config_file.write_text(f"project_root: {tmp_path}\n", encoding="utf-8")
        monkeypatch.setenv("CONFIG_FILE", str(config_file))

        manager.reset_registry()
        try:
            with isolated_connector_registries(clear=True):
                manager.initialize_registry(
                    auto_export=False, config_path=str(config_file), silent=True
                )
                yield
        finally:
            manager.reset_registry()

    @pytest.mark.usefixtures("framework_registry")
    def test_initialize_registry_registers_the_stand_in(self) -> None:
        """The bug: the sandbox's own setup step leaves the type unregistered."""
        from osprey_connectors.control_system._epics_connector import EPICSConnector

        assert types.LIVE_STANDIN in ConnectorFactory.list_control_systems()
        assert ConnectorFactory._control_system_connectors[types.LIVE_STANDIN] is EPICSConnector

    @pytest.mark.usefixtures("framework_registry")
    def test_every_builtin_control_system_is_registered(self) -> None:
        """Not just the stand-in: the registry path registers the whole set."""
        registered = set(ConnectorFactory.list_control_systems())
        assert set(_BUILTIN_CONTROL_SYSTEMS) <= registered

    @pytest.mark.usefixtures("framework_registry")
    @pytest.mark.asyncio
    async def test_the_stand_in_resolves_after_initialize_registry(self) -> None:
        """Resolving ``live_standin`` succeeds, and is stamped with its own type.

        Previously this raised ``Unknown control system type: 'live_standin'``
        before any posture was read, which is what a run stamped
        ``OSPREY_CONTROL_TARGET=standin`` died on.
        """
        from osprey_connectors.control_system._epics_connector import EPICSConnector

        # No gateways: connect() then touches no EPICS_* environment variable
        # and opens no CA context, so nothing here reaches a network.
        connector = await ConnectorFactory.create_control_system_connector(
            {
                "type": types.LIVE_STANDIN,
                "connector": {types.LIVE_STANDIN: {"timeout_s": 1.0}},
            },
            control_target=types.TARGET_STANDIN,
        )

        assert isinstance(connector, EPICSConnector)
        assert connector._connector_type == types.LIVE_STANDIN
        assert connector._control_target == types.TARGET_STANDIN

        await connector.disconnect()


def _private_connectors_module(name: str) -> bool:
    """Whether *name* is a module inside ``osprey_connectors`` with a private component."""
    parts = name.split(".")
    return parts[0] == "osprey_connectors" and any(part.startswith("_") for part in parts[1:])


class TestBuiltinRegistrationImportsNoPrivateModule:
    """The framework reaches the built-in classes through the connectors' public table.

    The modules the built-ins live in are private to ``osprey-connectors`` and are
    not forwarded when its implementation moves, so the registry must not import
    them by path; ``BuiltinConnector.load()`` is the public way to the class.

    Observed on the import calls themselves, attributed to their caller: the
    connectors package importing its own modules inside ``load()`` is expected,
    and whether a module is already in ``sys.modules`` depends on what ran earlier
    on the worker, so a ``sys.modules`` diff could not tell the two apart.
    """

    def test_initialize_connectors_imports_no_private_connectors_module(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both spellings are watched: ``importlib.import_module`` and
        ``__import__`` (which an ``import`` statement also goes through)."""
        import builtins
        import importlib
        import sys

        from osprey.registry.initializers import initialize_connectors

        real_import_module = importlib.import_module
        real_import = builtins.__import__
        framework_private_imports: list[tuple[str, str]] = []

        def record(names: list[str]) -> None:
            caller = sys._getframe(2).f_globals.get("__name__", "")
            if caller.startswith("osprey_connectors"):
                return
            framework_private_imports.extend(
                (caller, name) for name in names if _private_connectors_module(name)
            )

        def spy_import_module(name: str, package: str | None = None):
            record([name])
            return real_import_module(name, package)

        def spy_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 0:
                record([name, *(f"{name}.{item}" for item in fromlist or ())])
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(importlib, "import_module", spy_import_module)
        monkeypatch.setattr(builtins, "__import__", spy_import)
        config = FrameworkRegistryProvider().get_registry_config()

        with isolated_connector_registries(clear=True):
            initialize_connectors(config=config, registries={}, excluded_provider_names=[])
            registered = {
                **ConnectorFactory._control_system_connectors,
                **ConnectorFactory._archiver_connectors,
            }
        monkeypatch.undo()

        assert framework_private_imports == []
        shipped = factory.BUILTIN_CONNECTORS
        assert {b.name: registered.get(b.name) for b in shipped} == {
            b.name: b.load() for b in shipped
        }

    def test_a_loader_that_disagrees_with_the_names_is_refused(self) -> None:
        """A registration derived from a built-in keeps its loader; renaming its
        module path and class must not register the built-in class silently."""
        import dataclasses

        from osprey.registry.base import RegistryConfig
        from osprey.registry.initializers import initialize_connectors
        from osprey_connectors.errors import RegistryError

        derived = dataclasses.replace(
            _provider_entry(types.EPICS),
            name="app_conn",
            module_path="app.mod",
            class_name="AppConn",
        )

        with (
            isolated_connector_registries(clear=True),
            pytest.raises(RegistryError, match="EPICSConnector.*app\\.mod\\.AppConn"),
        ):
            initialize_connectors(
                config=RegistryConfig(connectors=[derived]),
                registries={},
                excluded_provider_names=[],
            )


class TestProviderSeesOnlyTheTwoConnectorKinds:
    """The directory builtins stay out of the table a framework registry reads."""

    def test_every_provider_row_is_a_control_system_or_an_archiver(self) -> None:
        kinds = {
            registration.connector_type
            for registration in FrameworkRegistryProvider().get_registry_config().connectors
        }

        assert kinds == {"control_system", "archiver"}

    @pytest.mark.skipif(
        not hasattr(factory, "_SERVICE_BUILTINS"),
        reason="connectors floor has no service kinds",
    )
    def test_no_provider_row_names_a_directory_builtin(self) -> None:
        directory_names = {row.name for row in factory._SERVICE_BUILTINS}

        assert directory_names
        assert not directory_names & (
            _provider_names("control_system") | _provider_names("archiver")
        )
