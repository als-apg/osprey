"""Engines are found under the group the engine contract names, and only there.

The composite and :mod:`osprey_connectors.simulation.engine_runtime`, the one
engine lookup, read plug-ins through
:data:`osprey_connectors.simulation.engines.ENGINE_GROUP`; a plug-in still
registered under the retired ``osprey.simulation.engines`` group is not found.
The lookup reads this Python at call time unless a route is bound, and keeps
what it found on a route only for the route's block.
"""

from __future__ import annotations

import sys
from importlib import metadata
from types import SimpleNamespace
from typing import Any

import pytest

from osprey_connectors.simulation import composite as composite_module
from osprey_connectors.simulation import engine_runtime
from osprey_connectors.simulation.engine_runtime import (
    EngineRoute,
    _EngineEntry,
    available_engines,
    bound_route,
    engine_module_name,
    engine_registrants,
    engine_route,
    lookup_engine,
    parse_inventory,
)
from osprey_connectors.simulation.engines import ENGINE_GROUP

STUB_MODULE = "osprey_connectors_tests._engine_group_stub"
OLD_GROUP = "osprey.simulation.engines"


def _serve(monkeypatch: pytest.MonkeyPatch, *entries: metadata.EntryPoint) -> None:
    """Make the installed entry points exactly ``entries``."""
    monkeypatch.setitem(sys.modules, STUB_MODULE, SimpleNamespace(build=lambda *a, **k: None))
    found = metadata.EntryPoints(entries)

    def entry_points(**selection: Any) -> metadata.EntryPoints:
        return found.select(**selection) if selection else found

    monkeypatch.setattr(metadata, "entry_points", entry_points)


def test_the_group_is_named_after_the_contract_module() -> None:
    assert ENGINE_GROUP == "osprey_connectors.simulation.engines"


def test_a_stub_under_the_engine_group_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, metadata.EntryPoint(name="stub", value=STUB_MODULE, group=ENGINE_GROUP))

    assert composite_module.Composite._engine("stub") is sys.modules[STUB_MODULE]


def test_a_stub_under_the_old_group_only_is_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, metadata.EntryPoint(name="stub", value=STUB_MODULE, group=OLD_GROUP))

    with pytest.raises(LookupError, match=ENGINE_GROUP):
        composite_module.Composite._engine("stub")


# -- the one lookup: engine_runtime ---------------------------------------------------

INVENTORY: dict[str, Any] = {
    "protocol": 1,
    "osprey": "1.0",
    "connectors": "1.0",
    "engines": {
        "stub": {
            "distribution": "stub-engine",
            "version": "0.1",
            "module": STUB_MODULE,
            "names": ["build", "describe"],
            "values": {"deckless_start_values": True},
        }
    },
    "registrants": {"stub": ["stub-engine"]},
    "declared_distributions": ["stub-engine"],
    "declaration_digest": "abc",
}


def _entry(name: str, value: str, dist: str | None = None) -> metadata.EntryPoint:
    entry = metadata.EntryPoint(name=name, value=value, group=ENGINE_GROUP)
    return entry._for(SimpleNamespace(name=dist)) if dist is not None else entry  # type: ignore[arg-type]


def _route(key: str = "image@sha256:1+abc") -> EngineRoute:
    return EngineRoute(
        key=key,
        image="image@sha256:1",
        inventory=parse_inventory(INVENTORY),
        declared={"stub": "stub-engine"},
        declared_packages=("stub-engine",),
        mounts=(),
        launcher=lambda route: ["true"],
    )


def test_lookup_finds_a_registered_engine_and_loads_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, _entry("stub", STUB_MODULE))

    assert lookup_engine("stub") is sys.modules[STUB_MODULE]


def test_lookup_answers_none_for_an_unregistered_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, _entry("stub", STUB_MODULE))

    assert lookup_engine("other") is None


def test_lookup_ignores_the_retired_group(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, metadata.EntryPoint(name="stub", value=STUB_MODULE, group=OLD_GROUP))

    assert lookup_engine("stub") is None


def test_with_no_route_the_entry_points_are_read_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing is kept between unrouted lookups: what a test serves now is found."""
    _serve(monkeypatch)
    assert lookup_engine("stub") is None

    _serve(monkeypatch, _entry("stub", STUB_MODULE))
    assert lookup_engine("stub") is sys.modules[STUB_MODULE]


def test_the_module_name_is_read_without_importing_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, _entry("ghost", "no_such_engine_module_anywhere:plugin"))

    assert engine_module_name("ghost") == "no_such_engine_module_anywhere"
    assert engine_module_name("absent") is None
    assert "no_such_engine_module_anywhere" not in sys.modules


def test_available_engines_name_the_distribution_the_lookup_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(
        monkeypatch,
        _entry("zeta", "no_such_module_z", "dist-z"),
        _entry("alpha", "no_such_module_a", "dist-a"),
        _entry("alpha", "no_such_module_b", "dist-b"),
    )

    assert available_engines() == {"alpha": "dist-a", "zeta": "dist-z"}
    assert "no_such_module_a" not in sys.modules


def test_registrants_name_every_registering_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(
        monkeypatch,
        _entry("alpha", "no_such_module_a", "dist-a"),
        _entry("alpha", "no_such_module_b", "dist-b"),
        _entry("zeta", "no_such_module_z", "dist-z"),
        metadata.EntryPoint(name="old", value="no_such_module_o", group=OLD_GROUP),
    )

    assert engine_registrants() == {"alpha": ("dist-a", "dist-b"), "zeta": ("dist-z",)}


def test_no_route_is_bound_outside_a_block() -> None:
    assert bound_route() is None


def test_a_route_is_bound_for_its_block_and_unbound_after() -> None:
    route = _route()
    with engine_route(route):
        assert bound_route() is route
    assert bound_route() is None


def test_binding_none_binds_no_route() -> None:
    with engine_route(None):
        assert bound_route() is None


def test_a_nested_binding_restores_the_outer_route() -> None:
    outer, inner = _route("outer"), _route("inner")
    with engine_route(outer):
        with engine_route(inner):
            assert bound_route() is inner
        assert bound_route() is outer
    assert bound_route() is None


def test_the_route_is_unbound_when_its_block_raises() -> None:
    with pytest.raises(RuntimeError), engine_route(_route()):
        raise RuntimeError("boom")
    assert bound_route() is None


def test_a_routed_lookup_is_kept_for_the_block_and_forgotten_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The memo is keyed by (route, name): kept inside the block, gone after it."""
    route = _route()
    _serve(monkeypatch, _entry("stub", STUB_MODULE))
    with engine_route(route):
        found = lookup_engine("stub")
        _serve(monkeypatch)
        assert lookup_engine("stub") is found
        assert lookup_engine("other") is None
    assert not [key for key in engine_runtime._found if key[0] == route.key]
    assert lookup_engine("stub") is None


def test_two_routes_never_share_a_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """A route that declares nothing finds only what OSPREY bundles, read per route."""

    def undeclared(key: str) -> EngineRoute:
        return EngineRoute(
            key=key,
            image="image@sha256:1",
            inventory=parse_inventory(INVENTORY),
            declared={},
            declared_packages=(),
            mounts=(),
            launcher=lambda route: ["true"],
        )

    _serve(monkeypatch, _entry("stub", STUB_MODULE, "osprey-connectors"))
    with engine_route(undeclared("first")):
        assert lookup_engine("stub") is sys.modules[STUB_MODULE]
    _serve(monkeypatch)
    with engine_route(undeclared("second")):
        assert lookup_engine("stub") is None


def test_an_inventory_is_parsed() -> None:
    inventory = parse_inventory(INVENTORY)

    assert inventory.protocol == 1
    assert inventory.engines == {"stub": _EngineEntry("stub", "stub-engine", "0.1", STUB_MODULE)}
    assert inventory.names["stub"] == ("build", "describe")
    assert inventory.values["stub"] == {"deckless_start_values": True}
    assert inventory.registrants == {"stub": ("stub-engine",)}
    assert inventory.declared_distributions == ("stub-engine",)
    assert inventory.declaration_digest == "abc"


def test_an_inventory_declaring_nothing_has_no_digest() -> None:
    inventory = parse_inventory(
        {**INVENTORY, "declared_distributions": [], "declaration_digest": None}
    )

    assert inventory.declared_distributions == ()
    assert inventory.declaration_digest is None


@pytest.mark.parametrize(
    ("broken", "named"),
    [
        ({"protocol": "1"}, "protocol"),
        ({"protocol": True}, "protocol"),
        ({"osprey": None}, "osprey"),
        ({"engines": []}, "engines"),
        ({"engines": {"stub": {"distribution": "d", "version": "1"}}}, "module"),
        ({"registrants": {"stub": "d"}}, "registrants"),
        ({"declaration_digest": 3}, "declaration_digest"),
    ],
)
def test_a_malformed_inventory_is_refused(broken: dict[str, Any], named: str) -> None:
    with pytest.raises(ValueError, match=named):
        parse_inventory({**INVENTORY, **broken})
