"""The one lookup of a simulation engine: by name, in process or on a bound route.

Every reader that needs an engine plug-in asks :func:`lookup_engine`; no other
module reads the :data:`~osprey_connectors.simulation.engines.ENGINE_GROUP`
entry points. With no route bound, a lookup reads the entry points of this
Python at call time, so what is installed now — and what a test serves in
its place — is what is found. Inside ``with engine_route(route):`` a lookup
answers for the engine runtime the route names: a declared engine is a
:class:`~osprey_connectors.simulation.engine_proxy.RemoteEngine` whose calls
run in the route's engine host, an engine OSPREY bundles loads in process, and
a name only another distribution registers in this Python is not found. What
a lookup found is kept for the block, keyed by the route and the engine name,
and forgotten when the block exits, which also stops the route's engine host.

The non-loading readers (:func:`engine_module_name`, :func:`available_engines`,
:func:`engine_registrants`) state what this Python registers without importing
any engine module.

:class:`EngineInventory` is what an engine runtime says it registers, read
from its inventory JSON by :func:`parse_inventory`.

The module is pure stdlib at import time.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

from osprey_connectors.simulation.engines import ENGINE_GROUP, EnginePlugin

if TYPE_CHECKING:
    from osprey_connectors.simulation.engine_proxy import EngineHostSession

__all__ = [
    "OSPREY_DISTRIBUTIONS",
    "EngineEntry",
    "EngineInventory",
    "EngineRoute",
    "available_engines",
    "bound_route",
    "engine_module_name",
    "engine_registrants",
    "engine_route",
    "lookup_engine",
    "parse_inventory",
    "routed_engines",
]

#: The distributions that make up OSPREY: an engine one of them registers is
#: bundled, and loads in process on any route.
OSPREY_DISTRIBUTIONS = frozenset({"osprey-framework", "osprey-connectors", "osprey-facility"})


@dataclass(frozen=True)
class EngineEntry:
    """One engine an engine runtime registers.

    Attributes:
        name: The engine name, a model record's ``engine``.
        distribution: The distribution whose entry point registers it.
        version: That distribution's version.
        module: The module the entry point names.
    """

    name: str
    distribution: str
    version: str
    module: str


@dataclass(frozen=True)
class EngineInventory:
    """What an engine runtime registers, as its inventory states it.

    Attributes:
        protocol: The engine-host protocol the runtime speaks.
        osprey: The OSPREY version installed in the runtime.
        connectors: The ``osprey-connectors`` version installed in the runtime.
        engines: Every registered engine, by name.
        names: Each engine's public names, by engine name.
        values: Each engine's stated values (``deckless_start_values``, ...),
            by engine name.
        registrants: Every distribution registering each engine name.
        declared_distributions: The distributions the deployment's engine
            declaration installed.
        declaration_digest: The digest of that declaration; ``None`` when
            nothing is declared.
    """

    protocol: int
    osprey: str
    connectors: str
    engines: Mapping[str, EngineEntry]
    names: Mapping[str, tuple[str, ...]]
    values: Mapping[str, Mapping[str, object]]
    registrants: Mapping[str, tuple[str, ...]]
    declared_distributions: tuple[str, ...]
    declaration_digest: str | None


def _field(data: Mapping[str, object], key: str, kind: type, where: str) -> object:
    value = data.get(key)
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ValueError(f"{where}: `{key}` is not a {kind.__name__}")
    return value


def _strings(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{where} is not a list of strings")
    return tuple(cast("list[str]", value))


def _mapping(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{where} is not a mapping")
    return cast("Mapping[str, object]", value)


def parse_inventory(data: Mapping[str, object]) -> EngineInventory:
    """Read an engine runtime's inventory JSON.

    Args:
        data: The decoded inventory: ``protocol``, ``osprey``, ``connectors``,
            ``engines`` (``{name: {distribution, version, module, names,
            values}}``), ``registrants``, ``declared_distributions`` and
            ``declaration_digest``.

    Returns:
        The inventory.

    Raises:
        ValueError: A field is missing or of the wrong type.
    """
    where = "engine inventory"
    data = _mapping(data, where)
    protocol = cast("int", _field(data, "protocol", int, where))
    osprey = cast("str", _field(data, "osprey", str, where))
    connectors = cast("str", _field(data, "connectors", str, where))
    engines: dict[str, EngineEntry] = {}
    names: dict[str, tuple[str, ...]] = {}
    values: dict[str, Mapping[str, object]] = {}
    for name, raw in _mapping(data.get("engines"), f"{where}: `engines`").items():
        at = f"{where}: engine `{name}`"
        entry = _mapping(raw, at)
        engines[name] = EngineEntry(
            name,
            cast("str", _field(entry, "distribution", str, at)),
            cast("str", _field(entry, "version", str, at)),
            cast("str", _field(entry, "module", str, at)),
        )
        names[name] = _strings(entry.get("names", []), f"{at}: `names`")
        values[name] = MappingProxyType(dict(_mapping(entry.get("values", {}), f"{at}: `values`")))
    registrants = {
        name: _strings(found, f"{where}: `registrants.{name}`")
        for name, found in _mapping(data.get("registrants", {}), f"{where}: `registrants`").items()
    }
    digest = data.get("declaration_digest")
    if digest is not None and not isinstance(digest, str):
        raise ValueError(f"{where}: `declaration_digest` is not a string or null")
    return EngineInventory(
        protocol=protocol,
        osprey=osprey,
        connectors=connectors,
        engines=MappingProxyType(engines),
        names=MappingProxyType(names),
        values=MappingProxyType(values),
        registrants=MappingProxyType(registrants),
        declared_distributions=_strings(
            data.get("declared_distributions", []), f"{where}: `declared_distributions`"
        ),
        declaration_digest=digest,
    )


@dataclass(frozen=True, eq=False)
class EngineRoute:
    """Where engine calls go while the route is bound: one engine runtime.

    Two routes are the same route only when they are the same object; memos
    key on :attr:`key`.

    Attributes:
        key: The route's identity: the image reference and the declaration
            digest.
        image: The image the engine runtime runs.
        inventory: The engines the image registers.
        declared: Each declared engine name, with the distribution declaring it.
        declared_packages: What the declaration installs, for messages.
        mounts: The facility roots, mounted read-only at the same absolute path.
        launcher: The argv that starts the route's engine host.
    """

    key: str
    image: str
    inventory: EngineInventory
    declared: Mapping[str, str]
    declared_packages: tuple[str, ...]
    mounts: tuple[Path, ...]
    launcher: Callable[[EngineRoute], list[str]]


_lock = threading.Lock()
_bound: EngineRoute | None = None
#: What a lookup found while a route is bound, by (route key, engine name).
_found: dict[tuple[str, str], EnginePlugin | None] = {}
#: The engine host session of each bound route, by route key.
_sessions: dict[str, EngineHostSession] = {}


def bound_route() -> EngineRoute | None:
    """The route engine calls go to now; ``None`` when no route is bound."""
    return _bound


@contextmanager
def engine_route(route: EngineRoute | None) -> Iterator[None]:
    """Send engine lookups to ``route`` for the block.

    ``None`` binds no route: lookups inside the block read this Python, as
    they do outside any block. On exit the previous binding is restored and
    every lookup kept for ``route`` is forgotten.

    Args:
        route: The route to bind, or ``None``.
    """
    global _bound
    with _lock:
        previous, _bound = _bound, route
    try:
        yield
    finally:
        session = None
        with _lock:
            _bound = previous
            if route is not None and (previous is None or previous.key != route.key):
                for key in [key for key in _found if key[0] == route.key]:
                    del _found[key]
                session = _sessions.pop(route.key, None)
        if session is not None:
            session.stop()


def _registered() -> metadata.EntryPoints:
    """This Python's engine entry points, read now."""
    return metadata.entry_points(group=ENGINE_GROUP)


def _in_process(name: str) -> EnginePlugin | None:
    engines = _registered()
    if name not in engines.names:
        return None
    return cast("EnginePlugin", engines[name].load())


def _bundled(name: str) -> EnginePlugin | None:
    """The engine OSPREY registers as ``name`` in this Python, loaded."""
    for entry in _registered():
        if entry.name == name and _distribution(entry) in OSPREY_DISTRIBUTIONS:
            return cast("EnginePlugin", entry.load())
    return None


def _on_route(route: EngineRoute, name: str) -> EnginePlugin | None:
    if name in route.declared and name in route.inventory.engines:
        from osprey_connectors.simulation.engine_proxy import EngineHostSession, RemoteEngine

        with _lock:
            session = _sessions.get(route.key)
            if session is None:
                session = EngineHostSession(route)
                if _bound is route:
                    _sessions[route.key] = session
        return cast("EnginePlugin", RemoteEngine(route, name, session))
    return _bundled(name)


def routed_engines(route: EngineRoute) -> dict[str, str]:
    """Every engine a lookup finds on ``route``, with the distribution registering it.

    The engines OSPREY bundles in this Python, and the declared engines the
    route's image registers. No engine module is imported.

    Args:
        route: The route.

    Returns:
        ``{engine name: distribution}``, sorted by name.
    """
    found = {
        entry.name: _distribution(entry)
        for entry in reversed(list(_registered()))
        if _distribution(entry) in OSPREY_DISTRIBUTIONS
    }
    found.update(
        {
            name: distribution
            for name, distribution in route.declared.items()
            if name in route.inventory.engines
        }
    )
    return dict(sorted(found.items()))


def lookup_engine(name: str) -> EnginePlugin | None:
    """The engine plug-in registered as ``name``.

    With no route bound, this Python's entry points are read at call time and
    the plug-in is loaded in process. While a route is bound, the answer is
    the route's and is kept until the route's block exits: a name the route
    declares and its image registers is a
    :class:`~osprey_connectors.simulation.engine_proxy.RemoteEngine`; a name
    OSPREY registers in this Python loads in process; any other name — one
    only another distribution registers here included — is not found.

    Args:
        name: The engine name, a model record's ``engine``.

    Returns:
        The plug-in; ``None`` when nothing is registered as ``name``.
    """
    route = _bound
    if route is None:
        return _in_process(name)
    key = (route.key, name)
    with _lock:
        if key in _found:
            return _found[key]
    found = _on_route(route, name)
    with _lock:
        if _bound is route:
            _found.setdefault(key, found)
    return found


def _distribution(entry: metadata.EntryPoint) -> str:
    dist = entry.dist
    return str(dist.name) if dist is not None else ""


def engine_module_name(name: str) -> str | None:
    """The module the engine registered as ``name`` lives in, not imported.

    Args:
        name: The engine name.

    Returns:
        The module's dotted name; ``None`` when nothing is registered as ``name``.
    """
    engines = _registered()
    if name not in engines.names:
        return None
    return engines[name].module


def available_engines() -> dict[str, str]:
    """Every engine this Python registers, with the distribution registering it.

    Where two distributions register one name, the one the lookup loads is
    named. No engine module is imported.

    Returns:
        ``{engine name: distribution}``, sorted by name.
    """
    return {name: registrants[0] for name, registrants in engine_registrants().items()}


def engine_registrants() -> dict[str, tuple[str, ...]]:
    """Every distribution registering each engine name in this Python.

    No engine module is imported.

    Returns:
        ``{engine name: (distribution, ...)}``, names sorted and each tuple in
        entry-point order without repeats.
    """
    found: dict[str, list[str]] = {}
    for entry in _registered():
        registrants = found.setdefault(entry.name, [])
        dist = _distribution(entry)
        if dist not in registrants:
            registrants.append(dist)
    return {name: tuple(found[name]) for name in sorted(found)}
