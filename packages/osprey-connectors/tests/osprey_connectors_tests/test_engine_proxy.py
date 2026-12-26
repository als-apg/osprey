"""A declared engine on a bound route answers as a module whose calls run in the host.

:func:`lookup_engine` on a bound route answers a declared engine with a
:class:`RemoteEngine` whose attributes are exactly the inventory's names; its
calls cross to one engine host per route, started by the first call and
stopped at the block's exit. Errors come back as one class carrying every
base their memberships state, with their attributes. A bundled engine loads
in process; a name only another distribution registers in this Python is not
found, and wiring's ``engine-missing`` names what is available and declared.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from importlib import metadata
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from osprey_connectors.simulation import engine_runtime
from osprey_connectors.simulation.engine_proxy import (
    EngineHostSession,
    RemoteEngine,
    _EngineHostError,
    _rebuild_error,
    _RemoteRefusal,
    _RemoteSolveError,
)
from osprey_connectors.simulation.engine_runtime import (
    EngineRoute,
    engine_route,
    lookup_engine,
    parse_inventory,
    routed_engines,
)
from osprey_connectors.simulation.engines import (
    ENGINE_GROUP,
    EnginePlugin,
    FacilityDefectError,
    PrepareContractError,
    PreparedFacts,
)

ENGINE = "pxfix"
DIST = "pxfix-engine"

#: The fixture engine: one function per outcome the proxy rebuilds.
ENGINE_SOURCE = '''
from types import SimpleNamespace

from osprey_facility.errors import FacilityBuildError

deckless_start_values = True

deck_format = "pyat"


class Refused(ValueError):
    """A refusal that is also a ValueError."""


class Diverged(RuntimeError):
    """A solve failure."""


REFUSAL_ERRORS = (Refused,)
SOLVE_ERRORS = (Diverged,)


class ElementStop(FacilityBuildError):
    """An element the deck holds other than once, as the bundled pyat engine states it."""

    def __init__(self, element, count, record_id):
        super().__init__(
            "engine-invalid",
            record_id,
            ["deck.lat"],
            "give the element a unique name in the deck",
            record_kind="device",
            detail=f"element {element} appears {count} times in the deck",
        )
        self.element = element
        self.count = count


def locate(deck, element, *, model=None):
    print("noise from locate")
    return (deck, element, model)


def prepare(deck, settings, *, model=None):
    if settings == "broken":
        return SimpleNamespace(solve="periodic")
    return SimpleNamespace(solve="periodic", length_m=196)


def start_values(deck, wiring, settings, *, readbacks=None, value_types=None, shapes=None):
    raise ElementStop("QF", 2, "QF1")


def describe(wiring_record):
    raise Refused(f"{wiring_record} is not served")


def build(model, wiring, deck, settings, active=None):
    raise Diverged("no closed orbit")


def error_variables(*args):
    raise ValueError("plain value error")


def served_settings(settings, carry):
    return {"first": carry(settings["x"]), "second": carry((1, 2))}


def error_text(exc):
    return f"pxfix says: {exc}"
'''


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An installed distribution registering ``pxfix``."""
    pytest.importorskip("osprey_facility.errors")
    root = tmp_path_factory.mktemp("engine_proxy_site")
    (root / "pxfix_engine.py").write_text(ENGINE_SOURCE)
    info = root / "pxfix_engine-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {DIST}\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(f"[{ENGINE_GROUP}]\n{ENGINE} = pxfix_engine\n")
    return root


def _host_argv(site: Path, mode: str) -> list[str]:
    """The engine host of this Python, with ``site`` first on its path."""
    program = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(site)!r})
        from osprey_connectors.simulation._engine_host import main
        sys.exit(main([{mode!r}]))
        """
    )
    return [sys.executable, "-c", program]


@pytest.fixture(scope="module")
def inventory(site: Path) -> dict[str, Any]:
    done = subprocess.run(
        _host_argv(site, "--inventory"), capture_output=True, text=True, timeout=120, check=True
    )
    found = json.loads(done.stdout)
    assert isinstance(found, dict)
    return found


def _route(site: Path, inventory: dict[str, Any], key: str = "image@sha256:1+abc") -> EngineRoute:
    return EngineRoute(
        key=key,
        image="va-image:engines",
        inventory=parse_inventory(inventory),
        declared={ENGINE: DIST},
        declared_packages=("./engines/pxfix",),
        mounts=(),
        launcher=lambda route: _host_argv(site, "--serve"),
    )


@pytest.fixture
def route(site: Path, inventory: dict[str, Any]) -> EngineRoute:
    return _route(site, inventory)


@pytest.fixture
def engine(route: EngineRoute) -> Any:
    with engine_route(route):
        plugin = lookup_engine(ENGINE)
        assert isinstance(plugin, RemoteEngine)
        yield plugin


# -- The remote engine reads as a module --------------------------------------


def test_a_declared_engine_is_a_module_stating_exactly_the_inventory_names(
    engine: Any, inventory: dict[str, Any]
) -> None:
    names = inventory["engines"][ENGINE]["names"]

    assert isinstance(engine, ModuleType)
    assert isinstance(engine, EnginePlugin)
    assert {n for n in vars(engine) if not n.startswith("_")} == set(names)
    assert getattr(engine, "response_matrix", None) is None
    assert engine.deckless_start_values is True
    assert engine.deck_format == "pyat"
    assert engine.REFUSAL_ERRORS == (_RemoteRefusal,)
    assert engine.SOLVE_ERRORS == (_RemoteSolveError,)


def test_the_lookup_on_a_route_is_kept_for_the_block(route: EngineRoute) -> None:
    with engine_route(route):
        assert lookup_engine(ENGINE) is lookup_engine(ENGINE)


def test_a_call_runs_in_the_host_and_returns_its_value(engine: Any) -> None:
    assert engine.locate(Path("/decks/ring.lat"), "QF", model="ring") == (
        Path("/decks/ring.lat"),
        "QF",
        "ring",
    )


def test_prepare_returns_the_prepared_facts(engine: Any) -> None:
    facts = engine.prepare(Path("deck.lat"), None, model="ring")

    assert facts == PreparedFacts(solve="periodic", length_m=196.0)
    assert facts.length_m == 196.0


def test_a_callable_argument_is_called_back_here(engine: Any) -> None:
    seen: list[object] = []

    def carry(value: object) -> object:
        seen.append(value)
        return ("a", "b") if isinstance(value, tuple) else value * 10  # type: ignore[operator]

    assert engine.served_settings({"x": 5}, carry) == {"first": 50, "second": ("a", "b")}
    assert seen == [5, (1, 2)]


def test_a_callback_that_raises_raises_its_own_error_here(engine: Any) -> None:
    def carry(value: object) -> object:
        raise KeyError(f"caller side: {value}")

    with pytest.raises(KeyError, match="caller side"):
        engine.served_settings({"x": 5}, carry)
    # The host keeps serving.
    assert engine.locate("d", "e") == ("d", "e", None)


# -- Errors are rebuilt from their memberships ---------------------------------


def test_a_refusal_that_is_a_value_error_is_caught_by_except_value_error(engine: Any) -> None:
    try:
        engine.describe("BPM1")
    except ValueError as caught:
        refusal = caught
    else:
        pytest.fail("the refusal did not raise")

    assert isinstance(refusal, _RemoteRefusal)
    assert isinstance(refusal, engine.REFUSAL_ERRORS)
    assert not isinstance(refusal, _EngineHostError)
    assert str(refusal) == "BPM1 is not served"
    assert engine.error_text(refusal) == "pxfix says: BPM1 is not served"
    assert type(refusal).__name__ == "Refused"


def test_a_plain_value_error_is_an_engine_host_error_and_a_value_error(engine: Any) -> None:
    with pytest.raises(ValueError, match="plain value error") as caught:
        engine.error_variables("deck")

    error = caught.value
    assert isinstance(error, _EngineHostError)
    assert isinstance(error, RuntimeError)
    assert not isinstance(error, _RemoteRefusal | _RemoteSolveError | FacilityDefectError)
    assert "Traceback" in str(error) and "in error_variables" in str(error)


def test_a_solve_failure_is_the_proxy_solve_error(engine: Any) -> None:
    with pytest.raises(_RemoteSolveError, match="no closed orbit") as caught:
        engine.build("m", {}, "deck", {})

    assert isinstance(caught.value, engine.SOLVE_ERRORS)
    assert not isinstance(caught.value, ValueError)


def test_an_element_stop_keeps_its_fields_and_element_and_count(engine: Any) -> None:
    from osprey_facility.errors import FacilityBuildError

    with pytest.raises(FacilityBuildError) as caught:
        engine.start_values("deck", {}, None)

    stop = caught.value
    expected = FacilityBuildError(
        "engine-invalid",
        "QF1",
        ["deck.lat"],
        "give the element a unique name in the deck",
        record_kind="device",
        detail="element QF appears 2 times in the deck",
    )
    assert isinstance(stop, FacilityDefectError)
    assert (
        stop.kind,
        stop.record_id,
        stop.sources,
        stop.remedy,
        stop.record_kind,
        stop.detail,
    ) == (
        expected.kind,
        expected.record_id,
        expected.sources,
        expected.remedy,
        expected.record_kind,
        expected.detail,
    )
    assert str(stop) == str(expected)
    assert stop.element == "QF"  # type: ignore[attr-defined]
    assert stop.count == 2  # type: ignore[attr-defined]


def test_a_prepare_without_length_is_a_prepare_contract_error(engine: Any) -> None:
    with pytest.raises(PrepareContractError) as caught:
        engine.prepare(Path("deck.lat"), "broken", model="ring")

    error = caught.value
    assert (error.engine, error.model, error.field, error.reason) == (
        ENGINE,
        "ring",
        "length_m",
        "no `length_m`",
    )


def test_a_declared_engine_whose_prepare_lacks_length_stops_engine_invalid(
    route: EngineRoute, tmp_path: Path
) -> None:
    from osprey_facility import compute

    model = {"name": "ring", "engine": ENGINE, "deck": "deck.lat", "settings": "broken"}
    run = compute._Run(document={"models": [model]}, facility_dir=tmp_path, fixes=[])
    with engine_route(route):
        decks = compute._prepare_decks(run)

    assert decks == {}
    assert [(e.kind, e.record_id) for e in run.errors] == [("engine-invalid", "ring")]
    assert "length_m" in run.errors[0].detail


def test_a_rebuilt_class_is_one_class_per_remote_class_and_memberships() -> None:
    body = {"class": "pkg.Refused", "is": ["refusal", "value"], "attrs": {}, "text": "no"}

    first = _rebuild_error(body, engine="e", fn="describe")
    second = _rebuild_error(body, engine="e", fn="describe")

    assert type(first) is type(second)
    assert type(first).__module__ == "pkg"


def test_every_transported_attribute_is_set_on_the_instance() -> None:
    body = {
        "class": "pkg.Odd",
        "is": [],
        "attrs": {"where": {"$tuple": ["QF", 3]}, "count": 2},
        "text": "odd",
        "error_text": "engine says odd",
        "traceback": "Traceback (most recent call last):\n  pkg.Odd: odd\n",
    }

    error = _rebuild_error(body, engine="e", fn="locate")

    assert isinstance(error, _EngineHostError) and not isinstance(error, ValueError)
    assert error.where == ("QF", 3)  # type: ignore[attr-defined]
    assert error.count == 2  # type: ignore[attr-defined]
    assert error.remote_traceback == body["traceback"]  # type: ignore[attr-defined]
    assert "pkg.Odd: odd" in str(error)


def test_without_osprey_facility_a_build_stop_is_a_facility_defect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "osprey_facility.errors", None)
    body = {
        "class": "osprey_facility.errors.FacilityBuildError",
        "is": ["facility_build", "facility_defect", "value"],
        "attrs": {"kind": "engine-invalid"},
        "text": "stop",
    }

    error = _rebuild_error(body, engine="e", fn="start_values")

    assert isinstance(error, FacilityDefectError)
    assert isinstance(error, ValueError)
    assert error.kind == "engine-invalid"  # type: ignore[attr-defined]


# -- One host per route, stopped at block exit ---------------------------------


def test_one_host_serves_the_route_and_stops_at_block_exit(route: EngineRoute) -> None:
    with engine_route(route):
        plugin = lookup_engine(ENGINE)
        session = engine_runtime._sessions[route.key]
        assert not session.running
        plugin.locate("a", "b")  # type: ignore[union-attr]
        pid = session.pid
        plugin.locate("c", "d")  # type: ignore[union-attr]
        assert session.running and session.pid == pid
    assert not session.running
    assert route.key not in engine_runtime._sessions


def test_a_host_that_dies_is_an_engine_host_error(site: Path, inventory: dict[str, Any]) -> None:
    route = _route(site, inventory, key="dead")
    session = EngineHostSession(
        EngineRoute(
            key=route.key,
            image=route.image,
            inventory=route.inventory,
            declared=route.declared,
            declared_packages=route.declared_packages,
            mounts=(),
            launcher=lambda r: [sys.executable, "-c", "import sys; sys.stderr.write('gone')"],
        )
    )
    try:
        with pytest.raises(_EngineHostError, match="gone"):
            session.call(ENGINE, "locate", ("a", "b"), {})
    finally:
        session.stop()


# -- The lookup on a route, by who registers the name ---------------------------


def _serve(monkeypatch: pytest.MonkeyPatch, *entries: tuple[str, str, str]) -> None:
    """Make this Python's engine entry points exactly ``(name, module, dist)``."""
    found = metadata.EntryPoints(
        metadata.EntryPoint(name=name, value=module, group=ENGINE_GROUP)._for(  # type: ignore[attr-defined]
            SimpleNamespace(name=dist)
        )
        for name, module, dist in entries
    )

    def entry_points(**selection: Any) -> metadata.EntryPoints:
        return found.select(**selection) if selection else found

    monkeypatch.setattr(metadata, "entry_points", entry_points)


BUNDLED_MODULE = "osprey_connectors_tests._engine_proxy_bundled"


def test_on_a_route_a_bundled_engine_loads_in_process_and_a_foreign_one_is_not_found(
    monkeypatch: pytest.MonkeyPatch, route: EngineRoute
) -> None:
    bundled = SimpleNamespace(build=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, BUNDLED_MODULE, bundled)
    _serve(
        monkeypatch,
        ("foreign", BUNDLED_MODULE, "someone-else"),
        ("pyat", BUNDLED_MODULE, "osprey-framework"),
    )

    assert lookup_engine("foreign") is bundled
    with engine_route(route):
        assert lookup_engine("pyat") is bundled
        assert lookup_engine("foreign") is None
        assert lookup_engine("ghost") is None
        assert routed_engines(route) == {ENGINE: DIST, "pyat": "osprey-framework"}


def test_wiring_engine_missing_names_the_available_engines_and_declared_packages(
    monkeypatch: pytest.MonkeyPatch, route: EngineRoute, tmp_path: Path
) -> None:
    from osprey_facility import wiring

    monkeypatch.setitem(sys.modules, BUNDLED_MODULE, SimpleNamespace())
    _serve(
        monkeypatch,
        ("foreign", BUNDLED_MODULE, "someone-else"),
        ("pyat", BUNDLED_MODULE, "osprey-framework"),
    )
    model = {"name": "ring", "engine": "foreign"}
    with engine_route(route):
        (stop,) = wiring._fill_model(model, tmp_path, {}, {}, {}, frozenset())

    assert stop.kind == "engine-missing"
    assert "engine foreign is not registered" in stop.detail
    assert f"engines available: {ENGINE}, pyat" in stop.detail
    assert "packages declared: ./engines/pxfix" in stop.detail
