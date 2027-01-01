"""An engine served through the engine host builds and renders what it builds in process.

``tests/fixtures/engines/full_hook`` is an installable engine distribution
stating every name of the engine contract over the bundled pyat engine. The
measured tree, with SR on that engine, is built and rendered twice from one
machine root: once with no engine route bound, the plug-in loaded in this
Python; once on a route declaring it, every call crossing to an engine host
this Python starts as a subprocess (the local-subprocess launcher). The
facility file and every view file are the same bytes, and every hook the
build and the views use is proven to have crossed to the host. A render on a
route never reuses a view written off it. The build's stops on an engine's
word — an element the deck holds twice, from ``locate`` and from
``start_values``; an input block ``describe_input`` refuses; a model
``error_variables`` refuses — say the same on both sides.
"""

from __future__ import annotations

import copy
import importlib
import json
import shutil
import subprocess
import sys
import textwrap
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from osprey import repo_layout
from osprey.apps.sdk.testing import model, write_tree
from osprey_connectors.simulation import engine_proxy
from osprey_connectors.simulation.engine_runtime import (
    EngineRoute,
    bound_route,
    engine_route,
    lookup_engine,
    parse_inventory,
)
from osprey_connectors.simulation.engines import ENGINE_GROUP, OPTIONAL_NAMES, EnginePlugin
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._fixture_kind import read_entry_points_afresh
from tests.facility._pyaml_trees import measured_tree, with_correctors, with_rf
from tests.facility._synthetic_trees import wiring_record

pytestmark = pytest.mark.usefixtures("entry_points_read_afresh")

PACKAGE = Path(__file__).resolve().parents[1] / "fixtures" / "engines" / "full_hook"
MODULE = "full_hook_engine"
ENGINE = "full_hook"
DISTRIBUTION = "full-hook-engine"

#: The table SR's settings name beside its deck, carried into the simulator view.
TABLE = "sr_table.txt"

#: The hooks a build and render of the parity tree call on SR's engine.
BUILD_HOOKS = frozenset(
    {
        "locate",
        "prepare",
        "start_values",
        "describe",
        "describe_input",
        "error_variables",
        "scenario_stops",
        "served_settings",
        "polynomial_kicks",
        "steered_planes",
    }
)

#: The hooks of those the views call, after the build.
RENDER_HOOKS = frozenset({"served_settings", "polynomial_kicks", "describe"})


# -- the engine installed, in this Python and in the host ----------------------------


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The fixture distribution installed with its entry points, on this Python's path."""
    root = tmp_path_factory.mktemp("full-hook-site")
    shutil.copytree(PACKAGE / "src" / MODULE, root / MODULE)
    project = tomllib.loads((PACKAGE / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    info = root / f"{MODULE}-{project['version']}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {project['name']}\nVersion: {project['version']}\n",
        encoding="utf-8",
    )
    registered = project["entry-points"][ENGINE_GROUP]
    lines = [f"[{ENGINE_GROUP}]", *(f"{n} = {v}" for n, v in registered.items())]
    (info / "entry_points.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(root))
        read_entry_points_afresh()
        yield root
    for name in [m for m in sys.modules if m.startswith(MODULE)]:
        del sys.modules[name]
    read_entry_points_afresh()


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
    """What the host reports it serves."""
    done = subprocess.run(
        _host_argv(site, "--inventory"), capture_output=True, text=True, timeout=120, check=True
    )
    found: dict[str, Any] = json.loads(done.stdout)
    return found


def _route(site: Path, inventory: dict[str, Any], key: str) -> EngineRoute:
    return EngineRoute(
        key=key,
        image="va-image:full-hook",
        inventory=parse_inventory(inventory),
        declared={ENGINE: DISTRIBUTION},
        declared_packages=("./engines/full_hook",),
        mounts=(),
        launcher=lambda route: _host_argv(site, "--serve"),
    )


@dataclass
class Spy:
    """Every ``(engine, function)`` the engine host was asked, in order."""

    calls: list[tuple[str, str]]

    def hooks(self, start: int = 0) -> set[str]:
        return {fn for engine, fn in self.calls[start:] if engine == ENGINE}


def _spy(patch: pytest.MonkeyPatch) -> Spy:
    spy = Spy([])
    real = engine_proxy.EngineHostSession.call

    def call(self: Any, engine: str, fn: str, args: Any, kwargs: Any) -> object:
        spy.calls.append((engine, fn))
        return real(self, engine, fn, args, kwargs)

    patch.setattr(engine_proxy.EngineHostSession, "call", call)
    return spy


# -- the tree --------------------------------------------------------------------------


def parity_tree() -> dict[str, Any]:
    """The measured tree with SR on the fixture engine, reaching each build-time hook.

    SR carries a table beside its deck, takes LINE's x reading as an input,
    and a scenario names an error on it; its correctors make the pyAML view
    ask for polynomial kicks. LINE stays on pyat.
    """
    tree = with_correctors(with_rf(measured_tree()))
    sr = model(tree, "SR")
    sr["engine"] = ENGINE
    sr["settings"] = {ENGINE: {"tables": [TABLE]}}
    sr["inputs"] = [{"address": "LBPM:X", "engine": {"signal": "shot"}}]
    tree[str(Path(sr["deck"]).parent / TABLE)] = "turn gain\n1 1.0\n"
    tree["simulation/scenarios/drift.yaml"] = {
        "errors": {"channels": {"BPM1:X": {"offset": 0.0001}}}
    }
    return tree


def _facility(root: Path, tree: dict[str, Any]) -> Path:
    return write_tree(root / repo_layout.entry("facility").path, copy.deepcopy(tree))


def _build(facility_dir: Path) -> Any:
    from osprey_facility.build import build_facility

    return build_facility(facility_dir, project_name="demo", extra_checks=FRAMEWORK_CHECKS)


def _render(
    document: Any, facility_dir: Path, render_dir: Path, views_written: dict[Any, Any]
) -> None:
    from osprey.facility.views.outputs import render_facility_outputs
    from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG

    render_dir.mkdir(parents=True)
    render_facility_outputs(
        render_dir,
        document,
        IN_PROCESS_RENDER_CONFIG,
        facility_dir,
        omitted_reported=set(),
        views_written=views_written,
    )


def _files(render_dir: Path) -> dict[str, bytes]:
    return {
        path.relative_to(render_dir).as_posix(): path.read_bytes()
        for path in sorted(render_dir.rglob("*"))
        if path.is_file()
    }


@dataclass
class Legs:
    """The parity tree built and rendered off the route, then on it."""

    in_process: dict[str, bytes]
    routed: dict[str, bytes]
    in_process_calls: list[tuple[str, str]]
    spy: Spy
    render_start: int


@pytest.fixture(scope="module")
def legs(site: Path, inventory: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Legs:
    """Both legs from one machine root, the two renders sharing one view memo."""
    root = tmp_path_factory.mktemp("full-hook-parity")
    facility_dir = _facility(root, parity_tree())
    views_written: dict[Any, Any] = {}
    with pytest.MonkeyPatch.context() as patch:
        spy = _spy(patch)
        _render(_build(facility_dir), facility_dir, root / "in_process", views_written)
        in_process_calls = list(spy.calls)
        with engine_route(_route(site, inventory, "image@sha256:parity")):
            document = _build(facility_dir)
            render_start = len(spy.calls)
            _render(document, facility_dir, root / "routed", views_written)
    return Legs(
        _files(root / "in_process"),
        _files(root / "routed"),
        in_process_calls,
        spy,
        render_start,
    )


# -- the engine states the whole contract ----------------------------------------------


def test_the_fixture_engine_states_every_name_of_the_contract(site: Path) -> None:  # noqa: ARG001
    plugin = lookup_engine(ENGINE)

    assert isinstance(plugin, EnginePlugin)
    assert [name for name in OPTIONAL_NAMES if not hasattr(plugin, name)] == []


def test_the_host_serves_every_name_the_engine_states(inventory: dict[str, Any]) -> None:
    served = inventory["engines"][ENGINE]

    assert served["distribution"] == DISTRIBUTION
    assert set(OPTIONAL_NAMES) <= set(served["names"])
    assert {"locate", "prepare", "start_values", "describe", "build"} <= set(served["names"])


# -- the build and the views -----------------------------------------------------------


def test_the_build_and_every_view_are_the_same_bytes_on_the_route(legs: Legs) -> None:
    assert "facility.json" in legs.in_process
    assert any(name.startswith("data/simulator/") for name in legs.in_process)
    assert any(name.startswith("data/pyaml/") for name in legs.in_process)
    assert sorted(legs.routed) == sorted(legs.in_process)
    differing = [name for name in legs.in_process if legs.routed[name] != legs.in_process[name]]
    assert differing == []


def test_the_table_the_settings_name_is_carried_through_the_hosts_callback(legs: Legs) -> None:
    carried = [name for name in legs.routed if name.endswith(f"SR.{TABLE}")]

    assert carried, sorted(legs.routed)
    assert legs.routed[carried[0]] == b"turn gain\n1 1.0\n"


def test_the_in_process_build_asks_no_host(legs: Legs) -> None:
    assert legs.in_process_calls == []


def test_every_hook_the_build_uses_crossed_to_the_host(legs: Legs) -> None:
    assert BUILD_HOOKS <= legs.spy.hooks()
    # The bundled engine stays in process on the route.
    assert {engine for engine, _ in legs.spy.calls} == {ENGINE}


def test_a_render_on_the_route_writes_its_own_views(legs: Legs) -> None:
    """The view memo the in-process render filled is not reused by the render on the route."""
    assert RENDER_HOOKS <= legs.spy.hooks(legs.render_start)


def test_each_route_block_looks_the_engine_up_afresh(site: Path, inventory: dict[str, Any]) -> None:
    route = _route(site, inventory, "image@sha256:lookup")
    with engine_route(route):
        first = lookup_engine(ENGINE)
        assert lookup_engine(ENGINE) is first
        assert bound_route() is route
    with engine_route(route):
        second = lookup_engine(ENGINE)

    assert isinstance(first, engine_proxy.RemoteEngine)
    assert isinstance(second, engine_proxy.RemoteEngine)
    assert second is not first
    assert not isinstance(lookup_engine(ENGINE), engine_proxy.RemoteEngine)


# -- the stops on the engine's word ----------------------------------------------------


@dataclass
class Stop:
    kind: str
    record_kind: str
    record_id: str
    detail: str
    line: str


def _stops(facility_dir: Path) -> list[Stop]:
    from osprey_facility.build import LATER_STAGES
    from osprey_facility.validate import run_stages

    report = run_stages(
        facility_dir, project_name="demo", later=LATER_STAGES, extra_checks=FRAMEWORK_CHECKS
    )
    assert not report.ok
    return [
        Stop(e.kind, e.record_kind, e.record_id, e.detail, e.format_message())
        for e in report.errors
    ]


def _both(
    site: Path, inventory: dict[str, Any], tmp_path: Path, tree: dict[str, Any]
) -> tuple[list[Stop], list[Stop]]:
    facility_dir = _facility(tmp_path, tree)
    in_process = _stops(facility_dir)
    with engine_route(_route(site, inventory, f"image@sha256:{tmp_path.name}")):
        routed = _stops(facility_dir)
    return in_process, routed


def test_an_element_the_engine_holds_twice_is_the_same_wiring_conflict(
    site: Path, inventory: dict[str, Any], tmp_path: Path
) -> None:
    repeated: str = importlib.import_module(MODULE).REPEATED
    tree = parity_tree()
    qd = wiring_record(tree, "SR", "QD:SP")
    qd["element"] = repeated
    in_process, routed = _both(site, inventory, tmp_path, tree)

    conflicts = [stop for stop in in_process if stop.kind == "wiring-conflict"]
    assert conflicts, [stop.line for stop in in_process]
    assert all(f"element {repeated} appears 2 times" in stop.detail for stop in conflicts)
    assert [stop.line for stop in routed] == [stop.line for stop in in_process]


def test_an_input_block_the_engine_refuses_stops_the_build_on_both_sides(
    site: Path, inventory: dict[str, Any], tmp_path: Path
) -> None:
    tree = parity_tree()
    model(tree, "SR")["inputs"] = [{"address": "LBPM:X", "engine": {"role": "shot"}}]
    in_process, routed = _both(site, inventory, tmp_path, tree)

    text = "input LBPM:X names no signal: engine block {'role': 'shot'}"
    for stops in (in_process, routed):
        (stop,) = stops
        assert (stop.kind, stop.record_kind, stop.record_id) == ("engine-invalid", "model", "SR")
        assert "input `LBPM:X`: " in stop.detail and text in stop.detail
    assert in_process[0].detail == f"input `LBPM:X`: {text}"


def test_a_model_whose_errors_the_engine_refuses_stops_the_build_on_both_sides(
    site: Path, inventory: dict[str, Any], tmp_path: Path
) -> None:
    text = "the full_hook engine declares no errors for this model"
    tree = parity_tree()
    model(tree, "SR")["settings"][ENGINE]["refuse_errors"] = text
    in_process, routed = _both(site, inventory, tmp_path, tree)

    for stops in (in_process, routed):
        assert stops, "the refused model stops the build"
        assert all(stop.kind == "engine-invalid" for stop in stops)
        assert any(text in stop.detail for stop in stops)
    assert [(s.kind, s.record_kind, s.record_id) for s in routed] == [
        (s.kind, s.record_kind, s.record_id) for s in in_process
    ]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a plain ValueError crosses back as an _EngineHostError whose text is prefixed "
        "with the engine call and carries the host's traceback, so a refusal's stop "
        "line on the route is not the in-process line"
    ),
)
def test_a_refusal_by_plain_value_error_is_the_same_line_on_both_sides(
    site: Path, inventory: dict[str, Any], tmp_path: Path
) -> None:
    tree = parity_tree()
    model(tree, "SR")["inputs"] = [{"address": "LBPM:X", "engine": {"role": "shot"}}]
    in_process, routed = _both(site, inventory, tmp_path, tree)

    assert [stop.line for stop in routed] == [stop.line for stop in in_process]
