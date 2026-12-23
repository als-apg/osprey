"""The pyorbit engine served through the engine host builds and renders what it builds in process.

``tests/fixtures/pyorbit_machine`` is built and rendered twice from one
machine root: once with no engine route bound, the ``pyorbit`` plug-in loaded
in this Python; once on a route declaring it, every engine call crossing to an
engine host this Python starts as a subprocess. The facility file and every
view file are the same bytes, and the hooks the build and the views use are
proven to have crossed to the host.

Every refusal on the engine's word says the same on both sides: a path the
deck does not hold, an element the deck does not hold, an element of non-zero
length no engine models on the path, a field-map cavity whose map
``settings.pyorbit.field_maps`` does not list, a listed field map whose file
is not beside the deck, and a response kind the engine does not compute. The
connectors' route carries the engine unchanged.

``packages/osprey-pyorbit/tests/image/run.sh`` runs this module in the package
test image, where PyORBIT3 is installed. Nothing here tracks a beam, so it
runs wherever ``osprey-pyorbit`` is installed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey import repo_layout
from osprey_connectors.simulation import engine_proxy
from osprey_connectors.simulation.engine_runtime import (
    EngineRoute,
    engine_route,
    lookup_engine,
    parse_inventory,
)
from osprey_connectors.simulation.engines import record_addresses, wired_channels
from osprey_pyorbit import engine as plugin
from tests._builds import FRAMEWORK_CHECKS

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pyorbit_machine"
ENGINE = "pyorbit"
DISTRIBUTION = "osprey-pyorbit"
MODEL = "LINE"
MODELS = Path("simulation") / "models.yaml"
DECK = Path("simulation") / "decks" / "line.xdxf"
PROJECT = "pyorbit-machine"
HC1 = "LN:HC1:FIELD:SP"

#: The hooks a build and render of the fixture machine call on the engine.
BUILD_HOOKS = frozenset({"locate", "prepare", "start_values", "describe", "served_settings"})


# -- the engine host -----------------------------------------------------------------


def _host_argv(mode: str) -> list[str]:
    """The engine host of this Python, where ``osprey-pyorbit`` is installed."""
    return [sys.executable, "-m", "osprey_connectors.simulation._engine_host", mode]


@pytest.fixture(scope="module")
def inventory() -> dict[str, Any]:
    """What the host reports it serves."""
    done = subprocess.run(
        _host_argv("--inventory"), capture_output=True, text=True, timeout=120, check=True
    )
    found: dict[str, Any] = json.loads(done.stdout)
    return found


def _route(inventory: dict[str, Any], key: str) -> EngineRoute:
    return EngineRoute(
        key=key,
        image="va-image:pyorbit",
        inventory=parse_inventory(inventory),
        declared={ENGINE: DISTRIBUTION},
        declared_packages=("./packages/osprey-pyorbit",),
        mounts=(),
        launcher=lambda route: _host_argv("--serve"),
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


# -- the machine -----------------------------------------------------------------------


def _facility(root: Path) -> Path:
    facility_dir = root / repo_layout.entry("facility").path
    shutil.copytree(FIXTURE, facility_dir)
    return facility_dir


def _build(facility_dir: Path) -> Any:
    from osprey_facility.build import build_facility

    return build_facility(facility_dir, project_name=PROJECT, extra_checks=FRAMEWORK_CHECKS)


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
    """The fixture machine built and rendered off the route, then on it."""

    in_process: dict[str, bytes]
    routed: dict[str, bytes]
    in_process_calls: list[tuple[str, str]]
    spy: Spy


@pytest.fixture(scope="module")
def legs(inventory: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Legs:
    """Both legs from one machine root, the two renders sharing one view memo."""
    root = tmp_path_factory.mktemp("pyorbit-parity")
    facility_dir = _facility(root)
    views_written: dict[Any, Any] = {}
    with pytest.MonkeyPatch.context() as patch:
        spy = _spy(patch)
        _render(_build(facility_dir), facility_dir, root / "in_process", views_written)
        in_process_calls = list(spy.calls)
        with engine_route(_route(inventory, "image@sha256:pyorbit-parity")):
            assert isinstance(lookup_engine(ENGINE), engine_proxy.RemoteEngine)
            _render(_build(facility_dir), facility_dir, root / "routed", views_written)
    return Legs(_files(root / "in_process"), _files(root / "routed"), in_process_calls, spy)


# -- the build and the views -----------------------------------------------------------


def test_the_host_serves_the_pyorbit_engine(inventory: dict[str, Any]) -> None:
    served = inventory["engines"][ENGINE]

    assert served["distribution"] == DISTRIBUTION
    assert set(BUILD_HOOKS) <= set(served["names"])
    assert "response_matrix" in served["names"]


def test_the_build_and_every_view_are_the_same_bytes_on_the_route(legs: Legs) -> None:
    assert "facility.json" in legs.in_process
    assert any(name.startswith("data/simulator/") for name in legs.in_process)
    assert sorted(legs.routed) == sorted(legs.in_process)
    differing = [name for name in legs.in_process if legs.routed[name] != legs.in_process[name]]
    assert differing == []


def test_the_in_process_build_asks_no_host(legs: Legs) -> None:
    assert legs.in_process_calls == []


def test_every_hook_the_build_uses_crossed_to_the_host(legs: Legs) -> None:
    assert BUILD_HOOKS <= legs.spy.hooks()
    assert {engine for engine, _ in legs.spy.calls} == {ENGINE}


# -- the refusals on the engine's word -------------------------------------------------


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
        facility_dir, project_name=PROJECT, later=LATER_STAGES, extra_checks=FRAMEWORK_CHECKS
    )
    assert not report.ok
    return [
        Stop(e.kind, e.record_kind, e.record_id, e.detail, e.format_message())
        for e in report.errors
    ]


def _edit_model(facility_dir: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    path = facility_dir / MODELS
    models = yaml.safe_load(path.read_text(encoding="utf-8"))
    (model,) = models
    edit(model)
    path.write_text(yaml.safe_dump(models, sort_keys=False), encoding="utf-8")


def _insert_on_line(facility_dir: Path, nodes: str) -> None:
    """Put ``nodes`` on LINE after its last monitor, inside its 3 m."""
    path = facility_dir / DECK
    text = path.read_text(encoding="utf-8")
    closing = "    </sequence>\n</xdxf>"
    assert closing in text
    path.write_text(text.replace(closing, nodes + closing), encoding="utf-8")


def _unknown_path(facility_dir: Path) -> None:
    _edit_model(facility_dir, lambda m: m["settings"]["pyorbit"].update(path="ELSEWHERE"))


def _unknown_element(facility_dir: Path) -> None:
    def edit(model: dict[str, Any]) -> None:
        (record,) = [w for w in model["wiring"] if "LN:BPM2:POSITION:X" in record_addresses(w)]
        record["element"] = "BPM9"

    _edit_model(facility_dir, edit)


def _unmodellable_element(facility_dir: Path) -> None:
    _insert_on_line(facility_dir, '        <node id="SOL1" len="0.1" pos="2.4" type="SOL" />\n')


_FIELD_MAP_CAVITY = """\
        <sequence id="CAV2" len="0.4" pos="2.2" type="RF">
            <attributes>
                <rfcavity amp="5.0" ampFactor="1.0" freq="350.0" phase="-30.0" />
            </attributes>
            <node id="CAV2:F" len="0.4" pos="0.2" type="RFM">
                <attributes><fieldmap fieldMapFile="cav" /></attributes>
            </node>
        </sequence>
"""


def _unlisted_field_map(facility_dir: Path) -> None:
    _insert_on_line(facility_dir, _FIELD_MAP_CAVITY)


def _missing_field_map_file(facility_dir: Path) -> None:
    _edit_model(
        facility_dir,
        lambda m: m["settings"]["pyorbit"].update(field_maps={"cav": "missing.edz"}),
    )


#: Each refusal: the edit to a copy of the machine, and the words its stop says.
REFUSALS = {
    "unknown-path": (_unknown_path, "path ELSEWHERE is not in the deck"),
    "unknown-element": (_unknown_element, "element BPM9 is not in the deck"),
    "unmodellable-element": (_unmodellable_element, "element SOL1 of type SOL"),
    "field-map-not-listed": (
        _unlisted_field_map,
        "cavity CAV2 reads field map cav, which settings key pyorbit.field_maps does not list",
    ),
    "field-map-file-missing": (
        _missing_field_map_file,
        "field map cav names file missing.edz, which does not exist beside the deck",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_a_refusal_is_the_same_stop_line_on_both_sides(
    case: str, inventory: dict[str, Any], tmp_path: Path
) -> None:
    edit, words = REFUSALS[case]
    facility_dir = _facility(tmp_path)
    edit(facility_dir)

    in_process = _stops(facility_dir)
    with pytest.MonkeyPatch.context() as patch:
        spy = _spy(patch)
        with engine_route(_route(inventory, f"image@sha256:{tmp_path.name}")):
            routed = _stops(facility_dir)

    refused = [stop for stop in in_process if words in stop.detail]
    assert refused, [stop.line for stop in in_process]
    assert all(stop.kind == "engine-invalid" for stop in refused)
    assert spy.hooks(), "the routed stops come from the host"
    assert [stop.line for stop in routed] == [stop.line for stop in in_process]


def test_a_refused_response_kind_is_the_same_refusal_on_both_sides(
    inventory: dict[str, Any],
) -> None:
    models = yaml.safe_load((FIXTURE / MODELS).read_text(encoding="utf-8"))
    (model,) = models
    wiring = [
        {**record, "direction": "write" if record["address"].endswith(":SP") else "read"}
        for record in wired_channels(model["wiring"])
    ]
    args = (str(FIXTURE / DECK), wiring, model["settings"], [HC1], {HC1: 1e-4})

    with pytest.raises(plugin.REFUSAL_ERRORS) as local:
        plugin.response_matrix(*args, kind="trajectory")
    with engine_route(_route(inventory, "image@sha256:pyorbit-refused-kind")):
        remote = lookup_engine(ENGINE)
        assert isinstance(remote, engine_proxy.RemoteEngine)
        with pytest.raises(remote.REFUSAL_ERRORS) as routed:
            remote.response_matrix(*args, kind="trajectory")

    assert "'trajectory'" in str(local.value)
    assert str(routed.value) == str(local.value)
