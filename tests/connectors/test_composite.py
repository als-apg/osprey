"""The composite over a synthetic simulator view and over the demo's."""

from __future__ import annotations

import ast
import json
import math
import os
import stat
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from lume.exceptions import ReadOnlyError
from lume.model import LUMEModel
from lume.variables import ConfigEnum, NDVariable, ScalarVariable, StrVariable, Variable

from osprey_connectors.simulation import composite as composite_module
from osprey_connectors.simulation import series
from osprey_connectors.simulation.composite import (
    _LOG_RECORD_MAX_BYTES,
    _STATUS_MAX_BYTES,
    Composite,
    WriteRefusedError,
)
from osprey_connectors.simulation.engines import ENGINE_GROUP
from osprey_connectors.simulation.view import SCHEMAS, SimulatorView, ViewSchemaError
from tests._simulator_view import view_channel
from tests.connectors._view_records import activate

if TYPE_CHECKING:
    from tests._builds import BuiltProject

REPO_ROOT = Path(__file__).resolve().parents[2]
T0 = 1_760_000_000.0
STATUS = "T:SIM:M:STATUS"


# -- a stub engine -------------------------------------------------------------


class StubModel(LUMEModel):
    """One wiring's channels: settable writes, monitor readings at a held truth."""

    def __init__(self, wiring: list[Mapping[str, Any]], active: Mapping[str, Any]) -> None:
        self.truth: dict[str, Any] = {}
        self.monitors: dict[str, dict[str, str]] = {}
        self._variables: dict[str, Variable] = {}
        self._defaults: dict[str, float] = {}
        for entry in wiring:
            address = str(entry["address"])
            if entry.get("direction") == "write":
                self._defaults[address] = float(active.get(address, entry.get("default", 0.0)))
                self._variables[address] = ScalarVariable(name=address, read_only=False)
            elif isinstance(entry.get("default"), list):
                default = np.asarray(entry["default"], dtype=np.float64)
                self._variables[address] = NDVariable(
                    name=address, shape=default.shape, read_only=True
                )
                self.truth[address] = default
            elif isinstance(entry.get("default"), str):
                self._variables[address] = StrVariable(name=address, read_only=True)
                self.truth[address] = entry["default"]
            else:
                self._variables[address] = ScalarVariable(name=address, read_only=True)
                self.truth[address] = float(entry.get("default", 0.0))
                plane = entry.get("plane") if entry.get("engine_role") == "monitor" else None
                if plane is not None and entry.get("element") is not None:
                    self.monitors.setdefault(str(entry["element"]), {})[plane] = address
                    name = f"{address}/polarity"
                    self._defaults[name] = float(active.get(name, 1.0))
                    self._variables[name] = ScalarVariable(name=name, read_only=False)
        self._defaults["knob"] = 1.0
        self._variables["knob"] = ScalarVariable(name="knob", read_only=False)
        self.inputs: dict[str, float] = {}
        self.reads = 0
        self.reset()

    @property
    def supported_variables(self) -> dict[str, Variable]:
        return self._variables

    def reset(self) -> None:
        self.inputs = dict(self._defaults)

    def _set(self, values: dict[str, Any]) -> None:
        for name, value in values.items():
            if float(value) > 100.0:
                raise ValueError(f"{name} cannot reach {value}")
            if float(value) < -100.0:
                raise RuntimeError(f"no stable solve with {name} at {value}")
        self.inputs.update({name: float(value) for name, value in values.items()})

    def _get(self, names: list[str]) -> dict[str, Any]:
        self.reads += 1
        if self.inputs.get("knob") == -1.0:
            raise RuntimeError("the solve lost the beam")
        return {name: self.inputs.get(name, self.truth.get(name)) for name in names}


def _stub_build(model, wiring, deck, settings, active=None):
    del model, deck
    if settings and settings.get("fail"):
        raise RuntimeError(settings["fail"])
    if (active or {}).get("Q1/dB1"):
        raise RuntimeError("no closed orbit")
    return StubModel(list(wiring), active or {})


def _stub_readout(model, values, t_ms):
    del t_ms
    read = dict(values)
    for element, axes in model.monitors.items():
        missing = [address for address in axes.values() if address not in values]
        if len(missing) == len(axes):
            continue
        if missing:
            raise ValueError(f"monitor {element!r} values hold no reading of {missing}")
        for address in axes.values():
            read[address] = values[address] * model.inputs[f"{address}/polarity"]
    return read


STUB = SimpleNamespace(
    build=_stub_build,
    readout=_stub_readout,
    error_text=lambda exc: " ".join(str(exc).split()),
)


@pytest.fixture(autouse=True)
def _stub_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    real = Composite._engine

    def engine(name: str) -> Any:
        return STUB if name == "stub" else real(name)

    monkeypatch.setattr(Composite, "_engine", staticmethod(engine))
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)


# -- a synthetic view ----------------------------------------------------------


def _described(role: str, plane: str | None = None) -> dict[str, Any]:
    """The description a build stamps on a wiring record."""
    return {"engine_role": role, "plane": plane, "refresh": "pass"}


def _wiring(*, waveform: bool = False) -> list[dict[str, Any]]:
    trace = [
        {"id": "7", "address": "M:TRACE", "direction": "read", "default": [0.1, 0.2, 0.3]}
        | _described("output")
    ]
    return [
        {"id": "1", "address": "M:SP", "direction": "write", "default": 2.0}
        | _described("setpoint"),
        {"id": "2", "address": "M:STUCK:SP", "direction": "write", "default": 1.0}
        | _described("setpoint"),
        {"id": "3", "address": "M:BPM:X", "direction": "read", "element": "B1"}
        | {"default": 0.25}
        | _described("monitor", "x"),
        {"id": "4", "address": "M:BPM:Y", "direction": "read", "element": "B1"}
        | {"default": -0.5}
        | _described("monitor", "y"),
        {"id": "5", "address": "M:RB", "direction": "read", "default": 4.0}
        | _described("readback"),
        {"id": "6", "address": "M:STATE", "direction": "read", "default": "OFF"}
        | _described("output"),
        *(trace if waveform else []),
    ]


def _view(
    path: Path,
    *,
    settings: Mapping[str, Any] | None = None,
    engine: str = "stub",
    scenarios: list[dict[str, Any]] | None = None,
    waveform: bool = False,
) -> Path:
    trace = [view_channel("M:TRACE", "M", value_type="waveform", shape=[3])]
    channels = [
        view_channel("M:SP", "M", role="setpoint", writable=True),
        view_channel("M:STUCK:SP", "M", role="setpoint", writable=True),
        view_channel("M:BPM:X", "M"),
        view_channel("M:BPM:Y", "M"),
        view_channel("M:RB", "M"),
        view_channel("M:STATE", "M", value_type="enum", options=["OFF", "ON"]),
        view_channel("T:SP", role="setpoint", pair="T:RB", writable=True),
        view_channel("T:RB"),
        view_channel("T:STEP:SP", role="setpoint", pair="T:STEP:RB", writable=True),
        view_channel("T:STEP:RB", value_type="int"),
        view_channel("T:NOISY"),
        view_channel(
            "T:TRACE", role="setpoint", value_type="waveform", shape=[2, 2], writable=True
        ),
        view_channel("T:LOCKED", role="setpoint"),
        *(trace if waveform else []),
    ]
    documents = {
        "simulated_models.json": {"models": ["M", "texture"]},
        "addresses.json": {
            "channels": sorted(channel["address"] for channel in channels),
            "status": [STATUS],
        },
        "variables.json": {
            "code": "T",
            "models": [
                {
                    "name": "M",
                    "engine": engine,
                    "simulated": True,
                    "settings": dict(settings or {}),
                    "deck": None,
                    "wiring": _wiring(waveform=waveform),
                },
                {
                    "name": "texture",
                    "engine": "texture",
                    "simulated": True,
                    "settings": {},
                    "deck": None,
                    "wiring": [],
                },
            ],
            "channels": sorted(channels, key=lambda channel: channel["address"]),
        },
        "behaviours.json": {
            "behaviours": {
                "T:SP": {"start": 5.0},
                "T:NOISY": {"start": 10.0, "noise": {"absolute": 0.5}},
                "M:RB": {"noise": {"absolute": 0.1}},
                "M:BPM:X": {"drift": {"amplitude": 0.01, "period_s": 600}},
                "M:BPM:Y": {"drift": {"amplitude": 0.01, "period_s": 600}},
                "T:STEP:SP": {"start": 3.0},
            }
        },
        "scenarios.json": {"scenarios": [{"name": "nominal"}, *(scenarios or [])]},
    }
    view = path / "simulator"
    view.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        (view / name).write_text(
            json.dumps({"schema": SCHEMAS[name], **document}), encoding="utf-8"
        )
    return view


def _composite(tmp_path: Path, t_s: float = T0, **view: Any) -> Composite:
    return Composite(_view(tmp_path, **view), state_dir=tmp_path / "state", clock=lambda: t_s)


# -- the variables -------------------------------------------------------------


def test_supported_variables_are_the_channels_and_the_status(tmp_path: Path) -> None:
    composite = _composite(tmp_path)
    addresses = json.loads((tmp_path / "simulator" / "addresses.json").read_text())

    assert set(composite.supported_variables) == {*addresses["channels"], *addresses["status"]}
    assert composite.get(STATUS) == "ok"
    assert composite.models == ["M"]


def test_an_opened_view_serves_as_its_path_does(tmp_path: Path) -> None:
    view = SimulatorView.open(_view(tmp_path))
    composite = Composite(view, state_dir=tmp_path / "state", clock=lambda: T0)

    assert composite.models == ["M"]
    assert composite.get(["M:RB", "T:SP"]) == _composite(tmp_path).get(["M:RB", "T:SP"])


def test_a_view_from_an_older_build_is_refused_with_rebuild(tmp_path: Path) -> None:
    view = _view(tmp_path)
    path = view / "variables.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(
        json.dumps({**document, "schema": "osprey.facility.simulator/1"}), encoding="utf-8"
    )

    with pytest.raises(ViewSchemaError, match="rebuild"):
        Composite(view, state_dir=tmp_path / "state", clock=lambda: T0)


def test_a_childs_own_variables_are_reached_through_model_get_and_set(tmp_path: Path) -> None:
    composite = _composite(tmp_path)

    assert "knob" not in composite.supported_variables
    assert "M/knob" not in composite.supported_variables
    assert composite.model_get(["M/knob"]) == {"M/knob": 1.0}
    composite.model_set({"M/knob": 3.0})
    assert composite.model_get(["M/knob"]) == {"M/knob": 3.0}
    with pytest.raises(ValueError, match="no variable"):
        composite.model_get(["M/M:SP"])
    with pytest.raises(ValueError):
        composite.get("M/knob")


def test_model_variables_lists_each_models_own_variables_at_their_start(tmp_path: Path) -> None:
    scenarios = [
        {
            "name": "flip",
            "errors": {
                "M": {"targets": {"M:BPM:Y": {"polarity": -1}}, "stated": ["channels.M:BPM:Y"]}
            },
        }
    ]
    composite = _composite(tmp_path, scenarios=scenarios)
    activate(tmp_path / "state", "flip")
    composite.model_set({"M/knob": 3.0})

    listed = composite.model_variables()

    assert list(listed) == ["M/M:BPM:X/polarity", "M/M:BPM:Y/polarity", "M/knob"]
    assert {name: start for name, (_, start) in listed.items()} == {
        "M/M:BPM:X/polarity": 1.0,
        "M/M:BPM:Y/polarity": -1.0,
        "M/knob": 1.0,
    }
    assert listed["M/knob"][0].name == "knob"


def test_a_failed_model_lists_no_variables(tmp_path: Path) -> None:
    composite = _composite(tmp_path, settings={"fail": "the deck has no stable orbit"})

    assert composite.model_variables() == {}


def _model_set_callers(path: Path) -> set[str]:
    """The functions of ``path`` that call ``model_set``, ``<module>`` at top level."""
    callers: set[str] = set()
    source = path.read_text(encoding="utf-8")
    # A call spells the name it calls (an identifier has no escape sequence),
    # and parsing every module is what the scan spends its time on.
    if "model_set" not in source:
        return callers

    def visit(node: ast.AST, scope: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                visit(child, child.name)
                continue
            if isinstance(child, ast.Call):
                func = child.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
                if name == "model_set":
                    callers.add(scope)
            visit(child, scope)

    visit(ast.parse(source), "<module>")
    return callers


COMPOSITE_SOURCE = "packages/osprey-connectors/src/osprey_connectors/simulation/composite.py"


def test_model_set_is_called_only_by_the_model_surface_and_the_rebuild() -> None:
    allowed = {"src/osprey/services/virtual_accelerator/serving/model_surface.py", COMPOSITE_SOURCE}
    callers = {
        path.relative_to(REPO_ROOT).as_posix(): found
        for root in ("src", "packages")
        for path in (REPO_ROOT / root).rglob("*.py")
        if (found := _model_set_callers(path))
    }

    assert set(callers) <= allowed
    assert callers.get(COMPOSITE_SOURCE, set()) <= {"_rebuild"}


# -- reads ---------------------------------------------------------------------


def test_a_physics_readback_is_truth_plus_motion_then_clamped(tmp_path: Path) -> None:
    composite = _composite(tmp_path)
    noise = series.keyed_normals(series.channel_key_bytes("M:RB"), np.array([round(T0 * 1000)]))

    assert composite.get("M:RB") == pytest.approx(4.0 + 0.1 * noise[0])
    assert composite.held(["M:RB"]) == {"M:RB": 4.0}


def test_a_monitor_read_on_one_plane_reads_its_partner_through_the_readout(
    tmp_path: Path,
) -> None:
    composite = _composite(tmp_path)

    both = composite.get(["M:BPM:X", "M:BPM:Y"])

    assert composite.get("M:BPM:Y") == both["M:BPM:Y"]
    assert composite.get("M:BPM:X") == both["M:BPM:X"]


def test_partner_planes_group_by_monitor_role_without_an_engine_axis(tmp_path: Path) -> None:
    view = _view(tmp_path)
    document = json.loads((view / "variables.json").read_text(encoding="utf-8"))
    monitors = [
        entry for entry in document["models"][0]["wiring"] if entry["engine_role"] == "monitor"
    ]
    composite = Composite(view, state_dir=tmp_path / "state", clock=lambda: T0)

    assert sorted(entry["plane"] for entry in monitors) == ["x", "y"]
    assert composite.get("M:BPM:Y") == composite.get(["M:BPM:X", "M:BPM:Y"])["M:BPM:Y"]


def test_a_texture_waveform_is_set_nested_and_reads_as_its_declared_array(
    tmp_path: Path,
) -> None:
    composite = _composite(tmp_path)

    composite.set({"T:TRACE": [[1, 2], [3, 4]]})

    read = composite.get("T:TRACE")
    assert isinstance(read, np.ndarray)
    assert read.shape == (2, 2)
    assert read.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert composite.held(["T:TRACE"]) == {"T:TRACE": [1.0, 2.0, 3.0, 4.0]}


def _assert_reads_as_declared(composite: Composite) -> None:
    """Every channel and status of ``composite`` reads as its variable declares it."""
    variables = composite.supported_variables
    together = composite.get(list(variables))
    for name, variable in variables.items():
        for value in (composite.get(name), together[name]):
            variable.validate_value(value, ConfigEnum.ERROR)
            if isinstance(variable, NDVariable):
                assert isinstance(value, np.ndarray), name
                assert value.dtype == variable.dtype, name
                assert value.shape == variable.shape, name


def test_every_channel_reads_as_its_variable_declares(tmp_path: Path) -> None:
    composite = _composite(tmp_path, waveform=True)
    declared = composite.supported_variables

    assert isinstance(declared["T:TRACE"], NDVariable)
    assert isinstance(declared["M:TRACE"], NDVariable)
    _assert_reads_as_declared(composite)
    assert composite.get("M:TRACE").tolist() == [0.1, 0.2, 0.3]


# -- writes --------------------------------------------------------------------


def test_a_set_reaches_the_physics_child_and_the_texture(tmp_path: Path) -> None:
    composite = _composite(tmp_path)

    composite.set({"M:SP": 7, "T:SP": 6.5})

    assert composite.held(["M:SP", "T:SP", "T:RB"]) == {"M:SP": 7.0, "T:SP": 6.5, "T:RB": 6.5}


def test_a_texture_refusal_restores_the_physics_childs_inputs(tmp_path: Path) -> None:
    composite = _composite(tmp_path)

    with pytest.raises(ValueError, match="int"):
        composite.set({"M:SP": 9.0, "T:STEP:SP": 3.5})

    assert composite.held(["M:SP", "T:STEP:SP"]) == {"M:SP": 2.0, "T:STEP:SP": 3.0}


def test_a_refusal_names_the_one_channel_it_refused(tmp_path: Path) -> None:
    composite = _composite(tmp_path)

    with pytest.raises(ValueError, match="int") as refused:
        composite.set({"M:SP": 9.0, "T:STEP:SP": 3.5})

    assert isinstance(refused.value, WriteRefusedError)
    assert refused.value.address == "T:STEP:SP"
    assert composite.held(["M:SP", "T:STEP:SP"]) == {"M:SP": 2.0, "T:STEP:SP": 3.0}


def test_a_refused_batch_of_several_channels_names_no_address(tmp_path: Path) -> None:
    composite = _composite(tmp_path)

    with pytest.raises(WriteRefusedError) as refused:
        composite.set({"T:SP": 6.5, "T:STEP:SP": 3.5})

    assert refused.value.address is None


def test_a_value_the_channel_refuses_names_its_address(tmp_path: Path) -> None:
    composite = _composite(tmp_path)

    with pytest.raises(WriteRefusedError, match="not a valid float") as refused:
        composite.set({"M:SP": "high"})

    assert refused.value.address == "M:SP"


def test_an_engine_refusal_fails_the_write_only(tmp_path: Path) -> None:
    composite = _composite(tmp_path)

    with pytest.raises(ValueError, match="cannot reach"):
        composite.set({"M:SP": 500.0})

    assert composite.held(["M:SP"]) == {"M:SP": 2.0}
    assert composite.status("M") == "ok"


def test_an_engine_raising_on_a_write_refuses_it_with_its_text(tmp_path: Path) -> None:
    composite = _composite(tmp_path)

    with pytest.raises(ValueError) as refused:
        composite.set({"M:SP": -500.0, "T:SP": 6.5})

    assert str(refused.value) == "no stable solve with M:SP at -500.0"
    assert isinstance(refused.value.__cause__, RuntimeError)
    assert composite.held(["M:SP", "T:SP"]) == {"M:SP": 2.0, "T:SP": 5.0}
    assert composite.status("M") == "ok"


def test_a_read_only_channel_and_a_status_are_refused(tmp_path: Path) -> None:
    composite = _composite(tmp_path)

    with pytest.raises(ReadOnlyError):
        composite.set({"T:LOCKED": 1.0})
    with pytest.raises(ReadOnlyError):
        composite.set({STATUS: "fine"})
    with pytest.raises(ValueError, match="not a valid float"):
        composite.set({"M:SP": "high"})


def test_an_empty_set_reaches_no_child(tmp_path: Path) -> None:
    composite = _composite(tmp_path)
    child = composite._children["M"].model
    assert child is not None
    reads = child.reads

    composite.set({})

    assert child.inputs["M:SP"] == 2.0
    assert child.reads == reads


def test_reset_returns_every_child_to_its_start(tmp_path: Path) -> None:
    composite = _composite(tmp_path)
    composite.set({"M:SP": 8.0, "T:SP": 1.0})

    composite.reset()

    assert composite.held(["M:SP", "T:SP"]) == {"M:SP": 2.0, "T:SP": 5.0}


def _banded(tmp_path: Path) -> Composite:
    """The composite with ``T:SP``, ``M:SP`` and ``T:TRACE`` each given a ``value_range``."""
    view = _view(tmp_path)
    path = view / "variables.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    bands = {"T:SP": [0.0, 10.0], "M:SP": [None, 4.0], "T:TRACE": [-1.0, 5.0]}
    for channel in document["channels"]:
        if channel["address"] in bands:
            channel["value_range"] = bands[channel["address"]]
    path.write_text(json.dumps(document), encoding="utf-8")
    return Composite(view, state_dir=tmp_path / "state", clock=lambda: T0)


@pytest.mark.parametrize(("address", "value"), [("T:SP", 30.0), ("T:SP", -1.0), ("M:SP", 8.0)])
def test_a_client_write_outside_the_band_is_refused_and_not_clamped(
    tmp_path: Path, address: str, value: float
) -> None:
    composite = _banded(tmp_path)
    before = composite.held([address])

    with pytest.raises(WriteRefusedError, match="is outside") as refused:
        composite.set({address: value})

    assert refused.value.address == address
    assert composite.held([address]) == before


@pytest.mark.parametrize(
    ("value", "refusal"),
    [
        ([[1.0, 2.0], [3.0, 9.0]], "element 3: 9.0 is outside [-1.0, 5.0]"),
        ([[-2.0, 2.0], [3.0, 4.0]], "element 0: -2.0 is outside [-1.0, 5.0]"),
        (np.array([[1.0, 6.0], [3.0, 4.0]]), "element 1: 6.0 is outside [-1.0, 5.0]"),
    ],
)
def test_a_waveform_write_with_an_element_outside_the_band_is_refused(
    tmp_path: Path, value: Any, refusal: str
) -> None:
    composite = _banded(tmp_path)
    before = composite.held(["T:TRACE"])

    with pytest.raises(WriteRefusedError) as refused:
        composite.set({"T:TRACE": value})

    assert str(refused.value) == refusal
    assert refused.value.address == "T:TRACE"
    assert composite.held(["T:TRACE"]) == before


def test_a_waveform_write_inside_the_band_is_taken(tmp_path: Path) -> None:
    composite = _banded(tmp_path)

    composite.set({"T:TRACE": [[-1.0, 0.0], [2.5, 5.0]]})

    assert composite.held(["T:TRACE"]) == {"T:TRACE": [-1.0, 0.0, 2.5, 5.0]}


def test_a_restore_puts_back_a_value_outside_the_band(tmp_path: Path) -> None:
    composite = _banded(tmp_path)

    composite.restore({"T:SP": 30.0})

    assert composite.held(["T:SP"]) == {"T:SP": 30.0}


def test_reset_rebuilds_every_child_as_an_apply_does(tmp_path: Path) -> None:
    composite = _composite(tmp_path)
    built = composite._children["M"].model
    composite.set({"M:SP": 8.0})

    composite.reset()

    rebuilt = composite._children["M"].model
    assert rebuilt is not None
    assert rebuilt is not built
    assert rebuilt.inputs["M:SP"] == 2.0


# -- a failed child ------------------------------------------------------------


def test_a_child_whose_build_raises_is_failed_and_never_raises(tmp_path: Path) -> None:
    composite = _composite(tmp_path, settings={"fail": "the deck has no stable orbit"})

    assert composite.get(STATUS) == "the deck has no stable orbit"
    assert math.isnan(composite.get("M:RB"))
    assert composite.get("M:STATE") == "OFF"
    assert composite.get("M:SP") == 2.0
    composite.set({"M:SP": 9.0})
    assert composite.get("M:SP") == 9.0
    assert composite.output_severity(["M:RB", "M:SP", "T:SP", STATUS]) == {
        "M:RB": {"condition": "udf"},
        "M:SP": {"condition": "udf"},
    }
    assert composite.get("T:SP") == 5.0


def test_a_child_whose_read_raises_fails_with_the_engine_text(tmp_path: Path) -> None:
    composite = _composite(tmp_path)
    composite.get("M:STATE")
    composite.model_set({"M/knob": -1.0})

    assert math.isnan(composite.get("M:RB"))
    assert composite.status("M") == "the solve lost the beam"
    composite.reset()
    assert composite.status("M") == "ok"


def test_an_unregistered_engine_is_a_failed_child_naming_it(tmp_path: Path) -> None:
    composite = _composite(tmp_path, engine="no-such-engine")

    assert "no-such-engine" in composite.status("M")


def test_a_long_engine_text_is_capped_in_utf8_bytes(tmp_path: Path) -> None:
    message = "Ä" * 1024
    composite = _composite(tmp_path, settings={"fail": message})

    status = composite.status("M")

    assert len(status.encode("utf-8")) <= _STATUS_MAX_BYTES
    assert status.endswith("…")
    assert message.startswith(status[:-1])


# -- the model log -------------------------------------------------------------


def test_without_a_loaded_config_no_log_file_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    _composite(tmp_path, settings={"fail": "broken"})

    assert not list(tmp_path.rglob("*.log"))


def test_the_log_appends_one_line_per_record_widened_past_the_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "build").mkdir()
    config = tmp_path / "build" / "config.yml"
    monkeypatch.setattr(composite_module, "default_config_path", lambda: str(config))
    previous = os.umask(0o022)
    try:
        _composite(tmp_path, settings={"fail": "x" * 6000})
        _composite(tmp_path, settings={"fail": "broken"})
    finally:
        os.umask(previous)
    log = tmp_path / "var" / "simulator" / "M.log"

    raw = log.read_bytes().splitlines(keepends=True)
    records = [json.loads(line) for line in raw]
    assert stat.S_IMODE(log.stat().st_mode) == 0o664
    assert [record["error"][:6] for record in records] == ["xxxxxx", "broken"]
    assert all(len(line) < _LOG_RECORD_MAX_BYTES for line in raw)
    assert {(record["instance"], record["pid"]) for record in records} == {
        ("in_process", os.getpid())
    }
    assert not (tmp_path / "var" / "simulator" / "texture.log").exists()


def test_an_event_is_appended_to_every_physics_models_log_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs = tmp_path / "var" / "simulator"
    monkeypatch.setattr(composite_module, "log_dir", lambda: logs)
    composite = _composite(tmp_path)

    composite.log_event("noticed", address="T:SP", reason="why")

    records = [json.loads(line) for line in (logs / "M.log").read_text().splitlines()]
    assert records[-1] == {
        "address": "T:SP",
        "event": "noticed",
        "instance": "in_process",
        "model": "M",
        "pid": os.getpid(),
        "reason": "why",
    }
    assert sorted(path.name for path in logs.iterdir()) == ["M.log"]


def test_a_given_log_dir_holds_the_model_logs_without_a_loaded_config(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    Composite(_view(tmp_path), state_dir=tmp_path / "state", log_dir=logs, clock=lambda: T0)

    records = [json.loads(line) for line in (logs / "M.log").read_text().splitlines()]
    assert [record["event"] for record in records] == ["built"]


def test_no_log_dir_and_no_loaded_config_writes_no_model_log(tmp_path: Path) -> None:
    _composite(tmp_path)

    assert not list(tmp_path.rglob("*.log"))


# -- the active scenarios ------------------------------------------------------


def test_a_scenario_change_rebuilds_the_children_at_its_writes(tmp_path: Path) -> None:
    scenarios = [
        {
            "name": "flip",
            "overrides": {"M:SP": 6.0, "T:SP": 9.0},
            "errors": {
                "M": {"targets": {"M:BPM:Y": {"polarity": -1}}, "stated": ["channels.M:BPM:Y"]}
            },
            "channel_faults": {"M:STUCK:SP": "stuck"},
        }
    ]
    composite = _composite(tmp_path, scenarios=scenarios)
    plain = composite.get("M:BPM:Y")
    composite.set({"M:SP": 1.0})

    activate(tmp_path / "state", "flip")

    assert composite.get("M:BPM:Y") == pytest.approx(-plain)
    assert composite.held(["M:SP", "T:SP", "T:RB"]) == {"M:SP": 6.0, "T:SP": 9.0, "T:RB": 9.0}
    composite.set({"M:STUCK:SP": 50.0})
    assert composite.held(["M:STUCK:SP"]) == {"M:STUCK:SP": 50.0}
    assert composite.get("M:STUCK:SP") == 50.0
    composite.set({"M:SP": 3.0})
    composite.reset()
    assert composite.held(["M:SP"]) == {"M:SP": 6.0}
    activate(tmp_path / "state")
    assert composite.get("M:BPM:Y") == pytest.approx(plain)
    assert composite.held(["M:SP"]) == {"M:SP": 2.0}


def test_a_refused_batch_puts_the_stuck_demand_back(tmp_path: Path) -> None:
    scenarios = [{"name": "stuck", "channel_faults": {"M:STUCK:SP": "stuck"}}]
    composite = _composite(tmp_path, scenarios=scenarios)
    activate(tmp_path / "state", "stuck")

    with pytest.raises(ValueError, match="int"):
        composite.set({"M:STUCK:SP": 50.0, "T:STEP:SP": 3.5})

    assert composite.held(["M:STUCK:SP"]) == {"M:STUCK:SP": 1.0}
    assert composite.get("M:STUCK:SP") == 1.0


def test_a_scenario_whose_seed_fails_the_build_is_named_in_the_status(tmp_path: Path) -> None:
    scenarios = [
        {
            "name": "seeded",
            "errors": {"M": {"targets": {"Q1": {"dB1": 50.0}}, "stated": ["devices.Q1"]}},
        },
        {"name": "cooler", "overrides": {"T:SP": 4.0}},
    ]
    composite = _composite(tmp_path, scenarios=scenarios)

    activate(tmp_path / "state", "seeded", "cooler")

    assert composite.status("M") == "scenario seeded: no closed orbit"
    assert math.isnan(composite.get("M:RB"))
    activate(tmp_path / "state")
    assert composite.status("M") == "ok"


@pytest.mark.parametrize("order", [("seeded", "shifted"), ("shifted", "seeded")])
def test_two_scenarios_stating_two_fields_of_one_target_both_reach_the_engine(
    tmp_path: Path, order: tuple[str, str]
) -> None:
    scenarios = [
        {
            "name": "seeded",
            "errors": {"M": {"targets": {"Q1": {"dB1": 50.0}}, "stated": ["devices.Q1"]}},
        },
        {
            "name": "shifted",
            "errors": {"M": {"targets": {"Q1": {"dx": 1e-5}}, "stated": ["devices.Q1"]}},
        },
    ]
    composite = _composite(tmp_path, scenarios=scenarios)

    activate(tmp_path / "state", *order)

    # The stub build fails on ``Q1/dB1`` alone: it is reached in either order.
    assert composite.active == ["nominal", *order]
    assert composite.status("M") == f"scenarios {', '.join(order)}: no closed orbit"


def test_a_build_failing_with_no_scenario_names_none(tmp_path: Path) -> None:
    scenarios = [{"name": "cooler", "overrides": {"T:SP": 4.0}}]
    composite = _composite(
        tmp_path, scenarios=scenarios, settings={"fail": "the deck has no stable orbit"}
    )

    activate(tmp_path / "state", "cooler")

    assert composite.status("M") == "the deck has no stable orbit"


def test_a_failed_child_is_rebuilt_on_a_scenario_change(tmp_path: Path) -> None:
    scenarios = [{"name": "cooler", "overrides": {"T:SP": 4.0}}]
    composite = _composite(tmp_path, scenarios=scenarios)
    composite.model_set({"M/knob": -1.0})
    composite.get("M:RB")
    assert composite.status("M") != "ok"

    activate(tmp_path / "state", "cooler")

    assert composite.status("M") == "ok"


def test_scenarios_touching_one_target_twice_serve_without_them(tmp_path: Path) -> None:
    scenarios = [
        {"name": "a", "overrides": {"T:SP": 1.0}},
        {"name": "b", "overrides": {"T:SP": 2.0}},
    ]
    composite = _composite(tmp_path, scenarios=scenarios)

    activate(tmp_path / "state", "a", "b")

    assert composite.held(["T:SP"]) == {"T:SP": 5.0}


def _driver(t_s: float) -> float:
    return float(series.wander(series.driver_key_bytes("d"), np.array([t_s]), 1.0, 300.0)[0])


def test_a_scenarios_drivers_move_the_readbacks_it_couples(tmp_path: Path) -> None:
    scenarios = [
        {
            "name": "thermal",
            "drivers": {"d": {"kind": "wander", "amplitude": 1.0, "period_s": 300}},
            "couple": {
                "T:RB": [{"driver": "d", "gain": 0.5}],
                "M:RB": [{"driver": "d", "gain": 2.0}],
            },
            "noise": {"M:RB": {"absolute": 0.0}},
        }
    ]
    composite = _composite(tmp_path, scenarios=scenarios)
    before = composite.get(["T:RB", "M:RB"])

    activate(tmp_path / "state", "thermal")

    assert composite.get(["T:RB", "M:RB"]) == pytest.approx(
        {"T:RB": 5.0 + 0.5 * _driver(T0), "M:RB": 4.0 + 2.0 * _driver(T0)}
    )
    activate(tmp_path / "state")
    assert composite.get(["T:RB", "M:RB"]) == before


def test_moving_follows_active_scenarios(tmp_path: Path) -> None:
    scenarios = [
        {
            "name": "thermal",
            "drivers": {"d": {"kind": "wander", "amplitude": 1.0, "period_s": 300}},
            "couple": {"T:RB": [{"driver": "d", "gain": 0.5}]},
            "noise": {"T:NOISY": {"absolute": 0.0}},
        }
    ]
    composite = _composite(tmp_path, scenarios=scenarios)
    seeded = frozenset({"T:NOISY", "M:RB", "M:BPM:X", "M:BPM:Y"})
    assert composite.moving() == seeded

    activate(tmp_path / "state", "thermal")
    assert composite.moving() == (seeded - {"T:NOISY"}) | {"T:RB"}

    activate(tmp_path / "state")
    assert composite.moving() == seeded


#: A whole second, as a file system that keeps modification times to the second records it.
WHOLE_SECOND_NS = 1_760_000_000 * 1_000_000_000


def _applied_as_apply_does(state: Path, text: str, mtime_ns: int) -> None:
    """Write the active set as an apply does: a new file renamed over the old, at ``mtime_ns``."""
    state.mkdir(parents=True, exist_ok=True)
    fresh = state / "active_scenarios.new"
    fresh.write_text(text, encoding="utf-8")
    os.utime(fresh, ns=(mtime_ns, mtime_ns))
    os.replace(fresh, state / "active_scenarios")


SAME_LENGTH_SETS = [{"name": "warm"}, {"name": "cold"}]


def test_an_apply_at_the_same_whole_second_and_size_as_the_last_is_still_loaded(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    _applied_as_apply_does(state, "warm\n", WHOLE_SECOND_NS)
    composite = _composite(tmp_path, scenarios=SAME_LENGTH_SETS)
    assert composite.active == ["nominal", "warm"]

    _applied_as_apply_does(state, "cold\n", WHOLE_SECOND_NS)

    assert composite.active == ["nominal", "cold"]


def test_a_reset_signal_in_the_second_of_the_apply_rebuilds_and_a_later_apply_still_loads(
    tmp_path: Path,
) -> None:
    from osprey_connectors.simulation.state import signal_reset

    state = tmp_path / "state"
    _applied_as_apply_does(state, "warm\n", WHOLE_SECOND_NS)
    composite = _composite(tmp_path, scenarios=SAME_LENGTH_SETS)
    composite.set({"T:SP": 7.0})

    signal_reset(state / "active_scenarios")

    assert composite.held(["T:SP"]) == {"T:SP": 5.0}
    # The next apply lands in the second the reset moved the file to.
    moved = (state / "active_scenarios").stat().st_mtime_ns
    _applied_as_apply_does(state, "cold\n", moved)
    assert composite.active == ["nominal", "cold"]


# -- still ---------------------------------------------------------------------


def _patch(view: Path, name: str, edit: Any) -> None:
    path = view / name
    document = json.loads(path.read_text(encoding="utf-8"))
    edit(document)
    path.write_text(json.dumps(document), encoding="utf-8")


def _clocked(tmp_path: Path, **view: Any) -> tuple[Composite, list[float], Path]:
    clock = [T0]
    path = _view(tmp_path, **view)
    return Composite(path, state_dir=tmp_path / "state", clock=lambda: clock[0]), clock, path


def _over_time(composite: Composite, clock: list[float], names: list[str]) -> list[dict]:
    reads = []
    for step in range(8):
        clock[0] = T0 + 0.37 * step
        reads.append(composite.get(names))
    return reads


def test_a_stilled_physics_readback_serves_truth_through_readout_and_clamp(
    tmp_path: Path,
) -> None:
    scenarios = [
        {
            "name": "quiet",
            "still": ["M:BPM:X", "M:BPM:Y", "M:RB"],
            "errors": {
                "M": {"targets": {"M:BPM:Y": {"polarity": -1}}, "stated": ["channels.M:BPM:Y"]}
            },
        }
    ]
    clock = [T0]
    view = _view(tmp_path, scenarios=scenarios)
    _patch(view, "behaviours.json", lambda doc: doc["behaviours"]["M:RB"].update(clamp=[None, 3.5]))
    composite = Composite(view, state_dir=tmp_path / "state", clock=lambda: clock[0])

    activate(tmp_path / "state", "quiet")

    reads = _over_time(composite, clock, ["M:BPM:X", "M:BPM:Y", "M:RB"])
    assert reads == [{"M:BPM:X": 0.25, "M:BPM:Y": 0.5, "M:RB": 3.5}] * len(reads)


def test_a_stilled_texture_reading_serves_its_held_value(tmp_path: Path) -> None:
    composite, clock, _ = _clocked(tmp_path, scenarios=[{"name": "quiet", "still": ["T:NOISY"]}])

    activate(tmp_path / "state", "quiet")

    assert _over_time(composite, clock, ["T:NOISY"]) == [{"T:NOISY": 10.0}] * 8


def test_a_partial_still_leaves_the_other_readings_moving(tmp_path: Path) -> None:
    composite, clock, _ = _clocked(tmp_path, scenarios=[{"name": "quiet", "still": ["T:NOISY"]}])
    before = _over_time(composite, clock, ["M:RB", "M:BPM:X"])

    activate(tmp_path / "state", "quiet")

    assert _over_time(composite, clock, ["M:RB", "M:BPM:X"]) == before
    assert len({read["M:RB"] for read in before}) == len(before)


def test_still_with_a_noise_scenario_on_its_reading_serves_nominal_alone(tmp_path: Path) -> None:
    scenarios = [
        {"name": "quiet", "still": ["T:NOISY"]},
        {"name": "loud", "noise": {"T:NOISY": {"absolute": 2.0}}},
    ]
    composite = _composite(tmp_path, scenarios=scenarios)
    plain = composite.get("T:NOISY")

    activate(tmp_path / "state", "quiet", "loud")

    assert composite.active == ["nominal"]
    assert composite.get("T:NOISY") == plain != 10.0


def test_moving_excludes_stilled_readings(tmp_path: Path) -> None:
    scenarios = [
        {"name": "quiet", "still": ["T:NOISY", "M:RB"]},
        {"name": "hush", "still": ["T:NOISY", "M:RB", "M:BPM:X", "M:BPM:Y"]},
    ]
    composite = _composite(tmp_path, scenarios=scenarios)

    activate(tmp_path / "state", "quiet")
    assert composite.moving() == frozenset({"M:BPM:X", "M:BPM:Y"})

    activate(tmp_path / "state", "hush")
    assert composite.moving() == frozenset()


def test_a_nominal_scenario_stating_still_applies_with_no_state_file(tmp_path: Path) -> None:
    view = _view(tmp_path)
    _patch(
        view,
        "scenarios.json",
        lambda doc: doc.update(
            scenarios=[{"name": "nominal", "still": ["T:NOISY", "M:RB", "M:BPM:X", "M:BPM:Y"]}]
        ),
    )
    clock = [T0]
    composite = Composite(view, state_dir=None, clock=lambda: clock[0])

    reads = _over_time(composite, clock, ["T:NOISY", "M:RB"])

    assert reads == [{"T:NOISY": 10.0, "M:RB": 4.0}] * len(reads)
    assert composite.moving() == frozenset()


# -- channel faults ------------------------------------------------------------


def _faulted(tmp_path: Path, channel_faults: dict[str, str]) -> tuple[Composite, list[float]]:
    clock = [T0]
    view = _view(tmp_path, scenarios=[{"name": "cut", "channel_faults": channel_faults}])
    composite = Composite(view, state_dir=tmp_path / "state", clock=lambda: clock[0])
    activate(tmp_path / "state", "cut")
    return composite, clock


def test_a_stuck_texture_setpoint_reads_the_demand_and_its_readback_does_not_follow(
    tmp_path: Path,
) -> None:
    composite, _ = _faulted(tmp_path, {"T:SP": "stuck"})

    assert composite.get(["T:SP", "T:RB"]) == {"T:SP": 5.0, "T:RB": 5.0}
    composite.set({"T:SP": 7.0})

    assert composite.get(["T:SP", "T:RB"]) == {"T:SP": 7.0, "T:RB": 5.0}
    assert composite.held(["T:SP", "T:RB"]) == {"T:SP": 7.0, "T:RB": 5.0}
    assert composite.output_severity(["T:SP", "T:RB"]) == {}


def test_a_frozen_physics_readback_holds_its_activation_value(tmp_path: Path) -> None:
    composite, clock = _faulted(tmp_path, {"M:BPM:Y": "frozen"})
    frozen = composite.get("M:BPM:Y")
    moving = composite.get("M:BPM:X")

    clock[0] = T0 + 120.0
    composite.model_set({"M/M:BPM:Y/polarity": -1.0})

    assert composite.get("M:BPM:Y") == frozen
    assert composite.get("M:BPM:X") != moving


def test_a_frozen_texture_reading_has_no_motion(tmp_path: Path) -> None:
    composite, clock = _faulted(tmp_path, {"T:NOISY": "frozen"})

    reads = _over_time(composite, clock, ["T:NOISY"])

    assert len({read["T:NOISY"] for read in reads}) == 1
    assert reads[0]["T:NOISY"] != 10.0


def test_a_disconnected_float_reading_reads_nan_with_udf(tmp_path: Path) -> None:
    composite, _ = _faulted(tmp_path, {"M:RB": "disconnected", "T:NOISY": "disconnected"})

    reads = composite.get(["M:RB", "T:NOISY", "T:RB"])

    assert math.isnan(reads["M:RB"]) and math.isnan(reads["T:NOISY"])
    assert reads["T:RB"] == 5.0
    assert composite.output_severity(["M:RB", "T:NOISY", "T:RB"]) == {
        "M:RB": {"condition": "udf"},
        "T:NOISY": {"condition": "udf"},
    }


def test_a_disconnected_string_reading_reads_its_activation_value(tmp_path: Path) -> None:
    composite, clock = _faulted(tmp_path, {"M:STATE": "disconnected"})

    clock[0] = T0 + 60.0

    assert composite.get("M:STATE") == "OFF"
    assert composite.output_severity(["M:STATE"]) == {"M:STATE": {"condition": "udf"}}


def test_a_disconnected_setpoint_holds_the_write_and_its_readback_reads_nan_with_udf(
    tmp_path: Path,
) -> None:
    composite, _ = _faulted(tmp_path, {"T:SP": "disconnected", "M:STUCK:SP": "disconnected"})

    composite.set({"T:SP": 7.0, "M:STUCK:SP": 3.0})

    reads = composite.get(["T:SP", "T:RB", "M:STUCK:SP"])
    assert (reads["T:SP"], reads["M:STUCK:SP"]) == (7.0, 3.0)
    assert math.isnan(reads["T:RB"])
    assert composite.output_severity(["T:SP", "T:RB", "M:STUCK:SP"]) == {
        "T:RB": {"condition": "udf"},
        "M:STUCK:SP": {"condition": "udf"},
    }
    assert composite._children["M"].model.inputs["M:STUCK:SP"] == 1.0


def test_held_shows_the_unfaulted_value_of_a_frozen_reading(tmp_path: Path) -> None:
    composite, _ = _faulted(tmp_path, {"M:RB": "frozen"})

    assert composite.get("M:RB") != 4.0
    assert composite.held(["M:RB"]) == {"M:RB": 4.0}


def test_a_reset_drops_the_texture_demand_and_freezes_anew(tmp_path: Path) -> None:
    composite, clock = _faulted(tmp_path, {"T:SP": "stuck", "T:NOISY": "frozen"})
    composite.set({"T:SP": 7.0})

    clock[0] = T0 + 30.0
    composite.reset()
    frozen = composite.get("T:NOISY")
    clock[0] = T0 + 90.0

    assert composite.get(["T:SP", "T:NOISY"]) == {"T:SP": 5.0, "T:NOISY": frozen}


def test_clearing_the_scenario_clears_every_channel_fault(tmp_path: Path) -> None:
    composite, clock = _faulted(
        tmp_path, {"T:SP": "disconnected", "T:NOISY": "frozen", "M:RB": "disconnected"}
    )
    composite.set({"T:SP": 7.0})

    activate(tmp_path / "state")
    composite.set({"T:SP": 8.0})

    assert composite.get(["T:SP", "T:RB"]) == {"T:SP": 8.0, "T:RB": 8.0}
    assert not math.isnan(composite.get("M:RB"))
    assert composite.output_severity(["T:RB", "M:RB", "T:NOISY"]) == {}
    assert len({read["T:NOISY"] for read in _over_time(composite, clock, ["T:NOISY"])}) > 1


def test_moving_excludes_frozen_and_disconnected_readings(tmp_path: Path) -> None:
    composite, _ = _faulted(tmp_path, {"T:NOISY": "frozen", "M:RB": "disconnected"})

    assert composite.moving() == frozenset({"M:BPM:X", "M:BPM:Y"})


# -- the demo's simulator view -------------------------------------------------


@pytest.fixture
def demo_view(built_demo: BuiltProject, tmp_path: Path) -> Path:
    prefix = "data/simulator/"
    for name, data in built_demo.outputs[0].files.items():
        if name.startswith(prefix):
            target = tmp_path / "simulator" / name[len(prefix) :]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return tmp_path / "simulator"


@pytest.mark.slow
def test_every_demo_channel_reads_as_its_variable_declares(demo_view: Path) -> None:
    _assert_reads_as_declared(Composite(demo_view, clock=lambda: T0))


@pytest.mark.slow
def test_bpm_polarity_negates_the_demo_monitor_on_both_planes(
    demo_view: Path, tmp_path: Path
) -> None:
    y = "SR:DIAG:BPM:17:POSITION:Y"
    x = "SR:DIAG:BPM:17:POSITION:X"
    plain = Composite(demo_view, clock=lambda: T0)
    activate(tmp_path / "state", "bpm-polarity")
    faulted = Composite(demo_view, state_dir=tmp_path / "state", clock=lambda: T0)

    alone = faulted.get(y)
    both = faulted.get([x, y])

    assert faulted.status("SR") == "ok"
    assert plain.held([y])[y] == pytest.approx(0.0, abs=1e-12)
    assert plain.get(y) != 0.0
    assert alone == both[y]
    assert alone == pytest.approx(-plain.get(y))
    assert both[x] == pytest.approx(-plain.get(x))


def _add_scenarios(view: Path, *scenarios: dict[str, Any]) -> None:
    """List ``scenarios`` in the view beside the ones the build wrote."""
    path = view / "scenarios.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["scenarios"] = sorted(
        [*document["scenarios"], *scenarios], key=lambda scenario: scenario["name"]
    )
    path.write_text(json.dumps(document), encoding="utf-8")


def _channel_error(name: str, address: str, **fields: float) -> dict[str, Any]:
    stated = [f"channels.{address}"]
    return {"name": name, "errors": {"SR": {"targets": {address: fields}, "stated": stated}}}


@pytest.mark.slow
@pytest.mark.parametrize("order", [("flipped", "shifted"), ("shifted", "flipped")])
def test_a_polarity_and_an_offset_of_two_scenarios_both_act_on_the_demo_monitor(
    demo_view: Path, tmp_path: Path, order: tuple[str, str]
) -> None:
    x = "SR:DIAG:BPM:17:POSITION:X"
    offset = 1.0e-4
    _add_scenarios(
        demo_view,
        _channel_error("flipped", x, polarity=-1),
        _channel_error("shifted", x, offset=offset),
    )
    plain = Composite(demo_view, clock=lambda: T0).get(x)
    activate(tmp_path / "state", *order)
    both = Composite(demo_view, state_dir=tmp_path / "state", clock=lambda: T0)

    assert both.active == ["nominal", *order]
    assert both.status("SR") == "ok"
    assert both.get(x) == pytest.approx(-(plain - offset), abs=1e-12)
    assert both.get(x) != pytest.approx(-plain, abs=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("order", [("started", "halved"), ("halved", "started")])
def test_an_override_and_a_supply_error_of_two_scenarios_both_act_on_the_demo_corrector(
    demo_view: Path, tmp_path: Path, order: tuple[str, str]
) -> None:
    setpoint = "SR:MAG:HCM:01:CURRENT:SP"
    x = "SR:DIAG:BPM:17:POSITION:X"
    _add_scenarios(
        demo_view,
        {"name": "started", "overrides": {setpoint: 2.0}},
        {"name": "started-at-half", "overrides": {setpoint: 1.0}},
        _channel_error("halved", setpoint, cal_factor=0.5),
    )

    def served(*names: str) -> Composite:
        state = tmp_path / "-".join(names)
        activate(state, *names)
        return Composite(demo_view, state_dir=state, clock=lambda: T0)

    both, start_alone, at_half = served(*order), served("started"), served("started-at-half")

    assert both.active == ["nominal", *order]
    assert both.status("SR") == "ok"
    # The override sets the value; the supply delivers half of it.
    assert both.held([setpoint]) == {setpoint: 2.0}
    assert both.get(x) == pytest.approx(at_half.get(x), abs=1e-12)
    assert abs(both.get(x) - start_alone.get(x)) > 1e-7


@pytest.mark.slow
@pytest.mark.parametrize("order", [("wandering", "scaled"), ("scaled", "wandering")])
def test_a_couple_and_a_gain_of_two_scenarios_both_act_on_the_demo_monitor(
    demo_view: Path, tmp_path: Path, order: tuple[str, str]
) -> None:
    x = "SR:DIAG:BPM:17:POSITION:X"
    gain = 1.25
    _add_scenarios(
        demo_view,
        {
            "name": "wandering",
            "drivers": {"d": {"kind": "wander", "amplitude": 1.0, "period_s": 300}},
            "couple": {x: [{"driver": "d", "gain": 1.0e-4}]},
        },
        _channel_error("scaled", x, gain=gain),
    )

    def served(*names: str) -> Composite:
        state = tmp_path / "-".join(names or ("none",))
        activate(state, *names)
        return Composite(demo_view, state_dir=state, clock=lambda: T0)

    plain, moved, scaled = served().get(x), served("wandering").get(x), served("scaled").get(x)
    both = served(*order)

    assert both.active == ["nominal", *order]
    assert both.status("SR") == "ok"
    # The driver moves the reading, and the readout scales the moved reading.
    assert abs(moved - plain) > 1e-7
    assert both.get(x) == pytest.approx(moved * gain, abs=1e-12)
    assert abs(both.get(x) - scaled) > 1e-7
    assert abs(both.get(x) - moved) > 1e-7


@pytest.mark.parametrize("name", ["pyat", "injection", "ladder"])
def test_the_composite_finds_each_bundled_engine_under_the_engine_group(name: str) -> None:
    """R7: the installed bundled engines resolve through the composite's own lookup."""
    found = {point.name: point.value for point in metadata.entry_points(group=ENGINE_GROUP)}
    assert found[name] == f"osprey.simulation.engines.{name}"
    assert Composite._engine(name).__name__ == f"osprey.simulation.engines.{name}"


def test_no_engine_is_registered_under_the_retired_group() -> None:
    assert not metadata.entry_points(group="osprey.simulation.engines")
