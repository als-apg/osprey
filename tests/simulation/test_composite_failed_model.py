"""A failed physics model in the composite and in the mock connector.

A model whose engine raises while it is built or read is failed: its float
outputs read NaN, its other outputs their last good value or their type's zero,
every one of its channels reports the ``udf`` condition, the texture serves on
unchanged, and :func:`~osprey_connectors.simulation.model_status` answers with
the engine's error text, capped at 1023 UTF-8 bytes. A write the model cannot
solve is refused and leaves the model serving.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy
import pytest
from click.testing import CliRunner
from lume.model import LUMEModel
from lume.variables import ScalarVariable, StrVariable, Variable
from lume_pyat.exceptions import OrbitSolveError

from osprey.cli.sim import sim_group
from osprey_connectors.control_system._base import WriteOutcome
from osprey_connectors.control_system._va_in_process_connector import (
    VAInProcessConnector,
    simulation_state_dir,
)
from osprey_connectors.simulation import composite as composite_module
from osprey_connectors.simulation import model_status
from osprey_connectors.simulation.composite import _STATUS_MAX_BYTES, Composite
from osprey_connectors.simulation.engines import ENGINE_GROUP
from osprey_connectors.simulation.view import SCHEMAS
from osprey_connectors_tests._write_fakes import arm_switch, writes_enabled_config
from tests._simulator_view import view_channel
from tests.simulation.conftest import stage_built_simulator_view

if TYPE_CHECKING:
    from tests._builds import BuiltProject

T0 = 1_760_000_000.0

SR_STATUS = "erf:SIM:SR:STATUS"
BPM_X = "SR:DIAG:BPM:03:POSITION:X"
QUADRUPOLE = "SR:MAG:QF:01:CURRENT:SP"

#: Twice the demo's QF01 current: the one-turn map has no stable orbit there.
UNSTABLE_CURRENT = 712.2


@pytest.fixture(autouse=True)
def _no_model_log_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No model log file, and a write tier that allows with the simulator switched on."""
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)
    monkeypatch.setattr("osprey_connectors.config.get_config_value", writes_enabled_config)
    arm_switch(monkeypatch, tmp_path / "agent-data")


async def _connected(view: Path) -> VAInProcessConnector:
    connector = VAInProcessConnector()
    await connector.connect({"simulator_view": str(view), "response_delay_ms": 0})
    return connector


def _activate(view: Path, *names: str) -> None:
    state = simulation_state_dir(view)
    state.mkdir(parents=True, exist_ok=True)
    (state / "active_scenarios").write_text("\n".join(names) + "\n", encoding="utf-8")


def _composite(view: Path) -> Composite:
    return Composite(view, state_dir=simulation_state_dir(view), clock=lambda: T0)


# -- the demo's SR -------------------------------------------------------------


@pytest.fixture
def demo_view(built_demo: BuiltProject, tmp_path: Path) -> Path:
    prefix = "data/simulator/"
    view = tmp_path / "demo" / "data" / "simulator"
    for name, data in built_demo.outputs[0].files.items():
        if name.startswith(prefix):
            target = view / name[len(prefix) :]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return view


def _channels(view: Path) -> list[dict[str, Any]]:
    channels: list[dict[str, Any]] = json.loads(
        (view / "variables.json").read_text(encoding="utf-8")
    )["channels"]
    return channels


def _sr_float_readbacks(view: Path) -> list[str]:
    return [
        channel["address"]
        for channel in _channels(view)
        if channel["owner"] == "SR"
        and channel["role"] != "setpoint"
        and channel["value_type"] == "float"
    ]


def _sr_setpoints(view: Path) -> list[str]:
    return [
        channel["address"]
        for channel in _channels(view)
        if channel["owner"] == "SR" and channel["role"] == "setpoint"
    ]


def _texture_channels(view: Path) -> list[str]:
    return [channel["address"] for channel in _channels(view) if channel["owner"] == "texture"]


def _with_scenario(view: Path, scenario: Mapping[str, Any]) -> None:
    path = view / "scenarios.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["scenarios"].append(dict(scenario))
    path.write_text(json.dumps(document), encoding="utf-8")


def _record_solve_errors(monkeypatch: pytest.MonkeyPatch) -> list[OrbitSolveError]:
    """Keep every ``OrbitSolveError`` the closed-orbit solve raises."""
    import lume_pyat.simulator

    real = lume_pyat.simulator.solve_orbit
    raised: list[OrbitSolveError] = []

    def recording(ring: Any) -> Any:
        try:
            return real(ring)
        except OrbitSolveError as exc:
            raised.append(exc)
            raise

    monkeypatch.setattr("lume_pyat.simulator.solve_orbit", recording)
    return raised


@pytest.mark.slow
async def test_a_solve_that_raises_fails_sr_and_leaves_the_texture(
    demo_view: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serving = _composite(demo_view)
    error = OrbitSolveError("closed orbit is not finite at 3 monitors")

    def failing(_ring: Any) -> Any:
        raise error

    monkeypatch.setattr("lume_pyat.simulator.solve_orbit", failing)
    failed = _composite(demo_view)
    readbacks = _sr_float_readbacks(demo_view)
    texture = _texture_channels(demo_view)
    connector = await _connected(demo_view)

    read = failed.get(readbacks)
    reading = await connector.read_channel(BPM_X)

    assert readbacks and texture
    assert [address for address in readbacks if not math.isnan(read[address])] == []
    assert failed.output_severity(readbacks) == dict.fromkeys(readbacks, {"condition": "udf"})
    failed_texture, serving_texture = failed.get(texture), serving.get(texture)
    assert failed_texture.keys() == serving_texture.keys()
    assert all(
        numpy.array_equal(failed_texture[address], serving_texture[address])
        for address in failed_texture
    )
    assert math.isnan(reading.value)
    assert reading.metadata.alarm_severity == 3
    assert model_status(connector, "SR") == str(error)
    assert failed.get(SR_STATUS) == str(error)
    await connector.disconnect()


@pytest.mark.slow
def test_an_unstable_active_quadrupole_fails_sr_with_the_solve_error(
    demo_view: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_scenario(
        demo_view, {"name": "unstable-quad", "overrides": {QUADRUPOLE: UNSTABLE_CURRENT}}
    )
    _activate(demo_view, "unstable-quad")
    raised = _record_solve_errors(monkeypatch)

    composite = _composite(demo_view)

    assert raised
    assert composite.status("SR") == f"scenario unstable-quad: {raised[-1]}"
    assert composite.output_severity([BPM_X, QUADRUPOLE]) == {
        BPM_X: {"condition": "udf"},
        QUADRUPOLE: {"condition": "udf"},
    }
    assert math.isnan(composite.get(BPM_X))
    assert composite.get(QUADRUPOLE) == UNSTABLE_CURRENT


@pytest.mark.slow
async def test_a_live_quadrupole_write_that_destabilises_the_orbit_lands_and_alarms_the_readings(
    demo_view: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raised = _record_solve_errors(monkeypatch)
    connector = await _connected(demo_view)
    composite = connector._composite
    assert composite is not None
    setpoints = _sr_setpoints(demo_view)
    before = composite.held(setpoints)
    readbacks = _sr_float_readbacks(demo_view)

    result = await connector.write_channel(QUADRUPOLE, UNSTABLE_CURRENT)
    reading = await connector.read_channel(BPM_X)
    setpoint = await connector.read_channel(QUADRUPOLE)
    status = model_status(connector, "SR")
    alarmed = composite.output_severity([*readbacks, *setpoints])
    nan_readbacks = {
        address for address, value in composite.get(readbacks).items() if math.isnan(value)
    }

    restored = await connector.write_channel(QUADRUPOLE, before[QUADRUPOLE])
    after = await connector.read_channel(BPM_X)

    # The write landed: the supply holds what it was told, and nothing else moved.
    assert result.outcome is WriteOutcome.CONFIRMED
    assert composite.held(setpoints) == before  # restored below; read after the second write
    assert setpoint.value == UNSTABLE_CURRENT
    assert setpoint.metadata.alarm_severity is None
    # The model is not failed; its status carries the solve's own reason.
    assert raised
    assert status == str(raised[0])
    # A reading with no value carries the undefined alarm, and only such a reading.
    assert math.isnan(reading.value)
    assert reading.metadata.alarm_severity == 3
    assert BPM_X in nan_readbacks
    assert alarmed == dict.fromkeys(nan_readbacks, {"condition": "udf"})
    # The next good pass clears it.
    assert restored.outcome is WriteOutcome.CONFIRMED
    assert math.isfinite(after.value)
    assert after.metadata.alarm_severity is None
    assert model_status(connector, "SR") == "ok"
    assert composite.output_severity([*readbacks, *setpoints]) == {}
    await connector.disconnect()


# -- the demo's BTS ------------------------------------------------------------

GENERATORS = Path(__file__).resolve().parents[2] / "scripts" / "facility_demo"

#: A single-pass loss: the element index, its ``FamName`` and the turn.
LOST = re.compile(r"^lost at element \d+ \(\w+\) turn 0: ")


@pytest.fixture
def losing_write(monkeypatch: pytest.MonkeyPatch) -> tuple[str, float]:
    """The BTS corrector setpoint and the current that loses the beam on an aperture."""
    monkeypatch.syspath_prepend(str(GENERATORS))
    import _transfer

    return _transfer.LOSING_CORRECTOR, _transfer.LOSING_CURRENT


@pytest.mark.slow
async def test_a_live_bts_corrector_write_that_loses_the_beam_is_refused(
    demo_view: Path, losing_write: tuple[str, float]
) -> None:
    corrector, current = losing_write
    connector = await _connected(demo_view)
    composite = connector._composite
    assert composite is not None
    before = composite.held([corrector])

    result = await connector.write_channel(corrector, current)

    assert result.outcome is WriteOutcome.REFUSED
    assert result.error_message is not None
    assert LOST.match(result.error_message), result.error_message
    assert composite.held([corrector]) == before
    assert model_status(connector, "BTS") == "ok"
    await connector.disconnect()


@pytest.mark.slow
@pytest.mark.usefixtures("contain_env_written_by_the_cli")
def test_an_applied_bts_override_that_loses_the_beam_fails_bts(
    built_demo: BuiltProject, tmp_path: Path, losing_write: tuple[str, float]
) -> None:
    corrector, current = losing_write
    repo, view = stage_built_simulator_view(built_demo, tmp_path)
    _with_scenario(
        view,
        {
            "name": "bts-loss",
            "overrides": {corrector: current},
        },
    )
    assert _composite(view).status("BTS") == "ok"

    result = CliRunner().invoke(
        sim_group, ["apply", "--repo", str(repo), "bts-loss", "--no-seed", "--yes"]
    )
    failed = _composite(view)

    assert result.exit_code == 0, result.output
    status = failed.status("BTS")
    assert status.startswith("scenario bts-loss: "), status
    assert LOST.match(status.removeprefix("scenario bts-loss: ")), status
    assert failed.status("SR") == "ok"


# -- a stub engine ---------------------------------------------------------------

STUB_STATUS = "T:SIM:M:STATUS"
FLAG = "M:FLAG"
MODE = "M:MODE"
MODE_OPTIONS = ["IDLE", "RUN", "FAULT"]


class StubModel(LUMEModel):
    """A float readback, a bool and an enum output; ``knob`` -1 fails every read."""

    def __init__(self) -> None:
        self._variables: dict[str, Variable] = {
            "M:RB": ScalarVariable(name="M:RB", read_only=True),
            FLAG: StrVariable(name=FLAG, read_only=True),
            MODE: StrVariable(name=MODE, read_only=True),
            "knob": ScalarVariable(name="knob", read_only=False),
        }
        self.reset()

    @property
    def supported_variables(self) -> dict[str, Variable]:
        return self._variables

    def reset(self) -> None:
        self.knob = 1.0

    def _set(self, values: dict[str, Any]) -> None:
        self.knob = float(values.get("knob", self.knob))

    def _get(self, names: list[str]) -> dict[str, Any]:
        if self.knob == -1.0:
            raise RuntimeError("the stub lost its state")
        served = {"M:RB": 4.0, FLAG: "TRUE", MODE: "RUN", "knob": self.knob}
        return {name: served[name] for name in names}


def _stub_build(model: str, wiring: Any, deck: Any, settings: Any, active: Any = None) -> Any:
    del model, wiring, deck, active
    if settings and settings.get("fail"):
        raise RuntimeError(settings["fail"])
    return StubModel()


STUB = SimpleNamespace(build=_stub_build, error_text=lambda exc: " ".join(str(exc).split()))
#: The module name the ``stub`` engine's entry point loads :data:`STUB` from.
STUB_MODULE = "_osprey_failed_model_stub_engine"


@pytest.fixture
def stub_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register :data:`STUB` as engine ``stub`` beside every engine this Python registers."""
    monkeypatch.setitem(sys.modules, STUB_MODULE, STUB)
    real = importlib.metadata.entry_points
    stub = importlib.metadata.EntryPoint(name="stub", value=STUB_MODULE, group=ENGINE_GROUP)

    def entry_points(**selection: Any) -> Any:
        if selection.get("group") != ENGINE_GROUP:
            return real(**selection)
        return importlib.metadata.EntryPoints((*real(**selection), stub)).select(**selection)

    monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)


def _stub_view(root: Path, settings: Mapping[str, Any] | None = None, engine: str = "stub") -> Path:
    channels = [
        view_channel("M:RB", "M"),
        view_channel(FLAG, "M", value_type="bool"),
        view_channel(MODE, "M", value_type="enum", options=MODE_OPTIONS),
        view_channel("T:SP", role="setpoint", writable=True),
    ]
    wiring = [
        {
            "id": str(index),
            "address": channel["address"],
            "direction": "read",
            "engine_role": "readback",
            "plane": None,
            "refresh": "pass",
        }
        for index, channel in enumerate(channels[:3])
    ]
    documents = {
        "simulated_models.json": {"models": ["M", "texture"]},
        "addresses.json": {
            "channels": sorted(channel["address"] for channel in channels),
            "status": [STUB_STATUS],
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
                    "wiring": wiring,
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
        "behaviours.json": {"behaviours": {"T:SP": {"start": 5.0}}},
        "scenarios.json": {"scenarios": [{"name": "nominal"}]},
    }
    view = root / "stub" / "data" / "simulator"
    view.mkdir(parents=True)
    for name, document in documents.items():
        (view / name).write_text(
            json.dumps({"schema": SCHEMAS[name], **document}), encoding="utf-8"
        )
    return view


@pytest.mark.usefixtures("stub_engine")
def test_a_failed_stubs_bool_and_enum_hold_their_last_good_values(tmp_path: Path) -> None:
    composite = _composite(_stub_view(tmp_path))
    assert composite.get([FLAG, MODE]) == {FLAG: "TRUE", MODE: "RUN"}

    composite.model_set({"M/knob": -1.0})

    read = composite.get([FLAG, MODE, "M:RB"])

    assert (read[FLAG], read[MODE]) == ("TRUE", "RUN")
    assert math.isnan(read["M:RB"])
    assert composite.status("M") == "the stub lost its state"
    assert composite.output_severity([FLAG, MODE, "T:SP"]) == {
        FLAG: {"condition": "udf"},
        MODE: {"condition": "udf"},
    }


@pytest.mark.usefixtures("stub_engine")
def test_a_stub_that_never_built_reads_its_bool_and_enum_as_zero(tmp_path: Path) -> None:
    composite = _composite(_stub_view(tmp_path, {"fail": "the stub has no deck"}))

    assert composite.get([FLAG, MODE]) == {FLAG: "FALSE", MODE: "IDLE"}
    assert composite.output_severity([FLAG, MODE]) == {
        FLAG: {"condition": "udf"},
        MODE: {"condition": "udf"},
    }
    assert composite.get("T:SP") == 5.0


@pytest.mark.usefixtures("stub_engine")
def test_readings_named_with_no_reason_are_alarmed_and_the_status_stays_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stated: list[tuple[str | None, frozenset[str]] | None] = [(None, frozenset({"M:RB"}))]
    monkeypatch.setattr(STUB, "undefined", lambda model: stated[0], raising=False)
    composite = _composite(_stub_view(tmp_path))

    # No reason: the model serves what it is configured to serve.
    assert composite.status("M") == "ok"
    assert composite.output_severity(["M:RB", FLAG, MODE, "T:SP"]) == {"M:RB": {"condition": "udf"}}
    # The same readings with a reason put it on the status.
    stated[0] = ("no solve for these settings", frozenset({"M:RB"}))
    assert composite.status("M") == "no solve for these settings"
    assert composite.output_severity(["M:RB", FLAG]) == {"M:RB": {"condition": "udf"}}
    # Nothing named: no condition, and the status is the model's own.
    stated[0] = None
    assert composite.status("M") == "ok"
    assert composite.output_severity(["M:RB", FLAG, MODE, "T:SP"]) == {}


@pytest.mark.usefixtures("stub_engine")
def test_a_model_whose_engine_nothing_registers_is_failed_naming_the_group(
    tmp_path: Path,
) -> None:
    composite = _composite(_stub_view(tmp_path, engine="unregistered"))

    status = composite.status("M")

    assert "'unregistered'" in status
    assert ENGINE_GROUP in status
    assert composite.output_severity([FLAG, MODE]) == {
        FLAG: {"condition": "udf"},
        MODE: {"condition": "udf"},
    }
    assert composite.get("T:SP") == 5.0


@pytest.mark.usefixtures("stub_engine")
async def test_a_2kb_non_ascii_engine_text_is_capped_alike_in_the_composite_and_in_process(
    tmp_path: Path,
) -> None:
    message = "Ä" * 1024
    view = _stub_view(tmp_path, {"fail": message})
    composite = _composite(view)
    connector = await _connected(view)

    status = composite.status("M")

    assert len(message.encode("utf-8")) == 2048
    assert len(status.encode("utf-8")) == _STATUS_MAX_BYTES == 1023
    assert status.endswith("…")
    assert message.startswith(status[:-1])
    assert model_status(connector, "M") == status
    assert (await connector.read_channel(STUB_STATUS)).value == status
    await connector.disconnect()


@pytest.mark.usefixtures("stub_engine")
async def test_an_unknown_model_is_refused_naming_the_served_ones(tmp_path: Path) -> None:
    connector = await _connected(_stub_view(tmp_path))

    with pytest.raises(ValueError, match=r"'NOPE' is not served; served: \['M'\]"):
        model_status(connector, "NOPE")
    await connector.disconnect()


def test_a_connector_without_an_in_process_simulator_is_refused() -> None:
    with pytest.raises(ValueError, match="VAInProcessConnector serves no simulator in process"):
        model_status(VAInProcessConnector(), "SR")
