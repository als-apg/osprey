"""``StepMeasurement`` steps the machine inside one call, so ``run_tool`` records every write.

Each path runs against a pyAML configuration on the OSPREY control system, served
by a fake connector whose readings follow a small linear model of its setpoints:
orbit from the correctors and the RF frequency, tunes from the quadrupoles,
chromaticity from the sextupoles. A completed run measures that model; a stopped
run leaves the stepped knob where it stopped and lists it with its value before
the call. pyAML's own bipolar ``orm`` and ``dispersion`` put the setpoint they
were stepping back when they are stopped, and the run says so.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import numpy as np
import pyaml.external.pySC_interface as pysc_interface_mod
import pytest
from pyaml.accelerator import Accelerator
from pyaml.common.constants import Action

import osprey.runtime
import pyaml_cs_osprey.measure as measure_mod
from pyaml_cs_osprey import _run
from pyaml_cs_osprey.errors import OspreyWriteFailed
from pyaml_cs_osprey.measure import RESPONSE_MATRIX_DATA, StepMeasurement
from pyaml_cs_osprey.run_tool import run_tool
from tests._guarded_run import measure_hold
from tests.pyaml_cs_osprey.conftest import Clock, DictConnector, plant_facility

REPO_ROOT = Path(__file__).resolve().parents[2]

BPMS = ("BPM_001", "BPM_002")
QUADS = ("QF_001", "QF_002")
SEXTS = ("SF_001", "SF_002")

#: The RF frequency the model is centred on, in Hz.
F0 = 500.0e6

#: The momentum compaction the configuration and the model share.
ALPHAC = 0.01

#: Every setpoint the configuration can write, at its starting value.
SETPOINTS: dict[str, float] = {
    "HCM_001:sp": 0.0,
    "VCM_001:sp": 0.0,
    "RF:freq": F0,
    **{f"{name}:sp": 1.0 for name in QUADS + SEXTS},
}

#: The readings the model derives from the setpoints.
READINGS = ("BPM_001:x", "BPM_001:y", "BPM_002:x", "BPM_002:y", "TUNE:h", "TUNE:v")

#: Orbit per corrector kick (m/rad), in pySC's observable order (all x, then all y).
ORBIT_GAIN = {"HCM_001": [2.0, -1.0, 0.0, 0.0], "VCM_001": [0.0, 0.0, 3.0, 0.5]}

#: Orbit per RF step (m/Hz), same order.
DISPERSION = [0.5e-6, 0.0, 0.0, 0.0]

#: Tune per unit strength of one quadrupole; a group of two moves twice as much.
TUNE_GAIN = (0.01, -0.02)

#: Chromaticity per unit strength of one sextupole.
CHROMA_GAIN = (0.1, -0.2)


def _magnet(kind: str, name: str, unit: str) -> dict[str, Any]:
    return {
        "type": f"pyaml.magnet.{kind}",
        "name": name,
        "model": {
            "type": "pyaml.magnet.identity_model",
            "physics": f"({name}:rb, {name}:sp)[{unit}]",
            "unit": unit,
        },
    }


CONFIG: dict[str, Any] = {
    "type": "pyaml.accelerator",
    "facility": "Test",
    "machine": "sr",
    "energy": 1.0e9,
    "alphac": ALPHAC,
    "controls": [{"type": "pyaml_cs_osprey.controlsystem", "name": "live"}],
    "arrays": [
        {"type": "pyaml.arrays.bpm", "name": "BPM", "elements": list(BPMS)},
        {"type": "pyaml.arrays.magnet", "name": "QF", "elements": list(QUADS)},
        {"type": "pyaml.arrays.magnet", "name": "SF", "elements": list(SEXTS)},
    ],
    "devices": [
        _magnet("hcorrector", "HCM_001", "rad"),
        _magnet("vcorrector", "VCM_001", "rad"),
        *(_magnet("quadrupole", name, "1/m") for name in QUADS),
        *(_magnet("sextupole", name, "1/m**2") for name in SEXTS),
        *(
            {
                "type": "pyaml.diagnostics.bpm",
                "name": name,
                "x_pos": f"{name}:x[m]",
                "y_pos": f"{name}:y[m]",
            }
            for name in BPMS
        ),
        {"type": "pyaml.rf.rf_plant", "name": "RF", "masterclock": "RF:freq[Hz]"},
        {
            "type": "pyaml.diagnostics.tune_monitor",
            "name": "TUNE",
            "tune_h": "TUNE:h",
            "tune_v": "TUNE:v",
        },
        {
            "type": "pyaml.tuning_tools.chromaticity_monitor",
            "name": "CHROM",
            "betatron_tune_name": "TUNE",
            "rf_plant_name": "RF",
            "fit_order": 1,
            "n_avg_meas": 1,
            "n_step": 3,
            "sleep_between_meas": 0,
            "sleep_between_step": 0,
            "e_delta": 1e-3,
            "max_e_delta": 1e-2,
        },
    ],
}


class ModelConnector(DictConnector):
    """A dict connector whose readings follow a linear model of its setpoints.

    Every put is recorded in ``puts`` as ``(address, value)``; ``on_put`` is called
    with the address before the value lands, so a test can see each write's place
    among the connector's reads.
    """

    def __init__(self, values: dict[str, float] | None = None) -> None:
        state: dict[str, Any] = dict(SETPOINTS if values is None else values)
        for setpoint in list(state):
            if setpoint.endswith(":sp"):
                state[setpoint.replace(":sp", ":rb")] = state[setpoint]
        state.update(dict.fromkeys(READINGS, 0.0))
        super().__init__(state)
        self.puts: list[tuple[str, Any]] = []
        self.on_put: Callable[[str], None] | None = None

    def setpoints(self) -> dict[str, float]:
        return {address: float(self._state[address]) for address in SETPOINTS}

    def _derived(self) -> dict[str, float]:
        s = self._state
        delta_p = -(s["RF:freq"] - F0) / (F0 * ALPHAC)
        quads = sum(s[f"{name}:sp"] for name in QUADS)
        sexts = sum(s[f"{name}:sp"] for name in SEXTS)
        orbit = np.zeros(4)
        orbit += np.asarray(ORBIT_GAIN["HCM_001"]) * s["HCM_001:sp"]
        orbit += np.asarray(ORBIT_GAIN["VCM_001"]) * s["VCM_001:sp"]
        orbit += np.asarray(DISPERSION) * (s["RF:freq"] - F0)
        return {
            "BPM_001:x": orbit[0],
            "BPM_002:x": orbit[1],
            "BPM_001:y": orbit[2],
            "BPM_002:y": orbit[3],
            "TUNE:h": 0.2 + TUNE_GAIN[0] * quads + (1.0 + CHROMA_GAIN[0] * sexts) * delta_p,
            "TUNE:v": 0.3 + TUNE_GAIN[1] * quads + (2.0 + CHROMA_GAIN[1] * sexts) * delta_p,
        }

    async def read_channel(self, channel_address: str, timeout: float | None = None):
        if channel_address in READINGS:
            self._state[channel_address] = float(self._derived()[channel_address])
        return await super().read_channel(channel_address, timeout)

    def _put(self, channel_address: str, value: Any) -> None:
        if self.on_put is not None:
            self.on_put(channel_address)
        self.puts.append((channel_address, value))
        super()._put(channel_address, value)
        if channel_address.endswith(":sp"):
            self._state[channel_address.replace(":sp", ":rb")] = value


def _accelerator() -> Accelerator:
    return Accelerator.from_dict(json.loads(json.dumps(CONFIG)))


@pytest.fixture(scope="module")
def sr() -> Accelerator:
    return _accelerator()


def _readback(setpoint: str) -> str:
    """The readback the model pairs with a setpoint; the RF frequency is its own."""
    return setpoint.replace(":sp", ":rb") if setpoint.endswith(":sp") else setpoint


#: Every setpoint the configuration can write, paired as the model pairs it, with no
#: stated tolerance: on a live machine none of them is read back after a write.
UNTOLERANCED: dict[str, tuple[str, float | None]] = {
    address: (_readback(address), None) for address in SETPOINTS
}


@pytest.fixture
def connector(monkeypatch: pytest.MonkeyPatch, guarded_repo: Path) -> Iterator[ModelConnector]:
    """The model machine, served to ``osprey.runtime`` under a ``pyaml_measure`` hold."""
    plant_facility(guarded_repo, UNTOLERANCED)
    monkeypatch.setattr(osprey.runtime, "_limits_validator", None)
    machine = ModelConnector()
    with measure_hold(), patch("osprey.runtime._get_connector", new_callable=AsyncMock) as get:
        get.return_value = machine
        yield machine
    assert _run.moved() == {}


#: One measurement per path: kind → (builder, the setpoints it steps, its expected matrix).
PATHS: dict[str, tuple[Callable[[Any], StepMeasurement], tuple[str, ...], list[list[float]]]] = {
    "orm": (
        lambda holder: StepMeasurement.orm(
            holder, bpm_array="BPM", correctors=["HCM_001", "VCM_001"], deltas=[1e-4, 2e-4]
        ),
        ("HCM_001:sp", "VCM_001:sp"),
        [list(row) for row in np.transpose([ORBIT_GAIN["HCM_001"], ORBIT_GAIN["VCM_001"]])],
    ),
    "dispersion": (
        lambda holder: StepMeasurement.dispersion(
            holder, bpm_array="BPM", rf_plant="RF", delta=100.0
        ),
        ("RF:freq",),
        [[value] for value in DISPERSION],
    ),
    "trm": (
        lambda holder: StepMeasurement.trm(holder, groups=["QF"], delta=0.01, tune_monitor="TUNE"),
        tuple(f"{name}:sp" for name in QUADS),
        [[2 * TUNE_GAIN[0]], [2 * TUNE_GAIN[1]]],
    ),
    "crm": (
        lambda holder: StepMeasurement.crm(
            holder, groups=["SF"], delta=0.1, chromaticity_monitor="CHROM"
        ),
        tuple(f"{name}:sp" for name in SEXTS) + ("RF:freq",),
        [[2 * CHROMA_GAIN[0]], [2 * CHROMA_GAIN[1]]],
    ),
}


def _home() -> Any:
    """Every setpoint at its starting value, to well below any step the tests take."""
    return pytest.approx(SETPOINTS, rel=0, abs=1e-9)


def _files_under(root: Path) -> set[Path]:
    """Every file under ``root`` but the guarded-run state."""
    state = root / "var" / "guarded_run"
    return {p for p in root.rglob("*") if p.is_file() and state not in p.parents}


@pytest.mark.parametrize("kind", list(PATHS))
class TestEveryPath:
    """Unipolar orm and dispersion, by-group trm and crm, each under ``run_tool``."""

    def test_a_completed_run_measures_the_model_and_leaves_the_machine_home(
        self, kind: str, sr: Accelerator, connector: ModelConnector, guarded_repo: Path
    ) -> None:
        build, stepped, expected = PATHS[kind]
        before = _files_under(guarded_repo)
        measurement = build(sr.live)

        run = run_tool(measurement.measure)

        assert run.completed is True
        latest = measurement.latest_measurement
        assert latest["type"] == RESPONSE_MATRIX_DATA
        np.testing.assert_allclose(latest["matrix"], expected, rtol=1e-6, atol=1e-12)
        assert {address for address, _ in connector.puts} == set(stepped)
        assert connector.setpoints() == _home()
        assert _files_under(guarded_repo) == before, "nothing is written under the project root"

    def test_every_displaced_address_is_read_once_before_its_first_write(
        self, kind: str, sr: Accelerator, connector: ModelConnector
    ) -> None:
        served: list[tuple[str, str]] = []
        read = connector.read_channel

        async def logged_read(address: str, timeout: float | None = None) -> Any:
            served.append(("read", address))
            return await read(address, timeout)

        connector.read_channel = logged_read  # type: ignore[method-assign]
        connector.on_put = lambda address: served.append(("put", address))
        run = run_tool(PATHS[kind][0](sr.live).measure)

        stepped = PATHS[kind][1]
        for address in stepped:
            first_put = served.index(("put", address))
            assert ("read", address) in served[:first_put], f"{address} read before its put"
        assert set(run.moved) == set(stepped), "each address recorded once"
        for address in stepped:
            assert run.moved[address] == pytest.approx(SETPOINTS[address]), address

    def test_a_callback_stop_after_the_first_write_leaves_the_stepped_knob_where_it_stopped_and_lists_it(
        self, kind: str, sr: Accelerator, connector: ModelConnector
    ) -> None:
        stopped_after: list[int] = []

        def stop_once_moved(action: Action, _data: dict[str, Any]) -> bool:
            if action is Action.APPLY and connector.puts:
                stopped_after.append(len(connector.puts))
                return False
            return True

        measurement = PATHS[kind][0](sr.live)
        run = run_tool(measurement.measure, callback=stop_once_moved)

        assert run.completed is False
        assert connector.puts, "the run wrote before it was stopped"
        after_the_stop = connector.puts[stopped_after[0] :]
        if kind == "crm":
            # pyAML's chromaticity monitor puts its own RF step back in a finally block.
            assert after_the_stop == [("RF:freq", F0)]
        else:
            assert after_the_stop == [], "nothing is written after the stop"
            assert connector.setpoints() != _home(), "the stepped knob is left where it stopped"
        first, _value = connector.puts[0]
        assert run.moved[first] == pytest.approx(SETPOINTS[first])
        # Only the RF step the monitor put back is reported as written back.
        assert run.restored == (("RF:freq",) if kind == "crm" else ())
        assert measurement._callback is None

    @pytest.mark.usefixtures("connector")
    def test_every_step_callback_says_which_step_it_reports(
        self, kind: str, sr: Accelerator
    ) -> None:
        # pyAML hands the callback the tool's callback data, not an argument of
        # send_callback: a step reported without its index names no variable, and a
        # stopped run then lists every variable as missing.
        seen: list[tuple[Action, dict[str, Any]]] = []

        def record(action: Action, data: dict[str, Any]) -> bool:
            seen.append((action, dict(data)))
            return True

        measurement = PATHS[kind][0](sr.live)
        run = run_tool(measurement.measure, callback=record)

        assert run.completed is True
        # The chromaticity monitor a crm run reads through reports its own RF steps
        # on the same callback; only the measurement's own steps are judged here.
        steps = [
            data
            for action, data in seen
            if action in (Action.APPLY, Action.RESTORE) and data.get("source") is measurement
        ]
        assert steps, "the run reported its steps"
        assert all("idx" in data for data in steps)
        if kind in ("trm", "crm"):
            assert all("group" in data for data in steps)


#: The model machine's configuration with pyAML's own measurement tools.
BIPOLAR_CONFIG: dict[str, Any] = {
    **CONFIG,
    "arrays": [
        *CONFIG["arrays"],
        {"type": "pyaml.arrays.magnet", "name": "HCorr", "elements": ["HCM_001"]},
        {"type": "pyaml.arrays.magnet", "name": "VCorr", "elements": ["VCM_001"]},
    ],
    "devices": [
        *CONFIG["devices"],
        {
            "type": "pyaml.tuning_tools.orbit_response_matrix",
            "name": "DEFAULT_ORBIT_RESPONSE_MATRIX",
            "bpm_array_name": "BPM",
            "hcorr_array_name": "HCorr",
            "vcorr_array_name": "VCorr",
            "corrector_delta": 1.0e-4,
        },
        {
            "type": "pyaml.tuning_tools.dispersion",
            "name": "DEFAULT_DISPERSION",
            "bpm_array_name": "BPM",
            "rf_plant_name": "RF",
            "frequency_delta": 100.0,
        },
        {
            "type": "pyaml.tuning_tools.tune_response_matrix",
            "name": "DEFAULT_TUNE_RESPONSE_MATRIX",
            "quad_array_name": "QF",
            "betatron_tune_name": "TUNE",
            "quad_delta": 0.01,
        },
        {
            "type": "pyaml.tuning_tools.chromaticity_response_matrix",
            "name": "DEFAULT_CHROMATICITY_RESPONSE_MATRIX",
            "sextu_array_name": "SF",
            "chromaticity_name": "CHROM",
            "sextu_delta": 0.1,
        },
    ],
}

#: pyAML's bipolar tool per kind, and the setpoint it steps first.
BIPOLAR: dict[str, tuple[str, str]] = {
    "orm": ("DEFAULT_ORBIT_RESPONSE_MATRIX", "HCM_001:sp"),
    "dispersion": ("DEFAULT_DISPERSION", "RF:freq"),
}


@pytest.fixture(scope="module")
def bipolar_sr() -> Accelerator:
    return Accelerator.from_dict(json.loads(json.dumps(BIPOLAR_CONFIG)))


@pytest.mark.parametrize("kind", list(BIPOLAR))
class TestInterruptedBipolar:
    """pyAML's bipolar orm and dispersion put the stepped setpoint back when stopped."""

    def test_a_completed_run_reports_every_setpoint_written_back(
        self, kind: str, bipolar_sr: Accelerator, connector: ModelConnector
    ) -> None:
        tool = bipolar_sr.live.tool.get(BIPOLAR[kind][0])

        run = run_tool(tool.measure)

        assert run.completed is True
        assert connector.setpoints() == _home()
        assert run.moved, "the run stepped the machine"
        assert run.restored == tuple(run.moved)

    def test_a_callback_stop_puts_the_stepped_setpoint_back_and_reports_it(
        self, kind: str, bipolar_sr: Accelerator, connector: ModelConnector
    ) -> None:
        name, stepped = BIPOLAR[kind]
        stopped_after: list[int] = []
        displaced: list[dict[str, float]] = []

        def stop_once_moved(action: Action, _data: dict[str, Any]) -> bool:
            if action is Action.APPLY and connector.puts and not stopped_after:
                stopped_after.append(len(connector.puts))
                displaced.append(connector.setpoints())
                return False
            return True

        tool = bipolar_sr.live.tool.get(name)
        run = run_tool(tool.measure, callback=stop_once_moved)

        assert run.completed is False
        assert displaced[0][stepped] != pytest.approx(SETPOINTS[stepped], rel=0, abs=1e-9), (
            "the setpoint was off its starting value when the run was stopped"
        )
        assert connector.puts[stopped_after[0] :] == [
            (stepped, pytest.approx(SETPOINTS[stepped], rel=0, abs=1e-9))
        ], "the one write after the stop puts the stepped setpoint back"
        assert connector.setpoints() == _home()
        assert run.moved == {stepped: pytest.approx(SETPOINTS[stepped])}
        assert run.restored == (stepped,)
        assert tool._callback is None

    def test_a_ctrl_c_puts_the_stepped_setpoint_back_and_the_interrupt_carries_it(
        self, kind: str, bipolar_sr: Accelerator, connector: ModelConnector
    ) -> None:
        name, stepped = BIPOLAR[kind]
        connector.on_put = lambda _address: _run.request_abort()

        with pytest.raises(KeyboardInterrupt) as info:
            run_tool(bipolar_sr.live.tool.get(name).measure)

        assert connector.setpoints() == _home()
        assert info.value.moved_setpoints == {  # type: ignore[attr-defined]
            stepped: pytest.approx(SETPOINTS[stepped])
        }
        assert info.value.restored_setpoints == (stepped,)  # type: ignore[attr-defined]

    def test_a_write_back_that_fails_is_not_reported_as_written_back(
        self, kind: str, bipolar_sr: Accelerator, connector: ModelConnector
    ) -> None:
        name, stepped = BIPOLAR[kind]
        real_put = connector._put

        def stop_once_moved(action: Action, _data: dict[str, Any]) -> bool:
            if action is Action.APPLY and connector.puts:

                def failing(_address: str, _value: Any) -> None:
                    raise RuntimeError("the channel dropped")

                connector._put = failing  # type: ignore[method-assign]
                return False
            return True

        try:
            with pytest.raises(Exception) as info:
                run_tool(bipolar_sr.live.tool.get(name).measure, callback=stop_once_moved)
        finally:
            connector._put = real_put  # type: ignore[method-assign]

        assert stepped in info.value.moved_setpoints  # type: ignore[attr-defined]
        assert info.value.restored_setpoints == ()  # type: ignore[attr-defined]
        assert connector.setpoints() != _home(), "the stepped setpoint stayed where it stopped"


#: Every pyAML tool that puts back what it was stepping, and the setpoint it steps first.
OWN_TOOLS: dict[str, tuple[str, str]] = {
    **BIPOLAR,
    "trm": ("DEFAULT_TUNE_RESPONSE_MATRIX", "QF_001:sp"),
    "crm": ("DEFAULT_CHROMATICITY_RESPONSE_MATRIX", "SF_001:sp"),
    "chromaticity_monitor": ("CHROM", "RF:freq"),
}


def _stepped(connector: ModelConnector, address: str) -> bool:
    """Whether ``address`` has been written; a tool may move another setpoint first."""
    return any(put == address for put, _value in connector.puts)


@pytest.mark.parametrize("kind", list(OWN_TOOLS))
class TestStoppedOrFailedOwnTool:
    """Each pyAML tool puts the setpoint it was stepping back when it stops or fails.

    What the run reports comes from the writes the connector saw, so every
    assertion on ``restored`` is paired with one on the machine.
    """

    def test_a_callback_stop_puts_the_stepped_setpoint_back_and_reports_it(
        self, kind: str, bipolar_sr: Accelerator, connector: ModelConnector
    ) -> None:
        name, stepped = OWN_TOOLS[kind]
        displaced: list[dict[str, float]] = []

        def stop_once_moved(action: Action, _data: dict[str, Any]) -> bool:
            if action is Action.APPLY and _stepped(connector, stepped) and not displaced:
                displaced.append(connector.setpoints())
                return False
            return True

        run = run_tool(bipolar_sr.live.tool.get(name).measure, callback=stop_once_moved)

        assert run.completed is False
        assert displaced[0][stepped] != pytest.approx(SETPOINTS[stepped], rel=0, abs=1e-9), (
            "the setpoint was off its starting value when the run was stopped"
        )
        assert connector.setpoints() == _home()
        assert run.moved[stepped] == pytest.approx(SETPOINTS[stepped])
        assert set(run.restored) == set(run.moved)

    def test_a_failed_run_puts_the_stepped_setpoint_back_and_the_error_carries_it(
        self, kind: str, bipolar_sr: Accelerator, connector: ModelConnector
    ) -> None:
        name, stepped = OWN_TOOLS[kind]
        displaced: list[dict[str, float]] = []
        real_read = connector.read_channel

        async def failing_once_moved(channel_address: str, timeout: float | None = None) -> Any:
            if channel_address in READINGS and _stepped(connector, stepped):
                if not displaced:
                    displaced.append(connector.setpoints())
                raise RuntimeError("the reading dropped")
            return await real_read(channel_address, timeout)

        connector.read_channel = failing_once_moved  # type: ignore[method-assign]
        try:
            with pytest.raises(Exception) as info:
                run_tool(bipolar_sr.live.tool.get(name).measure)
        finally:
            connector.read_channel = real_read  # type: ignore[method-assign]

        assert not isinstance(info.value, KeyboardInterrupt), "the run failed; nobody stopped it"
        assert displaced[0][stepped] != pytest.approx(SETPOINTS[stepped], rel=0, abs=1e-9), (
            "the setpoint was off its starting value when the reading failed"
        )
        assert connector.setpoints() == _home()
        moved = info.value.moved_setpoints  # type: ignore[attr-defined]
        assert stepped in moved
        assert set(info.value.restored_setpoints) == set(moved)  # type: ignore[attr-defined]

    def test_a_failed_run_whose_write_back_fails_reports_nothing_written_back(
        self, kind: str, bipolar_sr: Accelerator, connector: ModelConnector
    ) -> None:
        name, stepped = OWN_TOOLS[kind]
        real_read, real_put = connector.read_channel, connector._put

        async def failing_once_moved(channel_address: str, timeout: float | None = None) -> Any:
            if channel_address in READINGS and _stepped(connector, stepped):

                def failing(_address: str, _value: Any) -> None:
                    raise RuntimeError("the channel dropped")

                connector._put = failing  # type: ignore[method-assign]
                raise RuntimeError("the reading dropped")
            return await real_read(channel_address, timeout)

        connector.read_channel = failing_once_moved  # type: ignore[method-assign]
        try:
            with pytest.raises(Exception) as info:
                run_tool(bipolar_sr.live.tool.get(name).measure)
        finally:
            connector.read_channel = real_read  # type: ignore[method-assign]
            connector._put = real_put  # type: ignore[method-assign]

        assert stepped in info.value.moved_setpoints  # type: ignore[attr-defined]
        assert info.value.restored_setpoints == ()  # type: ignore[attr-defined]
        assert connector.setpoints() != _home(), "the stepped setpoint stayed where it stopped"


class TestCalls:
    """Each path makes exactly the call it is pinned to."""

    @pytest.fixture
    def recorded(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, Any]]]:
        calls: dict[str, list[dict[str, Any]]] = {"measure_ORM": [], "measure_dispersion": []}
        for name in calls:
            real = getattr(measure_mod, name)

            def spy(interface: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
                calls[_name].append({"interface": interface, **kwargs})
                return _real(interface, **kwargs)

            monkeypatch.setattr(measure_mod, name, spy)
        return calls

    def test_orm_is_one_unipolar_pysc_call_with_a_delta_per_corrector(
        self, sr: Accelerator, connector: ModelConnector, recorded: dict[str, Any]
    ) -> None:
        del connector
        measurement = StepMeasurement.orm(
            sr.live,
            bpm_array="BPM",
            correctors=["VCM_001", "HCM_001"],
            deltas=[3e-4, 1e-4],
            set_wait_time=0.0,
            n_avg_meas=2,
        )
        run_tool(measurement.measure)

        (call,) = recorded["measure_ORM"]
        assert call["corrector_names"] == ["VCM_001", "HCM_001"]
        assert call["delta"] == [3e-4, 1e-4]
        assert call["bipolar"] is False
        assert call["skip_save"] is True
        assert call["shots_per_orbit"] == 2
        assert recorded["measure_dispersion"] == []

    def test_dispersion_is_one_unipolar_pysc_call_on_the_rf_plant(
        self, sr: Accelerator, connector: ModelConnector, recorded: dict[str, Any]
    ) -> None:
        del connector
        run_tool(
            StepMeasurement.dispersion(sr.live, bpm_array="BPM", rf_plant="RF", delta=50.0).measure
        )

        (call,) = recorded["measure_dispersion"]
        assert call["interface"].rf_plant_name == "RF"
        assert call["delta"] == 50.0
        assert call["bipolar"] is False
        assert call["skip_save"] is True
        assert recorded["measure_ORM"] == []

    @pytest.mark.parametrize("kind", ["orm", "dispersion"])
    def test_the_settle_time_is_the_interface_wait(
        self, kind: str, sr: Accelerator, connector: ModelConnector, recorded: dict[str, Any]
    ) -> None:
        del connector
        if kind == "orm":
            measurement = StepMeasurement.orm(
                sr.live, bpm_array="BPM", correctors=["HCM_001"], deltas=[1e-4], set_wait_time=0.25
            )
        else:
            measurement = StepMeasurement.dispersion(
                sr.live, bpm_array="BPM", rf_plant="RF", delta=10.0, set_wait_time=0.25
            )
        with patch("pyaml.external.pySC_interface.time.sleep"):
            run_tool(measurement.measure)

        (call,) = recorded["measure_ORM" if kind == "orm" else "measure_dispersion"]
        assert call["interface"].set_wait_time == 0.25

    @pytest.mark.parametrize("kind", ["trm", "crm"])
    def test_a_group_steps_every_member_in_one_write_and_calls_no_pysc(
        self,
        kind: str,
        sr: Accelerator,
        connector: ModelConnector,
        recorded: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sleeps: list[float] = []
        monkeypatch.setattr(measure_mod, "_sleep", sleeps.append)
        batches: list[list[str]] = []
        real_write_channels = osprey.runtime.write_channels

        def write_channels(channel_values: dict[str, Any], **kwargs: Any) -> Any:
            batches.append(sorted(channel_values))
            return real_write_channels(channel_values, **kwargs)

        monkeypatch.setattr(osprey.runtime, "write_channels", write_channels)
        group, monitor = ("QF", "TUNE") if kind == "trm" else ("SF", "CHROM")
        members = sorted(f"{name}:sp" for name in (QUADS if kind == "trm" else SEXTS))
        if kind == "trm":
            measurement = StepMeasurement.trm(
                sr.live, groups=[group], delta=0.01, tune_monitor=monitor, set_wait_time=0.5
            )
        else:
            measurement = StepMeasurement.crm(
                sr.live, groups=[group], delta=0.1, chromaticity_monitor=monitor, set_wait_time=0.5
            )

        run_tool(measurement.measure)

        assert batches == [members, members], "one step out and one step back, each one write"
        assert recorded == {"measure_ORM": [], "measure_dispersion": []}
        assert sleeps == [0.5, 0.5]
        assert connector.setpoints() == _home()


#: The readback the facility pairs with the RF frequency in the settle cases.
RF_READBACK = "RF:freq:rb"

#: The tolerance the facility states for each setpoint the settle cases step.
TOLERANCES: dict[str, tuple[str, float | None]] = {
    **{f"{name}:sp": (f"{name}:rb", 1e-6) for name in ("HCM_001", "VCM_001", *QUADS, *SEXTS)},
    "RF:freq": (RF_READBACK, 1e-3),
}


class LaggingConnector(ModelConnector):
    """The model machine, whose readbacks follow a write only after ``lag`` reads each.

    Each setpoint's readback is the one :data:`TOLERANCES` pairs it with. ``stuck``
    names readbacks that never follow. Every event a test orders is appended to
    ``events``: ``("put", address)`` before a value lands and ``("poll", address)``
    for each readback read.
    """

    def __init__(self, lag: int, stuck: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.lag = lag
        self.stuck = set(stuck)
        self.pairs = {setpoint: pair for setpoint, (pair, _) in TOLERANCES.items()}
        for setpoint, pair in self.pairs.items():
            self._state.setdefault(pair, self._state[setpoint])
        self.pending: dict[str, tuple[Any, int]] = {}
        self.events: list[tuple[str, Any]] = []
        self.on_put = lambda address: self.events.append(("put", address))

    async def read_channel(self, channel_address: str, timeout: float | None = None):
        if channel_address in self.pairs.values():
            self.events.append(("poll", channel_address))
            if channel_address in self.pending:
                value, remaining = self.pending[channel_address]
                if remaining > 0:
                    self.pending[channel_address] = (value, remaining - 1)
                else:
                    del self.pending[channel_address]
                    self._state[channel_address] = value
        return await super().read_channel(channel_address, timeout)

    def _put(self, channel_address: str, value: Any) -> None:
        readback = self.pairs.get(channel_address)
        before = self._state.get(readback) if readback is not None else None
        super()._put(channel_address, value)
        if readback is not None:
            self._state[readback] = before
            if readback not in self.stuck:
                self.pending[readback] = (value, self.lag)


#: Each stepped path the settle cases run: kind -> (builder, the readbacks it settles).
SETTLED_PATHS: dict[str, tuple[Callable[[Any], StepMeasurement], tuple[str, ...]]] = {
    "trm": (
        lambda holder: StepMeasurement.trm(
            holder, groups=["QF"], delta=0.01, tune_monitor="TUNE", set_wait_time=0.5
        ),
        tuple(f"{name}:rb" for name in QUADS),
    ),
    "orm": (
        lambda holder: StepMeasurement.orm(
            holder, bpm_array="BPM", correctors=["HCM_001"], deltas=[1e-4], set_wait_time=0.5
        ),
        ("HCM_001:rb",),
    ),
    "dispersion": (
        lambda holder: StepMeasurement.dispersion(
            holder, bpm_array="BPM", rf_plant="RF", delta=50.0, set_wait_time=0.5
        ),
        (RF_READBACK,),
    ),
}


class TestSettle:
    """A measurement step whose setpoint states a tolerance waits for its readback."""

    @pytest.fixture
    def lagging(
        self, monkeypatch: pytest.MonkeyPatch, guarded_repo: Path
    ) -> Iterator[Callable[..., LaggingConnector]]:
        """Serve a lagging machine under a ``pyaml_measure`` hold, its tolerances planted."""
        plant_facility(guarded_repo, {**UNTOLERANCED, **TOLERANCES})
        monkeypatch.setattr(osprey.runtime, "_limits_validator", None)
        clock = Clock.install(monkeypatch)
        served: list[LaggingConnector] = []

        def serve(lag: int, stuck: tuple[str, ...] = ()) -> LaggingConnector:
            machine = LaggingConnector(lag, stuck)
            machine.clock = clock  # type: ignore[attr-defined]
            served.append(machine)
            return machine

        with (
            measure_hold(),
            patch("osprey.runtime._get_connector", new_callable=AsyncMock) as get,
        ):
            get.side_effect = lambda *_a, **_k: served[-1]
            yield serve
        assert _run.moved() == {}

    @pytest.mark.parametrize("kind", list(SETTLED_PATHS))
    def test_each_step_settles_before_its_wait(
        self,
        kind: str,
        sr: Accelerator,
        lagging: Callable[..., LaggingConnector],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        machine = lagging(lag=2)

        def wait(seconds: float) -> None:
            machine.events.append(("wait", seconds))

        monkeypatch.setattr(measure_mod, "_sleep", wait)
        monkeypatch.setattr(pysc_interface_mod, "time", SimpleNamespace(sleep=wait))
        build, readbacks = SETTLED_PATHS[kind]

        run = run_tool(build(sr.live).measure)

        assert run.completed is True
        waits = [i for i, event in enumerate(machine.events) if event == ("wait", 0.5)]
        assert len(waits) == 2, "one wait after the step out, one after the step back"
        start = 0
        for wait_at in waits:
            step = machine.events[start:wait_at]
            puts = [i for i, event in enumerate(step) if event[0] == "put"]
            polls = [i for i, event in enumerate(step) if event[0] == "poll"]
            assert puts and polls, step
            assert max(puts) < min(polls), "every put precedes the readback polls"
            assert [step[i] for i in polls] == [
                ("poll", readback) for _ in range(3) for readback in readbacks
            ], "two lagging polls of each readback, then the settled one, before the wait"
            start = wait_at + 1
        assert machine.pending == {}
        assert machine.clock.pauses == [pytest.approx(0.05)] * 4  # type: ignore[attr-defined]

    @pytest.mark.parametrize(
        ("kind", "stuck", "stepped"),
        [
            ("trm", "QF_002:rb", ("QF_001:sp", "QF_002:sp")),
            ("orm", "HCM_001:rb", ("HCM_001:sp",)),
            ("dispersion", RF_READBACK, ("RF:freq",)),
        ],
    )
    def test_an_unsettled_step_ends_the_run_reporting_what_moved(
        self,
        kind: str,
        stuck: str,
        stepped: tuple[str, ...],
        sr: Accelerator,
        lagging: Callable[..., LaggingConnector],
    ) -> None:
        machine = lagging(lag=0, stuck=(stuck,))
        failing = next(setpoint for setpoint in stepped if TOLERANCES[setpoint][0] == stuck)

        with pytest.raises(OspreyWriteFailed) as info:
            run_tool(SETTLED_PATHS[kind][0](sr.live).measure)

        assert info.value.channel_address == failing
        assert stuck in info.value.reason
        moved = info.value.moved_setpoints  # type: ignore[attr-defined]
        assert set(moved) == set(stepped), "the failure lists what moved"
        assert moved[failing] == pytest.approx(SETPOINTS[failing])
        assert [address for address, _ in machine.puts] == list(stepped), (
            "the step out only: nothing is written back"
        )


class TestArguments:
    """A measurement missing what its kind needs is refused before it can run."""

    @pytest.mark.parametrize(
        ("kind", "kwargs", "message"),
        [
            ("orm", {"correctors": ["HCM_001"], "deltas": [1e-4]}, "needs a BPM array"),
            ("orm", {"bpm_array": "BPM", "deltas": []}, "at least one corrector"),
            (
                "orm",
                {"bpm_array": "BPM", "correctors": ["HCM_001"], "deltas": [1e-4, 1e-4]},
                "one delta per corrector",
            ),
            (
                "orm",
                {"bpm_array": "BPM", "correctors": ["HCM_001"], "deltas": [0.0]},
                "nonzero delta",
            ),
            ("dispersion", {"bpm_array": "BPM", "delta": 10.0}, "needs an RF plant"),
            ("dispersion", {"bpm_array": "BPM", "rf_plant": "RF"}, "nonzero step"),
            ("trm", {"delta": 0.01, "tune_monitor": "TUNE"}, "at least one group"),
            ("trm", {"groups": ["QF"], "delta": 0.01}, "needs a tune monitor"),
            ("crm", {"groups": ["SF"], "delta": 0.1}, "needs a chromaticity monitor"),
            ("bba", {}, "unknown measurement kind"),
        ],
    )
    def test_a_missing_or_inconsistent_argument_is_refused(
        self, sr: Accelerator, kind: str, kwargs: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            StepMeasurement(sr.live, kind, **kwargs)
