"""The pyat engine's readout errors and supply calibration.

The errors live on the deck elements as attributes; a monitor reading is the
solved truth plus whatever motion the caller adds, read out through
:func:`~osprey.simulation.engines.pyat_errors.readout`. The reference every
reading is held to is the closed-form
:func:`~osprey.simulation.engines.pyat_errors.bpm_read`, called on the same
truth plus motion with its noise and calibration error off, after
:func:`~osprey.simulation.engines.pyat_errors.rolled` has turned it.
``bpm_read`` itself is held to its written-out expression in
:class:`TestBpmReadFormula`, and ``rolled`` in :class:`TestRolled`.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import at
import numpy as np
import pytest
import yaml
from lume_pyat.model import LUMEPyATModel
from lume_pyat.simulator import PyATSimulator

from osprey.simulation.engines import pyat_errors
from osprey.simulation.engines.pyat_errors import bpm_read as reference_bpm_read
from osprey.simulation.engines.pyat_errors import (
    magnet_cal,
    monitor_reads,
    readout,
    rolled,
    supply_attribute,
)
from osprey.simulation.engines.pyat_variables import (
    EV_PER_GEV,
    variable_from_wiring,
)
from osprey_connectors.simulation.engines import Linear, to_hardware, to_physics, wired_channels

#: The committed demo's facility tree.
DEMO = Path(__file__).resolve().parents[2] / "src/osprey/templates/facilities/example"

MONITOR = "BPM03"
X_ADDRESS = "SR:DIAG:BPM:03:POSITION:X"
Y_ADDRESS = "SR:DIAG:BPM:03:POSITION:Y"
OTHER_X_ADDRESS = "SR:DIAG:BPM:04:POSITION:X"
QUADRUPOLE_ADDRESS = "SR:MAG:QF:01:CURRENT:SP"
CORRECTOR_ADDRESS = "SR:MAG:HCM:01:CURRENT:SP"

#: Beam motion added to the truth before the readout, in the published unit.
MOTION = {X_ADDRESS: 2.5e-4, Y_ADDRESS: -1.5e-4, OTHER_X_ADDRESS: 4.0e-5}

#: Every readout attribute at identity, keyed by the reference's keyword.
IDENTITY = {
    "offset_x": 0.0,
    "offset_y": 0.0,
    "gain_x": 1.0,
    "gain_y": 1.0,
    "polarity_x": 1.0,
    "polarity_y": 1.0,
    "noise_x": 0.0,
    "noise_y": 0.0,
}


def attribute_of(keyword: str) -> str:
    """The element attribute a reference keyword is held under."""
    return "readout_roll" if keyword == "roll" else f"readout_{keyword}"


@pytest.fixture(scope="module")
def records() -> dict[str, dict[str, Any]]:
    models = yaml.safe_load((DEMO / "simulation" / "models.yaml").read_text(encoding="utf-8"))
    sr = next(model for model in models if model["name"] == "SR")
    return {record["address"]: record for record in wired_channels(sr["wiring"])}


def deck_energy(simulator: PyATSimulator) -> float:
    return float(simulator.lattice.energy) / EV_PER_GEV


@pytest.fixture
def model(records) -> LUMEPyATModel:
    """The demo deck with BPM03's two readings and one reading of BPM04."""
    return demo_model(records)


def demo_model(records: dict[str, dict[str, Any]]) -> LUMEPyATModel:
    """A fresh model of the demo deck with BPM03's two readings and one of BPM04."""
    simulator = PyATSimulator(at.load_lattice(str(DEMO / "simulation" / "decks" / "SR.json")))
    energy = deck_energy(simulator)
    variables = [
        variable_from_wiring(records[address], deck_energy_gev=energy)
        for address in (X_ADDRESS, Y_ADDRESS, OTHER_X_ADDRESS)
    ]
    return LUMEPyATModel(simulator=simulator, action_variables=variables)


def moving_truth(model: LUMEPyATModel) -> dict[str, float]:
    truth = model.get(sorted(MOTION))
    return {address: float(truth[address]) + MOTION[address] for address in MOTION}


def seed(model: LUMEPyATModel, element: str, errors: dict[str, float]) -> None:
    target = model.simulator.element(element)
    for keyword, value in errors.items():
        setattr(target, attribute_of(keyword), value)


def reference(values: dict[str, float], errors: dict[str, float]) -> tuple[float, float]:
    """The reading of an identity-conversion monitor: the roll, then the capture chain."""
    chain = dict(errors)
    x, y = rolled(values[X_ADDRESS], values[Y_ADDRESS], chain.pop("roll", 0.0))
    return reference_bpm_read(
        x,
        y,
        **{**IDENTITY, **chain},
        cal_x=0.0,
        cal_y=0.0,
        normal_x=0.0,
        normal_y=0.0,
    )


#: The true position the formula cases read, unless a case states another.
TRUE_X = 1.0e-3
TRUE_Y = 2.0e-3


def _read(x: float, y: float, **errors: float) -> tuple[float, float]:
    """The reference reading with every error at identity except ``errors``."""
    return reference_bpm_read(
        x,
        y,
        **{
            **IDENTITY,
            "cal_x": 0.0,
            "cal_y": 0.0,
            "normal_x": 0.0,
            "normal_y": 0.0,
            **errors,
        },
    )


class TestBpmReadFormula:
    """``bpm_read`` against its expression written out as plain arithmetic."""

    def test_an_offset_alone_is_subtracted_from_the_true_position(self) -> None:
        read = _read(TRUE_X, TRUE_Y, offset_x=1.0e-4, offset_y=2.0e-4)

        assert read == pytest.approx((1.0e-3 - 1.0e-4, 2.0e-3 - 2.0e-4), abs=1e-15)

    def test_a_gain_alone_scales_the_true_position(self) -> None:
        read = _read(TRUE_X, TRUE_Y, gain_x=1.5, gain_y=0.8)

        assert read == pytest.approx((1.0e-3 * 1.5, 2.0e-3 * 0.8), abs=1e-15)

    def test_a_polarity_of_minus_one_negates_its_axis_only(self) -> None:
        read = _read(TRUE_X, TRUE_Y, polarity_x=-1.0)

        assert read == pytest.approx((-1.0e-3, 2.0e-3), abs=1e-15)

    def test_a_calibration_error_scales_by_one_plus_the_error(self) -> None:
        read = _read(TRUE_X, TRUE_Y, cal_x=0.3, cal_y=-0.1)

        assert read == pytest.approx((1.0e-3 * 1.3, 2.0e-3 * 0.9), abs=1e-15)

    def test_noise_is_its_width_times_the_given_normal_draw(self) -> None:
        read = _read(0.0, 0.0, noise_x=1.0e-6, noise_y=2.0e-6, normal_x=0.5, normal_y=-1.25)

        assert read == pytest.approx((1.0e-6 * 0.5, 2.0e-6 * -1.25), abs=1e-15)

    def test_the_reading_offsets_then_calibrates_and_flips_then_adds_noise_then_gains(
        self,
    ) -> None:
        """Every step on at once, so each order between two steps changes the number.

        The position (-2e-3, 1e-3) is already turned by the roll. With the
        stated order the reading is (5.461e-3, 5.3875e-4); multiplying the gain
        before adding the noise would give x = 5.4605e-3, and calibrating before
        subtracting the offset would give yet another x.
        """
        read = _read(
            -2.0e-3,
            1.0e-3,
            offset_x=1.0e-4,
            offset_y=-2.0e-4,
            cal_x=0.3,
            cal_y=-0.1,
            polarity_x=-1.0,
            polarity_y=1.0,
            noise_x=1.0e-6,
            noise_y=2.0e-6,
            normal_x=0.5,
            normal_y=-1.25,
            gain_x=2.0,
            gain_y=0.5,
        )

        expected_x = ((-2.0e-3 - 1.0e-4) * 1.3 * -1.0 + 1.0e-6 * 0.5) * 2.0
        expected_y = ((1.0e-3 + 2.0e-4) * 0.9 * 1.0 + 2.0e-6 * -1.25) * 0.5
        assert read == pytest.approx((expected_x, expected_y), abs=1e-15)
        assert read == pytest.approx((5.461e-3, 5.3875e-4), abs=1e-15)


class TestRolled:
    """``rolled`` turns the beam position counterclockwise about the beam axis."""

    def test_a_roll_rotates_the_true_position_counterclockwise(self) -> None:
        turned = rolled(TRUE_X, TRUE_Y, 0.3)

        expected_x = math.cos(0.3) * 1.0e-3 - math.sin(0.3) * 2.0e-3
        expected_y = math.sin(0.3) * 1.0e-3 + math.cos(0.3) * 2.0e-3
        assert turned == pytest.approx((expected_x, expected_y), abs=1e-15)

    def test_a_quarter_roll_reads_a_horizontal_position_as_vertical(self) -> None:
        turned = rolled(1.0e-3, 0.0, math.pi / 2)

        assert turned == pytest.approx((0.0, 1.0e-3), abs=1e-15)


class TestReadout:
    @pytest.mark.parametrize(
        "errors",
        [
            pytest.param({"offset_x": 3.0e-4, "offset_y": -1.0e-4}, id="offset"),
            pytest.param({"gain_x": 1.07, "gain_y": 0.91}, id="gain"),
            pytest.param({"roll": 0.3}, id="roll"),
            pytest.param({"polarity_x": -1.0, "polarity_y": -1.0}, id="polarity"),
        ],
    )
    def test_a_reading_matches_the_serving_formula(self, model, errors) -> None:
        values = moving_truth(model)
        seed(model, MONITOR, errors)

        read = readout(model, values, 1_000)

        expected_x, expected_y = reference(values, errors)
        assert read[X_ADDRESS] == pytest.approx(expected_x, abs=1e-12)
        assert read[Y_ADDRESS] == pytest.approx(expected_y, abs=1e-12)

    def test_an_unseeded_monitor_reads_what_it_is_given(self, model) -> None:
        values = moving_truth(model)

        assert readout(model, values, 1_000) == pytest.approx(values, abs=1e-15)

    def test_a_quarter_roll_reads_a_horizontal_beam_as_vertical(self, model) -> None:
        seed(model, MONITOR, {"roll": math.pi / 2})

        read = readout(model, {X_ADDRESS: 1.0e-3, Y_ADDRESS: 0.0}, 1_000)

        assert read[X_ADDRESS] == pytest.approx(0.0, abs=1e-15)
        assert read[Y_ADDRESS] == pytest.approx(1.0e-3, abs=1e-15)

    def test_an_error_on_one_monitor_leaves_the_next_alone(self, model) -> None:
        values = moving_truth(model)
        seed(model, MONITOR, {"offset_x": 1.0, "gain_x": 2.0})

        read = readout(model, values, 1_000)

        assert read[OTHER_X_ADDRESS] == values[OTHER_X_ADDRESS]

    def test_noise_differs_between_two_times(self, model) -> None:
        values = moving_truth(model)
        seed(model, MONITOR, {"noise_x": 1.0e-5})

        first = readout(model, values, 1_000)
        second = readout(model, values, 1_001)

        assert first[X_ADDRESS] != second[X_ADDRESS]
        assert first[Y_ADDRESS] == second[Y_ADDRESS] == values[Y_ADDRESS]

    def test_noise_repeats_at_one_time(self, model) -> None:
        values = moving_truth(model)
        seed(model, MONITOR, {"noise_x": 1.0e-5, "noise_y": 2.0e-5})

        assert readout(model, values, 1_000) == readout(model, values, 1_000)

    def test_a_reading_not_handed_in_is_not_returned(self, model) -> None:
        read = readout(model, {X_ADDRESS: 1.0e-3, Y_ADDRESS: 0.0}, 1_000)

        assert set(read) == {X_ADDRESS, Y_ADDRESS}

    def test_half_a_pair_is_refused(self, model) -> None:
        with pytest.raises(ValueError, match=Y_ADDRESS):
            readout(model, {X_ADDRESS: 1.0e-3}, 1_000)


#: Two conversions that differ per plane, one with an offset, so turning the
#: published pair and turning the beam position give different readings.
CONVERTED = {
    X_ADDRESS: {"gain": 2.0e-3, "offset": -1.0e-4},
    Y_ADDRESS: {"gain": 1.0e-3, "offset": 0.0},
}
CONVERTED_ROLL = 0.3
#: Beam motion on the converted readings, in their published unit.
CONVERTED_MOTION = {X_ADDRESS: 0.25, Y_ADDRESS: -0.15}


def converted_model(
    records: dict[str, dict[str, Any]], addresses: tuple[str, ...] = (X_ADDRESS, Y_ADDRESS)
) -> LUMEPyATModel:
    """The demo deck with BPM03's readings copied onto the linear conversions in ``CONVERTED``."""
    simulator = PyATSimulator(at.load_lattice(str(DEMO / "simulation" / "decks" / "SR.json")))
    energy = deck_energy(simulator)
    variables = []
    for address in addresses:
        record = copy.deepcopy(records[address])
        record["calibration"]["curve"] = {"linear": dict(CONVERTED[address])}
        variables.append(variable_from_wiring(record, deck_energy_gev=energy))
    return LUMEPyATModel(simulator=simulator, action_variables=variables)


def curve_of(address: str) -> Linear:
    return Linear(**CONVERTED[address])


def physics_of(address: str, published: float) -> float:
    return to_physics(curve_of(address), published)


def published_of(address: str, physics: float) -> float:
    return to_hardware(curve_of(address), None, physics)


class TestReadoutOnAConvertedMonitor:
    """A roll turns the beam position in the deck's unit, before the monitor's conversion."""

    @pytest.fixture
    def converted(self, records) -> LUMEPyATModel:
        return converted_model(records)

    @staticmethod
    def published_truth(model: LUMEPyATModel) -> dict[str, float]:
        truth = model.get(sorted(CONVERTED_MOTION))
        return {address: float(truth[address]) + CONVERTED_MOTION[address] for address in truth}

    def test_a_roll_turns_the_beam_position_before_the_published_unit(self, converted) -> None:
        values = self.published_truth(converted)
        seed(converted, MONITOR, {"roll": CONVERTED_ROLL})

        read = readout(converted, values, 1_000)

        turned_x, turned_y = rolled(
            physics_of(X_ADDRESS, values[X_ADDRESS]),
            physics_of(Y_ADDRESS, values[Y_ADDRESS]),
            CONVERTED_ROLL,
        )
        assert read[X_ADDRESS] == pytest.approx(published_of(X_ADDRESS, turned_x), abs=1e-12)
        assert read[Y_ADDRESS] == pytest.approx(published_of(Y_ADDRESS, turned_y), abs=1e-12)
        on_published = rolled(values[X_ADDRESS], values[Y_ADDRESS], CONVERTED_ROLL)
        assert abs(read[X_ADDRESS] - on_published[0]) > 1e-9
        assert abs(read[Y_ADDRESS] - on_published[1]) > 1e-9

    def test_offset_and_gain_act_on_the_published_reading_after_the_roll(self, converted) -> None:
        values = self.published_truth(converted)
        seed(converted, MONITOR, {"roll": CONVERTED_ROLL, "offset_x": 3.0e-2, "gain_x": 1.07})

        read = readout(converted, values, 1_000)

        turned_x, _ = rolled(
            physics_of(X_ADDRESS, values[X_ADDRESS]),
            physics_of(Y_ADDRESS, values[Y_ADDRESS]),
            CONVERTED_ROLL,
        )
        expected = 1.07 * (published_of(X_ADDRESS, turned_x) - 3.0e-2)
        assert read[X_ADDRESS] == pytest.approx(expected, abs=1e-12)

    def test_an_unrolled_monitor_never_leaves_its_published_unit(self, converted) -> None:
        values = self.published_truth(converted)
        seed(converted, MONITOR, {"offset_x": 3.0e-2, "offset_y": -1.0e-2})

        read = readout(converted, values, 1_000)

        expected = reference(values, {"offset_x": 3.0e-2, "offset_y": -1.0e-2})
        assert (read[X_ADDRESS], read[Y_ADDRESS]) == expected

    def test_a_monitor_wired_on_one_plane_rolls_from_on_axis(self, records) -> None:
        model = converted_model(records, (X_ADDRESS,))
        published_x = float(model.get([X_ADDRESS])[X_ADDRESS]) + CONVERTED_MOTION[X_ADDRESS]
        seed(model, MONITOR, {"roll": CONVERTED_ROLL})

        read = readout(model, {X_ADDRESS: published_x}, 1_000)

        expected = published_of(
            X_ADDRESS, math.cos(CONVERTED_ROLL) * physics_of(X_ADDRESS, published_x)
        )
        assert read[X_ADDRESS] == pytest.approx(expected, abs=1e-12)


class TestReadoutOverManyInstants:
    """The monitor map is read off the model's variables once per model."""

    @staticmethod
    def count_variable_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
        calls = [0]
        original = LUMEPyATModel.supported_variables

        def counted(self: LUMEPyATModel) -> Any:
            calls[0] += 1
            return original.fget(self)

        monkeypatch.setattr(LUMEPyATModel, "supported_variables", property(counted))
        return calls

    def test_the_variables_are_read_once_per_model(self, records, monkeypatch) -> None:
        first, second = demo_model(records), demo_model(records)
        values = moving_truth(first)
        calls = self.count_variable_reads(monkeypatch)

        for t_ms in range(1_000, 1_050):
            readout(first, values, t_ms)
        assert calls[0] == 1

        for t_ms in range(1_000, 1_050):
            readout(second, values, t_ms)
        assert calls[0] == 2

    def test_the_result_is_the_uncached_result(self, model) -> None:
        values = moving_truth(model)
        seed(model, MONITOR, {"noise_x": 1.0e-5, "offset_y": 2.0e-4})
        instants = range(1_000, 1_020)

        cached = [readout(model, values, t_ms) for t_ms in instants]
        uncached = []
        for t_ms in instants:
            pyat_errors._MONITORS.clear()
            uncached.append(readout(model, values, t_ms))

        assert cached == uncached

    def test_an_error_written_after_the_first_read_still_reads(self, model) -> None:
        values = moving_truth(model)
        before = readout(model, values, 1_000)
        seed(model, MONITOR, {"offset_x": 3.0e-4})

        after = readout(model, values, 1_000)

        assert after[X_ADDRESS] == pytest.approx(before[X_ADDRESS] - 3.0e-4, abs=1e-12)


class TestSupplyCalibration:
    def test_magnet_cal_scales_then_shifts(self) -> None:
        assert magnet_cal(300.0, factor=1.3, offset=2.0) == pytest.approx(392.0)

    @pytest.mark.parametrize(
        ("address", "element", "attribute", "index"),
        [
            (QUADRUPOLE_ADDRESS, "QF01", "PolynomB", 1),
            (CORRECTOR_ADDRESS, "HCM01", "KickAngle", 0),
        ],
    )
    def test_a_setpoint_lands_through_its_supply_calibration(
        self, records, address, element, attribute, index
    ) -> None:
        simulator = PyATSimulator(at.load_lattice(str(DEMO / "simulation" / "decks" / "SR.json")))
        record = records[address]
        gain = record["calibration"]["curve"]["linear"]["gain"]
        offset = record["calibration"]["curve"]["linear"]["offset"]
        variable = variable_from_wiring(
            record, deck_energy_gev=deck_energy(simulator), default_value=0.0
        )
        target = simulator.element(element)
        setattr(target, supply_attribute(address, "cal_factor"), 1.3)
        setattr(target, supply_attribute(address, "cal_offset"), 2.0)

        variable._set(simulator, 300.0)

        held = getattr(target, attribute)[index]
        assert held == pytest.approx(gain * (300.0 * 1.3 + 2.0) + offset, rel=1e-12)

    def test_an_element_with_no_supply_calibration_takes_the_setpoint(self, records) -> None:
        simulator = PyATSimulator(at.load_lattice(str(DEMO / "simulation" / "decks" / "SR.json")))
        record = records[QUADRUPOLE_ADDRESS]
        gain = record["calibration"]["curve"]["linear"]["gain"]
        offset = record["calibration"]["curve"]["linear"]["offset"]
        variable = variable_from_wiring(
            record, deck_energy_gev=deck_energy(simulator), default_value=0.0
        )

        variable._set(simulator, 300.0)

        held = simulator.element("QF01").PolynomB[1]
        assert held == pytest.approx(gain * 300.0 + offset, rel=1e-12)


class TestMonitorReads:
    """A monitor reads positions handed in the deck's unit through its orbit readings' chain."""

    X_M = np.array([1.0e-3, -2.0e-3, 0.0])
    Y_M = np.array([5.0e-4, 0.0, -1.0e-3])

    @pytest.fixture
    def converted(self, records) -> LUMEPyATModel:
        return converted_model(records)

    def test_an_unseeded_monitor_reads_the_positions_as_given(self, converted) -> None:
        x, y = monitor_reads(converted, MONITOR, self.X_M, self.Y_M)
        assert x is self.X_M and y is self.Y_M

    def test_arrays_read_as_the_orbit_reading_of_each_sample_does(self, converted) -> None:
        seed(
            converted,
            MONITOR,
            {"roll": CONVERTED_ROLL, "offset_x": 3.0e-2, "gain_x": 1.07, "polarity_y": -1.0},
        )
        x, y = monitor_reads(converted, MONITOR, self.X_M, self.Y_M)
        for sample in range(3):
            values = {
                X_ADDRESS: published_of(X_ADDRESS, self.X_M[sample]),
                Y_ADDRESS: published_of(Y_ADDRESS, self.Y_M[sample]),
            }
            read = readout(converted, values, 1_000)
            assert x[sample] == pytest.approx(physics_of(X_ADDRESS, read[X_ADDRESS]), abs=1e-15)
            assert y[sample] == pytest.approx(physics_of(Y_ADDRESS, read[Y_ADDRESS]), abs=1e-15)

    def test_noise_is_the_errors_width_times_the_draws_handed_in(self, converted) -> None:
        seed(converted, MONITOR, {"noise_x": 2.0e-2})
        draws = np.array([1.0, -1.0, 0.5])
        asked: list[str] = []

        def normals(axis: str) -> np.ndarray:
            asked.append(axis)
            return draws

        x, y = monitor_reads(converted, MONITOR, self.X_M, self.Y_M, normals=normals)
        assert asked == ["x"]
        # The width is in the published unit; the reading comes back in the deck's.
        gain = CONVERTED[X_ADDRESS]["gain"]
        np.testing.assert_allclose(x - self.X_M, gain * 2.0e-2 * draws, atol=1e-15)
        np.testing.assert_allclose(y, self.Y_M, atol=1e-18)

    def test_a_monitor_with_no_orbit_reading_reads_in_the_decks_unit(self, model) -> None:
        seed(model, "BPM05", {"offset_x": 1.0e-4})
        x, _ = monitor_reads(model, "BPM05", self.X_M, self.Y_M)
        np.testing.assert_allclose(x, self.X_M - 1.0e-4, atol=1e-18)
