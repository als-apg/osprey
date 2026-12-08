"""The sum input: a setpoint whose element takes the weighted sum of several written addresses.

A wiring record stating ``sum`` drives its element with its own written value
plus each listed input times its weight; a weight is a number or the address of
another written record. The record's paired readback reads the sum; the record
itself serves what was written to it. A record without ``sum`` is untouched.
"""

from __future__ import annotations

from typing import Any

import pytest

from osprey.facility.views.simulator import simulator_wiring
from osprey.simulation.engines import pyat as engine
from osprey_facility.records import FacilityRecords

MODEL = "SR"
CORRECTOR = "SR:MAG:HCM:01:CURRENT:SP"
CORRECTOR_READBACK = "SR:MAG:HCM:01:CURRENT:RB"
QUADRUPOLE = "SR:MAG:QF:01:CURRENT:SP"
TRIM = "TEST:SUM:TRIM"
FEED = "TEST:SUM:FEED"
GAIN = "TEST:SUM:GAIN"


@pytest.fixture(scope="module")
def demo(built_demo: Any) -> dict[str, Any]:
    """The SR model of the built demo: its wiring entries, deck and settings."""
    facility = built_demo.facility
    (model,) = [entry for entry in facility["models"] if entry["name"] == MODEL]
    return {
        "wiring": simulator_wiring(FacilityRecords(facility), MODEL),
        "deck": built_demo.facility_dir / model["deck"],
        "settings": model.get("settings"),
    }


def _input(address: str) -> dict[str, Any]:
    """An input record: written, naming no element, starting at 0."""
    return {"address": address, "direction": "write", "default": 0.0}


def _summed(demo: dict[str, Any], terms: list[dict[str, Any]], *inputs: str) -> list[dict]:
    """The demo's wiring with the corrector summing ``terms`` and each input wired."""
    wiring = [
        {**item, "sum": terms} if item["address"] == CORRECTOR else item for item in demo["wiring"]
    ]
    return [*wiring, *(_input(address) for address in inputs)]


def _build(demo: dict[str, Any], wiring: list[dict[str, Any]], active=None) -> Any:
    return engine.build(MODEL, wiring, demo["deck"], demo["settings"], active or {})


def _kick(model: Any) -> float:
    """The horizontal kick the corrector's element holds."""
    variable = model.supported_variables[CORRECTOR]
    binding = variable.bindings[0]
    return float(model.simulator.element(binding.element_name).KickAngle[0])


class TestTwoInputsAdd:
    def test_the_element_takes_the_sum_of_the_two(self, demo):
        summed = _build(demo, _summed(demo, [{"address": TRIM}], TRIM))
        plain = _build(demo, demo["wiring"])
        summed.set({CORRECTOR: 1.25, TRIM: 0.5})
        plain.set({CORRECTOR: 1.75})
        assert _kick(summed) == pytest.approx(_kick(plain), rel=1e-12)

    def test_a_write_of_the_input_alone_moves_the_element(self, demo):
        summed = _build(demo, _summed(demo, [{"address": TRIM}], TRIM))
        plain = _build(demo, demo["wiring"])
        summed.set({CORRECTOR: 1.0})
        summed.set({TRIM: -0.25})
        plain.set({CORRECTOR: 0.75})
        assert _kick(summed) == pytest.approx(_kick(plain), rel=1e-12)

    def test_the_readback_reads_the_sum_and_the_setpoint_what_was_written(self, demo):
        summed = _build(demo, _summed(demo, [{"address": TRIM}], TRIM))
        summed.set({CORRECTOR: 1.25, TRIM: 0.5})
        values = summed.get([CORRECTOR, TRIM, CORRECTOR_READBACK])
        assert values[CORRECTOR] == 1.25
        assert values[TRIM] == 0.5
        assert values[CORRECTOR_READBACK] == pytest.approx(1.75, rel=1e-12)

    def test_a_number_weight_scales_its_input(self, demo):
        summed = _build(demo, _summed(demo, [{"address": TRIM, "weight": -2.0}], TRIM))
        summed.set({CORRECTOR: 1.0, TRIM: 0.25})
        assert summed.get([CORRECTOR_READBACK])[CORRECTOR_READBACK] == pytest.approx(0.5)

    def test_the_orbit_follows_the_sum(self, demo):
        summed = _build(demo, _summed(demo, [{"address": TRIM}], TRIM))
        plain = _build(demo, demo["wiring"])
        summed.set({CORRECTOR: 0.5, TRIM: 0.5})
        plain.set({CORRECTOR: 1.0})
        monitors = [
            item["address"]
            for item in demo["wiring"]
            if "axis" in (item.get("engine") or {}) and "attribute" not in item["engine"]
        ]
        assert summed.get(monitors) == pytest.approx(plain.get(monitors), rel=1e-9, abs=1e-12)

    def test_reset_returns_every_input_to_its_start(self, demo):
        summed = _build(demo, _summed(demo, [{"address": TRIM}], TRIM))
        start = _kick(summed)
        summed.set({CORRECTOR: 2.0, TRIM: 0.5})
        summed.reset()
        assert summed.get([TRIM])[TRIM] == 0.0
        assert _kick(summed) == pytest.approx(start, rel=1e-12, abs=1e-15)

    def test_an_active_input_is_in_the_start_state(self, demo):
        default = next(i for i in demo["wiring"] if i["address"] == CORRECTOR)["default"]
        summed = _build(demo, _summed(demo, [{"address": TRIM}], TRIM), {TRIM: 0.5})
        assert summed.get([CORRECTOR_READBACK])[CORRECTOR_READBACK] == pytest.approx(
            default + 0.5, rel=1e-12
        )


class TestAddressWeight:
    def _model(self, demo: dict[str, Any]) -> Any:
        terms = [{"address": TRIM}, {"address": FEED, "weight": GAIN}]
        return _build(demo, _summed(demo, terms, TRIM, FEED, GAIN))

    def test_the_term_is_the_input_times_the_weights_value(self, demo):
        model = self._model(demo)
        model.set({CORRECTOR: 1.0, FEED: 0.5, GAIN: 0.4})
        assert model.get([CORRECTOR_READBACK])[CORRECTOR_READBACK] == pytest.approx(1.2)

    def test_a_write_of_the_weight_alone_moves_the_element(self, demo):
        model = self._model(demo)
        plain = _build(demo, demo["wiring"])
        model.set({CORRECTOR: 1.0, FEED: 0.5, GAIN: 0.4})
        model.set({GAIN: 1.0})
        plain.set({CORRECTOR: 1.5})
        assert _kick(model) == pytest.approx(_kick(plain), rel=1e-12)
        assert model.get([CORRECTOR_READBACK])[CORRECTOR_READBACK] == pytest.approx(1.5)

    def test_a_weight_at_zero_drops_its_term(self, demo):
        model = self._model(demo)
        model.set({CORRECTOR: 1.0, FEED: 3.0, TRIM: 0.25})
        assert model.get([CORRECTOR_READBACK])[CORRECTOR_READBACK] == pytest.approx(1.25)


class TestWithoutTheKind:
    def test_a_model_without_a_sum_builds_as_before(self, demo):
        before = _build(demo, demo["wiring"])
        after = _build(demo, _summed(demo, [{"address": TRIM}], TRIM))
        assert sorted(set(after.supported_variables) - set(before.supported_variables)) == [TRIM]
        before.set({CORRECTOR: 1.0, QUADRUPOLE: before.get([QUADRUPOLE])[QUADRUPOLE] * 1.001})
        after.set({CORRECTOR: 1.0, QUADRUPOLE: after.get([QUADRUPOLE])[QUADRUPOLE] * 1.001})
        assert _kick(after) == pytest.approx(_kick(before), rel=1e-15)

    def test_a_setpoint_without_the_kind_ignores_the_inputs(self, demo):
        wiring = [*demo["wiring"], _input(TRIM)]
        wiring = [
            {**item, "sum": [{"address": TRIM}]} if item["address"] == QUADRUPOLE else item
            for item in wiring
        ]
        model = _build(demo, wiring)
        model.set({CORRECTOR: 1.0, TRIM: 0.5})
        assert model.get([CORRECTOR_READBACK])[CORRECTOR_READBACK] == pytest.approx(1.0)

    def test_the_description_of_a_summing_record_is_its_own(self, demo):
        corrector = next(i for i in demo["wiring"] if i["address"] == CORRECTOR)
        assert engine.describe({**corrector, "sum": [{"address": TRIM}]}) == engine.describe(
            corrector
        )

    def test_an_input_is_a_setpoint_of_no_plane(self):
        description = engine.describe(_input(TRIM))
        assert description["engine_role"] == "setpoint"
        assert description["plane"] is None
        assert description["kind"] == "input"


class TestStartValues:
    def test_an_input_starts_at_zero_and_a_lone_elementless_record_has_none(self, demo):
        wiring = _summed(demo, [{"address": TRIM}], TRIM)
        readbacks = {i["address"]: None for i in wiring if i.get("direction") == "read"}
        values = engine.start_values(
            demo["deck"], [*wiring, _input(FEED)], demo["settings"], readbacks=readbacks
        )
        assert values[TRIM] == 0.0
        assert FEED not in values


class TestRefusals:
    def test_a_sum_naming_an_address_not_wired_is_refused(self, demo):
        with pytest.raises(ValueError, match=f"{CORRECTOR}.*{TRIM}"):
            _build(demo, _summed(demo, [{"address": TRIM}]))

    def test_a_weight_address_not_wired_is_refused(self, demo):
        with pytest.raises(ValueError, match=f"{CORRECTOR}.*{GAIN}"):
            _build(demo, _summed(demo, [{"address": TRIM, "weight": GAIN}], TRIM))

    def test_a_record_summing_itself_is_refused(self, demo):
        with pytest.raises(ValueError, match="itself"):
            _build(demo, _summed(demo, [{"address": CORRECTOR}]))

    def test_an_input_that_sums_is_refused(self, demo):
        wiring = _summed(demo, [{"address": QUADRUPOLE}])
        wiring = [
            {**item, "sum": [{"address": TRIM}]} if item["address"] == QUADRUPOLE else item
            for item in [*wiring, _input(TRIM)]
        ]
        with pytest.raises(ValueError, match="sums"):
            _build(demo, wiring)

    @pytest.mark.parametrize("weight", [float("nan"), float("inf"), True, [1.0]])
    def test_a_weight_that_is_no_finite_number_or_address_is_refused(self, demo, weight):
        with pytest.raises(ValueError, match="weight"):
            _build(demo, _summed(demo, [{"address": TRIM, "weight": weight}], TRIM))

    def test_a_sum_on_a_record_that_is_no_calibrated_setpoint_is_refused(self, demo):
        readback = [
            {**item, "sum": [{"address": TRIM}]} if item["address"] == CORRECTOR_READBACK else item
            for item in [*demo["wiring"], _input(TRIM)]
        ]
        with pytest.raises(ValueError, match="sum"):
            _build(demo, readback)
