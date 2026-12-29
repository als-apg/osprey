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
from osprey_connectors.simulation.engines import record_addresses, wired_channels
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
    return {"id": f"{MODEL}/{address}", "inputs": [{"address": address, "default": 0.0}]}


def _record(wiring: list[dict[str, Any]], address: str) -> dict[str, Any]:
    """The record whose own setpoint ``address`` is: the one naming it first."""
    (found,) = [item for item in wiring if record_addresses(item)[0] == address]
    return found


def _adding(wiring: list[dict], address: str, terms: list[dict[str, Any]]) -> list[dict]:
    """``wiring`` with the record of ``address`` taking ``terms`` as further inputs."""
    record = _record(wiring, address)
    more = [{"default": 0.0, **term} for term in terms]
    own = record["inputs"][0]["address"]
    changed = {**record, "inputs": [*record["inputs"], *more], "setpoint": own}
    return [changed if item["id"] == record["id"] else item for item in wiring]


def _summed(demo: dict[str, Any], terms: list[dict[str, Any]], *inputs: str) -> list[dict]:
    """The demo's wiring with the corrector summing ``terms``.

    ``inputs`` names the channels the terms bring into the model, as inputs or
    as address weights. Each is wired by the entry naming it; none takes a
    record of its own.
    """
    named = [value for term in terms for value in (term["address"], term.get("weight"))]
    assert all(address in named for address in inputs)
    return _adding(demo["wiring"], CORRECTOR, terms)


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
            for item in wired_channels(demo["wiring"])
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
        default = next(i for i in wired_channels(demo["wiring"]) if i["address"] == CORRECTOR)[
            "default"
        ]
        summed = _build(demo, _summed(demo, [{"address": TRIM}], TRIM), {TRIM: 0.5})
        assert summed.get([CORRECTOR_READBACK])[CORRECTOR_READBACK] == pytest.approx(
            default + 0.5, rel=1e-12
        )


class TestLimits:
    """Each input keeps its own limits; the summed quantity has none."""

    def _model(self, demo: dict[str, Any], first: dict[str, Any] | None = None) -> Any:
        wiring = _summed(demo, [{"address": TRIM, "value_range": [-1.0, 1.0]}], TRIM)
        record = _record(wiring, CORRECTOR)
        record.pop("value_range", None)
        own, *more = record["inputs"]
        record["inputs"] = [{**own, "value_range": [-10.0, 10.0], **(first or {})}, *more]
        return _build(demo, wiring)

    def test_each_input_is_bounded_by_its_own_limits(self, demo):
        variables = self._model(demo).supported_variables
        assert variables[CORRECTOR].value_range == (-10.0, 10.0)
        assert variables[TRIM].value_range == (-1.0, 1.0)

    def test_a_weighted_first_input_keeps_its_limits_off_the_summed_quantity(self, demo):
        variables = self._model(demo, {"weight": 2.0}).supported_variables
        record = _record(demo["wiring"], CORRECTOR)["id"]
        assert variables[CORRECTOR].value_range == (-10.0, 10.0)
        assert getattr(variables[record], "value_range", None) is None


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
        model = _build(demo, _adding(demo["wiring"], QUADRUPOLE, [{"address": TRIM}]))
        model.set({CORRECTOR: 1.0, TRIM: 0.5})
        assert model.get([CORRECTOR_READBACK])[CORRECTOR_READBACK] == pytest.approx(1.0)

    def test_the_description_of_a_summing_record_is_its_own(self, demo):
        corrector = _record(demo["wiring"], CORRECTOR)
        (summing,) = [
            item
            for item in _adding(demo["wiring"], CORRECTOR, [{"address": TRIM}])
            if item["id"] == corrector["id"]
        ]
        assert engine.describe(summing) == engine.describe(corrector)

    def test_an_input_is_a_setpoint_of_no_plane(self):
        description = engine.describe(_input(TRIM))
        assert description["engine_role"] == "setpoint"
        assert description["plane"] is None
        assert description["kind"] == "input"


class TestStartValues:
    def test_an_input_starts_at_zero_and_a_lone_elementless_record_has_none(self, demo):
        wiring = _summed(demo, [{"address": TRIM}], TRIM)
        readbacks = {
            i["address"]: None for i in wired_channels(wiring) if i.get("direction") == "read"
        }
        values = engine.start_values(
            demo["deck"], [*wiring, _input(FEED)], demo["settings"], readbacks=readbacks
        )
        assert values[TRIM] == 0.0
        assert FEED not in values


class TestRefusals:
    def test_an_input_named_under_the_record_is_a_written_channel(self, demo):
        """The entry under ``inputs`` wires the channel; no record of its own is needed."""
        model = _build(demo, _summed(demo, [{"address": TRIM}]))
        assert not model.supported_variables[TRIM].read_only
        model.set({CORRECTOR: 1.0, TRIM: 0.5})
        assert model.get([CORRECTOR_READBACK])[CORRECTOR_READBACK] == pytest.approx(1.5, rel=1e-12)

    def test_a_weight_address_is_a_written_channel(self, demo):
        """The weight's name wires the channel; no record of its own is needed."""
        model = _build(demo, _summed(demo, [{"address": TRIM, "weight": GAIN}], TRIM))
        assert not model.supported_variables[GAIN].read_only
        model.set({CORRECTOR: 1.0, TRIM: 0.5, GAIN: 2.0})
        assert model.get([CORRECTOR_READBACK])[CORRECTOR_READBACK] == pytest.approx(2.0, rel=1e-12)

    def test_a_weight_naming_a_setpoint_that_sums_is_refused(self, demo):
        with pytest.raises(ValueError, match=f"{CORRECTOR}.*{QUADRUPOLE}"):
            wiring = _summed(demo, [{"address": TRIM, "weight": QUADRUPOLE}], TRIM)
            _build(demo, _adding(wiring, QUADRUPOLE, [{"address": FEED}]))

    def test_a_record_summing_itself_is_refused(self, demo):
        with pytest.raises(ValueError, match=f"{CORRECTOR} is named twice"):
            _build(demo, _summed(demo, [{"address": CORRECTOR}]))

    def test_an_input_that_sums_is_refused(self, demo):
        wiring = _summed(demo, [{"address": QUADRUPOLE, "default": None}])
        wiring = _adding(wiring, QUADRUPOLE, [{"address": TRIM}])
        with pytest.raises(ValueError, match="sums"):
            _build(demo, wiring)

    @pytest.mark.parametrize("weight", [float("nan"), float("inf"), True, [1.0]])
    def test_a_weight_that_is_no_finite_number_or_address_is_refused(self, demo, weight):
        with pytest.raises(ValueError, match="weight"):
            _build(demo, _summed(demo, [{"address": TRIM, "weight": weight}], TRIM))

    def test_a_sum_on_a_record_that_is_no_calibrated_setpoint_is_refused(self, demo):
        (monitor,) = [
            item
            for item in demo["wiring"]
            if "axis" in (item.get("engine") or {}) and "attribute" not in item["engine"]
        ][:1]
        several = {**monitor, "inputs": [{"address": TRIM}, {"address": FEED}]}
        wiring = [several if item["id"] == monitor["id"] else item for item in demo["wiring"]]
        with pytest.raises(ValueError, match="sum"):
            _build(demo, wiring)
