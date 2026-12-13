"""The sum input as the facility states it: ``sum`` on a wiring record, through fixes.yaml.

A facility states a sum input as ``kind: wiring`` fixes: a ``set`` of ``sum``
on the setpoint whose element takes the sum, and an ``add`` of each input that
no layer wires. The build holds every address the sum names to a written
record of the same model, and the simulator view hands ``sum`` to the engine.
The rules hold a sum stated by hand in ``simulation/models.yaml`` alike.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from osprey.facility.views.simulator import simulator_wiring
from osprey_facility.records import FacilityRecords
from tests.facility.test_wiring_slots import _files, _lines, _records, _run

FIXES = "provenance/fixes.yaml"


def _input_channels(files: dict[str, Any], *ids: str, role: str = "setpoint") -> None:
    files["records/channels.yaml"].extend(
        {"id": cid, "role": role, "on": {"device": "SR/Q1"}} for cid in ids
    )


def _fixes(*fixes: dict[str, Any]) -> dict[str, Any]:
    return {"schema": "osprey.facility.fixes/1", "fixes": list(fixes)}


def _set_sum(terms: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "op": "set",
        "kind": "wiring",
        "id": "SR/Q1:SP",
        "fields": {"sum": terms},
        "why": "The supply sums its setpoint and its trim.",
    }


def _add_input(address: str) -> dict[str, Any]:
    return {
        "op": "add",
        "kind": "wiring",
        "id": f"SR/{address}",
        "record": {},
        "why": "A written input of the sum.",
    }


def _imported(files: dict[str, Any]) -> dict[str, Any]:
    """The SR model moved into an imported layer, where fixes apply."""
    sr, *rest = files["simulation/models.yaml"]
    files["imported/mml/models.yaml"] = [sr]
    files["simulation/models.yaml"] = rest
    return files


def _stated(files: dict[str, Any], terms: list[dict[str, Any]]) -> dict[str, Any]:
    """The SR model's setpoint stating ``terms`` as its sum, by hand."""
    setpoint = files["simulation/models.yaml"][0]["wiring"][0]
    setpoint["sum"] = terms
    return files


@pytest.fixture
def summed(tmp_path: Path) -> Any:
    files = _imported(_files())
    _input_channels(files, "TRIM:SP", "FF:SP", "FF:GAIN")
    terms = [{"address": "TRIM:SP"}, {"address": "FF:SP", "weight": "FF:GAIN"}]
    files[FIXES] = _fixes(
        _set_sum(terms), _add_input("TRIM:SP"), _add_input("FF:SP"), _add_input("FF:GAIN")
    )
    result = _run(tmp_path, files)
    assert result.ok, _lines(result)
    return result


class TestFixes:
    def test_a_set_states_the_sum_on_the_record(self, summed):
        assert _records(summed)["SR/Q1:SP"]["sum"] == [
            {"address": "TRIM:SP"},
            {"address": "FF:SP", "weight": "FF:GAIN"},
        ]

    def test_an_added_input_is_a_setpoint_starting_at_zero(self, summed):
        record = _records(summed)["SR/TRIM:SP"]
        assert record["direction"] == "write"
        assert record["engine_role"] == "setpoint"
        assert record["default"] == 0.0

    def test_the_summing_record_keeps_its_own_description(self, summed, tmp_path):
        plain = _run(tmp_path / "plain", _files())
        assert plain.ok, _lines(plain)
        keys = ("direction", "default", "engine_role", "plane", "refresh")
        own = _records(summed)["SR/Q1:SP"]
        before = _records(plain)["SR/Q1:SP"]
        assert {k: own.get(k) for k in keys} == {k: before.get(k) for k in keys}

    def test_the_simulator_view_hands_the_sum_to_the_engine(self, summed):
        records = FacilityRecords(summed.validated.document)
        (entry,) = [e for e in simulator_wiring(records, "SR") if e["address"] == "Q1:SP"]
        assert entry["sum"] == [
            {"address": "TRIM:SP"},
            {"address": "FF:SP", "weight": "FF:GAIN"},
        ]

    def test_a_model_without_a_sum_carries_no_sum_key(self, tmp_path):
        result = _run(tmp_path, _files())
        assert result.ok, _lines(result)
        assert all("sum" not in record for record in _records(result).values())


class TestRules:
    def test_a_sum_address_that_is_no_channel_is_a_missing_reference(self, tmp_path):
        files = _files()
        _stated(files, [{"address": "NOPE:SP"}])
        result = _run(tmp_path, files)
        assert not result.ok
        assert any("reference-missing" in line and "NOPE:SP" in line for line in _lines(result))

    def test_a_sum_address_the_model_does_not_wire_is_refused(self, tmp_path):
        files = _files()
        _input_channels(files, "TRIM:SP")
        _stated(files, [{"address": "TRIM:SP"}])
        result = _run(tmp_path, files)
        assert not result.ok
        assert any(
            "pair-invalid" in line and "TRIM:SP" in line and "written record" in line
            for line in _lines(result)
        ), _lines(result)

    def test_a_sum_address_that_is_read_is_refused(self, tmp_path):
        files = _files()
        _stated(files, [{"address": "Q1:RB"}])
        result = _run(tmp_path, files)
        assert not result.ok
        assert any(
            "pair-invalid" in line and "Q1:RB" in line and "written record" in line
            for line in _lines(result)
        ), _lines(result)

    def test_a_weight_that_is_no_finite_number_or_address_is_refused(self, tmp_path):
        files = _files()
        _input_channels(files, "TRIM:SP")
        _stated(files, [{"address": "TRIM:SP", "weight": True}])
        files["simulation/models.yaml"][0]["wiring"].append({"address": "TRIM:SP"})
        result = _run(tmp_path, files)
        assert not result.ok
        assert any("pair-invalid" in line and "weight" in line for line in _lines(result)), _lines(
            result
        )

    def test_a_record_summing_itself_is_refused(self, tmp_path):
        files = _files()
        _stated(files, [{"address": "Q1:SP"}])
        result = _run(tmp_path, files)
        assert not result.ok
        assert any("pair-invalid" in line and "itself" in line for line in _lines(result)), _lines(
            result
        )
