"""The summing setpoint as the facility states it: several ``inputs`` on a wiring record.

A facility states a setpoint whose element takes the sum of several written
channels as one wiring record naming each under ``inputs``, a further one with
its ``weight``: a number, or the address of the channel that holds it. Through
``fixes.yaml`` that is one ``set`` of ``inputs`` on the record. The build makes
every channel the record names a written channel of the model, and the
simulator view hands the inputs to the engine. The rules hold inputs stated by
hand in ``simulation/models.yaml`` alike.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from osprey.facility.views.simulator import simulator_wiring
from osprey_connectors.simulation.engines import wired_channels
from osprey_facility.errors import KINDS, WARNING_KINDS, RetiredWiringRefused
from osprey_facility.records import FacilityRecords
from tests.facility.test_wiring_slots import ENGINE, _files, _lines, _records, _run

FIXES = "provenance/fixes.yaml"

#: The id of the SR model's setpoint record, on its device.
RECORD = "SR/SR/Q1/A+1.PolynomB[1]"

#: The further inputs the fixture adds to the setpoint.
FURTHER = [{"address": "TRIM:SP"}, {"address": "FF:SP", "weight": "FF:GAIN"}]


def _input_channels(files: dict[str, Any], *ids: str, role: str = "setpoint") -> None:
    files["records/channels.yaml"].extend(
        {"id": cid, "role": role, "on": {"device": "SR/Q1"}} for cid in ids
    )


def _fixes(*fixes: dict[str, Any]) -> dict[str, Any]:
    return {"schema": "osprey.facility.fixes/1", "fixes": list(fixes)}


def _set_inputs(inputs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "op": "set",
        "kind": "wiring",
        "id": RECORD,
        "fields": {"inputs": inputs, **({"setpoint": "Q1:SP"} if len(inputs) > 1 else {})},
        "was": {"inputs": {"mml": [{"address": "Q1:SP"}]}},
        "why": "The supply sums its setpoint and its trim.",
    }


def _imported(files: dict[str, Any]) -> dict[str, Any]:
    """The SR model moved into an imported layer, where fixes apply."""
    sr, *rest = files["simulation/models.yaml"]
    files["imported/mml/models.yaml"] = [sr]
    files["simulation/models.yaml"] = rest
    return files


def _stated(files: dict[str, Any], further: list[dict[str, Any]]) -> dict[str, Any]:
    """The SR model's setpoint naming ``further`` after its own input, by hand."""
    setpoint = files["simulation/models.yaml"][0]["wiring"][0]
    setpoint["setpoint"] = setpoint["inputs"][0]["address"]
    setpoint["inputs"] = [*setpoint["inputs"], *further]
    return files


def _named(inputs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
    return [(entry["address"], entry.get("weight")) for entry in inputs]


def _record(result: Any, record_id: str = RECORD) -> dict[str, Any]:
    document = result.validated.document
    (found,) = [
        record
        for model in document["models"]
        for record in model["wiring"]
        if record["id"] == record_id
    ]
    return found


@pytest.fixture
def summed(tmp_path: Path) -> Any:
    files = _imported(_files())
    _input_channels(files, "TRIM:SP", "FF:SP", "FF:GAIN")
    files[FIXES] = _fixes(_set_inputs([{"address": "Q1:SP"}, *FURTHER]))
    result = _run(tmp_path, files)
    assert result.ok, _lines(result)
    return result


class TestFixes:
    def test_a_set_states_the_inputs_on_the_record(self, summed):
        assert _named(_record(summed)["inputs"]) == [
            ("Q1:SP", None),
            ("TRIM:SP", None),
            ("FF:SP", "FF:GAIN"),
        ]

    @pytest.mark.parametrize("address", ["TRIM:SP", "FF:SP"])
    def test_a_further_input_is_a_setpoint_starting_at_zero(self, summed, address):
        record = _records(summed)[f"SR/{address}"]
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

    def test_the_simulator_view_hands_the_inputs_to_the_engine(self, summed):
        records = FacilityRecords(summed.validated.document)
        (entry,) = [e for e in simulator_wiring(records, "SR") if e["id"] == RECORD]
        assert _named(entry["inputs"]) == [
            ("Q1:SP", None),
            ("TRIM:SP", None),
            ("FF:SP", "FF:GAIN"),
        ]

    def test_a_model_without_a_sum_names_one_input_a_record(self, tmp_path):
        result = _run(tmp_path, _files())
        assert result.ok, _lines(result)
        document = result.validated.document
        wiring = [record for model in document["models"] for record in model["wiring"]]
        assert wiring
        assert all(len(record.get("inputs", ())) <= 1 for record in wiring)


class TestRules:
    def test_an_input_that_is_no_channel_is_a_missing_reference(self, tmp_path):
        files = _files()
        _stated(files, [{"address": "NOPE:SP"}])
        result = _run(tmp_path, files)
        assert not result.ok
        assert any("reference-missing" in line and "NOPE:SP" in line for line in _lines(result))

    def test_an_input_named_under_the_record_is_a_written_channel_of_the_model(self, tmp_path):
        """Naming a channel under ``inputs`` wires it; it needs no record of its own."""
        files = _files()
        _input_channels(files, "TRIM:SP")
        _stated(files, [{"address": "TRIM:SP"}])
        result = _run(tmp_path, files)
        assert result.ok, _lines(result)
        assert _records(result)["SR/TRIM:SP"]["direction"] == "write"

    def test_an_input_that_is_read_is_refused(self, tmp_path):
        files = _files()
        files["simulation/models.yaml"][0]["wiring"][1:2] = []
        _stated(files, [{"address": "Q1:RB"}])
        result = _run(tmp_path, files)
        assert not result.ok
        assert any(
            "pair-invalid" in line and "Q1:RB" in line and "`inputs`" in line
            for line in _lines(result)
        ), _lines(result)

    def test_a_weight_that_is_no_finite_number_or_address_is_refused(self, tmp_path):
        files = _files()
        _input_channels(files, "TRIM:SP")
        _stated(files, [{"address": "TRIM:SP", "weight": True}])
        result = _run(tmp_path, files)
        assert not result.ok
        assert any("pair-invalid" in line and "weight" in line for line in _lines(result)), _lines(
            result
        )

    def test_a_record_naming_an_input_twice_is_refused(self, tmp_path):
        files = _files()
        _stated(files, [{"address": "Q1:SP", "weight": 2.0}])
        result = _run(tmp_path, files)
        assert not result.ok
        assert any("pair-invalid" in line and "Q1:SP twice" in line for line in _lines(result)), (
            _lines(result)
        )


class TestLimits:
    """Each input keeps its own limits; the summed quantity itself has none."""

    LIMITS = {
        "records": [
            {"address": "Q1:SP", "min_value": -10.0, "max_value": 10.0},
            {"address": "TRIM:SP", "min_value": -1.0, "max_value": 1.0},
        ]
    }

    def _served(self, tmp_path: Path, inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        files = _imported(_files())
        _input_channels(files, "TRIM:SP")
        files[FIXES] = _fixes(_set_inputs(inputs))
        files["limits.yaml"] = self.LIMITS
        result = _run(tmp_path, files)
        assert result.ok, _lines(result)
        wiring = simulator_wiring(FacilityRecords(result.validated.document), "SR")
        (record,) = [item for item in wiring if item["id"] == RECORD]
        return wired_channels([record])

    def _ranges(self, channels: list[dict[str, Any]]) -> dict[str, Any]:
        return {str(entry["address"]): entry.get("value_range") for entry in channels}

    def test_a_lone_setpoint_carries_its_limits(self, tmp_path):
        ranges = self._ranges(self._served(tmp_path, [{"address": "Q1:SP"}]))
        assert ranges["Q1:SP"] == [-10.0, 10.0]

    def test_every_summed_input_carries_its_own_limits(self, tmp_path):
        served = self._served(tmp_path, [{"address": "Q1:SP"}, {"address": "TRIM:SP"}])
        ranges = self._ranges(served)
        assert ranges["Q1:SP"] == [-10.0, 10.0]
        assert ranges["TRIM:SP"] == [-1.0, 1.0]

    def test_one_weighted_input_keeps_its_limits_off_the_quantity(self, tmp_path):
        served = self._served(tmp_path, [{"address": "Q1:SP", "weight": 2.0}])
        (mixed,) = [entry for entry in served if entry.get("mixed")]
        assert "value_range" not in mixed
        assert self._ranges(served)["Q1:SP"] == [-10.0, 10.0]


#: A ``setpoint`` argument that leaves the key out of the record.
_UNSTATED_KEY = object()


class TestOwnSetpoint:
    """A record's one input is its setpoint; of several, the one its ``setpoint`` names."""

    def _built(
        self,
        tmp_path: Path,
        owner: str,
        *further: dict[str, Any],
        setpoint: Any = _UNSTATED_KEY,
        ok: bool = True,
    ) -> Any:
        files = _files()
        files["records/devices.yaml"].append({"id": "SR/PS", "class": "PowerSupply"})
        files["records/channels.yaml"].append(
            {"id": "PS:SP", "role": "setpoint", "on": {"device": owner}}
        )
        _input_channels(files, *(str(entry["address"]) for entry in further))
        record = files["simulation/models.yaml"][0]["wiring"][0]
        record["on"] = {"device": "SR/Q1"}
        record["inputs"] = [{"address": "PS:SP"}, *further]
        if setpoint is not _UNSTATED_KEY:
            record["setpoint"] = setpoint
        result = _run(tmp_path, files)
        assert result.ok or not ok, _lines(result)
        return result

    def test_one_input_on_another_device_is_the_records_setpoint(self, tmp_path):
        """A magnet wired to the setpoint of the supply beside it, as before the node rule."""
        result = self._built(tmp_path, "SR/PS")
        beside = self._built(tmp_path / "same", "SR/Q1")
        record = _record(result)
        assert record["inputs"] == _record(beside)["inputs"]
        assert "on" not in record["inputs"][0]
        own = _records(result)["SR/PS:SP"]
        assert not own.get("mixed")
        assert own["engine_role"] == "setpoint"
        assert own["default"] == _records(beside)["SR/PS:SP"]["default"] != 0.0
        served = FacilityRecords(result.validated.document)
        (entry,) = [e for e in simulator_wiring(served, "SR") if e["id"] == RECORD]
        assert [e["address"] for e in wired_channels([entry]) if not e.get("held")] == ["PS:SP"]

    def test_a_sum_whose_setpoint_is_null_has_none_wherever_its_inputs_are(self, tmp_path):
        for owner in ("SR/PS", "SR/Q1"):
            result = self._built(
                tmp_path / owner.replace("/", "-"), owner, {"address": "TRIM:SP"}, setpoint=None
            )
            assert result.validated.warnings == []
            assert all("on" not in entry for entry in _record(result)["inputs"])
            records = FacilityRecords(result.validated.document)
            (served,) = [e for e in simulator_wiring(records, "SR") if e["id"] == RECORD]
            entries = wired_channels([served])
            (mixed,) = [entry for entry in entries if entry.get("mixed")]
            assert mixed["address"] == RECORD
            assert [e["address"] for e in entries if e.get("held")] == ["PS:SP", "TRIM:SP"]

    def test_a_sum_that_states_its_setpoint_is_written_by_that_channel(self, tmp_path):
        result = self._built(tmp_path, "SR/PS", {"address": "TRIM:SP"}, setpoint="PS:SP")
        own = _records(result)["SR/PS:SP"]
        assert not own.get("mixed")
        assert own["engine_role"] == "setpoint"
        records = FacilityRecords(result.validated.document)
        (served,) = [e for e in simulator_wiring(records, "SR") if e["id"] == RECORD]
        assert served["setpoint"] == "PS:SP"
        assert [e["address"] for e in wired_channels([served]) if e.get("held")] == ["TRIM:SP"]

    def test_one_input_may_state_itself_as_the_setpoint(self, tmp_path):
        assert self._built(tmp_path, "SR/Q1", setpoint="PS:SP").ok

    def test_one_input_may_not_state_null(self, tmp_path):
        result = self._built(tmp_path, "SR/Q1", setpoint=None, ok=False)
        assert not result.ok
        (line,) = _lines(result)
        assert "pair-invalid" in line
        assert "`setpoint` is null on a record of one input" in line

    @pytest.mark.parametrize("setpoint", [None, "PS:SP"], ids=["null", "address"])
    def test_a_record_with_no_inputs_states_no_setpoint(self, tmp_path, setpoint):
        files = _files()
        record = files["simulation/models.yaml"][0]["wiring"][0]
        del record["inputs"]
        record["reads"] = [{"address": "Q1:RB"}]
        record["setpoint"] = setpoint

        result = _run(tmp_path, files)

        assert not result.ok
        (line,) = _lines(result)
        assert "pair-invalid" in line
        assert "`setpoint` is stated on a record with no inputs" in line

    @pytest.mark.parametrize(
        ("further", "setpoint", "problem"),
        [
            ([{"address": "TRIM:SP"}], "OTHER:SP", "which is none of its inputs"),
            ([{"address": "TRIM:SP", "weight": 0.5}], "TRIM:SP", "an input of weight 0.5"),
        ],
    )
    def test_a_setpoint_that_is_no_unweighted_input_is_refused(
        self, tmp_path, further, setpoint, problem
    ):
        result = self._built(tmp_path, "SR/Q1", *further, setpoint=setpoint, ok=False)
        assert not result.ok
        assert problem in "\n".join(_lines(result))


_SUM = {"inputs": [{"address": "Q1:SP"}, {"address": "TRIM:SP"}], "setpoint": "Q1:SP"}
_ONE = {"inputs": [{"address": "Q1:SP"}]}
_ONE_WEIGHTED = {"inputs": [{"address": "Q1:SP", "weight": 2.0}]}
_UNSTATED = {"inputs": [{"address": "Q1:SP"}, {"address": "TRIM:SP"}]}


def _two_records(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """*first* as the record on element A, *second* as a record of another quantity."""
    files = _files({**second, "element": "B", "engine": {**ENGINE, "attribute": "PolynomA"}})
    _input_channels(files, "TRIM:SP", "PS1", "PS2")
    wiring = files["simulation/models.yaml"][0]["wiring"]
    wiring[0].pop("setpoint", None)
    wiring[0].update(first)
    return files


class TestOneOwner:
    """A channel is the own setpoint of one record, however and in whatever order stated."""

    @pytest.mark.parametrize("order", [(_SUM, _ONE), (_ONE, _SUM)], ids=["sum-first", "sum-last"])
    def test_a_stated_setpoint_that_another_record_owns_stops_in_either_order(
        self, tmp_path, order
    ):
        result = _run(tmp_path, _two_records(*order))

        assert not result.ok
        (line,) = [line for line in _lines(result) if "wiring-conflict" in line]
        assert "`setpoint` names Q1:SP, which is the setpoint of record" in line

    @pytest.mark.parametrize(
        "order", [(_SUM, _ONE_WEIGHTED), (_ONE_WEIGHTED, _SUM)], ids=["sum-first", "sum-last"]
    )
    def test_a_weighted_single_input_owns_nothing_in_either_order(self, tmp_path, order):
        result = _run(tmp_path, _two_records(*order))

        assert result.ok, _lines(result)
        records = FacilityRecords(result.validated.document)
        written = [
            entry
            for entry in wired_channels(simulator_wiring(records, "SR"))
            if entry["direction"] == "write" and not entry.get("held")
        ]
        own = [entry["address"] for entry in written if not entry.get("mixed")]
        assert own == ["Q1:SP"]
        assert len([entry for entry in written if entry.get("mixed")]) == 1


class TestSetpointStatedOrNone:
    """A record of several inputs states its setpoint or that it has none."""

    @pytest.mark.parametrize(
        "inputs", [["Q1:SP", "TRIM:SP"], ["TRIM:SP", "Q1:SP"]], ids=["own-first", "own-last"]
    )
    def test_a_record_of_several_inputs_without_the_key_stops_the_build(self, tmp_path, inputs):
        files = _files()
        _input_channels(files, "TRIM:SP")
        record = files["simulation/models.yaml"][0]["wiring"][0]
        record["inputs"] = [{"address": address} for address in inputs]

        with pytest.raises(RetiredWiringRefused) as refused:
            _run(tmp_path, files)

        message = str(refused.value)
        assert "states wiring records of several inputs without `setpoint`" in message
        assert f"simulation/models.yaml: {RECORD}" in message
        assert message.splitlines()[-1].startswith("osprey init --revalidate ")

    def test_a_stated_setpoint_builds_with_no_message(self, tmp_path):
        files = _files()
        _input_channels(files, "TRIM:SP")
        files["simulation/models.yaml"][0]["wiring"][0].update(_SUM)

        result = _run(tmp_path, files)

        assert result.ok, _lines(result)
        assert result.validated.warnings == []

    def test_a_null_setpoint_builds_mixed_with_no_message(self, tmp_path):
        """A setpoint with a trim may still say it has no setpoint of its own."""
        files = _files()
        _input_channels(files, "TRIM:SP")
        files["simulation/models.yaml"][0]["wiring"][0].update({**_UNSTATED, "setpoint": None})

        result = _run(tmp_path, files)

        assert result.ok, _lines(result)
        assert result.validated.warnings == []
        record = _record(result)
        assert "setpoint" in record and record["setpoint"] is None
        records = FacilityRecords(result.validated.document)
        (served,) = [e for e in simulator_wiring(records, "SR") if e["id"] == RECORD]
        (mixed,) = [entry for entry in wired_channels([served]) if entry.get("mixed")]
        assert mixed["address"] == RECORD

    def test_strengths_that_share_every_supply_state_null(self, tmp_path):
        """The rows of a matrix magnet: each input feeds another record too."""
        rows = (
            {"inputs": [{"address": "PS1"}, {"address": "PS2"}], "setpoint": None},
            {"inputs": [{"address": "PS1"}, {"address": "PS2", "weight": -1.0}], "setpoint": None},
        )

        result = _run(tmp_path, _two_records(*rows))

        assert result.ok, _lines(result)
        assert result.validated.warnings == []

    def test_the_warning_of_an_unstated_setpoint_is_gone(self):
        assert "setpoint-unstated" not in (*KINDS, *WARNING_KINDS)
