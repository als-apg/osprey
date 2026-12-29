"""The simulator view's wiring entries for one model.

``simulator_wiring`` projects the wiring records of one model of the in-memory
facility file onto the simulator's wiring record shape: the authored keys
(``id``, ``on``, ``inputs`` and ``reads``, ``element`` or ``slices``, ``engine``,
``calibration``) plus the slots the build fills from the channel, its limits
record and the model's engine (``direction``, ``unit``, ``default``,
``value_range``, ``engine_role``, ``plane``, ``refresh``). A key the record does
not carry is absent; ``provenance`` never appears. The tests below read the
records channel by channel, as the engines do.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import osprey.facility.views.simulator as simulator
from osprey.facility.views.simulator import simulator_wiring
from osprey_connectors.simulation.engines import wired_channels
from osprey_facility.build import FacilityDocument, build_facility
from osprey_facility.records import FacilityRecords
from tests._builds import FRAMEWORK_CHECKS

DEMO_FACILITY = Path(__file__).resolve().parents[2] / "src/osprey/templates/facilities/example"

ENTRY_KEYS = {
    "id",
    "on",
    "address",
    "inputs",
    "element",
    "slices",
    "engine",
    "calibration",
    "direction",
    "unit",
    "default",
    "value_range",
    "engine_role",
    "plane",
    "refresh",
}
ALWAYS = {
    "id",
    "address",
    "engine",
    "direction",
    "default",
    "engine_role",
    "plane",
    "refresh",
}
UNWIRED_ELEMENT = {"SR:DIAG:CHROM:X", "SR:DIAG:CHROM:Y", "SR:DIAG:TUNE:X", "SR:DIAG:TUNE:Y"}


@pytest.fixture(scope="module")
def demo() -> FacilityDocument:
    return build_facility(DEMO_FACILITY, project_name="demo", extra_checks=FRAMEWORK_CHECKS)


@pytest.fixture(scope="module")
def sr(demo: FacilityDocument) -> list[dict[str, Any]]:
    return simulator_wiring(FacilityRecords(demo), "SR")


@pytest.fixture(scope="module")
def channels(sr: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """SR's wiring channel by channel: each channel's entry with its record's fields."""
    return wired_channels(sr)


def _records(doc: FacilityDocument, model: str) -> list[dict[str, Any]]:
    (found,) = [m for m in doc["models"] if m["name"] == model]
    return list(found.get("wiring", []))


def test_every_sr_record_becomes_one_entry_in_order(
    demo: FacilityDocument, sr: list[dict[str, Any]], channels: list[dict[str, Any]]
) -> None:
    records = _records(demo, "SR")
    assert len(sr) == len(records) == 497
    assert [entry["id"] for entry in sr] == [record["id"] for record in records]
    assert len(channels) == 846
    assert len({entry["address"] for entry in channels}) == 846


def test_every_entry_has_the_wiring_entry_shape(channels: list[dict[str, Any]]) -> None:
    for entry in channels:
        assert set(entry) <= ENTRY_KEYS, entry["id"]
        assert set(entry) >= ALWAYS, entry["id"]
        assert entry["direction"] in {"read", "write"}


def test_calibration_and_element_appear_exactly_where_the_record_carries_them(
    channels: list[dict[str, Any]],
) -> None:
    bare = {entry["address"] for entry in channels if "calibration" not in entry}
    assert bare == UNWIRED_ELEMENT
    assert {entry["address"] for entry in channels if "element" not in entry} == UNWIRED_ELEMENT
    assert sum("calibration" in entry for entry in channels) == 842


def test_unit_appears_exactly_where_the_channel_states_one(
    demo: FacilityDocument, channels: list[dict[str, Any]]
) -> None:
    units = {c["id"]: c["unit"] for c in demo["channels"] if "unit" in c}
    for entry in channels:
        if entry["address"] in units:
            assert entry["unit"] == units[entry["address"]]
        else:
            assert "unit" not in entry
    assert sum("unit" in entry for entry in channels) == 842


def test_value_range_appears_exactly_where_the_limits_record_bounds_the_channel(
    demo: FacilityDocument, channels: list[dict[str, Any]]
) -> None:
    bounded = {
        r["address"]: [float(r["min_value"]), float(r["max_value"])]
        for r in demo["limits"]["records"]
        if "min_value" in r and "max_value" in r
    }
    ranged = {
        entry["address"]: entry["value_range"] for entry in channels if "value_range" in entry
    }
    assert ranged == {address: span for address, span in bounded.items() if address in ranged}
    assert len(ranged) == 145  # the 144 SR correctors and the RF cavity
    assert all(entry["address"] not in bounded for entry in channels if "value_range" not in entry)


def test_the_entries_serialise_and_leave_the_facility_file_untouched(
    demo: FacilityDocument, sr: list[dict[str, Any]]
) -> None:
    json.dumps(sr)
    sr[0]["engine"]["probe"] = 1
    assert all("probe" not in r["engine"] for r in _records(demo, "SR"))
    del sr[0]["engine"]["probe"]
    assert all("provenance" in r for r in _records(demo, "SR"))


def test_a_model_without_wiring_has_no_entries(demo: FacilityDocument) -> None:
    assert simulator_wiring(FacilityRecords(demo), "texture") == []


def test_an_unknown_model_is_refused(demo: FacilityDocument) -> None:
    with pytest.raises(KeyError, match="NOPE"):
        simulator_wiring(FacilityRecords(demo), "NOPE")


def test_a_waveform_channel_s_entry_carries_its_value_type_and_shape(
    demo: FacilityDocument,
) -> None:
    doc = json.loads(json.dumps(demo))
    (channel,) = [c for c in doc["channels"] if c["id"] == "SR:DIAG:TUNE:X"]
    channel.update(value_type="waveform", shape=[3])
    entries = {
        entry["address"]: entry
        for entry in wired_channels(simulator_wiring(FacilityRecords(doc), "SR"))
    }
    assert (entries["SR:DIAG:TUNE:X"]["value_type"], entries["SR:DIAG:TUNE:X"]["shape"]) == (
        "waveform",
        [3],
    )
    assert "value_type" not in entries["SR:DIAG:TUNE:Y"]


def test_a_labelled_or_whole_number_channel_s_entry_carries_its_type(
    demo: FacilityDocument,
) -> None:
    doc = json.loads(json.dumps(demo))
    channels = {c["id"]: c for c in doc["channels"]}
    channels["SR:DIAG:TUNE:X"].update(value_type="bool", options=["Off", "On"])
    channels["SR:DIAG:TUNE:Y"].update(value_type="int")
    entries = {
        entry["address"]: entry
        for entry in wired_channels(simulator_wiring(FacilityRecords(doc), "SR"))
    }
    switch, whole = entries["SR:DIAG:TUNE:X"], entries["SR:DIAG:TUNE:Y"]
    assert (switch["value_type"], switch["options"]) == ("bool", ["Off", "On"])
    assert whole["value_type"] == "int" and "options" not in whole and "shape" not in whole


def test_simulator_wiring_loads_no_engine(
    demo: FacilityDocument, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib import metadata

    def no_registry(**_: Any) -> Any:
        raise AssertionError("the simulator view read the engine registry")

    monkeypatch.setattr(metadata, "entry_points", no_registry)
    monkeypatch.setattr(simulator, "_wired", [])

    entries = simulator_wiring(FacilityRecords(demo), "SR")

    for entry, record in zip(entries, _records(demo, "SR"), strict=True):
        assert {key: entry[key] for key in ("engine_role", "plane", "refresh")} == {
            key: record[key] for key in ("engine_role", "plane", "refresh")
        }, entry["id"]
