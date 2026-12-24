"""The facts' ``served_quantities``: what each served single-pass model serves.

For every simulated model whose path does not close, the facts list one entry per
monitor or output wiring record whose binding words name a quantity: the
quantity, the channel address, a monitor's device s or a waveform's s source,
and whether the quantity is accepted as measured. Texture and rings carry no
record; a binding the facts do not know is left out.
"""

from __future__ import annotations

import copy
import shutil
from pathlib import Path
from typing import Any

import pytest

from osprey import repo_layout
from osprey.facility.views.facts import facts_document, zero_source_facts
from osprey_connectors.simulation.engines import record_addresses
from osprey_facility import TEXTURE
from osprey_facility.records import FacilityRecords
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._pyaml_trees import built_document, measured_tree

pytestmark = [pytest.mark.slow]

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pyorbit_machine"
BPMS = ("BPM1", "BPM2", "BPM3")
WAVEFORMS = {
    "LN:BEAM:S": "s",
    "LN:BEAM:ENERGY": "energy",
    "LN:BEAM:SIZE:X": "size_x",
    "LN:BEAM:SIZE:Y": "size_y",
    "LN:BEAM:SIZE:Z": "size_z",
}


@pytest.fixture(scope="module")
def pyorbit_document(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    from osprey_facility.build import build_facility

    root = tmp_path_factory.mktemp("pyorbit-served")
    facility_dir = root / repo_layout.entry("facility").path
    shutil.copytree(FIXTURE, facility_dir)
    return build_facility(facility_dir, project_name="served", extra_checks=FRAMEWORK_CHECKS)


@pytest.fixture(scope="module")
def pyat_document(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    document, _ = built_document(tmp_path_factory.mktemp("pyat-served"), measured_tree())
    return document


def _served(document: dict[str, Any], served: list[str]) -> dict[str, Any]:
    record: dict[str, Any] = facts_document(FacilityRecords(document), served)["served_quantities"]
    return record


def _device_s(document: dict[str, Any]) -> dict[str, float]:
    return {device["id"]: device["s"] for device in document["devices"] if "s" in device}


def test_the_pyorbit_line_serves_every_wired_quantity_and_no_texture(
    pyorbit_document: dict[str, Any],
) -> None:
    served = _served(pyorbit_document, ["LINE", TEXTURE])

    assert sorted(served) == ["LINE"]
    by_address = {entry["address"]: entry for entry in served["LINE"]}
    expected = dict(WAVEFORMS)
    for bpm in BPMS:
        expected[f"LN:{bpm}:POSITION:X"] = "bpm_x"
        expected[f"LN:{bpm}:POSITION:Y"] = "bpm_y"
        expected[f"LN:{bpm}:PHASE"] = "bpm_phase"
        expected[f"LN:{bpm}:PHASE:ADVANCE"] = "bpm_phase_advance"
    assert {address: entry["quantity"] for address, entry in by_address.items()} == expected
    addresses = [entry["address"] for entry in served["LINE"]]
    assert addresses == sorted(addresses)


def test_a_cavity_phase_setting_is_not_a_served_quantity(
    pyorbit_document: dict[str, Any],
) -> None:
    addresses = {entry["address"] for entry in _served(pyorbit_document, ["LINE"])["LINE"]}

    assert not {address for address in addresses if address.startswith("LN:CAV1:")}
    assert not {address for address in addresses if ":FIELD:" in address}


def test_a_bpm_s_is_its_built_device_s(pyorbit_document: dict[str, Any]) -> None:
    device_s = _device_s(pyorbit_document)

    monitors = [
        entry
        for entry in _served(pyorbit_document, ["LINE"])["LINE"]
        if entry["quantity"].startswith("bpm_")
    ]
    assert len(monitors) == 4 * len(BPMS)
    for entry in monitors:
        bpm = entry["address"].split(":")[1]
        assert entry["s"] == device_s[f"LN/{bpm}"], entry
        assert entry["s_source"] is None


def test_a_waveform_takes_its_s_from_the_models_s_waveform(
    pyorbit_document: dict[str, Any],
) -> None:
    waveforms = [
        entry
        for entry in _served(pyorbit_document, ["LINE"])["LINE"]
        if entry["address"] in WAVEFORMS
    ]

    assert len(waveforms) == len(WAVEFORMS)
    for entry in waveforms:
        assert entry["s"] is None
        assert entry["s_source"] == "LN:BEAM:S"


def test_only_the_absolute_phase_is_not_accepted(pyorbit_document: dict[str, Any]) -> None:
    entries = _served(pyorbit_document, ["LINE"])["LINE"]

    refused = {entry["quantity"] for entry in entries if not entry["accepted"]}
    assert refused == {"bpm_phase"}
    assert all(entry["accepted"] for entry in entries if entry["quantity"] == "bpm_phase_advance")


def test_an_unserved_single_pass_model_has_no_record(pyorbit_document: dict[str, Any]) -> None:
    assert _served(pyorbit_document, [TEXTURE]) == {}


def test_the_pyat_line_serves_its_bpms_and_the_ring_has_no_record(
    pyat_document: dict[str, Any],
) -> None:
    served = _served(pyat_document, ["SR", "LINE", TEXTURE])

    assert sorted(served) == ["LINE"]
    s = _device_s(pyat_document)["LINE/BPM1"]
    assert served["LINE"] == [
        {"quantity": "bpm_x", "address": "LBPM:X", "s": s, "s_source": None, "accepted": True},
        {"quantity": "bpm_y", "address": "LBPM:Y", "s": s, "s_source": None, "accepted": True},
    ]


def test_a_binding_the_facts_do_not_know_is_left_out(pyat_document: dict[str, Any]) -> None:
    document = copy.deepcopy(pyat_document)
    line = next(model for model in document["models"] if model["name"] == "LINE")
    monitor = next(record for record in line["wiring"] if "LBPM:X" in record_addresses(record))
    unknown = [
        {
            **copy.deepcopy(monitor),
            "reads": [{"address": "LBPM:CHARGE"}],
            "engine": {"axis": "charge"},
        },
        {
            **copy.deepcopy(monitor),
            "reads": [{"address": "LINE:TUNE:X"}],
            "engine_role": "output",
            "engine": {"attribute": "tune", "axis": "x"},
        },
        {
            **copy.deepcopy(monitor),
            "reads": [{"address": "LINE:SIZE"}],
            "engine_role": "output",
            "engine": {"attribute": "size"},
        },
    ]
    line["wiring"] = [*line["wiring"], *unknown]

    addresses = [entry["address"] for entry in _served(document, ["LINE"])["LINE"]]
    assert addresses == ["LBPM:X", "LBPM:Y"]


def test_a_line_with_no_s_waveform_names_no_s_source(pyorbit_document: dict[str, Any]) -> None:
    document = copy.deepcopy(pyorbit_document)
    line = next(model for model in document["models"] if model["name"] == "LINE")
    line["wiring"] = [
        entry for entry in line["wiring"] if "LN:BEAM:S" not in record_addresses(entry)
    ]

    entries = _served(document, ["LINE"])["LINE"]
    waveforms = [entry for entry in entries if entry["address"] in WAVEFORMS]
    assert len(waveforms) == len(WAVEFORMS) - 1
    assert all(entry["s_source"] is None for entry in waveforms)


def test_the_zero_source_facts_serve_no_quantity() -> None:
    assert zero_source_facts({})["served_quantities"] == {}
