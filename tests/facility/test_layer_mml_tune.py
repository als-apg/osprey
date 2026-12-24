"""The mml layer's tune block: a model's tune readback wired to the engine's tunes.

The spear3 tree's mapping states a waveform block, ``MeasTune`` read on the
planes x, y and s; each case imports the tree under that mapping, or under an
edit of it, into a fresh ``facility/``. The cases that read the tree as
the mapping states it read the run's one import (``mml_imported``) and build
(``mml_built``) of it.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import at
import pytest
import yaml

from osprey_connectors.simulation.engines import record_addresses, wired_channels
from osprey_facility.layers.mml.importer import LAYER_DIR, import_mml
from osprey_facility.layers.mml.mapping import (
    MAPPING_FILE,
    MappingError,
    TuneBlock,
    parse_mapping,
    read_mapping,
)
from tests.facility._mml_built import BuiltModel, MmlImport, load_yaml, read_yaml

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "mml"
SPEAR3 = FIXTURES / "spear3"
EXPORT = SPEAR3 / "spear3.storagering.ao.json"
MODEL = "StorageRing"


def _facility(root: Path, tune: Any = None) -> Path:
    facility = root / "facility"
    target = facility / MAPPING_FILE
    target.parent.mkdir(parents=True)
    if tune is None:
        shutil.copyfile(SPEAR3 / MAPPING_FILE, target)
        return facility
    document = load_yaml(SPEAR3 / MAPPING_FILE)
    document["models"][MODEL]["tune"] = tune
    target.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return facility


def _rows(facility: Path, name: str) -> list[dict[str, Any]]:
    """The layer's record file ``name``, parsed once; the caller only reads it."""
    rows: list[dict[str, Any]] = read_yaml(facility / LAYER_DIR / name)
    return rows


def _wiring(facility: Path) -> dict[str, dict[str, Any]]:
    (model,) = [row for row in _rows(facility, "models.yaml") if row["name"] == MODEL]
    return {record["address"]: record for record in wired_channels(model["wiring"])}


def _channels(facility: Path) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in _rows(facility, "channels.yaml")}


@pytest.fixture(scope="module")
def spear3(mml_imported: Callable[[str], MmlImport]) -> Path:
    """The run's one import of the spear3 tree, whose one export is ``EXPORT``."""
    return mml_imported("spear3").facility


@pytest.fixture
def built(mml_built: Callable[[str, str], BuiltModel]) -> BuiltModel:
    """The storage ring of the run's one spear3 build: its import, widened as named, built."""
    return mml_built("spear3", EXPORT.name.removesuffix(".ao.json"))


def test_the_spear3_mapping_reads_measured_tune_as_one_waveform() -> None:
    tune = read_mapping(SPEAR3 / MAPPING_FILE).models[MODEL].tune
    assert tune == TuneBlock(
        planes={"x": "MeasTune", "y": "MeasTune", "s": "MeasTune"}, address="MeasTune"
    )


def test_the_waveform_block_types_the_channel_the_family_wrote(spear3: Path) -> None:
    channel = _channels(spear3)["MeasTune"]
    assert (channel["role"], channel["value_type"], channel["shape"]) == (
        "readback",
        "waveform",
        [3],
    )
    # The export's three TUNE devices share the channel; the import adds the device it is on.
    assert channel["endpoint_of"] == [
        "StorageRing/stune",
        "StorageRing/xtune",
        "StorageRing/ytune",
    ]
    assert channel["on"] == {"device": "StorageRing/MeasTune"}


def test_the_waveform_block_wires_one_record_to_the_whole_output(spear3: Path) -> None:
    (model,) = [row for row in _rows(spear3, "models.yaml") if row["name"] == MODEL]
    (record,) = [row for row in model["wiring"] if "MeasTune" in record_addresses(row)]
    assert record == {"reads": [{"address": "MeasTune"}], "engine": {"attribute": "tune"}}


def test_a_scalar_block_wires_one_record_per_plane(tmp_path: Path) -> None:
    facility = _facility(tmp_path, {"x": "SPEAR:TuneX", "y": "SPEAR:TuneY"})
    import_mml([EXPORT], facility)
    wiring = _wiring(facility)
    assert wiring["SPEAR:TuneX"]["engine"] == {"attribute": "tune", "index": 0}
    assert wiring["SPEAR:TuneY"]["engine"] == {"attribute": "tune", "index": 1}
    channels = _channels(facility)
    for address in ("SPEAR:TuneX", "SPEAR:TuneY"):
        assert channels[address]["role"] == "readback"
        assert "value_type" not in channels[address]
    assert "value_type" not in channels["MeasTune"]


def test_a_tune_address_a_family_wires_stops_the_import(tmp_path: Path) -> None:
    from osprey_facility.errors import ImportStop

    facility = _facility(tmp_path, {"address": "01G-BPM1:U", "planes": ["x", "y"]})
    with pytest.raises(ImportStop) as stop:
        import_mml([EXPORT], facility)
    assert stop.value.format_message() == (
        "import mml: export-invalid: StorageRing: address 01G-BPM1:U is wired by a "
        "family and by the tune block"
    )


@pytest.mark.parametrize(
    "tune",
    [
        {"address": "01G-BPM1:UDes", "planes": ["x", "y"]},
        {"x": "01G-BPM1:UDes", "y": "01G-BPM1:VDes"},
    ],
    ids=["waveform", "per-plane"],
)
def test_a_tune_address_a_write_field_names_stops_the_import(
    tmp_path: Path, tune: dict[str, Any]
) -> None:
    from osprey_facility.errors import ImportStop

    facility = _facility(tmp_path, tune)
    with pytest.raises(ImportStop) as stop:
        import_mml([EXPORT], facility)
    addresses = list(dict.fromkeys(value for key, value in tune.items() if key != "planes"))
    assert stop.value.format_message() == "\n".join(
        f"import mml: export-invalid: StorageRing: address {address} is a family's setpoint "
        "and the tune block's readback"
        for address in addresses
    )


@pytest.mark.parametrize(
    ("tune", "message"),
    [
        ({"address": "T", "planes": ["y", "x"]}, "must be [x, y] or [x, y, s], got [y, x]"),
        ({"address": "T", "planes": ["x"]}, "must be [x, y] or [x, y, s], got [x]"),
        ({"x": "T", "z": "U"}, "unknown key"),
        ({}, "must name an address per plane, or an address and its planes"),
    ],
)
def test_a_tune_block_off_its_shape_is_refused(tune: dict[str, Any], message: str) -> None:
    document = load_yaml(SPEAR3 / MAPPING_FILE)
    document["models"][MODEL]["tune"] = tune
    with pytest.raises(MappingError, match=message.replace("[", r"\[").replace("]", r"\]")):
        parse_mapping(document)


def test_the_built_spear3_tree_serves_measured_tune_as_the_deck_s_tunes(built: BuiltModel) -> None:
    from osprey.simulation.engines import pyat as engine

    assert built.name == MODEL
    engine_model = engine.build(MODEL, built.wiring, built.deck, built.settings)
    served = engine_model.get(["MeasTune"])["MeasTune"]

    assert engine_model.supported_variables["MeasTune"].read_only
    expected = at.get_optics(engine_model.lattice.deepcopy(), get_chrom=False)[1].tune
    assert served.shape == (3,) == expected.shape
    assert served == pytest.approx(expected, abs=1e-12)


def test_the_built_measured_tune_starts_from_a_waveform_of_its_shape(built: BuiltModel) -> None:
    from osprey_connectors.simulation import values

    (record,) = [r for r in wired_channels(built.wiring) if r["address"] == "MeasTune"]

    assert record["default"] == [0.0, 0.0, 0.0]
    assert values.coerce(record["default"], "waveform", None, [3]) == [0.0, 0.0, 0.0]


async def test_the_in_process_simulator_serves_measured_tune_as_the_deck_s_tunes(
    tmp_path: Path, built: BuiltModel
) -> None:
    import numpy as np

    from osprey.facility.views.outputs import render_facility_outputs
    from osprey.simulation.engines import pyat as engine
    from osprey_connectors.control_system._va_in_process_connector import VAInProcessConnector
    from osprey_connectors.simulation.composite import STATUS_OK
    from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG, in_process_config

    # The render writes only under its own directory; the shared build is read.
    render = tmp_path / "build"
    render.mkdir()
    render_facility_outputs(render, built.document, IN_PROCESS_RENDER_CONFIG, built.facility)
    engine_model = engine.build(MODEL, built.wiring, built.deck, built.settings)
    expected = at.get_optics(engine_model.lattice.deepcopy(), get_chrom=False)[1].tune

    connector = VAInProcessConnector()
    await connector.connect(in_process_config(render / "data" / "simulator", response_delay_ms=0))
    try:
        assert connector._composite.status(MODEL) == STATUS_OK
        reading = await connector.read_channel("MeasTune")
    finally:
        await connector.disconnect()

    served = np.asarray(reading.value)
    assert served.shape == (3,)
    assert np.all(np.isfinite(served))
    assert served == pytest.approx(expected, abs=1e-12)
    assert reading.metadata.alarm_severity is None
