"""The mml layer's importer writing record sources under ``imported/mml/``.

Each case copies a fixture tree's mapping to
``facility/imported/mml/mapping.yaml`` and imports the tree's exports
into a fresh ``facility/``. The cases that only read a clean import of a
whole tree share the run's one import of it (``mml_imported``), and the parse
of its records.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors.simulation.engines import wired_channels
from osprey_facility.errors import FacilityError, ImportStop, MappingProblems
from osprey_facility.layers.mml.importer import (
    LAYER_DIR,
    import_mml,
    read_exports,
)
from osprey_facility.layers.mml.mapping import MAPPING_FILE
from osprey_facility.validate import run_stages
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._mml_built import BuiltModel, MmlImport, load_yaml, read_yaml

#: The module's second spear3 import is made once per module, which only holds on one worker.
pytestmark = pytest.mark.xdist_group("layer_mml_import")

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "mml"

#: Each tree's exports, by the stem every file of one export is named after.
TREES: dict[str, tuple[str, ...]] = {
    "spear3": ("spear3.storagering",),
    "nsls2": ("nsls2.storagering", "nsls2.ltb"),
}

#: The authored files the spear3 import seeds beside the layer's records.
SEEDED = (
    "vocabulary/classes.yaml",
    "identity.yaml",
    "limits.yaml",
    "simulation/measurement/StorageRing.yaml",
    "simulation/behaviours.yaml",
)

_LTB_TWISS = {
    "beta": [4.5, 4.8],
    "alpha": [-0.5, -0.6],
    "dispersion": [0.0, 0.0, 0.0, 0.0],
    "closed_orbit": [0.0, 0.0, 0.0, 0.0],
}


def _facility(tmp_path: Path, tree: str) -> Path:
    facility = tmp_path / "facility"
    target = facility / MAPPING_FILE
    target.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURES / tree / MAPPING_FILE, target)
    return facility


def _import(tmp_path: Path, tree: str, stems: tuple[str, ...] | None = None) -> Path:
    facility = _facility(tmp_path, tree)
    exports = [FIXTURES / tree / f"{stem}.ao.json" for stem in stems or TREES[tree]]
    import_mml(exports, facility)
    return facility


def _rows(facility: Path, name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = load_yaml(facility / LAYER_DIR / name)
    return rows


def _by_id(rows: list[dict[str, Any]], key: str = "id") -> dict[str, dict[str, Any]]:
    return {row[key]: row for row in rows}


@pytest.fixture(scope="module")
def spear3(mml_imported: Callable[[str], MmlImport]) -> Path:
    return mml_imported("spear3").facility


@pytest.fixture(scope="module")
def spear3_again(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Another spear3 import into its own fresh facility, read beside the first."""
    return _import(tmp_path_factory.mktemp("spear3-again"), "spear3")


@pytest.fixture(scope="module")
def nsls2(mml_imported: Callable[[str], MmlImport]) -> tuple[Path, str]:
    """The nsls2 tree imported into a fresh facility, and what the import printed."""
    imported = mml_imported("nsls2")
    return imported.facility, imported.printed


@pytest.fixture(scope="module")
def parsed() -> Callable[[Path, str], list[dict[str, Any]]]:
    """The rows of a shared import's record file, parsed once for every reader.

    Only the shared imports are read through it, and every reader only reads
    the rows, so one parse serves them all.
    """

    def rows(facility: Path, name: str) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = read_yaml(facility / LAYER_DIR / name)
        return found

    return rows


def test_writes_record_sources_never_a_view(spear3: Path) -> None:
    layer = spear3 / LAYER_DIR
    assert sorted(p.name for p in layer.iterdir()) == [
        "StorageRing.response.json",
        "channels.yaml",
        "decks",
        "devices.yaml",
        "groups.yaml",
        "mapping.yaml",
        "models.yaml",
        "rows.json",
    ]
    assert sorted(p.name for p in (layer / "decks").iterdir()) == ["StorageRing.json"]
    files = [p.relative_to(spear3).as_posix() for p in layer.rglob("*") if p.is_file()]
    assert sorted(p.relative_to(spear3).as_posix() for p in spear3.rglob("*") if p.is_file()) == (
        sorted([*files, *SEEDED])
    )


def test_each_record_file_is_sorted_by_id(spear3: Path, parsed: Callable[..., Any]) -> None:
    for name in ("devices.yaml", "channels.yaml", "groups.yaml"):
        ids = [row["id"] for row in parsed(spear3, name)]
        assert ids == sorted(ids)
        assert len(ids) == len(set(ids))


def test_devices_carry_their_common_name_as_label_and_no_attributes(
    spear3: Path, parsed: Callable[..., Any]
) -> None:
    ao = json.loads((FIXTURES / "spear3" / "spear3.storagering.ao.json").read_text())
    devices = _by_id(parsed(spear3, "devices.yaml"))
    for name in ao["BPMx"]["CommonNames"]:
        device = devices[f"StorageRing/{name}"]
        assert device["class"] == "BeamPositionMonitor"
        assert device["label"] == name
    assert [d["id"] for d in devices.values() if "attributes" in d or "names" in d] == []


def test_rows_json_maps_every_export_row_to_its_device(spear3: Path, spear3_again: Path) -> None:
    from osprey_facility.layers.mml.rows import ROWS_FILE, ROWS_SCHEMA, read_rows

    ao = json.loads((FIXTURES / "spear3" / "spear3.storagering.ao.json").read_text())
    raw = (spear3 / LAYER_DIR / ROWS_FILE).read_bytes()
    document = json.loads(raw)
    rows = document["rows"]
    keys = [(row["model"], row["family"], row["device_list"]) for row in rows]

    assert document["schema"] == ROWS_SCHEMA
    assert keys == sorted(keys)
    assert read_rows(spear3)["StorageRing", "BPMx"] == {
        tuple(row): f"StorageRing/{name}"
        for name, row in zip(ao["BPMx"]["CommonNames"], ao["BPMx"]["DeviceList"], strict=True)
    }
    assert (spear3_again / LAYER_DIR / ROWS_FILE).read_bytes() == raw


def test_each_family_is_a_group_of_its_devices(spear3: Path, parsed: Callable[..., Any]) -> None:
    ao = json.loads((FIXTURES / "spear3" / "spear3.storagering.ao.json").read_text())
    devices = parsed(spear3, "devices.yaml")
    groups = _by_id(parsed(spear3, "groups.yaml"))
    members = {member for group in groups.values() for member in group["members"]}
    # A device the import adds to hold a shared address is of no family, so in no group.
    holders = {
        channel["on"]["device"]
        for channel in parsed(spear3, "channels.yaml")
        if "endpoint_of" in channel and "on" in channel
    }
    assert holders
    assert members == {device["id"] for device in devices} - holders
    hcm = groups["HCM"]
    assert hcm["members"] == sorted(f"StorageRing/{name}" for name in ao["HCM"]["CommonNames"])
    assert hcm["description"]


def _built(mml_built: Callable[[str, str], BuiltModel], tree: str) -> dict[str, Any]:
    """The tree's facility file, built once per session."""
    return mml_built(tree, TREES[tree][0]).document


def test_the_build_pairs_a_setpoint_with_its_monitor(
    spear3: Path, mml_built: Callable[[str, str], BuiltModel], parsed: Callable[..., Any]
) -> None:
    ao = json.loads((FIXTURES / "spear3" / "spear3.storagering.ao.json").read_text())
    imported = _by_id(parsed(spear3, "channels.yaml"))
    setpoint = ao["HCM"]["Setpoint"]["ChannelNames"][0].strip()
    monitor = ao["HCM"]["Monitor"]["ChannelNames"][0].strip()
    assert imported[setpoint]["role"] == "setpoint"
    assert "pair" not in imported[setpoint]
    assert imported[setpoint]["on"] == {"device": f"StorageRing/{ao['HCM']['CommonNames'][0]}"}
    assert imported[monitor]["role"] == "readback"
    built = _by_id(_built(mml_built, "spear3")["channels"])
    assert built[setpoint]["pair"] == monitor
    assert "pair" in built[setpoint]["provenance"]["defaults"]


def test_the_rf_station_pairs_its_phase_control_and_leaves_its_voltage_control_unpaired(
    mml_built: Callable[[str, str], BuiltModel],
) -> None:
    ao = json.loads((FIXTURES / "spear3" / "spear3.storagering.ao.json").read_text())
    rf = {
        field: ao["RF"][field]["ChannelNames"].strip()
        for field in ("Phase", "PhaseCtrl", "Voltage", "VoltageCtrl")
    }
    built = _by_id(_built(mml_built, "spear3")["channels"])
    assert built[rf["PhaseCtrl"]]["pair"] == rf["Phase"]
    assert "pair" in built[rf["PhaseCtrl"]]["provenance"]["defaults"]
    assert built[rf["VoltageCtrl"]]["pair"] == rf["VoltageCtrl"]
    assert built[rf["VoltageCtrl"]]["unit"] != built[rf["Voltage"]]["unit"]


def test_a_two_coil_corrector_pairs_each_coil_with_its_own_readback(
    mml_built: Callable[[str, str], BuiltModel],
) -> None:
    channels = _by_id(_built(mml_built, "nsls2")["channels"])
    coil = "SR:C02-MG{PS:CH1A}I:"
    for setpoint, readback in (("Sp1-SP", "Ps1DCCT1-I"), ("Sp2-SP", "Ps2DCCT1-I")):
        channel = channels[coil + setpoint]
        assert channel["on"] == {"device": "StorageRing/ch1g2c02a"}
        assert channel["pair"] == coil + readback
        assert "pair" in channel["provenance"]["defaults"]


def _first_device(facility: Path, family: str) -> tuple[str, float]:
    """The device of a spear3 family's first export row, and that row's ``Position``."""
    from osprey_facility.layers.mml.rows import read_rows

    ao = json.loads((FIXTURES / "spear3" / "spear3.storagering.ao.json").read_text())
    row = tuple(ao[family]["DeviceList"][0])
    return read_rows(facility)["StorageRing", family][row], ao[family]["Position"][0]


def test_a_device_carries_the_exports_position(
    spear3: Path, mml_built: Callable[[str, str], BuiltModel], parsed: Callable[..., Any]
) -> None:
    device_id, position = _first_device(spear3, "IonGauge")
    imported = _by_id(parsed(spear3, "devices.yaml"))[device_id]
    assert (imported["s"], imported["model"]) == (position, "StorageRing")
    built = _by_id(_built(mml_built, "spear3")["devices"])[device_id]
    assert built["s"] == position
    assert "place" not in built
    assert "ordinalInModel" in built
    assert "s" not in built["provenance"]["defaults"]


@pytest.mark.parametrize(("tree", "count"), [("spear3", 509), ("nsls2", 817)])
def test_every_wired_position_agrees_with_the_deck(
    tree: str, count: int, mml_built: Callable[[str, str], BuiltModel]
) -> None:
    """A wired device's stated ``s`` agrees with its deck, else the build stops."""
    model = mml_built(tree, TREES[tree][0])
    built = _by_id(model.document["devices"])
    wired = _wired_devices(model.document)
    stated = {
        row["id"]: row["s"]
        for row in read_yaml(model.facility / LAYER_DIR / "devices.yaml")
        if "s" in row and row["id"] in wired
    }
    assert len(stated) == count
    assert {device: built[device]["s"] for device in stated} == stated


@pytest.mark.parametrize(("tree", "count"), [("spear3", 142), ("nsls2", 246)])
def test_unwired_devices_gain_s(
    tree: str, count: int, mml_built: Callable[[str, str], BuiltModel]
) -> None:
    document = _built(mml_built, tree)
    wired = _wired_devices(document)
    assert wired
    assert len([d for d in document["devices"] if "s" in d and d["id"] not in wired]) == count


def _wired_devices(document: dict[str, Any]) -> set[str]:
    """The devices an element of some deck-bearing model's wiring belongs to."""
    channels = {channel["id"]: channel for channel in document["channels"]}
    wired: set[str] = set()
    for model in document["models"]:
        if "deck" not in model:
            continue
        for record in wired_channels(model.get("wiring", [])):
            on = channels.get(record["address"], {}).get("on") or {}
            own = on.get("device")
            if "element" in record and own is not None:
                wired.add(own)
            for piece in record.get("slices") or []:
                if piece.get("device", own) is not None:
                    wired.add(piece.get("device", own))
    return wired


def test_an_address_a_write_field_names_is_a_setpoint_whichever_field_named_it_first(
    spear3: Path, parsed: Callable[..., Any]
) -> None:
    ao = json.loads((FIXTURES / "spear3" / "spear3.storagering.ao.json").read_text())
    family = ao["RF"]
    address = family["Setpoint"]["ChannelNames"].strip()
    assert family["Monitor"]["ChannelNames"].strip() == address
    assert list(family).index("Monitor") < list(family).index("Setpoint")
    channel = _by_id(parsed(spear3, "channels.yaml"))[address]
    assert channel["role"] == "setpoint"
    assert "pair" not in channel
    assert list(channel) == ["id", "on", "role", "tolerance", "unit", "description"]
    described = yaml.safe_load((spear3 / MAPPING_FILE).read_text(encoding="utf-8"))
    fields = described["families"]["RF"]["fields"]
    assert fields["Setpoint"]["description"] != fields["Monitor"]["description"]
    owner = _by_id(parsed(spear3, "devices.yaml"))[channel["on"]["device"]]
    label = owner.get("label", owner["id"])
    assert channel["description"] == f"{label}: {fields['Setpoint']['description']}"
    assert channel["unit"] == family["Setpoint"]["HWUnits"]


def _setpoint(tree: str, family: str, index: int = 0) -> str:
    stem = TREES[tree][0]
    ao = json.loads((FIXTURES / tree / f"{stem}.ao.json").read_text())
    names = ao[family]["Setpoint"]["ChannelNames"]
    return (names[index] if isinstance(names, list) else names).strip()


def test_a_setpoint_takes_its_exports_tolerance(
    spear3: Path, nsls2: tuple[Path, str], parsed: Callable[..., Any]
) -> None:
    facility, _ = nsls2

    assert _by_id(parsed(spear3, "channels.yaml"))[_setpoint("spear3", "HCM")]["tolerance"] == {
        "absolute": 0.101
    }
    assert _by_id(parsed(facility, "channels.yaml"))[_setpoint("nsls2", "HCM")]["tolerance"] == {
        "absolute": 0.01
    }


def test_a_per_element_tolerance_is_sliced(tmp_path: Path) -> None:
    exports = tmp_path / "exports"
    exports.mkdir()
    for source in sorted((FIXTURES / "spear3").glob("spear3.storagering.*")):
        shutil.copyfile(source, exports / source.name)
    ao_path = exports / "spear3.storagering.ao.json"
    ao = json.loads(ao_path.read_text())
    count = len(ao["HCM"]["Setpoint"]["Tolerance"])
    ao["HCM"]["Setpoint"]["Tolerance"] = [0.1 + i / 100 for i in range(count)]
    ao_path.write_text(json.dumps(ao), encoding="utf-8")
    facility = _facility(tmp_path, "spear3")

    import_mml([ao_path], facility)

    channels = _by_id(_rows(facility, "channels.yaml"))
    assert channels[_setpoint("spear3", "HCM", 3)]["tolerance"] == {"absolute": 0.1 + 3 / 100}


def test_an_eps_or_infinite_tolerance_writes_none(
    spear3: Path, nsls2: tuple[Path, str], parsed: Callable[..., Any]
) -> None:
    facility, printed = nsls2
    ao = json.loads((FIXTURES / "spear3" / "spear3.storagering.ao.json").read_text())
    voltage = ao["RF"]["VoltageCtrl"]["ChannelNames"].strip()

    assert "tolerance" not in _by_id(parsed(facility, "channels.yaml"))[_setpoint("nsls2", "RF")]
    assert "tolerance" not in _by_id(parsed(spear3, "channels.yaml"))[voltage]
    assert re.search(
        r"^\d+ setpoint devices export no usable `Setpoint.Tolerance`$",
        printed,
        re.MULTILINE,
    )


def test_the_imported_tree_loads_with_its_mapping_beside_the_records(spear3: Path) -> None:
    report = run_stages(spear3, project_name="demo", extra_checks=FRAMEWORK_CHECKS)
    assert [e.format_message() for e in report.errors if "is not a layer file" in e.detail] == []
    assert report.failed != "load"


def test_response_export_is_copied_byte_for_byte(spear3: Path) -> None:
    copied = spear3 / LAYER_DIR / "StorageRing.response.json"
    source = FIXTURES / "spear3" / "spear3.storagering.response.json"
    assert copied.read_bytes() == source.read_bytes()


def test_a_second_import_writes_the_same_bytes(spear3: Path, spear3_again: Path) -> None:
    for name in ("devices.yaml", "channels.yaml", "groups.yaml", "models.yaml"):
        assert (spear3_again / LAYER_DIR / name).read_bytes() == (
            spear3 / LAYER_DIR / name
        ).read_bytes()


def _stated(model: dict[str, Any]) -> dict[str, Any]:
    """A model entry without its wiring records."""
    return {key: value for key, value in model.items() if key != "wiring"}


def test_a_periodic_model_states_no_settings(spear3: Path, parsed: Callable[..., Any]) -> None:
    (model,) = parsed(spear3, "models.yaml")
    assert _stated(model) == {
        "name": "StorageRing",
        "engine": "pyat",
        "deck": "imported/mml/decks/StorageRing.json",
    }
    assert model["wiring"]


def test_nsls2_imports_both_trees_into_one_facility(
    nsls2: tuple[Path, str], parsed: Callable[..., Any]
) -> None:
    facility, _ = nsls2

    groups = _by_id(parsed(facility, "groups.yaml"))
    bpms = groups["BPM"]["members"]
    assert any(m.startswith("LTB/") for m in bpms)
    assert any(m.startswith("StorageRing/") for m in bpms)
    assert bpms == sorted(set(bpms))
    for model in ("StorageRing", "LTB"):
        copied = facility / LAYER_DIR / f"{model}.response.json"
        source = FIXTURES / "nsls2" / f"nsls2.{model.lower()}.response.json"
        assert copied.read_bytes() == source.read_bytes()


def test_no_facility_word_under_the_layer() -> None:
    """The layer's own code names no facility; the exporter it ships is an outside format."""
    tracked = subprocess.run(
        ["git", "ls-files", "packages/osprey-facility/src/osprey_facility/layers/mml/"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    files = [
        path
        for path in tracked
        if path != "packages/osprey-facility/src/osprey_facility/layers/mml/mml_export.m"
    ]
    assert "packages/osprey-facility/src/osprey_facility/layers/mml/importer.py" in files
    word = re.compile(r"\b(als|spear3?|nsls-?(ii|2)?|ltb|gtl|gtb|bts|quokka)\b", re.IGNORECASE)
    found = [
        f"{path}:{number}"
        for path in files
        for number, line in enumerate(
            (REPO_ROOT / path).read_text(encoding="utf-8", errors="replace").splitlines(), 1
        )
        if word.search(line)
    ]
    assert found == []


def test_an_unnamed_system_stops_the_import(tmp_path: Path) -> None:
    facility = _facility(tmp_path, "spear3")
    path = facility / MAPPING_FILE
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["models"]["Other"] = document["models"].pop("StorageRing")
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    with pytest.raises(MappingProblems) as stop:
        import_mml([FIXTURES / "spear3" / "spear3.storagering.ao.json"], facility)
    assert [str(problem) for problem in stop.value.problems] == [
        "models.Other: Other is no exported system",
        "models: leaves out the exported system StorageRing",
    ]


def _nsls2_copy(tmp_path: Path, *, model_json: bool = True, deck: bool = True) -> list[Path]:
    """Both nsls2 exports copied, the LTB one with or without its model file and deck."""
    exports = tmp_path / "exports"
    exports.mkdir()
    for stem in TREES["nsls2"]:
        for source in sorted((FIXTURES / "nsls2").glob(f"{stem}.*")):
            if stem == "nsls2.ltb" and source.name.endswith(".model.json") and not model_json:
                continue
            if stem == "nsls2.ltb" and source.name.endswith(".lattice.mat") and not deck:
                continue
            shutil.copyfile(source, exports / source.name)
    return [exports / f"{stem}.ao.json" for stem in TREES["nsls2"]]


def test_transport_from_the_model_file_runs_single_pass_from_the_deck_twiss(
    nsls2: tuple[Path, str], parsed: Callable[..., Any]
) -> None:
    facility, _ = nsls2
    models = _by_id(parsed(facility, "models.yaml"), "name")
    assert _stated(models["LTB"]) == {
        "name": "LTB",
        "engine": "pyat",
        "deck": "imported/mml/decks/LTB.json",
        "settings": {"pyat": {"solve": "single_pass", "twiss_in": _LTB_TWISS}},
    }
    assert list(models["LTB"]) == ["name", "engine", "deck", "settings", "wiring"]
    assert _stated(models["StorageRing"]) == {
        "name": "StorageRing",
        "engine": "pyat",
        "deck": "imported/mml/decks/StorageRing.json",
    }


def test_transport_from_the_machine_type_without_a_model_file(tmp_path: Path) -> None:
    exports = _nsls2_copy(tmp_path, model_json=False)
    facility = _facility(tmp_path, "nsls2")
    import_mml(exports, facility)
    model = _by_id(_rows(facility, "models.yaml"), "name")["LTB"]
    assert model["settings"] == {"pyat": {"solve": "single_pass", "twiss_in": _LTB_TWISS}}


def test_the_model_file_decides_over_the_machine_type(tmp_path: Path) -> None:
    exports = _nsls2_copy(tmp_path)
    model_file = exports[0].with_name("nsls2.ltb.model.json")
    document = json.loads(model_file.read_text(encoding="utf-8"))
    document["state"]["is_transport"] = 0
    model_file.write_text(json.dumps(document), encoding="utf-8")
    facility = _facility(tmp_path, "nsls2")
    import_mml(exports, facility)
    model = _by_id(_rows(facility, "models.yaml"), "name")["LTB"]
    assert _stated(model) == {
        "name": "LTB",
        "engine": "pyat",
        "deck": "imported/mml/decks/LTB.json",
    }


def test_a_transport_line_without_initial_twiss_stops(tmp_path: Path) -> None:
    exports = _nsls2_copy(tmp_path, deck=False)
    facility = _facility(tmp_path, "nsls2")
    with pytest.raises(ImportStop) as stop:
        import_mml(exports, facility)
    assert stop.value.format_message() == (
        "import mml: mapping-undecided: LTB: transport line without initial twiss"
    )
    assert not (facility / LAYER_DIR / "models.yaml").exists()


def test_a_mapping_that_fails_its_check_stops_the_import_before_anything_is_written(
    tmp_path: Path,
) -> None:
    facility = _facility(tmp_path, "synthetic")
    mapping = facility / MAPPING_FILE
    text = mapping.read_text(encoding="utf-8")
    assert text.count("    name: SR\n") == 1
    mapping.write_text(text.replace("    name: SR\n", "    name: S R\n"), encoding="utf-8")

    with pytest.raises(MappingProblems) as stop:
        import_mml([FIXTURES / "synthetic" / "quokka.sr.ao.json"], facility)

    assert isinstance(stop.value, FacilityError)
    lines = stop.value.format_message().splitlines()
    assert lines[0] == "models.SR.name: 'S R' is not PN_LOCAL"
    assert lines[1:-1] == [str(problem) for problem in stop.value.problems[1:]]
    assert lines[-1] == f"{len(lines) - 1} problems in {mapping}; fix each and check again."
    assert sorted(path.name for path in (facility / LAYER_DIR).iterdir()) == ["mapping.yaml"]
    assert sorted(path.name for path in facility.iterdir()) == ["imported"]


def test_a_by_model_answer_gives_one_model_s_channels_their_own_signal(
    tmp_path: Path,
) -> None:
    exports = _nsls2_copy(tmp_path)
    facility = _facility(tmp_path, "nsls2")
    mapping = facility / MAPPING_FILE
    text = mapping.read_text(encoding="utf-8")
    stated = "        signal: current_x_setpoint\n"
    assert text.count(stated) == 1
    mapping.write_text(
        text.replace(stated, stated + "        by_model:\n          LTB: null\n"),
        encoding="utf-8",
    )
    import_mml(exports, facility)
    channels = read_yaml(facility / LAYER_DIR / "channels.yaml")
    written = {row["id"]: row for row in channels}
    ao = {
        stem: json.loads((FIXTURES / "nsls2" / f"{stem}.ao.json").read_text(encoding="utf-8"))
        for stem in TREES["nsls2"]
    }

    def setpoints(stem: str) -> list[str]:
        names = ao[stem]["HCM"]["Setpoint"]["ChannelNames"]
        return [name for name in names if isinstance(name, str) and name in written]

    ring = setpoints("nsls2.storagering")
    line = setpoints("nsls2.ltb")
    assert ring and line
    assert {written[name].get("signal") for name in ring} == {"current_x_setpoint"}
    assert {written[name].get("signal") for name in line} == {None}


def test_a_field_s_signal_role_lands_on_its_channels(
    spear3: Path, parsed: Callable[..., Any]
) -> None:
    channels = _by_id(parsed(spear3, "channels.yaml"))
    groups = _by_id(parsed(spear3, "groups.yaml"))
    assert channels["01G-BPM1:U"]["signal"] == "position_x_readback"
    assert channels["MS1-BD:CurrSetpt"]["signal"] == "current_setpoint"
    assert all("signals" not in group for group in groups.values())


def test_plane_twins_are_one_group(spear3: Path, parsed: Callable[..., Any]) -> None:
    groups = _by_id(parsed(spear3, "groups.yaml"))
    mapping = yaml.safe_load((spear3 / MAPPING_FILE).read_text(encoding="utf-8"))["families"]
    twins = ["BPMx", "BPMy", "BTSBPMx", "BTSBPMy", "KickerAmp", "KickerDelay"]
    twins += ["BLErr", "BLOpen", "BLSum"]

    assert {"BPM", "BTSBPM", "Kicker", "BL"} <= set(groups)
    assert set(twins).isdisjoint(groups)
    assert {"BPMx", "BPMy"} <= set(groups["BPM"]["names"])
    for twin in ("BPMx", "BPMy"):
        assert mapping[twin]["description"] in groups["BPM"]["description"]
    assert len(groups) == 38


def test_two_folds_with_one_stem_keep_both_groups() -> None:
    from osprey_facility.layers.mml.importer import _physical_groups

    def group(token: str, members: list[str]) -> dict[str, Any]:
        return {"id": token, "members": members}

    groups = {
        "BPMa": group("BPMa", ["A1", "A2"]),
        "BPMb": group("BPMb", ["A1", "A2"]),
        "BPMx": group("BPMx", ["X1", "X2"]),
        "BPMy": group("BPMy", ["X1", "X2"]),
    }

    folded = _physical_groups(groups)

    assert sorted(folded) == ["BPMa", "BPMx"]
    assert folded["BPMa"]["members"] == ["A1", "A2"]
    assert folded["BPMx"]["members"] == ["X1", "X2"]


def test_a_channel_is_described_by_its_device_and_its_field_sentence(
    spear3: Path, parsed: Callable[..., Any]
) -> None:
    channel = _by_id(parsed(spear3, "channels.yaml"))["01G-BPM1:U"]
    device = _by_id(parsed(spear3, "devices.yaml"))[channel["on"]["device"]]
    mapping = yaml.safe_load((spear3 / MAPPING_FILE).read_text(encoding="utf-8"))["families"]
    sentence = mapping["BPMx"]["fields"]["Monitor"]["description"]

    assert channel["description"] == f"{device['label']}: {sentence}"


def test_a_readback_several_setpoints_share_pairs_none_of_them(tmp_path: Path) -> None:
    facility = tmp_path / "facility"
    (facility / MAPPING_FILE).parent.mkdir(parents=True)
    shutil.copyfile(FIXTURES / "paired" / MAPPING_FILE, facility / MAPPING_FILE)
    import_mml([FIXTURES / "paired" / "quokka.ring.ao.json"], facility)
    channels = _by_id(_rows(facility, "channels.yaml"))
    assert channels["QK:R12:HCM:RB"]["endpoint_of"] == ["RING/hcm_1", "RING/hcm_2"]
    result = run_stages(facility, project_name="demo", extra_checks=FRAMEWORK_CHECKS)
    assert not result.errors
    built = _by_id(result.validated.document["channels"])
    for setpoint in ("QK:R1:HCM1:SP", "QK:R2:HCM1:SP"):
        assert channels[setpoint]["role"] == "setpoint"
        assert "pair" not in channels[setpoint], setpoint
        assert built[setpoint]["pair"] == setpoint


def test_the_export_tags_the_tune_and_chromaticity_correctors_in_export_order() -> None:
    exports = read_exports([FIXTURES / "spear3" / "spear3.storagering.ao.json"])
    (system,) = exports.systems
    assert exports.correctors == {system: {"quad": ("QF", "QD"), "sext": ("SF", "SD")}}


def test_an_export_refusing_its_corrector_sections_tags_no_corrector() -> None:
    assert read_exports([FIXTURES / "synthetic" / "quokka.sr.ao.json"]).correctors == {}
