"""The mml layer's wiring pass: each imported model's deck and wiring records.

Each case imports a fixture tree's exports into a fresh ``facility/``
under the tree's layer mapping. The cases that only read a clean import of a
whole tree share the run's one import of it (``mml_imported``), and the parse
of its records.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors.simulation.engines import Linear, Table, record_addresses, wired_channels
from osprey_facility.errors import ImportStop
from osprey_facility.layers.mml import decks
from osprey_facility.layers.mml.importer import LAYER_DIR, import_mml
from osprey_facility.layers.mml.mapping import MAPPING_FILE, read_mapping
from osprey_facility.layers.mml.wiring import _Derived, _kept, _one_way
from osprey_facility_tests._mml_trees import SUPPORTED
from tests.facility._mml_built import MmlImport, load_yaml, read_yaml

#: The module's transfer-line fixture is made once per module, which only holds on one worker.
pytestmark = pytest.mark.xdist_group("layer_mml_wiring")

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "mml"

#: Each tree's exports, by the stem every file of one export is named after.
TREES = {tree.name: tree.exports for tree in SUPPORTED if "A" in tree.check}

#: The system each export stem carries, which names its model in both trees.
SYSTEMS: dict[str, str] = {
    "spear3.storagering": "StorageRing",
    "nsls2.storagering": "StorageRing",
    "nsls2.ltb": "LTB",
}

#: The model both trees name their storage lattice.
STORAGE = "StorageRing"

Edit = Callable[[dict[str, Any]], None]


def _facility(root: Path, tree: str, edit: Edit | None = None) -> Path:
    facility = root / "facility"
    target = facility / MAPPING_FILE
    target.parent.mkdir(parents=True)
    document = load_yaml(FIXTURES / tree / MAPPING_FILE)
    if edit is not None:
        edit(document)
    target.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return facility


def _exports(root: Path, tree: str, stems: tuple[str, ...], drop: tuple[str, ...] = ()) -> list:
    """The tree's exports copied under ``root``, without the siblings ``drop`` names."""
    exports = root / "exports"
    exports.mkdir()
    for stem in stems:
        for source in sorted((FIXTURES / tree).glob(f"{stem}.*")):
            if not source.name.endswith(drop):
                shutil.copyfile(source, exports / source.name)
    return [exports / f"{stem}.ao.json" for stem in stems]


def _models(facility: Path) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in read_yaml(facility / LAYER_DIR / "models.yaml")}


def _layer_files(facility: Path) -> list[str]:
    return sorted(p.relative_to(facility).as_posix() for p in facility.rglob("*") if p.is_file())


def _stops(root: Path, tree: str, stems: tuple[str, ...], edit: Edit, drop: tuple = ()) -> str:
    """Import with an edited mapping, expecting a stop that writes nothing."""
    facility = _facility(root, tree, edit)
    with pytest.raises(ImportStop) as stop:
        import_mml(_exports(root, tree, stems, drop), facility)
    assert _layer_files(facility) == [MAPPING_FILE]
    return stop.value.format_message()


class _Imported:
    """A whole tree's clean import: what it wrote, printed and holds.

    Every case that reads it only reads: none writes under ``facility`` or
    changes a parsed record, so the run's one import serves them all.
    """

    def __init__(self, imported: MmlImport) -> None:
        self._imported = imported
        self.facility = imported.facility
        self.written = imported.written
        self.printed = imported.printed

    @property
    def model_rows(self) -> list[dict[str, Any]]:
        """The rows of ``models.yaml``, in the order the import wrote them."""
        rows: list[dict[str, Any]] = self._imported.rows("models.yaml")
        return rows

    @cached_property
    def models(self) -> dict[str, dict[str, Any]]:
        return {row["name"]: row for row in self.model_rows}

    @property
    def channel_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = self._imported.rows("channels.yaml")
        return rows


@pytest.fixture(scope="module")
def imports(mml_imported: Callable[[str], MmlImport]) -> Callable[[str], _Imported]:
    """Each tree's clean import, read on its first request, then served to every reader."""
    done: dict[str, _Imported] = {}

    def imported(tree: str) -> _Imported:
        if tree not in done:
            done[tree] = _Imported(mml_imported(tree))
        return done[tree]

    return imported


@pytest.fixture(scope="module", params=sorted(TREES))
def tree(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture(scope="module")
def imported(tree: str, imports: Callable[[str], _Imported]) -> _Imported:
    return imports(tree)


def _slices(record: dict[str, Any]) -> list[tuple[str, float]]:
    if "element" not in record and "slices" not in record:
        return []
    pieces = record.get("slices") or [{"element": record["element"]}]
    return [(piece["element"], piece.get("weight", 1.0)) for piece in pieces]


def _names_element(record: dict[str, Any]) -> bool:
    return "element" in record or "slices" in record


# --- the entry and its deck ---------------------------------------------------------


def test_models_yaml_holds_one_entry_per_imported_system(tree: str, imported: _Imported) -> None:
    assert sorted(row["name"] for row in imported.model_rows) == sorted(
        SYSTEMS[stem] for stem in TREES[tree]
    )


def test_every_entry_names_its_deck_between_engine_and_settings(imported: _Imported) -> None:
    for name, entry in imported.models.items():
        assert entry["deck"] == f"imported/mml/decks/{name}.json"
        assert [key for key in entry if key != "settings"] == ["name", "engine", "deck", "wiring"]
        assert list(entry)[-1] == "wiring"
        assert (imported.facility / entry["deck"]).is_file()


def test_every_written_deck_is_the_served_deck_of_its_export(
    tree: str, imported: _Imported
) -> None:
    from osprey_facility.layers.mml.importer import read_exports
    from osprey_facility.layers.mml.loaders.mat import load_lattice

    mapping = read_mapping(FIXTURES / tree / MAPPING_FILE)
    for stem in TREES[tree]:
        system = SYSTEMS[stem]
        ao = read_exports([FIXTURES / tree / f"{stem}.ao.json"]).ao[system]
        ad = json.loads((FIXTURES / tree / f"{stem}.ad.json").read_text(encoding="utf-8"))
        addressing = decks.address_elements(
            mapping.models[system], load_lattice(FIXTURES / tree / f"{stem}.lattice.mat"), ao, ad
        )
        written = imported.facility / decks.DECKS_DIR / f"{system}.json"
        assert written.read_text(encoding="utf-8") == decks.deck_text(decks.served_deck(addressing))


def test_the_spear3_energy_knob_drives_the_deck_energy_through_its_energy_table(
    imports: Callable[[str], _Imported],
) -> None:
    from osprey_connectors.simulation.engines import curve_from_record, to_hardware

    wiring = _spear3_wiring(imports)
    knob = wiring["MS1-BD:CurrSetpt"]
    assert set(knob) == {"address", "direction", "inputs", "engine", "calibration"}
    assert knob["engine"] == {"attribute": "energy"}
    (record,) = [
        record
        for record in imports("spear3").models[STORAGE]["wiring"]
        if "MS1-BD:CurrSetpt" in record_addresses(record)
    ]
    assert record_addresses(record) == ["MS1-BD:CurrSetpt", "MS1-BD:Curr"]
    assert _physics(wiring["MS1-BD:Curr"]) == _physics(knob)
    va = json.loads((FIXTURES / "spear3" / "spear3.storagering.va.json").read_text("utf-8"))
    table = va["families"]["BEND"]["energy_table"]
    calibration = knob["calibration"]
    current = to_hardware(
        curve_from_record(calibration["curve"]),
        curve_from_record(calibration["inverse"]),
        table["energy_at_nominal"] * 1e9,
    )
    assert current == pytest.approx(table["I_nom"], rel=1e-3)


def test_every_member_s_readback_of_a_shared_supply_follows_it(
    imports: Callable[[str], _Imported],
) -> None:
    wiring = _spear3_wiring(imports)
    supply = wiring["11G-QSS1:CurrSetpt"]
    assert len(supply["slices"]) == 2
    for readback in ("11G-QSS1:Curr1", "11G-QSS2:Curr1"):
        assert _physics(wiring[readback]) == _physics(supply)


def _physics(channel: dict[str, Any]) -> dict[str, Any]:
    """What a wired channel sets or reads: its element or slices, engine block and calibration."""
    return {key: channel.get(key) for key in ("element", "slices", "engine", "calibration")}


def _spear3_wiring(imports: Callable[[str], _Imported]) -> dict[str, dict[str, Any]]:
    return {
        record["address"]: record
        for record in wired_channels(imports("spear3").models[STORAGE]["wiring"])
    }


def test_a_series_member_follows_its_own_row_from_its_own_nominal(
    imports: Callable[[str], _Imported],
) -> None:
    from osprey_connectors.simulation.engines import curve_from_record, evaluate, to_hardware

    record = _spear3_wiring(imports)["MS1-QDZ:CurrSetpt"]
    va = json.loads((FIXTURES / "spear3" / "spear3.storagering.va.json").read_text("utf-8"))
    family = va["families"]["QDZ"]
    nominals = family["nominals"]["Setpoint"]["values"]
    rows = family["Setpoint"]["calibration"]
    first, fourth = (Table(tuple(rows["grid"][i]), tuple(rows["values"][i])) for i in (0, 3))
    start = (nominals[0] + nominals[3]) / 2.0

    curve = curve_from_record(record["calibration"]["curve"])
    inverse = curve_from_record(record["calibration"]["inverse"])
    at_nominal = evaluate(first, nominals[0])
    assert to_hardware(curve, inverse, at_nominal) == pytest.approx(start, rel=1e-9)
    assert "curve" not in record["slices"][0]
    own = curve_from_record(record["slices"][1]["curve"])
    for step in (0.0, 0.5, -0.5):
        assert evaluate(curve, start + step) == pytest.approx(
            evaluate(first, nominals[0] + step), rel=1e-12
        )
        assert evaluate(own, start + step) == pytest.approx(
            evaluate(fourth, nominals[3] + step), rel=1e-12
        )


def test_a_string_of_one_nominal_and_one_row_is_written_as_one_curve(
    imports: Callable[[str], _Imported],
) -> None:
    record = _spear3_wiring(imports)["MS1-QF:CurrSetpt"]
    assert len(record["slices"]) > 1
    assert not any("curve" in piece for piece in record["slices"])
    assert {abs(piece.get("weight", 1.0)) for piece in record["slices"]} == {1.0}


def test_every_wired_element_is_in_the_written_deck_exactly_once(imported: _Imported) -> None:
    for entry in imported.models.values():
        document = json.loads((imported.facility / entry["deck"]).read_text(encoding="utf-8"))
        names = Counter(element["FamName"] for element in document["elements"])
        wired = {name for record in entry["wiring"] for name, _ in _slices(record)}
        assert wired
        assert sorted(name for name in wired if names[name] != 1) == []


def test_models_yaml_states_every_record_in_full(imported: _Imported) -> None:
    text = (imported.facility / LAYER_DIR / "models.yaml").read_text(encoding="utf-8")
    assert [line for line in text.splitlines() if "&id" in line or "*id" in line] == []


def test_every_wired_address_is_a_channel_record(imported: _Imported) -> None:
    channels = {row["id"] for row in imported.channel_rows}
    for entry in imported.models.values():
        addresses = [record["address"] for record in wired_channels(entry["wiring"])]
        assert len(addresses) == len(set(addresses))
        assert set(addresses) <= channels
        firsts = [record_addresses(record)[0] for record in entry["wiring"]]
        assert firsts == sorted(firsts)


def test_every_device_of_a_shared_endpoint_is_named_by_a_slice(imported: _Imported) -> None:
    shared = {
        row["id"]: row["endpoint_of"] for row in imported.channel_rows if "endpoint_of" in row
    }
    wired = 0
    for entry in imported.models.values():
        for record in wired_channels(entry["wiring"]):
            if record["address"] not in shared or not _names_element(record):
                continue
            wired += 1
            named = [piece.get("device") for piece in record["slices"]]
            assert sorted(set(named)) == sorted(shared[record["address"]]), record["address"]
    assert wired


def test_a_second_import_writes_the_same_decks_and_wiring(
    tree: str, imported: _Imported, tmp_path: Path
) -> None:
    again = _facility(tmp_path, tree)
    import_mml([FIXTURES / tree / f"{stem}.ao.json" for stem in TREES[tree]], again)
    names = ["models.yaml", *(f"decks/{SYSTEMS[stem]}.json" for stem in TREES[tree])]
    first = imported.facility / LAYER_DIR
    for name in names:
        assert (again / LAYER_DIR / name).read_bytes() == (first / name).read_bytes()


def test_the_import_returns_each_deck_it_wrote(imports: Callable[[str], _Imported]) -> None:
    spear3 = imports("spear3")
    assert TREES["spear3"] == ("spear3.storagering",)
    assert spear3.facility / decks.DECKS_DIR / "StorageRing.json" in spear3.written


def test_a_deck_of_a_model_the_import_does_not_carry_is_removed(
    tmp_path: Path, imports: Callable[[str], _Imported]
) -> None:
    # A copy of the shared import is the facility a first import leaves behind.
    facility = tmp_path / "facility"
    shutil.copytree(imports("spear3").facility, facility)
    exports = [FIXTURES / "spear3" / f"{stem}.ao.json" for stem in TREES["spear3"]]
    stale = facility / decks.DECKS_DIR / "Other.json"
    shutil.copyfile(facility / decks.DECKS_DIR / "StorageRing.json", stale)
    import_mml(exports, facility)
    assert sorted(p.name for p in (facility / decks.DECKS_DIR).iterdir()) == ["StorageRing.json"]


# --- stops --------------------------------------------------------------------------


def test_a_wired_family_the_export_places_no_device_of_stops_per_family(tmp_path: Path) -> None:
    def unplaced(document: dict[str, Any]) -> None:
        wiring = document["models"]["StorageRing"].setdefault("wiring", {})
        for family, axis in (("LTBBPMx", "x"), ("LTBBPMy", "y")):
            wiring[family] = {
                "element_field": "Monitor",
                "engine": {"axis": axis},
                "calibration": "linear",
            }

    assert _stops(tmp_path, "spear3", TREES["spear3"], unplaced).splitlines() == [
        "import mml: export-invalid: StorageRing: family LTBBPMx is wired through Monitor "
        "and the export places none of its devices",
        "import mml: export-invalid: StorageRing: family LTBBPMy is wired through Monitor "
        "and the export places none of its devices",
    ]


def _unstated(root: Path, family: str, edit: Callable[[dict[str, Any]], None] | None = None):
    """The spear3 export with ``family``'s nominals unstated, its facts edited by ``edit``."""
    sources = _exports(root, "spear3", TREES["spear3"])
    path = sources[0].parent / "spear3.storagering.va.json"
    va = json.loads(path.read_text(encoding="utf-8"))
    facts = va["families"][family]
    facts["nominals"]["Setpoint"]["values"] = ["NaN"] * len(facts["device_list"])
    if edit is not None:
        edit(facts)
    path.write_text(json.dumps(va), encoding="utf-8")
    return sources


def _uncalibrated(root: Path, family: str, device: int) -> list[Path]:
    """The spear3 export with one device's Setpoint calibration row stated as no numbers."""
    sources = _exports(root, "spear3", TREES["spear3"])
    path = sources[0].parent / "spear3.storagering.va.json"
    va = json.loads(path.read_text(encoding="utf-8"))
    values = va["families"][family]["Setpoint"]["calibration"]["values"]
    values[device] = ["NaN"] * len(values[device])
    path.write_text(json.dumps(va), encoding="utf-8")
    return sources


@pytest.mark.parametrize(
    ("device", "message"),
    [
        pytest.param(
            0,
            "import mml: export-invalid: StorageRing: family QDZ device 1: "
            "its Setpoint block states no calibration",
            id="first-device-of-a-supply",
        ),
        pytest.param(
            3,
            "import mml: export-invalid: StorageRing: family QDZ device 4: "
            "its Setpoint block states no calibration",
            id="later-series-member",
        ),
    ],
)
def test_a_device_that_states_no_calibration_row_stops_the_import(
    tmp_path: Path, device: int, message: str
) -> None:
    facility = _facility(tmp_path, "spear3")
    with pytest.raises(ImportStop) as stop:
        import_mml(_uncalibrated(tmp_path, "QDZ", device), facility)
    assert _layer_files(facility) == [MAPPING_FILE]
    assert stop.value.format_message() == message


def test_a_one_way_family_with_no_nominal_is_wired_from_the_deck(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = _unstated(tmp_path, "Q9S")
    facility = _facility(tmp_path, "spear3")
    import_mml(sources, facility)
    wired = {record["address"] for record in wired_channels(_models(facility)[STORAGE]["wiring"])}
    assert {"09S-QF1:CurrSetpt", "09S-QD1:CurrSetpt", "09S-QF2:CurrSetpt"} <= wired
    assert (
        "import mml: nominal not stated: StorageRing: family Q9S; start value from the deck"
        in capsys.readouterr().out.splitlines()
    )


def test_a_turning_conversion_with_no_nominal_stops_the_import(tmp_path: Path) -> None:
    def turning(facts: dict[str, Any]) -> None:
        calibration = facts["Setpoint"]["calibration"]
        for row in calibration["grid"]:
            row[-1] = row[0]

    facility = _facility(tmp_path, "spear3")
    with pytest.raises(ImportStop) as stop:
        import_mml(_unstated(tmp_path, "Q9S", turning), facility)
    assert stop.value.format_message() == (
        "import mml: export-invalid: StorageRing: family Q9S is wired through Setpoint and "
        "the export states no hardware nominal for 3 of its 3 devices"
    )


def test_a_series_supply_with_no_nominal_stops_the_import(tmp_path: Path) -> None:
    facility = _facility(tmp_path, "spear3")
    with pytest.raises(ImportStop) as stop:
        import_mml(_unstated(tmp_path, "QF"), facility)
    assert stop.value.format_message().startswith(
        "import mml: export-invalid: StorageRing: family QF is wired through Setpoint and "
        "the export states no hardware nominal for"
    )


def test_what_the_deck_pass_refuses_stops_the_import(tmp_path: Path) -> None:
    def unranked(document: dict[str, Any]) -> None:
        document["models"]["StorageRing"]["wiring"]["QF"]["engine"]["attribute"] = "K"

    assert _stops(tmp_path, "spear3", TREES["spear3"], unranked) == (
        "import mml: export-invalid: StorageRing: family QF drives K; wire it to an axis "
        "or to PolynomB, PolynomA, KickAngle, energy or Frequency"
    )


def test_wired_families_without_a_saved_deck_stop_the_import(tmp_path: Path) -> None:
    message = _stops(tmp_path, "spear3", TREES["spear3"], lambda _: None, drop=(".lattice.mat",))
    assert message == (
        "import mml: export-invalid: StorageRing: the mapping wires families "
        "and the export saved no deck"
    )


def test_a_calibration_of_another_shape_than_the_mapping_names_stops(tmp_path: Path) -> None:
    def table(document: dict[str, Any]) -> None:
        document["models"]["StorageRing"]["wiring"]["HCM"]["calibration"] = "table"

    assert _stops(tmp_path, "spear3", TREES["spear3"], table) == (
        "import mml: export-invalid: StorageRing: family HCM device 1: the mapping names "
        "a table calibration and the export states a linear one"
    )


def test_a_wired_address_no_channel_record_carries_stops(tmp_path: Path) -> None:
    def skipped(document: dict[str, Any]) -> None:
        document["families"]["RF"]["channels"] = 0

    lines = _stops(tmp_path, "spear3", TREES["spear3"], skipped).splitlines()
    assert lines
    for line in lines:
        assert line.startswith("import mml: reference-missing: wiring StorageRing/")
        assert line.endswith(": no channel record carries the address")


def test_a_driven_readback_the_export_states_no_way_back_for_stops(tmp_path: Path) -> None:
    facility = _facility(tmp_path, "nsls2")
    exports = _exports(tmp_path, "nsls2", TREES["nsls2"])
    sibling = exports[0].with_name("nsls2.ltb.va.json")
    document = json.loads(sibling.read_text(encoding="utf-8"))
    del document["families"]["Q"]["Monitor"]["monitor_inverse"]
    sibling.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ImportStop) as stop:
        import_mml(exports, facility)

    assert _layer_files(facility) == [MAPPING_FILE]
    lines = stop.value.format_message().splitlines()
    assert lines
    for line in lines:
        assert line.startswith("import mml: export-invalid: LTB: family Q device ")
        assert ": serves its readback on " in line
        assert line.endswith(" and states no monitor_inverse")


def test_an_unanswered_cavity_voltage_stays_mapping_undecided(tmp_path: Path) -> None:
    def unanswered(document: dict[str, Any]) -> None:
        del document["models"]["StorageRing"]["wiring"]["RF"]["voltage"]

    assert _stops(tmp_path, "nsls2", TREES["nsls2"], unanswered) == (
        "import mml: mapping-undecided: models.StorageRing.wiring.RF.voltage: "
        "answer the cavity voltage in volts; the deck holds no cavity"
    )


# --- curves -------------------------------------------------------------------------


def test_a_curve_that_turns_back_keeps_the_stretch_holding_the_operating_point() -> None:
    curve = Table(grid=(0.0, 1.0, 2.0, 1.5, 1.0), values=(0.0, 10.0, 20.0, 30.0, 40.0))
    assert _one_way(curve, "family Q device 1", "calibration", hardware=0.9) == Table(
        grid=(0.0, 1.0, 2.0), values=(0.0, 10.0, 20.0)
    )


def test_a_curve_back_to_hardware_is_placed_on_its_values() -> None:
    curve = Table(grid=(0.0, 1.0, 2.0, 1.5, 1.0), values=(0.0, 10.0, 20.0, 30.0, 40.0))
    kept = _one_way(curve, "family Q device 1", "monitor_inverse", hardware=38.0, on_values=True)
    assert kept == Table(grid=(2.0, 1.5, 1.0), values=(20.0, 30.0, 40.0))


def test_a_curve_that_reads_one_way_and_a_straight_line_are_kept_whole() -> None:
    table = Table(grid=(0.0, 1.0, 2.0), values=(0.0, 10.0, 20.0))
    line = Linear(gain=2.0, offset=1.0)
    assert _one_way(table, "family Q device 1", "calibration", hardware=5.0) is table
    assert _one_way(line, "family Q device 1", "calibration", hardware=5.0) is line


def test_a_curve_that_stands_still_everywhere_is_refused() -> None:
    curve = Table(grid=(1.0, 1.0, 1.0), values=(0.0, 1.0, 2.0))
    with pytest.raises(ValueError, match="repeats one sampled point across the whole grid"):
        _one_way(curve, "family Q device 1", "calibration", hardware=1.0)


# --- the transfer line --------------------------------------------------------------


@pytest.fixture(scope="module")
def transfer(imports: Callable[[str], _Imported]) -> dict[str, Any]:
    return imports("nsls2").models["LTB"]


def test_the_transfer_line_keeps_its_single_pass_settings_beside_its_wiring(
    transfer: dict[str, Any],
) -> None:
    assert transfer["settings"]["pyat"]["solve"] == "single_pass"
    assert set(transfer["settings"]["pyat"]) == {"solve", "twiss_in"}
    assert transfer["wiring"]


def test_the_transfer_line_wires_its_correctors_quadrupoles_and_monitors(
    transfer: dict[str, Any],
) -> None:
    ao = json.loads((FIXTURES / "nsls2" / "nsls2.ltb.ao.json").read_text(encoding="utf-8"))

    def addresses(*families: str) -> set[str]:
        return {
            name.strip()
            for family in families
            for field in ("Setpoint", "Monitor")
            for name in ao[family].get(field, {}).get("ChannelNames", [])
            if name.strip()
        }

    wired = {record["address"] for record in wired_channels(transfer["wiring"])}
    assert len(addresses("BPMx")) == len(addresses("BPMy")) == 6
    assert wired == addresses("HCM", "VCM", "Q", "BPMx", "BPMy")
    assert not wired & addresses("BEND", "Screen")
    engines = Counter(
        record["engine"]["axis"]
        if "axis" in record["engine"]
        else (record["engine"]["attribute"], record["engine"]["index"])
        for record in wired_channels(transfer["wiring"])
    )
    assert engines == {
        ("KickAngle", 0): 16,
        ("KickAngle", 1): 16,
        ("PolynomB", 1): 30,
        "x": 6,
        "y": 6,
    }


def test_every_transfer_line_monitor_reads_millimetres_as_metres(
    transfer: dict[str, Any],
) -> None:
    monitors = [record for record in transfer["wiring"] if "axis" in record["engine"]]
    assert len(monitors) == 12
    for record in monitors:
        assert record["calibration"] == {
            "curve": {"linear": {"gain": 0.001, "offset": 0.0}},
            "inverse": {"linear": {"gain": 1000.0, "offset": 0.0}},
            "energy_scaling": "none",
        }, record["address"]


def test_no_transfer_line_monitor_family_is_imported_without_its_nominal(
    imports: Callable[[str], _Imported],
) -> None:
    unstated = _printed(imports("nsls2").printed, "nominal not stated")
    assert not [line for line in unstated if "family BPM" in line]


def test_the_transfer_line_carries_the_calibrations_its_export_states(
    transfer: dict[str, Any],
) -> None:
    ao = json.loads((FIXTURES / "nsls2" / "nsls2.ltb.ao.json").read_text(encoding="utf-8"))
    va = json.loads((FIXTURES / "nsls2" / "nsls2.ltb.va.json").read_text(encoding="utf-8"))
    wiring = {record["address"]: record for record in wired_channels(transfer["wiring"])}
    for family in ("HCM", "VCM", "Q"):
        facts = va["families"][family]
        stated = facts["Setpoint"]["calibration"]
        inverse = facts["Monitor"]["monitor_inverse"]
        for device, name in enumerate(ao[family]["Setpoint"]["ChannelNames"]):
            calibration = wiring[name.strip()]["calibration"]
            assert calibration == {
                "curve": {
                    "linear": {"gain": stated["gain"][device], "offset": stated["offset"][device]}
                },
                "inverse": {
                    "linear": {"gain": inverse["gain"][device], "offset": inverse["offset"][device]}
                },
                "energy_scaling": facts["Setpoint"]["energy_scaling"],
            }


# --- what the import derives ----------------------------------------------------------


def _printed(out: str, what: str) -> list[str]:
    return [line for line in out.splitlines() if what in line]


def test_each_family_whose_supply_feeds_several_devices_is_named_once_with_its_count(
    imports: Callable[[str], _Imported],
) -> None:
    counts = [
        ("QF", 1),
        ("QD", 1),
        ("QFC", 2),
        ("QDX", 1),
        ("QFX", 1),
        ("QDY", 1),
        ("QFY", 1),
        ("QDZ", 1),
        ("QFZ", 1),
        ("SF", 1),
        ("SD", 1),
        ("SFM", 1),
        ("SDM", 1),
        ("SkewQuad", 1),
        ("BEND", 1),
    ]
    assert _printed(imports("spear3").printed, "supplies folded") == [
        f"import mml: supplies folded: StorageRing: family {family} ({count})"
        for family, count in counts
    ]


def test_the_nsls2_series_families_are_named_with_their_supply_counts(
    imports: Callable[[str], _Imported],
) -> None:
    assert _printed(imports("nsls2").printed, "supplies folded") == [
        "import mml: supplies folded: StorageRing: family SM2 (5)",
        "import mml: supplies folded: StorageRing: family SH1 (8)",
        "import mml: supplies folded: StorageRing: family SL2 (5)",
        "import mml: supplies folded: StorageRing: family SQ (30)",
    ]


def test_a_family_whose_curves_turn_back_is_named_once_with_the_count_it_trimmed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = _exports(tmp_path, "spear3", TREES["spear3"])
    path = sources[0].parent / "spear3.storagering.va.json"
    va = json.loads(path.read_text(encoding="utf-8"))
    for row in va["families"]["Q9S"]["Setpoint"]["calibration"]["grid"]:
        row[-1] = row[0]
    path.write_text(json.dumps(va), encoding="utf-8")
    facility = _facility(tmp_path, "spear3")
    import_mml(sources, facility)
    assert _printed(capsys.readouterr().out, "curves trimmed") == [
        "import mml: curves trimmed: StorageRing: family Q9S (3)"
    ]


def test_an_export_with_no_turning_curve_and_no_series_names_neither(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    facility = _facility(tmp_path, "synthetic")
    import_mml([FIXTURES / "synthetic" / "quokka.sr.ao.json"], facility)
    out = capsys.readouterr().out
    assert "curves trimmed" not in out
    assert "supplies folded" not in out


def test_a_cut_is_counted_once_and_a_whole_curve_not_at_all() -> None:
    turning = Table(grid=(0.0, 1.0, 2.0, 1.5, 1.0), values=(0.0, 10.0, 20.0, 30.0, 40.0))
    table = Table(grid=(0.0, 1.0, 2.0), values=(0.0, 10.0, 20.0))
    line = Linear(gain=2.0, offset=1.0)
    derived = _Derived()
    where = "family Q device 1"
    assert _kept(turning, where, "calibration", derived, hardware=0.9) == _one_way(
        turning, where, "calibration", hardware=0.9
    )
    assert _kept(table, where, "calibration", derived, hardware=5.0) is table
    assert _kept(line, where, "calibration", derived, hardware=5.0) is line
    assert derived.trimmed == 1
