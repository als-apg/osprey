"""The mml layer's seed-once files: authored files an import creates when absent.

Each case imports a fixture tree's exports into a fresh ``facility/``
under the tree's layer mapping and reads the authored files the import
seeded beside the layer's records. The build cases run the in-process build
over the imported tree. The cases that only read a clean import of a whole
tree share the run's one import of it (``mml_imported``), and those that read
its build the run's one build (``mml_built``); a case that changes the
facility works on its own copy.
"""

from __future__ import annotations

import json
import shutil
import sys
import types
from collections import Counter
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors.simulation.engines import record_addresses, wired_channels
from osprey_facility.build import LATER_STAGES, build_facility
from osprey_facility.errors import FacilityBuildError, ImportStop
from osprey_facility.layers import HEADER
from osprey_facility.layers.mml import seed as seed_module
from osprey_facility.layers.mml.importer import (
    LAYER_DIR,
    import_mml,
    read_exports,
    write_records,
)
from osprey_facility.layers.mml.mapping import MAPPING_FILE, read_mapping
from osprey_facility.layers.mml.seed import READOUT_FILE, TUNING, band
from osprey_facility.records import FacilityRecords
from osprey_facility.sources import group_families
from osprey_facility.validate import known_classes, record_writable, run_stages
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._mml_built import (
    BUILT,
    TREES,
    WIDENED,
    BuiltModel,
    MmlImport,
    export_files,
    import_record,
    load_yaml,
    mapped_facility,
    read_yaml,
    widen,
)

#: The module's readers share the parse of each import, which only holds on one worker.
pytestmark = [
    pytest.mark.xdist_group("mml_layer_seed_once"),
    pytest.mark.usefixtures("entry_points_read_afresh"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "mml"

#: The corrector setpoint the synthetic export starts outside its own ``Range``.
OUTSIDE = "QK:HC:1:CUR:SP"


def _edited(root: Path, tree: str, stem: str, edit: Any) -> Path:
    """Copy one export of a tree, apply ``edit`` to its AO document and return the AO."""
    exports = root / "exports"
    exports.mkdir()
    for source in sorted((FIXTURES / tree).glob(f"{stem}.*")):
        shutil.copyfile(source, exports / source.name)
    ao = exports / f"{stem}.ao.json"
    document = json.loads(ao.read_text(encoding="utf-8"))
    edit(document)
    ao.write_text(json.dumps(document), encoding="utf-8")
    return ao


def _load(path: Path) -> Any:
    """``path`` parsed once for every reader; the caller only reads it."""
    return read_yaml(path)


def _limits(facility: Path) -> dict[str, dict[str, Any]]:
    return {row["address"]: row for row in _load(facility / "limits.yaml")["records"]}


def _wired(facility: Path) -> set[str]:
    return {
        record["address"]
        for model in _load(facility / LAYER_DIR / "models.yaml")
        for record in wired_channels(model.get("wiring", []))
    }


def _roles(facility: Path) -> dict[str, str]:
    channels = _load(facility / LAYER_DIR / "channels.yaml")
    return {channel["id"]: channel.get("role", "readback") for channel in channels}


def _authored(facility: Path) -> dict[str, bytes]:
    """Every file outside the layer directory, by its path under ``facility``."""
    return {
        path.relative_to(facility).as_posix(): path.read_bytes()
        for path in sorted(facility.rglob("*"))
        if path.is_file() and LAYER_DIR not in path.relative_to(facility).as_posix()
    }


class _Imported:
    """A whole tree imported into a fresh facility: what it wrote, printed and holds.

    Every case that reads it only reads: none writes under ``facility`` or
    changes a parsed record, so one import serves them all.
    """

    def __init__(self, imported: MmlImport) -> None:
        self.facility = imported.facility
        self.written = imported.written
        self.printed = imported.printed

    @cached_property
    def wired(self) -> set[str]:
        return _wired(self.facility)

    @cached_property
    def roles(self) -> dict[str, str]:
        return _roles(self.facility)

    def copy(self, root: Path) -> Path:
        """The imported facility copied under ``root``, for a case that changes it."""
        facility = root / "facility"
        shutil.copytree(self.facility, facility)
        return facility


@pytest.fixture(scope="module")
def imports(mml_imported: Callable[[str], MmlImport]) -> Callable[[str], _Imported]:
    """Each tree's one import of the run, read on its first request, then served to every reader."""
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


@pytest.fixture(scope="module")
def synthetic(imports: Callable[[str], _Imported]) -> Path:
    return imports("synthetic").facility


@pytest.fixture(scope="module")
def spear3(imports: Callable[[str], _Imported]) -> Path:
    return imports("spear3").facility


# --- every seeded file --------------------------------------------------------------


def test_every_seeded_file_opens_with_the_header(imported: _Imported) -> None:
    authored = _authored(imported.facility)
    assert {"limits.yaml", "simulation/behaviours.yaml", "vocabulary/classes.yaml"} <= set(authored)
    for name, content in authored.items():
        assert content.decode("utf-8").splitlines()[0] == HEADER, name
    assert HEADER.startswith("# ")
    assert "facility import" in HEADER
    assert "mml" not in HEADER


def test_the_import_returns_each_file_it_seeded(imports: Callable[[str], _Imported]) -> None:
    facility, written = imports("spear3").facility, imports("spear3").written
    seeded = {path.relative_to(facility).as_posix() for path in written} - {
        path.relative_to(facility).as_posix() for path in (facility / LAYER_DIR).rglob("*")
    }
    assert seeded == set(_authored(facility))


def test_a_second_import_leaves_every_seeded_file_as_it_is(
    tree: str, imported: _Imported, tmp_path: Path
) -> None:
    facility = imported.copy(tmp_path)
    before = _authored(facility)
    mapping = (facility / MAPPING_FILE).read_bytes()
    written = import_mml(export_files(tree), facility)
    assert _authored(facility) == before
    assert (facility / MAPPING_FILE).read_bytes() == mapping
    assert not [path for path in written if LAYER_DIR not in path.as_posix()]


def test_a_file_a_person_wrote_is_never_overwritten(tmp_path: Path) -> None:
    facility = mapped_facility(tmp_path, "synthetic")
    authored = {
        "limits.yaml": "records: []\n",
        "simulation/behaviours.yaml": "{}\n",
        "vocabulary/classes.yaml": "- {class: SkewQuadrupole, parent: Quadrupole}\n",
        "simulation/measurement/SR.yaml": "kinds: []\n",
        "simulation/scenarios/readout.yaml": "errors: {}\n",
    }
    for name, text in authored.items():
        (facility / name).parent.mkdir(parents=True, exist_ok=True)
        (facility / name).write_text(text, encoding="utf-8")
    import_mml(export_files("synthetic"), facility)
    for name, text in authored.items():
        if name == "vocabulary/classes.yaml":
            assert (facility / name).read_text(encoding="utf-8").startswith(text), name
        else:
            assert (facility / name).read_text(encoding="utf-8") == text, name


def test_an_existing_classes_file_gains_only_the_classes_it_lacks(
    tmp_path: Path, imports: Callable[[str], _Imported]
) -> None:
    # The classes a clean import of the tree derives, from the run's one import of it.
    derived = [
        row["class"] for row in _load(imports("spear3").facility / "vocabulary" / "classes.yaml")
    ]
    assert len(derived) > 1
    facility = mapped_facility(tmp_path, "spear3")
    held = f"# kept\n- {{class: {derived[-1]}, parent: Instrumentation}}\n"
    (facility / "vocabulary").mkdir()
    (facility / "vocabulary" / "classes.yaml").write_text(held, encoding="utf-8")

    import_mml(export_files("spear3"), facility)

    text = (facility / "vocabulary" / "classes.yaml").read_text(encoding="utf-8")
    assert text.startswith(held)
    rows = [row["class"] for row in _load(facility / "vocabulary" / "classes.yaml")]
    assert rows == [derived[-1], *derived[:-1]]
    import_mml(export_files("spear3"), facility)
    assert (facility / "vocabulary" / "classes.yaml").read_text(encoding="utf-8") == text


def test_one_import_judges_each_export_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey_facility.layers.mml import judgments

    judged: list[str] = []
    judge = judgments.judged_family_views

    def counted(system: str, *args: Any, **kwargs: Any) -> Any:
        judged.append(system)
        return judge(system, *args, **kwargs)

    monkeypatch.setattr(judgments, "judged_family_views", counted)
    facility = mapped_facility(tmp_path, "nsls2")

    import_mml(export_files("nsls2"), facility)

    assert len(judged) == len(TREES["nsls2"])
    assert len(set(judged)) == len(judged)


# --- limits.yaml --------------------------------------------------------------------


def test_limits_hold_records_and_no_other_key(imported: _Imported) -> None:
    document = _load(imported.facility / "limits.yaml")
    assert list(document) == ["records"]
    addresses = [row["address"] for row in document["records"]]
    assert addresses == sorted(set(addresses))
    for row in document["records"]:
        assert set(row) <= {"address", "min_value", "max_value", "writable"}, row["address"]


def test_only_setpoints_carry_a_limits_record(imported: _Imported) -> None:
    roles = imported.roles
    assert {roles[address] for address in _limits(imported.facility)} == {"setpoint"}


def test_every_wired_setpoint_is_writable_inside_its_band(imported: _Imported) -> None:
    roles, limits = imported.roles, _limits(imported.facility)
    wired = {address for address in imported.wired if roles[address] == "setpoint"}
    assert wired
    writable = {address for address, row in limits.items() if row.get("writable") is True}
    assert writable == wired
    for address in wired:
        assert limits[address]["min_value"] <= limits[address]["max_value"], address


def test_a_setpoint_an_earlier_read_field_named_is_writable_inside_its_band(spear3: Path) -> None:
    assert _roles(spear3)["SPEAR:RFFreqSetpt"] == "setpoint"
    assert _limits(spear3)["SPEAR:RFFreqSetpt"] == {
        "address": "SPEAR:RFFreqSetpt",
        "min_value": 0.0,
        "max_value": 2500.0,
        "writable": True,
    }


def test_an_unwired_setpoint_carries_its_band_only(synthetic: Path) -> None:
    limits = _limits(synthetic)
    assert "QK:IDGAP:1:CUR:SP" not in _wired(synthetic)
    assert limits["QK:IDGAP:1:CUR:SP"] == {
        "address": "QK:IDGAP:1:CUR:SP",
        "min_value": 0.0,
        "max_value": 60.0,
    }
    assert limits["QK:QF:1:CUR:SP"] == {
        "address": "QK:QF:1:CUR:SP",
        "min_value": 0.0,
        "max_value": 200.0,
        "writable": True,
    }


def test_a_band_is_the_range_as_stated_never_widened_to_the_nominal(synthetic: Path) -> None:
    va = json.loads((FIXTURES / "synthetic" / "quokka.sr.va.json").read_text(encoding="utf-8"))
    nominal = va["families"]["HC"]["nominals"]["Setpoint"]["values"][0]
    row = _limits(synthetic)[OUTSIDE]
    assert (row["min_value"], row["max_value"]) == (-1.0, 1.0)
    assert nominal > row["max_value"]


@pytest.mark.parametrize(
    ("declared", "indices", "devices", "expected"),
    [
        ([0, 200], [0], 2, (0.0, 200.0)),
        ([200, 0], [1], 2, (0.0, 200.0)),
        ([[0, 100], [0, 200]], [1], 2, (0.0, 200.0)),
        ([[0, 100], [-5, 200]], [0, 1], 2, (0.0, 100.0)),
        (["-Inf", 5], [0], 1, (None, 5.0)),
        ([[0, 100], ["NaN", "NaN"]], [1], 2, (None, None)),
        ([[0, 100]], [1], 2, (None, None)),
        (None, [0], 1, (None, None)),
    ],
)
def test_band_reads_a_flat_pair_or_the_rows_of_the_devices_on_the_address(
    declared: Any, indices: list[int], devices: int, expected: tuple[Any, Any]
) -> None:
    assert band(declared, indices, devices) == expected


def test_the_build_stops_on_a_nominal_outside_its_range(synthetic: Path) -> None:
    with pytest.raises(FacilityBuildError) as stop:
        build_facility(synthetic, project_name="demo", extra_checks=FRAMEWORK_CHECKS)
    assert (stop.value.kind, stop.value.record_kind, stop.value.record_id) == (
        "behaviour-invalid",
        "channel",
        OUTSIDE,
    )
    assert "limits.yaml" in stop.value.sources


def test_the_planted_nominal_is_the_only_stop_of_the_synthetic_tree(synthetic: Path) -> None:
    report = run_stages(
        synthetic, project_name="demo", later=LATER_STAGES, extra_checks=FRAMEWORK_CHECKS
    )
    assert [(error.kind, error.record_kind, error.record_id) for error in report.errors] == [
        ("behaviour-invalid", "channel", OUTSIDE)
    ]


def test_a_later_import_reports_each_differing_range_and_applies_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], imports: Callable[[str], _Imported]
) -> None:
    facility = imports("synthetic").copy(tmp_path)
    before = _authored(facility)

    def widen(document: dict[str, Any]) -> None:
        document["IDGAP"]["Setpoint"]["Range"] = [0, 80]

    ao = _edited(tmp_path, "synthetic", "quokka.sr", widen)
    capsys.readouterr()

    import_mml([ao], facility)

    lines = [line for line in capsys.readouterr().out.splitlines() if "limits differ" in line]
    assert lines == [
        "limits differ: QK:IDGAP:1:CUR:SP: file min_value 0.0, max_value 60.0; "
        "export min_value 0.0, max_value 80.0",
        "limits differ: QK:IDGAP:2:CUR:SP: file min_value 0.0, max_value 60.0; "
        "export min_value 0.0, max_value 80.0",
    ]
    assert _authored(facility) == before


def test_an_import_line_spells_a_record_in_the_limits_reports_words(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], imports: Callable[[str], _Imported]
) -> None:
    from osprey.facility.views.limits import limits_findings

    facility = imports("synthetic").copy(tmp_path)
    address = "QK:IDGAP:1:CUR:SP"
    path = facility / "limits.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    (row,) = [r for r in document["records"] if r["address"] == address]
    assert "writable" not in row
    del row["max_value"]
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    def widen(document: dict[str, Any]) -> None:
        document["IDGAP"]["Setpoint"]["Range"] = [0, 80]

    ao = _edited(tmp_path, "synthetic", "quokka.sr", widen)
    capsys.readouterr()

    import_mml([ao], facility)

    head = f"limits differ: {address}: file "
    (line,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith(head)]
    phrase = line.removeprefix(head).split("; export ")[0]

    (stated,) = [
        r
        for r in yaml.safe_load(path.read_text(encoding="utf-8"))["records"]
        if r["address"] == address
    ]
    (channel,) = [
        c for c in read_yaml(facility / LAYER_DIR / "channels.yaml") if c["id"] == address
    ]
    records = FacilityRecords(
        {
            "channels": [
                {
                    "id": address,
                    "role": "setpoint",
                    "value_type": channel.get("value_type") or "float",
                }
            ],
            "limits": {"records": [stated]},
        }
    )
    reported = f"  {address}: "
    (listed,) = [entry for entry in limits_findings(records, True) if entry.startswith(reported)]
    assert phrase == listed.removeprefix(reported)


def test_a_later_import_names_each_banded_setpoint_the_file_has_no_record_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], imports: Callable[[str], _Imported]
) -> None:
    facility = imports("synthetic").copy(tmp_path)
    path = facility / "limits.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    dropped = sorted(r["address"] for r in document["records"] if "IDGAP" in r["address"])
    assert dropped
    document["records"] = [r for r in document["records"] if r["address"] not in dropped]
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    before = _authored(facility)
    ao = _edited(tmp_path, "synthetic", "quokka.sr", lambda document: None)
    capsys.readouterr()

    import_mml([ao], facility)

    out = capsys.readouterr().out.splitlines()
    (head,) = [line for line in out if line.startswith("limits not recorded:")]
    assert head == (
        f"limits not recorded: {len(dropped)} setpoints have a band in the export and no "
        "record in limits.yaml; the import writes none of them"
    )
    listed = out[out.index(head) + 1 :][: len(dropped)]
    named = [line.split()[0].rstrip(":") for line in listed]
    assert named == dropped
    assert listed[0] == f"  {dropped[0]}: min_value 0.0, max_value 60.0"
    assert _authored(facility) == before  # named, never written


def test_a_band_table_of_another_length_than_the_devices_is_named_and_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def misalign(document: dict[str, Any]) -> None:
        rows = len(document["IDGAP"]["Setpoint"]["ChannelNames"]) + 1
        document["IDGAP"]["Setpoint"]["Range"] = [[0, 60]] * rows

    ao = _edited(tmp_path, "synthetic", "quokka.sr", misalign)
    facility = mapped_facility(tmp_path, "synthetic")
    capsys.readouterr()

    import_mml([ao], facility)

    lines = [
        line for line in capsys.readouterr().out.splitlines() if "limits table skipped" in line
    ]
    assert len(lines) == 1
    assert ".Setpoint Range states 3 rows for 2 devices; no edge is taken from it" in lines[0]
    assert not any("IDGAP" in address for address in _limits(facility))


def test_a_wired_setpoint_without_a_band_on_both_edges_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def unband(document: dict[str, Any]) -> None:
        document["QF"]["Setpoint"]["Range"] = ["NaN", "NaN"]
        document["SF"]["Setpoint"]["Range"] = [0, "Inf"]
        document["IDGAP"]["Setpoint"]["Range"] = ["NaN", "NaN"]

    ao = _edited(tmp_path, "synthetic", "quokka.sr", unband)
    facility = mapped_facility(tmp_path, "synthetic")
    capsys.readouterr()

    import_mml([ao], facility)

    lines = [line for line in capsys.readouterr().out.splitlines() if "limits not writable" in line]
    wired = _wired(facility)
    quads = sorted(address for address in wired if address.startswith("QK:QF:") and "SP" in address)
    sexts = sorted(address for address in wired if address.startswith("QK:SF:") and "SP" in address)
    assert quads and sexts
    assert lines == sorted(
        [f"limits not writable: {address}: no min_value, no max_value" for address in quads]
        + [f"limits not writable: {address}: min_value 0.0, no max_value" for address in sexts]
    )
    limits = _limits(facility)
    for address in quads:
        assert limits[address] == {"address": address, "writable": False}
    assert "QK:IDGAP:1:CUR:SP" not in limits
    for address in sexts:
        assert limits[address] == {"address": address, "min_value": 0.0, "writable": False}
    banded = sorted(
        address
        for address in wired
        if address in limits and "min_value" in limits[address] and "max_value" in limits[address]
    )
    assert banded
    assert limits[banded[0]]["writable"] is True
    assert not any(banded[0] in line for line in lines)


def test_an_import_beside_a_limits_file_reports_no_unbanded_setpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def unband(document: dict[str, Any]) -> None:
        document["QF"]["Setpoint"]["Range"] = ["NaN", "NaN"]

    ao = _edited(tmp_path, "synthetic", "quokka.sr", unband)
    facility = mapped_facility(tmp_path, "synthetic")
    (facility / "limits.yaml").write_text("records: []\n", encoding="utf-8")
    capsys.readouterr()

    import_mml([ao], facility)

    assert "limits not writable" not in capsys.readouterr().out


def test_the_seed_writes_what_the_rule_answers(synthetic: Path) -> None:
    value_types = {
        channel["id"]: channel.get("value_type", "float")
        for channel in _load(synthetic / LAYER_DIR / "channels.yaml")
    }
    wired = _wired(synthetic)
    answered = [
        record
        for record in _load(synthetic / "limits.yaml")["records"]
        if record["address"] in wired
    ]
    assert answered
    for record in answered:
        stated = {slot: value for slot, value in record.items() if slot != "writable"}
        assert record["writable"] is record_writable(
            stated, "setpoint", value_types[record["address"]]
        )


# --- behaviours.yaml----------------------------------------------------------------


def test_seeds_hold_golden_values_of_unwired_channels_only(imported: _Imported) -> None:
    seeds = _load(imported.facility / "simulation" / "behaviours.yaml")
    assert seeds
    assert list(seeds) == sorted(seeds)
    assert not set(seeds) & imported.wired
    assert set(seeds) <= set(imported.roles)
    for address, seed in seeds.items():
        assert list(seed) == ["start"], address
        assert isinstance(seed["start"], float), address


def test_a_seed_is_the_nominal_the_export_states_for_its_device(synthetic: Path) -> None:
    va = json.loads((FIXTURES / "synthetic" / "quokka.sr.va.json").read_text(encoding="utf-8"))
    values = va["families"]["BSOFT"]["nominals"]["Setpoint"]["values"]
    seeds = _load(synthetic / "simulation" / "behaviours.yaml")
    assert [seeds[f"QK:BSOFT:{n}:CUR:SP"]["start"] for n in (1, 2)] == values


def test_a_nominal_that_is_no_number_is_no_seed(synthetic: Path) -> None:
    va = json.loads((FIXTURES / "synthetic" / "quokka.sr.va.json").read_text(encoding="utf-8"))
    assert va["families"]["IDGAP"]["nominals"]["Setpoint"]["values"] == ["NaN", "NaN"]
    assert not [
        address
        for address in _load(synthetic / "simulation" / "behaviours.yaml")
        if "IDGAP" in address
    ]


def test_a_nominal_in_physics_units_is_no_seed(synthetic: Path) -> None:
    va = json.loads((FIXTURES / "synthetic" / "quokka.sr.va.json").read_text(encoding="utf-8"))
    assert va["families"]["SEPTUM"]["nominals"]["Monitor"]["units"] == "Physics"
    assert not [
        address
        for address in _load(synthetic / "simulation" / "behaviours.yaml")
        if "SEPTUM" in address
    ]


def test_the_import_counts_the_wired_channels_whose_golden_value_it_skips(
    imports: Callable[[str], _Imported],
) -> None:
    synthetic = imports("synthetic")
    lines = [line for line in synthetic.printed.splitlines() if "golden" in line]
    va = json.loads((FIXTURES / "synthetic" / "quokka.sr.va.json").read_text(encoding="utf-8"))
    wired = synthetic.wired
    stated = sum(
        1
        for name in ("QF", "QD", "SF", "SQ", "HC", "VC", "RF", "BPMx", "BPMy", "BEND")
        for nominal in va["families"][name]["nominals"].values()
        for value in (
            nominal["values"] if isinstance(nominal["values"], list) else [nominal["values"]]
        )
        if isinstance(value, (int, float))
    )
    assert wired
    assert lines == [f"golden skipped: {stated} wired channels"]


# --- simulation/measurement/<model>.yaml --------------------------------------------


def test_every_wired_model_has_a_measurement_file(imported: _Imported) -> None:
    wired = sorted(
        model["name"]
        for model in _load(imported.facility / LAYER_DIR / "models.yaml")
        if model.get("wiring")
    )
    assert (
        sorted(
            path.stem for path in (imported.facility / "simulation" / "measurement").glob("*.yaml")
        )
        == wired
    )


def test_a_measurement_file_carries_the_step_and_settle_keys(imported: _Imported) -> None:
    for path in sorted((imported.facility / "simulation" / "measurement").glob("*.yaml")):
        document = _load(path)
        assert {key: document[key] for key in TUNING} == TUNING, path.name
        assert list(document)[:2] == ["kinds", "groups"], path.name
    assert TUNING == {
        "n_step": 5,
        "n_avg_meas": 1,
        "fit_order": 2,
        "sleep_between_step": 0.0,
        "sleep_between_meas": 0.0,
        "corrector_delta": 1.0e-5,
        "quad_delta": 1.0e-3,
        "sextu_delta": 1.0e-2,
        "frequency_delta": 100.0,
    }


@pytest.mark.parametrize(
    ("tree", "model", "stated"),
    [
        pytest.param(
            "synthetic",
            "SR",
            {
                "kinds": ["dispersion", "orm"],
                "groups": {"bpm": "BPMx", "hcor": "HC", "vcor": "VC"},
                "instruments": {"rf": "QK:RF:1:CUR:SP"},
            },
            id="periodic-orbit-response-and-dispersion",
        ),
        pytest.param(
            "nsls2",
            "LTB",
            {"kinds": ["orm"], "groups": {"bpm": "BPM", "hcor": "HCM", "vcor": "VCM"}},
            id="single-pass-orbit-response-at-most",
        ),
    ],
)
def test_a_model_measures_what_its_solve_allows(
    imports: Callable[[str], _Imported], tree: str, model: str, stated: dict[str, Any]
) -> None:
    document = _load(imports(tree).facility / "simulation" / "measurement" / f"{model}.yaml")
    named = {key: document[key] for key in ("kinds", "groups", "instruments") if key in document}
    assert named == stated


def test_every_group_and_instrument_of_a_measurement_file_exists(imported: _Imported) -> None:
    groups = {group["id"] for group in _load(imported.facility / LAYER_DIR / "groups.yaml")}
    channels = set(imported.roles)
    for path in sorted((imported.facility / "simulation" / "measurement").glob("*.yaml")):
        document = _load(path)
        named = {group for value in document["groups"].values() for group in group_families(value)}
        assert named <= groups, path.name
        assert set(document.get("instruments", {}).values()) <= channels, path.name


def test_the_spear3_measurement_reads_the_tune_on_its_wired_readback(spear3: Path) -> None:
    document = _load(spear3 / "simulation" / "measurement" / "StorageRing.yaml")
    assert document["instruments"]["tune"] == "MeasTune"
    assert document["groups"]["quad"] == ["QD", "QF"]
    assert document["groups"]["sext"] == ["SD", "SF"]
    assert document["kinds"] == ["chromaticity_monitor", "crm", "dispersion", "orm", "trm"]


def test_the_seeded_kinds_are_every_kind_the_file_names_the_members_of(
    imported: _Imported,
) -> None:
    from osprey_facility.kinds import builtin_kinds

    periodic = {
        model["name"]: (model.get("settings") or {}).get(model["engine"], {}).get("solve")
        != "single_pass"
        for model in _load(imported.facility / LAYER_DIR / "models.yaml")
    }
    for path in sorted((imported.facility / "simulation" / "measurement").glob("*.yaml")):
        document = _load(path)
        named = set(document["groups"]) | set(document.get("instruments", {}))
        assert document["kinds"] == [
            kind
            for kind, declaration in builtin_kinds().items()
            if set(declaration.members) <= named
            and (periodic[path.stem] or declaration.single_pass)
        ], path.name


def test_the_import_seeds_no_kind_a_deployment_package_registers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An import cannot author a registered kind's sub-block, so it never lists one.

    The SPEAR3 export names every member the fixture kind declares, so a seed
    that offered every registered kind would list it.
    """
    from osprey_facility.kinds import registered
    from tests.facility.fixtures.registry_kind import REGISTRY_KIND, install

    install(monkeypatch)
    declaration = registered()[REGISTRY_KIND]
    imported = _Imported(import_record("spear3", tmp_path / "spear3"))
    document = _load(imported.facility / "simulation" / "measurement" / "StorageRing.yaml")
    named = set(document["groups"]) | set(document.get("instruments", {}))

    assert {m for m, r in declaration.members.items() if r != "optional"} <= named
    assert REGISTRY_KIND not in document["kinds"]


def _measurement_lines(imported: _Imported) -> list[str]:
    return [line for line in imported.printed.splitlines() if line.startswith("measurement ")]


@pytest.mark.parametrize(
    ("tree", "lines"),
    [
        pytest.param(
            "spear3",
            [
                "measurement StorageRing: quad lists QD, QF; also wired: QFC, QDX, QFX, QDY, QFY, "
                "QDZ, QFZ, Q9S",
                "measurement StorageRing: sext lists SD, SF; also wired: SFM, SDM",
            ],
            id="spear3",
        ),
        pytest.param(
            "nsls2",
            [
                "measurement LTB: quad not seeded: the export tags no Tune Corrector; wired: Q",
                "measurement StorageRing: quad lists QH1, QH2, QH3, QL1, QL2, QL3; also wired: "
                "QM1, QM2",
                "measurement StorageRing: sext lists SM2; also wired: SH1, SL2",
            ],
            id="nsls2",
        ),
        # No corrector tagged at all: each role is named with every family wired for it.
        pytest.param(
            "synthetic",
            [
                "measurement SR: quad not seeded: the export tags no Tune Corrector; wired: QF, QD",
                "measurement SR: sext not seeded: the export tags no Chromaticity Corrector; "
                "wired: SF",
            ],
            id="synthetic",
        ),
    ],
)
def test_the_import_names_the_wired_families_a_tagged_role_leaves_out(
    imports: Callable[[str], _Imported], tree: str, lines: list[str]
) -> None:
    assert _measurement_lines(imports(tree)) == lines


# --- simulation/scenarios/readout.yaml ----------------------------------------------

#: Millimetres per metre: the spear3 monitors publish in mm, the deck solves in m.
MM_PER_M = 1000.0


def _readout_errors(facility: Path) -> dict[str, dict[str, dict[str, float]]]:
    document = _load(facility / READOUT_FILE)
    assert list(document) == ["description", "errors"]
    return document["errors"]


def _engine_errors(
    document: dict[str, Any], errors: dict[str, dict[str, dict[str, float]]]
) -> dict[str, float]:
    """The seeded errors as the engine keys them: a reading by address, a monitor by element."""
    device_of = {c["id"]: (c.get("on") or {}).get("device") for c in document["channels"]}
    element_of = {
        device_of.get(record["address"]): record["element"]
        for model in document["models"]
        for record in wired_channels(model.get("wiring") or ())
        if record.get("element")
    }
    keyed = {
        f"{address}/{name}": value
        for address, fields in errors.get("channels", {}).items()
        for name, value in fields.items()
    }
    keyed.update(
        {
            f"{element_of[device]}/{name}": value
            for device, fields in errors.get("devices", {}).items()
            for name, value in fields.items()
        }
    )
    return keyed


def test_the_spear3_offsets_are_in_the_conversion_and_seed_no_scenario(
    imports: Callable[[str], _Imported],
) -> None:
    spear3 = imports("spear3")
    assert spear3.printed
    assert not [line for line in spear3.printed.splitlines() if "readout" in line]
    assert not (spear3.facility / READOUT_FILE).exists()


def test_a_gain_beside_an_offset_the_conversion_holds_is_not_carried(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exports = tmp_path / "exports"
    exports.mkdir()
    for stem in TREES["spear3"]:
        for source in sorted((FIXTURES / "spear3").glob(f"{stem}.*")):
            shutil.copyfile(source, exports / source.name)
    va = exports / "spear3.storagering.va.json"
    document = json.loads(va.read_text(encoding="utf-8"))
    document["families"]["BPMx"]["Monitor"]["readout"]["gain"][0] = 2.0
    va.write_text(json.dumps(document), encoding="utf-8")

    facility = mapped_facility(tmp_path, "spear3")
    import_mml([exports / source.name for source in export_files("spear3")], facility)

    lines = [line for line in capsys.readouterr().out.splitlines() if "readout" in line]
    assert lines == ["import mml: readout not carried: StorageRing: family BPMx (gain)"]
    assert not (facility / READOUT_FILE).exists()


def _served_and_model_readings(
    facility: Path, document: dict[str, Any], model_name: str, faults: dict[str, float]
) -> tuple[dict[str, float], dict[str, float]]:
    """Every monitor reading of a model as served, and as the model position in metres.

    Both builds carry ``faults``; the second drops each monitor's conversion, so
    its readings are the deck's positions. Every monitor address is read, so a
    rolled monitor always arrives with both planes.
    """
    from osprey.facility.views.simulator import simulator_wiring
    from osprey.simulation.engines import pyat as engine

    (model,) = [entry for entry in document["models"] if entry["name"] == model_name]
    wiring = simulator_wiring(FacilityRecords(document), model_name)
    deck = facility / model["deck"]
    monitors = {
        record["address"]
        for record in wired_channels(wiring)
        if "axis" in record["engine"] and "attribute" not in record["engine"]
    }

    def read(records: list[dict[str, Any]]) -> dict[str, float]:
        built = engine.build(model_name, records, deck, model.get("settings"), faults)
        return engine.readout(built, built.get(sorted(monitors)), 0)

    raw = read(wiring)
    position = read(
        [
            {key: value for key, value in record.items() if key != "calibration"}
            if monitors.intersection(record_addresses(record))
            else record
            for record in wiring
        ]
    )
    return raw, position


def test_the_middle_layer_correction_of_a_served_spear3_reading_is_the_model_position(
    mml_built: Callable[[str, str], BuiltModel],
) -> None:
    va = json.loads((FIXTURES / "spear3" / "spear3.storagering.va.json").read_text("utf-8"))
    ao = json.loads((FIXTURES / "spear3" / "spear3.storagering.ao.json").read_text("utf-8"))
    stated = {
        address: (gain, offset)
        for family in ("BPMx", "BPMy")
        for address, gain, offset in zip(
            ao[family]["Monitor"]["ChannelNames"],
            va["families"][family]["Monitor"]["readout"]["gain"],
            va["families"][family]["Monitor"]["readout"]["offset"],
            strict=True,
        )
    }
    assert sum(offset != 0 for _, offset in stated.values()) == 107

    # The run's one spear3 build: its import, widened as named, built.
    built = mml_built("spear3", "spear3.storagering")
    facility, document, wiring = built.facility, built.document, built.wiring
    monitors = {
        record["address"]: record
        for record in wired_channels(wiring)
        if "axis" in record["engine"] and "attribute" not in record["engine"]
    }
    assert set(stated) <= set(monitors)
    assert {monitors[address]["unit"] for address in stated} == {"mm"}

    seeded = _readout_errors(facility) if (facility / READOUT_FILE).exists() else {}
    applied = _engine_errors(document, seeded)
    raw, position = _served_and_model_readings(facility, document, "StorageRing", applied)
    # The Middle Layer corrects a reading as Gain x (Raw - Offset); with whatever
    # readout the import seeded applied, the served reading carries the offset once.
    for address, (gain, offset) in stated.items():
        corrected = gain * (raw[address] - offset)
        assert corrected == pytest.approx(MM_PER_M * position[address], abs=1e-9)


def test_the_middle_layer_correction_of_a_served_synthetic_bpmx_reading_is_the_model_position(
    tmp_path: Path, imports: Callable[[str], _Imported]
) -> None:
    va = json.loads((FIXTURES / "synthetic" / "quokka.sr.va.json").read_text("utf-8"))
    ao = json.loads((FIXTURES / "synthetic" / "quokka.sr.ao.json").read_text("utf-8"))
    readout = va["families"]["BPMx"]["Monitor"]["readout"]
    addresses = ao["BPMx"]["Monitor"]["ChannelNames"]
    stated = {
        address: (gain, offset)
        for address, gain, offset in zip(addresses, readout["gain"], readout["offset"], strict=True)
    }
    rolls = dict(zip(addresses, readout["roll"], strict=True))

    facility = imports("synthetic").copy(tmp_path)
    widen(facility, {OUTSIDE: ("max_value", 2.0)})
    document = build_facility(facility, project_name="demo", extra_checks=FRAMEWORK_CHECKS)

    seeded = _readout_errors(facility)
    device_of = {c["id"]: c["on"]["device"] for c in document["channels"] if c.get("on")}
    # A roll is the monitor's, so it is stated on the monitor's device.
    assert seeded == {
        "devices": {
            device_of[address]: {"roll": pytest.approx(roll)}
            for address, roll in rolls.items()
            if roll != 0
        }
    }
    applied = _engine_errors(document, seeded)
    rolled = {address for address in addresses if rolls[address] != 0}

    raw, position = _served_and_model_readings(facility, document, "SR", applied)
    _, unrolled = _served_and_model_readings(facility, document, "SR", {})
    assert any(MM_PER_M * abs(position[address] - unrolled[address]) > 1e-9 for address in rolled)
    # The roll turns the beam position before the monitor's conversion, so the
    # Middle Layer correction Gain x (Raw - Offset) of a served reading is the
    # rolled model position.
    for address, (gain, offset) in stated.items():
        corrected = gain * (raw[address] - offset)
        assert corrected == pytest.approx(MM_PER_M * position[address], abs=1e-9)


def test_a_readout_the_engine_cannot_carry_is_named_and_not_written(
    imports: Callable[[str], _Imported],
) -> None:
    facility = imports("synthetic").facility
    lines = [line for line in imports("synthetic").printed.splitlines() if "readout" in line]
    # BPMx holds its gain and offset in its conversion: the offset is served
    # there and the gain, which the export gives nothing to check, is named. BPMy holds neither.
    assert lines == [
        "import mml: readout not carried: SR: family BPMx (crunch, gain)",
        "import mml: readout not carried: SR: family BPMy (crunch, gain, roll)",
    ]
    errors = _readout_errors(facility)
    assert list(errors) == ["devices"]
    assert {field for fields in errors["devices"].values() for field in fields} == {"roll"}


def _engines_registered(monkeypatch: pytest.MonkeyPatch, plugins: dict[str, Any]) -> None:
    """Register each module of ``plugins`` as the engine of its name, and nothing else."""
    from importlib import metadata

    from osprey_connectors.simulation.engines import ENGINE_GROUP

    for name, module in plugins.items():
        monkeypatch.setitem(sys.modules, f"_seed_fake_engine_{name}", module)
    found = metadata.EntryPoints(
        [
            metadata.EntryPoint(name=name, value=f"_seed_fake_engine_{name}", group=ENGINE_GROUP)
            for name in plugins
        ]
    )
    monkeypatch.setattr(metadata, "entry_points", lambda **kwargs: found)


def test_a_model_whose_engine_has_no_plugin_stops_the_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    facility = mapped_facility(tmp_path, "synthetic")
    _engines_registered(monkeypatch, {})

    with pytest.raises(ImportStop) as stopped:
        import_mml(export_files("synthetic"), facility)

    assert stopped.value.problem == "reference-missing"
    (line,) = stopped.value.lines
    assert "osprey_connectors.simulation.engines" in line
    assert "pyat" in line


def test_the_readout_roster_calls_the_plugins_error_variables_on_the_raw_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Any, Any]] = []

    def error_variables(wiring: Any, settings: Any = None) -> dict[str, Any]:
        calls.append((wiring, settings))
        return {"s": types.SimpleNamespace(address="BPM:1:X", field="roll")}

    plugin = types.ModuleType("plugin")
    plugin.error_variables = error_variables  # type: ignore[attr-defined]
    _engines_registered(monkeypatch, {"pyat": plugin})
    wiring = [{"reads": [{"address": "BPM:1:X"}], "element": "BPM1"}]
    settings = {"pyat": {"solve": "ring"}}

    roster = seed_module._roster(
        {"name": "SR", "engine": "pyat", "wiring": wiring, "settings": settings}
    )

    assert roster == {("BPM:1:X", "roll")}
    assert calls == [(wiring, settings)]


def test_the_readout_roster_lets_the_plugins_refusal_propagate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def error_variables(*_: Any) -> dict[str, Any]:
        raise ValueError("wiring refused")

    plugin = types.ModuleType("plugin")
    plugin.error_variables = error_variables  # type: ignore[attr-defined]
    _engines_registered(monkeypatch, {"pyat": plugin})

    with pytest.raises(ValueError, match="wiring refused"):
        seed_module._roster({"name": "SR", "engine": "pyat", "wiring": []})


def test_a_plugin_without_error_variables_declares_no_readout_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _engines_registered(monkeypatch, {"pyat": types.ModuleType("plugin")})

    assert (
        seed_module._roster({"name": "SR", "engine": "pyat", "wiring": [{"address": "A"}]}) == set()
    )


# --- classes.yaml -------------------------------------------------------------------


def test_classes_hold_one_row_per_mapping_class_the_vocabulary_lacks(
    tree: str, imported: _Imported
) -> None:
    mapping = read_mapping(FIXTURES / tree / MAPPING_FILE)
    vocabulary = known_classes()
    expected = {
        family.class_: family.branch
        for family in mapping.families.values()
        if family.class_ is not None and family.class_ not in vocabulary
    }
    rows = _load(imported.facility / "vocabulary" / "classes.yaml")
    assert {row["class"]: row["parent"] for row in rows} == expected
    assert [row["class"] for row in rows] == sorted(expected)
    assert all(list(row) == ["class", "parent"] for row in rows)


def test_the_classes_of_the_storage_tree_land(spear3: Path) -> None:
    rows = {row["class"]: row["parent"] for row in _load(spear3 / "vocabulary" / "classes.yaml")}
    assert rows == {
        "BeamlineMonitor": "Instrumentation",
        "BendTrim": "Corrector",
        "CorrectorCurrentReference": "Corrector",
        "InjectionKicker": "Magnet",
        "InjectionSeptum": "Magnet",
        "MachineStatus": "Instrumentation",
        "OrbitInterlock": "Instrumentation",
        "QuadrupoleShunt": "Instrumentation",
        "TuneMonitor": "Instrumentation",
    }


def test_a_declared_branch_is_a_row_ahead_of_the_classes_that_extend_it(tmp_path: Path) -> None:
    facility = mapped_facility(tmp_path, "synthetic")
    path = facility / MAPPING_FILE
    document = load_yaml(path)
    document["branches"] = {
        "Trim": {"parent": "Steering", "description": None},
        "Steering": {"parent": "Corrector", "description": None},
    }
    document["families"]["BDM"]["branch"] = "Trim"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    import_mml(export_files("synthetic"), facility)

    rows = [
        (row["class"], row["parent"]) for row in _load(facility / "vocabulary" / "classes.yaml")
    ]
    assert rows[:2] == [("Steering", "Corrector"), ("Trim", "Steering")]
    assert ("BendTrim", "Trim") in rows[2:]
    assert [name for name, _ in rows[2:]] == sorted(name for name, _ in rows[2:])


# --- identity.yaml ------------------------------------------------------------------


def test_identity_is_seeded_from_the_facility_block_which_then_leaves_the_mapping(
    spear3: Path,
) -> None:
    block = _load(FIXTURES / "spear3" / MAPPING_FILE)["facility"]
    assert _load(spear3 / "identity.yaml") == block
    assert (block["code"], block["name"]) == ("SPEAR3", "SPEAR3")
    mapping = _load(spear3 / MAPPING_FILE)
    assert "facility" not in mapping
    assert mapping == {
        key: value
        for key, value in _load(FIXTURES / "spear3" / MAPPING_FILE).items()
        if key != "facility"
    }
    assert read_mapping(spear3 / MAPPING_FILE).identity is None


def test_removing_the_facility_block_keeps_every_other_line_of_the_mapping(tmp_path: Path) -> None:
    facility = mapped_facility(tmp_path, "spear3")
    path = facility / MAPPING_FILE
    stated = path.read_text(encoding="utf-8")
    assert stated.startswith("facility:\n")
    models = stated.index("models:\n")
    block, rest = stated[:models], stated[models:]
    rest = rest.replace("  StorageRing:\n", "  StorageRing:  # the one model\n", 1)
    assert "# the one model" in rest
    rest += "# Last line.\n"
    path.write_text(f"# Reviewed by hand.\n{block}{rest}", encoding="utf-8")

    import_mml(export_files("spear3"), facility)

    assert (
        _load(facility / "identity.yaml") == _load(FIXTURES / "spear3" / MAPPING_FILE)["facility"]
    )
    assert path.read_text(encoding="utf-8") == f"# Reviewed by hand.\n{rest}"


def test_a_facility_block_in_another_spelling_still_leaves_the_mapping(tmp_path: Path) -> None:
    facility = mapped_facility(tmp_path, "spear3")
    path = facility / MAPPING_FILE
    stated = path.read_text(encoding="utf-8")
    models = stated.index("models:\n")
    path.write_text(f'"facility": {{code: LAB}}\n{stated[models:]}', encoding="utf-8")

    import_mml(export_files("spear3"), facility)

    assert _load(facility / "identity.yaml") == {"code": "LAB"}
    assert _load(path) == yaml.safe_load(stated[models:])


def test_a_mapping_without_a_facility_block_seeds_no_identity(
    imports: Callable[[str], _Imported],
) -> None:
    facility = imports("nsls2").facility
    assert "facility" not in _load(FIXTURES / "nsls2" / MAPPING_FILE)
    assert not (facility / "identity.yaml").exists()
    assert (facility / MAPPING_FILE).read_bytes() == (
        FIXTURES / "nsls2" / MAPPING_FILE
    ).read_bytes()


def test_a_facility_block_beside_an_identity_file_is_reported_and_left(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    facility = mapped_facility(tmp_path, "spear3")
    (facility / "identity.yaml").write_text("code: LAB\n", encoding="utf-8")
    mapping = (facility / MAPPING_FILE).read_bytes()

    import_mml(export_files("spear3"), facility)

    assert "facility: block ignored; identity.yaml exists" in capsys.readouterr().out.splitlines()
    assert (facility / "identity.yaml").read_text(encoding="utf-8") == "code: LAB\n"
    assert (facility / MAPPING_FILE).read_bytes() == mapping


# --- the build ----------------------------------------------------------------------

#: The devices each tree's build stops on while ``classes.yaml`` is not seeded;
#: a skew quadrupole is none, its class being the vocabulary's.
UNKNOWN_CLASS_DEVICES = {"spear3": 58, "nsls2": 2}

#: The nsls2 transport quadrupoles the deck holds at the other sign from the
#: export: the export states their currents positive and inside the band, the
#: deck holds them at a negative strength and their curve has a positive gain.
POLARITY = tuple(f"LTB-MG{{Quad:{number}}}I:Sp1-SP" for number in (1, 3, 4, 6, 9, 11, 14))


def test_a_transport_quadrupole_the_deck_holds_the_other_way_carries_its_polarity(
    imports: Callable[[str], _Imported], mml_built: Callable[[str, str], BuiltModel]
) -> None:
    facility, printed = imports("nsls2").facility, imports("nsls2").printed
    ao = json.loads((FIXTURES / "nsls2" / "nsls2.ltb.ao.json").read_text(encoding="utf-8"))
    va = json.loads((FIXTURES / "nsls2" / "nsls2.ltb.va.json").read_text(encoding="utf-8"))
    addresses = [address.strip() for address in ao["Q"]["Setpoint"]["ChannelNames"]]
    stated = dict(
        zip(addresses, va["families"]["Q"]["nominals"]["Setpoint"]["values"], strict=True)
    )
    low, high = ao["Q"]["Setpoint"]["Range"]
    records = {
        record["address"]: record
        for model in _load(facility / LAYER_DIR / "models.yaml")
        for record in wired_channels(model.get("wiring", []))
    }
    assert [line for line in printed.splitlines() if "polarity" in line] == [
        f"import mml: polarity: LTB: family Q device {addresses.index(address) + 1}; "
        "the deck holds the other sign"
        for address in POLARITY
    ]
    for address in addresses:
        record = records[address]
        if address in POLARITY:
            assert [piece["weight"] for piece in record["slices"]] == [-1.0], address
            assert "element" not in record, address
        else:
            assert "slices" not in record, address
        assert record["calibration"]["curve"]["linear"]["gain"] > 0, address
        assert low <= stated[address] <= high, address

    # The run's one nsls2 build is this import built: nsls2 widens no band.
    assert not WIDENED["nsls2"]
    document = mml_built("nsls2", "nsls2.ltb").document
    defaults = {
        record["address"]: record["default"]
        for model in document["models"]
        for record in wired_channels(model.get("wiring", []))
    }
    for address in POLARITY:
        assert defaults[address] == pytest.approx(stated[address], rel=1e-9), address


def _files(facility: Path) -> dict[str, bytes]:
    return {
        path.relative_to(facility).as_posix(): path.read_bytes()
        for path in sorted(facility.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("name", BUILT)
def test_the_build_exits_clean_once_classes_are_seeded_and_each_named_band_is_widened(
    name: str, tmp_path: Path, mml_built: Callable[[str, str], BuiltModel]
) -> None:
    facility = mapped_facility(tmp_path, name)
    exports = read_exports(export_files(name))
    write_records(exports, read_mapping(facility / MAPPING_FILE), facility)

    report = run_stages(
        facility, project_name="demo", later=LATER_STAGES, extra_checks=FRAMEWORK_CHECKS
    )

    assert Counter(error.kind for error in report.errors) == {
        "class-unknown": UNKNOWN_CLASS_DEVICES[name]
    }

    import_mml(export_files(name), facility)

    seeded = run_stages(
        facility, project_name="demo", later=LATER_STAGES, extra_checks=FRAMEWORK_CHECKS
    )
    assert sorted((error.kind, error.record_kind, error.record_id) for error in seeded.errors) == [
        ("behaviour-invalid", "channel", address) for address in sorted(WIDENED[name])
    ]
    for error in seeded.errors:
        assert "limits.yaml" in error.sources, error.record_id
        assert "widen the limits record" in error.remedy, error.record_id
    if WIDENED[name]:
        with pytest.raises(FacilityBuildError):
            build_facility(facility, project_name="demo", extra_checks=FRAMEWORK_CHECKS)

    widen(facility, WIDENED[name])

    # The widened tree is, byte for byte, the run's one build of the tree, which
    # ``build_facility`` built without a stop: the build reads nothing but the tree.
    assert _files(facility) == _files(mml_built(name, TREES[name][0]).facility)
