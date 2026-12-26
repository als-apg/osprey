"""The pyaml import, held to pyAML on both ends.

A configuration is imported, the facility built, its pyAML view written, and
both the configuration and the view loaded in pyAML: the elements, their
types, their channels and their conversions agree. A gap fixture is the
mappable ring with one change, and the report names the change under its gap.

The public example configurations run when ``OSPREY_PYAML_EXAMPLES`` names a
directory holding pyAML's ``examples/use_cases/config``; each gap a
configuration is known to hit is an expected failure, strict, so a gap closed
by a later change turns the test red until the table below loses it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osprey_connectors.simulation.engines import wired_channels
from osprey_facility.errors import ImportStop
from osprey_facility.layers.pyaml import mapping
from osprey_facility.layers.pyaml.importer import import_pyaml
from osprey_facility.layers.pyaml.mapping import Unexpressed, map_configuration, parse_reference
from osprey_facility.layers.pyaml.reading import read_configuration
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._pyaml_configs import changed, device, ring, write_configuration

pytest.importorskip("pyaml")

#: The hardware values each magnet's conversion is sampled at, as fractions
#: of a span that stays inside every curve of the ring.
_CFM_TYPE = "pyaml.magnet.cfm_magnet"
_LINEAR_CFM_TYPE = "pyaml.magnet.linear_cfm_model"
#: The supply current a matrix model is compared up to, inside every example curve.
_MATRIX_SPAN = 0.2
_SAMPLES = (0.1, 0.45, 0.9)
_SPAN = 140.0


# -- helpers ------------------------------------------------------------------


def _plan(configuration: Path) -> Any:
    """The plan an import of ``configuration`` writes, and the deck it wires."""
    read = read_configuration(configuration)
    return map_configuration(read), read.deck


def _import(configuration: Path, root: Path, *, allow_partial: bool = False) -> Path:
    facility = root / "facility"
    facility.mkdir(parents=True, exist_ok=True)
    import_pyaml(configuration, facility, echo=lambda _: None, allow_partial=allow_partial)
    return facility


def _view(facility: Path) -> Path:
    from osprey.facility.views import ViewInputs
    from osprey.facility.views.pyaml import write_pyaml_view
    from osprey_facility.build import build_facility
    from osprey_facility.records import FacilityRecords
    from osprey_facility.simulated_models import resolve_simulated

    document = build_facility(facility, project_name="demo", extra_checks=FRAMEWORK_CHECKS)
    records = FacilityRecords(document)
    inputs = ViewInputs(
        records=records,
        rendered_config={},
        facility_dir=facility,
        simulated=resolve_simulated({}, records),
    )
    out = facility.parent / "view"
    write_pyaml_view(out, inputs)
    (configuration,) = out.glob("*/configuration.yaml")
    return configuration


def _document(path: Path) -> dict[str, Any]:
    from pyaml.configuration.fileloader import ROOT, load

    previous = ROOT.get()
    ROOT.set(path.parent)
    try:
        return load(path.name)
    finally:
        ROOT.set(previous)


def _model(path: Path, section: dict[str, Any], energy: float) -> Any:
    """A magnet's model as pyAML builds it, at the configuration's rigidity.

    Built alone, so no control system the configuration names is needed.
    """
    from pyaml.configuration.factory import PyAMLFactory
    from pyaml.configuration.fileloader import ROOT

    previous = ROOT.get()
    ROOT.set(path.parent)
    try:
        model = PyAMLFactory().build(dict(section["model"]))
    finally:
        ROOT.set(previous)
    model.set_magnet_rigidity(energy / 299792458.0)
    return model


def _type(section: dict[str, Any]) -> str:
    stated = section.get("type") or section.get("class") or ""
    return stated.rsplit(".", 1)[0] if section.get("class") else stated


def _channels(
    section: dict[str, Any], catalog: dict[str, Any]
) -> dict[str, tuple[str, str | None] | None]:
    """Each channel key of a device section, as ``(address, readback)`` through the catalog."""

    def address(key: str | None) -> str | None:
        return catalog[key].address if key in catalog else key

    out: dict[str, tuple[str, str | None] | None] = {}
    model = dict(section.get("model") or {})
    # An identity model's strength channel is the channel its magnet is driven by.
    if "physics" in model:
        model["powerconverter"] = model.pop("physics")
    for key, value in (*section.items(), *model.items()):
        if key in ("powerconverter", "x_pos", "y_pos", "masterclock", "tune_h", "tune_v"):
            reference = parse_reference(value)
            out[key] = (
                None
                if reference is None
                else (str(address(reference.address)), address(reference.readback))
            )
    return out


def _spans(plan: Any) -> dict[str, tuple[float, float]]:
    """Each magnet whose calibration is a table, and the table's hardware range.

    pyAML clamps a curve at its ends and the view extends it, so a conversion
    is compared inside the curve only.
    """
    spans = {}
    for record in plan.wiring:
        table = (record.get("calibration") or {}).get("curve", {}).get("table")
        if table is not None:
            owner = plan.channels[record["address"]]["on"]["device"]
            spans[owner] = (min(table["grid"]), max(table["grid"]))
    return spans


def assert_round_trip(source: Path, view: Path, names: set[str] | dict[str, str]) -> None:
    """The view holds each of ``names`` as the source does: type, channels, conversion.

    ``names`` maps a source element to the view's name of it; a set names
    elements the view keeps the names of.
    """
    if not isinstance(names, dict):
        names = {name: name for name in names}
    from osprey_facility.layers.pyaml.reading import read_configuration

    read = read_configuration(source)
    spans = _spans(_plan(source)[0])
    source_document, view_document = _document(source), _document(view)
    stated = {d["name"]: d for d in read.devices}
    shown = {d["name"]: d for d in view_document["devices"]}
    # A strength of a combined-function magnet is held by its magnet's section.
    strengths = {
        str(pair[1])
        for section in stated.values()
        if _type(section) == _CFM_TYPE
        for pair in section["mapping"]
    }
    names = {name: held for name, held in names.items() if name not in strengths}
    combined = {name: held for name, held in names.items() if _type(stated[name]) == _CFM_TYPE}
    names = {name: held for name, held in names.items() if name not in combined}
    for name, held in sorted(combined.items()):
        assert held in shown, f"the view lacks {held}"
        assert_combined(stated[name], shown[held], read.catalog)
        if _type(stated[name]["model"]) == _LINEAR_CFM_TYPE:
            assert_matrix_model(
                _model(source, stated[name], float(source_document["energy"])),
                _model(view, shown[held], float(view_document["energy"])),
                stated[name],
                shown[held],
                read.catalog,
            )
    missing = set(names.values()) - set(shown)
    assert not missing, f"the view lacks {sorted(missing)}"
    for name, held in sorted(names.items()):
        assert _type(shown[held]) == _type(stated[name]), name
        assert _channels(shown[held], {}) == _channels(stated[name], read.catalog), name

    magnets = [name for name in names if _type(stated[name]).startswith("pyaml.magnet.")]
    for name in sorted(magnets):
        theirs = _model(source, stated[name], float(source_document["energy"]))
        ours = _model(view, shown[names[name]], float(view_document["energy"]))
        assert ours.get_hardware_units() == theirs.get_hardware_units(), name
        low, high = spans.get(name, (0.0, _SPAN))
        for fraction in _SAMPLES:
            hardware = np.array([low + fraction * (high - low)])
            strength = theirs.compute_strengths(hardware)
            np.testing.assert_allclose(
                ours.compute_strengths(hardware), strength, rtol=1e-9, atol=1e-15, err_msg=name
            )
            np.testing.assert_allclose(
                ours.compute_hardware_values(strength), hardware, rtol=1e-9, err_msg=name
            )


def assert_combined(stated: dict[str, Any], shown: dict[str, Any], catalog: dict[str, Any]) -> None:
    """The view's combined-function magnet names each strength and its channel as the source does."""
    name = stated["name"]
    assert _type(shown) == _CFM_TYPE, name
    assert _type(shown["model"]) == _type(stated["model"]), name

    if _type(stated["model"]) == _LINEAR_CFM_TYPE:
        assert sorted(map(list, shown["mapping"])) == sorted(map(list, stated["mapping"])), name
        assert sorted(_supplies(shown, {})) == sorted(_supplies(stated, catalog)), name
        return

    def channels(section: dict[str, Any]) -> dict[str, tuple[str, Any, Any]]:
        model = section["model"]
        channel = dict(zip(model["multipoles"], model["physics"], strict=True))
        unit = dict(zip(model["multipoles"], model["units"], strict=True))
        found = {}
        for multipole, strength in section["mapping"]:
            reference = parse_reference(channel[multipole])
            assert reference is not None, name
            entry = catalog.get(reference.address)
            address = entry.address if entry is not None else reference.address
            found[str(strength)] = (multipole, address, reference.readback, unit[multipole])
        return found

    assert channels(shown) == channels(stated), name


def _supplies(section: dict[str, Any], catalog: dict[str, Any]) -> list[str]:
    """The address of each power converter of a matrix model, in the model's order."""
    found = []
    for stated in section["model"]["powerconverters"]:
        reference = parse_reference(stated)
        assert reference is not None, section["name"]
        entry = catalog.get(reference.address)
        found.append(entry.address if entry is not None else reference.address)
    return found


def assert_matrix_model(
    theirs: Any, ours: Any, stated: dict[str, Any], shown: dict[str, Any], catalog: dict[str, Any]
) -> None:
    """The view's matrix model converts as the source's does, supply by supply.

    The view lists the supplies and the strengths in its own order and folds
    each pseudo factor into its matrix row, so the two are compared by address
    and by multipole, at supply currents inside every curve.
    """
    name = stated["name"]
    source_supplies, view_supplies = _supplies(stated, catalog), _supplies(shown, {})
    column = [view_supplies.index(address) for address in source_supplies]
    row = [shown["model"]["multipoles"].index(m) for m in stated["model"]["multipoles"]]
    pattern = np.array([1.0, -0.6, 0.4, 0.8, -0.3, 0.5, -0.9, 0.2])
    for fraction in _SAMPLES:
        currents = _MATRIX_SPAN * (fraction - 0.5) * np.resize(pattern, len(source_supplies))
        placed = np.zeros(len(view_supplies))
        placed[column] = currents
        strengths = theirs.compute_strengths(currents)
        found = ours.compute_strengths(placed)
        np.testing.assert_allclose(found[row], strengths, rtol=1e-9, atol=1e-15, err_msg=name)
        np.testing.assert_allclose(
            ours.compute_hardware_values(found)[column],
            theirs.compute_hardware_values(strengths),
            rtol=1e-9,
            atol=1e-12,
            err_msg=name,
        )


def assert_arrays(source: Path, view: Path, names: dict[str, str]) -> None:
    """The view holds each array the report does not name, members in the source's order.

    ``names`` maps a source element to the view's name of it.
    """
    read = read_configuration(source)
    plan, _ = _plan(source)
    reported = {item.element for item in plan.report.unexpressed}
    shown = {str(a["name"]): list(a["elements"]) for a in _document(view)["arrays"]}
    kept = [array for array in plan.groups if array not in reported]
    for array in kept:
        assert array in shown, f"the view lacks array {array}"
        members = [names[member] for member in read.arrays[array] if member in names]
        assert shown[array] == members, array
    assert set(shown) <= set(plan.groups), "the view holds an array the source does not"


# -- the mappable ring ---------------------------------------------------------


def test_the_mappable_ring_round_trips_through_the_view(tmp_path: Path) -> None:
    source = write_configuration(tmp_path / "source", ring())
    plan, _ = _plan(source)
    assert plan.report.unexpressed == []

    view = _view(_import(source, tmp_path))

    names = {d["name"] for d in ring()["devices"] if not d["type"].startswith("pyaml.tuning_tools")}
    assert_round_trip(source, view, names)
    assert_arrays(source, view, {name: name for name in names})
    assert {a["name"] for a in _document(view)["arrays"]} == {a["name"] for a in ring()["arrays"]}
    tools = {d["name"] for d in _document(view)["devices"] if "tuning_tools" in _type(d)}
    assert tools >= {d["name"] for d in ring()["devices"] if "tuning_tools" in d["type"]}


def _whole_facility_ring() -> dict[str, Any]:
    """The ring with what no group role names: an octupole, an array of its own, a shared supply."""
    configuration = _with_array("Spare", ["QF1", "OC1", "SD2", "BPM2B"])
    configuration["arrays"][-1]["type"] = "pyaml.arrays.element"
    configuration["devices"].insert(
        0,
        {
            "type": "pyaml.magnet.octupole",
            "name": "OC1",
            "lattice_names": "OC1",
            "model": {
                "type": "pyaml.magnet.linear_model",
                "unit": "1/m3",
                "hardware_unit": "A",
                "powerconverter": "PS:OC1:SP[A]",
                "calibration_factor": 0.4,
            },
        },
    )
    for name, factor in (("QD2", -0.012), ("QD3", -0.018)):
        model = device(configuration, name)["model"]
        model["powerconverter"] = "PS:QD1:SP[A]"
        model["calibration_factor"] = factor
    return configuration


def test_what_no_group_role_names_round_trips_through_the_view(tmp_path: Path) -> None:
    source = write_configuration(tmp_path / "source", _whole_facility_ring())
    plan, _ = _plan(source)
    assert plan.report.unexpressed == []

    view = _view(_import(source, tmp_path))

    devices = _whole_facility_ring()["devices"]
    names = {d["name"] for d in devices if not d["type"].startswith("pyaml.tuning_tools")}
    assert_round_trip(source, view, names)
    assert_arrays(source, view, {name: name for name in names})
    shown = {a["name"]: a for a in _document(view)["arrays"]}
    assert shown["Spare"]["elements"] == ["QF1", "OC1", "SD2", "BPM2B"]


def test_a_shared_setpoint_is_one_wiring_record_over_its_magnets(tmp_path: Path) -> None:
    from osprey_connectors import yaml_loader

    source = write_configuration(tmp_path / "source", _whole_facility_ring())
    facility = _import(source, tmp_path)

    (models,) = facility.rglob("models.yaml")
    (model,) = yaml_loader.safe_load(models.read_text())
    (record,) = [w for w in wired_channels(model["wiring"]) if w["address"] == "PS:QD1:SP"]
    assert record["slices"] == [
        {"element": "QD1", "device": "QD1"},
        {"element": "QD2", "device": "QD2"},
        {"element": "QD3", "device": "QD3", "factor": pytest.approx(1.5)},
    ]


def test_the_report_names_what_was_mapped_and_left_empty(tmp_path: Path) -> None:
    plan, _ = _plan(write_configuration(tmp_path, ring()))

    lines = plan.report.lines()

    assert "  quad magnets: 8" in lines
    assert "  BPMs: 8" in lines
    assert any(line.startswith("  step limits:") for line in lines)
    assert any(line.startswith("  places:") for line in lines)
    assert any(line.startswith("  device classes:") for line in lines)
    assert lines[-1] == "could not express: 0"


def test_the_measurement_file_carries_each_tools_own_steps(tmp_path: Path) -> None:
    from osprey_connectors import yaml_loader

    facility = _import(write_configuration(tmp_path / "source", ring()), tmp_path)

    seeded = yaml_loader.safe_load((facility / "simulation/measurement/sr.yaml").read_text())
    assert seeded["kinds"] == ["orm", "trm", "crm", "chromaticity_monitor"]
    assert seeded["groups"] == {
        "bpm": "BPM",
        "hcor": "HCorr",
        "vcor": "VCorr",
        "quad": "QForTune",
        "sext": "SForChroma",
    }
    assert seeded["instruments"] == {"rf": "RF:FREQ", "tune": "TUNE:X"}
    assert (seeded["corrector_delta"], seeded["n_step"]) == (2.0e-6, 7)


#: The strengths of the combined-function magnet :func:`_with_matrix` adds, its
#: supplies, the matrix from supply currents to pseudo currents (one row per
#: strength) and each strength's pseudo factor.
_MATRIX_STRENGTHS = {"B0": "HC1-H", "A0": "HC1-V", "A1": "HC1-SQ"}
_MATRIX_SUPPLIES = ["HC1:PS1", "HC1:PS2", "HC1:PS3", "HC1:PS4"]
_MATRIX = [[0.5, 0.5, 0.5, 0.5], [0.4, -0.4, 0.4, -0.4], [1.0, -1.0, -1.0, 1.0]]
_PSEUDO = [1.0, -1.0, 2.0]


def _odd_curve(slope: float) -> dict[str, Any]:
    """A strictly rising excitation curve through zero that saturates a little."""
    points = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    return {
        "type": "pyaml.magnet.inline_curve",
        "mat": [[x, slope * (x - 0.02 * x**3)] for x in points],
    }


def _with_matrix(**model: Any) -> dict[str, Any]:
    """The ring with ``HC1`` a combined-function magnet whose three strengths share four supplies."""
    configuration = ring()
    configuration["devices"] = [d for d in configuration["devices"] if d.get("name") != "HC1"]
    configuration["devices"].insert(
        0,
        {
            "type": "pyaml.magnet.cfm_magnet",
            "name": "HC1",
            "mapping": [[multipole, name] for multipole, name in _MATRIX_STRENGTHS.items()],
            "model": {
                "type": "pyaml.magnet.linear_cfm_model",
                "multipoles": list(_MATRIX_STRENGTHS),
                "units": ["rad", "rad", "1/m"],
                "hardware_units": ["A", "A", "A", "A"],
                "pseudo_factors": list(_PSEUDO),
                "curves": [_odd_curve(1.0e-3), _odd_curve(1.2e-3), _odd_curve(4.0e-2)],
                "matrix": {"type": "pyaml.magnet.inline_matrix", "mat": _MATRIX},
                "powerconverters": list(_MATRIX_SUPPLIES),
                **model,
            },
        },
    )
    members = {
        "HCorr": ["HC1-H", "HC2", "HC3", "HC4"],
        "VCorr": ["HC1-V", "VC1", "VC2", "VC3", "VC4"],
    }
    for array in configuration["arrays"]:
        if array["name"] in members:
            array["elements"] = members[array["name"]]
    return configuration


# -- skew and combined-function magnets -------------------------------------------


def test_a_skew_magnet_round_trips_through_the_view(tmp_path: Path) -> None:
    configuration = ring()
    configuration["devices"].append(
        {
            "type": "pyaml.magnet.skewquad",
            "name": "SQ1",
            "lattice_names": "list(OC1)",
            "model": {
                "type": "pyaml.magnet.linear_model",
                "unit": "1/m",
                "hardware_unit": "A",
                "powerconverter": "SQ1[A]",
                "calibration_factor": 0.004,
            },
        }
    )
    source = write_configuration(tmp_path / "source", configuration)
    assert _plan(source)[0].report.unexpressed == []

    view = _view(_import(source, tmp_path))

    assert_round_trip(source, view, {"SQ1"})
    shown = {d["name"]: d for d in _document(view)["devices"]}
    assert _type(shown["SQ1"]) == "pyaml.magnet.skewquad"


def test_a_combined_function_magnet_round_trips_through_the_view(tmp_path: Path) -> None:
    source = write_configuration(tmp_path / "source", _with_combined())
    plan, _ = _plan(source)
    assert plan.report.unexpressed == []

    view = _view(_import(source, tmp_path))

    names = {d["name"] for d in _with_combined()["devices"] if "tuning_tools" not in d["type"]}
    assert_round_trip(source, view, names)
    assert_arrays(source, view, {name: name for name in (*names, *_STRENGTHS.values())})
    shown = {d["name"]: d for d in _document(view)["devices"]}
    assert not set(_STRENGTHS.values()) & set(shown), "a strength is no section of its own"
    arrays = {a["name"]: a["elements"] for a in _document(view)["arrays"]}
    assert arrays["HCorr"][0] == "HC1-H"
    assert arrays["VCorr"][0] == "HC1-V"


def test_a_combined_function_magnet_is_its_strength_devices_part_of_it(tmp_path: Path) -> None:
    from osprey_connectors import yaml_loader

    source = write_configuration(tmp_path / "source", _with_combined())
    facility = _import(source, tmp_path)

    (relations,) = facility.rglob("relations.yaml")
    claims = yaml_loader.safe_load(relations.read_text())
    assert {(c["subject"]["device"], c["type"], c["object"]["device"]) for c in claims} == {
        (strength, "part_of", "HC1") for strength in _STRENGTHS.values()
    }
    (devices,) = facility.rglob("devices.yaml")
    classes = {d["id"]: d["class"] for d in yaml_loader.safe_load(devices.read_text())}
    assert classes["HC1"] == "CombinedFunctionMagnet"
    assert [classes[name] for name in _STRENGTHS.values()] == [
        "HCorrector",
        "VCorrector",
        "SkewQuadrupole",
        "Sextupole",
    ]
    (models,) = facility.rglob("models.yaml")
    (model,) = yaml_loader.safe_load(models.read_text())
    served = [w for w in wired_channels(model["wiring"]) if w.get("element") == "HC1"]
    written = [w for w in served if w["direction"] == "write"]
    # each strength is its own setpoint: none is a sum of another device's channels
    assert sorted(w["address"] for w in written) == ["HC1:H", "HC1:S", "HC1:SQ", "HC1:V"]
    assert not any(w.get("mixed") or w.get("held") for w in written)


def test_a_reimport_without_the_magnet_drops_its_relations(tmp_path: Path) -> None:
    facility = _import(write_configuration(tmp_path / "source", _with_combined()), tmp_path)
    assert list(facility.rglob("relations.yaml"))

    import_pyaml(write_configuration(tmp_path / "again", ring()), facility, echo=lambda _: None)

    assert list(facility.rglob("relations.yaml")) == []


def test_pyaml_steps_each_strength_of_the_views_combined_function_magnet(tmp_path: Path) -> None:
    from pyaml.accelerator import Accelerator

    source = write_configuration(tmp_path / "source", _with_combined())
    view = _view(_import(source, tmp_path))

    design = Accelerator.load(str(view)).design
    element = next(e for e in design.get_lattice() if e.FamName == "HC1")
    length = float(element.Length)
    sextupole = design.magnet.get("HC1-S")
    skew = design.magnet.get("HC1-SQ")
    sextupole.strength.set(0.3)
    skew.strength.set(-0.02)
    assert element.PolynomB[2] * length == pytest.approx(0.3, rel=1e-9)
    assert element.PolynomA[1] * length == pytest.approx(-0.02, rel=1e-9)

    bpm = design.diagnostic.bpm.get("BPM1A")
    before = np.array(bpm.position.get())
    kick = design.magnet.get("HC1-H")
    kick.strength.set(kick.strength.get() + 1.0e-5)
    moved = np.array(bpm.position.get()) - before
    assert abs(moved[0]) > 1.0e-8
    # the sextupole term set above stays as the kick is stepped
    assert element.PolynomB[2] * length == pytest.approx(0.3, rel=1e-9)


def test_a_strength_channel_that_is_not_the_strength_keeps_its_own_magnet(tmp_path: Path) -> None:
    """pyAML's combined-function model on one channel per strength is the identity one."""
    from osprey_connectors import yaml_loader

    facility = _import(write_configuration(tmp_path / "source", _with_combined()), tmp_path)
    (models,) = facility.rglob("models.yaml")
    held = yaml_loader.safe_load(models.read_text())
    (record,) = [
        w for w in held[0]["wiring"] if [i["address"] for i in w.get("inputs", [])] == ["HC1:SQ"]
    ]
    record["calibration"]["curve"]["linear"]["gain"] *= 0.5
    models.write_text(yaml_loader.safe_dump(held, sort_keys=False))

    shown = {d["name"]: d for d in _document(_view(facility))["devices"]}

    assert "HC1" not in shown
    assert {name: _type(shown[name]) for name in _STRENGTHS.values()} == {
        "HC1-H": "pyaml.magnet.hcorrector",
        "HC1-V": "pyaml.magnet.vcorrector",
        "HC1-SQ": "pyaml.magnet.skewquad",
        "HC1-S": "pyaml.magnet.sextupole",
    }
    assert {shown[name]["lattice_names"] for name in _STRENGTHS.values()} == {"list(HC1)"}


def test_a_contested_part_of_stops_the_view(tmp_path: Path) -> None:
    from osprey_connectors import yaml_loader
    from osprey_facility.errors import FacilityBuildError

    configuration = _with_combined()
    second = {
        "type": "pyaml.magnet.cfm_magnet",
        "name": "VC1",
        "mapping": [["B0", "VC1-H"], ["A0", "VC1-V"]],
        "model": {
            "type": "pyaml.magnet.identity_cfm_model",
            "multipoles": ["B0", "A0"],
            "units": ["rad", "rad"],
            "physics": ["VC1:H", "VC1:V"],
        },
    }
    configuration["devices"] = [d for d in configuration["devices"] if d.get("name") != "VC1"]
    configuration["devices"].insert(1, second)
    for array in configuration["arrays"]:
        if array["name"] == "VCorr":
            array["elements"] = ["HC1-V", "VC1-V", "VC2", "VC3", "VC4"]
    facility = _import(write_configuration(tmp_path / "source", configuration), tmp_path)
    (relations,) = facility.rglob("relations.yaml")
    claims = yaml_loader.safe_load(relations.read_text())
    claims.append(
        {
            "id": "HC1-S-part-of-VC1",
            "type": "part_of",
            "subject": {"device": "HC1-S"},
            "object": {"device": "VC1"},
        }
    )
    relations.write_text(yaml_loader.safe_dump(claims, sort_keys=False))

    with pytest.raises(FacilityBuildError) as stop:
        _view(facility)

    assert stop.value.kind == "view-unsupported"
    assert "HC1-S" in str(stop.value.detail)
    assert "contested" in str(stop.value.detail)


# -- a combined-function magnet whose strengths share its supplies ---------------------


def test_a_matrix_magnet_round_trips_through_the_view(tmp_path: Path) -> None:
    source = write_configuration(tmp_path / "source", _with_matrix())
    plan, _ = _plan(source)
    assert plan.report.unexpressed == []

    view = _view(_import(source, tmp_path))

    names = {d["name"] for d in _with_matrix()["devices"] if "tuning_tools" not in d["type"]}
    # the conversion is compared supply by supply, pseudo factors included
    assert_round_trip(source, view, names)
    assert_arrays(source, view, {name: name for name in (*names, *_MATRIX_STRENGTHS.values())})
    shown = {d["name"]: d for d in _document(view)["devices"]}
    assert _type(shown["HC1"]["model"]) == _LINEAR_CFM_TYPE
    assert "pseudo_factors" not in shown["HC1"]["model"], "the factors are folded into the rows"
    assert not set(_MATRIX_STRENGTHS.values()) & set(shown), "a strength is no section of its own"


def test_a_matrix_row_of_one_supply_at_weight_1_stays_a_strength_of_the_magnet(
    tmp_path: Path,
) -> None:
    """Such a row is a record of one input, the supply its setpoint; the view keeps the magnet."""
    from osprey_connectors import yaml_loader

    rows = [[1.0, 0.0, 0.0, 0.0], *_MATRIX[1:]]
    configuration = _with_matrix(matrix={"type": "pyaml.magnet.inline_matrix", "mat": rows})
    source = write_configuration(tmp_path / "source", configuration)
    facility = _import(source, tmp_path)
    (models,) = facility.rglob("models.yaml")
    (record,) = [
        w
        for w in yaml_loader.safe_load(models.read_text())[0]["wiring"]
        if w.get("on") == {"device": "HC1-H"}
    ]
    assert record["inputs"] == [{"address": "HC1:PS1"}]

    view = _view(facility)

    names = {d["name"] for d in configuration["devices"] if "tuning_tools" not in d["type"]}
    assert_round_trip(source, view, names)
    shown = {d["name"]: d for d in _document(view)["devices"]}
    assert shown["HC1"]["mapping"] == [[m, name] for m, name in _MATRIX_STRENGTHS.items()]
    assert "HC1-H" not in shown, "the strength is no magnet of its own on the supply"


def test_a_matrix_strength_past_its_table_converts_as_the_simulator_does(tmp_path: Path) -> None:
    """Supplies inside their limits bands sum past the table; pyAML clamps at a curve's end."""
    from osprey_connectors import yaml_loader
    from tests.facility._pyaml_configs import ENERGY

    facility = _import(write_configuration(tmp_path / "source", _with_matrix()), tmp_path)
    limits = facility / "limits.yaml"
    held = yaml_loader.safe_load(limits.read_text()) if limits.is_file() else {}
    held = held or {}
    held["records"] = [r for r in held.get("records") or [] if r["address"] not in _MATRIX_SUPPLIES]
    held["records"] += [
        {"address": supply, "min_value": -4.0, "max_value": 4.0} for supply in _MATRIX_SUPPLIES
    ]
    limits.write_text(yaml_loader.safe_dump(held, sort_keys=False))
    (models,) = facility.rglob("models.yaml")
    (record,) = [
        w
        for w in yaml_loader.safe_load(models.read_text())[0]["wiring"]
        if w.get("on") == {"device": "HC1-H"}
    ]
    table = record["calibration"]["curve"]["table"]
    weights = {e["address"]: e.get("weight", 1.0) for e in record["inputs"]}

    view = _view(facility)
    (shown,) = [d for d in _document(view)["devices"] if d["name"] == "HC1"]
    model = _model(view, shown, ENERGY)

    supplies = _supplies(shown, {})
    currents = np.full(len(supplies), 3.5)
    total = sum(weights[address] * 3.5 for address in supplies)
    grid, values = table["grid"], table["values"]
    assert total > grid[-1] + (grid[-1] - grid[-2]), "the sum is past one knot span of the table"
    slope = (values[-1] - values[-2]) / (grid[-1] - grid[-2])
    simulated = values[-1] + slope * (total - grid[-1])
    row = shown["model"]["multipoles"].index("B0")
    assert model.compute_strengths(currents)[row] == pytest.approx(simulated, rel=1e-9)


def test_a_matrix_magnet_is_supplies_on_the_magnet_and_one_record_per_strength(
    tmp_path: Path,
) -> None:
    from osprey_connectors import yaml_loader

    facility = _import(write_configuration(tmp_path / "source", _with_matrix()), tmp_path)

    (relations,) = facility.rglob("relations.yaml")
    claims = yaml_loader.safe_load(relations.read_text())
    assert {(c["subject"]["device"], c["type"], c["object"]["device"]) for c in claims} == {
        (strength, "part_of", "HC1") for strength in _MATRIX_STRENGTHS.values()
    }
    (devices,) = facility.rglob("devices.yaml")
    classes = {d["id"]: d["class"] for d in yaml_loader.safe_load(devices.read_text())}
    assert classes["HC1"] == "CombinedFunctionMagnet"
    assert [classes[name] for name in _MATRIX_STRENGTHS.values()] == [
        "HCorrector",
        "VCorrector",
        "SkewQuadrupole",
    ]
    (channels,) = facility.rglob("channels.yaml")
    owner = {c["id"]: c["on"]["device"] for c in yaml_loader.safe_load(channels.read_text())}
    assert {owner[supply] for supply in _MATRIX_SUPPLIES} == {"HC1"}, "a supply is the magnet's"
    (models,) = facility.rglob("models.yaml")
    (model,) = yaml_loader.safe_load(models.read_text())
    records = {w["on"]["device"]: w for w in model["wiring"] if "device" in (w.get("on") or {})}
    # each strength sums the supplies, its matrix row over its pseudo factor
    for (multipole, strength), row, factor in zip(
        _MATRIX_STRENGTHS.items(), _MATRIX, _PSEUDO, strict=True
    ):
        record = records[strength]
        assert record["element"] == "HC1", multipole
        assert [i["address"] for i in record["inputs"]] == _MATRIX_SUPPLIES, multipole
        # the supplies are shared, so the strength states that it has no setpoint of its own
        assert "setpoint" in record and record["setpoint"] is None, multipole
        weights = [i.get("weight", 1.0) for i in record["inputs"]]
        assert weights == pytest.approx([w / factor for w in row]), multipole
        assert set(record["calibration"]) == {"curve", "inverse"}, multipole
    served = [w for w in wired_channels(model["wiring"]) if w.get("element") == "HC1"]
    assert sorted(w["on"]["device"] for w in served if w.get("mixed")) == sorted(
        _MATRIX_STRENGTHS.values()
    )


def test_pyaml_steps_each_strength_of_the_views_matrix_magnet(tmp_path: Path) -> None:
    from pyaml.accelerator import Accelerator

    view = _view(_import(write_configuration(tmp_path / "source", _with_matrix()), tmp_path))

    design = Accelerator.load(str(view)).design
    element = next(e for e in design.get_lattice() if e.FamName == "HC1")
    length = float(element.Length)
    skew = design.magnet.get("HC1-SQ")
    skew.strength.set(-0.02)
    assert element.PolynomA[1] * length == pytest.approx(-0.02, rel=1e-9)

    bpm = design.diagnostic.bpm.get("BPM1A")
    before = np.array(bpm.position.get())
    kick = design.magnet.get("HC1-H")
    kick.strength.set(kick.strength.get() + 1.0e-5)
    moved = np.array(bpm.position.get()) - before
    assert abs(moved[0]) > 1.0e-8
    # the skew term set above stays as the kick is stepped
    assert element.PolynomA[1] * length == pytest.approx(-0.02, rel=1e-9)


def test_a_measurement_names_a_matrix_corrector_by_its_device(tmp_path: Path) -> None:
    """A strength set from shared supplies has no setpoint; a step of it writes every supply."""
    from osprey.facility.views.facts import hook_measurement
    from osprey.facility.views.pyaml import kind_records
    from osprey_facility.build import build_facility
    from osprey_facility.records import FacilityRecords

    facility = _import(write_configuration(tmp_path / "source", _with_matrix()), tmp_path)
    view = _view(facility)
    document = build_facility(facility, project_name="demo", extra_checks=FRAMEWORK_CHECKS)

    block = kind_records(FacilityRecords(document), view.parent.name, _document(view), [])

    members = block["kinds"]["orm"]["members"]
    assert members["hcor"]["devices"]["HC1-H"] == _MATRIX_SUPPLIES
    assert members["vcor"]["devices"]["HC1-V"] == _MATRIX_SUPPLIES
    assert list(members["hcor"]["devices"])[1:] == ["HC2", "HC3", "HC4"]
    assert not set(members["hcor"]["devices"]) & {"HC1", "HC1-SQ"}
    hook = hook_measurement({"measurement_models": {"sr": block}}, tmp_path)["sr"]
    assert hook["devices"]["hcor"]["HC1-H"] == _MATRIX_SUPPLIES


def test_a_matrix_magnet_pyaml_cannot_hold_is_left_out_and_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """pyAML's matrix model converts by a curve; a strength with a plain gain is none."""
    from osprey_connectors import yaml_loader

    facility = _import(write_configuration(tmp_path / "source", _with_matrix()), tmp_path)
    (models,) = facility.rglob("models.yaml")
    held = yaml_loader.safe_load(models.read_text())
    (record,) = [w for w in held[0]["wiring"] if w.get("on") == {"device": "HC1-SQ"}]
    record["calibration"] = {"curve": {"linear": {"gain": 0.001, "offset": 0.0}}}
    models.write_text(yaml_loader.safe_dump(held, sort_keys=False))
    capsys.readouterr()

    document = _document(_view(facility))

    shown = {d["name"] for d in document["devices"]}
    assert not shown & {"HC1", *_MATRIX_STRENGTHS.values()}
    members = {name for array in document["arrays"] for name in array["elements"]}
    assert not members & set(_MATRIX_STRENGTHS.values())
    assert (
        "1 combined-function magnet pyAML cannot hold as one and left out"
        in capsys.readouterr().err
    )


def _two_matrix_magnets() -> dict[str, Any]:
    """The matrix ring with ``HC2`` a second matrix magnet on four supplies of its own."""
    import copy

    configuration = _with_matrix()
    second = copy.deepcopy(configuration["devices"][0])
    second["name"] = "HC2"
    second["mapping"] = [[m, n.replace("HC1", "HC2")] for m, n in _MATRIX_STRENGTHS.items()]
    second["model"]["powerconverters"] = [a.replace("HC1", "HC2") for a in _MATRIX_SUPPLIES]
    configuration["devices"] = [d for d in configuration["devices"] if d.get("name") != "HC2"]
    configuration["devices"].insert(1, second)
    for array in configuration["arrays"]:
        array["elements"] = [
            {"HCorr": "HC2-H"}.get(array["name"], name) if name == "HC2" else name
            for name in array["elements"]
        ]
    return configuration


def test_two_magnets_set_from_one_supply_are_left_out_and_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """pyAML splits each magnet's strengths alone, so a supply two share has no one value."""
    from osprey_connectors import yaml_loader

    source = write_configuration(tmp_path / "source", _two_matrix_magnets())
    facility = _import(source, tmp_path)
    shown = {d["name"] for d in _document(_view(facility))["devices"]}
    assert {"HC1", "HC2"} <= shown
    (models,) = facility.rglob("models.yaml")
    held = yaml_loader.safe_load(models.read_text())
    theirs, ours = _MATRIX_SUPPLIES[0].replace("HC1", "HC2"), _MATRIX_SUPPLIES[0]
    for record in held[0]["wiring"]:
        for entry in record.get("inputs") or []:
            if entry["address"] == theirs:
                entry["address"] = ours
    models.write_text(yaml_loader.safe_dump(held, sort_keys=False))
    capsys.readouterr()

    document = _document(_view(facility))

    assert not {d["name"] for d in document["devices"]} & {"HC1", "HC2"}
    noted = capsys.readouterr().err
    assert "2 combined-function magnets pyAML cannot hold as one and left out" in noted
    assert f"HC1 (the supply {ours}, which HC2 is set from too)" in noted


@pytest.mark.parametrize(
    ("model", "gap"),
    [
        # pyAML replaces stated pseudo offsets by the factors, so none is carried
        ({"pseudo_offsets": [0.0, 0.0, 0.0]}, mapping.MATRIX_CALIBRATION),
        # the supplies at zero give a strength the lattice element does not hold
        ({"calibration_offsets": [0.0, 0.0, 1.0]}, mapping.MATRIX_CALIBRATION),
        (
            {"matrix": {"type": "pyaml.magnet.inline_matrix", "mat": _MATRIX[:2]}},
            mapping.MATRIX_CALIBRATION,
        ),
        ({"powerconverters": [_MATRIX_SUPPLIES[0]] * 4}, mapping.SHARED_SETPOINT),
    ],
    ids=["pseudo-offsets", "rest-value", "matrix-shape", "supply-twice"],
)
def test_a_matrix_magnet_the_wiring_cannot_state_is_reported_whole(
    tmp_path: Path, model: dict[str, Any], gap: str
) -> None:
    plan, _ = _plan(write_configuration(tmp_path, _with_matrix(**model)))

    assert (gap, "HC1") in {(item.gap, item.element) for item in plan.report.unexpressed}
    assert not {"HC1", *_MATRIX_STRENGTHS.values()} & set(plan.devices)
    assert not set(_MATRIX_SUPPLIES) & set(plan.channels)


@pytest.mark.parametrize("matrix_first", [True, False], ids=["magnet-after", "magnet-before"])
def test_a_magnet_on_a_matrix_magnets_supply_is_reported_in_either_order(
    tmp_path: Path, matrix_first: bool
) -> None:
    """Whichever of the two the configuration lists second is the one reported."""
    configuration = _with_matrix()
    device(configuration, "HC2")["model"]["powerconverter"] = f"{_MATRIX_SUPPLIES[0]}[A]"
    if not matrix_first:
        configuration["devices"].append(configuration["devices"].pop(0))

    plan, _ = _plan(write_configuration(tmp_path, configuration))

    second = "HC2" if matrix_first else "HC1"
    reported = {(item.gap, item.element) for item in plan.report.unexpressed}
    assert (mapping.SHARED_SETPOINT, second) in reported
    assert second not in plan.devices
    assert ("HC1" if matrix_first else "HC2") in plan.devices


# -- the gaps -------------------------------------------------------------------


def _with_device(**section: Any) -> dict[str, Any]:
    configuration = ring()
    configuration["devices"].append(section)
    return configuration


def _with_change(target_name: str, /, **keys: Any) -> dict[str, Any]:
    configuration = ring()
    target = device(configuration, target_name)
    for key, value in keys.items():
        if "." in key:
            outer, inner = key.split(".", 1)
            target[outer][inner] = value
        else:
            target[key] = value
    return configuration


def _without_member(array: str, member: str) -> dict[str, Any]:
    configuration = ring()
    held = next(a for a in configuration["arrays"] if a["name"] == array)
    held["elements"] = [name for name in held["elements"] if name != member]
    return configuration


def _with_members(array: str, members: list[str]) -> dict[str, Any]:
    configuration = ring()
    held = next(a for a in configuration["arrays"] if a["name"] == array)
    held["elements"] = list(members)
    return configuration


def _with_array(name: str, members: list[str]) -> dict[str, Any]:
    configuration = ring()
    configuration["arrays"].append(
        {"type": "pyaml.arrays.magnet", "name": name, "elements": list(members)}
    )
    return configuration


def _with_one_corrector_array() -> dict[str, Any]:
    configuration = _with_array("Corr", ["HC1", "VC1", "HC2", "VC2", "HC3", "VC3", "HC4", "VC4"])
    tool = device(configuration, "DEFAULT_ORBIT_RESPONSE_MATRIX")
    tool["hcorr_array_name"] = tool["vcorr_array_name"] = "Corr"
    return configuration


_CFM = {
    "type": "pyaml.magnet.cfm_magnet",
    "name": "CF1",
    "mapping": [["B0", "CF1_H"], ["A0", "CF1_V"]],
    "model": {
        "type": "pyaml.magnet.linear_cfm_model",
        "matrix": {"type": "pyaml.magnet.inline_matrix", "mat": [[1.0, 0.0], [0.0, 1.0]]},
        "units": ["rad", "rad"],
    },
}

#: The strengths of the combined-function magnet :func:`_with_combined` adds.
_STRENGTHS = {"B0": "HC1-H", "A0": "HC1-V", "A1": "HC1-SQ", "B2": "HC1-S"}


def _with_combined(**model: Any) -> dict[str, Any]:
    """The ring with ``HC1`` a combined-function magnet: two kicks, a skew quadrupole, a sextupole.

    Each strength is on a channel holding the strength itself, and stands in
    the corrector arrays where a corrector of its plane would.
    """
    configuration = ring()
    configuration["devices"] = [d for d in configuration["devices"] if d.get("name") != "HC1"]
    configuration["devices"].insert(
        0,
        {
            "type": "pyaml.magnet.cfm_magnet",
            "name": "HC1",
            "mapping": [[multipole, name] for multipole, name in _STRENGTHS.items()],
            "model": {
                "type": "pyaml.magnet.identity_cfm_model",
                "multipoles": list(_STRENGTHS),
                "units": ["rad", "rad", "1/m", "1/m**2"],
                "physics": ["HC1:H", "HC1:V", "HC1:SQ", "(HC1:S:RB, HC1:S)"],
                **model,
            },
        },
    )
    members = {
        "HCorr": ["HC1-H", "HC2", "HC3", "HC4"],
        "VCorr": ["HC1-V", "VC1", "VC2", "VC3", "VC4"],
    }
    for array in configuration["arrays"]:
        if array["name"] in members:
            array["elements"] = members[array["name"]]
    return configuration


#: Each gap, a configuration that hits it, and the element the report names.
GAP_FIXTURES: list[tuple[str, Any, str]] = [
    (
        mapping.COMBINED_FUNCTION,
        lambda: _with_combined(physics=None, powerconverters=["A", "B", "C", "D"]),
        "HC1",
    ),
    (mapping.MATRIX_CALIBRATION, lambda: _with_device(**_CFM), "CF1"),
    (mapping.WAVEFORM_INDEX, lambda: _with_change("BPM1A", x_pos="ORBIT:X@0"), "BPM1A"),
    (mapping.BPM_OFFSET, lambda: _with_change("BPM1A", x_offset="BPM1A:XOFF"), "BPM1A"),
    (
        mapping.RF_TRANSMITTER,
        lambda: _with_change(
            "DEFAULT_RF_PLANT",
            transmitters=[{"type": "pyaml.rf.rf_transmitter", "name": "TX1"}],
        ),
        "DEFAULT_RF_PLANT/TX1",
    ),
    (mapping.CROSSTALK, lambda: _with_change("QD1", **{"model.crosstalk": 0.99}), "QD1"),
    (mapping.VIEW_NAME, lambda: _with_change("BETATRON_TUNE", name="TUNE"), "TUNE"),
    (
        mapping.VIEW_SCOPE,
        lambda: _with_members("QForTune", ["QF1", "SF1", "QD1", "BPM1A"]),
        "QForTune",
    ),
    (
        mapping.VIEW_ORDER,
        lambda: _with_members("QForTune", ["QD4", "QF4", "QD3", "QF3", "QF1", "QD1", "QF2", "QD2"]),
        "QForTune",
    ),
    (
        mapping.CURVE_MODEL,
        lambda: _with_change("SD2", model={"type": "pyaml.magnet.spline_model", "unit": "1/m2"}),
        "SD2",
    ),
    (
        mapping.SHARED_SETPOINT,
        lambda: _with_change("SD2", **{"model.powerconverter": "PS:QD1:SP[A]"}),
        "SD2",
    ),
    (
        mapping.MEASUREMENT_TOOL,
        lambda: _with_device(
            type="pyaml.tuning_tools.tune",
            name="DEFAULT_TUNE_CORRECTION",
            quad_array_name="QForTune",
            betatron_tune_name="BETATRON_TUNE",
        ),
        "DEFAULT_TUNE_CORRECTION",
    ),
    (mapping.UNSUPPORTED, lambda: changed(alphac=1.0e-3), "accelerator"),
]


def test_every_gap_has_a_fixture() -> None:
    assert {gap for gap, _, _ in GAP_FIXTURES} == set(mapping.GAPS)


@pytest.mark.parametrize(
    ("gap", "build", "element"), GAP_FIXTURES, ids=[g for g, _, _ in GAP_FIXTURES]
)
def test_the_report_names_each_gap(tmp_path: Path, gap: str, build: Any, element: str) -> None:
    plan, _ = _plan(write_configuration(tmp_path, build()))

    named = {(item.gap, item.element) for item in plan.report.unexpressed}

    assert (gap, element) in named
    assert any(line.startswith(f"    {element}: ") for line in plan.report.lines())


#: Each array the view does not keep as stated: the gap, the configuration, the reason.
ARRAY_FIXTURES: list[tuple[str, Any, str, str]] = [
    (
        mapping.VIEW_SCOPE,
        lambda: _with_members("QForTune", ["QF1", "SF1", "QD1", "BPM1A"]),
        "QForTune",
        "the quad role's array leaves out SF1, BPM1A",
    ),
    (
        mapping.VIEW_NAME,
        _with_one_corrector_array,
        "Corr",
        "named as hcor and vcor; the view writes arrays Corr_h and Corr_v",
    ),
    (
        mapping.VIEW_ORDER,
        lambda: _with_members("BPM", ["BPM2A", "BPM1A", "BPM1B"]),
        "BPM",
        "the view lists its members along the lattice: BPM1A before BPM2A",
    ),
]


@pytest.mark.parametrize(
    ("gap", "build", "array", "reason"),
    ARRAY_FIXTURES,
    ids=["other-role-member", "both-planes", "order"],
)
def test_the_report_names_each_array_the_view_does_not_keep(
    tmp_path: Path, gap: str, build: Any, array: str, reason: str
) -> None:
    plan, _ = _plan(write_configuration(tmp_path, build()))

    assert Unexpressed(array, gap, reason) in plan.report.unexpressed


def test_an_unexpressed_item_stops_the_import_before_a_file_is_written(tmp_path: Path) -> None:
    source = write_configuration(
        tmp_path / "source", _with_change("QD1", **{"model.crosstalk": 0.99})
    )
    facility = tmp_path / "facility"
    facility.mkdir()
    printed: list[str] = []

    with pytest.raises(ImportStop) as stop:
        import_pyaml(source, facility, echo=printed.append)

    assert stop.value.problem == "not-expressed"
    assert "crosstalk 1" in str(stop.value)
    assert "    QD1: crosstalk 0.99" in printed
    assert list(facility.iterdir()) == []


def test_allow_partial_writes_the_rest_and_the_rest_round_trips(tmp_path: Path) -> None:
    configuration = _with_change("QD1", **{"model.crosstalk": 0.99})
    source = write_configuration(tmp_path / "source", configuration)

    view = _view(_import(source, tmp_path, allow_partial=True))

    shown = {d["name"] for d in _document(view)["devices"]}
    assert "QD1" not in shown
    assert_round_trip(source, view, {"QF1", "QD2", "SF1", "HC1", "VC1", "BPM1A"})


# -- the public examples ----------------------------------------------------------

_EXAMPLES = os.environ.get("OSPREY_PYAML_EXAMPLES")

#: Each public example configuration, relative to ``examples/use_cases/config``,
#: and the gaps it is known to hit.
PUBLIC: dict[str, set[str]] = {
    "bessy2/bessy2.yaml": {
        mapping.WAVEFORM_INDEX,
        mapping.VIEW_NAME,
        mapping.VIEW_ORDER,
        mapping.MEASUREMENT_TOOL,
        mapping.UNSUPPORTED,
    },
    "esrf/esrf.yaml": {
        mapping.BPM_OFFSET,
        mapping.RF_TRANSMITTER,
        mapping.CROSSTALK,
        mapping.VIEW_NAME,
        mapping.VIEW_ORDER,
        mapping.MEASUREMENT_TOOL,
        mapping.UNSUPPORTED,
    },
    "soleil_ii/p.yaml": {
        mapping.RF_TRANSMITTER,
        mapping.VIEW_NAME,
        mapping.VIEW_SCOPE,
        mapping.VIEW_ORDER,
        mapping.MEASUREMENT_TOOL,
    },
}

_needs_examples = pytest.mark.skipif(
    _EXAMPLES is None,
    reason="OSPREY_PYAML_EXAMPLES names no directory holding examples/use_cases/config",
)


def _public(relative: str) -> Path:
    assert _EXAMPLES is not None
    return Path(_EXAMPLES) / "examples" / "use_cases" / "config" / relative


@pytest.fixture(scope="module")
def public_plans() -> dict[str, Any]:
    if _EXAMPLES is None:
        pytest.skip("OSPREY_PYAML_EXAMPLES is unset")
    return {relative: _plan(_public(relative))[0] for relative in PUBLIC}


def _gap_cases() -> list[Any]:
    cases = []
    for relative, known in PUBLIC.items():
        for gap in mapping.GAPS:
            marks = [pytest.mark.xfail(strict=True, reason="known gap")] if gap in known else []
            cases.append(pytest.param(relative, gap, marks=marks, id=f"{relative}-{gap}"))
    return cases


@_needs_examples
@pytest.mark.parametrize(("relative", "gap"), _gap_cases())
def test_a_public_configuration_hits_no_gap(
    public_plans: dict[str, Any], relative: str, gap: str
) -> None:
    report = public_plans[relative].report
    assert [str(item) for item in report.unexpressed if item.gap == gap] == []


@_needs_examples
@pytest.mark.parametrize("relative", list(PUBLIC))
def test_what_a_public_configuration_maps_round_trips(tmp_path: Path, relative: str) -> None:
    source = _public(relative)
    plan, _ = _plan(source)
    view = _view(_import(source, tmp_path, allow_partial=True))

    renamed = {item.element for item in plan.report.unexpressed if item.gap == mapping.VIEW_NAME}
    kept = {
        name
        for name, record in plan.devices.items()
        if name not in renamed and record["class"] not in ("Instrumentation", "RadioFrequency")
    }
    assert kept
    assert_round_trip(source, view, kept)
    assert_arrays(source, view, {name: name for name in kept})
