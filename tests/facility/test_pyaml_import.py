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

#: Each gap, a configuration that hits it, and the element the report names.
GAP_FIXTURES: list[tuple[str, Any, str]] = [
    (mapping.COMBINED_FUNCTION, lambda: _with_device(**_CFM), "CF1"),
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
        mapping.MAGNET_ROLE,
        lambda: _with_device(type="pyaml.magnet.skewquad", name="SQ1", lattice_names="D1A"),
        "SQ1",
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
        mapping.COMBINED_FUNCTION,
        mapping.MATRIX_CALIBRATION,
        mapping.BPM_OFFSET,
        mapping.RF_TRANSMITTER,
        mapping.CROSSTALK,
        mapping.VIEW_NAME,
        mapping.MEASUREMENT_TOOL,
        mapping.UNSUPPORTED,
    },
    "soleil_ii/p.yaml": {
        mapping.COMBINED_FUNCTION,
        mapping.RF_TRANSMITTER,
        mapping.VIEW_NAME,
        mapping.MEASUREMENT_TOOL,
        mapping.UNSUPPORTED,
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
