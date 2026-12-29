"""A measured model whose deck pyAT cannot load stops the render before it writes.

The pyAML view loads each measured model's deck with pyAT. A model whose deck
pyAT cannot load (here, the pyorbit fixture's ``.xdxf`` line, given an ``orm``
measurement file) stops the render with a named error -- the model, its kinds,
and that the measurement view cannot load its deck -- before the facility file
or any view is written. Measured pyAT models, a ring and a line, render as
before.
"""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest
import yaml

from osprey import repo_layout
from osprey_facility import source_tree
from osprey_facility.errors import FacilityBuildError
from tests._builds import FRAMEWORK_CHECKS

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pyorbit_machine"
MODEL = "LINE"

#: The fixture's line elements and the device each channel stands on.
_DEVICES = {
    "LN/HC1": "HCorrector",
    "LN/VC1": "VCorrector",
    "LN/BPM1": "BeamPositionMonitor",
    "LN/BPM2": "BeamPositionMonitor",
    "LN/BPM3": "BeamPositionMonitor",
}
_GROUPS = {"bpm": "LN/BPM", "hcor": "LN/HCM", "vcor": "LN/VCM"}


def _device_of(channel: str) -> str | None:
    """``LN:HC1:FIELD:SP`` stands on ``LN/HC1``; a channel of no listed device on none."""
    device = "LN/" + channel.split(":")[1]
    return device if device in _DEVICES else None


def _measured_pyorbit_tree(facility_dir: Path) -> None:
    """Copy the pyorbit fixture to ``facility_dir`` and give its line an ``orm`` measurement."""
    shutil.copytree(FIXTURE, facility_dir)
    records = facility_dir / "records"
    channels = yaml.safe_load((records / "channels.yaml").read_text(encoding="utf-8"))
    for channel in channels:
        device = _device_of(channel["id"])
        if device is not None:
            channel["on"] = {"device": device}
    (records / "channels.yaml").write_text(yaml.safe_dump(channels), encoding="utf-8")
    held = yaml.safe_load((records / "devices.yaml").read_text(encoding="utf-8"))
    kept = [device for device in held if device["id"] not in _DEVICES]
    (records / "devices.yaml").write_text(
        yaml.safe_dump(kept + [{"id": id_, "class": class_} for id_, class_ in _DEVICES.items()]),
        encoding="utf-8",
    )
    (records / "groups.yaml").write_text(
        yaml.safe_dump(
            [
                {"id": "LN/BPM", "members": ["LN/BPM1", "LN/BPM2", "LN/BPM3"]},
                {"id": "LN/HCM", "members": ["LN/HC1"]},
                {"id": "LN/VCM", "members": ["LN/VC1"]},
            ]
        ),
        encoding="utf-8",
    )
    measurement = facility_dir / source_tree.keyed_file("measurement", MODEL)
    measurement.parent.mkdir(parents=True, exist_ok=True)
    measurement.write_text(
        yaml.safe_dump({"kinds": ["orm"], "groups": dict(_GROUPS), "corrector_delta": 1.0e-5}),
        encoding="utf-8",
    )


@pytest.fixture
def pyorbit_measured(tmp_path: Path) -> tuple[object, Path, Path]:
    """The built document of the measured pyorbit tree, its machine root and an empty render dir."""
    pytest.importorskip("osprey_pyorbit")
    from osprey_facility.build import build_facility

    facility_dir = tmp_path / repo_layout.entry("facility").path
    _measured_pyorbit_tree(facility_dir)
    render_dir = tmp_path / "build"
    render_dir.mkdir()
    document = build_facility(
        facility_dir, project_name="pyorbit-measured", extra_checks=FRAMEWORK_CHECKS
    )
    return document, facility_dir, render_dir


def _render(render_dir: Path, document: object, facility_dir: Path) -> list[Path]:
    from osprey.facility.views.outputs import render_facility_outputs
    from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG

    return render_facility_outputs(
        render_dir, document, IN_PROCESS_RENDER_CONFIG, facility_dir, omitted_reported=set()
    )


def test_the_built_line_carries_its_orm_measurement(pyorbit_measured) -> None:
    """The stop is the view's, not the build's: the facility file is built with orm on LINE."""
    document, _, _ = pyorbit_measured
    (model,) = [m for m in document["models"] if m["name"] == MODEL]
    assert model["engine"] == "pyorbit"
    assert list(model["measurement"]["kinds"]) == ["orm"]
    assert model["periodic"] is False


def test_an_undecklable_measured_model_stops_naming_model_and_kind(pyorbit_measured) -> None:
    document, facility_dir, render_dir = pyorbit_measured
    with pytest.raises(FacilityBuildError) as stop:
        _render(render_dir, document, facility_dir)
    error = stop.value
    assert error.kind == "view-unsupported"
    assert error.record_kind == "model"
    assert error.record_id == MODEL
    assert "orm" in error.detail
    assert "cannot be loaded by the measurement view" in error.detail
    assert "simulation/decks/line.xdxf" in error.detail
    assert str(source_tree.path("models")) in error.sources


def test_the_stop_comes_before_any_file_is_written(pyorbit_measured) -> None:
    document, facility_dir, render_dir = pyorbit_measured
    with pytest.raises(FacilityBuildError):
        _render(render_dir, document, facility_dir)
    assert list(render_dir.rglob("*")) == []


def test_the_check_is_the_trial_load_not_an_engine_name(pyorbit_measured, monkeypatch) -> None:
    """A deck pyAT can load passes whatever its engine is called."""
    import at

    from osprey.facility.views import ViewInputs
    from osprey.facility.views.pyaml import check_measured_decks
    from osprey_facility.records import FacilityRecords
    from osprey_facility.simulated_models import resolve_simulated

    document, facility_dir, _ = pyorbit_measured
    records = FacilityRecords(document)
    inputs = ViewInputs(
        records=records,
        rendered_config={},
        facility_dir=facility_dir,
        simulated=resolve_simulated({}, records),
    )
    with pytest.raises(FacilityBuildError):
        check_measured_decks(inputs)
    monkeypatch.setattr(at, "load_lattice", lambda path: at.Lattice([], energy=1.0e9))
    check_measured_decks(inputs)


def test_an_unserved_undecklable_model_does_not_stop(pyorbit_measured) -> None:
    """Only the models the render writes a view for are loaded."""
    from osprey.facility.views import ViewInputs
    from osprey.facility.views.pyaml import check_measured_decks
    from osprey_facility.records import FacilityRecords

    document, facility_dir, _ = pyorbit_measured
    inputs = ViewInputs(
        records=FacilityRecords(document),
        rendered_config={},
        facility_dir=facility_dir,
        simulated=[],
    )
    check_measured_decks(inputs)


def test_measured_pyat_ring_and_line_render_unchanged(tmp_path: Path) -> None:
    """A pyAT ring and a pyAT single-pass line, both measured, write their views."""
    from tests.facility._pyaml_trees import built_document, measured_tree

    document, facility = built_document(tmp_path / "tree", copy.deepcopy(measured_tree()))
    render_dir = tmp_path / "render"
    render_dir.mkdir()
    written = _render(render_dir, document, facility)
    relative = {path.relative_to(render_dir).as_posix() for path in written}
    assert "data/pyaml/SR/configuration.yaml" in relative
    assert "data/pyaml/SR/lattice.json" in relative
    assert "data/pyaml/LINE/configuration.yaml" in relative
    assert "data/pyaml/LINE/lattice.json" not in relative
    line = yaml.safe_load((render_dir / "data/pyaml/LINE/configuration.yaml").read_text())
    ring = yaml.safe_load((render_dir / "data/pyaml/SR/configuration.yaml").read_text())
    assert line["simulators"] == []
    assert ring["simulators"]
