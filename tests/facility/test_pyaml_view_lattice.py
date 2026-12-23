"""The design simulator's lattice: the deck with its correctors' kicks as polynomials.

pyAML reads a corrector's strength from ``PolynomB[0]`` (horizontal) and
``PolynomA[0]`` (vertical) over the element's length, so the view's
``lattice.json`` is the engine's polynomial-kick copy of the deck: stepping a
corrector in pyAML's design mode moves the orbit the served deck's kick moves.
A zero-length corrector stays a zero-length thin multipole whose dipole terms
are its integrated kick, so every element keeps the deck's length and place.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml

from osprey.apps.sdk.testing import calibrated_setting, measured_sr_deck, model
from osprey.facility.views.pyaml import CONFIGURATION_FILE, LATTICE_FILE, view_names
from osprey_connectors.simulation.engines import wired_channels
from osprey_facility.measurement_groups import measurement_groups
from osprey_facility.records import FacilityRecords
from tests.facility._pyaml_trees import (
    measured_tree,
    view_inputs,
    with_correctors,
    with_rf,
    write_view,
)
from tests.facility._synthetic_trees import Deck

if TYPE_CHECKING:
    from tests.facility.conftest import BuiltProject

import at

#: A corrector step small enough to stay linear, in rad.
KICK = 1.0e-5


def _view(built: BuiltProject) -> Path:
    return built.build_dir / "data" / "pyaml" / "SR"


def _element_of(document: dict[str, Any], address: str) -> str:
    (model,) = [model for model in document["models"] if model["name"] == "SR"]
    (entry,) = [entry for entry in wired_channels(model["wiring"]) if entry["address"] == address]
    return str(entry["element"])


def _bpm_elements(view: Path) -> dict[str, str]:
    """Each BPM's pyAML name and the deck element it reads."""
    configuration = yaml.safe_load((view / CONFIGURATION_FILE).read_text(encoding="utf-8"))
    found: dict[str, str] = {}
    for device in configuration["devices"]:
        if device["type"] == "pyaml.diagnostics.bpm":
            (element,) = re.fullmatch(r"list\((.+)\)", device["lattice_names"]).groups()
            found[device["name"]] = element
    return found


def _served_response(deck: Path, element: str, plane: int, monitors: list[str]) -> np.ndarray:
    """The orbit change at ``monitors`` when the served deck's ``element`` kicks by KICK."""
    lattice = at.load_lattice(str(deck))
    index = {str(e.FamName): i for i, e in enumerate(lattice)}
    refpts = [index[name] for name in monitors]
    _, before = at.find_orbit(lattice, refpts=refpts)
    angle = np.zeros(2)
    angle[plane] = KICK
    lattice[index[element]].KickAngle = angle
    _, after = at.find_orbit(lattice, refpts=refpts)
    return (after - before)[:, [0, 2]]


@pytest.mark.parametrize(("role", "plane"), [("hcor", 0), ("vcor", 1)])
def test_a_design_corrector_step_moves_the_orbit_the_served_kick_does(
    built_demo: BuiltProject, role: str, plane: int
) -> None:
    from pyaml.accelerator import Accelerator

    document = built_demo.facility
    records = FacilityRecords(document)
    address = measurement_groups(records, "SR")[role][4]
    (name,) = view_names(records, "SR").magnet_names(address)
    view = _view(built_demo)
    bpms = _bpm_elements(view)
    design = Accelerator.load(str(view / CONFIGURATION_FILE)).design
    magnet = design.magnet.get(name)
    readers = [design.diagnostic.bpm.get(name) for name in bpms]
    before = np.array([reader.position.get() for reader in readers])
    magnet.strength.set(magnet.strength.get() + KICK)
    after = np.array([reader.position.get() for reader in readers])

    served = _served_response(
        built_demo.facility_dir / "simulation" / "decks" / "SR.json",
        _element_of(document, address),
        plane,
        list(bpms.values()),
    )
    assert np.max(np.abs(served)) > 1.0e-7
    assert after - before == pytest.approx(served, rel=1.0e-4, abs=1.0e-11)


def test_the_lattice_is_the_deck_with_its_driven_kicks_as_polynomials(
    built_demo: BuiltProject,
) -> None:
    from osprey.simulation.engines.pyat import polynomial_kicks

    view = _view(built_demo)
    groups = measurement_groups(FacilityRecords(built_demo.facility), "SR")
    elements = [
        _element_of(built_demo.facility, address) for address in groups["hcor"] + groups["vcor"]
    ]
    deck = built_demo.facility_dir / "simulation" / "decks" / "SR.json"
    assert (view / LATTICE_FILE).read_text(encoding="utf-8") == polynomial_kicks(deck, elements)
    lattice = at.load_lattice(str(view / LATTICE_FILE))
    held = at.load_lattice(str(deck))
    assert [element.Length for element in lattice] == [element.Length for element in held]


@pytest.mark.parametrize(("name", "plane"), [("SR_COR1_h", 0), ("SR_COR1_v", 1)])
def test_a_thin_corrector_steps_the_orbit_the_served_kick_does(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, plane: int
) -> None:
    """SR's SCOR is zero-length and sits between a BPM and a dipole."""
    from pyaml.accelerator import Accelerator

    tree = with_correctors(with_rf(measured_tree()))
    tree["simulation/measurement/SR.yaml"] |= {"kinds": ["orm"], "corrector_delta": 1.0e-5}
    directory, _ = write_view(tmp_path, tree)
    assert "leaves out" not in capsys.readouterr().err
    view = directory / "SR"
    configuration = yaml.safe_load((view / CONFIGURATION_FILE).read_text(encoding="utf-8"))
    assert {"SR_COR1_h", "SR_COR1_v"} <= {device["name"] for device in configuration["devices"]}
    (scor,) = [e for e in at.load_lattice(str(view / LATTICE_FILE)) if e.FamName == "SCOR"]
    assert scor.PassMethod == "ThinMPolePass"
    assert scor.Length == 0.0

    bpms = _bpm_elements(view)
    design = Accelerator.load(str(view / CONFIGURATION_FILE)).design
    magnet = design.magnet.get(name)
    readers = [design.diagnostic.bpm.get(name) for name in bpms]
    before = np.array([reader.position.get() for reader in readers])
    magnet.strength.set(magnet.strength.get() + KICK)
    after = np.array([reader.position.get() for reader in readers])

    served = _served_response(
        tmp_path / "facility" / "simulation" / "decks" / "sr.json",
        "SCOR",
        plane,
        list(bpms.values()),
    )
    assert np.max(np.abs(served)) > 1.0e-7
    assert after - before == pytest.approx(served, rel=1.0e-4, abs=1.0e-11)


def _sr_deck_with_a_thin_multipole(kick: tuple[float, float]) -> Deck:
    """SR's deck with TCOR, a zero-length multipole kicking by ``kick``, after SCOR."""

    def elements(at: Any) -> list[Any]:
        found = measured_sr_deck().elements(at)
        (after,) = [i + 1 for i, element in enumerate(found) if element.FamName == "SCOR"]
        thin = at.ThinMultipole("TCOR", [0.0, 0.0], [0.0, 0.0], KickAngle=list(kick))
        return [*found[:after], thin, *found[after:]]

    return Deck(elements)


@pytest.mark.parametrize(("name", "plane"), [("SR_COR2_h", 0), ("SR_COR2_v", 1)])
def test_a_thin_multipole_s_kick_reads_back_and_a_step_moves_the_orbit_by_the_step_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, plane: int
) -> None:
    """The deck's kick is the design strength pyAML reads before any write."""
    from pyaml.accelerator import Accelerator

    kick = (2.0e-5, -3.0e-5)
    tree = with_correctors(with_rf(measured_tree()))
    tree["simulation/measurement/SR.yaml"] |= {"kinds": ["orm"], "corrector_delta": 1.0e-5}
    tree["simulation/decks/sr.json"] = _sr_deck_with_a_thin_multipole(kick)
    tree["records/devices.yaml"].append({"id": "SR/COR2", "class": "HCorrector"})
    tree["records/channels.yaml"] += [
        {"id": "TCOR:H:SP", "role": "setpoint", "unit": "A", "on": {"device": "SR/COR2"}},
        {"id": "TCOR:V:SP", "role": "setpoint", "unit": "A", "on": {"device": "SR/COR2"}},
    ]
    for group in tree["records/groups.yaml"]:
        if group["id"] in ("SR/HCM", "SR/VCM"):
            group["members"].append("SR/COR2")
    model(tree, "SR")["wiring"] += [
        calibrated_setting("TCOR:H:SP", "KickAngle", 0, element="TCOR"),
        calibrated_setting("TCOR:V:SP", "KickAngle", 1, element="TCOR"),
    ]

    directory, _ = write_view(tmp_path, tree)

    assert "leaves out" not in capsys.readouterr().err
    view = directory / "SR"
    (tcor,) = [e for e in at.load_lattice(str(view / LATTICE_FILE)) if e.FamName == "TCOR"]
    assert tcor.PassMethod == "ThinMPolePass"
    assert tcor.Length == 0.0
    assert list(tcor.KickAngle) == [0.0, 0.0]
    assert tcor.PolynomB[0] == pytest.approx(-np.sin(kick[0]), rel=1e-12)
    assert tcor.PolynomA[0] == pytest.approx(np.sin(kick[1]), rel=1e-12)

    bpms = _bpm_elements(view)
    design = Accelerator.load(str(view / CONFIGURATION_FILE)).design
    magnet = design.magnet.get(name)
    held = magnet.strength.get()
    assert held == pytest.approx(np.sin(kick[plane]), rel=1e-9)
    readers = [design.diagnostic.bpm.get(name) for name in bpms]
    before = np.array([reader.position.get() for reader in readers])
    magnet.strength.set(held + KICK)
    after = np.array([reader.position.get() for reader in readers])

    # SCOR holds no kick and sits where TCOR does, so a step on it alone is the reference.
    served = _served_response(
        tmp_path / "facility" / "simulation" / "decks" / "sr.json",
        "SCOR",
        plane,
        list(bpms.values()),
    )
    assert np.max(np.abs(served)) > 1.0e-7
    assert after - before == pytest.approx(served, rel=1.0e-4, abs=1.0e-11)


class _Engines:
    """The engine entry points of an environment registering ``engine`` alone."""

    def __init__(self, name: str, engine: object) -> None:
        self.names = {name}
        self._engine = engine

    def __getitem__(self, name: str) -> Any:
        engine = self._engine

        class _EntryPoint:
            def load(self) -> object:
                return engine

        return _EntryPoint()


def test_an_engine_without_polynomial_kicks_stops_the_build_naming_engine_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inert design correctors would step nothing in pyAML's design mode."""
    import types
    from importlib import metadata

    from osprey.facility.views.pyaml import write_pyaml_view
    from osprey.simulation.engines import pyat as real
    from osprey_connectors.simulation.engines import ENGINE_GROUP
    from osprey_facility.errors import FacilityBuildError

    tree = with_correctors(with_rf(measured_tree()))
    tree["simulation/measurement/SR.yaml"] |= {"kinds": ["orm"], "corrector_delta": 1.0e-5}
    inputs = view_inputs(tmp_path, tree)
    stub = types.ModuleType("stub_engine")
    stub.describe = real.describe  # type: ignore[attr-defined]
    found = metadata.entry_points

    def entry_points(**selection: Any) -> Any:
        if selection.get("group") == ENGINE_GROUP:
            return _Engines("pyat", stub)
        return found(**selection)

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    with pytest.raises(FacilityBuildError) as stopped:
        write_pyaml_view(tmp_path / "render" / "data" / "pyaml", inputs)
    assert str(stopped.value.format_message()) == (
        "facility: engine-invalid: model SR — engine pyat states no polynomial_kicks(), so "
        "model SR's design correctors would carry no kick; fix: add polynomial_kicks() to "
        "the engine plug-in"
    )
