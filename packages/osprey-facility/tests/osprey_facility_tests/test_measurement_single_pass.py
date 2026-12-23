"""The measurement check judges a single-pass model by its engine's ``prepare``, not by pyAT words.

A kind that needs a periodic solve stops on a model whose deck its engine
prepares as a path that does not close (``model["periodic"] is False``),
whatever the engine. The tests register a stub engine, ``fake``, so the
package suite needs no lattice engine: its ``prepare`` returns the solve the
test asks for.
"""

from __future__ import annotations

import sys
import types
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_connectors.simulation.engines import ENGINE_GROUP, wired_channels
from osprey_facility import source_tree
from osprey_facility.errors import FacilityBuildError
from osprey_facility_tests._harness import build

FAKE = "fake_single_pass_engine"

#: The kinds that need a periodic solve, each with the members it declares named.
PERIODIC_KINDS = ["chromaticity_monitor", "crm", "dispersion", "trm"]

_DECK = f"{source_tree.path('decks')}/line.deck"
_MEASUREMENT = source_tree.keyed_file("measurement", "LINE")


def _engine(solve: str) -> types.ModuleType:
    """A stub engine whose ``prepare`` solves ``solve`` over a 10 m path."""
    module = types.ModuleType(FAKE)

    def locate(*_args: Any, **_kwargs: Any) -> tuple[float, float]:
        return (1.0, 0.0)

    def prepare(*_args: Any, **_kwargs: Any) -> Any:
        return types.SimpleNamespace(solve=solve, length_m=10.0)

    def describe(record: Any) -> dict[str, Any]:
        engine = record.get("engine") or {}
        plane = engine.get("axis")
        if "element" not in record:
            role = "output"
        elif "attribute" in engine:
            role = "setpoint"
            plane = {"kick_x": "x", "kick_y": "y"}.get(engine["attribute"])
        else:
            role = "monitor"
        return {"engine_role": role, "plane": plane, "refresh": "pass"}

    def start_values(_deck: Any, wiring: Any, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {str(entry["address"]): 0.0 for entry in wired_channels(wiring)}

    def build_model(*args: Any, **kwargs: Any) -> None:
        return None

    module.locate = locate  # type: ignore[attr-defined]
    module.prepare = prepare  # type: ignore[attr-defined]
    module.describe = describe  # type: ignore[attr-defined]
    module.start_values = start_values  # type: ignore[attr-defined]
    module.build = build_model  # type: ignore[attr-defined]
    return module


@pytest.fixture
def register(monkeypatch: pytest.MonkeyPatch):
    """Register a stub engine as ``fake``, beside every other entry point."""
    real = metadata.entry_points

    def _register(module: types.ModuleType) -> None:
        monkeypatch.setitem(sys.modules, FAKE, module)
        fake = metadata.EntryPoint(name="fake", value=FAKE, group=ENGINE_GROUP)

        def entry_points(**kwargs: Any) -> Any:
            found = real(**kwargs)
            if kwargs.get("group") == ENGINE_GROUP:
                return metadata.EntryPoints([*found, fake])
            return found

        monkeypatch.setattr(metadata, "entry_points", entry_points)

    return _register


#: Each kind's members, by the map its sort puts them in, and the step key its tool takes.
_GROUPS = {
    "bpm": "LINE/BPM",
    "hcor": "LINE/HCM",
    "vcor": "LINE/VCM",
    "quad": "LINE/Q",
    "sext": "LINE/SX",
}
_INSTRUMENTS = {"tune": "LINE:TUNE:X", "rf": "RF:SP"}
_STEP_KEYS = {
    "orm": {"corrector_delta": 1.0e-5},
    "trm": {"quad_delta": 0.001},
    "crm": {"sextu_delta": 0.1},
    "dispersion": {"frequency_delta": 10.0},
    "chromaticity_monitor": {
        "n_step": 3,
        "n_avg_meas": 1,
        "fit_order": 1,
        "sleep_between_step": 0.0,
        "sleep_between_meas": 0.0,
    },
}
_MEMBERS = {
    "orm": ("bpm", "hcor", "vcor"),
    "trm": ("quad", "tune"),
    "crm": ("sext", "tune", "rf"),
    "dispersion": ("bpm", "hcor", "vcor", "rf"),
    "chromaticity_monitor": ("tune", "rf"),
}


def _measurement(kinds: list[str]) -> dict[str, Any]:
    """A measurement file listing ``kinds``, naming every member and step key they take."""
    members = {member for kind in kinds for member in _MEMBERS[kind]}
    file: dict[str, Any] = {
        "kinds": kinds,
        "groups": {role: group for role, group in _GROUPS.items() if role in members},
        "instruments": {role: name for role, name in _INSTRUMENTS.items() if role in members},
    }
    for kind in kinds:
        file |= _STEP_KEYS[kind]
    return file


def _tree(kinds: list[str], settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Model LINE on engine ``fake``, its measurement file listing ``kinds``.

    Every member a periodic kind declares is named and wired, so the only stop
    a kind can meet is the solve its model's deck has.
    """
    model: dict[str, Any] = {
        "name": "LINE",
        "engine": "fake",
        "deck": _DECK,
        "wiring": [
            {"inputs": [{"address": "LQ:SP"}], "element": "Q1", "engine": {"attribute": "k1"}},
            {"inputs": [{"address": "LSX:SP"}], "element": "SX1", "engine": {"attribute": "k2"}},
            {
                "inputs": [{"address": "LCOR:H:SP"}],
                "element": "COR1",
                "engine": {"attribute": "kick_x"},
            },
            {
                "inputs": [{"address": "LCOR:V:SP"}],
                "element": "COR1",
                "engine": {"attribute": "kick_y"},
            },
            {
                "inputs": [{"address": "RF:SP"}],
                "element": "CAV",
                "engine": {"attribute": "frequency"},
            },
            {"reads": [{"address": "LBPM:X"}], "element": "BPM1", "engine": {"axis": "x"}},
            {"reads": [{"address": "LBPM:Y"}], "element": "BPM1", "engine": {"axis": "y"}},
            {"reads": [{"address": "LINE:TUNE:X"}], "engine": {"attribute": "tune", "axis": "x"}},
            {"reads": [{"address": "LINE:TUNE:Y"}], "engine": {"attribute": "tune", "axis": "y"}},
        ],
    }
    if settings is not None:
        model["settings"] = settings
    return {
        "records/places.yaml": [{"id": "LINE", "span": {"model": "LINE", "from_marker": "M0"}}],
        "records/devices.yaml": [
            {"id": "LINE/Q1", "class": "Quadrupole"},
            {"id": "LINE/SX1", "class": "Sextupole"},
            {"id": "LINE/COR1", "class": "HCorrector"},
            {"id": "LINE/CAV", "class": "AcceleratingCavity"},
            {"id": "LINE/BPM1", "class": "BeamPositionMonitor"},
        ],
        "records/channels.yaml": [
            {"id": "LQ:SP", "role": "setpoint", "on": {"device": "LINE/Q1"}},
            {"id": "LSX:SP", "role": "setpoint", "on": {"device": "LINE/SX1"}},
            {"id": "LCOR:H:SP", "role": "setpoint", "on": {"device": "LINE/COR1"}},
            {"id": "LCOR:V:SP", "role": "setpoint", "on": {"device": "LINE/COR1"}},
            {"id": "RF:SP", "role": "setpoint", "on": {"device": "LINE/CAV"}},
            {"id": "LBPM:X", "on": {"device": "LINE/BPM1"}},
            {"id": "LBPM:Y", "on": {"device": "LINE/BPM1"}},
            {"id": "LINE:TUNE:X", "on": {"place": "LINE"}},
            {"id": "LINE:TUNE:Y", "on": {"place": "LINE"}},
        ],
        "records/groups.yaml": [
            {"id": "LINE/BPM", "members": ["LINE/BPM1"]},
            {"id": "LINE/HCM", "members": ["LINE/COR1"]},
            {"id": "LINE/VCM", "members": ["LINE/COR1"]},
            {"id": "LINE/Q", "members": ["LINE/Q1"]},
            {"id": "LINE/SX", "members": ["LINE/SX1"]},
        ],
        source_tree.path("models"): [model],
        _MEASUREMENT: _measurement(kinds),
        _DECK: "a deck only the stub engine reads\n",
    }


def _build(root: Path, tree: dict[str, Any]) -> Any:
    facility = root / "facility"
    for rel, data in tree.items():
        path = facility / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        text = data if isinstance(data, str) else yaml.safe_dump(data, sort_keys=False)
        path.write_text(text, encoding="utf-8")
    return build(facility, project_name="demo")


def _line(document: Any) -> dict[str, Any]:
    return next(model for model in document["models"] if model["name"] == "LINE")


def _stops(root: Path, tree: dict[str, Any]) -> list[str]:
    try:
        _build(root, tree)
    except FacilityBuildError as stop:
        return [str(stop.format_message())]
    except ExceptionGroup as group:  # several stops at once
        return [str(stop.format_message()) for stop in group.exceptions]
    return []


@pytest.mark.parametrize("kind", PERIODIC_KINDS)
def test_a_periodic_kind_on_a_single_pass_deck_of_any_engine_stops(
    tmp_path: Path, register, kind: str
) -> None:
    register(_engine("single_pass"))
    assert _stops(tmp_path, _tree(["orm", kind])) == [
        f"facility: reference-missing: measurement LINE — kind {kind} needs a periodic solve; "
        f"model LINE solves single_pass; fix: remove {kind} from `kinds`; a single_pass model "
        "allows orm alone"
    ]


def test_the_single_pass_stop_reads_the_prepared_solve_not_the_pyat_settings(
    tmp_path: Path, register
) -> None:
    register(_engine("single_pass"))
    (stop,) = _stops(tmp_path, _tree(["trm"], settings={"fake": {"line": True}}))
    assert "kind trm needs a periodic solve; model LINE solves single_pass" in stop


@pytest.mark.parametrize("kind", PERIODIC_KINDS)
def test_a_periodic_kind_on_a_periodic_solve_of_any_engine_builds(
    tmp_path: Path, register, kind: str
) -> None:
    register(_engine("periodic"))
    document = _build(tmp_path, _tree(["orm", kind]))
    model = _line(document)
    assert model["periodic"] is True
    assert model["measurement"]["kinds"] == sorted(["orm", kind])


def test_a_periodic_solve_builds_even_where_pyat_words_say_single_pass(
    tmp_path: Path, register
) -> None:
    register(_engine("periodic"))
    tree = _tree(["trm"], settings={"pyat": {"solve": "single_pass"}})
    assert _line(_build(tmp_path, tree))["periodic"] is True
