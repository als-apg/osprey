"""Model inputs in the facility file: the ``inputs`` key and the build's refusals."""

from __future__ import annotations

import sys
import types
from importlib import metadata
from pathlib import Path
from typing import Any

import at
import pytest
import yaml

from osprey.simulation.engines import pyat as pyat_engine
from osprey_connectors.simulation.engines import ENGINE_GROUP
from osprey_facility.build import LATER_STAGES
from osprey_facility.compute import check_model_inputs, check_simulated_inputs
from osprey_facility.validate import StageReport, run_stages
from tests._builds import FRAMEWORK_CHECKS

CONSUMER = "fake_input_consumer_engine"
PLAIN = "fake_input_plain_engine"
ENGINE = {"attribute": "PolynomB", "index": 1}
REFUSED = "a refused input block"

#: Every input record describe_input saw, in call order.
DESCRIBED: list[dict[str, Any]] = []


def _like_pyat(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in vars(pyat_engine).items():
        if not key.startswith("__"):
            setattr(module, key, value)
    return module


def _describe_input(input_record: Any) -> None:
    DESCRIBED.append(dict(input_record))
    engine = input_record.get("engine")
    if isinstance(engine, dict) and engine.get("refuse"):
        raise ValueError(REFUSED)


def _take_inputs(*args: Any, **kwargs: Any) -> None:
    return None


@pytest.fixture(autouse=True)
def engines(monkeypatch: pytest.MonkeyPatch) -> None:
    """``pyat``; ``consumer``, pyat plus both input names; ``plain``, pyat without them."""
    consumer = _like_pyat(CONSUMER)
    consumer.describe_input = _describe_input
    consumer.take_inputs = _take_inputs
    plain = _like_pyat(PLAIN)
    for name in ("describe_input", "take_inputs"):
        if hasattr(plain, name):
            delattr(plain, name)
    monkeypatch.setitem(sys.modules, CONSUMER, consumer)
    monkeypatch.setitem(sys.modules, PLAIN, plain)
    found = metadata.EntryPoints(
        [
            metadata.EntryPoint(name="pyat", value=pyat_engine.__name__, group=ENGINE_GROUP),
            metadata.EntryPoint(name="consumer", value=CONSUMER, group=ENGINE_GROUP),
            metadata.EntryPoint(name="plain", value=PLAIN, group=ENGINE_GROUP),
        ]
    )

    real = metadata.entry_points

    def entry_points(**selection: Any) -> Any:
        if selection.get("group") == ENGINE_GROUP:
            return found
        return real(**selection)

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    DESCRIBED.clear()


def _save_deck(path: Path) -> None:
    lattice = at.Lattice(
        [
            at.Drift("D0", 1.0),
            at.Quadrupole("A", 0.2, 1.2),
            at.Drift("D1", 1.8),
            at.Quadrupole("B", 0.2, -0.4),
            at.Drift("D2", 0.5),
            at.Monitor("BPM1"),
        ],
        energy=3e9,
        particle="electron",
        periodicity=1,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    at.save_lattice(lattice, str(path))


def _model(
    name: str, engine: str, wiring: list[dict[str, Any]], inputs: list[Any] | None
) -> dict[str, Any]:
    model: dict[str, Any] = {
        "name": name,
        "engine": engine,
        "deck": f"simulation/decks/{name}.json",
    }
    model["wiring"] = wiring
    if inputs is not None:
        model["inputs"] = inputs
    return model


def _files(
    *,
    up_inputs: list[Any] | None = None,
    down_inputs: list[Any] | None = None,
    up_engine: str = "pyat",
    down_engine: str = "consumer",
) -> dict[str, Any]:
    """Two models: ``up`` wires UP:X and UP:Y, ``down`` wires DOWN:X; T:X is texture's."""
    devices = {"UP:X": "up/BPM1", "UP:Y": "up/BPM1", "DOWN:X": "down/BPM1"}
    channels = [
        {"id": address, "unit": "mm", "on": {"device": device}}
        for address, device in devices.items()
    ]
    channels.append({"id": "T:X", "unit": "mm"})
    reading = {"axis": "x"}
    up = _model(
        "up",
        up_engine,
        [
            {"reads": [{"address": "UP:X"}], "element": "BPM1", "engine": reading},
            {"reads": [{"address": "UP:Y"}], "element": "BPM1", "engine": {"axis": "y"}},
        ],
        up_inputs,
    )
    down = _model(
        "down",
        down_engine,
        [{"reads": [{"address": "DOWN:X"}], "element": "BPM1", "engine": reading}],
        down_inputs,
    )
    return {
        "records/devices.yaml": [{"id": "up/BPM1"}, {"id": "down/BPM1"}],
        "records/channels.yaml": channels,
        "simulation/models.yaml": [up, down],
    }


def _run(tmp_path: Path, files: dict[str, Any]) -> StageReport:
    root = tmp_path / "facility"
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    for model in files["simulation/models.yaml"]:
        _save_deck(root / model["deck"])
    return run_stages(root, project_name="p", later=LATER_STAGES, extra_checks=FRAMEWORK_CHECKS)


def _lines(result: StageReport) -> list[str]:
    return [error.format_message() for error in result.errors]


# --- accepted --------------------------------------------------------------------------


def test_a_two_model_facility_with_inputs_builds_and_carries_them(tmp_path: Path) -> None:
    inputs = [
        {"address": "UP:Y", "engine": {"role": "charge"}},
        {"address": "UP:X", "engine": {"role": "shot"}},
    ]
    result = _run(tmp_path, _files(down_inputs=inputs))
    assert result.ok, _lines(result)
    document = result.validated.document
    assert document is not None
    models = {model["name"]: model for model in document["models"]}
    assert models["down"]["inputs"] == inputs
    assert "inputs" not in models["up"]
    assert DESCRIBED == inputs


def test_an_input_may_be_a_channel_no_model_wires(tmp_path: Path) -> None:
    inputs = [{"address": "T:X", "engine": {"role": "permit"}}]
    result = _run(tmp_path, _files(down_inputs=inputs))
    assert result.ok, _lines(result)
    assert DESCRIBED == inputs
    document = result.validated.document
    assert check_simulated_inputs(document, ["down"]) == []


def test_a_facility_without_inputs_calls_no_input_hook(tmp_path: Path) -> None:
    result = _run(tmp_path, _files())
    assert result.ok, _lines(result)
    assert DESCRIBED == []
    assert all("inputs" not in model for model in result.validated.document["models"])


# --- refused ---------------------------------------------------------------------------


#: Per case: what the models file states, the build's one line, and the inputs the engine
#: was asked about, by address: those no other check stopped.
_REFUSED: dict[str, tuple[dict[str, Any], str, list[dict[str, Any]]]] = {
    "a-cycle": (
        {
            "up_engine": "consumer",
            "up_inputs": [{"address": "DOWN:X"}],
            "down_inputs": [{"address": "UP:X"}],
        },
        "facility: value-invalid: model down — inputs form a cycle: down reads `UP:X` of up; "
        "up reads `DOWN:X` of down; fix: drop one input of the cycle",
        [{"address": "DOWN:X"}, {"address": "UP:X"}],
    ),
    "an-address-that-is-no-channel": (
        {"down_inputs": [{"address": "NO:SUCH"}]},
        "facility: reference-missing: model down — input `NO:SUCH` is no channel of the "
        "facility; fix: name a channel of the facility that this model does not wire",
        [],
    ),
    "the-models-own-record": (
        {"down_inputs": [{"address": "DOWN:X"}]},
        "facility: value-invalid: model down — input `DOWN:X` is the model's own record; "
        "fix: drop the input; a model reads its own records directly",
        [],
    ),
    "a-duplicate-address": (
        {
            "down_inputs": [
                {"address": "UP:X", "engine": {"a": 1}},
                {"address": "UP:X", "engine": {"a": 2}},
            ]
        },
        "facility: value-invalid: model down — input `UP:X` is listed twice; "
        "fix: list each input address once",
        [{"address": "UP:X", "engine": {"a": 1}}],
    ),
    "an-engine-without-take-inputs": (
        {"down_engine": "plain", "down_inputs": [{"address": "UP:X"}]},
        "facility: engine-invalid: model down — input `UP:X`: engine plain has no take_inputs; "
        "fix: drop the inputs, or use an engine that takes inputs",
        [],
    ),
    "an-engine-block-the-engine-refuses": (
        {"down_inputs": [{"address": "UP:X", "engine": {"refuse": True}}]},
        f"facility: engine-invalid: model down — input `UP:X`: {REFUSED}; "
        "fix: correct the input's engine block in words engine consumer accepts",
        [{"address": "UP:X", "engine": {"refuse": True}}],
    ),
}


@pytest.mark.parametrize("case", _REFUSED)
def test_an_input_the_build_refuses(tmp_path: Path, case: str) -> None:
    stated, line, described = _REFUSED[case]

    assert _lines(_run(tmp_path, _files(**stated))) == [line]
    assert sorted(DESCRIBED, key=str) == described


def test_an_input_from_a_model_that_is_not_served_is_refused(tmp_path: Path) -> None:
    # The build takes an input another model wires: an input is no wiring, so no wiring conflict.
    result = _run(tmp_path, _files(down_inputs=[{"address": "UP:X"}]))
    assert result.ok, _lines(result)
    document = result.validated.document
    (error,) = check_simulated_inputs(document, ["down", "texture"])
    assert error.format_message() == (
        "facility: profile-invalid: model down — input `UP:X` is model up's, which is not "
        "simulated; fix: serve model up in `simulation.models`, or drop the input"
    )
    assert check_simulated_inputs(document, ["down", "up", "texture"]) == []
    assert check_simulated_inputs(document, ["up", "texture"]) == []


def test_the_check_runs_on_a_document_alone() -> None:
    document = {
        "models": [
            {"name": "up", "engine": "pyat", "wiring": [{"id": "up/A", "address": "A"}]},
            {"name": "down", "engine": "consumer", "inputs": [{"address": "B"}], "wiring": []},
        ]
    }
    (error,) = check_model_inputs(document)
    assert error.kind == "reference-missing"
    assert "`B`" in error.detail
