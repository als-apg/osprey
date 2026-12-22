"""The simulator view names the models a render runs simulated.

A view from a build before that word holds ``served_models.json`` and a
``served`` key on each model of ``variables.json``; either is refused with the
remedy, not read as a view that simulates nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from osprey_connectors.simulation.view import (
    ADDRESSES_FILE,
    ADDRESSES_SCHEMA,
    SIMULATED_MODELS_FILE,
    SIMULATED_MODELS_SCHEMA,
    VARIABLES_FILE,
    VARIABLES_SCHEMA,
    SimulatorView,
    ViewSchemaError,
)


def _variables(view_dir: Path, model: dict[str, object]) -> None:
    (view_dir / ADDRESSES_FILE).write_text(
        json.dumps({"schema": ADDRESSES_SCHEMA}), encoding="utf-8"
    )
    entry = {"name": "texture", "engine": "texture", "settings": {}, "deck": None, "wiring": []}
    document = {"schema": VARIABLES_SCHEMA, "models": [entry | model], "channels": []}
    (view_dir / VARIABLES_FILE).write_text(json.dumps(document), encoding="utf-8")


def test_the_simulated_models_are_read_from_simulated_models_json(tmp_path: Path) -> None:
    _variables(tmp_path, {"simulated": True})
    (tmp_path / SIMULATED_MODELS_FILE).write_text(
        json.dumps({"schema": SIMULATED_MODELS_SCHEMA, "models": ["texture"]}), encoding="utf-8"
    )

    view = SimulatorView.open(tmp_path)

    assert SIMULATED_MODELS_FILE == "simulated_models.json"
    assert SIMULATED_MODELS_SCHEMA == "osprey.facility.simulated_models/1"
    assert view.simulated() == ("texture",)
    assert view.model("texture").simulated is True


def test_a_view_holding_served_models_json_is_refused_naming_its_new_name(
    tmp_path: Path,
) -> None:
    (tmp_path / "served_models.json").write_text(
        json.dumps({"schema": "osprey.facility.served_models/1", "models": ["texture"]}),
        encoding="utf-8",
    )
    _variables(tmp_path, {"simulated": True})

    with pytest.raises(
        ViewSchemaError, match=r"served_models\.json, which is now simulated_models\.json"
    ):
        SimulatorView.open(tmp_path).simulated()


def test_a_model_stating_served_is_refused_naming_simulated(tmp_path: Path) -> None:
    _variables(tmp_path, {"served": True})

    with pytest.raises(ViewSchemaError, match=r"states `served`, which is now `simulated`"):
        SimulatorView.open(tmp_path).models()
