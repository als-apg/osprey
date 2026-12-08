"""The single-pass analyses' contract: names, tables, columns, and who may offer them."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from lattice_app.catalog import ANALYSES, DECK, SERVED, normalize_result
from lattice_app.config import BUILTIN_ENGINES, Model, Settings, load_settings

DECK_ANALYSES = ["optics", "chromaticity", "da", "footprint", "lma"]
NAN = math.nan


def _profile(**columns: list[Any]) -> dict[str, Any]:
    base = {
        "s": [0.0, 1.5, 3.0],
        "energy_mev": [2.5, 2.6, NAN],
        "size_x_m": [1e-3, 1.1e-3, NAN],
        "size_y_m": [1e-3, 0.9e-3, NAN],
        "size_z_m": [2e-3, 2e-3, NAN],
    }
    return {"tables": {"profile": {"columns": {**base, **columns}, "units": {"s": "m"}}}}


def _bpms(**columns: list[Any]) -> dict[str, Any]:
    base = {
        "s": [1.0, 2.0, 4.0],
        "bpm": ["BPM01", "BPM02", "BPM03"],
        "x_m": [1e-4, -2e-4, NAN],
        "y_m": [0.0, 3e-5, NAN],
        "phase_advance_deg": [0.0, 41.5, NAN],
    }
    return {"tables": {"bpms": {"columns": {**base, **columns}}}}


def test_the_ring_analyses_keep_their_order_and_the_single_pass_ones_follow() -> None:
    assert list(ANALYSES) == [*DECK_ANALYSES, "beam_profile", "bpm_readings"]
    assert {name for name, a in ANALYSES.items() if a.source == DECK} == set(DECK_ANALYSES)
    assert {name for name, a in ANALYSES.items() if a.source == SERVED} == {
        "beam_profile",
        "bpm_readings",
    }


def test_the_single_pass_contract() -> None:
    profile, bpms = ANALYSES["beam_profile"], ANALYSES["bpm_readings"]

    assert profile.label and bpms.label
    assert profile.settings == {} and bpms.settings == {}
    assert profile.tables == {"profile": ("s", "energy_mev", "size_x_m", "size_y_m", "size_z_m")}
    assert profile.labels == {}
    assert bpms.tables == {"bpms": ("s", "x_m", "y_m", "phase_advance_deg")}
    assert bpms.labels == {"bpms": ("bpm",)}
    assert bpms.columns("bpms") == ("s", "bpm", "x_m", "y_m", "phase_advance_deg")


def test_a_beam_profile_maps_nan_to_null_and_keeps_column_order() -> None:
    result = normalize_result(ANALYSES["beam_profile"], _profile())

    table = result["tables"]["profile"]
    assert list(table["columns"]) == ["s", "energy_mev", "size_x_m", "size_y_m", "size_z_m"]
    assert table["columns"]["energy_mev"] == [2.5, 2.6, None]
    assert table["columns"]["size_z_m"] == [2e-3, 2e-3, None]
    assert table["units"] == {"s": "m"}


def test_bpm_readings_keep_string_names_and_map_a_nan_phase_advance_to_null() -> None:
    result = normalize_result(ANALYSES["bpm_readings"], _bpms())

    columns = result["tables"]["bpms"]["columns"]
    assert list(columns) == ["s", "bpm", "x_m", "y_m", "phase_advance_deg"]
    assert columns["bpm"] == ["BPM01", "BPM02", "BPM03"]
    assert columns["phase_advance_deg"] == [0.0, 41.5, None]
    assert columns["x_m"] == [1e-4, -2e-4, None]


def test_a_label_column_with_a_missing_name_keeps_the_others() -> None:
    result = normalize_result(ANALYSES["bpm_readings"], _bpms(bpm=["BPM01", None, "BPM03"]))

    assert result["tables"]["bpms"]["columns"]["bpm"] == ["BPM01", None, "BPM03"]


def test_an_all_nan_phase_advance_is_all_null() -> None:
    result = normalize_result(ANALYSES["bpm_readings"], _bpms(phase_advance_deg=[NAN] * 3))

    assert result["tables"]["bpms"]["columns"]["phase_advance_deg"] == [None] * 3


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (_bpms(bpm=None), "column bpm of table bpms is not a list"),
        (
            {"tables": {"bpms": {"columns": {"s": [1.0], "x_m": [0.0], "y_m": [0.0]}}}},
            "table bpms lacks column bpm",
        ),
        (_bpms(x_m=["a", "b", "c"]), "column x_m of table bpms is not numeric"),
        (_bpms(bpm=["BPM01", "BPM02"]), "the columns of table bpms differ in length"),
        ({"tables": {}}, "the engine's output lacks table bpms"),
    ],
)
def test_bpm_readings_refuse_what_the_panel_cannot_plot(raw: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        normalize_result(ANALYSES["bpm_readings"], raw)


def test_a_beam_profile_refuses_a_missing_size_column() -> None:
    raw = _profile()
    del raw["tables"]["profile"]["columns"]["size_z_m"]

    with pytest.raises(ValueError, match="table profile lacks column size_z_m"):
        normalize_result(ANALYSES["beam_profile"], raw)


def test_a_ring_deck_model_is_offered_no_served_analysis(tmp_path: Path) -> None:
    [model] = load_settings({"models": [{"name": "sr", "deck": "sr.lte"}]}, tmp_path).models

    assert model.offered() == DECK_ANALYSES
    assert set(model.setups) == set(DECK_ANALYSES)


def test_a_configured_engine_cannot_claim_a_served_analysis(tmp_path: Path) -> None:
    config = {
        "engines": {"mine": {"command": ["run"], "analyses": ["optics", "bpm_readings"]}},
        "models": [{"name": "sr", "deck": "sr.lte", "engine": "mine"}],
    }

    with pytest.raises(ValueError, match="engines.mine.analyses names no analysis bpm_readings"):
        load_settings(config, tmp_path)


@pytest.mark.parametrize("where", ["top", "model"])
def test_an_analyses_block_cannot_name_a_served_analysis(tmp_path: Path, where: str) -> None:
    block = {"beam_profile": {"enabled": True}}
    model: dict[str, Any] = {"name": "sr", "deck": "sr.lte"}
    config: dict[str, Any] = {"models": [model]}
    if where == "top":
        config["analyses"] = block
    else:
        model["analyses"] = block

    with pytest.raises(ValueError, match="names no analysis beam_profile"):
        load_settings(config, tmp_path)


def test_a_deck_model_never_offers_a_served_setup_it_was_handed(tmp_path: Path) -> None:
    [model] = load_settings({"models": [{"name": "sr", "deck": "sr.lte"}]}, tmp_path).models
    planted = Model(
        name="sr",
        label="sr",
        deck=model.deck,
        engine=BUILTIN_ENGINES["pyat"],
        engine_settings={},
        energies_gev=(),
        setups={**model.setups, "bpm_readings": model.setups["optics"]},
    )

    assert "bpm_readings" not in planted.offered()


def test_the_state_lists_served_analyses_only_beside_a_served_model(tmp_path: Path) -> None:
    rings = load_settings({"models": [{"name": "sr", "deck": "sr.lte"}]}, tmp_path)
    [ring] = rings.models
    line = Model(
        name="linac",
        label="Linac",
        deck=ring.deck,
        engine=ring.engine,
        engine_settings={},
        energies_gev=(),
        setups={"bpm_readings": ring.setups["optics"], "optics": ring.setups["optics"]},
        served=True,
    )

    assert line.offered() == ["bpm_readings"]
    assert [a.name for a in rings.analyses()] == DECK_ANALYSES
    assert [a.name for a in Settings(models=(ring, line)).analyses()] == list(ANALYSES)
    assert [a.name for a in Settings(models=()).analyses()] == DECK_ANALYSES
