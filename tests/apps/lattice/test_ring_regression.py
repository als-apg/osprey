"""A ring keeps exactly what the Lattice app offers it, and what pyAT answers on it.

The example facility's periodic models are ``BR`` and ``SR``. With no ``models``
key the app offers every served pyAT deck of the render (``load_settings``);
``tests/fixtures/ring_baseline/lattice.json`` holds what the demo render offered
each ring and what pyAT computed for every offered analysis, recorded at the
phase base. The current tree must reproduce it: the offered analyses exactly,
the results within the bands below.

A ring's analyses or results changing is a regression of the single-pass work,
never a reason to re-record the baseline.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from tests._builds import BuiltProject

BASELINE = Path(__file__).resolve().parents[2] / "fixtures" / "ring_baseline" / "lattice.json"

#: The example facility's periodic models.
RINGS = ("BR", "SR")

#: Settings small enough for a test, the same for every ring; the catalog's
#: defaults are a physicist's.
QUICK: dict[str, dict[str, Any]] = {
    "chromaticity": {"dp_min_pct": -1.0, "dp_max_pct": 1.0, "n_steps": 5},
    "da": {"nturns": 16, "n_angles": 3, "amp_max_mm": 20.0, "n_bisect": 4},
    "footprint": {"n_amp": 2, "x_max_mm": 2.0, "y_max_mm": 1.0, "n_half": 32},
    "lma": {"nturns": 16, "n_refpts": 2, "dp_max_pct": 3.0, "n_bisect": 4},
}

#: How far a computed number may sit from the baseline. Optics are closed-form;
#: tracking answers are bisections, so they may differ by one bisection step
#: (``amp_max / 2**n_bisect``) on another platform's floating point.
BANDS: dict[str, tuple[float, float]] = {
    "optics": (1e-6, 1e-9),
    "chromaticity": (1e-6, 1e-9),
    "footprint": (1e-4, 1e-6),
    "da": (1e-6, QUICK["da"]["amp_max_mm"] / 2 ** QUICK["da"]["n_bisect"]),
    "lma": (1e-6, QUICK["lma"]["dp_max_pct"] / 2 ** QUICK["lma"]["n_bisect"]),
}


def _summary(values: list[Any]) -> dict[str, Any]:
    if any(isinstance(value, str) for value in values):
        joined = "\n".join(str(value) for value in values).encode("utf-8")
        return {"n": len(values), "sha256": hashlib.sha256(joined).hexdigest()}
    numbers = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return {
        "n": len(values),
        "finite": len(numbers),
        "min": min(numbers) if numbers else None,
        "max": max(numbers) if numbers else None,
        "mean": math.fsum(numbers) / len(numbers) if numbers else None,
    }


def ring_snapshot(render: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """What the app offers each ring of *render*, and what pyAT answers on it.

    Args:
        render: The render directory, the one holding ``config.yml``.
        monkeypatch: Points the app at the render.

    Returns:
        ``{model: {"offered": [...], "results": {analysis: {"scalars": ...,
        "tables": {table: {column: summary}}}}}}`` for every ring.
    """
    from lattice_app.catalog import ANALYSES, JOB_SCHEMA, normalize_result
    from lattice_app.config import load_settings
    from lattice_app.engines import pyat

    monkeypatch.setenv("OSPREY_CONFIG", str(render / "config.yml"))
    settings = load_settings({}, render)
    snapshot: dict[str, Any] = {}
    for name in RINGS:
        model = settings.model(name)
        assert model is not None, f"the app offers no model {name}"
        offered = model.offered()
        results: dict[str, Any] = {}
        for analysis in offered:
            job = {
                "schema": JOB_SCHEMA,
                "analysis": analysis,
                "model": name,
                "deck": str(model.deck),
                "energy_gev": None,
                "settings": {**model.setups[analysis].settings, **QUICK.get(analysis, {})},
                "engine": model.engine.name,
                "engine_settings": dict(model.engine_settings),
            }
            result = normalize_result(ANALYSES[analysis], pyat.ANALYSES[analysis](job))
            results[analysis] = {
                "scalars": {
                    key: value
                    for key, value in sorted(result["scalars"].items())
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                },
                "tables": {
                    table: {
                        column: _summary(values)
                        for column, values in sorted(body["columns"].items())
                    }
                    for table, body in sorted(result["tables"].items())
                },
            }
        snapshot[name] = {
            "engine": model.engine.name,
            "offered": offered,
            "results": results,
        }
    return snapshot


def _close(now: Any, then: Any, band: tuple[float, float], where: str) -> None:
    if isinstance(then, dict):
        assert isinstance(now, dict) and sorted(now) == sorted(then), where
        for key in then:
            _close(now[key], then[key], band, f"{where}.{key}")
    elif isinstance(then, float):
        assert now == pytest.approx(then, rel=band[0], abs=band[1]), where
    else:
        assert now == then, where


@pytest.fixture(scope="module")
def baseline() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(BASELINE.read_text(encoding="utf-8"))
    return document


@pytest.fixture(scope="module")
def current(built_demo: BuiltProject) -> dict[str, Any]:
    pytest.importorskip("at")
    with pytest.MonkeyPatch.context() as monkeypatch:
        return ring_snapshot(built_demo.build_dir, monkeypatch)


def test_the_baseline_records_both_rings(baseline: dict[str, Any]) -> None:
    assert sorted(baseline["models"]) == sorted(RINGS)
    assert baseline["quick"] == QUICK


@pytest.mark.parametrize("ring", RINGS)
def test_a_ring_is_offered_the_analyses_it_was(
    ring: str, baseline: dict[str, Any], current: dict[str, Any]
) -> None:
    then = baseline["models"][ring]
    assert current[ring]["engine"] == then["engine"]
    assert current[ring]["offered"] == then["offered"]


@pytest.mark.parametrize("ring", RINGS)
def test_a_rings_pyat_results_stay_within_their_bands(
    ring: str, baseline: dict[str, Any], current: dict[str, Any]
) -> None:
    then = baseline["models"][ring]["results"]
    now = current[ring]["results"]
    assert sorted(now) == sorted(then)
    for analysis, result in then.items():
        _close(now[analysis], result, BANDS[analysis], f"{ring}.{analysis}")
