"""The demo's scenarios, and scenario errors through the build."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from osprey.facility.views.outputs import render_facility_outputs
from osprey_connectors.simulation.envelope import active_envelopes
from osprey_connectors.simulation.state import STILL_SCENARIO
from osprey_connectors.simulation.view import SimulatorView
from osprey_facility import STILL_ALL
from osprey_facility.build import build_facility
from osprey_facility.errors import FacilityBuildError
from osprey_facility.scenarios import _value_errors
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._synthetic_trees import plain_tree, write_tree

REPO_ROOT = Path(__file__).resolve().parents[2]
FACILITY = REPO_ROOT / "src/osprey/templates/facilities/example"


def _scenario(name: str) -> dict[str, Any]:
    return yaml.safe_load(
        (FACILITY / "simulation" / "scenarios" / f"{name}.yaml").read_text(encoding="utf-8")
    )


def test_an_unplaned_monitor_error_lands_on_both_readings() -> None:
    errors = _scenario("bpm-polarity")["errors"]["channels"]
    assert errors == {
        "SR:DIAG:BPM:17:POSITION:X": {"polarity": -1},
        "SR:DIAG:BPM:17:POSITION:Y": {"polarity": -1},
    }


def test_a_corrector_gain_is_its_setpoint_calibration() -> None:
    errors = _scenario("orm-dual-error")["errors"]["channels"]
    assert errors["SR:MAG:HCM:01:CURRENT:SP"] == {"cal_factor": 0.5}


def test_the_demo_build_carries_every_scenario_verbatim(built_demo: Any) -> None:
    built = {s["name"]: s for s in built_demo.facility["scenarios"]}
    for path in sorted((FACILITY / "simulation" / "scenarios").glob("*.yaml")):
        source = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert built[path.stem] == {"name": path.stem, **source}


# --- a Tango address --------------------------------------------------------------

#: A monitor reading whose address holds ``/``, as a Tango attribute does.
TANGO = "sr/d-bpm/1/x"


def test_a_tango_address_error_round_trips(tmp_path: Path) -> None:
    tree = plain_tree()
    tree["records/channels.yaml"].append({"id": TANGO, "on": {"device": "SR/BPM1"}})
    tree["simulation/models.yaml"] = [
        {
            "name": "optics",
            "engine": "pyat",
            "wiring": [
                {"inputs": [{"address": "Q1:SP"}], "element": "Q1"},
                {"reads": [{"address": TANGO}], "element": "BPM1", "engine": {"axis": "x"}},
            ],
        }
    ]
    errors = {
        "channels": {TANGO: {"offset": 1.0e-4}},
        "devices": {"SR/BPM1": {"roll": 0.01}},
    }
    tree["simulation/scenarios/tango.yaml"] = {
        "errors": errors,
        "channel_faults": {"stuck": ["Q1:SP"]},
    }

    document = build_facility(
        write_tree(tmp_path / "facility", tree), project_name="demo", extra_checks=FRAMEWORK_CHECKS
    )

    assert [s["errors"] for s in document["scenarios"]] == [errors]


# --- the still sentinel -----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "authored"),
    [("hush", {"still": STILL_ALL}), (STILL_SCENARIO, None)],
    ids=["authored", "built-in"],
)
def test_the_still_value_the_build_accepts_renders_the_trees_float_channels(
    tmp_path: Path, name: str, authored: dict[str, Any] | None
) -> None:
    tree = plain_tree()
    if authored is not None:
        tree[f"simulation/scenarios/{name}.yaml"] = authored
    facility_dir = write_tree(tmp_path / "facility", tree)
    document = build_facility(facility_dir, project_name="demo", extra_checks=FRAMEWORK_CHECKS)

    render_dir = tmp_path / "render"
    render_dir.mkdir()
    render_facility_outputs(render_dir, document, {}, facility_dir)

    view = SimulatorView.open(render_dir / "data" / "simulator")
    hush = {str(s["name"]): s for s in view.scenarios()}[name]
    floats = [a for a in view.channels() if view.channel(a).value_type == "float"]
    assert floats
    assert list(hush["still"]) == floats
    seeds = {address: {"start": 1.0, "noise": {"absolute": 0.1}} for address in floats}
    assert set(active_envelopes(seeds, {name: hush}, [name]).values()) == {0.0}


def test_a_still_value_other_than_the_sentinel_stops_the_build(tmp_path: Path) -> None:
    tree = plain_tree()
    tree["simulation/scenarios/hush.yaml"] = {"still": STILL_ALL.upper()}

    with pytest.raises(FacilityBuildError) as caught:
        build_facility(
            write_tree(tmp_path / "facility", tree),
            project_name="demo",
            extra_checks=FRAMEWORK_CHECKS,
        )

    assert "neither `all` nor a list of addresses and selections" in str(caught.value)


# --- stop lines carry every digit -------------------------------------------------


def test_an_override_off_its_band_prints_every_digit_it_carries(tmp_path: Path) -> None:
    tree = plain_tree()
    tree["limits.yaml"] = {
        "records": [{"address": "Q1:SP", "min_value": 0.0, "max_value": 1.2345678}]
    }
    tree["simulation/scenarios/warm.yaml"] = {"overrides": {"Q1:SP": 1.23456789}}

    with pytest.raises(FacilityBuildError) as caught:
        build_facility(
            write_tree(tmp_path / "facility", tree),
            project_name="demo",
            extra_checks=FRAMEWORK_CHECKS,
        )

    assert "`overrides.Q1:SP` 1.23456789 lies above `max_value` 1.2345678" in str(caught.value)


def test_an_error_value_off_its_range_prints_every_digit_it_carries() -> None:
    error = SimpleNamespace(options=None, value_range=(0.0, 0.123456789))

    errors = list(
        _value_errors("warm", ["simulation/scenarios/warm.yaml"], "offset", 0.1234567891, error)
    )

    assert [(error.detail, error.remedy) for error in errors] == [
        (
            "`offset` 0.1234567891 lies above its range [0, 0.123456789]",
            "write a value inside [0, 0.123456789]",
        )
    ]
