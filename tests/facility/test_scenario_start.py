"""The start set is stated in the deployment's config, never in a scenario.

``simulation.default_scenarios`` (a list for every simulator instance, or a
mapping of ``va`` and ``standin`` to each one's list) is the one producer of
the start set, also for a deployment that mounts a machine root. The build
derives nothing from the facility; it checks a stated value against the
scenarios the facility has.

A scenario that still states ``start`` or ``start_on`` is refused, naming the
scenario to list under ``simulation.default_scenarios``. Neither is a slot of
the schema, the version 5 floor included.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.facility.settings import fill_facility_settings
from osprey.simulation import DEFAULT_SCENARIOS_KEY
from osprey_facility import source_tree
from osprey_facility.records import FacilityRecords
from osprey_facility.schema._generate import OUTPUT_DIR as GENERATED
from osprey_facility.schema._generated.core import Scenario
from osprey_facility.sources import slot_names

CHANNELS: list[dict[str, Any]] = [{"id": "B:SP", "role": "setpoint"}, {"id": "A:RB"}]

SCENARIOS = {"channels": CHANNELS, "scenarios": [{"name": "warm"}, {"name": "cold"}]}


def _fill(
    tmp_path: Path, profile: dict[str, Any], *, content_dir: Path | None = None
) -> dict[str, Any]:
    facility_dir = tmp_path / "facility"
    facility_dir.mkdir(exist_ok=True)
    return fill_facility_settings(
        FacilityRecords(SCENARIOS),
        facility_dir,
        tmp_path,
        {},
        profile,
        None,
        content_dir=content_dir,
    )


# --- the schema -------------------------------------------------------------------


@pytest.mark.parametrize("key", ["start", "start_on"])
def test_a_start_mark_is_no_scenario_slot(key: str) -> None:
    floor = json.loads((GENERATED / "facility-5.schema.json").read_text(encoding="utf-8"))

    assert key not in slot_names("Scenario")
    assert key not in Scenario.model_fields
    assert key not in floor["$defs"]["Scenario"]["properties"]


# --- the profile is the one producer ------------------------------------------------


def test_nothing_is_derived_when_the_profile_states_no_start_set(tmp_path: Path) -> None:
    assert DEFAULT_SCENARIOS_KEY not in _fill(tmp_path, {})


@pytest.mark.parametrize(
    "stated",
    [["warm"], [], {"va": ["warm"], "standin": ["cold"]}, {"standin": ["cold"]}, None],
    ids=["list", "empty", "per-target", "standin-only", "null"],
)
def test_a_stated_start_set_of_known_scenarios_passes(tmp_path: Path, stated: Any) -> None:
    assert _fill(tmp_path, {DEFAULT_SCENARIOS_KEY: stated}) == {}


@pytest.mark.parametrize(
    "stated",
    [["warm"], {"va": ["warm"], "standin": ["cold"]}],
    ids=["list", "per-target"],
)
def test_a_mounted_machine_root_takes_the_stated_start_set(tmp_path: Path, stated: Any) -> None:
    content = tmp_path / "deployment" / "facility"
    content.mkdir(parents=True)

    assert _fill(tmp_path, {DEFAULT_SCENARIOS_KEY: stated}, content_dir=content) == {}


@pytest.mark.parametrize(
    "stated",
    [["warm", "hot"], {"standin": ["hot"]}],
    ids=["list", "per-target"],
)
def test_a_start_set_naming_no_scenario_is_refused(tmp_path: Path, stated: Any) -> None:
    from osprey_facility.errors import FacilityBuildError

    with pytest.raises(FacilityBuildError) as stop:
        _fill(tmp_path, {DEFAULT_SCENARIOS_KEY: stated})

    assert stop.value.kind == "profile-invalid"
    assert stop.value.record_id == DEFAULT_SCENARIOS_KEY
    assert "`hot`" in stop.value.detail


# --- a scenario that still marks itself -----------------------------------------------


def _validated(tmp_path: Path, scenario: dict[str, Any]):
    from osprey_facility.validate import run_stages
    from tests._builds import FRAMEWORK_CHECKS

    root = tmp_path / "facility"
    for rel, data in {
        source_tree.path("channels"): [{"id": "A:RB"}],
        source_tree.keyed_file("scenarios", "warm"): scenario,
    }.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return run_stages(root, project_name="proj", extra_checks=FRAMEWORK_CHECKS)


@pytest.mark.parametrize(
    ("scenario", "key", "remedy"),
    [
        ({"start": True}, "start", "list `warm` under `simulation.default_scenarios`"),
        ({"start": False}, "start", "list `warm` under `simulation.default_scenarios`"),
        (
            {"start_on": ["standin"]},
            "start_on",
            "list `warm` under `simulation.default_scenarios.standin`",
        ),
        (
            {"start_on": ["va", "standin"]},
            "start_on",
            "list `warm` under `simulation.default_scenarios.va` and "
            "`simulation.default_scenarios.standin`",
        ),
        ({"start_on": "standin"}, "start_on", "list `warm` under `simulation.default_scenarios`"),
    ],
    ids=["start-true", "start-false", "start-on-one", "start-on-both", "start-on-malformed"],
)
def test_a_scenario_stating_a_start_mark_is_refused_naming_the_start_set(
    tmp_path: Path, scenario: dict[str, Any], key: str, remedy: str
) -> None:
    report = _validated(tmp_path, scenario)

    assert not report.ok
    rel = source_tree.keyed_file("scenarios", "warm")
    errors = [error for error in report.errors if f"`{key}`" in error.detail]
    assert [(error.kind, error.record_kind) for error in errors] == [("source-invalid", "path")]
    (error,) = errors
    assert error.record_id == f"scenarios.0.{key}"
    assert error.detail == (
        f"`{key}` is no scenario key: the start set is `simulation.default_scenarios`"
    )
    assert error.remedy == f"remove `{key}` from {rel} and {remedy} in the deployment's profile"


def test_a_scenario_without_a_mark_validates(tmp_path: Path) -> None:
    assert _validated(tmp_path, {"description": "Warm."}).ok
