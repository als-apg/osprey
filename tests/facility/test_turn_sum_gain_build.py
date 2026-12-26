"""A monitor's sum gain and a turn record's calibration through the facility build.

The turn-by-turn fixture is built as ``osprey facility validate`` builds it,
with one scenario or one wiring change on top: a scenario may state a ``gain``
on a monitor's turn-sum record and nothing else there, and a turn-by-turn
record may state no ``calibration``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from osprey_connectors.simulation.engines import record_addresses
from osprey_facility import source_tree
from osprey_facility.errors import FacilityBuildError
from tests.facility._turn_by_turn_fixture import (
    RING,
    TURN_SUM,
    TURN_X,
    UNEVEN,
    build_turn_by_turn,
    turn_by_turn_tree,
)

SUM_1, SUM_2 = TURN_SUM["BPM01"], TURN_SUM["BPM02"]


def test_a_scenario_states_a_gain_on_each_monitors_sum_record(tmp_path: Path) -> None:
    channels = {SUM_1: {"gain": 0.93}, SUM_2: {"gain": 1.08}}

    document = build_turn_by_turn(turn_by_turn_tree(tmp_path, channels))

    (scenario,) = [s for s in document["scenarios"] if s["name"] == UNEVEN]
    assert scenario["errors"] == {"channels": channels}


@pytest.mark.parametrize(
    ("address", "field"),
    [
        pytest.param(SUM_1, "offset", id="sum-record-carries-no-other-field"),
        pytest.param(TURN_X["BPM01"], "gain", id="position-array-carries-no-gain"),
    ],
)
def test_a_field_the_record_does_not_carry_is_refused(
    tmp_path: Path, address: str, field: str
) -> None:
    with pytest.raises(FacilityBuildError) as caught:
        build_turn_by_turn(turn_by_turn_tree(tmp_path, {address: {field: 1.1}}))

    text = str(caught.value)
    assert f"`errors.channels.{address}.{field}` is not an error field of {address}" in text


def test_a_sum_gain_off_its_range_stops_the_build(tmp_path: Path) -> None:
    with pytest.raises(FacilityBuildError) as caught:
        build_turn_by_turn(turn_by_turn_tree(tmp_path, {SUM_1: {"gain": 0.0}}))

    assert f"`errors.channels.{SUM_1}.gain`" in str(caught.value)
    assert "below its range" in str(caught.value)


def test_a_calibration_on_a_turn_array_stops_the_build(tmp_path: Path) -> None:
    facility_dir = turn_by_turn_tree(tmp_path)
    models = yaml.safe_load((facility_dir / source_tree.path("models")).read_text())
    (ring,) = [model for model in models if model["name"] == RING]
    (record,) = [entry for entry in ring["wiring"] if SUM_1 in record_addresses(entry)]
    record["calibration"] = {"curve": {"linear": {"gain": 2.0, "offset": 0.0}}}
    (facility_dir / source_tree.path("models")).write_text(yaml.safe_dump(models, sort_keys=False))

    with pytest.raises(FacilityBuildError) as caught:
        build_turn_by_turn(facility_dir)

    text = str(caught.value)
    assert f"{SUM_1}: signal turn_sum states a calibration" in text
    assert "error `gain`" in text
