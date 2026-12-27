"""A scenario's archiver events, checked at build time.

Each event of an ``archiver`` entry has a known shape, that shape's keys,
exactly one position key, a number wherever one is read, a window fraction
from 0 to 1 in ``at`` and ``until``, a ``width`` greater than 0, a readable
``at_time`` and ``at_when``, a ``to`` the channel holds, and a shape other
than ``step`` only on a ``float`` channel. A malformed event stops the build
with one line naming the scenario file and the channel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from osprey_facility.build import build_facility
from osprey_facility.errors import FacilityBuildError
from osprey_facility.scenarios import check_scenario_events
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._synthetic_trees import plain_tree, write_tree

CHANNELS = [
    {"id": "SR:X", "value_type": "float"},
    {"id": "SR:ON", "value_type": "bool", "options": ["OFF", "ON"]},
    {"id": "SR:N", "value_type": "int"},
    {"id": "SR:W", "value_type": "waveform", "shape": [2]},
]

_HEAD = "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 of channel"


def _document(*events: Any, channel: str = "SR:X") -> dict[str, Any]:
    archiver = [{"channel": channel, "events": list(events)}]
    return {"channels": CHANNELS, "scenarios": [{"name": "warm", "archiver": archiver}]}


def _line(document: dict[str, Any]) -> str:
    (error,) = check_scenario_events(document)
    return error.format_message()


@pytest.mark.parametrize(
    ("event", "channel", "line"),
    [
        (
            {"shape": "wave", "at": 0.5, "to": 1.0},
            "SR:X",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:X has shape 'wave', not one of `burst`, `loss`, `ramp`, `spike`, "
            "`step`; fix: write `shape` as one of `burst`, `loss`, `ramp`, `spike`, `step`",
        ),
        (
            {"shape": "spike", "at": 0.5, "amplitude": 1.0},
            "SR:X",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:X lacks `width`; fix: give the `spike` event `width`",
        ),
        (
            {"shape": "ramp", "at": 0.2, "to": 1.0},
            "SR:X",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:X lacks `until`; fix: give the `ramp` event `until`",
        ),
        (
            {"shape": "step", "to": 1.0},
            "SR:X",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:X states 0 position keys; fix: state exactly one of `at`, "
            "`at_offset`, `at_time`, `at_when`",
        ),
        (
            {"shape": "step", "at": 0.5, "at_offset": -60, "to": 1.0},
            "SR:X",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:X states 2 position keys (`at`, `at_offset`); fix: state exactly "
            "one of `at`, `at_offset`, `at_time`, `at_when`",
        ),
        (
            {"shape": "ramp", "at_time": "08:00:00", "until": 0.5, "to": 1.0},
            "SR:X",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:X places a `ramp` by `at_time`; fix: place the `ramp` by `at` with "
            "`until`, or by `at_offset` with `until_offset`",
        ),
        (
            {"shape": "spike", "at_offset": -60, "amplitude": "big", "width": 5},
            "SR:X",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:X has `amplitude` 'big', not a number; fix: write `amplitude` as "
            "a number",
        ),
        (
            {"shape": "ramp", "at": 0.2, "until": 0.4, "to": 1.0},
            "SR:ON",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:ON is a `ramp` on a bool channel; fix: use a `step` event, or "
            "move the event to a float channel",
        ),
        (
            {
                "shape": "burst",
                "at_offset": -60,
                "amplitude": 1e-7,
                "decay_s": 5,
                "tail_share": 0.1,
            },
            "SR:X",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:X states `tail_share` without the rest of its tail; fix: state "
            "`tail_share`, `tail_decay_s` together, or neither",
        ),
        (
            {"shape": "burst", "at_offset": -60, "amplitude": 1e-7, "decay_s": 0},
            "SR:X",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:X has `decay_s` 0, not greater than 0; fix: write `decay_s` as a "
            "number greater than 0",
        ),
        (
            {
                "shape": "burst",
                "at_offset": -60,
                "amplitude": 1e-7,
                "decay_s": 5,
                "tail_share": 1.5,
                "tail_decay_s": 30,
            },
            "SR:X",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:X has `tail_share` 1.5, not between 0 and 1; fix: write "
            "`tail_share` as the slow tail's fraction of the amplitude, above 0 and below 1",
        ),
        (
            {"shape": "loss", "at_offset": -60, "amount": -18.0},
            "SR:X",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:X has `amount` -18.0, not greater than 0; fix: write `amount` as a "
            "number greater than 0",
        ),
        (
            {"shape": "loss", "at_offset": -60, "amount": 5.0},
            "SR:ON",
            "facility: value-invalid: scenario warm — simulation/scenarios/warm.yaml `archiver` event 1 "
            "of channel SR:ON is a `loss` on a bool channel; fix: use a `step` event, or "
            "move the event to a float channel",
        ),
    ],
    ids=[
        "unknown-shape",
        "missing-key",
        "missing-until",
        "no-position",
        "two-positions",
        "ramp-at-time",
        "not-a-number",
        "ramp-on-bool",
        "burst-half-tail",
        "burst-zero-decay",
        "burst-tail-share",
        "loss-negative",
        "loss-on-bool",
    ],
)
def test_a_malformed_event_stops_naming_the_file_and_the_channel(
    event: dict[str, Any], channel: str, line: str
) -> None:
    assert _line(_document(event, channel=channel)) == line


@pytest.mark.parametrize(
    ("event", "channel", "line"),
    [
        (
            {"shape": "step", "at": 1.5, "to": 1.0},
            "SR:X",
            f"{_HEAD} SR:X has `at` 1.5, outside 0 to 1; fix: write `at` as a window "
            "fraction from 0 to 1",
        ),
        (
            {"shape": "ramp", "at": 0.2, "until": -0.1, "to": 1.0},
            "SR:X",
            f"{_HEAD} SR:X has `until` -0.1, outside 0 to 1; fix: write `until` as a window "
            "fraction from 0 to 1",
        ),
        (
            {"shape": "spike", "at": 0.5, "amplitude": 1.0, "width": 0},
            "SR:X",
            f"{_HEAD} SR:X has `width` 0, not greater than 0; fix: write `width` as a number "
            "greater than 0",
        ),
        (
            {"shape": "step", "at": 0.5, "to": "MAYBE"},
            "SR:ON",
            f"{_HEAD} SR:ON has `to` 'MAYBE', value 'MAYBE' is not a valid bool: label not in "
            "['OFF', 'ON']; fix: write `to` as a value the bool channel holds",
        ),
        (
            {"shape": "step", "at": 0.5, "to": 2.5},
            "SR:N",
            f"{_HEAD} SR:N has `to` 2.5, value 2.5 is not a valid int: expected an int or an "
            "integral float; fix: write `to` as a value the int channel holds",
        ),
        (
            {"shape": "step", "at": 0.5, "to": [1.0, 2.0, 3.0]},
            "SR:W",
            f"{_HEAD} SR:W has `to` [1.0, 2.0, 3.0], "
            "value [1.0, 2.0, 3.0] is not a valid waveform: expected 2 values for shape [2]; "
            "fix: write `to` as a value the waveform channel holds",
        ),
        (
            {"shape": "ramp", "at": 0.2, "until": 0.4, "to": "high"},
            "SR:X",
            f"{_HEAD} SR:X has `to` 'high', value 'high' is not a valid float: expected a "
            "finite int or float; fix: write `to` as a value the float channel holds",
        ),
        (
            {"shape": "step", "at_time": "25:00", "to": 1.0},
            "SR:X",
            f"{_HEAD} SR:X has `at_time` '25:00', not an HH:MM[:SS] time of day; fix: write "
            "`at_time` as HH:MM:SS",
        ),
        (
            {"shape": "step", "at_when": {"days_ago": "1", "time": "08:00"}, "to": 1.0},
            "SR:X",
            f"{_HEAD} SR:X has `at_when` {{'days_ago': '1', 'time': '08:00'}}, not "
            "{days_ago: <int>, time: HH:MM[:SS]}; fix: write `at_when` as {days_ago: <int>, "
            "time: HH:MM:SS}",
        ),
        (
            {
                "shape": "spike",
                "at_when": {"days_ago": 1, "time": "noon"},
                "amplitude": 1,
                "width": 2,
            },
            "SR:X",
            f"{_HEAD} SR:X has `at_when` {{'days_ago': 1, 'time': 'noon'}}, not "
            "{days_ago: <int>, time: HH:MM[:SS]}; fix: write `at_when` as {days_ago: <int>, "
            "time: HH:MM:SS}",
        ),
        (
            {"shape": "step", "at_when": {"days_ago": -1, "time": "08:00"}, "to": 1.0},
            "SR:X",
            f"{_HEAD} SR:X has `at_when` {{'days_ago': -1, 'time': '08:00'}}; days_ago must be "
            "a non-negative integer; fix: write `days_ago` as 0 or more",
        ),
        (
            {"shape": "step", "at_time": "08:00:00+02:00", "to": 1.0},
            "SR:X",
            f"{_HEAD} SR:X has `at_time` '08:00:00+02:00'; time is local time and must not "
            "carry a timezone offset; fix: write `at_time` as HH:MM:SS without an offset",
        ),
        (
            {"shape": "step", "at_when": {"days_ago": 1, "time": "08:00Z"}, "to": 1.0},
            "SR:X",
            f"{_HEAD} SR:X has `at_when` {{'days_ago': 1, 'time': '08:00Z'}}; time is local "
            "time and must not carry a timezone offset; fix: write `at_when.time` as HH:MM:SS "
            "without an offset",
        ),
    ],
    ids=[
        "at-outside-window",
        "until-outside-window",
        "width-not-positive",
        "to-not-a-label",
        "to-not-an-int",
        "to-wrong-shape",
        "to-not-a-float",
        "at-time-unreadable",
        "at-when-days-not-int",
        "at-when-time-unreadable",
        "at-when-days-negative",
        "at-time-offset",
        "at-when-time-offset",
    ],
)
def test_an_event_value_out_of_its_rule_stops(
    event: dict[str, Any], channel: str, line: str
) -> None:
    assert _line(_document(event, channel=channel)) == line


def test_a_step_to_values_each_channel_type_holds_passes() -> None:
    document = _document({"shape": "step", "at": 0.5, "to": 3}, channel="SR:N")
    document["scenarios"][0]["archiver"].append(
        {"channel": "SR:W", "events": [{"shape": "step", "at": 0.5, "to": [1.0, 2.0]}]}
    )
    assert check_scenario_events(document) == []


@pytest.mark.parametrize(
    ("event", "channel"),
    [
        pytest.param(
            {"shape": "step", "at_offset": -60, "to": "ON"}, "SR:ON", id="label-on-a-bool-channel"
        ),
        pytest.param(
            {"shape": "wave"}, "SR:NOPE", id="unknown-channel-left-to-the-reference-check"
        ),
    ],
)
def test_an_event_with_nothing_to_refuse_passes(event: dict[str, Any], channel: str) -> None:
    assert check_scenario_events(_document(event, channel=channel)) == []


def test_well_formed_events_of_every_shape_pass() -> None:
    events = [
        {"shape": "step", "at": 0.1, "to": 2.0},
        {"shape": "ramp", "at_offset": -600, "until_offset": -60, "to": 3},
        {"shape": "spike", "at_time": "14:32:08", "amplitude": -5.0, "width": 30},
        {
            "shape": "spike",
            "at_when": {"days_ago": 1, "time": "03:20:00"},
            "amplitude": 1,
            "width": 2,
        },
        {"shape": "burst", "at_time": "14:32:08", "amplitude": 1.5e-7, "decay_s": 5},
        {
            "shape": "burst",
            "at_when": {"days_ago": 1, "time": "14:32:08"},
            "amplitude": 1.5e-7,
            "decay_s": 5,
            "tail_share": 0.1,
            "tail_decay_s": 25,
        },
        {"shape": "loss", "at_when": {"days_ago": 1, "time": "14:32:08"}, "amount": 18.0},
    ]
    assert check_scenario_events(_document(*events)) == []


def test_the_stops_follow_scenario_entry_and_event_order() -> None:
    document = _document({"shape": "wave"}, {"shape": "step", "to": 1.0})
    assert [e.detail.split(" of channel")[0] for e in check_scenario_events(document)] == [
        "simulation/scenarios/warm.yaml `archiver` event 1",
        "simulation/scenarios/warm.yaml `archiver` event 2",
    ]


def test_the_build_stops_on_a_malformed_event(tmp_path: Path) -> None:
    tree = plain_tree()
    tree["simulation/scenarios/warm.yaml"] = {
        "archiver": [{"channel": "BPM1:X", "events": [{"shape": "wave", "at": 0.5}]}]
    }

    with pytest.raises(FacilityBuildError) as caught:
        build_facility(
            write_tree(tmp_path / "facility", tree),
            project_name="demo",
            extra_checks=FRAMEWORK_CHECKS,
        )

    assert caught.value.kind == "value-invalid"
    assert (
        "simulation/scenarios/warm.yaml `archiver` event 1 of channel BPM1:X" in caught.value.detail
    )


def test_the_shipped_scenarios_build_with_no_stop(built_demo: Any) -> None:
    facility = built_demo.facility
    assert any(s.get("archiver") for s in facility["scenarios"])
    assert check_scenario_events(facility) == []
