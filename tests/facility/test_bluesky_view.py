"""The Bluesky devices view: the facility's channels as the worker's device file.

``data/bluesky_devices.yml`` opens with ``schema: osprey.facility.bluesky_devices/2``
and holds one settable per setpoint (its readback the pair when the pair is
another channel), one readable per readback and one detector per device that
states ``acquire`` and ``results``; a channel whose role is ``none`` is no
device, and a device's name is its address, a detector's its device id. A
render carries the view when it runs a Bluesky lane.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from osprey.facility.views.bluesky import (
    BLUESKY_DEVICES_FILE,
    BLUESKY_DEVICES_SCHEMA,
    bluesky_configured,
    bluesky_document,
    write_bluesky_view,
)
from osprey.services.bluesky_bridge.devices._specs_from_file import (
    specs_from_file,
    validate_device_document,
)
from osprey_facility.build import build_facility
from osprey_facility.records import FacilityRecords
from tests._builds import FRAMEWORK_CHECKS
from tests._facility_file import FACILITY_V4
from tests.facility.test_cf_view_parity import load_golden, served_fingerprint_rows

if TYPE_CHECKING:
    from tests.facility.conftest import BuiltProject


def _channel(id_: str, role: str, pair: str | None = None) -> dict[str, Any]:
    channel: dict[str, Any] = {"id": id_, "role": role}
    if pair is not None:
        channel["pair"] = pair
    return channel


def _inputs(channels: list[dict[str, Any]], services: dict[str, Any] | None = None) -> Any:
    from osprey.facility.views import ViewInputs

    return ViewInputs(
        records=FacilityRecords({"channels": channels}),  # type: ignore[arg-type]
        rendered_config={"services": services or {}},
        facility_dir=Path("."),
        served=[],
    )


# --- the document ------------------------------------------------------------------


def test_a_setpoint_is_a_settable_reading_its_pair_back() -> None:
    document = bluesky_document(
        FacilityRecords(
            {"channels": [_channel("A:SP", "setpoint", "A:RB"), _channel("A:RB", "readback")]}
        )
    )

    assert document == {
        "settables": [{"name": "A:SP", "setpoint": "A:SP", "readback": "A:RB"}],
        "triggerables": [],
        "readables": [{"name": "A:RB", "pv": "A:RB"}],
        "triggered_readables": [],
    }


def test_a_setpoint_paired_with_itself_names_no_readback() -> None:
    document = bluesky_document(
        FacilityRecords({"channels": [_channel("A:SP", "setpoint", "A:SP")]})
    )

    assert document["settables"] == [{"name": "A:SP", "setpoint": "A:SP"}]


def test_a_further_setpoint_is_a_settable_reading_its_records_pair() -> None:
    document = bluesky_document(
        FacilityRecords(
            {
                "channels": [
                    _channel("A:SP", "setpoint", "A:RB"),
                    _channel("A:RB", "readback"),
                    _channel("RACK:SP", "setpoint", "RACK:SP"),
                ],
                "models": [{"name": "M", "wiring": [{"address": "A:SP", "also": ["RACK:SP"]}]}],
            }
        )
    )

    assert document["settables"] == [
        {"name": "A:SP", "setpoint": "A:SP", "readback": "A:RB"},
        {"name": "RACK:SP", "setpoint": "RACK:SP", "readback": "A:RB"},
    ]


def test_a_further_setpoint_settles_within_its_records_tolerance() -> None:
    document = bluesky_document(
        FacilityRecords(
            {
                "channels": [
                    {**_channel("A:SP", "setpoint", "A:RB"), "tolerance": {"absolute": 0.05}},
                    _channel("A:RB", "readback"),
                    _channel("RACK:SP", "setpoint", "RACK:SP"),
                ],
                "models": [{"name": "M", "wiring": [{"address": "A:SP", "also": ["RACK:SP"]}]}],
            }
        )
    )

    settables = {entry["name"]: entry for entry in document["settables"]}
    for name in ("A:SP", "RACK:SP"):
        assert settables[name]["settle_tolerance"] == 0.05
        assert settables[name]["readback"] == "A:RB"


def test_an_unpaired_readback_is_a_readable() -> None:
    document = bluesky_document(FacilityRecords({"channels": [_channel("T:01", "readback")]}))

    assert document == {
        "settables": [],
        "triggerables": [],
        "readables": [{"name": "T:01", "pv": "T:01"}],
        "triggered_readables": [],
    }


def test_a_channel_with_role_none_is_no_device() -> None:
    document = bluesky_document(FacilityRecords({"channels": [_channel("S:01", "none")]}))

    assert document == {
        "settables": [],
        "triggerables": [],
        "readables": [],
        "triggered_readables": [],
    }


def test_no_channel_is_an_empty_document() -> None:
    assert bluesky_document(FacilityRecords({"channels": []})) == {
        "settables": [],
        "triggerables": [],
        "readables": [],
        "triggered_readables": [],
    }


def test_a_seeded_readback_writes_its_motion_band_for_its_settable() -> None:
    readback = {
        **_channel("A:RB", "readback"),
        "simulation": {
            "noise": {"absolute": 0.001},
            "drift": {"amplitude": 0.005, "period_s": 600.0},
        },
    }
    document = bluesky_document(
        FacilityRecords(
            {
                "channels": [
                    _channel("A:SP", "setpoint", "A:RB"),
                    readback,
                    _channel("B:SP", "setpoint", "B:RB"),
                    {**_channel("B:RB", "readback"), "simulation": {"nominal": 1.0}},
                ]
            }
        )
    )

    first, second = document["settables"]
    assert first["motion_band"] == pytest.approx(0.005 + 6.0 * 0.001)
    assert "settle_tolerance" not in first
    assert "motion_band" not in second


def test_a_declared_tolerance_is_written_and_the_band_is_not() -> None:
    noisy = {"noise": {"absolute": 0.001}, "drift": {"amplitude": 0.005, "period_s": 600.0}}
    document = bluesky_document(
        FacilityRecords(
            {
                "channels": [
                    {**_channel("A:SP", "setpoint", "A:RB"), "tolerance": {"absolute": 0.05}},
                    {**_channel("A:RB", "readback"), "simulation": noisy},
                    {**_channel("B:SP", "setpoint", "B:RB"), "tolerance": {"relative": 1e-4}},
                    {**_channel("B:RB", "readback"), "simulation": noisy},
                ]
            }
        )
    )

    first, second = document["settables"]
    assert first["settle_tolerance"] == 0.05
    assert second["settle_tolerance"] == {"relative": 1e-4}
    assert "motion_band" not in first and "motion_band" not in second


def test_each_device_states_the_unit_its_channels_declare() -> None:
    """``unit`` is the unit of the column a device's name records -- a paired
    settable's readback, an unpaired one's setpoint, a readable's channel -- and
    ``setpoint_unit`` the paired setpoint's; a channel with no unit gives no key."""
    channels = [
        {**_channel("A:SP", "setpoint", "A:RB"), "unit": "u-a-sp"},
        {**_channel("A:RB", "readback"), "unit": "u-a-rb"},
        {**_channel("B:SP", "setpoint"), "unit": "u-b-sp"},
        {**_channel("C:RB", "readback"), "unit": "u-c-rb"},
        _channel("D:SP", "setpoint", "D:RB"),
        _channel("D:RB", "readback"),
        {**_channel("E:SP", "setpoint", "E:RB"), "unit": ""},
        _channel("E:RB", "readback"),
    ]
    unit = {channel["id"]: channel["unit"] for channel in channels if channel.get("unit")}

    document = bluesky_document(FacilityRecords({"channels": channels}))

    paired, unpaired, unitless, blank = document["settables"]
    assert (paired["unit"], paired["setpoint_unit"]) == (unit["A:RB"], unit["A:SP"])
    assert unpaired["unit"] == unit["B:SP"] and "setpoint_unit" not in unpaired
    assert "unit" not in unitless and "setpoint_unit" not in unitless
    assert "unit" not in blank and "setpoint_unit" not in blank
    readables = {entry["name"]: entry for entry in document["readables"]}
    assert readables["C:RB"]["unit"] == unit["C:RB"]
    assert readables["A:RB"]["unit"] == unit["A:RB"]
    assert "unit" not in readables["D:RB"] and "unit" not in readables["E:RB"]
    assert validate_device_document(document) == []


def _waveform(id_: str, shape: list[int]) -> dict[str, Any]:
    return {**_channel(id_, "readback"), "value_type": "waveform", "shape": shape}


def test_a_waveform_readable_states_its_shape() -> None:
    document = bluesky_document(
        FacilityRecords({"channels": [{**_waveform("W:TRACE", [500]), "unit": "A"}]})
    )

    assert document["readables"] == [
        {"name": "W:TRACE", "pv": "W:TRACE", "value_type": "waveform", "unit": "A", "shape": [500]}
    ]
    assert validate_device_document(document) == []


def test_a_readable_of_more_than_one_dimension_is_left_out_and_named_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = {
        "channels": [
            _waveform("CAM1:IMAGE", [4, 8]),
            _waveform("CAM2:IMAGE", [2, 2, 3]),
            _waveform("W:TRACE", [500]),
        ]
    }
    reported: set[str] = set()
    for render in ("one", "two"):
        write_bluesky_view(
            tmp_path / render, _rendered(doc, {"bluesky": {}}, "virtual_accelerator", reported)
        )

    err = capsys.readouterr().err
    summary = "2 readback channel(s) of more than one dimension are no plan device"
    assert err.count(summary) == 1
    assert "CAM1:IMAGE" in err and "CAM2:IMAGE" in err
    assert "W:TRACE" not in err
    readables = specs_from_file(tmp_path / "one" / BLUESKY_DEVICES_FILE).readables
    assert [(spec.name, spec.shape) for spec in readables] == [("W:TRACE", (500,))]


def test_a_channel_a_run_cannot_name_is_left_out_and_named_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = {
        "channels": [
            _channel("SR:MOT:01.VAL", "setpoint"),
            _channel("ES1/MCA01", "readback"),
            _channel("SR:MOT:02", "setpoint"),
        ]
    }
    reported: set[str] = set()
    for render in ("one", "two"):
        write_bluesky_view(
            tmp_path / render, _rendered(doc, {"bluesky": {}}, "virtual_accelerator", reported)
        )

    err = capsys.readouterr().err
    summary = "2 channel(s) whose address holds `.` or `/` are no plan device"
    assert err.count(summary) == 1
    assert "SR:MOT:01.VAL" in err and "ES1/MCA01" in err
    assert "SR:MOT:02" not in err
    specs = specs_from_file(tmp_path / "one" / BLUESKY_DEVICES_FILE)
    assert [spec.name for spec in specs.settables] == ["SR:MOT:02"]
    assert specs.readables == []


def test_a_setpoint_of_more_than_one_dimension_is_no_settable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = {
        "channels": [
            {**_channel("CAM1:MASK", "setpoint"), "value_type": "waveform", "shape": [4, 8]},
            _waveform("CAM1:IMAGE", [4, 8]),
            {**_channel("W:TABLE", "setpoint"), "value_type": "waveform", "shape": [500]},
        ]
    }
    reported: set[str] = set()
    for render in ("one", "two"):
        write_bluesky_view(
            tmp_path / render, _rendered(doc, {"bluesky": {}}, "virtual_accelerator", reported)
        )

    err = capsys.readouterr().err
    assert err.count("1 setpoint channel(s) of more than one dimension are no plan device") == 1
    assert err.count("1 readback channel(s) of more than one dimension are no plan device") == 1
    assert "CAM1:MASK" in err and "W:TABLE" not in err
    specs = specs_from_file(tmp_path / "one" / BLUESKY_DEVICES_FILE)
    assert [(s.name, s.shape) for s in specs.settables] == [("W:TABLE", (500,))]


def _table(id_: str, pair: str | None = None) -> dict[str, Any]:
    return {**_channel(id_, "setpoint", pair), "value_type": "waveform", "shape": [5]}


def test_a_waveform_settable_states_its_shape(tmp_path: Path) -> None:
    doc = {"channels": [{**_table("W:TABLE"), "unit": "A"}]}

    write_bluesky_view(tmp_path, _rendered(doc, {"bluesky": {}}, "virtual_accelerator", set()))

    specs = specs_from_file(tmp_path / BLUESKY_DEVICES_FILE)
    assert [(s.name, s.value_type, s.unit, s.shape) for s in specs.settables] == [
        ("W:TABLE", "waveform", "A", (5,))
    ]


def test_a_waveform_setpoint_whose_move_cannot_be_confirmed_is_named_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A waveform setpoint with a separate readback, or with an unconfirmed write,
    and a scalar setpoint whose readback is a waveform, are no plan device; a
    confirmed waveform setpoint that reads itself back stays one."""
    doc = {
        "channels": [
            _table("W:PAIRED:SP", "W:PAIRED:RB"),
            {**_channel("W:PAIRED:RB", "readback"), "value_type": "waveform", "shape": [5]},
            _table("W:UNCONFIRMED"),
            _table("W:CONFIRMED"),
            _channel("W:SCALAR:SP", "setpoint", "W:SCALAR:RB"),
            {**_channel("W:SCALAR:RB", "readback"), "value_type": "waveform", "shape": [5]},
        ],
        "limits": {
            "records": [
                {"address": "W:UNCONFIRMED", "writable": True, "confirm": False},
                {"address": "W:CONFIRMED", "writable": True},
            ]
        },
    }
    reported: set[str] = set()
    for render in ("one", "two"):
        write_bluesky_view(
            tmp_path / render, _rendered(doc, {"bluesky": {}}, "virtual_accelerator", reported)
        )

    err = capsys.readouterr().err
    summary = "3 setpoint channel(s) whose move cannot be confirmed are no plan device"
    assert err.count(summary) == 1
    assert "W:PAIRED:SP" in err and "W:UNCONFIRMED" in err and "W:SCALAR:SP" in err
    assert "W:CONFIRMED" not in err
    specs = specs_from_file(tmp_path / "one" / BLUESKY_DEVICES_FILE)
    assert [(s.name, s.shape) for s in specs.settables] == [("W:CONFIRMED", (5,))]
    assert sorted(r.name for r in specs.readables) == ["W:PAIRED:RB", "W:SCALAR:RB"]


def _toleranced(scenarios: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """A setpoint toleranced at 0.05 A, its readback noisy, and an untoleranced pair."""
    return {
        "channels": [
            {
                **_channel("A:SP", "setpoint", "A:RB"),
                "unit": "A",
                "tolerance": {"absolute": 0.05},
            },
            {
                **_channel("A:RB", "readback"),
                "unit": "A",
                "simulation": {"nominal": 1.0, "noise": {"absolute": 0.001}},
            },
            _channel("B:SP", "setpoint", "B:RB"),
            _channel("B:RB", "readback"),
            _channel("C:SP", "setpoint"),
        ],
        "scenarios": scenarios or [],
    }


def _rendered(
    doc: dict[str, Any], services: dict[str, Any], system: str, reported: set[str]
) -> Any:
    from osprey.facility.views import ViewInputs

    return ViewInputs(
        records=FacilityRecords(doc),  # type: ignore[arg-type]
        rendered_config={"services": services, "control_system": {"type": system}},
        facility_dir=Path("."),
        served=[],
        reported=reported,
    )


def test_a_live_lane_warns_once_with_the_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reported: set[str] = set()
    services = {"bluesky": {"settle_tolerance": 0.001}, "bluesky_va": {}}
    for render in ("one", "two"):
        root = tmp_path / render
        write_bluesky_view(root, _rendered(_toleranced(), services, "epics", reported))

    err = capsys.readouterr().err
    line = "2 setpoints declare no `tolerance`; on lane bluesky they settle within the floor 0.001"
    assert err.count(line) == 1
    assert "B:SP" in err and "C:SP" in err
    assert "bluesky_va" not in err


def test_a_further_setpoint_of_a_toleranced_record_is_not_warned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _toleranced()
    doc["channels"].append(_channel("RACK:SP", "setpoint"))
    doc["models"] = [{"name": "M", "wiring": [{"address": "A:SP", "also": ["RACK:SP"]}]}]
    services = {"bluesky": {"settle_tolerance": 0.001}}
    write_bluesky_view(tmp_path, _rendered(doc, services, "epics", set()))

    err = capsys.readouterr().err
    assert "2 setpoints declare no `tolerance`" in err
    assert "RACK:SP" not in err


def test_a_simulated_lane_does_not_warn(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_bluesky_view(
        tmp_path, _rendered(_toleranced(), {"bluesky": {}}, "virtual_accelerator", set())
    )

    assert "tolerance" not in capsys.readouterr().err


def test_a_scenario_beyond_tolerance_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scenarios = [
        {"name": "loud", "noise": {"A:RB": {"absolute": 0.01}}},
        {"name": "calm", "noise": {"A:RB": {"absolute": 0.005}}},
    ]
    write_bluesky_view(
        tmp_path,
        _rendered(_toleranced(scenarios), {"bluesky": {}}, "virtual_accelerator", set()),
    )

    err = capsys.readouterr().err
    assert (
        "scenario loud moves A:RB up to 0.06 A, beyond A:SP's tolerance 0.05 A; its moves time "
        "out while it is active"
    ) in err
    assert "scenario calm" not in err


def _restless(scenario: dict[str, Any]) -> dict[str, Any]:
    """:func:`_toleranced` with ``A:RB``'s own noise beyond the tolerance, at place ``P``."""
    doc = _toleranced([{"name": "quiet", **scenario}])
    doc["places"] = [{"id": "P"}]
    readback = doc["channels"][1]
    readback["simulation"]["noise"] = {"absolute": 0.01}
    readback["on"] = {"place": "P"}
    return doc


@pytest.mark.parametrize(
    ("still", "warned"),
    [
        pytest.param("all", False, id="all"),
        pytest.param([{"place": "P"}], False, id="selection-naming-the-readback"),
        pytest.param(["A:RB"], False, id="the-readback"),
        pytest.param(["B:RB"], True, id="another-channel"),
        pytest.param(None, True, id="no-still"),
    ],
)
def test_a_scenario_that_stills_the_readback_does_not_warn(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    still: str | list[Any] | None,
    warned: bool,
) -> None:
    scenario = {} if still is None else {"still": still}
    write_bluesky_view(
        tmp_path,
        _rendered(_restless(scenario), {"bluesky": {}}, "virtual_accelerator", set()),
    )

    line = (
        "scenario quiet moves A:RB up to 0.06 A, beyond A:SP's tolerance 0.05 A; its moves time "
        "out while it is active"
    )
    assert (line in capsys.readouterr().err) is warned


# --- the file ----------------------------------------------------------------------


def test_the_file_opens_with_its_schema_and_loads_in_full(tmp_path: Path) -> None:
    inputs = _inputs([_channel("A:SP", "setpoint", "A:RB"), _channel("A:RB", "readback")])

    written = write_bluesky_view(tmp_path, inputs)

    target = tmp_path / BLUESKY_DEVICES_FILE
    assert written == [target]
    text = target.read_text(encoding="utf-8")
    assert text.split("\n", 1)[0] == f"schema: {BLUESKY_DEVICES_SCHEMA}"
    assert "change the channels under facility/" in text
    assert "osprey build" in text
    loaded = yaml.safe_load(text)
    assert validate_device_document(loaded) == []
    found = specs_from_file(target)
    settables, readables = found.settables, found.readables
    assert [(s.name, s.setpoint_pv, s.readback_pv) for s in settables] == [("A:SP", "A:SP", "A:RB")]
    assert [(r.name, r.read_pv) for r in readables] == [("A:RB", "A:RB")]


def test_the_view_carries_a_triggerable_command(tmp_path: Path) -> None:
    command, status = "ES1:DET:01:ACQUIRE:SP", "ES1:DET:01:STATUS"
    inputs = _inputs(
        [
            {
                **_channel(command, "setpoint", status),
                "command": True,
                "timeout_s": 5.0,
                "value_type": "bool",
            },
            {**_channel(status, "readback"), "value_type": "bool", "idle": "FALSE"},
            _channel("ES1:STOP:SP", "setpoint"),
        ]
    )

    write_bluesky_view(tmp_path, inputs)

    found = specs_from_file(tmp_path / BLUESKY_DEVICES_FILE)
    assert [(t.name, t.command, t.status, t.idle, t.timeout_s) for t in found.triggerables] == [
        (command, command, status, "FALSE", 5.0)
    ]
    assert [spec.name for spec in found.settables] == ["ES1:STOP:SP"]
    assert [spec.name for spec in found.readables] == [status]


#: A detector: its acquire command, the command's status and two results.
_ACQUIRE, _BUSY = "ES1:DET:ACQ:SP", "ES1:DET:STATUS"
_COUNTS, _SPECTRUM = "ES1:DET:COUNTS:RB", "ES1:DET:SPECTRUM:WAVEFORM"


def _detector_records() -> FacilityRecords:
    on = {"device": "ES1-MCA01"}
    return FacilityRecords(
        {
            "devices": [
                {"id": "ES1-MCA01", "acquire": _ACQUIRE, "results": [_COUNTS, _SPECTRUM]},
                {"id": "ES1-OTHER"},
            ],
            "channels": [
                {
                    **_channel(_ACQUIRE, "setpoint", _BUSY),
                    "command": True,
                    "timeout_s": 5.0,
                    "value_type": "bool",
                    "on": on,
                },
                {**_channel(_BUSY, "readback"), "value_type": "bool", "idle": "FALSE", "on": on},
                {**_channel(_COUNTS, "readback"), "unit": "counts", "on": on},
                {**_waveform(_SPECTRUM, [1024]), "on": on},
            ],
        }
    )


def test_a_detector_is_named_by_its_device_and_carries_its_act_and_results() -> None:
    document = bluesky_document(_detector_records())

    (detector,) = document["triggered_readables"]
    assert detector["name"] == "ES1-MCA01"
    assert {key: detector[key] for key in ("command", "status", "idle", "timeout_s")} == {
        "command": _ACQUIRE,
        "status": _BUSY,
        "idle": "FALSE",
        "timeout_s": 5.0,
    }
    assert [result["pv"] for result in detector["results"]] == [_COUNTS, _SPECTRUM]
    assert detector["results"][0]["unit"] == "counts"
    assert validate_device_document(document) == []


def test_the_acquire_command_is_no_device_of_its_own() -> None:
    document = bluesky_document(_detector_records())

    assert document["settables"] == []
    assert document["triggerables"] == []


def test_a_result_stays_a_readable_of_its_own() -> None:
    document = bluesky_document(_detector_records())

    assert [entry["name"] for entry in document["readables"]] == [_BUSY, _COUNTS, _SPECTRUM]


def test_a_waveform_result_carries_its_shape() -> None:
    (detector,) = bluesky_document(_detector_records())["triggered_readables"]

    assert detector["results"][1] == {"pv": _SPECTRUM, "value_type": "waveform", "shape": [1024]}


def test_a_setpoint_started_by_a_command_is_a_positioner(tmp_path: Path) -> None:
    from osprey.channel_roster import RosterResult, RosterSource, RosterSourceKind, channel_record
    from osprey_connectors.command import CommandAct

    command, status = "ES1:STAGE:MOVE:SP", "ES1:STAGE:STATUS:MOVE"
    channels = [
        {**_channel(command, "setpoint", status), "command": True, "timeout_s": 10.0},
        {**_channel(status, "readback"), "idle": "DONE"},
        {**_channel("ES1:STAGE:POS:SP", "setpoint", "ES1:STAGE:POS:RB"), "started_by": command},
        _channel("ES1:STAGE:POS:RB", "readback"),
    ]
    inputs = _inputs(channels)

    write_bluesky_view(tmp_path, inputs)

    found = specs_from_file(tmp_path / BLUESKY_DEVICES_FILE)
    (positioner,) = found.settables
    source = RosterSource(kind=RosterSourceKind.FACILITY, path=tmp_path, spelled="facility")
    records = [channel_record(c, source, inputs.records) for c in inputs.records.of_kind("channel")]
    completion = RosterResult(records=tuple(records), source=source).completion(command)
    assert completion is not None
    assert positioner.name == "ES1:STAGE:POS:SP"
    assert positioner.started_by == CommandAct(
        completion.command, completion.status, completion.idle, completion.timeout_s
    )
    assert found.triggerables == []


def test_the_file_is_world_readable(tmp_path: Path) -> None:
    write_bluesky_view(tmp_path, _inputs([_channel("T:01", "readback")]))

    assert (tmp_path / BLUESKY_DEVICES_FILE).stat().st_mode & 0o044 == 0o044


def test_the_file_is_the_same_bytes_on_every_write(tmp_path: Path) -> None:
    inputs = _inputs([_channel("A:SP", "setpoint", "A:RB"), _channel("A:RB", "readback")])
    write_bluesky_view(tmp_path / "one", inputs)
    write_bluesky_view(tmp_path / "two", inputs)

    assert (tmp_path / "one" / BLUESKY_DEVICES_FILE).read_bytes() == (
        tmp_path / "two" / BLUESKY_DEVICES_FILE
    ).read_bytes()


# --- when a render carries it --------------------------------------------------------


@pytest.mark.parametrize("lane", ["bluesky", "bluesky_va", "bluesky_live", "bluesky_standin"])
def test_a_render_running_a_bluesky_lane_carries_the_view(lane: str) -> None:
    assert bluesky_configured(_inputs([], {lane: {"path": "./services/bluesky"}})) is True


@pytest.mark.parametrize("services", [{}, {"postgresql": {"path": "x"}}, {"bluesky": None}])
def test_a_render_without_a_bluesky_lane_does_not(services: dict[str, Any]) -> None:
    assert bluesky_configured(_inputs([], services)) is False


def test_the_view_is_registered() -> None:
    from osprey.facility.views import VIEWS

    (view,) = [view for view in VIEWS if view.name == "bluesky"]
    assert view.path == "."
    assert view.written_when(_inputs([], {})) == (False, "services.bluesky")


def test_a_build_names_the_omitted_view_once_over_all_its_renders(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from osprey.facility import views
    from osprey.facility.views.outputs import render_facility_outputs

    (view,) = [view for view in views.VIEWS if view.name == "bluesky"]
    monkeypatch.setattr(views, "VIEWS", (view,))
    reported: set[str] = set()
    for name in ("deployment", "compose"):
        render_dir = tmp_path / name
        render_dir.mkdir()
        render_facility_outputs(
            render_dir,
            {"schema": FACILITY_V4, "channels": []},
            {"services": {}},
            tmp_path / "facility",
            omitted_reported=reported,
        )

    err = capsys.readouterr().err
    assert err.count("view bluesky not written: services.bluesky") == 1


@pytest.mark.slow
def test_the_shared_build_names_the_omitted_view_once_over_its_renders(
    built_demo: BuiltProject,
) -> None:
    """A real build hands every render one ``omitted_reported`` set.

    Most of the shared build's renders run no Bluesky lane, so each of them
    omits the view, and the build names it once.
    """
    without = [
        render
        for render in built_demo.outputs
        if f"data/{BLUESKY_DEVICES_FILE}" not in render.files
    ]

    assert len(without) > 1
    assert built_demo.output.count("view bluesky not written: services.bluesky") == 1


# --- the demo ----------------------------------------------------------------------


@pytest.mark.slow
def test_the_demo_view_holds_every_setpoint_and_readback(
    built_demo: BuiltProject,
) -> None:
    rows = served_fingerprint_rows() + load_golden("demo_fingerprint_additions.json")["rows"]
    setpoints = sorted(row["address"] for row in rows if row["role"] == "setpoint")
    readbacks = sorted(row["address"] for row in rows if row["role"] == "readback")
    assert len(setpoints) == 681

    found = specs_from_file(built_demo.build_dir / "data" / BLUESKY_DEVICES_FILE)
    settables, readables = found.settables, found.readables

    # A command with a completion signal is a triggerable, not a settable;
    # its status stays a readable. A command a positioner starts or stops its
    # move with is that positioner's, one a detector acquires with is that
    # detector's, and none is a device.
    started = {spec.started_by.command for spec in settables if spec.started_by is not None}
    stopped = {spec.stopped_by for spec in settables if spec.stopped_by is not None}
    assert started == {"ES1:MOT:STAGE:01:MOVE:SP"}
    assert stopped == {"ES1:MOT:STAGE:01:STOP:SP"}
    (detector,) = found.detectors
    assert (detector.name, detector.command) == ("ES1-MCA01", "ES1:DET:MCA:01:ACQUIRE:SP")
    devices = sorted(spec.name for spec in (*settables, *found.triggerables))
    assert devices == sorted(set(setpoints) - started - stopped - {detector.command})
    assert {spec.status for spec in (*found.triggerables, detector)} <= set(readbacks)
    assert {result.read_pv for result in detector.results} <= set(readbacks)
    assert sorted(spec.name for spec in readables) == readbacks
    assert all(spec.name == spec.setpoint_pv for spec in settables)
    assert all(spec.name == spec.read_pv for spec in readables)


@pytest.mark.slow
def test_the_demo_view_states_each_waveform_as_an_array_of_its_length(
    built_demo: BuiltProject,
) -> None:
    readables = specs_from_file(built_demo.build_dir / "data" / BLUESKY_DEVICES_FILE).readables

    shaped = {spec.name: spec.shape for spec in readables if spec.shape is not None}
    assert shaped == {
        "ES1:DET:MCA:01:SPECTRUM:WAVEFORM": (1024,),
        "SR:MAG:SEPTUM:01:CURRENT:WAVEFORM": (500,),
    }


#: The SHA-256 of the example facility's device document, JSON-dumped.
EXAMPLE_DEVICES_DIGEST = "5f53b5a139bee589b38217b02f432ded15f82681f3e2d68d85032ed1adab8c5a"


@pytest.mark.slow
def test_the_example_device_document_is_unchanged(tmp_path: Path) -> None:
    """The example facility's device document has the digest it had before a
    channel's unit and settle tolerance came to be read off its roster record.

    A change to the example's devices retakes the digest, and says why.
    """
    example = Path(__file__).resolve().parents[2] / "src/osprey/templates/facilities/example"
    facility_dir = tmp_path / "data" / "facility"
    shutil.copytree(example, facility_dir)
    document = build_facility(facility_dir, project_name="example", extra_checks=FRAMEWORK_CHECKS)

    devices = bluesky_document(FacilityRecords(document))

    digest = hashlib.sha256(json.dumps(devices).encode("utf-8")).hexdigest()
    assert digest == EXAMPLE_DEVICES_DIGEST


_WRITE_PLANS_DOC = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "source"
    / "how-to"
    / "bluesky"
    / "write-plans.rst"
)


def _documented_device_file() -> dict[str, Any]:
    """The ``bluesky_devices.yml`` example the plan-writing guide shows."""
    lines = _WRITE_PLANS_DOC.read_text(encoding="utf-8").splitlines()
    start = lines.index("   # build/data/bluesky_devices.yml")
    block: list[str] = []
    for line in lines[start:]:
        if line and not line.startswith("   "):
            break
        block.append(line[3:])
    return yaml.safe_load("\n".join(block))


@pytest.mark.slow
def test_the_guide_shows_devices_as_the_demo_build_writes_them(
    built_demo: BuiltProject,
) -> None:
    """Every device the guide shows, and every key it shows on one, is the build's."""
    documented = _documented_device_file()
    built = yaml.safe_load((built_demo.build_dir / "data" / BLUESKY_DEVICES_FILE).read_text())

    assert documented["schema"] == built["schema"]
    for kind in ("settables", "triggerables", "readables", "triggered_readables"):
        by_name = {device["name"]: device for device in built[kind]}
        assert bool(documented[kind]) == bool(built[kind]), kind
        for device in documented[kind]:
            emitted = by_name[device["name"]]
            assert {key: emitted.get(key) for key in device} == device
