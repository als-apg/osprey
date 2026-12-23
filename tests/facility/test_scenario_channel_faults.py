"""A scenario's ``channel_faults``: keyed by the fault word, each listing addresses and selections.

The tree holds one quadrupole at place SR with a setpoint/readback pair, one
BPM at SR in group bpms, and one quadrupole readback at LINE. Each refusal is held to
its stage, its detail and the remedy that tells the author what to write.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_facility.errors import FacilityBuildError
from osprey_facility.records import FacilityRecords
from osprey_facility.scenario_channels import channel_faults
from osprey_facility.validate import StageReport, run_stages
from tests._builds import FRAMEWORK_CHECKS

PLACES = [{"id": "SR"}, {"id": "LINE"}]
DEVICES = [
    {"id": "SR/Q1", "class": "Quadrupole", "place": "SR"},
    {"id": "SR/BPM1", "class": "BeamPositionMonitor", "place": "SR"},
    {"id": "LINE/Q2", "class": "Quadrupole", "place": "LINE"},
]
CHANNELS = [
    {
        "id": "Q1:SP",
        "role": "setpoint",
        "pair": "Q1:RB",
        "signal": "current_setpoint",
        "on": {"device": "SR/Q1"},
    },
    {"id": "Q1:RB", "signal": "current_readback", "on": {"device": "SR/Q1"}},
    {"id": "BPM1:X", "signal": "position_x_readback", "on": {"device": "SR/BPM1"}},
    {"id": "Q2:RB", "signal": "current_readback", "on": {"device": "LINE/Q2"}},
]
GROUPS = [{"id": "bpms", "members": ["SR/BPM1"]}]


def _files(scenario: dict[str, Any]) -> dict[str, Any]:
    return {
        "records/places.yaml": PLACES,
        "records/devices.yaml": DEVICES,
        "records/channels.yaml": CHANNELS,
        "records/groups.yaml": GROUPS,
        "simulation/scenarios/s.yaml": scenario,
    }


def _run(tmp_path: Path, scenario: dict[str, Any]) -> StageReport:
    root = tmp_path / "facility"
    for rel, data in _files(scenario).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return run_stages(root, project_name="my proj", extra_checks=FRAMEWORK_CHECKS)


def _stop(tmp_path: Path, scenario: dict[str, Any], stage: str) -> FacilityBuildError:
    report = _run(tmp_path, scenario)
    lines = [error.format_message() for error in report.errors]
    assert report.failed == stage, lines
    assert len(report.errors) == 1, lines
    return report.errors[0]


def _document(tmp_path: Path, scenario: dict[str, Any]) -> dict[str, Any]:
    report = _run(tmp_path, scenario)
    assert report.ok, [error.format_message() for error in report.errors]
    from osprey_facility.build import build_facility

    return build_facility(
        tmp_path / "facility", project_name="my proj", extra_checks=FRAMEWORK_CHECKS
    )


# --- what resolves -----------------------------------------------------------------------


def test_each_word_resolves_its_addresses_and_selections(tmp_path: Path) -> None:
    scenario = {
        "channel_faults": {
            "unreachable": [{"place": "LINE"}],
            "stuck": ["Q1:SP"],
            "frozen": [{"group": "bpms", "signal": "position_x_readback"}],
            "disconnected": [{"place": "SR", "signal": "current_readback"}],
        }
    }
    document = _document(tmp_path, scenario)
    (stated,) = [s for s in document["scenarios"] if s["name"] == "s"]

    assert channel_faults(FacilityRecords(document), stated) == {
        "BPM1:X": "frozen",
        "Q2:RB": "unreachable",
        "Q1:RB": "disconnected",
        "Q1:SP": "stuck",
    }


def test_unreachable_takes_a_channel_of_any_role(tmp_path: Path) -> None:
    report = _run(tmp_path, {"channel_faults": {"unreachable": [{"place": "SR"}]}})
    assert report.ok, [error.format_message() for error in report.errors]


# --- the old spellings -------------------------------------------------------------------


def test_the_address_keyed_form_is_refused_naming_the_word_keyed_one(tmp_path: Path) -> None:
    stop = _stop(tmp_path, {"channel_faults": {"Q1:SP": "stuck"}}, "schema")

    assert stop.kind == "source-invalid"
    assert "keyed by address" in stop.detail
    assert "`stuck: [Q1:SP]`" in stop.remedy


def test_stopped_servers_is_refused_naming_unreachable(tmp_path: Path) -> None:
    stop = _stop(tmp_path, {"stopped_servers": ["sim-SR"]}, "schema")

    assert stop.kind == "source-invalid"
    assert "`stopped_servers`" in stop.detail
    assert "`channel_faults.unreachable`" in stop.remedy
    assert "{place: <place>}" in stop.remedy


# --- refusals ----------------------------------------------------------------------------


def test_an_unknown_word_is_refused_with_the_words(tmp_path: Path) -> None:
    stop = _stop(tmp_path, {"channel_faults": {"offline": ["Q1:RB"]}}, "records")

    assert stop.detail == "`channel_faults.offline` is no channel fault"
    assert stop.remedy == "use one of `stuck`, `frozen`, `disconnected`, `unreachable`"


def test_a_word_holding_one_address_is_refused_as_not_a_list(tmp_path: Path) -> None:
    stop = _stop(tmp_path, {"channel_faults": {"stuck": "Q1:SP"}}, "records")

    assert stop.detail == "`channel_faults.stuck` is 'Q1:SP', not a list"
    assert stop.remedy == "write `stuck: [Q1:SP]`, listing addresses and selections"


def test_a_word_that_lists_no_channel_is_refused(tmp_path: Path) -> None:
    stop = _stop(tmp_path, {"channel_faults": {"frozen": []}}, "records")

    assert stop.detail == "`channel_faults.frozen` lists no channel"
    assert stop.remedy == "list the channels it faults, or remove `channel_faults.frozen`"


def test_a_selection_that_matches_nothing_is_refused(tmp_path: Path) -> None:
    entry = {"place": "LINE", "signal": "current_setpoint"}
    stop = _stop(tmp_path, {"channel_faults": {"stuck": [entry]}}, "records")

    assert stop.detail == f"`channel_faults.stuck` selection {entry!r} matches no channel"
    assert stop.remedy == "correct the selection, or remove it from `channel_faults.stuck`"


def test_a_channel_two_words_reach_is_refused(tmp_path: Path) -> None:
    scenario = {"channel_faults": {"frozen": [{"group": "bpms"}], "disconnected": ["BPM1:X"]}}
    stop = _stop(tmp_path, scenario, "records")

    assert stop.detail == (
        "`channel_faults.frozen` and `channel_faults.disconnected` both reach BPM1:X"
    )
    assert stop.remedy == "fault BPM1:X under one word"


def test_a_selection_that_names_a_model_is_refused(tmp_path: Path) -> None:
    entry = {"model": "SR", "signal": "current_setpoint"}
    stop = _stop(tmp_path, {"channel_faults": {"stuck": [entry]}}, "records")

    assert stop.detail == f"`channel_faults.stuck` selection {entry!r} names a model"
    assert "`place: <place>` or `group: <group>` in place of `model`" in stop.remedy


def test_a_selection_of_neither_place_nor_group_is_refused(tmp_path: Path) -> None:
    entry = {"signal": "current_setpoint"}
    stop = _stop(tmp_path, {"channel_faults": {"stuck": [entry]}}, "records")

    assert (
        stop.detail
        == f"`channel_faults.stuck` selection {entry!r} names neither a place nor a group"
    )
    assert stop.remedy == "name the place or the group whose channels it selects"


@pytest.mark.parametrize(
    ("entry", "address", "role"),
    [
        ("Q1:RB", "Q1:RB", "readback"),
        ({"place": "SR", "signal": "current_readback"}, "Q1:RB", "readback"),
    ],
    ids=["address", "selection"],
)
def test_a_word_on_a_role_it_does_not_fault_is_refused(
    tmp_path: Path, entry: Any, address: str, role: str
) -> None:
    stop = _stop(tmp_path, {"channel_faults": {"stuck": [entry]}}, "records")

    assert address in stop.detail and f"is a {role} channel" in stop.detail
    assert stop.remedy == (
        "`stuck` faults a setpoint, `frozen` a reading, `disconnected` and `unreachable` any "
        "channel"
    )


def test_a_selection_names_records_of_the_file(tmp_path: Path) -> None:
    stop = _stop(tmp_path, {"channel_faults": {"stuck": [{"place": "GONE"}]}}, "references")

    assert stop.kind == "reference-missing"
    assert "`channel_faults.stuck` names place GONE" in stop.format_message()


def test_an_address_names_a_channel_of_the_file(tmp_path: Path) -> None:
    stop = _stop(tmp_path, {"channel_faults": {"stuck": ["GONE"]}}, "references")

    assert "`channel_faults.stuck` names channel GONE" in stop.format_message()


# --- still -------------------------------------------------------------------------------


def test_still_takes_a_selection_by_group(tmp_path: Path) -> None:
    report = _run(tmp_path, {"still": [{"group": "bpms"}]})
    assert report.ok, [error.format_message() for error in report.errors]


def test_a_still_selection_that_names_a_model_is_refused(tmp_path: Path) -> None:
    entry = {"model": "SR", "signal": "current_readback"}
    stop = _stop(tmp_path, {"still": [entry]}, "records")

    assert stop.detail == f"`still` selection {entry!r} names a model"
    assert "in place of `model`" in stop.remedy
