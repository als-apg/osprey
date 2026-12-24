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


@pytest.mark.parametrize(
    ("faults", "detail", "remedy"),
    [
        pytest.param(
            {"offline": ["Q1:RB"]},
            "`channel_faults.offline` is no channel fault",
            "use one of `stuck`, `frozen`, `disconnected`, `unreachable`",
            id="unknown-word",
        ),
        pytest.param(
            {"stuck": "Q1:SP"},
            "`channel_faults.stuck` is 'Q1:SP', not a list",
            "write `stuck: [Q1:SP]`, listing addresses and selections",
            id="one-address-not-a-list",
        ),
        pytest.param(
            {"frozen": []},
            "`channel_faults.frozen` lists no channel",
            "list the channels it faults, or remove `channel_faults.frozen`",
            id="lists-no-channel",
        ),
        pytest.param(
            {"stuck": [{"place": "LINE", "signal": "current_setpoint"}]},
            "`channel_faults.stuck` selection {'place': 'LINE', 'signal': 'current_setpoint'} "
            "matches no channel",
            "correct the selection, or remove it from `channel_faults.stuck`",
            id="selection-matches-nothing",
        ),
        pytest.param(
            {"frozen": [{"group": "bpms"}], "disconnected": ["BPM1:X"]},
            "`channel_faults.frozen` and `channel_faults.disconnected` both reach BPM1:X",
            "fault BPM1:X under one word",
            id="two-words-reach-a-channel",
        ),
        pytest.param(
            {"stuck": [{"signal": "current_setpoint"}]},
            "`channel_faults.stuck` selection {'signal': 'current_setpoint'} names neither a "
            "place nor a group",
            "name the place or the group whose channels it selects",
            id="selection-of-neither-place-nor-group",
        ),
    ],
)
def test_a_refused_channel_fault_says_what_to_write(
    tmp_path: Path, faults: dict[str, Any], detail: str, remedy: str
) -> None:
    stop = _stop(tmp_path, {"channel_faults": faults}, "records")

    assert (stop.kind, stop.detail, stop.remedy) == ("value-invalid", detail, remedy)


def test_a_selection_that_names_a_model_is_refused(tmp_path: Path) -> None:
    entry = {"model": "SR", "signal": "current_setpoint"}
    stop = _stop(tmp_path, {"channel_faults": {"stuck": [entry]}}, "records")

    assert stop.detail == f"`channel_faults.stuck` selection {entry!r} names a model"
    assert "`place: <place>` or `group: <group>` in place of `model`" in stop.remedy


def test_a_selection_reaching_a_role_the_word_does_not_fault_is_refused(tmp_path: Path) -> None:
    entry = {"place": "SR", "signal": "current_readback"}
    stop = _stop(tmp_path, {"channel_faults": {"stuck": [entry]}}, "records")

    assert "Q1:RB" in stop.detail and "is a readback channel" in stop.detail
    assert stop.remedy == (
        "`stuck` faults a setpoint, `frozen` a reading, `disconnected` and `unreachable` any "
        "channel"
    )


def test_a_selection_names_records_of_the_file(tmp_path: Path) -> None:
    stop = _stop(tmp_path, {"channel_faults": {"stuck": [{"place": "GONE"}]}}, "references")

    assert stop.kind == "reference-missing"
    assert "`channel_faults.stuck` names place GONE" in stop.format_message()


# --- still -------------------------------------------------------------------------------


def test_a_still_selection_that_names_a_model_is_refused(tmp_path: Path) -> None:
    entry = {"model": "SR", "signal": "current_readback"}
    stop = _stop(tmp_path, {"still": [entry]}, "records")

    assert stop.detail == f"`still` selection {entry!r} names a model"
    assert "in place of `model`" in stop.remedy
