"""The list as the application reads it from a built facility file."""

from __future__ import annotations

from pathlib import Path

import pytest
from machine_state_app.channels import read_list
from machine_state_app.compare import ListedChannel
from machine_state_app.shapes import AbsoluteLimit, ListEntry, RelativeLimit

from osprey_connectors.workspace import reset_config_cache
from tests._facility_file import write_facility_document, write_facility_file

CHANNELS = [
    {"id": "DEMO:FLOW", "label": "Water flow", "unit": "l/min"},
    {"id": "DEMO:VALVE", "label": "Main valve", "value_type": "bool"},
    {"id": "DEMO:COUNT", "value_type": "int", "unit": "1"},
    {"id": "DEMO:OTHER", "label": "Not listed", "unit": "A"},
]


@pytest.fixture
def deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The root of a deployment with a config and no facility file."""
    (tmp_path / "config.yml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "config.yml"))
    reset_config_cache()
    yield tmp_path
    reset_config_cache()


def _build(deployment: Path, *listed: dict) -> None:
    write_facility_file(
        deployment, {"records/channels.yaml": CHANNELS, "machine_state.yaml": list(listed)}
    )


def test_every_key_of_an_entry_with_its_channels_label_and_unit(deployment: Path) -> None:
    _build(
        deployment,
        {"channel": "DEMO:VALVE", "system": "Water", "kind": "switch"},
        {
            "channel": "DEMO:FLOW",
            "system": "Water",
            "kind": "reading",
            "limit": {"relative": 0.05},
        },
        {"channel": "DEMO:COUNT", "limit": {"absolute": 2}},
    )

    assert read_list() == (
        ListedChannel(
            entry=ListEntry(channel="DEMO:VALVE", system="Water", kind="switch"),
            name="Main valve",
            unit=None,
        ),
        ListedChannel(
            entry=ListEntry(
                channel="DEMO:FLOW",
                system="Water",
                kind="reading",
                limit=RelativeLimit(relative=0.05),
            ),
            name="Water flow",
            unit="l/min",
        ),
        ListedChannel(
            entry=ListEntry(
                channel="DEMO:COUNT", system=None, kind="setting", limit=AbsoluteLimit(absolute=2)
            ),
            name=None,
            unit="1",
        ),
    )


def test_a_channel_the_file_has_no_record_of_has_no_name_and_no_unit(deployment: Path) -> None:
    write_facility_document(deployment, {"machine_state": [{"channel": "DEMO:GONE"}]})
    assert read_list() == (
        ListedChannel(entry=ListEntry(channel="DEMO:GONE"), name=None, unit=None),
    )


def test_a_facility_without_a_list_has_no_channels(deployment: Path) -> None:
    _build(deployment)
    assert read_list() == ()


@pytest.mark.usefixtures("deployment")
def test_a_deployment_without_a_facility_file_is_an_error() -> None:
    with pytest.raises(ValueError, match="osprey build"):
        read_list()
