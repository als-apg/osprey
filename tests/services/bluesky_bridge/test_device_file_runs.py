"""A run over the device file a roster writes, end to end."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import bluesky.plans as bp
import event_model
from bluesky import RunEngine
from event_model import DocumentNames

from osprey.facility.views.bluesky import BLUESKY_DEVICES_FILE
from osprey.services.bluesky_bridge.devices._specs_from_file import specs_from_file
from osprey.services.bluesky_bridge.devices.connector import build_devices
from osprey.services.bluesky_bridge.substrate_devices import write_devices_file
from tests.services.bluesky_bridge.test_substrate_devices import (
    _SCHEMA,
    _SOURCE,
    _read,
    _roster,
    _write,
)


class _Connector:
    async def read_channel(self, address: str) -> SimpleNamespace:  # noqa: ARG002 - connector signature
        return SimpleNamespace(value=1.0, metadata=None)


def test_every_device_the_file_names_records_a_run_event_model_accepts(tmp_path: Path) -> None:
    """A run over the device file a roster with dotted and slashed addresses writes completes, because no device carries a name a run refuses."""
    roster = _roster(
        _write("SR:MOT:01", readback="SR:MOT:01.RBV"),
        _read("SR:MOT:01.RBV"),
        _write("SR:MOT:02.VAL", readback="SR:MOT:02:RB"),
        _read("SR:MOT:02:RB"),
        _read("ES1/MCA01"),
        _write("ES1:DET:01.PROC", readback="ES1:DET:01:BUSY", command=True, timeout_s=5.0),
        _read("ES1:DET:01:BUSY", idle="FALSE"),
    )
    path = tmp_path / BLUESKY_DEVICES_FILE
    write_devices_file(path, roster, source=_SOURCE, schema=_SCHEMA)
    found = specs_from_file(path)
    devices = asyncio.run(
        build_devices(
            found.settables,
            found.readables,
            _Connector(),
            triggerables=found.triggerables,
            detectors=found.detectors,
        )
    )

    assert sorted(devices) == ["ES1:DET:01:BUSY", "SR:MOT:01", "SR:MOT:02:RB"]

    documents: list[tuple[str, dict[str, Any]]] = []
    RE = RunEngine({})
    RE.subscribe(lambda name, doc: documents.append((name, doc)))
    RE(bp.count(list(devices.values()), num=1))

    assert [name for name, _ in documents] == ["start", "descriptor", "event", "stop"]
    for name, doc in documents:
        event_model.schema_validators[DocumentNames(name)].validate(doc)
    descriptor = documents[1][1]
    assert set(descriptor["data_keys"]) == {
        "ES1:DET:01:BUSY",
        "SR:MOT:01",
        "SR:MOT:01_setpoint",
        "SR:MOT:02:RB",
    }
