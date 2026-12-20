"""The simulator view reads each channel's behaviour from ``behaviours.json``.

A view from a build before the file took that name holds ``seeds.json``
instead; it is refused with the remedy, not read as a view without behaviours.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from osprey_connectors.simulation.view import (
    ADDRESSES_FILE,
    ADDRESSES_SCHEMA,
    BEHAVIOURS_FILE,
    BEHAVIOURS_SCHEMA,
    SimulatorView,
    ViewSchemaError,
)


def _addresses(view_dir: Path) -> None:
    (view_dir / ADDRESSES_FILE).write_text(
        json.dumps({"schema": ADDRESSES_SCHEMA}), encoding="utf-8"
    )


def test_a_behaviour_is_read_with_its_start(tmp_path: Path) -> None:
    _addresses(tmp_path)
    (tmp_path / BEHAVIOURS_FILE).write_text(
        json.dumps({"schema": BEHAVIOURS_SCHEMA, "behaviours": {"SR:X": {"start": 1.5}}}),
        encoding="utf-8",
    )

    record = SimulatorView.open(tmp_path).seed("SR:X")

    assert record is not None
    assert record["start"] == 1.5


def test_a_view_holding_seeds_json_is_refused_naming_behaviours_json(tmp_path: Path) -> None:
    _addresses(tmp_path)
    (tmp_path / "seeds.json").write_text(
        json.dumps({"schema": "osprey.facility.seeds/2", "seeds": {"SR:X": {"nominal": 1.5}}}),
        encoding="utf-8",
    )

    with pytest.raises(ViewSchemaError, match=r"seeds\.json, which is now behaviours\.json"):
        SimulatorView.open(tmp_path).seed("SR:X")
