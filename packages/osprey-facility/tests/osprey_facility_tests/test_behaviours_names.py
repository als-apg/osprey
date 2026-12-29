"""A channel's behaviour lives in ``simulation/behaviours.yaml`` and starts at ``start``.

``nominal`` and ``nominal_file`` are keys no behaviour has, so each is refused as
an unknown key wherever a behaviour is stated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_facility import source_tree
from osprey_facility.sources import load_sources
from osprey_facility.validate import run_stages


def _write(root: Path, files: dict[str, Any]) -> Path:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return root


def _messages(root: Path) -> list[str]:
    return [error.format_message() for error in load_sources(root).errors]


def test_the_behaviours_file_is_simulation_behaviours_yaml() -> None:
    assert source_tree.path("behaviours") == "simulation/behaviours.yaml"


def test_behaviours_yaml_is_read_as_each_channels_behaviour(tmp_path: Path) -> None:
    _write(tmp_path, {"simulation/behaviours.yaml": {"SR:X": {"start": 1.5}}})

    loaded = load_sources(tmp_path)

    assert loaded.errors == []
    assert loaded.sources.seeds == {"SR:X": {"start": 1.5}}


@pytest.mark.parametrize("key", ["nominal", "nominal_file"])
def test_a_behaviour_stating_nominal_is_refused_as_an_unknown_key(tmp_path: Path, key: str) -> None:
    _write(tmp_path, {"simulation/behaviours.yaml": {"SR:X": {key: 1.5}}})

    (message,) = _messages(tmp_path)

    assert f"unknown key `{key}`" in message
    assert "simulation/behaviours.yaml" in message


def test_a_channel_records_behaviour_stating_nominal_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, {"records/channels.yaml": [{"id": "SR:X", "simulation": {"nominal": 1.5}}]})

    report = run_stages(tmp_path, project_name="demo", extra_checks=())

    (error,) = report.errors
    assert (report.failed, error.kind) == ("schema", "source-invalid")
    assert error.record_id.endswith("simulation.nominal")
