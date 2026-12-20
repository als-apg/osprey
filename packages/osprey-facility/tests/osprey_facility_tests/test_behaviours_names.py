"""A channel's behaviour lives in ``simulation/behaviours.yaml`` and starts at ``start``.

The file was ``seeds.yaml`` and the start value ``nominal`` (``nominal_file`` for a
waveform's file). Each old spelling is refused, and the refusal names the new one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_facility import source_tree
from osprey_facility.errors import RetiredLayoutRefused
from osprey_facility.retired import refuse_retired
from osprey_facility.sources import load_sources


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


@pytest.mark.parametrize("old", ["simulation/seeds.yaml", "seeds.yaml"])
def test_a_tree_holding_seeds_yaml_is_refused_naming_behaviours_yaml(
    tmp_path: Path, old: str
) -> None:
    _write(tmp_path, {old: {"SR:X": {"start": 1.0}}})

    with pytest.raises(RetiredLayoutRefused) as refused:
        refuse_retired(tmp_path)

    assert old in str(refused.value)
    assert "simulation/behaviours.yaml" in str(refused.value)


def test_behaviours_yaml_is_read_as_each_channels_behaviour(tmp_path: Path) -> None:
    _write(tmp_path, {"simulation/behaviours.yaml": {"SR:X": {"start": 1.5}}})

    loaded = load_sources(tmp_path)

    assert loaded.errors == []
    assert loaded.sources.seeds == {"SR:X": {"start": 1.5}}


@pytest.mark.parametrize(("old", "new"), [("nominal", "start"), ("nominal_file", "start_file")])
def test_a_behaviour_stating_the_old_key_is_refused_naming_the_new_one(
    tmp_path: Path, old: str, new: str
) -> None:
    _write(tmp_path, {"simulation/behaviours.yaml": {"SR:X": {old: 1.5}}})

    (message,) = _messages(tmp_path)

    assert f"`{old}` is now `{new}`" in message
    assert f"rename `{old}` to `{new}`" in message


def test_a_channel_records_behaviour_stating_nominal_is_refused_naming_start(
    tmp_path: Path,
) -> None:
    _write(tmp_path, {"records/channels.yaml": [{"id": "SR:X", "simulation": {"nominal": 1.5}}]})

    (message,) = _messages(tmp_path)

    assert "`nominal` is now `start`" in message
