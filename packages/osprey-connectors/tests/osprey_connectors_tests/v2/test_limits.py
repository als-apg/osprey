"""``osprey_connectors.v2.limits``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from osprey_connectors.v2.limits import ChannelLimits, read_limits


def _file(tmp_path: Path, content: object) -> Path:
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(content))
    return path


def test_the_file_v1_reads(tmp_path: Path) -> None:
    entry = {"writable": True, "min_value": -1, "max_value": 2.5, "_why": "a note"}
    path = _file(tmp_path, {"_version": 3, "A": entry, "B": {"writable": False}})
    assert read_limits(path) == {
        "A": ChannelLimits(writable=True, min_value=-1, max_value=2.5),
        "B": ChannelLimits(writable=False),
    }


@pytest.mark.parametrize(
    "entry",
    [
        {},
        {"writable": "yes"},
        {"writable": True, "max_valeu": 1},
        {"writable": True, "min_value": 2, "max_value": 1},
        {"writable": True, "max_step": -1},
        5,
    ],
)
def test_one_wrong_entry_and_none_holds(tmp_path: Path, entry: object) -> None:
    with pytest.raises(ValueError):
        read_limits(_file(tmp_path, {"GOOD": {"writable": True}, "BAD": entry}))


@pytest.mark.parametrize(
    ("limits", "setting", "refusal"),
    [
        (ChannelLimits(writable=True, min_value=0, max_value=5), 0, None),
        (ChannelLimits(writable=True, min_value=0, max_value=5), 5.0, None),
        (ChannelLimits(writable=True, min_value=0), -0.1, "-0.1 is below the facility's limit of 0"),
        (ChannelLimits(writable=True, max_value=5), 5.1, "5.1 is above the facility's limit of 5"),
        (ChannelLimits(writable=True), "On", None),
        (ChannelLimits(writable=True, max_step=1), "On", "the facility's limits are numbers, and this is a text"),
        (ChannelLimits(writable=False), 1, "the facility's limits do not let it be written"),
    ],
)  # fmt: skip
def test_refusal(limits: ChannelLimits, setting: float | str, refusal: str | None) -> None:
    assert limits.refusal(setting) == refusal
