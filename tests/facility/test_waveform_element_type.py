"""A waveform channel states the type of its elements: ``element_type``.

A waveform channel holds 64-bit floats unless it states ``element_type``, one
of eight numeric types. The built facility file keeps the slot as stated. A
type that is none of the eight, and the slot on a channel that is no waveform,
stop the build.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from osprey_facility.behaviour_files import ELEMENT_BYTES, element_type
from osprey_facility.build import build_facility
from osprey_facility.errors import FacilityBuildError
from osprey_facility.validate import check_records
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._synthetic_trees import plain_tree, write_tree

IMAGE = "CAM:image"
TYPES = ("float64", "float32", "uint8", "int8", "uint16", "int16", "uint32", "int32")


def _built(tmp_path: Path, **channel: Any) -> dict[str, Any]:
    """Build the plain tree with one waveform channel; ``channel`` edits its record."""
    tree = plain_tree()
    record = {"id": IMAGE, "value_type": "waveform", "shape": [2, 3], "on": {"device": "SR/Q1"}}
    record.update(channel)
    tree["records/channels.yaml"].append(
        {key: value for key, value in record.items() if value is not None}
    )
    facility = write_tree(tmp_path / "facility", tree)
    return build_facility(facility, project_name="demo", extra_checks=FRAMEWORK_CHECKS)


def _channel(document: dict[str, Any]) -> dict[str, Any]:
    (channel,) = [c for c in document["channels"] if c["id"] == IMAGE]
    return channel


def _stop(tmp_path: Path, **channel: Any) -> str:
    with pytest.raises(FacilityBuildError) as stop:
        _built(tmp_path, **channel)
    return str(stop.value)


def test_element_type_absent_is_float64(tmp_path: Path) -> None:
    channel = _channel(_built(tmp_path))

    assert "element_type" not in channel
    assert element_type(channel) == "float64"


@pytest.mark.parametrize("stated", TYPES)
def test_each_of_the_eight_types_validates_on_a_waveform(tmp_path: Path, stated: str) -> None:
    channel = _channel(_built(tmp_path, element_type=stated))

    assert channel["element_type"] == stated
    assert element_type(channel) == stated


def test_the_bytes_of_an_element_are_stated_for_the_eight_types() -> None:
    assert ELEMENT_BYTES == {
        "float64": 8,
        "float32": 4,
        "uint8": 1,
        "int8": 1,
        "uint16": 2,
        "int16": 2,
        "uint32": 4,
        "int32": 4,
    }


def test_unknown_element_type_is_refused(tmp_path: Path) -> None:
    """The schema refuses the word in a source file; the record check refuses it in a document."""
    document = _built(tmp_path)
    _channel(document)["element_type"] = "complex128"

    (stop,) = check_records(document)

    assert str(stop) == (
        f"facility: value-invalid: channel {IMAGE} — `element_type` is complex128, none of "
        f"{', '.join(TYPES)}; fix: state one of them, or remove `element_type` for float64"
    )
    assert _stop(tmp_path / "source", element_type="complex128").startswith(
        "facility: source-invalid: path channels.1.element_type"
    )


def test_element_type_on_a_scalar_channel_is_refused(tmp_path: Path) -> None:
    assert _stop(tmp_path, value_type="float", shape=None, element_type="uint16") == (
        f"facility: value-invalid: channel {IMAGE} — a float channel carries `element_type`; "
        "fix: state `element_type` on a waveform channel"
    )
