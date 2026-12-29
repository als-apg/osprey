"""The simulator view carries an array seed as a file, never as a list.

A waveform's ``start_file`` that names a NumPy array file is copied into the
view under ``arrays/``, named by its checksum, and the behaviour record names the
copy as ``start_array`` in place of ``start``. ``variables.json`` states a
channel's ``element_type`` unless it is ``float64``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osprey.facility.views import view_bytes
from osprey_connectors.simulation.texture import TextureModel
from osprey_connectors.simulation.view import (
    ARRAYS_DIR,
    BEHAVIOURS_FILE,
    BEHAVIOURS_SCHEMA,
    VARIABLES_FILE,
    SimulatorView,
    ViewSchemaError,
)
from tests.facility.served_tree import served_tree

IMAGE = "CAM:image"
SECOND = "CAM:image2"
FRAME_FILE = "simulation/frames/screen.npy"
PIXELS = np.arange(24, dtype=np.uint16).reshape(4, 6)
FRAME: dict[str, Any] = {
    "value_type": "waveform",
    "element_type": "uint16",
    "shape": [4, 6],
    "simulation": {"start_file": FRAME_FILE},
}


def _save(root: Path, relative: str = FRAME_FILE, array: np.ndarray = PIXELS) -> Path:
    path = root / "facility" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)
    return path


def _channels(view: Path) -> dict[str, dict[str, Any]]:
    document = json.loads((view / VARIABLES_FILE).read_text(encoding="utf-8"))
    return {channel["address"]: channel for channel in document["channels"]}


def _carried(source: Path) -> str:
    return f"{ARRAYS_DIR}/{hashlib.sha256(source.read_bytes()).hexdigest()[:16]}.npy"


def test_an_array_seed_is_carried_as_a_file(tmp_path: Path) -> None:
    source = _save(tmp_path)

    view = served_tree(tmp_path, readings=[IMAGE], channels={IMAGE: FRAME})

    document = json.loads((view / BEHAVIOURS_FILE).read_text(encoding="utf-8"))
    assert document["schema"] == BEHAVIOURS_SCHEMA
    assert document["behaviours"][IMAGE] == {"start_array": _carried(source)}
    assert (view / _carried(source)).read_bytes() == source.read_bytes()
    assert _channels(view)[IMAGE]["element_type"] == "uint16"
    assert SimulatorView(view).behaviour(IMAGE) == {"start_array": _carried(source)}
    assert SimulatorView(view).channel(IMAGE).element_type == "uint16"
    assert SimulatorView(view).start_array_file(IMAGE) == view / _carried(source)
    assert not hasattr(SimulatorView, "seed_array")


def test_the_model_starts_a_channel_at_its_carried_array(tmp_path: Path) -> None:
    _save(tmp_path)
    view = SimulatorView(served_tree(tmp_path, readings=[IMAGE], channels={IMAGE: FRAME}))

    model = TextureModel(
        view.document(VARIABLES_FILE), view.document(BEHAVIOURS_FILE), view_dir=view.path
    )

    read = model.get([IMAGE])[IMAGE]
    assert read.dtype == np.dtype("uint16")
    np.testing.assert_array_equal(read, PIXELS)


def test_two_channels_naming_the_same_file_share_one_copy(tmp_path: Path) -> None:
    source = _save(tmp_path)

    view = served_tree(tmp_path, readings=[IMAGE, SECOND], channels={IMAGE: FRAME, SECOND: FRAME})

    seeds = json.loads((view / BEHAVIOURS_FILE).read_text(encoding="utf-8"))["behaviours"]
    assert seeds[IMAGE] == seeds[SECOND] == {"start_array": _carried(source)}
    assert [path.name for path in (view / ARRAYS_DIR).iterdir()] == [Path(_carried(source)).name]


def test_two_files_of_the_same_bytes_share_one_copy(tmp_path: Path) -> None:
    source = _save(tmp_path)
    _save(tmp_path, "simulation/frames/other.npy")
    other = {**FRAME, "simulation": {"start_file": "simulation/frames/other.npy"}}

    view = served_tree(tmp_path, readings=[IMAGE, SECOND], channels={IMAGE: FRAME, SECOND: other})

    assert [path.name for path in (view / ARRAYS_DIR).iterdir()] == [Path(_carried(source)).name]


def test_a_text_seed_view_carries_no_array(tmp_path: Path) -> None:
    """A view of text and inline seeds alone carries no array."""
    values = tmp_path / "facility" / "simulation" / "values"
    values.mkdir(parents=True)
    (values / "table.csv").write_text("# four samples\n1.5, 2\n\n3e0\n-4\n", encoding="utf-8")

    view = served_tree(
        tmp_path,
        readings=["T:TABLE", "T:INLINE", "T:TYPED"],
        channels={
            "T:TABLE": {
                "value_type": "waveform",
                "shape": [2, 2],
                "simulation": {"start_file": "simulation/values/table.csv"},
            },
            "T:INLINE": {
                "value_type": "waveform",
                "shape": [3],
                "simulation": {"start": [1, 2.5, 3]},
            },
            "T:TYPED": {
                "value_type": "waveform",
                "element_type": "float64",
                "shape": [2],
                "simulation": {"start": [1, 2]},
            },
        },
    )

    assert (view / BEHAVIOURS_FILE).read_bytes() == view_bytes(
        {
            "schema": BEHAVIOURS_SCHEMA,
            "behaviours": {
                "T:INLINE": {"start": [1, 2.5, 3]},
                "T:TABLE": {"start": [1.5, 2.0, 3.0, -4.0]},
                "T:TYPED": {"start": [1, 2]},
            },
        }
    )
    assert not (view / ARRAYS_DIR).exists()
    assert all("element_type" not in channel for channel in _channels(view).values())
    assert SimulatorView(view).channel("T:TYPED").element_type is None


def test_a_text_seed_of_a_typed_waveform_stays_a_list(tmp_path: Path) -> None:
    typed = {
        "value_type": "waveform",
        "element_type": "int16",
        "shape": [3],
        "simulation": {"start": [-1, 0, 1]},
    }

    view = served_tree(tmp_path, readings=[IMAGE], channels={IMAGE: typed})

    document = json.loads((view / BEHAVIOURS_FILE).read_text(encoding="utf-8"))
    assert document == {"schema": BEHAVIOURS_SCHEMA, "behaviours": {IMAGE: {"start": [-1, 0, 1]}}}
    assert _channels(view)[IMAGE]["element_type"] == "int16"


@pytest.mark.parametrize(
    "named",
    ["../outside.npy", "/etc/hosts", "decks/frame.npy", f"{ARRAYS_DIR}/absent.npy", 7],
)
def test_the_reader_refuses_an_array_it_cannot_take_from_the_view(
    tmp_path: Path, named: object
) -> None:
    _save(tmp_path)
    view = served_tree(tmp_path, readings=[IMAGE], channels={IMAGE: FRAME})
    document = json.loads((view / BEHAVIOURS_FILE).read_text(encoding="utf-8"))
    document["behaviours"][IMAGE]["start_array"] = named
    (view / BEHAVIOURS_FILE).write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ViewSchemaError, match="start_array"):
        SimulatorView(view).behaviour(IMAGE)


def test_the_reader_refuses_an_array_beside_a_nominal(tmp_path: Path) -> None:
    _save(tmp_path)
    view = served_tree(tmp_path, readings=[IMAGE], channels={IMAGE: FRAME})
    document = json.loads((view / BEHAVIOURS_FILE).read_text(encoding="utf-8"))
    document["behaviours"][IMAGE]["start"] = [0] * 24
    (view / BEHAVIOURS_FILE).write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ViewSchemaError, match="start_array"):
        SimulatorView(view).behaviour(IMAGE)
