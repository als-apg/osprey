"""The simulator view carries an array seed as a file, never as a list.

A waveform's ``nominal_file`` that names a NumPy array file is copied into the
view under ``arrays/``, named by its checksum, and the seed record names the
copy as ``nominal_array`` in place of ``nominal``. ``seeds.json`` then states
the schema of a view with array seeds, which a reader from before them refuses
rather than starts the channel at zeros. ``variables.json`` states a channel's
``element_type`` unless it is ``float64``. A view without an array seed is
written as before.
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
    SEEDS_ARRAYS_SCHEMA,
    SEEDS_FILE,
    SEEDS_SCHEMA,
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
    "simulation": {"nominal_file": FRAME_FILE},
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

    document = json.loads((view / SEEDS_FILE).read_text(encoding="utf-8"))
    assert document["schema"] == SEEDS_ARRAYS_SCHEMA
    assert document["seeds"][IMAGE] == {"nominal_array": _carried(source)}
    assert (view / _carried(source)).read_bytes() == source.read_bytes()
    assert _channels(view)[IMAGE]["element_type"] == "uint16"
    assert SimulatorView(view).seed(IMAGE) == {"nominal_array": _carried(source)}
    assert SimulatorView(view).channel(IMAGE).element_type == "uint16"


def test_the_model_starts_a_channel_at_its_carried_array(tmp_path: Path) -> None:
    _save(tmp_path)
    view = SimulatorView(served_tree(tmp_path, readings=[IMAGE], channels={IMAGE: FRAME}))

    model = TextureModel(
        view.document(VARIABLES_FILE), view.document(SEEDS_FILE), view_dir=view.path
    )

    read = model.get([IMAGE])[IMAGE]
    assert read.dtype == np.dtype("uint16")
    np.testing.assert_array_equal(read, PIXELS)


def test_two_channels_naming_the_same_file_share_one_copy(tmp_path: Path) -> None:
    source = _save(tmp_path)

    view = served_tree(tmp_path, readings=[IMAGE, SECOND], channels={IMAGE: FRAME, SECOND: FRAME})

    seeds = json.loads((view / SEEDS_FILE).read_text(encoding="utf-8"))["seeds"]
    assert seeds[IMAGE] == seeds[SECOND] == {"nominal_array": _carried(source)}
    assert [path.name for path in (view / ARRAYS_DIR).iterdir()] == [Path(_carried(source)).name]


def test_two_files_of_the_same_bytes_share_one_copy(tmp_path: Path) -> None:
    source = _save(tmp_path)
    _save(tmp_path, "simulation/frames/other.npy")
    other = {**FRAME, "simulation": {"nominal_file": "simulation/frames/other.npy"}}

    view = served_tree(tmp_path, readings=[IMAGE, SECOND], channels={IMAGE: FRAME, SECOND: other})

    assert [path.name for path in (view / ARRAYS_DIR).iterdir()] == [Path(_carried(source)).name]


def test_text_seed_view_is_unchanged(tmp_path: Path) -> None:
    """A view of text and inline seeds alone: the bytes written before array seeds."""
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
                "simulation": {"nominal_file": "simulation/values/table.csv"},
            },
            "T:INLINE": {
                "value_type": "waveform",
                "shape": [3],
                "simulation": {"nominal": [1, 2.5, 3]},
            },
            "T:TYPED": {
                "value_type": "waveform",
                "element_type": "float64",
                "shape": [2],
                "simulation": {"nominal": [1, 2]},
            },
        },
    )

    assert (view / SEEDS_FILE).read_bytes() == view_bytes(
        {
            "schema": "osprey.facility.seeds/2",
            "seeds": {
                "T:INLINE": {"nominal": [1, 2.5, 3]},
                "T:TABLE": {"nominal": [1.5, 2.0, 3.0, -4.0]},
                "T:TYPED": {"nominal": [1, 2]},
            },
        }
    )
    assert SEEDS_SCHEMA == "osprey.facility.seeds/2"
    assert not (view / ARRAYS_DIR).exists()
    assert all("element_type" not in channel for channel in _channels(view).values())
    assert SimulatorView(view).channel("T:TYPED").element_type is None


def test_a_text_seed_of_a_typed_waveform_stays_a_list(tmp_path: Path) -> None:
    typed = {
        "value_type": "waveform",
        "element_type": "int16",
        "shape": [3],
        "simulation": {"nominal": [-1, 0, 1]},
    }

    view = served_tree(tmp_path, readings=[IMAGE], channels={IMAGE: typed})

    document = json.loads((view / SEEDS_FILE).read_text(encoding="utf-8"))
    assert document == {"schema": SEEDS_SCHEMA, "seeds": {IMAGE: {"nominal": [-1, 0, 1]}}}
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
    document = json.loads((view / SEEDS_FILE).read_text(encoding="utf-8"))
    document["seeds"][IMAGE]["nominal_array"] = named
    (view / SEEDS_FILE).write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ViewSchemaError, match="nominal_array"):
        SimulatorView(view).seed(IMAGE)


def test_the_reader_refuses_an_array_beside_a_nominal(tmp_path: Path) -> None:
    _save(tmp_path)
    view = served_tree(tmp_path, readings=[IMAGE], channels={IMAGE: FRAME})
    document = json.loads((view / SEEDS_FILE).read_text(encoding="utf-8"))
    document["seeds"][IMAGE]["nominal"] = [0] * 24
    (view / SEEDS_FILE).write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ViewSchemaError, match="nominal_array"):
        SimulatorView(view).seed(IMAGE)


def test_a_facility_package_from_before_array_files_reads_every_file_as_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The framework runs on an older osprey-facility, which has no ``is_array_file``."""
    from osprey.facility.views import simulator
    from osprey_facility import seed_files

    monkeypatch.delattr(seed_files, "is_array_file")
    table = tmp_path / "table.csv"
    table.write_text("1, 2, 3\n", encoding="utf-8")
    stated = {"channels": [{"id": "W", "simulation": {"nominal_file": "table.csv"}}]}

    assert simulator._seeds_document(stated, tmp_path) == {
        "schema": SEEDS_SCHEMA,
        "seeds": {"W": {"nominal": [1.0, 2.0, 3.0]}},
    }


def test_a_reader_from_before_array_seeds_is_carried_no_array(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The framework runs on an older osprey-connectors, which reads no array from a view."""
    from osprey.facility.views import simulator
    from osprey_facility.errors import FacilityBuildError

    monkeypatch.setattr(simulator, "ARRAYS_DIR", None)
    _save(tmp_path)
    stated = {"channels": [{"id": IMAGE, "simulation": {"nominal_file": FRAME_FILE}}]}

    with pytest.raises(FacilityBuildError) as caught:
        simulator._seeds_document(stated, tmp_path / "facility")
    assert caught.value.record_id == IMAGE
    assert "upgrade osprey-connectors" in caught.value.remedy
