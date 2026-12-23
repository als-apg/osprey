"""A waveform that states its element type is held as an array of that type, never a list.

A camera frame has more than a million elements. Held as a list of Python
numbers it costs some twenty times its bytes; the tests here hold the texture
model and the composite to the bytes of the frames themselves.
"""

from __future__ import annotations

import json
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.texture import TextureModel
from osprey_connectors.simulation.view import BEHAVIOURS_SCHEMA, SCHEMAS

#: A camera frame: rows by columns of 16-bit pixels.
FRAME_SHAPE = [1038, 1390]
FRAME_BYTES = 1038 * 1390 * 2
FRAMES = 8
#: What a model may hold for each frame it serves: the frame and half of it again.
BYTES_PER_FRAME = FRAME_BYTES * 3 // 2

SMALL = "CAM:image"
OTHER = "CAM2:image"
CARRIED = "arrays/0123456789abcdef.npy"
PIXELS = np.arange(24, dtype=np.uint16).reshape(4, 6)


def _channel(address: str, **fields: Any) -> dict[str, Any]:
    role = fields.pop("role", "readback")
    return {
        "address": address,
        "role": role,
        "pair": address if role == "setpoint" else None,
        "value_type": "waveform",
        "unit": None,
        "description": None,
        "writable": role == "setpoint",
        "value_range": None,
        "owner": "texture",
        "shape": [4, 6],
        "element_type": "uint16",
        **fields,
    }


def _frames(view: Path, *, one_file: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``FRAMES`` camera channels seeded from array files under ``view``."""
    (view / "arrays").mkdir(parents=True)
    channels, seeds = [], {}
    for index in range(FRAMES):
        named = f"arrays/{0 if one_file else index:016x}.npy"
        if not (view / named).exists():
            np.save(view / named, np.full(FRAME_SHAPE, index, dtype=np.uint16))
        address = f"CAM{index}:image"
        channels.append(_channel(address, shape=FRAME_SHAPE))
        seeds[address] = {"start_array": named}
    return channels, seeds


def _texture(channels: list[dict[str, Any]], seeds: dict[str, Any], view: Path) -> TextureModel:
    variables = {"schema": "simulator-variables", "code": "T", "models": [], "channels": channels}
    return TextureModel(
        variables, {"schema": "simulator-seeds", "behaviours": seeds}, view_dir=view
    )


def _write_view(view: Path, channels: list[dict[str, Any]], seeds: dict[str, Any]) -> Path:
    addresses = [channel["address"] for channel in channels]
    documents = {
        "simulated_models.json": {"models": ["texture"]},
        "addresses.json": {"channels": addresses, "status": []},
        "variables.json": {"code": "T", "models": [], "channels": channels},
        "behaviours.json": {"behaviours": seeds},
        "scenarios.json": {"scenarios": [{"name": "nominal"}]},
    }
    view.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        schema = BEHAVIOURS_SCHEMA if name == "behaviours.json" else SCHEMAS[name]
        (view / name).write_text(json.dumps({"schema": schema, **document}), encoding="utf-8")
    return view


def _traced(build: Callable[[], Any]) -> tuple[Any, int]:
    """What ``build`` returns, and the most bytes Python held while it ran."""
    tracemalloc.start()
    try:
        built = build()
        _held, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return built, peak


# --- the memory a frame costs ------------------------------------------------------


def test_a_texture_model_holds_each_frame_at_the_cost_of_its_bytes(tmp_path: Path) -> None:
    channels, seeds = _frames(tmp_path, one_file=False)
    names = [channel["address"] for channel in channels]

    def build_and_read() -> dict[str, Any]:
        model = _texture(channels, seeds, tmp_path)
        return {"model": model, "read": model.get(names)}

    built, peak = _traced(build_and_read)

    assert peak < FRAMES * BYTES_PER_FRAME
    assert built["read"][names[-1]].dtype == np.dtype("uint16")
    assert built["read"][names[-1]].shape == tuple(FRAME_SHAPE)
    assert int(built["read"][names[-1]][0, 0]) == FRAMES - 1


def test_frames_seeded_from_one_file_cost_one_frame(tmp_path: Path) -> None:
    channels, seeds = _frames(tmp_path, one_file=True)
    names = [channel["address"] for channel in channels]

    def build_and_read() -> dict[str, Any]:
        model = _texture(channels, seeds, tmp_path)
        return {"model": model, "read": model.get(names)}

    built, peak = _traced(build_and_read)

    assert peak < 2 * FRAME_BYTES
    held = built["model"].held(names)
    assert all(np.shares_memory(held[names[0]], held[name]) for name in names)


def test_a_composite_serves_each_frame_at_the_cost_of_its_bytes(tmp_path: Path) -> None:
    view = tmp_path / "simulator"
    channels, seeds = _frames(view, one_file=False)
    _write_view(view, channels, seeds)
    names = [channel["address"] for channel in channels]

    def build_and_serve() -> dict[str, Any]:
        composite = Composite(view, state_dir=tmp_path / "state", model_log=False)
        return {"composite": composite, "read": composite.get(names)}

    built, peak = _traced(build_and_serve)

    assert peak < FRAMES * BYTES_PER_FRAME
    frame = built["read"][names[3]]
    assert frame.dtype == np.dtype("uint16")
    assert frame.shape == tuple(FRAME_SHAPE)
    assert int(frame[-1, -1]) == 3


# --- the stored representation -----------------------------------------------------


def test_a_typed_waveform_is_held_as_a_read_only_array_of_its_type(tmp_path: Path) -> None:
    (tmp_path / "arrays").mkdir()
    np.save(tmp_path / CARRIED, PIXELS)
    model = _texture([_channel(SMALL)], {SMALL: {"start_array": CARRIED}}, tmp_path)

    held = model.held([SMALL])[SMALL]

    assert isinstance(held, np.ndarray)
    assert held.dtype == np.dtype("uint16")
    assert held.shape == (24,)
    assert not held.flags.writeable
    np.testing.assert_array_equal(held, PIXELS.reshape(-1))


@pytest.mark.parametrize("seed", [{"start": PIXELS.tolist()}, {}], ids=["text", "none"])
def test_a_typed_waveform_without_an_array_file_is_held_as_an_array(seed: dict[str, Any]) -> None:
    model = _texture([_channel(SMALL)], {SMALL: seed}, Path("unused"))

    held = model.held([SMALL])[SMALL]

    assert isinstance(held, np.ndarray)
    assert held.dtype == np.dtype("uint16")
    assert not held.flags.writeable
    np.testing.assert_array_equal(held, PIXELS.reshape(-1) if seed else np.zeros(24))


def test_a_read_shares_the_held_array_and_cannot_change_it(tmp_path: Path) -> None:
    (tmp_path / "arrays").mkdir()
    np.save(tmp_path / CARRIED, PIXELS)
    model = _texture([_channel(SMALL)], {SMALL: {"start_array": CARRIED}}, tmp_path)

    read = model.get([SMALL])[SMALL]

    assert np.shares_memory(read, model.held([SMALL])[SMALL])
    with pytest.raises(ValueError, match="read-only"):
        read[0, 0] = 7


def test_a_waveform_that_states_no_element_type_is_held_as_a_list(tmp_path: Path) -> None:
    (tmp_path / "arrays").mkdir()
    np.save(tmp_path / CARRIED, PIXELS.astype(np.float64))
    channel = _channel(SMALL)
    del channel["element_type"]
    model = _texture([channel], {SMALL: {"start_array": CARRIED}}, tmp_path)

    held = model.held([SMALL])[SMALL]

    assert held == [float(pixel) for pixel in PIXELS.reshape(-1)]
    assert all(type(number) is float for number in held)


# --- a write -----------------------------------------------------------------------


def _two_setpoints(tmp_path: Path) -> TextureModel:
    (tmp_path / "arrays").mkdir()
    np.save(tmp_path / CARRIED, PIXELS)
    seed = {"start_array": CARRIED}
    return _texture(
        [_channel(SMALL, role="setpoint"), _channel(OTHER, role="setpoint")],
        {SMALL: seed, OTHER: seed},
        tmp_path,
    )


def test_a_write_to_one_of_two_channels_of_one_file_leaves_the_other(tmp_path: Path) -> None:
    model = _two_setpoints(tmp_path)
    assert np.shares_memory(model.held([SMALL])[SMALL], model.held([OTHER])[OTHER])

    model.write({SMALL: PIXELS + 100}, at=None)

    np.testing.assert_array_equal(model.get([SMALL])[SMALL], PIXELS + 100)
    np.testing.assert_array_equal(model.get([OTHER])[OTHER], PIXELS)


def test_a_written_array_is_held_apart_from_the_writers(tmp_path: Path) -> None:
    model = _two_setpoints(tmp_path)
    written = PIXELS + 1

    model.write({SMALL: written}, at=None)
    written[:] = 0

    held = model.held([SMALL])[SMALL]
    assert held.dtype == np.dtype("uint16")
    assert not held.flags.writeable
    np.testing.assert_array_equal(held, (PIXELS + 1).reshape(-1))


def test_a_written_array_of_another_type_is_held_in_the_element_type(tmp_path: Path) -> None:
    model = _two_setpoints(tmp_path)

    model.write({SMALL: (PIXELS + 2).astype(np.float64)}, at=None)

    held = model.held([SMALL])[SMALL]
    assert held.dtype == np.dtype("uint16")
    np.testing.assert_array_equal(held, (PIXELS + 2).reshape(-1))


@pytest.mark.parametrize(
    ("written", "refusal"),
    [
        (np.full((4, 6), 0.5), "takes whole numbers, and 0.5 is no whole number"),
        (np.full((4, 6), 65536, dtype=np.int64), "takes 0 to 65535, and 65536 is outside uint16"),
        (np.full((4, 6), -1, dtype=np.int16), "takes 0 to 65535, and -1 is outside uint16"),
        (np.full((4, 6), np.nan), "expected finite numbers only"),
        (np.zeros((4, 5), dtype=np.uint16), r"expected 24 values for shape \[4, 6\]"),
        (np.full((4, 6), "a"), "expected finite numbers only"),
    ],
    ids=["fraction", "above", "below", "not-finite", "size", "text"],
)
def test_a_written_array_the_element_type_does_not_take_is_refused_whole(
    tmp_path: Path, written: np.ndarray, refusal: str
) -> None:
    model = _two_setpoints(tmp_path)

    with pytest.raises(ValueError, match=refusal):
        model.write({SMALL: written}, at=None)

    np.testing.assert_array_equal(model.get([SMALL])[SMALL], PIXELS)


def test_the_first_element_refused_is_the_one_named(tmp_path: Path) -> None:
    model = _two_setpoints(tmp_path)
    written = PIXELS.astype(np.float64)
    written[1, 2] = 70000.0
    written[2, 0] = 0.25

    with pytest.raises(ValueError, match="70000 is outside uint16"):
        model.write({SMALL: written}, at=None)


# --- through the composite ---------------------------------------------------------


def test_a_composite_write_is_held_as_an_array_and_read_back(tmp_path: Path) -> None:
    view = tmp_path / "simulator"
    (view / "arrays").mkdir(parents=True)
    np.save(view / CARRIED, PIXELS)
    seed = {"start_array": CARRIED}
    _write_view(
        view,
        [_channel(SMALL, role="setpoint"), _channel(OTHER, role="setpoint")],
        {SMALL: seed, OTHER: seed},
    )
    composite = Composite(view, state_dir=tmp_path / "state", model_log=False)

    composite.set({SMALL: PIXELS + 5})

    held = composite.held([SMALL, OTHER])
    assert isinstance(held[SMALL], np.ndarray)
    assert held[SMALL].dtype == np.dtype("uint16")
    np.testing.assert_array_equal(composite.get(SMALL), PIXELS + 5)
    np.testing.assert_array_equal(composite.get(OTHER), PIXELS)
    with pytest.raises(ValueError, match="65536 is outside uint16"):
        composite.set({SMALL: np.full((4, 6), 65536, dtype=np.int64)})
    np.testing.assert_array_equal(composite.get(SMALL), PIXELS + 5)
