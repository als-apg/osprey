"""The texture model serves a waveform in the element type its channel states."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lume.variables import NDVariable

from osprey_connectors.simulation.texture import TextureModel, channel_variable
from osprey_connectors.simulation.values import ELEMENT_BYTES, coerce

IMAGE = "CAM:image"
PIXELS = np.arange(24, dtype=np.uint16).reshape(4, 6)
CARRIED = "arrays/0123456789abcdef.npy"


def _channel(address: str = IMAGE, **fields: Any) -> dict[str, Any]:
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
        **fields,
    }


def _model(
    channel: dict[str, Any], seed: dict[str, Any] | None = None, view_dir: Path | None = None
) -> TextureModel:
    variables = {"schema": "simulator-variables", "code": "T", "models": [], "channels": [channel]}
    seeds = {"schema": "simulator-seeds", "seeds": {} if seed is None else {IMAGE: seed}}
    return TextureModel(variables, seeds, view_dir=view_dir)


def _view_with(tmp_path: Path, array: np.ndarray) -> Path:
    (tmp_path / "arrays").mkdir()
    np.save(tmp_path / CARRIED, array)
    return tmp_path


# --- the variable ------------------------------------------------------------------


def test_uint16_waveform_variable_has_dtype_and_values() -> None:
    variable = channel_variable(
        _channel(element_type="uint16"), [float(pixel) for pixel in PIXELS.reshape(-1)]
    )

    assert isinstance(variable, NDVariable)
    assert variable.dtype == np.dtype("uint16")
    assert variable.shape == (4, 6)
    assert variable.default_value.dtype == np.dtype("uint16")
    np.testing.assert_array_equal(variable.default_value, PIXELS)


def test_float_waveform_variable_is_unchanged() -> None:
    variable = channel_variable(_channel(shape=[2, 3]), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    assert isinstance(variable, NDVariable)
    assert variable.dtype == np.dtype("float64")
    assert variable.default_value.dtype == np.dtype("float64")
    np.testing.assert_array_equal(variable.default_value, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


@pytest.mark.parametrize("element_type", sorted(ELEMENT_BYTES))
def test_a_read_is_of_the_element_type(element_type: str) -> None:
    model = _model(_channel(element_type=element_type, shape=[3]), {"nominal": [1, 2, 3]})

    read = model.get([IMAGE])[IMAGE]

    assert read.dtype == np.dtype(element_type)
    assert np.dtype(element_type).itemsize == ELEMENT_BYTES[element_type]
    np.testing.assert_array_equal(read, [1, 2, 3])


def test_a_typed_waveform_without_a_seed_starts_at_zeros() -> None:
    read = _model(_channel(element_type="uint16")).get([IMAGE])[IMAGE]

    assert read.dtype == np.dtype("uint16")
    np.testing.assert_array_equal(read, np.zeros((4, 6)))


# --- an array seed -----------------------------------------------------------------


def test_an_array_seed_is_the_start_value(tmp_path: Path) -> None:
    view = _view_with(tmp_path, PIXELS)

    model = _model(_channel(element_type="uint16"), {"nominal_array": CARRIED}, view)

    read = model.get([IMAGE])[IMAGE]
    assert read.dtype == np.dtype("uint16")
    np.testing.assert_array_equal(read, PIXELS)
    np.testing.assert_array_equal(model.supported_variables[IMAGE].default_value, PIXELS)


def test_an_array_seed_of_one_dimension_takes_the_channels_shape(tmp_path: Path) -> None:
    view = _view_with(tmp_path, PIXELS.reshape(24))

    model = _model(_channel(element_type="uint16"), {"nominal_array": CARRIED}, view)

    np.testing.assert_array_equal(model.get([IMAGE])[IMAGE], PIXELS)


@pytest.mark.parametrize(
    ("array", "reason"),
    [
        (PIXELS.astype(np.int16), "holds int16, and the channel is uint16"),
        (PIXELS[:3], r"holds an array of shape \(3, 6\), and the channel's shape is \[4, 6\]"),
        (PIXELS.T, r"holds an array of shape \(6, 4\), and the channel's shape is \[4, 6\]"),
    ],
)
def test_an_array_seed_that_is_not_the_channels_array_is_refused(
    tmp_path: Path, array: np.ndarray, reason: str
) -> None:
    view = _view_with(tmp_path, array)

    with pytest.raises(ValueError, match=f"{IMAGE}.*{CARRIED}.*{reason}"):
        _model(_channel(element_type="uint16"), {"nominal_array": CARRIED}, view)


def test_an_array_seed_of_objects_is_not_unpickled(tmp_path: Path) -> None:
    (tmp_path / "arrays").mkdir()
    np.save(tmp_path / CARRIED, np.array([{"a": 1}] * 24, dtype=object), allow_pickle=True)

    with pytest.raises(ValueError, match=f"{IMAGE}.*{CARRIED}"):
        _model(_channel(element_type="uint16"), {"nominal_array": CARRIED}, tmp_path)


def test_an_array_seed_without_a_view_directory_is_refused() -> None:
    with pytest.raises(ValueError, match=f"{IMAGE}.*no view directory"):
        _model(_channel(element_type="uint16"), {"nominal_array": CARRIED})


# --- writes ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("element_type", "written", "reason"),
    [
        ("uint16", [0, 70000, 2], "70000 is outside uint16"),
        ("uint8", [0, -1, 2], "-1 is outside uint8"),
        ("int16", [0, 1.5, 2], "1.5 is no whole number"),
        ("float32", [0, 1e39, 2], "1e\\+39 is outside float32"),
        ("uint16", [0, float("nan"), 2], "finite numbers only"),
        ("float64", [0, float("nan"), 2], "finite numbers only"),
    ],
)
def test_a_write_the_element_type_does_not_take_is_refused_whole(
    element_type: str, written: list[float], reason: str
) -> None:
    channel = _channel(role="setpoint", element_type=element_type, shape=[3])
    model = _model(channel, {"nominal": [1, 2, 3]})

    with pytest.raises(ValueError, match=reason):
        model.write({IMAGE: written}, at=None)

    np.testing.assert_array_equal(model.get([IMAGE])[IMAGE], [1, 2, 3])


def test_a_write_inside_the_range_is_held_in_the_element_type() -> None:
    channel = _channel(role="setpoint", element_type="uint16", shape=[3])
    model = _model(channel, {"nominal": [1, 2, 3]})

    model.write({IMAGE: np.array([0, 65535, 7], dtype=np.int32)}, at=None)

    read = model.get([IMAGE])[IMAGE]
    assert read.dtype == np.dtype("uint16")
    np.testing.assert_array_equal(read, [0, 65535, 7])


# --- coercion ----------------------------------------------------------------------


def test_coerce_without_an_element_type_is_unchanged() -> None:
    assert coerce([1, 2.5, 70000], "waveform", shape=[3]) == [1.0, 2.5, 70000.0]
    assert coerce([1, 2.5, 70000], "waveform", shape=[3], element_type="float64") == [
        1.0,
        2.5,
        70000.0,
    ]


def test_coerce_refuses_an_unknown_element_type() -> None:
    with pytest.raises(ValueError, match="complex128"):
        coerce([1, 2, 3], "waveform", shape=[3], element_type="complex128")


@pytest.mark.parametrize(
    ("element_type", "low", "high"),
    [
        ("uint8", 0, 255),
        ("int8", -128, 127),
        ("uint16", 0, 65535),
        ("int16", -32768, 32767),
        ("uint32", 0, 4294967295),
        ("int32", -2147483648, 2147483647),
    ],
)
def test_coerce_takes_the_ends_of_an_integer_type_and_nothing_past_them(
    element_type: str, low: int, high: int
) -> None:
    assert coerce([low, high], "waveform", shape=[2], element_type=element_type) == [low, high]
    for past in (low - 1, high + 1):
        with pytest.raises(ValueError, match=f"outside {element_type}"):
            coerce([past, 0], "waveform", shape=[2], element_type=element_type)
