"""A waveform's seed states ``frame``: the build's rules, and what the view carries.

A ``frame`` is on a waveform channel of two dimensions and an integer element
type that states ``stream``. It names array files for its background, bool or
enum channels for what switches a background and the spot, and float or int
channels for the spot's centre, size and intensity. The build stops on a
``frame`` it cannot serve; the simulator view carries each named file as a copy
under ``arrays/`` and names the copy as ``array``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osprey_connectors.simulation.view import (
    ARRAYS_DIR,
    BEHAVIOURS_FILE,
    BEHAVIOURS_SCHEMA,
    SimulatorView,
    ViewSchemaError,
)
from osprey_facility.build import build_facility
from osprey_facility.errors import FacilityBuildError
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._synthetic_trees import plain_tree, write_tree
from tests.facility.served_tree import served_tree

IMAGE = "CAM:image"
DARK = "simulation/frames/dark.npy"
LIT = "simulation/frames/lit.npy"
SHAPE = [4, 6]
PIXELS = np.arange(24, dtype=np.uint16).reshape(SHAPE)

#: The channels a frame reads, by address.
OTHERS: dict[str, dict[str, Any]] = {
    "SCREEN:in": {"value_type": "bool", "options": ["Out", "In"]},
    "LAMP:mode": {"value_type": "enum", "options": ["Off", "Dim", "Bright"]},
    "BEAM:x": {},
    "BEAM:y": {},
    "BEAM:sx": {},
    "BEAM:sy": {},
    "BEAM:charge": {},
    "BEAM:shots": {"value_type": "int"},
    "BEAM:name": {"value_type": "string"},
}

SPOT: dict[str, Any] = {
    "shown_while": {"SCREEN:in": "In"},
    "centre": {"x": "BEAM:x", "y": "BEAM:y"},
    "size": {"x": "BEAM:sx", "y": "BEAM:sy"},
    "intensity": "BEAM:charge",
    "counts_per_unit": 1000.0,
    "length_per_pixel": {"x": 0.5, "y": 0.25},
    "centre_pixel": {"x": 2.5, "y": 1.5},
    "flip": {"y": True},
}

FRAME: dict[str, Any] = {
    "background": {
        "file": DARK,
        "alternatives": [{"file": LIT, "used_while": {"LAMP:mode": "Bright"}}],
    },
    "spot": SPOT,
    "noise": 2.0,
    "ceiling": 4095,
}


def _frame(**changes: Any) -> dict[str, Any]:
    """The frame with ``changes`` laid over it; a dotted key reaches into it."""
    frame = copy.deepcopy(FRAME)
    for dotted, value in changes.items():
        *path, last = dotted.split("__")
        target = frame
        for key in path:
            target = target[key]
        if value is None:
            del target[last]
        else:
            target[last] = value
    return frame


def _image(frame: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "value_type": "waveform",
        "element_type": "uint16",
        "shape": SHAPE,
        "simulation": {"stream": {"rate_hz": 1}, "frame": FRAME if frame is None else frame},
    }
    record.update(fields)
    return {key: value for key, value in record.items() if value is not None}


def _save(facility: Path, relative: str, array: np.ndarray = PIXELS) -> Path:
    path = facility / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)
    return path


def _built(
    tmp_path: Path,
    image: dict[str, Any] | None = None,
    *,
    files: dict[str, np.ndarray] | None = None,
    models: list[dict[str, Any]] | None = None,
    others: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tree = plain_tree()
    channels = {IMAGE: _image() if image is None else image, **OTHERS, **(others or {})}
    for address, fields in channels.items():
        tree["records/channels.yaml"].append({"id": address, "on": {"device": "SR/Q1"}, **fields})
    if models is not None:
        tree["simulation/models.yaml"] = models
    facility = write_tree(tmp_path / "facility", tree)
    for relative, array in ({DARK: PIXELS, LIT: PIXELS} if files is None else files).items():
        _save(facility, relative, array)
    return build_facility(facility, project_name="demo", extra_checks=FRAMEWORK_CHECKS)


def _stop(tmp_path: Path, image: dict[str, Any] | None = None, **options: Any) -> str:
    with pytest.raises(FacilityBuildError) as stop:
        _built(tmp_path, image, **options)
    return str(stop.value)


def _refusal(tmp_path: Path, **changes: Any) -> str:
    """The stop of the frame with ``changes``, without its record and its remedy."""
    text = _stop(tmp_path, _image(_frame(**changes)))
    head, _, rest = text.partition(" — ")
    assert head.endswith(f"channel {IMAGE}"), text
    return f"{head.split(': ')[1]}: {rest.partition('; fix: ')[0]}"


# --- a frame the build takes -------------------------------------------------------


def test_a_frame_builds_and_reaches_the_facility_file(tmp_path: Path) -> None:
    (channel,) = [c for c in _built(tmp_path)["channels"] if c["id"] == IMAGE]

    assert channel["simulation"]["frame"] == FRAME


@pytest.mark.parametrize(
    "frame",
    [
        {},
        {"noise": 0},
        {"background": {"file": DARK}},
        {"spot": {key: SPOT[key] for key in SPOT if key not in ("shown_while", "flip")}},
        {"spot": {**SPOT, "intensity": "BEAM:shots", "centre_pixel": None}},
        {"ceiling": 65535},
    ],
    ids=["empty", "noise-alone", "background-alone", "spot-alone", "int-intensity", "type-max"],
)
def test_each_part_of_a_frame_is_optional(tmp_path: Path, frame: dict[str, Any]) -> None:
    if "spot" in frame:
        frame = {"spot": {k: v for k, v in frame["spot"].items() if v is not None}}
    _built(tmp_path, _image(frame))


def test_a_channel_the_spot_reads_may_be_one_a_model_wires(tmp_path: Path) -> None:
    models = [
        {
            "name": "CHAIN",
            "engine": "injection",
            "settings": {
                "injection": {
                    "cycle": {"period_s": 2.0, "width_s": 1.0},
                    "stages": ["only"],
                    "current_per_charge": 1.0,
                }
            },
            "wiring": [
                {
                    "inputs": [{"address": "SRC:q"}],
                    "engine": {"signal": "parameter", "quantity": "charge"},
                },
                {
                    "inputs": [{"address": "SRC:eff"}],
                    "engine": {"signal": "parameter", "quantity": "efficiency", "stage": 0},
                },
                {
                    "inputs": [{"address": "SRC:i"}],
                    "engine": {"signal": "parameter", "quantity": "current"},
                },
                {
                    "reads": [{"address": "BEAM:charge"}],
                    "engine": {"signal": "charge", "offset_s": 0.0, "stage": 0},
                },
            ],
        }
    ]
    others = {
        address: {"role": "setpoint", "pair": address} for address in ("SRC:q", "SRC:eff", "SRC:i")
    }

    _built(tmp_path, models=models, others=others)


# --- where a frame may sit ---------------------------------------------------------


def test_a_frame_on_a_channel_that_is_no_waveform(tmp_path: Path) -> None:
    others = {"BEAM:x": {"simulation": {"frame": {}}}}

    assert _stop(tmp_path, others=others) == (
        "facility: value-invalid: channel BEAM:x — a float channel carries `frame`; `frame` "
        "applies to waveform channels only; fix: remove `frame`, or make the channel a waveform"
    )


def test_a_frame_on_a_setpoint(tmp_path: Path) -> None:
    assert _stop(tmp_path, _image(role="setpoint", pair=IMAGE)) == (
        f"facility: behaviour-invalid: channel {IMAGE} — a setpoint carries `frame`; fix: remove "
        "`frame`; a setpoint holds the value written to it"
    )


@pytest.mark.parametrize(
    ("beside", "value"),
    [("start", [0] * 24), ("start_file", DARK)],
)
def test_a_frame_beside_another_source_of_the_array(
    tmp_path: Path, beside: str, value: Any
) -> None:
    seed = {"stream": {"rate_hz": 1}, "frame": FRAME, beside: value}

    text = _stop(tmp_path, _image(simulation=seed))

    assert f"channel {IMAGE} — `frame` beside `{beside}`; fix: remove `{beside}`" in text


def test_a_frame_without_a_stream(tmp_path: Path) -> None:
    assert _stop(tmp_path, _image(simulation={"frame": FRAME})) == (
        f"facility: behaviour-invalid: channel {IMAGE} — `frame` on a channel whose behaviour states no "
        "`stream`; fix: state `stream` beside `frame`; a frame is computed at each post"
    )


@pytest.mark.parametrize(
    ("fields", "held"),
    [
        ({"shape": [24]}, "shape [24] and element type uint16"),
        ({"shape": [2, 3, 4]}, "shape [2, 3, 4] and element type uint16"),
        ({"element_type": "float32"}, "shape [4, 6] and element type float32"),
        ({"element_type": None}, "shape [4, 6] and element type float64"),
    ],
    ids=["one-dimension", "three-dimensions", "float32", "no-element-type"],
)
def test_a_frame_on_a_waveform_that_is_no_picture_of_integers(
    tmp_path: Path, fields: dict[str, Any], held: str
) -> None:
    assert _stop(tmp_path, _image({}, **fields)) == (
        f"facility: value-invalid: channel {IMAGE} — `frame` on a waveform of {held}; a frame "
        "has two dimensions and an integer element type; fix: state a `shape` of two sizes and "
        "an `element_type` of uint8, int8, uint16, int16, uint32 or int32 on the channel"
    )


# --- the background files ----------------------------------------------------------


def test_a_background_file_that_is_absent(tmp_path: Path) -> None:
    assert _stop(tmp_path, files={LIT: PIXELS}) == (
        f"facility: behaviour-invalid: channel {IMAGE} — `frame.background.file` names {DARK}, which "
        f"is no file of the facility tree; fix: add {DARK} or correct `frame.background.file`"
    )


def test_an_alternative_file_outside_the_tree(tmp_path: Path) -> None:
    np.save(tmp_path / "lit.npy", PIXELS)
    frame = _frame(
        background__alternatives=[{"file": "../lit.npy", "used_while": {"LAMP:mode": "Dim"}}]
    )

    assert _stop(tmp_path, _image(frame)) == (
        f"facility: behaviour-invalid: channel {IMAGE} — `frame.background.alternatives[0].file` "
        "names ../lit.npy, which is not a path inside the facility tree; fix: name a file by "
        "its path relative to the facility tree"
    )


@pytest.mark.parametrize(
    ("array", "problem"),
    [
        (
            np.zeros((6, 4), dtype=np.uint16),
            "it holds an array of shape (6, 4), and shape [4, 6] takes that shape or 24 elements "
            "in one dimension",
        ),
        (np.zeros((4, 6), dtype=np.uint8), "it holds uint8, and the channel states uint16"),
    ],
    ids=["shape", "type"],
)
def test_a_background_file_that_is_not_the_channels_array(
    tmp_path: Path, array: np.ndarray, problem: str
) -> None:
    text = _stop(tmp_path, files={DARK: PIXELS, LIT: array})

    assert f"value-invalid: channel {IMAGE} — `frame.background.alternatives[0].file` {LIT}: " in (
        text
    )
    assert problem in text


def test_a_background_file_that_is_text(tmp_path: Path) -> None:
    frame = _frame(background={"file": "simulation/frames/dark.csv"})

    assert _stop(tmp_path, _image(frame)) == (
        f"facility: behaviour-invalid: channel {IMAGE} — `frame.background.file` names "
        "simulation/frames/dark.csv, which is no NumPy array file; fix: name a file saved with "
        "NumPy, its name ending in .npy"
    )


# --- the channels that switch -------------------------------------------------------


@pytest.mark.parametrize(
    ("condition", "refusal"),
    [
        (
            {"SCREEN:in": "In", "LAMP:mode": "Dim"},
            "`frame.spot.shown_while` states 2 channels, not one",
        ),
        ({}, "`frame.spot.shown_while` states 0 channels, not one"),
        ({"BEAM:x": "In"}, "`frame.spot.shown_while` BEAM:x is float, not bool or enum"),
        ({"BEAM:shots": "In"}, "`frame.spot.shown_while` BEAM:shots is int, not bool or enum"),
    ],
    ids=["two", "none", "float", "int"],
)
def test_a_condition_that_is_not_one_bool_or_enum_channel(
    tmp_path: Path, condition: dict[str, str], refusal: str
) -> None:
    assert _refusal(tmp_path, spot__shown_while=condition) == f"value-invalid: {refusal}"


def test_a_condition_on_a_label_the_channel_does_not_have(tmp_path: Path) -> None:
    refusal = _refusal(tmp_path, spot__shown_while={"SCREEN:in": "Inserted"})

    assert refusal.startswith(
        "value-invalid: `frame.spot.shown_while` SCREEN:in label `Inserted`: "
    )


def test_an_alternative_is_held_to_the_same_rule(tmp_path: Path) -> None:
    alternatives = [{"file": LIT, "used_while": {"BEAM:x": "Bright"}}]

    assert _refusal(tmp_path, background__alternatives=alternatives) == (
        "value-invalid: `frame.background.alternatives[0].used_while` BEAM:x is float, not "
        "bool or enum"
    )


def test_a_condition_that_names_no_channel(tmp_path: Path) -> None:
    text = _stop(tmp_path, _image(_frame(spot__shown_while={"GONE": "In"})))

    assert "reference-missing" in text
    assert "`simulation.frame.spot.shown_while` names channel GONE" in text


# --- the spot ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("slot", "address", "held"),
    [
        ("centre__x", "SCREEN:in", "bool"),
        ("centre__y", "BEAM:name", "string"),
        ("size__x", "LAMP:mode", "enum"),
        ("size__y", IMAGE, "waveform"),
        ("intensity", "SCREEN:in", "bool"),
    ],
)
def test_a_spot_channel_that_holds_no_number(
    tmp_path: Path, slot: str, address: str, held: str
) -> None:
    dotted = slot.replace("__", ".")

    assert _refusal(tmp_path, **{f"spot__{slot}": address}) == (
        f"value-invalid: `frame.spot.{dotted}` {address} is {held}, not float or int"
    )


def test_a_spot_channel_that_does_not_exist(tmp_path: Path) -> None:
    text = _stop(tmp_path, _image(_frame(spot__size__x="GONE")))

    assert "reference-missing" in text
    assert "`simulation.frame.spot.size.x` names channel GONE" in text


@pytest.mark.parametrize(
    ("slot", "value"),
    [
        ("counts_per_unit", 0),
        ("counts_per_unit", -3.0),
        ("counts_per_unit", float("inf")),
        ("length_per_pixel__x", 0),
        ("length_per_pixel__y", -0.5),
        ("length_per_pixel__y", float("nan")),
    ],
)
def test_a_factor_that_is_no_number_above_zero(tmp_path: Path, slot: str, value: float) -> None:
    dotted = slot.replace("__", ".")

    assert _refusal(tmp_path, **{f"spot__{slot}": value}) == (
        f"value-invalid: `frame.spot.{dotted}` is {value}, not a number above 0"
    )


def test_a_centre_pixel_that_is_not_finite(tmp_path: Path) -> None:
    assert _refusal(tmp_path, spot__centre_pixel={"x": float("inf"), "y": 1.0}) == (
        "value-invalid: `frame.spot.centre_pixel.x` is inf, not a finite number"
    )


# --- noise and ceiling -------------------------------------------------------------


def test_a_noise_that_is_not_finite(tmp_path: Path) -> None:
    assert _refusal(tmp_path, noise=float("inf")) == (
        "value-invalid: `frame.noise` is inf, not a number at or above 0"
    )


@pytest.mark.parametrize(
    ("element_type", "ceiling", "most"),
    [("uint16", 65536, 65535), ("int16", 40000, 32767), ("uint8", 4095, 255)],
)
def test_a_ceiling_above_what_a_pixel_holds(
    tmp_path: Path, element_type: str, ceiling: int, most: int
) -> None:
    files = {DARK: PIXELS.astype(element_type), LIT: PIXELS.astype(element_type)}
    image = _image(_frame(ceiling=ceiling), element_type=element_type)

    assert _stop(tmp_path, image, files=files) == (
        f"facility: value-invalid: channel {IMAGE} — `frame.ceiling` is {ceiling}, and a pixel "
        f"of {element_type} holds {most} at most; fix: state `frame.ceiling` from 1 to {most}, "
        "or remove it for the most the element type holds"
    )


# --- the view ----------------------------------------------------------------------


def _carried(source: Path) -> str:
    return f"{ARRAYS_DIR}/{hashlib.sha256(source.read_bytes()).hexdigest()[:16]}.npy"


def _view(tmp_path: Path, frame: dict[str, Any] | None = None) -> Path:
    facility = tmp_path / "facility"
    _save(facility, DARK)
    _save(facility, LIT, PIXELS + 100)
    channels = {IMAGE: _image(frame), **OTHERS}
    return served_tree(tmp_path, readings=list(channels), channels=channels)


def test_the_view_carries_each_background_as_a_file(tmp_path: Path) -> None:
    view = _view(tmp_path)
    dark, lit = tmp_path / "facility" / DARK, tmp_path / "facility" / LIT

    document = json.loads((view / BEHAVIOURS_FILE).read_text(encoding="utf-8"))

    assert document["schema"] == BEHAVIOURS_SCHEMA
    assert document["behaviours"][IMAGE]["frame"] == {
        **FRAME,
        "background": {
            "array": _carried(dark),
            "alternatives": [{"array": _carried(lit), "used_while": {"LAMP:mode": "Bright"}}],
        },
    }
    assert (view / _carried(dark)).read_bytes() == dark.read_bytes()
    assert (view / _carried(lit)).read_bytes() == lit.read_bytes()
    assert SimulatorView(view).behaviour(IMAGE)["frame"]["background"]["array"] == _carried(dark)


def test_a_frame_without_a_background_leaves_the_view_without_arrays(tmp_path: Path) -> None:
    view = _view(tmp_path, {"spot": SPOT})

    document = json.loads((view / BEHAVIOURS_FILE).read_text(encoding="utf-8"))

    assert document["schema"] == BEHAVIOURS_SCHEMA
    assert document["behaviours"][IMAGE]["frame"] == {"spot": SPOT}
    assert not (view / ARRAYS_DIR).exists()


@pytest.mark.parametrize(
    "named", ["../outside.npy", "decks/frame.npy", f"{ARRAYS_DIR}/absent.npy", 7, None]
)
def test_the_reader_refuses_a_frame_array_the_view_does_not_hold(
    tmp_path: Path, named: Any
) -> None:
    view = _view(tmp_path)
    path = view / BEHAVIOURS_FILE
    document = json.loads(path.read_text(encoding="utf-8"))
    document["behaviours"][IMAGE]["frame"]["background"]["alternatives"][0]["array"] = named
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ViewSchemaError, match="states `frame`"):
        SimulatorView(view).document(BEHAVIOURS_FILE)
