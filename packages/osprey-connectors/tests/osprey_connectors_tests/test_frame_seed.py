"""A waveform whose seed states ``frame`` posts a picture computed at each post.

The picture is a background, a spot whose centre, size and intensity other
channels state, and noise, as whole counts from 0 to a ceiling. The tests here
hold the composite to where the spot sits, what hides it, which background is
under it, that one post is one picture however often it is read, and that a
view with no ``frame`` is the view it was.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osprey_connectors.simulation import _frame as frames
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.texture import TextureModel
from osprey_connectors.simulation.view import SCHEMAS, SEEDS_ARRAYS_SCHEMA

IMAGE = "CAM:image"
COUNTER = "CAM:counter"
ACQUIRE = "CAM:acquire"
SCREEN = "SCREEN:in"
LAMP = "LAMP:mode"
X, Y, SX, SY, CHARGE = "BEAM:x", "BEAM:y", "BEAM:sx", "BEAM:sy", "BEAM:charge"
DARK = "arrays/00000000000000da.npy"
LIT = "arrays/0000000000000011.npy"
ROWS, COLUMNS = 21, 31
#: An instant on the grid of the rate the tests state.
T0 = 1_000_000.0

SPOT: dict[str, Any] = {
    "centre": {"x": X, "y": Y},
    "size": {"x": SX, "y": SY},
    "intensity": CHARGE,
    "counts_per_unit": 1000.0,
    "length_per_pixel": {"x": 0.5, "y": 0.25},
}


def _channel(address: str, value_type: str = "float", **fields: Any) -> dict[str, Any]:
    role = fields.pop("role", "setpoint")
    channel = {
        "address": address,
        "role": role,
        "pair": address if role == "setpoint" else None,
        "value_type": value_type,
        "unit": None,
        "description": None,
        "writable": role == "setpoint",
        "value_range": None,
        "owner": "texture",
        **fields,
    }
    if value_type == "waveform":
        channel.setdefault("shape", [ROWS, COLUMNS])
        channel.setdefault("element_type", "uint16")
    return channel


def _view(
    tmp_path: Path,
    frame: dict[str, Any] | None,
    *,
    element_type: str = "uint16",
    start: dict[str, Any] | None = None,
) -> Path:
    """A camera whose image states ``frame``, and the channels a frame reads."""
    channels = [
        _channel(IMAGE, "waveform", role="readback", element_type=element_type),
        _channel(COUNTER, "int", role="readback"),
        _channel(ACQUIRE, "bool", options=["Done", "Acquire"]),
        _channel(SCREEN, "bool", options=["Out", "In"]),
        _channel(LAMP, "enum", options=["Off", "Dim", "Bright"]),
        *(_channel(address) for address in (X, Y, SX, SY, CHARGE)),
    ]
    nominal = {ACQUIRE: "Acquire", SCREEN: "In", LAMP: "Off", X: 0.0, Y: 0.0, SX: 1.0, SY: 0.5}
    nominal.update({CHARGE: 2.0, **(start or {})})
    seeds: dict[str, Any] = {address: {"nominal": value} for address, value in nominal.items()}
    seeds[IMAGE] = {"stream": {"rate_hz": 1.0, "enable": ACQUIRE}}
    if frame is None:
        seeds[IMAGE]["nominal_array"] = DARK
    else:
        seeds[IMAGE]["frame"] = frame
    seeds[COUNTER] = {"counts": IMAGE}
    documents = {
        "served_models.json": {"models": ["texture"]},
        "addresses.json": {"channels": [c["address"] for c in channels], "status": []},
        "variables.json": {"code": "T", "models": [], "channels": channels},
        "seeds.json": {"seeds": seeds},
        "scenarios.json": {"scenarios": [{"name": "nominal"}]},
    }
    view = tmp_path / "simulator"
    (view / "arrays").mkdir(parents=True)
    np.save(view / DARK, np.full((ROWS, COLUMNS), 100, dtype=element_type))
    np.save(view / LIT, np.full((ROWS, COLUMNS), 900, dtype=element_type))
    for name, document in documents.items():
        schema = SEEDS_ARRAYS_SCHEMA if name == "seeds.json" else SCHEMAS[name]
        (view / name).write_text(json.dumps({"schema": schema, **document}), encoding="utf-8")
    return view


class _Clock:
    def __init__(self, t_s: float = T0 + 0.25) -> None:
        self.t_s = t_s

    def __call__(self) -> float:
        return self.t_s


class _Camera:
    """A composite on a camera's view, stepped from post to post."""

    def __init__(self, tmp_path: Path, frame: dict[str, Any] | None, **options: Any) -> None:
        self.clock = _Clock()
        self.composite = Composite(
            _view(tmp_path, frame, **options),
            clock=self.clock,
            model_log=False,
            evolve=True,
            streams=True,
        )
        self.composite.advance()
        self.posts = 0

    def post(self) -> np.ndarray:
        """Advance to the next post and read the picture it shows."""
        self.posts += 1
        self.clock.t_s = T0 + self.posts
        self.composite.advance()
        assert IMAGE in self.composite.emitted()
        return self.read()

    def read(self) -> np.ndarray:
        picture = np.asarray(self.composite.get([IMAGE])[IMAGE])
        return picture.reshape(ROWS, COLUMNS)

    def set(self, **values: Any) -> None:
        self.composite.set(values)


def _peak(picture: np.ndarray) -> tuple[int, int]:
    row, column = np.unravel_index(int(np.argmax(picture)), picture.shape)
    return int(row), int(column)


# --- the spot ----------------------------------------------------------------------


def test_a_spot_at_zero_sits_on_the_middle_pixel(tmp_path: Path) -> None:
    picture = _Camera(tmp_path, {"spot": SPOT}).post()

    assert _peak(picture) == (10, 15)
    assert picture.dtype == np.uint16


@pytest.mark.parametrize(
    ("x", "y", "flip", "pixel"),
    [
        (2.0, 0.0, {}, (10, 19)),
        (0.0, 1.0, {}, (14, 15)),
        (2.0, 1.0, {"x": True}, (14, 11)),
        (2.0, 1.0, {"y": True}, (6, 19)),
        (-3.0, -1.5, {"x": True, "y": True}, (16, 21)),
    ],
    ids=["along-x", "along-y", "flip-x", "flip-y", "flip-both"],
)
def test_a_position_is_a_pixel_by_the_length_per_pixel_and_the_flip(
    tmp_path: Path, x: float, y: float, flip: dict[str, bool], pixel: tuple[int, int]
) -> None:
    camera = _Camera(tmp_path, {"spot": {**SPOT, "flip": flip}}, start={X: x, Y: y})

    assert _peak(camera.post()) == pixel


def test_the_centre_pixel_is_where_a_spot_at_zero_sits(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {"spot": {**SPOT, "centre_pixel": {"x": 4, "y": 7}}})

    assert _peak(camera.post()) == (7, 4)


def test_the_counts_of_the_spot_are_the_intensity_times_the_factor(tmp_path: Path) -> None:
    picture = _Camera(tmp_path, {"spot": SPOT}).post()

    # 2.0 of the intensity at 1000 counts per unit, less what rounding to whole counts moves.
    assert abs(int(picture.sum()) - 2000) <= 25


def test_the_size_is_the_rms_of_the_spot_in_pixels(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {"spot": {**SPOT, "counts_per_unit": 1e5}})

    picture = camera.post().astype(np.float64)

    across, down = picture.sum(axis=0), picture.sum(axis=1)
    columns, rows = np.arange(COLUMNS), np.arange(ROWS)
    rms_x = np.sqrt((across * (columns - 15) ** 2).sum() / across.sum())
    rms_y = np.sqrt((down * (rows - 10) ** 2).sum() / down.sum())
    # 1.0 at 0.5 per pixel and 0.5 at 0.25 per pixel: two pixels each, plus a pixel's own width.
    assert rms_x == pytest.approx(np.sqrt(4 + 1 / 12), rel=1e-2)
    assert rms_y == pytest.approx(np.sqrt(4 + 1 / 12), rel=1e-2)


def test_the_spot_follows_the_channels_at_the_next_post(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {"spot": SPOT})
    first = camera.post()

    camera.set(**{X: 2.0})
    assert np.array_equal(camera.read(), first)

    assert _peak(camera.post()) == (10, 19)


@pytest.mark.parametrize(
    "start",
    [{CHARGE: 0.0}, {CHARGE: -1.0}, {SX: 0.0}, {SY: -0.5}, {X: 1e9}],
    ids=["no-intensity", "negative-intensity", "no-size", "negative-size", "off-the-picture"],
)
def test_no_spot_is_drawn_from_numbers_that_state_none(
    tmp_path: Path, start: dict[str, float]
) -> None:
    picture = _Camera(tmp_path, {"spot": SPOT}, start=start).post()

    assert not picture.any()


def test_a_spot_is_shown_only_while_its_channel_reads_the_label(tmp_path: Path) -> None:
    camera = _Camera(
        tmp_path, {"spot": {**SPOT, "shown_while": {SCREEN: "In"}}}, start={SCREEN: "Out"}
    )

    assert not camera.post().any()
    camera.set(**{SCREEN: "In"})
    assert _peak(camera.post()) == (10, 15)
    camera.set(**{SCREEN: "Out"})
    assert not camera.post().any()


# --- the background ----------------------------------------------------------------


def _backgrounds() -> dict[str, Any]:
    return {
        "background": {
            "array": DARK,
            "alternatives": [
                {"array": LIT, "used_while": {LAMP: "Bright"}},
                {"array": DARK, "used_while": {LAMP: {"label": "Dim"}}},
            ],
        }
    }


def test_the_background_is_the_default_until_an_alternative_holds(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, _backgrounds())

    assert np.array_equal(camera.post(), np.full((ROWS, COLUMNS), 100))
    camera.set(**{LAMP: "Bright"})
    assert np.array_equal(camera.post(), np.full((ROWS, COLUMNS), 900))
    camera.set(**{LAMP: "Dim"})
    assert np.array_equal(camera.post(), np.full((ROWS, COLUMNS), 100))


def test_the_spot_is_added_to_the_background(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {**_backgrounds(), "spot": SPOT})

    picture = camera.post()

    assert picture.min() == 100
    assert _peak(picture) == (10, 15)
    assert abs(int(picture.sum()) - 100 * ROWS * COLUMNS - 2000) <= 25


def test_a_frame_without_a_background_starts_from_zero(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {})

    assert not camera.read().any()
    assert not camera.post().any()


def test_before_the_first_post_the_channel_holds_the_default_background(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, _backgrounds())

    held = camera.composite.held([IMAGE])[IMAGE]

    assert np.array_equal(held, np.full(ROWS * COLUMNS, 100))


# --- the ceiling -------------------------------------------------------------------


def test_the_picture_is_cut_at_the_ceiling(tmp_path: Path) -> None:
    frame = {**_backgrounds(), "spot": {**SPOT, "counts_per_unit": 1e7}, "ceiling": 4095}

    picture = _Camera(tmp_path, frame).post()

    assert picture.max() == 4095
    assert (picture == 4095).sum() > 9
    assert picture.min() == 100


def test_without_a_ceiling_the_element_type_is_the_ceiling(tmp_path: Path) -> None:
    frame = {"spot": {**SPOT, "counts_per_unit": 1e9}}

    assert _Camera(tmp_path, frame).post().max() == 65535


def test_a_signed_picture_is_cut_at_zero_and_at_its_most(tmp_path: Path) -> None:
    frame = {**_backgrounds(), "spot": {**SPOT, "counts_per_unit": 1e9}, "noise": 300.0}

    picture = _Camera(tmp_path, frame, element_type="int16").post()

    assert picture.dtype == np.int16
    assert picture.max() == 32767
    assert picture.min() == 0


def test_a_background_above_the_ceiling_is_cut_too(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {**_backgrounds(), "ceiling": 500}, start={LAMP: "Bright"})

    assert np.array_equal(camera.post(), np.full((ROWS, COLUMNS), 500))


# --- noise, and one picture per post -----------------------------------------------


def test_noise_has_the_stated_rms_about_the_background(tmp_path: Path) -> None:
    picture = _Camera(tmp_path, {**_backgrounds(), "noise": 5.0}).post().astype(np.float64)

    assert picture.mean() == pytest.approx(100.0, abs=1.0)
    assert picture.std() == pytest.approx(5.0, rel=0.15)


def test_a_post_read_again_is_the_same_picture(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {**_backgrounds(), "spot": SPOT, "noise": 5.0})
    posted = camera.post()

    camera.clock.t_s += 0.4
    camera.set(**{X: 3.0, LAMP: "Bright"})

    assert np.array_equal(camera.read(), posted)


def test_the_next_post_is_another_picture_when_there_is_noise(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {**_backgrounds(), "noise": 5.0})

    first, second = camera.post(), camera.post()

    assert not np.array_equal(first, second)


def test_the_picture_of_a_post_is_the_same_in_another_run(tmp_path: Path) -> None:
    frame = {**_backgrounds(), "spot": SPOT, "noise": 5.0}
    one, other = _Camera(tmp_path / "a", frame), _Camera(tmp_path / "b", frame)
    one.post()

    # The second post of one run and of another that made its first late.
    other.clock.t_s = T0 + 1.6
    other.composite.advance()
    other.composite.emitted()
    other.posts = 1

    assert np.array_equal(one.post(), other.post())


def test_without_noise_an_unchanged_picture_is_posted_as_the_same_array(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {**_backgrounds(), "spot": SPOT})

    first = camera.composite.get([IMAGE])[IMAGE]
    camera.post()
    second = camera.composite.get([IMAGE])[IMAGE]
    camera.post()
    third = camera.composite.get([IMAGE])[IMAGE]

    assert np.shares_memory(second, third)
    assert np.array_equal(first, second)


def test_a_picture_with_no_spot_and_no_noise_is_the_background_itself(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, _backgrounds(), start={SCREEN: "Out"})
    held = camera.composite.held([IMAGE])[IMAGE]

    camera.post()

    assert np.shares_memory(camera.composite.get([IMAGE])[IMAGE], held)


def test_a_posted_picture_is_read_only(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {"spot": SPOT, "noise": 2.0})
    camera.post()

    assert not np.asarray(camera.composite.get([IMAGE])[IMAGE]).flags.writeable


# --- the stream it sits on ---------------------------------------------------------


def test_the_posts_are_counted_as_before(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {**_backgrounds(), "spot": SPOT, "noise": 5.0})

    for _ in range(3):
        camera.post()

    assert camera.composite.get([COUNTER])[COUNTER] == 3
    assert camera.composite.stream_posts([IMAGE]) == {IMAGE: 3}
    assert camera.composite.next_deadline() == T0 + 4.0


def test_a_stream_switched_off_keeps_its_last_picture(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {**_backgrounds(), "spot": SPOT, "noise": 5.0})
    posted = camera.post()

    camera.set(**{ACQUIRE: "Done", X: 3.0})
    camera.clock.t_s = T0 + 7.5
    camera.composite.advance()

    assert camera.composite.emitted() == frozenset()
    assert np.array_equal(camera.read(), posted)


def test_a_reset_starts_from_the_background_again(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, {**_backgrounds(), "noise": 5.0})
    camera.post()

    camera.composite.reset()

    assert camera.composite.get([COUNTER])[COUNTER] == 0
    assert np.array_equal(
        camera.composite.held([IMAGE])[IMAGE], np.full(ROWS * COLUMNS, 100, dtype=np.uint16)
    )


def test_a_view_without_a_frame_posts_the_held_array(tmp_path: Path) -> None:
    camera = _Camera(tmp_path, None)
    held = camera.composite.held([IMAGE])[IMAGE]

    camera.post()
    camera.set(**{X: 3.0, LAMP: "Bright"})
    camera.post()

    assert np.shares_memory(camera.composite.get([IMAGE])[IMAGE], held)


# --- a channel another model serves ------------------------------------------------


def _texture(tmp_path: Path, frame: dict[str, Any]) -> TextureModel:
    view = _view(tmp_path, frame)
    variables = json.loads((view / "variables.json").read_text(encoding="utf-8"))
    seeds = json.loads((view / "seeds.json").read_text(encoding="utf-8"))
    for channel in variables["channels"]:
        if channel["address"] in (CHARGE, SCREEN):
            channel["owner"] = "CHAIN"
    variables["models"] = [{"name": "CHAIN", "served": True}]
    return TextureModel(variables, seeds, clock=_Clock(), view_dir=view)


def test_a_channel_the_texture_does_not_hold_is_read_through_its_owner(tmp_path: Path) -> None:
    model = _texture(tmp_path, {"spot": {**SPOT, "shown_while": {SCREEN: "In"}}})
    served = {CHARGE: 3.0, SCREEN: "In"}
    model._read_others_with(served.get)

    picture = np.asarray(model.get([IMAGE])[IMAGE])

    assert _peak(picture) == (10, 15)
    assert abs(int(picture.sum()) - 3000) <= 25


@pytest.mark.parametrize(
    "served",
    [{}, {CHARGE: float("nan"), SCREEN: "In"}, {CHARGE: 3.0}, {CHARGE: 3.0, SCREEN: "Out"}],
    ids=["nothing", "nan", "no-condition", "other-label"],
)
def test_a_channel_that_reads_nothing_draws_no_spot(tmp_path: Path, served: dict[str, Any]) -> None:
    model = _texture(tmp_path, {"spot": {**SPOT, "shown_while": {SCREEN: "In"}}})
    model._read_others_with(served.get)

    assert not np.asarray(model.get([IMAGE])[IMAGE]).any()


def test_a_texture_alone_draws_no_spot_from_a_channel_it_does_not_hold(tmp_path: Path) -> None:
    model = _texture(tmp_path, {"spot": SPOT})

    assert not np.asarray(model.get([IMAGE])[IMAGE]).any()


# --- the arithmetic ----------------------------------------------------------------


def test_only_the_pixels_near_the_spot_are_computed() -> None:
    spot = frames.Spot(x=0.0, y=0.0, size_x=2.0, size_y=1.0, counts=1e4)

    window = frames.spot_window(spot, (2000, 3000), length_per_pixel=(1.0, 1.0))

    assert window is not None
    assert window.counts.shape == (2 * 5 + 2, 2 * 10 + 2)
    assert (window.row, window.column) == (994, 1489)
    assert window.counts.sum() == pytest.approx(1e4, rel=1e-5)


def test_a_spot_half_off_the_picture_lays_half_its_counts() -> None:
    spot = frames.Spot(x=-4.5, y=0.0, size_x=1.0, size_y=1.0, counts=1000.0)

    window = frames.spot_window(spot, (9, 9), length_per_pixel=(1.0, 1.0))

    assert window is not None
    assert window.column == 0
    assert window.counts.sum() == pytest.approx(500.0, rel=1e-4)
