"""The array of a ``frame`` seed: a background, a spot on it and noise, as whole counts.

A waveform channel whose behaviour states ``frame`` posts a picture computed at
each post: the background, plus a spot whose centre, size and intensity other
channels state, plus noise drawn per pixel, cut to the range from 0 to the
ceiling and cast to the channel's element type.

The module is private: the package's public names are those of its first
contract release, and a ``frame`` is read from a seed by its key.

The picture has ``shape[0]`` rows and ``shape[1]`` columns. A length along x
runs along a row, from column to column, and a length along y from row to
row; ``flip`` turns the direction of either. A pixel is counted from 0 and
its number names its middle, so pixel 3 covers 2.5 to 3.5.

The spot is a Gaussian in both directions. Its counts are spread over the
pixels by the share of the Gaussian that falls on each, so the sum over the
pixels is the stated intensity times ``counts_per_unit`` whatever the size,
as far as the picture holds the spot. Only the pixels within
:data:`WINDOW_SIGMAS` sizes of the centre are computed.

The noise of one pixel of one post is a function of the channel, the instant
of the post and the pixel alone (:func:`~osprey_connectors.simulation.series.keyed_normals`),
so the same post computed again is the same picture.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NotRequired, TypedDict

import numpy as np
import numpy.typing as npt

from osprey_connectors.simulation import _typed_arrays, series

__all__ = ["FrameRecord", "FrameSpot", "Spot", "compose", "spot_window"]

#: How many sizes to either side of its centre a spot is computed over.
WINDOW_SIGMAS = 5.0

_NOISE_SUBKEY = b":frame:"
_MS_PER_S = 1000.0


class FrameAlternative(TypedDict):
    """A background of a ``frame`` seed used while a channel reads a label."""

    array: str
    used_while: Mapping[str, object]


class FrameBackground(TypedDict):
    """The background of a ``frame`` seed: an array file under the view, and its alternatives."""

    array: str
    alternatives: NotRequired[Sequence[FrameAlternative]]


class FrameChannels(TypedDict):
    """Two channels of a ``frame`` seed's spot, one along x and one along y."""

    x: str
    y: str


class FrameNumbers(TypedDict):
    """Two numbers of a ``frame`` seed's spot, one along x and one along y."""

    x: float
    y: float


class FrameFlip(TypedDict, total=False):
    """Whether x runs against the columns and y against the rows of a ``frame``."""

    x: bool
    y: bool


class FrameSpot(TypedDict):
    """The spot of a ``frame`` seed: the channels it reads and how lengths lie on the pixels."""

    shown_while: NotRequired[Mapping[str, object]]
    centre: FrameChannels
    size: FrameChannels
    intensity: str
    counts_per_unit: float
    length_per_pixel: FrameNumbers
    centre_pixel: NotRequired[FrameNumbers]
    flip: NotRequired[FrameFlip]


class FrameRecord(TypedDict, total=False):
    """A ``frame`` seed: what the array of each post of a waveform is computed from."""

    background: FrameBackground
    spot: FrameSpot
    noise: float
    ceiling: int


@dataclass(frozen=True)
class Spot:
    """A spot as the channels state it at one post.

    Attributes:
        x: The centre along x, in the length unit of ``length_per_pixel``.
        y: The centre along y.
        size_x: The rms size along x.
        size_y: The rms size along y.
        counts: The counts of the whole spot.
    """

    x: float
    y: float
    size_x: float
    size_y: float
    counts: float

    @property
    def drawn(self) -> bool:
        """Whether there is a spot to draw: every number finite, sizes and counts above 0."""
        numbers = (self.x, self.y, self.size_x, self.size_y, self.counts)
        return (
            all(math.isfinite(number) for number in numbers)
            and self.size_x > 0
            and self.size_y > 0
            and self.counts > 0
        )


@dataclass(frozen=True)
class Window:
    """The counts of a spot on the rows and columns it reaches.

    Attributes:
        row: The first row.
        column: The first column.
        counts: The counts per pixel, rows by columns, from ``row`` and ``column`` on.
    """

    row: int
    column: int
    counts: npt.NDArray[np.float64]


def _shares(centre: float, sigma: float, pixels: int) -> tuple[int, npt.NDArray[np.float64]]:
    """The first pixel a Gaussian reaches along one direction, and its share on each from there.

    Returns ``(0, empty)`` when the Gaussian reaches no pixel.
    """
    first = max(math.floor(centre - WINDOW_SIGMAS * sigma), 0)
    last = min(math.ceil(centre + WINDOW_SIGMAS * sigma), pixels - 1)
    if last < first:
        return 0, np.zeros(0, dtype=np.float64)
    scale = sigma * math.sqrt(2.0)
    below = np.array(
        [math.erf((edge - 0.5 - centre) / scale) for edge in range(first, last + 2)],
        dtype=np.float64,
    )
    return first, 0.5 * np.diff(below)


def spot_window(
    spot: Spot,
    shape: tuple[int, int],
    *,
    length_per_pixel: tuple[float, float],
    centre_pixel: tuple[float, float] | None = None,
    flip: tuple[bool, bool] = (False, False),
) -> Window | None:
    """The counts ``spot`` lays on a picture of ``shape``, on the pixels it reaches.

    Args:
        spot: The spot.
        shape: The picture's rows and columns.
        length_per_pixel: The length one pixel covers along x and along y.
        centre_pixel: The column and the row a spot at x = 0, y = 0 sits on;
            the middle of the picture when ``None``.
        flip: Whether x runs against the columns, and y against the rows.

    Returns:
        The window, or ``None`` when there is no spot to draw or it reaches no pixel.
    """
    if not spot.drawn:
        return None
    rows, columns = shape
    column_0, row_0 = centre_pixel or ((columns - 1) / 2.0, (rows - 1) / 2.0)
    along_x = (-1.0 if flip[0] else 1.0) / length_per_pixel[0]
    along_y = (-1.0 if flip[1] else 1.0) / length_per_pixel[1]
    column, across = _shares(
        column_0 + along_x * spot.x, spot.size_x / length_per_pixel[0], columns
    )
    row, down = _shares(row_0 + along_y * spot.y, spot.size_y / length_per_pixel[1], rows)
    if not across.size or not down.size:
        return None
    return Window(row, column, spot.counts * np.outer(down, across))


def compose(
    background: _typed_arrays.StoredArray,
    shape: tuple[int, int],
    window: Window | None,
    *,
    noise: float = 0.0,
    key: bytes = b"",
    t_s: float = 0.0,
    ceiling: int,
) -> _typed_arrays.StoredArray:
    """The picture of one post: ``background`` plus ``window`` plus noise, as whole counts.

    Args:
        background: The background, flat and read-only, of the element type.
        shape: The picture's rows and columns.
        window: The spot's counts, or ``None`` for none.
        noise: The rms of the noise, in counts; 0 for none.
        key: The channel's key for the noise
            (:func:`~osprey_connectors.simulation.series.channel_key_bytes`).
        t_s: The instant of the post, in epoch seconds.
        ceiling: The most a pixel holds.

    Returns:
        The picture, flat and read-only, of the background's element type:
        ``background`` itself when there is neither a spot nor noise. With a
        spot alone, only the spot's pixels are computed.
    """
    if window is None and not noise:
        return background
    rows, columns = shape
    if not noise:
        assert window is not None
        picture = background.reshape(rows, columns).copy()
        height, width = window.counts.shape
        part = picture[window.row : window.row + height, window.column : window.column + width]
        part[...] = _counts(part.astype(np.float64) + window.counts, ceiling, picture.dtype)
        return _typed_arrays.frozen(picture)
    counter = math.floor(t_s * _MS_PER_S + 0.5)
    levels = series.keyed_normals(
        key + _NOISE_SUBKEY + str(counter).encode(), np.arange(rows * columns, dtype=np.int64)
    )
    levels *= noise
    np.add(levels, background, out=levels)
    if window is not None:
        height, width = window.counts.shape
        levels.reshape(rows, columns)[
            window.row : window.row + height, window.column : window.column + width
        ] += window.counts
    return _typed_arrays.frozen(_counts(levels, ceiling, background.dtype))


def _counts(
    levels: npt.NDArray[np.float64], ceiling: int, dtype: np.dtype[np.generic[object]]
) -> _typed_arrays.StoredArray:
    """``levels`` as whole counts from 0 to ``ceiling``, of ``dtype``."""
    whole = np.rint(levels)
    np.clip(whole, 0, ceiling, out=whole)
    return whole.astype(dtype)
