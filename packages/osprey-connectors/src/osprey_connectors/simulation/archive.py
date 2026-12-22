"""Materializing a deployment's archive: the base seed and its fingerprint.

A deployment that serves simulated channels needs history for them, and the
honest way to have history is to *store* it. This module computes that stored
history and writes it: one document per timestamp carrying every channel, over
a two-tier grid reaching back the configured retention, in the schema
``MongoDBArchiverConnector`` already reads.

The values are not this module's invention. Every channel is read from the
archive composite (:func:`build`), the simulator view's composite at the start
state of the active scenario set, evaluated at each document's own absolute
timestamp. Every sample is a pure function of ``(channel, epoch seconds)``
under that set, so a document written here at time T holds exactly what the
composite serves at T: generated history and the served machine are one world
rather than two plausible ones.

Three pieces of the design are worth stating outright:

* **Two tiers, one grid.** The coarse tier spans the full retention window; the
  dense tier adds samples *between* its points over the recent span. They are
  built from one epoch-aligned grid and the dense tier skips timestamps the
  coarse tier already owns, so no timestamp is written twice — the schema is one
  document per timestamp and a duplicate would be a second, competing sample.

* **Retention is per document, not per collection.** Each document carries an
  ``expireAt`` that a TTL index acts on, stamped by the tier that produced it.
  A coarse sample lives for the retention span, a dense one until it ages out
  of the dense span, and a document with no stamp at all never expires — which
  is what lets a later scenario rewrite protect the windows it touches by
  simply removing the field.

* **Reseeding is a decision, not a default.** A seed manifest records the knobs
  the store was built with, and :func:`compare_fingerprint` reports match,
  mismatch or absence. The seed instant is stored but deliberately excluded from
  the comparison — it differs on every deploy, and including it would make every
  deploy a reseed.

This module opens no store: the functions that talk to one take a collection
handle their caller opened, and the driver's encoder is imported only where an
unchanging trace is encoded once for all its documents, and only if it is
installed. That keeps an optional dependency optional, and leaves the grid, the fingerprint and the synthesis — the parts
worth reasoning about — pure and testable with no store at all.

**The archive composite.** :func:`build` reads a simulator view's history
through a composite of its own, built at the start state of one active
scenario set: the set's active writes, never a session write. The composite is
read once, one solve per physics model, and :class:`ArchiveComposite` then
computes every timestamp from those held values: the active scenarios'
archiver events, then the texture's drift, couplings and keyed noise, the
physics engine's readout and the clamp, as the composite serves them. Samples
are in the wire representation, so a ``bool`` or ``enum`` channel archives its
option index. ``lume`` is imported inside :func:`build` only.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from osprey_connectors.archiver._field_names import field_name
from osprey_connectors.errors import ChannelNotFoundError
from osprey_connectors.logger import get_logger
from osprey_connectors.simulation import pulse, topoff
from osprey_connectors.simulation import values as channel_values
from osprey_connectors.simulation.series import (
    apply_events,
    epoch_seconds_array,
    event_positions,
)
from osprey_connectors.simulation.state import (
    ACTIVE_SCENARIOS_FILENAME,
    resolve_active_scenarios,
)
from osprey_connectors.simulation.view import BEHAVIOURS_FILE, VARIABLES_FILE, SimulatorView

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zoneinfo import ZoneInfo

    from pymongo.collection import Collection

    from osprey_connectors.simulation.composite import Composite
    from osprey_connectors.simulation.records import (
        ArchiverEvent,
        ChannelRecord,
        PulseRecord,
        ScenarioRecord,
        TopoffRecord,
    )

logger = get_logger("archive")

__all__ = [
    "DATE_FIELD",
    "EXPIRE_FIELD",
    "MANIFEST_ID",
    "REDUCTION_FIELD",
    "ArchiveComposite",
    "FingerprintComparison",
    "SeedKnobs",
    "SeedReport",
    "SeedState",
    "StoredWaveform",
    "build",
    "compare_fingerprint",
    "oldest_sample",
    "scenario_events",
    "seed_base",
    "seed_fingerprint",
    "tier_expiry",
    "waveform_collection",
    "waveform_document",
]

#: ``_id`` of the seed-manifest document. A fixed id makes writing it an upsert
#: and reading it a primary-key lookup, and makes a second manifest impossible.
MANIFEST_ID = "osprey:seed_manifest"

#: Bumped when the meaning of a stored document changes in a way that makes an
#: existing store wrong rather than merely differently configured. It is part of
#: the fingerprint, so a bump reseeds every deployment on upgrade.
_SEED_SCHEMA_VERSION = 2

#: Field naming the instant a document's sample was taken. The connector queries
#: and sorts on it; the manifest document deliberately has none, which is what
#: keeps it out of every archiver read without needing a filter.
DATE_FIELD = "date"

#: Field the TTL index acts on. A document without it never expires.
EXPIRE_FIELD = "expireAt"

#: Field of a waveform document that states how a reduced trace was stored:
#: the channel's ``shape``, the ``stored_shape``, the ``factors`` per axis and
#: ``values``, which is ``mean``. A trace stored whole has no such field.
REDUCTION_FIELD = "reduction"

#: What the archive does with a waveform above ``waveform_max_elements``:
#: leave the channel out, or store it as block means.
_OVERSIZE_MODES = ("omit", "downsample")

#: The most elements one stored trace may have. A trace is a BSON array of
#: doubles, which costs up to 16 bytes an element (a type byte, the index as a
#: key of up to six digits, its terminator and the 8-byte double), so a trace
#: of this many is 15.9 MB and the last one under the store's 16 MiB document
#: limit with its date, expiry and reduction beside it.
_MAX_STORED_ELEMENTS = 1_000_000

#: Stored waveform elements one insert of the seed carries, about 32 MB of
#: documents. The store's driver encodes an insert whole before sending it, so
#: this, times the inserts in flight, is what the seed holds of large traces.
_WAVEFORM_BATCH_ELEMENTS = 2_000_000

#: The size of the waveform archive, before the store compresses it, above
#: which the cost note of a build warns. The store compresses a camera frame
#: to between a sixth and a third, so this is tens of gigabytes on disk: more
#: than a container volume is given without anyone deciding it.
_WAVEFORM_WARN_BYTES = 100 * 10**9

#: Timestamps synthesized in one pass. Sized so the value matrix of a full
#: channel set stays in the tens of megabytes: the whole point of chunking is
#: that a month of history for three thousand channels does not fit in memory
#: at once.
_DEFAULT_CHUNK_SIZE = 2000

#: Concurrent insert workers. The synthesis runs on the calling thread and the
#: inserts overlap it, which is the parallelism that matters here — the round
#: trip to the store, not the arithmetic.
_DEFAULT_WORKERS = 4


class SeedState(Enum):
    """What a store's manifest says about the seed it holds."""

    ABSENT = "absent"
    """No manifest document: the store holds no generated history (or was wiped)."""

    MATCH = "match"
    """The store was built with the knobs now in force. Nothing to do."""

    MISMATCH = "mismatch"
    """The store was built with different knobs, so its coverage no longer
    describes what the profile asks for. The store has to be rebuilt."""


@dataclass(frozen=True)
class FingerprintComparison:
    """The outcome of comparing a store's manifest against current knobs."""

    state: SeedState
    differences: tuple[tuple[str, object, object], ...] = ()
    """``(key, stored, expected)`` for each field that moved. Empty unless the
    state is :attr:`SeedState.MISMATCH`. Carried so the deploy step can *report*
    what changed rather than announcing an unexplained reseed."""

    generated_until: datetime | None = None
    """The instant the stored generated history ends, when there is one.
    Metadata: it is never compared (see the module docstring)."""

    def describe(self) -> str:
        """One line per changed knob, for a deploy-time report."""
        return "\n".join(
            f"  {key}: {stored!r} -> {expected!r}" for key, stored, expected in self.differences
        )


#: The knobs that shape the archive's time grid.
_GRID_KNOBS = ("retention_days", "hot_span_hours", "hot_cadence_sec", "tail_cadence_sec")

#: The knobs of a waveform stored as block means: its size and its cadence.
_REDUCED_KNOBS = ("waveform_reduced_elements", "waveform_reduced_cadence_sec")

#: The key that set one cadence for every archived waveform. Its successor
#: sets the cadence of the reduced ones alone, so a config that still states
#: it is refused: read as unstated, it would archive every image at the tail
#: cadence; read as its successor, every small waveform too.
_RETIRED_CADENCE_KNOB = "waveform_cadence_sec"
_RETIRED_CADENCE_MESSAGE = (
    "va_archiver.waveform_cadence_sec is now va_archiver.waveform_reduced_cadence_sec: "
    "it is the cadence of a waveform stored as block means, and a waveform stored whole "
    "is archived at tail_cadence_sec. Rename the key in the build profile and rebuild "
    "the project with `osprey build`."
)


@dataclass(frozen=True)
class StoredWaveform:
    """How the archive stores one waveform channel's trace.

    A trace is stored whole (every factor is 1) or as block means: the trace,
    in the channel's ``shape``, is cut along each axis into blocks of that
    axis's factor, and each stored element is the mean of one block. A length
    its factor does not divide ends in a shorter block, whose mean is taken
    over the elements it has, so no element is left out and none is counted
    twice. Every axis takes the same factor, capped at the axis's length, so
    an image keeps its aspect ratio.

    Attributes:
        shape: The channel's shape.
        factors: The block length along each axis.
    """

    shape: tuple[int, ...]
    factors: tuple[int, ...]

    @property
    def stored_shape(self) -> tuple[int, ...]:
        """The shape of the stored trace: each length over its factor, rounded up."""
        return tuple(
            -(-length // factor) for length, factor in zip(self.shape, self.factors, strict=True)
        )

    @property
    def reduced(self) -> bool:
        """Whether the stored trace is block means rather than the trace itself."""
        return any(factor > 1 for factor in self.factors)

    def reduce(
        self, values: Sequence[float] | npt.NDArray[np.generic[object]]
    ) -> npt.NDArray[np.float64]:
        """The stored trace of one read of the channel, flat, in row-major order.

        The means are float64 whatever the element type: the mean of a block of
        integers is seldom an integer, and a double holds it without rounding.
        A block holding a NaN has a NaN mean. The sums are taken straight from
        ``values``, so no float64 copy of the whole trace is made.

        Raises:
            ValueError: ``values`` does not have as many elements as ``shape``.
        """
        trace = np.asarray(values)
        if trace.size != math.prod(self.shape):
            raise ValueError(
                f"a trace of {trace.size} elements does not fill the shape {list(self.shape)}"
            )
        if not self.reduced:
            return trace.astype(np.float64, copy=False).reshape(-1)
        block: npt.NDArray[np.generic[object]] = trace.reshape(self.shape)
        counts = np.ones((), dtype=np.float64)
        for axis, (length, factor) in enumerate(zip(self.shape, self.factors, strict=True)):
            starts = np.arange(0, length, factor)
            if factor > 1:
                block = np.add.reduceat(block, starts, axis=axis, dtype=np.float64)
            sizes = np.minimum(starts + factor, length) - starts
            counts = np.multiply.outer(counts, sizes)
        means: npt.NDArray[np.float64] = np.divide(block, counts, dtype=np.float64)
        return means.reshape(-1)

    def metadata(self) -> dict[str, object]:
        """What a reader needs to interpret a reduced trace (:data:`REDUCTION_FIELD`)."""
        return {
            "shape": list(self.shape),
            "stored_shape": list(self.stored_shape),
            "factors": list(self.factors),
            "values": "mean",
        }


def _reduction_factor(shape: Sequence[int], limit: int) -> int:
    """The smallest block length that brings ``shape`` to ``limit`` elements or fewer.

    One factor for every axis, so the result is the largest stored trace not
    above the limit that keeps the aspect ratio.
    """

    def stored(factor: int) -> int:
        return math.prod(-(-length // min(factor, length)) for length in shape)

    # prod(ceil(n / f)) is at least prod(n) / f**ndim, so nothing below this fits.
    factor = max(1, int((math.prod(shape) / limit) ** (1.0 / len(shape))) - 1)
    while stored(factor) > limit:
        factor += 1
    return factor


@dataclass(frozen=True)
class SeedKnobs:
    """The shape of the archive, as the profile's ``va_archiver:`` block sets it.

    Defaults mirror :class:`~osprey.cli.build_profile_archiver.VAArchiverConfig`
    so a caller holding no config still gets the shipped archive rather than an
    arbitrary one. The block validates ranges and the cadence-divisibility rule
    at build time; :meth:`validate` repeats the ones this module's arithmetic
    depends on, because a store can also be seeded from a hand-written config
    that never went through a profile.
    """

    retention_days: int = 30
    hot_span_hours: int = 48
    hot_cadence_sec: int = 10
    tail_cadence_sec: int = 60
    #: The most elements a waveform may have to be archived as it is. The
    #: default is half of what one document of the store holds.
    waveform_max_elements: int = 500_000
    #: What happens to a larger one: ``omit`` leaves the channel out of the
    #: archive, ``downsample`` stores it as block means of at most
    #: ``waveform_reduced_elements`` elements (:class:`StoredWaveform`).
    waveform_oversize: str = "omit"
    #: The most elements the block means of a larger one may have, at most
    #: ``waveform_max_elements``. ``None`` is ``waveform_max_elements`` itself.
    waveform_reduced_elements: int | None = None
    #: Seconds between the stored traces of a waveform stored as block means,
    #: a whole multiple of ``tail_cadence_sec``. ``None`` is the tail cadence
    #: itself, at which a waveform stored whole is always archived.
    waveform_reduced_cadence_sec: int | None = None
    #: Whether an image, a waveform of two or more axes longer than one, is
    #: stored by its dimensions and not by its size: as block means of at most
    #: ``waveform_reduced_elements`` elements (whole where it has no more), at
    #: the cadence of the reduced waveforms, whatever ``waveform_max_elements``
    #: and ``waveform_oversize`` say.
    waveform_reduce_images: bool = False

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> SeedKnobs:
        """Read the knobs out of a rendered project config.

        Args:
            config: The loaded ``config.yml`` as a mapping. Its ``va_archiver``
                subtree supplies the knobs; any absent one keeps its default,
                so a config predating a knob still seeds.

        Returns:
            The parsed knobs.

        Raises:
            ValueError: If a knob is present but not a positive integer, or the
                set is internally inconsistent (see :meth:`validate`).
        """
        block = config.get("va_archiver") or {}
        if not isinstance(block, Mapping):
            raise ValueError(f"config 'va_archiver' must be a mapping (got {type(block).__name__})")

        if block.get(_RETIRED_CADENCE_KNOB) is not None:
            raise ValueError(_RETIRED_CADENCE_MESSAGE)

        values: dict[str, int] = {}
        for name in (*_GRID_KNOBS, "waveform_max_elements", *_REDUCED_KNOBS):
            if block.get(name) is not None:
                raw = block[name]
                if isinstance(raw, bool) or not isinstance(raw, int):
                    raise ValueError(f"va_archiver.{name} must be an integer (got {raw!r})")
                values[name] = raw

        shipped = cls()
        reduce_images = block.get("waveform_reduce_images", shipped.waveform_reduce_images)
        if not isinstance(reduce_images, bool):
            raise ValueError(
                f"va_archiver.waveform_reduce_images must be true or false (got {reduce_images!r})"
            )

        def knob(name: str) -> int:
            default: int = getattr(shipped, name)
            return values.get(name, default)

        knobs = cls(
            retention_days=knob("retention_days"),
            hot_span_hours=knob("hot_span_hours"),
            hot_cadence_sec=knob("hot_cadence_sec"),
            tail_cadence_sec=knob("tail_cadence_sec"),
            waveform_max_elements=knob("waveform_max_elements"),
            waveform_oversize=str(block.get("waveform_oversize", shipped.waveform_oversize)),
            waveform_reduced_elements=values.get("waveform_reduced_elements"),
            waveform_reduced_cadence_sec=values.get("waveform_reduced_cadence_sec"),
            waveform_reduce_images=reduce_images,
        )
        knobs.validate()
        return knobs

    def validate(self) -> None:
        """Refuse knobs this module's grid arithmetic cannot honor.

        Raises:
            ValueError: If any knob is below one, the dense span reaches past
                retention, or the coarse cadence is not a whole multiple of the
                dense one — that last is what makes the coarse grid a subset of
                the dense one rather than a second grid interleaved with it. The
                cadence of reduced waveforms is held to the coarse one in the
                same way, and their size to ``waveform_max_elements``.
        """
        for name in (*_GRID_KNOBS, "waveform_max_elements"):
            value = getattr(self, name)
            if value < 1:
                raise ValueError(f"va_archiver.{name} must be >= 1 (got {value})")
        if self.waveform_max_elements > _MAX_STORED_ELEMENTS:
            raise ValueError(
                f"va_archiver.waveform_max_elements ({self.waveform_max_elements}) is above "
                f"{_MAX_STORED_ELEMENTS}, the most elements one document of the store holds"
            )
        if self.waveform_oversize not in _OVERSIZE_MODES:
            raise ValueError(
                f"va_archiver.waveform_oversize must be one of {list(_OVERSIZE_MODES)} "
                f"(got {self.waveform_oversize!r})"
            )
        if self.hot_span_hours > self.retention_days * 24:
            raise ValueError(
                f"va_archiver.hot_span_hours ({self.hot_span_hours}) exceeds "
                f"retention_days ({self.retention_days} days)"
            )
        if self.tail_cadence_sec % self.hot_cadence_sec:
            raise ValueError(
                f"va_archiver.tail_cadence_sec ({self.tail_cadence_sec}) must be a whole "
                f"multiple of hot_cadence_sec ({self.hot_cadence_sec})"
            )
        if self.waveform_reduced_elements is not None and not (
            1 <= self.waveform_reduced_elements <= self.waveform_max_elements
        ):
            raise ValueError(
                f"va_archiver.waveform_reduced_elements ({self.waveform_reduced_elements}) "
                f"must be between 1 and waveform_max_elements ({self.waveform_max_elements})"
            )
        if self.waveform_reduce_images and self.waveform_reduced_elements is None:
            raise ValueError(
                "va_archiver.waveform_reduce_images needs va_archiver.waveform_reduced_elements: "
                "the most elements an image is stored with"
            )
        cadence = self.waveform_reduced_cadence_sec
        if cadence is not None and (cadence < 1 or cadence % self.tail_cadence_sec):
            raise ValueError(
                f"va_archiver.waveform_reduced_cadence_sec ({cadence}) must be a "
                f"whole multiple of tail_cadence_sec ({self.tail_cadence_sec})"
            )

    def stored_waveform(self, channel: str, shape: Sequence[int]) -> StoredWaveform | None:
        """How the archive stores the waveform ``channel``, or ``None`` when it is left out.

        A waveform of at most ``waveform_max_elements`` elements is stored
        whole. A larger one is left out under ``waveform_oversize: omit`` and
        stored as block means under ``downsample``, at the smallest factor
        that brings it to ``waveform_reduced_elements`` or below (to
        ``waveform_max_elements`` where that is not stated).

        Under ``waveform_reduce_images`` an image is stored by its dimensions
        instead: as block means of at most ``waveform_reduced_elements``
        elements, each axis cut by the same factor, or whole where it has no
        more elements than that. It is never left out. A waveform with one
        axis longer than one is no image and keeps the rule above.

        Args:
            channel: The channel's address, for the error.
            shape: The channel's shape.

        Raises:
            ValueError: ``shape`` is not a list of positive ints, or the trace
                as it would be stored is more than one document of the store
                holds (only knobs that skipped :meth:`validate` get there).
        """
        lengths = tuple(shape)
        if not lengths or any(type(n) is not int or n < 1 for n in lengths):
            raise ValueError(f"waveform {channel} states the shape {list(shape)!r}")
        elements = math.prod(lengths)
        by_dimension = self._reduced_by_dimension(lengths)
        whole_up_to = self._reduced_limit if by_dimension else self.waveform_max_elements
        if elements <= whole_up_to:
            stored = StoredWaveform(lengths, (1,) * len(lengths))
        elif self.waveform_oversize == "omit" and not by_dimension:
            return None
        else:
            factor = _reduction_factor(lengths, self._reduced_limit)
            stored = StoredWaveform(lengths, tuple(min(factor, n) for n in lengths))
        kept = math.prod(stored.stored_shape)
        if kept > _MAX_STORED_ELEMENTS:
            raise ValueError(
                f"waveform {channel} would be archived as {kept:,} elements, above the "
                f"{_MAX_STORED_ELEMENTS:,} one document of the store holds; lower "
                "va_archiver.waveform_max_elements"
            )
        return stored

    def waveform_on_reduced_grid(self, stored: StoredWaveform) -> bool:
        """Whether a waveform stored as ``stored`` has the cadence of the reduced waveforms.

        One stored as block means has, and so has every image under
        ``waveform_reduce_images``, one small enough to be stored whole
        included: the images of an archive are then on one grid. Its traces
        are :attr:`waveform_grid_s` apart, those of any other waveform
        ``tail_cadence_sec``. The seed and the recorder both ask here.
        """
        return stored.reduced or self._reduced_by_dimension(stored.shape)

    def _reduced_by_dimension(self, shape: Sequence[int]) -> bool:
        """Whether ``shape`` is an image that ``waveform_reduce_images`` stores by its dimensions."""
        return self.waveform_reduce_images and sum(length > 1 for length in shape) >= 2

    @property
    def _reduced_limit(self) -> int:
        """The most elements a trace stored as block means has.

        ``waveform_reduced_elements``, or ``waveform_max_elements`` where it
        is not stated.
        """
        if self.waveform_reduced_elements is None:
            return self.waveform_max_elements
        return self.waveform_reduced_elements

    def waveform_note(self, channel: str, shape: Sequence[int]) -> str | None:
        """One line naming what the size rule does to ``channel``; ``None`` when nothing.

        The build prints it and the seed and the recorder log it, so a channel
        left out or reduced is named with its size, the limit and the factors
        wherever the archive is written.

        Raises:
            ValueError: As :meth:`stored_waveform`.
        """
        stored = self.stored_waveform(channel, shape)
        size = f"{math.prod(shape):,} elements, shape {list(shape)}"
        limit = f"va_archiver.waveform_max_elements ({self.waveform_max_elements:,})"
        if stored is None:
            return (
                f"waveform {channel} ({size}) is above {limit} and is left out of the "
                "archive (va_archiver.waveform_oversize: omit)"
            )
        if not stored.reduced:
            return None
        target = (
            ""
            if self.waveform_reduced_elements is None
            else f", va_archiver.waveform_reduced_elements: {self.waveform_reduced_elements:,}"
        )
        if self._reduced_by_dimension(stored.shape):
            why = "is an image"
            rule = "va_archiver.waveform_reduce_images: true"
        else:
            why = f"is above {limit}"
            rule = "va_archiver.waveform_oversize: downsample"
        return (
            f"waveform {channel} ({size}) {why} and is archived as block means: "
            f"factors {list(stored.factors)}, stored shape {list(stored.stored_shape)}, "
            f"{math.prod(stored.stored_shape):,} elements ({rule}{target})"
        )

    @property
    def waveform_grid_s(self) -> int:
        """Seconds between the stored traces of a waveform stored as block means.

        ``waveform_reduced_cadence_sec``, or the tail cadence where it is not
        stated. It is also the cadence of every image under
        ``waveform_reduce_images``, one small enough to be stored whole
        included. Any other waveform stored whole is archived at the tail
        cadence whatever this says. Either way a whole multiple of the tail cadence: a
        stored trace sits on an instant that also holds a snapshot of the
        scalars, and it lives out the retention span as that snapshot does.
        The dense tier holds no traces.
        """
        if self.waveform_reduced_cadence_sec is None:
            return self.tail_cadence_sec
        return self.waveform_reduced_cadence_sec

    def waveform_cost_notes(self, shapes: Mapping[str, Sequence[int]]) -> list[str]:
        """What the archive of these waveform channels costs, as lines for a person.

        Where every archived waveform is on the tail grid and none is stored
        by its dimensions, the first line states that cadence and the
        documents it makes of one channel over the retention span. Otherwise
        the first line counts the waveforms on the grid of the reduced ones,
        how many of them are there as images and how many for being above the
        limit, with their cadence, documents and size, and a later line does
        the same for the waveforms on the tail grid. One line per channel
        stored as block means states its documents and their size, and one
        line all archived waveforms together. Sizes are of the documents as
        the store receives them, before it compresses them. The last line is
        a warning when the total is above 100 GB.

        Args:
            shapes: The shape of each waveform channel of the archive.

        Returns:
            The lines; empty when no waveform is archived.

        Raises:
            ValueError: As :meth:`stored_waveform`.
        """
        self.validate()
        sizes = {True: 0, False: 0}  # on the grid of the reduced waveforms, or not
        images = 0
        above = 0
        others = 0
        reduced: list[str] = []
        for channel in sorted(shapes):
            stored = self.stored_waveform(channel, shapes[channel])
            if stored is None:
                continue
            slowed = self.waveform_on_reduced_grid(stored)
            instants = self.retention_s // _trace_grid_s(self, stored)
            size = instants * _trace_bytes(math.prod(stored.stored_shape))
            sizes[slowed] += size
            if self._reduced_by_dimension(stored.shape):
                images += 1
            elif slowed:
                above += 1
            else:
                others += 1
            if stored.reduced:
                reduced.append(
                    f"waveform {channel}: {instants:,} documents of "
                    f"{list(stored.stored_shape)} block means, about {_readable_bytes(size)}"
                )
        archived = images + above + others
        if not archived:
            return []
        span = f"over {self.retention_days} days"
        tail = f"every {self.tail_cadence_sec:,} s (va_archiver.tail_cadence_sec)"
        tail_instants = self.retention_s // self.tail_cadence_sec
        slowed_count = images + above
        if slowed_count and (images or self.waveform_grid_s != self.tail_cadence_sec):
            every = (
                tail
                if self.waveform_reduced_cadence_sec is None
                else f"every {self.waveform_grid_s:,} s (va_archiver.waveform_reduced_cadence_sec)"
            )
            why = " and ".join(
                part
                for part, count in (
                    (f"{images} as image{_s(images)} (va_archiver.waveform_reduce_images)", images),
                    (f"{above} above va_archiver.waveform_max_elements", above),
                )
                if count
            )
            lines = [
                f"{slowed_count} waveform{_s(slowed_count)} {_are(slowed_count)} archived {every} "
                f"{span}, {why}: {self.retention_s // self.waveform_grid_s:,} documents a "
                f"channel, about {_readable_bytes(sizes[True])}",
                *reduced,
            ]
            if others:
                lines.append(
                    f"{others} other waveform{_s(others)} {_are(others)} archived whole {tail}: "
                    f"{tail_instants:,} documents a channel, about {_readable_bytes(sizes[False])}"
                )
        else:
            lines = [
                f"a waveform is archived {tail} {span}: {tail_instants:,} documents a channel",
                *reduced,
            ]
        total = sizes[True] + sizes[False]
        lines.append(
            f"{archived} archived waveform{_s(archived)}: about "
            f"{_readable_bytes(total)} before the store compresses it"
        )
        if total > _WAVEFORM_WARN_BYTES:
            lines.append(
                f"warning: the waveform archive is above {_readable_bytes(_WAVEFORM_WARN_BYTES)}"
                "; raise va_archiver.waveform_reduced_cadence_sec or lower "
                "va_archiver.waveform_reduced_elements for the waveforms stored as block "
                "means, set va_archiver.waveform_reduce_images or lower "
                "va_archiver.waveform_max_elements so that more are, or shorten "
                "va_archiver.retention_days"
            )
        return lines

    @property
    def retention_s(self) -> int:
        """Retention span in seconds."""
        return self.retention_days * 86400

    @property
    def hot_span_s(self) -> int:
        """Dense-tier span in seconds."""
        return self.hot_span_hours * 3600


def _trace_grid_s(knobs: SeedKnobs, stored: StoredWaveform) -> int:
    """Seconds between the stored traces of a waveform stored as ``stored``.

    :attr:`SeedKnobs.waveform_grid_s` for one on the grid of the reduced
    waveforms (:meth:`SeedKnobs.waveform_on_reduced_grid`), the tail cadence
    for any other.
    """
    if knobs.waveform_on_reduced_grid(stored):
        return knobs.waveform_grid_s
    return knobs.tail_cadence_sec


def _s(count: int) -> str:
    return "" if count == 1 else "s"


def _are(count: int) -> str:
    return "is" if count == 1 else "are"


def _trace_bytes(elements: int) -> int:
    """The size of one waveform document of ``elements`` doubles, as the store receives it.

    Each element is a type byte, its index as a decimal key, the key's
    terminator and the 8-byte double; the date, the expiry, the reduction and
    the document's own framing are about a hundred bytes more.
    """
    digits = 0
    low, high, width = 0, 10, 1
    while low < elements:
        digits += width * (min(high, elements) - low)
        low, high, width = high, high * 10, width + 1
    return 100 + elements * 10 + digits


def _readable_bytes(size: int) -> str:
    """``size`` in the largest decimal unit that keeps it at one or above."""
    value = float(size)
    for unit in ("bytes", "kB", "MB", "GB"):
        if value < 1000:
            return f"{value:.0f} {unit}" if unit == "bytes" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:,.1f} TB"


@dataclass
class SeedReport:
    """What one seeding run wrote."""

    documents: int = 0
    channels: int = 0
    start: datetime | None = None
    end: datetime | None = None
    elapsed_s: float = 0.0
    chunks: int = 0

    def describe(self) -> str:
        """A one-line summary for a deploy-time progress report."""
        span = (
            f"{self.start:%Y-%m-%d %H:%M} to {self.end:%Y-%m-%d %H:%M} UTC"
            if self.start and self.end
            else "empty window"
        )
        return (
            f"wrote {self.documents:,} documents x {self.channels:,} channels "
            f"({span}) in {self.elapsed_s:.1f}s"
        )


# ---------------------------------------------------------------------------
# The archive composite
# ---------------------------------------------------------------------------

#: The serving instance the archive composite's log lines name.
_ARCHIVE_INSTANCE = "virtual_accelerator"

_STEP = "step"


class ArchiveComposite:
    """A simulator view's history for one active scenario set.

    Every sample is a pure function of the channel, its held value at the
    start state, the active scenarios and the epoch time, so two windows that
    share a timestamp agree on it.

    Args:
        channels: Each channel's record in ``variables.json``, by address.
        held: Each channel's held value at the start state, in its stored
            representation; a ``gate`` channel's is its gated value while an
            input blocks, as the live read serves it.
        events: The active scenarios' archiver events, by address.
        composite: The composite at the start state, whose readings every
            float channel carries.
        applied_at_s: The epoch seconds an ``at_offset`` event is placed from.
        tz: The zone a daily ``at_time`` event is placed in.
        state: The directory holding ``composite``'s active set, removed by
            ``close``.
        pulses: Each pulsed waveform channel's ``pulse`` seed, by address: the
            ``driver`` and ``enable`` channels its trace is computed from.
        topoffs: Each channel's ``topoff`` seed record, by address, for the
            channels whose ``loss`` events top-off refills.

    Raises:
        ValueError: A ``pulse`` seed names a driver or enable that is not a
            channel of the view.
    """

    def __init__(
        self,
        channels: Mapping[str, ChannelRecord],
        held: Mapping[str, object],
        events: Mapping[str, Sequence[ArchiverEvent]],
        composite: Composite,
        *,
        applied_at_s: float,
        tz: ZoneInfo | None,
        state: tempfile.TemporaryDirectory[str] | None = None,
        pulses: Mapping[str, PulseRecord] | None = None,
        topoffs: Mapping[str, TopoffRecord] | None = None,
    ) -> None:
        self._channels = dict(channels)
        self._topoffs = dict(topoffs or {})
        self._pulses = {
            address: {"driver": str(seed["driver"]), "enable": str(seed["enable"])}
            for address, seed in (pulses or {}).items()
        }
        for address, seed in self._pulses.items():
            for role, source in seed.items():
                if source not in self._channels:
                    raise ValueError(
                        f"the pulse behaviour of {address} names {role} {source}, "
                        "which is not a channel of the simulator view"
                    )
        self._held: dict[str, object] = dict(held)
        self._events = {address: list(scripts) for address, scripts in events.items()}
        self._composite = composite
        self._state = state
        self._applied_at_s = applied_at_s
        self._tz = tz

    def topoff_record(self, address: str) -> TopoffRecord | None:
        """The ``topoff`` seed record that refills ``address``'s ``loss`` events, or None."""
        return self._topoffs.get(address)

    def close(self) -> None:
        """Remove the state directory, when the composite holds one; a second call does nothing."""
        if self._state is not None:
            self._state.cleanup()

    def __enter__(self) -> ArchiveComposite:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def addresses(self) -> list[str]:
        """The archived channel addresses, sorted."""
        return sorted(self._channels)

    @property
    def waveform_addresses(self) -> list[str]:
        """The archived ``waveform`` channel addresses, sorted.

        Their traces are stored one document per channel and instant in the
        :func:`waveform_collection` beside the snapshot documents.
        """
        return [address for address in self.addresses if self._is_waveform(address)]

    @property
    def scalar_addresses(self) -> list[str]:
        """The archived addresses the snapshot documents carry: every non-waveform channel."""
        return [address for address in self.addresses if not self._is_waveform(address)]

    def traces(
        self, address: str, t_s: Sequence[float] | npt.NDArray[np.float64]
    ) -> list[npt.NDArray[np.float64]]:
        """One waveform channel's traces at absolute epoch seconds.

        A pulsed channel's trace is :func:`~osprey_connectors.simulation.pulse.trace`
        at each instant, at its driver's and its enable's levels there: each
        one's start-state value moved by the active scenarios' archiver events,
        with no texture motion. An enable is on where its wire value is not
        zero, so a ``bool`` or ``enum`` enable is off at its first option. A
        waveform channel without a ``pulse`` seed holds its start-state trace.

        Args:
            address: A ``waveform`` channel address of the view.
            t_s: Epoch seconds, ascending.

        Returns:
            One flat float64 trace per timestamp.

        Raises:
            ChannelNotFoundError: ``address`` is not a channel of the facility.
            ValueError: ``address`` is not a ``waveform`` channel.
        """
        if address not in self._channels:
            raise ChannelNotFoundError(address)
        if not self._is_waveform(address):
            raise ValueError(f"{address} is not a waveform channel")
        times = np.asarray(t_s, dtype=np.float64).reshape(-1)
        seed = self._pulses.get(address)
        if seed is None:
            held = self._held_trace(address).astype(np.float64)
            return [held.copy() for _ in times]
        drive = self._drive(seed["driver"], times)
        enabled = self._drive(seed["enable"], times) != 0.0
        return [
            pulse.trace(address, float(moment), float(level), bool(on))
            for moment, level, on in zip(times, drive, enabled, strict=True)
        ]

    def _is_pulsed(self, address: str) -> bool:
        """Whether a waveform channel's trace is computed per instant from a ``pulse`` seed."""
        return address in self._pulses

    def _held_trace(self, address: str) -> npt.NDArray[np.generic[object]]:
        """A waveform channel's held trace at the start state, flat, in its element type.

        The array the composite holds where it holds one, so a typed waveform
        is not copied.

        Raises:
            ChannelNotFoundError: ``address`` is not a channel of the facility.
            ValueError: ``address`` is not a ``waveform`` channel.
        """
        if address not in self._channels:
            raise ChannelNotFoundError(address)
        if not self._is_waveform(address):
            raise ValueError(f"{address} is not a waveform channel")
        return np.asarray(self._held[address]).reshape(-1)

    def _waveform_shape(self, address: str) -> tuple[int, ...]:
        """A waveform channel's shape, or its held trace's length where the view states none.

        Raises:
            ChannelNotFoundError: ``address`` is not a channel of the facility.
            ValueError: ``address`` is not a ``waveform`` channel.
        """
        elements = int(self._held_trace(address).size)
        shape = tuple(self._channels[address].get("shape") or ())
        return shape if shape and math.prod(shape) == elements else (elements,)

    def held(self, address: str) -> object:
        """A channel's held value at the start state, in its stored representation.

        Raises:
            KeyError: ``address`` is not a channel of the view.
        """
        self._require(address)
        return self._held[address]

    def series(self, address: str, t_s: Sequence[float] | npt.NDArray[np.float64]) -> list[object]:
        """One channel's samples at absolute epoch seconds, in the wire representation.

        A ``float`` channel holds its start-state value, moved by the active
        scenarios' archiver events, and reads that level as the composite
        serves it: a moving channel with its motion, its engine's readout and
        its clamp, a physics setpoint as it is. Any other channel holds its
        start-state value, moved only by ``step`` events; a ``bool`` or
        ``enum`` sample is its option index. A ``waveform`` sample is its
        trace (:meth:`traces`) as a ``list[float]``.

        Args:
            address: A channel address of the view.
            t_s: Epoch seconds, ascending.

        Returns:
            One sample per timestamp.

        Raises:
            KeyError: ``address`` is not a channel of the view.
        """
        return self.samples([address], t_s)[address]

    def samples(
        self, addresses: Sequence[str], t_s: Sequence[float] | npt.NDArray[np.float64]
    ) -> dict[str, list[object]]:
        """Several channels' samples at absolute epoch seconds, as :meth:`series` gives each.

        The float channels are read together, so a physics model's readout
        runs once per timestamp for all of them rather than once per channel.

        Args:
            addresses: Channel addresses of the view.
            t_s: Epoch seconds, ascending.

        Returns:
            One sample per timestamp, by address.

        Raises:
            KeyError: An address is not a channel of the view.
        """
        for address in addresses:
            self._require(address)
        times = np.asarray(t_s, dtype=np.float64).reshape(-1)
        if len(times) == 0:
            return {address: [] for address in addresses}
        floats = [address for address in addresses if self._is_float(address)]
        levels = {
            name: self._level(name, times)
            for address in floats
            for name in self._composite.readout_group(address)
        }
        read = self._composite.readings(levels, times) if levels else {}
        out: dict[str, list[object]] = {}
        for address in addresses:
            if address in read:
                out[address] = [float(value) for value in read[address]]
                continue
            if self._is_waveform(address):
                out[address] = [trace.tolist() for trace in self.traces(address, times)]
                continue
            channel = self._channels[address]
            stored = self._stepped(
                channel, self._held[address], self._events.get(address, []), times
            )
            out[address] = [self._wire(channel, value) for value in stored]
        return out

    def _is_float(self, address: str) -> bool:
        channel = self._channels[address]
        return (channel.get("value_type") or channel_values.DEFAULT_VALUE_TYPE) == "float"

    def _is_waveform(self, address: str) -> bool:
        return channel_values.is_waveform(self._channels[address].get("value_type"))

    def _drive(self, address: str, times: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """A pulse source's level: held, moved by its archiver events, as a number.

        A float channel is moved by every archiver event, any other only by
        ``step`` events; a ``bool`` or ``enum`` level is its option index.
        """
        if self._is_float(address):
            return self._level(address, times)
        channel = self._channels[address]
        stored = self._stepped(channel, self._held[address], self._events.get(address, []), times)
        return np.asarray(
            [channel_values._real(self._wire(channel, value)) for value in stored],
            dtype=np.float64,
        )

    def _require(self, address: str) -> None:
        if address not in self._channels:
            raise KeyError(f"{address} is not a channel of the simulator view")

    def _level(self, address: str, times: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """A float channel's start-state value moved by its archiver events."""
        count = len(times)
        start = np.full(count, channel_values._real(self._held[address]), dtype=np.float64)
        events = self._events.get(address, [])
        return apply_events(
            start, events, count, times, self._applied_at_s, self._tz, self._topoffs.get(address)
        )

    def _stepped(
        self,
        channel: ChannelRecord,
        held: object,
        events: Sequence[ArchiverEvent],
        times: npt.NDArray[np.float64],
    ) -> list[object]:
        """A non-float channel's stored values: its held value, then each ``step`` event's ``to``."""
        stored = [held] * len(times)
        fractions = np.linspace(0.0, 1.0, len(times))
        for event in events:
            if event.get("shape") != _STEP:
                continue
            target = channel_values.coerce(
                event["to"], channel.get("value_type"), channel.get("options"), channel.get("shape")
            )
            for axis, at in event_positions(event, fractions, times, self._applied_at_s, self._tz):
                for index in np.flatnonzero(axis >= at):
                    stored[int(index)] = target
        return stored

    @staticmethod
    def _wire(channel: ChannelRecord, value: object) -> object:
        """A stored value as the wire carries it: a label as its option index."""
        value_type = channel.get("value_type")
        if value_type in channel_values.LABELLED_TYPES:
            labels: Sequence[object] = channel_values.channel_labels(channel)
            return labels.index(value)
        return value


def scenario_events(
    scenarios: Mapping[str, ScenarioRecord], names: Sequence[str]
) -> dict[str, list[ArchiverEvent]]:
    """The archiver events a scenario set writes, by channel.

    Args:
        scenarios: The simulator view's scenarios, by name.
        names: The scenario names of the set, in set order; a name
            ``scenarios`` does not list contributes nothing.

    Returns:
        Each channel's events in set order; a channel an ``archiver`` entry
        names with no events maps to an empty list.
    """
    events: dict[str, list[ArchiverEvent]] = {}
    for name in names:
        scenario = scenarios.get(name)
        if scenario is None:
            continue
        for entry in scenario.get("archiver") or ():
            events.setdefault(str(entry["channel"]), []).extend(entry.get("events") or ())
    return events


def _archived_addresses(view: SimulatorView) -> list[str]:
    """The channels of ``view`` the generated history holds, sorted.

    Every channel but one whose behaviour states ``counts``: the posts it counts
    are of the running simulation, which the history is not a record of.

    Args:
        view: The simulator view.

    Returns:
        The addresses; every channel of a view with no such seed.
    """
    seeds = view.document(BEHAVIOURS_FILE)["behaviours"]
    return sorted(
        address for address in view.channels() if "counts" not in (seeds.get(address) or {})
    )


def build(
    view: SimulatorView | Path | str,
    active_set: Sequence[str],
    *,
    applied_at_s: float | None = None,
) -> ArchiveComposite:
    """Build the archive composite of a simulator view at one active set's start state.

    The view's composite is built once at the set's start state and read once,
    one solve per physics model; no session write and no writes journal is
    read. A set whose scenarios write one target twice is archived without its
    scenarios, as the composite serves it.

    Args:
        view: The simulator view, ``<render>/data/simulator``, opened or as
            its directory, which is opened with :meth:`SimulatorView.open`.
        active_set: The active scenario names; ``nominal`` is always active.
        applied_at_s: The epoch seconds the set was applied at, from which an
            ``at_offset`` event is placed; ``None`` is the time of the build.

    Returns:
        The archive composite.

    Raises:
        RuntimeError: A physics model fails to build or read at the start
            state; the message names it and its engine's error. A model without
            a deck is unbuilt by design (``no_deck``) and does not raise.
        ValueError: A ``pulse`` seed names a channel the view does not hold.
        NoSimulatorView: The directory holds no simulator view.
        ViewSchemaError: A view file is not the schema this OSPREY reads.
    """
    from osprey_connectors.config import get_facility_timezone
    from osprey_connectors.simulation.composite import Composite
    from osprey_connectors.simulation.status import is_error

    if not isinstance(view, SimulatorView):
        view = SimulatorView.open(view)
    scenarios: dict[str, ScenarioRecord] = {
        str(scenario["name"]): scenario for scenario in view.scenarios()
    }
    records: dict[str, ChannelRecord] = {
        str(channel["address"]): channel for channel in view.document(VARIABLES_FILE)["channels"]
    }
    seeds = view.document(BEHAVIOURS_FILE)["behaviours"]
    archived = _archived_addresses(view)
    names = resolve_active_scenarios([name for name in active_set if name in scenarios])

    state = tempfile.TemporaryDirectory(prefix="osprey-archive-")
    try:
        (Path(state.name) / ACTIVE_SCENARIOS_FILENAME).write_text(
            "".join(f"{name}\n" for name in names), encoding="utf-8"
        )
        composite = Composite(
            view, state_dir=state.name, instance=_ARCHIVE_INSTANCE, model_log=False
        )
        held = composite.held(archived)
        failed = {
            model: status
            for model in composite.models
            if is_error(status := composite.status(model))
        }
        if failed:
            raise RuntimeError(
                "; ".join(f"{model}: {status}" for model, status in sorted(failed.items()))
            )

        events = scenario_events(scenarios, composite.active)
        pulses = {
            address: pulse_seed
            for address in archived
            if channel_values.is_waveform(records[address].get("value_type"))
            and (seed := seeds.get(address)) is not None
            and (pulse_seed := seed.get("pulse")) is not None
        }

        return ArchiveComposite(
            {address: records[address] for address in archived},
            held,
            {address: scripts for address, scripts in events.items() if address in records},
            composite,
            applied_at_s=time.time() if applied_at_s is None else float(applied_at_s),
            tz=get_facility_timezone(),
            state=state,
            pulses=pulses,
            topoffs={
                address: record
                for address in events
                if address in records
                and (record := topoff.topoff_record(seeds.get(address))) is not None
            },
        )
    except BaseException:
        state.cleanup()
        raise


# ---------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------


def _seed_grid(
    knobs: SeedKnobs, t0: datetime
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The timestamps to seed and the instant each one expires.

    The grid is epoch-aligned rather than anchored on ``t0``: both tiers land on
    whole multiples of their cadence since the epoch, which is the only way the
    coarse tier can be a subset of the dense one no matter what second ``t0``
    happens to fall on. The dense tier contributes only the timestamps the
    coarse tier does not already cover, so every timestamp appears exactly once.

    Expiry is stamped by the tier that produced a timestamp: a coarse sample
    lives out the retention span, a dense one lives until it ages out of the
    dense span. Both are measured from the sample's own time, so the oldest
    seeded documents are already at the end of their life when they are written
    — which is what makes a seeded archive age like a recorded one instead of
    surviving intact and then vanishing all at once.

    Args:
        knobs: The archive's shape.
        t0: The instant the window ends — the generated-until instant. Naive values are read
            as UTC, matching the store's own convention.

    Returns:
        ``(epoch_seconds, expire_epoch_seconds)``, both float64, ascending by
        time. Empty only if the window is degenerate.
    """
    knobs.validate()
    end = _epoch_seconds(t0)

    tail_start = end - knobs.retention_s
    hot_start = end - knobs.hot_span_s

    tail = _aligned_range(tail_start, end, knobs.tail_cadence_sec)
    hot = _aligned_range(hot_start, end, knobs.hot_cadence_sec)
    # The coarse cadence is a whole multiple of the dense one, so a dense point
    # belongs to the coarse tier exactly when it is a multiple of the coarse
    # cadence. Testing that is cheaper and exact, where a set difference over
    # floats would be a float-equality comparison.
    hot_only = hot[np.mod(hot, knobs.tail_cadence_sec) != 0]

    times = np.concatenate([tail, hot_only])
    order = np.argsort(times, kind="stable")
    times = times[order]
    return times, tier_expiry(knobs, times)


def tier_expiry(knobs: SeedKnobs, epoch_s: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """When each of these samples expires, by the tier its timestamp belongs to.

    A timestamp on the coarse cadence belongs to the coarse tier and lives out
    the retention span; anything else is a dense-tier sample and lives until it
    ages out of the dense span. Membership is read off the timestamp rather than
    tracked alongside it, which is what lets a *later* writer — a scenario
    rewrite restoring a window it once protected — re-stamp a document correctly
    without knowing how it was originally produced.
    """
    dense = np.mod(epoch_s, knobs.tail_cadence_sec) != 0
    lifetime = np.where(dense, float(knobs.hot_span_s), float(knobs.retention_s))
    return np.asarray(epoch_s + lifetime)


def _aligned_range(start_s: float, end_s: float, cadence_s: int) -> npt.NDArray[np.float64]:
    """Epoch-aligned timestamps in ``[start_s, end_s]`` at ``cadence_s``."""
    first = np.ceil(start_s / cadence_s) * cadence_s
    last = np.floor(end_s / cadence_s) * cadence_s
    if last < first:
        return np.empty(0, dtype=np.float64)
    count = int(round((last - first) / cadence_s)) + 1
    return np.asarray(first + np.arange(count, dtype=np.float64) * cadence_s)


def _epoch_seconds(moment: datetime) -> float:
    """Epoch seconds for one datetime, reading a naive value as UTC."""
    aware = moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)
    return aware.timestamp()


def _as_utc_datetimes(epoch_s: npt.NDArray[np.float64]) -> list[datetime]:
    """Epoch seconds back to the timezone-aware datetimes the store stores.

    pymongo reads a naive datetime as UTC, so writing aware ones costs nothing
    and removes the question entirely.
    """
    return [datetime.fromtimestamp(float(value), UTC) for value in epoch_s]


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------


def _synthesize_documents(
    archive: ArchiveComposite, epoch_s: npt.NDArray[np.float64]
) -> list[dict[str, object]]:
    """One document per timestamp, carrying every archived scalar channel's value at it.

    This is the single definition of "what the archive holds at time T", and it
    is deliberately exported: the base seed writes it and an equivalence test
    compares a served read against it. Every value is the archive composite's
    sample (:meth:`ArchiveComposite.samples`), in the wire representation. A
    ``waveform`` channel is not among them: its traces are stored in the
    :func:`waveform_collection`, one document per channel and instant.

    Args:
        archive: The archive composite of the active set.
        epoch_s: Absolute epoch seconds, one per document.

    Returns:
        A list of ``{date: datetime, <field_name(address)>: value}`` documents, ascending in
        time. No ``expireAt`` — stamping is the caller's, because the tier a
        timestamp belongs to is a property of the grid, not of the values.
    """
    stamps = _as_utc_datetimes(epoch_s)
    documents: list[dict[str, object]] = [{DATE_FIELD: stamp} for stamp in stamps]
    if not documents:
        return documents

    # Sampled at the epoch seconds a *reader* of these documents derives from
    # their stored dates, not at the ones the grid was built from. Datetimes
    # carry microseconds, so a grid time with finer resolution than that would
    # otherwise be stored as one instant and valued as another.
    reader_epoch_s = epoch_seconds_array(stamps)
    assert reader_epoch_s is not None  # datetimes always convert

    addresses = archive.scalar_addresses
    for address, values in archive.samples(addresses, reader_epoch_s).items():
        field = field_name(address)
        for document, value in zip(documents, values, strict=True):
            document[field] = value

    return documents


# ---------------------------------------------------------------------------
# The manifest
# ---------------------------------------------------------------------------


def seed_fingerprint(
    knobs: SeedKnobs,
    channel_addresses: Iterable[str],
    *,
    compression: str,
) -> dict[str, int | str | None]:
    """The knobs a store's coverage depends on, as a comparable dict.

    Everything here changes what the store *contains*: the window's depth and
    density, which channels are in it, how it is compressed on disk, the
    document schema itself, the pulse shape every stored trace is drawn
    from (:data:`~osprey_connectors.simulation.pulse.SHAPE_VERSION`), and the
    top-off sawtooth every stored decaying current is drawn from
    (:data:`~osprey_connectors.simulation.topoff.SHAPE_VERSION`). Nothing here is an instant or a count — those move
    on every deploy and would make the comparison a coin flip.

    The waveform knobs are ``None`` at their defaults (the reduced size while
    it is the limit, the reduced cadence while it is the tail cadence, the
    image rule while it is off), which
    is also what a manifest written before they existed answers for them: a
    store seeded without them still matches until a profile moves one of them.

    Args:
        knobs: The archive's shape.
        channel_addresses: The seeded channel set. Order does not matter; the
            hash is taken over the sorted, deduplicated names.
        compression: The collection's block compressor.

    Returns:
        The fingerprint, JSON-serializable and safe to store verbatim.
    """
    names = sorted(set(channel_addresses))
    digest = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
    return {
        "schema_version": _SEED_SCHEMA_VERSION,
        "retention_days": knobs.retention_days,
        "hot_span_hours": knobs.hot_span_hours,
        "hot_cadence_sec": knobs.hot_cadence_sec,
        "tail_cadence_sec": knobs.tail_cadence_sec,
        "waveform_max_elements": _unless_default(knobs, "waveform_max_elements"),
        "waveform_oversize": _unless_default(knobs, "waveform_oversize"),
        "waveform_reduced_elements": (
            None if knobs._reduced_limit == knobs.waveform_max_elements else knobs._reduced_limit
        ),
        "waveform_reduced_cadence_sec": (
            None if knobs.waveform_grid_s == knobs.tail_cadence_sec else knobs.waveform_grid_s
        ),
        "waveform_reduce_images": _unless_default(knobs, "waveform_reduce_images"),
        "compression": compression,
        "shape_version": pulse.SHAPE_VERSION,
        "topoff_shape_version": topoff.SHAPE_VERSION,
        "channel_count": len(names),
        "channel_set_sha256": digest,
    }


def _unless_default(knobs: SeedKnobs, name: str) -> int | str | None:
    """A knob's value, or ``None`` while it is the default."""
    value: int | str = getattr(knobs, name)
    default: int | str = getattr(SeedKnobs(), name)
    return None if value == default else value


def _write_manifest(
    collection: Collection[dict[str, object]],
    fingerprint: Mapping[str, object],
    *,
    generated_until: datetime,
    report: SeedReport | None = None,
) -> None:
    """Record what this store was built with, replacing any previous manifest.

    The manifest lives in the sample collection under a fixed ``_id`` and
    carries no ``date`` field, so no archiver query can ever match it — the
    connector's window filter requires one. Keeping it here rather than in a
    sidecar collection is what makes "the store" one thing to create, wipe and
    reason about.

    The touched-window ledger starts empty. It belongs to the scenario rewrite,
    which needs to know which windows it has to restore before applying a new
    set; a fresh base has none, and a reseed clears it precisely because the
    windows it named no longer exist.
    """
    document = {
        "_id": MANIFEST_ID,
        "fingerprint": dict(fingerprint),
        "generated_until": generated_until,
        "touched_windows": [],
    }
    if report is not None:
        document["coverage"] = {
            "documents": report.documents,
            "channels": report.channels,
            "start": report.start,
            "end": report.end,
        }
    collection.replace_one({"_id": MANIFEST_ID}, document, upsert=True)


def compare_fingerprint(
    collection: Collection[dict[str, object]], fingerprint: Mapping[str, object]
) -> FingerprintComparison:
    """Whether the store in front of us was built with the knobs now in force.

    Args:
        collection: The sample collection.
        fingerprint: What :func:`seed_fingerprint` says the knobs are now.

    Returns:
        The comparison. ``MISMATCH`` carries every field that moved, including
        ones the stored manifest lacks entirely (reported as ``None``), so a
        store seeded by an older version reseeds with a readable reason rather
        than silently.
    """
    stored = collection.find_one({"_id": MANIFEST_ID})
    if stored is None:
        return FingerprintComparison(SeedState.ABSENT)

    if "generated_until" not in stored and "seeded_at" in stored:
        # An older store names the instant `seeded_at`: rebuilt, never read as current.
        return FingerprintComparison(
            SeedState.MISMATCH, (("generated_until", "absent (states seeded_at)", "required"),)
        )
    stamp = stored.get("generated_until")
    generated_until = stamp if isinstance(stamp, datetime) else None
    held = stored.get("fingerprint") or {}
    if not isinstance(held, Mapping):
        # What reading a field off such a manifest raised before it was checked.
        raise AttributeError(f"{type(held).__name__!r} object has no attribute 'get'")
    differences = tuple(
        (key, held.get(key), expected)
        for key, expected in sorted(fingerprint.items())
        if held.get(key) != expected
    )
    if differences:
        return FingerprintComparison(SeedState.MISMATCH, differences, generated_until)
    return FingerprintComparison(SeedState.MATCH, (), generated_until)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def waveform_collection(collection: str) -> str:
    """The name of the collection holding ``collection``'s archived waveforms.

    A trace is hundreds of samples, so it is stored as its own document beside
    the per-timestamp snapshot documents rather than inside them. Every party to
    the store — preparation, the reseed drop, the seeder, the live recorder and
    the reader — derives the sibling's name here, and nowhere else spells it,
    so the writers and the reader cannot drift apart.
    """
    return f"{collection}_waveforms"


def waveform_document(
    channel: str,
    date: datetime,
    values: Sequence[float] | npt.NDArray[np.generic[object]],
    *,
    expire_at: datetime,
    stored: StoredWaveform | None = None,
) -> dict[str, object]:
    """One archived trace: one document per (channel, instant).

    The keys mirror a scalar snapshot document, so the same field naming and the
    same TTL index serve both: ``date`` is the sample instant, the channel's
    :func:`~osprey_connectors.archiver.field_name` holds the trace,
    and ``expireAt`` is the document's own deadline.

    The trace is stored as plain doubles: a ``list[float]`` with one entry per
    element of the channel's shape, which BSON keeps as an array of doubles and
    every reader gets back unchanged.

    With ``stored``, the trace is stored as ``stored`` says
    (:meth:`SeedKnobs.stored_waveform`): whole, or as block means, and then the
    document states the reduction under :data:`REDUCTION_FIELD`.

    Raises:
        ValueError: when ``values`` is not a non-empty one-dimensional array,
            or does not fill the shape ``stored`` was made for.
    """
    trace = np.asarray(values)
    if trace.ndim != 1 or trace.size == 0:
        raise ValueError(
            f"A waveform trace for {channel!r} must be a non-empty 1-D array, "
            f"got shape {trace.shape}."
        )
    if stored is None:
        return _trace_document(channel, date, trace.astype(np.float64).tolist(), expire_at, None)
    try:
        kept = stored.reduce(trace)
    except ValueError as exc:
        raise ValueError(f"waveform {channel!r}: {exc}") from exc
    return _trace_document(channel, date, kept.tolist(), expire_at, stored)


def _trace_document(
    channel: str,
    date: datetime,
    trace: list[float],
    expire_at: datetime,
    stored: StoredWaveform | None,
) -> dict[str, object]:
    """The waveform document holding ``trace``, the list the store keeps."""
    document: dict[str, object] = {
        DATE_FIELD: date,
        field_name(channel): trace,
        EXPIRE_FIELD: expire_at,
    }
    if stored is not None and stored.reduced:
        document[REDUCTION_FIELD] = stored.metadata()
    return document


def _prepare_collection(
    collection: Collection[dict[str, object]],
    *,
    waveforms: Collection[dict[str, object]] | None = None,
) -> None:
    """Create the two indexes the store cannot work without.

    ``{date: 1}`` is not an optimization: every archiver read sorts on ``date``,
    and an unindexed sort is capped at 32 MB of documents in memory — a limit a
    real window crosses long before a real deployment notices it in testing.

    The TTL index is declared with ``expireAfterSeconds=0`` so each document's
    own ``expireAt`` *is* its deadline, which is what gives the two tiers
    different lifetimes from one index. Documents without the field — the
    manifest, and any window a scenario rewrite has protected — are ignored by
    it entirely.

    Both are idempotent: re-creating an identical index is a no-op, so this is
    safe on every deploy rather than only on the first.

    ``waveforms``, the handle of :func:`waveform_collection` beside
    ``collection``, gets the same two indexes: its documents are read by date
    and age out by their own ``expireAt`` exactly as the snapshot documents do.
    """
    for handle in (collection,) if waveforms is None else (collection, waveforms):
        handle.create_index(DATE_FIELD)
        handle.create_index(EXPIRE_FIELD, expireAfterSeconds=0)


def seed_base(
    collection: Collection[dict[str, object]],
    archive: ArchiveComposite,
    knobs: SeedKnobs,
    *,
    t0: datetime,
    compression: str = "zstd",
    workers: int = _DEFAULT_WORKERS,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    progress: Callable[[SeedReport], None] | None = None,
    waveforms: Collection[dict[str, object]] | None = None,
) -> SeedReport:
    """Build the store: indexes, the whole base series, then the manifest.

    The order is the contract. Indexes come first so the documents land into an
    indexed collection instead of being indexed afterwards; the manifest comes
    *last*, so a run that dies halfway leaves a store with no manifest — which
    the next deploy reads as ``ABSENT`` and rebuilds. A manifest written first
    would make a half-seeded store indistinguishable from a complete one.

    Synthesis runs on the calling thread and inserts overlap it on a small pool.
    That split is deliberate: the composite is not contractually thread-safe,
    while the round trip to the store is the part worth overlapping. Submission blocks once the pool is saturated, so memory
    stays bounded at a few chunks rather than the whole window.

    A ``waveform`` channel's traces go to the :func:`waveform_collection` beside
    ``collection``, one document per channel per instant of its cadence over
    the whole retention window (:func:`waveform_document`), written in the
    same chunk loop and so also before the manifest. Each is stored as
    :meth:`SeedKnobs.stored_waveform` says: a channel above
    ``waveform_max_elements`` is left out or stored as block means, and the
    log names it. A waveform stored as block means, and any image under
    ``waveform_reduce_images``, has a trace at every instant of
    :attr:`SeedKnobs.waveform_grid_s`; any other at every instant of the tail
    cadence. A waveform without a ``pulse`` seed holds one trace over the
    whole window, so its stored trace is computed and encoded once, and each
    of its documents is that encoding between a date and an expiry.

    Args:
        collection: The sample collection. Existing samples are not removed —
            a caller reseeding is expected to drop first, and one that is
            extending a store deliberately is not second-guessed here.
        archive: The archive composite of the active set; every one of its
            channels is seeded, but a waveform the size rule leaves out.
        knobs: The archive's shape.
        t0: The generated-until instant; the window ends here.
        compression: The collection's block compressor, recorded in the
            manifest because changing it changes the store's size on disk.
        workers: Concurrent insert workers.
        chunk_size: Timestamps synthesized and inserted per batch.
        progress: Called after each chunk with the running report, for a
            deploy-time progress line.
        waveforms: The :func:`waveform_collection` beside ``collection``;
            ``None`` opens it from ``collection``'s database. Only a view with
            ``waveform`` channels needs it.

    Returns:
        The completed report; ``documents`` counts the snapshot documents and
        ``channels`` the channels seeded.

    Raises:
        ValueError: If ``chunk_size`` or ``workers`` is below one, the knobs
            are inconsistent, or a waveform as it would be stored is more than
            one document holds; nothing is written then.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1 (got {chunk_size})")
    if workers < 1:
        raise ValueError(f"workers must be >= 1 (got {workers})")

    times, expiry = _seed_grid(knobs, t0)
    addresses = archive.addresses
    started = time.monotonic()

    plan = _waveform_plan(archive, knobs)
    left_out = len(archive.waveform_addresses) - len(plan)
    report = SeedReport(channels=len(addresses) - left_out)
    if len(times):
        report.start = datetime.fromtimestamp(float(times[0]), UTC)
        report.end = datetime.fromtimestamp(float(times[-1]), UTC)

    traced = sorted(plan)
    # The waveforms of one cadence are written together, in the plan's order.
    by_grid: dict[int, dict[str, StoredWaveform]] = {}
    for address, stored in plan.items():
        by_grid.setdefault(_trace_grid_s(knobs, stored), {})[address] = stored
    unchanging: dict[str, _EncodedTrace | list[float]] = {}
    if traced and waveforms is None:
        waveforms = collection.database[waveform_collection(collection.name)]
    _prepare_collection(collection, waveforms=waveforms if traced else None)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="archiver-seed") as pool:
        pending: set[Future[None]] = set()
        for chunk_times, chunk_expiry in _chunks(times, expiry, chunk_size):
            documents = _synthesize_documents(archive, chunk_times)
            for document, expire_at in zip(documents, _as_utc_datetimes(chunk_expiry), strict=True):
                document[EXPIRE_FIELD] = expire_at

            pending = _submit_bounded(pool, pending, collection, documents, workers)
            if traced and waveforms is not None:
                for grid_s, at_grid in by_grid.items():
                    traced_at = np.mod(chunk_times, grid_s) == 0
                    for traces in _waveform_batches(
                        archive,
                        at_grid,
                        unchanging,
                        chunk_times[traced_at],
                        chunk_expiry[traced_at],
                    ):
                        pending = _submit_bounded(pool, pending, waveforms, traces, workers)

            report.documents += len(documents)
            report.chunks += 1
            report.elapsed_s = time.monotonic() - started
            if progress is not None:
                progress(report)

        for future in pending:
            future.result()

    report.elapsed_s = time.monotonic() - started
    _write_manifest(
        collection,
        seed_fingerprint(knobs, addresses, compression=compression),
        generated_until=t0,
        report=report,
    )
    logger.debug(report.describe())
    return report


def _waveform_plan(archive: ArchiveComposite, knobs: SeedKnobs) -> dict[str, StoredWaveform]:
    """How each archived waveform channel is stored; a channel left out is absent.

    Logs every channel the size rule leaves out or reduces.

    Raises:
        ValueError: As :meth:`SeedKnobs.stored_waveform`.
    """
    knobs.validate()
    plan: dict[str, StoredWaveform] = {}
    for address in archive.waveform_addresses:
        shape = archive._waveform_shape(address)
        stored = knobs.stored_waveform(address, shape)
        note = knobs.waveform_note(address, shape)
        if note is not None:
            logger.info(note)
        if stored is not None:
            plan[address] = stored
    shapes = {address: archive._waveform_shape(address) for address in plan}
    for line in knobs.waveform_cost_notes(shapes):
        logger.info(line)
    return plan


class _EncodedTrace:
    """One unchanging waveform's stored trace, encoded once for every instant.

    A document of the trace differs from the next one in its date and its
    expiry alone. The trace and the reduction are encoded here once, and
    :meth:`document` puts a date and an expiry around those bytes: a document
    the driver sends as it is, instead of encoding every element again.
    """

    def __init__(
        self,
        raw_document: Callable[[bytes], Mapping[str, object]],
        encode: Callable[[Mapping[str, object]], bytes],
        channel: str,
        trace: list[float],
        stored: StoredWaveform,
    ) -> None:
        self._raw_document = raw_document
        self._encode = encode
        self._trace = self._elements({field_name(channel): trace})
        reduction = {REDUCTION_FIELD: stored.metadata()} if stored.reduced else {}
        self._reduction = self._elements(reduction)

    def _elements(self, document: Mapping[str, object]) -> bytes:
        """The elements of ``document`` as the store's encoding spells them.

        An encoded document is its length in four bytes, its elements and a
        zero byte.
        """
        return self._encode(document)[4:-1]

    def document(self, date: datetime, expire_at: datetime) -> Mapping[str, object]:
        """The waveform document of the trace at ``date``, in the key order of a built one."""
        date_element = self._elements({DATE_FIELD: date})
        expiry_element = self._elements({EXPIRE_FIELD: expire_at})
        # Its length in four bytes, the elements, a zero byte: joined in one
        # allocation, the only copy of the trace this document costs.
        size = 5 + len(date_element) + len(self._trace) + len(expiry_element) + len(self._reduction)
        return self._raw_document(
            b"".join(
                (
                    size.to_bytes(4, "little"),
                    date_element,
                    self._trace,
                    expiry_element,
                    self._reduction,
                    b"\x00",
                )
            )
        )


def _encoded_trace(
    channel: str, trace: list[float], stored: StoredWaveform
) -> _EncodedTrace | None:
    """``trace`` encoded once, or ``None`` where the store's encoding is not installed.

    The encoding is the store driver's own. A caller seeding a stand-in store
    without the driver gets plain documents instead.
    """
    try:
        import bson
        from bson.raw_bson import RawBSONDocument
    except ImportError:
        return None
    return _EncodedTrace(RawBSONDocument, bson.encode, channel, trace, stored)


def _waveform_batches(
    archive: ArchiveComposite,
    plan: Mapping[str, StoredWaveform],
    unchanging: dict[str, _EncodedTrace | list[float]],
    epoch_s: npt.NDArray[np.float64],
    expire_s: npt.NDArray[np.float64],
) -> Iterator[list[Mapping[str, object]]]:
    """The trace documents of every waveform channel of ``plan`` at these instants.

    Valued at the epoch seconds a reader derives from the stored dates, as the
    snapshot documents are (:func:`_synthesize_documents`). ``unchanging``
    keeps the stored trace of each channel that holds one trace at every
    instant, so it is reduced and encoded once per seed
    (:class:`_EncodedTrace`).

    Yielded in batches of about :data:`_WAVEFORM_BATCH_ELEMENTS` stored
    elements, one insert each: the driver encodes an insert whole before it
    sends it, so the batch is what bounds the seed's memory when traces are
    large.
    """
    stamps = _as_utc_datetimes(epoch_s)
    if not stamps:
        return
    expiry = _as_utc_datetimes(expire_s)
    reader_epoch_s = epoch_seconds_array(stamps)
    assert reader_epoch_s is not None  # datetimes always convert
    batch: list[Mapping[str, object]] = []
    held = 0
    for address, stored in plan.items():
        documents: Iterator[Mapping[str, object]]
        if archive._is_pulsed(address):
            documents = (
                waveform_document(address, stamp, trace, expire_at=expire_at, stored=stored)
                for stamp, expire_at, trace in zip(
                    stamps, expiry, archive.traces(address, reader_epoch_s), strict=True
                )
            )
        else:
            if address not in unchanging:
                trace: list[float] = stored.reduce(archive._held_trace(address)).tolist()
                unchanging[address] = _encoded_trace(address, trace, stored) or trace
            kept = unchanging[address]
            if isinstance(kept, _EncodedTrace):
                documents = (
                    kept.document(stamp, expire_at)
                    for stamp, expire_at in zip(stamps, expiry, strict=True)
                )
            else:
                documents = (
                    _trace_document(address, stamp, kept, expire_at, stored)
                    for stamp, expire_at in zip(stamps, expiry, strict=True)
                )
        elements = math.prod(stored.stored_shape)
        for document in documents:
            batch.append(document)
            held += elements
            if held >= _WAVEFORM_BATCH_ELEMENTS:
                yield batch
                batch, held = [], 0
    if batch:
        yield batch


def _submit_bounded(
    pool: ThreadPoolExecutor,
    pending: set[Future[None]],
    collection: Collection[dict[str, object]],
    documents: Sequence[Mapping[str, object]],
    limit: int,
) -> set[Future[None]]:
    """Queue one insert, first draining until fewer than ``limit`` are in flight.

    Draining is what bounds memory: an unbounded submit would let synthesis run
    ahead of the store and hold the entire window's documents at once. Results
    are collected as part of draining so an insert failure surfaces here rather
    than being swallowed by a future nobody reads.
    """
    while len(pending) >= limit:
        done = {future for future in pending if future.done()}
        if not done:
            next(iter(pending)).result()
            continue
        for future in done:
            future.result()
        pending -= done

    pending.add(pool.submit(_insert_chunk, collection, documents))
    return pending


def _insert_chunk(
    collection: Collection[dict[str, object]], documents: Sequence[Mapping[str, object]]
) -> None:
    """Insert one batch, unordered so the server may parallelize it internally."""
    if documents:
        # A document is a dict or the driver's own encoded document.
        collection.insert_many(cast("Sequence[dict[str, object]]", documents), ordered=False)


def _chunks(
    times: npt.NDArray[np.float64], expiry: npt.NDArray[np.float64], size: int
) -> Iterator[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """Split the grid into contiguous batches of at most ``size`` timestamps."""
    for start in range(0, len(times), size):
        stop = start + size
        yield times[start:stop], expiry[start:stop]


def oldest_sample(collection: Collection[dict[str, object]]) -> datetime | None:
    """The instant of the oldest stored sample, or ``None`` for an empty store.

    This is what honest archiver metadata reports as the start of coverage. The
    filter on ``date`` skips the manifest, which has none — and skipping it is
    the reason the manifest was given no ``date`` in the first place.
    """
    document = collection.find_one({DATE_FIELD: {"$exists": True}}, sort=[(DATE_FIELD, 1)])
    if document is None:
        return None
    stamp = document.get(DATE_FIELD)
    if not isinstance(stamp, datetime):
        return None
    return stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=UTC)
