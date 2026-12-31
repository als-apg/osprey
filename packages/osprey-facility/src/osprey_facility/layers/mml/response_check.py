"""The response check: each kept response export held against its model.

An mml import keeps a model's exported orbit-response matrix as
``imported/mml/<model>.response.json``. :func:`check_responses` re-measures
every block of each kept export on the model the facility file describes --
the deck the model names, driven through its wiring records -- and returns one
:class:`ModelCheck` per model, whose :attr:`~ModelCheck.line` is what
``osprey facility validate`` prints. Nothing is written.

**The comparison.** Both sides are in the physics units the export states. A
corrector is swept by the hardware width the export states for it, half either
side of the record's ``default``, and the response is the change of each
monitor's reading over the physics distance between the two arms. Each entry
is then held to a band that is a share of its own size, with a floor that is
a share of the whole export's scale::

    |model - file| <= 0.05 * max(|file|, 0.1 * rms(every compared entry))

**Which blocks are judged.** A block pairs a monitor family with a corrector
family. The ``plane`` of each wiring record is the one its monitor reads or its
corrector steers, which on an element the deck rolls is not the element's own
axis. An entry whose two planes are the same is judged, and so is every entry
of a corrector rolled halfway, which steers both planes. Any other entry is
compared and judged by nothing. A family can hold a rolled corrector beside
unrolled ones, so a block with entries of both sorts is returned in two parts
of one name, the judged one first. An unjudged part's sign agreement is not
counted: of a level corrector its model entries are the deck's coupling, at the
noise level, whose sign says nothing about the model. Of a corrector rolled by
part of a quarter turn they are the smaller part of its kick, which the check
does not hold to the export either.

**A corrector nothing judges fails.** A corrector with an entry above the
floor in an unjudged part and none in a judged one fails the check: the export
states a response the model does not put in that plane, as when the deck rolls
a corrector the machine does not. A family that steers nothing, such as a
quadrupole's, is not held to it. This does not find every wrong roll: a small
one stays inside the band, and one corrector among many moves neither the
median nor the share a block is judged on past its bar.

**An export that judges nothing.** An export with blocks of which none is
judged fails. One the exporter refused (``{"refused": <message>}``), as for a
machine with no stored response, states nothing about the model: its line gives
the message, and it fails nothing. Neither does one that lists no block.

**Rows are matched through the import's row table.** A response export states
a ``DeviceList`` per side; each row is matched to the device the import
recorded for that family's row in ``imported/mml/rows.json``
(:mod:`~osprey_facility.layers.mml.rows`) and to that device's wiring record
of the family's engine words. A row the export
marks ``Status`` 0 is the export's own exclusion and is not compared. A row no
wired device answers to, a column whose record names no deck element (it drives
a property of the whole deck, which the sweep does not step), a column with no
finite width and a column whose sweep leaves the deck without a solve are left
out of the comparison too, and ``validate`` then prints a second line for the
model, naming how many rows the check left out and why. Every corrector of a
model is swept in one call of the engine's response matrix, rows matched by the
readback addresses it returns, and its hardware entries are carried into the
export's physics units through the two records' calibrations; the engine names
each corrector whose sweep has no solve, so that corrector leaves its column
out and the rest are still judged.

**The monitor conversion is exact for linear calibrations only.** A monitor's
entries are carried into physics units by the one slope its calibration has
where a centred beam reads. A straight line has that slope everywhere; a table
does not, so a monitor whose calibration is a table is left out of the
comparison and counted on the second line.

**Reversed columns are set aside.** Inside a judged block, a corrector whose
entries above the floor disagree in sign on more than half of its compared
entries is left out of what the block counts. ``validate`` prints how many it
set aside and names them: a polarity stated the other way and a corrector the
deck wrongly rolls by half a turn look the same here.

**The machine is the block's origin.** A block whose export says ``model`` was
computed from the deck, so it states the machine as designed: its correctors
are swept on the model with every slice at its design, whatever ``factor`` a
slice states. Any other block was measured on a machine, and is held against
the model as wired, each slice's ``factor`` on its magnet.

**The bar is the block's origin too.** A model-derived block has to be
reproduced: at least 0.99 of its counted entries inside the band. A measured
block is read more loosely:
the median size of model over file, above the floor, sits in 0.8 to 1.25 and
the sign agrees on at least 0.95 of the entries above the floor. Either way a
judged block needs one entry above the floor, in a column that is not reversed.
A model passes when every judged block of its export passes and no corrector is
left unjudged, and the line names the block nearest its bar.

The engine is the plug-in the model's ``engine`` names, loaded through its entry
point.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, Any

from osprey_connectors.simulation.engines import wired_channels
from osprey_facility.layers.mml.mapping import (
    LAYER_DIR,
    MAPPING_FILE,
    exported_number,
    exported_word,
    read_mapping,
)
from osprey_facility.layers.mml.rows import read_rows
from osprey_facility.records import FacilityRecords

__all__ = [
    "FLOOR_FRACTION",
    "MEASURED_RATIO",
    "MEASURED_SIGN",
    "MODEL_INSIDE_BAND",
    "MODEL_ORIGIN",
    "POLARITY_SHARE",
    "RESPONSE_SUFFIX",
    "TOLERANCE_FRACTION",
    "Block",
    "Entry",
    "Figures",
    "LeftOut",
    "ModelCheck",
    "Verdict",
    "banded",
    "check_responses",
    "compare",
    "figures",
    "judge",
    "report",
]

#: The share of an entry's own scale the model may differ by.
TOLERANCE_FRACTION = 0.05

#: The share of the whole export's rms below which an entry is held to size
#: alone and its sign is not asserted.
FLOOR_FRACTION = 0.1

#: The share of a column's compared entries that has to disagree in sign
#: before the column is set aside as reversed.
POLARITY_SHARE = 0.5

#: The origin word of a block computed from a deck.
MODEL_ORIGIN = "model"

#: The share of a model-derived block's counted entries inside the band.
MODEL_INSIDE_BAND = 0.99

#: The band a measured block's median model-over-file size sits in.
MEASURED_RATIO = (0.8, 1.25)

#: The share of a measured block's entries above the floor agreeing in sign.
MEASURED_SIGN = 0.95

#: How many correctors a line names before it counts the rest.
_NAMED_CORRECTORS = 3

#: File-name suffix of a model's kept response export under the layer.
RESPONSE_SUFFIX = ".response.json"

# -- the figures -------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    """One matrix entry, as the export states it and as the model measured it.

    Attributes:
        monitor_address: The channel the row was read on.
        actuator_address: The channel the column was driven through.
        monitor_device: The 1-based row of the entry in the export's block.
        actuator_device: The 1-based column of the entry in the export's block.
        file_value: The exported entry, in the export's physics units.
        model_value: What the model did, in the same units.
        tolerance: The band this entry has to fall inside.
        floor: The floor this entry is weighed against.
    """

    monitor_address: str
    actuator_address: str
    monitor_device: int
    actuator_device: int
    file_value: float
    model_value: float
    tolerance: float = 0.0
    floor: float = 0.0

    @property
    def deviation(self) -> float:
        """How far the model landed from the export."""
        return abs(self.model_value - self.file_value)

    @property
    def passed(self) -> bool:
        """Whether the entry is inside its band."""
        return self.deviation <= self.tolerance

    @property
    def above_floor(self) -> bool:
        """Whether the export states an entry large enough for its sign to count."""
        return abs(self.file_value) > self.floor

    @property
    def sign_agrees(self) -> bool | None:
        """Whether both sides move the beam the same way; ``None`` below the floor."""
        if not self.above_floor:
            return None
        return self.model_value * self.file_value > 0.0

    @property
    def ratio(self) -> float:
        """The model over the export; ``nan`` where the export states zero."""
        if self.file_value == 0.0:
            return math.nan
        return self.model_value / self.file_value


@dataclass(frozen=True)
class Figures:
    """What one set of compared entries says about the model.

    Attributes:
        compared: How many entries were held against the export.
        passed: How many of them are inside their band.
        checked: How many sit above the floor.
        agreed: How many of those agree in sign; ``None`` for an unjudged
            block, whose sign is not asserted.
        median_ratio: The median model-over-file size above the floor;
            ``nan`` when no entry is above it.
    """

    compared: int
    passed: int
    checked: int
    agreed: int | None
    median_ratio: float

    @property
    def pass_ratio(self) -> float:
        """The share inside the band; ``nan`` when nothing was compared."""
        return self.passed / self.compared if self.compared else math.nan

    @property
    def sign_ratio(self) -> float:
        """The share above the floor agreeing in sign.

        ``nan`` when none is above it or when the sign is not counted.
        """
        if self.agreed is None or not self.checked:
            return math.nan
        return self.agreed / self.checked


def figures(entries: Iterable[Entry], *, judged: bool = True) -> Figures:
    """Weigh a set of banded entries.

    Args:
        entries: The entries, each carrying its band and floor.
        judged: Whether the entries belong to a judged block; an unjudged
            block counts no sign agreement.

    Returns:
        The counts and the median size ratio, which is taken above the floor
        alone.
    """
    weighed = tuple(entries)
    checked = [entry for entry in weighed if entry.above_floor]
    return Figures(
        compared=len(weighed),
        passed=sum(1 for entry in weighed if entry.passed),
        checked=len(checked),
        agreed=sum(1 for entry in checked if entry.sign_agrees) if judged else None,
        median_ratio=_median(
            sorted(abs(entry.ratio) for entry in checked if math.isfinite(entry.ratio))
        ),
    )


@dataclass(frozen=True)
class LeftOut:
    """The rows of an export's blocks left out of the comparison, by reason.

    A row is counted once per block that states it, monitor rows and
    corrector rows alike.

    Attributes:
        unwired: Rows no wired device of the family answers to, and corrector
            rows whose record names no deck element to step.
        no_width: Corrector rows with no finite sweep width, or whose width
            spans no physics distance through the corrector's calibration.
        unsolved: Corrector rows whose sweep leaves the deck without a solve.
        table_calibration: Monitor rows whose calibration is a table, which
            no single slope converts.
    """

    unwired: int = 0
    no_width: int = 0
    unsolved: int = 0
    table_calibration: int = 0

    @property
    def total(self) -> int:
        """Every row left out."""
        return self.unwired + self.no_width + self.unsolved + self.table_calibration

    def __add__(self, other: LeftOut) -> LeftOut:
        return LeftOut(
            self.unwired + other.unwired,
            self.no_width + other.no_width,
            self.unsolved + other.unsolved,
            self.table_calibration + other.table_calibration,
        )


@dataclass(frozen=True)
class Block:
    """One monitor family against one corrector family, or the part of it one verdict covers.

    Attributes:
        monitor_family: The family the rows were read on, as the export names it.
        actuator_family: The family the columns were driven through.
        origin: Where the export says the block came from.
        entries: Every compared entry.
        judged: Whether the monitors read the plane the correctors drive.
        reversed_columns: The columns of a judged block set aside as reversed,
            by ``actuator_device``.
        left_out: The export's rows of the block that were not compared.
        steers: Whether the corrector family steers the beam, so that each of
            its correctors has to be judged somewhere.
    """

    monitor_family: str
    actuator_family: str
    origin: str
    entries: tuple[Entry, ...]
    judged: bool
    reversed_columns: tuple[int, ...] = ()
    left_out: LeftOut = field(default_factory=LeftOut)
    steers: bool = True

    @property
    def name(self) -> str:
        """The block as a line names it: ``<monitor family>/<corrector family>``."""
        return f"{self.monitor_family}/{self.actuator_family}"

    @property
    def counted(self) -> tuple[Entry, ...]:
        """Every entry outside the reversed columns."""
        if not self.reversed_columns:
            return self.entries
        aside = set(self.reversed_columns)
        return tuple(entry for entry in self.entries if entry.actuator_device not in aside)

    @property
    def reversed_correctors(self) -> tuple[str, ...]:
        """The addresses of the reversed columns, in the export's order."""
        address = {entry.actuator_device: entry.actuator_address for entry in self.entries}
        return tuple(address[column] for column in self.reversed_columns)

    @property
    def counts(self) -> Figures:
        """The figures the block is judged on, reversed columns left out."""
        return figures(self.counted, judged=self.judged)

    @property
    def full(self) -> Figures:
        """The figures of every entry of the block."""
        return figures(self.entries, judged=self.judged)


def banded(block: Block, floor: float) -> Block:
    """Hold every entry of one block to the export's floor.

    Args:
        block: A block whose entries carry no band yet.
        floor: ``FLOOR_FRACTION`` of the rms of every compared entry of the
            export.

    Returns:
        The block with each entry's ``floor`` and ``tolerance`` set and, where
        it is judged, its reversed columns named.
    """
    entries = tuple(
        replace(
            entry,
            floor=floor,
            tolerance=TOLERANCE_FRACTION * max(abs(entry.file_value), floor),
        )
        for entry in block.entries
    )
    return replace(
        block,
        entries=entries,
        reversed_columns=_reversed(entries) if block.judged else (),
    )


def _reversed(entries: Sequence[Entry]) -> tuple[int, ...]:
    """The columns whose entries above the floor mostly disagree in sign.

    The flipped entries are counted against every compared entry of the
    column, so a column has to be mostly sizable as well as mostly flipped.
    """
    columns: dict[int, list[Entry]] = {}
    for entry in entries:
        columns.setdefault(entry.actuator_device, []).append(entry)
    found: list[int] = []
    for device, column in sorted(columns.items()):
        flipped = sum(1 for entry in column if entry.sign_agrees is False)
        if flipped > POLARITY_SHARE * len(column):
            found.append(device)
    return tuple(found)


def _rms(values: Iterable[float]) -> float:
    squares = [value * value for value in values]
    return math.sqrt(sum(squares) / len(squares)) if squares else 0.0


def _median(values: Sequence[float]) -> float:
    """The median of an ordered sequence; ``nan`` when it is empty."""
    if not values:
        return math.nan
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return 0.5 * (values[middle - 1] + values[middle])


# -- the verdict -------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """One figure of one judged block against its bar.

    Attributes:
        block: The block's name, ``-`` when the export holds no judged block.
        origin: The block's origin word.
        figure: The figure's name and value, as the line prints them.
        bar: The bar the figure is held to, as the line prints it.
        passed: Whether the figure meets the bar.
        margin: How far inside the bar the figure sits, as a share of the
            distance from the bar to the figure's best value; negative
            outside it.
    """

    block: str
    origin: str
    figure: str
    bar: str
    passed: bool
    margin: float


def _share(value: float) -> str:
    return f"{value:.3f}"


def _verdicts(block: Block) -> list[Verdict]:
    """Every figure one judged block is held to, each against its bar."""
    counts = block.counts
    if not counts.checked and block.reversed_columns:
        columns = len({entry.actuator_device for entry in block.entries})
        kept = columns - len(block.reversed_columns)
        figure = f"columns not reversed {kept} of {columns}"
        return [Verdict(block.name, block.origin, figure, "1", False, -math.inf)]
    if not counts.checked:
        return [Verdict(block.name, block.origin, "above floor 0", "1", False, -math.inf)]
    if block.origin == MODEL_ORIGIN:
        share = counts.pass_ratio
        return [
            Verdict(
                block.name,
                block.origin,
                f"inside band {_share(share)}",
                f"{MODEL_INSIDE_BAND:g}",
                share >= MODEL_INSIDE_BAND,
                (share - MODEL_INSIDE_BAND) / (1.0 - MODEL_INSIDE_BAND),
            )
        ]
    low, high = MEASURED_RATIO
    ratio = counts.median_ratio
    inside = math.isfinite(ratio) and low <= ratio <= high
    reach = (
        math.log(min(ratio / low, high / ratio)) / math.log(math.sqrt(high / low))
        if math.isfinite(ratio) and ratio > 0.0
        else -math.inf
    )
    sign = counts.sign_ratio
    return [
        Verdict(
            block.name,
            block.origin,
            f"median ratio {_share(ratio)}",
            f"{low:g} to {high:g}",
            inside,
            reach,
        ),
        Verdict(
            block.name,
            block.origin,
            f"sign agreement {_share(sign)}",
            f"{MEASURED_SIGN:g}",
            sign >= MEASURED_SIGN,
            (sign - MEASURED_SIGN) / (1.0 - MEASURED_SIGN),
        ),
    ]


def _named(addresses: Sequence[str]) -> str:
    """Correctors as a line names them: how many, then the first by address."""
    named = f"{len(addresses)}: {', '.join(addresses[:_NAMED_CORRECTORS])}"
    more = len(addresses) - _NAMED_CORRECTORS
    return f"{named} and {more} more" if more > 0 else named


def _unjudged(blocks: Sequence[Block]) -> list[Verdict]:
    """One failing figure per block that holds correctors nothing judges, naming them.

    Such a corrector has an entry above the floor in a part that is not
    judged, and none above it in one that is.
    """

    def sizable(block: Block) -> list[str]:
        """The correctors with an entry above the floor, in the export's order."""
        columns = {
            entry.actuator_device: entry.actuator_address
            for entry in block.entries
            if entry.above_floor
        }
        return [columns[column] for column in sorted(columns)]

    judged = {address for block in blocks if block.judged for address in sizable(block)}
    found: list[Verdict] = []
    for block in blocks:
        if block.judged or not block.steers:
            continue
        missed = [address for address in sizable(block) if address not in judged]
        if not missed:
            continue
        figure = f"correctors not judged {_named(missed)}"
        found.append(Verdict(block.name, block.origin, figure, "0", False, -math.inf))
    return found


def judge(blocks: Iterable[Block], origin: str = "") -> Verdict:
    """Return the figure of the judged blocks that sits nearest its bar.

    A failing figure comes before a passing one, so the verdict passes only
    when every judged block passes every figure it is held to and no corrector
    is left unjudged.

    Args:
        blocks: The banded blocks of one export.
        origin: The origin word to state when no block is judged.

    Returns:
        The worst figure; ``judged blocks 0`` when no block is judged, which
        fails an export that has blocks and passes one that has none.
    """
    held = tuple(blocks)
    if not held:
        return Verdict("-", origin, "judged blocks 0", "0", True, math.inf)
    found = [verdict for block in held if block.judged for verdict in _verdicts(block)]
    if not found:
        return Verdict("-", origin, "judged blocks 0", "1", False, -math.inf)
    found += _unjudged(held)
    return min(found, key=lambda verdict: (verdict.passed, verdict.margin))


@dataclass(frozen=True)
class ModelCheck:
    """One model's response check.

    Attributes:
        model: The model's name.
        verdict: The figure nearest its bar.
        left_out: The export's rows the check did not compare.
        reversed_columns: The correctors each judged block set aside as
            reversed, by block name; a block that set none aside is not listed.
        refused: Why the exporter wrote no response, blank when it gave no
            reason; ``None`` when it wrote one. A refused export is not
            checked, and its ``verdict`` passes.
    """

    model: str
    verdict: Verdict
    left_out: LeftOut = field(default_factory=LeftOut)
    reversed_columns: tuple[tuple[str, tuple[str, ...]], ...] = ()
    refused: str | None = None

    @property
    def passed(self) -> bool:
        """Whether every judged block of the model's export passes."""
        return self.verdict.passed

    @property
    def line(self) -> str:
        """The verdict line ``osprey facility validate`` prints for the model."""
        if self.refused is not None:
            reason = f": {self.refused}" if self.refused else ""
            return f"response check {self.model}: not checked, the export was refused{reason}"
        verdict = self.verdict
        word = "pass" if verdict.passed else "fail"
        return (
            f"response check {self.model}: {verdict.origin} {verdict.block} "
            f"{verdict.figure} ({word} at {verdict.bar})"
        )

    @property
    def lines(self) -> list[str]:
        """The verdict line, then the reversed columns and the rows left out, where there are any.

        A row the export marks ``Status`` 0 is the export's own exclusion and
        is not counted.
        """
        said = [self.line]
        if self.reversed_columns:
            total = sum(len(aside) for _, aside in self.reversed_columns)
            blocks = "; ".join(f"{name} {_named(aside)}" for name, aside in self.reversed_columns)
            said.append(
                f"response check {self.model}: reversed columns set aside {total} ({blocks})"
            )
        left = self.left_out
        if left.total:
            said.append(
                f"response check {self.model}: left out {left.total} rows "
                f"({left.unwired} unwired, {left.no_width} no width, {left.unsolved} unsolved, "
                f"{left.table_calibration} table calibration)"
            )
        return said


def report(checks: Iterable[ModelCheck], file: IO[Any] | None = None) -> bool:
    """Print each check's lines and say whether every one passed.

    Args:
        checks: The checks, in the order they are printed.
        file: Where the lines go; standard error when omitted.

    Returns:
        ``True`` when no check failed.
    """
    import sys

    stream = sys.stderr if file is None else file
    passed = True
    for check in checks:
        for line in check.lines:
            print(line, file=stream)
        passed = passed and check.passed
    return passed


# -- the exported document ---------------------------------------------------


def _first(value: Any) -> Any:
    """A one-entry list unwrapped, the way an exported column vector writes a scalar."""
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _side(block: Mapping[str, Any], side: str) -> Mapping[str, Any]:
    body = block.get(side)
    return body if isinstance(body, Mapping) else {}


def _list(body: Mapping[str, Any], key: str) -> list[Any]:
    value = body.get(key)
    return list(value) if isinstance(value, list) else []


def _row_key(row: Any) -> tuple[int, ...] | None:
    """One ``DeviceList`` row as the key both sides are matched on."""
    values = row if isinstance(row, list | tuple) else [row]
    key: list[int] = []
    for value in values:
        number = exported_number(value)
        if number is None or number != int(number):
            return None
        key.append(int(number))
    return tuple(key) if key else None


def _widths(block: Mapping[str, Any]) -> list[float | None]:
    """The hardware sweep width of each corrector row; ``None`` where none is stated.

    A block stating one number sweeps every row by it; a list of another
    length than the corrector rows states no width for any of them.
    """
    rows = len(_list(_side(block, "actuator"), "device_list"))
    stated = block.get("actuator_delta")
    values = list(stated) if isinstance(stated, list) else [stated] * rows
    if len(values) != rows:
        return [None] * rows
    widths = [exported_number(_first(value)) for value in values]
    return [width or None for width in widths]


def _kept_rows(
    block: Mapping[str, Any], side: str, records: Mapping[tuple[int, ...], Any]
) -> tuple[dict[int, Any], LeftOut]:
    """The rows of one side that reach a wiring record, keyed by position in the export.

    A row the export marks ``Status`` 0 is skipped and not counted.

    Returns:
        The kept rows, and the rows left out as unwired.
    """
    body = _side(block, side)
    statuses = _list(body, "status")
    kept: dict[int, Any] = {}
    unwired = 0
    for index, row in enumerate(_list(body, "device_list")):
        status = exported_number(_first(statuses[index])) if index < len(statuses) else None
        if status is not None and status == 0.0:
            continue
        key = _row_key(row)
        record = records.get(key) if key is not None else None
        if record is None:
            unwired += 1
        else:
            kept[index] = record
    return kept, LeftOut(unwired=unwired)


def _matrix(data: Any, row: int, column: int) -> float | None:
    if not isinstance(data, list) or row >= len(data):
        return None
    line = data[row]
    if not isinstance(line, list) or column >= len(line):
        return None
    return exported_number(line[column])


def _well_shaped(block: Mapping[str, Any]) -> bool:
    """Whether the matrix is one row per monitor row and one column per corrector row."""
    monitors = len(_list(_side(block, "monitor"), "device_list"))
    actuators = len(_list(_side(block, "actuator"), "device_list"))
    data = block.get("data")
    rows = data if isinstance(data, list) else []
    widths = {len(row) if isinstance(row, list) else 0 for row in rows}
    return bool(rows) and bool(monitors) and len(rows) == monitors and widths <= {actuators}


# -- the facility file -------------------------------------------------------


def _steps_an_element(record: Mapping[str, Any]) -> bool:
    """Whether a corrector record binds a deck element the sweep can step.

    A record naming neither an element nor slices drives a property of the
    whole deck, which a per-corrector sweep does not step.
    """
    return record.get("element") is not None or bool(record.get("slices"))


def _planes(record: Mapping[str, Any]) -> tuple[str, ...]:
    """The planes a monitor reads or a steerer acts in: both of one rolled halfway."""
    plane = record.get("plane")
    return ("x", "y") if plane is None else (str(plane),)


def _family_records(
    document: Mapping[str, Any],
    model: Mapping[str, Any],
    family_rows: Mapping[tuple[int, ...], str],
    engine: Any,
    direction: str,
) -> dict[tuple[int, ...], Mapping[str, Any]]:
    """One family's wiring records in a model, keyed by the export row of their device.

    ``family_rows`` is the family's ``{row: device id}`` from the import's row
    table. A record belongs to the family when its address sits on one of
    those devices and its engine block is the one the mapping wires the family
    through. A device carrying no such record, or several, binds nothing.
    """
    rows: dict[str, list[tuple[int, ...]]] = {}
    for key, owner in family_rows.items():
        rows.setdefault(owner, []).append(key)
    records = FacilityRecords(document)
    words = engine.words()
    found: dict[tuple[int, ...], list[Mapping[str, Any]]] = {}
    for record in wired_channels(model.get("wiring", [])):
        channel = records.record("channel", str(record.get("address"))) or {}
        device = (channel.get("on") or {}).get("device")
        if device not in rows or record.get("direction") != direction:
            continue
        if dict(record.get("engine") or {}) != words:
            continue
        for key in rows[device]:
            found.setdefault(key, []).append(record)
    return {key: records[0] for key, records in found.items() if len(records) == 1}


# -- the model ---------------------------------------------------------------


def _engine(model: Mapping[str, Any]) -> Any:
    """The simulation engine ``model`` names.

    Raises:
        FacilityBuildError: ``engine-missing`` when an engine route is bound
            and the engine is not found on it.
        KeyError: No route is bound and nothing is registered as the engine.
    """
    from osprey_connectors.simulation.engine_runtime import lookup_engine
    from osprey_facility.validate import engine_missing

    name = str(model["engine"])
    engine = lookup_engine(name)
    if engine is None:
        stop = engine_missing(model)
        if stop is not None:
            raise stop
        raise KeyError(name)
    return engine


def _physics_span(record: Mapping[str, Any], held: float, width: float) -> float:
    """The physics distance between ``held + width/2`` and ``held - width/2``."""
    from osprey_connectors.simulation.engines import curve_from_record, to_physics

    curve = curve_from_record((record.get("calibration") or {}).get("curve"))
    return to_physics(curve, held + 0.5 * width) - to_physics(curve, held - 0.5 * width)


def _table_calibrated(record: Mapping[str, Any]) -> bool:
    """Whether a record's hardware-to-physics curve is a table."""
    from osprey_connectors.simulation.engines import Table, curve_from_record

    return isinstance(curve_from_record((record.get("calibration") or {}).get("curve")), Table)


def _monitor_gain(record: Mapping[str, Any]) -> float:
    """A monitor's physics reading per hardware unit, where a centred beam reads.

    Exact for a linear calibration, whose slope is the same everywhere; a
    table-calibrated monitor is never converted.
    """
    from osprey_connectors.simulation.engines import curve_from_record, to_hardware

    calibration = record.get("calibration") or {}
    curve = curve_from_record(calibration.get("curve"))
    if curve is None:
        return 1.0
    centred = to_hardware(curve, curve_from_record(calibration.get("inverse")), 0.0)
    step = 1.0e-6 * max(1.0, abs(centred))
    return _physics_span(record, centred, step) / step


def _states_the_design(origin: str) -> bool:
    """Whether a block of this origin states the machine as designed, not the one wired."""
    return origin == MODEL_ORIGIN


def _as_designed(wiring: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The wiring records of the machine as designed: no slice states a ``factor``.

    A slice's ``factor`` is what one magnet gives of its design; without it
    the engine holds every element at what the deck states.
    """
    designed: list[Mapping[str, Any]] = []
    for record in wiring:
        slices = record.get("slices")
        if slices and any("factor" in piece for piece in slices):
            record = {
                **record,
                "slices": [
                    {key: value for key, value in piece.items() if key != "factor"}
                    for piece in slices
                ],
            }
        designed.append(record)
    return designed


def _responses(
    engine: Any,
    deck: Path,
    wiring: Sequence[Mapping[str, Any]],
    settings: Any,
    wanted: Sequence[tuple[str, float, float]],
) -> dict[tuple[str, float], dict[str, float] | None]:
    """Each wanted corrector's response on every wired monitor, by monitor address.

    Every corrector of a model is stepped in one engine call, one more call
    only for each further width the export states for the same corrector.
    The engine's response matrix states hardware readback per hardware
    setpoint; each entry is carried into physics reading per physics unit of
    the corrector through the monitor's calibration and the corrector's
    physics ``span`` over its hardware ``width``.

    Args:
        engine: The model's simulation engine plug-in.
        deck: The model's deck.
        wiring: The model's wiring records.
        settings: The model's settings.
        wanted: ``(address, width, span)`` per corrector sweep, in the order
            the sweeps are met.

    Returns:
        Per ``(address, width)``: the response on every monitor whose
        calibration is not a table, or ``None`` when the engine names the
        corrector's sweep as leaving the deck without a solve.
    """
    rounds: list[list[tuple[str, float, float]]] = []
    for address, width, span in wanted:
        free = next(
            (sweeps for sweeps in rounds if all(address != other for other, _, _ in sweeps)),
            None,
        )
        if free is None:
            free = []
            rounds.append(free)
        free.append((address, width, span))

    monitors = {str(record["address"]): record for record in wired_channels(wiring)}
    found: dict[tuple[str, float], dict[str, float] | None] = {}
    for sweeps in rounds:
        result = engine.response_matrix(
            deck,
            wiring,
            settings,
            [address for address, _, _ in sweeps],
            {address: width for address, width, _ in sweeps},
        )
        gains = {
            index: _monitor_gain(monitors[row])
            for index, row in enumerate(result.rows)
            if not _table_calibrated(monitors[row])
        }
        column = {address: index for index, address in enumerate(result.columns)}
        for address, width, span in sweeps:
            if address in result.unsolved:
                found[(address, width)] = None
                continue
            per_hardware = width / span
            found[(address, width)] = {
                result.rows[index]: float(result.matrix[index, column[address]])
                * gain
                * per_hardware
                for index, gain in gains.items()
            }
    return found


# -- the comparison ----------------------------------------------------------


@dataclass(frozen=True)
class _Gathered:
    """One export block as :func:`compare` gathers it before the sweep.

    Attributes:
        block: The export's block.
        monitor_family: The block's monitor family.
        actuator_family: The block's corrector family.
        judged: Whether a kept corrector steers the plane a kept monitor reads.
        steers: Whether the corrector family steers the beam.
        rows: The kept monitor rows, by export row, each with its record.
        swept: Each corrector column to sweep: its export column, its record
            and its hardware width.
        origin: Where the export says the block came from.
        left_out: What the gathering left out.
    """

    block: Mapping[str, Any]
    monitor_family: str
    actuator_family: str
    judged: bool
    steers: bool
    rows: dict[int, Mapping[str, Any]]
    swept: list[tuple[int, Mapping[str, Any], float]]
    left_out: LeftOut
    origin: str


def _kept_export(facility_dir: Path, name: str) -> dict[str, Any]:
    """A model's kept response export; empty when its document is no mapping."""
    path = facility_dir / LAYER_DIR / f"{name}{RESPONSE_SUFFIX}"
    response = json.loads(path.read_text(encoding="utf-8"))
    return response if isinstance(response, dict) else {}


def _refusal(response: Mapping[str, Any]) -> str | None:
    """Why the exporter wrote no response, on one line; ``None`` when it wrote one."""
    if "refused" not in response or response.get("blocks"):
        return None
    return " ".join(exported_word(response["refused"]).split())


def compare(
    facility_dir: Path, document: Mapping[str, Any], model: Mapping[str, Any]
) -> tuple[Block, ...]:
    """Hold every block of one model's kept response export against the model.

    Args:
        facility_dir: The ``facility`` directory.
        document: The facility file the build made of it.
        model: The model's record in ``document``, carrying its ``deck`` and
            filled ``wiring``.

    Returns:
        The banded blocks, in the order the export writes them, a block whose
        entries are judged in part as two; empty when the export states none.
    """
    name = model["name"]
    stated = _kept_export(facility_dir, str(name)).get("blocks")
    blocks = [block for block in stated or [] if isinstance(block, dict)]

    mapping = read_mapping(facility_dir / MAPPING_FILE)
    wiring = next(
        (entry.wiring for entry in mapping.models.values() if entry.name == name),
        {},
    )

    table = read_rows(facility_dir)

    def records(family: str, direction: str) -> dict[tuple[int, ...], Mapping[str, Any]]:
        wired = wiring.get(family)
        if wired is None or wired.engine is None or family not in mapping.families:
            return {}
        family_rows = table.get((str(name), family), {})
        return _family_records(document, model, family_rows, wired.engine, direction)

    def own_plane(family: str, direction: str) -> str | None:
        """The plane the model's engine says a family's engine words mean, on a level element."""
        wired = wiring.get(family)
        if wired is None or wired.engine is None:
            return None
        record = {"element": family, "direction": direction, "engine": wired.engine.words()}
        try:
            stated: str | None = _engine(model).describe(record)["plane"]
        except ValueError:
            return None
        return stated

    def planes(kept: Mapping[int, Any], own: str | None) -> set[str]:
        """The planes the kept records of a family work in.

        Of a family with no kept record its ``own`` one, so that a block
        nothing matches is not passed over.
        """
        if own is None:
            return set()
        if not kept:
            return {own}
        return {plane for record in kept.values() for plane in _planes(record)}

    gathered: list[_Gathered] = []
    # The sweeps of each machine: the one designed, the one wired.
    wanted: dict[bool, dict[tuple[str, float], float]] = {True: {}, False: {}}
    for block in blocks:
        origin = exported_word(block.get("origin")) or "unstated"
        designed = _states_the_design(origin)
        monitor_family = exported_word(_side(block, "monitor").get("family"))
        actuator_family = exported_word(_side(block, "actuator").get("family"))
        rows, left_rows = _kept_rows(block, "monitor", records(monitor_family, "read"))
        correctors = {
            key: record
            for key, record in records(actuator_family, "write").items()
            if _steps_an_element(record)
        }
        columns, left_columns = _kept_rows(block, "actuator", correctors)
        steered = own_plane(actuator_family, "write")
        judged = planes(rows, own_plane(monitor_family, "read")) & planes(columns, steered)
        left_out = left_rows + left_columns
        tabled = [row for row, monitor in rows.items() if _table_calibrated(monitor)]
        for row in tabled:
            del rows[row]
        left_out += LeftOut(table_calibration=len(tabled))
        swept: list[tuple[int, Mapping[str, Any], float]] = []
        if rows and columns and "deck" in model and _well_shaped(block):
            widths = _widths(block)
            for column, actuator in columns.items():
                width = widths[column] if column < len(widths) else None
                # A filled setpoint's default is the deck's own value, the one
                # response_matrix steps about.
                held = float(actuator.get("default") or 0.0)
                span = math.nan if width is None else _physics_span(actuator, held, width)
                if width is None or not math.isfinite(span) or span == 0.0:
                    left_out += LeftOut(no_width=1)
                    continue
                wanted[designed].setdefault((str(actuator["address"]), width), span)
                swept.append((column, actuator, width))
        gathered.append(
            _Gathered(
                block=block,
                monitor_family=monitor_family,
                actuator_family=actuator_family,
                judged=bool(judged),
                steers=steered is not None,
                rows=rows,
                swept=swept,
                left_out=left_out,
                origin=origin,
            )
        )

    as_wired = list(model.get("wiring", []))
    measured_by: dict[bool, dict[tuple[str, float], dict[str, float] | None]] = {}
    for designed, sweeps in wanted.items():
        if not sweeps:
            continue
        measured_by[designed] = _responses(
            _engine(model),
            facility_dir / model["deck"],
            _as_designed(as_wired) if designed else as_wired,
            model.get("settings"),
            [(address, width, span) for (address, width), span in sweeps.items()],
        )

    drafts: list[Block] = []
    for kept in gathered:
        # The entries that are judged, and those that are not.
        parts: dict[bool, list[Entry]] = {True: [], False: []}
        left_out = kept.left_out
        responses = measured_by.get(_states_the_design(kept.origin), {})
        for column, actuator, width in kept.swept:
            measured = responses[(str(actuator["address"]), width)]
            if measured is None:
                left_out += LeftOut(unsolved=1)
                continue
            for row, monitor in kept.rows.items():
                file_value = _matrix(kept.block.get("data"), row, column)
                model_value = measured.get(monitor["address"])
                if file_value is None or model_value is None:
                    continue
                judged_entry = kept.steers and monitor.get("plane") in _planes(actuator)
                parts[judged_entry].append(
                    Entry(
                        monitor_address=monitor["address"],
                        actuator_address=actuator["address"],
                        monitor_device=row + 1,
                        actuator_device=column + 1,
                        file_value=file_value,
                        model_value=model_value,
                    )
                )
        for judged_part in (True, False):
            if not parts[judged_part] and judged_part is not kept.judged:
                continue
            drafts.append(
                Block(
                    monitor_family=kept.monitor_family,
                    actuator_family=kept.actuator_family,
                    origin=kept.origin,
                    entries=tuple(parts[judged_part]),
                    judged=judged_part,
                    left_out=left_out,
                    steers=kept.steers,
                )
            )
            # The rows left out are the whole block's: its first part carries them.
            left_out = LeftOut()

    floor = FLOOR_FRACTION * _rms(entry.file_value for draft in drafts for entry in draft.entries)
    return tuple(banded(draft, floor) for draft in drafts)


def check_responses(facility_dir: Path, document: Mapping[str, Any]) -> list[ModelCheck]:
    """Check every model of the facility file that has a kept response export.

    Args:
        facility_dir: The ``facility`` directory.
        document: The facility file the build made of it.

    Returns:
        One check per model with ``imported/mml/<model>.response.json``,
        sorted by model name; empty when no export is kept.
    """
    layer = facility_dir / LAYER_DIR
    checks: list[ModelCheck] = []
    for model in sorted(document.get("models", []), key=lambda entry: str(entry.get("name"))):
        if not (layer / f"{model.get('name')}{RESPONSE_SUFFIX}").is_file():
            continue
        name = str(model["name"])
        blocks = compare(facility_dir, document, model)
        origin = next((block.origin for block in blocks), "unstated")
        checks.append(
            ModelCheck(
                name,
                judge(blocks, origin),
                left_out=sum((block.left_out for block in blocks), LeftOut()),
                reversed_columns=tuple(
                    (block.name, block.reversed_correctors)
                    for block in blocks
                    if block.reversed_columns
                ),
                refused=_refusal(_kept_export(facility_dir, name)),
            )
        )
    return checks
