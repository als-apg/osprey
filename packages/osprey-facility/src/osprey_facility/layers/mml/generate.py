"""Part A of a Middle Layer configuration, generated from the model.

Part A is the state a Middle Layer start-up leaves: its accelerator object (AO),
its accelerator data (AD) and its lattice. :func:`generate` writes the AO and the
AD from the model alone. It is a pure function of the facility's files: it starts
no program, needs no MATLAB, reads no clock and writes nothing into the facility.
The lattice comes in through a hook (:data:`LatticeHook`);
:func:`osprey_facility.layers.mml.lattice.hook` gives the one that forms the
lattice parts from the table and the model's deck. A value of a lattice part the
model does not state is the hook's to report (:attr:`Lattice.missing`), and is
missing as any other value is.

The inputs
----------

All inputs are paths the facility supplies:

``facility``
    The ``facility/`` directory. Every fact path is relative to it.
``ownership``
    The ownership table, a CSV file (lines starting ``#`` are comments) with one
    row per value path of part A and the columns ``value_path``, ``class``,
    ``owner``, ``fact_path``, ``held``, ``derived_from``, ``reason`` and
    ``source``. The table is the only source of ownership: a value's owner is the
    table's, and its fact path is the table's. ``owner`` is ``generic`` (a machine
    fact of the model), ``ml-only`` (a fact only the Middle Layer has) or
    ``logic`` (a value the hand-written start-up sets). Any other owner, or a
    value path twice, stops the generator. Two optional columns state how far
    an item is known: ``item_status`` (``measured``, ``design``, ``stand-in`` or
    ``not-measured``; empty where the table states none) and ``stand_in`` (what
    a stand-in stands for and where the real value comes from, set only for a
    ``stand-in``). Only a ``stand-in`` is marked: its owner row's reason is
    ``STAND-IN: <stand_in>``. No generated file holds a value beside a comment
    (the records are JSON, the loader holds no value), so the owner row is where
    the mark is. A table without the columns, or a row without a status, writes
    what it wrote before them; the ``reason`` column is the table's own and
    reaches no generated file.
``form``
    Optional. The form of the structs, a CSV file with the columns ``path``,
    ``fact`` and ``value``: ``fields`` (the field names of the struct at
    ``path``, joined by ``;``), ``padding`` (``<rows>x<columns>``, the size a
    char matrix is padded to), ``empty`` (``<class> <rows>x<columns>``, the
    value at ``path`` when its fact path finds nothing or an empty value),
    ``shape`` (``once``, ``per-device`` or ``per-device-cell``: whether a value
    found once per row is stated once, as one array of a row per row, or as a
    cell column of one cell per row) and ``unit`` (``<unit> from <unit>``: the
    unit the value is shown in, and the model's, which differ in an SI prefix
    only). Other facts are not this generator's; a malformed one stops it.
``guard``
    Optional. The guard of the protection values, a CSV file with the columns
    ``value_path``, ``address``, ``min_value`` and ``max_value``: the owner's word
    on the band a guarded value holds for one address. The last row of a value
    path and address holds. The generator reads the model's band for that address
    through the value's fact path and stops (:class:`GuardError`) when the two
    differ, or when the model holds no band for it. A row whose band is no pair
    of numbers stops it (:class:`GenerateError`).

Fact paths
----------

A fact path is ``<file>#<step>/<step>/...``. The file is YAML, JSON or CSV (a CSV
is its list of rows, ``#`` lines dropped). Each step works on every current
value: a name takes that key of a mapping, an integer that element of a list
(from 0), and ``field=pattern`` keeps the elements of a list whose ``field``
(dotted for a nested key, ``.`` for the element itself) matches. A pattern is a
glob (``[/]`` is a ``/``), ``[<fact path>]`` (one of the texts another fact path
resolves to) or ``{<value path>}`` (the texts the generated value at that value
path holds, every one of which must be matched; the elements are kept in the
order of those texts). A filter that follows a filter works on the kept elements
as one list.

The values
----------

Each row of the AO and the AD is one value, formed by the first rule that holds:

1. The lattice hook states it.
2. Its owner is ``logic``: an empty ``double`` (0x0) stands at its place, so the
   field order holds, and the start-up sets it.
3. A typed fact: the fact path ends in ``value`` and names one row that has the
   columns ``matlab_class``, ``size`` and ``value``. The value is decoded as the
   row states it: a ``char``'s rows joined by a newline, padding kept; a handle's
   text; a numeric or logical array's IEEE-754 words in hex, column-major, joined
   by ``;``; a ``cell`` as the JSON list of its typed-record entries
   (:mod:`~osprey_facility.layers.mml.record`).
4. A value of the table class ``lattice element`` whose fact keeps elements of a
   deck (``<deck>#elements/<filter>/...``): the elements' places in the deck, from
   1, one row per row of the ``DeviceList`` it is derived from, each row the next
   equal share of the elements in deck order.
5. A fact selected by a value path (``{<value path>}``): the fact path is
   resolved once per text of the value it selects by, in its order; a blank text
   (a padding row) is a blank row. Where that value was formed device by device
   (rule 6) and the records the last filter keeps name their ``device``, each row
   keeps its own device's records (a channel that serves several devices).
6. A fact over device records of the value's family (the family is the second
   name of the value path), one row per device in the order of the family's rows
   in the mml layer's row table (``imported/mml/rows.json``,
   :mod:`~osprey_facility.layers.mml.rows`). The records are the devices
   themselves (their ``id`` or ``device`` is a device of the family), or records
   that serve devices: the field of the last filter lists the devices each one
   serves (a channel's ``attributes.fields.<family>.<field>``); then every device
   of the family in that model is a row, blank where no record serves it, and a
   device two records serve is missing. The steps after the last filter are taken
   of each record. A ``DeviceList`` of the devices' own key is their rows; any
   other value of that key names the devices, not a value of them. Where the
   table owns the family's ``DeviceList`` and it is formed device by device, its
   devices are the family's: the model may hold more devices of the family, and
   those are no rows; a device list that is not stated makes the value missing.
7. Any other fact: it must name one value.

A row's value is found by the steps after the selection: one value, or several
numbers (a row of them), or, for a ``lattice element``, the names of deck elements
(their places in the deck of the model the fact path starts in, its ``deck``). A
text is a ``char`` row, or a function handle where the fact path ends in a
conversion's ``function`` or ``inverse_function``; a number a ``double`` scalar; a
boolean a ``logical``; a list of texts a cell column of ``char``; a list of
numbers a ``double`` row, a list of equal-length lists of numbers a matrix; a
limit (``min_value``, ``max_value``) the ``double`` row of the two; a tolerance
(``absolute``) its number. A ``HW2PhysicsParams`` or ``Physics2HWParams`` field
reads a conversion record: a linear calibration (``curve``, ``inverse``) gives the
gain of its curve or of its inverse, and its offset is the Middle Layer's
``Offset``, not a parameter (a calibration that scales with the energy gives
none); a conversion (``hardware_unit``, ``physics_unit``) gives its function's
``parameter``, else its ``factor`` or the factor's inverse. A null is a blank row.

Rows combine into one value. A row whose fact is not found is missing (a blank
row is not). Where every row states the same value, the form's ``shape`` says
whether it is stated once or per row; without one, a text, a cell of texts or a
handle is stated once (a unit, a ``MemberOf`` list) unless the form pads it to
the rows, and a numeric value is missing. Rows stated per row are a char matrix
where the form pads them (blank rows padded) or states them ``per-device`` (texts
of one length), a cell column where the form states ``per-device-cell`` (a blank
row is ``''``), a numeric array of one row per row where they are numeric rows of
one size, and a cell column otherwise. A fact that finds nothing, or an empty
value, is the form's ``empty`` value where the form states one; a fact stated as
null is the blank char matrix the form pads it to. A value the form states a
``unit`` for is divided (or multiplied) by the power of ten between the two
units. Every other case is a missing fact: a fact found nowhere, a fact that names
a record and not a value, several values that nothing orders, a device of two
records or two devices on one row, a value stated once that the rows state apart,
and a value selected by its own value or by a value that is itself missing.

:func:`generate` stops on the missing facts (:class:`MissingFact`), naming each
value path, its fact path and why. With ``strict=False`` it leaves them out of
the structs and lists them in :attr:`Generated.missing`.

The structs
-----------

The AO and the AD are scalar structs. A struct's fields are those its rows give,
in the order of the form's ``fields`` for it, then in table order. A field the
form names and no row gives is not made.

The files
---------

:meth:`Generated.files` holds every output as bytes, and :func:`_write` writes
them into a folder:

* ``<part>.json``: the typed record of each part (``AO.json``, ``AD.json``, and
  the parts the hook adds). The start-up reads them with ``mml_record_read``.
* ``mml_generated_load.m``: the MATLAB function the start-up calls with the
  folder: it reads each part and installs it, the AO with ``setao``, the AD with
  ``setad``, and every other part as the global of its name.
* ``mml_generated_lattice.m``, only where the AD names the lattice-only loader
  (``AD.ATModel`` is :data:`LATTICE_LOADER`): the function that loader calls with
  the folder. It sets each lattice part as the global of its name and installs
  neither the AO nor the AD, so the Middle Layer's reload of the model (which
  evaluates ``AD.ATModel``) leaves every family's mode as it was.
* ``record.json``: the typed record of the generated part A, a scalar struct of
  the parts in order, so it compares with a recorded start-up value by value
  (:func:`~osprey_facility.layers.mml.record.compare`).
* ``owners.csv``: each value path of the generated parts with its owner and fact
  path from the table, and its status: ``generated``, ``logic`` or ``missing``
  (``owners-B.csv`` and ``owners-C.csv`` add ``held``: a value copied from a held
  typed record).

Every file is the same bytes for the same model: the records are canonical
(sorted keys), the rows keep the table's order, and no file holds a time or a
host path the generator added.
"""

from __future__ import annotations

import csv
import dataclasses
import fnmatch
import gzip
import hashlib
import io
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib.resources import files as _package_files
from pathlib import Path
from typing import Any

import yaml

from osprey_facility.errors import FacilityError
from osprey_facility.layers.mml import record
from osprey_facility.layers.mml.mapping import LAYER_DIR
from osprey_facility.layers.mml.record import (
    Cell,
    Char,
    Credential,
    Handle,
    Numeric,
    Struct,
    Value,
)
from osprey_facility.layers.mml.rows import ROWS_FILE

__all__ = [
    "ALL_PARTS",
    "PARTS",
    "GenerateError",
    "Generated",
    "GuardError",
    "LATTICE_LOADER",
    "Lattice",
    "LatticeHook",
    "Missing",
    "MissingFact",
    "Model",
    "Owner",
    "Records",
    "Row",
    "export",
    "generate",
    "generate_records",
    "install_files",
    "no_value_counts",
    "write_files",
]

#: The owner kinds of the ownership table.
_OWNERS = ("generic", "ml-only", "logic")

#: The item statuses of the ownership table, and the one that is marked.
_ITEM_STATUSES = ("measured", "design", "stand-in", "not-measured")
_STAND_IN = "stand-in"
#: The item status of an item the model holds no value for, and the table class of
#: a file that has no site; a row of either without a fact path generates nothing.
_NOT_MEASURED = "not-measured"
_FUNCTION_FILE = "function file"
#: The owner status of such a row.
_NO_VALUE = "no value"
#: Why a part B row of a file that is not written holds no value.
_FILE_NOT_WRITTEN = "file not written"

#: The parts this generator writes; the lattice hook adds its own.
PARTS = ("AO", "AD")

#: The MATLAB function that installs the generated parts, and its file.
_LOADER = "mml_generated_load"

#: The lattice-only loader: the lattice function an AD names (its ``ATModel``) to have
#: the Middle Layer's reload of the model install the generated lattice parts and
#: nothing else. A configuration whose AD names it ships it under ``install/``, and its
#: own lattice loader (:data:`_LATTICE_LOADER`) beside ``mml_generated_load.m``. Like
#: the start-up loader it reads the folder from ``MMLGEN_CONFIG`` when it is called, so a
#: session that reloads the model must still have that variable naming the configuration
#: it started from (otherwise the reload errors ``mmlgen:config`` or loads another one).
LATTICE_LOADER = "mmlgen_lattice"
#: The AD field that names the lattice function.
_LATTICE_FIELD = "ATModel"
#: The function the lattice-only loader calls with the folder: it installs the
#: lattice parts of that configuration, and neither the AO nor the AD.
_LATTICE_LOADER = "mml_generated_lattice"

_HEADER = "# Written by the part A generator of osprey-facility; do not edit."
_OWNER_COLUMNS = ("value_path", "owner", "fact_path", "status", "reason")
_FIELD_PATH = re.compile(r"^(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_SELECTOR = re.compile(r"\{(\.[^{}]*)\}")
_TYPED = ("matlab_class", "size", "value")
_PLACEHOLDER = Numeric("double", (0, 0), ())
_HANDLE = re.compile(r"^@[A-Za-z][A-Za-z0-9_]*$")
_SHAPES = ("once", "per-device", "per-device-cell")
#: A blank row of a cell column of texts: MATLAB's ``''``.
_EMPTY_TEXT = Char((0, 0), ())
#: The SI prefixes a unit fact may change.
_PREFIXES = {"": 0, "k": 3, "M": 6, "G": 9, "T": 12, "m": -3, "u": -6, "n": -9}
#: The parameter fields a conversion record gives, and whether as the inverse.
_PARAMS = {"HW2PhysicsParams": False, "Physics2HWParams": True}
#: The keys that name the device a record is.
_DEVICE_KEYS = ("id", "device")
#: The table class of a value that names lattice elements by their place.
_LATTICE_CLASS = "lattice element"
#: A fact path that ends in a conversion's function names a function handle.
_FUNCTION = re.compile(r"/(?:function|inverse_function)$")


class GenerateError(FacilityError):
    """The model or the ownership table cannot give part A."""


@dataclass(frozen=True)
class Missing:
    """A value the model states no value for."""

    value_path: str
    fact_path: str
    reason: str


class MissingFact(GenerateError):
    """Values the model states no value for; :attr:`missing` names each."""

    def __init__(self, missing: Sequence[Missing]) -> None:
        self.missing = tuple(missing)
        lines = [f"the model states no value for {len(self.missing)} value path(s):"]
        lines += [f"  {m.value_path}: {m.fact_path or '-'} ({m.reason})" for m in self.missing]
        super().__init__("\n".join(lines))


class GuardError(GenerateError):
    """Guarded values the model holds apart from their guard."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        lines = [f"{len(self.violations)} guarded value(s) disagree with the guard:"]
        super().__init__("\n".join(lines + [f"  {v}" for v in self.violations]))


@dataclass(frozen=True)
class Row:
    """One row of the ownership table."""

    value_path: str
    klass: str
    owner: str
    fact_path: str
    held: str = ""
    derived_from: str = ""
    reason: str = ""
    source: str = ""
    item_status: str = ""
    stand_in: str = ""

    @property
    def mark(self) -> str:
        """``STAND-IN: <stand_in>`` for a stand-in item; empty for any other."""
        return f"STAND-IN: {self.stand_in}" if self.item_status == _STAND_IN else ""

    @property
    def no_value(self) -> str:
        """Why the row holds no value (its item status ``not-measured``, or its class
        ``function file``, a file with no site), where it names no fact path; empty
        for any other row. Such a row generates nothing and is no error."""
        if self.fact_path:
            return ""
        if self.item_status == _NOT_MEASURED:
            return _NOT_MEASURED
        if self.klass == _FUNCTION_FILE:
            return _FUNCTION_FILE
        return ""

    @property
    def part(self) -> str:
        """The part the value belongs to: the first name of its value path."""
        return re.split(r"[.({]", self.value_path[1:], maxsplit=1)[0]


@dataclass(frozen=True)
class Owner:
    """A generated value path, its owner and fact path from the table, and its status."""

    value_path: str
    owner: str
    fact_path: str
    status: str
    reason: str = ""


@dataclass(frozen=True)
class Lattice:
    """What the lattice hook adds: whole parts, values of the AO and the AD, and
    the values of its parts the model does not state (reported as the generator's
    own missing values)."""

    parts: Mapping[str, Value] = field(default_factory=dict)
    values: Mapping[str, Value] = field(default_factory=dict)
    missing: tuple[Missing, ...] = ()


#: The lattice hook: given the model and every row of the table, the lattice parts
#: (``THERING`` and the like) and the AO and AD values that come from the lattice.
LatticeHook = Callable[["Model", tuple[Row, ...]], Lattice]


# ── The model ─────────────────────────────────────────────────────────────────


def _split_steps(text: str) -> list[str]:
    """The steps of a fact path's key part, split at ``/`` outside brackets."""
    steps: list[str] = []
    current: list[str] = []
    depth = 0
    for char in text:
        if char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        if char == "/" and depth == 0:
            steps.append("".join(current))
            current = []
        else:
            current.append(char)
    steps.append("".join(current))
    return steps


def _dotted(item: Any, name: str) -> Any:
    """The value at a dotted name; through a list, the value of each of its items.

    ``inputs.address`` on a wiring record is so the address of every input.
    """
    if name == ".":
        return item
    for position, key in enumerate(name.split(".")):
        if isinstance(item, list):
            rest = ".".join(name.split(".")[position:])
            found = [_dotted(entry, rest) for entry in item]
            return [value for value in found if value is not None] or None
        if not isinstance(item, dict) or key not in item:
            return None
        item = item[key]
    return item


def _strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return [str(value)]


def _read_csv(text: str) -> list[dict[str, str]]:
    """The rows of a CSV text whose leading ``#`` lines are comments.

    Only the leading lines are comments: a quoted value may hold a newline (a
    char matrix's rows), and its next line may start with ``#``.
    """
    lines = text.splitlines(keepends=True)
    start = 0
    while start < len(lines) and lines[start].startswith("#"):
        start += 1
    return list(csv.DictReader(io.StringIO("".join(lines[start:]), newline="")))


class Model:
    """The facility's files, read once each, and the fact paths resolved over them."""

    def __init__(self, facility: str | Path) -> None:
        self.facility = Path(facility)
        self._files: dict[str, Any] = {}
        self._indexes: dict[tuple[int, str], dict[str, list[int]]] = {}
        self._kept: list[list[Any]] = []
        self._rows: dict[str, dict[str, tuple[str, tuple[int, ...]]]] | None = None

    def load(self, file: str) -> Any:
        """The document of a facility file, or ``None`` when the file is not there."""
        if file not in self._files:
            path = self.facility / file
            document: Any = None
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                if path.suffix == ".csv":
                    document = _read_csv(text)
                elif path.suffix == ".json":
                    document = json.loads(text)
                else:
                    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
                    document = yaml.load(text, Loader=loader)
            self._files[file] = document
        return self._files[file]

    def resolve(
        self, fact_path: str, selected: Mapping[str, Sequence[str]] | None = None
    ) -> list[Any]:
        """The values ``fact_path`` names; empty when it is not found.

        Args:
            fact_path: ``<file>#<step>/...``.
            selected: The texts of each value path a ``{<value path>}`` pattern
                selects by.

        Raises:
            GenerateError: A ``{<value path>}`` pattern names a value path
                ``selected`` does not hold.
        """
        file, _, keys = fact_path.partition("#")
        document = self.load(file)
        if document is None:
            return []
        values = [document]
        after_filter = False
        for step in _split_steps(keys) if keys else []:
            is_filter = "=" in step
            values = self._step([values] if is_filter and after_filter else values, step, selected)
            after_filter = is_filter
            if not values:
                return []
        return values

    def _index(self, items: list[Any], name: str) -> dict[str, list[int]]:
        key = (id(items), name)
        if key not in self._indexes:
            index: dict[str, list[int]] = {}
            for position, item in enumerate(items):
                for text in _strings(_dotted(item, name)):
                    index.setdefault(text, []).append(position)
            self._indexes[key] = index
            self._kept.append(items)  # an id stays this list's while the index is kept
        return self._indexes[key]

    def _step(
        self, values: list[Any], step: str, selected: Mapping[str, Sequence[str]] | None
    ) -> list[Any]:
        if "=" not in step:
            out = []
            for value in values:
                if isinstance(value, dict) and step in value:
                    out.append(value[step])
                elif isinstance(value, list) and step.isdigit() and int(step) < len(value):
                    out.append(value[int(step)])
            return out
        name, _, pattern = step.partition("=")
        lists = [value for value in values if isinstance(value, list)]
        if pattern.startswith("{") and pattern.endswith("}"):
            path = pattern[1:-1]
            if selected is None or path not in selected:
                raise GenerateError(f"the fact path selects by {path}, which is not given")
            wanted = [text for text in selected[path] if text]
            kept: list[Any] = []
            for items in lists:
                index = self._index(items, name)
                if not wanted or any(text not in index for text in wanted):
                    continue
                seen: set[int] = set()
                for text in wanted:
                    for position in index[text]:
                        if position not in seen:
                            seen.add(position)
                            kept.append(items[position])
            return kept
        if pattern.startswith("[") and pattern.endswith("]"):
            wanted_set = {s for v in self.resolve(pattern[1:-1], selected) for s in _strings(v)}
            out = []
            for items in lists:
                index = self._index(items, name)
                hits = {p for text in wanted_set for p in index.get(text, ())}
                out.extend(items[p] for p in sorted(hits))
            return out
        return [
            item
            for items in lists
            for item in items
            if any(fnmatch.fnmatchcase(s, pattern) for s in _strings(_dotted(item, name)))
        ]

    def _family(self, family: str) -> dict[str, tuple[str, tuple[int, ...]]]:
        if self._rows is None:
            claims: dict[str, dict[str, set[tuple[str, tuple[int, ...]]]]] = {}
            document = self.load(f"{LAYER_DIR}/{ROWS_FILE}") or {}
            for row in document.get("rows", []):
                devices = claims.setdefault(str(row["family"]), {})
                place = tuple(int(part) for part in row["device_list"])
                devices.setdefault(str(row["device"]), set()).add((str(row["model"]), place))
            self._rows = {
                name: {d: next(iter(p)) for d, p in devices.items() if len(p) == 1}
                for name, devices in claims.items()
            }
        return self._rows.get(family, {})

    def family_rows(self, family: str) -> dict[str, tuple[int, ...]]:
        """Each device of a family, by id, with its row (its ``DeviceList`` row).

        A family of several models holds the rows of each; a device two rows of
        the family claim has none.
        """
        return {device: place for device, (_, place) in self._family(family).items()}

    def family_devices(self, family: str, model: str) -> list[str]:
        """The devices of a family in one model, in the order of their rows.

        Raises:
            _Unstated: Two devices of the family share a row.
        """
        placed = sorted(
            (place, device)
            for device, (owner, place) in self._family(family).items()
            if owner == model
        )
        for (place, device), (again, other) in zip(placed, placed[1:], strict=False):
            if place == again:
                raise _Unstated(f"devices {device} and {other} share the row {list(place)}")
        return [device for _, device in placed]


# ── The table, the form and the guard ─────────────────────────────────────────


def _read_table(path: str | Path) -> tuple[Row, ...]:
    """The rows of an ownership table.

    Raises:
        GenerateError: A row names another owner kind or item status, a stand-in
            states no text or another item states one, or a value path repeats.
    """
    rows: list[Row] = []
    seen: set[str] = set()
    for entry in _read_csv(Path(path).read_text(encoding="utf-8")):
        row = Row(
            value_path=entry.get("value_path") or "",
            klass=entry.get("class") or "",
            owner=entry.get("owner") or "",
            fact_path=entry.get("fact_path") or "",
            held=entry.get("held") or "",
            derived_from=entry.get("derived_from") or "",
            reason=entry.get("reason") or "",
            source=entry.get("source") or "",
            item_status=entry.get("item_status") or "",
            stand_in=entry.get("stand_in") or "",
        )
        if row.item_status and row.item_status not in _ITEM_STATUSES:
            raise GenerateError(
                f"{row.value_path}: item status {row.item_status!r} is none of "
                f"{', '.join(_ITEM_STATUSES)}"
            )
        if row.item_status == _STAND_IN and not row.stand_in.strip():
            raise GenerateError(f"{row.value_path}: a stand-in states what it stands for")
        if row.stand_in and row.item_status != _STAND_IN:
            raise GenerateError(f"{row.value_path}: only a stand-in has a stand_in text")
        if row.owner not in _OWNERS:
            raise GenerateError(
                f"{row.value_path}: owner {row.owner!r} is none of {', '.join(_OWNERS)}"
            )
        if row.value_path in seen:
            raise GenerateError(f"{row.value_path} is twice in the ownership table")
        seen.add(row.value_path)
        rows.append(row)
    return tuple(rows)


@dataclass(frozen=True)
class _Form:
    fields: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    padding: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    empty: Mapping[str, Value] = field(default_factory=dict)
    shape: Mapping[str, str] = field(default_factory=dict)
    unit: Mapping[str, tuple[str, str]] = field(default_factory=dict)


def _size(text: str) -> tuple[int, ...]:
    """A size ``<rows>x<columns>[x...]``.

    Raises:
        ValueError: The text is no size.
    """
    parts = text.strip().split("x")
    if len(parts) < 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"{text!r} is no size <rows>x<columns>")
    return tuple(int(n) for n in parts)


def _empty(cls: str, size: tuple[int, ...]) -> Value:
    if cls == "char":
        return Char(size, ("",) * (size[0] if size[1:] and size[0] and not size[1] else 0))
    if cls == "cell":
        return Cell(size, ())
    if cls == "struct":
        return Struct(size, (), ())
    return Numeric(cls, size, ())


def _unit(text: str) -> tuple[str, str]:
    """A unit fact ``<unit> from <unit>``: the unit shown, and the model's.

    Raises:
        ValueError: The text is not of that form, or the two units differ in
            more than an SI prefix.
    """
    shown, sep, model = text.partition(" from ")
    shown, model = shown.strip(), model.strip()
    if not sep or not shown or not model:
        raise ValueError(f"{text!r} is not '<unit> from <unit>'")
    _scale(model, shown)
    return shown, model


def _scale(model: str, shown: str) -> int:
    """The power of ten a value in ``model`` is divided by to be in ``shown``."""
    for prefix, power in sorted(_PREFIXES.items(), key=lambda p: -len(p[0])):
        if shown.startswith(prefix) and shown[len(prefix) :]:
            base = shown[len(prefix) :]
            for other, low in sorted(_PREFIXES.items(), key=lambda p: -len(p[0])):
                if model == other + base:
                    return power - low
    raise ValueError(f"{model} and {shown} differ in more than an SI prefix")


def _read_form(path: Path | None) -> _Form:
    fields: dict[str, tuple[str, ...]] = {}
    padding: dict[str, tuple[int, int]] = {}
    empty: dict[str, Value] = {}
    shape: dict[str, str] = {}
    unit: dict[str, tuple[str, str]] = {}
    if path is None:
        return _Form()
    for entry in _read_csv(path.read_text(encoding="utf-8")):
        where, fact, value = (
            entry.get("path") or "",
            entry.get("fact") or "",
            entry.get("value") or "",
        )
        try:
            if fact == "fields":
                fields[where] = tuple(n for n in value.split(";") if n)
            elif fact == "padding":
                size = _size(value)
                if len(size) != 2:
                    raise ValueError(f"{value!r} is no size <rows>x<columns>")
                padding[where] = (size[0], size[1])
            elif fact == "empty":
                cls, _, size_text = value.partition(" ")
                empty[where] = _empty(cls, _size(size_text))
            elif fact == "shape":
                if value not in _SHAPES:
                    raise ValueError(f"{value!r} is none of {', '.join(_SHAPES)}")
                shape[where] = value
            elif fact == "unit":
                unit[where] = _unit(value)
        except (ValueError, record.RecordError) as exc:
            raise GenerateError(f"form {where} {fact}: {exc}") from exc
    return _Form(fields, padding, empty, shape, unit)


def _read_guard(path: Path) -> dict[tuple[str, str], tuple[float, float]]:
    words: dict[tuple[str, str], tuple[float, float]] = {}
    for entry in _read_csv(path.read_text(encoding="utf-8")):
        key = (entry.get("value_path") or "", entry.get("address") or "")
        try:
            words[key] = (float(entry["min_value"]), float(entry["max_value"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise GenerateError(
                f"guard {key[0]} {key[1]}: min_value and max_value must be numbers ({exc})"
            ) from exc
    return words


# ── Forming a value ───────────────────────────────────────────────────────────


class _Unstated(Exception):
    """A value the model does not state; the message says why."""


def _extent(value: Value) -> tuple[int, ...]:
    """A value's size.

    Raises:
        _Unstated: The value is the marker of a masked credential, which
            stands for a value the record does not hold and so has no size.
    """
    if isinstance(value, Credential):
        raise _Unstated("the value is a masked credential, which has no size")
    return value.size


class _Blank:
    """A row with no value: a blank text it selects by, or a fact stated as null."""

    def __repr__(self) -> str:
        return "BLANK"


_BLANK = _Blank()

#: One row of a value formed row by row: a value, a blank row, or not found.
_Entry = Value | _Blank | None


def _typed(entry: Mapping[str, str]) -> Value:
    try:
        cls, size = entry["matlab_class"], list(_size(entry["size"]))
    except ValueError as exc:
        raise _Unstated(f"the typed fact does not decode: {exc}") from exc
    text = entry["value"]
    if cls == "char":
        rows = text.split("\n") if size[0] else []
        if not rows and len(size) == 2 and size[0] == 1:
            rows = [""]
        body: dict[str, Any] = {"class": cls, "size": size, "rows": rows}
    elif cls == "function_handle":
        body = {"class": cls, "size": size, "handle": text}
    elif cls == "cell":
        body = {"class": cls, "size": size, "data": json.loads(text) if text else []}
    else:
        body = {"class": cls, "size": size, "data": [w for w in text.split(";") if w]}
    try:
        return record.loads(json.dumps({"record": record.FORMAT, "value": body}))
    except record.RecordError as exc:
        raise _Unstated(f"the typed fact does not decode: {exc.message}") from exc
    except ValueError as exc:  # a cell whose JSON is malformed
        raise _Unstated(f"the typed fact does not decode: {exc}") from exc


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


#: The texts that stand for a non-finite number in a fact's list of numbers (JSON
#: holds no infinite number; MATLAB's JSON export writes these).
_NON_FINITE = {"Inf": math.inf, "-Inf": -math.inf}


def _in_numbers(value: Any) -> bool:
    """Whether *value* is an entry of a list of numbers: a number or a non-finite text."""
    return _number(value) or (isinstance(value, str) and value in _NON_FINITE)


def _float(value: Any) -> float:
    return _NON_FINITE[value] if isinstance(value, str) else float(value)


def _conversion(value: Mapping[str, Any], leaf: str) -> Value | None:
    """The parameters of a conversion record for a ``*Params`` field, or ``None``.

    A calibration (``curve``, ``inverse``) gives the gain of its linear curve
    (``HW2PhysicsParams``) or of its linear inverse (``Physics2HWParams``); its
    offset is the Middle Layer's ``Offset``, not a parameter. A conversion
    (``hardware_unit``, ``physics_unit``) gives its function's ``parameter``
    where it states one, else its ``factor`` (``HW2PhysicsParams``) and the
    factor's inverse (``Physics2HWParams``).
    """
    if leaf not in _PARAMS:
        return None
    inverse = _PARAMS[leaf]
    if {"curve", "inverse"} <= set(value):
        if value.get("energy_scaling", "none") != "none":
            raise _Unstated("the calibration scales with the energy, so no gain is its parameter")
        part = value["inverse" if inverse else "curve"]
        linear = part.get("linear") if isinstance(part, dict) else None
        if not isinstance(linear, dict) or not _number(linear.get("gain")):
            raise _Unstated("the calibration is not linear, so no gain is its parameter")
        return record.numeric(float(linear["gain"]))
    if {"hardware_unit", "physics_unit"} & set(value):
        if "parameter" in value:
            return _decode(value["parameter"], "")  # type: ignore[return-value]
        if not _number(value.get("factor")):
            raise _Unstated("the conversion states no factor")
        factor = float(value["factor"])
        if inverse and factor == 0:
            raise _Unstated("the conversion's factor is 0, which has no inverse")
        return record.numeric(1.0 / factor if inverse else factor)
    return None


def _decode(value: Any, leaf: str) -> Value | _Blank:
    """The MATLAB value of one fact value; :data:`_BLANK` for a fact stated as null.

    ``leaf`` is the last field name of the value path: the ``*Params`` fields
    read a conversion record (:func:`_conversion`).
    """
    if value is None:
        return _BLANK
    if isinstance(value, bool):
        return Numeric("logical", (1, 1), (int(value),))
    if _number(value):
        return record.numeric(float(value))
    if isinstance(value, str):
        return Handle(value) if _HANDLE.match(value) else record.char(value)
    if isinstance(value, list):
        if all(isinstance(v, str) for v in value):
            return Cell((len(value), 1), tuple(record.char(v) for v in value))
        # A text ``Inf`` or ``-Inf`` among numbers is the number it stands for.
        if all(_in_numbers(v) for v in value):
            return record.numeric([_float(v) for v in value])
        if all(isinstance(v, list) and v and all(_in_numbers(n) for n in v) for v in value) and (
            len({len(v) for v in value}) == 1
        ):
            return record.numeric([[_float(n) for n in v] for v in value])
        raise _Unstated("the fact names a list that is no text, number or matrix list")
    if isinstance(value, dict):
        if {"min_value", "max_value"} <= set(value):
            return record.numeric([float(value["min_value"]), float(value["max_value"])])
        if set(value) == {"absolute"} and _number(value["absolute"]):
            return record.numeric(float(value["absolute"]))
        params = _conversion(value, leaf)
        if params is not None:
            return params
        raise _Unstated("the fact names a record, not a value")
    raise _Unstated(f"the fact names {type(value).__name__}, not a value")


def _texts(value: Value) -> tuple[str, ...]:
    """The texts a value selects by: a char matrix's rows, a cell's texts."""
    if isinstance(value, Char):
        return tuple(row.rstrip() for row in value.rows)
    if isinstance(value, Cell):
        return tuple(t for v in value.data for t in _texts(v))
    raise _Unstated("it selects by a value that holds no text")


def _column(values: Sequence[Value], padding: tuple[int, int] | None) -> Value:
    """One value per row: a char matrix where the form pads one, a numeric array, a cell."""
    first = values[0]
    if padding is not None and all(isinstance(v, Char) and v.size[0] <= 1 for v in values):
        texts = [v.text for v in values]  # type: ignore[union-attr]
        width = max(len(t) for t in texts)
        if padding[0] != len(texts) or padding[1] < width:
            raise _Unstated(
                f"the form pads to {padding[0]}x{padding[1]}, the model states "
                f"{len(texts)} texts of up to {width}"
            )
        return Char(padding, tuple(t.ljust(padding[1]) for t in texts))
    if isinstance(first, Numeric) and all(
        isinstance(v, Numeric) and v.cls == first.cls and v.size == first.size for v in values
    ):
        if len(first.size) != 2 or first.size[0] != 1:
            return Cell((len(values), 1), tuple(values))
        rows = [list(v.to_numpy().ravel()) for v in values]  # type: ignore[union-attr]
        if not first.size[1]:
            return Numeric(first.cls, (len(rows), 0), ())
        return record.numeric(rows, first.cls)
    return Cell((len(values), 1), tuple(values))


class _Former:
    """Forms the values of one generation, each once, in dependency order."""

    def __init__(
        self,
        model: Model,
        rows: Mapping[str, Row],
        form: _Form,
        lattice: Lattice,
    ) -> None:
        self.model = model
        self.rows = rows
        self.form = form
        self.lattice = lattice
        self.values: dict[str, Value] = {}
        self.unstated: dict[str, str] = {}
        #: The device of each row of a value formed device by device.
        self.devices: dict[str, tuple[str, ...]] = {}
        self._busy: set[str] = set()

    def value(self, path: str) -> Value:
        if path in self.values:
            return self.values[path]
        if path in self.unstated:
            raise _Unstated(self.unstated[path])
        if path in self._busy:
            raise _Unstated(f"it selects by {path}, which selects by it")
        self._busy.add(path)
        try:
            value = self._form(self.rows[path])
        except _Unstated as exc:
            self.unstated[path] = str(exc)
            raise
        finally:
            self._busy.discard(path)
        self.values[path] = value
        return value

    def _form(self, row: Row) -> Value:
        if row.value_path in self.lattice.values:
            return self.lattice.values[row.value_path]
        if row.owner == "logic":
            return _PLACEHOLDER
        if not row.fact_path:
            raise _Unstated("the table names no fact path")
        value = self._in_unit(row, self._fact(row))
        if 0 in _extent(value) and row.value_path in self.form.empty:
            return self.form.empty[row.value_path]  # an empty value, in the form's class and size
        return self._shaped(row, value)

    def _shaped(self, row: Row, value: Value) -> Value:
        """The value held to the form's ``shape``, however it was formed.

        ``per-device`` takes a value of one row per row of the family's
        ``DeviceList``; a numeric row of one number per device is turned into that
        column. ``once`` takes a cell (a list stated once, as ``MemberOf``) or a
        value of one row that is no row of one number per device. ``per-device-cell`` takes a cell column of one cell per device.
        Any other value is missing: the model states it in another form.
        """
        shape = self.form.shape.get(row.value_path)
        if shape is None or 0 in _extent(value):
            return value
        parts = row.value_path.split(".")
        device_list = ".".join(parts[:3]) + ".DeviceList"
        if len(parts) < 4 or parts[1] != "AO" or row.value_path == device_list:
            return value
        if device_list not in self.rows:
            raise _Unstated(f"the form states it {shape}, and the table owns no {device_list}")
        try:
            devices = _extent(self.value(device_list))[0]
        except _Unstated as exc:
            raise _Unstated(
                f"its family's device list {device_list} is not stated ({exc})"
            ) from exc
        size = _extent(value)
        row_of_devices = (
            isinstance(value, Numeric) and len(size) == 2 and size[0] == 1 and size[1] == devices
        )
        if shape == "per-device":
            if size[0] == devices:
                return value
            if row_of_devices and devices > 1:
                column = value.to_numpy().reshape(devices, 1)  # type: ignore[union-attr]
                return record.numeric(column, value.cls)  # type: ignore[union-attr]
        elif shape == "once":
            if isinstance(value, Cell) or (size[0] == 1 and not (row_of_devices and devices > 1)):
                return value
        elif isinstance(value, Cell) and size == (devices, 1):
            return value
        raise _Unstated(
            f"the form states it {shape} over {devices} devices, the model states it "
            f"{'x'.join(map(str, size))}"
        )

    def _fact(self, row: Row) -> Value:
        typed = self._typed(row.fact_path)
        if typed is not None:
            return typed
        if row.klass == _LATTICE_CLASS and not _SELECTOR.search(row.fact_path):
            places = self._deck_places(row)
            if places is not None:
                return places
        selectors = list(dict.fromkeys(_SELECTOR.findall(row.fact_path)))
        if selectors:
            return self._selected(row, selectors)
        ordered = self._devices(row)
        if ordered is not None:
            return ordered
        found = self.model.resolve(row.fact_path)
        if not found:
            return self._nothing(row, null=False)
        if len(found) > 1:
            raise _Unstated(f"the fact names {len(found)} values, and nothing orders them")
        decoded = self._entry(row, found, "")
        return self._nothing(row, null=True) if isinstance(decoded, _Blank) else decoded  # type: ignore[return-value]

    def _in_unit(self, row: Row, value: Value) -> Value:
        """The value in the unit the form shows it in, where the form states one."""
        if row.value_path not in self.form.unit:
            return value
        shown, unit = self.form.unit[row.value_path]
        if not isinstance(value, Numeric) or value.cls != "double" or value.imag is not None:
            raise _Unstated(f"the form shows it in {shown}, and it is no real double")
        power = _scale(unit, shown)
        array = value.to_numpy()
        array = array / 10.0**power if power >= 0 else array * 10.0 ** (-power)
        return Numeric("double", value.size, record.numeric(array).real)

    def _nothing(self, row: Row, *, null: bool) -> Value:
        """The value of a fact that finds nothing, or that the model states as null."""
        if row.value_path in self.form.empty:
            return self.form.empty[row.value_path]
        padding = self.form.padding.get(row.value_path)
        if null and padding is not None:
            return Char(padding, (" " * padding[1],) * padding[0])
        if null:
            raise _Unstated("the model states it as null, and the form states no empty value")
        raise _Unstated("the fact path is not found in the model")

    def _typed(self, fact_path: str) -> Value | None:
        file, _, keys = fact_path.partition("#")
        steps = _split_steps(keys) if keys else []
        if not steps or steps[-1] != "value" or _SELECTOR.search(fact_path):
            return None
        head = f"{file}#{'/'.join(steps[:-1])}" if steps[:-1] else file
        found = self.model.resolve(head)
        if not found or not all(isinstance(f, dict) and set(_TYPED) <= set(f) for f in found):
            return None
        if len(found) > 1:
            raise _Unstated(f"the fact names {len(found)} typed rows")
        return _typed(found[0])

    # ── Values row by row ──

    def _combine(self, row: Row, labels: Sequence[str], entries: Sequence[_Entry]) -> Value:
        """The value of a fact found once per row (a text it selects by, a device).

        A row whose fact is not found is missing. Where every row states the same
        value, the form's ``shape`` says whether it is stated once or once per
        row; without one, a text or a cell of texts is stated once (a unit, a
        ``MemberOf`` list) unless the form pads it to the rows, and a numeric
        value is missing. Blank rows are allowed where the value is stated once,
        and in a char matrix the form pads (a blank text).
        """
        absent = [label for label, entry in zip(labels, entries, strict=True) if entry is None]
        stated: list[Value] = [e for e in entries if e is not None and not isinstance(e, _Blank)]
        if not stated:
            return self._nothing(row, null=not absent)
        if absent:
            more = f" and {len(absent) - 1} more" if len(absent) > 1 else ""
            raise _Unstated(f"the fact is not found for {absent[0]!r}{more}")
        shape = self.form.shape.get(row.value_path)
        padding = self.form.padding.get(row.value_path)
        same = all(v == stated[0] for v in stated[1:])
        if shape == "once":
            if not same:
                raise _Unstated(
                    f"the form states it once, the model states {len(stated)} different values"
                )
            return stated[0]
        if shape == "per-device-cell":
            return Cell(
                (len(entries), 1),
                tuple(_EMPTY_TEXT if isinstance(e, _Blank) else e for e in entries),  # type: ignore[misc]
            )
        if shape is None and same:
            if len(entries) == 1:
                return stated[0]
            textual = isinstance(stated[0], (Char, Cell, Handle))
            if textual and (padding is None or padding[0] != len(entries)):
                return stated[0]
            if not textual:
                raise _Unstated(
                    f"the model states one value for all {len(entries)} rows, and the form "
                    "does not state whether it is stated once or per device (shape)"
                )
        texts = all(isinstance(v, Char) and v.size[0] == 1 for v in stated)
        if len(stated) < len(entries):
            if not texts or (padding is None and shape != "per-device"):
                raise _Unstated("a blank row where the value is stated per row")
            entries = [record.char("") if isinstance(e, _Blank) else e for e in entries]
        if shape == "per-device" and padding is None and texts:
            rows = [e.text for e in entries]  # type: ignore[union-attr]
            if len({len(r) for r in rows}) > 1:
                raise _Unstated("the texts differ in length, and the form pads them to no width")
            return Char((len(rows), len(rows[0])), tuple(rows))
        return _column(entries, padding)  # type: ignore[arg-type]

    def _entry(self, row: Row, found: list[Any], label: str) -> _Entry:
        """One row's value from what its fact path found for it."""
        if not found:
            return None
        if row.klass == _LATTICE_CLASS and all(isinstance(f, str) for f in found):
            return self._name_places(row, found)
        if len(found) > 1:
            if all(_number(f) for f in found):
                return record.numeric([float(f) for f in found])
            raise _Unstated(f"the fact names {len(found)} values for {label!r}")
        if _FUNCTION.search(row.fact_path) and isinstance(found[0], str):
            name = found[0]
            return Handle(name if name.startswith("@") else f"@{name}")
        return _decode(found[0], _leaf(row))

    def _selected(self, row: Row, selectors: list[str]) -> Value:
        if len(selectors) > 1:
            raise _Unstated(f"the fact selects by {len(selectors)} value paths")
        path = selectors[0]
        if path == row.value_path:
            raise _Unstated("the fact selects by its own value")
        if path not in self.rows:
            raise _Unstated(f"it selects by {path}, which the table does not own")
        try:
            texts = _texts(self.value(path))
        except _Unstated as exc:
            raise _Unstated(
                f"it selects by {path}, which the model does not state ({exc})"
            ) from exc
        devices = self.devices.get(path, ())
        if len(devices) != len(texts):
            devices = ("",) * len(texts)
        entries: list[_Entry] = []
        for text, device in zip(texts, devices, strict=True):
            if not text:
                entries.append(_BLANK)
                continue
            found = self._resolve(row.fact_path, {path: (text,)}, device)
            entries.append(self._entry(row, found, text))
        return self._combine(row, texts, entries)

    def _resolve(
        self, fact_path: str, selected: Mapping[str, Sequence[str]], device: str
    ) -> list[Any]:
        """What a fact path finds for one row; records that name a device keep the row's.

        Where the records the last filter keeps name the device they belong to
        (``device``), and the row is a device's, only that device's records are
        kept: a channel that serves several devices names each one's elements.
        """
        if not device:
            return self.model.resolve(fact_path, selected)
        file, _, keys = fact_path.partition("#")
        steps = _split_steps(keys) if keys else []
        filters = [k for k, step in enumerate(steps) if "=" in step]
        if not filters:
            return self.model.resolve(fact_path, selected)
        head = f"{file}#{'/'.join(steps[: filters[-1] + 1])}"
        kept = self.model.resolve(head, selected)
        if kept and all(isinstance(k, dict) and "device" in k for k in kept):
            kept = [k for k in kept if str(k["device"]) == device]
        for step in steps[filters[-1] + 1 :]:
            kept = self.model._step(kept, step, None)
        return kept

    def _devices(self, row: Row) -> Value | None:
        """A fact over records of the value's family's devices, in the family's rows.

        The records are the devices themselves (their ``id`` or ``device`` is a
        device of the family), or records that serve devices: the field of the
        last filter lists the devices each serves. Then each device of the
        family in that model is one row, blank where no record serves it.
        """
        file, _, keys = row.fact_path.partition("#")
        steps = _split_steps(keys) if keys else []
        names = row.value_path[1:].split(".")
        filters = [k for k, step in enumerate(steps) if "=" in step]
        if not filters or filters[-1] == len(steps) - 1 or len(names) < 3:
            return None
        head = f"{file}#{'/'.join(steps[: filters[-1] + 1])}"
        tail = steps[filters[-1] + 1 :]
        records = self.model.resolve(head)
        if not records or not all(isinstance(r, dict) for r in records):
            return None
        family = names[1]
        members = self._members(row, family)
        rows = self.model.family_rows(family)
        if members is not None:
            keep = set(members)
            records = [r for r in records if not _outside(r, rows, keep)]
            rows = {d: place for d, place in rows.items() if d in keep}
        own = self._own_devices(records, rows, family)
        if own is not None:
            key, placed = own
            if tail == [key]:
                if names[-1] == "DeviceList":
                    return record.numeric([[float(n) for n in rows[d]] for d, _ in placed])
                raise _Unstated("the fact names the devices, not a value of them")
        else:
            name = steps[filters[-1]].partition("=")[0]
            served = self._served_devices(records, family, name, members)
            if served is None:
                return None
            placed = served
        entries: list[_Entry] = []
        for device, item in placed:
            if isinstance(item, _Blank):
                entries.append(_BLANK)
                continue
            found = [item]
            for step in tail:
                found = self.model._step(found, step, None)
            if len(found) > 1:
                raise _Unstated(f"the fact names {len(found)} values for device {device}")
            entries.append(self._entry(row, found, device))
        value = self._combine(row, [d for d, _ in placed], entries)
        if _extent(value)[0] == len(placed):
            self.devices[row.value_path] = tuple(d for d, _ in placed)
        return value

    def _own_devices(
        self, records: list[Any], rows: Mapping[str, tuple[int, ...]], family: str
    ) -> tuple[str, list[tuple[str, Any]]] | None:
        """The records, when they are devices of the family, in its rows, and their key."""
        for key in _DEVICE_KEYS:
            ids = [str(r[key]) if key in r else None for r in records]
            if not any(i in rows for i in ids):
                continue
            for i in ids:
                if i not in rows:
                    raise _Unstated(f"device {i} has no row of family {family}")
            for i in set(ids):
                if ids.count(i) > 1:
                    raise _Unstated(f"device {i} has {ids.count(i)} records")
            places = [rows[i] for i in ids]  # type: ignore[index]
            for place in set(places):
                if places.count(place) > 1:
                    raise _Unstated(f"{places.count(place)} devices share the row {list(place)}")
            order = sorted(range(len(records)), key=lambda k: (places[k], ids[k]))
            return key, [(ids[k], records[k]) for k in order]  # type: ignore[misc]
        return None

    def _members(self, row: Row, family: str) -> tuple[str, ...] | None:
        """The devices of the family's ``DeviceList``, in its rows, where the table owns
        one that was formed device by device; ``None`` otherwise.

        The model may hold more devices of a family than its device list names; a
        value formed device by device then has a row for each device of the list.
        """
        path = f".{row.value_path[1:].split('.')[0]}.{family}.DeviceList"
        if path == row.value_path or path not in self.rows:
            return None
        try:
            self.value(path)
        except _Unstated as exc:
            raise _Unstated(f"its family's device list {path} is not stated ({exc})") from exc
        return self.devices.get(path)

    def _served_devices(
        self,
        records: list[Any],
        family: str,
        name: str,
        members: Sequence[str] | None = None,
    ) -> list[tuple[str, Any]] | None:
        """Each device of the family, with the one record that serves it, in its rows.

        With *members* (the devices of the family's device list), only those are rows,
        and what a record serves outside them is not the family's here.
        """
        family_rows = self.model._family(family)
        serves: dict[str, list[Any]] = {}
        for item in records:
            for device in _strings(_dotted(item, name)):
                if members is None or device in members or device not in family_rows:
                    serves.setdefault(device, []).append(item)
        if not serves or not any(d in family_rows for d in serves):
            return None
        strange = sorted(d for d in serves if d not in family_rows)
        if strange:
            raise _Unstated(f"device {strange[0]} has no row of family {family}")
        for device, items in serves.items():
            if len(items) > 1:
                raise _Unstated(f"device {device} is served by {len(items)} records")
        models = sorted({family_rows[d][0] for d in serves})
        if len(models) > 1:
            raise _Unstated(f"the records serve devices of {len(models)} models")
        devices = self.model.family_devices(family, models[0])
        if members is not None:
            listed = set(devices)
            devices = [d for d in members if d in listed]
        return [(d, serves[d][0] if d in serves else _BLANK) for d in devices]

    # ── Lattice elements ──

    def _name_places(self, row: Row, names: Sequence[str]) -> Value:
        """The places in the deck, from 1, of the elements a fact names."""
        deck = self._deck_of(row)
        places = []
        for name in names:
            hits = deck.get(name, [])
            if len(hits) != 1:
                raise _Unstated(f"the deck holds {len(hits)} elements named {name!r}")
            places.append(float(hits[0]))
        return record.numeric(places)

    def _deck_of(self, row: Row) -> dict[str, list[int]]:
        """The places of each element name of the deck the fact path's model names."""
        file, _, keys = row.fact_path.partition("#")
        steps = _split_steps(keys) if keys else []
        for count in range(1, len(steps) + 1):
            if _SELECTOR.search("/".join(steps[:count])):
                break
            found = self.model.resolve(f"{file}#{'/'.join([*steps[:count], 'deck'])}")
            if len(found) == 1 and isinstance(found[0], str):
                elements = self._elements(found[0])
                if elements is None:
                    break
                places: dict[str, list[int]] = {}
                for place, element in enumerate(elements, start=1):
                    places.setdefault(str(element.get("FamName", "")), []).append(place)
                return places
        raise _Unstated("the fact names lattice elements, and no deck of the model holds them")

    def _elements(self, file: str) -> list[dict[str, Any]] | None:
        document = self.model.load(file)
        if not isinstance(document, dict):
            return None
        elements = document.get("elements")
        return elements if isinstance(elements, list) else None

    def _deck_places(self, row: Row) -> Value | None:
        """The places, from 1, of the deck elements a fact keeps, one row per device.

        The fact keeps elements of a deck (``<deck>#elements/<filter>/...``); the
        rows are those of the ``DeviceList`` the value is derived from, each the
        next equal share of the elements in deck order.
        """
        file, _, keys = row.fact_path.partition("#")
        steps = _split_steps(keys) if keys else []
        elements = self._elements(file)
        filters = [k for k, step in enumerate(steps) if "=" in step]
        if elements is None or not steps or steps[0] != "elements" or not filters:
            return None
        kept = self.model.resolve(f"{file}#{'/'.join(steps[: filters[-1] + 1])}")
        if not kept:
            return self._nothing(row, null=False)
        where = {id(element): place for place, element in enumerate(elements, start=1)}
        places = [float(where[id(element)]) for element in kept if id(element) in where]
        if len(places) != len(kept):
            raise _Unstated("the fact keeps records that are no elements of the deck")
        lists = [p for p in row.derived_from.split(";") if p.endswith(".DeviceList")]
        count = len(places)
        if lists:
            if len(lists) > 1:
                raise _Unstated(f"it is derived from {len(lists)} device lists")
            if lists[0] not in self.rows:
                raise _Unstated(f"it is derived from {lists[0]}, which the table does not own")
            try:
                device_list = self.value(lists[0])
            except _Unstated as exc:
                raise _Unstated(f"its device list {lists[0]} is not stated ({exc})") from exc
            count = _extent(device_list)[0]
        if not count or len(places) % count:
            raise _Unstated(f"{len(places)} elements do not share out over {count} devices")
        width = len(places) // count
        return record.numeric([places[k * width : (k + 1) * width] for k in range(count)])


def _outside(item: Any, rows: Mapping[str, tuple[int, ...]], keep: set[str]) -> bool:
    """Whether a record is of a device of the family that its device list leaves out."""
    for key in _DEVICE_KEYS:
        if key in item:
            device = str(item[key])
            return device in rows and device not in keep
    return False


def _leaf(row: Row) -> str:
    return row.value_path.rsplit(".", 1)[-1]


def _check_guard(
    model: Model, rows: Mapping[str, Row], words: Mapping[tuple[str, str], tuple[float, float]]
) -> None:
    violations: list[str] = []
    for (path, address), band in sorted(words.items()):
        row = rows.get(path)
        if row is None or not row.fact_path:
            violations.append(f"{path} {address}: the table owns no fact for it")
            continue
        selectors = list(dict.fromkeys(_SELECTOR.findall(row.fact_path)))
        if len(selectors) != 1:
            violations.append(f"{path} {address}: its fact does not select by an address")
            continue
        found = model.resolve(row.fact_path, {selectors[0]: (address,)})
        held: tuple[float, float] | None = None
        if len(found) == 1:
            item = found[0]
            if isinstance(item, dict) and {"min_value", "max_value"} <= set(item):
                held = (float(item["min_value"]), float(item["max_value"]))
            elif isinstance(item, list) and len(item) == 2:
                held = (float(item[0]), float(item[1]))
        if held is None:
            violations.append(f"{path} {address}: the model holds no band for {address}")
        elif held != band:
            violations.append(
                f"{path} {address}: the model holds {list(held)}, the guard {list(band)}"
            )
    if violations:
        raise GuardError(violations)


# ── The structs ───────────────────────────────────────────────────────────────


def _struct(path: str, tree: Mapping[str, Any], form: _Form) -> Struct:
    order = [name for name in form.fields.get(path, ()) if name in tree]
    order += [name for name in tree if name not in order]
    return record.scalar_struct(
        (
            name,
            _struct(f"{path}.{name}", tree[name], form)
            if isinstance(tree[name], dict)
            else tree[name],
        )
        for name in order
    )


def _tree(values: Iterable[tuple[str, Value]]) -> dict[str, Any]:
    tree: dict[str, Any] = {}
    for path, value in values:
        names = path[1:].split(".")
        node = tree
        for name in names[:-1]:
            node = node.setdefault(name, {})
            if not isinstance(node, dict):
                raise GenerateError(f"{path}: a value stands where its struct would be")
        if names[-1] in node:
            raise GenerateError(f"{path}: a struct stands where its value would be")
        node[names[-1]] = value
    return tree


# ── The result ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Generated:
    """The generated part A: its parts, each value's owner, and what was missing."""

    parts: Mapping[str, Value]
    owners: tuple[Owner, ...]
    missing: tuple[Missing, ...] = ()
    #: The parts the lattice hook added, in order: the parts the lattice-only loader
    #: installs (:data:`LATTICE_LOADER`).
    lattice_parts: tuple[str, ...] = ()

    def record(self) -> bytes:
        """The typed record of the parts, a scalar struct of them in order."""
        return record.dumps(record.scalar_struct(self.parts.items()))

    @property
    def lattice_loader(self) -> bool:
        """Whether the AD names the lattice-only loader (:data:`LATTICE_LOADER`) as its
        lattice function, so the configuration ships it."""
        ad = self.parts.get("AD")
        if not isinstance(ad, Struct) or _LATTICE_FIELD not in ad.fields:
            return False
        named = ad[_LATTICE_FIELD]
        return isinstance(named, Char) and named.text == LATTICE_LOADER

    def files(self) -> dict[str, bytes]:
        """Every output file by name, as bytes. Where the AD names the lattice-only
        loader, its lattice loader ``mml_generated_lattice.m`` is one of them."""
        files = {f"{name}.json": record.dumps(value) for name, value in self.parts.items()}
        files[f"{_LOADER}.m"] = _loader(tuple(self.parts)).encode("ascii")
        if self.lattice_loader:
            files[f"{_LATTICE_LOADER}.m"] = _lattice_loader(self.lattice_parts).encode("ascii")
        files["record.json"] = self.record()
        files["owners.csv"] = _owners_csv(self.owners).encode("utf-8")
        return dict(sorted(files.items()))


def _loader(parts: Sequence[str]) -> str:
    lines = [
        f"function {_LOADER}(folder)",
        f"%{_LOADER.upper()} Install the generated part A configuration.",
        "%",
        f"%   {_LOADER.upper()}(FOLDER) reads the typed records the generator wrote",
        "%   into FOLDER and installs them: the AO with setao, the AD with setad, and",
        "%   every other part as the global of its name.",
        "%",
        "%   Written by the part A generator of osprey-facility; do not edit.",
        "%",
        "%   See also MML_RECORD_READ, SETAO, SETAD.",
        "",
    ]
    for name in parts:
        read = f"mml_record_read(fullfile(folder, '{name}.json'))"
        if name == "AO":
            lines.append(f"setao({read});")
        elif name == "AD":
            lines.append(f"setad({read});")
        else:
            lines += [f"global {name}", f"{name} = {read};"]
    lines.append("end")
    return "\n".join(lines) + "\n"


def _lattice_loader(parts: Sequence[str]) -> str:
    """The lattice loader of a configuration: each lattice part set as the global of its
    name, and no other part installed."""
    lines = [
        f"function {_LATTICE_LOADER}(folder)",
        f"%{_LATTICE_LOADER.upper()} Install the generated lattice, and nothing else.",
        "%",
        f"%   {_LATTICE_LOADER.upper()}(FOLDER) reads the typed records of the lattice parts",
        "%   the generator wrote into FOLDER and sets each as the global of its name.",
        "%   It installs neither the AO nor the AD, so a reload of the model leaves",
        "%   every family's mode as it was.",
        "%",
        "%   Written by the part A generator of osprey-facility; do not edit.",
        "%",
        f"%   See also MML_RECORD_READ, {LATTICE_LOADER.upper()}.",
        "",
    ]
    for name in parts:
        lines += [f"global {name}", f"{name} = mml_record_read(fullfile(folder, '{name}.json'));"]
    lines.append("end")
    return "\n".join(lines) + "\n"


def _owner(row: Row, status: str, reason: str = "") -> Owner:
    """The owner row of a table row: its stand-in mark, if any, before ``reason``."""
    return Owner(
        row.value_path,
        row.owner,
        row.fact_path,
        status,
        "; ".join(text for text in (row.mark, reason) if text),
    )


def _owners_csv(owners: Sequence[Owner], header: str = _HEADER) -> str:
    buffer = io.StringIO()
    buffer.write(header + "\n")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(_OWNER_COLUMNS)
    for owner in owners:
        writer.writerow([getattr(owner, column) for column in _OWNER_COLUMNS])
    return buffer.getvalue()


def generate(
    facility: str | Path,
    ownership: str | Path,
    *,
    form: str | Path | None = None,
    guard: str | Path | None = None,
    lattice: LatticeHook | None = None,
    strict: bool = True,
) -> Generated:
    """Part A's AO and AD from the model (and the lattice parts, through the hook).

    Args:
        facility: The ``facility/`` directory fact paths are relative to.
        ownership: The ownership table: the owner and fact path of every value.
        form: The form facts of the structs (field order, padding, empty values).
        guard: The guard of the protection values.
        lattice: The hook that adds the lattice parts and the lattice's values.
        strict: Stop on a value the model does not state (the default); when
            false, leave it out and list it in :attr:`Generated.missing`.

    Raises:
        GenerateError: The table names another owner kind or a value path twice,
            or a value path of the AO or the AD is not a path of struct fields.
        GuardError: A guarded value disagrees with its guard.
        MissingFact: ``strict`` and the model does not state a value.
    """
    model = Model(facility)
    table = _read_table(ownership)
    rows = {row.value_path: row for row in table}
    shape = _read_form(Path(form) if form is not None else None)
    if guard is not None:
        _check_guard(model, rows, _read_guard(Path(guard)))
    added = lattice(model, table) if lattice is not None else Lattice()
    for name in added.parts:
        if name in PARTS:
            raise GenerateError(f"the lattice hook may not state the part {name}")
    mine = [row for row in table if row.part in PARTS]
    for row in mine:
        if not _FIELD_PATH.match(row.value_path):
            raise GenerateError(f"{row.value_path}: only struct fields are generated")
    stray = sorted(set(added.values) - {row.value_path for row in mine})
    if stray:
        raise GenerateError(
            f"the lattice hook states {len(stray)} value(s) that are no row of the AO or "
            f"the AD in the table: {', '.join(stray)}"
        )
    former = _Former(model, rows, shape, added)
    owners: list[Owner] = []
    missing: list[Missing] = []
    for row in mine:
        try:
            former.value(row.value_path)
        except _Unstated as exc:
            missing.append(Missing(row.value_path, row.fact_path, str(exc)))
            owners.append(_owner(row, "missing", str(exc)))
            continue
        status = (
            "logic" if row.owner == "logic" and row.value_path not in added.values else "generated"
        )
        owners.append(_owner(row, status))
    hook_missing = {m.value_path: m for m in added.missing}
    missing.extend(added.missing)
    if missing and strict:
        raise MissingFact(missing)
    owners.extend(
        _owner(row, "missing", hook_missing[row.value_path].reason)
        if row.value_path in hook_missing
        else _owner(row, "generated")
        for row in table
        if row.part in added.parts
    )
    parts: dict[str, Value] = {}
    for name in PARTS:
        values = [
            (r.value_path[len(name) + 1 :], former.values[r.value_path])
            for r in mine
            if r.part == name and r.value_path in former.values
        ]
        parts[name] = _struct(f".{name}", _tree(values), shape)
    parts.update(added.parts)
    generated = Generated(parts, tuple(owners), tuple(missing), tuple(added.parts))
    if generated.lattice_loader and not generated.lattice_parts:
        raise GenerateError(
            f".AD.{_LATTICE_FIELD} names the lattice-only loader {LATTICE_LOADER}, and the "
            "configuration has no lattice part for it to install"
        )
    return generated


def _write(generated: Generated, out: str | Path) -> list[Path]:
    """Write :meth:`Generated.files` into the folder ``out``; the paths, sorted."""
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, data in generated.files().items():
        target = folder / name
        target.write_bytes(data)
        written.append(target)
    return sorted(written)


# ── Parts B, C and D: records value path by value path ───────────────────────

#: Every part a configuration has, in the order they are written.
ALL_PARTS = ("A", "B", "C", "D")
#: The folder of the records of a part that is written as records.
_FOLDERS = {"B": "files", "C": "tables", "D": "writes"}
#: The configuration's one manifest.
_CONFIG = "config.json"
#: The control-room block: the stated values of part A, and their owners.
_CONTROL_ROOM = ("control-room.json", "owners-control-room.csv")
#: Where the install files go, and the MATLAB files of the package copied there.
_INSTALL = "install"
_INSTALL_FILES = (
    "mml_generated_install.m",
    "mml_generated_path.m",
    "mml_write_datafile.m",
    "mmlgen_value.m",
)
#: The install files a configuration with part D has besides: each by its name
#: under ``install/`` and its path in the package folder. The install step of such
#: a configuration is the one of ``writes/``; the step every other configuration
#: has is beside it, the same bytes, under the name the new step calls.
_WRITES_FILES = {
    "mml_generated_install.m": ("writes", "mml_generated_install.m"),
    "mml_generated_install_base.m": ("mml_generated_install.m",),
    "mml_generated_writes.m": ("writes", "mml_generated_writes.m"),
    "mmlgen_load.m": ("writes", "mmlgen_load.m"),
}
#: The lattice-only loader a configuration ships where its AD names it: its name under
#: ``install/`` and its path in the package folder.
_LATTICE_FILES = {f"{LATTICE_LOADER}.m": ("lattice", f"{LATTICE_LOADER}.m")}
_HEADERS = {
    "B": "# Written by the part B generator of osprey-facility; do not edit.",
    "C": "# Written by the part C generator of osprey-facility; do not edit.",
    "D": "# Written by the part D generator of osprey-facility; do not edit.",
    "control-room": "# Written by the control-room block of osprey-facility; do not edit.",
}
_RECORD_STEP = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)|\((\d+)\)|\{(\d+)\}")
_DECIMAL = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")
_STEM = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _record_steps(path: str) -> list[tuple[str, str | int]]:
    """The steps of a value path inside a record: ``.f``, ``(i)`` and ``{i}``."""
    steps: list[tuple[str, str | int]] = []
    at = 0
    while at < len(path):
        match = _RECORD_STEP.match(path, at)
        if match is None:
            raise GenerateError(f"{path!r} is no value path of a record")
        name, element, cell = match.groups()
        steps.append(
            ("field", name)
            if name
            else ("element", int(element))
            if element
            else ("cell", int(cell))
        )
        at = match.end()
    return steps


def _at(value: Value, steps: Sequence[tuple[str, str | int]], path: str) -> Value:
    """The value at ``steps`` inside ``value``."""
    if not steps:
        return value
    return _visit(value, steps, path, None)


def _put(value: Value, steps: Sequence[tuple[str, str | int]], new: Value, path: str) -> Value:
    """``value`` with ``new`` at ``steps``."""
    if not steps:
        return new
    return _visit(value, steps, path, new)


def _visit(
    value: Value, steps: Sequence[tuple[str, str | int]], path: str, new: Value | None
) -> Value:
    kind, key = steps[0]
    if kind == "cell":
        if not isinstance(value, Cell) or not 1 <= int(key) <= len(value.data):
            raise GenerateError(f"{path}: the record holds no cell element {{{key}}} there")
        index, rest = int(key) - 1, steps[1:]
        inner = value.data[index]
        if new is None:
            return _at(inner, rest, path)
        data = list(value.data)
        data[index] = _put(inner, rest, new, path)
        return dataclasses.replace(value, data=tuple(data))
    if not isinstance(value, Struct):
        raise GenerateError(f"{path}: the record holds no struct there")
    if kind == "element":
        if len(steps) < 2 or steps[1][0] != "field" or not 1 <= int(key) <= len(value.elements):
            raise GenerateError(f"{path}: the record holds no struct element ({key}) there")
        index, name, rest = int(key) - 1, str(steps[1][1]), steps[2:]
    else:
        if len(value.elements) != 1:
            raise GenerateError(f"{path}: a field of a struct array names no element")
        index, name, rest = 0, str(key), steps[1:]
    if name not in value.fields:
        raise GenerateError(f"{path}: the record holds no field {name} there")
    column = value.fields.index(name)
    inner = value.elements[index][column]
    if new is None:
        return _at(inner, rest, path)
    elements = [list(e) for e in value.elements]
    elements[index][column] = _put(inner, rest, new, path)
    return dataclasses.replace(value, elements=tuple(tuple(e) for e in elements))


def _record_file(model: Model, file: str) -> Value | None:
    """The value of a typed record file of the facility (``.json`` or ``.json.gz``),
    or ``None`` when the file is no record."""
    key = f"record:{file}"
    if key not in model._files:
        path = model.facility / file
        found: Value | None = None
        if path.is_file() and file.endswith((".json", ".json.gz")):
            data = path.read_bytes()
            if file.endswith(".gz"):
                data = gzip.decompress(data)
            try:
                document = json.loads(data)
            except ValueError:
                document = None
            if isinstance(document, dict) and document.get("record") == record.FORMAT:
                try:
                    found = record.loads(data)
                except record.RecordError as exc:
                    raise GenerateError(
                        f"{file}: the record does not decode: {exc.message}"
                    ) from exc
        model._files[key] = found
    held: Value | None = model._files[key]
    return held


def _node(value: Any) -> Value | None:
    """A typed-record entry a fact states (``class``, ``size`` and its data), decoded."""
    if not (isinstance(value, dict) and "class" in value and "size" in value):
        return None
    try:
        return record.loads(json.dumps({"record": record.FORMAT, "value": value}))
    except record.RecordError as exc:
        raise _Unstated(f"the typed value does not decode: {exc.message}") from exc


def _typed_fact(model: Model, fact_path: str) -> Value | None:
    """The value of a typed row (``matlab_class``, ``size``, ``value``) the fact path
    names by its last step ``value``, or ``None`` when it names none."""
    file, _, keys = fact_path.partition("#")
    steps = _split_steps(keys) if keys else []
    if not steps or steps[-1] != "value":
        return None
    head = f"{file}#{'/'.join(steps[:-1])}" if steps[:-1] else file
    found = model.resolve(head)
    if not found or not all(isinstance(f, dict) and set(_TYPED) <= set(f) for f in found):
        return None
    if len(found) > 1:
        raise _Unstated(f"the fact names {len(found)} typed rows")
    return _typed(found[0])


def _fact_value(model: Model, fact_path: str) -> Value:
    """The value one fact path of a part B or C row names.

    In order: a value path into a typed record file of the facility
    (``<file>.json.gz#<value path>``, the whole record for an empty one); a typed
    row; then the fact's value as part A forms a single value (a number, a text, a
    list), where a typed-record entry is decoded and a CSV text that reads as a
    decimal number is a ``double``; a last step ``HW2PhysicsParams`` or
    ``Physics2HWParams`` reads the conversion record before it as part A's fields of
    those names do. A fact found several times names one value only where each is
    the same.
    """
    file, _, keys = fact_path.partition("#")
    held = _record_file(model, file)
    if held is not None:
        return _at(held, _record_steps(keys), fact_path)
    typed = _typed_fact(model, fact_path)
    if typed is not None:
        return typed
    found = model.resolve(fact_path)
    head, _, leaf = fact_path.rpartition("/")
    if not found and leaf in _PARAMS and "#" in head:
        # A conversion's parameter field (``.../conversion/Physics2HWParams``) reads
        # the conversion record as part A's ``*Params`` fields do.
        records = [r for r in model.resolve(head) if isinstance(r, dict)]
        found = [p for p in (_conversion(r, leaf) for r in records) if p is not None]
    if not found:
        raise _Unstated("the fact path is not found in the model")
    values: list[Value] = []
    for item in found:
        value = item if isinstance(item, Numeric) else _node(item)
        if (
            value is None
            and file.endswith(".csv")
            and isinstance(item, str)
            and _DECIMAL.match(item.strip())
        ):
            value = record.numeric(float(item))
        if value is None:
            decoded = _decode(item, "")
            if isinstance(decoded, _Blank):
                raise _Unstated("the model states it as null")
            value = decoded
        values.append(value)
    if len({record.dumps(v) for v in values}) > 1:
        rows = _device_rows(fact_path, values)
        if rows is None:
            raise _Unstated(f"the fact names {len(values)} values that differ")
        return rows
    return values[0]


def _device_rows(fact_path: str, values: Sequence[Value]) -> Value | None:
    """The values a fact path finds once per device of a selector (``=[...]``) as one
    matrix, a device per row in the order the model lists them; ``None`` unless
    every value is a real double row of one length."""
    if "=[" not in fact_path:
        return None
    rows = [
        v
        for v in values
        if isinstance(v, Numeric) and v.cls == "double" and v.imag is None and v.size[0] == 1
    ]
    if len(rows) != len(values):
        return None
    if len({v.size for v in rows}) != 1:
        return None
    return record.numeric([list(v.to_numpy().ravel()) for v in rows])


@dataclass(frozen=True)
class Records:
    """A generated part B, C or D: its records by name, each value's owner, what was
    missing."""

    part: str
    records: Mapping[str, Value]
    owners: tuple[Owner, ...]
    missing: tuple[Missing, ...] = ()

    def files(self) -> dict[str, bytes]:
        """Every output file of the part by its path in the configuration folder.

        Part B: ``files/<copy path>.json`` per data file and ``files/SHA256SUMS``;
        part C: ``tables/<stem>.json`` per stage file; part D:
        ``writes/<stem>.json`` per write file; and ``owners-<part>.csv``.
        """
        folder = _FOLDERS[self.part]
        out = {f"{folder}/{name}.json": record.dumps(v) for name, v in self.records.items()}
        if self.part == "B":
            out["files/SHA256SUMS"] = "".join(
                f"{hashlib.sha256(data).hexdigest()}  {path[len('files/') :]}\n"
                for path, data in sorted(out.items())
            ).encode("utf-8")
        out[f"owners-{self.part}.csv"] = _owners_csv(self.owners, _HEADERS[self.part]).encode()
        return dict(sorted(out.items()))


def no_value_counts(files: Mapping[str, bytes]) -> dict[str, dict[str, int]]:
    """The rows of each part of a configuration that hold no value, by why (the item
    status ``not-measured``, or the class ``function file``), read from its owner
    files ``owners-<part>.csv``; parts without such rows are left out."""
    counts: dict[str, dict[str, int]] = {}
    for part in sorted(_FOLDERS):
        data = files.get(f"owners-{part}.csv")
        if data is None:
            continue
        for entry in _read_csv(data.decode("utf-8")):
            if entry.get("status") != _NO_VALUE:
                continue
            why = (entry.get("reason") or "").rpartition("; ")[2]
            kinds = counts.setdefault(part, {})
            kinds[why] = kinds.get(why, 0) + 1
    return counts


def _split_b(value_path: str) -> tuple[str, list[tuple[str, str | int]]]:
    """The copy path and the record steps of a part B value path
    ``<copy path>#<variable><field path>``: the variable is the value of
    ``.variables.<variable>``, and an empty one is the whole record."""
    copy, hash_, inner = value_path.partition("#")
    if not copy or not hash_:
        raise GenerateError(f"{value_path}: a part B value path is <copy path>#<variable>...")
    if not inner:
        return copy, []
    match = re.match(r"[A-Za-z][A-Za-z0-9_]*", inner)
    if match is None:
        raise GenerateError(f"{value_path}: the variable of a part B value path is a name")
    rest = _record_steps(inner[match.end() :])
    return copy, [("field", "variables"), ("field", match.group()), ("field", "value"), *rest]


def _split_c(value_path: str, part: str = "C") -> tuple[str, str]:
    """The stem and the site of a part C or D value path ``<stem>.<site>``."""
    stem, dot, site = value_path.partition(".")
    if not dot or not _STEM.match(stem) or not _STEM.match(site):
        raise GenerateError(f"{value_path}: a part {part} value path is <stem>.<site>")
    return stem, site


def generate_records(
    facility: str | Path, ownership: str | Path, part: str, *, strict: bool = True
) -> Records:
    """Part B (data files), part C (stage files) or part D (write files) from the
    model.

    Each row of the table is one value, its owner's fact path the only source of it.
    Its owner status is ``held`` where the fact path names a held typed record of the
    facility (the value is copied), ``generated`` where a model fact states it.
    Part B: a value path is ``<copy path>#<variable><field path>``; the row
    ``<copy path>#`` names the whole record of the data file (its format and the
    form of each variable), and every other row's value replaces the value at its
    path, shorter paths first, so each value belongs to the row of the longest path
    that prefixes it. Part C: a value path is ``<stem>.<site>``; each stage file is a
    1x1 struct of its sites in table order. Part D has the value paths and the
    record form of part C: a write file is a 1x1 struct of the sites of the values
    its write calls read, in table order. The table states one value per site; the
    order of the writes and how often a statement runs (once, or once per device)
    are the code's that reads the sites, so the record carries the sites in the
    table's order and nothing of either. A fact that one site finds once per device
    is formed as every fact is (a matrix, a device per row, under a selector;
    missing where the values differ with none). A ``logic`` row is no value of a
    generated record: parts C and D leave its site out, part B refuses it.

    A row that names no fact path and whose item status is ``not-measured`` (the
    model holds no value for the item), or whose class is ``function file`` (a file
    with no site), generates nothing and is no error: its owner row has the status
    ``no value`` and its reason names which of the two it is
    (:func:`no_value_counts` counts them). A part B file whose frame row
    (``<copy path>#``) is such a row is not written: its other rows that name no
    fact path hold no value either (reason ``file not written``), and one that
    names a fact path is refused, since its value would have no file. A part C or
    D row of the kind adds no site and no file. Every other row without a fact the
    model holds is missing, as before.

    Raises:
        GenerateError: The table is malformed, names a logic row of part B, a value
            of a part B file that is not written, or a path its record does not
            hold.
        MissingFact: ``strict`` and the model does not state a value.
    """
    if part not in _FOLDERS:
        raise GenerateError(f"part {part} is not generated as records")
    model = Model(facility)
    table = _read_table(ownership)
    owners: list[Owner] = []
    missing: list[Missing] = []
    values: dict[str, Value] = {}
    unwritten = (
        {_split_b(r.value_path)[0] for r in table if r.no_value and not _split_b(r.value_path)[1]}
        if part == "B"
        else set()
    )
    for row in table:
        if row.owner == "logic":
            if part == "B":
                raise GenerateError(f"{row.value_path}: a part B value has no logic owner")
            owners.append(_owner(row, "logic"))
            continue
        if row.no_value:
            owners.append(_owner(row, _NO_VALUE, row.no_value))
            continue
        if unwritten and (copy := _split_b(row.value_path)[0]) in unwritten:
            if row.fact_path:
                raise GenerateError(
                    f"{row.value_path}: states a value of {copy}, whose row {copy}# "
                    "holds no value, so the file is not written"
                )
            owners.append(_owner(row, _NO_VALUE, _FILE_NOT_WRITTEN))
            continue
        try:
            values[row.value_path] = _fact_value(model, row.fact_path)
        except _Unstated as exc:
            missing.append(Missing(row.value_path, row.fact_path, str(exc)))
            owners.append(_owner(row, "missing", str(exc)))
            continue
        # A value copied from a held typed record is ``held``; one a model fact
        # states is ``generated``.
        copied = _record_file(model, row.fact_path.partition("#")[0]) is not None
        status = "held" if copied else "generated"
        owners.append(_owner(row, status))
    if missing and strict:
        raise MissingFact(missing)
    records: dict[str, Value] = {}
    if part != "B":
        sites: dict[str, list[tuple[str, Value]]] = {}
        for row in table:
            if row.no_value:
                continue
            stem, site = _split_c(row.value_path, part)
            sites.setdefault(stem, [])
            if row.value_path in values:
                sites[stem].append((site, values[row.value_path]))
        records = {stem: record.scalar_struct(pairs) for stem, pairs in sites.items()}
    else:
        placed: dict[str, list[tuple[int, list[tuple[str, str | int]], str]]] = {}
        for order, row in enumerate(table):
            copy, steps = _split_b(row.value_path)
            placed.setdefault(copy, []).append((order, steps, row.value_path))
        for copy, rows in placed.items():
            frame = [r for r in rows if not r[1]]
            if not frame:
                raise GenerateError(f"{copy}: no row {copy}# states the record of the file")
            if frame[0][2] not in values:
                continue
            value = values[frame[0][2]]
            for _, steps, path in sorted(rows, key=lambda r: (len(r[1]), r[0])):
                if steps and path in values:
                    value = _put(value, steps, values[path], path)
            records[copy] = value
    return Records(part, records, tuple(owners), tuple(missing))


# ── The control-room block, the install files and the manifest ────────────────


@dataclass(frozen=True)
class _ControlRoom:
    """The values the control-room branch of a start-up sets: stated, not applied."""

    value: Struct
    owners: tuple[Owner, ...]

    def files(self) -> dict[str, bytes]:
        values, owners = _CONTROL_ROOM
        return {
            values: record.dumps(self.value),
            owners: _owners_csv(self.owners, _HEADERS["control-room"]).encode("utf-8"),
        }


def _control_room(
    facility: str | Path, facts: str | None, stated: str | None = None
) -> _ControlRoom:
    """The control-room block from the typed facts file ``facts`` (relative to
    ``facility``; rows ``path``, ``matlab_class``, ``size``, ``value``): a 1x1
    struct of the parts, each value at its value path, in row order, and one owner
    row per value path, status ``stated``. No ``facts`` gives an empty block. The
    owner rows' fact paths name the file ``stated`` (``facts`` when none is
    given): the logical path a facility resolves to ``facts``.
    ``mml_generated_load.m`` does not read it: these values are data, stated for the
    branch no generated start-up runs.

    Raises:
        GenerateError: A row is not a struct field path, does not decode, or
            repeats a value path.
    """
    model = Model(facility)
    rows = model.load(facts) if facts else None
    pairs: list[tuple[str, Value]] = []
    owners: list[Owner] = []
    seen: set[str] = set()
    for entry in rows or []:
        path = entry.get("path") or ""
        if not _FIELD_PATH.match(path) or path in seen:
            raise GenerateError(f"{facts}: {path!r} is no struct field path, or repeats")
        seen.add(path)
        try:
            value = _typed(entry)
        except _Unstated as exc:
            raise GenerateError(f"{facts}: {path}: {exc}") from exc
        pairs.append((path, value))
        glob = re.sub(r"([*?\[\]])", r"[\1]", path).replace("/", "[/]")
        owners.append(Owner(path, "ml-only", f"{stated or facts}#path={glob}/value", "stated"))
    return _ControlRoom(_plain_struct(_tree(pairs)), tuple(owners))


def _plain_struct(tree: Mapping[str, Any]) -> Struct:
    return record.scalar_struct(
        (name, _plain_struct(node) if isinstance(node, dict) else node)
        for name, node in tree.items()
    )


def install_files(parts: Sequence[str] = (), *, lattice_loader: bool = False) -> dict[str, bytes]:
    """The MATLAB install files of the package, by their path under ``install/``.

    A configuration without part D has the four files of the package folder, byte
    for byte. One with part D has, besides, the write-file step, the load statement
    and an install step that runs the step of the other parts and then the
    write-file step; the step of the other parts is there under a second name, the
    same bytes from the same package file. With ``lattice_loader`` (the AD names
    it), the lattice-only loader is there besides, the package file byte for byte.
    """
    folder = _package_files("osprey_facility.layers.mml").joinpath("matlab", "generated")
    out = {f"{_INSTALL}/{name}": folder.joinpath(name).read_bytes() for name in _INSTALL_FILES}
    if "D" in parts:
        for name, path in _WRITES_FILES.items():
            out[f"{_INSTALL}/{name}"] = folder.joinpath(*path).read_bytes()
    if lattice_loader:
        for name, path in _LATTICE_FILES.items():
            out[f"{_INSTALL}/{name}"] = folder.joinpath(*path).read_bytes()
    return dict(sorted(out.items()))


def export(
    facility: str | Path,
    tables: Mapping[str, str | Path],
    *,
    form: str | Path | None = None,
    guard: str | Path | None = None,
    lattice: LatticeHook | None = None,
    control_room_facts: str | None = None,
    control_room_stated: str | None = None,
) -> dict[str, bytes]:
    """Every file of the configuration of the parts ``tables`` names, by path.

    Part A writes :meth:`Generated.files` and the control-room block; parts B, C
    and D :meth:`Records.files`. The control-room block is read from
    ``control_room_facts``; its owner rows state ``control_room_stated`` as their
    file where it is given. Every configuration has the install files under
    ``install/`` (:func:`install_files`, copied byte for byte from the package; a
    configuration without part D has the files it had before) and ``config.json``, its
    one manifest: the parts written, the install folder and step, the path step,
    and the control-room block where part A is written. Where the generated AD names
    the lattice-only loader (:data:`LATTICE_LOADER`) as its lattice function, the
    configuration ships it under ``install/`` and the manifest names it
    (``lattice_loader``); a configuration whose AD names another lattice has the
    files it had before. Generation is strict: a missing fact stops it before any
    file is formed.
    """
    files: dict[str, bytes] = {}
    parts = [p for p in ALL_PARTS if p in tables]
    lattice_loader = False
    for part in parts:
        if part == "A":
            generated = generate(
                facility, tables[part], form=form, guard=guard, lattice=lattice, strict=True
            )
            lattice_loader = generated.lattice_loader
            files.update(generated.files())
            room = _control_room(facility, control_room_facts, control_room_stated)
            files.update(room.files())
        else:
            files.update(generate_records(facility, tables[part], part, strict=True).files())
    files.update(install_files(parts, lattice_loader=lattice_loader))
    manifest: dict[str, Any] = {
        "schema": 1,
        "parts": parts,
        "install": f"{_INSTALL}/",
        "install_step": f"{_INSTALL}/mml_generated_install.m",
        "path_step": f"{_INSTALL}/mml_generated_path.m",
    }
    if "A" in parts:
        manifest["loader"] = f"{_LOADER}.m"
        if lattice_loader:
            manifest["lattice_loader"] = f"{_INSTALL}/{LATTICE_LOADER}.m"
        manifest["control_room"] = {
            "values": _CONTROL_ROOM[0],
            "owners": _CONTROL_ROOM[1],
            "applied": False,
        }
    files[_CONFIG] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return dict(sorted(files.items()))


def write_files(files: Mapping[str, bytes], out: str | Path) -> list[Path]:
    """Write ``files`` (paths relative to ``out``) into the folder ``out``; the
    written paths, sorted. A path that would leave ``out`` is refused, and nothing
    of it is written."""
    folder = Path(out)
    root = folder.resolve()
    written = []
    for name, data in files.items():
        parts = name.split("/")
        if "\\" in name or any(part in ("", ".", "..") for part in parts):
            raise GenerateError(f"{name}: a generated file's path is relative, inside its folder")
        target = folder / name
        if not target.resolve().is_relative_to(root):
            raise GenerateError(f"{name}: a generated file's path is relative, inside its folder")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        written.append(target)
    return sorted(written)
