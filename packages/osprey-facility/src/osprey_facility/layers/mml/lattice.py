"""The lattice parts of part A, generated from the model's deck.

A Middle Layer start-up leaves its lattice as a cell column of element structs
(for an AT lattice, ``THERING``). :func:`hook` gives the generator
(:func:`~osprey_facility.layers.mml.generate.generate`) the hook that forms
those parts from the ownership table and the model, the same way the
generator forms the AO and the AD: every value comes from its row's fact path,
and nothing about a lattice (an element name, a pass method, a field list, a
number) is written here.

The parts
---------

A lattice part is a part of the table whose value paths are elements of a cell
column: ``.<part>{<n>}.<field>[.<field>...]``, ``n`` from 1. The part is a
``cell`` of ``N x 1`` scalar structs, ``N`` the highest ``n`` the table names;
an element the table names no value of is missing. The fields of an element,
and of a struct in it (a ``TwissData``), are in the order the form states for
the struct's path (``.<part>{<n>}`` and ``.<part>{<n>}.<field>``, fact
``fields``), then in table order.

The values
----------

Each value is formed by the first rule that holds:

1. A typed fact (the fact path ends in ``value`` and names one row with the
   columns ``matlab_class``, ``size`` and ``value``): decoded as the row states
   it. The facts only the Middle Layer has (the element names it keeps, the pass
   method it gives an element in place of the deck's) are stated so.
2. A value derived from a value the form shows in another unit, and stated by
   the same fact: the derived value brought back into the model's unit by the
   power of ten the form's unit fact names, multiplied (or divided, for a
   smaller unit) exactly once. This is the start-up's own arithmetic (an energy
   in eV set as ``1e9 * <the energy in GeV>``), so the value is the start-up's
   to the bit, which a direct read of the fact need not be.
3. Any other fact: it must name one value of the deck or of the model, decoded
   as the generator decodes a fact (a number is a ``double`` scalar, a list of
   numbers a ``double`` row, a list of equal-length lists a matrix, a text a
   ``char`` row). A fact stated as null takes the form's ``empty`` value of the
   path; with none, the value is missing.

A numeric row the form states another size of (fact ``size`` at the field's
path, ``1x<n>``) is held to that size: the deck may pad a row with zeros (a
polynomial to the length of the other), and the Middle Layer keeps the lattice
file's length. Zeros are dropped from its end or added to it; a row that would
lose a number other than zero is missing.

A value the model does not state is missing (:class:`Lattice` ``missing``); the
generator reports it with its own and, in strict mode, stops.

The deck is one element per magnet (a magnet that a source lattice slices is
combined before the import), and the table states for each element which deck
element holds its facts: this module maps no element to another.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from osprey_facility.layers.mml import generate as gen
from osprey_facility.layers.mml import record
from osprey_facility.layers.mml.record import Cell, Numeric, Value

__all__ = ["hook", "lattice_parts"]

#: The value path of an element field: the part, the element, the field path.
_ELEMENT = re.compile(
    r"^\.([A-Za-z_][A-Za-z0-9_]*)\{([1-9][0-9]*)\}((?:\.[A-Za-z_][A-Za-z0-9_]*)+)$"
)


def lattice_parts(table: Sequence[gen.Row]) -> tuple[str, ...]:
    """The lattice parts of the table: the parts whose rows are cell elements, in order."""
    names: dict[str, None] = {}
    for row in table:
        match = _ELEMENT.match(row.value_path)
        if match and row.part == match.group(1) and row.part not in gen.PARTS:
            names.setdefault(row.part, None)
    return tuple(names)


def hook(form: str | Path | None = None) -> gen.LatticeHook:
    """The lattice hook of the generator; ``form`` is the form file it reads.

    The form is the same file the generator is given (field order, empty values,
    units); the hook takes it here, as the hook's signature carries none.
    """
    path = Path(form) if form is not None else None
    shape = gen._read_form(path)
    sizes = _read_sizes(path)

    def lattice(model: gen.Model, table: tuple[gen.Row, ...]) -> gen.Lattice:
        return _Lattice(model, table, shape, sizes).build()

    return lattice


def _read_sizes(path: Path | None) -> dict[str, tuple[int, int]]:
    """The form's ``size`` facts of element fields, by value path."""
    sizes: dict[str, tuple[int, int]] = {}
    if path is None:
        return sizes
    for entry in gen._read_csv(path.read_text(encoding="utf-8")):
        where = entry.get("path") or ""
        if entry.get("fact") != "size" or not _ELEMENT.match(where):
            continue
        try:
            size = gen._size(entry.get("value") or "")
        except ValueError as exc:
            raise gen.GenerateError(f"form {where} size: {exc}") from exc
        if len(size) != 2 or size[0] != 1:
            raise gen.GenerateError(f"form {where} size: an element field's size is 1x<n>")
        sizes[where] = (size[0], size[1])
    return sizes


def _sized(value: Value, size: tuple[int, int]) -> Value:
    """A numeric row held to ``size`` by zeros dropped from or added to its end."""
    if not isinstance(value, Numeric) or len(value.size) != 2 or value.size[0] != 1:
        raise gen._Unstated(f"the form states it {size[0]}x{size[1]}, and the model states no row")
    if value.imag is not None:
        raise gen._Unstated("the form states its size, and it is no real row")
    numbers = list(value.to_numpy().ravel())
    if any(n != 0 for n in numbers[size[1] :]):
        raise gen._Unstated(
            f"the form states it {size[0]}x{size[1]}, and the model states numbers other "
            f"than zero past that length"
        )
    numbers = numbers[: size[1]] + [0.0] * (size[1] - len(numbers))
    if not numbers:
        return Numeric(value.cls, size, ())
    return record.numeric([numbers], value.cls)


class _Lattice:
    def __init__(
        self,
        model: gen.Model,
        table: tuple[gen.Row, ...],
        form: gen._Form,
        sizes: dict[str, tuple[int, int]],
    ) -> None:
        self.model = model
        self.sizes = sizes
        self.table = table
        self.rows = {row.value_path: row for row in table}
        self.form = form
        # The generator's own former, for the typed facts and the values a lattice
        # value is derived from (an AD value); its values are not handed back.
        self.former = gen._Former(model, self.rows, form, gen.Lattice())
        self.missing: list[gen.Missing] = []

    def build(self) -> gen.Lattice:
        parts: dict[str, Value] = {}
        for name in lattice_parts(self.table):
            parts[name] = self._part(name)
        return gen.Lattice(parts=parts, missing=tuple(self.missing))

    def _part(self, name: str) -> Value:
        elements: dict[int, list[tuple[str, Value]]] = {}
        for row in self.table:
            match = _ELEMENT.match(row.value_path)
            if not match or match.group(1) != name:
                continue
            n = int(match.group(2))
            values = elements.setdefault(n, [])
            try:
                value = self._value(row)
                if row.value_path in self.sizes:
                    value = _sized(value, self.sizes[row.value_path])
                values.append((match.group(3), value))
            except gen._Unstated as exc:
                self.missing.append(gen.Missing(row.value_path, row.fact_path, str(exc)))
        count = max(elements, default=0)
        for n in range(1, count + 1):
            if n not in elements:
                path = f".{name}{{{n}}}"
                self.missing.append(
                    gen.Missing(path, "", "the table names no value of the element")
                )
        structs = tuple(
            gen._struct(f".{name}{{{n}}}", gen._tree(elements.get(n, [])), self.form)
            for n in range(1, count + 1)
        )
        return Cell((count, 1), structs)

    def _value(self, row: gen.Row) -> Value:
        if not row.fact_path:
            raise gen._Unstated("the table names no fact path")
        typed = self.former._typed(row.fact_path)
        if typed is not None:
            return typed
        derived = self._derived(row)
        if derived is not None:
            return derived
        found = self.model.resolve(row.fact_path)
        if not found:
            raise gen._Unstated("the fact path is not found in the model")
        if len(found) > 1:
            raise gen._Unstated(f"the fact names {len(found)} values, and an element field is one")
        value = gen._decode(found[0], row.value_path.rsplit(".", 1)[-1])
        if isinstance(value, gen._Blank):
            if row.value_path in self.form.empty:
                return self.form.empty[row.value_path]
            raise gen._Unstated("the model states it as null, and the form states no empty value")
        return value

    def _derived(self, row: gen.Row) -> Value | None:
        """The value the start-up computes from the value it is derived from (rule 2)."""
        source = self.rows.get(row.derived_from) if row.derived_from else None
        if source is None or source.fact_path != row.fact_path:
            return None
        if row.derived_from not in self.form.unit or row.value_path in self.form.unit:
            return None
        shown, unit = self.form.unit[row.derived_from]
        try:
            base = self.former.value(row.derived_from)
        except gen._Unstated as exc:
            raise gen._Unstated(
                f"it is derived from {row.derived_from}, which is missing ({exc})"
            ) from exc
        if not isinstance(base, Numeric) or base.cls != "double" or base.imag is not None:
            raise gen._Unstated(f"it is derived from {row.derived_from}, which is no real double")
        power = gen._scale(unit, shown)
        array = base.to_numpy()
        array = array * 10.0**power if power >= 0 else array / 10.0 ** (-power)
        return Numeric("double", base.size, record.numeric(array).real)
