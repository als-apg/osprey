"""The lattice hook of the part A generator, on a made-up facility.

Each test writes a small facility into ``tmp_path`` (a deck, the facts only the
Middle Layer has, a form and an ownership table) and changes one input.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from osprey_facility.layers.mml import generate as gen
from osprey_facility.layers.mml import lattice
from osprey_facility.layers.mml.record import Cell, Char, Numeric, Struct

#: An energy in eV whose value in GeV, scaled back, is not the stated word.
ENERGY_EV = 1056694953.044


def _word(number: float) -> str:
    return struct.pack(">d", number).hex()


_TABLE_HEAD = "value_path,class,owner,fact_path,held,derived_from,reason,source\n"


def _write(root: Path, rows: list[str], form: list[str], deck: dict | None = None) -> Path:
    facility = root / "facility"
    (facility / "decks").mkdir(parents=True, exist_ok=True)
    (facility / "only").mkdir(exist_ok=True)
    deck = deck or {
        "elements": [
            {"FamName": "D_1", "Length": 1.5, "PassMethod": "DriftPass"},
            {
                "FamName": "S_1",
                "Length": 0.2,
                "PassMethod": "StrMPoleSymplectic4Pass",
                "PolynomA": [0.0, 0.0, 0.0],
                "PolynomB": [0.0, 0.0, -3.0],
            },
        ],
        "properties": {"energy": ENERGY_EV},
    }
    (facility / "decks/ring.json").write_text(json.dumps(deck))
    (facility / "only/names.csv").write_text(
        "path,kind,matlab_class,size,value,source\n"
        ".L{1}.FamName,element name,char,1x1,D,s\n"
        ".L{2}.FamName,element name,char,1x2,SX,s\n"
    )
    (facility / "form.csv").write_text("path,fact,value\n" + "".join(f"{f}\n" for f in form))
    (facility / "table.csv").write_text(_TABLE_HEAD + "".join(f"{r}\n" for r in rows))
    return facility


def _rows(extra: list[str] | None = None) -> list[str]:
    return [
        ".AD.Energy,ring constant,generic,decks/ring.json#properties/energy,,,,",
        ".L{1}.FamName,element name,ml-only,only/names.csv#path=.L{1}.FamName/value,,,,",
        ".L{1}.Length,lattice element,generic,decks/ring.json#elements/0/Length,,,,",
        ".L{1}.Energy,ring constant,generic,decks/ring.json#properties/energy,,.AD.Energy,,",
        ".L{2}.FamName,element name,ml-only,only/names.csv#path=.L{2}.FamName/value,,,,",
        ".L{2}.PassMethod,pass method,generic,decks/ring.json#elements/1/PassMethod,,,,",
        ".L{2}.Length,lattice element,generic,decks/ring.json#elements/1/Length,,,,",
        ".L{2}.PolynomA,lattice element,generic,decks/ring.json#elements/1/PolynomA,,,,",
        *(extra or []),
    ]


_FORM = [".AD.Energy,unit,GeV from eV", ".L{2},fields,FamName;Length;PassMethod;PolynomA"]


def _run(facility: Path, *, strict: bool = True) -> gen.Generated:
    form = facility / "form.csv"
    return gen.generate(
        facility, facility / "table.csv", form=form, lattice=lattice.hook(form), strict=strict
    )


def test_the_hook_forms_a_cell_of_element_structs(tmp_path: Path) -> None:
    """The part is a cell column of one scalar struct per element, its fields in the
    form's order then table order, each from its row's fact."""
    result = _run(_write(tmp_path, _rows(), _FORM))
    part = result.parts["L"]
    assert isinstance(part, Cell) and part.size == (2, 1)
    first, second = part.data
    assert isinstance(first, Struct) and first.fields == ("FamName", "Length", "Energy")
    assert second.fields == ("FamName", "Length", "PassMethod", "PolynomA")
    assert first["FamName"] == Char((1, 1), ("D",))
    assert second["PassMethod"] == Char((1, 23), ("StrMPoleSymplectic4Pass",))
    assert second["PolynomA"].size == (1, 3)
    assert {o.status for o in result.owners if o.value_path.startswith(".L{")} == {"generated"}


def test_a_derived_value_is_the_start_ups_arithmetic(tmp_path: Path) -> None:
    """A value derived from a value shown in another unit, by the same fact, is that
    value scaled back once: not the fact read again."""
    result = _run(_write(tmp_path, _rows(), _FORM))
    shown = float(result.parts["AD"]["Energy"].to_numpy().ravel()[0])
    energy = float(result.parts["L"].data[0]["Energy"].to_numpy().ravel()[0])
    assert _word(energy) == _word(1e9 * shown)
    assert _word(energy) != _word(ENERGY_EV)


def test_a_derived_value_of_another_fact_is_read(tmp_path: Path) -> None:
    """Where the fact differs from the derived value's, the fact is read."""
    rows = [
        r.replace("#properties/energy,,.AD.Energy", "#elements/0/Length,,.AD.Energy")
        for r in _rows()
    ]
    result = _run(_write(tmp_path, rows, _FORM))
    assert result.parts["L"].data[0]["Energy"].to_numpy().ravel()[0] == 1.5


def test_the_form_size_drops_trailing_zeros(tmp_path: Path) -> None:
    """A row the form states shorter is held to that size."""
    form = [*_FORM, ".L{2}.PolynomA,size,1x2"]
    result = _run(_write(tmp_path, _rows(), form))
    value = result.parts["L"].data[1]["PolynomA"]
    assert isinstance(value, Numeric) and value.size == (1, 2)
    assert list(value.to_numpy().ravel()) == [0.0, 0.0]


def test_a_size_that_drops_a_number_is_missing(tmp_path: Path) -> None:
    """A size that would drop a number other than zero is no value: missing, and
    strict mode stops."""
    rows = _rows([".L{2}.PolynomB,lattice element,generic,decks/ring.json#elements/1/PolynomB,,,,"])
    form = [*_FORM, ".L{2}.PolynomB,size,1x2"]
    facility = _write(tmp_path, rows, form)
    with pytest.raises(gen.MissingFact, match=r"\.L\{2\}\.PolynomB"):
        _run(facility)
    result = _run(facility, strict=False)
    assert [m.value_path for m in result.missing] == [".L{2}.PolynomB"]
    statuses = {o.value_path: o.status for o in result.owners}
    assert statuses[".L{2}.PolynomB"] == "missing"
    assert statuses[".L{2}.PolynomA"] == "generated"


def test_a_fact_not_found_is_missing(tmp_path: Path) -> None:
    rows = _rows([".L{2}.K,lattice element,generic,decks/ring.json#elements/1/K,,,,"])
    result = _run(_write(tmp_path, rows, _FORM), strict=False)
    assert [m.value_path for m in result.missing] == [".L{2}.K"]
    assert "K" not in result.parts["L"].data[1].fields


def test_an_element_the_table_skips_is_missing(tmp_path: Path) -> None:
    rows = _rows([".L{4}.Length,lattice element,generic,decks/ring.json#elements/0/Length,,,,"])
    result = _run(_write(tmp_path, rows, _FORM), strict=False)
    assert result.parts["L"].size == (4, 1)
    assert [m.value_path for m in result.missing] == [".L{3}"]


def test_a_malformed_size_stops(tmp_path: Path) -> None:
    facility = _write(tmp_path, _rows(), [*_FORM, ".L{2}.PolynomA,size,3x2"])
    with pytest.raises(gen.GenerateError, match="1x<n>"):
        lattice.hook(facility / "form.csv")


def test_the_lattice_parts_are_the_cell_parts_of_the_table(tmp_path: Path) -> None:
    table = gen.read_table(_write(tmp_path, _rows(), _FORM) / "table.csv")
    assert lattice.lattice_parts(table) == ("L",)
