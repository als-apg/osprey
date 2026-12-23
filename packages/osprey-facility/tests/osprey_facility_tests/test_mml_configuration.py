"""``export_configuration``: a configuration from one facility folder.

Each case writes a small made-up model into a folder: a deck, the facts only the
format has, a form and the ownership tables of one ring and mode. The generator
itself is proved in ``test_mml_generate.py``; these cases prove where the
function reads its inputs, which parts it forms, and how it stops.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from osprey_facility.layers.mml import generate, lattice, record
from osprey_facility.layers.mml.configuration import (
    KEYED_INPUTS,
    export_configuration,
    keyed_path,
)

_TABLE_HEAD = "value_path,class,owner,fact_path,held,derived_from,reason,source\n"
_DECK_FILE = "simulation/decks/ring.json"
_NAMES_FILE = "imported/mml-only/names.csv"
_FORM = "imported/mml-only/R1-1-form.csv"
_ROOM_FILE = "imported/mml-only/R1-1-control-room.csv"
_GUARD = "mml-export/protection/R1-1-owner-log.csv"

_A_ROWS = [
    f".AD.Energy,ring constant,generic,{_DECK_FILE}#properties/energy,,,,",
    f".AD.Machine,machine name,ml-only,{_NAMES_FILE}#path=.AD.Machine/value,,,,",
    f".L{{1}}.FamName,element name,ml-only,{_NAMES_FILE}#path=.L{{1}}.FamName/value,,,,",
    f".L{{1}}.Length,lattice element,generic,{_DECK_FILE}#elements/0/Length,,,,",
]
_B_ROWS = [
    "data/one.mat#,data file,generic,held/one.json#,held,,,",
    f"data/one.mat#E,ring constant,generic,{_DECK_FILE}#properties/energy,,,,",
]
_C_ROWS = [f"first.s1,machine name,ml-only,{_NAMES_FILE}#path=.AD.Machine/value,,,,"]
_D_ROWS = [f"set.s4c2,set-up value,generic,{_DECK_FILE}#elements/0/Length,,,,"]

_DECK = {
    "elements": [{"FamName": "D_1", "Length": 1.5, "PassMethod": "DriftPass"}],
    "properties": {"energy": 1056694953.044},
}
_NAMES = (
    "path,kind,matlab_class,size,value,source\n"
    ".AD.Machine,machine name,char,1x4,RING,s\n"
    ".L{1}.FamName,element name,char,1x1,D,s\n"
)
_ROOM = "path,kind,matlab_class,size,value,source\n.AD.Directory,directory,char,1x5,/data,s\n"
_HELD = record.scalar_struct(
    [
        ("format", record.char("-v7")),
        (
            "variables",
            record.scalar_struct([("E", record.scalar_struct([("value", record.numeric(1.0))]))]),
        ),
    ]
)


def _table(machine: Path, part: str, rows: list[str], ring: str = "R1") -> None:
    ownership = machine / "mml-export" / "ownership"
    ownership.mkdir(parents=True, exist_ok=True)
    (ownership / f"{ring}-1-{part}.csv").write_text(_TABLE_HEAD + "".join(f"{r}\n" for r in rows))


@pytest.fixture
def machine(tmp_path: Path) -> Path:
    """A machine root holding the made-up model and the tables of all four parts."""
    root = tmp_path / "facility"
    (root / "simulation" / "decks").mkdir(parents=True)
    (root / _DECK_FILE).write_text(json.dumps(_DECK))
    only = root / "imported" / "mml-only"
    only.mkdir(parents=True)
    (only / "names.csv").write_text(_NAMES)
    (root / _FORM).write_text("path,fact,value\n.AD.Energy,unit,GeV from eV\n")
    (root / _ROOM_FILE).write_text(_ROOM)
    (root / "held").mkdir()
    (root / "held" / "one.json").write_bytes(record.dumps(_HELD))
    for part, rows in (("A", _A_ROWS), ("B", _B_ROWS), ("C", _C_ROWS), ("D", _D_ROWS)):
        _table(root, part, rows)
    return root


def _tree(folder: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_no_part_named_forms_every_part(machine: Path) -> None:
    files = export_configuration(machine, "R1", "1")
    assert json.loads(files["config.json"])["parts"] == ["A", "B", "C", "D"]
    assert {"owners.csv", "owners-B.csv", "owners-C.csv", "owners-D.csv"} <= set(files)
    assert {"control-room.json", "files/data/one.mat.json", "tables/first.json"} <= set(files)
    assert "writes/set.json" in files


def test_the_parts_named_are_the_parts_formed(machine: Path) -> None:
    files = export_configuration(machine, "R1", "1", ["C", "B"])
    assert json.loads(files["config.json"])["parts"] == ["B", "C"]
    assert "owners.csv" not in files and "owners-D.csv" not in files


def test_the_files_are_those_of_the_generator_on_the_layout_s_inputs(machine: Path) -> None:
    """The function adds no value of its own: it is the generator's export, given
    the table, the form, the lattice hook and the control-room facts of the layout."""
    form = machine / _FORM
    by_hand = generate.export(
        machine,
        {"A": machine / "mml-export" / "ownership" / "R1-1-A.csv"},
        form=form,
        lattice=lattice.hook(form),
        control_room_facts=_ROOM_FILE,
        control_room_stated="imported/mml-only/control-room.csv",
    )
    assert export_configuration(machine, "R1", "1", ["A"]) == by_hand


def test_two_calls_give_the_same_bytes_and_the_facility_is_untouched(machine: Path) -> None:
    before = _tree(machine)
    assert export_configuration(machine, "R1", "1") == export_configuration(machine, "R1", "1")
    assert _tree(machine) == before


def test_the_form_and_the_control_room_facts_are_read_only_when_present(machine: Path) -> None:
    (machine / _ROOM_FILE).unlink()
    (machine / _FORM).unlink()
    files = export_configuration(machine, "R1", "1", ["A"])
    assert json.loads(files["config.json"])["parts"] == ["A"]


def test_a_guard_that_is_present_is_applied(machine: Path) -> None:
    """A guard file under the layout's path reaches the generator: one it cannot
    read as a guard stops the export."""
    guard = machine / _GUARD
    guard.parent.mkdir(parents=True)
    guard.write_text("not,a,guard\n1,2,3\n")
    with pytest.raises(generate.GenerateError, match="min_value and max_value must be numbers"):
        export_configuration(machine, "R1", "1", ["A"])


def test_a_part_with_no_table_is_refused_by_the_table_s_path(machine: Path) -> None:
    (machine / "mml-export" / "ownership" / "R1-1-C.csv").unlink()
    with pytest.raises(generate.GenerateError, match="mml-export/ownership/R1-1-C.csv"):
        export_configuration(machine, "R1", "1")


@pytest.mark.parametrize(
    ("mode", "parts", "match"),
    [
        pytest.param("2", ["A"], "mml-export/ownership/R1-2-A.csv", id="a_mode_with_no_table"),
        pytest.param("1", ["A", "E"], "no part E", id="a_part_the_layer_does_not_have"),
    ],
)
def test_a_mode_or_part_that_is_not_there_is_refused(
    machine: Path, mode: str, parts: list[str], match: str
) -> None:
    with pytest.raises(generate.GenerateError, match=match):
        export_configuration(machine, "R1", mode, parts)


def test_a_value_the_model_does_not_state_stops_the_export(machine: Path) -> None:
    absent = f"{_DECK_FILE}#properties/length"
    _table(machine, "A", [*_A_ROWS, f".AD.Circumference,ring constant,generic,{absent},,,,"])
    with pytest.raises(generate.GenerateError) as stop:
        export_configuration(machine, "R1", "1", ["A"])
    assert ".AD.Circumference" in str(stop.value)
    assert absent in str(stop.value)


# ── Inputs keyed by ring and mode ─────────────────────────────────────────────

_UNKEYED = sorted(KEYED_INPUTS)


def _room(owners: bytes) -> list[str]:
    """The fact paths of the control-room owner rows."""
    lines = [line for line in owners.decode().splitlines() if not line.startswith("#")]
    return [line.split(",")[2] for line in lines[1:]]


def test_the_keyed_inputs_are_named_by_their_logical_path() -> None:
    assert KEYED_INPUTS == {
        "imported/mml-only/control-room.csv": "imported/mml-only/{ring}-{mode}-control-room.csv",
        "imported/mml-only/form.csv": "imported/mml-only/{ring}-{mode}-form.csv",
        "mml-export/protection/owner-log.csv": "mml-export/protection/{ring}-{mode}-owner-log.csv",
    }


def test_the_inputs_of_the_ring_and_mode_asked_are_read(machine: Path) -> None:
    """The form and the control-room facts are those keyed by the ring and mode
    asked; those of another ring are not read."""
    keyed = export_configuration(machine, "R1", "1", ["A"])
    (machine / _ROOM_FILE).unlink()
    (machine / _FORM).unlink()
    bare = export_configuration(machine, "R1", "1", ["A"])
    assert keyed["AD.json"] != bare["AD.json"]  # the form's unit
    assert keyed["control-room.json"] != bare["control-room.json"]
    only = machine / "imported" / "mml-only"
    (only / "R2-1-form.csv").write_text("path,fact,value\n.AD.Energy,unit,GeV from eV\n")
    (only / "R2-1-control-room.csv").write_text(_ROOM)
    (only / "R1-2-form.csv").write_text("path,fact,value\n.AD.Energy,unit,GeV from eV\n")
    assert export_configuration(machine, "R1", "1", ["A"]) == bare


def test_a_missing_keyed_input_is_not_read(machine: Path) -> None:
    """With no keyed form, guard or control-room facts the export is the generator's
    without them."""
    (machine / _ROOM_FILE).unlink()
    (machine / _FORM).unlink()
    by_hand = generate.export(
        machine,
        {"A": machine / "mml-export" / "ownership" / "R1-1-A.csv"},
        lattice=lattice.hook(None),
    )
    assert export_configuration(machine, "R1", "1", ["A"]) == by_hand


@pytest.mark.parametrize("unkeyed", _UNKEYED)
@pytest.mark.parametrize("beside_keyed", [False, True], ids=["alone", "beside-keyed"])
def test_an_unkeyed_input_is_refused(machine: Path, unkeyed: str, beside_keyed: bool) -> None:
    """An input under its unkeyed name is the input of no ring: it is refused, named,
    whether or not the keyed inputs are there too."""
    if not beside_keyed:
        (machine / _ROOM_FILE).unlink()
        (machine / _FORM).unlink()
    path = machine / unkeyed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("path,fact,value\n")
    with pytest.raises(generate.GenerateError, match=unkeyed):
        export_configuration(machine, "R1", "1", ["A"])
    with pytest.raises(generate.GenerateError, match=unkeyed):
        export_configuration(machine, "R1", "1", ["C"])


def test_a_keyed_guard_of_another_ring_is_not_applied(machine: Path) -> None:
    guard = machine / "mml-export" / "protection" / "R2-1-owner-log.csv"
    guard.parent.mkdir(parents=True)
    guard.write_text("not,a,guard\n1,2,3\n")
    export_configuration(machine, "R1", "1", ["A"])
    (machine / _GUARD).write_text("not,a,guard\n1,2,3\n")
    with pytest.raises(generate.GenerateError):
        export_configuration(machine, "R1", "1", ["A"])


def test_the_fact_paths_state_the_logical_path_and_resolve_for_two_rings(machine: Path) -> None:
    """The control-room owner rows of two rings state the same logical file; the
    resolver gives each ring's keyed file, and the fact resolves there to that
    ring's value."""
    _table(machine, "A", _A_ROWS, ring="R2")
    other = "path,kind,matlab_class,size,value,source\n.AD.Directory,directory,char,1x4,/elt,s\n"
    (machine / "imported" / "mml-only" / "R2-1-control-room.csv").write_text(other)
    model = generate.Model(machine)
    for ring, value in (("R1", "/data"), ("R2", "/elt")):
        files = export_configuration(machine, ring, "1", ["A"])
        (fact,) = _room(files["owners-control-room.csv"])
        assert fact == "imported/mml-only/control-room.csv#path=.AD.Directory/value"
        resolved = keyed_path(fact, ring, "1")
        assert resolved == (f"imported/mml-only/{ring}-1-control-room.csv#path=.AD.Directory/value")
        assert model.resolve(resolved) == [value]


def test_the_resolver_leaves_every_other_path_alone() -> None:
    fact = "imported/mml-only/names.csv#path=.AD.Machine/value"
    assert keyed_path(fact, "R1", "1") == fact
    assert keyed_path("imported/mml-only/form.csv", "R2", "7") == (
        "imported/mml-only/R2-7-form.csv"
    )
    assert keyed_path("mml-export/protection/owner-log.csv#0/value", "R1", "1") == (
        "mml-export/protection/R1-1-owner-log.csv#0/value"
    )
