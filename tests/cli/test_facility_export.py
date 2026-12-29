"""``osprey facility export mml``: a Middle Layer configuration, from the model.

Each case copies one initialised hello-world repo and writes a small made-up model into
its ``facility/``: a deck, the facts only the Middle Layer has, a form and the
ownership table of one ring, mode and part. The generator itself is proved in
``packages/osprey-facility/tests/osprey_facility_tests/test_mml_generate.py``;
these cases prove the command: where it reads, what it writes, and how it stops.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli.main import cli
from osprey_facility.layers.mml import generate as gen
from osprey_facility.layers.mml import record
from tests._builds import init_project

_TABLE_HEAD = "value_path,class,owner,fact_path,held,derived_from,reason,source\n"

_ROWS = [
    ".AD.Energy,ring constant,generic,simulation/decks/ring.json#properties/energy,,,,",
    ".AD.Machine,machine name,ml-only,imported/mml-only/names.csv#path=.AD.Machine/value,,,,",
    ".L{1}.FamName,element name,ml-only,imported/mml-only/names.csv#path=.L{1}.FamName/value,,,,",
    ".L{1}.Length,lattice element,generic,simulation/decks/ring.json#elements/0/Length,,,,",
    ".L{1}.Energy,ring constant,generic,simulation/decks/ring.json#properties/energy,,.AD.Energy,,",
    ".L{2}.FamName,element name,ml-only,imported/mml-only/names.csv#path=.L{2}.FamName/value,,,,",
    ".L{2}.PassMethod,pass method,generic,simulation/decks/ring.json#elements/1/PassMethod,,,,",
    ".L{2}.Length,lattice element,generic,simulation/decks/ring.json#elements/1/Length,,,,",
    ".L{2}.PolynomB,lattice element,generic,simulation/decks/ring.json#elements/1/PolynomB,,,,",
]

_FORM = [".AD.Energy,unit,GeV from eV", ".L{2},fields,FamName;Length;PassMethod;PolynomB"]

_DECK = {
    "elements": [
        {"FamName": "D_1", "Length": 1.5, "PassMethod": "DriftPass"},
        {
            "FamName": "S_1",
            "Length": 0.2,
            "PassMethod": "StrMPoleSymplectic4Pass",
            "PolynomB": [0.0, 0.0, -3.0],
        },
    ],
    "properties": {"energy": 1056694953.044},
}

_NAMES = (
    "path,kind,matlab_class,size,value,source\n"
    ".AD.Machine,machine name,char,1x4,RING,s\n"
    ".L{1}.FamName,element name,char,1x1,D,s\n"
    ".L{2}.FamName,element name,char,1x2,SX,s\n"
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
_B_ROWS = [
    "data/one.mat#,data file,generic,held/one.json#,held,,,",
    "data/one.mat#E,ring constant,generic,simulation/decks/ring.json#properties/energy,,,,",
]
_C_ROWS = [
    "first.s1,machine name,ml-only,imported/mml-only/names.csv#path=.AD.Machine/value,,,,",
]
_D_ROWS = [
    "set.s4c9,channel name,ml-only,imported/mml-only/names.csv#path=.AD.Machine/value,,,,",
    "set.s4c2,set-up value,generic,simulation/decks/ring.json#elements/1/Length,,,,",
]
#: The install files of a configuration without part D, and those part D adds.
_INSTALL = {
    "install/mml_generated_install.m",
    "install/mml_generated_path.m",
    "install/mml_write_datafile.m",
    "install/mmlgen_value.m",
}
_INSTALL_D = {
    "install/mml_generated_install_base.m",
    "install/mml_generated_writes.m",
    "install/mmlgen_load.m",
}


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A hello-world repo, initialised once for this module and never edited."""
    return init_project(tmp_path_factory.mktemp("export"), "hello-world", "demo")


def _facility(repo: Path) -> Path:
    return repo / repo_layout.entry("facility").path


def _model(facility: Path, rows: list[str]) -> None:
    """Write the made-up model of ring ``R1``, mode ``1``, part A."""
    (facility / "simulation" / "decks").mkdir(parents=True, exist_ok=True)
    (facility / "simulation" / "decks" / "ring.json").write_text(json.dumps(_DECK))
    only = facility / "imported" / "mml-only"
    only.mkdir(parents=True, exist_ok=True)
    (only / "names.csv").write_text(_NAMES)
    (only / "R1-1-form.csv").write_text("path,fact,value\n" + "".join(f"{f}\n" for f in _FORM))
    (only / "R1-1-control-room.csv").write_text(_ROOM)
    ownership = facility / "mml-export" / "ownership"
    ownership.mkdir(parents=True, exist_ok=True)
    (ownership / "R1-1-A.csv").write_text(_TABLE_HEAD + "".join(f"{r}\n" for r in rows))


def _records(facility: Path) -> None:
    """Add the held data file and the tables of parts B, C and D."""
    held = facility / "held"
    held.mkdir(parents=True, exist_ok=True)
    (held / "one.json").write_bytes(record.dumps(_HELD))
    ownership = facility / "mml-export" / "ownership"
    (ownership / "R1-1-B.csv").write_text(_TABLE_HEAD + "".join(f"{r}\n" for r in _B_ROWS))
    (ownership / "R1-1-C.csv").write_text(_TABLE_HEAD + "".join(f"{r}\n" for r in _C_ROWS))
    (ownership / "R1-1-D.csv").write_text(_TABLE_HEAD + "".join(f"{r}\n" for r in _D_ROWS))


@pytest.fixture
def repo(initialised: Path, tmp_path: Path) -> Path:
    """A copy of the initialised repo holding the made-up model."""
    copy = tmp_path / initialised.name
    shutil.copytree(initialised, copy, symlinks=True)
    _model(_facility(copy), _ROWS)
    return copy


def _export(
    repo: Path,
    out: Path,
    *extra: str,
    ring: str = "R1",
    mode: str = "1",
    parts: tuple[str, ...] = ("A",),
) -> Result:
    args = ["facility", "export", "mml", "--repo", str(repo), "--ring", ring, "--mode", mode]
    args += [a for p in parts for a in ("--part", p)] + ["--out", str(out), *extra]
    # No MATLAB is on the path: the generator is a pure function of the model.
    return CliRunner().invoke(cli, args, env={"PATH": ""})


def _files(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


def test_two_runs_write_the_same_bytes_for_the_whole_of_part_a(repo: Path, tmp_path: Path) -> None:
    """Two runs on one model write every file of part A, the lattice part included,
    byte for byte the same, with no MATLAB on the path."""
    first, second = tmp_path / "first", tmp_path / "second"
    one = _export(repo, first)
    assert one.exit_code == 0, one.output
    two = _export(repo, second)
    assert two.exit_code == 0, two.output

    files = _files(first)
    assert set(files) == {
        "AD.json",
        "AO.json",
        "L.json",
        "mml_generated_load.m",
        "owners.csv",
        "record.json",
        "control-room.json",
        "owners-control-room.csv",
        "config.json",
    }
    assert files == _files(second)
    install = {f"install/{p.name}": p.read_bytes() for p in (first / "install").iterdir()}
    assert install == gen.install_files()
    manifest = json.loads(files["config.json"])
    assert manifest["parts"] == ["A"]
    assert manifest["control_room"]["values"] == "control-room.json"
    assert "control-room" not in files["mml_generated_load.m"].decode()
    room = list(csv.DictReader(files["owners-control-room.csv"].decode().splitlines()[1:]))
    assert [(r["value_path"], r["status"]) for r in room] == [(".AD.Directory", "stated")]
    assert room[0]["fact_path"] == "imported/mml-only/control-room.csv#path=.AD.Directory/value"
    owners = list(csv.DictReader(files["owners.csv"].decode().splitlines()[1:]))
    assert {row["status"] for row in owners} == {"generated"}
    assert any(row["value_path"] == ".L{2}.PolynomB" for row in owners)
    for name in files:
        assert f"wrote {(first.resolve() / name).as_posix()}" in one.output


def test_the_files_go_to_the_out_folder_only(repo: Path, tmp_path: Path) -> None:
    """The command writes nothing into the facility."""
    facility = _facility(repo)
    before = {p: p.read_bytes() for p in sorted(facility.rglob("*")) if p.is_file()}
    result = _export(repo, tmp_path / "out")
    assert result.exit_code == 0, result.output
    after = {p: p.read_bytes() for p in sorted(facility.rglob("*")) if p.is_file()}
    assert after == before


def test_a_missing_fact_exits_non_zero_and_names_the_fact(repo: Path, tmp_path: Path) -> None:
    """A value the model does not state stops the command; it names the value path
    and its fact path, and writes no file."""
    absent = "simulation/decks/ring.json#properties/length"
    rows = [*_ROWS, f".AD.Circumference,ring constant,generic,{absent},,,,"]
    _model(_facility(repo), rows)
    out = tmp_path / "out"
    result = _export(repo, out)
    assert result.exit_code != 0
    assert ".AD.Circumference" in result.output
    assert absent in result.output
    assert not out.exists() or not any(out.iterdir())


def test_a_ring_and_mode_with_no_table_exits_non_zero(repo: Path, tmp_path: Path) -> None:
    """A ring and mode the facility holds no ownership table for is refused, naming
    the table it looked for."""
    result = _export(repo, tmp_path / "out", mode="2")
    assert result.exit_code != 0
    assert "mml-export/ownership/R1-2-A.csv" in result.output


def test_without_part_every_part_is_written(repo: Path, tmp_path: Path) -> None:
    """With no --part the command writes parts A, B, C and D, the install files and
    the manifest naming the four, twice the same bytes."""
    _records(_facility(repo))
    first, second = tmp_path / "first", tmp_path / "second"
    one = _export(repo, first, parts=())
    assert one.exit_code == 0, one.output
    assert _export(repo, second, parts=()).exit_code == 0

    def tree(folder: Path) -> dict[str, bytes]:
        return {
            p.relative_to(folder).as_posix(): p.read_bytes()
            for p in folder.rglob("*")
            if p.is_file()
        }

    files = tree(first)
    assert files == tree(second)
    assert json.loads(files["config.json"])["parts"] == ["A", "B", "C", "D"]
    assert {"files/data/one.mat.json", "files/SHA256SUMS", "owners-B.csv"} <= set(files)
    assert {"tables/first.json", "owners-C.csv"} <= set(files)
    assert {"writes/set.json", "owners-D.csv"} <= set(files)
    assert {n for n in files if n.startswith("install/")} == _INSTALL | _INSTALL_D
    written = record.loads(files["files/data/one.mat.json"])
    energy = written["variables"]["E"]["value"]
    assert energy == record.numeric(_DECK["properties"]["energy"])


def test_part_d_alone_writes_its_records_in_table_order(repo: Path, tmp_path: Path) -> None:
    """Part D is one record per stem under writes/, a 1x1 struct of the sites in the
    order of the table's rows, its owners beside it, and the manifest names the part."""
    _records(_facility(repo))
    out = tmp_path / "out"
    result = _export(repo, out, parts=("D",))
    assert result.exit_code == 0, result.output
    names = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert names == {"writes/set.json", "owners-D.csv", "config.json"} | _INSTALL | _INSTALL_D
    manifest = json.loads((out / "config.json").read_text())
    assert manifest == {
        "schema": 1,
        "parts": ["D"],
        "install": "install/",
        "install_step": "install/mml_generated_install.m",
        "path_step": "install/mml_generated_path.m",
    }
    written = record.loads((out / "writes" / "set.json").read_bytes())
    assert written.fields == ("s4c9", "s4c2")
    assert written["s4c9"] == record.char("RING")
    assert written["s4c2"] == record.numeric(0.2)
    owners = list(csv.DictReader((out / "owners-D.csv").read_text().splitlines()[1:]))
    assert [(r["value_path"], r["owner"], r["status"]) for r in owners] == [
        ("set.s4c9", "ml-only", "generated"),
        ("set.s4c2", "generic", "generated"),
    ]


def test_the_parts_before_part_d_are_written_as_without_it(repo: Path, tmp_path: Path) -> None:
    """Parts A, B and C alone have the files of a configuration before there was a
    part D, and the same bytes whether the facility states a part D or not; with
    part D each of those files but the manifest and the install step is unchanged,
    and the install step of the three is there under its second name."""
    _records(_facility(repo))
    three, four, bare = tmp_path / "three", tmp_path / "four", tmp_path / "bare"
    assert _export(repo, three, parts=("A", "B", "C")).exit_code == 0
    assert _export(repo, four, parts=()).exit_code == 0
    (_facility(repo) / "mml-export" / "ownership" / "R1-1-D.csv").unlink()
    assert _export(repo, bare, parts=("A", "B", "C")).exit_code == 0

    def tree(folder: Path) -> dict[str, bytes]:
        return {
            p.relative_to(folder).as_posix(): p.read_bytes()
            for p in folder.rglob("*")
            if p.is_file()
        }

    before, with_d = tree(three), tree(four)
    assert before == tree(bare)
    assert {n for n in before if n.startswith("install/")} == _INSTALL
    assert {n: before[n] for n in _INSTALL} == gen.install_files()
    assert not any(n.startswith("writes/") or n == "owners-D.csv" for n in before)
    assert json.loads(before["config.json"])["parts"] == ["A", "B", "C"]
    changed = {n for n in before if with_d[n] != before[n]}
    assert changed == {"config.json", "install/mml_generated_install.m"}
    assert (
        with_d["install/mml_generated_install_base.m"] == before["install/mml_generated_install.m"]
    )


def test_a_missing_fact_of_part_d_writes_no_file(repo: Path, tmp_path: Path) -> None:
    """A value of part D the model does not state stops the command: the value path
    and the fact path are named, and no file of any part is written."""
    _records(_facility(repo))
    absent = "simulation/decks/ring.json#elements/1/Tilt"
    table = _facility(repo) / "mml-export" / "ownership" / "R1-1-D.csv"
    table.write_text(table.read_text() + f"set.s7c3,set-up value,generic,{absent},,,,\n")
    out = tmp_path / "out"
    result = _export(repo, out, parts=())
    assert result.exit_code == 1
    assert "set.s7c3" in result.output and absent in result.output
    assert not out.exists() or not any(out.iterdir())


def test_part_b_alone_writes_its_records_and_no_part_a(repo: Path, tmp_path: Path) -> None:
    _records(_facility(repo))
    out = tmp_path / "out"
    result = _export(repo, out, parts=("B",))
    assert result.exit_code == 0, result.output
    names = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert "AO.json" not in names and "control-room.json" not in names
    assert json.loads((out / "config.json").read_text())["parts"] == ["B"]
    sums = (out / "files" / "SHA256SUMS").read_text().split()
    assert sums[1] == "data/one.mat.json"


def test_rows_of_no_value_are_counted_in_the_report(repo: Path, tmp_path: Path) -> None:
    """A not-measured row and a function file with no site write nothing, and the
    report counts them by part and kind, so none disappears silently."""
    facility = _facility(repo)
    _records(facility)
    head = _TABLE_HEAD.rstrip("\n") + ",item_status,stand_in\n"
    ownership = facility / "mml-export" / "ownership"
    b_rows = [f"{r},design," for r in _B_ROWS]
    b_rows += ["data/two.mat#,data file,generic,,,,,,not-measured,"]
    (ownership / "R1-1-B.csv").write_text(head + "".join(f"{r}\n" for r in b_rows))
    c_rows = [f"{r},design," for r in _C_ROWS] + ["dir/f.m,function file,ml-only,,,,,,design,"]
    (ownership / "R1-1-C.csv").write_text(head + "".join(f"{r}\n" for r in c_rows))
    out = tmp_path / "out"
    result = _export(repo, out, parts=("B", "C"))
    assert result.exit_code == 0, result.output
    assert not (out / "files" / "data" / "two.mat.json").exists()
    assert "part B: 1 row(s) hold no value (not-measured 1)" in result.output
    assert "part C: 1 row(s) hold no value (function file 1)" in result.output


def test_an_unknown_part_is_a_usage_error(repo: Path, tmp_path: Path) -> None:
    """The parts are a fixed choice; any other is a usage error."""
    args = ["facility", "export", "mml", "--repo", str(repo), "--ring", "R1", "--mode", "1"]
    result = CliRunner().invoke(cli, [*args, "--part", "Z", "--out", str(tmp_path / "out")])
    assert result.exit_code == 2
    assert "--part" in result.output


def test_a_part_with_no_table_exits_non_zero(repo: Path, tmp_path: Path) -> None:
    result = _export(repo, tmp_path / "out", parts=("C",))
    assert result.exit_code != 0
    assert "mml-export/ownership/R1-1-C.csv" in result.output


@pytest.mark.parametrize(
    "unkeyed",
    [
        "imported/mml-only/form.csv",
        "imported/mml-only/control-room.csv",
        "mml-export/protection/owner-log.csv",
    ],
)
def test_an_unkeyed_input_exits_non_zero_and_names_it(
    repo: Path, tmp_path: Path, unkeyed: str
) -> None:
    """An input under its unkeyed name, beside the keyed ones, is the input of no
    ring: the command names it and writes no file."""
    path = _facility(repo) / unkeyed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("path,fact,value\n")
    out = tmp_path / "out"
    result = _export(repo, out)
    assert result.exit_code == 1
    assert unkeyed in result.output
    assert not out.exists() or not any(out.iterdir())
