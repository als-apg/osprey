"""``osprey facility export mml``: part A of a Middle Layer configuration, from the model.

Each case copies one initialised demo repo and writes a small made-up model into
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


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A demo repo, initialised once for this module and never edited."""
    return init_project(tmp_path_factory.mktemp("export"), "demo", "demo")


def _facility(repo: Path) -> Path:
    return repo / repo_layout.entry("facility").path


def _model(facility: Path, rows: list[str]) -> None:
    """Write the made-up model of ring ``ring``, mode ``1``, part A."""
    (facility / "simulation" / "decks").mkdir(parents=True, exist_ok=True)
    (facility / "simulation" / "decks" / "ring.json").write_text(json.dumps(_DECK))
    only = facility / "imported" / "mml-only"
    only.mkdir(parents=True, exist_ok=True)
    (only / "names.csv").write_text(_NAMES)
    (only / "form.csv").write_text("path,fact,value\n" + "".join(f"{f}\n" for f in _FORM))
    ownership = facility / "mml-export" / "ownership"
    ownership.mkdir(parents=True, exist_ok=True)
    (ownership / "ring-1-A.csv").write_text(_TABLE_HEAD + "".join(f"{r}\n" for r in rows))


@pytest.fixture
def repo(initialised: Path, tmp_path: Path) -> Path:
    """A copy of the initialised repo holding the made-up model."""
    copy = tmp_path / initialised.name
    shutil.copytree(initialised, copy, symlinks=True)
    _model(_facility(copy), _ROWS)
    return copy


def _export(repo: Path, out: Path, *extra: str, ring: str = "ring", mode: str = "1") -> Result:
    args = ["facility", "export", "mml", "--repo", str(repo), "--ring", ring, "--mode", mode]
    args += ["--part", "A", "--out", str(out), *extra]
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
    }
    assert files == _files(second)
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
    assert "mml-export/ownership/ring-2-A.csv" in result.output


def test_only_part_a_is_generated(repo: Path, tmp_path: Path) -> None:
    """Part A is the only part the generator writes; any other part is a usage error."""
    args = ["facility", "export", "mml", "--repo", str(repo), "--ring", "ring", "--mode", "1"]
    result = CliRunner().invoke(cli, [*args, "--part", "B", "--out", str(tmp_path / "out")])
    assert result.exit_code == 2
    assert "--part" in result.output
