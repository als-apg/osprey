"""The lattice-only loader, held by its self-test.

A generated AD may name the lattice-only loader (``generated/lattice/mmlgen_lattice.m``)
as its lattice function (``AD.ATModel``). The Middle Layer reloads its model by
evaluating that name, so the reload installs the configuration's lattice parts and
nothing else: no AO, so every family keeps its mode.

``fixtures/mml_lattice_loader/`` holds the MATLAB self-test
(``mml_lattice_loader_selftest.m``), the configuration it runs on (``config/``: the
lattice loader and lattice record the generator writes) and, once a MATLAB run has
recorded them, what it wrote: the result of each check (``selftest.txt``) and the
SHA-256 of each source the fixture depends on (``sources.sha256``).

Held without MATLAB: ``config/`` is what the generator writes, the script names
every required check, and it lists every source. With the record here: every check
passed, every required check was made, and the listed sources are the sources in this
tree, or the fixture is stale.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from osprey_facility.layers.mml import generate as gen
from osprey_facility.layers.mml import record
from osprey_facility.layers.mml.record import Cell, char, numeric

#: The fixture folder.
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mml_lattice_loader"
SELFTEST = "mml_lattice_loader_selftest.m"

#: The package root, which the paths in ``sources.sha256`` are relative to.
PACKAGE = Path(__file__).resolve().parents[2]

GENERATED_DIR = "src/osprey_facility/layers/mml/matlab/generated"
FIXTURE_DIR = "tests/osprey_facility_tests/fixtures/mml_lattice_loader"

REQUIRED_SOURCES = {
    f"{GENERATED_DIR}/lattice/mmlgen_lattice.m",
    f"{FIXTURE_DIR}/config/mml_generated_lattice.m",
    f"{FIXTURE_DIR}/config/THERING.json",
    f"{FIXTURE_DIR}/{SELFTEST}",
}

REQUIRED_CHECKS = [
    "the reload sets THERING from the configuration",
    "the reload leaves every family's mode as it was",
    "the reload leaves the AD as it was",
    "the loader leaves the folder off the path",
    "a folder with no lattice loader is refused",
    "no named folder is refused",
]

STALE = f"fixture is stale, re-run the self-test ({SELFTEST})"
NOT_RECORDED = f"the lattice-only loader self-test is not recorded yet: run {SELFTEST}"


def _element(name: str, length: float, method: str) -> record.Value:
    return record.scalar_struct(
        [("FamName", char(name)), ("Length", numeric(length)), ("PassMethod", char(method))]
    )


def config_files() -> dict[str, bytes]:
    """The configuration the self-test runs on, as the generator writes it: a lattice
    of two elements and the lattice loader of a configuration with that one part."""
    lattice = Cell(
        (2, 1),
        (_element("DRIFT", 1.25, "DriftPass"), _element("BEND", 0.5, "BndMPoleSymplectic4Pass")),
    )
    return {
        "THERING.json": record.dumps(lattice),
        "mml_generated_lattice.m": gen._lattice_loader(("THERING",)).encode("ascii"),
    }


def _recorded() -> bool:
    return (FIXTURE / "selftest.txt").is_file() and (FIXTURE / "sources.sha256").is_file()


class TestTheScript:
    """Held without MATLAB, recorded or not."""

    @pytest.fixture(scope="class")
    def script(self) -> str:
        return (FIXTURE / SELFTEST).read_text(encoding="ascii")

    def test_the_configuration_is_what_the_generator_writes(self):
        on_disk = {p.name: p.read_bytes() for p in (FIXTURE / "config").iterdir()}
        assert on_disk == config_files()

    def test_the_lattice_folder_holds_the_loader_alone(self):
        on_disk = sorted(p.name for p in (PACKAGE / GENERATED_DIR / "lattice").glob("*.m"))
        assert on_disk == [f"{gen.LATTICE_LOADER}.m"]

    def test_the_ad_of_the_script_names_the_loader(self, script):
        assert f"AD.ATModel = '{gen.LATTICE_LOADER}';" in script

    def test_the_script_names_every_required_check(self, script):
        named = [c for c in REQUIRED_CHECKS if f"'{c.replace(chr(39), chr(39) * 2)}'" in script]
        assert named == REQUIRED_CHECKS

    def test_the_script_makes_no_other_check(self, script):
        made = re.findall(r"^\s*(?:check|refused)\('((?:[^']|'')*)'", script, re.M)
        assert sorted({m.replace("''", "'") for m in made}) == sorted(REQUIRED_CHECKS)

    def test_the_script_lists_every_source(self, script):
        for path in REQUIRED_SOURCES:
            assert Path(path).name in script, path

    def test_the_record_is_both_files_or_neither(self):
        present = [n for n in ("selftest.txt", "sources.sha256") if (FIXTURE / n).is_file()]
        assert len(present) in (0, 2), present


class TestTheRecord:
    """The recorded run. Skipped, with the reason, until a MATLAB run is recorded."""

    @pytest.fixture(autouse=True, scope="class")
    def recorded(self):
        if not _recorded():
            pytest.skip(NOT_RECORDED)

    @pytest.fixture(scope="class")
    def sources(self) -> dict[str, str]:
        listed: dict[str, str] = {}
        text = (FIXTURE / "sources.sha256").read_text(encoding="ascii")
        for line in text.splitlines():
            match = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
            assert match, f"sources.sha256 has a line that is not '<sha256>  <path>': {line!r}"
            listed[match.group(2)] = match.group(1)
        return listed

    @pytest.fixture(scope="class")
    def checks(self) -> tuple[list[str], list[str], dict[str, str]]:
        passed: list[str] = []
        failed: list[str] = []
        keys: dict[str, str] = {}
        text = (FIXTURE / "selftest.txt").read_text(encoding="ascii")
        for line in text.splitlines():
            if line.startswith("#"):
                continue
            if line.startswith("pass "):
                passed.append(line[len("pass ") :])
            elif line.startswith("FAIL "):
                failed.append(line[len("FAIL ") :])
            else:
                key, _, value = line.partition(": ")
                keys[key] = value
        return passed, failed, keys

    def test_every_check_passed(self, checks):
        passed, failed, keys = checks
        assert failed == []
        assert keys.get("failed") == "0"
        assert keys.get("checks") == str(len(passed))

    def test_every_required_check_was_made(self, checks):
        passed, _, _ = checks
        assert [c for c in REQUIRED_CHECKS if c not in passed] == []

    def test_the_fixture_names_no_host_path(self):
        text = "".join(
            (FIXTURE / name).read_text(encoding="ascii")
            for name in ("selftest.txt", "sources.sha256")
        )
        assert not re.search(r"(^|[\s\"])/(home|Users|tmp|remote)/", text, re.M)

    def test_the_fixture_lists_every_source(self, sources):
        assert set(sources) == REQUIRED_SOURCES

    def test_each_listed_source_is_unchanged(self, sources):
        stale = [
            path
            for path, digest in sources.items()
            if not (PACKAGE / path).is_file()
            or hashlib.sha256((PACKAGE / path).read_bytes()).hexdigest() != digest
        ]
        assert not stale, f"{STALE}: {', '.join(stale)}"
