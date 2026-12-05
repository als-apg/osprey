"""The install files of a configuration with write files, held by their self-test.

``fixtures/mml_generated_writes/`` holds the MATLAB self-test
(``mml_generated_writes_selftest.m``) of the three files under
``matlab/generated/writes/`` and, once a MATLAB run has recorded them, what it
wrote: the result of each check (``selftest.txt``) and the SHA-256 of each source
the fixture depends on (``sources.sha256``).

The self-test is written; its run is not recorded yet. Until the two files are
here, the tests of the record are skipped with that reason, and the tests of the
script hold what they can without MATLAB: the script names every required check,
and it lists every source. With the record here, these tests hold it as the other
fixtures are held: every check passed, every required check was made, and the
listed sources are the sources in this tree, or the fixture is stale.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

#: The fixture folder.
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mml_generated_writes"
SELFTEST = "mml_generated_writes_selftest.m"

#: The package root, which the paths in ``sources.sha256`` are relative to.
PACKAGE = Path(__file__).resolve().parents[2]

GENERATED_DIR = "src/osprey_facility/layers/mml/matlab/generated"
WRITES_FILES = ("mml_generated_install.m", "mml_generated_writes.m", "mmlgen_load.m")

REQUIRED_SOURCES = (
    {f"{GENERATED_DIR}/writes/{name}" for name in WRITES_FILES}
    | {
        f"{GENERATED_DIR}/{name}"
        for name in (
            "mml_generated_install.m",
            "mml_generated_path.m",
            "mml_write_datafile.m",
            "mmlgen_value.m",
        )
    }
    | {f"tests/osprey_facility_tests/fixtures/mml_generated_writes/{SELFTEST}"}
)

REQUIRED_CHECKS = [
    "the step of the other parts runs under its second name",
    "install writes every data, stage and write file",
    "every returned path is a file",
    "a stage file holds the table",
    "a write file holds its sites in the record's order",
    "a packed write file is installed",
    "install refuses to overwrite a file",
    "the write-file step alone writes the write files, sorted",
    "a stem of a stage file and a write file is refused",
    "a refused stem writes no file",
    "install refuses a stem under tables/ and writes/",
    "a write file that is no 1x1 struct is refused",
    "a name that is no stem is refused",
    "with no folder writes/ nothing is written",
    "the load statement runs the loader of the named folder",
    "the load statement leaves the folder off the path",
    "the load statement appends its call marker to the site-read log",
    "a folder with no loader is refused",
    "no named folder is refused",
]

STALE = f"fixture is stale, re-run the self-test ({SELFTEST})"
NOT_RECORDED = f"the write-file install self-test is not recorded yet: run {SELFTEST}"


def _recorded() -> bool:
    return (FIXTURE / "selftest.txt").is_file() and (FIXTURE / "sources.sha256").is_file()


class TestTheScript:
    """Held without MATLAB, recorded or not."""

    @pytest.fixture(scope="class")
    def script(self) -> str:
        return (FIXTURE / SELFTEST).read_text(encoding="ascii")

    def test_the_three_files_are_in_the_writes_folder(self):
        on_disk = sorted(p.name for p in (PACKAGE / GENERATED_DIR / "writes").glob("*.m"))
        assert on_disk == sorted(WRITES_FILES)

    def test_the_script_names_every_required_check(self, script):
        named = [c for c in REQUIRED_CHECKS if f"'{c.replace(chr(39), chr(39) * 2)}'" in script]
        assert named == REQUIRED_CHECKS

    def test_the_script_makes_no_other_check(self, script):
        made = re.findall(r"^\s*(?:check|refused)\('((?:[^']|'')*)'", script, re.M)
        assert sorted({m.replace("''", "'") for m in made}) == sorted(REQUIRED_CHECKS)

    def test_the_script_lists_every_source(self, script):
        for path in REQUIRED_SOURCES:
            assert Path(path).name in script, path
        assert "/writes/" in script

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
        assert REQUIRED_SOURCES <= set(sources)

    def test_each_listed_source_is_unchanged(self, sources):
        stale = [
            path
            for path, digest in sources.items()
            if not (PACKAGE / path).is_file()
            or hashlib.sha256((PACKAGE / path).read_bytes()).hexdigest() != digest
        ]
        assert not stale, f"{STALE}: {', '.join(stale)}"
