"""The MATLAB stage writer and read helper, held by their self-test fixture.

``fixtures/mml_generated/`` holds what the MATLAB self-test
(``fixtures/mml_generated/mml_generated_selftest.m``) wrote: the result of each
check (``selftest.txt``) and the SHA-256 of each source the fixture depends on
(``sources.sha256``). The self-test writes data files from their typed records
and records them back equal, installs a fixture output, and reads through
``mmlgen_value`` from a function and a script in both forms.

These tests hold that fixture without MATLAB: every check passed and every
required check was made, and the listed sources are the sources in this tree,
or the fixture is stale and the self-test must be run again.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

#: The fixture folder.
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mml_generated"

#: The package root, which the paths in ``sources.sha256`` are relative to.
PACKAGE = Path(__file__).resolve().parents[2]

#: The four MATLAB files of the install step.
GENERATED_DIR = "src/osprey_facility/layers/mml/matlab/generated"
INSTALL_FILES = (
    "mml_generated_install.m",
    "mml_generated_path.m",
    "mml_write_datafile.m",
    "mmlgen_value.m",
)

REQUIRED_SOURCES = {f"{GENERATED_DIR}/{name}" for name in INSTALL_FILES} | {
    f"tests/osprey_facility_tests/fixtures/mml_generated/{name}"
    for name in (
        "mml_generated_selftest.m",
        "mmlgen_fixture_function.m",
        "mmlgen_fixture_script.m",
    )
}

REQUIRED_CHECKS = [
    *(
        f"round trip {name}"
        for name in (
            "v7_classes",
            "v6_classes",
            "v73_classes",
            "v4_matrix",
            "global",
            "old_object",
            "ascii",
        )
    ),
    "a partial record writes only the variables it holds",
    "a value that is not a data-file record is refused",
    "install writes every data file and stage file, sorted",
    "an installed MAT file is the recorded one",
    "an installed ASCII file is the recorded one",
    "a stage file holds the table",
    "install refuses to overwrite a file",
    "the path step puts install/ first",
    "the path step puts mmlgen/ on the path",
    "a function and its local function read in both forms",
    "a script reads in both forms",
    "the site-read log is complete",
    "an unknown site is refused",
    "an unknown stem is refused",
]

STALE = "fixture is stale, re-run the self-test (mml_generated_selftest.m)"


def _fixture_file(name: str) -> Path:
    path = FIXTURE / name
    assert path.is_file(), f"{name} is missing: {STALE}"
    return path


@pytest.fixture(scope="module")
def sources() -> dict[str, str]:
    listed: dict[str, str] = {}
    for line in _fixture_file("sources.sha256").read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
        assert match, f"sources.sha256 has a line that is not '<sha256>  <path>': {line!r}"
        listed[match.group(2)] = match.group(1)
    return listed


@pytest.fixture(scope="module")
def checks() -> tuple[list[str], list[str], dict[str, str]]:
    passed: list[str] = []
    failed: list[str] = []
    keys: dict[str, str] = {}
    for line in _fixture_file("selftest.txt").read_text(encoding="ascii").splitlines():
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


class TestTheInstallFiles:
    def test_the_four_files_are_in_the_generated_folder(self):
        on_disk = sorted(p.name for p in (PACKAGE / GENERATED_DIR).glob("*.m"))
        assert on_disk == sorted(INSTALL_FILES)


class TestTheSelfTest:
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
            _fixture_file(name).read_text(encoding="ascii")
            for name in ("selftest.txt", "sources.sha256")
        )
        assert not re.search(r"(^|[\s\"])/(home|Users|tmp|remote)/", text, re.M)


class TestStaleness:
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
