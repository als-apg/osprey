"""Read what a MATLAB self-test left in its fixture folder.

Every self-test under ``fixtures/`` writes the same two files beside its records:
``sources.sha256``, the SHA-256 of each source file the fixture depends on, and
``selftest.txt``, the result of each check it made. The tests of a fixture read
both here, so a file that is missing or malformed fails them all the same way.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from osprey_facility_tests._harness._paths import PACKAGE_ROOT

_SOURCE_LINE = re.compile(r"([0-9a-f]{64})  (\S+)")
_HOST_PATH = re.compile(r"(?:^|[\s\"])/(?:home|Users|tmp|remote)/", re.M)


def listed_sources(fixture: Path) -> dict[str, str]:
    """The listed sources: path from the package root -> SHA-256."""
    listed: dict[str, str] = {}
    for line in _lines(fixture, "sources.sha256"):
        match = _SOURCE_LINE.fullmatch(line)
        assert match, f"sources.sha256 has a line that is not '<sha256>  <path>': {line!r}"
        listed[match.group(2)] = match.group(1)
    return listed


def stale_sources(listed: dict[str, str]) -> list[str]:
    """The listed sources that are gone from this tree or differ in it."""
    return [
        path
        for path, digest in listed.items()
        if not (PACKAGE_ROOT / path).is_file()
        or hashlib.sha256((PACKAGE_ROOT / path).read_bytes()).hexdigest() != digest
    ]


def report(fixture: Path) -> tuple[list[str], list[str], dict[str, str]]:
    """The self-test's report: passed checks, failed checks, and its key lines."""
    passed: list[str] = []
    failed: list[str] = []
    keys: dict[str, str] = {}
    for line in _lines(fixture, "selftest.txt"):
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


def host_paths(text: str) -> list[str]:
    """The starts of the absolute paths of a host in *text*."""
    return _HOST_PATH.findall(text)


def _lines(fixture: Path, name: str) -> list[str]:
    path = fixture / name
    assert path.is_file(), f"{fixture.name}/{name} is missing, re-run the self-test"
    return path.read_text(encoding="ascii").splitlines()
