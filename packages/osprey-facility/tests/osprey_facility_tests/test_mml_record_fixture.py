"""The MATLAB writer of the typed record writes the codec's bytes.

``fixtures/mml_record/`` holds what the MATLAB self-test
(``fixtures/mml_record/mml_record_selftest.m``) wrote: the value set of the
codec's tests written by the MATLAB writer (``value_set.json``), the result of
each check the self-test made after reading it back with the MATLAB reader
(``selftest.txt``), and the SHA-256 of each source file the fixture depends on
(``sources.sha256``). It also holds a record of many lists the MATLAB writer
wrote after the MATLAB reader had read it (``many_lists.json``), and, in
``selftest.txt``, what the reader said to each text of a set that is in
another form than the canonical one.

These tests hold that fixture without MATLAB:

- ``value_set.json`` is byte-equal to :func:`record.dumps` of the same values,
  built here from the codec tests' :data:`VALUE_SET`, never from the fixture;
- ``many_lists.json`` is byte-equal to :func:`record.dumps` of the same value,
  built here, and the self-test read it back equal and wrote it the same, so
  what the reader makes of a record of many lists is held, whatever way it
  finds where a list ends;
- the reader refused each text of the set with the words and the line number
  stated here;
- the self-test passed every check, and made each check the plan asks for;
- the sources the fixture was made from are the sources in this tree, or the
  fixture is stale and the self-test must be run again.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from osprey_facility.layers.mml import record
from osprey_facility.layers.mml.record import (
    Cell,
    Datetime,
    Numeric,
    Sparse,
    char,
    numeric,
    scalar_struct,
)
from osprey_facility_tests.test_mml_record import VALUE_SET

#: The fixture folder.
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mml_record"

#: The package root, which the paths in ``sources.sha256`` are relative to.
PACKAGE = Path(__file__).resolve().parents[2]

#: The MATLAB writer and reader.
RECORD_DIR = "src/osprey_facility/layers/mml/matlab/record"

#: The files the fixture must list: the writer, the reader and the self-test.
REQUIRED_SOURCES = {
    f"{RECORD_DIR}/{name}"
    for name in (
        "mml_record_credential.m",
        "mml_record_dumps.m",
        "mml_record_loads.m",
        "mml_record_read.m",
        "mml_record_write.m",
        "private/record_emit.m",
        "private/record_entry.m",
        "private/record_handle.m",
        "private/record_hex.m",
        "private/record_ints.m",
        "private/record_list.m",
        "private/record_object.m",
        "private/record_old_object.m",
        "private/record_parse.m",
        "private/record_text.m",
        "private/record_texts.m",
        "private/record_true.m",
        "private/record_unhex.m",
        "private/record_value.m",
    )
} | {
    "tests/osprey_facility_tests/fixtures/mml_record/mml_record_selftest.m",
    "tests/osprey_facility_tests/fixtures/mml_record/@AccObj/AccObj.m",
}

#: The values of VALUE_SET that cannot exist in MATLAB, as the self-test writes
#: them instead (its help text says why). Everything else is VALUE_SET itself.
MATLAB_FORM = {
    # MATLAB never stores a zero in a sparse array: the stored -0 at (1,3)
    # becomes the smallest negative subnormal, which keeps a sign-bit probe.
    "sparse_double": Sparse(
        "double",
        (3, 4),
        (2, 1, 3),
        (1, 3, 3),
        (0x4014000000000000, 0x8000000000000001, 0x401C000000000000),
    ),
    # A datetime always has a display format.
    "datetime_empty": Datetime((0, 0), "dd-MMM-uuuu HH:mm:ss", "", (), ()),
}

#: The checks the self-test must have made (test obligation R2-CF-5): isequaln
#: per value, and class, shape, field order, -0, NaN payload, handle versus name,
#: integer classes and empties.
REQUIRED_CHECKS = (
    [f"isequaln {name}" for name in VALUE_SET]
    + [f"class {name}" for name in VALUE_SET]
    + [f"shape {name}" for name in VALUE_SET]
    + [
        "the record keeps the order of the values",
        "field order of a struct",
        "field order of a struct array",
        "field order of an object",
        "-0 double",
        "-0 single",
        "NaN payloads double",
        "NaN payloads single",
        "a handle reads back as a function handle",
        "a name reads back as a char",
        "the credential marker",
        "the read value writes the same bytes",
        "an unlisted class is refused",
        "a record of many lists reads back equal",
        "a record of many lists writes the same bytes",
    ]
    + [
        f"integer class {c}"
        for c in ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64")
    ]
    + [
        f"empty {name}"
        for name in (
            "char_empty_0x0",
            "char_empty_1x0",
            "char_empty_3x0",
            "string_empty",
            "struct_empty",
            "cell_empty",
            "sparse_empty",
            "datetime_empty",
        )
    ]
)

#: The items of the record of many lists.
MANY = 60

#: What the reader says to each text in another form, by the text's name in the
#: self-test: the error's identifier and its message. The line is the one the
#: reader stops at. The last but three is read as a list by the parser, since
#: only its first line is out of place, and refused as no record after it.
_FORMAT = "mml_record:format line {} of the record {}"
REFUSALS = {
    "a list never closed": _FORMAT.format(1, "opens a list that is never closed"),
    "a nested list never closed": _FORMAT.format(2, "opens a list that is never closed"),
    "a list closed by a brace": _FORMAT.format(3, 'should close with "]"'),
    "a list closed above its level": _FORMAT.format(4, 'should close with "]"'),
    "a list in an object in a list closed above its level": _FORMAT.format(
        5, 'should close with "]"'
    ),
    "an item indented too deep": _FORMAT.format(2, "is not indented as a list item"),
    "an item indented too deep after a list": _FORMAT.format(5, "is not indented as a list item"),
    "an empty list on two lines": _FORMAT.format(
        2, "closes an empty container, which is written on one line"
    ),
    "a missing comma in a list of strings": _FORMAT.format(3, "has the separators out of place"),
    "a comma after the last string": _FORMAT.format(3, "has the separators out of place"),
    "a missing comma between two lists": _FORMAT.format(7, "has the separators out of place"),
    "a line after the document": _FORMAT.format(4, "follows the end of the document"),
    "a comma after the document": _FORMAT.format(3, 'ends the document with ","'),
    "an indented first line never closed": _FORMAT.format(1, "opens a list that is never closed"),
    "an indented first line with a deep item": _FORMAT.format(2, "is not indented as a list item"),
    "an indented first line closed at the margin": (
        "mml_record:format a record is an object with the keys record and value"
    ),
    "an empty line in a list": _FORMAT.format(2, "is empty"),
    "a string in a list that is not closed": _FORMAT.format(2, "holds a string that is not closed"),
    "a number with a leading zero in a list": _FORMAT.format(2, "holds no value of the record"),
}
#: The self-test checks that each of them was refused.
REQUIRED_CHECKS += [f"refused {name}" for name in REFUSALS]

STALE = "fixture is stale, re-run the self-test"


def _many_lists() -> record.Value:
    """The record of many lists, as the self-test builds it."""
    items = []
    for n in range(1, MANY + 1):
        matrix = [[n, n + 2, n + 4], [n + 1, n + 3, n + 5]]
        parts = Cell((1, 3), (char(f"p{n}"), Numeric("uint16", (1, 1), (n,)), Cell((0, 0), ())))
        items.append(
            scalar_struct(
                {
                    "Name": char(f"item-{n:03d}"),
                    "M": numeric(np.array(matrix, dtype=float)),
                    "Parts": parts,
                }
            )
        )
    return Cell((1, MANY), tuple(items))


def _expected_values() -> dict[str, record.Value]:
    return {name: MATLAB_FORM.get(name, value) for name, value in VALUE_SET.items()}


@pytest.fixture(scope="module")
def sources() -> dict[str, str]:
    """The listed sources: path in the package -> SHA-256."""
    listed: dict[str, str] = {}
    for line in (FIXTURE / "sources.sha256").read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
        assert match, f"sources.sha256 has a line that is not '<sha256>  <path>': {line!r}"
        listed[match.group(2)] = match.group(1)
    return listed


@pytest.fixture(scope="module")
def checks() -> tuple[list[str], list[str], dict[str, str]]:
    """The self-test report: passed checks, failed checks, and its key lines."""
    passed: list[str] = []
    failed: list[str] = []
    keys: dict[str, str] = {}
    for line in (FIXTURE / "selftest.txt").read_text(encoding="ascii").splitlines():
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


class TestTheBytes:
    def test_the_matlab_writer_writes_the_codecs_bytes(self):
        """The fixture is dumps() of the value set, byte for byte."""
        expected = record.dumps(scalar_struct(_expected_values()))
        actual = (FIXTURE / "value_set.json").read_bytes()
        if actual != expected:
            differences = record.compare(scalar_struct(_expected_values()), record.loads(actual))
            shown = "; ".join(f"{d.path}: {d.what}" for d in differences[:10])
            pytest.fail(f"the MATLAB record differs from the codec's bytes: {shown or 'layout'}")

    def test_the_fixture_reads_back_as_the_value_set(self):
        value = record.read(FIXTURE / "value_set.json")
        assert record.compare(scalar_struct(_expected_values()), value) == []

    def test_only_the_values_matlab_cannot_hold_are_replaced(self):
        assert set(MATLAB_FORM) <= set(VALUE_SET)
        for name, value in MATLAB_FORM.items():
            assert value != VALUE_SET[name], f"{name} is listed as replaced but is the same"
            assert type(value) is type(VALUE_SET[name])
            assert value.size == VALUE_SET[name].size

    def test_the_record_of_many_lists_is_the_codecs_bytes(self):
        """What the writer wrote from the reader's value is dumps() of the value built here."""
        expected = record.dumps(_many_lists())
        actual = (FIXTURE / "many_lists.json").read_bytes()
        if actual != expected:
            differences = record.compare(_many_lists(), record.loads(actual))
            shown = "; ".join(f"{d.path}: {d.what}" for d in differences[:10])
            pytest.fail(f"the record of many lists differs: {shown or 'layout'}")

    def test_the_record_of_many_lists_holds_many_lists(self):
        text = (FIXTURE / "many_lists.json").read_text(encoding="ascii")
        opened = sum(line.endswith("[") for line in text.splitlines())
        assert opened > 10 * MANY

    def test_the_fixture_names_no_host_path(self):
        text = "".join(
            (FIXTURE / name).read_text(encoding="ascii")
            for name in ("value_set.json", "many_lists.json", "selftest.txt", "sources.sha256")
        )
        assert not re.search(r"(^|[\s\"])/(home|Users|tmp|remote)/", text, re.M)


class TestTheSelfTest:
    def test_every_check_passed(self, checks):
        passed, failed, keys = checks
        assert failed == []
        assert keys.get("failed") == "0"
        assert keys.get("checks") == str(len(passed))

    def test_every_required_check_was_made(self, checks):
        passed, _, _ = checks
        missing = [c for c in REQUIRED_CHECKS if c not in passed]
        assert missing == []

    def test_the_reader_refused_each_text_with_its_words_and_line(self, checks):
        """A change of how the reader finds a list's end changes no refusal."""
        _, _, keys = checks
        said = {
            key[len("refusal ") :]: value
            for key, value in keys.items()
            if key.startswith("refusal ")
        }
        assert said == REFUSALS

    def test_the_report_names_the_matlab_release(self, checks):
        _, _, keys = checks
        assert re.search(r"\(R\d{4}[ab]\)", keys.get("matlab", ""))


class TestStaleness:
    def test_the_fixture_lists_every_source_of_the_writer_and_reader(self, sources):
        assert REQUIRED_SOURCES <= set(sources)

    def test_every_matlab_file_of_the_writer_and_reader_is_listed(self, sources):
        """A helper added to the record folder's private/ changes what the writer does."""
        private = PACKAGE / RECORD_DIR / "private"
        on_disk = {f"{RECORD_DIR}/private/{p.name}" for p in private.glob("record_*.m")}
        assert on_disk <= set(sources), STALE

    def test_each_listed_source_is_unchanged(self, sources):
        stale = []
        for path, digest in sources.items():
            file = PACKAGE / path
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                stale.append(path)
        assert not stale, f"{STALE}: {', '.join(stale)}"
