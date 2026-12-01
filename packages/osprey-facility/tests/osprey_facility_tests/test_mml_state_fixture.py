"""The three state recorders write the codec's bytes, and mask every secret form.

``fixtures/mml_state/`` holds what the MATLAB self-test
(``fixtures/mml_state/mml_state_selftest.m``) wrote with the recorders of the
record folder (``mml_record_state.m``, ``mml_record_lattice.m``,
``mml_record_datafile.m``):

- ``state.json``: the loaded state of a synthetic AO and AD, globals and root
  application data, some of whose texts hold the secrets of ``mask.json`` plain,
  URL-encoded, in base64 (also of ``user:secret``) and as ``user:secret``;
- ``lattice.json``: a synthetic lattice at a record point;
- ``datafile.json``: a synthetic MAT file holding every recordable class (the
  codec tests' :data:`VALUE_SET`);
- ``partial.json``: a synthetic MAT file holding a table between two recordable
  variables, recorded in part (the table named with its class and cause);
- ``chain/0000-state.json`` ... ``0002-state.json``: the chain records of that
  state and of two changes of it (a global changed and a key added that holds a
  table; AO changed in both places and a global gone);
- ``omitted.json``: the whole record of the state with the table key, which is
  left out and named;
- ``selftest.txt``: the result of each check the self-test made;
- ``sources.sha256``: the SHA-256 of each source file the fixture depends on.

These tests hold that fixture without MATLAB:

- each record is byte-equal to :func:`record.dumps` (or, for the chain,
  :func:`state.dumps_chain`) of the expected value, built
  here from the self-test's inputs, never from the fixture (only the recording
  date is taken from the fixture, after its form is checked);
- no form of a secret of ``mask.json`` is left in any record;
- the self-test passed every check, and made each check the plan asks for;
- the sources the fixture was made from are the sources in this tree, or the
  fixture is stale and the self-test must be run again.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest

from osprey_facility.layers.mml import record, state
from osprey_facility.layers.mml.record import (
    Cell,
    Char,
    Credential,
    Datetime,
    Handle,
    Map,
    Numeric,
    Object,
    Sparse,
    String,
    Struct,
    char,
    numeric,
    scalar_struct,
)
from osprey_facility_tests.test_mml_record import VALUE_SET
from osprey_facility_tests.test_mml_record_fixture import MATLAB_FORM

#: The fixture folder.
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mml_state"

#: The package root, which the paths in ``sources.sha256`` are relative to.
PACKAGE = Path(__file__).resolve().parents[2]

#: The record folder.
RECORD_DIR = "src/osprey_facility/layers/mml/matlab/record"

#: The records the self-test writes.
CHAIN = tuple(f"chain/{k:04d}-state.json" for k in range(3))
RECORDS = ("state.json", "lattice.json", "datafile.json", "partial.json", "omitted.json", *CHAIN)

#: The files the fixture must list: the three recorders, the writer and reader
#: they use, and the self-test with its inputs.
REQUIRED_SOURCES = {
    f"{RECORD_DIR}/{name}"
    for name in (
        "mml_record_state.m",
        "mml_record_lattice.m",
        "mml_record_datafile.m",
        "mml_record_credential.m",
        "mml_record_dumps.m",
        "mml_record_loads.m",
        "mml_record_read.m",
        "mml_record_write.m",
        "mml_record_refusal.m",
        "private/state_date.m",
        "private/state_finish.m",
        "private/state_mask.m",
        "private/state_mask_table.m",
        "private/state_site.m",
        "private/record_entry.m",
    )
} | {
    "tests/osprey_facility_tests/fixtures/mml_state/mml_state_selftest.m",
    "tests/osprey_facility_tests/fixtures/mml_state/mml_state_value_set.m",
    "tests/osprey_facility_tests/fixtures/mml_state/mask.json",
    "tests/osprey_facility_tests/fixtures/mml_record/@AccObj/AccObj.m",
}

#: The checks the self-test must have made.
REQUIRED_CHECKS = (
    [
        "the state record has its parts in order",
        "the session names the mode key",
        "the session names the operational mode",
        "the session date is UTC",
        "AO in full",
        "AD in full",
        "THERING in full",
        "every global",
        "every application-data key",
        "mask plain",
        "mask URL-encoded",
        "mask base64",
        "mask base64 of user:secret",
        "mask user:secret",
        "mask a char matrix whole",
        "mask a cell element",
        "mask a string array whole",
        "mask a map value",
        "mask a map that cannot hold the marker whole",
        "a near miss is kept",
        "a clean value is kept",
        "no form of a secret is left in the record",
        "the live state is unchanged",
        "the recorder adds no global",
        "the recorder adds no application data",
        "the chain record writes a part once",
        "the prints name every part",
        "an unchanged part is written as the base",
        "a changed part is written in full",
        "a part the record cannot hold is left out and named, and the record goes on",
        "the whole record names a left-out part in omitted",
        "a part changed in two places is written once",
        "a part that is gone has no part",
        "a left-out part stays named in a delta",
        "a missing mask table is refused",
        "a form the mask cannot replace is refused",
        "the lattice in full",
        "the lattice keeps the element order",
        "the data file format -v7",
        "the data file format -v6",
        "the data file format -v7.3",
        "the variables in file order",
        "an unrecordable variable is refused with its class and path",
        "a file that mixes recordable and unrecordable variables is recorded in part",
        "a left-out variable is named with its class and cause",
    ]
    + [f"value {name}" for name in VALUE_SET]
    + [f"attributes {name}" for name in VALUE_SET]
)

STALE = "fixture is stale, re-run the self-test"

#: MATLAB's NaN, as the literal NaN gives it.
MATLAB_NAN = 0xFFF8000000000000

DATE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")


# --------------------------------------------------------------------------- expected values


def _col(values: list[float]) -> Numeric:
    return numeric(np.array(values, dtype=np.float64).reshape(-1, 1))


def _ring() -> Cell:
    drift = scalar_struct(
        {"FamName": char("D1"), "Length": numeric(1.5), "PassMethod": char("DriftPass")}
    )
    quad = scalar_struct(
        {
            "FamName": char("QF"),
            "Length": numeric(0.25),
            "K": numeric(1.25),
            "PolynomA": numeric([0.0, 0.0]),
            "PolynomB": numeric([0.0, 1.25]),
            "MaxOrder": numeric(1.0),
            "NumIntSteps": numeric(10.0),
            "PassMethod": char("StrMPoleSymplectic4Pass"),
        }
    )
    bend = scalar_struct(
        {
            "FamName": char("B1"),
            "Length": numeric(1.0),
            "BendingAngle": numeric(math.pi / 16),
            "EntranceAngle": numeric(math.pi / 32),
            "ExitAngle": numeric(math.pi / 32),
            "PolynomA": numeric([0.0, 0.0, 0.0]),
            "PolynomB": numeric([0.0, 0.0, 0.0]),
            "MaxOrder": numeric(2.0),
            "NumIntSteps": numeric(10.0),
            "PassMethod": char("BndMPoleSymplectic4Pass"),
        }
    )
    return Cell((3, 1), (drift, quad, bend))


def _ao() -> Struct:
    monitor = scalar_struct(
        {
            "Mode": char("Simulator"),
            "DataType": char("Scalar"),
            "ChannelNames": char(["Ring:BPM1:X", "Ring:BPM2:X"]),
            "Units": char("Hardware"),
            "HW2PhysicsParams": _col([1e-3, 1e-3]),
            "Handles": Numeric("double", (2, 1), (MATLAB_NAN, MATLAB_NAN)),
        }
    )
    bpm = scalar_struct(
        {
            "FamilyName": char("BPM"),
            "MemberOf": Cell((2, 1), (char("BPM"), char("Diagnostics"))),
            "DeviceList": numeric(np.array([[1.0, 1.0], [1.0, 2.0]])),
            "ElementList": _col([1.0, 2.0]),
            "Status": _col([1.0, 0.0]),
            "Monitor": monitor,
        }
    )
    qf = scalar_struct(
        {
            "FamilyName": char("QF"),
            "DeviceList": numeric([1.0, 1.0]),
            "Setpoint": scalar_struct(
                {"ChannelNames": char("Ring:QF1:SP"), "Range": numeric([0.0, 200.0])}
            ),
        }
    )
    return scalar_struct({"BPM": bpm, "QF": qf})


def _ad() -> Struct:
    return scalar_struct(
        {
            "Machine": char("Synthetic"),
            "SubMachine": char("Ring"),
            "OperationalMode": char("Mode 2 - synthetic optics"),
            "Energy": numeric(1.9),
            "ATModel": char("synthetic_lattice"),
            "Directory": scalar_struct(
                {"DataRoot": char("<copy>/data/"), "OpsData": char("<copy>/data/ops/")}
            ),
        }
    )


def expected_state(date: str) -> Struct:
    a, b = Credential("site-a"), Credential("site-b")
    settings = scalar_struct(
        {
            "Url": a,
            "Basic": b,
            "Plain": a,
            "UserSecret": b,
            "Base64": a,
            "Rows": a,
            "List": Cell((1, 2), (char("clean"), b)),
            "Near": char("Tr0ub4dor"),
            "Clean": char("nothing here"),
        }
    )
    secret_map = Map("char", "any", (char("host"), char("password")), (char("host.example"), a))
    return scalar_struct(
        {
            "session": scalar_struct(
                {
                    "mode": char("mode-2"),
                    "OperationalMode": char("Mode 2 - synthetic optics"),
                    "date": char(date),
                }
            ),
            "AO": _ao(),
            "AD": _ad(),
            "THERING": _ring(),
            "globals": scalar_struct(
                {
                    "GLOBAL_COUNT": numeric(np.int32(7)),
                    "GLOBAL_TOKEN": b,
                    "THERING": _ring(),
                }
            ),
            "appdata": scalar_struct(
                {
                    "AcceleratorData": _ad(),
                    "AcceleratorObjects": _ao(),
                    "SyntheticCharMap": a,
                    "SyntheticMap": secret_map,
                    "SyntheticSettings": settings,
                }
            ),
        }
    )


def _changed_ao() -> Struct:
    """AO with the QF set-point range the self-test's last change gives it."""
    ao = _ao()
    qf = ao["QF"]
    setpoint = record.scalar_struct(
        {"ChannelNames": char("Ring:QF1:SP"), "Range": numeric([0.0, 300.0])}
    )
    qf = Struct(qf.size, qf.fields, ((*qf.elements[0][:2], setpoint),))
    return Struct(ao.size, ao.fields, ((ao.elements[0][0], qf),))


#: The table key of the chain's second and third record, left out.
TABLE_LEFT_OUT = state.Omission(
    "appdata.SyntheticTable", "table", ".appdata.SyntheticTable.t", "mml_record:class"
)


def expected_parts(step: int) -> dict[str, record.Value]:
    """The state's parts after the self-test's change STEP (0: none)."""
    whole = state.loads_state(record.dumps(expected_state("2000-01-01T00:00:00Z")))
    parts = dict(whole.parts)
    if step >= 1:
        parts["globals.GLOBAL_COUNT"] = numeric(np.int32(8))
    if step >= 2:
        parts["AO"] = parts["appdata.AcceleratorObjects"] = _changed_ao()
        del parts["globals.GLOBAL_COUNT"]
    return parts


def expected_chain(step: int) -> dict[str, state.Base | state.Same | record.Value]:
    """The parts of chain record STEP as the writer marks them, stated in full."""
    parts = expected_parts(step)
    if step == 0:
        marked: dict[str, state.Base | state.Same | record.Value] = dict(parts)
        marked["globals.THERING"] = state.Same("THERING")
        marked["appdata.AcceleratorData"] = state.Same("AD")
        marked["appdata.AcceleratorObjects"] = state.Same("AO")
        return marked
    marked = {name: state.Base() for name in parts}
    if step == 1:
        marked["globals.GLOBAL_COUNT"] = parts["globals.GLOBAL_COUNT"]
    else:
        marked["AO"] = parts["AO"]
        marked["appdata.AcceleratorObjects"] = state.Same("AO")
    return marked


def _session(date: str) -> Struct:
    return scalar_struct(
        {
            "mode": char("mode-2"),
            "OperationalMode": char("Mode 2 - synthetic optics"),
            "date": char(date),
        }
    )


def expected_lattice(date: str) -> Struct:
    return scalar_struct(
        {
            "session": scalar_struct({"mode": char("mode-2"), "date": char(date)}),
            "lattice": _ring(),
        }
    )


def _attributes(value: record.Value) -> tuple[str, tuple[int, ...], bool, bool]:
    """Class, size, sparse and complex of a variable, as whos('-file') states them."""
    if isinstance(value, Numeric):
        return value.cls, value.size, False, value.imag is not None
    if isinstance(value, Sparse):
        return value.cls, value.size, True, value.imag is not None
    if isinstance(value, Object):
        return value.name, (1, 1), False, False
    if isinstance(value, Credential):
        return "mml_record_credential", (1, 1), False, False
    if isinstance(value, (Handle, Map)):
        cls = "function_handle" if isinstance(value, Handle) else "containers.Map"
        return cls, (1, 1), False, False
    classes = {Char: "char", String: "string", Struct: "struct", Cell: "cell", Datetime: "datetime"}
    return classes[type(value)], value.size, False, False


def expected_datafile() -> Struct:
    variables = {}
    for name, value in VALUE_SET.items():
        value = MATLAB_FORM.get(name, value)
        cls, size, sparse, complex_ = _attributes(value)
        variables[name] = scalar_struct(
            {
                "class": char(cls),
                "size": numeric(np.array(size, dtype=np.float64)),
                "global": numeric(False),
                "sparse": numeric(sparse),
                "complex": numeric(complex_),
                "value": value,
            }
        )
    return scalar_struct({"format": char("-v7"), "variables": scalar_struct(variables)})


def _attributes_of(cls: str, size: tuple[int, int], value: record.Value) -> Struct:
    return scalar_struct(
        {
            "class": char(cls),
            "size": numeric(np.array(size, dtype=np.float64)),
            "global": numeric(False),
            "sparse": numeric(False),
            "complex": numeric(False),
            "value": value,
        }
    )


def expected_partial() -> Struct:
    """A MAT file of x, a table t and y: x and y recorded, t named with its class and cause."""
    return scalar_struct(
        {
            "format": char("-v7"),
            "variables": scalar_struct(
                {
                    "x": _attributes_of("double", (1, 1), numeric(1.0)),
                    "y": _attributes_of("char", (1, 4), char("kept")),
                }
            ),
            "omitted": scalar_struct(
                {
                    "t": scalar_struct(
                        {
                            "class": char("table"),
                            "cause": char(
                                "class table at .variables.t.value is not a class of the typed record"
                            ),
                        }
                    )
                }
            ),
        }
    )


# --------------------------------------------------------------------------- fixtures


def _date(name: str) -> str:
    value = record.read(FIXTURE / name)
    assert isinstance(value, Struct) and value.fields[0] == "session"
    session = value.elements[0][0]
    date = session.elements[0][session.fields.index("date")]
    assert isinstance(date, Char) and len(date.rows) == 1
    assert DATE.fullmatch(date.rows[0]), f"the recording date is not UTC ISO: {date.rows[0]!r}"
    return date.rows[0]


def _chain_date(name: str) -> str:
    entry = json.loads((FIXTURE / name).read_text(encoding="ascii"))["parts"]["session"]
    session = record.from_entry(entry)
    assert isinstance(session, Struct)
    date = session["date"]
    assert isinstance(date, Char) and DATE.fullmatch(date.text), f"{name}: the date is not UTC ISO"
    return date.text


def _secrets() -> dict[str, str]:
    return json.loads((FIXTURE / "mask.json").read_text(encoding="utf-8"))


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


def _held(name: str, expected: record.Value) -> None:
    actual = (FIXTURE / name).read_bytes()
    if actual != record.dumps(expected):
        differences = record.compare(expected, record.loads(actual))
        shown = "; ".join(f"{d.path}: {d.what}" for d in differences[:10])
        pytest.fail(f"{name} differs from the codec's bytes: {shown or 'layout'}")


class TestTheBytes:
    def test_the_state_record_is_the_codecs_bytes(self):
        _held("state.json", expected_state(_date("state.json")))

    def test_the_lattice_record_is_the_codecs_bytes(self):
        _held("lattice.json", expected_lattice(_date("lattice.json")))

    def test_the_data_file_record_is_the_codecs_bytes(self):
        _held("datafile.json", expected_datafile())

    def test_a_mixed_data_file_is_recorded_in_part(self):
        _held("partial.json", expected_partial())

    def test_the_data_file_holds_every_recordable_class(self):
        kinds = {type(MATLAB_FORM.get(n, v)) for n, v in VALUE_SET.items()}
        assert kinds >= {Numeric, Sparse, Char, String, Handle, Struct, Cell, Map}
        assert kinds >= {Datetime, Object, Credential}

    def test_the_fixture_names_no_host_path(self):
        text = "".join(
            (FIXTURE / name).read_text(encoding="ascii")
            for name in (*RECORDS, "selftest.txt", "sources.sha256")
        )
        assert not re.search(r"(^|[\s\"])/(home|Users|tmp|remote)/", text, re.M)


class TestTheChain:
    @pytest.mark.parametrize("step", range(3))
    def test_each_chain_record_is_the_writers_bytes(self, step):
        name = CHAIN[step]
        expected = state.dumps_chain(
            _session(_chain_date(name)),
            expected_chain(step),
            (TABLE_LEFT_OUT,) if step else (),
            CHAIN[step - 1].split("/")[1] if step else None,
        )
        actual = (FIXTURE / name).read_bytes()
        if actual != expected:
            got = json.loads(actual)["parts"]
            want = json.loads(expected)["parts"]
            shown = [k for k in sorted(set(got) | set(want)) if got.get(k) != want.get(k)]
            pytest.fail(f"{name} differs from the writer's bytes in parts {shown or 'layout'}")

    def test_the_last_record_rebuilds_the_whole_state(self):
        read = state.read_state(FIXTURE / CHAIN[2])
        assert read.value == state.whole_value(
            _session(_chain_date(CHAIN[2])), expected_parts(2), (TABLE_LEFT_OUT,)
        )
        assert read.fresh == {"session", "AO", "appdata.AcceleratorObjects"}

    def test_the_whole_record_names_the_left_out_part(self):
        _held(
            "omitted.json",
            state.whole_value(
                _session(_date("omitted.json")), expected_parts(1), (TABLE_LEFT_OUT,)
            ),
        )


class TestTheMask:
    @pytest.mark.parametrize("name", RECORDS)
    def test_no_form_of_a_secret_is_left(self, name):
        text = (FIXTURE / name).read_text(encoding="ascii")
        for secret in _secrets().values():
            forms = {
                secret,
                quote(secret, safe=""),
                quote(secret, safe="").lower(),
                base64.b64encode(secret.encode())[:12].decode(),
                base64.b64encode(b"user:" + secret.encode())[8:20].decode(),
            }
            left = [f for f in forms if f in text]
            assert not left, f"{name} holds a form of a secret: {left}"

    def test_the_mask_sites_are_synthetic(self):
        assert sorted(_secrets()) == ["site-a", "site-b"]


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

    def test_the_report_names_the_matlab_release(self, checks):
        _, _, keys = checks
        assert re.search(r"\(R\d{4}[ab]\)", keys.get("matlab", ""))


class TestStaleness:
    def test_the_fixture_lists_every_source_of_the_recorders(self, sources):
        assert REQUIRED_SOURCES <= set(sources)

    def test_every_helper_of_the_record_folder_is_listed(self, sources):
        """A helper added to the record folder's private/ changes what the recorders do."""
        private = PACKAGE / RECORD_DIR / "private"
        on_disk = {f"{RECORD_DIR}/private/{p.name}" for p in private.glob("*.m")}
        assert on_disk <= set(sources), STALE

    def test_each_listed_source_is_unchanged(self, sources):
        stale = []
        for path, digest in sources.items():
            file = PACKAGE / path
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                stale.append(path)
        assert not stale, f"{STALE}: {', '.join(stale)}"
