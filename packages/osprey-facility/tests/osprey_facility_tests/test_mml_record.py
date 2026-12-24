"""Tests for the typed record: read, write, the canonical bytes and compare.

Each class of the typed record has a case here, with the bits the record must
keep (``-0``, NaN payloads, padding, field order, empties). Small records are
pinned to their exact bytes, so the canonical form the MATLAB writer copies is
held in the tests, not only in the module docstring.

:data:`VALUE_SET` is one value of each kind the codec states. The MATLAB
self-test writes the same values; its fixture is held to :func:`dumps` of
:data:`VALUE_SET_RECORD`.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from osprey_facility.layers.mml import record
from osprey_facility.layers.mml.record import (
    FORMAT,
    Cell,
    Char,
    Credential,
    Datetime,
    Handle,
    Map,
    Numeric,
    Object,
    RecordError,
    Sparse,
    String,
    Struct,
    char,
    compare,
    dumps,
    loads,
    numeric,
    read,
    scalar_struct,
    write,
)
from osprey_facility_tests._harness._paths import PACKAGE_SRC
from osprey_facility_tests.test_package_never_imports_osprey import framework_imports


def _d(x: float) -> int:
    """The bits of a double."""
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def _s(x: float) -> int:
    """The bits of a single."""
    return struct.unpack(">I", struct.pack(">f", x))[0]


def _round_trip(value):
    data = dumps(value)
    back = loads(data)
    assert back == value
    assert dumps(back) == data
    assert compare(value, back) == []
    return data


def _entry(value) -> dict:
    return json.loads(dumps(value))["value"]


#: The canonical NaN, a NaN with another payload, and a signalling NaN.
NAN = 0x7FF8000000000000
NAN_PAYLOAD = 0x7FF8000000000001
NAN_SIGNALLING = 0x7FF0000000000001

#: One value of each kind the typed record states, by name, in a fixed order.
VALUE_SET: dict[str, record.Value] = {
    "double_row": numeric([1.0, -0.0, 0.5, float("inf"), float("-inf")]),
    "double_nan": Numeric("double", (1, 3), (NAN, NAN_PAYLOAD, NAN_SIGNALLING)),
    "single_row": numeric(np.array([1.0, -0.0, 3.25], dtype=np.float32)),
    "single_nan": Numeric("single", (1, 2), (0x7FC00000, 0x7FC00001)),
    "int8": numeric(np.array([-128, -1, 0, 127], dtype=np.int8)),
    "uint8": numeric(np.array([0, 255], dtype=np.uint8)),
    "int16": numeric(np.array([-32768, 32767], dtype=np.int16)),
    "uint16": numeric(np.array([0, 65535], dtype=np.uint16)),
    "int32": numeric(np.array([-(2**31), 2**31 - 1], dtype=np.int32)),
    "uint32": numeric(np.array([0, 2**32 - 1], dtype=np.uint32)),
    "int64": numeric(np.array([-(2**63), 2**63 - 1], dtype=np.int64)),
    "uint64": numeric(np.array([0, 2**64 - 1], dtype=np.uint64)),
    "logical": numeric(np.array([[True, False], [False, True]])),
    "complex_double": numeric(np.array([1 + 2j, -0.0 - 1j])),
    "complex_zero_imag": Numeric("double", (1, 1), (_d(1.0),), (_d(0.0),)),
    "complex_int16": Numeric("int16", (1, 2), (1, 0xFFFF), (0x8000, 2)),
    "nd_double": numeric(np.arange(24, dtype=np.float64).reshape(2, 3, 4)),
    "sparse_double": Sparse("double", (3, 4), (2, 1, 3), (1, 3, 3), (_d(5.0), _d(-0.0), _d(7.0))),
    "sparse_complex": Sparse("double", (2, 2), (1,), (2,), (_d(1.0),), (_d(-1.0),)),
    "sparse_logical": Sparse("logical", (2, 2), (1, 2), (1, 2), (1, 1)),
    "sparse_empty": Sparse("double", (0, 0), (), (), ()),
    "char_row": char("Monitor"),
    "char_padded": char(["ab ", "cde"]),
    "char_nd": Char((1, 2, 2), ("ab", "cd")),
    "char_non_ascii": char('é "q" \\ \t\n\x00 \U0001f600 \ud800'),
    "char_empty_0x0": Char((0, 0), ()),
    "char_empty_1x0": Char((1, 0), ("",)),
    "char_empty_3x0": Char((3, 0), ("", "", "")),
    "string": String((1, 4), ("x", "", None, "\U0001f600")),
    "string_empty": String((0, 0), ()),
    "handle": Handle("@sin"),
    "name": char("sin"),
    "anonymous": Handle("@(x)x+k", scalar_struct({"k": numeric(2.0)})),
    "struct_ordered": scalar_struct({"b": numeric(1.0), "a": char("x")}),
    "struct_array": Struct(
        (1, 2), ("Name", "Value"), ((char("one"), numeric(1.0)), (char("two"), numeric(2.0)))
    ),
    "struct_empty": Struct((0, 0), ("a", "b"), ()),
    "struct_no_fields": Struct((1, 1), (), ((),)),
    "cell": Cell((2, 1), (char("a"), Cell((1, 1), (numeric(3.0),)))),
    "cell_empty": Cell((0, 3), ()),
    "map_char": Map("char", "any", (char("alpha"), char("beta")), (numeric(1.0), char("b"))),
    "map_double": Map(
        "double", "double", (numeric(1.0), numeric(2.5)), (numeric(10.0), numeric(20.0))
    ),
    "map_empty": Map("char", "any", (), ()),
    "datetime": Datetime(
        (1, 3),
        "yyyy-MM-dd HH:mm:ss.SSS",
        "UTC",
        (_d(1.7e9), NAN, _d(float("inf"))),
        (_d(0.125), NAN, _d(0.0)),
    ),
    "datetime_empty": Datetime((0, 0), "", "", (), ()),
    "object": Object("AccObj", scalar_struct({"Family": char("BPM"), "Index": numeric(3.0)})),
    "credential": Credential("site-01"),
}

#: The value set as one record: a 1x1 struct, fields in the order above.
VALUE_SET_RECORD = scalar_struct(VALUE_SET)


class TestEveryClass:
    """Each class of the list writes and reads back unchanged."""

    @pytest.mark.parametrize("name", list(VALUE_SET), ids=list(VALUE_SET))
    def test_each_value_round_trips(self, name):
        _round_trip(VALUE_SET[name])

    def test_the_whole_set_round_trips(self):
        data = _round_trip(VALUE_SET_RECORD)
        assert record._is_canonical(data)

    @pytest.mark.parametrize(
        ("cls", "values", "digits"),
        [
            ("double", [1.0], ["3ff0000000000000"]),
            ("single", [1.0], ["3f800000"]),
            ("int8", [-1, 127], ["ff", "7f"]),
            ("uint8", [255], ["ff"]),
            ("int16", [-2], ["fffe"]),
            ("uint16", [258], ["0102"]),
            ("int32", [-1], ["ffffffff"]),
            ("uint32", [1], ["00000001"]),
            ("int64", [-(2**63)], ["8000000000000000"]),
            ("uint64", [2**64 - 1], ["ffffffffffffffff"]),
            ("logical", [True, False], ["01", "00"]),
        ],
        ids=lambda v: v if isinstance(v, str) else None,
    )
    def test_each_numeric_class_writes_its_full_width_bits(self, cls, values, digits):
        entry = _entry(numeric(np.array(values, dtype=record._NUMPY[cls])))
        assert entry == {"class": cls, "data": digits, "size": [1, len(values)]}

    def test_every_numeric_class_is_in_the_value_set(self):
        classes = {v.cls for v in VALUE_SET.values() if isinstance(v, Numeric)}
        assert classes == set(record._NUMERIC_CLASSES)

    def test_a_complex_array_keeps_its_imaginary_part_even_when_zero(self):
        entry = _entry(VALUE_SET["complex_zero_imag"])
        assert entry["imag"] == ["0000000000000000"]
        assert compare(VALUE_SET["complex_zero_imag"], numeric(1.0))[0].what == "complexity"

    def test_complex_numpy_round_trips(self):
        value = VALUE_SET["complex_double"]
        array = value.to_numpy()
        assert array.dtype == np.complex128
        assert np.signbit(array[0, 1].real)
        assert numeric(array) == value

    def test_a_logical_is_never_complex(self):
        with pytest.raises(RecordError, match="never complex"):
            Numeric("logical", (1, 1), (1,), (0,))

    def test_an_nd_array_is_listed_column_major(self):
        value = VALUE_SET["nd_double"]
        entry = _entry(value)
        assert entry["size"] == [2, 3, 4]
        # x(2,1,1) is 12 in a C-ordered arange of shape (2, 3, 4).
        assert entry["data"][1] == format(_d(12.0), "016x")
        assert np.array_equal(value.to_numpy(), np.arange(24.0).reshape(2, 3, 4))

    def test_trailing_singletons_are_dropped_and_refused(self):
        assert numeric(np.zeros((2, 3, 1))).size == (2, 3)
        with pytest.raises(RecordError, match="trailing 1"):
            Numeric("double", (2, 3, 1), (0,) * 6)
        with pytest.raises(RecordError, match="not a MATLAB size"):
            Numeric("double", (3,), (0,) * 3)

    def test_a_sparse_matrix_states_its_stored_elements(self):
        entry = _entry(VALUE_SET["sparse_double"])
        assert entry == {
            "class": "double",
            "cols": [1, 3, 3],
            "data": [format(_d(5.0), "016x"), "8000000000000000", format(_d(7.0), "016x")],
            "rows": [2, 1, 3],
            "size": [3, 4],
            "sparse": True,
        }
        assert VALUE_SET["sparse_double"] != numeric(np.zeros((3, 4)))

    @pytest.mark.parametrize(
        ("args", "message"),
        [
            (("int32", (2, 2), (1,), (1,), (1,)), "never sparse"),
            (("double", (2, 2), (2, 1), (1, 1), (_d(1.0), _d(2.0))), "order find returns"),
            (("double", (2, 2), (3,), (1,), (_d(1.0),)), "outside size"),
            (("double", (2, 2, 2), (), (), ()), "two dimensions"),
        ],
        ids=["integer", "out-of-order", "outside", "three-dimensional"],
    )
    def test_a_malformed_sparse_matrix_is_refused(self, args, message):
        with pytest.raises(RecordError, match=message):
            Sparse(*args)

    def test_a_string_keeps_missing_apart_from_empty(self):
        entry = _entry(VALUE_SET["string"])
        assert entry["data"] == ["x", "", None, "\U0001f600"]
        assert loads(dumps(VALUE_SET["string"])).data[2] is None


class TestExactBits:
    """``-0``, NaN payloads and the infinities are kept bit for bit."""

    def test_minus_zero_is_not_zero(self):
        assert numeric(-0.0) != numeric(0.0)
        diff = compare(numeric(0.0), numeric(-0.0), "x")
        assert [(d.path, d.expected, d.actual) for d in diff] == [
            ("x(1)", "0000000000000000", "8000000000000000")
        ]

    def test_nan_payloads_are_kept_and_told_apart(self):
        value = VALUE_SET["double_nan"]
        assert _entry(value)["data"] == ["7ff8000000000000", "7ff8000000000001", "7ff0000000000001"]
        other = Numeric("double", (1, 3), (NAN, NAN, NAN_SIGNALLING))
        assert [d.path for d in compare(value, other)] == ["(2)"]

    def test_numpy_keeps_the_payload(self):
        array = VALUE_SET["double_nan"].to_numpy()
        assert [int(b) for b in array.ravel().view(np.uint64)] == [NAN, NAN_PAYLOAD, NAN_SIGNALLING]
        assert numeric(array) == VALUE_SET["double_nan"]

    def test_single_nan_payloads_are_kept(self):
        assert _entry(VALUE_SET["single_nan"])["data"] == ["7fc00000", "7fc00001"]

    def test_the_infinities(self):
        data = _entry(VALUE_SET["double_row"])["data"]
        assert data[3:] == ["7ff0000000000000", "fff0000000000000"]

    def test_a_bare_nan_token_is_refused(self):
        text = '{"record": "%s", "value": {"class": "double", "data": [NaN], "size": [1, 1]}}'
        with pytest.raises(RecordError, match="bare number NaN"):
            loads(text % FORMAT)

    @pytest.mark.parametrize("digits", ["3FF0000000000000", "3ff0", "0x3ff00000000000"])
    def test_element_bits_must_be_full_width_lowercase_hex(self, digits):
        text = json.dumps(
            {"record": FORMAT, "value": {"class": "double", "data": [digits], "size": [1, 1]}}
        )
        with pytest.raises(RecordError, match="lowercase hex"):
            loads(text)


class TestChar:
    """Padding is content; empties keep their shape."""

    def test_padding_is_kept(self):
        entry = _entry(VALUE_SET["char_padded"])
        assert entry == {"class": "char", "rows": ["ab ", "cde"], "size": [2, 3]}
        assert char(["ab ", "cde"]) != char(["ab", "cd"])

    def test_rows_must_all_be_padded_to_the_width(self):
        with pytest.raises(RecordError, match="needs 2 rows of 3"):
            Char((2, 3), ("ab", "cde"))

    @pytest.mark.parametrize(
        ("name", "rows", "size"),
        [
            ("char_empty_0x0", [], [0, 0]),
            ("char_empty_1x0", [""], [1, 0]),
            ("char_empty_3x0", ["", "", ""], [3, 0]),
        ],
    )
    def test_empty_char_keeps_its_shape(self, name, rows, size):
        assert _entry(VALUE_SET[name]) == {"class": "char", "rows": rows, "size": size}

    def test_the_empty_chars_differ(self):
        assert compare(VALUE_SET["char_empty_0x0"], VALUE_SET["char_empty_1x0"])[0].what == "size"

    def test_an_nd_char_lists_the_rows_of_each_page(self):
        assert _entry(VALUE_SET["char_nd"])["rows"] == ["ab", "cd"]
        with pytest.raises(RecordError, match="needs 2 rows of 2 code units"):
            Char((1, 2, 2), ("ab",))

    def test_text_is_utf16_code_units(self):
        value = VALUE_SET["char_non_ascii"]
        assert value.size == (1, len('é "q" \\ \t\n\x00 ') + 2 + 2)
        assert loads(dumps(value)) == value


class TestHandleAndName:
    def test_a_handle_is_not_a_name(self):
        assert _entry(Handle("@sin")) == {
            "class": "function_handle",
            "handle": "@sin",
            "size": [1, 1],
        }
        assert _entry(char("sin")) == {"class": "char", "rows": ["sin"], "size": [1, 3]}
        (diff,) = compare(Handle("@sin"), char("sin"), "AO.Fn")
        assert (diff.path, diff.what) == ("AO.Fn", "class")

    def test_a_handle_starts_with_at(self):
        with pytest.raises(RecordError, match="does not start with @"):
            Handle("sin")

    def test_an_anonymous_handle_keeps_its_workspace(self):
        value = VALUE_SET["anonymous"]
        assert _entry(value)["workspace"]["fields"] == ["k"]
        other = Handle("@(x)x+k", scalar_struct({"k": numeric(3.0)}))
        assert [d.path for d in compare(value, other, "f")] == ["f.workspace.k(1)"]


class TestContainers:
    """Field order, struct arrays, cells, maps, datetimes and old-style objects."""

    def test_field_order_counts(self):
        ab = scalar_struct({"a": numeric(1.0), "b": numeric(1.0)})
        ba = scalar_struct({"b": numeric(1.0), "a": numeric(1.0)})
        assert dumps(ab) != dumps(ba)
        assert _entry(ba)["fields"] == ["b", "a"]
        (diff,) = compare(ab, ba, "S")
        assert (diff.what, diff.expected, diff.actual) == ("fields", ["a", "b"], ["b", "a"])

    def test_repeated_fields_are_refused(self):
        with pytest.raises(RecordError, match="repeat"):
            Struct((1, 1), ("a", "a"), ((numeric(1.0), numeric(1.0)),))

    def test_a_struct_array_lists_each_element(self):
        entry = _entry(VALUE_SET["struct_array"])
        assert entry["size"] == [1, 2]
        assert [e[0]["rows"] for e in entry["elements"]] == [["one"], ["two"]]
        changed = Struct(
            (1, 2), ("Name", "Value"), ((char("one"), numeric(1.0)), (char("two"), numeric(3.0)))
        )
        assert [d.path for d in compare(VALUE_SET["struct_array"], changed, "S")] == [
            "S(2).Value(1)"
        ]

    def test_a_cell_nests(self):
        value = VALUE_SET["cell"]
        other = Cell((2, 1), (char("a"), Cell((1, 1), (numeric(4.0),))))
        assert [d.path for d in compare(value, other, "C")] == ["C{2}{1}(1)"]

    def test_a_map_keeps_keys_values_and_types(self):
        entry = _entry(VALUE_SET["map_char"])
        assert entry["class"] == "containers.Map"
        assert (entry["keytype"], entry["valuetype"], entry["size"]) == ("char", "any", [1, 1])
        other = Map("char", "any", (char("alpha"), char("beta")), (numeric(1.0), char("c")))
        assert [d.path for d in compare(VALUE_SET["map_char"], other, "M")] == ["M('beta')(1,:)"]

    def test_a_map_key_must_match_its_key_type(self):
        with pytest.raises(RecordError, match="not a double key"):
            Map("double", "any", (char("a"),), (numeric(1.0),))
        with pytest.raises(RecordError, match="key type"):
            Map("logical", "any", (), ())

    def test_a_datetime_keeps_format_zone_and_exact_seconds(self):
        entry = _entry(VALUE_SET["datetime"])
        assert entry["format"] == "yyyy-MM-dd HH:mm:ss.SSS"
        assert entry["timezone"] == "UTC"
        assert entry["seconds"][1] == entry["fraction"][1] == "7ff8000000000000"
        assert entry["fraction"][0] == format(_d(0.125), "016x")

    def test_an_old_style_object_is_its_class_name_and_struct(self):
        entry = _entry(VALUE_SET["object"])
        assert entry["class"] == "object"
        assert entry["name"] == "AccObj"
        assert entry["struct"]["fields"] == ["Family", "Index"]
        assert entry["size"] == entry["struct"]["size"]
        struct_only = VALUE_SET["object"].struct
        assert compare(VALUE_SET["object"], struct_only)[0].what == "class"

    def test_an_object_may_not_take_a_listed_class_name(self):
        with pytest.raises(RecordError, match="not an object class"):
            Object("double", scalar_struct({}))


class TestEmpties:
    """An empty value keeps its class and its shape."""

    @pytest.mark.parametrize("cls", list(record._NUMERIC_CLASSES))
    @pytest.mark.parametrize("size", [(0, 0), (1, 0), (0, 3), (0, 3, 2)], ids=str)
    def test_numeric_empties(self, cls, size):
        value = Numeric(cls, size, ())
        assert _entry(value) == {"class": cls, "data": [], "size": list(size)}
        _round_trip(value)
        assert value.to_numpy().shape == size

    @pytest.mark.parametrize(
        "value",
        [
            Struct((0, 0), ("a",), ()),
            Struct((1, 0), (), ()),
            Cell((0, 0), ()),
            Cell((1, 0), ()),
            String((0, 1), ()),
            Datetime((1, 0), "", "", (), ()),
            Sparse("logical", (0, 5), (), (), ()),
            Char((0, 4), ()),
            Map("double", "char", (), ()),
        ],
        ids=lambda v: type(v).__name__,
    )
    def test_other_empties(self, value):
        _round_trip(value)

    def test_empties_of_two_classes_differ(self):
        assert compare(Numeric("double", (0, 0), ()), Cell((0, 0), ()))[0].what == "class"
        assert compare(Numeric("double", (0, 0), ()), Numeric("single", (0, 0), ()))[0].what == (
            "class"
        )


class TestCredentialMarker:
    def test_the_marker_is_one_key(self):
        assert _entry(Credential("site-01")) == {"$credential": "site-01"}
        assert loads(dumps(Credential("site-01"))) == Credential("site-01")

    def test_the_marker_inside_a_record(self):
        value = scalar_struct({"Password": Credential("db-1")})
        assert _entry(value)["elements"] == [[{"$credential": "db-1"}]]

    def test_a_marker_with_another_key_is_refused(self):
        text = json.dumps({"record": FORMAT, "value": {"$credential": "x", "class": "char"}})
        with pytest.raises(RecordError, match="unknown"):
            loads(text)

    def test_a_marker_names_a_site(self):
        with pytest.raises(RecordError, match="names its site id"):
            Credential("")


class TestRootTokens:
    ROOTS = {
        "<copy>": "/srv/copy",
        "<session>": "/srv/copy/sessions/s1",
        "<matlabroot>": "/opt/matlab/R2024b/",
        "<harness>": "/srv/harness",
    }

    def test_the_four_tokens(self):
        assert record._ROOT_TOKENS == ("<copy>", "<session>", "<matlabroot>", "<harness>")

    @pytest.mark.parametrize(
        ("path", "written"),
        [
            ("/srv/copy/machine/x.m", "<copy>/machine/x.m"),
            ("/srv/copy/sessions/s1/out.json", "<session>/out.json"),
            ("/opt/matlab/R2024b/toolbox/a.m", "<matlabroot>/toolbox/a.m"),
            ("/srv/harness", "<harness>"),
            ("<copy>/already.m", "<copy>/already.m"),
        ],
    )
    def test_a_path_is_written_from_its_longest_root(self, path, written):
        assert record._tokenize_path(path, self.ROOTS) == written
        if not path.startswith("<"):
            assert record._resolve_path(written, self.ROOTS) == path

    def test_a_path_under_no_root_is_refused(self):
        with pytest.raises(RecordError, match="under no root"):
            record._tokenize_path("/srv/copyright/x.m", self.ROOTS)

    def test_an_unknown_token_is_refused(self):
        with pytest.raises(RecordError, match="not a root token"):
            record._tokenize_path("/x", {"<home>": "/x"})
        with pytest.raises(RecordError, match="does not start with a root token"):
            record._resolve_path("/abs/x.m", self.ROOTS)

    def test_host_paths_finds_every_untokenized_path(self):
        value = scalar_struct(
            {
                "Directory": scalar_struct(
                    {
                        "Data": char("/srv/copy/data/"),
                        "Ok": char("<copy>/data/"),
                        "List": Cell((1, 1), (String((1, 1), ("/opt/matlab/R2024b/bin",)),)),
                    }
                )
            }
        )
        assert record._host_paths(value, self.ROOTS) == [".Directory.Data", ".Directory.List{1}(1)"]


class TestCanonicalBytes:
    """One value, one byte string."""

    def test_the_exact_bytes_of_a_small_record(self):
        value = scalar_struct({"b": numeric([1.0, -0.0]), "a": char(['x"\\', "é\t\n"])})
        assert dumps(value) == (
            b"{\n"
            b' "record": "osprey-mml-record/1",\n'
            b' "value": {\n'
            b'  "class": "struct",\n'
            b'  "elements": [\n'
            b"   [\n"
            b"    {\n"
            b'     "class": "double",\n'
            b'     "data": [\n'
            b'      "3ff0000000000000",\n'
            b'      "8000000000000000"\n'
            b"     ],\n"
            b'     "size": [\n'
            b"      1,\n"
            b"      2\n"
            b"     ]\n"
            b"    },\n"
            b"    {\n"
            b'     "class": "char",\n'
            b'     "rows": [\n'
            b'      "x\\"\\\\",\n'
            b'      "\\u00e9\\t\\n"\n'
            b"     ],\n"
            b'     "size": [\n'
            b"      2,\n"
            b"      3\n"
            b"     ]\n"
            b"    }\n"
            b"   ]\n"
            b"  ],\n"
            b'  "fields": [\n'
            b'   "b",\n'
            b'   "a"\n'
            b"  ],\n"
            b'  "size": [\n'
            b"   1,\n"
            b"   1\n"
            b"  ]\n"
            b" }\n"
            b"}\n"
        )

    def test_empty_lists_and_objects_sit_on_one_line(self):
        data = dumps(Struct((1, 1), (), ((),)))
        assert b'"fields": [],' in data
        assert b'"elements": [\n   []\n  ]' in data

    def test_the_bytes_are_ascii_and_end_in_one_newline(self):
        data = dumps(VALUE_SET_RECORD)
        assert data.isascii()
        assert data.endswith(b"}\n") and not data.endswith(b"\n\n")
        assert all(line == line.rstrip() for line in data.decode().split("\n"))

    def test_escapes(self):
        rows = _entry(VALUE_SET["char_non_ascii"])["rows"]
        assert rows == ['é "q" \\ \t\n\x00 😀 \ud800']
        raw = dumps(VALUE_SET["char_non_ascii"])
        assert b'"\\u00e9 \\"q\\" \\\\ \\t\\n\\u0000 \\ud83d\\ude00 \\ud800"' in raw
        assert b"\\/" not in dumps(char("a/b"))

    def test_the_same_value_gives_the_same_bytes(self):
        first = dumps(VALUE_SET_RECORD)
        rebuilt = scalar_struct(dict(VALUE_SET))
        assert dumps(rebuilt) == first
        assert dumps(loads(first)) == first

    def test_other_spellings_of_the_same_json_are_not_canonical(self):
        data = dumps(VALUE_SET["double_row"])
        compact = json.dumps(json.loads(data), separators=(",", ":"), sort_keys=True).encode()
        assert loads(compact) == VALUE_SET["double_row"]
        assert not record._is_canonical(compact)
        assert not record._is_canonical(data + b"\n")
        assert record._is_canonical(data)

    def test_write_and_read_a_file(self, tmp_path):
        target = write(VALUE_SET_RECORD, tmp_path / "state.json")
        assert target.read_bytes() == dumps(VALUE_SET_RECORD)
        assert read(target) == VALUE_SET_RECORD

    def test_an_unreadable_file_is_named(self, tmp_path):
        with pytest.raises(RecordError, match="cannot read the record"):
            read(tmp_path / "absent.json")
        bad = tmp_path / "bad.json"
        bad.write_text("{")
        with pytest.raises(RecordError, match="bad.json: the record is not JSON"):
            read(bad)

    def test_another_format_tag_is_refused(self):
        with pytest.raises(RecordError, match="record format"):
            loads(json.dumps({"record": "other/1", "value": {"$credential": "x"}}))


class TestCallReadings:
    """The record of a recorded get holds what it read: a struct array, one
    element per channel, whose value is a number, a waveform, a text or the
    credential marker. The reader takes it as any other field."""

    @staticmethod
    def _call(readings: Struct) -> Struct:
        return scalar_struct(
            {
                "n": numeric([[5.0]]),
                "link": char("get"),
                "kind": char("read"),
                "channels": Cell((2, 1), (char("X:ONE"), char("X:TWO"))),
                "outcome": char("returned"),
                "readings": readings,
            }
        )

    @pytest.mark.parametrize(
        "values",
        [
            (numeric([[1.5]]), numeric([[-2.0]])),
            (numeric([[1.0, 2.0, 3.0]]), numeric([[2.0, 4.0, 6.0]])),
            (char("text 1"), char("text 2")),
            (numeric([[1.5]]), Credential("site-01")),
        ],
        ids=["numbers", "waveforms", "texts", "masked"],
    )
    def test_a_call_record_with_readings_is_written_and_read_back(self, tmp_path, values):
        names = (char("X:ONE"), char("X:TWO"))
        readings = Struct((1, 2), ("channel", "value"), tuple(zip(names, values, strict=True)))
        target = write(self._call(readings), tmp_path / "0005.json")
        assert record._is_canonical(target.read_bytes())
        back = read(target)
        assert back == self._call(readings)
        assert [e[1] for e in back["readings"].elements] == list(values)

    def test_a_call_record_with_no_reading_is_read_back(self):
        none = Struct((1, 0), ("channel", "value"), ())
        back = loads(dumps(self._call(none)))
        assert back["readings"] == none
        assert back["readings"].fields == ("channel", "value")

    def test_a_reading_that_differs_is_one_difference_at_its_channel_row(self):
        def held(value: float) -> Struct:
            rows = ((char("X:ONE"), numeric([[1.5]])), (char("X:TWO"), numeric([[value]])))
            return self._call(Struct((1, 2), ("channel", "value"), rows))

        found = compare(held(-2.0), held(-2.5))
        assert len(found) == 1
        assert "readings" in found[0].path and "value" in found[0].path


class TestUnlistedClass:
    """A class outside the list stops with its name and the value path."""

    def test_the_writer_names_class_and_path(self):
        value = scalar_struct({"AO": scalar_struct({"BPM": Cell((1, 2), (char("a"), {1, 2}))})})
        with pytest.raises(RecordError, match=r"class set at \.AO\.BPM\{2\} is not a class"):
            dumps(value)

    def test_the_writer_refuses_a_bare_python_value(self):
        with pytest.raises(RecordError, match=r"class float at <root>"):
            dumps(1.5)

    @pytest.mark.parametrize("cls", ["table", "categorical", "timetable", "duration", None])
    def test_the_reader_names_class_and_path(self, cls):
        inner = {"class": cls, "size": [1, 1], "data": []}
        value = {
            "class": "cell",
            "data": [{"class": "char", "rows": ["a"], "size": [1, 1]}, inner],
            "size": [1, 2],
        }
        with pytest.raises(RecordError, match=rf"class {cls} at \{{2\}} is not a class"):
            loads(json.dumps({"record": FORMAT, "value": value}))

    @pytest.mark.parametrize(
        "dtype", [np.float16, np.complex256 if hasattr(np, "complex256") else np.str_]
    )
    def test_numeric_refuses_a_numpy_class_with_no_matlab_class(self, dtype):
        with pytest.raises(RecordError, match="not a numeric class"):
            numeric(np.zeros(2, dtype=dtype))

    def test_an_unknown_key_is_refused(self):
        entry = {"class": "double", "data": [], "size": [0, 0], "units": "mm"}
        with pytest.raises(RecordError, match="unknown"):
            loads(json.dumps({"record": FORMAT, "value": entry}))


class TestCompare:
    def test_agreeing_values_have_no_difference(self):
        assert compare(VALUE_SET_RECORD, loads(dumps(VALUE_SET_RECORD))) == []

    def test_each_difference_has_its_path_and_both_values(self):
        a = scalar_struct({"x": numeric([1.0, 2.0]), "s": String((1, 1), ("p",))})
        b = scalar_struct({"x": numeric([1.0, 3.0]), "s": String((1, 1), ("q",))})
        diffs = compare(a, b, "AD")
        assert [(d.path, d.expected, d.actual) for d in diffs] == [
            ("AD.x(2)", format(_d(2.0), "016x"), format(_d(3.0), "016x")),
            ("AD.s(1)", "p", "q"),
        ]

    def test_a_size_difference_is_one_difference(self):
        (diff,) = compare(numeric([1.0, 2.0]), numeric([1.0, 2.0, 3.0]), "v")
        assert (diff.path, diff.what, diff.expected, diff.actual) == ("v", "size", [1, 2], [1, 3])

    def test_a_class_difference_is_one_difference(self):
        (diff,) = compare(numeric(1.0), numeric(np.float32(1.0)), "v")
        assert diff.what == "class"


def test_the_codec_imports_no_osprey():
    source = (PACKAGE_SRC / "osprey_facility" / "layers" / "mml" / "record.py").read_text()
    assert framework_imports(source, "record.py") == []
    assert record.__name__ == "osprey_facility.layers.mml.record"
