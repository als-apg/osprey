"""Tests for the MML family-body normaliser.

Each rule of the normaliser has one case here, plus a mixed family. The
normaliser is what makes the ``.mat`` lane and the JSON lane produce the same
``ao.json``, so every spelling difference between the two lanes is pinned.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.io.matlab import MatlabFunction

from osprey_facility.layers.mml.loaders import LoadedInput
from osprey_facility.layers.mml.normalize import normalize_family


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # Channel keys and family arrays.
        # Empty and whitespace slots inside a list become None in place.
        pytest.param(
            {"Monitor": {"ChannelNames": ["A", "", "B", "   "]}},
            {"Monitor": {"ChannelNames": ["A", None, "B", None]}},
            id="blank_slots_become_none_with_index_preserved",
        ),
        # Padded char-matrix rows lose their trailing blanks, row by row.
        pytest.param(
            {"Monitor": {"ChannelNames": ["SR01:BPM1  ", "SR01:BPM10 "]}},
            {"Monitor": {"ChannelNames": ["SR01:BPM1", "SR01:BPM10"]}},
            id="char_matrix_rows_are_deblanked",
        ),
        # Family arrays under setup follow the same rule.
        pytest.param(
            {"setup": {"CommonNames": "BPM1", "MemberOf": ["BPM", ""]}},
            {"setup": {"CommonNames": ["BPM1"], "MemberOf": ["BPM", None]}},
            id="family_arrays_in_setup_are_scoped_too",
        ),
        # An N-row DeviceList keeps its row structure.
        pytest.param(
            {"DeviceList": [[1, 1], [1, 2], [2, 1]]},
            {"DeviceList": [[1, 1], [1, 2], [2, 1]]},
            id="n_row_list_stays_n_row",
        ),
        # A 1-row DeviceList is not flattened.
        pytest.param(
            {"DeviceList": [[1, 1]]}, {"DeviceList": [[1, 1]]}, id="one_row_list_stays_one_row"
        ),
        # Only strings are wrapped; a numeric scalar keeps its shape.
        pytest.param(
            {"ElementList": 3}, {"ElementList": 3}, id="numeric_scalar_array_is_not_wrapped"
        ),
        # Strings outside the scoped keys.
        # A scalar string outside the scoped keys is not deblanked.
        pytest.param(
            {"Description": "Beam position "},
            {"Description": "Beam position "},
            id="description_with_trailing_blank_is_untouched",
        ),
        # Char-matrix rows are deblanked under any key, but blank rows stay strings.
        pytest.param(
            {"Description": ["line one  ", "   "]},
            {"Description": ["line one", ""]},
            id="char_matrix_rows_outside_scoped_keys_are_deblanked",
        ),
        # Keys the normaliser does not know keep their values.
        pytest.param(
            {"WeirdKey": {"nested": [1, "two", {"x": None}]}, "Mode": "Simulator"},
            {"WeirdKey": {"nested": [1, "two", {"x": None}]}, "Mode": "Simulator"},
            id="unknown_keys_pass_through_verbatim",
        ),
        # Scalars.
        # A string that merely contains inf is left alone.
        pytest.param(
            {"Description": "info"},
            {"Description": "info"},
            id="non_matching_string_is_not_a_number",
        ),
        # Finite numbers keep their value.
        pytest.param(
            {"Range": [-10.5, 10]}, {"Range": [-10.5, 10]}, id="finite_numbers_pass_through"
        ),
        # Function handles.
        # A dict carrying function_handle is a handle whatever its key.
        pytest.param(
            {
                "SetpointGolden": {
                    "HW2PhysicSDcn": {
                        "function_handle": {
                            "function": "hw2at",
                            "type": "simple",
                            "file": "/mml/hw2at.m",
                        },
                        "matlabroot": "/opt/matlab",
                        "sentinel": "@",
                        "separator": "/",
                    }
                }
            },
            {"SetpointGolden": {"HW2PhysicSDcn": {"$fn": "hw2at", "file": "/mml/hw2at.m"}}},
            id="function_handle_dict_under_typo_key",
        ),
        # A string function_handle is the function name.
        pytest.param(
            {"Monitor": {"HW2PhysicsFcn": {"function_handle": "amp2k"}}},
            {"Monitor": {"HW2PhysicsFcn": {"$fn": "amp2k", "file": None}}},
            id="function_handle_as_string",
        ),
        # A dict already carrying $fn is reduced to the canonical pair.
        pytest.param(
            {"Anything": {"$fn": "k2amp", "file": "/x/k2amp.m", "extra": 1}},
            {"Anything": {"$fn": "k2amp", "file": "/x/k2amp.m"}},
            id="dollar_fn_dict_is_canonicalised",
        ),
        # A $fn dict with no file gets file None.
        pytest.param(
            {"Anything": {"$fn": "k2amp"}},
            {"Anything": {"$fn": "k2amp", "file": None}},
            id="dollar_fn_dict_without_file",
        ),
        # The key-suffix rule applies only to keys ending in Fcn.
        pytest.param(
            {"Setpoint": {"Units": "k2amp", "Count": 1}},
            {"Setpoint": {"Units": "k2amp", "Count": 1}},
            id="bare_string_under_other_key_is_not_a_handle",
        ),
        # Handles (graphics handles) never reach the output.
        pytest.param(
            {"Monitor": {"Handles": [1.0, 2.0], "Units": "Hardware"}},
            {"Monitor": {"Units": "Hardware"}},
            id="handles_key_is_dropped",
        ),
    ],
)
def test_one_rule_on_one_body(body, expected):
    """Each row is one rule: the body as a loader decodes it, and its canonical spelling."""
    assert normalize_family(body) == expected


class TestChannelKeysAndFamilyArrays:
    """Bare strings and blank slots under channel keys and family arrays."""

    @pytest.mark.parametrize(
        ("key", "bare", "slots"),
        [
            # A non-empty bare string under ChannelNames becomes a one-slot list.
            pytest.param("ChannelNames", "PV", ["PV"], id="bare-channel-name"),
            # TangoNames is a channel key like ChannelNames.
            pytest.param("TangoNames", "a/b/c", ["a/b/c"], id="tango-names"),
        ],
    )
    def test_bare_channel_name_becomes_one_slot_list(self, key, bare, slots):
        assert normalize_family({"Monitor": {key: bare}}) == {"Monitor": {key: slots}}

    @pytest.mark.parametrize(
        "bare",
        [
            # An empty bare string is the JSON exporter's spelling of an empty char.
            pytest.param("", id="empty"),
            # A whitespace-only bare string is also an empty char.
            pytest.param("   ", id="whitespace"),
        ],
    )
    def test_empty_bare_channel_string_becomes_empty_list(self, bare):
        assert normalize_family({"Monitor": {"ChannelNames": bare}}) == {
            "Monitor": {"ChannelNames": []}
        }

    @pytest.mark.parametrize(
        "key",
        [
            "DeviceList",
            "CommonNames",
            "ElementList",
            "Position",
            "Status",
            "DeviceType",
            "MemberOf",
        ],
    )
    def test_family_array_bare_string_becomes_list(self, key):
        """Every family array wraps a bare string into a one-slot list."""
        assert normalize_family({key: "x"}) == {key: ["x"]}


class TestOtherStrings:
    """Strings outside the scoped keys pass through unchanged."""

    @pytest.mark.parametrize(
        "family",
        [
            # Units is a TEXT scalar and stays a string.
            pytest.param({"Monitor": {"Units": "Hardware"}}, id="units_string_passes_through"),
            # An empty DataType stays '' rather than becoming a list.
            pytest.param({"Monitor": {"DataType": ""}}, id="empty_scalar_stays_empty_string"),
        ],
    )
    def test_a_string_passes_through(self, family):
        """A string scalar outside the scoped keys comes back as it went in."""
        assert normalize_family(copy.deepcopy(family)) == family


class TestScalars:
    """MATLAB logicals and non-finite numbers."""

    def test_bool_becomes_int(self):
        """A MATLAB logical becomes an int."""
        out = normalize_family({"Monitor": {"Special": True, "Other": False}})
        assert out == {"Monitor": {"Special": 1, "Other": 0}}
        assert [type(value) for value in out["Monitor"].values()] == [int, int]

    def test_numpy_bool_becomes_int(self):
        """A numpy logical becomes an int."""
        out = normalize_family({"Flag": np.bool_(True)})
        assert out == {"Flag": 1}
        assert type(out["Flag"]) is int

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(math.inf, "Inf"), (-math.inf, "-Inf"), (math.nan, "NaN")],
    )
    def test_python_non_finite_floats(self, value, expected):
        """Python non-finite floats become their canonical strings."""
        assert normalize_family({"Range": [value]}) == {"Range": [expected]}

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(np.float64("inf"), "Inf"), (np.float32("-inf"), "-Inf"), (np.float64("nan"), "NaN")],
    )
    def test_numpy_non_finite_floats(self, value, expected):
        """numpy non-finite floats become their canonical strings."""
        assert normalize_family({"Tol": value}) == {"Tol": expected}

    @pytest.mark.parametrize(
        ("value", "expected"),
        [("inf", "Inf"), ("-inf", "-Inf"), ("NaN", "NaN"), ("Infinity", "Inf")],
    )
    def test_non_finite_string_spellings(self, value, expected):
        """Every quoted spelling of a non-finite value is canonicalised."""
        assert normalize_family({"Monitor": {"Range": [value]}}) == {
            "Monitor": {"Range": [expected]}
        }

    @pytest.mark.parametrize(
        ("token", "expected"),
        [("-Infinity", "-Inf"), ("+inf", "Inf"), ("nan", "NaN")],
    )
    def test_json_parse_constant_tokens(self, token, expected):
        """The bare JSON tokens parse_constant hands over are canonicalised."""
        assert normalize_family({"Range": token}) == {"Range": expected}

    def test_integral_floats_in_index_arrays_become_ints(self):
        """A MATLAB double index is written as the JSON lane writes it: an ``int``."""
        body = {
            "DeviceList": np.array([[1.0, 1.0], [1.0, 2.0]]),
            "ElementList": [1.0, 2.0],
            "Status": [1.0, 0.0],
            "setup": {"DeviceList": [[2.0, 1.0]]},
        }
        out = normalize_family(body)
        assert out["DeviceList"] == [[1, 1], [1, 2]]
        assert out["ElementList"] == [1, 2]
        assert out["Status"] == [1, 0]
        assert out["setup"]["DeviceList"] == [[2, 1]]
        rows = [*out["DeviceList"], out["ElementList"], out["Status"], *out["setup"]["DeviceList"]]
        assert all(type(v) is int for row in rows for v in row)

    def test_non_integral_and_other_floats_keep_their_type(self):
        """Only integral values under index or status arrays change; every other float stays."""
        out = normalize_family({"ElementList": [1.5, 2.0], "Position": [1.0, 2.0], "Gain": 2.0})
        assert out["ElementList"] == [1.5, 2]
        assert type(out["ElementList"][0]) is float
        assert out["Position"] == [1.0, 2.0] and type(out["Position"][0]) is float
        assert type(out["Gain"]) is float


class TestFunctionHandles:
    """Function handles in every shape they arrive in."""

    @pytest.mark.parametrize(
        ("key", "value", "fn"),
        [
            # A bare string under a *Fcn key is the handle's name.
            pytest.param("Physics2HWFcn", "k2amp", "k2amp", id="bare-string"),
            # The integer 1 under a *Fcn key is an anonymous handle.
            pytest.param("HW2PhysicsFcn", 1, None, id="integer-one"),
        ],
    )
    def test_bare_value_under_fcn_key(self, key, value, fn):
        assert normalize_family({"Setpoint": {key: value}}) == {
            "Setpoint": {key: {"$fn": fn, "file": None}}
        }

    def test_matlab_function_value(self):
        """A scipy MatlabFunction is decoded by its value shape."""
        inner = np.empty((1, 1), dtype=[("function", object), ("type", object), ("file", object)])
        inner[0, 0] = (np.array(["amp2k"]), np.array(["simple"]), np.array(["/mml/amp2k.m"]))
        outer = np.empty(
            (1, 1),
            dtype=[
                ("matlabroot", object),
                ("separator", object),
                ("sentinel", object),
                ("function_handle", object),
            ],
        )
        outer[0, 0] = (np.array(["/opt/matlab"]), np.array(["/"]), np.array(["@"]), inner)
        body = {"Monitor": {"HW2PhysicsFcn": MatlabFunction(outer)}}
        assert normalize_family(body) == {
            "Monitor": {"HW2PhysicsFcn": {"$fn": "amp2k", "file": "/mml/amp2k.m"}}
        }


class TestPurity:
    """The normaliser is a pure function."""

    def test_input_is_not_mutated(self):
        """Normalising leaves the caller's body untouched."""
        body = {"Monitor": {"ChannelNames": "PV", "Handles": 1, "Status": True}}
        before = copy.deepcopy(body)
        normalize_family(body)
        assert body == before


class TestMixedFamily:
    """A family carrying many rules at once."""

    def test_the_documented_example(self):
        """The example from the task description holds."""
        out = normalize_family(
            {"Monitor": {"ChannelNames": "PV", "Units": "Amps", "DataType": "", "Status": True}}
        )
        assert out == {
            "Monitor": {"ChannelNames": ["PV"], "Units": "Amps", "DataType": "", "Status": 1}
        }
        assert type(out["Monitor"]["Status"]) is int

    def test_mixed_family(self):
        """Channel keys, family arrays, handles and non-finite values together."""
        body = {
            "FamilyName": "HCM",
            "MemberOf": ["HCM", "Magnet", "  "],
            "DeviceList": [[1, 1], [1, 2]],
            "Status": [True, False],
            "CommonNames": ["HCM1 ", "HCM2 "],
            "Monitor": {
                "Mode": "Simulator",
                "ChannelNames": ["SR:HCM1:AM ", "   "],
                "Units": "Hardware",
                "HW2PhysicsFcn": "amp2k",
                "Range": ["-inf", "inf"],
                "Handles": [0.0],
            },
            "Setpoint": {
                "TangoNames": "",
                "Physics2HWFcn": 1,
                "Tol": math.nan,
            },
            "Unknown": {"keep": "me "},
        }
        assert normalize_family(body) == {
            "FamilyName": "HCM",
            "MemberOf": ["HCM", "Magnet", None],
            "DeviceList": [[1, 1], [1, 2]],
            "Status": [1, 0],
            "CommonNames": ["HCM1", "HCM2"],
            "Monitor": {
                "Mode": "Simulator",
                "ChannelNames": ["SR:HCM1:AM", None],
                "Units": "Hardware",
                "HW2PhysicsFcn": {"$fn": "amp2k", "file": None},
                "Range": ["-Inf", "Inf"],
            },
            "Setpoint": {
                "TangoNames": [],
                "Physics2HWFcn": {"$fn": None, "file": None},
                "Tol": "NaN",
            },
            "Unknown": {"keep": "me "},
        }


class TestLoadedInput:
    """The value object both loaders return."""

    def test_fields(self, tmp_path: Path):
        """LoadedInput carries ao, ad, export, system_keyed and source."""
        li = LoadedInput(
            ao={"BPM": {}}, ad=None, export=None, system_keyed=False, source=tmp_path / "x.mat"
        )
        assert li.ao == {"BPM": {}}
        assert li.ad is None
        assert li.export is None
        assert li.system_keyed is False
        assert li.source == tmp_path / "x.mat"
