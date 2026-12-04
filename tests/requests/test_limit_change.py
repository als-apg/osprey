"""Tests for the limits file edit behind a prepared limit change."""

from __future__ import annotations

import difflib
import math
from pathlib import Path

import pytest
import yaml
from ruamel.yaml import YAML

from osprey.requests.limit_change import LimitChange, NotPreparable, prepare_limit_change

DEMO_LIMITS = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "osprey"
    / "templates"
    / "facilities"
    / "example"
    / "limits.yaml"
)

BLOCK = """\
# Facility write limits.
records:
# The corrector current stays within [-12, 12].
- address: SR:MAG:HCM:01:CURRENT:SP
  min_value: -12.0   # supply floor
  max_value: 12.0    # supply ceiling
  max_step: 0.5
  confirm: false

# Integer bounds.
- address: SR:RF:TAP:01:SP
  min_value: 0
  max_value: 12
- address: SR:VAC:ION-PUMP:01:VOLTAGE:SP
  writable: false
- address: SR:VAC:ION-PUMP:02:VOLTAGE:SP
  min_value: 0.0
  max_value: 7000.0
  writable: false
- address: SR:MAG:QF:01:CURRENT:SP
  max_value: 100.0
"""

FLOW = """\
records:
  # Flow records, indented sequence.
  - {address: BTS:MAG:HCM:01:CURRENT:SP, min_value: -10.0, max_value: 10.0}  # first
  - {address: BTS:MAG:HCM:02:CURRENT:SP, min_value: -10.0, max_value: 10.0, max_step: 0.1}
  - {address: BTS:MAG:HCM:03:CURRENT:SP, min_value: -10.0, max_value: 10.0}
"""


def _plain(text: str):
    return yaml.safe_load(text)


def _changed_lines(old: str, new: str) -> list[tuple[str, str]]:
    """The (removed, added) line pairs between two texts."""
    diff = [
        line
        for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
        if not line.startswith(("---", "+++", "@@"))
    ]
    removed = [line[1:] for line in diff if line.startswith("-")]
    added = [line[1:] for line in diff if line.startswith("+")]
    assert len(removed) == len(added)
    return list(zip(removed, added, strict=True))


def _expect_same_except(old: str, new: str, address: str, field: str, value) -> None:
    """The new text parses to the old data with one field of one record changed."""
    before = _plain(old)
    after = _plain(new)
    for record in before["records"]:
        if record.get("address") == address:
            record[field] = value
    assert after == before


def _change(text: str, channel: str, value) -> LimitChange:
    result = prepare_limit_change(text, channel, value)
    assert isinstance(result, LimitChange), result
    return result


def _refusal(text: str, channel: str, value) -> str:
    result = prepare_limit_change(text, channel, value)
    assert isinstance(result, NotPreparable), result
    assert result.reason
    return result.reason


# --- Block style ---------------------------------------------------------------


def test_value_above_max_moves_max():
    result = _change(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", 14.0)
    assert (result.field, result.old, result.new) == ("max_value", 12.0, 14.0)
    assert _changed_lines(BLOCK, result.text) == [
        ("  max_value: 12.0    # supply ceiling", "  max_value: 14.0    # supply ceiling")
    ]
    _expect_same_except(BLOCK, result.text, "SR:MAG:HCM:01:CURRENT:SP", "max_value", 14.0)


def test_value_below_min_moves_min():
    result = _change(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", -13.25)
    assert (result.field, result.old, result.new) == ("min_value", -12.0, -13.25)
    assert _changed_lines(BLOCK, result.text) == [
        ("  min_value: -12.0   # supply floor", "  min_value: -13.25   # supply floor")
    ]
    _expect_same_except(BLOCK, result.text, "SR:MAG:HCM:01:CURRENT:SP", "min_value", -13.25)


def test_every_other_byte_is_kept():
    """Comments, blank lines, key order and other records are untouched."""
    result = _change(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", 14.0)
    assert result.text == BLOCK.replace("max_value: 12.0 ", "max_value: 14.0 ", 1)


def test_max_step_writable_confirm_never_change():
    result = _change(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", 30.0)
    record = _plain(result.text)["records"][0]
    assert record["max_step"] == 0.5
    assert record["confirm"] is False
    assert "writable" not in record


def test_crlf_line_endings_are_kept():
    text = BLOCK.replace("\n", "\r\n")
    result = _change(text, "SR:MAG:HCM:01:CURRENT:SP", 14.0)
    assert result.text == text.replace("max_value: 12.0 ", "max_value: 14.0 ", 1)


# --- Flow style ----------------------------------------------------------------


def test_flow_record_max():
    result = _change(FLOW, "BTS:MAG:HCM:02:CURRENT:SP", 10.5)
    assert (result.field, result.old, result.new) == ("max_value", 10.0, 10.5)
    assert _changed_lines(FLOW, result.text) == [
        (
            "  - {address: BTS:MAG:HCM:02:CURRENT:SP, min_value: -10.0, max_value: 10.0, max_step: 0.1}",
            "  - {address: BTS:MAG:HCM:02:CURRENT:SP, min_value: -10.0, max_value: 10.5, max_step: 0.1}",
        )
    ]
    _expect_same_except(FLOW, result.text, "BTS:MAG:HCM:02:CURRENT:SP", "max_value", 10.5)


def test_flow_record_min_keeps_trailing_comment():
    result = _change(FLOW, "BTS:MAG:HCM:01:CURRENT:SP", -11.0)
    assert _changed_lines(FLOW, result.text) == [
        (
            "  - {address: BTS:MAG:HCM:01:CURRENT:SP, min_value: -10.0, max_value: 10.0}  # first",
            "  - {address: BTS:MAG:HCM:01:CURRENT:SP, min_value: -11.0, max_value: 10.0}  # first",
        )
    ]


# --- The demo limits file ------------------------------------------------------


def test_demo_file_block_record():
    text = DEMO_LIMITS.read_text(encoding="utf-8")
    result = _change(text, "SR:RF:CAVITY:01:FREQUENCY:SP", 500.9)
    assert (result.field, result.old, result.new) == ("max_value", 500.8, 500.9)
    assert _changed_lines(text, result.text) == [("  max_value: 500.8", "  max_value: 500.9")]
    _expect_same_except(text, result.text, "SR:RF:CAVITY:01:FREQUENCY:SP", "max_value", 500.9)


def test_demo_file_flow_record():
    text = DEMO_LIMITS.read_text(encoding="utf-8")
    result = _change(text, "SR:MAG:VCM:40:CURRENT:SP", -12.5)
    assert (result.field, result.old, result.new) == ("min_value", -12.0, -12.5)
    assert _changed_lines(text, result.text) == [
        (
            "- {address: SR:MAG:VCM:40:CURRENT:SP, min_value: -12.0, max_value: 12.0}",
            "- {address: SR:MAG:VCM:40:CURRENT:SP, min_value: -12.5, max_value: 12.0}",
        )
    ]
    _expect_same_except(text, result.text, "SR:MAG:VCM:40:CURRENT:SP", "min_value", -12.5)


def test_demo_file_blocked_channel_is_not_preparable():
    text = DEMO_LIMITS.read_text(encoding="utf-8")
    reason = _refusal(text, "SR:VAC:ION-PUMP:01:VOLTAGE:SP", 5.0)
    assert "writable" in reason


# --- How the number is written -------------------------------------------------


def test_integral_value_against_int_bound_writes_an_int():
    result = _change(BLOCK, "SR:RF:TAP:01:SP", 14.0)
    assert _changed_lines(BLOCK, result.text) == [("  max_value: 12", "  max_value: 14")]
    assert result.new == 14
    assert isinstance(result.new, int)
    assert isinstance(_plain(result.text)["records"][1]["max_value"], int)


def test_fractional_value_against_int_bound_writes_a_float():
    result = _change(BLOCK, "SR:RF:TAP:01:SP", 12.5)
    assert _changed_lines(BLOCK, result.text) == [("  max_value: 12", "  max_value: 12.5")]
    assert result.new == 12.5


def test_int_value_against_float_bound_writes_a_float():
    result = _change(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", 14)
    assert "max_value: 14.0 " in result.text
    assert result.new == 14.0
    assert isinstance(result.new, float)


def test_int_value_against_int_bound_writes_an_int():
    result = _change(BLOCK, "SR:RF:TAP:01:SP", -3)
    assert (result.field, result.old, result.new) == ("min_value", 0, -3)
    assert _changed_lines(BLOCK, result.text) == [("  min_value: 0", "  min_value: -3")]


def test_float_is_written_at_its_shortest_round_trip():
    result = _change(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", 0.1 + 12.2)
    assert result.new == 0.1 + 12.2
    assert _plain(result.text)["records"][0]["max_value"] == 0.1 + 12.2


def test_exponent_float_reads_as_a_float_in_yaml_1_1():
    """A large value keeps a decimal point, so PyYAML reads it as a float."""
    result = _change(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", 1e20)
    written = _plain(result.text)["records"][0]["max_value"]
    assert isinstance(written, float)
    assert written == 1e20
    assert "max_value: 1.0e+20" in result.text


# --- Not preparable ------------------------------------------------------------


def test_value_inside_bounds():
    reason = _refusal(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", 3.0)
    assert "already admit" in reason


@pytest.mark.parametrize("value", [12.0, -12.0])
def test_value_on_a_bound_is_inside(value):
    assert "already admit" in _refusal(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", value)


def test_unlisted_channel():
    reason = _refusal(BLOCK, "SR:MAG:NOPE:01:SP", 14.0)
    assert "no record" in reason
    assert "SR:MAG:NOPE:01:SP" in reason


def test_record_without_both_bounds():
    reason = _refusal(BLOCK, "SR:MAG:QF:01:CURRENT:SP", 140.0)
    assert "min_value and max_value" in reason


def test_record_with_a_null_bound():
    text = "records:\n- {address: A:B, min_value: null, max_value: 1.0}\n"
    assert "min_value and max_value" in _refusal(text, "A:B", 2.0)


def test_record_with_a_quoted_bound():
    text = "records:\n- {address: A:B, min_value: '0.0', max_value: 1.0}\n"
    assert "min_value and max_value" in _refusal(text, "A:B", 2.0)


def test_record_marked_not_writable():
    reason = _refusal(BLOCK, "SR:VAC:ION-PUMP:02:VOLTAGE:SP", 8000.0)
    assert "writable" in reason


def test_channel_listed_twice():
    text = "records:\n- {address: A:B, min_value: 0.0, max_value: 1.0}\n" + (
        "- {address: A:B, min_value: 0.0, max_value: 2.0}\n"
    )
    assert "more than once" in _refusal(text, "A:B", 5.0)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_value(value):
    assert "finite" in _refusal(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", value)


@pytest.mark.parametrize("value", ["14", None, True, [14.0], {"v": 14.0}])
def test_non_numeric_value(value):
    assert "not a number" in _refusal(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", value)


@pytest.mark.parametrize(
    "text",
    [
        "records: [\n",
        "records:\n- {address: A:B, min_value: 0.0\n",
        "records:\n  - address: A:B\n    address: A:B\n",
        "\t- bad",
    ],
)
def test_malformed_yaml(text):
    assert "not valid YAML" in _refusal(text, "A:B", 5.0)
    assert prepare_limit_change(text, "A:B", 5.0).file_unusable is True


@pytest.mark.parametrize("text", ["", "records: 3\n", "- a\n- b\n", "other: {}\n"])
def test_no_records_list(text):
    assert "records" in _refusal(text, "A:B", 5.0)
    assert prepare_limit_change(text, "A:B", 5.0).file_unusable is True


ANCHORED = (
    "records:\n"
    "- {address: A:B, min_value: 0.0, max_value: &top 1.0}\n"
    "- {address: C:D, min_value: 0.0, max_value: *top}\n"
)


@pytest.mark.parametrize(
    ("text", "channel", "value"),
    [
        (BLOCK, "SR:NOT:LISTED:SP", 5.0),
        ("records:\n" + "- {address: A:B, min_value: 0.0, max_value: 2.0}\n" * 2, "A:B", 5.0),
        (BLOCK, "SR:VAC:ION-PUMP:01:VOLTAGE:SP", 5.0),
        (BLOCK, "SR:MAG:QF:01:CURRENT:SP", 500.0),
        (BLOCK, "SR:MAG:HCM:01:CURRENT:SP", 1.0),
        (BLOCK, "SR:MAG:HCM:01:CURRENT:SP", "14"),
        (BLOCK, "SR:MAG:HCM:01:CURRENT:SP", math.nan),
        (ANCHORED, "A:B", 5.0),
        ("records:\n- {address: A:B, min_value: 0.0, max_value: 1.0, colour: red}\n", "A:B", 5.0),
    ],
    ids=[
        "no-record",
        "listed-twice",
        "not-writable",
        "missing-bound",
        "already-admitted",
        "not-a-number",
        "not-finite",
        "not-in-place",
        "fails-schema",
    ],
)
def test_a_reason_about_the_record_or_the_value_is_not_the_files(text, channel, value):
    result = prepare_limit_change(text, channel, value)
    assert isinstance(result, NotPreparable), result
    assert result.file_unusable is False


def test_schema_validation_of_the_changed_record():
    """A record the facility schema rejects is not prepared."""
    text = "records:\n- {address: A:B, min_value: 0.0, max_value: 1.0, colour: red}\n"
    reason = _refusal(text, "A:B", 5.0)
    assert "schema" in reason
    assert "colour" in reason


@pytest.mark.parametrize("channel", ["A:B", "C:D"])
def test_anchored_bound_shared_by_two_records_is_not_edited(channel):
    """A bound another record shares is refused, not written."""
    text = (
        "records:\n"
        "- {address: A:B, min_value: 0.0, max_value: &top 1.0}\n"
        "- {address: C:D, min_value: 0.0, max_value: *top}\n"
    )
    assert "in place" in _refusal(text, channel, 5.0)


def test_tagged_bound_is_not_edited():
    text = "records:\n- {address: A:B, min_value: 0.0, max_value: !!float 1}\n"
    assert "in place" in _refusal(text, "A:B", 5.0)


def test_bound_on_its_own_line_is_edited():
    text = "records:\n- address: A:B\n  min_value: 0.0\n  max_value:\n    1.0\n"
    result = _change(text, "A:B", 2.5)
    assert result.text == text.replace("    1.0", "    2.5")


def test_result_validates_against_limit_record():
    from osprey_facility.schema import core

    result = _change(BLOCK, "SR:MAG:HCM:01:CURRENT:SP", 14.0)
    for record in _plain(result.text)["records"]:
        core.LimitRecord.model_validate(record)


def test_output_parses_the_same_under_ruamel():
    """The edited text loads under the round-trip parser the repo writes with."""
    result = _change(FLOW, "BTS:MAG:HCM:03:CURRENT:SP", 10.25)
    data = YAML(typ="rt").load(result.text)
    assert data["records"][2]["max_value"] == 10.25
    assert data["records"][2].fa.flow_style()
