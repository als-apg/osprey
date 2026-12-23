"""``osprey_connectors.v2.record``: the bases every V2 record is built on."""

from __future__ import annotations

import copy
import json
import pickle
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta, timezone
from typing import Annotated, Literal

import pytest
from pydantic import ConfigDict, Field, ValidationError

from osprey_connectors.v2.record import (
    ForeignRecord,
    FrozenDict,
    FrozenTuple,
    Instant,
    Record,
    parse_instant,
)


class Sample(Record):
    count: int = 0
    names: FrozenTuple[str] = ()
    counts: FrozenDict[str, int] = {}
    nested: FrozenDict[str, FrozenDict[str, int] | None] | None = None


class Untyped(Record):
    value: object


class Stamp(Record):
    at: Instant


class Aliased(Record):
    value: int = Field(alias="v")


@pytest.mark.parametrize("given", ["1", 1.0, True])
def test_a_value_of_another_type_is_refused_even_when_it_converts(given):
    with pytest.raises(ValidationError):
        Sample(count=given)


def test_a_name_that_is_not_a_field_is_refused():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Sample.model_validate({"cuont": 1})


def test_an_error_names_the_field_and_not_the_value():
    with pytest.raises(ValidationError, match="count") as refused:
        Sample.model_validate({"count": "hunter2", "password": "hunter2"})
    assert "hunter2" not in str(refused.value)


def test_a_record_does_not_change_once_built():
    record = Sample(count=1)
    with pytest.raises(ValidationError, match="frozen"):
        record.count = 2


def test_a_field_with_an_alias_is_taken_under_either_name():
    assert Aliased(v=1) == Aliased(value=1)


def test_a_copy_takes_changes_and_validates_them():
    record = Sample(count=1, names=["a"])

    assert record.model_copy(update={"count": 2}) == Sample(count=2, names=["a"])
    assert record.count == 1
    with pytest.raises(ValidationError):
        record.model_copy(update={"count": "2"})
    with pytest.raises(ValidationError):
        record.model_copy(update={"cuont": 2})


def test_a_copy_keeps_which_fields_were_set():
    copied = Sample(count=1).model_copy(update={"names": ["a"]})
    assert copied.model_dump(exclude_unset=True) == {"count": 1, "names": ("a",)}


def test_a_copy_keeps_an_aliased_field():
    assert Aliased(v=1).model_copy() == Aliased(v=1)


@pytest.mark.parametrize("deep", [False, True])
def test_only_a_deep_copy_copies_what_an_untyped_field_holds(deep):
    record = Untyped(value=[1])
    copied = record.model_copy(deep=deep)
    assert copied == record
    assert (copied.value is not record.value) is deep


def test_a_record_is_never_built_unvalidated():
    with pytest.raises(TypeError, match="always validated"):
        Sample.model_construct(count="1")


@pytest.mark.parametrize(
    ("base", "by_name"), [(Record, False), (ForeignRecord, True)], ids=["record", "foreign"]
)
@pytest.mark.parametrize(
    ("rule", "value"),
    [
        ("strict", False),
        ("extra", "allow"),
        ("frozen", False),
        ("validate_default", False),
        ("validate_by_name", None),
        ("hide_input_in_errors", False),
    ],
)
def test_a_subclass_cannot_change_a_rule(base, by_name, rule, value):
    value = by_name if rule == "validate_by_name" else value
    with pytest.raises(TypeError, match=f"changes '{rule}'"):
        type("Loose", (base,), {"model_config": {rule: value}})


def test_a_subclass_may_set_what_is_not_a_rule():
    class Constants(Record):
        model_config = ConfigDict(ser_json_inf_nan="constants")

        value: float

    assert Constants(value=float("inf")).model_dump_json() == '{"value":Infinity}'


@pytest.mark.parametrize(
    "annotation",
    [
        list[int],
        list,
        dict[str, int],
        set[int],
        Mapping[str, int],
        Sequence[int],
        list[int] | None,
        tuple[list[int], ...],
        FrozenTuple[list[int]],
        FrozenDict[str, dict[str, int]],
        Annotated[list[int], Field(min_length=1)],
    ],
)
def test_a_field_of_a_mutable_collection_is_refused(annotation):
    with pytest.raises(TypeError, match="Holder.items holds .* which can change"):
        type("Holder", (Record,), {"__annotations__": {"items": annotation}})


@pytest.mark.parametrize(
    "annotation",
    [
        str,
        bytes,
        tuple[int, str],
        frozenset[int],
        Literal["a", "b"],
        FrozenTuple[FrozenDict[str, int]] | None,
        Annotated[FrozenDict[str, int], Field(min_length=1)],
    ],
)
def test_a_field_that_cannot_change_is_taken(annotation):
    holder = type("Holder", (Record,), {"__annotations__": {"items": annotation}})
    assert list(holder.model_fields) == ["items"]


def test_a_field_whose_type_is_defined_later_is_still_checked():
    class Early(Record):
        later: Later  # noqa: F821

    with pytest.raises(TypeError, match="Early.later holds"):
        Early.model_rebuild(_types_namespace={"Later": list[int]})


def test_a_foreign_record_skips_unknown_names_and_is_strict_otherwise():
    class Theirs(ForeignRecord):
        count: int

    theirs = Theirs.model_validate({"count": 1, "added_in_their_next_release": True})
    assert theirs.model_dump() == {"count": 1}
    with pytest.raises(ValidationError):
        Theirs.model_validate({"count": "1"})
    with pytest.raises(ValidationError, match="frozen"):
        theirs.count = 2


def test_a_foreign_record_reads_a_field_only_under_their_name_for_it():
    class Theirs(ForeignRecord):
        total: int = Field(default=0, alias="totalResults")

    assert Theirs.model_validate({"total": 999}).total == 0
    theirs = Theirs.model_validate({"totalResults": 3, "total": 999})
    assert theirs.total == 3
    assert theirs.model_copy() == theirs
    assert theirs.model_copy(update={"total": 4}).total == 4


def test_a_list_and_a_dict_given_are_held_frozen():
    record = Sample(names=["a", "b"], counts={"x": 1}, nested={"n": {"y": 2}, "m": None})

    assert record.names == ("a", "b")
    assert record.counts == {"x": 1}
    assert record.nested is not None
    inner = record.nested["n"]
    assert inner is not None
    for mapping in (record.counts, record.nested, inner):
        with pytest.raises(TypeError):
            mapping["z"] = 3  # type: ignore[index]
        for change in ("update", "pop", "setdefault", "popitem", "clear"):
            with pytest.raises(TypeError):
                getattr(mapping, change)()
        with pytest.raises(TypeError):
            mapping |= {"z": 3}  # type: ignore[operator]


def test_a_default_mapping_is_frozen_too():
    with pytest.raises(TypeError):
        Sample().counts["z"] = 1  # type: ignore[index]


def test_a_read_only_mapping_is_still_a_dict_to_every_reader():
    record = Sample(counts={"x": 1})

    assert isinstance(record.counts, dict)
    assert json.dumps(record.counts) == '{"x": 1}'
    assert record.counts | {"y": 2} == {"x": 1, "y": 2}


def test_the_json_form_is_plain_lists_and_dicts_and_reads_back():
    record = Sample(names=["a"], counts={"x": 1}, nested={"n": {"y": 2}})
    dumped = record.model_dump(mode="json")

    assert dumped == {"count": 0, "names": ["a"], "counts": {"x": 1}, "nested": {"n": {"y": 2}}}
    assert type(dumped["counts"]) is dict and type(dumped["nested"]["n"]) is dict
    assert Sample.model_validate_json(record.model_dump_json()) == record


def test_a_copy_and_a_pickle_are_equal_and_still_frozen():
    record = Sample(names=["a"], counts={"x": 1})

    for again in (copy.deepcopy(record), pickle.loads(pickle.dumps(record)), record.model_copy()):
        assert again == record
        with pytest.raises(TypeError):
            again.counts["z"] = 1  # type: ignore[index]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-12-18T12:00:00Z", datetime(2026, 12, 18, 12, tzinfo=UTC)),
        ("2026-12-18T12:00:00+00:00", datetime(2026, 12, 18, 12, tzinfo=UTC)),
        ("2026-12-18T04:00:00-08:00", datetime(2026, 12, 18, 12, tzinfo=UTC)),
    ],
)
def test_an_instant_with_an_offset_is_read_in_utc(text, expected):
    moment = parse_instant(text)
    assert moment == expected
    assert moment.utcoffset() == timedelta(0)


@pytest.mark.parametrize("text", ["2026-12-18T12:00:00", "not a time", "0001-01-01T00:00:00+01:00"])
def test_an_instant_with_no_offset_or_out_of_range_is_refused(text):
    with pytest.raises(ValueError):
        parse_instant(text)


def test_an_instant_field_holds_utc_and_writes_an_explicit_offset():
    pacific = timezone(timedelta(hours=-8))
    stamp = Stamp(at=datetime(2026, 12, 18, 4, tzinfo=pacific))

    assert stamp.at == datetime(2026, 12, 18, 12, tzinfo=UTC)
    assert stamp.at.tzinfo is UTC
    assert stamp.model_dump(mode="json") == {"at": "2026-12-18T12:00:00+00:00"}
    assert Stamp.model_validate_json(stamp.model_dump_json()) == stamp
    assert Stamp.model_validate({"at": "2026-12-18T12:00:00Z"}) == stamp


@pytest.mark.parametrize("given", [datetime(2026, 12, 18, 12), 1766059200.0, "2026-12-18T12:00:00"])
def test_an_instant_field_refuses_a_naive_time_a_number_and_an_offsetless_stamp(given):
    with pytest.raises(ValidationError):
        Stamp(at=given)
