"""``osprey_connectors.v2.model``: the bases every V2 record is built on."""

from __future__ import annotations

import copy
import json
import pickle
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import Field, ValidationError

from osprey_connectors.v2.model import (
    FrozenModel,
    FrozenTuple,
    Instant,
    ReadOnlyMapping,
    empty_mapping,
    evolve,
    parse_instant,
)


class Record(FrozenModel):
    count: int = 0
    names: FrozenTuple[str] = ()
    counts: ReadOnlyMapping[str, int] = Field(default_factory=empty_mapping)
    nested: ReadOnlyMapping[str, ReadOnlyMapping[str, int] | None] | None = None


class Stamp(FrozenModel):
    at: Instant


class Aliased(FrozenModel):
    value: int = Field(alias="v")


@pytest.mark.parametrize("given", ["1", 1.0, True])
def test_a_value_of_another_type_is_refused_even_when_it_converts(given):
    with pytest.raises(ValidationError):
        Record(count=given)


def test_a_name_that_is_not_a_field_is_refused():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Record.model_validate({"cuont": 1})


def test_a_record_does_not_change_once_built():
    record = Record(count=1)
    with pytest.raises(ValidationError, match="frozen"):
        record.count = 2


def test_a_field_with_an_alias_is_taken_under_either_name():
    assert Aliased(v=1) == Aliased(value=1)


def test_evolve_copies_with_changes_and_validates_them():
    record = Record(count=1, names=["a"])

    assert evolve(record, count=2) == Record(count=2, names=["a"])
    assert record.count == 1
    with pytest.raises(ValidationError):
        evolve(record, count="2")
    with pytest.raises(ValidationError):
        evolve(record, cuont=2)


def test_evolve_keeps_an_aliased_field():
    assert evolve(Aliased(v=1)) == Aliased(v=1)


def test_a_list_and_a_dict_given_are_held_frozen():
    record = Record(names=["a", "b"], counts={"x": 1}, nested={"n": {"y": 2}, "m": None})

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
        Record().counts["z"] = 1  # type: ignore[index]


def test_a_read_only_mapping_is_still_a_dict_to_every_reader():
    record = Record(counts={"x": 1})

    assert isinstance(record.counts, dict)
    assert json.dumps(record.counts) == '{"x": 1}'
    assert record.counts | {"y": 2} == {"x": 1, "y": 2}


def test_the_json_form_is_plain_lists_and_dicts_and_reads_back():
    record = Record(names=["a"], counts={"x": 1}, nested={"n": {"y": 2}})
    dumped = record.model_dump(mode="json")

    assert dumped == {"count": 0, "names": ["a"], "counts": {"x": 1}, "nested": {"n": {"y": 2}}}
    assert type(dumped["counts"]) is dict and type(dumped["nested"]["n"]) is dict
    assert Record.model_validate_json(record.model_dump_json()) == record


def test_a_copy_and_a_pickle_are_equal_and_still_frozen():
    record = Record(names=["a"], counts={"x": 1})

    for again in (copy.deepcopy(record), pickle.loads(pickle.dumps(record)), evolve(record)):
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
