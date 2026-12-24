"""``osprey_connectors.v2.channels``: the records a reader of channels gives."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
from pydantic import ValidationError

from osprey_connectors.v2.channels import Reading

AT = datetime(2026, 12, 23, 22, 42, tzinfo=UTC)


def _reading(value: object) -> Reading:
    return Reading(at=AT, value=value, severity=0, alarm="NO_ALARM")


def test_an_array_is_held_as_it_was_and_never_changes():
    given = np.array([[1, 2], [3, 4]], dtype=np.uint16)
    held = _reading(given).value
    given[0, 0] = 9
    assert held.tolist() == [[1, 2], [3, 4]]
    assert held.dtype == np.uint16
    with pytest.raises(ValueError, match="read-only"):
        held[0, 0] = 9
    with pytest.raises(ValueError, match="WRITEABLE"):
        held.setflags(write=True)


@pytest.mark.parametrize("value", [np.array([]), np.array(["a", "bc"]), 1, True, 1.5, "on"])
def test_a_value_keeps_its_kind(value):
    held = _reading(value).value
    assert type(held) is type(value)
    assert np.array_equal(held, value)


@pytest.mark.parametrize("value", [None, [1, 2], (1, 2), {"a": 1}])
def test_anything_else_is_no_value(value):
    with pytest.raises(ValidationError):
        _reading(value)


def test_readings_compare_by_what_they_say():
    pair = np.array([1.0, 2.0])
    assert _reading(pair) == _reading(pair.copy())
    assert _reading(pair) != _reading(np.array([1.0, 3.0]))
    assert _reading(1) != _reading(np.array(1))
    assert _reading(1) != _reading(2)
    assert _reading(1) != _reading(1).model_copy(update={"severity": 1})
    assert _reading(1) != 1


def test_an_array_is_written_as_a_list():
    assert _reading(np.array([1.5, 2.5])).model_dump(mode="json")["value"] == [1.5, 2.5]
