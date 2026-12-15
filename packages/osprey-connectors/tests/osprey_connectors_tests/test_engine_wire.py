"""The engine wire codec: what an engine call's values become on the way through JSON."""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path, PurePosixPath

import numpy as np
import pytest

from osprey_connectors.simulation._engine_wire import (
    EngineRecord,
    EngineWireError,
    decode,
    encode,
)


@dataclasses.dataclass(frozen=True)
class Slot:
    address: str
    field: str
    value_range: tuple[float, float] | None
    options: tuple[float, ...] | None = None
    element: str | None = None
    scope: str = "address"


@dataclasses.dataclass(frozen=True)
class Outer:
    name: str
    inner: Slot
    table: dict[int, float]


@dataclasses.dataclass
class Mutable:
    x: int


def _through(value: object) -> object:
    """What the far side of the wire receives: encode, strict JSON, decode."""
    text = json.dumps(encode(value), allow_nan=False)
    return decode(json.loads(text))


@pytest.mark.parametrize(
    "value",
    [None, True, False, 0, -7, 2**70, 1.5, -0.25, "", "SR:QF1", [], [1, "a", None], {}, {"a": 1}],
)
def test_plain_json_values_cross_unchanged(value: object) -> None:
    assert encode(value) == value
    back = _through(value)
    assert back == value
    assert type(back) is type(value)


def test_a_tuple_stays_a_tuple_and_a_list_a_list() -> None:
    value = ((1, 2), [3, (4, 5)], ())
    back = _through(value)
    assert back == value
    assert type(back) is tuple
    assert type(back[1]) is list
    assert type(back[1][1]) is tuple
    assert back[2] == ()


@pytest.mark.parametrize("path", [Path("/data/sr.lat"), PurePosixPath("rel/deck.m")])
def test_a_path_comes_back_a_path(path: object) -> None:
    back = _through(path)
    assert isinstance(back, Path)
    assert str(back) == str(path)


@pytest.mark.parametrize("value", [math.inf, -math.inf])
def test_an_infinite_float_crosses(value: float) -> None:
    back = _through(value)
    assert type(back) is float
    assert back == value


def test_nan_crosses_as_nan() -> None:
    back = _through([math.nan, 1.0])
    assert math.isnan(back[0])
    assert back[1] == 1.0


def test_a_set_and_a_frozenset_keep_their_kind() -> None:
    assert _through({1, 2, 3}) == {1, 2, 3}
    assert type(_through({"a"})) is set
    back = _through(frozenset({(1, 2), "x"}))
    assert type(back) is frozenset
    assert back == frozenset({(1, 2), "x"})


def test_a_map_with_non_string_keys_keeps_its_keys() -> None:
    value = {1: "a", (2, 3): "b", 4.5: [1], None: {"z": 1}}
    back = _through(value)
    assert back == value
    assert type(back) is dict


def test_a_mapping_that_is_not_a_dict_arrives_as_a_dict() -> None:
    back = _through(OrderedDict([("b", 1), ("a", 2)]))
    assert back == {"b": 1, "a": 2}
    assert type(back) is dict


def test_a_string_key_that_looks_like_a_tag_is_not_mistaken_for_one() -> None:
    value = {"$tuple": [1, 2]}
    back = _through(value)
    assert back == value
    assert type(back["$tuple"]) is list
    assert _through({"$path": "x", "other": 1}) == {"$path": "x", "other": 1}


@pytest.mark.parametrize(
    "array",
    [
        np.arange(6, dtype=np.float64).reshape(2, 3),
        np.array([1, 2, 3], dtype=np.int32),
        np.array([True, False]),
        np.array(["a", "bc"]),
        np.zeros((0, 4), dtype=np.float32),
        np.array(3.5),
        np.array([[np.nan, np.inf], [-np.inf, 0.0]]),
    ],
)
def test_an_ndarray_keeps_dtype_shape_and_values(array: np.ndarray) -> None:
    back = _through(array)
    assert isinstance(back, np.ndarray)
    assert back.dtype == array.dtype
    assert back.shape == array.shape
    np.testing.assert_array_equal(back, array)


@pytest.mark.parametrize(
    "scalar",
    [
        np.float64(1.25),
        np.float32(-2.5),
        np.int64(7),
        np.uint8(255),
        np.bool_(True),
        np.float64(np.nan),
    ],
)
def test_a_numpy_scalar_keeps_its_dtype(scalar: np.generic) -> None:
    back = _through(scalar)
    assert type(back) is type(scalar)
    if np.isnan(scalar):
        assert np.isnan(back)
    else:
        assert back == scalar


def test_a_frozen_dataclass_arrives_as_a_record_read_by_attribute() -> None:
    slot = Slot("SR:QF1:K", "offset", (-1.0, 1.0), options=None, element="QF1")
    back = _through(slot)
    assert isinstance(back, EngineRecord)
    assert back.address == "SR:QF1:K"
    assert back.field == "offset"
    assert back.value_range == (-1.0, 1.0)
    assert type(back.value_range) is tuple
    assert back.options is None
    assert back.element == "QF1"
    assert back.scope == "address"


def test_records_compare_by_fields() -> None:
    a = _through(Slot("A", "offset", None))
    b = _through(Slot("A", "offset", None))
    c = _through(Slot("B", "offset", None))
    assert a == b
    assert a != c
    assert hash(a) == hash(b)
    assert a == Slot("A", "offset", None)
    assert Slot("A", "offset", None) == a


def test_a_record_is_frozen() -> None:
    back = _through(Slot("A", "offset", None))
    with pytest.raises(dataclasses.FrozenInstanceError):
        back.address = "B"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        del back.address  # type: ignore[misc]


def test_a_record_names_a_missing_field_like_an_object_does() -> None:
    back = _through(Slot("A", "offset", None))
    with pytest.raises(AttributeError, match="nope"):
        back.nope
    assert getattr(back, "nope", "dflt") == "dflt"


def test_a_record_names_its_type_and_fields_in_its_repr() -> None:
    back = _through(Slot("A", "offset", None))
    assert "Slot" in repr(back)
    assert "address='A'" in repr(back)


def test_nested_records_and_maps_inside_records_cross() -> None:
    value = Outer("o", Slot("A", "dx", (0.0, 1.0)), {1: 2.0})
    back = _through(value)
    assert back.inner.address == "A"
    assert back.table == {1: 2.0}
    assert back == value


def test_a_decoded_record_encodes_again_unchanged() -> None:
    once = _through(Slot("A", "offset", (0.0, 1.0)))
    twice = _through(once)
    assert twice == once
    assert repr(twice) == repr(once)


def test_the_encoded_form_is_strict_json() -> None:
    value = {
        "arr": np.array([np.nan, 1.0]),
        "s": {1},
        "t": (math.inf,),
        "p": Path("/x"),
        "r": Slot("A", "f", None),
        3: np.int16(4),
    }
    json.dumps(encode(value), allow_nan=False)


class _Opaque:
    pass


@pytest.mark.parametrize(
    "value, type_name",
    [
        (_Opaque(), "_Opaque"),
        (Mutable(1), "Mutable"),
        (1 + 2j, "complex"),
        (b"bytes", "bytes"),
        (lambda: None, "function"),
        ([1, {"k": _Opaque()}], "_Opaque"),
        (np.array([object()], dtype=object), "object"),
        (np.array([1 + 1j]), "complex128"),
    ],
)
def test_a_value_the_boundary_cannot_carry_is_refused_naming_its_type(
    value: object, type_name: str
) -> None:
    with pytest.raises(EngineWireError, match=type_name) as caught:
        encode(value)
    assert isinstance(caught.value, TypeError)
    assert "encode" in str(caught.value)


def test_the_refusal_names_the_engine_function_when_given() -> None:
    with pytest.raises(EngineWireError, match=r"fault_variables.*_Opaque"):
        encode([_Opaque()], fn="fault_variables")


def test_a_tuple_subclass_is_refused_rather_than_stripped_of_its_names() -> None:
    from collections import namedtuple

    pair = namedtuple("Pair", "a b")
    with pytest.raises(EngineWireError, match="Pair"):
        encode(pair(1, 2))


@pytest.mark.parametrize(
    "wire",
    [
        {"$nope": 1},
        {"$float": "huge"},
        {"$tuple": 3},
        {"$map": [[1]]},
        {"$record": {"type": "X"}},
        {"$ndarray": {"dtype": "float64", "shape": [2]}},
        object(),
    ],
)
def test_a_malformed_wire_value_is_refused_by_decode(wire: object) -> None:
    with pytest.raises(EngineWireError) as caught:
        decode(wire, fn="prepare")
    assert "prepare" in str(caught.value)


def test_importing_the_codec_does_not_import_numpy() -> None:
    code = (
        "import sys; import osprey_connectors.simulation._engine_wire as w; "
        "w.encode({'a': (1, 2)}); w.decode({'$tuple': [1]}); "
        "print('numpy' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "False"
