"""The values an engine call carries, as JSON and back.

An engine that runs in another process receives its call's arguments and
returns its result as JSON. :func:`encode` turns a value into one JSON can
hold, and :func:`decode` turns that back into the value, so that the far side
of the call reads what the near side passed.

JSON's own values (``None``, ``bool``, ``int``, a finite ``float``, ``str``, a
list and a string-keyed map) cross as themselves. Every other value the
boundary carries crosses as a one-key object whose key names its kind:

========================  ===================================================
``{"$tuple": [...]}``      a tuple
``{"$path": "..."}``       a filesystem path; it arrives as a ``Path``
``{"$float": "nan"}``      a non-finite float: ``nan``, ``inf`` or ``-inf``
``{"$set": [...]}``        a set; ``$frozenset`` for a frozenset
``{"$map": [[k, v]]}``     a map with a key that is not a string, or with a
                           string key starting with ``$``
``{"$ndarray": {...}}``    a numpy array: ``dtype``, ``shape`` and ``data``
``{"$npscalar": {...}}``   a numpy scalar: ``dtype`` and ``value``
``{"$record": {...}}``     a frozen dataclass: ``type`` and ``fields``
========================  ===================================================

A record arrives as an :class:`EngineRecord`, read by attribute like the
dataclass it was. A value of any other kind is refused with
:class:`EngineWireError`, which names the engine function and the type.

numpy is imported only to decode an array or a numpy scalar; a value can be a
numpy object only where numpy is already loaded.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from collections.abc import Mapping
from pathlib import Path, PurePath
from typing import Any, TypeAlias

from typing_extensions import override

__all__ = ["EngineRecord", "EngineWireError", "decode", "encode"]

# An engine-private value: the codec reads its type, not its static shape.
_Value: TypeAlias = Any  # type: ignore[explicit-any]

_TUPLE = "$tuple"
_PATH = "$path"
_FLOAT = "$float"
_SET = "$set"
_FROZENSET = "$frozenset"
_MAP = "$map"
_NDARRAY = "$ndarray"
_NPSCALAR = "$npscalar"
_RECORD = "$record"

_NON_FINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}
# dtype kinds whose elements are bool, int, float or str: the array kinds the
# boundary carries.
_ARRAY_KINDS = frozenset("biufU")


class EngineWireError(TypeError):
    """A value an engine call cannot carry across the engine boundary."""


class EngineRecord:
    """A frozen dataclass as it arrives from the far side of an engine call.

    It reads by attribute (``slot.address``), refuses assignment like a frozen
    dataclass, and equals another record, or a dataclass, of the same type
    with equal fields.
    """

    __slots__ = ("_record_fields", "_record_type")

    _record_type: str
    _record_fields: dict[str, _Value]

    def __init__(self, type_name: str, fields: Mapping[str, _Value]) -> None:
        object.__setattr__(self, "_record_type", type_name)
        object.__setattr__(self, "_record_fields", dict(fields))

    def __getattr__(self, name: str) -> _Value:
        if name.startswith("_record_"):
            raise AttributeError(name)
        try:
            return self._record_fields[name]
        except KeyError:
            raise AttributeError(f"record {self._record_type} has no field {name!r}") from None

    @override
    def __setattr__(self, name: str, value: _Value) -> None:
        raise dataclasses.FrozenInstanceError(f"cannot assign to field {name!r}")

    @override
    def __delattr__(self, name: str) -> None:
        raise dataclasses.FrozenInstanceError(f"cannot delete field {name!r}")

    @override
    def __eq__(self, other: object) -> bool:
        if isinstance(other, EngineRecord):
            return (self._record_type, self._record_fields) == (
                other._record_type,
                other._record_fields,
            )
        if dataclasses.is_dataclass(other) and not isinstance(other, type):
            return self._record_type == _type_name(type(other)) and self._record_fields == {
                f.name: getattr(other, f.name) for f in dataclasses.fields(other)
            }
        return NotImplemented

    @override
    def __hash__(self) -> int:
        return hash((self._record_type, tuple(self._record_fields.items())))

    @override
    def __repr__(self) -> str:
        short = self._record_type.rpartition(".")[2]
        body = ", ".join(f"{k}={v!r}" for k, v in self._record_fields.items())
        return f"{short}({body})"

    @override
    def __reduce__(self) -> tuple[type[EngineRecord], tuple[str, dict[str, _Value]]]:
        return (EngineRecord, (self._record_type, self._record_fields))


def encode(value: object, *, fn: str | None = None) -> object:
    """Return ``value`` as a value JSON holds, tagging what JSON cannot.

    Args:
        value: An engine call's argument, result or exception attribute.
        fn: The engine function the value belongs to, named in a refusal.

    Raises:
        EngineWireError: ``value`` holds something the boundary cannot carry.
    """
    return _encode(value, fn)


def decode(value: object, *, fn: str | None = None) -> object:
    """Return the value :func:`encode` turned into ``value``.

    Args:
        value: A value parsed from JSON that :func:`encode` produced.
        fn: The engine function the value belongs to, named in a refusal.

    Raises:
        EngineWireError: ``value`` is not a value :func:`encode` produces.
    """
    return _decode(value, fn)


def _type_name(cls: type) -> str:
    if cls.__module__ == "builtins":
        return cls.__qualname__
    return f"{cls.__module__}.{cls.__qualname__}"


def _refuse(fn: str | None, what: str) -> EngineWireError:
    where = f"engine call {fn}: " if fn else ""
    return EngineWireError(
        f"{where}encode cannot carry a value of type {what} across the engine boundary"
    )


def _malformed(fn: str | None, detail: str) -> EngineWireError:
    where = f"engine call {fn}: " if fn else ""
    return EngineWireError(f"{where}decode met a malformed engine wire value: {detail}")


def _encode(value: object, fn: str | None) -> object:
    kind = type(value)
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.ndarray | numpy.generic):
        return _encode_numpy(value, numpy, fn)
    if value is None or kind is bool or kind is int or kind is str:
        return value
    if kind is float:
        number = float(value)  # type: ignore[arg-type]
        if math.isfinite(number):
            return number
        return {_FLOAT: "nan" if math.isnan(number) else ("inf" if number > 0 else "-inf")}
    if kind is list:
        return [_encode(item, fn) for item in value]  # type: ignore[attr-defined]
    if kind is tuple:
        return {_TUPLE: [_encode(item, fn) for item in value]}  # type: ignore[attr-defined]
    if kind is set or kind is frozenset:
        tag = _SET if kind is set else _FROZENSET
        return {tag: [_encode(item, fn) for item in value]}  # type: ignore[attr-defined]
    if isinstance(value, PurePath):
        return {_PATH: str(value)}
    if isinstance(value, Mapping):
        if all(type(k) is str and not k.startswith("$") for k in value):
            return {k: _encode(v, fn) for k, v in value.items()}
        return {_MAP: [[_encode(k, fn), _encode(v, fn)] for k, v in value.items()]}
    if isinstance(value, EngineRecord):
        fields = value._record_fields
        return {_RECORD: {"type": value._record_type, "fields": _encode_fields(fields, fn)}}
    if (
        dataclasses.is_dataclass(value)
        and not isinstance(value, type)
        and value.__dataclass_params__.frozen  # type: ignore[attr-defined]
    ):
        fields = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        return {_RECORD: {"type": _type_name(kind), "fields": _encode_fields(fields, fn)}}
    raise _refuse(fn, _type_name(kind))


def _encode_fields(fields: Mapping[str, _Value], fn: str | None) -> dict[str, object]:
    return {name: _encode(v, fn) for name, v in fields.items()}


def _encode_numpy(value: _Value, numpy: _Value, fn: str | None) -> object:
    dtype = value.dtype
    if dtype.kind not in _ARRAY_KINDS or dtype.fields is not None:
        what = "ndarray" if isinstance(value, numpy.ndarray) else _type_name(type(value))
        raise _refuse(fn, f"numpy {what} of dtype {dtype}")
    if isinstance(value, numpy.ndarray):
        return {
            _NDARRAY: {
                "dtype": dtype.str,
                "shape": list(value.shape),
                "data": _encode(value.tolist(), fn),
            }
        }
    return {_NPSCALAR: {"dtype": dtype.str, "value": _encode(value.item(), fn)}}


def _decode(value: object, fn: str | None) -> object:
    if value is None or type(value) in (bool, int, float, str):
        return value
    if type(value) is list:
        return [_decode(item, fn) for item in value]
    if type(value) is not dict:
        raise _malformed(fn, f"a value of type {_type_name(type(value))}")
    tags = [k for k in value if type(k) is str and k.startswith("$")]
    if not tags:
        return {k: _decode(v, fn) for k, v in value.items()}
    if len(value) != 1:
        raise _malformed(fn, f"tag {tags[0]} shares its object with other keys")
    ((tag, body),) = value.items()
    try:
        return _decode_tagged(tag, body, fn)
    except EngineWireError:
        raise
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise _malformed(fn, f"{tag}: {exc}") from exc


def _items(body: object, tag: str, fn: str | None) -> list[object]:
    if type(body) is not list:
        raise _malformed(fn, f"{tag} holds {_type_name(type(body))}, not a list")
    return [_decode(item, fn) for item in body]


def _decode_tagged(tag: str, body: _Value, fn: str | None) -> object:
    if tag == _TUPLE:
        return tuple(_items(body, tag, fn))
    if tag == _SET:
        return set(_items(body, tag, fn))
    if tag == _FROZENSET:
        return frozenset(_items(body, tag, fn))
    if tag == _PATH:
        if type(body) is not str:
            raise _malformed(fn, f"{tag} holds {_type_name(type(body))}, not a string")
        return Path(body)
    if tag == _FLOAT:
        if body not in _NON_FINITE:
            raise _malformed(fn, f"{tag} holds {body!r}, not nan, inf or -inf")
        return _NON_FINITE[body]
    if tag == _MAP:
        pairs = _items(body, tag, fn)
        if not all(type(p) is list and len(p) == 2 for p in pairs):
            raise _malformed(fn, f"{tag} holds an entry that is not a [key, value] pair")
        return dict(pairs)  # type: ignore[arg-type]
    if tag == _RECORD:
        type_name, fields = body["type"], body["fields"]
        if type(type_name) is not str or type(fields) is not dict:
            raise _malformed(fn, f"{tag} needs a string type and a field object")
        return EngineRecord(type_name, {k: _decode(v, fn) for k, v in fields.items()})
    if tag == _NDARRAY:
        import numpy

        data = _decode(body["data"], fn)
        return numpy.array(data, dtype=numpy.dtype(body["dtype"])).reshape(tuple(body["shape"]))
    if tag == _NPSCALAR:
        import numpy

        return numpy.dtype(body["dtype"]).type(_decode(body["value"], fn))
    raise _malformed(fn, f"unknown tag {tag}")
