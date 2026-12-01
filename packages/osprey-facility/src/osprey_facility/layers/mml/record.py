"""The typed record: a MATLAB value written as JSON, without loss.

A record states every value with its MATLAB class, its shape and its content.
Two records of the same value are the same bytes, so a record taken twice can be
compared byte for byte, and two records that differ can be compared value by
value (:func:`compare`). A MATLAB writer and reader of the same format live in
``layers/mml/matlab/record/``. They must produce the bytes :func:`dumps` produces.
This docstring is the format for that side.

The document
------------

A record file is one JSON object with two keys::

    {"record": "osprey-mml-record/1", "value": <entry>}

``value`` is one entry. A recorder that records several named values writes them
as the fields of one 1x1 struct, in the order it records them.

Entries
-------

Every entry except the credential marker has ``class`` (the MATLAB class name)
and ``size`` (the MATLAB size: a list of two or more non-negative integers, with
no trailing 1 after the second place). Elements are always listed in MATLAB's
column-major order (the order of ``x(:)``).

``double``, ``single``, ``int8`` ... ``uint64``, ``logical``
    ``data``: one string per element, the element's bits as lowercase hex,
    big-endian, full width (16 digits for ``double``, ``int64`` and ``uint64``;
    8 for ``single``, ``int32``, ``uint32``; 4 for ``int16``, ``uint16``; 2 for
    ``int8``, ``uint8`` and ``logical``). Integers are written as their
    two's-complement bits. So ``-0``, every NaN payload and both infinities are
    kept. A complex value adds ``imag`` in the same form, also when every
    imaginary part is zero. ``logical`` is never complex.

    In MATLAB: ``lower(dec2hex(typecast(swapbytes(x(:)), 'uint8')))`` reshaped
    to one row per element gives the digits (``uint8(x)`` for ``logical``).

sparse ``double`` and ``logical``
    As above, with ``"sparse": true``, the stored elements in ``data`` (and
    ``imag``), and their one-based ``rows`` and ``cols`` as integers, in the
    order ``find`` returns them. ``size`` has two places.

``char``
    ``rows``: one string per row, every row ``size(2)`` code units long, padding
    included -- trailing blanks are content and are never trimmed. A char of
    more than two dimensions lists the rows of each page, pages in column-major
    order. So the number of rows is ``size(1) * prod(size(3:end))``. A 0-by-0
    char has no rows; a 1-by-0 char has one empty row.

``string``
    ``data``: one JSON string per element, or ``null`` for a missing element.

``function_handle``
    ``handle``: the text ``func2str`` gives, always starting with ``@``. An
    anonymous function may add ``workspace``: a struct entry of the values it
    captured. A function *name* is a ``char`` entry, never a handle.

``struct``
    ``fields``: the field names, in the struct's order. ``elements``: one list per
    element, holding one entry per field, in the order of ``fields``.

``cell``
    ``data``: one entry per element.

``containers.Map``
    ``keytype`` and ``valuetype`` (the Map's ``KeyType`` and ``ValueType``),
    ``keys`` and ``values``: entries, in the order ``keys(m)`` returns. ``size``
    is always ``[1, 1]``: the Map is one handle, whatever ``size(m)`` says.

``datetime``
    ``format`` and ``timezone`` (the ``Format`` and ``TimeZone`` properties).
    Per element, ``seconds``: the whole seconds since 1970-01-01 00:00:00 UTC as
    an integer-valued double, and ``fraction``: the rest, a double in [0, 1);
    both as ``double`` bits. ``NaT`` is NaN in both. An infinite date is the
    infinity in ``seconds`` and 0 in ``fraction``.

an old-style object
    ``class`` is ``"object"``, ``name`` is the object's class name, and
    ``struct`` is the struct entry ``struct(obj)`` gives. ``size`` is the
    object's size, the same as the struct's.

the credential marker
    ``{"$credential": "<site id>"}``, and no other key. It stands for a value
    that was masked because it holds a credential. It is the record's only lossy
    entry.

Any other class makes the writer stop with the class name and the value path.
It never writes the value in some other form.

The canonical bytes
-------------------

- Keys inside every object are sorted by code point.
- Indent one space per level. Each list item and each key sits on its own line.
  Items are separated by ``,`` at the end of a line; a key is followed by
  ``": "``. An empty list is ``[]`` and an empty object is ``{}``, each on one
  line. No trailing blank at the end of any line.
- Strings are pure ASCII: ``"`` and ``\\`` are escaped with a backslash;
  backspace, form feed, newline, carriage return and tab are ``\\b`` ``\\f``
  ``\\n`` ``\\r`` ``\\t``; every other code unit below 0x20 or above 0x7e is
  ``\\u`` and four lowercase hex digits. A character outside the basic plane is
  its two UTF-16 code units, each escaped. ``/`` is not escaped.
- Numbers appear only as non-negative integers in decimal (``size``, ``rows``,
  ``cols``). Every value of a numeric class is a hex string.
- The file ends with exactly one newline.

This is the output of Python's ``json.dumps(doc, indent=1, sort_keys=True,
ensure_ascii=True)`` plus ``"\\n"``.

Paths
-----

A path inside a record is written from a root token (:data:`ROOT_TOKENS`), never
as an absolute host path: ``<copy>/machine/x.m``. :func:`tokenize_path` and
:func:`resolve_path` convert, and :func:`host_paths` finds every text in a value
that still names a root's absolute path.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

from osprey_facility.errors import FacilityError

__all__ = [
    "FORMAT",
    "MAP_KEY_TYPES",
    "MAP_VALUE_TYPES",
    "NUMERIC_CLASSES",
    "ROOT_TOKENS",
    "SPARSE_CLASSES",
    "Cell",
    "Char",
    "Credential",
    "Datetime",
    "Difference",
    "Handle",
    "Map",
    "Numeric",
    "Object",
    "RecordError",
    "Sparse",
    "String",
    "Struct",
    "Value",
    "char",
    "compare",
    "dumps",
    "from_entry",
    "host_paths",
    "is_canonical",
    "loads",
    "numeric",
    "read",
    "resolve_path",
    "scalar_struct",
    "to_entry",
    "tokenize_path",
    "write",
]

#: The tag of the format, the document's ``record`` key.
FORMAT = "osprey-mml-record/1"

#: Each numeric and logical class, by its width in bytes.
NUMERIC_CLASSES: Mapping[str, int] = {
    "double": 8,
    "single": 4,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "uint16": 2,
    "int32": 4,
    "uint32": 4,
    "int64": 8,
    "uint64": 8,
    "logical": 1,
}

#: The classes MATLAB stores sparse.
SPARSE_CLASSES = frozenset({"double", "logical"})

#: The key types a ``containers.Map`` takes.
MAP_KEY_TYPES = frozenset({"char", "double", "single", "int32", "uint32", "int64", "uint64"})

#: The value types a ``containers.Map`` takes.
MAP_VALUE_TYPES = frozenset(
    {"any", "char", "logical", "double", "single", "int8", "uint8", "int16", "uint16"}
    | {"int32", "uint32", "int64", "uint64"}
)

#: The root tokens a path in a record starts with.
ROOT_TOKENS = ("<copy>", "<session>", "<matlabroot>", "<harness>")

#: The numpy type of each numeric class, for :func:`numeric` and ``to_numpy``.
_NUMPY = {
    "double": np.float64,
    "single": np.float32,
    "int8": np.int8,
    "uint8": np.uint8,
    "int16": np.int16,
    "uint16": np.uint16,
    "int32": np.int32,
    "uint32": np.uint32,
    "int64": np.int64,
    "uint64": np.uint64,
    "logical": np.bool_,
}

_CLASS_OF_DTYPE = {np.dtype(t): c for c, t in _NUMPY.items()}


class RecordError(FacilityError):
    """A value or a record the typed record cannot state, or a malformed record.

    The message names the value path and, for an unlisted class, the class.
    """


# --------------------------------------------------------------------------- values


def _units(text: str) -> str:
    """The text as UTF-16 code units, one Python character each.

    MATLAB text is UTF-16 code units, lone surrogates included. A character
    outside the basic plane becomes its two surrogates, so the same MATLAB text
    always gives the same Python string.
    """
    if all(ord(c) <= 0xFFFF for c in text):
        return text
    raw = text.encode("utf-16-be", "surrogatepass")
    return "".join(chr(int.from_bytes(raw[i : i + 2], "big")) for i in range(0, len(raw), 2))


def _check_size(size: Sequence[int], where: str) -> tuple[int, ...]:
    size = tuple(size)
    if len(size) < 2 or any(type(n) is not int or n < 0 for n in size):
        raise RecordError(f"{where}: size {list(size)} is not a MATLAB size")
    if len(size) > 2 and size[-1] == 1:
        raise RecordError(f"{where}: size {list(size)} ends in a trailing 1")
    return size


def _count(size: Sequence[int]) -> int:
    return math.prod(size)


@dataclass(frozen=True)
class Numeric:
    """A full array of a numeric or logical class, as element bits.

    ``real`` and ``imag`` hold each element's bits as unsigned integers, in
    column-major order. ``imag`` is ``None`` for a real array.
    """

    cls: str
    size: tuple[int, ...]
    real: tuple[int, ...]
    imag: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.cls not in NUMERIC_CLASSES:
            raise RecordError(f"class {self.cls} is not a numeric class of the typed record")
        object.__setattr__(self, "size", _check_size(self.size, self.cls))
        object.__setattr__(self, "real", tuple(self.real))
        if self.imag is not None:
            object.__setattr__(self, "imag", tuple(self.imag))
            if self.cls == "logical":
                raise RecordError("a logical array is never complex")
        _check_bits(self.cls, self.real, self.imag, _count(self.size))

    def to_numpy(self) -> np.ndarray:
        """The array as numpy, in MATLAB's shape; NaN payloads and ``-0`` kept.

        A complex integer array has no numpy class; it comes back as complex
        doubles, which is exact up to 2**53.
        """
        values = _from_bits(self.cls, self.real)
        if self.imag is not None:
            values = _complex(values, _from_bits(self.cls, self.imag))
        return values.reshape(self.size, order="F")


@dataclass(frozen=True)
class Sparse:
    """A sparse ``double`` or ``logical`` matrix: its stored elements and where."""

    cls: str
    size: tuple[int, ...]
    rows: tuple[int, ...]
    cols: tuple[int, ...]
    real: tuple[int, ...]
    imag: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.cls not in SPARSE_CLASSES:
            raise RecordError(f"class {self.cls} is never sparse")
        size = _check_size(self.size, self.cls)
        if len(size) != 2:
            raise RecordError(f"a sparse matrix has two dimensions, not {list(size)}")
        object.__setattr__(self, "size", size)
        for name in ("rows", "cols", "real"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.imag is not None:
            object.__setattr__(self, "imag", tuple(self.imag))
            if self.cls == "logical":
                raise RecordError("a logical array is never complex")
        n = len(self.real)
        if len(self.rows) != n or len(self.cols) != n:
            raise RecordError("a sparse matrix needs one row and one column per stored element")
        for r, c in zip(self.rows, self.cols, strict=True):
            if not (1 <= r <= size[0] and 1 <= c <= size[1]):
                raise RecordError(f"stored element ({r},{c}) is outside size {list(size)}")
        places = list(zip(self.cols, self.rows, strict=True))
        if places != sorted(set(places)):
            raise RecordError("stored elements are not in the order find returns, or repeat")
        _check_bits(self.cls, self.real, self.imag, n)


@dataclass(frozen=True)
class Char:
    """A ``char`` array: its rows, padding included, in UTF-16 code units."""

    size: tuple[int, ...]
    rows: tuple[str, ...]

    def __post_init__(self) -> None:
        size = _check_size(self.size, "char")
        rows = tuple(_units(r) for r in self.rows)
        want = size[0] * _count(size[2:])
        if len(rows) != want or any(len(r) != size[1] for r in rows):
            raise RecordError(
                f"char of size {list(size)} needs {want} rows of {size[1]} code units"
            )
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "rows", rows)

    @property
    def text(self) -> str:
        """The rows joined, for a row vector the text itself."""
        return "".join(self.rows)


@dataclass(frozen=True)
class String:
    """A ``string`` array; ``None`` is a missing element."""

    size: tuple[int, ...]
    data: tuple[str | None, ...]

    def __post_init__(self) -> None:
        size = _check_size(self.size, "string")
        data = tuple(None if s is None else _units(s) for s in self.data)
        if len(data) != _count(size):
            raise RecordError(f"string of size {list(size)} needs {_count(size)} elements")
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "data", data)


@dataclass(frozen=True)
class Handle:
    """A function handle, as ``func2str`` writes it. A name is a :class:`Char`."""

    text: str
    workspace: Struct | None = None

    def __post_init__(self) -> None:
        if not self.text.startswith("@"):
            raise RecordError(f"function handle {self.text!r} does not start with @")
        object.__setattr__(self, "text", _units(self.text))
        if self.workspace is not None and not isinstance(self.workspace, Struct):
            raise RecordError("a handle's workspace is a struct")

    @property
    def size(self) -> tuple[int, ...]:
        return (1, 1)


@dataclass(frozen=True)
class Struct:
    """A struct array: field names in order, one value per field per element."""

    size: tuple[int, ...]
    fields: tuple[str, ...]
    elements: tuple[tuple[Value, ...], ...]

    def __post_init__(self) -> None:
        size = _check_size(self.size, "struct")
        fields = tuple(self.fields)
        if len(set(fields)) != len(fields):
            raise RecordError(f"struct fields {list(fields)} repeat")
        elements = tuple(tuple(e) for e in self.elements)
        if len(elements) != _count(size) or any(len(e) != len(fields) for e in elements):
            raise RecordError(
                f"struct of size {list(size)} needs {_count(size)} elements of {len(fields)} values"
            )
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "elements", elements)

    def __getitem__(self, name: str) -> Value:
        """The field of a 1x1 struct."""
        if _count(self.size) != 1:
            raise RecordError(f"struct of size {list(self.size)} is not 1x1")
        return self.elements[0][self.fields.index(name)]


@dataclass(frozen=True)
class Cell:
    """A cell array: one value per element, column-major."""

    size: tuple[int, ...]
    data: tuple[Value, ...]

    def __post_init__(self) -> None:
        size = _check_size(self.size, "cell")
        data = tuple(self.data)
        if len(data) != _count(size):
            raise RecordError(f"cell of size {list(size)} needs {_count(size)} elements")
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "data", data)


@dataclass(frozen=True)
class Map:
    """A ``containers.Map``: its types, and its keys and values in key order."""

    keytype: str
    valuetype: str
    keys: tuple[Value, ...]
    values: tuple[Value, ...]

    def __post_init__(self) -> None:
        if self.keytype not in MAP_KEY_TYPES:
            raise RecordError(f"containers.Map key type {self.keytype} is not one MATLAB takes")
        if self.valuetype not in MAP_VALUE_TYPES:
            raise RecordError(f"containers.Map value type {self.valuetype} is not one MATLAB takes")
        object.__setattr__(self, "keys", tuple(self.keys))
        object.__setattr__(self, "values", tuple(self.values))
        if len(self.keys) != len(self.values):
            raise RecordError("a containers.Map needs one value per key")
        for k in self.keys:
            ok = (
                isinstance(k, Char) and len(k.rows) <= 1
                if self.keytype == "char"
                else isinstance(k, Numeric) and k.cls == self.keytype and k.size == (1, 1)
            )
            if not ok:
                raise RecordError(f"containers.Map key {k!r} is not a {self.keytype} key")

    @property
    def size(self) -> tuple[int, ...]:
        return (1, 1)


@dataclass(frozen=True)
class Datetime:
    """A ``datetime`` array: whole and fractional POSIX seconds, as double bits."""

    size: tuple[int, ...]
    format: str
    timezone: str
    seconds: tuple[int, ...]
    fraction: tuple[int, ...]

    def __post_init__(self) -> None:
        size = _check_size(self.size, "datetime")
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "format", _units(self.format))
        object.__setattr__(self, "timezone", _units(self.timezone))
        object.__setattr__(self, "seconds", tuple(self.seconds))
        object.__setattr__(self, "fraction", tuple(self.fraction))
        n = _count(size)
        if len(self.fraction) != n:
            raise RecordError(f"datetime of size {list(size)} needs {n} fractions")
        _check_bits("double", self.seconds, None, n)
        _check_bits("double", self.fraction, None, n)


@dataclass(frozen=True)
class Object:
    """An old-style object: its class name and the struct it holds."""

    name: str
    struct: Struct

    def __post_init__(self) -> None:
        if not isinstance(self.struct, Struct):
            raise RecordError(f"object {self.name}: its fields are a struct")
        if self.name in _ENTRY_CLASSES or not re.fullmatch(
            r"[A-Za-z]\w*(\.[A-Za-z]\w*)*", self.name
        ):
            raise RecordError(f"object class name {self.name!r} is not an object class")

    @property
    def size(self) -> tuple[int, ...]:
        return self.struct.size


@dataclass(frozen=True)
class Credential:
    """The marker for a masked credential: the site id, never the value."""

    site: str

    def __post_init__(self) -> None:
        if not isinstance(self.site, str) or not self.site:
            raise RecordError("a credential marker names its site id")


Value: TypeAlias = (
    Numeric | Sparse | Char | String | Handle | Struct | Cell | Map | Datetime | Object | Credential
)

#: The ``class`` values an entry may carry besides an object's own.
_ENTRY_CLASSES = frozenset(NUMERIC_CLASSES) | {
    "char",
    "string",
    "function_handle",
    "struct",
    "cell",
    "containers.Map",
    "datetime",
    "object",
}

_VALUE_TYPES = (
    Numeric,
    Sparse,
    Char,
    String,
    Handle,
    Struct,
    Cell,
    Map,
    Datetime,
    Object,
    Credential,
)


def _check_bits(cls: str, real: Sequence[int], imag: Sequence[int] | None, n: int) -> None:
    top = 1 << (8 * NUMERIC_CLASSES[cls])
    if cls == "logical":
        top = 2
    for part in (real, imag) if imag is not None else (real,):
        if len(part) != n:
            raise RecordError(f"{cls} array needs {n} elements, has {len(part)}")
        for b in part:
            if type(b) is not int or not 0 <= b < top:
                raise RecordError(f"{b!r} is not the bits of a {cls} element")


def _from_bits(cls: str, bits: Sequence[int]) -> np.ndarray:
    width = NUMERIC_CLASSES[cls]
    raw = np.array(bits, dtype=f">u{width}")
    if cls == "logical":
        return raw.astype(np.bool_)
    return raw.view(np.dtype(_NUMPY[cls]).newbyteorder(">")).astype(_NUMPY[cls])


def _complex(real: np.ndarray, imag: np.ndarray) -> np.ndarray:
    if (
        real.dtype.kind in "iu"
        and max((abs(int(x)) for x in (*real.tolist(), *imag.tolist())), default=0) > 2**53
    ):
        raise RecordError("a complex integer array this large has no exact numpy form")
    out = np.empty(real.shape, dtype=np.complex64 if real.dtype == np.float32 else np.complex128)
    out.real = real
    out.imag = imag
    return out


def _to_bits(cls: str, array: np.ndarray) -> tuple[int, ...]:
    flat = np.asarray(array).ravel(order="F")
    if cls == "logical":
        return tuple(int(b) for b in flat.astype(np.uint8))
    width = NUMERIC_CLASSES[cls]
    typed = flat.astype(_NUMPY[cls]).astype(np.dtype(_NUMPY[cls]).newbyteorder(">"))
    return tuple(int(b) for b in typed.view(f">u{width}"))


# --------------------------------------------------------------------------- builders


def numeric(values: Any, cls: str | None = None) -> Numeric:
    """A :class:`Numeric` from a number, a list or a numpy array.

    The class is the array's own (``float64`` is ``double``, ``bool`` is
    ``logical``) unless ``cls`` names one. A Python scalar or a 1-D list is a
    row vector, as MATLAB writes ``[1 2 3]``. A complex array keeps its
    imaginary part.
    """
    array = np.asarray(values)
    if cls is None:
        dtype = np.dtype(array.real.dtype) if array.dtype.kind == "c" else array.dtype
        if dtype.newbyteorder("=") not in _CLASS_OF_DTYPE:
            raise RecordError(f"class {dtype} is not a numeric class of the typed record")
        cls = _CLASS_OF_DTYPE[dtype.newbyteorder("=")]
    if cls not in NUMERIC_CLASSES:
        raise RecordError(f"class {cls} is not a numeric class of the typed record")
    if array.ndim == 0:
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        array = array.reshape(1, -1)
    size = list(array.shape)
    while len(size) > 2 and size[-1] == 1:
        size.pop()
    if array.dtype.kind == "c":
        return Numeric(cls, tuple(size), _to_bits(cls, array.real), _to_bits(cls, array.imag))
    return Numeric(cls, tuple(size), _to_bits(cls, array))


def char(text: str | Sequence[str]) -> Char:
    """A ``char``: one text is a row vector, a list of equal-length texts a matrix."""
    if isinstance(text, str):
        row = _units(text)
        return Char((1, len(row)), (row,))
    rows = tuple(_units(r) for r in text)
    return Char((len(rows), len(rows[0]) if rows else 0), rows)


def scalar_struct(fields: Mapping[str, Value] | Iterable[tuple[str, Value]]) -> Struct:
    """A 1x1 struct whose fields are in the order given."""
    pairs = list(fields.items() if isinstance(fields, Mapping) else fields)
    return Struct((1, 1), tuple(k for k, _ in pairs), (tuple(v for _, v in pairs),))


# --------------------------------------------------------------------------- writing


def _hex(cls: str, bits: Sequence[int]) -> list[str]:
    width = 2 * NUMERIC_CLASSES[cls]
    return [format(b, f"0{width}x") for b in bits]


def _entry(value: Any, path: str) -> dict[str, Any]:
    if isinstance(value, Credential):
        return {"$credential": value.site}
    if isinstance(value, Numeric):
        out: dict[str, Any] = {
            "class": value.cls,
            "size": list(value.size),
            "data": _hex(value.cls, value.real),
        }
        if value.imag is not None:
            out["imag"] = _hex(value.cls, value.imag)
        return out
    if isinstance(value, Sparse):
        out = {
            "class": value.cls,
            "size": list(value.size),
            "sparse": True,
            "rows": list(value.rows),
            "cols": list(value.cols),
            "data": _hex(value.cls, value.real),
        }
        if value.imag is not None:
            out["imag"] = _hex(value.cls, value.imag)
        return out
    if isinstance(value, Char):
        return {"class": "char", "size": list(value.size), "rows": list(value.rows)}
    if isinstance(value, String):
        return {"class": "string", "size": list(value.size), "data": list(value.data)}
    if isinstance(value, Handle):
        out = {"class": "function_handle", "size": [1, 1], "handle": value.text}
        if value.workspace is not None:
            out["workspace"] = _entry(value.workspace, f"{path}.workspace")
        return out
    if isinstance(value, Struct):
        return {
            "class": "struct",
            "size": list(value.size),
            "fields": list(value.fields),
            "elements": [
                [
                    _entry(v, _field_path(path, value.size, i, f))
                    for f, v in zip(value.fields, e, strict=True)
                ]
                for i, e in enumerate(value.elements)
            ],
        }
    if isinstance(value, Cell):
        return {
            "class": "cell",
            "size": list(value.size),
            "data": [_entry(v, f"{path}{{{i + 1}}}") for i, v in enumerate(value.data)],
        }
    if isinstance(value, Map):
        return {
            "class": "containers.Map",
            "size": [1, 1],
            "keytype": value.keytype,
            "valuetype": value.valuetype,
            "keys": [_entry(k, f"{path}.keys{{{i + 1}}}") for i, k in enumerate(value.keys)],
            "values": [
                _entry(v, f"{path}({_key_label(k)})")
                for k, v in zip(value.keys, value.values, strict=True)
            ],
        }
    if isinstance(value, Datetime):
        return {
            "class": "datetime",
            "size": list(value.size),
            "format": value.format,
            "timezone": value.timezone,
            "seconds": _hex("double", value.seconds),
            "fraction": _hex("double", value.fraction),
        }
    if isinstance(value, Object):
        return {
            "class": "object",
            "size": list(value.size),
            "name": value.name,
            "struct": _entry(value.struct, path),
        }
    raise RecordError(
        f"class {type(value).__name__} at {path or '<root>'} is not a class of the typed record"
    )


def _field_path(path: str, size: Sequence[int], index: int, name: str) -> str:
    if _count(size) == 1:
        return f"{path}.{name}"
    return f"{path}({index + 1}).{name}"


def _key_label(key: Value) -> str:
    if isinstance(key, Char):
        return "'" + key.text.replace("'", "''") + "'"
    if isinstance(key, Numeric):
        return _element_text(key.cls, key.real[0])
    return "?"


def _element_text(cls: str, bits: int) -> str:
    if cls in ("double", "single"):
        number = float(_from_bits(cls, [bits])[0])
        return repr(number)
    if cls == "logical":
        return str(bits)
    return str(int(_from_bits(cls, [bits])[0]))


def dumps(value: Value) -> bytes:
    """The canonical bytes of a record holding ``value``.

    Raises:
        RecordError: ``value`` holds a class outside the typed record; the
            message names the class and the value path.
    """
    document = {"record": FORMAT, "value": _entry(value, "")}
    return (json.dumps(document, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode(
        "ascii"
    )


def to_entry(value: Value, path: str = "") -> dict[str, Any]:
    """The JSON entry of ``value``, as it sits inside a record document.

    ``path`` names the value in an error. A document that holds entries
    besides the record's own (the chain state record) is built from these.

    Raises:
        RecordError: ``value`` holds a class outside the typed record.
    """
    return _entry(value, path)


def write(value: Value, path: str | Path) -> Path:
    """Write the record of ``value`` to ``path``, in canonical bytes."""
    data = dumps(value)
    target = Path(path)
    target.write_bytes(data)
    return target


# --------------------------------------------------------------------------- reading


def _keys(entry: Mapping[str, Any], required: set[str], optional: set[str], path: str) -> None:
    keys = set(entry)
    missing = required - keys
    extra = keys - required - optional
    if missing or extra:
        what = []
        if missing:
            what.append(f"lacks {sorted(missing)}")
        if extra:
            what.append(f"has unknown {sorted(extra)}")
        raise RecordError(f"{path or '<root>'}: entry {' and '.join(what)}")


def _bits(cls: str, digits: Any, path: str) -> tuple[int, ...]:
    width = 2 * NUMERIC_CLASSES[cls]
    if not isinstance(digits, list):
        raise RecordError(f"{path or '<root>'}: element bits are not a list")
    out = []
    for d in digits:
        if not isinstance(d, str) or len(d) != width or not re.fullmatch(r"[0-9a-f]+", d):
            raise RecordError(f"{path or '<root>'}: {d!r} is not {width} lowercase hex digits")
        out.append(int(d, 16))
    return tuple(out)


def _ints(items: Any, path: str) -> tuple[int, ...]:
    if not isinstance(items, list) or any(type(i) is not int for i in items):
        raise RecordError(f"{path or '<root>'}: {items!r} is not a list of integers")
    return tuple(items)


def _value(entry: Any, path: str) -> Value:
    where = path or "<root>"
    if not isinstance(entry, dict):
        raise RecordError(f"{where}: an entry is an object, not {type(entry).__name__}")
    if "$credential" in entry:
        _keys(entry, {"$credential"}, set(), path)
        site = entry["$credential"]
        if not isinstance(site, str):
            raise RecordError(f"{where}: the credential marker's site id is not a string")
        return Credential(site)
    cls = entry.get("class")
    if not isinstance(cls, str) or cls not in _ENTRY_CLASSES:
        raise RecordError(f"class {cls} at {where} is not a class of the typed record")
    size = _ints(entry.get("size"), path)
    try:
        return _decode(cls, size, entry, path)
    except RecordError as err:
        if err.message.startswith(where):
            raise
        raise RecordError(f"{where}: {err.message}") from None


def _decode(cls: str, size: tuple[int, ...], entry: dict[str, Any], path: str) -> Value:
    if cls in NUMERIC_CLASSES and entry.get("sparse") is not None:
        _keys(entry, {"class", "size", "sparse", "rows", "cols", "data"}, {"imag"}, path)
        if entry["sparse"] is not True:
            raise RecordError("sparse is true or absent")
        imag = _bits(cls, entry["imag"], path) if "imag" in entry else None
        return Sparse(
            cls,
            size,
            _ints(entry["rows"], path),
            _ints(entry["cols"], path),
            _bits(cls, entry["data"], path),
            imag,
        )
    if cls in NUMERIC_CLASSES:
        _keys(entry, {"class", "size", "data"}, {"imag"}, path)
        imag = _bits(cls, entry["imag"], path) if "imag" in entry else None
        return Numeric(cls, size, _bits(cls, entry["data"], path), imag)
    if cls == "char":
        _keys(entry, {"class", "size", "rows"}, set(), path)
        rows = entry["rows"]
        if not isinstance(rows, list) or any(not isinstance(r, str) for r in rows):
            raise RecordError("char rows are not a list of strings")
        return Char(size, tuple(rows))
    if cls == "string":
        _keys(entry, {"class", "size", "data"}, set(), path)
        data = entry["data"]
        if not isinstance(data, list) or any(
            d is not None and not isinstance(d, str) for d in data
        ):
            raise RecordError("string data is not a list of strings and nulls")
        return String(size, tuple(data))
    if cls == "function_handle":
        _keys(entry, {"class", "size", "handle"}, {"workspace"}, path)
        if size != (1, 1) or not isinstance(entry["handle"], str):
            raise RecordError("a function handle is 1x1 and its text a string")
        workspace = (
            _value(entry["workspace"], f"{path}.workspace") if "workspace" in entry else None
        )
        return Handle(entry["handle"], workspace)  # type: ignore[arg-type]
    if cls == "struct":
        _keys(entry, {"class", "size", "fields", "elements"}, set(), path)
        fields = entry["fields"]
        if not isinstance(fields, list) or any(not isinstance(f, str) for f in fields):
            raise RecordError("struct fields are not a list of names")
        elements = entry["elements"]
        if not isinstance(elements, list) or any(not isinstance(e, list) for e in elements):
            raise RecordError("struct elements are not a list of lists")
        _check_size(size, "struct")
        if len(elements) != _count(size) or any(len(e) != len(fields) for e in elements):
            raise RecordError(
                f"struct of size {list(size)} needs {_count(size)} elements of {len(fields)} values"
            )
        decoded = tuple(
            tuple(_value(v, _field_path(path, size, i, f)) for f, v in zip(fields, e, strict=True))
            for i, e in enumerate(elements)
        )
        return Struct(size, tuple(fields), decoded)
    if cls == "cell":
        _keys(entry, {"class", "size", "data"}, set(), path)
        data = entry["data"]
        if not isinstance(data, list):
            raise RecordError("cell data is not a list")
        return Cell(size, tuple(_value(v, f"{path}{{{i + 1}}}") for i, v in enumerate(data)))
    if cls == "containers.Map":
        _keys(entry, {"class", "size", "keytype", "valuetype", "keys", "values"}, set(), path)
        if size != (1, 1):
            raise RecordError("a containers.Map entry is 1x1")
        keys, values = entry["keys"], entry["values"]
        if not isinstance(keys, list) or not isinstance(values, list):
            raise RecordError("containers.Map keys and values are lists")
        ks = tuple(_value(k, f"{path}.keys{{{i + 1}}}") for i, k in enumerate(keys))
        vs = tuple(_value(v, f"{path}({_key_label(k)})") for k, v in zip(ks, values, strict=False))
        if len(values) != len(keys):
            raise RecordError("a containers.Map needs one value per key")
        return Map(entry["keytype"], entry["valuetype"], ks, vs)
    if cls == "datetime":
        _keys(entry, {"class", "size", "format", "timezone", "seconds", "fraction"}, set(), path)
        if not isinstance(entry["format"], str) or not isinstance(entry["timezone"], str):
            raise RecordError("datetime format and timezone are strings")
        return Datetime(
            size,
            entry["format"],
            entry["timezone"],
            _bits("double", entry["seconds"], path),
            _bits("double", entry["fraction"], path),
        )
    # The one class left is an old-style object.
    _keys(entry, {"class", "size", "name", "struct"}, set(), path)
    inner = _value(entry["struct"], path)
    if not isinstance(inner, Struct) or not isinstance(entry["name"], str):
        raise RecordError("an object holds its class name and a struct")
    if inner.size != size:
        raise RecordError(f"object size {list(size)} differs from its struct's {list(inner.size)}")
    return Object(entry["name"], inner)


def loads(data: bytes | str) -> Value:
    """The value a record's bytes hold.

    Raises:
        RecordError: the bytes are not a record, or an entry names a class
            outside the typed record (the message names the class and path).
    """
    try:
        document = json.loads(data, parse_constant=_no_constant)
    except (ValueError, UnicodeDecodeError) as err:
        raise RecordError(f"the record is not JSON: {err}") from None
    if not isinstance(document, dict):
        raise RecordError("a record is a JSON object")
    _keys(document, {"record", "value"}, set(), "")
    if document["record"] != FORMAT:
        raise RecordError(f"record format {document['record']!r} is not {FORMAT}")
    return _value(document["value"], "")


def from_entry(entry: Any, path: str = "") -> Value:
    """The value a JSON entry holds (the inverse of :func:`to_entry`).

    Raises:
        RecordError: ``entry`` is no entry of the typed record; the message
            names ``path``.
    """
    return _value(entry, path)


def _no_constant(name: str) -> Any:
    raise RecordError(f"the record holds the bare number {name}; numbers are hex strings")


def read(path: str | Path) -> Value:
    """The value the record file at ``path`` holds."""
    target = Path(path)
    try:
        data = target.read_bytes()
    except OSError as err:
        raise RecordError(f"{target}: cannot read the record: {err.strerror}") from None
    try:
        return loads(data)
    except RecordError as err:
        raise RecordError(f"{target}: {err.message}") from None


def is_canonical(data: bytes) -> bool:
    """Whether ``data`` is a record in exactly the canonical bytes."""
    try:
        return dumps(loads(data)) == data
    except RecordError:
        return False


# --------------------------------------------------------------------------- comparing


@dataclass(frozen=True)
class Difference:
    """One place two values differ.

    ``path`` is the value path in MATLAB spelling (``.field``, ``(3)``, ``{2}``,
    ``('key')``), empty for the root. ``expected`` and ``actual`` are the two
    values there: the element's hex bits for an element of an array, the field
    name list for differing fields, otherwise the two values.
    """

    path: str
    expected: Any
    actual: Any
    what: str = field(default="value")


def compare(expected: Value, actual: Value, root: str = "") -> list[Difference]:
    """Every place ``actual`` differs from ``expected``; empty when they agree.

    The comparison is exact: ``-0`` is not ``0``, two NaN payloads differ, a
    handle is not a name, and field order counts.
    """
    return list(_diff(expected, actual, root))


def _diff(a: Any, b: Any, path: str) -> Iterator[Difference]:
    shown = path or "<root>"
    if type(a) is not type(b):
        yield Difference(shown, a, b, "class")
        return
    if a == b:
        return
    if isinstance(a, Numeric | Sparse | Datetime | Char | String | Struct | Cell | Object):
        if getattr(a, "cls", None) != getattr(b, "cls", None) or (
            isinstance(a, Object) and a.name != b.name
        ):
            yield Difference(shown, a, b, "class")
            return
        if a.size != b.size:
            yield Difference(shown, list(a.size), list(b.size), "size")
            return
    if isinstance(a, Numeric):
        if (a.imag is None) != (b.imag is None):
            yield Difference(shown, a, b, "complexity")
            return
        for part, xs, ys in (("", a.real, b.real), (".imag", a.imag or (), b.imag or ())):
            for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
                if x != y:
                    (hx,), (hy,) = _hex(a.cls, [x]), _hex(a.cls, [y])
                    yield Difference(f"{path}({i + 1}){part}", hx, hy, "element")
        return
    if isinstance(a, Struct):
        if a.fields != b.fields:
            yield Difference(shown, list(a.fields), list(b.fields), "fields")
            return
        for i, (ea, eb) in enumerate(zip(a.elements, b.elements, strict=True)):
            for f, va, vb in zip(a.fields, ea, eb, strict=True):
                yield from _diff(va, vb, _field_path(path, a.size, i, f))
        return
    if isinstance(a, Cell):
        for i, (va, vb) in enumerate(zip(a.data, b.data, strict=True)):
            yield from _diff(va, vb, f"{path}{{{i + 1}}}")
        return
    if isinstance(a, Object):
        yield from _diff(a.struct, b.struct, path)
        return
    if isinstance(a, Map):
        if (a.keytype, a.valuetype) != (b.keytype, b.valuetype):
            yield Difference(shown, (a.keytype, a.valuetype), (b.keytype, b.valuetype), "class")
            return
        if a.keys != b.keys:
            yield Difference(f"{path}.keys", a.keys, b.keys, "keys")
            return
        for k, va, vb in zip(a.keys, a.values, b.values, strict=True):
            yield from _diff(va, vb, f"{path}({_key_label(k)})")
        return
    if isinstance(a, Handle):
        if a.text != b.text:
            yield Difference(shown, a.text, b.text, "value")
        if a.workspace != b.workspace:
            if a.workspace is None or b.workspace is None:
                yield Difference(f"{path}.workspace", a.workspace, b.workspace, "value")
            else:
                yield from _diff(a.workspace, b.workspace, f"{path}.workspace")
        return
    if isinstance(a, Char | String):
        items_a = a.rows if isinstance(a, Char) else a.data
        items_b = b.rows if isinstance(b, Char) else b.data
        for i, (text_a, text_b) in enumerate(zip(items_a, items_b, strict=True)):
            if text_a != text_b:
                label = f"{path}({i + 1},:)" if isinstance(a, Char) else f"{path}({i + 1})"
                yield Difference(label, text_a, text_b, "element")
        return
    yield Difference(shown, a, b, "value")


# --------------------------------------------------------------------------- paths


def tokenize_path(path: str, roots: Mapping[str, str | Path]) -> str:
    """``path`` written from the root token whose absolute root holds it.

    ``roots`` maps each token (one of :data:`ROOT_TOKENS`) to its absolute root
    on the host. The longest root that holds the path wins, so a session folder
    inside the copy is written from ``<session>``. A path already written from a
    token is returned as it is.

    Raises:
        RecordError: an unknown token, or a path under no root.
    """
    for token in roots:
        if token not in ROOT_TOKENS:
            raise RecordError(f"{token} is not a root token ({', '.join(ROOT_TOKENS)})")
    if _token_of(path) is not None:
        return path
    best: tuple[int, str, str] | None = None
    for token, root in roots.items():
        base = str(root).rstrip("/")
        holds = path == base or path.startswith(base + "/")
        if holds and (best is None or len(base) > best[0]):
            best = (len(base), token, path[len(base) :])
    if best is None:
        raise RecordError(f"path {path} is under no root ({', '.join(roots)})")
    return best[1] + best[2]


def resolve_path(text: str, roots: Mapping[str, str | Path]) -> str:
    """The absolute path a token-written path names on the host."""
    token = _token_of(text)
    if token is None:
        raise RecordError(f"path {text} does not start with a root token")
    if token not in roots:
        raise RecordError(f"path {text}: no root given for {token}")
    return str(roots[token]).rstrip("/") + text[len(token) :]


def _token_of(text: str) -> str | None:
    for token in ROOT_TOKENS:
        if text == token or text.startswith(token + "/"):
            return token
    return None


def host_paths(value: Value, roots: Mapping[str, str | Path]) -> list[str]:
    """The value paths of every text in ``value`` that names a root's absolute path.

    A record must name none: such a text is a path that was not tokenized.
    """
    bases = [str(r).rstrip("/") for r in roots.values()]
    found: list[str] = []
    for where, text in _texts(value, ""):
        if any(b and b in text for b in bases):
            found.append(where or "<root>")
    return found


def _texts(value: Any, path: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, Char):
        for i, row in enumerate(value.rows):
            yield (path if len(value.rows) == 1 else f"{path}({i + 1},:)"), row
    elif isinstance(value, String):
        for i, s in enumerate(value.data):
            if s is not None:
                yield f"{path}({i + 1})", s
    elif isinstance(value, Handle):
        yield path, value.text
        if value.workspace is not None:
            yield from _texts(value.workspace, f"{path}.workspace")
    elif isinstance(value, Struct):
        for i, e in enumerate(value.elements):
            for f, v in zip(value.fields, e, strict=True):
                yield from _texts(v, _field_path(path, value.size, i, f))
    elif isinstance(value, Cell):
        for i, v in enumerate(value.data):
            yield from _texts(v, f"{path}{{{i + 1}}}")
    elif isinstance(value, Object):
        yield from _texts(value.struct, path)
    elif isinstance(value, Map):
        for k, v in zip(value.keys, value.values, strict=True):
            yield from _texts(k, f"{path}.keys")
            yield from _texts(v, f"{path}({_key_label(k)})")
    elif isinstance(value, Datetime):
        yield f"{path}.Format", value.format
        yield f"{path}.TimeZone", value.timezone
