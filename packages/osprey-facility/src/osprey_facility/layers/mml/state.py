"""The state record: the Middle Layer state a session leaves, whole or as a chain.

``mml_record_state.m`` (``layers/mml/matlab/record/``) records the state a
start-up or a call leaves in MATLAB. It writes one of two forms, and this module
reads both (:func:`read_state`) into the same :class:`State`, so a judge never
needs to know which form a file holds.

The parts
---------

The state is cut into parts, in this order (the *record order*):

- ``session``: the session section (mode key, operational mode, date);
- ``AO``, ``AD``, ``THERING``: the accelerator objects, the accelerator data and
  the global lattice;
- ``globals.<name>``: one part per global variable, by name in sorted order;
- ``appdata.<key>``: one part per application-data key of the root object, by
  key in sorted order.

A part whose value the record cannot hold (a value of a class outside the typed
record, or a credential form the mask cannot replace) is left out and named in
``omitted``. Only that part is lost; the rest of the state is recorded.

The whole form (``osprey-mml-record/1``)
-----------------------------------------

A typed record (:mod:`osprey_facility.layers.mml.record`) of one 1x1 struct with
the fields ``session``, ``AO``, ``AD``, ``THERING``, ``globals`` (a 1x1 struct, one
field per global part) and ``appdata`` (likewise), in that order. A left-out
``AO``, ``AD`` or ``THERING`` has no field; a left-out global or key has no field
in its struct. When a part is left out, the struct has a last field ``omitted``:
a 1-by-N struct with the char fields ``part`` (the part name), ``class`` (the
class the record refused), ``path`` (where in the record it sits, as the
writer's error names it, ``.appdata.<key>...``) and ``identifier`` (the
recorder's error: ``mml_record:class`` or ``mml_record:credential``). A state
with nothing left out has no ``omitted`` field, so its record is the bytes the
recorder wrote before parts could be left out.

The chain form (``osprey-mml-state/2``)
----------------------------------------

One JSON object, in the record's canonical bytes (keys sorted, one space of
indent, ASCII, one closing newline)::

    {"record": "osprey-mml-state/2",
     "base": "<file name>",            optional
     "omitted": <struct entry>,        optional, as in the whole form
     "parts": {"session": <entry>,
               "AO": <part>, "AD": <part>, "THERING": <part>,
               "globals": {"<name>": <part>, ...},
               "appdata": {"<key>": <part>, ...}}}

A ``<part>`` is one of

- an entry of the typed record: the part's value;
- ``{"$base": true}``: the value is that of the same part in the base record;
- ``{"$same": "<part name>"}``: the value is that of an earlier part of this
  record (in record order) that is not itself a ``$same``; ``AO`` and
  ``appdata.AcceleratorObjects`` are the same value, as are ``THERING`` and
  ``globals.THERING``, and each is written once.

``base`` names the record this one is a delta of: a file in the same folder,
whole or chain. A record without ``base`` holds no ``$base``. The set of parts
is complete in every record: a global or key that is gone has no part, and a
left-out part has none either.

The writer decides ``$base`` and ``$same`` by MATLAB's own serialisation of the
value (equal bytes, equal value); the reader never needs to compare values.
:func:`delta` makes the same decision by value equality, for a writer of
expected records in tests.

Reading
-------

:func:`read_state` reads either form and follows ``base`` to the first whole
record or chain record without one. ``State.value`` is the struct of the whole
form, so the state of call N read from a chain is equal to the whole record the
recorder would have written for it. ``State.fresh`` names the parts the record
itself wrote (not ``$base``): a part outside it on both sides of a comparison is
the part of the base on both sides.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeAlias

from osprey_facility.layers.mml import record
from osprey_facility.layers.mml.record import Char, RecordError, Struct, Value

__all__ = [
    "CHAIN_FORMAT",
    "GROUPS",
    "TOP_PARTS",
    "Base",
    "Omission",
    "Part",
    "Same",
    "State",
    "delta",
    "dumps_chain",
    "dumps_whole",
    "loads_state",
    "read_state",
    "whole_value",
]

#: The tag of the chain form, the document's ``record`` key.
CHAIN_FORMAT = "osprey-mml-state/2"

#: The single parts after ``session``, in record order.
TOP_PARTS = ("AO", "AD", "THERING")

#: The groups of named parts, in record order.
GROUPS = ("globals", "appdata")

#: The fields of an omission, in the order of the ``omitted`` struct.
_OMISSION_FIELDS = ("part", "class", "path", "identifier")


@dataclass(frozen=True)
class Omission:
    """A part left out of the record: its name, the refused class, where, and why."""

    part: str
    cls: str
    path: str
    identifier: str


@dataclass(frozen=True)
class Base:
    """The marker of a part whose value is that of the same part in the base."""


@dataclass(frozen=True)
class Same:
    """The marker of a part whose value is that of the earlier part ``part``."""

    part: str


Part: TypeAlias = Value | Base | Same


@dataclass(frozen=True)
class State:
    """A recorded state, rebuilt in full whatever form it was read from.

    ``parts`` maps each recorded part name to its value, in record order; a
    left-out part is absent and named in ``omitted``. ``fresh`` names the parts
    the record wrote itself (every part for a whole record).
    """

    session: Value
    parts: Mapping[str, Value]
    omitted: tuple[Omission, ...] = ()
    fresh: frozenset[str] = field(default_factory=frozenset)

    @property
    def value(self) -> Struct:
        """The struct of the whole form of this state."""
        return whole_value(self.session, self.parts, self.omitted)


# --------------------------------------------------------------------------- parts


def _order_key(name: str) -> tuple[int, str]:
    if name == "session":
        return (0, "")
    if name in TOP_PARTS:
        return (1 + TOP_PARTS.index(name), "")
    group, _, key = name.partition(".")
    if group not in GROUPS or not key or "." in key:
        raise RecordError(f"{name!r} is not a part name of the state record")
    return (1 + len(TOP_PARTS) + GROUPS.index(group), key)


def _ordered(names: Iterable[str]) -> list[str]:
    return sorted(names, key=_order_key)


def _omitted_value(omitted: tuple[Omission, ...]) -> Struct:
    return Struct(
        (1, len(omitted)),
        _OMISSION_FIELDS,
        tuple(
            (
                record.char(o.part),
                record.char(o.cls),
                record.char(o.path),
                record.char(o.identifier),
            )
            for o in omitted
        ),
    )


def whole_value(
    session: Value, parts: Mapping[str, Value], omitted: Iterable[Omission] = ()
) -> Struct:
    """The struct of the whole form: ``session``, the parts, ``omitted`` if any."""
    omitted = tuple(omitted)
    for name in parts:
        _order_key(name)
    fields: list[tuple[str, Value]] = [("session", session)]
    fields += [(name, parts[name]) for name in TOP_PARTS if name in parts]
    for group in GROUPS:
        keys = sorted(n.partition(".")[2] for n in parts if n.startswith(group + "."))
        fields.append((group, record.scalar_struct((k, parts[f"{group}.{k}"]) for k in keys)))
    if omitted:
        fields.append(("omitted", _omitted_value(omitted)))
    return record.scalar_struct(fields)


def _text(value: Value, where: str) -> str:
    if not isinstance(value, Char) or len(value.rows) != 1:
        raise RecordError(f"{where} is not a char row")
    return value.text


def _omissions(value: Value) -> tuple[Omission, ...]:
    if (
        not isinstance(value, Struct)
        or value.fields != _OMISSION_FIELDS
        or len(value.size) != 2
        or value.size[0] != 1
    ):
        raise RecordError(f"omitted is not a 1-by-N struct of {', '.join(_OMISSION_FIELDS)}")
    return tuple(
        Omission(
            *(_text(v, f".omitted({i + 1}).{f}") for f, v in zip(_OMISSION_FIELDS, e, strict=True))
        )
        for i, e in enumerate(value.elements)
    )


def _from_whole(value: Value) -> State:
    if not isinstance(value, Struct) or value.size != (1, 1):
        raise RecordError("a whole state record holds one 1x1 struct")
    fields = dict(zip(value.fields, value.elements[0], strict=True))
    expected = ["session", *(n for n in TOP_PARTS if n in fields), *GROUPS]
    if "omitted" in fields:
        expected.append("omitted")
    if list(value.fields) != expected:
        raise RecordError(f"the state record's fields {list(value.fields)} are not {expected}")
    parts: dict[str, Value] = {n: fields[n] for n in TOP_PARTS if n in fields}
    for group in GROUPS:
        inner = fields[group]
        if not isinstance(inner, Struct) or inner.size != (1, 1):
            raise RecordError(f".{group} is not a 1x1 struct")
        for key, v in zip(inner.fields, inner.elements[0], strict=True):
            parts[f"{group}.{key}"] = v
    omitted = _omissions(fields["omitted"]) if "omitted" in fields else ()
    return State(fields["session"], parts, omitted, frozenset(parts) | {"session"})


# --------------------------------------------------------------------------- the chain form


def _marker(entry: Any, where: str) -> Base | Same | None:
    if not isinstance(entry, dict):
        raise RecordError(f"{where}: a part is an object, not {type(entry).__name__}")
    if "$base" in entry:
        if entry != {"$base": True}:
            raise RecordError(f'{where}: the base marker is exactly {{"$base": true}}')
        return Base()
    if "$same" in entry:
        if set(entry) != {"$same"} or not isinstance(entry["$same"], str):
            raise RecordError(f'{where}: the same marker is exactly {{"$same": <part name>}}')
        return Same(entry["$same"])
    return None


def _chain_parts(parts: Any) -> dict[str, Any]:
    if not isinstance(parts, dict):
        raise RecordError("parts is a JSON object")
    allowed = {"session", *TOP_PARTS, *GROUPS}
    if not set(parts) <= allowed or "session" not in parts or not set(GROUPS) <= set(parts):
        raise RecordError(
            f"parts has the keys {sorted(parts)}; it needs session, globals and appdata "
            f"and may have {', '.join(TOP_PARTS)}"
        )
    flat: dict[str, Any] = {n: parts[n] for n in ("session", *TOP_PARTS) if n in parts}
    for group in GROUPS:
        if not isinstance(parts[group], dict):
            raise RecordError(f"parts.{group} is a JSON object")
        for key, entry in parts[group].items():
            flat[f"{group}.{key}"] = entry
    return flat


def loads_state(data: bytes | str, base: State | None = None) -> State:
    """The state a record's bytes hold, whole or chain.

    ``base`` is the state of the record a chain record names; a record that
    names a base needs it.

    Raises:
        RecordError: the bytes are no state record, a marker points nowhere, or
            the record names a base and none is given.
    """
    try:
        document = json.loads(data)
    except (ValueError, UnicodeDecodeError) as err:
        raise RecordError(f"the state record is not JSON: {err}") from None
    if not isinstance(document, dict):
        raise RecordError("a state record is a JSON object")
    if document.get("record") == record.FORMAT:
        return _from_whole(record.loads(data))
    if document.get("record") != CHAIN_FORMAT:
        raise RecordError(
            f"record format {document.get('record')!r} is not {record.FORMAT} or {CHAIN_FORMAT}"
        )
    extra = set(document) - {"record", "base", "parts", "omitted"}
    if extra or "parts" not in document:
        raise RecordError(
            f"a chain state record has parts, and base and omitted only: {sorted(extra)}"
        )
    if "base" in document and base is None:
        raise RecordError(f"the record is a delta of {document['base']!r}; read it with its base")
    if "base" not in document:
        base = None
    flat = _chain_parts(document["parts"])
    values: dict[str, Value] = {}
    fresh: set[str] = set()
    for name in _ordered(flat):
        where = f"parts.{name}"
        mark = _marker(flat[name], where)
        if isinstance(mark, Base):
            if name == "session":
                raise RecordError(f"{where}: the session is always written")
            if base is None or name not in base.parts:
                raise RecordError(f"{where}: the base has no part {name}")
            values[name] = base.parts[name]
            continue
        fresh.add(name)
        if isinstance(mark, Same):
            target = mark.part
            if target not in values or isinstance(_marker(flat[target], target), Same):
                raise RecordError(f"{where}: {target!r} is no earlier written part of this record")
            values[name] = values[target]
            continue
        values[name] = record.from_entry(flat[name], f".{name}")
    omitted = (
        _omissions(record.from_entry(document["omitted"], ".omitted"))
        if "omitted" in document
        else ()
    )
    if not omitted and "omitted" in document:
        raise RecordError("omitted is written only when a part is left out")
    session = values.pop("session")
    return State(session, values, omitted, frozenset(fresh))


def read_state(path: str | Path, cache: dict[Path, State] | None = None) -> State:
    """The state the record file at ``path`` holds, its base chain followed.

    ``cache`` (resolved path -> state) is filled with every record read, so
    reading call N after call N-1 of the same folder reads one file.

    Raises:
        RecordError: a file of the chain cannot be read or is no state record,
            or the chain names a file outside its folder or loops.
    """
    cache = {} if cache is None else cache
    target = Path(path).resolve()
    pending: list[tuple[Path, bytes, str | None]] = []
    seen: set[Path] = set()
    while target not in cache:
        if target in seen:
            raise RecordError(f"{target}: the base chain loops")
        seen.add(target)
        try:
            data = target.read_bytes()
        except OSError as err:
            raise RecordError(f"{target}: cannot read the state record: {err.strerror}") from None
        name = _base_name(data, target)
        pending.append((target, data, name))
        if name is None:
            break
        target = target.with_name(name)
    for file, data, name in reversed(pending):
        base = cache[file.with_name(name)] if name is not None else None
        try:
            cache[file] = loads_state(data, base)
        except RecordError as err:
            raise RecordError(f"{file}: {err.message}") from None
    return cache[Path(path).resolve()]


def _base_name(data: bytes, file: Path) -> str | None:
    try:
        document = json.loads(data)
    except (ValueError, UnicodeDecodeError) as err:
        raise RecordError(f"{file}: the state record is not JSON: {err}") from None
    if not isinstance(document, dict) or document.get("record") != CHAIN_FORMAT:
        return None
    name = document.get("base")
    if name is None:
        return None
    if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\\" in name:
        raise RecordError(f"{file}: the base {name!r} is not a file name in the record's folder")
    return name


# --------------------------------------------------------------------------- writing


def _check_parts(parts: Mapping[str, Any]) -> list[str]:
    names = _ordered(parts)
    if "session" in parts:
        raise RecordError("the session is given apart from the parts")
    return names


def dumps_whole(
    session: Value, parts: Mapping[str, Value], omitted: Iterable[Omission] = ()
) -> bytes:
    """The canonical bytes of the whole form of a state."""
    return record.dumps(whole_value(session, parts, omitted))


def dumps_chain(
    session: Value,
    parts: Mapping[str, Part],
    omitted: Iterable[Omission] = (),
    base: str | None = None,
) -> bytes:
    """The canonical bytes of a chain record.

    ``parts`` maps each part name to its value, :class:`Base` or :class:`Same`;
    ``base`` names the base record's file (needed when a part is :class:`Base`).

    Raises:
        RecordError: a part name is unknown, a :class:`Base` has no base, or a
            :class:`Same` names no earlier written part.
    """
    omitted = tuple(omitted)
    names = _check_parts(parts)
    tree: dict[str, Any] = {"session": record.to_entry(session, ".session")}
    for group in GROUPS:
        tree[group] = {}
    for i, name in enumerate(names):
        part = parts[name]
        if isinstance(part, Base):
            if base is None:
                raise RecordError(f"{name}: a base marker needs a base")
            entry: Any = {"$base": True}
        elif isinstance(part, Same):
            if part.part not in names[:i] or isinstance(parts[part.part], Same):
                raise RecordError(f"{name}: {part.part!r} is no earlier written part")
            entry = {"$same": part.part}
        else:
            entry = record.to_entry(part, f".{name}")
        group, _, key = name.partition(".")
        if key:
            tree[group][key] = entry
        else:
            tree[name] = entry
    document: dict[str, Any] = {"record": CHAIN_FORMAT, "parts": tree}
    if base is not None:
        document["base"] = base
    if omitted:
        document["omitted"] = record.to_entry(_omitted_value(omitted), ".omitted")
    text = json.dumps(document, indent=1, sort_keys=True, ensure_ascii=True) + "\n"
    return text.encode("ascii")


def delta(parts: Mapping[str, Value], base: State | None) -> dict[str, Part]:
    """The parts of a chain record of ``parts`` on ``base``, as the writer marks them.

    A part equal to the same part of ``base`` is :class:`Base`; otherwise a part
    equal to an earlier part (record order) that is not a :class:`Same` is
    :class:`Same` of the first such part; otherwise the value.
    """
    out: dict[str, Part] = {}
    targets: list[str] = []
    for name in _check_parts(parts):
        value = parts[name]
        if base is not None and name in base.parts and base.parts[name] == value:
            out[name] = Base()
        elif (twin := next((t for t in targets if parts[t] == value), None)) is not None:
            out[name] = Same(twin)
            continue
        else:
            out[name] = value
        targets.append(name)
    return out
