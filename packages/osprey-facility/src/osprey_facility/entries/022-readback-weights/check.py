"""Each readback in a pyAT model that states other slice weights than its setpoint.

A record with only ``reads`` reads back the setpoint of a record with ``inputs``
in the same model when both name the same elements in the same order, the same
``attribute`` and the same ``index``. How the value is split between the elements
is the setpoint's to state: the readback states its weights, or none. An element
without a weight weighs 1. Records whose ``engine`` states a ``signal`` are
turn-by-turn records and pair with nothing.

The records are judged as the layers and the fixes leave them. What a fix repeats
under ``was`` is no statement of its own.

A file that cannot be read as the records it is to hold is named when it seems to
state a weight, and while a readback states weights: what that readback pairs with
depends on it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import yaml

_FIXES = "provenance/fixes.yaml"
_IMPORTED = "imported"
_SIDES = ("inputs", "reads")
#: A weight in a file that cannot be read.
_MENTION = re.compile(r"""(?:^|[-\s{,"'])weight["']?\s*:""", re.MULTILINE)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
#: What a record states as one value, as a mapping, and as a list of records.
_ONE_VALUE = (
    *("address", "attribute", "device", "element", "id", "index"),
    *("kind", "name", "op", "place", "signal"),
)
_NESTED = ("on", "fields", "record")
_LISTED = ("wiring", *_SIDES)
#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a value that is not of the type its tag names.
_UNREADABLE = (OSError, yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError, RecursionError)
#: What a file holds that is there and is not the records it is to hold.
_UNREAD = object()


class _Block(dict[Any, Any]):
    """A mapping of a file, with the line each of its keys is on."""

    lines: dict[str, int]


class _Record(NamedTuple):
    """One wiring record as its sources leave it."""

    fields: dict[Any, Any]
    #: The file and line of each ``slices`` in force.
    places: list[tuple[str, int]]


class _Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):  # type: ignore[misc]
    """A safe loader that reads only ``true`` and ``false`` as booleans, so ``on`` is a word."""


def _block(loader: _Loader, node: yaml.MappingNode) -> Iterator[_Block]:
    block = _Block()
    block.lines = {}
    yield block  # before its values: a block may hold itself
    block.update(loader.construct_mapping(node))
    # By now the node also holds the keys it merges in, ahead of its own.
    for key, _value in node.value:
        if isinstance(key, yaml.ScalarNode):
            block.lines[key.value] = key.start_mark.line + 1


_BOOL = "tag:yaml.org,2002:bool"
_Loader.yaml_implicit_resolvers = {
    first: [(tag, pattern) for tag, pattern in resolvers if tag != _BOOL]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    _BOOL, re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)
_Loader.add_constructor("tag:yaml.org,2002:map", _block)


def remaining(root: Path) -> list[str]:
    """One sentence per place that states such weights, in file order."""
    layers = _imported(root)
    models = ["simulation/models.yaml", *(f"{layer}/models.yaml" for layer in layers)]
    channels = ["records/channels.yaml", *(f"{layer}/channels.yaml" for layer in layers)]
    files = [*models, _FIXES, *channels]
    held = {rel: _load(root, rel) for rel in files}
    fixes = _blocks(_get(held[_FIXES], "fixes"))
    nodes = _nodes([channel for rel in channels for channel in _blocks(held[rel])], fixes)
    stated = [
        (rel, str(model.get("name")), model) for rel in models for model in _blocks(held[rel])
    ]
    stated += [
        (_FIXES, str(fix.get("id")), _fixed(fix)) for fix in fixes if _is(fix, "add", "model")
    ]
    engines = _engines(stated, fixes)
    records = _records(stated, fixes, nodes)

    weighted = {name: record for name, record in records.items() if _reads_with_weights(record)}
    said: set[tuple[int, int, str]] = set()  # an aliased record is met more than once
    for name, record in weighted.items():
        model = name.partition("/")[0]
        setpoint = _setpoint(record, [r for n, r in records.items() if n.startswith(f"{model}/")])
        if setpoint is None or engines.get(model) != "pyat":
            continue
        reads = ", ".join(f"`{address}`" for address in dict.fromkeys(_addresses(record.fields)))
        said |= {
            (
                files.index(rel),
                line,
                f"`{rel}` line {line}: the model `{model}` reads {reads} back from the elements "
                f"of the setpoint `{setpoint}` with other weights than the setpoint states; "
                "delete the weights, or delete the record",
            )
            for rel, line in record.places
        }
    left = [sentence for _file, _line, sentence in sorted(said)]
    unread = [rel for rel in files if held[rel] is _UNREAD]
    if weighted or any(_seems_to_state(root / rel) for rel in unread):
        left += [
            f"`{rel}` cannot be read, and which readbacks state other weights than their "
            "setpoint depends on it; repair it first"
            for rel in unread
        ]
    return left


# -- the pairs ------------------------------------------------------------------


def _reads_with_weights(record: _Record) -> bool:
    """Whether the record only reads, and states a weight other than 1."""
    fields = record.fields
    if _blocks(fields.get("inputs")) or not _blocks(fields.get("reads")) or _signal(fields):
        return False
    return any(weight != 1 for weight in _weights(fields))


def _setpoint(record: _Record, others: Iterable[_Record]) -> str | None:
    """The setpoint on the elements of *record*; ``None`` without one, or with its weights."""
    found = None
    for other in others:
        inputs = _blocks(other.fields.get("inputs"))
        if inputs and not _signal(other.fields) and _target(other.fields) == _target(record.fields):
            if _weights(other.fields) == _weights(record.fields):
                return None
            found = found or str(inputs[0].get("address"))
    return found


def _signal(fields: dict[Any, Any]) -> bool:
    return _get(fields.get("engine"), "signal") is not None


def _target(fields: dict[Any, Any]) -> tuple[Any, ...]:
    engine = fields.get("engine")
    elements = [_element(piece) for piece in _slices(fields)] or [fields.get("element")]
    return elements, _get(engine, "attribute"), _get(engine, "index")


def _weights(fields: dict[Any, Any]) -> list[float]:
    stated = [_get(piece, "weight") for piece in _slices(fields)] or [None]
    return [1 if weight is None else weight for weight in stated]


def _element(piece: Any) -> Any:
    """The element a slice names, in a mapping or alone."""
    return piece.get("element") if isinstance(piece, dict) else piece


def _slices(fields: dict[Any, Any]) -> list[Any]:
    slices = fields.get("slices")
    return slices if isinstance(slices, list) else []


# -- the wiring as the layers and the fixes leave it ----------------------------


def _engines(stated: list[tuple[str, str, _Block]], fixes: list[_Block]) -> dict[str, Any]:
    """The engine of each model that states one."""
    engines: dict[str, Any] = {}
    for _rel, name, model in stated:
        if model.get("engine") is not None:
            engines.setdefault(name, model["engine"])
    for fix in fixes:
        if _is(fix, "set", "model") and "engine" in _fixed(fix):
            engines[str(fix.get("id"))] = _fixed(fix)["engine"]
    return engines


def _records(
    stated: list[tuple[str, str, _Block]], fixes: list[_Block], nodes: dict[str, Any]
) -> dict[str, _Record]:
    """Each wiring record in force, by the id the build gives it."""
    records: dict[str, _Record] = {}

    def join(name: str, rel: str, block: _Block) -> None:
        """Lay what one source states of a record beside what the others do."""
        fields, places = records.setdefault(name, _Record({}, []))
        for key, value in block.items():
            if key in _SIDES:  # each source adds its channels to the record
                fields[key] = [*(fields.get(key) or ()), *(value or ())]
            else:
                fields.setdefault(key, value)
        if "slices" in block:
            places.append((rel, block.lines["slices"]))

    for rel, model, block in stated:
        for record in _blocks(block.get("wiring")):
            join(_record_id(model, record, nodes), rel, record)
    for fix in fixes:
        if _is(fix, "add", "wiring"):
            join(str(fix.get("id")), _FIXES, _fixed(fix))
    for fix in fixes:
        name, fixed = str(fix.get("id")), _fixed(fix)
        if _is(fix, "set", "wiring") and name in records:
            records[name].fields.update(fixed)
            if "slices" in fixed:
                records[name].places[:] = [(_FIXES, fixed.lines["slices"])]

    gone = {
        kind: {str(fix.get("id")) for fix in fixes if _is(fix, "drop", kind)}
        for kind in ("channel", "wiring", "model")
    }
    return {
        name: record
        for name, record in records.items()
        if name not in gone["wiring"]
        and name.partition("/")[0] not in gone["model"]
        and not set(_addresses(record.fields)) <= gone["channel"]
    }


def _nodes(channels: list[_Block], fixes: list[_Block]) -> dict[str, Any]:
    """The ``on`` of each channel."""
    nodes: dict[str, Any] = {}
    for channel in channels:
        if "on" in channel:
            nodes.setdefault(str(channel.get("id")), channel["on"])
    for fix in fixes:
        if fix.get("kind") == "channel" and "on" in _fixed(fix):
            nodes[str(fix.get("id"))] = _fixed(fix)["on"]
    return nodes


def _is(fix: _Block, op: str, kind: str) -> bool:
    return (fix.get("op"), fix.get("kind")) == (op, kind)


def _fixed(fix: _Block) -> _Block:
    """What a fix states: the ``fields`` of a ``set``, the ``record`` of an ``add``."""
    stated = fix.get({"set": "fields", "add": "record"}.get(str(fix.get("op")), ""))
    return stated if isinstance(stated, _Block) else _Block()


def _addresses(fields: dict[Any, Any]) -> list[str]:
    """The ``address`` of each channel a record lists."""
    return [str(entry.get("address")) for side in _SIDES for entry in _blocks(fields.get(side))]


def _record_id(model: str, record: _Block, nodes: dict[str, Any]) -> str:
    """The id the build gives a record: ``<model>/<device or place>/<quantity>``.

    The node is the record's own, else the one all its channels are on. A record
    without one has its first channel in that place.
    """
    addresses = _addresses(record)
    if record.get("on") is not None:
        node = _node(record["on"])
    else:
        found = {_node(nodes.get(address)) for address in addresses}
        node = found.pop() if len(found) == 1 else None
    return f"{model}/{node or (addresses or ['-'])[0]}/{_quantity(record)}"


def _node(on: Any) -> str | None:
    named = [str(on[kind]) for kind in ("device", "place") if _get(on, kind) is not None]
    return named[0] if len(named) == 1 else None


def _quantity(record: _Block) -> str:
    """The quantity part of a record's id."""
    parts = []
    slices = _slices(record)
    if record.get("element"):
        parts.append(str(record["element"]))
    elif slices:
        first = _element(slices[0])
        parts.append(f"{first}+{len(slices) - 1}" if len(slices) > 1 else str(first))
    words = dict(record.get("engine") or {})
    attribute, index = words.pop("attribute", None), words.pop("index", None)
    if attribute is not None or index is not None:
        at = f"[{index}]" if index is not None else ""
        parts.append(f"{'' if attribute is None else attribute}{at}")
    bare = [words.pop(word, None) for word in ("axis", "signal")]
    parts += [str(word) for word in bare if word is not None]
    parts += [f"{key}={words[key]}" for key in sorted(words, key=str)]
    return ".".join(parts) or "value"


# -- the files ------------------------------------------------------------------


def _load(root: Path, rel: str) -> Any:
    """What the file *rel* holds; :data:`_UNREAD` when it is not the records it is to hold."""
    try:
        held = yaml.load((root / rel).read_bytes().decode("utf-8"), Loader=_Loader)
        if rel != _FIXES:
            return held if _are_records(held, engine=str) else _UNREAD
        fits = held is None or (isinstance(held, dict) and _are_records(held.get("fixes") or None))
        return held if fits else _UNREAD
    except FileNotFoundError:
        steps = [root / rel, *(root / rel).parents]
        return _UNREAD if any(map(_leads_nowhere, steps[: len(Path(rel).parts)])) else None
    except _UNREADABLE:
        return _UNREAD


def _imported(root: Path) -> list[str]:
    """Each imported layer, a link that leads nowhere included, an editor's lock file not."""
    try:
        inside = sorted((root / _IMPORTED).iterdir())
    except OSError:
        return []
    return [
        f"{_IMPORTED}/{path.name}"
        for path in inside
        if path.is_dir() or (_leads_nowhere(path) and not path.name.startswith("."))
    ]


def _leads_nowhere(path: Path) -> bool:
    return path.is_symlink() and not os.path.exists(path)


def _seems_to_state(path: Path) -> bool:
    """Whether the file at *path*, which cannot be read, seems to state a weight."""
    try:
        text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
    except OSError:
        return False
    return _MENTION.search(_COMMENT.sub(r"\1", text)) is not None


def _are_records(value: Any, engine: type = dict) -> bool:
    return value is None or (
        isinstance(value, list) and all(_is_record(item, engine) for item in value)
    )


def _is_record(value: Any, engine: type = dict) -> bool:
    """Whether *value* is a mapping whose names, numbers and nested records have their shape.

    A model names its engine, and a wiring record states a block for it: *engine* is
    the type that belongs there.
    """
    if not isinstance(value, dict):
        return False
    inner = str if value.get("kind") == "model" else dict  # what a fix states of a model
    block = value.get("engine")
    slices = [{"element": piece} if isinstance(piece, str) else piece for piece in _slices(value)]
    return (
        not any(isinstance(value.get(key), dict | list) for key in _ONE_VALUE)
        and isinstance(block, engine | None)
        and (not isinstance(block, dict) or _is_record(block))
        and all(_is_record(value[key], inner) for key in _NESTED if value.get(key) is not None)
        and all(_are_records(value.get(key)) for key in _LISTED)
        and isinstance(value.get("slices"), list | None)
        and all(_is_record(piece) and _is_number(piece.get("weight")) for piece in slices)
    )


def _is_number(value: Any) -> bool:
    return value is None or (isinstance(value, int | float) and not isinstance(value, bool))


def _blocks(value: Any) -> list[_Block]:
    return [item for item in value if isinstance(item, _Block)] if isinstance(value, list) else []


def _get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else None
