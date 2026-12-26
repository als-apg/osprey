"""Each key that gives a wired channel a value of its own, where its model gives it one.

A behaviour is the mapping under an address in ``simulation/behaviours.yaml``, or
the ``simulation`` mapping of a channel record or of a fix that sets or adds a
channel. A channel is wired when a wiring record of any model names it under
``inputs`` or ``reads``: as an ``address``, under ``also``, or as a ``weight``.

Both are judged with the fixes applied, as the build does: a fix may replace the
behaviour a layer states, or take a channel out of a layer's wiring. What a fix
repeats under ``was`` is no statement of its own.

A file that cannot be read as the records it is to hold is named when it seems to
state such a key, and beside a file that does: whether a channel is wired depends
on it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

_BEHAVIOURS = "simulation/behaviours.yaml"
_FIXES = "provenance/fixes.yaml"
_KEYS = ("linear", "gate", "pulse", "topoff_lifetime")
_SIDES = ("inputs", "reads")
#: One of the keys in a file that cannot be read.
_MENTION = re.compile(rf"""(?:^|[-\s{{,"'])({"|".join(_KEYS)})["']?\s*:""", re.MULTILINE)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
#: What a record states as one value, as a mapping, as a list of records, and as names.
_ONE_VALUE = ("address", "device", "id", "kind", "name", "op", "place")
_NESTED = ("on", "fields", "record", "simulation")
_LISTED = ("wiring", *_SIDES)
_NAMING = ("also",)
#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a value that is not of the type its tag names.
_UNREADABLE = (OSError, yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)


class _Block(dict[Any, Any]):
    """A mapping of a file, with the line each of its keys is on."""

    lines: dict[str, int]


#: The channels a wiring record lists, per side.
_Listed = dict[str, list[_Block]]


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
    """One sentence per key left on a wired channel, in file order."""
    fixes = _blocks(_get(_load(root / _FIXES), "fixes"))
    layers = [
        (rel, _blocks(document)) for rel, document in _layers(root, "records", "channels.yaml")
    ]
    stated = [
        (rel, block.lines[key], subject, key, address)
        for rel, subject, address, block in _behaviours(root, layers, fixes)
        for key in _KEYS
        if key in block
    ]
    unread = [
        rel
        for rel in (
            _BEHAVIOURS,
            *(rel for rel, _held in _layers(root, "records", "channels.yaml")),
            _FIXES,
            *(rel for rel, _held in _layers(root, "simulation", "models.yaml")),
        )
        if not _reads(root, rel)
    ]
    if not stated and not any(_seems_to_state(root / rel) for rel in unread):
        return []
    wired = _wired(root, [channel for _rel, channels in layers for channel in channels], fixes)
    files = list(dict.fromkeys(rel for rel, *_rest in stated))
    left = [
        f"`{rel}` line {line}: {subject} states `{key}`, and {_wire(wired[address])} the "
        "channel; delete the key, or take the channel out of the wiring"
        for rel, line, subject, key, address in sorted(
            stated, key=lambda one: (files.index(one[0]), one[1])
        )
        if address in wired
    ]
    left += [
        f"`{rel}` cannot be read, and which channels give themselves a value depends on it; "
        "repair it first"
        for rel in unread
    ]
    return list(dict.fromkeys(left))  # an aliased record is met more than once


def _wire(models: set[str]) -> str:
    names = " and ".join(f"`{name}`" for name in sorted(models))
    return f"the models {names} wire" if len(models) > 1 else f"the model {names} wires"


def _behaviours(
    root: Path, layers: list[tuple[str, list[_Block]]], fixes: list[_Block]
) -> Iterator[tuple[str, str, str, _Block]]:
    """Each behaviour in force: its file, what to call it, its channel, the mapping."""
    of_channels = [fix for fix in fixes if fix.get("kind") == "channel"]
    behaviours = _load(root / _BEHAVIOURS)
    found = [
        (_BEHAVIOURS, str(address), behaviour)
        for address, behaviour in (behaviours.items() if isinstance(behaviours, dict) else ())
    ]
    found += [
        (rel, str(channel.get("id")), channel.get("simulation"))
        for rel, channels in layers
        for channel in channels
    ]
    # A `set` replaces what every layer states; a dropped channel has no behaviour.
    replaced = {
        str(fix.get("id"))
        for fix in of_channels
        if fix.get("op") == "drop" or (fix.get("op") == "set" and "simulation" in _fixed(fix))
    }
    for rel, address, behaviour in found:
        if isinstance(behaviour, _Block) and address not in replaced:
            yield rel, f"`{address}`", address, behaviour
    for fix in of_channels:
        behaviour = _fixed(fix).get("simulation")
        if isinstance(behaviour, _Block):
            address = str(fix.get("id"))
            yield _FIXES, f"the fix on `{address}`", address, behaviour


def _fixed(fix: _Block) -> dict[Any, Any]:
    """What a fix states: the ``fields`` of a ``set``, the ``record`` of an ``add``."""
    stated = fix.get({"set": "fields", "add": "record"}.get(str(fix.get("op")), ""))
    return stated if isinstance(stated, dict) else {}


# -- the files ------------------------------------------------------------------


def _load(path: Path) -> Any:
    try:
        return yaml.load(path.read_bytes().decode("utf-8"), Loader=_Loader)
    except _UNREADABLE:
        return None


def _reads(root: Path, rel: str) -> bool:
    """Whether the file *rel* is missing, or loads as the records it is to hold."""
    try:
        held = yaml.load((root / rel).read_bytes().decode("utf-8"), Loader=_Loader)
        if rel == _BEHAVIOURS:
            return held is None or isinstance(held, dict) and _are_mappings(held.values())
        if rel == _FIXES:
            return (
                held is None or isinstance(held, dict) and _are_records(held.get("fixes") or None)
            )
        return _are_records(held)
    except FileNotFoundError:
        return not any(
            step.is_symlink() and not os.path.exists(step)
            for step in (root / rel, *(root / rel).parents)
            if step.is_relative_to(root) and step != root
        )
    except (*_UNREADABLE, RecursionError):
        return False


def _seems_to_state(path: Path) -> bool:
    """Whether the file at *path*, which cannot be read, seems to state one of the keys."""
    try:
        text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
    except OSError:
        return False
    return _MENTION.search(_COMMENT.sub(r"\1", text)) is not None


def _are_mappings(values: Iterable[Any]) -> bool:
    return all(isinstance(value, dict | None) for value in values)


def _are_records(value: Any) -> bool:
    return value is None or (isinstance(value, list) and all(map(_is_record, value)))


def _is_record(value: Any) -> bool:
    """Whether *value* is a mapping whose names, lists and nested records have their shape."""
    return (
        isinstance(value, dict)
        and not any(isinstance(value.get(key), dict | list) for key in _ONE_VALUE)
        and all(_is_record(value[key]) for key in _NESTED if value.get(key) is not None)
        and all(_are_records(value.get(key)) for key in _LISTED)
        and all(
            isinstance(value.get(key), list | None)
            and not any(isinstance(item, dict | list) for item in value.get(key) or ())
            for key in _NAMING
        )
    )


def _layers(root: Path, folder: str, name: str) -> Iterator[tuple[str, Any]]:
    """The file a person keeps, then that of each imported layer: its path and what it holds."""
    for path in (root / folder / name, *sorted(root.glob(f"imported/*/{name}"))):
        yield path.relative_to(root).as_posix(), _load(path)


def _blocks(value: Any) -> list[_Block]:
    return [item for item in value if isinstance(item, _Block)] if isinstance(value, list) else []


def _get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else None


# -- the wiring -----------------------------------------------------------------


def _wired(root: Path, channels: list[_Block], fixes: list[_Block]) -> dict[str, set[str]]:
    """The models that wire each channel, as the layers and the fixes leave the wiring."""
    nodes: dict[str, Any] = {}
    for channel in channels:
        if "on" in channel:
            nodes.setdefault(str(channel.get("id")), channel["on"])
    for fix in fixes:
        if fix.get("kind") == "channel" and "on" in _fixed(fix):
            nodes[str(fix.get("id"))] = _fixed(fix)["on"]

    models: list[tuple[str, dict[Any, Any]]] = [
        (str(model.get("name")), model)
        for _rel, document in _layers(root, "simulation", "models.yaml")
        for model in _blocks(document)
    ]
    models += [(str(fix.get("id")), _fixed(fix)) for fix in fixes if _is(fix, "add", "model")]
    records: dict[str, _Listed] = {}
    for name, model in models:
        for record in _blocks(model.get("wiring")):
            listed = records.setdefault(_record_id(name, record, nodes), {})
            for side in _SIDES:  # each layer adds its channels to the record
                listed.setdefault(side, []).extend(_blocks(record.get(side)))
    for op in ("add", "set"):
        for fix in fixes:
            if _is(fix, op, "wiring") and (op == "add" or str(fix.get("id")) in records):
                listed = records.setdefault(str(fix.get("id")), {})
                fixed = _fixed(fix)
                listed.update({side: _blocks(fixed[side]) for side in _SIDES if side in fixed})

    gone = {
        kind: {str(fix.get("id")) for fix in fixes if _is(fix, "drop", kind)}
        for kind in ("channel", "wiring", "model")
    }
    wired: dict[str, set[str]] = {}
    for wiring, listed in records.items():
        owner = wiring.partition("/")[0]
        if wiring in gone["wiring"] or owner in gone["model"] or _own(listed) <= gone["channel"]:
            continue
        for address in _addresses(listed):
            wired.setdefault(address, set()).add(owner)
    return wired


def _is(fix: _Block, op: str, kind: str) -> bool:
    return (fix.get("op"), fix.get("kind")) == (op, kind)


def _own(listed: _Listed) -> set[str]:
    """The ``address`` of each channel a record lists."""
    return {str(entry.get("address")) for entries in listed.values() for entry in entries}


def _addresses(listed: _Listed) -> set[str]:
    """Every channel a record names: each ``address`` and ``also``, and an input's ``weight``."""
    named: list[Any] = []
    for side, entries in listed.items():
        for entry in entries:
            also = entry.get("also")
            named += [entry.get("address"), *(also if isinstance(also, list) else ())]
            named += [entry.get("weight")] if side == "inputs" else []
    return {address for address in named if isinstance(address, str)}


def _record_id(model: str, record: _Block, nodes: dict[str, Any]) -> str:
    """The id the build gives a record: ``<model>/<device or place>/<quantity>``.

    The node is the record's own, else the one all its channels are on. A record
    without one has its first channel in that place.
    """
    addresses = [str(item.get("address")) for side in _SIDES for item in _blocks(record.get(side))]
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
    slices = record.get("slices")
    if record.get("element"):
        parts.append(str(record["element"]))
    elif isinstance(slices, list) and slices:
        first = slices[0].get("element") if isinstance(slices[0], dict) else slices[0]
        parts.append(f"{first}+{len(slices) - 1}" if len(slices) > 1 else str(first))
    engine = record.get("engine")
    words = dict(engine) if isinstance(engine, dict) else {}
    attribute, index = words.pop("attribute", None), words.pop("index", None)
    if attribute is not None or index is not None:
        at = f"[{index}]" if index is not None else ""
        parts.append(f"{'' if attribute is None else attribute}{at}")
    bare = [words.pop(word, None) for word in ("axis", "signal")]
    parts += [str(word) for word in bare if word is not None]
    parts += [f"{key}={words[key]}" for key in sorted(words, key=str)]
    return ".".join(parts) or "value"
