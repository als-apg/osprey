"""Each fact a further address of a wired channel states for itself.

An item under ``inputs`` or ``reads`` of a wiring record names its main address as
``address`` and the further ones under ``also``. A further address has every record
fact of the main one and may state none. ``further-address-facts`` deletes the ones
that repeat the main address; what is left differs, is a behaviour, or stands where
that step cannot delete it. The wiring and the main address's facts count as the
fixes leave them.

Each sentence also says what the further address has to state once it leaves
``also``, for the main address then no longer gives it.

A file that cannot be read as what it is to hold is named when it may name a further
address or state its facts, and when a fact found elsewhere waits on it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

_CHANNELS = "records/channels.yaml"
_BEHAVIOURS = "simulation/behaviours.yaml"
_MODELS = "simulation/models.yaml"
_FIXES = "provenance/fixes.yaml"
_IMPORTED = "imported"
_SIDES = ("inputs", "reads")

#: The facts of a wired channel, stated on its main address only.
_ONE_VALUE = (
    "role",
    "value_type",
    "element_type",
    "signal",
    "pair",
    "unit",
    "precision",
    "timeout_s",
    "start_window_s",
    "started_by",
    "stopped_by",
    "command",
)
_FACTS = (*_ONE_VALUE, "options", "shape", "tolerance", "tags", "attributes", "idle", "simulation")
#: The facts an address needs of its own outside ``also``. Not the waits and the
#: commands of a pair, which the build refuses on an address without one.
_RESTORED = (
    "role",
    "value_type",
    "options",
    "shape",
    "element_type",
    "signal",
    "unit",
    "precision",
    "tolerance",
    "tags",
    "attributes",
)
#: The last word of the signal by which a setpoint finds its one readback.
_READ_WORDS = ("_readback", "_status")

_ALSO = re.compile(r"(?<![\w-])also[\"']?\s*:")
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a value that is not of the type its tag names.
_UNREADABLE = (OSError, yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError, RecursionError)
#: What a file holds that is there and is not what it is to hold.
_UNREAD = object()


class _Block(dict[Any, Any]):
    """A mapping of a file, with the line each of its keys is on."""

    lines: dict[str, int]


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


class _Dumper(yaml.SafeDumper):
    """Writes a block of a file as a plain mapping."""

    def ignore_aliases(self, data: Any) -> bool:  # noqa: ARG002
        return True


_Dumper.add_representer(_Block, yaml.SafeDumper.represent_dict)


def remaining(root: Path) -> list[str]:
    """One sentence per fact stated on a further address, in file order."""
    layers = _layers(root)
    channels = [_CHANNELS, *(f"{layer}/channels.yaml" for layer in layers)]
    models = [_MODELS, *(f"{layer}/models.yaml" for layer in layers)]
    files = [*channels, _BEHAVIOURS, _FIXES, *models]
    held = {rel: _load(root, rel) for rel in files}
    read = {rel: None if held[rel] is _UNREAD else held[rel] for rel in files}

    records = [(rel, record) for rel in channels for record in _items(read[rel])]
    fixes = _items((read[_FIXES] or {}).get("fixes"))
    stated = _Stated([record for _rel, record in records], fixes)
    whole = all(held[rel] is not _UNREAD for rel in (*channels, *models))
    further = _further(
        [read[rel] for rel in models], [record for _rel, record in records], fixes, whole
    )
    found = [
        (rel, _line(record, key), str(record.get("id")), key, record[key])
        for rel, record in records
        for key in _FACTS
        if key in record
    ]
    found += [
        (_BEHAVIOURS, _line(read[_BEHAVIOURS], address), str(address), "simulation", None)
        for address in read[_BEHAVIOURS] or ()
    ]
    found += [
        (_FIXES, _line(_fixed(fix), key), str(fix.get("id")), key, _fixed(fix)[key])
        for fix in fixes
        if fix.get("kind") == "channel"
        for key in _FACTS
        if key in _fixed(fix)
    ]
    said = {  # an aliased block is met more than once
        (files.index(rel), line, _sentence(stated, further[name], name, rel, line, key, value))
        for rel, line, name, key, value in found
        if name in further
    }
    return [sentence for _file, _line, sentence in sorted(said)] + [
        f"`{rel}` cannot be read, and which facts a further address (`also`) states for itself "
        "depends on it; repair it first"
        for rel in files
        if held[rel] is _UNREAD
        and ((said and rel != _BEHAVIOURS) or _may_matter(root / rel, set(further)))
    ]


def _sentence(
    stated: _Stated, main: str, name: str, rel: str, line: int, key: str, value: Any
) -> str:
    held, ways = _value(stated, main, key), f"move it to `{main}`, delete it"
    if key == "simulation":
        states = "a behaviour (`simulation`)"
    elif key == "pair" and value == name:
        states, ways = f"`pair: {_shown(value)}`, its own address", "delete it"
    elif held is None:
        states = f"`{key}: {_shown(value)}`, which `{main}` does not state"
    elif _same(key, value, held):
        states = f"`{key}: {_shown(value)}`, as `{main}` does"
        ways = "delete it"
    else:
        states = f"`{key}: {_shown(value)}`, where `{main}` has `{_shown(held)}`"
    facts = {
        fact: _value(stated, main, fact)
        for fact in _RESTORED
        if any(value is not None for value in stated.in_force(main, fact))
        and not stated.in_force(name, fact)
    }
    setpoint = _value(stated, main, "role") == "setpoint"
    if not setpoint and str(facts.get("signal")).endswith(_READ_WORDS):
        del facts["signal"]  # with a second one, the setpoint finds no readback
    if setpoint and not stated.in_force(name, "pair"):
        facts["pair"] = name
    restore = f" and state `{_shown(facts)}` on it" if facts else ""
    return (
        f"`{rel}` line {line}: `{name}` stands under `also` of `{main}` and states {states}; "
        f"{ways}, or take `{name}` out of `also`{restore}"
    )


def _line(block: Any, key: Any) -> int:
    """The line of *key*, that of the anchor's block when a merge brings it."""
    return int(block.lines.get(str(key), 1))


def _shown(value: Any) -> str:
    """One line of YAML."""
    try:
        text = yaml.dump(
            value,
            Dumper=_Dumper,
            default_flow_style=True,
            sort_keys=False,
            allow_unicode=True,
            width=float("inf"),
        )
    except RecursionError:  # a block that holds itself
        return "..."
    return text.strip().removesuffix("...").strip()


# -- the files ------------------------------------------------------------------


def _load(root: Path, rel: str) -> Any:
    """What the file *rel* holds; :data:`_UNREAD` when it is not what it is to hold."""
    try:
        held = yaml.load((root / rel).read_bytes().decode("utf-8"), Loader=_Loader)
        fits = isinstance(held, dict | None) if rel == _BEHAVIOURS else _fits(rel, held)
        return held if fits else _UNREAD
    except FileNotFoundError:
        steps = [root / rel, *(root / rel).parents]
        return _UNREAD if any(map(_leads_nowhere, steps[: len(Path(rel).parts)])) else None
    except _UNREADABLE:
        return _UNREAD


def _layers(root: Path) -> list[str]:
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


def _may_matter(path: Path, further: set[str]) -> bool:
    """Whether the file at *path*, which cannot be read, may name or describe a further address."""
    try:
        text = _COMMENT.sub(r"\1", path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore"))
    except OSError:
        return bool(further)
    return _ALSO.search(text) is not None or any(name in text for name in further)


class _Stated:
    """What each channel states, in the layers and in the fixes."""

    def __init__(self, records: list[dict[Any, Any]], fixes: list[dict[Any, Any]]) -> None:
        self.layers: dict[str, list[dict[Any, Any]]] = {}
        self.fixes: dict[str, list[dict[Any, Any]]] = {}
        for record in records:
            self.layers.setdefault(str(record.get("id")), []).append(record)
        for fix in fixes:
            if fix.get("kind") == "channel":
                self.fixes.setdefault(str(fix.get("id")), []).append(_fixed(fix))

    def in_force(self, address: str, key: str) -> list[Any]:
        """Each value stated for *key*: those of the fix, else those of the layers."""
        for blocks in (self.fixes.get(address, ()), self.layers.get(address, ())):
            if values := [block[key] for block in blocks if key in block]:
                return values
        return []


# -- the values -----------------------------------------------------------------


def _value(stated: _Stated, address: str, key: str) -> Any:
    """What *address* has as *key* by itself: the value in force, else the default."""
    held = [value for value in stated.in_force(address, key) if value is not None]
    if held:
        return held[0]
    if key == "options":
        return ["FALSE", "TRUE"] if _value(stated, address, "value_type") == "bool" else None
    return {"role": "readback", "value_type": "float"}.get(key)


def _same(key: str, a: Any, b: Any) -> bool:
    """Whether two values of *key* are equal; a boolean never equals a number."""
    if a is b:
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same("", a[name], b[name]) for name in a)
    if isinstance(a, list) and isinstance(b, list):
        if key == "tags":  # a set
            a, b = sorted(a, key=str), sorted(b, key=str)
        return len(a) == len(b) and all(_same("", x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


# -- the wiring -----------------------------------------------------------------


def _further(
    models: list[Any],
    channels: list[dict[Any, Any]],
    fixes: list[dict[Any, Any]],
    whole: bool,
) -> dict[str, str]:
    """Each further address of a wired channel, and the main address it stands beside.

    Where a file is unread, so not the *whole* wiring is known, a fix counts
    although the record it sets is not found.
    """
    nodes: dict[str, Any] = {}
    for channel in channels:
        if channel.get("on") is not None:
            nodes.setdefault(str(channel.get("id")), channel["on"])
    for fix in fixes:
        if fix.get("kind") == "channel" and "on" in _fixed(fix):
            nodes[str(fix.get("id"))] = _fixed(fix)["on"]

    named = [(str(model.get("name")), model) for held in models for model in _items(held)]
    named += [(str(fix.get("id")), _fixed(fix)) for fix in fixes if _is(fix, "add", "model")]
    records: dict[str, dict[str, list[dict[Any, Any]]]] = {}
    for name, model in named:
        for record in _items(model.get("wiring")):
            listed = records.setdefault(_record_id(name, record, nodes), {})
            for side in _SIDES:  # each layer adds its channels to the record
                listed.setdefault(side, []).extend(_items(record.get(side)))
    for op in ("add", "set"):
        for fix in fixes:
            if _is(fix, op, "wiring") and (
                op == "add" or not whole or str(fix.get("id")) in records
            ):
                listed = records.setdefault(str(fix.get("id")), {})
                fixed = _fixed(fix)
                listed.update({side: _items(fixed[side]) for side in _SIDES if side in fixed})

    gone = {
        kind: {str(fix.get("id")) for fix in fixes if _is(fix, "drop", kind)}
        for kind in ("channel", "wiring", "model")
    }
    entries: list[dict[Any, Any]] = []
    for wiring, listed in records.items():
        own = [entry for side in listed.values() for entry in side]
        if (
            wiring not in gone["wiring"]
            and wiring.partition("/")[0] not in gone["model"]
            and not {str(entry.get("address")) for entry in own} <= gone["channel"]
        ):
            entries += own
    owned = {entry.get("address") for entry in entries}
    further: dict[str, str] = {}
    for entry in entries:
        for name in entry.get("also") or ():
            if isinstance(name, str) and name not in owned and name not in gone["channel"]:
                further.setdefault(name, str(entry.get("address")))
    return further


def _record_id(model: str, record: dict[Any, Any], nodes: dict[str, Any]) -> str:
    """The id the build gives a record: ``<model>/<device or place>/<quantity>``.

    The node is the record's own, else the one all its channels are on. A record
    without one has its first channel in that place.
    """
    addresses = [str(item.get("address")) for side in _SIDES for item in _items(record.get(side))]
    if record.get("on") is not None:
        node = _node(record["on"])
    else:
        found = {_node(nodes.get(address)) for address in addresses}
        node = found.pop() if len(found) == 1 else None
    return f"{model}/{node or (addresses or ['-'])[0]}/{_quantity(record)}"


def _node(on: Any) -> str | None:
    on = on if isinstance(on, dict) else {}
    named = [str(on[kind]) for kind in ("device", "place") if on.get(kind) is not None]
    return named[0] if len(named) == 1 else None


def _quantity(record: dict[Any, Any]) -> str:
    """The quantity part of a record's id."""
    parts = []
    slices = record.get("slices")
    if record.get("element"):
        parts.append(str(record["element"]))
    elif slices:
        first = slices[0].get("element") if isinstance(slices[0], dict) else slices[0]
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


def _is(fix: dict[Any, Any], op: str, kind: str) -> bool:
    return (fix.get("op"), fix.get("kind")) == (op, kind)


def _fixed(fix: dict[Any, Any]) -> dict[Any, Any]:
    """What a fix states: the ``fields`` of a ``set``, the ``record`` of an ``add``."""
    stated = fix.get({"set": "fields", "add": "record"}.get(str(fix.get("op")), ""))
    return stated if isinstance(stated, dict) else {}


def _items(value: Any) -> list[dict[Any, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


# -- the shape of the files -----------------------------------------------------


def _fits(rel: str, held: Any) -> bool:
    """Whether *held* has the shape of what the file *rel* is to hold."""
    if held is None:
        return True
    if rel == _FIXES:
        return isinstance(held, dict) and _all(held.get("fixes") or None, _is_fix)
    return _all(held, _is_channel if rel.endswith("channels.yaml") else _is_model)


def _is_fix(fix: dict[Any, Any]) -> bool:
    judge = {"channel": _is_channel, "wiring": _is_wiring, "model": _is_model}
    kind, was = fix.get("kind"), fix.get("was")
    return _states(fix, ("op", "kind", "id"), _is_value) and (
        kind not in judge
        or all(
            isinstance(fix.get(part), dict | None) and judge[str(kind)](fix.get(part) or {})
            for part in ("fields", "record")
        )
        and (was is None or isinstance(was, dict) and _states(was, was, _is_mapping))
    )


def _is_model(model: dict[Any, Any]) -> bool:
    return _is_value(model.get("name")) and _all(model.get("wiring"), _is_wiring)


def _is_wiring(record: dict[Any, Any]) -> bool:
    return (
        _is_words(record.get("on"))
        and _is_words(record.get("engine"))
        and _is_value(record.get("element"))
        and isinstance(record.get("slices"), list | None)
        and all(
            _all(record.get(side), lambda e: _is_value(e.get("address")) and _is_list(e.get("also")))
            for side in _SIDES
        )
    )


def _is_channel(channel: dict[Any, Any]) -> bool:
    return (
        _states(channel, ("id", *_ONE_VALUE), _is_value)
        and _states(channel, ("options", "shape", "tags"), _is_list)
        and _is_words(channel.get("on"))
        and _states(channel, ("tolerance", "simulation"), _is_mapping)
    )


def _states(record: dict[Any, Any], keys: Iterable[Any], fits: Callable[[Any], bool]) -> bool:
    return all(fits(record.get(key)) for key in keys)


def _all(value: Any, fits: Callable[[dict[Any, Any]], bool]) -> bool:
    """Whether *value* is a list of records that each fit, or nothing."""
    return value is None or (
        isinstance(value, list) and all(isinstance(item, dict) and fits(item) for item in value)
    )


def _is_value(value: Any) -> bool:
    return not isinstance(value, dict | list)


def _is_list(value: Any) -> bool:
    return value is None or isinstance(value, list) and all(map(_is_value, value))


def _is_words(value: Any) -> bool:
    """Whether *value* is a mapping with one value for each word of a record's id, or nothing."""
    words = ("device", "place", "attribute", "index", "axis", "signal")
    return value is None or isinstance(value, dict) and _states(value, words, _is_value)


def _is_mapping(value: Any) -> bool:
    return isinstance(value, dict | None)
