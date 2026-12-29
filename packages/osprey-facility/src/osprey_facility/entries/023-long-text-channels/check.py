"""Each text that does not fit the channel it is for.

A ``string`` channel holds 39 bytes of UTF-8, or one less than the length it
states as ``shape``. Its texts stand as the ``start`` of its behaviour, in
``simulation/behaviours.yaml``, on a channel record or in a fix, as an override
of a scenario, and as the ``to`` of a scenario's step event. Behaviours, types
and shapes are judged as the layers and the fixes leave them.

A file that cannot be read as what it is to hold is named when it seems to state
such a text. One that may state the type or the ``shape`` of a channel is also
named while a text too long for a channel without ``shape`` waits on it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import yaml

_BEHAVIOURS = "simulation/behaviours.yaml"
_CHANNELS = "records/channels.yaml"
_FIXES = "provenance/fixes.yaml"
_SCENARIOS = "simulation/scenarios"
_IMPORTED = "imported"
#: The bytes a text channel without ``shape`` holds.
_SHORT = 39
#: The keys a text for a channel stands under.
_TEXT_KEYS = {"start", "to", "overrides"}
#: What a record states as one value, as a mapping, and as a list of records.
_ONE_VALUE = ("channel", "id", "kind", "op", "value_type")
_NESTED = ("fields", "record", "simulation")
_LISTED = ("archiver", "events", "fixes")
#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a value that is not of the type its tag names.
_UNREADABLE = (OSError, yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError, RecursionError)
#: What a file holds that is there and is not what it is to hold.
_UNREAD = object()


class _Block(dict[Any, Any]):
    """A mapping of a file, with the line each of its keys is on."""

    lines: dict[str, int]


class _Text(NamedTuple):
    """One text for a channel, and where it stands."""

    rel: str
    line: int
    what: str
    address: str
    value: str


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
    """One sentence per text that does not fit its channel, in file order."""
    channels = [_CHANNELS, *(f"{layer}/channels.yaml" for layer in _imported(root))]
    scenarios = sorted(f"{_SCENARIOS}/{path.name}" for path in (root / _SCENARIOS).glob("*.yaml"))
    files = [_BEHAVIOURS, *channels, _FIXES, *scenarios]
    held = {rel: _load(root, rel) for rel in files}
    records = [(rel, record) for rel in channels for record in _blocks(held[rel])]
    fixes = [fix for fix in _blocks(_get(held[_FIXES], "fixes")) if fix.get("kind") == "channel"]
    stated = _stated([record for _rel, record in records], fixes)
    dropped = {str(fix.get("id")) for fix in fixes if fix.get("op") == "drop"}

    texts = list(_starts(held[_BEHAVIOURS], records, fixes))
    for rel in scenarios:
        texts += _scenario_texts(rel, held[rel])
    waits = False
    said: set[tuple[int, int, str]] = set()  # an aliased block is met more than once
    for rel, line, what, address, value in texts:
        facts = stated.get(address, {})
        value_type = facts.get("value_type")
        size, limit = _bytes(value), _limit(facts.get("shape"))
        if address in dropped or value_type not in (None, "string") or size <= limit:
            continue
        waits = True
        if value_type == "string":
            sentence = (
                f"`{rel}` line {line}: the {what} of `{address}` is {size} bytes long, and the "
                f"channel holds {limit}; give the channel a `shape` that holds it, or shorten "
                "the text"
            )
            said.add((files.index(rel), line, sentence))
    return [sentence for _file, _line, sentence in sorted(said)] + [
        f"`{rel}` cannot be read, and which texts fit their channel depends on it; repair it first"
        for rel in files
        if held[rel] is _UNREAD
        and ((waits and rel in (*channels, _FIXES)) or _seems_to_state(root / rel))
    ]


# -- the texts and their channels -----------------------------------------------


def _bytes(text: str) -> int:
    return len(text.encode("utf-8", errors="surrogatepass"))


def _limit(shape: Any) -> int:
    """The bytes of text a channel of this ``shape`` holds; the last element ends the text."""
    return shape[0] - 1 if isinstance(shape, list) and len(shape) == 1 else _SHORT


def _stated(records: list[_Block], fixes: list[_Block]) -> dict[str, dict[str, Any]]:
    """The ``value_type`` and the ``shape`` of each channel that states one."""
    stated: dict[str, dict[str, Any]] = {}
    for key in ("value_type", "shape"):
        for record in records:
            if record.get(key) is not None:
                stated.setdefault(str(record.get("id")), {}).setdefault(key, record[key])
        for fix in fixes:
            if key in _fixed(fix):
                stated.setdefault(str(fix.get("id")), {})[key] = _fixed(fix)[key]
    return stated


def _starts(
    behaviours: Any, records: list[tuple[str, _Block]], fixes: list[_Block]
) -> Iterator[_Text]:
    """Each text a behaviour in force starts at."""
    # A `set` replaces what every layer states of the behaviour.
    replaced = {
        str(fix.get("id"))
        for fix in fixes
        if fix.get("op") == "set" and "simulation" in _fixed(fix)
    }
    found = [
        (_BEHAVIOURS, address, behaviour)
        for address, behaviour in (behaviours.items() if isinstance(behaviours, dict) else ())
    ]
    found += [(rel, record.get("id"), record.get("simulation")) for rel, record in records]
    found = [item for item in found if str(item[1]) not in replaced]
    found += [(_FIXES, fix.get("id"), _fixed(fix).get("simulation")) for fix in fixes]
    for rel, address, behaviour in found:
        if isinstance(behaviour, _Block) and isinstance(behaviour.get("start"), str):
            line = behaviour.lines["start"]
            yield _Text(rel, line, "`start`", str(address), behaviour["start"])


def _scenario_texts(rel: str, scenario: Any) -> Iterator[_Text]:
    """Each text a scenario states for a channel."""
    overrides = _get(scenario, "overrides")
    if isinstance(overrides, _Block):
        for address, value in overrides.items():
            if isinstance(address, str) and isinstance(value, str):
                yield _Text(rel, overrides.lines[address], "override", address, value)
    for entry in _blocks(_get(scenario, "archiver")):
        for event in _blocks(entry.get("events")):
            if event.get("shape") == "step" and isinstance(event.get("to"), str):
                address = str(entry.get("channel"))
                yield _Text(rel, event.lines["to"], "event's `to`", address, event["to"])


def _fixed(fix: _Block) -> dict[Any, Any]:
    """What a fix states: the ``fields`` of a ``set``, the ``record`` of an ``add``."""
    stated = fix.get({"set": "fields", "add": "record"}.get(str(fix.get("op")), ""))
    return stated if isinstance(stated, dict) else {}


# -- the files ------------------------------------------------------------------


def _load(root: Path, rel: str) -> Any:
    """What the file *rel* holds; :data:`_UNREAD` when it is not what it is to hold."""
    try:
        held = yaml.load((root / rel).read_bytes().decode("utf-8"), Loader=_Loader)
        if held is None or rel == _FIXES and isinstance(held, dict) and not held.get("fixes"):
            return None
        if rel == _BEHAVIOURS:
            fits = isinstance(held, dict) and _are_records(
                [b for b in held.values() if b is not None]
            )
        elif rel == _FIXES or rel.startswith(_SCENARIOS):
            fits = _is_record(held)
        else:
            fits = _are_records(held)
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
    """Whether the file at *path*, which cannot be read, seems to state a long text for a channel."""
    try:
        text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
    except OSError:
        return False
    # Each entry of the outermost block by itself: a broken one hides no other.
    return any(
        _bytes(value) > _SHORT and not _TEXT_KEYS.isdisjoint(keys)
        for part in re.split(r"\n(?=\S)", text)
        for keys, value in _scalars(part)
    )


def _scalars(text: str) -> Iterator[tuple[list[str | None], str]]:
    """Each value of the YAML *text* up to its first error, with the keys above it."""
    keys: list[str | None] = []  # of each open collection, the key whose value comes next
    in_mapping: list[bool] = []
    try:
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            if isinstance(event, yaml.CollectionStartEvent):
                keys.append(None)
                in_mapping.append(isinstance(event, yaml.MappingStartEvent))
                continue
            if isinstance(event, yaml.CollectionEndEvent):
                keys.pop()
                in_mapping.pop()
            elif isinstance(event, yaml.NodeEvent):
                value = event.value if isinstance(event, yaml.ScalarEvent) else ""
                if keys and in_mapping[-1] and keys[-1] is None:
                    keys[-1] = value
                    continue
                yield keys, value
            if keys:
                keys[-1] = None
    except (yaml.YAMLError, ValueError, OverflowError, RecursionError):
        return


def _are_records(value: Any) -> bool:
    return value is None or (isinstance(value, list) and all(map(_is_record, value)))


def _is_record(value: Any) -> bool:
    """Whether *value* is a mapping whose names, texts and nested records have their shape."""
    if not isinstance(value, dict):
        return False
    if value.get("op") is not None and value.get("kind") not in ("channel", None):
        value = {key: value[key] for key in _ONE_VALUE if key in value}  # what it fixes is no text
    overrides = value.get("overrides")
    return (
        not any(isinstance(value.get(key), dict | list) for key in _ONE_VALUE)
        and all(_is_value(value.get(key)) for key in ("start", "to"))
        and isinstance(overrides, dict | None)
        and all(map(_is_value, (overrides or {}).values()))
        and _is_shape(value.get("shape"))
        and all(_is_record(value[key]) for key in _NESTED if value.get(key) is not None)
        and all(_are_records(value.get(key)) for key in _LISTED)
    )


def _is_value(value: Any) -> bool:
    """Whether *value* is one value, or the numbers of an array."""
    if isinstance(value, list):
        return all(_is_value(item) and not isinstance(item, str) for item in value)
    return not isinstance(value, dict)


def _is_shape(value: Any) -> bool:
    """Whether *value* is the length or lengths of a channel, or the word for an event's shape."""
    if isinstance(value, list):
        return all(isinstance(size, int) for size in value)
    return isinstance(value, str | None)


def _blocks(value: Any) -> list[_Block]:
    return [item for item in value if isinstance(item, _Block)] if isinstance(value, list) else []


def _get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else None
