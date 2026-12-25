"""Each wiring record and wiring fix that still names one channel address.

A record stands in a ``wiring`` list of ``simulation/models.yaml`` or
``imported/<layer>/models.yaml``, or of a model a fix in
``provenance/fixes.yaml`` adds. It is old when it states ``address``: a record of
one quantity states its channels under ``inputs`` and ``reads``.

An old fix is named ``<model>/<address>``, a new one ``<model>/<node>/<quantity>``.
A name of two parts is old. An address may hold a ``/`` itself, so a longer name
is old when its rest is an address the facility knows and the whole is not the
name of a record in the new form.

A file that does not load names nothing; its reader reports it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

_FIXES = "provenance/fixes.yaml"
_SIDES = ("inputs", "reads")
_NAME = "`<model>/<device or place>/<quantity>`"
#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a value that is not of the type its tag names.
_UNREADABLE = (OSError, yaml.YAMLError, ValueError, LookupError, AttributeError)


class _Block(dict[Any, Any]):
    """A mapping of a file, with the line it starts on."""

    line = 0


class _Loader(yaml.SafeLoader):
    """A safe loader that reads only ``true`` and ``false`` as booleans, so ``on`` is a word."""


def _block(loader: _Loader, node: yaml.MappingNode) -> Iterator[_Block]:
    block = _Block()
    block.line = node.start_mark.line + 1
    yield block  # before its values: a block may hold itself
    block.update(loader.construct_mapping(node))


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
    """One sentence per old record and fix, in file order."""
    fixes = _blocks(_get(_load(root / _FIXES), "fixes"))
    lists = [
        (rel, str(model.get("name")), _blocks(model.get("wiring")))
        for rel, document in _layers(root, "simulation", "models.yaml")
        for model in _blocks(document)
    ]
    lists += [
        (_FIXES, str(fix.get("id")), _blocks(_get(fix.get("record"), "wiring")))
        for fix in fixes
        if (fix.get("op"), fix.get("kind")) == ("add", "model")
    ]
    wired = [(rel, model, record) for rel, model, records in lists for record in records]
    channels: list[dict[Any, Any]] = [
        channel
        for _rel, document in _layers(root, "records", "channels.yaml")
        for channel in _blocks(document)
    ]
    channels += [
        {"id": fix.get("id"), "on": _get(fix.get("fields") or fix.get("record"), "on")}
        for fix in fixes
        if fix.get("kind") == "channel"
    ]
    known = {str(channel.get("id")) for channel in channels}
    known |= {str(record["address"]) for _rel, _model, record in wired if "address" in record}
    names = _new_names([(model, record) for _rel, model, record in wired], channels)

    said: dict[str, dict[int, tuple[int, str]]] = {rel: {} for rel, _model, _record in wired}
    said.setdefault(_FIXES, {})
    for rel, model, record in wired:
        if "address" in record:  # an aliased record is met more than once
            says = (
                f"the wiring of `{model}` states a record for the address `{record['address']}`; "
                "list the channel under `inputs` or `reads` of the one record of its quantity"
            )
            said[rel].setdefault(id(record), (record.line, says))
    for fix in fixes:
        if fix.get("kind") == "wiring":
            words = _old_fix(fix, known, names)
            if words is not None:
                said[_FIXES].setdefault(id(fix), (fix.line, words))
    return [
        f"`{rel}` line {line}: {words}"
        for rel, found in said.items()
        for line, words in sorted(found.values(), key=lambda one: one[0])
    ]


def _old_fix(fix: _Block, known: set[str], names: set[str]) -> str | None:
    """What an old wiring fix states, and the change it needs; ``None`` for a new one."""
    name = str(fix.get("id"))
    model, _slash, rest = name.partition("/")
    record = fix.get("record")
    if fix.get("op") == "add":
        if isinstance(record, dict) and ("address" in record or not {*_SIDES, "on"} & {*record}):
            return (
                f"the fix `{name}` adds a wiring record for one address; add the record of its "
                f"quantity, named {_NAME}, with the channel under `inputs` or `reads`"
            )
        return None
    if rest and ("/" not in rest or (rest in known and name not in names)):
        return (
            f"the fix `{name}` names one address of the wiring of `{model}`; "
            f"name the record of its quantity as {_NAME}"
        )
    if isinstance(fix.get("fields"), dict) and {"address", "also"} & {*fix["fields"]}:
        return (
            f"the fix `{name}` sets `address` or `also` on the whole record; "
            "state them on the channel under `inputs` or `reads`"
        )
    return None


# -- the files ------------------------------------------------------------------


def _load(path: Path) -> Any:
    try:
        return yaml.load(path.read_bytes().decode("utf-8"), Loader=_Loader)
    except _UNREADABLE:
        return None


def _layers(root: Path, folder: str, name: str) -> Iterator[tuple[str, Any]]:
    """The file a person keeps, then that of each imported layer: its path and what it holds."""
    for path in (root / folder / name, *sorted(root.glob(f"imported/*/{name}"))):
        yield path.relative_to(root).as_posix(), _load(path)


def _blocks(value: Any) -> list[_Block]:
    return [item for item in value if isinstance(item, _Block)] if isinstance(value, list) else []


def _get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else None


# -- the names of new records ---------------------------------------------------


def _new_names(wired: list[tuple[str, _Block]], channels: list[dict[Any, Any]]) -> set[str]:
    """The name of each new record, on each node its ``on`` or its channels state."""
    nodes: dict[str, set[str]] = {}
    for channel in channels:
        nodes.setdefault(str(channel.get("id")), set()).update(_node(channel.get("on")))
    names = set()
    for model, record in wired:
        listed = [str(item.get("address")) for side in _SIDES for item in _blocks(record.get(side))]
        shared = [node for address in listed for node in nodes.get(address, ())]
        for node in _node(record.get("on")) or shared:
            names.add(f"{model}/{node}/{_quantity(record)}")
    return names


def _node(on: Any) -> list[str]:
    return [str(on[kind]) for kind in ("device", "place") if _get(on, kind) is not None]


def _quantity(record: _Block) -> str:
    """The quantity part of a record's name, as the build writes it."""
    parts = []
    slices = record.get("slices")
    if record.get("element"):
        parts.append(str(record["element"]))
    elif isinstance(slices, list) and slices:
        first = slices[0].get("element") if isinstance(slices[0], dict) else slices[0]
        parts.append(f"{first}+{len(slices) - 1}" if len(slices) > 1 else str(first))
    engine = record.get("engine")
    words = dict(engine) if isinstance(engine, dict) else {}
    attribute, index = words.pop("attribute", ""), words.pop("index", None)
    if attribute or index is not None:
        parts.append(f"{attribute}[{index}]" if index is not None else str(attribute))
    parts += [str(words.pop(word)) for word in ("axis", "signal") if words.get(word) is not None]
    parts += [f"{key}={words[key]}" for key in sorted(words, key=str)]
    return ".".join(parts) or "value"
