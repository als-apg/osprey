"""Each wiring record and wiring fix that still names one channel address.

A record stands in a ``wiring`` list of ``simulation/models.yaml`` or
``imported/<layer>/models.yaml``, or of a model a fix in
``provenance/fixes.yaml`` adds. It is old when it states ``address``: a record of
one quantity states its channels under ``inputs`` and ``reads``.

An old fix is named ``<model>/<address>``, a new one ``<model>/<node>/<quantity>``.
A name of two parts is old. An address may hold a ``/`` itself, so a longer name
is old when its rest is an address the facility knows and the whole is not the
name of a record in the new form.

While a file cannot be read or states a value of the wrong shape, the step before
this entry rewrites nothing. Such a file is named first, where anything old is
left or the file itself seems to state wiring.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import yaml

_FIXES = "provenance/fixes.yaml"
_IMPORTED = "imported"
#: The word that stands in a file of each name that wires a channel.
_WIRES = {"models.yaml": "address", "fixes.yaml": "wiring"}
_SIDES = ("inputs", "reads")
_NAME = "`<model>/<device or place>/<quantity>`"
#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a value that is not of the type its tag names.
_UNREADABLE = (OSError, yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)


class _Block(dict[Any, Any]):
    """A mapping of a file, with the line it starts on."""

    line = 0


class _Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):  # type: ignore[misc]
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
    files = _Files(root)
    models = files.layers("simulation", "models.yaml")
    records = files.layers("records", "channels.yaml")
    files.layers("records", "devices.yaml")
    fixes = _blocks(_get(files.load(_FIXES), "fixes"))
    lists = [
        (rel, str(model.get("name")), _blocks(model.get("wiring")))
        for rel, document in models
        for model in _blocks(document)
    ]
    lists += [
        (_FIXES, str(fix.get("id")), _blocks(_get(fix.get("record"), "wiring")))
        for fix in fixes
        if (fix.get("op"), fix.get("kind")) == ("add", "model")
    ]
    wired = [(rel, model, record) for rel, model, records in lists for record in records]
    channels: list[dict[Any, Any]] = [
        channel for _rel, document in records for channel in _blocks(document)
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
    left = [
        f"`{rel}` line {line}: {words}"
        for rel, found in said.items()
        for line, words in sorted(found.values(), key=lambda one: one[0])
    ]
    return [*files.unread(bool(left)), *left]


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


class _Files:
    """The files of a facility the step before this entry reads."""

    def __init__(self, root: Path) -> None:
        self._root = root
        #: What is wrong with each file, or with the link it lies under, and
        #: whether the file seems to wire a channel.
        self._wrong: dict[str, tuple[str, bool]] = {}

    def unread(self, left: bool) -> list[str]:
        """A sentence for each file the step does not read.

        Args:
            left: Whether anything old is left; else only a file that seems to
                wire a channel is named.
        """
        return [words for words, wires in self._wrong.values() if left or wires]

    def layers(self, folder: str, name: str) -> list[tuple[str, Any]]:
        """The file a person keeps, then that of each imported layer: its path and what it holds."""
        rels = [f"{folder}/{name}", *(f"{_IMPORTED}/{at}/{name}" for at in self._imported())]
        return [(rel, self.load(rel)) for rel in rels]

    def _imported(self) -> list[str]:
        """The imported layers, a link that leads nowhere included, an editor's lock file not."""
        found = self._root / _IMPORTED
        try:
            inside = sorted(found.iterdir())
        except OSError:
            if os.path.lexists(found):
                self._wrong[_IMPORTED] = (f"`{_IMPORTED}` cannot be read; repair it", True)
            return []
        return [
            path.name
            for path in inside
            if path.is_dir() or (_leads_nowhere(path) and not path.name.startswith("."))
        ]

    def load(self, rel: str) -> Any:
        """What the file *rel* holds; ``None`` for one that is not there or does not load."""
        name = Path(rel).name
        word = _WIRES.get(name)
        try:
            raw = (self._root / rel).read_bytes()
        except FileNotFoundError:
            parts = Path(rel).parts
            for at in ("/".join(parts[:n]) for n in range(1, len(parts) + 1)):
                if _leads_nowhere(self._root / at):
                    self._note(at, f"`{at}` is a link that leads nowhere; repair it", bool(word))
            return None
        except OSError:
            self._note(rel, f"`{rel}` cannot be read; repair it", bool(word))
            return None
        wires = word is not None and word.encode() in raw.replace(b"\0", b"")
        try:
            data = yaml.load(raw.decode("utf-8"), Loader=_Loader)
        except _UNREADABLE:
            self._note(rel, f"`{rel}` cannot be read; repair it", wires)
            return None
        line = _misfit(name, data)
        if line is not None:
            at = f"`{rel}` line {line}" if line else f"`{rel}`"
            self._note(rel, f"{at}: a value here has the wrong shape; repair it", wires)
        return data

    def _note(self, name: str, words: str, wires: bool) -> None:
        self._wrong[name] = (words, wires or name in self._wrong and self._wrong[name][1])


def _leads_nowhere(path: Path) -> bool:
    return path.is_symlink() and not os.path.exists(path)


def _blocks(value: Any) -> list[_Block]:
    return [item for item in value if isinstance(item, _Block)] if isinstance(value, list) else []


def _get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else None


# -- the shape of a file --------------------------------------------------------
#
# The shapes the step before this entry reads; a value not stated has its shape.


class _Misfit(Exception):
    """A mapping of a list that states a value of the wrong shape, by its line."""


def _misfit(name: str, document: Any) -> int | None:
    """The line of the first value of the wrong shape in the file *name*.

    ``0`` for one of the file itself; ``None`` for a file whose values have their shape.
    """
    try:
        return None if _SHAPES[name](document) else 0
    except _Misfit as misfit:
        return int(misfit.args[0])
    except RecursionError:  # a block that holds itself
        return 0


def _listed(value: Any, fits: Callable[[dict[Any, Any]], bool]) -> bool:
    """Whether *value* is a list of mappings.

    Raises:
        _Misfit: One of the mappings does not fit.
    """
    for item in value if isinstance(value, list) else ():
        if isinstance(item, dict) and not fits(item):
            raise _Misfit(getattr(item, "line", 0))
    return value is None or (isinstance(value, list) and all(isinstance(i, dict) for i in value))


def _states(record: dict[Any, Any], kind: type, *keys: str) -> bool:
    """Whether every one of *keys* the record states is a *kind*."""
    return all(record.get(key) is None or isinstance(record[key], kind) for key in keys)


def _states_texts(record: dict[Any, Any], key: str) -> bool:
    return _states(record, list, key) and all(isinstance(i, str) for i in record.get(key) or [])


def _is_placed(record: dict[Any, Any]) -> bool:
    return _states(record, dict, "on") and _states(record.get("on") or {}, str, "device", "place")


def _is_channel(record: dict[Any, Any]) -> bool:
    return isinstance(record.get("id"), str) and _states(record, str, "role") and _is_placed(record)


def _is_device(record: dict[Any, Any]) -> bool:
    return isinstance(record.get("id"), str)


def _is_model(record: dict[Any, Any]) -> bool:
    return isinstance(record.get("name"), str) and _listed(record.get("wiring"), _is_wiring)


def _is_wiring(record: dict[Any, Any]) -> bool:
    """A wiring record in either form, or some of its fields."""
    slices = record.get("slices")
    if isinstance(slices, list):  # an element is named in a mapping or alone
        slices = [{"element": part} if isinstance(part, str) else part for part in slices]
    return (
        _states(record, str, "address", "element")
        and _states(record, dict, "engine", "calibration")
        and _has_words(record.get("engine"))
        and _states_texts(record, "also")
        and _listed(slices, lambda part: _states(part, str, "element"))
        and all(_listed(record.get(side), _is_entry) for side in _SIDES)
        and _is_placed(record)
    )


def _is_entry(entry: dict[Any, Any]) -> bool:
    """One channel under ``inputs`` or ``reads``."""
    return (
        _states(entry, str, "address")
        and _states(entry, dict, "calibration")
        and _states_texts(entry, "also")
    )


def _has_words(value: Any) -> bool:
    """Whether every key in *value*, at any depth, is a word."""
    if isinstance(value, dict):
        return all(isinstance(key, str) and _has_words(held) for key, held in value.items())
    return not isinstance(value, list) or all(map(_has_words, value))


def _is_fix(fix: dict[Any, Any]) -> bool:
    named = all(isinstance(fix.get(key), str) for key in ("op", "kind", "id"))
    if not (named and _states(fix, dict, "fields", "record", "was")):
        return False
    parts = [fix.get("fields") or {}, fix.get("record") or {}]
    if fix["kind"] == "channel":
        return all(_is_channel({"id": fix["id"], **part}) for part in parts)
    if fix["kind"] == "model":
        return all(_listed(part.get("wiring"), _is_wiring) for part in parts)
    if fix["kind"] != "wiring":
        return True
    was = fix.get("was") or {}
    if not all(isinstance(held, dict) for held in was.values()):
        return False
    parts += [{key: value} for key, held in was.items() for value in held.values()]
    return all(map(_is_wiring, parts))


def _is_fixes(document: Any) -> bool:
    if document is None:
        return True
    return isinstance(document, dict) and _listed(document.get("fixes") or None, _is_fix)


#: Whether what a file holds has its shape, by the name of the file.
_SHAPES: dict[str, Callable[[Any], bool]] = {
    "models.yaml": lambda document: _listed(document, _is_model),
    "channels.yaml": lambda document: _listed(document, _is_channel),
    "devices.yaml": lambda document: _listed(document, _is_device),
    "fixes.yaml": _is_fixes,
}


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
