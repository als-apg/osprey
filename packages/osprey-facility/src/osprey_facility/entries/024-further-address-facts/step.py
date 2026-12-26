"""Delete what a further address of a wired channel repeats of its main address.

An item under ``inputs`` or ``reads`` of a wiring record names its main address as
``address`` and the further ones under ``also``. A further address has every record
fact of the main one, so a fact it states with the same value goes: from its records
in every layer, and from a fix together with its ``was``. A fix with no field left
goes too. The facts, the wiring and the values count as the fixes leave them.

The key is deleted in the file's own text, and what another block takes from it
through an anchor is written out there. The new text has to parse to exactly the
document without the keys.

``further-address-facts-by-hand`` lists what stays: a fact with another value, a
behaviour, and a fact in a linked file, in another git repository or in a block an
anchor or a merge shares. While a file the answer depends on cannot be read, all stay.
"""

from __future__ import annotations

import copy
import os
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError, RecursionError)

_CHANNELS = "records/channels.yaml"
_MODELS = "simulation/models.yaml"
_FIXES = "provenance/fixes.yaml"
_IMPORTED = "imported"
_SIDES = ("inputs", "reads")

#: The facts a further address has from its main address and may repeat, by their
#: shape. Its ``simulation`` never repeats: the by-hand entry lists it.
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
_FACTS = (*_ONE_VALUE, "options", "shape", "tolerance", "tags", "attributes", "idle")

_COMMA = re.compile(r"\s*,")
_SPACES = re.compile(r"[ \t]*")

_Path = tuple[Any, ...]
_Span = tuple[int, int]
#: A further address and one of its facts.
_Fact = tuple[str, str]


def plan(root: Path) -> dict[str, bytes | None]:
    tree = _Tree(root)
    if tree.unread:
        return {}
    stated = tree.stated
    facts = {
        (name, key)
        for name, main in _further([doc.data for doc in tree.models], tree.records, tree.fixes).items()
        for key in _FACTS
        if stated.in_force(name, key) and _repeats(stated, name, main, key)
    }
    own = {doc.path.resolve() for doc in tree.docs if doc.own}
    for doc in tree.docs:
        if doc.path.resolve() not in own:  # else it goes with the file it links to
            facts -= {fact for _path, fact in stated.places(doc, facts)}
    # A fact goes from every place or from none: a fix repeats what the layers state.
    while True:
        changes: dict[str, bytes | None] = {}
        for doc in tree.docs:
            if doc.own and (found := stated.places(doc, facts)):
                try:
                    changes[doc.rel] = _without_keys(doc, found).encode("utf-8")
                except _Shared as shared:
                    facts -= shared.facts
                    break
        else:
            return changes


class _Shared(Exception):
    """Facts that cannot go where they stand."""

    def __init__(self, facts: set[_Fact]) -> None:
        super().__init__()
        self.facts = facts


def _repeats(stated: _Stated, name: str, main: str, key: str) -> bool:
    """Whether the further address *name* states of *key* what *main* has."""
    theirs, own = stated.in_force(name, key), stated.in_force(main, key)
    if key == "pair" and all(value == name for value in theirs):
        return True  # the way a setpoint says that it has no readback
    return (
        main in stated.layers
        and all(_same(key, value, held[0]) for held in (theirs, own) for value in held)
        and _same(key, _value(stated, name, key), _value(stated, main, key))
    )


def _without_keys(doc: _Doc, found: list[tuple[_Path, _Fact]]) -> str:
    """The text of *doc* without the facts *found*, and without a fix left with no field."""
    paths = [path for path, _fact in found]
    if doc.rel == _FIXES:
        fixes = _without(doc.data, paths)["fixes"]
        for at in {path[1] for path in paths}:
            gone: _Path = ("fixes", at)
            if fixes[at].get("fields") != {}:
                gone = (*gone, "was")
                if fixes[at].get("was") != {}:
                    continue
            paths = [path for path in paths if path[: len(gone)] != gone] + [gone]
    text, shared = _Text(doc.text).without(paths)
    if shared:
        raise _Shared({fact for path, fact in found if any(path[: len(p)] == p for p in shared)})
    if not _reads_as(text, _without(doc.data, paths)):
        raise _Shared({fact for _path, fact in found})
    return text


# -- what the files state -------------------------------------------------------


class _Stated:
    """What each channel states, in the layers and in the fixes."""

    def __init__(self) -> None:
        self.layers: dict[str, list[tuple[_Doc, _Path, dict[Any, Any]]]] = {}
        self.fixes: dict[str, list[tuple[_Path, dict[Any, Any]]]] = {}

    def in_force(self, address: str, key: str) -> list[Any]:
        """Each value stated for *key*: those of the fix, else those of the layers."""
        fixed = [_fixed(fix) for _path, fix in self.fixes.get(address, ())]
        layers = [record for _doc, _path, record in self.layers.get(address, ())]
        for blocks in (fixed, layers):
            if values := [block[key] for block in blocks if key in block]:
                return values
        return []

    def places(self, doc: _Doc, facts: set[_Fact]) -> list[tuple[_Path, _Fact]]:
        """Where *doc* states one of *facts*, the ``was`` of a fix included."""
        found: list[tuple[_Path, _Fact]] = []
        for name, key in sorted(facts):
            found += [
                ((*path, key), (name, key))
                for held, path, record in self.layers.get(name, ())
                if held is doc and key in record
            ]
            found += [
                ((*path, part, key), (name, key))
                for path, fix in self.fixes.get(name, ())
                for part in ("fields", "record", "was")
                if doc.rel == _FIXES and key in (fix.get(part) or {})
            ]
        return found


class _Tree:
    """The files of a facility that say what a further address repeats."""

    def __init__(self, root: Path) -> None:
        #: Whether a file cannot be read, or does not hold what it is to hold.
        self.unread = False
        layers = _layers(root)
        if layers is None:
            self.unread, layers = True, []
        self.models = self._docs(root, [_MODELS, *(f"{_IMPORTED}/{x}/models.yaml" for x in layers)])
        channels = self._docs(root, [_CHANNELS, *(f"{_IMPORTED}/{x}/channels.yaml" for x in layers)])
        fixed = self._docs(root, [_FIXES])
        self.docs = [*channels, *self.models, *fixed]
        self.stated = _Stated()
        self.records: list[dict[Any, Any]] = []
        self.fixes: list[dict[Any, Any]] = []
        for doc in channels if not self.unread else ():
            for at, record in enumerate(doc.data or ()):
                self.records.append(record)
                self.stated.layers.setdefault(str(record.get("id")), []).append((doc, (at,), record))
        for doc in fixed if not self.unread else ():
            self.fixes = (doc.data or {}).get("fixes") or []
            for at, fix in enumerate(self.fixes):
                if fix.get("kind") == "channel" and fix.get("op") in ("set", "add"):
                    name = str(fix.get("id"))
                    self.stated.fixes.setdefault(name, []).append((("fixes", at), fix))
                    if fix["op"] == "add":
                        self.stated.layers.setdefault(name, [])

    def _docs(self, root: Path, rels: list[str]) -> list[_Doc]:
        docs = []
        for rel in rels:
            try:
                doc = _Doc(root, rel)
            except FileNotFoundError:
                self.unread |= any(step.is_symlink() for step in _steps(root / rel, root))
            except (OSError, *_UNREADABLE):
                self.unread = True
            else:
                docs.append(doc)
                self.unread |= _holds_itself(doc.data) or not _fits(rel, doc.data)
        return docs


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
    models: list[Any], channels: list[dict[Any, Any]], fixes: list[dict[Any, Any]]
) -> dict[str, str]:
    """Each further address of a wired channel, and the main address it stands beside."""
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
            if _is(fix, op, "wiring") and (op == "add" or str(fix.get("id")) in records):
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


# -- the files ------------------------------------------------------------------


class _Doc:
    """One file: its text and what it states."""

    def __init__(self, root: Path, rel: str) -> None:
        self.rel = rel
        self.path = root / rel
        #: Whether it is reached through no link and through no other git repository.
        self.own = not any(
            step.is_symlink() or os.path.lexists(step / ".git") for step in _steps(self.path, root)
        )
        self.text = self.path.read_bytes().decode("utf-8")
        self.data: Any = _load(self.text)


def _steps(path: Path, root: Path) -> list[Path]:
    """Every directory below *root* on the way to *path*, then *path*."""
    parts = path.relative_to(root).parts
    return [root.joinpath(*parts[:depth]) for depth in range(1, len(parts) + 1)]


def _layers(root: Path) -> list[str] | None:
    """The imported layers by name, a link that leads nowhere included, an editor's lock file not.

    ``None`` when ``imported`` is there and is no directory.
    """
    found = root / _IMPORTED
    try:
        inside = sorted(found.iterdir())
    except OSError:
        return None if os.path.lexists(found) else []
    return [
        path.name
        for path in inside
        if path.is_dir()
        or (path.is_symlink() and not path.exists() and not path.name.startswith("."))
    ]


def _holds_itself(value: Any) -> bool:
    """Whether a block of *value* lies in itself, which leaves it without an end."""
    done: set[int] = set()
    above: set[int] = set()
    pending = [(value, False)]
    while pending:
        held, left = pending.pop()
        if not isinstance(held, dict | list):
            continue
        if left:
            above.discard(id(held))
            done.add(id(held))
        elif id(held) in above:
            return True
        elif id(held) not in done:
            above.add(id(held))
            pending.append((held, True))
            pending += [
                (item, False) for item in (held.values() if isinstance(held, dict) else held)
            ]
    return False


def _without(document: Any, paths: list[_Path]) -> Any:
    """A copy of *document* without what stands at *paths*."""
    made: dict[_Path, Any] = {(): copy.copy(document)}

    def at(path: _Path) -> Any:
        """The copy of the block at *path*, made once, so that no other block shares it."""
        if path not in made:
            above = at(path[:-1])
            made[path] = above[path[-1]] = copy.copy(above[path[-1]])
        return made[path]

    # From the last to the first, so that no deletion moves what a later one names.
    for path in sorted(paths, key=str):
        at(path[:-1])
    for path in sorted(paths, key=_reversed_order):
        del at(path[:-1])[path[-1]]
    return made[()]


def _reversed_order(path: _Path) -> tuple[Any, ...]:
    return tuple((0, -step, "") if isinstance(step, int) else (1, 0, str(step)) for step in path)


# -- the text -------------------------------------------------------------------


class _Loader(yaml.SafeLoader):
    """A safe loader that reads only ``true`` and ``false`` as booleans, so ``on`` is a word.

    While it composes a text it notes where each item starts, where each value with
    characters of its own ends, and each anchor and alias.
    """

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self.starts: dict[tuple[int, int], int] = {}
        self.ends: list[int] = []
        #: ``(start, end, name, the node an alias stands for)`` in file order.
        self.noted: list[tuple[int, int, str, yaml.Node | None]] = []

    def compose_node(self, parent: Any, index: Any) -> Any:
        event: Any = self.peek_event()
        begin, end = event.start_mark.index, event.end_mark.index
        alias = isinstance(event, yaml.AliasEvent)
        if not alias and event.anchor is not None:
            self.noted.append((begin, begin, event.anchor, None))
        if isinstance(parent, yaml.SequenceNode):
            self.starts[id(parent), index] = begin
        node: Any = super().compose_node(parent, index)
        if alias:
            self.noted.append((begin, end, event.anchor, node))
        elif isinstance(node, yaml.CollectionNode):
            end = node.end_mark.index if node.flow_style else 0
        if end:
            self.ends.append(end)
        return node


_BOOL = "tag:yaml.org,2002:bool"
_Loader.yaml_implicit_resolvers = {
    first: [(tag, pattern) for tag, pattern in resolvers if tag != _BOOL]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    _BOOL, re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)


class _FastLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):  # type: ignore[misc]
    """The same rules on the faster scanner, where there is one."""


_FastLoader.yaml_implicit_resolvers = _Loader.yaml_implicit_resolvers


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:  # noqa: ARG002
        return True


def _load(text: str) -> Any:
    return yaml.load(text, Loader=_FastLoader)


def _reads_as(text: str, wanted: Any) -> bool:
    try:
        return bool(_load(text) == wanted)
    except _UNREADABLE:
        return False


class _Text:
    """The text of one file, from which keys and items are cut."""

    def __init__(self, text: str) -> None:
        self.text = text
        # A tab between two values is refused by the Python scanner alone.
        self.loader = _Loader(text.replace("\t", " "))
        self.root = self.loader.get_single_node()
        self.ends = sorted(self.loader.ends)

    def without(self, paths: list[_Path]) -> tuple[str, set[_Path]]:
        """The text without what stands at *paths*, and the paths another block shares."""
        shared: set[_Path] = set()
        cuts: dict[int, tuple[yaml.Node, yaml.Node | None, set[int]]] = {}
        aliased = {id(node) for *_mark, node in self.loader.noted if node is not None}
        for path in paths:
            node: Any = self.root
            key: yaml.Node | None = None
            for step in path[:-1]:
                if id(node) in aliased:
                    shared.add(path)
                key, node = self._below(node, step)
            at = self._places(node, path[-1])
            if id(node) in aliased or not at or self._merges(node, path[-1]):
                shared.add(path)
            if at:
                cuts.setdefault(id(node), (node, key, set()))[2].update(at)
        edits: list[tuple[int, int, str]] = []
        for node, key, gone in cuts.values():
            edits += self._edits(node, key, gone)
        return self._edited(edits), shared

    def _below(self, node: Any, step: Any) -> tuple[yaml.Node | None, Any]:
        """The key and the value one *step* below *node*, as its own text states them."""
        if isinstance(node, yaml.SequenceNode):
            return None, node.value[step]
        at = self._places(node, step)
        return node.value[at[-1]] if at else (None, None)

    def _places(self, node: Any, step: Any) -> list[int]:
        if isinstance(step, int):
            return [step] if isinstance(node, yaml.SequenceNode) else []
        pairs = node.value if isinstance(node, yaml.MappingNode) else []
        return [at for at, (key, _value) in enumerate(pairs) if key.value == str(step)]

    def _merges(self, node: Any, step: Any) -> bool:
        """Whether *node* takes *step* from another block through a merge."""
        pairs = node.value if isinstance(node, yaml.MappingNode) else []
        return any(
            self._places(block, step) or self._merges(block, step)
            for key, value in pairs
            if key.tag == "tag:yaml.org,2002:merge"
            for block in (value.value if isinstance(value, yaml.SequenceNode) else [value])
        )

    def _edits(
        self, node: Any, key: yaml.Node | None, gone: set[int]
    ) -> Iterator[tuple[int, int, str]]:
        """The edits that take the items *gone* out of *node*, the value of *key*."""
        spans = self._spans(node)
        if node.flow_style:
            for start, end in self._flow_cuts(node, spans, gone):
                yield start, end, ""
            return
        for at in gone:
            after = spans[at + 1][0] if at + 1 < len(spans) else None
            yield (*self._line_cut(spans[at], after), "")
        if len(gone) == len(spans) and key is not None:
            colon = self.text.index(":", key.end_mark.index) + 1
            yield colon, colon, " []" if isinstance(node, yaml.SequenceNode) else " {}"

    def _spans(self, node: Any) -> list[_Span]:
        """Where each item of *node* starts and where its last character stands."""
        if isinstance(node, yaml.MappingNode):
            starts = [key.start_mark.index for key, _value in node.value]
        else:
            starts = [self.loader.starts[id(node), at] for at in range(len(node.value))]
            if not node.flow_style:
                starts = [self.text.rfind("-", 0, start) for start in starts]
        limits = [*starts[1:], node.end_mark.index - (1 if node.flow_style else 0)]
        return [
            (start, self.ends[bisect_right(self.ends, limit) - 1])
            for start, limit in zip(starts, limits, strict=True)
        ]

    def _flow_cuts(self, node: Any, spans: list[_Span], gone: set[int]) -> Iterator[_Span]:
        """The cuts in a flow block, each item with one comma."""
        text = self.text
        if len(gone) == len(spans):
            bracket = "{" if isinstance(node, yaml.MappingNode) else "["
            yield text.index(bracket, node.start_mark.index) + 1, node.end_mark.index - 1
            return
        kept = max(set(range(len(spans))) - gone)
        for at in gone:
            start, end = spans[at]
            comma = _COMMA.match(text, end)
            stop = comma.end() if comma else end
            rest = text[stop : self._next_line(stop)].strip()
            if at > kept and "\n" not in text[spans[at - 1][1] : start]:
                yield spans[at - 1][1], end
            elif not text[self._line_start(start) : start].strip() and rest[:1] in ("", "#"):
                yield self._line_cut((start, stop), spans[at + 1][0] if at < kept else None)
            elif rest:
                yield start, _SPACES.match(text, stop).end()  # type: ignore[union-attr]
            else:
                yield len(text[:start].rstrip(" ")), stop
        last = _COMMA.match(text, spans[kept][1])
        if kept + 1 < len(spans) and last and not _COMMA.match(text, spans[-1][1]):
            yield last.span()

    def _line_cut(self, span: _Span, after: int | None) -> _Span:
        """The whole lines of one item, with the comments that are its own."""
        text = self.text
        start = self._line_start(span[0])
        if text[start : span[0]].strip():  # the first key behind a dash
            return span[0], span[1] if after is None or "#" in text[span[1] : after] else after
        column = span[0] - start
        end = self._line_after(span[1])
        while end < len(text) and self._comment_column(end) > column:
            end = self._next_line(end)
        # A comment over two items may speak of the one that stays.
        if after is None or self._line_start(after) != end:
            while start > 0:
                above = self._line_start(start - 1)
                if self._comment_column(above) != column:
                    break
                start = above
        return start, end

    def _comment_column(self, line: int) -> int:
        """The column of the comment that fills the line at *line*, ``-1`` for any other line."""
        content = self.text[line : self._next_line(line)]
        stripped = content.lstrip(" ")
        return len(content) - len(stripped) if stripped.startswith("#") else -1

    def _line_start(self, index: int) -> int:
        return self.text.rfind("\n", 0, index) + 1

    def _next_line(self, index: int) -> int:
        newline = self.text.find("\n", index)
        return len(self.text) if newline < 0 else newline + 1

    def _line_after(self, end: int) -> int:
        """The line after a value ending at *end*; a block scalar already ends at that line."""
        start = self._line_start(end)
        return start if not self.text[start:end].strip() else self._next_line(end)

    def _edited(self, edits: list[tuple[int, int, str]]) -> str:
        """The text with *edits* made, and the first use of an anchor that is gone in its place."""
        cuts: list[_Span] = []
        for start, end in sorted((start, end) for start, end, _new in edits if start < end):
            if cuts and start <= cuts[-1][1]:
                start, end = cuts[-1][0], max(end, cuts.pop()[1])
            cuts.append((start, end))

        def is_cut(index: int) -> bool:
            at = bisect_right(cuts, (index, len(self.text))) - 1
            return at >= 0 and index < cuts[at][1]

        gone: set[str] = set()
        for start, end, name, node in sorted(self.loader.noted, key=lambda mark: mark[0]):
            if node is None:
                (gone.add if is_cut(start) else gone.discard)(name)
            elif name in gone and not is_cut(start):
                gone.discard(name)
                edits.append((start, end, f"&{name} {self._written(node)}"))
        out: list[str] = []
        at = 0
        for start, end, new in sorted(edits):
            out += [self.text[at:start], new]
            at = max(at, end)
        return "".join([*out, self.text[at:]])

    def _written(self, node: yaml.Node) -> str:
        value = self.loader.construct_object(node, deep=True)
        text = yaml.dump(
            value,
            Dumper=_Dumper,
            default_flow_style=True,
            sort_keys=False,
            allow_unicode=True,
            width=float("inf"),
        )
        return text.strip().removesuffix("...").strip()
