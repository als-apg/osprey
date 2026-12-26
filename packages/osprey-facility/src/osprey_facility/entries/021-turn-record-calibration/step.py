"""Delete ``calibration`` from the wiring of turn-by-turn records.

A turn-by-turn record is one of a pyAT model whose ``engine`` block states a
``signal``. A model's engine and a record's ``engine`` block count as the fixes
leave them. The key goes from the record and from the channels under its
``reads``, in every layer, in the fixes that add a record or a model, and in a
``set`` fix together with its ``was``. A fix that then changes nothing goes too.
Where a fix already takes the calibration away, the layers and the fix stay.

The key is deleted in the file's own text, and what another block takes from it
through an anchor is written out there. The new text has to parse to exactly the
document without the keys.

The step stops at a key it cannot delete where it stands, and at a file it cannot
read or a value of the wrong shape that may hide one.
"""

from __future__ import annotations

import copy
import os
import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError, RecursionError)

_MODELS = "simulation/models.yaml"
_FIXES = "provenance/fixes.yaml"
_IMPORTED = "imported"

_CALIBRATION = "calibration"
_SIGNAL = "signal"
_ENGINE = "engine"
_READS = "reads"
_PYAT = "pyat"
#: The keys that say whether a text or a value may hold one to delete.
_TELLING = (_CALIBRATION, _SIGNAL, _ENGINE)

_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
_COMMA = re.compile(r"\s*,")
_SPACES = re.compile(r"[ \t]*")

_Path = tuple[Any, ...]
_Span = tuple[int, int]


def plan(root: Path) -> dict[str, bytes | None]:
    tree = _Tree(root)
    if stops := tree.stops():
        raise ValueError("; ".join(stops))
    changes: dict[str, bytes | None] = {}
    left: list[str] = []
    editable = {doc.path.resolve() for doc in tree.docs if doc.own}
    for doc in tree.docs:
        if not (found := tree.keys_in(doc)):
            continue
        if not doc.own:
            if doc.path.resolve() not in editable:  # else it goes with the file it links to
                left.append(
                    f"`{doc.rel}` states a `{_CALIBRATION}` on {_listed(found)} and is a link or "
                    "a file of another repository; delete the key there by hand"
                )
            continue
        try:
            changes[doc.rel] = tree.without_keys(doc, found).encode("utf-8")
        except _Shared as shared:
            left.append(
                f"`{doc.rel}` states a `{_CALIBRATION}` on {shared} through an anchor or a merge "
                "(`<<`) that another record needs; state each record's keys on its own there and "
                "delete this one"
            )
    if left:
        raise ValueError("; ".join(left))
    return changes


class _Shared(Exception):
    """A key that cannot go where it stands; the message says whose it is."""


class _Key(NamedTuple):
    """A key to delete: where it stands, and whose it is in the words of a sentence."""

    path: _Path
    owner: str


class _Record(NamedTuple):
    """A wiring record some file states."""

    doc: _Doc
    path: _Path
    model: str
    fields: dict[Any, Any]


class _Fix(NamedTuple):
    """A ``set`` fix of a wiring record."""

    path: _Path
    model: str
    id: str
    fields: dict[Any, Any]
    was: dict[Any, Any]

    @property
    def names(self) -> Iterator[str]:
        """Each quantity the id, ``<model>/<node>/<quantity>``, may name; a node may hold a ``/``."""
        parts = self.id.split("/")
        return ("/".join(parts[at:]) for at in range(1, len(parts)))


class _Gap(NamedTuple):
    """What cannot be read: the file, what is wrong, and which telling keys it holds."""

    file: str
    said: str
    #: ``None`` where nothing says what it holds.
    keys: frozenset[str] | None

    def may_hold(self, key: str) -> bool:
        return self.keys is None or key in self.keys


def _listed(keys: list[_Key]) -> str:
    """The first owner, and how many more there are."""
    owners = list(dict.fromkeys(key.owner for key in keys))
    return owners[0] + (f" and {len(owners) - 1} more" if owners[1:] else "")


# --- which keys --------------------------------------------------------------


class _Tree:
    """The wiring of a facility, as the layers and the fixes state it."""

    def __init__(self, root: Path) -> None:
        self.gaps: list[_Gap] = []
        layers = _layers(root)
        if layers is None:
            layers = []
            self.gaps.append(_Gap(_IMPORTED, "cannot be read", None))
        models = [_MODELS, *(f"{_IMPORTED}/{layer}/models.yaml" for layer in layers)]
        self.models = [doc for rel in models if (doc := self._doc(root, rel))]
        self.fixes = self._doc(root, _FIXES)
        self.docs = [*self.models, *([self.fixes] if self.fixes else [])]
        #: The engine of each model that states one.
        self.engines: dict[str, str] = {}
        self.records: list[_Record] = []
        self.sets: list[_Fix] = []
        for doc in self.models:
            self._read_models(doc)
        if self.fixes:
            self._read_fixes(self.fixes)
        #: The records of each model and quantity, and the ``set`` fixes that may name it.
        self.stating: dict[tuple[str, str], list[_Record]] = defaultdict(list)
        self.setting: dict[tuple[str, str], list[_Fix]] = defaultdict(list)
        for record in self.records:
            self.stating[record.model, _quantity(record.fields)].append(record)
        for fix in self.sets:
            for name in fix.names:
                self.setting[fix.model, name].append(fix)

    def _doc(self, root: Path, rel: str) -> _Doc | None:
        try:
            return _Doc(root, rel)
        except FileNotFoundError:
            if any(step.is_symlink() for step in _steps(root / rel, root)):
                self.gaps.append(_Gap(rel, "is a link that leads nowhere", None))
        except OSError:
            self.gaps.append(_Gap(rel, "cannot be read", None))
        except _Broken as broken:
            keys = frozenset(key for key in _TELLING if _spells(broken.text, key))
            self.gaps.append(_Gap(rel, "cannot be read", keys))
        return None

    def _is(self, value: Any, kind: type, doc: _Doc, what: str, within: Any = None) -> bool:
        """Whether *value* is a *kind*; one that is stated and is not leaves a gap."""
        if isinstance(value, kind):
            return True
        if value is not None:
            said = f"states {what} as {_kind(value)}, where {_WANTED[kind]} belongs"
            self.gaps.append(_Gap(doc.rel, said, _telling(value if within is None else within)))
        return False

    def _read_models(self, doc: _Doc) -> None:
        if not self._is(doc.data, list, doc, "the models"):
            return
        for at, model in enumerate(doc.data):
            if not self._is(model, dict, doc, f"model {at + 1}"):
                continue
            name = model.get("name")
            if not self._is(name, str, doc, f"the `name` of model {at + 1}", model):
                continue
            engine = model.get(_ENGINE)
            if self._is(engine, str, doc, f"the `engine` of the model `{name}`", model):
                self.engines.setdefault(name, engine)
            self._read_wiring(doc, name, model.get("wiring"), (at, "wiring"))

    def _read_wiring(self, doc: _Doc, model: str, wiring: Any, path: _Path) -> None:
        if self._is(wiring, list, doc, f"the `wiring` of the model `{model}`"):
            for at, record in enumerate(wiring):
                what = f"wiring record {at + 1} of the model `{model}`"
                if self._is(record, dict, doc, what):
                    self._read_record(doc, model, record, (*path, at))

    def _read_record(self, doc: _Doc, model: str, record: dict[Any, Any], path: _Path) -> None:
        self._check(doc, _owner(model, record), record, record)
        self.records.append(_Record(doc, path, model, record))

    def _check(self, doc: _Doc, owner: str, fields: dict[Any, Any], within: Any) -> None:
        """Leave a gap for each of *fields* whose shape may hide a key."""
        engine: Any = fields.get(_ENGINE)
        if self._is(engine, dict, doc, f"the `engine` of {owner}", within):
            signal = engine.get(_SIGNAL)
            if isinstance(signal, dict | list):
                self._is(signal, str, doc, f"the `signal` of {owner}", within)
        self._check_reads(doc, owner, fields.get(_READS), within)

    def _check_reads(self, doc: _Doc, owner: str, reads: Any, within: Any) -> None:
        if self._is(reads, list, doc, f"the `reads` of {owner}", within):
            for at, item in enumerate(reads):
                self._is(item, dict, doc, f"item {at + 1} under the `reads` of {owner}", within)

    def _read_fixes(self, doc: _Doc) -> None:
        if not self._is(doc.data, dict, doc, "the fixes"):
            return
        fixes = doc.data.get("fixes") or []
        if not self._is(fixes, list, doc, "`fixes`"):
            return
        for at, fix in enumerate(fixes):
            where = f"fix {at + 1}"
            if not self._is(fix, dict, doc, where):
                continue
            kind = fix.get("kind")
            if (
                self._is(kind, str, doc, f"the `kind` of {where}", fix)
                and kind in ("model", "wiring")
                and self._is(fix.get("op"), str, doc, f"the `op` of {where}", fix)
                and self._is(fix.get("id"), str, doc, f"the `id` of {where}", fix)
            ):
                self._read_fix(doc, fix, ("fixes", at))

    def _read_fix(self, doc: _Doc, fix: dict[Any, Any], path: _Path) -> None:
        op, kind, name = fix["op"], fix["kind"], fix["id"]
        owner = f"the fix `{name}`"
        part = {"set": "fields", "add": "record"}.get(op)
        stated: Any = fix.get(part)
        if part is None or not self._is(stated, dict, doc, f"the `{part}` of {owner}", fix):
            return
        path_in = (*path, part)
        if kind == "model":
            engine = stated.get(_ENGINE)
            if self._is(engine, str, doc, f"the `engine` of {owner}", fix):
                self.engines[name] = engine
            if op == "add":
                self._read_wiring(doc, name, stated.get("wiring"), (*path_in, "wiring"))
            return
        model = name.partition("/")[0]
        if op == "add":
            self._read_record(doc, model, stated, path_in)
            return
        self._check(doc, owner, stated, fix)
        was: Any = fix.get("was")
        was = was if self._is(was, dict, doc, f"the `was` of {owner}", fix) else {}
        for field, layers in was.items():
            if self._is(layers, dict, doc, f"`{field}` in the `was` of {owner}", fix):
                for reads in layers.values() if field == _READS else ():
                    self._check_reads(doc, f"the `was` of {owner}", reads, fix)
        self.sets.append(_Fix(path, model, name, stated, was))

    def stops(self) -> list[str]:
        """What keeps the step from knowing which keys to delete."""
        signals = [
            record
            for record in self.records
            if _states_signal(record.fields) and self._may_be_pyat(record.model)
        ]
        pyat = [record for record in signals if _states_key(record.fields)]
        no_engine = [record for record in pyat if record.model not in self.engines]
        #: The fixes that state a key for a record no file read here states.
        alone = [
            fix
            for fix in self.sets
            if _states_key(fix.fields)
            and _ENGINE not in fix.fields
            and self._may_be_pyat(fix.model)
            and not self._targets(fix)
        ]
        said = []
        for gap in self.gaps:
            if gap.file == _FIXES:
                calibration = gap.may_hold(_CALIBRATION)
                hides = bool(pyat or (calibration and (signals or _SIGNAL in (gap.keys or ()))))
            else:
                hides = bool(
                    {_CALIBRATION, _SIGNAL} <= (gap.keys or frozenset())
                    or (no_engine and gap.may_hold(_ENGINE))
                    or (alone and gap.may_hold(_SIGNAL))
                )
            if hides:
                said.append(
                    f"`{gap.file}` {gap.said}, and the wiring of a turn-by-turn record may "
                    "depend on it; repair the file first"
                )
        return list(dict.fromkeys(said))

    def _may_be_pyat(self, model: str) -> bool:
        return self.engines.get(model, _PYAT) == _PYAT

    def _targets(self, fix: _Fix) -> list[_Record]:
        """The records *fix* names; several layers may state one."""
        return [r for name in fix.names for r in self.stating.get((fix.model, name), ())]

    def _sets_of(self, record: _Record) -> list[_Fix]:
        return self.setting.get((record.model, _quantity(record.fields)), [])

    def keys_in(self, doc: _Doc) -> list[_Key]:
        """Each key *doc* states that has to go."""
        found = []
        for record in self.records:
            if record.doc is doc and self._is_turn_record(record):
                gone = {
                    field
                    for fix in self._sets_of(record)
                    for field in (_CALIBRATION, _READS)
                    if field in fix.fields and not _states_key({field: fix.fields[field]})
                }
                owner = _owner(record.model, record.fields)
                found += [
                    _Key((*record.path, *path), owner)
                    for path in _key_paths(record.fields)
                    if path[0] not in gone
                ]
        if doc is self.fixes:
            for fix in self.sets:
                if self._is_turn_fix(fix):
                    found += [_Key((*fix.path, *p), f"the fix `{fix.id}`") for p in _fix_paths(fix)]
        return found

    def _is_turn_record(self, record: _Record) -> bool:
        if self.engines.get(record.model) != _PYAT:
            return False
        blocks = [fix.fields for fix in self._sets_of(record) if _ENGINE in fix.fields]
        return all(map(_states_signal, blocks)) if blocks else _states_signal(record.fields)

    def _is_turn_fix(self, fix: _Fix) -> bool:
        if self.engines.get(fix.model) != _PYAT:
            return False
        if _ENGINE in fix.fields:
            return _states_signal(fix.fields)
        return any(_states_signal(record.fields) for record in self._targets(fix))

    def without_keys(self, doc: _Doc, found: list[_Key]) -> str:
        """The text of *doc* without the keys *found*, and without a fix left with no change."""
        wanted = _without(doc.data, [key.path for key in found])
        paths = [key.path for key in found]
        if doc is self.fixes:
            fixes = wanted["fixes"]
            touched = {path[1] for path in paths if path[2] == "fields"}
            idle = {at for at in touched if _changes_nothing(fixes[at])}
            paths = [path for path in paths if path[1] not in idle]
            paths += [("fixes", at) for at in sorted(idle)]
            for at in touched - idle:
                if fixes[at].get("was") == {}:
                    paths = [path for path in paths if path[:3] != ("fixes", at, "was")]
                    paths.append(("fixes", at, "was"))
            wanted = _without(doc.data, paths)
        text, blamed = _Text(doc.text).without(paths)
        if not _states(text, wanted):
            raise _Shared(next((k.owner for k in found if k.path in blamed), found[0].owner))
        return text


def _owner(model: str, record: dict[Any, Any]) -> str:
    """A wiring record as a sentence names it: by its first channel."""
    for entry in (record, *_items(record.get("inputs")), *_items(record.get(_READS))):
        if isinstance(entry.get("address"), str):
            return f"the record of `{entry['address']}` in the model `{model}`"
    return f"the record `{_quantity(record)}` in the model `{model}`"


def _items(value: Any) -> list[dict[Any, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _states_signal(fields: dict[Any, Any]) -> bool:
    block = fields.get(_ENGINE)
    return isinstance(block, dict) and block.get(_SIGNAL) is not None


def _states_key(fields: dict[Any, Any]) -> bool:
    return any(_key_paths(fields))


def _key_paths(fields: dict[Any, Any]) -> Iterator[_Path]:
    """Where a record or a part of a fix states a calibration."""
    if fields.get(_CALIBRATION) is not None:
        yield (_CALIBRATION,)
    yield from _read_paths(fields.get(_READS))


def _read_paths(reads: Any) -> Iterator[_Path]:
    for at, item in enumerate(reads if isinstance(reads, list) else []):
        if isinstance(item, dict) and item.get(_CALIBRATION) is not None:
            yield (_READS, at, _CALIBRATION)


def _fix_paths(fix: _Fix) -> Iterator[_Path]:
    """The keys of a fix that has to state none, with what its ``was`` says of them."""
    for path in _key_paths(fix.fields):
        yield ("fields", *path)
    if fix.fields.get(_CALIBRATION) is not None and _CALIBRATION in fix.was:
        yield ("was", _CALIBRATION)
    if any(_read_paths(fix.fields.get(_READS))):
        layers = fix.was.get(_READS)
        for layer, reads in layers.items() if isinstance(layers, dict) else ():
            for path in _read_paths(reads):
                yield ("was", _READS, layer, *path[1:])


def _quantity(record: dict[Any, Any]) -> str:
    """The quantity part of a record's id, as the build writes it."""
    parts: list[str] = []
    element, slices, block = record.get("element"), record.get("slices"), record.get(_ENGINE)
    if isinstance(element, str) and element:
        parts.append(element)
    elif isinstance(slices, list) and slices:
        first, more = slices[0], len(slices) - 1
        first = first.get("element") if isinstance(first, dict) else first
        parts.append(f"{first}+{more}" if more else str(first))
    words = dict(block) if isinstance(block, dict) else {}
    attribute, index = words.pop("attribute", None), words.pop("index", None)
    if attribute is not None:
        parts.append(f"{attribute}[{index}]" if index is not None else str(attribute))
    elif index is not None:
        parts.append(f"[{index}]")
    bare = [words.pop(word, None) for word in ("axis", _SIGNAL)]
    parts += [str(value) for value in bare if value is not None]
    parts += [f"{key}={words[key]}" for key in sorted(words, key=str)]
    return ".".join(parts) or "value"


def _changes_nothing(fix: dict[Any, Any]) -> bool:
    """Whether every field a ``set`` fix states is what each layer states already."""
    was = fix.get("was") or {}
    return all(
        isinstance(layers := was.get(field), dict)
        and layers
        and all(_in_order(field, held) == _in_order(field, value) for held in layers.values())
        for field, value in fix["fields"].items()
    )


def _in_order(field: str, value: Any) -> Any:
    """The channels of a record in one order; the build compares them in none."""
    if field == _READS and isinstance(value, list):
        return sorted(
            value, key=lambda item: str(item.get("address") if isinstance(item, dict) else item)
        )
    return value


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


# --- the files ---------------------------------------------------------------


class _Broken(Exception):
    """A file no reader takes, with its text."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text


class _Doc:
    """One file: its text and what it states."""

    def __init__(self, root: Path, rel: str) -> None:
        self.rel = rel
        self.path = root / rel
        #: Whether it is reached through no link and through no other git repository.
        self.own = not any(
            step.is_symlink() or os.path.lexists(step / ".git") for step in _steps(self.path, root)
        )
        data = self.path.read_bytes()
        try:
            self.text = data.decode("utf-8")
            self.data: Any = _load(self.text)
        except _UNREADABLE as error:
            raise _Broken(data.replace(b"\0", b"").decode("utf-8", errors="ignore")) from error
        if _holds_itself(self.data):
            raise _Broken(self.text)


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


def _spells(text: str, key: str) -> bool:
    """Whether *text*, which no reader takes, spells the key *key* outside a comment."""
    text = _COMMENT.sub(r"\1", text)
    return re.search(rf"(?<![\w-]){key}[\"']?\s*:", text) is not None


def _telling(value: Any) -> frozenset[str]:
    """The telling keys anywhere in *value*."""
    found: set[str] = set()
    pending, seen = [value], set()
    while pending:
        held = pending.pop()
        if isinstance(held, dict | list) and id(held) not in seen:
            seen.add(id(held))
            if isinstance(held, dict):
                found.update(key for key in _TELLING if key in held)
            pending.extend(held.values() if isinstance(held, dict) else held)
    return frozenset(found)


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


_WANTED: dict[Any, str] = {dict: "a mapping", list: "a list", str: "a word"}


def _kind(value: Any) -> str:
    return _WANTED.get(type(value), f"`{value}`") if not isinstance(value, str) else f"`{value}`"


# --- the text ----------------------------------------------------------------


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


def _states(text: str, wanted: Any) -> bool:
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
            if id(node) in aliased or not at:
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
