"""State a model's wiring as one record per quantity, no longer one per address.

An old record holds one channel: its ``address``, the ``element`` or ``slices``
and the ``engine`` block it sets or reads, its ``calibration`` and its further
addresses under ``also``. A fix names it ``<model>/<address>``. A new record is
one quantity of a node (a device or place): the setpoint under ``inputs``, the
channels that read it back under ``reads``. A fix names it
``<model>/<node>/<quantity>``.

The step decides per quantity (:class:`_Quantity`): the channels of one model
that are on one node and name the same elements and engine block, over the
authored file and every imported layer, with the wiring fixes that name them.
They move together or stay together:

* each file keeps the channels it states, in a record in the place of the
  first; a value every channel shares is stated once;
* what one file states for the address alone, a ``calibration`` or an ``also``
  of a channel another file wires, joins the authored record, or becomes a fix
  of an imported one;
* the fixes of the channels become one fix, which sets what differs from the
  layers' new records;
* a wired channel on no node is put on a new device ``<model>/<address>``.

A quantity stays in the old form when the files do not decide it or the build
would refuse the joined record: two setpoints for one quantity in any files,
channels whose slices differ, two files that contradict each other, a fix that
is stale or changes what the record is, a record some file states in the new
form already. ``_Left`` marks each such place. What this leaves is for a person.
Nothing is rewritten while one of the files cannot be read or states a value of
the wrong shape: any quantity may depend on what it means to say.

Only the lines of the records and fixes that change are written. A key that
keeps its value keeps its text; a comment whose line is gone stands above the
new record. An alias whose anchor is gone is written out. Before the plan is
returned every new text is read back: it states what was worked out, holds
every comment, and wires every channel as the old text did (:func:`_wired`). A
quantity that fails this stays. A file that is a symbolic link, lies under one
or lies in another git repository is read and never written.
"""

from __future__ import annotations

import copy
import json
import os
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_MODELS = "simulation/models.yaml"
_CHANNELS = "records/channels.yaml"
_DEVICES = "records/devices.yaml"
_FIXES = "provenance/fixes.yaml"
_IMPORTED = "imported"
_AUTHORED = "authored"

_INPUTS, _READS = "inputs", "reads"
_SIDES = (_INPUTS, _READS)
_OLD_KEYS = frozenset({"address", "also", "calibration", "element", "engine", "slices"})
#: What a ``set`` fix may change of a channel without changing which quantity it is of.
_SETTABLE = frozenset({"also", "calibration", "slices"})
#: The words of an engine block that name a plane or a signal; a record id writes them bare.
_BARE_WORDS = ("axis", "signal")

_PLACED = "No layer places the channel; the build places every wired channel."
_FOLDED = "Stated for the address alone in {file}; the record is another layer's."
_DROPPED = "The channel {address} is dropped."


class _Conflict:
    """The value of a field two layers state differently."""


_CONFLICT = _Conflict()


class _Left(Exception):
    """A form the step does not decide or rewrite; the quantities it is about stay."""


class _Unreadable(Exception):
    """A file of the tree cannot be read or has the wrong shape; the whole tree is left."""


def plan(root: Path) -> dict[str, bytes | None]:
    try:
        return dict(_Step(_Tree(root)).run())
    except (_Unreadable, RecursionError):  # the last: a block that holds itself
        return {}


# -- reading --------------------------------------------------------------------


class _Loader(yaml.SafeLoader):
    """A safe loader that reads only ``true`` and ``false`` as booleans, so ``on`` is a word.

    While it composes a text it notes each anchor and alias and where it stands.
    """

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self.anchored: list[tuple[int, str]] = []
        self.aliased: list[tuple[int, int, str, yaml.Node]] = []

    def compose_node(self, parent: Any, index: Any) -> Any:
        event: Any = self.peek_event()
        alias = self.check_event(yaml.AliasEvent)
        node: Any = super().compose_node(parent, index)
        begin, end = event.start_mark.index, event.end_mark.index
        if alias:
            self.aliased.append((begin, end, event.anchor, node))
        elif event.anchor is not None:
            self.anchored.append((begin, event.anchor))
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


def _load(text: str) -> Any:
    return yaml.load(text, Loader=_FastLoader)


def _scannable(text: str) -> str:
    """*text* without tabs: between two values the Python scanner alone refuses them."""
    return text.replace("\t", " ")


def _node(text: str) -> yaml.Node | None:
    return yaml.compose(_scannable(text), Loader=yaml.SafeLoader)


# -- the shape of a file ----------------------------------------------------------
#
# Each says whether a value has the shape this step reads it by; one not stated has.


def _listed(value: Any, fits: Callable[[dict[Any, Any]], bool]) -> bool:
    """Whether *value* is a list of mappings that each fit."""
    if value is None:
        return True
    return isinstance(value, list) and all(isinstance(item, dict) and fits(item) for item in value)


def _states(record: dict[Any, Any], kind: type, *keys: str) -> bool:
    """Whether every one of *keys* the record states is a *kind*."""
    return all(record.get(key) is None or isinstance(record[key], kind) for key in keys)


def _states_any(record: dict[Any, Any], kind: Any, *keys: str) -> bool:
    """Whether one of *keys* the record states is a *kind*."""
    return any(isinstance(record.get(key), kind) for key in keys)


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
        and _states(record, dict, "engine")
        and _has_words(record.get("engine"))
        and not _states_any(record.get("engine") or {}, dict | list, "attribute", "index", *_BARE_WORDS)
        and _is_calibration(record.get("calibration"))
        and _states_texts(record, "also")
        and _listed(slices, lambda part: _states(part, str, "element"))
        and all(_listed(record.get(side), _is_entry) for side in _SIDES)
        and _is_placed(record)
    )


def _is_entry(entry: dict[Any, Any]) -> bool:
    """One channel under ``inputs`` or ``reads``."""
    return (
        _states(entry, str, "address")
        and _is_calibration(entry.get("calibration"))
        and _states_texts(entry, "also")
    )


def _is_calibration(value: Any) -> bool:
    if value is None:
        return True
    if not isinstance(value, dict) or not _states(value, dict, "curve", "inverse"):
        return False
    curves = [value.get(key) or {} for key in ("curve", "inverse")]
    return all(
        _states(curve, dict, "linear", "table")
        and not _states_any(curve.get("linear") or {}, dict | list, "gain", "offset")
        and _states(curve.get("table") or {}, list, "grid", "values")
        for curve in curves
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


# -- the text of a file -----------------------------------------------------------


#: Text of the file from one index to another, or text written new.
_Piece = tuple[int, int] | str


class _Doc:
    """One file: what it states, its text and the edits laid on it."""

    def __init__(self, root: Path, rel: str) -> None:
        self.path = root / rel
        self.rel = rel
        self.writable = _own(self.path, root)
        try:
            raw = self.path.read_bytes().decode("utf-8")
        except FileNotFoundError as error:
            # A link that leads nowhere is a file nobody can read, not a missing one.
            if any(map(_leads_nowhere, _steps(self.path, root))):
                raise _Unreadable(rel) from error
            raw = ""
        except (OSError, ValueError) as error:
            raise _Unreadable(rel) from error
        try:
            self.data: Any = _load(raw)
        except _UNREADABLE as error:
            raise _Unreadable(rel) from error
        if not _SHAPES[self.path.name](self.data):
            raise _Unreadable(rel)
        self.raw = raw
        self.newline = "\r\n" if "\r\n" in raw else "\n"
        self.ended = not raw or raw.endswith("\n")
        self.text = raw if self.ended else raw + self.newline
        self.starts = [0, *(match.end() for match in re.finditer("\n", self.text))]
        self.clear()

    def clear(self) -> None:
        self.edits: list[tuple[int, int, list[_Piece]]] = []
        #: What the file is to state once the edits are made.
        self.expected = copy.deepcopy(self.data)

    @cached_property
    def _composed(self) -> tuple[yaml.Node | None, _Loader]:
        loader = _Loader(_scannable(self.text))
        return loader.get_single_node(), loader

    @property
    def root(self) -> yaml.Node | None:
        return self._composed[0]

    @cached_property
    def comments(self) -> list[tuple[int, str]]:
        return _comments(self.text, self.root)

    def line(self, index: int) -> int:
        return bisect_right(self.starts, index) - 1

    def start(self, line: int) -> int:
        return self.starts[min(line, len(self.starts) - 1)]

    def line_text(self, line: int) -> str:
        return self.text[self.start(line) : self.start(line + 1)]

    def blank(self, line: int) -> bool:
        stripped = self.line_text(line).strip()
        return not stripped or stripped.startswith("#")

    def pair(self, path: tuple[Any, ...]) -> tuple[yaml.Node, yaml.Node]:
        """The key and value nodes *path* ends at; its last step is a key."""
        node = self.root
        key: yaml.Node | None = None
        for step in path:
            if isinstance(step, int):
                if not isinstance(node, yaml.SequenceNode) or step >= len(node.value):
                    raise _Left
                node = node.value[step]
                continue
            found = [p for p in _pairs(node) if p[0].value == step]
            if len(found) != 1:
                raise _Left
            key, node = found[0]
        if key is None or node is None or node.start_mark.index < key.end_mark.index:
            raise _Left  # an alias: the text stands elsewhere
        return key, node

    def items(self, node: yaml.Node | None) -> tuple[int, list[tuple[int, int]]]:
        """The dash column of a block list, and the first and last line of each item."""
        if not isinstance(node, yaml.SequenceNode) or node.flow_style or not node.value:
            raise _Left
        column = -1
        firsts: list[int] = []
        for item in node.value:
            index = item.start_mark.index
            line = self.line(index)
            before = self.text[self.start(line) : index]
            dash = len(before) - len(before.lstrip(" "))
            if before.strip(" ") != "-" or column not in (-1, dash):
                raise _Left
            if firsts and line <= firsts[-1] or index < node.start_mark.index:
                raise _Left
            column = dash
            firsts.append(line)
        end = self.line(node.end_mark.index)
        if self.text[self.start(end) : node.end_mark.index].strip():
            end += 1
        spans = []
        for first, after in zip(firsts, [*firsts[1:], end], strict=True):
            last = max(after, first + 1) - 1
            while last > first and self.blank(last):
                last -= 1
            spans.append((first, last))
        return column, spans

    def comments_in(self, first: int, last: int) -> list[tuple[int, str]]:
        """The comments of lines *first* to *last*."""
        begin, end = self.start(first), self.start(last + 1)
        return [(at, body) for at, body in self.comments if begin <= at < end]

    def edit(self, begin: int, end: int, pieces: list[_Piece]) -> None:
        self.edits.append((begin, end, pieces))

    def new_text(self) -> str:
        """The text with every edit made, an alias whose anchor is gone written out."""
        pieces: list[_Piece] = []
        at = 0
        for begin, end, new in sorted(self.edits, key=lambda edit: edit[:2]):
            if begin < at:
                raise _Left
            pieces += [(at, begin), *new]
            at = end
        pieces.append((at, len(self.text)))
        loader = self._composed[1]
        out: list[str] = []
        stated: set[str] = set()
        for piece in pieces:
            if isinstance(piece, str):
                out.append(piece)
                continue
            begin, end = piece
            marks: list[tuple[int, int, str, yaml.Node | None]] = [
                (index, index, name, None) for index, name in loader.anchored
            ]
            marks += loader.aliased
            for start, stop, name, node in sorted(
                (mark for mark in marks if begin <= mark[0] < end), key=lambda mark: mark[0]
            ):
                if node is None:
                    stated.add(name)
                elif name not in stated:
                    value = loader.construct_object(node, deep=True)
                    out += [self.text[begin:start], _in_flow(value)]
                    begin = stop
            out.append(self.text[begin:end])
        text = "".join(out)
        return text if self.ended else text.removesuffix(self.newline)

    def checked(self) -> str:
        """The new text, once it states what is expected and holds every comment."""
        text = self.new_text()
        try:
            stated = _load(text)
            comments = Counter(body for _at, body in _comments(text, _node(text)))
        except _UNREADABLE as error:
            raise _Left from error
        if stated != self.expected or comments != Counter(body for _at, body in self.comments):
            raise _Left
        return text


def _own(path: Path, root: Path) -> bool:
    """Whether *path* is reached through no link and through no other git repository."""
    steps = _steps(path, root)
    return not any(step.is_symlink() or os.path.lexists(step / ".git") for step in steps)


def _steps(path: Path, root: Path) -> list[Path]:
    """Every directory below *root* on the way to *path*, then *path*."""
    parts = path.relative_to(root).parts
    return [root.joinpath(*parts[:depth]) for depth in range(1, len(parts) + 1)]


def _leads_nowhere(path: Path) -> bool:
    return path.is_symlink() and not os.path.exists(path)


def _layers(root: Path) -> list[str]:
    """The imported layers by name, a link that leads nowhere included, an editor's lock file not.

    Raises:
        _Unreadable: ``imported`` is there and is no directory.
    """
    found = root / _IMPORTED
    try:
        inside = sorted(found.iterdir())
    except OSError as error:
        if os.path.lexists(found):
            raise _Unreadable(_IMPORTED) from error
        return []
    return [
        path.name
        for path in inside
        if path.is_dir() or (_leads_nowhere(path) and not path.name.startswith("."))
    ]


def _pairs(node: yaml.Node | None) -> list[tuple[yaml.Node, yaml.Node]]:
    return node.value if isinstance(node, yaml.MappingNode) else []


def _comments(text: str, node: yaml.Node | None) -> list[tuple[int, str]]:
    """Every comment as ``(index, text)``: a ``#`` after white space, outside every scalar."""
    spans: list[tuple[int, int]] = []
    pending = [] if node is None else [node]
    seen: set[int] = set()  # a block may hold itself
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, yaml.ScalarNode):
            spans.append((item.start_mark.index, item.end_mark.index))
        else:
            for child in item.value:
                pending.extend(child if isinstance(child, tuple) else (child,))
    spans.sort()
    found = []
    at = 0
    for match in re.finditer(r"(?:(?<=\s)|(?<=[,\[\]{}])|^)#[^\r\n]*", text, re.MULTILINE):
        while at < len(spans) and spans[at][1] <= match.start():
            at += 1
        if at < len(spans) and spans[at][0] <= match.start():
            continue
        found.append((match.start(), match.group().rstrip()))
    return found


class _Dumper(yaml.SafeDumper):
    """Writes a value on one line, one that stands at two places twice."""

    def ignore_aliases(self, data: Any) -> bool:  # noqa: ARG002
        return True


def _represent_text(dumper: yaml.SafeDumper, value: str) -> yaml.Node:
    style = '"' if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_Dumper.add_representer(str, _represent_text)


def _dumped(value: Any) -> str:
    """A value on one line."""
    text = yaml.dump(
        value,
        Dumper=_Dumper,
        default_flow_style=True,
        width=1 << 30,
        sort_keys=False,
        allow_unicode=True,
    )
    return text.strip().removesuffix("...").strip()


def _in_flow(value: Any) -> str:
    """A value on one line as it stands between brackets."""
    return _dumped([value])[1:-1] if isinstance(value, str) else _dumped(value)


# -- the tree -------------------------------------------------------------------


@dataclass(eq=False)
class _Source:
    """One ``wiring`` list of a model: of a models file, or of a fix that adds the model."""

    doc: _Doc
    #: The layer the list belongs to; ``None`` for a fix.
    layer: str | None
    model: str
    #: Where the list stands in the document.
    path: tuple[Any, ...]

    def of(self, document: Any) -> Any:
        """The list as *document*, the file's or a changed copy of it, holds it."""
        for step in self.path:
            document = document[step]
        return document

    @cached_property
    def editable(self) -> bool:
        """Whether the file is the facility's own and writes the list one item to a dash."""
        try:
            self.doc.items(self.doc.pair(self.path)[1])
        except _Left:
            return False
        return self.doc.writable


@dataclass(eq=False)
class _Entry:
    """One old record: what a file, or a fix that adds it, states of a channel."""

    fields: dict[str, Any]
    #: The list it stands in; ``None`` for a fix.
    source: _Source | None = None
    #: Its position in the list.
    at: int = 0

    def get(self, key: str) -> Any:
        return _value(self.fields, key)


@dataclass(eq=False)
class _Channel:
    """A channel of a quantity, with every old record and fix of it."""

    address: str
    setpoint: bool
    entries: list[_Entry] = field(default_factory=list)
    #: The positions of the wiring fixes that name it.
    fixes: list[int] = field(default_factory=list)
    #: What a fix sets.
    change: dict[str, Any] = field(default_factory=dict)
    #: Whether a fix drops its record, and whether one drops the channel itself.
    dropped: bool = False
    gone: bool = False


@dataclass(eq=False)
class _Quantity:
    """The channels of one model on one node that name one quantity."""

    model: str
    node: str
    target: str
    #: An old record of it that names the elements and the engine block.
    named: dict[str, Any]
    channels: dict[str, _Channel] = field(default_factory=dict)
    #: The channels the step puts on a new device.
    placed: set[str] = field(default_factory=set)
    left: bool = False

    @property
    def id(self) -> str:
        return _wiring_id(self.model, self.node, self.named)


@dataclass(eq=False)
class _Facts:
    """What the channel records and fixes state of each channel."""

    records: dict[str, dict[str, Any]] = field(default_factory=dict)
    gone: set[str] = field(default_factory=set)

    def node(self, address: str) -> str | None:
        on = self.records.get(address, {}).get("on")
        if not isinstance(on, dict):
            return None
        named = [on[kind] for kind in ("device", "place") if on.get(kind) is not None]
        return str(named[0]) if len(named) == 1 else None

    def setpoint(self, address: str) -> bool:
        return self.records.get(address, {}).get("role") == "setpoint"


class _Tree:
    """The files of a facility the step reads."""

    def __init__(self, root: Path) -> None:
        layers = _layers(root)

        def docs(own: str) -> list[_Doc]:
            """The facility's own file, then that of each imported layer."""
            name = Path(own).name
            return [
                _Doc(root, rel) for rel in (own, *(f"{_IMPORTED}/{at}/{name}" for at in layers))
            ]

        self.models = list(zip((_AUTHORED, *layers), docs(_MODELS), strict=True))
        self.channels = docs(_CHANNELS)
        self.devices = docs(_DEVICES)
        self.fixes = _Doc(root, _FIXES)

    def model_names(self) -> list[str]:
        """Every model the files and the fixes that add one name, each once."""
        names = [str(m.get("name")) for _layer, doc in self.models for m in _dicts(doc.data)]
        added = [str(_id(f)) for f in _fixes(self.fixes.data) if _part(f, "add", "model")]
        return list(dict.fromkeys([*names, *added]))

    def sources(self) -> Iterator[_Source]:
        """Every ``wiring`` list, those of the authored file first."""
        models = [(layer, doc.data) for layer, doc in self.models]
        for number, model, path, _wiring in _lists(models, self.fixes.data):
            if number is None:
                yield _Source(self.fixes, None, model, path)
            else:
                yield _Source(self.models[number][1], self.models[number][0], model, path)


def _lists(
    models: list[tuple[str, Any]], fixes: Any
) -> Iterator[tuple[int | None, str, tuple[Any, ...], list[Any]]]:
    """Every ``wiring`` list: the position of its file, its model, its path and itself.

    The position is ``None`` for the list of a model a fix adds.
    """
    for number, (_layer, document) in enumerate(models):
        for at, model in enumerate(document if isinstance(document, list) else []):
            if isinstance(model, dict) and isinstance(model.get("wiring"), list):
                yield number, str(model.get("name")), (at, "wiring"), model["wiring"]
    for at, fix in enumerate(_fixes(fixes)):
        record = _part(fix, "add", "model")
        if record is not None and isinstance(record.get("wiring"), list):
            path = ("fixes", at, "record", "wiring")
            yield None, str(_id(fix)), path, record["wiring"]


def _fixes(document: Any) -> list[Any]:
    fixes = document.get("fixes") if isinstance(document, dict) else None
    return fixes if isinstance(fixes, list) else []


def _part(fix: Any, op: str, kind: str) -> dict[str, Any] | None:
    """The ``record`` or ``fields`` of a fix of one *op* and *kind*; ``None`` for any other."""
    if not isinstance(fix, dict) or (fix.get("op"), fix.get("kind")) != (op, kind):
        return None
    stated = fix.get("fields" if op == "set" else "record")
    return stated if isinstance(stated, dict) else None


def _facts(channels: Iterable[Any], fixes: Any) -> _Facts:
    """Every channel's fields: of the first layer that states one, then of the fixes."""
    facts = _Facts()
    for document in channels:
        for record in document if isinstance(document, list) else []:
            if isinstance(record, dict) and isinstance(record.get("id"), str):
                held = facts.records.setdefault(record["id"], {})
                held.update({k: v for k, v in record.items() if k not in held})
    for fix in _fixes(fixes):
        stated = _part(fix, "set", "channel") or _part(fix, "add", "channel")
        if stated is not None and isinstance(fix.get("id"), str):
            facts.records.setdefault(fix["id"], {}).update(stated)
        elif isinstance(fix, dict) and (fix.get("op"), fix.get("kind")) == ("drop", "channel"):
            facts.gone.add(str(fix.get("id")))
    return facts


# -- what a record names --------------------------------------------------------


def _is_old(entry: Any) -> bool:
    return isinstance(entry, dict) and "address" in entry and not entry.keys() & set(_SIDES)


def _is_new(entry: Any) -> bool:
    return isinstance(entry, dict) and bool(entry.keys() & set(_SIDES))


def _names_quantity(entry: dict[str, Any]) -> bool:
    return "element" in entry or bool(entry.get("slices")) or bool(entry.get("engine"))


def _slice_elements(slices: Any) -> list[Any]:
    parts = slices if isinstance(slices, list) else []
    return [part.get("element") if isinstance(part, dict) else part for part in parts]


def _target(entry: dict[str, Any]) -> str:
    """The elements and the engine block an entry names, as text."""
    named = [entry.get("element"), _slice_elements(entry.get("slices")), entry.get("engine")]
    # Unchecked, a block that holds itself ends in the RecursionError ``plan`` answers.
    return json.dumps(named, sort_keys=True, default=str, check_circular=False)


def _quantity_text(entry: dict[str, Any]) -> str:
    """The quantity part of a record's id, as the build writes it."""
    parts: list[str] = []
    element, slices, block = entry.get("element"), entry.get("slices"), entry.get("engine")
    if isinstance(element, str) and element:
        parts.append(element)
    elif isinstance(slices, list) and slices:
        first, more = _slice_elements(slices)[0], len(slices) - 1
        parts.append(f"{first}+{more}" if more else str(first))
    words = dict(block) if isinstance(block, dict) else {}
    attribute, index = words.pop("attribute", None), words.pop("index", None)
    if attribute is not None:
        parts.append(f"{attribute}[{index}]" if index is not None else str(attribute))
    elif index is not None:
        parts.append(f"[{index}]")
    bare = [words.pop(word, None) for word in _BARE_WORDS]
    parts += [str(value) for value in bare if value is not None]
    parts += [f"{key}={words[key]}" for key in sorted(words, key=str)]
    return ".".join(parts) or "value"


def _wiring_id(model: str, node: str, entry: dict[str, Any]) -> str:
    return f"{model}/{node}/{_quantity_text(entry)}"


def _element_quantities(entry: dict[str, Any]) -> set[tuple[str, str]]:
    """Each element an entry names with the engine quantity it is on it.

    Two setpoints that share one of these write one quantity, whatever their
    nodes. A held ``signal`` and a quantity of no element are not of this kind.
    """
    block = entry.get("engine")
    if not isinstance(block, dict) or block.get("signal") is not None:
        return set()
    words = {k: v for k, v in block.items() if k not in _BARE_WORDS and v is not None}
    named = [entry.get("element"), *_slice_elements(entry.get("slices"))]
    quantity = _quantity_text({"engine": words})
    return {(str(name), quantity) for name in named if name is not None} if words else set()


def _new_addresses(entry: dict[str, Any]) -> list[str]:
    """The address of each channel a new record lists."""
    listed = [item for side in _SIDES for item in entry.get(side) or [] if isinstance(item, dict)]
    return [item["address"] for item in listed if isinstance(item.get("address"), str)]


def _new_node(entry: dict[str, Any], facts: _Facts) -> str:
    """The node of a new record as the build names it in the record's id."""
    if "on" in entry:
        return _Facts({"": entry}).node("") or "-"
    addresses = _new_addresses(entry)
    nodes = {facts.node(address) for address in addresses}
    if len(nodes) == 1 and None not in nodes:
        return str(nodes.pop())
    return addresses[0] if addresses else "-"


# -- values ---------------------------------------------------------------------


def _value(fields: dict[str, Any], key: str) -> Any:
    """A field's value; an empty ``also`` states none."""
    return fields.get(key) or None if key == "also" else fields.get(key)


def _held(key: str, value: Any) -> Any:
    """A value in the form the build compares it in."""
    if key == "also" and isinstance(value, list):
        return sorted(value, key=str)
    if key == "slices" and isinstance(value, list):
        return [{"weight": 1, **part} if isinstance(part, dict) else part for part in value]
    if key in _SIDES and isinstance(value, list):
        return sorted(({k: _held(k, v) for k, v in item.items()} for item in value), key=repr)
    return value


def _same(key: str, one: Any, other: Any) -> bool:
    if _CONFLICT in (one, other):
        return False
    return bool(_held(key, one) == _held(key, other))


def _merged(key: str, values: Iterable[Any]) -> Any:
    """The value the stated ones agree on; ``None`` for none."""
    stated = [value for value in values if value is not None]
    if any(not _same(key, stated[0], value) for value in stated):
        return _CONFLICT
    return stated[0] if stated else None


def _bare_slices_of(slices: Any, setpoint: Any) -> bool:
    """Whether *slices* is the setpoint's list without its weights and factors.

    A readback that states no weight is served with those of its setpoint.
    """
    words = ("weight", "factor")
    if not isinstance(slices, list) or not isinstance(setpoint, list):
        return False
    if not all(isinstance(part, dict) for part in [*slices, *setpoint]):
        return False
    bare = [{k: v for k, v in part.items() if k not in words} for part in setpoint]
    return slices == bare


# -- finding the quantities -----------------------------------------------------


def _quantities(tree: _Tree) -> tuple[list[_Quantity], dict[str, str]]:
    """Every quantity stated in the old form, and the new device of each channel on no node.

    A quantity the build would refuse, or whose files or fixes do not read, is
    marked ``left``.
    """
    facts = _facts([doc.data for doc in tree.channels], tree.fixes.data)
    models: dict[str, list[_Source]] = {name: [] for name in tree.model_names()}
    for source in tree.sources():
        models[source.model].append(source)
    nodes = {str(record.get("id")) for doc in tree.devices for record in _dicts(doc.data)}
    nodes |= {str(fix.get("id")) for fix in _fixes(tree.fixes.data) if _part(fix, "add", "device")}
    placed: dict[str, str] = {}
    found: list[_Quantity] = []
    for model, sources in models.items():
        channels, left = _model_channels(tree, model, sources, facts)
        _place(model, channels, facts, placed)
        quantities: dict[tuple[str, str], _Quantity] = {}
        for address, channel in channels.items():
            node = facts.node(address) or placed.get(address)
            stated = [entry.fields for entry in channel.entries]
            named = [fields for fields in stated if _names_quantity(fields)] or stated[:1]
            targets = {_target(fields): fields for fields in named}
            for target, fields in targets.items():
                quantity = quantities.setdefault(
                    (str(node), target), _Quantity(model, str(node), target, fields)
                )
                quantity.channels[address] = channel
                if node in nodes and address in placed:
                    quantity.left = True  # the device exists, and the channel is not on it
                if node is None or address in left or len(targets) > 1:
                    quantity.left = True
                if address in placed:
                    quantity.placed.add(address)
        _refused(tree, model, sources, facts, list(quantities.values()))
        found += quantities.values()
    _spread(found, placed)
    return found, placed


def _model_channels(
    tree: _Tree, model: str, sources: list[_Source], facts: _Facts
) -> tuple[dict[str, _Channel], set[str]]:
    """The channels a model wires in the old form, and those whose records or fixes do not read."""
    channels: dict[str, _Channel] = {}
    left: set[str] = set()
    layers = [source.layer for source in sources]
    several = len(set(layers)) != len(layers) or (None in layers and len(layers) > 1)

    def take(address: str, entry: _Entry) -> _Channel:
        channel = channels.setdefault(address, _Channel(address, facts.setpoint(address)))
        fields = entry.fields
        stated = fields.keys() <= _OLD_KEYS and None not in fields.values()
        if not stated or any(e.source is entry.source for e in channel.entries):
            left.add(address)
        channel.entries.append(entry)
        return channel

    for source in sources:
        for at, fields in enumerate(source.of(source.doc.data)):
            if not _is_old(fields) or not isinstance(fields["address"], str):
                continue
            take(fields["address"], _Entry(fields, source, at))
            if several or not source.editable:
                left.add(fields["address"])
    fixes = _fixes(tree.fixes.data)
    times = Counter((fix["kind"], fix["id"]) for fix in fixes)
    for at, fix in enumerate(fixes):
        record = _part(fix, "add", "wiring")
        name, _slash, address = str(_id(fix)).partition("/")
        if name != model or record is None or _is_new(record) or "on" in record:
            continue
        if address in channels or record.get("address", address) != address:
            left.add(address)
        take(address, _Entry({"address": address, **record})).fixes.append(at)
    for at, fix in enumerate(fixes):
        name, _slash, address = str(_id(fix)).partition("/")
        if not isinstance(fix, dict) or fix.get("kind") != "wiring" or name != model:
            continue
        if address not in channels:
            continue
        channel = channels[address]
        if times[("wiring", fix["id"])] > 1 or not isinstance(fix.get("why"), str):
            left.add(address)
        if at in channel.fixes:
            continue
        channel.fixes.append(at)
        channel.dropped = fix.get("op") == "drop"
        channel.change = _part(fix, "set", "wiring") or {}
        layers = [entry.source.layer for entry in channel.entries if entry.source is not None]
        if not any(layer not in (None, _AUTHORED) for layer in layers):
            left.add(address)  # the build refuses a fix of a record a person wrote
        if not channel.dropped and not _applies(fix, channel):
            left.add(address)
    for address, channel in channels.items():
        channel.gone = address in facts.gone
        on = facts.records.get(address, {"on": None})
        if ("on" in on or channel.gone) and facts.node(address) is None:
            left.add(address)  # no such channel, or an `on` that names no one node
    return channels, left


def _id(fix: Any) -> Any:
    return fix.get("id") if isinstance(fix, dict) else None


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _applies(fix: dict[str, Any], channel: _Channel) -> bool:
    """Whether a ``set`` fix changes only what may change, and states in ``was`` what holds.

    The build refused any other fix, so none of them was ever applied.
    """
    fields = channel.change
    if not fields or not fields.keys() <= _SETTABLE:
        return False
    holds = {
        key: {
            entry.source.layer: _held(key, entry.fields[key])
            for entry in channel.entries
            if entry.source is not None and key in entry.fields
        }
        for key in fields
    }
    was = fix.get("was") or {}
    stated = {k: {layer: _held(k, v) for layer, v in held.items()} for k, held in was.items()}
    return stated == {key: held for key, held in holds.items() if held}


def _place(
    model: str, channels: dict[str, _Channel], facts: _Facts, placed: dict[str, str]
) -> None:
    """Give each wired channel on no node a device.

    A setpoint leads a device of its own; a read joins the first setpoint of its
    quantity, else the quantity's first read.
    """
    groups: dict[str, list[str]] = {}
    for address, channel in channels.items():
        if address in facts.records and "on" not in facts.records[address]:
            stated = [entry.fields for entry in channel.entries]
            named = [fields for fields in stated if _names_quantity(fields)] or stated
            groups.setdefault(_target(named[0]), []).append(address)
    for addresses in groups.values():
        setpoints = [address for address in addresses if channels[address].setpoint]
        lead = (setpoints or addresses)[0]
        known = [placed[a] for a in addresses if a in placed and a not in setpoints[1:]]
        device = known[0] if known else f"{model}/{lead}"
        for address in addresses:
            own = address in setpoints[1:]
            placed.setdefault(address, f"{model}/{address}" if own else device)


def _refused(
    tree: _Tree,
    model: str,
    sources: list[_Source],
    facts: _Facts,
    quantities: list[_Quantity],
) -> None:
    """Mark the quantities whose new record the build would refuse beside the others."""
    added = [
        _part(fix, "add", "wiring") or {}
        for fix in _fixes(tree.fixes.data)
        if str(_id(fix)).partition("/")[0] == model
    ]
    new = [e for source in sources for e in source.of(source.doc.data) if _is_new(e)]
    new += [record for record in added if _is_new(record)]
    ids = Counter(quantity.id for quantity in quantities)
    ids.update(_wiring_id(model, _new_node(entry, facts), entry) for entry in new)
    ids.update(str(_id(fix)) for fix in _fixes(tree.fixes.data) if _wiring_fix(fix))
    addresses = {address for entry in new for address in _new_addresses(entry)}
    writers: Counter[tuple[str, str]] = Counter()
    for entry in new:
        if entry.get(_INPUTS):
            writers.update(_element_quantities(entry))
    for quantity in quantities:
        for channel in quantity.channels.values():
            if channel.setpoint and not channel.dropped and not channel.gone:
                writers.update(_element_quantities(quantity.named))
    for quantity in quantities:
        if (
            ids[quantity.id] > 1
            or addresses & quantity.channels.keys()
            or any(writers[named] > 1 for named in _element_quantities(quantity.named))
        ):
            quantity.left = True


def _wiring_fix(fix: Any) -> bool:
    return isinstance(fix, dict) and fix.get("kind") == "wiring"


def _spread(quantities: list[_Quantity], placed: dict[str, str]) -> None:
    """Leave every quantity that shares a new device with one that is left."""
    left = {placed[a] for q in quantities if q.left for a in q.placed}
    while True:
        more = [q for q in quantities if not q.left and any(placed[a] in left for a in q.placed)]
        if not more:
            return
        for quantity in more:
            quantity.left = True
            left.update(placed[address] for address in quantity.placed)


# -- joining one quantity -------------------------------------------------------


@dataclass(eq=False)
class _Record:
    """The new record one list holds for a quantity."""

    fields: dict[str, Any]
    #: The old records it replaces; it stands in the place of the first.
    members: list[_Entry]

    @property
    def layer(self) -> str | None:
        source = self.members[0].source
        return source.layer if source else None


@dataclass(eq=False)
class _Joined:
    """What becomes of one quantity."""

    quantity: _Quantity
    records: list[_Record] = field(default_factory=list)
    #: The old records that go and leave no new one.
    lifted: list[_Entry] = field(default_factory=list)
    #: The one fix that takes the place of the channels' fixes: its ``op``, ``id``
    #: and ``record``, or ``fields`` and ``was``.
    fix: dict[str, Any] | None = None
    #: The positions of the fixes it replaces, and the reasons it adds to theirs.
    replaced: list[int] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    @property
    def entries(self) -> list[_Entry]:
        """Every old record that goes."""
        return [*(entry for record in self.records for entry in record.members), *self.lifted]


def _join(quantity: _Quantity) -> _Joined:
    """The new records and the one fix of a quantity; :class:`_Left` when undecided."""
    channels = list(quantity.channels.values())
    names = _names_quantity(quantity.named)
    if not names and len(channels) > 1:
        raise _Left  # channels that name nothing do not read one another
    whole = {
        c.address: [e for e in c.entries if _names_quantity(e.fields) == names] for c in channels
    }
    alone = {
        c.address: [e for e in c.entries if _names_quantity(e.fields) != names] for c in channels
    }
    layered = [e for entries in whole.values() for e in entries if e.source is not None]
    sources = [s for s in dict.fromkeys(entry.source for entry in layered) if s is not None]
    authored = {source.layer for source in sources} == {_AUTHORED}
    # The build drops a record with its channels, and refuses to drop one of them.
    all_gone = all(channel.gone for channel in channels)
    live = [c for c in channels if not c.dropped and (all_gone or not c.gone)]

    out = _Joined(quantity, lifted=[e for entries in alone.values() for e in entries])
    before: dict[str, dict[str, Any]] = {}
    for channel in channels:
        address = channel.address
        if authored and channel not in live:
            out.lifted += whole.pop(address)
            continue
        laid = [*whole[address], *(alone[address] if authored else [])]
        before[address] = _fields(laid)
    kept = [c for c in channels if c.address in before]
    setpoints = [c.address for c in kept if c.setpoint]
    if layered:
        for source in sources:
            members = [
                (channel, entry)
                for channel in kept
                for entry in whole[channel.address]
                if entry.source is source
            ]
            members.sort(key=lambda member: member[1].at)
            if members:
                solo = len(sources) == 1 and len(kept) == len(members)
                out.records.append(_laid(members, before, setpoints, solo=solo))
    after = {}
    for channel in live:
        fields = {**_fields(channel.entries), **channel.change}
        after[channel.address] = {key: _value(fields, key) for key in _SETTABLE}
        if any(value is _CONFLICT for value in after[channel.address].values()):
            raise _Left
    if not layered:
        if len(live) != len(channels):
            raise _Left
        members = [(channel, channel.entries[0]) for channel in channels]
        added = _laid(members, after, setpoints, solo=True)
        if _settled(quantity, live, after, [added]) is not None:
            raise _Left
        out.fix = {"op": "add", "id": quantity.id, "record": added.fields}
    else:
        out.fix = _settled(quantity, live, after, out.records)
    out.replaced = sorted(at for channel in channels for at in channel.fixes)
    if out.fix is None:
        if out.replaced:
            raise _Left
        return out
    if layered:
        if authored or any(record.layer is None for record in out.records):
            raise _Left  # the build takes no fix of a record a person or a fix states
        for entry in out.lifted:
            if entry.source is not None and len(entry.fields) > 1:
                out.reasons.append(_FOLDED.format(file=entry.source.doc.rel))
        gone = [channel.address for channel in channels if channel.gone and not all_gone]
        out.reasons += [_DROPPED.format(address=address) for address in gone]
        if not out.reasons and not out.replaced:
            raise _Left
    return out


def _fields(entries: list[_Entry]) -> dict[str, Any]:
    """What the records of one channel state of the fields a fix may change."""
    return {key: _merged(key, [entry.get(key) for entry in entries]) for key in _SETTABLE}


def _laid(
    members: list[tuple[_Channel, _Entry]],
    before: dict[str, dict[str, Any]],
    setpoints: list[str],
    *,
    solo: bool,
) -> _Record:
    """The record one list states of a quantity.

    Args:
        members: The list's old records of the quantity, in its order.
        before: What the layers state of each channel, over every list.
        setpoints: The setpoints among those channels.
        solo: Whether no other list and no fix states a channel of the quantity.
    """
    leads = [member for member in members if member[0].setpoint]
    if len(leads) > 1:
        raise _Left
    first = members[0][1]
    calibration = common = None
    if setpoints:
        common = before[setpoints[0]]["calibration"] if len(setpoints) == 1 else _CONFLICT
    elif solo:
        read = [before[channel.address]["calibration"] for channel, _entry in members]
        same = all(_same("calibration", read[0], value) for value in read)
        calibration = common = read[0] if same else None
    if leads:
        channel, entry = leads[0]
        calibration = entry.get("calibration")
        if calibration is None and solo:
            calibration = common
    shared = before[(setpoints or [members[0][0].address])[0]]["slices"]

    def item(channel: _Channel, entry: _Entry) -> dict[str, Any]:
        stated = before[channel.address]
        own = {k: entry.get(k) if v is _CONFLICT else v for k, v in stated.items()}
        listed = {"address": channel.address}
        if own["also"] is not None:
            listed["also"] = own["also"]
        converts = not channel.setpoint and own["calibration"] is not None
        if converts and (common is None or not _same("calibration", own["calibration"], common)):
            listed["calibration"] = own["calibration"]
        return listed

    fields: dict[str, Any] = {}
    for key, value in first.fields.items():
        if key == "address":
            reads = [member for member in members if member not in leads]
            for side, listed in ((_INPUTS, leads), (_READS, reads)):
                if listed:
                    fields[side] = [item(*member) for member in listed]
        elif key == "slices":
            own = leads[0][1].get("slices") if leads else value
            keeps = bool(leads) or shared is _CONFLICT or _same("slices", own, shared)
            fields[key] = own if keeps else shared
        elif key == "calibration":
            if calibration is not None:
                fields[key] = calibration
        elif key != "also":
            fields[key] = value
    if calibration is not None:
        fields["calibration"] = calibration
    return _Record(copy.deepcopy(fields), [entry for _channel, entry in members])


def _settled_calibration(
    live: list[_Channel], after: dict[str, dict[str, Any]], layered: Any
) -> Any:
    """The calibration the one record is to state, where its layers' records state *layered*."""
    leads = [channel for channel in live if channel.setpoint]
    own = [after[channel.address]["calibration"] for channel in leads or live]
    settled = own[0] if all(_same("calibration", own[0], value) for value in own) else None
    if not leads and (settled is None or layered is None):
        settled = layered
        if layered is not None and None in own:
            raise _Left
    if settled is _CONFLICT or (settled is None and layered is not None):
        raise _Left  # no fix takes the layers' calibration away
    return settled


def _settled_slices(
    quantity: _Quantity, live: list[_Channel], after: dict[str, dict[str, Any]]
) -> Any:
    """The slices the one record is to state: its setpoint's, else those its reads share."""
    leads = [channel for channel in live if channel.setpoint]
    slices = after[(leads or live)[0].address]["slices"]
    for channel in live:
        stated = after[channel.address]["slices"]
        if not _same("slices", stated, slices) and not (leads and _bare_slices_of(stated, slices)):
            raise _Left
    if _slice_elements(slices) != _slice_elements(quantity.named.get("slices")):
        raise _Left  # other elements are another quantity
    return slices


def _settled(
    quantity: _Quantity,
    live: list[_Channel],
    after: dict[str, dict[str, Any]],
    records: list[_Record],
) -> dict[str, Any] | None:
    """The fix that takes the layers' new records to what the old fixes left; ``None`` for none.

    Raises :class:`_Left` where one record cannot state it.
    """
    if not live:
        return {"op": "drop", "id": quantity.id}
    held = {
        key: {str(r.layer): r.fields[key] for r in records if key in r.fields}
        for key in ("calibration", "slices", *_SIDES)
    }
    calibration = _merged("calibration", held["calibration"].values())
    slices = _merged("slices", held["slices"].values())
    known: dict[str, Any] = {}
    for read in [read for side in _SIDES for stated in held[side].values() for read in stated]:
        other = known.setdefault(read["address"], read)
        if other is not _CONFLICT and not _same(_READS, [other], [read]):
            known[read["address"]] = _CONFLICT

    if sum(channel.setpoint for channel in live) > 1:
        raise _Left
    settled = _settled_calibration(live, after, calibration)
    lead_slices = _settled_slices(quantity, live, after)
    sides: dict[str, list[dict[str, Any]]] = {_INPUTS: [], _READS: []}
    for channel in live:
        stated = after[channel.address]
        item: dict[str, Any] = {"address": channel.address}
        if stated["also"] is not None:
            item["also"] = stated["also"]
        value = settled if channel.setpoint else stated["calibration"]
        if value is not None and (settled is None or not _same("calibration", value, settled)):
            item["calibration"] = value
        there = known.get(channel.address)
        if isinstance(there, dict) and _same("also", there.get("also"), item.get("also")):
            serves = there.get("calibration", settled)
            if _same("calibration", serves, settled if value is None else value):
                item = there  # stated as the layers do, though the record's own changed
        sides[_INPUTS if channel.setpoint else _READS].append(item)

    fields: dict[str, Any] = {}
    if settled is not None and not _same("calibration", settled, calibration):
        fields["calibration"] = settled
    if lead_slices is not None and not _same("slices", lead_slices, slices):
        fields["slices"] = lead_slices
    for side, value in sides.items():
        listed = [item["address"] for stated in held[side].values() for item in stated]
        layered = [known[address] for address in dict.fromkeys(listed)]
        if _CONFLICT in layered or not _same(side, value, layered):
            fields[side] = value
    if not fields:
        for channel in live:  # a fix that sets what the layers state pins it
            for key in channel.change:
                shared = {"calibration": calibration, "slices": slices}.get(key)
                if shared is not None and (channel.setpoint or key == "slices"):
                    fields[key] = shared
                else:
                    side = _INPUTS if channel.setpoint else _READS
                    fields[side] = sides[side]
    if not fields:
        return None
    was = {key: held[key] for key in fields if held.get(key)}
    fix = {"op": "set", "id": quantity.id, "fields": fields, **({"was": was} if was else {})}
    return copy.deepcopy(fix)


# -- writing --------------------------------------------------------------------


class _Item:
    """One mapping of a block list: its lines, and those of each of its keys."""

    def __init__(self, doc: _Doc, node: yaml.Node, span: tuple[int, int], data: Any) -> None:
        self.doc = doc
        self.span = span
        self.data = data if isinstance(data, dict) else {}
        self.nodes = {key.value: (key, value) for key, value in _pairs(node)}
        #: Per key, its own first and last line; only where each key opens a line.
        self.own: dict[str, tuple[int, int]] = {}
        self.above: dict[str, tuple[int, int]] = {}
        starts = [key.start_mark.index for key, _value in self.nodes.values()]
        lines = [doc.line(index) for index in starts]
        columns = {index - doc.start(line) for index, line in zip(starts, lines, strict=True)}
        if isinstance(node, yaml.MappingNode) and node.flow_style:
            return
        if len(columns) != 1 or lines != sorted(set(lines)) or not span[0] <= lines[0] <= span[1]:
            return
        [self.column] = columns
        done = lines[0]
        for name, first, after in zip(self.nodes, lines, [*lines[1:], span[1] + 1], strict=True):
            last = after - 1
            while last > first and doc.blank(last):
                last -= 1
            self.own[name] = (first, last)
            self.above[name] = (done, first - 1)
            done = last + 1

    def copied(self, lines: tuple[int, int]) -> list[list[_Piece]] | None:
        """Lines as the file writes them, less the item's indentation; ``None`` if one has less."""
        out: list[list[_Piece]] = []
        for line in range(lines[0], lines[1] + 1):
            begin = self.doc.start(line)
            text = self.doc.line_text(line).rstrip("\r\n")
            if not text.strip():
                out.append([])
                continue
            if text[: self.column].strip() and line != self.own[next(iter(self.own))][0]:
                return None
            out.append([(begin + self.column, begin + len(text))])
        return out

    def one_line(self, name: str) -> tuple[int, int] | None:
        """Where the value of a key stands when it is written on the key's own line."""
        if name not in self.nodes:
            return None
        key, value = self.nodes[name]
        begin, end = value.start_mark.index, value.end_mark.index
        if begin < key.end_mark.index or begin == end or self.doc.line(begin) != self.doc.line(end):
            return None
        return begin, end

    def behind(self, name: str) -> tuple[int, int] | None:
        """The comment behind the one-line value of a key, with the space before it."""
        value = self.one_line(name)
        if value is None or name not in self.own:
            return None
        begin = value[1]
        end = self.doc.start(self.doc.line(begin) + 1)
        text = self.doc.text[begin:end].rstrip()
        return (begin, begin + len(text)) if text.strip().startswith("#") else None


class _Block:
    """One item of a block list written anew, a key to a line."""

    def __init__(self, doc: _Doc, column: int, *, copied: bool) -> None:
        self.doc = doc
        self.column = column
        self.copied = copied
        self.lines: list[list[_Piece]] = []

    def key(self, name: str, value: Any, items: list[_Item]) -> None:
        """State *value* under *name*, as the first of *items* that states it writes it."""
        if self.copied:
            for item in items:
                if name in item.data and item.data[name] == value and name in item.own:
                    lines = item.copied(item.own[name])
                    if lines is not None:
                        self.comments_above(name, item)
                        self.lines += lines
                        return
                elif name in item.data and item.data[name] == value:
                    stated = item.one_line(name)
                    if stated is not None:
                        self.lines.append([f"{name}: ", stated])
                        return
            for item in items[:1]:
                self.comments_above(name, item)
        self.lines.append([f"{_dumped(name)}: {_dumped(value)}", *self._behind(name, items[:1])])

    def comments_above(self, name: str, item: _Item) -> None:
        """The comment lines above a key; those of the first line go above the block."""
        if self.lines and name in item.above:
            self.lines += item.copied(item.above[name]) or []

    def channels(self, side: str, listed: list[tuple[dict[str, Any], _Item]]) -> None:
        """One side of a wiring record, a channel to a line."""
        self.comments_above("address", listed[0][1])
        self.lines.append([f"{side}:"])
        for entry, item in listed:
            line: list[_Piece] = ["  - {"]
            for number, (key, value) in enumerate(entry.items()):
                line.append(f"{', ' if number else ''}{key}: ")
                line.append(self._inline(key, value, item))
            self.lines.append([*line, "}", *self._behind("address", [item])])

    def _inline(self, key: str, value: Any, item: _Item) -> _Piece:
        stated = item.one_line(key) if self.copied and item.data.get(key) == value else None
        if stated is not None:
            text = self.doc.text[slice(*stated)]
            if text[0] in "'\"[{" or not re.search(r"[,\[\]{}#]", text):
                return stated
        return _in_flow(value)

    def _behind(self, name: str, items: list[_Item]) -> list[_Piece]:
        for item in items if self.copied else []:
            comment = item.behind(name)
            if comment is not None:
                return [comment]
        return []

    def pieces(self, spans: Iterable[tuple[int, int]]) -> list[_Piece]:
        """The item, under each comment of the lines *spans* that it does not hold itself."""
        kept = [p for line in self.lines for p in line if isinstance(p, tuple)]
        moved = sorted(comment for span in spans for comment in self.doc.comments_in(*span))
        indent, newline = " " * self.column, self.doc.newline
        out: list[_Piece] = [
            f"{indent}{body}{newline}"
            for at, body in moved
            if not any(begin <= at < end for begin, end in kept)
        ]
        for number, line in enumerate(self.lines):
            if line:
                out += [f"{indent}{'  ' if number else '- '}", *line]
            out.append(newline)
        return out


class _Step:
    """The rewrite of one tree: every quantity that can move, and the files that say so."""

    def __init__(self, tree: _Tree) -> None:
        self.tree = tree
        self.quantities, self.placed = _quantities(tree)

    def run(self) -> dict[str, bytes]:
        while joined := self._joined():
            texts = self._written(joined)
            if texts is not None:
                return {doc.rel: text.encode("utf-8") for doc, text in texts.items()}
        return {}

    def _joined(self) -> list[_Joined]:
        """Every quantity that is decided, joined."""
        while True:
            _spread(self.quantities, self.placed)
            out = []
            decided = True
            for quantity in self.quantities:
                if not quantity.left:
                    try:
                        out.append(_join(quantity))
                    except _Left:
                        quantity.left, decided = True, False
            if decided:
                return out

    def _written(self, joined: list[_Joined]) -> dict[_Doc, str] | None:
        """The new text of each file; ``None`` when a quantity is to stay after all."""
        edits = _Edits(self.tree, joined, self.placed)
        texts: dict[_Doc, str] = {}
        for doc, quantities in edits.touched.items():
            for copied in (True, False):
                doc.clear()
                try:
                    edits.lay(doc, copied=copied)
                    texts[doc] = doc.checked()
                    break
                except _Left:
                    continue
            else:
                for quantity in quantities:
                    quantity.left = True
                return None
        moved = {address for item in joined for address in item.quantity.placed}
        before = self._wired({}, {address: self.placed[address] for address in moved})
        after = self._wired(texts, {})
        wrong = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
        if not wrong:
            return texts
        named = [
            item.quantity
            for item in joined
            if any((item.quantity.model, address) in wrong for address in item.quantity.channels)
        ]
        for quantity in named or [item.quantity for item in joined]:
            quantity.left = True
        return None

    def _wired(self, texts: dict[_Doc, str], placed: dict[str, str]) -> dict[Any, list[Any]]:
        """:func:`_wired` of the tree with *texts* in place and the channels *placed* on devices."""

        def stated(doc: _Doc) -> Any:
            return _load(texts[doc]) if doc in texts else doc.data

        fixes = stated(self.tree.fixes)
        facts = _facts([stated(doc) for doc in self.tree.channels], fixes)
        for address, device in placed.items():
            facts.records[address]["on"] = {"device": device}
        return _wired([(layer, stated(doc)) for layer, doc in self.tree.models], fixes, facts)


def _wired(
    models: list[tuple[str, Any]], fixes: Any, facts: _Facts
) -> dict[tuple[str, str], list[Any]]:
    """What each channel of each model sets or reads, whichever form states it.

    Per model and address: whether it is written, the elements and engine block,
    the slices, the calibration it converts by and its further addresses. A
    channel that states no calibration or no weight has that of the setpoint of
    its quantity.
    """
    records: dict[str, tuple[str, dict[str, Any]]] = {}

    def state(model: str, entry: dict[str, Any]) -> None:
        name = (
            f"{model}/{entry['address']}"
            if _is_old(entry)
            else _wiring_id(model, _new_node(entry, facts), entry)
        )
        held = records.setdefault(name, (model, {}))[1]
        for key, value in entry.items():
            if key in _SIDES and key in held:
                held[key] = [*held[key], *(item for item in value if item not in held[key])]
            else:
                held[key] = _merged(key, [held.get(key), value])

    for _number, model, _path, wiring in _lists(models, fixes):
        for entry in wiring:
            if _is_old(entry) or _is_new(entry):
                state(model, entry)
    for fix in _fixes(fixes):
        name = str(_id(fix))
        model, _slash, address = name.partition("/")
        added, changed = _part(fix, "add", "wiring"), _part(fix, "set", "wiring")
        if added is not None:
            state(model, added if _is_new(added) else {"address": address, **added})
        elif changed is not None and name in records:
            records[name][1].update(changed)
        elif _wiring_fix(fix) and fix.get("op") == "drop":
            records.pop(name, None)

    out: dict[tuple[str, str], list[Any]] = {}
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for model, fields in records.values():
        target = _target(fields)
        if _is_old(fields):
            address = str(fields["address"])
            if address not in facts.gone:
                node = facts.node(address) or f"/{address}"
                groups.setdefault((model, node, target), []).append(fields)
            continue
        if set(_new_addresses(fields)) <= facts.gone:
            continue
        for side in _SIDES:
            for item in _dicts(fields.get(side)):
                out.setdefault((model, str(item.get("address"))), []).append(
                    [
                        side == _INPUTS,
                        target,
                        _held("slices", fields.get("slices")),
                        item.get("calibration", fields.get("calibration")),
                        _held("also", _value(item, "also")),
                    ]
                )
    for (model, _node, target), group in groups.items():
        leads = [fields for fields in group if facts.setpoint(str(fields["address"]))]
        lead = leads[0] if leads else {}
        for fields in group:
            slices = fields.get("slices")
            if _bare_slices_of(slices, lead.get("slices")):
                slices = lead["slices"]
            out.setdefault((model, str(fields["address"])), []).append(
                [
                    fields in leads,
                    target,
                    _held("slices", slices),
                    fields.get("calibration", lead.get("calibration")),
                    _held("also", _value(fields, "also")),
                ]
            )
    return out


class _Edits:
    """The edits that write the joined quantities into the files."""

    def __init__(self, tree: _Tree, joined: list[_Joined], placed: dict[str, str]) -> None:
        self.tree = tree
        self.joined = joined
        #: The quantities each file that changes is about.
        self.touched: dict[_Doc, list[_Quantity]] = {}
        #: Per fix that changes, what it is to state; per fix that goes, the one that takes over.
        self.changes: dict[int, dict[str, Any]] = {}
        self.taken: dict[int, int] = {}
        self.new: list[dict[str, Any]] = []
        #: Per device added, the channels it holds; per authored channel record, its device.
        self.devices: dict[str, list[str]] = {}
        self.homes: dict[int, str] = {}
        for item in joined:
            for entry in item.entries:
                if entry.source is not None:
                    self._touch(entry.source.doc, item.quantity)
            if item.fix is not None:
                self._touch(tree.fixes, item.quantity)
                self._take_fix(item.fix, item.replaced, item.reasons)
            for address in item.quantity.channels:
                if address in item.quantity.placed:
                    self._touch(tree.devices[0], item.quantity)
                    held = self.devices.setdefault(placed[address], [])
                    if address not in held:
                        held.append(address)
                        self._put(address, placed[address], item.quantity)

    def _touch(self, doc: _Doc, quantity: _Quantity) -> None:
        self.touched.setdefault(doc, []).append(quantity)

    def _take_fix(self, fix: dict[str, Any], replaced: list[int], reasons: list[str]) -> None:
        """Let the first of the *replaced* fixes state *fix*, and every reason of the others."""
        old = [_fixes(self.tree.fixes.data)[at] for at in replaced]
        why = ""
        for reason in dict.fromkeys([*(str(other["why"]) for other in old), *reasons]):
            why = f"{why} {reason}".strip() if reason not in why else why
        states = {key: fix[key] for key in ("record", "fields", "was") if key in fix}
        whole = {"op": fix["op"], "kind": "wiring", "id": fix["id"], **states, "why": why}
        if not old:
            self.new.append(whole)
            return
        body = [key for key in ("record", "fields", "was") if key in old[0]] or ["id"]
        new: dict[str, Any] = {}
        for key, value in old[0].items():
            if key not in ("record", "fields", "was"):
                new[key] = whole.get(key, value)
            if key == body[0]:
                new.update(states)
        self.changes[replaced[0]] = new
        self.taken.update(dict.fromkeys(replaced[1:], replaced[0]))

    def _put(self, address: str, device: str, quantity: _Quantity) -> None:
        """Put a channel on its device, where the facility's own files state it."""
        authored = self.tree.channels[0]
        for at, record in enumerate(authored.data or []):
            if record["id"] == address:
                self._touch(authored, quantity)
                self.homes[at] = device
                return
        self._touch(self.tree.fixes, quantity)
        on = {"device": device}
        for at, fix in enumerate(_fixes(self.tree.fixes.data)):
            for op, part in (("set", "fields"), ("add", "record")):
                stated = _part(fix, op, "channel")
                if stated is not None and _id(fix) == address:
                    self.changes[at] = {**fix, part: {**stated, "on": on}}
                    return
        fix = {"op": "set", "kind": "channel", "id": address, "fields": {"on": on}}
        self.new.append({**fix, "why": _PLACED})

    def lay(self, doc: _Doc, *, copied: bool) -> None:
        """Lay every edit of one file on it, with its lines *copied* where they still hold."""
        if not doc.writable:
            raise _Left
        lists: dict[_Source, list[_Joined]] = {}
        for item in self.joined:
            for entry in item.entries:
                if entry.source is not None and entry.source.doc is doc:
                    held = lists.setdefault(entry.source, [])
                    if item not in held:
                        held.append(item)
        for source, items in lists.items():
            self._lay_list(source, items, copied=copied)
        if doc is self.tree.fixes:
            self._lay_fixes(doc, copied=copied)
        if doc is self.tree.channels[0]:
            self._lay_channels(doc)
        if doc is self.tree.devices[0]:
            self._lay_devices(doc)

    def _lay_list(self, source: _Source, joined: list[_Joined], *, copied: bool) -> None:
        """Put each new record of one list in the place of the first old one it joins."""
        doc = source.doc
        key, node = doc.pair(source.path)
        column, spans = doc.items(node)
        wiring = source.of(doc.expected)
        old = list(wiring)

        def item(entry: _Entry) -> _Item:
            return _Item(doc, node.value[entry.at], spans[entry.at], old[entry.at])

        gone: set[int] = set()
        for quantity in joined:
            for entry in quantity.lifted:
                if entry.source is source:
                    gone.add(entry.at)
                    self._replace(doc, spans[entry.at], _Block(doc, column, copied=copied))
            for record in quantity.records:
                if record.members[0].source is not source:
                    continue
                items = [item(entry) for entry in record.members]
                by_address = {str(i.data["address"]): i for i in items}
                block = _Block(doc, column, copied=copied)
                for name, value in record.fields.items():
                    if name in _SIDES:
                        listed = [(entry, by_address[entry["address"]]) for entry in value]
                        block.channels(name, listed)
                    else:
                        block.key(name, value, items)
                others = [_with_above(spans, entry.at) for entry in record.members[1:]]
                for span in others:
                    doc.edit(doc.start(span[0]), doc.start(span[1] + 1), [])
                gone.update(entry.at for entry in record.members[1:])
                self._replace(doc, items[0].span, block, others)
                wiring[record.members[0].at] = record.fields
        wiring[:] = [entry for at, entry in enumerate(wiring) if at not in gone]
        if not wiring:
            colon = doc.text.index(":", key.end_mark.index) + 1
            doc.edit(colon, colon, [" []"])

    @staticmethod
    def _replace(
        doc: _Doc, span: tuple[int, int], block: _Block, others: Iterable[tuple[int, int]] = ()
    ) -> None:
        """Write *block* over the lines *span*, with the comments of those and of *others*."""
        doc.edit(doc.start(span[0]), doc.start(span[1] + 1), block.pieces([span, *others]))

    def _lay_fixes(self, doc: _Doc, *, copied: bool) -> None:
        if not self.changes and not self.new:
            return
        listed = _fixes(doc.expected)
        new = [
            "".join(
                f"{'  ' if number else '- '}{_dumped(key)}: {_dumped(value)}\n"
                for number, (key, value) in enumerate(fix.items())
            )
            for fix in self.new
        ]
        if not listed:
            self._first_fixes(doc, new)
            return
        node = doc.pair(("fixes",))[1]
        column, spans = doc.items(node)
        for at, fix in self.changes.items():
            others = [_with_above(spans, o) for o, taker in self.taken.items() if taker == at]
            for span in others:
                doc.edit(doc.start(span[0]), doc.start(span[1] + 1), [])
            item = _Item(doc, node.value[at], spans[at], listed[at])
            block = _Block(doc, column, copied=copied)
            for name, value in fix.items():
                block.key(name, value, [item])
            self._replace(doc, spans[at], block, others)
            listed[at] = fix
        listed[:] = [fix for at, fix in enumerate(listed) if at not in self.taken] + self.new
        end = doc.start(spans[-1][1] + 1)
        doc.edit(end, end, [_indented(text, column, doc.newline) for text in new])

    def _first_fixes(self, doc: _Doc, new: list[str]) -> None:
        """The first fixes of a file that lists none."""
        lines = "".join(_indented(text, 0, doc.newline) for text in new)
        root = doc.root
        if root is not None and (not isinstance(root, yaml.MappingNode) or root.flow_style):
            raise _Left
        doc.expected = {**(doc.data or {}), "fixes": self.new}
        if "fixes" not in (doc.data or {}):
            doc.edit(len(doc.text), len(doc.text), [f"fixes:{doc.newline}{lines}"])
            return
        key, value = doc.pair(("fixes",))
        begin, end = key.end_mark.index + 1, value.end_mark.index
        after = doc.start(doc.line(end) + 1)
        if doc.line(begin) != doc.line(end):
            raise _Left
        doc.edit(begin, end, [])
        doc.edit(after, after, [lines])

    def _lay_channels(self, doc: _Doc) -> None:
        """State the device of each authored channel the step places."""
        root = doc.root
        _column, spans = doc.items(root)
        assert root is not None  # ``items`` read a list from it
        for at, device in self.homes.items():
            on = {"device": device}
            node = root.value[at]
            doc.expected[at]["on"] = on
            if not isinstance(node, yaml.MappingNode):
                raise _Left
            if node.flow_style:
                close = node.end_mark.index - 1
                doc.edit(close, close, [f", 'on': {_dumped(on)}"])
            else:
                below = doc.start(spans[at][1] + 1)
                line = f"{' ' * _Item(doc, node, spans[at], {}).column}'on': {_dumped(on)}"
                doc.edit(below, below, [line + doc.newline])

    def _lay_devices(self, doc: _Doc) -> None:
        """Add the devices at the end of the authored list."""
        column = doc.items(doc.root)[0] if doc.data else 0
        new = [
            {
                "id": device,
                "description": f"Holds {', '.join(held)}, which no layer places on a device "
                "or place.",
            }
            for device, held in self.devices.items()
        ]
        doc.expected = [*(doc.data or []), *new]
        lines = [f"{' ' * column}- {_dumped(record)}{doc.newline}" for record in new]
        doc.edit(len(doc.text), len(doc.text), [*lines])


def _with_above(spans: list[tuple[int, int]], at: int) -> tuple[int, int]:
    """The lines of an item and those between it and the item before."""
    return (spans[at - 1][1] + 1 if at else spans[at][0], spans[at][1])


def _indented(text: str, column: int, newline: str) -> str:
    return "".join(f"{' ' * column}{line}{newline}" for line in text.splitlines())
