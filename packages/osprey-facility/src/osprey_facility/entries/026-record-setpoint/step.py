"""State the own setpoint of each wiring record of several inputs.

A record of one input has that channel for its setpoint. A record of several says
which one is, as ``setpoint``, or ``null`` when it is set from its inputs alone. Until
now the first input was the setpoint where it had weight 1 and no earlier record of
the model had it, and the record had none otherwise. The step writes the key with
what each record had, so that the simulator serves the same channels.

The inputs count as the layers and the fixes leave them. The key goes where they are
stated: in the fix that states them, else in the file that states the most of them, on
a line after ``inputs``. The new text has to parse to exactly the document with the key.

``record-setpoint-by-hand`` lists what stays: a record whose setpoint another record of
the model has for its own, and one in a linked file, in another git repository, in a
block an anchor or a merge shares, or in a layout the key cannot be added to. While a
file the answer depends on cannot be read, all stay.
"""

from __future__ import annotations

import copy
import os
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError, RecursionError)

_CHANNELS = "records/channels.yaml"
_MODELS = "simulation/models.yaml"
_FIXES = "provenance/fixes.yaml"
_IMPORTED = "imported"
_SIDES = ("inputs", "reads")

_Path = tuple[Any, ...]


def plan(root: Path) -> dict[str, bytes | None]:
    tree = _Tree(root)
    if tree.unread:
        return {}
    wanted: dict[str, tuple[_Doc, list[_Unstated]]] = {}
    for record in _unstated(tree):
        if record.rival is None and record.doc.own:
            wanted.setdefault(record.doc.rel, (record.doc, []))[1].append(record)
    changes: dict[str, bytes | None] = {}
    for rel, (doc, records) in wanted.items():
        try:
            text = _Text(doc.text)
        except _UNREADABLE:
            continue
        found = [(record, text.after_inputs(record.path, record.address)) for record in records]
        edits = _that_hold(doc, text, [(record, edit) for record, edit in found if edit])
        if edits:
            changes[rel] = text.edited([edit for _record, edit in edits]).encode("utf-8")
    return changes


def _that_hold(doc: _Doc, text: _Text, edits: list[_Edit]) -> list[_Edit]:
    """The edits after which the text states what *doc* states and the key, and nothing else."""
    if not edits or _hold(doc, text, edits):
        return edits
    half = len(edits) // 2
    if not half:
        return []
    kept = _that_hold(doc, text, edits[:half]) + _that_hold(doc, text, edits[half:])
    return kept if _hold(doc, text, kept) else []


def _hold(doc: _Doc, text: _Text, edits: list[_Edit]) -> bool:
    wanted = copy.deepcopy(doc.data)
    for record, _edit in edits:
        held = wanted
        for step in record.path:
            held = held[step]
        held["setpoint"] = record.address
    try:
        new = yaml.load(text.edited([edit for _record, edit in edits]), Loader=_FastLoader)
    except _UNREADABLE:
        return False
    return bool(new == wanted)


# -- the records that lack the key ----------------------------------------------


class _Unstated(NamedTuple):
    """A record of several inputs that states no ``setpoint``."""

    record: str
    #: The channel it was written by until now, ``None`` for none.
    address: str | None
    #: Another record whose own setpoint that channel is.
    rival: str | None
    #: The file that states its inputs, and where in it.
    doc: _Doc
    path: _Path


#: A record, and where its key goes with the text of it.
_Edit = tuple[_Unstated, tuple[int, str]]


class _Source(NamedTuple):
    """What one place states of a wiring record."""

    doc: _Doc
    path: _Path
    fields: dict[Any, Any]


def _unstated(tree: _Tree) -> list[_Unstated]:
    """Each such record, by model and id."""
    found = []
    records = _records(tree)
    own: set[tuple[str, str]] = set()
    held: dict[str, str | None] = {}  # what each record that lacks the key had
    now: dict[tuple[str, str], list[str]] = {}  # the records a channel is the setpoint of
    # The build lists the records of a model by id, and the first one had the channel.
    for name in sorted(records):
        model = name.partition("/")[0]
        inputs, stated, setpoint = _inputs(records[name])
        if not inputs:
            continue
        several = len(inputs) > 1
        first = setpoint if several and stated else next(iter(inputs))
        address = first if first in inputs and _is_one(inputs[first]) else None
        if address is not None and (stated or not several):
            now.setdefault((model, address), []).append(name)
        if address is not None and (model, address) in own:
            address = None
        if address is not None:
            own.add((model, address))
        if several and not stated:
            held[name] = address
    for name, address in held.items():
        rivals = now.get((name.partition("/")[0], str(address)), [])
        doc, path = _place(records[name])
        rival = rivals[0] if address is not None and rivals else None
        found.append(_Unstated(name, address, rival, doc, path))
    return found


def _is_one(weight: Any) -> bool:
    return weight is None or (not isinstance(weight, bool | str) and weight == 1)


def _inputs(sources: list[_Source]) -> tuple[dict[str, Any], bool, Any]:
    """The weight of each input in force, whether ``setpoint`` is stated, and as what."""
    inputs: dict[str, Any] = {}
    for source in _in_force(sources, "inputs"):  # each layer adds its channels to the record
        for entry in _items(source.fields.get("inputs")):
            inputs.setdefault(str(entry.get("address")), entry.get("weight"))
    stated = [
        source.fields["setpoint"]
        for source in _in_force(sources, "setpoint")
        if "setpoint" in source.fields
    ]
    return inputs, bool(stated), stated[0] if stated else None


def _in_force(sources: list[_Source], key: str) -> list[_Source]:
    """The sources whose *key* counts: the fix that sets it, else all that state the record."""
    fixes = [source for source in sources if source.path[-1] == "fields"]
    return [source for source in fixes if key in source.fields] or [
        source for source in sources if source not in fixes
    ]


def _place(sources: list[_Source]) -> tuple[_Doc, _Path]:
    """Where the key belongs: the fix that states the inputs, else the file that states the most."""
    # Of several that state as many, ``max`` takes the first: the hand-kept file.
    best = max(_in_force(sources, "inputs"), key=lambda s: len(s.fields.get("inputs") or []))
    return best.doc, best.path


def _records(tree: _Tree) -> dict[str, list[_Source]]:
    """What states each wiring record in force, by the id the build gives it."""
    nodes: dict[str, Any] = {}
    for doc in tree.channels:
        for channel in _items(doc.data):
            if channel.get("on") is not None:
                nodes.setdefault(str(channel.get("id")), channel["on"])
    fixes = [
        (doc, ("fixes", at), fix)
        for doc in tree.fixes
        for at, fix in enumerate((doc.data or {}).get("fixes") or [])
    ]
    for _doc, _path, fix in fixes:
        if fix.get("kind") == "channel" and "on" in _fixed(fix):
            nodes[str(fix.get("id"))] = _fixed(fix)["on"]

    models: list[tuple[str, _Doc, _Path, dict[Any, Any]]] = [
        (str(model.get("name")), doc, (at,), model)
        for doc in tree.models
        for at, model in enumerate(doc.data or [])
    ]
    models += [
        (str(fix.get("id")), doc, (*path, "record"), _fixed(fix))
        for doc, path, fix in fixes
        if _is(fix, "add", "model")
    ]
    records: dict[str, list[_Source]] = {}
    for model, doc, path, stated in models:
        for at, record in enumerate(stated.get("wiring") or []):
            source = _Source(doc, (*path, "wiring", at), record)
            records.setdefault(_record_id(model, record, nodes), []).append(source)
    for op, part in (("add", "record"), ("set", "fields")):
        for doc, path, fix in fixes:
            name = str(fix.get("id"))
            if _is(fix, op, "wiring") and (op == "add" or name in records):
                records.setdefault(name, []).append(_Source(doc, (*path, part), _fixed(fix)))

    gone = {
        kind: {str(fix.get("id")) for _doc, _path, fix in fixes if _is(fix, "drop", kind)}
        for kind in ("channel", "wiring", "model")
    }
    return {
        name: sources
        for name, sources in records.items()
        if name not in gone["wiring"]
        and name.partition("/")[0] not in gone["model"]
        and not {
            address
            for side in _SIDES
            for source in _in_force(sources, side)
            for address in _addresses({side: source.fields.get(side)})
        }
        <= gone["channel"]
    }


def _addresses(record: dict[Any, Any]) -> list[str]:
    return [str(entry.get("address")) for side in _SIDES for entry in _items(record.get(side))]


def _record_id(model: str, record: dict[Any, Any], nodes: dict[str, Any]) -> str:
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
    kind = fix.get("kind")
    return _states(fix, ("op", "kind", "id"), _is_value) and (
        kind not in judge
        or all(
            isinstance(fix.get(part), dict | None) and judge[str(kind)](fix.get(part) or {})
            for part in ("fields", "record")
        )
    )


def _is_model(model: dict[Any, Any]) -> bool:
    return _is_value(model.get("name")) and _all(model.get("wiring"), _is_wiring)


def _is_wiring(record: dict[Any, Any]) -> bool:
    return (
        _is_words(record.get("on"))
        and _is_words(record.get("engine"))
        and _is_value(record.get("element"))
        and _is_value(record.get("setpoint"))
        and isinstance(record.get("slices"), list | None)
        and all(
            _all(record.get(side), lambda entry: _states(entry, ("address", "weight"), _is_value))
            for side in _SIDES
        )
    )


def _is_channel(channel: dict[Any, Any]) -> bool:
    return _is_value(channel.get("id")) and _is_words(channel.get("on"))


def _states(record: dict[Any, Any], keys: Iterable[Any], fits: Callable[[Any], bool]) -> bool:
    return all(fits(record.get(key)) for key in keys)


def _all(value: Any, fits: Callable[[dict[Any, Any]], bool]) -> bool:
    """Whether *value* is a list of records that each fit, or nothing."""
    return value is None or (
        isinstance(value, list) and all(isinstance(item, dict) and fits(item) for item in value)
    )


def _is_value(value: Any) -> bool:
    return not isinstance(value, dict | list)


def _is_words(value: Any) -> bool:
    """Whether *value* is a mapping with one value for each word of a record's id, or nothing."""
    words = ("device", "place", "attribute", "index", "axis", "signal")
    return value is None or isinstance(value, dict) and _states(value, words, _is_value)


# -- the files ------------------------------------------------------------------


class _Tree:
    """The files of a facility that say what the inputs of a wiring record are."""

    def __init__(self, root: Path) -> None:
        #: The files that cannot be read, or do not hold what they are to hold.
        self.unread: list[str] = []
        layers = _layers(root)
        if layers is None:
            self.unread, layers = [_IMPORTED], []
        self.models = self._docs(root, [_MODELS, *(f"{_IMPORTED}/{x}/models.yaml" for x in layers)])
        self.channels = self._docs(
            root, [_CHANNELS, *(f"{_IMPORTED}/{x}/channels.yaml" for x in layers)]
        )
        self.fixes = self._docs(root, [_FIXES])

    def _docs(self, root: Path, rels: list[str]) -> list[_Doc]:
        docs = []
        for rel in rels:
            try:
                doc = _Doc(root, rel)
            except FileNotFoundError:
                if any(step.is_symlink() for step in _steps(root / rel, root)):
                    self.unread.append(rel)
            except (OSError, *_UNREADABLE):
                self.unread.append(rel)
            else:
                if _holds_itself(doc.data) or not _fits(rel, doc.data):
                    self.unread.append(rel)
                else:
                    docs.append(doc)
        return docs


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
        self.data: Any = yaml.load(self.text, Loader=_FastLoader)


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


# -- the text -------------------------------------------------------------------


class _Loader(yaml.SafeLoader):
    """A safe loader that reads only ``true`` and ``false`` as booleans, so ``on`` is a word.

    While it composes a text it notes where each value with characters of its own ends,
    and which blocks an alias stands for.
    """

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self.ends: list[int] = []
        self.shared: set[int] = set()

    def compose_node(self, parent: Any, index: Any) -> Any:
        event: Any = self.peek_event()
        end = event.end_mark.index
        node: Any = super().compose_node(parent, index)
        if isinstance(event, yaml.AliasEvent):
            self.shared.add(id(node))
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


def _written(address: str | None, *, flow: bool) -> str:
    """*address* as the value of a key, quoted where the text around it needs that."""
    if address is None:
        return "null"
    text = str(yaml.safe_dump(address, allow_unicode=True, width=float("inf"))).strip()
    text = text.removesuffix("...").strip()
    if flow and text[:1] not in ("'", '"') and re.search(r"[][{},]", text):
        return "'" + address.replace("'", "''") + "'"
    return text


class _Text:
    """The text of one file, into which a key is written."""

    def __init__(self, text: str) -> None:
        self.text = text
        # A tab between two values is refused by the Python scanner alone.
        self.loader = _Loader(text.replace("\t", " "))
        self.root = self.loader.get_single_node()
        self.ends = sorted(self.loader.ends)

    def after_inputs(self, path: _Path, address: str | None) -> tuple[int, str] | None:
        """Where the key goes in the record at *path*, and its text.

        ``None`` for a record another place shares, or that a merge brings in, or its inputs.
        """
        node: Any = self.root
        for step in path:
            if id(node) in self.loader.shared:
                return None
            node = node.value[step] if isinstance(step, int) else self._value(node, step)
            if node is None:
                return None
        keys = [key.value for key, _value in node.value]
        if id(node) in self.loader.shared or "inputs" not in keys:
            return None
        at = keys.index("inputs")
        start = node.value[at][0].start_mark.index
        if at + 1 < len(keys):
            limit = node.value[at + 1][0].start_mark.index
        else:
            limit = node.end_mark.index - (1 if node.flow_style else 0)
        end = self.ends[bisect_right(self.ends, limit) - 1]
        stated = f"setpoint: {_written(address, flow=bool(node.flow_style))}"
        if node.flow_style:
            return end, f", {stated}"
        column = start - self._line_start(start)
        line = self._line_after(end)
        while line < len(self.text) and self._comment_column(line) > column:
            line = self._next_line(line)
        ending = "\r\n" if "\r\n" in self.text[start : self._next_line(start)] else "\n"
        before = "" if self.text[:line].endswith("\n") else ending
        return line, f"{before}{' ' * column}{stated}{ending}"

    def edited(self, edits: list[tuple[int, str]]) -> str:
        text = self.text
        for at, new in sorted(edits, reverse=True):
            text = text[:at] + new + text[at:]
        return text

    def _value(self, node: Any, key: str) -> Any:
        return next((value for name, value in reversed(node.value) if name.value == key), None)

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
