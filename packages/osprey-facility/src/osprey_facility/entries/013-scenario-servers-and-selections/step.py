"""State the channels a scenario silences or stills by address, and drop ``start: false``.

A scenario stopped a simulated server with ``stopped_servers`` and could select
the readings under ``still`` by the model that computes them. It now names
channels, never a server or a model:

* a stopped ``sim-<model>`` becomes every channel the model's wiring names,
  ``also`` included, and a stopped ``sim-texture`` every channel no simulated
  model wires, by address under ``channel_faults.unreachable``. A server stays
  when the facility has no such model, when it serves no channel, or when a
  channel of it stands under another fault word;
* a selection by ``model`` under ``still``, alone or beside ``signal``,
  ``group`` or ``place``, becomes the float channels it selected, by address. It
  stays when it states ``engine_role`` or ``plane``, which the engine knows,
  when it selects nothing, and when a channel's place decides and the lattice
  deck can set that place (:meth:`_Facility._inside`);
* ``start: false``, which starts nothing, is deleted.

Every model counts as simulated. What stays is for a person, and so is every
server and selection while one of the facility files read here cannot be read.
A link that leads nowhere, a directory and a value of the wrong shape cannot.

The addresses are sorted, and one the list holds already is not repeated. Each
of the three is written on its own: a list it changes is written in block style,
the comments of a line it drops above what replaces it. The result is parsed
and compared with what the change means, comments included, and a change that
differs is not made. A scenario that is a symbolic link, lies under one or lies
in another git repository is left as it is.
"""

from __future__ import annotations

import os
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_SCENARIOS = "simulation/scenarios"
_MODELS = "simulation/models.yaml"
_FIXES = "provenance/fixes.yaml"
_NULL_TAG = "tag:yaml.org,2002:null"
_SERVERS = "stopped_servers"
_FAULTS = "channel_faults"
_UNREACHABLE = "unreachable"
_STILL = "still"
_START = "start"
_MODEL = "model"
#: The keys of a selection the facility's own files answer.
_FACETS = {_MODEL, "place", "group", "signal"}
#: The server of a model was named ``sim-<model>``; the server ``sim-texture`` held
#: every channel no simulated model wires.
_PREFIX = "sim-"
_TEXTURE = "texture"
_FLOAT = "float"
#: The lists of a wiring record that name channels.
_NAMES = ("address", "device", "element", "id", "name", "place", "signal")
_SIDES = ("sum", "inputs", "reads")
_STEP = 2


class _Left(Exception):
    """The file holds a form the step does not rewrite; it is left as it is."""


def plan(root: Path) -> dict[str, bytes | None]:
    changes: dict[str, bytes | None] = {}
    facility: _Facility | None = None
    for path in sorted((root / _SCENARIOS).glob("*.yaml")):
        if not path.is_file() or not _own(path, root):
            continue
        try:
            text = path.read_bytes().decode("utf-8")
            document = _load(text)
        except (OSError, RecursionError, *_UNREADABLE):
            continue
        if not isinstance(document, dict) or not document.keys() & {_SERVERS, _STILL, _START}:
            continue
        if facility is None:
            facility = _Facility(root)
        rewritten = _rewrite(text, facility)
        if rewritten != text:
            changes[path.relative_to(root).as_posix()] = rewritten.encode("utf-8")
    return changes


def _rewrite(text: str, facility: _Facility) -> str:
    newline = "\r\n" if "\r\n" in text else "\n"
    ended = text.endswith("\n")
    work = text if ended else text + newline
    edits = (partial(_stop_servers, facility), partial(_still_readings, facility), _drop_mark)
    for edit in edits:
        try:
            work = edit(work, newline)
        except (_Left, yaml.YAMLError, ValueError, OverflowError, RecursionError):
            # The last: a block that holds itself has no end to compare.
            continue
    return work if ended else work.removesuffix(newline)


def _own(path: Path, root: Path) -> bool:
    """Whether *path* is reached through no link and through no other git repository."""
    return not any(
        step.is_symlink() or os.path.lexists(step / ".git") for step in _steps(path, root)
    )


def _steps(path: Path, root: Path) -> list[Path]:
    """Every directory below *root* on the way to *path*, then *path*."""
    parts = path.relative_to(root).parts
    return [root.joinpath(*parts[:depth]) for depth in range(1, len(parts) + 1)]


def _leads_nowhere(path: Path) -> bool:
    return path.is_symlink() and not os.path.exists(path)


class _Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):  # type: ignore[misc]
    """A safe loader that reads only ``true`` and ``false`` as booleans, so ``on`` is a word."""


_BOOL = "tag:yaml.org,2002:bool"
_Loader.yaml_implicit_resolvers = {
    first: [(tag, pattern) for tag, pattern in resolvers if tag != _BOOL]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    _BOOL, re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)


def _load(text: str) -> Any:
    return yaml.load(text, Loader=_Loader)


# -- the facility ---------------------------------------------------------------


class _Facility:
    """What a server served and a selection selected, of the source records, the fixes applied.

    Where two layers state one field, the first is taken; the build refuses a
    tree whose layers disagree without a fix.
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        #: Whether every file read here loads and has the shape its records are read by.
        self.reads = True
        self.channels = self._keyed("channels")
        self.devices = self._keyed("devices")
        self.places = self._keyed("places")
        #: Each group's members, those of every layer that states it.
        self.groups: dict[str, set[str]] = defaultdict(set)
        for row in self._rows("records/groups.yaml", "groups"):
            if isinstance(row.get("id"), str):
                self.groups[row["id"]] |= self._members(row)
        self.models: dict[str, dict] = {}
        #: Each model's wiring records, by address in the form that has one per address.
        self.wiring: dict[str, dict[Any, dict]] = defaultdict(dict)
        #: The models a fix changes in a way not read here.
        self.unsure: set[str] = set()
        for model in self._rows(_MODELS, "models"):
            self._add_model(model)
        self._apply_fixes()
        self._index()

    def _read(self, rel: str | Path) -> Any:
        """What the file *rel* holds; ``None`` for a file that is not there."""
        path = self._root / rel
        try:
            return _load(path.read_bytes().decode("utf-8"))
        except FileNotFoundError:
            # A link that leads nowhere is a file nobody can read, not a missing one.
            if any(_leads_nowhere(step) for step in _steps(path, self._root)):
                self.reads = False
        except (OSError, RecursionError, *_UNREADABLE):
            self.reads = False
        return None

    def _listed(self, value: Any) -> list[dict]:
        """The records of a list; a value of another shape is not read."""
        if value is None or _is_records(value):
            return value or []
        self.reads = False
        return []

    def _mapping(self, value: Any) -> dict:
        """A mapping; a value of another shape is not read."""
        if value is None or _is_record(value):
            return value or {}
        self.reads = False
        return {}

    def _layers(self) -> list[Path]:
        """The imported layers, a link that leads nowhere included, an editor's lock file not."""
        found = self._root / "imported"
        try:
            inside = sorted(found.iterdir())
        except OSError:
            self.reads = self.reads and not os.path.lexists(found)
            return []
        return [
            path
            for path in inside
            if path.is_dir() or (_leads_nowhere(path) and not path.name.startswith("."))
        ]

    def _rows(self, own: str, name: str) -> Iterator[dict]:
        """The records of the facility's own file, then of each imported layer's."""
        yield from self._listed(self._read(own))
        for layer in self._layers():
            rel = (layer / f"{name}.yaml").relative_to(self._root)
            yield from self._listed(self._read(rel))

    def _keyed(self, name: str) -> dict[str, dict]:
        found: dict[str, dict] = {}
        for row in self._rows(f"records/{name}.yaml", name):
            if isinstance(row.get("id"), str):
                found[row["id"]] = {**row, **found.get(row["id"], {})}
        return found

    def _members(self, group: dict) -> set[str]:
        members = group.get("members")
        if members is not None and not isinstance(members, list):
            self.reads = False
            return set()
        return {str(member) for member in members or ()}

    def _add_model(self, model: dict) -> None:
        name = model.get("name")
        if not isinstance(name, str):
            self.reads = False
            return
        self.models[name] = {**model, **self.models.get(name, {})}
        for record in self._listed(model.get("wiring")):
            self._add_wiring(name, record)

    def _add_wiring(self, model: str, record: dict) -> None:
        held = self.wiring[model]
        key = record.get("address")
        key = key if isinstance(key, str) else len(held)
        held[key] = {**record, **held.get(key, {})}

    def _apply_fixes(self) -> None:
        fixes = self._listed(self._mapping(self._read(_FIXES)).get("fixes") or None)
        if not all(isinstance(fix.get(key), str) for fix in fixes for key in ("op", "kind", "id")):
            self.reads = False
            return
        for op in ("add", "set", "drop"):
            for fix in fixes:
                if fix.get("op") == op:
                    fields = fix.get("fields" if op == "set" else "record")
                    self._apply(op, fix["kind"], fix["id"], self._mapping(fields))

    def _apply(self, op: str, kind: str, rid: str, fields: dict) -> None:
        if kind == "wiring":
            model, _slash, address = rid.partition("/")
            held = self.wiring[model]
            if op == "add" and fields.get("address") == address:
                held[address] = fields
            elif address not in held:
                # The id of a record that lists its channels names no address.
                self.unsure.add(model)
            elif op == "set":
                held[address] = {**held[address], **fields}
            else:
                del held[address]
        elif kind == "model":
            if op == "add":
                self._add_model({**fields, "name": rid})
            elif op == "set":
                self.models[rid] = {**self.models.get(rid, {}), **fields}
            else:
                self.models.pop(rid, None)
                self.wiring.pop(rid, None)
        elif kind == "group":
            if op == "drop":
                self.groups.pop(rid, None)
            elif op == "add" or "members" in fields:
                self.groups[rid] = self._members(fields)
        else:
            records = {
                "channel": self.channels,
                "device": self.devices,
                "place": self.places,
            }.get(kind)
            if records is None:
                return
            if op == "drop":
                records.pop(rid, None)
                if kind == "channel":
                    for wiring in self.wiring.values():
                        wiring.pop(rid, None)
            else:
                records[rid] = {**records.get(rid, {}), **fields}

    def _index(self) -> None:
        records = (record for held in self.wiring.values() for record in held.values())
        self.reads = self.reads and all(map(_is_wiring, records))
        #: The simulated models that wire each address.
        self._owners: dict[str, set[str]] = defaultdict(set)
        #: The addresses each model's records state as their own, without ``also``.
        self._stated: dict[str, set[str]] = defaultdict(set)
        #: The models whose deck holds an element of each device.
        self._holders: dict[str, set[str]] = defaultdict(set)
        for name, model in self.models.items():
            simulated = model.get("engine") not in (None, _TEXTURE)
            for record in self.wiring.get(name, {}).values():
                addresses = list(_addresses(record))
                if simulated:
                    for address in addresses:
                        self._owners[address].add(name)
                self._stated[name].update(
                    entry["address"]
                    for entry in _wired(record)
                    if isinstance(entry.get("address"), str)
                )
                if "deck" not in model:
                    continue
                for _element, on in _elements(record, self._node(record, addresses)):
                    if (device := _word(on.get("device"))) is not None:
                        self._holders[device].add(name)
        #: The places a model's deck can put a device in.
        self._spans: dict[str, set[str]] = defaultdict(set)
        for place, record in self.places.items():
            span = record.get("span")
            for piece in _dicts(span if isinstance(span, list) else [span]):
                if isinstance(piece.get("model"), str):
                    self._spans[piece["model"]].add(place)

    def _on(self, address: str) -> dict:
        return _dict(self.channels.get(address, {}).get("on"))

    def _node(self, record: dict, addresses: list[str]) -> dict:
        """The device or place of a wiring record: its own, or the one its channels share."""
        own = record.get("on")
        if isinstance(own, dict):
            return own
        if "address" in record:
            return self._on(addresses[0]) if addresses else {}
        shared = [self._on(address) for address in addresses]
        return shared[0] if shared and all(on == shared[0] for on in shared) else {}

    def served(self, server: Any) -> list[str] | None:
        """The channels *server* served, sorted; ``None`` where the files do not decide them."""
        if not self.reads or not isinstance(server, str) or not server.startswith(_PREFIX):
            return None
        name = server.removeprefix(_PREFIX)
        if name == _TEXTURE:
            if self.unsure:
                return None
            return sorted(a for a in self.channels if not self._owners.get(a)) or None
        if name in self.unsure:
            return None
        found = sorted(a for a in self.channels if name in self._owners.get(a, ()))
        if any(self._owners[address] != {name} for address in found):
            return None
        return found or None

    def readings(self, selection: dict) -> list[str] | None:
        """The float channels a selection by model selects, sorted.

        ``None`` where the files do not decide them, and where there are none.
        """
        facets = {key: value for key, value in selection.items() if value is not None}
        if not self.reads or not all(isinstance(value, str) for value in facets.values()):
            return None
        model, place, group = facets.get(_MODEL), facets.get("place"), facets.get("group")
        if model not in self.models or model in self.unsure or not facets.keys() <= _FACETS:
            return None
        if place is not None and place not in self.places:
            return None
        if group is not None and group not in self.groups:
            return None
        found = []
        for address, channel in self.channels.items():
            on = _dict(channel.get("on"))
            device = _word(on.get("device"))
            models = self._models_of(device)
            if address not in self._stated[model] and model not in models:
                continue
            if len(models) > 1:
                return None
            if "signal" in facets and channel.get("signal") != facets["signal"]:
                continue
            if group is not None and device not in self.groups[group]:
                continue
            if channel.get("value_type") not in (None, _FLOAT):
                continue
            if place is not None:
                inside = self._inside(on, place)
                if inside is None:
                    return None
                if not inside:
                    continue
            found.append(address)
        return sorted(found) or None

    def _models_of(self, device: str | None) -> set[str]:
        """The model a device lies in: the one it states, else the one that wires an element of it."""
        if device is None or device not in self.devices:
            return set()
        stated = _word(self.devices[device].get(_MODEL))
        return self._holders.get(device, set()) if stated is None else {stated}

    def _inside(self, on: dict, place: str) -> bool | None:
        """Whether a channel lies at *place* or under it; ``None`` where only the deck tells.

        The build puts a device that states no place in the span that holds it,
        and moves one that states a place into a span under it.
        """
        device = _word(on.get("device"))
        if device is None:
            stated = _word(on.get("place"))
            return stated is not None and _at_or_under(stated, place)
        stated = _word(self.devices.get(device, {}).get("place"))
        if stated is None:
            return None
        if _at_or_under(stated, place):
            return True
        spans = {span for model in self._models_of(device) for span in self._spans[model]}
        if any(_at_or_under(span, stated) and _at_or_under(span, place) for span in spans):
            return None
        return False


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _dicts(value: Any) -> list[dict]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _is_records(value: Any) -> bool:
    return isinstance(value, list) and all(map(_is_record, value))


def _is_record(value: Any) -> bool:
    """Whether *value* is a mapping whose names, its node's included, are words."""
    if not isinstance(value, dict):
        return False
    node = {} if value.get("on") is None else value["on"]
    return isinstance(node, dict) and not any(
        isinstance(stated.get(name), dict | list) for stated in (value, node) for name in _NAMES
    )


def _is_wiring(record: dict) -> bool:
    """Whether every list a wiring record states is one, and every address text."""
    sides = [record[side] for side in (*_SIDES, "slices") if record.get(side) is not None]
    if not all(map(_is_records, sides)):
        return False
    addresses: list[Any] = []
    for entry in (record, *(entry for side in _SIDES for entry in record.get(side) or ())):
        also = [] if entry.get("also") is None else entry["also"]
        if not isinstance(also, list):
            return False
        addresses.extend([entry.get("address", ""), *also])
    return all(isinstance(address, str) for address in addresses)


def _word(value: Any) -> str | None:
    """A name as text; ``None`` for a value that is no name."""
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        return None
    return str(value)


def _at_or_under(place: str, named: str) -> bool:
    return place == named or place.startswith(f"{named}/")


def _wired(record: dict) -> Iterator[dict]:
    """A wiring record, and each entry it lists its channels in."""
    yield record
    for side in _SIDES:
        yield from _dicts(record.get(side))


def _addresses(record: dict) -> Iterator[str]:
    """Every address a wiring record names, its own first."""
    for entry in _wired(record):
        also = entry.get("also")
        for address in [entry.get("address"), *(also if isinstance(also, list) else ())]:
            if isinstance(address, str):
                yield address


def _elements(record: dict, node: dict) -> Iterator[tuple[str, dict]]:
    """Each element a wiring record names, with the node it belongs to."""
    if (element := _word(record.get("element"))) is not None:
        yield element, node
    for piece in _dicts(record.get("slices")):
        if (element := _word(piece.get("element"))) is not None:
            yield element, {"device": piece["device"]} if "device" in piece else node


# -- the text -------------------------------------------------------------------


@dataclass
class _Pair:
    """One ``key: value`` of a mapping."""

    key: yaml.ScalarNode
    value: yaml.Node

    @property
    def start(self) -> int:
        return self.key.start_mark.index

    @property
    def end(self) -> int:
        """Where the last character of the pair's content ends."""
        return _content_end(self.value) or self.key.end_mark.index


class _Text:
    """A scenario's text with its nodes, its lines and its comments."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.starts = [0, *(match.end() for match in re.finditer(r"\n", text))]
        node = yaml.compose(text, Loader=yaml.SafeLoader)
        if not isinstance(node, yaml.MappingNode) or node.flow_style:
            raise _Left
        self.top = _pairs(node)
        self.comments = _comments(text, node)

    def line(self, index: int) -> int:
        """The number of the line holding *index*."""
        return bisect_right(self.starts, index) - 1

    def lines(self, first: int, last: int) -> list[str]:
        """Lines *first* up to but not including *last*, each with its ending."""
        return [
            self.text[self.starts[n] : self.starts[n + 1]]
            for n in range(first, min(last, len(self.starts) - 1))
        ]

    def column(self, pair: _Pair) -> int:
        """The indentation of a pair that opens its own line."""
        begin = self.starts[self.line(pair.start)]
        if self.text[begin : pair.start].strip(" "):
            raise _Left
        return pair.start - begin

    def block(self, name: str) -> _Pair | None:
        """The top-level pair *name*, refused when it uses an anchor, alias or tag."""
        pair = next((p for p in self.top if p.key.value == name), None)
        if pair is None:
            return None
        self.column(pair)
        for token in yaml.scan(self.text, Loader=yaml.SafeLoader):
            if (
                isinstance(token, yaml.AnchorToken | yaml.AliasToken | yaml.TagToken)
                and pair.start <= token.start_mark.index < pair.end
            ):
                raise _Left
        return pair

    def comments_in(self, first: int, last: int) -> list[str]:
        """The comments of lines *first* to *last*, in their order."""
        return [body for at, body in self.comments if first <= self.line(at) <= last]

    def items(self, pair: _Pair) -> tuple[int, list[tuple[int, int]]]:
        """The dash column of the block list *pair* holds, and each item's first and last line."""
        if not isinstance(pair.value, yaml.SequenceNode) or _is_flow(pair.value):
            raise _Left
        column = pair.value.start_mark.column
        spans = []
        for item in pair.value.value:
            first = self.line(item.start_mark.index)
            if self.text[self.starts[first] : item.start_mark.index].rstrip(" ") != (
                " " * column + "-"
            ):
                raise _Left
            spans.append((first, self.line((_content_end(item) or item.start_mark.index) - 1)))
        return column, spans

    def replaced(self, by: dict[tuple[int, int], list[str]]) -> str:
        """The text with each range of lines *by* names, first and last, replaced."""
        out: list[str] = []
        at = 0
        for (first, last), lines in sorted(by.items()):
            out += [*self.lines(at, first), *lines]
            at = last + 1
        return "".join([*out, *self.lines(at, len(self.starts))])


def _pairs(node: yaml.Node) -> list[_Pair]:
    """The pairs of a mapping whose keys are distinct scalars; an empty value has none."""
    if isinstance(node, yaml.ScalarNode) and node.tag == _NULL_TAG:
        return []
    if not isinstance(node, yaml.MappingNode):
        raise _Left
    pairs = []
    for key, value in node.value:
        if not isinstance(key, yaml.ScalarNode):
            raise _Left
        pairs.append(_Pair(key, value))
    if len({(pair.key.tag, pair.key.value) for pair in pairs}) != len(pairs):
        raise _Left
    return pairs


def _content_end(node: yaml.Node, inside: tuple[int, ...] = ()) -> int:
    """Where *node*'s content ends; a block collection's own end mark is the next token's.

    A block that holds itself, one of those *inside* names by id, is refused.
    """
    if id(node) in inside:
        raise _Left
    if isinstance(node, yaml.ScalarNode):
        if node.style in ("|", ">"):
            raise _Left
        return node.end_mark.index if node.end_mark.index > node.start_mark.index else 0
    if isinstance(node, yaml.CollectionNode) and node.flow_style:
        return node.end_mark.index
    inside = (*inside, id(node))
    last = node.value[-1]
    if isinstance(last, tuple):
        return _content_end(last[1], inside) or last[0].end_mark.index
    return _content_end(last, inside) or node.start_mark.index + 1


def _comments(text: str, node: yaml.Node) -> list[tuple[int, str]]:
    """Every comment as ``(index, text)``: a ``#`` after white space, outside every scalar."""
    spans: list[tuple[int, int]] = []
    pending = [node]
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


def _comment_texts(text: str) -> Counter[str]:
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    if node is None:
        return Counter(line.strip() for line in text.splitlines() if line.strip().startswith("#"))
    return Counter(body for _, body in _comments(text, node))


# -- flow style to block style --------------------------------------------------


def _in_block_style(text: str, name: str, opened: set[tuple[str, ...]], newline: str) -> str:
    """*text* with top-level block *name*, and each block under it *opened* names, in block style.

    A name in *opened* is the block's keys from the top; the block is a mapping
    or a list. Values below are kept as they are written. Text already in block
    style is returned unchanged.
    """
    source = _Text(text)
    top = source.block(name)
    if top is None:
        return text

    def flows(pair: _Pair, path: tuple[str, ...]) -> bool:
        return path in opened and (
            _is_flow(pair.value)
            or any(flows(p, (*path, p.key.value)) for p in _pairs_or_none(pair.value))
        )

    if not flows(top, (name,)):
        return text

    first, last = source.line(top.start), source.line(top.end - 1)
    comments = [(at, body) for at, body in source.comments if first <= source.line(at) <= last]
    # Each written line as (indent, text); a kept value also spans source lines.
    out: list[tuple[int, str]] = []
    # Where each written item ended in the source, to give a comment its line.
    ends: list[tuple[int, int]] = []

    def write(pair: _Pair, indent: int, path: tuple[str, ...]) -> None:
        place(pair.start)
        key = text[pair.key.start_mark.index : pair.key.end_mark.index]
        if path in opened and (_is_flow(pair.value) or _pairs_or_none(pair.value)):
            out.append((indent, f"{key}:"))
            ends.append((pair.value.start_mark.index, len(out) - 1))
            if isinstance(pair.value, yaml.SequenceNode):
                for item in pair.value.value:
                    begin = item.start_mark.index
                    place(begin)
                    keep(indent + _STEP, "- ", begin, _content_end(item) or begin)
                return
            for child in _pairs(pair.value):
                write(child, indent + _STEP, (*path, child.key.value))
            return
        if not _content_end(pair.value):
            out.append((indent, f"{key}:"))
            ends.append((pair.end, len(out) - 1))
            return
        colon = text.find(":", pair.key.end_mark.index, pair.end)
        if colon < 0 or text[pair.key.end_mark.index : colon].strip():
            raise _Left
        keep(indent, f"{key}: ", colon + 1, pair.end)

    def keep(indent: int, opening: str, begin: int, end: int) -> None:
        """Write a value as the source does, after *opening*, its comments with it."""
        comments[:] = [(at, body) for at, body in comments if not begin <= at < end]
        head, *rest = text[begin:end].splitlines() or [""]
        out.append((indent, f"{opening}{head.strip()}".rstrip()))
        filled = [len(line) - len(line.lstrip(" ")) for line in rest if line.strip()]
        shift = indent + _STEP - min(filled, default=0)
        out.extend(
            (len(line) - len(line.lstrip(" ")) + shift, line.strip()) if line.strip() else (0, "")
            for line in rest
        )
        ends.append((end, len(out) - 1))

    def place(upto: int) -> None:
        """Write the comments that come before source index *upto*."""
        while comments and comments[0][0] < upto:
            at, body = comments.pop(0)
            before = [end for end in ends if end[0] <= at]
            if before and source.line(before[-1][0]) == source.line(at):
                number = before[-1][1]
                out[number] = (out[number][0], f"{out[number][1]}  {body}")
            else:
                out.append((max(out[-1][0], _STEP) if out else 0, body))

    write(top, 0, (name,))
    place(len(text))
    written = [(" " * indent + line).rstrip() + newline for indent, line in out]
    return "".join([*source.lines(0, first), *written, *source.lines(last + 1, len(source.starts))])


def _is_flow(node: yaml.Node) -> bool:
    return isinstance(node, yaml.CollectionNode) and bool(node.flow_style)


def _pairs_or_none(node: yaml.Node) -> list[_Pair]:
    return _pairs(node) if isinstance(node, yaml.MappingNode) else []


# -- the three changes ----------------------------------------------------------


def _checked(before: str, after: str, expected: dict) -> str:
    """*after*, once it says *expected* and holds every comment of *before*."""
    if (_load(after) or {}) != expected or _comment_texts(before) != _comment_texts(after):
        raise _Left
    return after


def _stop_servers(facility: _Facility, text: str, newline: str) -> str:
    """The channels of each stopped server under ``channel_faults.unreachable``."""
    document = _load(text) or {}
    stopped, faults = document.get(_SERVERS), document.get(_FAULTS)
    stopped, faults = [] if stopped is None else stopped, {} if faults is None else faults
    if _SERVERS not in document or not isinstance(stopped, list) or not isinstance(faults, dict):
        return text
    listed = faults.get(_UNREACHABLE)
    listed = [] if listed is None else listed
    others = [entries for word, entries in faults.items() if word != _UNREACHABLE]
    if not all(isinstance(entries, list) for entries in (listed, *others)):
        raise _Left
    # A channel stands under one word only; what a selection holds is not known here.
    elsewhere = [entry for entries in others for entry in entries]
    decided = all(isinstance(entry, str) for entry in elsewhere)
    kept: list[Any] = []
    gone: list[int] = []
    added: list[str] = []
    held = {entry for entry in listed if isinstance(entry, str)}
    for number, server in enumerate(stopped):
        served = facility.served(server) if decided else None
        if served is None or not set(served).isdisjoint(elsewhere):
            kept.append(server)
            continue
        gone.append(number)
        added += [address for address in served if address not in held]
        held.update(served)
    if stopped and not gone:
        return text

    expected = {key: value for key, value in document.items() if key != _SERVERS}
    if kept:
        expected[_SERVERS] = kept
    if added:
        expected[_FAULTS] = {**faults, _UNREACHABLE: [*listed, *added]}

    source = _Text(_in_block_style(text, _SERVERS, {(_SERVERS,)}, newline))
    pair = source.block(_SERVERS)
    if pair is None:
        raise _Left
    header = source.line(pair.start)
    last = _with_comments_below(source, source.line(pair.end - 1), len(source.starts) - 1, 1)
    column, ranges = 0, [(header, last)]
    if kept:
        column, spans = source.items(pair)
        begins = [header + 1, *(end + 1 for _first, end in spans)]
        ranges = [(begins[number], spans[number][1]) for number in gone]
    carried = [body for first, end in ranges for body in source.comments_in(first, end)]
    lines = [*carried, *(f"- {_key_text(address)}" for address in added)]
    replaced: dict[tuple[int, int], list[str]] = {span: [] for span in ranges}
    if not added:
        replaced[ranges[0]] = [" " * column + body + newline for body in carried]
    elif _FAULTS not in document:
        block = [f"{_FAULTS}:", f"  {_UNREACHABLE}:", *(f"    {line}" for line in lines)]
        at = (last + 1, last) if kept else ranges[0]
        replaced[at] = [line + newline for line in block]
    after = source.replaced(replaced)
    if added and _FAULTS in document:
        after = _faulted(after, lines, newline)
    return _checked(text, after, expected)


def _faulted(text: str, lines: list[str], newline: str) -> str:
    """*text* with *lines* at the end of the list ``channel_faults.unreachable``."""
    opened = {(_FAULTS,), (_FAULTS, _UNREACHABLE)}
    source = _Text(_in_block_style(text, _FAULTS, opened, newline))
    faults = source.block(_FAULTS)
    if faults is None:
        raise _Left
    words = _pairs(faults.value)
    unreachable = next((pair for pair in words if pair.key.value == _UNREACHABLE), None)
    if unreachable is not None and isinstance(unreachable.value, yaml.SequenceNode):
        column, spans = source.items(unreachable)
        last = spans[-1][1]
    elif unreachable is not None:
        column, last = source.column(unreachable) + _STEP, source.line(unreachable.end - 1)
    else:
        column = source.column(words[0]) if words else _STEP
        last = _with_comments_below(
            source, source.line(faults.end - 1), len(source.starts) - 1, column
        )
        lines = [f"{_UNREACHABLE}:", *(" " * _STEP + line for line in lines)]
    last = _with_comments_below(source, last, len(source.starts) - 1, column)
    return source.replaced({(last + 1, last): [" " * column + line + newline for line in lines]})


def _still_readings(facility: _Facility, text: str, newline: str) -> str:
    """The readings of each selection by model under ``still``."""
    document = _load(text) or {}
    still = document.get(_STILL)
    if not isinstance(still, list):
        return text
    listed: list[Any] = []
    stated = {entry for entry in still if isinstance(entry, str)}
    found: dict[int, list[str]] = {}
    for number, entry in enumerate(still):
        by_model = isinstance(entry, dict) and entry.get(_MODEL) is not None
        readings = facility.readings(entry) if by_model else None
        if readings is None:
            listed.append(entry)
            continue
        found[number] = [address for address in readings if address not in stated]
        stated.update(readings)
        listed += found[number]
    if not found:
        return text

    source = _Text(_in_block_style(text, _STILL, {(_STILL,)}, newline))
    pair = source.block(_STILL)
    if pair is None:
        raise _Left
    column, spans = source.items(pair)
    replaced = {}
    for number, addresses in found.items():
        lines = source.comments_in(*spans[number])
        lines += [f"- {_key_text(address)}" for address in addresses]
        replaced[spans[number]] = [" " * column + line + newline for line in lines]
    return _checked(text, source.replaced(replaced), {**document, _STILL: listed})


def _drop_mark(text: str, newline: str) -> str:
    """No ``start: false``; the comment of its line stays on a line of its own."""
    document = _load(text) or {}
    if document.get(_START) is not False:
        return text
    source = _Text(text)
    pair = source.block(_START)
    if pair is None:
        raise _Left
    span = (source.line(pair.start), source.line(pair.end - 1))
    after = source.replaced({span: [body + newline for body in source.comments_in(*span)]})
    return _checked(text, after, {key: held for key, held in document.items() if key != _START})


def _with_comments_below(source: _Text, last: int, bound: int, indent: int) -> int:
    """The last of the comment lines directly under *last* that sit at least *indent* deep."""
    for number in range(last + 1, bound):
        [line] = source.lines(number, number + 1) or [""]
        if not line.lstrip(" ").startswith("#") or len(line) - len(line.lstrip(" ")) < indent:
            break
        last = number
    return last


def _key_text(key: str) -> str:
    """*key* as YAML writes it, plain where a plain scalar says the same."""
    if re.fullmatch(r"[A-Za-z][\w./-]*(?::[\w./-]+)*", key) and _load(key) == key:
        return key
    return "'" + key.replace("'", "''") + "'"
