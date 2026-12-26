"""Move each scenario error the facility's own files place from ``faults`` to ``errors``.

``faults`` keyed every error by model; ``errors`` keys it by where it sits, and
a start value is an override. An entry of ``faults.<model>`` is one target, a
channel, a lattice element or ``lattice``, spelled ``<target>: {<field>: ...}``
or ``<target>/<field>: ...``, and goes

* to ``errors.channels`` when it is a channel record the model wires. Its
  ``roll`` goes to ``errors.devices.<device>`` when exactly one device has that
  monitor as its only wired element. A negative ``cal_factor`` of a magnet
  supply becomes ``polarity: -1`` and the factor without its sign;
* to ``overrides`` when it is a bare value on a setpoint the model wires,
  unless ``limits.yaml`` locks the setpoint or ``overrides`` says otherwise;
* to ``errors.elements.<place>`` when the model's wiring or its
  ``error_elements`` name the element, and to ``errors.places.<place>`` for
  ``lattice``, under a place that leads to that model alone whatever place the
  lattice deck gives a device that states none (:meth:`_Facility.place_of`).

Everything else stays under ``faults`` for a person. A model left empty goes,
and so does ``faults``. While one of the facility files read here cannot be read,
nothing is decided from them. A link that leads nowhere, a directory and a value
of the wrong shape cannot.

An entry that keeps its fields moves as its own lines, comments included,
shifted to its new depth; any other is written on one line, its comments with
it. A key that stands at the new place without a value gives way to it. The
comments of a model that goes stay above its first entry that moved, or stand
where ``faults`` stood when none did. A block written in flow style is first
written out in block style. The result is parsed and compared with what the move
means, comments included, and a file where the two differ is left as it is. So is
a scenario that is a symbolic link, lies under one or lies in another git
repository.
"""

from __future__ import annotations

import copy
import os
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_SCENARIOS = "simulation/scenarios"
_MODELS = "simulation/models.yaml"
_LIMITS = "limits.yaml"
_FIXES = "provenance/fixes.yaml"
_NULL_TAG = "tag:yaml.org,2002:null"
_FAULTS = "faults"
_LATTICE = "lattice"
_ROLL = "roll"
_FACTOR = "cal_factor"
_POLARITY = "polarity"
#: The blocks of ``errors``, in the order a new one is written.
_BLOCKS = ("channels", "devices", "elements", "places")
#: The words a channel fault is stated with; one is no start value.
_WORDS = ("stuck", "frozen", "disconnected", "unreachable")
#: The element attributes whose supply can be wired the wrong way.
_SIGNED = ("PolynomB", "KickAngle")
_TEXTURE = "texture"
#: What a record or its node states as one word.
_NAMES = ("address", "device", "element", "id", "name", "place")
#: The lists of a wiring record that name channels.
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
            document = _load(text) if _FAULTS in text else None
        except (OSError, RecursionError, *_UNREADABLE):
            continue
        if not isinstance(document, dict) or _FAULTS not in document:
            continue
        if facility is None:
            facility = _Facility(root)
        try:
            rewritten = _rewrite(text, document, facility)
        except (_Left, yaml.YAMLError, ValueError, OverflowError, RecursionError):
            # The last: a block that holds itself has no end to compare.
            continue
        if rewritten != text:
            changes[path.relative_to(root).as_posix()] = rewritten.encode("utf-8")
    return changes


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
    """What deciding where an error sits reads of the source records, the fixes applied.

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
        self._claims = self._keyed("relations")
        self.models: dict[str, dict] = {}
        #: Each model's wiring records, by address in the form that has one per address.
        self.wiring: dict[str, dict[Any, dict]] = defaultdict(dict)
        #: The models a fix changes in a way not read here.
        self.unsure: set[str] = set()
        for model in self._rows(_MODELS, "models"):
            self._add_model(model)
        limits = self._mapping(self._read(_LIMITS))
        self.limits = {
            row["address"]: row
            for row in self._listed(limits.get("records"))
            if isinstance(row.get("address"), str)
        }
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
        else:
            records = {
                "channel": self.channels,
                "device": self.devices,
                "place": self.places,
                "relation": self._claims,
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
        self._owners: dict[str, set[str]] = defaultdict(set)
        self._records: dict[str, dict] = {}
        #: Each device's wired elements, and the devices of each element.
        self._holds: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self._devices_of: dict[tuple[str, str], set[str | None]] = defaultdict(set)
        nodes: dict[str, list[dict]] = {}
        for model, wiring in self.wiring.items():
            if self.models.get(model, {}).get("engine") in (None, _TEXTURE):
                continue
            nodes[model] = []
            lattice = False
            for record in wiring.values():
                addresses = list(_addresses(record))
                for address in addresses:
                    self._owners[address].add(model)
                    self._records.setdefault(address, record)
                    nodes[model].append(self._on(address))
                node = self._node(record, addresses)
                for element, on in _elements(record, node):
                    lattice = True
                    nodes[model].append(on)
                    device = _word(on.get("device"))
                    self._devices_of[(model, element)].add(device)
                    if device is not None:
                        self._holds[device].add((model, element))
            if not lattice:
                # A model that binds no element has no lattice to place.
                del nodes[model]
        self._spans: dict[str, set[str]] = defaultdict(set)
        for place, record in self.places.items():
            span = record.get("span")
            for piece in _dicts(span if isinstance(span, list) else [span]):
                if isinstance(piece.get("model"), str):
                    self._spans[piece["model"]].add(place)
        self._located: dict[str, set[str]] = defaultdict(set)
        for claim in self._claims.values():
            subject = _word(_dict(claim.get("subject")).get("device"))
            where = _word(_dict(claim.get("object")).get("place"))
            if claim.get("type") == "located_in" and subject is not None and where is not None:
                self._located[subject].add(where)
        #: Every place a channel or element of each model with a lattice may lie at.
        self._reach = {
            model: {place for on in found for place in self._possible(on)}
            for model, found in nodes.items()
        }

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

    def _possible(self, on: dict) -> set[str]:
        """The places a node may lie at.

        The build puts a device that states no place in the deepest span that
        holds it, or where a ``located_in`` claim says, and moves one that
        states a place into a span under it. Only the deck tells which span, so
        each of the spans of the device's models is one.
        """
        device = _word(on.get("device"))
        if device is None:
            place = _word(on.get("place"))
            return set() if place is None else {place}
        stated = _word(self.devices.get(device, {}).get("place"))
        spans = {place for model, _ in self._holds[device] for place in self._spans[model]}
        if stated is None:
            return spans | self._located[device]
        return {stated, *(place for place in spans if _at_or_under(place, stated))}

    def wires(self, model: str, address: str) -> bool:
        return self._owners.get(address) == {model} and model not in self.unsure

    def role(self, address: str) -> Any:
        return self.channels[address].get("role")

    def attribute(self, address: str) -> Any:
        """The element attribute the record that wires *address* drives or reads."""
        return _dict(self._records[address].get("engine")).get("attribute")

    def locks(self, address: str) -> bool:
        """Whether ``limits.yaml`` leaves the setpoint no value to take."""
        limit = self.limits.get(address)
        if limit is None:
            return False
        if self.channels[address].get("value_type") in (None, "float", "int"):
            edges = (limit.get("min_value"), limit.get("max_value"))
            return limit.get("writable") is False or None in edges
        return limit.get("writable") is not True

    def monitor_device(self, model: str, address: str) -> str | None:
        """The one device whose only wired element is the monitor *address* reads."""
        element = _word(self._records[address].get("element"))
        if element is None or self.role(address) == "setpoint":
            return None
        held = {(model, element)}
        found = [device for device, elements in self._holds.items() if elements == held]
        return found[0] if len(found) == 1 else None

    def has_element(self, model: str, element: str) -> bool:
        """Whether the wiring names *element*, or a settings block lists it to carry errors."""
        if (model, element) in self._devices_of:
            return True
        settings = _dict(self.models.get(model, {}).get("settings"))
        return any(
            _word(item.get("element")) == element
            for block in settings.values()
            for item in _dicts(_dict(block).get("error_elements"))
        )

    def place_of(self, model: str, element: str | None = None) -> str | None:
        """A place that leads to *model* alone: the element's stated one, else the lattice's."""
        if self.unsure or not self._reach.get(model):
            return None
        reach = sorted(self._reach[model])
        whole = os.path.commonpath(reach) if all(reach) else ""
        tries = [whole]
        if element is not None:
            stated = {
                _word(self.devices.get(device or "", {}).get("place"))
                for device in self._devices_of.get((model, element), ())
            }
            tries = [*(stated if len(stated) == 1 else ()), whole]
        for place in tries:
            if place in self.places and not any(
                _at_or_under(at, place)
                for other, places in self._reach.items()
                if other != model
                for at in places
            ):
                return place
        return None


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


def _addresses(record: dict) -> Iterator[str]:
    """Every address a wiring record names, its own first."""
    entries = [record]
    for side in _SIDES:
        entries.extend(_dicts(record.get(side)))
    for entry in entries:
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


# -- what moves -----------------------------------------------------------------


@dataclass
class _Put:
    """One entry of the new form: a location, and the fields or the start value there."""

    path: tuple[str, ...]
    key: str
    value: Any


@dataclass
class _Target:
    """One target of ``faults.<model>`` that moves, and the entries that state it."""

    model: str
    key: str
    sources: list[str] = field(default_factory=list)
    value: Any = None
    puts: list[_Put] = field(default_factory=list)


def _moving(document: dict, facility: _Facility) -> list[_Target]:
    """The targets that move, in file order, each with what it becomes."""
    if not facility.reads:
        return []
    moved: list[_Target] = []
    #: What the new form states by then, per location.
    stated: dict[tuple[str, ...], Any] = {}
    for model, block in document[_FAULTS].items():
        if not isinstance(model, str) or not isinstance(block, dict):
            continue
        for target in _targets(model, block, facility):
            puts = _puts(target, facility)
            if puts is None or not all(
                _free(put, document, stated.get((*put.path, put.key))) for put in puts
            ):
                continue
            for put in puts:
                where = (*put.path, put.key)
                if where not in stated and not _is_stated(put, document):
                    target.puts.append(put)
                stated[where] = put.value
            moved.append(target)
    return moved


def _targets(model: str, block: dict, facility: _Facility) -> Iterable[_Target]:
    """The targets of one model's entries; one with two values for a field is left out."""
    found: dict[str, _Target] = {}
    clash: set[str] = set()
    for source, value in block.items():
        if not isinstance(source, str) or value is None:
            continue
        key = source
        if not isinstance(value, dict) and source not in facility.channels:
            key, _slash, name = source.rpartition("/")
            if not key:
                continue
            value = {name: value}
        target = found.setdefault(key, _Target(model, key))
        target.sources.append(source)
        if target.value is None:
            target.value = value
        elif not isinstance(value, dict) or not isinstance(target.value, dict):
            # A start value beside an error: two statements, and only one could move whole.
            clash.add(key)
        elif any(target.value.get(name, held) != held for name, held in value.items()):
            clash.add(key)
        else:
            target.value = {**target.value, **value}
    return [target for key, target in found.items() if key not in clash]


def _puts(target: _Target, facility: _Facility) -> list[_Put] | None:
    """What a target becomes; ``None`` where the facility's files do not decide it."""
    model, key, fields = target.model, target.key, target.value
    if key in facility.channels:
        if not facility.wires(model, key):
            return None
        if not isinstance(fields, dict):
            word = isinstance(fields, str) and fields in _WORDS
            if word or facility.role(key) != "setpoint" or facility.locks(key):
                return None
            return [_Put(("overrides",), key, fields)]
        return _readout_or_supply(model, key, fields, facility)
    if key == _LATTICE:
        place = facility.place_of(model)
        return None if place is None else [_Put(("errors", "places"), place, fields)]
    if not facility.has_element(model, key):
        return None
    place = facility.place_of(model, key)
    return None if place is None else [_Put(("errors", "elements", place), key, fields)]


def _readout_or_supply(
    model: str, address: str, fields: dict, facility: _Facility
) -> list[_Put] | None:
    puts = []
    own = {name: value for name, value in fields.items() if name != _ROLL}
    if _ROLL in fields:
        device = facility.monitor_device(model, address)
        if device is None:
            return None
        puts.append(_Put(("errors", "devices"), device, {_ROLL: fields[_ROLL]}))
    factor = own.get(_FACTOR)
    if isinstance(factor, int | float) and not isinstance(factor, bool) and factor < 0:
        beside = "cal_offset" in own or _POLARITY in own
        if beside or facility.attribute(address) not in _SIGNED:
            return None
        del own[_FACTOR]
        own[_POLARITY] = -1
        if factor != -1:
            own[_FACTOR] = -factor
    if own or not puts:
        puts.insert(0, _Put(("errors", "channels"), address, own))
    return puts


def _held(put: _Put, document: dict) -> tuple[bool, Any]:
    """Whether the blocks on the way to a location are mappings, and what sits there."""
    block: Any = document
    for name in put.path:
        block = block.get(name)
        if block is None:
            return True, None
        if not isinstance(block, dict):
            return False, None
    return True, block.get(put.key)


def _free(put: _Put, document: dict, moved: Any) -> bool:
    """Whether a location is unstated, or an override or an error moved there says the same."""
    open_, held = _held(put, document)
    if held is not None and put.path != ("overrides",):
        return False
    return open_ and all(other is None or other == put.value for other in (held, moved))


def _is_stated(put: _Put, document: dict) -> bool:
    return _held(put, document)[1] is not None


def _gone(targets: list[_Target]) -> dict[str, set[str]]:
    """The entries that move, by the model they are stated under."""
    gone: dict[str, set[str]] = defaultdict(set)
    for target in targets:
        gone[target.model].update(target.sources)
    return gone


def _expected(document: dict, targets: list[_Target]) -> dict:
    """The document the rewritten text must parse to."""
    after = {key: copy.deepcopy(value) for key, value in document.items() if key != _FAULTS}
    gone = _gone(targets)
    faults: dict = {}
    for model, block in (document[_FAULTS] or {}).items():
        kept = block
        if isinstance(block, dict):
            kept = {key: value for key, value in block.items() if key not in gone.get(model, ())}
        if kept not in ({}, None):
            faults[model] = kept
    if faults:
        after[_FAULTS] = faults
    for put in (put for target in targets for put in target.puts):
        block = after
        for name in put.path:
            if block.get(name) is None:
                block[name] = {}
            block = block[name]
        block[put.key] = put.value
    return after


def _rewrite(text: str, document: dict, facility: _Facility) -> str:
    faults = document[_FAULTS]
    if faults is not None and not isinstance(faults, dict):
        raise _Left
    targets = _moving(document, facility) if faults else []
    gone = _gone(targets)
    emptied = [
        model
        for model, block in (faults or {}).items()
        if block is None or (isinstance(block, dict) and len(block) == len(gone.get(model, ())))
    ]
    if faults and not targets and not emptied:
        return text

    newline = "\r\n" if "\r\n" in text else "\n"
    ended = text.endswith("\n")
    work = text if ended else text + newline
    opened = {(_FAULTS,), *((_FAULTS, str(model)) for model in (*gone, *emptied))}
    for path in {put.path for target in targets for put in target.puts}:
        opened.update(path[:depth] for depth in range(1, len(path) + 1))
    for name in (_FAULTS, "errors", "overrides"):
        if (name,) in opened:
            work = _in_block_style(work, name, opened, newline)
    work = _move(work, targets, newline)
    if not ended:
        work = work.removesuffix(newline)

    after = _load(work)
    if (after if after is not None else {}) != _expected(document, targets):
        raise _Left
    if _comment_texts(text) != _comment_texts(work):
        raise _Left
    return work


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

    def comment_on(self, line: int) -> str:
        """The comment that ends *line*, ``""`` without one."""
        return next((body for at, body in self.comments if self.line(at) == line), "")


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


def _shifted(lines: list[str], by: int) -> list[str]:
    """*lines* indented *by* more spaces, or fewer; a blank line stays."""
    if by >= 0:
        return [" " * by + line if line.strip() else line for line in lines]
    return [line[min(-by, len(line) - len(line.lstrip(" "))) :] for line in lines]


# -- flow style to block style --------------------------------------------------


def _in_block_style(text: str, name: str, opened: set[tuple[str, ...]], newline: str) -> str:
    """*text* with top-level block *name*, and each block under it *opened* names, in block style.

    A name in *opened* is the block's keys from the top. Values below are kept
    as they are written. Text already in block style is returned unchanged.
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
        before = text[source.starts[source.line(pair.start)] : pair.start]
        place(pair.start, indent, None if before.strip() else len(before))
        key = text[pair.key.start_mark.index : pair.key.end_mark.index]
        if path in opened and (_is_flow(pair.value) or _pairs_or_none(pair.value)):
            out.append((indent, f"{key}:"))
            ends.append((pair.value.start_mark.index, len(out) - 1))
            for child in _pairs(pair.value):
                write(child, indent + _STEP, (*path, child.key.value))
            if _is_flow(pair.value):
                place(pair.value.end_mark.index, indent + _STEP)
            return
        body = text[pair.key.end_mark.index : pair.end]
        inside = [at for at, _ in comments if pair.start <= at < pair.end]
        comments[:] = [(at, held) for at, held in comments if at not in inside]
        head, *rest = body.splitlines() or [":"]
        if not head.startswith(":"):
            raise _Left
        out.append((indent, f"{key}: {head[1:].strip()}".rstrip()))
        filled = [len(line) - len(line.lstrip(" ")) for line in rest if line.strip()]
        shift = indent + _STEP - min(filled, default=0)
        out.extend(
            (len(line) - len(line.lstrip(" ")) + shift, line.strip()) if line.strip() else (0, "")
            for line in rest
        )
        ends.append((pair.end, len(out) - 1))

    def place(upto: int, indent: int, column: int | None = None) -> None:
        """Write the comments that come before source index *upto*, where *indent* is due.

        One deeper than *column*, where the pair at *upto* opens its line, or one
        behind other text belongs to what is written already.
        """
        while comments and comments[0][0] < upto:
            at, body = comments.pop(0)
            before = [end for end in ends if end[0] <= at]
            if before and source.line(before[-1][0]) == source.line(at):
                number = before[-1][1]
                out[number] = (out[number][0], f"{out[number][1]}  {body}")
                continue
            lead = text[source.starts[source.line(at)] : at]
            behind = lead.strip() or (column is not None and len(lead) > column)
            out.append((max(out[-1][0], indent + _STEP) if behind else indent, body))

    write(top, 0, (name,))
    place(len(text), _STEP)
    written = [(" " * indent + line).rstrip() + newline for indent, line in out]
    return "".join([*source.lines(0, first), *written, *source.lines(last + 1, len(source.starts))])


def _is_flow(node: yaml.Node) -> bool:
    return isinstance(node, yaml.MappingNode) and bool(node.flow_style)


def _pairs_or_none(node: yaml.Node) -> list[_Pair]:
    return _pairs(node) if isinstance(node, yaml.MappingNode) else []


# -- the move -------------------------------------------------------------------


@dataclass
class _Piece:
    """The lines of one location, at indentation 0: the entry *key* of the block *path* names."""

    path: tuple[str, ...]
    key: str
    lines: list[str]


@dataclass
class _Source:
    """The lines of one moving entry of ``faults``, at indentation 0, and its pair."""

    pair: _Pair
    lines: list[str]
    #: How many of the lines come before the entry's own first.
    above: int
    #: The comments of those lines, the last ending the entry's one line if ``trails``.
    comments: list[str]
    trails: bool


def _move(text: str, targets: list[_Target], newline: str) -> str:
    """*text*, all touched blocks in block style, with each moving target's entries moved."""
    source = _Text(text)
    faults = source.block(_FAULTS)
    if faults is None:
        raise _Left
    moving = _gone(targets)
    header, last = source.line(faults.start), source.line(faults.end - 1)
    dropped: set[int] = set()
    #: The comments of dropped lines no entry takes along, by the model they stood in.
    carried: dict[str, list[str]] = defaultdict(list)
    entries: dict[tuple[str, str], _Source] = {}
    models = _pairs(faults.value)
    kept = 0
    previous = header
    for position, model in enumerate(models):
        source.column(model)
        model_line, model_last = source.line(model.start), source.line(model.end - 1)
        bound = (
            source.line(models[position + 1].start)
            if position + 1 < len(models)
            else len(source.starts) - 1
        )
        gone = moving.get(model.key.value, set())
        inside = _pairs(model.value) if gone else []
        empty = _is_empty(model.value) or (bool(gone) and len(gone) == len(inside))
        #: A comment this deep below the model's last entry is the model's.
        deeper = source.column(model) + 1
        before = model_line
        for place, pair in enumerate(inside):
            begins, entry_last = before + 1, source.line(pair.end - 1)
            indent = source.column(pair)
            if place == len(inside) - 1:
                entry_last = _with_comments_below(source, entry_last, bound, deeper)
            before = entry_last
            if pair.key.value not in gone:
                continue
            dropped.update(range(begins, entry_last + 1))
            own = source.line(pair.start)
            entries[model.key.value, pair.key.value] = _Source(
                pair,
                _shifted(source.lines(begins, entry_last + 1), -indent),
                own - begins,
                [body for at, body in source.comments if begins <= source.line(at) <= entry_last],
                own == entry_last and bool(source.comment_on(own)),
            )
        model_last = max(model_last, before)
        if not gone:
            model_last = _with_comments_below(source, model_last, bound, deeper)
        if empty:
            stripped = range(previous + 1, (model_line if gone else model_last) + 1)
            dropped.update(stripped)
            carried[model.key.value].extend(
                body for at, body in source.comments if source.line(at) in stripped
            )
        else:
            kept += 1
        previous = model_last
    if any((model, name) not in entries for model, names in moving.items() for name in names):
        raise _Left  # a merge brings it in
    last = _with_comments_below(source, max(last, previous), len(source.starts) - 1, 1)

    pieces: list[_Piece] = []
    firsts: dict[str, _Piece] = {}
    for target in targets:
        stated = [entries[target.model, key] for key in target.sources]
        if target.puts:
            made = _pieces(source, target, stated, newline)
            firsts.setdefault(target.model, made[0])
            pieces.extend(made)
        else:
            carried[target.model].extend(body for entry in stated for body in entry.comments)
    fresh = [
        name
        for name in ("errors", "overrides")
        if source.block(name) is None and any(piece.path[0] == name for piece in pieces)
    ]

    #: The comments no moved entry takes; they stand where ``faults`` stood.
    notes: list[str] = []
    for name, comments in carried.items():
        lines = firsts[name].lines if name in firsts else notes
        at = 0 if name in firsts else len(notes)
        lines[at:at] = [comment + newline for comment in comments]
    faults_comment = source.comment_on(header)
    if not kept:
        dropped.add(header)
        if faults_comment and not fresh:
            (pieces[0].lines if pieces else notes).insert(0, faults_comment + newline)
    pieces.sort(key=lambda piece: _BLOCKS.index(piece.path[1]) if len(piece.path) > 1 else 0)
    opening = _nested([(p.path, p.lines) for p in pieces if p.path[0] in fresh], 0, newline)
    if fresh and faults_comment and not kept:
        opening[0] = opening[0].removesuffix(newline) + f"  {faults_comment}{newline}"

    inserted = {header: notes}
    inserted.setdefault(last + 1 if kept else header, []).extend(opening)
    out: list[str] = []
    for number in range(len(source.starts)):
        out.extend(inserted.get(number, []))
        if number not in dropped:
            out.extend(source.lines(number, number + 1))
    text = "".join(out)
    for piece in pieces:
        if piece.path[0] not in fresh:
            text = _inserted(text, piece, newline)
    return text


def _pieces(source: _Text, target: _Target, stated: list[_Source], newline: str) -> list[_Piece]:
    """Each location a target goes to, the first with the target's comments."""
    [first, *more] = target.puts
    entry = stated[0]
    whole = len(stated) == 1 and target.sources == [target.key]
    if whole and not more and first.value == target.value:
        lines = list(entry.lines)
        if first.key != target.key:
            written = source.text[entry.pair.start : entry.pair.key.end_mark.index]
            line = lines[entry.above]
            lines[entry.above] = _key_text(first.key) + line.removeprefix(written)
        return [_Piece(first.path, first.key, lines)]
    texts = _field_texts(source, target, stated)
    comments = [body for held in stated for body in held.comments]
    ending = f"  {comments.pop()}" if len(stated) == 1 and entry.trails else ""
    made = []
    for put in target.puts:
        fields = ", ".join(
            f"{_key_text(name)}: {_value_text(texts, name, value)}"
            for name, value in put.value.items()
        )
        above = [body + newline for body in comments]
        line = f"{_key_text(put.key)}: {{{fields}}}{ending}{newline}"
        made.append(_Piece(put.path, put.key, [*above, line]))
        comments, ending = [], ""
    return made


def _field_texts(source: _Text, target: _Target, stated: list[_Source]) -> dict[str, str]:
    """Each field's value as the file writes it."""
    texts: dict[str, str] = {}
    for key, entry in zip(target.sources, stated, strict=True):
        pairs = (
            [(pair.key.value, pair.value) for pair in _pairs(entry.pair.value)]
            if key == target.key
            else [(key.rpartition("/")[2], entry.pair.value)]
        )
        for name, value in pairs:
            texts.setdefault(name, source.text[value.start_mark.index : _content_end(value)])
    return texts


def _value_text(texts: dict[str, str], name: str, value: Any) -> str:
    if name == _POLARITY and name not in texts:
        return str(value)
    if name not in texts:
        raise _Left  # a merge brings it in
    # A factor is written here only without its sign, which the polarity states.
    return texts[name].removeprefix("-") if name == _FACTOR else texts[name]


def _key_text(key: str) -> str:
    """*key* as YAML writes it, plain where a plain scalar says the same."""
    if re.fullmatch(r"[A-Za-z][\w./-]*(?::[\w./-]+)*", key) and _load(key) == key:
        return key
    return "'" + key.replace("'", "''") + "'"


def _nested(
    pieces: list[tuple[tuple[str, ...], list[str]]], indent: int, newline: str
) -> list[str]:
    """The lines of new blocks: each piece under the keys of its path."""
    out = [line for path, lines in pieces if not path for line in _shifted(lines, indent)]
    for name in dict.fromkeys(path[0] for path, _ in pieces if path):
        out.append(" " * indent + f"{_key_text(name)}:{newline}")
        below = [(path[1:], lines) for path, lines in pieces if path and path[0] == name]
        out.extend(_nested(below, indent + _STEP, newline))
    return out


def _inserted(text: str, piece: _Piece, newline: str) -> str:
    """*text* with *piece* at the end of its block, the block's missing keys written.

    A key of the block that states the entry without a value gives its place to it.
    """
    source = _Text(text)
    block = source.block(piece.path[0])
    if block is None:
        raise _Left
    rest = piece.path[1:]
    while rest:
        child = next((pair for pair in _pairs(block.value) if pair.key.value == rest[0]), None)
        if child is None:
            break
        block, rest = child, rest[1:]
    held = _pairs(block.value)
    depth = source.column(held[0]) if held else source.column(block) + _STEP
    lines = piece.lines
    empty = None if rest else next((p for p in held if _states_nothing(source, p, piece.key)), None)
    if empty is None:
        last = source.line(block.end - 1)
        last = _with_comments_below(source, last, len(source.starts) - 1, depth)
        first = last + 1
    else:
        source.column(empty)
        first, last = source.line(empty.start), source.line(empty.end - 1)
        beside = [body for at, body in source.comments if first <= source.line(at) <= last]
        lines = [*(body + newline for body in beside), *lines]
    written = "".join(_nested([(rest, lines)], depth, newline))
    return text[: source.starts[first]] + written + text[source.starts[last + 1] :]


def _states_nothing(source: _Text, pair: _Pair, key: str) -> bool:
    """Whether *pair* is *key* without a value."""
    if not isinstance(pair.value, yaml.ScalarNode) or pair.value.tag != _NULL_TAG:
        return False
    return bool(_load(source.text[pair.start : pair.key.end_mark.index]) == key)


def _is_empty(node: yaml.Node) -> bool:
    return (isinstance(node, yaml.ScalarNode) and node.tag == _NULL_TAG) or (
        isinstance(node, yaml.MappingNode) and not node.value
    )


def _with_comments_below(source: _Text, last: int, bound: int, indent: int) -> int:
    """The last of the comment lines under *last* that sit at least *indent* deep.

    Blank lines may stand between them.
    """
    for number in range(last + 1, bound):
        [line] = source.lines(number, number + 1) or [""]
        if not line.strip():
            continue
        if not line.lstrip(" ").startswith("#") or len(line) - len(line.lstrip(" ")) < indent:
            break
        last = number
    return last
