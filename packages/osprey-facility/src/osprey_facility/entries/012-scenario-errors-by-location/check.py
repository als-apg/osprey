"""Each error a scenario still states under ``faults``, by model.

Everything under ``faults`` is named, whatever its form: each entry of each
model, a model that holds none, and a ``faults`` that maps no model. The
sentence says which block of ``errors``, or which other key, takes the entry as
far as its form, the channel's role and ``limits.yaml`` tell; a file among those
that cannot be read is named instead. So is a scenario that cannot be read and
seems to state ``faults``, and beside what is left each file the step before this
check could not read.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from collections.abc import Iterator
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_SCENARIOS = "simulation/scenarios"
_LIMITS = "limits.yaml"
_CHANNELS = "records/channels.yaml"
#: What else the step before this check read, in every layer.
_MODELS = "simulation/models.yaml"
_RECORDS = ("devices", "places", "relations")
#: What a record states as one value.
_ONE_VALUE = ("address", "device", "element", "id", "kind", "name", "op", "place")
_LAYERS = "imported"
_FIXES = "provenance/fixes.yaml"
#: The role of a channel whose record states none.
_READBACK = "readback"
_SETPOINT = "setpoint"
_OLD = "faults"
#: The old key in a scenario that cannot be read, outside a comment.
_MENTION = re.compile(rf"""(?<![\w/-]){_OLD}["']?\s*:""")
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
#: The key a model's own errors, those of its whole lattice, were stated under.
_LATTICE = "lattice"
_FACTOR = "cal_factor"
#: The words a channel fault is stated with.
_FAULT_WORDS = ("stuck", "frozen", "disconnected", "unreachable")
_LOADER: Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
#: What to do with a factor that states a sign.
_SIGN = (
    "states a negative `cal_factor`, and a factor takes no sign; under `errors.channels` state a "
    "magnet supply's as `polarity: -1` and the factor without its sign, a `cal_offset` beside it "
    "with its sign turned; any other supply takes no `polarity`, so state the factor you mean"
)
_MERGE_TAG = "tag:yaml.org,2002:merge"
_NULL_TAG = "tag:yaml.org,2002:null"
_NUMBER_TAGS = ("tag:yaml.org,2002:float", "tag:yaml.org,2002:int")


def remaining(root: Path) -> list[str]:
    """One sentence per error still under ``faults``, in file order."""
    left: list[str] = []
    channels = _Channels(root)
    for path in sorted((root / _SCENARIOS).glob("*.yaml")):
        rel = path.relative_to(root).as_posix()
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        try:
            top = yaml.compose(raw.decode("utf-8"), Loader=yaml.SafeLoader)
        except (yaml.YAMLError, ValueError, OverflowError):
            top = None
        if not isinstance(top, yaml.MappingNode):
            seems = any(key.value == _OLD for item in _listed(top) for key, _ in _top(item))
            text = raw.replace(b"\0", b"").decode("utf-8", errors="ignore")
            if seems or _MENTION.search(_COMMENT.sub(r"\1", text)):
                left.append(f"`{rel}` cannot be read and seems to state `{_OLD}`; repair it")
            continue
        left.extend(
            f"`{rel}` line {at.start_mark.line + 1}: {sentence}"
            for at, sentence in _stated(top, channels)
        )
    left += [
        f"`{rel}` cannot be read, and where an error sits depends on it; repair it first"
        for rel in (channels.unread() if left else ())
        if not any(f"`{rel}`" in line for line in left)
    ]
    return list(dict.fromkeys(left))  # an aliased block is met more than once


class _Unread(Exception):
    """A file that cannot be read, or that holds a value of the wrong shape."""


class _Channels:
    """The roles and the write limits of the facility's channels, each read when first asked for."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def role(self, address: str) -> str | None:
        """The role of the channel *address*; ``None`` without a record, or where layers disagree.

        Raises:
            _Unread: With the name of a file the role may stand in.
        """
        roles, unread = self._roles
        if unread:
            raise _Unread(unread[0])
        stated = roles.get(address)
        if stated is None or len(stated) > 1:
            return None
        return next(iter(stated), _READBACK)

    def limit(self, address: str) -> dict | None:
        """The write limits of *address*.

        Raises:
            _Unread: ``limits.yaml`` cannot be read.
        """
        limits = self._limits
        if limits is None:
            raise _Unread(_LIMITS)
        return limits.get(address)

    def unread(self) -> list[str]:
        """Each file the step before this check could not read, and so moved nothing by."""
        files = [_MODELS, *(f"records/{name}.yaml" for name in _RECORDS)]
        for rel in self._layers():
            layer = rel.removesuffix("/channels.yaml")
            if layer != rel:
                files += [f"{layer}/{name}.yaml" for name in ("models", *_RECORDS)]
        found = [_LIMITS] if self._limits is None else []
        for rel in files:
            try:
                for record in _records(self._read(rel)):
                    _records(record.get("wiring"))
            except _Unread:
                found.append(rel)
        return [*self._roles[1], *found]

    @cached_property
    def _limits(self) -> dict[str, dict] | None:
        try:
            records = _records(_mapping(self._read(_LIMITS)).get("records"))
        except _Unread:
            return None
        return {
            record["address"]: record
            for record in records
            if isinstance(record.get("address"), str)
        }

    @cached_property
    def _roles(self) -> tuple[dict[str, set[str]], list[str]]:
        """The roles the records of each channel state, the fixes applied, and each file unread."""
        roles: dict[str, set[str]] = defaultdict(set)
        unread: list[str] = []
        for rel in (_CHANNELS, *self._layers()):
            try:
                for record in _records(self._read(rel)):
                    if isinstance(record.get("id"), str):
                        roles[record["id"]] |= _role(record)
            except _Unread:
                unread.append(rel)
        try:
            for fix in _records(_mapping(self._read(_FIXES)).get("fixes") or None):
                address = fix.get("id")
                if fix.get("kind") != "channel" or not isinstance(address, str):
                    continue
                if fix.get("op") == "drop":
                    roles.pop(address, None)
                elif fix.get("op") == "add":
                    roles[address] = _role(_mapping(fix.get("record")))
                elif "role" in _mapping(fix.get("fields")):
                    roles[address] = _role(fix["fields"])
        except _Unread:
            unread.append(_FIXES)
        return dict(roles), unread

    def _layers(self) -> list[str]:
        """The channel file of each imported layer, that of a link that leads nowhere included."""
        found = self._root / _LAYERS
        try:
            inside = sorted(found.iterdir())
        except OSError:
            return [_LAYERS] if os.path.lexists(found) else []
        return [
            f"{_LAYERS}/{path.name}/channels.yaml"
            for path in inside
            if path.is_dir() or (_leads_nowhere(path) and not path.name.startswith("."))
        ]

    def _read(self, rel: str) -> Any:
        """What the file *rel* holds; ``None`` for a file that is not there."""
        path = self._root / rel
        try:
            return yaml.load(path.read_bytes().decode("utf-8"), Loader=_LOADER)
        except FileNotFoundError:
            parts = Path(rel).parts
            if any(
                _leads_nowhere(self._root.joinpath(*parts[: n + 1])) for n in range(len(parts))
            ):
                raise _Unread(rel) from None
        except (OSError, RecursionError, *_UNREADABLE):
            raise _Unread(rel) from None
        return None


def _leads_nowhere(path: Path) -> bool:
    return path.is_symlink() and not os.path.exists(path)


def _records(value: Any) -> list[dict]:
    """The records of a list; a value of another shape is not read."""
    if value is None:
        return []
    if (
        isinstance(value, list)
        and all(map(_is_record, value))
    ):
        return value
    raise _Unread


def _is_record(value: Any) -> bool:
    """Whether *value* is a mapping whose names, its node's included, are words."""
    if not isinstance(value, dict):
        return False
    node = value.get("on", value.get(True))  # this loader reads a bare `on` as true
    node = {} if node is None else node
    return isinstance(node, dict) and not any(
        isinstance(stated.get(name), dict | list) for stated in (value, node) for name in _ONE_VALUE
    )


def _mapping(value: Any) -> dict:
    """A mapping; a value of another shape is not read."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    raise _Unread


def _role(record: dict) -> set[str]:
    """The role *record* states, if any."""
    role = record.get("role")
    if role is None:
        return set()
    if isinstance(role, str):
        return {role}
    raise _Unread


def _locks(limit: dict | None, value: yaml.Node) -> bool:
    """Whether a limits record leaves a setpoint of *value*'s type no value to take."""
    if limit is None:
        return False
    if value.tag in _NUMBER_TAGS:
        return limit.get("writable") is False or None in (
            limit.get("min_value"),
            limit.get("max_value"),
        )
    return limit.get("writable") is not True


def _listed(top: yaml.Node | None) -> list[yaml.Node]:
    """The items of a file that holds a list where one scenario belongs."""
    return top.value if isinstance(top, yaml.SequenceNode) else []


def _stated(top: yaml.Node | None, channels: _Channels) -> Iterator[tuple[yaml.Node, str]]:
    """Each place under ``faults``, with what to do there."""
    for name, faults in _top(top):
        if name.value != _OLD:
            continue
        models = list(_entries(faults))
        if not models:
            yield name, _without_entries(_OLD, faults)
        for model, block in models:
            errors = list(_entries(block))
            where = f"{_OLD}.{model.value}"
            if not errors:
                yield model, _without_entries(where, block)
            for key, value in errors:
                yield key, _entry(where, model.value, key.value, value, channels)


def _without_entries(where: str, node: yaml.Node) -> str:
    if node.tag == _NULL_TAG or not node.value:
        return f"`{where}` is empty; delete it"
    return (
        f"`{where}` is not a mapping of errors; state what it means under `errors` "
        "or `overrides`, and delete it"
    )


def _entry(under: str, model: str, key: str, value: yaml.Node, channels: _Channels) -> str:
    where = f"`{key}` under `{under}`"
    if value.tag == _NULL_TAG or not value.value:
        return f"{where} states no error; delete it"
    if isinstance(value, yaml.ScalarNode):
        if value.value in _FAULT_WORDS:
            return (
                f"{where} states the channel fault `{value.value}`; list the channel under "
                f"`channel_faults.{value.value}`"
            )
        if key.endswith(f"/{_FACTOR}") and _is_negative(value):
            return f"{where} {_SIGN}"
        return f"{where} states the bare value `{value.value}`{_bare(key, value, channels)}"
    if key == _LATTICE:
        return (
            f"{where} is an error of the whole lattice; state it under "
            f"`errors.places.<place>`, with the place that holds all of model `{model}`"
        )
    if any(field.value == "roll" for field, _ in _entries(value)):
        return (
            f"{where} states a `roll`; state a monitor's under `errors.devices.<device>`, "
            "and another element's there or under `errors.elements.<place>`"
        )
    if any(field.value == _FACTOR and _is_negative(held) for field, held in _entries(value)):
        return f"{where} {_SIGN}"
    return (
        f"{where} names its error by model; state it under `errors`, by where it sits: "
        "`channels` for an address, `devices` for a device, `elements.<place>` for one "
        "lattice element"
    )


def _bare(address: str, value: yaml.Node, channels: _Channels) -> str:
    """What the bare *value* of *address* is, and what to do with it."""
    try:
        role = channels.role(address)
        locked = role == _SETPOINT and _locks(channels.limit(address), value)
    except _Unread as unread:
        return (
            f", and `{unread}` cannot be read to tell what becomes of it; repair that file first"
        )
    if locked:
        return (
            f" of a setpoint `{_LIMITS}` locks, and the build refuses an override of it; delete it"
        )
    if role not in (None, _SETPOINT):
        return (
            " of a reading, which takes no value; state its error under `errors.channels`, as "
            "`{<field>: <value>}`, or delete it"
        )
    return (
        "; state a setpoint's value under `overrides`, by address, and an error under "
        "`errors`, as `{<field>: <value>}`"
    )


def _is_negative(value: yaml.Node) -> bool:
    return value.tag in _NUMBER_TAGS and str(value.value).startswith("-")


def _entries(
    node: yaml.Node, inside: tuple[int, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The entries of the mapping *node*, those it merges in with ``<<`` included.

    A mapping that merges itself, one of those *inside* names by id, adds nothing.
    """
    if id(node) in inside:
        return
    inside = (*inside, id(node))
    if isinstance(node, yaml.SequenceNode):
        for merged in node.value:
            yield from _entries(merged, inside)
    elif isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            if key.tag == _MERGE_TAG:
                yield from _entries(value, inside)
            elif isinstance(key, yaml.ScalarNode):
                yield key, value


def _top(node: yaml.Node | None) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The entries of a file's top-level mapping; a file of another shape has none."""
    if isinstance(node, yaml.MappingNode):
        yield from _entries(node)
