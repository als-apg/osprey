"""Rename a behaviour's ``nominal`` to ``start``.

A behaviour is the mapping under an address in ``simulation/behaviours.yaml``,
or the ``simulation`` mapping of a channel record in ``records/channels.yaml``
or ``imported/<layer>/channels.yaml``. A fix on a channel in
``provenance/fixes.yaml`` states one in ``fields`` or ``record``, and in ``was``
one per layer, which has to equal what that layer states. Only the key's own
characters change.

Left untouched, for the by-hand entry to name: a behaviour that states ``start``
as well or ``nominal`` twice, a key written with an anchor, a tag or an escape,
and a file that is a symbolic link, lies under one, or lies in another git
repository. When one key of a channel is left and a fix's ``was`` repeats that
channel's behaviour, every other key of the channel is left with it, so the fix
and the layers still agree. A file that does not parse is left for its reader to
report, with the channels whose fix cannot be compared because of it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import yaml

_BEHAVIOURS = "simulation/behaviours.yaml"
_CHANNELS = "records/channels.yaml"
_LAYERS = "imported/*/channels.yaml"
_FIXES = "provenance/fixes.yaml"
#: The layer a fix's ``was`` names for the facility's own two files.
_AUTHORED = "authored"
_OLD = "nominal"
_NEW = "start"
#: Without a match the file states no old key, and is not parsed.
_MENTION = re.compile(rb"\b" + _OLD.encode() + rb"\b")
_MERGE_TAG = "tag:yaml.org,2002:merge"


class _Key(NamedTuple):
    """The characters of one ``nominal``."""

    rel: str
    begin: int
    end: int


class _Behaviour(NamedTuple):
    """One behaviour as a file states it."""

    rel: str
    address: str
    #: The layer it repeats, in a fix's ``was``; None everywhere else.
    repeats: str | None
    #: Every ``nominal`` it states, those merged in with ``<<`` included.
    old: frozenset[_Key]
    #: The one of them the step can rename in place, when the file is this repository's.
    own: _Key | None
    #: Whether it states ``start`` as well, merged in or not.
    has_new: bool


def plan(root: Path) -> dict[str, bytes | None]:
    texts: dict[str, str] = {}
    behaviours: list[_Behaviour] = []
    broken: set[str] = set()
    for rel in _files(root):
        try:
            data = (root / rel).read_bytes()
            if not _MENTION.search(data):
                continue
            text = data.decode("utf-8")
            document = yaml.compose(text, Loader=yaml.SafeLoader)
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            broken.add(rel)
            continue
        texts[rel] = text
        owned = _owned(root, rel)
        for address, repeats, node in _behaviours(rel, document):
            behaviours.append(_behaviour(rel, address, repeats, node, text, owned))

    keys = sorted(_movable(behaviours) - _held(behaviours, broken), reverse=True)
    for rel, begin, end in keys:
        text = texts[rel]
        texts[rel] = text[:begin] + text[begin:end].replace(_OLD, _NEW) + text[end:]
    return {rel: texts[rel].encode("utf-8") for rel in sorted({key.rel for key in keys})}


def _files(root: Path) -> list[str]:
    layers = sorted(path.relative_to(root).as_posix() for path in root.glob(_LAYERS))
    return [rel for rel in (_BEHAVIOURS, _CHANNELS, *layers, _FIXES) if (root / rel).is_file()]


def _owned(root: Path, rel: str) -> bool:
    """Whether *rel* is a file of this repository, reached through no link."""
    parts = Path(rel).parts
    steps = [root.joinpath(*parts[:depth]) for depth in range(1, len(parts) + 1)]
    return not any(step.is_symlink() or os.path.lexists(step / ".git") for step in steps)


def _behaviour(
    rel: str, address: str, repeats: str | None, node: yaml.MappingNode, text: str, owned: bool
) -> _Behaviour:
    def keys(mappings: list[yaml.MappingNode], name: str) -> list[_Key]:
        return [
            _Key(rel, key.start_mark.index, key.end_mark.index)
            for mapping in mappings
            for key, _value in mapping.value
            if isinstance(key, yaml.ScalarNode) and key.value == name
        ]

    everywhere = list(_mappings(node))
    here = keys([node], _OLD)
    movable = (
        owned
        and len(here) == 1
        and not keys([node], _NEW)
        and text[here[0].begin : here[0].end].strip("\"'") == _OLD
    )
    return _Behaviour(
        rel=rel,
        address=address,
        repeats=repeats,
        old=frozenset(keys(everywhere, _OLD)),
        own=here[0] if movable else None,
        has_new=bool(keys(everywhere, _NEW)),
    )


def _movable(behaviours: list[_Behaviour]) -> set[_Key]:
    return {behaviour.own for behaviour in behaviours if behaviour.own is not None}


def _held(behaviours: list[_Behaviour], broken: set[str]) -> set[_Key]:
    """The keys left as they are because a fix and the layers it repeats would part.

    A channel some fix repeats a layer of changes everywhere or nowhere. A key
    two channels share, by an alias or a merge, holds the other one too.
    """
    movable = _movable(behaviours)
    fixes = [behaviour for behaviour in behaviours if behaviour.repeats is not None]
    fixed = {behaviour.address for behaviour in fixes}
    waiting = {behaviour.address for behaviour in fixes if _source(behaviour) & broken}
    if _FIXES in broken:  # any channel an imported layer states may have a fix
        layers = (b for b in behaviours if b.rel not in (_BEHAVIOURS, _CHANNELS))
        waiting = {behaviour.address for behaviour in layers}
    for behaviour in behaviours:
        by_hand = behaviour.old and (behaviour.has_new or behaviour.old - movable)
        if behaviour.address in fixed and by_hand:
            waiting.add(behaviour.address)
    held: set[_Key] = set()
    while waiting:
        fixed -= waiting
        held |= {key for b in behaviours if b.address in waiting for key in b.old}
        waiting = {b.address for b in behaviours if b.address in fixed and b.old & held}
    return held


def _source(behaviour: _Behaviour) -> set[str]:
    """The files that state the layer a fix's behaviour repeats."""
    if behaviour.repeats == _AUTHORED:
        return {_BEHAVIOURS, _CHANNELS}
    return {_LAYERS.replace("*", str(behaviour.repeats))}


# -- reading the files ----------------------------------------------------------


def _behaviours(
    rel: str, document: yaml.Node | None
) -> Iterator[tuple[str, str | None, yaml.MappingNode]]:
    """Each behaviour the file *rel* states: its channel, the layer it repeats, the mapping."""
    found: list[tuple[str, str | None, yaml.Node]]
    if rel == _BEHAVIOURS:
        found = [(address, None, node) for address, node in _pairs(document)]
    elif rel == _FIXES:
        found = [stated for fix in _fixes(document) for stated in _fixed(fix)]
    else:
        found = [
            (_text(row, "id"), None, node)
            for row in _items(document)
            for node in _values(row, "simulation")
        ]
    for address, layer, node in found:
        if isinstance(node, yaml.MappingNode):
            yield address, layer, node


def _fixes(document: yaml.Node | None) -> Iterator[yaml.Node]:
    """Each fix on a channel."""
    for fixes in _values(document, "fixes"):
        yield from (fix for fix in _items(fixes) if _text(fix, "kind") == "channel")


def _fixed(fix: yaml.Node) -> Iterator[tuple[str, str | None, yaml.Node]]:
    address = _text(fix, "id")
    for slot in ("fields", "record"):
        for stated in _values(fix, slot):
            yield from ((address, None, node) for node in _values(stated, "simulation"))
    for was in _values(fix, "was"):
        for layers in _values(was, "simulation"):
            yield from ((address, layer, node) for layer, node in _pairs(layers))


def _items(node: yaml.Node | None) -> list[yaml.Node]:
    return node.value if isinstance(node, yaml.SequenceNode) else []


def _text(node: yaml.Node, name: str) -> str:
    """The last text *node* states under *name*, or nothing."""
    texts = [value.value for value in _values(node, name) if isinstance(value, yaml.ScalarNode)]
    return texts[-1] if texts else ""


def _values(node: yaml.Node | None, name: str) -> list[yaml.Node]:
    """What *node* states under *name*, else what the first mapping it merges in states."""
    for mapping in _mappings(node):
        found = [
            value
            for key, value in mapping.value
            if isinstance(key, yaml.ScalarNode) and key.value == name
        ]
        if found:
            return found
    return []


def _pairs(node: yaml.Node | None) -> Iterator[tuple[str, yaml.Node]]:
    """Every name and value *node* states, those merged in included."""
    for mapping in _mappings(node):
        for key, value in mapping.value:
            if isinstance(key, yaml.ScalarNode) and key.tag != _MERGE_TAG:
                yield key.value, value


def _mappings(node: yaml.Node | None, inside: tuple[int, ...] = ()) -> Iterator[yaml.MappingNode]:
    """*node*, then each mapping it merges in with ``<<``, the one that wins first.

    A mapping that merges itself, one of those *inside* names by id, adds nothing.
    """
    if not isinstance(node, yaml.MappingNode) or id(node) in inside:
        return
    yield node
    for key, value in node.value:
        if key.tag == _MERGE_TAG:
            for merged in [value] if isinstance(value, yaml.MappingNode) else _items(value):
                yield from _mappings(merged, (*inside, id(node)))
