"""Each behaviour that still states its start value as ``nominal``.

A behaviour is the mapping under an address in ``simulation/behaviours.yaml``,
or the ``simulation`` mapping of a channel record in ``records/channels.yaml``
or ``imported/<layer>/channels.yaml``. A fix on a channel in
``provenance/fixes.yaml`` states one in ``fields`` or ``record``, and in ``was``
one per layer. A file that does not parse names none; its reader reports it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import yaml

_BEHAVIOURS = "simulation/behaviours.yaml"
_CHANNELS = "records/channels.yaml"
_LAYERS = "imported/*/channels.yaml"
_FIXES = "provenance/fixes.yaml"
_OLD = "nominal"
_NEW = "start"
#: Without a match the file states no old key, and is not parsed.
_MENTION = re.compile(rf"\b{_OLD}\b")
_MERGE_TAG = "tag:yaml.org,2002:merge"


def remaining(root: Path) -> list[str]:
    """One sentence per ``nominal`` still stated, in file order."""
    left: list[str] = []
    layers = sorted(path.relative_to(root).as_posix() for path in root.glob(_LAYERS))
    for rel in (_BEHAVIOURS, _CHANNELS, *layers, _FIXES):
        try:
            text = (root / rel).read_bytes().decode("utf-8")
            if not _MENTION.search(text):
                continue
            document = yaml.compose(text, Loader=yaml.SafeLoader)
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            continue
        said: dict[int, str] = {}  # an aliased behaviour is met more than once
        for subject, layer, behaviour in _behaviours(rel, document):
            keys = [key for mapping in _mappings(behaviour) for key, _value in mapping.value]
            keys = [key for key in keys if isinstance(key, yaml.ScalarNode)]
            both = any(key.value == _NEW for key in keys)
            for key in keys:
                at = key.start_mark
                if key.value == _OLD and at.index not in said:
                    does = _what_to_do(both, layer)
                    said[at.index] = f"`{rel}` line {at.line + 1}: {subject} states {does}"
        left.extend(said[index] for index in sorted(said))
    return left


def _what_to_do(both: bool, layer: str | None) -> str:
    """What is wrong with a behaviour, and the change it needs.

    One in a fix's ``was`` repeats what *layer* states, so it follows that layer.
    """
    stated = f"both `{_OLD}` and `{_NEW}`" if both else f"`{_OLD}`"
    if layer is not None:
        return f"{stated}; make it repeat what the layer `{layer}` states, with `{_NEW}`"
    if both:
        return f"{stated}; keep the value you mean as `{_NEW}` and delete `{_OLD}`"
    return f"{stated}; rename the key to `{_NEW}`"


def _behaviours(
    rel: str, document: yaml.Node | None
) -> Iterator[tuple[str, str | None, yaml.MappingNode]]:
    """Each behaviour the file *rel* states: what to call it, the layer it repeats, the mapping."""
    found: list[tuple[str, str | None, yaml.Node]]
    if rel == _BEHAVIOURS:
        found = [(f"`{address}`", None, node) for address, node in _pairs(document)]
    elif rel == _FIXES:
        found = [stated for fix in _fixes(document) for stated in _fixed(fix)]
    else:
        found = [
            (f"`{_text(row, 'id')}`" if _text(row, "id") else "a record without `id`", None, node)
            for row in _items(document)
            for node in _values(row, "simulation")
        ]
    for subject, layer, node in found:
        if isinstance(node, yaml.MappingNode):
            yield subject, layer, node


def _fixes(document: yaml.Node | None) -> Iterator[yaml.Node]:
    """Each fix on a channel."""
    for fixes in _values(document, "fixes"):
        yield from (fix for fix in _items(fixes) if _text(fix, "kind") == "channel")


def _fixed(fix: yaml.Node) -> Iterator[tuple[str, str | None, yaml.Node]]:
    of = f"of the fix on `{_text(fix, 'id')}`"
    for slot in ("fields", "record"):
        for stated in _values(fix, slot):
            yield from (
                (f"`{slot}.simulation` {of}", None, node) for node in _values(stated, "simulation")
            )
    for was in _values(fix, "was"):
        for layers in _values(was, "simulation"):
            yield from (
                (f"`was.simulation.{layer}` {of}", layer, node) for layer, node in _pairs(layers)
            )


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
