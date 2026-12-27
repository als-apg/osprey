"""Each behaviour that states a retired key for its start value, or more than one key.

``nominal`` is ``start`` and ``nominal_file`` is ``start_file``; a behaviour states
one of the two.

A behaviour is the mapping under an address in ``simulation/behaviours.yaml``,
or the ``simulation`` mapping of a channel record in ``records/channels.yaml``
or ``imported/<layer>/channels.yaml``. A fix on a channel in
``provenance/fixes.yaml`` states one in ``fields`` or ``record``, and in ``was``
one per layer. A file that does not parse, or holds a list where a mapping
belongs or the other way round, is named when it holds a retired key. One that
cannot be opened, a link that leads nowhere included, is named beside whatever
else is left.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

import yaml

_BEHAVIOURS = "simulation/behaviours.yaml"
_CHANNELS = "records/channels.yaml"
_LAYERS = "imported/*/channels.yaml"
_FIXES = "provenance/fixes.yaml"
#: Each retired key and its current name.
_RENAMED = {"nominal": "start", "nominal_file": "start_file"}
_KEYS = {*_RENAMED, *_RENAMED.values()}
_RETIRED = re.compile(rb"\bnominal(?:_file)?\b")
#: Without a match the file states no retired key and no two keys, and is not parsed.
_MENTION = re.compile(rb"\b(?:nominal(?:_file)?|start_file)\b")
_MERGE_TAG = "tag:yaml.org,2002:merge"


def remaining(root: Path) -> list[str]:
    """One sentence per key or file a person has to change, in file order."""
    left: list[str] = []
    closed: list[str] = []
    for rel in _files(root):
        try:
            data = (root / rel).read_bytes()
        except OSError:
            closed.append(rel)
            continue
        held = data.replace(b"\0", b"")  # another encoding of the same letters
        if not _MENTION.search(held):
            continue
        try:
            document = yaml.compose(data.decode("utf-8"), Loader=yaml.SafeLoader)
        except (yaml.YAMLError, ValueError, OverflowError):
            if word := _RETIRED.search(held):
                left.append(f"`{rel}` is no valid YAML and holds `{word[0].decode()}`; correct it")
            continue
        said: dict[int, str] = {}  # an aliased behaviour is met more than once
        judged: set[int] = set()
        for subject, layer, behaviour in _behaviours(rel, document):
            judged |= {id(key) for key in _retired_in(behaviour)}
            for key, sentence in _wrong(behaviour, layer):
                at = key.start_mark
                said.setdefault(at.index, f"`{rel}` line {at.line + 1}: {subject} {sentence}")
        left.extend(said[index] for index in sorted(said))
        records = rel.endswith("/channels.yaml")
        if not isinstance(document, yaml.SequenceNode if records else yaml.MappingNode):
            wanted = "list of records" if records else "mapping"
            left.extend(
                f"`{rel}` is no {wanted} and states `{key.value}`; correct it"
                for key in _retired_in(document)[:1]
            )
            continue
        left.extend(
            f"`{rel}` line {key.start_mark.line + 1} states `{key.value}` where no behaviour is "
            "read; correct the record it stands in"
            for key in _misplaced(document, of_channels=rel != _FIXES)
            if id(key) not in judged
        )
    if left:
        left += [f"`{rel}` cannot be read; restore the file" for rel in closed]
    return left


def _files(root: Path) -> list[str]:
    """Each file that may state a behaviour and is there, if only as a link to nowhere."""
    layers = sorted(path.name for path in root.glob("imported/*") if path.name[0] != ".")
    layered = [_LAYERS.replace("*", layer) for layer in layers or ["*"]]
    return [rel for rel in (_BEHAVIOURS, _CHANNELS, *layered, _FIXES) if _stands(root, rel)]


def _stands(root: Path, rel: str) -> bool:
    steps = [root / rel, *(root / parent for parent in Path(rel).parents)]
    return os.path.lexists(root / rel) or any(s.is_symlink() and not s.exists() for s in steps)


def _wrong(node: yaml.Node, layer: str | None) -> Iterator[tuple[yaml.Node, str]]:
    """Each key to change in one behaviour, with what is wrong and the change it needs.

    A behaviour in a fix's ``was`` repeats what *layer* states, so it follows that layer.
    """
    if not isinstance(node, yaml.MappingNode):
        for key in _retired_in(node)[:1]:
            yield key, f"states no mapping, but a list with `{key.value}`; write one mapping"
        return
    keys = [
        key
        for mapping in _mappings(node)
        for key, _value in mapping.value
        if isinstance(key, yaml.ScalarNode) and key.value in _KEYS
    ]
    names = list(dict.fromkeys(f"`{key.value}`" for key in keys))
    if len(names) > 1:
        does = "keep one, as `start` or `start_file`"
        if layer is not None:
            does = f"make it repeat what the layer `{layer}` states after your change"
        yield keys[0], f"states {', '.join(names[:-1])} and {names[-1]}; {does}"
        return
    for key in keys:
        if new := _RENAMED.get(key.value):
            does = f"rename the key to `{new}`"
            if layer is not None:
                does = f"make it repeat what the layer `{layer}` states, with `{new}`"
            yield key, f"states `{key.value}`; {does}"


def _retired_in(node: yaml.Node | None) -> list[yaml.ScalarNode]:
    """The retired keys stated anywhere in *node*, in file order."""
    found: dict[int, yaml.ScalarNode] = {}
    met: set[int] = set()
    waiting = [node]
    while waiting:
        node = waiting.pop()
        if id(node) in met:
            continue
        met.add(id(node))
        if isinstance(node, yaml.SequenceNode):
            waiting.extend(node.value)
        elif isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                waiting.append(value)
                if isinstance(key, yaml.ScalarNode) and key.value in _RENAMED:
                    found[key.start_mark.index] = key
    return [found[index] for index in sorted(found)]


def _misplaced(document: yaml.Node | None, *, of_channels: bool) -> list[yaml.ScalarNode]:
    """The retired keys below any ``simulation`` key of *document*, in file order.

    Unless the file is one *of_channels*, a mapping that names another ``kind`` is passed over.
    """
    found: dict[int, yaml.ScalarNode] = {}
    met: set[int] = set()
    waiting = [document]
    while waiting:
        node = waiting.pop()
        if id(node) in met:
            continue
        met.add(id(node))
        if isinstance(node, yaml.SequenceNode):
            waiting.extend(node.value)
        elif isinstance(node, yaml.MappingNode):
            if not of_channels and _text(node, "kind") not in ("", "channel"):
                continue
            for key, value in node.value:
                waiting.append(value)
                if isinstance(key, yaml.ScalarNode) and key.value == "simulation":
                    found.update((k.start_mark.index, k) for k in _retired_in(value))
    return [found[index] for index in sorted(found)]


def _behaviours(
    rel: str, document: yaml.Node | None
) -> list[tuple[str, str | None, yaml.Node]]:
    """Each behaviour the file *rel* states: what to call it, the layer it repeats, the value."""
    if rel == _BEHAVIOURS:
        return [(f"`{address}`", None, node) for address, node in _pairs(document)]
    if rel == _FIXES:
        return [stated for fix in _fixes(document) for stated in _fixed(fix)]
    return [
        (f"`{_text(row, 'id')}`" if _text(row, "id") else "a record without `id`", None, node)
        for row in _items(document)
        for node in _values(row, "simulation")
    ]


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
