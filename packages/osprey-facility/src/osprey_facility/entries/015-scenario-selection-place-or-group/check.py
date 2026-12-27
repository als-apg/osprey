"""Each channel selection of a scenario that still names a model.

A selection is a mapping listed under ``still`` or under a word of
``channel_faults``, however deep a wrong shape puts it. A scenario that cannot be
read and seems to hold one is named, and beside what is left each file the step
before this check could not read.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_SCENARIOS = "simulation/scenarios"
_OLD = "model"
#: What a selection names in place of a model.
_NEW = ("place", "group")
_STILL = "still"
_FAULTS = "channel_faults"
#: The keys of a selection by model in a scenario that cannot be read, outside a comment.
_KEY = re.compile(rf"""(?<![\w/-])({_OLD}|{_STILL}|{_FAULTS})["']?\s*:""")
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
#: The records the step before this check read, in every layer, and the fixes on them.
_RECORDS = ("channels", "devices", "groups", "places")
_MODELS = "simulation/models.yaml"
_LAYERS = "imported"
_FIXES = "provenance/fixes.yaml"
#: What a record states as one value.
_ONE_VALUE = ("address", "device", "element", "id", "kind", "name", "op", "place", "signal")
#: A record inside a record, a list of them, and a list of names.
_NESTED = ("on", True, "fields", "record")  # the loader reads a bare `on` as true
_LISTED = ("wiring", "sum", "inputs", "reads")
_NAMING = ("also", "members")
_LOADER: Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_MERGE_TAG = "tag:yaml.org,2002:merge"


def remaining(root: Path) -> list[str]:
    """One sentence per selection that names a model, in file order."""
    left: list[str] = []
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
            text = _COMMENT.sub(r"\1", raw.replace(b"\0", b"").decode("utf-8", errors="ignore"))
            keys = set(_KEY.findall(text))
            if any(any(_stated(item)) for item in _listed(top)) or (
                _OLD in keys and len(keys) > 1
            ):
                left.append(
                    f"`{rel}` cannot be read and seems to select by `{_OLD}`; repair it"
                )
            continue
        left.extend(
            f"`{rel}` line {at.start_mark.line + 1}: {sentence}" for at, sentence in _stated(top)
        )
    if left:
        left += _unread(root)
    return list(dict.fromkeys(left))  # an aliased block is met more than once


def _listed(top: yaml.Node | None) -> list[yaml.Node]:
    """The items of a file that holds a list where one scenario belongs."""
    return top.value if isinstance(top, yaml.SequenceNode) else []


def _stated(top: yaml.Node | None) -> Iterator[tuple[yaml.Node, str]]:
    """The ``model`` key of each selection, with what to do there."""
    for where, selection in _selections(top):
        stated = {key.value: (key, value) for key, value in _entries(selection)}
        if _OLD not in stated:
            continue
        key, value = stated[_OLD]
        model = value.value if isinstance(value, yaml.ScalarNode) else "..."
        beside = [f"`{word}`" for word in _NEW if word in stated]
        yield (
            key,
            f"a selection under `{where}` names model `{model}` beside {' and '.join(beside)}; "
            "delete `model`, and check that what is left selects the channels you mean"
            if beside
            else f"a selection under `{where}` names model `{model}`; name the place or the "
            "group that holds its channels instead, `place: <place>` or `group: <group>`",
        )


def _selections(top: yaml.Node | None) -> Iterator[tuple[str, yaml.MappingNode]]:
    """Each selection the scenario states, with the key it is listed under."""
    for name, value in _top(top):
        if name.value == _STILL:
            lists = [(_STILL, value)]
        elif name.value == _FAULTS:
            lists = [(f"{_FAULTS}.{word.value}", listed) for word, listed in _entries(value)]
        else:
            continue
        for where, listed in lists:
            yield from ((where, item) for item in _mappings(listed))


def _mappings(node: yaml.Node) -> list[yaml.MappingNode]:
    """*node* and what it holds, at any depth, as far as they are mappings, in file order."""
    found: list[yaml.MappingNode] = []
    met: set[int] = set()
    waiting = [node]
    while waiting:
        node = waiting.pop(0)
        if id(node) in met:
            continue
        met.add(id(node))
        if isinstance(node, yaml.SequenceNode):
            waiting[:0] = node.value
        elif isinstance(node, yaml.MappingNode):
            found.append(node)
            waiting[:0] = [
                value for key, value in node.value if key.tag != _MERGE_TAG
            ]
    return found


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


# -- the files the step before this one read ------------------------------------


def _unread(root: Path) -> list[str]:
    """One sentence per file the step moved nothing without, because it cannot be read."""
    layers = root / _LAYERS
    try:
        names = [path.name for path in sorted(layers.iterdir())]
    except OSError:
        names = []
    files = [_MODELS, *(f"records/{name}.yaml" for name in _RECORDS)]
    for layer in names:
        if (layers / layer).is_dir() or _leads_nowhere(layers / layer) and layer[0] != ".":
            files += [f"{_LAYERS}/{layer}/{name}.yaml" for name in ("models", *_RECORDS)]
    if os.path.lexists(layers) and not layers.is_dir():
        files.append(_LAYERS)
    return [
        f"`{rel}` cannot be read, and what the scenarios mean depends on it; repair it first"
        for rel in (*files, _FIXES)
        if not _reads(root, rel)
    ]


def _reads(root: Path, rel: str) -> bool:
    """Whether the file *rel* is missing, or loads as the records it is to hold."""
    steps = [root.joinpath(*Path(rel).parts[:depth]) for depth in range(1, rel.count("/") + 2)]
    try:
        held = yaml.load((root / rel).read_bytes().decode("utf-8"), Loader=_LOADER)
        if rel == _FIXES:
            return (
                held is None or isinstance(held, dict) and _are_records(held.get("fixes") or None)
            )
        return _are_records(held)
    except FileNotFoundError:
        return not any(_leads_nowhere(step) for step in steps)
    except (OSError, RecursionError, *_UNREADABLE):
        return False


def _are_records(value: Any) -> bool:
    return value is None or (isinstance(value, list) and all(map(_is_record, value)))


def _is_record(value: Any) -> bool:
    """Whether *value* is a mapping whose names, lists and nested records have their shape."""
    return (
        isinstance(value, dict)
        and not any(isinstance(value.get(key), dict | list) for key in _ONE_VALUE)
        and all(_is_record(value[key]) for key in _NESTED if value.get(key) is not None)
        and all(_are_records(value.get(key)) for key in _LISTED)
        and all(
            isinstance(value.get(key), list | None)
            and not any(isinstance(item, dict | list) for item in value.get(key) or ())
            for key in _NAMING
        )
    )


def _leads_nowhere(path: Path) -> bool:
    return path.is_symlink() and not os.path.exists(path)
