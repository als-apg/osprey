"""Every login file that still sets ``control_system.type``, one sentence per place.

A place is named however the key is spelled and whatever the reason it was
left, a file behind a link, in another repository or not valid YAML included.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import yaml

_TYPE = ("control_system", "type")
_START = ("control_system", "target_switch", "start")
_TYPE_KEY = ".".join(_TYPE)
_START_KEY = ".".join(_START)
#: The target each connector type starts a login on.
_TYPE_TO_START = {"epics": "live", "virtual_accelerator": "va", "standin": "standin"}
_LAYER_DIR = "tiers"
_LAYER_SUFFIX = ".yml"
_MERGE_TAG = "tag:yaml.org,2002:merge"


def remaining(root: Path) -> list[str]:
    directory = root / _LAYER_DIR
    if not directory.is_dir():
        return []
    left: list[str] = []
    for path in sorted(directory.iterdir()):
        if path.suffix == _LAYER_SUFFIX and not path.name.startswith(".") and path.is_file():
            text = path.read_bytes().decode("utf-8", errors="replace")
            left.extend(_places(text, path.relative_to(root).as_posix()))
    return left


def _places(text: str, rel: str) -> list[str]:
    try:
        document = yaml.compose(text)
    except yaml.YAMLError:
        if not _seems_to_set_the_type(text):
            return []
        return [
            f"`{rel}` is not valid YAML and seems to set `{_TYPE_KEY}`: repair it, then "
            f"remove the type."
        ]
    has_start = any(_spelled(document, ("config", *_START)))
    found: list[str] = []
    for key, value, path in _spelled(document, ("config", *_TYPE)):
        if isinstance(value, yaml.MappingNode) and not value.value:
            continue  # An empty mapping sets nothing.
        plain = isinstance(value, yaml.ScalarNode) and path == ("config", *_TYPE)
        stated = f"{_TYPE_KEY}: {value.value}" if plain else _TYPE_KEY
        place = f"`{rel}` line {key.start_mark.line + 1} sets `{stated.rstrip(': ')}`"
        start = _TYPE_TO_START.get(value.value) if plain else None
        if has_start:
            found.append(f"{place} and the file also sets `{_START_KEY}`: delete the type.")
        elif start is not None:
            found.append(f"{place}: delete it and set `{_START_KEY}: {start}`.")
        else:
            found.append(
                f"{place}, which names no start: delete it, or set `{_START_KEY}` to `live`, "
                f"`va` or `standin` in its place."
            )
    return list(dict.fromkeys(found))


def _seems_to_set_the_type(text: str) -> bool:
    """Whether the lines of a file that does not parse spell the key, dotted or nested."""
    code = "\n".join(line.partition("#")[0] for line in text.splitlines())
    if _TYPE_KEY in code:
        return True
    section, leaf = _TYPE
    return all(
        re.search(rf"""(?m)(?:^|[\s{{,"']){word}["']?\s*:""", code) for word in (section, leaf)
    )


def _spelled(
    node: yaml.Node | None, target: tuple[str, ...], prefix: tuple[str, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node, tuple[str, ...]]]:
    """Every pair under *node* stating *target* or a key below it: its key, value and path.

    A key may hold one segment of the path or several, dotted, and a merged
    (``<<``) mapping counts where it is merged.
    """
    for key, value in _pairs(node):
        path = (*prefix, *key.value.split("."))
        if path[: len(target)] == target:
            yield key, value, path
        elif target[: len(path)] == path:
            yield from _spelled(value, target, path)


def _pairs(
    node: yaml.Node | None, inside: tuple[int, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The key and value nodes of a mapping, those a ``<<`` merges in included.

    A mapping that merges itself, one of those *inside* names by id, adds nothing.
    """
    if not isinstance(node, yaml.MappingNode) or id(node) in inside:
        return
    for key, value in node.value:
        if not isinstance(key, yaml.ScalarNode):
            continue
        if key.tag == _MERGE_TAG:
            for source in value.value if isinstance(value, yaml.SequenceNode) else (value,):
                yield from _pairs(source, (*inside, id(node)))
        else:
            yield key, value
