"""Rewrite a login file's ``control_system.type`` as the target its sessions start on.

The one key and its value are replaced where they stand; every other byte of
the line and the file is kept. Only the dotted key directly under ``config:``
is rewritten. A nested or repeated type, a type beside a start, a type that
names no target, a file that is not valid YAML and a file that lies behind a
link or in another repository are left as they are, for
``tier-type-to-start-by-hand`` to list.
"""

from __future__ import annotations

import os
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


def plan(root: Path) -> dict[str, bytes | None]:
    changes: dict[str, bytes | None] = {}
    for path in _login_files(root):
        try:
            text = path.read_bytes().decode("utf-8")
            rewritten = _rewrite(text)
        except (yaml.YAMLError, ValueError, OverflowError):
            continue
        if rewritten != text:
            changes[path.relative_to(root).as_posix()] = rewritten.encode("utf-8")
    return changes


def _login_files(root: Path) -> list[Path]:
    """The login files that are plain files of this repository, reached through no link."""
    directory = root / _LAYER_DIR
    if not directory.is_dir() or directory.is_symlink() or os.path.lexists(directory / ".git"):
        return []
    return [
        path
        for path in sorted(directory.iterdir())
        if path.suffix == _LAYER_SUFFIX
        and not path.name.startswith(".")
        and path.is_file()
        and not path.is_symlink()
    ]


def _rewrite(text: str) -> str:
    document = yaml.compose(text)
    types = list(_spelled(document, ("config", *_TYPE)))
    if len(types) != 1 or _states(document, ("config", *_START)):
        return text
    [(key, value, _path)] = types
    if key.value != _TYPE_KEY or not isinstance(value, yaml.ScalarNode):
        return text
    start = _TYPE_TO_START.get(value.value)
    # An anchored, tagged or aliased value does not match: its text is not the plain word.
    between = re.fullmatch(
        rf"""(\s*:\s+)(["']?){re.escape(value.value)}\2""",
        text[key.end_mark.index : value.end_mark.index],
    )
    if start is None or between is None:
        return text
    spelled = text[key.start_mark.index : key.end_mark.index].replace(_TYPE_KEY, _START_KEY)
    quote = between[2]
    return (
        text[: key.start_mark.index]
        + f"{spelled}{between[1]}{quote}{start}{quote}"
        + text[value.end_mark.index :]
    )


def _states(node: yaml.Node | None, target: tuple[str, ...]) -> bool:
    """Whether *node* states *target* or a key below it, what a merge brings in included."""
    for key, value in _pairs(node) if node is not None else ():
        names = tuple(str(key.value).split("."))
        if names[: len(target)] == target:
            return True
        if target[: len(names)] == names and _states(value, target[len(names) :]):
            return True
    return False


def _pairs(block: yaml.Node, inside: tuple[int, ...] = ()) -> list[tuple[yaml.Node, yaml.Node]]:
    """The pairs *block* states, then those a merge (``<<``) brings in that it does not state.

    A block that merges itself, one of those *inside* names by id, adds nothing.
    """
    if id(block) in inside or not isinstance(block, yaml.MappingNode):
        return []
    pairs = [(key, value) for key, value in block.value if key.tag != _MERGE_TAG]
    stated = {str(key.value) for key, _value in pairs}
    for key, value in block.value:
        if key.tag != _MERGE_TAG:
            continue
        for merged in value.value if isinstance(value, yaml.SequenceNode) else [value]:
            for pair in _pairs(merged, (*inside, id(block))):
                if str(pair[0].value) not in stated:
                    stated.add(str(pair[0].value))
                    pairs.append(pair)
    return pairs


def _spelled(
    node: yaml.Node | None, target: tuple[str, ...], prefix: tuple[str, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node, tuple[str, ...]]]:
    """Every pair under *node* stating *target* or a key below it: its key, value and path.

    A key may hold one segment of the path or several, dotted.
    """
    if not isinstance(node, yaml.MappingNode):
        return
    for key, value in node.value:
        if not isinstance(key, yaml.ScalarNode):
            continue
        path = (*prefix, *key.value.split("."))
        if path[: len(target)] == target:
            yield key, value, path
        elif target[: len(path)] == path:
            yield from _spelled(value, target, path)
