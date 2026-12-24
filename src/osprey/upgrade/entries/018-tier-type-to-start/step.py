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


def plan(root: Path) -> dict[str, bytes | None]:
    changes: dict[str, bytes | None] = {}
    for path in _login_files(root):
        try:
            text = path.read_bytes().decode("utf-8")
            rewritten = _rewrite(text)
        except (UnicodeDecodeError, yaml.YAMLError):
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
    if len(types) != 1 or any(_spelled(document, ("config", *_START))):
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
