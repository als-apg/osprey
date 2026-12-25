"""Respell a landing page section's retired ``type: apps`` as ``type: shared``.

The sections are the entries of ``modules.web_terminals.landing.groups`` in
every profile document. Only the word changes; every other byte is kept. A
document that is not valid YAML, or lies in another repository, is left as it
is.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, LookupError, AttributeError)

_GROUPS = ("config", "modules", "web_terminals", "landing", "groups")
_OLD = "apps"
_NEW = "shared"
_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")

#: A replacement in a text: start, end, new text.
_Edit = tuple[int, int, str]


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    changes: dict[str, bytes | None] = {}
    for path in _profile_files(root):
        if not _writable(path, root):
            continue
        try:
            text = path.read_bytes().decode("utf-8")
            rewritten = _rewrite(text)
        except (UnicodeDecodeError, yaml.YAMLError):
            continue
        if rewritten != text:
            changes[path.relative_to(root).as_posix()] = rewritten.encode("utf-8")
    return changes


def _rewrite(text: str) -> str:
    if _GROUPS[-1] not in text:
        return text
    edits = [
        _respelled(text, value, _NEW)
        for _key, groups, path in _spelled(yaml.compose(text), _GROUPS)
        if path == _GROUPS and isinstance(groups, yaml.SequenceNode)
        for group in groups.value
        for key, value, _path in _spelled(group, ("type",))
        if key.value == "type" and isinstance(value, yaml.ScalarNode) and value.value == _OLD
    ]
    return _edited(text, edits)


# ── Which files ──────────────────────────────────────────────────────────────


def _profile_files(root: Path) -> list[Path]:
    """``profile.yml``, every layer and variant file, and the ``extends`` bases inside *root*."""
    pending = [root / "profile.yml"]
    for name in _LAYER_DIRS:
        directory = root / name
        if directory.is_dir():
            pending.extend(
                child
                for child in sorted(directory.iterdir())
                if child.suffix in _YAML_SUFFIXES and not child.name.startswith(".")
            )
    found: list[Path] = []
    while pending:
        path = pending.pop(0)
        if path in found or not path.is_relative_to(root) or not path.is_file():
            continue
        found.append(path)
        pending.extend(
            Path(os.path.normpath(at / base))
            for base in _extends(path)
            for at in _anchors(path, root)
        )
    return found


def _anchors(path: Path, root: Path) -> list[Path]:
    """The directories an ``extends`` of *path* is looked up from.

    A build lays a variant over ``profile.yml`` before it follows ``extends``, so
    a variant names its base from the root.
    """
    return [path.parent, root] if path.parent == root / "profiles" else [path.parent]


def _extends(path: Path) -> list[str]:
    try:
        document = yaml.safe_load(path.read_bytes().decode("utf-8"))
    except (OSError, *_UNREADABLE):
        return []
    bases = document.get("extends") if isinstance(document, dict) else None
    return [b for b in (bases if isinstance(bases, list) else [bases]) if isinstance(b, str)]


def _writable(path: Path, root: Path) -> bool:
    """Whether *path* is a plain file of this repository, reached through no link."""
    step = root
    for part in path.relative_to(root).parts:
        step = step / part
        if step.is_symlink() or (step / ".git").exists():
            return False
    return True


# ── Keys, however they are spelled ───────────────────────────────────────────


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


# ── Edits of the text ────────────────────────────────────────────────────────


def _respelled(text: str, node: yaml.ScalarNode, new: str) -> _Edit:
    """*node* rewritten to say *new*, keeping its quotes."""
    start, end = node.start_mark.index, node.end_mark.index
    return start, end, text[start:end].replace(node.value, new, 1)


def _edited(text: str, edits: Iterable[_Edit]) -> str:
    for start, end, new in sorted(set(edits), reverse=True):
        text = text[:start] + new + text[end:]
    return text
