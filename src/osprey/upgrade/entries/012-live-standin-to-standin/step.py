"""Respell the stand-in's retired name ``live_standin`` as ``standin`` in every profile document.

The key ``virtual_accelerator.live_standin``, the connector type stated as
``connector:`` or ``control_system.type``, and the keys of the blocks
``control_system.connector.live_standin`` and ``services.live_standin`` are
renamed in place; every other byte is kept.

A document that states a block or key under both names is left as it is, whole,
and so is one that is not valid YAML or lies in another repository.
``live-standin-to-standin-by-hand`` lists what is left.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_OLD = "live_standin"
_NEW = "standin"
#: Where the name is a key.
_PARENTS = (
    ("virtual_accelerator",),
    ("config", "control_system", "connector"),
    ("config", "services"),
)
#: Where the name is a value.
_TYPES = (("connector",), ("config", "control_system", "type"))
_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")
_MERGE_TAG = "tag:yaml.org,2002:merge"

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
        except (yaml.YAMLError, ValueError, OverflowError):
            continue
        if rewritten != text:
            changes[path.relative_to(root).as_posix()] = rewritten.encode("utf-8")
    return changes


def _rewrite(text: str) -> str:
    if _OLD not in text:
        return text
    document = yaml.compose(text)
    edits: list[_Edit] = []
    for parent in _PARENTS:
        old = list(_spelled(document, (*parent, _OLD)))
        if (old or _states(document, (*parent, _OLD))) and _states(document, (*parent, _NEW)):
            return text
        for key, _value, path in old:
            # The key holds the last segments of its path; the retired one is among them.
            segments = key.value.split(".")
            segments[len(parent) - len(path)] = _NEW
            edits.append(_respelled(text, key, ".".join(segments)))
    for target in _TYPES:
        for _key, value, path in _spelled(document, target):
            if path == target and isinstance(value, yaml.ScalarNode) and value.value == _OLD:
                edits.append(_respelled(text, value, _NEW))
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


# ── Edits of the text ────────────────────────────────────────────────────────


def _respelled(text: str, node: yaml.ScalarNode, new: str) -> _Edit:
    """*node* rewritten to say *new*, keeping its quotes."""
    start, end = node.start_mark.index, node.end_mark.index
    return start, end, text[start:end].replace(node.value, new, 1)


def _edited(text: str, edits: Iterable[_Edit]) -> str:
    for start, end, new in sorted(set(edits), reverse=True):
        text = text[:start] + new + text[end:]
    return text
