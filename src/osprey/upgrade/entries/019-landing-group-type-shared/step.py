"""Respell a landing page section's retired ``type: apps`` as ``type: shared``.

The sections are the entries of ``modules.web_terminals.landing.groups`` in
every profile document. Only the word changes; every other byte is kept. A
document that cannot be read stops the step when its text seems to hold such a
section, and so does one the step cannot write.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_GROUPS = ("config", "modules", "web_terminals", "landing", "groups")
_OLD = "apps"
_NEW = "shared"
_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")

#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")

#: The retired type in a file that cannot be read, where it is no key.
_OLD_TYPE = re.compile(rf"""(?<![\w/-]){_OLD}(?![\w/-])(?!["']?\s*:)""")

#: A replacement in a text: start, end, new text.
_Edit = tuple[int, int, str]


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    changes: dict[str, bytes | None] = {}
    unread: list[str] = []
    left: list[str] = []
    for path in _profile_files(root):
        rel, data = path.relative_to(root).as_posix(), path.read_bytes()
        try:
            text = data.decode("utf-8")
            if _GROUPS[-1] not in text and "\0" not in text:
                continue
            if not _has_shape(yaml.safe_load(text)):
                raise ValueError
            own = _writable(path, root)
            rewritten = _rewrite(text) if own else text
        except _UNREADABLE:
            text = _COMMENT.sub(r"\1", data.replace(b"\0", b"").decode("utf-8", errors="ignore"))
            if _seems_to_hold(text, *_GROUPS[-2:], "type") and _OLD_TYPE.search(text):
                unread.append(f"`{rel}` cannot be read and seems to hold a section `type: {_OLD}`")
            continue
        if _old_types(yaml.compose(rewritten)) or _holds_old_type(yaml.safe_load(rewritten)):
            left.append(_left(rel, f"type: {_OLD}", own))
        elif rewritten != text:
            changes[rel] = rewritten.encode("utf-8")
    if unread or left:
        raise ValueError(_refusal(unread, left))
    return changes


def _left(rel: str, held: str, own: bool) -> str:
    """The sentence about the key *held*, which the step cannot change in *rel*."""
    where = (
        "in a block an anchor or a merge (`<<`) shares"
        if own
        else "and is a link or a file of another repository"
    )
    return f"`{rel}` holds `{held}` {where}; correct it there by hand"


def _refusal(unread: list[str], left: list[str]) -> str:
    return "; ".join([*unread, *(["repair the file first"] if unread else []), *left])


def _in_shape(node: Any, target: tuple[str, ...], path: tuple[str, ...] = ()) -> bool:
    """Whether every block of *node* on the way to *target* is a mapping."""
    if not isinstance(node, dict):
        return node is None
    below = [((*path, *key.split(".")), value) for key, value in node.items() if type(key) is str]
    return all(
        _in_shape(value, target, full)
        for full, value in below
        if len(full) < len(target) and target[: len(full)] == full
    )


def _rewrite(text: str) -> str:
    if _GROUPS[-1] not in text:
        return text
    return _edited(
        text, [_respelled(text, value, _NEW) for value in _old_types(yaml.compose(text))]
    )


def _old_types(document: yaml.Node | None) -> list[yaml.ScalarNode]:
    """The value of each retired section type *document* states."""
    return [
        value
        for _key, groups, path in _spelled(document, _GROUPS)
        if path == _GROUPS and isinstance(groups, yaml.SequenceNode)
        for group in groups.value
        for key, value, _path in _spelled(group, ("type",))
        if key.value == "type" and isinstance(value, yaml.ScalarNode) and value.value == _OLD
    ]


def _holds_old_type(document: Any) -> bool:
    """Whether a section of *document* has the retired type, by a merge (``<<``) or its own key."""
    return any(
        group.get("type") == _OLD
        for groups in _values_at(document, _GROUPS)
        for group in groups or ()
    )


def _has_shape(document: Any) -> bool:
    """Whether the sections stand in a list of mappings, each with one word as its type."""
    if not _in_shape(document, _GROUPS):
        return False
    return all(
        groups is None
        or isinstance(groups, list)
        and all(
            isinstance(group, dict) and not isinstance(group.get("type"), dict | list)
            for group in groups
        )
        for groups in _values_at(document, _GROUPS)
    )


def _values_at(node: Any, target: tuple[str, ...]) -> list[Any]:
    """Every value *node* states at the path *target*, however its keys are spelled."""
    if not target or not isinstance(node, dict):
        return [] if target else [node]
    found: list[Any] = []
    for key, value in node.items():
        names = tuple(key.split(".")) if isinstance(key, str) else ("",)
        if target[: len(names)] == names:
            found += _values_at(value, target[len(names) :])
    return found


def _seems_to_hold(text: str, *names: str) -> bool:
    """Whether *text*, which no reader takes, spells each of the keys *names*.

    Where they stand, and in which order, does not count, nor does a comment.
    """
    text = _COMMENT.sub(r"\1", text)
    keys = (rf"(?<![\w/-]){re.escape(name)}[\"']?\s*[:.]" for name in names)
    return all(re.search(key, text) for key in keys)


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
    data = path.read_bytes()
    try:
        document = yaml.safe_load(data.decode("utf-8"))
    except _UNREADABLE:
        text = data.replace(b"\0", b"").decode("utf-8", errors="ignore")
        return [base.strip() for base in _EXTENDS.findall(text) if base]
    bases = document.get("extends") if isinstance(document, dict) else None
    return _texts(bases)


def _texts(value: Any, depth: int = 4) -> list[str]:
    """Every text in *value*, whatever its shape."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list) and depth:
        return [text for item in value for text in _texts(item, depth - 1)]
    return [value] if isinstance(value, str) else []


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
