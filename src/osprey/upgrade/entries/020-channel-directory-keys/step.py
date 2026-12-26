"""Rename the channel directory's EPICS-worded ``config:`` keys, in every spelling.

Only the key text changes, and the old names in the comment directly above a
renamed key; every other byte stays. A key one file states under both names is
left alone there, and so is a file that is a link, lies outside this repository
or is not valid YAML.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_OLD_SECTION, _NEW_SECTION = "pv_directory", "channel_directory"
_OLD_SUFFIXES, _NEW_SUFFIXES = "ioc_health_suffixes", "server_health_suffixes"
_OLD_SERVER, _NEW_SERVER = "pv-directory", "channel-directory"
_SERVERS = ("claude_code", "servers")
_RENAMES = (
    (_OLD_SECTION, _NEW_SECTION),
    (_OLD_SUFFIXES, _NEW_SUFFIXES),
    (_OLD_SERVER, _NEW_SERVER),
)

_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")
_MERGE_TAG = "tag:yaml.org,2002:merge"
#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    changes: dict[str, bytes | None] = {}
    for path in _profile_files(root):
        if not _is_own_file(path, root):
            continue
        try:
            text = path.read_bytes().decode("utf-8")
            document = yaml.compose(text, Loader=yaml.SafeLoader)
        except (yaml.YAMLError, ValueError, OverflowError):
            continue
        renamed = _renamed(text, document)
        if renamed != text:
            changes[path.relative_to(root).as_posix()] = renamed.encode("utf-8")
    return changes


def _renamed(text: str, document: yaml.Node | None) -> str:
    """*text* with every key it states under one old name only under the new one."""
    keys: dict[int, yaml.Node] = {}
    spelled: dict[int, str] = {}
    for block in _config_blocks(document):
        for key, old, new in _due(block):
            start, end = key.start_mark.index, key.end_mark.index
            keys[start] = key
            spelled[start] = spelled.get(start, text[start:end]).replace(old, new, 1)
    # From the end, so the offsets before each edit still hold.
    for start in sorted(keys, reverse=True):
        head, tail = text[:start], text[keys[start].end_mark.index :]
        text = _comment_renamed(head) + spelled[start] + tail
    return text


def _due(block: yaml.MappingNode) -> Iterator[tuple[yaml.Node, str, str]]:
    """Each key node to respell, with the segment it changes."""
    clash = bool(_spellings(block, (_OLD_SECTION,)) and _states(block, (_NEW_SECTION,)))
    pairs: list[tuple[tuple[str, ...], str]] = [((*_SERVERS, _OLD_SERVER), _NEW_SERVER)]
    pairs.append(((_NEW_SECTION, "display", _OLD_SUFFIXES), _NEW_SUFFIXES))
    if not clash:
        pairs.append(((_OLD_SECTION, "display", _OLD_SUFFIXES), _NEW_SUFFIXES))
        pairs.append(((_OLD_SECTION,), _NEW_SECTION))
    for old, new in pairs:
        if not _states(block, (*old[:-1], new)):
            yield from ((key, old[-1], new) for key in _spellings(block, old))


def _spellings(
    node: yaml.MappingNode, target: tuple[str, ...], path: tuple[str, ...] = ()
) -> list[yaml.Node]:
    """The key nodes below *node* that spell the last segment of *target*, dotted or nested."""
    found: list[yaml.Node] = []
    for key, value in node.value:
        if not isinstance(key, yaml.ScalarNode):
            continue
        full = (*path, *key.value.split("."))
        if full[: len(target)] == target:
            found.append(key)
        elif (
            full == target[: len(full)]
            and isinstance(value, yaml.MappingNode)
            # An alias stands before its key; the anchored text is not this key's.
            and value.start_mark.index > key.start_mark.index
        ):
            found.extend(_spellings(value, target, full))
    return found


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


def _config_blocks(document: yaml.Node | None) -> list[yaml.MappingNode]:
    """The document's ``config:`` and ``exclude: config:`` blocks, both keyed by config key."""
    blocks = [_child(document, "config"), _child(_child(document, "exclude"), "config")]
    return [block for block in blocks if isinstance(block, yaml.MappingNode)]


def _child(node: yaml.Node | None, name: str) -> yaml.Node | None:
    if not isinstance(node, yaml.MappingNode):
        return None
    return next((value for key, value in node.value if key.value == name), None)


def _comment_renamed(head: str) -> str:
    """*head*, which ends at a key, with the old names in the comment above that key renamed."""
    lines = head.splitlines(keepends=True)
    index = len(lines) - 1
    if index < 1 or lines[index].strip():
        return head
    while index > 0 and lines[index - 1].lstrip().startswith("#"):
        index -= 1
        for old, new in _RENAMES:
            lines[index] = lines[index].replace(old, new)
    return "".join(lines)


def _profile_files(root: Path) -> list[Path]:
    """``profile.yml``, its ``extends`` chain, and every login and variant file with its own."""
    found: list[Path] = []
    pending = [root / "profile.yml"]
    for dirname in _LAYER_DIRS:
        layer_dir = root / dirname
        if layer_dir.is_dir():
            pending.extend(
                path
                for path in sorted(layer_dir.iterdir())
                if path.suffix in _YAML_SUFFIXES and not path.name.startswith(".")
            )
    while pending:
        path = pending.pop(0)
        if path in found or not path.is_file():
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
    base = document.get("extends") if isinstance(document, dict) else None
    return [base] if isinstance(base, str) else []


def _is_own_file(path: Path, root: Path) -> bool:
    """Whether *path* is a real file of this repository: no link, and no nested repository."""
    if not path.is_relative_to(root) or path.is_symlink():
        return False
    parents = path.relative_to(root).parents
    return not any(
        (root / parent).is_symlink() or os.path.lexists(root / parent / ".git")
        for parent in parents
        if parent != Path(".")
    )
