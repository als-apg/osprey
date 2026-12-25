"""The retired ``writes_enabled`` keys the automatic step left, one sentence for each place.

Read are ``profile.yml``, the files in ``tiers/`` and ``profiles/`` and every
``extends`` base of them inside the deployment. Every retired key counts,
however it is spelled, and so does every comment that still names it; the word
inside a value does not.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, LookupError, AttributeError)

_SECTION = "control_system"
_CONNECTOR = (_SECTION, "connector")
_OLD = "writes_enabled"
_NEW = "writes"
_NEW_KEY = "control_system.writes"
_NEVER = "never"
_ALLOWED = "allowed"
_SHARED = ("modules", "web_terminals", "shared")
_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")
#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(r"""^\ufeff?(["']?)extends\1\s*:[ \t]*["']?([^"'#\r\n]+)""", re.MULTILINE)

_WORD = re.compile(r"\bwrites_enabled\b")

#: A commented example of a retired key, in any spelling.
_EXAMPLE = re.compile(r"\s*#\s*(?:[^\s#:]+\.)?writes_enabled\s*:")

#: A commented-out key line, as the words after its ``#``.
_COMMENTED_KEY = re.compile(r"[\w\-]*[._][\w.\-]*:(\s|$)")


class _Leaf(NamedTuple):
    """One retired key: its line, its dotted path, and whether its mapping holds nothing else."""

    line: int
    label: str
    alone: bool


def remaining(root: Path) -> list[str]:
    root = Path(os.path.normpath(root))
    shared = _shared_logins(root)
    left: list[str] = []
    for path in _profile_files(root):
        rel = path.relative_to(root)
        try:
            text = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        left.extend(_left_in(text, rel.as_posix(), rel.parts[0] == "tiers" and rel.stem in shared))
    return left


def _left_in(text: str, name: str, shared: bool) -> list[str]:
    try:
        document = yaml.safe_load(text)
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
        comments = _comment_lines(text)
    except _UNREADABLE:
        return [
            f"`{name}` is not valid YAML and names the retired `{_OLD}` on line {line}; fix the "
            f"file, then state `{_NEW_KEY}` in its place"
            for line, content in enumerate(text.split("\n"), start=1)
            if _WORD.search(content)
        ]
    return [
        *_left_keys(document, tree, name, shared),
        *(_said_of_comment(text.split("\n"), line, name) for line in comments),
    ]


def _said_of_comment(lines: list[str], line: int, name: str) -> str:
    """The sentence for the comment on *line*, with the prose above when it is an example of the key."""
    index = line - 2
    while index >= 0 and (_EXAMPLE.match(lines[index]) or lines[index].strip() == "#"):
        index -= 1  # one comment explains every example of the block below it
    above = lines[index].strip() if index >= 0 else ""
    words = above.lstrip("#").strip()
    prose = above.startswith("#") and bool(words) and not _COMMENTED_KEY.match(words)
    if _EXAMPLE.match(lines[line - 1]) and prose:
        where = "right above" if index == line - 2 else "above"
        return (
            f"`{name}` line {line} is a commented example of the retired `{_OLD}`; delete it, and "
            f"reword the comment {where} it, `{above}`, for `{_NEW_KEY}` or delete that too"
        )
    return (
        f"`{name}` line {line} has a comment about the retired `{_OLD}`; reword it for "
        f"`{_NEW_KEY}`, or delete it"
    )


def _left_keys(document: Any, tree: yaml.Node | None, name: str, shared: bool) -> list[str]:
    config = document.get("config") if isinstance(document, dict) else None
    if not isinstance(config, dict) or not isinstance(tree, yaml.MappingNode):
        return []
    leaves: list[_Leaf] = []
    current: list[Any] = []
    for key, value in tree.value:
        if isinstance(key, yaml.ScalarNode) and key.value == "config":
            _scan(value, (), leaves, current)
    current.extend(_stated_ceilings(config))  # a merge key brings one no node spells
    answers = _retired_answers(_expanded(config).get(_SECTION))
    if not leaves and answers:
        return [
            f"`{name}` takes a retired `{_OLD}` in `{_SECTION}` from a YAML alias; delete it "
            f"where the alias is defined and state `{_NEW_KEY}`"
        ]
    answer = _ALLOWED if any(value is True for value in answers) else _NEVER
    if not current:
        ask = f"write `{_NEW_KEY}: {_NEVER if shared else answer}` once in this file and delete"
    elif all(value == answer for value in current):
        ask = f"`{_NEW_KEY}` already says the same, so delete"
    else:
        ask = (
            f"the retired keys say `{answer}` and `{_NEW_KEY}` does not, so keep `{_NEW_KEY}` at the "
            "value you mean and delete"
        )
    return [
        f"`{name}` line {leaf.line} spells the retired `{leaf.label}`; {ask} this key"
        + (" with the block it leaves empty" if leaf.alone else "")
        for leaf in leaves
    ]


def _scan(
    mapping: yaml.Node, prefix: tuple[str, ...], leaves: list[_Leaf], current: list[Any]
) -> None:
    """Record every write-posture key under *mapping*, whose path from ``config:`` is *prefix*.

    A key is split on its dots, except a direct child of the connector table,
    which is one connector type whole (``mypkg.Mod``).
    """
    for key, value in mapping.value if isinstance(mapping, yaml.MappingNode) else ():
        if not isinstance(key, yaml.ScalarNode):
            continue
        path = prefix + ((key.value,) if prefix == _CONNECTOR else tuple(key.value.split(".")))
        per_type = path[:2] == _CONNECTOR
        if path == (_SECTION, _NEW):
            current.append(getattr(value, "value", None))
        elif path == (_SECTION, _OLD) or (per_type and len(path) == 4 and path[3] == _OLD):
            alone = bool(prefix) and len(mapping.value) == 1
            leaves.append(_Leaf(key.start_mark.line + 1, ".".join(path), alone))
        elif path == (_SECTION,) or (per_type and len(path) < 4):
            _scan(value, path, leaves, current)


def _comment_lines(text: str) -> list[int]:
    """The number of every line whose comment names the retired key."""
    masked = list(text)
    for token in yaml.scan(text, Loader=yaml.SafeLoader):
        if isinstance(token, yaml.ScalarToken):
            for index in range(token.start_mark.index, token.end_mark.index):
                if masked[index] != "\n":
                    masked[index] = "_"
    return [
        number
        for number, line in enumerate("".join(masked).split("\n"), start=1)
        if _WORD.search(line.partition("#")[2])
    ]


def _expanded(
    mapping: dict, prefix: tuple[str, ...] = (), inside: tuple[int, ...] = ()
) -> dict[str, Any]:
    """The nested tree *mapping* addresses, dotted keys folded in, the last spelling winning.

    A mapping that holds itself, one of those *inside* names by id, adds nothing.
    """
    if id(mapping) in inside:
        return {}
    inside = (*inside, id(mapping))
    tree: dict[str, Any] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        parts = (key,) if prefix == _CONNECTOR else tuple(key.split("."))
        node = tree
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        leaf = parts[-1]
        if isinstance(value, dict):
            inner = _expanded(value, prefix + parts, inside)
            known = node.get(leaf)
            node[leaf] = {**known, **inner} if isinstance(known, dict) else inner
        else:
            node[leaf] = value
    return tree


def _stated_ceilings(mapping: dict, prefix: tuple[str, ...] = ()) -> Iterator[Any]:
    """Every value the loaded *mapping* gives the new key, a merged (``<<``) one included."""
    for key, value in mapping.items():
        path = (*prefix, *key.split(".")) if isinstance(key, str) else ()
        if path == (_SECTION, _NEW):
            yield value
        elif path == (_SECTION,) and isinstance(value, dict):
            yield from _stated_ceilings(value, path)


def _retired_answers(section: Any) -> list[Any]:
    """The value of every retired leaf of an expanded ``control_system``, each as read."""
    if not isinstance(section, dict):
        return []
    connector = section.get("connector")
    blocks = connector.values() if isinstance(connector, dict) else ()
    return [
        block[_OLD] for block in (section, *blocks) if isinstance(block, dict) and _OLD in block
    ]


# ── Which files ──────────────────────────────────────────────────────────────


def _profile_files(root: Path) -> list[Path]:
    """``profile.yml``, every layer and variant file, and their ``extends`` bases inside *root*."""
    pending = [root / "profile.yml"]
    for name in _LAYER_DIRS:
        directory = root / name
        if directory.is_dir():
            pending.extend(
                child
                for child in sorted(directory.iterdir())
                if child.suffix in _YAML_SUFFIXES and not child.name.startswith(".")
            )
    return _with_bases(pending, root)


def _with_bases(pending: list[Path], root: Path) -> list[Path]:
    """*pending* and every file inside *root* they reach through ``extends``, each once."""
    found: list[Path] = []
    pending = list(pending)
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
    """What *path* extends, read also from a file that is not valid YAML."""
    try:
        text = path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return []
    try:
        document = yaml.safe_load(text)
    except _UNREADABLE:
        return [found.group(2).strip() for found in _EXTENDS.finditer(text)]
    bases = document.get("extends") if isinstance(document, dict) else None
    return [b for b in (bases if isinstance(bases, list) else [bases]) if isinstance(b, str)]


def _load(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_bytes().decode("utf-8"))
    except (OSError, *_UNREADABLE):
        return None


def _shared_logins(root: Path) -> set[str]:
    """The logins ``modules.web_terminals.shared`` names, in ``profile.yml`` or a base of it."""
    names: set[str] = set()
    for path in _with_bases([root / "profile.yml"], root):
        document = _load(path)
        config = document.get("config") if isinstance(document, dict) else None
        for value in _values_at(config, _SHARED):
            for item in value if isinstance(value, list) else []:
                name = item.get("name") if isinstance(item, dict) else item
                if isinstance(name, str):
                    names.add(name)
    return names


def _values_at(mapping: Any, target: tuple[str, ...]) -> Iterator[Any]:
    """Every value *mapping* gives the dotted path *target*, however it is nested."""
    if not isinstance(mapping, dict):
        return
    for key, value in mapping.items():
        path = tuple(key.split(".")) if isinstance(key, str) else ()
        if path == target:
            yield value
        elif path and target[: len(path)] == path:
            yield from _values_at(value, target[len(path) :])
