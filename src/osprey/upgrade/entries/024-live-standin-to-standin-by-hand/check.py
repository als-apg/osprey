"""Every place in a profile document that still says ``live_standin`` for the stand-in.

One sentence per place, whatever the reason it was left: beside the current
name, in a file reached through a link, in another repository, or in a file
that is not valid YAML.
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
#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
_MERGE_TAG = "tag:yaml.org,2002:merge"


def remaining(root: Path) -> list[str]:
    root = Path(os.path.normpath(root))
    left: list[str] = []
    for path in _profile_files(root):
        text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
        if _OLD in text:
            left.extend(_places(text, path.relative_to(root).as_posix()))
    return left


def _places(text: str, rel: str) -> list[str]:
    try:
        document = _tree(text, *((*parent, _OLD) for parent in _PARENTS))
    except (yaml.YAMLError, ValueError, OverflowError) as fault:
        if _OLD not in _COMMENT.sub(r"\1", text):
            return []
        return [f"`{rel}` {_why(fault)} and says `{_OLD}`: repair it and write `{_NEW}`."]
    found: list[str] = []
    for parent in _PARENTS:
        shown = ".".join(parent).removeprefix("config.")
        both = any(_spelled(document, (*parent, _NEW)))
        for key, _value, _path in _spelled(document, (*parent, _OLD)):
            place = f"`{rel}` line {key.start_mark.line + 1}"
            if both:
                found.append(
                    f"{place} states `{shown}.{_OLD}` and the file also states "
                    f"`{shown}.{_NEW}`: keep one, as `{shown}.{_NEW}`."
                )
            else:
                found.append(f"{place} states `{shown}.{_OLD}`: rename it `{shown}.{_NEW}`.")
    for target in _TYPES:
        shown = ".".join(target).removeprefix("config.")
        for key, value, path in _spelled(document, target):
            if path == target and isinstance(value, yaml.ScalarNode) and value.value == _OLD:
                found.append(
                    f"`{rel}` line {key.start_mark.line + 1} states `{shown}: {_OLD}`: "
                    f"write `{shown}: {_NEW}`."
                )
    return list(dict.fromkeys(found))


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
    """What *path* extends, read also from a file that is not valid YAML."""
    try:
        text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
    except OSError:
        return []
    try:
        document = yaml.safe_load(text)
    except _UNREADABLE:
        return [base.strip() for base in _EXTENDS.findall(text) if base]
    bases = document.get("extends") if isinstance(document, dict) else None
    return [b for b in (bases if isinstance(bases, list) else [bases]) if isinstance(b, str)]


# ── Keys, however they are spelled ───────────────────────────────────────────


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


class _Listed(yaml.YAMLError):
    """A list stands where a document has a block."""


def _tree(text: str, *targets: tuple[str, ...]) -> yaml.Node | None:
    """The nodes of *text*; raises when it does not parse, or a list hides one of *targets*."""
    tree = yaml.compose(text, Loader=yaml.SafeLoader)
    if any(_lists_a_block(tree, target) for target in targets):
        raise _Listed("holds a list where a block belongs")
    return tree


def _why(fault: Exception) -> str:
    return str(fault) if isinstance(fault, _Listed) else "is not valid YAML"


def _lists_a_block(
    node: yaml.Node | None, target: tuple[str, ...], prefix: tuple[str, ...] = ()
) -> bool:
    """Whether a list stands in place of a block of *node* on the way to *target*."""
    if isinstance(node, yaml.SequenceNode):
        return bool(node.value)
    below = [((*prefix, *key.value.split(".")), value) for key, value in _pairs(node)]
    return any(
        _lists_a_block(value, target, path)
        for path, value in below
        if len(path) < len(target) and target[: len(path)] == path
    )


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
