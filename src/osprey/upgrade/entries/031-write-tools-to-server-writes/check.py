"""Every profile document that lists tools under ``control_system.write_tools``.

An empty list names no tool and is not counted. The key counts however it is
spelled, also in a file that is not valid YAML.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

import yaml

_TARGET = ("control_system", "write_tools")
_KEY = ".".join(_TARGET)
_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")
_MERGE_TAG = "tag:yaml.org,2002:merge"
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)

_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
_LEAF = re.compile(r"""(?<![\w/-])write_tools(?=["']?\s*(?::|$))""")


def remaining(root: Path) -> list[str]:
    root = Path(os.path.normpath(root))
    left: list[str] = []
    for name, text in _documents(root):
        try:
            tree = _tree(text, ("config", *_TARGET))
        except (yaml.YAMLError, ValueError, OverflowError) as fault:
            left.extend(
                f"`{name}` {_why(fault)} and names `{_KEY}` on line {number}: repair the "
                "file, then name each tool in its server's `writes:` list."
                for number, line in _code_lines(text)
                if _LEAF.search(line)
            )
            continue
        for key, value in _spelled(tree, ("config", *_TARGET)):
            if not _states_tools(value):
                continue
            tools = _tools(value)
            what = f"lists {tools} under" if tools else "sets"
            left.append(
                f"`{name}` line {key.start_mark.line + 1} {what} `{_KEY}`: name each tool in "
                "`mcp_servers.<server>.writes` of the server that provides it, then delete "
                "the key."
            )
    return left


def _states_tools(value: yaml.Node) -> bool:
    if isinstance(value, yaml.ScalarNode):
        return value.tag != "tag:yaml.org,2002:null" and value.value != ""
    return bool(value.value)


def _tools(value: yaml.Node) -> str:
    items = value.value if isinstance(value, yaml.SequenceNode) else ()
    return ", ".join(f"`{item.value}`" for item in items if isinstance(item, yaml.ScalarNode))


def _spelled(
    node: yaml.Node | None, target: tuple[str, ...], prefix: tuple[str, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """Every pair under *node* that states *target*: its key and its value.

    A key may hold one segment of the path or several, dotted, and a merged
    (``<<``) mapping counts where it is merged.
    """
    for key, value in _pairs(node):
        path = (*prefix, *key.value.split("."))
        if path == target:
            yield key, value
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


def _code_lines(text: str) -> Iterator[tuple[int, str]]:
    """The numbered lines of a file that does not parse, comments cut off."""
    for number, line in enumerate(text.splitlines(), start=1):
        yield number, _COMMENT.sub(r"\1", line)


# ── Which files ──────────────────────────────────────────────────────────────


def _documents(root: Path) -> Iterator[tuple[str, str]]:
    """The name and text of each profile document, every ``extends`` base inside *root* too."""
    pending = [(root / "profile.yml", root)]
    for name in _LAYER_DIRS:
        directory = root / name
        # An overlay in ``profiles/`` names its base from the root, a login file from its folder.
        anchor = root if name == "profiles" else directory
        if directory.is_dir():
            pending.extend(
                (child, anchor)
                for child in sorted(directory.iterdir())
                if child.suffix in _YAML_SUFFIXES and not child.name.startswith(".")
            )
    seen: set[Path] = set()
    while pending:
        path, anchor = pending.pop(0)
        if path in seen or not path.is_relative_to(root) or not path.is_file():
            continue
        seen.add(path)
        text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
        yield path.relative_to(root).as_posix(), text
        for base in _bases(text):
            target = Path(os.path.normpath(anchor / base))
            pending.append((target, target.parent))


def _bases(text: str) -> list[str]:
    """What *text* extends, read also from a file that is not valid YAML."""
    try:
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, ValueError, OverflowError):
        return [base.strip() for base in _EXTENDS.findall(text) if base]
    return [
        base.value
        for key, value in _pairs(tree)
        if key.value == "extends"
        for base in (value.value if isinstance(value, yaml.SequenceNode) else (value,))
        if isinstance(base, yaml.ScalarNode)
    ]
