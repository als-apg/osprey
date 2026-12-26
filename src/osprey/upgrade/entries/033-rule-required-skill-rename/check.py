"""Every listed skill of the deployment that takes the name of one OSPREY's rules require.

A folder no ``skills:`` list selects replaces nothing and is not counted, nor
is an entry with no folder behind it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

import yaml

#: The OSPREY skills a rule that is always read sends the agent to.
_REQUIRED = (
    "artifacts",
    "control-system-connections",
    "diagnose",
    "pyaml-tools",
    "reported-events",
    "test-ioc-safety",
)
_FIELD = "skills"
_SKILLS_DIR = "agent/skills"
_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")
_MERGE_TAG = "tag:yaml.org,2002:merge"
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)

_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
_ENTRY = re.compile(r"(?<![\w/-])skills/([\w-]+)(?![\w/-])")


def remaining(root: Path) -> list[str]:
    root = Path(os.path.normpath(root))
    replacing = {name for name in _REQUIRED if (root / _SKILLS_DIR / name).is_dir()}
    left: list[str] = []
    for name, text in _documents(root) if replacing else ():
        try:
            tree = _tree(text, (_FIELD,))
        except (yaml.YAMLError, ValueError, OverflowError) as fault:
            left.extend(
                f"`{name}` {_why(fault)} and names `{found.group()}` on line {number}: "
                "repair the file, then rename the skill."
                for number, line in _code_lines(text)
                for found in _ENTRY.finditer(line)
                if found.group(1) in replacing
            )
            continue
        for field, value in _pairs(tree):
            if field.value != _FIELD:
                continue
            for item in _items(value):
                skill = _replaced(item, replacing)
                if skill is not None:
                    left.append(
                        f"`{name}` line {item.start_mark.line + 1} lists `{_FIELD}/{skill}`, "
                        f"which replaces OSPREY's `{skill}` skill: rename "
                        f"`{_SKILLS_DIR}/{skill}/` and this entry, for example to "
                        f"`<facility>-{skill}`."
                    )
    return left


def _items(node: yaml.Node, depth: int = 4) -> list[yaml.Node]:
    """The entries of a list, also of one that stands inside another collection."""
    if isinstance(node, yaml.MappingNode):
        below = [part for pair in node.value for part in pair]
    else:
        below = node.value if isinstance(node, yaml.SequenceNode) else []
    return [found for item in below for found in _items(item, depth - 1)] if below and depth else [node]


def _replaced(item: yaml.Node, replacing: set[str]) -> str | None:
    if not isinstance(item, yaml.ScalarNode):
        return None
    head, _, skill = item.value.partition("/")
    return skill if head == _FIELD and skill in replacing else None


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
