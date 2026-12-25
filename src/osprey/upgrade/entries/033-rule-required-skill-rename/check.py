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
_EXTENDS = re.compile(r"""^\ufeff?(["']?)extends\1\s*:[ \t]*["']?([^"'#\r\n]+)""", re.MULTILINE)

_ENTRY = re.compile(r"(?<![\w/-])skills/([\w-]+)(?![\w/-])")


def remaining(root: Path) -> list[str]:
    root = Path(os.path.normpath(root))
    replacing = {name for name in _REQUIRED if (root / _SKILLS_DIR / name).is_dir()}
    left: list[str] = []
    for name, text in _documents(root) if replacing else ():
        try:
            tree = yaml.compose(text, Loader=yaml.SafeLoader)
        except yaml.YAMLError:
            left.extend(
                f"`{name}` is not valid YAML and names `{found.group()}` on line {number}: "
                "repair the file, then rename the skill."
                for number, line in _code_lines(text)
                for found in _ENTRY.finditer(line)
                if found.group(1) in replacing
            )
            continue
        for field, value in _pairs(tree):
            if field.value != _FIELD or not isinstance(value, yaml.SequenceNode):
                continue
            for item in value.value:
                skill = _replaced(item, replacing)
                if skill is not None:
                    left.append(
                        f"`{name}` line {item.start_mark.line + 1} lists `{_FIELD}/{skill}`, "
                        f"which replaces OSPREY's `{skill}` skill: rename "
                        f"`{_SKILLS_DIR}/{skill}/` and this entry, for example to "
                        f"`<facility>-{skill}`."
                    )
    return left


def _replaced(item: yaml.Node, replacing: set[str]) -> str | None:
    if not isinstance(item, yaml.ScalarNode):
        return None
    head, _, skill = item.value.partition("/")
    return skill if head == _FIELD and skill in replacing else None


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
        yield number, line.partition("#")[0]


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
        text = path.read_bytes().decode("utf-8", errors="replace")
        yield path.relative_to(root).as_posix(), text
        for base in _bases(text):
            target = Path(os.path.normpath(anchor / base))
            pending.append((target, target.parent))


def _bases(text: str) -> list[str]:
    """What *text* extends, read also from a file that is not valid YAML."""
    try:
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError:
        return [found.group(2).strip() for found in _EXTENDS.finditer(text)]
    return [
        base.value
        for key, value in _pairs(tree)
        if key.value == "extends"
        for base in (value.value if isinstance(value, yaml.SequenceNode) else (value,))
        if isinstance(base, yaml.ScalarNode)
    ]
