"""Every login password a profile document declares under ``env.defaults``.

Only the names of the keys are ever printed, never a value.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

import yaml

_TARGET = ("env", "defaults")
_PASSWORD_PREFIX = "OSPREY_AUTH_PW_"  # noqa: S105 -- names an environment variable, holds no secret
_HASH_PREFIX = "OSPREY_AUTH_PW_HASH_"
_ROSTER_KEY = "modules.web_terminals.users"
_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")
_MERGE_TAG = "tag:yaml.org,2002:merge"
_EXTENDS = re.compile(r"""^\ufeff?(["']?)extends\1\s*:[ \t]*["']?([^"'#\r\n]+)""", re.MULTILINE)

_NAME = re.compile(r"""(?:^|[\s{,"'])(OSPREY_AUTH_PW_(?!HASH_)\w+)["']?\s*:""")


def remaining(root: Path) -> list[str]:
    root = Path(os.path.normpath(root))
    left: list[str] = []
    for name, text in _documents(root):
        try:
            tree = yaml.compose(text, Loader=yaml.SafeLoader)
        except yaml.YAMLError:
            left.extend(
                f"`{name}` is not valid YAML and names `{found.group(1)}` on line {number}: "
                "repair the file, then remove the password from `env.defaults`."
                for number, line in _code_lines(text)
                for found in _NAME.finditer(line)
            )
            continue
        for _key, defaults in _spelled(tree, _TARGET):
            left.extend(
                f"`{name}` line {key.start_mark.line + 1} declares `{key.value}` under "
                f"`env.defaults`: write a public starting password as `password:` on the "
                f"login's entry in `{_ROSTER_KEY}`, and delete this default."
                for key, _value in _pairs(defaults)
                if key.value.startswith(_PASSWORD_PREFIX) and not key.value.startswith(_HASH_PREFIX)
            )
    return left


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
