"""Every channel directory key a profile file still states under its old name.

Reads what the build reads: the parsed ``config:`` and ``exclude: config:``
blocks of ``profile.yml``, its ``extends`` chain, and every login and variant
file, links and files outside this repository included. A file that is not
valid YAML names nothing here but what it extends; the build refuses it by
itself.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, LookupError, AttributeError)

#: Each retired key path and the path that replaced it.
_RENAMED = (
    (("pv_directory",), ("channel_directory",)),
    (
        ("pv_directory", "display", "ioc_health_suffixes"),
        ("channel_directory", "display", "server_health_suffixes"),
    ),
    (
        ("channel_directory", "display", "ioc_health_suffixes"),
        ("channel_directory", "display", "server_health_suffixes"),
    ),
    (
        ("claude_code", "servers", "pv-directory"),
        ("claude_code", "servers", "channel-directory"),
    ),
)

_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")
#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(r"""^\ufeff?(["']?)extends\1\s*:[ \t]*["']?([^"'#\r\n]+)""", re.MULTILINE)


def remaining(root: Path) -> list[str]:
    """One sentence per key still spelled the old way, by file."""
    root = Path(os.path.normpath(root))
    left: list[str] = []
    for path, document in _profile_documents(root):
        where = Path(os.path.relpath(path, root)).as_posix()
        exclude = document.get("exclude")
        blocks = [("config", document.get("config"))]
        if isinstance(exclude, dict):
            blocks.append(("exclude: config", exclude.get("config")))
        for block, config in blocks:
            for spelled, new in _old_keys(config):
                left.append(
                    f"`{where}`: `{block}: {spelled}` is retired; state it as `{new}`, "
                    "and delete the old key"
                )
    return left


def _old_keys(config: object) -> list[tuple[str, str]]:
    """Each old key as written (``a.b: c``) and the dotted key that replaced it."""
    found: list[tuple[str, str]] = []
    for old, new in _RENAMED:
        for spelled, below in _spellings(config, old):
            found.append((spelled, ".".join((*new, *below))))
    return found


def _spellings(node: object, target: tuple[str, ...]) -> Iterator[tuple[str, tuple[str, ...]]]:
    """Every key that spells *target*'s last segment, and the segments it spells below it."""
    if not isinstance(node, dict):
        return
    for key, value in node.items():
        if not isinstance(key, str):
            continue
        parts = tuple(key.split("."))
        if parts[: len(target)] == target:
            yield key, parts[len(target) :]
        elif parts == target[: len(parts)]:
            for inner, below in _spellings(value, target[len(parts) :]):
                yield f"{key}: {inner}", below


def _profile_documents(root: Path) -> list[tuple[Path, dict]]:
    """``profile.yml``, its ``extends`` chain, and every login and variant file with its own."""
    seen: list[Path] = []
    documents: list[tuple[Path, dict]] = []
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
        if path in seen or not path.is_file():
            continue
        seen.append(path)
        text = path.read_bytes().decode("utf-8", errors="replace")
        try:
            document = yaml.safe_load(text)
        except _UNREADABLE:
            named = _EXTENDS.search(text)
            document = {"extends": named.group(2).strip()} if named else None
        if not isinstance(document, dict):
            continue
        documents.append((path, document))
        base = document.get("extends")
        if isinstance(base, str):
            pending.extend(Path(os.path.normpath(at / base)) for at in _anchors(path, root))
    return documents


def _anchors(path: Path, root: Path) -> list[Path]:
    """The directories an ``extends`` of *path* is looked up from.

    A build lays a variant over ``profile.yml`` before it follows ``extends``, so
    a variant names its base from the root.
    """
    return [path.parent, root] if path.parent == root / "profiles" else [path.parent]
