"""Delete the retired ``requires_osprey_version`` key from every profile layer in the repository."""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, LookupError, AttributeError)

_KEY = re.compile(r"^requires_osprey_version\s*:")
_EMITTED_COMMENT = "# Minimum OSPREY release that understands this profile's keys."
_LAYER_DIRS = ("tiers", "personas", "profiles")  # retired-spelling
_YAML_SUFFIXES = (".yml", ".yaml")


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    changes: dict[str, bytes | None] = {}
    for path in _profile_files(root):
        text = path.read_text(encoding="utf-8")
        stripped = _without_key(text)
        if stripped != text:
            changes[path.relative_to(root).as_posix()] = stripped.encode("utf-8")
    return changes


def _profile_files(root: Path) -> list[Path]:
    """``profile.yml``, its in-repository ``extends`` chain, and every layer and variant file."""
    found: list[Path] = []
    pending = [root / "profile.yml"]
    for dirname in _LAYER_DIRS:
        layer_dir = root / dirname
        if layer_dir.is_dir():
            pending.extend(
                sorted(
                    p
                    for p in layer_dir.iterdir()
                    if p.is_file() and p.suffix in _YAML_SUFFIXES and not p.name.startswith(".")
                )
            )
    while pending:
        path = pending.pop(0)
        if not path.is_file() or path in found or not _inside(path, root):
            continue
        found.append(path)
        # A base is named relative to its layer; normalised, ``../base.yml`` is
        # keyed and deduplicated as the path inside the repository it names.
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


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return not path.is_symlink()


def _extends(path: Path) -> list[str]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except _UNREADABLE:
        return []
    if not isinstance(document, dict):
        return []
    bases = document.get("extends")
    if isinstance(bases, str):
        return [bases]
    if isinstance(bases, list):
        return [base for base in bases if isinstance(base, str)]
    return []


def _without_key(text: str) -> str:
    """*text* without the top-level key, its indented continuation and its emitted comment."""
    lines = text.splitlines(keepends=True)
    kept: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not _KEY.match(line):
            kept.append(line)
            index += 1
            continue
        if kept and kept[-1].startswith(_EMITTED_COMMENT):
            kept.pop()
        index += 1
        while index < len(lines) and lines[index][:1] in (" ", "\t") and lines[index].strip():
            index += 1
    return "".join(kept)
