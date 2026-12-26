"""Delete the retired ``requires_osprey_version`` key from every profile layer in the repository."""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_KEY = re.compile(r"^requires_osprey_version\s*:")
#: The key in a file that cannot be read or holds no mapping.
_MENTION = re.compile(r"(?<![\w/-])requires_osprey_version(?![\w/-])")
_COMMENT = re.compile(r"""("[^"\n]*"|'[^'\n]*')|(?<!\S)#.*""")
#: The base a file names, also one that is not valid YAML.
_EXTENDS = re.compile(
    r"""(?<!\S)#.*|(?<![\w./-])extends["']?\s*:(?:\s*(?:\[|[-&!|>]\S*(?=\s)|#.*))*"""
    r"""\s*["']?([^"'#\r\n,\]}]+)"""
)
_EMITTED_COMMENT = "# Minimum OSPREY release that understands this profile's keys."
_LAYER_DIRS = ("tiers", "personas", "profiles")  # retired-spelling
_YAML_SUFFIXES = (".yml", ".yaml")


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    changes: dict[str, bytes | None] = {}
    left: list[str] = []
    for path in _profile_files(root):
        # A byte that is no UTF-8 is carried through as it is.
        text = path.read_bytes().decode("utf-8", errors="surrogateescape")
        stripped = _without_key(text) if _inside(path, root) else text
        rel = path.relative_to(root).as_posix()
        if _holds(stripped):
            left.append(f"`{rel}`")
        elif stripped != text:
            changes[rel] = stripped.encode("utf-8", errors="surrogateescape")
    if left:
        raise ValueError(
            f"{', '.join(left)} still holds `requires_osprey_version` where the step does not "
            "delete it; delete the key there by hand, in the file a link points to"
        )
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
        if not path.is_file() or path in found or not path.is_relative_to(root):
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
        text = path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore")
        document = yaml.safe_load(text)
    except _UNREADABLE:
        return [base.strip() for base in _EXTENDS.findall(text) if base]
    if not isinstance(document, dict):
        return []
    bases = document.get("extends")
    if isinstance(bases, str):
        return [bases]
    if isinstance(bases, list):
        return [base for base in bases if isinstance(base, str)]
    return []


def _holds(text: str) -> bool:
    """Whether *text* holds the key, or seems to where it reads as no mapping."""
    try:
        document = yaml.safe_load(text)
    except _UNREADABLE:
        document = text
    if isinstance(document, dict):
        return "requires_osprey_version" in document
    text = _COMMENT.sub(r"\1", text.replace("\0", ""))
    return document is not None and _MENTION.search(text) is not None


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
