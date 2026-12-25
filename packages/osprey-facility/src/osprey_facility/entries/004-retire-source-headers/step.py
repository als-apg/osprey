"""Delete the retired top-level ``schema:`` header from the facility sources that carried one.

The set is frozen here: the single files and keyed directories the facility
reader reads as mappings, plus the fixes file, each under its format-2
spelling and its current one, hidden files included, as the reader reads
them. The header is found as the reader finds it (a top-level ``schema`` key
of the parsed document) and removed by deleting its line and that line's
indented continuation; every other byte stays. A source that is a symbolic
link, or lies under one, is never rewritten through the link. A header that
deleting its line does not remove is refused naming the file, so the tree is
never stamped with a header left in it.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, LookupError, AttributeError)

#: The single-file sources, relative to the facility root.
_FILES = (
    "identity.yaml",
    "limits.yaml",
    "seeds.yaml",
    "simulation/seeds.yaml",
    "simulation/behaviours.yaml",
    "fixes.yaml",
    "provenance/fixes.yaml",
    "policy.yaml",
    "provenance/policy.yaml",
)

#: The keyed directories, each holding one ``<key>.yaml`` source per key.
_KEYED_DIRS = (
    "scenarios",
    "simulation/scenarios",
    "measurement",
    "simulation/measurement",
)

_HEADER_LINE = re.compile(r"^schema[ \t]*:")

#: What :func:`_load` returns for text that does not parse; the reader reports it.
_UNPARSED = object()


def plan(root: Path) -> dict[str, bytes | None]:
    changes: dict[str, bytes | None] = {}
    for path in _sources(root):
        rel = path.relative_to(root).as_posix()
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue
        document = _load(text)
        if not isinstance(document, dict) or "schema" not in document:
            continue
        stripped = _without_header(text)
        expected = {key: value for key, value in document.items() if key != "schema"}
        if not _loads_as(stripped, expected):
            raise ValueError(
                f"{rel}: its `schema:` header is not a line of its own that can be deleted; "
                f"remove the `schema:` key from {rel} by hand"
            )
        changes[rel] = stripped.encode("utf-8")
    return changes


def _sources(root: Path) -> list[Path]:
    found = [root / rel for rel in _FILES]
    for dirname in _KEYED_DIRS:
        directory = root / dirname
        if directory.is_dir():
            found.extend(sorted(directory.glob("*.yaml")))
    return [path for path in found if path.is_file() and not _through_link(path, root)]


def _through_link(path: Path, root: Path) -> bool:
    """Whether ``path`` is a symbolic link or lies under one inside ``root``.

    The reader follows such a link, but the step never rewrites through one:
    the header is left where the link points, for the person to delete.
    """
    parts = path.relative_to(root).parts
    return any(root.joinpath(*parts[:depth]).is_symlink() for depth in range(1, len(parts) + 1))


def _load(text: str) -> object:
    """The parsed document, or ``_UNPARSED`` when *text* does not parse."""
    try:
        return yaml.safe_load(text)
    except _UNREADABLE:
        return _UNPARSED


def _loads_as(text: str, expected: dict) -> bool:
    after = _load(text)
    try:
        return (after if after is not None else {}) == expected
    except RecursionError:  # a block that holds itself has no end to compare
        return False


def _without_header(text: str) -> str:
    """*text* without its top-level ``schema:`` lines and their indented continuation."""
    lines = text.splitlines(keepends=True)
    kept: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not _HEADER_LINE.match(line):
            kept.append(line)
            continue
        while index < len(lines) and lines[index][:1] in (" ", "\t") and lines[index].strip():
            index += 1
    return "".join(kept)
