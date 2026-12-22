"""What a deployment root still holds in the layout before deployment format 2.

The old paths are the ones in this entry's ``guide.md`` table. An old path at
the root counts when it is a file, or a directory holding at least one file,
hidden files included. ``data/`` counts while it holds any file but a macOS
``.DS_Store``; what lies in it outside the table's old paths is listed by
name. A ``data:`` line counts in ``profile.yml``, ``tiers/*.yml`` and
``profiles/*.yml``.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

#: Each old path at the root and where it went, relative to the deployment root.
_ROOT_MOVES = (
    ("rules", "agent/rules"),
    ("skills", "agent/skills"),
    ("agents", "agent/agents"),
    ("commands", "agent/commands"),
    ("output-styles", "agent/output-styles"),
    ("hooks", "agent/hooks"),
    ("web-terminal-context", "agent/context"),
    ("watchdogs", "agent/watchdogs"),
    ("mcp_servers", "agent/mcp_servers"),
    ("services", "ops/services"),
    ("project", "ops/project"),
    ("scripts", "ops/scripts"),
    ("osprey.service", "ops/osprey.service"),
    ("ci-extra.yml", "ops/ci-extra.yml"),
)

#: Each old path inside ``data/`` and where it went.
_DATA_MOVES = (
    ("data/code_review", "agent/code_review"),
    ("data/facility", "facility"),
    ("data/landing", "web/landing"),
    ("data/canopy/library", "web/canopy/library"),
    ("data/canopy/collections", "web/canopy/collections"),
    ("data/canopy/theme", "web/canopy/theme"),
    ("data/.runtime", "var/runtime"),
)

#: The benchmark queries' old folder inside a facility tree already at ``facility/``.
_OLD_QUERIES = ("facility/benchmarks/cross_paradigm/queries", "facility/benchmarks/channel_finder")

_DATA = "data"
_CURVE_SUFFIX = "_curve"
_FINDER_FILE = ".DS_Store"


def remaining(root: Path) -> list[str]:
    """One sentence per old path still holding a file, then per ``data:`` line."""
    left = [
        f"`{old}` is still at its old path; move it to `{new}`"
        for old, new in (*_ROOT_MOVES, *_data_moves(root))
        if _holds_a_file(root / old, hidden=True)
    ]
    old, new = _OLD_QUERIES
    if _holds_a_file(root / old, hidden=False):
        left.append(f"`{old}` is still at its old path; move it to `{new}`")
    others = _data_leftovers(root)
    if others:
        names = ", ".join(f"`{name}`" for name in others)
        left.append(
            f"`{_DATA}/` still holds {names}; place each outside `{_DATA}/` (content the render "
            "must see goes under `facility/`) and delete the directory"
        )
    left.extend(
        f"`{document}` line {line} holds `{_DATA}:`; delete the line"
        for document, line in _data_lines(root)
    )
    return left


def _data_moves(root: Path) -> list[tuple[str, str]]:
    """The table's ``data/`` paths, with each ``data/<lane>_curve`` the tree holds."""
    curves = []
    directory = root / _DATA
    if directory.is_dir():
        curves = [
            (f"{_DATA}/{child.name}", f"var/runtime/{child.name}")
            for child in sorted(directory.iterdir())
            if child.name.endswith(_CURVE_SUFFIX)
        ]
    return [*_DATA_MOVES, *curves]


def _holds_a_file(path: Path, *, hidden: bool) -> bool:
    """Whether *path* is a file, or a directory holding one; *hidden* counts dot-names below it."""
    if path.is_file():
        return True
    if not path.is_dir():
        return False
    for directory, subdirs, names in os.walk(path):
        if not hidden:
            subdirs[:] = [name for name in subdirs if not name.startswith(".")]
        if any(
            (hidden or not name.startswith(".")) and os.path.isfile(os.path.join(directory, name))
            for name in names
        ):
            return True
    return False


def _data_leftovers(root: Path) -> list[str]:
    """What ``data/`` holds outside the table's old paths, by path relative to the root."""
    directory = root / _DATA
    if not directory.is_dir() or directory.is_symlink():
        return []
    olds = [old for old, _ in _data_moves(root)]
    found: list[str] = []
    for current, subdirs, names in os.walk(directory):
        rel = Path(current).relative_to(root).as_posix()
        subdirs[:] = sorted(
            name
            for name in subdirs
            if f"{rel}/{name}" not in olds and _holds_content(Path(current) / name)
        )
        inner = [name for name in subdirs if any(old.startswith(f"{rel}/{name}/") for old in olds)]
        found.extend(f"{rel}/{name}/" for name in subdirs if name not in inner)
        subdirs[:] = inner
        found.extend(
            f"{rel}/{name}"
            for name in sorted(names)
            if name != _FINDER_FILE and f"{rel}/{name}" not in olds
        )
    return sorted(found)


def _holds_content(directory: Path) -> bool:
    return any(name != _FINDER_FILE for _, _, names in os.walk(directory) for name in names)


def _profile_documents(root: Path) -> list[Path]:
    documents = [root / "profile.yml"]
    for name in ("tiers", "profiles"):
        directory = root / name
        if directory.is_dir():
            documents.extend(sorted(directory.glob("*.yml")))
    return [document for document in documents if document.is_file()]


def _data_lines(root: Path) -> list[tuple[str, int]]:
    """Each top-level ``data:`` key of the profile documents, as ``(document, line)``."""
    found = []
    for document in _profile_documents(root):
        try:
            tree = yaml.compose(document.read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            continue
        if not isinstance(tree, yaml.MappingNode):
            continue
        found.extend(
            (document.relative_to(root).as_posix(), key.start_mark.line + 1)
            for key, _ in tree.value
            if isinstance(key, yaml.ScalarNode) and key.value == _DATA
        )
    return found
