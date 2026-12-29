"""Move every login file of the retired layer directory into ``tiers/``.

A file is moved under its own name, hidden files included. What cannot be
moved stays where it is: a name ``tiers/`` already holds, anything that is not
a login file, and the whole directory when it or ``tiers/`` is a link or a git
repository of its own.
"""

from __future__ import annotations

import os
from pathlib import Path

#: The retired layer directory and the one whose files the build reads as logins.
_OLD = "personas"
_NEW = "tiers"
_LOGIN_SUFFIX = ".yml"
#: What macOS leaves in a directory; deleted, so it never keeps the old one alive.
_FINDER_FILE = ".DS_Store"


def plan(root: Path) -> dict[str, bytes | str | None]:
    old, new = root / _OLD, root / _NEW
    if not _is_own_directory(old) or (os.path.lexists(new) and not _is_own_directory(new)):
        return {}
    changes: dict[str, bytes | str | None] = {}
    for path in sorted(old.iterdir()):
        if not path.is_file():
            continue
        if path.name == _FINDER_FILE:
            changes[f"{_OLD}/{path.name}"] = None
        elif _moves(path) and not os.path.lexists(new / path.name):
            changes[f"{_NEW}/{path.name}"] = f"{_OLD}/{path.name}"
    return changes


def _is_own_directory(path: Path) -> bool:
    """Whether *path* is a real directory belonging to the deployment's own repository."""
    return path.is_dir() and not path.is_symlink() and not os.path.lexists(path / ".git")


def _moves(path: Path) -> bool:
    """A login file, or a hidden file: ``tiers/`` never reads one as a login."""
    return path.suffix == _LOGIN_SUFFIX or path.name.startswith(".")
