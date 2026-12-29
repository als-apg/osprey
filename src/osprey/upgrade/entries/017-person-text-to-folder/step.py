"""Move each person's own text into that person's folder.

Only text for a name with a person file is a person's; any other loose file in
the directory is left alone. Text also stays where it is when the new place
holds other text, or when a directory on the way is a link, a plain file or a
git repository of its own.
"""

from __future__ import annotations

import os
from pathlib import Path

#: Where the texts live, and the shared text beside them that is nobody's own.
_CONTEXT = "agent/context"
_SHARED = "base.md"
#: A person's text inside their folder; the retired place is ``<user>.md``.
_TEXT = "extra.md"
_USERS = "users"


def plan(root: Path) -> dict[str, bytes | str | None]:
    context = root / _CONTEXT
    if not (_is_own_directory(root / "agent") and _is_own_directory(context)):
        return {}
    changes: dict[str, bytes | str | None] = {}
    people = _people(root)
    for flat in sorted(context.iterdir()):
        name = flat.stem
        if flat.suffix != ".md" or flat.name == _SHARED or name not in people:
            continue
        folder = context / name
        if not flat.is_file():
            continue
        if os.path.lexists(folder) and not _is_own_directory(folder):
            continue
        old, new = f"{_CONTEXT}/{name}.md", f"{_CONTEXT}/{name}/{_TEXT}"
        slot = folder / _TEXT
        if os.path.lexists(slot):
            # A linked slot may lead back to the old file, so it is never the kept copy.
            if slot.is_file() and not slot.is_symlink() and _same(slot, flat):
                changes[old] = None
        elif flat.is_symlink():
            # One directory deeper a relative link would lead elsewhere: keep the text.
            changes[new] = flat.read_bytes()
            changes[old] = None
        else:
            changes[new] = old
    return changes


def _people(root: Path) -> set[str]:
    """The names with a person file, as their file names spell them."""
    users = root / _USERS
    if not users.is_dir():
        return set()
    return {
        path.stem
        for path in users.iterdir()
        if path.suffix == ".yml" and not path.name.startswith(".") and path.is_file()
    }


def _same(slot: Path, flat: Path) -> bool:
    return slot.read_bytes() == flat.read_bytes()


def _is_own_directory(path: Path) -> bool:
    """Whether *path* is a real directory belonging to the deployment's own repository."""
    return path.is_dir() and not path.is_symlink() and not os.path.lexists(path / ".git")
