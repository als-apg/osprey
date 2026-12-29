"""What the retired layer directory still holds.

Every file below it counts, hidden files included, whatever the reason it was
left; a macOS ``.DS_Store`` does not. A link and a git repository of its own
are each one thing to do. An empty directory is nothing left.
"""

from __future__ import annotations

import os
from pathlib import Path

#: The retired layer directory and the one whose files the build reads as logins.
_OLD = "personas"
_NEW = "tiers"
_LOGIN_SUFFIX = ".yml"
_FINDER_FILE = ".DS_Store"


def remaining(root: Path) -> list[str]:
    """One sentence per entry of the retired directory, by name."""
    old, new = root / _OLD, root / _NEW
    if old.is_symlink():
        return [f"`{_OLD}` is a link; put the login files it leads to in `{_NEW}/`, then delete it"]
    if not old.is_dir():
        return []
    if os.path.lexists(old / ".git"):
        return [
            f"`{_OLD}/` is a separate git repository; put its login files in `{_NEW}/`, "
            f"then remove `{_OLD}/`"
        ]
    return [_left(path, new) for path in sorted(old.iterdir()) if _counts(path)]


def _counts(path: Path) -> bool:
    if path.is_dir() and not path.is_symlink():
        return any(name != _FINDER_FILE for _, _, names in os.walk(path) for name in names)
    return path.name != _FINDER_FILE


def _left(path: Path, new: Path) -> str:
    here, there = f"{_OLD}/{path.name}", f"{_NEW}/{path.name}"
    if path.is_dir():
        return f"`{here}/` is a directory, not a login file; move it out of `{_OLD}/`"
    if path.suffix != _LOGIN_SUFFIX and not path.name.startswith("."):
        return (
            f"`{here}` is not a login file, which is named `<name>{_LOGIN_SUFFIX}`; "
            f"move it out of `{_OLD}/`, and not into `{_NEW}/`"
        )
    if os.path.lexists(new / path.name):
        return f"`{here}` and `{there}` both exist; keep one as `{there}` and delete `{here}`"
    return f"`{here}` is still in the retired directory; move it to `{there}`"
