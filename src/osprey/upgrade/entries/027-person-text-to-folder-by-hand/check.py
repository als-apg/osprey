"""The persons whose own text still stands outside their folder.

Every such file counts, whatever the reason it was left. A loose file named
after somebody without a person file is not a person's text and is not listed.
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


def remaining(root: Path) -> list[str]:
    """One sentence per person, by name."""
    context, users = root / _CONTEXT, root / _USERS
    if not (context.is_dir() and users.is_dir()):
        return []
    people = {
        path.stem
        for path in users.iterdir()
        if path.suffix == ".yml" and not path.name.startswith(".") and path.is_file()
    }
    return [
        _left(context, path.stem)
        for path in sorted(context.iterdir())
        if path.suffix == ".md" and path.name != _SHARED and path.stem in people
        if path.is_symlink() or path.is_file()
    ]


def _left(context: Path, name: str) -> str:
    old, new = f"{_CONTEXT}/{name}.md", f"{_CONTEXT}/{name}/{_TEXT}"
    if os.path.lexists(context / name / _TEXT):
        return (
            f"`{old}` and `{new}` both exist; put the text {name!r} should have in "
            f"`{new}` and delete `{old}`"
        )
    return f"`{old}` is still in the retired place; move its text to `{new}`"
