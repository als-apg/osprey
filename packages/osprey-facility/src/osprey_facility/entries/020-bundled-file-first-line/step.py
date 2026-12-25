"""Give the files an earlier facility import created the first line the import writes today.

The import knows a file it created by its first line. A file that opens with the
former line gets the current one; every other byte stays, the line's own ending
included. The line counts only when it is the whole first line, or in Markdown
that opens with frontmatter the whole second one.

Every ``.yaml``, ``.yml`` and ``.md`` file of the tree is looked at, except those
no first line decides about: a layer under ``imported/`` and the ``index.md``
files under ``knowledge/``. A file that cannot be read, is a symbolic link, lies
under one, or lies in another git repository is left.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

_FORMER = b"# Seeded once by the mml import; edit this file by hand."
_CURRENT = b"# Seeded once by the facility import; edit this file by hand."

_SUFFIXES = frozenset({".yaml", ".yml", ".md"})
_LAYERS = "imported"
_KNOWLEDGE = "knowledge"
_INDEX = "index.md"

#: The start of a file up to the end of the former line. A line ends at a
#: newline, a carriage return or both, as Python reads text.
_LINE = re.escape(_FORMER) + rb"(?=[\r\n]|\Z)"
_OPENING = re.compile(rb"()" + _LINE)
_MARKDOWN_OPENING = re.compile(rb"((?:---(?:\r\n|\r|\n))?)" + _LINE)


def plan(root: Path) -> dict[str, bytes | None]:
    changes: dict[str, bytes | None] = {}
    for path in _files(root):
        opening = _MARKDOWN_OPENING if path.suffix == ".md" else _OPENING
        try:
            data = path.read_bytes()
        except OSError:
            continue
        found = opening.match(data)
        if found:
            rel = path.relative_to(root).as_posix()
            changes[rel] = found[1] + _CURRENT + data[found.end() :]
    return changes


def _files(root: Path) -> Iterator[Path]:
    """The files of this repository whose first line says whether the import created them."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        top = here == root
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name != ".git"
            and not (top and name == _LAYERS)
            and not os.path.lexists(here / name / ".git")
        )
        in_knowledge = here.relative_to(root).parts[:1] == (_KNOWLEDGE,)
        for name in sorted(filenames):
            path = here / name
            if path.suffix not in _SUFFIXES or (in_knowledge and name == _INDEX):
                continue
            if path.is_file() and not path.is_symlink():
                yield path
