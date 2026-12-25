"""What the entry tests share: laying a facility tree, and a step's work on one file."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path


def write_file(root: Path, rel: str, data: str | bytes) -> Path:
    """Write *data* to *rel* under *root*, line endings as given; the file's path."""
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    return path


def write_files(root: Path, files: Mapping[str, str]) -> Path:
    """Write each ``{rel: text}`` of *files* under *root*; *root*."""
    for rel, text in files.items():
        write_file(root, rel, text)
    return root


def text_after(
    plan: Callable[[Path], dict[str, bytes | None]], root: Path, rel: str, text: str
) -> str:
    """The *text* of *rel* after the step *plan*, which then has no more work on it."""
    path = write_file(root, rel, text)
    changes = plan(root)
    if changes:
        assert list(changes) == [rel]
        rewritten = changes[rel]
        assert rewritten is not None
        path.write_bytes(rewritten)
        assert plan(root) == {}
    return path.read_bytes().decode("utf-8")
