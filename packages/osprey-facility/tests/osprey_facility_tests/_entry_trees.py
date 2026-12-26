"""What the entry tests share: laying a facility tree, and a step's work on one file."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Mapping
from pathlib import Path

#: The facility files that hold a mapping; every other one holds a list.
MAPPINGS = ("limits.yaml", "provenance/fixes.yaml")
#: What keeps a facility file from being read.
BROKEN = ["unclosed", "dangling-link", "dangling-directory", "directory", "wrong-shape"]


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


def break_file(root: Path, rel: str, fault: str) -> None:
    """Put at *rel*, or at its folder, what stands there and cannot be read."""
    path = root / rel
    if fault == "unclosed":
        write_file(root, rel, "x: [unclosed\n")
    elif fault == "wrong-shape":
        # A list where the file is a mapping, a mapping where it is a list.
        write_file(root, rel, "- {id: x}\n" if rel in MAPPINGS else "x: {id: x}\n")
    elif fault == "directory":
        path.unlink(missing_ok=True)
        path.mkdir(parents=True)
    else:
        link = path if fault == "dangling-link" or path.parent == root else path.parent
        if link.is_dir():
            shutil.rmtree(link)
        link.unlink(missing_ok=True)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(root.parent / "nowhere")
