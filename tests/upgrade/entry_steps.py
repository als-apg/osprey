"""What the entry tests share: laying a tree, applying a step, and comparing trees."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from osprey_facility.ledger import apply_plan, check_plan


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


def git_repository(path: Path) -> None:
    """Make *path* a directory every step takes for another git repository."""
    (path / ".git").mkdir(parents=True)


def apply_step(plan: Callable[[Path], Any], root: Path) -> list[str]:
    """Apply *plan* to *root* as the upgrade does; the paths it changed.

    A second run on the tree it leaves finds no work.
    """
    changes = plan(root)
    apply_plan(check_plan(changes, root))
    assert plan(root) == {}
    return sorted(changes)


def snapshot(root: Path) -> dict[str, tuple[bytes | None, int]]:
    """Every directory, file and link under *root*, with its bytes or target and its mode."""
    found: dict[str, tuple[bytes | None, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        for name in dirnames:
            path = here / name
            link = os.readlink(path).encode() if path.is_symlink() else None
            found[path.relative_to(root).as_posix() + "/"] = (link, path.lstat().st_mode)
        for name in filenames:
            path = here / name
            data = os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
            found[path.relative_to(root).as_posix()] = (data, path.lstat().st_mode)
    return found
