"""Rename ``simulation/seeds.yaml`` to ``simulation/behaviours.yaml``.

The file, or the link standing at its path, moves as it is. It stays, for the
by-hand entry that follows to name, when something already stands at the new
path, when a directory stands at the old one, and when ``simulation/`` is a
symbolic link or another git repository.
"""

from __future__ import annotations

import os
from pathlib import Path

_OLD = "simulation/seeds.yaml"
_NEW = "simulation/behaviours.yaml"


def plan(root: Path) -> dict[str, bytes | str | None]:
    old, simulation = root / _OLD, root / "simulation"
    if not os.path.lexists(old) or os.path.lexists(root / _NEW):
        return {}
    if simulation.is_symlink() or os.path.lexists(simulation / ".git"):
        return {}
    if old.is_dir() and not old.is_symlink():
        return {}
    return {_NEW: _OLD}
