"""Whether the behaviours file still stands at its old path, ``simulation/seeds.yaml``."""

from __future__ import annotations

import os
from pathlib import Path

_OLD = "simulation/seeds.yaml"
_NEW = "simulation/behaviours.yaml"


def remaining(root: Path) -> list[str]:
    """One sentence while anything stands at the old path."""
    if not os.path.lexists(root / _OLD):
        return []
    if os.path.lexists(root / _NEW):
        return [
            f"`{_OLD}` and `{_NEW}` both exist; put what you want to keep in `{_NEW}` "
            f"and delete `{_OLD}`"
        ]
    return [f"`{_OLD}` is still at its old path; rename it to `{_NEW}`"]
