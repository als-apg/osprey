"""What is left of moving the agent prompts under `agent/`."""

from __future__ import annotations

from pathlib import Path


def remaining(root: Path) -> list[str]:
    left = []
    if (root / "prompts" / "system.md").exists():
        left.append("Move `prompts/system.md` to `agent/system.md`.")
    if not (root / "agent" / "system.md").is_file():
        left.append("Write the system prompt at `agent/system.md`.")
    return left
