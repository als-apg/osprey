"""Rename the profile key `ring` to `machine`."""

from __future__ import annotations

from pathlib import Path


def plan(root: Path) -> dict[str, bytes | None]:
    profile = root / "profile.yml"
    if not profile.is_file():
        return {}
    lines = profile.read_text(encoding="utf-8").splitlines(keepends=True)
    renamed = [
        "machine:" + line[len("ring:") :] if line.startswith("ring:") else line for line in lines
    ]
    if renamed == lines:
        return {}
    return {"profile.yml": "".join(renamed).encode("utf-8")}
