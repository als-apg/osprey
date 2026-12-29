"""The small git repositories the release-history suites tag and judge."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path

from tests.upgrade.entry_steps import write_files


def git(repo: Path, *args: str) -> str:
    """What the git command *args* prints in *repo*, with an identity of its own."""
    identity = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")
    return subprocess.run(
        ["git", *identity, "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()


def commit(repo: Path, files: Mapping[str, str] | None = None) -> None:
    """Write *files* into *repo* and commit all that changed there."""
    write_files(repo, files or {})
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "change")
