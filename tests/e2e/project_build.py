"""The one place an end-to-end lane runs ``osprey init`` and ``osprey build``.

A benchmark cell describes the model it serves through a catalog overlay
(:func:`tests.e2e.provider.apply_catalog_overlay`), and the overlay has to be
written between the two verbs: after ``osprey init`` put the provider catalog
in the repo, before ``osprey build`` renders it. A lane that ran the verbs
itself would build without it and say nothing, so every project an agentic
test queries is built here, and ``tests/test_e2e_catalog_overlay.py`` fails a
module in a cell's reach that spells ``osprey init`` on its own.

No pytest fixtures and no SDK import, so the stack builders can use it too.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from tests.e2e.provider import apply_catalog_overlay


def _run_verb(verb: str, args: Sequence[str], *, timeout: int, cwd: Path | None) -> None:
    """Run one ``osprey`` verb, failing loudly with both streams on a non-zero exit.

    Through ``subprocess`` rather than Click's ``CliRunner``: the CLI builds a
    terminal-aware ``rich.Console`` that closes the wrapper ``CliRunner``
    substitutes for stdout, and an e2e fixture should exercise the entry point
    real users invoke. ``CLAUDECODE`` is cleared so a run started from inside
    an agent session behaves like one started from a shell.
    """
    result = subprocess.run(
        [sys.executable, "-m", "osprey.cli.main", verb, *args],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "CLAUDECODE": ""},
    )
    assert result.returncode == 0, (
        f"osprey {verb} failed (exit {result.returncode}):\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )


def init_and_build(
    repo: Path,
    init_args: Sequence[str],
    *,
    build_args: Sequence[str] = ("--skip-deps", "--skip-lifecycle"),
    init_timeout: int = 180,
    build_timeout: int = 300,
    cwd: Path | None = None,
    pre_build: Callable[[Path], None] | None = None,
) -> Path:
    """``osprey init`` then ``osprey build`` for one deployment repo.

    Between the two verbs the cell's catalog overlay is written into the
    repo's ``providers.yml`` and then ``pre_build`` runs, so both edits are in
    the source zone the build renders.

    Args:
        repo: The deployment repo root the init arguments name.
        init_args: Everything after ``osprey init``, the repo path included.
        build_args: Everything after ``osprey build --repo <repo>``.
        init_timeout: Seconds ``osprey init`` may take.
        build_timeout: Seconds ``osprey build`` may take.
        cwd: Directory both verbs run in; the caller's when ``None``.
        pre_build: Called with the repo between the two verbs, after the
            overlay: the one moment a lane can edit the repo and have the
            build render that edit.

    Returns:
        ``repo``.
    """
    _run_verb("init", init_args, timeout=init_timeout, cwd=cwd)
    apply_catalog_overlay(repo)
    if pre_build is not None:
        pre_build(repo)
    _run_verb("build", ["--repo", str(repo), *build_args], timeout=build_timeout, cwd=cwd)
    return repo
