#!/usr/bin/env python3
"""Check that upgrade history stays as it was: released entries and corpus snapshots.

``entries`` compares each ledger entry a final release held with the first such
release (``scripts/release_history.py`` says which that is). The whole folder is
frozen. The one change allowed is a later ``refuse_from``, stated with its
reason in ``EXTENSIONS``; a row there that allows nothing fails too.

``snapshots --base <ref>`` compares the archived deployments under
``tests/upgrade/fixtures/from_*/`` with the commit the branch left ``<ref>`` at.
A new file passes and a changed one fails. A file may go only in the change that
adds snapshots of the last final framework release.

Both judge the working tree as git would commit it, so a file mode and a line
ending count.

Exit codes: 0 nothing to report; 1 a problem, one per line on stderr; 2 the
clone cannot answer (tags or the base are missing, or the clone is shallow).
"""

from __future__ import annotations

import argparse
import functools
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from changelog_fragments import resolve_base
from release_history import (
    ENTRIES,
    HistoryUnavailable,
    git,
    last_final_release,
    released_entries,
    text_at,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class Extension(NamedTuple):
    """A released entry that is refused later than it was released with."""

    refuse_from: str
    reason: str


#: Each released entry with a later ``refuse_from``, by ``<row>/<folder>``.
EXTENSIONS: dict[str, Extension] = {}

#: The corpus, as a git pathspec: every file of every archived release.
SNAPSHOTS = "tests/upgrade/fixtures/from_*"

_ENTRY_FILE = "entry.yml"
_REFUSE_FROM = re.compile(r"""^(refuse_from:[ ]*["'])(\d{4}\.\d{1,2})(?=["'])""", re.MULTILINE)
_DATE = re.compile(r"\d{4}\.([1-9]|1[0-2])")
_ARCHIVE_VERSION = re.compile(r"-(\d+\.\d+\.\d+)\.tar\.gz$")
_WORDS = {"A": "added", "D": "removed"}


class _Change(NamedTuple):
    path: str
    status: str
    mode_kept: bool

    @property
    def word(self) -> str:
        return _WORDS.get(self.status, "edited" if self.mode_kept else "file mode changed")


def entry_problems(repo: Path, extensions: Mapping[str, Extension]) -> list[str]:
    """Every released entry that differs from its release, and every extension that allows nothing."""
    problems: list[str] = []
    unused = dict(extensions)
    for row, directory in ENTRIES.items():
        folders_of: dict[str, list[str]] = {}
        for folder, (tag, _tree) in released_entries(repo, row).items():
            folders_of.setdefault(tag, []).append(folder)
        for tag, folders in folders_of.items():
            changes = _changes(repo, f"refs/tags/{tag}", [f"{directory}/{f}" for f in folders])
            for folder in folders:
                extension = unused.pop(f"{row}/{folder}", None)
                own = [c for c in changes if c.path.startswith(f"{directory}/{folder}/")]
                problems.extend(_entry_problems(repo, row, folder, tag, own, extension))
    problems.extend(
        f"EXTENSIONS row {name}: no final release holds this entry; "
        f"state the date in its own {_ENTRY_FILE} and remove the row"
        for name in unused
    )
    return problems


def snapshot_problems(repo: Path, base: str) -> list[str]:
    """Every corpus file of *base* that changed, or that went without a newer release's snapshots."""
    point = _merge_base(repo, base)
    changes = _changes(repo, point, [SNAPSHOTS])
    problems = [
        f"{change.path}: {change.word}, but a snapshot is what a release wrote and never "
        f"changes; restore it with `git checkout {point[:12]} -- {change.path}`"
        for change in changes
        if change.status not in _WORDS
    ]
    removed = [change.path for change in changes if change.status == "D"]
    if removed:
        release = last_final_release(repo).removeprefix("v")
        if not _brings(repo, point, changes, release):
            problems.extend(
                f"{path}: removed, but snapshots go only in the change that adds those of the "
                f"last final release, {release}; restore it with "
                f"`git checkout {point[:12]} -- {path}`"
                for path in removed
            )
    return problems


def _entry_problems(
    repo: Path,
    row: str,
    folder: str,
    tag: str,
    changes: list[_Change],
    extension: Extension | None,
) -> list[str]:
    where = f"{ENTRIES[row]}/{folder}"
    entry_file = f"{where}/{_ENTRY_FILE}"
    problems: list[str] = []
    if any(c.path == entry_file and c.status == "D" for c in changes):
        moved = _renumbered(repo / ENTRIES[row], folder)
        what = f"renumbered to {moved}" if moved else "removed"
        return [
            f"{where}: {what}, but it was released with {tag}; "
            f"put it back with `git checkout {tag} -- {where}`"
        ]
    if extension is not None:
        released = text_at(repo, tag, entry_file) or ""
        problem = _extension_problem(released, extension)
        if problem is None:
            entry_change = next((c for c in changes if c.path == entry_file), None)
            if entry_change is None:
                problem = f"the entry still has the date of {tag}, so the row allows nothing"
            elif entry_change.mode_kept and _is_extended(repo, entry_file, released, extension):
                changes = [c for c in changes if c is not entry_change]
        if problem is not None:
            problems.append(f"EXTENSIONS row {row}/{folder}: {problem}; correct or remove the row")
    if changes:
        files = ", ".join(f"{c.path.removeprefix(f'{where}/')} ({c.word})" for c in changes)
        problems.append(
            f"{where}: {files} since it was released with {tag}, and a released entry never "
            f"changes. Restore the folder as {tag} holds it and put a change of format in a new "
            "entry. For a lint rule that newly fires here, add a per-file ignore under "
            "[tool.ruff.lint.per-file-ignores] in pyproject.toml. To refuse later, change "
            "`refuse_from` alone and add a row to EXTENSIONS in scripts/check_upgrade_history.py"
        )
    return problems


def _renumbered(entries: Path, folder: str) -> str | None:
    """The folder that holds the entry ``folder`` under another number."""
    slug = folder.partition("-")[2]
    return next(
        (
            path.parent.name
            for path in sorted(entries.glob(f"*/{_ENTRY_FILE}"))
            if path.parent.name.partition("-")[2] == slug
        ),
        None,
    )


def _extension_problem(released: str, extension: Extension) -> str | None:
    if not extension.reason.strip():
        return "it gives no reason"
    if not _DATE.fullmatch(extension.refuse_from):
        return f'{extension.refuse_from!r} is no release `<year>.<month>` such as "2027.6"'
    stated = _REFUSE_FROM.search(released)
    if stated is None:
        return f"the released {_ENTRY_FILE} states no `refuse_from` date this check can read"
    if _month(extension.refuse_from) <= _month(stated[2]):
        return f"{extension.refuse_from} is not later than the released {stated[2]}"
    return None


def _month(date: str) -> tuple[int, ...]:
    return tuple(int(part) for part in date.split("."))


def _is_extended(repo: Path, path: str, released: str, extension: Extension) -> bool:
    """Whether the file is the released text with the extension's date and no other change."""
    wanted = _REFUSE_FROM.sub(rf"\g<1>{extension.refuse_from}", released, count=1)
    return _blobs(repo, [path]) == {
        git(repo, "hash-object", "--stdin", stdin=wanted.encode("utf-8")).decode().strip()
    }


def _brings(repo: Path, base: str, changes: Sequence[_Change], release: str) -> bool:
    """Whether the change adds an archive of ``release`` whose content ``base`` does not hold.

    An archive that only moved, or was only renamed, brings nothing.
    """
    added = [
        change.path
        for change in changes
        if change.status == "A"
        and (version := _ARCHIVE_VERSION.search(change.path))
        and version[1] == release
    ]
    if not added:
        return False
    listed = git(repo, "ls-tree", "-r", "-z", base, "--", SNAPSHOTS.rpartition("/")[0] + "/")
    held = {line.split("\t", 1)[0].split(" ")[2] for line in listed.decode().split("\0") if line}
    return not _blobs(repo, added) <= held


def _merge_base(repo: Path, base: str) -> str:
    run = functools.partial(subprocess.run, cwd=repo, capture_output=True, text=True, timeout=60)
    commit = resolve_base(base, run)
    if commit is None:
        raise HistoryUnavailable(f"base ref {base} not found: fetch it (git fetch origin <branch>)")
    return git(repo, "merge-base", commit, "HEAD").decode().strip()


def _changes(repo: Path, revision: str, paths: Sequence[str]) -> list[_Change]:
    """How the working tree differs from ``revision`` below ``paths``, untracked files included."""
    raw = git(repo, "diff", "--raw", "-z", "--no-renames", "--no-relative", revision, "--", *paths)
    fields = raw.decode("utf-8").split("\0")[:-1]
    changes = []
    for about, path in zip(fields[::2], fields[1::2], strict=True):
        old_mode, new_mode, _old, _new, status = about.removeprefix(":").split(" ")
        changes.append(_Change(path, status, old_mode == new_mode))
    untracked = git(repo, "ls-files", "-z", "--others", "--exclude-standard", "--", *paths)
    known = {change.path for change in changes}
    changes += [
        _Change(path, "A", True)
        for path in untracked.decode("utf-8").split("\0")
        if path and path not in known
    ]
    return changes


def _blobs(repo: Path, paths: Sequence[str]) -> set[str]:
    """The object ids git would commit the files ``paths`` under."""
    return set(git(repo, "hash-object", "--", *paths).decode().split())


def main(argv: list[str] | None = None) -> int:
    """Parse *argv*, run the subcommand, and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="check_upgrade_history.py",
        description="Check that released ledger entries and corpus snapshots stay as they were.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("entries", help="report every released entry that changed")
    snapshots = subcommands.add_parser("snapshots", help="report every snapshot that changed")
    snapshots.add_argument("--base", required=True, help="the branch the pull request goes to")
    args = parser.parse_args(argv)
    try:
        if args.command == "entries":
            problems = entry_problems(REPO_ROOT, EXTENSIONS)
        else:
            problems = snapshot_problems(REPO_ROOT, args.base)
    except HistoryUnavailable as error:
        print(error, file=sys.stderr)
        return 2
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
