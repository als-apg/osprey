"""What past releases held, read from git: their tags, ledger entries and files.

The deployment row ships with the framework, tagged ``vYYYY.M.P``; the facility
row ships with ``osprey-facility``, tagged ``osprey-facility-vYYYY.M.P``. A
release is final when its version is three numbers and nothing else, and it
counts when its tag is reachable from HEAD.

``before`` names a tag to treat as not yet made. A check that judges a tag
passes it, so its answer is the same before the tag exists and with it at HEAD.

A history that cannot answer (a shallow clone, a tag that is not there, no
final release at all) raises :class:`HistoryUnavailable`, never an empty
answer; a script that catches it exits 2. Standard library only.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "ci"))

from compat_matrix import FACILITY, reachable_tags, version_key
from release_streams import FINAL_VERSION

#: The release tag of each row's package is this prefix and the version.
TAG_PREFIXES = {"deployment": "v", "facility": FACILITY.tag_prefix}

#: Where each row keeps its entry folders, relative to the repository root.
ENTRIES = {
    "deployment": "src/osprey/upgrade/entries",
    "facility": f"{FACILITY.package_dir}/src/osprey_facility/entries",
}

_ENTRY_FOLDER = re.compile(r"\d{3}-.+")


class HistoryUnavailable(Exception):
    """This clone's history cannot answer the question."""


def git(repo: Path, *argv: str, stdin: bytes | None = None) -> bytes:
    """What the git command ``argv``, run in ``repo``, prints.

    Raises:
        HistoryUnavailable: Git could not run, failed or did not finish.
    """
    try:
        return subprocess.run(
            ["git", *argv], cwd=repo, input=stdin, capture_output=True, check=True, timeout=60
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise HistoryUnavailable(f"git {' '.join(argv)} failed: {error}") from error


def final_releases(repo: Path, row: str, before: str | None = None) -> list[str]:
    """The final release tags of ``row``'s package, oldest version first; never empty."""
    prefix = TAG_PREFIXES[row]
    versions = [
        tag.removeprefix(prefix)
        for tag in _tags(repo)
        if tag != before
        and tag.startswith(prefix)
        and FINAL_VERSION.fullmatch(tag.removeprefix(prefix))
    ]
    if not versions:
        raise HistoryUnavailable(
            f"no final release tag {prefix}YYYY.M.P"
            f"{f' other than {before}' if before else ''} is reachable from HEAD: "
            "fetch the tags (git fetch --tags)"
        )
    return [f"{prefix}{version}" for version in sorted(versions, key=version_key)]


def month(version: str) -> tuple[int, int]:
    """Year and month of a version, or of an entry's ``<year>.<month>`` date."""
    year, number = version.split(".")[:2]
    return int(year), int(number)


def last_final_release(repo: Path, before: str | None = None) -> str:
    """The tag of the newest final framework release."""
    return final_releases(repo, "deployment", before)[-1]


def entry_trees(repo: Path, tag: str, row: str) -> dict[str, str]:
    """Each entry folder of ``row`` at ``tag`` with its git tree id; empty when it holds none."""
    _require_tag(repo, tag)
    return _entry_trees(repo, tag, row)


def released_entries(repo: Path, row: str, before: str | None = None) -> dict[str, tuple[str, str]]:
    """Each entry folder a final release held: the first tag that held it, its tree id there.

    An entry a later release dropped is still listed.
    """
    released: dict[str, tuple[str, str]] = {}
    for tag in final_releases(repo, row, before):
        for folder, tree in _entry_trees(repo, tag, row).items():
            released.setdefault(folder, (tag, tree))
    return released


def text_at(repo: Path, tag: str, path: str) -> str | None:
    """What the file ``path``, relative to the repository root, said at ``tag``.

    ``None`` when the tag holds no file there. Line endings are the committed ones.
    """
    _require_tag(repo, tag)
    for kind, name, found in _ls_tree(repo, tag, path):
        if kind == "blob" and found == path:
            return git(repo, "cat-file", "blob", name).decode("utf-8")
    return None


def _tags(repo: Path) -> list[str]:
    try:
        return reachable_tags(repo)
    except ValueError as error:
        raise HistoryUnavailable(str(error)) from error


def _require_tag(repo: Path, tag: str) -> None:
    if tag not in _tags(repo):
        raise HistoryUnavailable(
            f"no tag {tag} is reachable from HEAD: fetch the tags (git fetch --tags)"
        )


def _entry_trees(repo: Path, tag: str, row: str) -> dict[str, str]:
    return {
        folder: name
        for kind, name, path in _ls_tree(repo, tag, f"{ENTRIES[row]}/")
        if kind == "tree" and _ENTRY_FOLDER.fullmatch(folder := path.rpartition("/")[2])
    }


def _ls_tree(repo: Path, tag: str, path: str) -> list[tuple[str, str, str]]:
    """The kind, object id and path of what ``tag`` holds at ``path``; below it with a final slash."""
    listed = git(repo, "ls-tree", "-z", "--full-tree", f"refs/tags/{tag}", path).decode("utf-8")
    found = []
    for line in filter(None, listed.split("\0")):
        about, _, name = line.partition("\t")
        _mode, kind, object_id = about.split(" ")
        found.append((kind, object_id, name))
    return found
