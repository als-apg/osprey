#!/usr/bin/env python3
"""The osprey-connectors V1 freeze: the public API stays as the V1 contract release states it.

From ``V1_CONTRACT_TAG`` until the maintainer lifts the freeze, the public API of
``osprey_connectors`` does not change (the contribute skill, "osprey-connectors V1
is frozen"). This guard reads the package's source twice with griffe, from the
tag's tree and from the working tree, without importing it, and fails on:

- a public object (a module, a name, a class member) the tag has and the tree
  does not, or the other way round;
- a breaking change griffe finds in what both have: an object of another kind,
  a parameter removed, moved, made required or given another default, a return
  type or a public attribute's value changed, a base class removed.

A public object is one griffe judges public: in ``__all__`` where a module has
one, otherwise not ``_``-prefixed; names re-exported from private modules count
under their public path.

The maintainer can accept an addition into V1. Each one is listed below, exactly:
a new public name by its path (``ACCEPTED_NAMES``), and a public value that grew
by the text inserted into it (``ACCEPTED_INSERTIONS``). Anything else at the same
path is a departure like any other.

While the clone lacks the tag (not cut yet, or tags not fetched) the guard
stands down and says so.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import griffe

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The V1 contract release: its public API is the frozen V1 surface.
V1_CONTRACT_TAG = "osprey-connectors-v2026.12.1"

PACKAGE = "osprey_connectors"
SOURCE = "packages/osprey-connectors/src"
RULE = 'the contribute skill, "osprey-connectors V1 is frozen"'

#: Public names the maintainer accepted into V1 after the tag.
ACCEPTED_NAMES: frozenset[str] = frozenset(
    {
        # The OPC UA control system connector's type name.
        "osprey_connectors.types.OPCUA",
    }
)

#: Public values the maintainer let grow after the tag, by the text inserted into
#: each as griffe prints it. The value with that text taken out is the tag's.
ACCEPTED_INSERTIONS: dict[str, str] = {
    "osprey_connectors.types.CLI_CONTROL_SYSTEM_TYPES": ", OPCUA",
    "osprey_connectors.factory.BUILTIN_CONNECTORS": (
        "BuiltinConnector(types.OPCUA, 'control_system', "
        "'osprey_connectors.control_system._opcua_connector', 'OPCUAConnector', "
        "'OPC UA control system connector (requires asyncua)'), "
    ),
}


def has_tag(repo: Path, tag: str) -> bool:
    """Whether the clone at *repo* has *tag*."""
    found = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    return found.returncode == 0


def public_paths(package: griffe.Object | griffe.Alias) -> set[str]:
    """The path of every public object of *package*, class members included.

    A name re-exported from another module counts under the path it is exported
    at; a re-exported module is not walked again under it.
    """
    paths: set[str] = set()
    walked: set[str] = set()

    def walk(obj: griffe.Object | griffe.Alias, path: str) -> None:
        for name, member in obj.members.items():
            try:
                if not member.is_public:
                    continue
                target = member.final_target if member.is_alias else member
            except (griffe.AliasResolutionError, griffe.CyclicAliasError):
                # A re-export of something outside the package: the name is public.
                paths.add(f"{path}.{name}")
                continue
            here = f"{path}.{name}"
            paths.add(here)
            if target.is_module:
                if member.is_alias or target.path in walked:
                    continue
                walked.add(target.path)
                walk(target, here)
            elif target.is_class:
                walk(target, here)

    walk(package, package.path)
    return paths


def _load(repo: Path, tag: str | None) -> griffe.Object | griffe.Alias:
    options = {"resolve_aliases": True, "resolve_external": False, "allow_inspection": False}
    if tag is None:
        return griffe.load(PACKAGE, search_paths=[repo / SOURCE], **options)
    return griffe.load_git(PACKAGE, ref=tag, repo=repo, search_paths=[SOURCE], **options)


def _is_accepted_insertion(breakage: griffe.Breakage) -> bool:
    """Whether *breakage* is a value that grew by exactly its accepted insertion."""
    inserted = ACCEPTED_INSERTIONS.get(breakage.obj.path)
    if inserted is None or breakage.kind is not griffe.BreakageKind.ATTRIBUTE_CHANGED_VALUE:
        return False
    old, new = str(breakage.old_value), str(breakage.new_value)
    return new.count(inserted) == 1 and new.replace(inserted, "") == old


def departures(repo: Path, tag: str) -> dict[str, list[str]] | None:
    """Each departure from *tag*'s public API, as path -> what changed; None without the tag."""
    if not has_tag(repo, tag):
        return None
    old, new = _load(repo, tag), _load(repo, None)
    found: dict[str, list[str]] = {}
    for breakage in griffe.find_breaking_changes(old, new):
        # Removals come from the public paths below: griffe misses a name dropped
        # from ``__all__`` whose object stays, and names a re-export by its definition.
        if breakage.kind is griffe.BreakageKind.OBJECT_REMOVED:
            continue
        if _is_accepted_insertion(breakage):
            continue
        change = f"{breakage.kind.value}: {breakage.old_value} -> {breakage.new_value}"
        found.setdefault(breakage.obj.path, []).append(change)
    was, now = public_paths(old), public_paths(new) - ACCEPTED_NAMES
    # A module or class brings its members; the outermost object is the departure.
    for paths, change in ((now - was, "new public API"), (was - now, "no longer public API")):
        for path in sorted(paths):
            if path.rpartition(".")[0] not in paths:
                found.setdefault(path, []).append(change)
    return found


def check(repo: Path, tag: str) -> list[str] | None:
    """One line per departure from *tag*'s public API; None without the tag."""
    found = departures(repo, tag)
    if found is None:
        return None
    return [f"{path}: {change}" for path, changes in sorted(found.items()) for change in changes]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The osprey-connectors V1 freeze guard.")
    parser.add_argument("--tag", default=V1_CONTRACT_TAG, help="the release to compare with")
    args = parser.parse_args(argv)
    logging.getLogger("griffe").setLevel(logging.ERROR)
    lines = check(REPO_ROOT, args.tag)
    if lines is None:
        print(f"{args.tag} is not in this clone (not cut yet, or tags not fetched): stood down")
        return 0
    if not lines:
        print(f"the public API of {PACKAGE} is as {args.tag} states it")
        return 0
    print(f"the public API of {PACKAGE} departs from {args.tag}; V1 is frozen ({RULE}):")
    for line in lines:
        print(f"  {line}")
    print("Restore the frozen API; a new name can be made private, or wait for v2/.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
