#!/usr/bin/env python3
"""Print the version a workspace member builds as from this checkout.

The virtual accelerator image installs every workspace member from a staged
build context that has no ``.git``, so the host resolves each version and passes
it in as a build arg (see docker/virtual-accelerator/Containerfile). The
framework's comes from ``osprey.__version__``; a member on its own calendar
stream (osprey-connectors on ``osprey-connectors-v*`` tags, osprey-facility on
``osprey-facility-v*`` tags) gets its number here.

The describe command is read from ``packages/<member>/pyproject.toml`` itself
(``[tool.hatch.version].raw-options.scm.git.describe_command``, or the flat
``git_describe_command`` key) and run as written, so the glob here cannot drift
from the one the build backend uses. Its output is converted the way the
backend's ``post-release`` version scheme and default ``node-and-date`` local
scheme convert it: the tag's version on the tag, ``<tag>.post<distance>+g<node9>``
past it, ``.d<YYYYMMDD>`` (UTC) for a dirty tree.

With none of the member's calendar tags reachable (a shallow clone, or a clone
without tags) it exits 1 naming the member: any number stamped in its place
would sit outside the framework's floor on that member, and the image would
fail its ``pip check`` with a less direct message.

    python scripts/va/member_version.py <member>

Stdlib-only.
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

#: PEP 440's pre-release spellings, for the normalizer used where ``packaging``
#: is not installed: ``2026.10.0-rc1`` / ``2026.10.0.RC.1`` -> ``2026.10.0rc1``.
_PRE_RE = re.compile(
    r"^(?P<release>\d+(?:\.\d+)*)[-_.]?(?P<letter>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<n>\d*)$"
)
_PRE_LETTER = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}


def normalize(version: str) -> str:
    """*version* in PEP 440 normal form, as the backend stamps it.

    ``packaging`` where it is installed (the project venv every caller runs
    this from); a minimal normalizer of release and pre-release segments
    otherwise, which is every form a calendar tag takes.
    """
    try:
        from packaging.version import InvalidVersion, Version
    except ImportError:
        match = _PRE_RE.match(version.lower())
        if match is None:
            return version.lower()
        letter = _PRE_LETTER.get(match["letter"], match["letter"])
        return f"{match['release']}{letter}{match['n'] or 0}"
    try:
        return str(Version(version))
    except InvalidVersion:
        return version


def member_pyproject(member: str, root: Path = REPO_ROOT) -> Path:
    """The pyproject.toml of workspace member *member* under *root*."""
    return root / "packages" / member / "pyproject.toml"


def describe_command(pyproject: Path) -> list[str]:
    """The describe argv the build backend runs for the package at *pyproject*.

    A package's raw-options spell it under ``scm.git`` or the older flat key. A
    missing one is a ``KeyError``.
    """
    with pyproject.open("rb") as handle:
        options = tomllib.load(handle)["tool"]["hatch"]["version"]["raw-options"]
    nested = options.get("scm", {}).get("git", {}).get("describe_command")
    return shlex.split(nested or options["git_describe_command"])


def version_from_describe(
    described: str, *, prefix: str, today: datetime | None = None
) -> str | None:
    """``<prefix>2026.10.0-3-g<sha>[-dirty]`` -> ``2026.10.0.post3+g<sha9>``.

    None for anything that is not a calendar describe of the *prefix* stream.
    """
    dirty = described.endswith("-dirty")
    if dirty:
        described = described.removesuffix("-dirty")
    tag, _, node = described.rpartition("-g")
    tag, _, distance = tag.rpartition("-")
    if not tag.startswith(prefix) or not distance.isdigit() or not node:
        return None
    base = tag.removeprefix(prefix)
    if not base[:1].isdigit():
        return None
    base = normalize(base)
    if distance == "0" and not dirty:
        return base
    local = f"g{node[:9]}"
    if dirty:
        local += f".d{(today or datetime.now(UTC)):%Y%m%d}"
    return f"{base}.post{distance}+{local}"


def described_version(pyproject: Path, root: Path = REPO_ROOT) -> str | None:
    """The version the tree at *root* describes for the package at *pyproject*.

    None when the package has no describe command, or none of its tags is
    reachable. Every stream's tag ends ``v<calendar>``, so the prefix is the
    described tag up to its last ``v``.
    """
    try:
        command = describe_command(pyproject)
    except KeyError:
        return None
    if command[:2] != ["git", "describe"]:
        return None
    done = subprocess.run(["git", "-C", str(root), *command[1:]], capture_output=True, text=True)
    if done.returncode != 0:
        return None
    described = done.stdout.strip()
    prefix, v, _rest = described.rpartition("v")
    return version_from_describe(described, prefix=prefix + v)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="member_version.py", description=__doc__)
    parser.add_argument("member", help="workspace member directory under packages/")
    args = parser.parse_args(argv)

    pyproject = member_pyproject(args.member, REPO_ROOT)
    if not pyproject.is_file():
        print(f"no workspace member {args.member!r}: {pyproject} does not exist", file=sys.stderr)
        return 1
    version = described_version(pyproject, REPO_ROOT)
    if version is None:
        print(
            f"no {args.member} calendar tag reachable from {REPO_ROOT} by the describe "
            f"command in {pyproject}; git fetch --tags fixes a clone that lacks them",
            file=sys.stderr,
        )
        return 1
    print(version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
