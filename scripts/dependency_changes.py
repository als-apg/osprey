#!/usr/bin/env python3
"""Write the release's dependency updates as one changelog fragment.

A dependency bump is a change a user of OSPREY receives, but the pull request
that makes it is usually Dependabot's, which cannot write a fragment, and a
lockfile is outside the changelog gate anyway. So nobody writes these entries:
this script derives them, once per release, from what the release tag before
this one carried.

It compares the newest ``v*`` tag reachable from ``HEAD`` with the working tree
and writes ``changelog.d/dependencies.changed.md``, an ordinary fragment the
fold (``changelog_fragments.py apply``) turns into one bullet. It lists the
dependencies a user is affected by, and only those:

* the Python packages ``pyproject.toml`` requires, in ``[project].dependencies``
  and in every extra a deployment installs (``dev`` and ``docs`` are the
  repository's own tooling, ``all`` only names other extras). For each, the
  version ``uv.lock`` holds, which is what CI tests and what the images
  install, and its requirement when that changed. A package ``uv.lock`` moved
  that OSPREY does not itself require is not listed;
* the exact versions in ``src/osprey/apps/js_check/package.json``, the
  toolchain ``osprey app check`` installs and runs on a user's machine.

Because the release lists them, a change to the files named in ``NPM_MANIFESTS``
needs no fragment of its own: ``changelog_fragments.py`` exempts those paths,
and a test holds the two lists together.

Run it before the fold. Run again before the fold it rewrites the same file;
after the fold it finds its own bullet in ``CHANGELOG.md`` and writes nothing,
so a second fold cannot list the release's updates twice.

Standard library only. Git is reached through an injectable runner.

Usage:
    python3 scripts/dependency_changes.py            # write the fragment
    python3 scripts/dependency_changes.py --show     # print it, write nothing
    python3 scripts/dependency_changes.py --since v2026.11.0
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
FRAGMENT = Path("changelog.d") / "dependencies.changed.md"
CHANGELOG = Path("CHANGELOG.md")
PYPROJECT = "pyproject.toml"
LOCK = "uv.lock"
#: Extras that install the repository's tooling, or only name other extras.
TOOLING_EXTRAS = frozenset({"dev", "docs", "all"})
#: The npm manifests a user's machine installs from, and the name each goes by.
NPM_MANIFESTS = {"src/osprey/apps/js_check/package.json": "The `osprey app check` toolchain"}
#: Every file of those manifests' directories that only restates their versions.
NPM_LOCKS = tuple(str(Path(path).with_name("package-lock.json")) for path in NPM_MANIFESTS)
TAG_GLOB = "v[0-9]*"
ARROW = "→"

Runner = Callable[[list[str]], "subprocess.CompletedProcess[str]"]


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, cwd=REPO_ROOT, check=False)


def opener(tag: str) -> str:
    """The bullet's first line, which is also how a folded bullet is recognised."""
    return f"Dependency updates since {tag}."


# --------------------------------------------------------------------------
# Reading the manifests
# --------------------------------------------------------------------------


def normalise(name: str) -> str:
    """A distribution name as PyPI compares them."""
    return re.sub(r"[-_.]+", "-", name).lower()


REQUIREMENT_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?(?P<rest>.*)$"
)


def requirements(pyproject_text: str) -> dict[str, str]:
    """Normalised name -> the version constraint OSPREY states for it.

    A package required in more than one place gives its constraints joined; one
    with none gives ``""``. Environment markers are left out: they say where a
    requirement applies, not which versions it accepts.
    """
    project = tomllib.loads(pyproject_text).get("project", {}) if pyproject_text else {}
    stated: dict[str, set[str]] = {}
    groups = [project.get("dependencies", [])]
    groups += [
        entries
        for extra, entries in project.get("optional-dependencies", {}).items()
        if extra not in TOOLING_EXTRAS
    ]
    for entry in (entry for group in groups for entry in group):
        match = REQUIREMENT_RE.match(entry)
        if match is None:
            continue
        spec = match["rest"].split(";", 1)[0].strip()
        stated.setdefault(normalise(match["name"]), set()).add(spec)
    return {
        name: ", ".join(sorted(spec for spec in specs if spec)) for name, specs in stated.items()
    }


def locked(lock_text: str) -> dict[str, str]:
    """Normalised name -> the version ``uv.lock`` holds, for packages that have one.

    A workspace package is locked to its path and has no version. A package the
    lock holds at several versions, one per platform or Python, gives them all.
    """
    packages = tomllib.loads(lock_text).get("package", []) if lock_text else []
    versions: dict[str, set[str]] = {}
    for package in packages:
        if package.get("version"):
            versions.setdefault(normalise(package["name"]), set()).add(package["version"])
    return {name: " / ".join(sorted(found)) for name, found in versions.items()}


def npm_pins(manifest_text: str) -> dict[str, str]:
    """Package -> the version a ``package.json`` installs it at."""
    return dict(json.loads(manifest_text).get("dependencies", {})) if manifest_text else {}


# --------------------------------------------------------------------------
# Comparing them
# --------------------------------------------------------------------------


def python_lines(old: dict[str, str], new: dict[str, str]) -> list[str]:
    """One line per required Python package whose version or requirement moved.

    *old* and *new* map a file name to its text at the tag and now.
    """
    old_req, new_req = requirements(old[PYPROJECT]), requirements(new[PYPROJECT])
    old_lock, new_lock = locked(old[LOCK]), locked(new[LOCK])
    lines = []
    for name in sorted(old_req.keys() | new_req.keys()):
        was, now = old_lock.get(name), new_lock.get(name)
        if name not in new_req:
            lines.append(f"- `{name}` is no longer required")
        elif name not in old_req:
            stated = f" `{new_req[name]}`" if new_req[name] else ""
            lines.append(f"- `{name}`{f' {now}' if now else ''} (new requirement{stated})")
        else:
            moved = f" {was} {ARROW} {now}" if was != now and was and now else ""
            restated = ""
            if old_req[name] != new_req[name]:
                restated = (
                    f"requirement `{old_req[name] or 'any'}` {ARROW} `{new_req[name] or 'any'}`"
                )
            if moved and restated:
                lines.append(f"- `{name}`{moved} ({restated})")
            elif moved or restated:
                lines.append(f"- `{name}`{moved or ' ' + restated}")
    return lines


def npm_lines(old: dict[str, str], new: dict[str, str]) -> list[str]:
    """One line per package of an npm manifest whose pinned version moved."""
    lines = []
    for name in sorted(old.keys() | new.keys()):
        was, now = old.get(name), new.get(name)
        if now is None:
            lines.append(f"- `{name}` is no longer installed")
        elif was is None:
            lines.append(f"- `{name}` {now} (new)")
        elif was != now:
            lines.append(f"- `{name}` {was} {ARROW} {now}")
    return lines


def fragment_body(tag: str, old: dict[str, str], new: dict[str, str]) -> str | None:
    """The fragment's text, or ``None`` when nothing a user receives has moved."""
    sections = []
    python = python_lines(old, new)
    if python:
        sections.append(
            "Python packages OSPREY requires, at the versions it is locked to, tested\n"
            "with and built into its images:\n\n" + "\n".join(python)
        )
    for path, label in NPM_MANIFESTS.items():
        npm = npm_lines(npm_pins(old[path]), npm_pins(new[path]))
        if npm:
            sections.append(f"{label}:\n\n" + "\n".join(npm))
    if not sections:
        return None
    return "\n\n".join([opener(tag), *sections]) + "\n"


# --------------------------------------------------------------------------
# Git and files
# --------------------------------------------------------------------------


def last_release_tag(run: Runner) -> str | None:
    done = run(["git", "describe", "--tags", "--abbrev=0", "--match", TAG_GLOB])
    return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else None


def texts_at(tag: str, run: Runner) -> dict[str, str]:
    """Each compared file's text at *tag*; ``""`` for one the tag does not hold."""
    found = {}
    for path in (PYPROJECT, LOCK, *NPM_MANIFESTS):
        done = run(["git", "show", f"{tag}:{path}"])
        found[path] = done.stdout if done.returncode == 0 else ""
    return found


def texts_now(root: Path) -> dict[str, str]:
    found = {}
    for path in (PYPROJECT, LOCK, *NPM_MANIFESTS):
        file = root / path
        found[path] = file.read_text(encoding="utf-8") if file.is_file() else ""
    return found


def main(argv: list[str] | None = None, run: Runner = _run, root: Path = REPO_ROOT) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--since", help="the release tag to compare with (default: the newest)")
    parser.add_argument("--show", action="store_true", help="print the fragment, write nothing")
    args: Any = parser.parse_args(argv)

    tag = args.since or last_release_tag(run)
    if tag is None:
        print(f"no {TAG_GLOB} tag reachable from HEAD; nothing to compare with", file=sys.stderr)
        return 2
    body = fragment_body(tag, texts_at(tag, run), texts_now(root))
    if body is None:
        print(f"no dependency a user receives has moved since {tag}")
        return 0
    if args.show:
        print(body, end="")
        return 0
    changelog = root / CHANGELOG
    if changelog.is_file() and opener(tag) in changelog.read_text(encoding="utf-8"):
        print(
            f"{CHANGELOG} already lists the dependency updates since {tag}; "
            f"if they moved again, correct that bullet by hand (compare with --show)"
        )
        return 0
    (root / FRAGMENT).write_text(body, encoding="utf-8")
    print(f"wrote {FRAGMENT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
