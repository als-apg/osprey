#!/usr/bin/env python3
"""Check that the upgrade ledger is ready for the release a tag would make.

    uv run python scripts/check_upgrade_release.py --tag v2026.12.0

Run it before tagging; the release workflows run it on the tag. The tag it
judges counts as not yet made, so the answer is the same in both places.

The release judged is the framework release: the tag's own year and month, or,
for an ``osprey-facility`` tag, the release ``next-framework`` plans in
``[tool.osprey-facility.compat]`` of the package's ``pyproject.toml``. That
plan has to lie after the last final framework release. For a framework tag it
has to name the tag's year and month, because until the tag exists the
"Upgrading to" page of the docs is made for the planned release.

It is a problem when

* an entry no final release of its package holds has another first date than
  this release (``warn_from`` where stated, otherwise ``refuse_from``), or its
  folder breaks the entry format and cannot be judged;
* shipped code still accepts a spelling and the release has reached the
  ``refuse_from`` of its entry: the rows of ``ALLOWED_NAMES`` in
  ``scripts/check_retired_names.py`` that name one in ``waits_for``;
* the upgrade corpus lacks a preset of a final patch of the last final release;
* the corpus tests fail when they judge as this release.

A facility entry that ``osprey-facility`` already released is frozen. When this
is the first framework release to hold it and its date is another one, a note
says so and nothing fails.

An ``osprey-connectors`` tag passes at once, without reading anything beyond the
standard library: that package ships no ledger entry.

Exit codes: 0 the release may be made; 1 a problem, one per line on stderr,
starting with the file to change; 2 it cannot be judged (the tag is no release
tag, the clone lacks tags or history, or the corpus tests did not run).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "ci"))

from compat_matrix import FACILITY, version_key
from make_upgrade_snapshot import REPO_ROOT as SNAPSHOT_ROOT
from make_upgrade_snapshot import snapshot_folder
from release_history import (
    ENTRIES,
    TAG_PREFIXES,
    HistoryUnavailable,
    entry_trees,
    final_releases,
    git,
    last_final_release,
    released_entries,
)
from release_streams import CANONICAL_VERSION, TAG_REF_PREFIX, StreamError, stream_for

if TYPE_CHECKING:
    from osprey_facility.ledger import LedgerEntry

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The planned framework release, a key of the facility package's compat table.
NEXT_FRAMEWORK = "next-framework"
_PLAN = f"{FACILITY.package_dir}/pyproject.toml: {FACILITY.table}"

#: Where the framework keeps its presets: one ``<name>.yml`` each.
PRESETS = "src/osprey/profiles/presets"

#: The corpus tests, and the variable that names the release they judge as.
CORPUS_TESTS = "tests/upgrade/test_upgrade_from_*.py"
CORPUS_RELEASE = "OSPREY_CORPUS_RELEASE"

_CALENDAR_VERSION = re.compile(r"(20\d\d)\.([1-9]|1[0-2])\.(?:0|[1-9]\d*)")

#: The exit code of a pytest session in which tests failed and nothing else went wrong.
_TESTS_FAILED = 1


class CannotJudge(Exception):
    """The question has no answer here."""


# --- which release is judged ---------------------------------------------------------


def package_of(tag: str) -> tuple[str, str]:
    """The package ``tag`` releases (``framework``, ``facility``, ``connectors``), and its version."""
    version = tag.removeprefix(TAG_PREFIXES["deployment"])
    if version != tag and CANONICAL_VERSION.fullmatch(version) and _CALENDAR_VERSION.match(version):
        return "framework", version
    try:
        stream, version = stream_for(f"{TAG_REF_PREFIX}{tag}")
    except StreamError as error:
        raise CannotJudge(
            f"{tag!r} is no release tag such as v2026.12.0 or osprey-facility-v2026.12.0"
        ) from error
    return stream.key, version


def next_framework(root: Path) -> Any:
    """What the facility package states as the planned framework release; ``None`` when nothing."""
    document = tomllib.loads(FACILITY.pyproject(root).read_text(encoding="utf-8"))
    return document["tool"][FACILITY.dist]["compat"].get(NEXT_FRAMEWORK)


def plan_problems(root: Path, tag: str) -> list[str]:
    """Why ``next-framework`` cannot say which framework release comes next."""
    stated = next_framework(root)
    if stated is None:
        return [
            f"{_PLAN} states no `{NEXT_FRAMEWORK}`; add the framework release this package "
            f'goes into, such as `{NEXT_FRAMEWORK} = "2026.12.0"`'
        ]
    if not isinstance(stated, str) or not _CALENDAR_VERSION.fullmatch(stated):
        return [f"{_PLAN} `{NEXT_FRAMEWORK}` is {stated!r}, not a final release such as 2026.12.0"]
    last = last_final_release(root, before=tag)
    if version_key(stated) <= version_key(last.removeprefix(TAG_PREFIXES["deployment"])):
        return [
            f"{_PLAN} `{NEXT_FRAMEWORK}` is {stated}, but {last} is already released; "
            "state the framework release planned after it"
        ]
    return []


def month_problems(root: Path, version: str) -> list[str]:
    """Why ``next-framework`` does not name the month of the framework release ``version``."""
    stated = next_framework(root)
    if (
        isinstance(stated, str)
        and _CALENDAR_VERSION.fullmatch(stated)
        and _month(stated) == _month(version)
    ):
        return []
    says = (
        f"states no `{NEXT_FRAMEWORK}`" if stated is None else f"`{NEXT_FRAMEWORK}` is {stated!r}"
    )
    final = _CALENDAR_VERSION.match(version).group()
    return [
        f"{_PLAN} {says}, but the tag is for {final}; write `{NEXT_FRAMEWORK} = "
        f'"{final}"` and read the "Upgrading to" page of the docs again'
    ]


def _month(date: str) -> tuple[int, int]:
    """Year and month of a version or of an entry's date."""
    year, month = date.split(".")[:2]
    return int(year), int(month)


# --- the ledger ----------------------------------------------------------------------


def date_findings(root: Path, tag: str, release: str) -> tuple[list[str], list[str]]:
    """The entries whose first date is not ``release``: the problems, then the notes."""
    from osprey_facility.ledger import load_ledger

    problems: list[str] = []
    notes: list[str] = []
    in_framework = entry_trees(root, last_final_release(root, before=tag), "facility")
    for row, directory in ENTRIES.items():
        released = released_entries(root, row, before=tag)
        entries, errors = load_ledger(root / directory, row)
        problems += [error.removeprefix(f"{root}/") for error in errors]
        for entry in entries:
            folder = entry.path.name
            key, date = _first_date(entry)
            if _month(date) == _month(release):
                continue
            says = f'{directory}/{folder}/entry.yml: `{key}` is "{date}"'
            if folder not in released:
                problems.append(
                    f"{says}, but no final release holds this entry and it would first ship in "
                    f'{release}; write `{key}: "{release}"`'
                )
            elif row == "facility" and folder not in in_framework:
                notes.append(
                    f"note: {says}, and the first framework release to hold it is {release}; "
                    f"it was released with {released[folder][0]}, so it stays as it is"
                )
    return problems, notes


def _first_date(entry: LedgerEntry) -> tuple[str, str]:
    """The key and the value of the first date ``entry`` states."""
    if entry.warn_from is not None:
        return "warn_from", entry.warn_from
    return "refuse_from", entry.refuse_from


def overdue_problems(release: str) -> list[str]:
    """The code that still accepts a spelling ``release`` has to refuse."""
    from check_retired_names import waiting_rows

    try:
        rows = waiting_rows()
    except LookupError as error:
        return [str(error)]
    return [
        f"{file}: `{symbol}` still accepts what {entry.row}/{entry.path.name} refuses from "
        f"{entry.refuse_from} on; make it refuse the old spelling and remove its row or the "
        "entry's name from ALLOWED_NAMES in scripts/check_retired_names.py"
        for file, symbol, entry in rows
        if _month(entry.refuse_from) <= _month(release)
    ]


# --- the corpus ----------------------------------------------------------------------


def snapshot_problems(root: Path, tag: str) -> list[str]:
    """Each final patch of the last final release with a preset the corpus lacks."""
    releases = [
        found.removeprefix(TAG_PREFIXES["deployment"])
        for found in final_releases(root, "deployment", before=tag)
    ]
    problems = []
    for release in releases:
        if _month(release) != _month(releases[-1]):
            continue
        folder = snapshot_folder(release).relative_to(SNAPSHOT_ROOT)
        missing = [
            name
            for preset in _presets_of(root, f"{TAG_PREFIXES['deployment']}{release}")
            for name in (f"{preset}-{release}.tar.gz", f"{preset}-{release}.sha256")
            if not (root / folder / name).is_file()
        ]
        if missing:
            problems.append(
                f"{folder.as_posix()}: holds no {', '.join(missing)}; make the snapshots with "
                f"`uv run python scripts/make_upgrade_snapshot.py presets {release} --out <directory>` "
                "and add the missing ones"
            )
    return problems


def _presets_of(root: Path, tag: str) -> list[str]:
    """The presets ``osprey init --list-presets`` of the release ``tag`` lists."""
    where = ("--full-tree", f"refs/tags/{tag}", f"{PRESETS}/")
    listed = git(root, "ls-tree", "-z", "--name-only", *where)
    names = [path.rpartition("/")[2] for path in listed.decode("utf-8").split("\0")]
    presets = [
        name.removesuffix(".yml")
        for name in names
        if name.endswith(".yml") and not name.startswith("_")
    ]
    if not presets:
        raise CannotJudge(f"{tag} holds no preset under {PRESETS}/, so the corpus has no measure")
    return presets


def corpus_problems(root: Path, release: str) -> list[str]:
    """Run the corpus tests as ``release``; their output goes to this process's own."""
    tests = [path.relative_to(root).as_posix() for path in sorted(root.glob(CORPUS_TESTS))]
    if not tests:
        raise CannotJudge(f"no corpus test {CORPUS_TESTS} to run")
    env = {**os.environ, CORPUS_RELEASE: release}
    # A selection meant for another run would leave tests of this one out.
    env.pop("PYTEST_ADDOPTS", None)
    sys.stdout.flush()
    done = subprocess.run([sys.executable, "-m", "pytest", *tests], cwd=root, env=env, check=False)
    if done.returncode == 0:
        return []
    again = f"{CORPUS_RELEASE}={release} uv run pytest {' '.join(tests)}"
    if done.returncode != _TESTS_FAILED:
        raise CannotJudge(f"the corpus tests exit {done.returncode} and judged nothing: `{again}`")
    return [
        f"{', '.join(tests)}: fails when it judges as {release}; the output above names the "
        f"change that needs a ledger entry. Run it again with `{again}`"
    ]


# --- the command ---------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Parse *argv*, judge the release, and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="check_upgrade_release.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--tag", required=True, help="the release tag, made already or not")
    tag = parser.parse_args(argv).tag
    problems: list[str] = []
    cannot: str | None = None
    try:
        package, version = package_of(tag)
        if package == "connectors":
            print(f"{tag}: osprey-connectors ships no ledger entry, so there is nothing to check")
            return 0
        if package == "facility":
            problems += plan_problems(REPO_ROOT, tag)
            version = next_framework(REPO_ROOT)
        else:
            problems += month_problems(REPO_ROOT, version)
        # A facility tag without a planned release has no date to compare anything with.
        if package == "framework" or not problems:
            release = "{}.{}".format(*_month(version))
            found, notes = date_findings(REPO_ROOT, tag, release)
            for note in notes:
                print(note)
            problems += found
            problems += overdue_problems(release)
            problems += snapshot_problems(REPO_ROOT, tag)
            problems += corpus_problems(REPO_ROOT, release)
    except (CannotJudge, HistoryUnavailable) as error:
        cannot = str(error)
    for problem in problems:
        print(problem, file=sys.stderr)
    if cannot is not None:
        print(f"{tag} cannot be judged: {cannot}", file=sys.stderr)
        return 2
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
