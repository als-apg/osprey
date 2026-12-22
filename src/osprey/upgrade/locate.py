"""Where each row of the format stamp lives, and whether it is in this repository.

:func:`locate_rows` is the one answer ``osprey upgrade --check``, the upgrade
engine, the build gate and the stamp writers share. It finds the repository a
command runs in, then places each known row: the ``deployment`` row in the
deployment's ``.osprey/format`` and the ``facility`` row at the root of the
facility tree, with the row's state against the number the installed ledger
reaches. Keys of either stamp file that name no known row are listed apart and
never change a row's state.

**Discovery.** From ``start`` the walk goes up to the nearest ``profile.yml``
file; that directory is a deployment. It never crosses the boundary: ``start``'s
git top-level and any directory on the way holding a ``.git`` entry. A ``.git``
entry git cannot answer for is refused with git's reason, never read as "no
git". Every directory the walk visits is first checked for a source zone held
aside by an interrupted ``osprey init``. With no ``profile.yml``, a machine
root matches: the directory holding ``identity.yaml`` when ``start`` is that
directory or inside it, or ``start/facility`` when that holds it. That is a
profile-less machine repository, with a facility row and no deployment row.
Neither inside git is a refusal naming the top-level and, when a deployment
lies above it, that deployment and the command to run there; outside git it is
:func:`~osprey.cli.repo_resolver.find_repo_root`'s own error.

**Foreign.** A facility root is foreign when it lies outside the repository
directory (the deployment, or a profile-less machine root itself), or in a
different git top-level; the top-levels are compared as values, ``None``
(no ``.git`` entry on the path) included. A foreign root is never written by
an upgrade run. It carries the command to run in it, ``cd <root> && osprey
upgrade``, only when discovery from that root lands on the same root as a
row that is not foreign; otherwise it carries a sentence saying why it cannot
be upgraded from its own directory.

The module reads files and asks git for top-levels; it writes nothing and
imports nothing from the build.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from osprey.upgrade.stamp import RowState, ledger_directory
from osprey.utils.workspace import PROFILE_FILENAME
from osprey_facility.format_stamp import StampRead
from osprey_facility.retired import repository_root

__all__ = ["RowLocation", "RowLocations", "locate_rows"]

#: The file whose directory is a machine root, as a mounting deployment requires.
_IDENTITY = "identity.yaml"

#: Where a deployment and a machine repository keep their facility tree.
_FACILITY = "facility"


@dataclass(frozen=True)
class RowLocation:
    """One known row of the stamp table: where it lives and where it stands.

    ``root`` is the directory holding the row's stamp file, ``None`` when there
    is no tree or it cannot be told. ``state`` is a :class:`RowState`;
    ``older_because`` is the clause of a row that is older because its tree
    still lies where an earlier release kept it. ``command`` is the command that
    upgrades a foreign root in its own directory; ``sentence`` is the repair of
    a row that has no command: why a foreign root cannot be upgraded from its
    own directory, a missing mount's remedy, or why the profile names no
    readable roots.
    """

    row: str
    root: Path | None
    read: StampRead | None
    current: int
    state: RowState
    shown: str | None
    older_because: str | None = None
    foreign: bool = False
    command: str | None = None
    sentence: str | None = None

    @property
    def remedy_there(self) -> str | None:
        """What upgrades a foreign root where it lies: its command, else why none does."""
        return f"run `{self.command}`" if self.command else self.sentence


@dataclass(frozen=True)
class RowLocations:
    """Every known row of the repository discovery landed on.

    ``repository`` is the directory the run acts on: the deployment, or a
    profile-less machine root. ``deployment`` says which: a profile-less
    machine repository has no deployment row. ``unknown`` holds one
    ``(file, key, value)`` per stamp key naming no known row, ``file`` as the
    owning row's ``shown``.
    """

    repository: Path
    deployment: bool
    rows: list[RowLocation]
    unknown: list[tuple[str, str, object]] = field(default_factory=list)

    def row(self, name: str) -> RowLocation | None:
        """The location of the row called ``name``, or ``None`` when there is none."""
        return next((location for location in self.rows if location.row == name), None)


def locate_rows(
    start: Path,
    *,
    repo_root: Path | None = None,
    ledgers: Mapping[str, Path] | None = None,
) -> RowLocations:
    """Locate every known row of the repository ``start`` lies in.

    Args:
        start: Where the command runs.
        repo_root: The repository the caller already resolved; discovery is
            skipped. A directory holding ``profile.yml`` is a deployment, any
            other a profile-less machine root.
        ledgers: Entry directories per row, setting each row's ``current``;
            the shipped ones by default.

    Raises:
        RepoNotFoundError: Discovery found no deployment or machine repository,
            or met a ``.git`` entry git cannot answer for, or a held-aside zone.
    """
    return _locate(start, repo_root, ledgers, trip=True)


# --- discovery ---------------------------------------------------------------------------


def _refused(message: str, start: Path) -> Exception:
    from osprey.cli.repo_resolver import RepoNotFoundError

    return RepoNotFoundError(message, searched_from=start)


def _git_entry(directory: Path) -> bool:
    entry = directory / ".git"
    return entry.exists() or entry.is_symlink()


def _git_reason(directory: Path) -> str:
    """Why git names no top-level for ``directory``, in git's words when it gives any."""
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        return f"git cannot be run: {error}"
    return result.stderr.strip() or "git names no top-level for it"


def _top(directory: Path, start: Path) -> Path | None:
    """The git top-level of ``directory``; ``None`` only when no ``.git`` entry is on its path.

    Raises:
        RepoNotFoundError: A ``.git`` entry is on the path and git names no
            top-level; never read as "no git".
    """
    holder = next((d for d in (directory, *directory.parents) if _git_entry(d)), None)
    if holder is None:
        return None
    top = repository_root(directory)
    if top is None:
        raise _refused(
            f"{holder} holds a .git entry, but git names no top-level for {directory}: "
            f"{_git_reason(directory)}\n\n"
            "Repair the repository (or git's access to it), then run the command again.",
            start,
        )
    return top


def _held_aside(directory: Path, start: Path) -> Exception:
    """The refusal for a repository whose source zone is held aside at ``directory``."""
    from osprey.cli.repo_resolver import RepoNotFoundError, find_repo_root

    try:
        find_repo_root(directory)
    except RepoNotFoundError as refused:
        if refused.held_aside is not None:
            return refused
    return _refused(
        f"{directory} is a deployment repo whose source zone is held aside.\n\n"
        "Re-run the init that was interrupted:\n"
        f"    osprey init {directory} --preset <NAME>",
        start,
    )


def _within(start: Path, bound: Path | None) -> list[Path]:
    """``start`` and its parents, up to and including ``bound`` (all of them when ``None``)."""
    walk: list[Path] = []
    for directory in (start, *start.parents):
        walk.append(directory)
        if directory == bound:
            break
    return walk


def _machine_root(start: Path, walk: list[Path]) -> Path | None:
    """The machine root ``start`` is, lies in, or is the parent of, within ``walk``."""
    if (start / _IDENTITY).is_file():
        return start
    if (start / _FACILITY / _IDENTITY).is_file():
        return start / _FACILITY
    return next((d for d in walk if (d / _IDENTITY).is_file()), None)


def _discover(start: Path) -> tuple[Path, bool]:
    """The repository ``start`` lies in, and whether it is a deployment."""
    from osprey.cli.repo_resolver import HELD_SOURCE_ZONE_DIRNAME, find_repo_root

    if not start.is_dir():
        find_repo_root(start)
    start = start.resolve()
    top = _top(start, start)
    bound = top
    if top is not None:
        holder = next(d for d in (start, *start.parents) if _git_entry(d))
        if holder.is_relative_to(top):
            bound = holder
    walk = _within(start, bound)
    for directory in walk:
        if (directory / PROFILE_FILENAME).is_file():
            return directory, True
        if (directory / HELD_SOURCE_ZONE_DIRNAME).is_dir():
            raise _held_aside(directory, start)
    machine = _machine_root(start, walk)
    if machine is not None:
        return machine, False
    if bound is None:
        find_repo_root(start)
        raise _refused(f"No OSPREY deployment repo found from {start}.", start)
    outer = next((d for d in bound.parents if (d / PROFILE_FILENAME).is_file()), None)
    beyond = (
        f"\n\nIt lies inside the deployment {outer}; to upgrade that deployment run:\n"
        f"    cd {outer} && osprey upgrade"
        if outer is not None
        else ""
    )
    raise _refused(
        f"{bound} is not an OSPREY deployment or machine repository: it holds no "
        f"{PROFILE_FILENAME} and no {_IDENTITY} on the way from {start}.{beyond}",
        start,
    )


# --- rows --------------------------------------------------------------------------------


def _shown(path: Path, repository: Path) -> str:
    """``path`` relative in POSIX form inside the repository, absolute outside it."""
    return path.relative_to(repository).as_posix() if path.is_relative_to(repository) else str(path)


class _Context:
    """One locate call's repository, its git top-level and what it has learned."""

    def __init__(self, repository: Path, start: Path, *, trip: bool) -> None:
        self.repository = repository
        self.start = start
        self.top = _top(repository, start)
        self.trip = trip

    def foreign(self, root: Path) -> bool:
        resolved = root.resolve()
        if not resolved.is_relative_to(self.repository):
            return True
        return _top(resolved, self.start) != self.top


def _round_trip(root: Path, ledgers: Mapping[str, Path] | None) -> tuple[str | None, str | None]:
    """The command upgrading ``root`` in its own directory, or the sentence saying why none does."""
    from osprey.cli.repo_resolver import RepoNotFoundError

    reached: str
    try:
        there = _locate(root, None, ledgers, trip=False)
    except RepoNotFoundError:
        reached = "no OSPREY deployment or machine repository"
    else:
        facility = there.row("facility")
        if (
            facility is not None
            and facility.root is not None
            and facility.root.resolve() == root
            and not facility.foreign
        ):
            return f"cd {root} && osprey upgrade", None
        reached = str(there.repository)
    return None, (
        f"{root} cannot be upgraded from its own directory: discovery there reaches "
        f"{reached}; give it an `{_IDENTITY}` or its own `{PROFILE_FILENAME}`"
    )


def _read_row(
    context: _Context,
    row: str,
    root: Path,
    read: StampRead,
    current: int,
    shown: str,
    ledgers: Mapping[str, Path] | None,
    *,
    older_because: str | None = None,
) -> RowLocation:
    from osprey.upgrade.stamp import evaluate

    state = evaluate(read, current)
    if older_because is not None and state is not RowState.UNREADABLE:
        state = RowState.OLDER
    foreign = row == "facility" and context.foreign(root)
    command = sentence = None
    if foreign:
        if context.trip:
            command, sentence = _round_trip(root.resolve(), ledgers)
        else:
            sentence = f"{root} lies outside the repository at {context.repository}"
    return RowLocation(
        row,
        root,
        read,
        current,
        state,
        shown,
        older_because=older_because,
        foreign=foreign,
        command=command,
        sentence=sentence,
    )


def _facility_at(
    context: _Context,
    root: Path,
    ledgers: Mapping[str, Path] | None,
    unknown: list[tuple[str, str, object]],
    *,
    older_because: str | None = None,
) -> RowLocation:
    """The facility row of the tree at ``root``; its stamp's unknown keys join ``unknown``."""
    from osprey_facility.format_stamp import (
        FORMAT_STAMP_NAME,
        current_facility_format,
        read_facility_stamp,
    )

    read = read_facility_stamp(root)
    shown = _shown(root / FORMAT_STAMP_NAME, context.repository)
    unknown.extend((shown, str(key), value) for key, value in read.unknown_rows.items())
    current = current_facility_format(ledger_directory("facility", ledgers))
    return _read_row(
        context, "facility", root, read, current, shown, ledgers, older_because=older_because
    )


def _facility_row(
    context: _Context, ledgers: Mapping[str, Path] | None, unknown: list[tuple[str, str, object]]
) -> RowLocation:
    from osprey import repo_layout
    from osprey.cli.machine_missing import machine_missing_remedy
    from osprey.repo_retired import ProfileRootsUnread, profile_facility_roots
    from osprey_facility.format_stamp import FORMAT_STAMP_NAME, current_facility_format
    from osprey_facility.roots import holds_machine_facts

    repository = context.repository
    current = current_facility_format(ledger_directory("facility", ledgers))
    roots = profile_facility_roots(repository)
    if isinstance(roots, ProfileRootsUnread):
        profile = repo_layout.entry("profile.yml").path
        return RowLocation(
            "facility", None, None, current, RowState.UNREADABLE, profile, sentence=roots.sentence
        )
    if roots.mounted:
        machine = roots.machine
        if not (machine / _IDENTITY).is_file():
            named = os.path.relpath(machine, repository)
            return RowLocation(
                "facility",
                machine,
                None,
                current,
                RowState.TREE_MISSING,
                _shown(machine / FORMAT_STAMP_NAME, repository),
                sentence=machine_missing_remedy(named, machine),
            )
        return _facility_at(context, machine, ledgers, unknown)
    if holds_machine_facts(roots.content):
        return _facility_at(context, roots.content, ledgers, unknown)
    facility = repo_layout.entry("facility")
    for former in facility.moved_from:
        earlier = repository.joinpath(*former.split("/"))
        if holds_machine_facts(earlier):
            return _facility_at(
                context,
                earlier,
                ledgers,
                unknown,
                older_because=(
                    f", and the facility tree is still at {former}/, where an earlier "
                    f"release kept it, not at {facility.path}/"
                ),
            )
    return RowLocation("facility", None, None, current, RowState.NO_TREE, None)


def _locate(
    start: Path, repo_root: Path | None, ledgers: Mapping[str, Path] | None, *, trip: bool
) -> RowLocations:
    from osprey.upgrade.stamp import (
        DEPLOYMENT_STAMP,
        current_deployment_format,
        read_deployment_stamp,
    )

    if repo_root is None:
        repository, deployment = _discover(start)
    else:
        repository = repo_root.resolve()
        deployment = (repository / PROFILE_FILENAME).is_file()
    context = _Context(repository, start, trip=trip)
    unknown: list[tuple[str, str, object]] = []
    if not deployment:
        row = _facility_at(context, repository, ledgers, unknown)
        return RowLocations(repository, False, [row], unknown)
    read = read_deployment_stamp(repository)
    current = current_deployment_format(ledger_directory("deployment", ledgers))
    unknown.extend((DEPLOYMENT_STAMP, str(key), value) for key, value in read.unknown_rows.items())
    rows = [
        _read_row(context, "deployment", repository, read, current, DEPLOYMENT_STAMP, ledgers),
        _facility_row(context, ledgers, unknown),
    ]
    return RowLocations(repository, True, rows, unknown)
