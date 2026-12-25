"""Where each row of the format stamp lives, and whether it is in this repository.

:func:`locate_rows` is the one answer ``osprey upgrade --check``, the upgrade
engine, the build gate and the stamp writers share. It finds the repository a
command runs in, then places each known row: the ``deployment`` row in the
deployment's ``.osprey/format`` and a ``facility`` row at the root of each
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

**Trees.** ``profile.yml`` names the first facility row's tree. Each overlay in
``profiles/`` whose ``machine:`` names another tree adds a row of its own,
carrying the overlay's path, so a tree only one host builds is judged like the
rest. A ``machine:`` stated in an ``extends:`` base counts as the file's own. An
overlay naming a directory that holds no tree adds none: the machine may be
there only on the host that builds it, and the build of that overlay says when
it is missing.

**Foreign.** A facility root is foreign when it lies outside the repository
directory (the deployment, or a profile-less machine root itself), or in a
different git top-level; the top-levels are compared as values, ``None``
(no ``.git`` entry on the path) included. A foreign root is never written by
an upgrade run. It carries the command to run in it, ``cd <root> && osprey
upgrade``, only when discovery from that root lands on the same root as a
row that is not foreign; otherwise it carries a sentence saying why it cannot
be upgraded from its own directory. A tree only an overlay names, holding a
``.git`` entry git cannot answer for, is foreign too, its sentence naming the
overlay and git's reason: it is judged by its stamp like any other.

**Advisory.** A foreign tree that overlays alone name is advisory unless the
overlay this host builds is one of them: the row reports what is wrong and what
to run there, and stops nothing here. That overlay is the one
:func:`~osprey.cli.variant_selection.active_variant_overlay` reads from
``.env.variant``, asked once and only when there is such a tree; a file that is
not UTF-8 is refused by name. When several overlays name one tree the row
carries the selected one, else the first. The tree ``profile.yml`` names, and
any tree inside the repository, is never advisory.

**Moved trees.** The upgrade of an older deployment moves the tree at its
``data/facility`` to its ``facility``, while the ``machine:`` line naming it is
a line of this repository. A foreign row of a tree that will move says which
line to change after its command. When it has moved, the row stays: it is read
at the new place and its stop says which file and line to change to which
value.

**Stops.** A row this release cannot take any further carries its
:class:`RowStop`, judged here once for every surface that reports it: a ledger
of the row's package that does not load, a stamp that cannot be read, a stamp
newer than the ledger reaches, keys naming rows this release does not know,
for a facility row with no stamp to read, a profile naming no readable
roots or a mount holding no tree, and for an overlay's tree, a ``machine:``
still naming the place it moved from. The first that applies, in that order, is the
row's stop.

The module reads files and asks git for top-levels; it writes nothing and
imports nothing from the build.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from osprey.upgrade.stamp import (
    DEPLOYMENT_STAMP,
    OK_STATES,
    PACKAGE_OF_ROW,
    RowState,
    current_deployment_format,
    evaluate,
    ledger_directory,
    read_deployment_stamp,
)
from osprey.utils.workspace import PROFILE_FILENAME
from osprey_facility.format_stamp import StampRead
from osprey_facility.roots import repository_root

__all__ = ["RowLocation", "RowLocations", "RowStop", "locate_rows", "unknown_key_message"]

#: The file whose directory is a machine root, as a mounting deployment requires.
_IDENTITY = "identity.yaml"

#: Where a deployment and a machine repository keep their facility tree.
_FACILITY = "facility"


@dataclass(frozen=True)
class RowStop:
    """Why a row stops before any ledger entry runs, in the words every surface prints.

    ``message`` says what is wrong and ``remedy`` what repairs it; a report
    prints the message on the row's line and the remedy after ``→``.
    """

    state: RowState
    message: str
    remedy: str

    @property
    def sentence(self) -> str:
        """The stop on one line: the message, then the remedy."""
        return f"{self.message}; {self.remedy}"


def unknown_key_message(file: str, name: str) -> str:
    """What is wrong with a stamp file holding the key ``name`` of no known row."""
    return f"the stamp at {file} holds a `{name}` row this release does not know"


@dataclass(frozen=True)
class RowLocation:
    """One known row of the stamp table: where it lives and where it stands.

    ``root`` is the directory holding the row's stamp file, ``None`` when there
    is no tree or it cannot be told. ``state`` is a :class:`RowState`;
    ``older_because`` is the clause of a row that is older because its tree
    still lies where an earlier release kept it. ``command`` is the command that
    upgrades a foreign root in its own directory; ``sentence`` says why a
    foreign root without one cannot be upgraded from its own directory.
    ``stop`` is the row's :class:`RowStop` when it cannot be taken any further,
    else ``None``. ``overlay`` is the overlay file naming a facility tree
    ``profile.yml`` does not, ``None`` for every other row. ``advisory`` marks
    a foreign tree no build of this host reads: its row stops nothing here.
    ``edit`` is the change to make in this repository once the upgrade there
    has moved the tree, ``None`` when it moves nothing.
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
    stop: RowStop | None = None
    overlay: str | None = None
    advisory: bool = False
    edit: str | None = None

    @property
    def label(self) -> str:
        """The row's name in a report, telling the tree of an overlay from the profile's own."""
        return f"{self.row} of {self.overlay}" if self.overlay else self.row

    @property
    def remedy_there(self) -> str | None:
        """What upgrades a foreign root where it lies: its command, else why none does.

        The change to make here once the tree has moved comes after it.
        """
        there = f"run `{self.command}`" if self.command else self.sentence
        return f"{there}; {self.edit}" if there and self.edit else there

    @property
    def advice(self) -> str | None:
        """What an advisory row asks for on one line: its stop's remedy, then what to run there.

        A tree that is current where it moved to asks only for the ``machine:``
        line; a current row without a stop asks for nothing.
        """
        if self.stop is None:
            return None if self.state is RowState.CURRENT else self.remedy_there
        if self.stop.state is RowState.TREE_MISSING and self.state is RowState.CURRENT:
            return self.stop.remedy
        return f"{self.stop.remedy}; {self.remedy_there}"

    @property
    def advisory_note(self) -> str | None:
        """Why an advisory row stops nothing here; ``None`` for every other row."""
        if not self.advisory:
            return None
        return f"this host does not build {self.overlay}, so it stops nothing here"


@dataclass(frozen=True)
class RowLocations:
    """Every known row of the repository discovery landed on.

    ``repository`` is the directory the run acts on: the deployment, or a
    profile-less machine root. ``deployment`` says which: a profile-less
    machine repository has no deployment row. The facility row of the tree
    ``profile.yml`` names comes before those of the overlays. ``unknown`` holds one
    ``(file, key, value)`` per stamp key naming no known row, ``file`` as the
    owning row's ``shown``.
    """

    repository: Path
    deployment: bool
    rows: list[RowLocation]
    unknown: list[tuple[str, str, object]] = field(default_factory=list)

    def row(self, name: str) -> RowLocation | None:
        """The first location of the row called ``name``, or ``None`` when there is none."""
        return next((location for location in self.rows if location.row == name), None)

    @property
    def stopping_unknown(self) -> list[tuple[str, str, object]]:
        """The entries of ``unknown`` in the stamp of a row that is not advisory."""
        files = {location.shown for location in self.rows if not location.advisory}
        return [item for item in self.unknown if item[0] in files]

    @property
    def ok(self) -> bool:
        """Whether every row that is not advisory is current or has no tree, with no stop."""
        return all(
            location.advisory or (location.stop is None and location.state in OK_STATES)
            for location in self.rows
        )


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
            or met a ``.git`` entry git cannot answer for, or a held-aside zone;
            or which overlay this host builds is asked and cannot be told.
    """
    return _locate(start, repo_root, ledgers, trip=True)


# --- discovery ---------------------------------------------------------------------------


def _refused(message: str, start: Path, *, held_aside: Path | None = None) -> Exception:
    from osprey.cli.repo_resolver import RepoNotFoundError

    return RepoNotFoundError(message, searched_from=start, held_aside=held_aside)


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
        held_aside=directory,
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
    """One locate call's repository, its git top-level, its ledgers and what it has learned.

    ``unknown`` collects the keys of each stamp file read that name no known
    row, as :attr:`RowLocations.unknown` lists them.
    """

    def __init__(
        self, repository: Path, start: Path, ledgers: Mapping[str, Path] | None, *, trip: bool
    ) -> None:
        self.repository = repository
        self.start = start
        self.top = _top(repository, start)
        self.ledgers = ledgers
        self.trip = trip
        self.unknown: list[tuple[str, str, object]] = []

    def ledger(self, row: str) -> Path:
        """The entry directory of ``row`` this call judges against."""
        return ledger_directory(row, self.ledgers)

    def note_unknown(self, shown: str, read: StampRead) -> None:
        """List the keys of the stamp shown as ``shown`` that name no known row, once each."""
        if all(file != shown for file, _key, _value in self.unknown):
            self.unknown.extend(
                (shown, str(key), value) for key, value in read.unknown_rows.items()
            )

    @cached_property
    def selected(self) -> str | None:
        """The overlay this host builds, as :attr:`RowLocation.overlay` names it, or ``None``."""
        from osprey.cli.variant_selection import active_variant_overlay, variant_setting_path

        try:
            overlay = active_variant_overlay(self.repository)
        except UnicodeDecodeError:
            setting = variant_setting_path(self.repository)
            raise _refused(
                f"{setting} is not UTF-8 text, so which overlay this host builds cannot be "
                "told.\n\nSave it as UTF-8, then run the command again.",
                self.start,
            ) from None
        return None if overlay is None else _shown(overlay, self.repository)

    def foreign(self, root: Path) -> bool:
        resolved = root.resolve()
        if not resolved.is_relative_to(self.repository):
            return True
        return _top(resolved, self.start) != self.top

    def answered(self, root: Path) -> bool:
        """Whether git answers for ``root``, or need not be asked."""
        from osprey.cli.repo_resolver import RepoNotFoundError

        try:
            self.foreign(root)
        except RepoNotFoundError:
            return False
        return True


def _round_trip(
    root: Path, ledgers: Mapping[str, Path] | None
) -> tuple[str | None, str | None, bool]:
    """The command upgrading ``root`` in its own directory, or the sentence saying why none does.

    The last value says whether the deployment there still keeps the tree where
    an earlier release did, so its upgrade moves it.
    """
    from osprey.cli.repo_resolver import RepoNotFoundError

    reached: str
    try:
        there = _locate(root, None, ledgers, trip=False)
    except RepoNotFoundError:
        reached = "no OSPREY deployment or machine repository"
    else:
        for row in there.rows:
            if (
                row.row == "facility"
                and row.root is not None
                and row.root.resolve() == root
                and not row.foreign
            ):
                return f"cd {root} && osprey upgrade", None, row.older_because is not None
        reached = str(there.repository)
    return (
        None,
        f"{root} cannot be upgraded from its own directory: discovery there reaches "
        f"{reached}; give it an `{_IDENTITY}` or its own `{PROFILE_FILENAME}`",
        False,
    )


def _moved_place(tree: Path) -> Path | None:
    """Where a deployment's upgrade moves the tree it kept at ``tree``; ``None`` for any other."""
    from osprey import repo_layout

    former = tuple(repo_layout.FORMER_FACILITY_DIR.split("/"))
    if tree.parts[-len(former) :] != former:
        return None
    return tree.parents[len(former) - 1] / repo_layout.entry("facility").path


def _machine_edit(repository: Path, overlays: tuple[str, ...], place: Path) -> str:
    """Which ``machine:`` line of each of ``overlays`` to change, and to which value.

    The value keeps the spelling of the line when that reaches ``place``.
    """
    from osprey import repo_layout
    from osprey.repo_roots import overlay_machine_line

    former, now = repo_layout.FORMER_FACILITY_DIR, repo_layout.entry("facility").path
    edits: list[str] = []
    for overlay in overlays:
        line = overlay_machine_line(repository, overlay)
        if line is None:
            continue
        written = line.value.rstrip("/")
        value = written.removesuffix(former) + now
        if not written.endswith(former) or (repository / value).resolve() != place:
            value = str(place) if os.path.isabs(written) else os.path.relpath(place, repository)
        at = f"line {line.line} of {line.file}" if line.line else line.file
        edit = f"on {at} to `{value}`"
        if edit not in edits:
            edits.append(edit)
    return "set `machine:` " + " and ".join(edits)


def _read_stop(
    context: _Context, row: str, read: StampRead, current: int, shown: str
) -> RowStop | None:
    """The stop of a row whose stamp was read, in the order the module names, else ``None``."""
    from osprey_facility.ledger import load_ledger

    package = PACKAGE_OF_ROW[row]
    _entries, errors = load_ledger(context.ledger(row), row)
    if errors:
        return RowStop(
            RowState.UNREADABLE,
            f"the {package} installed ships ledger entries that do not load",
            f"reinstall {package}: " + "; ".join(errors),
        )
    if read.error is not None:
        return RowStop(RowState.UNREADABLE, f"the stamp at {shown} cannot be read", read.error)
    if evaluate(read, current) is RowState.NEWER:
        return RowStop(
            RowState.NEWER,
            f"the stamp at {shown} says format {read.number}, newer than format {current}, "
            "which this release reads",
            f"install a newer {package}",
        )
    names = [name for file, name, _value in context.unknown if file == shown]
    if names:
        message = (
            unknown_key_message(shown, names[0])
            if len(names) == 1
            else f"the stamp at {shown} holds "
            + ", ".join(f"`{name}`" for name in names)
            + " rows this release does not know"
        )
        return RowStop(RowState.UNKNOWN_ROW, message, f"install a newer {package}")
    return None


def _read_row(
    context: _Context,
    row: str,
    root: Path,
    read: StampRead,
    current: int,
    shown: str,
    *,
    older_because: str | None = None,
    overlays: tuple[str, ...] = (),
    moved_from: Path | None = None,
) -> RowLocation:
    state = evaluate(read, current)
    if older_because is not None and state is not RowState.UNREADABLE:
        state = RowState.OLDER
    unanswered = bool(overlays) and not context.answered(root)
    foreign = row == "facility" and (unanswered or context.foreign(root))
    overlay = overlays[0] if overlays else None
    advisory = False
    if foreign and overlays and context.trip:
        advisory = context.selected not in overlays
        if not advisory:
            overlay = context.selected
    command = sentence = edit = None
    if unanswered:
        sentence = (
            f"{overlay} names {root}, and git cannot answer for the .git entry there: "
            f"{_git_reason(root)}; repair that repository (or git's access to it), then run "
            "the command again"
        )
    elif foreign and not context.trip:
        sentence = f"{root} lies outside the repository at {context.repository}"
    elif foreign:
        command, sentence, moves = _round_trip(root.resolve(), context.ledgers)
        place = _moved_place(root) if moves else None
        if overlay is not None and place is not None:
            naming = overlays if advisory else (overlay,)
            edit = "that moves the tree, so then " + _machine_edit(
                context.repository, naming, place
            )
    stop = _read_stop(context, row, read, current, shown)
    if stop is None and moved_from is not None and overlay is not None:
        stop = RowStop(
            RowState.TREE_MISSING,
            f"`machine:` names {moved_from}, which holds no facility tree; it lies at {root} now",
            _machine_edit(context.repository, overlays if advisory else (overlay,), root),
        )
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
        stop=stop,
        overlay=overlay,
        advisory=advisory,
        edit=edit,
    )


def _facility_at(
    context: _Context,
    root: Path,
    *,
    older_because: str | None = None,
    overlays: tuple[str, ...] = (),
    moved_from: Path | None = None,
) -> RowLocation:
    """The facility row of the tree at ``root``; its stamp's unknown keys join the context's.

    ``overlays`` are those naming the tree when ``profile.yml`` does not, and
    ``moved_from`` the directory they name when the tree has moved from it.
    """
    from osprey_facility.format_stamp import (
        FORMAT_STAMP_NAME,
        current_facility_format,
        read_facility_stamp,
    )

    read = read_facility_stamp(root)
    shown = _shown(root / FORMAT_STAMP_NAME, context.repository)
    context.note_unknown(shown, read)
    current = current_facility_format(context.ledger("facility"))
    return _read_row(
        context,
        "facility",
        root,
        read,
        current,
        shown,
        older_because=older_because,
        overlays=overlays,
        moved_from=moved_from,
    )


def _facility_row(context: _Context) -> RowLocation:
    from osprey import repo_layout
    from osprey.cli.machine_missing import machine_missing_remedy
    from osprey.repo_roots import ProfileRootsUnread, profile_facility_roots
    from osprey_facility.format_stamp import FORMAT_STAMP_NAME, current_facility_format
    from osprey_facility.roots import holds_machine_facts

    repository = context.repository
    current = current_facility_format(context.ledger("facility"))
    roots = profile_facility_roots(repository)
    if isinstance(roots, ProfileRootsUnread):
        profile = repo_layout.entry("profile.yml").path
        stop = RowStop(
            RowState.UNREADABLE,
            f"where the facility tree lies cannot be read from {profile}",
            roots.sentence,
        )
        return RowLocation("facility", None, None, current, RowState.UNREADABLE, profile, stop=stop)
    if roots.mounted:
        machine = roots.machine
        if not os.path.isfile(machine / _IDENTITY):
            named = os.path.relpath(machine, repository)
            stop = RowStop(
                RowState.TREE_MISSING,
                f"`machine:` names {named}, which holds no {_IDENTITY}, "
                "so there is no facility tree to read",
                machine_missing_remedy(named, machine),
            )
            return RowLocation(
                "facility",
                machine,
                None,
                current,
                RowState.TREE_MISSING,
                _shown(machine / FORMAT_STAMP_NAME, repository),
                stop=stop,
            )
        return _facility_at(context, machine)
    if holds_machine_facts(roots.content):
        return _facility_at(context, roots.content)
    facility = repo_layout.entry("facility")
    former = repo_layout.FORMER_FACILITY_DIR
    earlier = repository.joinpath(*former.split("/"))
    if holds_machine_facts(earlier):
        return _facility_at(
            context,
            earlier,
            older_because=(
                f", and the facility tree is still at {former}/, where an earlier "
                f"release kept it, not at {facility.path}/"
            ),
        )
    return RowLocation("facility", None, None, current, RowState.NO_TREE, None)


def _overlay_rows(context: _Context, own: RowLocation) -> list[RowLocation]:
    """One facility row per directory overlays name and ``own`` does not.

    A directory holding no tree adds none, unless its tree is one that moved
    from there and is foreign where it lies now.
    """
    from osprey.repo_roots import overlay_facility_roots
    from osprey_facility.roots import holds_machine_facts

    named: dict[Path, list[str]] = {}
    held: set[Path] = set()
    own_tree = own.root.resolve() if own.root is not None else None
    for overlay, roots in overlay_facility_roots(context.repository).items():
        tree = roots.machine.resolve()
        if tree == own_tree:
            continue
        named.setdefault(tree, []).append(overlay)
        try:
            holds = os.path.isfile(tree / _IDENTITY) if roots.mounted else holds_machine_facts(tree)
        except OSError:  # a tree this user cannot look into is none this host can judge
            holds = False
        if holds:
            held.add(tree)
    rows: list[RowLocation] = []
    for tree, overlays in named.items():
        if tree in held:
            rows.append(_facility_at(context, tree, overlays=tuple(overlays)))
            continue
        place = _moved_place(tree)
        if place is None or not os.path.isfile(place / _IDENTITY):
            continue
        if not context.answered(place) or context.foreign(place):
            rows.append(_facility_at(context, place, overlays=tuple(overlays), moved_from=tree))
    return rows


def _locate(
    start: Path, repo_root: Path | None, ledgers: Mapping[str, Path] | None, *, trip: bool
) -> RowLocations:
    if repo_root is None:
        repository, deployment = _discover(start)
    else:
        repository = repo_root.resolve()
        deployment = (repository / PROFILE_FILENAME).is_file()
    context = _Context(repository, start, ledgers, trip=trip)
    if not deployment:
        return RowLocations(repository, False, [_facility_at(context, repository)], context.unknown)
    read = read_deployment_stamp(repository)
    current = current_deployment_format(context.ledger("deployment"))
    context.note_unknown(DEPLOYMENT_STAMP, read)
    row = _read_row(context, "deployment", repository, read, current, DEPLOYMENT_STAMP)
    facility = _facility_row(context)
    overlays = _overlay_rows(context, facility)
    return RowLocations(repository, True, [row, facility, *overlays], context.unknown)
