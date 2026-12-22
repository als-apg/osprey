"""``osprey upgrade``: take each row of the format stamp to the format this release reads.

:func:`run_upgrade` locates the rows of the repository a command runs in and
walks each one's ledger entries above its stamp, **in format order**:

* an **automatic** entry's ``plan(root)`` is validated, the files it names are
  snapshotted, the plan is applied and the stamp raised by one; any failure,
  the stamp write included, restores the snapshot byte for byte and stops the
  row;
* a **guided** entry with nothing left by hand is raised past; otherwise the
  row stops with the entry's guide and what is left;
* a **notice** is listed and raised past.

The deployment row runs first, because its entries move where the facility
tree lies; the rows are then located again at the same repository and the
facility row runs from where it lies now. A row the run stops on leaves every
later entry unreached, and a stopped deployment row leaves the whole facility
row unreached.

A plan is rejected whole, with nothing written, when any key is not a
relative POSIX path inside the row's root (symlinks resolved), lies in a
different git repository than the root, or maps to something other than bytes
or ``None``. A rewritten file keeps its mode; a new one gets ``0o644``.

The run never writes a foreign facility root: it reports the command that
upgrades it in its own directory, or why none does. A newer, unreadable or
unknown-row stamp, an unloadable ledger, a missing mounted tree, and a tree
still where an earlier release kept it each stop their row with the sentence
``osprey upgrade --check`` gives. The OSPREY release that wrote the deployment
stamp is recorded once, when the deployment row ends current.

The module imports nothing from the build.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, cast

from osprey.upgrade.locate import RowLocation, RowLocations, locate_rows
from osprey.upgrade.pending import EntryCodeError, Pending, entry_answer, pending, running_release
from osprey.upgrade.stamp import (
    OK_STATES,
    PACKAGE_OF_ROW,
    ReleaseRecorded,
    RowState,
    evaluate,
    ledger_directory,
    read_deployment_stamp,
    write_deployment_stamp,
)
from osprey_connectors.safety_file import atomic_replace
from osprey_facility.format_stamp import StampRead, StampWriteError, write_facility_stamp
from osprey_facility.ledger import LedgerEntry, entries_between, load_ledger

__all__ = [
    "Applied",
    "ForeignRow",
    "Left",
    "Notice",
    "NotReached",
    "RowOutcome",
    "UpgradeReport",
    "run_upgrade",
]

#: The format a row without a stamp, or a stamp without the row, stands at.
_UNSTAMPED_FORMAT = 1

#: The mode of a file a step creates; a rewritten file keeps its own.
_NEW_FILE_MODE = 0o644

#: Why the facility row did not run after the deployment row stopped.
_NOT_REACHED = "not reached: the deployment row stopped first"


class Applied(NamedTuple):
    """An automatic entry the run applied, with the files it changed."""

    row: str
    format: int
    slug: str
    files: list[str]


class Left(NamedTuple):
    """Where a row stopped for work by hand: the guide, and what is left."""

    row: str
    format: int
    slug: str | None
    guide_text: str
    remaining: list[str]


class Notice(NamedTuple):
    """A notice entry the run passed, with its note."""

    row: str
    format: int
    slug: str
    note: str


class NotReached(NamedTuple):
    """An entry the run did not reach because its row, or the row before, stopped."""

    row: str
    format: int
    slug: str
    kind: str


class RowOutcome(NamedTuple):
    """One row's stamp before and after the run, its final state, and why it stopped."""

    row: str
    before: int | None
    after: int | None
    state: RowState
    sentence: str | None


class ForeignRow(NamedTuple):
    """A row whose tree lies outside the repository: never written, upgraded where it lies."""

    row: str
    root: Path
    command: str | None
    sentence: str | None
    pending: list[Pending]


@dataclass(frozen=True)
class UpgradeReport:
    """What one ``osprey upgrade`` run did, left, and leaves for elsewhere.

    ``release`` is the release the deployment stamp records after the run, or
    ``None`` when the run left the deployment row not current or there is no
    deployment row. ``ok`` is true exactly when ``osprey upgrade --check`` on
    the result would be: every row ``current`` or ``no_tree`` and no stamp
    holding a row this release does not know.
    """

    applied: list[Applied] = field(default_factory=list)
    left: list[Left] = field(default_factory=list)
    notices: list[Notice] = field(default_factory=list)
    not_reached: list[NotReached] = field(default_factory=list)
    rows: list[RowOutcome] = field(default_factory=list)
    foreign: list[ForeignRow] = field(default_factory=list)
    release: ReleaseRecorded | None = None
    ok: bool = False


def run_upgrade(start: Path, *, ledgers: Mapping[str, Path] | None = None) -> UpgradeReport:
    """Upgrade the repository ``start`` lies in, row by row, and report what happened.

    Args:
        start: Where the command runs.
        ledgers: Entry directories per row; the shipped ones by default.

    Raises:
        RepoNotFoundError: Discovery found no deployment or machine repository.
    """
    run = _Run(ledgers, running_release())
    first = locate_rows(start, ledgers=ledgers)
    unknown = list(first.unknown)
    release: ReleaseRecorded | None = None
    if first.deployment:
        deployment = first.row("deployment")
        assert deployment is not None
        if run.row(deployment, first):
            release = run.record_release(first.repository, deployment.current)
        again = locate_rows(start, repo_root=first.repository, ledgers=ledgers)
        unknown.extend(item for item in again.unknown if item not in unknown)
        locations = again
    else:
        locations = first
    facility = locations.row("facility")
    if facility is not None:
        if run.stopped:
            run.unreached_row(facility)
        else:
            run.row(facility, locations)
    report = run.report
    ok = not unknown and all(outcome.state in OK_STATES for outcome in report.rows)
    return dataclasses.replace(report, release=release, ok=ok)


class _StepFailed(Exception):
    """An automatic step that could not be applied; the message is the sentence."""


class _Run:
    """One upgrade run: the report it builds and whether a row has stopped it."""

    def __init__(self, ledgers: Mapping[str, Path] | None, release: tuple[int, int] | None):
        self.ledgers = ledgers
        self.release = release
        self.report = UpgradeReport()
        self.stopped = False

    # --- rows -----------------------------------------------------------------------------

    def row(self, location: RowLocation, locations: RowLocations) -> bool:
        """Run one row to its current format; True when it ends current."""
        entries, errors = load_ledger(ledger_directory(location.row, self.ledgers), location.row)
        read = location.read
        before = _stamped(read)
        stop = self._row_level_stop(location, locations, errors)
        if stop is not None:
            return self._stop(location, entries, errors, *stop)
        if location.root is None or read is None:
            # No tree to number: nothing to do, and nothing that stops the run.
            return self._end(location.row, None, None, location.state, location.sentence)
        if location.foreign:
            return self._foreign(location, entries, before)
        if location.older_because is not None:
            return self._moved(location, entries, before)
        return self._walk(location, entries, before)

    def _row_level_stop(
        self, location: RowLocation, locations: RowLocations, errors: list[str]
    ) -> tuple[RowState, str] | None:
        """The state and sentence of a row that stops before any entry runs, else None."""
        package = PACKAGE_OF_ROW[location.row]
        read = location.read
        if read is None:
            if location.state in (RowState.TREE_MISSING, RowState.UNREADABLE):
                return location.state, location.sentence or f"the {location.row} row cannot be read"
            return None
        if errors:
            return RowState.UNREADABLE, f"reinstall {package}: " + "; ".join(errors)
        if read.error is not None:
            return RowState.UNREADABLE, read.error
        if evaluate(read, location.current) is RowState.NEWER:
            return (
                RowState.NEWER,
                f"the stamp at {location.shown} says format {read.number}, newer than format "
                f"{location.current}, which this release reads; install a newer {package}",
            )
        for file, name, _value in locations.unknown:
            if file == location.shown:
                return (
                    RowState.UNKNOWN_ROW,
                    f"the stamp at {file} holds a `{name}` row this release does not know; "
                    f"install a newer {package}",
                )
        return None

    def _foreign(
        self, location: RowLocation, entries: list[LedgerEntry], before: int | None
    ) -> bool:
        assert location.root is not None
        judged: list[Pending] = []
        if location.state is RowState.OLDER:
            judged = pending(location, entries, self.release)
        self.report.foreign.append(
            ForeignRow(location.row, location.root, location.command, location.sentence, judged)
        )
        sentence = None if location.state is RowState.CURRENT else location.remedy_there
        return self._end(location.row, before, before, location.state, sentence)

    def _moved(self, location: RowLocation, entries: list[LedgerEntry], before: int | None) -> bool:
        """A tree still where an earlier release kept it: report the move, write nothing."""
        number = before or _UNSTAMPED_FORMAT
        clause = (location.older_because or "").removeprefix(", and ").strip()
        remedy = (
            "move it by hand to where this release reads it, as the deployment's guided "
            "entry describes, then run `osprey upgrade` again"
        )
        self.report.left.append(Left(location.row, number, None, clause, [remedy]))
        self._unreached(entries_between(entries, number, location.current))
        return self._end(location.row, before, before, RowState.OLDER, f"{clause}; {remedy}")

    def _walk(self, location: RowLocation, entries: list[LedgerEntry], before: int | None) -> bool:
        """Apply, pass or stop at each entry above the stamp, raising it one format at a time."""
        assert location.root is not None and location.read is not None
        root = location.root
        number = before or _UNSTAMPED_FORMAT
        while number < location.current:
            here = dataclasses.replace(
                location, read=dataclasses.replace(location.read, present=True, number=number)
            )
            judged = pending(here, entries, self.release)
            if not judged:
                break
            for item in judged:
                entry = item.entry
                if item.verdict == "not_reached":
                    continue
                if entry.kind == "notice":
                    self.report.notices.append(
                        Notice(entry.row, entry.format, entry.slug, entry.note)
                    )
                elif item.has_work:
                    sentence = self._work(location, root, entry)
                    if sentence is not None:
                        self._unreached(entries_between(entries, entry.format, location.current))
                        return self._end(location.row, before, number, RowState.OLDER, sentence)
                    number = entry.format
                    break  # re-judge the entries above on the tree this step left
                failed = self._raise(location, root, entry.format)
                if failed is not None:
                    self._unreached(entries_between(entries, number, location.current))
                    return self._end(location.row, before, number, RowState.OLDER, failed)
                number = entry.format
        state = RowState.CURRENT if number >= location.current else RowState.OLDER
        return self._end(location.row, before, number, state, None)

    def _work(self, location: RowLocation, root: Path, entry: LedgerEntry) -> str | None:
        """Do the work of the first entry that has some; the sentence when the row stops."""
        try:
            answer = entry_answer(entry, root)
        except EntryCodeError as exc:
            return str(exc)
        if isinstance(answer, list):
            if not answer:
                return self._raise(location, root, entry.format)
            guide = entry.path / "guide.md"
            text = guide.read_text(encoding="utf-8") if guide.is_file() else entry.note
            self.report.left.append(Left(entry.row, entry.format, entry.slug, text, list(answer)))
            return f"{_name(entry)} is left for you to do by hand"
        try:
            files = self._apply(location, root, entry, answer)
        except _StepFailed as failed:
            return str(failed)
        self.report.applied.append(Applied(entry.row, entry.format, entry.slug, files))
        return None

    # --- automatic steps ------------------------------------------------------------------

    def _apply(
        self, location: RowLocation, root: Path, entry: LedgerEntry, answer: dict[object, object]
    ) -> list[str]:
        """Validate, snapshot and apply ``answer``, then raise the stamp; restore on any failure."""
        targets = _validated(entry, root, answer)
        plan = cast(dict[str, bytes | None], answer)
        snapshot = _Snapshot(targets.values())
        try:
            for key, target in targets.items():
                value = plan[key]
                if value is None:
                    target.unlink()
                else:
                    snapshot.make_parents(target)
                    atomic_replace(target, value, mode=snapshot.mode(target))
            failed = self._raise(location, root, entry.format)
            if failed is not None:
                raise _StepFailed(failed)
        except Exception as exc:
            snapshot.restore()
            if isinstance(exc, _StepFailed):
                raise _StepFailed(f"{_name(entry)}: {exc}; its changes were undone") from exc
            raise _StepFailed(
                f"{_name(entry)}: applying the step fails ({type(exc).__name__}: {exc}); "
                "its changes were undone"
            ) from exc
        return sorted(targets)

    # --- stamps ---------------------------------------------------------------------------

    def _raise(self, location: RowLocation, root: Path, number: int) -> str | None:
        """Raise ``location``'s stamp to ``number``; the refusal sentence when it cannot be."""
        try:
            if location.row == "deployment":
                write_deployment_stamp(root, number, current=location.current, release=None)
            else:
                write_facility_stamp(root, number, current=location.current)
        except StampWriteError as refused:
            return str(refused)
        return None

    def record_release(self, repository: Path, current: int) -> ReleaseRecorded | None:
        """Record the running release in the deployment stamp, once its row is current."""
        try:
            return write_deployment_stamp(repository, current, current=current)
        except StampWriteError as refused:
            outcome = self.report.rows[-1]
            read = read_deployment_stamp(repository)
            self.report.rows[-1] = outcome._replace(
                state=evaluate(read, current), sentence=str(refused)
            )
            self.stopped = True
            return None

    # --- reporting ------------------------------------------------------------------------

    def unreached_row(self, location: RowLocation) -> None:
        """List the facility row as not reached, with its entries when its stamp can be read."""
        entries, errors = load_ledger(ledger_directory(location.row, self.ledgers), location.row)
        self._stop(location, entries, errors, location.state, _NOT_REACHED)

    def _stop(
        self,
        location: RowLocation,
        entries: list[LedgerEntry],
        errors: list[str],
        state: RowState,
        sentence: str,
    ) -> bool:
        """End a row before any entry runs, listing its entries when its stamp can be read."""
        read = location.read
        before = _stamped(read)
        if read is not None and read.error is None and not errors:
            self._unreached(entries_between(entries, before or 1, location.current))
        return self._end(location.row, before, before, state, sentence)

    def _unreached(self, entries: list[LedgerEntry]) -> None:
        self.report.not_reached.extend(
            NotReached(entry.row, entry.format, entry.slug, entry.kind) for entry in entries
        )

    def _end(
        self, row: str, before: int | None, after: int | None, state: RowState, sentence: str | None
    ) -> bool:
        self.report.rows.append(RowOutcome(row, before, after, state, sentence))
        if state not in OK_STATES:
            self.stopped = True
        return state is RowState.CURRENT


# --- helpers -----------------------------------------------------------------------------


def _stamped(read: StampRead | None) -> int | None:
    """The number a readable stamp gives its row (1 when absent), or None when there is none."""
    if read is None or read.error is not None:
        return None
    return _UNSTAMPED_FORMAT if read.number is None else read.number


def _name(entry: LedgerEntry) -> str:
    return f"{entry.row} entry `{entry.path.name}`"


def _validated(entry: LedgerEntry, root: Path, answer: dict[object, object]) -> dict[str, Path]:
    """Each plan key and the file it writes, or :class:`_StepFailed` naming the first bad key."""

    def refuse(problem: str) -> _StepFailed:
        return _StepFailed(f"{_name(entry)}: `plan` {problem}; nothing was written")

    base = root.resolve()
    targets: dict[str, Path] = {}
    for key, value in answer.items():
        if not isinstance(key, str) or not key:
            raise refuse(f"returns the key {key!r}; every key is a relative POSIX path")
        relative = Path(key)
        if relative.is_absolute() or ".." in relative.parts:
            raise refuse(f"returns `{key}`; every key is a relative path inside {root}")
        target = (root / relative).resolve()
        if not target.is_relative_to(base) or target == base:
            raise refuse(f"returns `{key}`, which resolves outside {root}")
        inner = target.relative_to(base)
        if ".git" in inner.parts or any(
            _git_entry(base.joinpath(*inner.parts[:depth])) for depth in range(1, len(inner.parts))
        ):
            raise refuse(f"returns `{key}`, which lies in a different git repository than {root}")
        if value is not None and not isinstance(value, bytes):
            raise refuse(f"maps `{key}` to {type(value).__name__}; give bytes, or None to delete")
        if target.is_dir():
            raise refuse(f"returns `{key}`, which is a directory, not a file")
        if value is None and not target.is_file():
            raise refuse(f"deletes `{key}`, which does not exist")
        targets[key] = target
    return targets


def _git_entry(directory: Path) -> bool:
    entry = directory / ".git"
    return entry.exists() or entry.is_symlink()


class _Snapshot:
    """The files a step writes, as they were, and the directories it creates."""

    def __init__(self, targets: Iterable[Path]) -> None:
        self._files: dict[Path, tuple[bytes, int] | None] = {}
        for target in targets:
            if target in self._files:
                continue
            if target.is_file():
                self._files[target] = (target.read_bytes(), target.stat().st_mode & 0o7777)
            else:
                self._files[target] = None
        self._created: list[Path] = []

    def mode(self, target: Path) -> int:
        """The mode ``target`` had, or the new-file mode when it did not exist."""
        held = self._files.get(target)
        return _NEW_FILE_MODE if held is None else held[1]

    def make_parents(self, target: Path) -> None:
        """Create ``target``'s missing parent directories, remembering each one."""
        missing = [d for d in (target.parent, *target.parent.parents) if not d.exists()]
        for directory in reversed(missing):
            directory.mkdir()
            self._created.append(directory)

    def restore(self) -> None:
        """Put every file back as it was and remove every directory the step created."""
        for target, held in self._files.items():
            if held is None:
                if target.is_file() or target.is_symlink():
                    target.unlink()
            else:
                data, mode = held
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_replace(target, data, mode=mode)
        for directory in reversed(self._created):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
