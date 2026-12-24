"""``osprey upgrade``: take each row of the format stamp to the format this release reads.

:func:`run_upgrade` locates the rows of the repository a command runs in and
walks each one's ledger entries above its stamp, **in format order**:

* an **automatic** entry's ``plan(root)`` is checked by
  :func:`~osprey_facility.ledger.check_plan`, applied by
  :func:`~osprey_facility.ledger.apply_plan` (every move, then every write and
  delete, then the directories they leave empty removed) and the stamp raised
  by one; any failure, the stamp write included, restores the tree exactly,
  removed directories included, and stops the row;
* a **guided** entry with nothing left by hand is raised past; otherwise the
  row stops with the entry's guide and what is left;
* a **notice** is listed and raised past.

The deployment row runs first, because its entries move where the facility
tree lies; the rows are then located again at the same repository and each
facility row runs from where its tree lies now, one tree's stop holding up no
other. A row the run stops on leaves every later entry unreached, and a stopped
deployment row leaves every facility row unreached.

A plan maps each POSIX path relative to the row's root to new bytes, to
``None`` (delete), or to the ``str`` path it moves from. It is rejected whole,
with nothing written, when it breaks a rule of
:func:`~osprey_facility.ledger.check_plan`: a path outside the root, through a
symlinked directory or into another git repository, a write onto a link, a
move from nothing or onto something, or moves and writes that overlap. A
rewritten file keeps its mode; a new one gets ``0o644``. An applied move shows
as ``old → new``. The run never runs git: the report carries the moved paths,
relative to the git work tree the row lies in, for the one ``git add`` that
stages them.

The run never writes a foreign facility root: it reports the command that
upgrades it in its own directory, or why none does. A newer, unreadable or
unknown-row stamp, an unloadable ledger and a missing mounted tree each stop
their row with the :class:`~osprey.upgrade.locate.RowStop` located with it,
the words ``osprey upgrade --check`` and the build gate print; a tree still
where an earlier release kept it stops its row with the move left by hand. The OSPREY release that wrote the deployment
stamp is recorded once, when the deployment row ends current.

The module imports nothing from the build.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from osprey.upgrade.locate import RowLocation, RowStop, locate_rows
from osprey.upgrade.pending import Pending, entry_name, pending, running_release
from osprey.upgrade.stamp import (
    DEPLOYMENT_STAMP,
    OK_STATES,
    ReleaseRecorded,
    RowState,
    evaluate,
    ledger_directory,
    read_deployment_stamp,
    row_format,
    write_deployment_stamp,
)
from osprey_connectors.safety_file import atomic_replace
from osprey_facility.format_stamp import (
    FORMAT_STAMP_NAME,
    StampRead,
    StampWriteError,
    write_facility_stamp,
)
from osprey_facility.ledger import (
    CheckedPlan,
    LedgerEntry,
    PlanApplyFailed,
    PlanRefused,
    PlanUndo,
    apply_plan,
    check_plan,
    entries_between,
    load_ledger,
)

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

#: The directory of a root that holds what a machine writes, which git never tracks.
_UNTRACKED = "var"

#: Why the facility row did not run after the deployment row stopped.
_NOT_REACHED = "not reached: the deployment row stopped first"


class Applied(NamedTuple):
    """An automatic entry the run applied, with the files it changed.

    ``files`` shows a move as ``old → new`` and a write or delete as its
    path, relative to the row's root.
    """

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
    """One row's stamp before and after the run, its final state, and why it stopped.

    ``row`` is the row's :attr:`~osprey.upgrade.locate.RowLocation.label`, as in
    every other part of the report.
    ``stop`` is the row's :class:`~osprey.upgrade.locate.RowStop` when it
    stopped before any entry ran; ``sentence`` is then that stop on one line.
    """

    row: str
    before: int | None
    after: int | None
    state: RowState
    sentence: str | None
    stop: RowStop | None = None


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
    holding a row this release does not know. ``staged`` holds, once each,
    where every file the run moved lay before it and where it lies after it,
    relative to the git work tree its row lies in: what ``git add -A --``
    takes to stage the moves. A place a file only passed through is not one
    git ever tracked and is not named, and neither is a move into ``var/``,
    which no deployment tracks.
    """

    applied: list[Applied] = field(default_factory=list)
    left: list[Left] = field(default_factory=list)
    notices: list[Notice] = field(default_factory=list)
    not_reached: list[NotReached] = field(default_factory=list)
    rows: list[RowOutcome] = field(default_factory=list)
    foreign: list[ForeignRow] = field(default_factory=list)
    release: ReleaseRecorded | None = None
    ok: bool = False
    staged: list[str] = field(default_factory=list)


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
        if run.row(deployment):
            release = run.record_release(first.repository, deployment.current)
        again = locate_rows(start, repo_root=first.repository, ledgers=ledgers)
        unknown.extend(item for item in again.unknown if item not in unknown)
        locations = again
    else:
        locations = first
    waiting = run.stopped
    for facility in locations.rows:
        if facility.row != "facility":
            continue
        if waiting:
            run.unreached_row(facility)
        else:
            run.row(facility)
    run.report.staged.extend(_staged(run.moves))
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
        #: Every move applied, in order: the row's root, the old path and the new.
        self.moves: list[tuple[Path, str, str]] = []

    # --- rows -----------------------------------------------------------------------------

    def row(self, location: RowLocation) -> bool:
        """Run one row to its current format; True when it ends current."""
        entries, errors = load_ledger(ledger_directory(location.row, self.ledgers), location.row)
        read = location.read
        before = _stamped(read)
        stop = location.stop
        if stop is not None:
            return self._stop(location, entries, errors, stop.state, stop.sentence, stop)
        if location.root is None or read is None:
            # No tree to number: nothing to do, and nothing that stops the run.
            return self._end(location.label, None, None, location.state, None)
        if location.foreign:
            return self._foreign(location, entries, before)
        if location.older_because is not None:
            return self._moved(location, entries, before)
        return self._walk(location, entries, before)

    def _foreign(
        self, location: RowLocation, entries: list[LedgerEntry], before: int | None
    ) -> bool:
        assert location.root is not None
        judged: list[Pending] = []
        if location.state is RowState.OLDER:
            judged = pending(location, entries, self.release)
        self.report.foreign.append(
            ForeignRow(location.label, location.root, location.command, location.sentence, judged)
        )
        sentence = None if location.state is RowState.CURRENT else location.remedy_there
        return self._end(location.label, before, before, location.state, sentence)

    def _moved(self, location: RowLocation, entries: list[LedgerEntry], before: int | None) -> bool:
        """A tree still where an earlier release kept it: report the move, write nothing."""
        assert location.read is not None
        number = row_format(location.read)
        clause = (location.older_because or "").removeprefix(", and ").strip()
        remedy = (
            "move it by hand to where this release reads it, as the deployment's guided "
            "entry describes, then run `osprey upgrade` again"
        )
        self.report.left.append(Left(location.label, number, None, clause, [remedy]))
        self._unreached(location, entries_between(entries, number, location.current))
        return self._end(location.label, before, before, RowState.OLDER, f"{clause}; {remedy}")

    def _walk(self, location: RowLocation, entries: list[LedgerEntry], before: int | None) -> bool:
        """Apply, pass or stop at each entry above the stamp, raising it one format at a time."""
        assert location.root is not None and location.read is not None
        root = location.root
        number = row_format(location.read)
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
                        Notice(location.label, entry.format, entry.slug, entry.note)
                    )
                elif item.has_work:
                    sentence = self._work(location, root, item)
                    if sentence is not None:
                        self._unreached(
                            location, entries_between(entries, entry.format, location.current)
                        )
                        return self._end(location.label, before, number, RowState.OLDER, sentence)
                    number = entry.format
                    break  # re-judge the entries above on the tree this step left
                failed = self._raise(location, root, entry.format)
                if failed is not None:
                    self._unreached(location, entries_between(entries, number, location.current))
                    return self._end(location.label, before, number, RowState.OLDER, failed)
                number = entry.format
        state = RowState.CURRENT if number >= location.current else RowState.OLDER
        return self._end(location.label, before, number, state, None)

    def _work(self, location: RowLocation, root: Path, item: Pending) -> str | None:
        """Do the work of the first entry that has some; the sentence when the row stops.

        ``item`` carries the answer its entry's code gave when it was judged, so
        the code runs once; an item whose code could not answer carries the
        sentence saying why in ``left``.
        """
        entry, answer = item.entry, item.answer
        if answer is None:
            return item.left[0]
        if isinstance(answer, list):
            guide = entry.path / "guide.md"
            text = guide.read_text(encoding="utf-8") if guide.is_file() else entry.note
            self.report.left.append(
                Left(location.label, entry.format, entry.slug, text, list(answer))
            )
            return f"{entry_name(entry)} is left for you to do by hand"
        try:
            checked = self._apply(location, root, entry, answer)
        except _StepFailed as failed:
            return str(failed)
        self.report.applied.append(
            Applied(location.label, entry.format, entry.slug, checked.shown())
        )
        self.moves.extend((root, old, new) for old, new in checked.moves)
        return None

    # --- automatic steps ------------------------------------------------------------------

    def _apply(
        self, location: RowLocation, root: Path, entry: LedgerEntry, answer: dict[object, object]
    ) -> CheckedPlan:
        """Check and apply ``answer``, then raise the stamp; restore the tree on any failure."""
        try:
            checked = check_plan(answer, root)
        except PlanRefused as refused:
            raise _StepFailed(
                f"{entry_name(entry)}: `plan` {refused}; nothing was written"
            ) from refused
        undo: PlanUndo | None = None
        try:
            undo = apply_plan(checked, replace=atomic_replace)
            failed = self._raise(location, root, entry.format)
            if failed is not None:
                raise _StepFailed(failed)
        except Exception as exc:
            if undo is not None:
                undo.restore()
            if isinstance(exc, _StepFailed):
                raise _StepFailed(f"{entry_name(entry)}: {exc}; its changes were undone") from exc
            # A failure part-way through the plan is worded by the error underneath it.
            cause = exc.__cause__ if isinstance(exc, PlanApplyFailed) else None
            cause = cause or exc
            raise _StepFailed(
                f"{entry_name(entry)}: applying the step fails ({type(cause).__name__}: {cause}); "
                "its changes were undone"
            ) from exc
        return checked

    # --- stamps ---------------------------------------------------------------------------

    def _raise(self, location: RowLocation, root: Path, number: int) -> str | None:
        """Raise ``location``'s stamp to ``number``; the refusal sentence when it cannot be.

        A filesystem fault is a refusal too, named with the stamp file.
        """
        deployment = location.row == "deployment"
        try:
            if deployment:
                write_deployment_stamp(root, number, current=location.current, release=None)
            else:
                write_facility_stamp(root, number, current=location.current)
        except StampWriteError as refused:
            return str(refused)
        except OSError as fault:
            stamp = root / (DEPLOYMENT_STAMP if deployment else FORMAT_STAMP_NAME)
            return self._unwritable(stamp, fault)
        return None

    def record_release(self, repository: Path, current: int) -> ReleaseRecorded | None:
        """Record the running release in the deployment stamp, once its row is current.

        A refused or faulting write stops the run: the deployment row keeps the
        state its stamp reads and gains the sentence.
        """
        try:
            return write_deployment_stamp(repository, current, current=current)
        except (StampWriteError, OSError) as refused:
            sentence = (
                str(refused)
                if isinstance(refused, StampWriteError)
                else self._unwritable(repository / DEPLOYMENT_STAMP, refused)
            )
            outcome = self.report.rows[-1]
            read = read_deployment_stamp(repository)
            self.report.rows[-1] = outcome._replace(
                state=evaluate(read, current), sentence=sentence
            )
            self.stopped = True
            return None

    @staticmethod
    def _unwritable(stamp: Path, fault: OSError) -> str:
        """The sentence for a stamp the filesystem would not let the run write."""
        return f"{stamp}: the stamp cannot be written ({fault.strerror or fault}); make it writable"

    # --- reporting ------------------------------------------------------------------------

    def unreached_row(self, location: RowLocation) -> None:
        """List a facility row as not reached, with its entries when its stamp can be read."""
        entries, errors = load_ledger(ledger_directory(location.row, self.ledgers), location.row)
        self._stop(location, entries, errors, location.state, _NOT_REACHED)

    def _stop(
        self,
        location: RowLocation,
        entries: list[LedgerEntry],
        errors: list[str],
        state: RowState,
        sentence: str,
        stop: RowStop | None = None,
    ) -> bool:
        """End a row before any entry runs, listing its entries when its stamp can be read."""
        read = location.read
        before = _stamped(read)
        if read is not None and read.error is None and not errors:
            self._unreached(location, entries_between(entries, row_format(read), location.current))
        return self._end(location.label, before, before, state, sentence, stop)

    def _unreached(self, location: RowLocation, entries: list[LedgerEntry]) -> None:
        self.report.not_reached.extend(
            NotReached(location.label, entry.format, entry.slug, entry.kind) for entry in entries
        )

    def _end(
        self,
        row: str,
        before: int | None,
        after: int | None,
        state: RowState,
        sentence: str | None,
        stop: RowStop | None = None,
    ) -> bool:
        self.report.rows.append(RowOutcome(row, before, after, state, sentence, stop))
        if state not in OK_STATES:
            self.stopped = True
        return state is RowState.CURRENT


# --- helpers -----------------------------------------------------------------------------


def _stamped(read: StampRead | None) -> int | None:
    """The number a readable stamp gives its row (1 when absent), or None when there is none."""
    if read is None or read.error is not None:
        return None
    return row_format(read)


def _staged(moves: list[tuple[Path, str, str]]) -> list[str]:
    """Where each moved file lay before the run and lies after it, once each.

    A path is relative to the git work tree its row's root lies in: the
    nearest directory at or above the root holding a ``.git`` entry; no git
    command runs. A move out of a place an earlier one filled counts from
    where that one started. A row no work tree holds adds nothing.
    """
    joined: list[tuple[Path, str, str]] = []
    for root, old, new in moves:
        base = root.resolve()
        top = next((d for d in (base, *base.parents) if os.path.lexists(d / ".git")), None)
        if top is None or new.split("/")[0] == _UNTRACKED:
            continue
        inner = base.relative_to(top)
        source, target = (inner / old).as_posix(), (inner / new).as_posix()
        origin = source
        for at, first, last in reversed(joined):
            if at == top and _below(source, last):
                origin = first + source[len(last) :]
                break
        joined = [
            (at, first, target + last[len(source) :])
            if at == top and _below(last, source)
            else (at, first, last)
            for at, first, last in joined
        ]
        joined.append((top, origin, target))
    named: list[str] = []
    gone: list[str] = []
    for top, first, last in joined:
        if not any(_below(first, held) for held in gone):
            gone.append(first)
            named.append(first)
        if last not in named and os.path.lexists(top / last):
            named.append(last)
    return named


def _below(path: str, directory: str) -> bool:
    """Whether *path* is *directory* or lies in it."""
    return path == directory or path.startswith(f"{directory}/")
