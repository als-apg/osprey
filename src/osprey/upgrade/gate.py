"""The upgrade gate every build and validate of a deployment passes first.

:func:`refuse_pending_upgrade` judges the stamp rows of the repository it is
given, as ``osprey upgrade --check`` does, and stops a command before it reads
the profile when the repository is not one this release can read as it stands:

- a row the locator stopped (a stamp newer than this release reads, holding a
  row it does not know, or unreadable; a ledger that does not load) prints its
  :class:`~osprey.upgrade.locate.RowStop` as ``--check`` and ``osprey
  upgrade`` print it: the message on the row's line, the remedy after ``→``;
- a ledger entry above a row's stamp that still has work and whose verdict is
  ``block`` names each such entry and its kind, and the command that does the
  work: ``cd <root> && osprey upgrade`` for a row of this repository, the
  machine repository's own command (or the sentence saying why there is none)
  for a facility tree that lies outside it;
- a facility tree still where an earlier release kept it, in a deployment no
  other row stops, prints where it lies: this release would read no tree there.

Every stop of one repository is one refusal. ``warn`` verdicts and notices
above a stamp print as warnings and let the command go on. A row with no stamp
to read (no facility tree, a missing mount, a profile naming no readable roots)
is left to the profile loader, which reports it in its own words.

**Overlay trees.** The facility tree of every overlay in ``profiles/`` is
judged. One inside this repository stops every command, whichever overlay the
host builds, because one ``osprey upgrade`` here brings it up to date. One
outside it (another git repository, or a directory outside the deployment, in
the same clone or not) is upgraded somewhere else, so it stops only the host
that builds an overlay naming it, as ``.env.variant`` selects. On any other host
the row is advisory (:attr:`~osprey.upgrade.locate.RowLocation.advisory`):
whatever would stop it prints as one warning per tree, naming the tree, the
overlay and what to run there, and the command goes on.

The module imports nothing from the build.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import click

from osprey.upgrade.stamp import RowState, ledger_directory

if TYPE_CHECKING:
    from osprey.upgrade.locate import RowLocation
    from osprey.upgrade.pending import Pending
    from osprey_facility.ledger import LedgerEntry

__all__ = ["UpgradeRefused", "refuse_pending_upgrade"]


class UpgradeRefused(click.ClickException):
    """A repository needs ``osprey upgrade`` (or a newer release) first; nothing was read.

    The message prints alone, with no ``Error: `` prefix, and the command line
    exits 1.
    """

    exit_code = 1

    def show(self, file: IO[Any] | None = None) -> None:
        """Write the message alone, with no ``Error: `` prefix.

        Args:
            file: The stream to write to; stderr when omitted.
        """
        (file or sys.stderr).write(self.format_message() + "\n")


def refuse_pending_upgrade(repo_root: Path) -> None:
    """Refuse the repository at *repo_root* when its stamp rows stop a build.

    Args:
        repo_root: The repository the caller already resolved: a deployment
            (it holds ``profile.yml``) or a profile-less machine root. It is
            never re-discovered.

    Raises:
        UpgradeRefused: With every stop of every row, in one message.
    """
    from osprey.cli import output
    from osprey.upgrade.locate import locate_rows
    from osprey.upgrade.pending import running_release

    locations = locate_rows(repo_root, repo_root=repo_root)
    release = running_release()
    stops: list[str] = []
    for location in locations.rows:
        if location.read is None or location.root is None:
            continue
        if location.advisory:
            _warn_advisory(location, release)
            continue
        if location.stop is not None:
            stops.append(f"  {location.label}: {location.stop.message}")
            stops.append(f"  → {location.stop.remedy}")
            continue
        if location.state is not RowState.OLDER:
            continue
        judged = _judged(location, release)
        blocked = [item for item in judged if item.verdict == "block"]
        for item in judged:
            entry = item.entry
            if item.verdict == "warn":
                output.warn(
                    f"{location.label}: {_named(entry)} has work left; releases from "
                    f"{entry.refuse_from} refuse to build until it is done",
                    "\n".join([*item.left, f"→ {_remedy(location, locations.repository)}"]),
                )
            elif item.verdict == "notice":
                output.warn(f"{location.label}: {_named(entry)}", entry.note)
        if not blocked:
            if location.older_because is not None and not stops:
                stops.append(f"  {location.label}: {location.older_because}")
                stops.append(f"  → {_remedy(location, locations.repository)}")
            continue
        where = (
            f"{location.label} at {location.root} (outside this repository)"
            if location.foreign
            else location.label
        )
        for item in blocked:
            stops.append(f"  {where}: {_named(item.entry)}")
            stops.extend(f"    - {line}" for line in item.left)
        stops.append(f"  → {_remedy(location, locations.repository)}")
    if stops:
        raise UpgradeRefused(
            "\n".join(
                [
                    f"The repository at {locations.repository} needs upgrading before "
                    "this release reads it; nothing was read.",
                    *stops,
                ]
            )
        )


def _judged(location: RowLocation, release: tuple[int, int] | None) -> list[Pending]:
    """The entries above a row's stamp, judged; a ledger that does not load is the row's stop."""
    from osprey.upgrade.pending import pending
    from osprey_facility.ledger import load_ledger

    entries, _errors = load_ledger(ledger_directory(location.row), location.row)
    return pending(location, entries, release)


def _named(entry: LedgerEntry) -> str:
    """How a line of the gate names an entry: its folder and its kind."""
    return f"{entry.path.name} ({entry.kind})"


def _warn_advisory(location: RowLocation, release: tuple[int, int] | None) -> None:
    """Print what would stop an advisory row as one warning; nothing when nothing would."""
    from osprey.cli import output

    said: list[str] = []
    if location.stop is not None:
        said.append(location.stop.message)
    elif location.state is RowState.OLDER:
        for item in _judged(location, release):
            if item.verdict == "notice":
                said.append(f"{_named(item.entry)}: {item.entry.note}")
            elif item.has_work:
                said.extend([_named(item.entry), *(f"  - {line}" for line in item.left)])
    if said:
        output.warn(
            f"{location.label} at {location.root} (outside this repository) needs attention; "
            f"{location.advisory_note}",
            "\n".join([*said, f"→ {location.advice}"]),
        )


def _remedy(location: RowLocation, repository: Path) -> str:
    """What does a row's pending work, worded as ``--check`` words it.

    A row of this repository is upgraded by one run in the repository judged;
    a foreign root by its own command, or the sentence saying why it has none.
    """
    if location.foreign:
        return location.remedy_there or f"run `osprey upgrade` in {location.root}"
    return f"run `cd {repository} && osprey upgrade`"
