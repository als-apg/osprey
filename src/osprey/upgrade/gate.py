"""The upgrade gate every build and validate of a deployment passes first.

:func:`refuse_pending_upgrade` judges the stamp rows of the repository it is
given, as ``osprey upgrade --check`` does, and stops a command before it reads
the profile when the repository is not one this release can read as it stands:

- a stamp newer than this release reads, or holding a row it does not know,
  names the package to install newer and the stamp file;
- an unreadable stamp names its reason;
- a ledger entry above a row's stamp that still has work and whose verdict is
  ``block`` names each such entry and its kind, and the command that does the
  work: ``cd <root> && osprey upgrade`` for a row of this repository, the
  machine repository's own command (or the sentence saying why there is none)
  for a facility tree that lies outside it.

Every stop of one repository is one refusal. ``warn`` verdicts and notices
above a stamp print as warnings and let the command go on. A row with no
stamp to read (no facility tree, a missing mount, a profile naming no readable
roots) is left to the profile loader, which reports it in its own words.

The module imports nothing from the build.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import click

from osprey.upgrade.stamp import RowState

if TYPE_CHECKING:
    from osprey.upgrade.locate import RowLocation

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
    from osprey.upgrade import stamp
    from osprey.upgrade.locate import locate_rows
    from osprey.upgrade.pending import pending, running_release
    from osprey_facility.ledger import load_ledger

    locations = locate_rows(repo_root, repo_root=repo_root)
    release = running_release()
    stops: list[str] = []
    for location in locations.rows:
        read = location.read
        if read is None or location.root is None:
            continue
        package = stamp.PACKAGE_OF_ROW[location.row]
        entries, errors = load_ledger(stamp.ledger_directory(location.row), location.row)
        if errors:
            stops.append(f"  {location.row}: reinstall {package}: " + "; ".join(errors))
            continue
        if read.error is not None:
            stops.append(f"  {location.row}: the stamp at {location.shown} cannot be read")
            stops.append(f"    - {read.error}")
            continue
        if stamp.evaluate(read, location.current) is RowState.NEWER:
            stops.append(
                f"  {location.row}: the stamp at {location.shown} says format {read.number}, "
                f"newer than format {location.current}, which this release reads"
            )
            stops.append(f"  → install a newer {package}")
            continue
        unknown = [name for file, name, _ in locations.unknown if file == location.shown]
        if unknown:
            stops.extend(
                f"  {location.row}: the stamp at {location.shown} holds a `{name}` row "
                "this release does not know"
                for name in unknown
            )
            stops.append(f"  → install a newer {package}")
            continue
        if location.state is not RowState.OLDER:
            continue
        judged = pending(location, entries, release)
        blocked = [item for item in judged if item.verdict == "block"]
        for item in judged:
            entry = item.entry
            named = f"{entry.format:03d}-{entry.slug} ({entry.kind})"
            if item.verdict == "warn":
                output.warn(
                    f"{location.row}: {named} has work left; releases from "
                    f"{entry.refuse_from} refuse to build until it is done",
                    "\n".join([*item.left, f"→ {_remedy(location, locations.repository)}"]),
                )
            elif item.verdict == "notice":
                output.warn(f"{location.row}: {named}", entry.note)
        if not blocked:
            continue
        where = (
            f"{location.row} at {location.root} (outside this repository)"
            if location.foreign
            else location.row
        )
        for item in blocked:
            entry = item.entry
            stops.append(f"  {where}: {entry.format:03d}-{entry.slug} ({entry.kind})")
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


def _remedy(location: RowLocation, repository: Path) -> str:
    """What does a row's pending work, worded as ``--check`` words it.

    A row of this repository is upgraded by one run in the repository judged;
    a foreign root by its own command, or the sentence saying why it has none.
    """
    if location.foreign:
        return location.remedy_there or f"run `osprey upgrade` in {location.root}"
    return f"run `cd {repository} && osprey upgrade`"
