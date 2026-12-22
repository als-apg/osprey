"""``osprey upgrade``: bring a repository to the formats the installed release reads.

A bare run hands the repository to the upgrade engine, which applies the
automatic ledger entries, stops at the first guided one with its guide and
what is left, and records the running release in ``.osprey/format`` once the
deployment row is current. The command prints what the run did and left; the
engine is imported only when the command runs.

``--check`` reads the two rows of the format stamp -- the deployment row in the
repository's ``.osprey/format`` and the facility row at the root of the
facility tree -- and places each against the number the installed packages
reach, listing the ledger entries an older row still has to take. It also shows
the readers' contract of ``facility.json``: the header this release writes and
the one the last build wrote.

The check writes nothing and reads every file raw: the profile is read as YAML,
never through the profile loader, so a repository whose profile or layout this
release would refuse is still reported on. It imports nothing from the build.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from osprey.cli.repo_resolver import repo_option
from osprey.upgrade.stamp import OK_STATES, PACKAGE_OF_ROW, RowState

if TYPE_CHECKING:
    from osprey.upgrade.engine import UpgradeReport
    from osprey.upgrade.locate import RowLocation, RowLocations
    from osprey.upgrade.stamp import ReleaseRecorded
    from osprey_facility.ledger import LedgerEntry

__all__ = ["ci_release_line", "upgrade"]


@dataclass
class _Row:
    """One row of the ``--check`` table, in the shape ``--json`` prints."""

    row: str
    state: str
    stamp: object
    current: int | None
    path: str | None
    present: bool
    message: str
    remedy: str | None
    entries: list[dict[str, Any]] = field(default_factory=list)


def _entry_document(entry: LedgerEntry) -> dict[str, Any]:
    return {"format": entry.format, "kind": entry.kind, "slug": entry.slug, "note": entry.note}


def _stamp_row(location: RowLocation, ledger: tuple[list[LedgerEntry], list[str]]) -> _Row:
    """The ``--check`` row for one located stamp row, judged against its ledger."""
    from osprey.upgrade.stamp import evaluate
    from osprey_facility.ledger import entries_between

    row = location.row
    package = PACKAGE_OF_ROW[row]
    read = location.read
    shown = location.shown
    current = location.current
    if read is None:
        # Only the facility row is located without a stamp read: no tree, a
        # missing mount, or a profile naming no readable roots.
        from osprey_facility.format_stamp import FORMAT_STAMP_NAME

        return _Row(
            row,
            location.state,
            None,
            current,
            shown,
            location.root is not None and (location.root / FORMAT_STAMP_NAME).is_file(),
            "",
            location.sentence,
        )
    entries, errors = ledger
    base = _Row(row, "", read.number, current, shown, read.present, "", None)
    if errors:
        base.state = RowState.UNREADABLE
        base.message = f"the {package} installed ships ledger entries that do not load"
        base.remedy = f"reinstall {package}: " + "; ".join(errors)
        return base
    if evaluate(read, current) is RowState.UNREADABLE:
        base.state = RowState.UNREADABLE
        base.message = f"the stamp at {shown} cannot be read"
        base.remedy = read.error
        return base
    number = 1 if read.number is None else read.number
    if not read.present:
        said = f"the stamp file {shown} is absent, which reads as format 1"
    elif read.number is None:
        said = f"the stamp at {shown} has no `{row}` row, which reads as format 1"
    else:
        said = f"the stamp at {shown} says format {number}"
    state = location.state
    base.state = state
    if state is RowState.CURRENT:
        base.message = f"{said}, the format this release reads"
    elif state is RowState.OLDER:
        base.message = f"{said}; this release reads format {current}{location.older_because or ''}"
        base.remedy = location.remedy_there if location.foreign else "run `osprey upgrade`"
        base.entries = [_entry_document(e) for e in entries_between(entries, number, current)]
    else:
        base.message = f"{said}, newer than format {current}, which this release reads"
        base.remedy = f"install a newer {package}"
    return base


def _unknown_row(file: str, name: str, value: object, owner: str) -> _Row:
    """The ``unknown_row`` row for a stamp key that names no row this release knows."""
    return _Row(
        name,
        RowState.UNKNOWN_ROW,
        value,
        None,
        file,
        True,
        f"the stamp at {file} holds a `{name}` row this release does not know",
        f"install a newer {PACKAGE_OF_ROW[owner]}",
    )


def _without_stamp_message(location: RowLocation, repository: Path) -> str:
    """The message of a row that has no stamp to read."""
    from osprey import repo_layout

    if location.state is RowState.UNREADABLE:
        return f"where the facility tree lies cannot be read from {location.shown}"
    if location.state is RowState.TREE_MISSING and location.root is not None:
        named = os.path.relpath(location.root, repository)
        return (
            f"`machine:` names {named}, which holds no identity.yaml, "
            "so there is no facility tree to read"
        )
    return (
        f"{repo_layout.entry('facility').path}/ holds no machine facts and profile.yml "
        "states no `machine:`, so the deployment has no facility tree to number"
    )


def _rows(locations: RowLocations) -> list[_Row]:
    """The ``--check`` rows: each known row, then the unknown keys of its stamp file."""
    from osprey.upgrade.stamp import ledger_directory
    from osprey_facility.ledger import load_ledger

    rows: list[_Row] = []
    for location in locations.rows:
        ledger = load_ledger(ledger_directory(location.row), location.row)
        row = _stamp_row(location, ledger)
        if location.read is None:
            row.message = _without_stamp_message(location, locations.repository)
        rows.append(row)
        rows.extend(
            _unknown_row(file, key, value, location.row)
            for file, key, value in locations.unknown
            if file == location.shown
        )
    return rows


def _contracts(repo: Path) -> list[dict[str, Any]]:
    """The readers' contracts: the header this release writes and the last build's."""
    from osprey_connectors.workspace import BUILD_DIR_NAME
    from osprey_facility import FACILITY_FILE
    from osprey_facility.errors import FacilityFileError
    from osprey_facility.reading import FACILITY_HEADER, load_facility

    path = repo / BUILD_DIR_NAME / FACILITY_FILE
    built: str | None
    try:
        built = load_facility(path)["schema"]
    except FileNotFoundError:
        built = None
    except FacilityFileError as refused:
        built = refused.header
    return [{"name": path.name, "code": FACILITY_HEADER, "built": built}]


def check_document(start: Path) -> dict[str, Any]:
    """The ``--check --json`` document for the repository ``start`` lies in.

    One row per known stamp row, each followed by one per unknown key of its
    stamp file; a profile-less machine repository has no deployment row.
    ``ok`` is true only when every row is ``current`` or ``no_tree``;
    ``contracts`` never changes it.

    Raises:
        RepoNotFoundError: Discovery found no repository to check.
    """
    from osprey.upgrade.locate import locate_rows

    locations = locate_rows(start)
    rows = _rows(locations)
    ok = all(row.state in OK_STATES for row in rows)
    return {
        "ok": ok,
        "rows": [asdict(row) for row in rows],
        "contracts": _contracts(locations.repository),
    }


def _print_human(document: dict[str, Any]) -> None:
    from rich.text import Text

    from osprey.cli import output
    from osprey.cli.styles import Styles, data_table

    table = data_table(title="Format stamp")
    for heading in ("Row", "State", "Stamp", "This release", "File"):
        table.add_column(heading)
    for row in document["rows"]:
        style = Styles.SUCCESS if row["state"] in OK_STATES else Styles.ERROR
        table.add_row(
            Text(row["row"]),
            Text(row["state"], style=style),
            Text("absent" if row["stamp"] is None else str(row["stamp"])),
            Text("-" if row["current"] is None else str(row["current"])),
            Text(row["path"] or "-"),
        )
    output.table(table)
    for row in document["rows"]:
        output.report(f"{row['row']}: {row['message']}")
        for entry in row["entries"]:
            output.report(
                f"  {entry['format']:03d}-{entry['slug']} ({entry['kind']}): {entry['note']}"
            )
        if row["remedy"]:
            output.report(f"  → {row['remedy']}")
    output.section(
        "Readers' contracts",
        [
            (
                item["name"],
                f"this release writes {item['code']}; last build: {item['built'] or '-'}",
            )
            for item in document["contracts"]
        ],
    )


def _format(number: int | None) -> str:
    return "absent" if number is None else str(number)


def ci_release_line(release: ReleaseRecorded) -> str:
    """The line naming the release CI installs, per the recorded release."""
    from osprey.upgrade.stamp import DEPLOYMENT_STAMP
    from osprey.version import unreleased_pin_reason

    if release.unreleased_reason is not None:
        if release.after is None:
            return (
                f"{DEPLOYMENT_STAMP} records no OSPREY release: {unreleased_pin_reason()} "
                "CI fails until a released `osprey upgrade` records one."
            )
        return (
            f"{DEPLOYMENT_STAMP} keeps osprey-framework=={release.after}: "
            f"{unreleased_pin_reason()} CI keeps installing it until a released "
            "`osprey upgrade` records another."
        )
    line = f"CI installs osprey-framework=={release.after}"
    if release.before != release.after:
        line += f" (was {release.before or 'none recorded'})"
    return line


def _print_run(report: UpgradeReport) -> None:
    """Print what one ``osprey upgrade`` run did, left, and leaves for elsewhere."""
    from osprey.cli import output

    foreign = {item.row: item for item in report.foreign}
    for outcome in report.rows:
        moved = (
            f"format {_format(outcome.before)} → {_format(outcome.after)}"
            if outcome.before != outcome.after
            else f"format {_format(outcome.after)}"
        )
        output.report(f"{outcome.row}: {moved} ({outcome.state})")
        elsewhere = foreign.get(outcome.row)
        if elsewhere is not None:
            output.report(f"  {elsewhere.root} lies outside this repository")
            for item in elsewhere.pending:
                entry = item.entry
                output.report(f"  {entry.format:03d}-{entry.slug} ({entry.kind}): {entry.note}")
            remedy = (
                f"run `{elsewhere.command}`" if elsewhere.command else elsewhere.sentence
            ) or outcome.sentence
            if remedy:
                output.report(f"  → {remedy}")
        elif outcome.sentence:
            output.report(f"  → {outcome.sentence}")
    if report.applied:
        output.report("Applied automatically:")
        for applied in report.applied:
            output.report(f"  {applied.format:03d}-{applied.slug} ({applied.row})")
            for name in applied.files:
                output.report(f"    {name}")
    if report.left:
        output.report("Left for you:")
        for left in report.left:
            named = f"{left.format:03d}-{left.slug}" if left.slug else f"format {left.format}"
            output.report(f"  {named} ({left.row})")
            for line in left.guide_text.strip().splitlines():
                output.report(f"    {line}" if line else "")
            if left.remaining:
                output.report("    What is left:")
                for sentence in left.remaining:
                    output.report(f"      - {sentence}")
    if report.notices:
        output.report("Notices:")
        for notice in report.notices:
            output.report(f"  {notice.format:03d}-{notice.slug} ({notice.row}): {notice.note}")
    if report.not_reached:
        output.report("Not reached:")
        for skipped in report.not_reached:
            output.report(f"  {skipped.format:03d}-{skipped.slug} ({skipped.row}, {skipped.kind})")
    for outcome in report.rows:
        if (
            outcome.row == "facility"
            and outcome.before is not None
            and outcome.after is not None
            and outcome.after > outcome.before
        ):
            output.report(
                "Deployments mounting this facility tree need an OSPREY release "
                f"that reads facility format {outcome.after}."
            )
    if report.release is not None:
        output.report(ci_release_line(report.release))


@click.command()
@click.option(
    "--check",
    "check",
    is_flag=True,
    help="Report where the repository stands against this release; write nothing.",
)
@click.option(
    "--json", "as_json", is_flag=True, help="With --check, print the report as one JSON document."
)
@repo_option
def upgrade(check: bool, as_json: bool, repo: Path | None) -> None:
    """Upgrade the repository to the formats this release reads.

    Applies the automatic steps, stops at the first step to be done by hand
    with its guide and what is left, and records this release in
    .osprey/format once the deployment is current. Exits 0 only when nothing
    is left to do.

    With --check, report each row of the format stamp against the format this
    release reads, the ledger entries an older row still has to take, and the
    readers' contract of facility.json, and write nothing.
    """
    start = Path.cwd() if repo is None else repo
    if not check:
        if as_json:
            raise click.UsageError("--json needs --check")
        from osprey.upgrade.engine import run_upgrade

        report = run_upgrade(start)
        _print_run(report)
        raise SystemExit(0 if report.ok else 1)
    document = check_document(start)
    if as_json:
        click.echo(json.dumps(document, indent=2))
    else:
        _print_human(document)
    raise SystemExit(0 if document["ok"] else 1)
