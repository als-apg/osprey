"""``osprey upgrade --check``: where a deployment stands against the installed release.

Reads the two rows of the format stamp -- the deployment row in the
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
from osprey.upgrade.stamp import RowState

if TYPE_CHECKING:
    from osprey_facility.format_stamp import StampRead
    from osprey_facility.ledger import LedgerEntry

__all__ = ["upgrade"]

#: The refusal of a bare ``osprey upgrade``: this release only checks.
CHECK_ONLY = "this build can only check: run `osprey upgrade --check`"

#: The package whose code is behind when a row is newer than it, per stamp file.
_PACKAGE_OF_ROW = {"deployment": "osprey-framework", "facility": "osprey-facility"}

#: The states that leave a repository needing nothing.
_OK_STATES = frozenset({RowState.CURRENT, RowState.NO_TREE})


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


def _shown(path: Path, repo: Path) -> str:
    """``path`` repo-relative in POSIX form inside the repository, absolute outside it."""
    return path.relative_to(repo).as_posix() if path.is_relative_to(repo) else str(path)


def _entry_document(entry: LedgerEntry) -> dict[str, Any]:
    return {"format": entry.format, "kind": entry.kind, "slug": entry.slug, "note": entry.note}


def _stamp_row(
    row: str,
    read: StampRead,
    current: int,
    ledger: tuple[list[LedgerEntry], list[str]],
    shown: str,
    *,
    where: str = "",
) -> _Row:
    """The row for one stamp file read at ``shown``, placed against ``current``.

    ``where`` is a clause appended to the message of a row that is older
    because its tree still lies where an earlier release kept it; such a row
    is older whatever its stamp says.
    """
    from osprey.upgrade.stamp import evaluate
    from osprey_facility.ledger import entries_between

    package = _PACKAGE_OF_ROW[row]
    entries, errors = ledger
    base = _Row(row, "", read.number, current, shown, read.present, "", None)
    if errors:
        base.state = RowState.UNREADABLE
        base.message = f"the {package} installed ships ledger entries that do not load"
        base.remedy = f"reinstall {package}: " + "; ".join(errors)
        return base
    state = evaluate(read, current)
    if state is RowState.UNREADABLE:
        base.state = state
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
    if where:
        state = RowState.OLDER
    base.state = state
    if state is RowState.CURRENT:
        base.message = f"{said}, the format this release reads"
    elif state is RowState.OLDER:
        base.message = f"{said}; this release reads format {current}{where}"
        base.remedy = "run `osprey upgrade`"
        base.entries = [_entry_document(e) for e in entries_between(entries, number, current)]
    else:
        base.message = f"{said}, newer than format {current}, which this release reads"
        base.remedy = f"install a newer {package}"
    return base


def _unknown_rows(read: StampRead, shown: str, owner: str) -> list[_Row]:
    """One ``unknown_row`` row per key of a stamp file that names no row this release knows."""
    return [
        _Row(
            str(name),
            RowState.UNKNOWN_ROW,
            value,
            None,
            shown,
            True,
            f"the stamp at {shown} holds a `{name}` row this release does not know",
            f"install a newer {_PACKAGE_OF_ROW[owner]}",
        )
        for name, value in read.unknown_rows.items()
    ]


def _deployment_rows(repo: Path) -> list[_Row]:
    from osprey.upgrade.stamp import (
        DEPLOYMENT_ENTRIES,
        DEPLOYMENT_STAMP,
        current_deployment_format,
        read_deployment_stamp,
    )
    from osprey_facility.ledger import load_ledger

    read = read_deployment_stamp(repo)
    current = current_deployment_format(DEPLOYMENT_ENTRIES)
    ledger = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    row = _stamp_row("deployment", read, current, ledger, DEPLOYMENT_STAMP)
    return [row, *_unknown_rows(read, DEPLOYMENT_STAMP, "deployment")]


def _facility_rows(repo: Path) -> list[_Row]:
    from osprey import repo_layout
    from osprey.cli.machine_missing import machine_missing_remedy
    from osprey.repo_retired import ProfileRootsUnread, profile_facility_roots
    from osprey_facility.format_stamp import (
        FACILITY_ENTRIES,
        FORMAT_STAMP_NAME,
        current_facility_format,
        read_facility_stamp,
    )
    from osprey_facility.ledger import load_ledger
    from osprey_facility.roots import holds_machine_facts

    current = current_facility_format(FACILITY_ENTRIES)
    roots = profile_facility_roots(repo)
    if isinstance(roots, ProfileRootsUnread):
        profile = repo_layout.entry("profile.yml").path
        return [
            _Row(
                "facility",
                RowState.UNREADABLE,
                None,
                current,
                profile,
                False,
                f"where the facility tree lies cannot be read from {profile}",
                roots.sentence,
            )
        ]
    ledger = load_ledger(FACILITY_ENTRIES, "facility")

    def read_at(root: Path, *, where: str = "") -> list[_Row]:
        read = read_facility_stamp(root)
        shown = _shown(root / FORMAT_STAMP_NAME, repo)
        row = _stamp_row("facility", read, current, ledger, shown, where=where)
        return [row, *_unknown_rows(read, shown, "facility")]

    if roots.mounted:
        machine = roots.machine
        if not (machine / "identity.yaml").is_file():
            named = os.path.relpath(machine, repo)
            shown = _shown(machine / FORMAT_STAMP_NAME, repo)
            return [
                _Row(
                    "facility",
                    RowState.TREE_MISSING,
                    None,
                    current,
                    shown,
                    (machine / FORMAT_STAMP_NAME).is_file(),
                    f"`machine:` names {named}, which holds no identity.yaml, "
                    "so there is no facility tree to read",
                    machine_missing_remedy(named, machine),
                )
            ]
        return read_at(machine)
    if holds_machine_facts(roots.content):
        return read_at(roots.content)
    facility = repo_layout.entry("facility")
    for former in facility.moved_from:
        earlier = repo.joinpath(*former.split("/"))
        if holds_machine_facts(earlier):
            return read_at(
                earlier,
                where=(
                    f", and the facility tree is still at {former}/, where an earlier "
                    f"release kept it, not at {facility.path}/"
                ),
            )
    return [
        _Row(
            "facility",
            RowState.NO_TREE,
            None,
            current,
            None,
            False,
            f"{facility.path}/ holds no machine facts and profile.yml states no `machine:`, "
            "so the deployment has no facility tree to number",
            None,
        )
    ]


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


def check_document(repo: Path) -> dict[str, Any]:
    """The ``--check --json`` document for the repository at ``repo``.

    One row per known stamp row, then one per unknown key of either stamp
    file. ``ok`` is true only when every row is ``current`` or ``no_tree``;
    ``contracts`` never changes it.
    """
    rows = [*_deployment_rows(repo), *_facility_rows(repo)]
    ok = all(row.state in _OK_STATES for row in rows)
    return {
        "ok": ok,
        "rows": [asdict(row) for row in rows],
        "contracts": _contracts(repo),
    }


def _print_human(document: dict[str, Any]) -> None:
    from rich.text import Text

    from osprey.cli import output
    from osprey.cli.styles import Styles, data_table

    table = data_table(title="Format stamp")
    for heading in ("Row", "State", "Stamp", "This release", "File"):
        table.add_column(heading)
    for row in document["rows"]:
        style = Styles.SUCCESS if row["state"] in _OK_STATES else Styles.ERROR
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


@click.command()
@click.option(
    "--check",
    "check",
    is_flag=True,
    help="Report where the repository stands against this release; write nothing.",
)
@click.option("--json", "as_json", is_flag=True, help="Print the report as one JSON document.")
@repo_option
def upgrade(check: bool, as_json: bool, repo: Path | None) -> None:
    """Check whether the deployment needs an upgrade.

    With --check, report each row of the format stamp against the format this
    release reads, the ledger entries an older row still has to take, and the
    readers' contract of facility.json. Exits 0 only when nothing is to be
    done. Writes nothing.
    """
    from osprey.cli import output
    from osprey.cli.repo_resolver import find_repo_root

    if not check:
        output.fail(CHECK_ONLY)
        raise SystemExit(1)
    repo_root = find_repo_root(repo)
    document = check_document(repo_root)
    if as_json:
        click.echo(json.dumps(document, indent=2))
    else:
        _print_human(document)
    raise SystemExit(0 if document["ok"] else 1)
