#!/usr/bin/env python3
"""Check the ledger of everything versioned against the code, and write its docs table.

The ledger is ``docs/source/reference/contracts/versioned-things.yml``. A row is
one named value at one defining place; the places that repeat it are its
mirrors. A defining place or a mirror is a locator of one of three kinds:

* ``{file, constant}`` — the module-level assignment to ``constant`` in ``file``
  (Python is read with :mod:`ast`; JavaScript and MATLAB by the assignment
  line), its value a literal; a set, frozenset, tuple or list reads as a sorted
  list.
* ``{file, pattern}`` — the one match in ``file`` of a regular expression (one
  group, multiline); the group is the value's literal text.
* ``{entries, row}`` — the ledger entry directory of ``row``; its value is the
  format number the entries reach, as ``osprey_facility.ledger.format_reached``
  computes it.

``check`` holds three rules and reports every break, one per line, each naming
the row: the defining place equals the row's ``value`` (a row whose value is
``null`` states ``unchecked: <reason>``, and only its place must exist); every
mirror equals it too; and every assignment, in ``src/``, ``packages/*/src``,
``scripts/`` or ``plugins/``, to a name a ``constant`` locator reads is that
locator's place, or listed under a row's ``not_mirrors`` by its path. It also
reports the docs include ``_versioned-things.rst.inc`` when it is not what
``write`` would write. Listed modules are read as text, never imported.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = Path("docs/source/reference/contracts")
SOURCE = REPO_ROOT / CONTRACTS / "versioned-things.yml"
INCLUDE = REPO_ROOT / CONTRACTS / "_versioned-things.rst.inc"
SCAN_ROOTS = ("src", "packages/*/src", "scripts", "plugins")
SCAN_SUFFIXES = frozenset({".py", ".js", ".mjs", ".cjs", ".ts", ".m"})

FIELDS = frozenset(
    {
        "name",
        "value",
        "unchecked",
        "written_by",
        "defined",
        "readers",
        "mismatch",
        "mirrors",
        "not_mirrors",
    }
)
REQUIRED = ("name", "value", "written_by", "defined", "readers", "mismatch")
ENTRY_ROWS = ("deployment", "facility")

_SCRIPT_ASSIGN = (
    r"^[ \t]*(?:export[ \t]+)?(?:(?:const|let|var)[ \t]+)?{name}[ \t]*=(?!=)[ \t]*(.+?)[ \t]*;"
)


class LedgerError(Exception):
    """A row or locator that cannot be read; the message names what and where."""


def load_rows(source: Path | None = None) -> list[dict[str, Any]]:
    """The ledger's rows, after checking each row's shape."""
    path = SOURCE if source is None else source
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    rows = document.get("rows") if isinstance(document, dict) else None
    if not isinstance(rows, list):
        raise LedgerError(f"{_rel(path)}: expected a mapping with a `rows` list")
    seen: set[str] = set()
    for index, row in enumerate(rows):
        where = f"{_rel(path)}: row {index + 1}"
        if not isinstance(row, dict):
            raise LedgerError(f"{where}: not a mapping")
        missing = [field for field in REQUIRED if field not in row]
        unknown = sorted(set(row) - FIELDS)
        if missing or unknown:
            raise LedgerError(f"{where}: missing {missing}, unknown {unknown}")
        name = row["name"]
        if name in seen:
            raise LedgerError(f"{where}: name {name!r} appears twice")
        seen.add(name)
        if (row["value"] is None) != ("unchecked" in row):
            raise LedgerError(
                f"row {name}: value null goes with `unchecked: <reason>`, and only then"
            )
        for locator in [row["defined"], *row.get("mirrors", [])]:
            _locator_kind(locator, name)
        if not isinstance(row.get("not_mirrors", {}), dict):
            raise LedgerError(f"row {name}: not_mirrors maps a path to its reason")
    return rows


def _locator_kind(locator: Any, name: str) -> str:
    if isinstance(locator, dict):
        keys = frozenset(locator)
        if keys == {"file", "constant"}:
            return "constant"
        if keys == {"file", "pattern"}:
            return "pattern"
        if keys == {"entries", "row"} and locator["row"] in ENTRY_ROWS:
            return "entries"
    raise LedgerError(
        f"row {name}: locator {locator!r} is not {{file, constant}}, {{file, pattern}}"
        f" or {{entries, row: {'|'.join(ENTRY_ROWS)}}}"
    )


def _rel(path: Path) -> str:
    return str(path).removeprefix(f"{REPO_ROOT}/")


def _normalize(value: Any) -> Any:
    if isinstance(value, (set, frozenset, tuple, list)):
        return sorted(value)
    return value


def _literal(node: ast.expr) -> Any:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"frozenset", "set", "tuple"}
        and len(node.args) == 1
        and not node.keywords
    ):
        node = node.args[0]
    return _normalize(ast.literal_eval(node))


def _python_constant(text: str, constant: str, *, evaluate: bool = True) -> Any:
    found = []
    for statement in ast.parse(text).body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets = [statement.target]
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == constant for target in targets):
            found.append(statement.value)
    if len(found) != 1:
        raise LedgerError(f"{len(found)} module-level assignments to {constant}")
    return _literal(found[0]) if evaluate else None


def _script_constant(text: str, constant: str, *, evaluate: bool = True) -> Any:
    found = re.findall(_SCRIPT_ASSIGN.format(name=re.escape(constant)), text, re.MULTILINE)
    if len(found) != 1:
        raise LedgerError(f"{len(found)} assignments to {constant}")
    return _normalize(ast.literal_eval(found[0])) if evaluate else None


def _pattern(text: str, pattern: str, *, evaluate: bool = True) -> Any:
    compiled = re.compile(pattern, re.MULTILINE)
    if compiled.groups != 1:
        raise LedgerError(f"pattern {pattern!r} has {compiled.groups} groups, not one")
    found = compiled.findall(text)
    if len(found) != 1:
        raise LedgerError(f"pattern {pattern!r} matches {len(found)} times, not once")
    return _normalize(ast.literal_eval(found[0])) if evaluate else None


def read_locator(locator: dict[str, str], *, evaluate: bool = True) -> Any:
    """The value at ``locator``; :class:`LedgerError` names the place it cannot be read.

    With ``evaluate`` off the place must exist and its value is not read (``None``).
    """
    if "entries" in locator:
        from osprey_facility.ledger import format_reached

        return format_reached(REPO_ROOT / locator["entries"]) if evaluate else None
    path = REPO_ROOT / locator["file"]
    try:
        text = path.read_text(encoding="utf-8")
        if "pattern" in locator:
            return _pattern(text, locator["pattern"], evaluate=evaluate)
        if path.suffix == ".py":
            return _python_constant(text, locator["constant"], evaluate=evaluate)
        return _script_constant(text, locator["constant"], evaluate=evaluate)
    except (OSError, SyntaxError, ValueError, LedgerError) as error:
        raise LedgerError(f"{locator['file']}: {error}") from error


def _place(locator: dict[str, str]) -> str:
    if "entries" in locator:
        return f"{locator['entries']}/ (the {locator['row']} ledger)"
    return f"{locator['file']} {locator.get('constant') or locator['pattern']}"


def _values(rows: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    for row in rows:
        name, expected = row["name"], _normalize(row["value"])
        checked = "unchecked" not in row
        try:
            actual = read_locator(row["defined"], evaluate=checked)
        except LedgerError as error:
            errors.append(f"row {name}: defining place unreadable: {error}")
        else:
            if checked and actual != expected:
                errors.append(
                    f"row {name}: {_place(row['defined'])} is {actual!r}, the ledger says {expected!r}"
                )
        for mirror in row.get("mirrors", []):
            try:
                copied = read_locator(mirror, evaluate=checked)
            except LedgerError as error:
                errors.append(f"row {name}: mirror unreadable: {error}")
                continue
            if checked and copied != expected:
                errors.append(
                    f"row {name}: mirror {_place(mirror)} is {copied!r}, the ledger says {expected!r}"
                )
    return errors


def _scan_files() -> Iterator[Path]:
    for root in SCAN_ROOTS:
        for top in sorted(REPO_ROOT.glob(root)):
            for path in sorted(top.rglob("*")):
                if (
                    path.suffix in SCAN_SUFFIXES
                    and path.is_file()
                    and "node_modules" not in path.parts
                ):
                    yield path


def assignments(names: set[str]) -> dict[str, set[str]]:
    """Each name in ``names`` to the repository paths that assign it, anywhere in the scan roots."""
    found: dict[str, set[str]] = {name: set() for name in names}
    if not names:
        return found
    alternation = "|".join(sorted(map(re.escape, names)))
    assign = re.compile(
        rf"^[ \t]*(?:export[ \t]+)?(?:(?:const|let|var)[ \t]+)?({alternation})[ \t]*(?::[^=\n]*)?=(?!=)",
        re.MULTILINE,
    )
    for path in _scan_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for match in assign.finditer(text):
            found[match.group(1)].add(_rel(path))
    return found


def _constants(row: dict[str, Any]) -> set[str]:
    return {
        locator["constant"]
        for locator in [row["defined"], *row.get("mirrors", [])]
        if "constant" in locator
    }


def _completeness(rows: list[dict[str, Any]]) -> list[str]:
    owners: dict[str, list[str]] = {}
    placed: set[tuple[str, str]] = set()
    excused: dict[tuple[str, str], str] = {}
    for row in rows:
        for locator in [row["defined"], *row.get("mirrors", [])]:
            if "constant" in locator:
                names = owners.setdefault(locator["constant"], [])
                if row["name"] not in names:
                    names.append(row["name"])
                placed.add((locator["constant"], locator["file"]))
    for row in rows:
        for path in row.get("not_mirrors", {}):
            for name in _constants(row):
                excused[(name, path)] = row["name"]
    errors: list[str] = []
    found = assignments(set(owners))
    errors.extend(
        f"row {', '.join(owners[name])}: {path} assigns {name}, which is neither"
        " a listed mirror, a row's defining place, nor under not_mirrors"
        for name, paths in sorted(found.items())
        for path in sorted(paths)
        if (name, path) not in placed and (name, path) not in excused
    )
    errors.extend(
        f"row {row['name']}: not_mirrors lists {path}, which assigns none of {sorted(_constants(row))}"
        for row in rows
        for path in row.get("not_mirrors", {})
        if not any(path in found.get(name, ()) for name in _constants(row))
    )
    return errors


def _cell(text: Any) -> str:
    """``text`` as one inline literal, whitespace collapsed."""
    flat = " ".join(str(text).split())
    if not flat or "``" in flat or flat.startswith("`") or flat.endswith(("`", "\\")):
        raise LedgerError(f"cannot write {text!r} as an inline literal")
    return f"``{flat}``"


def _value_text(row: dict[str, Any]) -> str:
    value = row["value"]
    if value is None:
        return f"unchecked: {row['unchecked']}"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def render(rows: list[dict[str, Any]]) -> str:
    """The docs include: one list-table, a row per ledger row, every cell an inline literal."""
    lines = [
        ".. Generated by scripts/check_versioned_things.py from versioned-things.yml;",
        "   do not edit. tests/scripts/test_check_versioned_things.py fails when it is stale.",
        "",
        ".. list-table::",
        "   :header-rows: 1",
        "",
    ]
    header = ("Name", "Value", "Written by", "Defined at", "Read by", "On mismatch", "Mirrors")
    table = [header]
    for row in rows:
        mirrors = "; ".join(_place(mirror) for mirror in row.get("mirrors", [])) or "none"
        table.append(
            (
                row["name"],
                _value_text(row),
                row["written_by"],
                _place(row["defined"]),
                row["readers"],
                row["mismatch"],
                mirrors,
            )
        )
    for cells in table:
        first, *rest = cells
        lines.append(f"   * - {_cell(first)}")
        lines.extend(f"     - {_cell(cell)}" for cell in rest)
    return "\n".join(lines) + "\n"


def check() -> list[str]:
    """Every drift, unlisted same-named assignment and stale include, one message each."""
    try:
        rows = load_rows()
    except (OSError, yaml.YAMLError, LedgerError) as error:
        return [str(error)]
    errors = _values(rows) + _completeness(rows)
    try:
        text = render(rows)
    except LedgerError as error:
        return [*errors, str(error)]
    if not INCLUDE.is_file() or INCLUDE.read_text(encoding="utf-8") != text:
        errors.append(f"{_rel(INCLUDE)} is stale: run scripts/check_versioned_things.py write")
    return errors


def write() -> None:
    """Write the docs include from the ledger."""
    INCLUDE.write_text(render(load_rows()), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Parse *argv*, run the subcommand, and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="check_versioned_things.py",
        description="Check the ledger of everything versioned, or write its docs table.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("check", help="report every drift, unlisted copy and stale include")
    subcommands.add_parser("write", help="write the docs include from the ledger")
    args = parser.parse_args(argv)
    if args.command == "write":
        write()
        return 0
    errors = check()
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
