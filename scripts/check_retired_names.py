#!/usr/bin/env python3
"""Check that shipped code names no spelling the ledger entries retired.

A deployment or facility repository in an older format is brought forward by
``osprey upgrade``, so the ledger entries are the one place that knows an old
spelling. The names come from the entries themselves: a dotted key path, or the
relative path of a file or of a nested directory, that an example's ``before/``
tree holds and its ``after/`` tree does not. A guided entry has no ``after/``
tree and adds no name.

Two things are reported in the Python under ``src/`` and ``packages/*/src/``,
the entry folders left out:

* a retired name in a string literal: a row of a table, a constant, or the text
  of a message. A literal passed whole to a layout lookup is a declaration's
  key, not a path. Docstrings are left to the tests that sweep prose.
* a message naming ``init --revalidate``, which refreshes presets and is never
  the remedy for an older format.

:data:`ALLOWED_NAMES` and :data:`ALLOWED_REVALIDATE` hold the code that may do
so, one symbol and one reason per row. A row that excuses nothing is reported
too, so the exit code is 0 only when the lists say exactly what the code does.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.format_stamp import FACILITY_ENTRIES

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The trees whose Python ships.
SOURCE_ROOTS = ("src", "packages/*/src")

#: The catalog of the ``config:`` keys that are read today.
KEY_MANIFEST = REPO_ROOT / "src/osprey/profiles/config_key_manifest.yml"

#: The callables whose argument is a layout declaration's key. The key keeps its
#: name when the path it stands for moves.
LAYOUT_LOOKUPS = frozenset({"entry", "child", "display_path", "child_display_path", "child_path"})

#: Example files that are not source: build output, and the packages laid beside it.
_GENERATED_ROOT = "build"
_PACKAGE_SUFFIX = ".whl"

REVALIDATE = "init --revalidate"
_REVALIDATE_PATTERN = re.compile(r"\binit\s+--revalidate\b")

_INPUT_SURFACE = "input surface: a `--set` pair is typed, not stored, so no entry can rewrite it"
_PROTECTED = (
    "protected paths: executed code and the agent stay out of the names an older repo holds"
)
_HOST_STATE = "host state: the installed unit, the crontab or a foreign tree still names it"
_DECLARATION = "current: a declaration's key, or the path the build renders to"
_PRESETS = "current: the revalidate applies what the presets changed"


@dataclass(frozen=True)
class Allowed:
    """Why one symbol may spell the retired *names*."""

    reason: str
    names: frozenset[str]


#: (file, module-level symbol) -> the retired names it may spell, and why.
ALLOWED_NAMES: dict[tuple[str, str], Allowed] = {
    ("src/osprey/cli/build_profile_resolve.py", "_RETIRED_SET_KEYS"): Allowed(
        _INPUT_SURFACE,
        frozenset(
            {
                "config.claude_code.servers.pv-directory",
                "config.modules.web_terminals.personas",  # retired-spelling
                "config.pv_directory",
                "config.pv_directory.display.ioc_health_suffixes",
                "config.services.live_standin",
                "config.web.scaffold_gallery",
                "virtual_accelerator.live_standin",
            }
        ),
    ),
    ("src/osprey/cli/build_profile_merge.py", "EXCLUDE_RULES_REFUSAL"): Allowed(
        "current: `rules` is a convention directory, so the entry would read as an exclusion",
        frozenset({"exclude.rules"}),
    ),
    ("src/osprey/repo_layout.py", "PROTECTED_FORMER_NAMES"): Allowed(
        _PROTECTED, frozenset({"osprey.service", "ci-extra.yml"})
    ),
    ("src/osprey/repo_layout.py", "FORMER_FACILITY_DIR"): Allowed(
        _HOST_STATE, frozenset({"data/facility"})
    ),
    ("src/osprey/repo_layout.py", "FORMER_BOOT_UNIT"): Allowed(
        _HOST_STATE, frozenset({"osprey.service"})
    ),
    ("src/osprey/repo_layout.py", "ROOT_ENTRIES"): Allowed(
        _DECLARATION, frozenset({"data/facility", "osprey.service", "ci-extra.yml"})
    ),
    ("src/osprey/repo_layout.py", "ROOT_CHILDREN"): Allowed(
        _DECLARATION, frozenset({"data/canopy/library", "data/landing"})
    ),
    ("src/osprey/cli/init_cmd.py", "WRITE_ONCE_FILES"): Allowed(
        _DECLARATION, frozenset({"ci-extra.yml"})
    ),
    ("src/osprey/cli/scaffold_cmd.py", "resolve_claim_target"): Allowed(
        "current: an artifact name as it is typed, which happens to be an example's",
        frozenset({"skills/orbit-check"}),
    ),
    ("packages/osprey-facility/src/osprey_facility/source_tree.py", "_FACILITY_SLOTS"): Allowed(
        "current: the file's flat name inside an imported layer", frozenset({"models.yaml"})
    ),
    (
        "packages/osprey-facility/src/osprey_facility/schema/_generated/core.py",
        "Provenance",
    ): Allowed("current: a field's description, by the file's own name", frozenset({"fixes.yaml"})),
}

#: (file, module-level symbol) -> why it may name ``init --revalidate``.
ALLOWED_REVALIDATE: dict[tuple[str, str], str] = {
    ("src/osprey/cli/app_cmd.py", "add"): "current: the revalidate records the preset",
    ("src/osprey/cli/build_profile_emit.py", "_PROVENANCE_COMMENT"): _PRESETS,
    ("src/osprey/cli/build_profile_updates.py", "_BASE_README"): _PRESETS,
    ("src/osprey/cli/build_profile_updates.py", "PresetRecordError"): _PRESETS,
    ("src/osprey/cli/build_profile_updates.py", "app_provenance_text"): _PRESETS,
    ("src/osprey/cli/build_profile_updates.py", "preset_update_status"): _PRESETS,
    ("src/osprey/cli/init_revalidate.py", "NO_PRESET_STEP"): _PRESETS,
}


@dataclass(frozen=True)
class Hit:
    """One string literal that spells *name*, inside the module-level *symbol*."""

    file: str
    line: int
    symbol: str
    name: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: `{self.name}` in `{self.symbol}`"


# --- the names the examples retire -----------------------------------------------


def _key_paths(node: Any, prefix: tuple[str, ...] = ()) -> Iterator[tuple[str, bool]]:
    """Every key path under *node*, dotted, and whether it is a block with keys of its own.

    A key written dotted counts as the nested keys it stands for, and the rows
    of a list share the list's path.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            path = (*prefix, *str(key).split("."))
            for end in range(len(prefix) + 1, len(path)):
                yield ".".join(path[:end]), True
            below = list(_key_paths(value, path))
            yield ".".join(path), bool(below)
            yield from below
    elif isinstance(node, list):
        for item in node:
            yield from _key_paths(item, prefix)


def _tree(root: Path) -> tuple[dict[str, bool], set[str]]:
    """The key paths of one example tree's sources, and their file and nested directory paths."""
    keys: dict[str, bool] = {}
    files: set[str] = set()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or relative.parts[0] == _GENERATED_ROOT:
            continue
        if path.suffix == _PACKAGE_SUFFIX:
            continue
        files.add(relative.as_posix())
        files.update(up.as_posix() for up in relative.parents if len(up.parts) > 1)
        if path.suffix not in (".yml", ".yaml"):
            continue
        try:
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (yaml.YAMLError, UnicodeDecodeError):
            continue  # some examples hold a file that does not parse, on purpose
        for key, block in _key_paths(document):
            keys[key] = keys.get(key, False) or block
    return keys, files


def _live_blocks() -> set[str]:
    """Every ``config:`` key read today, and every block above one."""
    manifest = yaml.safe_load(KEY_MANIFEST.read_text(encoding="utf-8"))
    live: set[str] = set()
    for key in manifest["keys"]:
        parts = key.split(".")
        live.update(".".join(parts[:end]) for end in range(1, len(parts) + 1))
    return live


def retired_names() -> tuple[set[str], set[str]]:
    """The dotted key paths and the file paths the entries' examples retire.

    Each example is compared on its own: one that leaves a place for a person
    holds the old spelling on both sides. A block emptied of its retired keys is
    gone from ``after/`` too, and is retired only when nothing reads it. A key
    under ``config:`` is also named without that word, as messages and code
    write it. A key of one word is no path, and names nothing on its own.
    """
    live = _live_blocks()
    keys: set[str] = set()
    files: set[str] = set()
    for ledger in (DEPLOYMENT_ENTRIES, FACILITY_ENTRIES):
        for after in sorted(ledger.glob("*/example/**/after")):
            keys_before, files_before = _tree(after.with_name("before"))
            keys_after, files_after = _tree(after)
            files |= files_before - files_after
            for key in keys_before.keys() - keys_after.keys():
                bare = key.removeprefix("config.")
                if keys_before[key] and bare in live:
                    continue
                keys.update(name for name in (key, bare) if "." in name)
    return keys, files


# --- the literals of the shipped code --------------------------------------------


class _Literals(ast.NodeVisitor):
    """The string literals of one module, each with its line and module-level symbol."""

    def __init__(self) -> None:
        self.found: list[tuple[int, str, str]] = []
        self._symbol = "<module>"

    def visit_Module(self, node: ast.Module) -> None:
        for statement in node.body:
            self._symbol = _symbol(statement)
            self.visit(statement)

    def visit_Expr(self, node: ast.Expr) -> None:
        # A string standing alone documents what is around it.
        if not isinstance(node.value, ast.Constant):
            self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        name = getattr(node.func, "attr", getattr(node.func, "id", None))
        self.visit(node.func)
        for argument in (*node.args, *(keyword.value for keyword in node.keywords)):
            if not (name in LAYOUT_LOOKUPS and isinstance(argument, ast.Constant)):
                self.visit(argument)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        text = ""
        for part in node.values:
            if isinstance(part, ast.Constant):
                text += str(part.value)
            else:
                text += "{}"
                self.visit(part)
        self.found.append((node.lineno, self._symbol, text))

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self.found.append((node.lineno, self._symbol, node.value))


def _symbol(statement: ast.stmt) -> str:
    """The name a module-level *statement* defines."""
    if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return statement.name
    if isinstance(statement, ast.Assign):
        return ast.unparse(statement.targets[0])
    if isinstance(statement, ast.AnnAssign | ast.AugAssign):
        return ast.unparse(statement.target)
    return "<module>"


def _pattern(names: Iterable[str], after: str) -> re.Pattern[str]:
    """Any of *names* as a whole path; the longest that fits is the one matched.

    A path may follow the ``{}/`` of an f-string: what stands before it is the
    folder it is relative to.
    """
    alternatives = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    return re.compile(rf"(?<![\w.-])(?:(?<=}}/)|(?<!/))(?:{alternatives or '(?!)'}){after}")


def sources(root: Path) -> list[Path]:
    """Every shipped Python file under *root*, the entry folders left out."""
    ledgers = (DEPLOYMENT_ENTRIES, FACILITY_ENTRIES)
    return [
        path
        for pattern in SOURCE_ROOTS
        for tree in sorted(root.glob(pattern))
        for path in sorted(tree.rglob("*.py"))
        if not any(path.is_relative_to(ledger) for ledger in ledgers)
    ]


def scan(root: Path) -> tuple[list[Hit], list[Hit]]:
    """The literals under *root* that spell a retired name, and those naming the revalidate."""
    keys, files = retired_names()
    # What lies below a retired key is retired with it.
    key_pattern = _pattern(keys, r"(?![\w/-])")
    file_pattern = _pattern(files, r"(?![\w/-])(?!\.\w)")
    names: list[Hit] = []
    revalidate: list[Hit] = []
    for path in sources(root):
        literals = _Literals()
        literals.visit(ast.parse(path.read_text(encoding="utf-8")))
        file = path.relative_to(root).as_posix()
        for line, symbol, text in literals.found:
            for pattern in (key_pattern, file_pattern):
                names += [Hit(file, line, symbol, m.group()) for m in pattern.finditer(text)]
            if _REVALIDATE_PATTERN.search(text):
                revalidate.append(Hit(file, line, symbol, REVALIDATE))
    return names, revalidate


def check() -> list[str]:
    """Every retired spelling no row allows, and every row that allows nothing."""
    names, revalidate = scan(REPO_ROOT)
    errors: list[str] = []
    used: set[tuple[tuple[str, str], str]] = set()
    for hit in names:
        row = ALLOWED_NAMES.get((hit.file, hit.symbol))
        if row is not None and hit.name in row.names:
            used.add(((hit.file, hit.symbol), hit.name))
            continue
        errors.append(f"{hit}: only a ledger entry names an older format's spelling")
    errors += [
        f"{file}: `{symbol}` does not spell `{name}`; drop it from the list"
        for (file, symbol), row in ALLOWED_NAMES.items()
        for name in row.names
        if ((file, symbol), name) not in used
    ]
    errors += [
        f"{hit}: it refreshes presets; an older format needs `osprey upgrade`"
        for hit in revalidate
        if (hit.file, hit.symbol) not in ALLOWED_REVALIDATE
    ]
    named = {(hit.file, hit.symbol) for hit in revalidate}
    errors += [
        f"{file}: `{symbol}` does not name `{REVALIDATE}`; drop its row"
        for file, symbol in ALLOWED_REVALIDATE.keys() - named
    ]
    return sorted(errors)


def main(argv: list[str] | None = None) -> int:
    """Parse *argv*, run the subcommand, and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="check_retired_names.py",
        description="Check that only the ledger entries name a retired key, path or remedy.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("check", help="report every retired spelling outside the entries")
    parser.parse_args(argv)
    errors = check()
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
