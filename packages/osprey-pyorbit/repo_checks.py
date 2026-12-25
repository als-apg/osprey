"""The engine package's checks: its public names, and its lane.

``scripts/check.py`` collects this module after the framework's. The package
declares its public modules in the README's ``Public API`` table, each with the
consumer it serves; every other module is private. The rule that keeps that API
narrow is declared here, beside the package: a name a public module lists in
``__all__`` has a user outside that module, or is a declared extension point (a
name a fork, a tool or the facility build uses from outside this tree). The CI
lane that installs the package without the framework is declared here too.

Standard library only, for the reason ``scripts/check.py`` gives.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from pathlib import Path

import check_kit as kit
from check_kit import BOTH, CLEAN, FAILED_EXIT, ROOT, Check, Lane

#: This module, as the lines about its own sets name it.
OWN_FILE = "packages/osprey-pyorbit/repo_checks.py"

#: The package's import root.
PACKAGE = "osprey_pyorbit"

#: The package's source root, relative to the repository root.
PACKAGE_SRC = "packages/osprey-pyorbit/src"

#: The file whose ``Public API`` table declares the public modules.
README = "packages/osprey-pyorbit/README.md"

#: The trees whose ``*.py`` files count as users of a listed name. Tests,
#: scripts and docs do not ship, so they are not users.
USER_ROOTS = ("src", "packages/*/src")

#: A row of the README's public-module table: ``| `osprey_pyorbit.x` | consumer |``.
_ROW = re.compile(r"^\|\s*`(osprey_pyorbit(?:\.\w+)*)`\s*\|\s*(.+?)\s*\|\s*$")

#: Names that are public with no user in the tree, each with the reason.
EXTENSION_POINTS: Mapping[str, str] = {
    "osprey_pyorbit.__version__": "a deployment or tool reads the installed build",
    "osprey_pyorbit.engine.Beam": "the type of a Prepared's beam",
    "osprey_pyorbit.engine.REFUSAL_ERRORS": "the engine contract reads it by name",
    "osprey_pyorbit.engine.SOLVE_ERRORS": "the engine contract reads it by name",
    "osprey_pyorbit.engine.ResponseMatrix": "the type response_matrix returns",
    "osprey_pyorbit.engine.Twiss": "the type of a Beam's twiss parameters",
    "osprey_pyorbit.engine.build": "the engine contract calls it by name",
    "osprey_pyorbit.engine.deck_length": "the engine contract calls it by name",
    "osprey_pyorbit.engine.describe": "the engine contract calls it by name",
    "osprey_pyorbit.engine.element_index": "the engine contract calls it by name",
    "osprey_pyorbit.engine.error_text": "the engine contract calls it by name",
    "osprey_pyorbit.engine.locate": "the engine contract calls it by name",
    "osprey_pyorbit.engine.response_matrix": "the engine contract calls it by name",
    "osprey_pyorbit.engine.served_settings": "the engine contract calls it by name",
    "osprey_pyorbit.model.PyOrbitModel": "the type build_model returns",
    "osprey_pyorbit.tracking.BpmReading": "the type of a Tracker's bpms readings",
}


def public_modules(root: Path) -> dict[str, str]:
    """Each public module the README's table at *root* declares, with its consumer."""
    text = (root / README).read_text(encoding="utf-8")
    return {match[1]: match[2] for line in text.splitlines() if (match := _ROW.match(line.strip()))}


def _module_name(relative: Path) -> str:
    """The dotted module a file under the package source root defines."""
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _module_file(source_root: Path, module: str) -> Path | None:
    """The file that defines *module* under *source_root*, or ``None``."""
    base = source_root.joinpath(*module.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


def _listed(tree: ast.Module) -> list[tuple[str, int]] | None:
    """The names a module's literal top-level ``__all__`` lists, with their lines."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            if not isinstance(node.value, (ast.List, ast.Tuple)):
                return None
            return [
                (item.value, item.lineno)
                for item in node.value.elts
                if isinstance(item, ast.Constant) and isinstance(item.value, str)
            ]
    return None


def _uses(tree: ast.Module, package: str | None) -> set[tuple[str, str]]:
    """``(module, name)`` for every name of the engine package *tree* uses.

    *package* is the dotted package the file belongs to when it is under the
    package source root, which is what a relative import resolves against.
    """
    uses: set[tuple[str, str]] = set()
    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                if package is None:
                    continue
                parts = package.split(".")
                parts = parts[: len(parts) - (node.level - 1)]
                module = ".".join([*parts, *([node.module] if node.module else [])])
            else:
                module = node.module or ""
            if module.split(".")[0] != PACKAGE:
                continue
            for alias in node.names:
                uses.add((module, alias.name))
                bound[alias.asname or alias.name] = f"{module}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] != PACKAGE:
                    continue
                if alias.asname:
                    bound[alias.asname] = alias.name
                else:
                    bound[PACKAGE] = PACKAGE
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        chain: list[str] = []
        value: ast.expr = node
        while isinstance(value, ast.Attribute):
            chain.append(value.attr)
            value = value.value
        if not (isinstance(value, ast.Name) and value.id in bound):
            continue
        module = bound[value.id]
        for attr in reversed(chain):
            uses.add((module, attr))
            module = f"{module}.{attr}"
    return uses


def stray_exports(root: Path, extension_points: Mapping[str, str] | None = None) -> list[str]:
    """One line per listed name in the tree at *root* that nothing outside its module uses.

    A declared public module with no file or no literal ``__all__`` is a line,
    and so is a stale entry of *extension_points* (no ``__all__`` lists it).
    """
    declared = EXTENSION_POINTS if extension_points is None else extension_points
    source_root = root / PACKAGE_SRC
    lines: list[str] = []
    exports: dict[str, tuple[Path, list[tuple[str, int]]]] = {}
    for module in sorted(public_modules(root)):
        path = _module_file(source_root, module)
        if path is None:
            lines.append(f"{README}: {module} is a public module and no file defines it")
            continue
        names = _listed(ast.parse(path.read_text(encoding="utf-8")))
        if names is None:
            lines.append(
                f"{path.relative_to(root).as_posix()}: {module} is a public module and has "
                "no literal __all__; list its public names"
            )
            continue
        exports[module] = (path, names)
    users: dict[tuple[str, str], set[Path]] = {}
    for pattern in USER_ROOTS:
        for tree_root in sorted(root.glob(pattern)):
            for path in sorted(tree_root.rglob("*.py")):
                source = path.read_text(encoding="utf-8")
                inside = path.is_relative_to(source_root)
                if not inside and PACKAGE not in source:
                    continue
                package = None
                if inside:
                    module = _module_name(path.relative_to(source_root))
                    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
                for use in _uses(ast.parse(source), package):
                    users.setdefault(use, set()).add(path)
    listed: set[str] = set()
    for module, (path, names) in sorted(exports.items()):
        where = path.relative_to(root).as_posix()
        for name, line in names:
            dotted = f"{module}.{name}"
            listed.add(dotted)
            if dotted in declared:
                continue
            if not users.get((module, name), set()) - {path}:
                lines.append(
                    f"{where}:{line}: {dotted} is listed in __all__ and nothing outside its "
                    "module uses it; make it private or declare it in EXTENSION_POINTS"
                )
    lines.extend(
        f"{OWN_FILE}: {dotted} is in EXTENSION_POINTS and no __all__ lists it; "
        "remove it from EXTENSION_POINTS"
        for dotted in sorted(set(declared) - listed)
    )
    return lines


def _check_public_names(_context: kit.Context) -> int:
    lines = stray_exports(ROOT)
    for line in lines:
        kit.say(f"pyorbit-public-names: {line}")
    return FAILED_EXIT if lines else CLEAN


CHECKS: tuple[Check, ...] = (
    # Implemented in Python: an AST scan of the trees whose code ships.
    Check(
        "pyorbit-public-names",
        "static",
        BOTH,
        (),
        scope=("packages/*/src/**.py", "src/**.py", README, OWN_FILE),
        builtin=_check_public_names,
    ),
)

LANES: tuple[Lane, ...] = (
    Lane(
        "engine-packages",
        "installs the engine package without the framework",
        ("packages/osprey-pyorbit/**", "pyproject.toml", "uv.lock"),
        id="osprey-pyorbit",
    ),
)
