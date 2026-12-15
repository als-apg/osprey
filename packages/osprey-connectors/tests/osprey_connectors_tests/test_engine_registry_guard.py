"""Only ``engine_runtime`` reads the engine entry-point group.

Which simulation engines exist is answered in one place:
:mod:`osprey_connectors.simulation.engine_runtime` reads the
:data:`~osprey_connectors.simulation.engines.ENGINE_GROUP` entry points, and
every other module (the composite, the engine host's inventory, model request
routing, the facility checks) asks it. A second read elsewhere would apply its
own filtering of framework-shipped registrants and its own error text, and the
two answers would drift apart.

This module reads the source instead of running it. Every module under the
framework's ``src/`` and each ``packages/*/src/`` is parsed, and a call to
``entry_points`` or ``select`` whose ``group=`` names the engine group --
as ``ENGINE_GROUP``, ``<module>.ENGINE_GROUP`` or the group's string literal --
is a read, as is subscripting an ``entry_points()`` result with that literal.
``engine_runtime.py`` is the one file allowed to hold one, and it must.

Tests and fixtures are outside the scan. So is a script handed to another
interpreter as a string (``wheel_build`` lists the engines installed in a
project's virtual environment that way): it is data in this process, not a
lookup in it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from osprey_connectors_tests._paths import PACKAGE_ROOT, REPO_ROOT

GROUP_NAME = "ENGINE_GROUP"
GROUP_LITERAL = "osprey_connectors.simulation.engines"
_READ_CALLS = frozenset({"entry_points", "select"})

ALLOWED = (
    REPO_ROOT
    / "packages"
    / "osprey-connectors"
    / "src"
    / "osprey_connectors"
    / "simulation"
    / "engine_runtime.py"
)

# Below the framework's module count alone and far above any one package's, so
# a walk rooted at the wrong directory, or one that finds nothing, fails here.
MODULE_FLOOR = 1000


def _in_the_monorepo() -> bool:
    """Whether :data:`REPO_ROOT` is the monorepo this package sits in, not an sdist's parent."""
    return (REPO_ROOT / "packages" / "osprey-connectors").resolve() == PACKAGE_ROOT.resolve()


def _source_roots() -> list[Path]:
    """The framework's ``src/`` and every package's ``src/``."""
    return [REPO_ROOT / "src", *sorted((REPO_ROOT / "packages").glob("*/src"))]


def _names_engine_group(node: ast.expr | None) -> bool:
    if isinstance(node, ast.Name):
        return node.id == GROUP_NAME
    if isinstance(node, ast.Attribute):
        return node.attr == GROUP_NAME
    if isinstance(node, ast.Constant):
        return node.value == GROUP_LITERAL
    return False


def _called(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def engine_group_reads(source: str, filename: str = "<source>") -> list[int]:
    """Return the line of every engine entry-point group read in *source*."""
    found: list[int] = []
    for node in ast.walk(ast.parse(source, filename)):
        if isinstance(node, ast.Call) and _called(node) in _READ_CALLS:
            group = next((kw.value for kw in node.keywords if kw.arg == "group"), None)
            if _names_engine_group(group):
                found.append(node.lineno)
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Call)
            and _called(node.value) == "entry_points"
            and _names_engine_group(node.slice)
        ):
            found.append(node.lineno)
    return sorted(found)


# --- the detector ----------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "from importlib import metadata\nmetadata.entry_points(group=ENGINE_GROUP)\n",
        "from importlib.metadata import entry_points\nentry_points(group=ENGINE_GROUP)\n",
        "import engines\nentry_points(group=engines.ENGINE_GROUP)\n",
        f"entry_points(group={GROUP_LITERAL!r})\n",
        "metadata.entry_points().select(group=ENGINE_GROUP)\n",
        f"entry_points()[{GROUP_LITERAL!r}]\n",
        "def lookup():\n    if True:\n        return entry_points(group=ENGINE_GROUP)\n",
    ],
)
def test_the_detector_finds_every_spelling_of_a_read(source):
    assert engine_group_reads(source) != []


@pytest.mark.parametrize(
    "source",
    [
        "entry_points(group=ENTRY_POINT_GROUP)\n",
        "entry_points(group='osprey.dispatch.sources')\n",
        "if entry.group == ENGINE_GROUP:\n    pass\n",
        "raise LookupError(f'not registered in {ENGINE_GROUP}')\n",
        "SCRIPT = 'for ep in entry_points(group=sys.argv[1]): print(ep)'\n",
        "subprocess.run([python, '-c', SCRIPT, ENGINE_GROUP])\n",
    ],
)
def test_the_detector_ignores_what_is_not_a_read(source):
    assert engine_group_reads(source) == []


# --- the tree --------------------------------------------------------------------


@pytest.fixture(scope="module")
def reads() -> dict[Path, list[int]]:
    if not _in_the_monorepo():
        pytest.skip("the framework's sources sit beside this package only in the monorepo")
    modules = [path for root in _source_roots() for path in sorted(root.rglob("*.py"))]
    assert len(modules) >= MODULE_FLOOR, (
        f"found only {len(modules)} modules under {[str(r) for r in _source_roots()]}"
    )
    found: dict[Path, list[int]] = {}
    for path in modules:
        lines = engine_group_reads(path.read_text(encoding="utf-8"), str(path))
        if lines:
            found[path.resolve()] = lines
    return found


def test_engine_runtime_is_the_one_reader_of_the_engine_group(reads):
    offenders = [
        f"{path.relative_to(REPO_ROOT.resolve())}:{line}"
        for path, lines in reads.items()
        if path != ALLOWED.resolve()
        for line in lines
    ]
    assert offenders == [], (
        "engine entry points are read only in engine_runtime.py; ask "
        "osprey_connectors.simulation.engine_runtime instead:\n" + "\n".join(offenders)
    )


def test_engine_runtime_does_read_the_engine_group(reads):
    assert ALLOWED.resolve() in reads, f"{ALLOWED} no longer reads the engine group"
