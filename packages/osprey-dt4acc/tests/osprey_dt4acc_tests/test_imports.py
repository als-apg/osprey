"""Every module of the engine package imports where dt4acc-lib and the framework are absent.

The package is installed beside the framework's engine contract
(``osprey_connectors``) and the facility package, never beside the framework
itself, and dt4acc-lib (``dt4acc_lib``) is present only where a lattice is
solved. The facility build loads the engine module by name on hosts without
the library, so a ``dt4acc_lib`` import at module level, or an ``osprey``
import anywhere, breaks those hosts. pyAT (``at``) is a dependency of the
package, but loading the engine module must not pay for it: it is imported
only inside the function bodies that read a deck.

Two proofs: a child interpreter in which ``osprey``, ``dt4acc_lib`` and ``at``
cannot be found imports every module of the package and loads the engine
through its entry point; and a source scan finds no ``osprey`` import and no
literal ``dt4acc_lib`` import anywhere in the package (``library`` reaches the
library by name), no ``osprey`` import in the suite, and no ``at`` import
outside a function body in the package.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from osprey_dt4acc_tests._harness._paths import PACKAGE_SRC, TESTS_ROOT

PACKAGE = PACKAGE_SRC / "osprey_dt4acc"

#: Refused everywhere in the package: the framework, and the library, which
#: only ``library`` reaches, by name.
FORBIDDEN = frozenset({"osprey", "dt4acc_lib"})

#: Refused everywhere in the suite: the framework and its ``tests`` package,
#: which only the monorepo provides.
SUITE_FORBIDDEN = frozenset({"osprey", "tests"})

#: Imported only inside a function body in the package: pyAT.
LAZY = frozenset({"at"})

#: The roots the child refuses.
REFUSED = ("osprey", "dt4acc_lib", "at")

#: A child that refuses :data:`REFUSED`, imports every module of the package,
#: loads the ``dt4acc`` entry point, and prints as JSON what it imported and
#: which refused imports were attempted.
_CHILD = """
import importlib, json, pkgutil, sys
from importlib.metadata import entry_points

REFUSED = set(sys.argv[1].split(","))
attempted = []

class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name.split(".", 1)[0] in REFUSED:
            attempted.append(name)
            raise ModuleNotFoundError(f"refused: {name}", name=name)
        return None

sys.meta_path.insert(0, Refuse())
import osprey_dt4acc
names = ["osprey_dt4acc"] + [
    info.name for info in pkgutil.walk_packages(osprey_dt4acc.__path__, "osprey_dt4acc.")
]
for name in names:
    importlib.import_module(name)
(point,) = entry_points(group="osprey_connectors.simulation.engines", name="dt4acc")
engine = point.load()
print(json.dumps({
    "modules": names,
    "entry_point": point.value,
    "loaded": engine.__name__,
    "attempted": sorted(set(attempted)),
    "loaded_refused": sorted(name for name in sys.modules if name.split(".", 1)[0] in REFUSED),
}))
"""


def _root(module: str) -> str:
    return module.split(".", 1)[0]


def imports(source: str, filename: str = "<source>") -> list[tuple[int, str, bool]]:
    """``(line, module, in_function)`` for every absolute import in *source*."""
    found: list[tuple[int, str, bool]] = []

    def visit(node: ast.AST, in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            inside = in_function or isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
            )
            if isinstance(child, ast.Import):
                found.extend((child.lineno, alias.name, in_function) for alias in child.names)
            elif isinstance(child, ast.ImportFrom) and child.level == 0 and child.module:
                found.append((child.lineno, child.module, in_function))
            visit(child, inside)

    visit(ast.parse(source, filename), False)
    return sorted(found)


def offenders(root: Path, forbidden: frozenset[str], lazy: frozenset[str]) -> list[str]:
    """One line per forbidden import, and per *lazy* import outside a function, under *root*."""
    lines: list[str] = []
    for path in sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts):
        where = path.relative_to(root)
        for line, module, in_function in imports(path.read_text(encoding="utf-8"), str(path)):
            if _root(module) in forbidden:
                lines.append(f"{where}:{line}: imports {module}")
            elif _root(module) in lazy and not in_function:
                lines.append(f"{where}:{line}: imports {module} outside a function")
    return lines


@pytest.fixture(scope="module")
def child() -> dict[str, Any]:
    """What the child that refuses the framework, the library and pyAT imported."""
    env = {**os.environ, "PYTHONPATH": str(PACKAGE_SRC)}
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, ",".join(REFUSED)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    imported: dict[str, Any] = json.loads(result.stdout)
    return imported


def test_every_module_imports_without_the_library_or_the_framework(child: dict[str, Any]) -> None:
    on_disk = {
        ".".join(path.relative_to(PACKAGE_SRC).with_suffix("").parts).removesuffix(".__init__")
        for path in PACKAGE.rglob("*.py")
        if "__pycache__" not in path.parts
    }
    assert set(child["modules"]) == on_disk
    assert "osprey_dt4acc.engine" in child["modules"]


def test_the_entry_point_loads_the_engine_without_them(child: dict[str, Any]) -> None:
    assert child["entry_point"] == "osprey_dt4acc.engine"
    assert child["loaded"] == "osprey_dt4acc.engine"


def test_no_refused_import_is_even_attempted(child: dict[str, Any]) -> None:
    # An ``except ImportError`` around a module-level import would swallow the
    # refusal and pass the import above; the attempt itself is recorded.
    assert child["attempted"] == []
    assert child["loaded_refused"] == []


@pytest.mark.parametrize(
    ("root", "forbidden", "lazy"),
    [
        pytest.param(PACKAGE, FORBIDDEN, LAZY, id="package"),
        pytest.param(TESTS_ROOT, SUITE_FORBIDDEN, frozenset(), id="test-suite"),
    ],
)
def test_no_module_imports_a_refused_package(
    root: Path, forbidden: frozenset[str], lazy: frozenset[str]
) -> None:
    assert (root / ("__init__.py" if root == PACKAGE else "conftest.py")).is_file()
    assert offenders(root, forbidden, lazy) == []


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param("import osprey\n", ["osprey"], id="import"),
        pytest.param("from osprey.errors import X\n", ["osprey.errors"], id="from-import"),
        pytest.param("def f():\n    import osprey.cli\n", ["osprey.cli"], id="function-local"),
        pytest.param("import dt4acc_lib\n", ["dt4acc_lib"], id="library-top"),
        pytest.param(
            "def f():\n    from dt4acc_lib import x\n", ["dt4acc_lib"], id="library-in-function"
        ),
        pytest.param("import at\n", ["at outside a function"], id="at-top"),
        pytest.param(
            "try:\n    import at\nexcept ImportError:\n    pass\n",
            ["at outside a function"],
            id="at-guarded",
        ),
        pytest.param("def f():\n    import at\n", [], id="at-lazy"),
        pytest.param("class C:\n    def f(self):\n        import at\n", [], id="at-in-method"),
        pytest.param(
            "import osprey_connectors\nimport ospreyish\nimport attr\n", [], id="neighbours"
        ),
        pytest.param("from . import deck\n", [], id="relative"),
    ],
)
def test_the_scan_sees_each_import_form(tmp_path: Path, source: str, expected: list[str]) -> None:
    (tmp_path / "m.py").write_text(source, encoding="utf-8")
    found = [line.split(": imports ", 1)[1] for line in offenders(tmp_path, FORBIDDEN, LAZY)]
    assert found == expected
