"""Every module of the engine package imports where PyORBIT3 and the framework are absent.

The package is installed beside the framework's engine contract
(``osprey_connectors``) and the facility package, never beside the framework
itself, and PyORBIT3 (``orbit``) is present only where a beam is tracked. The
facility build loads the engine module by name on hosts without ``orbit``, so
an ``orbit`` import at module level, or an ``osprey`` import anywhere, breaks
those hosts.

Two proofs: a child interpreter in which ``orbit`` and ``osprey`` cannot be
found imports every module of the package; and a source scan finds no
``osprey`` import anywhere in the package or the suite, and no ``orbit`` import
outside a function body in the package.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from osprey_pyorbit_tests._harness._paths import PACKAGE_SRC, TESTS_ROOT

PACKAGE = PACKAGE_SRC / "osprey_pyorbit"

#: Refused everywhere in the package and the suite: the framework, and, for the
#: suite, the framework's ``tests`` package, which only the monorepo provides.
FORBIDDEN = frozenset({"osprey"})
SUITE_FORBIDDEN = FORBIDDEN | {"tests"}

#: Imported only inside a function body: PyORBIT3.
LAZY = frozenset({"orbit"})

#: A child that refuses ``orbit`` and ``osprey``, imports every module of the
#: package, and prints the modules it imported.
_CHILD = """
import importlib, pkgutil, sys

class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name.split(".", 1)[0] in {"orbit", "osprey"}:
            raise ModuleNotFoundError(f"refused: {name}", name=name)
        return None

sys.meta_path.insert(0, Refuse())
import osprey_pyorbit
names = ["osprey_pyorbit"] + [
    info.name for info in pkgutil.walk_packages(osprey_pyorbit.__path__, "osprey_pyorbit.")
]
for name in names:
    importlib.import_module(name)
print("\\n".join(names))
"""


def _roots(module: str) -> str:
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
            if _roots(module) in forbidden:
                lines.append(f"{where}:{line}: imports {module}")
            elif _roots(module) in lazy and not in_function:
                lines.append(f"{where}:{line}: imports {module} outside a function")
    return lines


def test_every_module_imports_without_orbit_or_the_framework() -> None:
    env = {**os.environ, "PYTHONPATH": str(PACKAGE_SRC)}
    result = subprocess.run(
        [sys.executable, "-c", _CHILD], capture_output=True, text=True, env=env, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert "osprey_pyorbit" in result.stdout.split()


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
        pytest.param("import orbit.core\n", ["orbit.core outside a function"], id="orbit-top"),
        pytest.param(
            "try:\n    from orbit.core import bunch\nexcept ImportError:\n    pass\n",
            ["orbit.core outside a function"],
            id="orbit-guarded",
        ),
        pytest.param("def f():\n    from orbit.core import bunch\n", [], id="orbit-lazy"),
        pytest.param(
            "class C:\n    def f(self):\n        import orbit\n", [], id="orbit-in-method"
        ),
        pytest.param("import osprey_connectors\nimport ospreyish\n", [], id="neighbours"),
        pytest.param("from . import deck\n", [], id="relative"),
    ],
)
def test_the_scan_sees_each_import_form(tmp_path: Path, source: str, expected: list[str]) -> None:
    (tmp_path / "m.py").write_text(source, encoding="utf-8")
    found = [line.split(": imports ", 1)[1] for line in offenders(tmp_path, FORBIDDEN, LAZY)]
    assert found == expected
