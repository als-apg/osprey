"""Tests for the one check command and the declaration it runs from.

Three things have to hold. The declaration is well formed: every check has a
tier, every path it names exists, and every file the parallel sweep leaves out
is run by a check or a CI lane. Each check resolves to one known command, so a
CI step that names a check runs what the declaration says and nothing else.
And the command judges honestly: a range selects at least the checks it touches, a missing
toolchain is a refusal, and what did not run here is named in the verdict.

No test here runs a real check. The commands are recorded by a stand-in for the
one function that starts a process, or answered by a stub executable on PATH.
"""

from __future__ import annotations

import ast
import dataclasses
import fnmatch
import functools
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests import _canopy_contract, _wallclock_files
from tests._scoped_stdlib import scoped
from tests.scripts import _check_script

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_YML = REPO_ROOT / ".github" / "workflows" / "ci.yml"

check = _check_script.check
fw = check.FRAMEWORK
kit = check.kit
canopy_contract = _canopy_contract

#: The CANOPY integration's checks module.
CANOPY_MODULE = "src/osprey/integrations/canopy/repo_checks.py"
canopy = check.DECLARED.modules[CANOPY_MODULE]
proven = canopy._proven()

PINS = proven.PROVEN_COMMITS
#: The line a run of the contract against the proven pair ends with.
ATTESTED = (
    f"CANOPY contract proven against canopy {PINS['canopy']}, "
    f"PyDMConverter {PINS['PyDMConverter']} on {proven.venue()}"
)
ATTESTED_FAILED = ATTESTED.replace("proven against", "failed against", 1)
#: What the probe prints for each installed state, as the pin module words it.
PROBE_PROVEN = (
    f"CANOPY at the proven commits: canopy {PINS['canopy']}, PyDMConverter {PINS['PyDMConverter']}"
)
PROVEN_SHORT = (
    f"this OSPREY is proven against canopy {PINS['canopy'][:12]}, "
    f"PyDMConverter {PINS['PyDMConverter'][:12]}"
)
PROBE_ABSENT = f"CANOPY contract not run here: CANOPY is not installed; {PROVEN_SHORT}"
PROBE_UNPROVEN = (
    "CANOPY contract proves nothing here: canopy editable, records no commit, "
    f"PyDMConverter not installed; {PROVEN_SHORT}"
)
CANOPY_INSTALL = (
    f"install canopy {PINS['canopy']} and PyDMConverter {PINS['PyDMConverter']} "
    "from git, PyDMConverter also as a uv pip --override"
)

BY_ID = {c.id: c for c in check.CHECKS}


def _replace(monkeypatch: pytest.MonkeyPatch, check_id: str, **changes: Any) -> None:
    """The declaration with *check_id*'s record changed by *changes*, for one test."""
    changed = tuple(
        dataclasses.replace(c, **changes) if c.id == check_id else c for c in check.CHECKS
    )
    monkeypatch.setattr(check, "CHECKS", changed)


def _on_venue(monkeypatch: pytest.MonkeyPatch, here: bool) -> None:
    """This machine is, or is not, the live Channel Access venue, for one test.

    Every other declared venue answers yes, so the verdict names the live
    Channel Access venue alone, whatever platform runs the test.
    """
    for name, venue in list(check.VENUES.items()):
        answer = here if name == fw.LIVE_CA_VENUE else True
        monkeypatch.setitem(
            check.VENUES, name, dataclasses.replace(venue, probe=lambda answer=answer: answer)
        )


WT = "src/osprey/interfaces/web_terminal/static/js/"
TW = "tests/interfaces/web_terminal/"


# ---------------------------------------------------------------------------
# The declaration is well formed


def malformed(checks: tuple[Any, ...]) -> list[str]:
    """What is wrong with *checks* as a table, one line per defect."""
    problems = []
    ids = [c.id for c in checks]
    problems += [f"{name}: declared twice" for name in sorted(set(ids)) if ids.count(name) > 1]
    for c in checks:
        if c.kind not in check.KINDS:
            problems.append(f"{c.id}: unknown kind {c.kind}")
        if not c.tiers:
            problems.append(f"{c.id}: in no tier")
        if not c.tiers <= set(check.TIERS):
            problems.append(f"{c.id}: unknown tier in {sorted(c.tiers)}")
        problems += [
            f"{c.id}: unknown need {need}"
            for need in (
                *c.needs,
                *(
                    c.selected_needs(check.Selection(check.WHOLE), check.Context())
                    if c.selected_needs
                    else ()
                ),
            )
            if need != "base" and need not in check.NEED_PROBES
        ]
        if c.venue and c.venue not in check.VENUES:
            problems.append(f"{c.id}: unknown venue {c.venue}")
        if c.report is not None and c.report not in check.REPORT_FLAGS:
            problems.append(f"{c.id}: unknown report {c.report}")
        if not c.argv and not c.builtin:
            problems.append(f"{c.id}: neither a command nor a builtin")
    return problems


def unhosted(unit: Any, checks: tuple[Any, ...], lanes: tuple[Any, ...]) -> list[str]:
    """The paths the sweep ignores that no check or lane has in its scope."""
    scopes = {c.id: c.scope for c in checks} | {lane.id: lane.scope for lane in lanes}
    return [
        path
        for path, host in unit.ignores
        if host not in scopes
        or not any(
            check.matches(path, pattern) or pattern.startswith(path + "/")
            for pattern in scopes[host]
        )
    ]


def test_the_checks_are_well_formed() -> None:
    assert malformed(check.CHECKS) == []


def test_a_check_in_no_tier_is_reported() -> None:
    tierless = dataclasses.replace(BY_ID["mypy"], id="orphan", tiers=frozenset())
    assert malformed((*check.CHECKS, tierless)) == ["orphan: in no tier"]


def test_a_duplicate_id_and_an_unknown_tier_are_reported() -> None:
    twin = dataclasses.replace(BY_ID["ruff"], tiers=frozenset({"nightly"}))
    assert malformed((*check.CHECKS, twin)) == [
        "ruff: declared twice",
        "ruff: unknown tier in ['nightly']",
    ]


def test_the_check_ids_are_the_public_names() -> None:
    assert [c.id for c in check.CHECKS] == [
        "lockfile",
        "ruff",
        "ruff-format",
        "config-keys",
        "changelog",
        "plugin-version",
        "tracked-ignored",
        "ledger",
        "retired-names",
        "breaking-changes",
        "released-entries",
        "upgrade-snapshots",
        "gitleaks",
        "invariant-tests",
        "mypy",
        "import-contracts",
        "private-imports",
        "tsc",
        "eslint",
        "prettier",
        "actionlint",
        "hand-typed-sweeps",
        "pytest",
        "pytest-pty",
        "pytest-wallclock",
        "pytest-wallclock-unit",
        "readonly-warmups-py314",
        "live-ca",
        "vitest",
        "app-check-js",
        "docs",
        "linkcheck",
        "package",
        "connectors-public-names",
        "connectors-v1-freeze",
        "dt4acc-public-names",
        "facility-public-names",
        "facility-wheel-build",
        "panels-public-names",
        "panels-wheel-build",
        "pyorbit-public-names",
        "canopy-marker",
        "canopy-contract",
    ]
    assert [c.id for c in check.CHECKS if "quick" not in c.tiers] == [
        "pytest-pty",
        "pytest-wallclock",
        "pytest-wallclock-unit",
        "readonly-warmups-py314",
        "live-ca",
        "app-check-js",
        "docs",
        "linkcheck",
        "package",
        "facility-wheel-build",
        "panels-wheel-build",
    ]


def test_the_js_check_lane_opens_the_test_it_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OSPREY_JS_CHECK", "0")  # Puts the variable back after the test.
    monkeypatch.setattr(kit, "ROOT", tmp_path)

    assert BY_ID["app-check-js"].prepare(None) == 0

    assert os.environ["OSPREY_JS_CHECK"] == "1"


#: Modules whose import is a read of the whole tests tree.
_TREE_READER_MODULES = frozenset({"tests._tree_scan"})
_GLOB_METHODS = frozenset({"glob", "rglob"})
#: Collectors that walk each root they are handed (``tests._text_sweep``).
_ROOT_WALKERS = frozenset({"text_files"})

#: A resolved expression: ("path", parts relative to the repository root) or ("str", text).
_Value = tuple[str, Any]


def _import_names(node: ast.Import | ast.ImportFrom, here: tuple[str, ...]) -> list[str]:
    """The dotted names one import statement in the module at repo-relative parts *here* binds.

    A relative import resolves against the module's own package; ``from X import a``
    names both ``X`` and ``X.a``, since ``a`` may be a module or a name in ``X``.
    """
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    package = list(here[:-1])[: len(here) - node.level] if node.level else []
    base = ".".join([*package, *([node.module] if node.module else [])])
    return [base, *(f"{base}.{alias.name}" for alias in node.names)]


def _module_file(name: str, root: Path) -> Path | None:
    """The file under *root* that the ``tests`` module *name* loads, or None."""
    if name != "tests" and not name.startswith("tests."):
        return None
    parts = name.split(".")
    for candidate in (
        root.joinpath(*parts).with_suffix(".py"),
        root.joinpath(*parts, "__init__.py"),
    ):
        if candidate.is_file():
            return candidate
    return None


def _imported_modules(
    source: str, here: tuple[str, ...], *, root: Path = REPO_ROOT, follow: bool = False
) -> frozenset[str]:
    """Every dotted name *source*, the module at repo-relative parts *here*, imports.

    With *follow*, the names each imported ``tests`` module under *root* imports
    are added too, transitively; a module already read is not read again, so a
    cycle ends.
    """
    names: set[str] = set()
    visited: set[Path] = set()
    pending: list[tuple[str, tuple[str, ...]]] = [(source, here)]
    while pending:
        text, parts = pending.pop()
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for name in _import_names(node, parts):
                names.add(name)
                if not follow or (path := _module_file(name, root)) is None or path in visited:
                    continue
                visited.add(path)
                pending.append((path.read_text(encoding="utf-8"), path.relative_to(root).parts))
    return frozenset(names)


def _imports_a_tree_reader(tree: ast.Module, here: tuple[str, ...]) -> bool:
    """Whether *tree* imports a tree-reader module itself; a helper that does is not followed."""
    return any(
        name in _TREE_READER_MODULES
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for name in _import_names(node, here)
    )


def _resolve(node: ast.expr, env: dict[str, _Value | None], here: tuple[str, ...]) -> _Value | None:
    """The static value of *node*: a path under the repository root, a string, or None."""
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return ("str", node.value)
    if isinstance(node, ast.Call):
        func = node.func
        if (
            isinstance(func, ast.Name)
            and func.id == "Path"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "__file__"
        ):
            return ("path", here)
        if isinstance(func, ast.Attribute) and func.attr == "resolve" and not node.args:
            return _resolve(func.value, env, here)
        return None
    drop = None
    inner: ast.expr | None = None
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        drop, inner = 1, node.value
    elif (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "parents"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, int)
    ):
        drop, inner = node.slice.value + 1, node.value.value
    if drop is not None and inner is not None:
        value = _resolve(inner, env, here)
        if value is None or value[0] != "path" or len(value[1]) < drop:
            return None
        return ("path", value[1][: len(value[1]) - drop])
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _resolve(node.left, env, here)
        right = _resolve(node.right, env, here)
        if left is None or right is None or left[0] != "path" or right[0] != "str":
            return None
        return ("path", (*left[1], *right[1].split("/")))
    return None


def _globs_the_tests_tree(
    node: ast.AST, env: dict[str, _Value | None], here: tuple[str, ...], roots: frozenset[str]
) -> bool:
    """Whether an expression under *node* globs the tests tree.

    A comprehension over one of *roots* binds its variable to ``"tests"`` for
    the comprehension only.
    """
    tests = ("path", ("tests",))
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        env = dict(env)
        for generator in node.generators:
            name = _root_loop_variable(generator.target, generator.iter, roots)
            if name is not None:
                env[name] = ("str", "tests")
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _GLOB_METHODS:
            if _resolve(func.value, env, here) == tests:
                return True
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name in _ROOT_WALKERS and any(
            _names_the_tests_root(arg, roots)
            for arg in (*node.args, *(keyword.value for keyword in node.keywords))
        ):
            return True
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "walk"
            and isinstance(func.value, ast.Name)
            and func.value.id == "os"
            and node.args
            and _resolve(node.args[0], env, here) == tests
        ):
            return True
    return any(
        _globs_the_tests_tree(child, env, here, roots) for child in ast.iter_child_nodes(node)
    )


def _names_the_tests_root(node: ast.expr, roots: frozenset[str]) -> bool:
    """Whether *node* is one of *roots* or a literal tuple or list naming ``"tests"``."""
    if isinstance(node, ast.Name):
        return node.id in roots
    return isinstance(node, (ast.Tuple, ast.List)) and any(
        isinstance(e, ast.Constant) and e.value == "tests" for e in node.elts
    )


def _root_loop_variable(target: ast.expr, iterable: ast.expr, roots: frozenset[str]) -> str | None:
    """The name a loop over one of *roots* binds, or None for any other loop."""
    if isinstance(target, ast.Name) and isinstance(iterable, ast.Name) and iterable.id in roots:
        return target.id
    return None


def _bind(stmt: ast.stmt, env: dict[str, _Value | None], here: tuple[str, ...]) -> None:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        env[stmt.targets[0].id] = _resolve(stmt.value, env, here)
    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value:
        env[stmt.target.id] = _resolve(stmt.value, env, here)


def _scan_block(
    body: list[ast.stmt],
    env: dict[str, _Value | None],
    here: tuple[str, ...],
    roots: frozenset[str],
) -> bool:
    """Whether a statement in *body* globs the tests tree, binding names in source order.

    *roots* names the module-level string tuples that contain ``"tests"``: a
    loop over one binds its variable to ``"tests"`` for the loop only, so a
    glob of ``<repo root> / <loop variable>`` inside it reads the tree. A
    definition's decorators, defaults and bases are read in the enclosing
    scope; its body is read in a scope of its own.
    """
    for stmt in body:
        _bind(stmt, env, here)
        scoped = isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        name = (
            _root_loop_variable(stmt.target, stmt.iter, roots)
            if isinstance(stmt, (ast.For, ast.AsyncFor))
            else None
        )
        inner = dict(env) if scoped or name is not None else env
        if name is not None:
            inner[name] = ("str", "tests")
        for _field, value in ast.iter_fields(stmt):
            items = value if isinstance(value, list) else [value]
            block = [item for item in items if isinstance(item, ast.stmt)]
            if block and _scan_block(block, inner, here, roots):
                return True
            for item in items:
                if isinstance(item, ast.AST) and not isinstance(item, ast.stmt):
                    if _globs_the_tests_tree(item, env if scoped else inner, here, roots):
                        return True
    return False


#: Text without which no import names a tree-reader module: every spelling of
#: such an import, absolute or relative, writes the module's last name.
_TREE_READER_WORDS = tuple(module.rpartition(".")[2] for module in _TREE_READER_MODULES)
#: Text without which no call globs or walks a tree: each call the rule follows
#: names its method or function in the source as written.
_GLOB_WORDS = (*_GLOB_METHODS, "walk", *_ROOT_WALKERS)


def _source_reads_the_tests_tree(source: str, here: tuple[str, ...]) -> bool:
    """Whether the module at repo-relative parts *here* with text *source* reads the tests tree.

    A module whose text holds no word the rule keys on cannot match it, so it
    is passed over before the parse; parsing and walking every test module is
    what makes the whole-tree scan slow, and most modules hold none of them.
    """
    imports = any(word in source for word in _TREE_READER_WORDS)
    globs = any(word in source for word in _GLOB_WORDS)
    if not imports and not globs:
        return False
    tree = ast.parse(source)
    if imports and _imports_a_tree_reader(tree, here):
        return True
    if not globs:
        return False
    roots = frozenset(
        stmt.targets[0].id
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, (ast.Tuple, ast.List))
        and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in stmt.value.elts)
        and any(e.value == "tests" for e in stmt.value.elts if isinstance(e, ast.Constant))
    )
    module_env: dict[str, _Value | None] = {}
    for stmt in tree.body:
        _bind(stmt, module_env, here)
    return _scan_block(tree.body, module_env, here, roots)


def _reads_the_tests_tree(path: Path) -> bool:
    return _source_reads_the_tests_tree(
        path.read_text(encoding="utf-8"), path.relative_to(REPO_ROOT).parts
    )


#: Every module's invariant tests: each owner lists the tree readers it owns.
INVARIANT_TESTS = tuple(
    path
    for module in check.DECLARED.modules.values()
    for path in getattr(module, "INVARIANT_TESTS", ())
)


def test_every_invariant_test_exists() -> None:
    assert [p for p in INVARIANT_TESTS if not (REPO_ROOT / p).is_file()] == []
    assert "tests/scripts/test_check.py" in fw.INVARIANT_TESTS
    assert "tests/integrations/canopy/test_contract_marker.py" in canopy.INVARIANT_TESTS


def test_the_package_boundary_scan_runs_on_every_change() -> None:
    """The facility boundary test scans framework modules outside ``src/osprey/facility``.

    Its dynamic-spelling scan reads all of ``src/osprey``, so a change to a
    framework module alone can break it: change selection must never leave it out.
    """
    assert "tests/facility/test_package_boundary.py" in fw.INVARIANT_TESTS


def test_every_invariant_test_runs_in_its_owners_invariant_check() -> None:
    """Each module's invariant tests are the files of an invariant check it declares."""
    for path, module in check.DECLARED.modules.items():
        listed = set(getattr(module, "INVARIANT_TESTS", ()))
        run = {arg for c in module.CHECKS if c.kind == "invariant" for arg in c.argv}
        assert listed <= run, path


@functools.cache
def _tree_readers() -> tuple[str, ...]:
    """The test modules that read the whole tests tree, in path order.

    The scan is read once per session: the tests that ask which readers a
    listing leaves out differ only in the listing, not in what the tree holds.
    """
    return tuple(
        path.relative_to(REPO_ROOT).as_posix()
        for path in sorted((REPO_ROOT / "tests").rglob("test_*.py"))
        if "__pycache__" not in path.parts and _reads_the_tests_tree(path)
    )


def _tree_readers_outside(invariant: Sequence[str]) -> list[str]:
    """The test modules that read the whole tests tree and are not in *invariant*."""
    listed = set(invariant)
    return [relative for relative in _tree_readers() if relative not in listed]


def test_every_module_that_reads_the_tests_tree_is_an_invariant_test() -> None:
    """A test that reads the whole tests tree can break on a change anywhere in
    it, so the invariant-tests check, which no change selection leaves out,
    runs it."""
    assert _tree_readers_outside(INVARIANT_TESTS) == []


@pytest.mark.parametrize(
    "reader",
    ["tests/test_no_legacy_symbols.py", "tests/integrations/canopy/test_contract_marker.py"],
)
def test_a_tree_reader_left_out_of_the_invariant_tests_is_named(reader: str) -> None:
    assert _tree_readers_outside(tuple(p for p in INVARIANT_TESTS if p != reader)) == [reader]


#: The container starters every recipe calls; a helper module that spells one
#: of them is a container recipe.
CONTAINER_STARTERS = ("start_or_skip(", "start_or_fail(")

#: The markers that say a test needs a container engine. Their source is
#: ``[tool.pytest.ini_options].markers`` in ``pyproject.toml``.
ENGINE_MARKERS = ("dockerbuild", "e2e_services")


def _container_recipes() -> frozenset[str]:
    """The dotted names of the helper modules under ``tests/`` that start a container."""
    found = set()
    for path in (REPO_ROOT / "tests").rglob("_*.py"):
        if "__pycache__" in path.parts or path.name.startswith("__"):
            continue
        if any(starter in path.read_text(encoding="utf-8") for starter in CONTAINER_STARTERS):
            found.add(".".join(path.relative_to(REPO_ROOT).with_suffix("").parts))
    return frozenset(found)


def _is_engine_marker(node: ast.AST) -> bool:
    """Whether *node* is ``pytest.mark.<engine marker>``."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr in ENGINE_MARKERS
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "mark"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "pytest"
    )


def _engine_reaches(
    source: str,
    recipes: frozenset[str] | None = None,
    *,
    here: tuple[str, ...] = ("tests", "test_sample.py"),
    root: Path = REPO_ROOT,
) -> list[str]:
    """Every place *source*, the module at repo-relative parts *here*, reaches a
    container engine: an import of a recipe, directly, relatively or through a
    ``tests`` helper that imports one, or an engine marker."""
    recipes = _container_recipes() if recipes is None else recipes
    reaches = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and _is_engine_marker(node):
            reaches.append(f"line {node.lineno}: applies pytest.mark.{node.attr}")
            continue
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for name in _import_names(node, here):
            if name in recipes:
                reaches.append(f"line {node.lineno}: imports {name}")
            elif (path := _module_file(name, root)) is not None:
                closure = _imported_modules(
                    path.read_text(encoding="utf-8"),
                    path.relative_to(root).parts,
                    root=root,
                    follow=True,
                )
                reaches.extend(
                    f"line {node.lineno}: imports {name}, which imports {recipe}"
                    for recipe in sorted(closure & recipes)
                )
    return sorted(reaches)


def test_no_invariant_test_reaches_a_container_engine() -> None:
    """The invariant-tests check runs on every host, so a file it names imports no
    container recipe and carries no engine marker."""
    recipes = _container_recipes()
    reaching = {
        path: found
        for path in fw.INVARIANT_TESTS
        if (
            found := _engine_reaches(
                (REPO_ROOT / path).read_text(encoding="utf-8"), recipes, here=Path(path).parts
            )
        )
    }
    assert reaching == {}


@pytest.mark.parametrize(
    "source",
    [
        "import tests._mongo_container\n",
        "from tests import _graphdb_container\n",
        "import pytest\n\n@pytest.mark.dockerbuild\ndef test_x():\n    pass\n",
    ],
    ids=["imports-a-recipe", "imports-a-recipe-from-its-package", "carries-an-engine-marker"],
)
def test_a_source_that_reaches_a_container_engine_is_named(source: str) -> None:
    assert _engine_reaches(source) != []


@pytest.mark.parametrize(
    ("source", "reaches"),
    [
        ("from .. import _rec\n", True),
        ("import tests._helper\n", True),
        ("from .._helper import x\n", True),
        ("import tests._cycle_a\n", True),
        ("import tests._plain\n", False),
    ],
    ids=[
        "relative-import-of-a-recipe",
        "helper-that-imports-a-recipe",
        "relative-helper",
        "helper-cycle",
        "helper-without-a-recipe",
    ],
)
def test_a_relative_or_helper_import_of_a_recipe_is_named(
    tmp_path: Path, source: str, reaches: bool
) -> None:
    tests = tmp_path / "tests"
    (tests / "sub").mkdir(parents=True)
    modules = {
        "__init__.py": "",
        "sub/__init__.py": "",
        "_rec.py": "start_or_skip(None)\n",
        "_helper.py": "from tests import _rec\n",
        "_cycle_a.py": "import tests._cycle_b\n",
        "_cycle_b.py": "import tests._cycle_a\nimport tests._rec\n",
        "_plain.py": "import json\n",
    }
    for name, text in modules.items():
        (tests / name).write_text(text)
    found = _engine_reaches(
        source, frozenset({"tests._rec"}), here=("tests", "sub", "test_x.py"), root=tmp_path
    )
    assert (found != []) is reaches
    assert all("tests._rec" in line for line in found)


def test_an_engine_marker_spelled_as_text_reaches_nothing() -> None:
    assert _engine_reaches('NEEDLE = "pytest.mark.dockerbuild"\n') == []


def test_each_engine_marker_is_declared() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = {
        line.split(":", 1)[0].split("(", 1)[0].strip()
        for line in pyproject["tool"]["pytest"]["ini_options"]["markers"]
    }
    assert set(ENGINE_MARKERS) <= declared


def test_the_need_probes_of_the_new_toolchains_name_their_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The secret scan needs gitleaks on PATH and the workflow lint needs
    shellcheck in the venv: actionlint passes over every ``run:`` block without
    a word when shellcheck is absent, so its absence is a refusal."""
    scoped(monkeypatch, fw, "shutil", which=lambda name: None)
    assert "brew install gitleaks" in (fw._need_gitleaks() or "")
    scoped(monkeypatch, fw, "shutil", which=lambda name: f"/usr/bin/{name}")
    assert fw._need_gitleaks() is None
    monkeypatch.setattr(kit, "capture", lambda argv: (127, ""))
    assert "uv sync --extra dev" in (fw._need_workflow_linters() or "")
    monkeypatch.setattr(kit, "capture", lambda argv: (0, "ShellCheck"))
    assert fw._need_workflow_linters() is None
    assert "--frozen" in fw.WORKFLOW_LINT_PROBE


_PREAMBLE = (
    "from pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n"
    'ROOTS = ("src", "tests")\n'
)


@pytest.mark.parametrize(
    ("body", "reads"),
    [
        ('def scan(files=tuple((ROOT / "tests").rglob("*.py"))):\n    return files\n', True),
        (
            "def mark(found):\n    return lambda f: f\n\n\n"
            '@mark(sorted((ROOT / "tests").glob("*.py")))\ndef scan():\n    return 1\n',
            True,
        ),
        ('FILES = [p for root in ROOTS for p in (ROOT / root).rglob("*")]\n', True),
        (
            'for root in ROOTS:\n    pass\nroot = "docs"\nFILES = list((ROOT / root).rglob("*"))\n',
            False,
        ),
        (
            "def scan(root):\n    for root in ROOTS:\n        pass\n"
            '    return list((ROOT / "docs" / root).rglob("*"))\n',
            False,
        ),
        (
            "def names():\n    for root in ROOTS:\n        print(root)\n"
            '    for root in ("docs",):\n        list((ROOT / root).rglob("*"))\n',
            False,
        ),
        ("for root in ROOTS:\n    FILES = list((ROOT / root).rglob('*'))\n", True),
        ("FILES = text_files(ROOT, ROOTS)\n", True),
        ('FILES = text_files(ROOT, roots=("docs", "tests"))\n', True),
        ('FILES = text_files(ROOT, ("src", "docs"))\n', False),
        ("from tests._tree_scan import test_modules\n", True),
        ("from . import _tree_scan\n", True),
    ],
    ids=[
        "argument-default",
        "decorator",
        "comprehension-over-roots",
        "name-rebound-after-loop",
        "other-path-after-loop",
        "other-loop-after-loop",
        "loop-over-roots",
        "walker-over-roots",
        "walker-over-literal-roots",
        "walker-elsewhere",
        "tree-reader-import",
        "relative-tree-reader-import",
    ],
)
def test_the_tree_reader_rule_follows_where_a_name_is_bound(body: str, reads: bool) -> None:
    assert _source_reads_the_tests_tree(_PREAMBLE + body, ("tests", "test_sample.py")) is reads


def test_the_tree_reader_question_reads_direct_imports_only(tmp_path: Path) -> None:
    """Importing a helper that imports the tree reader does not walk the tree: only
    the test's own import of the reader marks it (``tests._text_sweep``)."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "__init__.py").write_text("")
    (tmp_path / "tests" / "_helper.py").write_text("import tests._tree_scan\n")
    source = "import tests._helper\n"
    here = ("tests", "test_x.py")
    assert "tests._tree_scan" in _imported_modules(source, here, root=tmp_path, follow=True)
    assert not _imports_a_tree_reader(ast.parse(source), here)


def test_every_literal_scope_path_exists() -> None:
    scopes = (
        *(c.scope for c in check.CHECKS),
        *(lane.scope for lane in check.LANES),
    )
    literal = [
        pattern for scope in scopes for pattern in scope if "*" not in pattern and "/" in pattern
    ]
    assert [p for p in literal if not (REPO_ROOT / p).exists()] == []


def test_every_ignored_path_exists_and_has_a_host() -> None:
    assert [p for p, _ in fw.UNIT_SELECTION.ignores if not (REPO_ROOT / p).exists()] == []
    assert unhosted(fw.UNIT_SELECTION, check.CHECKS, check.LANES) == []


def test_an_ignore_whose_host_is_gone_is_reported() -> None:
    without = tuple(lane for lane in check.LANES if lane.job != "build-boot-smoke")
    assert unhosted(fw.UNIT_SELECTION, check.CHECKS, without) == [
        "tests/integration/test_build_boot.py"
    ]


def test_an_ignore_outside_its_hosts_scope_is_reported() -> None:
    moved = dataclasses.replace(fw.UNIT_SELECTION, ignores=(("tests/cli/test_main.py", "live-ca"),))
    assert unhosted(moved, check.CHECKS, check.LANES) == ["tests/cli/test_main.py"]


def test_an_ignore_is_hosted_by_a_lane_id_not_by_the_job_its_cell_shares() -> None:
    """Five lanes share ``dispatch-stack-e2e``; each hosts only its own module."""
    ignores = (
        ("tests/e2e/test_dispatch_deploy.py", "dispatch-deploy-e2e"),
        ("tests/e2e/test_host_record_e2e.py", "dispatch-deploy-e2e"),
        ("tests/e2e/test_plan_stack_agentic.py", "dispatch-stack-e2e"),
    )
    shared = dataclasses.replace(fw.UNIT_SELECTION, ignores=ignores)
    assert unhosted(shared, check.CHECKS, check.LANES) == [
        "tests/e2e/test_host_record_e2e.py",
        "tests/e2e/test_plan_stack_agentic.py",
    ]


def workflow() -> dict[str, Any]:
    return yaml.safe_load(CI_YML.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Every tests/e2e test module runs in exactly one place
# ---------------------------------------------------------------------------

#: A job that runs part of a module another lane hosts, by marker, with the reason.
E2E_MARKER_SPLITS = {
    ("qmd-sidecar-e2e", "tests/e2e/test_deploy_lifecycle.py"): "runs the `-m qmd` half",
}
#: The shared lane's run step, and what it holds when it splices the derived list in.
SHARED_E2E_STEP = "Run E2E tests"
SHARED_E2E_SPLICE = ("scripts/ci/e2e_shared_lane.py ignores", '"${ignores[@]}"')
#: A lane's run step that derives its pytest paths from the lane, and what it holds
#: when it splices them in.
LANE_MODULES_SPLICE = (
    re.compile(r"scripts/ci/e2e_shared_lane\.py modules ([\w-]+)"),
    '"${modules[@]}"',
)

_E2E_PATH = re.compile(r"tests/e2e/[\w./-]*")
_IGNORE_ARG = re.compile(r"--ignore=(\S+)")


def _under(module: str, path: str) -> bool:
    path = path.partition("::")[0].rstrip("/")
    return module == path or module.startswith(f"{path}/")


def _e2e_run_units(wf: dict[str, Any], lanes: Sequence[Any]) -> list[tuple[str, Any]]:
    """Each job as ``(job id, job)``; a job hosting several lanes splits into its
    body under the job id and each matrix cell under the cell's ``lane:``, so a
    module a cell names is run by that cell's lane, not by its siblings'."""
    cell_lanes = {lane.id for lane in lanes if lane.id != lane.job}
    units: list[tuple[str, Any]] = []
    for job_id, job in wf["jobs"].items():
        matrix = (job.get("strategy") or {}).get("matrix")
        include = matrix.get("include") if isinstance(matrix, dict) else None
        if not isinstance(include, list) or not any(
            cell.get("lane") in cell_lanes for cell in include
        ):
            units.append((job_id, job))
            continue
        units.append((job_id, {k: v for k, v in job.items() if k != "strategy"}))
        units += [(str(cell.get("lane", job_id)), cell) for cell in include]
    return units


def _spliced_modules(unit: Any, lanes: Sequence[Any]) -> list[str]:
    """The modules *unit*'s run steps derive from a lane and splice into pytest."""
    by_id = {lane.id: lane for lane in lanes}
    runs = [str(step.get("run", "")) for step in unit.get("steps") or []]
    return [
        module
        for run in runs
        if LANE_MODULES_SPLICE[1] in run
        for lane_id in LANE_MODULES_SPLICE[0].findall(run)
        for module in by_id[lane_id].modules or ()
    ]


def e2e_runners(
    wf: dict[str, Any], lanes: Sequence[Any], files: Sequence[str]
) -> dict[str, set[str]]:
    """Each tests/e2e test module to what runs it, read off ci.yml: every job (or,
    in a job hosting several lanes, every cell's lane) other than the shared lane
    that names it (or a directory above it) outside an
    ``--ignore=``, or splices in a lane's derived module list that holds it,
    ``off-ci`` for the modules no job runs, and the shared lane for
    each module its run step does not leave out. That step leaves out the derived
    list only while it splices it in; otherwise it runs all of ``tests/e2e``."""
    modules = [path for path in files if fw.is_e2e_module(path)]
    runners: dict[str, set[str]] = {module: set() for module in modules}
    for runner, unit in _e2e_run_units(wf, lanes):
        if runner == fw.SHARED_E2E_LANE:
            continue
        text = json.dumps(unit)
        dropped = _IGNORE_ARG.findall(text)
        named = [*_E2E_PATH.findall(_IGNORE_ARG.sub("", text)), *_spliced_modules(unit, lanes)]
        for module in modules:
            if (runner, module) in E2E_MARKER_SPLITS:
                continue
            if any(_under(module, n) for n in named) and not any(
                _under(module, d) for d in dropped
            ):
                runners[module].add(runner)
    steps = wf["jobs"][fw.SHARED_E2E_LANE]["steps"]
    run = next(str(s.get("run", "")) for s in steps if s.get("name") == SHARED_E2E_STEP)
    spliced = all(part in run for part in SHARED_E2E_SPLICE)
    left = set(fw.e2e_shared_ignores(lanes, files)) if spliced else set()
    for module in modules:
        if module in fw.E2E_OFF_CI:
            runners[module].add(fw.OFF_CI)
        if module not in left:
            runners[module].add(fw.SHARED_E2E_LANE)
    return runners


def e2e_hosting_problems(wf: dict[str, Any], lanes: Sequence[Any]) -> dict[str, str]:
    """Each tests/e2e test module not run in exactly the one place the lanes say:
    claimed by two hosts, run by a job that does not claim it beside the one that
    does, or claimed by a job that does not run it."""
    files = check.repository_files()
    runners = e2e_runners(wf, lanes, files)
    problems = {}
    for module, claimed in fw.e2e_hosts(lanes, files).items():
        ran = sorted(runners[module])
        if len(claimed) != 1:
            problems[module] = f"claimed by {list(claimed)}"
        elif ran != list(claimed):
            problems[module] = f"hosted by {claimed[0]}, run by {ran}"
    return problems


def test_every_e2e_module_runs_in_exactly_one_place() -> None:
    assert e2e_hosting_problems(workflow(), check.LANES) == {}
    named = [p for lane in check.LANES for p in lane.modules or () if "*" not in p]
    assert [p for p in named if not (REPO_ROOT / p).is_file()] == []
    assert [p for p in fw.E2E_OFF_CI if not (REPO_ROOT / p).is_file()] == []


def test_a_module_two_lanes_claim_is_reported() -> None:
    twin = kit.Lane("twin-e2e", "containers", ("tests/e2e/test_two_shape_boot.py",))
    assert e2e_hosting_problems(workflow(), (*check.LANES, twin)) == {
        "tests/e2e/test_two_shape_boot.py": "claimed by ['two-shape-boot-e2e', 'twin-e2e']"
    }


def test_a_lane_module_the_shared_lane_still_runs_is_reported() -> None:
    wf = workflow()
    steps = wf["jobs"][fw.SHARED_E2E_LANE]["steps"]
    step = next(s for s in steps if s.get("name") == SHARED_E2E_STEP)
    assert SHARED_E2E_SPLICE[1] in step["run"], "the shared lane splices no list; stale"
    step["run"] = step["run"].replace(SHARED_E2E_SPLICE[1], "")
    problems = e2e_hosting_problems(wf, check.LANES)
    assert problems["tests/e2e/test_two_shape_boot.py"] == (
        "hosted by two-shape-boot-e2e, run by ['e2e-tests', 'two-shape-boot-e2e']"
    )
    assert len(problems) == len(fw.e2e_shared_ignores(check.LANES, check.repository_files()))


def test_a_lane_module_its_step_no_longer_splices_is_reported() -> None:
    wf = workflow()
    step = next(
        s for s in wf["jobs"]["e2e-no-model"]["steps"] if LANE_MODULES_SPLICE[1] in s.get("run", "")
    )
    step["run"] = step["run"].replace(LANE_MODULES_SPLICE[1], "")
    (lane,) = [lane for lane in check.LANES if lane.id == "e2e-no-model"]
    assert e2e_hosting_problems(wf, check.LANES) == dict.fromkeys(
        lane.modules or (), "hosted by e2e-no-model, run by []"
    )


def test_a_job_running_a_module_no_lane_gives_it_is_reported() -> None:
    wf = workflow()
    wf["jobs"]["e2e-no-model"]["steps"].append(
        {"name": "stray", "run": "uv run pytest tests/e2e/test_ariel_search.py"}
    )
    assert e2e_hosting_problems(wf, check.LANES) == {
        "tests/e2e/test_ariel_search.py": (
            "hosted by e2e-tests, run by ['e2e-no-model', 'e2e-tests']"
        )
    }


def test_a_lane_module_its_job_no_longer_runs_is_reported() -> None:
    wf = workflow()
    include = wf["jobs"]["stack-e2e"]["strategy"]["matrix"]["include"]
    kept = [c for c in include if c.get("module") != "tests/e2e/test_tiled_roundtrip.py"]
    assert len(kept) == len(include) - 1, "no tiled-roundtrip cell; stale"
    include[:] = kept
    assert e2e_hosting_problems(wf, check.LANES) == {
        "tests/e2e/test_tiled_roundtrip.py": "hosted by stack-e2e, run by []"
    }


def test_a_cell_running_its_sibling_lanes_module_is_reported() -> None:
    """In a job hosting several lanes, each cell runs its own lane's module only."""
    wf = workflow()
    include = wf["jobs"]["dispatch-stack-e2e"]["strategy"]["matrix"]["include"]
    scan = next(c for c in include if c.get("lane") == "scan-agentic-e2e")
    scan["module"] = "tests/e2e/test_host_record_e2e.py"
    assert e2e_hosting_problems(wf, check.LANES) == {
        "tests/e2e/test_host_record_e2e.py": (
            "hosted by host-record-e2e, run by ['host-record-e2e', 'scan-agentic-e2e']"
        ),
        "tests/e2e/test_plan_stack_agentic.py": "hosted by scan-agentic-e2e, run by []",
    }


def test_a_marker_split_is_the_one_second_runner_allowed() -> None:
    ((job, module),) = E2E_MARKER_SPLITS
    assert f"pytest {module} -m qmd" in json.dumps(workflow()["jobs"][job])
    assert fw.e2e_hosts(check.LANES, [module]) == {module: ("multi-user-deploy-lifecycle-e2e",)}


#: Required jobs that are neither a caller nor a lane. The baseline push checks nothing, so
#: no range should be told to run it; the gate needs it only so a failed push is not green.
GATED_NON_LANES = ("visual-baselines-push",)


def test_every_required_ci_job_is_a_caller_or_a_lane() -> None:
    jobs = workflow()["jobs"]
    ids = [lane.id for lane in check.LANES]
    assert len(ids) == len(set(ids))
    lanes = list(dict.fromkeys(lane.job for lane in check.LANES))
    assert [job for job in (*lanes, *check.CALLER_JOBS, *GATED_NON_LANES) if job not in jobs] == []
    assert not set(GATED_NON_LANES) & set(lanes)
    required = jobs["all-checks-passed"]["needs"]
    exempt = set(check.CALLER_JOBS) | set(GATED_NON_LANES)
    assert sorted(set(required) - set(lanes) - exempt) == []
    # The warm-ups run on main pushes only, so a revalidation dispatch would read them as skipped lanes.
    assert set(lanes) - set(required) == {"benchmarks", "qmd-cache-warmup", "deploy-cache-warmup"}


# ---------------------------------------------------------------------------
# Each check resolves to one known command


def run_of(job: str, containing: str) -> str:
    """The ``run:`` text of the one step of *job* that contains *containing*."""
    found = [
        step["run"]
        for step in workflow()["jobs"][job]["steps"]
        if containing in step.get("name", "") or containing in step.get("run", "")
    ]
    assert len(found) == 1, f"{job}: {len(found)} steps match {containing!r}"
    return found[0].strip()


def after_bound(argv: list[str]) -> list[str]:
    """A bounded command without its ``run_bounded.py SECONDS --`` prefix."""
    assert argv[:5] == [*kit.UV_RUN, "python", "scripts/run_bounded.py"]
    return argv[argv.index("--") + 1 :]


#: The execution flags the CI unit step passes after ``--``.
CI_UNIT_EXEC_FLAGS = [
    "--durations=50",
    "--timeout=600",
    "--timeout-method=signal",
    "-n",
    "4",
]

#: What the parallel sweep leaves out in every shard, in the order it says so.
SWEEP_IGNORES = [
    "--ignore=tests/e2e",
    "--ignore=tests/va/test_apply_fault.py",
    "--ignore=tests/va/test_lume_pva_seam.py",
    "--ignore=tests/va/test_timed_passes_live.py",
    "--ignore=tests/va/test_injection_live.py",
    "--ignore=tests/va/test_turn_by_turn_live.py",
    "--ignore=tests/va/test_unreachable_channels_live.py",
    "--ignore=tests/va/test_server_fleet_live.py",
    "--ignore=tests/va/test_put_kinds_live.py",
    "--ignore=tests/va/test_put_record_live.py",
    "--ignore=tests/va/test_waveform_stream_live.py",
    "--ignore=tests/integration/test_build_boot.py",
    "--ignore=tests/integration/test_preset_static.py",
    "--ignore=tests/integration/test_preset_build.py",
]

#: The sweep each shard selects: its paths, then everything it ignores.
SHARD_SELECTIONS = {
    "cli-a": [
        "tests/cli",
        "--ignore-glob=tests/cli/test_[!a-d]*",
        *SWEEP_IGNORES,
    ],
    "cli-b": [
        "tests/cli",
        "--ignore=tests/cli/templates",
        "--ignore-glob=tests/cli/test_[!e-o]*",
        *SWEEP_IGNORES,
    ],
    "cli-c": [
        "tests/cli",
        "--ignore=tests/cli/templates",
        "--ignore-glob=tests/cli/test_[a-o]*",
        *SWEEP_IGNORES,
    ],
    "rest-a": [
        "tests/facility",
        "tests/deployment",
        *SWEEP_IGNORES,
    ],
    "rest-b": [
        "tests/",
        "--ignore=tests/cli",
        "--ignore=tests/facility",
        "--ignore=tests/deployment",
        "--ignore=tests/interfaces",
        "--ignore=tests/hooks",
        "--ignore=tests/agent_record",
        "--ignore=tests/infrastructure",
        "--ignore=tests/templates",
        "--ignore=tests/upgrade",
        "--ignore=tests/scripts",
        "--ignore=tests/apps",
        "--ignore=tests/build_pipeline",
        "--ignore=tests/mcp_server",
        "--ignore=tests/docs",
        *SWEEP_IGNORES,
    ],
    "rest-c": [
        "tests/interfaces",
        "tests/hooks",
        "tests/agent_record",
        "tests/infrastructure",
        "tests/templates",
        *SWEEP_IGNORES,
    ],
    "rest-d": [
        "tests/upgrade",
        *SWEEP_IGNORES,
    ],
    "rest-e": [
        "tests/scripts",
        "tests/apps",
        "tests/build_pipeline",
        "tests/mcp_server",
        "tests/docs",
        "packages/osprey-connectors/tests",
        "packages/osprey-facility/tests",
        "packages/osprey-panels/tests",
        "packages/osprey-pyorbit/tests",
        "packages/osprey-dt4acc/tests",
        *SWEEP_IGNORES,
    ],
}

#: The sweep's marker expression in the full tier.
SWEEP_MARKER = ["-m", "not pty and not wallclock and not wheel_build and not canopy"]


def pytest_report(check_id: str, reports: str = "{reports}") -> list[str]:
    """The flags that make a pytest check write its report into *reports*."""
    return [f"--junitxml={reports}/{check_id}/junit.xml", "-o", "junit_family=xunit1"]


#: The flags that make Vitest write its report beside its console output.
VITEST_REPORT = [
    "--reporter=default",
    "--reporter=junit",
    "--outputFile.junit={reports}/vitest/junit.xml",
]


def test_run_resolves_each_check_to_its_one_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    def run(*words: str) -> list[list[str]]:
        return check.resolve(["run", *words])

    assert run("lockfile") == [["uv", "lock", "--check"]]
    assert run("ruff-format") == [[*fw.UV_RUN, "ruff", "format", "--check", "."]]
    assert run("config-keys") == [
        [*fw.UV_RUN, "python", "scripts/check_config_keys.py", "--back-test"]
    ]
    assert run("mypy") == [[*fw.UV_RUN, "python", "scripts/mypy_gate.py"]]
    assert run("changelog", "--base", "origin/main") == [
        ["python3", "scripts/changelog_fragments.py", "check", "--base", "origin/main"]
    ]
    assert run("plugin-version", "--base", "origin/main") == [
        ["python3", "scripts/plugin_version.py", "check", "--base", "origin/main"]
    ]
    assert run("breaking-changes") == [
        [*fw.UV_RUN, "python", "scripts/check_breaking_changes.py", "check"]
    ]
    assert run("released-entries") == [
        [*fw.UV_RUN, "python", "scripts/check_upgrade_history.py", "entries"]
    ]
    assert run("upgrade-snapshots", "--base", "origin/main") == [
        ["python3", "scripts/check_upgrade_history.py", "snapshots", "--base", "origin/main"]
    ]
    assert run("import-contracts") == [[*fw.UV_RUN, "lint-imports"]]
    private = [*fw.UV_RUN, "ruff", "check", "--preview", "--select=PLC2701", "."]
    assert run("private-imports") == [private]
    assert run("tracked-ignored") == []
    assert run("gitleaks", "--base", "origin/main") == [
        ["gitleaks", "git", "--log-opts=origin/main..HEAD", "--no-banner", "--redact"]
    ]
    assert run("invariant-tests") == [
        [*fw.UV_RUN, "pytest", *fw.INVARIANT_TESTS, *pytest_report("invariant-tests")]
    ]
    assert run("actionlint") == [[*fw.UV_RUN, "actionlint"]]

    assert run("ruff") == [[*fw.UV_RUN, "ruff", "check", "."]]
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert run("ruff") == [[*fw.UV_RUN, "ruff", "check", ".", "--output-format=github"]]
    assert run("private-imports") == [[*private, "--output-format=github"]]
    monkeypatch.delenv("GITHUB_ACTIONS")

    scripts = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))["scripts"]
    assert run("tsc") == [["npm", "run", "typecheck"]] and "typecheck" in scripts
    assert run("eslint") == [["npm", "run", "lint"]] and "lint" in scripts
    assert run("vitest") == [["npx", *shlex.split(scripts["test:js"]), *VITEST_REPORT]]

    for shard, selection in SHARD_SELECTIONS.items():
        (sweep,) = run("pytest", "--shard", shard, "--", *CI_UNIT_EXEC_FLAGS)
        assert after_bound(sweep) == [
            *fw.UV_RUN,
            "pytest",
            *selection,
            *SWEEP_MARKER,
            *CI_UNIT_EXEC_FLAGS,
            *fw.UNIT_SELECTION.dist,
            *pytest_report("pytest"),
        ]
    (pty,) = run("pytest-pty", "--", "-v", "--tb=short")
    assert after_bound(pty) == [
        *fw.UV_RUN,
        "pytest",
        "tests/pty/",
        "-m",
        "pty",
        "-v",
        "--tb=short",
        *pytest_report("pytest-pty"),
    ]
    (wallclock,) = run("pytest-wallclock")
    assert after_bound(wallclock) == [
        *fw.UV_RUN,
        *("pytest", "tests/integration", "-m", "wallclock and dockerbuild"),
        *pytest_report("pytest-wallclock"),
    ]
    (wallclock_unit,) = run("pytest-wallclock-unit")
    marked = fw.wallclock_unit_files()
    assert "tests/scripts/test_run_bounded.py" in marked, marked
    assert after_bound(wallclock_unit) == [
        *fw.UV_RUN,
        "pytest",
        *marked,
        *("-m", "wallclock and not dockerbuild"),
        *pytest_report("pytest-wallclock-unit"),
    ]
    assert run("live-ca") == [[*fw.UV_RUN, "python", "scripts/va/live_ca/gate.py", "--pva"]]

    assert run("docs") == [[*fw.UV_RUN, "make", "html", "SPHINXOPTS=-W --keep-going"]]
    assert run("linkcheck") == [[*fw.UV_RUN, "make", "linkcheck"]]
    assert [c.id for c in check.CHECKS if c.workdir] == ["docs", "linkcheck"]
    assert BY_ID["linkcheck"].workdir == BY_ID["docs"].workdir
    assert (REPO_ROOT / BY_ID["docs"].workdir / "Makefile").is_file()
    assert (REPO_ROOT / fw.DOCS_HTML).parent.parent == REPO_ROOT / BY_ID["docs"].workdir

    lean, pyaml = "{scratch}/lean/bin/python", "{scratch}/pyaml/bin/python"
    optimizer = "{scratch}/optimizer/bin/python"
    facility = "{scratch}/facility/bin/python"
    assert run("package") == [
        ["uv", "build"],
        ["uvx", "twine", "check", "dist/*"],
        ["uv", "build", "--package", "osprey-connectors"],
        ["uv", "venv", "{scratch}/lean", "--python", "3.11"],
        ["uv", "pip", "install", "--python", lean, "dist/osprey_connectors-*.whl"],
        [lean, "-I", fw.LEAN_IMPORT_WALK, "connectors"],
        ["uv", "build", "--package", "osprey-optimizer"],
        ["uv", "venv", "{scratch}/optimizer", "--python", "3.11"],
        [
            *("uv", "pip", "install", "--python", optimizer, "dist/osprey_connectors-*.whl"),
            "dist/osprey_optimizer-*.whl",
        ],
        [optimizer, "-c", fw.OPTIMIZER_BASE_PROBE],
        ["uv", "build", "--package", "osprey-facility"],
        ["uvx", "twine", "check", "dist/osprey_facility-*.tar.gz", "dist/osprey_facility-*.whl"],
        ["uv", "venv", "{scratch}/facility", "--python", "3.11"],
        [
            *("uv", "pip", "install", "--python", facility, "--find-links", "dist"),
            *("dist/osprey_connectors-*.whl", "dist/osprey_facility-*.whl"),
            "osprey-facility[mml]",
        ],
        [facility, "-I", fw.LEAN_IMPORT_WALK, "facility"],
        [facility, "-I", "-c", fw.FACILITY_VERSION_PROBE],
        ["uv", "build", "--package", "pyaml-cs-osprey"],
        ["uv", "venv", "{scratch}/pyaml", "--python", "3.11"],
        [
            *("uv", "pip", "install", "--python", pyaml, "dist/osprey_framework-*.whl"),
            "dist/osprey_connectors-*.whl",
            *("dist/osprey_facility-*.whl", "dist/pyaml_cs_osprey-*.whl"),
        ],
        [pyaml, "-c", fw.PYAML_WHEEL_PROBE],
    ]


# A wall-clock budget is timed by one of two serial checks, placed by the image
# marker: the image-free budgets collect only the files a scan of the tree
# finds, not the whole tree, and the image-bound ones are timed where the image
# is built. A scan can miss a marker applied out of sight, so the root conftest
# stops any run that collects a marked test the scan places in the wrong check,
# and the scanned files are held to hold a marked test each.

wallclock_files = _wallclock_files


def test_the_wallclock_scan_reads_each_way_a_file_applies_the_marker() -> None:
    def read(source: bytes) -> bool:
        # The marker is filled in here, so this file is no carrier to the scans
        # that read the tree.
        mark = b"pytest.mark." + wallclock_files.MARKER.encode()
        return wallclock_files.MARK_RE.search(source.replace(b"MARK", mark)) is not None

    assert read(b"@MARK\ndef test_x(): ...\n")
    assert read(b"    @MARK\n    def test_x(self): ...\n")
    assert read(b"pytestmark = MARK\n")
    assert read(b"pytestmark = [pytest.mark.slow, MARK]\n")
    assert read(b"pytestmark = [\n    pytest.mark.slow,\n    MARK,\n]\n")
    # Spelled in a string or a comment, the marker applies to nothing.
    assert not read(b'src = "pytestmark = [MARK]"\n')
    assert not read(b"# carries @MARK elsewhere\n")
    assert not read(b"@MARK_free\n")


def test_the_wallclock_scan_finds_exactly_the_files_that_mark_a_test() -> None:
    """Each file the scan names holds a test pytest gives the marker. Collected
    by the check's own selection, alone, so it costs the scanned files only.
    ``-qq`` against addopts' ``-v`` prints one node id per line."""
    marked = fw.wallclock_unit_files()
    assert marked, "the scan finds no wallclock file; the marker or the scan is gone"
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-qq", "-p", "no:cacheprovider"]
        + [*marked, "-m", wallclock_files.IMAGE_FREE],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    selected = {line.split("::", 1)[0] for line in out.stdout.splitlines() if "::" in line}
    assert selected == set(marked)


def test_the_wallclock_scan_places_each_file_by_the_image_marker(tmp_path: Path) -> None:
    """A budget's directory does not place it, its image marker does: a marked
    file under the image check's root is named for the image-free check unless
    it carries the image marker."""
    # Spelled through the module's names, so this file is no carrier to the
    # scans that read the tree.
    mark, image = (
        f"pytest.mark.{m}" for m in (wallclock_files.MARKER, wallclock_files.IMAGE_MARKER)
    )
    where = tmp_path / wallclock_files.IMAGE_ROOT
    where.mkdir(parents=True)
    (where / "test_free.py").write_text(f"@{mark}\ndef test_x(): ...\n")
    (where / "test_bound.py").write_text(f"pytestmark = [{image}]\n@{mark}\ndef test_x(): ...\n")
    assert wallclock_files.marked_files(root=tmp_path, roots=("tests/",)) == [
        f"{wallclock_files.IMAGE_ROOT}/test_free.py"
    ]


def _item(path: Path, marked: bool, image_bound: bool = False) -> Any:
    marks = {
        wallclock_files.MARKER: marked,
        wallclock_files.IMAGE_MARKER: image_bound,
    }

    class Item:
        keywords: dict[str, object] = {}

        def __init__(self) -> None:
            self.path = path

        def get_closest_marker(self, name: str) -> object:
            return getattr(pytest.mark, name).mark if marks.get(name) else None

    return Item()


@pytest.fixture()
def root_conftest(pytestconfig: pytest.Config) -> Any:
    """The root conftest pytest loaded, taken from the plugin manager rather
    than imported: an import here would be a second copy of its module."""
    path = REPO_ROOT / "tests" / "conftest.py"
    (plugin,) = [
        p
        for p in pytestconfig.pluginmanager.get_plugins()
        if getattr(p, "__file__", None) == str(path)
    ]
    return plugin


def test_a_run_stops_on_a_marked_test_the_wallclock_scan_misses(root_conftest: Any) -> None:
    """The root conftest's collection hook reads the marks pytest applied,
    before ``-m`` deselects them, so the sweep that hands the marker away is
    where a marker applied out of the scan's sight is caught."""
    carrier = REPO_ROOT / "tests/scripts/test_run_bounded.py"
    root_conftest.pytest_collection_modifyitems_wallclock_guard(
        [_item(carrier, True), _item(CI_YML, False)]
    )


def test_a_run_stops_on_a_marked_test_the_wallclock_scan_misses__mutation_marks_out_of_sight(
    root_conftest: Any,
) -> None:
    unscanned = Path(__file__).resolve()
    assert not wallclock_files.carries_marker(unscanned), "this file carries it; stale"
    with pytest.raises(pytest.UsageError, match=r"tests/scripts/test_check\.py holds a wallclock"):
        root_conftest.pytest_collection_modifyitems_wallclock_guard([_item(unscanned, True)])


def test_a_run_stops_on_a_marked_test__an_image_free_integration_budget_is_scanned(
    root_conftest: Any,
) -> None:
    """A marked image-free file under the image check's root is one the scan
    names, so the guard passes it; a marked path outside the sweep's roots is
    not the guard's to hold."""
    image_free = REPO_ROOT / "tests/integration/test_suite_exit_bound.py"
    elsewhere = REPO_ROOT / "scripts/check.py"
    root_conftest.pytest_collection_modifyitems_wallclock_guard(
        [_item(image_free, True), _item(elsewhere, True)]
    )


def test_a_run_stops_on_a_marked_test__an_image_bound_budget_where_the_image_check_looks(
    root_conftest: Any,
) -> None:
    sidecar = REPO_ROOT / "tests/integration/test_qmd_okf_search_sidecar.py"
    root_conftest.pytest_collection_modifyitems_wallclock_guard(
        [_item(sidecar, True, image_bound=True)]
    )


def test_a_run_stops_on_a_marked_test__mutation_image_marker_out_of_sight(
    root_conftest: Any,
) -> None:
    """A file the scan reads as image-free goes to the image-free check, which
    does not build the image; a test pytest marks image-bound in it stops the run."""
    named = REPO_ROOT / "tests/integration/test_suite_exit_bound.py"
    assert wallclock_files.image_free(named), "the scan no longer names this file; stale"
    with pytest.raises(
        pytest.UsageError,
        match=r"test_suite_exit_bound\.py holds a wallclock test pytest marks dockerbuild out of",
    ):
        root_conftest.pytest_collection_modifyitems_wallclock_guard(
            [_item(named, True, image_bound=True)]
        )


def test_a_run_stops_on_a_marked_test__mutation_image_bound_outside_the_image_root(
    root_conftest: Any,
) -> None:
    """The image check collects its root alone, so an image-bound budget
    anywhere else is timed by neither check."""
    elsewhere = REPO_ROOT / "tests/scripts/test_run_bounded.py"
    with pytest.raises(
        pytest.UsageError,
        match=r"test_run_bounded\.py holds a wallclock test marked dockerbuild outside tests/integration/",
    ):
        root_conftest.pytest_collection_modifyitems_wallclock_guard(
            [_item(elsewhere, True, image_bound=True)]
        )


def test_a_run_stops_on_a_marked_test__mutation_a_file_mixes_image_free_and_bound(
    root_conftest: Any,
) -> None:
    """A file that carries the image marker is left to the image check, which
    deselects its image-free tests: the run stops on the mix."""
    sidecar = REPO_ROOT / "tests/integration/test_qmd_okf_search_sidecar.py"
    with pytest.raises(
        pytest.UsageError, match=r"test_qmd_okf_search_sidecar\.py mixes wallclock tests"
    ):
        root_conftest.pytest_collection_modifyitems_wallclock_guard(
            [_item(sidecar, True, image_bound=True), _item(sidecar, True)]
        )


def test_a_run_stops_on_a_marked_test__every_sweep_root_is_held(root_conftest: Any) -> None:
    """The connectors suite is a sweep root, so a marker applied there out of
    the scan's sight stops the run as one under ``tests/`` does."""
    unscanned = REPO_ROOT / "packages/osprey-connectors/tests/conftest.py"
    with pytest.raises(pytest.UsageError, match=r"osprey-connectors/tests/conftest\.py holds"):
        root_conftest.pytest_collection_modifyitems_wallclock_guard([_item(unscanned, True)])


def test_the_wallclock_scan_covers_every_root_the_sweep_collects() -> None:
    """One statement of the sweep's roots: a budget marked under any of them is
    timed alone, and a change under any of them chooses the check that times it."""
    roots = {root.rstrip("/") for root in fw.UNIT_SELECTION.roots}
    assert set(wallclock_files.sweep_roots()) == roots
    marked = fw.wallclock_unit_files()
    # A root whose source carries the marker is one the scan finds a budget in;
    # a root with no budget yet (the facility suite) has nothing to find. The
    # mark is spelled in pieces so this module does not carry it itself.
    mark = "pytest.mark." + "wallclock"
    carrying = {
        root
        for root in roots
        if any(
            mark in path.read_text(encoding="utf-8")
            for path in (REPO_ROOT / root).rglob("test_*.py")
        )
    }
    assert {"tests", "packages/osprey-connectors/tests"} <= carrying, carrying
    assert {root for root in roots if any(f.startswith(f"{root}/") for f in marked)} == carrying
    scope = BY_ID["pytest-wallclock-unit"].scope
    for root in roots:
        assert kit.touches([f"{root}/x/test_new.py"], scope), (root, scope)


def _timing_check_argv(check_id: str) -> list[str]:
    """What *check_id* hands pytest, without its bound and its report flags."""
    (argv,) = check.resolve(["run", check_id])
    words = after_bound(argv)
    report = pytest_report(check_id)
    assert words[: len(fw.UV_RUN) + 1] == [*fw.UV_RUN, "pytest"], words
    assert words[-len(report) :] == report, words
    return words[len(fw.UV_RUN) + 1 : -len(report)]


def _marker_expression(argv: list[str]) -> str:
    return argv[argv.index("-m") + 1]


def test_the_two_timing_checks_select_complementary_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The image check selects ``X and I``, the image-free check ``X and not I``,
    so no marked test is selected by both and none by neither."""
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    image = _marker_expression(_timing_check_argv("pytest-wallclock"))
    unit = _marker_expression(_timing_check_argv("pytest-wallclock-unit"))
    assert image == f"{wallclock_files.MARKER} and {wallclock_files.IMAGE_MARKER}"
    assert unit == f"{wallclock_files.MARKER} and not {wallclock_files.IMAGE_MARKER}"
    assert BY_ID["pytest-wallclock"].argv[-1] == image


def _collected_node_ids(argv: list[str]) -> set[str]:
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-qq", "-p", "no:cacheprovider", *argv],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode in (0, 5), out.stdout + out.stderr
    return {line for line in out.stdout.splitlines() if "::" in line}


def test_every_wallclock_test_is_in_exactly_one_timing_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each marked test the two checks' paths collect is selected by exactly one
    of them, run as the checks resolve, and the image check's tests lie under
    its root. ``-qq`` against addopts' ``-v`` prints one node id per line."""
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    image = _timing_check_argv("pytest-wallclock")
    unit = _timing_check_argv("pytest-wallclock-unit")
    every = _collected_node_ids(
        [wallclock_files.IMAGE_ROOT, *fw.wallclock_unit_files(), "-m", wallclock_files.MARKER]
    )
    by_image, by_unit = _collected_node_ids(image), _collected_node_ids(unit)
    assert by_image and by_unit, (by_image, by_unit)
    assert not by_image & by_unit, by_image & by_unit
    assert by_image | by_unit == every, every ^ (by_image | by_unit)
    assert all(node.startswith(f"{wallclock_files.IMAGE_ROOT}/") for node in by_image), by_image


def test_the_wallclock_guard_is_a_collection_hook_pytest_calls(
    pytestconfig: pytest.Config, root_conftest: Any
) -> None:
    """The guard has a name of its own, so it is wired by ``specname``; without
    it pytest would never call the guard and the tests above would still pass."""
    hook = pytestconfig.pluginmanager.hook.pytest_collection_modifyitems
    called = [impl.function for impl in hook.get_hookimpls() if impl.plugin is root_conftest]
    assert root_conftest.pytest_collection_modifyitems_wallclock_guard in called, called
    assert root_conftest.pytest_collection_modifyitems in called, called


def test_a_dropped_ignore_changes_the_sweep() -> None:
    kept = fw.UNIT_SELECTION.ignores[:-1]
    narrowed = dataclasses.replace(fw.UNIT_SELECTION, ignores=kept)
    rest = SHARD_SELECTIONS["rest-b"]
    assert fw.unit_argv("full", shard="rest-b") == [*rest, *SWEEP_MARKER]
    assert fw.unit_argv("full", shard="rest-b", unit=narrowed) == [*rest[:-1], *SWEEP_MARKER]


def test_the_shards_cover_the_sweep_roots_exactly_once() -> None:
    unit = fw.UNIT_SELECTION
    tops = sorted(
        {path.as_posix() for path in (REPO_ROOT / "tests").iterdir() if path.is_dir()}
        | {(REPO_ROOT / "packages/osprey-connectors/tests").as_posix()}
        | {(REPO_ROOT / "packages/osprey-facility/tests").as_posix()}
        | {(REPO_ROOT / "packages/osprey-panels/tests").as_posix()}
        | {(REPO_ROOT / "packages/osprey-pyorbit/tests").as_posix()}
        | {(REPO_ROOT / "packages/osprey-dt4acc/tests").as_posix()}
    )

    def owners(top: str) -> list[str]:
        relative = Path(top).relative_to(REPO_ROOT).as_posix()
        return [
            name
            for name, (paths, ignores) in unit.shards.items()
            if any(relative == p.rstrip("/") or relative.startswith(p) for p in paths)
            and not any(
                relative == i or relative.startswith(i + "/") or fnmatch.fnmatch(relative, i)
                for i in ignores
            )
        ]

    # A directory two shards split by file name holds each of its test files once.
    split = {top for top in tops if len(owners(top)) > 1}
    files = [
        path.as_posix()
        for top in split
        for path in Path(top).rglob("test_*.py")
        if "__pycache__" not in path.parts
    ]
    assert "tests/cli" in {Path(top).relative_to(REPO_ROOT).as_posix() for top in split}
    assert {
        path: owners(path) for path in [*files, *(set(tops) - split)] if len(owners(path)) != 1
    } == {}
    assert fw.unit_argv("full") == [*unit.roots, *SWEEP_IGNORES, *SWEEP_MARKER]


def test_the_shards_cover_the_sweep_roots__mutation_drops_an_ignore() -> None:
    unit = fw.UNIT_SELECTION
    paths, ignores = unit.shards["rest-b"]
    assert "tests/cli" in ignores
    kept = tuple(i for i in ignores if i != "tests/cli")
    shards = {**unit.shards, "rest-b": (paths, kept)}
    narrowed = dataclasses.replace(unit, shards=shards)
    selection = fw.unit_argv("full", shard="rest-b", unit=narrowed)
    assert "--ignore=tests/cli" not in selection


#: Files the macOS subset must run, whole or in part, with what each exercises
#: that ubuntu cannot answer for. Not the whole list: the slow ones a later
#: cut is most likely to reach for.
MACOS_KEEPS = {
    "tests/test_offline_build_env.py": "the one real venv install (arm64 wheels)",
    "tests/connectors/ipc/test_pool.py": "child spawn, SIGKILL and replace",
    "tests/connectors/ipc/test_host_child.py": "the getppid watchdog written for macOS",
    "tests/mcp_server/test_switch_lifecycle.py": "real connector-host children",
    "tests/mcp_server/test_sandbox_guard_characterization.py": "TMPDIR and /private/var",
    "tests/services/python_executor/test_secret_zone_guard.py": "case-insensitive APFS",
    "tests/hooks/test_approval_hook.py": "symlink, hard link and FIFO matrix",
    "tests/interfaces/web_terminal/test_supervised_child.py": "process groups, held socket",
    "tests/interfaces/web_terminal/test_jupyter_sidecar.py": "killpg and parent death",
    "tests/deployment/test_compose_generator.py": "setgid directories, O_NOFOLLOW",
    "tests/facility/test_check_a.py": "pyAT against fixed MATLAB references",
    "tests/connectors/test_epics_ca_softioc.py": "native EPICS libraries",
    "tests/agent_runner/test_unrendered_mcp_servers.py": "the native claude binary",
    "tests/scripts/test_run_bounded.py": "killpg and signal forwarding",
    "tests/cli/test_web_cmd.py": "real socket binds",
    "tests/cli/test_build_swap.py": "os.replace directory swap, SIGKILL mid-render",
}


def test_the_macos_subset_runs_its_list_alone() -> None:
    unit = fw.UNIT_SELECTION
    assert fw.unit_argv("full", shard="macos") == [
        *unit.subsets["macos"],
        *SWEEP_IGNORES,
        *SWEEP_MARKER,
    ]
    # A path would replace the list, not narrow it.
    with pytest.raises(ValueError, match="takes no paths"):
        fw.unit_argv("full", ["tests/cli"], shard="macos")


#: The function and class names pytest collects, as pyproject declares them.
COLLECTED = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"][
    "pytest"
]["ini_options"]


def _collects(option: str, name: str) -> bool:
    return any(name.startswith(p) or fnmatch.fnmatchcase(name, p) for p in COLLECTED[option])


def _tests(source: str) -> dict[str, ast.AST]:
    """Every test function, class and method pytest collects from a module, by
    the name its node ID spells."""
    tests: dict[str, ast.AST] = {}

    def walk(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                if _collects("python_functions", node.name):
                    tests[prefix + node.name] = node
            elif isinstance(node, ast.ClassDef) and _collects("python_classes", node.name):
                tests[prefix + node.name] = node
                walk(node.body, f"{prefix}{node.name}::")

    walk(ast.parse(source).body, "")
    return tests


def _unresolved(entries: Sequence[str], unit: Any = fw.UNIT_SELECTION) -> list[str]:
    """The entries that name no collected test file under the roots, or a test it
    does not hold."""
    swept = {path for path, _lane in unit.ignores}
    roots = tuple(root.rstrip("/") + "/" for root in unit.roots)
    missing = []
    for entry in entries:
        path, _, name = entry.partition("::")
        file = REPO_ROOT / path
        if (
            not path.startswith(roots)
            or not file.is_file()
            or not fw._is_pytest_file(file.name)
            or fw._hosted_outside_sweep(path)
            or path in swept
            or (name and name not in _tests(file.read_text(encoding="utf-8")))
        ):
            missing.append(entry)
    return missing


def _parents(entry: str) -> list[str]:
    """The file and classes whose selection selects *entry*."""
    parts = entry.split("::")
    return ["::".join(parts[:i]) for i in range(1, len(parts))]


def _covered_twice(entries: Sequence[str]) -> list[str]:
    """The entries another entry already selects: a file's or a class's own tests."""
    listed = set(entries)
    return [entry for entry in entries if listed.intersection(_parents(entry))]


def test_the_macos_subset_names_tests_that_exist() -> None:
    # pytest refuses a node ID it cannot find, but only once the cell runs on
    # macOS; a file or class and its own tests both listed would run them twice.
    listed = fw.UNIT_SELECTION.subsets["macos"]
    assert len(set(listed)) == len(listed)
    assert [e for e in listed if "[" in e] == []
    assert _covered_twice(listed) == []
    assert _unresolved(listed) == []


def test_the_macos_subset_names_tests_that_exist__mutation_renames_a_test() -> None:
    pool = "tests/connectors/ipc/test_pool.py"
    unit = fw.UNIT_SELECTION
    entries = (pool, f"{pool}::test_no_such_test", f"{pool}::spawns", "tests/test_no_such_file.py")
    assert _unresolved(entries) == list(entries[1:])
    connectors = (
        "packages/osprey-connectors/tests/osprey_connectors_tests/test_write_authorization.py"
    )
    assert _unresolved((connectors,)) == []
    assert _unresolved((connectors,), dataclasses.replace(unit, roots=("tests/",))) == [connectors]
    stores = (
        "tests/stores/test_artifact_two_file_entries.py::TestOutsideStoreDirectoryIsNeverUnlinked"
    )
    method = f"{stores}::test_symlinked_companion_escaping_the_store_survives"
    assert _covered_twice((stores, method, pool, f"{pool}::test_x")) == [method, f"{pool}::test_x"]


def _dropped_keeps(unit: Any) -> dict[str, str]:
    """The keeps the macOS selection of *unit* runs no test of, with why each matters."""
    paths = {entry.partition("::")[0] for entry in fw.unit_argv("full", shard="macos", unit=unit)}
    return {p: why for p, why in MACOS_KEEPS.items() if p not in paths}


def test_the_macos_subset_keeps_what_macos_can_answer() -> None:
    assert [p for p in MACOS_KEEPS if not (REPO_ROOT / p).is_file()] == []
    assert _dropped_keeps(fw.UNIT_SELECTION) == {}


def test_the_macos_subset_keeps_what_macos_can_answer__mutation_drops_a_keep() -> None:
    unit = fw.UNIT_SELECTION
    pool = "tests/connectors/ipc/test_pool.py"
    kept = tuple(e for e in unit.subsets["macos"] if e.partition("::")[0] != pool)
    narrowed = dataclasses.replace(unit, subsets={"macos": kept})
    assert _dropped_keeps(narrowed) == {pool: MACOS_KEEPS[pool]}


#: The platform's name for macOS, outside the guard's comparisons so it does not match itself.
DARWIN = frozenset({"darwin"})


def _darwin_branches(source: str | ast.AST) -> list[int]:
    """The lines where *source* compares a value to darwin: a skip unless or
    except on macOS, or a branch macOS alone takes. Matched in the syntax
    tree, so faking the platform (an assignment, a parametrized value) or a
    comment that names it is not a branch."""

    def darwin(node: ast.AST) -> bool:
        return any(
            isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.lower() in DARWIN
            for n in ast.walk(node)
        )

    tree = ast.parse(source) if isinstance(source, str) else source
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if (isinstance(node, ast.Compare) and darwin(node))
        or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "startswith"
            and any(darwin(arg) for arg in node.args)
        )
    )


def _darwin_unlisted(path: str, source: str, listed: Sequence[str]) -> list[str]:
    """What of the test file at *path* branches on darwin and *listed* leaves out:
    the file, when no entry names it; else each test whose body or decorators,
    or whose class's decorators, compare to darwin and no entry selects."""
    entries = set(listed)
    if path in entries:
        return []
    if not any(entry.partition("::")[0] == path for entry in entries):
        return [path] if _darwin_branches(source) else []
    tests = _tests(source)
    marked = [
        f"{name}::"
        for name, node in tests.items()
        if isinstance(node, ast.ClassDef) and any(map(_darwin_branches, node.decorator_list))
    ]
    darwin = [
        name
        for name, node in tests.items()
        if not isinstance(node, ast.ClassDef)
        and (_darwin_branches(node) or name.startswith(tuple(marked)))
    ]
    node_ids = (f"{path}::{name}" for name in darwin)
    return [n for n in node_ids if n not in entries and not entries.intersection(_parents(n))]


def test_a_test_file_that_branches_on_darwin_is_in_the_macos_subset() -> None:
    # Ubuntu never takes a darwin branch, so a test's outcome there says
    # nothing about it; off the list, nothing would run it.
    unit = fw.UNIT_SELECTION
    listed = unit.subsets["macos"]
    unlisted = []
    for root in unit.roots:
        for file in sorted((REPO_ROOT / root).rglob("*.py")):
            path = file.relative_to(REPO_ROOT).as_posix()
            if fw._is_pytest_file(file.name) and not fw._hosted_outside_sweep(path):
                unlisted += _darwin_unlisted(path, file.read_text("utf-8"), listed)
    assert unlisted == []


def test_a_test_file_that_branches_on_darwin__mutation_skips_unless_darwin() -> None:
    source = (
        "import platform, sys\n"
        "@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS only')\n"
        "def test_a(): ...\n"
        "def test_b():\n"
        "    if platform.system() == 'Darwin': ...\n"
        "    assert sys.platform.startswith('darwin')\n"
    )
    assert _darwin_branches(source) == [2, 5, 6]
    faked = (
        "# sys.platform == 'darwin' is not read here\n"
        "def test_c(monkeypatch):\n"
        "    monkeypatch.setattr(sys, 'platform', 'darwin')\n"
        "    mock_sys.platform = 'darwin'\n"
    )
    assert _darwin_branches(faked) == []


def test_a_test_file_that_branches_on_darwin__mutation_adds_a_darwin_test() -> None:
    listed = fw.UNIT_SELECTION.subsets["macos"]
    worker = "tests/imaging/test_render_worker.py"
    source = (REPO_ROOT / worker).read_text("utf-8")
    added = "\ndef test_added():\n    if sys.platform == 'darwin': ...\n"
    assert _darwin_unlisted(worker, source, listed) == []
    assert _darwin_unlisted(worker, source + added, listed) == [f"{worker}::test_added"]
    path = "tests/test_x.py"
    source = (
        "@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS only')\n"
        "class TestK:\n"
        "    def test_k(self): ...\n"
        "class TestL:\n"
        "    def test_l(self):\n"
        "        if sys.platform == 'darwin': ...\n"
        "def _helper():\n"
        "    if sys.platform == 'darwin': ...\n"
    )
    assert _darwin_unlisted(path, source, (f"{path}::TestL",)) == [f"{path}::TestK::test_k"]
    assert _darwin_unlisted(path, source, (f"{path}::TestK::test_k", f"{path}::TestL")) == []
    assert _darwin_unlisted(path, source, (path,)) == []
    assert _darwin_unlisted(path, source, ()) == [path]


def test_the_tiers_bound_their_pytest_runs() -> None:
    def bounds(tier: str) -> list[str]:
        script = "scripts/run_bounded.py"
        return [argv[argv.index(script) + 1] for argv in check.resolve([tier]) if script in argv]

    assert bounds("quick") == ["1800", "1800"]
    assert bounds("full") == ["5400", "600", "900", "900", "900", "600", "600", "600", "1800"]


def test_both_tiers_deselect_the_canopy_contract() -> None:
    for tier in check.TIERS:
        (sweep,) = [argv for argv in check.resolve([tier]) if "--dist" in argv]
        marker = sweep[sweep.index("-m") + 1]
        assert canopy_contract.deselects_canopy(marker), marker
    assert "not slow" in fw.UNIT_SELECTION.quick_marker
    assert "not slow" not in fw.UNIT_SELECTION.marker


# ---------------------------------------------------------------------------
# Selection

FILES = [
    WT + "settings.js",
    TW + "settings.test.mjs",
    WT + "toast.js",
    "src/osprey/interfaces/health/static/js/dashboard.js",
    "src/osprey/interfaces/design_system/static/js/tokens.js",
    "src/osprey/cli/__init__.py",
    "src/osprey/cli/main.py",
    "src/osprey/cli/templates/help.txt",
    "tests/cli/test_main.py",
    "src/osprey/lonely/__init__.py",
    "src/osprey/lonely/thing.py",
    "src/osprey/cli/sub/__init__.py",
    "src/osprey/cli/sub/thing.py",
    "src/osprey/cli/bundled/pyproject.toml",
    "src/osprey/cli/bundled/bundled/__init__.py",
    "src/osprey/cli/bundled/bundled/server.py",
    "tests/scripts/test_scenario_plots.py",
]


def selected(tier: str, *paths: str, named: tuple[str, ...] = ()) -> dict[str, Any]:
    return check.select(tier, list(paths), named, FILES).selections


#: The JavaScript module-to-test mapping arrives with the JS module splits;
#: until then Vitest cannot be narrowed and these cases have nothing to read.
needs_mapping = pytest.mark.skipif(
    not (REPO_ROOT / fw.GUARD_MODULE).is_file(),
    reason=f"{fw.GUARD_MODULE} is not in this tree",
)


def test_without_the_mapping_any_javascript_change_widens_vitest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    assert fw._guard() is None
    got = selected("quick", WT + "settings.js")
    assert got["vitest"].state == check.WHOLE
    assert selected("quick", "src/osprey/cli/main.py")["vitest"].state == check.NOT_TOUCHED
    assert selected("quick", "package.json")["vitest"].state == check.WHOLE


def test_without_the_mapping__mutation_a_python_change_reaches_vitest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    monkeypatch.setattr(fw, "JS_SUFFIXES", (".js", ".mjs", ".cjs", ".py"))
    assert selected("quick", "src/osprey/cli/main.py")["vitest"].state == check.WHOLE


def test_without_a_range_the_tier_runs_whole() -> None:
    plan = check.select("quick", None)
    assert set(plan.selections) == {c.id for c in check.CHECKS if "quick" in c.tiers}
    assert {s.state for s in plan.selections.values()} == {check.WHOLE}
    assert plan.lanes == ()
    assert check.select("full", None).lanes == tuple(lane.id for lane in check.LANES)


@needs_mapping
def test_a_module_selects_its_own_test() -> None:
    got = selected("quick", WT + "settings.js")
    assert got["vitest"] == check.Selection(check.PATHS, (TW + "settings.test.mjs",))
    assert got["tsc"].state == got["eslint"].state == check.WHOLE
    assert got["pytest"].state == got["mypy"].state == check.NOT_TOUCHED


@needs_mapping
def test_a_module_without_a_test_widens_to_its_interface() -> None:
    assert selected("quick", WT + "toast.js")["vitest"] == check.Selection(check.PATHS, (TW,))


def test_a_module_in_an_interface_without_tests_widens_to_every_test() -> None:
    dashboard = "src/osprey/interfaces/health/static/js/dashboard.js"
    assert selected("quick", dashboard)["vitest"].state == check.WHOLE


@pytest.mark.parametrize(
    ("path", "tool"),
    [
        # A shared JavaScript input widens vitest to every test.
        ("vitest.config.js", "vitest"),
        ("tests/vitest.setup.mjs", "vitest"),
        ("package.json", "vitest"),
        ("package-lock.json", "vitest"),
        (TW + "panel-labels-fixture.mjs", "vitest"),
        ("src/osprey/interfaces/design_system/static/js/tokens.js", "vitest"),
        (WT + "vendor/xterm.js", "vitest"),
        # What the mapping cannot place widens pytest to the sweep.
        ("tests/conftest.py", "pytest"),
        ("tests/_shared_contract.py", "pytest"),
        ("src/osprey/lonely/thing.py", "pytest"),
        ("src/osprey/__init__.py", "pytest"),
        ("packages/osprey-connectors/src/osprey_connectors/errors.py", "pytest"),
        ("pyproject.toml", "pytest"),
        ("uv.lock", "pytest"),
        # A script without a mirror widens pytest too.
        ("scripts/_tier_db_common.py", "pytest"),
    ],
)
def test_a_path_the_mapping_cannot_place_widens_its_tool_to_every_test(
    path: str, tool: str
) -> None:
    assert selected("quick", path)[tool].state == check.WHOLE


@needs_mapping
def test_a_changed_vitest_file_runs_itself() -> None:
    got = selected("quick", TW + "new.test.mjs", WT + "settings.js")
    assert got["vitest"].paths == (TW + "new.test.mjs", TW + "settings.test.mjs")


@needs_mapping
def test_a_same_named_test_in_another_directory_is_not_selected() -> None:
    files = [WT + "utils.js", TW + "scaffold/utils.test.mjs"]
    selections = check.select("quick", [WT + "utils.js"], (), files).selections
    assert selections["vitest"] == check.Selection(check.PATHS, (TW,))


def test_a_changed_pytest_file_runs_itself() -> None:
    got = selected("quick", "tests/cli/test_main.py")
    assert got["pytest"] == check.Selection(check.PATHS, ("tests/cli/test_main.py",))
    assert got["mypy"].state == check.WHOLE
    assert got["vitest"].state == got["tsc"].state == check.NOT_TOUCHED


def test_a_source_file_selects_its_mirrored_tests() -> None:
    for path in ("src/osprey/cli/main.py", "src/osprey/cli/templates/help.txt"):
        assert selected("quick", path)["pytest"] == check.Selection(check.PATHS, ("tests/cli",))


def test_a_reason_does_not_change_what_a_selection_is() -> None:
    explained = check.Selection(check.WHOLE, reason="tests/conftest.py: a rule")
    assert explained == check.Selection(check.WHOLE)
    assert explained.reason == "tests/conftest.py: a rule"
    assert check.Selection(check.WHOLE).reason is None


@pytest.mark.parametrize(
    ("runner", "path", "rule"),
    [
        ("pytest", "tests/conftest.py", fw.WIDENS_ROOT_CONFTEST),
        ("pytest", "tests/__init__.py", fw.WIDENS_ROOT_PACKAGE),
        (
            "pytest",
            "packages/osprey-connectors/tests/osprey_connectors_tests/_soft_ioc.py",
            fw.WIDENS_SWEEP_HELPER,
        ),
        (
            "pytest",
            "packages/osprey-connectors/tests/osprey_connectors_tests/ipc/conftest.py",
            fw.WIDENS_SWEEP_CONFTEST,
        ),
        ("pytest", "tests/_shared_contract.py", fw.WIDENS_UNMIRRORED),
        ("pytest", "pyproject.toml", fw.WIDENS_PROJECT),
        ("pytest", "tests/fixtures/config.yml", fw.WIDENS_NO_TEST_MODULE),
        ("pytest", "tests/README.md", fw.WIDENS_UNPLACED),
        ("pytest", "src/osprey/lonely/thing.py", fw.WIDENS_NO_MIRROR),
        ("pytest", "src/osprey/cli/bundled/bundled/server.py", fw.WIDENS_BUNDLED_PROJECT),
        ("vitest", "package.json", fw.WIDENS_NO_MAPPING),
        pytest.param(
            "vitest",
            "src/osprey/interfaces/design_system/static/js/tokens.js",
            fw.WIDENS_SHARED_INTERFACE,
            marks=needs_mapping,
        ),
        pytest.param(
            "vitest",
            "src/osprey/interfaces/health/static/js/dashboard.js",
            fw.WIDENS_UNTESTED_INTERFACE,
            marks=needs_mapping,
        ),
        pytest.param("vitest", "vitest.config.js", fw.WIDENS_WIDE_INPUT, marks=needs_mapping),
    ],
)
def test_every_widening_names_its_path_and_rule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runner: str, path: str, rule: str
) -> None:
    if rule == fw.WIDENS_NO_MAPPING:
        monkeypatch.setattr(kit, "ROOT", tmp_path)
    got = selected("quick", "src/osprey/cli/main.py", path, WT + "settings.js")[runner]
    assert got.state == check.WHOLE
    assert got.reason == f"{path}: {rule}"


def test_the_first_widening_path_is_the_one_named() -> None:
    got = selected("quick", "src/osprey/cli/main.py", "uv.lock", "pyproject.toml")["pytest"]
    assert got.reason == f"uv.lock: {fw.WIDENS_PROJECT}"


@pytest.mark.parametrize(
    "path",
    [
        "packages/osprey-connectors/changelog.d/x.added.md",
        "packages/osprey-connectors/CHANGELOG.md",
        "changelog.d/x.fixed.md",
        "CHANGELOG.md",
    ],
)
def test_a_changelog_fragment_or_changelog_places_no_pytest_test(path: str) -> None:
    assert selected("quick", path)["pytest"].state == check.NOT_TOUCHED


def test_every_changelog_tree_places_no_pytest_test() -> None:
    tool = fw._changelog_fragments()
    for tree in tool.TREES:
        fragment = f"{tree.prefix}{tool.FRAGMENT_DIR}/x.added.md"
        changelog = f"{tree.prefix}{tool.CHANGELOG}"
        for path in (fragment, changelog):
            assert selected("quick", path)["pytest"].state == check.NOT_TOUCHED, path


def test_no_selector_widens_without_a_reason() -> None:
    import inspect

    for selector in (fw._select_pytest, fw._select_vitest, fw._conftest_selection):
        assert "Selection(WHOLE)" not in inspect.getsource(selector), selector.__name__


def _tree(root: Path, files: dict[str, str]) -> list[str]:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return sorted(files)


FIXTURE = "import pytest\n\n\n@pytest.fixture\ndef thing():\n    return 1\n"


def test_a_conftest_that_reaches_only_its_directory_selects_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert selected("quick", "tests/cli/conftest.py")["pytest"] == check.Selection(
        check.PATHS, ("tests/cli",)
    )
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    files = _tree(
        tmp_path,
        {
            "tests/a/conftest.py": FIXTURE,
            "tests/a/test_x.py": "from .conftest import thing\n",
            "tests/a/deep/test_y.py": "from tests.a.conftest import thing\n",
            "tests/b/test_z.py": "def test_z():\n    assert 'conftest'\n",
        },
    )
    got = fw._select_pytest(["tests/a/conftest.py"], files)
    assert got == check.Selection(check.PATHS, ("tests/a",))
    assert got.reason is None


def test_a_nested_conftest_selects_its_own_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    files = _tree(
        tmp_path,
        {
            "tests/a/test_x.py": "",
            "tests/a/b/conftest.py": FIXTURE,
            "tests/a/b/test_y.py": "",
        },
    )
    got = fw._select_pytest(["tests/a/b/conftest.py"], files)
    assert got == check.Selection(check.PATHS, ("tests/a/b",))


@pytest.mark.parametrize(
    "path", ["tests/conftest.py", "packages/osprey-connectors/tests/conftest.py"]
)
def test_a_root_conftest_widens(path: str) -> None:
    got = selected("quick", path)["pytest"]
    assert got.state == check.WHOLE
    assert got.reason == f"{path}: {fw.WIDENS_ROOT_CONFTEST}"


@pytest.mark.parametrize(
    "spelling",
    [
        "from tests.a.conftest import thing\n",
        "from tests.a import conftest\n",
        "import tests.a.conftest\n",
        "from ..a.conftest import thing\n",
    ],
)
def test_a_conftest_imported_from_outside_widens_and_names_the_importer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spelling: str
) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    files = _tree(
        tmp_path,
        {
            "tests/a/conftest.py": FIXTURE,
            "tests/a/test_x.py": "",
            "tests/b/test_y.py": spelling,
        },
    )
    got = fw._select_pytest(["tests/a/conftest.py"], files)
    assert got.state == check.WHOLE
    assert got.reason == "tests/a/conftest.py: imported by tests/b/test_y.py"


def test_a_conftest_defining_a_hook_widens(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    hook = FIXTURE + "\n\ndef pytest_addoption(parser):\n    pass\n"
    files = _tree(tmp_path, {"tests/a/conftest.py": hook, "tests/a/test_x.py": ""})
    got = fw._select_pytest(["tests/a/conftest.py"], files)
    assert got.state == check.WHOLE
    assert got.reason == ("tests/a/conftest.py: " + fw.WIDENS_HOOK.format(hook="pytest_addoption"))


@pytest.mark.parametrize("text", [None, "def broken(:\n"])
def test_an_unreadable_conftest_widens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str | None
) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    files = _tree(tmp_path, {"tests/a/test_x.py": ""})
    if text is not None:
        files += _tree(tmp_path, {"tests/a/conftest.py": text})
    got = fw._select_pytest(["tests/a/conftest.py"], files)
    assert got.state == check.WHOLE
    assert got.reason == f"tests/a/conftest.py: {fw.WIDENS_UNREADABLE}"


def test_a_conftest_in_a_directory_without_test_modules_widens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    files = _tree(tmp_path, {"tests/a/conftest.py": FIXTURE, "tests/b/test_y.py": ""})
    got = fw._select_pytest(["tests/a/conftest.py"], files)
    assert got.reason == f"tests/a/conftest.py: {fw.WIDENS_NO_TEST_MODULE}"


def test_the_shared_conftests_of_this_tree_widen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kit, "ROOT", REPO_ROOT)
    files = check.repository_files()
    for path in ("tests/mcp_server/conftest.py", "tests/hooks/conftest.py"):
        got = fw._select_pytest([path], files)
        assert got.state == check.WHOLE
        assert got.reason is not None
        assert got.reason.startswith(f"{path}: imported by ")
        importer = got.reason.removeprefix(f"{path}: imported by ")
        assert importer in files
        assert not importer.startswith(path.rsplit("/", 1)[0] + "/")


GOLDEN = "EXAMPLE_CONFIG = {}\n\n\ndef test_render():\n    assert EXAMPLE_CONFIG == {}\n"
IMPORTS_GOLDEN = "from tests.a.web.test_golden import EXAMPLE_CONFIG\n"


@pytest.mark.parametrize("changed", ["tests/a/__init__.py", "tests/a/web/test_golden.py"])
def test_a_test_module_another_directory_imports_selects_its_importer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, changed: str
) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    files = _tree(
        tmp_path,
        {
            "tests/a/__init__.py": "BASE = 1\n",
            "tests/a/web/__init__.py": "",
            "tests/a/web/test_golden.py": GOLDEN,
            "tests/b/__init__.py": "",
            "tests/b/test_identities.py": IMPORTS_GOLDEN,
            "tests/c/test_unrelated.py": "def test_c():\n    assert 'test_golden'\n",
        },
    )
    got = fw._select_pytest([changed], files)
    assert got.state == check.PATHS
    assert "tests/b/test_identities.py" in got.paths
    assert not any(path.startswith("tests/c") for path in got.paths)


@pytest.mark.parametrize(
    ("spelling", "reaches_package"),
    [
        ("from tests.a.web.test_golden import EXAMPLE_CONFIG\n", True),
        ("from tests.a.web import test_golden\n", True),
        ("import tests.a.web.test_golden\n", True),
        ("from tests.a import BASE\n", True),
        ("import tests.a\n", True),
        ("from tests.other import test_golden\n", False),
    ],
)
def test_every_spelling_of_an_import_reaches_the_package_it_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spelling: str, reaches_package: bool
) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    files = _tree(
        tmp_path,
        {
            "tests/a/__init__.py": "BASE = 1\n",
            "tests/a/web/test_golden.py": GOLDEN,
            "tests/b/test_y.py": spelling,
        },
    )
    got = fw._select_pytest(["tests/a/__init__.py"], files)
    assert ("tests/b/test_y.py" in got.paths) is reaches_package


def test_an_import_through_a_helper_or_a_conftest_reaches_their_tests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    files = _tree(
        tmp_path,
        {
            "tests/a/test_golden.py": GOLDEN,
            "tests/b/_kit.py": "from tests.a.test_golden import EXAMPLE_CONFIG\n",
            "tests/c/test_z.py": "from tests.b._kit import EXAMPLE_CONFIG\n",
            "tests/d/conftest.py": "from tests.a.test_golden import EXAMPLE_CONFIG\n",
            "tests/d/test_w.py": "",
            "tests/e2e/test_live.py": "from tests.a.test_golden import EXAMPLE_CONFIG\n",
        },
    )
    got = fw._select_pytest(["tests/a/test_golden.py"], files)
    assert got.state == check.PATHS
    assert set(got.paths) == {"tests/a/test_golden.py", "tests/c/test_z.py", "tests/d"}


def test_a_test_module_that_imports_itself_selects_only_itself(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    files = _tree(tmp_path, {"tests/a/test_x.py": "from tests.a.test_x import thing\n"})
    got = fw._select_pytest(["tests/a/test_x.py"], files)
    assert got == check.Selection(check.PATHS, ("tests/a/test_x.py",))


@pytest.mark.parametrize(
    "changed",
    ["tests/deployment/__init__.py", "tests/deployment/web_terminals/test_golden_render.py"],
)
def test_the_deployment_tests_reach_the_agent_record_tests_that_import_them(
    monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    monkeypatch.setattr(kit, "ROOT", REPO_ROOT)
    files = check.repository_files()
    got = fw._select_pytest([changed], files)
    assert got.state == check.PATHS
    assert "tests/agent_record/test_identities.py" in got.paths


def test_a_source_file_walks_up_to_the_nearest_tested_package() -> None:
    files = [
        "src/osprey/cli/__init__.py",
        "src/osprey/cli/sub/__init__.py",
        "src/osprey/cli/sub/deep/__init__.py",
        "src/osprey/cli/sub/deep/thing.py",
        "tests/cli/test_main.py",
        "tests/cli/sub/deep/data.json",
    ]
    got = fw._select_pytest(["src/osprey/cli/sub/deep/thing.py"], files)
    assert got == check.Selection(check.PATHS, ("tests/cli",))
    assert selected("quick", "src/osprey/cli/sub/thing.py")["pytest"] == check.Selection(
        check.PATHS, ("tests/cli",)
    )


def test_a_package_with_no_tested_ancestor_widens() -> None:
    got = selected("quick", "src/osprey/lonely/thing.py")["pytest"]
    assert got.state == check.WHOLE
    assert got.reason == f"src/osprey/lonely/thing.py: {fw.WIDENS_NO_MIRROR}"


def test_a_bundled_project_below_the_source_tree_widens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kit, "ROOT", REPO_ROOT)
    files = check.repository_files()
    project = "src/osprey/apps/scaffold-app"
    path = f"{project}/scaffold_app/server.py"
    assert f"{project}/pyproject.toml" in files
    got = fw._select_pytest([path], files)
    assert got.state == check.WHOLE
    assert got.reason == f"{path}: {fw.WIDENS_BUNDLED_PROJECT}"


def test_a_directory_that_is_not_a_package_does_not_stop_the_climb() -> None:
    files = [
        "src/osprey/pkg/__init__.py",
        "src/osprey/pkg/gap/inner/__init__.py",
        "src/osprey/pkg/gap/inner/mod.py",
        "tests/pkg/test_a.py",
    ]
    got = fw._select_pytest(["src/osprey/pkg/gap/inner/mod.py"], files)
    assert got == check.Selection(check.PATHS, ("tests/pkg",))


def test_a_helper_script_selects_only_its_mirror() -> None:
    assert selected("quick", "scripts/scenario_plots.py")["pytest"] == check.Selection(
        check.PATHS, ("tests/scripts/test_scenario_plots.py",)
    )


@pytest.mark.parametrize(
    "path", ["scripts/plugin_version.py", "scripts/run_bounded.py", "scripts/check.py"]
)
def test_a_script_a_check_runs_through_selects_the_scripts_tests(path: str) -> None:
    assert path in check.SHAPING_SCRIPTS
    assert selected("quick", path)["pytest"] == check.Selection(check.PATHS, ("tests/scripts",))


def test_a_file_under_a_tests_directory_selects_that_directory() -> None:
    fixture = "tests/cli/data/json_keysets/ariel_status.json"
    assert selected("quick", fixture)["pytest"] == check.Selection(check.PATHS, ("tests/cli",))
    assert selected("quick", "tests/README.md")["pytest"].state == check.WHOLE


def test_a_file_under_a_tests_directory_without_test_modules_widens() -> None:
    assert not any(name.startswith("tests/fixtures/") for name in FILES)
    assert selected("quick", "tests/fixtures/config.yml")["pytest"].state == check.WHOLE


_CONNECTORS_TESTS = "packages/osprey-connectors/tests/osprey_connectors_tests"
_TEST_ONLY = [
    "tests/cli/__init__.py",
    "tests/cli/test_main.py",
    "tests/empty/__init__.py",
    f"{_CONNECTORS_TESTS}/__init__.py",
    f"{_CONNECTORS_TESTS}/test_session_hold.py",
    f"{_CONNECTORS_TESTS}/ipc/__init__.py",
    f"{_CONNECTORS_TESTS}/ipc/test_pool_soft_ioc.py",
]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (
            f"{_CONNECTORS_TESTS}/test_session_hold.py",
            (f"{_CONNECTORS_TESTS}/test_session_hold.py",),
        ),
        (f"{_CONNECTORS_TESTS}/ipc/__init__.py", fw.WIDENS_SWEEP_HELPER),
        ("tests/cli/__init__.py", ("tests/cli",)),
        ("tests/empty/__init__.py", fw.WIDENS_NO_TEST_MODULE),
        ("tests/__init__.py", fw.WIDENS_ROOT_PACKAGE),
        ("packages/osprey-connectors/tests/conftest.py", fw.WIDENS_ROOT_CONFTEST),
        (f"{_CONNECTORS_TESTS}/ipc/conftest.py", fw.WIDENS_SWEEP_CONFTEST),
        (f"{_CONNECTORS_TESTS}/_soft_ioc.py", fw.WIDENS_SWEEP_HELPER),
        ("packages/osprey-connectors/src/osprey_connectors/epics.py", fw.WIDENS_UNMIRRORED),
        ("packages/osprey-optimizer/tests/test_bounds.py", fw.WIDENS_UNMIRRORED),
        ("pyproject.toml", fw.WIDENS_PROJECT),
    ],
    ids=[
        "packages-test-file",
        "packages-test-package-init-widens",
        "tests-package-init",
        "init-without-test-modules-widens",
        "top-level-init-widens",
        "packages-conftest-widens",
        "packages-nested-conftest-widens",
        "packages-test-helper-widens",
        "packages-source-widens",
        "packages-outside-sweep-roots-widens",
        "pyproject-widens",
    ],
)
def test_a_test_only_path_selects_only_its_tests(
    path: str, expected: tuple[str, ...] | str
) -> None:
    got = fw._select_pytest([path], _TEST_ONLY)
    if isinstance(expected, str):
        assert got == check.Selection(check.WHOLE)
        assert got.reason == f"{path}: {expected}"
    else:
        assert got == check.Selection(check.PATHS, expected)


def test_a_new_check_naming_a_script_makes_it_shaping(monkeypatch: pytest.MonkeyPatch) -> None:
    extra = check.Check("plots", "invariant", check.BOTH, ("python3", "scripts/scenario_plots.py"))
    checks = (*check.CHECKS, extra)
    monkeypatch.setattr(check, "CHECKS", checks)
    monkeypatch.setattr(check, "SHAPING_SCRIPTS", check._shaping_scripts(checks))
    assert "scripts/scenario_plots.py" in check.SHAPING_SCRIPTS
    assert selected("quick", "scripts/scenario_plots.py")["pytest"] == check.Selection(
        check.PATHS, ("tests/scripts",)
    )


def test_an_image_selects_the_invariants_only() -> None:
    invariants = {c.id for c in check.CHECKS if c.kind == "invariant"}
    got = selected("full", "docs/source/_static/logo.png")
    ran = {name for name, selection in got.items() if selection.state != check.NOT_TOUCHED}
    assert ran == invariants | {"docs", "linkcheck"}
    got = selected("full", WT + "img/icon.png")
    ran = {name for name, selection in got.items() if selection.state != check.NOT_TOUCHED}
    assert ran == invariants | {"package"}
    got = selected("quick", "tests/interfaces/design_system/baselines/dark.png")
    assert {n for n, s in got.items() if s.state != check.NOT_TOUCHED} == {
        c.id for c in check.CHECKS if c.kind == "invariant"
    }


def test_a_file_the_sweep_ignores_goes_to_its_host() -> None:
    got = selected("full", "tests/va/test_apply_fault.py", "tests/pty/test_spinner.py")
    assert got["pytest"].state == check.NOT_TOUCHED
    assert got["live-ca"].state == got["pytest-pty"].state == check.WHOLE
    plan = check.select("full", ["tests/integration/test_build_boot.py"], (), FILES)
    assert plan.selections["pytest"].state == check.NOT_TOUCHED
    assert plan.lanes == ("build-boot-smoke",)


def test_a_range_names_the_ci_lanes_it_touches() -> None:
    plan = check.select("quick", ["src/osprey/mcp_server/bluesky/server.py"], (), FILES)
    assert {"stack-e2e", "orm-roundtrip-e2e"} <= set(plan.lanes)
    assert "plugin-smoke" not in plan.lanes
    assert check.select("quick", ["README.md"], (), FILES).lanes == ()


def test_a_spending_lane_names_its_prefix() -> None:
    lane = kit.Lane("agentic", kit.SPENDS, ("tests/e2e/**",), "Agentic E2E")
    assert kit.spending([lane, kit.Lane("plain", "containers", ())]) == {"agentic": "Agentic E2E"}
    with pytest.raises(ValueError, match="agentic"):
        kit.Lane("agentic", kit.SPENDS, ("tests/e2e/**",))
    with pytest.raises(ValueError, match="plain"):
        kit.Lane("plain", "containers", (), "Plain E2E")


def test_a_named_vitest_file_alone_is_accepted_and_routed_to_vitest() -> None:
    got = selected("quick", named=(TW + "toast.test.mjs",))
    assert got["vitest"] == check.Selection(check.PATHS, (TW + "toast.test.mjs",))
    assert got["pytest"].state == check.NOT_TOUCHED


def test_named_files_are_added_to_what_the_range_selects() -> None:
    got = selected(
        "quick",
        "tests/cli/test_main.py",
        named=(
            "tests/docs/test_shipped_identity_literals.py",
            "tests/cli/test_main.py::test_x",
            TW + "toast.test.js",
        ),
    )
    assert got["pytest"].paths == (
        "tests/cli/test_main.py",
        "tests/docs/test_shipped_identity_literals.py",
        "tests/cli/test_main.py::test_x",
    )
    assert got["vitest"].paths == (TW + "toast.test.js",)
    assert selected("quick", "uv.lock", named=("tests/cli/test_main.py",))["pytest"] == (
        check.Selection(check.WHOLE)
    )


@pytest.mark.parametrize(
    ("named", "match"),
    [
        pytest.param("notes.txt", "notes.txt", id="a-named-path-that-is-not-a-test-file"),
        pytest.param(
            "tests/cli/test_nope.py::test_x",
            "tests/cli/test_nope.py is not a file",
            id="a-named-node-id-whose-file-is-absent",
        ),
    ],
)
def test_a_named_target_that_is_not_a_test_is_refused(named: str, match: str) -> None:
    with pytest.raises(check.Refused, match=match):
        selected("quick", named=(named,))


def test_a_named_node_id_goes_to_pytest_as_given() -> None:
    got = selected("quick", named=("tests/cli/test_main.py::test_x",))
    assert got["pytest"] == check.Selection(check.PATHS, ("tests/cli/test_main.py::test_x",))
    assert got["vitest"].state == check.NOT_TOUCHED


def test_a_named_directory_goes_to_pytest_as_the_directory() -> None:
    got = selected("quick", named=("tests/cli/",))
    assert got["pytest"].paths == ("tests/cli",)
    assert got["vitest"].state == check.NOT_TOUCHED


def test_a_node_id_of_a_file_whose_runner_takes_none_is_refused() -> None:
    with pytest.raises(check.Refused, match="toast.test.js::t: only a .py file takes a node id"):
        selected("quick", named=(TW + "toast.test.js::t",))


def test_a_named_directory_without_a_pytest_file_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "notes.txt").write_text("")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    with pytest.raises(check.Refused, match="notes: holds no pytest file"):
        selected("quick", named=("notes",))


def test_a_node_id_names_the_hosts_of_its_file() -> None:
    hosts = check._hosts_over(["tests/integration/test_build_boot.py"])
    assert "build-boot-smoke" in hosts
    assert check._hosts_over(["tests/integration/test_build_boot.py::test_x"]) == hosts


def test_a_lane_naming_modules_hosts_only_those() -> None:
    # orm-roundtrip-e2e's scope reaches stack-e2e's tiled module through SCAN_STACK.
    hosts = check._hosts_over(["tests/e2e/test_tiled_roundtrip.py"])
    assert "stack-e2e" in hosts
    assert "orm-roundtrip-e2e" not in hosts
    assert "benchmarks" in check._hosts_over(["tests/e2e/tier2/test_ariel_picture_run_id.py"])


def test_the_shared_e2e_lane_hosts_only_the_modules_no_lane_claims() -> None:
    """``e2e-tests`` leaves every claimed module to its lane, so it is named for
    an unclaimed one and not for a claimed or off-CI one."""
    claimed, unclaimed = "tests/e2e/test_tiled_roundtrip.py", "tests/e2e/test_ariel_search.py"
    hosts = fw.e2e_hosts(check.LANES, [claimed, unclaimed])
    assert hosts == {claimed: ("stack-e2e",), unclaimed: (fw.SHARED_E2E_LANE,)}
    assert check._hosts_over([claimed]) == ["stack-e2e"]
    assert check._hosts_over([unclaimed]) == [fw.SHARED_E2E_LANE]
    assert fw.SHARED_E2E_LANE not in check._hosts_over([next(iter(fw.E2E_OFF_CI))])
    assert {fw.SHARED_E2E_LANE, "stack-e2e"} <= set(check._hosts_over(["tests/e2e"]))


def test_the_pytest_line_carries_a_named_node_id() -> None:
    pytest_check = BY_ID["pytest"]
    selection = check.Selection(check.PATHS, ("tests/cli/test_main.py::test_x",))
    (line,) = check.commands(pytest_check, selection, check.Context(tier="quick"))
    argv = line[line.index("--") + 1 :]
    assert argv[: len(pytest_check.argv)] == list(pytest_check.argv)
    rest = argv[len(pytest_check.argv) :]
    first_ignore = next(i for i, arg in enumerate(rest) if arg.startswith("--ignore="))
    assert rest[:first_ignore] == ["tests/cli/test_main.py::test_x"]


@pytest.mark.parametrize(
    ("path", "pattern", "expected"),
    [
        ("src/osprey/cli/main.py", "*.py", True),
        ("src/osprey/cli/main.pyi", "*.py", False),
        ("package-lock.json", "package*.json", True),
        ("docs/source/index.rst", "docs/**", True),
        ("src/docs/index.rst", "docs/**", False),
        (WT + "settings.js", "src/osprey/interfaces/**/static/js/**/*.js", True),
        (WT + "scaffold/cards.js", "src/osprey/interfaces/**/static/js/**/*.js", True),
        ("src/osprey/interfaces/a.js", "src/osprey/interfaces/**/static/js/**/*.js", False),
        ("tests/e2e/test_bluesky_deploy.py", "tests/e2e/test_bluesky**", True),
        ("tests/e2e/test_tiled.py", "tests/e2e/test_bluesky**", False),
    ],
)
def test_scope_globs(path: str, pattern: str, expected: bool) -> None:
    assert check.matches(path, pattern) is expected


def git(repo: Path, *args: str) -> None:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(repo),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True, check=True, timeout=60)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository on branch ``work``, one commit past ``base``, as the command's root."""
    for name in ("kept.py", "gone.py"):
        (tmp_path / name).write_text("x = 1\n", encoding="utf-8")
    git(tmp_path, "init", "--initial-branch", "base")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "--no-gpg-sign", "-m", "base")
    git(tmp_path, "checkout", "-b", "work")
    (tmp_path / "kept.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "gone.py").unlink()
    (tmp_path / "added.py").write_text("y = 1\n", encoding="utf-8")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "--no-gpg-sign", "-m", "work")
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    return tmp_path


def test_the_range_is_committed_state_without_deleted_files(repo: Path) -> None:
    (repo / "kept.py").write_text("x = 3\n", encoding="utf-8")
    (repo / "loose.py").write_text("z = 1\n", encoding="utf-8")
    assert check.touched("base") == ["added.py", "kept.py"]


def test_the_working_tree_range_adds_uncommitted_and_untracked_files(repo: Path) -> None:
    (repo / "added.py").write_text("y = 2\n", encoding="utf-8")
    (repo / "loose.py").write_text("z = 1\n", encoding="utf-8")
    assert check.touched("base", worktree=True) == ["added.py", "kept.py", "loose.py"]
    assert "loose.py" in check.repository_files(worktree=True)
    assert "loose.py" not in check.repository_files()


def test_a_path_with_a_space_is_one_path_in_the_working_tree_range(repo: Path) -> None:
    (repo / "src" / "osprey").mkdir(parents=True)
    (repo / "src" / "osprey" / "a b.py").write_text("z = 1\n", encoding="utf-8")
    assert check.touched("base", worktree=True).count("src/osprey/a b.py") == 1
    assert check.repository_files(worktree=True).count("src/osprey/a b.py") == 1
    assert not {"src/osprey/a", "b.py"} & set(check.touched("base", worktree=True))


def test_a_renamed_tracked_path_with_a_space_is_one_path(repo: Path) -> None:
    (repo / "x y.py").write_text("v = 1\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "--no-gpg-sign", "-m", "add")
    git(repo, "mv", "x y.py", "z w.py")
    git(repo, "commit", "--no-gpg-sign", "-m", "rename")
    paths = check.touched("base")
    assert paths.count("z w.py") == 1
    assert not {"z", "w.py", "x", "y.py"} & set(paths)
    assert check.repository_files().count("z w.py") == 1


def test_a_scope_reads_the_paths_a_range_deleted_and_moved_away(repo: Path) -> None:
    (repo / "dir").mkdir()
    git(repo, "mv", "kept.py", "dir/kept.py")
    git(repo, "commit", "--no-gpg-sign", "-m", "move")
    assert check.touched("base") == ["added.py", "dir/kept.py"]
    assert check.touched("base", scope=True) == ["added.py", "dir/kept.py", "gone.py", "kept.py"]
    (repo / "dir" / "kept.py").unlink()
    assert check.touched("base", worktree=True) == ["added.py"]
    assert check.touched("base", worktree=True, scope=True) == ["added.py", "gone.py", "kept.py"]


def test_a_scope_holding_only_a_deleted_path_is_touched_and_no_runner_gets_it() -> None:
    gone = "src/osprey/cli/gone.py"
    plan = check.select("full", [], (), FILES, reach=[gone])
    assert plan.selections["pytest-pty"].state == check.WHOLE
    assert plan.selections["pytest"].state == check.NOT_TOUCHED
    assert check.select("full", [], (), FILES).selections["pytest-pty"].state == check.NOT_TOUCHED
    left = "tests/integration/test_build_boot.py"
    assert check.select("quick", [], (), FILES, reach=[left]).lanes == ("build-boot-smoke",)


@pytest.mark.usefixtures("repo")
def test_a_base_that_does_not_resolve_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert check.main(["quick", "--changed", "no-such-ref"]) == 2
    assert "no-such-ref does not resolve" in capsys.readouterr().err
    assert check.main(["run", "changelog", "--base", "no-such-ref"]) == 2
    assert check.main(["full", "--base", "no-such-ref"]) == 2


# ---------------------------------------------------------------------------
# Running: every process is recorded, none is started


class Recorder:
    """Stands in for the one function that starts a check's process."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.failing: dict[str, int] = {}
        #: Line text to the report body the runner writes when that line runs.
        self.reports: dict[str, str] = {}
        #: What every install probe answers: its exit status and its line.
        self.install: tuple[int, str] = (0, PROBE_PROVEN)

    def __call__(self, argv: Any, cwd: Path | None = None) -> int:  # noqa: ARG002
        argv = list(argv)
        self.calls.append(argv)
        line = shlex.join(argv)
        for text, body in self.reports.items():
            if text in line:
                (target,) = (
                    part.split("=", 1)[1]
                    for part in argv
                    if part.startswith(("--junitxml=", "--outputFile.junit="))
                )
                Path(target).parent.mkdir(parents=True, exist_ok=True)
                Path(target).write_text(body, encoding="utf-8")
        return next((code for text, code in self.failing.items() if text in line), 0)

    def ran(self, text: str) -> bool:
        return any(text in shlex.join(argv) for argv in self.calls)


#: The packages' checks modules. Each one's ``*-public-names`` check is a
#: ``builtin=``, so a ``check.main`` run calls it in process (``recorder`` does
#: not stand in for it), and it sweeps the real tree from the module's own
#: ``ROOT``, not ``kit.ROOT``.
_connectors_checks = check.DECLARED.modules["packages/osprey-connectors/repo_checks.py"]
_facility_checks = check.DECLARED.modules["packages/osprey-facility/repo_checks.py"]
_panels_checks = check.DECLARED.modules["packages/osprey-panels/repo_checks.py"]
#: The sweeps, run once per worker for each root: every ``check.main`` here
#: is about the runner, and the real tree does not change during a session.
_cached_stray_exports = functools.cache(_connectors_checks.stray_exports)
_cached_facility_stray_exports = functools.cache(_facility_checks.stray_exports)
_cached_panels_stray_exports = functools.cache(_panels_checks.stray_exports)


@pytest.fixture(autouse=True)
def _one_public_names_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_connectors_checks, "stray_exports", _cached_stray_exports)
    monkeypatch.setattr(_facility_checks, "stray_exports", _cached_facility_stray_exports)
    monkeypatch.setattr(_panels_checks, "stray_exports", _cached_panels_stray_exports)


@pytest.fixture
def recorder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Recorder:
    """An empty root with no sweep exception, every need met, the venue met,
    every install proven, and no process started."""
    recorder = Recorder()
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    monkeypatch.setattr(fw, "SWEEP_LINE_EXCEPTIONS", {})
    monkeypatch.setattr(kit, "run", recorder)
    monkeypatch.setattr(check, "probe_install", lambda install: recorder.install)
    monkeypatch.setattr(kit, "capture", lambda argv: (0, ""))
    for need in check.NEED_PROBES:
        monkeypatch.setitem(check.NEED_PROBES, need, lambda: None)
    _on_venue(monkeypatch, True)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    return recorder


def last_line(capsys: pytest.CaptureFixture[str]) -> str:
    return capsys.readouterr().out.strip().splitlines()[-1]


def test_a_clean_full_run_names_what_it_did_not_run(
    recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check.main(["full"]) == 0
    for text in (
        "uv lock --check",
        "npm run typecheck",
        "npx vitest run",
        "live_ca/gate.py",
        "uv build",
    ):
        assert recorder.ran(text), text
    verdict = last_line(capsys)
    assert verdict.startswith(
        f"check: clean; {ATTESTED}; "
        "not run, no base given: changelog, plugin-version, upgrade-snapshots, gitleaks; "
        "run on CI, never run here: dependency-floor, "
    )
    assert all(lane.id in verdict for lane in check.LANES)


def test_every_check_runs_after_a_failure_and_the_verdict_names_them(
    recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder.failing = {"ruff check .": 1, "vitest run --reporter": 1}
    assert check.main(["quick"]) == 1
    assert recorder.ran("mypy_gate.py") and recorder.ran("run_bounded.py 1800")
    out = capsys.readouterr().out.strip().splitlines()
    assert f"check: ruff: failed (exit 1; fix: {check.FIX_HINT})" in out
    assert "check: mypy: ran" in out
    assert out[-1] == (
        f"check: not clean: failed: ruff (fix: {check.FIX_HINT}), vitest; {ATTESTED}; "
        "not run, no base given: changelog, plugin-version, upgrade-snapshots, gitleaks"
    )


@pytest.fixture
def any_base(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every base resolves and its range is empty."""
    monkeypatch.setattr(check, "require_base", lambda base: None)


def _pytest_argvs(argvs: list[list[str]]) -> list[list[str]]:
    return [argv for argv in argvs if "pytest" in argv]


@pytest.mark.usefixtures("any_base")
def test_full_with_a_base_arms_every_range_check_and_runs_whole(
    recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check.main(["full", "--base", "B"]) == 0
    assert recorder.ran("changelog_fragments.py check --base B")
    assert recorder.ran("plugin_version.py check --base B")
    assert recorder.ran("check_upgrade_history.py snapshots --base B")
    assert recorder.ran("gitleaks git --log-opts=B..HEAD")
    verdict = last_line(capsys)
    assert "no base given" not in verdict
    assert "run on CI, never run here" in verdict
    assert _pytest_argvs(check.resolve(["full", "--base", "B"])) == _pytest_argvs(
        check.resolve(["full"])
    )


@pytest.mark.usefixtures("any_base")
def test_changed_and_a_different_base_are_refused(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert check.main(["quick", "--changed", "B", "--base", "C"]) == 2
    assert recorder.calls == []
    monkeypatch.setattr(check, "touched", lambda base, worktree=False, scope=False: [])
    monkeypatch.setattr(check, "repository_files", lambda worktree=False: [])
    monkeypatch.setattr(kit, "ROOT", REPO_ROOT)
    assert check.main(["quick", "--changed", "B", "--base", "B"]) == 0


@pytest.mark.usefixtures("any_base")
def test_a_new_range_check_is_armed_by_the_base_alone(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = check.Check("range-probe", "invariant", check.BOTH, ("echo", "{base}"), needs=("base",))
    monkeypatch.setattr(check, "CHECKS", (*check.CHECKS, probe))
    assert check.main(["quick", "--base", "B"]) == 0
    assert ["echo", "B"] in recorder.calls


GITLEAKS_WORKTREE = [
    ["gitleaks", "git", "--log-opts=B..HEAD", "--no-banner", "--redact"],
    ["gitleaks", "git", "--staged", "--no-banner", "--redact"],
    ["gitleaks", "git", "--pre-commit", "--no-banner", "--redact"],
]


@pytest.mark.usefixtures("any_base")
@pytest.mark.parametrize("untracked", [[], ["new.py", "a b.txt"]])
def test_the_working_tree_reaches_every_range_check(
    monkeypatch: pytest.MonkeyPatch, untracked: list[str]
) -> None:
    monkeypatch.setattr(check, "touched", lambda base, worktree=False, scope=False: [])
    monkeypatch.setattr(check, "repository_files", lambda worktree=False: [])
    monkeypatch.setattr(kit, "git_paths", lambda *args: untracked if "--others" in args else [])
    argvs = check.resolve(["quick", "--changed", "B", "--worktree"])
    assert ["python3", "scripts/changelog_fragments.py", "check", "--base", "B", "--worktree"] in (
        argvs
    )
    assert ["python3", "scripts/plugin_version.py", "check", "--base", "B", "--worktree"] in argvs
    assert ["python3", "scripts/check_upgrade_history.py", "snapshots", "--base", "B"] in argvs
    scans = [argv for argv in argvs if argv[:1] == ["gitleaks"]]
    assert scans == [
        *GITLEAKS_WORKTREE,
        *(["gitleaks", "dir", path, "--no-banner", "--redact"] for path in untracked),
    ]
    # A worktree line holding {untracked} runs once per untracked path, none when there is none.
    lines = (("scan", "--since={base}"), ("scan", "{untracked}"))
    assert check._worktree_lines(lines, "B") == [
        ["scan", "--since=B"],
        *(["scan", path] for path in untracked),
    ]


def test_every_range_check_declares_its_working_tree_form() -> None:
    """A range check under ``--worktree`` still judges the range: one of its
    working-tree lines carries the base, beside the lines that read the index,
    the unstaged diff and the untracked files."""
    ranged = [c for c in check.CHECKS if "base" in c.needs]
    assert {c.id for c in ranged} == {
        "changelog",
        "plugin-version",
        "upgrade-snapshots",
        "gitleaks",
    }
    for declared in ranged:
        assert declared.worktree, f"{declared.id} judges a range but not the working tree"
        assert any("{base}" in part for line in declared.worktree for part in line), (
            f"{declared.id}: its working-tree form no longer judges the range"
        )


def test_a_pytest_run_stopped_at_its_bound_is_a_failure(
    recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder.failing = {"tests/pty/": 124}
    assert check.main(["run", "pytest-pty"]) == 1
    out = capsys.readouterr().out.strip().splitlines()
    assert "check: pytest-pty: failed (no verdict, host bound)" in out
    assert out[-1] == "check: not clean: failed: pytest-pty (no verdict, host bound)"


def test_named_paths_whose_tests_are_all_deselected_are_named_as_not_run(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(check, "repository_files", lambda worktree=False: [])
    # A check whose scope is derived hosts the tests under tests/hosted/.
    _replace(monkeypatch, "live-ca", derive_scope=lambda files: ("tests/hosted/**",))
    recorder.failing = {"scripts/run_bounded.py": 5}
    context = check.Context(tier="quick")
    pytest_check = BY_ID["pytest"]

    hosted = check.Selection(check.PATHS, ("tests/hosted/test_contract.py",))
    (outcome,) = check.execute([(pytest_check, hosted)], context)
    assert outcome == check.Outcome("pytest", check.NOT_RUN, check.DESELECTED, hosts=("live-ca",))
    capsys.readouterr()
    assert check.report([outcome], (), scoped=True) == 0
    out = capsys.readouterr().out.strip().splitlines()
    named = "the marker expression deselects every test in these paths"
    assert out[0] == f"check: pytest: not run, {named} (run by live-ca)"
    assert out[-1] == f"check: clean; not run, {named}: pytest (run by live-ca)"

    mirrored = check.Selection(check.PATHS, ("tests/hosted",))
    assert check.execute([(pytest_check, mirrored)], context)[0].hosts == ("live-ca",)
    lane_hosted = check.Selection(check.PATHS, ("tests/integration/test_build_boot.py",))
    (by_lane,) = check.execute([(pytest_check, lane_hosted)], context)
    assert check._fact(by_lane) == "run on CI: build-boot-smoke"
    unhosted_paths = check.Selection(check.PATHS, ("tests/cli/test_main.py",))
    (alone,) = check.execute([(pytest_check, unhosted_paths)], context)
    assert (alone.state, alone.reason, alone.hosts) == (check.NOT_RUN, check.DESELECTED, ())
    assert check.verdict([alone], (), scoped=True) == f"clean; not run, {named}: pytest"

    whole = check.Selection(check.WHOLE)
    assert check.execute([(pytest_check, whole)], context)[0].state == check.FAILED


def test_a_fixture_change_under_a_hosted_directory_names_its_host(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [
        "tests/hosted/suite/test_contract.py",
        "tests/hosted/suite/fixtures/ir-map.json",
    ]
    monkeypatch.setattr(check, "repository_files", lambda worktree=False: files)
    _replace(monkeypatch, "live-ca", derive_scope=lambda files: ("tests/hosted/suite/**",))
    recorder.failing = {"scripts/run_bounded.py": 5}
    selection = fw._select_pytest(["tests/hosted/suite/fixtures/ir-map.json"], files)
    assert selection == check.Selection(check.PATHS, ("tests/hosted",))
    (outcome,) = check.execute([(BY_ID["pytest"], selection)], check.Context(tier="quick"))
    assert (outcome.reason, outcome.hosts) == (check.DESELECTED, ("live-ca",))


@pytest.mark.parametrize(
    "fields",
    [
        {"state": "skipped"},
        {"state": check.NOT_RUN},
        {"state": check.NOT_RUN, "reason": "busy"},
        {"state": check.RAN, "reason": check.NOT_TOUCHED},
        {"state": check.NOT_RUN, "reason": check.NO_BASE, "hosts": ("e2e-tests",)},
        {"state": check.NOT_RUN, "reason": check.NOT_INSTALLED},
        {"state": check.NOT_RUN, "reason": check.NO_BASE, "attestation": "not installed"},
        {"state": check.REFUSED, "need": "run npm ci", "attestation": "proven"},
        {"state": check.FAILED},
        {"state": check.RAN, "status": 1},
        {"state": check.RAN, "failures": ("tests/test_a.py::test_b",)},
        {"state": check.REFUSED},
        {"state": check.FAILED, "status": 1, "need": "run npm ci"},
    ],
)
def test_an_outcome_outside_the_model_is_rejected(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="^pytest: "):
        check.Outcome("pytest", **fields)


def test_a_refusal_names_every_unmet_need(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(check.NEED_PROBES, "node", fw._need_node)
    monkeypatch.setitem(check.NEED_PROBES, "docs-extra", fw._need_docs_extra)
    monkeypatch.setattr(kit, "capture", lambda argv: (1, ""))
    scoped(monkeypatch, fw, "shutil", which=lambda name: None)
    assert check.main(["full"]) == 2
    assert recorder.calls == []
    captured = capsys.readouterr()
    assert captured.out == ""
    err = captured.err.strip().splitlines()
    node = "the Node toolchain is not installed: install Node, then run npm ci"
    docs = "the docs extra is not installed: run uv sync --extra docs"
    assert err == [
        f"check: tsc: refused ({node})",
        f"check: eslint: refused ({node})",
        f"check: prettier: refused ({node})",
        f"check: vitest: refused ({node})",
        f"check: app-check-js: refused ({node})",
        f"check: docs: refused ({docs})",
        f"check: linkcheck: refused ({docs})",
        f"check: refused: tsc, eslint, prettier, vitest, app-check-js ({node}); "
        f"refused: docs, linkcheck ({docs})",
    ]


def test_fix_rewrites_nothing_when_a_need_is_refused(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(check.NEED_PROBES, "node", lambda: "Node is not installed")
    assert check.main(["quick", "--fix"]) == 2
    assert recorder.calls == []


def last_error_line(capsys: pytest.CaptureFixture[str]) -> str:
    return capsys.readouterr().err.strip().splitlines()[-1]


def _faulting(probe: str, fact: str) -> Any:
    """A need probe that says this machine cannot judge."""

    def need() -> str | None:
        raise kit.EnvironmentFault(probe, fact)

    return need


def test_a_raising_need_gives_the_environment_verdict_and_runs_nothing(
    recorder: Recorder, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fault = _faulting("docker storage", "volume create input/output error")
    monkeypatch.setitem(check.NEED_PROBES, "uv", fault)
    assert check.main(["quick", "--fix"]) == kit.ENVIRONMENT_EXIT == 3
    assert last_error_line(capsys) == (
        "check: environment: docker storage: volume create input/output error"
    )
    assert recorder.calls == []


def test_a_fault_wins_over_a_refusal(
    recorder: Recorder, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(check.NEED_PROBES, "uv", lambda: "uv is not on PATH")
    monkeypatch.setitem(check.NEED_PROBES, "node", _faulting("free space", "1 MiB free"))
    assert check.main(["full"]) == 3
    assert last_error_line(capsys) == "check: environment: free space: 1 MiB free"
    assert recorder.calls == []


def test_a_reports_directory_that_cannot_open_is_the_environment_verdict(
    recorder: Recorder, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(check.tempfile, "TemporaryDirectory", full)
    assert check.main(["quick"]) == 3
    assert last_error_line(capsys) == (
        "check: environment: free space: [Errno 28] No space left on device"
    )
    assert recorder.calls == []


def test_a_selected_need_is_probed_from_the_selection_and_the_run(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[Any, Any]] = []
    probed: list[str] = []

    def hook(selection: Any, context: Any) -> tuple[str, ...]:
        seen.append((selection, context))
        return ("gitleaks",)

    monkeypatch.setitem(check.NEED_PROBES, "gitleaks", lambda: probed.append("gitleaks"))
    _replace(monkeypatch, "pytest", selected_needs=hook)
    assert check.main(["run", "pytest", "--shard", "cli-a"]) == 0
    ((selection, context),) = seen
    assert selection.state == check.WHOLE
    assert context.shard == "cli-a"
    assert probed == ["gitleaks"]
    assert recorder.ran("pytest")


def test_an_unmet_selected_need_is_a_refusal(
    recorder: Recorder, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(check.NEED_PROBES, "gitleaks", lambda: "gitleaks is not on PATH")
    _replace(monkeypatch, "pytest", selected_needs=lambda _s, _c: ("gitleaks",))
    assert check.main(["run", "pytest"]) == 2
    assert "gitleaks is not on PATH" in last_error_line(capsys)
    assert recorder.calls == []


@pytest.mark.parametrize("words", [["list"], ["list", "--json"]])
def test_list_probes_nothing(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, words: list[str]
) -> None:
    for need in check.NEED_PROBES:
        monkeypatch.setitem(check.NEED_PROBES, need, _faulting("free space", "listed"))
    # The recorder's root is no repository; a derived scope is computed from its files.
    monkeypatch.setattr(check, "repository_files", lambda worktree=False: [])
    assert check.main(words) == 0
    assert recorder.calls == []


def test_the_selection_hook_stays_out_of_the_declaration() -> None:
    assert all("selected_needs" not in entry for entry in check.declaration()["checks"])


def _probing(monkeypatch: pytest.MonkeyPatch, *answers: tuple[int, str]) -> list[list[str]]:
    """``_probe`` answers each call with the next (status, stdout); the argv are returned."""
    calls: list[list[str]] = []
    queue = list(answers)

    def probe(argv: Sequence[str], timeout: float | None = None) -> tuple[int, str, str]:  # noqa: ARG001
        calls.append(list(argv))
        status, out = queue.pop(0)
        return status, out, ""

    monkeypatch.setattr(fw, "_probe", probe)
    return calls


STALE_ROW = "osprey-connectors\t2026.9.0b3\t2026.10.0\n"


def test_a_current_install_syncs_nothing(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    read = _probing(monkeypatch, (0, ""))
    assert fw._need_install_current() is None
    assert read == [list(fw.INSTALLED_VERSIONS_PROBE)]
    assert "--no-sync" in fw.INSTALLED_VERSIONS_PROBE
    assert recorder.calls == []


def test_a_stale_install_is_resynced_and_rechecked(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    read = _probing(monkeypatch, (0, STALE_ROW + "pyaml-cs-osprey\t2026.9.0\t2026.10.0\n"), (0, ""))
    assert fw._need_install_current() is None
    assert len(read) == 2
    assert recorder.calls == [
        [
            "uv",
            "sync",
            "--frozen",
            "--inexact",
            "--reinstall-package",
            "osprey-connectors",
            "--reinstall-package",
            "pyaml-cs-osprey",
        ]
    ]
    assert "osprey-connectors installed 2026.9.0b3" in capsys.readouterr().out


def test_an_install_still_stale_after_the_sync_is_a_fault(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    _probing(monkeypatch, (0, STALE_ROW), (0, STALE_ROW))
    with pytest.raises(kit.EnvironmentFault) as fault:
        fw._need_install_current()
    assert fault.value.probe == "install currency"
    assert fault.value.fact == (
        "osprey-connectors installed 2026.9.0b3, tree describes 2026.10.0 after uv sync"
    )
    assert len(recorder.calls) == 1


def test_a_failed_sync_is_a_fault_whatever_the_reread_prints(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder.failing = {"uv sync": 1}
    _probing(monkeypatch, (0, STALE_ROW), (1, ""))
    with pytest.raises(kit.EnvironmentFault, match="after uv sync"):
        fw._need_install_current()


@pytest.mark.parametrize("status", [127, 1])
def test_a_reader_that_cannot_run_answers_met(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """127: the ``uv`` need refuses. Otherwise a checkout with no environment
    yet: the check's own ``uv run`` creates it current."""
    _probing(monkeypatch, (status, ""))
    assert fw._need_install_current() is None
    assert recorder.calls == []


def _free(monkeypatch: pytest.MonkeyPatch, **by_place: int) -> list[str]:
    """``shutil.disk_usage`` answers *temp* and *root* bytes free; the paths asked are returned."""
    asked: list[str] = []

    def usage(path: Any) -> Any:
        asked.append(str(path))
        free = by_place["temp"] if str(path) == fw.tempfile.gettempdir() else by_place["root"]
        return shutil._ntuple_diskusage(10**15, 10**15 - free, free)

    scoped(monkeypatch, fw, "shutil", disk_usage=usage)
    return asked


GIB = 2**30


def test_free_space_above_the_floor_is_met(monkeypatch: pytest.MonkeyPatch) -> None:
    _free(monkeypatch, temp=fw.FREE_SPACE_FLOOR_GIB * GIB, root=fw.FREE_SPACE_FLOOR_GIB * GIB)
    assert fw._need_free_space() is None


def test_free_space_under_the_floor_names_the_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fw.tempfile, "gettempdir", lambda: str(tmp_path))
    _free(monkeypatch, temp=313 * 2**20, root=100 * GIB)
    with pytest.raises(kit.EnvironmentFault) as fault:
        fw._need_free_space()
    assert fault.value.probe == "free space"
    assert fault.value.fact == f"313 MiB free on {tmp_path}, floor 5 GiB"


def test_free_space_is_read_once_per_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fw.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(kit, "ROOT", tmp_path / "root")
    (tmp_path / "root").mkdir()
    asked = _free(monkeypatch, temp=100 * GIB, root=100 * GIB)
    assert fw._need_free_space() is None
    assert asked == [str(tmp_path)]


def test_a_second_device_is_read_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    monkeypatch.setattr(fw.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(kit, "ROOT", root)
    monkeypatch.setattr(fw, "_device", lambda path: str(path))
    asked = _free(monkeypatch, temp=100 * GIB, root=1 * GIB)
    with pytest.raises(kit.EnvironmentFault, match="1024 MiB free on .*root"):
        fw._need_free_space()
    assert asked == [str(tmp_path), str(root)]


def test_no_usable_temporary_directory_is_a_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    def nowhere() -> str:
        raise FileNotFoundError(2, "No usable temporary directory found")

    monkeypatch.setattr(fw.tempfile, "gettempdir", nowhere)
    with pytest.raises(kit.EnvironmentFault, match="No usable temporary directory found"):
        fw._need_free_space()


class FakeDocker:
    """Answers ``_probe`` for the docker commands; no test here starts a real one."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, **answers: Any) -> None:
        self.calls: list[list[str]] = []
        #: The verb (``info``, ``create``, ``rm``) to (status, stderr) or an exception.
        self.answers = answers
        self.timeouts: list[float | None] = []
        scoped(monkeypatch, fw, "shutil", which=lambda name: f"/stub/{name}")
        monkeypatch.setattr(fw, "_probe", self)

    def __call__(self, argv: Sequence[str], timeout: float | None = None) -> tuple[int, str, str]:
        self.calls.append(list(argv))
        self.timeouts.append(timeout)
        answer = self.answers.get(argv[1] if argv[1] == "info" else argv[2], (0, ""))
        if isinstance(answer, Exception):
            raise answer
        return answer[0], "", answer[1]


def _volume(verb: str) -> list[str]:
    return ["docker", "volume", verb, f"osprey-check-probe-{os.getpid()}"]


def test_docker_storage_creates_and_removes_a_probe_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docker = FakeDocker(monkeypatch)
    assert fw._need_docker_storage() is None
    assert docker.calls == [["docker", "info"], _volume("create"), _volume("rm")]
    assert set(docker.timeouts) == {60}


def test_no_docker_on_the_path_is_met(monkeypatch: pytest.MonkeyPatch) -> None:
    docker = FakeDocker(monkeypatch)
    scoped(monkeypatch, fw, "shutil", which=lambda name: None)
    assert fw._need_docker_storage() is None
    assert docker.calls == []


@pytest.mark.parametrize(
    "info", [(1, "Cannot connect to the Docker daemon"), subprocess.TimeoutExpired("docker", 60)]
)
def test_a_daemon_that_does_not_answer_is_met(monkeypatch: pytest.MonkeyPatch, info: Any) -> None:
    docker = FakeDocker(monkeypatch, info=info)
    assert fw._need_docker_storage() is None
    assert docker.calls == [["docker", "info"]]


def test_a_failing_volume_create_is_a_fault_in_the_daemons_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docker = FakeDocker(
        monkeypatch,
        create=(
            1,
            "Error response from daemon: mkdir /var/lib/docker/volumes/x: input/output error\n",
        ),
    )
    with pytest.raises(kit.EnvironmentFault) as fault:
        fw._need_docker_storage()
    assert fault.value.probe == "docker storage"
    assert fault.value.fact == "volume create input/output error"
    assert _volume("rm") not in docker.calls


def test_a_volume_create_that_does_not_answer_is_a_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeDocker(monkeypatch, create=subprocess.TimeoutExpired("docker", 60))
    with pytest.raises(kit.EnvironmentFault) as fault:
        fw._need_docker_storage()
    assert fault.value.fact == "volume create did not answer in 60 s"


def test_a_failing_volume_remove_is_a_fault_after_the_create(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docker = FakeDocker(monkeypatch, rm=(1, "remove x: volume is in use"))
    with pytest.raises(kit.EnvironmentFault) as fault:
        fw._need_docker_storage()
    assert fault.value.fact == "volume rm volume is in use"
    assert docker.calls[-1] == _volume("rm")


@pytest.fixture
def group_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A git tree with a file carrying the docker group, one without, and a
    package whose conftest carries it."""
    carrying = 'import pytest\npytestmark = pytest.mark.xdist_group("docker")\n'
    for path, text in {
        "tests/plain/test_plain.py": "def test_x(): pass\n",
        "tests/containers/test_db.py": carrying,
        "tests/suite/conftest.py": carrying,
        "tests/suite/deep/test_deep.py": "def test_y(): pass\n",
        "tests/README.md": 'pytest.mark.xdist_group("docker")\n',
    }.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    return tmp_path


def _hook(*roots: str) -> Any:
    return fw._docker_group_needs(lambda _context: roots)


@pytest.mark.parametrize(
    ("paths", "needs"),
    [
        (("tests/plain/test_plain.py",), ()),
        (("tests/plain/test_plain.py::test_x",), ()),
        (("tests/containers/test_db.py::test_q",), ("docker-storage",)),
        (("tests/plain/test_plain.py", "tests/containers/test_db.py"), ("docker-storage",)),
        (("tests/containers/",), ("docker-storage",)),
        (("tests/suite/deep/test_deep.py",), ("docker-storage",)),
        (("tests/suite/deep",), ("docker-storage",)),
        (("tests/gone/test_deleted.py",), ()),
        (("tests/gone/test_deleted.py", "tests/containers/test_db.py"), ("docker-storage",)),
    ],
)
def test_the_docker_group_is_read_from_the_selected_paths(
    group_tree: Path,  # noqa: ARG001
    paths: tuple[str, ...],
    needs: tuple[str, ...],
) -> None:
    selection = check.Selection(check.PATHS, paths)
    assert _hook("tests/")(selection, check.Context()) == needs


def test_the_docker_group_under_a_whole_selection_is_read_from_the_roots(
    group_tree: Path,  # noqa: ARG001
) -> None:
    whole = check.Selection(check.WHOLE)
    assert _hook("tests/plain")(whole, check.Context()) == ()
    assert _hook("tests/containers")(whole, check.Context()) == ("docker-storage",)


def test_a_hook_that_cannot_read_the_tree_answers_no_need(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    selection = check.Selection(check.WHOLE)
    assert _hook("tests/")(selection, check.Context()) == ()
    monkeypatch.setattr(fw, "_probe", lambda argv: (127, "", ""))
    assert _hook("tests/")(selection, check.Context()) == ()


def test_a_check_off_its_venue_has_its_needs_left_unprobed(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    probed: list[str] = []

    def uv_probe() -> str | None:
        probed.append("uv")
        return "uv is not on PATH"

    _on_venue(monkeypatch, False)
    monkeypatch.setitem(check.NEED_PROBES, "uv", uv_probe)
    assert check.main(["run", "live-ca"]) == 0
    assert probed == [] and recorder.calls == []
    needs = check.VENUES[fw.LIVE_CA_VENUE].words
    assert f"check: not run here: live-ca ({needs})" in capsys.readouterr().out.splitlines()


# ---------------------------------------------------------------------------
# Failing tests named from the runners' reports


#: A pytest xunit1 report: a class test, a parametrised id holding a dot, a
#: module whose import fails, a pass, and a failure reported twice.
PYTEST_REPORT_XML = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" errors="1" failures="3" tests="5">
<testcase file="tests/sub/test_a.py" classname="tests.sub.test_a.TestK" name="test_x">
<failure message="assert 1 == 2">assert 1 == 2</failure></testcase>
<testcase file="tests/sub/test_a.py" classname="tests.sub.test_a" name="test_p[a.b]">
<failure message="boom">boom</failure></testcase>
<testcase file="tests/sub/test_broken.py" classname="" name="tests.sub.test_broken">
<error message="collection failure">ImportError</error></testcase>
<testcase file="tests/sub/test_a.py" classname="tests.sub.test_a" name="test_ok" />
<testcase file="tests/sub/test_a.py" classname="tests.sub.test_a.TestK" name="test_x">
<failure message="assert 1 == 2">assert 1 == 2</failure></testcase>
</testsuite></testsuites>
"""

#: A Vitest junit report: a failing test in a group, a file that cannot import, a pass.
VITEST_REPORT_XML = """<?xml version="1.0" encoding="UTF-8" ?>
<testsuites name="vitest tests" tests="3" failures="2" errors="0">
<testsuite name="js/a.test.mjs" tests="2" failures="1">
<testcase classname="js/a.test.mjs" name="grp &gt; fails one" time="0.01">
<failure message="expected 1 to be 2" type="AssertionError">AssertionError</failure>
</testcase>
<testcase classname="js/a.test.mjs" name="grp &gt; passes" time="0.01" />
</testsuite>
<testsuite name="js/b.test.mjs" tests="1" failures="1">
<testcase classname="js/b.test.mjs" name="js/b.test.mjs" time="0">
<failure message="Failed to load url ./missing.mjs">Error</failure>
</testcase>
</testsuite>
</testsuites>
"""


def _write_report(reports: Path, check_id: str, body: str, name: str = "junit.xml") -> None:
    (reports / check_id).mkdir(parents=True, exist_ok=True)
    (reports / check_id / name).write_text(body, encoding="utf-8")


def test_failing_ids_are_read_from_a_pytest_report(tmp_path: Path) -> None:
    _write_report(tmp_path, "pytest", PYTEST_REPORT_XML)
    assert check.failing_tests(BY_ID["pytest"], str(tmp_path)) == (
        "tests/sub/test_a.py::TestK::test_x",
        "tests/sub/test_a.py::test_p[a.b]",
        "tests/sub/test_broken.py",
    )


def test_failing_ids_are_read_from_a_vitest_report(tmp_path: Path) -> None:
    _write_report(tmp_path, "vitest", VITEST_REPORT_XML)
    assert check.failing_tests(BY_ID["vitest"], str(tmp_path)) == (
        "js/a.test.mjs > grp > fails one",
        "js/b.test.mjs",
    )


#: A test module with a class-method failure, a parametrized failure whose id
#: holds a dot, and a pass.
ROUND_TRIP_MODULE = """\
import pytest


class TestK:
    def test_x(self):
        assert 1 == 2


@pytest.mark.parametrize("value", ["a.b", 2])
def test_p(value):
    assert value == 2


def test_ok():
    pass
"""


def test_the_failing_ids_are_the_node_ids_the_installed_pytest_prints(tmp_path: Path) -> None:
    module = tmp_path / "tests" / "sub" / "test_round_trip.py"
    module.parent.mkdir(parents=True)
    module.write_text(ROUND_TRIP_MODULE, encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    reports = tmp_path / "reports"
    flags = [
        part.format(reports=reports, id="pytest") for part in check.REPORT_FLAGS["junit-pytest"]
    ]
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:randomly",
            "-p",
            "no:xdist",
            "-p",
            "no:cacheprovider",
            "-rf",
            "-q",
            *flags,
            "tests/sub/test_round_trip.py",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    printed = tuple(re.findall(r"^FAILED (\S+)", done.stdout, re.MULTILINE))
    assert printed == (
        "tests/sub/test_round_trip.py::TestK::test_x",
        "tests/sub/test_round_trip.py::test_p[a.b]",
    ), done.stdout
    assert check.failing_tests(BY_ID["pytest"], str(reports)) == printed


def test_a_missing_or_broken_report_gives_no_names(tmp_path: Path) -> None:
    pytest_check = BY_ID["pytest"]
    assert check.failing_tests(pytest_check, str(tmp_path)) == ()
    _write_report(tmp_path, "pytest", "")
    assert check.failing_tests(pytest_check, str(tmp_path)) == ()
    _write_report(tmp_path, "pytest", PYTEST_REPORT_XML[:200])
    assert check.failing_tests(pytest_check, str(tmp_path)) == ()
    _write_report(tmp_path, "pytest", PYTEST_REPORT_XML, name="later.xml")
    assert len(check.failing_tests(pytest_check, str(tmp_path))) == 3


def test_a_failed_pytest_names_its_failing_tests(
    recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = "".join(
        f'<testcase file="tests/test_m.py" classname="tests.test_m" name="test_{index}">'
        "<failure>no</failure></testcase>"
        for index in range(7)
    )
    recorder.reports = {
        "run_bounded.py": f"<testsuites><testsuite>{cases}</testsuite></testsuites>"
    }
    recorder.failing = {"run_bounded.py": 1}
    assert check.main(["run", "pytest"]) == 1
    out = capsys.readouterr().out.strip().splitlines()
    shown = ", ".join(f"tests/test_m.py::test_{index}" for index in range(5))
    assert f"check: pytest: failed ({shown}, +2)" in out
    assert out[-1] == f"check: not clean: failed: pytest ({shown}, +2)"


def test_a_check_cut_at_its_bound_names_the_ids_it_left_as_partial(
    recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder.reports = {"tests/pty/": PYTEST_REPORT_XML}
    recorder.failing = {"tests/pty/": 124}
    assert check.main(["run", "pytest-pty"]) == 1
    out = capsys.readouterr().out.strip().splitlines()
    names = "tests/sub/test_a.py::TestK::test_x, tests/sub/test_a.py::test_p[a.b], "
    names += "tests/sub/test_broken.py"
    assert f"check: pytest-pty: failed ({names}; partial, cut at its bound)" in out
    assert out[-1] == f"check: not clean: failed: pytest-pty ({names}; partial, cut at its bound)"


def test_a_failed_check_without_a_report_keeps_its_exit_status(
    recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder.failing = {"ruff check": 1}
    assert check.main(["run", "ruff"]) == 1
    out = capsys.readouterr().out.strip().splitlines()
    assert any(line.startswith("check: ruff: failed (exit 1") for line in out)
    assert out[-1].startswith("check: not clean: failed: ruff")


#: Seven failing pytest cases, more than a line shows.
SEVEN_FAILING = "<testsuites><testsuite>{}</testsuite></testsuites>".format(
    "".join(
        f'<testcase file="tests/test_m.py" classname="tests.test_m" name="test_{index}">'
        "<failure>no</failure></testcase>"
        for index in range(7)
    )
)


def test_reports_dir_keeps_the_reports_and_never_opens_a_temporary_one(
    recorder: Recorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a temporary directory was opened")

    monkeypatch.setattr(check.tempfile, "TemporaryDirectory", refused)
    kept = tmp_path / "kept" / "reports"
    recorder.reports = {"run_bounded.py": SEVEN_FAILING}
    recorder.failing = {"run_bounded.py": 1}
    assert check.main(["run", "pytest", "--reports-dir", str(kept)]) == 1
    assert (kept / "pytest" / "junit.xml").read_text(encoding="utf-8") == SEVEN_FAILING
    outcome = json.loads((kept / "pytest" / "outcome.json").read_text(encoding="utf-8"))
    assert outcome == {"state": "failed", "status": 1, "bound_cut": False}
    assert any(f"--junitxml={kept}/pytest/junit.xml" in argv for argv in recorder.calls)


def test_reports_dir_refuses_a_directory_that_holds_an_earlier_run(
    recorder: Recorder, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kept = tmp_path / "kept"
    _write_report(kept, "pytest", PYTEST_REPORT_XML)
    assert check.main(["run", "pytest", "--reports-dir", str(kept)]) == 2
    assert "is not empty" in last_error_line(capsys)
    assert recorder.calls == []
    # An empty one is taken.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert check.main(["run", "pytest", "--reports-dir", str(empty)]) == 0


def test_failures_lists_every_id_and_agrees_with_the_verdict(
    recorder: Recorder, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kept = tmp_path / "kept"
    recorder.reports = {"run_bounded.py": SEVEN_FAILING}
    recorder.failing = {"run_bounded.py": 1}
    assert check.main(["run", "pytest", "--reports-dir", str(kept)]) == 1
    verdict_line = capsys.readouterr().out.strip().splitlines()[-1]
    assert check.main(["failures", str(kept)]) == 0
    listed = capsys.readouterr().out.strip().splitlines()
    assert listed == sorted(f"tests/test_m.py::test_{index}" for index in range(7))
    assert len(listed) > check.FAILURES_SHOWN
    # The verdict names the first of the same list and counts the rest.
    assert verdict_line == f"check: not clean: failed: pytest ({check._names(tuple(listed))})"
    assert check.main(["failures", str(kept), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["failures"] == listed
    assert data["checks"]["pytest"] == {"state": "failed", "partial": False, "failures": listed}


def test_failures_reads_a_bound_cut_check_without_ids_as_no_verdict(
    recorder: Recorder, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kept = tmp_path / "kept"
    recorder.failing = {"tests/pty/": 124}
    assert check.main(["run", "pytest-pty", "--reports-dir", str(kept)]) == 1
    assert capsys.readouterr().out.strip().splitlines()[-1] == (
        "check: not clean: failed: pytest-pty (no verdict, host bound)"
    )
    assert check.main(["failures", str(kept)]) == 0
    assert capsys.readouterr().out.strip().splitlines() == ["pytest-pty: no verdict, host bound"]
    assert check.main(["failures", str(kept), "--json"]) == 0
    entry = json.loads(capsys.readouterr().out)["checks"]["pytest-pty"]
    assert entry == {"state": "host bound", "partial": False, "failures": []}


def test_failures_lists_a_bound_cut_checks_ids_and_says_partial(
    recorder: Recorder, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kept = tmp_path / "kept"
    recorder.reports = {"tests/pty/": PYTEST_REPORT_XML}
    recorder.failing = {"tests/pty/": 124}
    assert check.main(["run", "pytest-pty", "--reports-dir", str(kept)]) == 1
    capsys.readouterr()
    assert check.main(["failures", str(kept)]) == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        "tests/sub/test_a.py::TestK::test_x",
        "tests/sub/test_a.py::test_p[a.b]",
        "tests/sub/test_broken.py",
        "pytest-pty: partial, cut at its bound",
    ]
    assert check.main(["failures", str(kept), "--json"]) == 0
    entry = json.loads(capsys.readouterr().out)["checks"]["pytest-pty"]
    assert entry["state"] == "failed" and entry["partial"] is True


def test_failures_says_so_for_a_failed_check_that_left_no_ids(
    recorder: Recorder, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kept = tmp_path / "kept"
    recorder.failing = {"run_bounded.py": 2}
    assert check.main(["run", "pytest", "--reports-dir", str(kept)]) == 1
    capsys.readouterr()
    assert check.main(["failures", str(kept)]) == 0
    assert capsys.readouterr().out.strip().splitlines() == [f"pytest: {check.NO_IDS}"]


def test_failures_refuses_a_missing_directory_or_one_without_checks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check.main(["failures", str(tmp_path / "missing")]) == 2
    assert "no such directory" in last_error_line(capsys)
    (tmp_path / "stray").mkdir()
    assert check.main(["failures", str(tmp_path)]) == 2
    assert "holds no check's reports" in last_error_line(capsys)


def test_the_verdict_caps_the_named_failures_at_five() -> None:
    names = tuple(f"tests/test_m.py::test_{index}" for index in range(8))
    outcomes = [
        check.Outcome("pytest", check.FAILED, status=1, failures=names),
        check.Outcome("vitest", check.FAILED, status=1, failures=names[:2]),
        check.Outcome("ruff", check.FAILED, status=1),
    ]
    assert check.verdict(outcomes, (), scoped=False) == (
        f"not clean: failed: pytest ({', '.join(names[:5])}, +3), "
        f"vitest ({', '.join(names[:2])}), ruff (fix: {check.FIX_HINT})"
    )


def test_a_failed_check_that_declares_a_fix_names_it() -> None:
    outcome = check.Outcome("ruff-format", check.FAILED, status=1)
    assert check._line(outcome) == (
        "ruff-format: failed (exit 1; fix: uv run python scripts/check.py quick --fix)"
    )
    assert check.verdict([outcome], (), scoped=False) == (
        "not clean: failed: ruff-format (fix: uv run python scripts/check.py quick --fix)"
    )


def test_a_failed_check_without_a_fix_names_none() -> None:
    outcome = check.Outcome("mypy", check.FAILED, status=1)
    assert check._line(outcome) == "mypy: failed (exit 1)"
    assert check.verdict([outcome], (), scoped=False) == "not clean: failed: mypy"


def test_dropping_the_fix_from_the_row_drops_the_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    _replace(monkeypatch, "ruff-format", fix=())
    outcome = check.Outcome("ruff-format", check.FAILED, status=1)
    assert check._line(outcome) == "ruff-format: failed (exit 1)"
    assert check.verdict([outcome], (), scoped=False) == "not clean: failed: ruff-format"


def test_a_check_off_its_venue_is_named_and_not_run(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _on_venue(monkeypatch, False)
    assert check.main(["full"]) == 0
    assert not recorder.ran("live_ca/gate.py")
    named = "not run here: live-ca (needs linux x86_64 or aarch64)"
    out = capsys.readouterr().out.strip().splitlines()
    assert f"check: {named}" in out
    assert named in out[-1]


def test_the_live_channel_access_venue_is_linux_x86_64_or_aarch64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_probe(*_args: Any) -> tuple[int, str]:
        raise AssertionError("the venue is the platform alone and probes nothing")

    monkeypatch.setattr(kit, "capture", no_probe)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(fw.platform, "machine", lambda: "x86_64")
    assert fw._on_live_ca_venue() is False
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(fw.platform, "machine", lambda: "armv7l")
    assert fw._on_live_ca_venue() is False
    monkeypatch.setattr(fw.platform, "machine", lambda: "aarch64")
    assert fw._on_live_ca_venue() is True
    monkeypatch.setattr(fw.platform, "machine", lambda: "x86_64")
    assert fw._on_live_ca_venue() is True


def test_the_venue_is_the_platform_the_virtual_accelerator_extra_installs_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extra = pyproject["project"]["optional-dependencies"]["virtual-accelerator"]
    markers = {entry.split(";", 1)[1].strip() for entry in extra if ";" in entry}
    assert len(markers) == 1, markers
    found: dict[str, set[str]] = {}
    for key, value in re.findall(r"(sys_platform|platform_machine) == '([^']+)'", markers.pop()):
        found.setdefault(key, set()).add(value)
    assert set(found) == {"sys_platform", "platform_machine"}, found
    (system,) = found["sys_platform"]
    monkeypatch.setattr(kit, "capture", lambda argv: (1, ""))
    monkeypatch.setattr(sys, "platform", system)
    for machine in found["platform_machine"]:
        monkeypatch.setattr(fw.platform, "machine", lambda machine=machine: machine)
        assert fw._on_live_ca_venue() is True, machine
    monkeypatch.setattr(fw.platform, "machine", lambda: "amd64")
    assert fw._on_live_ca_venue() is False


def test_live_ca_on_its_platform_without_the_extra_is_refused(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _on_venue(monkeypatch, True)
    monkeypatch.setitem(check.NEED_PROBES, "va-extra", fw._need_va_extra)
    monkeypatch.setattr(kit, "capture", lambda argv: (1, ""))
    assert check.main(["run", "live-ca"]) == 2
    assert "uv sync --extra virtual-accelerator" in capsys.readouterr().err
    assert check.main(["full"]) == 2
    assert "uv sync --extra virtual-accelerator" in capsys.readouterr().err
    assert recorder.calls == []


def test_live_ca_off_its_platform_probes_nothing(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def capture(argv: Sequence[str]) -> tuple[int, str]:
        if tuple(argv) == fw.LIVE_CA_PROBE:
            raise AssertionError("the extra is probed only where live-ca runs")
        return 0, ""

    _on_venue(monkeypatch, False)
    monkeypatch.setitem(check.NEED_PROBES, "va-extra", fw._need_va_extra)
    monkeypatch.setattr(kit, "capture", capture)
    assert check.main(["full"]) == 0
    assert not recorder.ran("live_ca/gate.py")


def test_the_need_probe_imports_what_the_live_gate_requires() -> None:
    tree = ast.parse((REPO_ROOT / "scripts/va/live_ca/gate.py").read_text(encoding="utf-8"))
    required = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "PVA_REQUIRED_MODULES" for t in node.targets)
    )
    statement = ast.parse(fw.LIVE_CA_PROBE[-1]).body
    assert len(statement) == 1 and isinstance(statement[0], ast.Import)
    assert tuple(alias.name for alias in statement[0].names) == tuple(required)


def test_full_without_the_docs_extra_is_refused(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    probed: list[tuple[str, ...]] = []

    def failing(argv: Any) -> tuple[int, str]:
        probed.append(tuple(argv))
        return 1, ""

    monkeypatch.setattr(kit, "capture", failing)
    monkeypatch.setitem(check.NEED_PROBES, "docs-extra", fw._need_docs_extra)
    assert check.main(["full"]) == 2
    assert "uv sync --extra docs" in capsys.readouterr().err
    assert probed == [fw.DOCS_EXTRA_PROBE]
    assert recorder.calls == []


def test_full_with_the_docs_extra_plans_the_docs_build(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(check.NEED_PROBES, "docs-extra", fw._need_docs_extra)
    assert check.main(["full"]) == 0
    assert [*fw.UV_RUN, "make", "html", "SPHINXOPTS=-W --keep-going"] in recorder.calls


@pytest.mark.usefixtures("recorder")
def test_quick_does_not_ask_for_the_docs_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(check.NEED_PROBES, "docs-extra", lambda: "refused")
    assert check.main(["quick"]) == 0


def stub(directory: Path, name: str, body: str) -> None:
    path = directory / name
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def stub_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A PATH holding only a stub ``uv`` and ``git``, under an empty root with JS deps."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub(bin_dir, "uv", f'echo "$@" >> "{tmp_path}/uv.log"\necho stub uv says hello')
    stub(bin_dir, "git", "echo false")
    (tmp_path / "node_modules").mkdir()
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    monkeypatch.setenv("PATH", str(bin_dir))
    return bin_dir


def test_a_tier_without_node_is_refused_and_names_the_install(
    stub_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recorder = Recorder()
    monkeypatch.setattr(kit, "run", recorder)
    assert check.main(["quick"]) == 2
    install = "the Node toolchain is not installed: install Node, then run npm ci"
    refused = "tsc, eslint, prettier, vitest"
    assert f"check: refused: {refused} ({install})" in capsys.readouterr().err
    probes = {shlex.join(argv[1:]) for argv in _declared_argvs() if argv[:1] == ("uv",)}
    log = tmp_path / "uv.log"
    logged = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    assert set(logged) <= probes, logged
    assert recorder.calls == []
    stub(stub_path, "node", "exit 0")
    stub(stub_path, "npm", "exit 0")
    _lockfiles(tmp_path, installed="1.0.0")
    assert fw._need_node() is None
    (tmp_path / "node_modules/.package-lock.json").unlink()
    (tmp_path / "node_modules").rmdir()
    answer = fw._need_node() or ""
    assert recorder.calls == [["npm", "ci"]]
    assert "node_modules/.package-lock.json is absent" in answer


# ---------------------------------------------------------------------------
# Provisioning: the needs put the tree's pins in place before any check runs


def _declared_argvs() -> list[tuple[str, ...]]:
    """Every argv the checks modules declare: each module-level tuple of words
    (and each step of a tuple of them), every check's argv and every fix."""
    found: list[tuple[str, ...]] = []
    for module in check.DECLARED.modules.values():
        for value in vars(module).values():
            if not isinstance(value, tuple):
                continue
            steps = value if value and all(isinstance(v, tuple) for v in value) else (value,)
            found += [s for s in steps if s and all(isinstance(w, str) for w in s)]
    for declared in check.CHECKS:
        found += [declared.argv, *declared.fix]
    return found


def _assert_never_relocks(argv: Sequence[str]) -> None:
    if tuple(argv[:2]) == ("uv", "run"):
        assert argv[2] == "--frozen", argv


def test_every_declared_uv_run_never_relocks() -> None:
    """A plain ``uv run`` rewrites a stale uv.lock, and the lockfile check must
    judge it as the tree left it."""
    argvs = _declared_argvs()
    assert fw.CLAUDE_PIN_PROBE in argvs
    assert BY_ID["pytest"].argv in argvs
    for argv in argvs:
        _assert_never_relocks(argv)


def test_every_resolved_uv_run_never_relocks() -> None:
    """The commands a tier starts, wrappers such as the bound included, keep
    the declared argvs' ``--frozen``."""
    for tier in check.TIERS:
        resolved = check.resolve([tier])
        assert any("scripts/run_bounded.py" in argv for argv in resolved), tier
        for argv in resolved:
            _assert_never_relocks(argv)


def test_every_declared_uv_run_never_relocks__mutation_drops_frozen() -> None:
    relocking = tuple(part for part in fw.CLAUDE_PIN_PROBE if part != "--frozen")
    with pytest.raises(AssertionError):
        _assert_never_relocks(relocking)


def test_no_check_sets_uv_frozen_for_its_children() -> None:
    """Under ``UV_FROZEN`` the lockfile check validates the lock and no longer
    judges whether it is stale."""
    for script in sorted((REPO_ROOT / "scripts").glob("*check*.py")):
        assert "UV_FROZEN" not in script.read_text(encoding="utf-8"), script


def test_the_pin_probe_runs_the_resolver() -> None:
    assert fw.CLAUDE_PIN_PROBE[3:] == ("python", "scripts/pinned_claude.py")
    assert (REPO_ROOT / fw.CLAUDE_PIN_PROBE[-1]).is_file()


def test_the_test_sweep_needs_the_pin() -> None:
    assert BY_ID["pytest"].needs == ("free-space", "uv", "install-current", "claude-pin")


def _runs_pytest(c: Any) -> bool:
    return "pytest" in c.argv


def test_free_space_is_the_first_need_of_every_check_that_writes() -> None:
    writes = [
        c
        for c in check.CHECKS
        if c.kind in ("tests", "build") or "node" in c.needs or _runs_pytest(c)
    ]
    assert writes
    assert [c.id for c in writes if c.needs[:1] != ("free-space",)] == []


def test_every_pytest_run_on_the_synced_venv_needs_a_current_install() -> None:
    synced = [
        c
        for c in check.CHECKS
        if _runs_pytest(c)
        and tuple(c.argv[:3]) == fw.UV_RUN
        and "--isolated" not in c.argv
        and c.kind != "invariant"
    ]
    assert {c.id for c in synced} >= {"pytest", "pytest-pty", "pytest-wallclock", "app-check-js"}
    assert [c.id for c in synced if "install-current" not in c.needs] == []


def test_a_check_that_writes_nothing_runs_under_a_free_space_fault(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(check.NEED_PROBES, "free-space", _faulting("free space", "1 MiB free"))
    assert check.main(["run", "lockfile", "ruff"]) == 0
    assert recorder.ran("uv lock --check") and recorder.ran("ruff check .")


def test_a_shard_narrows_the_roots_the_docker_hook_reads() -> None:
    assert fw._unit_roots(check.Context(shard="cli-a")) == ["tests/cli"]
    assert fw._unit_roots(check.Context()) == list(fw.UNIT_SELECTION.roots)
    assert fw._pytest_paths(BY_ID["pytest-wallclock"].argv) == ["tests/integration"]


def test_docker_storage_is_derived_from_the_selection_never_declared() -> None:
    assert [c.id for c in check.CHECKS if "docker-storage" in c.needs] == []
    assert {c.id for c in check.CHECKS if c.selected_needs} == {"pytest", "pytest-wallclock"}


@pytest.mark.usefixtures("recorder")
def test_the_pin_goes_first_on_path_before_any_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = tmp_path / "pin"
    pin.mkdir()
    probed: list[tuple[str, ...]] = []

    def probe(argv: Sequence[str]) -> tuple[int, str, str]:
        probed.append(tuple(argv))
        return 0, f"{pin}\n", ""

    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    monkeypatch.setattr(fw, "_probe", probe)
    monkeypatch.setitem(check.NEED_PROBES, "claude-pin", fw._need_claude_pin)
    assert check.main(["quick"]) == 0
    assert os.environ["PATH"].startswith(str(pin) + os.pathsep)
    assert [argv for argv in probed if argv[0] != "git"] == [fw.CLAUDE_PIN_PROBE]


@pytest.mark.parametrize(
    ("answer", "refusal"),
    [
        (
            (
                1,
                "",
                "This project pins Claude Code X and none was found.\n"
                "  npm install -g @anthropic-ai/claude-code@X\n"
                "then run again.\n",
            ),
            "This project pins Claude Code X and none was found. "
            "npm install -g @anthropic-ai/claude-code@X then run again.",
        ),
        ((0, "not a directory\n", ""), "printed no directory"),
        ((3, "", ""), "exited 3"),
    ],
    ids=["refused", "no-directory", "silent"],
)
def test_no_pin_is_a_refusal_and_nothing_runs(
    recorder: Recorder,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answer: tuple[int, str, str],
    refusal: str,
) -> None:
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    monkeypatch.setattr(fw, "_probe", lambda argv: answer)
    monkeypatch.setitem(check.NEED_PROBES, "claude-pin", fw._need_claude_pin)
    assert check.main(["quick"]) == 2
    assert recorder.calls == []
    err = capsys.readouterr().err
    (line,) = (line for line in err.splitlines() if line.startswith("check: pytest: refused ("))
    assert refusal in line


_LOCK = {
    "name": "fixture",
    "lockfileVersion": 3,
    "packages": {
        "": {"name": "fixture", "devDependencies": {"a": "1.0.0"}},
        "node_modules/a": {"version": "1.0.0", "integrity": "sha512-a", "dev": True},
    },
}


def _lockfiles(root: Path, *, installed: str | None) -> None:
    """``package-lock.json`` under *root*, and npm's hidden lockfile recording
    package ``a`` at *installed*, or no ``node_modules`` when ``None``."""
    (root / "package-lock.json").write_text(json.dumps(_LOCK), encoding="utf-8")
    if installed is None:
        return
    hidden = json.loads(json.dumps(_LOCK))
    del hidden["packages"][""]
    hidden["packages"]["node_modules/a"]["version"] = installed
    (root / "node_modules").mkdir(exist_ok=True)
    (root / "node_modules/.package-lock.json").write_text(json.dumps(hidden), encoding="utf-8")


@pytest.fixture
def node_need(recorder: Recorder, monkeypatch: pytest.MonkeyPatch) -> Recorder:
    """The real ``node`` need, with ``node`` and ``npm`` found and the recorder
    standing in for npm."""
    monkeypatch.setitem(check.NEED_PROBES, "node", fw._need_node)
    scoped(monkeypatch, fw, "shutil", which=lambda name: f"/usr/bin/{name}")
    return recorder


def test_npm_ci_does_not_run_when_node_modules_is_current(
    node_need: Recorder, tmp_path: Path
) -> None:
    _lockfiles(tmp_path, installed="1.0.0")
    assert check.main(["quick"]) == 0
    assert ["npm", "ci"] not in node_need.calls


def test_npm_ci_runs_before_any_check_when_node_modules_is_stale(
    node_need: Recorder, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _lockfiles(tmp_path, installed="0.9.0")
    assert check.main(["quick"]) == 2
    assert node_need.calls[0] == ["npm", "ci"]
    assert ["uv", "lock", "--check"] not in node_need.calls
    captured = capsys.readouterr()
    assert "check: node: node_modules/a differs from package-lock.json; npm ci" in captured.out
    assert "node_modules still differs from package-lock.json after npm ci" in captured.err


def test_a_failed_npm_ci_is_a_refusal(
    node_need: Recorder, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _lockfiles(tmp_path, installed="0.9.0")
    node_need.failing = {"npm ci": 1}
    assert check.main(["quick"]) == 2
    assert node_need.calls == [["npm", "ci"]]
    assert "npm ci failed (exit 1): node_modules/a differs" in capsys.readouterr().err


def test_a_run_without_uv_is_refused(stub_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (stub_path / "uv").unlink()
    assert check.main(["run", "lockfile"]) == 2
    assert "uv is not on PATH" in capsys.readouterr().err


@pytest.mark.usefixtures("stub_path")
def test_a_pytest_check_leaves_its_output_on_the_callers_stdout(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    assert check.main(["run", "pytest-pty", "--", "-q"]) == 0
    assert "stub uv says hello" in capfd.readouterr().out
    probe, logged = (tmp_path / "uv.log").read_text(encoding="utf-8").strip().splitlines()
    assert probe == shlex.join(fw.INSTALLED_VERSIONS_PROBE[1:])
    pty = shlex.join(BY_ID["pytest-pty"].argv)
    command = f"{shlex.join(kit.UV_RUN[1:])} python scripts/run_bounded.py 600 -- {pty} -q"
    written = re.fullmatch(re.escape(command) + r" --junitxml=(\S+) -o junit_family=xunit1", logged)
    assert written, logged
    assert written[1].endswith("/pytest-pty/junit.xml")


def test_run_refuses_an_unknown_check(
    recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check.main(["run", "ruff", "pylint"]) == 2
    assert "unknown check: pylint" in capsys.readouterr().err
    assert recorder.calls == []


@pytest.mark.parametrize(
    "flags",
    [
        ["-m", "slow"],
        ["-k", "spinner"],
        ["--ignore=tests/cli"],
        ["--deselect=tests/cli/test_main.py::test_help"],
        ["tests/cli"],
        ["-n"],
        ["-n", "tests/cli"],
        ["-x"],
        ["--junitxml=report.xml"],
        ["-o", "junit_family=xunit2"],
        ["--reporter=junit"],
    ],
)
def test_run_refuses_a_flag_that_selects(
    recorder: Recorder, capsys: pytest.CaptureFixture[str], flags: list[str]
) -> None:
    assert check.main(["run", "pytest", "--", *flags]) == 2
    assert "not an execution flag" in capsys.readouterr().err
    assert recorder.calls == []


def test_run_refuses_a_report_flag_for_vitest(
    recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check.main(["run", "vitest", "--", "--reporter=junit"]) == 2
    assert "not an execution flag" in capsys.readouterr().err
    assert recorder.calls == []


#: A flag pytest counts, so passing it again raises or lowers the level once more.
_COUNTED_VERBOSITY = re.compile(r"-v+|-q+|--verbose|--quiet")


def test_the_full_tier_does_not_double_the_configured_verbosity() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    addopts = shlex.split(pyproject["tool"]["pytest"]["ini_options"]["addopts"])
    configured = {word for word in addopts if _COUNTED_VERBOSITY.fullmatch(word)}
    assert configured, "addopts states no verbosity; this test pins nothing"
    repeated = {
        check_id: sorted(configured.intersection(flags))
        for check_id, flags in check._tier_flags("full").items()
        if configured.intersection(flags)
    }
    assert repeated == {}


def test_run_passes_execution_flags_to_the_pytest_checks_only(recorder: Recorder) -> None:
    flags = ["-q", "-n", "4", "--cov=src/osprey", "--cov-report=xml", "--maxfail=1", "-nauto"]
    assert check.main(["run", "ruff", "pytest", "--", *flags]) == 0
    ruff, sweep = recorder.calls
    assert ruff == [*fw.UV_RUN, "ruff", "check", "."]
    dist = fw.UNIT_SELECTION.dist
    assert sweep[:-3][-len(flags) - len(dist) :] == [*flags, *dist]
    assert sweep[-3].endswith("/pytest/junit.xml") and sweep[-2:] == ["-o", "junit_family=xunit1"]
    assert check.main(["run", "ruff", "--", "-v"]) == 2


@pytest.mark.usefixtures("recorder")
def test_run_needs_a_base_for_the_checks_that_judge_a_range(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert check.main(["run", "changelog", "plugin-version"]) == 2
    assert "changelog, plugin-version: needs --base BASE" in capsys.readouterr().err
    assert check.main(["run", "plugin-version"]) == 2
    assert "plugin-version: needs --base BASE" in capsys.readouterr().err


def test_fix_lets_ruff_write_before_the_checks_and_only_in_quick(
    recorder: Recorder,
) -> None:
    assert check.main(["quick", "--fix"]) == 0
    assert recorder.calls[:4] == [
        [*fw.UV_RUN, "ruff", "check", ".", "--fix"],
        [*fw.UV_RUN, "ruff", "format", "."],
        ["npm", "run", "format"],
        ["uv", "lock", "--check"],
    ]
    assert [list(argv) for argv in check.FIX_COMMANDS] == recorder.calls[:3]
    with pytest.raises(SystemExit) as refused:
        check.main(["full", "--fix"])
    assert refused.value.code == 2


@pytest.mark.usefixtures("any_base")
def test_fix_runs_only_the_fixes_of_the_checks_the_range_touches(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kit, "ROOT", REPO_ROOT)
    monkeypatch.setattr(
        check, "touched", lambda base, worktree=False, scope=False: ["scripts/check.py"]
    )
    monkeypatch.setattr(check, "repository_files", lambda worktree=False: FILES)
    assert check.main(["quick", "--changed", "B", "--fix"]) == 0
    assert not recorder.ran("npm run format")
    assert recorder.calls[:2] == [
        [*fw.UV_RUN, "ruff", "check", ".", "--fix"],
        [*fw.UV_RUN, "ruff", "format", "."],
    ]

    # A fix declared on a scoped check runs only when the range touches its scope.
    fixing = dataclasses.replace(BY_ID["eslint"], fix=(("npm", "run", "lint:fix"),))
    checks = tuple(fixing if c.id == "eslint" else c for c in check.CHECKS)
    monkeypatch.setattr(check, "CHECKS", checks)
    recorder.calls.clear()
    assert check.main(["quick", "--changed", "B", "--fix"]) == 0
    assert not recorder.ran("npm run lint:fix")
    monkeypatch.setattr(
        check, "touched", lambda base, worktree=False, scope=False: [WT + "settings.js"]
    )
    recorder.calls.clear()
    assert check.main(["quick", "--changed", "B", "--fix"]) == 0
    assert recorder.calls[2] == ["npm", "run", "lint:fix"]


@pytest.mark.usefixtures("any_base")
@pytest.mark.parametrize("flags", [[], ["--base", "B"]])
def test_the_working_tree_flag_needs_a_changed_range(
    flags: list[str], recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check.main(["quick", "--worktree", *flags]) == 2
    assert recorder.calls == []
    assert "--worktree needs --changed BASE" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The checks implemented in the command


def test_a_redirect_without_its_stub_page_is_reported(tmp_path: Path) -> None:
    (tmp_path / "guides").mkdir()
    (tmp_path / "guides" / "old.html").write_text("", encoding="utf-8")
    assert fw.missing_redirect_stubs(["guides/old", "guides/lost"], tmp_path) == ["guides/lost"]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("# Tests\nuv run pytest tests/ -n 4 --dist loadgroup\n", id="one-line"),
        pytest.param(
            "intro\npython -m pytest tests/ \\\n  --ignore=tests/e2e \\\n  -n auto\n",
            id="a-continued-sweep-command-is-read-as-one-line",
        ),
    ],
)
def test_a_hand_typed_parallel_sweep_is_named_with_its_line(text: str) -> None:
    assert fw.hand_typed_sweeps({"doc.md": text}, exceptions={}) == [
        "doc.md:2: a hand-typed parallel sweep; name scripts/check.py (quick, full, run pytest)"
    ]


def test_a_serial_line_a_check_py_line_and_flag_prose_pass() -> None:
    text = (
        "pytest tests/x.py -v\n"
        "uv run python scripts/check.py run pytest -- -n 4\n"
        "A test that flakes under `-n 4` shares state.\n"
    )
    assert fw.hand_typed_sweeps({"doc.md": text}, exceptions={}) == []


def test_an_exception_that_matches_no_line_is_named() -> None:
    held = "pytest tests/e2e/ -n 4 --dist loadfile"
    exceptions = {("doc.md", held): "the e2e lane", ("doc.md", "pytest gone -n 2"): "stale"}
    assert fw.hand_typed_sweeps({"doc.md": f"It runs `{held}`.\n"}, exceptions=exceptions) == [
        "stale exception: doc.md: pytest gone -n 2"
    ]


def test_an_exception_whose_document_is_gone_is_named() -> None:
    exceptions = {("gone.md", "pytest tests/e2e/ -n 4"): "the e2e lane"}
    assert fw.hand_typed_sweeps({"doc.md": "prose\n"}, exceptions=exceptions) == [
        "stale exception: gone.md: pytest tests/e2e/ -n 4"
    ]


def test_a_document_that_is_not_utf8_is_named(tmp_path: Path) -> None:
    (tmp_path / "good.md").write_text("prose\n", encoding="utf-8")
    (tmp_path / "bad.rst").write_bytes("caf\xe9\n".encode("latin-1"))
    texts, unreadable = fw.read_doc_texts(["bad.rst", "good.md"], tmp_path)
    assert texts == {"good.md": "prose\n"}
    assert unreadable == ["bad.rst"]


def test_the_sweep_guard_reads_documents_only() -> None:
    assert selected("quick", "src/osprey/cli/main.py")["hand-typed-sweeps"].state == (
        check.NOT_TOUCHED
    )
    assert selected("quick", "tests/README.md")["hand-typed-sweeps"].state != check.NOT_TOUCHED
    assert selected("quick", "docs/source/index.rst")["hand-typed-sweeps"].state != (
        check.NOT_TOUCHED
    )


def test_the_tree_has_no_hand_typed_sweep() -> None:
    read = fw.tracked_doc_texts()
    assert read is not None, "git ls-files failed"
    texts, unreadable = read
    assert texts, "no tracked *.md or *.rst file was read"
    assert unreadable == []
    assert fw.hand_typed_sweeps(texts) == []


@pytest.mark.usefixtures("recorder")
def test_the_docs_check_fails_when_a_redirect_stub_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kit, "capture", lambda argv: (0, "old/page\n"))
    assert check.main(["run", "docs"]) == 1
    stub_page = tmp_path / fw.DOCS_HTML / "old" / "page.html"
    stub_page.parent.mkdir(parents=True)
    stub_page.write_text("", encoding="utf-8")
    assert check.main(["run", "docs"]) == 0


def test_the_docs_check_cleans_the_build_tree_before_it_builds(
    recorder: Recorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    where: list[Path | None] = []

    def placed(argv: Any, cwd: Path | None = None) -> int:
        where.append(cwd)
        return recorder(argv, cwd)

    monkeypatch.setattr(kit, "run", placed)
    assert check.main(["run", "docs"]) == 0
    assert recorder.calls == [
        [*fw.UV_RUN, "make", "clean"],
        [*fw.UV_RUN, "make", "html", "SPHINXOPTS=-W --keep-going"],
    ]
    assert where == [tmp_path / "docs", tmp_path / "docs"]

    recorder.calls.clear()
    recorder.failing = {"make clean": 2}
    assert check.main(["run", "docs"]) == 1
    assert recorder.calls == [[*fw.UV_RUN, "make", "clean"]]


@pytest.mark.parametrize("check_id", ["pytest", "pytest-pty"])
def test_a_pytest_check_prunes_stale_bytecode_before_it_runs(
    check_id: str, recorder: Recorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "src" / "osprey"
    removed = package / "removed" / "inner"
    kept = package / "kept"
    outside = tmp_path / "tests" / "__pycache__"
    for cache in (removed / "__pycache__", kept / "__pycache__", outside):
        cache.mkdir(parents=True)
        (cache / "module.cpython-311.pyc").write_bytes(b"")
    (kept / "module.py").write_text("", encoding="utf-8")
    seen: list[bool] = []

    def running(argv: Any, cwd: Path | None = None) -> int:
        seen.append((package / "removed").exists())
        return recorder(argv, cwd)

    monkeypatch.setattr(kit, "run", running)
    assert check.main(["run", check_id]) == 0
    assert seen == [False]
    assert (kept / "module.py").is_file() and not (kept / "__pycache__").exists()
    assert outside.is_dir()


def test_a_check_that_imports_nothing_leaves_the_bytecode(
    recorder: Recorder, tmp_path: Path
) -> None:
    cache = tmp_path / "src" / "osprey" / "kept" / "__pycache__"
    cache.mkdir(parents=True)
    assert check.main(["run", "lockfile"]) == 0
    assert recorder.ran("uv lock --check") and cache.is_dir()


def test_the_package_check_builds_into_an_empty_dist(
    recorder: Recorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = tmp_path / "dist" / "osprey-0.0.1.tar.gz"
    stale.parent.mkdir()
    stale.write_text("", encoding="utf-8")
    seen: list[bool] = []

    def building(argv: Any, cwd: Path | None = None) -> int:
        if list(argv) == ["uv", "build"]:
            seen.append(stale.exists())
            (tmp_path / "dist").mkdir()
            (tmp_path / "dist" / "osprey-1.0.tar.gz").write_text("", encoding="utf-8")
            (tmp_path / "dist" / "osprey_connectors-1.0-py3-none-any.whl").write_text("")
        return recorder(argv, cwd)

    monkeypatch.setattr(kit, "run", building)
    assert check.main(["run", "package"]) == 0
    assert seen == [False]
    build, twine, connectors, venv, install, probe, *rest = recorder.calls
    optimizer_build, optimizer_venv, optimizer_install, optimizer_probe, *rest = rest
    facility_build, facility_twine, facility_venv, facility_install, *rest = rest
    facility_walk, facility_version, *rest = rest
    pyaml_build, pyaml_venv, pyaml_install, pyaml_probe = rest
    assert twine == [
        "uvx",
        "twine",
        "check",
        "dist/osprey-1.0.tar.gz",
        "dist/osprey_connectors-1.0-py3-none-any.whl",
    ]
    assert connectors == ["uv", "build", "--package", "osprey-connectors"]
    python = f"{venv[2]}/bin/python"
    assert venv[:2] == ["uv", "venv"] and not Path(venv[2]).exists()
    assert Path(venv[2]).parent == Path(pyaml_venv[2]).parent
    assert install == [
        "uv",
        "pip",
        "install",
        "--python",
        python,
        "dist/osprey_connectors-1.0-py3-none-any.whl",
    ]
    assert probe == [python, "-I", fw.LEAN_IMPORT_WALK, "connectors"]
    assert facility_build == ["uv", "build", "--package", "osprey-facility"]
    # Globs no built file matches pass through as written; the extra is its own part.
    assert facility_twine == [
        *("uvx", "twine", "check"),
        *("dist/osprey_facility-*.tar.gz", "dist/osprey_facility-*.whl"),
    ]
    facility_python = f"{facility_venv[2]}/bin/python"
    assert Path(facility_venv[2]).parent == Path(venv[2]).parent
    assert facility_python != python, "the facility walk needs a venv of its own"
    assert facility_install == [
        *("uv", "pip", "install", "--python", facility_python, "--find-links", "dist"),
        "dist/osprey_connectors-1.0-py3-none-any.whl",
        *("dist/osprey_facility-*.whl", "osprey-facility[mml]"),
    ]
    assert facility_walk == [facility_python, "-I", fw.LEAN_IMPORT_WALK, "facility"]
    assert facility_version == [facility_python, "-I", "-c", fw.FACILITY_VERSION_PROBE]
    assert pyaml_build == ["uv", "build", "--package", "pyaml-cs-osprey"]
    pyaml_python = f"{pyaml_venv[2]}/bin/python"
    assert pyaml_install[:5] == ["uv", "pip", "install", "--python", pyaml_python]
    # A glob no built file matches is passed on as written, for the step to fail on.
    assert "dist/osprey_framework-*.whl" in pyaml_install
    assert "dist/osprey_facility-*.whl" in pyaml_install
    assert pyaml_probe == [pyaml_python, "-c", fw.PYAML_WHEEL_PROBE]
    assert optimizer_build == ["uv", "build", "--package", "osprey-optimizer"]
    optimizer_python = f"{optimizer_venv[2]}/bin/python"
    assert Path(optimizer_venv[2]).parent == Path(venv[2]).parent
    # The base wheel is installed beside the connectors wheel alone, never the framework's.
    assert "dist/osprey_connectors-1.0-py3-none-any.whl" in optimizer_install
    assert not any("osprey_framework" in part for part in optimizer_install)
    assert optimizer_probe == [optimizer_python, "-c", fw.OPTIMIZER_BASE_PROBE]


def test_the_package_check_stops_at_the_first_failing_step(recorder: Recorder) -> None:
    recorder.failing = {"pyaml-cs-osprey": 3}
    assert check.main(["run", "package"]) == 1
    assert recorder.calls[-1] == ["uv", "build", "--package", "pyaml-cs-osprey"]


def test_the_package_check_reads_twines_exit_and_stops(recorder: Recorder) -> None:
    recorder.failing = {"twine check": 1}
    assert check.main(["run", "package"]) == 1
    assert [argv[:2] for argv in recorder.calls] == [["uv", "build"], ["uvx", "twine"]]


# ---------------------------------------------------------------------------
# The declaration as data


def test_list_json_round_trips(capsys: pytest.CaptureFixture[str]) -> None:
    assert check.main(["list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)

    def rebuilt(item: dict[str, Any]) -> Any:
        fields = {
            key: tuple(value) if isinstance(value, list) else value for key, value in item.items()
        }
        fix = tuple(tuple(argv) for argv in item["fix"])
        worktree = tuple(tuple(line) for line in item["worktree"])
        return check.Check(
            **{**fields, "tiers": frozenset(item["tiers"]), "fix": fix, "worktree": worktree}
        )

    derived = {
        item["id"]: item["scope"] for item in data["checks"] if BY_ID[item["id"]].derive_scope
    }
    assert derived == {"canopy-contract": list(canopy.contract_scope(check.repository_files()))}
    declared = [{**item, "scope": []} if item["id"] in derived else item for item in data["checks"]]
    assert tuple(rebuilt(item) for item in declared) == check.CHECKS
    assert "touched" not in data
    lanes = tuple(
        check.Lane(
            i["job"],
            i["why"],
            tuple(i["scope"]),
            i["prefix"],
            None if i["modules"] is None else tuple(i["modules"]),
            i["id"],
        )
        for i in data["lanes"]
    )
    assert lanes == check.LANES
    assert data["tiers"] == ["quick", "full"]
    unit = data["unit_selection"]
    assert [tuple(pair) for pair in unit["ignores"]] == list(fw.UNIT_SELECTION.ignores)
    assert unit["marker"] == fw.UNIT_SELECTION.marker


@pytest.mark.usefixtures("any_base")
@pytest.mark.parametrize(
    ("changed", "hit"),
    [("src/osprey/runtime/budget.py", True), ("docs/source/index.rst", False)],
)
def test_list_changed_names_the_checks_and_lanes_a_range_touches(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], changed: str, hit: bool
) -> None:
    monkeypatch.setattr(check, "touched", lambda base, worktree=False, scope=False: [changed])
    assert check.main(["list", "--changed", "B", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    touched = data["touched"]
    assert ("pytest-wallclock" in touched) is hit
    assert ("deploy-e2e" in touched) is hit
    assert "lockfile" in touched and "pytest-pty" not in touched
    assert check.main(["list", "--changed", "B"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == f"touched: {', '.join(touched)}"
    assert [line for line in lines if line.startswith("widened: ")] == [
        f"widened: {name}: {reason}" for name, reason in data["widened"].items()
    ]
    assert check.resolve(["list", "--changed", "B"]) == []


@pytest.mark.usefixtures("any_base")
def test_list_changed_carries_the_widening(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(kit, "ROOT", REPO_ROOT)
    monkeypatch.setattr(check, "touched", lambda base, worktree=False, scope=False: ["uv.lock"])
    monkeypatch.setattr(check, "repository_files", lambda worktree=False: FILES)
    assert check.main(["list", "--changed", "B", "--json"]) == 0
    widened = json.loads(capsys.readouterr().out)["widened"]
    assert widened["pytest"] == f"uv.lock: {fw.WIDENS_PROJECT}"
    assert check.main(["list", "--changed", "B"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert f"widened: pytest: uv.lock: {fw.WIDENS_PROJECT}" in lines
    assert lines[-1].startswith("touched: ")


@pytest.mark.usefixtures("any_base")
def test_a_widened_run_says_which_file_widened_it_before_running(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(kit, "ROOT", REPO_ROOT)
    monkeypatch.setattr(check, "touched", lambda base, worktree=False, scope=False: ["uv.lock"])
    monkeypatch.setattr(check, "repository_files", lambda worktree=False: FILES)
    before_first_run: list[str] = []

    def run(argv: Any, cwd: Path | None = None) -> int:
        if not before_first_run:
            before_first_run.append(capsys.readouterr().out)
        return recorder(argv, cwd)

    monkeypatch.setattr(kit, "run", run)
    assert check.main(["quick", "--changed", "B"]) == 0
    header = f"check: pytest: widened by uv.lock: {fw.WIDENS_PROJECT}"
    assert header in before_first_run[0].splitlines()
    assert header not in capsys.readouterr().out


@pytest.mark.usefixtures("any_base")
def test_list_changed_names_the_path_that_widened_a_runner(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A root-level tests/ helper has no mirror, so the unit sweep runs whole;
    the listing says which changed path did that."""
    changed = ["tests/test_wait_ceilings.py", "tests/_live.py"]
    monkeypatch.setattr(kit, "ROOT", REPO_ROOT)
    monkeypatch.setattr(check, "touched", lambda base, worktree=False, scope=False: changed)
    monkeypatch.setattr(check, "repository_files", lambda worktree=False: FILES)
    assert check.main(["list", "--changed", "B", "--json"]) == 0
    reason = f"tests/_live.py: {fw.WIDENS_UNMIRRORED}"
    assert json.loads(capsys.readouterr().out)["widened"] == {"pytest": reason}
    assert check.main(["list", "--changed", "B"]) == 0
    assert f"widened: pytest: {reason}" in capsys.readouterr().out


@pytest.mark.usefixtures("repo")
def test_list_changed_refuses_a_base_that_does_not_resolve(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert check.main(["list", "--changed", "no-such-ref"]) == 2
    assert "no-such-ref does not resolve" in capsys.readouterr().err


def test_list_filters_by_tier(capsys: pytest.CaptureFixture[str]) -> None:
    assert check.main(["list", "--tier", "quick", "--json"]) == 0
    listed = [item["id"] for item in json.loads(capsys.readouterr().out)["checks"]]
    assert listed == [c.id for c in check.CHECKS if "quick" in c.tiers]
    assert check.main(["list", "--tier", "quick"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == listed


def test_the_command_needs_only_the_standard_library() -> None:
    # -I ignores the environment and the user site; -S leaves site-packages off the path.
    done = subprocess.run(
        [sys.executable, "-I", "-S", str(REPO_ROOT / "scripts" / "check.py"), "list"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[0].split()[:3] == ["lockfile", "invariant", "quick,full"]


# ---------------------------------------------------------------------------
# Checks the retired shell gates ran that CI's lint job also runs


def test_a_tracked_file_that_is_gitignored_fails_and_is_named(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    listings: list[tuple[str, ...]] = []

    def listing(argv: Any) -> tuple[int, str]:
        listings.append(tuple(argv))
        return 0, "build/kept.txt\n"

    monkeypatch.setattr(kit, "capture", listing)
    assert check.main(["run", "tracked-ignored"]) == 1
    assert listings == [fw.TRACKED_IGNORED]
    assert fw.TRACKED_IGNORED == ("git", "ls-files", "-ci", "--exclude-standard")
    assert "build/kept.txt" in capsys.readouterr().out
    assert recorder.calls == []


@pytest.mark.usefixtures("recorder")
def test_a_tracked_file_that_is_gitignored__mutation_nothing_listed_is_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kit, "capture", lambda argv: (0, ""))
    assert check.main(["run", "tracked-ignored"]) == 0
    monkeypatch.setattr(kit, "capture", lambda argv: (128, ""))
    assert check.main(["run", "tracked-ignored"]) == 1


@pytest.mark.parametrize("name", ["docs", "linkcheck"])
def test_the_docs_checks_refuse_a_shallow_clone(
    recorder: Recorder,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    monkeypatch.setitem(check.NEED_PROBES, "history", fw._need_history)
    monkeypatch.setattr(kit, "git", lambda *args: "true\n")
    assert check.main(["run", name]) == 2
    assert "this clone is shallow: run git fetch --unshallow" in capsys.readouterr().err
    assert recorder.calls == []


@pytest.mark.parametrize(
    "path",
    [
        "src/osprey/upgrade/entries/012-live-standin-to-standin/entry.yml",
        "packages/osprey-facility/src/osprey_facility/entries/007-behaviours-keys/step.py",
        "packages/osprey-facility/src/osprey_facility/ledger.py",
        "packages/osprey-facility/pyproject.toml",
        "changelog.d/745.changed.md",
        "packages/osprey-connectors/changelog.d/745.changed.md",
        "packages/osprey-facility/CHANGELOG.md",
        "scripts/changelog_fragments.py",
        "scripts/check_breaking_changes.py",
        "scripts/check_upgrade_release.py",
        "scripts/release_history.py",
    ],
)
def test_an_input_of_the_upgrade_page_selects_the_docs_build(path: str) -> None:
    got = selected("full", path)
    assert got["docs"].state != check.NOT_TOUCHED
    assert got["linkcheck"].state == check.NOT_TOUCHED


def test_other_code_does_not_select_the_docs_build() -> None:
    got = selected("full", "src/osprey/upgrade/engine.py")
    assert got["docs"].state == check.NOT_TOUCHED


def test_the_docs_build_refuses_without_graphviz(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(check.NEED_PROBES, "graphviz", fw._need_graphviz)
    scoped(monkeypatch, fw, "shutil", which=lambda name: None)
    assert check.main(["run", "docs"]) == 2
    assert "graphviz is not on PATH" in capsys.readouterr().err
    assert recorder.calls == []
    scoped(monkeypatch, fw, "shutil", which=lambda name: f"/usr/bin/{name}")
    assert check.main(["run", "docs"]) == 0


# ---------------------------------------------------------------------------
# Each owner declares its checks; the command collects them

#: The framework's module in a scratch tree: one check, so the tree has the
#: module every collection starts from.
FIXTURE_FRAMEWORK = """\
from check_kit import BOTH, Check

CHECKS = (Check("lockfile", "invariant", BOTH, ("uv", "lock", "--check")),)
CALLER_JOBS = ("lint",)
"""

#: A module an integration branch would bring: a check of its own, with a lane,
#: a caller job and a need, and nothing in scripts/check.py that names it.
FIXTURE_OWNER = """\
from check_kit import FULL, Check, Lane

def _need_widget():
    return None

CHECKS = (
    Check(
        "widget-contract",
        "tests",
        FULL,
        ("uv", "run", "pytest", "tests/widget"),
        scope=("src/widget/**",),
        needs=("widget",),
        bound_s=300,
        exec_flags=True,
        tier_flags={"full": ("--tb=short",)},
    ),
)
LANES = (Lane("widget-e2e", "containers", ("src/widget/**",)),)
CALLER_JOBS = ("widget-contract",)
NEEDS = {"widget": _need_widget}
"""


def _owner_tree(root: Path, modules: dict[str, str], *, tracked: bool = True) -> None:
    """A git tree at *root* holding *modules*, committed when *tracked*."""
    git(root, "init", "--initial-branch", "main")
    for path, source in modules.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(source, encoding="utf-8")
    if tracked:
        git(root, "add", "-A")


def _collected(monkeypatch: pytest.MonkeyPatch, root: Path) -> Any:
    """The declaration of the tree at *root*, installed as the command's own."""
    declared = check.collect(check.owner_modules(root), root)
    for name, value in (
        ("DECLARED", declared),
        ("CHECKS", declared.checks),
        ("LANES", declared.lanes),
        ("CALLER_JOBS", declared.caller_jobs),
        ("NEED_PROBES", declared.needs),
    ):
        monkeypatch.setattr(check, name, value)
    return declared


def test_a_module_the_branch_adds_contributes_its_check_without_editing_check_py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A branch adds a check by adding a ``repo_checks.py`` beside its code:
    the command collects it, after the framework's, with its lane, its caller
    job and its need, and runs it from its record."""
    _owner_tree(
        tmp_path,
        {
            check.FRAMEWORK_MODULE: FIXTURE_FRAMEWORK,
            "src/widget/repo_checks.py": FIXTURE_OWNER,
        },
    )
    declared = _collected(monkeypatch, tmp_path)
    assert [c.id for c in declared.checks] == ["lockfile", "widget-contract"]
    assert declared.owners == {
        "lockfile": check.FRAMEWORK_MODULE,
        "widget-contract": "src/widget/repo_checks.py",
    }
    assert [lane.job for lane in declared.lanes] == ["widget-e2e"]
    assert declared.caller_jobs == ("lint", "widget-contract")
    assert check.resolve(["run", "widget-contract", "--", "-v"]) == [
        [*fw_bound(300), "uv", "run", "pytest", "tests/widget", "-v"]
    ]
    (line,) = [argv for argv in check.resolve(["full"]) if "tests/widget" in argv]
    assert line[-1] == "--tb=short"
    assert check.select("full", ["src/widget/a.py"]).lanes == ("widget-e2e",)
    assert check.main(["list", "--tier", "full"]) == 0
    assert "widget-contract" in capsys.readouterr().out


def fw_bound(seconds: int) -> list[str]:
    """The prefix of a command stopped at *seconds*."""
    return kit.bounded(seconds, [])


def test_an_untracked_module_is_collected(tmp_path: Path) -> None:
    """A module not yet added to git declares its checks already, so a check is
    judged in the change that adds it."""
    _owner_tree(tmp_path, {check.FRAMEWORK_MODULE: FIXTURE_FRAMEWORK})
    (tmp_path / "src/widget").mkdir(parents=True)
    (tmp_path / "src/widget/repo_checks.py").write_text(FIXTURE_OWNER, encoding="utf-8")
    assert check.owner_modules(tmp_path) == [check.FRAMEWORK_MODULE, "src/widget/repo_checks.py"]


def test_the_framework_module_is_collected_first(tmp_path: Path) -> None:
    """The framework's checks hold for the whole repository and check the
    lockfile before any ``uv run``, so they come first, whatever sorts before."""
    _owner_tree(
        tmp_path,
        {"aaa/repo_checks.py": FIXTURE_OWNER, check.FRAMEWORK_MODULE: FIXTURE_FRAMEWORK},
    )
    assert check.owner_modules(tmp_path) == [check.FRAMEWORK_MODULE, "aaa/repo_checks.py"]


def test_a_tree_without_the_framework_module_is_refused(tmp_path: Path) -> None:
    _owner_tree(tmp_path, {"src/widget/repo_checks.py": FIXTURE_OWNER})
    with pytest.raises(check.Refused, match="scripts/repo_checks.py is missing"):
        check.owner_modules(tmp_path)


@pytest.mark.parametrize(
    ("second", "refusal"),
    [
        (FIXTURE_FRAMEWORK, "check lockfile is declared by both"),
        (FIXTURE_OWNER.replace('"widget-contract",\n', '"other",\n', 1), "lane widget-e2e"),
        (
            FIXTURE_OWNER.replace("widget-contract", "other").replace("widget-e2e", "other-e2e"),
            "need widget is declared by both",
        ),
        ("X = 1\n", "declares no CHECKS"),
    ],
)
def test_what_two_modules_declare_has_one_owner(tmp_path: Path, second: str, refusal: str) -> None:
    """A check, a lane or a need belongs to one module; a second declaration of
    it is refused, not merged."""
    _owner_tree(
        tmp_path,
        {
            check.FRAMEWORK_MODULE: FIXTURE_FRAMEWORK,
            "src/widget/repo_checks.py": FIXTURE_OWNER,
            "src/zz/repo_checks.py": second,
        },
    )
    with pytest.raises(check.Refused, match=refusal):
        check.collect(check.owner_modules(tmp_path), tmp_path)


def test_every_checks_module_shapes_every_verdict() -> None:
    """A change to a checks module changes what the command runs, so it selects
    the command's own tests, as a change to check.py does."""
    for path in (*check.DECLARED.modules, "scripts/check.py", "scripts/check_kit.py"):
        assert path in check.SHAPING_SCRIPTS
        assert fw._select_pytest([path], [], check.SHAPING_SCRIPTS) == check.Selection(
            check.PATHS, ("tests/scripts",)
        )


def test_no_check_is_keyed_by_its_id_in_the_command() -> None:
    """Everything the command does with a check is read from its record: no
    table keyed by a check id and no branch on one is left in the command."""
    source = (REPO_ROOT / "scripts/check.py").read_text(encoding="utf-8")
    keyed = re.findall(r"check\.id (?:==|in) [\"'(]", source)
    named = sorted(
        {c.id for c in check.CHECKS if re.search(rf"[\"']{re.escape(c.id)}[\"']", source)}
    )
    assert keyed == [] and named == []


def test_the_connectors_package_declares_its_own_lanes() -> None:
    """The lanes that install the connectors on their own are the package's,
    declared beside it and collected after the framework's."""
    connectors = "packages/osprey-connectors/repo_checks.py"
    facility = "packages/osprey-facility/repo_checks.py"
    panels = "packages/osprey-panels/repo_checks.py"
    pyorbit = "packages/osprey-pyorbit/repo_checks.py"
    dt4acc = "packages/osprey-dt4acc/repo_checks.py"
    assert list(check.DECLARED.modules) == [
        check.FRAMEWORK_MODULE,
        connectors,
        dt4acc,
        facility,
        panels,
        pyorbit,
        CANOPY_MODULE,
    ]
    own = {lane.job for lane in check.DECLARED.modules[connectors].LANES}
    assert own == {
        "connectors-standalone",
        "connectors-compat-plan",
        "connectors-compat",
        "connectors-v1-contract",
    }
    assert own <= {lane.job for lane in check.LANES}
    assert not own & {lane.job for lane in fw.LANES}


def test_the_facility_package_declares_its_own_lane() -> None:
    """The lanes that install the facility package with no framework, or with a
    released one, are the package's, declared beside it and collected with the
    others; the lane holding the framework to the facility floor is the
    framework's."""
    own = {
        lane.job for lane in check.DECLARED.modules["packages/osprey-facility/repo_checks.py"].LANES
    }
    assert own == {"osprey-facility-standalone", "facility-compat-plan", "facility-compat"}
    assert "framework-at-facility-floor" in {lane.job for lane in fw.LANES}
    assert own <= {lane.job for lane in check.LANES}
    assert not own & {lane.job for lane in fw.LANES}


def test_the_panels_package_declares_its_own_lane() -> None:
    """The lane that installs the panels package alone is the package's,
    declared beside it and collected with the others."""
    own = {
        lane.job for lane in check.DECLARED.modules["packages/osprey-panels/repo_checks.py"].LANES
    }
    assert own == {"osprey-panels-standalone"}
    assert own <= {lane.job for lane in check.LANES}
    assert not own & {lane.job for lane in fw.LANES}


def test_the_pyorbit_package_declares_its_own_lane() -> None:
    """The lane that installs the engine package without the framework and runs
    its test image is the package's, declared beside it and collected with the
    others."""
    own = {
        lane.job for lane in check.DECLARED.modules["packages/osprey-pyorbit/repo_checks.py"].LANES
    }
    assert own == {"osprey-pyorbit"}
    assert own <= {lane.job for lane in check.LANES}
    assert not own & {lane.job for lane in fw.LANES}


def test_the_dt4acc_package_declares_its_own_lane() -> None:
    """The lane that installs the engine package and its library without the
    framework, then runs the machine fixture's cases with both, is the
    package's, declared beside it and collected with the others."""
    lanes = check.DECLARED.modules["packages/osprey-dt4acc/repo_checks.py"].LANES
    own = {lane.job for lane in lanes}
    assert own == {"osprey-dt4acc"}
    assert own <= {lane.job for lane in check.LANES}
    assert not own & {lane.job for lane in fw.LANES}
    (lane,) = lanes
    for path in (
        "packages/osprey-dt4acc/src/osprey_dt4acc/engine.py",
        "tests/facility/test_dt4acc_machine_fixture.py",
        "tests/fixtures/dt4acc_machine/simulation/engines.yaml",
        "uv.lock",
    ):
        assert kit.touches([path], lane.scope), path


@pytest.mark.parametrize(
    "argv",
    [["quick"], ["full"], ["run", "pytest", "--", "-n", "4"]],
    ids=["quick", "full", "run"],
)
def test_every_sweep_ends_when_a_worker_dies(recorder: Recorder, argv: list[str]) -> None:
    assert check.main(argv) == 0
    markers = {fw.UNIT_SELECTION.marker, fw.UNIT_SELECTION.quick_marker}
    sweeps = [call for call in recorder.calls if markers.intersection(call)]
    assert sweeps, recorder.calls
    for sweep in sweeps:
        assert "--max-worker-restart=0" in sweep, sweep


# ---------------------------------------------------------------------------
# The CANOPY contract: a derived scope, an install, an attested verdict


def _repository_scope() -> tuple[str, ...]:
    return canopy.contract_scope(check.repository_files())


#: Modules the CANOPY code reaches one import away, the write path among them.
CONTRACT_HOP = (
    "src/osprey/runtime/session.py",
    "src/osprey/runtime/raw_put_block.py",
    "src/osprey/runtime/budget.py",
    "src/osprey/services/python_executor/execution/wrapper.py",
)


def test_the_contract_is_the_canopy_integrations_own() -> None:
    """The contract and the marker's rules are declared beside the CANOPY code,
    and the framework's module names neither."""
    assert check.DECLARED.owners["canopy-contract"] == CANOPY_MODULE
    assert check.DECLARED.owners["canopy-marker"] == CANOPY_MODULE
    assert check.CALLER_JOBS[-1] == "canopy-contract"
    assert not {"canopy-contract", "canopy-marker"} & {c.id for c in fw.CHECKS}


def test_the_contract_scope_holds_what_the_canopy_code_imports() -> None:
    scope = _repository_scope()
    assert scope[: len(canopy.CANOPY_CONTRACT_ROOTS)] == canopy.CANOPY_CONTRACT_ROOTS
    assert [path for path in CONTRACT_HOP if path not in scope] == []
    assert "tests/runtime/_patch_restore.py" in scope
    assert "src/osprey/integrations/__init__.py" not in scope, "a parent package is not a hop"
    assert [p for p in scope if "*" not in p and not (REPO_ROOT / p).is_file()] == []


def _module_level_imports(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    """The import statements of *tree* outside any function body."""
    found: list[ast.Import | ast.ImportFrom] = []
    pending: list[ast.AST] = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.append(node)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node is tree:
            pending.extend(ast.iter_child_nodes(node))
    return found


def test_the_canopy_code_reaches_the_write_path_from_a_function_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CANOPY code imports the write path inside a function, so a walk of
    module-level imports alone would leave it out of the scope."""
    monkeypatch.setattr(canopy, "CANOPY_IMPORTING_ROOTS", canopy.CANOPY_CONTRACT_ROOTS[:1])
    assert "src/osprey/runtime/raw_put_block.py" in _repository_scope()
    monkeypatch.setattr(canopy, "_import_nodes", _module_level_imports)
    assert "src/osprey/runtime/raw_put_block.py" not in _repository_scope()


def test_the_contract_scope__mutation_drops_the_tests_roots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots = tuple(r for r in canopy.CANOPY_CONTRACT_ROOTS if not r.startswith("tests/"))
    monkeypatch.setattr(canopy, "CANOPY_CONTRACT_ROOTS", roots)
    monkeypatch.setattr(canopy, "CANOPY_IMPORTING_ROOTS", roots[:1])
    assert "tests/runtime/_patch_restore.py" not in _repository_scope()


@pytest.mark.parametrize(
    ("source", "imported"),
    [
        ("from osprey.runtime import budget\n", "src/osprey/runtime/budget.py"),
        ("from osprey.runtime.budget import Budget\n", "src/osprey/runtime/budget.py"),
        (
            "import osprey_connectors.config\n",
            "packages/osprey-connectors/src/osprey_connectors/config.py",
        ),
        ("class K:\n    import osprey.port_layout\n", "src/osprey/port_layout.py"),
        ("def f():\n    from .proven import judge\n", "src/osprey/integrations/canopy/proven.py"),
        ("from tests.runtime import _patch_restore\n", "tests/runtime/_patch_restore.py"),
    ],
)
def test_an_import_resolves_to_the_file_it_loads(source: str, imported: str) -> None:
    known = set(check.repository_files())
    importer = "src/osprey/integrations/canopy/x.py"
    assert canopy._imported_files(importer, ast.parse(source), known) == {imported}


def test_a_third_party_import_is_not_followed() -> None:
    known = set(check.repository_files())
    tree = ast.parse("import json\nfrom canopy import x\n")
    assert canopy._imported_files("tests/integrations/canopy/x.py", tree, known) == set()


def test_the_contract_runs_in_both_tiers_as_whole_directories() -> None:
    contract = BY_ID["canopy-contract"]
    assert contract.tiers == check.BOTH and contract.scope == ()
    (line,) = check.resolve(["run", "canopy-contract", "--", "-v"])
    assert line[:7] == [
        *("uv", "run", "--frozen", "--no-sync", "python", "scripts/run_bounded.py", "1800")
    ]
    assert line[line.index("--") + 1 :] == [
        *(
            "uv",
            "run",
            "--frozen",
            "--no-sync",
            "pytest",
            "tests/integrations/canopy",
            "tests/templates/canopy",
        ),
        *("-p", "no:randomly", "--timeout=600", "-v"),
    ]
    assert "-m" not in line and "-k" not in line


def _contract_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> Any:
    """The quick tier's plan over a real repository whose one commit *change*s
    the CANOPY code: ``delete`` a module of it, or ``move`` one out of it."""
    code = tmp_path / "src" / "osprey" / "integrations" / "canopy"
    code.mkdir(parents=True)
    (code / "kept.py").write_text("x = 1\n", encoding="utf-8")
    (code / "leaving.py").write_text("y = 1\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "index.rst").write_text("x\n", encoding="utf-8")
    git(tmp_path, "init", "--initial-branch", "base")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "--no-gpg-sign", "-m", "base")
    git(tmp_path, "checkout", "-b", "work")
    if change == "delete":
        git(tmp_path, "rm", "-q", "src/osprey/integrations/canopy/leaving.py")
    else:
        git(tmp_path, "mv", "src/osprey/integrations/canopy/leaving.py", "docs/leaving.py")
    git(tmp_path, "commit", "--no-gpg-sign", "-m", change)
    monkeypatch.setattr(kit, "ROOT", tmp_path)
    _replace(monkeypatch, "vitest", selector=lambda *_: check.Selection(check.NOT_TOUCHED))
    files = check.repository_files()
    return check.select(
        "quick", check.touched("base"), (), files, check.touched("base", scope=True)
    )


@pytest.mark.parametrize("change", ["delete", "move"])
def test_a_module_that_leaves_the_canopy_code_touches_the_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    plan = _contract_range(tmp_path, monkeypatch, change)
    assert plan.selections["canopy-contract"].state == check.WHOLE
    left = "src/osprey/integrations/canopy/leaving.py"
    assert left not in plan.selections["pytest"].paths


def test_a_range_outside_the_contract_scope_leaves_it_not_touched() -> None:
    plan = check.select("quick", ["docs/index.rst"], (), FILES)
    assert plan.selections["canopy-contract"].state == check.NOT_TOUCHED
    plan = check.select("quick", ["src/osprey/runtime/budget.py"], (), check.repository_files())
    assert plan.selections["canopy-contract"].state == check.WHOLE


@pytest.mark.parametrize(
    "dependency", ["uv.lock", "pyproject.toml", "packages/osprey-connectors/pyproject.toml"]
)
def test_a_dependency_only_range_touches_the_contract(dependency: str) -> None:
    """The contract proves the code and the environment it runs in: a range
    that changes only what gets installed selects it."""
    plan = check.select("quick", [dependency], (), check.repository_files())
    assert plan.selections["canopy-contract"].state == check.WHOLE


@pytest.mark.parametrize(
    "path",
    [
        "packages/osprey-panels/src/osprey_panels/emit.py",
        "packages/osprey-panels/src/osprey_panels/screen-ir.schema.json",
    ],
)
def test_a_panels_emitter_change_touches_the_contract(path: str) -> None:
    """The panels package writes the screens CANOPY loads: a change to its
    emitter or to the schema those screens follow selects the contract."""
    plan = check.select("quick", [path], (), check.repository_files())
    assert plan.selections["canopy-contract"].state == check.WHOLE


#: One row per probe answer: (verb, probe status, probe line, exit status, last line).
INSTALL_ROWS = [
    (["quick"], 0, PROBE_PROVEN, 0, f"check: clean; {ATTESTED}; not run, no base given: "),
    (["run", "canopy-contract"], 0, PROBE_PROVEN, 0, f"check: clean; {ATTESTED}"),
    (
        ["quick"],
        2,
        PROBE_ABSENT,
        0,
        f"check: clean; not run here: canopy-contract ({PROBE_ABSENT}); not run, no base given: ",
    ),
    (
        ["run", "canopy-contract"],
        2,
        PROBE_ABSENT,
        2,
        f"check: refused: canopy-contract ({PROBE_ABSENT}: {CANOPY_INSTALL})",
    ),
    (
        ["quick"],
        1,
        PROBE_UNPROVEN,
        2,
        f"check: refused: canopy-contract ({PROBE_UNPROVEN}: {CANOPY_INSTALL})",
    ),
    (
        ["full"],
        1,
        PROBE_UNPROVEN,
        2,
        f"check: refused: canopy-contract ({PROBE_UNPROVEN}: {CANOPY_INSTALL})",
    ),
    (
        ["run", "canopy-contract"],
        1,
        PROBE_UNPROVEN,
        2,
        f"check: refused: canopy-contract ({PROBE_UNPROVEN}: {CANOPY_INSTALL})",
    ),
]


@pytest.mark.parametrize(("verb", "status", "said", "code", "last"), INSTALL_ROWS)
def test_the_contract_runs_only_against_the_proven_install(
    recorder: Recorder,
    capsys: pytest.CaptureFixture[str],
    verb: list[str],
    status: int,
    said: str,
    code: int,
    last: str,
) -> None:
    recorder.install = (status, said)
    assert check.main(verb) == code
    captured = capsys.readouterr()
    line = (captured.err if code == 2 else captured.out).strip().splitlines()[-1]
    assert line.startswith(last) if last.endswith(": ") else line == last
    assert recorder.ran("pytest tests/integrations/canopy tests/templates/canopy -p") is (
        status == 0
    )
    if code == 2:
        assert recorder.calls == []


@pytest.mark.usefixtures("recorder")
def test_an_absent_install_is_probed_only_once_its_toolchain_is_there(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unprobed(install: Any) -> tuple[int, str]:
        raise AssertionError(f"{install.probe} ran without uv")

    monkeypatch.setattr(check, "probe_install", unprobed)
    monkeypatch.setitem(check.NEED_PROBES, "uv", lambda: "uv is not on PATH")
    assert check.main(["run", "canopy-contract"]) == 2
    assert "canopy-contract (uv is not on PATH)" in capsys.readouterr().err


def test_the_canopy_probe_is_the_package_command() -> None:
    """The check judges the install with the command the docs name, the
    package's own, inside the project's environment as it stands."""
    assert canopy.CANOPY_PROBE == (
        *("uv", "run", "--frozen", "--no-sync", "python", "-m", "osprey.integrations.canopy"),
    )
    assert BY_ID["canopy-contract"].install is canopy.CANOPY_INSTALL
    assert (REPO_ROOT / "src/osprey/integrations/canopy/__main__.py").is_file()


def test_a_probe_that_says_nothing_is_named_by_its_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kit, "capture", lambda argv: (1, ""))
    install = canopy.CANOPY_INSTALL
    assert check.probe_install(install) == (1, f"{shlex.join(canopy.CANOPY_PROBE)} exited 1")
    monkeypatch.setattr(kit, "capture", lambda argv: (2, f"noise\n{PROBE_ABSENT}\n"))
    assert check.probe_install(install) == (2, PROBE_ABSENT)


def _assert_attested(recorder: Recorder, capsys: pytest.CaptureFixture[str]) -> None:
    assert check.main(["run", "canopy-contract", "--", "-v"]) == 0
    assert last_line(capsys) == f"check: clean; {ATTESTED}"
    recorder.failing = {"tests/integrations/canopy": 1}
    assert check.main(["run", "canopy-contract"]) == 1
    assert last_line(capsys) == f"check: not clean: failed: canopy-contract; {ATTESTED_FAILED}"


def test_a_run_of_the_contract_ends_with_the_pair_it_ran_against(
    recorder: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert "failed against canopy" in ATTESTED_FAILED
    recorder.install = (0, PROBE_PROVEN)
    _assert_attested(recorder, capsys)


def test_a_run_of_the_contract__mutation_drops_the_attestation(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    silent = dataclasses.replace(canopy.CANOPY_INSTALL, attestation=lambda passed: "")
    _replace(monkeypatch, "canopy-contract", install=silent)
    recorder.install = (0, PROBE_PROVEN)
    with pytest.raises(AssertionError):
        _assert_attested(recorder, capsys)


def test_the_attestation_is_the_pin_modules_line() -> None:
    assert canopy._canopy_attestation(True) == ATTESTED
    assert canopy._canopy_attestation(False) == ATTESTED_FAILED
    assert canopy._canopy_install() == CANOPY_INSTALL
