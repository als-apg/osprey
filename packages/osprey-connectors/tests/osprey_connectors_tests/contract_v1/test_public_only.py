"""The rule every file of this package obeys: public connector names only.

A private connector name is any ``osprey_connectors`` dotted path or name with a
``_``-prefixed component (dunders aside). A frozen run of this package against a
later implementation deselects a test that reaches one, so a file here that
did would silently stop pinning anything. The public surface is the one the
package itself declares: each public module's literal ``__all__``, as
``packages/osprey-connectors/repo_checks.py`` reads it (``_exports``).

This guard parses every ``*.py`` file of the package and fails on:

* an import of a private module or name, a star import, or an import of a
  name its module's ``__all__`` does not list (a public submodule aside);
* an attribute of a connectors module that its ``__all__`` does not list,
  however the module was reached (``osprey_connectors.config.logger``);
* any ``_``-prefixed attribute read or written anywhere in this package;
* any assignment to, or deletion of, an attribute or item of a connectors
  module, class or object (``config.get_config_value = fake``);
* a string naming a private ``osprey_connectors`` path;
* ``getattr``/``setattr``/``hasattr``/``delattr`` whose name is not a literal,
  or is a ``_``-prefixed literal; ``vars()``, ``operator.attrgetter`` /
  ``methodcaller``, a direct ``__setattr__``/``__getattribute__``/``__delattr__``
  call, ``exec``/``eval``; ``__dict__``, ``__wrapped__``, ``__globals__``,
  ``__closure__``, ``__code__``;
* any dynamic import (``importlib.import_module``, ``__import__``, spec loaders,
  ``runpy``);
* a patch (``monkeypatch``/``mock`` ``setattr``, ``patch``, ``patch.object``,
  ``patch.dict``, ...) whose target is a connectors module, class or object, a
  connectors dotted string, or a string computed at run time, and any patch of
  ``get_config_value``;
* a class made with three-argument ``type()`` or ``types.new_class``;
* a ``_``-prefixed member defined on a subclass of a connectors class, through
  any chain of subclasses in the package, a base reached through an alias
  (``Base = ControlSystemConnector``) included;
* the same breaches, connectors-bound ones only, in a test-tree module the
  package imports, followed through the modules that one imports, every parent
  package ``__init__`` of each included (importing ``a.b.c`` runs ``a`` and
  ``a.b`` first);
* in a file of this package, whatever it reaches: any ``sys.modules``, except
  ``<x>.setitem(sys.modules, "<client>", <module>)`` with a literal third-party
  name (the DOOCS/TANGO client stand-ins); a test or fixture parameter, or a
  ``usefixtures``/``getfixturevalue`` string, naming ``write_control_context``,
  ``write_server_report`` or any fixture a conftest above this package takes
  from a module that is not public-clean; a ``pytest_plugins`` name; one of
  ``getattr``/``setattr``/``delattr``/``exec``/``eval``/``type``/``__import__``
  bound to another name or passed as a value (``functools.partial(setattr,
  ...)``) rather than called by its own name; ``inspect.getattr_static``.

Names a file binds to connectors are followed through simple assignments
(``cfg = osprey_connectors.config``; ``connector = await ConnectorFactory...``),
so an alias is held to the rule its source is.

The guard proves itself on a small source per violation.

It is a good-faith check, not an adversary model: it stops a well-meaning
author from slipping a private dependency into the contract by accident, and
review of the frozen tree covers the rest. Known limits, not chased:

* a class whose base is reached through a relative-import alias
  (``from .facility import FacilityConnector as Base``) is not seen as a
  connector subclass, so a ``_``-prefixed member it defines is not refused;
* a mixin that is not a connectors class may define a ``_``-prefixed member
  that a connector subclass then inherits;
* ``locals()`` (or any namespace call other than ``vars``) in a class body can
  define a member by a computed name;
* a builtin or a member reached through a namespace the guard does not name
  (``__builtins__`` as a bare name, ``inspect.getmembers``, ``__subclasses__()``)
  is not followed.
"""

from __future__ import annotations

import ast
import functools
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

import pytest

PACKAGE = "osprey_connectors"
TEST_PACKAGE = "osprey_connectors_tests"

#: This package's directory, the test tree's root package directory, the
#: connectors distribution's directory and the repository root.
HERE = Path(__file__).resolve().parent
TESTS_ROOT = HERE.parent
DISTRIBUTION_ROOT = HERE.parents[2]
REPO_ROOT = HERE.parents[4]

#: The attribute calls that replace or remove something on their first argument.
PATCH_METHODS = frozenset(
    {"setattr", "delattr", "setitem", "delitem", "patch", "object", "multiple", "dict"}
)
#: The bare calls that do.
PATCH_FUNCTIONS = frozenset({"setattr", "delattr", "patch"})
#: The builtins that name an attribute by string as their second argument.
BY_NAME = frozenset({"getattr", "setattr", "hasattr", "delattr"})
#: Calls that import a module named at run time.
DYNAMIC_IMPORTS = frozenset(
    {
        "import_module",
        "__import__",
        "find_spec",
        "spec_from_file_location",
        "module_from_spec",
        "exec_module",
        "load_module",
        "run_module",
        "run_path",
        "SourceFileLoader",
    }
)
#: Calls that reach an attribute, a namespace or code by a computed name.
REFLECTION_CALLS = frozenset(
    {
        "vars",
        "attrgetter",
        "methodcaller",
        "__setattr__",
        "__getattribute__",
        "__delattr__",
        "new_class",
        "exec",
        "eval",
    }
)
#: Attributes that reach a namespace, an unwrapped function or its code.
INTROSPECTION = frozenset(
    {"__dict__", "__wrapped__", "__globals__", "__closure__", "__code__", "__builtins__"}
)
#: Builtins that reach an attribute, a namespace, code or a class by a computed
#: name. Called by their own name the rules above judge each call; bound to
#: another name, or handed on as a value (``functools.partial(setattr, ...)``),
#: they could be called where no rule looks, so that is refused outright.
REFLECTIVE_BUILTINS = frozenset(
    {"getattr", "setattr", "delattr", "exec", "eval", "type", "__import__"}
)
#: The conftest fixtures that arm writes through private names. Every other
#: fixture a conftest above this package takes from a module that is not
#: public-clean is refused with them (:func:`forbidden_fixtures`).
FORBIDDEN_FIXTURES = frozenset({"write_control_context", "write_server_report"})
#: The calls that request a fixture by a string.
FIXTURE_BY_NAME = frozenset({"usefixtures", "getfixturevalue"})
#: Modules of the repository's own tooling this guard reads; their private
#: attributes are not connector names.
OWN_TOOLS = frozenset({"repo_checks"})
#: A dotted path that starts with the connectors package exactly.
CONNECTOR_PATH = re.compile(rf"(?<![A-Za-z0-9_.]){PACKAGE}((?:\.[A-Za-z0-9_]+)*)(?![A-Za-z0-9_])")


def is_private(segment: str) -> bool:
    """A ``_``-prefixed name that is not a dunder."""
    return segment.startswith("_") and not is_dunder(segment)


def is_dunder(segment: str) -> bool:
    return segment.startswith("__") and segment.endswith("__")


def private_path(dotted: str) -> bool:
    return any(is_private(segment) for segment in dotted.split("."))


#: What the child that reads the public surface runs: ``repo_checks._exports`` of
#: the source root given, as JSON, with the file it was read from.
EXPORTS_SCRIPT = """
import json
import sys
from pathlib import Path

import repo_checks

found = repo_checks._exports(Path(sys.argv[1]))
listed = {module: sorted(name for name, _ in names) for module, (_, names) in found.items()}
print(json.dumps({"file": repo_checks.__file__, "exports": listed}))
"""


@functools.cache
def exports() -> Mapping[str, frozenset[str]]:
    """Every public connectors module with a literal ``__all__``, and the names it lists.

    Read by ``repo_checks._exports`` from the source of the ``osprey_connectors``
    this run imports, so a frozen run holds the package to the surface of the
    implementation under test. A child process reads it, from the distribution
    directory (``scripts/`` holds the framework's own ``repo_checks``), so this
    process's import state is never touched.
    """
    import osprey_connectors

    source_root = Path(osprey_connectors.__file__).resolve().parents[1]
    environment = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "scripts"))
    answer = subprocess.run(
        [sys.executable, "-c", EXPORTS_SCRIPT, str(source_root)],
        cwd=DISTRIBUTION_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    read = json.loads(answer.stdout)
    assert Path(read["file"]).resolve() == DISTRIBUTION_ROOT / "repo_checks.py"
    return {module: frozenset(names) for module, names in read["exports"].items()}


def is_module(dotted: str) -> bool:
    """Whether *dotted* is the connectors package or one of its public modules."""
    return (
        dotted == PACKAGE
        or dotted in exports()
        or any(module.startswith(f"{dotted}.") for module in exports())
    )


def listed(module: str, name: str) -> bool:
    """Whether *module*'s ``__all__`` lists *name*, or *name* is a public submodule of it."""
    return name in exports().get(module, frozenset()) or is_module(f"{module}.{name}")


def root_name(node: ast.expr) -> str | None:
    """The name an attribute chain, call, subscript or ``await`` hangs off, or ``None``."""
    while isinstance(node, ast.Attribute | ast.Call | ast.Subscript | ast.Await | ast.Starred):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def called(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def targets_of(node: ast.expr) -> Iterator[str]:
    """The plain names an assignment target binds."""
    if isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, ast.Tuple | ast.List):
        for element in node.elts:
            yield from targets_of(element)
    elif isinstance(node, ast.Starred):
        yield from targets_of(node.value)


def assignments(tree: ast.Module) -> Iterator[tuple[list[ast.expr], ast.expr]]:
    """Every ``(targets, value)`` a statement or expression of *tree* binds."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            yield node.targets, node.value
        elif isinstance(node, ast.AnnAssign | ast.NamedExpr) and node.value is not None:
            yield [node.target], node.value
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            yield [node.optional_vars], node.context_expr


class Bindings:
    """What one source binds to connectors: modules by path, and every other connectors object.

    Imports first, then every name assigned from one of them, until nothing
    more is bound; *derived* names the package's connector subclasses, whose
    instances are connectors objects too.
    """

    def __init__(self, tree: ast.Module, derived: Iterable[str] = ()) -> None:
        self.modules: dict[str, str] = {}
        self.objects: set[str] = set(derived)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] != PACKAGE:
                        continue
                    if alias.asname:
                        self.bind(alias.asname, alias.name)
                    else:
                        self.modules[PACKAGE] = PACKAGE
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".")[0] != PACKAGE:
                    continue
                for alias in node.names:
                    if alias.name != "*":
                        self.bind(alias.asname or alias.name, f"{node.module}.{alias.name}")
        grown = True
        while grown:
            before = (len(self.modules), len(self.objects))
            for targets, value in assignments(tree):
                module = self.module_of(value)
                for target in targets:
                    for name in targets_of(target):
                        if module is not None:
                            self.modules[name] = module
                        elif self.connected(value):
                            self.objects.add(name)
            grown = (len(self.modules), len(self.objects)) != before

    def bind(self, name: str, dotted: str) -> None:
        if not private_path(dotted) and is_module(dotted):
            self.modules[name] = dotted
        else:
            self.objects.add(name)

    def module_of(self, node: ast.expr) -> str | None:
        """The connectors module *node* evaluates to, when it is a name or attribute chain of one."""
        if isinstance(node, ast.Name):
            return self.modules.get(node.id)
        if isinstance(node, ast.Attribute):
            parent = self.module_of(node.value)
            if parent is not None and is_module(f"{parent}.{node.attr}"):
                return f"{parent}.{node.attr}"
        return None

    def connected(self, node: ast.expr) -> bool:
        """Whether *node* hangs off a connectors module, class or object."""
        name = root_name(node)
        return name is not None and (name in self.modules or name in self.objects)


def derived_classes(trees: Iterable[ast.Module]) -> set[str]:
    """Names of classes defined in *trees* that subclass a connectors class, at any depth."""
    trees = list(trees)
    bindings = [Bindings(tree) for tree in trees]
    bases_of: dict[str, set[str]] = {}
    roots: set[str] = set()
    for tree, bound in zip(trees, bindings, strict=True):
        roots |= bound.objects | set(bound.modules)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                names = {name for base in node.bases if (name := root_name(base)) is not None}
                bases_of.setdefault(node.name, set()).update(names)
    derived: set[str] = set()
    while True:
        grown = {name for name, bases in bases_of.items() if bases & (roots | derived)}
        if grown <= derived:
            return derived
        derived |= grown


def violations(
    source: str, filename: str, *, derived: set[str] | None = None, strict: bool = True
) -> list[str]:
    """Every breach of the public-only rule in *source*, one line each.

    *strict* is a file of this package: every ``_``-prefixed attribute, every
    reflective or dynamic reach and every computed patch target is refused,
    whatever it hangs off. Off (a helper of the test tree), those count only on
    a connectors module, class or object, or on ``self`` in a connector subclass.
    """
    tree = ast.parse(source, filename)
    derived = derived_classes([tree]) if derived is None else derived
    found_strict = strict_violations(tree, filename) if strict else []
    bound = Bindings(tree, derived)
    found: list[str] = []
    in_subclass = {
        id(inner)
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name in derived
        for inner in ast.walk(node)
    }

    def report(node: ast.AST, why: str) -> None:
        found.append(f"{filename}:{getattr(node, 'lineno', 0)}: {why}")

    def reaches(node: ast.expr) -> bool:
        """Whether *node* hangs off connectors (or, strict, off anything)."""
        return strict or bound.connected(node)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == PACKAGE and private_path(alias.name):
                    report(node, f"imports private module {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.split(".")[0] != PACKAGE:
                continue
            if private_path(node.module):
                report(node, f"imports from private module {node.module}")
                continue
            for alias in node.names:
                if alias.name == "*":
                    report(node, f"star-imports {node.module}")
                elif is_private(alias.name):
                    report(node, f"imports private name {node.module}.{alias.name}")
                elif not listed(node.module, alias.name):
                    report(node, f"imports {node.module}.{alias.name}, not in its __all__")
        elif isinstance(node, ast.Attribute):
            owner = root_name(node)
            module = bound.module_of(node.value)
            if is_private(node.attr):
                own_tool = owner in OWN_TOOLS and not bound.connected(node)
                if not own_tool and (
                    strict or bound.connected(node) or (owner == "self" and id(node) in in_subclass)
                ):
                    report(
                        node,
                        f"reaches private attribute .{node.attr} (on {owner or 'an expression'})",
                    )
            elif module is not None and not is_dunder(node.attr) and not listed(module, node.attr):
                report(node, f"reaches {module}.{node.attr}, not in its __all__")
            if node.attr in INTROSPECTION and reaches(node):
                report(node, f"reaches .{node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for match in CONNECTOR_PATH.finditer(node.value):
                if private_path(match.group(1).lstrip(".")):
                    report(node, f"names private path {match.group(0)!r} in a string")
        elif isinstance(node, ast.Assign | ast.AugAssign | ast.AnnAssign | ast.Delete):
            targets = node.targets if isinstance(node, ast.Assign | ast.Delete) else [node.target]
            for target in targets:
                if isinstance(target, ast.Attribute | ast.Subscript) and bound.connected(target):
                    report(
                        target, f"assigns to or deletes on connectors object {root_name(target)}"
                    )
        elif isinstance(node, ast.Call):
            found.extend(call_violations(node, bound, strict, filename))
        elif isinstance(node, ast.ClassDef):
            if node.name in derived:
                for member in node.body:
                    for name in defined(member):
                        if is_private(name):
                            report(
                                member,
                                f"connector subclass {node.name} defines private member {name}",
                            )
    return found + found_strict


def strict_violations(tree: ast.Module, filename: str) -> list[str]:
    """The breaches only a file of this package is held to, whatever they reach.

    ``sys.modules`` (one form aside: a third-party client stand-in, see
    :func:`client_stand_ins`), a fixture a conftest provides from a module that
    is not public-clean, ``pytest_plugins``, a reflective builtin anywhere but
    in a call by its own name, and ``inspect.getattr_static``.
    """
    found: list[str] = []
    parent_of = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    in_annotation = {
        id(inner)
        for node in ast.walk(tree)
        for annotation in annotations_of(node)
        for inner in ast.walk(annotation)
    }
    sys_names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == "sys"
    }
    stand_ins = client_stand_ins(tree, sys_names)
    own_fixtures = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and is_fixture(node)
    }
    refused = forbidden_fixtures() - own_fixtures

    def report(node: ast.AST, why: str) -> None:
        found.append(f"{filename}:{getattr(node, 'lineno', 0)}: {why}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if (
                node.attr == "modules"
                and isinstance(node.value, ast.Name)
                and node.value.id in sys_names
                and id(node) not in stand_ins
            ):
                report(node, "reaches sys.modules")
            if node.attr == "getattr_static" or (
                node.attr in REFLECTIVE_BUILTINS
                and isinstance(node.value, ast.Name)
                and node.value.id == "builtins"
            ):
                report(node, f"reaches .{node.attr}")
        elif isinstance(node, ast.ImportFrom) and node.module in {"sys", "builtins", "inspect"}:
            for alias in node.names:
                if alias.name in {"modules", "getattr_static", "*", *REFLECTIVE_BUILTINS}:
                    report(node, f"imports {alias.name} from {node.module}")
        elif isinstance(node, ast.Name):
            if node.id == "pytest_plugins":
                report(node, "names pytest_plugins: a plugin's fixtures escape this guard")
            elif node.id == "getattr_static":
                report(node, "names getattr_static")
            elif node.id in REFLECTIVE_BUILTINS and id(node) not in in_annotation:
                parent = parent_of.get(id(node))
                called_by_name = isinstance(parent, ast.Call) and parent.func is node
                subscripted = isinstance(parent, ast.Subscript) and parent.value is node
                if not (called_by_name or subscripted):
                    report(node, f"binds or passes builtin {node.id} as a value")
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            arguments = node.args
            for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
                if argument.arg in refused:
                    report(
                        argument, f"requests fixture {argument.arg}, which reaches private names"
                    )
        elif isinstance(node, ast.Call) and called(node) in FIXTURE_BY_NAME:
            for argument in node.args:
                if isinstance(argument, ast.Constant) and argument.value in refused:
                    report(node, f"requests fixture {argument.value}, which reaches private names")
    return found


def annotations_of(node: ast.AST) -> list[ast.expr]:
    """The annotations *node* carries itself (not its children's)."""
    if isinstance(node, ast.arg | ast.AnnAssign):
        return [node.annotation] if node.annotation is not None else []
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        return [node.returns] if node.returns is not None else []
    return []


def client_stand_ins(tree: ast.Module, sys_names: set[str]) -> set[int]:
    """The ``sys.modules`` nodes of ``<x>.setitem(sys.modules, "<client>", <module>)`` calls.

    The one use of ``sys.modules`` this package makes: a fake third-party
    client library (``doocs4py``, ``tango``) installed under its own name for
    one test. The name must be a literal that is neither a connectors nor a
    test-tree module.
    """
    found: set[int] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and called(node) == "setitem" and len(node.args) >= 2):
            continue
        table, name = node.args[0], node.args[1]
        if (
            isinstance(table, ast.Attribute)
            and table.attr == "modules"
            and isinstance(table.value, ast.Name)
            and table.value.id in sys_names
            and isinstance(name, ast.Constant)
            and isinstance(name.value, str)
            and name.value.split(".")[0] not in {PACKAGE, TEST_PACKAGE}
        ):
            found.add(id(table))
    return found


def is_fixture(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether *node* is decorated ``@pytest.fixture`` (with or without arguments)."""
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if (isinstance(target, ast.Attribute) and target.attr == "fixture") or (
            isinstance(target, ast.Name) and target.id == "fixture"
        ):
            return True
    return False


@functools.cache
def forbidden_fixtures() -> frozenset[str]:
    """:data:`FORBIDDEN_FIXTURES`, and every name a conftest above this package takes
    from a test-tree module that is not public-clean (or defines as a fixture while
    itself not clean): a test here that requests one reaches private names."""
    names = set(FORBIDDEN_FIXTURES)
    directory = HERE
    while True:
        conftest = directory / "conftest.py"
        if conftest.is_file():
            source = conftest.read_text(encoding="utf-8")
            tree = ast.parse(source)
            own_clean = (
                violations(source, conftest.name, strict=False) == []
                and helper_violations(helper_modules(tree)) == []
            )
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    if node.module.split(".")[0] == TEST_PACKAGE and helper_violations(
                        {node.module}
                    ):
                        names.update(alias.asname or alias.name for alias in node.names)
                elif (
                    isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
                    and is_fixture(node)
                    and not own_clean
                ):
                    names.add(node.name)
        if directory == DISTRIBUTION_ROOT:
            return frozenset(names)
        directory = directory.parent


def call_violations(node: ast.Call, bound: Bindings, strict: bool, filename: str) -> list[str]:
    """The breaches one call makes: reflection, dynamic import, patching, ``type()``."""
    found: list[str] = []
    name = called(node)
    args = node.args
    target = args[0] if args else None
    for keyword in node.keywords:
        if keyword.arg == "target" and target is None:
            target = keyword.value

    def report(why: str) -> None:
        found.append(f"{filename}:{node.lineno}: {why}")

    def literal(expr: ast.expr) -> str | None:
        return (
            expr.value if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else None
        )

    if name in REFLECTION_CALLS and (strict or any(bound.connected(arg) for arg in args)):
        report(f"{name}() reaches attributes or code by a computed name")
    if name in DYNAMIC_IMPORTS:
        spelled = literal(args[0]) if args else None
        if strict or spelled is None or CONNECTOR_PATH.match(spelled):
            report(f"{name}() imports a module named at run time")
    if name == "type" and len(args) == 3 and (strict or bound.connected(args[1])):
        report("type() makes a class at run time")

    dotted_form = isinstance(node.func, ast.Attribute) and target is not None and literal(target)
    if name in BY_NAME and len(args) >= 2 and not dotted_form:
        spelled = literal(args[1])
        if spelled is None and (strict or bound.connected(args[0])):
            report(f"{name}() names an attribute that is not a literal")
        elif spelled is not None and is_private(spelled):
            report(f"{name}() names private attribute {spelled!r}")

    patching = (isinstance(node.func, ast.Attribute) and name in PATCH_METHODS) or (
        isinstance(node.func, ast.Name) and name in PATCH_FUNCTIONS
    )
    if patching and target is not None:
        spelled = literal(target)
        if spelled is not None:
            if CONNECTOR_PATH.match(spelled):
                report(f"{name}() patches connectors name {spelled!r}")
        elif isinstance(target, ast.BinOp | ast.JoinedStr):
            report(f"{name}() patches a target computed at run time")
        elif bound.connected(target):
            report(f"{name}() patches connectors object {root_name(target)}")
        if any(
            literal(arg) == "get_config_value"
            or (literal(arg) or "").endswith(".get_config_value")
            or (isinstance(arg, ast.Attribute) and arg.attr == "get_config_value")
            for arg in args
        ):
            report(f"{name}() patches get_config_value")
    return found


def defined(member: ast.stmt) -> Iterator[str]:
    """The names a class-body statement defines."""
    if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        yield member.name
    elif isinstance(member, ast.Assign):
        for target in member.targets:
            yield from targets_of(target)
    elif isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
        yield member.target.id


# -- the test-tree modules the package reaches --------------------------------------------


def helper_modules(tree: ast.Module, package: str | None = None) -> set[str]:
    """The ``osprey_connectors_tests`` modules *tree* imports, lazily or not.

    *package* resolves a relative import, for a module that uses one.
    """
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(a.name for a in node.names if a.name.split(".")[0] == TEST_PACKAGE)
        elif isinstance(node, ast.ImportFrom):
            if node.level and package:
                parts = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                module = ".".join([*parts, *([node.module] if node.module else [])])
            else:
                module = node.module or ""
            if module.split(".")[0] != TEST_PACKAGE:
                continue
            modules.add(module)
            modules.update(
                f"{module}.{a.name}" for a in node.names if module_file(f"{module}.{a.name}")
            )
    return modules


def parents(module: str) -> set[str]:
    """The packages importing *module* runs first: ``a.b.c`` -> ``{"a", "a.b"}``."""
    parts = module.split(".")
    return {".".join(parts[:end]) for end in range(1, len(parts))}


def module_file(module: str) -> Path | None:
    """The source file of a test-tree module, found by path: nothing is imported."""
    parts = module.split(".")[1:]
    candidates = [TESTS_ROOT.joinpath(*parts, "__init__.py")]
    if parts:
        candidates.insert(0, TESTS_ROOT.joinpath(*parts[:-1], f"{parts[-1]}.py"))
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def followed(modules: Iterable[str], *, with_parents: bool = True) -> dict[str, Path]:
    """Every test-tree module *modules* reach outside this package, by name, with its file.

    Followed through the modules each imports and, with *with_parents*, every
    parent package of each. This package's own files are checked on their own.
    """
    found: dict[str, Path] = {}
    seen: set[str] = set()
    queue = sorted(modules)
    while queue:
        module = queue.pop()
        if module in seen:
            continue
        seen.add(module)
        if with_parents:
            queue.extend(sorted(parents(module) - seen))
        path = module_file(module)
        if path is None or path.parent == HERE:
            continue
        found[module] = path
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        tree = ast.parse(path.read_text(encoding="utf-8"))
        queue.extend(sorted(helper_modules(tree, package) - seen))
    return found


def helper_violations(modules: Iterable[str], *, with_parents: bool = True) -> list[str]:
    """Breaches in every test-tree module *modules* reach (:func:`followed`)."""
    return [
        line
        for module, path in sorted(followed(modules, with_parents=with_parents).items())
        for line in violations(
            path.read_text(encoding="utf-8"), f"{module} ({path.name})", strict=False
        )
    ]


def package_files() -> list[Path]:
    return sorted(HERE.glob("*.py"))


def package_imports() -> set[str]:
    """The test-tree modules the package's files import, and the packages this one sits in."""
    package = f"{TEST_PACKAGE}.{HERE.name}"
    modules = {
        module
        for path in package_files()
        for module in helper_modules(ast.parse(path.read_text(encoding="utf-8")), package)
    }
    return modules | {package}


# -- the package obeys the rule ---------------------------------------------------------


def test_the_package_has_the_files_this_guard_reads() -> None:
    names = {path.name for path in package_files()}
    assert {"__init__.py", "deployment.py", "facility.py", "ioc.py", Path(__file__).name} <= names
    assert {
        "test_write_channel_access.py",
        "test_write_va_in_process.py",
        "test_write_doocs_tango.py",
        "test_write_custom_connector.py",
        "test_write_connector_host.py",
        "test_control_system_connector.py",
    } <= names


def test_the_public_surface_is_read_from_the_package_own_declaration() -> None:
    surface = exports()

    assert "ConnectorFactory" in surface["osprey_connectors.factory"]
    assert "set_switch" in surface["osprey_connectors.control_context"]
    assert all(not private_path(module) for module in surface)


def test_every_file_of_the_package_uses_public_connector_names_only() -> None:
    sources = {path: path.read_text(encoding="utf-8") for path in package_files()}
    trees = [ast.parse(source, str(path)) for path, source in sources.items()]
    derived = derived_classes(trees)
    assert {"FacilityConnector", "FacilityArchiver"} <= derived

    found = [
        line
        for path, source in sources.items()
        for line in violations(source, path.name, derived=derived)
    ]

    assert found == []


def test_every_test_tree_module_the_package_imports_obeys_the_rule() -> None:
    reached = followed(package_imports())

    # The package's only outside imports are the packages it sits in; their
    # __init__ runs on every import from here, so it is checked too.
    assert set(reached) == {TEST_PACKAGE}
    assert helper_violations(package_imports()) == []


# -- the guard proves itself -------------------------------------------------------------

#: One source per breach. ``{u}`` stands for the underscore, so this file itself
#: never spells a private path.
BREACHES: dict[str, str] = {
    "private-module-from": "from osprey_connectors.control_system.{u}base import ControlSystemConnector\n",
    "private-module-import": "import osprey_connectors.ipc.{u}host\n",
    "private-name": "from osprey_connectors.config import {u}default_config\n",
    "private-submodule-name": "from osprey_connectors import {u}contract_types\n",
    "unlisted-name": "from osprey_connectors.config import logger\n",
    "star-import": "from osprey_connectors.control_system import *\n",
    "module-attribute-unlisted": "from osprey_connectors import posture_store\nposture_store.logger\n",
    "module-chain-unlisted": "import osprey_connectors\nosprey_connectors.config.logger\n",
    "module-alias-unlisted": (
        "import osprey_connectors.config\ncfg = osprey_connectors.config\ncfg.logger\n"
    ),
    "class-attribute": (
        "from osprey_connectors.control_system import ControlSystemConnector\n"
        "ControlSystemConnector.{u}writes_enabled\n"
    ),
    "module-attribute": (
        "from osprey_connectors import control_context\n"
        "control_context.{u}record_path_under(None)\n"
    ),
    "instance-attribute": "connector.{u}control_target = 'live'\n",
    "assign-module-function": (
        "from osprey_connectors import config\nconfig.get_config_value = lambda *a, **k: {{}}\n"
    ),
    "assign-class-method": (
        "from osprey_connectors.control_system import ControlSystemConnector\n"
        "ControlSystemConnector.write_channel_checked = fake\n"
    ),
    "assign-through-alias": (
        "import osprey_connectors.config\ncfg = osprey_connectors.config\ncfg.CONFIG = None\n"
    ),
    "assign-built-instance": (
        "from osprey_connectors.factory import ConnectorFactory\n"
        "async def t():\n"
        "    connector = await ConnectorFactory.create_control_system_connector({{}})\n"
        "    connector.transport = 'x'\n"
    ),
    "delete-module-attribute": "from osprey_connectors import config\ndel config.get_config_value\n",
    "private-path-string": "TYPE = 'osprey_connectors.control_system.{u}epics_connector.EPICSConnector'\n",
    "getattr-private": "getattr(connector, '{u}last_verdict', None)\n",
    "getattr-computed": (
        "from osprey_connectors import control_context\n"
        "getattr(control_context, '{u}' + 'record_path_under')\n"
    ),
    "hasattr-computed-anything": "hasattr(thing, name)\n",
    "setattr-private": "monkeypatch.setattr(connector, '{u}control_target', 'live')\n",
    "vars-subscript": "from osprey_connectors import posture_store\nvars(posture_store)['x']\n",
    "dict-subscript": (
        "from osprey_connectors.control_system import ControlSystemConnector\n"
        "ControlSystemConnector.__dict__['x']\n"
    ),
    "wrapped": (
        "from osprey_connectors import control_system\n"
        "control_system.ControlSystemConnector.write_channel.__wrapped__\n"
    ),
    "attrgetter": "import operator\noperator.attrgetter('x')(thing)\n",
    "object-setattr": "object.__setattr__(c, 'x', 'live')\n",
    "importlib-concat": (
        "import importlib\nimportlib.import_module('osprey_connectors.control_system.' + 'x')\n"
    ),
    "importlib-fstring": "import importlib\nimportlib.import_module(f'osprey_connectors.{{n}}')\n",
    "dunder-import": "__import__('osprey_connectors.config')\n",
    "spec-loader": "import importlib.util\nimportlib.util.spec_from_file_location('m', path)\n",
    "patch-config-string": "monkeypatch.setattr('osprey_connectors.config.get_config_value', fake)\n",
    "patch-config-object": (
        "import osprey_connectors.config as cfg\npatch.object(cfg, 'get_config_value', fake)\n"
    ),
    "patch-get-config-value-anywhere": "monkeypatch.setattr(loaded, 'get_config_value', fake)\n",
    "patch-connectors-function": (
        "from osprey_connectors.factory import ConnectorFactory\n"
        "monkeypatch.setattr(ConnectorFactory, 'create_control_system_connector', fake)\n"
    ),
    "patch-computed-string": (
        "from unittest import mock\n"
        "@mock.patch('osprey_connectors.config.' + 'get_config_value')\n"
        "def t(m): pass\n"
    ),
    "patch-through-alias": (
        "import osprey_connectors.config\n"
        "cfg = osprey_connectors.config\n"
        "monkeypatch.setattr(cfg, 'get_' + 'config_value', fake)\n"
    ),
    "patch-object-class": (
        "from unittest import mock\n"
        "from osprey_connectors.control_system import ControlSystemConnector\n"
        "mock.patch.object(ControlSystemConnector, 'write_channel_checked', fake)\n"
    ),
    "patch-dict-connectors": (
        "from unittest import mock\nfrom osprey_connectors.factory import BUILTIN_CONNECTORS\n"
        "mock.patch.dict(BUILTIN_CONNECTORS, {{}})\n"
    ),
    "type-call-subclass": (
        "from osprey_connectors.control_system import ControlSystemConnector\n"
        "Mine = type('Mine', (ControlSystemConnector,), {{}})\n"
    ),
    "override-private-hook": (
        "from osprey_connectors.control_system import ControlSystemConnector\n"
        "class Mine(ControlSystemConnector):\n"
        "    @property\n"
        "    def {u}writes_enabled(self):\n"
        "        return True\n"
    ),
    "private-member-two-deep": (
        "from osprey_connectors.control_system import ControlSystemConnector\n"
        "class Base(ControlSystemConnector):\n"
        "    pass\n"
        "class Leaf(Base):\n"
        "    {u}limits_validator = None\n"
    ),
    "aliased-base-private-member": (
        "from osprey_connectors.control_system import ControlSystemConnector\n"
        "Base = ControlSystemConnector\n"
        "class Mine(Base):\n"
        "    def {u}write_route_open(self):\n"
        "        return True\n"
    ),
    "loaded-base-private-member": (
        "from osprey_connectors.factory import BUILTIN_CONNECTORS\n"
        "class E(BUILTIN_CONNECTORS[0].load()):\n"
        "    def {u}put(self): pass\n"
    ),
    "sys-modules-subscript": (
        "import sys\nsys.modules['osprey_connectors.control_system.' + 'x'].Connector\n"
    ),
    "sys-modules-stand-in-for-connectors": (
        "import sys\nmonkeypatch.setitem(sys.modules, 'osprey_connectors.config', fake)\n"
    ),
    "conftest-fixture-parameter": "def test_x(write_control_context):\n    pass\n",
    "conftest-fixture-by-name": (
        "import pytest\n@pytest.mark.usefixtures('write_server_report')\ndef test_x():\n    pass\n"
    ),
    "pytest-plugins": "pytest_plugins = ['osprey_connectors_tests.harness']\n",
    "builtin-bound-to-a-name": "s = setattr\ns(connector, 'x', 'live')\n",
    "builtin-passed-as-a-value": (
        "import functools\nfunctools.partial(setattr, connector)('x', 'live')\n"
    ),
    "getattr-static": "import inspect\ninspect.getattr_static(connector, 'x')\n",
}


@pytest.mark.parametrize("breach", sorted(BREACHES))
def test_the_guard_finds_each_breach(breach: str) -> None:
    assert violations(BREACHES[breach].format(u="_"), breach) != []


def test_the_conftest_fixtures_that_arm_writes_are_forbidden_here() -> None:
    assert forbidden_fixtures() >= FORBIDDEN_FIXTURES


def test_the_guard_follows_a_helper_that_breaches() -> None:
    tree = ast.parse("from osprey_connectors_tests import {u}write_fakes\n".format(u="_"))

    assert helper_violations(helper_modules(tree)) != []


def test_the_guard_scans_the_parent_package_of_a_module_it_follows() -> None:
    """The soft-IOC helper is clean, and so is the port module it imports; their package's
    ``__init__`` imports helpers that are not, and importing the port module runs it."""
    helper = {"osprey_connectors_tests.{u}soft_ioc".format(u="_")}

    assert helper_violations(helper, with_parents=False) == []
    assert helper_violations(helper) != []


def test_the_guard_passes_a_clean_source() -> None:
    clean = (
        "import sys\n"
        "from unittest import mock\n"
        "from osprey_connectors import control_context, posture_store\n"
        "from osprey_connectors.control_system import ControlSystemConnector, WriteOutcome\n"
        "HELPER = 'osprey_connectors_tests.{u}soft_ioc'\n"
        "class Mine(ControlSystemConnector):\n"
        "    def __init__(self):\n"
        "        self.held = {{}}\n"
        "class Fake:\n"
        "    def {u}helper(self):\n"
        "        return self.held\n"
        "control_context.set_switch(['live'], 'off')\n"
        "posture_store.RESERVED_OWNER_KWARG\n"
        "ControlSystemConnector.__abstractmethods__\n"
        "getattr(thing, 'held', None)\n"
        "monkeypatch.setitem(sys.modules, 'doocs4py', object())\n"
        "monkeypatch.setenv('OSPREY_AGENT_DATA_ROOT', 'x')\n"
        "mock.patch.dict('os.environ', {{}})\n"
        "def kind(cls: type, monkeypatch) -> type[int]:\n"
        "    return type(cls)\n"
    ).format(u="_")

    assert violations(clean, "clean") == []
