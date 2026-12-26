"""The facility description and the panel engine keep to the imports of their packages.

The facility lives outside the framework as two distributions: the description, the
``osprey_facility`` package of ``osprey-facility`` (``packages/osprey-facility/src``), and
the panel engine, the ``osprey_panels`` package of ``osprey-panels``
(``packages/osprey-panels/src``). Which module goes where is written once, in the
import-linter contracts of ``pyproject.toml``; this module reads the sides from there and
checks the two edge classes import-linter cannot see:

* **A1, third-party imports.** import-linter only follows imports inside its root packages,
  so an import of any other distribution is invisible to it. Each package may import the
  standard library, the root packages import-linter already checks, and its own ruled
  dependency set (:data:`DESCRIPTION_DEPENDENCIES`, :data:`PANELS_DEPENDENCIES`); each
  package's sets are the dependencies its ``pyproject.toml`` declares.
* **A2, dynamic reaches.** ``importlib.import_module("...")``,
  ``importlib.resources.files("...")`` and a path climbed from ``__file__`` reach a module
  without an import statement. Such a reach is held to the contract row it crosses, the
  same rule a static import of that module would meet. Every source root (:data:`SOURCES`)
  is scanned whole, since framework modules reach the two packages too; a file is parsed
  only when its text spells one of the reaches, which keeps the scan fast.

Today's edges are ratchets (:data:`THIRD_PARTY_RATCHET`, :data:`DYNAMIC_RATCHET`), each
entry naming its ruling and the epic phase that removes it. A new edge fails, and so does
an entry whose edge is gone: the lists only shrink.

The completeness half keeps the contracts themselves whole:

* every module under the source roots (bar the build-written ``_version`` modules) is
  on exactly one side, a contract that names whole packages read as ``X`` plus ``X.**``;
  a new top-level package fails until a list names it;
* S1, S4 and S5 forbid whole packages, and the framework's own metadata never names
  ``osprey-panels``;
* every ``ignore_imports`` entry of the facility contracts sits under a ``# phase N``
  header naming an epic phase (2-6), read from the raw text since TOML drops comments,
  and none uses a wildcard;
* the public modules ``facility-public-api`` declares in its comment exist, are
  description modules and are not protected, and together with ``protected_modules``
  they cover the description exactly once;
* each declared public module names exactly one consumer (a fork/tool, a kind plug-in,
  an app, or a framework job naming the framework modules that import it), and the
  declared rows are the rows of the package README's "Public API" table;
* code outside ``osprey_panels`` imports only the modules the ``osprey-panels`` README's
  "Public API" table declares.

The scan functions take the source roots as an argument, so the detection tests can run
them on a temporary tree.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import sys
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: The ``osprey-facility`` distribution: its ``pyproject.toml``, README and ``src``.
FACILITY_PACKAGE = REPO / "packages" / "osprey-facility"

#: The ``osprey-panels`` distribution: its ``pyproject.toml``, README and ``src``.
PANELS_PACKAGE = REPO / "packages" / "osprey-panels"

#: The source roots scanned: the framework's (``osprey``), the description package's
#: (``osprey_facility``) and the panel engine's (``osprey_panels``). Each top-level
#: package with an ``__init__.py`` under a root is read.
SOURCES = (REPO / "src", FACILITY_PACKAGE / "src", PANELS_PACKAGE / "src")

#: Third-party import roots the description may use (ruling 3), each with its
#: distribution. The mml import layer additionally gets :data:`MML_DEPENDENCIES`, the
#: pyaml import layer :data:`PYAML_DEPENDENCIES`.
DESCRIPTION_DEPENDENCIES: Mapping[str, str] = {
    "pydantic": "pydantic (ruling 3)",
    "yaml": "PyYAML (ruling 3)",
    "packaging": "packaging (ruling 3)",
    "numpy": "numpy (ruling 3)",
}

#: The ``mml`` extra of the description (ruling 3), for ``osprey_facility.layers.mml``.
MML_DEPENDENCIES: Mapping[str, str] = {
    "scipy": "scipy (ruling 3, mml extra)",
    "at": "accelerator-toolbox (ruling 3, mml extra)",
}

#: The description modules the ``mml`` extra serves.
MML_PREFIX = "osprey_facility.layers.mml"

#: The ``pyaml`` extra of the description (ruling 3), for ``osprey_facility.layers.pyaml``.
PYAML_DEPENDENCIES: Mapping[str, str] = {
    "pyaml": "accelerator-middle-layer-apg (ruling 3, pyaml extra)",
    "at": "accelerator-toolbox (ruling 3, pyaml extra)",
}

#: The description modules the ``pyaml`` extra serves.
PYAML_PREFIX = "osprey_facility.layers.pyaml"

#: Third-party import roots the panel engine may use besides the standard library: the
#: validator of its vendored Screen-IR schema (ruling 8), the dependency ``osprey-panels``
#: declares.
PANELS_DEPENDENCIES: Mapping[str, str] = {
    "jsonschema": "jsonschema (ruling 8)",
}

#: Today's A1 edges, ``importer -> import root``, with ruling and removing phase.
THIRD_PARTY_RATCHET: Mapping[str, str] = {}

#: Today's A2 edges, ``importer -> target [spelling]``, with row, ruling and removing phase.
DYNAMIC_RATCHET: Mapping[str, str] = {}

#: Substrings one of which a file must contain to be parsed for A2.
_DYNAMIC_SPELLINGS = ("import_module", "__import__", "files(", "__file__")

DESCRIPTION, PANELS, FRAMEWORK = ("description", "panels", "framework")


# --- the sides, read from the contracts ------------------------------------------------


def _matches(module: str, pattern: str) -> bool:
    """Whether ``module`` is named by a contract entry (``as_packages = false``)."""
    if pattern.endswith(".**"):
        return module.startswith(pattern[:-2])
    if pattern.endswith(".*"):
        base = pattern[:-1]
        return module.startswith(base) and "." not in module[len(base) :]
    return module == pattern


def _named(module: str, patterns: Iterable[str]) -> bool:
    return any(_matches(module, pattern) for pattern in patterns)


@dataclass(frozen=True)
class Sides:
    """The module lists of the facility contracts.

    Attributes:
        description: Modules of the description (``facility-description-without-panels``;
            ``facility-description-standalone`` names the package whole).
        panels: Modules of the panel engine (``panels-document-only``).
        framework: Modules of the framework (``framework-without-panels``, the whole
            ``osprey`` package).
        non_public: Description modules the framework may not reach
            (``facility-public-api``).
        roots: import-linter's root packages, whose static imports it checks itself.
    """

    description: tuple[str, ...]
    panels: tuple[str, ...]
    framework: tuple[str, ...]
    non_public: tuple[str, ...]
    roots: tuple[str, ...]

    def naming(self, module: str) -> list[str]:
        """Every side whose contract list names ``module``; one, when the lists are whole."""
        return [
            side
            for side, patterns in (
                (DESCRIPTION, self.description),
                (PANELS, self.panels),
                (FRAMEWORK, self.framework),
            )
            if _named(module, patterns)
        ]

    def of(self, module: str) -> str | None:
        """The side ``module`` is on, or None when it is on none."""
        return next(iter(self.naming(module)), None)


PYPROJECT = REPO / "pyproject.toml"


def _importlinter(pyproject: Path = PYPROJECT) -> dict:
    """The ``[tool.importlinter]`` table of ``pyproject``."""
    return tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"]["importlinter"]


def _contracts(config: dict | None = None) -> dict[str, dict]:
    """The import-linter contracts by id, of ``config`` or else of ``pyproject.toml``."""
    return {contract["id"]: contract for contract in (config or _importlinter())["contracts"]}


def _listed(contract: dict, key: str) -> tuple[str, ...]:
    """The entries of ``contract[key]`` in ``as_packages = false`` spelling.

    import-linter reads an entry as a package unless the contract sets ``as_packages =
    false``; such an entry ``X`` names ``X`` and every module below it, ``X.**``.
    """
    entries = contract[key]
    if not contract.get("as_packages", True):
        return tuple(entries)
    return tuple(spelled for entry in entries for spelled in (entry, f"{entry}.**"))


def read_sides(pyproject: Path = PYPROJECT) -> Sides:
    """The sides as the contracts in ``pyproject`` list them."""
    config = _importlinter(pyproject)
    contracts = _contracts(config)
    wanted = (
        "facility-description-without-panels",
        "panels-document-only",
        "framework-without-panels",
        "facility-public-api",
    )
    missing = [cid for cid in wanted if cid not in contracts]
    assert not missing, f"pyproject.toml has no import-linter contract {missing}"
    return Sides(
        description=_listed(contracts["facility-description-without-panels"], "source_modules"),
        panels=_listed(contracts["panels-document-only"], "source_modules"),
        framework=_listed(contracts["framework-without-panels"], "source_modules"),
        non_public=_listed(contracts["facility-public-api"], "protected_modules"),
        roots=tuple(config["root_packages"]),
    )


# --- reading a module --------------------------------------------------------------------


@dataclass(frozen=True, order=True)
class Reach:
    """One place a module reaches another.

    Attributes:
        module: The module that reaches.
        line: The line it does so on.
        target: The module it reaches; for an import statement the module imported from.
        how: ``import`` for an import statement, else the dynamic spelling.
    """

    module: str
    line: int
    target: str
    how: str = "import"

    @property
    def edge(self) -> str:
        """The ratchet key of this reach."""
        if self.how == "import":
            return f"{self.module} -> {self.target.split('.')[0]}"
        return f"{self.module} -> {self.target} [{self.how}]"

    def __str__(self) -> str:
        return f"{self.module}:{self.line} -> {self.target}  [{self.how}]"


def _module_of(src: Path, path: Path) -> str | None:
    """The dotted name of the deepest module or package ``path`` lies in, under ``src``."""
    try:
        parts = list(path.relative_to(src).parts)
    except ValueError:
        return None
    if parts and parts[-1].endswith(".py"):
        parts[-1] = parts[-1][:-3]
        if parts[-1] == "__init__":
            parts.pop()
        elif (src.joinpath(*parts).with_suffix(".py")).is_file():
            return ".".join(parts)
    while parts and not (src.joinpath(*parts) / "__init__.py").is_file():
        parts.pop()
    return ".".join(parts) or None


def _climbed(node: ast.AST) -> int:
    """Directories ``node`` climbs from ``__file__``, or 0 when it is no such path.

    ``.parent`` climbs one, ``.parents[k]`` climbs ``k + 1`` and ``os.path.dirname``
    one; ``Path(__file__).parent`` is the module's own directory.
    """
    levels = 0
    while True:
        if isinstance(node, ast.Attribute) and node.attr == "parent":
            levels += 1
            node = node.value
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "parents"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            levels += node.slice.value + 1
            node = node.value.value
        elif (
            isinstance(node, ast.Call)
            and ast.unparse(node.func).rsplit(".", 1)[-1] == "dirname"
            and len(node.args) == 1
        ):
            levels += 1
            node = node.args[0]
        else:
            break
    if not levels:
        return 0
    named = any(isinstance(n, ast.Name) and n.id == "__file__" for n in ast.walk(node))
    return levels if named else 0


def _climb(node: ast.AST) -> tuple[int, list[str], bool] | None:
    """A path climbed from ``__file__``: levels, the constant parts joined on, and
    whether a non-constant part ended the walk down."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        parts = [node.right]
        base: ast.AST = node.left
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "joinpath"
    ):
        parts = list(node.args)
        base = node.func.value
    else:
        levels = _climbed(node)
        return (levels, [], False) if levels else None
    inner = _climb(base)
    if inner is None:
        return None
    levels, tail, open_ = inner
    for part in parts:
        if open_ or not (isinstance(part, ast.Constant) and isinstance(part.value, str)):
            open_ = True
            continue
        tail = [*tail, *part.value.split("/")]
    return levels, tail, open_


class _Reaches(ast.NodeVisitor):
    """Collects the reaches of one module, import statements included or not."""

    def __init__(self, src: Path, path: Path, module: str, text: str, *, imports: bool) -> None:
        self.src = src
        self.path = path
        self.module = module
        self.package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        self.imports = imports
        self.climbs = "__file__" in text
        self.found: list[Reach] = []
        self._seen: set[int] = set()

    def visit_Import(self, node: ast.Import) -> None:
        if self.imports:
            for alias in node.names:
                self.found.append(Reach(self.module, node.lineno, alias.name))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self.imports and not node.level and node.module:
            self.found.append(Reach(self.module, node.lineno, node.module))

    def visit_Call(self, node: ast.Call) -> None:
        called = ast.unparse(node.func).rsplit(".", 1)[-1]
        first = node.args[0] if node.args else None
        if (
            called in ("files", "import_module", "__import__")
            and isinstance(first, ast.Constant)
            and isinstance(first.value, str)
        ):
            target = first.value
            if called == "import_module" and target.startswith("."):
                package = node.args[1] if len(node.args) > 1 else None
                if not (isinstance(package, ast.Constant) and isinstance(package.value, str)):
                    package = None
                base = package.value if package else self.package
                level = len(target) - len(target.lstrip("."))
                head = base.split(".")[: len(base.split(".")) - (level - 1)]
                target = ".".join([*head, *([target.lstrip(".")] if target.strip(".") else [])])
            how = "import_module" if called == "__import__" else called
            self.found.append(Reach(self.module, node.lineno, target, how))
        self.generic_visit(node)

    def generic_visit(self, node: ast.AST) -> None:
        if (
            self.climbs
            and isinstance(node, (ast.Attribute, ast.Subscript, ast.BinOp, ast.Call))
            and id(node) not in self._seen
        ):
            climb = _climb(node)
            if climb is not None:
                # The outermost expression is visited first and reaches furthest.
                self._seen.update(id(n) for n in ast.walk(node))
                levels, tail, _ = climb
                where = Path(os.path.normpath(self.path.parents[levels - 1].joinpath(*tail)))
                target = _module_of(self.src, where)
                if target is not None:
                    line = getattr(node, "lineno", 0)
                    self.found.append(Reach(self.module, line, target, "__file__"))
        super().generic_visit(node)


@functools.cache
def scan(sources: tuple[Path, ...], sides: Sides) -> tuple[tuple[str | None, Reach], ...]:
    """Every reach under ``sources`` relevant to A1 or A2, with the importer's side.

    A description or panel-engine module is read whole; any other module only when its
    text spells a dynamic reach, and then for its dynamic reaches alone.
    """
    return tuple(_scan(sources, sides))


#: A ledger entry folder (``entries/<format:03d>-<slug>``): data, not a package. Its
#: ``step.py`` and ``check.py`` are never imported, so they are no module of any side.
_LEDGER_ENTRY = re.compile(r"^\d{3}-.+$")


def _in_ledger_entry(path: Path) -> bool:
    """Whether ``path`` lies in a ledger entry folder."""
    return any(
        parent == "entries" and _LEDGER_ENTRY.match(name)
        for parent, name in zip(path.parts, path.parts[1:], strict=False)
    )


def _module_files(sources: tuple[Path, ...]) -> Iterator[tuple[Path, Path, str]]:
    """Each source file of the packages under ``sources`` with its root and module.

    A file's module is named against its own root, so a package installed from another
    ``src`` reads as it imports. Ledger entry folders are skipped.
    """
    for src in sources:
        for package in sorted(src.iterdir()):
            if not (package / "__init__.py").is_file():
                continue
            for path in sorted(package.rglob("*.py")):
                if "__pycache__" in path.parts or _in_ledger_entry(path.relative_to(src)):
                    continue
                if module := _module_of(src, path):
                    yield src, path, module


def _scan(sources: tuple[Path, ...], sides: Sides) -> Iterator[tuple[str | None, Reach]]:
    for src, path, module in _module_files(sources):
        side = sides.of(module)
        whole = side in (DESCRIPTION, PANELS)
        text = path.read_text(encoding="utf-8")
        if not whole and not any(spelling in text for spelling in _DYNAMIC_SPELLINGS):
            continue
        visitor = _Reaches(src, path, module, text, imports=whole)
        visitor.visit(ast.parse(text, filename=str(path)))
        for reach in visitor.found:
            yield side, reach


# --- the rules ---------------------------------------------------------------------------


def allowed_third_party(module: str) -> Mapping[str, str]:
    """The third-party import roots ``module``'s package allows besides the stdlib."""
    if module == MML_PREFIX or module.startswith(MML_PREFIX + "."):
        return {**DESCRIPTION_DEPENDENCIES, **MML_DEPENDENCIES}
    if module == PYAML_PREFIX or module.startswith(PYAML_PREFIX + "."):
        return {**DESCRIPTION_DEPENDENCIES, **PYAML_DEPENDENCIES}
    return DESCRIPTION_DEPENDENCIES


def third_party_edges(sources: tuple[Path, ...], sides: Sides) -> dict[str, list[Reach]]:
    """A1: imports of a description or panel-engine module outside its dependency set."""
    stdlib = sys.stdlib_module_names
    found: dict[str, list[Reach]] = {}
    for side, reach in scan(sources, sides):
        if reach.how != "import" or side not in (DESCRIPTION, PANELS):
            continue
        root = reach.target.split(".")[0]
        if root in stdlib or root in sides.roots:
            continue
        allowed = PANELS_DEPENDENCIES if side == PANELS else allowed_third_party(reach.module)
        if root not in allowed:
            found.setdefault(reach.edge, []).append(reach)
    return found


def crossed_row(side: str | None, target: str, sides: Sides) -> str | None:
    """The contract row a reach from ``side`` to ``target`` breaks, or None."""
    to = sides.of(target)
    connectors = target.split(".")[0] == "osprey_connectors"
    if side == DESCRIPTION and to == FRAMEWORK:
        return "S1"
    if side == DESCRIPTION and to == PANELS:
        return "S2"
    if side == PANELS and to == DESCRIPTION:
        return "S3"
    if side == PANELS and (to == FRAMEWORK or connectors):
        return "S4"
    if side == FRAMEWORK and to == PANELS:
        return "S5"
    if side == FRAMEWORK and to == DESCRIPTION and _named(target, sides.non_public):
        return "S6"
    return None


def dynamic_edges(sources: tuple[Path, ...], sides: Sides) -> dict[str, list[Reach]]:
    """A2: dynamic reaches anywhere under ``sources`` that cross a contract row."""
    found: dict[str, list[Reach]] = {}
    for side, reach in scan(sources, sides):
        if reach.how != "import" and crossed_row(side, reach.target, sides):
            found.setdefault(reach.edge, []).append(reach)
    return found


def _report(title: str, edges: Mapping[str, list[Reach]], keys: Iterable[str]) -> str:
    lines = [f"{title}:"]
    for key in sorted(keys):
        lines.append(f"  {key}")
        lines.extend(f"    {reach}" for reach in sorted(edges.get(key, ())))
    return "\n".join(lines)


# --- the tests ---------------------------------------------------------------------------


def test_every_contract_side_names_some_module() -> None:
    sides = read_sides()
    assert sides.description and sides.panels and sides.framework and sides.non_public


def test_the_two_packages_import_only_their_dependency_sets() -> None:
    """A description or panel-engine import of another distribution is ruled (A1)."""
    edges = third_party_edges(SOURCES, read_sides())
    new = edges.keys() - THIRD_PARTY_RATCHET.keys()
    assert not new, _report(
        "Imports outside the package's dependency set (rule out, or name the "
        "dependency in DESCRIPTION_DEPENDENCIES / PANELS_DEPENDENCIES with its ruling)",
        edges,
        new,
    )


def _distribution(requirement: str) -> str:
    """The normalised distribution name of a PEP 508 requirement string."""
    name = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement)
    assert name, f"unreadable requirement {requirement!r}"
    return re.sub(r"[-_.]+", "-", name.group(0)).lower()


def _distributions(dependencies: Mapping[str, str]) -> set[str]:
    """The distributions a dependency set names, its values reading ``dist (ruling)``."""
    return {_distribution(why.split(" (")[0]) for why in dependencies.values()}


def test_the_description_sets_are_what_osprey_facility_declares() -> None:
    """A1 per package: the import roots allowed are the package's own dependencies.

    ``osprey_connectors`` is a root package (import-linter checks it) and the one
    declared dependency no set names.
    """
    project = tomllib.loads((FACILITY_PACKAGE / "pyproject.toml").read_text("utf-8"))["project"]
    declared = {_distribution(requirement) for requirement in project["dependencies"]}
    assert declared == _distributions(DESCRIPTION_DEPENDENCIES) | {"osprey-connectors"}, (
        "osprey-facility's dependencies and DESCRIPTION_DEPENDENCIES differ"
    )
    extra = {_distribution(r) for r in project["optional-dependencies"]["mml"]}
    assert extra == _distributions(MML_DEPENDENCIES), (
        "osprey-facility's mml extra and MML_DEPENDENCIES differ"
    )
    extra = {_distribution(r) for r in project["optional-dependencies"]["pyaml"]}
    assert extra == _distributions(PYAML_DEPENDENCIES), (
        "osprey-facility's pyaml extra and PYAML_DEPENDENCIES differ"
    )


def test_the_panels_set_is_what_osprey_panels_declares() -> None:
    """A1 for the panel engine: its import roots are the package's own dependencies."""
    project = tomllib.loads((PANELS_PACKAGE / "pyproject.toml").read_text("utf-8"))["project"]
    declared = {_distribution(requirement) for requirement in project["dependencies"]}
    assert declared == _distributions(PANELS_DEPENDENCIES), (
        "osprey-panels's dependencies and PANELS_DEPENDENCIES differ"
    )
    assert not project.get("optional-dependencies"), "osprey-panels declares an extra"


def test_every_third_party_ratchet_entry_is_still_an_edge() -> None:
    edges = third_party_edges(SOURCES, read_sides())
    stale = THIRD_PARTY_RATCHET.keys() - edges.keys()
    assert not stale, (
        f"THIRD_PARTY_RATCHET entries whose edge is gone, delete them: {sorted(stale)}"
    )


def test_no_dynamic_reach_crosses_a_contract_row() -> None:
    """``import_module``, ``resources.files`` and ``__file__`` climbs meet the contracts (A2)."""
    sides = read_sides()
    edges = dynamic_edges(SOURCES, sides)
    new = edges.keys() - DYNAMIC_RATCHET.keys()
    rows = {
        key: crossed_row(sides.of(edges[key][0].module), edges[key][0].target, sides) for key in new
    }
    assert not new, _report(
        "Dynamic reaches crossing a contract row (row per edge: "
        + ", ".join(f"{key} = {row}" for key, row in sorted(rows.items()))
        + ")",
        edges,
        new,
    )


def test_every_dynamic_ratchet_entry_is_still_an_edge() -> None:
    edges = dynamic_edges(SOURCES, read_sides())
    stale = DYNAMIC_RATCHET.keys() - edges.keys()
    assert not stale, f"DYNAMIC_RATCHET entries whose edge is gone, delete them: {sorted(stale)}"


def test_every_ratchet_entry_names_its_ruling_and_phase() -> None:
    for key, why in {**THIRD_PARTY_RATCHET, **DYNAMIC_RATCHET}.items():
        assert "ruling" in why and "phase" in why, f"{key!r}: {why!r}"


# --- completeness ------------------------------------------------------------------------

#: The import-linter contracts that encode the facility boundaries (rows S1-S6).
FACILITY_CONTRACTS = (
    "facility-description-standalone",
    "facility-description-without-panels",
    "panels-document-only",
    "panels-standalone",
    "framework-without-panels",
    "facility-public-api",
)

#: The epic phases a ratchet entry may name: phase 1 adds the entries, 2-6 remove them.
EPIC_PHASES = range(2, 7)

#: Modules no contract names: the ``_version`` modules are written by the build and
#: missing on a fresh clone, so import-linter would refuse them (the policy comment of
#: the contracts).
UNLISTED = frozenset({"osprey._version", "osprey_facility._version", "osprey_panels._version"})

#: The contract lists that spell the framework, where a new top-level framework package
#: would go. S1 and S4 forbid ``osprey`` whole and spell none of it.
FRAMEWORK_LISTS = ("framework-without-panels.source_modules",)

#: The root packages the facility contracts name modules of.
CONTRACT_ROOTS = frozenset({"osprey", "osprey_facility", "osprey_panels"})

#: The consumers a public description module may serve besides a framework job, which
#: names the framework modules that import it (the package README's "Public API" table).
CONSUMERS = ("fork/tool", "kind plug-in", "app")

#: A framework job: ``framework job:`` and one or more backticked framework modules.
_FRAMEWORK_JOB = re.compile(r"framework job: `osprey(?:\.\w+)*`(?:, `osprey(?:\.\w+)*`)*")

#: A public row of ``facility-public-api``'s comment: `` `module` | consumer ``.
_PUBLIC_ROW = re.compile(r"^`(osprey_facility(?:\.\w+)*)`(?:\s*\|\s*(.*?))?\s*$")

#: A row of the package README's "Public API" table.
_README_ROW = re.compile(r"^\|\s*`(osprey_facility(?:\.\w+)*)`\s*\|\s*(.+?)\s*\|\s*$")

_PHASE = re.compile(r"#\s*phase\s+(\d+)\b")
_ENTRY = re.compile(r'^\s*"([^"]*)"\s*,?\s*(#.*)?$')


def modules(sources: tuple[Path, ...]) -> list[str]:
    """Every module and package under ``sources``, by dotted name."""
    return sorted({module for _, _, module in _module_files(sources)})


def misclassified(sources: tuple[Path, ...], sides: Sides) -> dict[str, list[str]]:
    """Modules on no side or on several, with the sides that name them."""
    found: dict[str, list[str]] = {}
    for module in modules(sources):
        if module in UNLISTED:
            continue
        named = sides.naming(module)
        if len(named) != 1:
            found[module] = named
    return found


def contract_blocks(text: str) -> dict[str, list[str]]:
    """The raw lines of each import-linter contract in ``pyproject.toml`` text, by id."""
    blocks: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("["):
            current = None
            if line.strip() == "[[tool.importlinter.contracts]]":
                current = []
        if current is None:
            continue
        current.append(line)
        if match := re.match(r'^id\s*=\s*"([^"]+)"', line):
            blocks[match.group(1)] = current
    return blocks


def ignore_phases(block: list[str]) -> list[tuple[str, int | None]]:
    """Each ``ignore_imports`` entry of a raw contract block with the phase it sits under.

    A ``# phase N`` comment sets the phase for the entries after it; a comment that
    names no phase continues the header above it.
    """
    entries: list[tuple[str, int | None]] = []
    inside = False
    phase: int | None = None
    for line in block:
        stripped = line.strip()
        if not inside:
            inside = stripped.startswith("ignore_imports") and stripped.endswith("[")
            continue
        if stripped == "]":
            break
        if stripped.startswith("#"):
            if match := _PHASE.match(stripped):
                phase = int(match.group(1))
            continue
        if match := _ENTRY.match(line):
            entries.append((match.group(1), phase))
        elif stripped:
            entries.append((stripped, None))
    return entries


def public_rows(block: list[str]) -> list[tuple[str, str]]:
    """The public rows, ``(module, consumer)``, a ``facility-public-api`` block declares.

    The declaration is the comment lines after the one ending ``Public:`` and before the
    one starting ``The modules listed below``, each a `` `module` | consumer `` row; a row
    without a consumer reads with an empty one.
    """
    comments = [line.strip().lstrip("#").strip() for line in block if line.strip().startswith("#")]
    opening = [i for i, text in enumerate(comments) if text.endswith("Public:")]
    closing = [i for i, text in enumerate(comments) if text.startswith("The modules listed below")]
    assert len(opening) == 1 and len(closing) == 1 and opening[0] < closing[0], (
        "facility-public-api's comment declares no public set: a line ending 'Public:', "
        "the rows, then a line starting 'The modules listed below'"
    )
    rows: list[tuple[str, str]] = []
    for text in comments[opening[0] + 1 : closing[0]]:
        match = _PUBLIC_ROW.match(text)
        assert match, f"facility-public-api: not a `module` | consumer row: {text!r}"
        rows.append((match.group(1), match.group(2) or ""))
    return rows


def consumer_fault(consumer: str) -> str | None:
    """Why ``consumer`` is not exactly one consumer, or None when it is."""
    if not consumer:
        return "names no consumer"
    if consumer in CONSUMERS or _FRAMEWORK_JOB.fullmatch(consumer):
        return None
    return f"is not exactly one of {', '.join(CONSUMERS)}, framework job: `osprey.<module>`"


def consumer_faults(rows: Iterable[tuple[str, str]]) -> dict[str, str]:
    """The public rows whose consumer is faulty, by module, with the fault."""
    return {module: fault for module, consumer in rows if (fault := consumer_fault(consumer))}


def readme_rows(readme: Path = FACILITY_PACKAGE / "README.md") -> list[tuple[str, str]]:
    """The rows of the package README's "Public API" table, ``(module, consumer)``."""
    return [
        (match.group(1), match.group(2))
        for line in readme.read_text(encoding="utf-8").splitlines()
        if (match := _README_ROW.match(line))
    ]


def _pyproject_text() -> str:
    return PYPROJECT.read_text(encoding="utf-8")


def _public_rows() -> list[tuple[str, str]]:
    """The public rows ``facility-public-api`` declares in ``pyproject.toml``."""
    return public_rows(contract_blocks(_pyproject_text())["facility-public-api"])


def _declared_public() -> list[str]:
    """The public modules ``facility-public-api`` declares in ``pyproject.toml``."""
    return [module for module, _ in _public_rows()]


def test_every_module_is_on_exactly_one_side() -> None:
    """A new module, a new top-level package included, fails until a contract lists it."""
    wrong = misclassified(SOURCES, read_sides())
    nowhere = sorted(module for module, named in wrong.items() if not named)
    several = {module: named for module, named in wrong.items() if named}
    assert not wrong, (
        "Modules the facility contracts place on no side or on several; each module is "
        "on exactly one. A new top-level framework package goes into "
        + ", ".join(FRAMEWORK_LISTS)
        + "; a description or panel-engine module into that side's lists.\n"
        f"  on no side: {nowhere}\n"
        f"  on several: {several}"
    )


def test_osprey_facility_never_imports_osprey() -> None:
    """S1 forbids the whole framework to the whole package, as ``connectors-standalone``."""
    contract = _contracts()["facility-description-standalone"]
    assert (contract["type"], contract["source_modules"], contract["forbidden_modules"]) == (
        "forbidden",
        ["osprey_facility"],
        ["osprey"],
    )
    assert contract.get("as_packages", True), "S1 must read its two modules as packages"
    assert read_sides().description == ("osprey_facility", "osprey_facility.**"), (
        "the description side (S2-S3, S6's allowed importers) is the whole package"
    )


def _shape(cid: str) -> tuple[str, list[str], list[str], bool]:
    """A contract's type, lists and package reading; it must ignore no import."""
    contract = _contracts()[cid]
    assert not contract.get("ignore_imports"), f"{cid} ignores imports, its ratchet is done"
    return (
        contract["type"],
        contract["source_modules"],
        contract["forbidden_modules"],
        contract.get("as_packages", True),
    )


def test_osprey_panels_never_imports_the_framework_or_connectors() -> None:
    """S4 forbids the whole framework and the whole connector package to the whole engine;
    the description is S3's."""
    assert _shape("panels-standalone") == (
        "forbidden",
        ["osprey_panels"],
        ["osprey", "osprey_connectors"],
        True,
    )
    assert read_sides().panels == ("osprey_panels", "osprey_panels.**"), (
        "the panel-engine side (S3, S4) is the whole package"
    )


def test_the_framework_never_imports_osprey_panels() -> None:
    """S5 forbids the whole engine to the whole framework."""
    assert _shape("framework-without-panels") == ("forbidden", ["osprey"], ["osprey_panels"], True)
    assert read_sides().framework == ("osprey", "osprey.**")


def test_the_framework_metadata_never_names_osprey_panels() -> None:
    """The framework does not depend on the engine: no ``[project]`` dependency or extra
    names it, so a release never resolves it (the checkout gets it from the dev group)."""
    project = tomllib.loads(_pyproject_text())["project"]
    requirements = {
        "dependencies": project.get("dependencies", []),
        **{
            f"optional-dependencies.{extra}": listed
            for extra, listed in project.get("optional-dependencies", {}).items()
        },
    }
    naming = {
        where: [r for r in listed if _distribution(r) == "osprey-panels"]
        for where, listed in requirements.items()
    }
    naming = {where: listed for where, listed in naming.items() if listed}
    assert not naming, f"the framework's [project] names osprey-panels: {naming}"


def test_the_contracts_name_only_existing_modules() -> None:
    """A list entry that names no module is a typo or a module since moved."""
    existing = modules(SOURCES)
    contracts = _contracts()
    stale = {
        f"{cid}.{key}": [
            pattern
            for pattern in contracts[cid].get(key, ())
            if pattern.split(".")[0] in CONTRACT_ROOTS
            and not any(_matches(module, pattern) for module in existing)
        ]
        for cid in FACILITY_CONTRACTS
        for key in ("source_modules", "forbidden_modules", "protected_modules", "allowed_importers")
    }
    stale = {where: patterns for where, patterns in stale.items() if patterns}
    assert not stale, f"Contract entries naming no module under the source roots: {stale}"


def test_every_ignored_import_sits_under_an_epic_phase_header() -> None:
    blocks = contract_blocks(_pyproject_text())
    contracts = _contracts()
    for cid in FACILITY_CONTRACTS:
        assert cid in blocks, f"pyproject.toml has no import-linter contract {cid!r}"
        entries = ignore_phases(blocks[cid])
        assert [entry for entry, _ in entries] == contracts[cid].get("ignore_imports", []), (
            f"{cid}: the raw ignore_imports lines do not read as the parsed list; keep one "
            "quoted entry per line"
        )
        unphased = [entry for entry, phase in entries if phase not in EPIC_PHASES]
        assert not unphased, (
            f"{cid}: ignore_imports entries under no '# phase N' header naming an epic "
            f"phase ({EPIC_PHASES.start}-{EPIC_PHASES.stop - 1}): {unphased}"
        )


def test_no_ignored_import_uses_a_wildcard() -> None:
    """One importer -> imported pair per entry, so a removed edge leaves one stale entry."""
    contracts = _contracts()
    wild = {
        cid: [entry for entry in contracts[cid].get("ignore_imports", []) if "*" in entry]
        for cid in FACILITY_CONTRACTS
    }
    wild = {cid: entries for cid, entries in wild.items() if entries}
    assert not wild, f"ignore_imports entries with a wildcard: {wild}"


def test_the_declared_public_set_names_existing_description_modules() -> None:
    sides = read_sides()
    public = _declared_public()
    existing = set(modules(SOURCES))
    missing = [module for module in public if module not in existing]
    assert not missing, f"facility-public-api declares modules that do not exist: {missing}"
    elsewhere = [module for module in public if sides.of(module) != DESCRIPTION]
    assert not elsewhere, f"facility-public-api declares non-description modules: {elsewhere}"
    protected = [module for module in public if _named(module, sides.non_public)]
    assert not protected, f"facility-public-api declares protected modules public: {protected}"


def test_every_description_module_is_public_or_protected() -> None:
    sides = read_sides()
    public = set(_declared_public())
    description = [module for module in modules(SOURCES) if sides.of(module) == DESCRIPTION]
    undeclared = [
        module
        for module in description
        if module not in public and module not in UNLISTED and not _named(module, sides.non_public)
    ]
    assert not undeclared, (
        "Description modules neither declared public in facility-public-api's comment nor "
        f"listed in its protected_modules: {undeclared}"
    )


def test_every_public_module_names_exactly_one_consumer() -> None:
    rows = _public_rows()
    named = [module for module, _ in rows]
    assert len(named) == len(set(named)), "facility-public-api declares a module twice"
    faults = consumer_faults(rows)
    assert not faults, f"facility-public-api rows whose consumer is wrong: {faults}"


def test_a_framework_job_names_framework_modules() -> None:
    """The modules a framework job names exist and are framework modules."""
    sides = read_sides()
    existing = set(modules(SOURCES))
    jobs = {
        module: re.findall(r"`([^`]+)`", consumer)
        for module, consumer in _public_rows()
        if consumer.startswith("framework job: ")
    }
    wrong = {
        module: [job for job in named if job not in existing or sides.of(job) != FRAMEWORK]
        for module, named in jobs.items()
    }
    wrong = {module: named for module, named in wrong.items() if named}
    assert not wrong, f"framework jobs naming no framework module: {wrong}"


def test_the_readme_table_is_the_declared_public_set() -> None:
    """The contract comment and the package README carry the same rows, in one order."""
    readme = readme_rows()
    assert readme, "packages/osprey-facility/README.md has no 'Public API' table rows"
    assert _public_rows() == readme, (
        "facility-public-api's Public rows and the README's 'Public API' table differ; "
        "copy each `module` | consumer row across"
    )


# --- the panel engine's public set -----------------------------------------------------------

#: A row of the ``osprey-panels`` README's "Public API" table.
_PANELS_README_ROW = re.compile(r"^\|\s*`(osprey_panels(?:\.\w+)*)`\s*\|\s*(.+?)\s*\|\s*$")

#: Any spelling of the engine's package name, which a file must contain to be parsed.
_PANELS_NAME = re.compile(r"\bosprey_panels\b")


def panels_public(readme: Path = PANELS_PACKAGE / "README.md") -> frozenset[str]:
    """The modules the ``osprey-panels`` README's "Public API" table declares public."""
    return frozenset(
        match.group(1)
        for line in readme.read_text(encoding="utf-8").splitlines()
        if (match := _PANELS_README_ROW.match(line))
    )


def _panels_module(name: str, package_src: Path) -> bool:
    """Whether ``name`` is a module or package of the engine under ``package_src``."""
    path = package_src.joinpath(*name.split("."))
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def _panels_targets(tree: ast.AST, package_src: Path) -> Iterator[tuple[int, str]]:
    """Each engine module ``tree`` imports, with its line.

    ``from osprey_panels.x import y`` imports ``osprey_panels.x`` and, when ``y`` is a
    module of the engine, ``osprey_panels.x.y`` too; ``import_module`` and ``__import__``
    with a literal name count as imports.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            yield node.lineno, node.module
            for alias in node.names:
                below = f"{node.module}.{alias.name}"
                if node.module.split(".")[0] == "osprey_panels" and _panels_module(
                    below, package_src
                ):
                    yield node.lineno, below
        elif (
            isinstance(node, ast.Call)
            and ast.unparse(node.func).rsplit(".", 1)[-1] in ("import_module", "__import__")
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            yield node.lineno, node.args[0].value


def private_panels_imports(
    roots: Iterable[Path], public: frozenset[str], package_src: Path = PANELS_PACKAGE / "src"
) -> list[str]:
    """Imports of a non-public engine module in the Python files under ``roots``."""
    found: list[str] = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            if not _PANELS_NAME.search(text):
                continue
            for line, target in _panels_targets(ast.parse(text, filename=str(path)), package_src):
                if target.split(".")[0] == "osprey_panels" and target not in public:
                    found.append(f"{path.relative_to(root.parent)}:{line} -> {target}")
    return found


#: The code outside the engine: the framework, the root tests and every other package.
OUTSIDE_PANELS = (
    REPO / "src",
    REPO / "tests",
    *sorted(
        package / part
        for package in (REPO / "packages").iterdir()
        if package != PANELS_PACKAGE
        for part in ("src", "tests")
        if (package / part).is_dir()
    ),
)


def test_the_panels_readme_declares_a_public_set() -> None:
    public = panels_public()
    assert "osprey_panels" in public, "packages/osprey-panels/README.md has no Public API rows"
    missing = sorted(m for m in public if not _panels_module(m, PANELS_PACKAGE / "src"))
    assert not missing, f"the osprey-panels README declares modules that do not exist: {missing}"


def test_code_outside_the_engine_imports_only_its_public_modules() -> None:
    """Every other module of ``osprey_panels`` is private to the package and its suite."""
    private = private_panels_imports(OUTSIDE_PANELS, panels_public())
    assert not private, (
        "Imports of osprey_panels modules the package README's 'Public API' table does not "
        "declare (import a public module, or make the module public with its consumer row):\n  "
        + "\n  ".join(private)
    )


def test_ledger_entry_code_is_excluded_from_the_module_walk_and_mypy(tmp_path: Path) -> None:
    """Two entries' ``step.py``/``check.py`` never become modules, here or for mypy."""
    entry_files = [
        "osprey_facility/entries/009-x/step.py",
        "osprey_facility/entries/010-y/check.py",
        "osprey/upgrade/entries/009-x/step.py",
        "osprey/upgrade/entries/010-y/check.py",
    ]
    for name in ("osprey_facility/__init__.py", "osprey/__init__.py", "osprey/upgrade/__init__.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("", encoding="utf-8")
    (tmp_path / "osprey" / "upgrade" / "entries.py").write_text("", encoding="utf-8")
    for name in entry_files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("def plan(_root):\n    return {}\n", encoding="utf-8")

    assert modules((tmp_path,)) == [
        "osprey",
        "osprey.upgrade",
        "osprey.upgrade.entries",
        "osprey_facility",
    ]

    excludes = tomllib.loads(_pyproject_text())["tool"]["mypy"]["exclude"]

    def excluded(path: str) -> bool:
        return any(re.search(pattern, path) for pattern in excludes)

    for name in entry_files:
        root = "src" if name.startswith("osprey/") else "packages/osprey-facility/src"
        assert excluded(f"{root}/{name}"), f"mypy would check {root}/{name}"
    assert not excluded("src/osprey/upgrade/entries.py")
    assert not excluded("packages/osprey-facility/src/osprey_facility/ledger.py")
