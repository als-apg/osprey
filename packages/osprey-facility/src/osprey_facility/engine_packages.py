"""The engine packages a facility tree declares: ``simulation/engines.yaml``.

A machine whose models run on an engine OSPREY does not ship declares that
engine's Python distribution in its facility tree, in one of three forms::

    packages:
      - path: engines/tao              # a source directory in the tree
        system:                        # Debian packages, both lists optional
          build: [gfortran]
          run: [libgfortran5]
      - wheel: wheels/eng-1.0-py3-none-any.whl   # a wheel in the tree
      - requirement: pytao==0.4.1      # one exact pin from the index

The declaration is a machine fact read from the machine root. The declared
paths and wheels reach the engine image only through its staged build context;
they are never machine entries (:attr:`FacilityRoots.engine_paths
<osprey_facility.roots.FacilityRoots.engine_paths>`), so no render copies them
and no facility digest folds them.

:func:`read_declaration` validates and refuses every static defect with a
:class:`~osprey_facility.errors.FacilityBuildError` naming the file, the entry
and a remedy. :func:`enumerate_engine_inputs` lists the declared files without
validating, for consumers (fingerprints, protected paths) that must never raise
on a malformed file.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from packaging.requirements import InvalidRequirement, Requirement

from osprey_facility import source_tree
from osprey_facility.errors import FacilityBuildError
from osprey_facility.roots import FacilityRoots, is_vcs_metadata

__all__ = [
    "DECLARATION_FILE",
    "DECLARATION_SLOT",
    "DeclaredPackage",
    "EngineDeclaration",
    "enumerate_engine_inputs",
    "package_files",
    "read_declaration",
    "with_engine_paths",
]

#: The facility slot of the declaration.
DECLARATION_SLOT = "engine_packages"

#: Where the declaration is authored, relative to the machine root.
DECLARATION_FILE: str = source_tree.path(DECLARATION_SLOT)

#: The three forms of a declared package, in the order an entry is read.
_FORMS: tuple[str, ...] = ("path", "wheel", "requirement")

#: The forms that name a file or directory in the tree.
_TREE_FORMS: tuple[str, ...] = ("path", "wheel")

#: The keys a ``system:`` mapping may carry.
_SYSTEM_KEYS: tuple[str, ...] = ("build", "run")

#: The files that make a directory a Python package a builder can build.
_PROJECT_FILES: tuple[str, ...] = ("pyproject.toml", "setup.py")

#: A Debian package name (Debian Policy 5.6.1).
_DEBIAN_NAME = re.compile(r"[a-z0-9][a-z0-9+.-]+")

#: Directories of a source package that are never its content.
_BYTECODE_DIR = "__pycache__"

_RECORD_KIND = "engine-package"
_KIND = "source-invalid"
_ROOT_ENTRY = "packages"


@dataclass(frozen=True)
class DeclaredPackage:
    """One declared engine package.

    Attributes:
        form: ``path``, ``wheel`` or ``requirement``.
        spec: The tree-relative POSIX path of a ``path`` or ``wheel``; the
            exact pin of a ``requirement``.
        system_build: Debian packages its build needs.
        system_run: Debian packages it needs at run time.
    """

    form: Literal["path", "wheel", "requirement"]
    spec: str
    system_build: tuple[str, ...] = ()
    system_run: tuple[str, ...] = ()


@dataclass(frozen=True)
class EngineDeclaration:
    """A validated ``simulation/engines.yaml``.

    Attributes:
        root: The machine root the file was read from.
        source: The file, relative to ``root``.
        packages: The declared packages, in file order.
    """

    root: Path
    source: str
    packages: tuple[DeclaredPackage, ...]

    def inputs(self) -> tuple[tuple[str, Path], ...]:
        """The declaration file, then every declared path and wheel, once each.

        Returns:
            ``(tree-relative POSIX path, absolute path)`` pairs, in file order.
        """
        specs = [package.spec for package in self.packages if package.form in _TREE_FORMS]
        return ((self.source, self.root / self.source), *_pairs(self.root, specs))

    def digest(self, *, cutoff: str | None = None) -> str:
        """The declaration digest: one SHA-256 over everything the image installs from.

        It folds the normalised declaration (every form, pin and system list),
        the content of every declared path package (VCS metadata and bytecode
        excluded) and every declared wheel, and the dependency cutoff when one
        is given. It never depends on where the tree sits on disk.

        Args:
            cutoff: The upload-time cutoff the image resolves new distributions
                under, as staged.

        Returns:
            The hex digest.
        """
        sha = hashlib.sha256()
        normalised = [dataclasses.asdict(package) for package in self.packages]
        _fold(sha, "declaration", json.dumps(normalised, sort_keys=True).encode())
        for package in self.packages:
            where = self.root / package.spec
            if package.form == "path":
                for rel, file in package_files(where):
                    _fold(sha, f"path:{package.spec}:{rel}", file.read_bytes())
            elif package.form == "wheel":
                _fold(sha, f"wheel:{package.spec}", where.read_bytes())
        if cutoff is not None:
            _fold(sha, "cutoff", cutoff.encode())
        return sha.hexdigest()


def read_declaration(root: Path) -> EngineDeclaration | None:
    """Read and validate the engine declaration of the machine root *root*.

    Args:
        root: The machine root (the facility tree of a single-tree deployment).

    Returns:
        The declaration; ``None`` when the tree declares no engine package.

    Raises:
        FacilityBuildError: The file is malformed or an entry is not a package
            OSPREY can install; the first defect, naming the entry.
    """
    file = root / DECLARATION_FILE
    if not file.is_file():
        return None
    try:
        document = yaml.safe_load(file.read_text())
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise _refuse(
            _ROOT_ENTRY,
            f"the file does not parse: {exc}",
            "write it as YAML: a `packages:` list of entries",
        ) from None
    entries = _entries_or_refuse(document)
    packages = tuple(
        _package(root, f"{_ROOT_ENTRY}[{index}]", entry) for index, entry in enumerate(entries)
    )
    return EngineDeclaration(root=root, source=DECLARATION_FILE, packages=packages)


def enumerate_engine_inputs(root: Path) -> tuple[tuple[str, Path], ...]:
    """The declaration file and every path and wheel it names, without validating.

    A file that does not parse, or an entry that is malformed, names nothing
    beyond the file itself; this never raises on the file's content. An entry
    path that is absolute or climbs out of the tree is not a tree input and is
    left out; existence is not checked.

    Args:
        root: The machine root.

    Returns:
        ``(tree-relative POSIX path, absolute path)`` pairs, the declaration
        file first, then each declared path or wheel once, in file order;
        empty when the tree declares nothing.
    """
    file = root / DECLARATION_FILE
    if not file.is_file():
        return ()
    try:
        document = yaml.safe_load(file.read_text())
    except (yaml.YAMLError, UnicodeDecodeError, OSError):
        document = None
    specs: list[str] = []
    entries = document.get(_ROOT_ENTRY) if isinstance(document, Mapping) else None
    for entry in entries if isinstance(entries, list) else ():
        if isinstance(entry, Mapping):
            specs.extend(entry[form] for form in _TREE_FORMS if isinstance(entry.get(form), str))
    return ((DECLARATION_FILE, file), *_pairs(root, specs))


def with_engine_paths(roots: FacilityRoots) -> FacilityRoots:
    """*roots* carrying the paths and wheels its machine root declares.

    The one place :attr:`FacilityRoots.engine_paths` is filled, from
    :func:`enumerate_engine_inputs`, so every walk of the machine root skips
    the same declared files.
    """
    declared = tuple(
        PurePosixPath(rel)
        for rel, _ in enumerate_engine_inputs(roots.machine)
        if rel != DECLARATION_FILE
    )
    if declared == roots.engine_paths:
        return roots
    return dataclasses.replace(roots, engine_paths=declared)


# --- validation ------------------------------------------------------------------------


def _entries_or_refuse(document: Any) -> list[Any]:
    if not isinstance(document, Mapping):
        raise _refuse(
            _ROOT_ENTRY,
            "the file is not a mapping with a `packages:` list",
            "write `packages:` followed by one entry per engine package",
        )
    extra = sorted(str(key) for key in document if key != _ROOT_ENTRY)
    if extra:
        raise _refuse(
            _ROOT_ENTRY,
            f"the file has unknown top-level key(s) {extra}",
            "keep only the `packages:` list",
        )
    entries = document.get(_ROOT_ENTRY)
    if not isinstance(entries, list) or not entries:
        raise _refuse(
            _ROOT_ENTRY,
            "`packages:` is not a non-empty list",
            "list at least one entry under `packages:`, or delete the file to declare none",
        )
    return entries


def _package(root: Path, entry_id: str, entry: Any) -> DeclaredPackage:
    one_of = "exactly one of `path:` (a source directory), `wheel:` (a .whl) or `requirement:`"
    if not isinstance(entry, Mapping):
        raise _refuse(
            entry_id, "the entry is not a mapping", f"write the entry as a mapping with {one_of}"
        )
    unknown = sorted(str(key) for key in entry if key not in (*_FORMS, "system"))
    if unknown:
        raise _refuse(
            entry_id,
            f"the entry has unknown key(s) {unknown}",
            f"keep {one_of}, and an optional `system:`",
        )
    forms = [form for form in _FORMS if form in entry]
    if len(forms) != 1:
        stated = (
            f"the entry states {forms}"
            if forms
            else "the entry states none of path, wheel, requirement"
        )
        raise _refuse(entry_id, stated, f"give the entry {one_of}")
    form = forms[0]
    spec = entry[form]
    if not isinstance(spec, str) or not spec.strip():
        raise _refuse(entry_id, f"`{form}:` is not a string", f"write `{form}:` as one string")
    build, run = _system(entry_id, entry.get("system"))
    if form == "requirement":
        spec = _pin(entry_id, spec.strip())
    else:
        spec = _tree_file(root, entry_id, form, spec)
    return DeclaredPackage(form, spec, system_build=build, system_run=run)  # type: ignore[arg-type]


def _system(entry_id: str, system: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if system is None:
        return (), ()
    if not isinstance(system, Mapping):
        raise _refuse(
            entry_id,
            "`system:` is not a mapping",
            "write `system:` as a mapping with optional `build:` and `run:` lists",
        )
    unknown = sorted(str(key) for key in system if key not in _SYSTEM_KEYS)
    if unknown:
        raise _refuse(
            entry_id,
            f"`system:` has unknown key(s) {unknown}",
            "keep only `build:` and `run:` under `system:`",
        )
    lists: list[tuple[str, ...]] = []
    for key in _SYSTEM_KEYS:
        names = system.get(key, [])
        if not isinstance(names, list):
            raise _refuse(
                entry_id,
                f"`system.{key}` is not a list",
                f"write `system.{key}` as a list of Debian package names",
            )
        for name in names:
            if not isinstance(name, str) or not _DEBIAN_NAME.fullmatch(name):
                raise _refuse(
                    entry_id,
                    f"`system.{key}` holds {name!r}, not a Debian package name",
                    f"list Debian package names in `system.{key}` (lowercase, e.g. gfortran)",
                )
        lists.append(tuple(names))
    return lists[0], lists[1]


def _pin(entry_id: str, spec: str) -> str:
    remedy = "pin one distribution exactly, e.g. `requirement: name==1.2.3`"
    try:
        requirement = Requirement(spec)
    except InvalidRequirement:
        if "://" in spec or spec.split("+", 1)[0] in {"git", "hg", "svn", "bzr"}:
            raise _url_refusal(entry_id, spec) from None
        raise _refuse(entry_id, f"requirement {spec!r} does not parse", remedy) from None
    if requirement.url is not None:
        raise _url_refusal(entry_id, spec)
    specifiers = list(requirement.specifier)
    if len(specifiers) != 1 or specifiers[0].operator != "==" or "*" in specifiers[0].version:
        raise _refuse(entry_id, f"requirement {spec!r} is not one exact `==` pin", remedy)
    return spec


def _url_refusal(entry_id: str, spec: str) -> FacilityBuildError:
    return _refuse(
        entry_id,
        f"requirement {spec!r} is a URL or VCS reference",
        "put the source in the tree as `path:`, the built wheel as `wheel:`, "
        "or pin an index release with `requirement: name==1.2.3`",
    )


def _tree_file(root: Path, entry_id: str, form: str, spec: str) -> str:
    what = "source directory" if form == "path" else "wheel"
    inside = f"move the {what} inside the facility tree and name it relative to the tree"
    pure = PurePosixPath(spec)
    if pure.is_absolute() or ".." in pure.parts:
        raise _refuse(entry_id, f"{form} {spec!r} lies outside the facility tree", inside)
    rel = pure.as_posix()
    where = root / rel
    try:
        where.resolve().relative_to(root.resolve())
    except ValueError:
        raise _refuse(
            entry_id, f"{form} {rel!r} resolves outside the facility tree", inside
        ) from None
    if not where.exists():
        raise _refuse(
            entry_id,
            f"{form} {rel!r} does not exist",
            f"add the {what} at {rel}, or correct the path",
        )
    if form == "path":
        if not where.is_dir():
            raise _refuse(
                entry_id,
                f"path {rel!r} is not a directory",
                "name a source directory with `path:`, or a built wheel with `wheel:`",
            )
        if not any((where / name).is_file() for name in _PROJECT_FILES):
            raise _refuse(
                entry_id,
                f"path {rel!r} is not a Python package (no pyproject.toml or setup.py)",
                "name the directory that holds the package's pyproject.toml or setup.py",
            )
    else:
        if not where.is_file():
            raise _refuse(
                entry_id, f"wheel {rel!r} is not a file", "name a built .whl file with `wheel:`"
            )
        if where.suffix != ".whl":
            raise _refuse(
                entry_id,
                f"wheel {rel!r} is not a .whl",
                "build a wheel (.whl) and name it, or name the source directory with `path:`",
            )
    return rel


def _refuse(entry_id: str, detail: str, remedy: str) -> FacilityBuildError:
    shown = source_tree.display_path(DECLARATION_FILE)
    return FacilityBuildError(
        _KIND,
        entry_id,
        [shown],
        remedy,
        record_kind=_RECORD_KIND,
        detail=f"{shown}: {detail}",
    )


# --- inputs and digest -----------------------------------------------------------------


def _pairs(root: Path, specs: list[str]) -> tuple[tuple[str, Path], ...]:
    seen: dict[str, Path] = {}
    for spec in specs:
        pure = PurePosixPath(spec)
        if not spec or pure.is_absolute() or ".." in pure.parts:
            continue
        rel = pure.as_posix()
        if rel != "." and rel not in seen:
            seen[rel] = root / rel
    return tuple(seen.items())


def package_files(where: Path) -> Iterator[tuple[str, Path]]:
    """Every file of a source package, sorted, VCS metadata and bytecode left out."""
    found: list[tuple[str, Path]] = []
    for directory, dirnames, filenames in os.walk(where):
        here = Path(directory)
        dirnames[:] = [
            name for name in dirnames if name != _BYTECODE_DIR and not is_vcs_metadata(Path(name))
        ]
        for name in filenames:
            rel = (here / name).relative_to(where)
            if not is_vcs_metadata(rel):
                found.append((rel.as_posix(), here / name))
    yield from sorted(found)


def _fold(sha: Any, label: str, payload: bytes) -> None:
    """Fold one labelled payload, length-prefixed so no two foldings collide."""
    for part in (label.encode(), payload):
        sha.update(len(part).to_bytes(8, "big"))
        sha.update(part)
