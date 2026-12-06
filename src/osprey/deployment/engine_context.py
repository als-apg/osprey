"""The engine packages a declaration stages into the VA image's build context.

A facility tree that declares engine packages (``simulation/engines.yaml``,
:mod:`osprey_facility.engine_packages`) gets one directory in the virtual
accelerator's build context, ``engine-packages/``, which the image's engine
stages build and install from::

    engine-packages/
      declaration.json      the normalised declaration, with each path
                            package's distribution name, version and copy
      src/<n>-<basename>/   each path package's source (VCS metadata and
                            bytecode left out); <n> is its entry index
      wheels/<file>.whl     each declared wheel
      exclude-newer         the upload-time cutoff for what the declaration
                            newly pulls in (RFC 3339, UTC)
      digest                the declaration digest, verbatim

Every byte is a function of the committed declaration, so two hosts staging
the same commit stage the same bytes and the image builder's cache holds:

- the cutoff is the commit time of the declaration file minus
  :data:`CUTOFF_AGE`, read with ``git log``;
- a path package's version is its static version, or, when it takes its
  version from version control, ``git describe`` against the tags, normalised
  to ``<tag>`` or ``<tag>.post<distance>`` with no node or date.

When git cannot answer — no git, a tree outside git, a shallow clone that does
not see the commit, a declaration changed since its last commit — the cutoff is
one stamped per declaration in :func:`cutoff_stamp_dir`, outside any build
tree, so a later staging of the same declaration on that host reuses it. A
version git cannot read falls back to the package's declared fallback version,
or the staging is refused naming the package.

The builder's constraints (the distributions the image already carries) are
not staged here; the image build derives them itself.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tomllib
from collections.abc import Mapping
from configparser import ConfigParser
from configparser import Error as ConfigParserError
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

__all__ = [
    "CUTOFF_AGE",
    "ENGINE_PACKAGES_DIR",
    "StagedEnginePackages",
    "cutoff_stamp_dir",
    "stage_engine_packages",
]

logger = logging.getLogger(__name__)

#: The directory of the build context the engine packages are staged into.
ENGINE_PACKAGES_DIR = "engine-packages"

#: How long before the declaration's commit the newest pulled-in upload may be.
CUTOFF_AGE = timedelta(days=7)

_DECLARATION_JSON = "declaration.json"
_DIGEST_FILE = "digest"
_EXCLUDE_NEWER_FILE = "exclude-newer"
_SRC_DIR = "src"
_WHEELS_DIR = "wheels"

#: The cutoff's text form: what ``uv --exclude-newer`` reads.
_CUTOFF_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

#: A cutoff stamp's mode: the host's own cache file, readable by the host.
_STAMP_FILE_MODE = 0o644

_GIT_TIMEOUT_SECONDS = 30

#: ``git describe`` output: tag, distance, abbreviated node.
_DESCRIBED = re.compile(r"(?P<tag>.+)-(?P<distance>\d+)-g[0-9a-f]+")

CutoffSource = Literal["commit", "stamp"]


@dataclass(frozen=True)
class StagedEnginePackages:
    """What :func:`stage_engine_packages` staged.

    :ivar path: The staged ``engine-packages/`` directory.
    :ivar digest: The declaration digest, as staged in its ``digest`` file.
    :ivar cutoff: The upload-time cutoff, as staged in ``exclude-newer``.
    :ivar cutoff_source: ``commit`` when read from the declaration's commit,
        ``stamp`` when taken from (or written to) the host's stamp.
    """

    path: Path
    digest: str
    cutoff: str
    cutoff_source: CutoffSource


def cutoff_stamp_dir() -> Path:
    """Where this host keeps the cutoffs it stamped, one file per declaration.

    Outside every build tree, so the swap that replaces ``build/`` keeps them:
    ``$XDG_CACHE_HOME/osprey/engine-cutoffs`` (``~/.cache`` when unset).
    """
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "osprey" / "engine-cutoffs"


def stage_engine_packages(context, declaration, *, stamps=None):
    """Stage *declaration*'s engine packages into the build context *context*.

    Any ``engine-packages/`` an earlier staging left in *context* is removed
    first, so the directory holds exactly this declaration.

    :param context: The VA image's build context.
    :type context: str or pathlib.Path
    :param declaration: The deployment's engine declaration
        (:class:`osprey_facility.engine_packages.EngineDeclaration`); ``None``
        stages nothing.
    :param stamps: Where a stamped cutoff is kept; :func:`cutoff_stamp_dir`
        when ``None``.
    :type stamps: pathlib.Path or None
    :return: What was staged; ``None`` when nothing is declared.
    :rtype: StagedEnginePackages or None
    :raises FacilityBuildError: A path package takes its version from version
        control, git cannot read it, and it states no fallback version.
    """
    root = Path(context) / ENGINE_PACKAGES_DIR
    if root.exists():
        shutil.rmtree(root)
    if declaration is None:
        return None

    entries = [
        _entry(declaration, index, package) for index, package in enumerate(declaration.packages)
    ]
    cutoff, source = _cutoff(declaration, Path(stamps) if stamps is not None else None)
    digest = declaration.digest(cutoff=cutoff)

    root.mkdir(parents=True)
    for package, entry in zip(declaration.packages, entries, strict=True):
        where = declaration.root / package.spec
        if package.form == "path":
            _copy_package(where, root / entry["src"])
        elif package.form == "wheel":
            target = root / entry["file"]
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(where, target)
    document = {"source": declaration.source, "packages": entries}
    (root / _DECLARATION_JSON).write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    (root / _EXCLUDE_NEWER_FILE).write_text(cutoff)
    (root / _DIGEST_FILE).write_text(digest)
    return StagedEnginePackages(path=root, digest=digest, cutoff=cutoff, cutoff_source=source)


# --- declaration.json ----------------------------------------------------------------------


def _entry(declaration, index: int, package) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "form": package.form,
        "spec": package.spec,
        "system": {"build": list(package.system_build), "run": list(package.system_run)},
    }
    basename = PurePosixPath(package.spec).name
    if package.form == "path":
        name, version = _path_version(declaration, index, package)
        entry.update(name=name, version=version, src=f"{_SRC_DIR}/{index}-{basename}")
    elif package.form == "wheel":
        file = f"{_WHEELS_DIR}/{basename}"
        others = [
            other.spec
            for other in declaration.packages[:index]
            if other.form == "wheel" and PurePosixPath(other.spec).name == basename
        ]
        if others:
            raise _refuse(
                index,
                f"wheel {package.spec!r} has the file name of wheel {others[0]!r}",
                "declare each wheel file once",
            )
        entry["file"] = file
    return entry


def _path_version(declaration, index: int, package) -> tuple[str | None, str]:
    """The distribution name and version a path package's build must produce."""
    where = declaration.root / package.spec
    metadata = _static_metadata(where)
    name = metadata.get("name")
    shown = f"path package {package.spec!r}" + (f" ({name})" if name else "")
    version = metadata.get("version")
    if version is not None:
        return name, version
    described = _described_version(where)
    if described is not None:
        return name, described
    fallback = metadata.get("fallback_version")
    if fallback is not None:
        logger.warning(
            "%s: git cannot read its version here; staging its fallback version %s",
            shown,
            fallback,
        )
        return name, fallback
    raise _refuse(
        index,
        f"{shown} takes its version from version control, and git cannot read it "
        "here (no git, a tree outside git, or a clone without its tags)",
        "build from a full git checkout that holds the package's tags "
        "(`git fetch --tags --unshallow`), or give the package a static version "
        "or a setuptools-scm `fallback_version`",
    )


def _static_metadata(where: Path) -> dict[str, str | None]:
    """The package's normalised name, static version and fallback version, as stated."""
    found: dict[str, str | None] = {"name": None, "version": None, "fallback_version": None}
    try:
        pyproject = tomllib.loads((where / "pyproject.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError):
        pyproject = {}
    raw_project = pyproject.get("project")
    project = raw_project if isinstance(raw_project, Mapping) else {}
    if isinstance(project.get("name"), str):
        found["name"] = canonicalize_name(project["name"])
    raw_dynamic = project.get("dynamic")
    dynamic = raw_dynamic if isinstance(raw_dynamic, list) else []
    if isinstance(project.get("version"), str) and "version" not in dynamic:
        found["version"] = _normalised(project["version"])
    raw_tool = pyproject.get("tool")
    tool = raw_tool if isinstance(raw_tool, Mapping) else {}
    for fallback in (
        _get(tool, "setuptools_scm", "fallback_version"),
        _get(tool, "hatch", "version", "raw-options", "fallback_version"),
    ):
        if isinstance(fallback, str) and found["fallback_version"] is None:
            found["fallback_version"] = _normalised(fallback)
    if found["name"] is None or (found["version"] is None and not project):
        _setup_cfg_metadata(where, found)
    return found


def _setup_cfg_metadata(where: Path, found: dict[str, str | None]) -> None:
    parser = ConfigParser(interpolation=None)
    try:
        parser.read(where / "setup.cfg")
    except (ConfigParserError, UnicodeDecodeError):
        return
    if not parser.has_section("metadata"):
        return
    name = parser.get("metadata", "name", fallback=None)
    version = parser.get("metadata", "version", fallback=None)
    if found["name"] is None and name:
        found["name"] = canonicalize_name(name.strip())
    if found["version"] is None and version and not version.strip().startswith(("attr:", "file:")):
        found["version"] = _normalised(version.strip())


def _get(mapping: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(mapping, Mapping):
            return None
        mapping = mapping.get(key)
    return mapping


def _normalised(version: str) -> str | None:
    try:
        return str(Version(version))
    except InvalidVersion:
        return None


def _described_version(where: Path) -> str | None:
    """The version ``git describe`` gives *where*: ``<tag>`` or ``<tag>.post<n>``."""
    described = _git(
        where,
        "describe",
        "--tags",
        "--long",
        "--abbrev=40",
        "--match",
        "v[0-9]*",
        "--match",
        "[0-9]*",
    )
    if described is None:
        return None
    match = _DESCRIBED.fullmatch(described.strip())
    if match is None:
        return None
    tag = match["tag"].removeprefix("v")
    distance = int(match["distance"])
    try:
        base = Version(tag)
    except InvalidVersion:
        return None
    if base.local is not None:
        return None
    return str(base) if distance == 0 else str(Version(f"{base}.post{distance}"))


# --- the cutoff ----------------------------------------------------------------------------


def _cutoff(declaration, stamps: Path | None) -> tuple[str, CutoffSource]:
    from osprey_connectors.safety_file import atomic_replace

    committed, why = _committed_at(declaration.root, declaration.source)
    if committed is not None:
        return (committed - CUTOFF_AGE).strftime(_CUTOFF_FORMAT), "commit"
    folder = stamps if stamps is not None else cutoff_stamp_dir()
    stamp = folder / declaration.digest()
    try:
        stamped = stamp.read_text().strip()
        datetime.strptime(stamped, _CUTOFF_FORMAT)
    except (OSError, ValueError):
        stamped = (datetime.now(UTC) - CUTOFF_AGE).strftime(_CUTOFF_FORMAT)
        folder.mkdir(parents=True, exist_ok=True)
        atomic_replace(stamp, stamped.encode("utf-8"), mode=_STAMP_FILE_MODE)
    logger.warning(
        "%s: %s, so its dependency cutoff is the one stamped on this host (%s) in %s; "
        "another host stages a different one and rebuilds the engines",
        declaration.source,
        why,
        stamped,
        stamp,
    )
    return stamped, "stamp"


def _committed_at(root: Path, source: str) -> tuple[datetime | None, str]:
    """The commit time of *source* under *root*, or why git cannot give it."""
    if _git(root, "rev-parse", "--show-toplevel") is None:
        return None, "the tree is not a git checkout git can read here"
    changed = _git(root, "status", "--porcelain", "--", source)
    if changed is None or changed.strip():
        return None, "the file differs from its last commit"
    logged = _git(root, "log", "-1", "--format=%H %ct", "--", source)
    if not logged or not logged.strip():
        return None, "the file has no commit in this checkout"
    commit, seconds = logged.split()
    if _git(root, "rev-parse", "--is-shallow-repository") == "true\n":
        parents = _git(root, "rev-list", "--parents", "-n", "1", commit)
        if parents is None or len(parents.split()) < 2:
            return None, "the clone is shallow and does not reach the file's commit"
    return datetime.fromtimestamp(int(seconds), UTC), ""


def _git(cwd: Path, *args: str) -> str | None:
    """``git -C cwd <args>``'s output, or ``None`` when git is absent or fails."""
    from osprey.version import _GIT_REPOSITORY_ENV

    try:
        done = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            env={k: v for k, v in os.environ.items() if k not in _GIT_REPOSITORY_ENV},
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


# --- copies --------------------------------------------------------------------------------


def _copy_package(where: Path, target: Path) -> None:
    """Copy a source package's files, exactly those the declaration digest folds."""
    from osprey_facility.engine_packages import package_files

    for rel, file in package_files(where):
        destination = target / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, destination)
        shutil.copymode(file, destination)


def _refuse(index: int, detail: str, remedy: str):
    from osprey_facility import source_tree
    from osprey_facility.engine_packages import DECLARATION_FILE
    from osprey_facility.errors import FacilityBuildError

    shown = source_tree.display_path(DECLARATION_FILE)
    return FacilityBuildError(
        "source-invalid",
        f"packages[{index}]",
        [shown],
        remedy,
        record_kind="engine-package",
        detail=f"{shown}: {detail}",
    )
