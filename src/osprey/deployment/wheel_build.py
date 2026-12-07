"""Wheel artifacts staged into image build contexts: the dev wheel and deployment packages.

A ``--dev`` deploy installs a locally-built osprey wheel into container build
contexts instead of the released PyPI pin. This module owns that wheel's whole
lifecycle: building it at most once per process
(:func:`_build_dev_wheel_cached`), caching the build across the many contexts a
single deploy stages (:data:`_wheel_build_cache`), copying it into a context
alongside its base-requirements manifest, the checkout's ``uv.lock`` exported
as constraints, and — for an image that installs an extra — that extra's
requirements (:func:`_copy_local_framework_for_override`,
:func:`_write_local_requirements_manifest`,
:func:`_write_extra_requirements_manifest`), and enumerating what staging added
so callers can clean up exactly that (:func:`_staged_dev_artifact_paths`).

The per-context *decision* to stage — gated on ``--dev`` and the presence of a
``Dockerfile`` — stays in :mod:`osprey.deployment.compose_generator`
(``_stage_dev_wheel_for_context``), where it is wired into the compose render
flow; that module re-exports the copy and cache-reset helpers below so existing
import and monkeypatch call sites keep resolving against it.

It also builds a deployment's own packages (:func:`build_deployment_packages`)
into the directory every image context carries, with their manifest.
"""

import atexit
import contextlib
import os
import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from osprey.cli.phase_reporter import report_step
from osprey.deployment.errors import DevModeUnavailableError
from osprey.deployment.image_facts import IMAGE_PYTHON, VA_IMAGE_PYTHON, fit_platform, wheel_arch
from osprey.deployment.lock_constraints import (
    LOCK_CONSTRAINTS_FILENAME,
    LockExportError,
    export_lock_constraints,
    find_uv,
    reset_export_cache,
)
from osprey.deployment.members import WORKSPACE_MEMBERS
from osprey_connectors.logger import get_logger

if TYPE_CHECKING:
    from osprey.apps.origin import AppOrigin
    from osprey_facility.engine_packages import EngineDeclaration

logger = get_logger("deployment.compose")


def preflight_dev_mode():
    """Verify ``--dev`` can be honored, or raise before any deploy work begins.

    Every precondition here is knowable in microseconds — an import-path check,
    a ``stat``, and a module-spec lookup — so the check runs at the top of a
    deploy rather than surfacing seven services in, after a subprocess launch.

    This exists because the failure it guards is invisible by construction: a
    ``--dev`` deploy that cannot stage a wheel still brings containers up
    *successfully*, running the pinned PyPI release. Nothing downstream looks
    wrong; the deployment simply is not testing the code the user meant to test.

    :raises DevModeUnavailableError: If osprey is not installed editable, its
        source root has no ``pyproject.toml``, or the ``build`` package is
        missing.
    """
    import importlib.util

    try:
        import osprey
    except ImportError as e:  # pragma: no cover — osprey is importing this module
        raise DevModeUnavailableError(
            "the osprey package could not be imported",
            "Reinstall osprey: uv pip install -e <path-to-osprey-checkout>",
        ) from e

    module_path = Path(osprey.__file__).parent
    path_str = str(module_path)
    if "site-packages" in path_str or "dist-packages" in path_str:
        raise DevModeUnavailableError(
            f"osprey is installed from PyPI, not as an editable checkout ({path_str})",
            "--dev builds a wheel from a local osprey source tree, which a "
            "released install does not have.\n"
            "Reinstall editable: uv pip install -e <path-to-osprey-checkout>",
        )

    source_root = module_path.parent.parent
    if not (source_root / "pyproject.toml").exists():
        raise DevModeUnavailableError(
            f"no pyproject.toml found at the osprey source root ({source_root})",
            "--dev needs a complete source checkout to build a wheel from.\n"
            "Reinstall editable from a full checkout: uv pip install -e <path-to-osprey-checkout>",
        )

    if importlib.util.find_spec("build") is None:
        raise DevModeUnavailableError(
            "the 'build' package is not installed in the environment running osprey",
            "--dev builds a wheel from your local osprey checkout so the "
            "containers run your code instead of the pinned PyPI release.\n"
            "Install it with:  uv sync --extra dev\n"
            "        or with:  uv pip install build",
        )

    # The images a --dev build makes install third-party packages at the
    # versions the checkout's uv.lock holds (see osprey.deployment
    # .lock_constraints). Whether the lock is current is a subprocess away and
    # is checked at staging; that there is one, and a uv to read it, is not.
    if not (source_root / "uv.lock").exists():
        raise DevModeUnavailableError(
            f"no uv.lock found at the osprey source root ({source_root})",
            "--dev installs third-party packages at the versions the checkout's "
            "uv.lock holds.\nCreate the lock with:  uv lock",
        )
    if find_uv() is None:
        raise DevModeUnavailableError(
            "uv is not installed, and --dev exports the checkout's uv.lock with it",
            "Install uv (https://docs.astral.sh/uv/), or set UV to its path.",
        )


# Staged next to every dev wheel (see ``_copy_local_framework_for_override``
# below): the wheel's own base dependency list, which the Dockerfiles' deps
# layer installs with the build toolchain still present. Without it the deps
# layer primes only the RELEASED PyPI pin's dependencies, and any base dep the
# local wheel adds that the release lacks (e.g. a native sdist like
# accelerator-toolbox) would have to compile in the later toolchain-less
# wheel-install layer — and fail.
LOCAL_REQUIREMENTS_FILENAME = "osprey-local-requirements.txt"

# Staged beside the wheels only for an image that installs one of the
# framework's extras (``_copy_local_framework_for_override``'s ``extras``): that
# extra's third-party requirements, which the image's extras layer installs
# under the lock constraints. The base manifest above leaves them out on
# purpose — it is the same file in every context, so the deps layer stays one
# layer every service image shares — and on the lock-driven path no layer may
# fetch the framework from the index to learn them.
EXTRA_REQUIREMENTS_FILENAME = "osprey-extra-requirements.txt"


def _wheel_base_requirements(wheel_path: str | Path) -> list[str]:
    """Extract the wheel's base (non-extra) ``Requires-Dist`` entries, sorted.

    Parses ``*.dist-info/METADATA`` inside the wheel and returns every
    ``Requires-Dist`` requirement string EXCEPT those gated behind an extra
    (environment marker referencing ``extra``). Non-extra markers such as
    ``python_version`` are kept verbatim so pip evaluates them in-container.

    The result is fully deterministic for identical wheels — sorted, with
    whitespace normalized — because the manifest built from it is COPY'd into
    a BuildKit-content-hashed layer: byte-identical input keeps the deps-layer
    cache warm across deploys.

    :param wheel_path: Path to the built wheel file
    :type wheel_path: str or pathlib.Path
    :return: Sorted requirement strings (extras excluded)
    :rtype: list[str]
    :raises ValueError: If the wheel contains no ``*.dist-info/METADATA``
    """
    import zipfile
    from email.parser import Parser

    from packaging.requirements import Requirement

    with zipfile.ZipFile(wheel_path) as whl:
        metadata_names = sorted(
            name for name in whl.namelist() if name.endswith(".dist-info/METADATA")
        )
        if not metadata_names:
            raise ValueError(f"no *.dist-info/METADATA found in wheel {wheel_path}")
        metadata = Parser().parsestr(whl.read(metadata_names[0]).decode("utf-8"))

    requirements = []
    for entry in metadata.get_all("Requires-Dist") or []:
        req = Requirement(entry)
        if req.marker is not None and "extra" in str(req.marker):
            continue  # extra-gated dep: stays out of the base install set
        # Collapse header-folding whitespace so the written line is stable
        # and single-line; the requirement text itself stays verbatim.
        requirements.append(" ".join(entry.split()))
    return sorted(requirements)


def _strip_extra_clause(marker: str, extra: str) -> str | None:
    """*marker* with its ``extra == "<extra>"`` term removed, or ``None`` if it was the whole marker.

    The two shapes a wheel's metadata spells an extra-gated requirement in
    (``extra == "x"`` alone, or ``(<marker>) and extra == "x"``, which is how
    hatchling writes one) are the only ones taken apart. Any other shape is
    refused rather than guessed at: a wrongly unwrapped marker would install a
    requirement on a platform its extra excludes, or drop one it needs.

    :raises ValueError: If the marker names *extra* in any other shape
    """
    import re

    clause = f'extra == "{extra}"'
    if marker == clause:
        return None
    match = re.fullmatch(r"\((?P<rest>.+)\) and " + re.escape(clause), marker)
    if match and "extra" not in match.group("rest"):
        return match.group("rest")
    raise ValueError(f"cannot separate extra {extra!r} from the marker {marker!r}")


def _wheel_extra_requirements(wheel_path: str | Path, extras: tuple[str, ...]) -> list[str]:
    """The third-party requirements *extras* add to the wheel's base set, sorted.

    Each ``Requires-Dist`` gated on one of *extras* is returned with that gate
    removed and any other marker kept (pip and uv evaluate it in-container);
    requirements on workspace distributions are dropped, as they are from the
    base manifest. Deterministic for identical wheels, for the same reason
    :func:`_wheel_base_requirements` is.

    :raises ValueError: If the wheel has no metadata, declares none of
        *extras*, or spells a gate this cannot take apart
    """
    import zipfile
    from email.parser import Parser

    from packaging.markers import Marker
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    with zipfile.ZipFile(wheel_path) as whl:
        metadata_names = sorted(
            name for name in whl.namelist() if name.endswith(".dist-info/METADATA")
        )
        if not metadata_names:
            raise ValueError(f"no *.dist-info/METADATA found in wheel {wheel_path}")
        metadata = Parser().parsestr(whl.read(metadata_names[0]).decode("utf-8"))

    declared = {canonicalize_name(e) for e in metadata.get_all("Provides-Extra") or []}
    requirements: set[str] = set()
    for extra in extras:
        if canonicalize_name(extra) not in declared:
            raise ValueError(f"wheel {Path(wheel_path).name} declares no extra {extra!r}")
        for entry in metadata.get_all("Requires-Dist") or []:
            req = Requirement(entry)
            if req.marker is None or f'extra == "{extra}"' not in str(req.marker):
                continue
            rest = _strip_extra_clause(str(req.marker), extra)
            req.marker = Marker(rest) if rest is not None else None
            line = str(req)
            if not _is_workspace_requirement(line):
                requirements.add(line)
    return sorted(requirements)


def _is_workspace_requirement(line: str) -> bool:
    """Whether requirement *line* names a workspace-local distribution.

    Such requirements are excluded from the manifest: the distribution is
    staged as a wheel in the same build context and installed by the
    Dockerfiles' wheel layer, so a PyPI requirement for it would fail until
    (and unless) a satisfying release exists there. Names compare in their
    PEP 503 canonical form, as the resolver compares them.
    """
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    members = {canonicalize_name(member) for member in WORKSPACE_MEMBERS}
    return canonicalize_name(Requirement(line).name) in members


def _describe_glob(member_root: Path) -> str | None:
    """The ``git describe --match`` glob *member_root*'s version is read from, if it names one."""
    import shlex
    import tomllib

    try:
        with (member_root / "pyproject.toml").open("rb") as handle:
            options = tomllib.load(handle)["tool"]["hatch"]["version"]["raw-options"]
        # setuptools-scm's `scm.git.describe_command` table (the members on
        # their own tag stream), else the flat `git_describe_command` key.
        command = options.get("scm", {}).get("git", {}).get("describe_command")
        if command is None:
            command = options["git_describe_command"]
        argv = shlex.split(command) if isinstance(command, str) else list(command)
        return argv[argv.index("--match") + 1]
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None


#: Bounds each git question the tag hint asks, in seconds.
_GIT_HINT_TIMEOUT_S = 10


def _tag_fetch_hint(member_root: Path, glob: str | None) -> str:
    """The command that fetches what *member_root*'s version needs, as one line, or ``""``.

    A shallow clone (``git clone --depth 1``) reaches no tag even after
    ``git fetch --tags``, so it is named apart from a full clone that only
    lacks tags. Asked only on the refusal path; a git that times out is named,
    and one that cannot run adds nothing.
    """

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(member_root), *args],
            capture_output=True,
            text=True,
            timeout=_GIT_HINT_TIMEOUT_S,
        )

    try:
        shallow = git("rev-parse", "--is-shallow-repository")
        if shallow.returncode != 0:
            return ""
        if shallow.stdout.strip() == "true":
            return f"This checkout is shallow:  git -C {member_root} fetch --unshallow --tags\n"
        if git("describe", "--tags", *(["--match", glob] if glob else [])).returncode != 0:
            return f"This checkout reaches no tag:  git -C {member_root} fetch --tags\n"
    except subprocess.TimeoutExpired:
        return (
            "Could not check this checkout's tags:  "
            f"git did not answer within {_GIT_HINT_TIMEOUT_S} s\n"
        )
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _require_members_satisfy_framework(
    framework_wheel: Path, member_wheels: dict[str, tuple[Path, Path]]
) -> None:
    """Refuse a member wheel whose version the framework wheel's own requirement refuses.

    Each member versions from the git tags its describe glob matches (a member
    on its own stream, such as ``osprey-connectors``, from its own
    ``<member>-v*`` tags), so a checkout missing them — a clone that never
    fetched tags, a fork or mirror that synced only the framework's ``v*``
    tags — builds the member as ``0.0.postN``. The remedy names the refused
    member's glob. The wheel layer would
    then pass over the staged wheel for PyPI and fail late, inside the image
    build; this names the cause before anything is staged. A pre-release
    satisfies: a dev wheel descending from a beta tag is one.

    :param framework_wheel: The built framework wheel
    :type framework_wheel: pathlib.Path
    :param member_wheels: Each member's distribution name mapped to its
        checkout root and built wheel
    :type member_wheels: dict[str, tuple[pathlib.Path, pathlib.Path]]
    :raises DevModeUnavailableError: If a member wheel's version falls outside
        the framework's requirement on it
    """
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name, parse_wheel_filename

    built = {canonicalize_name(member): entry for member, entry in member_wheels.items()}
    for line in _wheel_base_requirements(framework_wheel):
        requirement = Requirement(line)
        entry = built.get(canonicalize_name(requirement.name))
        if entry is None:
            continue
        member_root, wheel = entry
        version = parse_wheel_filename(wheel.name)[1]
        if requirement.specifier.contains(version, prereleases=True):
            continue
        glob = _describe_glob(member_root)
        source = f"the newest git tag matching {glob}" if glob else "its git tags"
        tags = f"the {glob} tags" if glob else f"the tags {requirement.name} versions from"
        raise DevModeUnavailableError(
            f"the {requirement.name} wheel built from the checkout is {version}, "
            f"which the framework's requirement '{line}' refuses",
            f"{requirement.name} takes its version from {source} reachable from "
            "the checkout; with none it builds as 0.0.postN.\n"
            "Fetch the tags:  git fetch --tags\n"
            f"{_tag_fetch_hint(member_root, glob)}"
            f"A fork or mirror must sync {tags} as well as the framework's v* tags.",
        )


def _write_local_requirements_manifest(cached_wheels: list[Path], out_dir: str) -> None:
    """Write ``osprey-local-requirements.txt`` next to the staged dev wheels.

    Content contract (shared with the service Dockerfiles, which COPY the file
    and pip-install it in their toolchain-equipped deps layer): one requirement
    per line, sorted, trailing newline — byte-identical for identical wheels.
    The union of every staged wheel's base requirements, minus requirements on
    workspace-local distributions (see :func:`_is_workspace_requirement`), which the
    wheel layer satisfies from the wheels staged beside this manifest.

    :param cached_wheels: The cached local wheels the manifest derives from
    :type cached_wheels: list[pathlib.Path]
    :param out_dir: Build context directory the wheels were staged into
    :type out_dir: str
    """
    manifest_path = os.path.join(out_dir, LOCAL_REQUIREMENTS_FILENAME)
    requirements: set[str] = set()
    for wheel in cached_wheels:
        requirements.update(_wheel_base_requirements(wheel))
    lines = sorted(line for line in requirements if not _is_workspace_requirement(line))
    content = "".join(f"{line}\n" for line in lines)
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)


def _write_extra_requirements_manifest(
    primary_wheel: Path, extras: tuple[str, ...], out_dir: str
) -> None:
    """Write ``osprey-extra-requirements.txt``: *extras*' third-party requirements.

    Same content contract as the base manifest (one requirement per line,
    sorted, trailing newline). See :data:`EXTRA_REQUIREMENTS_FILENAME`.
    """
    lines = _wheel_extra_requirements(primary_wheel, extras)
    with open(
        os.path.join(out_dir, EXTRA_REQUIREMENTS_FILENAME), "w", encoding="utf-8", newline="\n"
    ) as fh:
        fh.write("".join(f"{line}\n" for line in lines))


def _write_lock_constraints(osprey_source_root: Path, out_dir: str) -> None:
    """Write the checkout's ``uv.lock``, exported as constraints, into *out_dir*.

    The export runs once per process (see
    :func:`osprey.deployment.lock_constraints.export_lock_constraints`), so
    every context a deploy stages receives the same bytes — which is what keeps
    the shared deps layer shared.
    """
    content = export_lock_constraints(osprey_source_root)
    with open(
        os.path.join(out_dir, LOCK_CONSTRAINTS_FILENAME), "w", encoding="utf-8", newline="\n"
    ) as fh:
        fh.write(content)


def _staged_dev_artifact_paths(context_dir: str) -> set[Path]:
    """All dev-staging artifacts (wheels, manifests, lock constraints) in a context.

    Callers that stage into a long-lived directory (project-image and render
    builds) snapshot this before/after staging so their ``finally`` cleanup
    removes exactly what staging added — wheels, manifests AND the lock
    constraints — and nothing that was already there. The constraints file
    matters most: its presence alone switches a Dockerfile onto the
    lock-driven install, so one left behind would turn a later release build
    into a lock-pinned one.

    :param context_dir: Build context directory
    :type context_dir: str
    :return: Paths of staged dev artifacts currently present
    :rtype: set[pathlib.Path]
    """
    root = Path(context_dir)
    artifacts = set(root.glob("*.whl"))
    for name in (
        LOCAL_REQUIREMENTS_FILENAME,
        EXTRA_REQUIREMENTS_FILENAME,
        LOCK_CONSTRAINTS_FILENAME,
    ):
        staged = root / name
        if staged.exists():
            artifacts.add(staged)
    return artifacts


# Per-process memo for the dev-wheel build: one deploy stages the SAME wheel
# into many build contexts (every service context, the project image root, each
# render project), and one process may render the compose files more than
# once — so without a memo `python -m build` (an isolated-env build taking tens
# of seconds) runs once per staging call. Key: resolved osprey source root.
# Value: path to the cached built wheel (in a memo-owned temp dir), or None when
# the build failed (failures are memoized too — retrying an identical build in
# the same process would just fail identically, slowly). Callers are sequential,
# so no locking is needed.
_wheel_build_cache: dict = {}
_wheel_cache_dir = None
# Whether _reset_wheel_build_cache is already registered with atexit. Set the
# first time a cache dir is created so a real deploy process cannot leak the
# temp dir (and its wheel copy); one registration covers the whole process
# because the reset hook is idempotent and re-reads the current cache dir.
_wheel_cache_cleanup_registered = False


def _reset_wheel_build_cache():
    """Clear the per-process dev-wheel build memo and its cached wheel dir.

    Explicit reset hook for tests (and any long-lived process that needs a
    fresh build, e.g. after editing framework source mid-process). Also
    registered with ``atexit`` when the cache dir is first created, so normal
    process exit removes the temp dir. Idempotent — safe to call repeatedly
    (including once explicitly and once again at exit).
    """
    global _wheel_cache_dir
    _wheel_build_cache.clear()
    reset_export_cache()
    if _wheel_cache_dir is not None:
        shutil.rmtree(_wheel_cache_dir, ignore_errors=True)
    _wheel_cache_dir = None


def _build_dev_wheel_cached(osprey_source_root):
    """Build the local osprey wheel at most once per process; return its cached path.

    :param osprey_source_root: Root of the editable osprey checkout (contains
        ``pyproject.toml``)
    :type osprey_source_root: Path
    :return: Path to the cached wheel file, or ``None`` if the build failed
    :rtype: pathlib.Path or None
    """
    global _wheel_cache_dir, _wheel_cache_cleanup_registered

    import sys
    import tempfile
    from pathlib import Path

    key = str(Path(osprey_source_root).resolve())
    if key in _wheel_build_cache:
        return _wheel_build_cache[key]

    cached_wheel = None
    # Build the wheel package from local source. Not announced first: the build
    # is memoized to one shot per process, and the step below carries the fact
    # with its outcome attached.
    with tempfile.TemporaryDirectory() as tmpdir:
        # Use sys.executable, NOT bare "python3": in a non-activated venv,
        # PATH "python3" resolves to the system/pyenv interpreter (which
        # lacks the 'build' package), not the venv running osprey. Bare
        # python3 made --dev silently fall back to the PyPI release, booting
        # containers with stale osprey that lacks unreleased modules.
        result = subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--outdir", tmpdir],
            cwd=osprey_source_root,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            # A failed build is the most dangerous of the --dev failure modes:
            # if the local checkout is broken, continuing would deploy the
            # RELEASED code under a flag that says "run my local code", so the
            # very changes being tested are invisible. Raise rather than warn,
            # and do not memoize — the next call should retry a fixed checkout.
            if "No module named build" in result.stderr:
                raise DevModeUnavailableError(
                    "the 'build' package is not installed in the environment running osprey",
                    "Install it with:  uv sync --extra dev\n        or with:  uv pip install build",
                )
            raise DevModeUnavailableError(
                f"building a wheel from the local osprey checkout at {osprey_source_root} failed",
                f"Fix the build error below, then re-run:\n\n{result.stderr.strip()}",
            )
        # Find the built wheel and move it to the memo-owned cache dir
        # (tmpdir is deleted on exit; the cache must outlive it so later
        # staging calls can copy the same build instead of rebuilding).
        wheel_files = list(Path(tmpdir).glob("*.whl"))
        if not wheel_files:
            raise DevModeUnavailableError(
                "the wheel build reported success but produced no .whl file",
                f"Check the build backend configured in {osprey_source_root / 'pyproject.toml'}.",
            )
        if _wheel_cache_dir is None:
            _wheel_cache_dir = tempfile.mkdtemp(prefix="osprey-dev-wheel-cache-")
            if not _wheel_cache_cleanup_registered:
                atexit.register(_reset_wheel_build_cache)
                _wheel_cache_cleanup_registered = True
        cached_wheel = Path(_wheel_cache_dir) / wheel_files[0].name
        shutil.copy2(wheel_files[0], cached_wheel)
        # Named per distribution: this builds the framework wheel and
        # every workspace member wheel in one deploy, and several steps
        # wearing one label read as a stutter.
        distribution = cached_wheel.name.split("-", 1)[0].replace("_", "-")
        report_step(f"built the {distribution} wheel from the local checkout")

    _wheel_build_cache[key] = cached_wheel
    return cached_wheel


def _members_to_stage(primary_wheel: Path, member: str | None) -> tuple[str, ...]:
    """The workspace members whose wheels are staged beside *primary_wheel*.

    Every member for the framework wheel (*member* ``None``). For a member's
    own image (*member* a ``packages/<name>`` path), only the members that
    wheel's base requirements name, so the image is never handed a wheel that
    needs the framework it does not install.
    """
    if member is None:
        return WORKSPACE_MEMBERS
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    required = {
        canonicalize_name(Requirement(line).name)
        for line in _wheel_base_requirements(primary_wheel)
    }
    own = canonicalize_name(Path(member).name)
    return tuple(
        name
        for name in WORKSPACE_MEMBERS
        if canonicalize_name(name) in required and canonicalize_name(name) != own
    )


def _copy_local_framework_for_override(out_dir, member=None, extras=()):
    """Build and copy local osprey wheel to container build directory for development mode.

    ``member`` names a workspace package (e.g. ``packages/osprey-optimizer``)
    whose wheel the context installs in place of the framework's: a service
    image built on that package alone is handed that wheel and the connectors
    wheel it requires, and never the framework's.

    ``extras`` names the primary wheel's extras the context's image installs
    in an extras layer of its own (the gchat bridge's ``gchat``, the virtual
    accelerator's ``virtual-accelerator``); their third-party requirements are
    staged as ``osprey-extra-requirements.txt``.

    Every context also receives ``osprey-lock-constraints.txt``, the
    checkout's ``uv.lock`` exported as constraints (see
    :mod:`osprey.deployment.lock_constraints`): its presence is what puts the
    Dockerfile on the lock-driven install, where every third-party package is
    installed at the lock's version and nothing is fetched as osprey-framework
    from the index.

    This function builds a wheel package from the local osprey source and copies it
    to the container build directory. This approach is cleaner and more reliable than
    copying source files, as it properly handles package structure and avoids namespace
    collisions with other packages.

    The wheel is built using the standard Python build process and can be installed
    in containers to override the PyPI version during development and testing.
    The build itself runs at most once per process (see
    :func:`_build_dev_wheel_cached`); each call copies the cached wheel into its
    own ``out_dir`` and writes ``osprey-local-requirements.txt`` (the wheel's
    own base dependency list — see :func:`_write_local_requirements_manifest`)
    next to it. Success (True) means everything landed; a failure to write any
    of the files beside the wheel removes what was staged and reports failure,
    so the ``OSPREY_DEV`` gating never fires for a half-staged context.

    Note: This function only works when osprey is installed in editable/development mode
    (e.g., `pip install -e .`). If osprey is installed from PyPI or via regular
    `pip install .`, the source files are not available and containers will use
    the installed PyPI version.

    :param out_dir: Container build output directory
    :type out_dir: str
    :return: True if osprey wheel was successfully built and copied, False otherwise
    :rtype: bool
    """
    try:
        # Try to import osprey to get its location
        from pathlib import Path

        import osprey

        # Get the osprey module path
        osprey_module_path = Path(osprey.__file__).parent

        # Check if osprey is installed from source (editable mode) vs from site-packages
        # If installed from site-packages, we can't build a wheel from the source
        osprey_path_str = str(osprey_module_path)
        if "site-packages" in osprey_path_str or "dist-packages" in osprey_path_str:
            raise DevModeUnavailableError(
                f"osprey is installed from PyPI, not as an editable checkout ({osprey_path_str})",
                "--dev builds a wheel from a local osprey source tree, which a "
                "released install does not have.\n"
                "Reinstall editable: uv pip install -e <path-to-osprey-checkout>",
            )

        # Get the osprey source root (go up from src/osprey to root)
        osprey_source_root = osprey_module_path.parent.parent

        # Verify this looks like a valid osprey source directory
        pyproject_path = osprey_source_root / "pyproject.toml"
        if not pyproject_path.exists():
            raise DevModeUnavailableError(
                f"no pyproject.toml found at the osprey source root ({osprey_source_root})",
                "--dev needs a complete source checkout to build a wheel from.\n"
                "Reinstall editable from a full checkout: "
                "uv pip install -e <path-to-osprey-checkout>",
            )

        primary_root = osprey_source_root / member if member else osprey_source_root
        if member and not (primary_root / "pyproject.toml").exists():
            raise DevModeUnavailableError(
                f"the {member} workspace member is missing from the checkout ({primary_root})",
                f"--dev builds the {member} wheel for the service image that installs it.\n"
                f"Restore {member} in the checkout.",
            )
        cached_wheel = _build_dev_wheel_cached(primary_root)

        # The primary wheel requires workspace members, which pip resolves
        # from PyPI only once a satisfying release exists there. Build each
        # from the same checkout and stage it beside the primary wheel: the
        # Dockerfiles' wheel layer installs every staged wheel in one pip call,
        # so the requirements are satisfied locally. The framework stages every
        # member; a member's own image stages only the members its wheel
        # requires (the optimizer: the connectors), never the framework's.
        cached_wheels = [cached_wheel]
        member_wheels: dict[str, tuple[Path, Path]] = {}
        for staged in _members_to_stage(cached_wheel, member):
            member_root = osprey_source_root / "packages" / staged
            if not (member_root / "pyproject.toml").exists():
                raise DevModeUnavailableError(
                    f"the {staged} workspace member is missing from the checkout ({member_root})",
                    "--dev stages every workspace member wheel beside the "
                    "wheel that requires it.\n"
                    f"Restore packages/{staged} in the checkout.",
                )
            member_wheel = _build_dev_wheel_cached(member_root)
            member_wheels[staged] = (member_root, member_wheel)
            cached_wheels.append(member_wheel)
        _require_members_satisfy_framework(cached_wheel, member_wheels)

        # Copy the cached wheels to this call's output directory
        dest_wheels = []
        for wheel in cached_wheels:
            dest = os.path.join(out_dir, wheel.name)
            shutil.copy2(wheel, dest)
            dest_wheels.append(dest)

        # Stage the wheels' own base dependency list next to them so the
        # Dockerfiles' toolchain-equipped deps layer can install the wheels'
        # dependencies, then the lock constraints that pin every one of them
        # to the checkout's uv.lock, then the extras' requirements for an
        # image that installs an extra. A context holding wheels without all
        # of these is half-staged — the OSPREY_DEV success signal must not
        # fire for it, so any failure removes what was staged and fails
        # staging outright (fail-closed, matching the wheel-build path).
        staged_beside = [
            os.path.join(out_dir, name)
            for name in (
                LOCAL_REQUIREMENTS_FILENAME,
                LOCK_CONSTRAINTS_FILENAME,
                EXTRA_REQUIREMENTS_FILENAME,
            )
        ]

        def _unstage() -> None:
            for dest in [*dest_wheels, *staged_beside]:
                with contextlib.suppress(OSError):
                    os.remove(dest)

        try:
            _write_local_requirements_manifest(cached_wheels, out_dir)
        except Exception as manifest_error:
            _unstage()
            raise DevModeUnavailableError(
                f"could not write {LOCAL_REQUIREMENTS_FILENAME} beside the staged "
                f"wheels ({manifest_error})",
                "A context holding a wheel without its requirements manifest is "
                "half-staged and would build against the released pin's "
                "dependencies.\nCheck that the build context directory is writable.",
            ) from manifest_error
        try:
            _write_lock_constraints(osprey_source_root, out_dir)
        except LockExportError as lock_error:
            _unstage()
            raise DevModeUnavailableError(lock_error.reason, lock_error.remedy) from lock_error
        except OSError as lock_error:
            _unstage()
            raise DevModeUnavailableError(
                f"could not write {LOCK_CONSTRAINTS_FILENAME} beside the staged "
                f"wheels ({lock_error})",
                "Check that the build context directory is writable.",
            ) from lock_error
        if extras:
            try:
                _write_extra_requirements_manifest(cached_wheel, tuple(extras), out_dir)
            except Exception as extras_error:
                _unstage()
                raise DevModeUnavailableError(
                    f"could not write {EXTRA_REQUIREMENTS_FILENAME} for the "
                    f"{', '.join(extras)} extra beside the staged wheels ({extras_error})",
                    "The image installs that extra's requirements from this file; "
                    "without it the extras layer has nothing to install.",
                ) from extras_error

        # Fires once per build context -- the deployment, each render, each
        # image copy -- so as a step it would repeat one fact N times. The step
        # on the build above states it once.
        logger.debug(f"Copied osprey wheels: {', '.join(w.name for w in cached_wheels)}")

        return True

    except DevModeUnavailableError:
        # The whole point of this error: --dev could not be honored, so the
        # deploy must stop rather than quietly fall back to the PyPI release.
        # Must be re-raised ahead of the broad handlers below.
        raise
    except ImportError as e:
        raise DevModeUnavailableError(
            "the osprey package could not be imported from the local environment",
            "Reinstall osprey: uv pip install -e <path-to-osprey-checkout>",
        ) from e
    except Exception as e:
        # Any other staging failure is the same hazard wearing a different
        # exception type: continuing would deploy released osprey under --dev.
        raise DevModeUnavailableError(
            f"staging the local osprey wheel failed: {e}",
            "Re-run once the error above is resolved.",
        ) from e


# ── Deployment packages ──────────────────────────────────────────────────────
# A deployment's own Python packages — each listed `apps/<name>/` holding a
# `pyproject.toml`, and each local-path entry of the profile's `dependencies`
# (osprey.apps.rules.deployment_packages) — are built to wheels by `osprey build`
# into one directory of the render, which every image context carries. The
# build venv installs each wheel by path; the recorded dependency list and the
# rendered Dockerfile name each by its distribution, bound to its wheel (the record
# through a relative `[tool.uv.sources]` path, the image's deps layer through a
# direct reference into that directory), so no index can serve the name. All
# install on the framework's own resolve, so the framework's `==` requirements
# bind what a package may pull in.

#: The directory, in the render and at the root of every image context, holding
#: the built wheels and their manifest. A subdirectory, never loose wheels at the
#: context root: the Dockerfile's wheel layer reinstalls every root ``*.whl`` as
#: osprey itself.
DEPLOYMENT_PACKAGES_DIRNAME = "osprey-deployment-packages"

#: The manifest listing the built wheels, beside them.
DEPLOYMENT_PACKAGES_MANIFEST = "manifest.json"

#: The framework's own distribution name.
FRAMEWORK_DISTRIBUTION = "osprey-framework"

#: What a wheel build is handed of this process's environment. An allowlist: a
#: deploy credential is whatever a deployment calls it. Installer settings stay
#: (a site's index and proxy reach the build backend's own requirements).
_WHEEL_BUILD_ENV_NAMES = frozenset(
    {
        "HOME",
        "LANG",
        "LOGNAME",
        "PATH",
        "SOURCE_DATE_EPOCH",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "TEMP",
        "TMP",
        "TMPDIR",
        "USER",
        "VIRTUAL_ENV",
        "all_proxy",
        "ALL_PROXY",
        "http_proxy",
        "HTTP_PROXY",
        "https_proxy",
        "HTTPS_PROXY",
        "no_proxy",
        "NO_PROXY",
    }
)
_WHEEL_BUILD_ENV_PREFIXES = ("LC_", "PIP_", "UV_", "XDG_")

# A wheel build that fails exits nonzero; this cap bounds only one that hangs.
_WHEEL_BUILD_TIMEOUT_S = 600


@dataclass(frozen=True)
class DeploymentPackage:
    """One built deployment package.

    Attributes:
        name: The distribution's canonical name.
        version: Its version, as the built wheel spells it.
        wheel: The built wheel.
        replaces: The profile ``dependencies`` entries this wheel stands for, every
            spelling of its path; empty for an application package no entry names.
        source: Where the package lives, as a refusal names it.
    """

    name: str
    version: str
    wheel: Path
    replaces: tuple[str, ...] = ()
    source: str = ""

    @property
    def declared_as(self) -> str:
        """How the profile names this package: its entry, else its ``apps/<name>``."""
        return self.replaces[0] if self.replaces else self.source

    @property
    def requirement(self) -> str:
        """The spelling the recorded list and the Dockerfile carry: name and version."""
        return f"{self.name}=={self.version}"

    @property
    def wheel_name(self) -> str:
        """The file the name is bound to, so no index can serve it."""
        return self.wheel.name

    @property
    def install_requirement(self) -> str:
        """The spelling the build venv installs: the name, bound to the wheel."""
        return f"{self.name} @ {self.wheel.resolve().as_uri()}"


def build_deployment_packages(
    root: Path,
    dependencies: Sequence[str],
    dest: Path,
    *,
    apps: Iterable[str],
    image_platform: str | None = None,
) -> tuple[DeploymentPackage, ...]:
    """Build every deployment package of *root* into *dest*, with its manifest.

    Args:
        root: The deployment root.
        dependencies: The profile's ``dependencies`` entries.
        dest: The deployment-packages directory; replaced whole, and not created
            when the deployment has no package.
        apps: The applications the profile's ``apps:`` block lists.
        image_platform: The platform ``images.platform`` states; None judges each
            wheel against this host.

    Returns:
        The packages, in :func:`osprey.apps.rules.deployment_packages` order.

    Raises:
        BuildProfileError: A local-path entry holds no package to build, a package's
            wheel build failed, or its wheel does not fit the project image or holds a
            ``.env``.
    """
    from osprey.apps.rules import deployment_packages, local_path
    from osprey_connectors.errors import BuildProfileError

    # Each local-path entry stands for the package at its path, an application
    # package included, so the entry is spelled as that package in place and no
    # distribution is named twice. An entry with no package to build could not
    # be substituted: verbatim, it would reach the Dockerfile and break the image.
    replaced: dict[Path, list[str]] = {}
    unbuildable: list[str] = []
    for raw in dependencies:
        directory = local_path(raw, root)
        if directory is None:
            continue
        pyproject = (directory / "pyproject.toml").resolve()
        if pyproject.is_file():
            replaced.setdefault(pyproject, []).append(raw)
        else:
            unbuildable.append(raw)
    if unbuildable:
        raise BuildProfileError(
            f"dependencies {', '.join(map(repr, unbuildable))}: a local-path entry must be a "
            "directory holding a pyproject.toml, which osprey build turns into a wheel for "
            "the project image.\n"
            "        Point it at the package's directory, or name an index requirement."
        )

    sources = deployment_packages(root, list(dependencies), apps=apps)
    if dest.exists():
        shutil.rmtree(dest)
    if not sources:
        return ()
    dest.mkdir(parents=True)

    from packaging.utils import parse_wheel_filename

    packages: list[DeploymentPackage] = []
    for pyproject in sources:
        wheel = _build_wheel(pyproject.parent, dest)
        name, version, _build, tags = parse_wheel_filename(wheel.name)
        _refuse_unfit_wheel(wheel, tags, pyproject.parent, image_platform)
        _refuse_secrets_in_wheel(wheel, pyproject.parent)
        packages.append(
            DeploymentPackage(
                name=str(name),
                version=str(version),
                wheel=wheel,
                replaces=tuple(replaced.get(pyproject, ())),
                source=_shown(pyproject.parent),
            )
        )
    _write_deployment_packages_manifest(packages, dest)
    report_step(f"built {len(packages)} deployment package wheel(s)")
    return tuple(packages)


def _wheel_build_env() -> dict[str, str]:
    """This process's environment, cut down to what fetching and building a wheel need."""
    return {
        name: value
        for name, value in os.environ.items()
        if name in _WHEEL_BUILD_ENV_NAMES or name.startswith(_WHEEL_BUILD_ENV_PREFIXES)
    }


def _build_wheel(source: Path, out_dir: Path) -> Path:
    """Build *source*'s wheel into *out_dir*; return it.

    uv when it is on hand (as the build venv's installer is), else pip. The build
    sets ``SOURCE_DATE_EPOCH`` unless the operator has, so an unchanged source gives
    a byte-identical wheel and leaves the image's COPY and deps layers cached. A build
    backend is the package's own code, so its environment is an allowlist
    (:func:`_wheel_build_env`).
    """
    import sys
    import tempfile

    from osprey_connectors.errors import BuildProfileError

    uv = os.environ.get("UV") or shutil.which("uv")
    env = _wheel_build_env()
    env.setdefault("SOURCE_DATE_EPOCH", "315532800")  # 1980-01-01, the earliest zip time
    with tempfile.TemporaryDirectory() as scratch:
        if uv:
            cmd = [uv, "build", "--wheel", "--quiet", "--out-dir", scratch, str(source)]
        else:
            cmd = [sys.executable, "-m", "pip", "wheel", "--no-deps", "--quiet"]
            cmd += ["--wheel-dir", scratch, str(source)]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=_WHEEL_BUILD_TIMEOUT_S, env=env
            )
        except subprocess.TimeoutExpired as e:
            raise BuildProfileError(
                f"building the wheel of the deployment package {_shown(source)} did not "
                f"finish within {_WHEEL_BUILD_TIMEOUT_S // 60} minutes"
            ) from e
        wheels = sorted(Path(scratch).glob("*.whl"))
        if result.returncode != 0 or len(wheels) != 1:
            output = (result.stdout + result.stderr).strip()
            raise BuildProfileError(
                f"building the wheel of the deployment package {_shown(source)} failed:\n"
                f"{output or 'the build produced no single wheel'}"
            )
        built = out_dir / wheels[0].name
        shutil.copy2(wheels[0], built)
    return built


def _wheel_misfit(tags: Iterable[Any], stated: str | None, python: tuple[int, int]) -> str | None:
    """What an image cannot install a wheel of these *tags* on, or None when it fits.

    The image runs CPython *python* and is built for the platform ``images.platform``
    states, else for this host's.

    Returns:
        ``None`` when one tag fits; else the image's interpreter and platform as a
        refusal names them, ``CPython 3.12 on linux/amd64 (images.platform)``.
    """
    from packaging.tags import compatible_tags, cpython_tags

    abi = f"cp{python[0]}{python[1]}"
    runs_on_python = {
        (tag.interpreter, tag.abi)
        for tag in (
            *cpython_tags(python, [abi], ["any"]),
            *compatible_tags(python, abi, ["any"]),
        )
    }
    image_platform = fit_platform(stated)
    arch = wheel_arch(image_platform)
    linux = re.compile(rf"(linux|manylinux[0-9_]*)_{re.escape(arch)}")
    if any(
        (tag.interpreter, tag.abi) in runs_on_python
        and (tag.platform == "any" or linux.fullmatch(tag.platform))
        for tag in tags
    ):
        return None
    whose = "images.platform" if stated else "this host; images.platform names another"
    return f"CPython {python[0]}.{python[1]} on {image_platform} ({whose})"


def _refuse_unfit_wheel(wheel: Path, tags: Iterable[Any], source: Path, stated: str | None) -> None:
    """Refuse a wheel the project image cannot install.

    The image binds the name to this wheel, so an unfit one could only fail there,
    late, or tempt a fallback to an index; neither is an answer.
    """
    from osprey_connectors.errors import BuildProfileError

    misfit = _wheel_misfit(tags, stated, IMAGE_PYTHON)
    if misfit is None:
        return
    raise BuildProfileError(
        f"the wheel {wheel.name} of the deployment package {_shown(source)} does not fit the "
        f"project image ({misfit}).\n"
        "        Make the package pure Python, or publish a fitting wheel and name it as an "
        "index requirement."
    )


def refuse_unfit_engine_wheels(declaration: "EngineDeclaration", stated: str | None) -> None:
    """Refuse a declared engine wheel the virtual-accelerator image cannot install.

    A declared wheel installs into the VA image (:data:`VA_IMAGE_PYTHON`), not the
    project image, built for the platform ``images.platform`` states, else for this
    host's. Only the wheel's file name is read, so the check runs nothing.

    Args:
        declaration: The machine's engine declaration.
        stated: The platform ``images.platform`` states, or None.

    Raises:
        FacilityBuildError: ``source-invalid`` on the first unfit wheel, naming its
            entry, the image's interpreter and platform, and a remedy.
    """
    from packaging.utils import InvalidWheelFilename, parse_wheel_filename

    from osprey_facility import source_tree
    from osprey_facility.errors import FacilityBuildError

    shown = source_tree.display_path(declaration.source)
    for index, package in enumerate(declaration.packages):
        if package.form != "wheel":
            continue
        name = PurePosixPath(package.spec).name
        try:
            tags = parse_wheel_filename(name)[3]
        except InvalidWheelFilename:
            detail = f"wheel {package.spec!r} is not named as a wheel is (name-version-tags.whl)"
        else:
            misfit = _wheel_misfit(tags, stated, VA_IMAGE_PYTHON)
            if misfit is None:
                continue
            detail = f"wheel {package.spec!r} does not fit the virtual-accelerator image ({misfit})"
        python = f"{VA_IMAGE_PYTHON[0]}.{VA_IMAGE_PYTHON[1]}"
        raise FacilityBuildError(
            "source-invalid",
            f"packages[{index}]",
            [shown],
            f"build the wheel for CPython {python} on the image platform, make the package "
            "pure Python, or declare its source directory with `path:`",
            record_kind="engine-package",
            detail=f"{shown}: {detail}",
        )


def refuse_dependency_engines_static(dependencies: Iterable[str], root: Path) -> None:
    """Refuse a local ``dependencies`` entry that registers a simulation engine.

    With an engine package declared, the engine image is the one engine runtime;
    an engine reaching the project image through ``dependencies:`` would be a
    second one. A local-path entry is read from its ``pyproject.toml``, a wheel
    entry from its ``entry_points.txt``; no build code runs on this host, so a
    package whose entry points only its build states (``setup.py`` alone, or
    ``entry-points`` among the ``[project]`` table's ``dynamic`` keys) is refused
    too. An index entry is left to the build, which resolves it. Called only when
    the machine declares an engine package.

    Args:
        dependencies: The profile's ``dependencies`` entries.
        root: The deployment root a relative entry is read from.

    Raises:
        BuildProfileError: Naming every such entry, with the engines it registers.
    """
    from osprey.apps.rules import local_path
    from osprey_connectors.errors import BuildProfileError
    from osprey_connectors.simulation.engines import ENGINE_GROUP
    from osprey_facility import source_tree
    from osprey_facility.engine_packages import DECLARATION_FILE

    registering: list[str] = []
    unreadable: list[str] = []
    for raw in dependencies:
        where = local_path(raw, root)
        if where is None:
            continue
        if where.is_file() and where.suffix == ".whl":
            engines = _wheel_engines(where, ENGINE_GROUP)
        elif (where / "pyproject.toml").is_file():
            engines = _pyproject_engines(where / "pyproject.toml", ENGINE_GROUP)
        elif (where / "setup.py").is_file():
            engines = None
        else:
            continue
        if engines is None:
            unreadable.append(repr(raw))
        elif engines:
            registering.append(f"{raw!r} (engine {', '.join(map(repr, engines))})")

    declaration = source_tree.display_path(DECLARATION_FILE)
    problems: list[str] = []
    if registering:
        problems.append(
            f"dependencies {', '.join(registering)}: the package registers a simulation "
            "engine, and with an engine package declared the engine image is the one "
            "place an engine runs.\n"
            f"        Remove the entry from dependencies and declare the package in "
            f"{declaration} as `path:` or `wheel:`."
        )
    if unreadable:
        problems.append(
            f"dependencies {', '.join(unreadable)}: whether the package registers a "
            "simulation engine is stated only by its build code, which osprey does not "
            "run on this host.\n"
            f"        Declare the package in {declaration} if it carries an engine; "
            "otherwise state its entry points in its pyproject.toml's [project] table."
        )
    if problems:
        raise BuildProfileError("\n".join(problems))


#: Prints each simulation engine a Python registers, with its distribution, as
#: JSON lines ``[name, distribution]``; the group is the script's argument.
_REGISTERED_ENGINES_SCRIPT = """\
import json, sys
from importlib.metadata import entry_points
for ep in entry_points(group=sys.argv[1]):
    dist = ep.dist.metadata["Name"] if ep.dist is not None else ""
    print(json.dumps([ep.name, dist]))
"""

#: Seconds the installed-engine probe may take.
_ENGINE_PROBE_TIMEOUT_S = 120


def refuse_dependency_engines_installed(venv_python: Path, declared: Mapping[str, str]) -> None:
    """Refuse a project dependency that registers a simulation engine, once installed.

    The installed half of :func:`refuse_dependency_engines_static`: an index
    entry under ``dependencies:`` is known only once the build has resolved it,
    so the project venv is asked which engines it registers. Every engine an
    OSPREY distribution ships is the framework's own; any other is a second
    engine runtime beside the engine image, refused naming the distribution.
    Called only when the machine declares an engine package.

    Args:
        venv_python: The project venv's interpreter.
        declared: Each declared engine name, with the distribution declaring it.

    Raises:
        BuildProfileError: Naming every such distribution and the engines it
            registers, or when the venv cannot be asked.
    """
    import json

    from packaging.utils import canonicalize_name

    from osprey_connectors.errors import BuildProfileError
    from osprey_connectors.simulation.engine_runtime import OSPREY_DISTRIBUTIONS
    from osprey_connectors.simulation.engines import ENGINE_GROUP
    from osprey_facility import source_tree
    from osprey_facility.engine_packages import DECLARATION_FILE

    try:
        done = subprocess.run(
            [str(venv_python), "-c", _REGISTERED_ENGINES_SCRIPT, ENGINE_GROUP],
            capture_output=True,
            text=True,
            check=False,
            timeout=_ENGINE_PROBE_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BuildProfileError(
            f"the project venv ({venv_python}) could not be asked which simulation engines "
            f"it registers: {exc}.\n"
            "        Re-run the build; if it repeats, remove the project .venv and build again."
        ) from None
    if done.returncode != 0:
        raise BuildProfileError(
            f"the project venv ({venv_python}) could not be asked which simulation engines "
            f"it registers:\n{(done.stdout + done.stderr).strip()}\n"
            "        Re-run the build; if it repeats, remove the project .venv and build again."
        )
    by_distribution: dict[str, list[str]] = {}
    for line in done.stdout.splitlines():
        try:
            name, distribution = json.loads(line)
        except (ValueError, TypeError):
            continue
        if canonicalize_name(distribution) in OSPREY_DISTRIBUTIONS:
            continue
        engines = by_distribution.setdefault(str(distribution) or "an unnamed distribution", [])
        if name not in engines:
            engines.append(str(name))
    if not by_distribution:
        return
    shown = source_tree.display_path(DECLARATION_FILE)
    lines = []
    for distribution, engines in sorted(by_distribution.items()):
        named = ", ".join(
            f"{engine!r}" + (f" (declared by {declared[engine]})" if engine in declared else "")
            for engine in sorted(engines)
        )
        lines.append(f"{distribution} (engine {named})")
    raise BuildProfileError(
        f"the project's dependencies install {'; '.join(lines)}: the package registers a "
        "simulation engine, and with an engine package declared the engine image is the one "
        "place an engine runs.\n"
        f"        Remove the package from dependencies (or the dependency that pulls it in) "
        f"and declare it in {shown} instead."
    )


def _pyproject_engines(pyproject: Path, group: str) -> tuple[str, ...] | None:
    """The engines a ``pyproject.toml`` registers; None when its build states them."""
    import tomllib

    try:
        project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project")
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(project, dict):
        return None
    dynamic = project.get("dynamic")
    if isinstance(dynamic, list) and "entry-points" in dynamic:
        return None
    groups = project.get("entry-points")
    declared = groups.get(group) if isinstance(groups, dict) else None
    return tuple(sorted(str(name) for name in declared)) if isinstance(declared, dict) else ()


def _wheel_engines(wheel: Path, group: str) -> tuple[str, ...] | None:
    """The engines a wheel's ``entry_points.txt`` registers; None when unreadable."""
    import configparser
    import zipfile

    try:
        with zipfile.ZipFile(wheel) as archive:
            names = [
                name
                for name in archive.namelist()
                if PurePosixPath(name).name == "entry_points.txt"
                and len(PurePosixPath(name).parts) == 2
                and PurePosixPath(name).parts[0].endswith(".dist-info")
            ]
            text = archive.read(names[0]).decode("utf-8") if names else ""
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError):
        return None
    parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    parser.optionxform = str  # type: ignore[assignment,method-assign]
    try:
        parser.read_string(text)
    except configparser.Error:
        return None
    if not parser.has_section(group):
        return ()
    return tuple(sorted(parser.options(group)))


def is_secret_file(name: str) -> bool:
    """Whether a path element of this name is a deployment secret store no image may hold."""
    return name.startswith(".env") and name != ".env.example"


def _refuse_secrets_in_wheel(wheel: Path, source: Path) -> None:
    """Refuse a wheel holding a ``.env``: a sweep of the image tree cannot open a wheel."""
    import zipfile

    from osprey_connectors.errors import BuildProfileError

    with zipfile.ZipFile(wheel) as archive:
        members = [
            m
            for m in archive.namelist()
            if any(is_secret_file(part) for part in PurePosixPath(m).parts)
        ]
    if members:
        raise BuildProfileError(
            f"the wheel {wheel.name} of the deployment package {_shown(source)} holds "
            f"{', '.join(members)}, a secret store no image may carry.\n"
            "        Exclude it from the package's build."
        )


def _shown(source: Path) -> str:
    """*source* as an author names it: ``apps/<name>`` for an application."""
    parts = source.parts
    if len(parts) >= 2 and parts[-2] == "apps":
        return f"apps/{parts[-1]}"
    return str(source)


def _write_deployment_packages_manifest(packages: Sequence[DeploymentPackage], dest: Path) -> None:
    """Write the manifest: each package's name, version and wheel file, in order."""
    import json

    manifest = {
        "packages": [
            {"name": p.name, "version": p.version, "wheel": p.wheel_name} for p in packages
        ]
    }
    (dest / DEPLOYMENT_PACKAGES_MANIFEST).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def refuse_named_twice(packages: Sequence[DeploymentPackage], requirements: Iterable[str]) -> None:
    """Refuse a distribution the profile names as a deployment package and again.

    No merge order may decide which of the two the deployment meant, so a package
    that a requirement also names, or that another package also builds, stops the
    build, naming both entries.

    Args:
        packages: The deployment's packages.
        requirements: The profile's other entries: its ``dependencies`` and its
            ``environment.packages``. A local-path entry among them is skipped;
            it stands for one of *packages*.

    Raises:
        BuildProfileError: Naming every pair.
    """
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    from osprey_connectors.errors import BuildProfileError

    by_name: dict[str, DeploymentPackage] = {}
    pairs: list[str] = []
    for package in packages:
        other = by_name.setdefault(package.name, package)
        if other is not package:
            pairs.append(f"{other.declared_as!r} and {package.declared_as!r}")
    substituted = {entry for package in packages for entry in package.replaces}
    for raw in requirements:
        if raw in substituted:
            continue
        try:
            named = by_name.get(canonicalize_name(Requirement(raw).name))
        except InvalidRequirement:
            continue
        if named is not None:
            pairs.append(f"{named.declared_as!r} and {raw!r}")
    if pairs:
        raise BuildProfileError(
            f"the profile names one distribution twice: {'; '.join(pairs)}.\n"
            "        Keep one: the local package, or the requirement."
        )


def refuse_unshipped_apps(
    requirements: Iterable[str], installed: "Mapping[str, AppOrigin]"
) -> None:
    """Refuse a listed installed application the project image would not install.

    The application's code reaches the image only with its distribution: the
    framework itself, or a distribution *requirements* names.

    Args:
        requirements: The dependency list the image installs, beside the framework.
        installed: The installed applications the profile's ``apps:`` block lists,
            by name (:func:`~osprey.apps.origin.listed_installed`).

    Raises:
        BuildProfileError: Naming each application and its distribution.
    """
    from packaging.utils import canonicalize_name

    from osprey_connectors.errors import BuildProfileError

    shipped = _shipped_distributions(requirements)
    refused = [
        f"{name!r} (package {origin.distribution})"
        for name, origin in sorted(installed.items())
        if canonicalize_name(origin.distribution or "") not in shipped
    ]
    if refused:
        raise BuildProfileError(
            f"application {', '.join(refused)}: the application's package is not among the "
            "packages the project image installs.\n"
            "        Add the package to the profile's dependencies, as an index requirement "
            "or a local path."
        )


def _shipped_distributions(requirements: Iterable[str]) -> set[str]:
    """The canonical names of the distributions the project image installs.

    The framework and every workspace member it depends on (``WORKSPACE_MEMBERS``)
    ship with it, then each distribution *requirements* names.
    """
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    shipped: set[str] = {canonicalize_name(FRAMEWORK_DISTRIBUTION)}
    shipped.update(canonicalize_name(member) for member in WORKSPACE_MEMBERS)
    for raw in requirements:
        try:
            shipped.add(canonicalize_name(Requirement(raw).name))
        except InvalidRequirement:
            continue
    return shipped


def refuse_unshipped_kinds(
    requirements: Iterable[str], *, listed: Mapping[str, str] | None = None
) -> None:
    """Refuse a registered measurement kind the project image would not install.

    Every :data:`~osprey_facility.kinds.ENTRY_POINT_GROUP` entry point is mapped to the distribution
    declaring it. That distribution has to be one the image installs: the
    framework itself or one of its workspace members, a distribution *requirements* names (an index
    requirement, or a built deployment package by its name), or a listed
    package whose project file declares that kind (*listed*), which stands for
    the wheel a caller that builds nothing does not have.

    Args:
        requirements: The dependency list the image installs, beside the framework.
        listed: ``{kind: distribution}`` as
            :func:`osprey_facility.kinds.listed_kinds` reads it.

    Raises:
        BuildProfileError: Naming each kind whose package is not installed.
    """
    from packaging.utils import canonicalize_name

    # Imported here: the kind registry is build-time code, and this module is
    # imported by render paths that must not load it.
    from osprey_connectors.errors import BuildProfileError
    from osprey_facility.kinds import ENTRY_POINT_GROUP

    shipped = _shipped_distributions(requirements)
    refused = []
    for kind in entry_points(group=ENTRY_POINT_GROUP):
        dist = getattr(kind, "dist", None)
        dist_name = getattr(dist, "name", None)
        canonical = None if dist_name is None else canonicalize_name(dist_name)
        if canonical is None or (
            canonical not in shipped and (listed or {}).get(kind.name) != canonical
        ):
            refused.append(f"{kind.name!r} (package {dist_name or 'unknown'})")
    if refused:
        raise BuildProfileError(
            f"measurement kind {', '.join(refused)}: the kind's package is not among the "
            "packages the project image installs.\n"
            "        Add the package to the profile's dependencies, as an index requirement "
            "or a local path."
        )
