"""Project virtual-environment creation and ``.env`` templating helpers.

The single place the built project's Python environment is set up (one venv,
one install pass over ``osprey`` + profile deps) plus the ``.env`` writer.
``.env.example`` — the one file documenting the whole variable set — is
rendered from ``templates/project/env.example.j2``, not written here. Kept flat
under ``cli/`` so :func:`_resolve_osprey_spec`'s source-tree fallback
(``parents[3]``) still resolves to the repo root for editable/source checkouts.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import unquote, urlparse

from osprey.apps.origin import listed_installed
from osprey.deployment.wheel_build import (
    DEPLOYMENT_PACKAGES_DIRNAME,
    FRAMEWORK_DISTRIBUTION,
    DeploymentPackage,
    refuse_dependency_engines_static,
    refuse_named_twice,
    refuse_unfit_engine_wheels,
    refuse_unshipped_apps,
    refuse_unshipped_kinds,
)
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.logger import get_logger

logger = get_logger("build")


@dataclass(frozen=True, slots=True)
class CredentialStatus:
    """Whether one provider's API-key env var is available to the built project.

    ``source`` is a human-readable origin (``"repo .env"``, ``"build/.env"``,
    ``"shell environment"``) and is ``None`` when the key is not set.
    The key's *value* is deliberately never carried — this record is built to
    be logged.
    """

    provider: str
    var: str
    found: bool
    source: str | None = None


def _dotenv_keys(path: Path) -> dict[str, str]:
    """Parse *path* into a dict, dropping empty values. Unreadable → ``{}``.

    Empty values matter: ``.env.example`` ships bare ``VAR=`` lines that get
    copied into a real ``.env``, and a key with no value authenticates nothing.
    """
    if not path.is_file():
        return {}
    from osprey_connectors.dotenv import parse_dotenv_file

    try:
        return {key: value for key, value in parse_dotenv_file(path).items() if value}
    except OSError as e:
        # e.g. a 0600 .env owned by another uid — report as "not set" rather
        # than failing a build that is otherwise complete.
        logger.debug("Could not read %s while checking provider credentials: %s", path, e)
        return {}


def detect_provider_credentials(
    project_path: Path, *, profile_dir: Path | None = None
) -> list[CredentialStatus]:
    """Resolve every keyed provider's API-key env var to a found/not-found status.

    A deployment keeps its secrets in ONE file, the ``.env`` at its repo root.
    Sources are checked in the order that actually determines whether the built
    deployment can authenticate:

    1. an ``.env`` inside the build zone — nothing writes one, so this fires
       only on a file placed there by hand, and it is reported under its own
       name because the next build takes it away with the zone it lives in;
    2. the repo's ``.env`` — the deployment's secret store, and the file
       ``osprey up`` hands compose as ``--env-file``;
    3. the shell environment.

    The directory the build was *invoked* from is deliberately not a source: an
    ambient ``.env`` beside the working directory is not something the
    deployment carries, and reporting it as a found credential described the
    build host rather than the deployment.

    Keyless providers (ollama, vllm, ds4) are excluded — they have no API-key
    env var to report on. A provider registered in this process is covered too,
    under the variable its class names.

    Args:
        project_path: The build zone, whose own ``.env`` is source 1.
        profile_dir: The deployment repo root, whose ``.env`` is source 2 and
            the store a missing key should be added to. ``None`` (or a repo
            with no ``.env``) skips it.

    Returns:
        One :class:`CredentialStatus` per keyed provider, in registry order.
    """
    from osprey.models.provider_registry import get_provider_registry

    sources = _credential_sources(project_path, profile_dir)
    statuses: list[CredentialStatus] = []
    for provider, var in get_provider_registry().api_key_env_vars().items():
        if var is None:
            continue
        source = next((label for label, values in sources if values.get(var)), None)
        statuses.append(
            CredentialStatus(provider=provider, var=var, found=source is not None, source=source)
        )
    return statuses


def _credential_sources(
    project_path: Path, profile_dir: Path | None
) -> list[tuple[str, Mapping[str, str]]]:
    """Where a deployment's keys are looked for, first match first, each with its label.

    The order and the reasons are :func:`detect_provider_credentials`'s; this is
    the one reader of the three sources, so every credential check sees the same
    files.
    """
    build_env_path = project_path / ".env"
    repo_env: dict[str, str] = {}
    if profile_dir is not None:
        repo_env_path = profile_dir / ".env"
        # Skip when the repo's .env *is* the build zone's: same file, already read.
        if repo_env_path.resolve() != build_env_path.resolve():
            repo_env = _dotenv_keys(repo_env_path)
    return [
        ("build/.env", _dotenv_keys(build_env_path)),
        ("repo .env", repo_env),
        ("shell environment", os.environ),
    ]


def credential_environ(project_path: Path, *, profile_dir: Path | None = None) -> dict[str, str]:
    """The variables a deployment's keys resolve from, as one mapping.

    The sources of :func:`detect_provider_credentials` in its order, empty
    values dropped: what a ``${VAR}`` reference in the rendered config expands
    against when the question is whether the deployment has a key.
    """
    merged: dict[str, str] = {}
    for _label, values in reversed(_credential_sources(project_path, profile_dir)):
        merged.update({key: value for key, value in values.items() if value})
    return merged


def report_inner_call_keys(
    config: Mapping[str, Any], project_path: Path, *, profile_dir: Path
) -> list[str]:
    """Warn for each enabled feature whose own model call has no API key.

    The agent's provider is covered by :func:`report_provider_credentials`; this
    covers the features that call a model without the agent
    (:mod:`osprey.models.inner_calls`), which a personal login does not reach.
    Like that report it warns and never aborts.

    Args:
        config: The rendered ``config.yml``.
        project_path: The build zone this render produced.
        profile_dir: The deployment repo, whose ``.env`` holds its secrets.

    Returns:
        The warnings that were logged, one per feature.
    """
    from osprey.models.inner_calls import missing_key_warnings

    warnings = missing_key_warnings(
        config, environ=credential_environ(project_path, profile_dir=profile_dir)
    )
    for warning in warnings:
        logger.warning("  ✗ %s", warning)
    if warnings:
        logger.warning(
            "      These features call the model themselves, so a personal login does not "
            "cover them. Add the key to %s to use them.",
            profile_dir / ".env",
        )
    return warnings


def report_provider_credentials(
    project_path: Path, provider: str, *, profile_dir: Path
) -> list[CredentialStatus]:
    """Log a provider-credentials summary, leading with the selected provider.

    Reports keys that *were* found as well as those that were not. The generic
    ``${VAR}`` resolver in :mod:`osprey_connectors.config` can only report misses —
    and knows nothing about which provider the build selected — so a missing key
    for the selected provider would otherwise be indistinguishable from the
    handful of irrelevant misses for providers the project will never use.

    A missing key warns but never aborts: the project is still worth building,
    and the key can be filled into ``.env`` afterwards.

    Args:
        project_path: The build zone this render produced.
        provider: The provider this deployment was built for.
        profile_dir: The deployment repo — the directory holding the ``.env``
            this build reads. Required, not optional: a build is always run
            from a repo (``find_repo_root`` refuses otherwise), so there is no
            caller that has no directory to name, and an optional parameter
            here invited a fallback branch naming the render's ``.env`` — a
            file the next build replaces.

    Returns:
        The statuses that were reported.
    """
    from osprey.models.provider_registry import get_provider_registry

    statuses = detect_provider_credentials(project_path, profile_dir=profile_dir)
    selected = next((s for s in statuses if s.provider == provider), None)

    if selected is None:
        # Keyless provider, or a name the provider registry does not hold (a
        # config-only catalog entry).
        if provider in get_provider_registry().api_key_env_vars():
            logger.debug("  ✓ Provider: %s. No API key required.", provider)
        else:
            logger.debug(
                "  ✓ Provider: %s. No known API key env var, so this check is skipped.", provider
            )
    elif selected.found:
        logger.debug("  ✓ Provider: %s. %s found (%s).", provider, selected.var, selected.source)
    else:
        logger.warning("  ✗ Provider: %s. %s is NOT SET.", provider, selected.var)
        logger.warning("      The build will complete, but the agent cannot reach the model.")
        # Name the PROFILE .env, not the render's. `build/` is output — wiped
        # and re-rendered whole by every build — so a key hand-added to a file
        # inside it is gone at the next one. This is the one message an
        # operator sees when a key is missing, so pointing it at the render
        # would steer them to the fastest way to silently lose the secret.
        # Exporting is offered only as what it actually is — a host-local run,
        # not something the build records.
        logger.warning(
            "      Add %s to %s, the file where the repo keeps this deployment's secrets. "
            "You can also export it for a host-local run.",
            selected.var,
            profile_dir / ".env",
        )

    others = [s for s in statuses if s is not selected]
    found_others = [s.var for s in others if s.found]
    missing_others = [s.var for s in others if not s.found]
    if found_others:
        logger.debug("      Other keys detected: %s", ", ".join(found_others))
    if missing_others:
        logger.debug("      Not set:             %s", ", ".join(missing_others))

    return statuses


def _resolve_osprey_spec(osprey_install: str) -> tuple[str, str]:
    """Resolve the osprey install spec for the project venv.

    Returns ``(spec, label)`` where ``spec`` is the pip/uv install argument
    and ``label`` is a human-readable identifier used in logs and the
    generated requirements.txt comment.

    The ``osprey_install`` value drives the resolution:
      - ``"local"`` (default): consult ``importlib.metadata``. Editable
        installs (``pip install -e .``, ``uv sync``) install from the source
        tree; non-editable installs (``uv tool install``, wheels from PyPI)
        pin to the running version (``osprey-framework==<version>``).
      - ``"pip"``: install ``osprey-framework`` from PyPI, unpinned.
      - anything else: treated as a PEP 508 spec, passed through verbatim.
    """
    if osprey_install == "local":
        try:
            dist = distribution("osprey-framework")
        except PackageNotFoundError:
            dist = None

        direct_url_text = dist.read_text("direct_url.json") if dist else None
        info = json.loads(direct_url_text) if direct_url_text else {}
        if info.get("dir_info", {}).get("editable"):
            src_path = unquote(urlparse(info["url"]).path)
            return src_path, f"editable: {src_path}"

        if dist is not None:
            from osprey.version import get_release_version, is_release, unreleased_pin_reason

            if not is_release():
                raise BuildProfileError(
                    f"Cannot pin osprey-framework: {unreleased_pin_reason()} "
                    "From a clone, install it editable (`pip install -e <clone>`); or set "
                    "`osprey_install` in your profile to a source path or an explicit "
                    "PEP 508 spec, or build from a released osprey."
                )
            spec = f"osprey-framework=={get_release_version()}"
            return spec, spec

        # Metadata unavailable (rare: e.g. running osprey directly from a
        # source tree without installing it). Fall back to the source root
        # one final time so dev workflows that bypass install still work.
        osprey_root = Path(__file__).resolve().parents[3]
        if (osprey_root / "pyproject.toml").exists():
            return str(osprey_root), f"local: {osprey_root}"
        raise BuildProfileError(
            "Cannot resolve osprey install location: package metadata is "
            f"missing and no source tree is present at {osprey_root}. "
            "Install osprey-framework with `uv tool install osprey-framework` "
            "or set `osprey_install` explicitly in your profile."
        )

    if osprey_install == "pip":
        return "osprey-framework", "osprey-framework"

    return osprey_install, osprey_install


def _normalize_project_name(raw: str) -> str:
    """Normalize a project directory name into a PEP 508-safe project name.

    Project directories are named by the operator (``osprey build "My Rig"``),
    so they carry spaces and punctuation that a ``[project] name`` field may
    not. Runs of invalid characters collapse to a single dash.
    """
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-._").lower()
    return slug or "osprey-project"


def _osprey_requirement(osprey_spec: str) -> str:
    """Render the resolved osprey install spec as a PEP 508 requirement.

    :func:`_resolve_osprey_spec` returns a value suitable for ``uv pip install``
    on the command line, where a bare filesystem path is legal. A ``[project]
    dependencies`` entry is not a command line: a bare path there is
    unparseable, so source-tree and editable installs are rewritten as PEP 508
    direct references (``osprey-framework @ file:///path``). Version pins and
    plain names pass through untouched.
    """
    if osprey_spec.startswith((".", "~", "/")):
        resolved = Path(osprey_spec).expanduser().resolve()
        return f"osprey-framework @ {resolved.as_uri()}"
    return osprey_spec


def _pins_prerelease(osprey_spec: str) -> bool:
    """Whether *osprey_spec* pins osprey to a pre-release; see :func:`pins_prerelease`."""
    from osprey.version import pins_prerelease

    return pins_prerelease(osprey_spec)


def _project_requires_python() -> str:
    """Mirror the framework's own ``Requires-Python`` into the built project.

    A built project runs osprey, so its floor is osprey's floor. Reading it from
    installed metadata keeps the two from drifting when the framework raises its
    minimum.
    """
    try:
        requires = distribution("osprey-framework").metadata["Requires-Python"]
    except PackageNotFoundError:
        requires = None
    return requires or ">=3.11.5"


def _requirement_key(requirement: str) -> tuple[str, bool]:
    """Return *requirement*'s de-duplication key and whether it is explicit.

    The key is the PEP 503 canonical distribution name, so ``Alpha_Pkg==1.0``
    and ``alpha-pkg`` collide as they would in the resolver. A requirement is
    *explicit* when it constrains what gets installed — a version specifier or
    a direct URL — as opposed to a bare name that accepts whatever resolves.

    An unparseable requirement is keyed verbatim and treated as explicit: it
    cannot be matched against anything else, so it passes through untouched
    rather than being silently displaced.
    """
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    try:
        req = Requirement(requirement)
    except InvalidRequirement:
        return requirement.strip(), True
    return canonicalize_name(req.name), bool(req.specifier) or req.url is not None


def _merge_project_requirements(
    frozen_base: list[str], dependencies: list[str], packages: list[str]
) -> list[str]:
    """Collapse the project's non-osprey requirements to one entry per distribution.

    The three sources are considered in increasing order of deliberateness:
    the frozen base (inherited from whatever the declared interpreter's
    environment happened to contain), then ``dependencies``, then
    ``environment.packages``. Precedence follows from that ordering:

    * A bare name never displaces anything — an explicit pin always wins over
      it, whichever side it came from.
    * Between two explicit requirements, the later — more deliberately
      declared — one wins. A profile that pins ``numpy==2.1`` overrides the
      ``numpy==2.2.6`` its build host happened to carry.
    * osprey's own requirement is authoritative and is dropped from this list
      entirely; :func:`_write_project_pyproject` records it first, and
      :func:`freeze_base_environment` already excludes it from the freeze.

    The surviving entry keeps its distribution's first-seen position, so the
    frozen block stays contiguous and a rebuild that changes only a pin does
    not reshuffle the recorded list.

    Args:
        frozen_base: ``name==version`` pins from :func:`freeze_base_environment`.
        dependencies: The profile's ``dependencies``.
        packages: The profile's ``environment.packages``.

    Returns:
        One requirement string per distribution, in first-seen order.
    """
    from packaging.utils import canonicalize_name

    reserved = canonicalize_name(FRAMEWORK_DISTRIBUTION)
    winner: dict[str, str] = {}
    order: list[str] = []

    for requirement in [*frozen_base, *dependencies, *packages]:
        key, explicit = _requirement_key(requirement)
        if key == reserved:
            continue
        if key not in winner:
            winner[key] = requirement
            order.append(key)
        elif explicit:
            # Only an explicit requirement displaces an incumbent; a bare name
            # asks for less than whatever is already recorded.
            winner[key] = requirement

    return [winner[key] for key in order]


def _write_project_pyproject(
    project_path: Path,
    osprey_spec: str,
    osprey_label: str,
    extra_deps: list[str],
    base_python: str,
    deployment_packages: Sequence[DeploymentPackage] = (),
) -> None:
    """Write the built project's ``pyproject.toml`` dependency record.

    Serves two purposes, both load-bearing:

    1. **Dependency record.** Declares the exact set
       :func:`_create_project_venv` installed, so ``uv sync`` rebuilds the
       environment rather than pruning it down to nothing. A deployment package
       is recorded as ``name==version``, bound through ``[tool.uv.sources]`` to
       its wheel in the render's deployment-packages directory by a path relative
       to this file, so ``uv sync`` and ``uv run`` resolve it from that wheel and
       never from an index.
    2. **Project anchor.** ``uv run`` locates an environment by walking *up*
       from the working directory looking for a ``pyproject.toml``. Without one,
       ``uv run osprey web`` inside a built project that happens to sit under
       another project (a checkout, a monorepo) silently resolves the
       *ancestor's* venv. This file stops that walk at the project root.

    *extra_deps* is the list that was installed, not a re-derivation of it, with
    each deployment package spelled by name rather than by wheel: the environment
    on the host and the record cannot disagree, because there is only one list.

    Written whole on every build — never appended — so a rebuild over an
    existing render cannot stack duplicate dependency blocks.

    Only called when a venv is created; ``--skip-deps`` leaves no environment
    for the file to describe, and emitting one would invite ``uv run`` to
    resolve and install in a mode that exists to avoid exactly that.

    Args:
        project_path: Built project root; the file lands directly inside it.
        osprey_spec: osprey requirement as handed to the installer.
        osprey_label: Human-readable description of where osprey came from.
        extra_deps: Every non-osprey requirement that was installed, already
            merged and de-duplicated by :func:`_merge_project_requirements`.
        base_python: Interpreter the project venv was based on. Recorded as a
            comment for provenance only — nothing ever reads it back, so a
            path that is meaningless on another machine cannot mislead a
            rebuild there.
        deployment_packages: The built packages *extra_deps* names, each bound
            to its wheel.
    """
    deps = [_osprey_requirement(osprey_spec)] + list(extra_deps)

    lines = [
        "# Generated by `osprey build` — rewritten on every build.",
        "# Edit the build profile, not this file.",
        "#",
        f"# osprey source: {osprey_label}",
        f"# base interpreter: {base_python}",
        "# (provenance only — never read back; the runtime resolves its own interpreter)",
        "",
        "[project]",
        f"name = {json.dumps(_normalize_project_name(project_path.name))}",
        'version = "0.1.0"',
        f"requires-python = {json.dumps(_project_requires_python())}",
        "dependencies = [",
        *(f"    {json.dumps(dep)}," for dep in deps),
        "]",
        "",
        "# Intentionally no [build-system]. A built project is a configuration",
        "# directory, not an installable package — it has no importable source",
        "# tree. Declaring a build backend would make every `uv run` invocation",
        "# try to build the project and fail. With a [project] table and no",
        "# [build-system], uv treats this as a virtual project: it anchors the",
        "# environment lookup here without attempting a build.",
        "",
    ]
    if _pins_prerelease(osprey_spec):
        lines += [
            "[tool.uv]",
            "# The osprey pin is a pre-release, and so is every workspace-member",
            "# release it ships with; a resolve from this record has to admit them.",
            'prerelease = "allow"',
            "",
        ]
    if deployment_packages:
        lines += [
            "[tool.uv.sources]",
            *(
                f"{p.name} = {{ path = "
                f"{json.dumps(f'{DEPLOYMENT_PACKAGES_DIRNAME}/{p.wheel_name}')} }}"
                for p in deployment_packages
            ),
            "",
        ]
    (project_path / "pyproject.toml").write_text("\n".join(lines), encoding="utf-8")
    logger.info("  ✓ Recorded %d dependencies in pyproject.toml", len(deps))


def _pip_member_requirements(osprey_spec: str) -> list[str]:
    """The workspace-member requirements pip needs beside *osprey_spec*.

    A framework built from the repository depends on its workspace members,
    which uv resolves through the checkout's ``[tool.uv.sources]``. pip reads no
    such table, so the members must come from the same place the framework
    does: each ``packages/<member>`` directory of a local tree, or the same
    subdirectory of a VCS URL. A plain requirement names a release, whose paired
    member releases resolve from the index, so it needs none.

    Raises:
        BuildProfileError: The spec names a location the members cannot be
            derived from (an archive URL, a non-git VCS), so pip would resolve
            them by name from the index instead of from the framework's source.
    """
    from packaging.requirements import InvalidRequirement, Requirement

    from osprey.deployment.members import WORKSPACE_MEMBERS

    location: str | None
    try:
        # A local path becomes a file:// direct reference; a named requirement
        # carries its direct-reference URL, or None for a release.
        location = Requirement(_osprey_requirement(osprey_spec)).url
    except InvalidRequirement:
        location = osprey_spec  # A bare URL, which is no PEP 508 requirement.
    if location is None:
        return []

    if location.startswith("file://"):
        source_root = Path(unquote(urlparse(location).path))
        return [str(source_root / "packages" / member) for member in WORKSPACE_MEMBERS]
    if location.startswith("git+"):
        base = location.split("#", 1)[0]
        return [f"{m} @ {base}#subdirectory=packages/{m}" for m in WORKSPACE_MEMBERS]
    raise BuildProfileError(
        f"Cannot locate the workspace members for osprey_install {osprey_spec!r}. "
        "pip needs each member from the same source as the framework: use a local "
        "path, a file:// URL, a git+ URL, or a released version such as "
        "'osprey-framework==<version>'."
    )


_VENV_PROBE = "import sys; print(1 if sys.prefix != sys.base_prefix else 0)"

_DISTRIBUTIONS_PROBE = """\
import json
import sys
from importlib.metadata import distributions

records = []
for dist in distributions():
    try:
        direct_url = dist.read_text("direct_url.json")
    except OSError:
        direct_url = None
    records.append(
        {
            "name": dist.metadata["Name"],
            "version": dist.version,
            "direct_url": direct_url,
        }
    )
json.dump(records, sys.stdout)
"""


def _run_base_probe(python_path: Path, script: str, *, what: str, timeout: int) -> str:
    """Run *script* under the base interpreter and return its stdout.

    Always isolated (``-I``): no ``PYTHONPATH``, no user site-packages. The
    freeze must describe what the base venv itself installs, not whatever the
    build's ambient environment injects into it.

    Args:
        python_path: Interpreter to run the probe with.
        script: Source passed to ``python -c``.
        what: Gerund-free description of the probe, used in error messages
            (e.g. ``"enumerate the base environment"``).
        timeout: Seconds before the probe is abandoned.

    Returns:
        The probe's stdout.

    Raises:
        BuildProfileError: The interpreter could not be run, timed out, or
            exited non-zero.
    """
    try:
        result = subprocess.run(
            [str(python_path), "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise BuildProfileError(f"Cannot {what} with base interpreter {python_path}: {e}") from e
    if result.returncode != 0:
        output = (result.stdout + result.stderr).strip()
        raise BuildProfileError(
            f"Cannot {what} with base interpreter {python_path} "
            f"(exit {result.returncode}):\n{output}"
        )
    return result.stdout


def _base_is_venv(python_path: Path) -> bool:
    """Return True when *python_path* is the interpreter of a virtual environment.

    Asked of the interpreter itself (``sys.prefix != sys.base_prefix``) rather
    than inferred from the filesystem, so the answer comes from the same
    interpreter whose packages would be frozen.
    """
    out = _run_base_probe(python_path, _VENV_PROBE, what="probe", timeout=30)
    lines = out.strip().splitlines()
    return bool(lines) and lines[-1].strip() == "1"


def _probe_base_distributions(python_path: Path) -> list[dict[str, Any]]:
    """Enumerate the base environment's installed distributions.

    ``importlib.metadata`` is run *inside* the base interpreter and the result
    is marshalled back as JSON. Reading the base venv's metadata from this
    process would describe the build's environment, not the base's.

    Returns:
        One ``{"name", "version", "direct_url"}`` record per installed
        distribution. ``direct_url`` is the raw ``direct_url.json`` text, or
        ``None`` for an index install.

    Raises:
        BuildProfileError: The probe failed or returned unreadable output.
    """
    raw = _run_base_probe(
        python_path, _DISTRIBUTIONS_PROBE, what="enumerate the base environment", timeout=120
    )
    try:
        records = json.loads(raw)
    except json.JSONDecodeError as e:
        raise BuildProfileError(
            f"Base interpreter {python_path} returned unreadable package metadata: {e}"
        ) from e
    return [record for record in records if isinstance(record, dict)]


def _osprey_requirement_specifiers() -> dict[str, Any]:
    """Map canonical distribution name → osprey's own version specifier.

    Only requirements that apply to a plain ``osprey-framework`` install are
    included: extras-gated and platform-gated requirements are dropped by
    evaluating their environment marker. Several requirements naming the same
    distribution are intersected.

    Returns:
        ``{canonical_name: packaging.specifiers.SpecifierSet}``. Empty when
        osprey's metadata is unavailable, which disables conflict detection
        rather than failing the build.
    """
    from packaging.markers import UndefinedEnvironmentName
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    try:
        requires = distribution(FRAMEWORK_DISTRIBUTION).requires or []
    except PackageNotFoundError:
        return {}

    pins: dict[str, Any] = {}
    for raw in requires:
        try:
            req = Requirement(raw)
        except InvalidRequirement:
            continue
        if req.marker is not None:
            try:
                applies = req.marker.evaluate()
            except UndefinedEnvironmentName:
                applies = True  # marker we cannot decide — assume it applies
            if not applies:
                continue
        if not req.specifier:
            continue
        name = canonicalize_name(req.name)
        pins[name] = pins[name] & req.specifier if name in pins else req.specifier
    return pins


def _direct_url_origin(raw: str | None) -> str | None:
    """Describe a distribution's non-index origin, or ``None`` if it has one.

    A ``direct_url.json`` means the distribution was installed from a path, a
    VCS URL or a bare archive URL — there is no index coordinate that would
    reinstall it elsewhere, so it cannot be reproduced by ``name==version``.
    """
    if not raw:
        return None
    try:
        info = json.loads(raw)
    except json.JSONDecodeError:
        return "installed from a direct URL"
    url = info.get("url", "")
    if info.get("dir_info", {}).get("editable"):
        return f"editable install from {unquote(urlparse(url).path) or url}"
    return f"direct URL install from {url or 'an unrecorded location'}"


def _freeze_offender_message(
    python_path: Path,
    unreproducible: list[tuple[str, str]],
    conflicts: list[tuple[str, str]],
) -> str:
    """Render the failure message naming every package that blocks the freeze.

    Both offender classes are reported together, in full. Naming one offender
    per build would make the user resolve them one build at a time.
    """
    total = len(unreproducible) + len(conflicts)
    lines = [
        f"Cannot freeze the base environment at {python_path}: "
        f"{total} package(s) cannot be reproduced in the built project."
    ]
    if unreproducible:
        lines += ["", "Not installed from a package index (no reproducible source):"]
        lines += [f"  - {detail}" for _, detail in unreproducible]
    if conflicts:
        lines += ["", f"Conflicts with {FRAMEWORK_DISTRIBUTION}'s own requirements (osprey wins):"]
        lines += [f"  - {detail}" for _, detail in conflicts]
    offenders = sorted({name for name, _ in unreproducible + conflicts}, key=str.lower)
    lines += [
        "",
        "Every package above must be resolved. Name one in the build profile's",
        "`environment.inherit_exclude` to leave it out of the freeze:",
        "",
        "  environment:",
        "    inherit_exclude:",
        *(f"      - {name}" for name in offenders),
    ]
    return "\n".join(lines)


def freeze_base_environment(python_path: Path, inherit_exclude: list[str]) -> list[str]:
    """Pin the packages installed in a venv base so a build can reproduce them.

    ``uv venv --python <venv>/bin/python`` does *not* inherit the base venv's
    packages — it yields an empty environment. This freeze is what carries the
    base's installed set into the built project, so a project (or a container
    image built from it) matches the host environment it was based on.

    Reproducibility is checked, not assumed. A package with no index
    coordinate, or one whose version osprey itself forbids, cannot be carried
    over; every such package is reported at once so a single edit to
    ``inherit_exclude`` clears them all.

    Args:
        python_path: Interpreter the project environment is based on. A bare
            (non-venv) interpreter has no installed set to freeze.
        inherit_exclude: Distribution names to leave out of the freeze.
            Matched case- and separator-insensitively (PEP 503 canonical form).

    Returns:
        ``name==version`` requirement strings, sorted by canonical name. Empty
        when *python_path* is not a venv interpreter.

    Raises:
        BuildProfileError: The base interpreter could not be probed, or one or
            more packages cannot be reproduced (all of them are named).
    """
    import time

    from packaging.utils import canonicalize_name
    from packaging.version import InvalidVersion

    started = time.perf_counter()
    if not _base_is_venv(python_path):
        logger.debug("Base interpreter %s is not a venv. There is nothing to freeze.", python_path)
        return []

    excluded = {canonicalize_name(name) for name in inherit_exclude}
    excluded.add(canonicalize_name(FRAMEWORK_DISTRIBUTION))

    survivors: dict[str, tuple[str, str, str | None]] = {}
    for record in _probe_base_distributions(python_path):
        name, version = record.get("name"), record.get("version")
        if not name or not version:
            # Metadata too damaged to pin by name; nothing to carry over.
            logger.debug("Skipping base distribution with incomplete metadata: %r", record)
            continue
        key = canonicalize_name(str(name))
        if key in excluded or key in survivors:
            continue
        survivors[key] = (str(name), str(version), record.get("direct_url"))

    pins = _osprey_requirement_specifiers()
    unreproducible: list[tuple[str, str]] = []
    conflicts: list[tuple[str, str]] = []
    for dist_key, (name, version, direct_url) in sorted(survivors.items()):
        origin = _direct_url_origin(direct_url)
        if origin is not None:
            unreproducible.append((name, f"{name} {version} — {origin}"))
            continue
        specifier = pins.get(dist_key)
        if specifier is None:
            continue
        try:
            satisfied = specifier.contains(version, prereleases=True)
        except InvalidVersion:
            continue  # unparseable version — nothing to compare against
        if not satisfied:
            conflicts.append(
                (name, f"{name} {version} installed, {FRAMEWORK_DISTRIBUTION} requires {specifier}")
            )

    if unreproducible or conflicts:
        raise BuildProfileError(_freeze_offender_message(python_path, unreproducible, conflicts))

    pinned = [f"{name}=={version}" for _, (name, version, _) in sorted(survivors.items())]
    logger.debug(
        "  ✓ Froze %d packages from base venv %s (%.2fs)",
        len(pinned),
        python_path,
        time.perf_counter() - started,
    )
    return pinned


# Ceiling on the project-venv dependency install.
#
# This install pulls osprey's whole transitive tree into a fresh venv — around
# 1.4 GB installed, from ~2.2 GB of wheels, on a cold cache. How long that takes
# is a property of the network, not of the project, so the cap has to bound an
# installer that is *stuck* rather than one that is merely slow. A tight cap
# turns an ordinary cold-cache download into an abort that fires intermittently
# and reads as flakiness rather than as a limit set too low.
_VENV_INSTALL_TIMEOUT_S = 1800

# What an operator can do when the dependency install could not get its
# packages from the index: every install branch that blames the link ends with it.
_INSTALL_NETWORK_REMEDY = (
    "        Re-running the build resumes from what already downloaded — "
    "completed packages are served from the local cache.\n"
    "        On a slow or restricted link, point the build at a closer "
    "package mirror (UV_INDEX_URL, or PIP_INDEX_URL without uv)."
)

# The installers' own words for "the package index was not reached": uv's
# first, then pip's. Each appears only when a connection failed.
_INSTALL_NETWORK_FAILURE_MARKERS = (
    "error sending request for url",
    "dns error",
    "failed to lookup address",
    "tcp connect error",
    "nameresolutionerror",
    "newconnectionerror",
    "failed to establish a new connection",
    "temporary failure in name resolution",
)


def _is_network_install_failure(output: str) -> bool:
    """True when an installer's output says the package index was not reached."""
    lowered = output.lower()
    return any(marker in lowered for marker in _INSTALL_NETWORK_FAILURE_MARKERS)


# An interpreter or uv that cannot create the venv fails fast with a nonzero
# exit, so this cap never decides a failure; it bounds only a process that has
# hung, and leaves an ordinary creation on a loaded host the room it needs.
_VENV_CREATE_TIMEOUT_S = 300


class _ProjectVenvPlan(NamedTuple):
    """Everything the project venv is built from, judged before anything is written.

    ``extra_deps`` is the list the record and the rendered Dockerfile carry, a
    deployment package by its distribution name; ``install_deps`` is the same
    list as the venv installs it, each deployment package bound to its built
    wheel, followed by the CANOPY wheels the build staged. ``None`` means the
    two spellings coincide.
    """

    base_python: Path | None
    base_python_arg: str
    #: The osprey requirement the venv installs and its log label; ``None`` for
    #: a plan that installs nothing, which never resolves it.
    osprey_spec: str | None
    osprey_label: str | None
    extra_deps: list[str]
    uv_path: str | None
    member_requirements: list[str]
    install_deps: list[str] | None = None
    deployment_packages: tuple[DeploymentPackage, ...] = ()
    #: The osprey checkout's ``uv.lock`` exported as constraints, when the spec
    #: installs a source checkout that has one; ``None`` otherwise. See
    #: :mod:`osprey.deployment.lock_constraints`.
    lock_constraints: str | None = None


def deployment_dependencies(
    dependencies: Sequence[str],
    packages: Sequence[DeploymentPackage],
    *,
    install: bool = False,
) -> list[str]:
    """The profile's ``dependencies`` with each deployment package spelled in.

    Each local-path entry is replaced, in place, by the package built from it;
    each application package, which no entry names, follows the entries. A
    package is spelled by its name and version, or, for the build venv's own
    install (``install=True``), by its name bound to its built wheel.

    Args:
        dependencies: The profile's ``dependencies``.
        packages: The built deployment packages.
        install: Spell each package for the build venv's install.

    Returns:
        The dependency list, naming each package once.
    """

    def spelled(package: DeploymentPackage) -> str:
        return package.install_requirement if install else package.requirement

    by_entry = {entry: p for p in packages for entry in p.replaces}
    result: list[str] = []
    placed: set[str] = set()
    for raw in dependencies:
        package = by_entry.get(raw)
        if package is None:
            result.append(raw)
        elif package.name not in placed:
            placed.add(package.name)
            result.append(spelled(package))
    result.extend(spelled(p) for p in packages if not p.replaces)
    return result


def _plan_project_venv(
    profile: Any,
    deployment_packages: Sequence[DeploymentPackage] = (),
    *,
    install: bool,
    listed_kinds: Mapping[str, str] | None = None,
    staged_wheels: Sequence[Path] = (),
) -> _ProjectVenvPlan:
    """Judge the project environment's inputs without writing anything.

    A plan that installs nothing (``install=False``) never depends on the
    host's installer or on the running osprey: the osprey spec is resolved and
    the workspace members are located only for a venv that is written. A
    ``--skip-deps`` render reads only ``extra_deps``, so an unreleased osprey
    that could not be pinned to an index release does not refuse it.

    Every :class:`BuildProfileError` about the environment's inputs is raised
    here: an invalid ``osprey_install``, a base interpreter that cannot be
    probed, a declared base whose packages cannot be reproduced as pins, and,
    on the pip path, a spec the workspace members cannot be located from. A
    build refused here has not touched the project venv.

    The interpreter the venv is based on comes from
    ``profile.environment.python`` when set, and from the build's own
    interpreter otherwise. A bare-interpreter base and a venv-interpreter base
    take the identical path — a venv's python *is* an interpreter — so nothing
    here branches on venv-ness. Basing the venv on another venv's interpreter
    does **not** inherit that venv's installed packages; only the requirements
    assembled here are installed. :func:`freeze_base_environment` is what turns
    a declared venv base's packages into such requirements, so a declared base
    is carried over deliberately, as pins, rather than by inheritance.

    See :func:`_resolve_osprey_spec` for how ``profile.osprey_install`` is
    interpreted.

    ``listed_kinds`` is what a caller that builds no wheel hands in for
    ``deployment_packages``: the kinds the listed packages' project files
    declare (:func:`osprey_facility.kinds.listed_kinds`).

    ``staged_wheels`` are the CANOPY wheels ``pre_build`` staged
    (:func:`osprey.integrations.canopy.stage.staged_wheels`). The venv installs
    them in the same resolve, so a host ``osprey web`` can run the panel; they
    stay out of ``extra_deps``, because an image installs the same pair from
    its context root.
    """
    import sys

    base_python = profile.environment.resolved_python()
    base_python_arg = str(base_python) if base_python is not None else sys.executable

    # --- Resolve osprey install spec ---
    # Only the venv install reads it; resolving it for a plan that installs
    # nothing would refuse an unreleased osprey for a pin nobody installs.
    osprey_spec: str | None = None
    osprey_label: str | None = None
    if install:
        osprey_spec, osprey_label = _resolve_osprey_spec(profile.osprey_install or "local")

    # --- Freeze the declared base environment ---
    # Computed exactly once per build: the probe enumerates a whole environment,
    # and a second call would be a second chance for the installed set and the
    # recorded set to disagree — the divergence this freeze exists to close.
    # Only a *declared* base is frozen. With no `environment.python` the base is
    # the interpreter osprey itself happens to be installed into: an accident of
    # how the operator installed the framework, not a curated environment, and
    # carrying its packages (test tooling included) into every built project
    # would be inheritance nobody asked for.
    frozen_base = (
        freeze_base_environment(base_python, list(profile.environment.inherit_exclude or []))
        if base_python is not None
        else []
    )

    # --- Merge frozen base + profile deps + environment packages ---
    # `extra_deps` is the single non-osprey requirement list: everything the
    # profile asks for, resolved in one pass alongside osprey itself. osprey's
    # own requirement is not in it — the image installs osprey from its own
    # pinned spec, exactly as `_write_project_pyproject` records it separately.
    #
    # The deployment's own packages enter the same list in two spellings: by
    # name for the record and the image, by built wheel for this venv. Both are
    # merged alike, so they name the same distributions in the same order.
    dependencies = list(profile.dependencies or [])
    environment_packages = list(profile.environment.packages or [])
    packages = tuple(deployment_packages)
    refuse_named_twice(packages, [*dependencies, *environment_packages])
    extra_deps = _merge_project_requirements(
        frozen_base,
        deployment_dependencies(dependencies, packages),
        environment_packages,
    )
    install_deps = (
        _merge_project_requirements(
            frozen_base,
            deployment_dependencies(dependencies, packages, install=True),
            environment_packages,
        )
        if packages
        else None
    )
    if staged_wheels:
        install_deps = [
            *(extra_deps if install_deps is None else install_deps),
            *(str(wheel) for wheel in staged_wheels),
        ]
    refuse_unshipped_kinds(extra_deps, listed=listed_kinds)
    refuse_unshipped_apps(extra_deps, listed_installed(profile.apps or {}))

    # --- Choose the installer ---
    # The pip path names the workspace members beside the framework; a spec
    # they cannot be derived from is refused here, before the venv is written.
    uv_path = os.environ.get("UV") or shutil.which("uv")
    member_requirements = (
        _pip_member_requirements(osprey_spec) if osprey_spec is not None and not uv_path else []
    )
    return _ProjectVenvPlan(
        base_python=base_python,
        base_python_arg=base_python_arg,
        osprey_spec=osprey_spec,
        osprey_label=osprey_label,
        extra_deps=extra_deps,
        uv_path=uv_path,
        member_requirements=member_requirements,
        install_deps=install_deps,
        deployment_packages=packages,
        lock_constraints=source_lock_constraints(osprey_spec) if osprey_spec is not None else None,
    )


def refuse_declared_engine_inputs(profile: Any, declaration: Any, root: Path) -> None:
    """Refuse what is statically wrong with the environment beside declared engines.

    Judged with the project environment's other inputs and before the build
    touches a container runtime: a declared wheel the virtual-accelerator image
    cannot install, and a local ``dependencies`` entry that registers an engine
    (the engine image is the one engine runtime). Nothing runs; an index entry
    is judged once the venv has resolved it
    (:func:`~osprey.deployment.wheel_build.refuse_dependency_engines_installed`).

    Args:
        profile: The parsed build profile.
        declaration: The machine's engine declaration
            (:class:`osprey_facility.engine_packages.EngineDeclaration`); ``None``
            refuses nothing.
        root: The deployment root a relative ``dependencies`` entry is read from.

    Raises:
        FacilityBuildError: A declared wheel unfit for the image.
        BuildProfileError: A local ``dependencies`` entry registering an engine.
    """
    if declaration is None:
        return
    from .build_profile_load import config_image_platform

    refuse_unfit_engine_wheels(declaration, config_image_platform(profile.config))
    refuse_dependency_engines_static(list(profile.dependencies or []), root)


def source_lock_constraints(osprey_spec: str) -> str | None:
    """The lock constraints a venv installing *osprey_spec* is held to, if any.

    A spec naming a local osprey checkout that carries a ``uv.lock`` (the
    editable install ``"local"`` resolves to, or a path given as
    ``osprey_install``) installs the checkout's third-party dependencies at the
    versions that lock holds, exactly as a ``--dev`` image built from the same
    checkout does. Any other spec — a release pin, a ``git+`` URL, a source
    tree without a lock — resolves from the index as before.

    :raises BuildProfileError: If the checkout has a lock that cannot be
        exported (out of date with ``pyproject.toml``, or no ``uv`` to export
        it with); the build stops rather than resolving fresh.
    """
    from osprey.deployment.lock_constraints import (
        LockExportError,
        checkout_lock_root,
        export_lock_constraints,
    )

    root = checkout_lock_root(osprey_spec)
    if root is None:
        return None
    try:
        return export_lock_constraints(root)
    except LockExportError as e:
        raise BuildProfileError(f"{e.reason}.\n        {e.remedy}") from e


def _create_project_venv(project_path: Path, plan: _ProjectVenvPlan) -> None:
    """Create the project venv and install osprey + profile deps from *plan*.

    This is the single place where the project's Python environment is written.
    One venv, one install command, one resolver pass. The resolver sees all
    dependencies together (osprey + profile deps + ``environment.packages``) and
    either succeeds or fails. What to install was judged by
    :func:`_plan_project_venv`; this step only writes.

    The plan's ``extra_deps`` is the one list that the venv, its record and the
    image line all read: it is installed here, recorded by
    :func:`_write_project_pyproject`, and rendered by the caller into the
    generated Dockerfile's install line. None of them re-derives it, so the
    host venv, its record and the image built from it cannot disagree about
    what the project depends on. The one difference is spelling: a deployment
    package is installed here from its built wheel (``install_deps``) and named
    by its distribution everywhere else.
    """
    venv_path = project_path / ".venv"
    uv_path = plan.uv_path
    base_python = plan.base_python
    base_python_arg = plan.base_python_arg
    osprey_spec = plan.osprey_spec
    osprey_label = plan.osprey_label
    if osprey_spec is None or osprey_label is None:
        raise ValueError("_create_project_venv needs a plan judged with install=True")
    extra_deps = plan.extra_deps

    # --- Create venv ---
    logger.info("  Creating project virtual environment...")
    if base_python is not None:
        logger.debug("  Base interpreter: %s", base_python)
    creator = "uv venv" if uv_path else f"{base_python_arg} -m venv"
    try:
        if uv_path:
            # `--clear` because a rebuild is the ordinary case, not the exception:
            # without it uv refuses a directory that already holds a venv, so the
            # second build of an unchanged tree would fail where the first
            # succeeded. The stdlib branch below already replaces what it finds, so
            # this is also what keeps the two branches behaving alike.
            result = subprocess.run(
                [
                    uv_path,
                    "venv",
                    str(venv_path),
                    "--python",
                    base_python_arg,
                    "--quiet",
                    "--clear",
                ],
                capture_output=True,
                text=True,
                timeout=_VENV_CREATE_TIMEOUT_S,
            )
        else:
            result = subprocess.run(
                [base_python_arg, "-m", "venv", str(venv_path)],
                capture_output=True,
                text=True,
                timeout=_VENV_CREATE_TIMEOUT_S,
            )
    except subprocess.TimeoutExpired as e:
        # A bare TimeoutExpired escapes to build_cmd's catch-all, which names
        # neither the step nor a way forward.
        raise BuildProfileError(
            f"creating the project venv with {creator} did not finish within "
            f"{_VENV_CREATE_TIMEOUT_S // 60} minutes.\n"
            "        Creating a venv takes seconds when the base interpreter starts; a run this long "
            "means the process hung.\n"
            f"        Check that the base interpreter starts ({base_python_arg} -c pass), then re-run "
            "the build."
        ) from e
    if result.returncode != 0:
        output = (result.stdout + result.stderr).strip()
        raise BuildProfileError(f"Failed to create project venv: {output}")

    # --- Install osprey + frozen base + profile deps + environment packages ---
    # One resolve with the framework, deployment packages included: a package
    # that would move one of the framework's pins fails it instead.
    install_deps = plan.install_deps if plan.install_deps is not None else extra_deps
    all_deps = [osprey_spec] + install_deps
    venv_python = venv_path / "bin" / "python"
    dep_count = len(extra_deps)

    # A source checkout's own lock bounds every third-party package the
    # install resolves (see source_lock_constraints). The file is written
    # beside the venv rather than to a temp dir: it is the record of what the
    # install was held to, next to the environment it describes.
    constraint_args: list[str] = []
    if plan.lock_constraints is not None:
        lock_file = venv_path / "osprey-lock-constraints.txt"
        venv_path.mkdir(parents=True, exist_ok=True)
        lock_file.write_text(plan.lock_constraints, encoding="utf-8")
        constraint_args = ["-c", str(lock_file)]

    if uv_path:
        cmd = [uv_path, "pip", "install", "--quiet", "-p", str(venv_python)]
        if _pins_prerelease(osprey_spec):
            # A beta pin needs the whole resolve to admit pre-releases, or the
            # framework's connectors pair has no candidate; see _pins_prerelease.
            cmd += ["--prerelease", "allow"]
        cmd += constraint_args
        cmd += all_deps
    else:
        cmd = [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
        ]
        if _pins_prerelease(osprey_spec):
            # pip draws the same line uv does: see _pins_prerelease.
            cmd.append("--pre")
        cmd += constraint_args
        cmd += all_deps
        cmd += plan.member_requirements

    from rich.live import Live
    from rich.spinner import Spinner

    spinner = Spinner("dots", text=f"  Installing osprey ({osprey_label}) + {dep_count} deps...")
    with Live(spinner, transient=True):
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=_VENV_INSTALL_TIMEOUT_S
            )
        except subprocess.TimeoutExpired as e:
            # A bare TimeoutExpired escapes to build_cmd's catch-all and prints
            # "Unexpected error", naming neither the step nor a way forward.
            raise BuildProfileError(
                f"installing osprey + {dep_count} deps into the project venv did not "
                f"finish within {_VENV_INSTALL_TIMEOUT_S // 60} minutes.\n"
                "        This install downloads osprey's full dependency tree (over a "
                "gigabyte on a cold cache), so a slow or interrupted connection is the "
                "usual cause.\n" + _INSTALL_NETWORK_REMEDY
            ) from e

    if result.returncode == 0:
        logger.info("  ✓ Installed osprey + %d profile deps into project venv", dep_count)
    else:
        output = (result.stdout + result.stderr).strip()
        message = f"Failed to install project dependencies (exit {result.returncode}):\n{output}"
        if _is_network_install_failure(output):
            message += "\n" + _INSTALL_NETWORK_REMEDY
        raise BuildProfileError(message)

    # --- Record deps in pyproject.toml ---
    # The recorded list is the installed list — same object, no re-derivation.
    _write_project_pyproject(
        project_path,
        osprey_spec,
        osprey_label,
        extra_deps,
        base_python_arg,
        plan.deployment_packages,
    )
