"""Which artifacts of a render the Scaffold Gallery shows as the operator's, read-only.

The gallery shows what the agent runs; it writes nothing. An artifact is the
operator's when the render's ``config.yml`` lists it under
``scaffold.user_owned`` (the build derives that list from the profile's
convention directories), or, on a host, when the profile this project was built
from holds it: ``osprey scaffold claim`` moves an artifact there, and the build
registers it at the next ``osprey build``. Reading the profile keeps a claim
made since the last build visible in the meantime.

Inside an image the profile is a baked copy, not a source of truth, so it is not
read there: see :data:`RENDER_ZONE_READONLY_ENV`.

Artifact names use the same vocabulary as ``scaffold.user_owned``: the full
path below the convention's destination, so a nested command is
``commands/osprey/scan``, never ``commands/scan``.
"""

from __future__ import annotations

import logging
import os
import posixpath
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)

#: Set to ``1`` by ``Dockerfile.j2`` on every image the build produces, and by
#: nothing else. Its literal meaning is "the render zone in this image is
#: root-owned"; its consequence for ownership is the stronger statement that
#: the whole project tree — profile included — came out of an image and is
#: RE-CREATED FROM THAT IMAGE on every container recreation.
#:
#: :func:`owning_profile_root` reads it because the container render rewrites
#: the manifest's ``profile_path_abs`` to ``/app/<project>/profile.yml``, a file
#: that genuinely exists in the image but is not the deployment's profile.
#: ``osprey.interfaces.web_terminal.app`` reads the same variable to skip the
#: render-zone writes it would make on a host.
RENDER_ZONE_READONLY_ENV = "OSPREY_RENDER_ZONE_READONLY"


def generated_project_paths() -> frozenset[str]:
    """Project paths the build generates, which ownership must never freeze.

    Read from :data:`~osprey.cli.profile_conventions.RESERVED_EXACT_PATHS` so
    there is one table with one owner: a generated file protected there later
    is protected here the moment it is added.
    """
    from osprey.cli.profile_conventions import RESERVED_EXACT_PATHS

    return RESERVED_EXACT_PATHS


def _reserved_subtree_channel(project_rel: str) -> str | None:
    """The channel owning a reserved subtree ROOT, or ``None``.

    ``is_reserved_write`` matches ``.claude/rules/**`` with :mod:`fnmatch`,
    which needs the separator to be there: it answers for
    ``.claude/rules/x.md`` and for the empty-suffix ``.claude/rules/``, but not
    for the bare ``.claude/rules``. The bare name is not a curiosity — it is
    the directory itself, which is what a writer names to replace, move or
    remove the whole convention at once, and it is spelled that way by
    ``PurePosixPath`` on every path that has been through ``normpath``.

    Answered here rather than by widening the pattern table, because the table
    is read verbatim by :func:`~osprey.cli.profile_conventions.is_reserved_write`
    for FILE paths and an entry that matched the bare directory would also have
    to keep matching everything under it — two jobs, one string. The channel
    returned is the subtree's own, so the refusal reads identically whether the
    writer named the directory or a file inside it. A directory the pattern
    leaves agent-writable is open here too, bare or not.
    """
    from osprey.cli.profile_conventions import RESERVED_PATH_PATTERNS

    normalized = posixpath.normpath(PurePosixPath(project_rel).as_posix()).casefold()
    for reserved in RESERVED_PATH_PATTERNS:
        if not reserved.pattern.endswith("/**") or reserved.leaves_open(normalized):
            continue
        root = reserved.pattern[:-3].casefold()
        if normalized == root or normalized.startswith(root + "/"):
            return reserved.channel
    return None


def reserved_write_channel(project_dir: Path, output_path: str) -> str | None:
    """The channel owning the file *output_path* actually addresses, or ``None``.

    Two questions, and the second is the one a path can hide from the first:

    1. Is the path itself protected? That is
       :func:`~osprey.cli.profile_conventions.is_reserved_write`, and any
       non-``None`` answer is a refusal — including the one it gives for a path
       it cannot judge — plus :func:`_reserved_subtree_channel` for the bare
       directory name its ``**`` patterns cannot match.
    2. Where do the bytes land once symlinks are resolved? Every writer in this
       package reaches disk through the filesystem, which follows links: a
       write opens the target and a delete removes what the link points at. So
       a link at an unprotected name (``.claude/agents/x.md`` ->
       ``../rules/safety.md``) is lexically an agent and physically a rule, and
       a resolved path that leaves the project altogether cannot be vouched for
       at all.

    The gallery asks it to keep the protected set out of its list of files
    that no channel manages: a protected file has an owner, and it is not the
    operator.

    Args:
        project_dir: Root the path is relative to.
        output_path: Project-relative posix path the writer would write.

    Returns:
        A phrase naming the owning channel, or ``None`` when the path is the
        caller's to write.
    """
    from osprey.cli.profile_conventions import NOT_PROJECT_RELATIVE_CHANNEL, is_reserved_write

    channel = is_reserved_write(output_path) or _reserved_subtree_channel(output_path)
    if channel is not None:
        return channel

    try:
        resolved = (project_dir / output_path).resolve()
        root = project_dir.resolve()
    except OSError:
        # An unresolvable path is one this function cannot vouch for, and
        # "cannot judge" must not read as "writable".
        return NOT_PROJECT_RELATIVE_CHANNEL
    if not resolved.is_relative_to(root):
        return NOT_PROJECT_RELATIVE_CHANNEL

    # Inside the project, but not necessarily at the file the name spelled.
    landed = resolved.relative_to(root).as_posix()
    return is_reserved_write(landed) or _reserved_subtree_channel(landed)


# ── Profile ──────────────────────────────────────────────────────────


def owning_profile_root(project_dir: Path) -> Path | None:
    """The profile whose convention directories hold this project's claimed artifacts.

    ``None`` inside a container render, whose profile is a baked copy, and
    whenever the profile cannot be reached from here. "Reachable" is
    ``scaffold_cmd``'s answer, behind the same checks the CLI claim path
    applies (manifest path present, profile file on disk, profile root not
    inside the installed package), so the gallery and the CLI agree on which
    profile a project has.

    Args:
        project_dir: The render the gallery is showing.
    """
    if is_container_render():
        return None
    from osprey.cli.scaffold_cmd import profile_root_or_none

    try:
        return profile_root_or_none(project_dir)
    except Exception as exc:  # the gallery must open regardless
        logger.warning("Could not resolve the profile for %s: %s", project_dir, exc)
        return None


def is_container_render(environ: Mapping[str, str] | None = None) -> bool:
    """Whether this process is looking at a project tree baked into an image.

    The ONE reading of :data:`RENDER_ZONE_READONLY_ENV`. Public because it has
    two callers with one meaning: this module skips the image-baked profile,
    and :mod:`osprey.interfaces.web_terminal.app` skips the render-zone writes
    it would make on a host. Spelled once so the two cannot come apart on a
    value like ``"true"`` -- a server that decided it was on a host while the
    gallery decided it was in a container is the split-brain this replaces.

    Args:
        environ: Environment to read. Defaults to ``os.environ``.
    """
    return (os.environ if environ is None else environ).get(
        RENDER_ZONE_READONLY_ENV, ""
    ).strip() == "1"


@dataclass(frozen=True)
class ProfileArtifact:
    """One ownable artifact the profile itself supplies.

    Attributes:
        name: Canonical ownership name (``rules/safety``, ``skills/diagnose``).
        output_path: Project-relative path the build copies it to.
        path: Where it lives in the profile.
        is_directory: A whole directory (a skill, a service), not a file.
    """

    name: str
    output_path: str
    path: Path
    is_directory: bool


def profile_artifacts(profile_root: Path | None) -> dict[str, ProfileArtifact]:
    """Every ownable artifact a profile supplies, by canonical name.

    This is what the build's convention scan will register at the next build,
    computed now — so an artifact a claim just moved into the profile is
    already owned as far as the gallery is concerned, instead of disappearing
    from it until someone rebuilds.

    Both the plan and the naming come from the build's own implementation
    rather than a copy: the name an artifact is owned under has to be spelled
    identically on both sides or the union with ``config.yml`` is meaningless.
    """
    if profile_root is None:
        return {}

    try:
        from osprey.cli.build_persistence import ownership_canonical
        from osprey.cli.profile_conventions import plan_convention_copies

        copies = plan_convention_copies(profile_root)
    except Exception as exc:  # the gallery must open regardless
        logger.warning("Could not read the profile at %s: %s", profile_root, exc)
        return {}

    found: dict[str, ProfileArtifact] = {}
    for copy in copies:
        name = ownership_canonical(copy)
        if name is None:
            continue
        found[name] = ProfileArtifact(
            name=name,
            output_path=copy.destination,
            path=copy.source,
            is_directory=copy.is_directory,
        )
    return found
