"""Build command — render a deployment repo's ``build/`` zone from its profile.

``osprey build``, run anywhere inside a deployment repo, renders that repo's
OUTPUT zone: ``build/`` is the rendered project — ``config.yml``, ``.mcp.json``,
``.claude/``, the service tree, the compose files, the project venv — derived in
full from the SOURCE zone (``profile.yml`` at the repo root and the trees it
names). Nothing durable lives there, so it is wiped and re-rendered whole every
time; ``rm -rf build/`` loses nothing.

A repo with a ``tiers/`` directory renders more than one project: the
deployment's own, plus ``build/<project_name>-<render>/`` for every delta in there
(:func:`_render_projects`). That is the whole of when a render project
is written — no start verb renders one — so ``build/`` is a complete account of
what a deploy will run, renders included.

The render is atomic. It lands in ``build/.tmp/`` and is swapped in by rename
only once every step has succeeded, so a build that fails — or is killed
mid-flight — leaves the previous ``build/`` exactly as it was, still able to
``osprey down`` the stack it started. :func:`_swap_in_render` documents the
rename sequence and what each failure point leaves behind.

Usage:
    osprey build                 # render this repo's build/
    osprey build --repo PATH     # …or another repo's, without cd-ing to it

The build pipeline's helper concerns live in sibling modules that this command
orchestrates: venv + ``.env`` templating in :mod:`osprey.cli.build_environment`,
lifecycle-phase execution in :mod:`osprey.cli.build_lifecycle`, service
injectors in :mod:`osprey.cli.build_injectors`, and project-directory
persistence (config overrides, convention artifacts, MCP servers) in
:mod:`osprey.cli.build_persistence`. They are re-exported below so
``from osprey.cli.build_cmd import <helper>`` keeps working.
"""

from __future__ import annotations

import contextlib
import dataclasses
import difflib
import errno
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, NamedTuple
from uuid import uuid4

import click

from osprey.apps.boundary import check_apps, checked_apps
from osprey.apps.errors import AppManifestError, AppsRefusedError, Violation, refusal_lines
from osprey.apps.loader import ROOT_LOGIN, DeploymentApps, check_deployment
from osprey.deployment.compose_generator import TEMPLATE_FILENAME
from osprey.deployment.errors import DeploymentPreconditionError
from osprey.deployment.members import WORKSPACE_MEMBERS
from osprey.deployment.wheel_build import (
    DEPLOYMENT_PACKAGES_DIRNAME,
    DeploymentPackage,
    build_deployment_packages,
    is_secret_file,
)
from osprey.profiles.providers import (
    PACKAGED_CATALOG_FILENAME,
    PROVIDERS_FILENAME,
    load_provider_catalog,
)
from osprey.repo_layout import entry as root_entry
from osprey.repo_layout import image_excluded_rows, paths
from osprey.settings_sources import (
    KEYS_SECTION,
    PERSON_SKILLS_SECTION,
    SETTINGS_SOURCES_FILENAME,
    SETTINGS_SOURCES_SCHEMA,
    WATCHDOGS_OFF_SECTION,
)
from osprey.utils.config_writer import (
    config_edit_session,
    flush_config_edits,
    load_config_document,
    save_config_document,
)
from osprey.utils.workspace import (
    IMAGE_DIR_NAME,
    PROTECTED_PATHS_CONFIG_KEY,
    STATE_DIR_NAME,
    STATE_ZONE_DIRS,
)
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.logger import get_logger
from osprey_connectors.workspace import BUILD_DIR_NAME
from osprey_facility.errors import FacilityBuildWarning, FacilityError

from .build_environment import (
    _create_project_venv,
    _plan_project_venv,
    _resolve_osprey_spec,
    report_inner_call_keys,
    report_provider_credentials,
)
from .build_injectors import (
    _copy_service_templates,
    _declare_bundled_host_bindings,
    _inject_bluesky,
    _inject_bluesky_web,
    _inject_change_proposals,
    _inject_dispatch,
    _inject_gchat_bridge,
    _inject_limits_database,
    _inject_live_switches,
    _inject_model_solver,
    _inject_nextcloud_bridge,
    _inject_optimizer,
    _inject_optimizer_web,
    _inject_profile_services,
    _inject_server_fleet,
    _inject_slack_bridge,
    _inject_teams_bridge,
    _inject_va,
    _inject_va_archiver,
    graphdb_corpus_fill,
    project_app_login,
    project_app_services,
    write_app_configs,
)
from .build_lifecycle import (
    _SHELL_METACHARACTERS,
    _format_junit_summary,
    _run_lifecycle_phase,
)
from .build_limits_check import limits_database_errors
from .build_persistence import (
    FACILITY_RULE_RELPATH,
    _apply_config_overrides,
    _apply_conventions,
    _persist_artifact_server,
    _persist_mcp_servers,
    _register_convention_artifacts,
    _resolve_context_roster,
)
from .build_profile_presets import bundled_service_names, bundled_services_dir
from .precondition_refusal import render_precondition_refusal
from .repo_resolver import PROFILE_FILENAME, find_repo_root, repo_option
from .templates.claude_code import settings_draft_offered
from .templates.manager import TemplateManager
from .templates.manifest import SETTINGS_DRAFT_OFFERED_KEY

if TYPE_CHECKING:
    from osprey.apps.agents import AppAgent
    from osprey.apps.manifest import AppManifest
    from osprey.apps.rules import LoginSelection
    from osprey.deployment.engine_image import BoundEngines
    from osprey.deployment.web_terminals.render_groups import RenderGroup
    from osprey.facility.views.outputs import WrittenViews
    from osprey_facility.build import FacilityDocument
    from osprey_facility.engine_packages import EngineDeclaration
    from osprey_facility.roots import FacilityRoots

    from .build_profile_model import BuildProfile
    from .build_sources import ConfigProvenance
    from .profile_root import ProfileKind

logger = get_logger("build")


def _log_app_refusal(violations: Sequence[Violation]) -> None:
    """Log every application violation as ``osprey app check`` prints it, then the count."""
    *lines, count = refusal_lines(violations)
    for line in lines:
        logger.error("%s", line)
    logger.error("✗ %s", count)


def _report_fact(message: str) -> None:
    """Report ``message`` under this module's logger.

    The promotion contract lives in :func:`osprey.cli.output.report_fact`; this
    binds it to the build logger so call sites pass the line alone.

    Args:
        message: The finished line, built by the caller.
    """
    from . import output

    output.report_fact(logger, message)


__all__ = [
    "_SHELL_METACHARACTERS",
    "_apply_config_overrides",
    "_apply_conventions",
    "_copy_service_templates",
    "_create_project_venv",
    "_format_junit_summary",
    "_inject_bluesky",
    "_inject_bluesky_web",
    "_inject_change_proposals",
    "_inject_live_switches",
    "_inject_dispatch",
    "_inject_gchat_bridge",
    "_inject_limits_database",
    "_inject_nextcloud_bridge",
    "_inject_optimizer",
    "_inject_optimizer_web",
    "_inject_profile_services",
    "_inject_slack_bridge",
    "_inject_teams_bridge",
    "_inject_va",
    "_inject_va_archiver",
    "_persist_artifact_server",
    "_persist_mcp_servers",
    "_plan_project_venv",
    "_register_convention_artifacts",
    "_resolve_context_roster",
    "_resolve_osprey_spec",
    "_run_lifecycle_phase",
    "build",
    "bundled_services_dir",
    "report_provider_credentials",
]


# ---------------------------------------------------------------------------
# Four-zone repo build: the atomic render
# ---------------------------------------------------------------------------

#: Staging root, inside the output zone it replaces. Inside rather than beside
#: it so a half-written render is obviously part of the zone that owns it, and
#: so ``build/`` remains the only directory a repo's ``.gitignore`` has to name.
_STAGE_DIRNAME = ".tmp"

#: Repo-root entries that are NOT source, and so never enter a container image
#: by their fixed name: the deployment-root rows flagged ``image_excluded``
#: (:mod:`osprey.repo_layout`) — the two derived zones, git's own directory and
#: the merged compose document a deploy writes at the root. This is the
#: ``.gitignore`` the emitted repo ships, said in Python — a container gets what
#: a fresh clone gets. It is matched against the names at the root, which
#: :func:`osprey.repo_layout.check_layout` holds by refusing a nested path on such
#: a row. Every ``.env`` variant, the repo's Claude Code files and its
#: ``.dockerignore`` are left out by :func:`_stage_source_zone`'s other clauses.
_NON_SOURCE_ROOT_ENTRIES: frozenset[str] = frozenset(paths(image_excluded_rows()))

#: The interpreter every OSPREY process inside a container image is launched
#: with — MCP servers, framework hooks, and the registry's
#: ``{current_python_env}`` substitution alike.
#:
#: Pinned rather than derived because the render happens HERE and the
#: interpreter exists THERE: the derivation
#: (:func:`~osprey.cli.templates.claude_code._derive_runtime_interpreter`) can
#: only answer from the filesystem it is standing on, and for a ``--runtime-root``
#: render its honest answer is this machine's — a path no container has, which
#: leaves every server and every hook in the image unable to start. Its value is
#: the interpreter of ``templates/project/Dockerfile.j2``'s
#: ``FROM ${OSPREY_BASE_REGISTRY}/library/python:<IMAGE_PYTHON>-slim`` base,
#: which the official python images install at ``/usr/local/bin/python``; the
#: version is
#: :data:`osprey.deployment.image_facts.IMAGE_PYTHON`. The coupling to that base
#: image is pinned by a test, so a base change cannot silently invalidate this
#: constant.
_CONTAINER_INTERPRETER = "/usr/local/bin/python"

#: The two directories the swap renames through, in the STATE zone. They live
#: under ``var/`` — already git-ignored and on the same filesystem as
#: ``build/`` — so a swap interrupted between two renames leaves nothing in
#: ``git status`` and nothing that a later rename could cross a device boundary
#: to reach.
_INCOMING_DIRNAME = ".osprey-build-incoming"
_OUTGOING_DIRNAME = ".osprey-build-outgoing"

#: The errnos that mean "the filesystem will not let go of this yet", as opposed
#: to "this code is wrong about the path". ENOTEMPTY is what a directory reports
#: once a sweep has taken everything it could and an NFS ``.nfs*`` sillyrename
#: is all that is left; EBUSY is the same story for a mount or an open file;
#: EACCES/EPERM is a subtree written by another user, which for a deployment
#: repo is usually a container that ran as root. Every one of them can clear on
#: its own — the client drops its reference, the mount goes — so they are worth
#: one retry. Anything else is re-raised.
_LEFTOVER_ERRNOS: frozenset[int] = frozenset(
    {errno.ENOTEMPTY, errno.EBUSY, errno.EACCES, errno.EPERM}
)

#: How long to wait before the single retry. Long enough for an NFS client to
#: release a sillyrenamed file, short enough that a build nobody can fix anyway
#: still fails promptly.
_LEFTOVER_RETRY_SECONDS = 1.0

#: Marks a leftover that could not be deleted and was renamed out of the way
#: instead. Carries a unique suffix, because a second stuck build must not
#: collide with the first one's rescue.
_HELD_ASIDE_SUFFIX = ".undeletable"

#: The STATE zone a build guarantees exists — created empty, and otherwise the
#: agent's to write, not the build's. Imported from the conventions module that
#: owns the zone layout rather than spelled again: ``osprey init`` emits the
#: same pair, and a build that recreated a DIFFERENT pair would make a reset
#: repo and a fresh clone stop looking alike.
_STATE_DIRS: tuple[str, ...] = STATE_ZONE_DIRS

#: Where the outgoing render's Claude Code artifacts are snapshotted before the
#: swap replaces them — the durable zone, so the snapshot survives the wipe it
#: exists to protect against.
_BACKUP_RELDIR = f"{STATE_DIR_NAME}/agent_data/backup"

#: The rendered files a Claude Code regeneration owns, relative to the render
#: root. Snapshotted before an overwrite that would change them.
_CLAUDE_ARTIFACT_ROOTS: tuple[str, ...] = (".claude", ".mcp.json", "CLAUDE.md")


class _RenderZones(NamedTuple):
    """The four paths one atomic render moves between.

    Named as a group because the swap's correctness is a property of the
    *sequence* of renames between them, and a helper holding three of the four
    could not state that property.
    """

    repo_root: Path
    """The deployment repo — the directory holding ``profile.yml``."""

    build_dir: Path
    """The OUTPUT zone, ``<repo>/build``. What the swap replaces."""

    stage: Path
    """Where this render is written: ``<repo>/build/.tmp/<project_name>``.

    One level below the staging root because
    :meth:`~osprey.cli.templates.manager.TemplateManager.create_project`
    renders into ``<output_dir>/<project_name>`` — so the staging root is the
    output directory and the deployment name is the leaf, exactly as it is for
    every other render.
    """

    incoming: Path
    """``<repo>/var/.osprey-build-incoming`` — the completed render, mid-swap."""

    outgoing: Path
    """``<repo>/var/.osprey-build-outgoing`` — the replaced render, mid-swap."""

    @property
    def stage_root(self) -> Path:
        """The staging root, ``<repo>/build/.tmp`` — removed with the old build."""
        return self.stage.parent


def _render_zones(repo_root: Path, project_name: str) -> _RenderZones:
    """The paths one ``osprey build`` of *repo_root* moves between.

    Args:
        repo_root: The deployment repo.
        project_name: The profile's ``project_name:`` — the staged render's
            leaf, as it is every render's.
    """
    build_dir = repo_root / BUILD_DIR_NAME
    return _RenderZones(
        repo_root=repo_root,
        build_dir=build_dir,
        stage=build_dir / _STAGE_DIRNAME / project_name,
        incoming=repo_root / STATE_DIR_NAME / _INCOMING_DIRNAME,
        outgoing=repo_root / STATE_DIR_NAME / _OUTGOING_DIRNAME,
    )


def _profile_project_name(project_name: str | None, repo_root: Path) -> str:
    """The deployment's name, as the merged profile states it, or a refusal.

    No fallback: a name the build derived from the checkout would differ
    between two clones of one deployment, which is the failure a tracked name
    exists to prevent. The refusal proposes the folder name, normalized the way
    compose normalized it when it named this checkout's volumes, so adding the
    printed line keeps every existing volume under the name it already has.

    Args:
        project_name: The merged profile's ``project_name:``, or ``None``.
        repo_root: The deployment repo, whose folder name the remedy proposes.

    Raises:
        BuildProfileError: When the profile states no ``project_name``.
    """
    if project_name:
        return project_name
    from osprey.deployment.compose_generator import _normalize_compose_name

    proposed = _normalize_compose_name(repo_root.name) or "my-deployment"
    raise BuildProfileError(
        f"{PROFILE_FILENAME} states no project_name. It names this deployment's compose "
        f"project, volumes, images and renders on every host. Add this line at the "
        f"top level of {PROFILE_FILENAME}, beside `name:`:\n\n"
        f"    project_name: {proposed}\n\n"
        f"That is the name this checkout has been deploying under, so existing volumes keep "
        f"their names."
    )


def _ensure_state_zone(repo_root: Path) -> None:
    """Create the ``var/`` skeleton when it is absent (idempotent).

    A build is the first command a fresh clone runs, and a clone carries no
    git-ignored directory: ``var/agent_data`` has to exist before anything
    writes into it. Creating it here rather than at ``up``
    keeps a cloned repo and an ``osprey init``-ed one identical from the first
    command either one runs.

    Existing content is left exactly as it is — this is the one directory a
    build must never touch, and ``mkdir -p`` is the whole operation.
    """
    for relative in _STATE_DIRS:
        (repo_root / relative).mkdir(parents=True, exist_ok=True)


def _is_leftover_stuck(error: OSError) -> bool:
    """Whether *error* is the filesystem holding on, rather than a wrong path.

    NFS reports its sillyrenamed files by name rather than by errno on some
    clients, so the message is checked too.
    """
    return error.errno in _LEFTOVER_ERRNOS or "nfs" in str(error).lower()


def _clear_leftover(path: Path, *, aside_root: Path) -> None:
    """Free the name *path* occupies — by deleting it, or by moving it aside.

    Every caller is about to ``rename`` something onto this path, and
    ``rename(2)`` onto a non-empty directory fails. So the name has to end up
    free, and "we tried to delete it" is not the same thing: the failure mode
    this replaces was a swallowed ``rmtree`` whose leftover surfaced as a bare
    ENOTEMPTY from a rename several hundred lines away, on this build and on
    every build after it, with nothing in the message about which path or why.

    Three attempts at freeing the name, in order:

    1. Delete it. The overwhelmingly common case, and the only one with no
       trace left behind.
    2. Delete it again, after :data:`_LEFTOVER_RETRY_SECONDS`, if it is still
       standing — for one of the reasons in :data:`_LEFTOVER_ERRNOS`, which are
       the ones that clear on their own, or for no stated reason at all. Any
       other ``OSError`` is this code being wrong about the path, and is
       re-raised untouched.
    3. Rename it aside, under *aside_root*, with a unique suffix. The tree is
       still on disk and still undeletable, but it is no longer in the way, so
       the build proceeds and the operator is told where it went.

    Only if the rename aside fails too does the caller fail — and then with the
    path, the reason it could not be deleted, and the reason it could not be
    moved, all named.

    :param path: The file or directory to clear. Absent is success.
    :param aside_root: Where an undeletable tree is parked. Must be on the same
        filesystem as *path*, since step 3 is a rename; both callers pass a
        directory inside the same repo.
    :raises click.ClickException: When the name could not be freed at all.
    """
    reason: OSError | None = None
    for attempt in (1, 2):
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            elif path.exists() or path.is_symlink():
                path.unlink()
        except FileNotFoundError:
            pass
        except OSError as error:
            if not _is_leftover_stuck(error):
                raise
            reason = error
        # The gone-ness is checked rather than inferred from a call that
        # returned: what the name looks like now is the whole question, and a
        # removal that reports success over a tree that is still standing is
        # exactly the silence this function replaces.
        if not path.exists() and not path.is_symlink():
            return
        if attempt == 1:
            time.sleep(_LEFTOVER_RETRY_SECONDS)

    detail = reason if reason is not None else "it is still there afterwards"
    aside = aside_root / f"{path.name}{_HELD_ASIDE_SUFFIX}.{uuid4().hex[:8]}"
    try:
        aside_root.mkdir(parents=True, exist_ok=True)
        os.replace(path, aside)
    except OSError as error:
        raise click.ClickException(
            f"Could not clear {path}: {detail}\n"
            f"Nor move it aside to {aside}: {error}\n"
            "Remove that path yourself — as its owner, or once whatever holds "
            "it open has stopped — and run the command again."
        ) from error

    logger.warning("  Could not delete %s (%s)", path, detail)
    logger.warning("  Moved it aside to %s — delete it when you can", aside)


def _repair_interrupted_swap(zones: _RenderZones) -> None:
    """Restore a ``build/`` left missing by an interrupted swap, then clean up.

    :func:`_swap_in_render` has one window — between two consecutive renames,
    with no I/O in between — where ``build/`` does not exist while both the old
    and the new render sit under ``var/``. A process killed exactly there would
    otherwise leave a repo with no output zone at all and two unexplained
    directories beside it.

    The rule is one sentence: **``build/`` wins when it exists; otherwise the
    incoming render, then the outgoing one.** A build that did not report
    success never happened, so an incoming render found *beside* a present
    ``build/`` is discarded rather than adopted — the last render an operator
    was told about is the one they keep.

    The sweep afterwards is what makes the repair self-healing rather than
    self-defeating. Each of the three names it clears is a name the NEXT
    :func:`_swap_in_render` renames onto, so a leftover left standing does not
    stay quiet — it fails that rename with a bare ENOTEMPTY, and keeps failing
    it forever. :func:`_clear_leftover` therefore frees each name or says why
    it could not.
    """
    if not zones.build_dir.exists():
        for candidate in (zones.incoming, zones.outgoing):
            if candidate.is_dir():
                logger.warning("  Recovering build/ from an interrupted build (%s)", candidate.name)
                os.replace(candidate, zones.build_dir)
                break

    # Parked in the STATE zone rather than beside each leftover: `var/` is
    # git-ignored, is on the same filesystem as all three, and is the one of
    # the four zones a build never rewrites — so a tree parked there survives
    # the swap that is about to replace `build/` instead of riding along inside
    # it and coming back as the next build's leftover.
    aside_root = zones.repo_root / STATE_DIR_NAME
    for leftover in (zones.incoming, zones.outgoing, zones.stage_root):
        _clear_leftover(leftover, aside_root=aside_root)


def _swap_in_render(zones: _RenderZones) -> None:
    """Replace ``build/`` with the completed render, by rename only.

    The sequence, and what a process killed at each point leaves behind:

    ==== ================================== =========================================
    Step Operation                          State if killed immediately after
    ==== ================================== =========================================
    0    (the whole render, into ``.tmp``)  ``build/`` is the previous render, intact
    1    ``build/.venv`` -> ``stage/.venv`` ``build/`` intact, minus its venv
    2    ``stage``       -> ``incoming``    ``build/`` intact (still the old render)
    3    ``build``       -> ``outgoing``    **no ``build/``** — repaired on next build
    4    ``incoming``    -> ``build``       ``build/`` is the new render; junk in var/
    5    remove ``outgoing``                done
    ==== ================================== =========================================

    Step 0 is where every realistic failure happens: it is the whole render,
    seconds to minutes of work, and it cannot touch ``build/`` because it writes
    somewhere else entirely. Steps 1-4 are four ``rename(2)`` calls with nothing
    between them, all within one repo and therefore one filesystem, so each is
    atomic and the whole sequence is over in microseconds. Only step 3 leaves no
    ``build/``, and :func:`_repair_interrupted_swap` restores it from
    ``incoming`` at the start of the next build.

    The paths in :data:`_CARRIED_ACROSS_SWAP` move into the staged tree the same
    way (step 1), so a running stack's bind mounts keep resolving: they are
    written by ``osprey up`` and the roster verbs rather than by the build, so
    the render never contains them, and a swap that only brought the render
    across would delete what nginx is serving until the next start.

    The venv moves *into* the staged tree (step 1) rather than being rendered
    there, because a virtual environment is the one artifact that records its
    own absolute location — in the shebang of every console script, in
    ``activate``'s ``VIRTUAL_ENV``. It is therefore created at the path it will
    be used from, ``build/.venv``, transits the swap with everything else, and
    lands back at exactly that path. A venv rendered in the staging directory
    would arrive at its destination quietly broken.
    """
    venv = zones.build_dir / ".venv"
    if venv.is_dir():
        os.replace(venv, zones.stage / ".venv")
    for name in _CARRIED_ACROSS_SWAP:
        served = zones.build_dir / name
        if served.exists() and not (zones.stage / name).exists():
            os.replace(served, zones.stage / name)
    os.replace(zones.stage, zones.incoming)
    os.replace(zones.build_dir, zones.outgoing)
    os.replace(zones.incoming, zones.build_dir)
    shutil.rmtree(zones.outgoing, ignore_errors=True)


#: Paths under ``build/`` that a running stack bind-mounts but the build does
#: not render: ``osprey up`` and the roster verbs write the web-terminal compose
#: file and the nginx config, landing page and secret templates there. The swap
#: carries them into the new ``build/`` by rename, so the files the containers
#: serve from are the same inodes before and after, and never absent.
_CARRIED_ACROSS_SWAP: tuple[str, ...] = ("nginx", "docker-compose.web.yml")


#: Runtime-state directories a renderer must never leave inside the tree it is
#: rendering — the two spellings of "agent data anchored on the render root",
#: from the layout where a project directory WAS its own runtime root. Under
#: the four-zone layout the durable location is ``<repo>/var/agent_data``,
#: created by :func:`_ensure_state_zone` before the render and never touched by
#: it, so either of these appearing under a render is state the next
#: ``osprey build`` would discard along with the rest of ``build/``.
_STAGE_RUNTIME_STATE: tuple[str, ...] = ("_agent_data", f"{STATE_DIR_NAME}/agent_data")


def _prune_runtime_state_from_stage(zones: _RenderZones, *, renders: Sequence[Path] = ()) -> None:
    """Drop runtime-state directories a render wrote into the staged tree.

    ``build/`` is output: 100% derived, wiped and re-rendered by every build.
    Nothing durable may live there, and ``rm -rf build/`` losing nothing is the
    property the whole zone layout rests on.

    No renderer writes agent data into its own render, so on a correct build
    this finds nothing and removes nothing. It is kept as the invariant's
    enforcement point rather than dropped as dead code, because the failure it
    prevents is silent in both directions: a
    renderer that starts writing state under the tree it is rendering neither
    fails nor logs, and the state it wrote is deleted at the next build with
    nothing to say it existed. Stating the rule once, in the one place that owns
    the staged tree, is cheaper than re-auditing every renderer whenever one
    gains a ``mkdir``.

    Runs before the swap, so ``build/`` is never published with the directories
    in it. Best-effort: a directory that cannot be removed is a cosmetic wart,
    never a reason to fail a render that otherwise succeeded.

    Args:
        zones: The render's paths.
        renders: Every render root this build produced, the staged tree
            included. A render project is rendered by the same three producers
            and so grows the same directories one level deeper; passing the
            roots rather than walking the tree keeps the rule "each render's own
            top-level runtime state" rather than "anything anywhere that looks
            like it".
    """
    for render in renders or (zones.stage,):
        for relative in _STAGE_RUNTIME_STATE:
            target = render / relative
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
        # `var/` itself only existed to hold agent_data; leave it only if the
        # render put something else there.
        state = render / STATE_DIR_NAME
        if state.is_dir() and not any(state.iterdir()):
            state.rmdir()


def _report_panels_not_served(stage: Path, renders: Sequence[Path]) -> None:
    """Print one warning per panel in a staged render the web terminal will not serve.

    Run after the lifecycle phases, because a ``post_build`` step is what writes
    ``panels/`` into a render, and before the swap, on the tree the server will
    scan. Advisory: the build does not stop for it.

    Args:
        stage: The staged deployment render, shown as ``build/``.
        renders: The staged login renders, each a directory of ``stage``.
    """
    from osprey.deployment.web_terminals.lint import panels_not_served

    from . import output

    shown = [(stage, BUILD_DIR_NAME)] + [
        (render, f"{BUILD_DIR_NAME}/{render.name}") for render in renders
    ]
    for render, shown_as in shown:
        for finding in panels_not_served(render, shown_as=shown_as):
            output.note(f"⚠ [{finding.code}] {finding.message}")


def _backup_outgoing_claude_artifacts(zones: _RenderZones) -> Path | None:
    """Snapshot the outgoing render's Claude Code artifacts that are about to change.

    ``build/`` is disposable and not a place to edit anything — ``osprey
    scaffold claim`` is how a file becomes source — but an operator can still
    edit a rendered hook or agent by mistake, and a snapshot that lets them get
    it back costs nothing.

    Only files that actually differ are copied, so a rebuild that changes
    nothing leaves no backup directory. Best-effort throughout: this protects
    against a mistake, and must never itself become one that fails a build.

    Returns:
        The backup directory, or ``None`` when nothing differed.
    """
    from datetime import UTC, datetime

    try:
        changed: list[Path] = []
        for entry in _CLAUDE_ARTIFACT_ROOTS:
            source = zones.build_dir / entry
            if source.is_file():
                candidates = [source]
            elif source.is_dir():
                candidates = [path for path in source.rglob("*") if path.is_file()]
            else:
                continue
            for path in candidates:
                relative = path.relative_to(zones.build_dir)
                incoming = zones.stage / relative
                if not incoming.is_file() or incoming.read_bytes() != path.read_bytes():
                    changed.append(path)
        if not changed:
            return None

        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        backup_dir = zones.repo_root / _BACKUP_RELDIR / f"claude-code-{stamp}"
        for path in changed:
            destination = backup_dir / path.relative_to(zones.build_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        return backup_dir
    except OSError as exc:
        logger.debug("Claude Code backup skipped: %s", exc)
        return None


def _stamp_repo_manifest(
    render_dir: Path, repo_root: Path, profile_path: Path, *, key_digests: bool
) -> None:
    """Add the drift check's per-key commentary to a render's manifest.

    ``reproducible_command`` is deliberately not rewritten here.
    :data:`~osprey.cli.templates.manifest.REPO_REPRODUCIBLE_COMMAND` is written
    directly, so the manifest arrives here already correct — generating a wrong
    answer and patching it afterwards would leave every manifest written by any
    other path carrying the wrong one.

    The drift fingerprint's per-key digests are added to the DEPLOYMENT's
    manifest only. The fingerprint itself — ``creation.preset_hash``, a
    :func:`~osprey.cli.build_profile.compute_profile_hash` of the resolved
    profile, the file material it names, and the host overlay ``.env.variant``
    selects — is stamped by the manifest generator on every render, and on
    ``build/.osprey-manifest.json`` it is the *only* thing the drift verdict
    reads. The variant is read off the profile's own directory by the hash, not
    passed in from here: this build already resolved a selection, and a second
    resolution at the stamp could disagree with the one ``osprey up`` makes,
    which is precisely how a build goes stale without anyone noticing. What is added here is commentary on
    it: the per-top-level-key digests that let
    :func:`osprey.deployment.staleness.check_drift` name which part of
    ``profile.yml`` moved when it refuses to start a stale build. Deliberately
    not a second hash mechanism — nothing decides drift by reading these — which
    is exactly why a render does not get them: the drift gate reads one
    manifest per repo, the deployment's, and the layers are already
    folded into ITS fingerprint
    (:func:`~osprey.cli.build_profile_merge.profile_inputs`). A second
    set of digests under each render would be a fingerprint nothing consults.

    Args:
        render_dir: The rendered project whose manifest is rewritten. For the
            deployment this is the staged tree that becomes ``build/``.
        repo_root: The deployment repo, consulted only for the manifest's
            filename — read off the one function that knows it rather than
            spelled a second time here.
        profile_path: The profile this render came from.
        key_digests: Whether to add the drift check's per-key commentary.
    """
    from osprey.deployment import staleness

    if not key_digests:
        return

    fingerprint = staleness.profile_fingerprint(profile_path)
    if fingerprint is None or not fingerprint.key_digests:
        return

    manifest_path = render_dir / staleness.build_manifest_path(repo_root).name
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.debug("Manifest fingerprint detail skipped: %s", exc)
        return

    creation = manifest.setdefault("creation", {})
    creation[staleness.KEY_DIGESTS_MANIFEST_KEY] = fingerprint.key_digests
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# The network axis, checked against what was actually rendered
# ---------------------------------------------------------------------------

#: The attachment that takes a service OFF the project network and onto the
#: host's own namespace. Spelled here because the schema exports the vocabulary
#: (:data:`~osprey.cli.build_profile_schema.VALID_NETWORK_MODES`) and its
#: DEFAULT, not the non-default member; the test suite pins this value against
#: that vocabulary so a change there cannot leave these checks reading a mode
#: nothing renders.
_HOST_NETWORK = "host"

#: The variables a co-deployed consumer of the dispatch pair is rendered with to
#: reach it. Both are written on an ASSUMPTION about the pair's network — the
#: compose DNS name when the consumer is on the project network, the host's
#: loopback and the pair's own ports when it is not — and neither template can
#: check that assumption, because the pair's mode is not the consumer's to read
#: at render time. :func:`_dispatch_parity_errors` is where it is checked, which
#: is why the contract is named here rather than inferred: a rewritten address
#: no longer carries the pair's name, so there is nothing left in the VALUE to
#: recognize it by.
_DISPATCH_PAIR_ADDRESS_VARS = ("DISPATCHER_URL", "WORKER_URL")


class _RenderedService(NamedTuple):
    """One container stanza as this build rendered it.

    The checks below reason about what came OUT of the templates rather than
    what went in, which is the whole point of running them after the render: a
    ``network:`` key that no template reads produces a config that says ``host``
    and a compose file that says otherwise, and only the rendered side knows.
    """

    compose_name: str
    """The compose service key — and so the DNS name it answers to on the
    project network. Under ``network_mode: host`` it answers to nothing."""

    config_key: str | None
    """The ``services.<key>`` block this stanza was rendered from, or ``None``
    for a stanza no declared service accounts for (the top-level file's own
    contents, or a facility template that renders more than its own service)."""

    on_host: bool
    """Whether the rendered stanza declares ``network_mode: host``."""

    environment: dict[str, str]
    """The rendered ``environment:`` block, both compose spellings normalized
    to a mapping of strings."""

    compose_file: str
    """Path of the rendered file this stanza came from, for the error text."""


def _mapping(value: Any) -> dict[str, Any]:
    """*value* when it is a mapping, an empty one otherwise.

    The config these checks read is loaded from YAML a person edits, so any
    block they describe may arrive as something else entirely. A check is not
    the place to report that — the consumer of the key will, in its own words —
    but it must not crash the build on the way past.
    """
    return value if isinstance(value, dict) else {}


def _service_network_mode(service_block: Any) -> str:
    """The network attachment one rendered ``services.<name>`` block declares.

    Read through the schema's own accessor rather than by reaching for the key,
    so the default lives in exactly one place and this module never spells the
    default mode.
    """
    from .build_profile_schema import ServiceDef

    return ServiceDef(template="", config=_mapping(service_block)).network_mode()


def _compose_service_environment(service: dict[str, Any]) -> dict[str, str]:
    """The rendered ``environment:`` of one compose service, as a mapping.

    Compose accepts both the mapping form and the ``- KEY=value`` list form;
    a facility template may use either, and a check that understood only one
    would pass a service it never actually read.
    """
    declared = service.get("environment")
    if isinstance(declared, dict):
        return {str(key): "" if value is None else str(value) for key, value in declared.items()}
    if isinstance(declared, list):
        pairs = {}
        for entry in declared:
            key, separator, value = str(entry).partition("=")
            pairs[key] = value if separator else ""
        return pairs
    return {}


def _rendered_compose_path(build_dir: str, service_path: str) -> str:
    """Where the render put one service's compose file, resolved.

    Mirrors :func:`~osprey.deployment.compose_generator.setup_build_dir`'s own
    derivation (the service's template directory, taken relative to the working
    directory, under the output base) rather than assuming the directory is
    named after the service — a facility declares its own ``path``, and the two
    need not agree.
    """
    source_dir = os.path.relpath(service_path, os.getcwd())
    return os.path.realpath(os.path.join(build_dir, source_dir, "docker-compose.yml"))


def _index_rendered_services(
    config: dict[str, Any], compose_files: Sequence[str]
) -> list[_RenderedService]:
    """Read every rendered compose file back into one list of stanzas.

    Parsed rather than pattern-matched: the checks ask which services are on
    the host namespace and what addresses they were handed, and both answers are
    structure, not text.

    A file that will not parse is skipped with a debug line. It was written by
    this same render seconds ago, so an unreadable one is a rendering failure —
    which the compose invocation reports in full, naming the file and the line.
    Translating it here would only put a network-axis heading on it.
    """
    import yaml

    from osprey_connectors import yaml_loader

    owners = {}
    build_dir = str(config.get("build_dir", "./build"))
    for name, block in _mapping(config.get("services")).items():
        if isinstance(block, dict) and block.get("path"):
            owners[_rendered_compose_path(build_dir, str(block["path"]))] = str(name)

    indexed: list[_RenderedService] = []
    for path in compose_files:
        try:
            document = yaml_loader.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            logger.debug("Network checks skipped %s: %s", path, exc)
            continue
        if not isinstance(document, dict):
            continue
        owner = owners.get(os.path.realpath(path))
        for compose_name, service in _mapping(document.get("services")).items():
            if not isinstance(service, dict):
                continue
            indexed.append(
                _RenderedService(
                    compose_name=str(compose_name),
                    config_key=owner,
                    on_host=service.get("network_mode") == _HOST_NETWORK,
                    environment=_compose_service_environment(service),
                    compose_file=str(path),
                )
            )
    return indexed


def _service_label(service: _RenderedService) -> str:
    """How an error names one rendered service to the operator.

    Its ``services.<key>`` spelling when the build knows which declaration
    produced it — that is the line the remedy is applied to — and the compose
    service key otherwise.
    """
    if service.config_key:
        return f"services.{service.config_key}"
    return f"the compose service '{service.compose_name}'"


def _network_remedy_key(config_key: str | None, compose_name: str) -> str:
    """The config key that moves one service onto the host network.

    The dispatcher and its workers share ONE knob: a directly-authored
    ``services.<half>.network`` is rejected by profile validation, so naming it
    as the remedy would send the operator into a second error.
    """
    from .build_profile_model import DISPATCH_PAIR_SERVICES

    if config_key in DISPATCH_PAIR_SERVICES:
        return "dispatch.network"
    return f"services.{config_key or compose_name}.network"


def _names_service(value: str, dns_name: str) -> bool:
    """Whether one rendered env value addresses *dns_name*.

    Matched as an address rather than as a substring: the name must start the
    value or follow something that is not part of a name (never a path
    separator, except the ``//`` that opens a URL authority), and must be
    followed by a port, a path, or the end of the value. So
    ``http://event-dispatcher:10010``, ``event-dispatcher:10010`` and a bare
    ``event-dispatcher`` all count, while ``/app/event-dispatcher`` and
    ``event-dispatcher-external`` do not.
    """
    import re

    pattern = rf"(?:(?<=//)|(?<![A-Za-z0-9_.\-/])){re.escape(dns_name)}(?=[:/]|$)"
    return re.search(pattern, value) is not None


def _inert_axis_errors(config: dict[str, Any], indexed: Sequence[_RenderedService]) -> list[str]:
    """Services whose declared ``network: host`` no template acted on.

    The axis is only real where a template renders it. A service template that
    never adopted the shared macro silently keeps its ``networks:`` block, and
    the deployment comes up on the compose bridge while the profile — and every
    address the rest of the build derived from it — says host.
    """
    errors = []
    services = _mapping(config.get("services"))
    for name in [str(entry) for entry in (config.get("deployed_services") or [])]:
        block = services.get(name)
        if _service_network_mode(block) != _HOST_NETWORK:
            continue
        stranded = [
            service for service in indexed if service.config_key == name and not service.on_host
        ]
        if not stranded:
            continue
        template = os.path.join(
            str(_mapping(block).get("path") or f"./services/{name}"), TEMPLATE_FILENAME
        )
        errors.append(
            f"services.{name}.network is '{_HOST_NETWORK}', but the compose file this "
            f"build rendered for it declares no `network_mode: {_HOST_NETWORK}` "
            f"({', '.join(sorted({service.compose_file for service in stranded}))}). "
            f"The service's template does not render the network axis. In {template}, "
            'import the shared macro — {% import "services/_network_axis.j2" as net %} '
            "— and replace the service's `networks:` block with "
            f"{{{{- net.network(services.{name}) }}}}."
        )
    return errors


def _dispatch_parity_errors(
    indexed: Sequence[_RenderedService],
) -> tuple[list[str], set[str]]:
    """Co-deployed dispatch consumers that do not share the pair's network.

    The pair moves by ONE knob, and everything that talks to it has to move with
    it. Both of the addresses a consumer is rendered with
    (:data:`_DISPATCH_PAIR_ADDRESS_VARS`) are written for one side of the
    boundary or the other, and the template writing them cannot know which side
    the pair ended up on — so a consumer that disagrees with the pair is
    rendered with addresses that are wrong in a way no other check can see:

    * consumer on the bridge, pair on the host — the addresses are the pair's
      compose DNS names, and a host-network service has none;
    * consumer on the host, pair on the bridge — the addresses were rewritten
      onto the host's loopback and the pair's own ports, of which the pair
      publishes at most the dispatcher's.

    The second direction is invisible to :func:`_cross_network_errors`,
    precisely because the rewrite already happened: a ``localhost`` address
    carries nothing to recognize the pair by. This check reads the variable
    NAMES instead, which are osprey's own consumer contract.

    Returns:
        The errors, and the compose names of every consumer this check examined
        — the pairing :func:`_cross_network_errors` must then leave alone, so
        one topology mistake is reported once, in the words that name the knob.
    """
    from .build_profile_model import DISPATCH_PAIR_SERVICES

    pair = [service for service in indexed if service.config_key in DISPATCH_PAIR_SERVICES]
    if not pair:
        return [], set()

    pair_on_host = any(service.on_host for service in pair)
    pair_named = ", ".join(sorted({_service_label(service) for service in pair}))
    errors: list[str] = []
    examined: set[str] = set()
    for service in indexed:
        if service.config_key in DISPATCH_PAIR_SERVICES:
            continue
        addresses = {
            key: value
            for key, value in service.environment.items()
            if key in _DISPATCH_PAIR_ADDRESS_VARS and "${" not in value
        }
        if not addresses:
            continue
        examined.add(service.compose_name)
        if service.on_host == pair_on_host:
            continue
        rendered = ", ".join(f"{key} -> {value}" for key, value in sorted(addresses.items()))
        remedy = _network_remedy_key(service.config_key, service.compose_name)
        if pair_on_host:
            errors.append(
                f"{_service_label(service)} is a co-deployed consumer of the dispatch pair "
                f"({rendered}), but it stays on the compose bridge while {pair_named} run on "
                "the host network, where they have no compose DNS name — so those addresses "
                f"resolve to nothing. Put the consumer on the same network: set `{remedy}: "
                f"{_HOST_NETWORK}`."
            )
        else:
            errors.append(
                f"{_service_label(service)} runs on the host network while the co-deployed "
                f"{pair_named} stay on the compose bridge. The pair addresses it is rendered "
                f"with ({rendered}) are written for a host-side pair — from the host "
                "namespace they reach only what the pair publishes there, which is not the "
                "worker. Put the two on one network: set `dispatch.network: "
                f"{_HOST_NETWORK}` to move the pair onto the host as well, or drop "
                f"`{remedy}` so the consumer rejoins the compose network."
            )
    return errors, examined


def _cross_network_errors(
    indexed: Sequence[_RenderedService], dispatch_consumers: set[str]
) -> list[str]:
    """Addresses that cross the boundary between the host namespace and the bridge.

    A compose DNS name exists only for services on the project network, so any
    rendered address that names one from the other side of that boundary
    resolves to nothing — in both directions, and silently, at the first request
    rather than at boot.

    Osprey rewrites the addresses it emits itself onto ``localhost`` when it
    moves a service to the host namespace, which is exactly why matching on the
    DNS NAME is enough to leave those alone: a rewritten address no longer
    carries one. What is left is the two cases the build cannot fix for the
    operator — a consumer left behind on the bridge (whose target has no address
    at all to rewrite to) and a hand-authored address (which osprey does not
    rewrite by design) — so both fail the build with the remedy named.

    Args:
        indexed: Every stanza this build rendered.
        dispatch_consumers: Compose names :func:`_dispatch_parity_errors` has
            already answered for against the dispatch pair. Their addresses ARE
            the pair's compose DNS names when they disagree with it, so without
            this the same mistake would be reported twice — once naming the knob
            that fixes it, once naming the name that broke.
    """
    from .build_profile_model import DISPATCH_PAIR_SERVICES

    errors = []
    for service in indexed:
        for other in indexed:
            if other.compose_name == service.compose_name or other.on_host == service.on_host:
                continue
            if (
                service.compose_name in dispatch_consumers
                and other.config_key in DISPATCH_PAIR_SERVICES
            ):
                continue
            hits = {
                key: value
                for key, value in service.environment.items()
                if _names_service(value, other.compose_name)
            }
            if not hits:
                continue
            rendered = ", ".join(f"{key} -> {value}" for key, value in sorted(hits.items()))
            if service.on_host:
                remedy = _network_remedy_key(other.config_key, other.compose_name)
                errors.append(
                    f"{_service_label(service)} runs on the host network, but its rendered "
                    f"environment reaches {_service_label(other)} by its compose DNS name "
                    f"'{other.compose_name}' ({rendered}). A host-network container is not "
                    "on the compose network, so that name resolves to nothing there. Osprey "
                    "does not rewrite hand-authored addresses: either put both services on "
                    f"one network by setting `{remedy}: {_HOST_NETWORK}`, or point the "
                    "variable at an address that is reachable from the host namespace "
                    f"(the port {_service_label(other)} publishes on localhost)."
                )
            else:
                remedy = _network_remedy_key(service.config_key, service.compose_name)
                errors.append(
                    f"{_service_label(other)} runs on the host network, where it has no "
                    f"compose DNS name, but the co-deployed {_service_label(service)} stays "
                    f"on the compose bridge and is still rendered with its name "
                    f"'{other.compose_name}' ({rendered}) — an address that resolves to "
                    f"nothing. Move it onto the same network: set `{remedy}: "
                    f"{_HOST_NETWORK}`."
                )
    return errors


def _network_check_errors(config: dict[str, Any], compose_files: Sequence[str]) -> list[str]:
    """Everything wrong with the network axis of the render that just happened.

    Accumulated rather than raised one at a time, the way profile validation
    reports, so an operator who moved a stack onto the host network sees every
    consequence in one build instead of one per build.
    """
    indexed = _index_rendered_services(config, compose_files)
    parity_errors, dispatch_consumers = _dispatch_parity_errors(indexed)
    return [
        *_inert_axis_errors(config, indexed),
        *parity_errors,
        *_cross_network_errors(indexed, dispatch_consumers),
    ]


# ---------------------------------------------------------------------------
# A service must be real, checked against what is about to be rendered
# ---------------------------------------------------------------------------


def _service_existence_errors(config: Mapping[str, Any], render_root: Path) -> list[str]:
    """Every ``services.<name>`` block and ``deployed_services`` entry nothing can render.

    A service is real when OSPREY bundles a template under its name, or when its
    block's ``path`` names a directory holding a ``docker-compose.yml.j2`` in the
    render — where the injectors write the template of a second instance and of
    each lane service, and where the profile's own ``services/`` directory lands.
    A block of a bundled service passes by name whether or not it is deployed:
    an attached project describes the service it dials. A deployed entry also
    needs a block, which is where its ``path`` lives.

    Checked on the rendered config, after every injector and before the compose
    render, so the refusal is an ordinary build error in one place rather than
    the render's own ``RuntimeError`` for the first name it cannot find.

    Args:
        config: The rendered config.
        render_root: The directory the compose render resolves ``path`` against.

    Returns:
        One message per offending name; empty when every name is renderable.
    """
    raw_services = config.get("services")
    services = raw_services if isinstance(raw_services, Mapping) else {}
    raw_deployed = config.get("deployed_services")
    deployed = [str(name) for name in raw_deployed] if isinstance(raw_deployed, list) else []
    bundled = bundled_service_names()

    errors: list[str] = []
    seen: set[str] = set()
    for name in [*(str(key) for key in services), *deployed]:
        if name in seen:
            continue
        seen.add(name)
        block = services.get(name)
        if name in bundled:
            if name in deployed and not isinstance(block, Mapping):
                errors.append(
                    f"deployed_services names {name!r}, but the config has no "
                    f"services.{name} block to render it from. Add the block (its "
                    f"`path` is ./services/{name}) or drop the entry."
                )
            continue
        path = block.get("path") if isinstance(block, Mapping) else None
        if (
            isinstance(path, str)
            and path.strip()
            and (render_root / path / TEMPLATE_FILENAME).is_file()
        ):
            continue
        where = [
            *(["deployed_services"] if name in deployed else []),
            *([f"services.{name}"] if name in services else []),
        ]
        close = difflib.get_close_matches(name, sorted(bundled), n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        if isinstance(path, str) and path.strip():
            found = f"its path {path!r} holds no {TEMPLATE_FILENAME}"
        else:
            found = "it states no path"
        errors.append(
            f"{' and '.join(where)} name(s) the service {name!r}{hint}, which OSPREY "
            f"does not bundle, and {found}. Bundled services are: "
            f"{', '.join(sorted(bundled))}. A custom service needs services.{name}.path "
            f"naming a directory in the repo that holds its {TEMPLATE_FILENAME} "
            "(for example ./services/<name>, from the profile's services/ directory)."
        )
    return errors


def _render_compose_files(
    zones: _RenderZones,
    runtime_root: str | None = None,
    dev_mode: bool = False,
    declaration: EngineDeclaration | None = None,
) -> dict[str, Any] | None:
    """Render the deployment's compose files into the staged tree.

    Compose files are rendered in the same pass as everything else, because they
    are derived from the same ``config.yml``: emitting them a verb later would
    leave ``build/`` an incomplete description of the deployment. After the
    renders, because they read them: the bluesky_web sidecar's compose
    lists the secret of every user whose render's rendered ``config.yml``
    shows the BLUESKY tab, and what this pass writes is what ``osprey up``
    starts.

    The generator resolves its inputs relative to the working directory, which
    is what makes it stageable at all: run from the staged render, every service
    template it reads is the one this build just rendered.

    Its OUTPUT base is passed explicitly as the staging root, because the staged
    tree IS the future ``build/``. The staged ``config.yml`` says
    ``build_dir: ./build`` — correct for the deploy, which reads it from the
    repo root — and taking that value here would append a second ``build/`` to a
    directory that is already the output zone, landing every compose file at
    ``build/build/services/…``. Nothing would then resolve: the rendered files
    spell their own mounts against the repo root (``./build/services/<svc>/…``),
    which is where compose looks for them under the pinned
    ``--project-directory``. Rendered output and the service templates it is
    rendered FROM therefore share ``build/services/<svc>/`` and differ only by
    filename (``docker-compose.yml`` beside ``docker-compose.yml.j2``).

    Skipped under ``--runtime-root``. Compose generation is a *host-side* act:
    it resolves bind-mount sources against the config's ``project_root`` and
    pre-creates them, so that a container runtime does not create them itself
    as root-owned. ``--runtime-root`` deliberately makes that value a path on
    another machine, where pre-creating anything is at best phantom directories
    on this host and at worst — ``/app`` — a hard failure. The compose files for
    such a deployment are rendered by the build that runs on the host it
    deploys to.

    Args:
        zones: The render's paths.
        runtime_root: ``--runtime-root``, or ``None``.
        dev_mode: ``--dev`` — stage a wheel from the local checkout into each
            service build context and emit the ``OSPREY_DEV`` build arg, so the
            images run this checkout instead of the pinned release.
        declaration: The machine's engine declaration, staged into the VA build
            context by the same producer the engine image is built from;
            ``None`` stages nothing.

    Returns:
        The loaded config, for callers that need the deployment's identity;
        ``None`` when compose generation did not run.
    """
    if runtime_root:
        _report_fact(
            f"Compose files not rendered: --runtime-root points this build at {runtime_root}, "
            "and compose bind sources are resolved on the host that deploys it."
        )
        return None

    from osprey.deployment.compose_generator import (
        prepare_compose_files,
        stage_web_terminal_channel_snapshot,
    )

    staged_config = _rendered_config(zones.stage)
    unrenderable = _service_existence_errors(staged_config, zones.stage)
    if unrenderable:
        raise BuildProfileError("Profile validation failed:\n  " + "\n  ".join(unrenderable))

    previous = Path.cwd()
    os.chdir(zones.stage)
    try:
        # ``deployed_config_dir`` is passed explicitly for the same reason
        # ``output_root`` is, and is its mirror image: this render reads its
        # config from the staging ROOT, but the config it produces will be read
        # from ``build/`` once the swap lands. Derived from the config path it
        # would come out empty, and every path spelled against it would resolve
        # one directory too high at deploy time.
        # ``layer_root`` for the same reason again: the renders this
        # build has already written sit in the staged tree, and the catalog's
        # ``project_path`` (``build/<project_name>-<render>``) names where they will
        # be once the swap lands — the previous build's renders until then.
        config, compose_files = prepare_compose_files(
            str(zones.stage / "config.yml"),
            dev_mode=dev_mode,
            output_root=".",
            deployed_config_dir=BUILD_DIR_NAME,
            layer_root=str(zones.stage),
            declaration=declaration,
        )
        # The web terminals' copy of the channel catalog, staged once for the
        # whole roster at build/web_terminals/channels.json, from the same
        # config and the same working directory the services render just used,
        # so its addresses are the ones the bluesky_web sidecar serves. The web
        # render mounts it into each terminal only when it is there.
        stage_web_terminal_channel_snapshot(config, zones.stage)
        # Read back inside the chdir: every path involved — the rendered files,
        # the service directories the config names — is spelled relative to the
        # staged tree, which is what the render itself was rooted at.
        network_errors = _network_check_errors(config, compose_files)
        from osprey.deployment import run_once
        from osprey.deployment.container_lifecycle import merged_compose_services

        run_once_errors = run_once.declaration_errors(
            merged_compose_services([Path(path) for path in compose_files])
        )
    finally:
        os.chdir(previous)
    if network_errors:
        raise click.UsageError("Network axis check failed:\n  - " + "\n  - ".join(network_errors))
    if run_once_errors:
        raise click.UsageError(
            "Run-once declarations are refused:\n  - " + "\n  - ".join(run_once_errors)
        )
    # Not reported here: the render phase's `compose files` step fires the
    # moment this returns and says the same thing.
    logger.debug("Rendered %d compose file(s)", len(compose_files))
    return dict(config)


def _warn_if_deployment_running(config: dict[str, Any] | None, project_name: str) -> None:
    """Say that a fresh render does not reach containers that are already up.

    A build renders files; it never touches a running container. An operator
    who rebuilds while the stack is up would otherwise have every reason to
    believe the change is live, and find out at the worst possible moment that
    it is not.

    The running containers are read through the same ownership rule every
    verb uses, so a container another checkout created under this project
    name is reported as that checkout's, never as this deployment's: a build
    in a scratch clone must not claim that a colleague's running stack picks
    up its render.

    Best-effort: no container runtime, or a runtime that cannot be asked, means
    no warning rather than a failed build.
    """
    import functools

    try:
        from osprey.deployment.compose_generator import (
            repo_identity,
            resolve_project_name,
            resolve_repo_root,
        )
        from osprey.deployment.container_ownership import host_claim
        from osprey.deployment.reset import RuntimeProbe
        from osprey.deployment.runtime_helper import get_runtime_command, runtime_env

        project = resolve_project_name(config or {"project_name": project_name})
        probe = RuntimeProbe(
            get_runtime_command(config)[0],
            env=runtime_env(config, dict(os.environ)),
            run=functools.partial(subprocess.run, timeout=15),
        )
        claim = host_claim(
            project, repo_identity(resolve_repo_root(config)), probe=probe, include_stopped=False
        )
    except Exception as exc:  # a warning must never be the reason a build fails
        logger.debug("Running-container check skipped: %s", exc)
        return

    if claim.foreign:
        paths = sorted(
            {resource.recorded_path or "a path no label records" for resource in claim.foreign}
        )
        logger.warning(
            "  another checkout's deployment is running under the name %r: %s. "
            "This build does not reach it.",
            project,
            ", ".join(paths),
        )
    running = sorted(
        resource.name for resource in (*claim.containers.ours, *claim.containers.unidentified)
    )
    if running:
        logger.warning(
            "  %d container(s) of this deployment are running (%s). The new build "
            "takes effect at the next `osprey up` or `osprey restart`.",
            len(running),
            ", ".join(running),
        )


class _SharedRenderInputs(NamedTuple):
    """What every project one ``osprey build`` renders has in common.

    A repo with login files renders several projects — the deployment's own and one
    per delta — and the whole point of a render is that it differs from its host
    in the profile and in NOTHING ELSE. Everything that is a property of the
    build rather than of the profile therefore lives here and is passed to each
    render unchanged: the same repo root, the same interpreter, the same
    dependency list, the same ``--runtime-root``.
    """

    repo_root: Path
    """The deployment repo. Every render anchors its ``project_root`` here."""

    build_dir: Path
    """``<repo>/build`` — where the one project venv is, for every render."""

    runtime_root: str | None
    """``--runtime-root``, or ``None``."""

    project_deps: list[str]
    """The dependency list the venv install resolved, for the rendered Dockerfile."""

    skip_deps: bool
    """``--skip-deps``: no venv was created, so the interpreter is this one."""

    manager: TemplateManager
    """One template manager, so the template root is resolved once."""

    graph_indexes: dict[str, Path]
    """Graph search indexes this build has already written, by corpus digest.

    Deriving one parses the whole Turtle corpus with rdflib, which is seconds on
    a real facility, and every render pass of one build stages the same corpus:
    the deployment's own project, each layer, each container image copy.
    The first pass that needs an index builds it; every later pass whose corpus
    hashes the same copies the file it wrote.

    Keyed on the digest of the corpus TEXT
    (:func:`~osprey.services.graph_store.seeder.ttl_sha256`),
    which is the same number the index's ``meta`` row and the store's seed
    marker carry. A file key would not work: each render pass re-assembles the
    render's ``data/`` tree, so the staged corpus is a different file with a
    fresh mtime every time, and a stat key would miss on every pass. Hashing a
    few megabytes costs milliseconds, and the builder reads the text anyway.
    """

    graph_facts_reported: set[str]
    """Search-index facts this build has already stated, by their text.

    Every render pass resolves the same profile, so "no corpus to derive an
    index from" is one fact about the build rather than one per render. The
    first pass states it; later passes log it at DEBUG.
    """

    model_facts_reported: set[str]
    """Model warnings this build has already stated, by their text.

    Every render pass resolves the same provider, so an alias running the main
    model, or a configured id the provider does not list, is one fact about the
    build rather than one per render. A render that moves the provider says
    something different, so it still gets its own line.
    """

    facility: FacilityDocument
    """The facility file, built once from ``facility/`` before any render.

    Every render of one build copies the same profile ``facility/`` tree, so the
    file is a fact about the build: built once, identified by the sha256 of the
    tree, and written byte-equal at the root of every render.
    """

    facility_sha256: str
    """The sha256 of the ``facility/`` tree :attr:`facility` was built from."""

    facility_roots: FacilityRoots | None = None
    """Where the build read machine facts and the deployment's own content.

    Resolved once from the profile (``BuildProfile.resolved_facility_roots``)
    before any render, so every render reads the same two roots. ``None``
    means the single tree ``facility/`` playing both roles, as for every
    deployment without ``machine:``.
    """

    engines: BoundEngines | None = None
    """The declared engines this build bound, or ``None`` when none is declared.

    Bound once, around the facility build and every render, so each render
    writes the same engine record beside its facility file.
    """

    profile_overlays: tuple[Path, ...] = ()
    """Profile layers merged over EVERY profile this build resolves.

    The host-variant overlay (:mod:`~osprey.cli.variant_selection`), or empty
    when this host builds the tracked profile. It belongs here for the same
    reason ``--runtime-root`` does: it is a property of the build, not of a
    profile, so the deployment's render and each render's must see the same
    one. A variant that reached only the deployment would leave every render
    project — and every render image — rendered for a different host than the
    stack they ship in.
    """

    applications: DeploymentApps = DeploymentApps()
    """The applications the deployment runs and each render's selection of them,
    as :func:`osprey.apps.loader.check_deployment` found them before any write."""

    deployment_packages: tuple[DeploymentPackage, ...] = ()
    """The deployment's own packages, built once into the staged render's
    deployment-packages directory before the venv. Every image context carries
    a copy of that directory, and every rendered Dockerfile installs from it."""

    views_omitted_reported: set[str] | None = None
    """Facility views this build has already named as not written.

    Every render pass of a build asks the same views of the same profile, so an
    omitted view is one fact about the build rather than one per render. ``None``
    for a single render, which names each view it omits.
    """

    views_built_databases: dict[str, Path] | None = None
    """View databases this build has already written, by the sha256 of their source.

    Every render pass of a build writes the same view bytes from the same
    facility file, so a database derived from them is one artifact of the build
    rather than one per render: the first pass imports it and later passes copy
    it. ``None`` for a single render, which imports each one it writes.
    """

    views_written: WrittenViews | None = None
    """Facility views this build has already written, by what they were written from.

    Every render pass of a build writes the views of one facility file, and most
    passes agree on the few config keys a view reads, so the first pass writes a
    view and every later one that agrees copies its bytes: the pyAML view alone
    is a design lattice per model. ``None`` for a single render, which writes
    each view.
    """

    image_platform: str | None = None
    """The platform the root profile's ``images.platform`` states, or ``None``.

    Read once from the deployment's profile, never per render: every image of
    the deployment is built for one platform, and every rendered ``FROM`` names
    the one its wheels were judged against.
    """

    runtime_interpreter: str | None = None
    """The interpreter this render's artifacts launch with, when it is KNOWN
    rather than derivable.

    ``None`` for every render that runs on this machine: there the interpreter
    is derived from the filesystem — the project venv, else the generating
    process — which is the only answer that survives the project being moved or
    rebuilt. A render destined for a container image runs on a filesystem that
    is not here, so the derivation cannot see it and instead bakes THIS
    machine's ``.venv`` into every MCP server command and every framework hook.
    See :data:`_CONTAINER_INTERPRETER`.
    """

    host_config: Mapping[str, Any] | None = None
    """The deployment's own rendered ``config.yml``, once it has been rendered.

    What every attached render in this repo is told about the services the
    deployment runs (:func:`osprey.deployment.reach.project_attached_overrides`):
    the ports it publishes, the panel URLs its injectors derived. ``None``
    until the deployment's render is done — it is the first render of every
    build — and ``None`` throughout a build whose profile is itself attached,
    which has no host in this repo and is told its own profile rendered as a
    deployment instead (:func:`_template_host_config`).
    """

    container_runtime: str | None = None
    """The build's one container-runtime answer: ``docker``, ``podman``, or ``auto``
    when no runtime answered.

    Set from the deployment's own render, which is the one render that asks the
    host (:func:`_pin_rendered_container_runtime`); every later render of the
    build writes this answer. ``None`` for a render that belongs to no build,
    which asks the host nothing and writes nothing.
    """

    host_identity_said: set[str] | None = None
    """What this build has already said about the host identity it records, by text.

    The deployment is rendered twice, once for the host and once for its
    image, and both record the same identity: the first says how it was
    chosen, the second logs it at DEBUG. ``None`` says it every time.
    """

    staging_runs: bool = True
    """Whether this build runs its ``pre_build`` steps, which stage CANOPY.

    ``False`` under ``--skip-lifecycle``: nothing is staged, so the CANOPY
    panel leaves the deployment's render and every layer's alike
    (:func:`~osprey.cli.build_profile_canopy.without_unstaged_panel`).
    """

    logins: tuple[tuple[str, Path, str, Any], ...] | None = None
    """Every render group of the build, its tier file resolved once:
    ``(group, file, project, resolved)``.

    Resolved before the deployment's render, because the protected-path set is
    computed across the deployment and every tier file, and reused by each
    render that is made from one — every group of the file, host-side and its
    image copy — so all of them render what the set was computed from. ``None``
    for a render that belongs to no build; each render then resolves its tier
    file itself (:func:`_layer_render`).
    """

    persons: tuple[tuple[Path, str, Path, str, Any], ...] | None = None
    """Every accepted person file of the build, resolved once:
    ``(person file, render group, access level's login file, project,
    resolved)``. The group is the one the person's card is in: its application
    selection is the person's.

    Bound and judged, then resolved, with the logins and before any render
    (:func:`_persons`), so a refused person file fails the build before it
    writes anything. ``None`` for a render that belongs to no build, which
    renders no person.
    """

    protected_paths: tuple[str, ...] | None = None
    """The deployment's protected-path entries, written into every render.

    The union across the deployment's profile and each login
    (:func:`~osprey.cli.build_protected_paths.emit_protected_paths`), written
    under :data:`~osprey.utils.workspace.PROTECTED_PATHS_CONFIG_KEY` — an empty
    list when the profile names none. ``None`` for a render that belongs to no
    build, which writes no key: a set it did not compute would read as one the
    build vouches for.
    """


#: Parsed ``config.yml`` documents by (path, content digest); see
#: :func:`_rendered_config`. Cleared at the start of every ``osprey build``.
_rendered_config_cache: dict[tuple[str, bytes], dict[str, Any]] = {}


def _record_host_identity(
    render_dir: Path, rendered: dict[str, Any], *, said: set[str] | None = None
) -> bool:
    """Record ``deployment.host_identity`` in a render that states none.

    A session launched on the host sends its OTLP events to the record under
    one name and files its ledger under another unless both are told the same
    one. The name is
    fixed at build — the account building, unless the profile states one — so a
    repo built by one account and run by another still agrees with itself.
    Every deployment records it: the agent record is always deployed, and it
    reads the host's transcripts and spool under this name.

    The account's name is recorded as the identity derived from it
    (:func:`~osprey.agent_record.identities.derived_host_identity`), which is
    the name itself when it is already a lowercase one; the build says so when
    it is not. A derived name another login of the deployment already holds, or
    an account no identity can be derived from, is recorded as nothing: the
    build goes on, and the host launchers refuse until the profile states a
    name. A name the profile states is kept as written, and said when no host
    launch will accept it.

    Args:
        render_dir: The deployment's render.
        rendered: Its ``config.yml``.
        said: What this build has already said about the host identity
            (:attr:`_SharedRenderInputs.host_identity_said`); a line in it is
            logged at DEBUG instead of said again.

    Returns:
        Whether the render's ``config.yml`` was changed.
    """
    import getpass

    from osprey.agent_record.identities import derived_host_identity, host_identity
    from osprey.deployment.web_terminals.roster import USERNAME_CHARSET_RE
    from osprey.utils.config_writer import config_update_fields

    from . import output

    def say(summary: str, detail: str | None = None, remedy: str | None = None) -> None:
        if said is not None:
            if summary in said:
                logger.debug(summary)
                return
            said.add(summary)
        if remedy is None:
            output.note(summary)
        else:
            output.warn_fact(logger, summary, detail, remedy)

    shape = "lowercase letters and digits, then also '_' and '-'"
    stated = host_identity(rendered)
    if stated is not None:
        if not USERNAME_CHARSET_RE.fullmatch(stated):
            say(
                f"deployment.host_identity {stated!r} is not a usable host identity ({shape})",
                "osprey web, chat and query will refuse to start.",
                "State such a name in profile.yml and run `osprey build`",
            )
        return False
    try:
        account = getpass.getuser()
    except (KeyError, OSError):
        # A uid with no passwd entry has no name to record; host launches
        # then fall back to the ledger's own ladder.
        return False
    identity = derived_host_identity(account)
    if identity is None:
        say(
            f"Host sessions are not recorded: no host identity can be made from the login "
            f"{account!r}",
            f"A host identity is {shape}.",
            "State such a name as `deployment.host_identity` in profile.yml and run `osprey build`",
        )
        return False
    if identity != account:
        # Asked only of a name the build made: a login that is an identity as
        # it stands is refused where any other claimed login is.
        claimed = _host_identity_clash(rendered, identity)
        if claimed is not None:
            say(
                f"Host sessions are not recorded: the login {account!r} would be recorded as "
                f"{identity!r}, which another login of this deployment already holds",
                claimed,
                "State a different `deployment.host_identity` in profile.yml and run "
                "`osprey build` if sessions will be started on this host",
            )
            return False
        say(f"Host identity: {identity} (login {account})")
    config_update_fields(render_dir / "config.yml", {"deployment.host_identity": identity})
    return True


def _host_identity_clash(rendered: Mapping[str, Any], identity: str) -> str | None:
    """Why *identity* cannot be the host identity of *rendered*, or ``None`` when it can.

    Asked of the record's own login check, with and without the identity: a
    render that clashes without it is refused by the credential step anyway,
    for its own reason.
    """
    from osprey.agent_record.credentials import _grants

    def clash(config: Mapping[str, Any]) -> str | None:
        try:
            _grants(config)
        except ValueError as exc:
            return str(exc)
        return None

    if clash(rendered) is not None:
        return None
    deployment = rendered.get("deployment")
    stamped = {**(deployment if isinstance(deployment, Mapping) else {}), "host_identity": identity}
    return clash({**rendered, "deployment": stamped})


def _carry_host_identity_dirs(repo_root: Path, rendered: Mapping[str, Any]) -> None:
    """Move what the building account's own name filed into the identity derived from it.

    Only for a build whose host identity is the one derived from a login that
    is not itself one (``GMartino`` → ``gmartino``). A session or command run
    under the login before then wrote into ``var/spool``, ``var/state`` and the
    control-context tree under the login's own spelling. Names are compared as
    the directory lists them, never by asking whether a path exists:

    * Where the filesystem ignores case, the two spellings are one directory,
      and the record would go on filing the host's entries under the spelling
      the directory lists. It is renamed to the identity.
    * Where it does not, they are two. The old one is left where it is, and
      still read under its own name; the build says once, before the new one
      is made, that new host entries go elsewhere.
    """
    import getpass

    from osprey.agent_record.identities import derived_host_identity, host_identity
    from osprey.deployment.compose_generator import control_target_tree_dir
    from osprey.utils.workspace import SPOOL_DIR_RELPATH, STATE_DIR_RELPATH

    from . import output

    identity = host_identity(rendered)
    try:
        account = getpass.getuser()
    except (KeyError, OSError):
        return
    if identity is None or identity == account or derived_host_identity(account) != identity:
        return

    def shown(path: Path) -> str:
        try:
            return str(path.relative_to(repo_root))
        except ValueError:
            return str(path)

    zones = (
        repo_root / SPOOL_DIR_RELPATH,
        repo_root / STATE_DIR_RELPATH,
        control_target_tree_dir(dict(rendered), repo_root),
    )
    for zone in zones:
        try:
            listed = set(os.listdir(zone))
        except OSError:
            continue
        old, new = zone / account, zone / identity
        if account not in listed or identity in listed or old.is_symlink() or not old.is_dir():
            continue
        if not new.exists():
            output.note(
                f"{shown(old)} holds entries written before this build; "
                f"new host entries go to {shown(new)}."
            )
            continue
        try:
            os.rename(old, new)
        except OSError as exc:
            output.warn_fact(
                logger,
                f"{shown(old)} could not be renamed to {shown(new)}",
                str(exc),
                f"Rename it by hand; until then the record files host entries under {account!r}",
            )
        else:
            logger.debug("renamed %s to %s", shown(old), shown(new))


def _ensure_agent_record_credentials(repo_root: Path, rendered: dict[str, Any]) -> None:
    """Mint the agent record's login files and regenerate its service file.

    The record is always deployed and keeps its files under its own prefix.
    Reader keys are left to ``osprey up``: a build must not produce a key
    nobody was told about.
    """
    from osprey.agent_record.credentials import ensure_agent_record_credentials

    try:
        report = ensure_agent_record_credentials(repo_root, rendered, reader_keys=False)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    for name in report.minted:
        logger.debug("agent record credential file created: %s", name)
    for name in report.purged:
        logger.debug("agent record credential file removed: %s", name)


def _ensure_dispatch_worker_env(repo_root: Path, config: dict[str, Any], stage: Path) -> None:
    """Write ``.env.dispatch-worker`` when the worker is deployed and a chain is present.

    A build with no env chain (a CI artifact build) writes nothing; its deploy
    host builds again with its own chain.

    Raises:
        DispatchWorkerEnvError: In local image-source mode, a variable the
            worker's render references that the chain does not set.
    """
    from osprey.deployment.dispatch_worker_env import ensure_dispatch_worker_env

    report = ensure_dispatch_worker_env(config, repo_root, build_dir=stage)
    if report.written and report.path is not None:
        logger.debug("dispatch worker env file written: %s", report.path.name)


def _rendered_config(render_dir: Path) -> dict[str, Any]:
    """The ``config.yml`` a render wrote, as a plain mapping.

    Read a dozen times per render — every injector and every pre-publish check
    asks for it — and rewritten in between by the resolvers that answer
    ``auto`` values in place. The parse is what costs; the read is not. So the
    file's bytes are read every time and the parse is cached under their
    digest: a rewrite changes the digest and is parsed afresh, an unchanged
    file is parsed once. Callers get their own copy, since some annotate the
    mapping before handing it on. The render edits the file under one
    :func:`~osprey.utils.config_writer.config_edit_session`, so the bytes are
    only current once that session has flushed: this is the read that flushes.
    """
    import copy
    import hashlib

    from osprey_connectors import yaml_loader

    path = render_dir / "config.yml"
    flush_config_edits(path)  # an open edit session may hold what we are about to read
    data = path.read_bytes()
    key = (str(path), hashlib.sha256(data).digest())
    parsed = _rendered_config_cache.get(key)
    if parsed is None:
        parsed = yaml_loader.safe_load(data.decode("utf-8")) or {}
        _rendered_config_cache[key] = parsed
    return copy.deepcopy(parsed)


#: The leaves the ``config.yml`` template writes from a profile-derived context
#: value: dotted prefix -> (derivation name, the profile field it reads, or
#: ``None`` when it reads the repository rather than a field). Read off
#: ``_repo_render_context`` and ``TemplateManager.create_project``; a template
#: leaf no prefix matches is the framework default.
_TEMPLATE_DERIVATIONS: tuple[tuple[str, str, str | None], ...] = (
    ("project_name", "project_name", "project_name"),
    ("project_root", "project_root", None),
    ("build_dir", "build_dir", None),
    ("agent_data", "agent_data", None),
    ("file_paths", "file_paths", None),
    ("execution.environment", "environment", "environment"),
    ("artifact_server.port", "port_base", "port_base"),
    ("claude_code.provider", "provider", "provider"),
    ("claude_code.default_model", "model", "model"),
    ("channel_finder", "channel_finder_mode", "channel_finder_mode"),
    ("logbook.composition.provider", "provider", "provider"),
    ("ariel.enhancement_modules.semantic_processor.provider", "provider", "provider"),
    ("ariel.enhancement_modules.semantic_processor.model", "model", "model"),
    ("web.default_panel", "default_panel", "default_panel"),
    ("web.presets", "panel_presets", "panel_presets"),
    ("web.panels", "web_panels", "web_panels"),
    ("api.providers", "provider_catalog", None),
)

#: The profile field each derived override block reads, for the blocks that
#: read one.
_BLOCK_FIELDS: dict[str, str] = {
    "layout": "port_base",
    "deploy": "deploy",
    "images": "deploy",
    "va_archiver": "va_archiver",
    "agent_record": "agent_record",
    "watchdogs": "watchdogs",
    "virtual_accelerator": "virtual_accelerator",
}

_ABSENT_LEAF = object()


def _under(dotted: str, table: Mapping[str, Any]) -> Any:
    """The entry of *table* at *dotted* or its nearest ancestor, else ``None``."""
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        entry = table.get(".".join(parts[:cut]))
        if entry is not None:
            return entry
    return None


class SourcesRecorder:
    """The render stage of the build's provenance record: who wrote each leaf.

    One per render, beside the render's ``config.yml``, made right after the
    template render, which it records as the first writer: each leaf the
    template derived from the profile. Every later writer runs inside :meth:`step`,
    which compares the rendered config before and after and records the
    writer for each leaf it set, and for every leaf at or under a key it names
    (so a writer that rewrites an unchanged value still owns it). A later
    writer overrides an earlier one, as the values do; a list a writer only
    added to keeps its earlier sources and adds the writer. A leaf no writer
    recorded is the framework default.

    Args:
        render_dir: The render directory.
        provenance: The profile stage's record for this render's profile, or
            ``None`` when the profile was resolved without one; then a profile
            leaf names no file and a derivation names no field line.
        watchdogs: The profile's ``watchdogs:`` map, whose switched-off
            entries the document names.
    """

    def __init__(
        self,
        render_dir: Path,
        provenance: ConfigProvenance | None,
        watchdogs: Any = None,
    ) -> None:
        from .build_profile_watchdogs import disabled_watchdogs

        self._render_dir = render_dir
        self._provenance = provenance
        self._watchdogs_off = disabled_watchdogs(watchdogs)
        table = {prefix: (name, field) for prefix, name, field in _TEMPLATE_DERIVATIONS}
        self._keys: dict[str, list[str]] = {}
        for dotted in self._leaves():
            entry = _under(dotted, table)
            if entry is not None:
                self._keys[dotted] = [self.derivation(*entry)]

    def _leaves(self) -> dict[str, Any]:
        from .build_sources import config_leaves

        return config_leaves(_rendered_config(self._render_dir))

    def field_source(self, name: str) -> str | None:
        """Where the profile states the top-level field *name*, or ``None``.

        ``port_base`` is the ``deployment.port_base`` leaf its shorthand folds
        into, so either spelling names its line.
        """
        if self._provenance is None:
            return None
        if name == "port_base":
            folded = self._provenance.sources("deployment.port_base")
            if folded:
                return folded[-1]
        return self._provenance.field_source(name)

    def derivation(self, name: str, field: str | None = None) -> str:
        """``derived:<name>``, with ``@<source>`` of the field it reads when stated."""
        stated = None if field is None else self.field_source(field)
        return f"derived:{name}" if stated is None else f"derived:{name}@{stated}"

    def profile_sources(self, dotted: str) -> list[str]:
        """The profile stage's sources of the ``config:`` leaf *dotted*."""
        if self._provenance is not None:
            sources = self._provenance.sources(dotted)
            if sources:
                return list(sources)
        return ["derived:config"]

    @contextlib.contextmanager
    def step(self, source: str, forced: Mapping[str, Sequence[str]] | None = None) -> Any:
        """Record the writer run inside the block as *source*.

        Args:
            source: The writer's source string.
            forced: Dotted key -> sources, for the keys the writer names; every
                leaf at or under one takes those sources whatever its value.
        """
        before = self._leaves()
        yield
        after = self._leaves()
        forced = forced or {}
        for dotted, value in after.items():
            named = _under(dotted, forced)
            if named is not None:
                self._keys[dotted] = list(named)
                continue
            earlier = before.get(dotted, _ABSENT_LEAF)
            if earlier is not _ABSENT_LEAF and earlier == value:
                continue
            sources = self._keys.get(dotted)
            if isinstance(value, list) and isinstance(earlier, list) and earlier:
                kept = sources or ["default"]
                self._keys[dotted] = kept if source in kept else [*kept, source]
            else:
                self._keys[dotted] = [source]
        for dotted in [key for key in self._keys if key not in after]:
            del self._keys[dotted]

    def owning(self, source: str, overrides: Mapping[str, Any]) -> Any:
        """:meth:`step` for a writer that applies *overrides*: it owns every leaf they spell."""
        from .build_sources import config_leaves

        return self.step(source, {leaf: [source] for leaf in config_leaves(overrides)})

    def document(self) -> dict[str, Any]:
        """The sources file's document over the render's final ``config.yml``.

        A person's render whose file turns skills on also names, per skill, the
        person file's line (:data:`~osprey.settings_sources.PERSON_SKILLS_SECTION`);
        a render whose profile declares a watchdog it ships switched off names
        each such watchdog with the source of the ``watchdogs:`` block
        (:data:`~osprey.settings_sources.WATCHDOGS_OFF_SECTION`).
        """
        document: dict[str, Any] = {
            "schema": SETTINGS_SOURCES_SCHEMA,
            KEYS_SECTION: {
                dotted: list(self._keys.get(dotted, ["default"]))
                for dotted in sorted(self._leaves())
            },
        }
        person_skills = self._provenance.person_skills() if self._provenance is not None else {}
        if person_skills:
            document[PERSON_SKILLS_SECTION] = person_skills
        if self._watchdogs_off:
            declared = self.field_source("watchdogs") or "profile.yml"
            document[WATCHDOGS_OFF_SECTION] = dict.fromkeys(self._watchdogs_off, declared)
        return document

    def write(self) -> Path:
        """Write ``settings-sources.json`` at the render root; returns its path."""
        path = self._render_dir / SETTINGS_SOURCES_FILENAME
        path.write_text(
            json.dumps(self.document(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return path


def _resolve_rendered_execution_method(render_dir: Path) -> list[str]:
    """Run the execution-backend resolver on a render, writing back what runs.

    ``execution.execution_method`` is read by every container's python
    executor through :func:`osprey.utils.execution_method.resolve_execution_method`
    — at its first ``execute`` call. A profile's ``config:`` overlay writes
    whatever it says into the render and nothing else reads it back, so a
    typo used to survive build, deploy and MCP startup. The same resolver
    runs here instead: an unknown backend is a refusal carrying the
    resolver's own message, and a legacy spelling (``local``, ``container``)
    is rewritten into the render as the backend that runs — ``container``'s
    one-time deprecation warning fires here, where the operator is, rather
    than once per container.

    Returns:
        The refusal, as one message, or nothing.
    """
    from osprey.utils.execution_method import resolve_execution_method

    config_path = render_dir / "config.yml"
    config = _rendered_config(render_dir)
    try:
        method = resolve_execution_method(config, source=str(config_path))
    except ValueError as e:
        return [str(e)]

    execution = config.get("execution")
    written = execution.get("execution_method") if isinstance(execution, dict) else None
    if written == method:
        return []

    document = load_config_document(config_path)
    if not isinstance(document.get("execution"), Mapping):
        document["execution"] = {}
    document["execution"]["execution_method"] = method
    save_config_document(config_path, document)
    return []


def _pin_rendered_container_runtime(
    render_dir: Path, shared: _SharedRenderInputs, *, deployment: bool, progress: Any
) -> None:
    """Answer ``container_runtime: auto`` in a render with the build's one runtime.

    ``auto`` is a question, and every deployment template ships it as the
    default. Left in ``build/config.yml`` — the as-built config every lifecycle
    verb reads — it is asked again, from scratch, by ``down``, ``reset``,
    ``restart`` and the port preflight on every invocation. Detection is
    docker-then-podman with a short probe timeout, so on a host with both
    installed one slow ``docker ps`` is enough for a ``down`` to run under
    podman, find nothing, exit 0, and report the still-running docker stack as
    stopped.

    So a build answers it once and writes the answer into every render. Every
    later verb then reads a pinned runtime, and
    :func:`~osprey.deployment.runtime_helper.get_runtime_command` narrows its
    probe to that one: a pinned runtime that does not answer is a refusal
    naming that runtime, never a switch to the other. The same seam as
    :func:`_resolve_rendered_execution_method`, for the same reason — it is the
    render, not the profile, that the verbs load.

    The deployment's own render answers the runtime once; every later render of
    the build writes that answer (:attr:`_SharedRenderInputs.container_runtime`);
    a render outside a build asks nothing and writes nothing. An explicit
    ``docker``/``podman`` is the operator's answer and is left as written; a
    login cannot state one (:func:`~osprey.cli.build_profile_merge._refuse_layer_spellings`),
    so every render of one build states the same runtime. A host where no
    runtime answers keeps ``auto``: there is nothing to pin to, such a host
    cannot start anything, and a build there is still a valid thing to do.
    """
    config_path = render_dir / "config.yml"
    config = _rendered_config(render_dir)
    written = str(config.get("container_runtime") or "auto").lower()
    if written in ("docker", "podman"):
        return

    if shared.container_runtime is not None:
        if shared.container_runtime == "auto":
            return
        runtime = shared.container_runtime
    elif deployment:
        from osprey.deployment import runtime_helper

        try:
            runtime = runtime_helper.get_runtime_command(config)[0]
        except RuntimeError as e:
            logger.debug("Leaving container_runtime: auto in the render — %s", e)
            return
    else:
        return

    document = load_config_document(config_path)
    document["container_runtime"] = runtime
    save_config_document(config_path, document)
    if shared.container_runtime is None:
        progress(
            "  ✓ container_runtime: %s (resolved from auto; the runtime this build used)", runtime
        )


def _incomplete_limits_errors(render_dir: Path) -> list[str]:
    """Every ``limits_checking`` block in a render that fails to state a leaf, named.

    Both scopes are read: the deployment-wide block and every per-type block.
    A per-type block overrides the deployment-wide pair whole, so a block that
    states one leaf answers no posture at all; a leaf that is present but
    unreadable (``enabled`` as ``"true"``, ``1`` or an unexpanded ``${VAR}``;
    ``mode`` as anything but ``exclusive`` or ``optional``) answers nothing
    either, in either scope; and a ``limits_checking`` value that is not a
    mapping at all answers neither leaf. Each of those makes every write path
    fall back to blocking every write — a deployment whose limits posture
    quietly stopped doing what its author wrote. A leaf the block does not
    define is refused too: no reader consults it.
    ``osprey validate`` catches the ones a ``config:`` block spelled; this
    reads the config a deployment actually runs, so a block an injector
    assembled or a preset's ``config:`` wrote is caught too.

    Args:
        render_dir: The rendered project directory, read after the injectors.

    Returns:
        One line per missing, unreadable or undefined leaf, naming the key an
        operator has to add, rewrite or remove; one line naming the block
        and its value when ``limits_checking`` is not a mapping; nothing for a
        render whose blocks are complete or absent.
    """
    from osprey_connectors.types import incomplete_limits_blocks

    errors: list[str] = incomplete_limits_blocks(
        _rendered_config(render_dir).get("control_system") or {}
    )
    return errors


def _archiver_settings_errors(render_dir: Path) -> list[str]:
    """Every block under the rendered ``archiver:`` section that no archiver reads, named.

    Read after the injectors, for the same reason as :func:`_incomplete_limits_errors`:
    a block a preset or a ``--set`` wrote is in the config a deployment runs.

    Args:
        render_dir: The rendered project directory, read after the injectors.

    Returns:
        One line per block no archiver reads; nothing for a runnable section.
    """
    from osprey_connectors.types import archiver_settings_errors

    return archiver_settings_errors(_rendered_config(render_dir).get("archiver") or {})


def _template_host_config(
    shared: _SharedRenderInputs,
    build_profile: Any,
    *,
    project_name: str,
    render_dir: Path,
    profile_dir: Path,
    context: Mapping[str, Any],
    artifacts: dict[str, list[str]] | None,
) -> dict[str, Any]:
    """What this profile's deployment publishes — the host an attached profile
    built with no deployment in its repo is told about.

    The framework's ``config.yml`` template rendered AS a deployment
    (``deploy_services: true``) with this render's own context, the profile's
    ``config:`` laid over it — that overlay is where the deployment's services
    are actually spelled, so it is what makes this reading the host's rather
    than the framework's — and then the service injectors run over it exactly
    as for a deploying profile: an attached profile inherits the blocks they
    read (``dispatch:``, ``bluesky_web:``, …) from the deployment profile it
    extends, and what they derive — the EVENTS and BLUESKY tab entries above
    all — is what a render beside a real host is told from that host's render.

    The overlay carries the layout's ports for the service blocks the profile
    deploys without naming one, exactly as the deploying build's own overlay
    does, so a render is told the ports its host actually publishes and not
    the layout default of a base its host has moved off.

    Rendered into a scratch directory the build zone never sees — it is a
    reading, not a render.
    """
    import tempfile
    from dataclasses import replace

    from .build_profile_ports import layout_port_fill

    with tempfile.TemporaryDirectory() as scratch:
        scratch_dir = Path(scratch)
        shared.manager.render_config(
            project_name,
            render_dir,
            scratch_dir / "config.yml",
            context={**context, "deploy_services": True},
            artifacts=artifacts,
        )
        # Fill-if-absent, under the profile's own entries: `layout_port_fill`
        # skips every leaf the profile spells, so the two are disjoint and one
        # pass applies both.
        overlay = {
            **layout_port_fill(build_profile.config, _profile_port_base(build_profile)),
            **build_profile.config,
        }
        if overlay:
            _apply_config_overrides(scratch_dir, overlay)
        # A view of the profile as the deployment it extends: the injectors
        # skip an attached profile wholesale, and this reading is of the host.
        _inject_services(
            replace(build_profile, deploy_services=True),
            profile_dir,
            scratch_dir,
            app_manifests=shared.applications.manifests,
            live_switches=_deploys_live_switches(shared, build_profile),
        )
        return _rendered_config(scratch_dir)


@dataclass(frozen=True, slots=True)
class GraphIndexTarget:
    """The corpus one render derives its channel search index from, and where it goes.

    Both paths are absolute and both belong to the render: the corpus is the
    copy this render staged, and the index is written beside the channel
    databases inside the same directory, so a render is a complete account of
    what the containers built from it will read.
    """

    corpus_path: Path
    """The staged Turtle corpus, as ``services.graphdb.ttl_path`` resolves."""

    index_path: Path
    """``data/channel_databases/graph.duckdb`` under the render, where the index goes."""


def _graph_index_target(
    render_dir: Path,
    rendered_config: Mapping[str, Any],
    reported: set[str] | None = None,
) -> GraphIndexTarget | None:
    """The corpus and index path for a render with a graph store, or ``None`` with a reason.

    Only the rendered config can answer this: the corpus key and the fixed
    index path are render-relative
    (:func:`osprey.utils.config_paths.resolve_render_relative_path`), so they
    are resolved against the render that wrote them rather than against the repo
    or the working directory. That is the same resolution the ``osprey
    knowledge`` verbs and the deploy's seeding step apply, which is what keeps
    the build writing the index where every reader afterwards looks.

    A render with no ``services.graphdb`` block has no graph store and no
    index to miss, so it returns ``None`` and says nothing. The three other
    answers that are not a target are facts rather than failures. A project
    with no corpus staged is a legal project: it keeps its device card from the
    store it dials. So each returns ``None`` after saying which key left it
    there, and the build carries on.

    Args:
        render_dir: The render's own directory, holding its ``config.yml``.
        rendered_config: That config, already loaded by the caller.
        reported: The facts this build has already stated
            (:attr:`_SharedRenderInputs.graph_facts_reported`). A fact in it is
            logged at DEBUG instead of repeated at INFO by every render pass.

    Returns:
        The target, or ``None`` when this render has no corpus to derive an
        index from.
    """
    from osprey.deployment.graphdb_service import (
        resolve_graph_index_path,
        resolve_graphdb_service_config,
    )
    from osprey.utils.config_paths import resolve_render_relative_path

    def _fact_once(message: str) -> None:
        if reported is not None and message in reported:
            logger.debug(message)
            return
        if reported is not None:
            reported.add(message)
        _report_fact(message)

    try:
        settings = resolve_graphdb_service_config(rendered_config)
    except ValueError as error:
        _fact_once(f"No channel search index: the services.graphdb block cannot be read ({error}).")
        return None

    if settings is None:
        return None

    ttl_path = settings.ttl_path
    if ttl_path is None:
        _fact_once(
            "No channel search index: services.graphdb.ttl_path names no corpus to derive one from."
        )
        return None

    corpus_path = resolve_render_relative_path(ttl_path, render_dir)
    if not corpus_path.is_file():
        _fact_once(
            f"No channel search index: services.graphdb.ttl_path names {corpus_path}, "
            "which this build does not stage."
        )
        return None

    return GraphIndexTarget(
        corpus_path=corpus_path,
        index_path=resolve_graph_index_path(rendered_config, config_dir=render_dir),
    )


def _build_graph_index(
    shared: _SharedRenderInputs, target: GraphIndexTarget, progress: Any
) -> Path | None:
    """Write the render's channel search index, building it at most once per build.

    The index is what the graph paradigm's explorer and keyword tool read, so every render that ships a corpus ships one derived from THAT
    corpus. Deriving it is an rdflib parse of the whole file, and the render
    passes of one build stage the same corpus over and over, so the first pass
    builds and the rest copy: the memo is keyed on the corpus text's digest
    (:attr:`_SharedRenderInputs.graph_indexes`).

    The corpus is read here for that digest and read again by the builder. Two
    reads of a file this build staged itself and nothing else writes, in
    exchange for a memo key that survives the render's ``data/`` tree being re-copied
    with fresh mtimes for every pass.

    A corpus that cannot be turned into an index is a warning and no index.
    The corpus is the store's own seed source, so a build that stopped here
    would refuse to render a project whose store seeds fine, and the readers
    already say what an absent index means and how to build one.

    Args:
        shared: This build's shared render inputs, carrying the memo.
        target: The corpus to read and the index path to write.
        progress: The render's step-line callable.

    Returns:
        The index that now exists, or ``None`` when no index could be derived
        from the corpus -- it could not be read, it would not parse, or the
        index path could not be written.
    """
    import duckdb

    from osprey.services.channel_finder.graph_index import GraphIndexBuildError, build_graph_index
    from osprey.services.graph_store.seeder import ttl_file_sha256

    def _no_index(error: Exception) -> None:
        from . import output

        output.warn_fact(
            logger,
            f"{target.corpus_path.name} could not be turned into a channel search index, "
            "so this build ships none",
            str(error),
        )

    # Every step from the corpus to a file on disk sits under one guard, because
    # they all cost the same thing: bytes that are not UTF-8, a file the build
    # cannot read, Turtle that will not parse, a directory it cannot write, a
    # driver that refuses the target. Each costs the index and not the build --
    # the corpus is the store's own seed source, so refusing here would stop a
    # build whose store seeds fine. The copy of an already-built index is inside
    # the guard for that reason too: a full disk must not be the one failure
    # that takes the whole render down.
    try:
        digest = ttl_file_sha256(target.corpus_path)
        target.index_path.parent.mkdir(parents=True, exist_ok=True)

        built = shared.graph_indexes.get(digest)
        if built is not None and built != target.index_path and built.is_file():
            shutil.copy2(built, target.index_path)
            progress("  ✓ Copied the channel search index built from %s", target.corpus_path.name)
            return target.index_path

        report = build_graph_index(target.corpus_path, target.index_path)
    except (GraphIndexBuildError, OSError, UnicodeDecodeError, duckdb.Error) as error:
        _no_index(error)
        return None

    shared.graph_indexes[digest] = target.index_path
    progress(
        "  ✓ Built the channel search index (%d binding(s) from %s)",
        report.binding_count,
        target.corpus_path.name,
    )
    _report_fact(
        f"Channel search index built from {target.corpus_path.name}: "
        f"{report.binding_count} binding(s) over {report.device_count} device(s), "
        f"{report.class_count} class(es)."
    )
    return target.index_path


def _facility_display_name(facility: Mapping[str, Any], project_name: str) -> str:
    """The display name a build's facility document gives its facility.

    :func:`osprey.utils.facility.identity_record` holds the one precedence.

    Args:
        facility: The build's in-memory facility document.
        project_name: The name of the project being rendered.

    Returns:
        The display name.
    """
    from osprey.utils.facility import identity_record

    return identity_record(facility["identity"], project_name)["name"]


def _copy_app_skills(
    repo_root: Path,
    render_dir: Path,
    manifests: Sequence[AppManifest],
    selection: LoginSelection,
) -> list[str]:
    """Copy the skills of the applications this render shows into its ``.claude/skills/``.

    Only the skills a manifest declares are copied; any other directory under an
    application's ``skills/`` stays behind. Runs after the profile's own artifacts,
    so a name already taken there is refused rather than either copy silently winning.

    Returns:
        The skill names copied.
    """
    from osprey.apps.origin import origin_of
    from osprey.apps.projection import login_skills

    directories = {m.name: origin_of(m, repo_root).directory for m in manifests}
    copied: list[str] = []
    for app, skill in login_skills(manifests, selection):
        destination = render_dir / ".claude" / "skills" / skill
        if destination.exists():
            raise BuildProfileError(
                f"Application {app!r} carries a skill named {skill!r}, and this render "
                f"already has one by that name; rename the application's skill."
            )
        shutil.copytree(directories[app] / "skills" / skill, destination)
        copied.append(skill)
    return copied


def _copy_app_agents(
    repo_root: Path,
    render_dir: Path,
    manifests: Sequence[AppManifest],
    agents: Mapping[str, Sequence[AppAgent]],
    selection: LoginSelection,
) -> list[str]:
    """Copy the subagents of the applications this render shows into its ``.claude/agents/``.

    Each file is copied as written; regeneration then adds the ``model:`` line the
    deployment decides. Runs after the profile's own artifacts, so a name already
    taken there is refused rather than either copy silently winning.

    Returns:
        The agent names copied.
    """
    from osprey.apps.agents import AGENTS_DIR
    from osprey.apps.origin import origin_of
    from osprey.apps.projection import login_agents

    directories = {m.name: origin_of(m, repo_root).directory for m in manifests}
    copied: list[str] = []
    for app, agent in login_agents(manifests, agents, selection):
        destination = render_dir / ".claude" / "agents" / f"{agent.name}.md"
        if destination.exists():
            raise BuildProfileError(
                f"Application {app!r} carries an agent named {agent.name!r}, and this render "
                f"already has an agent by that name; rename the application's agent."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(directories[app] / AGENTS_DIR / f"{agent.name}.md", destination)
        copied.append(agent.name)
    return copied


def _content_dir(roots: FacilityRoots) -> Path | None:
    """The ``content_dir`` the facility pipeline takes for ``roots``.

    ``None`` for a single tree, which the pipeline reads as "same as the
    machine root", so a deployment without ``machine:`` calls every stage
    exactly as before.
    """
    return roots.content if roots.mounted else None


def _listed_kinds(build_profile: Any, repo_root: Path) -> dict[str, str]:
    """The measurement kinds the deployment's listed packages declare, by distribution.

    Read from the project file of each listed ``apps/<name>/`` and each
    local-path ``dependencies`` entry; nothing is built or imported.
    """
    from osprey.apps.rules import deployment_packages
    from osprey_facility.kinds import listed_kinds

    return listed_kinds(
        deployment_packages(
            repo_root, list(build_profile.dependencies or []), apps=build_profile.apps or {}
        )
    )


def _judges_kinds(build_profile: Any, content_dir: Path | None) -> bool:
    """Whether this tree is where its listed measurement kinds are judged."""
    from osprey_facility.kinds import judged_here

    return judged_here(
        mounted=content_dir is not None,
        lists_packages=bool(build_profile.apps or build_profile.dependencies),
    )


def _stated_machine_route(profile_path: Path) -> str | None:
    """The ``machine:`` the profile file states, as a remedy names it (``<machine>/``).

    Read straight from the profile file, because the mirror guard that names
    it runs before the profile is resolved. ``machine:`` is root-only, so the
    file itself is the one place it can be stated. ``None`` when the file is
    unreadable or states none, so the remedy falls back to ``facility/``.
    """
    import yaml

    from osprey_connectors import yaml_loader

    try:
        document = yaml_loader.safe_load(profile_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    machine = document.get("machine") if isinstance(document, dict) else None
    if not isinstance(machine, str) or not machine.strip():
        return None
    return f"{machine.strip().rstrip('/')}/"


def _selection_key(repo_root: Path, profile_path: Path, render: str | None) -> str:
    """The key of a render's selection in :attr:`DeploymentApps.selections`.

    :data:`~osprey.apps.loader.ROOT_LOGIN` for the deployment's own profile, the
    group's name for a group render, and the tier file's stem — its base group's
    name — for a tier file rendered with no group named.
    """
    if profile_path.parent == repo_root:
        return ROOT_LOGIN
    return render if render is not None else profile_path.stem


def _render_project(
    shared: _SharedRenderInputs,
    resolved: Any,
    *,
    profile_path: Path,
    project_name: str,
    output_dir: Path,
    deployment: bool,
    progress: Any,
    extra_known: Sequence[str] = (),
    injected_out: list[str] | None = None,
    repair: bool = True,
    render: str | None = None,
    person: str | None = None,
) -> Path:
    """Render one resolved profile into ``<output_dir>/<project_name>``.

    The build's whole render pass, and the one place it is written: the base
    template, the profile's config overrides, its services, its convention
    artifacts, the facility file and its views, the MCP servers, the build
    manifest, and the Claude Code artifacts regenerated over the lot. A
    deployment's own project and a render's go through it identically — same
    steps, same order, same inputs bar the profile — because a render that
    differed from its host in any of them would be a different deployment
    wearing its name.

    What is NOT here is what a render does not get, and each is deliberate:

    * **the venv** — one per repo, at ``build/.venv``. A render project is a
      container image build context, and the image installs its own
      dependencies from ``OSPREY_PIP_SPEC``;
    * **the compose files** — the deployment's compose describes the whole
      stack, renders included. A render project is never deployed on its own;
    * **the lifecycle phases** — ``pre_build``/``post_build``/``validate`` are
      the profile's own shell commands, and a delta inherits them from the root.
      Running them once per render would run the same commands three times over
      for one build.

    Args:
        shared: What this render has in common with every other in this build.
        resolved: The ``LoadedProfile`` for this project — for a render, the
            delta already merged over the root profile, with the root as its
            profile directory.
        profile_path: The profile FILE this render came from, recorded in the
            manifest. The delta itself for a render, so a rendered project can
            always name the source it is derived from.
        project_name: The rendered project's name and directory leaf.
        output_dir: The directory the render lands under.
        deployment: Whether this is the deployment's own project rather than a
            render's. Gates the two things only it gets: the drift check's
            per-key manifest digests, and the provider-credential report (an
            account of the repo's one ``.env``, identical for every render).
        progress: Where the per-step progress lines go — ``logger.info`` for
            the deployment, ``logger.debug`` for a render, whose steps are
            summarized in one line by :func:`_render_projects`.
        extra_known: Repo-root entry names to exempt from the unknown-entry
            warning on top of the profile's own, so a render does not
            repeat a warning the deployment's render already made.
        injected_out: A list to record this render's injected service names in,
            for a caller that reports them. Passed rather than returned because
            a build renders six times and every pass injects the same set: the
            caller names the ONE pass whose set it reports (``deployment`` does
            not identify it — the deployment's container copy renders with it
            set too).
        repair: Whether the render may write into the profile: seed a
            ``agent/context/<user>/`` directory for each roster user
            without one. ``False`` renders from the profile as it stands and
            writes nothing outside ``output_dir``.
        render: The render group this project renders, whose selection
            (:attr:`~osprey.apps.loader.DeploymentApps.selections`) decides its
            applications. ``None`` for the deployment's own project, and for a
            tier file rendered on its own, which renders its base group (named
            after the file).
        person: The person whose render this is, for a person's render: their
            ``agent/context/<person>/extra.md`` is placed in it and in no other.
            A group's render places the text of each card it runs instead
            (:func:`_render_people`).

    Returns:
        The rendered project directory.
    """
    from osprey.agent_record.config import agent_record_config_overrides
    from osprey.agent_runner.provider_env import load_provider_spec
    from osprey.deployment.reach import reach_errors

    from .build_posture_check import (
        check_approval_enabled,
        check_approval_hook_selected,
        check_code_review,
        missing_posture_errors,
    )
    from .build_profile_archiver import va_archiver_config_overrides
    from .build_profile_deploy import (
        deploy_config_overrides,
        profile_dispatch_tier,
        web_image_axis_overrides,
    )
    from .build_profile_health import health_config_overrides
    from .build_profile_panels import (
        admin_render_panels,
        apply_panel_selection,
        panel_selection_overrides,
        write_build_panels,
    )
    from .build_profile_ports import layout_port_fill
    from .build_profile_reach import (
        attached_render_overrides,
        reach_override_errors,
        selected_panel_errors,
    )
    from .build_profile_standin import (
        standin_config_overrides,
        standin_duplicate_key_errors,
    )
    from .build_profile_watchdogs import (
        copy_enabled_watchdogs,
        enabled_watchdogs,
        watchdog_config_overrides,
    )
    from .build_protected_paths import root_entry_names
    from .build_sources import config_leaves
    from .profile_conventions import (
        library_selection,
        render_convention_selections,
    )
    from .templates.claude_code import edit_guard_hook_selection, watchdog_hook_selection
    from .validate_claude_artifacts import (
        agent_model_pin_errors,
        validate_agent_tools_against_permissions,
    )

    build_profile = resolved.profile
    repo_root = shared.repo_root
    manager = shared.manager
    render_dir = output_dir / project_name

    artifacts = _collect_profile_artifacts(build_profile, progress=progress)
    if build_profile.web_panels:
        artifacts["web_panels"] = list(build_profile.web_panels)

    data_bundle = _profile_data_bundle(build_profile)
    recorded_preset = _profile_preset(build_profile)
    # The selection this render is actually made with, resolved ONCE. A profile
    # that names no artifacts of its own (`artifacts == {}`) renders with the
    # bundle's own declared selection, and the manifest has to record that same
    # answer: the regen reads the manifest, and a manifest that recorded
    # "nothing" for a render that wired hooks would regenerate a project with no
    # hooks at all — which `_lint_write_tools_are_gated` then refuses. Resolving
    # it here rather than letting each call resolve its own is what makes the
    # two agree for a profile that records no preset, where there is no preset
    # name for the manifest reader to re-resolve the selection from.
    # `_effective_artifacts` rather than a public twin on purpose: this must be
    # the very resolver `create_project` applies, not a second implementation of
    # the same rule that can drift from it.
    effective_artifacts = manager._effective_artifacts(data_bundle, artifacts or None)
    # The trigger hook follows the block, whatever `hooks:` says: an enabled
    # watchdog watches every session, and with none the hook ships nowhere.
    # The edit guard follows the profile's `remove_deny` the same way: a lifted
    # Edit is gated in every render, and a denied one ships no guard.
    if effective_artifacts is not None:
        effective_artifacts = {
            **effective_artifacts,
            "hooks": edit_guard_hook_selection(
                watchdog_hook_selection(
                    effective_artifacts.get("hooks") or [],
                    bool(enabled_watchdogs(build_profile.watchdogs)),
                ),
                _profile_lifts_edit(build_profile),
            ),
        }

    context = _repo_render_context(
        build_profile,
        repo_root=repo_root,
        build_dir=shared.build_dir,
        runtime_root=shared.runtime_root,
        project_deps=shared.project_deps,
        skip_deps=shared.skip_deps,
        runtime_interpreter=shared.runtime_interpreter,
        deployment_packages=shared.deployment_packages,
        image_platform=shared.image_platform,
    )
    # `api.providers`, rendered verbatim from the catalog beside `profile.yml`.
    # It is a file rather than a profile field because it is a list of
    # endpoints, not a facility decision, and it is read here rather than
    # carried in `shared` because a render reads the same repo root:
    # a render talks to its deployment's gateways, so the two render one
    # catalog. A `config:` spelling of the same key is refused in
    # `BuildProfile.validate`, so this is the only writer of the block.
    context["provider_catalog"] = load_provider_catalog(repo_root).entries
    # The preset the built profile records, for the templates that print it —
    # the same value the manifest is stamped with below, and the same one the
    # Claude Code regen reads back out of that stamp. Passing it here is what
    # makes the initial render and the regen say the same thing about a
    # project's provenance; without it the first render says "hand-written" for
    # every project until the regen overwrites the file.
    context["preset"] = recorded_preset
    # The facility's display name for the prompts this render writes. The
    # facility file reaches the render only after them, so the name travels
    # from the build's in-memory facility document.
    context["facility_name"] = _facility_display_name(shared.facility, project_name)
    # A login's image is the deployment's image plus its own render (#3322).
    context["from_deployment_image"] = not deployment

    # The facility description is the profile's when the profile ships one in
    # its rules directory: the convention copy carries that file in and the
    # framework renders no second. Otherwise it is OSPREY's, rendered from the
    # template like every bundled instruction text.
    if (repo_root / FACILITY_RULE_RELPATH).is_file():
        context["profile_owns_facility_rule"] = True

    # The facility roots the build resolved once. A render outside a build
    # (no roots handed over) reads the single tree, as before `machine:`.
    from osprey_facility.roots import FacilityRoots

    facility_roots = shared.facility_roots or FacilityRoots.single(
        repo_root / root_entry("facility").path
    )

    # Every edit of the render's config.yml — the template's own ownership
    # registration, the overrides, the projections, the service injectors, the
    # `auto` resolvers, the persisted servers — happens under one edit session:
    # one comment-preserving load, one document. It is written when something
    # reads the file's bytes (`_rendered_config`, the injectors and the limits
    # reader flush it first) and at the session's end, which comes before the
    # manifest and the Claude Code render read the file, so nothing below the
    # block can see a stale file.
    with config_edit_session(render_dir / "config.yml"):
        # The render. No `.env` is carried in from anywhere: the repo's own `.env`
        # is the deployment's whole secret store, it is mounted from the repo root,
        # and a build neither reads nor rewrites it — copying it into the disposable
        # zone would put the facility's keys somewhere a `rm -rf build/` is
        # documented to make safe. A render is inside that same zone and is
        # a container build context on top of it, so it gets no `.env` either; its
        # container is handed one at run time through compose.
        manager.create_project(
            project_name=project_name,
            output_dir=output_dir,
            data_bundle=data_bundle,
            context=context,
            force=True,
            artifacts=effective_artifacts,
            repo_root=repo_root,
            facility_roots=facility_roots,
        )
        progress("  ✓ Base template rendered")
        # The template is the first writer of the render's config; every later
        # writer records the keys it writes, for the sources file below.
        recorder = SourcesRecorder(
            render_dir, getattr(resolved, "provenance", None), build_profile.watchdogs
        )
        copy_enabled_watchdogs(build_profile.watchdogs, repo_root, render_dir)

        # One fact, two homes: a profile that also spells a key the stand-in
        # derives is refused rather than silently overwritten below — the same rule
        # the va_archiver block applies to the archive's coordinates, and here the
        # duplicate is a real gateway address sitting in the profile while the
        # deployment is on the stand-in.
        standin_duplicates = standin_duplicate_key_errors(
            build_profile.virtual_accelerator, build_profile.config
        )
        if standin_duplicates:
            raise BuildProfileError(
                "Profile validation failed:\n  " + "\n  ".join(standin_duplicates)
            )

        # What the deploy, va_archiver, virtual_accelerator and layout blocks
        # contribute to the rendered config, applied with the profile's own
        # `config:` entries in one pass.
        #
        # Three entries are FILL-IF-ABSENT rather than refuse-if-spelled. One is
        # `layout`'s host ports: a host port is the facility's to move —
        # `services.<name>.port` is the documented override — so the fill only
        # supplies the layout's number for a service block the profile deploys
        # and left without one, and a spelled port is skipped rather than
        # refused. Another is the deploy block's `registry.url`, filled only
        # when `config:` names none, because a facility may point the web tier
        # at a registry other than the one CI pushes to. The third is
        # `graphdb`'s corpus: a `services.graphdb` block seeds its store from
        # the graph view this build writes unless the profile names a corpus
        # of its own. Every other derived key
        # the profile also spells is rejected at validation, so winning here can
        # never silently overwrite a facility's own value. `layout` is listed
        # first so that a block below, which does own its keys, still wins if
        # the two ever name one key. The `modules.web_terminals` entry is
        # REFUSE-IF-CONTRADICTED: a spelling that agrees with it is accepted, and
        # health_url_key_errors refuses any other value at validation, so the
        # overwrite never silently replaces a different value. The render
        # projection `modules.web_terminals.renders` is DERIVED from this
        # build's render groups (validation refuses a profile spelling of it). The
        # deployment projects it when it stands up web terminals or runs its
        # dispatch workers at a tier; a login's render stands up neither,
        # so no render projects renders-of-a-render. The `facility` entry is
        # OVERRIDE-CHECKED: `osprey.facility.settings` derives each key the
        # profile leaves unstated and refuses a stated one the facility
        # contradicts.
        from osprey.deployment.web_terminals.render_naming import derived_renders
        from osprey.facility.settings import fill_facility_settings
        from osprey_facility.records import FacilityRecords

        # Written for what the profile leaves unstated. The stand-in copies the
        # simulator's probe, so it reads the filled value.
        facility_fill = fill_facility_settings(
            FacilityRecords(shared.facility),
            facility_roots.machine,
            repo_root,
            _rendered_config(render_dir),
            build_profile.config,
            build_profile.va_archiver,
            reported=shared.views_omitted_reported,
            content_dir=_content_dir(facility_roots),
        )
        derived_by_block = {
            "layout": layout_port_fill(build_profile.config, _profile_port_base(build_profile)),
            "deploy": deploy_config_overrides(build_profile.deploy, build_profile.config),
            # The web tier's registry and tag, following the stack-wide axes.
            "images": web_image_axis_overrides(build_profile.deploy, build_profile.config),
            "modules.web_terminals": health_config_overrides(build_profile.config),
            "graphdb": graphdb_corpus_fill(build_profile.config),
            "project_name": {
                **derived_renders(
                    build_profile.config,
                    project_name,
                    repo_root,
                    groups=shared.applications.groups,
                    dispatch_tier=profile_dispatch_tier(build_profile) if deployment else None,
                ),
                **(
                    _derived_person_renders(build_profile.config, project_name, repo_root)
                    if deployment
                    else {}
                ),
            },
            "va_archiver": va_archiver_config_overrides(build_profile.va_archiver),
            # The resolved record block, defaults included, rendered as the
            # top-level `agent_record` key the record service reads.
            "agent_record": agent_record_config_overrides(build_profile.agent_record),
            # The enabled watchdogs; no key at all when none is.
            "watchdogs": watchdog_config_overrides(build_profile.watchdogs),
            "facility": facility_fill,
            # Reads the render because the stand-in's probe channel is the sandbox
            # VA's: whatever the template put there is the fallback for a profile
            # that named none of its own.
            "virtual_accelerator": standin_config_overrides(
                build_profile.virtual_accelerator,
                {**build_profile.config, **facility_fill},
                _rendered_config(render_dir),
            ),
            # One set for the whole deployment, written into every render of it.
            "protected_paths": (
                {}
                if shared.protected_paths is None
                else {PROTECTED_PATHS_CONFIG_KEY: list(shared.protected_paths)}
            ),
        }
        derived = {
            key: value for block in derived_by_block.values() for key, value in block.items()
        }
        config_overrides = {**build_profile.config, **derived}
        if not build_profile.deploy_services:
            # An attached render deploys nothing of its own, so it states no
            # services either — whatever the preset's `config:` says about the
            # deploying shape. See _attached_service_overrides.
            config_overrides = _attached_service_overrides(config_overrides)
        if config_overrides:
            override_sources: dict[str, list[str]] = {}
            for key, value in config_overrides.items():
                block = next((b for b, entries in derived_by_block.items() if key in entries), None)
                for leaf in config_leaves({key: value}):
                    if block is not None:
                        override_sources[leaf] = [
                            recorder.derivation(block, _BLOCK_FIELDS.get(block))
                        ]
                    elif build_profile.config.get(key, _ABSENT_LEAF) is value:
                        override_sources[leaf] = recorder.profile_sources(leaf)
                    else:
                        override_sources[leaf] = [recorder.derivation("attached")]
            with recorder.step("derived:config", override_sources):
                _apply_config_overrides(render_dir, config_overrides)
            progress("  ✓ Applied %d config override(s)", len(config_overrides))
            for block, entries in derived_by_block.items():
                for key, value in entries.items():
                    if key not in config_overrides:
                        continue
                    progress("      %s: %s (from the profile's %s block)", key, value, block)

        # What an attached render is told about the services its host deploys —
        # the ports it publishes, the panel URLs its injectors derived — copied
        # from the deployment's own render (the Reach Contract,
        # osprey.deployment.reach). After the profile's overlay, because the
        # projection is gated on what THIS render switches on; before the
        # service injection and the Claude Code re-render, because a projected
        # block is what makes a server render at all (`graphdb_configured`).
        # A deploying project projects nothing: its injectors write the blocks.
        if not build_profile.deploy_services:
            if shared.host_config is not None:
                host_config, told_by = shared.host_config, "the hosting deployment's render"
            else:
                # Built alone, with no deployment in this repo: the profile extends
                # a deployment spelled by the same `config:` block, so this profile
                # rendered AS a deployment — the framework template's derived keys
                # with the profile's own `config:` laid over them, and the layout's
                # ports filled in for the service blocks it names — is what the
                # host says.
                #
                # `dispatch.tier` is judged against the deployment's own base,
                # never a tier-merged one: the deployment's render, the first of
                # every build, took this reading of the root profile and judged
                # the tier there. A tier's or app's render takes it with the
                # tier cleared, or the tier's own posture (admin's Config panel)
                # would be read as the base the dispatch tier inherits.
                host_profile = build_profile
                if not deployment and build_profile.dispatch is not None:
                    from dataclasses import replace

                    host_profile = replace(
                        build_profile, dispatch=replace(build_profile.dispatch, tier=None)
                    )
                host_config = _template_host_config(
                    shared,
                    host_profile,
                    project_name=project_name,
                    render_dir=render_dir,
                    profile_dir=repo_root,
                    context=context,
                    artifacts=effective_artifacts,
                )
                told_by = "the profile's own config rendered as a deployment"
            projected = attached_render_overrides(
                host_config,
                _rendered_config(render_dir),
                selected_panels=build_profile.web_panels or (),
            )
            # A `config:` spelling that contradicts the projection is refused;
            # one that agrees (inherited from the hosting profile, or laid over
            # the template's defaults when built alone) is the same fact.
            duplicate_errors = reach_override_errors(build_profile.config, projected)
            if duplicate_errors:
                raise BuildProfileError(
                    "Profile validation failed:\n  " + "\n  ".join(duplicate_errors)
                )
            if projected:
                with recorder.owning(recorder.derivation("attachment"), projected):
                    _apply_config_overrides(render_dir, projected)
                progress(
                    "  ✓ Told this attached render %d fact(s) about the host's services",
                    len(projected),
                )
                for key, value in projected.items():
                    progress("      %s: %s (from %s)", key, value, told_by)
            # A tab this profile selects (`web_panels:`) that the projection gave
            # no address — the host it was told about runs no such sidecar — would
            # otherwise vanish from the render without a word.
            tabless = selected_panel_errors(
                build_profile.web_panels or (), _rendered_config(render_dir), told_by=told_by
            )
            if tabless:
                raise BuildProfileError("Profile validation failed:\n  " + "\n  ".join(tabless))

        injected = _inject_services(
            build_profile,
            repo_root,
            render_dir,
            facility_name=context["facility_name"],
            app_manifests=shared.applications.manifests,
            recorder=recorder,
            live_switches=_deploys_live_switches(shared, build_profile),
        )
        if injected_out is not None:
            injected_out.extend(injected)

        # The panels the build writes as a page (the roster): the bundle goes
        # into this render, and the block that declares it into its config,
        # before the selection is projected onto the blocks below.
        panels_source = recorder.derivation("web_panels", "web_panels")
        with recorder.step(panels_source):
            built_panels = write_build_panels(
                build_profile.web_panels or (), build_profile.config, repo_root, render_dir
            )
        if built_panels:
            with recorder.owning(panels_source, built_panels):
                _apply_config_overrides(render_dir, built_panels)

        # What this render carries of the applications, before its panels are
        # told whether they show and its servers are persisted. An attached render
        # publishes no port of its own: the host's reading says where a panel is.
        app_panels: list[str] = []
        app_servers: dict[str, Any] = {}
        if shared.applications.manifests:
            login = _selection_key(repo_root, profile_path, render)
            app_reading = (
                _rendered_config(render_dir) if build_profile.deploy_services else host_config
            )
            with recorder.step(recorder.derivation("applications")):
                app_panels, app_servers = project_app_login(
                    render_dir,
                    shared.applications.manifests,
                    app_reading,
                    shared.applications.selections[login],
                    shared.applications.agents,
                )

        # The selection, projected. The tab strip is read from `web.panels` alone,
        # and by now every block this render will carry is there: the template's
        # own for a selected builtin, the profile's `config:` facts about a custom
        # panel, the facts a render inherits for a tab it excluded, the blocks the
        # injectors just wrote for a tab only a render selects. Each is told
        # whether THIS render shows it — the facts stay (a render cannot subtract
        # `config:`, and the Reach Contract copies addresses from the host's
        # render); only `enabled` moves, and it says one thing: selected here.
        projected_tabs = panel_selection_overrides(
            [
                *(build_profile.web_panels or ()),
                *app_panels,
                *admin_render_panels(_rendered_config(render_dir)),
            ],
            _rendered_config(render_dir),
        )
        if projected_tabs:
            with recorder.step(
                panels_source,
                {f"web.panels.{pid}.enabled": [panels_source] for pid in projected_tabs},
            ):
                apply_panel_selection(render_dir / "config.yml", projected_tabs)
            off = sorted(pid for pid, shown in projected_tabs.items() if not shown)
            if off:
                progress(
                    "  ✓ Switched off %d panel block(s) this profile does not select: %s",
                    len(off),
                    ", ".join(off),
                )

        # The ground truth every client loads is the rendered config, so this is
        # where a consumer switched on with nothing to dial is refused — for a
        # deployment that dropped a block its modules still use, and for an
        # attached render that was told nothing (a host, or a profile, that
        # deploys no such service) alike. AFTER the injectors: a deploying profile
        # that pins only `web.panels.events.path` has its `url` written by the
        # dispatch injector, and refusing before that would name a key the build
        # was about to write. The execution backend is read here for the same
        # reason: it is the render, not the profile, that a container loads.
        # The hooks this render selects from the library, a replacing path
        # counted as the artifact it replaces. Read from the selection the
        # render was made with: a profile that names no artifacts renders with
        # its bundle's own, hooks included.
        selected_hooks = library_selection("hooks", (effective_artifacts or {}).get("hooks", []))
        with recorder.step(recorder.derivation("execution_method")):
            execution_errors = _resolve_rendered_execution_method(render_dir)
        unrunnable = [
            *execution_errors,
            *reach_errors(_rendered_config(render_dir), repo_root=repo_root),
            *_incomplete_limits_errors(render_dir),
            *_archiver_settings_errors(render_dir),
            # The posture floor, for the third time the same reason: with the
            # app templates gone, a key the profile does not state is not a
            # template default any more — it is silence, and each of these six
            # has a reader that answers something regardless.
            *missing_posture_errors(_rendered_config(render_dir), selected_hooks),
        ]
        # The render is what the approval hook reads, so it is the render that
        # is held to these rules. A guarded tool put to a human in a profile that does not select the
        # approval hook would never be asked; the render is held to "asks ⇒ hook
        # selected" so config.yml alone answers whether a call is asked.
        # An approval switch that is not true or false would turn every prompt
        # off, or on, by truthiness; the render states a bool or nothing.
        check_approval_enabled(_rendered_config(render_dir))
        check_approval_hook_selected(_rendered_config(render_dir), selected_hooks)
        # A malformed review section would reach a session, and an enabled one
        # needs its hooks and a prompt the agent cannot have written.
        check_code_review(_rendered_config(render_dir), selected_hooks, repo_root)
        if unrunnable:
            raise BuildProfileError("Profile validation failed:\n  " + "\n  ".join(unrunnable))
        # And the runtime, for the same reason once more: the verbs that stop,
        # restart and preflight this deployment read the render, and must act on
        # the runtime that owns the containers rather than re-detect one. One
        # build has one runtime answer, asked by the deployment's render and
        # written into every render after it.
        with recorder.step(recorder.derivation("container_runtime")):
            _pin_rendered_container_runtime(
                render_dir, shared, deployment=deployment, progress=progress
            )
        # And who host launches send and record as, recorded once so the two
        # agree whichever account later runs them. The deployment's render
        # only: a render's runs in a container the compose file names.
        if deployment:
            identity_reading = _rendered_config(render_dir)
            with recorder.step(recorder.derivation("host_identity")):
                _record_host_identity(render_dir, identity_reading, said=shared.host_identity_said)

        applied = _apply_conventions(
            repo_root,
            render_dir,
            _resolve_context_roster(render_dir) if repair else None,
            extra_known=[
                profile_path.name,
                *root_entry_names(_profile_named_paths(shared, resolved)),
                *extra_known,
            ],
            excluded=resolved.excluded_artifacts,
            selected=render_convention_selections(build_profile),
        )
        if applied.copied:
            progress(
                "  ✓ Applied %d profile artifact(s): %s",
                applied.copied,
                ", ".join(f"{count} {key}" for key, count in sorted(applied.by_category.items())),
            )
            with recorder.step(recorder.derivation("conventions")):
                reg_count = _register_convention_artifacts(render_dir, applied)
            if reg_count:
                progress("  ✓ Registered %d profile artifact(s) in config.yml", reg_count)

        app_skills: dict[str, str] = {}
        if shared.applications.manifests:
            login = _selection_key(repo_root, profile_path, render)
            copied = _copy_app_skills(
                repo_root,
                render_dir,
                shared.applications.manifests,
                shared.applications.selections[login],
            )
            from osprey.apps.projection import login_skills

            app_skills = {
                skill: app
                for app, skill in login_skills(
                    shared.applications.manifests, shared.applications.selections[login]
                )
            }
            if copied:
                progress("  ✓ Applied %d application skill(s): %s", len(copied), ", ".join(copied))
            copied = _copy_app_agents(
                repo_root,
                render_dir,
                shared.applications.manifests,
                shared.applications.agents,
                shared.applications.selections[login],
            )
            if copied:
                progress("  ✓ Applied %d application agent(s): %s", len(copied), ", ".join(copied))

        # The limits database is the limits view, written below with the other
        # facility outputs; the render names it before anything reads the config.
        with recorder.step(recorder.derivation("limits_database")):
            _inject_limits_database(render_dir)

        # The render is on disk, so its config can resolve the two paths that are
        # relative to it: the corpus this render staged and the index derived
        # from it. Loaded once here and handed to the steps below.
        rendered = _rendered_config(render_dir)
        rendered["config_dir"] = str(render_dir)

        # The build's facility outputs, written before the search index and the
        # manifest so both are taken over a render that already carries them.
        from osprey.facility.views.outputs import render_facility_outputs

        render_facility_outputs(
            render_dir,
            shared.facility,
            rendered,
            facility_roots.machine,
            omitted_reported=shared.views_omitted_reported,
            built_databases=shared.views_built_databases,
            views_written=shared.views_written,
            content_dir=_content_dir(facility_roots),
            engines=shared.engines,
        )
        progress("  ✓ Wrote the facility file and its views")

        # The explorer and the keyword tool read the search index rather than the
        # corpus, so every render that seeds a graph store ships the index
        # derived from the same corpus, whatever its channel-finder paradigm.
        # Before the manifest write below, so the index is inside the render
        # when the checksums are taken.
        graph_target = _graph_index_target(render_dir, rendered, shared.graph_facts_reported)
        if graph_target is not None:
            _build_graph_index(shared, graph_target, progress)

        # The limits database is read here and not in the `unrunnable` gate above,
        # because it arrives with the conventions: the limits view is written into
        # the render after that gate, and the `database_path` the build names
        # resolves to that file. Same refusal shape as the gate.
        limits_errors = limits_database_errors(render_dir)
        if limits_errors:
            raise BuildProfileError("Profile validation failed:\n  " + "\n  ".join(limits_errors))

        mcp_servers = {**(build_profile.mcp_servers or {}), **app_servers}
        if mcp_servers:
            with recorder.step(recorder.derivation("mcp_servers", "mcp_servers")):
                _persist_mcp_servers(render_dir, mcp_servers)
            progress("  ✓ Persisted %d MCP server(s) to config.yml", len(mcp_servers))
        if build_profile.artifact_server:
            with recorder.owning(
                recorder.derivation("artifact_server", "artifact_server"),
                {"artifact_server": build_profile.artifact_server},
            ):
                _persist_artifact_server(render_dir, build_profile.artifact_server)
            progress("  ✓ Merged artifact_server overrides into config.yml")

    # After the last writer of the render's config and before the manifest, so
    # the manifest checksums the sources file with the rest of the render.
    recorder.write()

    if deployment:
        report_provider_credentials(render_dir, build_profile.provider, profile_dir=repo_root)
        report_inner_call_keys(_rendered_config(render_dir), render_dir, profile_dir=repo_root)

    manifest_context: dict[str, Any] = {
        "default_provider": build_profile.provider,
        "default_model": build_profile.model,
        # Absolute, and on every build: for the deployment this is the profile
        # the drift check re-hashes to decide whether `build/` still describes
        # the source; for a render it is the delta the render came from.
        "profile_path_abs": str(profile_path),
    }
    if build_profile.channel_finder_mode is not None:
        manifest_context["channel_finder_mode"] = build_profile.channel_finder_mode
    # The same three arguments the re-render below is handed, so the recorded
    # decision is the one that render makes.
    runtime_root_override = shared.runtime_root or str(repo_root)
    runtime_venv_dir = None if shared.runtime_root else shared.build_dir
    manifest_context[SETTINGS_DRAFT_OFFERED_KEY] = settings_draft_offered(
        runtime_root_override, runtime_venv_dir, shared.runtime_interpreter
    )
    manager.generate_manifest(
        project_dir=render_dir,
        project_name=project_name,
        recorded_preset=recorded_preset,
        context=manifest_context,
        artifacts=effective_artifacts,
        profile_path=str(profile_path),
    )
    _stamp_repo_manifest(render_dir, repo_root, profile_path, key_digests=deployment)

    # The deployment's instruction pieces (agent/rules/, agent/context/), loaded
    # once for this render's login: the render places them, and its pieces
    # record lists them. A login's render is a web terminal's and reads the
    # shared base text unless its login file turns `seed_base` off; it holds
    # the own text of every person whose card runs it.
    from osprey.deployment.web_terminals.render_naming import reads_shared_base

    from .profile_conventions import load_deployment_pieces

    own_render = profile_path.parent == repo_root
    pieces = load_deployment_pieces(
        repo_root,
        login=ROOT_LOGIN if own_render else profile_path.stem,
        people=() if own_render else _render_people(shared, render or profile_path.stem, person),
        web_terminal_base=not own_render and reads_shared_base(profile_path),
    )
    if app_skills:
        pieces = dataclasses.replace(pieces, app_skills=app_skills)
    manager.regenerate_claude_code(
        render_dir,
        pieces=pieces,
        project_root_override=runtime_root_override,
        # The venv is at its final path in the output zone and only joins the
        # staged tree during the swap, so the tree being written has none to
        # find. Not named for a --runtime-root render: the venv that exists at
        # run time is then the other machine's, not this one's.
        runtime_venv_dir=runtime_venv_dir,
        # ...and when the caller KNOWS that other machine's interpreter, the
        # derivation is not consulted at all. Without this, every server command
        # and every hook command in a container render names this host's venv.
        runtime_interpreter=shared.runtime_interpreter,
    )
    progress("  ✓ Re-rendered Claude Code artifacts")
    if deployment and not shared.runtime_root:
        # Once per build: a copy's drift is the same in every login's record.
        _warn_piece_drift(render_dir)

    validation_errors = validate_agent_tools_against_permissions(render_dir)
    if validation_errors:
        raise BuildProfileError(
            "Agent tool/permission drift detected:\n  " + "\n  ".join(validation_errors)
        )
    try:
        # Reachability: a provider base_url still spelled "${VAR}" is
        # deferred, because this render may start on another host (a container
        # image is built here and handed its gateway there), so the reference
        # is the render's contract with its runtime. The launch paths resolve
        # it for real and refuse by name when nothing supplies it. The OTLP
        # block is a launch's, never a build's, so it is not resolved here.
        spec = load_provider_spec(
            render_dir,
            include_telemetry=False,
            defer_unresolved_base_url=True,
        )
    except ValueError as e:
        raise BuildProfileError(str(e)) from e

    if spec is not None:
        # Every pin names an agent and is the model that agent's file runs. Checked
        # against the finished render: a claimed or profile agent file is copied
        # rather than rendered, so only its own frontmatter decides its model.
        from osprey.registry.mcp import FRAMEWORK_AGENTS

        rendered_claude_code = _rendered_config(render_dir).get("claude_code") or {}
        pin_errors = agent_model_pin_errors(
            render_dir / ".claude" / "agents",
            spec.agent_models,
            {
                *FRAMEWORK_AGENTS,
                *(rendered_claude_code.get("agents") or {}),
                # An application's agent is the deployment's wherever its app is hidden.
                *(a.name for agents in shared.applications.agents.values() for a in agents),
            },
        )
        if pin_errors:
            raise BuildProfileError("Agent model pins do not apply:\n  " + "\n  ".join(pin_errors))
        _warn_model_facts(spec, shared.model_facts_reported)

    return render_dir


def _warn_model_facts(spec: Any, reported: set[str]) -> None:
    """Warn, once per build, where the models the render names differ from the served list.

    Three facts, each promoted through :func:`osprey.cli.output.warn_fact`
    because the altitude gate keeps raw warnings off the terminal while the
    build draws its phases: alias-map keys that are not Claude Code alias
    names and are ignored, Claude Code aliases that run the main model because
    the provider serves no model of their family, and configured ids the
    provider's served list does not carry, which are used as written.

    Args:
        spec: The render's resolved provider spec.
        reported: The facts this build has already stated
            (:attr:`_SharedRenderInputs.model_facts_reported`). A fact in it is
            logged at DEBUG instead of repeated by every render pass.
    """
    from osprey.agent_runner.provider_env import (
        ALIAS_SUBSTITUTION_REMEDY,
        DROPPED_ALIAS_KEY_REMEDY,
        alias_substitution,
        dropped_alias_key_facts,
        unserved_model_ids,
    )

    from . import output

    facts: list[tuple[str, str | None, str | None]] = [
        (sentence, None, DROPPED_ALIAS_KEY_REMEDY) for sentence in dropped_alias_key_facts(spec)
    ]
    substitution = alias_substitution(spec)
    if substitution:
        facts.append((substitution, None, ALIAS_SUBSTITUTION_REMEDY))
    unserved = unserved_model_ids(spec)
    if unserved:
        facts.append(
            (
                f"'{spec.provider}' does not list {', '.join(unserved)}; "
                "they are used as configured.",
                f"It serves {', '.join(spec.served_models)}.",
                None,
            )
        )
    for summary, detail, remedy in facts:
        if summary in reported:
            logger.debug(summary)
            continue
        reported.add(summary)
        output.warn_fact(logger, summary, detail, remedy)


def _warn_piece_drift(render_dir: Path) -> None:
    """Print the drift line of the render's pieces record, when a copy is stale.

    The record is the one place a copy's drift is decided
    (:func:`~osprey.cli.profile_conventions.deployment_piece_drift_line`).

    Args:
        render_dir: The render whose pieces record was just written.
    """
    from . import output
    from .build_persistence import read_pieces_record
    from .profile_conventions import deployment_piece_drift_line

    line = deployment_piece_drift_line(read_pieces_record(render_dir) or {})
    if line is not None:
        output.warn_fact(logger, line)


def _warn_facility_build(warnings: Iterable[FacilityBuildWarning]) -> None:
    """Print the facility build's warnings, one each.

    They go through ``warn_fact`` because the altitude gate keeps raw warnings
    off the terminal while the build draws its phases; the build made them
    once, so each prints once.

    Args:
        warnings: The warnings of a clean facility build, in the order found.
    """
    from . import output

    for warning in warnings:
        output.warn_fact(logger, warning.summary, None, warning.remedy)


def _layer_files(repo_root: Path) -> list[tuple[ProfileKind, Path]]:
    """Every layer file a build of *repo_root* renders a project for.

    :func:`~osprey.cli.profile_root.layer_files` — the direct children of
    ``tiers/`` — which is the same listing the content-hash fold and the
    staleness digests read through
    :func:`~osprey.cli.build_profile_merge.profile_inputs`. The build and the
    fingerprint have to agree exactly: a file the fingerprint covers but the
    render skips would make an edit to it refuse the next start with nothing to
    re-render; a file the render picks up but the fingerprint misses would let
    an edit to it ship silently.

    Returns an empty list when there is no layer directory, which is what keeps
    a repo without layers rendering exactly what it rendered before.

    Raises:
        BuildProfileError: When a layer does not anchor back at *repo_root*
            (see the containment check below), or two layer files share a
            name, which would render two projects into one directory.
    """
    from .profile_root import layer_files, resolve_profile_root

    layers = layer_files(repo_root)

    # The property the rest of this rests on: a file found in a layer directory
    # must be read AS a layer over THIS repo's profile. The enumeration is
    # lexical and cannot see a symlink; root discovery resolves one. So a layer
    # symlinked in from elsewhere, or a symlinked layer directory, would
    # otherwise be read as a standalone profile — rendering a hollow project
    # with none of this repo's data tree, conventions or secrets — or as a layer
    # over a different facility's profile, and either way reporting nothing. The
    # fingerprint folds the same files without resolving them, so a build that
    # walked past this would also be stamping a hash over material it never
    # rendered from.
    seen: dict[str, Path] = {}
    for _kind, layer in layers:
        anchored_root, anchored_kind = resolve_profile_root(layer)
        if not anchored_kind.is_layer or anchored_root != repo_root:
            landed = (
                f"a layer over the profile at {anchored_root}"
                if anchored_kind.is_layer
                else f"a standalone profile at {anchored_root}"
            )
            raise BuildProfileError(
                f"{layer} resolves to {landed}, not a layer over this repo's own "
                f"{PROFILE_FILENAME} at {repo_root}. A symlinked layer file, or a "
                f"symlinked {layer.parent.name}/ directory, does this: it would be "
                "built without this deployment's data tree, conventions and secrets, "
                f"or over somebody else's. Keep every layer a real file inside "
                f"{layer.parent}."
            )
        twin = seen.setdefault(layer.stem, layer)
        if twin != layer:
            raise BuildProfileError(
                f"{twin} and {layer} share the name {layer.stem!r}, and a layer's "
                "project is named by its file, so both would render into one "
                "directory. Keep one of them: rename the other, or delete it."
            )
    return layers


def _layer_render(
    shared: _SharedRenderInputs,
    layer: Path,
    *,
    host_profile: BuildProfile,
    person: Any = None,
) -> Any:
    """The resolved profile one tier file's renders are made from.

    The one place a layer file is turned into what its renders are made from,
    so the host-side render and the image copy of it, and every group of the
    file, cannot disagree about it. Each group's project is named by
    :func:`_logins`.

    A login is the deployment's own agent at one access level, so its render
    records the deployment's preset: the packaged trees it copies and the preset
    its manifest is stamped with are the deployment's. The login file's own
    ``provenance:`` block says which bundled login it was materialized from,
    which is a fact about that file for ``osprey validate`` and not a preset the
    build could copy anything from.

    A person's render is their access level's login with their person file
    (*person*, a :class:`~osprey.cli.build_profile_load.PersonDocument`) laid
    over it. Its project is named after the person by :func:`_persons`.

    Returns:
        The tier file's ``LoadedProfile``, the person's file laid over it when
        *person* is given.
    """
    from dataclasses import replace

    from .build_profile import resolve_build_document
    from .build_profile_canopy import without_unstaged_panel

    resolved = resolve_build_document(
        layer, None, shared.profile_overlays, track_provenance=True, person=person
    )
    profile = replace(resolved.profile, provenance=host_profile.provenance)
    # Not a dataclass field, so `replace` does not carry it: set it here.
    profile.inherited_preset = host_profile.inherited_preset
    resolved = replace(resolved, profile=profile)
    canopy_kept = without_unstaged_panel(
        resolved.profile, shared.repo_root, staging_runs=shared.staging_runs
    )
    if canopy_kept is not resolved.profile:
        resolved = replace(resolved, profile=canopy_kept)
    return resolved


def _profile_named_paths(shared: _SharedRenderInputs, resolved: Any) -> tuple[str, ...]:
    """The protected-path entries a render's unknown-entry warning reads.

    A root entry a profile key names is no typo, and the emitter is the one
    enumeration of those keys. The build's set covers the deployment and every
    login; a render that belongs to no build has none, so its own profile's
    entries are computed here.

    Raises:
        BuildProfileError: For a render that belongs to no build, when a
            protected path lies inside the agent data zone.
    """
    if shared.protected_paths is not None:
        return shared.protected_paths
    from osprey_connectors.workspace import DEFAULT_AGENT_DATA_BASE_DIR

    from .build_protected_paths import emit_protected_paths

    return emit_protected_paths(
        [resolved],
        deployment_root=shared.repo_root,
        agent_data_root=Path(DEFAULT_AGENT_DATA_BASE_DIR),
    ).entries


def _with_protected_paths(
    shared: _SharedRenderInputs, resolved: Any, *, project_name: str
) -> _SharedRenderInputs:
    """*shared* carrying the build's render groups and the deployment's protected-path set.

    The tier files are resolved once, here, before any render, and the set is
    the union across the deployment's profile (*resolved*) and every tier file,
    so each render of the build writes the same set. Each note and each undecided key
    the emitter reports is printed; neither stops the build.

    The deployment's person files are bound, judged and resolved here too
    (:func:`_persons`). A person file cannot add a protected path, so the set
    is the deployment's and the logins' alone.

    Raises:
        BuildProfileError: When a protected path lies inside the agent data
            zone, a login does not resolve, or a person file is refused.
    """
    from osprey_connectors.workspace import DEFAULT_AGENT_DATA_BASE_DIR

    from . import output
    from .build_protected_paths import emit_protected_paths

    logins = _logins(shared, project_name=project_name, host_profile=resolved.profile)
    # One entry per tier file: its groups share one resolved profile.
    tier_files = {file: login for _group, file, _project, login in logins}
    found = emit_protected_paths(
        [resolved, *tier_files.values()],
        deployment_root=shared.repo_root,
        agent_data_root=Path(DEFAULT_AGENT_DATA_BASE_DIR),
    )
    for note in found.notes:
        output.note(note)
    values_by_key: dict[str, list[str]] = {}
    for undecided in found.undecided:
        values_by_key.setdefault(undecided.key, []).append(undecided.value)
    for key, values in values_by_key.items():
        output.note(
            f"⚠ {key} states a path ({', '.join(values)}) that OSPREY does not know "
            "as a path, so it is not protected: agent code the python executor runs "
            "may write to it."
        )
    persons = _persons(shared, logins, project_name=project_name, host_profile=resolved.profile)
    return shared._replace(logins=logins, persons=persons, protected_paths=found.entries)


def _logins(
    shared: _SharedRenderInputs,
    *,
    project_name: str,
    host_profile: BuildProfile,
) -> tuple[tuple[str, Path, str, Any], ...]:
    """Every render group of the build as ``(group, file, project, resolved)``.

    One entry per group of :attr:`DeploymentApps.groups`, in their order: the
    group's name, the tier file it renders from, its project name and that
    file resolved over ``profile.yml``. Each tier file is resolved once, by
    :func:`_layer_render`, and shared by all its groups: a group differs from
    its tier's base in its applications alone, which its selection carries.

    The project name is
    :func:`~osprey.deployment.web_terminals.render_naming.render_project`'s, the
    same call the render projection
    (:func:`~osprey.deployment.web_terminals.render_naming.render_projection`)
    makes when it writes ``modules.web_terminals.renders.<name>`` into the
    deployment's config, which is how the deploy finds this render.

    The build's own resolution when it has one (:attr:`_SharedRenderInputs.logins`),
    so every render made from a tier file renders what the protected-path set
    was computed from.

    Raises:
        BuildProfileError: As :func:`_layer_files` and :func:`_layer_render`
            do, or when a group names a tier file the repo does not hold.
    """
    from osprey.deployment.web_terminals.render_naming import render_project

    if shared.logins is not None:
        return shared.logins
    layers = {layer.stem: layer for _kind, layer in _layer_files(shared.repo_root)}
    resolved_files: dict[str, Any] = {}
    logins: list[tuple[str, Path, str, Any]] = []
    for group in shared.applications.groups:
        layer = layers.get(group.tier_file)
        if layer is None:
            raise BuildProfileError(
                f"The render {group.name!r} is made from the tier file "
                f"{group.tier_file!r}, which {shared.repo_root} does not hold."
            )
        if group.tier_file not in resolved_files:
            resolved_files[group.tier_file] = _layer_render(
                shared, layer, host_profile=host_profile
            )
        project, _ = render_project(project_name, group.name)
        logins.append((group.name, layer, project, resolved_files[group.tier_file]))
    return tuple(logins)


def _derived_person_renders(
    config: Mapping[str, Any], project_name: str, repo_root: Path | None
) -> dict[str, dict[str, Any]]:
    """The ``renders`` keys of the deployment's person renders, beside its logins'.

    One dotted ``modules.web_terminals.renders.<person>`` key per person render
    (:func:`~osprey.deployment.web_terminals.render_naming.person_projection`).
    Written into the deployment's own render only: a login's render serves no
    web terminal, and the authored view lists no person render.
    """
    from osprey.deployment.web_terminals.render_naming import RENDERS_KEY, person_projection

    from .build_profile_emit import effective_web_terminals

    if repo_root is None:
        return {}
    return {
        f"{RENDERS_KEY}.{name}": entry
        for name, entry in person_projection(
            Path(repo_root), project_name, effective_web_terminals(config)
        ).items()
    }


def _persons(
    shared: _SharedRenderInputs,
    logins: Sequence[tuple[str, Path, str, Any]],
    *,
    project_name: str,
    host_profile: BuildProfile,
) -> tuple[tuple[Path, str, Path, str, Any], ...]:
    """Every person file of the build as ``(file, group, tier file, project, resolved)``.

    Each file under ``users/`` is bound, read and judged over its access
    level's resolved login — the one this build renders that level from
    (:func:`~osprey.cli.build_profile_person.judge_person_files`) — and over
    the applications of the render group the person's card is in, so a person
    shown an application by name is judged with it. Only when every file of
    the deployment is accepted is each resolved (:func:`_layer_render`) and
    named after the person
    (:func:`~osprey.deployment.web_terminals.render_naming.render_project`);
    *group* is the render group whose application selection the person's
    render carries. The refusals are the sentences ``osprey
    validate`` prints for the same files, the per-user text under
    ``agent/context/`` among them, judged even when there is no person file.

    Raises:
        BuildProfileError: Naming every refused person file, before any render
            is written, so the previous ``build/`` stays as it was.
    """
    from osprey.deployment.web_terminals.render_naming import render_project

    from .build_profile_emit import effective_web_terminals
    from .build_profile_person import access_level_apps, judge_person_files
    from .profile_root import ProfileKind, layer_files, person_files

    repo_root = shared.repo_root
    try:
        files = person_files(repo_root)
    except BuildProfileError as e:
        raise BuildProfileError(f"Profile validation failed:\n  {e}") from e
    tier_files = {
        layer.stem: layer for kind, layer in layer_files(repo_root) if kind is ProfileKind.TIER
    }
    renders = {file: resolved for _group, file, _project, resolved in logins}
    card_render = shared.applications.card_render
    errors, accepted = judge_person_files(
        files,
        effective_web_terminals(host_profile.config),
        tier_stems=set(tier_files),
        card_render=card_render,
        level_inputs=lambda level, render: (
            renders[tier_files[level]],
            access_level_apps(shared.applications, render),
        ),
        repo_root=repo_root,
    )
    if errors:
        raise BuildProfileError("Profile validation failed:\n  " + "\n  ".join(errors))
    persons = []
    for name, level, person in accepted:
        resolved = _layer_render(
            shared, tier_files[level], host_profile=host_profile, person=person
        )
        project, _ = render_project(project_name, name)
        persons.append(
            (files[name], card_render.get(name, level), tier_files[level], project, resolved)
        )
    return tuple(persons)


def _render_people(shared: _SharedRenderInputs, render: str, person: str | None) -> tuple[str, ...]:
    """The people whose own text render group *render* holds, in name order.

    A person's render holds that person's. A group's render holds the text of
    every card the group runs, but for a card with a person file, which runs
    its own render.
    """
    if person is not None:
        return (person,)
    own = {file.stem for file, *_ in shared.persons or ()}
    return tuple(
        sorted(
            card
            for card, group in shared.applications.card_render.items()
            if group == render and card not in own
        )
    )


def _render_projects(
    shared: _SharedRenderInputs,
    zones: _RenderZones,
    project_name: str,
    *,
    host_profile: BuildProfile,
    selections_out: set[str] | None = None,
) -> list[Path]:
    """Render ``build/<project_name>-<name>/`` for every render group.

    Logins are rendered HERE, by the build, and nowhere else. No start
    verb renders one: ``build/`` is the complete account of what a deploy will
    run, and a render appearing at ``osprey up`` would make that false exactly
    when it mattered: an operator whose tier file changed would get a fresh tier
    beside a stale deployment, from a start that re-rendered half the stack.

    Into the STAGED tree, so these projects transit the atomic swap with
    everything else (:func:`_swap_in_render`): a login that will not
    resolve fails the whole build and leaves the previous ``build/`` exactly as
    it was. Never a half-written set.

    Every tier file's base group is rendered whether the roster references it
    or not: the roster decides which renders are *deployed*, ``tiers/`` and the
    root app lines decide which exist — one per group
    (:attr:`DeploymentApps.groups`), each a tier file rendered with its group's
    application selection. See :func:`_logins` for how each one is named and
    resolved.

    Every accepted person file (:attr:`_SharedRenderInputs.persons`) is
    rendered too, to ``build/<project_name>-<person>/``.

    ``selections_out``, when given, collects every convention artifact a
    render's lists select, for the build's report of the ones none does.

    Returns:
        The render directories, for the runtime-state prune.
    """
    from .profile_conventions import render_convention_selections, unknown_root_entries

    logins = _logins(shared, project_name=project_name, host_profile=host_profile)
    if not logins:
        return []
    # A person's render is stamped like their access level's: its manifest
    # names the login file it is built from, not the person file. It carries
    # the application selection of the group the person's card is in.
    renders = [
        *((group, None, layer, project, resolved) for group, layer, project, resolved in logins),
        *(
            (group, file.stem, tier_file, project, resolved)
            for file, group, tier_file, project, resolved in shared.persons or ()
        ),
    ]

    # Already warned about once, by the deployment's own render. The entries are
    # a property of the repo root, so every render after the first would report
    # the same list again.
    already_warned = unknown_root_entries(shared.repo_root)

    from .build_profile_start import login_start_errors, login_start_where

    rendered: list[Path] = []
    for group, person, layer, project, resolved in renders:
        logger.debug("  Rendering %r (tier %r) → %s/", person or group, layer.stem, project)
        if selections_out is not None:
            selections_out.update(render_convention_selections(resolved.profile))
        render_dir = _render_project(
            shared,
            resolved,
            profile_path=layer,
            project_name=project,
            output_dir=zones.stage,
            deployment=False,
            progress=logger.debug,
            extra_known=already_warned,
            render=group,
            person=person,
        )
        # A login's start and own targets must be targets its render configures; the connector
        # table is the deployment's, so the render is what can answer.
        try:
            layer_rel = layer.relative_to(shared.repo_root).as_posix()
        except ValueError:
            layer_rel = str(layer)
        start_errors = login_start_errors(
            _rendered_config(render_dir), login_start_where(layer, layer_rel)
        )
        if start_errors:
            raise BuildProfileError(start_errors[0])
        rendered.append(render_dir)
    return rendered


def _mount_top(repo_root: Path, machine: PurePosixPath) -> PurePosixPath | None:
    """The mount top of a machine root: its nearest ancestor holding a ``.git`` entry.

    Searched from the machine root itself upward, and strictly below the
    repository root, which holds the deployment's own ``.git`` and so is never
    a mount top. ``None`` for an unversioned machine directory.

    :param repo_root: The deployment repository root.
    :param machine: The machine root, relative to ``repo_root``.
    """
    for candidate in (machine, *machine.parents):
        if candidate == PurePosixPath("."):
            return None
        if (repo_root / candidate / ".git").exists():
            return candidate
    return None


def _stage_source_zone(
    repo_root: Path,
    image_root: Path,
    *,
    build_inputs: Sequence[Path],
    machine: Path | None = None,
    left_out: Sequence[Path] = (),
) -> None:
    """Copy the repo's SOURCE zone into the container repo being assembled.

    A container image carries a deployment repo, so it carries the repo's
    source, not just its render. Two things need it, and both are load-bearing:

    * ``profile.yml`` is the repo marker. Every repo-scoped verb — the image's
      own ``CMD`` among them — finds its deployment by walking up to one
      (:func:`~osprey.cli.repo_resolver.find_repo_root`), with no container
      exception, so an image without one boots into a repo-not-found refusal.
    * the rest is what the drift fingerprint folds. ``check_drift`` recomputes
      it from the source beside the render
      (:func:`~osprey.cli.build_profile_merge.profile_inputs` lists every
      input it folds), and a container carrying the profile alone reports its own
      untouched build as DRIFTED, naming files nobody edited.

    Copied by EXCLUSION rather than by naming what to take: everything at the
    repo root that is not a derived zone, git's own directory, a secret, the
    repo's own Claude Code files, or a path the repo's own root
    ``.dockerignore`` names. A list of wanted names would be a second
    enumeration of the fold's inputs, and the day the two disagreed a container
    would report false drift — the exact failure this exists to prevent.
    Excluding is a superset by construction, so it cannot drift from the fold;
    it is also just the truth, since the source zone is what a fresh clone of
    this repo holds, less the files that are for the person editing it.

    The repo's ``.dockerignore`` carries Docker's meaning for a file at the
    context root, which this copy of the repo root becomes: patterns anchored at
    the repo root, read by :func:`_matches_ignore_pattern`. It is consumed here
    and not copied, so an excluded path never enters the context, and three
    invariants hold whatever it says:

    * it only subtracts. Its patterns decide among the entries that survive
      OSPREY's own exclusions, so a ``!`` line cannot bring back a secret, git's
      directory or the repo's Claude Code files;
    * it never removes a build input. A pattern excluding a path that equals,
      lies under or contains one of ``build_inputs`` raises, because an image
      without that file is no longer the source its render came from;
    * it never removes a format stamp. The deployment's
      (:data:`~osprey.upgrade.stamp.DEPLOYMENT_STAMP`) always travels, and a
      ``.osprey-format`` travels with the directory it lies in. A pattern
      naming one is no error: without its stamp a tree reads as the oldest
      format, and the container would refuse a repository the host accepts.

    ``.env`` is excluded HERE, not left to the image's ``.dockerignore``: this
    copy decides what the build context contains at all, and a secret that never
    enters the context cannot be baked in by a later pattern that fails to match
    it at the depth it landed.

    The repo's own Claude Code files
    (:data:`~osprey.cli.profile_conventions.REPO_CLAUDE_CODE_ENTRIES`) are left
    out at the root and only at the root. The image's agent runs in ``build/``,
    one level down, and would otherwise load the repo's developer ``CLAUDE.md``
    as an ancestor in every session. It is done here rather than by a
    ``.dockerignore`` pattern because those patterns match at every depth in
    this context and would also delete the render's own ``build/CLAUDE.md`` and
    ``build/.claude/``. None of the four is a fold input, so the copy is still a
    superset of what the fingerprint folds.

    Version-control metadata never enters the image: git's own directory at the
    root, and a ``.git`` file or directory at any depth below it
    (:func:`~osprey_facility.roots.is_vcs_metadata`), such as a submodule's.

    A mounted machine root (``machine``) may live inside a mounted repository
    of its own, a submodule or a nested clone carrying its own profile,
    ``build/``, ``var/`` and ``.claude/``. Its **mount top** (:func:`_mount_top`)
    is the nearest ancestor of the machine root, strictly below the repo root,
    that holds a ``.git`` entry. Below the mount top only the path down to the
    machine root is copied, so none of the mount's own files reach the image.
    An unversioned machine directory has no mount top and drops nothing extra.

    A facility tree of another repository that only overlays this host does not
    build name (``left_out``) is not copied, wherever a directory or a link
    reaches it. The image holds no ``.git``, so nothing in it would show that
    the tree is another repository's, and the container would refuse to start
    over a format this host only warns about. A build input inside such a tree
    stays, with the folders leading to it. A link that is itself part of a build
    input is copied as what it is there.

    :param repo_root: The deployment repo whose source zone this is.
    :param image_root: The container repo root being assembled.
    :param build_inputs: Repo-relative paths the build reads (the fold's inputs
        and the repo marker); the repo's ``.dockerignore`` may not exclude them.
    :param machine: The mounted machine root relative to ``repo_root``
        (:func:`_image_machine_input`), or ``None`` when the profile mounts none.
    :param left_out: The resolved roots of the facility trees no image holds
        (:func:`_image_left_out_trees`).
    :raises BuildProfileError: When a ``.dockerignore`` pattern excludes a build
        input.
    """

    from osprey.upgrade.stamp import DEPLOYMENT_STAMP
    from osprey_facility.format_stamp import FORMAT_STAMP_NAME
    from osprey_facility.roots import is_vcs_metadata

    from .profile_conventions import REPO_CLAUDE_CODE_ENTRIES, REPO_DOCKERIGNORE_FILENAME

    ignore_file = repo_root / REPO_DOCKERIGNORE_FILENAME
    patterns = (
        _read_ignore_patterns(ignore_file.read_text(encoding="utf-8"))
        if ignore_file.is_file()
        else []
    )
    descend_excluded = any(pattern.startswith("!") for pattern in patterns)
    protected = [PurePosixPath(path.as_posix()) for path in build_inputs]
    excluded: list[str] = []
    descended: list[str] = []
    stamps: list[str] = []

    def _in_build_input(path: PurePosixPath) -> bool:
        return any(path == kept or kept in path.parents for kept in protected)

    def _touches_build_input(path: PurePosixPath) -> bool:
        # A build input, part of one, or a folder leading to one.
        return _in_build_input(path) or any(path in kept.parents for kept in protected)

    def _excludes(relative: str) -> bool:
        pattern = _excluding_pattern(relative, patterns)
        if pattern is None:
            return False
        if _touches_build_input(PurePosixPath(relative)):
            raise BuildProfileError(
                f"`.dockerignore` pattern `{pattern}` excludes `{relative}`, which the "
                "build reads; narrow the pattern so the image keeps it."
            )
        excluded.append(relative)
        return True

    def _skipped(relative: str, *, is_dir: bool) -> bool:
        # An excluded directory is skipped whole unless a `!` line could keep
        # something below it; then its entries are decided one by one.
        if not _excludes(relative):
            return False
        if is_dir and descend_excluded:
            descended.append(relative)
            return False
        return True

    machine_path = PurePosixPath(machine.as_posix()) if machine is not None else None
    mount_top = _mount_top(repo_root, machine_path) if machine_path is not None else None

    def _off_mount_path(prefix: PurePosixPath, name: str) -> bool:
        # Between the mount top and the machine root, only the next step down.
        if mount_top is None or machine_path is None:
            return False
        if prefix != mount_top and mount_top not in prefix.parents:
            return False
        if prefix not in machine_path.parents:
            return False
        return name != machine_path.parts[len(prefix.parts)]

    own_root = repo_root.resolve()
    # Where the walk met a tree of `left_out`, and the root that tree really has.
    foreign_trees: dict[PurePosixPath, Path] = {}

    def _left_out(path: PurePosixPath) -> bool:
        # Whether the entry belongs to a tree of `left_out` and to no build input.
        # A build input is named where it really lies, so links are followed to compare.
        if not left_out or _in_build_input(path):
            return False
        tree = next((tree for tree in foreign_trees if tree in path.parents), None)
        if tree is None:
            source = repo_root / path
            if not source.is_dir() or source.resolve() not in left_out:
                return False
            tree = path
            foreign_trees[tree] = source.resolve()
        place = foreign_trees[tree] / path.relative_to(tree)
        return not any(
            own_root in real.parents
            and _touches_build_input(PurePosixPath(real.relative_to(own_root).as_posix()))
            for real in (place, place.resolve())
        )

    def _is_stamp(relative: str) -> bool:
        # Held back from the copy: whether it travels is known once its directory stands.
        path = PurePosixPath(relative)
        if path.name != FORMAT_STAMP_NAME or not (repo_root / path).is_file():
            return False
        stamps.append(relative)
        return True

    def _ignore(directory: str, names: list[str]) -> set[str]:
        relative = PurePosixPath(Path(directory).relative_to(repo_root).as_posix())
        prefix = relative.as_posix()
        return {
            name
            for name in names
            if name.startswith(".env")
            or is_vcs_metadata(PurePosixPath(name))
            or _off_mount_path(relative, name)
            or _left_out(relative / name)
            or _is_stamp(f"{prefix}/{name}")
            or _skipped(f"{prefix}/{name}", is_dir=(Path(directory) / name).is_dir())
        }

    for entry in sorted(repo_root.iterdir()):
        if (
            entry.name in _NON_SOURCE_ROOT_ENTRIES
            or entry.name in REPO_CLAUDE_CODE_ENTRIES
            or entry.name.startswith(".env")
            or entry.name == REPO_DOCKERIGNORE_FILENAME
        ):
            continue
        if _left_out(PurePosixPath(entry.name)):
            continue
        if _skipped(entry.name, is_dir=entry.is_dir()):
            continue
        target = image_root / entry.name
        if entry.is_dir():
            shutil.copytree(entry, target, symlinks=False, ignore=_ignore)
        else:
            shutil.copy2(entry, target)
    # An excluded directory that was descended keeps only what a `!` line kept.
    for relative in sorted(descended, key=lambda path: path.count("/"), reverse=True):
        directory = image_root / relative
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    for relative in stamps:
        if (image_root / relative).parent.is_dir():
            shutil.copy2(repo_root / relative, image_root / relative)
    if (repo_root / DEPLOYMENT_STAMP).is_file():
        (image_root / DEPLOYMENT_STAMP).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_root / DEPLOYMENT_STAMP, image_root / DEPLOYMENT_STAMP)
    if ignore_file.is_file():
        logger.debug("%d path(s) kept out of the image by %s", len(excluded), ignore_file)


def _strip_secrets(image_root: Path) -> None:
    """Remove every ``.env`` from the container repo — at any depth.

    The repo's ``.env`` is the deployment's whole secret store and it is a
    HOST file: compose reads it and mounts what the containers need. An image
    must never hold one — secrets reach a container at run time, through
    ``--env-file`` / ``env_file:``. This sweeps the assembled tree for any, at
    any depth, whatever wrote it.

    Deliberately a sweep rather than a rule about who writes what. Two things
    already keep secrets out — :func:`_stage_source_zone` copies no ``.env`` in,
    and the context-root ``.dockerignore``
    (:func:`_write_image_context_dockerignore`) excludes them at every depth —
    and this is the third, the one that does not depend on either of the others
    having anticipated where a secret came from. Cheap, and the failure it
    guards is a facility's provider keys inside a distributable image.

    Done on the tree rather than left to the ``.dockerignore`` alone because a
    file that never enters the build context cannot be baked in by a pattern
    that failed to match it — and patterns here are easy to get wrong, since
    this context has depth and a root-anchored one matches nothing at it.

    ``.env.example`` stays. It carries no secrets, documents what an operator has
    to supply, and the shipped ``.dockerignore`` already makes that exception.
    """
    for path in image_root.rglob(".env*"):
        if path.is_file() and is_secret_file(path.name):
            path.unlink()


def _strip_published_passwords(image_root: Path) -> None:
    """Delete every roster entry's ``password:`` from the container repo's profile files.

    A published starting password is a deploy input: ``osprey up`` reads it from
    the host's ``profile.yml`` and stores its hash in ``.env.auth``. Nothing in
    a container reads it, so the copy of the profile an image is built from
    does not carry it, as no rendered ``config.yml`` does
    (:func:`~osprey.cli.build_persistence._apply_config_overrides`).

    Covers every file that can declare the roster: ``profile.yml``, each
    variant overlay under ``profiles/`` whether or not this host selects it,
    and each login file under ``tiers/``. Only the key and its value are cut
    from the text
    (:func:`~osprey.deployment.web_terminals.roster.profile_text_without_roster_passwords`);
    a file with no roster password is left byte for byte as it was copied.

    Run before the manifest is stamped (:func:`_relocate_container_manifest`),
    so the fingerprint the container recomputes is the one taken over the file
    it holds. That stamp is the image's own: it differs from the host's
    fingerprint exactly when a roster publishes a password.

    The saved copy of the presets under ``.osprey/`` is not a declaration of
    this deployment's roster and keeps the demo logins OSPREY ships.

    Raises:
        BuildProfileError: A password cannot be cut from a file cleanly, so the
            copy cannot be shown to carry none.
    """
    from osprey.deployment.web_terminals.roster import (
        ROSTER_PASSWORD_KEY,
        profile_text_without_roster_passwords,
    )
    from osprey.utils.workspace import TIERS_DIRNAME

    from .variant_selection import VARIANT_DIRNAME

    candidates = [image_root / PROFILE_FILENAME]
    for directory in (VARIANT_DIRNAME, TIERS_DIRNAME):
        candidates.extend(sorted((image_root / directory).glob("*.yml")))
    for path in candidates:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if ROSTER_PASSWORD_KEY not in text:
            continue
        try:
            stripped = profile_text_without_roster_passwords(text)
        except ValueError as exc:
            raise BuildProfileError(
                f"{path.relative_to(image_root).as_posix()}: the copy an image is built from "
                f"cannot be cleared of roster passwords: {exc}"
            ) from exc
        if stripped != text:
            path.write_text(stripped, encoding="utf-8")


def _write_image_context_dockerignore(image_root: Path) -> list[str]:
    """Emit the ``.dockerignore`` that governs the image's build context.

    A ``.dockerignore`` is read at the context ROOT and nowhere else, and this
    context is a repo: its root holds ``profile.yml`` and the source zone, and
    everything the shipped patterns name — the render's own files above all —
    sits one level down under ``build/``. The rendered ``.dockerignore``
    (``templates/project/dockerignore``) was written for a context whose root
    *was* the render, so every one of its patterns is root-anchored, and at this
    depth root-anchored means matching nothing. Measured, not reasoned: in a
    context of exactly this shape, a plain ``.env*`` line let a ``.env`` one
    level down into the image; ``**/.env*`` kept it out. (The measurement is not
    re-stated with a specific path, because which file sat there depended on
    what the render carried at the time — the pattern-anchoring result is the
    durable part, and it is what the rest of this function rests on.)

    So the patterns are re-spelled ``**/``-anchored rather than copied. Docker
    matches a pattern against each path element, so the ``**/`` prefix is what
    turns "this name at the root" into "this name at any depth" — which is what
    every one of them meant in the first place. The file is derived from the
    render's own copy rather than restated here, so the two cannot drift: one
    list of what must never enter an image, spelled for two context shapes.

    Two deliberate differences from the source list:

    * ``Dockerfile`` is NOT excluded, so the image ships its own build recipe at
      ``build/Dockerfile``. Accepted deliberately, not by omission: at this depth
      the pattern would name the very file the build is driven from
      (``-f <context>/build/Dockerfile``), and :func:`_prune_ignored_entries`
      removes what this file excludes from the context tree — so excluding it
      would delete the recipe before docker could read it. It is also the honest
      shape: ``build/`` here IS a rendered deployment, and a rendered deployment
      on a host has its Dockerfile in it.
    * There is no ``build/`` entry (the source has none either, for the same
      reason): here ``build/`` IS the deployment being shipped, and excluding it
      would produce an image with no config, no ``.mcp.json`` and no Claude Code
      artifacts at all.

    The file written here is OSPREY's alone. The deployment repo's own root
    ``.dockerignore`` never reaches the context: :func:`_stage_source_zone`
    applies it while copying and leaves it behind. The render's copy may still
    be the repo's, from ``ops/project/.dockerignore``, so a pattern in it can
    name a format stamp. Each stamp a pattern would remove from a tree the image
    holds gets a ``!`` line of its own at the end, where the last match decides.

    This is the SECOND guard on the repo's secrets, not the first:
    :func:`_strip_secrets` has already removed every ``.env`` from the tree. Two
    independent guards is the right number for a facility's provider keys — but
    only if the one that runs at build time actually matches.

    :returns: The render's patterns as written, in file order and without the
        stamps' own ``!`` lines, for :func:`_prune_ignored_entries` to apply to
        the tree itself.
    """
    source = (image_root / BUILD_DIR_NAME / ".dockerignore").read_text(encoding="utf-8")
    patterns: list[str] = []
    for raw in source.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line == "Dockerfile":
            continue
        negation, pattern = ("!", line[1:]) if line.startswith("!") else ("", line)
        patterns.append(f"{negation}**/{pattern}")
    excluded = _excluded_entries(image_root, patterns)
    kept = [f"!{stamp}" for stamp in _stamps_to_keep(image_root, excluded)]
    heading = ["", "# The format stamps, which every image carries whatever stands above."]
    image_root.joinpath(".dockerignore").write_text(
        "# Generated by `osprey build` for THIS context: a deployment repo, whose\n"
        "# root is one level above the render. Every pattern is the rendered\n"
        "# `.dockerignore`'s, re-spelled `**/`-anchored — a root-anchored pattern\n"
        "# matches nothing at this depth, which would let the render's own .env\n"
        "# through. Do not 'fix' the spelling back.\n"
        "#\n"
        "# `Dockerfile` is deliberately absent: at this depth it names the build's\n"
        "# own recipe (`-f build/Dockerfile`) and the service recipes under it —\n"
        "# the image therefore ships them, which is what a rendered deployment\n"
        "# looks like on a host too. `.dockerignore` itself is not excluded\n"
        "# either — the Dockerfile's `COPY .dockerignore *.wh[l]` uses it as the\n"
        "# guaranteed-present sibling that keeps the glob matching when no wheel\n"
        "# is staged.\n"
        "#\n"
        "# The build also DELETES everything below from the context tree, so this\n"
        "# list is a record of what is already gone rather than the only thing\n"
        "# keeping it out. That is what makes the tree the build fingerprints and\n"
        "# the tree the image receives the same tree.\n\n"
        + "\n".join([*patterns, *(heading if kept else []), *kept])
        + "\n",
        encoding="utf-8",
    )
    return patterns


def _excluded_entries(image_root: Path, patterns: Sequence[str]) -> set[str]:
    """The entries of the context tree that *patterns* exclude, as posix paths.

    An excluded directory is excluded whole: a ``!`` pattern gives nothing back
    from inside it. The render's patterns are re-spelled for any depth, so a
    ``!config.yml`` written for the root would otherwise name every
    ``config.yml`` in a directory the facility keeps out.
    """
    excluded: set[str] = set()
    for path in sorted(image_root.rglob("*"), key=lambda entry: len(entry.parts)):
        relative = path.relative_to(image_root)
        if (
            relative.parent.as_posix() in excluded
            or _excluding_pattern(relative.as_posix(), patterns) is not None
        ):
            excluded.add(relative.as_posix())
    return excluded


def _stamps_to_keep(image_root: Path, excluded: set[str]) -> list[str]:
    """The format stamps among *excluded* that the image carries all the same.

    The deployment's own, and the ``.osprey-format`` of each source directory
    that stays in the image. A stamp whose directory goes, goes with it.
    """
    from osprey.upgrade.stamp import DEPLOYMENT_STAMP
    from osprey_facility.format_stamp import FORMAT_STAMP_NAME

    build = image_root / BUILD_DIR_NAME
    stamps = [DEPLOYMENT_STAMP] if (image_root / DEPLOYMENT_STAMP).is_file() else []
    stamps += [
        path.relative_to(image_root).as_posix()
        for path in sorted(image_root.rglob(FORMAT_STAMP_NAME))
        if build not in path.parents
        and path.parent.relative_to(image_root).as_posix() not in excluded
    ]
    return [stamp for stamp in stamps if stamp in excluded]


def _read_ignore_patterns(text: str) -> list[str]:
    """The patterns of a ``.dockerignore``, in file order.

    Blank lines and ``#`` comments carry no pattern; every other line is one,
    whitespace-trimmed, its ``!`` kept.
    """
    lines = (raw.strip() for raw in text.splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def _matches_ignore_pattern(relative_posix: str, pattern: str) -> bool:
    """Whether one ``.dockerignore`` pattern (without its ``!``) names a path.

    The rules Docker applies to a context-relative posix path: the pattern is
    anchored at the context root and a leading ``/`` changes nothing; ``*``,
    ``?`` and ``[...]`` match within one path segment, case-sensitively; ``**``
    matches zero or more whole segments; and a pattern that names a directory
    names everything below it. Go's ``[^...]`` class and ``\\`` escapes are not
    supported.
    """
    from fnmatch import fnmatchcase

    segments = [segment for segment in pattern.strip("/").split("/") if segment]
    parts = relative_posix.split("/")

    def _match(pattern_index: int, part_index: int) -> bool:
        if pattern_index == len(segments):
            # Matching a prefix of the path names the directory and its contents.
            return True
        segment = segments[pattern_index]
        if segment == "**":
            return any(
                _match(pattern_index + 1, start) for start in range(part_index, len(parts) + 1)
            )
        return (
            part_index < len(parts)
            and fnmatchcase(parts[part_index], segment)
            and _match(pattern_index + 1, part_index + 1)
        )

    return bool(segments) and _match(0, 0)


def _excluding_pattern(relative_posix: str, patterns: Sequence[str]) -> str | None:
    """The pattern that excludes a path, or ``None`` when the path is kept.

    The last pattern that matches decides, as in Docker: a ``!`` pattern keeps
    what an earlier one excluded, and a later plain pattern excludes it again.
    """
    deciding: str | None = None
    for pattern in patterns:
        negated = pattern.startswith("!")
        if _matches_ignore_pattern(relative_posix, pattern[1:] if negated else pattern):
            deciding = None if negated else pattern
    return deciding


def _prune_ignored_entries(image_root: Path, patterns: Sequence[str]) -> None:
    """Delete from the context tree whatever the context's ``.dockerignore`` excludes.

    A ``.dockerignore`` decides what the IMAGE receives; it does not touch the
    context on disk. That difference is invisible until something fingerprints
    the context — and :func:`_relocate_container_manifest` does, stamping the
    profile hash that ``osprey status`` and the drift gate re-check inside the
    container. The hash folds the profile's file inputs
    (:func:`~osprey.cli.build_profile_merge.profile_inputs`), and those
    patterns are ``**/``-anchored, so a stray ``facility/ingest.log`` or a ``__pycache__/`` under a
    convention directory would be folded into the stamp here and then be missing
    from the image there. The container would recompute a different hash and
    report its own untouched build as drifted — the exact failure the whole
    relocation exists to prevent, arriving from the other direction.

    So the exclusion is applied to the tree, once, BEFORE the stamp: what the
    build fingerprints is then byte for byte what the image gets, for every fold
    input, by construction rather than by two lists agreeing. It also stops the
    same files being silently absent from a shipped source tree the profile
    says is there.

    Negations (``!**/.env.example``) are honored, the last match deciding, except
    inside an excluded directory, which goes whole (:func:`_excluded_entries`).
    The format stamps alone stay (:func:`_stamps_to_keep`), each with the folders
    leading to it.

    :param image_root: The container repo root being assembled.
    :param patterns: What :func:`_write_image_context_dockerignore` returned.
    """
    excluded = _excluded_entries(image_root, patterns)
    excluded.difference_update(_stamps_to_keep(image_root, excluded))
    # Deepest first, so a directory is empty by its turn unless a stamp stays in it.
    for relative in sorted(excluded, key=lambda entry: entry.count("/"), reverse=True):
        path = image_root / relative
        if path.is_symlink() or not path.is_dir():
            path.unlink()
        elif not any(path.iterdir()):
            path.rmdir()


def _relocate_container_manifest(image_root: Path, runtime_root: str, profile_relpath: str) -> None:
    """Make the container repo's build manifest describe the container's repo.

    Two records in a rendered manifest name the machine that built it, and both
    are wrong once the tree is an image:

    * ``build_args.profile_path`` / ``profile_path_abs`` — the profile this
      render came from, recorded as the building host's absolute path. Rewritten
      to paths inside the container, which is where those files actually are: the
      source zone travels with the render, so both the root profile and the
      layers ARE in the image. These are the last host strings in the
      tree; with them gone, "no path in an image names the build machine" is a
      property that can be asserted in one line.

      The two are rewritten to DIFFERENT files, on purpose.
      ``profile_path`` keeps naming the file this render came from — the
      layer for a render image — because that is its job: provenance.
      ``profile_path_abs`` is not provenance; it is the profile the
      container's own tools resolve the project's profile from —
      :func:`~osprey.cli.templates.manifest.manifest_profile_path` and
      :func:`~osprey.cli.scaffold_cmd._project_profile_root` — and the input
      :func:`~osprey.cli.templates.manifest.generate_manifest` hashes into
      ``creation.preset_hash``, so it must name the same file the stamp below
      is computed from — the repo's own ``profile.yml``. Pointed at the delta,
      those readers would resolve a layer where the stamp names the root.
    * ``creation.preset_hash`` — the fingerprint
      :func:`osprey.deployment.staleness.check_drift` holds ``build/`` against.
      For the deployment's own image this is already right (same profile, same
      fold) and the rewrite is a no-op. For a RENDER's image it is not: that
      render came from ``tiers/<name>.yml`` merged over the root, while the
      ``profile.yml`` at the root of the repo the image carries is the root
      profile — so an operator running ``osprey status`` in that container would
      be told its own untouched build had drifted. Re-stamped from the profile
      the container actually holds, which is the profile that produced this
      whole tree; the layer is folded into that fingerprint too.

    Skipped quietly if the manifest or the fingerprint cannot be read: a build
    that has rendered a complete tree must not fail on its commentary.
    """
    from osprey.deployment import staleness

    manifest_path = image_root / BUILD_DIR_NAME / staleness.build_manifest_path(image_root).name
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.debug("Container manifest relocation skipped: %s", exc)
        return

    container_profile = f"{runtime_root}/{profile_relpath}"
    build_args = manifest.get("build_args")
    if isinstance(build_args, dict):
        if "profile_path" in build_args:
            build_args["profile_path"] = container_profile
        # Set unconditionally rather than only when already present: this is the
        # file `manifest_profile_path` and `_project_profile_root` resolve the
        # container's profile from, and absent it they would find none.
        build_args["profile_path_abs"] = f"{runtime_root}/{PROFILE_FILENAME}"

    fingerprint = staleness.profile_fingerprint(image_root / PROFILE_FILENAME)
    if fingerprint is not None:
        manifest.setdefault("creation", {})["preset_hash"] = fingerprint.profile_hash

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _image_build_inputs(repo_root: Path) -> list[Path]:
    """The repo-relative paths every image of a build must keep from the source zone.

    Every input of the repo's own ``profile.yml`` as
    :func:`~osprey.cli.build_profile_merge.profile_inputs` lists them: that
    ``profile.yml``, which every repo-scoped verb finds the deployment by, the
    ``extends`` files it reads, the file material the stamp folds and the
    selected host-variant overlay. Every image's ``creation.preset_hash`` is
    taken over that one profile (:func:`_relocate_container_manifest`), so one
    set serves the deployment's image and every tier's and app's. Every input
    lies under the repository root; the profile loader refuses one that does
    not. An installed application is no repository content: the image
    installs its distribution. A person file is kept by no shared image: it
    reaches only its own person's image.
    """
    from .build_profile_document import _read_profile_document
    from .build_profile_merge import ProfileInputRole, profile_inputs, resolve_profile_document

    profile_path = repo_root / PROFILE_FILENAME
    document = resolve_profile_document(
        _read_profile_document(profile_path), profile_path, warn=False
    )
    paths = [
        entry.path
        for entry in profile_inputs(document)
        if entry.in_repository and entry.role is not ProfileInputRole.PERSON
    ]

    root = repo_root.resolve()
    return [path.resolve().relative_to(root) for path in paths]


def _image_machine_input(repo_root: Path) -> Path | None:
    """The repo-relative mounted machine root of the repo's own profile, or ``None``.

    The ``machine`` entry of
    :func:`~osprey.cli.build_profile_merge.profile_inputs`, resolved the way
    :func:`_image_build_inputs` resolves every input, so it names the same path
    staging copies.
    """
    from .build_profile_document import _read_profile_document
    from .build_profile_merge import MACHINE_INPUT_LABEL, profile_inputs, resolve_profile_document

    profile_path = repo_root / PROFILE_FILENAME
    document = resolve_profile_document(
        _read_profile_document(profile_path), profile_path, warn=False
    )
    root = repo_root.resolve()
    for entry in profile_inputs(document):
        if entry.label == MACHINE_INPUT_LABEL:
            return entry.path.resolve().relative_to(root)
    return None


def _image_left_out_trees(repo_root: Path) -> list[Path]:
    """The resolved roots of the facility trees no image of a build holds.

    Those of the advisory rows of :func:`~osprey.upgrade.locate.locate_rows`:
    trees of another repository that overlays alone name, none of them the one
    this host builds. The render reads nothing from them but the build inputs
    the profile names there itself.
    """
    from osprey.upgrade.locate import locate_rows

    return [
        row.root.resolve()
        for row in locate_rows(repo_root, repo_root=repo_root).rows
        if row.advisory and row.root is not None
    ]


def _render_container_project(
    shared: _SharedRenderInputs,
    resolved: Any,
    zones: _RenderZones,
    *,
    profile_path: Path,
    project_name: str,
    build_inputs: Sequence[Path],
    machine: Path | None,
    left_out: Sequence[Path],
    deployment: bool = True,
    render: str | None = None,
    person_file: Path | None = None,
) -> Path:
    """Render the copy of a project that a container image is built from.

    A rendered project records absolute paths — ``project_root`` in
    ``config.yml``, and the ``OSPREY_CONFIG`` / ``CONFIG_FILE`` every MCP server
    in ``.mcp.json`` is handed — and the host's are not the container's. An image
    built from the host render therefore ships servers pointed at the building
    machine's directories, and an agent whose ``agent_data.base_dir`` resolves
    beside the mounted volume rather than into it. So the build renders the
    project a second time, against the path the container will see it at.

    ``--runtime-root`` is that substitution and already exists; this is its
    caller. The render is otherwise the deployment's own, from the same resolved
    profile, so the image cannot disagree with the host about anything except
    where it is.

    The result is a REPO, not a render: ``profile.yml`` and the rest of the
    source zone at ``<image root>/``, the render below it in ``build/``. That is
    the one container layout — ``{project_root}/build/config.yml`` is then true
    in a container exactly as it is on a host, which is what
    :data:`~osprey.registry.mcp.RENDERED_CONFIG_ENV_VALUE` has always claimed —
    and it is what lets the image's ``Dockerfile`` stay a verbatim ``COPY`` of
    its build context.

    Lands in the staged tree, so it transits the atomic swap with everything
    else: a container copy that fails to render fails the whole build and leaves
    the previous ``build/`` — every project in it — exactly as it was.

    What it deliberately does NOT get, beyond what a render skips:

    * **the venv and the dependency install** — an image builds its own
      environment from ``OSPREY_PIP_SPEC``, and a venv recording the host's
      interpreter would be actively wrong inside a container. ``shared`` already
      carries the resolved dependency list, so the rendered ``Dockerfile`` still
      names the right requirements;
    * **the compose files** — skipped by :func:`_render_compose_files` under a
      runtime root anyway, and compose is a host-side concern: it is what starts
      the container, not something the container holds;
    * **the lifecycle phases** — ``pre_build``/``post_build``/``validate`` are
      the profile's own shell commands and ran once for this build already.

    :param build_inputs: The repo-relative paths the repo's ``.dockerignore``
        may not exclude (:func:`_image_build_inputs`).
    :param machine: The repo-relative mounted machine root, or ``None``
        (:func:`_image_machine_input`).
    :param left_out: The facility trees the image does not hold
        (:func:`_image_left_out_trees`).
    :param deployment: Whether this is the deployment's own image rather than a
        render's — see :func:`_render_project`'s parameter of the same name.
    :param person_file: For a person's image, their ``users/<p>.yml``. The
        source zone leaves ``users/`` out of every image; this one file is
        added to its own person's context only, so the image's fingerprint
        folds it and no other image's does.
    :returns: The container repo root, ready to be a build context.
    """
    from .profile_conventions import unknown_root_entries

    image_root = zones.stage / IMAGE_DIR_NAME / project_name
    runtime_root = f"/app/{project_name}"
    # Rendered one level down and then renamed up, because `_render_project`
    # writes to `<output_dir>/<project_name>` and this render's directory has to
    # be `build/` while its project keeps its own name. A rename inside the
    # staged tree, so it stays on one filesystem and costs nothing.
    scratch = image_root / ".render"
    rendered = _render_project(
        shared._replace(runtime_root=runtime_root, runtime_interpreter=_CONTAINER_INTERPRETER),
        resolved,
        profile_path=profile_path,
        project_name=project_name,
        output_dir=scratch,
        deployment=deployment,
        progress=logger.debug,
        extra_known=unknown_root_entries(shared.repo_root),
        render=render,
        person=person_file.stem if person_file is not None else None,
    )
    rendered.rename(image_root / BUILD_DIR_NAME)
    scratch.rmdir()
    _stage_source_zone(
        shared.repo_root,
        image_root,
        build_inputs=build_inputs,
        machine=machine,
        left_out=left_out,
    )
    if person_file is not None:
        relative = person_file.relative_to(shared.repo_root)
        (image_root / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(person_file, image_root / relative)
    if shared.deployment_packages:
        # The wheels its Dockerfile names, at the context root where its deps
        # layer copies them from.
        shutil.copytree(
            zones.stage / DEPLOYMENT_PACKAGES_DIRNAME, image_root / DEPLOYMENT_PACKAGES_DIRNAME
        )
    _stage_canopy_into_image(zones.stage, image_root)
    _strip_secrets(image_root)
    _strip_published_passwords(image_root)
    # Written, then applied to the tree, and only then is the manifest stamped:
    # the fingerprint has to be taken over the tree the image will actually
    # receive, or the container recomputes a different one and reports drift.
    _prune_ignored_entries(image_root, _write_image_context_dockerignore(image_root))
    _relocate_container_manifest(
        image_root,
        runtime_root,
        profile_path.relative_to(shared.repo_root).as_posix(),
    )
    return image_root


def _stage_canopy_into_image(stage_dir: Path, image_root: Path) -> None:
    """Give an image context what ``pre_build`` staged for CANOPY, and nothing else.

    The staging step (:mod:`osprey.integrations.canopy.stage`) writes the two
    wheels and ``canopy_payload/`` into the render being built. The image gets
    the wheels at its context root, where the Dockerfile's wheel-drop layer
    installs every ``*.whl``, and the payload at ``canopy_payload/``, where the
    in-image sidecar and the deployment push read it. Copies of either left at
    the repo root by an older build arrived with the source zone and are
    removed first: the image installs exactly the staged pair. Other wheels (the
    ``osprey up --dev`` framework wheel) are not CANOPY's and are left alone.
    """
    from osprey.integrations.canopy import PAYLOAD_DIRNAME
    from osprey.integrations.canopy.stage import staged_wheels

    stale_payload = image_root / PAYLOAD_DIRNAME
    if stale_payload.is_dir() and not stale_payload.is_symlink():
        shutil.rmtree(stale_payload)
    elif stale_payload.exists() or stale_payload.is_symlink():
        stale_payload.unlink()
    for stale in staged_wheels(image_root):
        stale.unlink()

    payload = stage_dir / PAYLOAD_DIRNAME
    if payload.is_dir():
        shutil.copytree(payload, image_root / PAYLOAD_DIRNAME)
    for wheel in staged_wheels(stage_dir):
        shutil.copy2(wheel, image_root / wheel.name)


def _render_container_projects(
    shared: _SharedRenderInputs,
    resolved: Any,
    zones: _RenderZones,
    *,
    profile_path: Path,
    project_name: str,
) -> list[Path]:
    """Every image context this build produces: the deployment's, and each tier's and app's.

    One rule, applied as many times as this repo has images to build: an image's
    build context is ``build/.image/<the image's project name>/``, and it is a
    deployment repo rendered against the ``/app/<project name>`` path that image
    will see itself at. The deployment gets one; every file under ``tiers/`` and
    ``apps/`` gets one, because each is deployed as its own image and needs the
    same things the deployment's does.

    A tier's or app's needs are in fact sharper. Its render is the ONLY place
    its ``config:`` exists (``control_system.writes`` among it), and an
    image built from the deployment's render would come up with the
    deployment's config and none of its own, which is the difference between a
    read-only terminal and one that writes to hardware. Its ``.mcp.json`` names
    ``/app/<project_name>-<name>/build/config.yml``, so its servers read ITS
    config, and only its own image carries that file.

    The host-side renders at ``build/<project_name>-<name>/`` are untouched and
    stay FLAT: the credential sweep
    (:func:`osprey.deployment.web_terminals.env_production._claude_code_auth_secret_vars`),
    the render check
    (:func:`osprey.deployment.web_terminals.render_images._check_existing_render`)
    and the lint rule all read ``config.yml`` at that render's root, and the
    projection's ``project_path`` names it. Each gets a container copy in
    addition, exactly as the deployment does, not instead. One per render
    group, named and resolved by :func:`_logins`, the same call the host-side
    render makes.

    Every accepted person file gets one as well, built like its access level's
    and carrying that person's own file (:func:`_render_container_project`).

    :returns: The image context roots, in build order.
    """
    build_inputs = _image_build_inputs(shared.repo_root)
    machine = _image_machine_input(shared.repo_root)
    left_out = _image_left_out_trees(shared.repo_root)
    contexts = [
        _render_container_project(
            shared,
            resolved,
            zones,
            profile_path=profile_path,
            project_name=project_name,
            build_inputs=build_inputs,
            machine=machine,
            left_out=left_out,
            deployment=True,
        )
    ]
    for group, layer, project, layer_resolved in _logins(
        shared, project_name=project_name, host_profile=resolved.profile
    ):
        contexts.append(
            _render_container_project(
                shared,
                layer_resolved,
                zones,
                profile_path=layer,
                project_name=project,
                build_inputs=build_inputs,
                machine=machine,
                left_out=left_out,
                deployment=False,
                render=group,
            )
        )
        _refuse_own_cli_pin(contexts[0], contexts[-1])
    for person_file, group, tier_file, project, person_resolved in shared.persons or ():
        contexts.append(
            _render_container_project(
                shared,
                person_resolved,
                zones,
                profile_path=tier_file,
                project_name=project,
                build_inputs=build_inputs,
                machine=machine,
                left_out=left_out,
                deployment=False,
                render=group,
                person_file=person_file,
            )
        )
        _refuse_own_cli_pin(contexts[0], contexts[-1])
    return contexts


def _refuse_own_cli_pin(deployment: Path, login: Path) -> None:
    """Refuse a login that pins another Claude Code version than the deployment.

    A login's image is built FROM the deployment's (see ``Dockerfile.j2``), which
    installs the one CLI every login runs, so the login's sessions would refuse
    to start against it (#3322).

    Raises:
        BuildProfileError: The two contexts pin different versions.
    """
    from osprey.agent_runner.launcher import pinned_cli_version, project_claude_code_config

    own, base = (
        pinned_cli_version(project_claude_code_config(root / BUILD_DIR_NAME))
        for root in (login, deployment)
    )
    if own != base:
        raise BuildProfileError(
            f"The login {login.name!r} pins claude_code.cli_version {own or 'unset'}, but the "
            f"deployment pins {base or 'unset'}. A login's image is built from the "
            f"deployment's, which installs one Claude Code for every login: set "
            f"claude_code.cli_version in profile.yml only."
        )


def _stage_tiered_dispatch_config(zones: _RenderZones, config: dict[str, Any]) -> Path | None:
    """Stage a tiered dispatch worker's ``config.yml``: its tier's render plus the login→tier map.

    The worker at a tier runs that tier's image, and the root flatten
    (:func:`~osprey.deployment.compose_generator._stages_runtime_config`) would
    hand it the root's posture. So its staged config is the tier's
    container-rooted render, ``.image/<project>-<tier>/build/config.yml`` — which
    exists only once :func:`_render_container_projects` has run — with
    ``control_system.login_tiers`` added and nothing else changed. The compose
    file mounts it over the image's baked copy
    (``osprey_worker_stages_config``); a redeploy keeps it as it is.

    Args:
        zones: The render's paths; everything is read and written in the
            staged tree.
        config: The deploy config the compose render loaded.

    Returns:
        The staged file, or ``None`` when no worker runs at a tier.

    Raises:
        BuildProfileError: The tier's container render has no ``config.yml``.
    """
    from osprey.deployment.compose_generator import staged_login_tiers, with_login_tiers
    from osprey.deployment.web_terminals.render_images import resolve_dispatch_tier
    from osprey_connectors import yaml_loader

    if "dispatch_worker" not in [str(name) for name in config.get("deployed_services") or []]:
        return None
    tier = resolve_dispatch_tier(config, strict=True)
    if tier is None:
        return None
    source = zones.stage / IMAGE_DIR_NAME / str(tier["project"]) / BUILD_DIR_NAME / "config.yml"
    if not source.is_file():
        raise BuildProfileError(
            f"The dispatch worker runs at tier {tier['render']!r}, but its container render "
            f"has no config.yml at {source.relative_to(zones.stage)}; the worker's staged "
            f"config cannot be written."
        )
    document = yaml_loader.safe_load(source.read_text(encoding="utf-8")) or {}
    staged = with_login_tiers(document, staged_login_tiers(config, str(zones.stage)))
    target = zones.stage / "services" / "dispatch_worker" / "config.yml"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        yaml_loader.safe_dump(staged, f, default_flow_style=False, sort_keys=False)
    return target


def _build_repo(
    repo: Path | None,
    *,
    stream: bool,
    skip_lifecycle: bool,
    skip_deps: bool,
    runtime_root: str | None,
    dev: bool = False,
    force_engine_build: bool = False,
) -> None:
    """Render a deployment repo's ``build/`` zone from its ``profile.yml``.

    The zero-argument build. Everything it needs it derives: the repo from where
    the operator is standing, the deployment name from that repo's directory
    name, the profile from its root, and the destination from the zone layout.

    What it renders is the whole OUTPUT zone in one pass — the project (config,
    Claude Code artifacts, data tree, service templates, injected services), the
    compose files that deploy it, and one project per layer
    (:func:`_render_projects`). It lands in
    ``build/.tmp`` and replaces ``build/`` only once every step below has
    succeeded; see :func:`_swap_in_render`.

    *Which* profile it renders is the one thing the host gets a say in. A
    ``.env.variant`` at the repo root may name an overlay under ``profiles/``
    (:func:`~osprey.cli.variant_selection.resolve_variant_selection`); when it
    does, that overlay is merged over ``profile.yml`` as a profile layer before
    resolution, for the deployment and for every render alike. One repo, one
    tracked profile, and as many host renders as the repo has variants.

    Args:
        repo: ``--repo``, or ``None`` to walk up from the working directory.
        stream: Stream lifecycle-phase output as it is produced.
        skip_lifecycle: Skip the profile's ``pre_build``/``post_build``/
            ``validate`` phases.
        skip_deps: Skip the project venv and its dependency install (CI mode).
        runtime_root: Absolute path the *container* will see this repo at, when
            that differs from where it is being built. Substituted for the repo
            root everywhere the render records one.
        dev: ``--dev`` — render a dev build: each service build context gets a
            wheel from the local checkout and the ``OSPREY_DEV`` build arg, so
            the images run this checkout instead of the pinned release.
        force_engine_build: ``--force-engine-build`` — build the engine image
            of a declaring deployment even where a registry or prebuilt one
            would be pulled; ``OSPREY_FORCE_ENGINE_BUILD=1`` says the same.

    Raises:
        click.Abort: On any failure, a layer that will not resolve
            included. ``build/`` is left as it was found.
        click.UsageError: When no deployment repo encloses the search path.
    """
    from osprey.deployment.errors import CapturedProcessError
    from osprey.deployment.subprocess_capture import diagnose_captured_failure
    from osprey.deployment.web_terminals.auth_credentials import retired_password_default_errors
    from osprey.integrations.canopy.stage import SCREEN_SETS_ENV, screen_sets_env

    from .build_profile import resolve_build_document
    from .build_profile_canopy import (
        declared_sets,
        repo_home_screen_errors,
        repo_screen_set_warnings,
        unstaged_panel_error,
        without_unstaged_panel,
    )
    from .build_profile_deploy import (
        deploy_aware_config_errors,
        deploy_aware_config_warnings,
        deployment_render_groups,
        limits_block_errors,
        profile_dispatch_tier,
    )
    from .build_profile_timezone import system_timezone_errors, system_timezone_reminders
    from .phase_reporter import current_reporter
    from .profile_conventions import (
        PROJECT_MIRROR_DIR,
        convention_source,
        facility_mirror_violation,
        handwritten_limits_violation,
        machine_restated_violation,
    )
    from .stale_names import import_warnings, tool_name_warnings
    from .variant_selection import VARIANT_DIRNAME, resolve_variant_selection

    # Whatever the verb at the top of this run installed — this build's own
    # reporter under `osprey build`, and the one `init --up` or `up --build`
    # already had open when they chained here.
    reporter = current_reporter()

    repo_root = find_repo_root(repo)
    profile_path = repo_root / PROFILE_FILENAME

    logger.debug("Building %s", repo_root)

    # A repo whose stamp rows stop this release stops before the first write and
    # before the profile is read.
    from osprey.upgrade.gate import refuse_pending_upgrade

    refuse_pending_upgrade(repo_root)

    # The durable zone first: a fresh clone carries no git-ignored directory,
    # and the render below records paths into it.
    _ensure_state_zone(repo_root)

    # Both are reported after the swap, and both are only meaningful once it
    # has happened; named here so every exit path below has them.
    backup_dir: Path | None = None
    config: dict[str, Any] | None = None
    # Known once the profile names the deployment, below.
    zones: _RenderZones | None = None
    name = ""
    # The declared engines' route, bound from before the facility build until
    # after the swap, and unbound however the build ends.
    engine_scope = contextlib.ExitStack()

    try:
        # A mirror file at a path the facility build writes is its own one-line
        # stop, raised ahead of profile validation, which gathers every other
        # profile error and leaves this one out.
        mirror_stop = facility_mirror_violation(
            repo_root / convention_source(PROJECT_MIRROR_DIR),
            authoring_route=_stated_machine_route(profile_path),
        )
        if mirror_stop is not None:
            raise mirror_stop

        # Which profile this HOST builds, decided before anything is resolved.
        # The overlay is an inheritance layer: it merges over `profile.yml` by
        # the same deep merge a layer uses, ahead of `extends:`
        # resolution, and anchors at the repo root — so the render reads the
        # merged result and every profile-relative path still points at this
        # repo. A future
        # `osprey build --variant` would win over the file; nothing in the
        # command line names a variant today.
        variant = resolve_variant_selection(repo_root)
        profile_overlays: tuple[Path, ...] = (variant.path,) if variant.path is not None else ()

        resolved = resolve_build_document(
            profile_path, None, profile_overlays, track_provenance=True
        )
        # Each login is merged over this root only once its render is built,
        # so an unsafe spelling in one is refused here, before anything is.
        from .build_profile_document import refuse_layer_file_spellings

        refuse_layer_file_spellings(repo_root)
        # No CANOPY payload named, or no pre_build step to stage it: the panel
        # leaves this render and every layer's (`_layer_render`), said once here.
        canopy_kept = without_unstaged_panel(
            resolved.profile, repo_root, staging_runs=not skip_lifecycle
        )
        if canopy_kept is not resolved.profile:
            from dataclasses import replace

            from osprey.integrations.canopy.stage import (
                PANEL_OFF_NOTICE,
                PANEL_OFF_SKIPPED_NOTICE,
            )

            from . import output

            output.note(PANEL_OFF_SKIPPED_NOTICE if skip_lifecycle else PANEL_OFF_NOTICE)
            resolved = replace(resolved, profile=canopy_kept)
        build_profile = resolved.profile

        # Where machine facts and the deployment's own content are read,
        # resolved once for the whole build. A named machine root that is
        # missing (an uninitialised submodule) or overlaps the facility tree
        # stops here, before any output directory exists or a lifecycle step
        # runs.
        facility_roots = build_profile.resolved_facility_roots(repo_root)

        # The engine packages the machine declares, judged statically before
        # anything touches a container runtime: the declaration's own
        # refusals, a declared wheel the VA image cannot install, and a local
        # dependency registering an engine. Nothing declared, nothing judged.
        from osprey_facility.engine_packages import read_declaration

        from .build_environment import refuse_declared_engine_inputs

        refuse_declared_engine_inputs(
            build_profile, read_declaration(facility_roots.machine), repo_root
        )

        # The deployment's name is the profile's: every host-visible name — the
        # compose project, volumes, image tags, each render — derives
        # from it, so a clone under any folder name deploys as the same thing,
        # and a host overlay renames the instance. Validation already held a
        # stated value to compose's spelling.
        name = _profile_project_name(build_profile.project_name, repo_root)
        zones = _render_zones(repo_root, name)
        # Then anything a previous run left behind — including, in the one
        # window where it can happen, a `build/` that a kill removed.
        _repair_interrupted_swap(zones)

        # The profile's own checks first, then the ones that need the config
        # this build is about to render (the `config:` block plus what the
        # `deploy:` block contributes to it).
        # `repo_root`, not the working directory: a catalog entry's
        # `build_profile: tiers/<name>.yml` is named relative to the profile.
        # Without it, `osprey build` from a subdirectory or through `--repo`
        # read no layer at all and passed a roster the gate exists to
        # refuse.
        dispatch_tier = profile_dispatch_tier(build_profile)
        # The renders this build will make, grouped as the render pass groups
        # them, so the lint judges the catalog the build writes.
        render_groups = deployment_render_groups(repo_root)
        web_errors = deploy_aware_config_errors(
            build_profile.deploy,
            build_profile.config,
            groups=render_groups,
            profile_root=repo_root,
            project_name=name,
            dispatch_tier=dispatch_tier,
            agent_record=build_profile.agent_record,
            mcp_servers=build_profile.mcp_servers,
        )
        # A sibling call, exactly as `osprey validate` makes it — see the note
        # beside the same line in `validate_cmd.py`. Raising here, profile-side,
        # is what keeps the render-side `_incomplete_limits_errors` from
        # reporting the same half-written block a second time. The zone is
        # judged here, profile-side, because the render bakes it into the
        # agent's rules and every container's `TZ`. The CANOPY home screen is
        # judged for the profile and every login file the build renders.
        web_errors = [
            *web_errors,
            *limits_block_errors(build_profile.config),
            *system_timezone_errors(build_profile.config),
            *retired_password_default_errors(build_profile.env.defaults),
            *repo_home_screen_errors(build_profile, repo_root, profile_overlays),
        ]
        if web_errors:
            raise click.UsageError("Profile validation failed:\n  - " + "\n  - ".join(web_errors))
        web_warnings = deploy_aware_config_warnings(
            build_profile.deploy,
            build_profile.config,
            groups=render_groups,
            profile_root=repo_root,
            project_name=name,
            dispatch_tier=dispatch_tier,
            agent_record=build_profile.agent_record,
        )
        web_warnings = [
            *web_warnings,
            # Advisory: UTC is a legal, reproducible choice, and `config.yml`
            # carries it whether chosen or defaulted, so the build reminds.
            *system_timezone_reminders(build_profile.config),
            # A declared screen set this machine does not hold, and the home
            # screen left unjudged with it.
            *repo_screen_set_warnings(build_profile, repo_root, profile_overlays),
            # Names the deployment's files take from OSPREY that this one does not
            # have; an application's missing import is refused below.
            *import_warnings(repo_root, apps=False),
            *tool_name_warnings(repo_root, profile_overlays),
        ]
        # The catalog is what `provider:` may name: the build renders its
        # entries into `api.providers`, so a name absent from it reaches a
        # block with no endpoint behind it. Resolved here, before the render,
        # because the fix is an edit to a file the operator holds.
        catalog = load_provider_catalog(repo_root)
        catalog_named = (
            PROVIDERS_FILENAME
            if catalog.source == "repo"
            else f"the packaged {PACKAGED_CATALOG_FILENAME}"
        )
        # Only a chat provider can drive the agent; an embeddings-only one is
        # named by an embedding module instead, so it is left out of the list.
        from osprey.agent_runner.provider_env import non_chat_provider_refusal
        from osprey.models.provider_registry import get_provider_registry

        registry = get_provider_registry()
        catalog_names = ", ".join(
            name for name in sorted(catalog.entries) if registry.is_chat(name)
        )
        if not build_profile.provider:
            raise click.UsageError(
                f"{PROFILE_FILENAME} names no provider. Add `provider: <name>` naming "
                f"one of {catalog_names}, or run `osprey set provider=<name>`. Those "
                f"are the entries of {catalog_named}; add your own there for a gateway "
                "it does not list."
            )
        if build_profile.provider not in catalog.entries:
            raise click.UsageError(
                f"{PROFILE_FILENAME} names provider `{build_profile.provider}`, which "
                f"{catalog_named} does not declare. Name one of {catalog_names}, or add "
                f"`{build_profile.provider}` to {PROVIDERS_FILENAME} beside "
                f"{PROFILE_FILENAME}."
            )
        if not registry.is_chat(build_profile.provider):
            raise click.UsageError(
                f"{PROFILE_FILENAME} names provider `{build_profile.provider}`. "
                f"{non_chat_provider_refusal(build_profile.provider)} Name one of "
                f"{catalog_names} as `provider:`."
            )

        # Outside every phase, on purpose. The next thing this build opens is
        # `Preparing the project environment`, the long pole: hung under a
        # phase this identity would arrive minutes after the wait it labels,
        # and as a step it would vanish entirely (no phase is open here). A
        # note rather than a report line: it is context for the phases that
        # follow, not something the operator ran the verb to find out.
        from . import output

        output.note(f"profile {build_profile.name} (bundle {_profile_data_bundle(build_profile)})")
        # Said out loud whenever a variant is in force: the same repo builds
        # differently on this host than on the next one, and an operator
        # reading a render has to be told which of the two they are looking at.
        if variant.selected:
            output.note(
                f"host variant {variant.name} "
                f"({VARIANT_DIRNAME}/{variant.name}.yml over {PROFILE_FILENAME})"
            )
        # Which catalog `api.providers` is rendered from. Same altitude as the
        # profile identity: the repo's own file and the packaged fallback
        # answer to different edits, and only this line says which one the
        # render read.
        output.note(
            f"provider catalog {PROVIDERS_FILENAME}"
            if catalog.source == "repo"
            else f"provider catalog packaged with OSPREY (no {PROVIDERS_FILENAME} here)"
        )

        # Advisory lint findings — real exposures that are deliberately not
        # build-failing (a privileged terminal with no login wall — `auth.method:
        # token` or `none` — is the shipped loopback posture, not a mistake).
        # Printed here, beside
        # the profile identity, because a finding nobody prints is a finding
        # nobody has: every surface that gates on the errors discards these.
        for web_warning in web_warnings:
            output.note(f"⚠ {web_warning}")

        # One line when the presets this repo took have changed since it last
        # took them, pointing at `osprey init --revalidate`. Never a refusal,
        # and the same line `osprey validate` prints.
        if build_profile.provenance is not None:
            from .build_profile_updates import preset_update_note

            update_note = preset_update_note(profile_path)
            if update_note:
                output.note(update_note)

        # A fresh staging tree, and the output zone it will replace. Both are
        # created now: the venv below is written into `build/` directly, at the
        # path it will be used from.
        zones.build_dir.mkdir(parents=True, exist_ok=True)
        zones.stage.mkdir(parents=True)

        if build_profile.lifecycle.pre_build and not skip_lifecycle:
            _run_lifecycle_phase(
                "pre_build",
                build_profile.lifecycle.pre_build,
                repo_root,
                zones.stage,
                venv=None,
                repo_root=repo_root,
                stream=stream,
                # The staging step holds the library's navigation to the
                # screen sets this profile declares.
                step_env={SCREEN_SETS_ENV: screen_sets_env(declared_sets(build_profile.config))},
            )
        # A panel kept for a payload that pre_build then did not stage would
        # ship with no CANOPY behind it.
        unstaged = unstaged_panel_error(build_profile, repo_root, zones.stage)
        if unstaged is not None:
            raise BuildProfileError(unstaged)

        # The facility file, before the venv and every render: a facility stop
        # is the author's to fix, and nothing is installed or rendered first.
        from osprey.registry.scenario_servers import check_scenario_servers
        from osprey.simulation.scenario_settings import check_scenario_settings
        from osprey_facility.build import build_facility_with_warnings
        from osprey_facility.render import facility_digest

        # A limits file the deployment ships itself is a stop: the build writes
        # that file from the facility's limits.yaml. The guard checks the
        # deployment's files; a mounted machine only changes where the remedy
        # says the limits go.
        limits_stop = handwritten_limits_violation(
            repo_root,
            machine_root=facility_roots.machine if facility_roots.mounted else None,
        )
        if limits_stop is not None:
            raise limits_stop
        # A deployment file that restates a mounted machine's facts is a stop
        # at the same point, before anything is installed.
        restated_stop = machine_restated_violation(facility_roots)
        if restated_stop is not None:
            raise restated_stop
        content_dir = _content_dir(facility_roots)
        facility_sha256 = facility_digest(facility_roots.machine, content_dir=content_dir)
        # The declared engines, reached in the engine image for the facility
        # build and every render up to the swap: the one engine runtime. With
        # nothing declared this binds nothing and calls no container runtime.
        from osprey.deployment.engine_image import FORCE_ENGINE_BUILD_ENV, bind_declared_engines

        engines = engine_scope.enter_context(
            bind_declared_engines(
                repo_root,
                build_profile,
                facility_roots,
                project_name=name,
                dev_mode=dev,
                force_build=force_engine_build
                or os.environ.get(FORCE_ENGINE_BUILD_ENV, "").strip() == "1",
            )
        )
        facility, facility_warnings = build_facility_with_warnings(
            facility_roots.machine,
            project_name=name,
            content_dir=content_dir,
            judges_kinds=_judges_kinds(build_profile, content_dir),
            extra_checks=(check_scenario_servers, check_scenario_settings),
        )
        logger.debug("  ✓ Built the facility file (sha256 %s)", facility_sha256)
        _warn_facility_build(facility_warnings)

        # The applications, before the venv and every render: the rules, the pins
        # and the vendor files refuse here, with nothing installed or written.
        from osprey.interfaces.vendor import AppVendorError, fetch_app_vendor, offline_from_config

        applications = check_deployment(repo_root)
        for unnamed in applications.unnamed:
            output.note(
                f"⚠ apps/{unnamed}/ is not built or installed: the apps: block of "
                f"{PROFILE_FILENAME} does not name it. A package there that is no application "
                f"is a dependencies entry, ./apps/{unnamed}."
            )
        # The import boundary, as `osprey app check` runs it: an import outside the
        # SDK or of a name the framework lacks refuses here, in every mode.
        boundary, boundary_notes = check_apps(checked_apps(applications.manifests, repo_root))
        for note in boundary_notes:
            output.note(note)
        if boundary:
            raise AppManifestError.from_violations(boundary)
        try:
            fetch_app_vendor(
                repo_root,
                applications.manifests,
                offline=offline_from_config(build_profile.config),
            )
        except AppVendorError as exc:
            raise BuildProfileError(str(exc)) from exc

        # The project venv, at its final path. It is the one artifact that
        # cannot be rendered somewhere and moved (see `_swap_in_render`), so it
        # is written where it will be read from and joins the staged tree at
        # swap time. Its dependency record, which `_create_project_venv` writes
        # beside it, is copied into the staged tree — the record and the
        # environment it describes must ship together.
        # The deployment's own packages, built to wheels in the staged render
        # before the venv: the venv installs each from its wheel, and every
        # image context carries the directory (`_render_container_project`). The
        # image installs them, so `--skip-deps` builds them too.
        from .build_profile_load import config_image_platform

        image_platform = config_image_platform(build_profile.config)
        deployment_packages = build_deployment_packages(
            repo_root,
            list(build_profile.dependencies or []),
            zones.stage / DEPLOYMENT_PACKAGES_DIRNAME,
            apps=[manifest.name for manifest in applications.manifests],
            image_platform=image_platform,
        )
        # The plan is judged first and in both modes, so a `--skip-deps`
        # render's image installs what a full build's venv does, and a plan
        # that refuses the build leaves the existing venv exactly as it was.
        # Only an installing build judges the workspace-member spec, which only
        # the venv install reads. The CANOPY wheels pre_build staged join the
        # venv's install only: the image installs them from its context root.
        from osprey.integrations.canopy.stage import staged_wheels

        plan = _plan_project_venv(
            build_profile,
            deployment_packages,
            install=not skip_deps,
            staged_wheels=staged_wheels(zones.stage),
        )
        project_deps = plan.extra_deps
        # The venv the post_build and validate steps run on: the one installed
        # below, at the path it is used from; none when no install runs.
        build_venv: Path | None = None if skip_deps else zones.build_dir / ".venv"
        if not skip_deps:
            # Reported on its own, not folded into the render below: it is the
            # longest thing a first build does by a wide margin, and a build
            # that looks stuck for two minutes is the moment an operator most
            # needs to be told what it is waiting on.
            with reporter.phase("Preparing the project environment"):
                _create_project_venv(zones.build_dir, plan)
                recorded = zones.build_dir / "pyproject.toml"
                if recorded.is_file():
                    shutil.copy2(recorded, zones.stage / "pyproject.toml")
                # An index dependency registering an engine is known only once
                # resolved: the venv answers which engines it registers.
                if engines is not None:
                    from osprey.deployment.wheel_build import (
                        refuse_dependency_engines_installed,
                    )

                    refuse_dependency_engines_installed(
                        zones.build_dir / ".venv" / "bin" / "python", engines.engines
                    )
        elif engines is not None:
            output.note(
                "⚠ --skip-deps: the project's index dependencies were not installed, so "
                "none was checked for a simulation engine beside the declared ones."
            )

        shared = _SharedRenderInputs(
            repo_root=repo_root,
            build_dir=zones.build_dir,
            runtime_root=runtime_root,
            project_deps=project_deps,
            skip_deps=skip_deps,
            manager=TemplateManager(),
            graph_indexes={},
            graph_facts_reported=set(),
            model_facts_reported=set(),
            views_omitted_reported=set(),
            views_built_databases={},
            views_written={},
            facility=facility,
            facility_sha256=facility_sha256,
            facility_roots=facility_roots,
            engines=engines,
            profile_overlays=profile_overlays,
            applications=applications,
            deployment_packages=deployment_packages,
            image_platform=image_platform,
            host_identity_said=set(),
            staging_runs=not skip_lifecycle,
        )
        shared = _with_protected_paths(shared, resolved, project_name=name)

        # One reported phase over every render pass this build makes — the
        # deployment, the compose files, one per layer, one per image
        # copy. They are six passes over the same profile producing one build/,
        # and reported one by one they read as six builds. Each pass gets a step
        # line naming what it produced instead.
        with reporter.phase("Rendering the configuration") as phase:
            # Only this pass records what it injected: all six inject the same
            # set, and the operator wants the components named once.
            injected: list[str] = []
            host_render = _render_project(
                shared,
                resolved,
                profile_path=profile_path,
                project_name=name,
                output_dir=zones.stage.parent,
                deployment=True,
                # The step lines below are the default view of this pass now, so
                # its own line-by-line narration joins the other five passes at
                # DEBUG, where `--verbose` still has all of it.
                progress=logger.debug,
                injected_out=injected,
            )
            # Every render after this one — each render's, and each image
            # copy's — is told about the deployment's services from the render
            # just written (see _SharedRenderInputs.host_config). A profile
            # that is itself attached hosts nothing and projects nothing.
            from .build_profile_reach import (
                ariel_ingestion_advisories,
                feedback_owner_advisories,
                pva_address_source_advisories,
            )

            rendered = _rendered_config(host_render)
            # The deployment's render answered the container runtime; every
            # render after it, attached or not, writes that one answer.
            shared = shared._replace(
                container_runtime=str(rendered.get("container_runtime") or "auto").lower()
            )
            # Every render carries the same connector table, so PVA channels
            # with no address source are named once, here. Advisory: the
            # build is sound, the reads would time out.
            for advisory in pva_address_source_advisories(rendered):
                output.note(f"⚠ {advisory}")
            # Feedback has one destination but two settings that aim it.
            # Advisory: the build is sound, half the reports go upstream.
            for advisory in feedback_owner_advisories(rendered):
                output.note(f"⚠ {advisory}")
            # A simulated model on a declared engine needs the virtual
            # accelerator's image; a target that runs the simulator in process
            # cannot serve it. Judged on the rendered config and the facility
            # records, before any other render.
            if engines is not None:
                from osprey_facility.records import FacilityRecords

                from .build_profile_deploy import declared_engine_serving_errors

                serving_errors = declared_engine_serving_errors(
                    rendered, FacilityRecords(facility), engines.engines
                )
                if serving_errors:
                    raise BuildProfileError(
                        "Declared engines cannot be served in process:\n  - "
                        + "\n  - ".join(serving_errors)
                    )
            if build_profile.deploy_services:
                shared = shared._replace(host_config=rendered)
                # The one render that has `deployed_services` in hand, so the
                # one place a remote logbook with nothing mirroring it can be
                # named. Advisory: the build is sound, the mirror is missing.
                for advisory in ariel_ingestion_advisories(rendered):
                    output.note(f"⚠ {advisory}")
            phase.step("project files, agent artifacts and services")
            if injected:
                phase.step(f"services injected: {', '.join(injected)}")

            # Logins BEFORE the compose files: the services render reads
            # their rendered config.yml files for its per-render grants (the
            # bluesky_web sidecar's roster secrets), and the start verbs are
            # as-built — a grant this pass misses reaches no container.
            from .build_profile_merge import _selecting_list_field
            from .profile_conventions import (
                render_convention_selections,
                replaces_library_artifact,
                unselected_convention_artifacts,
            )

            selections = set(render_convention_selections(build_profile))
            renders = _render_projects(
                shared, zones, name, host_profile=build_profile, selections_out=selections
            )
            if renders:
                phase.step(f"{len(renders)} render(s)")
            # A skill, agent, rule or output style renders only where a list
            # names it, and a hook only where a declaration wires it (or a list
            # names it as a replacement), so one nothing names is in no render.
            # Advisory: the build is sound, the artifact is just unused.
            for artifact in unselected_convention_artifacts(shared.repo_root, selections):
                field = _selecting_list_field(artifact.partition("/")[0])
                if field == "hooks" and not replaces_library_artifact(artifact):
                    output.note(
                        f"⚠ {artifact} reaches no render: no claude_code.hooks declaration "
                        f"wires it. Declare it under claude_code.hooks.<event> in profile.yml, "
                        f"or in the login that should run it."
                    )
                    continue
                output.note(
                    f"⚠ {artifact} reaches no render: no list names it. Add it to the "
                    f"{field}: list of profile.yml, or of the login that should "
                    f"carry it."
                )

            # The agent record's credential files, before the compose files
            # that name them as `env_file`: every sender's login (the render
            # renders above settled the roster) and every service account's.
            # At the real repo root, never in the staged tree — they are
            # durable secrets, and `build/` is disposable. Not under
            # --runtime-root, for the reason the compose files are not: those
            # files belong to the host that deploys.
            if not runtime_root:
                _ensure_agent_record_credentials(zones.repo_root, rendered)
                # Before the compose files provision the host identity's
                # directories, so a directory filed under the login's own
                # spelling is still told apart from the one this build makes.
                _carry_host_identity_dirs(zones.repo_root, rendered)

            config = _render_compose_files(
                zones,
                runtime_root,
                dev_mode=dev,
                declaration=engines.declaration if engines is not None else None,
            )
            phase.step("compose files")

            # The copies the images are built from — the deployment's and one per
            # render — each rendered against the path its container sees itself at
            # rather than the host's. Skipped under an explicit --runtime-root: that
            # build is ALREADY aimed at a runtime elsewhere, and rendering a second
            # relocation inside it would be guessing which of the two the operator
            # meant.
            image_renders = (
                []
                if runtime_root
                else _render_container_projects(
                    shared, resolved, zones, profile_path=profile_path, project_name=name
                )
            )
            if image_renders:
                phase.step(f"{len(image_renders)} image build context(s)")
                # After the image contexts: a tiered worker's staged config is
                # its tier's container render, which exists only now.
                if config is not None:
                    _stage_tiered_dispatch_config(zones, config)

            # The dispatch workers' env file, from the staged render the workers
            # will run (their staged config exists only now) and the chain at
            # the real repo root, beside the agent record's files and for the
            # same reasons. Before the swap, so a reference the chain cannot
            # fill refuses the build in local mode with build/ untouched.
            if not runtime_root and config is not None:
                _ensure_dispatch_worker_env(zones.repo_root, config, zones.stage)

        # Both remaining phases run against the staged tree, before the swap:
        # a profile whose own validation fails must not be able to replace a
        # build that worked.
        if build_profile.lifecycle.post_build and not skip_lifecycle:
            _run_lifecycle_phase(
                "post_build",
                build_profile.lifecycle.post_build,
                zones.stage,
                zones.stage,
                venv=build_venv,
                repo_root=repo_root,
                stream=stream,
            )
        if build_profile.lifecycle.validate and not skip_lifecycle:
            _run_lifecycle_phase(
                "validate",
                build_profile.lifecycle.validate,
                zones.stage,
                zones.stage,
                venv=build_venv,
                repo_root=repo_root,
                abort_on_failure=False,
                stream=stream,
            )

        _report_panels_not_served(zones.stage, renders)

        backup_dir = _backup_outgoing_claude_artifacts(zones)
        # After the backup (which reads the outgoing build/ against the staged
        # tree) and before the swap, so build/ is never published carrying
        # runtime-state directories that belong at the repo root.
        # Each container copy's render is a render like any other, so it gets the
        # same prune — its runtime-state directories would otherwise be baked
        # into the image, where the agent-data volume mounts straight over them.
        _prune_runtime_state_from_stage(
            zones,
            renders=[
                zones.stage,
                *renders,
                *(image_root / BUILD_DIR_NAME for image_root in image_renders),
            ],
        )
        _swap_in_render(zones)
        # The served tag moves to the engine image only now, with the render
        # that records it in place: a build refused before here leaves it.
        if engines is not None:
            from osprey.deployment.engine_image import promote_engine_image

            promote_engine_image(engines.image)

    except click.Abort:
        raise
    except click.UsageError as e:
        logger.error("✗ %s", e)
        raise
    except AppsRefusedError as e:
        for error in e.errors:
            logger.error("✗ Build error: %s", error)
        _log_app_refusal(e.violations)
        raise click.Abort() from e
    except AppManifestError as e:
        _log_app_refusal(e.violations)
        raise click.Abort() from e
    except BuildProfileError as e:
        logger.error("✗ Build error: %s", e)
        raise click.Abort() from e
    except ValueError as e:
        logger.error("✗ Error: %s", e)
        raise click.Abort() from e
    except CapturedProcessError as e:
        # A child that exited non-zero is a build failure, not an unexpected
        # one. Its output has already been replayed by the phase this ran
        # under, so the message names the spool rather than repeating it — and
        # carries no ✗ of its own, because that phase's failure line has one.
        logger.error("Build failed: %s", e)
        # Some of those failures say nothing an operator can act on — a registry
        # 401 naming a password that was never sent is the standing example. The
        # same seam `osprey up` uses answers them here, and stays silent on
        # every failure it cannot name.
        remedy = diagnose_captured_failure(e)
        if remedy is not None:
            logger.error("→ %s", remedy)
        raise click.Abort() from e
    except FacilityError:
        raise
    except DeploymentPreconditionError as e:
        # A refusal, not a crash: its reason and fix line, through the renderer
        # the deploy verbs use. The phase it left through printed the ✗.
        render_precondition_refusal(e, mark=False)
        raise click.Abort() from e
    except Exception as e:
        logger.error("✗ Unexpected error: %s", e)
        import traceback

        logger.debug(traceback.format_exc())
        raise click.Abort() from e
    finally:
        engine_scope.close()
        # The staging tree never outlives the build that made it, however that
        # build ended. A successful swap has already moved it; anything left
        # here is the debris of one that did not.
        if zones is not None and zones.stage_root.exists():
            shutil.rmtree(zones.stage_root, ignore_errors=True)

    if backup_dir is not None:
        logger.debug("  ✓ Previous Claude Code artifacts saved to %s", backup_dir)
    _warn_if_deployment_running(config, name)


def _collect_profile_artifacts(
    build_profile: Any, *, progress: Any = logger.info
) -> dict[str, list[str]]:
    """The artifact selections this profile makes, validated against the library.

    ``web_panels`` is validated at manifest load time (warn-only) and is not
    file-backed, so it bypasses the library check and is added by the caller.

    :param progress: Where the validation line goes — see
        :func:`_render_project`'s ``progress``.
    """
    from .profile_conventions import library_selection

    artifacts: dict[str, list[str]] = {}
    for artifact_type in ("hooks", "skills", "agents", "output_styles"):
        # A `skills/<name>`-style entry selects the profile's own artifact,
        # which the convention copy renders. The library sees its own names,
        # and a path that replaces one of its artifacts selects that artifact:
        # the deployment's file supplies only the content at its destination.
        names = library_selection(artifact_type, getattr(build_profile, artifact_type, []))
        if names:
            artifacts[artifact_type] = list(names)

    if artifacts:
        from osprey.cli.templates.artifact_library import validate_artifacts

        validate_artifacts(artifacts)
        total = sum(len(v) for v in artifacts.values())
        progress(
            "  ✓ Validated %d artifact(s): %s",
            total,
            ", ".join(f"{len(v)} {k}" for k, v in artifacts.items()),
        )
    return artifacts


def _profile_lifts_edit(build_profile: Any) -> bool:
    """Whether *build_profile*'s render lifts ``Edit`` from the deny floor.

    Read from the ``config:`` overrides through
    :func:`~osprey.deployment.web_terminals.roster.render_capability_document`,
    the one reader of every spelling ``claude_code.permissions`` can take.

    Args:
        build_profile: The resolved profile for the render being built.
    """
    from osprey.deployment.web_terminals.roster import render_capability_document

    from .templates.claude_code import lifts_edit

    overrides = build_profile.config if isinstance(build_profile.config, dict) else {}
    return lifts_edit(render_capability_document(overrides))


def _profile_image_checks_context(build_profile: Any) -> dict[str, Any]:
    """The image checks *build_profile*'s sidecar panels ask of its image.

    One key for ``Dockerfile.j2``, ``image_checks``: every selected panel's
    :attr:`~osprey.profiles.sidecar_panels.SidecarPanel.image_checks` entries,
    in selection order (``web_panels``), each of which the image build runs
    from the deployment directory. An entry two panels share is run once.

    The selection is the right thing to read, as it is for the tabs
    themselves: the build switches off every ``web.panels`` block of a tab the
    profile does not select, so a tier that drops a panel drops its checks
    with it. A profile that selects no such panel gets an empty list.

    Args:
        build_profile: The resolved profile for the render being built.

    Returns:
        ``{"image_checks": list[str]}``.
    """
    from osprey.profiles.sidecar_panels import SIDECAR_PANELS

    checks: list[str] = []
    for panel_id in build_profile.web_panels or ():
        panel = SIDECAR_PANELS.get(panel_id)
        if panel is not None:
            checks.extend(check for check in panel.image_checks if check not in checks)
    return {"image_checks": checks}


def _profile_knowledge_bundle_dir(build_profile: Any) -> str:
    """The knowledge bundle *build_profile* names, relative to the project root.

    Read from the ``config:`` overrides the rendered config is about to be
    written from, in every spelling ``facility_knowledge.bundle_path`` can take.
    A relative bundle path anchors at the project root, which the image carries
    whole, so an absolute path, or one that climbs out of the project, names
    nothing here.

    Args:
        build_profile: The resolved profile for the render being built.

    Returns:
        The normalized project-relative posix path, or ``""`` when the profile
        names no bundle inside the project.
    """
    import posixpath
    import re

    from .build_profile_reach import spelled_values

    overrides = build_profile.config if isinstance(build_profile.config, dict) else {}
    for _spelling, value in spelled_values(overrides, "facility_knowledge.bundle_path"):
        if not isinstance(value, str) or not value.strip():
            continue
        relative = posixpath.normpath(value.strip())
        if relative.startswith(("/", "../")) or relative in (".", ".."):
            return ""
        # The path is written into a shell line; anything outside this set is
        # left to the operator's own image step.
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", relative):
            from . import output

            output.warn_fact(
                logger,
                f"The image leaves the ownership of the knowledge bundle {relative} "
                "to the operator.",
                "Its path holds a character outside letters, digits, '.', '_', '-' and '/'.",
                "rename the bundle directory to those characters",
            )
            return ""
        return relative
    return ""


def _profile_preset(build_profile: BuildProfile) -> str | None:
    """The preset this profile records, or ``None`` for a hand-written one.

    Two records can name that preset, and they are asked in this order:

    1. ``provenance.preset`` — what ``osprey init`` materialized this profile
       from. Every profile OSPREY emits carries it.
    2. ``inherited_preset`` — the bundled preset the profile's ``extends:``
       chain reached, stamped on by resolution. This is what answers for a
       hand-written profile that says ``extends: hello-world`` and records no
       ``provenance:`` block; without it that profile would build on the
       framework default instead of the preset it inherited.

    One rule, asked in one place: the packaged trees the build copies and the
    preset the project's manifest is stamped with must name the same preset, or
    a reader of the manifest would be told a different story than the render
    followed.

    Args:
        build_profile: The resolved profile being rendered.

    Returns:
        The recorded preset's name, or ``None`` when the profile records none.
    """
    if build_profile.provenance is not None:
        return build_profile.provenance.preset
    return build_profile.inherited_preset


def _profile_data_bundle(build_profile: BuildProfile) -> str:
    """The packaged app bundle whose non-config trees this build copies.

    The bundle names a directory under ``templates/apps/`` holding a ``web/``
    tree, an optional ``services/`` tree and the per-user context baseline. It
    is NOT a profile key: what a deployment configures is stated by its own
    ``config:`` block, and the packaged tree its ``web/`` was seeded from is a
    fact about the preset ``osprey init`` materialized. So it is read back from
    the preset the profile records — see :func:`_profile_preset` for which
    record answers — not from the profile's own keys.

    Args:
        build_profile: The resolved profile being rendered.

    Returns:
        The bundle the recorded preset names; the bundle the profile's
        ``extends:`` chain reached when that record names a preset this
        installation does not ship; the framework default for a profile with
        neither — which is the value the loader used to default this to anyway.
    """
    from .build_profile_presets import _preset_exists, preset_data_bundle

    provenance = build_profile.provenance
    named = provenance.preset if provenance is not None else None
    if named is not None and _preset_exists(named) is None:
        # The profile names a preset this installation does not ship — renamed,
        # removed, or from another OSPREY. The `extends:` chain still resolved,
        # so the preset it reached answers instead: a profile that says
        # `extends: hello-world` and records a stale provenance preset builds on
        # the bundle it actually inherits rather than on the framework default.
        # Either way, name the bundle the build ends up copying — it decides
        # which packaged `services/` and `machine_data/` trees it takes.
        bundle = preset_data_bundle(build_profile.inherited_preset)
        logger.warning(
            "Profile provenance names preset %r, which this OSPREY does not ship. "
            "Falling back to the %r data bundle for the packaged trees this build "
            "copies. Re-materialize the profile from a preset this release carries, "
            "or check the OSPREY version it was created with.",
            named,
            bundle,
        )
        return bundle
    return preset_data_bundle(_profile_preset(build_profile))


def _profile_port_base(build_profile: Any) -> int:
    """The first port of the block this profile's deployment publishes into.

    The reading itself is
    :func:`~osprey.cli.build_profile_load.config_port_base`, which the profile
    parse runs too. One implementation on purpose: a base the parse and the
    build could disagree about is a deployment published at one set of ports
    and addressed at another. This is the build's way in, taking the resolved
    profile rather than the merged document.

    Args:
        build_profile: The resolved profile being rendered.

    Returns:
        The configured base, or the layout default when the profile names none.

    Raises:
        ValueError: If the profile's base is below 1024 or its block would run
            past port 65535. The build stops here rather than rendering the
            deployment at the default base, which would silently publish
            somewhere the author did not ask for.
    """
    from .build_profile_load import config_port_base

    return config_port_base(build_profile.config)


_ARIEL_SERVER_ENABLED_KEY = "claude_code.servers.ariel.enabled"
"""The one ``config:`` leaf that overrides the ARIEL server's shipped default."""


def _ariel_server_enabled(build_profile: Any) -> bool:
    """Whether the ARIEL MCP server resolves enabled for *build_profile*.

    The framework template gates two derived blocks on this —
    ``logbook.composition.provider`` and the ARIEL semantic processor's
    ``provider``/``model.model_id`` — because both configure a surface that
    only exists when that server runs. Rendering them for a deployment with no
    logbook would put a provider name against a module nothing loads.

    The rule is the one :func:`osprey.registry.mcp.resolve_servers` applies to a
    framework server: an explicit ``claude_code.servers.ariel.enabled`` boolean
    wins, and with none the server's own ``default_enabled`` decides. It is
    re-derived here rather than resolved, because ``resolve_servers`` wants the
    RENDERED config — which is what this context is being built to produce.
    ARIEL declares no ``condition``, so no third branch applies.

    Two spellings that DISAGREE are refused rather than resolved. ``config:``
    may write the leaf dotted, as a dotted prefix over a mapping, nested, or
    any mix, and the two readers of this one fact walk those spellings in
    opposite orders: :func:`~osprey.cli.build_profile_reach.spelled_values`
    reports every split outermost-first, while
    ``build_profile_model._config_lookup`` — which
    :func:`osprey.registry.mcp.resolve_servers` ultimately reads through — takes
    the longest dotted match at each step. A profile spelling the leaf twice
    with different answers would gate this template one way and start the server
    the other, so the build stops and names both lines instead of picking.

    Args:
        build_profile: The resolved profile being rendered.

    Returns:
        ``True`` when the render should carry the ARIEL-dependent blocks.

    Raises:
        BuildProfileError: If the profile spells
            ``claude_code.servers.ariel.enabled`` more than once with
            contradicting booleans.
    """
    from osprey.registry.mcp import FRAMEWORK_SERVERS

    from .build_profile_reach import spelled_values

    stated = [
        (spelling, value)
        for spelling, value in spelled_values(build_profile.config, _ARIEL_SERVER_ENABLED_KEY)
        if isinstance(value, bool)
    ]
    if len({value for _spelling, value in stated}) > 1:
        lines = ", ".join(f"{spelling}: {value!r}" for spelling, value in stated)
        raise BuildProfileError(
            f"{_ARIEL_SERVER_ENABLED_KEY} is spelled more than once with different "
            f"answers ({lines}). One fact, one line — keep the spelling you mean and "
            f"drop the other from profile.yml."
        )
    if stated:
        return stated[0][1]
    return FRAMEWORK_SERVERS["ariel"].default_enabled


def profile_model_call_view(
    build_profile: Any, repo_root: Path, *, groups: Iterable[RenderGroup]
) -> dict[str, Any]:
    """The config a build of *build_profile* renders, as far as a profile says it.

    ``osprey validate`` judges a profile without rendering it, and the keys
    :func:`osprey.models.inner_calls.inner_model_calls` reads are written by the
    framework template from profile fields. This is
    :func:`~osprey.cli.build_profile_deploy.build_lint_view`, the one mirror of
    the build's derived keys, handed those fields and nested.

    The channel-finder block is read off the profile's own ``agents:``. A
    profile that takes the agent from its preset's selection instead shows no
    paradigm here, so ``osprey validate`` stays silent on it and ``osprey
    build``, which reads the render, reports it.

    *groups* are the deployment's render groups
    (:func:`~osprey.cli.build_profile_deploy.deployment_render_groups`), so the
    view projects the renders the build would write.
    """
    from osprey.deployment.web_terminals.lint import _nest_dotted

    from .build_profile_deploy import build_lint_view, profile_dispatch_tier

    selects_finder = "channel-finder" in (build_profile.agents or [])
    return _nest_dotted(
        build_lint_view(
            build_profile.deploy,
            build_profile.config or {},
            build_profile.project_name,
            groups=groups,
            profile_root=repo_root,
            dispatch_tier=profile_dispatch_tier(build_profile),
            provider=build_profile.provider,
            pipeline=build_profile.channel_finder_mode if selects_finder else None,
            ariel_server_on=_ariel_server_enabled(build_profile),
            provider_catalog=load_provider_catalog(repo_root).entries,
        )
    )


def _repo_render_context(
    build_profile: Any,
    *,
    repo_root: Path,
    build_dir: Path,
    runtime_root: str | None,
    project_deps: list[str],
    skip_deps: bool,
    runtime_interpreter: str | None = None,
    deployment_packages: Sequence[DeploymentPackage] = (),
    image_platform: str | None = None,
) -> dict[str, Any]:
    """The template context for a four-zone render.

    Two values in here are what make the render a *repo's* render rather than a
    directory's:

    ``project_root`` is the REPO root, not the directory being written. The
    render lives one level down in ``build/``, and every relative path in the
    generated config — the agent-data root, the audit log, the mounted ``.env``
    — is anchored on this value, so anchoring it on the render would put the
    deployment's durable state inside the zone that is wiped on every build.
    ``--runtime-root`` substitutes the path a *container* sees the repo at, for
    a build whose output runs somewhere other than where it was made.

    ``current_python_env`` is the interpreter every process that imports osprey
    is launched with — MCP servers, framework hooks, ``{current_python_env}``
    substitution in the registry — so every branch must produce one that has
    osprey importable. It names the venv's FINAL path, which is where the venv
    is created and where the swap leaves it. *runtime_interpreter* replaces the
    whole derivation for a render whose processes start on another machine
    (:data:`_CONTAINER_INTERPRETER`), where none of this filesystem's answers
    exist.

    ``port_base`` is the third, and it is resolved here because this is the
    one place that holds both the profile and every render made from it: the
    project render, the renders and the reading of what the app
    template deploys at its defaults all take their ports from this value.

    ``ariel_server_on`` is the flag the framework template gates its two
    ARIEL-dependent blocks on; see :func:`_ariel_server_enabled`.

    Raises:
        ValueError: If the profile's ``deployment.port_base`` is out of range;
            see :func:`_profile_port_base`.
    """
    context: dict[str, Any] = {
        # Gates the rendered config's `services:`/`deployed_services:` blocks.
        "deploy_services": build_profile.deploy_services,
        "project_root": str(runtime_root or repo_root),
        "dependencies": project_deps,
        "pip_dependency_args": " ".join(shlex.quote(d) for d in project_deps),
        # The directory, at the image context's root, holding the deployment's
        # own package wheels the dependency list names; empty with none.
        "deployment_packages_dir": DEPLOYMENT_PACKAGES_DIRNAME if deployment_packages else "",
        # Each of those wheels, by distribution and file: the image binds the
        # name the dependency list carries to its staged wheel.
        "deployment_wheels": [{"name": p.name, "wheel": p.wheel_name} for p in deployment_packages],
        # The per-panel image checks of Dockerfile.j2, for a profile that
        # selects a sidecar panel asking for them.
        **_profile_image_checks_context(build_profile),
        # The directory Dockerfile.j2 hands to the agent's user beside `var/`:
        # the knowledge bundle the profile names, relative to the project root.
        "knowledge_bundle_dir": _profile_knowledge_bundle_dir(build_profile),
        # The base this deployment's whole port block hangs off, resolved from
        # the profile ONCE and handed down: every framework port the render
        # writes is derived from this value by the template manager, so no
        # consumer downstream falls back to the layout's own default.
        "port_base": _profile_port_base(build_profile),
        # The workspace members a git+ OSPREY_PIP_SPEC pre-installs from the
        # monorepo's packages/ subdirectories in Dockerfile.j2's deps layer. From
        # the installed framework's constant, since a deployed framework has no
        # monorepo pyproject.toml to read the workspace from.
        "workspace_members": list(WORKSPACE_MEMBERS),
    }
    if image_platform:
        # The rendered FROM names the platform the deployment's wheels were judged
        # against and `osprey up` builds for; unset, it stays bare.
        context["image_platform"] = image_platform
    if build_profile.provider:
        context["default_provider"] = build_profile.provider
    if build_profile.model:
        context["default_model"] = build_profile.model
    if build_profile.channel_finder_mode is not None:
        context["channel_finder_mode"] = build_profile.channel_finder_mode
    if build_profile.default_panel:
        context["default_panel"] = build_profile.default_panel
    if build_profile.panel_presets:
        context["panel_presets"] = build_profile.panel_presets
    context["ariel_server_on"] = _ariel_server_enabled(build_profile)

    python_env = build_profile.python_env or "project"
    if runtime_interpreter:
        # Known, not derived: the processes this render describes start inside
        # an image, so no path on this filesystem — venv or generating
        # interpreter — is one of them. Ahead of the profile's own
        # `python_env:`, which names a path on the machine that BUILDS.
        context["current_python_env"] = runtime_interpreter
    elif skip_deps:
        # No venv was created. The interpreter running osprey is the one
        # interpreter guaranteed to have osprey importable — a bare "python"
        # gambles on a PATH that subprocess contexts do not inherit.
        context["current_python_env"] = sys.executable
    elif python_env == "project":
        context["current_python_env"] = str(build_dir / ".venv" / "bin" / "python")
    elif python_env == "build":
        context["current_python_env"] = sys.executable
    else:
        context["current_python_env"] = python_env

    # Provenance, not configuration: the profile's `environment:` block
    # verbatim, so a rendered config states which environment it was built from.
    environment = build_profile.environment
    context["environment_python"] = environment.python
    context["environment_packages"] = list(environment.packages or [])
    context["environment_inherit_exclude"] = list(environment.inherit_exclude or [])
    return context


def _attached_service_overrides(config_overrides: Mapping[str, Any]) -> dict[str, Any]:
    """The override set an ATTACHED render applies, with the services stripped.

    The other half of :func:`_inject_services`: what fills a deploying render's
    ``services:``/``deployed_services:`` is the injectors, and what fills an
    attached one's is nothing at all. An attached project
    (``deploy_services: false``) deploys none of its own — it connects to the
    stack another OSPREY deployment runs on the same host — and what it may
    dial is copied in from that host's render afterwards, gated key by gated
    key, by the Reach Contract (:func:`attached_render_overrides`).

    What it says about the stack it CLAIMS TO DEPLOY therefore says nothing
    true. A preset's ``config:`` spells ``services.*`` and
    ``deployed_services`` because a preset describes the deploying shape; a
    profile flips ``deploy_services`` independently of the preset it extends,
    so the suppression belongs here on the override path rather than in a
    template that cannot see the flip.

    Carrying that through goes wrong in two ways. A non-empty
    ``deployed_services`` is exactly what tells
    :func:`osprey.deployment.reach.reach_errors` it is reading a DEPLOYING
    render, so every consumer switched on for a service the preset's list
    omits — the ones the injectors would have appended — is refused, on the
    one render whose whole point is that it dials someone else's ports. And
    each inherited ``services.<name>`` block is an address with nothing
    published behind it.

    So the drop is scoped to the claim: a ``services.<name>`` key goes only
    when ``<name>`` is in the inherited ``deployed_services``. A block for a
    service the profile never claims to run is the opposite statement — an
    EXTERNAL endpoint the facility already operates, which is how an attached
    render reaches a store its host does not deploy (``services.graphdb.uri``
    beside its ``port_host``, the spelling ``reach_errors`` itself prescribes
    when a consumer has nothing to dial). Dropping those would delete the only
    answer to the refusal they prevent. The profile's spelling is not
    unexamined either way: :func:`reach_override_errors` has already refused it
    if it contradicts what the host's render projects.

    One kind of ``services.<name>`` key is not a claim about the stack at all:
    a key that names a file in the render's OWN data tree —
    ``services.graphdb.ttl_path``, the corpus the build derives the search
    index from, which it writes to ``data/channel_databases/graph.duckdb`` in
    the same tree. An attached render stages that ``data/`` tree like any
    other, and its build and its containers read both files from it, so the key
    is as true for the render as for its host. Which keys those
    are is the Reach Contract's declaration
    (:attr:`osprey.deployment.reach.ReachContract.render_local`), read here
    through :func:`osprey.deployment.reach.render_local_keys`, and they are
    kept whether or not the service is claimed.

    The bare ``services`` key goes unconditionally: a whole-mapping override
    restates the deploying shape wholesale, which is the statement an attached
    render must not make.

    Args:
        config_overrides: The merged override set — the profile's ``config:``
            under the derived blocks — as a deploying render would apply it.

    Returns:
        The same overrides without the claimed stack's service keys, and with
        ``deployed_services`` emptied.
    """
    from osprey.deployment.reach import render_local_keys

    claimed = {str(name) for name in (config_overrides.get("deployed_services") or [])}
    render_local = render_local_keys()
    kept: dict[str, Any] = {}
    for key, value in config_overrides.items():
        if key in ("services", "deployed_services"):
            continue
        if key.startswith("services.") and key.split(".")[1] in claimed and key not in render_local:
            continue
        kept[key] = value
    kept["deployed_services"] = []
    return kept


def _deploys_live_switches(shared: _SharedRenderInputs, build_profile: Any) -> bool:
    """Whether this build injects the live-switches service.

    Decided from the deployment's roster and the build's access levels, which
    are resolved before any render (:attr:`_SharedRenderInputs.logins`), so the
    host reading and every render of the build agree; a render that belongs to
    no build has no access levels and so no service.
    """
    from .build_profile_panels import deploys_live_switches

    return deploys_live_switches(
        build_profile.config,
        (resolved.profile.config for _group, _file, _project, resolved in shared.logins or ()),
    )


def _inject_services(
    build_profile: Any,
    profile_dir: Path,
    project_path: Path,
    *,
    facility_name: str = "",
    app_manifests: Sequence[AppManifest] = (),
    recorder: SourcesRecorder | None = None,
    live_switches: bool = False,
) -> list[str]:
    """Scaffold the service tree and inject every service the profile declares.

    Skipped wholesale for an attached project (``deploy_services: false``): its
    service sections were parsed and validated, but it deploys nothing of its
    own and connects to a services stack another OSPREY deployment runs on the
    same host. Its render carries an empty ``deployed_services: []`` — written
    by :func:`_attached_service_overrides`, which strips the claimed stack the
    profile's own ``config:`` inherited — so nothing here needs to run. What a
    profile spells is examined before it is dropped, not instead of:
    :func:`reach_override_errors` has already refused any spelling that
    contradicts what the hosting deployment's render projects.

    Order is load-bearing. The two chat bridges gate their ``depends_on`` and
    their in-network dispatcher URLs on ``event_dispatcher``/``dispatch_worker``
    already being in ``deployed_services``, which is what the dispatch injector
    writes there; the bluesky-web sidecar read-proxies the bluesky bridge and
    follows it for the same reason. OSPREY's own host-binding declarations are
    written last, once every injector (the dispatch pair's ``network`` among
    them) has settled which blocks are on the host network.

    ``facility_name`` is the facility's display name the dispatcher shows. The
    build hands it from its in-memory facility document, because the facility
    file reaches the project only after the injectors run; ``""`` has the
    dispatch injector read the project's facility identity instead.

    ``app_manifests`` are the applications the profile names. Their containers
    join the profile's own services, each with its rendered settings file.

    ``recorder``, when given, records each injector as the writer of the keys
    it sets, for the render's sources file.

    ``live_switches`` says whether the deployment runs the live-switches
    service, which no profile key names: the caller decides it once from the
    roster and the access levels (:func:`_deploys_live_switches`).

    Returns:
        The name of each component injected, in injection order — what the
        build reports as one step line. Empty when nothing was injected.
    """
    if not build_profile.deploy_services:
        logger.debug(
            "deploy_services: false. This is an attached project, so no services were "
            "scaffolded (it connects to a shared OSPREY services stack)."
        )
        return []

    # Every injector rewrites config.yml with a loader of its own, over the
    # file's bytes: what the render's edit session still holds has to land first.
    flush_config_edits(project_path / "config.yml")

    injected: list[str] = []

    def step(name: str, field: str | None = None) -> Any:
        if recorder is None:
            return contextlib.nullcontext()
        return recorder.step(recorder.derivation(name, field))

    with step("services"):
        svc_count = _copy_service_templates(project_path)
    if svc_count:
        logger.debug("  ✓ Copied %d service template(s)", svc_count)

    if build_profile.services:
        with step("services", "services"):
            psvc_count = _inject_profile_services(profile_dir, project_path, build_profile.services)
        logger.debug("  ✓ Injected %d profile service(s)", psvc_count)
        if psvc_count:
            # Counted rather than named: an unresolvable template is warned
            # about and skipped, so the profile's own keys can name more
            # services than were injected.
            injected.append(f"{psvc_count} profile service(s)")
    app_services = project_app_services(build_profile, app_manifests) if app_manifests else {}
    if app_services:
        with step("applications"):
            _inject_profile_services(profile_dir, project_path, app_services)
            write_app_configs(project_path, build_profile, app_services)
        injected.append(f"{len(app_services)} application service(s)")
    if build_profile.dispatch is not None:
        with step("dispatch", "dispatch"):
            _inject_dispatch(
                build_profile.dispatch, profile_dir, project_path, facility_name=facility_name
            )
        injected.append("event dispatch")
    if build_profile.nextcloud_bridge is not None:
        with step("nextcloud_bridge", "nextcloud_bridge"):
            _inject_nextcloud_bridge(build_profile.nextcloud_bridge, project_path)
        injected.append("Nextcloud Talk bridge")
    if build_profile.gchat_bridge is not None:
        with step("gchat_bridge", "gchat_bridge"):
            _inject_gchat_bridge(build_profile.gchat_bridge, project_path)
        injected.append("Google Chat bridge")
    if build_profile.teams_bridge is not None:
        with step("teams_bridge", "teams_bridge"):
            _inject_teams_bridge(build_profile.teams_bridge, project_path)
        injected.append("Microsoft Teams bridge")
    if build_profile.slack_bridge is not None:
        with step("slack_bridge", "slack_bridge"):
            _inject_slack_bridge(build_profile.slack_bridge, project_path)
        injected.append("Slack bridge")
    if build_profile.bluesky is not None:
        # The VA block is handed over because a two-lane deploy on a live
        # baseline puts its second lane on the virtual accelerator, and
        # _inject_va has not written that service to config.yml yet.
        # The base travels with the call: lane 2's port is re-checked against
        # the layout at the base this deployment resolved, and the injector has
        # no config of its own to read one from.
        with step("bluesky", "bluesky"):
            _inject_bluesky(
                build_profile.bluesky,
                project_path,
                build_profile.virtual_accelerator,
                base=_profile_port_base(build_profile),
            )
        injected.append("bluesky bridge")
    if build_profile.bluesky_web is not None:
        with step("bluesky_web", "bluesky_web"):
            _inject_bluesky_web(build_profile.bluesky_web, project_path)
        injected.append("bluesky web")
    if build_profile.optimizer is not None:
        with step("optimizer", "optimizer"):
            _inject_optimizer(build_profile.optimizer, project_path)
        injected.append("optimizer")
    if build_profile.optimizer_web is not None:
        with step("optimizer_web", "optimizer_web"):
            _inject_optimizer_web(build_profile.optimizer_web, project_path)
        injected.append("optimizer web")
    if build_profile.change_proposals is not None:
        with step("change_proposals", "change_proposals"):
            _inject_change_proposals(build_profile.change_proposals, project_path)
        injected.append("change proposals")
    if live_switches:
        from osprey.port_layout import default_port

        with step("live_switches", "live_switches"):
            _inject_live_switches(
                project_path,
                port=default_port("live_switches", base=_profile_port_base(build_profile)),
            )
        injected.append("live switches")
    if build_profile.virtual_accelerator is not None:
        with step("virtual_accelerator", "virtual_accelerator"):
            _inject_va(build_profile.virtual_accelerator, project_path)
        injected.append("virtual accelerator")
    # Must follow the VA injector: the recorder's compose template gates its
    # image source, startup ordering and Channel Access addressing on
    # `virtual_accelerator` being in `deployed_services`, which is exactly what
    # _inject_va writes there. The connection block and the archive's knobs are
    # not written here — they reach the rendered config through the derived
    # overrides, which an attached project also gets (see
    # va_archiver_config_overrides).
    if build_profile.va_archiver is not None:
        with step("va_archiver", "va_archiver"):
            _inject_va_archiver(build_profile.va_archiver, project_path)
        injected.append("archiver store")
    # Follows the config rather than a profile block: channel_directory.fleet.
    with step("server_fleet"):
        fleet = _inject_server_fleet(project_path)
    if fleet:
        injected.append("server fleet")
    # Must follow the VA injector, for the recorder's reason: the solver runs
    # the VA image and is wired only beside a deployed virtual accelerator.
    declares_engines = build_profile.virtual_accelerator is not None and _declares_engines(
        build_profile, profile_dir
    )
    with step("model_solver"):
        solver = _inject_model_solver(project_path, declares_engines=declares_engines)
    if solver:
        injected.append("model solver")

    with step("host_bindings"):
        _declare_bundled_host_bindings(
            project_path, profile_dir, {**(build_profile.services or {}), **app_services}
        )
    return injected


def _declares_engines(build_profile: Any, profile_dir: Path) -> bool:
    """Whether the deployment's machine root declares engine packages."""
    from osprey_facility.engine_packages import DECLARATION_FILE

    machine: Path = build_profile.resolved_facility_roots(profile_dir).machine
    return (machine / DECLARATION_FILE).is_file()


@click.command()
@click.option("--stream", "-s", is_flag=True, help="Stream lifecycle step output in real-time")
@click.option(
    "--skip-lifecycle", is_flag=True, help="Skip pre_build, post_build, and validate phases"
)
@click.option(
    "--skip-deps", is_flag=True, help="Skip venv creation and dependency installation (CI mode)"
)
@click.option(
    "--runtime-root",
    type=click.Path(),
    default=None,
    help="Override project_root in the rendered config, for a build whose output "
    "runs somewhere other than where it was made (e.g. --runtime-root /app/my-assistant)",
)
@click.option(
    "--dev",
    is_flag=True,
    help="Render a dev build: bake the local osprey checkout into the service "
    "images instead of the published release.",
)
@click.option(
    "--force-engine-build",
    is_flag=True,
    help="Build the virtual accelerator image carrying the declared engine packages "
    "even where a registry or prebuilt image would be pulled "
    "(also OSPREY_FORCE_ENGINE_BUILD=1).",
)
@repo_option
def build(
    stream: bool,
    skip_lifecycle: bool,
    skip_deps: bool,
    runtime_root: str | None,
    dev: bool,
    force_engine_build: bool,
    repo: Path | None,
) -> None:
    """Render this deployment repo's build/ from its profile.

    Run with no arguments, anywhere inside a deployment repo. It walks up to the
    repo's profile.yml and renders the whole OUTPUT zone from it: config.yml,
    the Claude Code artifacts, the data tree, the service templates and the
    compose files that deploy them.

    build/ is derived in full and holds nothing durable — your keys are in .env,
    the agent's memory is in var/ — so every build wipes and re-renders it. The
    render lands in build/.tmp and replaces build/ only once it has succeeded: a
    build that fails, or one you interrupt, leaves the previous build exactly as
    it was, still able to stop the stack it started.

    Renders files, never containers: rebuild while the stack is up and the
    change takes effect at the next `osprey up` or `osprey restart`.

    A machine that declares engine packages in simulation/engines.yaml is the
    exception: the build builds the virtual accelerator image carrying them
    (or pulls the one the profile names) and runs every engine call inside it,
    so it needs the container runtime. The declared packages are code from the
    facility tree, compiled and run on this host.

    Examples:

    \b
      # Render this repo's build/
      $ osprey build

      # Render another repo's, without cd-ing to it
      $ osprey build --repo ~/deployments/my-assistant

      # CI: no venv, no lifecycle hooks
      $ osprey build --skip-lifecycle --skip-deps

    \b
      # Dev build: images run this checkout, not the published release
      $ osprey build --dev
    """
    from .main import lifecycle_reporter
    from .summary_card import owns_summary_card, print_summary_card

    _rendered_config_cache.clear()

    # Both decided here rather than in `_build_repo`, because a chained build —
    # `init --up`, `up --build` — reaches that function with the chaining verb's
    # reporter already installed, and this is the entry that has to leave it
    # alone. `lifecycle_reporter` makes that decision for the reporter and
    # `owns_summary_card` the same one for the card, which the chaining verb
    # prints at the end of the whole run instead.
    owns_card = owns_summary_card()
    with lifecycle_reporter():
        _build_repo(
            repo,
            stream=stream,
            skip_lifecycle=skip_lifecycle,
            skip_deps=skip_deps,
            runtime_root=runtime_root,
            dev=dev,
            force_engine_build=force_engine_build,
        )
        if owns_card:
            # Resolved again rather than returned: `_build_repo` derives the
            # same root from the same argument, and a build that got here
            # resolved it successfully.
            print_summary_card(find_repo_root(repo), "built")
