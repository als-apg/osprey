"""Compose file generation and build directory setup.

Handles Jinja2 template rendering, service discovery, build directory
management, and Docker Compose file creation for container deployments.

Working-directory precondition: the render helpers here (:func:`setup_build_dir`,
:func:`_incremental_setup_build_dir`) resolve
``build_dir`` and each service's declared ``path`` RELATIVELY, against the
process working directory, and are called from the build with that directory at
the repo root. They are not safe to call from anywhere else. The one function
that answers a question rather than performing a render —
:func:`find_existing_compose_files` — takes an explicit ``base`` instead,
because its wrong answer is an empty list rather than an error.
"""

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined, Undefined, UndefinedError

from osprey import repo_layout
from osprey.agent_record.config import HISTORY_SERVICE, history_page_deployed
from osprey.agent_runner.claude_state import (
    CLAUDE_CONFIG_VOLUME_SUFFIX,
    CLAUDE_PROJECTS_VOLUME_SUFFIX,
    dispatch_claude_projects_volume,
)
from osprey.bluesky_bridge_connection import LANE_KEYS, SECOND_LANE_KEYS, lane_control_identity
from osprey.cli import output
from osprey.cli.phase_reporter import report_step
from osprey.deployment.build_cache import compose_cache_override_file
from osprey.deployment.channel_snapshot import compute_channel_snapshot
from osprey.deployment.compose_merge import _FILE_MODE as _COMPOSE_FILE_MODE
from osprey.deployment.compose_merge import ComposeMergeError, _load_compose_document
from osprey.deployment.control_identity import (
    CONTROL_IDENTITY_CONTAINER_DIR,
    CONTROL_IDENTITY_CONTAINER_PATH,
)
from osprey.deployment.errors import DeploymentPreconditionError
from osprey.deployment.image_facts import stated_image_platform
from osprey.deployment.proxy_env import (
    NETWORK_NAMES_KEY,
    compose_proxy_override,
    service_network_names,
    write_proxy_override,
)
from osprey.deployment.qmd_service import (
    ARIEL_CORPUS,
    OKF_CORPUS,
    is_loopback_bind,
    resolve_bind_address,
)
from osprey.deployment.runtime_helper import (
    CONFIG_DIGEST_VAR,
    ComposeProvider,
    get_runtime_command,
    runtime_env,
)
from osprey.deployment.subprocess_capture import run_captured
from osprey.deployment.upstream_images import (  # noqa: F401  (re-exported)
    DOCKER_HUB,
    UPSTREAM_IMAGES,
    hub_image,
    upstream_image,
)

# The dev-wheel build, per-process cache, and staging-copy helpers live in
# wheel_build; the copy helper is invoked here by _stage_dev_wheel_for_context,
# and the cache reset is re-exported (redundant-alias) so the deployment tests
# and conftest keep patching / importing it from this module's namespace.
from osprey.deployment.wheel_build import (
    _copy_local_framework_for_override,
    _staged_dev_artifact_paths,
    preflight_dev_mode,
)
from osprey.deployment.wheel_build import (
    _reset_wheel_build_cache as _reset_wheel_build_cache,
)
from osprey.port_layout import layout_ports, resolve_port_base

# The single config key naming the channel-limits database, spelled once in the
# validator that enforces it: the bind source on the host, the mount target in
# the container and every refusal that names the key back to the operator all
# read it from there.
from osprey_connectors import dotenv, yaml_loader
from osprey_connectors.config import ConfigBuilder, load_project_config
from osprey_connectors.control_system import LIMITS_DATABASE_CONFIG_KEY
from osprey_connectors.log_filter import quiet_logger
from osprey_connectors.logger import get_logger
from osprey_connectors.safety_file import SHARED_DIR_MODE, atomic_replace
from osprey_facility import source_tree

logger = get_logger("deployment.compose")

#: The limits file a build renders the limits database from, as a remedy names it.
_LIMITS_SOURCE_DISPLAY = repo_layout.display_path("facility", source_tree.path("limits"))


def _report_fact(message: str) -> None:
    """Report ``message`` under this module's logger.

    The promotion contract lives in :func:`osprey.cli.output.report_fact`; this
    binds it to the compose logger so call sites pass the line alone.

    Args:
        message: The finished line, built by the caller.
    """
    output.report_fact(logger, message)


SERVICES_DIR = "services"
SRC_DIR = "src"
OUT_SRC_DIR = "repo_src"

TEMPLATE_FILENAME = "docker-compose.yml.j2"

#: Where a simulator container reads its scenario state, as the simulator's
#: compose template mounts it.
_SCENARIO_STATE_CONTAINER_PATH = "/state/simulation"
#: The history page's template directory under ``services/``.
HISTORY_TEMPLATE_DIR = HISTORY_SERVICE
#: The agent-record service's template directory under ``services/``. Its
#: compose service key is ``agent-record``.
AGENT_RECORD_TEMPLATE_DIR = "agent_record"

#: Template directory of the archive job, the one-shot work that takes the
#: deployment's model (:mod:`osprey.simulation.archive_job`). Its compose file is
#: rendered wherever there is work for the job (:func:`archive_job_rendered`) and
#: is never one of the files a start hands to compose.
ARCHIVE_JOB_TEMPLATE_DIR = "archive_job"
COMPOSE_FILE_NAME = "docker-compose.yml"

#: The deployment's one secret store, at the repo root. Compose is pointed at it
#: explicitly (``--env-file``) on every invocation, and the containers mount it
#: from there — never from the render, which every build re-creates.
COMPOSE_ENV_FILENAME = ".env"

#: The committed, non-secret defaults file beside it — lower precedence than
#: :data:`COMPOSE_ENV_FILENAME` wherever both are delivered. Taken from
#: :mod:`osprey_connectors.dotenv` rather than re-typed, so the renderer that lists
#: the chain and the helpers that merge it cannot disagree about the filename.
ENV_SHARED_FILENAME = dotenv.ENV_SHARED_FILENAME

#: Machine-readable record of WHICH env-chain files a render found, written into
#: the render's output base beside the compose files it explains. The render
#: fixes chain membership: whichever files existed then are the ones the
#: rendered ``env_file:`` lists name and the ones the invocation's ``--env-file``
#: flags point at. A deploy that finds a different set on disk is running
#: compose files that describe a different chain, which is why ``osprey up``
#: reads this back and refuses on a mismatch rather than discovering it as a
#: missing value inside a container.
#:
#: Deliberately a sidecar rather than a comment inside a rendered compose file:
#: the record has to exist for a deployment with no services at all, and every
#: rendered compose file stays byte-identical to what it was before the chain
#: existed. Deliberately JSON with plain filenames, not paths: a build renders
#: in a staging tree that is later moved, so an absolute path recorded here
#: would name a directory that no longer exists by the time anything reads it.
ENV_CHAIN_MARKER_FILENAME = "env-chain.json"

#: The key holding the ordered filename list inside that file.
ENV_CHAIN_MARKER_KEY = "env_chain"

#: The render's own statement of OSPREY's attribution labels for every service
#: it rendered: project name, checkout identity, project path and config
#: digest. Every compose invocation passes it after the rendered files, so its
#: values win and a service template does not have to spell those labels. It is
#: written beside the env-chain record, at the render's output base, and read
#: from ``<repo>/build/``.
LABELS_OVERRIDE_FILENAME = "osprey-labels.override.yml"

#: Header of the labels override. Fixed text, so the file's bytes are a function
#: of the render and nothing else.
_LABELS_OVERRIDE_HEADER = f"""\
# {LABELS_OVERRIDE_FILENAME} — generated by the render. Do not edit.
#
# OSPREY's labels for every service the render produced, and the platform of
# every service compose builds when images.platform states one. Every compose
# command OSPREY runs passes this file last, so these values win over the
# templates'. The x- key lists every name a rendered service answers to on
# the compose network; a deployment behind a site proxy reaches them directly.
"""

#: Where a project image holds its deployment repo: ``templates/project/
#: Dockerfile.j2``'s ``WORKDIR /app/<project_name>``. Spelled here so the one
#: template that mounts a volume INTO that repo takes the path from the same
#: derivation the image was built with instead of re-typing the prefix.
_CONTAINER_APP_ROOT = "/app"

#: Directory the qmd sidecar's read-only corpus mounts live under, inside the
#: container. Each corpus lands at ``<root>/<collection>``, so the mount target
#: and the collection name cannot drift apart.
QMD_CORPUS_ROOT = "/corpus"

#: qmd collection the OKF facility-knowledge bundle is indexed under. This is a
#: contract, not a label: a query filters on the collection name, so this must
#: equal ``osprey.services.facility_knowledge.okf.bundle.OKF_COLLECTION``.
#: Taken from the qmd schema rather than from the facility-knowledge service,
#: because rendering a compose file must not drag that service into the
#: deployment import graph; a test asserts the two spellings agree.
QMD_OKF_COLLECTION = OKF_CORPUS

#: qmd collection ARIEL's markdown mirror is indexed under. Same contract: the
#: ARIEL search module filters on this name.
QMD_ARIEL_COLLECTION = ARIEL_CORPUS

#: Where a SERVICE image holds the deployment project's mounted files. Distinct
#: from ``_CONTAINER_APP_ROOT``/``<project_name>``, which is where a *project*
#: image holds the repo it was built from: the bluesky, bluesky_web and
#: archiver_recorder images instead take the project's files as bind mounts
#: under this one fixed root, and read their config from
#: ``/app/project/config.yml``. Spelled here because a mount target computed
#: host-side has to agree with the directory the container's own config lookup
#: resolves relative paths against.
_CONTAINER_PROJECT_ROOT = "/app/project"

#: Where a reader container sees the read-only control-context TREE — the whole
#: ``control_target/`` root, one directory per identity, which a container reads
#: to learn whether the identity behind an owned write has narrowed itself to
#: another machine.
#:
#: Deliberately OUTSIDE both ``/app/<project>`` and ``/app/project``, and so
#: outside every container's own ``var/`` state zone. ``entrypoint.sh``'s
#: ``hand_back_state_zone`` chowns everything under ``var/`` to the container
#: account on every start, and a chown across a read-only bind fails with EROFS
#: and warns on every start; a target outside the zone is never walked, so the
#: bind needs no prune entry to stay quiet and stays correct in an image whose
#: entrypoint predates the prune. It is also never a container's own state
#: directory: the tree is the HOST's copy of every identity's record, and
#: mounting it over the place a container writes its own would silence that
#: container's writes behind a read-only mount.
_CONTAINER_CONTROL_TREE_DIR = "/osprey/control_tree"


def resolve_repo_root(config=None, config_path=None):
    """The deployment repo a compose invocation is pinned to.

    Every path a compose file spells relatively — bind-mount sources, build
    contexts, ``env_file`` entries — is resolved by compose against ONE
    directory, the compose project directory. This function answers what that
    directory is, and :func:`compose_base_cmd` pins it — with
    ``--project-directory``, or, for a provider that does not parse that flag,
    with the shape described there — so it is never inferred from the working
    directory the verb happened to be typed in.

    Resolution order, most authoritative first:

    1. The config *path*, when the caller has one: the repo is the directory
       holding it, or its parent when the config sits in the ``build/`` zone
       (:func:`osprey_connectors.workspace.repo_root_for_config`). Filesystem truth,
       and the only answer immune to a rewritten ``project_root``.
    2. The config's ``project_root`` key — but only when it names a directory
       that exists here. A project built with ``--runtime-root`` records the
       path it will run at *inside a container* (``/app/<name>``), which is not
       a host path at all; taking it would pin compose to a directory the host
       does not have.
    3. The working directory. Every repo-scoped verb chdirs into the repo root
       before reaching a compose invocation, so this is correct — and it is what
       the whole deployment layer relied on implicitly before the contract
       existed.

    Args:
        config: Loaded ``config.yml`` mapping, or ``None``.
        config_path: Path to that config file, when the caller has it.

    Returns:
        An absolute path to the deployment repo root.
    """
    from osprey_connectors.workspace import repo_root_for_config

    if config_path:
        return repo_root_for_config(Path(config_path).expanduser().absolute())

    configured = (config or {}).get("project_root")
    if configured:
        candidate = Path(str(configured)).expanduser()
        if candidate.is_dir():
            return candidate.absolute()

    return Path.cwd().absolute()


#: Label key carrying WHICH CHECKOUT created a container. Two checkouts of one
#: deployment on a single host that declare the same project name share a
#: compose project; this label tells their containers apart, which is what lets
#: ``up`` refuse to start over the other copy and ``reset`` refuse to remove it
#: (:mod:`osprey.deployment.container_ownership`). It is on containers only:
#: volumes belong to the project by name, ``<project>_<volume>``, and carry no
#: checkout label.
REPO_ID_LABEL = "com.osprey.repo-id"

#: Label naming the compose project a container belongs to. The generated
#: labels override gives it to every rendered service, with the value
#: :func:`resolve_project_name` returns.
PROJECT_LABEL = "osprey.project.name"

#: Label carrying the deployment repo path recorded at render time. ``osprey
#: reset``'s path evidence falls back to it when compose's own working-dir
#: record is absent.
PROJECT_ROOT_LABEL = "osprey.project.root"

#: Label carrying the as-built config fingerprint. Its value is interpolated
#: from :data:`~osprey.deployment.runtime_helper.CONFIG_DIGEST_VAR` at compose
#: time, so a changed config changes the label and compose recreates the
#: container.
CONFIG_DIGEST_LABEL = "osprey.config.digest"


def repo_identity(repo_root):
    """A short, stable identity for the deployment repo at *repo_root*.

    ``sha256`` of the resolved absolute path, truncated to 12 hex characters —
    enough to tell the checkouts on one host apart, short enough to read in a
    ``docker inspect``. Symlinks are resolved, so two spellings of one directory
    produce one identity rather than two.

    The PATH, not its contents: the question this answers is "which checkout is
    this?", which has to survive every edit to the repo and every rebuild of it.

    The single spelling of the rule, deliberately, because every consumer
    compares against it and a second derivation would eventually disagree with
    the first — at which point one verb would act on a set of containers another
    verb reports. The consumers today: :func:`_inject_project_metadata` renders
    it into :data:`REPO_ID_LABEL`, which the generated labels override gives every
    container and the templates give every named volume, ``osprey down`` uses it
    to find this deployment's containers when ``build/`` no longer holds the
    compose files that declared them, ``osprey reset`` uses it to refuse removing
    resources that belong to a different checkout of the same name, ``osprey
    status`` uses it to sort every container on the host by which checkout it
    belongs to, and a start compares it with the identity the override states
    and refuses a build rendered for another checkout. Any new one derives it
    from here too.

    :param repo_root: The deployment repo root.
    :return: 12 lowercase hex characters.
    """
    import hashlib

    resolved = Path(repo_root).expanduser().resolve()
    return hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]


def env_chain_names(repo_root):
    """Filenames of the env-chain files present at *repo_root*, in chain order.

    The single probe every part of a render asks its chain question through —
    the per-file flags the templates gate on, the membership marker
    (:func:`record_env_chain_membership`) and the ``--env-file`` fragment
    (:func:`compose_env_file_args`) — so a render cannot list one chain in a
    compose file and record or pass a different one.

    Bare filenames rather than paths, because that is what all three want: the
    templates spell them relative to the pinned compose project directory, and
    the marker has to survive the render being moved.

    :param repo_root: The deployment repo root.
    :return: e.g. ``[".env.shared", ".env"]`` — lowest precedence first, missing
        members skipped.
    """
    return [path.name for path in dotenv.chain_files(Path(repo_root))]


def compose_env_file_args(repo_root: str | Path) -> list[str]:
    """One ``--env-file`` flag per env-chain file at *repo_root*, in chain order.

    ``--env-file`` decides which values compose substitutes into every
    ``${VAR}`` in every compose file, so each path is spelled absolute and
    anchored on the repo rather than on the working directory. Resolved against
    anything but the deployment's own chain, it starts the stack with empty
    credentials and no error at all.

    The flag is REPEATED — ``--env-file <repo>/.env.shared --env-file
    <repo>/.env`` — so both files are visible to interpolation, with ``.env``
    last and therefore winning on any key both set. That is the Docker Compose
    v2 reading of repeated ``--env-file``, and this fragment is the docker
    shape; a provider that instead keeps only the last file it is handed is
    given one pre-merged file by the invocation seam
    (:func:`osprey.deployment.container_lifecycle._env_file_args`) rather than
    this list, because passing this list to it would silently drop
    ``.env.shared``.

    A repo with no chain file at all gets the empty list rather than a missing
    file passed anyway — compose hard-fails on an ``--env-file`` that is not
    there. The warning is for that case only: a repo carrying just
    ``.env.shared`` has an env chain, and telling its operator the environment
    is empty would be false.

    :param repo_root: The deployment repo root.
    :return: The argv fragment, ready to splice into a compose invocation.
    """
    chain = dotenv.chain_files(Path(repo_root))
    if not chain:
        # The remedy rides on the warning rather than on a line of its own: it
        # is the second half of the same fact, and on its own it reads as an
        # instruction nobody asked for.
        remedy = (
            "cp .env.example .env, then edit .env to fill in the API keys"
            if (Path(repo_root) / ".env.example").is_file()
            else "create .env at the repo root with this deployment's secrets in it"
        )
        logger.warning(
            "No .env file found - services will start with default/empty environment variables\n"
            f"  → {remedy}"
        )
        return []

    args: list[str] = []
    for env_file in chain:
        args.extend(("--env-file", str(env_file)))
    return args


def record_env_chain_membership(out_base, chain_names):
    """Write the render's chain membership to *out_base*, and return the path.

    Called once per render, from :func:`prepare_compose_files`, so the record
    describes the same probe the rendered compose files were built from. See
    :data:`ENV_CHAIN_MARKER_FILENAME` for what a reader does with it.

    :param out_base: The render's output base — where the compose files land.
    :param chain_names: Chain filenames in chain order (:func:`env_chain_names`).
    :return: Path to the written marker.
    """
    base = Path(out_base)
    base.mkdir(parents=True, exist_ok=True)
    marker = base / ENV_CHAIN_MARKER_FILENAME
    marker.write_text(
        json.dumps({ENV_CHAIN_MARKER_KEY: list(chain_names)}, indent=2) + "\n",
        encoding="utf-8",
    )
    return marker


def read_rendered_env_chain(repo_root, build_dir=None):
    """The chain membership a render recorded, or ``None`` when there is none.

    The read side of :data:`ENV_CHAIN_MARKER_FILENAME`, for the deploy-time
    check that the chain on disk still matches the one the compose files
    describe.

    ``None`` — no marker, an unreadable one, or a payload that is not a list of
    filenames — means "this render recorded nothing", which is what a render
    from before the marker existed looks like. The caller decides what to do
    with that; it is deliberately not reported as a mismatch, because a
    mismatch is a refusal and "no record" is not evidence of one.

    :param repo_root: The deployment repo root.
    :param build_dir: The render zone's name, when it is not the default
        ``build``.
    :return: Recorded chain filenames in chain order, or ``None``.
    """
    from osprey_connectors.workspace import BUILD_DIR_NAME

    marker = Path(repo_root) / (build_dir or BUILD_DIR_NAME) / ENV_CHAIN_MARKER_FILENAME
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    recorded = payload.get(ENV_CHAIN_MARKER_KEY) if isinstance(payload, dict) else None
    if not isinstance(recorded, list) or not all(isinstance(name, str) for name in recorded):
        return None
    return recorded


def labels_override_path(repo_root):
    """Where a deployment's labels override is read from: ``<repo>/build/``.

    :param repo_root: The deployment repo root.
    :return: Path of :data:`LABELS_OVERRIDE_FILENAME` in the render zone.
    """
    from osprey_connectors.workspace import BUILD_DIR_NAME

    return Path(repo_root) / BUILD_DIR_NAME / LABELS_OVERRIDE_FILENAME


class RenderedCheckout(NamedTuple):
    """What a render stated about which checkout its build is for.

    ``repo_ids`` holds every :data:`REPO_ID_LABEL` value the labels override
    gives a service; one render states one. ``project_root`` is the
    :data:`PROJECT_ROOT_LABEL` value when every service states the same one,
    else ``None``. Both are as written: a reader compares them with the
    checkout it runs in, it does not trust them.
    """

    repo_ids: frozenset[str]
    project_root: str | None


def rendered_checkout(repo_root):
    """What the build at *repo_root* states about which checkout it is for.

    Read from the labels override, the one file a render writes the checkout
    identity into. A build whose override is absent, or names no service
    carrying :data:`REPO_ID_LABEL`, states nothing.

    :param repo_root: The deployment repo root.
    :return: The stated checkout, or ``None`` when the build states none.
    :raises ComposeMergeError: The override itself does not parse.
    """
    override_file = labels_override_path(repo_root)
    if not override_file.is_file():
        return None
    entries = _load_compose_document(override_file).get("services")
    if not isinstance(entries, dict):
        return None
    repo_ids: set[str] = set()
    roots: set[str] = set()
    for entry in entries.values():
        labels = entry.get("labels") if isinstance(entry, dict) else None
        if not isinstance(labels, dict) or labels.get(REPO_ID_LABEL) is None:
            continue
        repo_ids.add(str(labels[REPO_ID_LABEL]))
        root = labels.get(PROJECT_ROOT_LABEL)
        roots.add("" if root is None else str(root))
    if not repo_ids:
        return None
    project_root = next(iter(roots)) if len(roots) == 1 else None
    return RenderedCheckout(frozenset(repo_ids), project_root or None)


def rendered_network_names(repo_root):
    """Every name a service of the last render answers to on the compose network.

    Read from the labels override, which describes the whole render, so an
    invocation over one service gets the same list as one over all of them.

    :param repo_root: The deployment repo root.
    :return: Service keys, container names and network aliases, in render
        order. Empty when there is no override or it records none.
    :raises ComposeMergeError: The override itself does not parse.
    """
    override_file = labels_override_path(repo_root)
    if not override_file.is_file():
        return []
    recorded = _load_compose_document(override_file).get(NETWORK_NAMES_KEY)
    if not isinstance(recorded, list):
        return []
    return [str(name) for name in recorded]


def _invocation_labels_override(root, compose_files):
    """The labels override restricted to the services this invocation defines.

    Compose refuses an override entry for a service no other ``-f`` file
    defines, so an invocation is handed only the entries for its own services.
    A listed file that is missing or does not parse defines none here; compose
    reports that file itself.

    :param root: The deployment repo root, absolute.
    :param compose_files: The invocation's compose files, in ``-f`` order.
    :return: The restricted override document, or ``None`` when there is no
        override or it names none of this invocation's services.
    :raises ComposeMergeError: The override itself does not parse.
    """
    override_file = labels_override_path(root)
    if not override_file.is_file():
        return None
    entries = _load_compose_document(override_file).get("services")
    if not isinstance(entries, dict):
        return None
    defined: set[str] = set()
    for compose_file in compose_files:
        path = Path(compose_file)
        try:
            services = _load_compose_document(path if path.is_absolute() else root / path).get(
                "services"
            )
        except ComposeMergeError:
            continue
        if isinstance(services, dict):
            defined.update(str(name) for name in services)
    kept = {name: entry for name, entry in entries.items() if name in defined}
    if not kept:
        return None
    return {"services": kept}


def _labels_override_file(root, document):
    """The ``-f`` path carrying *document*: the override itself, or a subset of it.

    A subset is written to a content-addressed file in the render zone, so two
    concurrent invocations over different subsets never write the same path.
    """
    override_file = labels_override_path(root)
    full = _load_compose_document(override_file).get("services")
    if isinstance(full, dict) and list(full) == list(document["services"]):
        return override_file
    text = _LABELS_OVERRIDE_HEADER + "\n" + _dump_override(document)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    subset = override_file.parent / f"osprey-labels.{digest}.override.yml"
    atomic_replace(subset, text.encode("utf-8"), mode=_COMPOSE_FILE_MODE, sync="best_effort")
    return subset


def compose_base_cmd(
    runtime_cmd: Sequence[str],
    compose_files: Sequence[str | Path],
    repo_root: str | Path,
    env_file_args: Sequence[str] | None = None,
    provider: ComposeProvider | None = None,
) -> list[str]:
    """Pin a compose argv to one deployment repo, before any subcommand.

    The single spelling of the invocation contract (TR-3). Every compose
    command OSPREY runs — ``up``, ``down``, ``restart``, ``rm``, ``build``,
    ``pull``, ``logs``, the web stack's own invocations — is built from here,
    so no path in any rendered compose file can resolve against a different
    base depending on which verb ran it.

    TWO SHAPES, ONE PROJECT DIRECTORY
    =================================

    Both providers OSPREY supports must end up resolving every relative path in
    every rendered compose file against the repo root. They are told so in
    different ways, because they parse different flags.

    Docker Compose v2 (and the default when no probe result is threaded down)::

        <runtime> compose [--progress plain]
            --project-directory <repo-root>
            -f <repo-root>/build/<file> ...
            [-f <repo-root>/build/osprey-labels.override.yml]
            [-f <repo-root>/build/osprey-proxy.<digest>.override.yml]
            [--env-file <repo-root>/.env.shared --env-file <repo-root>/.env]

    ``--project-directory`` is what makes the rest true. Without it compose
    derives the project directory from the FIRST ``-f`` file's location, so a
    services invocation resolved relative paths against ``build/services/``
    while the web stack's resolved them against wherever its file happened to
    be written — two bases for one deployment, and the reason the two stacks
    could never share an invocation. With the repo root pinned, one base holds
    for both, and every relative path in every template is spelled against it.

    podman-compose::

        <runtime> compose [--progress plain]
            -f <repo-root>/.osprey-compose.yml    (rendered files + the overrides)
            [--env-file <repo-root>/build/.env.merged]

    No podman-compose version parses ``--project-directory``, so the pin has to
    be made a property of the ``-f`` list instead: the rendered files are merged
    into ONE document at the repo root
    (:func:`~osprey.deployment.compose_merge.write_merged_compose`), which puts
    the only ``-f`` file's own directory at the root. That is where every
    version chdir's — the ones that follow ``COMPOSE_PROJECT_DIR`` and the ones
    that override it with the first compose file's dirname — so the same
    relative paths resolve to the same files on all of them. The environment
    half of the same pin is :func:`compose_provider_env`; a caller that builds
    this argv without it is handing the newer versions a project directory of
    wherever the operator happened to be standing.

    The ``--env-file`` fragment differs for the same kind of reason: repeated
    flags mean "merge these" to docker and "keep the last one" to
    podman-compose, so the podman shape is handed a single pre-merged file. Both
    fragments come from
    :func:`osprey.deployment.container_lifecycle._env_file_args`, which is also
    where the merged file is (re)generated.

    THE LABELS OVERRIDE
    ===================

    The render writes :data:`LABELS_OVERRIDE_FILENAME` with OSPREY's labels for
    every service it rendered, and the ``platform:`` of every service compose
    builds when ``images.platform`` states one, and every invocation carries it: as the last
    ``-f`` in the docker shape, as an overlay merged after every file in the
    podman shape. It comes last so its values win over whatever a template
    spells. Its entries are restricted to the services this invocation's own
    files define, because compose refuses an override entry for a service no
    other file defines; an invocation that defines a subset gets a
    content-addressed subset file, and one that defines none of them (the web
    stack's own) gets none. A render zone without an override leaves the argv
    exactly as the rest of this docstring describes.

    THE PROXY OVERRIDE
    ==================

    When the env chain (or this process's environment) gives ``HTTP_PROXY``,
    ``HTTPS_PROXY`` or ``NO_PROXY`` a value, every invocation carries the site
    proxy for every service its files define
    (:mod:`osprey.deployment.proxy_env`): one more ``-f`` after the labels
    override in the docker shape, part of the same overlay in the podman shape.
    Each setting with a value is set under both spellings as a reference to the
    uppercase name, so a service reaches the proxy whether or not it reads the
    chain, and a container runtime that copies the host's proxy variables in
    cannot outrank the deployment's. ``NO_PROXY`` is the deployment's own list
    plus ``localhost``, ``127.0.0.1`` and every name a service of the whole
    render answers to (:func:`rendered_network_names`), so the list is the same
    whatever subset an invocation names. A deployment that declares no proxy
    gets none.

    THE BUILD CACHE OVERRIDE
    ========================

    When ``OSPREY_BUILD_CACHE_FROM`` or ``OSPREY_BUILD_CACHE_TO`` is set and the
    runtime is Docker, one more ``-f`` follows the overrides above: the
    ``cache_from`` / ``cache_to`` of every service this invocation's files
    build (:mod:`osprey.deployment.build_cache`). Every invocation carries it,
    because ``up`` builds too when it finds an image missing. The podman shape
    gets none: podman-compose reads neither key.

    Neither shape uses compose ``profiles:``/``--profile``: podman-compose's
    support for them differs by version, and a service silently left out of a
    deploy is exactly the failure this seam exists to prevent.

    The runtime argv is taken as an argument rather than resolved here, for the
    same reason :func:`osprey.deployment.runtime_helper.with_plain_progress`
    takes one: each call site reaches its runtime through the
    ``get_runtime_command`` name bound in its own module, which is the seam the
    deploy tests patch. The probe result is passed in for the same reason.

    :param runtime_cmd: Resolved compose argv base, e.g. ``["docker", "compose"]``
        (optionally already carrying ``--progress plain``). Never mutated.
    :param compose_files: Compose files for this invocation, in ``-f`` order.
        For the podman-compose shape these are the inputs to the merge, in the
        same order — the merged document is rewritten on every invocation, so it
        always describes the files this invocation was given.
    :param repo_root: The deployment repo root — the compose project directory.
    :param env_file_args: An already-resolved ``--env-file`` fragment, for
        callers that thread one down. ``None`` resolves it here, provider-shaped.
    :param provider: The detected compose provider
        (:class:`~osprey.deployment.runtime_helper.ComposeProvider`), when the
        caller has probed for one. ``None`` selects the docker shape.
    :return: A new argv list, ready for its subcommand.
    :raises ComposeMergeError: The podman-compose shape's merge input is
        missing, unparseable, or not a compose document.
    """
    root = Path(repo_root).expanduser().absolute()
    cmd = list(runtime_cmd)
    labels = _invocation_labels_override(root, compose_files)
    proxy = compose_proxy_override(root, compose_files, network_names=rendered_network_names(root))
    if provider is ComposeProvider.PODMAN_COMPOSE:
        from osprey.deployment.compose_merge import merge_compose_documents, write_merged_compose

        overlays = [document for document in (labels, proxy) if document is not None]
        overlay = merge_compose_documents(overlays) if overlays else None
        cmd.extend(("-f", str(write_merged_compose(root, compose_files, overlay=overlay))))
    else:
        cmd.extend(("--project-directory", str(root)))
        for compose_file in compose_files:
            path = Path(compose_file)
            cmd.extend(("-f", str(path if path.is_absolute() else root / path)))
        if labels is not None:
            cmd.extend(("-f", str(_labels_override_file(root, labels))))
        if proxy is not None:
            from osprey_connectors.workspace import BUILD_DIR_NAME

            cmd.extend(("-f", str(write_proxy_override(root / BUILD_DIR_NAME, proxy))))
        cache = compose_cache_override_file(cmd[0], root, compose_files)
        if cache is not None:
            cmd.extend(("-f", str(cache)))
    if env_file_args is None:
        # Deferred: the provider-shaped resolver lives with the merged file it
        # (re)writes, in the module that owns the lifecycle verbs, and that
        # module imports this one.
        from osprey.deployment.container_lifecycle import _env_file_args

        env_file_args = _env_file_args(root, provider)
    cmd.extend(env_file_args)
    return cmd


def compose_provider_env(provider, repo_root):
    """The environment half of the provider-shaped invocation, if it needs one.

    :func:`compose_base_cmd` pins the project directory in argv for the docker
    shape and cannot for the podman-compose one, which parses no
    ``--project-directory``. podman-compose 1.4.1+ read ``COMPOSE_PROJECT_DIR``
    instead, and older versions chdir to the merged document's own directory —
    the repo root either way, but only if the variable is actually set. Left
    unset, 1.4.1+ take the working directory as the project directory, and every
    relative path in the merged document resolves against wherever the operator
    typed the verb.

    Kept beside the argv builder, and taking the same two inputs, because the
    two halves are one contract: a call site that threads the probe result into
    one and not the other emits an invocation that is internally inconsistent.

    :param provider: The detected compose provider, or ``None`` for the default
        (docker) shape.
    :param repo_root: The deployment repo root — the compose project directory.
    :return: Variables to layer onto the compose subprocess environment. Empty
        for every shape that carries the pin in argv.
    """
    if provider is not ComposeProvider.PODMAN_COMPOSE:
        return {}
    return {"COMPOSE_PROJECT_DIR": str(Path(repo_root).expanduser().absolute())}


def find_service_config(config, service_name):
    """Locate service configuration and template path for deployment.

    Services are declared in the project config's top-level ``services:`` block,
    keyed by service name — the same short name that appears in
    ``deployed_services``. This function looks the name up in that block and
    returns both the service configuration object and the path to its Docker
    Compose template, so the caller can access service settings and initiate
    template rendering.

    :param config: Configuration containing service definitions
    :type config: dict
    :param service_name: Service identifier as it appears under ``services:``
        (and in ``deployed_services``)
    :type service_name: str
    :return: Tuple containing service configuration and template path, or
        ``(None, None)`` if the name is not declared under ``services:``
    :rtype: tuple[dict, str] or tuple[None, None]

    Examples:
        Service discovery::

            >>> config = {'services': {'postgresql': {'path': 'services/postgresql'}}}
            >>> service_config, template_path = find_service_config(config, 'postgresql')
            >>> print(template_path)  # 'services/postgresql/docker-compose.yml.j2'

    .. seealso::
       :func:`setup_build_dir` : Processes discovered services for deployment
    """
    services = config.get("services", {})
    service_config = services.get(service_name)
    if service_config:
        return service_config, os.path.join(service_config["path"], TEMPLATE_FILENAME)

    return None, None


def _normalize_compose_name(name):
    """Normalize a string into a valid docker-compose project name.

    Mirrors docker-compose's own normalization so the value OSPREY pins as
    ``COMPOSE_PROJECT_NAME`` matches what compose would derive on its own:
    lowercase, keep only ``[a-z0-9_-]`` (dropping everything else, including
    whitespace), then strip leading AND trailing ``_``/``-`` so the result
    begins and ends with a letter or number. Trailing separators must go too:
    the project name is used as an image-tag prefix (``<project>-dispatch:local``),
    and a trailing separator would produce invalid docker references like
    ``proj_-dispatch:local``. An input that is already a valid lowercase name
    passes through byte-unchanged.

    :param name: Raw candidate project name
    :type name: str
    :return: Compose-valid project name (may be empty if no valid characters
        remain)
    :rtype: str
    """
    kept = re.findall(r"[a-z0-9_-]", str(name).lower())
    return "".join(kept).strip("_-")


def resolve_project_name(config):
    """Derive the project name used for labels and the ``<project>:local`` image tag.

    The name is resolved with a fixed priority order so that every consumer
    (container labels here, plus the ``<project>:local`` image tag that
    ``osprey up`` builds for the dispatch worker) agrees on one value:

    1. Root-level ``project_name`` attribute (preferred, explicit)
    2. Last component of the ``project_root`` path (smart fallback)
    3. ``"unnamed-project"`` (final fallback)

    The resolved name is normalized to a valid docker-compose project name via
    :func:`_normalize_compose_name` so it matches the value compose itself would
    use for volume/network namespacing. If normalization empties the candidate
    (no valid characters), the ``"unnamed-project"`` fallback is used.

    :param config: Configuration dictionary
    :type config: dict
    :return: Resolved project name
    :rtype: str
    """
    project_name = config.get("project_name")

    if not project_name:
        # Fallback: Extract from project_root path
        project_root = config.get("project_root", "")
        if project_root:
            project_name = os.path.basename(str(project_root).rstrip("/"))

    project_name = _normalize_compose_name(project_name) if project_name else ""

    if not project_name:
        # Final fallback: Default
        project_name = "unnamed-project"

    return project_name


def resolve_user_volume_names(config, user):
    """Derive the real runtime names of a web terminal user's named volumes.

    The web terminal compose template declares each user's volumes bare
    (``<user>-claude-config``, ``<user>-agent-data``). Compose namespaces bare
    volume names with ``COMPOSE_PROJECT_NAME`` (defaulting to
    ``basename(cwd)`` when unset), which is independent of the project name
    :func:`resolve_project_name` derives for container labels. Left alone,
    those two can diverge — the labels say one project, the actual volumes
    live under another. :func:`runtime_helper.runtime_env` pins
    ``COMPOSE_PROJECT_NAME`` to :func:`resolve_project_name`'s result for
    every runtime invocation, so this function returns the same
    ``<project>_<name>`` form to give volume-targeting code (inspect/rm/
    archive) the real runtime volume names deterministically, without
    shelling out to discover them.

    :param config: Configuration dictionary (``None`` is treated as an empty
        config, resolving to the ``"unnamed-project"`` namespace — symmetric with
        :func:`runtime_helper.runtime_env`)
    :type config: dict
    :param user: Web terminal username the volumes belong to
    :type user: str
    :return: Tuple of ``(claude_config_volume, agent_data_volume)`` runtime names
    :rtype: tuple[str, str]
    """
    project = resolve_project_name(config or {})
    return f"{project}_{user}{CLAUDE_CONFIG_VOLUME_SUFFIX}", f"{project}_{user}-agent-data"


def resolve_user_projects_volume_name(config, user):
    """The real runtime name of a web terminal user's transcripts volume.

    ``<project>_<user>-claude-projects``, namespaced exactly as
    :func:`resolve_user_volume_names` namespaces the user's other two volumes.
    It mounts inside the claude-config volume, so it is kept and removed
    together with that one.

    :param config: Configuration dictionary (``None`` is treated as empty)
    :type config: dict
    :param user: Web terminal username the volume belongs to
    :type user: str
    :return: The runtime volume name
    :rtype: str
    """
    project = resolve_project_name(config or {})
    return f"{project}_{user}{CLAUDE_PROJECTS_VOLUME_SUFFIX}"


def claude_projects_volumes(config):
    """Every transcripts volume this config renders, with the volume it moved out of.

    One entry per web-terminal user (when the web terminals are enabled) and per
    dispatch workspace (when the dispatch worker is deployed): one for the shared
    workspace, one per worker in isolated mode. Each entry carries bare compose
    names, which the runtime namespaces with the project:

    * ``kind`` -- ``"terminal"`` or ``"dispatch"``
    * ``name`` -- the user, or the dispatch source name the archive uses
      (``shared`` or ``dispatch-worker-<i>``)
    * ``volume`` -- the transcripts volume
    * ``parent`` -- the volume the transcripts sit inside: the user's
      claude-config volume, or the worker's workspace
    * ``parent_dir`` -- where they sat in the parent before they had a volume
      of their own (``projects``, or ``claude-config/projects``)
    * ``containers`` -- the containers that mount the pair, by their
      ``container_name``

    :param config: Configuration dictionary
    :type config: dict
    :return: The entries, terminals first
    :rtype: list[dict]
    """
    from osprey.agent_runner.artifact_resolve import DISPATCH_CLAUDE_CONFIG_DIRNAME
    from osprey.deployment.web_terminals.naming import web_container_name

    config = config or {}
    project = resolve_project_name(config)
    sources = _transcript_volume_sources(config)
    entries = []
    for terminal in sources["terminals"]:
        user = terminal["user"]
        entries.append(
            {
                "kind": "terminal",
                "name": user,
                "volume": terminal["volume"],
                "parent": f"{user}{CLAUDE_CONFIG_VOLUME_SUFFIX}",
                "parent_dir": "projects",
                "containers": [web_container_name(project, user)],
            }
        )
    entries.extend(
        {
            "kind": "dispatch",
            "name": worker["name"],
            "volume": worker["projects_volume"],
            "parent": worker["volume"],
            "parent_dir": f"{DISPATCH_CLAUDE_CONFIG_DIRNAME}/projects",
            "containers": [f"{project}-{service}" for service in worker["services"]],
        }
        for worker in sources["workers"]
    )
    return entries


def _dispatch_workspaces(config):
    """The dispatch worker's workspace volumes, as the dispatch template renders them.

    Empty unless the worker is deployed with a count of at least one: the
    template renders no worker below one, and a volume no worker declares would
    be created empty. Shared mode has one workspace every worker mounts;
    isolated mode one per worker.

    :param config: Configuration dictionary
    :type config: dict
    :return: ``name``, ``volume``, ``projects_volume``, ``service`` (the first
        worker mounting it) and ``services`` (every worker mounting it), per workspace
    :rtype: list[dict]
    """
    deployed = {str(name) for name in config.get("deployed_services") or []}
    if "dispatch_worker" not in deployed:
        return []
    worker = (config.get("services") or {}).get("dispatch_worker")
    worker = worker if isinstance(worker, dict) else {}
    try:
        count = int(worker.get("worker_count", 1))
    except (TypeError, ValueError):
        count = 1
    if count < 1:
        return []
    services = [f"{DISPATCH_WORKER_SERVICE_PREFIX}-{i}" for i in range(1, count + 1)]
    if worker.get("workspace_mode", "isolated") == "shared":
        return [
            {
                "name": "shared",
                "volume": "dispatch_workspace",
                "projects_volume": dispatch_claude_projects_volume(),
                "service": services[0],
                "services": services,
            }
        ]
    return [
        {
            "name": service,
            "volume": f"dispatch_workspace_{i}",
            "projects_volume": dispatch_claude_projects_volume(i),
            "service": service,
            "services": [service],
        }
        for i, service in enumerate(services, start=1)
    ]


def repo_relative_mount_source(
    raw: str | os.PathLike[str], repo_root: str | os.PathLike[str] | None = None
) -> str:
    """Spell a configured host path as a compose bind source.

    The one spelling rule every renderer uses, shared so the base compose files
    and the web-terminal overlay cannot disagree about how the same configured
    directory is written. Every relative path in a rendered compose file
    resolves against the pinned compose project directory, which is the
    deployment repo root (see :func:`compose_base_cmd`), so a repo-relative path
    is emitted with an explicit ``./`` — a bind source that is neither absolute
    nor dot-prefixed is not reliably read as a path by every runtime.

    :param raw: Path as configured, absolute or repo-relative
    :type raw: str
    :param repo_root: The deployment repo root, when the caller has one. An
        absolute path inside it is then spelled relative to it, so the rendered
        file survives the repo being moved. ``None`` — for a renderer with no
        repo root to resolve against, such as
        :func:`osprey.deployment.web_terminals.render.render_web_terminals`,
        which reads no filesystem — leaves absolute paths absolute. Both spell
        the same directory; only relocatability differs.
    :type repo_root: str | None
    :return: A compose-safe bind source
    :rtype: str
    """
    path = Path(raw).expanduser()
    if not path.is_absolute():
        return f"./{PurePosixPath(path)}"
    if repo_root is None:
        return path.as_posix()
    try:
        relative = path.relative_to(repo_root)
    except ValueError:
        return path.as_posix()
    return f"./{PurePosixPath(relative)}"


def resolve_limits_mount(config, config_dir, deployed_config_dir):
    """Spell the channel-limits database as a finished compose bind mount.

    One configured value — ``control_system.limits_checking.database_path`` —
    names one file, and three parties have to agree about which file that is:
    the build that names it, the compose bind source that resolves on the
    host, and the connector that opens it in the container after reading the
    same key out of the mounted config. Deriving all of it here, once per
    render, is the point: the template consumes finished strings and makes no
    path decision of its own, so no second spelling of the same path exists to
    drift from this one.

    The two halves are anchored differently, which is why both directories are
    parameters rather than one:

    * ``source`` resolves against the pinned compose project directory — the
      deployment repo root (see :func:`compose_base_cmd`) — so a repo-relative
      path is prefixed with wherever the deployed config will be READ from:
      ``build`` for a rendered build, nothing at all for a config that already
      sits at the repo root.
    * ``target`` resolves against the container's project root, which is where
      the mounted config sits, so it takes the configured path unprefixed. The
      connector resolves the same relative path against the same directory and
      lands on the mount.

    An absolute path is a hand-edited render's: it names a file outside the
    repo, is mounted at the identical path inside the container, and is never
    rewritten (hence ``repo_root=None``) — rewriting it repo-relative would
    silently re-point the mount at a file that is not there.

    Refusals are gated on
    :func:`~osprey_connectors.types.tier_limits_database_targets`: a target
    needs this file only when the render's login tier arms writes
    (``control_system.writes`` is ``asked`` or ``allowed``) and that target's
    limits posture :func:`~osprey_connectors.types.limits_database_required` —
    limits checking on, and either a mode other than ``optional`` or a path
    configured — so that pairing is what makes the file's absence a fault rather than a
    posture. The tier is the same value every Bluesky lane's mount is rendered
    on (:func:`drives_target_write_posture`), so the refusal and the mount
    cannot disagree: a gate read any other way would let a config refuse
    nothing and then render a lane binding a file that is not on the host,
    which the container runtime creates as an empty directory.

    A limits database is therefore optional, exactly as it is at runtime. A
    ``never`` render never opens it; neither does an armed one with
    limits checking off for every reachable target, where the connector
    builds no validator and consults no database; nor does one whose targets
    check limits in ``optional`` mode with no path configured, where the
    connector checks every channel as unlisted against an empty database. All
    three leave an unset or
    not-yet-staged path a posture rather than a fault, and the render carries
    no mount — a bind source that does not exist would otherwise materialise as
    a stray empty directory. A configured path is different: once named, a
    file that is not on this host is refused for any armed target that checks
    limits, whatever its mode. Requiring the database for an armed target is
    the combination that needs the file, the same rule
    ``bluesky_bridge.validation._assert_limits_readable_if_writable`` starts
    on, and catching it here turns an unhealthy container an hour into a deploy
    into a refusal while the operator still has the config in front of them.

    :param config: The loaded project config
    :type config: dict
    :param config_dir: Absolute directory the loaded config sits in. A relative
        ``database_path`` is authored against the config, so this is also where
        the file's existence is probed. For a build that is the staging tree,
        which is precisely the tree that BECOMES the deploy-time build zone.
    :type config_dir: str
    :param deployed_config_dir: Repo-root-relative prefix the deployed config
        will be read under; ``""`` for the repo root itself
    :type deployed_config_dir: str
    :return: ``{"source": ..., "target": ...}``, or ``None`` when the key names
        no path at all and no target the tier arms requires the database, or
        names one that is not on this host and no target the tier arms checks
        limits — there is nothing to mount either way, and a bind source that
        is not there is worse than no bind at all
    :rtype: dict[str, str] or None
    :raises DeploymentPreconditionError: The tier arms writes and some
        reachable target requires a limits database, and the key is unset or
        not a string (a mode other than ``optional``), or names a file that is
        not on this host
    """
    from osprey_connectors.control_system import LimitsValidator, mapping_config_lookup
    from osprey_connectors.types import WRITES_KEY, tier_limits_database_targets, tier_writes

    control_system = config.get("control_system") or {}
    limits_checking = control_system.get("limits_checking") or {}
    raw = limits_checking.get("database_path")
    # The connector's one reading of the key decides whether it names a file
    # and which file that is, so the mount and the validator that opens it
    # cannot disagree about one config. Only the directory of the anchor is
    # read; the file name is nominal.
    resolved = LimitsValidator.configured_database_path(
        config_lookup=mapping_config_lookup(config),
        config_path=str(Path(config_dir) / "config.yml"),
    )
    limits_required = bool(
        tier_limits_database_targets(control_system, path_configured=resolved is not None)
    )

    if resolved is None:
        if limits_required:
            raise DeploymentPreconditionError(
                reason=(
                    f"The login tier arms writes ({WRITES_KEY}: {tier_writes(control_system)}) AND "
                    f"at least one control target has limits_checking.enabled "
                    f"on in a mode other than optional, so the "
                    f"channel-limits database is mounted into the services that "
                    f"write — but {LIMITS_DATABASE_CONFIG_KEY} names no path "
                    f"(found: {raw!r}). There is nothing to mount, so those "
                    f"services would come up checking writes against a database "
                    f"they cannot read."
                ),
                remedy=(
                    "Rebuild with `osprey build`; it names data/channel_limits.json as "
                    f"{LIMITS_DATABASE_CONFIG_KEY}, which it renders from "
                    f"{_LIMITS_SOURCE_DISPLAY}, whenever the profile states a limits "
                    "block.\n"
                    "Or turn limits checking off for that target — "
                    "limits_checking.enabled: false, deployment-wide or in that "
                    "target's control_system.connector.<type> block — which "
                    "needs no limits database; limits_checking.mode: optional "
                    "with no path checks every channel as unlisted and needs "
                    "none either. A login tier that writes nowhere "
                    f"({WRITES_KEY}: never) needs none either."
                ),
            )
        # Unconfigured, and nothing here opens a limits database: nothing to
        # spell, and nothing that would consume the strings if they were
        # spelled.
        return None

    assert isinstance(raw, str)  # a key that names no string resolves to None above
    configured = Path(raw.strip()).expanduser()
    on_host = Path(resolved)
    if configured.is_absolute():
        source = repo_relative_mount_source(str(configured), repo_root=None)
        target = source
    else:
        relative = PurePosixPath(configured)
        # The prefix is joined for the SOURCE only. ``deployed_config_dir`` is
        # empty for a config at the repo root, and joining an empty prefix would
        # insert a ``.`` segment, so the two cases are spelled apart rather than
        # normalised afterwards.
        deployed = (
            PurePosixPath(deployed_config_dir) / relative if deployed_config_dir else relative
        )
        source = repo_relative_mount_source(str(deployed), repo_root=None)
        target = str(PurePosixPath(_CONTAINER_PROJECT_ROOT) / relative)

    if not on_host.is_file():
        if limits_required:
            raise DeploymentPreconditionError(
                reason=(
                    f"The login tier arms writes ({WRITES_KEY}: {tier_writes(control_system)}) AND "
                    f"at least one control target has limits_checking.enabled "
                    f"on, so the "
                    f"channel-limits database is mounted into the services that "
                    f"write — but {LIMITS_DATABASE_CONFIG_KEY} is {raw!r} and "
                    f"there is no file at {on_host}. A bind source that does not "
                    f"exist is created by the container runtime as an empty "
                    f"directory, so the deployment would come up checking writes "
                    f"against a limits database it cannot read."
                ),
                remedy=(
                    "Rebuild with `osprey build`; it writes data/channel_limits.json "
                    f"from {_LIMITS_SOURCE_DISPLAY} and names it as "
                    f"{LIMITS_DATABASE_CONFIG_KEY}, so a file absent here usually "
                    "means the build has not been re-run. To deploy without one, set limits_checking.enabled: false for "
                    "that target — a target that checks no limits opens no "
                    "database."
                ),
            )
        # Configured, absent, and nothing here will open it. No mount is
        # recorded rather than the strings for a file that is not there: the
        # container runtime creates a missing bind source as an empty
        # directory, and the template renders the volume only when this key
        # reaches it.
        return None

    return {"source": source, "target": target}


def _resolve_qmd_corpora(config, repo_root):
    """List the corpora the deployment searches, one qmd sidecar per entry.

    This is the single derivation behind every corpus sidecar the qmd compose
    fragment renders: its service name, its port in the qmd family, its index
    volume or prebuilt index mount, and its read-only corpus mount and the
    collection the entrypoint declares over it. Doing it once here is the point
    — a corpus mounted under one name and declared under another indexes
    nothing, and a sidecar published on a port no client resolves is never
    asked, and both fail as "the search returns nothing" rather than as an
    error.

    Two corpora are derived from the config that produces them, at fixed
    offsets in the port family:

    * the facility-knowledge bundle (``okf``), when
      ``facility_knowledge.bundle_path`` names one;
    * ARIEL's markdown mirror (``ariel``), when
      ``ariel.enhancement_modules.qmd_export`` is enabled AND names a
      ``mirror_path`` (an enabled export with no path is a config error the
      exporter itself refuses at runtime; there is nothing to mount here); it
      embeds only when ARIEL's hybrid search queries vectors.

    The corpora ``services.qmd.corpora`` declares follow, in list order.

    :param config: Configuration dictionary
    :type config: dict
    :param repo_root: The deployment repo root, for relative bind sources
    :type repo_root: str
    :return: Corpus descriptors with ``collection``, ``service``, ``port``,
        ``index`` (``managed`` or ``prebuilt``), ``source`` and ``target`` (the
        corpus mount, ``None`` for a prebuilt corpus without one), ``index_dir``
        (the prebuilt index's bind source, else ``None``), ``volume`` (the
        managed index's named volume, else ``None``) and ``embed`` (``False``
        for a keyword-only index: a declared corpus's own ``embed``, and for
        ``ariel`` whether ARIEL's hybrid search queries qmd's vectors)
    :rtype: list[dict]
    :raises ValueError: If ARIEL's hybrid search is enabled with malformed settings
    """
    from osprey.deployment.qmd_service import (
        INDEX_MANAGED,
        QMDServiceConfig,
        corpus_service_name,
        resolve_bind_address,
        resolve_qmd_service_config,
    )

    resolved = resolve_qmd_service_config(config) or QMDServiceConfig(
        bind_address=resolve_bind_address(config)
    )

    def corpus(collection, raw_source, index=INDEX_MANAGED, raw_index_dir=None, embed=True):
        managed = index == INDEX_MANAGED
        return {
            "collection": collection,
            "service": corpus_service_name(collection),
            "port": resolved.for_corpus(collection).port,
            "index": index,
            "source": (repo_relative_mount_source(raw_source, repo_root) if raw_source else None),
            "target": f"{QMD_CORPUS_ROOT}/{collection}" if raw_source else None,
            "index_dir": (
                None if managed else repo_relative_mount_source(raw_index_dir, repo_root)
            ),
            "volume": f"qmd_index_{collection}" if managed else None,
            "embed": embed,
        }

    corpora = []

    knowledge = config.get("facility_knowledge")
    bundle_path = knowledge.get("bundle_path") if isinstance(knowledge, dict) else None
    if isinstance(bundle_path, str) and bundle_path.strip():
        corpora.append(corpus(QMD_OKF_COLLECTION, bundle_path.strip()))

    mirror_path = configured_ariel_mirror_path(config)
    if mirror_path is not None:
        from osprey.services.ariel_search.config import SearchModuleConfig
        from osprey.services.ariel_search.search.qmd import qmd_lanes

        hybrid = ((config.get("ariel") or {}).get("search_modules") or {}).get("hybrid")
        lanes = qmd_lanes(
            SearchModuleConfig.from_dict(hybrid) if isinstance(hybrid, dict) else None
        )
        # The ariel index holds vectors exactly when ARIEL's hybrid search queries them.
        corpora.append(corpus(QMD_ARIEL_COLLECTION, mirror_path, embed="vec" in lanes))

    corpora.extend(
        corpus(declared.name, declared.source, declared.index, declared.index_dir, declared.embed)
        for declared in resolved.corpora
    )

    return corpora


def configured_ariel_mirror_path(config):
    """The ``mirror_path`` an enabled ARIEL qmd export writes to, or ``None``.

    One reader for the key, shared by the sidecar's corpus list, the host
    directory the deploy provisions and the per-user mount the web-terminal
    overlay emits — so the directory the exporter fills, the one the sidecar
    indexes and the one a render container writes into are provably the same
    configured string.

    ``mirror_path`` may be written directly on the module block or inside its
    ``settings:`` mapping — ARIEL's own loader merges the two with ``settings``
    winning, and every consumer must follow whichever the exporter will
    actually write to. A disabled export names nothing: there is then no
    writer, so nothing to mount or index. An enabled export with no path is a
    config error the exporter itself refuses at runtime; ``None`` here too.

    :param config: Configuration dictionary
    :type config: dict
    :return: The configured path as written (relative or absolute), stripped,
        or ``None``
    :rtype: str | None
    """
    mirror_path = _qmd_export_setting(config, "mirror_path")
    if isinstance(mirror_path, str) and mirror_path.strip():
        return mirror_path.strip()
    return None


def _qmd_export_setting(config, key):
    """One key of an enabled ARIEL qmd export, or ``None``.

    The key may be written on the module block or inside its ``settings:``
    mapping; ARIEL's loader merges the two with ``settings`` winning, so a key
    present there wins. A disabled or absent export names nothing.
    """
    ariel = (config or {}).get("ariel")
    modules = ariel.get("enhancement_modules") if isinstance(ariel, dict) else None
    export = modules.get("qmd_export") if isinstance(modules, dict) else None
    if not isinstance(export, dict) or not export.get("enabled"):
        return None
    settings = export.get("settings")
    if isinstance(settings, dict) and key in settings:
        return settings[key]
    return export.get(key)


def resolve_ariel_mirror_dir(
    config: Mapping[str, Any], repo_root: str | Path | None = None
) -> Path | None:
    """The ARIEL qmd mirror on the host, or ``None`` when no export writes one.

    The mirror counterpart of :func:`resolve_facility_bundle_dir`, anchored the
    same way and for the same reason: a relative value resolves against the
    deployment repo root, which is what every bind source in a rendered
    compose file resolves against — and, since the exporter's own resolver
    anchors on the project root too
    (:func:`osprey.services.ariel_search.enhancement.qmd_export.exporter.resolve_mirror_path`),
    the directory provisioned here is the directory the exporter fills.

    :param config: Configuration dictionary
    :type config: dict
    :param repo_root: Deployment repo root; ``None`` resolves it from *config*
    :type repo_root: str | pathlib.Path | None
    :return: Absolute path to the mirror root, or ``None``
    :rtype: pathlib.Path | None
    """
    raw = configured_ariel_mirror_path(config)
    if raw is None:
        return None
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    root = Path(repo_root) if repo_root is not None else Path(resolve_repo_root(config))
    return root / path


def _host_dial_address(config):
    """The address a host-namespace container dials a store this deployment publishes at.

    Every bundled store publishes on ``deployment.bind_address``, so a client on
    the host network reaches it there by the one rule
    :func:`~osprey.deployment.qmd_service.dial_address` states: a wildcard bind
    is dialled on its family's loopback, a pinned interface on that interface.
    Bracketed when it is an IPv6 literal, since templates set it as the host
    half of a URL or DSN.

    :param config: Configuration dictionary
    :type config: dict
    :return: The dialable host
    :rtype: str
    """
    from osprey.deployment.qmd_service import dial_address, resolve_bind_address

    return dial_address(resolve_bind_address(config))


def _resolve_qmd_render_context(config, repo_root):
    """Build the ``osprey_qmd`` render context for the sidecar's templates.

    The port, the publish interface and the sweep interval are resolved through
    :mod:`osprey.deployment.qmd_service` rather than re-spelled as
    ``| default(...)`` filters in the template, because the compose fragment,
    the sidecar entrypoint and the Python client all have to agree on those
    three numbers and that module is where they are defined.

    A deployment with no ``services.qmd`` block still gets a context built from
    the schema defaults. The sidecar's templates are only rendered when qmd is a
    deployed service, so the fallback is never what a real deploy uses; it
    exists so that a render cannot fail with an attribute error on a name the
    template legitimately expects to be there.

    ``network_env`` is what a container on the compose bridge needs to reach
    each sidecar: the variable :func:`~osprey.deployment.qmd_service.corpus_url_env`
    names, set to the sidecar's service name and the port it listens on inside
    the network. The consumer templates emit it as given, so no template spells
    a sidecar's name or port.

    :param config: Configuration dictionary
    :type config: dict
    :param repo_root: The deployment repo root, for relative bind sources
    :type repo_root: str
    :return: ``port``, ``bind_address``, ``interval_seconds``,
        ``first_index_grace_seconds``, ``corpora`` and ``network_env``
    :rtype: dict
    """
    from osprey.deployment.qmd_service import (
        QMDServiceConfig,
        corpus_url_env,
        resolve_bind_address,
        resolve_qmd_service_config,
    )

    resolved = resolve_qmd_service_config(config) or QMDServiceConfig(
        bind_address=resolve_bind_address(config)
    )
    corpora = _resolve_qmd_corpora(config, repo_root)
    return {
        "port": resolved.port,
        "bind_address": resolved.bind_address,
        "interval_seconds": resolved.interval_seconds,
        "first_index_grace_seconds": resolved.first_index_grace_seconds,
        "corpora": corpora,
        # The sidecar listens on its published port inside the container too
        # (the qmd fragment publishes `port:port`), so one number serves both.
        "network_env": {
            corpus_url_env(c["collection"]): f"http://{c['service']}:{c['port']}" for c in corpora
        },
    }


#: Seconds between two passes of the bundled archive service when
#: ``services.archive.interval_seconds`` is unset — the ``osprey archive``
#: default, and the base of the ``archive_last_pass`` health threshold.
ARCHIVE_DEFAULT_INTERVAL_SECONDS = 86400


def _transcript_volume_sources(config):
    """The transcripts volumes the deployment renders, for the services that read them.

    Derived from the inputs their owner templates render from, whether or not
    any reader is deployed: the web-terminal roster (one ``<user>-claude-projects``
    volume per user) and the dispatch worker's workspaces (one projects volume
    per workspace). A volume is named only when its owner renders it, because
    naming one no service declares would create an empty volume.

    The one place the transcripts volumes are named: :func:`claude_projects_volumes`
    and every reader's render context derive from it.

    :param config: Configuration dictionary
    :type config: dict
    :return: ``terminals`` (``user``, ``volume``) and ``workers`` (the
        :func:`_dispatch_workspaces` entries: ``name``, ``volume``,
        ``projects_volume``, ``service``, ``services``)
    :rtype: dict
    """
    from osprey.deployment.web_terminals.roster import roster_user_names

    config = config or {}
    terminals = [
        {"user": user, "volume": f"{user}{CLAUDE_PROJECTS_VOLUME_SUFFIX}"}
        for user in roster_user_names((config.get("modules") or {}).get("web_terminals"))
    ]
    return {"terminals": terminals, "workers": _dispatch_workspaces(config)}


#: PostgreSQL's stock ``max_connections``: headroom for the shared services
#: (ARIEL sync, the qmd export, CLI runs) and the floor for a deployment with
#: no agents.
POSTGRES_BASE_CONNECTIONS = 100

#: Connections one agent can hold on the ARIEL store: its search pool and its
#: read-only pool, both full.
POSTGRES_CONNECTIONS_PER_AGENT = 13


def _resolve_postgres_render_context(config):
    """Build the ``osprey_postgres`` render context for the ARIEL store template.

    Every web-terminal user and every dispatch worker runs its own ARIEL
    service with its own pools, so the store's ``max_connections`` grows with
    the roster: the stock 100 left a 48-user deployment refusing logbook
    searches. Derived from the same roster and worker inputs the web and
    dispatch templates render from.

    :param config: Configuration dictionary
    :type config: dict
    :return: ``max_connections``
    :rtype: dict
    """
    from osprey.deployment.web_terminals.roster import roster_entries

    config = config or {}
    web_terminals = (config.get("modules") or {}).get("web_terminals")
    # People and shared logins alike: every card is a container with an agent.
    cards = (
        roster_entries(web_terminals, strict=False)
        if isinstance(web_terminals, dict) and web_terminals.get("enabled")
        else []
    )
    workers = sum(len(workspace["services"]) for workspace in _dispatch_workspaces(config))
    agents = len(cards) + workers
    return {"max_connections": POSTGRES_BASE_CONNECTIONS + POSTGRES_CONNECTIONS_PER_AGENT * agents}


def _resolve_archive_render_context(config):
    """Build the ``osprey_archive`` render context for the archive service template.

    The archive reads other services' named volumes by declaring the same bare
    keys their owner templates declare, so the list of volumes it mounts is
    derived here from the same inputs the owners render from: the web-terminal
    roster (one agent-data volume per user), the dispatch worker's count and
    workspace mode, and the deployed plan-queue lanes that run their own Redis.
    A volume is named only when its owner renders it, because naming one no
    service declares would create an empty volume.

    :param config: Configuration dictionary
    :type config: dict
    :return: ``dest_source``, ``terminals`` (``user``, ``agent_data_volume``),
        ``workers`` (``name``, ``volume``, ``service``), ``lanes`` and
        ``interval_seconds``
    :rtype: dict
    """
    from osprey.bluesky_bridge_connection import LANE_ONE, SECOND_LANE_KEYS
    from osprey.utils.workspace import ARCHIVE_DIR_RELPATH

    config = config or {}
    deployed = {str(name) for name in config.get("deployed_services") or []}
    services = config.get("services") or {}

    def _block(key):
        block = services.get(key)
        return block if isinstance(block, dict) else {}

    sources = _transcript_volume_sources(config)
    terminals = []
    if "archive" in deployed:
        terminals = [
            {"user": terminal["user"], "agent_data_volume": f"{terminal['user']}-agent-data"}
            for terminal in sources["terminals"]
        ]
    workers = [
        {key: worker[key] for key in ("name", "volume", "service")} for worker in sources["workers"]
    ]

    lanes = []
    if LANE_ONE in deployed:
        for key in (LANE_ONE, *SECOND_LANE_KEYS.values()):
            if key not in deployed or _block(key).get("external"):
                continue
            lanes.append(
                {
                    "lane": key,
                    "volume": f"{key}_queueserver_redis",
                    "service": f"{key.replace('_', '-')}-redis",
                }
            )

    archive_block = _block("archive")
    return {
        "dest_source": repo_relative_mount_source(ARCHIVE_DIR_RELPATH),
        "terminals": terminals,
        "workers": workers,
        "lanes": lanes,
        "interval_seconds": int(
            archive_block.get("interval_seconds") or ARCHIVE_DEFAULT_INTERVAL_SECONDS
        ),
    }


#: The port the history page listens on inside its container.
HISTORY_CONTAINER_PORT = 8000

#: The port agent-record listens on inside its container.
AGENT_RECORD_CONTAINER_PORT = 8000

#: The data volume of the record's ClickHouse store (``backend: clickhouse``).
#: A plain ``osprey reset`` keeps it; ``--purge-audit`` removes it.
AGENT_RECORD_CLICKHOUSE_VOLUME = "agent_record_clickhouse_data"

#: The record store's hard ceiling of concurrent SELECTs. agent-record is its
#: one client: the read API, the ingest and the retention share these slots.
AGENT_RECORD_CLICKHOUSE_QUERY_SLOTS = 8

#: Days the record store's own logs (``query_log``, ``part_log``,
#: ``asynchronous_insert_log``) are kept.
AGENT_RECORD_CLICKHOUSE_SYSTEM_LOG_TTL_DAYS = 30


def agent_record_host_projects_dir(config, repo_root=None):
    """The host build's Claude Code project directory, which host sessions write.

    The host-local agent-record reads it, and a host session forwards it to the
    stack's agent-record while the stack owns the record.

    ``<claude config dir>/projects/<encoded build dir>/`` for a deployment that
    records its host sessions (``deployment.host_identity``), else ``None``.
    The build directory is the shipped build zone under the repo root, which is
    where a host session runs: ``deployed_build_dir`` when a render has
    replaced ``build_dir`` with its own output base (see
    :func:`prepare_compose_files`), else ``build_dir``.

    :param config: Configuration dictionary
    :type config: dict
    :param repo_root: The deployment repo root; resolved from *config* when
        ``None``
    :type repo_root: str | pathlib.Path | None
    :return: The directory, whether or not it exists, or ``None``
    :rtype: pathlib.Path | None
    """
    from osprey.agent_record.identities import host_identity
    from osprey.agent_runner.project_paths import claude_project_dir

    config = config or {}
    if host_identity(config) is None:
        return None
    root = Path(repo_root) if repo_root is not None else resolve_repo_root(config)
    build_dir = config.get("deployed_build_dir") or config.get("build_dir") or "./build"
    return claude_project_dir(root / str(build_dir))


def _resolve_agent_record_render_context(config):
    """Build the ``osprey_agent_record`` render context for the agent-record template.

    agent-record is rendered for every deployment, so this is computed for every
    config. It mounts each terminal and dispatch transcripts volume whole and
    read-only under its transcripts directory, as the transcript root the record
    names it by. It mounts nothing of the host's: a host session forwards its
    own transcripts through the spool
    (:func:`osprey.agent_record.host.forward_host_transcripts`).

    :param config: Configuration dictionary
    :type config: dict
    :return: ``port``, ``container_port``, ``env_files``, ``spool_source``,
        ``spool_dir``, ``record_source``, ``record_dir``, ``archive_source``,
        ``archive_dir``, ``transcripts_dir``,
        ``volume_roots`` (``volume``, ``root``), ``terminal_volumes`` (the
        volumes this slice re-declares) and ``clickhouse`` (see
        :func:`_resolve_agent_record_clickhouse_context`)
    :rtype: dict
    """
    from osprey.agent_record import credentials as creds
    from osprey.agent_record.config import parse_agent_record_block
    from osprey.agent_record.service import DEFAULT_TRANSCRIPTS_DIR
    from osprey.port_layout import resolve_port_base
    from osprey.utils.workspace import ARCHIVE_DIR_RELPATH, RECORD_DIR_RELPATH, SPOOL_DIR_RELPATH

    config = config or {}
    container_project_dir = PurePosixPath(_CONTAINER_APP_ROOT) / resolve_project_name(config)
    sources = _transcript_volume_sources(config)
    terminal_volumes = [terminal["volume"] for terminal in sources["terminals"]]
    volume_roots = [
        {"volume": volume, "root": volume}
        for volume in (
            *terminal_volumes,
            *(worker["projects_volume"] for worker in sources["workers"]),
        )
    ]
    env_files = list(creds.owner_files(config)[creds.RECORD_SERVICE])
    return {
        "port": parse_agent_record_block(config, base=resolve_port_base(config)).port,
        "container_port": AGENT_RECORD_CONTAINER_PORT,
        "env_files": env_files,
        "spool_source": repo_relative_mount_source(SPOOL_DIR_RELPATH),
        "spool_dir": (container_project_dir / SPOOL_DIR_RELPATH).as_posix(),
        "record_source": repo_relative_mount_source(RECORD_DIR_RELPATH),
        "record_dir": (container_project_dir / RECORD_DIR_RELPATH).as_posix(),
        "archive_source": repo_relative_mount_source(ARCHIVE_DIR_RELPATH),
        "archive_dir": (container_project_dir / ARCHIVE_DIR_RELPATH).as_posix(),
        "transcripts_dir": DEFAULT_TRANSCRIPTS_DIR,
        "volume_roots": volume_roots,
        "terminal_volumes": terminal_volumes,
        "clickhouse": _resolve_agent_record_clickhouse_context(config),
    }


def _agent_record_source_keys(record_port):
    """The render keys a bridge reads to reach and log in to the agent record.

    ``osprey_agent_record_url`` (the API's compose service, from the bridge
    network), ``osprey_agent_record_host_url`` (its loopback publish, from the
    host namespace: the API is published on loopback only) and
    ``osprey_agent_record_bridge_logins``: each bridge's login file and the
    ``${VAR:-}`` reference its credential digest label is interpolated from,
    keyed by its ``deployed_services`` name. Every bridge is keyed, because a
    bridge's template renders only when it is deployed, which is when
    ``osprey build`` writes its login file.

    :param record_port: The record API's published port
    :type record_port: int
    :rtype: dict
    """
    from osprey.agent_record import credentials as creds
    from osprey.agent_record.identities import BRIDGE_IDENTITIES

    return {
        "osprey_agent_record_url": f"http://{creds.RECORD_SERVICE}:{AGENT_RECORD_CONTAINER_PORT}",
        "osprey_agent_record_host_url": f"http://127.0.0.1:{record_port}",
        "osprey_agent_record_bridge_logins": {
            service: {
                "env_files": [creds.login_file(identity)],
                "digest_ref": f"${{{creds.digest_env_name(service)}:-}}",
            }
            for service, identity in BRIDGE_IDENTITIES.items()
        },
    }


def _resolve_agent_record_clickhouse_context(config):
    """The record's ClickHouse store, as its compose service and config files read it.

    ``None`` unless ``agent_record.backend`` is ``clickhouse``: the embedded
    backend renders no store. The store publishes no host port. ``osprey up``
    stages it through ``compose exec`` and agent-record dials it over the
    bridge at ``url``, so agent-record is the record's only read path.

    :param config: Configuration dictionary
    :type config: dict
    :return: ``service``, ``url``, ``image``, ``mem_limit``,
        ``container_port``, ``volume``, ``env_files`` (the admin file alone),
        ``admin_user``, ``memory_ratio``,
        ``max_concurrent_select_queries`` and ``system_log_ttl_days``, or
        ``None``
    :rtype: dict | None
    """
    from osprey.agent_record import credentials as creds
    from osprey.agent_record.config import (
        BACKEND_CLICKHOUSE,
        STORE_HTTP_CONTAINER_PORT,
        STORE_MEMORY_RATIO,
        parse_agent_record_block,
    )

    block = parse_agent_record_block(config or {})
    if block.backend != BACKEND_CLICKHOUSE:
        return None
    return {
        "service": creds.CLICKHOUSE_SERVICE,
        "url": f"http://{creds.CLICKHOUSE_SERVICE}:{STORE_HTTP_CONTAINER_PORT}",
        "image": block.clickhouse.image,
        "mem_limit": block.clickhouse.memory,
        "container_port": STORE_HTTP_CONTAINER_PORT,
        "volume": AGENT_RECORD_CLICKHOUSE_VOLUME,
        "env_files": list(creds.owner_files(config)[creds.CLICKHOUSE_SERVICE]),
        "admin_user": creds.CLICKHOUSE_ADMIN_USER,
        "memory_ratio": STORE_MEMORY_RATIO,
        "max_concurrent_select_queries": AGENT_RECORD_CLICKHOUSE_QUERY_SLOTS,
        "system_log_ttl_days": AGENT_RECORD_CLICKHOUSE_SYSTEM_LOG_TTL_DAYS,
    }


def _resolve_history_render_context(config):
    """Build the ``osprey_history`` render context for the history page template.

    Computed for every config, so the template renders on its own; the origin
    is filled in only when the page is deployed
    (:func:`~osprey.agent_record.config.history_page_deployed`), the one
    case where the history page's origin is required to exist.

    :param config: Configuration dictionary
    :type config: dict
    :return: ``port``, ``container_port``, ``external_origin``, ``max_days``
        and ``url`` (the page's browser URL, ``<history page's origin>/history/``,
        or ``""``)
    :rtype: dict
    """
    from osprey.agent_record.config import history_app_port, parse_agent_record_block

    origin = ""
    if history_page_deployed(config):
        from osprey.deployment.web_terminals.render import history_origin

        # A deployment whose history page's origin cannot be named is refused
        # where the web tier renders that server; here it renders no origin and
        # so no dashboard link.
        with contextlib.suppress(ValueError):
            origin = history_origin(config).origin
    return {
        "port": history_app_port(config),
        "container_port": HISTORY_CONTAINER_PORT,
        "external_origin": origin,
        "max_days": parse_agent_record_block(config or {}).retention_days,
        "url": f"{origin}/history/" if origin else "",
    }


#: The images this repo's Dockerfiles build, keyed by the infix of the
#: ``OSPREY_<KEY>_IMAGE`` compose override that pins each one, mapped to the
#: suffix its name carries after the project name (the project image itself
#: carries none). The third-party pins that sit beside these in the same
#: templates — postgres, mongo, redis, tiled, neo4j — are deliberately
#: absent: those are upstream coordinates, and prefixing or re-tagging one
#: names an image that exists in no registry.
_OSPREY_IMAGE_SUFFIXES: dict[str, str] = {
    "worker": "",
    "dispatch": "-dispatch",
    "qmd": "-qmd",
    "va": "-va",
    "bluesky_bridge": "-bluesky-bridge",
    "bluesky_web": "-bluesky-web",
    "optimizer": "-optimizer",
    "optimizer_web": "-optimizer-web",
    "change_proposals": "-change-proposals",
    "live_switches": "-live-switches",
    "gchat_bridge": "-gchat-bridge",
    "nextcloud_bridge": "-nextcloud-bridge",
    "teams_bridge": "-teams-bridge",
    "slack_bridge": "-slack-bridge",
}

#: Tag those images carry when nothing sets the tag axis — the one ``osprey up``
#: builds on the host, so a deployment that never heard of the axes renders
#: byte-for-byte what it rendered before they existed.
DEFAULT_IMAGE_TAG = "local"


def _image_axis(env_var, config_key, configured, default):
    """Resolve one image axis: process environment, then config, then *default*.

    The environment is read ahead of the config, the same way
    ``OSPREY_PREBUILT_IMAGES`` is: a host whose config pins an axis can still be
    made to render something else for the length of one shell, without editing a
    committed file.

    Blank counts as unset on *both* layers, so the environment can only replace
    a configured value, never clear one — exporting ``OSPREY_IMAGE_TAG=`` leaves
    an ``images.tag`` pin standing rather than dropping to the packaged default.
    An exported-but-empty variable is how a shell spells "I did not set this",
    and honoring it literally would render an image reference with an empty tag,
    a document compose accepts and no runtime can pull.

    A configured value that is not a string is coerced when it is a plain number
    and refused otherwise. YAML reads an unquoted ``tag: 2024`` as an ``int``
    and ``tag: 2025.10`` as a ``float``; both name a tag the operator plainly
    meant, so both render as ``str`` spells them — note that the float spelling
    drops a trailing zero, so ``2025.10`` pins ``:2025.1``, which is why a
    dotted tag is worth quoting. A list, a mapping or a boolean names no tag at
    all, and quietly ignoring one would render the ``:local`` default on a host
    that only pulls, failing much later as "No such image" with nothing pointing
    back at the key that was dropped.

    :param env_var: Name of the variable carrying the override.
    :type env_var: str
    :param config_key: Dotted config key, named in the error message.
    :type config_key: str
    :param configured: The value the config declared, if it declared one.
    :param default: What the axis means when neither layer set it.
    :type default: str
    :return: The resolved axis value.
    :rtype: str
    :raises ValueError: If the configured value is neither a string nor a
        number — a shape no image reference can be built from.
    """
    value = os.environ.get(env_var, "")
    if not value.strip():
        value = _axis_config_value(config_key, configured)
    return value.strip() or default


def _axis_config_value(config_key, configured):
    """The config layer of one image axis, as a string.

    :param config_key: Dotted config key, named in the error message.
    :type config_key: str
    :param configured: The value the config declared, if it declared one.
    :return: The declared value, or ``""`` when the key is absent.
    :rtype: str
    :raises ValueError: If the value is present but is not a scalar an image
        reference can carry. ``bool`` is rejected with the containers rather
        than the numbers — it is an ``int`` subclass, so an unquoted YAML
        ``tag: yes`` would otherwise pin the tag ``True``.
    """
    if configured is None:
        return ""
    if isinstance(configured, str):
        return configured
    if isinstance(configured, bool) or not isinstance(configured, (int, float)):
        raise ValueError(
            f"{config_key} must be a string or a number, got "
            f"{type(configured).__name__} ({configured!r}). An image axis is one "
            "scalar every OSPREY-built image carries; quote the value you meant."
        )
    return str(configured)


def _image_axis_block(config):
    """The ``images`` block, validated as a block of axis keys.

    Shared by every reader of the block so a mistyped ``images:`` is refused
    once, in the same words, wherever the axes are read from.

    :param config: Configuration dictionary.
    :type config: dict
    :return: The declared axis keys, empty when the block is absent.
    :rtype: dict
    :raises ValueError: If ``images`` is present but is not a block of keys.
    """
    images = config.get("images")
    if images is None:
        images = {}
    if not isinstance(images, dict):
        raise ValueError(
            f"images must be a block of axis keys, got {type(images).__name__} "
            f"({images!r}). Spell the axes as 'images.registry' and 'images.tag'."
        )
    return images


#: The site's build-time network settings, as ``Dockerfile ARG -> images.<key>``.
#:
#: These are the knobs a site network needs and the public internet does not: a
#: TLS-intercepting proxy's CA, the proxy bypass list pip is given, an internal
#: package index, the registry that stands in for docker.io, for a site that
#: mirrors Docker Hub, and the host Playwright downloads the headless browser
#: from. They are axes in the same sense
#: ``images.registry`` and ``images.tag`` are — one value per deployment,
#: carried by every image OSPREY builds — which is why they share the block and
#: its precedence rules rather than growing a section of their own.
#:
#: The ARG name doubles as the environment override, exactly as the two axes
#: above use ``OSPREY_IMAGE_REGISTRY``/``OSPREY_IMAGE_TAG``: four of the six
#: are names their tools already read (pip, the CA layer, Playwright), so a
#: build host that exports
#: them for its own tooling does not then have to spell them again for OSPREY.
SITE_IMAGE_AXES = {
    "OSPREY_SITE_CA": "site_ca",
    "PIP_NO_PROXY": "pip_no_proxy",
    "PIP_INDEX_URL": "pip_index_url",
    "PIP_EXTRA_INDEX_URL": "pip_extra_index_url",
    "OSPREY_BASE_REGISTRY": "base_registry",
    "PLAYWRIGHT_DOWNLOAD_HOST": "playwright_download_host",
}


def resolve_base_registry(config):
    """The registry standing in for docker.io this deployment declares.

    The ``OSPREY_BASE_REGISTRY`` member of :func:`resolve_site_image_axes`, so
    the environment-over-config layering and the trailing-``/`` drop are the
    axis's own.

    :param config: Configuration dictionary.
    :type config: dict
    :return: The registry, or ``""`` when the deployment declares none.
    :rtype: str
    :raises ValueError: If ``images`` is not a block, or an axis declares a
        value no build arg can carry.
    """
    return resolve_site_image_axes(config).get("OSPREY_BASE_REGISTRY", "")


def resolve_upstream_images(config):
    """The default reference of every pulled upstream image this deployment renders.

    Each :data:`~osprey.deployment.upstream_images.UPSTREAM_IMAGES` entry passed
    through :func:`~osprey.deployment.upstream_images.upstream_image` with
    :func:`resolve_base_registry`, so a declared Docker Hub mirror moves every
    one and an undeclared one leaves each spelled as Docker Hub names it.

    :param config: Configuration dictionary.
    :type config: dict
    :return: Template key -> image reference.
    :rtype: dict[str, str]
    :raises ValueError: If ``images`` is not a block, or an axis declares a
        value no build arg can carry.
    """
    base_registry = resolve_base_registry(config)
    return {key: upstream_image(key, base_registry) for key in UPSTREAM_IMAGES}


def resolve_site_image_axes(config):
    """The site build-arg values this deployment declares, keyed by ARG name.

    Same two layers and same precedence as :func:`resolve_image_axes` — the
    environment ahead of the config, blank counting as unset on both — over the
    :data:`SITE_IMAGE_AXES` members of the same ``images`` block.

    An axis the deployment does not set is ABSENT from the result rather than
    present-and-empty: every consumer turns these into ``--build-arg`` flags,
    and passing one with an empty value is not the same as not passing it. The
    Dockerfiles declare each ARG with a default that means "no site setting",
    so an unset axis leaves the argv a deployment produces today unchanged.

    ``base_registry`` names the registry that stands in for docker.io and loses
    any trailing ``/``, so both spellings of a mirror resolve alike and ``/``
    alone counts as unset.

    ``site_ca`` is a HOST path here — the file the operator points at. Staging
    it into a build context and rewriting the value to the name COPY can reach
    is the build path's job
    (:func:`osprey.deployment.container_lifecycle.site_image_build_args`).

    :param config: Configuration dictionary.
    :type config: dict
    :return: ARG name -> value, only for the axes that resolved to something.
    :rtype: dict[str, str]
    :raises ValueError: If ``images`` is not a block, or an axis declares a
        value no build arg can carry.
    """
    images = _image_axis_block(config)
    resolved = {}
    for arg_name, key in SITE_IMAGE_AXES.items():
        value = _image_axis(arg_name, f"images.{key}", images.get(key), "")
        if arg_name == "OSPREY_BASE_REGISTRY":
            value = value.rstrip("/")
        if value:
            resolved[arg_name] = value
    return resolved


def resolve_site_build_args(config):
    """Every value the site hands an OSPREY image build, keyed by ARG name.

    The :func:`resolve_site_image_axes` values, plus ``OSPREY_OFFLINE`` when the
    deployment is offline and ``OSPREY_SKIP_BROWSER`` when the image is to be
    built without the headless browser. The offline flag is read exactly as
    :func:`osprey.interfaces.vendor.offline_from_config` reads it for the
    serving check, so the mode an image is built for and the mode it serves in
    cannot disagree. Its value is ``"1"``, the one spelling the recipes compare
    against; an online deployment contributes no entry at all. The browser
    switch is read the same way from ``OSPREY_SKIP_BROWSER`` and
    ``images.skip_browser``, and is likewise absent when off.

    :param config: Configuration dictionary.
    :type config: dict
    :return: ARG name -> value, the site axes in table order, then
        ``OSPREY_OFFLINE``, then ``OSPREY_SKIP_BROWSER``.
    :rtype: dict[str, str]
    :raises ValueError: As :func:`resolve_site_image_axes`, or if
        ``images.skip_browser`` is not a bool.
    """
    from osprey.interfaces.vendor import offline_from_config

    resolved = resolve_site_image_axes(config)
    if offline_from_config(config):
        resolved["OSPREY_OFFLINE"] = "1"
    if _skip_browser(config):
        resolved["OSPREY_SKIP_BROWSER"] = "1"
    return resolved


def _skip_browser(config):
    """Whether images are built without the headless browser.

    Read in the two layers ``offline`` is: ``OSPREY_SKIP_BROWSER`` in the
    environment when it spells a boolean, else ``images.skip_browser``.

    :param config: Configuration dictionary.
    :type config: dict
    :return: Whether the browser install is skipped.
    :rtype: bool
    :raises ValueError: If ``images.skip_browser`` is present but is not a bool.
    """
    from osprey.interfaces.vendor import _FALSY, _TRUTHY

    env = os.environ.get("OSPREY_SKIP_BROWSER", "").strip().lower()
    if env in _TRUTHY:
        return True
    if env in _FALSY:
        return False
    images = _image_axis_block(config)
    configured = images.get("skip_browser")
    if configured is None:
        return False
    if not isinstance(configured, bool):
        raise ValueError(
            f"images.skip_browser must be true or false, got "
            f"{type(configured).__name__} ({configured!r})."
        )
    return configured


def resolve_image_axes(config):
    """The registry prefix and tag every OSPREY-built image default carries.

    Two stack-wide axes, each resolved from ``OSPREY_IMAGE_REGISTRY`` /
    ``OSPREY_IMAGE_TAG`` before the ``images.registry`` / ``images.tag`` config
    keys. They exist because the images a pipeline pushes and the images a
    deploy pulls were previously two unrelated facts: CI tagged by commit and
    pushed to a registry, while the rendered compose documents named the
    ``<project>:local`` tags a host builds for itself.

    The registry is returned already shaped as a *prefix* — trailing slash when
    there is one, empty string when there is not — so every caller concatenates
    rather than re-deriving whether a separator is needed.

    :param config: Configuration dictionary.
    :type config: dict
    :return: The registry prefix and the tag, in that order.
    :rtype: tuple[str, str]
    :raises ValueError: If ``images`` is present but is not a block of keys, or
        if ``images.registry`` / ``images.tag`` declares something no image
        reference can carry — a list, a mapping, a boolean.
    """
    images = _image_axis_block(config)
    registry = _image_axis("OSPREY_IMAGE_REGISTRY", "images.registry", images.get("registry"), "")
    tag = _image_axis("OSPREY_IMAGE_TAG", "images.tag", images.get("tag"), DEFAULT_IMAGE_TAG)
    return (f"{registry.rstrip('/')}/" if registry else ""), tag


def resolve_image_platform(config):
    """The platform ``images.platform`` states for every image OSPREY builds.

    The one reader of the key in a resolved config: the ``--platform`` flag of
    the managed builds and the ``platform:`` the compose override stamps on a
    built service both read it here. No environment override: the build that
    judged the wheels and rendered the ``FROM`` read the profile, so one shell
    could otherwise build for a platform the render does not name.

    :param config: Configuration dictionary.
    :type config: dict
    :return: The stated platform, or None to build natively.
    :rtype: str | None
    :raises ValueError: If ``images`` is not a block, or the value is not an
        accepted image platform.
    """
    images = _image_axis_block(config)
    return stated_image_platform(images.get("platform"))


def resolve_image_defaults(config):
    """Every OSPREY-built image's default reference, keyed as in the suffix map.

    This is the INNERMOST of three layers, and the only one the axes reach. A
    compose-time ``${OSPREY_<SVC>_IMAGE}`` still wins over everything, and a
    profile that pinned ``services.<svc>.image`` still wins over what is
    returned here — a deployment that named an image outright is naming a
    complete reference, which no stack-wide prefix or tag may edit.

    Derived once for the whole render rather than per template, so the
    OSPREY-built images cannot drift onto different tags, and exposed as a
    function so the lifecycle code that has to predict the worker's tag before
    compose runs reads the same answer instead of restating the rule.

    :param config: Configuration dictionary.
    :type config: dict
    :return: Image reference per :data:`_OSPREY_IMAGE_SUFFIXES` key.
    :rtype: dict[str, str]
    """
    prefix, tag = resolve_image_axes(config)
    project_name = resolve_project_name(config)
    return {
        key: f"{prefix}{project_name}{suffix}:{tag}"
        for key, suffix in _OSPREY_IMAGE_SUFFIXES.items()
    }


def drives_target_write_posture(services, control_system):
    """Whether writes are armed for each service that drives the target, by key.

    The tier of the config the service renders from decides
    (:func:`~osprey_connectors.types.tier_allows` over ``control_system.writes``),
    not the service's target. For a service that answers for the logins it
    serves that is the highest tier a login holds
    (:func:`with_shared_container_tier`), for the dispatch worker the root's.
    The tier is a ceiling, not a selection, so an ``asked`` or ``allowed`` render arms every
    such service — each one binds the limits database and the control-context
    tree its writes are judged against — and a ``never`` render arms none (an
    application container binds the tree on every render: its reads need it). Which
    machine a write actually reaches is the session's switch to decide at
    runtime, never the render's. The answer is computed here, once, and read off
    each service's own ``services.<key>`` block, because a template makes no
    posture decision of its own.

    :param services: The config's ``services:`` mapping.
    :type services: dict
    :param control_system: The config's ``control_system:`` section.
    :return: Service key to armed flag, for the services in *services* holding
        the ``drives_target`` role (:func:`service_role`)
    :rtype: dict[str, bool]
    """
    from osprey_connectors.types import tier_allows

    armed = tier_allows(control_system)
    config = {"services": services}
    return {
        key: armed
        for key, block in services.items()
        if isinstance(block, Mapping) and service_role(config, key, SERVICE_ROLE_DRIVES_TARGET)
    }


#: The control identity the optimizer service runs as, so every write it makes
#: names it in the put-log. ``osprey-`` names are reserved for services
#: (:data:`osprey.deployment.control_identity.RESERVED_RE`).
OPTIMIZER_CONTROL_IDENTITY = "osprey-optimizer"


def project_label_values(config):
    """The values of the project labels a render gives every container.

    One mapping, read by the template context (``osprey_labels``) and by the
    generated labels override, so the two can never disagree about what a
    service is labelled with.

    :param config: Configuration dictionary.
    :return: ``{"project_name", "project_root", "repo_id"}``.
    """
    return {
        "project_name": resolve_project_name(config),
        "project_root": config.get("project_root", os.getcwd()),
        # No deploy timestamp. A build/ tree's bytes are a function of its
        # inputs, and a container's creation time is already reported by the
        # runtime (`docker inspect` exposes it as `.Created`). A deploy-time
        # `${VAR}` holding a wall-clock value would change the compose document
        # on every `osprey up` and so recreate every container for a label
        # nothing reads.
        #
        # Which CHECKOUT this is (:func:`repo_identity`). Baked in as a literal
        # at render time rather than left as a `${VAR}` for compose to
        # interpolate: the label has to be trustworthy for a verb that reads it
        # back to decide what to DESTROY, and an interpolated one is silently
        # empty for anyone who runs `docker compose` by hand without the
        # variable exported. A baked literal is a property of the build,
        # readable with `docker inspect` and reproducible from the repo path.
        #
        # Applied at CREATE time, like every container label: containers that
        # were already running keep whatever label they were created with until
        # something recreates them. It labels containers only; volumes belong to
        # the project by name and carry no checkout label.
        "repo_id": repo_identity(resolve_repo_root(config)),
    }


def generated_label_entries(config):
    """The labels the override gives every rendered service, in a fixed order.

    The config digest is left as a compose reference to
    :data:`~osprey.deployment.runtime_helper.CONFIG_DIGEST_VAR`, which every
    invocation's environment sets, so a changed config recreates the container.

    :param config: Configuration dictionary.
    :return: Label key to value.
    """
    values = project_label_values(config)
    return {
        PROJECT_LABEL: values["project_name"],
        REPO_ID_LABEL: values["repo_id"],
        PROJECT_ROOT_LABEL: values["project_root"],
        CONFIG_DIGEST_LABEL: f"${{{CONFIG_DIGEST_VAR}:-}}",
    }


def write_labels_override(out_base, compose_files, config):
    """Write the labels override naming every service in *compose_files*.

    The file always describes the last render: a render that defines no
    service removes any override an earlier one left. A service carrying a
    ``build:`` (any form) also gets the platform ``images.platform`` states, so
    compose builds it for the platform the rest of the deployment is built for;
    a pure-image service, a third-party pin among them, stays native.

    :param out_base: The render's output base (the config's ``build_dir``).
    :param compose_files: The rendered compose files, in ``-f`` order.
    :param config: Configuration dictionary.
    :return: The written path, or ``None`` when no service was rendered.
    :raises ComposeMergeError: A rendered file does not parse as a compose
        document, which means the render itself is broken.
    :raises ValueError: ``images.platform`` names no accepted platform.
    """
    target = Path(out_base) / LABELS_OVERRIDE_FILENAME
    names: list[str] = []
    built: set[str] = set()
    network_names: list[str] = []
    for compose_file in compose_files:
        services = _load_compose_document(Path(compose_file)).get("services")
        if isinstance(services, dict):
            names.extend(str(name) for name in services if str(name) not in names)
            for name in service_network_names(services):
                if name not in network_names:
                    network_names.append(name)
            built.update(
                str(name)
                for name, body in services.items()
                if isinstance(body, dict) and "build" in body
            )
    if not names:
        target.unlink(missing_ok=True)
        return None
    labels = generated_label_entries(config)
    stated = resolve_image_platform(config)
    document: dict[str, Any] = {"services": {name: {"labels": dict(labels)} for name in names}}
    if stated:
        for name in names:
            if name in built:
                document["services"][name]["platform"] = stated
    # Every name a rendered service answers to, for the proxy bypass list each
    # invocation hands every container. Recorded here because this file is
    # the one place that describes the whole render, whatever subset of it an
    # invocation names.
    document[NETWORK_NAMES_KEY] = network_names
    target.parent.mkdir(parents=True, exist_ok=True)
    text = _LABELS_OVERRIDE_HEADER + "\n" + _dump_override(document)
    atomic_replace(target, text.encode("utf-8"), mode=_COMPOSE_FILE_MODE, sync="best_effort")
    return target


#: Plain scalars a YAML 1.2 reader (compose) resolves to something other than a
#: string, by the 1.2 core schema. PyYAML resolves by YAML 1.1, so it leaves some
#: of these unquoted: a repo-id digest such as ``096780950e46`` reached compose as
#: the float ``9.678095e+53``.
_YAML12_NON_STRING = re.compile(
    r"[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+"
    r"|[-+]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)([eE][-+]?[0-9]+)?"
    r"|[-+]?\.(inf|Inf|INF)|\.(nan|NaN|NAN)"
    r"|true|True|TRUE|false|False|FALSE|null|Null|NULL|~|"
)


class _OverrideDumper(yaml.SafeDumper):
    """Quotes every string compose would otherwise read as a number, bool or null."""


def _represent_override_str(dumper, value):
    style = '"' if _YAML12_NON_STRING.fullmatch(value) else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_OverrideDumper.add_representer(str, _represent_override_str)


def _dump_override(document):
    return yaml.dump(
        document,
        Dumper=_OverrideDumper,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=4096,
    )


def _dispatch_worker_tier_entry(config):
    """The dispatch tier's resolved render entry, or ``None`` when no tier is set.

    Imported lazily: ``render_images`` imports this module at its top.

    :param config: Raw deploy config.
    :type config: dict
    :return: The entry :func:`~osprey.deployment.web_terminals.render_images.resolve_dispatch_tier`
        resolves (``image``, ``project``, ``container_project_dir``, ...), or ``None``.
    :rtype: dict | None
    :raises ValueError: A tier with no render in this build.
    """
    from osprey.deployment.web_terminals.render_images import resolve_dispatch_tier

    return resolve_dispatch_tier(config, strict=True)


def _dispatch_worker_corpus_mounts(config, source_dir, layer_root=None):
    """The facility bundle and ARIEL mirror a tiered dispatch worker binds, or ``None``.

    A worker at a tier runs that tier's render, so it is granted what a web
    terminal on the same tier is granted, out of the same grant sets
    (:func:`~osprey.deployment.web_terminals.roster.renders_needing_facility_bundle`,
    :func:`~osprey.deployment.web_terminals.roster.renders_needing_ariel_mirror`)
    and in the same shape: the one deployment directory bound at the path the
    render reads it from, anchored on the render's in-container project
    (:func:`~osprey.deployment.web_terminals.render._container_bundle_dir`,
    :func:`~osprey.deployment.web_terminals.render._container_mirror_dir`).
    Without the binds the worker reads a bundle baked into its image at build
    and writes its logbook mirror into its container layer, where the qmd
    sidecar never indexes it and the next recreate discards it. Untiered, the
    worker runs the deployment's own project and binds neither, as before.

    Entitlement is read off the renders' rendered ``config.yml`` files, from
    ``layer_root`` while a build is in flight (see :func:`_panel_grant`).

    :param config: Full project configuration dictionary
    :type config: dict
    :param source_dir: Service source directory being rendered
    :type source_dir: str
    :param layer_root: Where a build in flight has rendered its renders;
        ``None`` reads the published build zone
    :type layer_root: str or None
    :return: ``{"bundle": mount | None, "mirror": mount | None}``, each mount a
        ``{"source", "target"}`` pair; ``None`` for any other service and for
        an untiered worker
    :rtype: dict | None
    """
    if os.path.basename(os.path.normpath(source_dir)) != "dispatch_worker":
        return None
    entry = _dispatch_worker_tier_entry(config)
    if entry is None:
        return None
    from osprey.deployment.web_terminals.render import (
        _container_bundle_dir,
        _container_mirror_dir,
    )
    from osprey.deployment.web_terminals.roster import (
        renders_needing_ariel_mirror,
        renders_needing_facility_bundle,
    )

    repo_root = resolve_repo_root(config)
    # The dispatch tier's base render: the bundle and mirror sets are keyed by
    # render, and the worker never runs a derived group.
    render = entry["render"]
    project_dir = entry["container_project_dir"]
    mounts: dict[str, dict[str, str] | None] = {"bundle": None, "mirror": None}

    knowledge = config.get("facility_knowledge")
    bundle_path = knowledge.get("bundle_path") if isinstance(knowledge, dict) else None
    bundle_target = _container_bundle_dir(config, project_dir)
    if (
        bundle_target is not None
        and isinstance(bundle_path, str)
        and render in renders_needing_facility_bundle(config, repo_root, layer_root)
    ):
        mounts["bundle"] = {
            "source": repo_relative_mount_source(bundle_path.strip(), repo_root),
            "target": bundle_target,
        }

    mirror_path = configured_ariel_mirror_path(config)
    mirror_target = _container_mirror_dir(config, project_dir)
    if (
        mirror_target is not None
        and mirror_path is not None
        and render in renders_needing_ariel_mirror(config, repo_root, layer_root)
    ):
        mounts["mirror"] = {
            "source": repo_relative_mount_source(mirror_path, repo_root),
            "target": mirror_target,
        }
    return mounts


def _stages_runtime_config(config, source_dir):
    """Whether the build stages a flattened ``config.yml`` into *source_dir*'s output.

    Every service context gets one, except the dispatch worker at a tier: it
    runs the tier's render, and the root flatten would carry the root's posture
    rather than the tier's. Its staged ``config.yml`` is the tier's
    container-rooted render plus the login→tier map, written by ``osprey build``
    after the image contexts render
    (:func:`osprey.cli.build_cmd._stage_tiered_dispatch_config`); a
    redeploy keeps that copy as it finds it.

    :param config: Deploy config.
    :type config: dict
    :param source_dir: The service's source directory.
    :type source_dir: str
    :rtype: bool
    """
    from osprey.deployment.web_terminals.roster import dispatch_tier_name

    if os.path.basename(os.path.normpath(source_dir)) != "dispatch_worker":
        return True
    return dispatch_tier_name(config) is None


# ---------------------------------------------------------------------------
# Service roles: the one place a service's declared role is read.
#
# What the build stages into a container is decided by what the container
# declares, never by its name being on a list. An application declares its
# roles on its manifest's ``Container``, and the projection carries them onto
# ``services.<key>`` under the same field names; a bundled template declares
# them in :data:`BUNDLED_SERVICE_ROLES`.
# ---------------------------------------------------------------------------

#: The container runs one render for every login whose job it carries and
#: judges an owned write, so its staged ``config.yml`` carries the login→tier map.
SERVICE_ROLE_DRIVES_TARGET = "drives_target"

#: The container's compose fragment binds the staged control-identity module.
SERVICE_ROLE_CONTROL_IDENTITY = "control_identity"

#: The container reads the target and writes nothing to it: its staged
#: ``config.yml`` reaches the deployed machines across the compose network
#: (:func:`_stage_in_network_gateways`), without the login→tier map a
#: :data:`SERVICE_ROLE_DRIVES_TARGET` container judges writes by.
SERVICE_ROLE_READS_TARGET = "reads_target"

#: The bundled templates' declaration of the same roles, by service key: every
#: bluesky lane, the dispatch worker and the optimizer, whose runs each write
#: for the login that started them. All lanes render the one ``bluesky``
#: directory (``osprey.cli.build_injectors._inject_bluesky``), so
#: its basename is the first lane's key.
#: The server fleet service reads every refreshed target's liveness channels.
BUNDLED_SERVICE_ROLES: dict[str, frozenset[str]] = {
    **{
        key: frozenset({SERVICE_ROLE_DRIVES_TARGET, SERVICE_ROLE_CONTROL_IDENTITY})
        for key in (*LANE_KEYS, "dispatch_worker", "optimizer")
    },
    "server_fleet": frozenset({SERVICE_ROLE_READS_TARGET}),
}


def service_role(config, service_key, role):
    """Whether the service *service_key* declares *role*.

    True iff ``services.<service_key>.<role>`` is the literal ``True`` in
    *config*, or the bundled template declares it
    (:data:`BUNDLED_SERVICE_ROLES`). A block that is not a mapping, or any
    other value, is false. *config* is the deploy config the build is handed,
    not a render context.

    :param config: Deploy config.
    :type config: dict
    :param service_key: A ``services:`` key (for a build context, its basename).
    :type service_key: str
    :param role: :data:`SERVICE_ROLE_DRIVES_TARGET`,
        :data:`SERVICE_ROLE_CONTROL_IDENTITY` or :data:`SERVICE_ROLE_READS_TARGET`.
    :type role: str
    :rtype: bool
    """
    if role in BUNDLED_SERVICE_ROLES.get(service_key, frozenset()):
        return True
    services = (config or {}).get("services") if isinstance(config, Mapping) else None
    block = services.get(service_key) if isinstance(services, Mapping) else None
    return isinstance(block, Mapping) and block.get(role) is True


def drives_target_services(config):
    """Every ``services:`` key that drives the target, in ``services:`` order.

    :param config: Deploy config.
    :type config: dict
    :rtype: list[str]
    """
    services = (config or {}).get("services") if isinstance(config, Mapping) else None
    if not isinstance(services, Mapping):
        return []
    return [
        str(key) for key in services if service_role(config, str(key), SERVICE_ROLE_DRIVES_TARGET)
    ]


def staged_login_tiers(config, layer_root=None):
    """The ``control_system.login_tiers`` map this deployment's shared containers read.

    The one call every staging path makes, so ``osprey build``, the tiered
    dispatch copy and every redeploy stage the same map
    (:func:`~osprey.deployment.web_terminals.login_tiers.build_login_tiers`).

    :param config: The resolved deploy config.
    :type config: dict
    :param layer_root: Where a build in flight has rendered its renders;
        ``None`` reads the published build zone.
    :type layer_root: str or None
    :rtype: dict[str, str]
    """
    from osprey.deployment.web_terminals.login_tiers import build_login_tiers

    return build_login_tiers(config, resolve_repo_root(config), layer_root=layer_root)


def with_login_tiers(document, login_tiers):
    """A copy of config *document* carrying *login_tiers* at ``control_system.login_tiers``.

    Nothing else in the document changes; a ``control_system`` that is not a
    mapping is replaced by one holding the map alone.

    :param document: A parsed ``config.yml``.
    :type document: dict
    :param login_tiers: The map (:func:`staged_login_tiers`).
    :type login_tiers: dict[str, str]
    :rtype: dict
    """
    from osprey.deployment.web_terminals.login_tiers import LOGIN_TIERS_KEY

    staged = dict(document) if isinstance(document, dict) else {}
    section = staged.get("control_system")
    section = dict(section) if isinstance(section, dict) else {}
    section[LOGIN_TIERS_KEY] = dict(login_tiers)
    staged["control_system"] = section
    return staged


def answers_for_logins(config, service_key):
    """Whether the service *service_key* judges writes for the logins it serves.

    Every service that drives the target (:func:`service_role`) does, except the
    dispatch worker: it runs an agent of one render, the root's or a tier's, and
    that render's own tier is its ceiling.

    :param config: Deploy config.
    :type config: dict
    :param service_key: A ``services:`` key.
    :type service_key: str
    :rtype: bool
    """
    if service_key == "dispatch_worker":
        return False
    return service_role(config, service_key, SERVICE_ROLE_DRIVES_TARGET)


def with_shared_container_tier(document, login_tiers):
    """A copy of config *document* at the tier a shared container's config carries.

    ``control_system.writes`` becomes the highest tier a login of *login_tiers*
    holds
    (:func:`~osprey.deployment.web_terminals.login_tiers.shared_container_tier`).
    The root render's tier is the root agent's ceiling; a container that
    answers for every login is held to theirs, and each write still to its
    owner's own. A document already at that tier, as with a map that names
    nobody, is copied as it is. Nothing else in the document changes.

    :param document: A parsed ``config.yml``, or a deploy config.
    :type document: dict
    :param login_tiers: The map (:func:`staged_login_tiers`), or ``None``.
    :type login_tiers: dict[str, str] or None
    :rtype: dict
    """
    from osprey.deployment.web_terminals.login_tiers import shared_container_tier
    from osprey_connectors.types import WRITES_KEY, tier_writes

    staged = dict(document) if isinstance(document, dict) else {}
    section = staged.get("control_system")
    tier = shared_container_tier(section, login_tiers)
    if tier == tier_writes(section):
        return staged
    section = dict(section) if isinstance(section, dict) else {}
    section[WRITES_KEY.rpartition(".")[2]] = tier
    staged["control_system"] = section
    return staged


def _stage_login_tiers(config, source_dir, out_dir, login_tiers, service_key=None):
    """Add the login→tier map to the ``config.yml`` staged into *out_dir*.

    Applies to every context whose service drives the target
    (:func:`service_role`), after whichever branch staged the file — the root flatten or its verbatim-copy
    fallback. A service that answers for the logins it serves
    (:func:`answers_for_logins`) also gets their tier in place of the root's
    (:func:`with_shared_container_tier`). The tiered worker's copy is not touched here: it is the tier's
    render, written by ``osprey build``. A context with no staged file is left
    alone.

    :param config: Deploy config.
    :type config: dict
    :param source_dir: The service's source directory.
    :type source_dir: str
    :param out_dir: The service's output directory.
    :type out_dir: str
    :param login_tiers: The map, or ``None`` to stage nothing.
    :type login_tiers: dict[str, str] or None
    :param service_key: The ``services.<k>`` key being rendered; ``None`` takes
        the directory basename of *source_dir*
    :type service_key: str or None
    """
    if login_tiers is None:
        return
    if not service_role(
        config, service_key or _service_key(source_dir), SERVICE_ROLE_DRIVES_TARGET
    ):
        return
    if not _stages_runtime_config(config, source_dir):
        return
    key = service_key or _service_key(source_dir)

    def staged(document):
        document = with_login_tiers(document, login_tiers)
        if answers_for_logins(config, key):
            document = with_shared_container_tier(document, login_tiers)
        return document

    _rewrite_staged_config(out_dir, staged)


def _rewrite_staged_config(out_dir, transform):
    """Replace the ``config.yml`` staged into *out_dir* with *transform* of it.

    A context with no staged file is left alone.

    :param out_dir: The service's output directory.
    :type out_dir: str
    :param transform: Maps the staged document to the one written back.
    :type transform: Callable[[dict], dict]
    """
    staged_path = os.path.join(out_dir, "config.yml")
    if not os.path.isfile(staged_path):
        return
    with open(staged_path, encoding="utf-8") as f:
        document = yaml_loader.safe_load(f) or {}
    with open(staged_path, "w", encoding="utf-8") as f:
        yaml_loader.safe_dump(transform(document), f, default_flow_style=False, sort_keys=False)


#: The deployed machines a bridged container that drives the target reaches by
#: compose service name. Each is both a ``deployed_services`` key and its
#: connector block's key; its service name is the key with ``-`` for ``_`` (the
#: virtual_accelerator compose template). The rendered config addresses them as
#: ``localhost``, right on the host and in the host-network web terminals; inside
#: a container on the compose network that name is the container itself.
_IN_NETWORK_MACHINES = ("virtual_accelerator", "standin")


def in_network_gateways(document, deployed_services):
    """A copy of config *document* whose deployed machines' loopback gateways name their service.

    Each ``read_only`` and ``write_access`` row of a deployed machine's
    connector block whose address is loopback is given that machine's compose
    service name, and a loopback ``pva_gateway`` row is given the simulator's;
    the port is kept, since the machine serves on the same port in-network. Any
    other address is the operator's and is left alone.

    :param document: The staged ``config.yml`` mapping.
    :type document: dict
    :param deployed_services: The deployment's ``deployed_services``.
    :type deployed_services: list[str]
    :return: The readdressed copy.
    :rtype: dict
    """
    import copy

    out = copy.deepcopy(document)
    connectors = (out.get("control_system") or {}).get("connector") or {}
    for key in _IN_NETWORK_MACHINES:
        block = connectors.get(key)
        if key not in deployed_services or not isinstance(block, dict):
            continue
        rows = [(row, key.replace("_", "-")) for row in (block.get("gateways") or {}).values()]
        # Only the simulator publishes pvAccess, so a loopback pva_gateway is its server.
        rows.append((block.get("pva_gateway"), "virtual-accelerator"))
        for row, service in rows:
            if isinstance(row, dict) and is_loopback_bind(str(row.get("address", ""))):
                row["address"] = service
    return out


def _stage_in_network_gateways(config, source_dir, out_dir, service_key=None):
    """Readdress the deployed machines in a bridged target reader's staged ``config.yml``.

    Applies to every context whose service drives or reads the target
    (:func:`service_role`) and is not on the host network: it reaches the
    machines across the compose network (:func:`in_network_gateways`). Every
    other context is left alone, as are the tiered worker's copy (the tier's
    render, written by ``osprey build``) and a context with no staged file.

    :param config: Deploy config.
    :type config: dict
    :param source_dir: The service's source directory.
    :type source_dir: str
    :param out_dir: The service's output directory.
    :type out_dir: str
    :param service_key: The ``services.<k>`` key being rendered; ``None`` takes
        the directory basename of *source_dir*
    :type service_key: str or None
    """
    key = service_key or _service_key(source_dir)
    if not (
        service_role(config, key, SERVICE_ROLE_DRIVES_TARGET)
        or service_role(config, key, SERVICE_ROLE_READS_TARGET)
    ):
        return
    block = (config.get("services") or {}).get(key)
    if isinstance(block, Mapping) and block.get("network") == "host":
        return
    if not _stages_runtime_config(config, source_dir):
        return
    deployed = [str(s) for s in (config.get("deployed_services") or [])]
    _rewrite_staged_config(out_dir, lambda document: in_network_gateways(document, deployed))


def _drives_target_stop_grace_period(control_system):
    """How long compose waits for a container that drives the target to stop.

    A call in flight has the connector's whole call bound to finish, plus room
    to report what it did, so a stop never cuts a write off mid-call.

    :param control_system: The config's ``control_system:`` section.
    :return: A compose duration, ``<ceil(timeout_s) + 10>s``
    :rtype: str
    :raises ValueError: The connector block's ``timeout_s`` is not a duration
    """
    from osprey_connectors.call_timeout import call_timeout_s
    from osprey_connectors.types import resolve_control_system_type

    connector_type = resolve_control_system_type(control_system)
    timeout_s = call_timeout_s(_connector_block(control_system, connector_type), connector_type)
    return f"{math.ceil(timeout_s) + 10}s"


def _connector_block(control_system, connector_type):
    """``control_system.connector.<connector_type>``, or ``{}`` when it is not a mapping."""
    section = control_system if isinstance(control_system, Mapping) else {}
    connector = section.get("connector")
    block = connector.get(connector_type) if isinstance(connector, Mapping) else None
    return block if isinstance(block, Mapping) else {}


def _ca_name_servers(config):
    """The ``<host>:<port>`` a bridge container reaches the default target's Channel Access at.

    A simulator or stand-in baseline is a container this deployment runs, named
    by its compose service on the port its block states; only the first instance,
    the simulator, has a default port. A live baseline is the gateway the render's
    tier selects (:func:`~osprey_connectors.ipc.derive_endpoints`): ``write_access``
    on an armed render, else ``read_only``, falling back to ``write_access`` only
    when no read-only gateway is configured.

    :param config: The render's config.
    :type config: dict
    :return: The address, or ``None`` when none can be derived
    :rtype: str or None
    """
    from osprey_connectors.ipc import derive_endpoints
    from osprey_connectors.types import (
        DEFAULT_VA_PORT,
        TARGET_STANDIN,
        TARGET_VA,
        default_target,
    )

    section = config.get("control_system")
    target = default_target(section)
    instance = {TARGET_VA: "virtual_accelerator", TARGET_STANDIN: "standin"}.get(target)
    if instance is not None:
        if instance not in (config.get("deployed_services") or []):
            return None
        port = (config["services"].get(instance) or {}).get("port")
        if port is None and target == TARGET_VA:
            port = DEFAULT_VA_PORT
        return f"{instance.replace('_', '-')}:{port}" if port else None
    gateway = derive_endpoints(config, target, readonly_run=False).selected_endpoint()
    if gateway is None or not gateway.host:
        return None
    return f"{gateway.host}:{gateway.port}" if gateway.port else str(gateway.host)


def _target_ca_env(config, key, block, *, required):
    """The Channel Access addressing of the bridge container *key*, or ``None``.

    Name-server TCP transport with broadcast discovery off, as the Bluesky lanes
    reach their machine: UDP discovery does not cross the container boundary. A
    container on the host network, or a target that does not speak Channel
    Access, needs none. A container that drives the target cannot run without
    it; one that only reads the target runs without it, and its reads find no
    machine.

    :param config: The render's config.
    :type config: dict
    :param key: The ``services:`` key.
    :type key: str
    :param block: ``services.<key>``.
    :type block: dict
    :param required: Whether a missing name server stops the render (a
        container that drives the target) or leaves the container without
        Channel Access addressing (one that only reads it).
    :type required: bool
    :rtype: dict[str, str] or None
    :raises DeploymentPreconditionError: *required*, the container is on the
        bridge against a Channel Access target and no name server can be derived
    """
    from osprey_connectors.ipc import ROLE_READ_ONLY, ROLE_WRITE_ACCESS
    from osprey_connectors.types import speaks_channel_access, tier_allows

    if block.get("network") == "host" or not speaks_channel_access(config.get("control_system")):
        return None
    name_servers = _ca_name_servers(config)
    if name_servers is None:
        if not required:
            return None
        section = config.get("control_system")
        role = ROLE_WRITE_ACCESS if tier_allows(section) else ROLE_READ_ONLY
        app = block.get("app")
        if app:
            # A projected container: ``services.<key>`` is the projection's, so the
            # remedy names the keys profile.yml spells.
            kind = (section or {}).get("type") or "<type>"
            remedy = (
                f"Name the gateway in control_system.connector.{kind}.gateways.{role}.address, "
                f"set apps.{app}.services.{key}.network: host in profile.yml, or delete "
                f"apps.{app} from profile.yml to run without the application."
            )
        else:
            remedy = (
                f"Name the gateway in control_system.connector.<type>.gateways.{role}"
                ".address, deploy the machine it targets with its port, or set network: host "
                f"on {key}."
            )
        raise DeploymentPreconditionError(
            reason=(
                f"services.{key} drives the target from the compose bridge network, and the "
                "target speaks Channel Access, but no name server can be derived for it: the "
                "simulator or stand-in it names is not deployed, the stand-in has no port, or "
                "its gateway has no address."
            ),
            remedy=remedy,
        )
    return {"EPICS_CA_NAME_SERVERS": name_servers, "EPICS_CA_AUTO_ADDR_LIST": "NO"}


def _inject_project_metadata(config):
    """Add project tracking metadata for container labels.

    This function injects deployment metadata into the configuration that will
    be used as Docker labels in the rendered compose files. These labels enable
    tracking which project/agent owns each container.

    The project name is extracted via :func:`resolve_project_name` (explicit
    ``project_name`` > last component of ``project_root`` > ``unnamed-project``).

    It also injects the default image reference of every OSPREY-built service
    (:func:`resolve_image_defaults`), and defaults the dispatch worker's image
    to its entry — ``<project>:local`` until the registry or tag axis moves it,
    the tag ``osprey up`` builds from the project ``Dockerfile`` — unless the
    profile pinned an explicit ``services.dispatch_worker.image``, or the
    worker runs at a tier, whose render image it then runs. It injects the
    default reference of every pulled upstream image as ``upstream_images``
    (:func:`resolve_upstream_images`), moved onto ``images.base_registry`` when
    the deployment declares one. The
    event-dispatcher's own image is left to its template (it builds its tag via
    a compose ``build:`` block; the worker deliberately has none). It also injects
    the lane registry's second-lane keys (``bluesky_second_lane_keys``), so every
    template iterates the registered plan lanes rather than its own list.

    :param config: Configuration dictionary
    :type config: dict
    :return: Configuration with added osprey_labels section
    :rtype: dict
    """
    project_name = resolve_project_name(config)

    # Resolve the framework version service Dockerfiles pin their deps layer
    # to (`pip install osprey-framework==<version>`). Production builds pin the
    # running version — the deps install IS the shipped code. Dev builds (the
    # context's dev_mode, true only when a local wheel actually staged) pin the
    # BASE RELEASE the checkout descends from: the wheel overlays the code, so
    # the deps layer only needs the release lineage's dependency set — and a
    # cache-stable pin is what keeps every commit from re-resolving the world
    # in every image (an ARG consumed by the deps RUN busts that layer whenever
    # its value changes, and the running dev version changes per commit). It is
    # also more correct than what the per-commit bust bought: the dev pin could
    # never install (not on PyPI), so those layers fell back to *latest*, which
    # can sit AHEAD of the checkout's lineage. A production build from a
    # development checkout is still refused earlier and more clearly by
    # `_resolve_pip_spec`; see `get_image_pin_version` for the full rationale.
    from osprey.version import get_image_pin_version, is_prerelease

    osprey_version = get_image_pin_version(bool(config.get("dev_mode")))

    # The deployment repo this render belongs to. Resolved once, here, because
    # several separate things below are derived from it.
    repo_root = resolve_repo_root(config)

    # Create enhanced config with label metadata
    config_with_labels = config.copy()
    config_with_labels["osprey_labels"] = project_label_values(config)
    config_with_labels["osprey_version"] = osprey_version
    # The framework's floor on osprey-connectors names no pre-release, so pip
    # never picks a connectors pre-release for it unasked: under a beta pin the
    # service recipes take this as OSPREY_PIP_PRE=1 and resolve their deps
    # layer with --pre.
    config_with_labels["osprey_pip_pre"] = is_prerelease(osprey_version)
    # The VA image's tag and build args, which its compose fragment renders
    # (see osprey.deployment.engine_image). Derived from this render's own
    # facts: the pinned version above, the context's dev flag (true only when
    # a dev wheel staged) and the context's site build args.
    from osprey.deployment.engine_image import va_image_identity_from_config

    config_with_labels["va_image"] = va_image_identity_from_config(
        config,
        dev_wheel_staged=bool(config.get("dev_mode")),
        site_build_args=config.get("site_image_build_args") or {},
        osprey_version=osprey_version,
    )

    # Which env-chain files this deployment repo has, for the templates that
    # deliver them to a container. A service reads the chain through an
    # ``env_file:`` list, and compose hard-fails on an entry that is not there,
    # so the list can only name files that exist — which fixes chain membership
    # at RENDER time and is why the same probe is recorded for the deploy to
    # check against (:data:`ENV_CHAIN_MARKER_FILENAME`).
    #
    # Probed at the repo root, not in the working directory: the chain at that
    # single root is the deployment's whole env (TR-3), and a cwd probe answered
    # "no" for any invocation made from a subdirectory — silently dropping
    # provider auth from the worker.
    #
    # Three views of one probe, because templates need different ones: the
    # ordered list to emit an ``env_file:`` block from (lowest precedence first,
    # so the later entry wins, matching the ``--env-file`` order in
    # :func:`compose_env_file_args`), and a per-file flag to gate anything that
    # is about one specific member.
    chain_names = env_chain_names(repo_root)
    config_with_labels["osprey_env_chain"] = [f"./{name}" for name in chain_names]
    config_with_labels["osprey_env_shared_present"] = ENV_SHARED_FILENAME in chain_names
    config_with_labels["osprey_env_present"] = COMPOSE_ENV_FILENAME in chain_names

    # Bind-mount source for the Virtual Accelerator's scenario state directory,
    # derived here rather than hardcoded in the template: the mount must follow
    # whatever directory `osprey sim apply` actually writes, whether that moved
    # because the project relocated its agent-data root or because it set
    # `simulation.state_dir` outright. Resolved through the one shared helper so
    # writer and mount cannot disagree.
    #
    # Emitted relative to the REPO ROOT, because that is the compose project
    # directory every invocation now pins (see :func:`compose_base_cmd`), and
    # with an explicit ``./`` — a bind source that is neither absolute nor
    # dot-prefixed is not reliably read as a path by every runtime. A state dir
    # outside the repo has no relative spelling and is emitted absolute.
    # One source per simulator target, keyed by its service: each instance
    # has an active scenario set of its own, so each container is handed its
    # own directory at the one container path.
    from osprey.simulation.targets import SIMULATOR_SERVICES, target_state_dir
    from osprey_connectors.workspace import SIMULATOR_LOG_DIR_RELPATH, agent_data_base_dir

    state_sources: dict[str, str] = {}
    for target, service in SIMULATOR_SERVICES.items():
        state_dir = target_state_dir(config, repo_root, target).expanduser().absolute()
        try:
            relative_state_dir = state_dir.relative_to(repo_root)
        except ValueError:
            state_sources[service] = state_dir.as_posix()
        else:
            state_sources[service] = f"./{PurePosixPath(relative_state_dir)}"
    config_with_labels["osprey_state_mount_sources"] = state_sources

    # The agent-data root as the CONTAINER sees it, ABSOLUTE and complete —
    # rendered from the same ``agent_data.base_dir`` the container's own
    # config.yml declares. Templates that mount a workspace volume spell the
    # mount target through this rather than a literal, so a project that
    # relocates its agent-data root cannot end up with the volume mounted at one
    # path and the process writing at another.
    #
    # The join happens HERE rather than as `{{ project_dir }}/{{ base }}` in the
    # template, for the same reason it does in
    # ``web_terminals.render._container_agent_data_dir``: an absolute base_dir
    # names the same absolute path inside the container and must NOT be
    # re-anchored under the project directory, and a template concatenation
    # cannot make that distinction — it would mount the volume at
    # ``/app/<project>//data/...`` while the process wrote to ``/data/...``.
    #
    # Known limit, shared with the web-terminals sibling: a ``~``-relative
    # base_dir is anchored here like any other relative path, while the process
    # inside expands it against the container's HOME. Such a project's agent
    # data is misfiled rather than lost, and naming HOME here would duplicate a
    # value the image sets — the duplication this derivation exists to remove.
    container_project_dir = PurePosixPath(_CONTAINER_APP_ROOT) / project_name

    # The dispatch worker's in-container project, the one root every path the
    # worker writes or reads hangs from: ``OSPREY_PROJECT_DIR``, ``CONFIG_FILE``,
    # the agent-data volume, the audit root, the simulator-log and guarded-run
    # targets. A worker at a tier runs the tier's render as built — its image
    # bakes that render's project at ``/app/<p>-<tier>`` with its own
    # ``build/config.yml`` — so the root is the tier entry's, named by the same
    # resolution that names the tier image. Untiered, it is this deployment's
    # own project.
    #
    # Either way a staged ``config.yml`` overlays the image's
    # (``osprey_worker_stages_config``): like every container that drives the
    # target, the worker reads the login→tier map (``control_system.login_tiers``)
    # staged beside the render, never baked into it. Untiered, the staged file is the
    # root flatten plus the map (:func:`_stage_login_tiers`); at a tier, it is
    # the tier's container-rooted render plus the map, written by ``osprey
    # build`` once that render exists (the root flatten would carry the root's
    # posture, not the tier's — see :func:`_stages_runtime_config`).
    worker_tier = _dispatch_worker_tier_entry(config)
    worker_project_dir = (
        PurePosixPath(worker_tier["container_project_dir"])
        if worker_tier is not None
        else container_project_dir
    )
    config_with_labels["osprey_worker_project_dir"] = worker_project_dir.as_posix()
    # The root of a container that runs the project image; the worker's stays
    # the worker's.
    config_with_labels["osprey_container_project_dir"] = container_project_dir.as_posix()
    config_with_labels["osprey_worker_stages_config"] = True

    # Read by the worker template alone, so it is joined onto the worker's
    # project directly.
    agent_data_base = PurePosixPath(agent_data_base_dir(config))
    config_with_labels["osprey_container_agent_data_dir"] = (
        agent_data_base if agent_data_base.is_absolute() else worker_project_dir / agent_data_base
    ).as_posix()

    # The simulator's model-log directory as an agent container binds it: the
    # host's `var/simulator` at `<container repo root>/var/simulator`, the path
    # the in-process composite resolves from the config the container loads.
    # ``None`` when no simulated target is configured, which renders no mount.
    config_with_labels["osprey_simulator_log_mount"] = (
        {
            "source": repo_relative_mount_source(SIMULATOR_LOG_DIR_RELPATH),
            "target": (worker_project_dir / SIMULATOR_LOG_DIR_RELPATH).as_posix(),
        }
        if simulated_target_configured(config)
        else None
    )

    # The guarded-run root as an agent container binds it: the host's
    # `var/guarded_run` at `<container repo root>/var/guarded_run`, the path
    # `osprey_connectors.run_lock.guarded_run_dir` resolves from the config the container
    # loads. Every worker runs the agent, so every worker binds it.
    config_with_labels["osprey_guarded_run_mount"] = {
        "source": repo_relative_mount_source(guarded_run_relpath()),
        "target": (worker_project_dir / guarded_run_relpath()).as_posix(),
    }
    config_with_labels["osprey_container_guarded_run_dir"] = (
        container_project_dir / guarded_run_relpath()
    ).as_posix()
    # The same root under a service image's project, where each lane's
    # queueserver binds it: a Bluesky plan takes its target's lock there.
    config_with_labels["osprey_service_container_guarded_run_dir"] = (
        PurePosixPath(_CONTAINER_PROJECT_ROOT) / guarded_run_relpath()
    ).as_posix()

    # The control-identity step, in the values a template needs: the fixed
    # container directory the staged script and its closure are bound at (the
    # directory `_stage_control_identity_module` puts in the build context), the
    # script's path inside it, and the identity each bluesky lane runs as. All
    # come from the modules that own them, so a template never spells a path or
    # an identity of its own. Injected unconditionally, like every other derived
    # key here.
    config_with_labels["control_identity_container_path"] = CONTROL_IDENTITY_CONTAINER_PATH
    config_with_labels["control_identity_container_dir"] = CONTROL_IDENTITY_CONTAINER_DIR
    config_with_labels["lane_control_identities"] = {
        lane: lane_control_identity(lane) for lane in LANE_KEYS
    }
    config_with_labels["optimizer_control_identity"] = OPTIMIZER_CONTROL_IDENTITY

    # The spool and state zones, in two spellings:
    # the HOST-side bind source, and the container-side root for a project
    # image (`container`), a dispatch worker (`worker`), a service image
    # (`service_container`) and a bridge, whose image runs from `/app` with no
    # project of its own (`bridge`). Each container appends its own identity
    # to both ends, binds only that directory, and is told the container end
    # in `OSPREY_SPOOL_DIR` / `OSPREY_STATE_DIR`, so the path it is mounted at
    # and the path its writer resolves cannot be spelled apart. The state
    # zone's source is `osprey_state_zone_mount_source`: the simulator's
    # scenario directories already hold `osprey_state_mount_sources`.
    from osprey.utils.workspace import SPOOL_DIR_RELPATH, STATE_DIR_RELPATH

    for zone, relpath, source_key in (
        ("spool", SPOOL_DIR_RELPATH, "osprey_spool_mount_source"),
        ("state", STATE_DIR_RELPATH, "osprey_state_zone_mount_source"),
    ):
        config_with_labels[source_key] = repo_relative_mount_source(relpath)
        config_with_labels[f"osprey_container_{zone}_dir"] = (
            container_project_dir / relpath
        ).as_posix()
        config_with_labels[f"osprey_worker_{zone}_dir"] = (worker_project_dir / relpath).as_posix()
        config_with_labels[f"osprey_service_container_{zone}_dir"] = (
            PurePosixPath(_CONTAINER_PROJECT_ROOT) / relpath
        ).as_posix()
        config_with_labels[f"osprey_bridge_{zone}_dir"] = (
            PurePosixPath(_CONTAINER_APP_ROOT) / relpath
        ).as_posix()

    # Each projected application container's declared state directory, as the
    # per-service fact its runtime template binds (:func:`app_state_mounts`).
    # Copy-on-write, so the shared input config is never mutated.
    state_mounts = app_state_mounts(config_with_labels, container_project_dir)
    if state_mounts:
        services = dict(config_with_labels["services"])
        for key, mounts in state_mounts.items():
            services[key] = {**services[key], "state_mounts": mounts}
        config_with_labels["services"] = services

    # The control-context TREE, in the two spellings a compose template needs:
    # the HOST-side bind source — the ``control_target/`` root under whatever
    # agent-data root this project configured — and the fixed container path
    # the read-only bind lands on (:data:`_CONTAINER_CONTROL_TREE_DIR`).
    #
    # A reader container binds the WHOLE tree rather than one identity's
    # subdirectory, unlike the spool and state zones above: it does not know at render time
    # which identity will own the write it has to judge — the owner arrives with
    # the request — so narrowing the mount per identity would mean a tree that
    # answers for nobody. Read-only for the same reason the mount exists: the
    # record is the terminal's to write and this container's only to read.
    #
    # The directory name comes from the writer's own constant rather than a
    # literal here, so the directory a terminal writes its record into and the
    # directory a reader is mounted at cannot be spelled apart. Anchored on the
    # agent-data root for the same reason: a project that relocated
    # ``agent_data.base_dir`` moved the tree with it.
    #
    # Injected unconditionally, like every other derived key here. WHETHER a
    # service mounts the tree is the template's decision — a lane with writes
    # disabled has no owned write to judge and renders no mount — and a template
    # that never names these keys is unaffected.
    from osprey_connectors.posture_store import STATE_DIR_NAME

    config_with_labels["osprey_control_tree_mount_source"] = repo_relative_mount_source(
        (agent_data_base / STATE_DIR_NAME).as_posix(), repo_root
    )
    config_with_labels["osprey_container_control_tree_dir"] = _CONTAINER_CONTROL_TREE_DIR

    # The holders' write ledger, in the same two spellings: the HOST source a
    # program container binds read-write — ``var/write_ledger``, provisioned
    # setgid + group-writable by :func:`ensure_write_ledger_dirs` — and the
    # container path it is named by (``OSPREY_WRITE_LEDGER_DIR``). Whether a
    # service binds it is its template's decision: the optimizer does whenever
    # it binds the tree, because a tree-bound writer with no ledger directory
    # has every write refused.
    config_with_labels["write_ledger_mount_source"] = repo_relative_mount_source(
        write_ledger_relpath()
    )
    config_with_labels["write_ledger_container_dir"] = WRITE_LEDGER_CONTAINER_DIR
    from osprey_connectors.write_authorization import LEDGER_DIR_ENV_VAR

    config_with_labels["write_ledger_env"] = LEDGER_DIR_ENV_VAR
    # The holders' requests alone, in the same two spellings plus the variable
    # that names them: what a Bluesky bridge reads READ-ONLY to tell its queue
    # that the running plan waits for a person's approval.
    from osprey_connectors.write_authorization import REQUESTS_DIR_ENV_VAR

    config_with_labels["write_requests_mount_source"] = repo_relative_mount_source(
        write_requests_relpath()
    )
    config_with_labels["write_requests_container_dir"] = WRITE_REQUESTS_CONTAINER_DIR
    config_with_labels["write_requests_env"] = REQUESTS_DIR_ENV_VAR

    # ARIEL's markdown mirror, in the same two spellings and for the same
    # reason as the spool and state zones above: the HOST bind source compose resolves
    # against the pinned project directory, and the CONTAINER target the
    # exporter inside actually writes to. A template that mounts the mirror
    # into a service consumes both and makes no path decision of its own, so
    # the directory the exporter fills and the directory the mount covers are
    # provably the one configured string.
    #
    # Read through :func:`configured_ariel_mirror_path` — the one reader the
    # qmd sidecar's corpus list, the provisioned host directory and the
    # web-terminal overlay's per-user mount all share, ``settings`` winning
    # over the module block exactly as ARIEL's own loader merges them. Both
    # keys are ``None`` when that reader is: a disabled export writes nothing,
    # and an enabled one with no path is a config error the exporter itself
    # refuses at runtime. ``None`` rather than an empty string because a
    # template gates the whole mount on the key's truthiness, and an empty
    # source renders a bind that resolves to nothing instead of no bind.
    #
    # An absolute value is operator-owned and names a directory outside the
    # repo: the source spells it repo-relative only when it actually sits
    # inside this repo (so the rendered file survives the repo being moved),
    # and the target is never re-anchored under the project directory — the
    # exporter inside resolves an absolute path to itself, so re-anchoring
    # would mount the bind where nothing writes. Same rule, same reason, as
    # ``osprey_container_agent_data_dir`` above and
    # ``web_terminals.render._container_mirror_dir``.
    #
    # No gid is injected here. Ownership of the shared mirror directory is the
    # web-terminal overlay's concern, resolved there against the host
    # directory; a second spelling of it in this context would be a value no
    # base-compose template reads.
    #
    # Known limit, shared with both siblings: a ``~``-relative path is anchored
    # on the container side like any other relative path, while the host source
    # expands it against this user's home. Such a deployment's mirror is
    # misfiled rather than lost, and naming HOME here would duplicate a value
    # the image sets.
    ariel_mirror_path = configured_ariel_mirror_path(config)
    if ariel_mirror_path is None:
        config_with_labels["osprey_ariel_mirror_source"] = None
        config_with_labels["osprey_container_ariel_mirror_dir"] = None
    else:
        mirror_base = PurePosixPath(ariel_mirror_path)
        config_with_labels["osprey_ariel_mirror_source"] = repo_relative_mount_source(
            ariel_mirror_path, repo_root
        )
        config_with_labels["osprey_container_ariel_mirror_dir"] = (
            mirror_base if mirror_base.is_absolute() else container_project_dir / mirror_base
        ).as_posix()

    # The qmd sidecar's resolved settings and its corpus list, derived here for
    # the same reason ``osprey_state_mount_sources`` is: a mount source has to
    # follow whatever the config actually points at, and the sidecar's two
    # rendered artifacts — the compose fragment's read-only corpus mounts and
    # index.yml's collections — must be generated from ONE list or they drift
    # into a mount with no collection (indexes nothing) or a collection with no
    # mount (an empty directory). Injected unconditionally, like every other
    # derived key here; templates that do not name it are unaffected.
    config_with_labels["osprey_qmd"] = _resolve_qmd_render_context(config, repo_root)
    # Where a container on the host network reaches a store this deployment
    # publishes: the interface `deployment.bind_address` names, or loopback for
    # a wildcard. One derivation for every template that sets such an address.
    config_with_labels["osprey_host_dial_address"] = _host_dial_address(config)

    # Each projected application container's declared corpora, as the
    # per-service fact its runtime template binds (:func:`app_corpus_mounts`),
    # from the one corpus list and the one host address derived just above.
    # Copy-on-write, as for ``state_mounts``.
    corpus_mounts = app_corpus_mounts(
        config_with_labels,
        config_with_labels["osprey_qmd"]["corpora"],
        config_with_labels["osprey_host_dial_address"],
    )
    if corpus_mounts:
        services = dict(config_with_labels["services"])
        for key, mounts in corpus_mounts.items():
            services[key] = {**services[key], "corpus_mounts": mounts}
        config_with_labels["services"] = services

    # The archive service's sources — the volumes it reads, derived from the
    # same roster, worker and lane inputs their owner templates render from —
    # and its two binds. Injected unconditionally, like every derived key here.
    config_with_labels["osprey_archive"] = _resolve_archive_render_context(config)
    # The ARIEL store's connection limit, sized to the agents that reach it.
    config_with_labels["osprey_postgres"] = _resolve_postgres_render_context(config)
    # agent-record's transcript roots, its spool and record binds, its
    # credential files and its loopback port. Every deployment renders it.
    config_with_labels["osprey_agent_record"] = _resolve_agent_record_render_context(config)
    # How a bridge reaches the record's API and which login it presents.
    config_with_labels.update(
        _agent_record_source_keys(config_with_labels["osprey_agent_record"]["port"])
    )
    # The history page's ports, retention and origin, and the URL the
    # dispatch dashboard links a run to (empty when the page is not deployed,
    # which renders no link).
    history_context = _resolve_history_render_context(config)
    config_with_labels["osprey_history"] = history_context
    config_with_labels["osprey_history_url"] = history_context["url"]

    # Every host port this deployment publishes, keyed by slot name
    # (:func:`osprey.port_layout.layout_ports`) — so a template line spells
    # ``osprey_ports.<slot>`` instead of a literal or a re-derivation of the
    # offset table. Derived from the base THIS config resolved
    # (:func:`resolve_port_base`), never from the layout module's own default,
    # so a project that sets ``deployment.port_base`` gets a compose file whose
    # published ports actually match it.
    config_with_labels["osprey_ports"] = layout_ports(resolve_port_base(config))

    # Every target-named plan lane a deployment can render, in render order,
    # taken from the lane registry so a template spells no lane key. Injected
    # unconditionally, like every derived key here; each template gates each key
    # on ``deployed_services``.
    config_with_labels["bluesky_second_lane_keys"] = list(SECOND_LANE_KEYS.values())

    # What each OSPREY-built service falls back to when nothing named its image,
    # with the registry and tag axes already applied
    # (:func:`resolve_image_defaults`). Injected as one mapping so every image
    # line reads a value rather than restating how a name is built, and so a
    # stack cannot end up half on the registry and half on ``:local``.
    config_with_labels["osprey_images"] = image_defaults = resolve_image_defaults(config)

    # The default reference of each pulled upstream image, already moved onto
    # the site's Docker Hub mirror when one is declared
    # (:func:`resolve_upstream_images`). A template's own image override still
    # names its image outright.
    config_with_labels["upstream_images"] = resolve_upstream_images(config)

    # Default the dispatch worker's image to the project image that
    # ``osprey up`` builds. The worker compose template renders
    # ``${OSPREY_WORKER_IMAGE:-{{ services.dispatch_worker.image
    # | default(osprey_images.worker) }}}`` — the template-level fallback is
    # this same value, so this setdefault and the template agree even when it
    # cannot fire (e.g. a null ``dispatch_worker:`` key), axes set or not.
    # ``setdefault`` honors a profile that pinned its own image. Copy the
    # nested dicts we touch so the shared input config is never mutated (the
    # top-level copy() above is shallow).
    #
    # A worker running at a tier (``services.dispatch_worker.tier``) runs that
    # tier's render instead, named by the same function that names every render
    # image (:func:`~osprey.deployment.web_terminals.render_images.dispatch_worker_tier_image`,
    # which refuses a pin naming another image).
    services = config_with_labels.get("services")
    if isinstance(services, dict) and isinstance(services.get("dispatch_worker"), dict):
        from osprey.deployment.web_terminals.render_images import dispatch_worker_tier_image

        tier_image = dispatch_worker_tier_image(config_with_labels, {})
        services = dict(services)
        worker_cfg = dict(services["dispatch_worker"])
        if tier_image is not None:
            worker_cfg["image"] = tier_image
        else:
            worker_cfg.setdefault("image", image_defaults["worker"])
        services["dispatch_worker"] = worker_cfg
        config_with_labels["services"] = services

    # The write posture of every service that drives the target, resolved here
    # because a template cannot (:func:`drives_target_write_posture`). Same
    # copy-on-write as the worker image above, so the shared input config is
    # never mutated.
    services = config_with_labels.get("services")
    if isinstance(services, dict):
        posture = drives_target_write_posture(services, config_with_labels.get("control_system"))
        if posture:
            services = dict(services)
            for key, armed in posture.items():
                services[key] = {**services[key], "writes_enabled": armed}
            config_with_labels["services"] = services

    # What the app_runtime template's drives_target and reads_target sections
    # read beside that posture, for a deployed service declaring the role on its
    # own block (a bundled template addresses its own machine and sets its own
    # grace period).
    if isinstance(services, dict):
        deployed = [str(name) for name in config_with_labels.get("deployed_services") or []]
        services = dict(services)
        for key, block in services.items():
            if key not in deployed or not isinstance(block, Mapping):
                continue
            drives = block.get(SERVICE_ROLE_DRIVES_TARGET) is True
            if not drives and block.get(SERVICE_ROLE_READS_TARGET) is not True:
                continue
            facts: dict[str, object] = {}
            if drives:
                facts["stop_grace_period"] = _drives_target_stop_grace_period(
                    config_with_labels.get("control_system")
                )
            ca_env = _target_ca_env(config_with_labels, key, block, required=drives)
            if ca_env is not None:
                facts["ca_env"] = ca_env
            services[key] = {**block, **facts}
        config_with_labels["services"] = services

        # The render's ``service`` is ``services.<service_key>``, so it reads
        # every per-service fact set above and not the block as it came in.
        if config_with_labels.get("service_key") in services and "service" in config_with_labels:
            config_with_labels["service"] = services[config_with_labels["service_key"]]

    _refuse_protected_app_mounts(config_with_labels)

    # The simulated facility's tick period, resolved through the one function the
    # in-process simulator and the build's profile check call, so every surface
    # serving the composite ticks at the period the config states. Rendered as
    # a value rather than a ``${...}`` passthrough: the config is the only
    # source of the tick. The fast period of the composite's timed passes
    # travels the same way.
    from osprey_connectors.simulation import resolve_fast_tick_s, resolve_tick_s

    config_with_labels["va_tick_s"] = resolve_tick_s(config)
    config_with_labels["va_fast_tick_s"] = resolve_fast_tick_s(config)

    # Where each Virtual Accelerator instance appends its model logs on the
    # host, keyed by instance. Instance 1 writes the deployment's simulator log
    # directory, the stand-in a subdirectory of it, so a record's directory
    # names the machine that wrote it. Both are provisioned host-side by
    # :func:`ensure_simulator_log_dirs` before compose runs.
    config_with_labels["osprey_simulator_log_sources"] = simulator_log_mount_sources()

    # The settings-change request store, in its two spellings: the host bind
    # source and where a container sees it. The change-proposals service binds
    # the whole store read-only; it never writes a request or a decision.
    config_with_labels["settings_changes_mount_source"] = repo_relative_mount_source(
        settings_changes_relpath()
    )
    config_with_labels["settings_changes_container_dir"] = SETTINGS_CHANGES_CONTAINER_DIR

    # The live-switch store, in the same two spellings. The live-switches
    # service binds the whole store read-write: it is the store's one writer.
    config_with_labels["live_switches_mount_source"] = repo_relative_mount_source(
        live_switches_relpath()
    )
    config_with_labels["live_switches_container_dir"] = LIVE_SWITCHES_CONTAINER_DIR

    return config_with_labels


_PANEL_GRANT_NAMES: Mapping[str, str] = {
    "_panel_grant.j2": "the panel grant's environment macro, imported",
    "panel_grant.credentials": (
        "`[{var, source, owner, required}]`: each variable the panel's gate accepts, the "
        "deploy variable it reads (no default when `required`), whose it is; `[]` on every "
        "render but the panel's service"
    ),
}

#: The names an application's ``image:`` fragment may read: name -> what it holds.
#: :func:`render_template` renders such a fragment from exactly these, strictly,
#: so an unlisted name fails the render. A dotted name is that leaf and no other
#: key of its parent. The grant's shape is
#: :class:`osprey.deployment.web_terminals.roster.PanelGrant`. No guarded-run,
#: limits or identity name is here: such a fragment may not mount them
#: (:func:`_refuse_fragment_document`).
FRAGMENT_CONTEXT: Mapping[str, str] = {
    "_network_axis.j2": "the service network axis macros, imported",
    "_env_axis.j2": "the service env passthrough axis macro, imported",
    "osprey_env_chain": "the deployment's env files, in `env_file:` order",
    "osprey_labels": "the project's container label values, `project_name` among them",
    "deployed_services": "the deployment's service keys",
    "deployment.bind_address": "the deployment's interface, loopback when unset",
    "dev_mode": "whether a dev wheel landed in this build context",
    "site_image_build_args": "the site's build args for this build context",
    "service_key": "the `services/<k>` directory basename and config-block key `<k>`",
    "service": (
        "the `services.<k>` block: `app`, the owning application; `image`; `port`; "
        "`config_file`, the rendered `apps.<name>.config` (build-relative; a fragment "
        "binds it as `./build/…`); the `network` and `env` axes"
    ),
    **_PANEL_GRANT_NAMES,
    "system.timezone": "the deployment's timezone",
    "control_system.connector.epics.gateways.read_only.address": "the read gateway's address",
    "control_system.connector.epics.gateways.read_only.port": "the read gateway's port",
}

#: The stated schema of an application's ``image:`` fragment, the top-level keys
#: of its rendered compose document: :func:`_refuse_fragment_document` refuses any
#: other by name. A ``volumes.<name>`` further sets no ``driver`` or ``driver_opts``.
FRAGMENT_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "services",
    "volumes",
    "networks",
)

#: The migration a refused top-level key's remedy names: key -> one sentence.
_TOP_LEVEL_KEY_MIGRATIONS: Mapping[str, str] = dict.fromkeys(
    ("configs", "secrets"),
    "A file a container needs is a bind stated on the service's volumes: (./build/... for a "
    "file the build wrote), judged by the protected-path rule; a per-deploy value goes through "
    "the service's env axis in the profile.",
)

#: The keys a compose service of such a fragment may carry. ``network_mode`` is
#: only ever ``host``, and only when the service's network axis asked for it.
FRAGMENT_SERVICE_KEYS: tuple[str, ...] = (
    "image",
    "container_name",
    "build",
    "env_file",
    "environment",
    "ports",
    "volumes",
    "networks",
    "network_mode",
    "command",
    "entrypoint",
    "working_dir",
    "user",
    "labels",
    "restart",
    "depends_on",
    "healthcheck",
    "stop_grace_period",
)

#: The ``type`` a long-form ``volumes:`` entry of such a compose service states,
#: spelled literally: a variable has no value at render time. Only ``bind``
#: reaches a host path.
FRAGMENT_VOLUME_TYPES: tuple[str, ...] = ("bind", "volume", "tmpfs")

#: The keys a ``build:`` mapping of such a compose service may carry.
FRAGMENT_BUILD_KEYS: tuple[str, ...] = (
    "context",
    "dockerfile",
    "args",
    "target",
    "additional_contexts",
)

#: The names only the bundled ``app_runtime`` template reads, under the lenient
#: bundled context: name -> what it holds.
APP_RUNTIME_CONTEXT: Mapping[str, str] = {
    "_network_axis.j2": "the service network axis macros, imported",
    "_env_axis.j2": "the service env passthrough axis macro, imported",
    "service_key": "the `services/<k>` directory basename and config-block key `<k>`",
    "service": (
        "the `services.<k>` block: `app`, `command`, `image`, `config_file`, "
        "`audit_identity`, `drives_target`, `reads_target`, `port`, `health`, "
        "`launch_token_env`, `network`, `env`, `mounts`"
    ),
    **_PANEL_GRANT_NAMES,
    "osprey_images.worker": "the project image",
    "osprey_labels.project_name": "the project name",
    "osprey_container_spool_dir": "the spool zone inside the container",
    "osprey_spool_mount_source": "the spool zone's host bind source",
    "system.timezone": "the deployment's timezone",
    "control_identity_staged": "whether the control-identity directory landed in this context",
    "osprey_control_tree_mount_source": "the control tree's host bind source",
    "osprey_container_control_tree_dir": "the control tree inside the container",
    "osprey_guarded_run_mount": (
        "the guarded-run directory's host bind `source` (its `target` is the worker's)"
    ),
    "osprey_container_project_dir": (
        "the project image's own root inside the container, `/app/<project>`"
    ),
    "osprey_container_guarded_run_dir": "the guarded-run directory inside the project image",
    "services.<k>.state_mounts": "the declared state directories, `[{source, target}]`",
    "services.<k>.corpus_mounts": (
        "the declared qmd corpora, `[{name, source, target, url_env, url}]`"
    ),
    "services.<k>.stop_grace_period": "the grace compose gives the container to stop",
    "services.<k>.ca_env": "the Channel Access addressing block",
}


def _is_projected_fragment(config):
    """Whether *config* renders an application's ``image:`` fragment.

    The projection sets ``app`` on every block it writes and ``image`` only for
    an ``image:`` container; the bundled ``app_runtime`` render has no ``image``.

    :param config: The render context
    :type config: dict
    :rtype: bool
    """
    service = config.get("service")
    return isinstance(service, Mapping) and bool(service.get("app") and service.get("image"))


def _fragment_context(config):
    """The context of a projected fragment: :data:`FRAGMENT_CONTEXT`, read off *config*.

    Every parent of a dotted name exists, so a missing leaf is one undefined
    name a fragment can default rather than a broken chain.

    :param config: The full render context
    :type config: dict
    :return: Only the listed names
    :rtype: dict
    """
    context: dict[str, Any] = {}
    for name in FRAGMENT_CONTEXT:
        if name.endswith(".j2"):
            continue
        *parents, leaf = name.split(".")
        target, source = context, config
        for parent in parents:
            target = target.setdefault(parent, {})
            source = source.get(parent) if isinstance(source, Mapping) else None
        if isinstance(source, Mapping) and leaf in source:
            target[leaf] = source[leaf]
    context["deployment"]["bind_address"] = resolve_bind_address(config)
    return context


def _render_fragment(template, template_path, config):
    """Render a projected fragment from :data:`FRAGMENT_CONTEXT`, refusing any other name.

    :param template: The template, from a strict environment
    :type template: jinja2.Template
    :param template_path: Its path, for the refusal
    :type template_path: str
    :param config: The full render context
    :type config: dict
    :return: The rendered text
    :rtype: str
    :raises DeploymentPreconditionError: The fragment read an unlisted name
    """
    try:
        return template.render(_fragment_context(config))
    except UndefinedError as e:
        raise DeploymentPreconditionError(
            reason=(
                f"The application fragment of service {config['service_key']} "
                f"({template_path}) read a name outside the fragment context: {e}"
            ),
            remedy=(
                "Read only the names osprey.deployment.compose_generator.FRAGMENT_CONTEXT "
                "lists, or set the value through the service's env axis in the profile."
            ),
        ) from e


def _yaml_key_present(document, key):
    """Whether a mapping anywhere in *document* carries *key*."""
    if isinstance(document, Mapping):
        return key in document or any(_yaml_key_present(v, key) for v in document.values())
    if isinstance(document, list):
        return any(_yaml_key_present(v, key) for v in document)
    return False


def _interpolates(spelling):
    """Whether compose substitutes a variable in *spelling*; ``$$`` is a literal ``$``.

    :param spelling: A value of a rendered compose document
    :rtype: bool
    """
    return "$" in str(spelling).replace("$$", "")


def _compose_fields(spelling):
    """Split a compose short form at its colons, leaving those inside ``${…}`` alone.

    :param spelling: A short-form volume or port entry
    :type spelling: str
    :return: The fields as spelled, or ``None`` when a ``${`` is never closed
    :rtype: list[str] or None
    """
    fields = [""]
    depth = 0
    for piece in re.findall(r"\$\$|\$\{|.", spelling, re.DOTALL):
        if piece == ":" and not depth:
            fields.append("")
            continue
        if piece == "${":
            depth += 1
        elif piece == "}" and depth:
            depth -= 1
        fields[-1] += piece
    return None if depth else fields


def _bind_sources(compose_service):
    """The host paths a rendered compose service may bind, as spelled.

    Compose interpolates before it parses, so an entry whose first field holds a
    variable may be a bind whatever it looks like now. A long form binds when its
    stated type is ``bind``. Otherwise a short-form entry binds a path when it has a
    target and its source starts ``.``, ``/`` or ``~``; anything else names a
    volume.

    :param compose_service: One entry of a rendered ``services:``
    :type compose_service: dict
    :rtype: collections.abc.Iterator[str]
    """
    for volume in compose_service.get("volumes") or []:
        if isinstance(volume, Mapping):
            if volume.get("type") == "bind" and volume.get("source"):
                yield str(volume["source"])
        elif isinstance(volume, str):
            fields = _compose_fields(volume)
            if fields is None:
                yield volume
                continue
            source, *target = fields
            if _interpolates(source) or (target and source.startswith((".", "/", "~"))):
                yield source


def _fragment_mapping(value, where, key):
    """*value* as a mapping, absent being empty, or a refusal naming *where*.

    :param value: A section of a rendered compose document
    :param where: Its key path
    :type where: str
    :param key: The application service
    :type key: str
    :rtype: collections.abc.Mapping
    :raises DeploymentPreconditionError: *value* is neither
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise DeploymentPreconditionError(
            reason=f"The application fragment of service {key} renders {where} as a "
            f"{type(value).__name__}, not a mapping.",
            remedy=f"Render {where} as compose defines it.",
        )
    return value


def _refuse_unstated_keys(section, stated, where, prefix="", migrations=None):
    """Refuse the first key of *section* its stated schema does not hold.

    :param section: A mapping of a rendered compose document
    :type section: collections.abc.Mapping
    :param stated: What it may carry
    :type stated: tuple[str, ...]
    :param where: Its position, for the refusal
    :type where: str
    :param prefix: The key path to *section* inside *where*
    :type prefix: str
    :param migrations: What to do instead of a refused key, by key
    :type migrations: collections.abc.Mapping[str, str] | None
    :raises DeploymentPreconditionError: It carries another key
    """
    for field in section:
        if field not in stated:
            migration = (migrations or {}).get(field)
            instead = f" {migration}" if migration else ""
            raise DeploymentPreconditionError(
                reason=(
                    f"{where} renders {prefix}{field}:, which is not a key an application "
                    "fragment may carry."
                ),
                remedy=f"Remove it.{instead} The keys stated here are: {', '.join(stated)}.",
            )


def _refuse_fragment_sections(document, key):
    """Refuse a rendered document's top-level keys, volume drivers and host networks.

    A volume's ``driver`` and ``driver_opts`` can split across fragments and
    combine only at merge, after each was judged alone, so a fragment sets
    neither. A service that joins a network named ``host`` or of the ``host``
    driver shares the host's network with no ``network_mode`` to read, and a name
    or driver spelled with a variable may be that.

    :param document: The rendered compose document
    :type document: dict
    :param key: The application service
    :type key: str
    :raises DeploymentPreconditionError: A rule is broken, or a section is malformed
    """
    _refuse_unstated_keys(
        document,
        FRAGMENT_TOP_LEVEL_KEYS,
        f"The application fragment of service {key}",
        migrations=_TOP_LEVEL_KEY_MIGRATIONS,
    )
    for name, volume in _fragment_mapping(document.get("volumes"), "volumes", key).items():
        where = f"volumes.{name}"
        for field in ("driver", "driver_opts"):
            if field in _fragment_mapping(volume, where, key):
                raise DeploymentPreconditionError(
                    reason=(
                        f"{where}.{field} of application service {key} is refused: another "
                        "fragment's could complete it at merge, into a bind of the guarded-run, "
                        "limits or identity paths."
                    ),
                    remedy="Remove it: an application fragment's volume uses the default driver.",
                )
    for name, network in _fragment_mapping(document.get("networks"), "networks", key).items():
        where = f"networks.{name}"
        network = _fragment_mapping(network, where, key)
        external = network.get("external")
        spellings = (
            network.get("name"),
            network.get("driver"),
            external.get("name") if isinstance(external, Mapping) else None,
        )
        if any(spelling == "host" or _interpolates(spelling or "") for spelling in spellings):
            raise DeploymentPreconditionError(
                reason=f"{where} of application service {key} may be the host's network.",
                remedy=f"Set network: host on apps.<name>.services.{key} instead.",
            )


def _refuse_service_schema(compose_service, where, config):
    """Refuse a rendered service's keys and volume types outside the stated schema.

    Host networking the service's network axis did not ask for refuses too.

    :param compose_service: One well-formed entry of a rendered ``services:``
    :type compose_service: dict
    :param where: The service, for the refusal
    :type where: str
    :param config: The full render context
    :type config: dict
    :raises DeploymentPreconditionError: A rule is broken
    """
    _refuse_unstated_keys(compose_service, FRAGMENT_SERVICE_KEYS, where)
    for volume in compose_service.get("volumes") or []:
        if isinstance(volume, Mapping) and volume.get("type") not in FRAGMENT_VOLUME_TYPES:
            kind = volume.get("type")
            stated = "states no type" if kind is None else f"is of type {kind}"
            raise DeploymentPreconditionError(
                reason=f"{where} renders a long-form volume that {stated}.",
                remedy=(
                    f"State its type as one of {', '.join(FRAGMENT_VOLUME_TYPES)}, spelled "
                    "literally."
                ),
            )
    build = compose_service.get("build")
    if isinstance(build, Mapping):
        _refuse_unstated_keys(build, FRAGMENT_BUILD_KEYS, where, "build.")
    if "network_mode" not in compose_service:
        return
    mode = compose_service["network_mode"]
    if mode != "host" or config["service"].get("network") != "host":
        raise DeploymentPreconditionError(
            reason=(
                f"{where} renders network_mode: {mode}, which the service's network axis did "
                "not ask for."
            ),
            remedy=(
                "Remove it. A service on the host's network sets network: host on "
                f"apps.<name>.services.{config['service_key']}."
            ),
        )


def _service_well_formed(compose_service):
    """Whether a rendered service has the shapes the rendered-service rules read.

    :param compose_service: One entry of a rendered ``services:``
    :rtype: bool
    """
    if not isinstance(compose_service, Mapping):
        return False
    build = compose_service.get("build")
    contexts = build.get("additional_contexts") if isinstance(build, Mapping) else None
    env_file = compose_service.get("env_file")
    return (
        all(isinstance(compose_service.get(field) or [], list) for field in ("volumes", "ports"))
        and isinstance(build, str | Mapping | None)
        and isinstance(contexts, list | Mapping | None)
        and isinstance(env_file, str | list | Mapping | None)
        and all(
            isinstance(entry, str) or (isinstance(entry, Mapping) and entry.get("path"))
            for entry in (env_file if isinstance(env_file, list) else [])
        )
        and (not isinstance(env_file, Mapping) or bool(env_file.get("path")))
    )


def _build_paths(compose_service):
    """The host paths a rendered service's ``build:`` reaches, with their key paths.

    A ``build:`` mapping with no ``context`` builds from the compose project
    directory, as ``.`` does. A ``docker-image://`` or URL context names no local
    path, and read as one it exposes nothing.
    Its ``dockerfile`` resolves against its context.

    :param compose_service: One well-formed entry of a rendered ``services:``
    :type compose_service: dict
    :rtype: collections.abc.Iterator[tuple[str, str]]
    """
    build = compose_service.get("build")
    if build is None:
        return
    if isinstance(build, str):
        yield "build", build
        return
    context = str(build.get("context") or ".")
    yield "build.context", context
    if build.get("dockerfile"):
        yield "build.dockerfile", os.path.join(context, str(build["dockerfile"]))
    contexts = build.get("additional_contexts") or {}
    if isinstance(contexts, Mapping):
        for name, path in contexts.items():
            yield f"build.additional_contexts.{name}", str(path)
    else:
        for entry in contexts:
            name, _, path = str(entry).partition("=")
            yield f"build.additional_contexts.{name}", path


def _env_file_paths(compose_service):
    """The host files a rendered service's ``env_file:`` reads, as spelled.

    :param compose_service: One well-formed entry of a rendered ``services:``
    :type compose_service: dict
    :rtype: collections.abc.Iterator[str]
    """
    env_file = compose_service.get("env_file")
    if env_file is None:
        return
    for entry in env_file if isinstance(env_file, list) else [env_file]:
        yield str(entry["path"] if isinstance(entry, Mapping) else entry)


def _protected_mount(source, config):
    """What protected path a bind *source* exposes, in words, or ``None``.

    A source exposes a path by being it, being inside it or holding it. Sources
    are compared as host paths, so no spelling of the same directory differs.

    :param source: The bind source, resolved against the repo root as compose does
    :type source: str
    :param config: The full render context
    :type config: dict
    :rtype: str or None
    """
    repo_root = os.path.realpath(resolve_repo_root(config))

    def host_path(path):
        return os.path.realpath(os.path.join(repo_root, os.path.expanduser(path)))

    host = host_path(source)
    protected = [
        ("the guarded-run lock directory", config["osprey_guarded_run_mount"]["source"]),
        ("the control-context tree", config["osprey_control_tree_mount_source"]),
    ]
    # Absent when the tier arms no limits-checked target: nothing to expose.
    limits = (config.get("limits_mount") or {}).get("source")
    if limits:
        protected.append(("the limits file", limits))
    build_dir = config.get("deployed_build_dir") or config.get("build_dir") or "./build"
    for other, block in (config.get("services") or {}).items():
        if service_role(config, other, SERVICE_ROLE_CONTROL_IDENTITY):
            context = block.get("path") if isinstance(block, Mapping) else None
            protected.append(
                (
                    "the control-identity directory",
                    os.path.join(
                        str(build_dir),
                        str(context or f"./{SERVICES_DIR}/{other}"),
                        CONTROL_IDENTITY_DIRNAME,
                    ),
                )
            )
    for words, path in protected:
        resolved = host_path(path)
        if os.path.commonpath([host, resolved]) in (host, resolved):
            return words
    if (
        os.path.commonpath([host, repo_root]) == repo_root
        and CONTROL_IDENTITY_DIRNAME in Path(host).relative_to(repo_root).parts
    ):
        return "the control-identity directory"
    return None


def _refuse_protected_app_mounts(config):
    """Refuse a deployment's ``mounts`` on an application container that expose a protected path.

    ``apps.<name>.services.<key>.mounts`` binds host paths read-only into a
    ``runtime: osprey`` container, and ``services.server_fleet.mounts`` into the
    server fleet service. Read-only still shows what is there, so a
    source that is, is inside or holds a path :func:`_protected_mount` names is
    refused, as it is for an ``image:`` fragment's binds.

    :param config: The render context, with the protected paths already injected
    :type config: dict
    :raises DeploymentPreconditionError: A mount exposes a protected path
    """
    services = config.get("services")
    if not isinstance(services, Mapping):
        return
    for key, block in services.items():
        if not isinstance(block, Mapping) or not block.get("mounts"):
            continue
        axis = (
            f"apps.{block['app']}.services.{key}.mounts"
            if block.get("app")
            else f"services.{key}.mounts"
        )
        for mount in block["mounts"]:
            source = str(mount["source"])
            words = "a path unknown at render time" if _interpolates(source) else None
            words = words or _protected_mount(source, config)
            if words:
                raise DeploymentPreconditionError(
                    reason=f"{axis} binds {source} into {key}, which exposes {words}.",
                    remedy=(
                        f"Name a narrower directory in {axis}: one that neither holds nor "
                        "is inside the deployment's guarded-run, limits, control-context or "
                        "identity paths."
                    ),
                )


def _publishes_off_loopback(entry):
    """Whether one ``ports:`` entry publishes anywhere but ``127.0.0.1``.

    An entry with no host publishes on every interface, so it counts; a host
    spelled with a variable cannot be told from one at render time, and a ``${``
    never closed cannot be read, so they count too.

    :param entry: A short-form or long-form compose port entry
    :type entry: str or int or dict
    :rtype: bool
    """
    if isinstance(entry, Mapping):
        host = entry.get("host_ip", "")
    else:
        fields = _compose_fields(str(entry))
        if fields is None:
            return True
        host = ":".join(fields[:-2])
    return str(host) != "127.0.0.1"


def _refuse_bind(where, source, config):
    """Refuse one host path a rendered projected fragment reaches, if a rule forbids it.

    The rules read the path compose uses, in which ``$$`` is a literal ``$``.

    :param where: The rendered position, for the refusal
    :type where: str
    :param source: The path as spelled
    :type source: str
    :param config: The full render context
    :type config: dict
    :raises DeploymentPreconditionError: A rule is broken
    """
    if _interpolates(source):
        raise DeploymentPreconditionError(
            reason=(
                f"{where} binds {source}, whose value is unknown at render time, so it "
                "cannot be told from the guarded-run, limits or identity paths."
            ),
            remedy="Spell the source as a literal path, or use a named volume.",
        )
    path = source.replace("$$", "$")
    config_file = config["service"].get("config_file")
    if config_file and os.path.normpath(path) == os.path.normpath(config_file):
        raise DeploymentPreconditionError(
            reason=(
                f"{where} binds {source}, which is relative to the build, and no such "
                "path is at the repo root."
            ),
            remedy=f"Bind ./build/{os.path.normpath(config_file)} instead.",
        )
    words = _protected_mount(path, config)
    if words:
        raise DeploymentPreconditionError(
            reason=f"{where} binds {source}, which exposes {words}.",
            remedy=(
                "Remove the bind: an image: container may not mount the guarded-run, limits "
                "or identity paths. An application that drives the machine sets runtime: osprey."
            ),
        )


def _refuse_fragment_document(document, config):
    """Refuse a rendered projected fragment that breaks the rendered-service rules.

    A fragment carries what :data:`FRAGMENT_TOP_LEVEL_KEYS`,
    :data:`FRAGMENT_SERVICE_KEYS` and :data:`FRAGMENT_BUILD_KEYS` state, and any
    other key refuses by name. This is a safety rail for honest mistakes, not a
    boundary against a hostile author, who also ships the image.

    Within that schema a fragment owns its binds and ports, so the rules read what
    it rendered: no service ``volumes``, ``env_file``, ``build.context``,
    ``build.dockerfile`` or ``build.additional_contexts`` entry reaches a
    guarded-run, limits or identity path, the config binds where the build wrote it,
    and every port stays on loopback. Host networking comes from the service's
    network axis alone.
    Fragments are judged one at a time, with no compose CLI call, so whatever
    cannot be judged here refuses: a volume ``driver`` or ``driver_opts`` could
    mean a bind after merge, and a path or host spelled with a variable has no
    value at render time. An application container is reached through the web
    terminal's proxy or by its sibling containers on the compose network, so it
    never publishes off loopback, whatever ``deployment.bind_address`` says.

    :param document: The rendered compose document
    :type document: dict
    :param config: The full render context
    :type config: dict
    :raises DeploymentPreconditionError: A rule is broken
    """
    key = config["service_key"]
    _refuse_fragment_sections(document, key)
    services = _fragment_mapping(document.get("services"), "services", key)
    for name, compose_service in services.items():
        if not _service_well_formed(compose_service):
            raise DeploymentPreconditionError(
                reason=(
                    f"Compose service {name} of application service {key} is malformed: a "
                    "service is a mapping, its volumes: and ports: are lists, and its build: "
                    "and env_file: are as compose defines them."
                ),
                remedy="Render it as a compose service definition.",
            )
        _refuse_service_schema(
            compose_service, f"Compose service {name} of application service {key}", config
        )
        for source in _bind_sources(compose_service):
            _refuse_bind(f"Compose service {name} of application service {key}", source, config)
        for where, source in _build_paths(compose_service):
            _refuse_bind(
                f"{where} of compose service {name} of application service {key}", source, config
            )
        for source in _env_file_paths(compose_service):
            _refuse_bind(
                f"env_file of compose service {name} of application service {key}", source, config
            )
        for entry in compose_service.get("ports") or []:
            if _publishes_off_loopback(entry):
                raise DeploymentPreconditionError(
                    reason=(
                        f"Compose service {name} of application service {key} publishes "
                        f"{entry}, off loopback."
                    ),
                    remedy=(
                        "Publish it as 127.0.0.1:<host port>:<container port>: every port an "
                        "application container publishes stays on loopback, whatever "
                        "deployment.bind_address says."
                    ),
                )


def _refuse_fragment_output(output_filepath, config):
    """Refuse one rendered output of a projected fragment that breaks a rule.

    No YAML output of a fragment carries a ``writes_enabled`` key (the render's
    tier is the fact); the compose file also answers to
    :func:`_refuse_fragment_document`. Any other format is not read.

    :param output_filepath: The rendered file
    :type output_filepath: str
    :param config: The full render context
    :type config: dict
    :raises DeploymentPreconditionError: A rule is broken, or a YAML output
        does not parse and so cannot be judged
    :raises ComposeMergeError: The compose file is not a compose document
    """
    path = Path(output_filepath)
    key = config["service_key"]
    if path.suffix not in (".yml", ".yaml"):
        return
    document: Any
    if path.name == COMPOSE_FILE_NAME:
        document = _load_compose_document(path)
    else:
        try:
            document = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
        except yaml.YAMLError as e:
            raise DeploymentPreconditionError(
                reason=f"The application fragment of service {key} renders {path.name}, "
                f"which does not parse as YAML: {e}",
                remedy="Fix the template, or render the file under another extension.",
            ) from e
    if _yaml_key_present(document, "writes_enabled"):
        raise DeploymentPreconditionError(
            reason=(
                f"The application fragment of service {key} renders a writes_enabled key "
                f"in {path.name}."
            ),
            remedy="Remove it: the login's control_system.writes tier decides a write.",
        )
    if path.name == COMPOSE_FILE_NAME:
        _refuse_fragment_document(document, config)


def _write_fragment_output(template, template_path, config, output_filepath):
    """Render, write and judge one output of a projected fragment.

    A refused render leaves no compose file for a later start to find, neither
    this render's nor the one an earlier render left in a busy build directory.

    :param template: The template, from a strict environment
    :type template: jinja2.Template
    :param template_path: Its path, for the refusal
    :type template_path: str
    :param config: The full render context
    :type config: dict
    :param output_filepath: Where the output goes
    :type output_filepath: str
    :raises DeploymentPreconditionError: The render or its output is refused
    :raises ComposeMergeError: The compose file is not a compose document
    """
    try:
        rendered_content = _render_fragment(template, template_path, config)
        with open(output_filepath, "w") as f:
            f.write(rendered_content)
        _refuse_fragment_output(output_filepath, config)
    except (DeploymentPreconditionError, ComposeMergeError):
        compose_file = os.path.join(os.path.dirname(output_filepath), COMPOSE_FILE_NAME)
        for path in (output_filepath, compose_file):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)
        raise


def render_template(template_path, config, out_dir):
    """Render Jinja2 template with configuration context to output directory.

    This function processes Jinja2 templates using the configuration
    as context, generating concrete configuration files for container deployment.
    The output filename is derived from the template's: ``docker-compose.yml.j2``
    renders to the compose file name, anything else drops its ``.j2`` suffix.

    Template rendering uses the complete configuration dictionary as Jinja2 context,
    enabling templates to access any configuration value including environment
    variables, service settings, and application-specific parameters. Environment
    variables can be referenced directly in templates using ${VAR_NAME} syntax
    for deployment-specific configurations like proxy settings. The output
    directory is created automatically if it doesn't exist. An application's
    ``image:`` fragment is the exception: it renders from exactly
    :data:`FRAGMENT_CONTEXT`.

    :param template_path: Path to the Jinja2 template file to render
    :type template_path: str
    :param config: Configuration dictionary to use as template context
    :type config: dict
    :param out_dir: Output directory for the rendered file
    :type out_dir: str
    :return: Full path to the rendered output file
    :rtype: str

    Examples:
        Docker Compose template rendering::

            >>> config = {'database': {'host': 'localhost', 'port': 5432}}
            >>> output_path = render_template(
            ...     'services/mongo/docker-compose.yml.j2',
            ...     config,
            ...     'build/services/mongo'
            ... )
            >>> print(output_path)  # 'build/services/mongo/docker-compose.yml'

    .. seealso::
       :func:`setup_build_dir` : Uses this function for service template processing
    """
    fragment = _is_projected_fragment(config)
    # A rendered file is POSIX text: it keeps the newline its template ends with.
    env = Environment(
        loader=FileSystemLoader("."),
        keep_trailing_newline=True,
        undefined=StrictUndefined if fragment else Undefined,
    )
    template = env.get_template(template_path)

    # Inject project metadata for container labels
    config_dict = _inject_project_metadata(config)

    # Determine output filename based on template type
    if template_path.endswith("docker-compose.yml.j2"):
        output_filename = COMPOSE_FILE_NAME
    else:
        # Generic fallback: remove .j2 extension
        output_filename = os.path.basename(template_path)[:-3]

    output_filepath = os.path.join(out_dir, output_filename)
    os.makedirs(out_dir, exist_ok=True)
    _refuse_retired_grant_names(env, template_path, output_filepath)
    if fragment:
        _write_fragment_output(template, template_path, config_dict, output_filepath)
    else:
        rendered_content = template.render(config_dict)
        with open(output_filepath, "w") as f:
            f.write(rendered_content)
    return output_filepath


#: Context names a service template no longer receives, each read from its source
#: before rendering: the lenient bundled context would render them as nothing.
_RETIRED_GRANT_NAMES: tuple[str, ...] = (
    "bluesky_panel_secret_env_vars",
    "bluesky_panel_roster_owners",
)


def _refuse_retired_grant_names(env, template_path, output_filepath):
    """Refuse a template that still reads a retired roster-grant name.

    Under the lenient context such a template renders no grant at all, and
    every roster user is refused at the panel's gate with nothing raised. A
    refused render also clears the file an earlier render left.

    :param env: The Environment the template is rendered through
    :param template_path: The template's path under that Environment's loader
    :param output_filepath: Where its render goes
    :raises DeploymentPreconditionError: The template names a retired name.
    """
    source, _, _ = env.loader.get_source(env, template_path)
    retired = [name for name in _RETIRED_GRANT_NAMES if name in source]
    if retired:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(output_filepath)
        raise DeploymentPreconditionError(
            reason=(
                f"{template_path} reads {', '.join(f'`{n}`' for n in retired)}, which this "
                "version no longer renders: a panel's roster grant is "
                "`panel_grant.credentials`. Rendered as it is, the service would accept no "
                "roster user's secret."
            ),
            remedy=(
                "Replace the template with this version's bundled "
                "services/bluesky_web/docker-compose.yml.j2, or render the grant with "
                '`{% import "services/_panel_grant.j2" as panel %}` and '
                "`{{- panel.env(panel_grant.credentials) }}`, then run `osprey build`."
            ),
        )


def _site_image_args_for_context(config, out_dir):
    """The site build args a service's compose fragment renders.

    The site settings and the deployment's offline flag
    (:func:`resolve_site_build_args`). The three images ``osprey up`` builds
    from a command line of its own get these as ``--build-arg`` flags
    (:func:`osprey.deployment.container_lifecycle.site_image_build_args`). A
    managed service image has no such command line — ``docker compose build``
    builds it from its own rendered context — so the same values have to reach
    it through the ``args:`` block of its compose fragment instead.

    ``OSPREY_SITE_CA`` renders as the fixed context filename, never the host
    path the operator configured: ``COPY`` cannot reach outside the build
    context. The copy that name points at is not made here. A render is not a
    build, and the two need not run on the same host, so every start stages the
    bundle into the contexts whose fragments name it just before compose can
    build them, and clears it after
    (:func:`~osprey.deployment.container_lifecycle.stage_service_site_ca`). The
    rendered bytes are the same on every host that renders them.

    Only build contexts that contain a ``Dockerfile`` get any of it, for the
    reason :func:`_stage_dev_wheel_for_context` applies to the wheel: a
    pure-image service (postgresql) builds nothing, and an arg its
    fragment never reads is noise in the render.

    :param config: The deployment's raw config.
    :type config: dict
    :param out_dir: The service's build context.
    :type out_dir: str
    :return: ARG name -> value, empty when the deployment declares no axis and
        is not offline.
    :rtype: dict[str, str]
    """
    if not os.path.isfile(os.path.join(out_dir, "Dockerfile")):
        return {}
    return context_site_build_args(config)


def context_site_build_args(config):
    """The site build args a build context carrying a ``Dockerfile`` receives.

    :func:`resolve_site_build_args`, with ``OSPREY_SITE_CA`` as the fixed
    context filename the bundle is staged under rather than the host path the
    operator configured (see :func:`_site_image_args_for_context`).

    :param config: The deployment's raw config.
    :type config: dict
    :return: ARG name -> value.
    :rtype: dict[str, str]
    """
    # Function-local: container_lifecycle imports this module at module level,
    # and the same import back would close the cycle.
    from osprey.deployment.container_lifecycle import SITE_CA_CONTEXT_FILENAME

    return {
        arg_name: SITE_CA_CONTEXT_FILENAME if arg_name == "OSPREY_SITE_CA" else value
        for arg_name, value in resolve_site_build_args(config).items()
    }


#: Build contexts whose image installs a workspace package instead of the
#: framework, keyed by context directory name, mapped to that package's path in
#: the checkout. Their dev builds are handed that package's wheel (and the
#: connectors wheel), not the framework's.
_DEV_WHEEL_MEMBERS = {"optimizer": "packages/osprey-optimizer"}

#: Build contexts whose image installs extras of its primary wheel (the
#: framework's, or the member's named in :data:`_DEV_WHEEL_MEMBERS`) before the
#: wheel layer, keyed by context directory name, mapped to those extras. Their
#: dev builds are handed the extras' third-party requirements
#: (``osprey-extra-requirements.txt``), which the image installs under the lock
#: constraints instead of fetching ``<distribution>[<extra>]`` from the index.
#: ``test_service_dockerfiles`` holds this to the recipes' own extras.
_DEV_WHEEL_EXTRAS = {
    "gchat_bridge": ("gchat",),
    "optimizer": ("service",),
    "teams_bridge": ("teams",),
    "virtual_accelerator": ("virtual-accelerator",),
}


def _stage_dev_wheel_for_context(out_dir, dev_mode):
    """Stage the local dev wheel into a service build context; report success.

    The boolean return is the success signal :func:`setup_build_dir` (and its
    incremental sibling) key the rendered ``OSPREY_DEV`` build arg on: only a
    context that actually received a wheel may relax the Dockerfile's pinned
    ``osprey-framework`` install (fail-closed — a failed build/staging keeps
    the fail-loud pin instead of silently installing the latest published
    release under a flag that means "run my local code").

    Only build contexts that contain a ``Dockerfile`` get the wheel: pure-image
    services (postgresql) never install it, and a stray wheel in
    their context is dead weight that also churns the build-context hash.

    :param out_dir: The service's build context directory (already populated
        with the service's files, including any ``Dockerfile``)
    :type out_dir: str
    :param dev_mode: Whether ``--dev`` was passed
    :type dev_mode: bool
    :return: True iff a wheel was successfully staged into ``out_dir``
    :rtype: bool
    """
    if os.path.isfile(os.path.join(out_dir, "Dockerfile")):
        # A context that outlives a deploy (the incremental refresh, a render
        # in place) may still hold an earlier --dev run's artifacts. The lock
        # constraints file is the one that matters: its presence alone puts the
        # Dockerfile on the lock-driven install, so a stale copy would turn this
        # build into a lock-pinned one whatever mode it was asked for.
        for artifact in _staged_dev_artifact_paths(out_dir):
            artifact.unlink()
    if not dev_mode:
        # DEBUG, not INFO — fires once per service build context on every
        # production build, restating a flag the operator already passed.
        logger.debug("Production mode: Containers will install osprey from PyPI")
        return False
    if not os.path.isfile(os.path.join(out_dir, "Dockerfile")):
        # Routine and correct: pure-image services (postgresql)
        # never install osprey. DEBUG, not INFO — at INFO these lines outnumber
        # the ones that carry a decision and bury them.
        logger.debug(
            f"Development mode: build context {out_dir} has no Dockerfile, "
            "so no osprey wheel was staged for it"
        )
        return False
    # Raises DevModeUnavailableError rather than returning False when --dev
    # cannot be honored; the deploy stops instead of silently deploying the
    # pinned PyPI release under a flag that means "run my local code".
    context_name = os.path.basename(out_dir)
    _copy_local_framework_for_override(
        out_dir,
        member=_DEV_WHEEL_MEMBERS.get(context_name),
        extras=_DEV_WHEEL_EXTRAS.get(context_name, ()),
    )
    logger.debug("Development mode: Osprey override prepared")
    return True


#: The service directory whose build context is the virtual accelerator's image.
VA_CONTEXT_NAME = "virtual_accelerator"


def _is_va_context(source_dir):
    """Whether *source_dir* is the virtual accelerator's service directory."""
    return _service_key(source_dir) == VA_CONTEXT_NAME


def _copy_service_files(source_dir, out_dir, *, refresh=False):
    """Copy a service directory's files, templates excepted, into its context.

    :param source_dir: The service directory.
    :param out_dir: The build context.
    :param refresh: Update a context that may already hold the files, logging
        what cannot be updated instead of raising (the incremental fallback
        of :func:`setup_build_dir`).
    """
    for file in os.listdir(source_dir):
        if file == TEMPLATE_FILENAME or file.endswith(".j2"):
            continue  # inputs, rendered separately
        src_path = os.path.join(source_dir, file)
        dst_path = os.path.join(out_dir, file)
        if not refresh:
            if os.path.isdir(src_path):
                shutil.copytree(src_path, dst_path)
            else:
                shutil.copy2(src_path, dst_path)
            continue
        try:
            if os.path.isdir(src_path):
                shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
            else:
                shutil.copy2(src_path, dst_path)
        except (OSError, shutil.Error) as e:
            logger.warning(f"Could not update {dst_path}: {e}")


def stage_va_image_context(out_dir, *, dev_mode, declaration, source_dir=None, refresh=False):
    """Stage the virtual accelerator's image build context; the one producer of it.

    Copies the VA service directory's files (its ``Dockerfile`` among them,
    templates excepted) into *out_dir*, then stages the dev wheel when
    *dev_mode* asks for one (:func:`_stage_dev_wheel_for_context`). Whether a
    wheel landed is read back off the returned context
    (:func:`va_context_dev_wheel_staged`), which is what the image's
    ``OSPREY_DEV`` arg follows.

    The site CA is not staged here: a start stages it into the context just
    before compose builds and clears it after
    (:func:`osprey.deployment.container_lifecycle.stage_service_site_ca`).

    :param out_dir: The build context directory.
    :type out_dir: str or pathlib.Path
    :param dev_mode: Whether ``--dev`` asks for the local wheel.
    :type dev_mode: bool
    :param declaration: The deployment's engine declaration
        (:class:`osprey_facility.engine_packages.EngineDeclaration`), whose
        packages are staged under ``engine-packages/``
        (:func:`osprey.deployment.engine_context.stage_engine_packages`);
        ``None`` stages none and clears an earlier staging.
    :param source_dir: The VA service directory the files come from; ``None``
        when the context already holds them (a render in place) — the packaged
        directory is not consulted then.
    :type source_dir: str or None
    :param refresh: Update a context that may already hold the files rather
        than populate an empty one (see :func:`_copy_service_files`).
    :type refresh: bool
    :return: The staged context.
    :rtype: pathlib.Path
    :raises FacilityBuildError: If a declared package cannot be staged.
    :raises DevModeUnavailableError: If *dev_mode* cannot be honoured.
    """
    from osprey.deployment.engine_context import stage_engine_packages

    context = Path(out_dir)
    context.mkdir(parents=True, exist_ok=True)
    if source_dir is not None:
        _copy_service_files(source_dir, str(context), refresh=refresh)
    _stage_dev_wheel_for_context(str(context), dev_mode)
    stage_engine_packages(context, declaration)
    return context


def va_context_dev_wheel_staged(context):
    """Whether a staged VA build context holds the dev wheel.

    The staging result :func:`stage_va_image_context` leaves on disk: staging
    clears an earlier run's artifacts before it stages, and removes what it
    staged when it cannot stage all of it, so a wheel present afterwards is
    one this staging put there.

    :param context: The staged build context.
    :type context: str or pathlib.Path
    :return: True iff a wheel is staged in *context*.
    :rtype: bool
    """
    return any(Path(context).glob("*.whl"))


#: Bits a shared corpus directory must carry: ``rwxrws---``, ORed onto whatever
#: mode the directory already has (see :func:`ensure_shared_corpus_dir` — this
#: is a floor, not a replacement, so an operator's narrower `other` triad is
#: preserved).
#:
#: The ``s`` is the whole point. A **setgid** directory hands every file and
#: subdirectory created inside it the DIRECTORY's group, not the creating
#: process's primary group — so a concept drafted from ``web-alice``, a concept
#: drafted from ``web-bob`` and the bundle the operator wrote on the host all
#: end up group-OWNED by one group, whatever uid each writer ran as.
#:
#: Ownership is only half of it: setgid does not make any container process a
#: MEMBER of that group. The other half is the ``group_add:`` the compose
#: renderers emit from the gid :func:`ensure_shared_corpus_dir` returns. Group
#: ownership without membership grants nothing.
#:
#: Group-write then lets a second container edit or replace what the first one
#: wrote, which is what "shared corpus" has to mean for a multi-user roster.
#: Nothing is granted to ``other``: the qmd sidecar reads as root and the web
#: terminals come in through their group, so a world-readable corpus would widen
#: access to a facility's knowledge for no consumer that needs it. It is the
#: mode of every group-shared location (``safety_file.SHARED_DIR_MODE``), set
#: here at deploy time on directories that already exist as well.
SHARED_CORPUS_DIR_MODE = SHARED_DIR_MODE


def resolve_facility_bundle_dir(
    config: Mapping[str, Any], repo_root: str | Path | None = None
) -> Path | None:
    """The deployment's facility-knowledge bundle on the host, or ``None``.

    One reader for ``facility_knowledge.bundle_path``, so the directory that is
    provisioned, the one the qmd sidecar indexes and the one bound into each
    entitled web terminal are provably the same directory. A relative value
    anchors on the deployment repo root, matching how every other configured
    path in a rendered compose file resolves.

    :param config: Configuration dictionary
    :type config: dict
    :param repo_root: Deployment repo root; ``None`` resolves it from *config*
    :type repo_root: str | pathlib.Path | None
    :return: Absolute path to the bundle, or ``None`` when none is configured
    :rtype: pathlib.Path | None
    """
    knowledge = (config or {}).get("facility_knowledge")
    raw = knowledge.get("bundle_path") if isinstance(knowledge, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = Path(raw.strip()).expanduser()
    if path.is_absolute():
        return path
    root = Path(repo_root) if repo_root is not None else Path(resolve_repo_root(config))
    return root / path


def shared_corpus_gid(path):
    """The group a container must join to share *path*, or ``None``.

    A pure read, deliberately separate from :func:`ensure_shared_corpus_dir`:
    the renderers need this number to emit ``group_add:``, and they must not
    acquire a side effect on the filesystem to get it. The deploy path
    provisions the directory first; every later render just asks what group it
    ended up with.

    ``None`` — the directory does not exist yet, or the platform reports no gid
    — means no ``group_add`` is emitted. That is the honest render: joining a
    group that was never established would be a guess, and the mount still works
    wherever the container's own uid already has access.

    :param path: The corpus directory, or ``None``
    :type path: str | pathlib.Path | None
    :return: The directory's group id, or ``None``
    :rtype: int | None
    """
    if path is None:
        return None
    try:
        return Path(path).expanduser().stat().st_gid
    except (OSError, AttributeError):
        return None


def shared_corpus_group_add(path, config=None):
    """The gid a service lists under ``group_add:`` to share *path*, or ``None``.

    :func:`shared_corpus_gid`, except under rootless podman, where nothing is
    listed. A rootless container's user namespace maps the deploy user's own
    group to gid 0 and every other container gid into the user's subordinate
    range, so the directory's host gid names an unrelated group inside the
    container, and one outside that range stops the container at
    ``setgroups``. The web-terminal entrypoint joins the mounted directory's
    group as the container sees it, which is the grant that holds there.

    The runtime is asked only when there is a gid to list.

    :param path: The corpus directory, or ``None``
    :type path: str | pathlib.Path | None
    :param config: The deployment config, for the container runtime it names
    :type config: dict | None
    :return: The gid to list, or ``None``
    :rtype: int | None
    """
    from osprey.deployment import runtime_helper

    gid = shared_corpus_gid(path)
    if gid is None or runtime_helper.runtime_is_rootless(config):
        return None
    return gid


def _display_path(target, relative_to):
    """Spell *target* for a log line: relative to *relative_to* when it can be.

    Absolute paths in the default INFO view are a hygiene problem, not a
    cosmetic one — each one wraps a normal terminal and pushes the line that
    matters off the screen, which is why the build guards its output view down
    to a single one. A directory outside *relative_to* (or an unset root) has no
    relative spelling and is named absolutely rather than mangled.

    :param target: Path to display
    :type target: pathlib.Path
    :param relative_to: Root to spell it against, or ``None``
    :type relative_to: str | pathlib.Path | None
    :return: The path as it should appear in a log line
    :rtype: str
    """
    if relative_to is None:
        return str(target)
    try:
        return Path(target).relative_to(Path(relative_to).expanduser()).as_posix()
    except ValueError:
        return str(target)


def ensure_shared_corpus_dir(path, relative_to=None):
    """Create a shared corpus directory group-writable, and report its GID.

    Called on the deploy path before any bind mount is created, for the
    directories several writers share: the facility-knowledge bundle (bound into
    every entitled web-terminal container read-write, and into the qmd sidecar
    read-only) and any other corpus the sidecar indexes.

    Two failures this prevents, in order of how often they bite:

    1. **Root-owned mount source.** Left to the container runtime, a rootful
       daemon creates a missing bind source owned by root. The host operator who
       authors the bundle can then no longer write it, and neither can a
       container that does not run as root. Pre-creating it here means the
       directory always exists, owned by whoever ran the deploy.
    2. **Cross-container invisibility.** See :data:`SHARED_CORPUS_DIR_MODE` —
       the setgid bit is what gives every writer's output one common group.

    GID STRATEGY, stated rather than implied, in two halves:

    * **Host side — the group is inherited, never invented.** This sets the
      setgid *mode*; it does not ``chown`` the directory to a numeric GID. A
      hardcoded GID is wrong on every host but the one it was chosen on, and
      changing a directory's group needs privileges the deploy path is not
      guaranteed to have. The shared group is therefore whatever group the
      deploying user's directory already carries, retargetable by an operator
      with one out-of-band ``chgrp`` and no code change.
    * **Container side — membership is granted explicitly.** setgid confers
      group OWNERSHIP of newly created files; it does NOT make any process a
      MEMBER of that group, and a container's process carries only the groups
      its image's ``/etc/group`` gives it. The returned gid is therefore emitted
      as ``group_add:`` on every service that mounts the corpus (see
      :func:`osprey.deployment.web_terminals.render.render_web_terminals`),
      which is what actually gives those containers access. Without that half,
      access would hold only where the deploying user's uid happens to match the
      image's — an accident, not a property.

    Known limit, not worked around here: setgid fixes group ownership, while the
    permission BITS on each new file still come from the writing process's
    umask. A container writing under the common ``022`` creates ``rw-r--r--``
    files — group-readable, which is all the sidecar's indexing and another
    container's reading need, but not group-writable. Making one container able
    to overwrite another's individual files would need ``umask 002`` inside the
    image, which is an image property and not this function's to set.

    :param path: The corpus directory to provision
    :type path: str | pathlib.Path
    :param relative_to: Root to spell the directory against in the INFO line
        below. The default view carries exactly one absolute path — the tree the
        build wrote — and a second one wraps a normal terminal and buries it, so
        this line names ``facility/knowledge`` rather than 90 characters of
        ``/private/var/folders/...``. Affects the message only; the directory
        acted on is always *path*.
    :type relative_to: str | pathlib.Path | None
    :return: The directory's group id after provisioning, or ``None`` when the
        platform does not report one (Windows) or the directory could not be
        provisioned. This is the gid the mounting services join.
    :rtype: int | None
    """
    return _ensure_group_shared_dir(
        path,
        relative_to=relative_to,
        label="Shared corpus",
        noun="shared corpus directory",
        consequence=(
            "Files written from one container may not be readable by another "
            "or indexable by the qmd sidecar."
        ),
    )


def _ensure_group_shared_dir(path, *, relative_to, label, noun, consequence, exact=False):
    """Create *path* setgid + group-writable, and report its GID.

    The mechanism behind :func:`ensure_shared_corpus_dir` and
    :func:`ensure_spool_dir`, which are the same act on two different
    directories — one shared BETWEEN containers, one written by a single
    container and read by another uid — and differ only in what a log line calls
    them. Sharing one body is what keeps the two from drifting into different
    modes or different failure postures, which is the drift that would matter:
    a directory the deploy left root-owned is unwritable by the process that
    has to write it, whichever of the two it is.

    :param path: The directory to provision
    :type path: str | pathlib.Path
    :param relative_to: Root to spell the directory against in the INFO line
    :type relative_to: str | pathlib.Path | None
    :param label: How the INFO line names this kind of directory
    :type label: str
    :param noun: How the failure WARNING names it
    :type noun: str
    :param consequence: What the operator loses when provisioning failed
    :type consequence: str
    :param exact: Set an existing directory to exactly
        :data:`SHARED_CORPUS_DIR_MODE` instead of adding those bits to the mode
        it already carries. The two rules differ only for a directory that
        already exists, and they differ over whose intent its mode expresses:

        * ``False`` (:func:`ensure_shared_corpus_dir`, :func:`ensure_spool_dir`)
          — the directory may be an operator's, so its bits are widened and
          never narrowed. A bundle deliberately kept at 0700 must not become
          world-readable because a deploy ran.
        * ``True`` (the control-target tree root, provisioned on the build path
          and on the web-stack up path, and :func:`ensure_archive_dir`) — the
          directory is the framework's, and
          its mode carries no intent to preserve. Such a root may already sit
          at the 0755 an umasked ``mkdir(parents=True)`` leaves, and OR alone
          would settle that at 2775 — leaving ``other`` able to list the
          identity names under it.

        A directory this call CREATES lands at exactly
        :data:`SHARED_CORPUS_DIR_MODE` either way; there is no prior mode to
        take a position on.
    :type exact: bool
    :return: The directory's group id, or ``None`` when unavailable
    :rtype: int | None
    """
    target = Path(path).expanduser()
    existed = target.is_dir()
    try:
        target.mkdir(parents=True, exist_ok=True)
        current = stat.S_IMODE(target.stat().st_mode)
        # ADD the bits sharing needs; never replace the mode. An operator who
        # deliberately keeps a bundle at 0700 must not have it silently widened
        # to world-readable by a deploy — the corpus can hold sensitive facility
        # information, and neither consumer needs the `other` triad anyway (the
        # sidecar runs as root; the web containers come in through group_add).
        # A directory this call CREATED has no operator intent to preserve, so it
        # starts at exactly the bits sharing needs and nothing wider — and
        # neither does a framework-owned tree the caller declares `exact`, where
        # widening alone would leave a root already at 0755 listable by `other`.
        # See the `exact` parameter above.
        wanted = (
            (current | SHARED_CORPUS_DIR_MODE)
            if (existed and not exact)
            else SHARED_CORPUS_DIR_MODE
        )
        if wanted != current:
            os.chmod(target, wanted)
            if existed:
                # INFO, not DEBUG: this changed permissions on a directory the
                # operator already had, which they are entitled to see reported
                # rather than discover later. Named RELATIVELY and kept to one
                # unwrapped line — the default view already carries the one
                # absolute path worth printing (where the build landed), and a
                # second one pushes it off the screen. The full reasoning lives
                # in this function's docstring, where someone investigating the
                # change will look.
                logger.info(
                    f"{label} {_display_path(target, relative_to)}: "
                    f"{current:04o} -> {wanted:04o} (setgid, group-writable)"
                )
    except OSError as e:
        # Never fatal. A corpus on a filesystem that refuses setgid (many
        # network mounts) or a directory owned by someone else still deploys —
        # single-user sharing works regardless, and the multi-user case fails
        # visibly at read time rather than by refusing the whole deploy here.
        logger.warning(f"Could not provision {noun} {target}: {e}. {consequence}")
        return None
    gid = getattr(target.stat(), "st_gid", None)
    logger.debug(f"Provisioned {noun} {target} (gid {gid})")
    return gid


def _zone_identity_dir(repo_root, zone_relpath, identity, zone):
    """``<repo>/<zone>/<identity>``, with the identity validated as a path segment.

    The seam :func:`spool_identity_dir` and :func:`state_identity_dir` share.
    The identity is a path SEGMENT here, and this helper is the seam every
    provisioning caller goes through: an unvalidated ``../../x`` would drive
    ``mkdir`` outside the zone entirely, and on the deploy path BEFORE the
    render's own roster gates get to refuse the deployment. Every fixed identity
    the framework mints (``sidecar``, ``dispatch-worker-<n>``) matches; a roster
    name that does not is one lint and the render both reject on their own
    account.
    """
    from osprey.deployment.web_terminals.roster import USERNAME_CHARSET_RE

    if not isinstance(identity, str) or not USERNAME_CHARSET_RE.fullmatch(identity):
        raise ValueError(
            f"{zone} identity {identity!r} must match {USERNAME_CHARSET_RE.pattern!r}: "
            f"it names a subdirectory of the {zone} zone, so anything else provisions "
            "or mounts a directory outside it"
        )
    return Path(repo_root) / zone_relpath / identity


def spool_identity_dir(repo_root, identity):
    """Where *identity* appends its agent-record spool on the HOST.

    ``<repo>/var/spool/<identity>``: the directory a container binds at
    ``<container project>/var/spool/<identity>`` and names in
    ``OSPREY_SPOOL_DIR``, and the one agent-record ingests from under the
    spool root it binds whole.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param identity: The writing container's identity (its audit identity)
    :type identity: str
    :return: The identity's spool directory
    :rtype: pathlib.Path
    :raises ValueError: If *identity* is outside the username charset
    """
    from osprey.utils.workspace import SPOOL_DIR_RELPATH

    return _zone_identity_dir(repo_root, SPOOL_DIR_RELPATH, identity, "spool")


def state_identity_dir(repo_root, identity):
    """Where *identity* keeps its per-container state on the HOST.

    ``<repo>/var/state/<identity>``: the directory a container binds at
    ``<container project>/var/state/<identity>`` and names in
    ``OSPREY_STATE_DIR`` — the preflight-refused marker, the sidecar's
    revocations.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param identity: The container's identity (its audit identity)
    :type identity: str
    :return: The identity's state directory
    :rtype: pathlib.Path
    :raises ValueError: If *identity* is outside the username charset
    """
    from osprey.utils.workspace import STATE_DIR_RELPATH

    return _zone_identity_dir(repo_root, STATE_DIR_RELPATH, identity, "state")


def ensure_spool_dir(repo_root, identity, relative_to=None):
    """Provision one identity's spool directory before its bind mount exists.

    Called on the render/up path for every containerized service that binds
    ``./var/spool/<identity>/``, before the container starts. Two failures it
    prevents:

    1. **Root-owned mount source.** A missing bind source is created by the
       container runtime instead, and a rootful daemon creates it owned by
       root — after which the container's own dropped (uid 1000) process cannot
       write what it exists to write.
    2. **Group access across the privilege drop.** setgid makes every file take
       the DIRECTORY's group whichever uid wrote it, so the container's writer
       and agent-record (which deletes what it ingested) meet through that
       group. The membership half is granted inside the container by the
       entrypoint's group step, which reads the gid off this directory — so
       this call has to happen BEFORE the container starts.

    Never fatal: an identity outside the username charset is SKIPPED with a
    warning, not raised. This helper is never the thing that fails a deploy —
    the render's roster gates and lint are, with messages that can explain a
    bad username. What matters here is that nothing outside the zone is created
    on the way there.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param identity: The identity owning this directory
    :type identity: str
    :param relative_to: Root to spell the directory against in the INFO line
    :type relative_to: str | pathlib.Path | None
    :return: The directory's group id, or ``None`` when not provisioned
    :rtype: int | None
    """
    try:
        target = spool_identity_dir(repo_root, identity)
    except ValueError as e:
        logger.warning(f"Skipping spool directory provisioning: {e}")
        return None
    return _ensure_group_shared_dir(
        target,
        relative_to=relative_to,
        label="Spool dir",
        noun="spool directory",
        consequence="Agent-record events written inside the container may be lost.",
    )


def ensure_state_dir(repo_root, identity, relative_to=None):
    """Provision one identity's state directory before its bind mount exists.

    Group-shared like :func:`ensure_spool_dir`, for its reasons: a bind source
    the runtime creates is root-owned under rootful docker, and the host reads
    what the container writes there. Never fatal; an identity outside the
    username charset is skipped with a warning.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param identity: The identity owning this directory
    :type identity: str
    :param relative_to: Root to spell the directory against in the INFO line
    :type relative_to: str | pathlib.Path | None
    :return: The directory's group id, or ``None`` when not provisioned
    :rtype: int | None
    """
    try:
        target = state_identity_dir(repo_root, identity)
    except ValueError as e:
        logger.warning(f"Skipping state directory provisioning: {e}")
        return None
    return _ensure_group_shared_dir(
        target,
        relative_to=relative_to,
        label="State dir",
        noun="state directory",
        consequence="State the container keeps across restarts may not persist.",
    )


def _declared_app_states(config):
    """Every projected application service that declares a ``state`` directory.

    The ``services.<k>`` entries ``osprey.apps.projection`` writes are the ones
    carrying ``app``; of those, a container that declares ``state`` yields
    ``(key, audit_identity, state)``, in config order. Only a service named in
    ``deployed_services`` counts, the gate :func:`service_audit_identities`
    applies: a container the build never renders gets no directory and no
    mount. A framework service is never an application's, whatever keys it
    carries.
    """
    services = config.get("services")
    if not isinstance(services, dict):
        return
    deployed = {str(n) for n in (config or {}).get("deployed_services") or []}
    for key, block in services.items():
        if str(key) not in deployed:
            continue
        if isinstance(block, dict) and block.get("app") and block.get("state"):
            yield key, block.get("audit_identity"), block["state"]


def app_state_dir(repo_root, identity, service_key):
    """Where one application container's declared state lives on the HOST.

    ``<repo>/var/state/<identity>/<service_key>``: a directory inside the
    identity's state zone, one per container, so two containers of one
    application never share a directory by accident.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param identity: The owning application's audit identity
    :type identity: str
    :param service_key: The container's ``services.<k>`` key
    :type service_key: str
    :return: The container's state directory
    :rtype: pathlib.Path
    :raises ValueError: If *identity* is outside the username charset, or
        *service_key* is not one plain path segment
    """
    if (
        not isinstance(service_key, str)
        or service_key in ("", ".", "..")
        or any(c in service_key for c in "/:\\")
    ):
        raise ValueError(
            f"service key {service_key!r} names a subdirectory of the state zone, "
            "so it must be one plain path segment"
        )
    return state_identity_dir(repo_root, identity) / service_key


def _app_state_target(container_project_dir, service_key, declared):
    """The container path a declared ``state`` is bound at, under the project."""
    path = PurePosixPath(declared)
    if path.is_absolute() or ".." in path.parts or not path.parts or ":" in declared:
        raise ValueError(
            f"services.{service_key}.state {declared!r} must be a relative path inside "
            "the container's project, with no '..' and no ':'"
        )
    return (PurePosixPath(container_project_dir) / path).as_posix()


def app_state_mounts(config, container_project_dir):
    """Each projected service's ``state_mounts``: ``{key: [{source, target}]}``.

    The source is the container's directory inside its identity's state zone
    (:func:`app_state_dir`), spelled repo-relative; the target is the declared
    ``state`` path under *container_project_dir*. The application runtime
    template binds each entry and names its target in ``OSPREY_APP_STATE_DIRS``.

    :param config: The build config, ``services.<k>`` as projected
    :type config: dict
    :param container_project_dir: The project root inside the container
    :type container_project_dir: str | pathlib.PurePosixPath
    :return: The mounts, keyed by service; services declaring no state are absent
    :rtype: dict[str, list[dict[str, str]]]
    :raises ValueError: If an identity, a key or a declared path is unusable
    """
    mounts = {}
    for key, identity, declared in _declared_app_states(config):
        host = app_state_dir(".", identity, key)
        mounts[key] = [
            {
                "source": repo_relative_mount_source(host.as_posix()),
                "target": _app_state_target(container_project_dir, key, declared),
            }
        ]
    return mounts


#: Directory an application container's declared corpora are bound under, read
#: only. Each lands at ``<root>/<name>``, the path the SDK's ``corpus(name)``
#: answers.
APP_CORPUS_ROOT = "/osprey/corpora"


def app_corpus_mounts(config, qmd_corpora, host_dial_address):
    """Each projected service's ``corpus_mounts``, by service key.

    One entry per name in a projected ``services.<k>.corpora``:
    ``{name, source, target, url_env, url}``. The source is the sidecar's own
    bind source, taken from *qmd_corpora* so the container reads the directory
    the sidecar indexes; the target is ``<APP_CORPUS_ROOT>/<name>``. ``url`` is
    where this container dials the corpus's sidecar, under the variable
    :func:`~osprey.deployment.qmd_service.corpus_url_env` names: the sidecar's
    compose service name from the bridge, and the published address (its
    container port is the published one) from the host network or when this
    deployment does not run the sidecar itself. The application runtime
    template binds each entry and names it in ``OSPREY_APP_CORPORA``.

    Only a service named in ``deployed_services`` counts, as for
    :func:`app_state_mounts`.

    :param config: The build config, ``services.<k>`` as projected
    :type config: dict
    :param qmd_corpora: The deployment's corpora, from :func:`_resolve_qmd_corpora`
    :type qmd_corpora: list[dict]
    :param host_dial_address: Where a published port is dialled, from
        :func:`_host_dial_address`
    :type host_dial_address: str
    :return: The mounts, keyed by service; services declaring no corpus are absent
    :rtype: dict[str, list[dict[str, str]]]
    :raises ValueError: If a service names a corpus the deployment does not
        declare, or one declared without a source
    """
    from osprey.deployment.qmd_service import QMD_SERVICE_NAME, corpus_url_env

    services = config.get("services")
    if not isinstance(services, dict):
        return {}
    deployed = {str(n) for n in config.get("deployed_services") or []}
    by_name = {corpus["collection"]: corpus for corpus in qmd_corpora}
    mounts = {}
    for key, block in services.items():
        if str(key) not in deployed or not isinstance(block, dict) or not block.get("app"):
            continue
        on_bridge = (block.get("network") or "bridge") != "host"
        entries = []
        for name in block.get("corpora") or []:
            corpus = by_name.get(name)
            if corpus is None or not corpus["source"]:
                raise ValueError(
                    f"services.{key}.corpora names {name!r}, which services.qmd.corpora "
                    "does not declare with a `source`"
                )
            in_network = on_bridge and QMD_SERVICE_NAME in deployed
            host = corpus["service"] if in_network else host_dial_address
            entries.append(
                {
                    "name": name,
                    "source": corpus["source"],
                    "target": f"{APP_CORPUS_ROOT}/{name}",
                    "url_env": corpus_url_env(name),
                    "url": f"http://{host}:{corpus['port']}",
                }
            )
        if entries:
            mounts[key] = entries
    return mounts


def ensure_app_state_dirs(config, repo_root, relative_to=None):
    """Provision every declared application state directory before it is bound.

    Each lands group-shared inside its identity's state zone, the zone
    directory first (:func:`ensure_state_dir`), for the zone's reasons: a bind
    source the runtime creates is root-owned under rootful docker, and the
    entrypoint joins the group it reads off the directory. Never fatal: an
    entry whose identity or key cannot name a directory inside the zone is
    skipped with a warning, and the render refuses it on its own account.

    :param config: The build config, ``services.<k>`` as projected
    :type config: dict
    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param relative_to: Root to spell each directory against in the INFO line
    :type relative_to: str | pathlib.Path | None
    :return: The directories provisioned, in config order
    :rtype: list[pathlib.Path]
    """
    provisioned = []
    for key, identity, _declared in _declared_app_states(config):
        try:
            target = app_state_dir(repo_root, identity, key)
        except ValueError as e:
            logger.warning(f"Skipping app state directory provisioning: {e}")
            continue
        ensure_state_dir(repo_root, identity, relative_to=relative_to)
        _ensure_group_shared_dir(
            target,
            relative_to=relative_to,
            label="App state dir",
            noun="application state directory",
            consequence="State the application keeps across restarts may not persist.",
        )
        provisioned.append(target)
    return provisioned


def ensure_agent_record_dirs(repo_root, relative_to=None):
    """Provision agent-record's two writable binds before its container starts.

    ``var/spool`` with its ``.otlp/`` directory, and ``var/agent_record``, each
    setgid and group-writable like :func:`ensure_spool_dir`: every source
    appends to the spool under its own uid, agent-record ingests and deletes
    there, and the image's entrypoint joins each directory's group. Created
    here rather than left to the container runtime for the spool directory's
    reason: a bind source the runtime creates is root-owned under rootful
    docker. Every deployment runs agent-record, so every build provisions them.

    Never fatal: a failure warns and the build goes on.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param relative_to: Root to spell each directory against in the INFO line;
        ``None`` names it absolutely
    :type relative_to: str | pathlib.Path | None
    :return: The directories, in provisioning order
    :rtype: list[pathlib.Path]
    """
    from osprey.agent_record.contract import OTLP_SPOOL_DIR
    from osprey.utils.workspace import RECORD_DIR_RELPATH, SPOOL_DIR_RELPATH

    spool = Path(repo_root) / SPOOL_DIR_RELPATH
    targets = [spool, spool / OTLP_SPOOL_DIR, Path(repo_root) / RECORD_DIR_RELPATH]
    for target in targets:
        _ensure_group_shared_dir(
            target,
            relative_to=relative_to,
            label="Agent-record dir",
            noun="agent-record directory",
            consequence="agent-record may be unable to ingest or keep the record.",
        )
    return targets


def ensure_archive_dir(repo_root, relative_to=None):
    """Provision the agent-record archive root before either of its writers binds it.

    ``var/archive`` is the lasting half of the audit trail: agent-record
    exports each closed day of the record into it, and the archive service
    copies transcripts, artifacts and Bluesky history into it. Two writers in
    two containers, under two uids, so it is group-shared exactly like
    ``var/agent_record``, the record that holds the same facts: setgid,
    group-writable, no world access, its group the one ``var/`` gives both
    (the record's group). Every file either writer leaves takes the
    directory's mode without the setgid and execute bits, so the deploying
    account reads and deletes what a container wrote through that group.

    Set to exactly :data:`SHARED_CORPUS_DIR_MODE` even when it exists: the
    directory is the framework's, its readers are fixed, and a mode left wider
    would let ``other`` read the audit trail. Every deployment provisions it,
    whether or not it deploys the archive service, because agent-record runs
    in every deployment. Provisioned here rather than left to the container
    runtime for the spool directory's reason: a bind source the runtime
    creates is root-owned under rootful docker.

    Never fatal: a failure warns and the build goes on.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param relative_to: Root to spell the directory against in the INFO line;
        ``None`` names it absolutely
    :type relative_to: str | pathlib.Path | None
    :return: The archive root, or ``None`` when it could not be provisioned
    :rtype: pathlib.Path | None
    """
    from osprey.utils.workspace import ARCHIVE_DIR_RELPATH

    target = Path(repo_root) / ARCHIVE_DIR_RELPATH
    gid = _ensure_group_shared_dir(
        target,
        relative_to=relative_to,
        label="Archive dir",
        noun="archive directory",
        consequence="agent-record and the archive service may be unable to write the archive.",
        exact=True,
    )
    return None if gid is None else target


#: Compose service-key stem of a dispatch worker, and therefore the stem of its
#: identity: worker ``i`` is the compose service ``dispatch-worker-<i>``, writes
#: ``var/spool/dispatch-worker-<i>/`` and is told
#: ``OSPREY_AUDIT_IDENTITY=dispatch-worker-<i>``. One derivation, spelled here
#: because the compose template names the service key and this module has to
#: provision the matching directory — a drift between the two is a bind mount
#: whose host side nobody created (``tests/deployment/test_spool_mounts.py``
#: asserts the two agree by rendering the template and reading its keys back).
DISPATCH_WORKER_SERVICE_PREFIX = "dispatch-worker"


def dispatch_worker_audit_identities(config):
    """The audit identity of every dispatch worker this deployment renders.

    One subdirectory per WORKER, not one for the service: the workers are
    separate containers writing concurrently, and a shared subdirectory would
    put two writers on one file for no gain — nothing reads the workers'
    records as a single stream.

    Empty when the deployment does not deploy the worker at all, so a stack
    without it provisions nothing.

    :param config: Configuration dictionary
    :type config: dict
    :return: Audit identities, in worker order
    :rtype: list[str]
    """
    deployed = {str(name) for name in (config or {}).get("deployed_services") or []}
    if "dispatch_worker" not in deployed:
        return []
    worker = ((config or {}).get("services") or {}).get("dispatch_worker")
    raw = worker.get("worker_count") if isinstance(worker, dict) else None
    try:
        count = int(raw) if raw is not None else 1
    except (TypeError, ValueError):
        # The template's own `| default(1)` for the same unset/unusable value.
        count = 1
    # `max(count, 1)` is deliberately CONSERVATIVE rather than an exact mirror of
    # the template's `range(1, wc + 1)`, which renders no service at all for a
    # count of 0 or less. Provisioning one directory too many costs an empty
    # directory; provisioning one too few costs a bind source the container
    # runtime creates root-owned, which the dropped process cannot write.
    return [f"{DISPATCH_WORKER_SERVICE_PREFIX}-{i}" for i in range(1, max(count, 1) + 1)]


#: Every service whose audit identity is FIXED — one subdirectory for the
#: service itself rather than one per worker or per person — keyed by the
#: ``deployed_services`` name it is enabled under, valued by its COMPOSE SERVICE
#: KEY (the same rule a dispatch worker's identity follows, so a record traces
#: back to the container that wrote it with no lookup table).
#:
#: Membership is decided by whether the service RECORDS, not by whether it is a
#: container: ``bluesky_web`` runs an interface app of its own
#: (``uvicorn osprey.interfaces.bluesky_web.app:app``), so it carries
#: ``WebAuthMiddleware`` and ``HttpAuditMiddleware`` and records every refused
#: request and every admitted queue mutation — starting and aborting scans
#: included. A recording service missing from this mapping is told no identity,
#: falls through to the container's process account, and writes into a path no
#: bind covers, so its whole trail is discarded with the writable layer at the
#: next ``osprey up``.
#:
#: The auth sidecar is deliberately NOT here: it is rendered by the web-terminal
#: overlay rather than from ``services/``, and provisioned on that path
#: (``web_terminals.provision``) alongside the roster's own identities. A
#: projected service's identity comes from its block's ``audit_identity``
#: (:func:`service_audit_identities`), not from this mapping.
FIXED_SERVICE_AUDIT_IDENTITIES = {
    "server_fleet": "server-fleet",
    "bluesky_web": "bluesky-web",
    "optimizer": "optimizer",
    "optimizer_web": "optimizer-web",
    "change_proposals": "change-proposals",
    "live_switches": "live-switches",
}


def lane_queueserver_audit_identities(config):
    """The audit identity of every lane queueserver this deployment renders.

    The identity is the queueserver's compose key, by the template's own rule:
    ``queueserver`` for the ``bluesky`` lane and ``<lane-with-dashes>-queueserver``
    for every other one. A lane whose worker is external renders no queueserver
    and gets no identity; so does a deployment that does not deploy ``bluesky``.

    :param config: Configuration dictionary
    :type config: dict
    :return: Audit identities, in lane order
    :rtype: list[str]
    """
    deployed = {str(name) for name in (config or {}).get("deployed_services") or []}
    if "bluesky" not in deployed:
        return []
    services = (config or {}).get("services") or {}
    identities = []
    for lane_key in LANE_KEYS:
        if lane_key not in deployed:
            continue
        block = services.get(lane_key)
        if isinstance(block, dict) and block.get("external"):
            continue
        lane = lane_key.replace("_", "-")
        identities.append("queueserver" if lane_key == "bluesky" else f"{lane}-queueserver")
    return identities


def service_audit_identities(config):
    """The fixed audit identity of every recording service this deployment renders.

    The :data:`FIXED_SERVICE_AUDIT_IDENTITIES` half of the identity set, beside
    :func:`dispatch_worker_audit_identities` (which derives one identity per
    worker) and the web overlay's per-user identities, plus the history page's
    when :func:`~osprey.agent_record.config.history_page_deployed`
    holds, then ``services.<key>.audit_identity`` of every deployed service
    whose block carries one, once each: an application's containers share its
    one identity. Each is a path segment, validated where it is provisioned
    (:func:`spool_identity_dir`, :func:`state_identity_dir`,
    :func:`control_target_identity_dir`). Empty when the deployment deploys
    none of them, so a stack without them provisions nothing.

    :param config: Configuration dictionary
    :type config: dict
    :return: Audit identities of the deployed services, in mapping order
    :rtype: list[str]
    """
    deployed = {str(name) for name in (config or {}).get("deployed_services") or []}
    identities = [
        identity
        for service, identity in FIXED_SERVICE_AUDIT_IDENTITIES.items()
        if service in deployed
    ]
    # The history page is derived from the config rather than deployed by
    # name, so its identity follows the same predicate that renders it.
    if history_page_deployed(config):
        identities.append(HISTORY_SERVICE)
    identities.extend(deployed_app_audit_identities(config))
    return list(dict.fromkeys(identities))


def deployed_app_audit_identities(config):
    """``services.<key>.audit_identity`` of every deployed service, to the application holding it.

    The projected half of :func:`service_audit_identities`, kept apart so the
    roster gates can name the application a colliding user would impersonate.
    The owner is the block's ``app`` (an application's containers share its one
    identity), else the service key.

    :param config: Configuration dictionary
    :type config: dict
    :return: ``{identity: application}``, in mapping order
    :rtype: dict[str, str]
    """
    deployed = {str(name) for name in (config or {}).get("deployed_services") or []}
    services = (config or {}).get("services") or {}
    owners: dict[str, str] = {}
    if isinstance(services, Mapping):
        for key, block in services.items():
            if str(key) not in deployed or not isinstance(block, Mapping):
                continue
            identity = block.get("audit_identity")
            if isinstance(identity, str) and identity:
                app = block.get("app")
                owners.setdefault(identity, app if isinstance(app, str) and app else str(key))
    return owners


#: Filename of the marker the build writes at the root of the control-context
#: tree, and the mode it is written with.
#:
#: A reader container is handed the tree as a READ-ONLY bind, and a bind whose
#: host source does not exist is created empty by the container runtime — after
#: which an unprovisioned tree is indistinguishable from a tree in which nobody
#: has narrowed anything, and the chip fails OPEN on exactly the deployment that
#: never provisioned it. The marker is what the tree reader checks first: no
#: marker, no tree, and every owned write refuses ``control_context_unavailable``
#: rather than running unnarrowed.
#:
#: 0640 rather than whatever the umask leaves: the readers are containers running
#: as another uid in the directory's group, and a 0600 marker would have every
#: one of them report a tree that is in fact provisioned. The mode is therefore
#: set explicitly on the descriptor, the same idiom the record writer uses.
#:
#: The reader in ``osprey_connectors.posture_store`` restates the filename rather
#: than importing it: the connectors package may not import the deployment layer.
CONTROL_TREE_MARKER_NAME = ".osprey-control-tree"
CONTROL_TREE_MARKER_MODE = 0o640

#: What the marker says to whoever finds it on the host. A dotfile at the root of
#: a state tree is otherwise indistinguishable from litter, and an operator who
#: deletes it disables every owned write in the deployment.
_CONTROL_TREE_MARKER_TEXT = (
    "This directory is the OSPREY control-context tree, written by `osprey build`.\n"
    "Each subdirectory holds one identity's control-context record.\n"
    "\n"
    "Do not delete this file: a reader that does not find it treats the whole tree\n"
    "as unprovisioned and refuses every owned write, rather than letting a write\n"
    "run as though its owner had narrowed nothing.\n"
)


def control_target_tree_dir(config, repo_root):
    """The control-context tree on the HOST: ``<agent-data root>/control_target``.

    One directory per identity lives under it, and the record inside each is what
    every lane and the dispatch worker read to decide whether a write that
    identity owns has been narrowed to another machine.

    Both halves of the path are read from the source that owns them rather than
    spelled here: ``agent_data.base_dir`` through
    :func:`~osprey_connectors.workspace.agent_data_base_dir`, so a project that
    relocated its agent-data root moves the tree with it; and the WRITER's own
    :data:`~osprey_connectors.posture_store.STATE_DIR_NAME`, so the directory a
    terminal writes its record into and the directory this path provisions cannot
    be spelled apart. A literal either side would leave the bind pointing at a
    path the deploy never creates — which the runtime then creates root-owned,
    failing the chip closed on a deployment that changed nothing about control.

    Anchored through :func:`~osprey_connectors.workspace.anchored_path`, the same
    three-way choice (absolute, home-relative, project-relative) the render and
    the runtime resolver make. A home-relative ``~/state`` is a configured path
    like any other, and joining it under *repo_root* would leave a literal ``~``
    directory beside the real one.

    This is the ONE seam for the tree's path: the build path here and the
    web-stack up path both resolve through it, so the directory one provisions
    and the other binds is the same string on every host.

    :param config: The deployment configuration
    :type config: dict
    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :return: The control-context tree root
    :rtype: pathlib.Path
    """
    # Aliased on import: ``osprey_connectors.workspace`` — already imported here for
    # two other names — exports a ``STATE_DIR_NAME`` of its own, spelled "var".
    # Under one name, folding this constant into that import line is a one-word
    # edit that silently repoints the whole tree at <agent-data root>/var, which
    # is the single class of drift this seam exists to make impossible.
    from osprey_connectors.posture_store import STATE_DIR_NAME as CONTROL_TREE_DIR_NAME
    from osprey_connectors.workspace import agent_data_base_dir, anchored_path

    return anchored_path(agent_data_base_dir(config), Path(repo_root)) / CONTROL_TREE_DIR_NAME


def control_target_identity_dir(config, repo_root, identity):
    """Where *identity*'s control-context record lives on the HOST.

    The control-tree counterpart of :func:`spool_identity_dir`, and validated for
    the same reason: the identity is a path SEGMENT here, and this helper is the
    seam every provisioning caller goes through — an unvalidated ``../../x``
    would drive ``mkdir`` outside the tree entirely, and it would do so on the
    deploy path BEFORE the render's own roster gates get to refuse the
    deployment. Validating at the seam rather than at each caller is what makes
    that unreachable however the identity was obtained.

    :param config: The deployment configuration
    :type config: dict
    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param identity: The identity owning the record — a roster user, a service
        key, a dispatch worker, or the account running the build
    :type identity: str
    :return: That identity's directory under the tree
    :rtype: pathlib.Path
    :raises ValueError: If *identity* is outside the username charset. Every
        fixed identity the framework mints (``dispatch-worker-<n>``,
        ``bluesky-web``) matches; a roster name that does not is a name the lint
        and the render both reject on their own account, with messages that can
        explain it.
    """
    from osprey.deployment.web_terminals.roster import USERNAME_CHARSET_RE

    if not isinstance(identity, str) or not USERNAME_CHARSET_RE.fullmatch(identity):
        raise ValueError(
            f"control-context identity {identity!r} must match "
            f"{USERNAME_CHARSET_RE.pattern!r}: it names a subdirectory of the "
            "control-context tree, so anything else provisions or mounts a "
            "directory outside it"
        )
    return control_target_tree_dir(config, repo_root) / identity


def ensure_control_target_dir(config, repo_root, identity=None, relative_to=None):
    """Provision the control-context tree, or one identity's directory under it.

    The same act, and the same two failures, as :func:`ensure_spool_dir`: a bind
    source the deploy does not create is created by the container runtime
    instead — root-owned under a rootful daemon — after which the terminal's
    dropped ``osprey`` process writes no record at all, every lane and the
    dispatch worker read nothing where the chip should be, and the deployment
    looks healthy while narrowing silently does not hold.

    ``exact=True`` at both levels, unlike the corpus bundles: these directories
    are the framework's, not an operator's, so whatever mode one of them already
    carries carries no intent to preserve. An existing directory here may be at
    any mode an umasked ``mkdir`` leaves — 0755 among them — and merely ADDING
    the sharing bits to that settles at 2775, leaving ``other`` able to list
    (and read through) every identity in the deployment. 2770 is what the
    cross-uid read needs and nothing more: setgid so a record takes the
    directory's group whichever uid wrote it, and no ``other`` triad.

    Non-fatal by construction, like every other directory on the deploy path: a
    directory that cannot be provisioned warns and the deploy continues, because
    a misprovisioned tree fails visibly at the first owned write — with a remedy
    naming this directory — rather than by refusing the whole deploy here.

    A target that is a SYMLINK is refused rather than provisioned, and refused
    here rather than in the shared helper below, for the reasons the guard's own
    comment gives: 2770 is what lets another party plant an entry under an
    identity's name, and the same 2770 on the destination of a followed link is
    setgid group write into a directory outside the tree. That refusal names the
    path and the remedy, which is what an operator needs; it is not what makes
    the identity rung safe, because a name refused by one syscall and acted on by
    the next can be swapped in between. What makes that rung safe is where it is
    provisioned — on a descriptor opened ``O_NOFOLLOW``, in
    :func:`_ensure_control_target_identity_dir`, which also refuses a tree root
    that is itself a link rather than creating identity directories inside its
    destination.

    :param config: The deployment configuration
    :type config: dict
    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param identity: The identity to provision a directory for, or ``None`` for
        the tree root itself
    :type identity: str | None
    :param relative_to: Root to spell the directory against in the INFO line (see
        :func:`ensure_shared_corpus_dir`); ``None`` names it absolutely
    :type relative_to: str | pathlib.Path | None
    :return: The directory's group id, or ``None`` when it could not be
        provisioned, the identity was refused, or the platform reports none
    :rtype: int | None
    """
    if identity is None:
        target = control_target_tree_dir(config, repo_root)
        label, noun = "Control-context tree", "control-context tree"
        consequence = (
            "Records may be unwritable, and every owned write in the deployment then refuses."
        )
    else:
        try:
            target = control_target_identity_dir(config, repo_root, identity)
        except ValueError as e:
            # SKIPPED, not raised, for the reason `ensure_spool_dir`'s seam
            # states: this helper is never the thing that fails a deploy. What
            # matters here is that nothing outside the tree is created on the
            # way there.
            logger.warning(f"Skipping control-context directory provisioning: {e}")
            return None
        label, noun = "Control-context dir", "control-context directory"
        consequence = (
            f"{identity} may be unable to write its control-context record, and "
            "every write it owns elsewhere then refuses."
        )
    if target.is_symlink():
        # `lstat`, not `stat`: the question is what this NAME is, not what it
        # leads to. 2770 makes the tree root writable by a group the deploying
        # account shares with parties other than itself, so an entry named after
        # an identity is something any of them can create — and provisioning by
        # path (`mkdir(exist_ok=True)` then `chmod`, which is how the root rung
        # goes through `_ensure_group_shared_dir`) would set 2770 on whatever
        # destination the deploying account can chmod, handing that shared group
        # setgid write into a directory outside the tree entirely. Refused with
        # the same warn-and-continue posture the marker's ``O_NOFOLLOW`` branch
        # has: the deploy carries on, this directory is simply not provisioned,
        # and the first owned write that needs it says so with a remedy naming
        # it. This is the operator's message, not the closure — a link swapped in
        # after this returns is refused by the open in the identity helper.
        #
        # Refused at this seam rather than inside `_ensure_group_shared_dir`,
        # even though that would cover the helper's other callers too: a symlink
        # there can be legitimate. The corpus bundles and the spool zone may be
        # an operator's, and a bundle pointed onto another filesystem by a link
        # is a normal relocation — refusing it would return no gid for the
        # containers to join and break access on a deploy that changed nothing.
        # The control tree is the framework's own and has no such reading, which
        # is the same distinction `exact=True` above draws about its mode.
        logger.warning(
            f"Skipping {noun} provisioning: {target} is a symlink. The tree root is "
            f"group-writable, so this is an entry the build did not create, and "
            f"provisioning through it would set 2770 on its destination instead. "
            f"Remove the planted entry and re-run `osprey build`. {consequence}"
        )
        return None
    if identity is not None:
        # The rung inside the 2770 root, where a name examined and then acted on
        # is a race; provisioned on a descriptor instead. See the helper.
        return _ensure_control_target_identity_dir(
            target,
            relative_to=relative_to,
            label=label,
            noun=noun,
            consequence=consequence,
        )
    return _ensure_group_shared_dir(
        target,
        relative_to=relative_to,
        label=label,
        noun=noun,
        consequence=consequence,
        exact=True,
    )


def _ensure_control_target_identity_dir(target, *, relative_to, label, noun, consequence):
    """Provision one identity's directory under the tree, on a descriptor.

    This rung does not go through :func:`_ensure_group_shared_dir`, which
    resolves its directory by path at every step — ``is_dir()``, then
    ``mkdir(exist_ok=True)``, then ``os.chmod`` — and follows a link at each of
    them. That is right where the parent is the operator's own and a bundle
    relocated by a link is a normal move. It is not right here: the parent is
    2770 with no sticky bit, so any member of the shared group can create,
    rename or unlink an entry under it, and a name that is examined and then
    acted on by path is a race by construction. A party presenting a real
    directory while the name is examined and swapping a link in before the mode
    is applied would have the deploy put setgid group write on the destination —
    the same escalation the caller's ``lstat`` refuses deterministically, reached
    by winning a race instead.

    So nothing here is reached by a path more than once. ``O_NOFOLLOW`` refuses a
    link in the open that would otherwise have followed it (``ELOOP``, or
    ``ENOTDIR`` where the platform reports it that way), and the mode and the
    group then come off the descriptor, which names the object already: there is
    nothing left to re-resolve between the check and the change.

    That flag constrains the FINAL component only, though, so a descriptor on the
    leaf alone would leave the TREE component resolved afresh by every call that
    named it — and the tree is an entry like any other, one an operator or a
    party with write access in the agent-data root can replace between two of
    them. The tree is therefore opened once, before either act, and the create
    and the open below are made relative to that descriptor: it keeps naming the
    directory the checks examined however the name is repointed afterwards. That
    open is also what makes a link or a non-directory at the tree impossible to
    provision through; the checks in front of it exist to say so in a sentence an
    operator can act on, which a bare ``ENOENT`` at the end does not.

    A refusal, whichever step produces it, is the warn-and-continue posture every
    other directory on the deploy path has. Containment lives here, at the seam
    both provisioning paths reach the tree through, rather than in either caller.

    Exactly :data:`SHARED_CORPUS_DIR_MODE`, never the bits merely added to what
    the directory carries, for the reason :func:`ensure_control_target_dir`
    gives: this directory is the framework's, so whatever mode it already has
    expresses no intent to preserve.

    :param target: The identity directory to provision
    :type target: pathlib.Path
    :param relative_to: Root to spell the directory against in the INFO line
    :type relative_to: str | pathlib.Path | None
    :param label: How the INFO line names this kind of directory
    :type label: str
    :param noun: How the failure WARNING names it
    :type noun: str
    :param consequence: What the operator loses when provisioning failed
    :type consequence: str
    :return: The directory's group id, or ``None`` when it could not be
        provisioned or the platform reports none
    :rtype: int | None
    """
    tree = target.parent
    if tree.is_symlink():
        logger.warning(
            f"Skipping {noun} provisioning: the control-context tree {tree} is a symlink. "
            f"An identity directory created through it would land inside the destination, "
            f"outside the tree and carrying no marker, and every reader refuses a tree it "
            f"cannot find. Remove the planted entry and re-run `osprey build`. {consequence}"
        )
        return None
    if not tree.is_dir():
        logger.warning(
            f"Skipping {noun} provisioning: the control-context tree {tree} is not a "
            f"directory, so there is nothing to provision this directory inside. "
            f"{consequence}"
        )
        return None
    existed = True
    try:
        # The tree is opened ONCE and both acts below are made relative to that
        # descriptor. `O_NOFOLLOW` constrains only the FINAL component of a path,
        # so naming `<tree>/<identity>` in each call would resolve the tree name
        # afresh every time and leave the tree itself a check-then-use — a party
        # able to replace that entry between two of them has the deploy act
        # inside whatever the replacement leads to, whatever the flag does for
        # the leaf. A held descriptor names the directory the checks above
        # examined, for as long as it is open, whatever happens to the name.
        tfd = os.open(tree, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                # No `parents`, and no `exist_ok`: the tree is the caller's to
                # provision, and an existing entry has to reach the `O_NOFOLLOW`
                # open below rather than be re-tested by a path.
                os.mkdir(target.name, SHARED_CORPUS_DIR_MODE, dir_fd=tfd)
                existed = False
            except FileExistsError:
                pass
            fd = os.open(target.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=tfd)
            try:
                current = stat.S_IMODE(os.fstat(fd).st_mode)
                if current != SHARED_CORPUS_DIR_MODE:
                    # The mode argument to `mkdir` is masked by the umask, so a
                    # directory this call created needs the same explicit set as
                    # one it found: 2770 here is a guarantee the readers depend
                    # on, not a request. Only a directory that already EXISTED is
                    # reported — the deploy's own fresh directories are not a
                    # permission change an operator has to be told about.
                    os.fchmod(fd, SHARED_CORPUS_DIR_MODE)
                    if existed:
                        logger.info(
                            f"{label} {_display_path(target, relative_to)}: "
                            f"{current:04o} -> {SHARED_CORPUS_DIR_MODE:04o} "
                            "(setgid, group-writable)"
                        )
                gid = getattr(os.fstat(fd), "st_gid", None)
            finally:
                os.close(fd)
        finally:
            os.close(tfd)
    except OSError as e:
        logger.warning(f"Could not provision {noun} {target}: {e}. {consequence}")
        return None
    logger.debug(f"Provisioned {noun} {target} (gid {gid})")
    return gid


def _control_tree_build_account(config, repo_root):
    """The build account's identity, or ``None`` when it cannot name a directory.

    On a single-user deployment (no per-user web terminals,
    :func:`~osprey.deployment.web_terminals.roster.has_web_terminal_roster`) the
    account is the one operator: who the host launches sign in as, the render's
    ``deployment.host_identity``, which the build stamps and ``osprey web``
    exports (:func:`osprey.agent_record.credentials.export_built_host_identity`).
    Every reader of this answer — the directory provisioned here, the login-tiers
    entry, a panel's single-user alias — must name that same account, or a write
    the terminal's login started is filed under a name its chip does not list.
    A multi-user deployment, and a render that states no host identity (a config
    no build has stamped), keep the account running the build, by the shared
    identity ladder: there the roster names the people, and this entry is only
    the build account's own.

    That account is the one rung of the control tree that no roster and no lint
    governs: the shared ladder rejects only values that break path semantics, on
    the grounds that a stricter allowlist would turn a legitimate account name
    into ``UNKNOWN_IDENTITY``. The tree's own seam is stricter — an identity is a
    directory name here — so a name the ladder accepts and the seam refuses is
    reachable, and it reaches the seam with no roster message behind it that
    could explain itself.

    Refusing it here rather than at the seam is what lets the warning name a
    remedy the operator can act on: the record that account's own process writes
    then lands in a directory the writer creates under whatever umask it has,
    which a reader in another container may be unable to read — and an owned
    write whose control-context record cannot be read refuses.

    ``UNKNOWN_IDENTITY`` is never answered: it is the ladder's word for "no
    account could be named", and a directory, a tier or a panel login under it
    would file a stranger's work under a name every unnamed process shares.

    :param config: The deployment configuration
    :type config: dict
    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :return: The identity to provision a directory for, or ``None``
    :rtype: str | None
    """
    from osprey.agent_record.identities import host_identity
    from osprey.deployment.web_terminals.roster import has_web_terminal_roster
    from osprey_connectors.identity import UNKNOWN_IDENTITY, acting_identity

    single_user = not has_web_terminal_roster(config)
    identity = (host_identity(config) if single_user else None) or acting_identity()
    remedy = (
        "Set deployment.host_identity in profile.yml"
        if single_user
        else "Set OSPREY_AUDIT_IDENTITY before running `osprey build`"
    )
    shape = "a roster-shaped name (lowercase letters and digits, then any of them plus '_' and '-')"
    if identity == UNKNOWN_IDENTITY:
        logger.warning(
            f"No control-context directory is provisioned for the build account: no "
            f"account name could be found for the account running this build. {remedy} "
            f"to {shape} and rebuild."
        )
        return None
    try:
        control_target_identity_dir(config, repo_root, identity)
    except ValueError:
        logger.warning(
            f"No control-context directory is provisioned for the build account "
            f"({identity!r}): the name cannot be a directory under the control-context "
            f"tree. Its own record will be written into a directory created under this "
            f"account's umask, which the lanes and the dispatch worker may be unable to "
            f"read — in which case every write that account owns refuses. {remedy} to "
            f"{shape} and rebuild."
        )
        return None
    return identity


def _ensure_control_tree_marker(tree):
    """Write the group-readable marker that says the tree was provisioned.

    Truncating rather than skipping an existing file, so a marker sitting at a
    narrower mode than the readers need is corrected; the mode is set on the
    DESCRIPTOR, because the mode argument to ``os.open`` is masked by the umask
    and 0640 here is a guarantee the readers depend on, not a request.

    ``O_NOFOLLOW`` because the directory this file lives in is deliberately
    group-writable and the group is shared with parties other than the account
    running the build: any of them can plant a symlink under this name, and
    without the flag the build follows it and truncates whatever the deploying
    account can reach. With it, a planted symlink fails the open with ``ELOOP``,
    which is the warn-and-continue posture the marker already has for every
    other reason it cannot be written.

    :param tree: The control-context tree root
    :type tree: pathlib.Path
    :return: True iff the marker is in place
    :rtype: bool
    """
    marker = Path(tree) / CONTROL_TREE_MARKER_NAME
    try:
        fd = os.open(
            marker,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
            CONTROL_TREE_MARKER_MODE,
        )
        try:
            os.fchmod(fd, CONTROL_TREE_MARKER_MODE)
            os.write(fd, _CONTROL_TREE_MARKER_TEXT.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError as e:
        logger.warning(
            f"Could not write the control-context tree marker {marker}: {e}. "
            "Every owned write in this deployment will refuse "
            "control_context_unavailable until it exists."
        )
        return False
    return True


def render_service_templates(source_dir, config, out_dir):
    """Render a service's non-compose ``.j2`` siblings into its build context.

    The build directory copy deliberately skips every ``.j2`` file, because
    templates are inputs and a container must never receive one unrendered. That
    leaves a service whose container needs a *rendered* config file — the qmd
    sidecar's ``index.yml``, which declares the collections it indexes — with no
    way to produce it. This closes that: any ``.j2`` sitting beside the service's
    ``docker-compose.yml.j2`` is rendered with the same context, dropping the
    extension (``index.yml.j2`` -> ``index.yml``).

    Only the service's own directory is scanned, not its subdirectories.

    :param source_dir: The service's template directory
    :type source_dir: str
    :param config: Configuration dictionary for template rendering
    :type config: dict
    :param out_dir: The service's build context directory
    :type out_dir: str
    :return: Paths of the rendered files, in the order they were rendered
    :rtype: list[str]
    """
    rendered = []
    for name in sorted(os.listdir(source_dir)):
        if not name.endswith(".j2") or name == TEMPLATE_FILENAME:
            continue
        template_path = os.path.relpath(os.path.join(source_dir, name), os.getcwd())
        rendered.append(render_template(template_path, config, out_dir))
        logger.debug(f"Rendered service template: {template_path} -> {out_dir}/{name[:-3]}")
    return rendered


def simulator_log_mount_sources():
    """Each Virtual Accelerator instance's model-log bind source, keyed by instance.

    Spelled relative to the repo root with an explicit ``./``, because that is
    the compose project directory every invocation pins (see
    :func:`compose_base_cmd`). Instance 1 binds the deployment's simulator log
    directory, the stand-in its own subdirectory of it.

    :return: ``{instance key: bind source}``
    :rtype: dict[str, str]
    """
    from osprey.utils.workspace import SIMULATOR_STANDIN_LOG_SUBDIR
    from osprey_connectors.types import STANDIN, VIRTUAL_ACCELERATOR
    from osprey_connectors.workspace import SIMULATOR_LOG_DIR_RELPATH

    base = PurePosixPath(SIMULATOR_LOG_DIR_RELPATH)
    return {
        VIRTUAL_ACCELERATOR: f"./{base}",
        STANDIN: f"./{base / SIMULATOR_STANDIN_LOG_SUBDIR}",
    }


def render_shares_scenario_state(config, repo_root):
    """Whether the render on disk mounts one scenario state into both simulator targets.

    Each simulator target holds a scenario set of its own only once its
    container mounts its own state directory, and the compose file is written
    by ``osprey build`` alone. A render made before instances had sets of their
    own still mounts the first instance's directory into the stand-in, so the
    stand-in follows that set until the deployment is built again. The rendered
    file is the record: what a container reads is what the file mounts.

    :param config: The rendered project config
    :type config: dict
    :param repo_root: The deployment repo root, which every rendered mount
        source is relative to
    :type repo_root: str | pathlib.Path
    :return: ``True`` when a rendered stand-in service mounts a scenario state
        directory other than its own. ``False`` when it mounts its own, and
        when no rendered stand-in service is found
    :rtype: bool
    """
    from osprey.simulation.targets import target_state_dir
    from osprey_connectors.types import STANDIN, TARGET_STANDIN, VIRTUAL_ACCELERATOR

    root = Path(repo_root).expanduser().absolute()
    own = target_state_dir(config, root, TARGET_STANDIN).expanduser().absolute()
    # Only a service that declares where its template lives has a rendered
    # compose file to read; a config that names the instances without one (a
    # deployment that reaches simulators it does not render) shares nothing.
    declared = config.get("services") if isinstance(config, Mapping) else None
    rendered = [
        name
        for name in (VIRTUAL_ACCELERATOR, STANDIN)
        if isinstance(declared, Mapping)
        and isinstance(declared.get(name), Mapping)
        and isinstance(declared[name].get("path"), str)
    ]
    compose_files = dict.fromkeys(
        find_existing_compose_files(config, rendered, quiet=True, base=root)
    )
    for compose_file in compose_files:
        try:
            document = yaml.safe_load((root / compose_file).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        services = document.get("services") if isinstance(document, Mapping) else None
        for service in (services or {}).values() if isinstance(services, Mapping) else ():
            if not isinstance(service, Mapping):
                continue
            environment = service.get("environment")
            if not isinstance(environment, Mapping):
                continue
            if environment.get("VA_INSTANCE") != STANDIN:
                continue
            for volume in service.get("volumes") or []:
                parts = str(volume).split(":")
                if len(parts) >= 2 and parts[1] == _SCENARIO_STATE_CONTAINER_PATH:
                    source = Path(parts[0]).expanduser()
                    source = source if source.is_absolute() else root / source
                    return os.path.normpath(source) != os.path.normpath(own)
    return False


def simulated_target_configured(config):
    """Whether a session on this deployment can be on a simulator target.

    True when the deployment's own control system is the simulator, in either
    venue, or the stand-in, or when the ``va`` or ``standin`` target
    has its connector block. Every such target is served by the composite, in
    process or in a Virtual Accelerator container, and so writes model logs.

    :param config: The rendered project config
    :type config: dict
    :return: Whether any configured target is simulated
    :rtype: bool
    """
    from osprey_connectors.types import (
        SIMULATED_TYPES,
        STANDIN_TYPES,
        TARGET_STANDIN,
        TARGET_VA,
        resolve_control_system_type,
        target_configured,
    )

    section = config.get("control_system") if isinstance(config, Mapping) else None
    try:
        own_type = resolve_control_system_type(section)
    except (TypeError, ValueError):
        own_type = None
    if own_type in (*SIMULATED_TYPES, *STANDIN_TYPES):
        return True
    return any(target_configured(section, target) for target in (TARGET_VA, TARGET_STANDIN))


def ensure_simulator_log_dirs(repo_root, relative_to=None):
    """Provision the simulator's model-log directories before any bind mounts them.

    ``var/simulator/`` and its stand-in subdirectory, each setgid and
    group-writable (see :func:`ensure_shared_corpus_dir`): the Virtual
    Accelerator container and every agent container that runs the composite
    append to the same ``<model>.log`` files under different uids, and the
    setgid group is what they share. Created here, before compose runs, for the
    root-owned-mount-source reason every provisioned bind has.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param relative_to: Root to spell the directories against in the INFO line
    :type relative_to: str | pathlib.Path | None
    :return: The group id of ``var/simulator/``, or ``None`` when it could not
        be provisioned or the platform reports none
    :rtype: int | None
    """
    from osprey.utils.workspace import SIMULATOR_STANDIN_LOG_SUBDIR
    from osprey_connectors.workspace import SIMULATOR_LOG_DIR_RELPATH

    log_dir = Path(repo_root) / SIMULATOR_LOG_DIR_RELPATH
    gid = _ensure_group_shared_dir(
        log_dir,
        relative_to=relative_to,
        label="Simulator log dir",
        noun="simulator log directory",
        consequence="A container may be unable to append to the model logs.",
    )
    _ensure_group_shared_dir(
        log_dir / SIMULATOR_STANDIN_LOG_SUBDIR,
        relative_to=relative_to,
        label="Simulator log dir",
        noun="simulator log directory",
        consequence="The stand-in may be unable to append to its model logs.",
    )
    return gid


def guarded_run_relpath():
    """``var/guarded_run``, the guarded-run root relative to the repo root.

    Spelled from the state-zone name and the runtime's own directory name, so
    the directory the deploy provisions and binds is the one
    :func:`osprey_connectors.run_lock.guarded_run_dir` resolves inside every
    container.

    :return: The repo-relative POSIX path
    :rtype: str
    """
    from osprey.utils.workspace import STATE_DIR_NAME
    from osprey_connectors.run_lock import GUARDED_RUN_DIR

    return f"{STATE_DIR_NAME}/{GUARDED_RUN_DIR}"


def ensure_guarded_run_dirs(repo_root, config, relative_to=None):
    """Provision the guarded-run directory of every target the deployment has.

    ``var/guarded_run/`` and one ``<target>/`` below it per configured control
    target, each setgid and group-writable (see :func:`ensure_shared_corpus_dir`):
    a guarded run's lock is shared by every container of the
    deployment, each under its own uid, and the setgid group is what they
    share. Created here, before compose runs, for the root-owned-mount-source
    reason every provisioned bind has.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param config: The rendered project config
    :type config: dict
    :param relative_to: Root to spell the directories against in the INFO line
    :type relative_to: str | pathlib.Path | None
    :return: The group id of ``var/guarded_run/``, or ``None`` when it could not
        be provisioned or the platform reports none
    :rtype: int | None
    """
    from osprey_connectors.types import configured_targets

    section = config.get("control_system") if isinstance(config, Mapping) else None
    root = Path(repo_root) / guarded_run_relpath()
    provision = {
        "relative_to": relative_to,
        "label": "Guarded-run dir",
        "noun": "guarded-run directory",
        "consequence": "A guarded run may be unable to take its lock.",
    }
    gid = _ensure_group_shared_dir(root, **provision)
    for target in configured_targets(section):
        _ensure_group_shared_dir(root / target, **provision)
    return gid


#: The variable naming, to a web terminal's entrypoint, where the saved value
#: sets of the screen viewer are mounted.
VALUE_SETS_DIR_ENV_VAR = "OSPREY_CANOPY_VALUE_SETS_DIR"


def canopy_value_sets_relpath():
    """``var/canopy_value_sets``, the saved value sets' root relative to the repo root.

    Spelled from the state-zone name and the store's own directory name, so
    the directory the deploy provisions and binds is the one
    :func:`osprey.integrations.canopy.value_sets.value_sets_dir` resolves
    inside every web terminal.

    :return: The repo-relative POSIX path
    :rtype: str
    """
    from osprey.integrations.canopy.value_sets import VALUE_SETS_DIR
    from osprey.utils.workspace import STATE_DIR_NAME

    return f"{STATE_DIR_NAME}/{VALUE_SETS_DIR}"


def ensure_canopy_value_set_dirs(repo_root, config, relative_to=None):
    """Provision the saved-value-set directory of every target the deployment has.

    ``var/canopy_value_sets/`` and one ``<target>/`` below it per configured
    control target, each setgid and group-writable (see
    :func:`ensure_shared_corpus_dir`): a set a screen saves on one web
    terminal is the set a restore on another reads, each terminal under its
    own uid, and the setgid group is what they share. Created here, before
    compose runs, for the root-owned-mount-source reason every provisioned
    bind has.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param config: The rendered project config
    :type config: dict
    :param relative_to: Root to spell the directories against in the INFO line
    :type relative_to: str | pathlib.Path | None
    :return: The group id of ``var/canopy_value_sets/``, or ``None`` when it
        could not be provisioned or the platform reports none
    :rtype: int | None
    """
    from osprey_connectors.types import configured_targets

    section = config.get("control_system") if isinstance(config, Mapping) else None
    root = Path(repo_root) / canopy_value_sets_relpath()
    provision = {
        "relative_to": relative_to,
        "label": "Saved-value-set dir",
        "noun": "saved-value-set directory",
        "consequence": "A screen may be unable to save or restore a set of values.",
    }
    gid = _ensure_group_shared_dir(root, **provision)
    for target in configured_targets(section):
        _ensure_group_shared_dir(root / target, **provision)
    return gid


def configured_canopy_screen_sets(config, repo_root):
    """The screen sets a deployment's config declares for the screen viewer.

    ``web.panels.canopy.screen_sets`` of the DEPLOY config, read through the
    one reader the build judges it with
    (:func:`osprey.integrations.canopy.library.declared_screen_sets`): the
    sets that are well-formed, in the order written. The build has refused
    the rest.

    :param config: The parsed deploy config
    :type config: dict
    :param repo_root: The deployment repo root a relative directory is read against
    :type repo_root: str | pathlib.Path
    :return: The declared sets
    :rtype: tuple[osprey.integrations.canopy.library.ScreenSet, ...]
    """
    from osprey.integrations.canopy import LIBRARY_SUBPATH
    from osprey.integrations.canopy.library import configured_screen_sets

    return configured_screen_sets(config, repo_root, Path(repo_root) / LIBRARY_SUBPATH)


def canopy_screen_set_mounts(config, container_project_dir):
    """The read-only binds that serve the declared screen sets to one web terminal.

    One compose volume string per set of ``web.panels.canopy.screen_sets``:
    the host directory, bound at ``screens/<folder>/`` of the screen library
    below *container_project_dir*, which is where the terminal's CANOPY reads
    its library (:data:`osprey.integrations.canopy.LIBRARY_SUBPATH`). The
    viewer then lists the set as one more folder of the library, and a screen
    of it has the id ``<folder>/<path>``. Reads no filesystem. A directory
    written with an environment reference is passed on as written, for the
    compose runtime to read.

    :param config: The parsed deploy config
    :type config: dict
    :param container_project_dir: The terminal's in-container project root
    :type container_project_dir: str
    :return: Compose volume strings, in the order the sets are written
    :rtype: list[str]
    """
    from osprey.integrations.canopy import LIBRARY_SUBPATH
    from osprey.integrations.canopy.library import SCREENS_DIRNAME

    screens = PurePosixPath(container_project_dir) / LIBRARY_SUBPATH.as_posix() / SCREENS_DIRNAME
    return [
        "{}:{}:ro".format(
            screen_set.source
            if screen_set.path is None
            else repo_relative_mount_source(screen_set.source),
            (screens / screen_set.name).as_posix(),
        )
        for screen_set in configured_canopy_screen_sets(config, ".")
    ]


def ensure_canopy_screen_set_dirs(repo_root, config):
    """Create the directory of every declared screen set the host does not hold yet.

    Every web terminal that shows the screen viewer binds each set's directory
    read-only, and a missing bind source either stops the container (podman)
    or is created root-owned by the daemon (docker), where the facility's own
    tooling could then not write the set. So the web-terminal deploy creates
    a missing directory, empty, before compose runs (the start verbs are
    as-built, so the build is not the place), and warns about a set with no
    screen in it: the terminals start, the viewer shows an empty folder, and a home
    screen of that set falls back to the library's first screen. Writing the
    set is the facility's job and needs no restart. A directory that cannot be
    created warns and the deploy goes on.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param config: The parsed deploy config
    :type config: dict
    :return: The directories of the declared sets, created or found
    :rtype: list[pathlib.Path]
    """
    from osprey.integrations.canopy.library import SCREEN_SETS_KEY, SCREEN_SUFFIX

    found = []
    for screen_set in configured_canopy_screen_sets(config, repo_root):
        if screen_set.path is None:
            continue
        try:
            screen_set.path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning(
                f"Screen set {screen_set.name!r} ({SCREEN_SETS_KEY}): cannot create "
                f"{screen_set.path}: {exc}. Every web terminal that shows the screen viewer "
                "binds it and may not start."
            )
            continue
        found.append(screen_set.path)
        holds_a_screen = any(
            name.endswith(SCREEN_SUFFIX)
            for _directory, _subdirs, names in os.walk(screen_set.path)
            for name in names
        )
        if not holds_a_screen:
            logger.warning(
                f"Screen set {screen_set.name!r} ({SCREEN_SETS_KEY}): {screen_set.path} holds "
                "no screen. The viewer shows an empty folder until the set is written there; "
                "a running terminal sees it without a restart."
            )
    return found


#: The holders' write-ledger directory under the state zone: where a program's
#: connector child spends its authorization's steps, and where the holder
#: writes the requests a person approves. One directory per deployment; a
#: program container binds it read-write as ``OSPREY_WRITE_LEDGER_DIR``.
WRITE_LEDGER_DIR_NAME = "write_ledger"

#: Where a program's container writes its ledgers and requests: a READ-WRITE
#: bind of ``var/write_ledger``, named to it as ``OSPREY_WRITE_LEDGER_DIR``.
#: Outside the container's ``var/``, as the terminals' requests bind is, and
#: beside it: under a bound control-context tree a program with no ledger
#: directory has every write refused ``auth_unreadable``.
WRITE_LEDGER_CONTAINER_DIR = "/opt/osprey/write_authorization/ledger"

#: Where a web terminal sees the holders' requests: a READ-ONLY bind of
#: ``var/write_ledger/requests``, named to it as ``OSPREY_WRITE_REQUESTS_DIR``.
#: Outside the container's ``var/``, so the entrypoint's hand-back sweep never
#: reaches a read-only bind.
WRITE_REQUESTS_CONTAINER_DIR = "/opt/osprey/write_authorization/requests"

#: Where a web terminal sees the holders' whole ledger directory: a READ-ONLY
#: bind of ``var/write_ledger``, named as ``OSPREY_WRITE_LEDGER_VIEW_DIR``. The
#: programs' self-issued grants are there (with their ledgers and requests,
#: nothing else): an approval refuses a channel one of them holds, the chip
#: lists the ones that name its login, and a grant whose ledger shows its lease
#: lapsed or its steps spent is shown ended. Never the holder's
#: ``OSPREY_WRITE_LEDGER_DIR``: a terminal writes nothing there.
WRITE_LEDGER_VIEW_CONTAINER_DIR = "/opt/osprey/write_authorization/ledger_view"


def write_ledger_relpath():
    """``var/write_ledger``, the holders' ledger directory relative to the repo root.

    :return: The repo-relative POSIX path
    :rtype: str
    """
    from osprey.utils.workspace import STATE_DIR_NAME

    return f"{STATE_DIR_NAME}/{WRITE_LEDGER_DIR_NAME}"


def write_requests_relpath():
    """``var/write_ledger/requests``: the requests every web terminal reads.

    :return: The repo-relative POSIX path
    :rtype: str
    """
    from osprey_connectors.write_authorization import REQUESTS_DIR_NAME

    return f"{write_ledger_relpath()}/{REQUESTS_DIR_NAME}"


def ensure_write_ledger_dirs(repo_root, relative_to=None):
    """Provision the holders' ledger directory and its requests directory.

    ``var/write_ledger/`` and ``var/write_ledger/requests/``, setgid and
    group-writable (see :func:`ensure_shared_corpus_dir`): a program's
    container writes its ledgers, requests and self-issued grants there under
    its own uid, and every web terminal reads them through read-only binds
    under another. Created here, before compose runs, for the root-owned-mount-source
    reason every provisioned bind has.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param relative_to: Root to spell the directories against in the INFO line
    :type relative_to: str | pathlib.Path | None
    :return: The group id of ``var/write_ledger/``, or ``None`` when it could
        not be provisioned or the platform reports none
    :rtype: int | None
    """
    provision = {
        "relative_to": relative_to,
        "label": "Write-ledger dir",
        "noun": "write-ledger directory",
        "consequence": "A program may be unable to ask for or spend a write authorization.",
    }
    gid = _ensure_group_shared_dir(Path(repo_root) / write_ledger_relpath(), **provision)
    _ensure_group_shared_dir(Path(repo_root) / write_requests_relpath(), **provision)
    return gid


#: The settings-change request store's directory under the state zone: every
#: login's requests and the admins' decisions on them. Outside the render and
#: the source zone, so a rebuild or redeploy keeps it.
SETTINGS_CHANGES_DIR_NAME = "settings_changes"

#: Where a web terminal sees the request store: the root its own binds of
#: ``var/settings_changes`` nest under, named to it as
#: :data:`osprey.settings_changes.store.STORE_ROOT_ENV`. Outside the
#: container's ``var/``, so the entrypoint's hand-back sweep never reaches a
#: read-only bind.
SETTINGS_CHANGES_CONTAINER_DIR = "/opt/osprey/settings_changes"


def settings_changes_relpath():
    """``var/settings_changes``, the request store's root relative to the repo root.

    :return: The repo-relative POSIX path
    :rtype: str
    """
    from osprey.utils.workspace import STATE_DIR_NAME

    return f"{STATE_DIR_NAME}/{SETTINGS_CHANGES_DIR_NAME}"


def ensure_settings_changes_dirs(repo_root, logins=(), relative_to=None):
    """Provision the request store's root, its two sides, and each login's directories.

    ``var/settings_changes/{changes,decisions}/`` and, per login,
    ``changes/<login>/`` and ``decisions/<login>/``, each setgid and
    group-writable (see :func:`ensure_shared_corpus_dir`), each holding the
    side's ``.lock`` file: a login's terminal writes its own requests and reads
    its own decisions through read-only binds, where it can lock the
    provisioned lock file but never create one. Created here, before compose
    runs, for the root-owned-mount-source reason every provisioned bind has. A
    login that is not a store name is skipped; its terminal has no tray.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param logins: The roster logins to provision directories for
    :type logins: Iterable[str]
    :param relative_to: Root to spell the directories against in the INFO line
    :type relative_to: str | pathlib.Path | None
    :return: The group id of ``var/settings_changes/``, or ``None`` when it
        could not be provisioned or the platform reports none
    :rtype: int | None
    """
    from osprey.settings_changes.store import CHANGES_DIR, DECISIONS_DIR, LOCK_NAME, valid_name

    provision = {
        "relative_to": relative_to,
        "label": "Settings-change store dir",
        "noun": "settings-change store directory",
        "consequence": "A person may be unable to stage, send or follow a settings change.",
    }
    root = Path(repo_root) / settings_changes_relpath()
    gid = _ensure_group_shared_dir(root, exact=True, **provision)
    for side in (CHANGES_DIR, DECISIONS_DIR):
        _ensure_group_shared_dir(root / side, exact=True, **provision)
    for login in logins:
        if not valid_name(login):
            logger.warning(f"Login {login!r} is not a store name; its terminal gets no tray.")
            continue
        for side in (CHANGES_DIR, DECISIONS_DIR):
            directory = root / side / login
            _ensure_group_shared_dir(directory, exact=True, **provision)
            lock = directory / LOCK_NAME
            try:
                lock.touch(exist_ok=True)
                lock.chmod(0o660)
            except OSError as exc:
                logger.warning(f"Could not provision {lock}: {exc}")
    return gid


#: The live-switch store's directory under the state zone: one directory per
#: admin login, holding that admin's own-login switch record and its history.
#: Outside the render and the source zone, so a switch-off survives a rebuild
#: or redeploy.
LIVE_SWITCHES_DIR_NAME = "live_switches"

#: Where the store is seen inside a container, named to it as
#: :data:`osprey.interfaces.live_switches.STORE_ROOT_ENV`: the whole store in
#: the live-switches service, the admin's own login directory in that admin's
#: terminal. Outside the container's ``var/``, so the entrypoint's hand-back
#: sweep never reaches a read-only bind.
LIVE_SWITCHES_CONTAINER_DIR = "/opt/osprey/live_switches"


def live_switches_relpath():
    """``var/live_switches``, the live-switch store's root relative to the repo root.

    :return: The repo-relative POSIX path
    :rtype: str
    """
    from osprey.utils.workspace import STATE_DIR_NAME

    return f"{STATE_DIR_NAME}/{LIVE_SWITCHES_DIR_NAME}"


def ensure_live_switches_dirs(repo_root, admins=(), relative_to=None):
    """Provision the live-switch store's root and each admin login's directory.

    ``var/live_switches/`` and, per admin login, ``<login>/`` holding the
    ``.lock`` file, each setgid and group-writable (see
    :func:`ensure_shared_corpus_dir`). The service writes a login's directory
    but never creates one; an admin's terminal binds its own directory
    read-only, where it can lock the provisioned lock file but never create
    one. Created here, before compose runs, so the container runtime never
    creates a root-owned bind source. A login that is not a store name is
    skipped; its terminal has no live switch.

    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param admins: The admin logins to provision a directory for
    :type admins: Iterable[str]
    :param relative_to: Root to spell the directories against in the INFO line
    :type relative_to: str | pathlib.Path | None
    :return: The group id of ``var/live_switches/``, or ``None`` when it could
        not be provisioned or the platform reports none
    :rtype: int | None
    """
    from osprey.interfaces.live_switches.store import LOCK_NAME
    from osprey.settings_changes.store import valid_name

    provision = {
        "relative_to": relative_to,
        "label": "Live-switch store dir",
        "noun": "live-switch store directory",
        "consequence": "An admin may be unable to turn a check off or back on for their login.",
    }
    root = Path(repo_root) / live_switches_relpath()
    gid = _ensure_group_shared_dir(root, exact=True, **provision)
    for login in admins:
        if not valid_name(login):
            logger.warning(
                f"Login {login!r} is not a store name; its terminal gets no live switch."
            )
            continue
        directory = root / login
        _ensure_group_shared_dir(directory, exact=True, **provision)
        lock = directory / LOCK_NAME
        try:
            lock.touch(exist_ok=True)
            lock.chmod(0o660)
        except OSError as exc:
            logger.warning(f"Could not provision {lock}: {exc}")
    return gid


def roster_admins(config, repo_root, layer_root=None):
    """The roster logins that are settings admins.

    Every card whose render is a settings admin's
    (:func:`osprey.deployment.web_terminals.artifacts.settings_admin_renders`),
    the same set whose terminals the web-terminal render binds the live-switch
    directories into; empty with no roster.

    :param config: The deployment configuration
    :type config: dict
    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :param layer_root: Where a build in flight has rendered its renders;
        ``None`` reads the published build zone
    :type layer_root: str or None
    :return: Admin logins, in roster order
    :rtype: list[str]
    """
    from osprey.deployment.web_terminals.artifacts import settings_admin_renders
    from osprey.deployment.web_terminals.roster import resolve_cards

    web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
    cards = resolve_cards(web_terminals, config.get("registry") or {}, strict=False)
    if not cards:
        return []
    admin_renders = settings_admin_renders(config, Path(repo_root), layer_root)
    return [card["name"] for card in cards if card.get("render") in admin_renders]


#: The services that admit admins only, through the shared check
#: (:func:`osprey.interfaces.common_middleware.admin_owner`).
_ADMIN_GATED_SERVICES = frozenset({"optimizer_web", "live_switches", "change_proposals"})


def settings_admins(config, service_key, layer_root=None):
    """The logins an admin-gated service admits: its ``OSPREY_SETTINGS_ADMINS``.

    One answer for every service in :data:`_ADMIN_GATED_SERVICES`, whichever
    logins its panel is shown to:

    * on a roster, the admin logins (:func:`roster_admins`), read from the
      renders of the build in progress;
    * with no roster, the single user while the deployment is reachable from
      its own machine only: ``deployment.bind_address``, where the services are
      published, and ``web_terminal.host``, where ``osprey web`` listens, are
      both loopback. Nobody when either is a network interface: the
      deployment-wide secret then no longer shows that the caller is at this
      machine. An address given to ``osprey web --host`` is not known here.

    An empty list admits nobody.

    :param config: The deployment configuration
    :type config: dict
    :param service_key: The service being rendered (``services.<k>``)
    :type service_key: str
    :param layer_root: Where a build in flight has rendered its renders;
        ``None`` reads the published build zone
    :type layer_root: str or None
    :return: Admin logins, in roster order; empty for every other service
    :rtype: list[str]
    """
    from osprey.deployment.qmd_service import is_loopback_bind, resolve_bind_address
    from osprey.deployment.web_terminals.roster import as_dict, has_web_terminal_roster

    if service_key not in _ADMIN_GATED_SERVICES:
        return []
    repo_root = resolve_repo_root(config)
    if has_web_terminal_roster(config):
        return roster_admins(config, repo_root, layer_root)
    if not is_loopback_bind(resolve_bind_address(config)):
        return []
    terminal_host = as_dict(config.get("web_terminal")).get("host")
    if terminal_host and not is_loopback_bind(str(terminal_host)):
        return []
    account = _control_tree_build_account(config, repo_root)
    return [account] if account else []


def provision_live_switches(config, repo_root):
    """Provision the live-switch store for this deployment, before compose runs.

    The one helper the build, ``up``'s start path and every roster verb that
    re-renders terminals call: the store's root when the live-switches service
    is deployed or an admin's terminal will bind it, and each admin login's
    directory with its ``.lock``. A deployment with neither gets nothing.

    :param config: The deployment configuration
    :type config: dict
    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    :return: The admin logins provisioned
    :rtype: list[str]
    """
    admins = roster_admins(config, repo_root)
    deployed = {str(name) for name in config.get("deployed_services") or []}
    if admins or "live_switches" in deployed:
        ensure_live_switches_dirs(repo_root, admins, relative_to=repo_root)
    return admins


def _ensure_agent_data_structure(config):
    """Ensure the agent-data directory and subdirectories exist before deployment.

    This function creates the agent data directory structure based on the configuration
    to prevent Docker/Podman mount failures when containers try to mount non-existent
    directories. The root comes from ``agent_data.base_dir`` — ``var/agent_data``
    under the repo root unless a profile moved it; each subdirectory below
    is created only when ``file_paths`` declares its name, so the created structure
    matches what :func:`osprey_connectors.config.get_agent_dir` resolves at runtime. The
    scenario state directory is the one addition outside ``file_paths``, created only
    for a Virtual Accelerator deployment — the one compose service that mounts it.
    The control-context tree is the other: its root, its marker and one directory
    per identity that owns a record are provisioned here because every container
    that reads the tree binds it READ-ONLY and so can create none of them.

    :param config: Configuration dictionary containing agent_data and file_paths settings
    :type config: dict
    """
    from osprey.simulation.targets import deployed_simulator_targets, target_state_dir
    from osprey_connectors.types import VIRTUAL_ACCELERATOR
    from osprey_connectors.workspace import agent_data_base_dir, anchored_path

    # Get file paths configuration
    file_paths = config.get("file_paths", {})
    project_root = config.get("project_root", ".")

    # Create main agent data directory, anchored the same three-way way every
    # runtime resolver anchors it: joining the configured value under the repo
    # root instead would leave a home-relative `~/state` as a literal `~`
    # directory inside the repo, beside the real root the runtime then uses.
    agent_data_path = anchored_path(agent_data_base_dir(config), Path(project_root))
    agent_data_path.mkdir(parents=True, exist_ok=True)

    # Create all configured subdirectories
    subdirs = [
        "registry_exports_dir",
    ]

    for subdir_key in subdirs:
        if subdir_key in file_paths:
            subdir_name = file_paths[subdir_key]
            subdir_path = agent_data_path / subdir_name
            subdir_path.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Created agent data subdirectory: {subdir_path}")

    # The Virtual Accelerator's compose service bind-mounts the scenario state
    # directory read-only. Pre-create it for the same reason as the root above:
    # left to the container runtime, a rootful daemon creates the missing mount
    # source root-owned, and `osprey sim apply` on the host — which owns that
    # file — can then no longer write it.
    # `or []` rather than a default: a present-but-null `deployed_services:` is a
    # normal hand-edited shape, and `get(..., [])` returns None for it.
    #
    # Resolved through the same helper the mount source is rendered from, not by
    # joining the agent-data root here: the two agree only while
    # `simulation.state_dir` is unset, and a project that sets it would have the
    # directory pre-created in one place and mounted from another — leaving the
    # real mount source to the container runtime, which is exactly the
    # root-owned-directory failure this block exists to prevent.
    #
    # One directory per simulator target the deployment runs: each mounts its
    # own, and the stand-in's is a subdirectory of the first instance's.
    for target in deployed_simulator_targets(config):
        state_path = target_state_dir(config, Path(project_root), target)
        state_path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Created scenario state directory: {state_path}")

    # The simulator's model-log directories, bound read-write into every
    # container that runs the composite: the Virtual Accelerator instances, and
    # the agent containers whenever a simulated target is configured.
    deployed = {str(name) for name in config.get("deployed_services") or []}
    if VIRTUAL_ACCELERATOR in deployed or simulated_target_configured(config):
        ensure_simulator_log_dirs(project_root, relative_to=project_root)

    # The guarded-run directories, bound read-write into every container that
    # runs the agent, whatever the deployment's targets are.
    ensure_guarded_run_dirs(project_root, config, relative_to=project_root)

    # The screen viewer's saved value sets, bound read-write into every web
    # terminal: a set saved on one console is restored on another.
    ensure_canopy_value_set_dirs(project_root, config, relative_to=project_root)

    # The holders' write ledger and its requests, bound read-only into every
    # web terminal (the requests) and read-write into a program that asks.
    ensure_write_ledger_dirs(project_root, relative_to=project_root)

    # The settings-change request store's root and its two sides; each roster
    # login's own directories are added on the web-stack up path.
    ensure_settings_changes_dirs(project_root, relative_to=project_root)

    # The live-switch store's root, and each admin login's directory in it.
    provision_live_switches(config, project_root)

    # The facility-knowledge bundle, for the same root-owned-mount-source reason
    # as the scenario state directory above — the qmd sidecar binds it READ-ONLY
    # and so could never create it — plus the shared-group mode the multi-user
    # case needs, which ensure_shared_corpus_dir sets. It is provisioned here
    # rather than only on the web-terminal path, because a single-user deployment
    # mounts the same directory into the sidecar and must not be left to the
    # container runtime either.
    bundle_dir = resolve_facility_bundle_dir(config, project_root)
    if bundle_dir is not None:
        ensure_shared_corpus_dir(bundle_dir, relative_to=project_root)

    # Each recording service's spool and state directories — one per dispatch
    # worker, plus the fixed identity of every other service that records — and
    # each deployed bridge's. The worker's container drops to `osprey` before it
    # writes anything, so a runtime-created root-owned bind source would leave
    # every record it tried to write failing inside a container nobody is
    # watching; the gid the entrypoint's group step reads is read OFF these
    # directories, so they have to exist before the container starts — which is
    # here, on the build path every deploy runs through. And agent-record —
    # another uid — deletes what it ingested from the spool.
    from osprey.agent_record.identities import bridge_identities, host_identity

    for identity in (
        *dispatch_worker_audit_identities(config),
        *service_audit_identities(config),
        *lane_queueserver_audit_identities(config),
        *bridge_identities(config),
    ):
        ensure_spool_dir(project_root, identity, relative_to=project_root)
        ensure_state_dir(project_root, identity, relative_to=project_root)
    # The host build's sessions append under the identity the deployment
    # records them as; a host process runs as the deploying account, but
    # agent-record in its container must still be able to delete there.
    recorded_host = host_identity(config)
    if recorded_host is not None:
        ensure_spool_dir(project_root, recorded_host, relative_to=project_root)
    # Each application container's declared state directory, inside its
    # identity's state zone, for the same reason.
    ensure_app_state_dirs(config, project_root, relative_to=project_root)

    # The control-context tree, for the spool zone's reason and one of its own.
    # Every container that has to judge an owned write binds the tree READ-ONLY,
    # so none of them can create a directory the deploy left out — and a bind
    # source that does not exist is created empty by the container runtime, after
    # which an unprovisioned tree is indistinguishable from a tree in which
    # nobody has narrowed anything. The marker is what tells those apart, so it
    # is written with the root rather than on any later path.
    #
    # Gated on the root actually being there: an identity directory under a root
    # that could not be made cannot be made either, and a warning per identity
    # buries the one line that names the cause. `is_dir()` follows links, so the
    # refusal the seam makes for a planted root — a name the build did not
    # create — has to be repeated here, or the marker and every identity
    # directory would still be written inside whatever that name leads to.
    tree = control_target_tree_dir(config, project_root)
    ensure_control_target_dir(config, project_root, relative_to=project_root)
    if tree.is_dir() and not tree.is_symlink():
        _ensure_control_tree_marker(tree)
        # One directory per identity that owns a record: every identity the
        # render assigns an ``OSPREY_AUDIT_IDENTITY`` to, plus the account
        # running the build. That account is on the list because in a single-user
        # deployment no roster names it and it is nonetheless the one whose chip
        # every lane and the dispatch worker read — so its directory has to carry
        # the setgid group the worker's entrypoint joins, which is true of a
        # directory provisioned here and not of one the record writer creates
        # later under whatever umask the deploying account happens to have.
        #
        # De-duplicated because the build may itself run under one of the render's
        # own identities, and the same directory reported twice reads as two.
        build_account = _control_tree_build_account(config, project_root)
        identities = dict.fromkeys(
            (
                *dispatch_worker_audit_identities(config),
                *service_audit_identities(config),
                *((build_account,) if build_account is not None else ()),
            )
        )
        for identity in identities:
            ensure_control_target_dir(config, project_root, identity, relative_to=project_root)

    # The ARIEL qmd mirror, for the same reasons: the sidecar binds it
    # read-only, so a missing directory would be created root-owned by the
    # runtime and the host exporter could never write it; and in a multi-user
    # deployment every entitled web terminal's exporter writes into it too, so
    # it needs the shared-group mode the bundle has.
    mirror_dir = resolve_ariel_mirror_dir(config, project_root)
    if mirror_dir is not None:
        ensure_shared_corpus_dir(mirror_dir, relative_to=project_root)

    logger.debug(f"Ensured agent data structure exists at: {agent_data_path}")


#: Basenames of the service directories whose build context carries the channel
#: snapshot: each of these sidecars serves it at /channels, to the plan form and
#: to the optimizer's environment form. The per-user CANOPY panel reads its own
#: copy, the one :func:`stage_web_terminal_channel_snapshot` writes for the web
#: terminals.
_CHANNEL_SNAPSHOT_SERVICES = frozenset({"bluesky_web", "optimizer_web"})

#: Basename of the archiver recorder's service directory.
ARCHIVER_RECORDER_SERVICE = "archiver_recorder"

#: The ``deployed_services`` entry of the archiver store, whose history the
#: archive job writes.
ARCHIVER_STORE_SERVICE = "mongodb"

#: ``osprey_connectors.types.NO_ARCHIVER``, the archiver type of a deployment
#: that keeps no history. The released connectors floor does not carry the name
#: yet; import it from there once the floor does.
NO_ARCHIVER = "no_archiver"

#: Filename the services' /channels routes read from their mounted snapshot.
CHANNEL_SNAPSHOT_FILENAME = "channels.json"

#: Where the web terminals' copy of the channel snapshot lives, relative to the
#: build directory: outside every service directory, because it belongs to no
#: service. ``render_web_terminals`` bind-mounts it read-only into each web
#: container when, and only when, the file is there.
WEB_TERMINAL_CHANNEL_SNAPSHOT = Path("web_terminals") / CHANNEL_SNAPSHOT_FILENAME


def _write_channel_snapshot(config, snapshot_path):
    """Write the build's channel snapshot to ``snapshot_path``, or remove a stale one.

    One decision (:func:`compute_channel_snapshot`) for every copy the build
    writes. When the decision is not to emit, a file left at ``snapshot_path``
    by an earlier build is removed, so a reused directory cannot keep a
    snapshot the decision revoked.

    :return: True iff a snapshot was written
    :rtype: bool
    """
    decision = compute_channel_snapshot(config)
    if not decision.emit:
        try:
            os.remove(snapshot_path)
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.warning(f"Could not remove the stale channel snapshot {snapshot_path}: {e}")
        return False

    try:
        os.makedirs(os.path.dirname(snapshot_path) or ".", exist_ok=True)
        with open(snapshot_path, "w") as f:
            json.dump(decision.channels, f)
    except OSError as e:
        logger.warning(f"Could not write the channel snapshot to {snapshot_path}: {e}")
        return False
    logger.debug(f"Wrote channel snapshot ({decision.count} channels) to {snapshot_path}")
    return True


def stage_web_terminal_channel_snapshot(config, build_dir):
    """Write the web terminals' channel snapshot under ``build_dir``; report success.

    ``osprey build`` calls this once per build, with the config the services
    render used, so the per-user CANOPY panel serves the same addresses the
    bluesky_web sidecar does. The file goes to
    :data:`WEB_TERMINAL_CHANNEL_SNAPSHOT` below ``build_dir``; a stale copy is
    removed when the decision is not to emit.

    :param config: Full project configuration dictionary
    :type config: dict
    :param build_dir: The build directory being rendered
    :type build_dir: str | os.PathLike
    :return: True iff a snapshot was written
    :rtype: bool
    """
    return _write_channel_snapshot(config, os.path.join(build_dir, WEB_TERMINAL_CHANNEL_SNAPSHOT))


def _stage_channel_snapshot(config, source_dir, out_dir):
    """Write the channel snapshot into a serving service's build context; report success.

    Only ``_CHANNEL_SNAPSHOT_SERVICES`` serve the snapshot, so
    every other service render skips the database load entirely and reports
    False. The boolean
    return is the value the render context's ``channel_snapshot`` key carries —
    fail-closed exactly like dev_mode's wheel gating: the compose template may
    only mount a file that was actually written. When the decision is not to
    emit, a snapshot left in ``out_dir`` by an earlier build is removed, so an
    incremental rebuild (which reuses the directory) cannot keep a stale one.

    :param config: Full project configuration dictionary
    :type config: dict
    :param source_dir: Service source directory being rendered
    :type source_dir: str
    :param out_dir: The service's build context directory
    :type out_dir: str
    :return: True iff a snapshot was successfully written into ``out_dir``
    :rtype: bool
    """
    if os.path.basename(source_dir) not in _CHANNEL_SNAPSHOT_SERVICES:
        return False

    return _write_channel_snapshot(config, os.path.join(out_dir, CHANNEL_SNAPSHOT_FILENAME))


def _service_key(source_dir):
    """The service key a render under *source_dir* defaults to: its directory basename."""
    return os.path.basename(os.path.normpath(source_dir))


def _panel_grant(config, service_key, layer_root=None):
    """The ``panel_grant`` context value of one service render.

    ``{credentials}`` off the roster-grant table
    (:func:`osprey.deployment.web_terminals.roster.service_panel_grant`) for the
    service holding a panel's grant, no credentials for every other render.
    A single-user alias names the account running the build
    (:func:`_control_tree_build_account`).
    Resolved here, in the services render, because a panel's service is part of
    the SERVICES compose project — the web-terminal overlay is brought up by
    its own single-file invocation
    (:func:`osprey.deployment.web_terminals.provision.web_stack_compose_cmd`),
    so a fragment there would never merge into the service.

    Entitlement is read off the renders' rendered ``config.yml`` files.
    ``osprey build`` — the one verb that renders this file; the start verbs are
    as-built — has those renders in its staging tree, not yet at
    ``<repo>/build``, and names that tree as ``layer_root`` so the walk reads
    the renders this build made rather than the previous build's.

    :param config: Full project configuration dictionary
    :type config: dict
    :param service_key: The service being rendered (``services.<k>``)
    :type service_key: str
    :param layer_root: Where a build in flight has rendered its renders;
        ``None`` reads the published build zone
    :type layer_root: str or None
    :return: ``{"credentials": [{var, source, owner, required}, ...]}``
    :rtype: dict
    """
    from osprey.deployment.web_terminals.roster import service_panel_grant

    repo_root = resolve_repo_root(config)
    return service_panel_grant(
        config,
        repo_root,
        service_key,
        layer_root,
        build_account=lambda: _control_tree_build_account(config, repo_root),
    )


def _connection_ca_bundles(config, source_dir):
    """The host CA files this service's container reads through a connection block.

    Each is bind-mounted read-only at the same path by the service's compose
    template, so a block's ``tls.ca_bundle`` names one file on the host and in
    the container. A dispatch worker opens the SELECTED archiver block and the
    ``channel_directory`` blocks, as a web terminal does; the archive recorder always opens
    ``archiver.mongodb_archiver``, whatever ``archiver.type`` selects, and so does
    the archive job. Every other service reads no connection block and mounts
    nothing.

    :param config: Full project configuration dictionary
    :type config: dict
    :param source_dir: Service source directory being rendered
    :type source_dir: str
    :return: Host paths of the CA files on this host, in mount order
    :rtype: list[str]
    """
    from osprey.deployment.web_terminals.roster import (
        as_dict,
        ca_bundle_mounts,
        config_archiver_ca_bundles,
        config_channel_directory_ca_bundles,
    )

    service = os.path.basename(os.path.normpath(source_dir))
    if service == "dispatch_worker":
        paths = (*config_archiver_ca_bundles(config), *config_channel_directory_ca_bundles(config))
        return list(dict.fromkeys(paths))
    if service in (ARCHIVER_RECORDER_SERVICE, ARCHIVE_JOB_TEMPLATE_DIR):
        store = as_dict(config.get("archiver")).get("mongodb_archiver")
        return list(ca_bundle_mounts(store, where="archiver.mongodb_archiver"))
    return []


#: Basename of the one service directory the Bluesky plan-device file is staged
#: into. Every plan lane a deployment runs renders from this same packaged
#: template directory — ``_inject_bluesky`` gives each lane the same ``path`` —
#: so a two-lane deploy renders it TWICE, into one build context, and the
#: staging below has to be idempotent for that reason rather than by luck.
_BLUESKY_DEVICES_SERVICE = "bluesky"

#: Name the device file carries INSIDE the build context. The compose template
#: mounts this literal source (``./build/services/bluesky/bluesky_devices.yml``),
#: so the staged name is part of the contract.
BLUESKY_DEVICES_FILENAME = "bluesky_devices.yml"

#: Mode the staged device file carries, matching
#: ``substrate_devices.write_devices_file``: the queueserver worker reads it
#: bind-mounted read-only, as a container user that is not the host user who
#: rendered it, so the 0600 a temp file is created with would be unreadable.
_STAGED_DEVICES_MODE = 0o644


def _render_anchor_dir(config):
    """Directory a relative render-time path is authored against.

    ``config_dir`` is what :func:`prepare_compose_files` records: the directory
    the LOADED config sits in, which is what a relative path written in that
    config means — the same anchor :func:`resolve_limits_mount` probes the
    limits database against. The fallbacks cover a config assembled in-process
    rather than loaded from disk: ``project_root``, then the working directory
    the render helpers resolve every other relative path against by contract.

    :param config: The render config
    :type config: dict
    :return: Directory to join relative render-time paths onto
    :rtype: Path
    """
    for key in ("config_dir", "project_root"):
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            return Path(value)
    return Path(os.getcwd())


def _discard_staged_devices(staged_path):
    """Remove a device file an earlier build left in this context.

    The incremental path reuses the directory, so a deployment that stops having
    a device set — the Bluesky lane dropped, the simulator moved in process —
    would otherwise keep mounting the previous render's
    devices into a worker that is now supposed to be browse-only.

    :param staged_path: Where the device file would have been staged
    :type staged_path: str
    """
    try:
        os.remove(staged_path)
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning(f"Could not remove the stale bluesky device file {staged_path}: {e}")


def _document_counts(document):
    """Entry counts per device section of a parsed device document.

    One ``(section, count)`` pair per device section, in the order of
    ``TOP_LEVEL_KEYS``; a missing or non-list section counts 0. Tolerates every
    shape :func:`validate_device_document` calls valid, including the empty
    document and one carrying only a single section.

    :param document: Parsed device document
    :return: Each section's name and entry count
    :rtype: list[tuple[str, int]]
    """
    from osprey.services.bluesky_bridge.devices._specs_from_file import TOP_LEVEL_KEYS

    def count(key):
        section = document.get(key) if isinstance(document, dict) else None
        return len(section) if isinstance(section, list) else 0

    return [(key, count(key)) for key in TOP_LEVEL_KEYS]


def _write_staged_devices(source, staged_path):
    """Copy ``source`` onto ``staged_path``, replaced whole and world-readable.

    The same discipline as
    :func:`osprey.services.bluesky_bridge.substrate_devices.write_devices_file`,
    for the same reason: a running deployment may have this exact file
    bind-mounted while a re-render replaces it, so it is replaced whole through
    ``atomic_replace`` and a reader never observes a half-written device set.
    The mode is 0644 because the worker reads the file as a container user that
    is not the host user who rendered it.

    :param source: The render's Bluesky devices view
    :type source: Path
    :param staged_path: Destination inside the build context
    :type staged_path: str
    """
    atomic_replace(
        Path(staged_path),
        Path(source).read_bytes(),
        mode=_STAGED_DEVICES_MODE,
        sync="best_effort",
    )


def _stage_bluesky_devices(config, source_dir, out_dir):
    """Copy the render's Bluesky devices view into the bluesky build context;
    report whether one landed.

    ``osprey build`` writes the view to ``data/bluesky_devices.yml`` under the
    render root (:func:`_render_anchor_dir`), and this copies it unchanged to
    the name the compose template mounts. The boolean return is the value the
    render context's ``bluesky_devices`` key carries, gated fail-closed exactly
    like ``channel_snapshot`` and dev_mode's wheel: the compose template may
    only mount a file that was actually written.

    The simulator **served in process** speaks no Channel Access, so its lanes
    are browse-only:
    the view is written but never staged. Whenever nothing is staged, a file an
    earlier build left in ``out_dir`` is removed, so neither an incremental
    rebuild nor a re-render goes on mounting a device set the deployment no
    longer has.

    Called once per plan lane, and a two-lane deploy renders this one directory
    twice (both lanes declare the same service ``path``); the second call copies
    the same bytes atomically, so a running deployment holding this file as a
    bind mount never sees it half-written or briefly absent.

    :param config: Full project configuration dictionary
    :type config: dict
    :param source_dir: Service source directory being rendered
    :type source_dir: str
    :param out_dir: The service's build context directory
    :type out_dir: str
    :return: True iff a device file is staged in ``out_dir``
    :rtype: bool
    """
    if os.path.basename(source_dir) != _BLUESKY_DEVICES_SERVICE:
        return False

    from osprey.facility.views.bluesky import BLUESKY_DEVICES_FILE
    from osprey_connectors.types import talks_to_network

    staged_path = os.path.join(out_dir, BLUESKY_DEVICES_FILENAME)
    view_path = f"data/{BLUESKY_DEVICES_FILE}"

    if not talks_to_network(config.get("control_system")):
        _discard_staged_devices(staged_path)
        _report_fact("bluesky plans browse-only: the simulator in process serves no Channel Access")
        return False

    view = _render_anchor_dir(config) / view_path
    if not view.is_file():
        _discard_staged_devices(staged_path)
        _report_fact(f"bluesky plans browse-only: this render has no {view_path}")
        return False

    _write_staged_devices(view, staged_path)
    counts = _document_counts(yaml_loader.safe_load(view.read_text(encoding="utf-8")))
    stated = " / ".join(f"{count} {section.removesuffix('s')}" for section, count in counts)
    _report_fact(f"bluesky plan devices: {stated} from {view_path}")
    logger.debug(f"Staged the bluesky devices view {view} to {staged_path}")
    return True


#: The directory inside a build context that holds the script and its closure.
CONTROL_IDENTITY_DIRNAME = "control_identity"


def _stage_control_identity_module(config, source_dir, out_dir, service_key=None):
    """Stage the control-identity script and its catalog closure into the contexts that bind it.

    The staged directory, ``<out_dir>/control_identity/``, holds exactly
    :meth:`~osprey.agent_runner.build_artifacts.catalog.BuildArtifactCatalog.files_beside`
    for the ``control-identity`` lone script: the packaged
    :mod:`osprey.deployment.control_identity` source and the helper rows it
    imports beside itself, byte for byte.

    For a context whose service declares ``control_identity``
    (:func:`service_role`) staging is mandatory: its compose fragment binds
    the directory unconditionally,
    which is only legitimate because this function either lands it or refuses
    the render. A bind whose source is missing would make the container runtime
    create an empty directory in its place, and the service would start
    without the identity step it depends on.

    Every other context binds nothing, so the directory and any top-level
    copies an earlier build left there are removed and the answer is False.
    The directory is rebuilt on every call, so an incremental rebuild never
    keeps a previous release's files.

    :param config: Deploy config, read for the service's roles
    :type config: dict
    :param source_dir: Service source directory being rendered
    :type source_dir: str
    :param out_dir: The service's build context directory
    :type out_dir: str
    :param service_key: The ``services.<k>`` key being rendered; ``None`` takes
        the directory basename of *source_dir*
    :type service_key: str or None
    :return: True iff the directory is staged in ``out_dir``
    :rtype: bool
    :raises DeploymentPreconditionError: A mandatory context could not receive
        its copies
    """
    from osprey.agent_runner.build_artifacts import BuildArtifactCatalog
    from osprey.cli.templates.manager import TemplateManager

    files = BuildArtifactCatalog.default().files_beside(
        "control-identity", TemplateManager().template_root
    )
    staged_dir = os.path.join(out_dir, CONTROL_IDENTITY_DIRNAME)
    if not service_role(
        config, service_key or _service_key(source_dir), SERVICE_ROLE_CONTROL_IDENTITY
    ):
        for filename in sorted(files):
            stale_path = os.path.join(out_dir, filename)
            if not os.path.lexists(stale_path):
                continue
            try:
                os.remove(stale_path)
            except OSError as e:
                logger.warning(
                    f"Could not remove the stale control-identity file {stale_path}: {e}"
                )
        if os.path.isdir(staged_dir):
            try:
                shutil.rmtree(staged_dir)
            except OSError as e:
                logger.warning(
                    f"Could not remove the stale control-identity file {staged_dir}: {e}"
                )
        return False

    try:
        if os.path.isdir(staged_dir):
            shutil.rmtree(staged_dir)
        os.mkdir(staged_dir)
        for filename, source in sorted(files.items()):
            shutil.copyfile(source, os.path.join(staged_dir, filename))
    except OSError as e:
        raise DeploymentPreconditionError(
            reason=(
                f"The {os.path.basename(source_dir)} service binds {CONTROL_IDENTITY_DIRNAME}/ "
                f"to set its control identity, and it could not be staged at {staged_dir}: {e}"
            ),
            remedy=(
                f"Make {out_dir} writable and the packaged OSPREY sources readable, then "
                f"rebuild. The service cannot start without the directory, so the render is "
                f"refused rather than emitted with a bind that points at nothing."
            ),
        ) from e
    return True


def service_render_context(
    config,
    source_dir,
    out_dir,
    *,
    service_key=None,
    dev_mode=False,
    site_image_build_args=None,
    layer_root=None,
):
    """The context one service's compose template renders from.

    The one builder behind :func:`setup_build_dir` and its busy-build-dir
    fallback :func:`_incremental_setup_build_dir`, so the two paths cannot
    render a service from different names. On top of the full config it holds:

    * ``service_key`` — the ``services.<k>`` key being rendered — and
      ``service``, that block (``{}`` where the config has none);
    * ``panel_grant`` — ``{credentials}`` for the service holding a panel's
      roster grant, no credentials elsewhere (:func:`_panel_grant`); a template
      renders it through ``services/_panel_grant.j2``;
    * ``settings_admins`` — the logins an admin-gated service admits, empty
      elsewhere (:func:`settings_admins`);
    * the staged-file flags (``channel_snapshot``, ``bluesky_devices``,
      ``control_identity_staged``), each True only when its file landed in
      *out_dir*, so a mount the fragment declares and the file it points at
      cannot disagree.

    :param config: Full project configuration dictionary
    :type config: dict
    :param source_dir: Service source directory being rendered
    :type source_dir: str
    :param out_dir: The service's build context, where staged files land
    :type out_dir: str
    :param service_key: The ``services.<k>`` key; ``None`` takes the
        directory basename of *source_dir*
    :type service_key: str or None
    :param dev_mode: Whether a dev wheel landed in this context
    :type dev_mode: bool
    :param site_image_build_args: The site's build settings for this context
    :type site_image_build_args: dict[str, str] or None
    :param layer_root: Where a build in flight has rendered its renders;
        ``None`` reads the published build zone
    :type layer_root: str or None
    :return: The render context
    :rtype: dict
    """
    from osprey.deployment.web_terminals.roster import as_dict

    key = service_key or _service_key(source_dir)
    return {
        **config,
        "service_key": key,
        # Injected, because the render's per-service facts (`state_mounts`,
        # `corpus_mounts`) are part of what the service's template reads.
        "service": as_dict(as_dict(_inject_project_metadata(config).get("services")).get(key)),
        "panel_grant": _panel_grant(config, key, layer_root),
        "settings_admins": settings_admins(config, key, layer_root),
        "dev_mode": dev_mode,
        "site_image_build_args": site_image_build_args or {},
        "channel_snapshot": _stage_channel_snapshot(config, source_dir, out_dir),
        "bluesky_devices": _stage_bluesky_devices(config, source_dir, out_dir),
        # Mandatory where a fragment mounts it (the stager refuses otherwise);
        # False, with any stale copy removed, everywhere else.
        "control_identity_staged": _stage_control_identity_module(
            config, source_dir, out_dir, service_key=key
        ),
        "connection_ca_bundles": _connection_ca_bundles(config, source_dir),
        # A tiered dispatch worker's facility-bundle and ARIEL-mirror binds
        # (see the helper); None elsewhere.
        "dispatch_worker_corpus_mounts": _dispatch_worker_corpus_mounts(
            config, source_dir, layer_root
        ),
    }


def setup_build_dir(
    template_path,
    config,
    container_cfg,
    dev_mode=False,
    layer_root=None,
    login_tiers=None,
    service_key=None,
    *,
    declaration=None,
):
    """Create complete build environment for service deployment.

    This function orchestrates the complete build directory setup process for
    a service, including template rendering, source code copying, configuration
    flattening, and additional directory management. It creates a self-contained
    build environment that contains everything needed for container deployment.

    The build process follows these steps:
    1. Create clean build directory for the service
    2. Render the Docker Compose template with configuration context
    3. Copy service-specific files (excluding templates)
    4. Copy source code if requested (copy_src: true)
    5. Copy additional directories as specified
    6. Create flattened configuration file for container use

    Source code copying includes intelligent handling of requirements files,
    automatically copying global requirements.txt to the container source
    directory to ensure dependency management works correctly in containers.

    :param template_path: Path to the service's Docker Compose template
    :type template_path: str
    :param config: Complete configuration dictionary for template rendering
    :type config: dict
    :param container_cfg: Service-specific configuration settings
    :type container_cfg: dict
    :param dev_mode: Development mode - copy local framework to containers
    :type dev_mode: bool
    :param layer_root: Where a build in flight has rendered its render
        projects, for the roster grant (:func:`_panel_grant`)
    :type layer_root: str or None
    :param login_tiers: The login→tier map to stage into a shared container's
        ``config.yml`` (:func:`_stage_login_tiers`); ``None`` stages none.
        :func:`prepare_compose_files` computes it once per render.
    :type login_tiers: dict[str, str] or None
    :param service_key: The ``services.<k>`` key being rendered, read into
        the context by :func:`service_render_context`; ``None`` takes the
        template directory's basename. Several services can render from one
        template directory (every Bluesky lane does), so
        :func:`prepare_compose_files` names it.
    :type service_key: str or None
    :param declaration: The deployment's engine declaration, staged into the
        virtual accelerator's build context (:func:`stage_va_image_context`);
        ``None`` when nothing is declared.
    :return: Path to the rendered Docker Compose file
    :rtype: str

    Examples:
        Basic service build directory setup::

            >>> container_cfg = {
            ...     'copy_src': True,
            ...     'additional_dirs': ['docs', 'scripts'],
            ... }
            >>> compose_path = setup_build_dir(
            ...     'services/postgresql/docker-compose.yml.j2',
            ...     config,
            ...     container_cfg
            ... )
            >>> print(compose_path)  # 'build/services/postgresql/docker-compose.yml'

        Advanced service with custom directory mapping::

            >>> container_cfg = {
            ...     'copy_src': True,
            ...     'additional_dirs': [
            ...         'docs',  # Simple directory copy
            ...         {'src': 'external_data', 'dst': 'data'}  # Custom mapping
            ...     ],
            ... }
            >>> compose_path = setup_build_dir(template_path, config, container_cfg)

    .. note::
       The function automatically handles build directory cleanup, removing
       existing directories to ensure clean builds. Global requirements.txt
       is automatically copied to container source directories when present.

    .. warning::
       This function performs destructive operations on build directories.
       Ensure build_dir is properly configured to avoid data loss.

    .. seealso::
       :func:`render_template` : Template rendering used by this function
       :class:`configs.config.ConfigBuilder` : Configuration flattening
    """
    # Create the build directory for this service
    source_dir = os.path.relpath(os.path.dirname(template_path), os.getcwd())
    # The render's one key, read by the context and both role-keyed stagers.
    service_key = service_key or _service_key(source_dir)
    # A container that answers for the logins it serves renders at their tier,
    # the same one its staged config carries (:func:`_stage_login_tiers`).
    if login_tiers is not None and answers_for_logins(config, service_key):
        config = with_shared_container_tier(config, login_tiers)

    # Extract service name from the path for container path resolution
    # e.g., "services/qmd" -> "qmd", "src/osprey/templates/services/pipelines" -> "pipelines"
    os.path.basename(source_dir)

    # Clear the directory if it exists
    build_dir = config.get("build_dir", "./build")
    out_dir = os.path.join(build_dir, source_dir)

    # ...unless the output IS the source. A deployment repo's build renders into
    # a staging tree that becomes `build/`, so its output base is that tree's
    # root and each service's rendered `docker-compose.yml` lands beside the
    # `docker-compose.yml.j2` it came from. Clearing the directory there would
    # delete the templates this render is about to read — and there is nothing
    # to clear in the first place, because the staged tree was created fresh by
    # this same build. The clear exists for the other shape, where a persistent
    # output directory can hold a previous render's stale files.
    renders_in_place = os.path.realpath(out_dir) == os.path.realpath(source_dir)

    # The tiered dispatch worker's staged config is written by `osprey build`
    # from the tier's render, which a redeploy does not re-render. Held across
    # the clear below and put back unchanged, so a redeploy neither deletes it
    # nor replaces it with a root flatten.
    kept_tiered_config = None
    if not _stages_runtime_config(config, source_dir):
        kept_path = os.path.join(out_dir, "config.yml")
        if os.path.isfile(kept_path) and not renders_in_place:
            with open(kept_path, "rb") as f:
                kept_tiered_config = f.read()

    if os.path.exists(out_dir) and not renders_in_place:
        try:
            shutil.rmtree(out_dir)
        except OSError as e:
            if (
                "Device or resource busy" in str(e) or "nfs" in str(e).lower() or e.errno == 39
            ):  # Directory not empty
                logger.warning(f"Directory in use, attempting incremental update for {out_dir}")
                import time

                time.sleep(1)
                try:
                    shutil.rmtree(out_dir)
                except OSError:
                    logger.warning(f"Could not remove {out_dir}, using incremental update approach")
                    # Use incremental update instead of full rebuild
                    return _incremental_setup_build_dir(
                        template_path,
                        config,
                        container_cfg,
                        out_dir,
                        dev_mode,
                        layer_root,
                        login_tiers=login_tiers,
                        service_key=service_key,
                        declaration=declaration,
                    )
            else:
                raise
    os.makedirs(out_dir, exist_ok=True)
    if kept_tiered_config is not None:
        with open(os.path.join(out_dir, "config.yml"), "wb") as kept_file:
            kept_file.write(kept_tiered_config)

    # Copy the service's own files (except templates) and stage the dev wheel
    # BEFORE rendering the compose template: the render context's dev_mode flag
    # is what service templates turn into the OSPREY_DEV=1 build arg, and that
    # pin-relaxing arg must only be emitted for a context that actually
    # received a wheel (see _stage_dev_wheel_for_context).
    wheel_staged = False
    site_image_build_args: dict[str, str] = {}
    if source_dir != SERVICES_DIR:  # ignore the top level dir
        # Deep copy everything in source directory except templates. Skipped
        # when the output IS the source (see `renders_in_place` above): the
        # files are already at the destination, and copying a file onto itself
        # raises rather than no-opping.
        if _is_va_context(source_dir):
            # The VA image's context has one producer, shared with the builds
            # that run outside compose.
            context = stage_va_image_context(
                out_dir,
                dev_mode=dev_mode,
                declaration=declaration,
                source_dir=None if renders_in_place else source_dir,
            )
            wheel_staged = va_context_dev_wheel_staged(context)
        else:
            if not renders_in_place:
                _copy_service_files(source_dir, out_dir)
            # Copy local osprey for development override (only in dev mode).
            # This will override the PyPI osprey after standard installation.
            wheel_staged = _stage_dev_wheel_for_context(out_dir, dev_mode)

        # The site's build settings, as the fragment rendered into this context
        # names them (see the helper).
        site_image_build_args = _site_image_args_for_context(config, out_dir)

    # Create the docker compose file from the template. The render context
    # carries dev_mode so service templates can emit dev-only build args
    # (e.g. OSPREY_DEV) exactly when `osprey up --dev` runs AND the
    # local wheel actually landed in this context — never when staging failed
    # (fail-closed: the Dockerfile then keeps its fail-loud pinned install).
    # channel_snapshot and bluesky_devices are gated the same way: True only
    # when the staged file actually landed in this context, so a mount the
    # compose fragment declares and the file it points at cannot disagree.
    render_config = service_render_context(
        config,
        source_dir,
        out_dir,
        service_key=service_key,
        dev_mode=dev_mode and wheel_staged,
        site_image_build_args=site_image_build_args,
        layer_root=layer_root,
    )
    compose_filepath = render_template(template_path, render_config, out_dir)

    if source_dir != SERVICES_DIR:  # ignore the top level dir
        # Rendered config files the container mounts (the qmd sidecar's
        # index.yml). Rendered from the same context as the compose file, so a
        # mount the compose fragment declares and the file it points at are
        # generated from one set of values.
        render_service_templates(source_dir, render_config, out_dir)

        # Copy the source directory
        if container_cfg.get("copy_src", False):
            shutil.copytree(SRC_DIR, os.path.join(out_dir, OUT_SRC_DIR))

            # Copy global requirements.txt to repo_src if it exists
            # This handles consolidated requirements files
            global_requirements = "requirements.txt"
            if os.path.exists(global_requirements):
                repo_src_requirements = os.path.join(out_dir, OUT_SRC_DIR, "requirements.txt")
                shutil.copy2(global_requirements, repo_src_requirements)
                logger.debug(f"Copied global requirements.txt to {repo_src_requirements}")

            # Copy project's pyproject.toml to repo_src
            # Note: This is the user's project pyproject.toml, not framework's
            global_pyproject = "pyproject.toml"
            if os.path.exists(global_pyproject):
                repo_src_pyproject = os.path.join(out_dir, OUT_SRC_DIR, "pyproject_user.toml")
                shutil.copy2(global_pyproject, repo_src_pyproject)
                logger.debug(f"Copied user pyproject.toml to {repo_src_pyproject}")

        # Copy additional directories if specified in service configuration
        additional_dirs = container_cfg.get("additional_dirs", [])
        if additional_dirs:
            for dir_spec in additional_dirs:
                if isinstance(dir_spec, str):
                    # Simple string: copy directory with same name
                    src_dir = dir_spec
                    dst_dir = os.path.join(out_dir, dir_spec)
                elif isinstance(dir_spec, dict):
                    # Dictionary: allows custom source -> destination mapping
                    if not dir_spec.get("src"):
                        continue  # names nothing to copy
                    src_dir = dir_spec["src"]
                    dst_dir = os.path.join(out_dir, dir_spec.get("dst") or src_dir)
                else:
                    continue

                if src_dir and os.path.exists(src_dir):
                    # Handle both files and directories
                    if os.path.isfile(src_dir):
                        # For files, create parent directory and copy file
                        os.makedirs(os.path.dirname(dst_dir), exist_ok=True)
                        shutil.copy2(src_dir, dst_dir)
                        logger.debug(f"Copied file {src_dir} to {dst_dir}")
                    elif os.path.isdir(src_dir):
                        # For directories, use copytree
                        shutil.copytree(src_dir, dst_dir)
                        logger.debug(f"Copied directory {src_dir} to {dst_dir}")
                elif src_dir:
                    logger.warning(f"Path {src_dir} does not exist, skipping")

        # Ensure the agent-data directory structure exists before container deployment
        # This prevents mount failures when containers try to mount non-existent directories
        _ensure_agent_data_structure(config)

        # The flattened configuration the container's compose overlays onto the
        # image's (skipped where nothing mounts one, see the helper).
        if _stages_runtime_config(config, source_dir):
            # Create flattened configuration file for container
            # This merges all imports and creates a complete config without import directives
            # SECURITY: Use unexpanded config to prevent API keys from being written to disk
            # The container will expand ${VAR} placeholders at runtime from environment variables
            try:
                with quiet_logger(["registry", "CONFIG"]):
                    global_config = ConfigBuilder(load_env=False)
                    # Preserves ${VAR} placeholders - secrets not written to disk
                    flattened_config = global_config.get_unexpanded_config()

                # Adjust paths for container environment
                # In containers, src/ is copied to repo_src/, so config paths must be updated

                def adjust_src_paths_recursive(obj):
                    """Recursively adjust all src/ paths in config for container environment.

                    When deploying to containers, the deployment system copies src/ -> repo_src/.
                    Any config values that are paths starting with 'src/' must be updated to
                    'repo_src/' to work correctly in the container environment.

                    Args:
                        obj: Config dictionary or list to process
                    """
                    if isinstance(obj, dict):
                        for key, value in obj.items():
                            if isinstance(value, str):
                                if value.startswith("src/"):
                                    obj[key] = f"repo_src/{value[4:]}"
                                    logger.debug(
                                        f"Container path adjustment: {value} -> {obj[key]}"
                                    )
                                elif value.startswith("./src/"):
                                    obj[key] = f"./repo_src/{value[6:]}"
                                    logger.debug(
                                        f"Container path adjustment: {value} -> {obj[key]}"
                                    )
                            elif isinstance(value, (dict, list)):
                                adjust_src_paths_recursive(value)
                    elif isinstance(obj, list):
                        for item in obj:
                            if isinstance(item, (dict, list)):
                                adjust_src_paths_recursive(item)

                # Recursively adjust all src/ paths in the config
                adjust_src_paths_recursive(flattened_config)

                config_yml_dst = os.path.join(out_dir, "config.yml")
                with open(config_yml_dst, "w") as config_file:
                    yaml_loader.safe_dump(
                        flattened_config, config_file, default_flow_style=False, sort_keys=False
                    )
                logger.debug(f"Created flattened config.yml at {config_yml_dst}")
            except Exception as e:
                logger.warning(f"Failed to create flattened config: {e}")
                # Fall back to copying the original config verbatim, so this
                # degraded path never blocks the build.
                config_yml_src = "config.yml"
                if os.path.exists(config_yml_src):
                    config_yml_dst = os.path.join(out_dir, "config.yml")
                    shutil.copy2(config_yml_src, config_yml_dst)
                    logger.debug(f"Copied original config.yml to {config_yml_dst}")

        # After both branches above: a shared container's staged config carries
        # the login→tier map whichever of them wrote it.
        _stage_login_tiers(config, source_dir, out_dir, login_tiers, service_key=service_key)
        _stage_in_network_gateways(config, source_dir, out_dir, service_key=service_key)

    return compose_filepath


def _incremental_setup_build_dir(
    template_path,
    config,
    service_config,
    out_dir,
    dev_mode=False,
    layer_root=None,
    login_tiers=None,
    service_key=None,
    *,
    declaration=None,
):
    """Setup build directory using incremental updates when full cleanup fails.

    This fallback function handles cases where the build directory cannot be
    completely removed due to file locks or NFS issues. It updates files
    incrementally instead of doing a full rebuild.

    Args:
        template_path (str): Path to the docker-compose template file
        config (dict): Configuration dictionary
        service_config (dict): Service-specific configuration
        out_dir (str): Output directory path that couldn't be cleaned
        dev_mode (bool): Development mode, as in :func:`setup_build_dir`
        layer_root (str | None): Where a build in flight has rendered its
            render projects, as in :func:`setup_build_dir`
        login_tiers (dict | None): The login→tier map, as in
            :func:`setup_build_dir`; added to a shared container's
            ``config.yml`` left in place from the previous render
        service_key (str | None): The ``services.<k>`` key, as in
            :func:`setup_build_dir`
        declaration (EngineDeclaration | None): The engine declaration, as in
            :func:`setup_build_dir`

    Returns:
        str: Path to the rendered docker-compose.yml file
    """
    source_dir = os.path.relpath(os.path.dirname(template_path), os.getcwd())
    service_key = service_key or _service_key(source_dir)
    # As in setup_build_dir: the render and the staged config share one tier.
    if login_tiers is not None and answers_for_logins(config, service_key):
        config = with_shared_container_tier(config, login_tiers)

    # Ensure output directory exists
    os.makedirs(out_dir, exist_ok=True)

    # Copy/update files from source directory (skip if top-level services dir),
    # then stage the dev wheel — BEFORE rendering, exactly as in
    # setup_build_dir: the rendered OSPREY_DEV build arg must reflect whether a
    # wheel actually landed in this context.
    wheel_staged = False
    site_image_build_args: dict[str, str] = {}
    if source_dir != SERVICES_DIR:
        if _is_va_context(source_dir):
            context = stage_va_image_context(
                out_dir,
                dev_mode=dev_mode,
                declaration=declaration,
                source_dir=source_dir,
                refresh=True,
            )
            wheel_staged = va_context_dev_wheel_staged(context)
        else:
            _copy_service_files(source_dir, out_dir, refresh=True)
            wheel_staged = _stage_dev_wheel_for_context(out_dir, dev_mode)
        site_image_build_args = _site_image_args_for_context(config, out_dir)

    # Create/update the docker compose file from the template (dev_mode,
    # channel_snapshot and bluesky_devices gated on staging success, exactly as
    # in setup_build_dir; the site build args resolve the same way as there).
    render_config = service_render_context(
        config,
        source_dir,
        out_dir,
        service_key=service_key,
        dev_mode=dev_mode and wheel_staged,
        site_image_build_args=site_image_build_args,
        layer_root=layer_root,
    )
    compose_filepath = render_template(template_path, render_config, out_dir)

    # Same rendered-config step as the full path (see setup_build_dir): a
    # service whose container mounts a rendered file must get it here too, or
    # the incremental fallback silently produces a build context the compose
    # fragment's bind mounts point into and find nothing.
    if source_dir != SERVICES_DIR:
        render_service_templates(source_dir, render_config, out_dir)

    # Handle source directory copying if needed
    if service_config.get("copy_src", False):
        src_dst_path = os.path.join(out_dir, OUT_SRC_DIR)
        try:
            if (
                hasattr(shutil, "copytree")
                and "dirs_exist_ok" in shutil.copytree.__code__.co_varnames
            ):
                shutil.copytree(SRC_DIR, src_dst_path, dirs_exist_ok=True)
            else:
                if not os.path.exists(src_dst_path):
                    shutil.copytree(SRC_DIR, src_dst_path)
        except (OSError, shutil.Error) as e:
            logger.warning(f"Could not update source directory {src_dst_path}: {e}")

    # The config.yml left in place carries the map this render computed, as in
    # setup_build_dir.
    _stage_login_tiers(config, source_dir, out_dir, login_tiers, service_key=service_key)
    _stage_in_network_gateways(config, source_dir, out_dir, service_key=service_key)

    return compose_filepath


def derived_compose_dirs(config):
    """Name the services the build renders for *config* without a ``services:`` entry.

    A derived service is decided by the config rather than listed in
    ``deployed_services``: the history page is rendered exactly when
    :func:`~osprey.agent_record.config.history_page_deployed` holds.
    :func:`prepare_compose_files` renders one compose file per name and
    :func:`find_existing_compose_files` hands the same files to compose, so the
    stack ``osprey up`` starts is the stack the build wrote.

    :param config: Configuration dictionary
    :type config: dict
    :return: Template directory names under ``services/``, in render order
    :rtype: list[str]
    """
    dirs = []
    if history_page_deployed(config):
        dirs.append(HISTORY_TEMPLATE_DIR)
    dirs.append(AGENT_RECORD_TEMPLATE_DIR)
    return dirs


def declares_session_plots(view_dir):
    """Whether a scenario of the simulator view at *view_dir* declares a session plot.

    A scenario's ``sessions`` block states the artifacts its past agent
    sessions left behind; a ``plot`` among them is drawn from the machine's
    model. Read from the view the build wrote from the facility definition, so
    the answer is the facility's own and no config key restates it.

    :param view_dir: The render's simulator view directory.
    :type view_dir: str or pathlib.Path
    :return: ``True`` when any scenario's session history holds a plot;
        ``False`` also when the directory holds no simulator view.
    :rtype: bool
    """
    from osprey_connectors.simulation.view import NoSimulatorView, SimulatorView

    try:
        scenarios = SimulatorView.open(view_dir).scenarios()
    except NoSimulatorView:
        return False
    from osprey.simulation.apply import _plain
    from osprey.simulation.session_artifacts import PLOT_FORM
    from osprey_facility.sessions import parse_sessions

    for scenario in scenarios:
        raw = _plain(scenario.get("sessions"))
        if not raw:
            continue
        for session in parse_sessions(raw, prefix=f"{scenario['name']}.sessions"):
            for part in session.parts:
                for turn in part.turns:
                    if any(artifact.form == PLOT_FORM for artifact in turn.artifacts):
                        return True
    return False


def archiver_store_deployed(config):
    """Whether the deployment of *config* runs the archiver store itself.

    The store is the ``mongodb`` entry of ``deployed_services``. A deployment
    that states it keeps no history (``archiver.type: no_archiver``) has no
    archiver store: a ``mongodb`` service it deploys is there for another
    database, and is started with the stack and never seeded.

    :param config: Configuration dictionary
    :type config: dict
    :rtype: bool
    """
    from osprey_connectors.types import resolve_archiver_type

    if resolve_archiver_type(config.get("archiver")) == NO_ARCHIVER:
        return False
    deployed = [str(name) for name in (config.get("deployed_services") or [])]
    return ARCHIVER_STORE_SERVICE in deployed


def archive_job_rendered(config, view_dir):
    """Whether the build renders the archive job's compose file for *config*.

    The job is rendered wherever there is work for it: a store this deployment
    runs, whose history it seeds and rewrites, or a session history that
    declares a plot (:func:`declares_session_plots`). It depends on the virtual
    accelerator's image alone, so neither condition asks whether the deployment
    runs a virtual accelerator container.

    :param config: Configuration dictionary
    :type config: dict
    :param view_dir: The render's simulator view directory.
    :type view_dir: str or pathlib.Path
    :rtype: bool
    """
    return archiver_store_deployed(config) or declares_session_plots(view_dir)


def _render_archive_job(config):
    """Render the archive job's compose file when *config* has work for it.

    The file lands beside the other service renders and is returned to nobody:
    a start is handed the files :func:`find_existing_compose_files` lists, and
    this is not one of them, which is what keeps ``up`` from starting a job.

    :param config: Configuration dictionary, its ``build_dir`` the output base
    :type config: dict
    :return: The rendered file, or ``None`` when nothing was rendered
    :rtype: str or None
    """
    from osprey_connectors.simulation.view import VIEW_RELPATH

    source_dir = os.path.join(SERVICES_DIR, ARCHIVE_JOB_TEMPLATE_DIR)
    template = os.path.join(source_dir, TEMPLATE_FILENAME)
    build_dir = config.get("build_dir", "./build")
    if not os.path.isfile(template) or not archive_job_rendered(
        config, os.path.join(build_dir, str(VIEW_RELPATH))
    ):
        return None
    context = {**config, "connection_ca_bundles": _connection_ca_bundles(config, source_dir)}
    return render_template(template, context, os.path.join(build_dir, source_dir))


def _derived_service_renders_config_files(config, service_dir):
    """Whether a derived service's container mounts rendered config files.

    agent-record's directory holds its ClickHouse store's server config beside
    its compose template; those files are rendered only for the backend that
    runs the store.

    :param config: Configuration dictionary
    :type config: dict
    :param service_dir: A name :func:`derived_compose_dirs` returned
    :type service_dir: str
    :rtype: bool
    """
    if service_dir != AGENT_RECORD_TEMPLATE_DIR:
        return False
    return _resolve_agent_record_clickhouse_context(config) is not None


def find_existing_compose_files(config, deployed_services, quiet=False, base=None):
    """Find existing compose files without rebuilding directories.

    This function locates existing docker-compose.yml files in the build directory
    for the specified services without triggering any rebuild operations.

    Both the config's ``build_dir`` and each service's declared ``path`` are
    relative, so the answer depends entirely on what they are resolved against.
    That anchor is *base*, an explicit argument rather than the working
    directory, because from the wrong directory this function does not fail — it
    returns an empty list, and "no compose files here" is indistinguishable from
    "this deployment declares no services". Callers that hold a repo root pass
    it; the ``os.getcwd()`` default is for a caller standing in the repo already.

    Args:
        config (dict): Configuration dictionary containing build_dir
        deployed_services (list): List of service names to find compose files for
        quiet (bool): If True, suppress warning messages about missing files
        base (str | Path | None): Directory the relative paths resolve against
            — the repo root. Defaults to the current working directory.

    Returns:
        list: Paths to the existing compose files, RELATIVE to *base* (which is
        the anchor :func:`compose_base_cmd` resolves each ``-f`` against). Two
        services sharing one template ``path`` each report that file, so the
        list can repeat; :func:`_dedupe_compose_files` is what every caller
        building a ``-f`` list passes it through.

    Example:
        compose_files = find_existing_compose_files(config, ['postgresql'])
        # Returns: ['./build/services/docker-compose.yml',
        #          './build/services/postgresql/docker-compose.yml']
    """
    compose_files = []
    base = Path(base) if base is not None else Path.cwd()
    build_dir = config.get("build_dir", "./build")

    # Add top-level compose file if it exists
    top_compose = os.path.join(build_dir, SERVICES_DIR, "docker-compose.yml")
    if (base / top_compose).exists():
        compose_files.append(top_compose)

    # Add service-specific compose files
    for service_name in deployed_services:
        service_config, template_path = find_service_config(config, service_name)
        if template_path:
            # Construct expected compose file path. A declared service path is
            # normally relative and already base-anchored, so only an absolute
            # one has to be made relative to the base.
            template_dir = os.path.dirname(template_path)
            source_dir = (
                os.path.relpath(template_dir, base)
                if os.path.isabs(template_dir)
                else os.path.normpath(template_dir)
            )
            compose_path = os.path.join(build_dir, source_dir, "docker-compose.yml")
            if (base / compose_path).exists():
                compose_files.append(compose_path)
            elif not quiet:
                logger.warning(
                    f"Compose file not found for service '{service_name}' at {compose_path}"
                )

    # Derived services are rendered by the build without a deployed_services
    # entry; the same answer that told the build to write them names them here.
    for service_dir in derived_compose_dirs(config):
        compose_path = os.path.join(build_dir, SERVICES_DIR, service_dir, COMPOSE_FILE_NAME)
        if (base / compose_path).exists():
            compose_files.append(compose_path)
        elif not quiet:
            logger.warning(f"Compose file not found for service '{service_dir}' at {compose_path}")

    return compose_files


def _dedupe_compose_files(compose_files: list[str]) -> list[str]:
    """Drop repeats from a ``-f`` list, keeping first-seen order.

    Two deployed services can name ONE compose template. A two-lane Bluesky
    deployment declares ``services.bluesky`` and ``services.bluesky_va`` with
    the same ``path``, because one template renders both lanes rather than a
    second copy of the directory being kept in step with the first. A live
    stand-in declares ``services.standin`` with the virtual accelerator's
    ``path``, because it is a second instance of that one service. Both
    :func:`find_existing_compose_files` and :func:`prepare_compose_files` walk
    ``deployed_services``, so each reports that file once per service.

    Passing it twice is not obviously harmful — compose merges a document with
    itself — but it is a claim the deploy does not mean to make, it doubles up
    in every log line and status listing that echoes the file list, the
    host-port preflight parses every entry and so reads each published port of
    a repeated file as colliding with itself, and how a given runtime treats a
    repeated ``-f`` is not a bet worth taking.

    :param compose_files: Paths in ``-f`` order, possibly with repeats
    :type compose_files: list[str]
    :return: The same paths, first occurrence only
    :rtype: list[str]
    """
    seen: set[str] = set()
    unique: list[str] = []
    for compose_file in compose_files:
        if compose_file in seen:
            continue
        seen.add(compose_file)
        unique.append(compose_file)
    return unique


def clean_deployment(compose_files, config=None, repo_root=None):
    """Clean up containers, images, volumes, and networks for a fresh deployment.

    This function provides comprehensive cleanup capabilities for container
    deployments, removing containers, images, volumes, and networks to enable
    fresh rebuilds. It's particularly useful when configuration changes require
    complete environment reconstruction.

    :param compose_files: List of Docker Compose file paths for the deployment
    :type compose_files: list[str]
    :param config: Optional configuration dictionary for runtime detection
    :type config: dict, optional
    :param repo_root: The deployment repo this clean acts on, when the caller
        already resolved one (it holds the config *path*, which this function is
        not given). ``None`` resolves it from ``config`` alone, whose last
        resort is the working directory.
    :type repo_root: str or pathlib.Path, optional
    :raises UnsupportedComposeProviderError: The host's compose provider is not
        one OSPREY can invoke correctly. A clean that guessed the shape would
        leave the containers and volumes it claimed to remove.
    """
    # No announcement here: the two steps below name what is being removed as
    # they remove it, which is the same fact with an outcome attached.

    # Deferred for the same reason compose_base_cmd defers it: the lifecycle
    # module owns the probe seam and the merged env file, and it imports this one.
    from osprey.deployment.container_lifecycle import _compose_provider, _env_file_args

    # Both invocations below share the one pinned base (TR-3): the same repo
    # root, the same repo-anchored -f list, and the same env chain — which is
    # also what stops a `--env-file .env` from being resolved against whatever
    # directory the operator happened to stand in. Resolved before the probe so
    # both halves of the provider-shaped invocation are anchored on it.
    repo_root = Path(repo_root) if repo_root is not None else resolve_repo_root(config)
    provider = _compose_provider(config)
    env_file_args = _env_file_args(repo_root, provider)

    # Pin COMPOSE_PROJECT_NAME so `down --volumes` targets THIS deploy's project
    # and volumes; unpinned it derives the shared "services" project and would
    # destroy a sibling deploy's data volumes. The provider overlay rides in on
    # the same env: for the shape that cannot take the project directory in
    # argv, this is where it is pinned instead — and a `down` addressed at the
    # wrong project directory removes nothing while reporting success.
    run_env = runtime_env(config, {**os.environ, **compose_provider_env(provider, repo_root)})

    # Stop and remove containers, networks, volumes
    cmd_down = compose_base_cmd(
        get_runtime_command(config), compose_files, repo_root, env_file_args, provider
    )
    cmd_down.extend(["down", "--volumes", "--remove-orphans"])

    logger.debug(f"Running: {' '.join(cmd_down)}")
    report_step("Removing containers and volumes")
    # No check: a clean over a deployment that was never up exits non-zero, and
    # that has always been tolerated here. Capturing must not turn it into a
    # failure — only move the output off the terminal.
    run_captured(
        cmd_down, env=run_env, spool_name="compose-clean-down", repo_root=repo_root, check=False
    )

    # Remove images built by the compose files
    cmd_rmi = compose_base_cmd(
        get_runtime_command(config), compose_files, repo_root, env_file_args, provider
    )
    cmd_rmi.extend(["down", "--rmi", "all"])

    logger.debug(f"Running: {' '.join(cmd_rmi)}")
    report_step("Removing images")
    run_captured(
        cmd_rmi, env=run_env, spool_name="compose-clean-rmi", repo_root=repo_root, check=False
    )

    logger.debug("Cleanup completed")


def prepare_compose_files(
    config_path,
    dev_mode=False,
    expose_network=False,
    output_root=None,
    deployed_config_dir=None,
    layer_root=None,
    *,
    declaration=None,
):
    """Prepare compose files from configuration.

    Loads configuration and generates all necessary compose files for deployment.

    :param config_path: Path to the configuration file
    :type config_path: str
    :param dev_mode: Development mode - copy local framework to containers
    :type dev_mode: bool
    :param expose_network: Expose services to all network interfaces (0.0.0.0)
    :type expose_network: bool
    :param output_root: Directory this run writes its output under, replacing
        the config's ``build_dir`` for the duration and for this run only. The
        config on disk is never rewritten.

        ``None`` — the deploy-time case — writes where the config says, which is
        ``build_dir`` resolved against the repo root.

        A deployment repo's ``osprey build`` needs the other case. It renders
        into a staging tree that BECOMES ``build/`` when the atomic swap lands,
        so the shipped config correctly says ``build_dir: ./build`` (read from
        the repo root, where compose will read it) while this render has to
        write at the staging root itself. Taking the config's value there
        appended a second ``build/`` to a path that was already the output zone,
        putting every compose file one directory below where its own rendered
        mount paths — spelled against the repo root — resolve.

        Deliberately an output-base override rather than a change to what
        ``build_dir`` MEANS: the shipped value stays relative and is still
        absolutized only at invocation time (TR-3), so nothing about the pinned
        compose contract moves.
    :type output_root: str or None
    :param deployed_config_dir: Path PREFIX, relative to the deployment repo
        root, under which the DEPLOYED config will be read — the directory a
        rendered path must be spelled against so it resolves at deploy time.

        ``""`` means the config is read from the repo root itself. ``"build"``
        means it is read from the build zone.

        ``osprey build`` passes it explicitly, because the render cannot see
        the answer: it renders from a staging tree whose config sits at the
        staging ROOT, while the config that render produces will be read from
        ``build/`` once the atomic swap lands.

        ``None`` — the deploy-time case — derives it from where the config
        being loaded actually sits, which is then also where it will be read.
    :type deployed_config_dir: str or None
    :param layer_root: The directory holding the renders a per-render
        grant is decided from — today the bluesky_web sidecar's roster grant,
        which lists the secret of every user whose render's rendered
        ``config.yml`` shows the BLUESKY tab.

        ``osprey build`` passes its staging tree, for the same reason it passes
        the two parameters above: the renders it has just rendered sit there,
        and become ``<repo>/build/<repo>-<render>`` only when the swap lands.
        Read where the catalog's ``project_path`` points — the published build
        zone — the grant would name what the PREVIOUS build's renders declared,
        or nothing on a clean build, and the start verbs re-render nothing that
        could correct it.

        ``None`` reads the published build zone.
    :type layer_root: str or None
    :param declaration: The deployment's engine declaration, whose packages
        the virtual accelerator's build context carries; ``None`` when nothing
        is declared.
    :return: Tuple of (config dict, list of compose file paths). Each path
        appears once, in first-rendered order, however many deployed services
        share its template (:func:`_dedupe_compose_files`).
    :rtype: tuple[dict, list[str]]
    :raises RuntimeError: If configuration loading fails
    :raises DeploymentPreconditionError: Some target arms writes with limits
        checking on for it, and
        ``control_system.limits_checking.database_path`` names no path or names
        a file that is not on this host (:func:`resolve_limits_mount`). Nothing
        has been rendered when it raises.
    :raises ValueError: A roster card shows an application panel whose
        container holds no roster grant (one line per card and panel).
    """
    # Fail before any work when --dev cannot be honored: every precondition is
    # a path check away, so there is no reason to surface it seven services in.
    if dev_mode:
        preflight_dev_mode()

    config = load_project_config(config_path, wrap_errors=True)

    # Where the config sits, and where the config this render produces will be
    # READ from. Both are recorded before the ``build_dir`` override below,
    # because neither is derivable from ``output_root``: that names where this
    # run WRITES, which for a build is the staging root and for a deploy is the
    # build zone — a different question with a coincidentally similar answer.
    config["config_dir"] = str(Path(config_path).expanduser().absolute().parent)
    if deployed_config_dir is None:
        # ``resolve_repo_root(config_path=...)`` — the PATH-based answer,
        # deliberately, and unlike the ``resolve_repo_root(config)`` call
        # further down. That one is about env-chain identity, where a build's
        # staging tree is the wrong repo. This one is about the build-zone
        # question itself: ``repo_root_for_config`` returns the parent for a
        # config in ``build/`` and the config's own directory otherwise, which
        # is exactly the distinction being measured.
        #
        # ``relpath`` rather than the module's usual absolutize-at-invocation
        # idiom: what is wanted here is a PREFIX to spell other paths against,
        # not a mount source. ``.`` — a config at the repo root — collapses to
        # the empty prefix, so joining it never inserts a ``./`` segment.
        relative = os.path.relpath(config["config_dir"], resolve_repo_root(config_path=config_path))
        deployed_config_dir = "" if relative == "." else relative
    config["deployed_config_dir"] = deployed_config_dir

    # The channel-limits mount, spelled here rather than in the template that
    # consumes it. Both halves need the two directories recorded just above,
    # which a Jinja context can hold but cannot derive, and a template that
    # built the strings itself would have to be re-taught the rule every time
    # another service mounted the same file. Recorded only when the key names a
    # path that is on this host: a limits database is optional — a deployment
    # that arms no target, or that checks no limits on the targets it arms, has
    # nothing to spell — and the template renders the volume only for a lane
    # that is armed AND handed this key.
    limits_mount = resolve_limits_mount(config, config["config_dir"], deployed_config_dir)
    if limits_mount is not None:
        config["limits_mount"] = limits_mount

    # Where THIS render writes, when that differs from where the finished
    # deployment will read. Applied to the in-memory config only — the config on
    # disk keeps its own ``build_dir``, so what is shipped still says where the
    # compose files live relative to the repo root, and only this run's output
    # base moves. See the parameter's docstring for the case that needs it.
    # The shipped value is kept beside it: what reads the build zone a deployment
    # runs from (the host build's Claude Code project directory) must not read
    # this run's output base instead.
    config["deployed_build_dir"] = config.get("build_dir") or "./build"
    if output_root is not None:
        config["build_dir"] = output_root

    # Handle network exposure setting
    # Default to localhost-only binding for security (Issue #126)
    if config.get("deployment") is None:
        config["deployment"] = {}
    if expose_network:
        config["deployment"]["bind_address"] = "0.0.0.0"
        logger.warning(
            "Network exposure enabled: services will bind to 0.0.0.0 (all interfaces). "
            "Ensure proper authentication is configured!"
        )
    else:
        # The templates publish on this value as written, and compose reads a
        # blank one as every interface; the resolved address is what every
        # other reader of the key goes by.
        if not config["deployment"].get("bind_address"):
            _report_fact("services bound to localhost only (127.0.0.1)")
        config["deployment"]["bind_address"] = resolve_bind_address(config)

    # Get deployed services list
    deployed_services = config.get("deployed_services", [])
    if deployed_services:
        # Not announced: the render phase's `compose files` step already says
        # this pass ran, and `osprey status` is where the list is read.
        deployed_service_names = [str(service) for service in deployed_services]
    else:
        logger.warning("No deployed_services list found, no services will be processed")
        deployed_service_names = []

    # Record which env-chain files this render found, beside the compose files
    # it explains. Written for every render, including one that deploys no
    # services at all: what the deploy checks is that the chain has not changed
    # since the render, and a deployment with no services still delivers the
    # chain to compose as ``--env-file`` flags. Probed through the same
    # ``resolve_repo_root`` the render context uses, so the record and the
    # rendered ``env_file:`` lists cannot disagree about which files were there.
    # ``resolve_repo_root(config)`` without the config path, deliberately: a
    # build renders from a staging tree, where the path resolves to the staging
    # root while the config's ``project_root`` still names the repo whose chain
    # the render is about — and the repo is the answer both need.
    record_env_chain_membership(
        config.get("build_dir", "./build"), env_chain_names(resolve_repo_root(config))
    )

    compose_files = []

    # Create the top level compose file. Skipped when no services are deployed:
    # an attached project (deploy_services: false) scaffolds no services/
    # templates at all, so rendering would throw — and there is nothing for the
    # top-level file to describe. The start's empty-services guard
    # (`_start_stack`), or its web-terminals branch, which brings its own
    # compose file, handles the rest.
    if deployed_service_names:
        top_template = os.path.join(SERVICES_DIR, TEMPLATE_FILENAME)
        build_dir = config.get("build_dir", "./build")
        out_dir = os.path.join(build_dir, SERVICES_DIR)
        top_template = render_template(top_template, config, out_dir)
        compose_files.append(top_template)

    # The login→tier map the shared containers read, computed here — from the
    # config and the renders this render reads — so its one caller, `osprey
    # build`, stages the map without handing one in.
    login_tiers = staged_login_tiers(config, layer_root) if deployed_service_names else None

    # A roster card's terminal proxies each application panel its render shows
    # with that card's secret; a panel whose container is handed none refuses
    # every such request, so the render refuses the panel instead.
    if deployed_service_names:
        from osprey.deployment.web_terminals.roster import app_panels_without_roster_grant

        problems = app_panels_without_roster_grant(config, resolve_repo_root(config), layer_root)
        if problems:
            raise ValueError("\n".join(problems))

    # Create the service build directory for deployed services only
    for service_name in deployed_service_names:
        service_config, template_path = find_service_config(config, service_name)
        if service_config and template_path:
            if not os.path.isfile(template_path):
                raise RuntimeError(
                    f"Template file {template_path} not found for service '{service_name}'"
                )

            out = setup_build_dir(
                template_path,
                config,
                service_config,
                dev_mode,
                layer_root=layer_root,
                login_tiers=login_tiers,
                service_key=service_name,
                declaration=declaration,
            )
            compose_files.append(out)
        else:
            raise RuntimeError(f"Service '{service_name}' not found in configuration")

    # Derived services are never deployed_services entries. Each reads its
    # settings from the environment its compose file sets, so no config copy is
    # placed beside its compose file; the only other files rendered are the
    # server config the record's ClickHouse store mounts. agent-record is always one of
    # them, and its binds are provisioned before its compose file exists. The
    # build scaffolds the root template into every project that deploys its own
    # stack; an attached project has no service tree, and the stack it
    # attaches to runs these services for it.
    if not os.path.isfile(os.path.join(SERVICES_DIR, TEMPLATE_FILENAME)):
        deduped = _dedupe_compose_files(compose_files)
        write_labels_override(config.get("build_dir", "./build"), deduped, config)
        return config, deduped
    repo_root = resolve_repo_root(config)
    ensure_agent_record_dirs(repo_root, relative_to=repo_root)
    ensure_archive_dir(repo_root, relative_to=repo_root)
    # The history page binds its own spool and state directories, and drops
    # privileges before it writes: a bind source the runtime created would be
    # root-owned and every refusal it records would be lost.
    if history_page_deployed(config):
        ensure_spool_dir(repo_root, HISTORY_SERVICE, relative_to=repo_root)
        ensure_state_dir(repo_root, HISTORY_SERVICE, relative_to=repo_root)
    for service_dir in derived_compose_dirs(config):
        derived_template = os.path.join(SERVICES_DIR, service_dir, TEMPLATE_FILENAME)
        if not os.path.isfile(derived_template):
            raise RuntimeError(
                f"Template file {derived_template} not found for service '{service_dir}'"
            )
        out_dir = os.path.join(config.get("build_dir", "./build"), SERVICES_DIR, service_dir)
        compose_files.append(render_template(derived_template, config, out_dir))
        if _derived_service_renders_config_files(config, service_dir):
            render_service_templates(os.path.dirname(derived_template), config, out_dir)
    # Rendered, and left out of the list a start is handed. Its containers
    # carry OSPREY's labels like every other, so a job a killed start left
    # running is found by the verbs that look for this deployment's containers.
    job_file = _render_archive_job(config)

    deduped = _dedupe_compose_files(compose_files)
    labelled = [*deduped, job_file] if job_file else deduped
    write_labels_override(config.get("build_dir", "./build"), labelled, config)
    return config, deduped
