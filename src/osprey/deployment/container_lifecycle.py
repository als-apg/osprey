"""Container lifecycle operations — start, stop, restart, and rebuild.

Manages the lifecycle of containerized service deployments using
Docker or Podman compose.
"""

import contextlib
import dataclasses
import functools
import hashlib
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Any, NamedTuple

import yaml

from osprey import repo_layout
from osprey.agent_record.config import HISTORY_SERVICE, history_page_deployed
from osprey.bluesky_bridge_connection import LANE_ONE, SECOND_LANE_KEYS, lane_env_prefix
from osprey.cli import output
from osprey.cli.phase_reporter import current_reporter
from osprey.cli.phase_reporter import report_group as _report_group
from osprey.cli.phase_reporter import report_step as _report_step
from osprey.deployment import run_once
from osprey.deployment.build_cache import PROJECT_KEY, build_cache_args, run_image_build
from osprey.deployment.build_progress import BuildModel, with_plain_build_progress
from osprey.deployment.compose_generator import (
    AGENT_RECORD_TEMPLATE_DIR,
    COMPOSE_ENV_FILENAME,
    REPO_ID_LABEL,
    _copy_local_framework_for_override,
    _dedupe_compose_files,
    archiver_store_deployed,
    claude_projects_volumes,
    compose_base_cmd,
    compose_provider_env,
    configured_ariel_mirror_path,
    provision_live_switches,
    render_shares_scenario_state,
    rendered_checkout,
    repo_identity,
    resolve_image_defaults,
    resolve_image_platform,
    resolve_project_name,
    resolve_repo_root,
    resolve_site_build_args,
    resolve_site_image_axes,
    simulator_log_mount_sources,
)
from osprey.deployment.compose_watch import ContainerState, watched_compose_up
from osprey.deployment.container_ownership import (
    COMPOSE_PROJECT_LABEL,
    COMPOSE_SERVICE_LABEL,
    claims_row,
    container_label,
    first_container_name,
)
from osprey.deployment.deploy_summary import log_endpoint_summary
from osprey.deployment.deployment_record import (
    DeploymentRecord,
    read_deployment_record,
    write_deployment_record,
)
from osprey.deployment.dotenv import (
    atomic_write,
    compose_unsafe_vars,
    compose_unsafe_vars_in_chain,
    write_env_merged,
)
from osprey.deployment.errors import (
    ArchiverClientMissingError,
    BuildRenderedElsewhereError,
    ComposeInterpolationError,
    DeploymentRecordError,
    DeployStepFailedError,
    DevModeUnavailableError,
    EngineImageError,
    NoRenderedBuildError,
    ServicesNotRunningError,
)
from osprey.deployment.graphdb_service import (
    GRAPHDB_REBUILD_HINT,
    GRAPHDB_SERVICE_NAME,
    preflight_graphdb_config,
)
from osprey.deployment.host_binding import HostBinding, host_binding_of
from osprey.deployment.host_ports import (
    find_port_conflicts,
    format_conflict_report,
    host_network_ports,
    parse_host_port_bindings,
    read_host_network_ports,
    write_host_network_ports,
)
from osprey.deployment.image_pull import run_pulling
from osprey.deployment.proxy_env import PROXY_ENV_NAMES
from osprey.deployment.qmd_service import preflight_qmd_corpora, preflight_qmd_models_dir
from osprey.deployment.runtime_helper import (
    PODMAN_COMPOSE_PROVIDER_REMEDY,
    ComposeProvider,
    UnsupportedComposeProviderError,
    buildkit_missing,
    copy_transcripts_once,
    detect_compose_provider,
    get_image_id,
    get_runtime_command,
    podman_compose_provider_advisory,
    runtime_env,
    verify_runtime_is_running,
    with_plain_progress,
)
from osprey.deployment.service_tokens import (
    _VAR_GENERATORS,  # noqa: F401  (re-exported for tests)
    _VAR_VALIDATORS,  # noqa: F401  (re-exported for tests)
    _effective_value,
    _generate_token,
    _is_forbidden_value,
    _raise_forbidden_var,
    _raise_invalid_var,
    _validate_var,
)
from osprey.deployment.staleness import BUILD_DIRNAME
from osprey.deployment.subprocess_capture import run_captured
from osprey.deployment.web_terminals.env_production import migrate_users_env
from osprey.deployment.web_terminals.lifecycle import remove_orphan_terminals
from osprey.deployment.web_terminals.provision import (
    deploy_down_web_terminals,
    deploy_up_web_terminals,
    preflight_web_terminals,
)
from osprey.deployment.web_terminals.render import web_stack_service_names
from osprey.deployment.web_terminals.render_images import (
    build_render_images,
    dispatch_worker_tier_image,
    mark_image_built,
    render_build_session,
    verify_renders,
)
from osprey.deployment.web_terminals.roster import (
    dispatch_tier_name,
    resolve_cards,
    single_user_operator_services,
)
from osprey.deployment.wheel_build import _staged_dev_artifact_paths
from osprey.utils.workspace import container_image_context
from osprey_connectors.config import config_anchored_at, load_project_config
from osprey_connectors.dotenv import (
    ENV_CHAIN_FILENAMES,
    ENV_LOCAL_FILENAME,
    ENV_SHARED_FILENAME,
    chain_files,
    merge_chain,
    parse_dotenv_file,
)
from osprey_connectors.logger import get_logger

logger = get_logger("deployment.lifecycle")

# Services that fail closed on an unset bearer token (no insecure default in
# their compose templates), so a deploy must supply real secrets. Maps each
# deployed-service name to the token env var(s) it requires. event_dispatcher
# and dispatch_worker both list the same pair because they share one .env:
# the dispatcher forwards routed requests to workers using DISPATCH_WORKER_TOKEN,
# so either service alone still needs both vars minted. bluesky needs its own
# launch token (see ``security.require_armed`` in
# ``osprey.services.bluesky_bridge``) plus the API key the bridge presents to
# the co-deployed Tiled catalog. The Tiled key hangs off "bluesky" rather than a
# "tiled" key of its own because "tiled" is never a member of
# ``deployed_services``, so the membership guard in ``_ensure_service_tokens``
# would skip it and the key would never mint.
#
# postgresql is included for a DIFFERENT reason than the others. Its compose
# template *does* carry an insecure ``${ARIEL_DB_PASSWORD:-ariel}`` default, so
# a deploy does not fail without a real secret — left alone the ARIEL store
# silently comes up on a shared, publicly-known password. Minting a per-deploy
# ``ARIEL_DB_PASSWORD`` replaces it with a strong secret that the container
# (POSTGRES_PASSWORD) and the agent's DSN (derived from the ``services.postgresql``
# block by ``resolve_ariel_dsn``, which substitutes the same
# ``${ARIEL_DB_PASSWORD:-ariel}``) read from the same ``.env`` value. An explicit
# ``ariel.database.uri`` still wins when a project sets one.
# NOTE: Postgres only reads POSTGRES_PASSWORD when *initializing* a fresh data
# volume — a pre-existing volume keeps its original password (recreate the
# volume to adopt the minted value).
#
# mongodb is the archiver store, and follows the same shape one step further:
# its compose template carries an insecure ``${MONGO_ROOT_PASSWORD:-osprey}``
# default, and the minted value has to reach THREE readers, not two — the
# container (MONGO_INITDB_ROOT_PASSWORD), the archiver_recorder service writing
# samples in-network, and the agent's own connector, whose config block names
# the variable rather than carrying a value
# (``archiver.mongodb_archiver.auth.password_env: MONGO_ROOT_PASSWORD``). All three
# resolve the same ``.env`` entry, which is what keeps one store openable by
# the process that writes it and the process that reads it. The seeder and
# ``osprey sim apply`` read it from the project ``.env`` explicitly rather than
# from an ambient environment.
# NOTE: mongod, like postgres, reads its root credentials only when
# initializing a fresh data volume — the same stale-volume caveat applies.
#
# graphdb is the Neo4j knowledge-graph store, and follows the postgresql
# rationale with one wrinkle the other three do not have: its compose template
# passes credentials as the COMPOSITE ``NEO4J_AUTH: "neo4j/${GRAPHDB_PASSWORD:-…}"``,
# so the minted value is only the password half. Left alone the store comes up
# on the template's published default, guarding the facility knowledge graph
# the agent answers from. The minted value reaches two readers from this one
# ``.env`` entry — the container, via that composite, and the agent's
# connection resolver, whose ``services.graphdb`` block names the variable
# rather than carrying a value (the archiver's ``password_env`` pattern, not
# the postgres embedded-DSN one, because the neo4j driver takes auth
# separately as ``driver(uri, auth=(user, password))``).
# NOTE: neo4j, like postgres and mongod, adopts its initial password only when
# initializing a fresh data volume — the same stale-volume caveat applies.
_SERVICE_TOKEN_VARS: dict[str, tuple[str, ...]] = {
    "event_dispatcher": ("EVENT_DISPATCHER_TOKEN", "DISPATCH_WORKER_TOKEN"),
    "dispatch_worker": ("EVENT_DISPATCHER_TOKEN", "DISPATCH_WORKER_TOKEN"),
    "bluesky": ("BLUESKY_LAUNCH_TOKEN", "BLUESKY_TILED_API_KEY"),
    # The SECOND plan lane (opt-in ``bluesky.second_lane``), which is a whole
    # stack of its own and therefore gets its own launch token. A shared token
    # would let a launch armed for one machine be replayed against the other,
    # which is exactly the confusion the lane axis exists to remove. No Tiled
    # key: Tiled is the one shared component and lives on lane 1.
    #
    # Enumerated from the lane registry rather than listed, so a lane key added
    # there mints its own token instead of silently sharing lane 1's — the
    # entry every one-per-lane rule below is keyed on.
    **{lane: (f"{lane_env_prefix(lane)}_LAUNCH_TOKEN",) for lane in SECOND_LANE_KEYS.values()},
    # The operator credential for the sidecar's WebAuthMiddleware gate. The
    # sidecar container declares OSPREY_TERMINAL_BIND_HOST, so an empty secret
    # refuses startup instead of minting a value nothing outside the container
    # can learn — the mint here is what makes the deployed panel reachable.
    "bluesky_web": ("OSPREY_TERMINAL_SECRET",),
    # The same operator credential for the two settings services' web gates.
    # Both declare OSPREY_TERMINAL_BIND_HOST, and on a roster deployment no
    # single-user operator supplies the variable, so without the mint the
    # container refuses startup and restarts forever.
    "change_proposals": ("OSPREY_TERMINAL_SECRET",),
    "live_switches": ("OSPREY_TERMINAL_SECRET",),
    # The gate on the optimizer's routes that move hardware. The service
    # refuses those routes while it is empty, so the mint is what arms them.
    "optimizer": ("OPTIMIZER_LAUNCH_TOKEN",),
    # The OPTIMIZER panel's sidecar: its own web gate's operator credential,
    # and the optimizer's launch token, which it attaches to the start and
    # resume it relays. The same .env entry the optimizer reads, so the two
    # always agree.
    "optimizer_web": ("OSPREY_TERMINAL_SECRET", "OPTIMIZER_LAUNCH_TOKEN"),
    # Two identities on one store: the owner ingestion writes with, and the
    # SELECT-only role the agent's raw-SQL path connects as. Both are read by
    # Postgres only while it initializes a fresh volume, and both fill the
    # password slot of a DSN the agent derives.
    "postgresql": ("ARIEL_DB_PASSWORD", "ARIEL_DB_READONLY_PASSWORD"),
    "mongodb": ("MONGO_ROOT_PASSWORD",),
    "graphdb": ("GRAPHDB_PASSWORD",),
}


def builtin_token_vars() -> frozenset[str]:
    """Every variable :data:`_SERVICE_TOKEN_VARS` mints, lane tokens included.

    OSPREY's own credentials only: a projected application's launch token is
    never among them (:func:`_service_token_vars`), so a rule that keeps an
    application off these names never refuses the name it was given.
    """
    return frozenset(var for names in _SERVICE_TOKEN_VARS.values() for var in names)


def _projected_services(config: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The deployed ``services.<key>`` rows an application's manifest projected.

    A projected row is the one kind of service row that names its owning
    application (``services.<key>.app``).
    """
    deployed = {str(s) for s in (config.get("deployed_services") or [])}
    services = config.get("services") or {}
    return {
        str(key): row
        for key, row in services.items()
        if str(key) in deployed and isinstance(row, Mapping) and row.get("app")
    }


def _service_token_vars(config: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """:data:`_SERVICE_TOKEN_VARS` merged with what the projected panels read.

    A projected panel that declares ``launch_token`` carries the variable's name
    as ``services.<key>.launch_token_env``, whatever its container runs; that
    recorded name is minted as it stands. A projected panel holding a roster
    grant on a deployment with no roster (:func:`single_user_operator_services`)
    reads the deployment-wide terminal secret with no default, so it is minted
    for it as it is for the built-in panels.
    """
    from osprey.interfaces.web_auth import OPERATOR_SECRET_ENV

    merged = dict(_SERVICE_TOKEN_VARS)
    alias = single_user_operator_services(config)
    for key, row in _projected_services(config).items():
        name = row.get("launch_token_env")
        names = (str(name),) if name else ()
        if key in alias:
            names = (*names, OPERATOR_SECRET_ENV)
        if names:
            merged[key] = names
    return merged


def service_token_vars(config: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Every service's minted variables for *config*, applications' launch tokens included.

    The one producer for a reader outside this module; ``{}`` answers the static
    map.
    """
    return _service_token_vars(config)


# Vars checked against their _VAR_VALIDATORS constraint when present, but
# NEVER minted — distinct from _SERVICE_TOKEN_VARS (which mints an unset var
# for a deployed service) and from a bare _VAR_VALIDATORS entry alone (which,
# by itself, only fires for a var some deployed service's required_vars
# already pulled in). A var earns a place here when it carries a registered
# format constraint but no osprey-native service in this deploy system's
# world (_SERVICE_TOKEN_VARS / find_service_config's compose templates) ever
# requires it: ARIEL_DSN names an ARIEL Postgres this deploy does not run. A
# deploy that runs its own gets the URI from `resolve_ariel_dsn`, derived from
# `services.postgresql` and the minted ARIEL_DB_PASSWORD, so the var is only
# ever set by an operator pointing at a database provisioned elsewhere — not
# minted by this deploy system's token path, so no _SERVICE_TOKEN_VARS entry
# will ever declare it. This is defense-in-depth, not enforcement: if an
# operator or other tooling nonetheless places ARIEL_DSN into *this*
# project's effective env, it is validated like any other var — never
# fabricated when absent, never auto-minted when malformed, just rejected
# with a named-var/no-value error.
#
# GRAPHDB_PASSWORD earns its place on a SECOND ground, which is why this is a
# set of two rather than a set of ARIEL_DSN-shaped vars. It does have a
# _SERVICE_TOKEN_VARS entry — but only under the "graphdb" key, so the mint and
# the validation above reach it only on a deploy that runs its own graph store.
# The other supported shape is an EXTERNAL store: an explicit
# `services.graphdb.uri` pointing at a Neo4j this deploy does not run, with
# "graphdb" absent from `deployed_services`. On that path the operator writes
# the password into the project `.env` themselves, and it is precisely the
# operator-supplied values — never the minted ones — that the format constraint
# exists to catch. Without this entry the var would be invisible to the deploy
# boundary in exactly the configuration where it is most likely to be malformed.
#
# Membership in both sets is deliberate and costs nothing: on a deploy that
# does run graphdb the validate-only loop re-checks an already-checked value
# with the same pure validator and the same pure forbidden-value lookup. Both
# loops ask both questions in the same order, so which one reaches a given
# value first does not change the diagnosis the operator reads.
_VALIDATE_ONLY_VARS: set[str] = {"ARIEL_DSN", "GRAPHDB_PASSWORD"}


class VolumeInitializedStore(NamedTuple):
    """Where one store's identity lives on the host, for the stale-volume check.

    Five names that must agree with the service's compose template, which
    ``TestRegistryAgreement`` in the per-store mint tests pins field by field:

    * ``service`` — the ``deployed_services`` key, and the name shown to the
      operator;
    * ``volume`` — the *bare* volume name the template declares. Compose
      namespaces it with the project name on the host, so the host-side name is
      ``<project>_<volume>``;
    * ``container`` — the suffix the template appends to the project name in
      ``container_name``. The container is the only host-side record of the
      credential its volume was initialized with;
    * ``cred_env`` — what that credential is called *inside* the container,
      which is not the ``.env`` var name for most of these stores
      (``MONGO_ROOT_PASSWORD`` arrives as ``MONGO_INITDB_ROOT_PASSWORD``,
      ``ARIEL_DB_PASSWORD`` as ``POSTGRES_PASSWORD``);
    * ``cred_prefix`` — the fixed text the template puts *in front of* the
      ``.env`` value when it builds ``cred_env``, stripped back off on the way
      in. Empty for every store whose container variable holds the credential
      and nothing else; ``"neo4j/"`` for graphdb, whose ``NEO4J_AUTH`` is a
      ``<user>/<password>`` composite. Without the strip, the harvested value
      would carry the prefix while ``.env`` does not, and the two places that
      consume it would both be wrong in the same direction: the staleness
      comparison would call every healthy graphdb volume stale, and
      ``--reuse-stores`` would then "restore" ``neo4j/<password>`` into
      ``GRAPHDB_PASSWORD``, re-composing to ``neo4j/neo4j/<password>`` and
      locking the operator out of a store that was working.

    And one field that is policy rather than a name:

    * ``blocking`` — whether a stale value of this credential is a reason to
      refuse the deploy. True for a store's root credential, where a mismatch
      means the store will not authenticate at all. False for a credential the
      deployment is *designed* to do without: the store starts, the feature the
      credential unlocks falls back to the behavior it had before the credential
      existed, and the fallback says so. Refusing there would turn a documented
      degradation into a stop whose only remedy is discarding the volume — so a
      non-blocking credential is adopted when its store's volume is adopted, and
      is silent otherwise.
    """

    service: str
    volume: str
    container: str
    cred_env: str
    cred_prefix: str = ""
    blocking: bool = True


#: Minted vars a service reads ONLY when it initializes a fresh data volume.
#: For every other token, minting a new value and restarting is enough; for
#: these the container keeps whatever it was born with, so a fresh mint
#: beside a surviving volume produces a credential mismatch that shows up as an
#: authentication failure at start rather than as anything about ``.env``.
#:
#: The dangerous case is exactly "minted, not found": an operator who deleted
#: ``.env`` (or just its minted section) while the volumes lived. Every var here
#: is interpolated with a ``:-`` DEFAULT in its compose template, so none
#: carries a ``:?`` guard that would abort the deploy and say so — which is why
#: ``_preflight_stale_store_volumes`` is the only thing standing between that
#: operator and a login that will not work for reasons nothing has named.
_VOLUME_INITIALIZED_VARS: dict[str, VolumeInitializedStore] = {
    "ARIEL_DB_PASSWORD": VolumeInitializedStore(
        service="postgresql",
        volume="ariel_postgres_data",
        container="-ariel-postgres",
        cred_env="POSTGRES_PASSWORD",
    ),
    # The second identity the SAME volume is initialized with: the init script
    # that creates the SELECT-only role runs only while the entrypoint is
    # building a fresh data directory, so a re-minted secret beside a surviving
    # volume is stale for exactly the reason the owner password above is.
    #
    # NOT blocking, and this is the entry the field exists for. A volume older
    # than the role has no `_ro` login to mismatch: the agent starts, its SQL
    # tool refuses every query, and it says so once at start-up, pointing at
    # the how-to section that adopts the role by hand. Refusing
    # would stop every deployment that predates the role on its next start and
    # offer it nothing but discarding the logbook. Listed all the same, so that `--reuse-stores` restores this
    # credential along with the owner password whenever it adopts the volume —
    # adopting one and re-minting the other is how the role quietly stops being
    # reachable on a stack that has it.
    "ARIEL_DB_READONLY_PASSWORD": VolumeInitializedStore(
        service="postgresql",
        volume="ariel_postgres_data",
        container="-ariel-postgres",
        cred_env="ARIEL_DB_READONLY_PASSWORD",
        blocking=False,
    ),
    "MONGO_ROOT_PASSWORD": VolumeInitializedStore(
        service="mongodb",
        volume="archiver_mongodb_data",
        container="-archiver-mongodb",
        cred_env="MONGO_INITDB_ROOT_PASSWORD",
    ),
    # Neo4j reads NEO4J_AUTH only while initializing an empty /data, and that
    # volume carries the server's auth store — so it belongs here for the same
    # reason the three above do. What is different is only the spelling: the
    # template composes `neo4j/${GRAPHDB_PASSWORD:-…}`, so the container-side
    # value is the bare password with a fixed user prefix on it, which
    # `cred_prefix` takes back off. The plugins volume is deliberately NOT
    # named: it holds a downloaded jar, carries no credential, and a store is
    # listed here for the volume whose survival makes a credential unusable.
    "GRAPHDB_PASSWORD": VolumeInitializedStore(
        service="graphdb",
        volume="graphdb_data",
        container="-graphdb",
        cred_env="NEO4J_AUTH",
        cred_prefix="neo4j/",
    ),
}


# Service key of the Bluesky plan lane every project has had since the bridge
# shipped, and the keys the OPT-IN second lane can take. A lane is named for
# the control-system target it serves, never for its index, so which one exists
# depends on which target the deployment baseline is (see ``_inject_bluesky``).
# Lane 1 keeps the historical key, which is what lets every per-lane name below
# collapse to its pre-lane spelling on the single-lane deployment every
# existing project is.
#
# Both come from ``osprey.bluesky_bridge_connection``, the one registry of lane
# service keys. Provisioning a lane the build can render but this module cannot
# name would deploy a bridge with no launch token minted for it.
_BLUESKY_LANE_ONE = LANE_ONE
_BLUESKY_SECOND_LANE_KEYS = tuple(SECOND_LANE_KEYS.values())


def _bluesky_lane_keys(config: dict) -> list[str]:
    """The Bluesky plan lanes this deployment renders, in render order.

    Read off ``deployed_services`` — the same membership rule every other
    provisioning step here is gated on — rather than off ``services``, so a
    block left in config.yml but not deployed provisions nothing.

    Args:
        config: Raw deploy config.

    Returns:
        ``[]`` for a deploy with no bluesky bridge, ``["bluesky"]`` for the
        single-lane case, and lane 1 followed by the second lane's key for a
        two-lane deploy.
    """
    services = {str(service) for service in (config.get("deployed_services") or [])}
    if _BLUESKY_LANE_ONE not in services:
        return []
    return [_BLUESKY_LANE_ONE] + [key for key in _BLUESKY_SECOND_LANE_KEYS if key in services]


def _bluesky_lane_env_prefix(lane_key: str) -> str:
    """The ``.env`` variable prefix a lane's own secrets are minted under.

    ``bluesky`` -> ``BLUESKY``, which is every pre-lane variable name spelled
    exactly as it always was; ``bluesky_va`` -> ``BLUESKY_VA``. The name INSIDE
    each container never changes — the image is lane-agnostic — so this prefix
    only ever names the host-side variable the compose template interpolates.

    Args:
        lane_key: A lane's ``services.<lane>`` key.

    Returns:
        The upper-cased prefix.
    """
    return lane_key.upper()


def _bluesky_curve_dir(lane_key: str = _BLUESKY_LANE_ONE) -> Path:
    """Document-plane CURVE certificate directory for one lane.

    Relative to the project directory, and fixed by the read-only mounts the
    bluesky compose template declares
    (``./var/runtime/<lane>_curve/<side>`` -> ``/app/curve``) together with
    the certificate paths it hardcodes into each container's environment, so
    this function and that template are one contract: change either and the
    bridge refuses to bind its proxy.

    Under the state zone's ``runtime`` child
    (:data:`~osprey.utils.workspace.RUNTIME_DIR_RELPATH`): ``osprey up`` mints
    the certificates itself, and the state zone is never hashed, never staged
    and never in an image, so a successful start never marks its own build out
    of date and the private keys never leave the host.

    Per lane rather than shared, and that is the point: a single keypair would
    authenticate either lane's publisher to either lane's proxy, so a plan
    running on one machine could inject documents into the other's run
    history. Lane 1's directory keeps its historical name.

    Args:
        lane_key: A lane's ``services.<lane>`` key.

    Returns:
        The lane's certificate directory, relative to the project directory.
    """
    var_dir = Path(repo_layout.entry("var").path)
    return repo_layout.child_path(var_dir, "var", "runtime") / f"{lane_key}_curve"


# Control-plane (RE Manager 0MQ control socket) CURVE keypair. Unlike the
# document plane's certificates these are z85 key *strings*, not files:
# ``start-re-manager`` and ``bluesky-queueserver-api`` both read them straight
# out of the environment, so the compose template passes them through from the
# project ``.env`` under these OSPREY-namespaced names.
#
# Spelled here as lane 1's names and derived per lane by
# ``_qserver_zmq_key_vars``: a second lane runs a second manager on a second
# control socket, and one keypair across both would let either lane's bridge
# drive the other lane's queue.
_QSERVER_ZMQ_PRIVATE_KEY_VAR = "BLUESKY_QSERVER_ZMQ_PRIVATE_KEY"
_QSERVER_ZMQ_PUBLIC_KEY_VAR = "BLUESKY_QSERVER_ZMQ_PUBLIC_KEY"

#: Suffixes the per-lane control-plane variable names are built from — the
#: halves of lane 1's names after its ``BLUESKY`` prefix, so the two spellings
#: cannot drift apart.
_QSERVER_ZMQ_PRIVATE_KEY_SUFFIX = _QSERVER_ZMQ_PRIVATE_KEY_VAR.removeprefix("BLUESKY")
_QSERVER_ZMQ_PUBLIC_KEY_SUFFIX = _QSERVER_ZMQ_PUBLIC_KEY_VAR.removeprefix("BLUESKY")


def _qserver_zmq_key_vars(lane_key: str = _BLUESKY_LANE_ONE) -> tuple[str, str]:
    """The ``(private, public)`` control-plane variable names for one lane.

    Args:
        lane_key: A lane's ``services.<lane>`` key.

    Returns:
        The two ``.env`` variable names, which for lane 1 are exactly
        :data:`_QSERVER_ZMQ_PRIVATE_KEY_VAR` / :data:`_QSERVER_ZMQ_PUBLIC_KEY_VAR`.
    """
    prefix = _bluesky_lane_env_prefix(lane_key)
    return (
        f"{prefix}{_QSERVER_ZMQ_PRIVATE_KEY_SUFFIX}",
        f"{prefix}{_QSERVER_ZMQ_PUBLIC_KEY_SUFFIX}",
    )


def _report_fact(message: str, /, *, wrote: tuple[str, object] | None = None) -> None:
    """Report ``message`` under this module's logger.

    The promotion contract lives in :func:`osprey.cli.output.report_fact`; this
    binds it to the lifecycle logger so call sites pass the line alone.

    Args:
        message: The finished inline line, built by the caller.
        wrote: The closing-ledger row, passed through as
            :func:`osprey.cli.output.report_fact` documents it.
    """
    output.report_fact(logger, message, wrote=wrote)


def _warn_fact(summary: str, detail: str | None = None, remedy: str | None = None, /) -> None:
    """Warn under this module's logger, in the run's own column.

    The promotion contract lives in :func:`osprey.cli.output.warn_fact`; this
    binds it to the lifecycle logger so call sites pass the words alone.

    Args:
        summary: What went sideways, in one line.
        detail: What an operator needs in order to judge it.
        remedy: The one thing to do about it, if there is an honest one.
    """
    output.warn_fact(logger, summary, detail, remedy)


#: What the knob diff below is a diff of. Named once because both halves of the
#: report -- the block the operator reads and the record the sinks keep -- open
#: with it, and a heading that said two different things would read as two
#: different findings.
_KNOB_DIFF_TITLE = "The archive's knobs changed since it was seeded:"


def _report_knob_diff(comparison) -> None:
    """Print the archive's knob diff, and keep its record for the log sinks.

    A knob diff is a block of facts about one thing, which is the shape
    :func:`osprey.cli.output.section` renders: the heading, then one indented
    ``knob   stored -> expected`` row per field that moved. The rows are built
    from the comparison's own ``differences`` rather than from its one-line
    ``describe()``, so the column the operator scans is a real column instead of
    a sentence that happens to line up.

    The record stays exactly what it was -- the heading and ``describe()``, at
    the level they always had -- so a log file still reads the way it read
    before. The altitude gate drops both on a normal run, which is what keeps
    the printed block from arriving twice.

    Args:
        comparison: The seeder's fingerprint verdict, carrying the
            ``(key, stored, expected)`` triples for the fields that moved.
    """
    output.section(
        _KNOB_DIFF_TITLE,
        [(key, f"{stored!r} -> {expected!r}") for key, stored, expected in comparison.differences],
    )
    logger.key_info(_KNOB_DIFF_TITLE)
    logger.key_info(comparison.describe())


def _append_env_block(env_path: Path, comment: str, values: dict[str, str]) -> None:
    """Append a commented block of ``KEY=value`` lines to the project ``.env``.

    The single write convention for every deploy-time provisioner that adds to
    the project ``.env``: keep any trailing newline sane, append rather than
    rewrite (an operator's own entries are never touched), and ``chmod 0o600``
    afterwards.

    The ``chmod`` is unconditional even for blocks whose own values are not
    secret (the EPICS-substrate device names, say). The project ``.env`` is
    secrets-destined by construction — service auth tokens and the RE manager's
    control-socket private key land in the same file — so the mode is a
    property of the file, not of any one block. Keeping it here means no call
    site has to judge whether its own values are sensitive, and a provisioner
    that happens to be the one that *creates* ``.env`` cannot leave a
    world-readable file behind for a later block to fill with secrets.

    Args:
        env_path: Project ``.env`` path.
        comment: Header comment for the appended block, written verbatim after
            a ``# `` prefix.
        values: Variables to append, in the order they should be written.
    """
    prefix = ""
    if env_path.is_file():
        text = env_path.read_text(encoding="utf-8")
        if text and not text.endswith("\n"):
            prefix = "\n"
    block = "".join(f"{k}={v}\n" for k, v in values.items())
    with env_path.open("a", encoding="utf-8") as fh:
        fh.write(f"{prefix}# {comment}\n{block}")
    os.chmod(env_path, 0o600)


def _ensure_service_tokens(
    config: dict,
    expose_network: bool,
    env_path: Path | None = None,
) -> set[str]:
    """Self-provision required fail-closed service tokens into ``env_path``.

    :returns: The ``_VOLUME_INITIALIZED_VARS`` names this call actually minted —
        the subset whose brand-new value a pre-existing data volume would
        ignore. Empty on the common paths (nothing minted, or nothing minted
        that a volume adopts), and the input to
        ``_preflight_stale_store_volumes``.

    ``osprey up`` passes the deployment repo's own ``.env`` explicitly; a caller
    that passes nothing falls back to a cwd-relative ``.env`` (see the
    assignment below). Everything the rest of this docstring says about "the
    ``.env``" is about the file the caller named.

    For any token var (per :func:`_service_token_vars`, keyed by the deployed
    services present) unset — or present with an empty value — in BOTH the
    process env and that ``.env``,
    generate a strong random value (``_generate_token``: ``token_urlsafe(32)``
    unless the var registers a different alphabet in ``_VAR_GENERATORS``) and
    append it to ``.env``
    (``chmod 0o600``, matching the build-time convention). Existing non-empty
    values are never overwritten, so re-running ``osprey up`` is idempotent.
    No-op unless a token-requiring service is actually deployed.

    **An empty value is not a decision here.** Osprey's general rule is that an
    explicitly empty variable is the operator saying *leave this alone* — a
    blank ``NO_PROXY=`` is a real setting, and a missing line is not the same
    thing. These vars are the deliberate exception, because every name this loop
    can reach is a machine-generated secret with no meaningful empty state. An
    empty one does not switch a service's authentication off; it runs the
    service with no authentication at all, and for the three store passwords it
    hands the container back the published default its compose template
    interpolates with ``:-``. Nothing is expressible as ``TOKEN=`` that leaving
    the var unset does not express better, so the operator gives up nothing and
    a deploy stops coming up unauthenticated with nobody told. The same
    judgement is already made one function over, for the RE manager's
    control-socket keys — see ``_is_set`` inside
    :func:`_ensure_bluesky_qserver_zmq_keys`, which spells out that an empty
    value is not honoured there either. This brings the token path into
    agreement with it rather than adding a third convention.

    The exception is bounded by ``required_vars``, and that bound is what makes
    it safe: it is exactly ``_SERVICE_TOKEN_VARS`` filtered by
    ``deployed_services`` membership (built below, from a module constant no
    runtime path mutates), so the only names whose empty spelling is overridden
    are the machine-minted secrets that map declares. Nothing else travelling in
    this ``.env`` can reach the predicate — the proxy settings (``HTTP_PROXY``,
    ``NO_PROXY``), where a blank value *is* the setting, belong to neither
    ``_SERVICE_TOKEN_VARS`` nor ``_VALIDATE_ONLY_VARS``, and the validate-only
    loop below never mints anything at all.

    Whatever a value's origin, it is then checked at the boundary: one that
    matches a compose template's published default is refused by name
    (``_is_forbidden_value``), and one that fails a registered format constraint
    is refused too. A minted value satisfies both by construction, so either
    finding is always about a value an operator supplied.

    Minting over a blank also rewrites this process's copy of it. The deploy
    loads the project ``.env`` over its own environment before reaching here, so
    a blank line in that file leaves a stale empty variable behind that would
    outrank the newly appended line for compose's interpolation. The file is the
    source of truth and the environment is its mirror, so both are updated
    together; a name that was never in the environment stays out of it.

    One empty spelling is still left alone, because minting cannot repair it: a
    var the ``.env`` does not carry at all, exported empty in the deploying
    shell. That export is the operator's own, it outranks any ``--env-file``
    line a mint would write, and overwriting a shell the deploy does not own is
    not this function's business — so writing one would report a mint that
    changes nothing. It keeps the older treatment: on a loopback deploy the service
    fails closed on its own; on a deployment the build rendered as reachable
    off-host (a wildcard bind, or the host-networked web-terminal stack) we
    refuse rather than bind a fail-open-at-bind server to all interfaces.

    Minting is unconditional for every var a deployed service declares: these
    tokens authenticate *network callers* to a service's own HTTP boundary and
    are not a hardware-safety layer. Whether a plan or a write is permitted is
    decided at the connector (the login tier's ``control_system.writes``, the
    owner's switch, and the per-put channel limits), which every write path —
    agent-side and bridge-side alike — must still clear. No deploy-time value is read here for safety semantics.

    A mint lands once and stays there. Nothing is copied anywhere afterwards:
    the file written here IS the deployment's one secret store, sitting at the
    repo root beside the ``profile.yml`` that describes the stack, and it is the
    same file compose is pointed at (``--env-file <repo>/.env``). A second copy
    owned by the profile must never be written: two stores drift, and a rebuild
    reading the wrong one mints secrets the running containers reject. One
    directory, one file, no second copy to keep in step.

    Independently of the above, every var in ``_VALIDATE_ONLY_VARS``
    (e.g. ``ARIEL_DSN``) is checked against both its ``_VAR_FORBIDDEN_VALUES``
    entry and its ``_VAR_VALIDATORS`` constraint
    when present in the effective env — but never minted, and never required:
    this runs even when no deployed service pulls in any ``_SERVICE_TOKEN_VARS``
    entry at all, since a validate-only var's presence does not depend on
    ``deployed_services`` membership.
    """
    minted_volume_initialized: set[str] = set()
    deployed_services = config.get("deployed_services")
    services = {str(s) for s in (deployed_services or [])}

    # Iterate the map (not the deployed `services` set) so var order is
    # deterministic regardless of set iteration order or config.yml ordering.
    required_vars: list[str] = []
    seen: set[str] = set()
    for svc_name, token_vars in _service_token_vars(config).items():
        if svc_name not in services:
            continue
        for var in token_vars:
            if var not in seen:
                seen.add(var)
                required_vars.append(var)

    # Unlike required_vars (below), _VALIDATE_ONLY_VARS carries no minting
    # obligation, so nothing here short-circuits on an empty required_vars —
    # env_path must resolve regardless of whether any service needs a token.
    if env_path is None:
        env_path = Path(".env")

    # Scan the WHOLE file, ahead of everything else, because compose mangles a
    # `$` on BOTH routes out of this file and every deploy uses both:
    #
    #   * `--env-file .env` (see _env_file_args) makes it the substitution
    #     source for the compose DOCUMENT, so every `environment: - X=${X}`
    #     entry — how most services here receive their secrets — resolves
    #     through it;
    #   * services that list the chain read it via `env_file:`, and the
    #     dispatch worker reads `.env.dispatch-worker`, generated from the
    #     chain's values, so a `$` here reaches the worker on that route too.
    #
    # Measured on Docker Compose v2.34: `h0rse$battery` substitutes to `h0rse`,
    # and `secret$HOME` to the deploy host's home path with NO warning at all.
    # podman-compose eats only the braced `${...}` form — a different mangling
    # of the same file, which is why the rule is "no `$`" and not "no
    # interpolating `$`".
    # So the check cannot be per-var — _validate_var below only ever sees the
    # deployed services' _SERVICE_TOKEN_VARS plus _VALIDATE_ONLY_VARS, while
    # the provider API key, the olog password and the wiki-search token all
    # travel in this file and are in neither set.
    #
    # Before the mint, deliberately. Scanning after would leave freshly minted
    # tokens appended to a .env the deploy then refuses to use, so the operator
    # fixes the offending value and the next run mints a second set beside the
    # first. Nothing is lost by checking early: every minted value is `$`-free
    # by construction (see the alphabets in service_tokens), which the generator
    # self-rejection test pins.
    #
    # The file — not the effective value — is what matters: compose reads it
    # off disk, so a process-env override never reaches a container this way.
    if env_path.is_file():
        offenders = compose_unsafe_vars(parse_dotenv_file(env_path))
        if offenders:
            raise ComposeInterpolationError(offenders, env_path)

    # The rest of the chain rides the SAME two routes: `.env.shared` is one of
    # the `--env-file` fragments on the docker shape, a member of the
    # `env_file:` list of every service that lists the chain, and a source of
    # `.env.dispatch-worker`, so a `$` there is mangled exactly like one in
    # `.env`. The podman shape re-scans the chain in
    # _write_env_merged_for_compose, but that runs only on the podman branch —
    # this scan is the one every provider gets. (`.env` is re-scanned as a
    # chain member; the file-specific refusal above keeps its precise path.)
    chain_offenders = compose_unsafe_vars_in_chain(env_path.parent)
    if chain_offenders:
        raise ComposeInterpolationError(
            chain_offenders,
            " + ".join(str(path) for path in chain_files(env_path.parent)),
        )

    if required_vars:
        existing = parse_dotenv_file(env_path) if env_path.is_file() else {}

        generated: dict[str, str] = {}
        for name in required_vars:
            # Process env wins over .env (matches docker compose --env-file).
            # "Present" means present with a NON-EMPTY value: for these vars an
            # empty spelling is a blank, not a decision (see the docstring).
            #
            # The second clause is not the presence rule — it is the one empty
            # spelling a mint cannot repair. A name absent from the `.env` but
            # exported empty in the deploying shell came from the shell alone,
            # and that export outranks the `--env-file` line this would append
            # for compose's interpolation, so minting would report a token no
            # container ever receives. Left alone, and caught below instead.
            # (A name the `.env` *does* carry is a different case: the deploy
            # has already loaded that file over this process's environment, so
            # the empty copy sitting in `os.environ` is the file's own value
            # mirrored, not a second opinion — see the write-back below.)
            exported_only = name in os.environ and name not in existing
            present = bool(_effective_value(name, existing).strip()) or exported_only
            if present:
                continue  # keep the operator's value
            generated[name] = _generate_token(name)

        if generated:
            _append_env_block(
                env_path,
                "Auto-generated service auth tokens (osprey up)",
                generated,
            )
            # Only the names minted OVER an empty `.env` entry are in the
            # environment already: the deploy loads the project `.env` over this
            # process before it gets here, so the blank line just replaced left a
            # stale empty copy behind. That copy would outrank the file for
            # compose's interpolation and for the validation below — a token
            # minted, reported, and then not delivered. Replace it, so the file
            # and its in-process mirror say the same thing. Names absent from
            # the environment stay absent; they reach the containers through
            # `--env-file` as they always have.
            for name, value in generated.items():
                if name in os.environ:
                    os.environ[name] = value
            # Report the count inline and the key names in the ledger — NEVER
            # the values.
            _report_fact(
                f"minted {len(generated)} service auth token(s) → .env",
                wrote=(
                    ".env",
                    f"{', '.join(generated)} (gitignored; keep them secret)",
                ),
            )

            # A mint is the moment the volume-initialized vars become a hazard:
            # the value is new, and any volume that already exists will keep
            # ignoring it. Report them upward rather than warning here — whether
            # this is the ordinary first deploy (no volume yet, nothing wrong)
            # or a mismatch that cannot work is not a guess: it is one
            # label-filtered `volume ls` away, which is what
            # _preflight_stale_store_volumes asks before anything starts.
            minted_volume_initialized |= {
                name for name in generated if name in _VOLUME_INITIALIZED_VARS
            }

    # Validate the effective value of every required var — whichever of
    # process env, an existing .env, or a value just minted above the caller
    # actually sees — against its registered _VAR_VALIDATORS constraint (if
    # any). Unconditional: runs on every deploy path, not only for a deployment
    # that is reachable off-host, so a malformed operator-supplied value is
    # caught on the default loopback deploy too.
    # Re-parse .env since the mint step above may have just appended to it.
    post = parse_dotenv_file(env_path) if env_path.is_file() else {}
    for name in required_vars:
        effective = _effective_value(name, post)
        # Still reachable, and now for exactly one shape. A blank carried by the
        # `.env` was minted over above, so an empty effective value at this
        # point means the var is exported empty in a shell whose `.env` never
        # mentions it — the one spelling the mint deliberately leaves alone. The
        # remedy therefore names the environment, not `.env`: adding a line to
        # the file would not change what compose resolves while that export
        # stands.
        if expose_network and not effective.strip():
            raise RuntimeError(
                f"{name} is empty; refusing to start a deployment that is reachable "
                f"off-host with an empty token. Unset {name} in the environment and let "
                f"`osprey up` mint one, or export a strong secret."
            )
        # Ahead of the format check so the more specific diagnosis wins. A
        # registered forbidden value is well-formed by construction — that is
        # exactly why no validator can catch it — but a var could later register
        # one that is not, and "your password is public" is the finding an
        # operator needs first either way. Narrow by construction: a var reaches
        # here holding either a value minted moments ago or one an operator
        # supplied, so a match means the operator pinned the template's published
        # default as their real password.
        if effective and _is_forbidden_value(name, effective):
            _raise_forbidden_var(name)
        if effective and not _validate_var(name, effective):
            _raise_invalid_var(name, effective)

    # Validate-only vars (ARIEL_DSN): checked when present in the same
    # effective-value sense as required_vars above, but never minted when
    # absent and never required to unblock a deploy — see _VALIDATE_ONLY_VARS'
    # docstring for why no _SERVICE_TOKEN_VARS entry can express this.
    for name in _VALIDATE_ONLY_VARS:
        effective = _effective_value(name, post)
        if not effective:
            continue  # absent — never fabricated, never minted
        # Same two checks in the same order as the required_vars loop above, and
        # for a sharper reason here: a value reaching THIS loop was never minted,
        # so it is operator-supplied by construction. Pinning a template's
        # published default is exactly the mistake an operator wiring up an
        # external store makes — they copy the fallback out of the compose file —
        # and the forbidden map is the only check that can see it, since such a
        # value is well-formed by every format rule its var registers.
        if _is_forbidden_value(name, effective):
            _raise_forbidden_var(name)
        if not _validate_var(name, effective):
            _raise_invalid_var(name, effective)

    return minted_volume_initialized


def _volume_initialized_vars_that_would_be_minted(config: dict, env_path: Path) -> set[str]:
    """Which store credentials a mint on this config *would* generate.

    The same rule ``_ensure_service_tokens`` mints by — no non-empty value in
    either the process env or the ``.env``, and not left alone as an export the
    mint cannot reach — evaluated without writing anything. It exists
    for ``restart``, which has to run the stale-volume check BEFORE its ``down``:
    the ``down`` removes the store containers, and with them the only host-side
    copy of the credential each surviving volume was initialized with. Asking
    after the stop would find every volume unrecoverable, having just made it so.
    """
    from osprey_connectors.dotenv import parse_dotenv_file

    services = {str(s) for s in (config.get("deployed_services") or [])}
    on_disk = parse_dotenv_file(env_path) if env_path.is_file() else {}

    def _would_mint(var: str) -> bool:
        # Kept in step with the predicate in _ensure_service_tokens: a blank
        # entry in the .env is minted over, so predicting "not minted" for one
        # would let restart skip the very store whose credential is about to
        # change. The export carve-out is mirrored for the same reason.
        exported_only = var in os.environ and var not in on_disk
        return not exported_only and not _effective_value(var, on_disk).strip()

    return {
        var
        for var, store in _VOLUME_INITIALIZED_VARS.items()
        if store.service in services and _would_mint(var)
    }


def _harvest_original_credential(probe, project: str, store: VolumeInitializedStore) -> str | None:
    """The credential *store*'s volume was initialized with, if still readable.

    ``None`` whenever the container is gone, carries no such variable, or holds
    an empty one — every case in which the volume cannot be reopened and the
    only way forward is to discard it.

    The returned value is always in ``.env`` terms, never container terms:
    ``store.cred_prefix`` is stripped here rather than at either call site,
    because this is the single point both of them read the credential through —
    the staleness comparison against the ``.env`` value, and the
    ``--reuse-stores`` write back into it. Stripping in one place is what keeps
    those two from disagreeing about what the credential is. A composite that
    is nothing but its prefix (``"neo4j/"``, an empty password) reduces to the
    empty string and is reported as unreadable, which is what it is.
    """
    env = probe.env_of_container(f"{project}{store.container}")
    if not env:
        return None
    raw = env.get(store.cred_env)
    if not raw:
        return None
    return raw.removeprefix(store.cred_prefix) or None


def _stale_store_volumes(
    probe,
    project: str,
    minted: set[str],
    services: set[str],
    env_path: Path,
) -> tuple[list[tuple[str, VolumeInitializedStore]], dict[str, str | None]]:
    """Stores whose surviving data volume will reject the credential in ``.env``.

    Read-only, and asked of the runtime rather than assumed: a credential beside
    no volume is the ordinary first deploy, and one beside a surviving volume
    may be unusable. Only the runtime knows which.

    A store qualifies on either of two independent grounds, because neither
    alone covers the ground the other does:

    * *this run minted the credential* — the value is brand new and a volume
      that already exists never adopted it. The only rule that can speak for a
      store whose container is gone, since there is then nothing to compare
      against;
    * *the store's own container disagrees with ``.env``* — a running container
      holds the credential the volume actually has, so a ``.env`` that differs
      cannot authenticate no matter who wrote it or how long ago. This is the
      rule that recognises a deployment already in the broken state, where a
      previous run's mint is sitting in ``.env`` and nothing new is minted.

    Deliberately NOT a third ground: a surviving volume with no container to
    compare against and nothing minted. That is simply a stopped deployment —
    the normal way one sits between sessions — and refusing it would block
    every start.

    Returns the qualifying ``(env_var, store)`` pairs in
    ``_VOLUME_INITIALIZED_VARS`` order (so a multi-store report reads the same
    way every time), together with each one's harvested original credential —
    ``None`` where the volume can no longer be reopened.
    """
    from osprey_connectors.dotenv import parse_dotenv_file

    try:
        existing = {resource.name for resource in probe.volumes_for_project(project)}
    except RuntimeError as exc:
        # A runtime that cannot answer must not become a deploy-blocking verdict
        # of its own: fall through to the start, where the store's own
        # authentication failure still reports the mismatch the old way.
        logger.warning("Could not check this deployment's data volumes: %s", exc)
        return [], {}

    on_disk = parse_dotenv_file(env_path) if env_path.is_file() else {}
    stale: list[tuple[str, VolumeInitializedStore]] = []
    originals: dict[str, str | None] = {}

    for var, store in _VOLUME_INITIALIZED_VARS.items():
        if store.service not in services:
            continue
        if f"{project}_{store.volume}" not in existing:
            continue

        original = _harvest_original_credential(probe, project, store)
        # The value compose will actually substitute: a shell export outranks
        # --env-file, the same precedence _ensure_service_tokens mints by and
        # _preflight_env_shadowing warns about.
        effective = _effective_value(var, on_disk)
        disagrees = original is not None and bool(effective) and original != effective

        if var in minted or disagrees:
            stale.append((var, store))
            originals[var] = original

    return stale, originals


def _preflight_stale_store_volumes(
    config: dict,
    minted: set[str],
    env_path: Path,
    *,
    reuse_stores: bool = False,
) -> None:
    """Abort before anything starts when a fresh credential meets an old volume.

    A refusal rather than a warning, and here rather than at the store's own
    health probe, for two reasons that both come down to what ``compose up``
    does on its way past:

    * it recreates the store container — and that container's environment is
      the only host-side record of the credential its volume was initialized
      with. Starting the stack overwrites it with the value that cannot work,
      turning a recoverable mismatch into a permanently orphaned volume;
    * it builds the project image first, so the store's own "Authentication
      failed" arrives minutes later and names only whichever store was probed
      first, leaving the rest to be found one restart at a time.

    With *reuse_stores*, adopt the volumes instead: restore each store's
    original credential to ``env_path`` in place of the value just minted. That
    is only possible while the store's container survives, so a run that cannot
    reopen every stale volume still refuses rather than starting a stack that
    is half-adopted and half-doomed.

    :raises RuntimeError: if any deployed store has a surviving volume that will
        reject the credential in ``env_path``, and this run is not able (or not
        asked) to adopt it.
    """
    services = {str(s) for s in (config.get("deployed_services") or [])}
    if not any(store.service in services for store in _VOLUME_INITIALIZED_VARS.values()):
        return  # the fast path: no volume-initialized store is deployed at all

    # Imported here, not at module scope: reset.py imports THIS module, so a
    # top-level import would close a cycle. RuntimeProbe is the codebase's one
    # container-runtime conversation seam — every listing label-filtered, every
    # removal naming exactly one resource — and nothing here removes anything.
    from osprey.deployment.reset import RuntimeProbe

    project = resolve_project_name(config)
    probe = RuntimeProbe(get_runtime_command(config)[0], run=subprocess.run)

    stale, originals = _stale_store_volumes(probe, project, minted, services, env_path)
    # Only a blocking credential can produce a refusal or make one unavoidable.
    # A non-blocking one rides along with its store's adoption and is otherwise
    # not the operator's problem — see VolumeInitializedStore.blocking.
    blocking = [(var, store) for var, store in stale if store.blocking]
    if not blocking:
        return

    if reuse_stores and all(originals[var] is not None for var, _ in blocking):
        _adopt_original_credentials(env_path, stale, originals)
        return

    raise RuntimeError(
        _stale_store_report(project, env_path, blocking, originals, reuse_stores=reuse_stores)
    )


def _adopt_original_credentials(
    env_path: Path,
    stale: list[tuple[str, VolumeInitializedStore]],
    originals: dict[str, str | None],
) -> None:
    """Put each store's original credential into ``.env``, replacing any mint.

    Both shapes occur, because the two start paths reach here at opposite sides
    of the mint. ``up`` has already minted, so the file carries a fresh
    assignment that must be *rewritten in place* — appending instead would leave
    two assignments of one name, and which wins would depend on the reader
    (compose takes the last; a human takes the first they see). ``restart``
    checks before its ``down`` and therefore before any mint, so the file may
    not carry the name at all and the value has to be appended.
    """
    from osprey_connectors.dotenv import parse_dotenv_file

    text = env_path.read_text(encoding="utf-8") if env_path.is_file() else ""
    on_disk = parse_dotenv_file(env_path) if env_path.is_file() else {}

    absent: dict[str, str] = {}
    for var, _store in stale:
        original = originals[var]
        if original is None:
            # Only a non-blocking credential reaches here unreadable: the
            # caller refuses rather than adopt when a blocking one is gone.
            # Leave the fresh mint standing — the feature it unlocks falls
            # back and says so, which is what it does on a volume that
            # never had the credential at all.
            continue
        if var in on_disk:
            text = re.sub(
                rf"^{re.escape(var)}=.*$",
                f"{var}={original}",
                text,
                flags=re.MULTILINE,
            )
        else:
            absent[var] = original
    env_path.write_text(text, encoding="utf-8")
    if absent:
        _append_env_block(
            env_path,
            "Credentials adopted from pre-existing data volumes (osprey up --reuse-stores)",
            absent,
        )

    written = parse_dotenv_file(env_path)
    # A credential the container no longer carries was skipped above rather than
    # restored, and only a non-blocking one reaches here in that state — the
    # caller refuses outright when a blocking credential is unrecoverable.
    missed = [
        var for var, _ in stale if originals[var] is not None and written.get(var) != originals[var]
    ]
    if missed:
        raise RuntimeError(
            f"Could not restore {', '.join(sorted(missed))} in {env_path.resolve()}. "
            "Edit the file by hand, or re-run without --reuse-stores."
        )

    _report_fact(
        f"Adopted {len(stale)} pre-existing data volume(s): restored the credential(s) "
        f"{', '.join(var for var, _ in stale)} they were initialized with into "
        f"{env_path.resolve()}. Values are never printed."
    )


def _stale_store_report(
    project: str,
    env_path: Path,
    stale: list[tuple[str, VolumeInitializedStore]],
    originals: dict[str, str | None],
    *,
    reuse_stores: bool,
) -> str:
    """The refusal text: what is stale, and which way out each store leaves open.

    Names variables and volumes, never values — the same rule every other
    secret-touching line on this path follows.
    """
    lines = [
        f"{len(stale)} store(s) of this deployment have a data volume that predates the "
        f"credentials just generated in {env_path.resolve()}.",
        "Each store reads its root credential only while initializing an empty volume, so it "
        "keeps the password it was created with and will reject the new one:",
        "",
    ]
    for var, store in stale:
        lines.append(f"    {store.service:<12} {project}_{store.volume}")
        if originals[var] is None:
            lines.append(f"    {'':<12} its container is gone — the original is unrecoverable")
        else:
            lines.append(f"    {'':<12} original recoverable from {project}{store.container}")
    lines.append("")

    recoverable = [var for var, _ in stale if originals[var] is not None]
    if reuse_stores:
        lines.append(
            "--reuse-stores cannot reopen every volume: a store whose container has been "
            "recreated no longer holds the credential its volume was initialized with."
        )
        if recoverable:
            lines.append(
                f"The other {len(recoverable)} could be adopted, but starting a stack that is "
                "half-adopted and half-doomed only moves the failure later."
            )
    elif len(recoverable) == len(stale):
        lines.append("--reuse-stores     keep the data: restore the original credential(s) to .env")
    lines.append("`osprey reset` re-initializes the whole stack, discarding the data in it.")
    lines += ["", "Nothing was started and no image was built."]
    return "\n".join(lines)


def _refuse_retired_scenario_state(config: dict, repo_root: Path | str) -> None:
    """Abort a start whose active-scenario file no simulator of this OSPREY reads.

    The simulator container reads the file as it starts and would stop on it;
    here the refusal comes before a container is touched, with the line to change.

    :param config: The render's config.
    :param repo_root: The deployment repo root.
    :raises RuntimeError: if a simulator target's file states a retired key.
    """
    from osprey.simulation.targets import scenario_state_refusal

    refusal = scenario_state_refusal(config, Path(repo_root))
    if refusal is not None:
        raise RuntimeError(f"The active scenarios cannot be read: {refusal}")


def _refuse_invented_history(config: dict) -> None:
    """Abort a deploy that would stand up a machine with a fabricated past.

    The honesty rule's deploy-time site. ``osprey build`` refuses to write the
    pairing and the MCP server refuses to start on it, but neither covers the
    deploy of a project whose ``config.yml`` was edited after the build — and a
    deploy is where the pairing becomes a running stack other people trust.

    Keyed on ``control_system.type`` alone, exactly as the other two sites are,
    rather than on ``deployed_services``: a step that provisions a service only
    cares whether the service is here, while this one is asking what the
    deployment claims about itself. An attached project deploying no simulator
    container of its own still points its agent at one.

    Both keys are resolved through nested sections only, the way ``ConfigBuilder``
    reads a rendered ``config.yml`` — see
    :func:`~osprey_connectors.honesty.pairing_in_rendered_config`.

    The refused machine is *named* in the message rather than assumed: the
    pairing covers every type in
    :data:`~osprey_connectors.types.INVENTED_HISTORY_TYPES`, so a deployment
    baselined on the stand-in must be told about the stand-in and not about
    a virtual accelerator it does not run.

    :param config: Raw deploy config (the rendered project's ``config.yml``).
    :raises RuntimeError: if the config pairs a machine this deployment stands up
        for itself — a virtual accelerator or the stand-in — with the mock
        archiver, an unset ``archiver.type`` included.
    """
    from osprey_connectors.honesty import VA_MOCK_ARCHIVER_WHY, pairing_in_rendered_config
    from osprey_connectors.types import resolve_control_system_type

    pairing = pairing_in_rendered_config(config)
    if not pairing.is_invented_history:
        return

    # The same section, read by the same resolver ``pairing_in_rendered_config``
    # just judged it with, so the message cannot name a machine other than the
    # one that was refused.
    control_system_type = resolve_control_system_type(
        config.get("control_system") if isinstance(config, dict) else None
    )

    raise RuntimeError(
        f"This deployment's control_system.type is {control_system_type!r} and its "
        f"archiver.type is {pairing.archiver_phrase} — {VA_MOCK_ARCHIVER_WHY}\n"
        f"Fix profile.yml before deploying: set `archiver.type` under `config:` "
        f"(`osprey set config.archiver.type=<type>`) to a connector reading a store "
        f"this stack writes, or serve the simulator in "
        f"process (`control_system.connector.virtual_accelerator.serving: in_process`), "
        f"whose synthesized archive claims nothing it cannot back up. To have "
        f"the stack deploy its own store, rebuild from a profile carrying a "
        f"`va_archiver:` block — the demo preset ships one, and "
        f"`osprey up` then brings up the store and its recorder beside the "
        f"machine this deployment stands up."
    )


def _bluesky_curve_paths(project_dir: Path, lane_key: str = _BLUESKY_LANE_ONE) -> dict[str, Path]:
    """The document-plane certificate paths for one lane, by role.

    Args:
        project_dir: Project directory (the parent of the project ``.env``).
        lane_key: The lane these certificates belong to. Defaults to lane 1,
            whose directory is the one every single-lane project already has.

    Returns:
        Mapping of role name to path. ``bridge``/``queueserver``/
        ``bridge_clients`` are directories (the compose mount sources); the
        four remaining entries are the certificate files each side reads.
    """
    base = project_dir / _bluesky_curve_dir(lane_key)
    bridge = base / "bridge"
    queueserver = base / "queueserver"
    clients = bridge / "clients"
    return {
        "bridge": bridge,
        "bridge_clients": clients,
        "queueserver": queueserver,
        # Server half — held only by the bridge, which binds the proxy.
        "proxy_secret": bridge / "proxy.key_secret",
        # Client half — held only by the queueserver, which publishes.
        "publisher_secret": queueserver / "publisher.key_secret",
        # Public halves, crossed over: each side pins the other's identity.
        "proxy_public": queueserver / "proxy.key",
        "publisher_public": clients / "publisher.key",
    }


def _ensure_bluesky_document_plane_certs(config: dict, env_path: Path | None = None) -> None:
    """Generate the document plane's CURVE certificates into the project tree.

    The bridge binds the document-plane forwarder that the queueserver's
    Publisher pushes run documents at. Both containers are dual-homed onto
    ``osprey-network`` (they need the Virtual Accelerator and Tiled), so
    network placement alone cannot keep a rogue container from injecting
    forged run documents — key authentication is what does, and that needs
    certificate material on disk before ``compose up`` mounts it.

    Generation is **unconditional** for any deploy carrying the ``bluesky``
    service, and deliberately NOT gated on the connector being EPICS-like the
    way substrate derivation is. A mock deploy never opens the RE worker
    environment, so empty certificate directories would cost such a deploy nothing
    — but they are not free: the moment an operator flips the connector to
    ``virtual_accelerator`` and restarts without a full redeploy, the bridge
    finds no secret certificate and refuses to bind the plane at all (see
    ``DocumentPlaneConfig.from_env``), which reads as "live rows silently
    stopped working" rather than as a missing deploy step. Missing certificates
    degrade to no document publishing with a loud log, never to an
    unauthenticated socket, so generating them everywhere buys capability with
    no safety cost.

    Idempotent and existing-material-wins: a complete set is left exactly as
    it is, so redeploying never rotates keys out from under a running stack.
    An *incomplete* set is regenerated whole — a certificate's secret half
    cannot be recovered from its public one, so a half-present set is
    unusable and repairing it in place is not possible.

    Never raises into a deploy: any failure logs a warning and leaves the
    stack to come up without a document plane (no live rows), which is the
    same degradation the bridge already handles.

    Per LANE, and independently: a two-lane deployment gets two complete,
    unrelated sets, because one shared pair would authenticate either lane's
    publisher to either lane's proxy and let a plan running on one machine
    inject documents into the other machine's run history. Each lane's set is
    provisioned, repaired and reported on its own, so an incomplete set on one
    lane never rotates the other lane's keys.

    Args:
        config: Raw deploy config (``deployed_services`` membership).
        env_path: Project ``.env`` path, used only to locate the project
            directory; defaults to ``Path(".env")`` like every other
            provisioning step here.
    """
    lane_keys = _bluesky_lane_keys(config)
    if not lane_keys:
        return

    if env_path is None:
        env_path = Path(".env")
    project_dir = env_path.resolve().parent
    for lane_key in lane_keys:
        _ensure_bluesky_lane_document_plane_certs(lane_key, project_dir)


def _ensure_bluesky_lane_document_plane_certs(lane_key: str, project_dir: Path) -> None:
    """Provision one lane's document-plane certificate set.

    The whole of :func:`_ensure_bluesky_document_plane_certs`'s contract —
    unconditional, idempotent, existing-material-wins, never raising into a
    deploy — applies here per lane; see that function for why.

    Args:
        lane_key: The lane's ``services.<lane>`` key.
        project_dir: Project directory (the parent of the project ``.env``).
    """
    paths = _bluesky_curve_paths(project_dir, lane_key)
    curve_dir = _bluesky_curve_dir(lane_key)

    certs = ("proxy_secret", "publisher_secret", "proxy_public", "publisher_public")
    present = [name for name in certs if paths[name].is_file()]
    if len(present) == len(certs):
        logger.debug(
            "Bluesky document-plane CURVE certificates are already present in %s. Keeping them.",
            paths["bridge"].parent,
        )
        return
    if present:
        logger.warning(
            "Bluesky document-plane CURVE certificates in %s are incomplete (%d of %d "
            "present). Regenerating the whole set, since a certificate's secret half "
            "cannot be rebuilt from its public one. Every container currently running "
            "against the old set must be recreated to pick these up: pyzmq's CURVE "
            "authenticator reads the accepted-client directory once, when the socket is "
            "configured, so dropping a key in beside a running bridge changes nothing "
            "and the publisher stays refused.",
            paths["bridge"].parent,
            len(present),
            len(certs),
        )

    try:
        _generate_bluesky_curve_certs(paths)
    except Exception:
        logger.warning(
            "Could not generate the bluesky document-plane CURVE certificates under %s. "
            "The stack will still come up, but the bridge will refuse to bind its "
            "document proxy, so plan runs will report no live rows.",
            paths["bridge"].parent,
            exc_info=True,
        )
        return

    _report_fact(
        f"bluesky CURVE certificates → {curve_dir}/",
        wrote=(
            f"{curve_dir}/",
            "document-plane certificates (gitignored); containers read them at "
            "startup, so replacements need the bridge and queueserver recreated",
        ),
    )
    # The transcript keeps the resolved location: a log read away from the
    # project needs the absolute path the relative line cannot carry.
    logger.key_info(
        f"Bluesky document-plane CURVE certificates live under {paths['bridge'].parent}"
    )


def _generate_bluesky_curve_certs(paths: dict[str, Path]) -> None:
    """Mint both document-plane keypairs and place them per ``paths``.

    Certificates are minted into a scratch directory and then moved into
    place, so a failure part-way through cannot leave one side holding a key
    that no longer pairs with the other's.

    Args:
        paths: Role-to-path mapping from :func:`_bluesky_curve_paths`.
    """
    # Lazy import: pyzmq arrives with the core bluesky dependency, but keep it
    # off the import path of every non-bluesky deploy.
    from zmq.auth import create_certificates

    for key in ("bridge", "bridge_clients", "queueserver"):
        paths[key].mkdir(parents=True, exist_ok=True)
        os.chmod(paths[key], 0o700)

    with tempfile.TemporaryDirectory(dir=paths["bridge"].parent) as scratch:
        scratch_dir = Path(scratch)
        proxy_public, proxy_secret = create_certificates(scratch_dir, "proxy")
        publisher_public, publisher_secret = create_certificates(scratch_dir, "publisher")
        for source, target in (
            (proxy_secret, paths["proxy_secret"]),
            (publisher_secret, paths["publisher_secret"]),
            (proxy_public, paths["proxy_public"]),
            (publisher_public, paths["publisher_public"]),
        ):
            os.replace(source, target)

    # `create_certificates` writes world-readable files. The public halves are
    # not secrets and stay that way; the secret halves get .env's 0600.
    os.chmod(paths["proxy_secret"], 0o600)
    os.chmod(paths["publisher_secret"], 0o600)


def _ensure_bluesky_control_plane_keys(config: dict, env_path: Path | None = None) -> None:
    """Mint the RE Manager's control-socket CURVE keypair into the project ``.env``.

    The manager's 0MQ control socket is the one route to plan execution that
    does not pass the bridge's launch-token gate, and that gate is only
    meaningful if it is the sole way in. The socket publishes no port, but the
    queueserver container has to sit on ``osprey-network`` as well as the
    internal one, so key authentication — not network placement — is what
    keeps another container on that network from driving the manager directly.

    The two halves must pair, which is why this cannot ride on
    ``_ensure_service_tokens``: ``_VAR_GENERATORS``' recipes take no arguments
    and mint each variable independently, so there is no way to express "this
    value is derived from that one" — and two independently random keys are
    exactly a broken CURVE handshake. A pair-aware hook in that map would have
    to reach across variables mid-loop; a separate step is the smaller change,
    and it leaves that function's minting, exposure and validation semantics
    untouched.

    **Both halves are secrets.** The public key is not the usual
    "public keys are safe to publish" case: upstream ``bluesky-queueserver``
    clients authenticate with a fixed, publicly-known client keypair, so
    holding the manager's public key is by itself enough to reach its control
    socket. Both values therefore go into the 0600 ``.env`` and neither is
    ever logged — only the variable names are.

    Existing values win, in the same "process env, then ``.env``" precedence
    ``_ensure_service_tokens`` uses, with one repair: when only the private
    key is set, the public half is *derived* from it rather than minted, so an
    operator who supplied their own manager key gets a matching pair instead
    of a silent handshake failure. The reverse (a public key with no private
    half) cannot be repaired — a secret key is not recoverable from a public
    one — so it warns rather than fabricating a key that would not pair.

    **Plaintext is not a supported mode.** An explicitly empty private key is
    treated as unset, not as "encryption off": the compose template expands
    this variable with a ``:?`` guard, which fails on empty exactly as it does
    on unset, so an empty value cannot produce a running stack — only a
    confusing abort deep inside ``compose``. Refusing here turns that into an
    actionable message. The operator override story is to supply a valid pair
    of their own, never to switch encryption off.

    Raises into a deploy only for that one case — a deliberate empty value,
    which is unsatisfiable. Everything else (a malformed key, an unavailable
    ``zmq``) logs a warning and returns, leaving the ``:?`` guard to stop the
    deploy rather than this function.

    Per LANE: a second lane runs a second RE Manager on a second control
    socket, and one keypair across both would let either lane's bridge drive
    the other lane's queue — the same reason each lane gets its own document
    plane and its own launch token. Each lane's pair is minted, repaired and
    validated on its own; a refusal on one lane stops the deploy before the
    next lane is touched, which is the honest order when the refusal means an
    operator set something unsatisfiable.

    Args:
        config: Raw deploy config (``deployed_services`` membership).
        env_path: Project ``.env`` path; defaults to ``Path(".env")``.
    """
    lane_keys = _bluesky_lane_keys(config)
    if not lane_keys:
        return

    if env_path is None:
        env_path = Path(".env")
    for lane_key in lane_keys:
        _ensure_bluesky_lane_control_plane_keys(lane_key, env_path)


def _ensure_bluesky_lane_control_plane_keys(lane_key: str, env_path: Path) -> None:
    """Mint ONE lane's RE Manager control-socket CURVE keypair into ``.env``.

    Every rule in :func:`_ensure_bluesky_control_plane_keys` — both halves are
    secrets, existing values win, plaintext is not a supported mode, an
    explicitly empty value is refused rather than minted over — applies here,
    to this lane's own pair of variables. See that function for why.

    Args:
        lane_key: The lane's ``services.<lane>`` key.
        env_path: Project ``.env`` path.
    """
    private_var, public_var = _qserver_zmq_key_vars(lane_key)
    existing = parse_dotenv_file(env_path) if env_path.is_file() else {}

    def _is_set(name: str) -> bool:
        """Present with a non-empty value.

        Unlike ``_ensure_service_tokens``, an empty value is NOT honoured as a
        deliberate "leave it alone" here: a plaintext control socket is not a
        supported mode for this stack, and the compose template's ``:?`` guard
        rejects empty exactly as it rejects unset.
        """
        return bool(_effective_value(name, existing).strip())

    # An explicitly empty value for EITHER half is unsatisfiable, so refuse it
    # here where the message can be actionable. Empty is not "encryption off":
    # for the private key the compose template's `:?` guard rejects it exactly
    # as it rejects unset, and an empty public half leaves the bridge unable to
    # authenticate to a manager that does have a key. Minting over either one
    # would contradict a value the operator deliberately set.
    for var in (private_var, public_var):
        if (var in os.environ or var in existing) and not _effective_value(var, existing).strip():
            raise RuntimeError(
                f"{var} is set but empty. An empty value would run the bluesky RE manager's "
                "control socket in plaintext, which is not a supported mode: the manager is "
                "the one route to plan execution that does not pass the bridge's launch-token "
                "gate, and its container shares a network with every other service. Either "
                f"unset {var} and let `osprey up` mint a keypair, or set "
                f"{private_var} to the private half of a CURVE keypair of "
                "your own."
            )

    # A value containing `$` is unusable no matter how well-formed it is: the
    # project .env goes through docker compose's interpolation, which would
    # rewrite it on the way to the container (see
    # `_assert_env_interpolation_safe`). Checked BEFORE the pairing check
    # below, so an operator whose key has this problem hears about the real
    # cause rather than a mismatched-pair message about a value neither side
    # ever sees. Existing values are never overwritten, so refusing is the only
    # honest option here — minting over an operator's deliberate key is not.
    for var in (private_var, public_var):
        _assert_env_interpolation_safe(var, _effective_value(var, existing))

    has_private = _is_set(private_var)
    has_public = _is_set(public_var)
    if has_private and has_public:
        # Both present is the "operator supplied their own" path, and it is the
        # one shape the compose `:?` guards cannot check: two well-formed keys
        # that simply do not belong together satisfy every guard and then fail
        # at runtime as a control-socket timeout with nothing pointing at the
        # keys. Verify the pairing here, where the message can name the cause.
        _verify_qserver_keypair_pairs(
            _effective_value(private_var, existing),
            _effective_value(public_var, existing),
            private_var,
            public_var,
        )
        return
    if has_public and not has_private:
        logger.warning(
            "%s is set but %s is not. A CURVE public key cannot be turned back into its "
            "private half, and minting a fresh private key would silently orphan the "
            "public one you set, so nothing is generated here. The deploy will stop at "
            "the compose template's fail-closed guard on the private key rather than "
            "start the manager in plaintext. Set %s to the private half of that keypair, "
            "or unset %s to let `osprey up` mint a fresh pair.",
            public_var,
            private_var,
            private_var,
            public_var,
        )
        return

    try:
        generated = _derive_qserver_keypair(
            _effective_value(private_var, existing), private_var, public_var
        )
    except EnvInterpolationUnsafeError:
        # NOT swallowed like the failures below: the compose `:?` guard cannot
        # catch a value that is present-but-rewritten, so degrading this to a
        # warning would hand the operator a control-socket timeout with nothing
        # pointing at the key. See EnvInterpolationUnsafeError.
        raise
    except Exception:
        logger.warning(
            "Could not provision the bluesky RE manager's control-socket CURVE keypair "
            "(%s / %s). No key is written, so the compose template's fail-closed guard "
            "on the private key will stop the deploy rather than start the manager in "
            "plaintext.",
            private_var,
            public_var,
            exc_info=True,
        )
        return

    if has_private and private_var in os.environ:
        # The private half lives only in this shell, so writing its derived
        # public half to .env would leave a half-state on disk: the next deploy
        # from a clean shell would find a public key with no private one, hit
        # the orphan branch above, and abort at the compose guard. Export it for
        # this deploy instead and re-derive it every time — the pair then always
        # comes from the same source, and nothing on disk can go stale.
        os.environ.update(generated)
        _report_fact(
            f"derived {', '.join(generated)} from this shell's "
            f"{private_var} for this deploy only (not written to .env)"
        )
        return

    _append_env_block(
        env_path,
        "Auto-generated bluesky RE manager control-socket keypair (osprey up)",
        generated,
    )
    # Names only, never values -- and that applies to BOTH halves, not just the
    # private one (see the function docstring on why the public key is bearer
    # material here). Matches _ensure_service_tokens' "log which keys, never
    # what they are" convention.
    _report_fact(
        "bluesky control-socket keypair minted → .env",
        wrote=(
            ".env",
            f"{', '.join(generated)} (gitignored); treat both halves as secrets, since "
            "the public half alone reaches the manager's control socket",
        ),
    )


def _verify_qserver_keypair_pairs(
    private_key: str,
    public_key: str,
    private_var: str = _QSERVER_ZMQ_PRIVATE_KEY_VAR,
    public_var: str = _QSERVER_ZMQ_PUBLIC_KEY_VAR,
) -> None:
    """Refuse a configured keypair whose two halves do not belong together.

    Both halves being present is the operator-supplied path, and a mismatched
    pair is the one failure the compose ``:?`` guards cannot catch: two
    well-formed z85 keys satisfy every guard, so the deploy comes up and the
    bridge's every control-socket call then times out with nothing in any log
    pointing at the keys. Checking the pairing at deploy time turns that into
    a named cause.

    Args:
        private_key: The effective private-key value.
        public_key: The effective public-key value.
        private_var: Name of the variable ``private_key`` came from. Defaults
            to lane 1's, which is the only name a single-lane deploy has; a
            second lane passes its own so the message names the value the
            operator actually set.
        public_var: Name of the variable ``public_key`` came from.

    Raises:
        RuntimeError: The public key is not the one derived from the private
            key. Names both variables and never echoes either value.
    """
    import zmq

    try:
        derived = zmq.curve_public(private_key.encode()).decode()
    except Exception:
        # Malformed private key: same policy as everywhere else here — warn and
        # leave the compose guard to stop the deploy. Nothing can be verified
        # against a key that will not parse, and raising would pre-empt the
        # clearer failure the operator is about to get from their own value.
        logger.warning(
            "Could not check that %s pairs with %s: the private key does not parse as a "
            "CURVE key. The deploy continues, but the manager will reject every "
            "control-socket call until that value is a valid z85 private key.",
            private_var,
            public_var,
            exc_info=True,
        )
        return

    if derived != public_key.strip():
        raise RuntimeError(
            f"{public_var} is not the public half of "
            f"{private_var}. Both values are well-formed, so every "
            "compose guard would pass and the stack would start — but the bridge could "
            "never complete a CURVE handshake with the RE manager, and every queue call "
            "would fail as an unexplained control-socket timeout. Set "
            f"{public_var} to the public half of that keypair, or unset "
            "both and let `osprey up` mint a matched pair."
        )


# How many keypairs to draw before giving up on finding one free of `$`.
# `$` is one of Z85's 85 characters, so a single 40-character key carries one
# with probability 1 - (84/85)**40 ≈ 38%; a draw is a PAIR (private + public,
# 80 characters together) and is rejected if EITHER half does, i.e. ≈61% of the
# time. The chance of 40 consecutive rejections is therefore ≈3e-9 — the bound
# exists so a broken generator cannot spin forever, not because exhaustion is
# expected.
_QSERVER_KEYPAIR_MINT_ATTEMPTS = 40


class EnvInterpolationUnsafeError(RuntimeError):
    """A ``.env`` value docker compose would rewrite on its way to the container.

    Its own type, not a bare ``RuntimeError``, for one reason: the keypair
    provisioning path deliberately swallows exceptions into a warning and lets
    the compose ``:?`` guard stop the deploy. That is right for "zmq is missing"
    or "this key is malformed", where the guard's message is as good as any.
    It is wrong here — the guard cannot fire on a value that IS set, and the
    operator would be left with an opaque control-socket timeout — so this one
    is re-raised.
    """


def _assert_env_interpolation_safe(var: str, value: str) -> None:
    """Refuse a ``.env`` value docker compose would silently rewrite.

    Docker Compose INTERPOLATES the env-file it is given: a ``$`` followed by an
    identifier is expanded as a variable reference, and an unset variable
    expands to the empty string. So a secret containing ``$`` reaches the
    container SHORTER AND DIFFERENT than what was written, with nothing but a
    ``level=warning ... variable is not set`` line to say so. podman-compose
    mangles a different set (the braced ``${...}`` form only, resolved against
    the same file's earlier entries), which is a second reason to refuse ``$``
    rather than to model any one implementation.

    That is not hypothetical here. The RE manager's control-socket keys are
    Z85, whose alphabet includes ``$``: a real deploy wrote a valid 40-character
    public key and the bridge received 38 characters, failing with "the key must
    be a 40 byte z85 encoded string" — intermittently, because it depends on
    what the mint happened to draw.

    Every OTHER secret this module mints already avoids the problem by
    construction (``token_urlsafe``/``token_hex`` alphabets), so this guard exists for values whose alphabet is not ours to choose: an
    operator-supplied key, or a public half derived from one. Freshly minted
    pairs are re-drawn instead of refused — see `_derive_qserver_keypair`.

    Rejects ANY ``$``, not only the sequences compose currently expands: which
    forms are treated as references is compose's business and may widen, and a
    key is opaque random material, so there is no cost to being strict.

    Raises:
        RuntimeError: ``value`` contains ``$``.
    """
    if "$" not in value:
        return
    raise EnvInterpolationUnsafeError(
        f"{var} contains a '$', which docker compose would expand as a variable "
        "reference when it reads the project .env — the container would receive a "
        "truncated, invalid key and the bluesky RE manager's control socket would "
        "fail to authenticate, with only a 'variable is not set' warning to explain "
        "it. This value cannot be used as-is. Supply a CURVE keypair whose halves "
        f"contain no '$' (unset {var} to let `osprey up` mint one), or set "
        f"{_QSERVER_ZMQ_PRIVATE_KEY_VAR} to a private key whose derived public half "
        "is also '$'-free."
    )


def _derive_qserver_keypair(
    private_key: str,
    private_var: str = _QSERVER_ZMQ_PRIVATE_KEY_VAR,
    public_var: str = _QSERVER_ZMQ_PUBLIC_KEY_VAR,
) -> dict[str, str]:
    """The control-plane variables to append, given any private key already set.

    Freshly minted pairs are drawn until BOTH halves are free of ``$`` (see
    `_assert_env_interpolation_safe` for why that character is disqualifying).
    Rejection sampling rather than escaping: writing ``$$`` into ``.env`` would
    be correct only for compose, and every other reader of that file — osprey's
    own ``parse_dotenv_file``, the "existing value wins" check on the next
    deploy, an operator — would see a literal ``$$`` and a different key. It
    costs well under one bit against a 256-bit secret.

    A public half DERIVED from an operator's private key cannot be re-drawn, so
    that path is checked and refused instead.

    Args:
        private_key: The effective private-key value, or an empty string when
            none is set. An empty value never reaches here — the caller refuses
            it outright, since plaintext is not a supported mode.
        private_var: Name the minted private half is returned under. Defaults
            to lane 1's; a second lane mints under its own name, because two
            lanes sharing one keypair would let either lane's bridge drive the
            other lane's queue.
        public_var: Name the public half is returned under.

    Returns:
        The public half alone when a private key is already set (derived from
        it, so the operator's own manager key is kept); a freshly minted pair
        otherwise.

    Raises:
        RuntimeError: A derived public half contains ``$``, or no ``$``-free
            pair could be drawn within `_QSERVER_KEYPAIR_MINT_ATTEMPTS`.
    """
    import zmq

    if private_key.strip():
        public = zmq.curve_public(private_key.encode()).decode()
        # Not re-drawable: this half is determined by the operator's own key.
        _assert_env_interpolation_safe(public_var, public)
        return {public_var: public}

    for _ in range(_QSERVER_KEYPAIR_MINT_ATTEMPTS):
        public_bytes, secret_bytes = zmq.curve_keypair()
        public, secret = public_bytes.decode(), secret_bytes.decode()
        if "$" not in public and "$" not in secret:
            return {
                private_var: secret,
                public_var: public,
            }
    raise EnvInterpolationUnsafeError(
        f"could not mint a bluesky RE manager keypair free of '$' in "
        f"{_QSERVER_KEYPAIR_MINT_ATTEMPTS} attempts — every draw contained a character "
        "docker compose would expand out of the project .env. This should be "
        "vanishingly unlikely; suspect the key generator rather than bad luck."
    )


def _resolve_claude_cli_version(config: dict) -> str:
    """The ``CLAUDE_CLI_VERSION`` build arg for the project image.

    Uses the project's ``claude_code.cli_version`` pin when set, else the
    framework default scaffolding bakes into the rendered ``Dockerfile`` — the
    single source of that fallback (``osprey.cli.templates.scaffolding``), so the
    build-time CLI pin never drifts from the value the Dockerfile documents.
    """
    from osprey.agent_runner.launcher import pinned_cli_version

    version = pinned_cli_version(config.get("claude_code") or {})
    if version:
        return version
    # Lazy import: keep the CLI-templates package off the deploy import path
    # unless the fallback is actually needed.
    from osprey.cli.templates.scaffolding import _DEFAULT_CLAUDE_CLI_VERSION

    return _DEFAULT_CLAUDE_CLI_VERSION


def _resolve_pip_spec(dev_mode: bool = False) -> str:
    """The ``OSPREY_PIP_SPEC`` build arg for the project image.

    An operator ``OSPREY_PIP_SPEC`` export wins (e.g. a ``git+https`` URL that
    pins an unreleased build). Otherwise pin the released framework version
    (``osprey-framework==<version>``), matching the dispatch image's production
    install, so a project image built without ``--dev`` ships a deterministic
    release rather than tracking whatever ``osprey-framework`` resolves to at
    build time.

    Under ``dev_mode`` a locally-built wheel has been staged into the build
    context and the Dockerfile installs that instead, ignoring this spec — so the
    release check is skipped. It has to be: a development checkout is exactly
    where ``--dev`` is used, and refusing there would block the workflow this
    error recommends. The caller passes the *effective* dev mode, so a ``--dev``
    run whose wheel staging failed still gets the check and refuses rather than
    quietly installing released code.

    :param dev_mode: Whether a local wheel was staged for this build.
    :raises UnreleasedVersionPinError: if a PyPI install would be pinned to a
        version that was never published.
    """
    spec = os.environ.get("OSPREY_PIP_SPEC")
    if spec:
        return spec

    from osprey.deployment.errors import UnreleasedVersionPinError
    from osprey.version import get_release_version, is_release, unreleased_pin_reason

    if dev_mode:
        # The staged wheel is what gets installed; this value is inert.
        return f"osprey-framework=={get_release_version()}"

    if not is_release():
        raise UnreleasedVersionPinError(
            unreleased_pin_reason(),
            "Use `osprey up --dev` to build and stage a wheel from this "
            "checkout, or set OSPREY_PIP_SPEC to pin explicitly.",
        )
    return f"osprey-framework=={get_release_version()}"


#: The name a staged site CA is copied to inside each build context it reaches,
#: value ``OSPREY_SITE_CA`` therefore carries. ``COPY`` cannot reach outside the
#: context, so the operator's host path is staged under a fixed name here rather
#: than passed through — every recipe's ``*.cr[t]`` glob then matches it.
SITE_CA_CONTEXT_FILENAME = "osprey-site-ca.crt"


def site_image_build_args(config: dict, context_dir: Path | str) -> list[str]:
    """The site's build flags for one image build, context staged.

    One producer for the three images ``osprey up`` builds from OSPREY's own
    recipes — the project image, each render image and the web-terminal auth
    sidecar — so a deployment behind a
    TLS-intercepting proxy, on an internal package index, or on an air-gapped
    host configures those facts once in ``config.yml`` and every managed build
    honours them. Before this, the Dockerfiles declared the ARGs and no builder
    passed them: the settings existed only for a hand-run ``docker build``.

    Two resolvers feed it:

    * :func:`~osprey.deployment.compose_generator.resolve_site_build_args` for
      the build args: the ``images.*`` block (the site CA, pip's proxy bypass
      list, the two index URLs and the base-image registry) and the top-level
      ``offline`` key, read exactly as :func:`osprey.interfaces.vendor.is_offline`
      reads it, so build-time vendoring and the runtime check that decides
      whether to SERVE the vendored assets cannot disagree. A deployment that
      sets ``offline: true`` and gets an image that never ran
      ``osprey vendor fetch`` serves broken asset paths with nothing to point at;
    * :func:`~osprey.deployment.compose_generator.resolve_image_platform` for
      ``images.platform``, passed as ``--platform``, the platform the wheel fit
      check judged and the rendered ``FROM`` names.

    An axis the deployment did not set contributes nothing, so an unconfigured
    deployment's build command is exactly what it was before this existed.

    :param config: The deployment's raw config.
    :param context_dir: The build context this argv will be run against — the
        directory a site CA is staged into.
    :return: The flags, ready to extend a build command with.
    :raises FileNotFoundError: If ``images.site_ca`` names a file that is not
        there. A CA the build cannot find is a build that silently fails TLS
        verification against the site proxy much later.
    :raises ValueError: If ``images.platform`` names no accepted platform.
    """
    args: list[str] = []
    for arg_name, value in resolve_site_build_args(config).items():
        if arg_name == "OSPREY_SITE_CA":
            value = _stage_site_ca(value, context_dir)
        args.extend(["--build-arg", f"{arg_name}={value}"])
    stated = resolve_image_platform(config)
    if stated:
        args.extend(["--platform", stated])
    return args


def _stage_site_ca(source: str, context_dir: Path | str) -> str:
    """Copy the site CA into *context_dir* and return the name COPY will see.

    The file is refreshed on every build rather than copied once: the operator
    edits their own bundle, not this copy, and a stale copy in a context that
    is otherwise regenerable would outlive the certificate it was made from.

    :param source: The host path ``images.site_ca`` names.
    :param context_dir: The build context to stage into.
    :return: :data:`SITE_CA_CONTEXT_FILENAME`.
    :raises FileNotFoundError: If *source* does not name a readable file.
    """
    src = Path(source).expanduser()
    if not src.is_file():
        raise FileNotFoundError(
            f"images.site_ca names {source}, which is not a readable file. "
            "It must be a PEM bundle on this host: the build stages a copy of "
            "it into the build context, which is the only place a Dockerfile "
            "COPY can reach."
        )
    dest = Path(context_dir) / SITE_CA_CONTEXT_FILENAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    return SITE_CA_CONTEXT_FILENAME


def clear_staged_site_ca(cmd: Sequence[str], context_dir: Path | str) -> None:
    """Remove the site CA :func:`site_image_build_args` staged into *context_dir*.

    A build context is the operator's own directory — for the project image it
    IS the deployment repo — so the copy of their CA bundle is cleared once the
    build that needed it has read it, the way the staged dev wheel and its
    requirements manifest are. Nothing needs it to persist: every build stages
    it again from ``images.site_ca``, which is what keeps a rotated certificate
    from being shadowed by a stale copy.

    Keyed on the argv that was actually built rather than on the config: a
    deployment that stages no CA must never have a file of its own that happens
    to carry this name removed from under it.

    :param cmd: The build command :func:`site_image_build_args` contributed to.
    :param context_dir: The build context that argv was staged into.
    """
    if f"OSPREY_SITE_CA={SITE_CA_CONTEXT_FILENAME}" not in cmd:
        return
    staged = Path(context_dir) / SITE_CA_CONTEXT_FILENAME
    try:
        staged.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove the staged site CA %s", staged)


def rendered_compose_services(path: Path) -> Mapping[Any, Any] | None:
    """The ``services`` mapping of one rendered compose document.

    Args:
        path: The rendered compose document.

    Returns:
        The mapping, or ``None`` when the file cannot be read, does not parse as
        YAML, or holds no ``services`` mapping.
    """
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(document, Mapping):
        return None
    services = document.get("services")
    return services if isinstance(services, Mapping) else None


def _service_site_ca_contexts(
    compose_files: Sequence[str | Path], repo_root: Path | str
) -> list[Path]:
    """The service build contexts a render recorded as reading the staged site CA.

    One walk for both halves of the rule that a context holds the operator's CA
    only while a build reads it — :func:`stage_service_site_ca` and
    :func:`clear_staged_service_site_ca` — so the two cannot disagree on which
    contexts they touch. A managed service image is built by compose, so there
    is no argv to key on: the rendered ``build.args`` is the record instead, and
    a context whose fragment does not name :data:`SITE_CA_CONTEXT_FILENAME` is
    never returned.

    :param compose_files: The rendered compose documents handed to compose,
        each repo-relative or absolute.
    :param repo_root: The pinned compose project directory every rendered
        ``context:`` resolves against, as the templates state above each
        ``build:`` block.
    :return: Each such context, resolved against *repo_root*.
    """
    root = Path(repo_root)
    contexts: list[Path] = []
    for compose_file in compose_files:
        path = Path(compose_file)
        services = rendered_compose_services(path if path.is_absolute() else root / path)
        if services is None:
            # Neither half is what fails a deploy: an unreadable or malformed
            # document is skipped, and compose reports it on its own terms.
            continue
        for service in services.values():
            # Guarded at every level: a hand-edited document must not raise
            # here either.
            if not isinstance(service, Mapping):
                continue
            build = service.get("build")
            if not isinstance(build, Mapping):
                continue
            args = build.get("args")
            if not isinstance(args, Mapping):
                continue
            if args.get("OSPREY_SITE_CA") != SITE_CA_CONTEXT_FILENAME:
                continue
            context = build.get("context")
            if not isinstance(context, str):
                continue
            contexts.append(root / context)
    return contexts


def stage_service_site_ca(
    config: dict, compose_files: Sequence[str | Path], repo_root: Path | str
) -> None:
    """Copy the site CA into each service build context compose may build.

    The staging half of the invariant :func:`clear_staged_service_site_ca`
    keeps: a build context holds the operator's CA bundle only while a build is
    reading it. Every start stages it here, before compose can build, rather
    than relying on the copy a render left behind — the clear after each deploy
    removes that one, and a start from the as-built files renders nothing.

    Keyed on the same record as the clear (see :func:`_service_site_ca_contexts`),
    and a no-op when ``images.site_ca`` is unset.

    :param config: The deployment's raw config.
    :param compose_files: The rendered compose documents handed to compose,
        each repo-relative or absolute.
    :param repo_root: The pinned compose project directory every rendered
        ``context:`` resolves against.
    """
    source = resolve_site_image_axes(config).get("OSPREY_SITE_CA")
    if not source:
        return
    for context in _service_site_ca_contexts(compose_files, repo_root):
        try:
            _stage_site_ca(source, context)
        except FileNotFoundError:
            # The render's rule: compose may not build this context at all (its
            # image is cached), and when it does, the build fails at the layer
            # that installs the CA, which names the problem where it happens.
            logger.warning(
                "images.site_ca names %s, which is not a readable file here, so no CA "
                "was staged into %s. Building this context on a host without the "
                "bundle fails at the layer that installs it.",
                source,
                context,
            )


def clear_staged_service_site_ca(
    compose_files: Sequence[str | Path], repo_root: Path | str
) -> None:
    """Remove the site CA staged into each service build context.

    The invariant :func:`clear_staged_site_ca` keeps for the builds OSPREY
    drives from an argv of its own, kept for the ones compose drives: a build
    context holds the operator's CA bundle only while a build is reading it.
    :func:`stage_service_site_ca` is the other half, and both touch exactly the
    contexts :func:`_service_site_ca_contexts` names.

    A managed service image is built by compose, so there is no argv to key on.
    The rendered ``build.args`` is the record of what was staged instead, and a
    context whose fragment does not name the staged file keeps whatever file of
    its own carries that name.

    :param compose_files: The rendered compose documents handed to compose,
        each repo-relative or absolute.
    :param repo_root: The pinned compose project directory every rendered
        ``context:`` resolves against, as the templates state above each
        ``build:`` block.
    """
    for context in _service_site_ca_contexts(compose_files, repo_root):
        staged = context / SITE_CA_CONTEXT_FILENAME
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove the staged site CA %s", staged)


#: A rendered ``image:`` whose value compose substitutes: ``${NAME:-default}``.
_IMAGE_OVERRIDE_LINE = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*):-(?P<default>[^}]*)\}")


class ComposeBuildSelection(NamedTuple):
    """Which buildable compose services a start builds, and which it holds out.

    Attributes:
        build: Every service carrying a ``build:`` mapping that is not held, in
            ``-f`` then document order.
        held: Service -> (variable, image) for each buildable service whose
            image an environment override names instead.
    """

    build: tuple[str, ...]
    held: dict[str, tuple[str, str]]

    def held_facts(self) -> list[str]:
        """One line per held service, naming the image it runs instead of a build."""
        return [
            f"{service} runs {image} ({variable}); not built"
            for service, (variable, image) in self.held.items()
        ]

    def build_targets(self) -> list[str] | None:
        """The service names a ``compose build`` names, or ``None`` when nothing is built.

        Empty when no service is held, so the build covers every buildable
        service; the services still built when one is held; ``None`` when every
        buildable service is held.
        """
        if not self.held:
            return []
        return list(self.build) if self.build else None


def _compose_build_selection(
    compose_files: Sequence[str | Path], repo_root: Path | str, env: Mapping[str, str]
) -> ComposeBuildSelection:
    """Split the buildable services of the rendered documents into built and held.

    A start builds a service only when the image that service will run is the
    one its ``build:`` block produces. Compose tags a build with the service's
    ``image:``, so a service whose ``image`` is ``${NAME:-default}`` and whose
    ``NAME`` the start environment sets to anything other than ``default`` is
    held: building it would write OSPREY's recipe under the override's name.

    The override is compared with the RENDERED default, never with image names
    re-resolved from config: the image axes are read from the environment at
    render time, so a start in another shell would re-resolve a different
    default. The rendered default and ``env`` — the environment the start hands
    compose — are the two values compose itself combines.

    An empty value is unset (that is what ``:-`` means to compose), a literal
    image or a ``${NAME:?...}`` line is never held, and a service without
    ``build:`` is in neither field. Unreadable or malformed documents are
    skipped.

    Args:
        compose_files: The rendered compose documents handed to compose, each
            repo-relative or absolute.
        repo_root: The pinned compose project directory relative entries
            resolve against.
        env: The environment the start hands compose.

    Returns:
        The services to build and the services held out, with their override.
    """
    root = Path(repo_root)
    build: list[str] = []
    held: dict[str, tuple[str, str]] = {}
    for compose_file in compose_files:
        path = Path(compose_file)
        services = rendered_compose_services(path if path.is_absolute() else root / path)
        if services is None:
            continue
        for name, service in services.items():
            if not isinstance(service, Mapping) or not isinstance(service.get("build"), Mapping):
                continue
            image = service.get("image")
            match = _IMAGE_OVERRIDE_LINE.fullmatch(image) if isinstance(image, str) else None
            if match is not None:
                override = env.get(match["name"], "")
                if override and override != match["default"]:
                    held[str(name)] = (match["name"], override)
                    continue
            if str(name) not in build:
                build.append(str(name))
    return ComposeBuildSelection(build=tuple(build), held=held)


#: The variable every service on the virtual accelerator's image reads its image from.
_VA_IMAGE_VAR = "OSPREY_VA_IMAGE"

#: A rendered ``image:`` compose refuses to start without: ``${NAME:?message}``.
_IMAGE_REQUIRED_LINE = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*):\?[^}]*\}")


def _check_engine_images(
    config: dict, compose_files: Sequence[str | Path], repo_root: Path | str, env: Mapping[str, str]
) -> None:
    """Refuse a start whose VA-image services run an image without the declared engines.

    A deployment that declares engine packages runs them in the virtual
    accelerator's image alone, and its build records the engines in
    ``build/engine-packages.json``. Every service whose rendered ``image:`` reads
    ``OSPREY_VA_IMAGE`` — the virtual accelerator and stand-in instances, the
    archiver recorder, ``model_solver`` — runs that image or an override of it,
    resolved here as compose resolves it: the start environment first, then the
    ``.env`` chain, an empty value counting as unset.

    The image a buildable service builds under its own rendered default is the
    build's to answer for, and so is every service running that same image;
    every other one — an override, an instance's own image, anything on a
    prebuilt host — is pulled when absent and checked once
    (:func:`~osprey.deployment.engine_image.check_declared_engines`). Without a
    record nothing is checked.

    :param config: Loaded deploy config.
    :param compose_files: The rendered compose documents handed to compose.
    :param repo_root: The compose project directory, holding ``build/`` and ``.env``.
    :param env: The environment the start hands compose.
    :raises EngineImageError: When the record is unreadable, or an image cannot
        be had or does not carry a declared engine.
    """
    from osprey.deployment.engine_image import ENGINE_RECORD_FILE, check_declared_engines

    root = Path(repo_root)
    record_file = root / BUILD_DIRNAME / ENGINE_RECORD_FILE
    if not record_file.exists():
        return
    try:
        record = json.loads(record_file.read_text(encoding="utf-8"))
        declared = {str(name): str(dist) for name, dist in record["engines"].items()}
        source = str(record.get("source") or "the engine declaration")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise EngineImageError(
            f"{BUILD_DIRNAME}/{ENGINE_RECORD_FILE}, which names the engines this "
            "deployment's images must carry, is unreadable",
            "run `osprey build`, then re-run `osprey up`",
        ) from None

    value = env.get(_VA_IMAGE_VAR) or merge_chain(root).get(_VA_IMAGE_VAR) or ""
    prebuilt = _resolve_prebuilt_images(config)
    built: set[str] = set()
    others: list[str] = []
    for compose_file in compose_files:
        path = Path(compose_file)
        services = rendered_compose_services(path if path.is_absolute() else root / path)
        for service in (services or {}).values():
            line = service.get("image") if isinstance(service, Mapping) else None
            if not isinstance(line, str):
                continue
            defaulted = _IMAGE_OVERRIDE_LINE.fullmatch(line)
            if defaulted is not None and defaulted["name"] == _VA_IMAGE_VAR:
                image = value or defaulted["default"]
                if (
                    not prebuilt
                    and isinstance(service.get("build"), Mapping)
                    and image == defaulted["default"]
                ):
                    built.add(image)
                    continue
            elif (required := _IMAGE_REQUIRED_LINE.fullmatch(line)) is not None and required[
                "name"
            ] == _VA_IMAGE_VAR:
                if not value:
                    continue  # compose refuses the start itself, naming the variable
                image = value
            else:
                continue
            if image not in others:
                others.append(image)

    checked = [image for image in others if image not in built]
    if not checked:
        return
    runtime = get_runtime_command(config)[0]
    platform = resolve_image_platform(config)
    for image in checked:
        check_declared_engines(image, declared, platform=platform, runtime=runtime, source=source)


#: Env-var spellings for "on" and "off", matching the other framework switches.
_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _resolve_prebuilt_images(config: dict) -> bool:
    """Whether this host already has the images and must not build them.

    Some deployment hosts cannot build at all — no build tooling, no registry
    reachable, images side-loaded from a tarball instead. There the dev-mode
    compose build is not slow but impossible, and the only thing that can run
    is ``up`` against tags that are already present.

    Resolution order:
      1. ``OSPREY_PREBUILT_IMAGES`` environment variable (truthy: 1/true/yes/on;
         falsy: 0/false/no/off)
      2. Top-level ``prebuilt_images`` key in the deploy config
      3. Default: false — deploys build as they always have

    Env var wins in both directions, so a host whose config pins the switch can
    still be made to build for one shell, and vice versa.

    :param config: Loaded deploy config.
    """
    env = os.environ.get("OSPREY_PREBUILT_IMAGES", "").strip().lower()
    if env in _TRUTHY:
        return True
    if env in _FALSY:
        return False
    return bool(config.get("prebuilt_images", False))


#: The services whose compose image line falls back to the project image
#: (``${OSPREY_WORKER_IMAGE:-<services.<name>.image | default(osprey_images.worker)>}``).
#: None has a ``build:`` block, so :func:`_build_project_image` is the only thing
#: that produces the image they run.
_PROJECT_IMAGE_SERVICES = ("dispatch_worker", "ariel_sync", "archive", "server_fleet")


def _deployed_project_image_services(
    config: dict, compose_files: Sequence[str] | None = None
) -> list[str]:
    """Every service this deployment renders on the project image's compose line.

    The :data:`_PROJECT_IMAGE_SERVICES` it deploys by name, every projected
    ``runtime: osprey`` application container (a projected row with no
    ``image``), plus the two derived
    services, which are never ``deployed_services`` entries: the history page,
    rendered exactly when
    :func:`~osprey.agent_record.config.history_page_deployed` holds, and
    agent-record
    (:data:`~osprey.deployment.compose_generator.AGENT_RECORD_TEMPLATE_DIR`),
    which every project that deploys its own stack runs.

    agent-record is counted from the render when one is given: a start passes
    the compose files it hands to compose, so an attached project, whose render
    holds no agent-record because the stack it attaches to runs the record,
    plans no image for it, and the image list and the compose call read one
    service set. Without compose files the build's own rule is used — the
    record is rendered for every deployment
    (:func:`~osprey.deployment.compose_generator.derived_compose_dirs`).

    :param config: Raw deploy config.
    :param compose_files: The compose files this start hands to compose, or
        ``None`` to ask of the config alone.
    """
    deployed = {str(s) for s in (config.get("deployed_services") or [])}
    services = [service for service in _PROJECT_IMAGE_SERVICES if service in deployed]
    services += [key for key, row in _projected_services(config).items() if not row.get("image")]
    if history_page_deployed(config):
        services.append(HISTORY_SERVICE)
    if compose_files is None or _stack_runs_record(compose_files):
        services.append(AGENT_RECORD_TEMPLATE_DIR)
    return services


def _service_image_target(config: dict, env: dict, service: str) -> str:
    """The image ``service`` will actually run.

    Resolution mirrors the service's compose line
    ``${OSPREY_WORKER_IMAGE:-<services.<service>.image | default>}``:
    an ``OSPREY_WORKER_IMAGE`` env override wins, then a profile-pinned
    ``services.<service>.image``, else the project image that
    :func:`_build_project_image` builds — carrying whatever the registry and
    tag axes resolved to.

    That last layer is READ from
    :func:`~osprey.deployment.compose_generator.resolve_image_defaults` rather
    than restated here. It is the same function the template's innermost
    ``default(...)`` renders from, so a prediction made here and the reference
    compose ends up carrying cannot drift onto different axes.

    A dispatch worker running at a tier (``services.dispatch_worker.tier``)
    runs that tier's render and nothing else:
    :func:`~osprey.deployment.web_terminals.render_images.dispatch_worker_tier_image`
    names it and refuses ``OSPREY_WORKER_IMAGE`` or a contradicting pin.
    """
    if service == "dispatch_worker":
        tier_image = dispatch_worker_tier_image(config, env)
        if tier_image is not None:
            return tier_image
    override = env.get("OSPREY_WORKER_IMAGE")
    if override:
        return str(override)
    service_cfg = (config.get("services") or {}).get(service, {})
    explicit = service_cfg.get("image") if isinstance(service_cfg, dict) else None
    if explicit:
        return str(explicit)
    return str(resolve_image_defaults(config)["worker"])


def _worker_image_target(config: dict, env: dict) -> str:
    """The image the dispatch worker will actually run (:func:`_service_image_target`)."""
    return _service_image_target(config, env, "dispatch_worker")


def _build_referenced_renders(
    config: dict,
    repo_root: Path | str,
    dev_mode: bool,
    env: dict,
    *,
    web_terminals_enabled: bool,
) -> None:
    """Build the dispatch tier's render, with every other referenced render, before the worker.

    A worker running at a tier runs ``<p>-<tier>:local`` in local mode, and
    nothing in ``compose up`` builds that tag: so ``osprey up`` builds the whole
    reference set (the roster's logins, plus the dispatch tier) in one
    step beside the project image, after checking each has a render. The web
    stack's own pass later finds those tags built
    (:func:`~osprey.deployment.web_terminals.render_images.render_build_session`).
    Registry mode builds nothing; compose pulls the tier image like any other.

    No-op when no tier is set, so such a start runs exactly as before.

    :param config: Raw deploy config.
    :param repo_root: The deployment repo.
    :param dev_mode: Whether ``--dev`` was passed.
    :param env: Environment for the builds (read for ``OSPREY_WORKER_IMAGE``,
        which a tier refuses).
    :param web_terminals_enabled: Whether this deployment runs the web
        terminals, whose roster joins the reference set. Without them the
        dispatch tier is built alone.
    :raises ValueError: A contradicting worker image, or a referenced render
        that is missing or does not resolve.
    """
    if dispatch_tier_name(config) is None:
        return
    # Refused before anything is built: the tier decides the worker's image.
    dispatch_worker_tier_image(config, env)
    resolved_users: list[dict] = []
    if web_terminals_enabled:
        web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
        resolved_users = resolve_cards(web_terminals, config.get("registry") or {}, strict=True)
    verify_renders(
        config, resolved_users, repo_root=Path(repo_root), serves_roster=web_terminals_enabled
    )
    build_render_images(config, resolved_users, dev_mode, env, serves_roster=web_terminals_enabled)


def _project_image_build_target(
    config: dict, env: dict, compose_files: Sequence[str] | None = None
) -> str | None:
    """The image tag :func:`_build_project_image` will build, or ``None``.

    The gate in front of that build, split out so a caller can ask whether the
    build will happen at all without running it. Three ways it does not: this
    host says its images are prebuilt (:func:`_resolve_prebuilt_images`), this
    deployment deploys none of the services that run the project image
    (:func:`_deployed_project_image_services`), or every one it deploys names another
    image (:func:`_service_image_target`).

    The prebuilt switch is asked first and outranks the rest, because it is a
    statement about the HOST rather than about the deployment: a machine with no
    build tooling, or one running images side-loaded from a tarball or pulled
    from a registry, cannot build this tag whatever the config says about it.
    Building it anyway is worse than slow — under an ``images.registry`` the tag
    is registry-qualified, so a local build overwrites the very image that was
    pulled, with a locally-assembled one nothing published.

    That question is the difference between a definite refusal and a
    hypothetical one for anything the build itself would raise. The
    unreleased-pin refusal is the case in point: it is a fact about a build that
    is going to happen, and reporting it for a deployment that builds nothing
    would send the operator to fix something that was never going to run.

    :param config: Raw deploy config.
    :param env: Environment the build would run with, read for
        ``OSPREY_WORKER_IMAGE``.
    :param compose_files: The compose files the start hands to compose
        (:func:`_deployed_project_image_services`), or ``None``.
    :return: The project image's tag, or ``None`` when nothing is built.
    """
    if _resolve_prebuilt_images(config):
        return None
    project_image = str(resolve_image_defaults(config)["worker"])
    if any(
        _service_image_target(config, env, service) == project_image
        for service in _deployed_project_image_services(config, compose_files)
    ):
        return project_image
    return None


def _unreleased_pin_problem(
    config: dict, env: dict, dev_mode: bool, compose_files: Sequence[str] | None = None
) -> tuple[str, str] | None:
    """Whether the project-image build would refuse over an unreleased pin.

    :func:`_resolve_pip_spec` asked as a question, behind
    :func:`_project_image_build_target` so it is only asked about a build this
    deployment will actually make.

    Only the DEFINITE case is reported. Under ``--dev`` the spec is inert when a
    wheel is staged and live when the staging fails, and which of those happens
    is not knowable from here — so a ``--dev`` start is left to the build's own
    refusal rather than pre-judged, which would refuse the very workflow the
    error recommends. An ``OSPREY_PIP_SPEC`` export answers the question outright
    and is honoured here exactly as the build honours it.

    Pure: it reads the process environment and this build's version metadata.

    :param config: Raw deploy config.
    :param env: Environment the build would run with.
    :param dev_mode: Whether ``--dev`` was passed.
    :param compose_files: The compose files the start hands to compose, or
        ``None`` (:func:`_project_image_build_target`).
    :return: The refusal as a ``(problem, remedy)`` pair — the one probed
        refusal that already carries its two halves apart, so the collected
        report can keep them apart too — or ``None``.
    """
    if dev_mode or _project_image_build_target(config, env, compose_files) is None:
        return None
    from osprey.deployment.errors import UnreleasedVersionPinError

    try:
        _resolve_pip_spec(dev_mode=False)
    except UnreleasedVersionPinError as exc:
        return (exc.head, exc.remedy)
    return None


def _project_image_build_cmd(
    config: dict, runtime: str, project_root: str, dev_mode: bool = False
) -> list[str]:
    """Construct the ``<runtime> build`` argv that produces the project image.

    Carries the same ``com.osprey.project`` label
    :func:`osprey.deployment.web_terminals.render_images._render_image_build_cmd`
    stamps on its render images, so a later ``nuke`` can verify a tag belongs
    to this deployment before removing it. Under ``dev_mode`` an
    ``OSPREY_DEV=1`` build-arg is added (mirroring the render dev path), so
    the Dockerfile's dev branch can key off it.

    The site's own build args — proxy bypass, package index, TLS-intercepting
    CA, offline vendoring — come from :func:`site_image_build_args`, the one
    producer this build shares with the render and sidecar builds, and
    contribute nothing when the deployment declares none.

    :param config: Raw deploy config (project name, ``claude_code.cli_version``).
    :param runtime: Base container command (``docker`` or ``podman``).
    :param project_root: Build context — the project root that holds the
        rendered ``Dockerfile`` (and, under ``--dev``, the staged wheel).
    :param dev_mode: Whether ``--dev`` was passed (adds ``OSPREY_DEV=1``).
    :return: The full build command as an argv list.
    """
    project_name = resolve_project_name(config)
    # The Dockerfile lives inside the context's render, not at its root: the
    # context is a deployment REPO (see workspace.container_image_context), and a
    # repo keeps its build output one level down.
    from osprey.version import pins_prerelease

    dockerfile = os.path.join(project_root, BUILD_DIRNAME, "Dockerfile")
    pip_spec = _resolve_pip_spec(dev_mode=dev_mode)
    cmd = [
        runtime,
        "build",
        "-t",
        # The tag compose will reference, axes included: building one name and
        # rendering another would leave the worker pointing at nothing.
        resolve_image_defaults(config)["worker"],
        "-f",
        dockerfile,
        "--label",
        f"com.osprey.project={project_name}",
        "--build-arg",
        f"CLAUDE_CLI_VERSION={_resolve_claude_cli_version(config)}",
        "--build-arg",
        f"OSPREY_PIP_SPEC={pip_spec}",
    ]
    if pins_prerelease(pip_spec):
        # The framework's floor on osprey-connectors names no pre-release,
        # which pip then never picks unasked: the recipe's deps layer
        # resolves with --pre under this arg. See pins_prerelease.
        cmd.extend(["--build-arg", "OSPREY_PIP_PRE=1"])
    if dev_mode:
        cmd.extend(["--build-arg", "OSPREY_DEV=1"])
    cmd.extend(site_image_build_args(config, project_root))
    cmd.extend(build_cache_args(runtime, PROJECT_KEY))
    with_plain_build_progress(cmd)
    cmd.append(project_root)
    return cmd


def _build_project_image(
    config: dict,
    dev_mode: bool,
    env: dict,
    build_context: Path | str | None = None,
    compose_files: Sequence[str] | None = None,
) -> str | None:
    """Build the project image the dispatch worker, the ARIEL sync service and the record archive run.

    None of those compose services has a ``build:`` block (a second builder for
    the same tag would race the event-dispatcher — see
    ``dispatch_worker/docker-compose.yml.j2``), so nothing in ``compose up``
    produces the image they run. This builds it once, from the project root
    (context) and the rendered project ``Dockerfile``, before ``compose up``.

    No-op unless one of those services is deployed on this project's own
    axis-derived tag: an ``OSPREY_WORKER_IMAGE`` override or a profile-pinned
    ``services.<name>.image`` on every deployed one means a prebuilt image is
    wanted, so there is nothing to build. The event-dispatcher's own
    ``<project>-dispatch`` build (its compose ``build:`` block) is untouched.

    A host that declares its images prebuilt (``prebuilt_images`` /
    ``OSPREY_PREBUILT_IMAGES``) skips this build outright, for the same reason
    the compose build below it is skipped: the tags are expected to be on the
    host already. That switch is the whole answer for a host with no build
    tooling — and, under an ``images.registry``, for a host that pulled this
    exact tag and must not have it overwritten by a local rebuild carrying the
    same name.

    Under ``dev_mode`` a wheel is built from the local osprey checkout and staged
    into the build context (mirroring the dispatch image's ``--dev`` convention);
    the Dockerfile's wheel-drop branch then installs it so unreleased code is
    baked in. The ``OSPREY_DEV=1`` build-arg is passed only when that staging
    actually succeeded — a failed wheel build keeps the pinned install
    fail-loud instead of silently relaxing it to the latest published release.
    The staged wheel is removed afterward so it cannot poison a later
    non-dev build (whose wheel-drop branch fires on any ``*.whl`` in the
    context), and so is the site CA the build args stage — this context is the
    operator's own directory, not a render zone OSPREY regenerates.

    :param config: Raw deploy config.
    :param dev_mode: Whether ``--dev`` was passed (stage a local wheel).
    :param env: Environment for the build subprocess (also read for
        ``OSPREY_WORKER_IMAGE``).
    :param build_context: The container repo this image is built from —
        ``<repo>/build/.image/<project>``, which ``osprey build`` rendered
        against the ``/app/<project>`` path the container sees rather than this
        host's (:func:`osprey.utils.workspace.container_image_context`). Passed
        explicitly because it is the one thing here that is NOT the compose
        project directory. Building from ``<repo>/build`` instead would produce
        an image whose every recorded path — ``project_root``, and the
        ``OSPREY_CONFIG`` each MCP server is handed — names this machine.
    :param compose_files: The compose files this start hands to compose; the
        services counted are the ones they render
        (:func:`_deployed_project_image_services`). ``None`` asks of the config.
    """
    project_image = _project_image_build_target(config, env, compose_files)
    if project_image is None:
        # Only SOME of the no-op cases are worth a line. A deployment with none
        # of the project-image services was never going to build this image and
        # has nothing to explain; a deployment that has the worker but points it
        # at another image took a decision the operator should see reflected
        # back; and a prebuilt host gets the same line the compose build reports
        # for the same switch — but only where the switch actually took a build
        # away, which is a deployed project-image service running this project's
        # own tag. Saying it for any other deployment would report a skip of
        # something that was never going to happen.
        services = {str(s) for s in (config.get("deployed_services") or [])}
        if _resolve_prebuilt_images(config):
            project_tag = resolve_image_defaults(config)["worker"]
            if any(
                _service_image_target(config, env, service) == project_tag
                for service in _deployed_project_image_services(config, compose_files)
            ):
                _report_group("images")
                _report_step("skipped image build (prebuilt images)")
            return None
        if "dispatch_worker" in services:
            _report_fact(
                f"Dispatch worker uses image {_worker_image_target(config, env)!r} "
                f"(OSPREY_WORKER_IMAGE / pinned services.dispatch_worker.image). "
                f"Skipping the {resolve_image_defaults(config)['worker']} build."
            )
        return None
    return build_deployment_image(config, dev_mode, env, build_context)


def build_deployment_image(
    config: dict, dev_mode: bool, env: dict, build_context: Path | str | None = None
) -> str:
    """Build the deployment's own image and return its tag.

    The project image :func:`_build_project_image` gates, and the image every
    login's image is built FROM
    (:func:`osprey.deployment.web_terminals.render_images.build_render_images`).
    See :func:`_build_project_image` for *build_context* and the dev wheel.
    """
    project_image = str(resolve_image_defaults(config)["worker"])
    runtime = get_runtime_command(config)[0]
    project_root = str(
        Path(build_context) if build_context is not None else resolve_repo_root(config)
    )

    # OSPREY_DEV=1 (the pin-relaxing build arg) is passed only when the wheel
    # was actually staged: on a failed build/staging the Dockerfile must keep
    # its fail-loud pinned install rather than silently falling back to the
    # latest published release under a flag that means "run my local code".
    staged_artifacts: list[Path] = []
    wheel_staged = False
    if dev_mode:
        # No build-context bloat guard here, deliberately. `build/` IS the
        # deployment being shipped in this context, so the usual advice — exclude
        # `build/` via `.dockerignore` — would produce an image with no config,
        # no .mcp.json and no Claude Code artifacts.
        before = _staged_dev_artifact_paths(project_root)
        wheel_staged = bool(_copy_local_framework_for_override(project_root))
        staged_artifacts = sorted(_staged_dev_artifact_paths(project_root) - before)
        if not wheel_staged:
            logger.warning(
                "Dev-wheel staging failed for the project image build; building "
                "without OSPREY_DEV so the Dockerfile keeps its pinned "
                "osprey-framework install."
            )

    cmd: list[str] = []
    try:
        cmd = _project_image_build_cmd(config, runtime, project_root, dev_mode and wheel_staged)
        logger.debug("Building project image %s:", project_image)
        logger.debug("Running command:\n    %s", " ".join(cmd))
        # Watched for the duration of the build and no longer; the step line
        # below is what reports the finished image.
        _report_group("images")
        with (report := single_image_build_reporter(project_image)):
            run_image_build(
                cmd,
                functools.partial(
                    run_captured,
                    env=env,
                    spool_name="build-project-image",
                    repo_root=resolve_repo_root(config),
                    on_line=report,
                ),
            )
        _report_step(f"project image {project_image}")
    finally:
        # Remove BOTH staged artifacts (wheel + requirements manifest) so
        # neither can poison a later non-dev build in this context.
        for artifact in staged_artifacts:
            try:
                artifact.unlink()
            except OSError:
                logger.warning("Could not remove staged dev artifact %s", artifact)
        # Same reason, for the third thing this build stages: the context here
        # is the deployment repo itself.
        clear_staged_site_ca(cmd, project_root)
    return project_image


#: The merged env chain, written under the render zone for the delivery shapes
#: that can be handed only ONE env file. The leading dot is load-bearing rather
#: than cosmetic: every sweep that keeps secrets out of a build artifact or an
#: image context already matches ``.env*``, so naming the file this way puts it
#: inside all of them without a second list to keep in step. It is a machine
#: artifact — regenerated from the chain on every compose invocation that needs
#: it, never a place to edit a value.
ENV_MERGED_RELPATH = Path(BUILD_DIRNAME) / ".env.merged"


def _write_env_merged_for_compose(repo_root: Path | str) -> Path:
    """Regenerate ``<repo>/build/.env.merged`` from the env chain, and return it.

    The whole chain collapsed into one file at :data:`ENV_MERGED_RELPATH`, at
    mode ``0600``, for a compose provider that reads a single ``--env-file``
    and would otherwise see only the last file it was handed — the merge has to
    happen ahead of it for ``.env`` to keep winning over ``.env.shared``.

    Regenerated on every call rather than when it looks stale: it is derived
    from files a few kilobytes long, so recomputing it is cheaper than being
    wrong about it. The two ways a cached copy goes wrong are both ordinary —
    a project built but never brought up has no merged file at all, and a
    hand-edited ``.env`` leaves a stale one that would start the stack on the
    superseded value with nothing to show for it.

    The chain-wide ``$``-scan runs BEFORE the write, so a value compose would
    mangle stops the deploy while the chain is still the only copy of it,
    rather than after it has been duplicated into a second file on disk. The
    refusal carries variable names only — never values.

    :param repo_root: The deployment repo the chain lives in.
    :return: The merged file's path, for splicing into ``--env-file``.
    :raises ComposeInterpolationError: A chain value contains ``$``.
    """
    root = Path(repo_root)
    offenders = compose_unsafe_vars_in_chain(root)
    if offenders:
        raise ComposeInterpolationError(offenders, " + ".join(str(p) for p in chain_files(root)))
    return write_env_merged(root, root / ENV_MERGED_RELPATH)


def _compose_provider(config: dict | None, *, runtime: str | None = None) -> ComposeProvider:
    """Which compose implementation this deployment's invocations are shaped for.

    Resolved here rather than passed in from the CLI, because the answer is a
    property of the HOST — and of the runtime this same module already resolves
    through ``get_runtime_command`` — not of what the operator typed. Both names
    are the ones bound in this module, which is the seam the deploy tests patch.
    The probe is memoized per compose argv base, so a verb that asks more than
    once (``down`` does) pays for one probe.

    An unsupported provider stops the verb here rather than being guessed at
    (see :func:`~osprey.deployment.runtime_helper.detect_compose_provider`).
    That is the whole reason to probe: a provider handed the wrong argv shape
    does not report an unsupported deployment, it starts a stack whose paths
    resolve against the wrong directory.

    :param config: The deploy config, for the runtime it names.
    :param runtime: The runtime to probe instead of the one ``config`` names;
        an observer passes the runtime the last start recorded.
    :return: The provider to shape argv and environment for.
    :raises UnsupportedComposeProviderError: The host's compose provider is not
        one OSPREY can invoke correctly.
    """
    base = [runtime, "compose"] if runtime else get_runtime_command(config)
    return detect_compose_provider(base, config).provider


def _env_file_args(
    repo_root: Path | str | None = None,
    provider: ComposeProvider | None = None,
) -> list[str]:
    """The ``--env-file`` fragment for one compose invocation, provider-shaped.

    THE seam every lifecycle verb resolves its env-file argv through, and
    therefore the one place the merged chain has to be (re)written: whichever
    verb runs next — ``up``, ``down``, ``restart``, ``status``, a roster verb —
    passes through here first, so the file handed to compose is regenerated
    from the chain on that same invocation.

    Two shapes, because the providers disagree about what a repeated
    ``--env-file`` means:

    * :attr:`~osprey.deployment.runtime_helper.ComposeProvider.PODMAN_COMPOSE`
      keeps only the LAST file it is given, so a chain passed as several
      fragments would silently drop everything but ``.env``. It gets the single
      merged file instead (see :func:`_write_env_merged_for_compose`).
    * Anything else — today's Docker Compose v2 shape, and the default when no
      probe result is threaded down — resolves through
      :func:`osprey.deployment.compose_generator.compose_env_file_args`, so the
      rule and its "no .env" warning keep one definition, in the module that
      owns the invocation contract.

    A repo with no chain file at all takes the default branch either way: there
    is nothing to merge, and delegating keeps the one warning about it (and the
    empty fragment compose needs, since it hard-fails on an ``--env-file`` that
    is not there) in that single definition.

    :param repo_root: The deployment repo whose chain this is. ``None`` falls
        back to the working directory, which every repo-scoped verb has already
        chdir'd into.
    :param provider: The detected compose provider, when the caller has probed
        for one. ``None`` selects the default shape.
    :raises ComposeInterpolationError: A chain value contains ``$`` and the
        provider shape requires the merged file.
    """
    from osprey.deployment.compose_generator import compose_env_file_args

    root = Path(repo_root) if repo_root is not None else Path.cwd()
    if provider is ComposeProvider.PODMAN_COMPOSE and chain_files(root):
        return ["--env-file", str(_write_env_merged_for_compose(root))]
    return compose_env_file_args(root)


#: A shell-variable name as compose's interpolator recognises one.
_ENV_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _compose_interpolated_vars(text: str) -> set[str]:
    """Every variable name a compose document *substitutes* from the environment.

    Covers the forms compose's interpolator recognises — ``$VAR``, ``${VAR}``,
    and each of the braced modifiers (``${VAR:-d}``, ``${VAR-d}``, ``${VAR:?m}``,
    ``${VAR?m}``, ``${VAR:+a}``, ``${VAR+a}``) — because the modifier changes
    what compose substitutes when the name is *unset*, not whether the name is
    read. A variable with a default is still shadowed by an export.

    ``$$`` is skipped: it is compose's escape for a literal ``$``, so the name
    behind it is never resolved and warning about it would be a false positive.
    Scanning continues *inside* the braces, so a default that itself interpolates
    (``${A:-${B}}``) contributes both names.

    A scanner rather than a single regex, because the braced form nests and the
    ``$$`` escape has to be consumed before the character after it can be judged.
    Deliberately syntactic — the whole document is scanned as text rather than
    parsed as YAML, since compose substitutes before it parses, so a reference in
    a comment-shaped or otherwise unparsed position is still a reference.

    :param text: The raw contents of one rendered compose file.
    :return: The referenced variable names.
    """
    names: set[str] = set()
    index = 0
    end = len(text)
    while index < end:
        if text[index] != "$":
            index += 1
            continue
        nxt = text[index + 1] if index + 1 < end else ""
        if nxt == "$":
            index += 2  # `$$` — an escaped literal dollar, not a reference
            continue
        match = _ENV_VAR_NAME.match(text, index + 2 if nxt == "{" else index + 1)
        if match:
            names.add(match.group(0))
            index = match.end()
        else:
            index += 1
    return names


#: Where the env chain's per-key fingerprints from the last deploy are kept.
#:
#: Machine zone, never committed and never hand-edited: it is derived from the
#: chain the way ``build/.env.merged`` is, and lands in the same directory for
#: the same reason — every sweep that keeps a secret out of a build artifact or
#: an image context already matches ``.env*``, so the leading dot puts this file
#: inside all of them without a second list to keep in step.
#:
#: It holds **digests, never values**. The stale-pin question is only ever asked
#: as "are these two the same string?", which a per-key ``sha256`` answers
#: exactly, so nothing is gained by keeping a second plaintext copy of the
#: chain's secrets on disk — and a file that cannot leak a value is one fewer
#: thing to reason about when a build directory is tarred up for a bug report.
ENV_CHAIN_STATE_RELPATH = Path(BUILD_DIRNAME) / ".env.chain-state.json"

#: Schema marker for :data:`ENV_CHAIN_STATE_RELPATH`. A file written by an older
#: shape is discarded rather than migrated: the whole record is re-derivable
#: from the next deploy, so the cost of dropping it is one deploy's worth of
#: stale-pin history, against the cost of carrying migration code for a
#: machine-generated cache.
_ENV_CHAIN_STATE_VERSION = 1


def _value_digest(value: str) -> str:
    """Fingerprint ONE env value, so equality can be tested without keeping it.

    Not a second spelling of
    :func:`osprey.deployment.runtime_helper.env_chain_digest`, and not
    substitutable for it in either direction — the two answer different
    questions at different granularities. That one hashes the chain's whole
    files into a single digest, which is what a container label needs ("did
    anything at all change?") and is deliberately blind to which key moved.
    The stale-pin comparison is per-key by nature, so it needs a digest per
    value; deriving one from the other is not possible, and consolidating them
    would silently break whichever caller lost its granularity.
    """
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _interpolated_vars_across(compose_files: list[str], root: Path) -> set[str]:
    """Every name some rendered compose file interpolates from the environment.

    The union over the files a deploy will start, in ``-f`` order. Relative
    entries resolve against *root*; unreadable ones are skipped, because a
    missing render is the start's own error to raise, not a preflight's.
    """
    referenced: set[str] = set()
    for compose_file in compose_files:
        path = Path(compose_file)
        path = path if path.is_absolute() else root / path
        try:
            referenced |= _compose_interpolated_vars(path.read_text(encoding="utf-8"))
        except OSError:
            continue
    return referenced


def _read_chain_state(repo_root: Path) -> dict[str, str]:
    """The shared-file key digests recorded by the previous deploy.

    Empty for every ordinary "no history yet" case — no file, an unreadable one,
    malformed JSON, a version this build does not recognise. A missing record
    means the layering questions below are answered "no evidence", which is the
    right answer when there genuinely is none, so none of these are errors.

    :param repo_root: The deployment repo root.
    :return: ``{KEY: sha256-of-value}`` as ``.env.shared`` stood at the last
        deploy, or ``{}`` when there is no usable record.
    """
    try:
        raw = json.loads((repo_root / ENV_CHAIN_STATE_RELPATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("version") != _ENV_CHAIN_STATE_VERSION:
        return {}
    digests = raw.get("shared_value_digests")
    if not isinstance(digests, dict):
        return {}
    return {str(key): str(value) for key, value in digests.items()}


def _write_chain_state(repo_root: Path, shared_value_digests: Mapping[str, str]) -> None:
    """Record the shared-file key digests for the next deploy to compare against.

    Best-effort by design: this is an advisory's memory, not deployment state.
    A repo whose ``build/`` cannot be written is a repo with bigger problems
    than an unreported stale pin, and turning that into the reason a deploy
    fails would be a preflight causing the outage it exists to prevent.

    :param repo_root: The deployment repo root.
    :param shared_value_digests: ``{KEY: sha256-of-value}`` to carry forward.
    """
    path = repo_root / ENV_CHAIN_STATE_RELPATH
    payload = {
        "version": _ENV_CHAIN_STATE_VERSION,
        "recorded_at": datetime.now(UTC).isoformat(),
        "shared_value_digests": dict(shared_value_digests),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    except OSError as exc:
        logger.debug("Could not record env chain state at %s: %s", path, exc)


def _read_profile_yaml(path: Path) -> dict:
    """One profile file, parsed, or an empty mapping.

    The tolerant half of :func:`_profile_document`, split out because the same
    "nothing to read" rule has to cover both layers it reads — the tracked
    ``profile.yml`` and this host's variant overlay.

    :param path: The file to read.
    :return: The parsed mapping, or ``{}`` when the file is absent, unreadable,
        unparseable, or not a mapping at its top level.
    """
    if not path.is_file():
        return {}
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return document if isinstance(document, dict) else {}


def _selected_variant_profile(repo_root: Path) -> Path | None:
    """The overlay profile this HOST builds with, or ``None``.

    ``.env.variant`` names one of the repo's tracked ``profiles/<name>.yml``
    layers, and the build merges it over ``profile.yml`` before resolving
    anything (see :mod:`osprey.cli.variant_selection`). The selection is read
    back here — never re-derived — so the deploy cannot decide a different
    variant than the build did.

    Tolerant, like every other reader behind :func:`_profile_document`: a
    setting that names a variant this repo does not define is ``osprey build``'s
    refusal to raise, and raising it from a probe would abort a deploy over a
    file the deploy does not build from.

    :param repo_root: The deployment repo root, holding the setting and
        ``profiles/``.
    :return: The overlay to merge, or ``None`` when this host builds the tracked
        profile as-is.
    """
    from osprey.cli.variant_selection import resolve_variant_selection
    from osprey_connectors.errors import BuildProfileError

    try:
        return resolve_variant_selection(repo_root).path
    except (BuildProfileError, OSError):
        return None


def _profile_document(repo_root: Path | str) -> dict:
    """This deployment's profile as THIS host builds it, or an empty mapping.

    The one tolerant reader behind every deploy-time probe that asks the profile
    a question (:func:`pinned_env_keys`, :func:`_required_env_problems`,
    :func:`osprey.deployment.web_terminals.auth_credentials.published_passwords`).
    Read off the repo's own file rather than the preset it was materialized
    from: only the repo's file is honestly "what this deployment declared". No
    ``extends:`` chain is resolved, because an emitted profile is already flat
    and a deployment root that hand-writes one keeps its parent's declarations
    unread.

    What is NOT taken as written is the host's variant layer. One repo can carry
    several ``profiles/<name>.yml`` overlays and ``.env.variant`` picks the one
    THIS host builds; the build merges it over ``profile.yml`` before resolving
    anything, by the same deep merge (:func:`~osprey.cli.build_profile_merge._deep_merge`)
    used here — so string lists union rather than replace, and an ``env.pinned``
    or ``env.required`` name the overlay adds is one the built stack really has.
    Reading the tracked file alone would leave every declaration a variant
    contributes unenforced at ``osprey up``: the build renders a project whose
    profile pins a name, and the deploy would go on believing nothing was
    pinned. The merge covers the whole document rather than the ``env`` block
    alone, for the same reason — the deploy block a variant overrides
    (:func:`_ci_only_env_names`) decides which of those names a host reads.

    Every "nothing to read" shape answers the same way, with an empty mapping:
    no ``profile.yml``, an unreadable one, one that does not parse, or one whose
    top level is not a mapping — and the same rule absorbs an unusable overlay,
    leaving the tracked document standing. A profile that does not parse is the
    staleness check's finding to report and ``osprey build``'s to fail on, so it
    must not become a refusal raised from a probe here.

    :param repo_root: The deployment repo root, holding ``profile.yml``.
    :return: The parsed document, or ``{}`` when there is nothing to read.
    """
    from osprey.cli.repo_resolver import PROFILE_FILENAME

    root = Path(repo_root).expanduser().absolute()
    document = _read_profile_yaml(root / PROFILE_FILENAME)

    overlay_path = _selected_variant_profile(root)
    if overlay_path is None:
        return document
    overlay = _read_profile_yaml(overlay_path)
    if not overlay:
        return document

    from osprey.cli.build_profile_merge import _deep_merge

    return _deep_merge(document, overlay)


def _ci_only_env_names(document: Mapping[str, object]) -> set[str]:
    """The declared variable names that belong to CI, not to a deploy host.

    The registry credential (``deploy.registry.token_env_var``) and each
    external project's pull credential (``deploy.external_projects[].token_env_var``)
    are read where images are pushed and pulled from a registry — the pipeline,
    and a host that pulls prebuilt images. A host that builds its own images
    never reads them, and refusing its start over a registry token it has no use
    for would make every developer deploy of a facility profile unstartable.

    They are named in the profile's deploy block and declared under
    ``env.required`` beside everything else (the deploy block has no env channel
    of its own — see :mod:`osprey.cli.build_profile_deploy`), so the exclusion
    has to be made here rather than by the declaration.

    :param document: A profile document as read by :func:`_profile_document`.
    :return: The CI-only names. Empty when the profile has no deploy block.
    """
    deploy = document.get("deploy")
    if not isinstance(deploy, dict):
        return set()
    blocks: list[object] = [deploy.get("registry")]
    external = deploy.get("external_projects")
    if isinstance(external, list):
        blocks.extend(external)
    names: set[str] = set()
    for block in blocks:
        if not isinstance(block, dict):
            continue
        token = block.get("token_env_var")
        if isinstance(token, str) and token:
            names.add(token)
    return names


def _required_env_problems(
    repo_root: Path | str, env: Mapping[str, str], config: Mapping[str, Any]
) -> list[tuple[str, str]]:
    """One finding per ``env.required`` name nothing gives this deploy a value for.

    ``env.required`` is the profile's statement that the agent cannot run
    without these variables. Nothing on the deploy path enforced it: the stack
    started, and the missing variable surfaced later as an empty substitution, a
    container restarting, or a tool failing to authenticate at the first request
    — a failure mode that costs a whole deploy to observe and reads as anything
    but "you never filled in the ``.env``".

    A name counts as provided when ANY source the stack reads carries a
    non-empty value for it: this repo's env chain (``.env.shared`` under
    ``.env``, via :func:`~osprey_connectors.dotenv.merge_chain`) or the process
    environment. The union rather than a precedence order, because the question
    here is existence, not which value wins — and both halves are needed: the
    chain is read from ``repo_root``, which under ``osprey up --repo`` is not
    the directory whose ``.env`` the CLI loaded into its own environment at
    entry, while an exported value reaches compose without being in any file.

    An empty value is a missing value. ``.env.example`` renders every required
    name as a bare ``NAME=``, so the copied-but-not-filled-in file is the exact
    shape this probe exists to catch, and treating its blanks as answers would
    make the probe silent for the operator who most needs it.

    Two classes of declared name are excluded, both because they are not the
    operator's to supply on this host:

    * the CI credentials (:func:`_ci_only_env_names`);
    * everything a deploy-time writer mints (:func:`_deploy_written_env_vars`,
      the same census :func:`_preflight_pinned_writers` refuses a pin against).
      When the service that needs one is deployed, the mint two steps above has
      already written it and there is nothing to report; when it is not, nothing
      in the stack reads it, and a refusal would be about a service this deploy
      does not run. The exemplar profile declares its dispatch tokens this way,
      so this is the ordinary shape rather than an edge case.

    Pure: it reads ``profile.yml`` and the env chain, and writes nothing.

    :param repo_root: The deployment repo root, holding ``profile.yml`` and the
        env chain.
    :param env: The environment the stack would be started with.
    :param config: The deploy config, whose applications name minted variables too.
    :return: ``(problem, remedy)`` pairs in the order the profile declares the
        names, so the report reads in the order of the file the operator opens
        to fix it. Empty when the profile declares nothing (or nothing missing).
    """
    document = _profile_document(repo_root)
    env_section = document.get("env")
    if not isinstance(env_section, dict):
        return []
    declared = env_section.get("required")
    if not isinstance(declared, list):
        return []

    excluded = _ci_only_env_names(document) | _deploy_written_env_vars(config)
    chain = merge_chain(Path(repo_root))

    problems: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name in declared:
        if not isinstance(name, str) or not name or name in seen or name in excluded:
            continue
        seen.add(name)
        if (chain.get(name) or "").strip() or (env.get(name) or "").strip():
            continue
        problems.append(
            (
                f"{name} is required by this deployment's profile (env.required), but no "
                f"value reaches the stack: it is unset in .env, .env.shared and the "
                f"environment, or set there to an empty value.",
                f"Set {name} in .env at the repo root. .env.example lists the variables "
                f"this deployment supplies; copy it first (cp .env.example .env) if this "
                f"repo has no .env yet.",
            )
        )
    return problems


def pinned_env_keys(repo_root: Path | str) -> set[str]:
    """The variable names this deployment declares under ``env.pinned``.

    A pinned name is one the repo's own env chain owns outright: the value the
    stack runs on is meant to come from ``.env.shared``/``.env`` under this
    root, not from a shell export, not from a local override of a shared
    default, and not from anything that writes the chain from outside. The
    declaration lives in the profile because that is the file an operator edits
    and reviews; the deploy reads it back here so the preflights can say which
    of the things they already detect are merely notable and which contradict
    something the deployment declared.

    Read off the repo's own ``profile.yml`` through :func:`_profile_document`,
    which is also where the "nothing to read" shapes are absorbed.

    Every "nothing declared" shape answers the same way, with an empty set: no
    ``profile.yml``, no ``env`` block, no ``pinned`` key, or a document this
    cannot parse. A profile that does not parse is the staleness check's
    finding to report and ``osprey build``'s to fail on, so it must not become a
    refusal raised from here — and an empty set leaves every consumer at the
    behaviour it had before pins existed.

    :param repo_root: The deployment repo root, holding ``profile.yml``.
    :return: The declared names, deduplicated. Empty when nothing is declared.
    """
    env_section = _profile_document(repo_root).get("env")
    if not isinstance(env_section, dict):
        return set()
    declared = env_section.get("pinned")
    if not isinstance(declared, list):
        return set()
    return {name for name in declared if isinstance(name, str) and name}


def _classify_local_overrides(
    shared: Mapping[str, str],
    local: Mapping[str, str],
    previous_shared_digests: Mapping[str, str],
    pinned: Collection[str] = (),
) -> tuple[list[str], list[str], list[str]]:
    """Split the keys ``.env`` overrides into deliberate, stale and pinned.

    The first two start from the same fact — a key ``.env.shared`` and ``.env``
    disagree about — and they deserve opposite volumes, which is the whole point
    of reporting them separately:

    * A **deliberate override** is the chain working exactly as designed. This
      host wants its own value, so ``.env`` carries it and wins. It is worth one
      line so the operator can see the list without opening two files, and worth
      no more than that.
    * A **stale pin** is the failure mode the layering makes possible. The
      shared defaults moved on, and ``.env`` still holds the value they carried
      *before* that change — the signature of a pin written to match the default
      of the day and then forgotten, rather than a value anybody chose for this
      host. The stack starts on the superseded value, looking healthy.

    The distinction is exact, not heuristic: a key is stale only when the
    recorded shared value from the last deploy differs from today's shared
    value **and** equals today's local value. An override whose local value
    matches neither is a value someone chose; an override on a shared key that
    has not moved is simply current.

    The third bucket is not a severity of the same question but a different one.
    A **pinned override** is a local value for a name the deployment declared it
    owns (``env.pinned``, read by :func:`pinned_env_keys`), so no local value for
    it is deliberate by definition: the declaration says the shared half decides,
    and the local file is contradicting it. It is therefore classified first and
    exclusively — a pinned key never also appears as deliberate or as stale,
    because the answer to "is this override intended?" was already given in the
    profile. Its consumer refuses (:func:`_preflight_pinned_overrides`); the two
    unpinned buckets keep local-wins and their existing volumes.

    That third question is asked of ``.env`` alone, and this is the one place
    the three buckets do not share a starting fact. Deliberate and stale both
    begin at "the two files disagree", which requires the shared file to have
    said something; a pin does not, because a pinned name ``.env.shared`` never
    anchors is precisely the shape where the local file is the stack's only
    source for a variable the deployment says it does not decide. Only exact
    agreement clears it — a local line that restates the shared value changes
    nothing about what starts.

    All three comparisons are string equality, so they are performed on digests
    (see :data:`ENV_CHAIN_STATE_RELPATH`) rather than on the secrets themselves.

    :param shared: Parsed ``.env.shared`` as it is now.
    :param local: Parsed ``.env`` as it is now.
    :param previous_shared_digests: Per-key digests of ``.env.shared`` as it
        stood at the previous deploy (see :func:`_read_chain_state`).
    :param pinned: The names declared under ``env.pinned``. Empty — the default,
        and what a deployment that declares nothing yields — leaves the other
        two buckets exactly as they were before pins existed.
    :return: ``(deliberate, stale, pinned)``, each sorted, together covering
        every overridden key exactly once — plus, in the pinned bucket, every
        declared name the local file sets that ``.env.shared`` does not anchor.
    """
    declared = set(pinned)
    deliberate: list[str] = []
    stale: list[str] = []
    contradicted: list[str] = []
    for key in sorted(local):
        if key in declared:
            # Asked of the LOCAL file alone, because the declaration is what
            # makes a local line wrong — not the shared file's answer to it. A
            # pinned name `.env.shared` does not carry (or a chain with no
            # shared file at all) has nothing to disagree with, so requiring a
            # disagreement here would let the one shape the pin most needs to
            # stop — the local file as the ONLY source of a name the deployment
            # says the shared half owns — start the stack unremarked.
            if key not in shared or local[key] != shared[key]:
                contradicted.append(key)
            continue
        if key not in shared or local[key] == shared[key]:
            continue
        was = previous_shared_digests.get(key)
        if (
            was is not None
            and _value_digest(shared[key]) != was
            and _value_digest(local[key]) == was
        ):
            stale.append(key)
        else:
            deliberate.append(key)
    return deliberate, stale, contradicted


def _preflight_pinned_overrides(repo_root: Path | str) -> list[str]:
    """Refuse the deploy when ``.env`` sets a name the profile pins.

    ``env.pinned`` is a deployment saying, in the file operators edit and
    review, that these variables are decided by the shared half of the chain and
    nowhere else. Local-wins is the chain's normal and correct behaviour, so
    without a declaration an override is simply this host's business — but *with*
    one, the same override means the stack runs on a value that contradicts what
    the deployment says it runs on, and every reading of the shared file goes on
    describing something that is not what started. Nothing else on the path
    notices: the override is well-formed, the stack comes up healthy, and
    :func:`_report_chain_overrides` would file it under "working as intended".

    Whether ``.env.shared`` names the variable too does not enter into it (see
    :func:`_classify_local_overrides`). A pinned name the shared file leaves
    unset, in a repo that has no ``.env.shared`` at all, is the same deploy from
    the stack's point of view — one running on a local value for a variable the
    deployment declared local files do not decide — and it is the shape the
    declaration is least able to survive, because there is no shared value the
    operator could compare against to notice.

    A refusal rather than a warning, on the same grounds as
    :func:`_preflight_env_chain_drift`: an override the deployment already
    declared out of bounds has no outcome anybody asked for, and both remedies
    (drop the local line, or drop the pin) are one edit away.

    Evaluated on the **pre-mint** chain, and called from :func:`_start_stack`
    ahead of :func:`_ensure_service_tokens`, for two reasons that point the same
    way. The mint writes into ``.env``, so a check downstream of it would be
    reading a file this command has already changed and could refuse on a line
    the operator never wrote; and a deploy that is going to abort here should
    abort having provisioned nothing.

    **Names only, never values** — same rule as every report in this chain.

    :param repo_root: The deployment repo root, holding the chain and the
        profile that declares the pins.
    :return: The empty list, when nothing is contradicted.
    :raises RuntimeError: ``.env`` overrides at least one pinned name.
    """
    root = Path(repo_root).expanduser().absolute()
    declared = pinned_env_keys(root)
    if not declared:
        return []

    shared_path = root / ENV_SHARED_FILENAME
    local_path = root / COMPOSE_ENV_FILENAME
    shared = parse_dotenv_file(shared_path) if shared_path.is_file() else {}
    local = parse_dotenv_file(local_path) if local_path.is_file() else {}
    _, _, contradicted = _classify_local_overrides(shared, local, {}, declared)
    if not contradicted:
        return []

    logger.error(
        "Pinned variable overridden: %s sets %s, which this deployment pins under env.pinned.\n"
        "  A pinned name is one the shared half of the chain owns outright. The local file wins "
        "for every unpinned variable, and would win for these too, so the stack would start on "
        "values that contradict what the deployment declares it runs on — with nothing in the "
        "logs and a healthy stack to show for it. Values are never printed.\n"
        "  To start on the declared value: remove the listed name(s) from %s. To let this host "
        "choose its own: drop them from env.pinned in the profile and re-run `osprey build`.",
        COMPOSE_ENV_FILENAME,
        ", ".join(contradicted),
        local_path,
    )
    raise RuntimeError(
        f"env chain preflight failed: {COMPOSE_ENV_FILENAME} overrides "
        f"{len(contradicted)} variable(s) pinned by this deployment (see report above). "
        f"Remove them from {COMPOSE_ENV_FILENAME}, or drop them from env.pinned."
    )


#: The lowercase spelling of each proxy name a container is handed: the one
#: curl honours and site documentation hands out.
_LOWERCASE_PROXY_NAMES = tuple(name.lower() for name in PROXY_ENV_NAMES)


def _warn_lowercase_proxy_names(repo_root: Path | str) -> list[tuple[str, str]]:
    """Warn (never rewrite) when the chain spells a proxy name only in lowercase.

    Every container the deployment starts is handed ``HTTP_PROXY``,
    ``HTTPS_PROXY`` and ``NO_PROXY`` from the chain, each under that name and
    its lowercase twin, both interpolated from the UPPERCASE name
    (:mod:`osprey.deployment.proxy_env`). A value the chain holds only under
    the lowercase name therefore reaches no container that does not read the
    chain wholesale, the login service and every per-user terminal among them,
    and nothing notices: the stack starts, the health check is green, and the
    outbound calls fail. ``no_proxy`` is the sharp case: a lowercase bypass
    list beside an uppercase proxy hands a container a proxy with no
    exceptions, and an on-site host is then asked for through a relay that
    refuses internal addresses.

    Reading the lowercase names from the chain as well is not the fix: two
    chain names for one setting can disagree, and one container would then be
    handed two proxies for the same scheme. The twin is derived from the
    uppercase name, and this is the check that says so at the one moment the
    operator can still fix it.

    Advisory, and the value is left as written, on the same grounds as
    ``_warn_on_invalid_proxy_env`` in the resolver: a rename the operator did
    not make would surprise every other consumer of the name. **Names only,
    never values.**

    :param repo_root: The deployment repo holding the chain.
    :return: ``(file, name)`` per lowercase name holding a value whose
        uppercase twin holds none anywhere in the chain, naming the file that
        set it (the local file when both do, since that is the line that wins).
        Empty when there is nothing to say.
    """
    root = Path(repo_root).expanduser().absolute()
    shared_path = root / ENV_SHARED_FILENAME
    local_path = root / COMPOSE_ENV_FILENAME
    shared = parse_dotenv_file(shared_path) if shared_path.is_file() else {}
    local = parse_dotenv_file(local_path) if local_path.is_file() else {}
    chain = {**shared, **local}

    findings: list[tuple[str, str]] = []
    for lower in _LOWERCASE_PROXY_NAMES:
        if not chain.get(lower, "").strip() or chain.get(lower.upper(), "").strip():
            continue
        where = COMPOSE_ENV_FILENAME if lower in local else ENV_SHARED_FILENAME
        findings.append((where, lower))
        logger.warning(
            "%s sets %s, and nothing in the chain gives %s a value. Every container "
            "is handed each proxy setting under both spellings, taken from the "
            "uppercase name only, so a container that does not read the chain itself "
            "will not see this value: the stack will start, and every call that needs "
            "the proxy will fail. Rename it to %s. The value is left as written.",
            where,
            lower,
            lower.upper(),
            lower.upper(),
        )
    return findings


def _deploy_written_env_vars(config: Mapping[str, Any]) -> set[str]:
    """Every variable name a deploy-time writer can put into ``.env``.

    The census the pin declaration is checked against, and deliberately the
    whole one rather than the subset this deploy's services would reach. A pin
    is a static statement in the profile, so whether it is a legal thing to say
    must not depend on which services happen to be enabled today — otherwise
    the contradiction stays invisible until the deploy that first turns one on.

    Three writers, all of them appending to (or rewriting) the local file on the
    ordinary start path:

    * :func:`_service_token_vars` — the minted secrets: the whole static map,
      whatever this deploy enables, and each projected application's launch token;
    * the RE manager's control-socket keypair
      (:func:`_ensure_bluesky_control_plane_keys`);
    * the credentials ``--reuse-stores`` restores from surviving data volumes
      (:func:`_adopt_original_credentials`, over
      :data:`_VOLUME_INITIALIZED_VARS`).

    :param config: The deploy config.
    :return: The names, as one set.
    """
    written = {var for names in _service_token_vars(config).values() for var in names}
    # Every lane's control-plane pair, not only lane 1's: the census is a
    # census of names this command can write, and a two-lane deploy writes two
    # pairs. Enumerated from the lane keys rather than from this deploy's
    # config, so the census does not move with the lanes this deploy enables.
    for _lane_key in (_BLUESKY_LANE_ONE, *_BLUESKY_SECOND_LANE_KEYS):
        written |= set(_qserver_zmq_key_vars(_lane_key))
    written |= set(_VOLUME_INITIALIZED_VARS)
    return written


def _preflight_pinned_writers(repo_root: Path | str, config: Mapping[str, Any]) -> list[str]:
    """Refuse a pin on a name the deploy itself writes.

    ``env.pinned`` says a variable's value comes from this repo's chain and
    nowhere else. A machine-minted name cannot satisfy that: the deploy writes
    it into ``.env`` — on the first start, or whenever it is missing — so the
    declaration and the provisioner contradict each other by construction, and
    the two enforcement checks either side of this one would then be policing a
    value ``osprey up`` put there itself. Refusing the *declaration* is what
    makes pinned-and-minted an impossible state rather than a race between two
    parts of the same command.

    Checked against the whole writer census (:func:`_deploy_written_env_vars`),
    not the services this deploy enables, so the answer is a property of the
    profile and its ``apps:`` block. Runs before anything reads or
    writes the chain, because a profile making an unsatisfiable statement is
    wrong independently of what the files currently hold.

    :param repo_root: The deployment repo root, holding the profile.
    :param config: The deploy config.
    :return: The empty list, when nothing pinned is machine-written.
    :raises RuntimeError: ``env.pinned`` names at least one written variable.
    """
    declared = pinned_env_keys(repo_root)
    if not declared:
        return []
    offenders = sorted(declared & _deploy_written_env_vars(config))
    if not offenders:
        return []

    logger.error(
        "Pinned variable is machine-minted: env.pinned declares %s, which the deploy "
        "writes into %s itself.\n"
        "  A pin says the chain under this root is the variable's only source, and these "
        "names are provisioned by `osprey up` — the service token mint, the bluesky "
        "provisioners, or the credential `--reuse-stores` restores "
        "from a surviving data volume. The declaration cannot hold against a writer in "
        "the same command.\n"
        "  %s",
        ", ".join(offenders),
        COMPOSE_ENV_FILENAME,
        " ".join(f"unpin {name}; it is machine-minted." for name in offenders),
    )
    raise RuntimeError(
        f"env.pinned declares {len(offenders)} machine-minted variable(s) (see report "
        f"above): {', '.join(offenders)}. "
        + " ".join(f"unpin {name}; it is machine-minted." for name in offenders)
    )


def _report_chain_overrides(repo_root: Path) -> tuple[list[str], list[str]]:
    """Report what ``.env`` overrides in ``.env.shared``, at two severities.

    The severity split *is* the feature. A deployment repo is expected to
    override shared defaults — that is what the local file is for — so warning
    about every override would train operators to scroll past the one case that
    is not deliberate. Deliberate overrides get a single info line naming the
    keys; the warning is reserved for stale pins (see
    :func:`_classify_local_overrides`).

    Answering the stale-pin question needs the shared file's *previous*
    contents, so this both reads and advances the record at
    :data:`ENV_CHAIN_STATE_RELPATH`. It advances it with one deliberate
    exception: a key currently reported as stale keeps its recorded digest
    rather than adopting today's shared value. Without that, the warning would
    fire exactly once — the next deploy would find the shared value unchanged
    since the record and fall silent while the pin was still stale. Holding the
    entry back makes the report persist until the operator resolves it, either
    by dropping the key from ``.env`` or by setting it to a value of their own.

    Recorded at preflight rather than after ``compose up`` returns: this runs at
    the last gate before the stack is started, and the non-detached start path
    replaces this process outright, so there is no "afterwards" to write from on
    every path. The record therefore means "the chain as of the most recent
    deploy that got this far", which is what the comparison needs.

    **Names only, never values** — on both severities, same rule as the
    shadowing warning below.

    A third kind of override, one of a name declared under ``env.pinned``, is
    not reported here at either volume. It has already refused the deploy, on
    the pre-mint chain, in :func:`_preflight_pinned_overrides`; it is classified
    out here so that a caller reaching this function on its own cannot file a
    contradicted pin under "working as intended".

    :param repo_root: The deployment repo root, holding the chain.
    :return: ``(deliberate, stale)`` key names, each sorted.
    """
    shared_path = repo_root / ENV_SHARED_FILENAME
    local_path = repo_root / COMPOSE_ENV_FILENAME
    shared = parse_dotenv_file(shared_path) if shared_path.is_file() else {}
    local = parse_dotenv_file(local_path) if local_path.is_file() else {}
    previous = _read_chain_state(repo_root)

    deliberate, stale, _ = _classify_local_overrides(
        shared, local, previous, pinned_env_keys(repo_root)
    )

    if deliberate:
        _report_fact(
            f"Local {COMPOSE_ENV_FILENAME} overrides {ENV_SHARED_FILENAME} for "
            f"{len(deliberate)} variable(s): {', '.join(deliberate)}. That is the chain "
            "working as intended, with the local file winning. This is reported once, by "
            "name, and never with a value."
        )

    if stale:
        logger.warning(
            "Stale pin: %s still holds the value %s carried BEFORE it changed: %s\n"
            "  These were last deployed with the shared default of the day copied into the "
            "local file. The shared file has since moved on; the local pin has not, so the "
            "stack starts on the superseded value and looks healthy doing it. Values are "
            "never printed.\n"
            "  To adopt the shared value: remove the listed name(s) from %s. To keep a local "
            "value on purpose: set it to the value this host wants. An override that is "
            "not just the old default is reported at info level, not here.",
            COMPOSE_ENV_FILENAME,
            ENV_SHARED_FILENAME,
            ", ".join(stale),
            local_path,
        )

    carried = {key: _value_digest(value) for key, value in shared.items()}
    for key in stale:
        carried[key] = previous[key]
    _write_chain_state(repo_root, carried)

    return deliberate, stale


def _rendered_chain_members(compose_files: list[str], repo_root: Path) -> set[str] | None:
    """Which chain files the rendered stack was built to read, or ``None``.

    Chain membership is fixed at render time — the rendered compose documents
    name the files that existed when ``osprey build`` ran — so the rendered
    ``env_file:`` lists are the record of what the build decided. This reads
    that record back out of them.

    The **fallback** record, used only when a render left no explicit membership
    marker (see
    :func:`osprey.deployment.compose_generator.read_rendered_env_chain`), which
    is what a project rendered before that marker existed looks like. Inferring
    from ``env_file:`` is strictly weaker, and the weakness is the reason the
    marker exists: see the ``None`` case below.

    ``None`` means *no record*, which is not the same as "an empty chain". A
    project that deploys no service with an ``env_file:`` block at all produces
    exactly the same evidence as one rendered against an empty chain, and a
    preflight that refused on that ambiguity would block deploys it has no
    finding against. So an absent record is silence, and only a *disagreement*
    between two known sets is drift. The explicit marker has no such blind spot
    — it records the empty chain as the empty list — so a project rendered with
    one is checked even in that case.

    Compose files are parsed as YAML here rather than scanned as text: an
    ``env_file:`` entry is structural (it is a list under a service), unlike the
    interpolation scan next door, where compose substitutes before it parses and
    a reference in an unparsed position still counts. Unreadable or unparseable
    files are skipped, same reasoning as the shadowing preflight — a broken
    render is the start's own error to raise.

    :param compose_files: The compose files this deploy will start, in ``-f``
        order. Relative entries resolve against *repo_root*.
    :param repo_root: The deployment repo root.
    :return: The chain file *names* the render binds, or ``None`` when no
        rendered document names one.
    """
    members: set[str] = set()
    for compose_file in compose_files:
        path = Path(compose_file)
        path = path if path.is_absolute() else repo_root / path
        try:
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(document, dict):
            continue
        for service in (document.get("services") or {}).values():
            if not isinstance(service, dict):
                continue
            entries = service.get("env_file")
            if isinstance(entries, str):
                entries = [entries]
            if not isinstance(entries, list):
                continue
            for entry in entries:
                # Compose accepts a bare path or a mapping with a `path:` key.
                spelled = entry.get("path") if isinstance(entry, dict) else entry
                if isinstance(spelled, str) and Path(spelled).name in ENV_CHAIN_FILENAMES:
                    members.add(Path(spelled).name)
    return members or None


def _preflight_env_chain_drift(compose_files: list[str], repo_root: Path | str) -> None:
    """Refuse the deploy when the chain on disk is not the chain that was rendered.

    Membership is a **build-time** decision. The rendered documents name the
    chain files that existed when the project was built — in the ``env_file:``
    list of every service that lists the chain, and in what the interpolation
    delivery was shaped for —
    so a file added or removed afterwards changes nothing about what the stack
    reads. Adding ``.env.shared`` to a repo built without one does not put its
    values into the containers; removing it from a repo built with one points a
    rendered ``env_file:`` at a path that is gone.

    Neither failure announces itself. The first comes up healthy on values the
    operator believes they just set; the second fails inside compose with a path
    error that names the file but not the reason it is expected. Both are one
    re-render away from correct, so this refuses and names ``osprey build``.

    A refusal rather than a warning, unlike the shadowing preflight next door,
    because the two situations are not alike: exporting over the store is a
    legitimate gesture with a legitimate outcome, while a chain that does not
    match its render has no outcome anybody asked for.

    Scoped to the SHARED half. ``.env`` is exempt on both sides: the deploy
    creates it (the token mint, a few steps above this call) and refuses without
    it, so its appearance between a build and a start is this command's own
    doing rather than a drift an operator introduced.

    What the render decided is read from the marker it wrote
    (:func:`osprey.deployment.compose_generator.read_rendered_env_chain`),
    falling back to what the rendered ``env_file:`` lists imply
    (:func:`_rendered_chain_members`) for a project rendered before that marker
    existed. Either way, a render that recorded nothing is silence rather than
    a refusal — see the fallback's own note on why "no record" must not be read
    as "an empty chain".

    :param compose_files: The compose files this deploy will start, in ``-f``
        order.
    :param repo_root: The deployment repo root, holding the chain.
    :raises RuntimeError: The rendered membership and the on-disk chain differ.
    """
    from osprey.deployment.compose_generator import read_rendered_env_chain

    root = Path(repo_root).expanduser().absolute()
    # The render's own marker is authoritative — it records what the build
    # decided, including the empty chain, which nothing can be inferred from.
    # Only a render that predates the marker falls back to the weaker reading.
    recorded = read_rendered_env_chain(root)
    rendered = (
        set(recorded) if recorded is not None else _rendered_chain_members(compose_files, root)
    )
    if rendered is None:
        return

    # `.env` is compared away on BOTH sides, because its presence is never a
    # build-time decision to drift from. It is the deployment's mandatory secret
    # store: `osprey up` refuses outright when it is missing, and mints the
    # service tokens INTO it a few steps above this check — so on a project
    # built before it existed (the ordinary `init` -> `build` -> `up` order,
    # where `init` writes only the shared half) the deploy would be reporting
    # its own mint as operator drift and refusing the first start of every new
    # deployment. What the render genuinely fixes, and what this therefore still
    # compares, is the SHARED half: adding `.env.shared` to a project built
    # without one puts none of its values into the containers, and removing one
    # points a rendered `env_file:` at a path that is gone.
    rendered = rendered - {ENV_LOCAL_FILENAME}
    on_disk = {path.name for path in chain_files(root)} - {ENV_LOCAL_FILENAME}
    if on_disk == rendered:
        return

    added = sorted(on_disk - rendered)
    removed = sorted(rendered - on_disk)
    detail = []
    if added:
        detail.append(f"  Added since the build, and NOT read by this stack: {', '.join(added)}")
    if removed:
        detail.append(f"  Expected by the build but gone from disk: {', '.join(removed)}")

    logger.error(
        "Env chain drift: this project was built to read %s, but %s is on disk now.\n"
        "%s\n"
        "  Which env files the stack reads is decided when the project is rendered, not when "
        "it starts. A file added afterwards contributes nothing, and one removed "
        "afterwards leaves the render pointing at a path that is gone. Either way the stack "
        "would start on a set of values nobody chose.\n"
        "  Run `osprey build` to re-render against the chain as it stands, then `osprey up`.",
        ", ".join(sorted(rendered)),
        ", ".join(sorted(on_disk)) if on_disk else "no chain file at all",
        "\n".join(detail),
    )
    raise RuntimeError(
        "env chain preflight failed: the chain on disk does not match the one this project "
        "was built to read (see report above). Run `osprey build`, then `osprey up`."
    )


def _preflight_env_shadowing(
    compose_files: list[str],
    repo_root: Path | str,
    *,
    environ: Mapping[str, str] | None = None,
    provider: ComposeProvider | None = None,
) -> list[str]:
    """Warn — or, for a pinned name, refuse — when a shell export and the env chain disagree.

    The chain under ``<repo>`` — ``.env.shared`` then ``.env``, later winning —
    is the deployment's one secret store, and every compose invocation is
    pointed at it explicitly (see :func:`_env_file_args`). But the env file is
    not the last word on document interpolation, and *which* word it is depends
    on the provider (see below). Either way a stale export means the stack can
    start on a value its volumes were never initialized with — a database whose data
    directory answers to the chain's value while the container is handed
    another one.

    The same precedence the mint already designs to (``_ensure_service_tokens``
    skips a var the process env sets, so no divergent value is ever written
    into the chain): the export is honoured, the store is left intact, and
    nothing on either path tells the operator the two disagree. This is that
    telling.

    **Which side wins is provider-scoped, and inverted between the two.** Docker
    Compose substitutes the exported value — the env file is its lowest
    precedence source — while podman-compose reads its env file *first* and
    ignores the export. So the same divergence means "the stack runs on your
    shell's value" under one provider and "your export is being silently
    dropped" under the other, and a single wording could only be right for one
    of them. With no *provider* given, both are named rather than guessing:
    the ambiguity is the honest report, and the remedy that resolves it (unset
    the name) is the same either way.

    Only variables the rendered compose files actually interpolate are compared,
    against the merged chain — what the deployment's env files collectively say
    after ``.env`` has been laid over ``.env.shared``, which is the value
    compose is handed however the fragment is spelled. An exported name the
    chain does not set is not a divergence *for an unpinned name* (there is
    nothing for it to contradict, and the export is the only source there is),
    and a chain key no compose file reads cannot change what starts.

    For a **pinned** name that same shape is the refusal at its sharpest rather
    than a non-event: the declaration says the chain is the variable's only
    source, so an export the compose files interpolate is a shell supplying a
    value the deployment says a shell does not supply — and with nothing in the
    chain to disagree with, no later reading of the repo would show it. So the
    refusal below is scoped to what compose interpolates and what the shell
    exports, not to what the chain happens to carry.

    The chain's own layering is reported separately, at two severities, by
    :func:`_report_chain_overrides` — called from here so that one preflight
    covers everything the env chain can quietly get wrong.

    **A warning, never a refusal — for every name the deployment has not
    pinned.** Exporting a variable over the store is a legitimate gesture — a
    one-off run against another host's credentials, a rotation in progress — and
    a deploy that refused it would break the escape hatch to protect people from
    using it. A name declared under ``env.pinned`` is the case where the
    deployment has already said the escape hatch does not apply to it: the chain
    is that variable's only source, and under Docker Compose an export is the
    one way a value reaches the stack from around the chain without touching a
    file. So a divergent export of a pinned name refuses, and the remedy is to
    unset it.

    The refusal does not vary by provider, though the wording does. Under
    podman-compose the export reaches nothing rather than winning, but a repo
    deployed under both providers must not be startable on one host and refused
    on the other for the same shell state, and an export silently dropped is
    still a shell disagreeing with a name the deployment says it owns. What
    changes per provider is which of those two things the operator is told.

    **Names only, never values.** Which variable diverged is the actionable
    fact; what either side holds is a secret, and a warning is the one place a
    secret would leak into a terminal, a CI log and a bug report at once. Same
    rule as :func:`osprey.deployment.dotenv.compose_unsafe_vars` and the build's own
    divergence warning.

    :param compose_files: The compose files this deploy will start, in ``-f``
        order. Relative entries resolve against *repo_root*, exactly as
        :func:`osprey.deployment.compose_generator.compose_base_cmd` resolves
        them. Unreadable entries are skipped — a missing compose file is the
        start's own error to raise, not this advisory's.
    :param repo_root: The deployment repo root; both the compose project
        directory and the home of the env chain compose is pointed at.
    :param environ: The process environment to compare against. ``None`` reads
        the live one, overlaid with the shell values the CLI's entry-time
        ``.env`` load replaced (:func:`~osprey_connectors.config.dotenv_shell_overrides`)
        — the comparison is against what the operator's shell actually
        exported, which the in-process override would otherwise have erased.
    :param provider: The detected compose provider, when the caller has probed
        for one, selecting which precedence the warning states. ``None`` names
        both.
    :return: The shadowed variable names, sorted. Empty when there is no
        divergence, no chain file, or nothing interpolated.
    :raises RuntimeError: A name declared under ``env.pinned`` is shadowed.
    """
    root = Path(repo_root).expanduser().absolute()
    _report_chain_overrides(root)

    chain = chain_files(root)
    if not chain:
        # No store to be shadowed: compose is given no --env-file at all, so the
        # process env is the only source and nothing is being overridden.
        return []

    # The values the chain resolves to, NOT the `env.pinned` declaration read
    # further down — the two are different questions about the same variables,
    # and this one is "what does the store say". A chain that resolves to
    # nothing is not an early exit: it means every name a compose file reads is
    # decided by the shell, which is exactly what a pin forbids.
    chain_values = merge_chain(root)

    if environ is None:
        from osprey_connectors.config import dotenv_shell_overrides

        process_env: Mapping[str, str] = {**os.environ, **dotenv_shell_overrides()}
    else:
        process_env = environ

    referenced = _interpolated_vars_across(compose_files, root)

    shadowed = sorted(
        name
        for name in referenced
        if name in chain_values and name in process_env and process_env[name] != chain_values[name]
    )

    # The pinned half asks a WIDER question than the advisory one, and has to:
    # an unpinned name the chain never sets is not a divergence (there is
    # nothing for the export to contradict, and the export is the only source
    # there is), while a PINNED name the chain never sets is the divergence at
    # its worst. The declaration says the chain decides that variable, so an
    # export compose interpolates is a shell deciding it instead — and with no
    # chain entry to compare against, nothing downstream would ever notice.
    # Exact agreement with the chain still clears it, as it does above.
    declared = pinned_env_keys(root)
    refused = sorted(
        name
        for name in referenced
        if name in declared and name in process_env and process_env[name] != chain_values.get(name)
    )
    advisory = [name for name in shadowed if name not in declared]
    if not advisory and not refused:
        return []

    if provider is ComposeProvider.PODMAN_COMPOSE:
        mechanics = (
            "podman-compose resolves interpolation from the env file BEFORE the calling "
            "shell, so the ENV-FILE value is the one substituted and the export you set "
            "reaches nothing."
        )
        remedy = (
            f"To change what starts: edit the chain; an export cannot reach this stack. "
            f"To stop the disagreement: unset {' '.join(advisory)}."
        )
    elif provider is ComposeProvider.DOCKER_V2:
        mechanics = (
            "Docker Compose substitutes the EXPORTED value into the compose files "
            "(--env-file is its lower-precedence source), so the stack starts on the "
            "shell's value while the chain keeps the one its volumes were initialized "
            "with."
        )
        remedy = (
            f"To start on the chain's value: unset {' '.join(advisory)}. To adopt the "
            f"exported one: edit the chain to match; a volume that already exists "
            f"keeps the credential it was created with, whichever value the container is "
            f"handed."
        )
    else:
        mechanics = (
            "The supported providers invert this: Docker Compose substitutes the EXPORTED "
            "value (--env-file is its lower-precedence source), while podman-compose reads "
            "its env file first and ignores the export. The provider was not probed for "
            "this message, so both are named rather than one guessed."
        )
        remedy = f"Either way, to leave the chain as the only source: unset {' '.join(advisory)}."

    # Everything the escape hatch still covers is reported first, so a refusal
    # below does not take the rest of the picture down with it.
    if advisory:
        _warn_fact(
            f"shell export disagrees with this deployment's env chain: {', '.join(advisory)}",
            f"exported here with a value that differs from the one the chain resolves to "
            f"({' + '.join(str(path) for path in chain)}). {mechanics} Values are never printed.",
            remedy,
        )

    if refused:
        logger.error(
            "Pinned variable shadowed by a shell export: %s\n"
            "  This deployment pins these names under env.pinned, which says the chain "
            "(%s) is their only source. %s Either way a shell is deciding, or being silently "
            "dropped by, a variable the deployment declared its own. Values are never "
            "printed.\n"
            "  To deploy: unset %s. To let a shell decide this name after all: drop it from "
            "env.pinned in the profile and re-run `osprey build`.",
            ", ".join(refused),
            " + ".join(str(path) for path in chain),
            mechanics,
            " ".join(refused),
        )
        raise RuntimeError(
            f"env chain preflight failed: {len(refused)} pinned variable(s) are shadowed by a "
            f"shell export (see report above). Unset them, or drop them from env.pinned."
        )

    return shadowed


def _declared_passthrough_names(config: Mapping[str, Any]) -> dict[str, list[str]]:
    """The host variables each service declares under ``services.<name>.env``.

    The per-service env axis: a list of host environment variable NAMES a
    service hands to its container, written by the author in either the nested
    (``services.<name>.config.env``) or the dotted
    (``config: {"services.<name>.env": [...]}``) spelling. Both spellings are
    merged into this one block during the build, so the rendered ``config.yml``
    the deploy is handed is the single merged truth — the same block
    ``templates/services/_env_axis.j2`` renders from.

    Every "declares nothing" shape answers with an empty mapping rather than
    raising: no ``services`` block, a service block that is not a mapping, an
    ``env`` value that is not a list, and non-string or empty entries inside one.
    The names are validated where the profile is parsed
    (``build_profile_schema.env_names_errors``), so a malformed value here means
    a hand-edited ``config.yml``, which is the deploy's to survive rather than
    to refuse over.

    :param config: The deployment's rendered config.
    :return: ``{VARIABLE_NAME: [service, ...]}``, services in config order, so a
        report can say which service asked for a name as well as which name.
    """
    services = config.get("services") if isinstance(config, Mapping) else None
    if not isinstance(services, Mapping):
        return {}

    declared: dict[str, list[str]] = {}
    for service, block in services.items():
        if not isinstance(block, Mapping):
            continue
        names = block.get("env")
        if isinstance(names, str) or not isinstance(names, Sequence):
            continue
        for name in names:
            if isinstance(name, str) and name:
                declared.setdefault(name, []).append(str(service))
    return declared


def _preflight_declared_env_unset(
    compose_files: list[str],
    repo_root: Path | str,
    config: Mapping[str, Any],
    *,
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """Warn when a service declares a host variable nothing on this host sets.

    ``services.<name>.env`` is a promise to hand a host variable to a container,
    and the renderer keeps it with a bare ``NAME: ${NAME}``. Deliberately bare:
    a ``:-`` default would mean inventing a value the renderer knows nothing
    about, and a ``:?`` would abort the whole compose document over one name
    that only a single service asked for (see ``_env_axis.j2``). What that
    leaves is compose substituting the EMPTY STRING — so an unset name reaches
    the container set-and-empty, not absent, and code reading it as
    ``os.environ.get(NAME, default)`` gets ``""`` rather than its default.

    That is the right runtime behaviour and a terrible thing to discover from
    inside a container. The declaration is the only evidence anyone intended the
    variable to carry something, and this is the one moment the deploy holds
    both halves — what was declared, and what this host actually has. So it says
    so, by name, here.

    **Advisory, never a refusal.** A declared name with nothing behind it is a
    perfectly ordinary state: an optional site proxy, a knob left at its
    in-container default, a variable this host does not need and the next one
    does. Refusing would make the axis unusable for exactly the optional
    passthroughs it is best at, and it would contradict the empty-when-unset
    semantics the renderer is built around. The complement — a name the
    deployment cannot run without — is what ``env.required`` is for, and
    :func:`_required_env_problems` is where that one does refuse.

    Scoped from both ends, so the report stays worth reading:

    * only names some rendered compose file actually interpolates, via
      :func:`_compose_interpolated_vars` — a service declared but not deployed
      contributes no compose document, so nothing it declares is reported;
    * only names nothing gives a value: neither this repo's env chain
      (``.env.shared`` under ``.env``) nor the process environment. The union
      rather than a precedence order, for the same reason
      :func:`_required_env_problems` takes it — the question is existence, not
      which value wins.

    An empty value counts as no value, again as in :func:`_required_env_problems`:
    ``NAME=`` in the chain and no ``NAME`` at all put the identical empty string
    in the container, so reporting one and not the other would split a single
    outcome across two answers.

    **Names only, never values** — the rule every report on this chain holds to.

    :param compose_files: The compose files this deploy will start, in ``-f``
        order. Relative entries resolve against *repo_root*. Unreadable entries
        are skipped: a missing render is the start's own error to raise.
    :param repo_root: The deployment repo root, holding the env chain.
    :param config: The deployment's rendered config, carrying the declarations.
    :param environ: The environment to check against. ``None`` reads the live
        one overlaid with the shell values the CLI's entry-time ``.env`` load
        replaced, matching what the stack is actually started with.
    :return: The declared-but-unset names, sorted. Empty when nothing is
        declared, nothing is interpolated, or everything declared has a value.
    """
    declared = _declared_passthrough_names(config)
    if not declared:
        return []

    root = Path(repo_root).expanduser().absolute()
    referenced = _interpolated_vars_across(compose_files, root)
    if not referenced:
        return []

    if environ is None:
        from osprey_connectors.config import dotenv_shell_overrides

        process_env: Mapping[str, str] = {**os.environ, **dotenv_shell_overrides()}
    else:
        process_env = environ

    chain = merge_chain(root)
    unset = sorted(
        name
        for name in declared
        if name in referenced
        and not (chain.get(name) or "").strip()
        and not (process_env.get(name) or "").strip()
    )
    if not unset:
        return []

    asked_by = "; ".join(f"{name} -> {', '.join(declared[name])}" for name in unset)
    _warn_fact(
        f"declared for passthrough, but unset on this host: {', '.join(unset)}",
        "A service's `env:` list names host variables it hands to its container "
        f"({asked_by}). Nothing sets these here: not .env, not .env.shared, not the "
        "environment. So compose substitutes the EMPTY STRING, and each container "
        "starts with the variable set and empty rather than absent. Values are "
        "never printed.",
        "Set them in .env at the repo root if the containers are meant to receive "
        "something, or drop them from the service's `env:` list in the build profile "
        "and re-run `osprey build` if they are not.",
    )
    return unset


def _check_shared_disk_preflight(config: dict) -> None:
    """Abort before any compose invocation if a configured shared-disk host path is missing.

    A container that bind-mounts a host path that doesn't exist still starts,
    then fails only at first read/write with an obscure in-container error.
    Checking on the host, before ``compose`` ever runs, turns that into an
    immediate, actionable deploy-time error instead of a confusing runtime one.

    Skipped entirely when ``modules.shared_disk`` is absent/disabled, or when
    ``host_path`` isn't configured — there's nothing to check in either case.

    :param config: Raw deploy config.
    :raises RuntimeError: if ``modules.shared_disk.enabled`` is set and
        ``host_path`` is configured but does not exist (or isn't a directory)
        on this host.
    """
    shared_disk = (config.get("modules") or {}).get("shared_disk") or {}
    if not shared_disk.get("enabled"):
        return

    host_path = shared_disk.get("host_path")
    if not host_path:
        return

    if not Path(host_path).is_dir():
        raise RuntimeError(
            f"modules.shared_disk.host_path does not exist on this server: {host_path}\n"
            "Mount the filesystem (check /etc/fstab) or correct modules.shared_disk.host_path."
        )


#: Podman networking backend the Bluesky stack requires.  The legacy ``cni``
#: backend ships no aardvark-dns, and without it a dual-homed container gets
#: only its *first* network's dnsmasq in ``resolv.conf``.
_REQUIRED_PODMAN_NETWORK_BACKEND = "netavark"

#: Cap on the ``podman info`` probe below.  Short on purpose: the answer is
#: local configuration, and a probe that hangs must not become the reason a
#: deploy stalls -- see :func:`_podman_network_backend` on why it stays silent.
_NETWORK_BACKEND_PROBE_TIMEOUT_SECONDS = 10.0


def _podman_network_backend(runtime: str) -> str | None:
    """Report the host's podman network backend, or ``None`` if it can't be read.

    Deliberately total: every failure mode -- a runtime that isn't podman, a
    podman too old to carry ``.Host.NetworkBackend``, a probe that errors or
    times out -- collapses to ``None``, which the caller reads as "no opinion"
    and lets the deploy through. The check below exists to explain one specific
    broken host; a preflight that refused because it could not interrogate the
    host would be causing the outage it exists to prevent.

    :param runtime: The resolved container runtime (``docker`` or ``podman``).
    :returns: The lowercased backend name (e.g. ``netavark``, ``cni``), or
        ``None`` when this host has no answer to give.
    """
    if runtime != "podman":
        return None

    try:
        completed = subprocess.run(
            [runtime, "info", "--format", "{{.Host.NetworkBackend}}"],
            capture_output=True,
            text=True,
            timeout=_NETWORK_BACKEND_PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if completed.returncode != 0:
        return None

    backend = completed.stdout.strip().lower()
    # An older podman renders the missing field as `<no value>` rather than
    # failing, so an empty-or-templated answer is the same "no opinion" as a
    # probe that never ran.
    if not backend or backend.startswith("<"):
        return None
    return backend


#: The deployed services whose stacks need container-name DNS across two
#: networks: each dual-homes one container onto an ``internal: true`` network
#: that holds the Redis it must resolve. Mapped to that stack's name, the
#: dual-homed container and the name it resolves, for the refusal to cite.
_INTERNAL_NETWORK_STACKS: dict[str, tuple[str, str, str]] = {
    "bluesky": ("Bluesky stack", "bluesky-queueserver", "bluesky-redis"),
    "optimizer": ("optimizer", "optimizer", "optimizer-redis"),
}


def _preflight_internal_network_backend(config: dict) -> None:
    """Refuse a deploy that needs cross-network DNS on a podman ``cni`` host.

    The bundled Bluesky and optimizer templates each put a Redis on an
    ``internal: true`` network and dual-home the container that uses it. On
    rootless podman with the legacy ``cni`` backend there is no aardvark-dns, so
    a dual-homed container receives only its first network's resolver and can
    never resolve its Redis. It goes unhealthy, and ``osprey up`` aborts -- the
    whole deployment is down, on a DNS fact that is invisible from anything
    osprey prints.

    Refusing here turns that into one line naming the host setting to change.
    Nothing is started when it fires, so the host is left exactly as it was.

    Skipped unless one of :data:`_INTERNAL_NETWORK_STACKS` is deployed: the
    failure is specific to the multi-network shape those services bring, and
    every other stack in this project runs fine on ``cni``.

    :param config: Raw deploy config (``deployed_services`` membership).
    :raises RuntimeError: such a stack is deployed on a podman host whose
        network backend is ``cni``.
    """
    services = {str(s) for s in (config.get("deployed_services") or [])}
    stacks = [stack for name, stack in _INTERNAL_NETWORK_STACKS.items() if name in services]
    if not stacks:
        return

    try:
        runtime = get_runtime_command(config)[0]
    except RuntimeError:
        # No usable runtime at all. verify_runtime_is_running says that far
        # better than a networking preflight can; don't pre-empt it.
        return

    backend = _podman_network_backend(runtime)
    if backend is None or backend == _REQUIRED_PODMAN_NETWORK_BACKEND:
        return

    names = " and the ".join(label for label, _, _ in stacks)
    symptoms = "; ".join(f"{container} cannot resolve {peer}" for _, container, peer in stacks)

    if backend != "cni":
        # A backend nobody here has seen. Say so rather than refuse: the known
        # break is cni's missing aardvark-dns, and guessing that some future
        # backend shares it would block a deploy on no evidence.
        _warn_fact(
            f"Unrecognised podman network backend: {backend}",
            f"The bundled {names} needs container-name DNS across two networks, "
            f"which this project has only verified on {_REQUIRED_PODMAN_NETWORK_BACKEND}. "
            "If a container comes up unhealthy, check first whether it resolves its "
            f"Redis ({symptoms}).",
            None,
        )
        return

    raise RuntimeError(
        f"The {names} requires podman's netavark network backend; this host is "
        "using the legacy cni backend.\n"
        f"Without aardvark-dns a dual-homed container cannot resolve its Redis "
        f"({symptoms}), so it never becomes healthy and the deploy aborts.\n"
        "Switch the host over by setting the following in containers.conf "
        "(/etc/containers/containers.conf, or ~/.config/containers/containers.conf for "
        "a rootless deployment), installing aardvark-dns, then re-running osprey up:\n"
        "\n"
        "    [network]\n"
        '    network_backend = "netavark"\n'
        "\n"
        "Existing podman networks must be recreated after the switch "
        "(podman system reset, or podman network rm for the project's own networks)."
    )


def _preflight_buildkit(config: dict) -> None:
    """Refuse a docker image build this host cannot parse, before anything is built.

    See :func:`~osprey.deployment.runtime_helper.buildkit_missing` for what is
    asked and why podman is exempt. A refusal rather than an advisory: unlike
    the provider pairing below, a Docker without BuildKit fails every build of
    every service image, so there is no host on which carrying on helps.

    A host that runs prebuilt images builds nothing, so it is never asked.

    Total on a host with no usable runtime, like its sibling below:
    ``verify_runtime_is_running`` owns that refusal.

    The environment is the one the build itself runs with -- the process
    environment with the shell values the entry-time ``.env`` load replaced put
    back -- so a ``DOCKER_BUILDKIT`` the build would see is the one read here.

    :param config: Raw deploy config, for the runtime and the prebuilt switch.
    :raises RuntimeError: Docker would build these images with the legacy builder.
    """
    if _resolve_prebuilt_images(config):
        return

    try:
        runtime = get_runtime_command(config)[0]
    except RuntimeError:
        return

    from osprey_connectors.config import dotenv_shell_overrides

    refusal = buildkit_missing(runtime, {**os.environ, **dotenv_shell_overrides()})
    if refusal is not None:
        raise RuntimeError(refusal)


def _preflight_podman_compose_provider(config: dict, provider: ComposeProvider) -> None:
    """Name the podman + Docker-Compose-v2 registry break before anything is built.

    Purely advisory, and silent on every host but that one pairing. See
    :func:`~osprey.deployment.runtime_helper.podman_compose_provider_advisory`
    for why this warns rather than refuses, and why a probe would have to build
    an image to be sure.

    Placed with the other preflights so the operator reads it in the second
    before a build starts rather than in the minutes after one fails. The
    failure it describes is also translated in place, if it happens, by
    :func:`~osprey.deployment.runtime_helper.diagnose_build_failure`.

    Takes the provider the caller already resolved rather than probing for it.
    That is not just thrift: this note asks the HOST a question, so it must sit
    below every refusal that reads only this deployment's own files -- a deploy
    about to abort on a drifted env chain or a machine-minted pin should not
    first start a provider process to be told something it will never use. Both
    names it does read are the ones bound in THIS module, the seam the lifecycle
    tests patch, so it adds no bare subprocess to a site that forbids them.

    Total, like :func:`_podman_network_backend`: a host with no usable runtime
    gets no advisory. That failure is not this note's to report --
    ``verify_runtime_is_running`` says it far better, and pre-empting it with a
    provider aside would bury the refusal that actually stops the deploy.

    :param config: Raw deploy config, for the runtime it may pin.
    :param provider: The compose provider the start sequence already detected.
    """
    try:
        runtime = get_runtime_command(config)[0]
    except RuntimeError:
        return

    advisory = podman_compose_provider_advisory(runtime, provider)
    if advisory is None:
        return

    _warn_fact(
        "podman's compose provider is Docker Compose v2, not podman-compose",
        advisory,
        PODMAN_COMPOSE_PROVIDER_REMEDY,
    )


def _web_terminals_enabled(config: dict) -> bool:
    """True if ``modules.web_terminals.enabled`` is set on ``config``.

    Same read as :func:`osprey.deployment.web_terminals.lint.lint_web_terminals`'s
    own enabled-gate — the one place ``_start_stack`` decides whether a
    web-terminal reconcile is part of this deploy. Coerces a present-but-null
    ``modules`` or ``modules.web_terminals`` stanza (e.g. a bare ``web_terminals:``
    key in YAML, which parses to ``None``) to an empty dict rather than letting
    ``.get`` on ``None`` raise ``AttributeError`` — mirroring lint's own
    ``_as_dict`` coercion, which treats that same null stanza as disabled.
    """
    modules = config.get("modules") or {}
    web_terminals = modules.get("web_terminals") or {}
    return bool(web_terminals.get("enabled"))


def _report_port_conflicts(conflicts):
    """Render the host-port conflict report as the CLI's one failure shape.

    :func:`~osprey.deployment.host_ports.format_conflict_report` already writes
    the three parts a failure has, in the order :func:`osprey.cli.output.fail`
    wants them: its first line is what failed, its last is the one thing to do
    about it, and every line between is why. Splitting it there is what lets the
    report keep its own wording while wearing the ``✗``/``→`` shape every other
    refusal wears. Blank spacer lines are dropped -- the indent under the summary
    is what makes the body subordinate, so the spacers have nothing left to do.

    The report goes to stderr, because :func:`~osprey.cli.output.fail` always
    does: a caller piping stdout somewhere keeps its failures on the terminal.
    The record moves to the INFO family with it. An ``ERROR`` record renders
    through the altitude gate, so keeping one would print the whole report a
    second time underneath the block above it; the failure itself still reaches
    the caller as the :class:`RuntimeError` raised next to this call.

    :param conflicts: Conflicts from
        :func:`~osprey.deployment.host_ports.find_port_conflicts`
    """
    report = format_conflict_report(conflicts)
    summary, *rest = report.splitlines()
    remedy = rest.pop() if rest else None
    output.fail(summary, "\n".join(line for line in rest if line.strip()) or None, remedy)
    logger.key_info(report)


def _ownership_probe(
    config: dict | None, *, runtime: str | None = None, project: str | None = None
) -> Any:
    """The runtime seam the foreign-checkout check reads the host through.

    Imported here, not at module scope: :mod:`osprey.deployment.reset` imports
    THIS module, so a top-level import would close a cycle. ``subprocess.run``
    is resolved at call time so the probe runs whatever this module runs.

    Args:
        config: The as-built config, or ``None`` when the build holds none.
        runtime: The runtime to ask; the configured one when not given.
        project: The compose project to pin in the runtime's environment;
            the config's when not given.
    """
    from osprey.deployment.reset import RuntimeProbe

    return RuntimeProbe(
        runtime or get_runtime_command(config)[0],
        env=runtime_env(config, dict(os.environ), project=project),
        run=subprocess.run,
    )


def _own_name_recipe(project: str) -> str:
    """The second way out of a foreign-checkout refusal: give this copy a name of its own.

    An overlay that only this host selects renames the instance without
    touching the tracked profile, so the other copy keeps its name and its data.
    """
    from osprey.cli.variant_selection import (
        VARIANT_DIRNAME,
        VARIANT_SETTING_FILENAME,
        VARIANT_SETTING_KEY,
    )

    overlay = f"{VARIANT_DIRNAME}/scratch.yml:"
    setting = f"{VARIANT_SETTING_FILENAME}:"
    width = max(len(overlay), len(setting)) + 2
    return (
        "give this copy its own name:\n"
        f"       {overlay:<{width}}project_name: {project}-scratch\n"
        f"       {setting:<{width}}{VARIANT_SETTING_KEY}=scratch\n"
        "     then `osprey build` and start again."
    )


def _refuse_foreign_checkout(config: dict, repo_root: Path | str) -> None:
    """Refuse to start while another copy of this repo holds the project name.

    Two checkouts that declare one ``project_name`` are one compose project:
    starting the second recreates the first's containers as its own, over the
    same volumes. Containers carry the checkout identity that tells them apart
    (:func:`~osprey.deployment.container_ownership.host_claim`); an unlabelled
    container of this project counts as ours, so a deployment that predates the
    label starts as it always did.

    Read-only, and best-effort in one direction only: a runtime that cannot be
    asked is not a refusal, since every later step meets the same runtime and
    reports it in its own words.

    Args:
        config: The as-built config of the deployment about to start.
        repo_root: The checkout the start runs from.

    Raises:
        ForeignCheckoutError: When another checkout's containers hold the name.
    """
    from osprey.deployment.container_ownership import START_REFUSAL, host_claim

    project = resolve_project_name(config)
    try:
        claim = host_claim(project, repo_identity(Path(repo_root)), probe=_ownership_probe(config))
    except Exception as exc:  # an unanswerable runtime is reported by the start itself
        logger.debug("Skipped the other-checkout check: %s", exc)
        return
    if claim.held_elsewhere:
        # A copy that is gone from this host leaves containers to remove, not a
        # name to share: renaming this copy would strand the volumes it means
        # to keep, so the rename is offered only while the other copy exists.
        rename = None if claim.other_copy_gone else _own_name_recipe(project)
        raise claim.refusal(START_REFUSAL, extra_remedy=rename)


def _refuse_stop_over_another_copy(
    config: dict | None, repo_root: Path, *, runtime: str, project: str
) -> None:
    """Refuse to stop *project* while another copy of this repo holds it.

    The stop's counterpart of :func:`_refuse_foreign_checkout`, and unlike it
    fails closed: a stop that proceeds without an answer is the stop this check
    exists to prevent.

    Raises:
        ForeignCheckoutError: When another checkout's containers hold the name.
        RuntimeError: When the runtime cannot list the project's containers.
    """
    from osprey.deployment.container_ownership import DOWN_REFUSAL, host_claim

    probe = _ownership_probe(config, runtime=runtime, project=project)
    try:
        claim = host_claim(project, repo_identity(repo_root), probe=probe)
    except (RuntimeError, OSError) as exc:
        raise RuntimeError(
            f"Could not check which copy of this repo holds project {project}: {exc}"
        ) from exc
    if claim.held_elsewhere:
        raise claim.refusal(DOWN_REFUSAL)


def _reconcile_orphan_terminals(config):
    """Remove this deployment's terminal containers whose user left the roster.

    The web slice's ``--remove-orphans`` (see
    :func:`osprey.deployment.web_terminals.lifecycle.remove_orphan_terminals`
    for why compose's own flag cannot do it here). One line per container
    removed, so the deploy log says what happened to the old terminal; nothing
    printed when the roster owns every terminal it finds. Volumes are never
    touched — that stays ``osprey users prune``'s decision.

    :param config: Loaded configuration dictionary
    :type config: dict
    """
    for user, container in sorted(remove_orphan_terminals(config).items()):
        _report_fact(
            f"removed web terminal container '{container}': "
            f"user '{user}' is no longer on the roster"
        )


def _preflight_host_ports(config, compose_files):
    """Abort the deploy if a published host port is already taken.

    Parses the published bindings out of the rendered compose files and checks
    them, together with the ports derived for host-network services and for
    every web-terminal roster index, for intra-deploy duplicates and external
    listeners (see :mod:`osprey.deployment.host_ports`). On any conflict the report is printed
    in the CLI's one failure shape and a :class:`RuntimeError` is raised so the
    caller aborts before running a single container-touching command. A pass
    records the host-network ports this start binds, for the next start's check.

    :param config: Loaded configuration dictionary
    :type config: dict
    :param compose_files: Rendered compose file paths for this deploy
    :type compose_files: list[str]
    :raises RuntimeError: If any host-port conflict is found
    """
    root = Path(resolve_repo_root(config))
    bindings = parse_host_port_bindings(compose_files)
    conflicts = find_port_conflicts(
        bindings,
        resolve_project_name(config),
        config,
        last_host_ports=read_host_network_ports(root),
    )
    if not conflicts:
        write_host_network_ports(root, host_network_ports(config))
        return
    _report_port_conflicts(conflicts)
    raise RuntimeError(
        f"host port preflight failed: {len(conflicts)} "
        f"conflict{'' if len(conflicts) == 1 else 's'} (see report above)"
    )


# ---------------------------------------------------------------------------
# Staged archiver bring-up
# ---------------------------------------------------------------------------

# The archiver's two compose service keys. The store's key and its
# deployed_services name are the same word; the recorder's are NOT — config and
# deployed_services call it ``archiver_recorder`` (the directory under
# ``services/``), while its compose service key is hyphenated. Getting that
# wrong turns the quiesce below into a "no such service" error, so both spellings
# are named here rather than being spelled inline at each use.
_ARCHIVER_STORE_SERVICE = "mongodb"
_ARCHIVER_RECORDER_SERVICE = "archiver-recorder"
_ARCHIVER_RECORDER_DEPLOY_NAME = "archiver_recorder"

# The install target every archiver error names. pymongo is a core dependency,
# so a deploy that hits the seeder without it is running from an incomplete
# environment -- which is worth saying plainly rather than surfacing a bare
# ImportError, or pointing at an extra that no longer exists.
_ARCHIVER_INSTALL_TARGET = "osprey-framework"

# How long the staged store gets to start answering before the deploy gives up.
# Generous because the very first start of a fresh volume creates the admin user
# and preallocates WiredTiger's journal before mongod accepts a connection —
# which is exactly what the compose healthcheck's own ``start_period`` covers.
_ARCHIVER_HEALTH_TIMEOUT_S = 180.0
_ARCHIVER_HEALTH_POLL_S = 2.0

# MongoDB's AuthenticationFailed error code.
_MONGO_AUTHENTICATION_FAILED = 18

# How long an authentication refusal is read as "the store is still creating its
# root user" rather than "this password is wrong".
#
# Three numbers have to stay in this order, and the ordering IS the design:
#
#   15 s   the mongodb compose template's healthcheck ``start_period`` — mongod's
#          own declared allowance for initializing a fresh volume
#   45 s   this grace window
#  180 s   _ARCHIVER_HEALTH_TIMEOUT_S, the full reachability budget
#
# Below the start_period, a fresh volume's normal initialization would be called
# a wrong password and abort the first deploy of every new project. Above the
# reachability budget, the grace would never expire and a genuinely stale volume
# would burn the whole budget for a diagnosis available in seconds. Move the
# healthcheck's start_period and this has to move with it.
_ARCHIVER_AUTH_GRACE_S = 45.0

# Minimum gap between progress lines. Generating the history writes thousands of
# chunks; reporting each one would bury the deploy log, and reporting none would
# leave a multi-minute step looking like a hang.
_ARCHIVER_PROGRESS_INTERVAL_S = 15.0


def _archiver_store_deployed(config: dict) -> bool:
    """True when this deploy runs the archiver store itself.

    Membership in ``deployed_services`` is the gate for every archiver step
    below: a project that reads a store someone *else* runs (an attached
    facility project, which sets ``va_archiver.host``) must never have its
    history seeded or reseeded by a local deploy.

    A deployment that states it keeps no history (``archiver.type:
    no_archiver``) has no archiver store: a ``mongodb`` service it deploys is
    there for another database, and is started with the stack and never seeded.
    """
    return bool(archiver_store_deployed(config))


def _preflight_archiver_pymongo(config: dict) -> None:
    """Abort a store-deploying run that cannot talk to the store it deploys.

    pymongo is a core dependency, but an environment can still be missing it —
    a partial install, a stale venv — and without it this process cannot read
    the store's seed manifest, which is how a start decides whether the store
    needs seeding. The only place that would otherwise become visible is after
    the store container is already up. Checking here, beside the token mint,
    turns that into an immediate error naming the install.

    The reason names ``sys.executable`` rather than only the package, because
    the environment is the whole confusion: see
    :class:`~osprey.deployment.errors.ArchiverClientMissingError`.

    :param config: Raw deploy config.
    :raises ArchiverClientMissingError: if the store is deployed and pymongo is
        absent from the interpreter running this process.
    """
    if not _archiver_store_deployed(config):
        return
    try:
        import pymongo  # noqa: F401
    except ImportError as exc:
        raise ArchiverClientMissingError(
            reason=(
                "This project deploys the archiver store (services.mongodb), and "
                "OSPREY reads the store's seed manifest from this process — "
                f"{sys.executable} — not from the project's build/.venv and not "
                "in the project image. pymongo is not importable there. A "
                "`dependencies:` entry in the build profile installs it into "
                "those, not into this interpreter."
            ),
            remedy=(
                "Reinstall osprey where the CLI runs:\n"
                f"    pip install --upgrade {_ARCHIVER_INSTALL_TARGET}"
            ),
        ) from exc


def _archive_seed_state(
    config: dict, project_dir: Path
) -> tuple[list[str], list[str], float | None]:
    """What generating the history is decided and requested from, read without a model.

    The channel set is the render's simulator view's, the same view the Virtual
    Accelerator serves, so the generated history covers precisely the channels the
    live half serves; it is the set the archive composite archives, read here
    from the view alone. The active set and apply time are the ones the scenario
    state file records. That file lives outside the render the archive job
    reads, so they are resolved here and stated in the job's request.

    A render with no simulator view is a refusal: a seed of a namespace the
    deployment does not serve is indistinguishable, in the archive, from
    history.

    :returns: The archived channel addresses, sorted; the active scenario
        names; and the apply time in epoch seconds, ``None`` when no set was ever
        activated.
    :raises RuntimeError: The render carries no simulator view.
    :raises ViewSchemaError: The render's view is from an older build.
    """
    from osprey.simulation.apply import persisted_apply_time
    from osprey.simulation.targets import HISTORY_TARGET, target_state_dir
    from osprey_connectors.simulation.state import read_active_state
    from osprey_connectors.simulation.view import BEHAVIOURS_FILE, SimulatorView

    view = SimulatorView.find(project_dir)
    if view is None:
        raise RuntimeError(
            "The archive has no channel set to generate history for: no simulator view in "
            f"{SimulatorView.path_for_project(project_dir)}. "
            "Run `osprey build`; no channel is ever invented."
        )
    names, _ = read_active_state(target_state_dir(config, project_dir, HISTORY_TARGET))
    applied_at = persisted_apply_time(config, project_dir)
    # The archive composite leaves out a channel whose behaviour states `counts`:
    # the posts it counts are of the running simulation, not of its history.
    seeds = view.document(BEHAVIOURS_FILE)["behaviours"]
    addresses = sorted(
        address for address in view.channels() if "counts" not in (seeds.get(address) or {})
    )
    return addresses, list(names), None if applied_at is None else applied_at.timestamp()


def _va_image_build_services(
    compose_files: Sequence[str | Path], repo_root: Path | str, env: Mapping[str, str]
) -> dict[str, tuple[str, str]]:
    """The compose services whose build produces the image the archive job runs.

    The job runs the image ``OSPREY_VA_IMAGE`` names, or the rendered default
    of the virtual accelerator's own ``image:`` line. A service builds that
    image when its line reads the same variable, it carries a ``build:`` block
    and no override holds it out of the build
    (:func:`_compose_build_selection`).

    :returns: Each such service with the image its build tags and the compose
        file that defines it, in ``-f`` then document order.
    """
    root = Path(repo_root)
    selection = _compose_build_selection(compose_files, root, env)
    builders: dict[str, tuple[str, str]] = {}
    for compose_file in compose_files:
        path = Path(compose_file)
        services = rendered_compose_services(path if path.is_absolute() else root / path)
        for name, service in (services or {}).items():
            line = service.get("image") if isinstance(service, Mapping) else None
            match = _IMAGE_OVERRIDE_LINE.fullmatch(line) if isinstance(line, str) else None
            if (
                match is not None
                and match["name"] == _VA_IMAGE_VAR
                and str(name) in selection.build
            ):
                builders.setdefault(str(name), (match["default"], str(compose_file)))
    return builders


class _DeployArchiveJob:
    """The archive job of one deployment, as a start or a host verb runs it.

    Called with a request, it returns the job's result
    (:func:`~osprey.deployment.archive_job.run_archive_job`). What an
    operation needs decides its invocation: the plots run over the job's own
    compose file and need nothing of the deployment running; the seed and the
    rewrite run over the deployment's files too, on the store's network.

    The job depends on the virtual accelerator's image and on nothing else, so
    the first run makes sure the host holds that image, by the rule a start's
    own build follows: ``--dev`` builds it, because the image has to carry the
    wheel just baked, and anything else builds it only when the host does not
    hold it, as compose's build-on-up would. A deployment that runs a virtual
    accelerator container has compose build it from the context its render
    staged; one that runs none has the same recipe built outside compose
    (:func:`~osprey.deployment.engine_image.build_va_image`). A host whose
    images arrive prebuilt builds nothing, and neither does a deployment whose
    ``OSPREY_VA_IMAGE`` names another image, or one that declares engine
    packages and runs no container: ``osprey build`` made that image.
    """

    def __init__(
        self,
        config: dict,
        compose_files: Sequence[str],
        job_file: str,
        env: Mapping[str, str],
        project_dir: Path,
        provider: ComposeProvider | None,
        dev_mode: bool = False,
    ) -> None:
        self._dev_mode = dev_mode
        self._config = config
        self._compose_files = list(compose_files)
        self._env = env
        self._project_dir = project_dir
        self._job_file = job_file
        self._provider = provider
        self._run_env = runtime_env(config, {**env, **compose_provider_env(provider, project_dir)})
        self._image_ready = False

    def _base_cmd(self, files: Sequence[str]) -> list[str]:
        """The compose argv base over *files*.

        Resolved at each run rather than when the start begins: building it
        writes the provider-shaped files an invocation reads, which a start
        that never runs the job has no use for.
        """
        env_file_args = (
            _env_file_args(self._project_dir, self._provider)
            if (self._project_dir / COMPOSE_ENV_FILENAME).exists()
            else []
        )
        return compose_base_cmd(
            get_runtime_command(self._config),
            files,
            self._project_dir,
            env_file_args,
            self._provider,
        )

    def __call__(
        self,
        request: Mapping[str, Any],
        *,
        on_progress: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        from osprey.deployment.archive_job import (
            ArchiveJobInvocation,
            needs_store,
            run_archive_job,
        )

        self.ensure_image()
        files = [*self._compose_files, self._job_file] if needs_store(request) else [self._job_file]
        invocation = ArchiveJobInvocation(
            tuple(self._base_cmd(files)), self._run_env, self._project_dir
        )
        return run_archive_job(invocation, request, on_progress=on_progress)

    def ensure_image(self) -> None:
        """Make sure the host holds the image the job runs, once per job.

        Every run does this first. A caller that has something to undo around a
        run calls it ahead of that, so a build that fails has disturbed nothing.
        """
        if self._image_ready:
            return
        self._build_image()
        # Only once the build has gone through: a run that could not build
        # leaves the next run to try again.
        self._image_ready = True

    def _build_image(self) -> None:
        """Build the image the job runs, when this deployment is the one that builds it."""
        from osprey.deployment.engine_image import ENGINE_RECORD_FILE, build_va_image

        if _resolve_prebuilt_images(self._config):
            return
        root = self._project_dir
        services = rendered_compose_services(root / self._job_file) or {}
        lines = [
            service.get("image") for service in services.values() if isinstance(service, Mapping)
        ]
        match = next(
            (
                m
                for line in lines
                if isinstance(line, str) and (m := _IMAGE_OVERRIDE_LINE.fullmatch(line))
            ),
            None,
        )
        if match is None or match["name"] != _VA_IMAGE_VAR:
            return
        image = match["default"]
        named = self._env.get(_VA_IMAGE_VAR) or merge_chain(root).get(_VA_IMAGE_VAR) or ""
        if named and named != image:
            return
        runtime = get_runtime_command(self._config)[0]
        if not self._dev_mode and get_image_id(runtime, image, self._run_env) is not None:
            return

        builders = {
            service: defined_in
            for service, (built, defined_in) in _va_image_build_services(
                self._compose_files, root, self._env
            ).items()
            if built == image
        }
        if not builders:
            # No container of this deployment builds the image. One that
            # declares engine packages had `osprey build` make it.
            if (root / BUILD_DIRNAME / ENGINE_RECORD_FILE).exists():
                return
            build_va_image(root, self._config, dev_mode=self._dev_mode)
            _report_step("virtual accelerator image built for the archive job")
            return

        # Over the files that define the builders alone: the build reads their
        # context and args, and nothing of the rest of the deployment has to
        # be in a state compose accepts.
        build_files = list(dict.fromkeys(builders.values()))
        build_cmd = self._base_cmd(build_files) + ["build", *builders]
        logger.debug(f"Running command:\n    {' '.join(build_cmd)}")
        # The context holds the site CA only while a build reads it; a start
        # stages it again ahead of its own builds.
        stage_service_site_ca(self._config, self._compose_files, root)
        try:
            with (report := compose_build_step_reporter()):
                run_image_build(
                    build_cmd,
                    functools.partial(
                        run_captured,
                        env=self._run_env,
                        spool_name="compose-build-archive-job",
                        repo_root=root,
                        on_line=report,
                    ),
                )
        finally:
            clear_staged_service_site_ca(self._compose_files, root)
        _report_step("virtual accelerator image built for the archive job")


def _deploy_archive_job(
    config: dict,
    compose_files: Sequence[str],
    env: Mapping[str, str],
    project_dir: Path,
    provider: ComposeProvider | None,
    dev_mode: bool = False,
) -> _DeployArchiveJob | None:
    """The archive job of this start, or ``None`` when its render holds none.

    :param config: Raw deploy config.
    :param compose_files: The compose files this start hands to compose.
    :param env: The environment the start hands compose.
    :param project_dir: The deployment repo root.
    :param provider: The compose provider this start resolved.
    :param dev_mode: Whether ``--dev`` was passed.
    """
    from osprey.deployment.archive_job import archive_job_compose_file

    job_file = archive_job_compose_file(config, project_dir)
    if job_file is None:
        return None
    return _DeployArchiveJob(
        config, compose_files, job_file, env, project_dir, provider, dev_mode=dev_mode
    )


def _with_archive_job_file(
    config: Mapping[str, Any], compose_files: Sequence[str], repo_root: Path | str
) -> list[str]:
    """``compose_files`` and, when the render holds one, the archive job's own file."""
    from osprey.deployment.archive_job import archive_job_compose_file

    job_file = archive_job_compose_file(config, repo_root)
    return [*compose_files, *([job_file] if job_file else [])]


def project_archive_job(project_dir: Path | str, config: Mapping[str, Any]) -> _DeployArchiveJob:
    """The archive job of a built project, started through its own compose invocation.

    For a verb that holds only a deployment's repo root and its as-built
    config, ``osprey sim apply`` among them. The invocation is built from what
    the build left in ``build/``, shaped for the compose provider of the runtime
    the config names, exactly as a start's is. The image is built only when the
    host does not hold it; a start is what bakes a ``--dev`` wheel into it.

    :param project_dir: The deployment repo root.
    :param config: The deployment's as-built config.
    :returns: The job: called with a request, it returns the job's result.
    :raises ArchiveJobError: The render holds no archive job.
    """
    from osprey.deployment.archive_job import ArchiveJobError, archive_job_compose_file

    root = Path(project_dir)
    config = dict(config)
    job_file = archive_job_compose_file(config, root)
    if job_file is None:
        raise ArchiveJobError(
            f"The render in {root / BUILD_DIRNAME} holds no archive job. The job does the "
            "work that takes the machine's model, in the virtual accelerator's image, and "
            "`osprey build` renders it wherever a deployment has work for it: a store it "
            "runs, or a session history that declares a plot.\n"
            "Run `osprey build`, then `osprey up`, in the deployment that runs the store."
        )
    return _DeployArchiveJob(
        config,
        as_built_compose_files(config, root),
        job_file,
        dict(os.environ),
        root,
        _compose_provider(config),
    )


def _reapply_active_scenarios(
    config: dict, project_dir: Path, archive_job: _DeployArchiveJob
) -> None:
    """Re-apply the active scenario set onto a freshly rebuilt base.

    A reseed rewrites the whole base series, which erases the event windows the
    active scenarios had written into it. Without this the deployment would come
    back up claiming a fault is active while its history showed a clean machine —
    precisely the divergence the stored archiver exists to remove.

    The set is the one the scenario state file records, re-applied at the apply time
    it records. A render with no simulator view has no scenarios to re-apply.

    The base was just rebuilt here, so only the set's event windows are
    rewritten onto it. The logbook and the past sessions are deliberately left
    alone: a knob change rebuilds the archive, not the narrative, and purging
    ARIEL's entries here would destroy history this deploy was never asked to
    touch.

    A failure here is not recoverable by retrying the deploy, and the error says
    so. By this point the seeder has written the manifest, so the next
    ``osprey up`` reads MATCH, skips the reseed, and skips this step with it —
    leaving a clean base under a faulted machine permanently. The manifest is
    deliberately NOT deleted to force a retry: that would throw away a
    multi-minute seed to redo work that succeeded. The one step that failed is
    the one the operator is told to re-run.

    :param archive_job: This start's archive job, which rewrites the windows.
    :raises RuntimeError: if the re-apply fails, naming the command that fixes it.
    """
    from osprey.simulation.apply import (
        apply_scenarios,
        persisted_apply_time,
        view_scenarios,
    )
    from osprey.simulation.targets import HISTORY_TARGET, target_state_dir
    from osprey_connectors.simulation.state import read_active_state, resolve_active_scenarios

    if view_scenarios(project_dir) is None:
        logger.debug("No simulator view in this project; no scenarios to re-apply after the reseed")
        return

    names = resolve_active_scenarios(
        read_active_state(target_state_dir(config, project_dir, HISTORY_TARGET))[0]
    )
    # The apply time the running world is already on: a new one here would slide
    # the live VA's events, the logbook and the archive's windows to a T0 nobody
    # asked for, as a side effect of a deploy meant to rebuild only the store.
    applied_at = persisted_apply_time(config, project_dir)
    try:
        result = apply_scenarios(
            project_dir,
            names,
            seed_logbook=False,
            seed_sessions=False,
            rebuild=False,
            now=applied_at,
            store_deadline_s=_ARIEL_STORE_DEADLINE_S,
            archive_job=archive_job,
        )
    except Exception as exc:
        # `nominal` leads the set and is implicit, so the recovery command names
        # the faults — which is what the operator activated and what `sim apply`
        # expects back.
        nominal, *faults = names
        faults = faults or [nominal]
        raise RuntimeError(
            "The base series was rebuilt but the active scenarios could not be "
            "re-applied, so the archive currently shows a clean machine while the "
            f"simulation runs {list(names)!r}.\n"
            f"Re-run `osprey sim apply {' '.join(faults)}` from {project_dir} to put the "
            f"event windows back. Cause: {exc}"
        ) from exc
    # The reseed's closing line. The archive rewrite that ran inside
    # `apply_scenarios` has no step of its own, so its counts ride here rather
    # than on a second line -- but only when there was a rewrite to report: a
    # `None` archiver means it never ran, and a `skipped` one already says so
    # in words the reseed has no room for.
    step = f"scenarios re-applied: {', '.join(result.active)}"
    archiver = result.archiver
    if archiver is not None and not archiver.skipped:
        step += f" ({archiver.describe()})"
    _report_step(step)


def _wait_for_archiver_store(
    collection, deadline: float, store_hint: str = "the archiver store"
) -> None:
    """Block until the staged store answers, or fail with what it was asked.

    The compose healthcheck already gates the recorder on the same condition;
    this is the host side of it, and it probes with the password the archive job
    is about to be handed — so an authentication failure surfaces here, with the
    variable named, rather than as an unexplained seeding error.

    :param collection: The archive collection, for its client.
    :param deadline: :func:`time.monotonic` instant to give up at.
    :param store_hint: How to name this store in an error — who is connecting
        where, which is what tells an operator whose credentials were refused.
    :raises RuntimeError: if the store rejects these credentials, or is still
        unreachable at ``deadline``.
    """
    from pymongo.errors import OperationFailure, PyMongoError

    client = collection.database.client
    auth_deadline = time.monotonic() + _ARCHIVER_AUTH_GRACE_S
    last: Exception | None = None
    while True:
        try:
            client.admin.command("ping")
            return
        except OperationFailure as exc:
            # "Authentication failed" means two opposite things depending on
            # WHEN it arrives, and the difference decides whether a first deploy
            # works at all.
            #
            # On a FRESH volume, mongod accepts connections before it has created
            # the root user from MONGO_INITDB_ROOT_USERNAME/PASSWORD. A probe
            # landing in that window is refused — and the store is perfectly
            # healthy a second later. Treating that as terminal aborts the very
            # first deploy of every new project, intermittently, depending on
            # which side of the race the probe lands. (It is the same window the
            # compose healthcheck covers with its own ``start_period``.)
            #
            # Once the store has had time to initialize, the SAME error means the
            # stale-volume shape instead: mongod reads its root credentials only
            # when initializing a fresh volume, so a rotated MONGO_ROOT_PASSWORD
            # leaves a running store that will refuse this password forever. That
            # is worth failing fast on rather than burning the full budget.
            #
            # So the grace window is what separates them: retry while the store
            # could still be initializing, then treat a refusal as final.
            if exc.code != _MONGO_AUTHENTICATION_FAILED:
                raise
            if time.monotonic() < auth_deadline:
                last = exc
                time.sleep(_ARCHIVER_HEALTH_POLL_S)
                continue
            raise RuntimeError(
                f"The archiver store rejected the credentials in {store_hint}: {exc}\n"
                "mongod reads its root credentials only when initializing a FRESH data "
                "volume, so a store whose volume predates the current MONGO_ROOT_PASSWORD "
                "keeps the password it was created with. Either restore the original "
                "value, or remove the `archiver_mongodb_data` volume to re-initialize the "
                "store — which discards the seeded and recorded history with it."
            ) from exc
        except PyMongoError as exc:
            last = exc
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"The archiver store did not become reachable within "
                    f"{_ARCHIVER_HEALTH_TIMEOUT_S:.0f}s: {exc}\n"
                    f"Check `{_ARCHIVER_STORE_SERVICE}` in `osprey status` and its "
                    "container logs. A store on a pre-existing volume keeps the credentials "
                    "it was initialized with, so a rotated MONGO_ROOT_PASSWORD needs the "
                    "volume recreated (which discards the archive)."
                ) from last
            time.sleep(_ARCHIVER_HEALTH_POLL_S)


def _seed_progress_reporter():
    """A callback for the progress events of the archive job's history run.

    Each firing becomes a step line under the verb's open phase, so a first
    deploy's multi-minute seed reports as it goes instead of stalling silently.
    Rate-limited rather than per-event: the job reports far more often than a
    deploy log wants, and the point is to prove the step is moving — not to
    narrate every insert. The channel count and the seeded span are fixed for
    the run and already announced before seeding starts, so the line carries
    the one quantity that grows.
    """
    last = [time.monotonic()]

    def report(event: Mapping[str, Any]) -> None:
        now = time.monotonic()
        if now - last[0] < _ARCHIVER_PROGRESS_INTERVAL_S:
            return
        last[0] = now
        _report_step(
            f"generating history: {int(event['documents']):,} documents written "
            f"across {int(event['channels']):,} channels"
        )

    return report


def _archiver_store_connection(config: dict, project_dir: Path) -> dict | None:
    """Connection parameters for the store this deploy is bringing up.

    What this process opens the store with, to wait for it and to read its seed
    manifest. Delegates to :func:`~osprey.simulation.apply.archiver_store_connection`
    so a start and ``osprey sim apply`` resolve one store the same way, then
    fills in the one difference between the two callers. ``sim apply`` reads the
    password from the project ``.env`` and never from the ambient environment,
    because it is routinely run from somewhere else and must not pick up a
    foreign deployment's credential. ``osprey up`` is the process that hands
    compose its environment: when the password is exported rather than written to
    ``.env``, the exported value is what the store container is created with and
    what the archive job's container is handed, so it is also what this process
    must authenticate with.

    :returns: The parameters, or ``None`` when the project declares no connection
        block for the store it deploys — nothing can be seeded, and saying so is
        better than guessing a host.
    """
    from osprey.simulation.apply import archiver_store_connection

    store = archiver_store_connection(config, project_dir)
    if store is None:
        return None
    if not store["password"]:
        store["password"] = os.environ.get(store["password_env"], "")
    return store


def _stage_archiver_store(
    config,
    compose_files,
    env,
    project_dir,
    *,
    keep_base=False,
    provider=None,
    scenarios_activated=False,
    archive_job=None,
) -> None:
    """Start the archiver store on its own and have its base history seeded.

    Staged ahead of the full bring-up for one reason: the recorder writes into a
    collection the seeder creates, with the indexes and the compressor the seeder
    chooses. Starting both at once would race the collection into existence with
    whatever options the first writer happened to imply.

    This process orchestrates and the archive job does the work. Every seeded
    value is read from the deployment's model, whose engine is installed in the
    virtual accelerator's image alone, so the seed and the scenario rewrite run
    there (:mod:`osprey.simulation.archive_job`). What is decided here needs no
    model: the store's seed manifest is compared with the fingerprint of the
    knobs now in force, over the channel set the simulator view lists.

    What happens depends on what that comparison says:

    * **match** — the store already holds the archive this profile describes.
      Nothing is written, and the deploy continues immediately.
    * **absent** — no manifest: a first deploy, or a volume that ``clean``/
      ``rebuild`` wiped. Seed it.
    * **mismatch** — the knobs moved, so the store's coverage no longer describes
      what the profile asks for. Report what changed, then rebuild — unless
      ``keep_base`` says to leave it alone.

    Whatever the base, the active scenarios' event windows are re-applied onto a
    rebuilt one, and onto a matching one when this deploy has just activated the
    default scenarios (which that base has never seen).

    Both rebuild paths quiesce the recorder first. It is one operation — stop the
    writer, drop the collection, rebuild it, re-apply the active scenarios — and
    splitting it by state would leave the mismatch path stopping a writer the
    absent path lets run into a collection being dropped underneath it. Stopping
    a service that was never started is a no-op, and neither deploy branch needs
    anything undone afterwards: the full ``up`` that follows starts it again.
    The quiesce is this process's step and the drop is the job's, in that order.

    :param config: Raw deploy config.
    :param compose_files: Rendered compose file paths for this deploy.
    :param env: The environment the deploy hands compose.
    :param project_dir: Root of the built project (holds ``.env`` and ``data/``).
    :param keep_base: Leave a mismatched base in place instead of rebuilding it.
    :param provider: The compose provider this deploy resolved, so the staging
        invocation is shaped like the ``up`` that follows it. ``None`` is the
        docker shape.
    :param scenarios_activated: Whether this deploy just activated the
        ``simulation.default_scenarios`` set (see :func:`_activate_default_scenarios`).
    :param archive_job: This start's archive job (:func:`_deploy_archive_job`);
        ``None`` resolves it here.
    :raises RuntimeError: if the store cannot be reached or authenticated, the
        render holds no archive job, or the job fails.
    """
    from osprey.simulation.apply import archive_compression, archiver_collection
    from osprey.simulation.archive_job import seed_base_request
    from osprey_connectors.simulation.archive import (
        SeedKnobs,
        SeedReport,
        SeedState,
        compare_fingerprint,
        seed_fingerprint,
    )

    store = _archiver_store_connection(config, project_dir)
    if store is None:
        logger.warning(
            "This project deploys the archiver store but declares no "
            "`archiver.mongodb_archiver` connection block, so its history cannot be "
            "seeded. The store still starts; archiver reads will find it empty."
        )
        return
    if not store["password"]:
        raise RuntimeError(
            f"The archiver store's password variable {store['password_env']} is set "
            f"neither in {project_dir / '.env'} nor in this environment, so the seeder "
            "cannot authenticate against the store it is about to start."
        )
    if archive_job is None:
        archive_job = _deploy_archive_job(config, compose_files, env, project_dir, provider)
    if archive_job is None:
        raise RuntimeError(
            "This project deploys the archiver store, but its render holds no archive job, "
            "which seeds the store's history in the virtual accelerator's image. Run "
            "`osprey build`, then re-run `osprey up`."
        )

    knobs = SeedKnobs.from_config(config)
    compression = archive_compression(config)
    addresses, names, applied_at_s = _archive_seed_state(config, project_dir)
    fingerprint = seed_fingerprint(knobs, addresses, compression=compression)

    run_env = runtime_env(config, {**env, **compose_provider_env(provider, project_dir)})
    # The invocation contract, same as _start_stack: one provider-shaped base,
    # anchored on the repo root, so staging is correct from any working
    # directory rather than only from a root the caller chdir'd into. The store
    # this brings up is the same compose project the `up` below it starts, so a
    # shape that differed here would create its container against a different
    # project directory than the one that goes on to run it.
    base_cmd = compose_base_cmd(
        get_runtime_command(config),
        compose_files,
        project_dir,
        _env_file_args(project_dir, provider),
        provider,
    )

    _report_group("archiver")
    up_cmd = base_cmd + ["up", "-d", _ARCHIVER_STORE_SERVICE]
    logger.debug(f"Running command:\n    {' '.join(up_cmd)}")
    with watched_compose_up(up_cmd, config=config, env=run_env) as bounds:
        run_pulling(
            up_cmd,
            functools.partial(
                run_captured,
                env=run_env,
                spool_name="archiver-store-up",
                repo_root=project_dir,
                **bounds,
            ),
            timeout=bounds.get("timeout"),
        )
    _report_step("archiver store started")

    store_hint = f"{store['username']}@{store['host']}:{store['port']}"
    with archiver_collection(store) as collection:
        _wait_for_archiver_store(
            collection, time.monotonic() + _ARCHIVER_HEALTH_TIMEOUT_S, store_hint
        )
        comparison = compare_fingerprint(collection, fingerprint)

    if comparison.state is SeedState.MATCH:
        _report_step("archive history already generated, skipping it")
        if scenarios_activated:
            _reapply_active_scenarios(config, project_dir, archive_job)
        return

    if comparison.state is SeedState.MISMATCH:
        _report_knob_diff(comparison)
        if keep_base:
            logger.warning(
                "Keeping the existing history (--keep-archiver-base). The stored history "
                "still describes the OLD knobs, so archiver reads will not match what "
                "this profile declares."
            )
            return
        _report_fact(
            "Rebuilding the generated history. Recorded history is discarded with it. The "
            "recorder's samples share the collection being dropped. Pass "
            "--keep-archiver-base to skip this."
        )

    # The image the job runs, before the recorder is stopped for it: a build
    # that fails leaves the recorder writing into the store it had.
    archive_job.ensure_image()

    if _ARCHIVER_RECORDER_DEPLOY_NAME in (config.get("deployed_services") or []):
        stop_cmd = base_cmd + ["stop", _ARCHIVER_RECORDER_SERVICE]
        logger.debug(f"Running command:\n    {' '.join(stop_cmd)}")
        quiesce = run_captured(
            stop_cmd,
            env=run_env,
            spool_name="archiver-recorder-stop",
            repo_root=project_dir,
            check=False,
        )
        _report_step("archiver recorder quiesced")
        # Not fatal — the rebuild is still the right thing to do — but a
        # recorder that would not stop is writing into the collection about
        # to be dropped, so the breach of the quiesce invariant has to be
        # visible rather than swallowed by a return code nobody reads.
        if quiesce.returncode != 0:
            logger.warning(
                f"Could not stop `{_ARCHIVER_RECORDER_SERVICE}` (exit "
                f"{quiesce.returncode}). If it is still running it may write "
                "samples into the collection being rebuilt; check "
                "`osprey status` if the rebuilt archive looks wrong."
            )

    # Before the work, not after it: this is the only warning an operator
    # gets that the next thing to happen is measured in minutes.
    _report_step(
        f"generating the archive history: {len(addresses):,} channels over "
        f"{knobs.retention_days} days (minutes on a first deploy)"
    )
    # Still inside the quiesce: the job drops both collections, the samples and
    # their waveform sibling, and writes the base and then its manifest.
    seeded = archive_job(
        seed_base_request(
            names,
            applied_at_s,
            t0=datetime.now(UTC),
            knobs=dataclasses.asdict(knobs),
            compression=compression,
        ),
        on_progress=_seed_progress_reporter(),
    )
    report = SeedReport(
        documents=int(seeded["documents"]),
        channels=int(seeded["channels"]),
        start=_utc_instant(seeded.get("start_s")),
        end=_utc_instant(seeded.get("end_s")),
        elapsed_s=float(seeded["elapsed_s"]),
        chunks=int(seeded["chunks"]),
    )
    _report_step(f"archive history: {report.describe()}")

    _reapply_active_scenarios(config, project_dir, archive_job)


def _utc_instant(epoch_s: float | None) -> datetime | None:
    """An instant the archive job reported in epoch seconds, as a UTC datetime."""
    return None if epoch_s is None else datetime.fromtimestamp(float(epoch_s), UTC)


# ---------------------------------------------------------------------------
# Staged ARIEL bring-up
# ---------------------------------------------------------------------------

# ARIEL's store, under both names it goes by: the compose service key and the
# ``deployed_services`` entry are the same word here (unlike the archiver's
# recorder), but naming it once keeps the two uses from drifting apart.
_ARIEL_STORE_SERVICE = "postgresql"

# How long the staged store gets to accept a connection. Shorter than the
# archiver's budget because postgres does not open its port until the cluster is
# initialized and ready — a first start of a fresh volume runs initdb behind a
# closed socket, so what this waits out is a refusal, not a slow answer.
_ARIEL_HEALTH_TIMEOUT_S = 90.0
_ARIEL_HEALTH_POLL_S = 2.0

# How long each of the deploy's opens of a store that has come up gives it to
# answer: the schema step, the seed step and the scenario steps. Separate from
# the start-up wait above, so a slow first start or slow migrations leave the
# next step its whole time rather than what the wait left over.
_ARIEL_STORE_DEADLINE_S = 30.0

# The one command that finishes the job by hand, named in every warning below.
# `quickstart` rather than `migrate`: it runs the migration AND reports what it
# found, so an operator following the message once ends up where this staging
# would have left them.
_ARIEL_RECOVERY_HINT = "osprey ariel quickstart"


def _ariel_store_deployed(config: dict) -> bool:
    """True when this deploy runs ARIEL's store itself, for a project that uses it.

    Both halves matter. Membership in ``deployed_services`` keeps a project
    pointed at a Postgres someone *else* runs from having its schema created or
    its logbook written by a local deploy. An ``ariel:`` section is what makes a
    deployed Postgres ARIEL's at all — the same store can be deployed for
    something else entirely, and a deploy has no business migrating a database
    whose schema it cannot claim to own.
    """
    return _ARIEL_STORE_SERVICE in (config.get("deployed_services") or []) and bool(
        config.get("ariel")
    )


def _ariel_store_config(config: dict, project_dir: Path) -> dict:
    """The project's ``ariel:`` section with its DSN resolved for THIS project.

    The password is read from ``<project_dir>/.env`` by name, never from the
    ambient environment — the same rule the archiver seeder follows, and for the
    same reason: a deploy is routinely driven from another directory, where an
    exported ``ARIEL_DB_PASSWORD`` belongs to somebody else's deployment.

    Resolving it here (rather than letting each consumer derive its own) also
    means the migration and the seed that follows are pinned to one DSN, so they
    cannot disagree about which database this deploy is talking to.
    """
    from osprey.port_layout import resolve_port_base
    from osprey.services.ariel_search.config import resolve_ariel_dsn
    from osprey_connectors.dotenv import parse_dotenv_file

    env_path = Path(project_dir) / ".env"
    env = parse_dotenv_file(env_path) if env_path.is_file() else {}

    ariel = dict(config.get("ariel") or {})
    services = (config.get("services") or {}).get(_ARIEL_STORE_SERVICE) or {}
    dsn = resolve_ariel_dsn(ariel, services, env=env, base=resolve_port_base(config))
    ariel["database"] = {**(ariel.get("database") or {}), "uri": dsn}
    return ariel


def _wait_for_ariel_store(ariel_config: dict, deadline: float) -> None:
    """Block until the staged store accepts these credentials, or give up.

    Probes with the DSN the migration is about to use, so a wrong password
    surfaces here — named, and beside the deploy step that owns it — rather than
    as a migration error that reads like a schema problem.

    :param ariel_config: ARIEL config with its DSN already resolved.
    :param deadline: :func:`time.monotonic` instant to give up at.
    :raises RuntimeError: if the store is still unreachable at ``deadline``.
    """
    import psycopg

    dsn = str((ariel_config.get("database") or {}).get("uri"))
    last: Exception | None = None
    while True:
        try:
            with psycopg.connect(dsn, connect_timeout=5):
                return
        except Exception as exc:  # every failure here is "not yet"
            last = exc
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"ARIEL's database did not accept a connection within "
                    f"{_ARIEL_HEALTH_TIMEOUT_S:.0f}s: {last}"
                ) from last
            time.sleep(_ARIEL_HEALTH_POLL_S)


def _migrate_ariel_store(ariel_config: dict, store_deadline_s: float) -> None:
    """Create ARIEL's schema, idempotently.

    Wrapped rather than called inline so the deploy has one seam for "the schema
    now exists", and so the async boundary lives in exactly one place.

    :param ariel_config: ARIEL config with its DSN already resolved.
    :param store_deadline_s: Seconds the store gets to answer, the deploy's
        own stated time for a store open (``_ARIEL_STORE_DEADLINE_S``).
    """
    import asyncio

    from osprey.services.ariel_search.cli_operations import run_migrate

    asyncio.run(run_migrate(ariel_config, store_deadline_s=store_deadline_s))


def _stage_ariel_store(
    config, compose_files, env, project_dir, *, provider=None, scenarios_activated=()
) -> None:
    """Start ARIEL's store, create its schema, and seed a first narrative.

    The logbook counterpart of :func:`_stage_archiver_store`, and staged ahead of
    the full bring-up for the same kind of reason: everything that reads ARIEL —
    the panel's own server and the ``ariel`` MCP server inside every web terminal
    — connects at start-up and reports a database with no tables as no database
    at all. Creating the schema after those consumers are running would leave a
    stack that is only correct once somebody restarts it.

    Three steps, each conditional on the one before:

    * **migrate** — always, and idempotent: this is what a store this deploy
      brought up owes the consumers it is about to start.
    * **seed** — only into an EMPTY logbook, and only what the active scenarios
      already narrate (see
      :func:`osprey.simulation.apply.seed_active_logbook`). A deploy may fill a
      blank; it may not rewrite history.

    Failure here warns and returns rather than aborting the deploy. The logbook is
    one panel among many, and a control room whose channels, plan runs and archive are
    all up should not be denied them because its search tab could not be
    provisioned — but the warning names the command that finishes the job, so the
    gap is never silent.

    :param config: Raw deploy config.
    :param compose_files: Rendered compose file paths for this deploy.
    :param env: The environment the deploy hands compose.
    :param project_dir: Root of the built project (holds ``.env``).
    :param provider: The compose provider this deploy resolved, so the staging
        invocation is shaped like the ``up`` that follows it. ``None`` is the
        docker shape.
    :param scenarios_activated: The scenario set this deploy just activated as
        ``simulation.default_scenarios``, empty when it activated none. A logbook that
        already holds entries keeps them, and the warning names the command that
        brings in that set's narrative.
    """
    if not _ariel_store_deployed(config):
        return

    from osprey.simulation import apply as simulation_apply

    run_env = runtime_env(config, {**env, **compose_provider_env(provider, project_dir)})
    # The invocation contract, same as _stage_archiver_store: one
    # provider-shaped base, anchored on the repo root, so the store this brings
    # up joins the same compose project the `up` below it starts.
    base_cmd = compose_base_cmd(
        get_runtime_command(config),
        compose_files,
        project_dir,
        _env_file_args(project_dir, provider),
        provider,
    )

    _report_group("ariel")
    up_cmd = base_cmd + ["up", "-d", _ARIEL_STORE_SERVICE]
    logger.debug(f"Running command:\n    {' '.join(up_cmd)}")
    with watched_compose_up(up_cmd, config=config, env=run_env) as bounds:
        run_pulling(
            up_cmd,
            functools.partial(
                run_captured,
                env=run_env,
                spool_name="ariel-store-up",
                repo_root=project_dir,
                **bounds,
            ),
            timeout=bounds.get("timeout"),
        )
    _report_step("ARIEL store started")

    ariel_config = _ariel_store_config(config, project_dir)
    try:
        _wait_for_ariel_store(ariel_config, time.monotonic() + _ARIEL_HEALTH_TIMEOUT_S)
        _migrate_ariel_store(ariel_config, store_deadline_s=_ARIEL_STORE_DEADLINE_S)
    except Exception as exc:  # reported, never fatal (see docstring)
        logger.warning(
            f"ARIEL's schema could not be created, so its panel and MCP tools will "
            f"report the database as unavailable. Everything else in this deploy is "
            f"unaffected. Run `{_ARIEL_RECOVERY_HINT}` from {project_dir} once the "
            f"database is reachable. Cause: {exc}"
        )
        return
    _report_step("ARIEL schema ready")

    try:
        seeded = simulation_apply.seed_active_logbook(
            config,
            project_dir,
            ariel_config,
            store_deadline_s=_ARIEL_STORE_DEADLINE_S,
        )
    except Exception as exc:  # reported, never fatal (see docstring)
        logger.warning(
            f"ARIEL's schema is in place but its logbook could not be seeded, so the "
            f"panel will come up empty. Run `osprey sim apply` from {project_dir} to "
            f"write the active scenarios' entries. Cause: {exc}"
        )
        return
    if seeded:
        _report_step(f"logbook seeded: {seeded} entries")
    elif scenarios_activated:
        from osprey_connectors.simulation.state import DEFAULT_SCENARIO

        faults = " ".join(name for name in scenarios_activated if name != DEFAULT_SCENARIO)
        logger.warning(
            f"This deploy activated the default scenarios {list(scenarios_activated)!r}, but "
            f"the logbook already holds entries, so their narrative was not added. Run "
            f"`osprey sim apply {faults}` from {project_dir} to reseed it."
        )


def _draws_session_plots(config: dict, project_dir: Path) -> bool:
    """Whether this start's default activation lays down a session history with a plot.

    ``False`` for defaults that cannot be read: the activation refuses those
    itself, and reports why.
    """
    from osprey.simulation.apply import default_set_draws_plots

    try:
        return default_set_draws_plots(config, project_dir)
    except Exception:
        return False


def _activate_default_scenarios(
    config: dict, project_dir: Path, archive_job: _DeployArchiveJob | None = None
) -> tuple[str, ...]:
    """Activate ``simulation.default_scenarios`` when the deployment never chose a set.

    Run before the archiver and ARIEL stages, which then seed the history and the
    narrative of the set written here. A second simulator target the
    deployment runs is given its own start set after it
    (:func:`_activate_instance_scenarios`). A deployment whose defaults cannot be
    activated still comes up on ``nominal``, and the warning names the command
    that activates them. One failure is fatal: the image that draws the plots
    of the set's session history does not build.

    :param config: Raw deploy config.
    :param project_dir: The deployment repo root.
    :param archive_job: This start's archive job, which renders the plots of an
        activated set's session history; ``None`` when the render holds none.
    :returns: The set activated on the target the stored data follows, or ``()``
        when nothing was activated there.
    :raises DeploymentError: When the archive job's image does not build for a
        default set whose session history holds a plot.
    """
    from osprey.simulation.apply import activate_default_scenarios
    from osprey.simulation.targets import (
        HISTORY_TARGET,
        active_scenarios,
        deployed_simulator_targets,
        target_state_dir,
    )
    from osprey_connectors.simulation.state import ACTIVE_SCENARIOS_FILENAME

    # Read before anything is activated: a second instance that ran before this
    # deploy, on a deployment whose history target already holds a set, followed
    # that set until now. An instance that is new to the deployment followed
    # nothing, whatever the history target holds.
    history_state = target_state_dir(config, project_dir, HISTORY_TARGET)
    followed = (
        active_scenarios(config, project_dir, HISTORY_TARGET)
        if (history_state / ACTIVE_SCENARIOS_FILENAME).is_file()
        else None
    )
    others = [t for t in deployed_simulator_targets(config) if t != HISTORY_TARGET]
    # The compose file is written by `osprey build` alone. A render made before
    # instances had sets of their own mounts one state into both, so nothing is
    # handed over until the deployment is built again.
    shared = bool(others) and render_shares_scenario_state(config, project_dir)
    # A session history is laid down by the first activation alone, and its
    # plots are drawn in the job's image. So an image that does not build stops
    # the start here, ahead of the activation, with the build's own error: the
    # next start still finds no set chosen and lays the history down in full.
    if archive_job is not None and _draws_session_plots(config, project_dir):
        archive_job.ensure_image()
    try:
        active = activate_default_scenarios(
            config,
            project_dir,
            store_deadline_s=_ARIEL_STORE_DEADLINE_S,
            archive_job=archive_job,
        )
    except Exception as exc:  # reported, never fatal (see docstring)
        logger.warning(
            f"The default scenarios (simulation.default_scenarios) could not be activated, "
            f"so this deployment runs `nominal` only. Run `osprey sim apply <names>` from "
            f"{project_dir} to choose a set. Cause: {exc}"
        )
        active = ()
    if active:
        _report_step(f"scenarios active by default: {', '.join(active)}")
    for target in others:
        if shared:
            _report_step(
                f"{target} follows the {HISTORY_TARGET} scenario set: this render mounts one "
                "scenario state into both simulator targets. Run `osprey build`, then "
                "`osprey up`, to give each a set of its own"
            )
            continue
        ran_before = _instance_ran_before(project_dir, target)
        _activate_instance_scenarios(config, project_dir, target, followed if ran_before else None)
    return active


def _instance_ran_before(project_dir: Path, target: str) -> bool:
    """Whether a second simulator target has served on this deployment before.

    The record is the instance's own model-log directory: its container
    appends a log per model there, and nothing else writes to it. An instance
    that is newly deployed, or whose first start never got as far as serving,
    has left none.
    """
    from osprey.simulation.targets import SIMULATOR_SERVICES

    source = simulator_log_mount_sources().get(SIMULATOR_SERVICES[target])
    if source is None:
        return False
    try:
        return any((Path(project_dir) / source).iterdir())
    except OSError:
        return False


def _activate_instance_scenarios(
    config: dict, project_dir: Path, target: str, followed: list[str] | None
) -> None:
    """Give a second simulator target its own start set when it holds no set yet.

    Each simulator target has an active scenario set of its own. An instance
    with no state file starts in the set ``simulation.default_scenarios`` names
    for it, telemetry only: the stored data follows the history target. On a
    deployment that was already running, the instance read the history target's
    set until this deploy, and one line says which set it runs now and which it
    followed. The instance is given a state file even when its start set is
    empty, so that line is printed by one deploy and no later one.
    Never fatal, as :func:`_activate_default_scenarios` is not.

    :param config: Raw deploy config.
    :param project_dir: The deployment repo root.
    :param target: The simulator target of the instance.
    :param followed: The names the history target's state file held before this
        deploy, or ``None`` when it had no state file or the instance had not
        served on this deployment before.
    """
    from osprey.simulation.apply import (
        activate_default_scenarios,
        apply_scenarios,
        view_scenarios,
    )
    from osprey.simulation.targets import HISTORY_TARGET, target_state_dir
    from osprey_connectors.simulation.state import (
        ACTIVE_SCENARIOS_FILENAME,
        DEFAULT_SCENARIO,
        resolve_active_scenarios,
    )

    state_file = target_state_dir(config, project_dir, target) / ACTIVE_SCENARIOS_FILENAME
    if state_file.is_file() or view_scenarios(project_dir) is None:
        return
    try:
        active = activate_default_scenarios(
            config, project_dir, target=target, store_deadline_s=_ARIEL_STORE_DEADLINE_S
        )
        if not active:
            active = apply_scenarios(
                project_dir, [], target=target, store_deadline_s=_ARIEL_STORE_DEADLINE_S
            ).active
    except Exception as exc:  # reported, never fatal (see docstring)
        logger.warning(
            f"The default scenarios of the {target} instance could not be activated, so it "
            f"runs `nominal` only. Run `osprey sim apply --target {target} <names>` from "
            f"{project_dir} to choose a set. Cause: {exc}"
        )
        return
    if followed is None:
        if set(active) - {DEFAULT_SCENARIO}:
            _report_step(f"scenarios active by default on {target}: {', '.join(active)}")
        return
    before = resolve_active_scenarios(followed)
    restore = " ".join(name for name in before if name != DEFAULT_SCENARIO) or DEFAULT_SCENARIO
    _report_step(
        f"{target} now holds a scenario set of its own: {', '.join(active)}. Until this deploy "
        f"it followed the {HISTORY_TARGET} set ({', '.join(before)}); "
        f"`osprey sim apply --target {target} {restore}` puts that set back"
    )


# ---------------------------------------------------------------------------
# Staged graph-store bring-up
# ---------------------------------------------------------------------------

# How long the staged graph store gets to accept a bolt connection. The same
# budget the archiver's store gets, and for the same reason: Neo4j opens its
# port only once the store is recovered and the plugins the image fetches at
# every start are loaded, so what this waits out is a refusal rather than a slow
# answer.
#
# It must OUTLAST the graphdb template's own healthcheck ``start_period``, which
# is the container's own estimate of how long that first start takes. Under it,
# this wait gives up while the store is still doing exactly what the template
# says it does, and the corpus seed is skipped on a deployment that was working
# — silently, because nothing is wrong. ``test_the_graph_store_wait_outlasts_
# its_own_healthcheck_start_period`` pins the pair so the two cannot drift.
_GRAPHDB_HEALTH_TIMEOUT_S = 180.0
_GRAPHDB_HEALTH_POLL_S = 2.0

# Trivial round-trip that proves the store is up, authenticated and answering
# Cypher. Deliberately not a count of anything: the wait is about reachability,
# and a query whose cost grows with the graph would make a big store look down.
_GRAPHDB_PING_CYPHER = "RETURN 1 AS ok"


def _graphdb_store_deployed(config: dict) -> bool:
    """True when this deploy runs the graph store itself.

    Membership in ``deployed_services`` is the whole test. A project pointed at
    a Neo4j someone *else* runs (the explicit ``services.graphdb.uri`` case) must
    never have that store bootstrapped or imported into by a local deploy — the
    graph is a mirror, and rebuilding somebody else's mirror is not this deploy's
    call to make.
    """
    return GRAPHDB_SERVICE_NAME in (config.get("deployed_services") or [])


def _graphdb_connection(config: dict, project_dir: Path):
    """Resolve what to dial, as whom, and with which password, for THIS project.

    The password is read from ``<project_dir>/.env`` by name, never from the
    ambient environment — the same rule :func:`_ariel_store_config` follows, and
    for the same reason: a deploy is routinely driven from another directory,
    where an exported ``GRAPHDB_PASSWORD`` belongs to somebody else's deployment.

    :param config: Raw deploy config.
    :param project_dir: Root of the built project (holds ``.env``).
    :returns: The resolved
        :class:`~osprey.deployment.graphdb_service.GraphdbConnection`.
    """
    from osprey.deployment.graphdb_service import resolve_graphdb_connection
    from osprey.port_layout import resolve_port_base
    from osprey_connectors.dotenv import parse_dotenv_file

    env_path = Path(project_dir) / ".env"
    env = parse_dotenv_file(env_path) if env_path.is_file() else {}

    block = (config.get("services") or {}).get(GRAPHDB_SERVICE_NAME) or {}
    # The base THIS project resolved, so a store with no explicit `port_host` is
    # seeded on the port the compose service actually published it on.
    return resolve_graphdb_connection(block, env=env, base=resolve_port_base(config))


def _graphdb_config_dir(project_dir: Path) -> Path:
    """The directory holding this project's ``config.yml``.

    What a relative ``services.graphdb.ttl_path`` resolves against — see
    :func:`_graphdb_ttl_text`. Derived from the project root the deploy was
    handed rather than from
    :func:`osprey_connectors.workspace.resolve_config_path`, which falls back
    to the process working directory: a deploy driven with ``--repo`` from
    somewhere else would otherwise resolve the corpus against whatever
    directory the operator happened to be standing in.

    Both project shapes are covered by one rule, the same one
    ``resolve_config_path`` applies to a working directory: the render one zone
    down in ``build/`` when it is there, and the project root itself otherwise —
    a container's project directory, or a legacy flat project, IS its own render.
    """
    from osprey_connectors.workspace import rendered_config_path

    rendered = rendered_config_path(project_dir)
    return rendered.parent if rendered.is_file() else Path(project_dir)


def _graphdb_ttl_text(ttl_path: str, project_dir: Path) -> tuple[Path, str]:
    """Read the configured TTL corpus, resolving its path the documented way.

    ``ttl_path`` is render-relative: ``~`` expanded, an absolute value used as
    written, a relative one resolved against the ``config.yml`` directory
    (:func:`osprey.utils.config_paths.resolve_render_relative_path`) — the
    one config-relative key that is, because the corpus it names is an
    artifact of the render: the derived value, ``./data/graph/facility.ttl``,
    is the graph view the build wrote from the facility file, so a facility
    file changed in the profile's data tree reaches the store on the next build
    like every other rendered artifact. The build derives the channel search
    index from the same key by the same rule; two resolutions of one key would
    mean the store and the index could come from different files.

    :param ttl_path: The configured ``services.graphdb.ttl_path`` value.
    :param project_dir: Root of the built project.
    :returns: The resolved path and its text.
    :raises OSError: If the corpus is not on disk or cannot be read — reported
        by the caller's envelope, never fatal.
    """
    from osprey.utils.config_paths import resolve_render_relative_path

    resolved = resolve_render_relative_path(ttl_path, _graphdb_config_dir(project_dir))
    return resolved, resolved.read_text(encoding="utf-8")


def _wait_for_graphdb_store(connection, deadline: float) -> None:
    """Block until the staged store answers Cypher on these credentials, or give up.

    Probes with the connection the bootstrap is about to use, so a rejected
    password surfaces here — named, and beside the deploy step that owns it —
    rather than as a bootstrap error that reads like a plugin problem.

    :param connection: The resolved
        :class:`~osprey.deployment.graphdb_service.GraphdbConnection`.
    :param deadline: :func:`time.monotonic` instant to give up at.
    :raises RuntimeError: if the store is still unreachable at ``deadline``.
    """
    from osprey.services.graph_store import seeder as graph_seeder

    last: Exception | None = None
    while True:
        try:
            with graph_seeder.open_session(
                connection.uri,
                connection.username,
                connection.password,
                database=connection.database,
            ) as session:
                session.run(_GRAPHDB_PING_CYPHER).consume()
                return
        except Exception as exc:  # every failure here is "not yet"
            last = exc
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"the graph store did not accept a connection within "
                    f"{_GRAPHDB_HEALTH_TIMEOUT_S:.0f}s: {last}"
                ) from last
            time.sleep(_GRAPHDB_HEALTH_POLL_S)


def _bootstrap_and_seed_graphdb(config: dict, project_dir: Path, connection) -> None:
    """Bootstrap the staged store and make it hold exactly the configured corpus.

    One session for the whole sequence, and each step gated on the one before:

    * **bootstrap** — always, and idempotent. A store whose graph config is not
      osprey's (:attr:`~osprey.services.graph_store.seeder.BootstrapStatus.DIFFERS`)
      does not hold this corpus whatever its marker says: n10s refuses to
      re-initialize a configured store, so it is replaced like a stamp mismatch.
    * **stamp** — the store's ``(:_OspreySeed)`` marker is compared with
      ``ttl_sha256`` of the configured corpus. Equal means the store holds this
      corpus: its data is left as it is and only the prompt snapshot is re-baked.
      Any other value, a missing marker included, means it does not: the store is
      wiped, bootstrapped again (the wipe removes n10s's config with the data),
      and the corpus imported.
    * **marker** — only after the import reports success. n10s commits in batches,
      so a failed import leaves triples behind; a store left without a marker
      reads as a mismatch, so the next deploy replaces it again.

    ``osprey build`` names a corpus in every rendered ``services.graphdb``
    block, so a block without one is a render defect, refused before the store
    is touched.

    :param config: Raw deploy config.
    :param project_dir: Root of the built project.
    :param connection: The resolved graph-store connection.
    :raises ValueError: If the rendered block names no corpus.
    :raises RuntimeError: If the store is left without the corpus: the wiped
        store did not take osprey's graph config, or the import failed. No
        marker is written. The caller reports it as the failed step.
    """
    from osprey.deployment.graphdb_service import (
        GRAPHDB_TTL_PATH_CONFIG_KEY,
        resolve_graphdb_service_config,
    )
    from osprey.services.graph_store import seeder as graph_seeder

    settings = resolve_graphdb_service_config(config)
    ttl_path = settings.ttl_path if settings is not None else None
    if ttl_path is None:
        raise ValueError(
            f"the rendered config names no {GRAPHDB_TTL_PATH_CONFIG_KEY}. "
            "Run `osprey build` to render it."
        )

    with graph_seeder.open_session(
        connection.uri,
        connection.username,
        connection.password,
        database=connection.database,
    ) as session:
        bootstrapped = graph_seeder.bootstrap(session)
        if bootstrapped.ok:
            _report_step("graph store bootstrapped")

        resolved, text = _graphdb_ttl_text(ttl_path, project_dir)
        digest = graph_seeder.ttl_sha256(text)
        if bootstrapped.ok and graph_seeder.read_marker(session) == digest:
            # The normal redeploy path, and silent: the store already holds this
            # corpus. The rendered agent prompt is re-baked regardless, because
            # this deploy's build reset it to the placeholder.
            _bake_graph_prompt_snapshot(session, project_dir)
            return

        graph_seeder.wipe(session)
        rebootstrapped = graph_seeder.bootstrap(session)
        if not rebootstrapped.ok:
            raise RuntimeError(
                f"the graph store was wiped, but its {rebootstrapped.message}. "
                f"Nothing was imported."
            )

        imported = graph_seeder.import_ttl(session, text)
        if not imported.ok:
            raise RuntimeError(
                f"importing {resolved} failed "
                f"({imported.termination_status}: {imported.extra_info})"
            )

        graph_seeder.write_marker(session, digest)
        _report_step(f"graph seeded: {imported.triples_loaded} triples")
        _bake_graph_prompt_snapshot(session, project_dir)


def _bake_graph_prompt_snapshot(session, project_dir: Path) -> None:
    """Bake the live store's schema into the rendered graph-agent prompts.

    Runs on both staging outcomes — corpus just imported, and corpus already
    present — because the render is fresh from this deploy's build either way.
    Never fatal: an agent whose prompt kept the placeholder falls back to
    calling ``get_schema``/``example_queries`` at run time, which is the same
    behavior an unseeded render has.

    :param session: The staging step's open driver session.
    :param project_dir: Root of the built project.
    """
    from osprey.services.graph_store import prompt_snapshot

    try:
        patched = prompt_snapshot.bake_snapshot(session, _graphdb_config_dir(project_dir))
    except Exception as exc:  # reported, never fatal (see docstring)
        logger.warning(
            f"The graph schema snapshot could not be baked into the agent prompt, so the "
            f"agent will read the schema through its tools instead. Cause: {exc}"
        )
        return
    if patched:
        _report_step(f"graph schema baked into {prompt_snapshot.describe_patched(patched)}")


def _stage_agent_record_clickhouse(
    config, compose_files, env, project_dir, *, provider=None
) -> None:
    """Start the agent record's ClickHouse store alone and stage its schema and account.

    Runs only when the record's backend is ``clickhouse``. The account
    agent-record writes and reads with gets ``INSERT`` and ``SELECT`` on both
    tables, plus ``ALTER DELETE`` on the record table for retention's
    ``DROP PARTITION``, and nothing else (see
    :mod:`osprey.agent_record.backends.clickhouse_stage`). The client runs in
    the store container as its admin, whose credential the container reads
    from its own env file, so no admin secret is on a host command line. A
    failure stops ``osprey up``: agent-record cannot write a store short of
    its schema or its account.

    :param config: Raw deploy config.
    :param compose_files: Rendered compose file paths for this deploy.
    :param env: The environment the deploy hands compose.
    :param project_dir: Root of the built project (holds the credential files).
    :param provider: The compose provider this deploy resolved. ``None`` is the
        docker shape.
    :raises AgentRecordStoreError: The account's password file is missing or
        empty, or the store refused a statement.
    """
    from osprey.agent_record.backends import clickhouse_stage
    from osprey.agent_record.config import uses_clickhouse
    from osprey.agent_record.credentials import (
        CLICKHOUSE_FILE,
        CLICKHOUSE_PASSWORD_ENV,
        CLICKHOUSE_SERVICE,
        read_env_value,
    )

    if not uses_clickhouse(config):
        return
    password = read_env_value(Path(project_dir) / CLICKHOUSE_FILE, CLICKHOUSE_PASSWORD_ENV)
    if not password:
        raise clickhouse_stage.AgentRecordStoreError(
            f"{CLICKHOUSE_FILE} holds no {CLICKHOUSE_PASSWORD_ENV}: the agent record "
            "account cannot be staged without it; remove the file and run `osprey up` "
            "again to mint a fresh one"
        )

    run_env = runtime_env(config, {**env, **compose_provider_env(provider, project_dir)})
    base_cmd = compose_base_cmd(
        get_runtime_command(config),
        compose_files,
        project_dir,
        _env_file_args(project_dir, provider),
        provider,
    )

    _report_group("agent record store")
    up_cmd = base_cmd + ["up", "-d", CLICKHOUSE_SERVICE]
    logger.debug(f"Running command:\n    {' '.join(up_cmd)}")
    with watched_compose_up(up_cmd, config=config, env=run_env) as bounds:
        run_pulling(
            up_cmd,
            functools.partial(
                run_captured,
                env=run_env,
                spool_name="agent-record-clickhouse-up",
                repo_root=project_dir,
                **bounds,
            ),
            timeout=bounds.get("timeout"),
        )
    _report_step("agent record store started")
    clickhouse_stage.stage(clickhouse_stage.compose_executor(base_cmd, run_env), password)
    _report_step("agent record store schema and account applied")


#: What the graph staging's failure is called wherever it is reported: the step
#: line where it happens, and the line the command ends on.
_GRAPHDB_SEED_STEP = "Seeding the graph store"


def _stage_graphdb_store(
    config, compose_files, env, project_dir, *, provider=None
) -> DeployStepFailedError | None:
    """Start the graph store, bootstrap it, and seed it whenever its marker differs.

    The knowledge-graph counterpart of :func:`_stage_ariel_store`, and staged
    ahead of the full bring-up for the same kind of reason: a store that comes up
    unbootstrapped and empty answers every query with zero rows, which reads as
    "the data is wrong" rather than "nothing was ever loaded". Doing it after the
    consumers start would leave a stack that is only correct once somebody
    restarts it.

    Failure to bootstrap or seed does not abort the deploy. The graph is one
    search surface among many, and a control room whose channels, plan runs and
    archive are all up should not be denied them because its graph could not be
    provisioned. It is not a success either: the failure is printed here, in the
    run's own column, naming
    :data:`~osprey.deployment.graphdb_service.GRAPHDB_REBUILD_HINT`, and handed
    back so the start can end on it once the rest of the stack is up
    (:class:`~osprey.deployment.errors.DeployStepFailedError`).

    :returns: The failed step, or ``None`` when the store holds the corpus or
        this deploy runs no graph store.
    :param config: Raw deploy config.
    :param compose_files: Rendered compose file paths for this deploy.
    :param env: The environment the deploy hands compose.
    :param project_dir: Root of the built project (holds ``.env``).
    :param provider: The compose provider this deploy resolved, so the staging
        invocation is shaped like the ``up`` that follows it. ``None`` is the
        docker shape.
    """
    if not _graphdb_store_deployed(config):
        return None

    run_env = runtime_env(config, {**env, **compose_provider_env(provider, project_dir)})
    # The invocation contract, same as _stage_ariel_store: one provider-shaped
    # base, anchored on the repo root, so the store this brings up joins the same
    # compose project the `up` below it starts.
    base_cmd = compose_base_cmd(
        get_runtime_command(config),
        compose_files,
        project_dir,
        _env_file_args(project_dir, provider),
        provider,
    )

    _report_group("graphdb")
    up_cmd = base_cmd + ["up", "-d", GRAPHDB_SERVICE_NAME]
    logger.debug(f"Running command:\n    {' '.join(up_cmd)}")
    with watched_compose_up(up_cmd, config=config, env=run_env) as bounds:
        run_pulling(
            up_cmd,
            functools.partial(
                run_captured,
                env=run_env,
                spool_name="graphdb-store-up",
                repo_root=project_dir,
                **bounds,
            ),
            timeout=bounds.get("timeout"),
        )
    _report_step("graph store started")

    try:
        connection = _graphdb_connection(config, project_dir)
        _wait_for_graphdb_store(connection, time.monotonic() + _GRAPHDB_HEALTH_TIMEOUT_S)
        _bootstrap_and_seed_graphdb(config, project_dir, connection)
    except Exception as exc:  # reported and carried, never raised here (see docstring)
        failure = DeployStepFailedError(
            _GRAPHDB_SEED_STEP,
            f"{exc}\nGraph queries will return little or nothing. Everything else in this "
            f"deploy is unaffected.",
            f"Fix the cause, then run `{GRAPHDB_REBUILD_HINT}` from {project_dir}.",
        )
        _warn_fact(f"{failure.step} failed", failure.cause, failure.remedy)
        return failure
    return None


class BuildProgressReporter:
    """One build's captured stream, parsed once into one :class:`BuildModel`.

    A build site wants a live view of what each service is doing right now, and
    some sites want a step line each time an image finishes — and the one thing
    none of them may do is parse the stream twice. So this is every half at once
    over a single model:

    * the ``on_line`` **callable** handed to :func:`run_captured`, and
    * the **context manager** that registers that model with the phase reporter
      for the duration of the run::

          with (report := compose_build_step_reporter()):
              run_captured(..., on_line=report)

    Registration is scoped to the block: a build that has returned or raised
    stops being watched immediately, however it left. Used as a bare callable
    (no ``with``) it still reports its step lines — nothing here requires a
    watcher, which is what keeps library callers and tests working.

    Constructed through :func:`compose_build_step_reporter` or
    :func:`single_image_build_reporter` rather than directly: the two of them
    are what the arguments below mean at a real call site.

    ``label`` names the service for a single-image build, whose BuildKit
    headers carry no service name of their own; a ``compose build`` names every
    service itself and passes none. ``step_prefix`` is the step line's wording
    (``service image <ref>``); a site whose finished images are already
    reported elsewhere passes ``None`` and gets the live view alone.
    """

    def __init__(self, label: str | None = None, *, step_prefix: str | None = None) -> None:
        self._step_prefix = step_prefix
        #: The one model. Exposed so a caller can snapshot it directly.
        self.model = BuildModel(label, on_finished_image=self._report_image)
        self._watch: AbstractContextManager[BuildModel] | None = None

    def __call__(self, line: str) -> None:
        """Absorb one line of the child's output, timestamped on arrival."""
        self.model.feed(line, time.monotonic())

    def __enter__(self) -> "BuildProgressReporter":
        self._watch = current_reporter().watch_build(self.model)
        self._watch.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Stop watching, whatever left the block — and never swallow it."""
        watch, self._watch = self._watch, None
        if watch is not None:
            watch.__exit__(exc_type, exc, tb)

    def _report_image(self, ref: str) -> None:
        """Report one finished image as a step of the open phase.

        Fires for every image BuildKit names, including one on a vertex too
        anonymous to attribute to a service row — "an image is done" is a fact
        about the build, and a step line for it must not go missing because the
        stream's shape defeated attribution.
        """
        if self._step_prefix is not None:
            _report_step(f"{self._step_prefix} {ref}")


def compose_build_step_reporter() -> BuildProgressReporter:
    """Per-image progress steps for a ``compose build``, from BuildKit's own stream.

    ``compose build`` builds every service image in one parallel invocation —
    the longest step of a dev deploy, half an hour cold — and a single step
    line printed at the end reads as a hang for the whole build. Splitting the
    build per service would give progress at the price of the parallelism, so
    the progress is derived instead: fed to :func:`run_captured` as ``on_line``,
    this watches the captured stream, reports each image the moment BuildKit
    finishes it, and — inside its ``with`` block — keeps the phase reporter's
    live view of what every service is working on.

    Deduplicated per image, because BuildKit repeats the ``naming to`` line
    (bare, then with a duration). The implicit ``docker.io/library/`` prefix is
    stripped as registry noise; a real registry in the tag is the operator's
    own naming and stays. Both behaviours live in :class:`BuildModel`.
    """
    return BuildProgressReporter(step_prefix="service image")


def single_image_build_reporter(image_tag: str) -> BuildProgressReporter:
    """The live view for one image's own ``<runtime> build``, labeled by its tag.

    :func:`compose_build_step_reporter`'s counterpart for the sites that build a
    single image directly — the dispatch worker's project image, a render
    image, the auth sidecar. Two things differ from the compose case, and both
    are silent when a call site gets them wrong:

    * A single-image build's BuildKit headers name no service (``#10 [ 2/13]``
      where compose writes ``#10 [va 2/13]``), so an unlabeled model parses the
      whole build into nothing — no rows, no error. The image tag is that label,
      and its row then reads as the image the build is producing.
    * No step lines. Each of these sites already reports its finished image as a
      step of its own once the build returns, so a line from the parser would
      report the same image twice. This is the live view alone.

    Used exactly like its compose sibling::

        with (report := single_image_build_reporter(tag)):
            run_captured(..., on_line=report)
    """
    return BuildProgressReporter(image_tag, step_prefix=None)


def _invoking_account() -> str | None:
    """The name of the account running this command, or ``None`` if it has none.

    A uid with no passwd entry — an arbitrary ``--user`` in a container — has
    no name to compare, and that is an answer rather than an error.
    """
    import getpass

    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return None


def _ensure_agent_record_credentials(config: dict, repo_root: Path | str) -> None:
    """Provision the agent record's credential files, and say what changed.

    Every deployment runs it. Everything said is a file name: a reader's key is
    minted here and nowhere else, never printed, and handed over out of band.
    The service file (the verifier and the ingest secret set) is regenerated
    on every start, and its digest label recreates agent-record when it moved.

    Args:
        config: Raw deploy config.
        repo_root: The deployment repo, where the files live.

    Raises:
        RuntimeError: If two identities claim one login, or a name cannot be one.
    """
    from osprey.agent_record.credentials import (
        ensure_agent_record_credentials,
        reader_file,
    )

    try:
        report = ensure_agent_record_credentials(repo_root, config, reader_keys=True)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    for name, set_aside in report.withdrawn:
        _report_fact(f"record reader {name}: withdrawn, key file set aside → {set_aside}")
    for name in report.reader_keys:
        _report_fact(f"record reader {name}: key minted → {reader_file(name)}")
    reader_files = {reader_file(name) for name in report.reader_keys}
    service_files = [name for name in report.minted if name not in reader_files]
    if service_files:
        _report_fact(f"agent record credential files created: {', '.join(service_files)}")
    if report.purged:
        _report_fact(f"agent record credential files removed: {', '.join(report.purged)}")


def _ensure_dispatch_bus_keys(config: dict, repo_root: Path | str) -> None:
    """Provision the dispatch bus's key files, and say what changed (names only).

    A no-op for a deployment whose dispatcher is not on the bus.
    """
    from osprey.deployment.dispatch_bus_keys import ensure_dispatch_bus_keys

    report = ensure_dispatch_bus_keys(repo_root, config)
    if report.minted:
        _report_fact(f"dispatch bus keys minted: {', '.join(report.minted)}")
    rewritten = [name for name in report.written if name not in report.minted]
    if rewritten:
        _report_fact(f"dispatch bus key files updated: {', '.join(rewritten)}")
    if report.removed:
        _report_fact(f"dispatch bus key files removed: {', '.join(report.removed)}")


def _ensure_dispatch_worker_env(config: dict, repo_root: Path | str) -> None:
    """Regenerate ``.env.dispatch-worker`` from the env chain, and say when it changed.

    A no-op without dispatch workers.

    Raises:
        DispatchWorkerEnvError: No chain and no file, or (local image-source
            mode) a referenced variable the chain does not set.
    """
    from osprey.deployment.dispatch_worker_env import ensure_dispatch_worker_env

    report = ensure_dispatch_worker_env(config, repo_root, require_file=True)
    if report.written and report.path is not None:
        _report_fact(f"dispatch worker env file updated: {report.path.name}")


def _collect_unmet_preconditions(
    config: dict,
    repo_root: Path | str,
    env: dict,
    *,
    dev_mode: bool,
    web_terminals_enabled: bool,
    compose_files: Sequence[str] | None = None,
) -> None:
    """Probe every cheaply checkable start precondition, and report them all.

    A start has several preconditions that are answerable from this
    deployment's own files, before anything is built or started. Raised one at a
    time, they cost the operator a whole deploy attempt per finding: refuse on
    the first, fix it, re-run, wait, meet the second. This asks all of them and
    raises once, so a deployment with four problems is described in one refusal.

    Every probe is pure — it reads files and this build's version metadata,
    writes nothing, starts no process, and asks the container runtime nothing.
    That is not a stylistic preference at this position in the sequence: the
    steps around it provision credentials and are ordered against each other, so
    a probe with a side effect would silently be a step in that order.

    The refusals stay where they are. Each probe's raising counterpart runs
    later, unchanged, and would refuse the same start on its own — this is a
    reporting pass in front of them, not a replacement for them.

    Args:
        config: Raw deploy config.
        repo_root: The deployment repo whose renders and secret files are read.
        env: The environment the project-image build would run with.
        dev_mode: Whether ``--dev`` was passed.
        web_terminals_enabled: Whether the web tier is part of this deploy;
            three of the probes are about artifacts only it has.
        compose_files: The compose files the start hands to compose; the
            unreleased-pin probe asks only about an image they run. ``None``
            asks of the config alone.

    Raises:
        UnmetPreconditionsError: One or more probes reported a problem. Nothing
            has been built or started.
    """
    from osprey.agent_record.credentials import (
        credential_file_problems as record_credential_file_problems,
    )
    from osprey.deployment.errors import UnmetPreconditionsError
    from osprey.deployment.web_terminals.lint import (
        history_preflight_problems,
        host_identity_advisories,
    )
    from osprey.deployment.web_terminals.provision import web_terminal_preflight_report

    findings: list[tuple[str, str]] = []
    if web_terminals_enabled:
        # Both halves off ONE lint pass: they are two readings of the same
        # findings, and asking for them separately walked every render's
        # rendered config.yml twice on a pass that promises to report in
        # seconds.
        problems, advisories = web_terminal_preflight_report(config, repo_root=repo_root)
        findings.extend(problems)
        # Said, not refused over -- the privilege exposures that are real but
        # must not stop the start of a running stack (a privileged
        # `default_tier`, an `auth.method: none` deployment). Printed rather
        # than collected because the collection RAISES: an advisory in that list
        # would refuse the deploy it is trying to inform. Output, not a write,
        # so the pass keeps the purity its position depends on.
        for advisory in advisories:
            _warn_fact(advisory)
    # Ahead of the pin below because it is about the chain every service reads
    # rather than about one image's build, and the deploy meets it first. Sees
    # the chain as it stands AFTER every mint above, so a token the deploy just
    # provisioned is not reported as missing -- see _required_env_problems.
    findings.extend(_required_env_problems(repo_root, env, config))
    # The start-blocking rule asked of the config alone: reader names that
    # would share one set of the history page's sign-on settings.
    findings.extend(history_preflight_problems(config))
    # And of the files the step above provisioned: one it could not create, or
    # one somebody else wrote with a mode that lets other accounts read it.
    findings.extend(record_credential_file_problems(repo_root, config))
    # Said, not refused over: sessions started from this account are recorded
    # under the account that built the deployment.
    for advisory in host_identity_advisories(config, _invoking_account()):
        _warn_fact(advisory)
    if (pin := _unreleased_pin_problem(config, env, dev_mode, compose_files)) is not None:
        findings.append(pin)

    if findings:
        raise UnmetPreconditionsError(findings)


def _preflight_legacy_ariel_mirror(config: dict, repo_root: Path) -> None:
    """Warn when the logbook mirror still sits where an earlier release wrote it.

    ``ariel.enhancement_modules.qmd_export.mirror_path`` used to resolve
    against the directory holding ``config.yml`` — ``build/`` — while the qmd
    sidecar bind-mounted the same relative path from the repo root, so the
    exporter filled ``build/var/ariel_mirror`` and the sidecar indexed an
    empty ``var/ariel_mirror``. Config-relative paths now anchor on the
    project root (:func:`osprey.utils.config_paths.resolve_config_relative_path`),
    which puts writer and reader in one place — and leaves a deployment
    upgraded in place with its corpus in the old one. Files there are not
    moved: the mirror is a derived artifact and ``osprey ariel qmd-resync``
    regenerates it in seconds, which is what this names.
    """
    relpath = configured_ariel_mirror_path(config)
    if not relpath or Path(relpath).is_absolute():
        return
    legacy = repo_root / "build" / relpath
    current = repo_root / relpath
    if not legacy.is_dir() or legacy.resolve() == current.resolve():
        return
    count = sum(1 for entry in legacy.rglob("*") if entry.is_file())
    if not count:
        return
    logger.warning(
        "%d file(s) under %s were written by an earlier release, which resolved "
        "ariel.enhancement_modules.qmd_export.mirror_path against build/; the qmd "
        "sidecar indexes %s. Run `osprey ariel qmd-resync` to regenerate the mirror "
        "there, then remove %s.",
        count,
        legacy,
        current,
        legacy,
    )


def _copy_existing_transcripts(config: dict, env: Mapping[str, str] | None) -> None:
    """Copy transcripts that predate their own volume into it, and say which.

    The runtime is asked only when the config renders a transcripts volume.
    """
    if not claude_projects_volumes(config):
        return
    runtime = get_runtime_command(config)[0]
    for volume in copy_transcripts_once(config, runtime=runtime, env=env):
        _report_fact(f"copied the existing transcripts into {volume}")


# ---------------------------------------------------------------------------
# One owner of the record: the host-local agent-record and the stack's
# ---------------------------------------------------------------------------

#: Seconds a start waits for the stack's agent-record to answer the host login
#: before it lets host sessions back to the ensure lock. Not fatal when it
#: passes: an ensure under a live ``stack-owner`` marker waits on its own.
STACK_RECORD_HEALTH_WAIT_S = 60.0


def _preflight_record_store_group_writable(repo_root: Path | str) -> None:
    """Refuse a start whose embedded record the stack's agent-record could not write.

    The host-local agent-record and the stack's write one ``record.duckdb``
    (and its WAL) under different uids, and meet through the record
    directory's group: both run under umask 0o002. A file that is not
    group-writable by that group leaves the stack's agent-record unable to
    open the store the host-local one wrote. Refused with the fix rather than
    repaired: who may write the record is the operator's to decide.

    Raises:
        RuntimeError: Naming each such file and the ``chmod g+w`` (with a
            ``chgrp`` when its group is not the directory's) that fixes it.
    """
    import grp
    import stat

    from osprey.agent_record.service import EMBEDDED_FILENAME
    from osprey.utils.workspace import RECORD_DIR_RELPATH

    record_dir = Path(repo_root) / RECORD_DIR_RELPATH
    try:
        gid = record_dir.stat().st_gid
    except OSError:
        return
    try:
        group = grp.getgrgid(gid).gr_name
    except KeyError:
        group = str(gid)
    fixes: list[str] = []
    for name in (EMBEDDED_FILENAME, f"{EMBEDDED_FILENAME}.wal"):
        path = record_dir / name
        try:
            info = path.stat()
        except OSError:
            continue
        steps = []
        if info.st_gid != gid:
            steps.append(f"chgrp {group} {path}")
        if steps or not info.st_mode & stat.S_IWGRP:
            steps.append(f"chmod g+w {path}")
            fixes.append(" && ".join(steps))
    if fixes:
        raise RuntimeError(
            f"the agent record in {record_dir} is not group-writable by the directory's "
            f"group {group}, so the stack's agent-record cannot write it. Fix: " + "; ".join(fixes)
        )


def _host_record_state_dir(config: Mapping[str, Any] | None, repo_root: Path | str) -> Path | None:
    """The host identity's state directory, or ``None`` when host sessions are not recorded."""
    from osprey.agent_record import host as host_record

    if not config:
        return None
    try:
        return host_record.host_state_dir(repo_root, config)
    except host_record.HostRecordRefused:
        return None


def _record_container_name(config: Mapping[str, Any]) -> str:
    """The stack's agent-record container, the name the ``stack-owner`` marker carries."""
    from osprey.agent_record.credentials import RECORD_SERVICE

    return f"{resolve_project_name(config)}-{RECORD_SERVICE}"


def _wait_for_stack_record(config: Mapping[str, Any], repo_root: Path | str) -> None:
    """Wait until the stack's agent-record answers the host login on its loopback port.

    Never fatal: the stack is started either way, and an ensure under the live
    marker waits for it in its own turn. A start that cannot read the host
    login (no ``osprey build`` minted it) has nothing to wait with.
    """
    from osprey.agent_record import credentials as creds
    from osprey.agent_record import host as host_record
    from osprey.agent_record import identities as ids
    from osprey.agent_record.config import parse_agent_record_block
    from osprey.port_layout import resolve_port_base

    host = ids.host_identity(config)
    if host is None:
        return
    login = ids.login_for(host)
    token = creds.read_login(Path(repo_root) / creds.login_file(login), login)
    if token is None:
        logger.warning(
            "not waiting for the stack's agent-record: the host login file %s is missing",
            Path(repo_root) / creds.login_file(login),
        )
        return
    port = parse_agent_record_block(config, base=resolve_port_base(config)).port
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + STACK_RECORD_HEALTH_WAIT_S
    while True:
        state, why = host_record._probe(url, login, token)
        if state == host_record._READY:
            return
        if time.monotonic() >= deadline:
            logger.warning(
                "the stack's agent-record on %s did not answer healthy within %.0f s (%s); "
                "host sessions wait for it on their own",
                url,
                STACK_RECORD_HEALTH_WAIT_S,
                why,
            )
            return
        time.sleep(host_record._PROBE_INTERVAL_S)


@contextlib.contextmanager
def _stack_takes_over_host_record(config: Mapping[str, Any], repo_root: Path | str):
    """Hand the record from the host-local agent-record to the stack's, around the ``up``.

    One process owns the record's store at a time. Under the ensure lock this
    writes the ``stack-owner`` marker (first line: the container) and stops a
    running host-local agent-record, which seals and closes the store. The body
    starts the stack, whose agent-record publishes the same loopback port;
    once it returns, the stack's agent-record is waited for on the host login,
    and only then is the lock released. A host session's ensure that arrives
    meanwhile waits on the lock and then finds the stack answering, so it
    never spawns; its lease, and every earlier one, stays valid because the
    marker keeps the last release from stopping anything.

    The body must leave the stack's agent-record container running: the
    marker counts as live only while it runs, so a lock released before then
    hands the record straight back to the host.

    A deployment that records no host sessions has no host-local record and no
    lock: the body runs alone.

    Raises:
        RuntimeError: When the ensure lock is not had in time; nothing was
            started.
    """
    from osprey.agent_record import host as host_record

    state_dir = _host_record_state_dir(config, repo_root)
    if state_dir is None:
        yield
        return
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(host_record.host_record_lock(state_dir))
        except host_record.HostRecordRefused as exc:
            raise RuntimeError(f"the stack cannot take over the agent record: {exc}") from exc
        host_record.write_stack_marker(state_dir, _record_container_name(config))
        if host_record.stop_host_process(state_dir):
            _report_fact("stopped the host-local agent-record; the stack's takes over the record")
        yield
        _wait_for_stack_record(config, repo_root)


def _stack_runs_record(compose_files: Sequence[str]) -> bool:
    """Whether this start's compose files render the stack's agent-record."""
    return any(Path(path).parent.name == AGENT_RECORD_TEMPLATE_DIR for path in compose_files)


def _record_to_take_over(
    config: Mapping[str, Any], repo_root: Path | str, compose_files: Sequence[str]
) -> bool:
    """Whether this start's agent-record takes the record over from the host.

    Only a deployment that records host sessions has a host-local record, and
    only a start that renders the stack's agent-record takes it over.
    """
    return _stack_runs_record(compose_files) and (
        _host_record_state_dir(config, repo_root) is not None
    )


def _start_stack_record(
    config: Mapping[str, Any],
    repo_root: Path | str,
    compose_files: Sequence[str],
    base_cmd: list[str],
    run_env: Mapping[str, str],
) -> None:
    """Start the stack's agent-record alone, taking the record over from the host.

    Runs ahead of the rest of the stack, and of every build that start does,
    so the ensure lock is held for one container's start and its health wait
    only: a host session's ensure waits on the lock for that long and no
    longer. Once it returns the agent-record container runs, so the
    ``stack-owner`` marker is live for the rest of the start, an attached
    ``up`` that replaces this process included; that ``up`` finds the
    container current and reattaches to it.

    A start whose deployment records no host sessions, or whose stack runs no
    agent-record, has no record to take over and starts nothing here.

    Raises:
        RuntimeError: When the ensure lock is not had in time; nothing was
            started.
        subprocess.CalledProcessError: When compose cannot start agent-record.
    """
    from osprey.agent_record.credentials import RECORD_SERVICE

    if not _record_to_take_over(config, repo_root, compose_files):
        return
    cmd = [*base_cmd, "up", "-d", "--no-build", RECORD_SERVICE]
    logger.debug(f"Running command:\n    {' '.join(cmd)}")
    with _stack_takes_over_host_record(config, repo_root):
        # Run again inside the lock when the registry failed the worker image's
        # pull in passing: nothing was started, the host-local agent-record is
        # already stopped, and a start that failed here would leave the record
        # with no process at all until the next ensure. A host session's ensure
        # waits on the lock for at most the two delays longer.
        run_pulling(
            cmd,
            functools.partial(
                run_captured,
                env=run_env,
                spool_name="compose-up-agent-record",
                repo_root=repo_root,
            ),
        )
    _report_step("agent-record started; the stack holds the record")


def _hand_record_back_to_host(config: Mapping[str, Any] | None, repo_root: Path | str) -> None:
    """Remove the ``stack-owner`` marker once the stack's agent-record is stopped.

    The next host session's ensure then starts the host-local agent-record. A
    lock another command holds past its wait does not keep the marker: its
    container is gone, so it is stale whoever holds the lock.
    """
    from osprey.agent_record import host as host_record

    state_dir = _host_record_state_dir(config, repo_root)
    if state_dir is None:
        return
    marker = state_dir / host_record.MARKER_FILE_NAME
    if not marker.exists():
        return
    try:
        with host_record.host_record_lock(state_dir):
            marker.unlink(missing_ok=True)
    except host_record.HostRecordRefused:
        marker.unlink(missing_ok=True)


def _start_stack(
    config: dict,
    compose_files: list[str],
    repo_root: Path | str,
    *,
    detached: bool = False,
    dev_mode: bool = False,
    expose_network: bool = False,
    env_path: Path | None = None,
    build_context: Path | str | None = None,
    keep_archiver_base: bool = False,
    reuse_stores: bool = False,
) -> None:
    """Provision, preflight and start one already-resolved stack.

    Everything a start does once its compose files exist, in the one order
    they must happen in. :func:`_start_as_built` reaches here with the files a
    build already wrote.

    When ``modules.web_terminals.enabled`` is set, the web-terminal stack is
    reconciled too (rendering its artifacts and including
    ``docker-compose.web.yml`` in the compose invocation) — see
    :func:`osprey.deployment.web_terminals.provision.deploy_up_web_terminals`.
    That reconcile always runs detached, independent of ``detached``, and takes
    over from the plain services path below.

    Idempotent from any prior state: every path first clears this project's own
    non-running containers (``compose rm -f`` — a wedged ``created`` container
    from an aborted deploy holds its published host ports on Docker Desktop,
    blocking the next ``up``), and the plain path's ``up`` carries
    ``--remove-orphans`` to reconcile away services dropped from the config.
    The web path gets the same reconcile by hand (:func:`_reconcile_orphan_terminals`):
    a terminal container whose user left the roster is removed ahead of the
    host-port preflight. Volumes are never touched by any of these measures,
    and running containers only by that last one.

    An attached start resolves the image builds in a step of its own and then
    hands the terminal to compose with ``os.execvpe``: the ``up`` it execs
    carries ``--no-build``, and nothing of this process runs after it — so the
    site CA staged into each service build context is cleared before the
    hand-off rather than after the build, which is where the detached shape
    clears it. A detached start returns, and leaves the builds to compose's
    implicit build-on-up — unless an ``OSPREY_<SERVICE>_IMAGE`` override holds
    a buildable service out of the build (:func:`_compose_build_selection`):
    then it builds the others in a step of its own too, and every start ups
    with ``--no-build``.

    Args:
        config: Loaded deploy config.
        compose_files: The services stack's compose files, in ``-f`` order.
        repo_root: The compose project directory every invocation is pinned to.
        detached: Run in detached mode.
        dev_mode: Stage the local framework into the images.
        expose_network: Whether this deployment publishes on all interfaces.
            Read as a statement of fact about what will be started, not as a
            request: it gates the empty-token refusal, and the as-built path
            derives it from the rendered bindings rather than from a flag.
        env_path: The ``.env`` every provisioner writes. ``None`` leaves each
            one on its own default, which is the working directory.
        build_context: Directory holding the rendered ``Dockerfile`` for the
            project image. ``None`` resolves the repo root — correct only for a
            project directory that IS its own render.
        keep_archiver_base: Leave a mismatched archiver base in place instead
            of rebuilding it (see :func:`_stage_archiver_store`).
    """
    web_terminals_enabled = _web_terminals_enabled(config)

    # There is no empty stack: agent-record is rendered for every deployment,
    # so even one with no deployed_services and no web terminals starts it.

    # Shared-disk host path (if configured) must exist before either path
    # below reaches a compose invocation -- see _check_shared_disk_preflight.
    # Runs once, here, so it covers both the web-terminals branch and the
    # plain services branch further down rather than duplicating the check
    # in each.
    _check_shared_disk_preflight(config)

    # Same shape, for the other configured host path: when services.qmd.models_dir
    # is set, the sidecar's models come from that directory over a read-only mount
    # instead of from the image. A missing or mis-named file there does not fail
    # the deploy — it makes the sidecar try to download the model it cannot find,
    # on a host that was configured this way because it has no route out. Checked
    # here, before the build the setting is meant to shorten.
    preflight_qmd_models_dir(config)
    preflight_qmd_corpora(config, repo_root)
    _preflight_legacy_ariel_mirror(config, Path(repo_root))
    # A record file the host-local agent-record left that the stack's cannot
    # write is refused here, in seconds, before any build. Only a stack whose
    # agent-record opens that file, the embedded store, is asked.
    from osprey.agent_record.config import uses_clickhouse

    if _stack_runs_record(compose_files) and not uses_clickhouse(config):
        _preflight_record_store_group_writable(repo_root)

    # And the same shape once more for the graph store: a `graphdb` in
    # deployed_services with no `services.graphdb` block describes no store at
    # all — no ports, no image, no corpus. Refused here, beside the other
    # config-only preflights and before anything touches the host, rather than
    # left to surface as a store that comes up on ports nothing was told about
    # and answers every query with zero rows.
    preflight_graphdb_config(config)

    # Verify container runtime is actually running
    is_running, error_msg = verify_runtime_is_running(config)
    if not is_running:
        raise RuntimeError(error_msg)

    # With the runtime confirmed up, ask it one question about itself: a podman
    # host on the legacy cni backend cannot run the Bluesky stack's dual-homed
    # queueserver, and the failure that produces (unhealthy container, deploy
    # aborted before the web slice renders) names nothing an operator can act
    # on. Ahead of every container-touching command below, so the refusal
    # leaves the host untouched.
    _preflight_internal_network_backend(config)

    # Another copy of this repo holding the project name is refused before the
    # first container-touching step: every step below would act on that copy's
    # containers as if they were this one's.
    _refuse_foreign_checkout(config, repo_root)

    # Written before the first step that touches this project's containers: a start
    # refused earlier leaves the previous record, and any start that gets this far —
    # attached or detached, refused later or not — has recorded the runtime, the
    # project and the compose services it acts on.
    write_deployment_record(
        Path(repo_root),
        DeploymentRecord(
            get_runtime_command(config)[0],
            resolve_project_name(config),
            compose_services=tuple(
                sorted(_started_services(config, compose_files, Path(repo_root)))
            ),
        ),
    )

    # Reconcile the web slice's orphans FIRST: a terminal whose user was renamed
    # or dropped from the roster keeps running on the host network, holding
    # every port of the index it used to serve, and the plain path's
    # `--remove-orphans` cannot reach it (see remove_orphan_terminals). This is
    # the one container-touching step ahead of the port preflight, and it has
    # to be: the preflight would otherwise refuse the very redeploy that
    # reconciles the orphan away, and the operator would be back to removing it
    # by hand. It acts only on THIS project's own containers, by project label
    # and roster name, so it is a reconcile of this deployment's state rather
    # than a mutation of anything the preflight below guards.
    if web_terminals_enabled:
        _reconcile_orphan_terminals(config)

    # Fail fast on a host-port collision (a foreign stack, or a second project
    # on the same host) with an actionable diagnosis, rather than letting
    # `compose up` collapse mid-start on a bare "address already in use". Runs
    # before any other container-touching command below, so an abort here
    # leaves the host untouched. A port held by this project's own container is
    # not a conflict, so an idempotent redeploy stays green; the web-terminal
    # roster's per-index ports are covered too, so a port a foreign process
    # holds is named here rather than inside the new container's panel logs.
    _preflight_host_ports(config, compose_files)

    # Refuse a pin the deploy itself would write over. Ahead of the override
    # refusal below because it is a statement about the profile alone: a
    # declaration that contradicts a provisioner is wrong whatever the chain
    # currently holds, and saying so first keeps the operator from resolving an
    # override on a name that should never have been pinned.
    _preflight_pinned_writers(repo_root, config)

    # Refuse a local file that overrides a name the deployment pins. On the
    # PRE-MINT chain, so the refusal is about lines the operator wrote rather
    # than about the ones the mint below is going to append, and so a deploy
    # doomed by a contradicted pin aborts having provisioned nothing.
    _preflight_pinned_overrides(repo_root)
    # Advisory sibling on the same chain: a proxy name spelled in lowercase
    # misses every container that does not read the chain itself, because each
    # is handed the proxy settings from the uppercase names only. Warned here,
    # beside the refusals that read the same two files, so the file and the
    # variable are named while the operator still has them in front of them.
    _warn_lowercase_proxy_names(repo_root)

    # Self-provision fail-closed service tokens into .env (before the --env-file
    # check below) so a fresh deploy is secure by default. The dispatch worker
    # mounts the same .env for provider auth; a deploy where .env already
    # carries provider keys renders with osprey_env_present=True and picks up
    # the appended tokens, and a tokens-only .env carries no provider secret to
    # mount in the first place.
    minted_store_vars = _ensure_service_tokens(config, expose_network, env_path)

    # Fail fast on the optional dependency the staged archiver bring-up below
    # cannot proceed without. Here, beside the mint that provisions the store's
    # own credential, rather than at the seeder: a missing extra must abort in
    # seconds, before the minutes-long image build, not after it.
    _preflight_archiver_pymongo(config)

    # Refuse a deploy whose store credentials a surviving data volume will
    # reject. Before every container-touching step below — the image build and
    # the archiver staging included — because `compose up` recreating a store
    # container destroys the only host-side copy of the credential that volume
    # was initialized with. See _preflight_stale_store_volumes.
    #
    # But AFTER the pymongo check above, which is a local import and costs
    # nothing: this one is the first thing on the path to ask the container
    # runtime a question, and a deploy doomed by a missing extra must abort
    # without having touched the host at all.
    _preflight_stale_store_volumes(
        config, minted_store_vars or set(), env_path or Path(".env"), reuse_stores=reuse_stores
    )

    # Provision the bluesky plan stack's 0MQ key material before compose mounts
    # it: the RE manager's control-socket keypair into .env, and the document
    # plane's CURVE certificates into var/runtime/<lane>_curve/. Both are no-ops
    # without the bluesky service, and both are additive (existing material
    # always wins) so a redeploy never rotates keys under a running stack.
    # Neither is gated on the connector -- see
    # _ensure_bluesky_document_plane_certs for why a browse-only deploy still
    # gets its certificates.
    _ensure_bluesky_control_plane_keys(config, env_path)
    _ensure_bluesky_document_plane_certs(config, env_path)

    # Carry a pre-rename .env.production onto .env.users before anything reads
    # it -- the web-terminal preflight below is the first reader, and it would
    # otherwise refuse a deploy whose secrets are sitting right there under the
    # old name. Scoped to web-terminal deploys because they are the only ones
    # that own the artifact; see migrate_users_env for the both-files rule.
    if web_terminals_enabled:
        migrate_users_env(repo_root)

    # The agent record's credential files: every login the build minted,
    # again — a file deleted since is a credential being rotated — the
    # readers' keys, which only a start mints, and the service file
    # regenerated from them. A provisioning step of its own, above the
    # reporting pass below, which only reads them.
    _ensure_agent_record_credentials(config, repo_root)

    # The dispatch bus's per-container keys, for a deployment whose workers
    # connect to the dispatcher rather than listen. Beside the record's
    # credential files and for the same reasons: a provisioning step, files
    # each container's own env_file names, digests that recreate their owner.
    _ensure_dispatch_bus_keys(config, repo_root)

    # The live-switch store the live-switches service binds read-write, and
    # each admin's directory in it, made again on every start: an up-only host
    # never meets a bind source the container runtime creates root-owned.
    provision_live_switches(config, repo_root)

    # The dispatch workers' env file, regenerated from the chain on every start
    # so a rotated value reaches them, ahead of the web-terminal branch: the
    # file is keyed to the workers, not to the terminals or their image source.
    # A host with no chain and no file never ran `osprey build`; that refuses.
    _ensure_dispatch_worker_env(config, repo_root)

    # Refuse a chain that is not the one this project was rendered against:
    # membership is fixed at build time, so a file added or removed since then
    # changes nothing about what the stack reads. Ahead of the advisory below
    # because there is no point reporting on a chain the render does not match.
    _preflight_env_chain_drift(compose_files, repo_root)

    # Which compose implementation is behind the resolved runtime, answered once
    # for every invocation this start makes: the env-file fragment, the argv,
    # the subprocess environment and the precedence the warning below states are
    # all downstream of it.
    #
    # Below every refusal that reads only this deployment's own files, because
    # this one asks the HOST a question (it runs `<runtime> compose version`).
    # A deploy that is going to abort on a port collision, a missing dependency
    # or a drifted env chain should not first go and start a provider process to
    # be told something it will never use. Above the advisory below, which is
    # the first thing whose wording depends on the answer.
    provider = _compose_provider(config)

    # First use of that answer: podman served by Docker Compose v2 cannot fetch a
    # base image during a build, and the 401 it gets names a password nobody
    # typed. Here rather than up with the other preflights for the reason the
    # comment above gives -- it needs the host's answer, so it must not run ahead
    # of the refusals that read only this deployment's own files. Still well above
    # the image build, which is the only thing it is trying to get ahead of.
    _preflight_podman_compose_provider(config, provider)

    # Asks the host too, so it sits below the own-file refusals for the same
    # reason; above every build, which is what it exists to get ahead of.
    _preflight_buildkit(config)

    # Advisory, and last of the .env preflights so it reads the files every
    # provisioner above has finished writing: the shell and the env chain can
    # disagree, and which side compose substitutes is provider-scoped, so a
    # stale export silently starts the stack on a value its volumes never
    # adopted (or is silently dropped). Also reports what the local file
    # overrides in the shared defaults -- one info line for the deliberate
    # ones, a warning for a stale pin. Names the variables, never the values;
    # see _preflight_env_shadowing. Before the image build below, so the
    # operator sees it in seconds rather than after the minutes a build takes.
    _preflight_env_shadowing(compose_files, repo_root, provider=provider)

    # The other half of the same question, and the same volume: a service can
    # also declare a host variable under `services.<name>.env` that nothing on
    # this host sets. The renderer hands it over as a bare `${NAME}` by design,
    # so compose substitutes the empty string and the container starts with the
    # variable set-and-empty -- a state only visible from inside it. Advisory,
    # because a declared-but-absent passthrough is an ordinary thing (an
    # optional proxy, a knob this host does not need); `env.required` is where a
    # deployment says a variable is not optional, and that one refuses. Beside
    # the advisory above so one place covers everything the env chain can
    # quietly get wrong, and above the image build for the same reason.
    _preflight_declared_env_unset(compose_files, repo_root, config)

    # Set up environment for containers. The shell values the CLI's entry-time
    # `.env` load replaced are restored on top: compose documents the OPPOSITE
    # precedence (a shell export beats --env-file), and the warning above just
    # told the operator the exported value is the one compose will substitute —
    # handing compose the overridden copy would make that a lie and silently
    # start the stack on the store's value instead. Variables `.env` added that
    # the shell never set are untouched (their process value IS the file's).
    from osprey_connectors.config import dotenv_shell_overrides

    env = {**os.environ, **dotenv_shell_overrides()}
    if dev_mode:
        env["DEV_MODE"] = "true"
        _report_fact("dev mode: DEV_MODE set for the containers")

    # Report every remaining precondition this deployment's own files can
    # answer, in one refusal rather than one deploy attempt each. The position
    # is pinned from both sides.
    #
    # Above: it must follow every provisioner that WRITES what the probes read,
    # or it would refuse what the deploy is about to provide. Two of those are
    # load-bearing here — `_ensure_service_tokens` and the bluesky key material
    # mint `.env` on a fresh repo (a deploy that has no `.env` at all has one by
    # now), and `migrate_users_env` carries a pre-rename deployment's secrets
    # onto `.env.users`, whose own comment names the web-terminal preflight as
    # that file's first reader. This pass now reads it one step earlier, so it
    # inherits the same constraint.
    #
    # Below: it must precede the first minutes-long step, which is the project
    # image build. Reporting in seconds is the whole point.
    #
    # Deliberately OUTSIDE the pass, and left to raise on their own:
    #  * everything `_ensure_service_tokens` refuses upstream — the
    #    forbidden-published-default credential and the `expose_network`
    #    empty-token raise — because that step MINTS. It cannot be probed
    #    without either duplicating the mint's rules or moving the mint, and it
    #    has already run by the time control reaches here.
    #  * the `--dev` failed-staging case. Whether a wheel stages is not knowable
    #    without staging it, and the staging is paired with its cleanup inside
    #    `_build_project_image`'s try/finally — hoisting it out to get a definite
    #    answer would leave a staged wheel behind on a refusal.
    #  * `preflight_web_terminals`' minting half (`_provision_auth_secrets`) and
    #    the auth-sidecar image check ordered against it, for the same reason.
    _collect_unmet_preconditions(
        config,
        repo_root,
        env,
        dev_mode=dev_mode,
        web_terminals_enabled=web_terminals_enabled,
        compose_files=compose_files,
    )

    # The archive job of this start, when its render holds one: the store's
    # seed, the scenario rewrite and a session history's plots all run in it.
    archive_job = _deploy_archive_job(
        config, compose_files, env, Path(repo_root), provider, dev_mode=dev_mode
    )

    # Every service on the virtual accelerator's image must run one that carries
    # the engines this deployment declares, the archive job among them. Ahead of
    # the branch below, so the web-terminal start is checked as the plain one
    # is, and ahead of any build.
    _check_engine_images(
        config, _with_archive_job_file(config, compose_files, repo_root), repo_root, env
    )

    # Fail-fast web-terminal preflight (render + credential gate)
    # BEFORE the minutes-long image build below: a deploy that is doomed to
    # abort on a missing provider secret must say so in seconds, not after
    # the whole project image has been built. deploy_up_web_terminals re-runs
    # the same (idempotent) steps later, unchanged. Nothing needs to survive
    # from here to the `up`: whatever preflight (or a hand-edit) did to
    # `.env.auth` is digested into the sidecar's rendered service definition
    # by deploy_up_web_terminals' own re-render, and compose recreates on the
    # definition change.
    if web_terminals_enabled:
        preflight_web_terminals(config, repo_root=Path(repo_root))

    # Transcripts that predate their own volume are copied into it, once, before
    # any compose invocation below can create that volume empty and start a
    # container on it. Both start paths reach here, and so do the single-service
    # ups of the staging steps that follow.
    _copy_existing_transcripts(config, env)

    # Stage the archiver store and seed its history BEFORE the branch split, so
    # both deploy paths inherit it and the recorder — started by whichever `up`
    # follows — finds a collection that already exists with the right indexes.
    # No-op unless this project deploys the store itself. Anchored on the repo
    # root: the single root `.env` is the secret store the seeder authenticates
    # from, and every compose invocation on this path reads it with --env-file.
    # A deployment that never chose a scenario set starts in the one its profile
    # names, activated before the two stages below so the archive and the
    # logbook are seeded with that set's history and narrative.
    activated = _activate_default_scenarios(config, Path(repo_root), archive_job)

    if _archiver_store_deployed(config):
        _stage_archiver_store(
            config,
            compose_files,
            env,
            Path(repo_root),
            keep_base=keep_archiver_base,
            provider=provider,
            scenarios_activated=bool(activated),
            archive_job=archive_job,
        )

    # Same placement and the same reason for ARIEL's store: the schema has to
    # exist before the consumers that read it start, and both deploy paths need
    # it. Ordered AFTER the archiver so the logbook is seeded against a machine
    # whose history is already in place — the two halves of one narrative, in the
    # order they document each other.
    _stage_ariel_store(
        config,
        compose_files,
        env,
        Path(repo_root),
        provider=provider,
        scenarios_activated=activated,
    )

    # And the graph store, on the same placement and for the same reason: the
    # corpus has to be in the graph before the surfaces that query it start, and
    # both deploy paths need it. No-op unless this project deploys the store
    # itself. It never aborts the start: a failure is reported where it happens
    # and raised below, once the rest of the stack is up (see
    # _stage_graphdb_store).
    graph_failure = _stage_graphdb_store(
        config, compose_files, env, Path(repo_root), provider=provider
    )

    # Build the <project>:local image the dispatch worker, the ARIEL sync service
    # and the record archive run. None of them has a compose build block (that
    # would race the event-dispatcher on the shared tag), so this is the only
    # thing that produces their image. No-op unless one of them is deployed on
    # the local project image. Run before
    # `compose up` (which, non-detached, os.execvpe-replaces this process) and
    # AFTER the graph staging above: that step bakes the live store's schema
    # into the agent prompts inside this image's build context, and an image
    # built before the bake ships the placeholder prompt.
    # Handed the compose files this start hands to compose, so the image list
    # and the stack read one service set: an attached project's render holds
    # no agent-record, and the build counts only the services it does hold.
    project_image = _build_project_image(
        config, dev_mode, env, build_context, compose_files=compose_files
    )

    # And the agent record's ClickHouse store, when it is the record's backend:
    # its schema and agent-record's account must exist before agent-record
    # starts writing. Before the branch because the attached `up` never
    # returns, and fatal: a store short of either cannot take the record.
    _stage_agent_record_clickhouse(config, compose_files, env, Path(repo_root), provider=provider)

    # Stage the site CA into every service context compose may build, once and
    # ahead of the branch: both paths below can build those images, and the
    # copy a render left behind does not survive the clear that ends each
    # deploy. A host whose images arrive prebuilt builds nothing and need not
    # hold the bundle at all.
    if not _resolve_prebuilt_images(config):
        stage_service_site_ca(config, compose_files, repo_root)

    # One render-build session for the rest of the start: the tier renders
    # built just below are not built again by the web stack's own pass.
    build_session = render_build_session()
    build_session.__enter__()
    # The project image is the deployment's image every tier image is built
    # FROM: built just above, it is not built again for the tiers.
    if project_image is not None:
        mark_image_built(project_image)

    # Whatever stops the start -- a failed build, a refused `up`, an interrupt
    # -- the contexts give the bundle back: they hold it only while a build
    # can read it. The attached `up` clears before it replaces this process,
    # since nothing after `os.execvpe` runs.
    try:
        # The tier render a tiered dispatch worker runs, with the rest of the
        # reference set, built like the project image above and for the same
        # reason: no compose build block produces it, and it must exist before
        # the worker's `up`. No-op without a dispatch tier.
        _build_referenced_renders(
            config, repo_root, dev_mode, env, web_terminals_enabled=web_terminals_enabled
        )
        if web_terminals_enabled:
            # The provider goes down with the fragment it shaped: that fragment is
            # already provider-specific (one merged file, or the repeated chain),
            # and the web path builds its own argv and its own subprocess
            # environment around it. Handed the fragment alone, it would splice a
            # podman-shaped --env-file into a docker-shaped argv and run it with no
            # COMPOSE_PROJECT_DIR at all. The repo root goes down with them for the
            # same reason: all three describe ONE invocation, and the web path
            # re-resolving the root can only answer the working directory — which
            # is where the podman shape would then write its merged document.
            #
            # The stack's agent-record starts first, alone, on the backend
            # invocation's argv and environment: the record is handed over
            # before the render and service builds below, never under them.
            if _record_to_take_over(config, repo_root, compose_files):
                _start_stack_record(
                    config,
                    repo_root,
                    compose_files,
                    compose_base_cmd(
                        with_plain_progress(get_runtime_command(config), provider=provider),
                        compose_files,
                        repo_root,
                        _env_file_args(repo_root, provider),
                        provider,
                    ),
                    runtime_env(
                        config,
                        {**env, **compose_provider_env(provider, repo_root)},
                        ignore_orphans=True,
                    ),
                )
            deploy_up_web_terminals(
                config,
                compose_files,
                dev_mode,
                env,
                _env_file_args(repo_root, provider),
                provider,
                repo_root=Path(repo_root),
            )
            log_endpoint_summary(config, compose_files)
            if graph_failure is not None:
                raise graph_failure
            return

        # Pin COMPOSE_PROJECT_NAME so this deploy owns its own compose project (and
        # volume namespace); without it compose derives the project from the first
        # -f file's directory, collapsing every deploy on the host into the shared
        # "services" project whose up/down cross-adopts sibling stacks. The provider
        # overlay rides in on the same env: for the shape that cannot take the
        # project directory in argv, this is where it is pinned instead.
        run_env = runtime_env(config, {**env, **compose_provider_env(provider, repo_root)})

        base_cmd = compose_base_cmd(
            with_plain_progress(get_runtime_command(config), provider=provider),
            compose_files,
            repo_root,
            _env_file_args(repo_root, provider),
            provider,
        )

        # Self-heal before reconciling: an aborted prior deploy can leave this
        # project's containers wedged in created/exited state, and Docker Desktop
        # reserves published host ports at container CREATE time — so a stale
        # created container blocks the next `up` on its own port ("address already
        # in use" with nothing listening). `rm -f` removes only non-running
        # containers (running ones are untouched, and it exits 0 as a no-op when
        # there is nothing stopped), so a healthy stack's reconcile stays
        # zero-churn. Volumes are never touched — destroying state stays the job
        # of clean/rebuild. Best-effort: if it fails, `up` surfaces the real error.
        _report_group("services")
        rm_cmd = base_cmd + ["rm", "-f"]
        logger.debug(f"Running command:\n    {' '.join(rm_cmd)}")
        run_captured(rm_cmd, env=run_env, spool_name="compose-rm", repo_root=repo_root, check=False)
        _report_step("cleared stopped containers")

        prebuilt = _resolve_prebuilt_images(config)
        selection = _compose_build_selection(compose_files, repo_root, env)
        # Whether the image builds run as a step of this process rather than being
        # left to compose's implicit build-on-up. A host that declares its images
        # prebuilt builds nothing at all. Otherwise `--dev` builds because compose
        # reuses the cached tag for a wheel that has just been re-baked, and an
        # attached start builds because the `up` below replaces this process:
        # anything that has to happen once the images are built would have no
        # process left to happen in. A held service makes even a detached start
        # build in its own step: compose's implicit build-on-up is the one build
        # that cannot be told to leave a service out, and an overridden image
        # missing from the host would otherwise be built from OSPREY's recipe under
        # the override's name.
        builds_here = not prebuilt and (dev_mode or not detached or bool(selection.held))
        if dev_mode and prebuilt:
            # Nothing to build: the tags are expected to be on the host already, and
            # the `up --no-build` below runs against them. A tag that is in fact
            # missing surfaces as compose's own "No such image", which names the
            # image that has to be loaded — better than anything a preflight here
            # could say.
            _report_step("skipped image build (prebuilt images)")
        elif builds_here:
            # Build in its OWN step, then `up --no-build`: a single `up --build` can
            # build a local-only tag and then fail container-create with
            # "No such image" under Docker's containerd image store.
            #
            # Two shapes come through here. `osprey up --dev` re-bakes the local osprey
            # checkout into a fresh wheel on every run, and compose reuses the cached
            # image tag (e.g. <project>-dispatch:local) unless it is rebuilt. An
            # attached start builds because it is the last moment it can: the `up`
            # below hands the terminal to compose and never returns. A service an
            # override holds is named out of the build rather than built under the
            # override's name.
            for fact in selection.held_facts():
                _report_fact(fact)
            build_targets = selection.build_targets()
            if build_targets is not None:
                build_cmd = base_cmd + ["build", *build_targets]
                logger.debug(f"Running command:\n    {' '.join(build_cmd)}")
                # Watched for the duration of the build and no longer: the live view
                # (and its heartbeats) must go quiet the moment compose returns,
                # before the closing step line below.
                with (report := compose_build_step_reporter()):
                    run_image_build(
                        build_cmd,
                        functools.partial(
                            run_captured,
                            env=run_env,
                            spool_name="compose-build",
                            repo_root=repo_root,
                            on_line=report,
                        ),
                    )
                _report_step("service images built")
            # The images have read the bundle, and the `up` below carries
            # `--no-build`; a context keeps no copy of it between deploys.
            clear_staged_service_site_ca(compose_files, repo_root)

        # The stack's agent-record starts alone before the rest of the stack,
        # after every build above: the record is handed over from the host for
        # one container's start, and the attached `up` below, which replaces
        # this process, finds it already running.
        _start_stack_record(config, repo_root, compose_files, base_cmd, run_env)

        # --remove-orphans reconciles away containers whose service left the
        # config since the last deploy (including a formerly-enabled web-terminal
        # stack). Safe here because this single invocation's -f list defines the
        # ENTIRE compose project; the web path must never use it — its two
        # invocations share one project name, so each would destroy the other
        # stack's containers as "orphans".
        cmd = base_cmd + ["up", "--remove-orphans"]
        if builds_here or prebuilt:
            # Compose's implicit build-on-up is suppressed wherever the images are
            # already resolved — this process built them in the step above (which
            # includes a detached start with a service an override holds), or the
            # host says they arrived prebuilt. On a prebuilt host that is the whole of what
            # the switch has to suppress: without it a pull-only mirror deploy would
            # answer a missing tag by building a locally-tagged impostor from the
            # template's `build:` block instead of failing on the image that never
            # arrived. The switch reaches compose's implicit builds only: explicit
            # render and auth-sidecar builds stay governed by `image_source`.
            cmd.append("--no-build")
        if detached:
            cmd.append("-d")

        logger.debug(f"Running command:\n    {' '.join(cmd)}")
        if detached:
            with watched_compose_up(cmd, config=config, env=run_env) as bounds:
                run_pulling(
                    cmd,
                    functools.partial(
                        run_captured,
                        env=run_env,
                        spool_name="compose-up",
                        repo_root=repo_root,
                        **bounds,
                    ),
                    timeout=bounds.get("timeout"),
                )
            _report_step("containers started")
            log_endpoint_summary(config, compose_files)
            # Everything else is up. A step that failed without stopping the
            # start is what this run ends on, so it does not end as a success.
            # An attached start has no end of its own: the step's report above
            # is the last word this process has before compose takes over.
            if graph_failure is not None:
                raise graph_failure
        else:
            # The contexts are finished with here, while there is still a process to
            # clear them: the argv below replaces this process with compose. Every
            # attached `up` carries `--no-build` -- its images were built by the step
            # above, or the host declared them prebuilt -- so no build reads these
            # contexts after this point.
            clear_staged_service_site_ca(compose_files, repo_root)
            # execvpe replaces this process, so the summary must print first —
            # compose's own output follows it.
            log_endpoint_summary(config, compose_files)
            # The terminal belongs to compose from the next line on, and this
            # process will not exist to take anything down: whatever is rendering
            # has to stop here, and the open start phase — which never closes on
            # this path — has to be committed as a permanent line while there is
            # still a process to write it. Unconditional: a no-op on a reporter
            # with nothing to hand over, and inside the phase because a hand-off
            # after it would find nothing left to commit. The ledger flushes first
            # for the same reason: no summary card ever prints on this path, and
            # what this run wrote to disk has to be said by the process that wrote
            # it.
            output.flush_ledger()
            current_reporter().hand_off()
            os.execvpe(cmd[0], cmd, run_env)
    finally:
        clear_staged_service_site_ca(compose_files, repo_root)
        build_session.__exit__(None, None, None)


def as_built_config_path(repo_root: Path | str) -> Path:
    """The rendered config that describes what this repo runs.

    ``<repo>/build/config.yml``: one place, derived from the zone layout rather
    than searched for, so a stray nested render can never answer for the repo.

    The one answer to "what did the build decide?", so it is what the verbs that
    ACT on the deployment start from and what the verbs that merely REPORT on it
    read — a status that consulted a different file than ``up`` started from
    would describe a deployment nobody is running.
    """
    return Path(repo_root) / BUILD_DIRNAME / "config.yml"


def as_built_compose_files(config: dict, repo_root: Path | str) -> list[str]:
    """The compose files a build left in ``build/``, in ``-f`` order.

    Read, never rendered: this is the whole difference between ``osprey up`` and
    the legacy ``deploy up``. The locations come from the rendered config's own
    ``build_dir`` — resolved against the repo root, which is both the compose
    project directory and the root that config's ``project_root`` names — so
    nothing here hardcodes a layout that the render could disagree with.

    The repo root is handed to the lookup as its explicit ``base`` because
    ``find_existing_compose_files`` resolves ``build_dir`` and each service's
    template directory relatively: every repo-scoped verb must be correct from
    any directory inside the repo, not only from its root. Never answer that by
    moving the working directory instead: that borrows global process state for
    one lookup, and re-anchors every relative path the caller still holds.

    The paths come back RELATIVE to the repo root, which is what
    :func:`~osprey.deployment.compose_generator.compose_base_cmd` resolves for
    each ``-f`` it builds. A caller that OPENS these files itself has no such
    anchor and must join them onto the repo root first — resolving them against
    the working directory finds nothing, and finding nothing looks exactly like
    a deployment that declares nothing.
    """
    from osprey.deployment.compose_generator import find_existing_compose_files

    services = [str(service) for service in (config.get("deployed_services") or [])]
    return _dedupe_compose_files(find_existing_compose_files(config, services, base=repo_root))


def _published_on_all_interfaces(compose_files: list[str]) -> list[str]:
    """Services in these compose files that publish a port on a wildcard address.

    Read out of the rendered files rather than out of the config, because the
    rendered files are what compose will act on. A build decided each binding
    when it rendered ``deployment.bind_address`` into every ``ports:`` entry, so
    at start time this is a fact to be discovered, not a setting to be applied.
    """
    from osprey.deployment.qmd_service import WILDCARD_BIND_ADDRESSES

    return sorted(
        {
            binding.service
            for binding in parse_host_port_bindings(compose_files)
            if binding.host_ip in WILDCARD_BIND_ADDRESSES
        }
    )


# The one ``network_mode`` spelling that puts a service in the host's network
# namespace. Mirrors host_ports._HOST_NETWORK_MODE, on the rendered side.
_HOST_NETWORK_MODE = "host"


def _binds_off_host(address: str) -> bool:
    """Whether binding *address* makes a host-namespace service reachable off-host.

    Loopback (``127.0.0.0/8``, ``::1``, ``localhost``) keeps the listening
    socket on this machine; a wildcard or a concrete interface address does not.
    Anything unparseable — a name, an uninterpolated ``${VAR}`` — is called
    reachable, because this answer arms a fail-closed guard and the safe way to
    be wrong is to arm it when it was not needed.
    """
    text = str(address).strip().strip("[]")
    if not text:
        return True  # an empty bind means every interface
    if text == "localhost":
        return False
    try:
        return not ipaddress.ip_address(text).is_loopback
    except ValueError:
        return True


def _rendered_environment(service: Mapping) -> dict[str, str]:
    """A rendered service's ``environment:`` block as a mapping.

    Compose accepts both the mapping spelling the templates emit and a
    ``KEY=value`` list; a rendered file that was hand-edited may hold either.
    """
    environment = service.get("environment")
    if isinstance(environment, Mapping):
        return {str(key): "" if value is None else str(value) for key, value in environment.items()}
    if isinstance(environment, list):
        pairs = {}
        for entry in environment:
            if isinstance(entry, str) and "=" in entry:
                key, _, value = entry.partition("=")
                pairs[key.strip()] = value.strip()
        return pairs
    return {}


def _declared_binding_for(compose_file: str, services: Mapping[str, Any] | None) -> HostBinding:
    """The host-binding declaration of the service block that renders ``compose_file``.

    A block renders the file under its template directory: the parts of the
    block's normalized ``path`` equal the trailing parts of the file's parent
    directory, which is how the build lays out ``<build_dir>/<path>/`` without
    anchoring on any working directory. Blocks sharing one ``path`` with
    different declarations leave the file undeclared, because only the laxer
    of two answers could be picked and the check this feeds is fail-closed.
    """
    if not isinstance(services, Mapping):
        return HostBinding()
    parent = PurePosixPath(Path(compose_file).parent.as_posix()).parts
    declarations = set()
    for block in services.values():
        if not isinstance(block, Mapping):
            continue
        path = block.get("path")
        if not isinstance(path, str) or not path.strip():
            continue
        parts = PurePosixPath(path).parts
        if parts and parent[-len(parts) :] == parts:
            declarations.add(host_binding_of(block))
    if len(declarations) != 1:
        return HostBinding()
    return declarations.pop()


def _host_network_bound_off_host(
    compose_files: list[str], services: Mapping[str, Any] | None
) -> list[tuple[str, str]]:
    """Services in these compose files that may be reachable off-host on the host network.

    A service in the host's network namespace publishes nothing — compose has no
    port map to publish — so :func:`_published_on_all_interfaces`, which reads
    ``ports:`` entries, cannot see it at all. What decides its reach is what the
    service declares on its ``services.<key>`` block, and each compose file is
    attributed to the block that renders it (:func:`_declared_binding_for`).
    Every host-mode compose service in the file is then in one of three states:

    * ``listens: false`` — it opens no socket and is not reachable;
    * ``bind_env: X`` — the rendered value of ``X`` is what it binds: loopback
      keeps it on this machine, anything else is reachable, and a render that
      lacks ``X`` cannot be read and counts as reachable;
    * undeclared (no owning block, or neither key) — its binding is whatever
      the process defaults to, which this cannot see, so it counts as reachable.

    The bind value is read out of the rendered files for the same reason the
    wildcard check is: a start re-renders nothing, so the files are both what
    the build decided and what compose will act on — including an edit made to
    them after the build.

    Args:
        compose_files: The services stack's rendered compose files.
        services: The rendered config's ``services`` mapping.

    Returns:
        ``(service, clause)`` pairs, sorted by service, where ``clause``
        completes "<service> runs on the host network and …".
    """
    found: dict[str, str] = {}
    for compose_file in compose_files:
        try:
            doc = yaml.safe_load(Path(compose_file).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            # Debug, not a warning: the wildcard check just parsed this same
            # file and has already said so at warning level.
            logger.debug(
                f"Could not read compose file {compose_file} for the exposure check: {exc}"
            )
            continue
        rendered = doc.get("services") if isinstance(doc, Mapping) else None
        if not isinstance(rendered, Mapping):
            continue
        binding = _declared_binding_for(compose_file, services)
        for name, service in rendered.items():
            if not isinstance(service, Mapping):
                continue
            if str(service.get("network_mode") or "").strip() != _HOST_NETWORK_MODE:
                continue
            if not binding.listens:
                continue
            if binding.bind_env is None:
                found[str(name)] = (
                    "declares neither `listens: false` nor `bind_env:`, "
                    "so its bind address cannot be read"
                )
                continue
            environment = _rendered_environment(service)
            if binding.bind_env not in environment:
                found[str(name)] = (
                    f"renders no {binding.bind_env}, so its bind address cannot be read"
                )
                continue
            address = environment[binding.bind_env]
            if _binds_off_host(address):
                found[str(name)] = f"binds {address}"
    return sorted(found.items())


def _reconcile_exposure(config: dict, compose_files: list[str]) -> bool:
    """Whether this start is reachable off-host, read off what was rendered.

    Exposure is a property of the build. The bind address is baked into every
    ``ports:`` entry the build wrote, and nothing is re-rendered on a start — so
    the only honest answer is the one the rendered files already give, and there
    is no flag that could change it. Making a deployment reachable is
    ``osprey set config.deployment.bind_address=0.0.0.0`` followed by a build.

    The answer feeds the empty-token refusal in :func:`_ensure_service_tokens`,
    which is why it is computed here rather than inferred there: an exposed
    deployment gets the fail-closed token rules on the strength of what it
    publishes, not on the strength of anything the operator typed.

    Three independent ways to be reachable, and each one counts on its own. A
    services binding on a wildcard address is the obvious one. The second is the
    web-terminal stack: every service in it runs ``network_mode: host`` and its
    nginx "binds every interface, unrestricted" (``docker-compose.web.yml.j2``),
    so a web deploy is off-host reachable with no published port anywhere in
    ``compose_files`` — which is exactly the case a wildcard-binding check alone
    would call private.

    The third is a services-stack service the build put on the host network. It
    publishes no port either, so only its declaration says whether it is
    reachable (:func:`_host_network_bound_off_host`): ``listens: false`` opens no
    socket, and ``bind_env:`` names the variable whose rendered value is the
    interface it binds. The bundled templates bind loopback there, which is
    what keeps the default host-mode deployment private — but the bind is
    overridable, an overridden one is as reachable as any wildcard publication,
    and a service that declares neither counts as reachable.

    Args:
        config: The rendered config, read for whether the web stack is part of
            this deployment.
        compose_files: The services stack's rendered compose files.

    Returns:
        Whether this deployment is reachable off-host, for the token guard.
    """
    wildcard_services = _published_on_all_interfaces(compose_files)
    host_networked = _web_terminals_enabled(config)
    host_bound = _host_network_bound_off_host(compose_files, config.get("services"))
    reasons = []
    if wildcard_services:
        reasons.append(f"{', '.join(wildcard_services)} publish on 0.0.0.0")
    if host_networked:
        reasons.append("the web-terminal stack runs on the host network")
    for service, clause in host_bound:
        reasons.append(f"{service} runs on the host network and {clause}")

    if reasons:
        _warn_fact(
            "this deployment is reachable from the network",
            f"{'; '.join(reasons)}; starting under the fail-closed service-token rules "
            "that reachability calls for",
        )

    return bool(reasons)


def up_as_built(
    repo_root: Path | str,
    *,
    detached: bool = False,
    dev_mode: bool = False,
    keep_archiver_base: bool = False,
    reuse_stores: bool = False,
) -> None:
    """Start a deployment repo from ``build/`` exactly as it was built.

    The four-zone start path. It reads ``build/config.yml`` and the compose
    files beside it and starts them, re-rendering nothing from ``profile.yml``,
    so the services that come up are the ones the last ``osprey build``
    produced and the ones ``osprey status`` will report. The caller has already
    settled whether starting this build is allowed — that is the drift gate in
    the CLI, not a decision this function repeats.

    The web-terminal stack is the documented exception, and it is exactly one
    thing wide. :func:`deploy_up_web_terminals` writes ``docker-compose.web.yml``
    with its nginx config and landing page into ``build/`` on every start.
    Those three artifacts follow the *roster* — a user added or removed since
    the build has to take effect at the next start, which is what makes the
    roster verbs usable without a rebuild — so they are derived here rather than
    at build time.

    Nothing else on this path reads ``profile.yml`` or writes into ``build/``.
    Render projects in particular are rendered by ``osprey build``, one per
    delta in ``tiers/``, and a start only checks they are there
    (:func:`verify_renders`) and refuses when they are not: a start that
    rendered them would put a fresh render beside a deployment built from an
    older profile. The services stack is untouched by any of it.

    Everything after the inputs are resolved is :func:`_start_stack`. What is
    specific to a deployment repo:

    * the single root ``.env`` is the secret store every provisioner writes, and
      minted secrets are NOT copied anywhere else (there is nowhere else);
    * the image build context is ``<repo>/build``, where the build wrote the
      ``Dockerfile`` — not the repo root, which holds only source;
    * exposure is read off the rendered bindings (see :func:`_reconcile_exposure`).

    Args:
        repo_root: The deployment repo — the directory holding ``profile.yml``.
        detached: Run in detached mode.
        dev_mode: Stage the local osprey checkout into the images.
        keep_archiver_base: Leave a mismatched archiver base in place instead
            of rebuilding it (see :func:`_stage_archiver_store`).

    Raises:
        NoRenderedBuildError: When ``build/`` holds no rendered config to start.
        BuildRenderedElsewhereError: When ``build/`` was rendered for another
            checkout.
        RuntimeError: From the preflights, including the ``--dev`` one.
    """
    repo_root = Path(repo_root)
    config, compose_files, exposed = _resolve_as_built_inputs(repo_root, dev_mode=dev_mode)
    _start_as_built(
        repo_root,
        config,
        compose_files,
        exposed,
        detached=detached,
        dev_mode=dev_mode,
        keep_archiver_base=keep_archiver_base,
        reuse_stores=reuse_stores,
    )


def _sidecar_dev_flavor(compose_files: list[str], repo_root: Path) -> tuple[list[str], list[str]]:
    """Split the rendered compose files with framework-installing image builds by flavor.

    Dev-ness is a property of the RENDER: ``osprey build --dev`` stages a wheel
    from the local checkout into each service build context and emits the
    ``OSPREY_DEV`` build arg; a plain build emits the pinned
    ``osprey-framework==<version>`` install and nothing else. The rendered YAML
    is therefore the single source of truth for which flavor ``build/`` holds —
    read here rather than kept in side-channel bookkeeping that could disagree
    with it.

    Only services that install the framework at image-build time matter (their
    ``build.args`` carry ``OSPREY_VERSION``). Pure-image services and images
    built at start time (dispatch worker, renders) take their dev-ness from the
    start verb and are none of this function's business.

    Args:
        compose_files: The rendered compose files, as returned by
            :func:`as_built_compose_files`. Relative entries — the pinned
            invocation contract spells them repo-relative — are resolved
            against *repo_root*, not the working directory, so the answer does
            not depend on where the caller stands.
        repo_root: The deployment repo the relative entries anchor on.

    Returns:
        ``(pinned, dev)`` — the compose files whose framework-installing builds
        were rendered without / with the dev flavor. A file that cannot be read
        or parsed lands in neither list; the compose invocation that follows
        will surface it on its own terms.
    """
    pinned: list[str] = []
    dev: list[str] = []
    for path in compose_files:
        file = Path(path)
        if not file.is_absolute():
            file = repo_root / file
        try:
            doc = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        services = doc.get("services") or {}
        if not isinstance(services, Mapping):
            continue
        for service in services.values():
            build = (service or {}).get("build") if isinstance(service, Mapping) else None
            args = build.get("args") if isinstance(build, Mapping) else None
            if isinstance(args, Mapping) and "OSPREY_VERSION" in args:
                (dev if str(args.get("OSPREY_DEV", "")) == "1" else pinned).append(path)
                break
    return pinned, dev


def _refuse_build_rendered_elsewhere(repo_root: Path) -> None:
    """Refuse a build whose labels name a checkout other than *repo_root*.

    A build that states no checkout contradicts none and passes. The directory
    the build names is printed only when its own identity is the one the build
    states, so a hand-edited label never prints a wrong cause.

    Raises:
        BuildRenderedElsewhereError: When the stated identity is not this
            checkout's.
    """
    stated = rendered_checkout(repo_root)
    if stated is None:
        return
    if stated.repo_ids == {repo_identity(repo_root)}:
        return
    if stated.project_root and stated.repo_ids == {repo_identity(stated.project_root)}:
        reason = f"this build was rendered in {stated.project_root}"
    else:
        reason = f"this build was rendered in a different directory than {repo_root}"
    raise BuildRenderedElsewhereError(reason=reason, remedy="run `osprey build` here")


def _resolve_as_built_inputs(repo_root: Path, *, dev_mode: bool) -> tuple[dict, list[str], bool]:
    """Read what a start would run, and refuse before anything is touched.

    Every decision a start makes from the filesystem alone: whether there is a
    build, whether ``--dev`` can be honored, what compose files the build left,
    and whether this deployment is reachable off-host
    (:func:`_reconcile_exposure`). Nothing here starts, stops or writes
    anything, which is what lets :func:`restart_deployment` call it *first* —
    a restart that is going to be refused must be refused while the stack it
    would have stopped is still running.

    Args:
        repo_root: The deployment repo.
        dev_mode: Whether the local osprey checkout is to be staged.

    Returns:
        The rendered config, its compose files in ``-f`` order, and whether the
        deployment is reachable off-host.

    Raises:
        NoRenderedBuildError: When ``build/`` holds no rendered config, or none
            of the services it declares was rendered.
        BuildRenderedElsewhereError: When the labels override names another
            checkout than this one.
        DevModeUnavailableError: When ``--dev`` was asked of a render that holds
            pinned (non-dev) sidecar image builds — `up` never re-renders, so
            honoring it is impossible without a dev build.
        RuntimeError: From the ``--dev`` preflight.
    """
    config_path = as_built_config_path(repo_root)
    if not config_path.is_file():
        raise NoRenderedBuildError(
            reason=f"No build found at {config_path.parent}.",
            remedy="Render one:\n    osprey build",
        )

    # The identity the build states and the one this directory has are one
    # fact: a build that contradicts its directory is refused before any
    # container is touched.
    _refuse_build_rendered_elsewhere(repo_root)

    if dev_mode:
        # The same fail-before-any-work check the rendering path gets from
        # prepare_compose_files. Nothing re-renders here, so it has to be made
        # explicitly — and it must stay first: a --dev deploy that cannot stage
        # a wheel comes up successfully running the released code instead.
        from osprey.deployment.wheel_build import preflight_dev_mode

        preflight_dev_mode()

    config = load_project_config(str(config_path), wrap_errors=True)

    # Before anything below can matter: a deployment whose archive is fabricated
    # does not get to start. build/config.yml is what the last build wrote, but
    # nothing stops a hand-edit between build and start, and a start is where
    # the pairing becomes a running stack other people trust. Hosted here so
    # both callers — `osprey up` and `osprey restart` — refuse identically,
    # before the restart's `down` has stopped anything.
    _refuse_invented_history(config)
    _refuse_retired_scenario_state(config, repo_root)

    compose_files = as_built_compose_files(config, repo_root)

    if not compose_files and config.get("deployed_services"):
        raise NoRenderedBuildError(
            reason=(
                f"{config_path} declares services "
                f"({', '.join(str(s) for s in config['deployed_services'])}) but no compose "
                f"files were rendered for them under {repo_root / BUILD_DIRNAME}."
            ),
            remedy="Re-render build/:\n    osprey build",
        )

    # The render's flavor must match the start's. `up` never re-renders, so a
    # `--dev` start of a pinned render would build sidecar images from contexts
    # that hold no wheel and no OSPREY_DEV arg — the containers would come up
    # running the pinned release (or fail on an unreleased pin) with nothing
    # saying the local checkout was never involved. Same failure mode
    # DevModeUnavailableError exists for, so it refuses the same way.
    pinned, dev_flavored = _sidecar_dev_flavor(compose_files, repo_root)
    if dev_mode and pinned:
        names = ", ".join(sorted(Path(p).parent.name for p in pinned))
        raise DevModeUnavailableError(
            reason=(
                f"build/ was rendered without --dev, and `up` never re-renders. "
                f"The {names} image build(s) would install the pinned release "
                f"instead of this checkout."
            ),
            remedy=(
                "Render a dev build first:\n"
                "    osprey build --dev\n"
                "or chain it in one step:\n"
                "    osprey up --build --dev"
            ),
        )
    if not dev_mode and dev_flavored:
        # The mirror case starts fine — `up` starts what was built, and what
        # was built is a dev render — but the operator should know the images
        # bake a local checkout, not the published release.
        logger.warning(
            "build/ is a dev render (osprey build --dev): the service images "
            "bake in the local osprey checkout, not the published release. "
            "Run `osprey build` for a release render."
        )

    return config, compose_files, _reconcile_exposure(config, compose_files)


def _start_as_built(
    repo_root: Path,
    config: dict,
    compose_files: list[str],
    exposed: bool,
    *,
    detached: bool,
    dev_mode: bool,
    keep_archiver_base: bool = False,
    reuse_stores: bool = False,
) -> None:
    """Start already-resolved as-built inputs, with a deployment repo's rules.

    The second half of :func:`up_as_built`, split out because
    :func:`restart_deployment` runs a ``down`` between the two halves and must
    reach this one without re-reading (and re-warning about) the build. What
    makes it repo-specific rather than generic is the two arguments it pins on
    :func:`_start_stack`: the repo's single ``.env``, and the build directory as
    the image build context.

    The whole start runs with this repo's render anchored as the process config.
    A start is not only a sequence of ``compose`` invocations — it synthesizes
    and seeds an archive in THIS process, and that work reads the config through
    unqualified lookups. A container is handed its config or starts in its
    project directory; a start pointed at another repo stands in neither, and
    without the anchor its lookups would resolve against the working directory
    and degrade to defaults without failing. See
    :func:`~osprey_connectors.config.config_anchored_at`.
    """
    with config_anchored_at(as_built_config_path(repo_root)):
        _warn_on_timezone_drift(config)
        _start_stack(
            config,
            compose_files,
            repo_root,
            detached=detached,
            dev_mode=dev_mode,
            expose_network=exposed,
            # Explicit, never the cwd-relative default: the token mint writes
            # real secrets, and every compose invocation on this path reads
            # `<repo>/.env` with --env-file. A mint that landed anywhere else
            # would leave the stack starting with its fail-closed tokens unset —
            # secure looking, and silent.
            env_path=repo_root / COMPOSE_ENV_FILENAME,
            build_context=container_image_context(repo_root, resolve_project_name(config)),
            keep_archiver_base=keep_archiver_base,
            reuse_stores=reuse_stores,
        )
        # An attached start replaces this process and never gets here, so a start
        # that returns has started its services in the background: each of them
        # has a running container, or the start failed.
        _refuse_services_not_running(config, compose_files, repo_root)


def _warn_on_timezone_drift(config: dict) -> None:
    """Promote a host-vs-facility timezone divergence at the start of an up.

    The same divergence ``osprey_connectors.config`` records when a timestamp
    is first stamped — but that record is a library warning the altitude gate
    keeps off the terminal while a lifecycle verb runs, and it fires minutes
    into the start, wherever the first timestamp happens to be minted. The
    operator-facing copy of it belongs to the verb: stated once, up front, from
    the same two values.

    Only an explicit ``system.timezone`` counts, for the connectors check's
    reason: the implicit UTC default would make every host with ``$TZ`` set
    look divergent.
    """
    configured = (config.get("system") or {}).get("timezone")
    host_tz = os.environ.get("TZ")
    if not configured or not host_tz or host_tz == configured:
        return
    _warn_fact(
        "host timezone differs from the facility setting",
        f"$TZ={host_tz} but system.timezone={configured}; OS-level log timestamps "
        "will differ from the times the agent reports",
        "set both to the same zone (system.timezone is what the agent reports)",
    )


def _repo_label_filter(repo_root: Path) -> str:
    """The runtime ``--filter`` selecting only this checkout's resources.

    ``label=com.osprey.repo-id=<identity>``, derived through
    :func:`~osprey.deployment.compose_generator.repo_identity` — the single
    spelling of that identity, shared with the render that baked it in.
    """
    return f"label={REPO_ID_LABEL}={repo_identity(repo_root)}"


def _project_containers(runtime: str, project: str) -> list[dict[str, Any]]:
    """Every container compose labelled as one of *project*'s, running or not.

    Read through ``ps --format json`` and the health probe's parser, so Docker's
    NDJSON and podman's array are one answer. Nothing is filtered by checkout:
    a caller that acts on the rows applies :func:`claims_row` itself.

    :param runtime: The container runtime to ask, ``docker`` or ``podman``.
    :param project: The compose project whose containers are listed.
    :return: The decoded ``ps`` rows.
    :raises RuntimeError: ``ps`` exited non-zero.
    :raises subprocess.SubprocessError: ``ps`` did not answer in time.
    """
    from osprey.health.probes.container import _parse_ps_json

    listing = subprocess.run(
        [
            runtime,
            "ps",
            "-a",
            "--filter",
            f"label={COMPOSE_PROJECT_LABEL}={project}",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if listing.returncode != 0:
        stderr = (listing.stderr or "").strip()
        raise RuntimeError(
            f"`{runtime} ps` exited {listing.returncode}" + (f": {stderr}" if stderr else "")
        )
    return _parse_ps_json(listing.stdout or "")


def _checkout_containers(repo_root: Path) -> tuple[str, list[dict[str, Any]]]:
    """Every container of this deployment, running or not, as the runtime lists it.

    The containers of the compose project the deployment record names, minus
    those another checkout created: :func:`claims_row` decides, so a row whose
    repo id names another checkout is dropped and a row with no repo id is
    ours. A second project on the host is never listed. Read through ``ps --format json`` and the health probe's
    parser, so Docker's NDJSON and podman's array are one answer. Asked through
    the runtime the deployment record names, the one the last start drove.

    :param repo_root: The deployment repo whose containers are listed.
    :return: ``(runtime, rows)``: the runtime asked and its decoded ``ps`` rows.
    :raises RuntimeError: There is no deployment record, or ``ps`` exited non-zero.
    :raises DeploymentRecordError: The deployment record cannot be read.
    """
    record = read_deployment_record(repo_root)
    if record is None:
        raise RuntimeError(f"no deployment record in {repo_root}")
    runtime = record.runtime
    project = record.compose_project
    repo_id = repo_identity(repo_root)
    rows = [
        row
        for row in _project_containers(runtime, project)
        if claims_row(
            row_repo_id=container_label(row, REPO_ID_LABEL),
            row_project=project,
            project=project,
            repo_id=repo_id,
        )
    ]
    return runtime, rows


def unhealthy_containers(repo_root: Path | str) -> list[str]:
    """This deployment's containers whose healthcheck reports ``unhealthy``, by name.

    What the closing line of a detached start reads before it says everything
    is running. ``compose up -d`` returns once every ``depends_on`` edge is
    satisfied, and a container nothing depends on is free to fail its own
    healthcheck after that — the verb has already succeeded, and a card that
    says everything is running is then describing a stack that is not.

    Read from this deployment's containers, as :func:`_checkout_containers`
    claims them, so a second project on the host is never reported here.

    Advisory by contract: no deployment record, a record that cannot be read, a
    runtime that will not answer, or a listing that will not parse all yield
    the empty list. The card is the last thing a successful verb prints, and it
    must not be what fails it.

    :param repo_root: The deployment repo whose containers are asked after.
    :return: Container names as the runtime reports them, sorted; empty when
        nothing is unhealthy or nothing could be asked.
    """
    from osprey.health.probes.container import _extract_health

    try:
        _runtime, rows = _checkout_containers(Path(repo_root))
        names: list[str] = []
        for container in rows:
            if _extract_health(container) != "unhealthy":
                continue
            raw = container.get("Names", "")
            name = str(raw[0]) if isinstance(raw, list) and raw else str(raw)
            if name:
                names.append(name)
    except Exception as exc:  # advisory: the card must not fail the verb
        logger.debug("Container health skipped: %s", exc)
        return []
    return sorted(names)


def _row_is_running(row: Mapping[str, Any]) -> bool:
    """Whether a ``ps`` row is a running container, in either runtime's spelling."""
    state = str(row.get("State") or "").lower()
    if state:
        return state == "running"
    return str(row.get("Status") or "").lower().startswith("up")


def _row_state(row: Mapping[str, Any]) -> str:
    """A ``ps`` row's state as :class:`ContainerState` words it: ``exited (1)``, ``created``, ..."""
    status = str(row.get("Status") or row.get("State") or "")
    state = ContainerState("", status).state
    exit_code = row.get("ExitCode")
    if state == "exited" and isinstance(exit_code, int) and not isinstance(exit_code, bool):
        state = f"exited ({exit_code})"
    return state or str(row.get("State") or "unknown").lower()


class StartCheck(NamedTuple):
    """What a start that returned left behind, service by service.

    Attributes:
        missing: Service name to what was seen (``no container``, or the states
            of its containers), for each service the start did not leave
            running or done; in the order of the services.
        allowed: Service name to exit code, for each ``may-fail`` run-once
            service that exited non-zero (:mod:`~osprey.deployment.run_once`).
    """

    missing: dict[str, str]
    allowed: dict[str, int]


def check_started_services(repo_root: Path, services: Mapping[str, Any]) -> StartCheck:
    """Which of *services* a start that returned has not left running or done.

    A start that returns has handed every service to compose to run in the
    background, so each one has a running container afterwards. A service
    declared run-once (:mod:`~osprey.deployment.run_once`) has exited instead:
    a ``must-succeed`` one is done when a container of it exited 0, a
    ``may-fail`` one when a container of it exited at all. A service that
    declares nothing is never taken for run-once. A ``restarting`` container is
    not running.

    This deployment's containers, as :func:`_checkout_containers` claims them,
    are matched to their service by the label compose stamps on every container
    it creates.

    :param repo_root: The deployment repo that was started.
    :param services: The ``services`` mappings the start handed to compose, merged.
    :return: The services not left running or done, and the ``may-fail`` ones
        that exited non-zero.
    :raises RuntimeError: The containers could not be listed.
    :raises DeploymentRecordError: The deployment record cannot be read.
    """
    _runtime, rows = _checkout_containers(repo_root)
    declared = run_once.declarations(services)
    by_service: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        service = container_label(row, COMPOSE_SERVICE_LABEL)
        if service is not None:
            by_service.setdefault(service, []).append(row)

    missing: dict[str, str] = {}
    allowed: dict[str, int] = {}
    for name in services:
        service = str(name)
        seen = by_service.get(service, [])
        if any(_row_is_running(row) for row in seen):
            continue
        codes = [code for code in map(run_once.exit_code, seen) if code is not None]
        if service in declared and 0 in codes:
            continue
        if declared.get(service) == run_once.MAY_FAIL and codes:
            allowed[service] = min(codes)
            continue
        states = [_row_state(row) for row in seen]
        missing[service] = ", ".join(sorted(set(states))) if states else "no container"
    return StartCheck(missing, allowed)


def _started_services(
    config: dict, compose_files: Sequence[str | Path], repo_root: Path
) -> dict[str, Any]:
    """Every service a start hands to compose: the rendered files' and the web stack's.

    Relative entries of *compose_files* are resolved against *repo_root*, as the
    compose invocation resolves them, and merged by :func:`merged_services`.
    The web stack's services are the keys its renderer names
    (:func:`~osprey.deployment.web_terminals.render.web_stack_service_names`),
    from the config alone: the start writes ``docker-compose.web.yml`` only once
    its secrets and directories are provisioned, after this answer is recorded.
    They are merged with no spec of their own because the overlay declares
    nothing the run-once rule reads.
    """
    files = [
        repo_root / path if not Path(path).is_absolute() else Path(path) for path in compose_files
    ]
    mappings: list[Mapping[Any, Any]] = [rendered_compose_services(file) or {} for file in files]
    if _web_terminals_enabled(config):
        mappings.append({name: {} for name in web_stack_service_names(config).names()})
    return merged_services(mappings)


def merged_services(mappings: Sequence[Mapping[Any, Any]]) -> dict[str, Any]:
    """Compose ``services`` *mappings*, merged as compose merges its ``-f`` list.

    A service several mappings define is merged key by key, the later mapping
    winning; its ``labels`` are merged label by label, as compose merges them,
    so the labels the build adds do not drop the ones the service's own
    template sets.
    """
    started: dict[str, Any] = {}
    for mapping in mappings:
        for name, spec in mapping.items():
            earlier = started.get(name)
            if isinstance(earlier, Mapping) and isinstance(spec, Mapping):
                labels = {**run_once.service_labels(earlier), **run_once.service_labels(spec)}
                spec = {**earlier, **spec, **({"labels": labels} if labels else {})}
            started[name] = spec
    return started


def merged_compose_services(files: Sequence[Path]) -> dict[str, Any]:
    """The ``services`` of rendered compose *files*, merged by :func:`merged_services`.

    A file that cannot be read adds nothing.
    """
    return merged_services([rendered_compose_services(file) or {} for file in files])


def _refuse_services_not_running(
    config: dict, compose_files: Sequence[str | Path], repo_root: Path
) -> None:
    """Fail a start that returned unless every service it started is running or done.

    Done is a run-once service's end (:func:`check_started_services`); a
    ``may-fail`` one that exited non-zero is reported and does not fail it.

    :raises ServicesNotRunningError: Some service is neither running nor done.
    :raises RuntimeError: The containers could not be listed, so nothing is verified.
    """
    services = _started_services(config, compose_files, repo_root)
    try:
        found = check_started_services(repo_root, services)
    except (RuntimeError, DeploymentRecordError, OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"could not verify the start: {exc}") from exc
    for service, code in found.allowed.items():
        _warn_fact(
            f"run-once service {service} exited {code}",
            f"it is declared {run_once.RUN_ONCE_LABEL}={run_once.MAY_FAIL}, so the start goes on",
            f"run `osprey logs {service}` to see why",
        )
    if found.missing:
        raise ServicesNotRunningError(found.missing)
    _report_step("every service is running or done")


#: Why a ``down`` sweeps by label when ``build/`` holds no compose files.
_NO_COMPOSE_FILES = f"compose files in {BUILD_DIRNAME}/"


def _down_by_label(
    config: dict | None,
    repo_root: Path,
    *,
    runtime: str | None = None,
    missing: str = _NO_COMPOSE_FILES,
) -> None:
    """Stop this repo's containers by label, when ``build/`` cannot say which.

    The recovery path for a deployment whose ``build/`` was wiped (or never
    re-rendered) while its stack was running. Without it those containers are
    unreachable by any OSPREY verb: ``compose down`` needs the compose files
    that declared them, and they are exactly what is missing.

    What it removes and what it leaves:

    * containers labelled for THIS checkout only — stopped, then removed, so a
      published host port is released the way a ``compose down`` releases it;
    * volumes are kept, exactly as a ``compose down`` keeps them. Destroying
      state stays ``osprey reset``'s job;
    * the compose network is left in place. Nothing labels a network with the
      repo identity, so it cannot be selected here; the next ``osprey up``
      reuses it.

    Honest limit, and it is the reason this function says so out loud: labels
    are applied at container CREATE time. A stack started before OSPREY labelled
    its containers carries no ``com.osprey.repo-id`` at all and is invisible
    here — it stays running, and nothing about that is inferable from a silent
    "done".

    Args:
        config: The rendered config when there is one, for runtime selection
            only. ``None`` when ``build/`` holds no config at all, which is the
            case this path most exists for.
        repo_root: The deployment repo whose containers are to be stopped.
        runtime: The runtime the last start recorded. ``None`` when there is
            no record, and the runtime is the one ``config`` selects.
        missing: What the ``down`` lacked that sent it here, as the facts
            this path reports name it.

    Raises:
        RuntimeError: When the runtime cannot list, stop or remove them.
    """
    if runtime is None:
        # get_runtime_command answers with a COMPOSE argv (["docker", "compose"]);
        # the label sweep is plain-runtime work, so it takes the binary off the
        # front rather than resolving a runtime a second way.
        runtime = get_runtime_command(config)[0]
    label_filter = _repo_label_filter(repo_root)

    listing = subprocess.run(
        [runtime, "ps", "-aq", "--filter", label_filter],
        capture_output=True,
        text=True,
        check=False,
    )
    if listing.returncode != 0:
        raise RuntimeError(
            f"Could not list this deployment's containers: `{runtime} ps` exited "
            f"{listing.returncode}. {(listing.stderr or '').strip()}"
        )

    container_ids = listing.stdout.split()
    if not container_ids:
        _report_fact(f"nothing to stop: no {missing} and no containers labelled for this repo")
        if missing != _NO_COMPOSE_FILES:
            return
        # The caveat stays in the transcript at the level it always had: the
        # label is applied at CREATE time, so a stack started before this
        # repo's containers were labelled is invisible to the sweep above.
        logger.key_info(
            f"There are no compose files in {repo_root / BUILD_DIRNAME} to run a "
            f"`down` from, and no container carries "
            f"{label_filter.removeprefix('label=')}. Containers get that label when "
            "they are created, so a stack started before this repo's containers were "
            "labelled is not visible here and may still be running. `osprey build` "
            "restores build/, after which `osprey down` works normally."
        )
        return

    _report_fact(
        f"no {missing}; stopping the {len(container_ids)} "
        "container(s) labelled for this repo instead (volumes and the compose "
        "network are kept)"
    )

    _stop_and_remove(runtime, container_ids)

    # The recovery path reports what it did for the same reason the compose path
    # does: without it, a `down` that fell back to labels closes its phase with a
    # bare ✓ and never says that anything was found, let alone how much.
    _report_step(f"removed {len(container_ids)} labelled container(s)")


def _stop_and_remove(runtime: str, targets: Sequence[str]) -> None:
    """Stop, then remove, *targets* — the two steps ``compose down`` performs.

    In that order, so containers get their shutdown grace period rather than
    the SIGKILL a bare ``rm -f`` would deliver.

    Raises:
        RuntimeError: When the runtime cannot stop or remove them.
    """
    for verb in ("stop", "rm"):
        cmd = [runtime, verb, *targets]
        logger.debug(f"Running command:\n    {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"`{runtime} {verb}` failed (exit {result.returncode}) — this "
                f"deployment's containers may still be running. "
                f"{(result.stderr or '').strip()}"
            )


def _down_recorded_services(
    repo_root: Path, runtime: str, project: str, services: Sequence[str]
) -> None:
    """Stop the services the last start recorded, when ``build/`` cannot say which.

    The selection is the containers compose labelled as one of *services* in
    *project*, minus those another checkout created (:func:`claims_row`
    decides), so a container that carries no repo id is stopped when its
    service is recorded. A container of the project whose service the record
    does not name is never stopped, nor is one of another project. Volumes and
    the compose network are kept, as a ``compose down`` keeps them.

    Args:
        repo_root: The deployment repo whose containers are to be stopped.
        runtime: The runtime the last start recorded.
        project: The compose project the last start recorded.
        services: The compose services the last start recorded.

    Raises:
        RuntimeError: When the runtime cannot list, stop or remove them.
    """
    try:
        rows = _project_containers(runtime, project)
    except (RuntimeError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not list this deployment's containers: {exc}") from exc

    recorded = set(services)
    repo_id = repo_identity(repo_root)
    targets: list[str] = []
    foreign = unrecorded = 0
    for row in rows:
        if not claims_row(
            row_repo_id=container_label(row, REPO_ID_LABEL),
            row_project=project,
            project=project,
            repo_id=repo_id,
        ):
            foreign += 1
        elif container_label(row, COMPOSE_SERVICE_LABEL) in recorded:
            targets.append(first_container_name(row))
        else:
            unrecorded += 1

    if foreign:
        _report_fact(
            f"left {foreign} container(s) of compose project {project} "
            "that another checkout created"
        )
    if unrecorded:
        _report_fact(
            f"left {unrecorded} container(s) of compose project {project} "
            "that the last start did not record"
        )
    if not targets:
        _report_fact(
            f"nothing to stop: no {_NO_COMPOSE_FILES} and no container of a service "
            "the last start recorded"
        )
        return

    _report_fact(
        f"no {_NO_COMPOSE_FILES}; stopping the {len(targets)} container(s) of the "
        "services the last start recorded instead (volumes and the compose network "
        "are kept)"
    )
    _stop_and_remove(runtime, targets)
    _report_step(f"removed {len(targets)} container(s)")


def down_deployment(
    repo_root: Path | str, *, runtime: str | None = None, project: str | None = None
) -> None:
    """Stop a deployment repo's stack, keeping every volume.

    The four-zone stop path, and the mirror of :func:`up_as_built`: it acts on
    what a build left in ``build/`` and renders nothing. Where a missing compose
    file could be re-rendered from ``profile.yml``, this refuses to render at
    stop time — the compose files that declared
    the running containers are a fact about the past, and re-deriving them from
    a since-edited profile can only produce a ``down`` aimed at a stack that was
    never started. :func:`_down_by_label` covers that case instead.

    Order matters, and it is web-stack-first. A web-terminal deployment runs two
    compose invocations against one project, so the services ``down`` does not
    carry ``docker-compose.web.yml`` in its ``-f`` list and would leave the web
    containers running beside a stopped services stack, still holding their
    host-global names (``<project>-nginx``, ``<project>-web-<user>``) and ports.

    Volumes are never removed, on either path. Per-user terminal state, the
    databases, the artifact store: all of it survives a ``down`` and is
    ``osprey reset``'s to destroy, deliberately and with a confirmation.

    A stopped stack hands the record back to the host: the ``stack-owner``
    marker goes, and the next host session starts the host-local agent-record.

    Unlike the legacy path this does not ``execvpe``-replace the process: the
    label fallback runs after the compose invocation on the same call, and
    :func:`restart_deployment` needs to still be here afterwards to start the
    stack again.

    The stop acts on what the last start drove: the runtime and compose project
    the deployment record holds, whatever the setting or a later rebuild says
    now. With no record nothing names a compose project to stop, so only the
    label sweep runs. A caller that already holds the pair — a reset stopping
    the project its plan printed — passes both, and the record is not read.

    With no compose files, a record that names its services selects those
    services' containers in the recorded project
    (:func:`_down_recorded_services`); a record that names none, and a caller
    that passes the pair, get the repo-label sweep (:func:`_down_by_label`).

    While another copy of this repo holds the compose project, the stop is
    refused, as ``up`` and ``restart`` refuse: the two copies share the name,
    so a stop from here would stop that copy's containers too. The check runs
    wherever a compose project is named — from the record or by the caller —
    and fails closed: a runtime that cannot list the project stops nothing.

    Args:
        repo_root: The deployment repo — the directory holding ``profile.yml``.
        runtime: The runtime to stop with, given together with ``project``.
        project: The compose project to stop, given together with ``runtime``.

    Raises:
        DeploymentRecordError: The record is read and is unreadable; the
            message names ``osprey reset`` as the remedy.
        ValueError: Only one of ``runtime`` and ``project`` is given.
        ForeignCheckoutError: When another copy of this repo's containers hold
            the project name. Nothing is stopped.
        RuntimeError: When the runtime does not answer, cannot list the
            project's containers (nothing is stopped), or the compose
            ``down``, or the label sweep standing in for it, fails.
    """
    repo_root = Path(repo_root)
    if (runtime is None) != (project is None):
        raise ValueError("runtime and project are given together or not at all")
    config_path = as_built_config_path(repo_root)
    config = (
        load_project_config(str(config_path), wrap_errors=True) if config_path.is_file() else None
    )
    if runtime is None or project is None:
        try:
            record = read_deployment_record(repo_root)
        except DeploymentRecordError as exc:
            raise DeploymentRecordError(f"{exc} — osprey reset removes it") from exc
        if record is None:
            _down_by_label(config, repo_root, missing="deployment record")
            _hand_record_back_to_host(config, repo_root)
            return
        runtime, project = record.runtime, record.compose_project
        recorded_services = record.compose_services
    else:
        recorded_services = None

    is_running, error_msg = verify_runtime_is_running(config, runtime=runtime)
    if not is_running:
        raise RuntimeError(error_msg)
    _refuse_stop_over_another_copy(config, repo_root, runtime=runtime, project=project)
    compose_files = as_built_compose_files(config, repo_root) if config else []

    if config and _web_terminals_enabled(config):
        # The refusal is caught, not propagated: a `down` whose compose provider
        # is unsupported must still reach the label sweep below, which talks to
        # the container runtime directly and is the whole recovery path for a
        # deployment compose cannot act on. When there ARE compose files the
        # same refusal is raised again below — this only keeps it from
        # pre-empting the fallback.
        try:
            provider = _compose_provider(config, runtime=runtime)
            deploy_down_web_terminals(
                config,
                os.environ.copy(),
                _env_file_args(repo_root, provider),
                provider=provider,
                repo_root=repo_root,
                runtime=runtime,
                project=project,
            )
        except UnsupportedComposeProviderError as exc:
            logger.warning(
                "Skipping the web-terminal stack's compose teardown: %s\n"
                "  Its containers carry this deployment's own label, so the sweep "
                "below removes them if there is nothing else to stop.",
                exc,
            )

    if not compose_files:
        if recorded_services is not None:
            _down_recorded_services(repo_root, runtime, project, recorded_services)
        else:
            _down_by_label(config, repo_root, runtime=runtime)
        _hand_record_back_to_host(config, repo_root)
        return

    provider = _compose_provider(config, runtime=runtime)

    cmd = compose_base_cmd(
        with_plain_progress([runtime, "compose"], provider=provider),
        compose_files,
        repo_root,
        _env_file_args(repo_root, provider),
        provider,
    )
    cmd.append("down")

    logger.debug(f"Running command:\n    {' '.join(cmd)}")
    # Captured, not streamed: the phase line this runs under is only readable if
    # compose's own output goes to the spool instead of the same terminal. The
    # pinned COMPOSE_PROJECT_NAME reaches compose through `env=` — unpinned,
    # `down` targets the shared "services" project rather than this deploy's.
    result = run_captured(
        cmd,
        env=runtime_env(
            config,
            {**os.environ, **compose_provider_env(provider, repo_root)},
            project=project,
        ),
        spool_name="compose-down",
        repo_root=repo_root,
        check=False,
    )
    if getattr(result, "returncode", 0):
        # check=False and raise here, rather than letting run_captured raise:
        # a failed `down` has a specific consequence to state. The reporter
        # already holds the spool path, so the failure line replays it.
        raise RuntimeError(
            f"`compose down` failed (exit {result.returncode}) — this deployment's "
            "containers may still be running."
        )
    _report_step("containers stopped")
    _hand_record_back_to_host(config, repo_root)


def restart_deployment(
    repo_root: Path | str,
    *,
    detached: bool = False,
    dev_mode: bool = False,
    keep_archiver_base: bool = False,
    reuse_stores: bool = False,
) -> None:
    """Stop this deployment and start it again from ``build/``.

    ``down`` then ``up``, not ``compose restart``. The difference is the whole
    point of the change: ``compose restart`` restarts each container against the
    definition it was CREATED with, so a rebuilt image, an edited compose file
    or a newly minted token reaches nothing until something recreates the
    container. This recreates them, which is what an operator who typed
    ``restart`` after a build is asking for.

    It starts ``build/`` as built, and re-renders nothing from ``profile.yml``,
    exactly like :func:`up_as_built` — including the one documented exception:
    a web-terminal deployment re-renders that stack's compose file, nginx
    config and landing page at every start, because those three follow the user
    roster rather than the build. The drift gate lives in the CLI, ahead of this
    call.

    The order inside is deliberate. Everything the start would refuse is read
    and settled BEFORE the ``down``, so a restart that cannot start does not
    stop the running stack on its way to saying so.

    Service tokens are re-minted on the way back up, into the repo's own
    ``.env`` — the same file every compose invocation is pointed at — because
    the start half is :func:`_start_as_built` unchanged.

    Args:
        repo_root: The deployment repo.
        detached: Run in detached mode.
        dev_mode: Stage the local osprey checkout into the images.
        keep_archiver_base: Leave a mismatched archiver base in place instead
            of rebuilding it (see :func:`_stage_archiver_store`).

    Raises:
        NoRenderedBuildError: When ``build/`` holds nothing to start. Nothing is
            stopped.
        BuildRenderedElsewhereError: When ``build/`` was rendered for another
            checkout. Nothing is stopped.
        ForeignCheckoutError: When another copy of this repo's containers hold
            the project name. Nothing is stopped.
        RuntimeError: From the preflights or from the stop itself.
    """
    repo_root = Path(repo_root)
    config, compose_files, exposed = _resolve_as_built_inputs(repo_root, dev_mode=dev_mode)

    # Before the stop: a `down` from here would stop another copy's containers
    # on the way to a start that is refused anyway.
    _refuse_foreign_checkout(config, repo_root)

    # BEFORE the stop, unlike every other start path, and that ordering is the
    # whole point: `down` removes the store containers, and a removed container
    # takes with it the only host-side copy of the credential its data volume
    # was initialized with. Run at the usual point — after the stop, inside
    # `_start_as_built` — this check would report every stale volume as
    # unrecoverable, having itself destroyed the evidence moments earlier.
    # Nothing is minted yet here, so the set is the one a mint *would* generate.
    env_path = repo_root / COMPOSE_ENV_FILENAME
    _preflight_stale_store_volumes(
        config,
        _volume_initialized_vars_that_would_be_minted(config, env_path),
        env_path,
        reuse_stores=reuse_stores,
    )

    down_deployment(repo_root)
    _start_as_built(
        repo_root,
        config,
        compose_files,
        exposed,
        detached=detached,
        dev_mode=dev_mode,
        keep_archiver_base=keep_archiver_base,
        reuse_stores=reuse_stores,
    )
