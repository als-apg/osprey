"""Service injectors — wire deploy-time containers into a built project.

Each injector copies a bundled compose template into ``<project>/services/``,
writes the matching ``services.<name>`` block into ``config.yml`` (and
registers it in ``deployed_services``), and prints a post-build hint. The
injectors pair 1:1 with the service dataclasses in
:mod:`osprey.cli.build_profile_schema` (``DispatchConfig``, ``BlueskyConfig``,
``BlueskyWebConfig``, ``OptimizerWebConfig``, ``VAConfig``, ``NextcloudBridgeProfileConfig``,
``GChatBridgeProfileConfig``, ``TeamsBridgeProfileConfig``,
``SlackBridgeProfileConfig``) plus
``VAArchiverConfig``, whose block lives in
:mod:`osprey.cli.build_profile_archiver`.
``_copy_service_templates`` / ``_inject_profile_services`` handle the framework
and facility-declared service templates.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from osprey.agent_record.config import HISTORY_SERVICE, history_page_deployed
from osprey.apps.errors import AppManifestError, Violation
from osprey.apps.projection import APP_CONFIG_FILE, project_deployment, project_login
from osprey.bluesky_bridge_connection import LANE_KEYS, LANE_ONE, SECOND_LANE_KEYS
from osprey.cli.build_profile_presets import bundled_services_dir, resolve_service_template
from osprey.cli.build_profile_schema import (
    AppEntry,
    McpServerDef,
    ServiceDef,
    osprey_declares_binding,
)
from osprey.deployment.compose_generator import (
    AGENT_RECORD_TEMPLATE_DIR,
    ARCHIVE_JOB_TEMPLATE_DIR,
    SERVICES_DIR,
    TEMPLATE_FILENAME,
)
from osprey.deployment.graphdb_service import (
    DEFAULT_TTL_PATH,
    GRAPHDB_SERVICE_NAME,
    GRAPHDB_TTL_PATH_CONFIG_KEY,
)
from osprey.deployment.host_binding import (
    BIND_ENV_KEY,
    BUNDLED_HOST_BINDINGS,
    LISTENS_KEY,
    osprey_owns_binding,
)
from osprey.deployment.web_terminals.roster import (
    CHANGE_PROPOSALS_PANEL_ID,
    LIVE_SWITCHES_PANEL_ID,
)
from osprey.interfaces.change_proposals import PREPARE_BUDGET_S
from osprey.optimizer_connection import OPTIMIZER_PANEL_READ_TIMEOUT_S
from osprey.repo_layout import entry as root_entry
from osprey.utils.config_writer import (
    anchored_append,
    anchored_put,
    config_update_fields,
    load_config_document,
    save_config_document,
)
from osprey.utils.facility import facility_name as identity_name
from osprey_connectors import types as connector_types
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.logger import get_logger
from osprey_connectors.standin import STANDIN_PORT_KEY

if TYPE_CHECKING:
    from osprey.apps.agents import AppAgent
    from osprey.apps.manifest import AppManifest
    from osprey.apps.rules import LoginSelection
    from osprey.cli.build_profile import (
        BlueskyConfig,
        BlueskyWebConfig,
        DispatchConfig,
        GChatBridgeProfileConfig,
        NextcloudBridgeProfileConfig,
        OptimizerConfig,
        OptimizerWebConfig,
        SlackBridgeProfileConfig,
        TeamsBridgeProfileConfig,
        VAConfig,
    )
    from osprey.cli.build_profile_archiver import VAArchiverConfig
    from osprey.cli.build_profile_model import BuildProfile
    from osprey.cli.build_profile_schema import ChangeProposalsConfig

logger = get_logger("build")


#: A ``dispatch_target`` that names a worker by the compose service name the
#: bundled ``dispatch_worker`` template renders (``dispatch-worker-<N>``). The
#: port in such a target is a FRAMEWORK port — it is whatever that container
#: binds — so it has to move with ``deployment.port_base`` like every other one.
#: A target naming any other host is the facility's own routing decision and is
#: left exactly as authored.
_BUNDLED_WORKER_TARGET_RE = re.compile(
    r"^(?P<prefix>https?://dispatch-worker-(?P<index>\d+):)(?P<port>\d+)(?P<suffix>/.*)?$"
)


def graphdb_corpus_fill(config: Mapping[str, Any]) -> dict[str, str]:
    """Return the corpus key a ``services.graphdb`` block leaves unspelled.

    Every render with a graph store seeds it from the graph view the build
    writes, :data:`~osprey.deployment.graphdb_service.DEFAULT_TTL_PATH`. A
    profile that names a corpus of its own keeps it: the fill supplies the key
    only where the profile's block does not address it.

    Args:
        config: A profile's ``config:`` overlay, in either spelling -- dotted
            keys, nested mappings, or a mix.

    Returns:
        ``{"services.graphdb.ttl_path": DEFAULT_TTL_PATH}`` when the overlay
        carries a ``services.graphdb`` block without a ``ttl_path``, else an
        empty mapping.
    """
    from .build_profile_archiver import _expand_dotted

    services = _expand_dotted(dict(config)).get("services")
    block = services.get(GRAPHDB_SERVICE_NAME) if isinstance(services, Mapping) else None
    if not isinstance(block, Mapping) or "ttl_path" in block:
        return {}
    return {GRAPHDB_TTL_PATH_CONFIG_KEY: DEFAULT_TTL_PATH}


def _worker_port(worker_port_base: int, index: int, stride: int) -> int:
    """Return the host-side port of one dispatch worker.

    On the compose bridge every worker has its own network namespace and they
    all listen on the base port; on the host network they share one namespace,
    so the ports have to fan out. The spacing is the profile's own
    ``dispatch.worker_port_stride`` rather than a constant here, and the build
    records it in the worker's service config (host mode only) so the compose
    template and the host-port preflight derive the same ports from one declared
    rule instead of each hardcoding the step.

    Args:
        worker_port_base: Host port worker 1 publishes.
        index: 1-based worker number.
        stride: Host-port spacing between consecutive workers.

    Returns:
        ``worker_port_base + (index - 1) * stride``.
    """
    return worker_port_base + (index - 1) * stride


def _rebased_bundled_worker_target(target: Any, worker_port_base: int) -> str | None:
    """Return ``target`` with a bundled worker's port moved to this base.

    A ``dispatch_target`` pointing at ``dispatch-worker-<N>`` names a container
    this build renders, so its port is one of the deployment's own and belongs
    inside the deployment's block. The shipped triggers file spells the port at
    the layout's default base; a project that moved ``deployment.port_base``
    would otherwise route every fired trigger to a port nothing is listening on
    — a failure that appears only at the first dispatch, long after the build
    reported success.

    Bridge mode only, which is why the port is the base for every worker rather
    than a strided one: each bridge worker owns a network namespace and listens
    on the base port inside it, and the DNS name is what distinguishes them.

    Args:
        target: The authored ``dispatch_target``, of whatever type the YAML
            produced.
        worker_port_base: The base port the workers bind, already resolved from
            this deployment's ``deployment.port_base``.

    Returns:
        The rewritten target, or ``None`` when there is nothing to rewrite —
        the value is not a string, does not name a bundled worker, or already
        carries this port. Returning ``None`` rather than the unchanged string
        is what keeps a facility's own target out of the round-trip entirely.
    """
    if not isinstance(target, str):
        return None
    match = _BUNDLED_WORKER_TARGET_RE.match(target)
    if match is None or match["port"] == str(worker_port_base):
        return None
    return f"{match['prefix']}{worker_port_base}{match['suffix'] or ''}"


def _user_owned_services(project_path: Path) -> set[str]:
    """Return the claimed service names from config.yml's ``scaffold.user_owned``.

    Entries use the catalog's canonical form (``services/<name>``); the
    returned set holds the bare ``<name>`` part for direct comparison with
    service keys.  Build must not refresh a claimed service template — that
    is the whole point of ``osprey scaffold claim services/<name>``.
    """
    from osprey_connectors import yaml_loader

    config_path = project_path / "config.yml"
    if not config_path.exists():
        return set()
    try:
        with open(config_path, encoding="utf-8") as fh:
            config = yaml_loader.safe_load(fh) or {}
    except Exception:
        return set()
    owned = config.get("scaffold", {}).get("user_owned", []) or []
    return {str(entry).split("/", 1)[1] for entry in owned if str(entry).startswith("services/")}


#: Build residue a packaged service template may pick up in a source checkout
#: and must never hand on to a project. A template directory holding importable
#: Python — the Teams bridge ships its Azure Functions relay source beside its
#: compose file, and the relay's own tests import that source by path — grows a
#: ``__pycache__/`` the moment those tests run, and the recursive copy below
#: would otherwise stamp one developer's byte-compiled artifacts into every
#: project built from that checkout.
_TEMPLATE_COPY_IGNORE = shutil.ignore_patterns("__pycache__")


def _refresh_service_dir(src_dir: Path, dest_dir: Path, name: str, owned: set[str]) -> bool:
    """Copy a packaged service template into the project, honoring claims.

    Returns True when the template was (re)copied, False when the service is
    user-owned and the project copy was left untouched.
    """
    if name in owned:
        logger.debug(
            "  ⏭  services/%s is user-owned. The project copy was left untouched (scaffold claim).",
            name,
        )
        return False
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(src_dir, dest_dir, ignore=_TEMPLATE_COPY_IGNORE)
    return True


#: Shared Jinja partials sitting at the packaged ``services/`` root — macro
#: files a service compose template may import. Underscore-prefixed by
#: convention, which is exactly what separates them from the root compose
#: template beside them, and what lets a future partial ship without a code
#: change here.
_SHARED_SERVICE_PARTIALS = "_*.j2"


def _copy_shared_service_partials(dest_services_root: Path) -> int:
    """Copy the shared template partials into a project's ``services/`` tree.

    A service compose template imports these by a path relative to the PROJECT
    root (``{% import "services/_network_axis.j2" %}``), because that is where
    the deploy-time renderer's loader is rooted. The partial therefore has to
    travel with every template that imports it: a project holding the template
    but not the partial fails the render outright, at ``osprey up`` time, with
    ``TemplateNotFound`` — long after the build that should have caught it.

    Called from every path that lands a service template, the whole-project
    build and each single-service injector alike, because an injector may run on
    its own and a project is only self-contained once the partial arrives with
    the first template that needs it. Always refreshed, never skipped when
    present: these are framework internals, not the user-editable service
    directories ``scaffold claim`` protects, so there is no claim to honor.

    Returns:
        Number of partials copied.
    """
    pkg_services = bundled_services_dir()
    if not pkg_services.is_dir():
        return 0

    partials = sorted(pkg_services.glob(_SHARED_SERVICE_PARTIALS))
    for partial in partials:
        shutil.copy2(partial, dest_services_root / partial.name)
    return len(partials)


#: The keys on a `services.<name>` block that belong to the AUTHOR rather than
#: to the injector that writes the block. No injector derives them: `env` is a
#: name list, `network` is the attachment the service's template renders,
#: `http` is what the deploy summary prints, and `listens` / `bind_env` say what
#: the service binds on the host network. The image keys name the image a
#: container runs in place of the one OSPREY builds or pins, and the compose
#: templates read them off the block. Everything else an injector puts there
#: it derives from its own profile block (a port, a trigger, a path), so
#: replacing the block wholesale is right for those and wrong for these.
_AUTHORED_SERVICE_KEYS = (
    "env",
    "network",
    "http",
    LISTENS_KEY,
    BIND_ENV_KEY,
    "image",
    "tiled_image",
    "redis_image",
)

#: Service key of the second virtual accelerator a deployment stands up as its
#: ``live`` target. Derived from the dotted path every READER of the stand-in
#: walks, so the writer here and the honesty predicate that decides whether an
#: endpoint is a stand-in cannot end up naming different keys.
_STANDIN_SERVICE_KEY = STANDIN_PORT_KEY.split(".")[1]

#: The same service under the name its CONTAINER answers to. Compose service
#: keys are the hyphenated form of the config key — the VA compose template
#: renders each instance as ``instance_key | replace('_', '-')`` — and that is
#: the name in-network consumers dial over Channel Access. Derived from the
#: config key rather than typed out, so the two spellings of one service cannot
#: drift apart.
_STANDIN_COMPOSE_SERVICE = _STANDIN_SERVICE_KEY.replace("_", "-")

#: Service keys that deliberately deploy ANOTHER service's compose template
#: instead of shipping one of their own. ``standin`` is a second INSTANCE
#: of the virtual accelerator — one template directory, one ``path``, two
#: containers — so :func:`_copy_service_templates` resolves its source through
#: the service it shares rather than warning that a `services/standin/`
#: template it was never meant to have is missing.
_SHARED_SERVICE_TEMPLATE = {_STANDIN_SERVICE_KEY: "virtual_accelerator"}


def _compose_bind_source(path: str) -> str:
    """Spell a host path so compose's short volume syntax reads it as a bind.

    Compose takes a source as a host path only when it starts with ``.``, ``/``
    or ``~`` (or is absolute); a bare relative path such as ``plans/`` is read
    as a named volume, and an undefined one fails ``osprey up``. Such a path is
    ``./``-prefixed, which resolves it against the compose project directory
    (the repo root); every other spelling is already a bind and passes through.
    """
    return path if path.startswith((".", "~")) or os.path.isabs(path) else f"./{path}"


def _carry_authored_keys(services: Any, name: str, block: dict[str, Any]) -> dict[str, Any]:
    """Carry an author-written key across an injector's whole-block replacement.

    Every dedicated injector installs its ``services.<name>`` block with
    :func:`~osprey.utils.config_writer.anchored_put`, which is a whole-VALUE
    assignment: whatever stood at that key is gone. That is deliberate for the
    keys the injector derives (the block is regenerated from the profile on
    every build, and a stale port left behind would be worse than none), but the
    author's per-service axes (:data:`_AUTHORED_SERVICE_KEYS`) are not derived
    from anything — the author wrote them, in one of two spellings, and both of
    them land in this same block *before* the injectors run:

    * nested — ``services.<name>.config.<key>``, written by
      :func:`_inject_profile_services`;
    * dotted — ``config: {"services.<name>.<key>": ...}``, merged by
      ``build_cmd._apply_config_overrides``.

    So without this the services that have a dedicated injector accept the
    declaration at validation, write it to ``config.yml``, and then silently drop
    it a few steps later — the author sees no error and no effect, which is the
    failure the dispatch-pair rejection exists to prevent, one layer wider. The
    templates and readers consult exactly these keys on the block, so carrying
    them forward is all that is needed for those services to behave like the
    services with no injector at all.

    Copied by reference and only when present, so a service that declares
    nothing gains nothing: no authored key appears in any config.yml that did
    not already carry one.

    A key the new block already carries is left alone, which is what keeps this
    usable from :func:`_inject_profile_services` too. That injector builds its
    block from ``svc_def.config`` — the nested spelling — while the dotted one
    is already sitting in the block being replaced, so a rule of "carry
    unconditionally" would silently promote the dotted spelling over the nested
    one for every profile service. Filling only the gap leaves the existing
    precedence exactly where it was and fixes only the case where the value
    would otherwise be lost.

    Args:
        services: The ``services`` mapping being written into (a ruamel
            ``CommentedMap`` in practice), holding whatever earlier steps wrote.
        name: The service key about to be replaced.
        block: The freshly built block. Mutated in place and returned, so this
            wraps an ``anchored_put`` argument without restructuring the caller.

    Returns:
        ``block``, with any authored key the previous block carried and the new
        one does not.
    """
    previous = services.get(name) if hasattr(services, "get") else None
    if not isinstance(previous, Mapping):
        return block
    for key in _AUTHORED_SERVICE_KEYS:
        if key in previous and key not in block:
            block[key] = previous[key]
    return block


def _copy_service_templates(project_path: Path) -> int:
    """Copy service compose templates from the OSPREY package into the project.

    Copies each service's compose template directory from the package to the
    project's ``services/`` tree for the UNION of ``deployed_services`` and
    every service merely DECLARED under ``services:`` that ships a package
    template.  This makes the project self-contained so that ``osprey up``
    works directly from the deployment repo, and — crucially — bundles
    opt-in add-ons (declared but not deployed) so they can be switched on later
    via a ``deployed_services`` edit + ``osprey up`` without rebuilding.
    A bundled-but-not-deployed template is inert until deployed.

    Returns:
        Number of service template directories copied.
    """
    config_path = project_path / "config.yml"
    if not config_path.exists():
        return 0

    config = load_config_document(config_path)

    # Locate the package's service templates directory
    pkg_services = bundled_services_dir()

    if not pkg_services.is_dir():
        logger.warning("Service templates directory not found. Skipping the service copy.")
        return 0

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)

    # Always copy the root compose template so `osprey up` works even
    # for presets with no deployed_services (the renderer references it
    # unconditionally; without it deploy fails with TemplateNotFound).
    root_template = pkg_services / TEMPLATE_FILENAME
    if root_template.exists():
        shutil.copy2(root_template, dest_services_root / TEMPLATE_FILENAME)

    services_config = config.get("services", {})

    # Bundle the UNION of deployed services and every service merely DECLARED
    # under `services:`.  deployed_services come first (preserving prior
    # behavior exactly), then any declared key not already present.  Bundling a
    # declared-but-not-deployed template keeps it inert until deployed, so
    # opt-in add-ons can be turned on later via a `deployed_services` edit +
    # `osprey up`, no rebuild.
    deployed = [str(s) for s in config.get("deployed_services", [])]
    names = list(deployed)
    for declared in services_config:
        name = str(declared)
        if name not in names:
            names.append(name)
    # The history page is never a deployed_services entry: it is rendered
    # exactly when the web terminals sign people in.
    if history_page_deployed(config) and HISTORY_SERVICE not in names:
        names.append(HISTORY_SERVICE)
        deployed.append(HISTORY_SERVICE)
    # The agent record is derived and always deployed: it is never a
    # deployed_services entry, and every deployment renders it.
    if AGENT_RECORD_TEMPLATE_DIR not in names:
        names.append(AGENT_RECORD_TEMPLATE_DIR)
        deployed.append(AGENT_RECORD_TEMPLATE_DIR)
    # The archive job's template travels with every project, like the agent
    # record's: whether its compose file is rendered is decided at the render,
    # from the store the deployment runs and the plots its facility declares.
    if ARCHIVE_JOB_TEMPLATE_DIR not in names:
        names.append(ARCHIVE_JOB_TEMPLATE_DIR)

    if not names:
        return 0

    deployed_set = set(deployed)
    owned = _user_owned_services(project_path)

    count = 0
    copied: set[Path] = set()
    for name in names:
        # Resolve package source directory
        parts = name.split(".")
        if parts[0] == "osprey" and len(parts) == 2:
            src_dir = pkg_services / parts[1]
        elif len(parts) == 1:
            # A second instance of another service resolves to THAT service's
            # template; every other key names its own.
            src_dir = pkg_services / _SHARED_SERVICE_TEMPLATE.get(name, name)
        else:
            logger.warning(
                "Skipping service %r. Its name is not a supported spelling for a template copy.",
                name,
            )
            continue

        if not src_dir.is_dir():
            # A declared-but-not-deployed service may legitimately ship no
            # package template (e.g. facility-injected elsewhere) — skip it
            # silently.  Only warn when a *deployed* service is missing its
            # template, which would break `osprey up`.
            if name in deployed_set:
                logger.warning("No package template for service %r at %s", name, src_dir)
            continue

        # Determine destination from the service config's path field
        svc_config = services_config.get(parts[-1], {})
        dest_rel = svc_config.get("path", f"./services/{parts[-1]}")
        dest_dir = project_path / dest_rel.lstrip("./")
        if dest_dir in copied:
            # Two keys sharing one template directory (a service and a second
            # instance of it): the first key already refreshed it, and a second
            # rmtree/copytree of the same content would only double the count.
            continue
        copied.add(dest_dir)

        # The claim is on the DIRECTORY, so a second instance is protected by
        # the claim on the service whose template it shares, not by one under
        # its own name.
        if _refresh_service_dir(src_dir, dest_dir, src_dir.name, owned):
            count += 1

    return count


def _inject_profile_services(
    profile_dir: Path, project_path: Path, services: dict[str, Any]
) -> int:
    """Copy facility-defined service templates and register them in config.yml.

    For each service declared in the profile's ``services:`` section:
    1. Copies the template directory to ``{project}/services/{name}/``, resolving
       ``template: osprey.<name>`` to the framework's bundled template and any
       other value relative to the profile directory
    2. Writes ``services.{name}`` config entries to config.yml
    3. Appends the service to ``deployed_services``

    This lets facilities define their own containers (Typesense, Redis, etc.)
    alongside OSPREY's built-in services (PostgreSQL).

    Returns:
        Number of profile services injected.

    Raises:
        BuildProfileError: A service's template resolves to no source directory.
    """

    if not services:
        return 0

    config_path = project_path / "config.yml"
    if not config_path.exists():
        return 0

    config = load_config_document(config_path)

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    owned = _user_owned_services(project_path)

    count = 0
    for name, svc_def in services.items():
        source = resolve_service_template(profile_dir, svc_def.template)
        refusal = source.refusal(name)
        if refusal is not None:
            # Validation has already refused a template that resolves to no
            # source directory; reaching one here is a broken invariant, not a
            # skippable service.
            raise BuildProfileError(refusal)
        src_dir = source.path

        # Copy template directory (skipped for claimed services)
        dest_dir = dest_services_root / name
        _refresh_service_dir(src_dir, dest_dir, name, owned)

        # Register service config in config.yml
        if "services" not in config:
            config["services"] = {}
        svc_config = {"path": f"./services/{name}"}
        svc_config.update(svc_def.config)
        anchored_put(
            config["services"], name, _carry_authored_keys(config["services"], name, svc_config)
        )

        # Add to deployed_services
        deployed = config.get("deployed_services", [])
        if name not in [str(s) for s in deployed]:
            anchored_append(deployed, name)
            config["deployed_services"] = deployed

        count += 1

    save_config_document(config_path, config)

    return count


def project_app_services(
    build_profile: BuildProfile, manifests: Iterable[AppManifest]
) -> dict[str, ServiceDef]:
    """The profile's applications as ``services:`` entries, their ports cleared.

    The projection is handed the profile as one mapping carrying its ``apps:``
    block and resolved port base, and the ports the profile already spends.

    Args:
        build_profile: The resolved profile.
        manifests: The deployment's validated manifests.

    Returns:
        One entry per projected container, by service key.

    Raises:
        AppManifestError: A projected port collides, or the facility band is full.
    """
    config = {
        **build_profile.config,
        "apps": {
            name: {**asdict(entry), "services": _axes_as_written(entry)}
            for name, entry in build_profile.apps.items()
        },
        "deployment": {"port_base": build_profile._resolved_port_base()},
    }
    services = project_deployment(
        manifests, config, claimed_ports=frozenset(build_profile._claimed_ports().values())
    )["services"]
    collisions = build_profile.projected_port_collisions(services)
    if collisions:
        raise AppManifestError.from_violations(
            [
                Violation(
                    services[key]["config"]["app"], f"containers.{key}.port", "port_collision", text
                )
                for key, text in collisions
            ]
        )
    return {key: ServiceDef(**entry) for key, entry in services.items()}


def _axes_as_written(entry: AppEntry) -> dict[str, dict[str, Any]]:
    """An entry's per-container axes with only the keys the profile spells."""
    return {
        key: {axis: value for axis, value in asdict(axes).items() if value is not None}
        for key, axes in entry.services.items()
    }


def write_app_configs(
    project_path: Path, build_profile: BuildProfile, services: Mapping[str, ServiceDef]
) -> None:
    """Write each projected service's ``apps.<name>.config`` to its recorded file.

    Args:
        project_path: Root of the built project.
        build_profile: The resolved profile, holding each application's config.
        services: The projected entries, each naming its application.
    """
    for key, service in services.items():
        target = project_path / SERVICES_DIR / key / APP_CONFIG_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        settings = build_profile.apps[service.config["app"]].config
        target.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


def project_app_login(
    project_path: Path,
    manifests: Iterable[AppManifest],
    ports: Mapping[str, Any],
    selection: LoginSelection,
    agents: Mapping[str, Sequence[AppAgent]] | None = None,
) -> tuple[list[str], dict[str, McpServerDef]]:
    """Write what one login's render carries of its applications into ``config.yml``.

    Args:
        project_path: Root of the built project.
        manifests: The deployment's validated manifests.
        ports: A config holding each projected ``services.<key>.port``.
        selection: This render's selection.
        agents: Each application's checked subagents, by application name.

    Returns:
        The panel ids this render adds to its own selection, and its projected
        tool servers, for the caller's panel selection and server persistence.
    """
    projected = project_login(manifests, ports, selection, agents=agents)
    overrides: dict[str, Any] = {
        f"web.panels.{pid}": block for pid, block in projected["web"]["panels"].items()
    }
    overrides.update({f"apps.{name}": block for name, block in projected["apps"].items()})
    overrides["dispatch.denied_app_tools"] = projected["dispatch"]["denied_app_tools"]
    config_update_fields(project_path / "config.yml", overrides)
    servers = {name: McpServerDef(**spec) for name, spec in projected["mcp_servers"].items()}
    return projected["web_panels"], servers


def _declare_bundled_host_bindings(
    project_path: Path, profile_dir: Path, services: Mapping[str, ServiceDef] | None
) -> None:
    """Write OSPREY's own host-binding declarations into the rendered service blocks.

    Each bundled host-capable template holds one fact about what it binds
    (:data:`~osprey.deployment.host_binding.BUNDLED_HOST_BINDINGS`), read through
    the template a block renders from, so a service keyed apart from its template
    (a projected application container) declares like any other. Writing it
    into the ``services.<name>`` block means the readers at ``osprey up`` — the
    host-port preflight, the off-host bind check — read one spelling whether
    OSPREY or a facility wrote it. A service is declared here only when OSPREY
    owns it (:func:`~osprey.cli.build_profile_schema.osprey_declares_binding`):
    a claimed service, or a facility template reusing a bundled name, declares
    its own. Claimed is read from the profile, by the same test profile
    validation applies; the render's ``scaffold.user_owned`` is registered only
    after the services are injected.

    Written only off the default, as :func:`_inject_dispatch` writes
    ``network``: only a block on the host network gains a key, and only a
    non-default one (``listens: false`` or ``bind_env``). Readers consult the
    declaration only under ``network: host``, so a bridge-mode render's
    ``config.yml`` is left untouched, and the file is saved only when something
    was written.

    Args:
        project_path: Root of the built project.
        profile_dir: Directory holding the profile, where a claimed service
            lives.
        services: The profile's ``services:`` entries and the projected ones,
            whose templates decide whether a block renders from OSPREY's own.
    """
    config_path = project_path / "config.yml"
    if not config_path.exists():
        return
    config = load_config_document(config_path)
    rendered = config.get("services")
    if not isinstance(rendered, Mapping):
        return
    services = services or {}

    wrote = False
    for key, block in rendered.items():
        if not isinstance(block, MutableMapping):
            continue
        service = services.get(key)
        if service is None:
            bundled = str(key)
            owned = osprey_declares_binding(bundled, services, profile_dir)
        else:
            bundled = service.template.removeprefix("osprey.")
            owned = osprey_owns_binding(
                bundled,
                template=service.template,
                claimed=(profile_dir / root_entry("services").path / str(key)).is_dir(),
            )
        entry = BUNDLED_HOST_BINDINGS.get(bundled)
        if entry is None or not owned:
            continue
        if ServiceDef(template="", config=dict(block)).network_mode() != "host":
            continue
        if not entry.binding.listens:
            block[LISTENS_KEY] = False
            wrote = True
        if entry.binding.bind_env is not None:
            block[BIND_ENV_KEY] = entry.binding.bind_env
            wrote = True

    if wrote:
        save_config_document(config_path, config)


def _trigger_source_types(triggers_doc: Any) -> list[str]:
    """The ``source:`` of every trigger in a loaded triggers document.

    Read leniently: a document or an entry of the wrong shape names no source
    here, and the dispatcher's own loader is what refuses it.
    """
    triggers = triggers_doc.get("triggers") if isinstance(triggers_doc, dict) else None
    if not isinstance(triggers, list):
        return []
    return [
        entry["source"]
        for entry in triggers
        if isinstance(entry, dict) and isinstance(entry.get("source"), str)
    ]


def _inject_dispatch(
    dispatch: DispatchConfig, profile_dir: Path, project_path: Path, *, facility_name: str = ""
) -> None:
    """Wire the event-dispatch feature into a built project.

    1. Resolve and copy the triggers file to ``<project>/triggers.yml``.
    2. Copy the bundled event_dispatcher + dispatch_worker compose templates
       into ``<project>/services/``.
    3. Write ``services.{event_dispatcher,dispatch_worker}`` config + register
       both in ``deployed_services``.
    4. Print a post-build hint (dashboard URL + sample curl + image prerequisite).

    The pair shares one network and one env passthrough: ``dispatch.network``
    and ``dispatch.env`` are written into BOTH service configs — the first
    because a dispatcher on the compose bridge and workers on the host network
    could not reach each other, the second because the two halves are one
    feature reading one deployment's environment. Neither is authorable on a
    half: profile validation refuses that spelling, because this function
    rewrites both blocks wholesale. The dispatcher is also handed the variables
    its triggers' sources read (``host_env`` on a trigger source), which the
    triggers file settles and the profile does not restate. On the host network the addresses
    the build emits change with it — the dispatcher reaches a worker at
    ``localhost``, not at a compose DNS name — so step 1a also rewrites the
    copied triggers file's ``dispatch_target``, and the worker's per-index port
    rule is recorded alongside it. Both are written only in host mode: an
    unset (bridge) ``dispatch.network`` leaves every artifact exactly as it was
    before the axis existed.

    Args:
        dispatch: Validated dispatch configuration from the build profile.
        profile_dir: Directory containing the build profile (triggers source).
        project_path: Root of the built project.
        facility_name: The facility's display name, handed in memory by a
            build whose facility file is not yet in the project. ``""`` reads
            the project's facility identity instead.

    Raises:
        BuildProfileError: If the configured triggers file cannot be resolved,
            or ``dispatch.tier`` names a tier the workers may not run
            (:func:`~osprey.cli.build_profile_schema.dispatch_tier_errors`).
    """
    from ruamel.yaml import YAML

    from osprey.cli.build_profile_presets import resolve_triggers_path
    from osprey.cli.build_profile_schema import DEFAULT_NETWORK_MODE, dispatch_tier_errors
    from osprey.dispatch.source_registry import source_host_env

    # The default is spelled twice on purpose (here and on ``DispatchConfig``):
    # every read site of a build knob says what an omitted knob means, so this
    # function is readable on its own and stays correct for a hand-built
    # DispatchConfig that never went through the profile loader.
    network = dispatch.network or DEFAULT_NETWORK_MODE
    on_host_network = network == "host"

    # 0. Refuse a tier a headless run may not hold, before anything is written.
    # The deployment's own render is what the tier inherits, so a flag the tier
    # does not spell is judged on the value already in config.yml.
    config_path = project_path / "config.yml"
    if dispatch.tier is not None:
        base_config = load_config_document(config_path) if config_path.exists() else None
        tier_errors = dispatch_tier_errors(dispatch.tier, profile_dir, base_config)
        if tier_errors:
            raise BuildProfileError("Profile validation failed:\n  " + "\n  ".join(tier_errors))

    # 1. Resolve + copy triggers file (profile-relative path or bundled triggers name).
    source = resolve_triggers_path(profile_dir, dispatch.triggers)
    if source is None:
        raise BuildProfileError(f"dispatch.triggers not found: {dispatch.triggers!r}")
    triggers_src = source.path
    triggers_dest = project_path / "triggers.yml"
    shutil.copy2(triggers_src, triggers_dest)

    # 1a. Make the preset the single source of truth for pool limits. The bundled
    # triggers file hardcodes its own dispatcher.max_concurrent_runs/max_queue_depth
    # (the dispatcher reads them from triggers.yml at runtime), so a profile that
    # overrides dispatch.max_concurrent_runs/max_queue_depth would otherwise be
    # silently ignored. Patch the copied file's dispatcher block to match the
    # validated DispatchConfig.
    _trigger_yaml = YAML()
    _trigger_yaml.preserve_quotes = True
    with open(triggers_dest) as fh:
        triggers_doc = _trigger_yaml.load(fh)
    #
    # The same patch carries the routing address, which is a framework port and
    # therefore moves with ``deployment.port_base``. A triggers file names the
    # worker by its compose service DNS name (``http://dispatch-worker-1:...``),
    # which resolves only on the compose bridge:
    #
    # * On the HOST network the dispatcher and the worker share the host's
    #   namespace, so the whole target is replaced — the worker is reachable at
    #   ``localhost`` on the port it binds, which for worker 1 is the base port.
    # * On the BRIDGE the DNS name is right and only the PORT can be stale. It
    #   is rewritten to what that container actually listens on, which is the
    #   base port for EVERY worker: each has its own network namespace, so the
    #   fan-out the stride describes exists only in host mode (the compose
    #   template makes the same distinction). Left alone at a base the file
    #   already agrees with, this line would send every fired trigger to a
    #   closed port on a deployment that moved its block.
    #
    # A target naming any other host is the facility's own routing decision and
    # is never touched.
    if triggers_doc is not None:
        dispatcher_block = triggers_doc.setdefault("dispatcher", {})
        dispatcher_block["max_concurrent_runs"] = dispatch.max_concurrent_runs
        dispatcher_block["max_queue_depth"] = dispatch.max_queue_depth
        if on_host_network:
            worker_one_port = _worker_port(
                dispatch.worker_port_base, 1, dispatch.worker_port_stride
            )
            dispatcher_block["dispatch_target"] = f"http://localhost:{worker_one_port}"
        else:
            rebased = _rebased_bundled_worker_target(
                dispatcher_block.get("dispatch_target"), dispatch.worker_port_base
            )
            if rebased is not None:
                dispatcher_block["dispatch_target"] = rebased
        with open(triggers_dest, "w") as fh:
            _trigger_yaml.dump(triggers_doc, fh)

    # 2. Copy bundled compose templates (located the same way as service templates).
    pkg_services = bundled_services_dir()

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    owned = _user_owned_services(project_path)

    for name in ("event_dispatcher", "dispatch_worker"):
        src_dir = pkg_services / name
        if not src_dir.is_dir():
            logger.warning("No package template for dispatch service %r at %s", name, src_dir)
            continue
        dest_dir = dest_services_root / name
        _refresh_service_dir(src_dir, dest_dir, name, owned)

    # 3. Write config.yml entries + register in deployed_services.
    if not config_path.exists():
        logger.warning("config.yml not found. Skipping the dispatch config registration.")
        return

    config = load_config_document(config_path)

    # No ``image`` key on either service, so each falls to its compose default:
    # the event-dispatcher builds the project's <project>-dispatch:local image (its
    # own compose ``build:`` block), and the dispatch worker runs <project>:local —
    # the project image ``osprey up`` builds from the project Dockerfile
    # (the worker has no build block of its own, to avoid racing the dispatcher).
    # Override with OSPREY_DISPATCH_IMAGE/OSPREY_WORKER_IMAGE, or set
    # ``services.<name>.image`` here, to use a prebuilt/published image.
    config.setdefault("services", {})
    dispatcher_config: dict[str, Any] = {
        "path": "./services/event_dispatcher",
        "port": dispatch.dispatcher_port,
        # The dispatcher shows the facility identity's name, the one every other
        # surface shows.
        "facility_name": facility_name or identity_name(project_path, config.get("project_name")),
        "channel_strip_prefix": dispatch.channel_strip_prefix,
        # Copy the project's triggers.yml into the service build context so the
        # compose ``./triggers.yml`` bind-mount resolves to a file (otherwise the
        # container runtime auto-creates an empty directory at the mount source).
        "additional_dirs": [{"src": "triggers.yml", "dst": "triggers.yml"}],
    }
    # The env passthrough, written into both halves from the one profile knob.
    # Written only when the profile declares names: with the axis unset,
    # config.yml is byte-for-byte what it was before the knob existed, and the
    # templates' macro renders nothing.
    declared_env = [name for name in (dispatch.env or []) if isinstance(name, str)]
    # What the triggers' own sources read from the environment, which the
    # dispatcher alone needs handed to it: the workers list the whole env chain
    # as their `env_file:`, and the dispatcher is handed named variables only.
    dispatcher_env = list(declared_env)
    for name in source_host_env(_trigger_source_types(triggers_doc)):
        if name not in dispatcher_env:
            dispatcher_env.append(name)
    worker_config: dict[str, Any] = {
        "path": "./services/dispatch_worker",
        "worker_count": dispatch.worker_count,
        "worker_port_base": dispatch.worker_port_base,
        "workspace_mode": dispatch.workspace_mode,
        "timeout_sec": dispatch.timeout_sec,
        "inactivity_sec": dispatch.inactivity_sec,
        "max_turns": dispatch.max_turns,
    }
    if dispatcher_env:
        dispatcher_config["env"] = dispatcher_env
    if declared_env:
        worker_config["env"] = list(declared_env)
    # The tier the workers run, by name: the image it maps to is resolved where
    # every other render's image is, never spelled here. Written only when set,
    # so an unset dispatch.tier leaves config.yml as it was.
    if dispatch.tier is not None:
        worker_config["tier"] = dispatch.tier
    if on_host_network:
        # One profile knob, both halves: the compose templates read the mode off
        # their own service block, so the single ``dispatch.network`` value is
        # written into each. A directly-authored ``network:`` on either half is
        # rejected by profile validation, which runs before this — nothing
        # authored can be overwritten here.
        #
        # Written only off the default: with the axis unset, config.yml is
        # byte-for-byte what it was before the knob existed, and the templates
        # fall back to the same default the schema declares.
        dispatcher_config["network"] = network
        worker_config["network"] = network
        # Per-worker port derivation, recorded rather than hardcoded in the
        # template: worker ``i`` binds ``worker_port_base + (i - 1) * stride``.
        # The compose render (per-worker DISPATCH_WORKER_PORT + healthcheck) and
        # the host-port preflight both derive from these three keys.
        worker_config["worker_port_stride"] = dispatch.worker_port_stride
    if dispatch.transport == "bus":
        # One knob, both halves, like the network: the dispatcher binds the bus
        # and the workers connect to it, so a half on HTTP could not reach the
        # other. Written only off the default, so an HTTP deployment's
        # config.yml is byte-for-byte what it was before the knob existed.
        dispatcher_config["transport"] = dispatch.transport
        dispatcher_config["bus_port"] = dispatch.bus_port
        worker_config["transport"] = dispatch.transport
    anchored_put(config["services"], "event_dispatcher", dispatcher_config)
    anchored_put(config["services"], "dispatch_worker", worker_config)
    deployed = config.get("deployed_services", []) or []
    for name in ("event_dispatcher", "dispatch_worker"):
        if name not in [str(s) for s in deployed]:
            anchored_append(deployed, name)
    config["deployed_services"] = deployed

    # Derive the whole web.panels.events entry from dispatcher_port so the port
    # is a single source of truth — url, the `/dashboard` path, the tab's label
    # and the `/health` endpoint the tab health-gates on. Written here, in the
    # deployment's own render, because every web-terminal render built beside
    # it is TOLD this entry from this render (osprey.deployment.reach): a key
    # left out here is a key no render ever sees. Filled only where the
    # profile has not already set an explicit value via a config override
    # (merged earlier in the build); explicit overrides take precedence, and
    # an explicit ``url`` leaves the whole entry alone.
    #
    # Emit a bare-host ``url`` plus a ``/dashboard`` ``path`` (rather than baking
    # ``/dashboard`` into ``url``) to match the custom-panel proxy convention:
    # the web terminal composes ``url.rstrip('/') + '/' + path``, so a path baked
    # into ``url`` double-prefixes sub-routes.
    existing_events_url = config.get("web", {}).get("panels", {}).get("events", {}).get("url", "")
    if not existing_events_url:
        panels = config.setdefault("web", {}).setdefault("panels", {})
        events_panel = panels.get("events")
        events_url = f"http://localhost:{dispatch.dispatcher_port}"
        if events_panel is None:
            # Put the complete panel in one shot: anchored_put re-anchors a
            # section comment beneath the new entry, which needs the entry's
            # full subtree to exist at insertion time.
            anchored_put(
                panels,
                "events",
                {
                    "url": events_url,
                    "path": "/dashboard",
                    "label": "Events",
                    "health_endpoint": "/health",
                },
            )
        else:
            _fill_panel_defaults(
                events_panel, events_url, "/dashboard", "Events", health_endpoint="/health"
            )

    save_config_document(config_path, config)

    # 4. Post-build hint.
    logger.debug(
        "  ✓ Injected event dispatch (%d worker(s), port %d)",
        dispatch.worker_count,
        dispatch.dispatcher_port,
    )
    logger.debug("    Dashboard:  http://localhost:%d/dashboard", dispatch.dispatcher_port)
    logger.debug(
        "    Token:      `osprey up` writes EVENT_DISPATCHER_TOKEN to .env; "
        "load it with: export $(grep -E '^EVENT_DISPATCHER_TOKEN=' .env | xargs)"
    )
    logger.debug(
        "    Try it:     curl -X POST http://localhost:%d/webhook/hello-dispatch "
        '-H "Authorization: Bearer $EVENT_DISPATCHER_TOKEN" '
        "-H 'Content-Type: application/json' -d '{}'",
        dispatch.dispatcher_port,
    )
    logger.debug(
        "    Images:     `osprey up` builds the dispatch image and the "
        "worker's project image locally (first run is slow). Use `--dev` to bake "
        "in your local osprey checkout; set OSPREY_DISPATCH_IMAGE/OSPREY_WORKER_IMAGE "
        "to use a published image."
    )


#: The control-system targets a bluesky plan lane can serve, keyed by the
#: ``control_system.type`` each is spelled with in a rendered config.yml.
#:
#: Derived rather than written out: the keys are the types whose transport is
#: Channel Access, the one the queue worker can build devices over
#: (:func:`~osprey_connectors.types.speaks_channel_access`), and each value is
#: the target that type is the baseline of
#: (:func:`~osprey_connectors.types.default_target`), so a type added to either
#: upstream reaches the lane renderer without a second edit here. ``DOOCS``
#: falls out for the reason it was left out by hand: a lane the worker cannot
#: execute over is not a lane to render. The simulator served in process keeps
#: its row, because its type is the served one's; the baseline check refuses it
#: by its transport.
#:
#: ``STANDIN`` is in because the stand-in is a control target in its own
#: right — a soft IOC this deployment runs for itself, with its own connector
#: block — and not a way of spelling ``live``. A deployment baselined on it
#: gets a lane that says ``standin``, which is what keeps ``live`` meaning the
#: facility's own machine on the very deployments that run both.
_LANE_TARGET_BY_CONTROL_SYSTEM_TYPE = {
    cs_type: connector_types.default_target({"type": cs_type})
    for cs_type in connector_types.SET_CONTROL_SYSTEM_TYPES
    if connector_types.speaks_channel_access({"type": cs_type})
}

#: Lane 1 always keeps the historical service key. Lane 2 is named for the
#: TARGET it serves, never for its index — a lane's identity is fixed at render
#: time, and ``bluesky_2`` would leave every reader (compose, host-port map,
#: approval prompt) to look up which machine it talks to.
#:
#: Imported, never respelled: :mod:`osprey.bluesky_bridge_connection` is the one
#: registry of lane service keys, and a build that wrote a key the bridge and
#: the lifecycle do not know is a lane nothing else can find.
_SECOND_LANE_SERVICE_KEY = SECOND_LANE_KEYS

#: The target the SECOND lane serves, by the target the baseline lane serves.
#:
#: A deployment renders two lanes, not three, so this is a choice rather than a
#: complement: whichever of the deployment's targets the baseline is not, the
#: second lane covers. ``standin`` pairs with ``va`` for the same reason
#: ``live`` does — a stand-in project is a simulator project whose other
#: interesting machine is the virtual accelerator, and pairing it with ``live``
#: would render a lane whose facility gateway the operator has to supply on a
#: deployment that was handed a stand-in precisely so they would not have to.
#: A project that wants the third lane declares it; the build never derives it.
_SECOND_LANE_TARGET = {
    connector_types.TARGET_LIVE: connector_types.TARGET_VA,
    connector_types.TARGET_STANDIN: connector_types.TARGET_VA,
    connector_types.TARGET_VA: connector_types.TARGET_LIVE,
}

#: Address of the live lane's control-system gateway, as a REQUIRED compose
#: variable rather than a bare ``${EPICS_CA_NAME_SERVERS}`` passthrough.
#:
#: The distinction is the whole point: compose interpolates an unset bare
#: reference to the empty string, so the lane would come up looking healthy and
#: quietly search for PVs at nowhere — a live lane that silently talks to
#: nothing is the failure this string exists to prevent. ``:?`` makes compose
#: refuse to start the deployment and say which variable is missing. Same
#: judgement, and the same spelling, as the archiver recorder's external-IOC
#: branch (``templates/services/archiver_recorder/docker-compose.yml.j2``).
#:
#: The VA lane has no counterpart: its gateway is the co-deployed
#: ``virtual-accelerator`` service at a port the build already knows, so there
#: is nothing for an operator to supply and nothing to refuse over.
#:
#: The stand-in does NOT change this. It used to: while the stand-in was
#: deployed *as* the ``live`` target, a lane serving ``live`` on such a project
#: dialed the co-deployed container and this constant applied only to the rest.
#: The stand-in is now its own control target with its own lane, so ``live``
#: means the facility's own machine on every deployment without exception —
#: which is what makes this value unconditional, and why an operator who moves
#: a project onto a real facility gateway has nothing to un-special-case. The
#: stand-in lane's own addressing is :func:`_standin_lane_ca_name_servers`.
_LIVE_LANE_CA_NAME_SERVERS = (
    "${EPICS_CA_NAME_SERVERS:?set EPICS_CA_NAME_SERVERS to <host>:<port> of the live "
    "control-system gateway the bluesky live lane queues plans against}"
)


def _standin_lane_ca_name_servers(virtual_accelerator: VAConfig | None) -> str:
    """Channel Access addressing for the lane that serves the ``standin`` target.

    The mirror of the VA lane, for the same reason: the stand-in soft IOC is a
    container THIS build deploys, reachable in-network by its compose service
    key on the port the profile just named. There is nothing for an operator to
    supply, so — unlike :data:`_LIVE_LANE_CA_NAME_SERVERS` — there is nothing
    for ``osprey up`` to refuse over, and ``osprey build && osprey up`` stays a
    no-edit story on a profile that sets both the stand-in and
    ``bluesky.second_lane``.

    Read from the PROFILE rather than from ``services.standin`` in the
    rendered config, because ``_inject_bluesky`` runs BEFORE ``_inject_va``
    writes that block (see the injector order in
    ``build_cmd._inject_services``) — the same reason the VA block is handed to
    this injector at all.

    The container-side semantics match the VA lane's exactly: the compose
    template interpolates this into ``EPICS_CA_NAME_SERVERS`` and pairs it with
    ``EPICS_CA_AUTO_ADDR_LIST: "NO"`` — name-server TCP transport, because UDP
    broadcast discovery does not cross the container boundary.

    Args:
        virtual_accelerator: The profile's ``virtual_accelerator:`` block, or
            ``None`` when the profile deploys no VA service.

    Returns:
        The value to write at ``services.<lane>.ca_name_servers``.

    Raises:
        BuildProfileError: The profile names no stand-in port, so the lane has
            no container to address. Refused here rather than written as a
            dangling dial, which would deploy and connect to nothing.
    """
    if virtual_accelerator is None or virtual_accelerator.standin is None:
        raise BuildProfileError(
            f"A bluesky {_SECOND_LANE_SERVICE_KEY[connector_types.TARGET_STANDIN]!r} lane "
            f"queues plans against the co-deployed {_STANDIN_COMPOSE_SERVICE} soft "
            f"IOC, and this profile deploys none. Set "
            f"'virtual_accelerator.standin' to the port it should listen on, or "
            f"baseline the deployment on a control system it has."
        )
    return f"{_STANDIN_COMPOSE_SERVICE}:{virtual_accelerator.standin}"


def _rendered_control_system_type(config: Any) -> str:
    """The ``control_system.type`` the rendered config selects.

    Read from the rendered ``config.yml`` rather than from the profile, because
    that is the value every other holder resolves the deployment baseline from
    — injectors run after ``_apply_config_overrides``, so the key is already
    final by the time this is called. Resolved by the factory's own resolver, so
    a section that states no type names the simulator it falls back to.
    """
    return connector_types.resolve_control_system_type(config.get("control_system"))


def _speaks_channel_access(config: Any) -> bool:
    """Whether the rendered deployment's own connector speaks Channel Access."""
    try:
        return connector_types.speaks_channel_access(config.get("control_system"))
    except ValueError:
        return False


def _baseline_lane_target(config: Any, virtual_accelerator: VAConfig | None) -> str:
    """Resolve which target the deployment baseline lane serves.

    The VA service is checked here too, because the two questions have one
    answer: on a ``live`` or ``standin`` baseline the second lane is the VA lane
    (:data:`_SECOND_LANE_TARGET`), and a VA lane addresses a soft-IOC that has
    to actually be part of the deployment. There is no mirror check on a VA
    baseline — the second lane is then the LIVE lane, whose gateway is a
    facility address no build can verify, addressed by the
    ``${EPICS_CA_NAME_SERVERS:?}`` requirement that fails loudly at
    ``osprey up`` instead.

    Args:
        config: The loaded config.yml mapping.
        virtual_accelerator: The profile's ``virtual_accelerator:`` block, or
            ``None`` when the profile deploys no VA service.

    Returns:
        One of :data:`~osprey_connectors.types.CONTROL_TARGETS`.

    Raises:
        BuildProfileError: If the baseline is a control-system type that is not
            a switch target, or if the VA lane it pairs with would have no VA
            service to address.
    """
    cs_type = _rendered_control_system_type(config)
    target = _LANE_TARGET_BY_CONTROL_SYSTEM_TYPE.get(cs_type)
    if target is None or not _speaks_channel_access(config):
        raise BuildProfileError(
            f"bluesky.second_lane needs a switchable deployment baseline: the lane "
            f"pair is {'/'.join(sorted(_SECOND_LANE_SERVICE_KEY))}, and "
            f"control_system.type is {cs_type!r}. Set it to one of "
            f"{', '.join(repr(t) for t in sorted(_LANE_TARGET_BY_CONTROL_SYSTEM_TYPE))}, "
            f"or drop bluesky.second_lane and deploy the single lane."
        )
    va_target = connector_types.TARGET_VA
    if _SECOND_LANE_TARGET[target] == va_target and virtual_accelerator is None:
        raise BuildProfileError(
            f"bluesky.second_lane on a {cs_type!r} baseline renders a "
            f"{_SECOND_LANE_SERVICE_KEY[va_target]} lane that queues plans against the "
            f"co-deployed virtual accelerator, and this profile deploys none. Add a "
            f"'virtual_accelerator:' block to the profile, or drop "
            f"bluesky.second_lane and deploy the single {target} lane."
        )
    return target


#: Every service key a bluesky plan lane can occupy — lane 1's historical key
#: plus every target-named sibling. The set a declared-target check has to
#: sweep: a block this build does not render (a leftover from a profile that
#: once set ``second_lane``) keeps whatever target it was written with, and the
#: bridge reads that block at run time whether or not this build wrote it.
#: Imported from the lane registry, so a key added there is swept here without
#: a second edit.
_LANE_SERVICE_KEYS = LANE_KEYS


def _refuse_unknown_lane_targets(config: Any) -> None:
    """Refuse a lane whose ``target`` names no control target at all.

    A target that is not one of :data:`~osprey_connectors.types.CONTROL_TARGETS`
    is a typo: no lane could serve it, and the author would go on believing the
    lane serves what they wrote.

    Raises:
        BuildProfileError: A lane block declares a target outside
            :data:`~osprey_connectors.types.CONTROL_TARGETS`.
    """
    services = config.get("services") or {}
    if not hasattr(services, "get"):
        return
    valid = ", ".join(repr(target) for target in connector_types.CONTROL_TARGETS)
    for lane_key in _LANE_SERVICE_KEYS:
        block = services.get(lane_key)
        declared = block.get("target") if isinstance(block, Mapping) else None
        if declared is None or declared in connector_types.CONTROL_TARGETS:
            continue
        raise BuildProfileError(
            f"services.{lane_key}.target is {declared!r}, which is not a control "
            f"target. A bluesky plan lane serves one of {valid}, spelled exactly."
        )


def _single_lane_wired_target(config: Any, virtual_accelerator: VAConfig | None) -> str | None:
    """The machine the compose file points a single lane at, or ``None`` when the build cannot see it.

    The lane's ``target`` is written from this, so every reader that names the
    lane's machine names the one its worker actually reaches. The compose
    template addresses the single lane at the co-deployed virtual accelerator
    when one is deployed, whatever ``control_system.type`` says, so that lane
    serves ``va``. A lane whose connector does not speak Channel Access reaches
    what the deployment's own connector reaches, the baseline. A Channel Access
    lane with no simulator gets no address from the template; its caller
    requires a host address and a declared target, or refuses. (The stand-in
    baseline is decided by its caller.)

    Args:
        config: The loaded config.yml mapping.
        virtual_accelerator: The profile's ``virtual_accelerator:`` block, or
            ``None`` when the profile deploys no VA service.
    """
    if not _speaks_channel_access(config):
        return connector_types.default_target(config.get("control_system"))
    if virtual_accelerator is not None:
        return connector_types.TARGET_VA
    return None


#: Host variables that, passed through ``services.bluesky.env``, give a lane
#: its Channel Access address from outside the build.
_HOST_CA_ADDRESSING = ("EPICS_CA_NAME_SERVERS", "EPICS_CA_ADDR_LIST")


def _declared_lane_targets(config: Any) -> dict[str, str]:
    """``{lane key: target}`` the deployer wrote, read before the lane blocks are rebuilt.

    A deployer declares a lane's machine as ``services.<lane>.target`` in the
    profile's ``config:``; the build renders ``config.yml`` anew and merges
    that in before any injector runs, so what stands on a lane block here is
    the declaration and nothing else.
    """
    services = config.get("services") or {}
    if not hasattr(services, "get"):
        return {}
    declared: dict[str, str] = {}
    for lane_key in _LANE_SERVICE_KEYS:
        block = services.get(lane_key)
        target = block.get("target") if isinstance(block, Mapping) else None
        if target is not None:
            declared[lane_key] = str(target)
    return declared


def _host_ca_addressing(config: Any) -> list[str]:
    """The Channel Access variables the single lane takes from the host."""
    block = (config.get("services") or {}).get("bluesky")
    names = block.get("env") if isinstance(block, Mapping) else None
    if not isinstance(names, list):
        return []
    return [name for name in names if name in _HOST_CA_ADDRESSING]


def _required_lane_target(declared: str | None, reason: str) -> str:
    """The target a lane the build cannot see the machine of declares, or a refusal."""
    if declared is not None:
        return declared
    valid = ", ".join(repr(target) for target in connector_types.CONTROL_TARGETS)
    raise BuildProfileError(
        f"The bluesky plan lane {reason}, so the build cannot know which machine it "
        f"runs plans on. Declare it: set services.bluesky.target to one of {valid} "
        f"in the profile's config:."
    )


def _unaddressed_lane_refusal() -> BuildProfileError:
    valid = ", ".join(repr(target) for target in connector_types.CONTROL_TARGETS)
    return BuildProfileError(
        "The bluesky plan lane has no Channel Access address: this deployment runs "
        "no virtual accelerator or stand-in for it to reach. Deploy one, or pass the "
        "facility gateway through with services.bluesky.env: [EPICS_CA_NAME_SERVERS] "
        f"and declare the machine it reaches as services.bluesky.target (one of {valid})."
    )


def _refuse_doubled_ca_addressing(
    config: Any,
    lanes: list[tuple[str, dict[str, Any]]],
    virtual_accelerator: VAConfig | None,
) -> None:
    """Refuse a host Channel Access address on a lane the build addresses itself.

    The compose template writes ``EPICS_CA_NAME_SERVERS`` on a lane with a
    ``ca_name_servers`` dial (the stand-in, both lanes of a pair) and on every
    lane beside a deployed virtual accelerator. A passthrough of the same
    variable, or of ``EPICS_CA_ADDR_LIST``, gives that lane a second address,
    and which machine it reaches would depend on which one the container reads.
    """
    services = config.get("services") or {}
    for lane_key, block in lanes:
        address = block.get("ca_name_servers")
        if address is None and virtual_accelerator is not None:
            address = f"virtual-accelerator:{virtual_accelerator.port}"
        if address is None:
            continue
        authored = services.get(lane_key) if hasattr(services, "get") else None
        names = authored.get("env") if isinstance(authored, Mapping) else None
        doubled = [n for n in names or [] if n in _HOST_CA_ADDRESSING]
        if not doubled:
            continue
        raise BuildProfileError(
            f"services.{lane_key}.env passes {', '.join(doubled)} through from the host, "
            f"and this build addresses the lane itself (EPICS_CA_NAME_SERVERS={address}). "
            f"Two sources for one lane's Channel Access address leave its machine to "
            f"whichever the container reads. Drop {', '.join(doubled)} from "
            f"services.{lane_key}.env."
        )


def _refuse_contradicted_lane_targets(
    declared: Mapping[str, str], lanes: list[tuple[str, dict[str, Any]]]
) -> None:
    """Refuse a declared lane target the build's own wiring contradicts, naming both."""
    for lane_key, block in lanes:
        wanted = declared.get(lane_key)
        wired = block.get("target")
        if wanted is None or wanted == wired:
            continue
        raise BuildProfileError(
            f"services.{lane_key}.target declares {wanted!r}, but this build wires the "
            f"lane to {wired!r}: that is the machine its Channel Access address "
            f"reaches. Drop the key, or change the wiring."
        )


def _warn_underivable_lane_targets(config: Any, lanes: list[tuple[str, dict[str, Any]]]) -> None:
    """Name the lanes whose declared target this config cannot resolve to a type.

    Not a refusal, deliberately. The live lane of a virtual-accelerator
    baseline is exactly this shape and is the shipped, correct case: its
    gateway is an address outside this config's connector table — a facility
    the build cannot verify, addressed by the ``${EPICS_CA_NAME_SERVERS:?}``
    variable that fails loudly at ``osprey up``, or the co-deployed stand-in
    container. Such a lane's worker is built as the
    deployment baseline and keeps working; what it does not have is a connector
    block of its own, so the connector refuses each of its writes as an
    unknown target. That is worth saying at build time, when the author is
    still holding the profile.
    """
    control_system = config.get("control_system") or {}
    for lane_key, lane_config in lanes:
        target = lane_config.get("target")
        if target is None:
            continue
        try:
            connector_types.resolve_target(control_system, target)
        except ValueError:
            logger.warning(
                "    Lane %s declares the %r target, which this config cannot resolve "
                "to a control system: its worker builds %r — the deployment baseline — "
                "and its writes are refused as an unknown target. Configure the connector "
                "block for the machine it addresses (control_system.connector.%s, say) "
                "to make the lane concrete.",
                lane_key,
                target,
                connector_types.resolve_control_system_type(control_system),
                connector_types.EPICS,
            )


def _facility_plan_keys(bluesky: BlueskyConfig) -> dict[str, Any]:
    """The facility plan keys every lane's service block carries.

    The contract here is MIXED, and the split is deliberate.

    ``plan_dir`` and ``excluded_plans`` stay omit-when-unset, because for them
    the ABSENCE is the signal the compose template's ``{% if %}`` guards read:
    an unset ``plan_dir`` means no mount and no ``BLUESKY_PLAN_DIRS`` env var at
    all, and empty ``excluded_plans`` means no ``BLUESKY_EXCLUDED_PLANS``. The
    ``os.pathsep`` join is done Python-side because the Jinja render context has
    no ``os`` module.

    ``device_page_size`` is a SECOND contract: omit-when-EQUALS-DEFAULT. It is
    not omit-when-unset like ``plan_dir`` and ``excluded_plans``, because the
    key is never unset — it is an ``int`` with a dataclass default, so "unset"
    and "authored at the default" arrive here as the same value and cannot be
    told apart. Writing it unconditionally would put a line into every existing
    project's config.yml and an env var into every rendered bridge, changing
    renders that are otherwise unchanged; so the line is written only when the
    profile asks for something OTHER than the default. A profile that authors the default explicitly therefore renders no
    line at all — and that is exactly right, because the bridge falls back to
    the same default when the env var is absent, so the two spellings deploy
    identical behaviour. The comparison is against
    ``BlueskyConfig.device_page_size``, the dataclass default itself, so the
    build and the bridge cannot drift apart over a literal.

    Shared by both lanes, because plans and devices are properties of the
    facility rather than of a target — a per-lane restatement is how the two
    lanes would end up loading different plans from one profile.
    """
    # Runtime import: the class is otherwise only a TYPE_CHECKING name here, and
    # the omit-when-default comparison needs the dataclass default itself rather
    # than a literal repeated on this side of the build.
    from osprey.cli.build_profile_schema import BlueskyConfig

    keys: dict[str, Any] = {}
    if bluesky.plan_dir:
        # Stored compose-ready (the template mounts it verbatim); `./x` and `x`
        # are one path to plan_index, the build-time reader that resolves it.
        keys["plan_dir"] = _compose_bind_source(bluesky.plan_dir)
    if bluesky.excluded_plans:
        keys["excluded_plans"] = os.pathsep.join(bluesky.excluded_plans)
    if bluesky.device_page_size != BlueskyConfig.device_page_size:
        keys["device_page_size"] = bluesky.device_page_size
    if bluesky.settle_timeout_s != BlueskyConfig.settle_timeout_s:
        keys["settle_timeout_s"] = bluesky.settle_timeout_s
    if bluesky.settle_tolerance != BlueskyConfig.settle_tolerance:
        keys["settle_tolerance"] = bluesky.settle_tolerance
    if bluesky.live_max_runs != BlueskyConfig.live_max_runs:
        keys["live_max_runs"] = bluesky.live_max_runs
    if bluesky.live_max_bytes_per_run != BlueskyConfig.live_max_bytes_per_run:
        keys["live_max_bytes_per_run"] = bluesky.live_max_bytes_per_run
    return keys


def _inject_bluesky(
    bluesky: BlueskyConfig,
    project_path: Path,
    virtual_accelerator: VAConfig | None = None,
    *,
    base: int | None = None,
) -> None:
    """Wire the Bluesky bridge feature into a built project.

    1. Copy the bundled ``templates/services/bluesky/`` compose template into
       ``<project>/services/bluesky/``.
    2. Write one ``services.<lane>`` config block per PLAN LANE + register each
       in ``deployed_services`` (so ``find_service_config`` resolves them,
       mirroring ``_inject_dispatch``).
    3. Print a post-build hint (launch-token env var + image prerequisite).

    A project deploys ONE lane — one bluesky-bridge process — unless the profile
    sets ``bluesky.second_lane``, in which case it deploys two: one per
    control-system target, so a session switched away from the deployment
    baseline still has a lane to queue plans on. Lane 1 keeps the ``bluesky``
    service key and serves the default target; lane 2 is a sibling block named
    for the target it serves (a key from
    :data:`~osprey.bluesky_bridge_connection.SECOND_LANE_KEYS`), on its own
    derived port. Tiled is the one shared component and stays on lane 1.

    Still simpler than ``_inject_dispatch``: no triggers file to resolve, and
    the lane count is a fixed one-or-two rather than a worker loop. The
    ``bluesky`` MCP server itself is a separate, always-available framework
    server (see ``osprey.mcp_server.bluesky``); this step only wires the
    *deploy-time* containers that server talks to over HTTP.

    Args:
        bluesky: Validated bluesky configuration from the build profile.
        project_path: Root of the built project.
        virtual_accelerator: The profile's ``virtual_accelerator:`` block, read
            for the two lane questions it settles: whether a VA lane has a
            soft-IOC to address, and which port a ``standin`` lane dials its
            co-deployed stand-in container on (see
            :func:`_standin_lane_ca_name_servers`). Passed rather than read back
            from ``config.yml`` because ``_inject_va`` writes that block AFTER
            this injector runs, so the rendered config cannot answer either
            question yet. Defaults to ``None`` — the right answer for every
            single-lane caller except one baselined on the stand-in, whose
            single lane dials it too.
        base: The base the deployment resolved from ``deployment.port_base``.
            Lane 2's port is derived from lane 1's, and the derivation is
            re-checked against the layout AT THIS BASE, so a caller that can
            reach the profile passes what it resolved. ``None`` checks against
            the layout's own base, which is right only when there is no config
            to resolve.

    Raises:
        BuildProfileError: If a lane block declares a ``target`` that is not a
            control target at all, if ``second_lane`` is set on a deployment
            whose baseline control-system type is not a switch target, if the
            VA lane it would render has no virtual accelerator to address, or
            if a ``standin`` lane has no ``virtual_accelerator.standin``
            port to dial.
    """

    # 1. Copy the bundled compose template (located the same way as service templates).
    pkg_services = bundled_services_dir()

    src_dir = pkg_services / "bluesky"
    if not src_dir.is_dir():
        logger.warning("No package template for bluesky service at %s", src_dir)
        return

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    # ONE template directory serves every lane: the lanes differ in their config
    # block (port, target, addressing), not in their compose source, and a second
    # copied directory would be a second thing to keep in step with the first.
    dest_dir = dest_services_root / "bluesky"
    _refresh_service_dir(src_dir, dest_dir, "bluesky", _user_owned_services(project_path))

    # 2. Write config.yml entries + register in deployed_services.
    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning("config.yml not found. Skipping the bluesky config registration.")
        return

    config = load_config_document(config_path)

    _refuse_unknown_lane_targets(config)
    declared = _declared_lane_targets(config)

    # No ``image`` key: the service builds the local bluesky-bridge image on
    # first ``osprey up``. Override with OSPREY_BLUESKY_BRIDGE_IMAGE, or
    # set ``services.bluesky.image`` here, to use a prebuilt/published image.
    config.setdefault("services", {})
    svc_config: dict[str, Any] = {
        "path": "./services/bluesky",
        "port": bluesky.port,
        "tiled_enabled": bluesky.tiled_enabled,
        "tiled_port": bluesky.tiled_port,
    }
    svc_config.update(_facility_plan_keys(bluesky))
    if bluesky.external is not None:
        # External-worker mode: the compose template reads this block and
        # renders the bridge as a CLIENT of a facility-run RE Manager — no
        # queueserver, Redis, or Tiled containers, no lane-internal network,
        # and no control-plane key mint to depend on. Only the keys the
        # profile actually set are written, so the rendered block reads as
        # the operator's own declaration rather than a schema dump.
        external_block: dict[str, Any] = {
            "zmq_control_addr": bluesky.external.zmq_control_addr,
        }
        if bluesky.external.zmq_public_key_env:
            external_block["zmq_public_key_env"] = bluesky.external.zmq_public_key_env
        if bluesky.external.insecure_plaintext:
            external_block["insecure_plaintext"] = True
        if bluesky.external.tiled_uri:
            external_block["tiled_uri"] = bluesky.external.tiled_uri
        if bluesky.external.tiled_api_key_env:
            external_block["tiled_api_key_env"] = bluesky.external.tiled_api_key_env
        if bluesky.external.parameter_schemas:
            # Precomputed here so the template stays a renderer: one bind
            # mount per schema file at a fixed, key-derived container path,
            # and the finished JSON mapping the bridge reads back
            # (BLUESKY_EXTERNAL_PARAM_SCHEMAS). Relative sources resolve
            # against the compose project directory — the repo root — the
            # same convention as every other bind in the bluesky template;
            # absolute sources are operator-owned and mounted verbatim.
            import json as _json

            mounts: list[dict[str, str]] = []
            env_map: dict[str, str] = {}
            for key, host_path in sorted(bluesky.external.parameter_schemas.items()):
                target = f"/app/project/plan_schemas/{key}.json"
                mounts.append({"source": _compose_bind_source(host_path), "target": target})
                env_map[key] = target
            external_block["parameter_schema_mounts"] = mounts
            external_block["parameter_schemas_env"] = _json.dumps(env_map)
        svc_config["external"] = external_block

    lanes: list[tuple[str, dict[str, Any]]] = [("bluesky", svc_config)]
    # Addressing is by TARGET, not by lane index — which lane serves which
    # machine differs by baseline, but what a target IS on this deployment does
    # not. `va` is the one target with nothing to write: its gateway is the
    # `virtual-accelerator` container, which the compose template already
    # addresses without being told.
    lane_addressing = {
        connector_types.TARGET_LIVE: lambda: _LIVE_LANE_CA_NAME_SERVERS,
        connector_types.TARGET_STANDIN: lambda: _standin_lane_ca_name_servers(virtual_accelerator),
    }
    if bluesky.second_lane:
        # Two lanes: lane 1 serves the deployment baseline, lane 2 the target
        # `_SECOND_LANE_TARGET` pairs it with. Both carry `target` — a lane's
        # identity is fixed here, at render time, and the bridge reads it rather
        # than inferring a control target it is never told about. `target` and
        # the addressing keys are the LANE-SCOPED ones. The facility plan keys
        # are NOT lane-scoped.
        baseline = _baseline_lane_target(config, virtual_accelerator)
        second = _SECOND_LANE_TARGET[baseline]
        second_config: dict[str, Any] = {
            "path": "./services/bluesky",
            "port": bluesky.second_lane_port(base),
        }
        # Plans are a property of the facility, not of a target: both lanes
        # load the same plan directory and hide the same exclusions.
        second_config.update(_facility_plan_keys(bluesky))
        # No tiled keys: tiled is shared, and lane 1 is where it lives.
        for lane_config, lane_target in ((svc_config, baseline), (second_config, second)):
            lane_config["target"] = lane_target
            addressing = lane_addressing.get(lane_target)
            if addressing is not None:
                lane_config["ca_name_servers"] = addressing()
        lanes.append((_SECOND_LANE_SERVICE_KEY[second], second_config))
    elif _rendered_control_system_type(config) == connector_types.STANDIN:
        # The one single-lane deploy that DOES declare its target. A lane with no
        # `target` is addressed by the compose template's fallback, and that
        # fallback is the co-deployed virtual accelerator — the right machine on
        # every baseline that has served a single lane so far, and the wrong one
        # here: a stand-in deployment runs TWO soft IOCs, and its single lane
        # would quietly queue plans against the simulator while the bridge
        # reported the stand-in. Writing the target and the dial is what points
        # the lane at the machine the baseline names.
        svc_config["target"] = connector_types.TARGET_STANDIN
        svc_config["ca_name_servers"] = lane_addressing[connector_types.TARGET_STANDIN]()
    elif bluesky.external is not None:
        # The worker is a facility-run RE Manager outside this compose file,
        # so no address written here says which machine it runs plans on.
        svc_config["target"] = _required_lane_target(
            declared.get(LANE_ONE), "is bluesky.external, a worker outside this deployment"
        )
    else:
        # Every other single lane serves the machine its compose wiring
        # reaches: the co-deployed simulator whatever the baseline names, the
        # baseline when the connector is not Channel Access, or, when the host
        # supplies the address, the machine the deployer declares.
        wired = _single_lane_wired_target(config, virtual_accelerator)
        if wired is None:
            from_host = _host_ca_addressing(config)
            if not from_host:
                raise _unaddressed_lane_refusal()
            wired = _required_lane_target(
                declared.get(LANE_ONE),
                f"takes its Channel Access address from the host ({', '.join(from_host)})",
            )
        svc_config["target"] = wired

    _refuse_doubled_ca_addressing(config, lanes, virtual_accelerator)
    _refuse_contradicted_lane_targets(declared, lanes)
    _warn_underivable_lane_targets(config, lanes)

    deployed = config.get("deployed_services", []) or []
    for lane_key, lane_config in lanes:
        anchored_put(
            config["services"],
            lane_key,
            _carry_authored_keys(config["services"], lane_key, lane_config),
        )
        if lane_key not in [str(s) for s in deployed]:
            anchored_append(deployed, lane_key)
    config["deployed_services"] = deployed

    save_config_document(config_path, config)

    # 3. Post-build hint.
    logger.debug("  ✓ Injected Bluesky bridge (port %d)", bluesky.port)
    if len(lanes) > 1:
        second_key, second_block = lanes[1]
        logger.debug(
            "    Lanes:      bluesky serves the %s target, %s serves %s (port %d)",
            svc_config["target"],
            second_key,
            second_block["target"],
            second_block["port"],
        )
    lane_targets = {block.get("target") for _, block in lanes}
    if connector_types.TARGET_STANDIN in lane_targets:
        logger.debug(
            "    Standin:    dials the co-deployed %s container on port %d — the "
            "stand-in is this deployment's own soft IOC, so there is nothing to "
            "supply and nothing for `osprey up` to refuse over.",
            _STANDIN_COMPOSE_SERVICE,
            virtual_accelerator.standin if virtual_accelerator else None,
        )
    if connector_types.TARGET_LIVE in lane_targets:
        logger.debug(
            "    Live lane:  set EPICS_CA_NAME_SERVERS to <host>:<port> of the "
            "live control-system gateway; `osprey up` refuses without it."
        )
    logger.debug(
        "    Token:      `osprey up` writes BLUESKY_LAUNCH_TOKEN to .env; "
        "a host-run agent's queue tools read it automatically. Deployed web "
        "terminals receive it only for renders entitled to it; the rest are "
        "refused with launch_token_invalid and hand arming to the operator."
    )
    logger.debug(
        "    Images:     `osprey up` builds the bluesky-bridge image locally "
        "(first run is slow). Use `--dev` to bake in your local osprey checkout; "
        "set OSPREY_BLUESKY_BRIDGE_IMAGE to use a published image."
    )
    if bluesky.tiled_enabled:
        logger.debug("    Tiled:      enabled on port %d", bluesky.tiled_port)
    if bluesky.plan_dir:
        logger.debug(
            "    Plan dir:   %s mounted read-only into the bridge; its plans "
            "load as the 'facility' trust tier (BLUESKY_PLAN_DIRS)",
            bluesky.plan_dir,
        )


#: One gateway row of the VA connector table the injector installs: localhost
#: over CA name-server (TCP) mode — the one host<->container CA configuration
#: that works across container runtimes. Deliberately NO ``port``: with it unset
#: the connector follows ``services.virtual_accelerator.port``, so the deployed
#: soft-IOC's port is stated once and the two cannot drift (Ledger 56).
_VA_GATEWAY_ROW: dict[str, Any] = {"address": "localhost", "use_name_server": True}

#: Path of the block the VA gateways live under, in the nested spelling a
#: rendered ``config.yml`` is read in. Its last element is also the connector
#: type, which is what makes it the block the factory reads.
_VA_CONNECTOR_PATH = ("control_system", "connector", connector_types.VIRTUAL_ACCELERATOR)


def _ensure_va_connector_gateways(config: Any) -> bool:
    """Give a config that has no VA gateway table the canonical one.

    A session can only be switched to a target the rendered config already
    describes — the switch never edits ``config.yml`` — so a project that
    deploys the VA service but carries no ``control_system.connector.
    virtual_accelerator.gateways`` has a service running and nothing able to
    point at it. Projects built from the current generic template render that
    block themselves; this covers the configs that predate it, and attached
    projects whose ``config.yml`` was written by hand.

    Never clobbers. A ``gateways`` key that is already there belongs to whoever
    wrote it and is left exactly as written — including a table missing one of
    the two roles, because the presence of the key means the author owns the
    table and "filling in" the role they left out is an edit they did not ask
    for. Only the levels that do not exist are created, in one
    :func:`~osprey.utils.config_writer.anchored_put` so a section comment
    trailing the last entry stays anchored where it was.

    ``probe_channel`` is deliberately NOT written. The build holds a stated
    served probe to the facility file, and the channel to probe is the
    deployment's choice among the channels that file holds. Eligibility reports
    a missing probe_channel as the reason the target is not switchable yet.

    Args:
        config: The round-trip-loaded ``config.yml`` document, mutated in place.

    Returns:
        Whether anything was written.
    """
    if not isinstance(config, Mapping):
        return False

    node: Any = config
    for depth, key in enumerate(_VA_CONNECTOR_PATH):
        if key not in node:
            # Missing from here down: the remaining path and the table are one
            # value, so one write installs them and one comment re-anchors.
            value: dict[str, Any] = {"gateways": _va_gateways()}
            for parent in reversed(_VA_CONNECTOR_PATH[depth + 1 :]):
                value = {parent: value}
            anchored_put(node, key, value)
            return True
        child = node[key]
        if not isinstance(child, Mapping):
            # Something is there that is not a section. Writing through it would
            # replace whatever the author meant by it, which is the one thing
            # this step must never do.
            logger.warning(
                "'%s' in config.yml is not a mapping; leaving the "
                "virtual_accelerator gateways to whoever wrote it.",
                ".".join(_VA_CONNECTOR_PATH[: depth + 1]),
            )
            return False
        node = child

    if "gateways" in node:
        return False
    anchored_put(node, "gateways", _va_gateways())
    return True


def _va_gateways() -> dict[str, Any]:
    """A fresh copy of the two-role gateway table, safe to hand to ruamel."""
    return {"read_only": dict(_VA_GATEWAY_ROW), "write_access": dict(_VA_GATEWAY_ROW)}


def _inject_va(va: VAConfig, project_path: Path) -> None:
    """Wire the Virtual Accelerator soft-IOC into a built project.

    1. Copy the bundled ``templates/services/virtual_accelerator/`` compose
       template into ``<project>/services/virtual_accelerator/``.
    2. Write ``services.virtual_accelerator`` config + register it in
       ``deployed_services`` (so ``find_service_config`` resolves it,
       mirroring ``_inject_bluesky``) — plus a second ``services.standin``
       instance of the same service when ``va.standin`` names a port.
       Instance 1's block carries ``pva_port`` only when the profile names one.
    3. Make sure the deployed soft-IOC has a target block pointing at it —
       ``control_system.connector.virtual_accelerator.gateways`` — when the
       config carries none (see :func:`_ensure_va_connector_gateways`, which
       never touches an existing one). The stand-in's own target block,
       ``control_system.connector.standin``, is derived earlier on the
       override path (:mod:`osprey.cli.build_profile_standin`); the facility's
       ``epics`` block is the ``live`` target and is never written here.
    4. Print a post-build hint (simulator view prerequisite + image note).

    Thin mirror of :func:`_inject_bluesky`: one config block per container — no
    source-tree staging, no registry logic. Where the bluesky injector's second
    key is a second WORKER of one service, this one's is a second INSTANCE of
    one container image, so both keys carry the same ``path``.

    Args:
        va: Validated Virtual Accelerator configuration from the build profile.
        project_path: Root of the built project.
    """

    # 1. Copy the bundled compose template (located the same way as service templates).
    pkg_services = bundled_services_dir()

    src_dir = pkg_services / "virtual_accelerator"
    if not src_dir.is_dir():
        logger.warning("No package template for virtual_accelerator service at %s", src_dir)
        return

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    dest_dir = dest_services_root / "virtual_accelerator"
    _refresh_service_dir(
        src_dir, dest_dir, "virtual_accelerator", _user_owned_services(project_path)
    )

    # 2. Write config.yml entries + register in deployed_services.
    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning(
            "config.yml not found. Skipping the virtual_accelerator config registration."
        )
        return

    config = load_config_document(config_path)

    # No scenario-state directory is created here. Pre-creating the compose bind
    # source — so the container runtime cannot materialize it root-owned — only
    # helps where it survives, and anything created under the RENDER root is
    # wiped by the next build. The path compose actually binds is anchored on
    # the repo's own `var/agent_data`, and
    # `compose_generator._ensure_agent_data_structure` pre-creates it there,
    # which is the copy that survives long enough to be a mount source.

    # No ``image`` key: the service builds the local VA image on first
    # ``osprey up``. Override with OSPREY_VA_IMAGE, or set
    # ``services.virtual_accelerator.image`` here, to use a prebuilt/published image.
    config.setdefault("services", {})
    # ``standin`` is a second INSTANCE of this one service, not a service
    # of its own: same ``path``, same template directory, same image — a second
    # soft-IOC container on its own Channel Access port, reached as the
    # deployment's ``standin`` target. The compose template reads the instance
    # list off ``deployed_services``, so both keys have to land in both places.
    primary: dict[str, Any] = {"path": "./services/virtual_accelerator", "port": va.port}
    if va.pva_port is not None:
        primary["pva_port"] = va.pva_port
    instances: list[tuple[str, dict[str, Any]]] = [("virtual_accelerator", primary)]
    if va.standin is not None:
        instances.append(
            (
                _STANDIN_SERVICE_KEY,
                {"path": "./services/virtual_accelerator", "port": va.standin},
            )
        )

    deployed = config.get("deployed_services", []) or []
    for instance_key, instance_config in instances:
        anchored_put(
            config["services"],
            instance_key,
            _carry_authored_keys(config["services"], instance_key, instance_config),
        )
        if instance_key not in [str(s) for s in deployed]:
            anchored_append(deployed, instance_key)
    config["deployed_services"] = deployed

    # 3. Give the deployed soft-IOC a target block to be reached through, unless
    # the config already has one — deploying the service and leaving nothing
    # able to point at it is what would otherwise need a hand edit.
    wrote_gateways = _ensure_va_connector_gateways(config)

    save_config_document(config_path, config)

    # 4. Post-build hint.
    logger.debug("  ✓ Injected Virtual Accelerator soft-IOC (CA port %d)", va.port)
    if va.standin is not None:
        # The container prefix comes from the same resolver the compose
        # template's `container_name` is rendered from, so the name printed
        # here is the name `docker ps` will show.
        from osprey.deployment.compose_generator import resolve_project_name

        logger.debug(
            "    Stand-in:   a second soft-IOC runs as container %s-standin "
            "on 127.0.0.1:%d and is this deployment's `standin` target — a third "
            "target beside the sandbox VA and `live`, so the rehearsal costs the "
            "machine nothing.",
            resolve_project_name(config),
            va.standin,
        )
        logger.debug(
            "    Targets:    rehearse on it with `control_target_set standin`; "
            "`control_target_set live` reaches the `epics` gateways your facility "
            "authored, and still asks for this profile's own operator "
            "acknowledgment. A deployment may start on the "
            "stand-in with `osprey set connector=standin`."
        )
    if wrote_gateways:
        logger.debug(
            "    Target:     wrote control_system.connector.virtual_accelerator."
            "gateways (localhost, name-server mode; port follows "
            "services.virtual_accelerator.port). Set that block's `probe_channel` "
            "to a channel your machine model serves to make the target switchable."
        )
    logger.debug(
        "    Data:       requires <project>/data/simulator/addresses.json "
        f"(the build writes it from {root_entry('facility').path}/; "
        "without it the IOC exits)."
    )
    logger.debug(
        "    Images:     `osprey up` builds the virtual-accelerator image "
        "locally for your native architecture. The first run is slow: the native "
        "deps are compiled from source, so no prebuilt aarch64 wheels are "
        "needed. Use `--dev` to bake in your local osprey checkout; "
        "set OSPREY_VA_IMAGE to use a published image."
    )


def _fill_panel_defaults(
    panel_cfg: Any, url: str, path: str, label: str, health_endpoint: str | None = None
) -> None:
    """Fill a partially-specified ``web.panels.<id>`` entry in place.

    Explicit values win: a facility override merged earlier in the build keeps
    whatever it set, and only the keys it left out are derived. ``url`` is
    additionally treated as unset when empty, so a blank override cannot leave
    the panel pointing nowhere. ``health_endpoint`` is filled only for a
    service that serves one (the dispatcher's ``/health``): it is what lets
    the tab health-gate itself instead of treating any answer as healthy.
    """
    if not panel_cfg.get("url"):
        anchored_put(panel_cfg, "url", url)
    if "path" not in panel_cfg:
        anchored_put(panel_cfg, "path", path)
    if "label" not in panel_cfg:
        anchored_put(panel_cfg, "label", label)
    if health_endpoint is not None and "health_endpoint" not in panel_cfg:
        anchored_put(panel_cfg, "health_endpoint", health_endpoint)


def _inject_bluesky_web(bluesky_web: BlueskyWebConfig, project_path: Path) -> None:
    """Wire the bluesky-web sidecar + its web panels into a built project.

    1. Copy the bundled ``templates/services/bluesky_web/`` compose template
       into ``<project>/services/bluesky_web/``.
    2. Write ``services.bluesky_web`` config + register it in
       ``deployed_services`` (so ``find_service_config`` resolves it,
       mirroring ``_inject_bluesky``).
    3. Register the ``web.panels.bluesky`` entry pointing at the sidecar's root
       URL, mirroring ``_inject_dispatch``'s ``events`` panel registration: the
       panel points the proxy at the sidecar ROOT and uses ``path`` to select
       the panel's static mount, so the panel HTML loads there while its
       prefix-relative API fetches reach the sidecar root.
    4. Print a post-build hint (image prerequisite).

    Thin mirror of :func:`_inject_va`/:func:`_inject_bluesky` for the compose
    + config wiring, plus :func:`_inject_dispatch`'s ``web.panels`` setdefault
    idiom for the panel registration.

    Args:
        bluesky_web: Validated bluesky-web configuration from the build profile.
        project_path: Root of the built project.
    """

    # 1. Copy the bundled compose template (located the same way as service templates).
    pkg_services = bundled_services_dir()

    src_dir = pkg_services / "bluesky_web"
    if not src_dir.is_dir():
        logger.warning("No package template for bluesky_web service at %s", src_dir)
        return

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    dest_dir = dest_services_root / "bluesky_web"
    _refresh_service_dir(src_dir, dest_dir, "bluesky_web", _user_owned_services(project_path))

    # 2. Write config.yml entries + register in deployed_services.
    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning("config.yml not found. Skipping the bluesky_web config registration.")
        return

    config = load_config_document(config_path)

    # No ``image`` key: the service builds the local bluesky-web image on
    # first ``osprey up``. Override with OSPREY_BLUESKY_WEB_IMAGE, or
    # set ``services.bluesky_web.image`` here, to use a prebuilt/published image.
    config.setdefault("services", {})
    anchored_put(
        config["services"],
        "bluesky_web",
        _carry_authored_keys(
            config["services"],
            "bluesky_web",
            {
                "path": "./services/bluesky_web",
                "port": bluesky_web.port,
            },
        ),
    )
    deployed = config.get("deployed_services", []) or []
    if "bluesky_web" not in [str(s) for s in deployed]:
        anchored_append(deployed, "bluesky_web")
    config["deployed_services"] = deployed

    # 3. Register the web.panels.bluesky entry. Derive its url from
    # bluesky_web.port so the port is a single source of truth (mirroring the
    # events-panel comment in _inject_dispatch), but write only when the
    # profile has not already set an explicit `web.panels.<id>.url` via a
    # config override (merged earlier in the build); explicit overrides take
    # precedence. Emit a bare sidecar-root `url` plus a per-panel `path`
    # (rather than baking the panel path into `url`) to match the
    # custom-panel proxy convention: the web terminal composes
    # `url.rstrip('/') + '/' + path`, so a path baked into `url` would
    # double-prefix sub-routes. `setdefault` on `path`/`label` honors a
    # facility override.
    default_url = f"${{BLUESKY_WEB_URL:-http://localhost:{bluesky_web.port}}}"
    panel_specs = (("bluesky", "/bluesky/", "Bluesky"),)
    panels = config.setdefault("web", {}).setdefault("panels", {})
    for panel_id, panel_path, label in panel_specs:
        panel_cfg = panels.get(panel_id)
        if panel_cfg is None:
            # Put the complete panel in one shot: anchored_put re-anchors a
            # section comment beneath the new entry, which needs the entry's
            # full subtree to exist at insertion time.
            anchored_put(panels, panel_id, {"url": default_url, "path": panel_path, "label": label})
            continue
        _fill_panel_defaults(panel_cfg, default_url, panel_path, label)

    save_config_document(config_path, config)

    # 4. Post-build hint.
    logger.debug("  ✓ Injected bluesky-web sidecar (port %d)", bluesky_web.port)
    logger.debug(
        "    Panels:     BLUESKY (Plans | Queue | Results). Reach it through the "
        "web-terminal proxy at /panel/bluesky."
    )
    logger.debug(
        "    Images:     `osprey up` builds the bluesky-web image locally "
        "(first run is slow). Use `--dev` to bake in your local osprey checkout; "
        "set OSPREY_BLUESKY_WEB_IMAGE to use a published image."
    )


def _inject_optimizer_web(optimizer_web: OptimizerWebConfig, project_path: Path) -> None:
    """Wire the optimizer-web sidecar and its OPTIMIZER panel into a built project.

    The same four steps as :func:`_inject_bluesky_web`: copy the bundled
    ``templates/services/optimizer_web/`` compose template, write
    ``services.optimizer_web`` and register it in ``deployed_services``, register
    the ``web.panels.optimizer`` entry at the sidecar root with ``path``
    selecting the panel's static mount and ``read_timeout_s`` lifting the panel
    proxy's 30 s bound above the sidecar's own relay budget (an explicit
    ``url``, ``path``, ``label`` or ``read_timeout_s`` from a config override
    wins), and print a post-build hint.

    Args:
        optimizer_web: Validated optimizer-web configuration from the build profile.
        project_path: Root of the built project.
    """
    src_dir = bundled_services_dir() / "optimizer_web"
    if not src_dir.is_dir():
        logger.warning("No package template for the optimizer_web service at %s", src_dir)
        return

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    _refresh_service_dir(
        src_dir,
        dest_services_root / "optimizer_web",
        "optimizer_web",
        _user_owned_services(project_path),
    )

    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning("config.yml not found. Skipping the optimizer_web config registration.")
        return

    config = load_config_document(config_path)

    # No ``image`` key: the service builds the local optimizer-web image on
    # first ``osprey up``. OSPREY_OPTIMIZER_WEB_IMAGE, or
    # ``services.optimizer_web.image`` here, runs a prebuilt image instead.
    config.setdefault("services", {})
    anchored_put(
        config["services"],
        "optimizer_web",
        _carry_authored_keys(
            config["services"],
            "optimizer_web",
            {"path": "./services/optimizer_web", "port": optimizer_web.port},
        ),
    )
    deployed = config.get("deployed_services", []) or []
    if "optimizer_web" not in [str(s) for s in deployed]:
        anchored_append(deployed, "optimizer_web")
    config["deployed_services"] = deployed

    default_url = f"${{OPTIMIZER_WEB_URL:-http://localhost:{optimizer_web.port}}}"
    panels = config.setdefault("web", {}).setdefault("panels", {})
    panel_cfg = panels.get("optimizer")
    if panel_cfg is None:
        anchored_put(
            panels,
            "optimizer",
            {
                "url": default_url,
                "path": "/optimizer/",
                "label": "Optimizer",
                "read_timeout_s": OPTIMIZER_PANEL_READ_TIMEOUT_S,
            },
        )
    else:
        _fill_panel_defaults(panel_cfg, default_url, "/optimizer/", "Optimizer")
        # ``null`` is an explicit choice (unbounded), so only an absent key is filled.
        if "read_timeout_s" not in panel_cfg:
            anchored_put(panel_cfg, "read_timeout_s", OPTIMIZER_PANEL_READ_TIMEOUT_S)

    save_config_document(config_path, config)

    logger.debug("  ✓ Injected optimizer-web sidecar (port %d)", optimizer_web.port)
    logger.debug(
        "    Panels:     OPTIMIZER. Reach it through the web-terminal proxy at /panel/optimizer."
    )
    logger.debug(
        "    Images:     `osprey up` builds the optimizer-web image locally. Use `--dev` to "
        "bake in your local osprey checkout; set OSPREY_OPTIMIZER_WEB_IMAGE to use a "
        "published image."
    )


#: How much longer than one preparation's budget the admin terminal's panel
#: proxy waits on the change-proposals service, so the service's own typed
#: answer (or its timed-out refusal) reaches the page instead of the proxy's 502.
CHANGE_PROPOSALS_PROXY_MARGIN_S = 10.0

#: The ``web.panels.change-proposals.read_timeout_s`` the build writes (an
#: explicit one in the profile's ``config:`` wins).
CHANGE_PROPOSALS_PANEL_READ_TIMEOUT_S = PREPARE_BUDGET_S + CHANGE_PROPOSALS_PROXY_MARGIN_S


def _inject_door_only_service(
    project_path: Path,
    service: str,
    panel_id: str,
    port: int,
    url_env: str,
    panel_extra: Mapping[str, Any] | None = None,
) -> bool:
    """Copy *service*'s bundled template and register it with its door-only panel entry.

    Writes ``services.<service>`` and adds it to ``deployed_services``, then the
    ``web.panels.<panel_id>`` entry at the service root: ``url`` (``url_env``
    with the local port as its default), ``door_only`` and every *panel_extra*
    key. An explicit value from a config override wins; only an absent key is
    filled, since ``null`` is an explicit choice too (an empty ``url`` excepted).

    Returns:
        Whether the config was registered; ``False`` with no bundled template or
        no ``config.yml``.
    """
    src_dir = bundled_services_dir() / service
    if not src_dir.is_dir():
        logger.warning("No package template for the %s service at %s", service, src_dir)
        return False

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    _refresh_service_dir(
        src_dir, dest_services_root / service, service, _user_owned_services(project_path)
    )

    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning("config.yml not found. Skipping the %s config registration.", service)
        return False

    config = load_config_document(config_path)

    config.setdefault("services", {})
    anchored_put(
        config["services"],
        service,
        _carry_authored_keys(
            config["services"], service, {"path": f"./services/{service}", "port": port}
        ),
    )
    deployed = config.get("deployed_services", []) or []
    if service not in [str(s) for s in deployed]:
        anchored_append(deployed, service)
    config["deployed_services"] = deployed

    default_url = f"${{{url_env}:-http://localhost:{port}}}"
    defaults = {"door_only": True, **(panel_extra or {})}
    panels = config.setdefault("web", {}).setdefault("panels", {})
    panel_cfg = panels.get(panel_id)
    if panel_cfg is None:
        anchored_put(panels, panel_id, {"url": default_url, **defaults})
    else:
        if not panel_cfg.get("url"):
            anchored_put(panel_cfg, "url", default_url)
        for key, value in defaults.items():
            if key not in panel_cfg:
                anchored_put(panel_cfg, key, value)

    save_config_document(config_path, config)
    return True


def _inject_change_proposals(change_proposals: ChangeProposalsConfig, project_path: Path) -> None:
    """Wire the change-proposals service and its door-only panel entry into a built project.

    The same steps as :func:`_inject_optimizer_web`: copy the bundled
    ``templates/services/change_proposals/`` compose template, write
    ``services.change_proposals`` and register it in ``deployed_services``,
    and register the ``web.panels.change-proposals`` entry at the service root:
    ``door_only`` (proxied, listed nowhere), no label, and ``read_timeout_s``
    lifting the panel proxy's 30 s bound above one preparation's budget (an
    explicit ``url``, ``door_only`` or ``read_timeout_s`` from a config override
    wins). No profile selects the entry: the build switches it on in an admin
    access level's render only, so in every other render it stays off and
    declares nothing.

    Args:
        change_proposals: Validated change-proposals configuration from the build profile.
        project_path: Root of the built project.
    """
    if not _inject_door_only_service(
        project_path,
        "change_proposals",
        CHANGE_PROPOSALS_PANEL_ID,
        change_proposals.port,
        "CHANGE_PROPOSALS_URL",
        {"read_timeout_s": CHANGE_PROPOSALS_PANEL_READ_TIMEOUT_S},
    ):
        return

    logger.debug("  ✓ Injected the change-proposals service (port %d)", change_proposals.port)
    logger.debug(
        "    Forge:      name it in .env (CHANGE_PROPOSALS_FORGE, CHANGE_PROPOSALS_FORGE_URL, "
        "CHANGE_PROPOSALS_PROJECT, CHANGE_PROPOSALS_TOKEN)."
    )
    logger.debug(
        "    Images:     `osprey up` builds the change-proposals image locally. Use `--dev` "
        "to bake in your local osprey checkout; set OSPREY_CHANGE_PROPOSALS_IMAGE to use a "
        "published image."
    )


def _inject_live_switches(project_path: Path, *, port: int) -> None:
    """Wire the live-switches service and its door-only panel entry into a built project.

    The same steps as :func:`_inject_change_proposals`: copy the bundled
    ``templates/services/live_switches/`` compose template, write
    ``services.live_switches`` and register it in ``deployed_services``, and
    register the ``web.panels.live-switches`` entry at the service root:
    ``door_only`` (proxied, listed nowhere) and no label (an explicit ``url`` or
    ``door_only`` from a config override wins). No profile key turns it on: the
    build injects it for a roster deployment with an admin access level, and
    switches the entry on in an admin's render only.

    Args:
        project_path: Root of the built project.
        port: The service's port, the layout's ``live_switches`` slot.
    """
    if not _inject_door_only_service(
        project_path, "live_switches", LIVE_SWITCHES_PANEL_ID, port, "LIVE_SWITCHES_URL"
    ):
        return

    logger.debug("  ✓ Injected the live-switches service (port %d)", port)
    logger.debug(
        "    Images:     `osprey up` builds the live-switches image locally. Use `--dev` "
        "to bake in your local osprey checkout; set OSPREY_LIVE_SWITCHES_IMAGE to use a "
        "published image."
    )


def _inject_nextcloud_bridge(
    nextcloud_bridge: NextcloudBridgeProfileConfig, project_path: Path
) -> None:
    """Wire the Nextcloud Talk bridge service into a built project.

    1. Copy the bundled ``templates/services/nextcloud_bridge/`` compose
       template into ``<project>/services/nextcloud_bridge/``.
    2. Write ``services.nextcloud_bridge`` config + register it in
       ``deployed_services`` (so ``find_service_config`` resolves it,
       mirroring ``_inject_bluesky``).
    3. Print a post-build hint naming the bot credentials the operator must
       supply — unlike every other injected service, this one cannot come up on
       deploy-minted secrets alone.

    Structurally a thin mirror of :func:`_inject_bluesky`: one poller container,
    one config block, no source-tree staging. It must run *after*
    :func:`_inject_dispatch`, which is what puts ``event_dispatcher`` /
    ``dispatch_worker`` into ``deployed_services`` — the compose template gates
    both its ``depends_on`` and its in-network ``DISPATCHER_URL``/``WORKER_URL``
    on their presence there.

    Args:
        nextcloud_bridge: Validated bridge configuration from the build profile.
            ``BuildProfile.validate`` has already established that a
            ``dispatch:`` block exists and that ``trigger`` names a trigger
            declared in the resolved triggers file.
        project_path: Root of the built project.
    """

    # 1. Copy the bundled compose template (located the same way as service templates).
    pkg_services = bundled_services_dir()

    src_dir = pkg_services / "nextcloud_bridge"
    if not src_dir.is_dir():
        logger.warning("No package template for nextcloud_bridge service at %s", src_dir)
        return

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    dest_dir = dest_services_root / "nextcloud_bridge"
    _refresh_service_dir(src_dir, dest_dir, "nextcloud_bridge", _user_owned_services(project_path))

    # 2. Write config.yml entries + register in deployed_services.
    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning("config.yml not found. Skipping the nextcloud_bridge config registration.")
        return

    config = load_config_document(config_path)

    # ``trigger`` is the one key the compose template reads with NO ``| default``
    # — it renders DISPATCH_TRIGGER straight from here, so a missing key must
    # break the render loudly rather than silently firing another facility's
    # trigger. No ``image`` key: the service builds the local
    # <project>-nextcloud-bridge image on first ``osprey up`` (the
    # template's own ``| default`` supplies that tag). Override with
    # OSPREY_NEXTCLOUD_BRIDGE_IMAGE, or set ``services.nextcloud_bridge.image``
    # here, to use a prebuilt/published image. ``mentions`` is written on every
    # build, so the template always has a value.
    config.setdefault("services", {})
    anchored_put(
        config["services"],
        "nextcloud_bridge",
        _carry_authored_keys(
            config["services"],
            "nextcloud_bridge",
            {
                "path": "./services/nextcloud_bridge",
                "trigger": nextcloud_bridge.trigger,
                "mentions": nextcloud_bridge.mentions,
            },
        ),
    )
    deployed = config.get("deployed_services", []) or []
    if "nextcloud_bridge" not in [str(s) for s in deployed]:
        anchored_append(deployed, "nextcloud_bridge")
    config["deployed_services"] = deployed

    save_config_document(config_path, config)

    # 3. Post-build hint.
    logger.debug("  ✓ Injected Nextcloud Talk bridge (trigger %r)", nextcloud_bridge.trigger)
    logger.debug(
        "    Credentials: set NEXTCLOUD_BASE_URL, NEXTCLOUD_BOT_ACCOUNT, "
        "NEXTCLOUD_APP_PASSWORD and NEXTCLOUD_ROOMS in the project .env before "
        "`osprey up`. These are user-supplied. Unlike the dispatch tokens, deploy "
        "does not mint them, and the bridge aborts at boot naming whichever is "
        "missing."
    )
    logger.debug(
        "    Rooms:       NEXTCLOUD_ROOMS is a comma-separated list of Talk room "
        "tokens. Room membership is the access gate: whoever can post in a "
        "listed room can reach the agent."
    )
    logger.debug(
        "    Images:     `osprey up` builds the nextcloud-bridge image locally "
        "(first run is slow). Use `--dev` to bake in your local osprey checkout; "
        "set OSPREY_NEXTCLOUD_BRIDGE_IMAGE to use a published image."
    )


def _inject_gchat_bridge(gchat_bridge: GChatBridgeProfileConfig, project_path: Path) -> None:
    """Wire the Google Chat bridge service into a built project.

    1. Copy the bundled ``templates/services/gchat_bridge/`` compose template
       into ``<project>/services/gchat_bridge/``.
    2. Write ``services.gchat_bridge`` config + register it in
       ``deployed_services`` (so ``find_service_config`` resolves it,
       mirroring ``_inject_nextcloud_bridge``).
    3. Print a post-build hint naming the Google credentials the operator must
       supply, and the one deployment rule the compose file cannot enforce
       (one bridge per Pub/Sub subscription).

    Structurally a thin mirror of :func:`_inject_nextcloud_bridge` — the other
    chat channel — down to the single ``trigger`` key the template reads with no
    ``| default``. Like it, this must run *after* :func:`_inject_dispatch`,
    which is what puts ``event_dispatcher`` / ``dispatch_worker`` into
    ``deployed_services``; the compose template gates both its ``depends_on``
    and its in-network ``DISPATCHER_URL``/``WORKER_URL`` on their presence there.

    Args:
        gchat_bridge: Validated bridge configuration from the build profile.
            ``BuildProfile.validate`` has already established that a
            ``dispatch:`` block exists and that ``trigger`` names a trigger
            declared in the resolved triggers file.
        project_path: Root of the built project.
    """

    # 1. Copy the bundled compose template (located the same way as service templates).
    pkg_services = bundled_services_dir()

    src_dir = pkg_services / "gchat_bridge"
    if not src_dir.is_dir():
        logger.warning("No package template for gchat_bridge service at %s", src_dir)
        return

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    dest_dir = dest_services_root / "gchat_bridge"
    _refresh_service_dir(src_dir, dest_dir, "gchat_bridge", _user_owned_services(project_path))

    # 2. Write config.yml entries + register in deployed_services.
    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning("config.yml not found. Skipping the gchat_bridge config registration.")
        return

    config = load_config_document(config_path)

    # ``trigger`` is the one key the compose template reads with NO ``| default``
    # — it renders DISPATCH_TRIGGER straight from here, so a missing key must
    # break the render loudly rather than silently firing another facility's
    # trigger. No ``image`` key: the service builds the local
    # <project>-gchat-bridge image on first ``osprey up`` (the template's
    # own ``| default`` supplies that tag). Override with
    # OSPREY_GCHAT_BRIDGE_IMAGE, or set ``services.gchat_bridge.image`` here, to
    # use a prebuilt/published image. ``mentions`` and ``progress_card`` are
    # written on every build, so the template always has a value.
    config.setdefault("services", {})
    config["services"]["gchat_bridge"] = _carry_authored_keys(
        config["services"],
        "gchat_bridge",
        {
            "path": "./services/gchat_bridge",
            "trigger": gchat_bridge.trigger,
            "mentions": gchat_bridge.mentions,
            "progress_card": gchat_bridge.progress_card,
        },
    )
    deployed = config.get("deployed_services", []) or []
    if "gchat_bridge" not in [str(s) for s in deployed]:
        deployed.append("gchat_bridge")
    config["deployed_services"] = deployed

    save_config_document(config_path, config)

    # 3. Post-build hint.
    logger.debug("  ✓ Injected Google Chat bridge (trigger %r)", gchat_bridge.trigger)
    logger.debug(
        "    Credentials: set GCHAT_SA_KEY (host path to the service-account JSON "
        "key, mounted read-only at the same path in the container), "
        "GCHAT_SUBSCRIPTION and GCHAT_APP_ID in the project .env before "
        "`osprey up`. These are user-supplied. Unlike the dispatch tokens, deploy "
        "does not mint them, and the bridge aborts at boot naming whichever is "
        "missing."
    )
    logger.debug(
        "    Subscription: deploy exactly ONE bridge per Pub/Sub subscription. "
        "Pub/Sub load-balances a subscription across its consumers, so a second "
        "deployment on the same name does not duplicate events. It silently splits "
        "them, and each half answers only what it received. Give every "
        "deployment its own subscription on the topic."
    )
    logger.debug(
        "    Images:     `osprey up` builds the gchat-bridge image locally "
        "(first run is slow). Use `--dev` to bake in your local osprey checkout; "
        "set OSPREY_GCHAT_BRIDGE_IMAGE to use a published image."
    )


def _inject_teams_bridge(teams_bridge: TeamsBridgeProfileConfig, project_path: Path) -> None:
    """Wire the Microsoft Teams bridge service into a built project.

    1. Copy the bundled ``templates/services/teams_bridge/`` compose template
       into ``<project>/services/teams_bridge/`` — the one bundled service
       template with a nested directory, because the Azure Functions relay that
       feeds its queue travels beside the compose file and has to reach the
       deployment repo the operator publishes it from.
    2. Write ``services.teams_bridge`` config + register it in
       ``deployed_services`` (so ``find_service_config`` resolves it,
       mirroring :func:`_inject_nextcloud_bridge`).
    3. Print a post-build hint naming the Azure credentials the operator must
       supply, and the one deployment rule the compose file cannot enforce
       (one bridge per Service Bus queue).

    Structurally a thin mirror of :func:`_inject_nextcloud_bridge` and
    :func:`_inject_gchat_bridge` — the other chat channels — down to the single
    ``trigger`` key the template reads with no ``| default``. Like them, this
    must run *after* :func:`_inject_dispatch`, which is what puts
    ``event_dispatcher`` / ``dispatch_worker`` into ``deployed_services``; the
    compose template gates both its ``depends_on`` and its in-network
    ``DISPATCHER_URL``/``WORKER_URL`` on their presence there.

    Args:
        teams_bridge: Validated bridge configuration from the build profile.
            ``BuildProfile.validate`` has already established that a
            ``dispatch:`` block exists and that ``trigger`` names a trigger
            declared in the resolved triggers file.
        project_path: Root of the built project.
    """

    # 1. Copy the bundled compose template (located the same way as service templates).
    pkg_services = bundled_services_dir()

    src_dir = pkg_services / "teams_bridge"
    if not src_dir.is_dir():
        logger.warning("No package template for teams_bridge service at %s", src_dir)
        return

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    dest_dir = dest_services_root / "teams_bridge"
    _refresh_service_dir(src_dir, dest_dir, "teams_bridge", _user_owned_services(project_path))

    # 2. Write config.yml entries + register in deployed_services.
    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning("config.yml not found. Skipping the teams_bridge config registration.")
        return

    config = load_config_document(config_path)

    # ``trigger`` is the one key the compose template reads with NO ``| default``
    # — it renders DISPATCH_TRIGGER straight from here, so a missing key must
    # break the render loudly rather than silently firing another facility's
    # trigger. No ``image`` key: the service builds the local
    # <project>-teams-bridge image on first ``osprey up`` (the template's own
    # ``| default`` supplies that tag). Override with
    # OSPREY_TEAMS_BRIDGE_IMAGE, or set ``services.teams_bridge.image`` here, to
    # use a prebuilt/published image. ``mentions`` is written on every build, so
    # the template always has a value.
    config.setdefault("services", {})
    anchored_put(
        config["services"],
        "teams_bridge",
        _carry_authored_keys(
            config["services"],
            "teams_bridge",
            {
                "path": "./services/teams_bridge",
                "trigger": teams_bridge.trigger,
                "mentions": teams_bridge.mentions,
            },
        ),
    )
    deployed = config.get("deployed_services", []) or []
    if "teams_bridge" not in [str(s) for s in deployed]:
        anchored_append(deployed, "teams_bridge")
    config["deployed_services"] = deployed

    save_config_document(config_path, config)

    # 3. Post-build hint.
    logger.debug("  ✓ Injected Microsoft Teams bridge (trigger %r)", teams_bridge.trigger)
    logger.debug(
        "    Credentials: set TEAMS_APP_ID, TEAMS_APP_SECRET, TEAMS_TENANT_ID, "
        "TEAMS_SERVICEBUS_CONNECTION_STRING and TEAMS_SERVICEBUS_QUEUE in the "
        "project .env before `osprey up`. These are user-supplied. Unlike the "
        "dispatch tokens, deploy does not mint them, and the bridge aborts at "
        "boot naming whichever is missing."
    )
    logger.debug(
        "    Relay:       the bridge reads a Service Bus queue; nothing fills it "
        "until the Azure Functions relay shipped in services/teams_bridge/relay/ "
        "is published and registered as the bot's messaging endpoint. Its "
        "connection string is Send-scoped and separate from the Listen-scoped "
        "one the bridge uses."
    )
    logger.debug(
        "    Queue:       deploy exactly ONE bridge per Service Bus queue. A "
        "queue load-balances across its receivers, so a second deployment on the "
        "same queue does not duplicate events. It silently splits them, and each "
        "half answers only what it received. Give every deployment its own queue."
    )
    logger.debug(
        "    Images:     `osprey up` builds the teams-bridge image locally "
        "(first run is slow). Use `--dev` to bake in your local osprey checkout; "
        "set OSPREY_TEAMS_BRIDGE_IMAGE to use a published image."
    )


def _inject_slack_bridge(slack_bridge: SlackBridgeProfileConfig, project_path: Path) -> None:
    """Wire the Slack bridge service into a built project.

    1. Copy the bundled ``templates/services/slack_bridge/`` compose template
       into ``<project>/services/slack_bridge/``.
    2. Write ``services.slack_bridge`` config + register it in
       ``deployed_services`` (so ``find_service_config`` resolves it,
       mirroring :func:`_inject_teams_bridge`).
    3. Print a post-build hint naming the Slack tokens the operator must
       supply, and the one deployment rule the compose file cannot enforce
       (one bridge per Slack app).

    Structurally a thin mirror of :func:`_inject_teams_bridge` — down to the
    single ``trigger`` key the template reads with no ``| default`` — minus
    the relay: Socket Mode is an outbound connection the bridge opens itself,
    so nothing travels beside the compose file. Like the other chat bridges,
    this must run *after* :func:`_inject_dispatch`, which is what puts
    ``event_dispatcher`` / ``dispatch_worker`` into ``deployed_services``; the
    compose template gates both its ``depends_on`` and its in-network
    ``DISPATCHER_URL``/``WORKER_URL`` on their presence there.

    Args:
        slack_bridge: Validated bridge configuration from the build profile.
            ``BuildProfile.validate`` has already established that a
            ``dispatch:`` block exists and that ``trigger`` names a trigger
            declared in the resolved triggers file.
        project_path: Root of the built project.
    """

    # 1. Copy the bundled compose template (located the same way as service templates).
    pkg_services = bundled_services_dir()

    src_dir = pkg_services / "slack_bridge"
    if not src_dir.is_dir():
        logger.warning("No package template for slack_bridge service at %s", src_dir)
        return

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    dest_dir = dest_services_root / "slack_bridge"
    _refresh_service_dir(src_dir, dest_dir, "slack_bridge", _user_owned_services(project_path))

    # 2. Write config.yml entries + register in deployed_services.
    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning("config.yml not found. Skipping the slack_bridge config registration.")
        return

    config = load_config_document(config_path)

    # ``trigger`` is the one key the compose template reads with NO ``| default``
    # — it renders DISPATCH_TRIGGER straight from here, so a missing key must
    # break the render loudly rather than silently firing another facility's
    # trigger. No ``image`` key: the service builds the local
    # <project>-slack-bridge image on first ``osprey up`` (the template's own
    # ``| default`` supplies that tag). Override with
    # OSPREY_SLACK_BRIDGE_IMAGE, or set ``services.slack_bridge.image`` here, to
    # use a prebuilt/published image. ``mentions`` is written on every build, so
    # the template always has a value.
    config.setdefault("services", {})
    anchored_put(
        config["services"],
        "slack_bridge",
        _carry_authored_keys(
            config["services"],
            "slack_bridge",
            {
                "path": "./services/slack_bridge",
                "trigger": slack_bridge.trigger,
                "mentions": slack_bridge.mentions,
            },
        ),
    )
    deployed = config.get("deployed_services", []) or []
    if "slack_bridge" not in [str(s) for s in deployed]:
        anchored_append(deployed, "slack_bridge")
    config["deployed_services"] = deployed

    save_config_document(config_path, config)

    # 3. Post-build hint.
    logger.debug("  ✓ Injected Slack bridge (trigger %r)", slack_bridge.trigger)
    logger.debug(
        "    Credentials: set SLACK_BOT_TOKEN (xoxb-) and SLACK_APP_TOKEN (xapp-, "
        "connections:write) in the project .env before `osprey up`. These are "
        "user-supplied. Unlike the dispatch tokens, deploy does not mint them, "
        "and the bridge aborts at boot naming whichever is missing."
    )
    logger.debug(
        "    App:         deploy exactly ONE bridge per Slack app. Socket Mode "
        "spreads an app's events across every open connection, so a second "
        "deployment on the same app token does not duplicate events. It silently "
        "splits them, and each half answers only what it received. Give every "
        "deployment its own app."
    )
    logger.debug(
        "    Images:     `osprey up` builds the slack-bridge image locally "
        "(first run is slow). Use `--dev` to bake in your local osprey checkout; "
        "set OSPREY_SLACK_BRIDGE_IMAGE to use a published image."
    )


def _inject_va_archiver(va_archiver: VAArchiverConfig, project_path: Path) -> None:
    """Wire the stored archiver — store plus recorder — into a built project.

    1. Copy the bundled ``mongodb`` and ``archiver_recorder`` compose templates
       into ``<project>/services/``.
    2. Write ``services.{mongodb,archiver_recorder}`` config + register both in
       ``deployed_services``.
    3. Print a post-build hint (deploy-time seed, minted password, what the
       recorder waits for).

    A two-service injector like :func:`_inject_dispatch`, and paired for the
    same reason: a store nothing writes to and a recorder with nowhere to write
    are each half a feature. They are deployed together and the recorder's
    compose template health-gates on the store.

    Must run *after* :func:`_inject_va`, which is what puts
    ``virtual_accelerator`` into ``deployed_services`` — the recorder template
    reads that membership to decide whether it can reuse the VA's image and
    address the IOC in-network, or must be told both from the environment.

    The connection block the agent reads (``archiver.mongodb_archiver.*``) and
    the archive's shape knobs (``va_archiver.*``) are deliberately NOT written
    here: they come from :func:`~osprey.cli.build_profile_archiver.va_archiver_config_overrides`
    on the ordinary config-override path, which an attached project reaches and
    this injector does not.

    Args:
        va_archiver: Validated archiver configuration from the build profile.
        project_path: Root of the built project.
    """

    # 1. Copy the bundled compose templates (located the same way as service
    #    templates). The recorder ships no Dockerfile — it runs the VA's image
    #    with a different command — so there is nothing to build here either.
    pkg_services = bundled_services_dir()

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    owned = _user_owned_services(project_path)

    for name in ("mongodb", "archiver_recorder"):
        src_dir = pkg_services / name
        if not src_dir.is_dir():
            logger.warning("No package template for archiver service %r at %s", name, src_dir)
            continue
        _refresh_service_dir(src_dir, dest_services_root / name, name, owned)

    # 2. Write config.yml entries + register in deployed_services.
    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning("config.yml not found. Skipping the archiver config registration.")
        return

    config = load_config_document(config_path)

    # Only the keys the compose templates read: how the store publishes itself,
    # who it creates, how it compresses and how much memory it may take. They restate profile knobs the
    # agent-side connection block also carries — one profile value rendered into
    # the two places that read it, which is derivation rather than a second home
    # for the fact. No ``image`` key on either service: the store falls to the
    # template's pinned upstream tag, and the recorder to the VA's image.
    config.setdefault("services", {})
    anchored_put(
        config["services"],
        "mongodb",
        _carry_authored_keys(
            config["services"],
            "mongodb",
            {
                "path": "./services/mongodb",
                "port_host": va_archiver.port_host,
                "username": va_archiver.username,
                "compression": va_archiver.compression,
                "memory": va_archiver.memory,
            },
        ),
    )
    anchored_put(
        config["services"],
        "archiver_recorder",
        _carry_authored_keys(
            config["services"],
            "archiver_recorder",
            {"path": "./services/archiver_recorder"},
        ),
    )
    deployed = config.get("deployed_services", []) or []
    for name in ("mongodb", "archiver_recorder"):
        if name not in [str(s) for s in deployed]:
            anchored_append(deployed, name)
    config["deployed_services"] = deployed

    save_config_document(config_path, config)

    # 3. Post-build hint.
    logger.debug(
        "  ✓ Injected archiver store + recorder (port %d, %d-day retention)",
        va_archiver.port_host,
        va_archiver.retention_days,
    )
    logger.debug(
        "    History:    `osprey up` seeds the base series before the "
        "stack starts (minutes on a first deploy, skipped when the knobs have "
        "not changed). Until then the archive is empty and archiver reads "
        "honestly return nothing."
    )
    logger.debug(
        "    Password:   `osprey up` mints %s into .env; the store, the "
        "recorder and the agent all authenticate with that one value.",
        va_archiver.password_env,
    )
    logger.debug(
        "    Recording:  the recorder writes only while control_system.type is "
        "'virtual_accelerator'. On any other control system it idles. It "
        "re-reads that setting on an interval, so the flip needs no restart."
    )


#: The limits view's file, relative to the render root.
LIMITS_DATABASE_PATH = "data/channel_limits.json"


def _inject_limits_database(project_path: Path) -> None:
    """Name the limits view as the render's limits database.

    A render that states a limits block, deployment-wide or for one connector
    type, reads its limits from the file the limits view writes. The path is
    written deployment-wide: a deployment mounts one limits database. A config
    stating no limits block gains nothing.

    Args:
        project_path: Root of the render.
    """
    config_path = project_path / "config.yml"
    if not config_path.exists():
        return
    section = load_config_document(config_path).get("control_system")
    if not isinstance(section, Mapping):
        return
    leaf = connector_types.LIMITS_CHECKING_LEAF
    block = section.get(leaf)
    connector = section.get("connector")
    per_type = isinstance(connector, Mapping) and any(
        isinstance(entry, Mapping) and leaf in entry for entry in connector.values()
    )
    if block is None and not per_type:
        return
    if block is not None and not isinstance(block, Mapping):
        return
    config_update_fields(
        config_path, {f"control_system.{leaf}.database_path": LIMITS_DATABASE_PATH}
    )


def _inject_optimizer(optimizer: OptimizerConfig, project_path: Path) -> None:
    """Wire the optimizer service and its Redis job store into a built project.

    1. Copy the bundled ``templates/services/optimizer/`` compose template into
       ``<project>/services/optimizer/``.
    2. Write ``services.optimizer`` config and register it in
       ``deployed_services``, mirroring :func:`_inject_bluesky_web`.

    ``environments_dir`` is omit-when-unset, like bluesky's ``plan_dir``: its
    absence is what the template's mount guard reads.

    Args:
        optimizer: Validated optimizer configuration from the build profile.
        project_path: Root of the built project.
    """
    src_dir = bundled_services_dir() / "optimizer"
    if not src_dir.is_dir():
        logger.warning("No package template for the optimizer service at %s", src_dir)
        return

    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    _refresh_service_dir(
        src_dir,
        dest_services_root / "optimizer",
        "optimizer",
        _user_owned_services(project_path),
    )

    config_path = project_path / "config.yml"
    if not config_path.exists():
        logger.warning("config.yml not found. Skipping the optimizer config registration.")
        return

    config = load_config_document(config_path)

    # No ``image`` key: the service builds the local optimizer image on first
    # ``osprey up``. OSPREY_OPTIMIZER_IMAGE, or ``services.optimizer.image``
    # here, runs a prebuilt or published image instead.
    block: dict[str, Any] = {
        "path": "./services/optimizer",
        "port": optimizer.port,
    }
    if optimizer.environments_dir:
        # Stored compose-ready: the template mounts it verbatim.
        block["environments_dir"] = _compose_bind_source(optimizer.environments_dir)
    config.setdefault("services", {})
    anchored_put(
        config["services"],
        "optimizer",
        _carry_authored_keys(config["services"], "optimizer", block),
    )
    deployed = config.get("deployed_services", []) or []
    if "optimizer" not in [str(s) for s in deployed]:
        anchored_append(deployed, "optimizer")
    config["deployed_services"] = deployed

    save_config_document(config_path, config)

    logger.debug("  ✓ Injected the optimizer service (port %d)", optimizer.port)
    logger.debug(
        "    Images:     `osprey up` builds the optimizer image locally (first run is "
        "slow: the search stack is large). Use `--dev` to bake in your local checkout; "
        "set OSPREY_OPTIMIZER_IMAGE to use a published image."
    )
    if optimizer.environments_dir:
        logger.debug(
            "    Envs dir:   %s mounted read-only at /app/environments",
            optimizer.environments_dir,
        )


def _inject_model_solver(project_path: Path, *, declares_engines: bool) -> bool:
    """Wire the model solver into a built project that declares engine packages.

    Injected exactly when the deployment declares engine packages
    (``simulation/engines.yaml``) and ``virtual_accelerator`` is in the
    project's ``deployed_services``: the solver runs the VA image, the one
    place the declared engines are installed, and answers for the models the
    VA serves. Otherwise nothing is written and the render is untouched.

    1. Copy the bundled ``templates/services/model_solver/`` compose template
       into ``<project>/services/model_solver/``.
    2. Write ``services.model_solver`` (``path`` and ``port``) and register it
       in ``deployed_services``. An authored port is kept; else the layout's
       ``model_solver`` slot at this deployment's port base, the port
       :func:`osprey.services.model_solver.model_solver_endpoints` resolves.

    Args:
        project_path: Root of the built project.
        declares_engines: Whether the deployment declares engine packages.

    Returns:
        Whether the service was injected.
    """
    from osprey.services.model_solver import SERVICE_KEY, solver_port

    config_path = project_path / "config.yml"
    if not declares_engines or not config_path.exists():
        return False
    config = load_config_document(config_path)
    deployed = config.get("deployed_services", []) or []
    if "virtual_accelerator" not in [str(s) for s in deployed]:
        return False

    src_dir = bundled_services_dir() / SERVICE_KEY
    if not src_dir.is_dir():
        logger.warning("No package template for the model solver at %s", src_dir)
        return False
    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    _refresh_service_dir(
        src_dir,
        dest_services_root / SERVICE_KEY,
        SERVICE_KEY,
        _user_owned_services(project_path),
    )

    config.setdefault("services", {})
    port = solver_port(config)
    block: dict[str, Any] = {"path": f"./services/{SERVICE_KEY}", "port": port}
    anchored_put(
        config["services"],
        SERVICE_KEY,
        _carry_authored_keys(config["services"], SERVICE_KEY, block),
    )
    if SERVICE_KEY not in [str(s) for s in deployed]:
        anchored_append(deployed, SERVICE_KEY)
    config["deployed_services"] = deployed
    save_config_document(config_path, config)

    logger.debug("  ✓ Injected the model solver (127.0.0.1:%d)", port)
    return True


#: The server fleet service's ``services:`` key; its compose service is ``server-fleet``.
SERVER_FLEET_SERVICE = "server_fleet"


def _inject_server_fleet(project_path: Path) -> bool:
    """Wire the server fleet service into a built project when ``channel_directory.fleet`` is set.

    The fleet predicate is read off the project's ``config.yml`` (the
    ``channel_directory_fleet`` predicate: the sub-block is present), so the
    service follows the config whichever way it was authored. With it unset
    nothing is written and the render is untouched.

    1. Copy the bundled ``templates/services/server_fleet/`` compose template into
       ``<project>/services/server_fleet/``.
    2. Write ``services.server_fleet`` (``path`` and ``port``) and register it in
       ``deployed_services``. An authored port is kept; else the layout's
       ``server_fleet`` slot at this deployment's port base, the port
       :func:`osprey.server_fleet_connection.fleet_url` resolves. Authored
       ``mounts`` are kept too: what the deployment's roster sources read.

    Its role (it reads the target) is the bundled template's
    (``compose_generator.BUNDLED_SERVICE_ROLES``), which stages its
    ``config.yml`` with the deployed machines readdressed by compose name.

    Args:
        project_path: Root of the built project.

    Returns:
        Whether the service was injected.
    """
    from osprey.port_layout import default_port, resolve_port_base

    config_path = project_path / "config.yml"
    if not config_path.exists():
        return False
    config = load_config_document(config_path)
    section = config.get("channel_directory")
    if not isinstance(section, Mapping) or section.get("fleet") is None:
        return False

    src_dir = bundled_services_dir() / SERVER_FLEET_SERVICE
    if not src_dir.is_dir():
        logger.warning("No package template for the server fleet service at %s", src_dir)
        return False
    dest_services_root = project_path / SERVICES_DIR
    dest_services_root.mkdir(exist_ok=True)
    _copy_shared_service_partials(dest_services_root)
    _refresh_service_dir(
        src_dir,
        dest_services_root / SERVER_FLEET_SERVICE,
        SERVER_FLEET_SERVICE,
        _user_owned_services(project_path),
    )

    config.setdefault("services", {})
    previous = config["services"].get(SERVER_FLEET_SERVICE)
    port = previous.get("port") if isinstance(previous, Mapping) else None
    if not port:
        port = default_port(SERVER_FLEET_SERVICE, base=resolve_port_base(config))
    block: dict[str, Any] = {"path": f"./services/{SERVER_FLEET_SERVICE}", "port": int(port)}
    if isinstance(previous, Mapping) and previous.get("mounts"):
        block["mounts"] = previous["mounts"]
    anchored_put(
        config["services"],
        SERVER_FLEET_SERVICE,
        _carry_authored_keys(config["services"], SERVER_FLEET_SERVICE, block),
    )
    deployed = config.get("deployed_services", []) or []
    if SERVER_FLEET_SERVICE not in [str(s) for s in deployed]:
        anchored_append(deployed, SERVER_FLEET_SERVICE)
    config["deployed_services"] = deployed
    save_config_document(config_path, config)

    logger.debug("  ✓ Injected the server fleet service (127.0.0.1:%d)", int(port))
    return True
