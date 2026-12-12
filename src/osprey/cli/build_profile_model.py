"""The ``BuildProfile`` dataclass — the parsed shape of a profile and its validator.

Holds the 36 profile fields and the consistency checks a profile must pass
before a build touches disk. Kept separate from the YAML loader so the shape
and its rules can be imported (and constructed in tests) without pulling in
preset resolution or ``extends`` merging.
"""

from __future__ import annotations

import contextlib
import os
import warnings
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from osprey import repo_layout
from osprey.agent_record.config import (
    AgentRecordConfig,
    agent_record_errors,
)
from osprey.agent_runner.build_artifacts.catalog import DEFAULT_CLAUDE_MD_TEMPLATE
from osprey.build.modes import VALID_CHANNEL_FINDER_MODES
from osprey.deployment.graphdb_service import (
    GRAPHDB_SERVICE_NAME,
    resolve_graphdb_service_config,
)
from osprey.deployment.qmd_service import DEFAULT_PORT as QMD_DEFAULT_PORT
from osprey.deployment.qmd_service import (
    QMD_SERVICE_NAME,
    resolve_qmd_service_config,
)
from osprey.interfaces.web_terminal.dock_layout import layout_keys
from osprey.interfaces.web_terminal.presets import preset_refusal
from osprey.port_layout import LAYOUT, WORKER_MAX, PortSlot, default_port, resolve_port_base
from osprey.profiles.providers import PROVIDERS_FILENAME
from osprey.profiles.web_panels import BUILD_PANELS, BUILTIN_PANELS, UNIVERSAL_PANELS
from osprey.services.watchdog.config import watchdog_errors
from osprey_connectors.connection import ENV_NAME_RE
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.logger import get_logger
from osprey_facility.errors import FacilityBuildError
from osprey_facility.roots import FacilityRoots

from .build_profile_archiver import (
    VAArchiverConfig,
    _expand_dotted,
    va_archiver_errors,
    va_mock_archiver_errors,
)
from .build_profile_deploy import DeployConfig
from .build_profile_health import health_url_key_errors
from .build_profile_presets import (
    resolve_service_template,
    resolve_triggers_path,
)
from .build_profile_schema import (
    DEFAULT_LISTS_MODE,
    SECOND_LANE_PORT_STRIDE,
    VALID_DISPATCH_TRANSPORTS,
    AppEntry,
    BlueskyConfig,
    BlueskyWebConfig,
    ChangeProposalsConfig,
    DispatchConfig,
    EnvConfig,
    EnvironmentConfig,
    GChatBridgeProfileConfig,
    LifecycleConfig,
    ListsMode,
    McpServerDef,
    NextcloudBridgeProfileConfig,
    OptimizerConfig,
    OptimizerWebConfig,
    ProfileProvenance,
    ServiceDef,
    SlackBridgeProfileConfig,
    TeamsBridgeProfileConfig,
    VAConfig,
    WatchdogsBlock,
    bind_env_errors,
    env_names_errors,
    http_errors,
    listens_errors,
    mounts_errors,
    network_mode_errors,
    optimizer_errors,
    osprey_declares_binding,
)
from .build_profile_va_faults import (
    live_standin_errors,
    pva_port_errors,
    standin_baseline_errors,
)
from .derived_keys import derived_key_errors
from .profile_conventions import library_selection, validate_convention_sources

if TYPE_CHECKING:
    from osprey.apps.errors import Violation

DISPATCH_PAIR_SERVICES = ("event_dispatcher", "dispatch_worker")
"""The two services the ``dispatch:`` block deploys as one unit. They share a
network by construction, so ``dispatch.network:`` is their only network knob
and a per-half ``network:`` is rejected rather than honored."""

SERVER_FLEET_SERVICE = "server_fleet"
"""Service key of the server fleet service, the one bundled service with a
``mounts`` axis: its roster sources read the facility's own records."""

SERVICE_AXES = frozenset({"path", "image", "port", "network", "http", "listens", "bind_env", "env"})
"""The generic keys any ``services.<name>`` block may carry, whatever the service.
``path``, ``image`` and ``port`` are read off every block by the compose
generator and the port layout; ``network``, ``http``, ``listens``, ``bind_env``
and ``env`` are the per-service axes the scans below validate. A bundled
service's closed key set is its manifest rows plus these."""

_GRAPH_MODE = "graph"
"""The one channel-finder paradigm that answers from a graph store rather than a
channel-database file, and so the one with a service prerequisite. A member name
of :data:`VALID_CHANNEL_FINDER_MODES`, not a second enumeration — the rule below
is about this paradigm alone."""

_GRAPHDB_CONFIG_PREFIX = f"services.{GRAPHDB_SERVICE_NAME}"
"""Dotted-key spelling of the graph-store block on a profile's ``config:`` surface."""

_QMD_CONFIG_PREFIX = f"services.{QMD_SERVICE_NAME}"
"""Dotted-key spelling of the qmd sidecar's block on a profile's ``config:`` surface."""

LIVE_SWITCHES_SERVICE = "live_switches"
"""The live-switches service's key in ``services:`` and its layout slot's name."""

_CHANNEL_FINDER_SERVER_ENABLED_KEY = "claude_code.servers.channel-finder.enabled"
"""The switch a render flips to take the channel finder out of its render."""

_HYBRID_SEARCH_BLOCK_KEY = "ariel.search_modules.hybrid"
"""The ARIEL search module the qmd sidecar answers; ``None`` here removes it."""

_HYBRID_SEARCH_ENABLED_KEY = f"{_HYBRID_SEARCH_BLOCK_KEY}.enabled"
"""The switch that takes hybrid logbook search out of a render."""

_PROVIDER_CATALOG_LEAF = "providers"
"""The ``api:`` member the provider catalog is rendered into."""

_PROVIDER_CATALOG_KEY = f"api.{_PROVIDER_CATALOG_LEAF}"
"""Dotted-key spelling of the block ``providers.yml`` owns. A profile that
spells it is refused by :func:`provider_catalog_key_errors`."""

_MISSING = object()
"""Sentinel for "this profile says nothing about that key"."""

_LOGGER = get_logger("build")

_WARNED_CHANNEL_DIRECTORY: set[str] = set()
"""The ``channel_directory`` warnings already printed: a build validates its profile
once per render pass, and one fact about the build is one line."""

_HOST_NETWORK_MODE = "host"
"""The member of ``VALID_NETWORK_MODES`` whose services share the host's own
network namespace, and so bind host ports directly instead of publishing them
through compose. Two rules below turn on it: the dispatch workers spend host
ports only in this mode, and only in this mode can they overrun the layout."""

_UNSEEDED_SLOTS = frozenset(
    {"worker", "dispatch_bus", "bluesky_second_lane", "va_standin", "facility"}
)
"""Layout slots :meth:`BuildProfile._layout_seed` deliberately leaves out.

``worker`` is walked from the dispatch block instead, under the host-network
predicate that decides whether the band is published at all, and
``dispatch_bus`` is claimed from the same block, under that predicate and the
bus transport. ``va_standin`` is
the very port the ledger's consumer is testing — seeding it would make
``live_standin: true``, which resolves to exactly that slot, collide with
itself. ``bluesky_second_lane`` is opt-in and derived, and is claimed from the
lane it is derived from. ``facility`` is the band a deployment spends on its
own services, so the framework publishes nothing there to claim.
"""

_SLOT_CLAIM_ALIASES: dict[str, tuple[str, ...]] = {
    "dispatcher": ("dispatch.dispatcher_port",),
    "tiled": ("bluesky.tiled_port",),
    "bluesky": ("bluesky.port",),
    "bluesky_web": ("bluesky_web.port",),
    "optimizer": ("optimizer.port",),
    "optimizer_web": ("optimizer_web.port",),
    "change_proposals": ("change_proposals.port",),
    "mongo": ("va_archiver.port_host",),
}
"""Ledger keys that move a layout slot under a name other than the slot's own.

A slot is seeded only when nothing already in the ledger names it. The
``services.<name>.<field>`` key the slot itself declares is checked directly;
these are the slots a profile ALSO moves from a top-level block, whose key is
not that spelling. Seeding beside one of them would claim the layout port a
service has just been moved off.
"""


def _config_lookup(config: Any, dotted_key: str) -> Any:
    """Read *dotted_key* off a profile's ``config:`` overlay, or ``_MISSING``.

    The overlay is authored in dotted keys and that is the only spelling the
    renderer applies, but a hand-written profile can nest the same path — and
    can nest part of it (``claude_code.servers:`` holding a ``channel-finder:``
    mapping). Longest match at each step, so a key that IS spelled dotted is
    found before the walk tries to descend into it.

    Args:
        config: A profile's ``config:`` block, whatever shape it parsed as.
        dotted_key: The full path, in the dotted spelling.

    Returns:
        The value, or :data:`_MISSING` when no spelling of that path is set.
    """
    node: Any = config
    parts = dotted_key.split(".")
    index = 0
    while index < len(parts):
        if not isinstance(node, dict):
            return _MISSING
        for end in range(len(parts), index, -1):
            candidate = ".".join(parts[index:end])
            if candidate in node:
                node = node[candidate]
                index = end
                break
        else:
            return _MISSING
    return node


def _config_service_block(config: Any, service: str) -> Any:
    """Read the ``services.<service>`` block a profile's ``config:`` spells.

    The resolved profile is the only surface that decides which service blocks a
    build renders, so this reads the ``config:`` overlay through
    :func:`~osprey.cli.build_profile_archiver._expand_dotted` — the same path
    tree the renderer writes into, so ``services.graphdb.uri`` as a dotted key,
    a nested ``services:`` mapping, and any mixture of the two all answer alike.

    Args:
        config: A profile's ``config:`` block, whatever shape it parsed as.
        service: The service's key in the rendered ``services:`` section
            (``graphdb``, ``postgresql``, …), not its compose name.

    Returns:
        :data:`_MISSING` when no spelling addresses that service; ``None`` when
        the profile spells the block with no value, which is how a block is
        removed; otherwise the block itself.
    """
    services = _expand_dotted(config).get("services")
    if not isinstance(services, dict) or service not in services:
        return _MISSING
    return services[service]


def provider_catalog_key_errors(config: Any) -> list[str]:
    """Refuse a ``config:`` block that declares a provider.

    ``api.providers`` is rendered from :data:`~osprey.profiles.providers`'s
    ``providers.yml`` — the catalog beside ``profile.yml`` — so a ``config:``
    entry beneath that key is a second catalog, and the render is the copy that
    wins. Kept out of :data:`~osprey.cli.derived_keys.DERIVED_KEYS` because the
    fix differs in kind: a derived key is removed and its profile FIELD set,
    while a provider is moved into a sibling file the operator keeps.

    Read through :func:`~osprey.cli.build_profile_archiver._expand_dotted`, so
    the whole dotted key, a dotted prefix over a mapping, and a fully nested
    ``api:`` block are all seen — they address the same rendered leaves.

    Args:
        config: A profile's ``config:`` block, whatever shape it parsed as. A
            non-mapping is somebody else's refusal and yields nothing here.

    Returns:
        One error per declared provider, naming the key and the file to declare
        it in; one naming the bare branch when it is spelled with no entries.
        Empty when the block declares none.
    """
    api = _expand_dotted(config).get("api")
    if not isinstance(api, dict) or _PROVIDER_CATALOG_LEAF not in api:
        return []
    entries = api[_PROVIDER_CATALOG_LEAF]
    named = sorted(str(name) for name in entries) if isinstance(entries, dict) else []
    keys = [f"{_PROVIDER_CATALOG_KEY}.{name}" for name in named] or [_PROVIDER_CATALOG_KEY]
    return [
        f"config: {key} is rendered by the build from {PROVIDERS_FILENAME}. "
        f"Declare the provider there and remove it from profile.yml."
        for key in keys
    ]


def project_name_errors(project_name: Any) -> list[str]:
    """Refuse a ``project_name:`` that is empty or not compose's own spelling.

    The value is used verbatim as the compose project, the volume prefix and
    the image-tag stem, so it must already be what compose would normalize it
    to; a value compose would rewrite would name one thing in the profile and
    another on the host. An absent value (``None``) is not judged here: a
    bundled preset carries none, and ``osprey build`` refuses a repo without
    one with the line to add.

    Args:
        project_name: The profile's top-level ``project_name:`` value.

    Returns:
        One error when the value is unusable, naming the normalized spelling;
        empty when it is usable or absent.
    """
    from osprey.deployment.compose_generator import _normalize_compose_name

    if project_name is None:
        return []
    if not isinstance(project_name, str) or not project_name.strip():
        return [
            f"Profile 'project_name' must be a non-empty name (got {project_name!r}). It "
            f"names this deployment's compose project, volumes and images."
        ]
    normalized = _normalize_compose_name(project_name)
    if not normalized:
        return [
            f"Profile 'project_name' {project_name!r} has no character a compose project "
            f"name may use. Use lowercase letters, digits, '_' and '-'."
        ]
    if normalized != project_name:
        return [
            f"Profile 'project_name' {project_name!r} is not a valid compose project name. "
            f"Write it as `project_name: {normalized}` — lowercase letters, digits, '_' and "
            f"'-', starting and ending with a letter or digit."
        ]
    return []


def render_key_errors(config: Any) -> list[str]:
    """Refuse a profile that spells the render projection the build derives.

    ``modules.web_terminals.renders`` is the build's account of every login
    it renders — each entry's ``kind``, ``project`` and ``project_path``
    derived from the file's location and the top-level ``project_name:``
    (:func:`~osprey.deployment.web_terminals.render_naming.render_projection`),
    its ``extra_mounts``, ``seed_base`` and ``image`` read from the file's top
    level. A profile spelling of any of it is a second home for one fact.

    Args:
        config: A profile's ``config:`` block, whatever shape it parsed as.

    Returns:
        One error naming the key when the profile spells it; empty otherwise.
    """
    modules = _expand_dotted(config).get("modules")
    web_terminals = modules.get("web_terminals") if isinstance(modules, dict) else None
    if not isinstance(web_terminals, dict) or "renders" not in web_terminals:
        return []
    return [
        "config: modules.web_terminals.renders is written by the build, which derives "
        "every entry from the login files in tiers/ and from project_name; set "
        "extra_mounts, seed_base or image at the top of the login file instead. "
        "Delete modules.web_terminals.renders from profile.yml."
    ]


def _preset_rewrite(name: str, members: list[Any]) -> str:
    """How to write a ``label: [ids]`` preset as a dock layout: one panel per tile."""
    ids = [str(member) for member in members] or ["<panel id>"]
    if len(ids) == 1:
        return f"rewrite it as a layout, e.g. {name!r}: {{tabs: [{ids[0]}]}}"
    tiles = ", ".join(f"{{tabs: [{pid}]}}" for pid in ids)
    return f"rewrite it as a layout, e.g. {name!r}: {{split: row, items: [{tiles}]}} (side by side)"


def panel_preset_errors(name: str, layout: Any, is_known: Callable[[str], bool]) -> list[str]:
    """Refuse a ``panel_presets`` entry that is not a dock layout over shown panels.

    The layout rules are :func:`osprey.interfaces.web_terminal.presets.preset_refusal`,
    the ones the terminal applies to ``web.presets`` at startup, one panel per
    tile included; the build adds that every panel a tile names must be a panel
    this render shows (``is_known``). The retired ``label: [ids]`` list form is
    refused with the layout to write instead.

    Returns:
        One error per problem with the entry; empty when it is a valid preset.
    """
    where = f"panel_presets[{name!r}]"
    refusal = preset_refusal(layout)
    if refusal is not None:
        if isinstance(layout, list):
            refusal = f"is the retired list-of-panel-ids form; {_preset_rewrite(name, layout)}"
        return [f"{where} {refusal}"]
    return [
        f"Unknown {where} member {key!r}: not in web_panels (the selection is what "
        f"shows a tab), not universal ({sorted(UNIVERSAL_PANELS)}) and not the panel "
        f"of an application this login shows"
        for key in layout_keys(layout)
        if not is_known(key)
    ]


# VALID_CHANNEL_FINDER_MODES is imported from the build-time kernel
# (osprey.build.modes) so the validators below can use it while the definition
# lives below the cli layer.


def _classifiable_server_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """A server spec with its null keys gone, which read the same as absent ones."""
    clean = {key: value for key, value in spec.items() if value is not None}
    permissions = clean.get("permissions")
    if isinstance(permissions, dict):
        clean["permissions"] = {
            key: value for key, value in permissions.items() if value is not None
        }
    return clean


@dataclass
class BuildProfile:
    """Complete build profile parsed from YAML."""

    name: str
    project_name: str | None = None
    """The deployment's own name (``project_name:``), tracked in the profile.

    Every host-visible name derives from it: the compose project, the volume
    prefix, the ``<project>:local`` image tags, and each render
    ``build/<project_name>-<render>``. Distinct from :attr:`name`, which is a
    display label, and from the checkout's folder name, which ``osprey init``
    reads once to propose a value. :meth:`validate` holds it to the spelling
    compose itself would use. ``None`` only for a document no repo holds — a
    bundled preset — which ``osprey build`` refuses to render.
    """
    machine: str | None = None
    """The deployment's machine root (``machine:``), as a path relative to the
    profile directory naming a facility directory, typically inside a git
    submodule holding the facility's own machine repository.

    Set, the build reads every machine fact (identity, classes, records,
    models, decks, seeds, limits, scenarios) from that directory and only the
    deployment's own content (``knowledge/``, ``ariel/``, ``benchmarks/``)
    from the ``facility/`` tree beside the profile. Unset, that tree plays
    both roles. Root-only: a login may
    not restate it, because the machine a deployment drives is deployment-wide.
    :meth:`validate` checks only that it is a non-empty string; the location
    itself is checked by :meth:`resolved_facility_roots`, which build,
    ``osprey facility`` and ``osprey validate`` all go through.
    """
    deploy: DeployConfig | None = None
    """Where this project is built, pushed, and run (``deploy:``).

    ``None`` for a profile that declares no deployment coordinates — the
    default, and correct for anything only ever built locally. The CI
    scaffolding verbs read it; nothing in the ordinary build path does. Not to
    be confused with :attr:`deploy_services`, which is about the project's own
    container stack rather than where that stack lands.
    """
    deploy_services: bool = True
    """Whether this project scaffolds its own container-services stack.

    ``True`` (default) builds a self-contained, deployable project: service
    templates are copied and ``services.*``/``deployed_services`` config is
    written for every declared/injected service.

    ``False`` marks an *attached* project — one that connects to a services
    stack deployed by another OSPREY project on the same host. Service sections
    in the profile (own or inherited) are parsed and validated but scaffold
    nothing: no ``services/`` directory, no ``services.*`` blocks, and an empty
    ``deployed_services`` list. Its terminal images reach the shared stack via
    client config (e.g. ``bluesky.bridge_url``) over host networking.
    """
    provider: str | None = None
    model: str | None = None
    channel_finder_mode: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    mcp_servers: dict[str, McpServerDef] = field(default_factory=dict)
    services: dict[str, ServiceDef] = field(default_factory=dict)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    """Python-environment declaration (``environment:``). Always present; an
    absent block parses to an all-default :class:`EnvironmentConfig` whose
    ``python`` is ``None`` and whose lists are empty, so consumers never need a
    ``None`` check. Coexists with :attr:`dependencies` — both contribute
    packages to the built environment."""
    dependencies: list[str] = field(default_factory=list)
    requires_osprey_version: str | None = None  # PEP 440 specifier, e.g. ">=0.12.0"
    osprey_install: str = (
        # "local" (auto-detect from importlib.metadata: editable → source tree,
        # otherwise pin to running version) | "pip" | PEP 508 spec
        # (e.g. "osprey-framework==2026.5.0")
        "local"
    )
    python_env: str = "project"  # "project" | "build" | absolute path to Python executable
    hooks: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    agents: list[str] = field(default_factory=list)
    output_styles: list[str] = field(default_factory=list)
    web_panels: list[str] = field(default_factory=list)
    default_panel: str | None = None
    panel_presets: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Named panel layouts ("presets") rendered into ``web.presets``. Each key is
    the display label, each value a dock layout in collection form: a tile
    ``{tabs: [<panel id>], showing?, size?}`` naming the one panel it shows, or a
    split ``{split: row|column, items: [...], size?}``. Panel ids are built-ins
    or custom ``web.panels.<id>.url``-backed ids, never the terminal; a tile
    naming several is refused. A human applies one
    from the Web Terminal "+" popover's "Layouts" section; the agent applies one
    by name. Empty (the default) renders no ``web.presets`` block. Validated at
    build time by :func:`panel_preset_errors`; the retired list-of-ids form is
    refused with the layout to write instead.
    """
    claude_md_template: str = DEFAULT_CLAUDE_MD_TEMPLATE
    """Bundled `templates/claude_code/<filename>` to render as CLAUDE.md;
    "CLAUDE.md.j2" when the profile names none. Lets a preset pick an alternate render
    (e.g. "CLAUDE.logbook.md.j2" for the logbook-research bundle). This is the
    one channel for the rendered CLAUDE.md: the project copy is build-owned, so
    the ``project/`` mirror rejects a hand-written one.
    """
    artifact_server: dict[str, Any] = field(default_factory=dict)
    """Overrides merged into config.yml's ``artifact_server`` block (the
    artifacts-gallery server). Supported subkeys: ``host``, ``port``,
    ``auto_launch``, and ``extension_types`` — ``{key: {label, base_form,
    viewer?}}``, each a ``kind`` conforming to one base form, its optional
    viewer a ``.js``/``.mjs`` path under the profile's ``project/`` mirror.
    """
    dispatch: DispatchConfig | None = None
    bluesky: BlueskyConfig | None = None
    virtual_accelerator: VAConfig | None = None
    bluesky_web: BlueskyWebConfig | None = None
    optimizer: OptimizerConfig | None = None
    optimizer_web: OptimizerWebConfig | None = None
    change_proposals: ChangeProposalsConfig | None = None
    nextcloud_bridge: NextcloudBridgeProfileConfig | None = None
    gchat_bridge: GChatBridgeProfileConfig | None = None
    teams_bridge: TeamsBridgeProfileConfig | None = None
    slack_bridge: SlackBridgeProfileConfig | None = None
    va_archiver: VAArchiverConfig | None = None
    """The stored archive a simulated deployment keeps its history in
    (``va_archiver:``).

    ``None`` for a profile that declares none — history then comes from
    whatever archiver ``config:`` selects, including the synthesizing mock. When
    present, the block carries every knob the store's shape depends on and the
    build derives the connector's connection keys from it (see
    :mod:`osprey.cli.build_profile_archiver`).
    """
    agent_record: AgentRecordConfig = field(default_factory=AgentRecordConfig)
    """Where the deployment's one agent record lives (``agent_record:``).

    Never ``None``: every deployment keeps a record, and a profile that spells
    no block gets the defaults — the embedded backend, with no store container.
    The resolved block is written into the rendered ``config.yml`` under the
    top-level key ``agent_record`` (see :mod:`osprey.agent_record.config`).
    """
    apps: dict[str, AppEntry] = field(default_factory=dict)
    """The applications this deployment runs (``apps:``), by the name of their
    ``apps/<name>/`` directory. Listing one turns it on; a login render carries
    the deployment's entries merged with the login's ``shown`` choices."""
    lists: ListsMode = DEFAULT_LISTS_MODE
    """How a login's selection lists relate to the deployment's (``lists:``);
    spelled in a login file only. Decides whether a listed application is
    shown by default (:meth:`app_shown`)."""
    watchdogs: WatchdogsBlock = field(default_factory=dict)
    """The deployment's watchdogs (``watchdogs:``), as the author spelled them.

    A name-keyed map, empty for a profile that declares none. Each watchdog's
    files live in ``agent/watchdogs/<name>/``; the block's rules are
    :func:`~osprey.services.watchdog.config.watchdog_errors`'.
    """
    provenance: ProfileProvenance | None = None
    """What ``osprey init`` materialized this profile from (``provenance:``).

    ``None`` for a bundled preset and for a hand-written profile, neither of
    which was materialized from anything. Carried through resolution unchanged:
    the build reads it to compare against the installed preset, and never
    rewrites it — the profile records its own origin, not the last build's.
    """

    def __post_init__(self) -> None:
        """Declare the derived attributes resolution stamps on afterwards.

        ``inherited_preset`` is the bundled preset this profile's ``extends:``
        chain reached, or ``None`` when it reached none. Deliberately NOT a
        dataclass field: every field of this class is a YAML profile key, and
        ``tests/cli/test_emit_partition.py`` holds the emitter to that by
        classifying each one. This is the opposite — something *resolution*
        derived, carried beside what the profile says the way
        ``excluded_artifacts`` is, and stamped on by whoever resolved the
        document (:func:`~osprey.cli.build_profile_load.load_profile_document`
        and :func:`~osprey.cli.build_profile_resolve.resolve_build_document`).

        Being a non-field attribute has a cost worth knowing: the dataclass
        machinery does not see it, so ``dataclasses.replace`` returns a copy
        with the stamp reset to ``None``, ``dataclasses.asdict`` omits it, and
        ``==`` ignores it. A caller that copies a resolved profile and still
        needs the stamp has to carry it across itself.

        It exists because the preset-side ``app_template:`` key is consumed
        during resolution. A profile that names a preset in ``provenance:`` can
        be asked again; a hand-written profile that only ``extends:`` a bundled
        preset has no other record of which packaged data bundle its tree came
        from. Initialized here rather than as a class attribute so each instance
        owns it, and so a profile nothing stamped reads as "no preset" instead
        of raising.
        """
        self.inherited_preset: str | None = None

    def app_shown(self, name: str) -> bool:
        """Whether this render's card shows application *name*.

        An unlisted application is never shown. A listed one is shown when its
        entry says so, and otherwise by the ``lists:`` default: shown under
        ``add``, hidden under ``own``.

        Args:
            name: The application's name.

        Returns:
            Whether the card shows it.
        """
        entry = self.apps.get(name)
        if entry is None:
            return False
        if entry.shown is not None:
            return entry.shown
        return self.lists == "add"

    def app_panel_hidden(self, name: str) -> bool:
        """Whether this render keeps application *name*'s panel off the sidebar.

        Args:
            name: The application's name.

        Returns:
            True only when its entry says ``panel_hidden: true``.
        """
        entry = self.apps.get(name)
        return entry is not None and entry.panel_hidden is True

    def _validate_apps(self, profile_dir: Path) -> tuple[list[str], tuple[Violation, ...]]:
        """Return validation errors for the ``apps:`` block, closed against the manifests.

        Every listed name must be an application under ``apps/<name>/`` or one an
        installed package declares (:mod:`osprey.apps.origin`), every
        ``services.<key>`` one of that application's containers, every axis
        value well-formed, and ``config`` set only for an application with a
        container, the one part that reads it.

        Args:
            profile_dir: The profile root, whose ``apps/`` holds the applications.

        Returns:
            The human-readable error messages, and the violations of every listed
            application whose manifest is refused. :meth:`validate` keeps the
            violations whole, so each is printed with its rule as ``osprey app
            check`` prints it, never folded into a profile error. A refused
            application is checked no further and is not reported as naming no
            application; the others are checked as usual. A ``corpora`` name the
            profile's ``services.qmd.corpora`` cannot serve is a violation too
            (:func:`~osprey.apps.loader.corpus_violations`). Both empty when the
            block is valid.
        """
        if not self.apps:
            return [], ()
        from osprey.apps.errors import AppManifestError
        from osprey.apps.loader import MANIFEST_FILE, corpus_violations
        from osprey.apps.loader import load as load_apps
        from osprey.apps.origin import installed_apps

        from .application_material import application_dirs

        installed = installed_apps()
        refused: tuple[Violation, ...] = ()
        try:
            loaded = load_apps(profile_dir, self.apps, installed=installed)
        except AppManifestError as exc:
            loaded = list(exc.loaded)
            refused = exc.violations
        manifests = {m.name: m for m in loaded}
        refused_names = {v.app for v in refused}

        errors: list[str] = []
        dirs = application_dirs(profile_dir)
        found = [d.name for d in dirs if (d / MANIFEST_FILE).is_file()]
        known = ", ".join(sorted({*found, *installed})) or "none"
        for name, entry in sorted(self.apps.items()):
            if name in refused_names:
                continue
            manifest = manifests.get(name)
            if manifest is None:
                errors.append(
                    f"apps.{name} names no application: there is no apps/{name}/app.yml and "
                    f"no installed package declares one (applications here: {known})."
                )
                continue
            if entry.access is not None:
                errors.extend(self._app_access_errors(name, entry.access))
            if entry.config and not manifest.containers:
                errors.append(
                    f"apps.{name}.config is read by no part of {name}: its app.yml declares "
                    "no container, and only a container is handed the config."
                )
            for key, axes in sorted(entry.services.items()):
                where = f"apps.{name}.services.{key}"
                if key not in manifest.containers:
                    containers = ", ".join(sorted(manifest.containers)) or "none"
                    errors.append(
                        f"{where} names no container of {name}: its app.yml declares {containers}."
                    )
                    continue
                if axes.network is not None:
                    errors.extend(network_mode_errors(axes.network, f"{where}.network"))
                if axes.env is not None:
                    errors.extend(env_names_errors(axes.env, f"{where}.env"))
                if axes.mounts is not None:
                    if manifest.containers[key].runtime is None:
                        errors.append(
                            f"{where}.mounts is for a runtime: osprey container; {key} runs "
                            "its own image, whose compose fragment states its binds."
                        )
                    else:
                        errors.extend(mounts_errors(axes.mounts, f"{where}.mounts"))
        unservable = corpus_violations(
            manifests.values(), _config_service_block(self.config, QMD_SERVICE_NAME)
        )
        return errors, (*refused, *unservable)

    def resolved_facility_roots(self, profile_dir: Path) -> FacilityRoots:
        """Resolve where this deployment reads machine facts and its own content.

        The one resolution point for ``machine:``, shared by the build,
        ``osprey facility`` and ``osprey validate``. The content root is always
        the facility row beside the profile (``<profile dir>/facility``); the
        machine root is the same directory unless ``machine:`` names another
        one.

        A named machine root must not overlap the content root in either
        direction, since one tree would then be read in both roles; and it
        must hold ``identity.yaml``. The identity requirement is what catches
        an uninitialised submodule (an empty directory), and it keeps the
        rendered facility the same standalone and mounted, because without an
        identity file the facility name falls back to the project name.

        Args:
            profile_dir: Directory holding the profile file.

        Returns:
            A single-tree :class:`FacilityRoots` when the profile declares no
            ``machine:``; otherwise the machine root and the content root.

        Raises:
            FacilityBuildError: ``profile-invalid`` when the machine root and
                the content root overlap, ``machine-missing`` when the machine
                root holds no ``identity.yaml``.
        """
        facility_in_repo = repo_layout.entry("facility").path
        content = profile_dir.joinpath(*facility_in_repo.split("/"))
        if not isinstance(self.machine, str) or not self.machine.strip():
            return FacilityRoots.single(content)
        machine = (profile_dir / self.machine).resolve()
        resolved_content = content.resolve()
        if machine.is_relative_to(resolved_content) or resolved_content.is_relative_to(machine):
            raise FacilityBuildError(
                "profile-invalid",
                self.machine,
                [self.machine, facility_in_repo],
                f"point `machine:` at a directory outside the deployment's "
                f"`{facility_in_repo}/` tree, and not at a directory holding it",
                record_kind="path",
                detail=(
                    f"the machine root {self.machine!r} and the deployment's "
                    f"{facility_in_repo}/ tree overlap, so one directory would be read "
                    "both as machine facts and as the deployment's own content"
                ),
            )
        identity = machine / "identity.yaml"
        if not identity.is_file():
            named = self.machine.rstrip("/")
            # A machine repository is another deployment root on its own
            # release: its facility sits at the facility row's path, or at
            # that row's former location on a release before the move.
            spellings = (facility_in_repo, *repo_layout.former_locations(facility_in_repo))
            found = next(
                (rel for rel in spellings if machine.joinpath(*rel.split("/")).is_dir()), None
            )
            if found is not None:
                hint = (
                    f"; {named}/{found} exists, so `machine:` likely names the repository "
                    f"top instead of its facility directory: state `machine: {named}/{found}`"
                )
            else:
                hint = "; a machine repository holds it at " + " or ".join(
                    f"`<machine>/{rel}`" for rel in spellings
                )
            raise FacilityBuildError(
                "machine-missing",
                f"{named}/identity.yaml",
                [self.machine],
                "point `machine:` at the machine repository's facility directory "
                "(the one holding identity.yaml); for a git submodule, run "
                "`git submodule update --init`" + hint,
                record_kind="path",
                detail=(
                    f"the machine root {self.machine!r} (resolved: {machine}) holds no "
                    "identity.yaml, so there is no machine to build"
                ),
            )
        return FacilityRoots(machine=machine, content=content)

    def _app_access_errors(self, name: str, access: Any) -> list[str]:
        """Why ``apps.<name>.access`` cannot be read, through the roster's one parser.

        Args:
            name: The application's name.
            access: The authored value.

        Returns:
            One message naming the login, the application and the value, or none.
        """
        from osprey.deployment.web_terminals.roster import (
            APP_ENTRY_KIND,
            resolve_access_principals,
        )

        try:
            resolve_access_principals(
                {"kind": APP_ENTRY_KIND, "name": name, "login": self.name, "access": access}
            )
        except ValueError as exc:
            return [str(exc)]
        return []

    def _is_known_panel_id(self, pid: str, app_panels: Collection[str] = ()) -> bool:
        """Return True if ``pid`` names a tab this profile's render shows.

        A panel is shown when the profile selects it (``web_panels``), it is
        universal (always served), or it is in ``app_panels``, the panels of the
        applications this render's card shows (:meth:`_shown_app_panels`), which
        the build adds to the selection. Not "built-in": a built-in the profile
        does not select renders no tab, and a ``default_panel`` naming one would
        fall back to the workspace silently. Shared by the ``default_panel`` and
        ``panel_presets`` member validation so both reject the same ids with the
        same predicate (a single source of truth, not two drifting membership
        checks).
        """
        return pid in UNIVERSAL_PANELS or pid in self.web_panels or pid in app_panels

    def _shown_app_panels(self, profile_dir: Path) -> frozenset[str]:
        """The panel ids of the applications this render's card shows.

        Read from each manifest's ``panel.id``, the id the build's projection adds
        to the selection. A ``door_only`` panel is no tab and is left out. A
        manifest that does not load contributes none; its refusal is
        :meth:`_validate_apps`'.
        """
        return frozenset(
            pid
            for pid, (_app, _label, door_only) in self.shown_app_panels(profile_dir).items()
            if not door_only
        )

    def shown_app_panels(self, profile_dir: Path) -> dict[str, tuple[str, str, bool]]:
        """The panels of the applications this render's card shows.

        Args:
            profile_dir: The profile root the applications are loaded from.

        Returns:
            ``panel id -> (application name, panel label, door only)``, of the
            applications that load. A refused manifest contributes none; its
            refusal is :meth:`_validate_apps`'.
        """
        shown = [name for name in self.apps if self.app_shown(name)]
        if not shown:
            return {}
        from osprey.apps.errors import AppManifestError
        from osprey.apps.loader import load as load_apps

        try:
            manifests = load_apps(profile_dir, shown)
        except AppManifestError as exc:
            manifests = list(exc.loaded)
        return {
            m.panel.id: (m.name, m.panel.label, m.panel.door_only)
            for m in manifests
            if m.panel is not None
        }

    def _validate_environment(self) -> list[str]:
        """Return validation errors for the ``environment:`` block (empty when clean).

        Takes no ``profile_dir``: ``environment.python`` names a host
        interpreter, not a profile-relative asset, so it must be absolute. That
        keeps :meth:`EnvironmentConfig.resolved_python` and
        :meth:`EnvironmentConfig.venv_base` usable by build-time consumers that
        hold only the profile.
        """
        errors: list[str] = []
        cfg = self.environment

        python_usable = False
        if cfg.python is not None:
            if not isinstance(cfg.python, str) or not cfg.python.strip():
                errors.append(
                    f"environment.python must be a non-empty string path (got {cfg.python!r})"
                )
            else:
                resolved = cfg.resolved_python()
                assert resolved is not None  # non-empty string → never None
                if not resolved.is_absolute():
                    errors.append(
                        f"environment.python must be an absolute path to a Python "
                        f"interpreter (got {cfg.python!r})"
                    )
                elif not resolved.exists():
                    errors.append(f"environment.python not found: {resolved}")
                elif not (resolved.is_file() and os.access(resolved, os.X_OK)):
                    errors.append(f"environment.python is not an executable file: {resolved}")
                else:
                    python_usable = True

        for label, entries in (
            ("packages", cfg.packages),
            ("inherit_exclude", cfg.inherit_exclude),
        ):
            if not isinstance(entries, list):
                errors.append(
                    f"environment.{label} must be a list of strings (got {type(entries).__name__})"
                )
                continue
            errors.extend(
                f"environment.{label} entries must be non-empty strings (got {entry!r})"
                for entry in entries
                if not isinstance(entry, str) or not entry.strip()
            )

        # inherit_exclude only means something when there is a venv base to
        # exclude distributions *from*. A bare interpreter carries no installed
        # set to freeze, so the key would be a silent no-op — reject it rather
        # than let a facility believe an exclusion took effect. Stays quiet when
        # the interpreter itself is already reported bad: one root cause, one error.
        if isinstance(cfg.inherit_exclude, list) and cfg.inherit_exclude:
            if cfg.python is None:
                errors.append(
                    "environment.inherit_exclude requires environment.python to point at an "
                    "existing venv's interpreter (there is nothing to exclude from)"
                )
            elif python_usable and cfg.venv_base() is None:
                errors.append(
                    f"environment.inherit_exclude requires a venv base, but "
                    f"environment.python is a bare interpreter (no pyvenv.cfg beside "
                    f"{cfg.resolved_python()})"
                )

        return errors

    def _validate_chat_bridge(
        self, key: str, trigger: str, ingested: str, profile_dir: Path
    ) -> list[str]:
        """Return validation errors for one chat-bridge block (empty when clean).

        Every chat bridge is the same shape — an outbound-only ingester that
        does nothing but POST questions to the dispatcher's webhook — so they
        all answer the same three questions: is a trigger named, is there a
        ``dispatch:`` block to post to, and is that trigger actually declared in
        the triggers file. Shared here so a new channel inherits the checks
        rather than re-deriving them.

        Args:
            key: The profile key being validated, used verbatim in every message
                (e.g. ``"nextcloud_bridge"``).
            trigger: The bridge's configured trigger name.
            ingested: What the bridge forwards, for the missing-dispatch message
                (e.g. ``"every Talk mention"``).
            profile_dir: Directory the profile was loaded from, used to resolve a
                profile-relative triggers file.

        Returns:
            The errors found, for the caller to fold into its aggregate.
        """
        errors: list[str] = []

        if not trigger:
            errors.append(
                f"{key}.trigger is required: name the dispatch trigger the "
                "bridge fires, declared in the dispatch.triggers file"
            )
        # The bridge does nothing but POST questions to the dispatcher's
        # webhook, so a bridge without the dispatch pair would deploy and
        # then fail every message. Reject it at build time instead.
        if self.dispatch is None:
            errors.append(
                f"{key} requires a 'dispatch:' block: the bridge dispatches "
                f"{ingested} to the event dispatcher's webhook. Add a dispatch "
                f"block whose triggers file declares {trigger!r}, or remove the "
                f"{key} block."
            )
        elif trigger and self.dispatch.triggers:
            # Check the trigger against the SOURCE triggers file, resolved by
            # resolve_triggers_path as the dispatch block resolves it. A bridge
            # pointed at an undeclared trigger builds and deploys cleanly and
            # then 404s on every message.
            source = resolve_triggers_path(profile_dir, self.dispatch.triggers)
            triggers_file = source.path if source is not None else None
            # An unresolvable path is already reported by the dispatch block.
            if triggers_file is not None:
                # Deferred import: keeps osprey.dispatch out of this module's
                # import graph for every profile that declares no bridge.
                from osprey.dispatch.trigger_config import load_triggers

                try:
                    _, declared_triggers = load_triggers(str(triggers_file))
                except (OSError, ValueError, yaml.YAMLError) as e:
                    errors.append(
                        f"{key}.trigger cannot be checked: dispatch.triggers "
                        f"file {triggers_file} failed to parse ({e}); fix that file first"
                    )
                else:
                    names = sorted(t.name for t in declared_triggers)
                    if trigger not in names:
                        errors.append(
                            f"{key}.trigger {trigger!r} is not declared in "
                            f"dispatch.triggers file {self.dispatch.triggers!r} "
                            f"(declares: {names}). Add a trigger named {trigger!r} to "
                            f"that file, or set {key}.trigger to one of them."
                        )

        return errors

    def _validate_service_key_shapes(self) -> list[str]:
        """Return the errors for service/config keys that are not strings.

        A bare ``on:``/``no:`` used as a service name or a ``config:`` key is
        read on the YAML 1.1 resolver as a boolean, which would reach the
        dotted-key formatting in the per-service axis scans as a non-string.
        Reported here, once for the whole profile, rather than inside each
        scan, so one malformed key is one message however many axes walk it.

        Returns:
            Human-readable error messages; empty when every key is a string.
        """
        errors: list[str] = [
            f"services keys must be strings (got {name!r}); a bare "
            "yes/no/on/off in YAML parses as a boolean — quote the service name"
            for name in self.services
            if not isinstance(name, str)
        ]
        if isinstance(self.config, dict):
            errors.extend(
                f"config keys must be strings (got {key!r}); a bare "
                "yes/no/on/off in YAML parses as a boolean — quote the key"
                for key in self.config
                if not isinstance(key, str)
            )
        return errors

    def _service_axis_declarations(self, axis: str) -> Iterator[tuple[str, Any, str]]:
        """Yield ``(service, value, key)`` for every declaration of one axis.

        Walks BOTH authoring surfaces — the ``services:`` block and the dotted
        ``config:`` overrides — because either spelling reaches the same key in
        the rendered ``config.yml``, so a rule reading only one of them would be
        trivially bypassable. Non-string keys are skipped; they are reported by
        :meth:`_validate_service_key_shapes`.

        Args:
            axis: The per-service key to collect (e.g. ``"network"``).

        Yields:
            The service name, the declared value, and the dotted path to quote
            back at the author.
        """
        for name, svc in self.services.items():
            if not isinstance(name, str):
                continue
            if isinstance(svc.config, dict) and axis in svc.config:
                yield name, svc.config[axis], f"services.{name}.{axis}"

        if isinstance(self.config, dict):
            for key, value in self.config.items():
                if not isinstance(key, str):
                    continue
                parts = key.split(".")
                if len(parts) == 3 and parts[0] == "services" and parts[2] == axis:
                    yield parts[1], value, key

    def _validate_network_axis(self) -> list[str]:
        """Return validation errors for every ``network:`` declaration.

        Runs on the profile as authored, BEFORE the build injects anything, so
        a ``network:`` on a dispatch-pair half is caught as something a person
        wrote rather than as the value the build is about to write there
        itself.

        Returns:
            Human-readable error messages; empty when every declaration names a
            valid mode and the dispatch pair keeps its single knob.
        """
        errors: list[str] = []
        pair_reported: set[str] = set()

        if self.dispatch is not None:
            errors.extend(network_mode_errors(self.dispatch.network, "dispatch.network"))

        for name, value, key in self._service_axis_declarations("network"):
            if name in DISPATCH_PAIR_SERVICES:
                if name in pair_reported:
                    continue
                pair_reported.add(name)
                errors.append(
                    f"{key} is not a per-service knob: the event dispatcher and its "
                    f"workers share one network, set by dispatch.network: "
                    f"(got {value!r}). Remove {key} and set dispatch.network instead."
                )
            else:
                errors.extend(network_mode_errors(value, key))

        return errors

    def _validate_fleet_mounts(self) -> list[str]:
        """Return validation errors for ``services.server_fleet.mounts``.

        The server fleet service runs the deployment's roster sources, and a
        source reads the facility's own records: a file on a share, a boot tree.
        ``mounts`` binds those host paths into the service's container, read-only,
        under the rules of an application container's ``mounts``
        (:func:`mounts_errors`). Every spelling is read: the ``services:`` block,
        the dotted ``config:`` key, and the block nested under ``config:``.
        """
        key = f"services.{SERVER_FLEET_SERVICE}.mounts"
        errors: list[str] = []
        for name, value, _key in self._service_axis_declarations("mounts"):
            if name == SERVER_FLEET_SERVICE:
                errors.extend(mounts_errors(value, key))
        if isinstance(self.config, dict):
            nested: Any = self.config
            for part in ("services", SERVER_FLEET_SERVICE):
                nested = nested.get(part) if isinstance(nested, dict) else None
            for spelled in (nested, self.config.get(f"services.{SERVER_FLEET_SERVICE}")):
                if isinstance(spelled, dict) and "mounts" in spelled:
                    errors.extend(mounts_errors(spelled["mounts"], key))
        return errors

    def _validate_http_axis(self) -> list[str]:
        """Return validation errors for every ``http:`` declaration.

        Same two authoring surfaces as the network axis, and the same
        as-authored timing. Unlike ``network:`` there is no dispatch-pair rule:
        the pair's halves are framework services the summary already recognises
        by name, so a declaration on one is merely redundant rather than
        something the build would overwrite.

        Returns:
            Human-readable error messages; empty when every declaration is a
            boolean.
        """
        errors: list[str] = []
        for _name, value, key in self._service_axis_declarations("http"):
            errors.extend(http_errors(value, key))
        return errors

    def _validate_bind_axis(self, profile_dir: Path) -> list[str]:
        """Return validation errors for every ``listens:`` / ``bind_env:`` declaration.

        Same two authoring surfaces and the same as-authored timing as the
        network axis. ``listens: true`` is valid with or without a
        ``bind_env``, and a declaration on a service that is not on the host
        network is valid and inert: readers consult it only under
        ``network: host``, so changing a service's network must not force the
        author to delete it.

        A declaration on a service OSPREY declares itself
        (:func:`~osprey.deployment.host_binding.osprey_owns_binding`) is
        refused: the build writes OSPREY's value, and an authored one could
        only disagree with the template it describes. Claiming the service
        (a directory under ``<profile>/services/<name>``) hands the
        declaration to the author.

        Args:
            profile_dir: Directory holding the profile, where a claimed service
                lives.

        Returns:
            Human-readable error messages; empty when every value has the right
            type, no service both opens no socket and names a bind address, and
            no declaration sits on a service OSPREY declares.
        """
        errors: list[str] = []
        silent: set[str] = set()
        bound: set[str] = set()
        for axis in ("listens", "bind_env"):
            for name, _value, key in self._service_axis_declarations(axis):
                if osprey_declares_binding(name, self.services, profile_dir):
                    errors.append(
                        f"`{key}` is declared by OSPREY for its bundled {name} service. "
                        "Remove it. To declare your own, claim the service: "
                        f"`osprey scaffold claim services/{name}`."
                    )
        for name, value, key in self._service_axis_declarations("listens"):
            errors.extend(listens_errors(value, key))
            if value is False:
                silent.add(name)
        for name, value, key in self._service_axis_declarations("bind_env"):
            errors.extend(bind_env_errors(value, key))
            bound.add(name)
        errors.extend(
            f"services.{name} declares both `listens: false` and `bind_env:`; a "
            "service that opens no socket has no bind address. Remove one."
            for name in sorted(silent & bound)
        )
        return errors

    def _validate_env_axis(self) -> list[str]:
        """Return validation errors for every ``env:`` name-list declaration.

        Same two authoring surfaces and the same as-authored timing as the
        network axis, plus ``dispatch.env`` — the pair's own spelling, checked
        here so both surfaces report the same problems in the same words. The
        per-half spelling stays refused: the dispatch injection rewrites both
        service config blocks wholesale, so an ``env:`` authored on a half would
        be dropped before it could reach a container.

        Returns:
            Human-readable error messages; empty when every declaration lists
            valid environment variable names on a service the build leaves alone.
        """
        errors: list[str] = []
        pair_reported: set[str] = set()

        if self.dispatch is not None:
            errors.extend(env_names_errors(self.dispatch.env, "dispatch.env"))

        for name, value, key in self._service_axis_declarations("env"):
            if name in DISPATCH_PAIR_SERVICES:
                if name in pair_reported:
                    continue
                pair_reported.add(name)
                errors.append(
                    f"{key} is not a per-service knob: the dispatch: block rewrites the "
                    f"event dispatcher's and the workers' service config, so {key} would "
                    f"be dropped before it reached a container (got {value!r}). Remove "
                    f"{key} and set dispatch.env instead — it reaches both halves."
                )
            else:
                errors.extend(env_names_errors(value, key))

        return errors

    def _runs_the_channel_finder(self) -> bool:
        """Whether this profile keeps the channel-finder MCP server switched on.

        A login narrows the deployment it is rendered from by switching
        servers off in its ``config:`` overlay, and one of them takes the whole
        channel finder — server, tools and subagent — out of that render. Such a
        layer still inherits ``channel_finder_mode`` from the root profile,
        because the mode belongs to the deployment rather than to the login; it
        simply has no channel finder for the mode to configure.

        Only an explicit ``false`` counts. The key is absent from every profile
        that keeps the server, so absence reads as on.

        Returns:
            Whether the rendered project has a channel finder at all.
        """
        return _config_lookup(self.config, _CHANNEL_FINDER_SERVER_ENABLED_KEY) is not False

    def _renders_graphdb_block(self) -> bool:
        """Whether this profile's build renders a ``services.graphdb`` block.

        Read off the resolved profile alone: the ``config:`` overlay spells the
        block — as dotted keys (``services.graphdb.uri``) or as a nested
        mapping — and the ``services:`` section is the other place a profile
        declares one. A profile that wants no store spells neither, which is
        why the whole-block ``services.graphdb:`` spelling is refused rather
        than read as a removal. Whether
        what those produce counts as a store is
        :func:`~osprey.deployment.graphdb_service.resolve_graphdb_service_config`'s
        own decision, borrowed rather than re-implemented so this validator and
        the render-time ``graphdb_configured`` gate that ships the graph MCP
        server cannot disagree about whether one exists.

        Returns:
            Whether the rendered ``config.yml`` will carry a graph store to dial.
        """
        block = _config_service_block(self.config, GRAPHDB_SERVICE_NAME)
        if block is _MISSING:
            # An attached project renders `services: {}` of its own — but it is
            # built beside the deployment it narrows, whose render carries the
            # block, and the build projects the store's address into it
            # (osprey.deployment.reach). Its profile IS that deployment's
            # profile plus a delta, so the same question answers for both. An
            # attached profile built with no host in its repo is caught by the
            # build's post-render refusal, which reads the rendered config and
            # finds nothing projected.
            return GRAPHDB_SERVICE_NAME in self.services

        try:
            resolved = resolve_graphdb_service_config({"services": {GRAPHDB_SERVICE_NAME: block}})
        except ValueError:
            # A malformed key (a port out of range, a heap size the JVM would
            # not parse) still names a store this profile means to dial. The
            # resolver raises about it where it can be acted on — the deploy
            # preflight — and answering "no block" here would report the wrong
            # fault.
            return True
        return resolved is not None

    def _renders_qmd_block(self) -> bool:
        """Whether this profile's build renders a ``services.qmd`` block.

        The same surfaces as :meth:`_renders_graphdb_block`, read the same way.
        The profile's ``config:`` overlay is how a deployment declares its own
        sidecar, how an attached render names the sidecar of the deployment it
        shares a host with (``services.qmd.port``), and how a block is dropped.
        Whether what those produce counts as a sidecar is
        :func:`~osprey.deployment.qmd_service.resolve_qmd_service_config`'s
        own decision, borrowed rather than re-implemented so this validator and
        the hybrid search module that resolves its endpoint through the same
        function cannot disagree about whether one exists.

        Returns:
            Whether the rendered ``config.yml`` will carry a sidecar to dial.
        """
        block = _config_service_block(self.config, QMD_SERVICE_NAME)
        if block is _MISSING:
            # Same reasoning as the graph store above: an attached project is
            # told the sidecar's port by the build, from the hosting
            # deployment's render, and the profile that decides whether that
            # render carries a sidecar is the one this profile extends.
            return QMD_SERVICE_NAME in self.services

        try:
            resolved = resolve_qmd_service_config({"services": {QMD_SERVICE_NAME: block}})
        except ValueError:
            # A malformed key (a port that is not a positive integer, a relative
            # models_dir) still names a sidecar this profile means to dial. The
            # resolver raises about it where it can be acted on — the deploy
            # preflight — and answering "no block" here would report the wrong
            # fault.
            return True
        return resolved is not None

    def _enables_hybrid_search(self) -> bool:
        """Whether this profile's build switches hybrid logbook search on.

        The switch lives in the rendered ``config.yml`` and the ``config:``
        overlay is the only surface that writes it, so a profile that says
        nothing offers no hybrid mode — the module is on exactly when the
        profile spells ``ariel.search_modules.hybrid.enabled: true``, in either
        the dotted or the nested spelling. A bare
        ``ariel.search_modules.hybrid:`` that removes the whole module counts as
        off whatever sits beneath it, since there is then no module to answer.

        Returns:
            Whether the rendered project offers the ``hybrid`` search mode.
        """
        if _config_lookup(self.config, _HYBRID_SEARCH_BLOCK_KEY) is None:
            return False
        return _config_lookup(self.config, _HYBRID_SEARCH_ENABLED_KEY) is True

    def _claimed_ports(self) -> dict[str, int]:
        """Every port this profile already spends, keyed by the line that moves it.

        One sweep over the port-bearing blocks, so a check that has to clear a
        new port against all of them does not have to learn where each of them
        lives. Keyed by DOTTED KEY rather than by service, because a collision
        report is only actionable if it names the entry an author would edit —
        the same reason :data:`~osprey.deployment.host_ports._SERVICE_REMEDY_KEYS`
        answers a compose conflict with a config key.

        ``virtual_accelerator.port`` is deliberately absent: the stand-in's rule
        against it is its own, with a message naming both halves, and reporting
        the same collision twice would not help anyone.
        ``virtual_accelerator.pva_port`` is absent for the same reason; its own
        rule clears it against this ledger and against both instance ports, so
        a pvAccess/stand-in collision is reported once.

        A port a profile never spells is spent all the same. The framework's own
        services take the layout's slots at whatever base the deployment
        resolved, and the templates derive those numbers rather than pinning
        them, so the ledger would be blind to every one of them if it only read
        what the profile writes. :meth:`_layout_seed` fills them in — only for
        the slots this profile actually deploys, and only at the indices its
        roster actually allocates.

        Returns:
            Dotted key → port. A derived port appears under the key it is
            derived from; a derivation that raises is skipped, since the block
            that owns it reports that failure itself.
        """
        claimed: dict[str, int] = {}
        try:
            base: int | None = self._resolved_port_base()
        except ValueError:
            # An unusable `deployment.port_base`. That is the base's own fault
            # to report, and every port derived from it would be a second
            # complaint about the one typo — so the derived and seeded halves
            # are skipped and the ledger records only what the profile spells.
            base = None

        if self.bluesky is not None:
            b = self.bluesky
            claimed["bluesky.port"] = b.port
            if b.tiled_enabled:
                claimed["bluesky.tiled_port"] = b.tiled_port
            if b.second_lane and base is not None:
                # The derivation is re-checked against the layout at the base
                # THIS deployment resolved, so it is handed that base rather
                # than falling through to the layout's own default.
                try:
                    derived = b.second_lane_port(base)
                except ValueError:
                    # Out of range, or already on a sibling's port. Both are
                    # raised at the lane's own site and reported from there.
                    pass
                else:
                    claimed[f"bluesky.port + {SECOND_LANE_PORT_STRIDE} (lane 2's bridge)"] = derived

        if self.bluesky_web is not None:
            claimed["bluesky_web.port"] = self.bluesky_web.port

        if self.optimizer is not None:
            claimed["optimizer.port"] = self.optimizer.port

        if self.optimizer_web is not None:
            claimed["optimizer_web.port"] = self.optimizer_web.port

        if self.change_proposals is not None:
            claimed["change_proposals.port"] = self.change_proposals.port

        if self.dispatch is not None:
            d = self.dispatch
            claimed["dispatch.dispatcher_port"] = d.dispatcher_port
            # The workers spend host ports ONLY on the host network: a
            # bridge-mode worker owns its own namespace and binds nothing a
            # second deployment could collide with. Same predicate and same
            # arithmetic — base plus index TIMES STRIDE — as the authoritative
            # derivation in :mod:`osprey.deployment.host_ports`, so the ledger
            # and the host-port preflight describe one set of ports.
            #
            # Walked only when that range is itself valid: an invalid one is
            # already reported by the dispatch stanza, and walking it anyway
            # would bury that one fault under thousands of entries.
            if d.network == _HOST_NETWORK_MODE and d.transport == "bus":
                # On the bus the workers bind nothing and the dispatcher binds
                # the bus port beside its own.
                claimed["dispatch.bus_port"] = d.bus_port
            elif (
                d.network == _HOST_NETWORK_MODE
                and d.worker_count >= 1
                and d.worker_port_stride >= 1
                and 1 <= d.worker_port_base <= 65535
                and d.worker_port_base + (d.worker_count - 1) * d.worker_port_stride <= 65535
            ):
                for index in range(d.worker_count):
                    offset = index * d.worker_port_stride
                    key = "dispatch.worker_port_base"
                    if offset:
                        key = f"dispatch.worker_port_base + {offset}"
                    claimed[key] = d.worker_port_base + offset

        if self.va_archiver is not None:
            claimed["va_archiver.port_host"] = self.va_archiver.port_host

        # The record service is always deployed by a deploying profile, and
        # publishes its port on loopback.
        if self.deploy_services:
            claimed["agent_record.port"] = self.agent_record.port

        if isinstance(self.artifact_server, dict):
            port = self.artifact_server.get("port")
            if isinstance(port, int) and not isinstance(port, bool):
                claimed["artifact_server.port"] = port

        for name, server in self.mcp_servers.items():
            port = getattr(server, "port", None)
            if isinstance(port, int) and not isinstance(port, bool):
                claimed[f"mcp_servers.{name}.port"] = port

        # The `config:` block is the other surface a service's port is authored
        # on — an attached render names the hosting deployment's ports there,
        # and a facility service declares its own. Read through the path tree
        # so a dotted key and a nested mapping are seen alike, since either
        # spelling reaches the same leaf at render time.
        services = _expand_dotted(self.config).get("services")
        if isinstance(services, dict):
            for name, block in services.items():
                if not isinstance(block, dict):
                    continue
                # `http_port_host` is graphdb's second published port. It is a
                # host port like the other two, so a collision on it is as real
                # as one on `port_host` and belongs in the same ledger.
                for field_name in ("port", "port_host", "http_port_host"):
                    port = block.get(field_name)
                    if isinstance(port, int) and not isinstance(port, bool):
                        claimed[f"services.{name}.{field_name}"] = port

        # Last, so that everything a profile actually spells wins: the seed
        # fills the slots nothing above has named, and never overwrites one.
        if base is not None:
            for key, port in self._layout_seed(claimed, base).items():
                claimed.setdefault(key, port)

        return claimed

    def projected_port_collisions(
        self, services: Mapping[str, Mapping[str, Any]]
    ) -> list[tuple[str, str]]:
        """Every projected port the profile, or another projected service, already spends.

        The ledger is :meth:`_claimed_ports` plus the stand-in's own ports, which
        the ledger leaves to their own rule among the profile's blocks.

        Args:
            services: The projected ``services.<key>`` entries, each holding its
                ``config.port`` and ``config.app``.

        Returns:
            ``(service key, message)`` per collision, naming both holders.
        """
        holders = {port: key for key, port in self._claimed_ports().items()}
        va = self.virtual_accelerator
        if va is not None:
            holders.setdefault(va.port, "virtual_accelerator.port")
            if va.pva_port is not None:
                holders.setdefault(va.pva_port, "virtual_accelerator.pva_port")
        found: list[tuple[str, str]] = []
        for key, entry in services.items():
            config = entry["config"]
            port = config["port"]
            where = f"apps.{config['app']}.services.{key}"
            holder = holders.setdefault(port, where)
            if holder != where:
                found.append((key, f"{where} publishes port {port}, which {holder} already spends"))
        return found

    def _resolved_port_base(self) -> int:
        """Return the port base this profile's ``config:`` block resolves to.

        The layout's one rule is that a port comes from the base the deployment
        actually resolved and never from the layout's own default, so the
        ledger has to read ``deployment.port_base`` before it can place a slot.
        A ``config:`` block is a flat bag of dotted keys that may spell that
        path at any depth, which is what ``effective_config_subtree`` folds into
        one subtree; re-wrapping the result keeps
        :func:`~osprey.port_layout.resolve_port_base` on its single input shape,
        so its range refusal fires on this path too.

        Returns:
            The base this profile configures, or the layout default when it
            configures none.

        Raises:
            ValueError: If the profile names a base whose thousand-port block
                could not exist (below 1024, or running past port 65535).
        """
        # Imported inside the method on purpose: build_profile_emit reaches
        # this module through build_profile_load at import time, so a
        # module-level import would close the cycle.
        from .build_profile_emit import effective_config_subtree

        return resolve_port_base(
            {"deployment": effective_config_subtree(self.config, ("deployment",))}
        )

    def _renders_service_block(self, service: str) -> bool:
        """Whether the built project carries a ``services.<service>`` block.

        Asked of the two surfaces that write one, in the order they are
        applied: the profile's ``config:`` overlay, which lands last and so
        answers outright — including the bare ``services.<name>:`` that removes
        the block — and the ``services:`` section, which is where a profile
        declares a service of its own. A profile that spells the service on
        neither renders no block: nothing else in the build adds one.

        Args:
            service: The service's key in the rendered ``services:`` section
                (``graphdb``, ``postgresql``, …), not its compose name.

        Returns:
            Whether the rendered ``config.yml`` will carry that block.
        """
        declared = _config_service_block(self.config, service)
        if declared is not _MISSING:
            return declared is not None
        return service in self.services

    def _deploys_slot(self, entry: PortSlot) -> bool:
        """Whether this profile publishes the host port of one layout slot.

        Args:
            entry: The slot to ask about. Only slots whose override key names a
                ``services.<name>.<field>`` path reach here; the gateway and the
                per-user families are decided by
                :meth:`_web_terminal_seed` instead.

        Returns:
            Whether the build stands the slot's service up. Always ``False``
            for an attached project, which scaffolds no services stack of its
            own and reaches a shared one over ports it does not publish.
        """
        if not self.deploy_services:
            return False
        service = (entry.config_key or "").split(".")[1]
        if service == GRAPHDB_SERVICE_NAME:
            return self._renders_graphdb_block()
        if service == QMD_SERVICE_NAME:
            return self._renders_qmd_block()
        if service == LIVE_SWITCHES_SERVICE:
            return self._renders_live_switches_block()
        return self._renders_service_block(service)

    def _renders_live_switches_block(self) -> bool:
        """Whether the build may inject the live-switches service.

        No profile key names it: the build injects it for a roster deployment
        with an admin access level. The access levels live in their own files,
        which this model does not read, so every roster deployment claims the
        slot: a port that could be published is never left uncounted.
        """
        from osprey.deployment.web_terminals.roster import has_web_terminal_roster

        from .build_profile_emit import effective_web_terminals

        web_terminals = effective_web_terminals(self.config)
        try:
            return has_web_terminal_roster({"modules": {"web_terminals": web_terminals}})
        except ValueError:
            # A roster that does not read is validate's finding to raise; it
            # renders no terminal, so no service and no port.
            return False

    def _layout_seed(self, claimed: dict[str, int], base: int) -> dict[str, int]:
        """Return the layout ports this profile spends but never spells.

        Every framework port is its slot's offset from the base this deployment
        resolved, and the templates derive it there rather than pinning a
        number, so a profile that is happy with the defaults writes none of
        them down. This is the other half of the ledger: the slots that are
        spent by virtue of being deployed.

        Only what is really published is seeded. A slot whose service the build
        does not stand up is left out, the per-user families are seeded at the
        indices the roster allocates and nowhere else, and a slot something in
        ``claimed`` already names — under its own key or one of
        :data:`_SLOT_CLAIM_ALIASES` — is skipped, because that entry is where
        the service actually is.

        Args:
            claimed: The ledger built so far, read to decide what is already
                named. Not mutated.
            base: The base this deployment resolved. Passed in rather than
                looked up again so that every derived port in one ledger comes
                from one resolution of one key.

        Returns:
            Dotted key → port for the slots that were missing.
        """
        seed: dict[str, int] = {}
        for entry in LAYOUT:
            key = entry.config_key
            if entry.name in _UNSEEDED_SLOTS or entry.per_index:
                continue
            if key is None or not key.startswith("services."):
                continue
            if key in claimed or any(a in claimed for a in _SLOT_CLAIM_ALIASES.get(entry.name, ())):
                continue
            if self._deploys_slot(entry):
                seed[key] = default_port(entry.name, base=base)

        seed.update(self._web_terminal_seed(base))
        return seed

    def _web_terminal_seed(self, base: int) -> dict[str, int]:
        """Return the web stack's host ports at ``base``, keyed by their override.

        The gateway — nginx, and the auth sidecar when the stanza's method puts
        one in front of it — plus one port per per-user family per ROSTER USER,
        never the whole ``+100``–``+799`` span, which describes a hundred users
        a deployment does not have. An override in ``modules.web_terminals`` is
        an absolute port and wins, the same way it wins at render time, so the
        seed describes where a family really lands rather than where the layout
        would have put it.

        Args:
            base: The base this deployment resolved.

        Returns:
            Dotted key → port, empty when the profile stands up no web stack.
            A key carries its index (``…_base_port + 3``) for every user but
            the first, mirroring how the dispatch workers are keyed.
        """
        # Imported here rather than at module scope: build_profile_emit would
        # close an import cycle, and the render stack pulls in the registry and
        # the tier layer, which a profile parse that never asks about ports
        # should not pay for.
        from osprey.deployment.web_terminals.ports import (
            allocate_ports,
            base_ports_from_config,
            resolve_nginx_port,
        )
        from osprey.deployment.web_terminals.render import _auth_tls_context
        from osprey.deployment.web_terminals.roster import normalize_users

        from .build_profile_emit import effective_web_terminals

        web_terminals = effective_web_terminals(self.config)
        if not web_terminals or web_terminals.get("enabled") is False:
            return {}

        seed: dict[str, int] = {}
        wrapped = {"deployment": {"port_base": base}, "modules": {"web_terminals": web_terminals}}
        # A non-port `nginx_port` is the stanza's own fault to report; the
        # lint names it, and guessing a number for it here would put a
        # wrong port in a collision report.
        with contextlib.suppress(ValueError):
            seed["modules.web_terminals.nginx_port"] = resolve_nginx_port(wrapped)

        # The auth sidecar is a container only under the two methods that put a
        # wall in front of the terminals; `token` and `none` bind nothing on the
        # gateway's second port. Asked of the render's own single parse point
        # rather than re-derived, so the ledger and the compose overlay cannot
        # disagree about whether the port is spent or where it is.
        try:
            auth_context = _auth_tls_context(web_terminals, base=base)
        except ValueError:
            # An unsupported `auth.method`. The render refuses it by name and
            # the lint reports it; there is no port to record for a stanza that
            # cannot be built.
            auth_context = {}
        if auth_context.get("sidecar_active"):
            seed["modules.web_terminals.auth.port"] = auth_context["auth_port"]

        try:
            base_ports = base_ports_from_config(web_terminals, base=base)
        except ValueError:
            return seed
        users_raw = web_terminals.get("users")
        # Lenient: this is a port ledger, not an admission check. An `access`
        # value the vocabulary refuses would otherwise raise out of `validate`,
        # where the lint reports it by name as `web_terminals.invalid_user_access`
        # — the same division of labour the two refusals below already follow. A
        # dropped entry seeds no ports, which is what an entry that cannot be
        # built deserves.
        for user in normalize_users(users_raw if isinstance(users_raw, list) else [], strict=False):
            index = user["index"]
            try:
                allocation = allocate_ports(base_ports, index)
            except ValueError:
                # An index past the end of a family band. `allocate_ports`
                # refuses it by name and the lint reports it; a seed built on
                # it would be a port no container ever binds.
                continue
            for family, port in allocation.items():
                key = f"modules.web_terminals.{family}_base_port"
                if index:
                    key = f"{key} + {index}"
                seed.setdefault(key, port)
        return seed

    def _worker_band_errors(self) -> list[str]:
        """Return the refusal for a worker fan-out that runs out of its band.

        The layout gives the dispatch workers a window — ``worker`` slot plus
        one, up to plus :data:`~osprey.port_layout.WORKER_MAX` — and everything
        above it belongs to a service the same deployment publishes. On the
        host network the workers bind those ports for real, so a
        ``worker_count`` (or a ``worker_port_stride``) that walks past the end
        of the window is a collision the build can see coming, and refusing it
        here is the difference between a named fault and a container dying on
        "address already in use" minutes into a deploy.

        Bridge mode is exempt: those workers publish nothing on the host, so
        the count is bounded by the machine and not by the layout. So is a
        profile that has moved worker 1 clean out of the band with an absolute
        ``worker_port_base`` — that is the layout's documented escape from a
        band, and what bounds the workers afterwards is the host-port preflight
        rather than a window they are no longer in.

        Returns:
            One message naming the derived top port, the slot the layout puts
            there, and the end of the window — or nothing, when the fan-out
            fits (or when this profile's rules are decided elsewhere).
        """
        d = self.dispatch
        if d is None or d.network != _HOST_NETWORK_MODE or d.transport == "bus":
            # A worker on the bus listens on no port, so it has no window to
            # overrun.
            return []
        if d.worker_count < 1 or d.worker_port_stride < 1:
            return []  # already refused by name, above.
        try:
            base = self._resolved_port_base()
            band_first = default_port("worker", 1, base=base)
            band_last = default_port("worker", WORKER_MAX, base=base)
        except ValueError:
            return []
        if not band_first <= d.worker_port_base <= band_last:
            return []

        top = d.worker_port_base + (d.worker_count - 1) * d.worker_port_stride
        if top <= band_last:
            return []
        # Non-empty by construction: `top` is past `band_last`, which is
        # already above the lowest slot's offset, so at least one slot's offset
        # is below the derived one.
        hit = max((s for s in LAYOUT if s.offset <= top - base), key=lambda s: s.offset)
        # At least one, since the gate above put worker 1 inside the band.
        fits = (band_last - d.worker_port_base) // d.worker_port_stride + 1
        return [
            f"dispatch.worker_count {d.worker_count} would publish worker {d.worker_count} on "
            f"port {top}, past the end of the layout's worker band at {band_last} "
            f"(dispatch.worker_port_base {d.worker_port_base} + ({d.worker_count} - 1) * "
            f"dispatch.worker_port_stride {d.worker_port_stride}). {top} falls in "
            f"the '{hit.name}' slot ({base + hit.offset}), which this deployment publishes for "
            f"itself. Run at most {fits} worker(s) at this stride, or set "
            f"dispatch.worker_port_base to an absolute port outside the block to run the "
            f"workers off the layout."
        ]

    def _rendered_write_tools(self) -> list[str]:
        """The tools a render of this profile classifies as acting on the machine.

        Resolved through the registry, so a server counts here exactly as it counts
        in a render, whichever key spelled it. Gathers the framework's write-gated
        tools, each ``extends`` clone's, the facility write set, every custom
        server's ``permissions.ask`` tools, the built-ins a read-only run denies,
        and the ``control_system.write_tools`` extras. A declared server the
        registry would not render is taken whole, as the read-only run's floor
        takes it, because a stale ``.mcp.json`` can still launch it.

        Raises:
            ValueError, TypeError, AttributeError: A server spec no render could
                resolve either.
        """
        from osprey.agent_runner.tool_names import READ_ONLY_DENIED_BUILTINS
        from osprey.registry.mcp import (
            facility_write_tools,
            framework_write_tools,
            resolve_servers,
            writes_check_matchers,
        )

        config = _expand_dotted(self.config)
        claude_code = config.get("claude_code")
        spelled = claude_code.get("servers") if isinstance(claude_code, dict) else None
        specs = {
            name: _classifiable_server_spec(spec)
            for name, spec in (spelled if isinstance(spelled, dict) else {}).items()
            if isinstance(spec, dict)
        }
        for name, server in self.mcp_servers.items():
            # The launch command plays no part in the classification; stating one
            # keeps the registry from skipping a server that spells only a url.
            specs[name] = _classifiable_server_spec(
                {
                    "command": name,
                    "permissions": server.permissions,
                    "hooks": server.hooks,
                    "writes": None if server.writes is None else list(server.writes),
                }
            )

        servers = resolve_servers({"servers": specs}, {})
        rendered = {server["name"] for server in servers if server["enabled"]}
        tools = [*READ_ONLY_DENIED_BUILTINS, *framework_write_tools()]
        tools.extend(facility_write_tools(servers))
        for resolved in servers:
            if not resolved["enabled"]:
                continue
            name = resolved["name"]
            if resolved["extends_of"]:
                tools.extend(writes_check_matchers(resolved["extends_of"], name))
            if resolved["is_custom"]:
                prefix = f"mcp__{name}__"
                tools.extend(
                    prefix + str(t).removeprefix(prefix) for t in resolved["permissions_ask"]
                )
        tools.extend(
            f"mcp__{name}"
            for name, spec in specs.items()
            if spec.get("enabled") is not False and name not in rendered
        )
        control_system = config.get("control_system")
        extras = control_system.get("write_tools") if isinstance(control_system, dict) else None
        if isinstance(extras, list):
            tools.extend(tool for tool in extras if isinstance(tool, str))
        return tools

    def _watchdog_errors(self, profile_dir: Path) -> list[str]:
        """Every problem in the ``watchdogs:`` block, against this profile's own parts."""
        write_tools: list[str] = []
        errors: list[str] = []
        if self.watchdogs:
            try:
                write_tools = self._rendered_write_tools()
            except (ValueError, TypeError, AttributeError) as exc:
                errors.append(
                    "watchdogs cannot be checked against the write tools, because a server "
                    f"under `mcp_servers` or `claude_code.servers` does not resolve: {exc}"
                )
        errors.extend(
            watchdog_errors(
                self.watchdogs,
                watchdogs_dir=repo_layout.watchdogs_source_dir(profile_dir),
                write_tools=write_tools,
                hook_selection=library_selection(
                    "hooks", self.hooks if isinstance(self.hooks, list) else []
                ),
            )
        )
        return errors

    def _channel_directory_errors(self) -> list[str]:
        """The ``channel_directory`` section's refusal, read from this profile's overlay.

        The overlay is not a rendered config: the section is rebuilt from the
        dotted or nested ``config:`` keys, and the simulator port is filled from
        the ``virtual_accelerator:`` block, where ``simulator.has_simulator`` reads it.
        What a valid section cannot serve is printed once per process.
        """
        from osprey.services.channel_directory.resolve import SectionError, resolve_section

        config = _expand_dotted(self.config)
        if config.get("channel_directory") is None:
            return []
        if self.virtual_accelerator is not None:
            services = config.get("services")
            services = services if isinstance(services, dict) else {}
            simulator = services.get("virtual_accelerator")
            simulator = simulator if isinstance(simulator, dict) else {}
            config["services"] = {
                **services,
                "virtual_accelerator": {**simulator, "port": self.virtual_accelerator.port},
            }
        try:
            resolved = resolve_section(config)
        except SectionError as exc:
            return [str(exc)]
        if resolved is not None:
            from . import output

            for warning in resolved.warnings:
                if warning not in _WARNED_CHANNEL_DIRECTORY:
                    _WARNED_CHANNEL_DIRECTORY.add(warning)
                    output.warn_fact(_LOGGER, warning)
        return []

    def _artifact_server_errors(self, profile_dir: Path) -> list[str]:
        """The ``artifact_server`` block's errors: unknown keys, then extension types.

        Extension types are checked with the installed ``osprey.artifact_types``
        entry points by the registry's own validate mode, against the profile's
        ``project/`` mirror (which lands on the project root, where config
        viewers resolve at runtime). The registry also refuses the retired
        ``categories`` key, so it is not reported as unsupported here too.
        """
        from osprey.stores.type_registry import load_extension_types

        from .profile_conventions import PROJECT_MIRROR_DIR, convention_source

        block = self.artifact_server
        if not isinstance(block, dict):
            return [f"artifact_server must be a mapping (got {type(block).__name__})"]
        allowed = {"host", "port", "auto_launch", "extension_types"}
        errors = [
            f"artifact_server.{unknown} is not a supported key (must be one of {sorted(allowed)})"
            for unknown in sorted(set(block) - allowed - {"categories"})
        ]
        if "categories" in block and not block["categories"]:
            # The registry only refuses a non-empty block; an empty one is still the retired key.
            errors.append(
                "artifact_server.categories is retired; "
                "declare artifact_server.extension_types instead"
            )
        if "extension_types" in block or block.get("categories"):
            try:
                load_extension_types(
                    validate=True,
                    config={"artifact_server": block},
                    project_root=profile_dir / convention_source(PROJECT_MIRROR_DIR),
                )
            except ValueError as exc:
                _header, _, body = str(exc).partition("\n  - ")
                errors.extend(body.split("\n  - ") if body else [str(exc)])
        return errors

    def validate(self, profile_dir: Path) -> None:
        """Validate profile consistency. Raises BuildProfileError with all issues."""
        errors: list[str] = []

        if not self.name:
            errors.append("Profile 'name' is required")

        errors.extend(project_name_errors(self.project_name))

        # A `skills/<name>`-style entry selects the profile's own artifact, so
        # it has to name one that is there.
        from .profile_conventions import convention_selection_errors, profile_artifact_lists

        errors.extend(convention_selection_errors(profile_dir, profile_artifact_lists(self)))

        if not isinstance(self.deploy_services, bool):
            errors.append(
                f"deploy_services must be a boolean (got {type(self.deploy_services).__name__})"
            )

        # Every reader of `config:` treats it as a mapping of dotted keys — the
        # renderer, the web-stack lint, the deploy block's duplicate-key probe.
        # Rejected by name here rather than left to whichever of them a given
        # command reaches first: a list arrives as an unhandled TypeError deep in
        # one of those, and a block this malformed has no partial meaning worth
        # salvaging.
        if not isinstance(self.config, dict):
            errors.append(
                f"config must be a mapping of dotted keys to values "
                f"(got {type(self.config).__name__})"
            )

        # A whole-block `services.graphdb:` spelling is refused by name, empty
        # mapping and bare null alike. Neither removes the store any more:
        # nothing injects one, so there is nothing to subtract. `{}` reads as
        # "a store at the defaults" everywhere the block is resolved but drops
        # the `path` its compose fragment is located by, and a null block is
        # what every resolver downstream then trips over. A deployment that
        # wants no graph store deletes the keys — the whole spelling, so it is
        # what the message says.
        if isinstance(self.config, dict) and _GRAPHDB_CONFIG_PREFIX in self.config:
            spelled = self.config[_GRAPHDB_CONFIG_PREFIX]
            if spelled is None or spelled == {}:
                written = "{}" if spelled == {} else "(no value)"
                errors.append(
                    f"config: `{_GRAPHDB_CONFIG_PREFIX}: {written}` replaces the block "
                    f"with something no resolver can read. It is not the way to remove "
                    f"the graph store: delete the `{_GRAPHDB_CONFIG_PREFIX}.*` keys and "
                    f"the `{GRAPHDB_SERVICE_NAME}` entry from `deployed_services` "
                    f"instead. To dial a store this deployment does not run, set "
                    f"`{_GRAPHDB_CONFIG_PREFIX}.uri:` and leave "
                    f"`{GRAPHDB_SERVICE_NAME}` out of `deployed_services`."
                )

        # A `config:` spelling of a key the framework template renders — the
        # project layout, the port layout, or a profile field. Two homes for
        # one fact, and the render wins silently, so the second spelling is
        # refused here naming the field that supplies it.
        errors.extend(derived_key_errors(self.config))
        # The render catalog's render coordinates, which the build derives
        # from `project_name` for every entry it renders from a delta.
        errors.extend(render_key_errors(self.config))
        # And the one derived branch whose source is a sibling FILE rather than
        # a field or the build's own layout.
        errors.extend(provider_catalog_key_errors(self.config))
        # The one conditionally derived key, judged here where the condition
        # (whether this deployment serves web terminals) is known.
        errors.extend(health_url_key_errors(self.config))
        from osprey.apps.errors import AppsRefusedError

        app_errors, refused = self._validate_apps(profile_dir)
        errors.extend(app_errors)

        if (
            self.channel_finder_mode is not None
            and self.channel_finder_mode not in VALID_CHANNEL_FINDER_MODES
        ):
            errors.append(
                f"channel_finder_mode must be one of {VALID_CHANNEL_FINDER_MODES} "
                f"(got {self.channel_finder_mode!r})"
            )

        # `graph` is the one paradigm whose store is a service rather than a
        # database file, so it is the one paradigm with a prerequisite outside
        # the profile's own artifacts. Without a `services.graphdb` block the
        # build would render a channel finder with nothing behind it, and the
        # same `graphdb_configured` gate the registry applies would leave the
        # graph MCP server out without a word — an agent holding the mode and
        # none of its tools. Named here instead, on every configuration path.
        #
        # Skipped for a profile that switches the channel-finder server off — a
        # rendered as a logbook terminal, say. It inherits the mode from
        # the deployment it narrows, because the mode is the deployment's, but
        # it ships no channel finder for the mode to leave toolless. Requiring a
        # store there would make every graph deployment configure one for a
        # login that cannot query it.
        if (
            self.channel_finder_mode == _GRAPH_MODE
            and self._runs_the_channel_finder()
            and not self._renders_graphdb_block()
        ):
            attached = "" if self.deploy_services else ", deploy_services: false"
            errors.append(
                f"channel_finder_mode: {_GRAPH_MODE} needs a "
                f"services.{GRAPHDB_SERVICE_NAME} block and this build renders none "
                f"(no services.{GRAPHDB_SERVICE_NAME} keys under `config:`{attached}). "
                f"Spell the store this profile deploys under `config: "
                f"services.{GRAPHDB_SERVICE_NAME}.*`, or name one the facility already "
                f"runs with `config: services.{GRAPHDB_SERVICE_NAME}.uri: "
                f"bolt://host:7687` plus GRAPHDB_PASSWORD in the project .env."
            )

        # Hybrid logbook search is the one ARIEL search mode answered by a
        # service rather than by Postgres, so it is the one with a prerequisite
        # outside the ARIEL database: the `services.qmd` sidecar, which the
        # module locates through that block and nothing else. Without the block
        # the build would render the mode switched on with nothing behind it,
        # and unlike semantic search it does not degrade — every query then
        # fails, by design, with "no qmd sidecar is configured". Named here
        # instead, on every configuration path, because where it would surface
        # otherwise is the worst place for it: inside a per-user web-terminal
        # container, on the first logbook question, for a render whose render
        # emptied `services:` on purpose.
        #
        # Skipped for a profile that switches the module off, whichever way it
        # spells that. A deployment that drops the sidecar is expected to drop
        # the module with it (the template's own comment says so); this is the
        # rule that catches a deployment that dropped one and not the other.
        if self._enables_hybrid_search() and not self._renders_qmd_block():
            attached = "" if self.deploy_services else ", deploy_services: false"
            errors.append(
                f"{_HYBRID_SEARCH_BLOCK_KEY} is enabled and needs a "
                f"{_QMD_CONFIG_PREFIX} block, and this build renders none "
                f"(no {_QMD_CONFIG_PREFIX} keys under `config:`{attached}). Spell the "
                f"sidecar this profile deploys, or name the one of the deployment it "
                f"shares a host with, using `config: "
                f"{_QMD_CONFIG_PREFIX}.port: {QMD_DEFAULT_PORT}`, or switch the "
                f"module off with `config: {_HYBRID_SEARCH_ENABLED_KEY}: false`."
            )

        # Containment is the loader's rule over every input
        # (`refuse_inputs_outside_repository`); here only existence and shape
        # are checked.
        #
        # ``machine:`` is only shape-checked here; whether the location holds a
        # machine is resolved_facility_roots' job, which raises the facility
        # stop the build and ``osprey validate`` both report.
        if self.machine is not None and (
            not isinstance(self.machine, str) or not self.machine.strip()
        ):
            errors.append(f"machine must be a non-empty directory path (got {self.machine!r})")

        # Validate the profile's convention directories (shape of each source,
        # plus the reserved paths the project/ mirror may not write). Reported
        # as one entry so its own multi-problem message stays intact.
        try:
            validate_convention_sources(profile_dir)
        except BuildProfileError as e:
            errors.append(str(e))

        # A `config:` pair the build cannot apply — a scalar beside a dotted key
        # under it — is refused here, once, for the whole block. The readers of
        # one subtree fold only the keys on their own path, so none of them
        # reports a conflict elsewhere. Imported here: build_profile_emit
        # reaches this module at import time.
        from .build_profile_emit import _collapse_config_prefixes

        try:
            _collapse_config_prefixes(dict(self.config))
        except BuildProfileError as e:
            errors.append(str(e))

        # Validate MCP server definitions
        for name, server in self.mcp_servers.items():
            if not server.command and not server.url:
                errors.append(f"MCP server '{name}' missing 'command' or 'url'")

        # Validate service definitions
        for name, svc in self.services.items():
            if not svc.template:
                errors.append(f"Service '{name}' missing 'template'")
            else:
                refusal = resolve_service_template(profile_dir, svc.template).refusal(name)
                if refusal is not None:
                    errors.append(refusal)

        # Validate the per-service axes across both authoring surfaces, after
        # reporting any key the YAML resolver handed back as a non-string.
        errors.extend(self._validate_service_key_shapes())
        errors.extend(self._validate_network_axis())
        errors.extend(self._validate_env_axis())
        errors.extend(self._validate_http_axis())
        errors.extend(self._validate_fleet_mounts())
        errors.extend(self._validate_bind_axis(profile_dir))

        # Validate lifecycle steps
        for phase_name in ("pre_build", "post_build", "validate"):
            for step in getattr(self.lifecycle, phase_name):
                if not step.name:
                    errors.append(f"Lifecycle {phase_name} step missing 'name'")
                if not step.run:
                    errors.append(f"Lifecycle {phase_name} step missing 'run'")
                if step.cwd:
                    cwd_path = Path(step.cwd)
                    if cwd_path.is_absolute() or ".." in cwd_path.parts:
                        errors.append(
                            f"Lifecycle {phase_name} step '{step.name}' cwd must be"
                            f" relative without '..': {step.cwd}"
                        )
                if step.timeout <= 0:
                    errors.append(
                        f"Lifecycle {phase_name} step '{step.name}' timeout must be"
                        f" positive: {step.timeout}"
                    )

        # Validate env var names
        errors.extend(
            f"Invalid env var name: {var}"
            for var in self.env.required
            if not ENV_NAME_RE.match(var)
        )

        # `pinned` names the same kind of thing as `required` and is held to the
        # same pattern. It is checked harder on shape because a deploy-side probe
        # reads it back: a scalar written where a list belongs would iterate as
        # characters, and a misspelled name would pin nothing while reading as
        # though it had.
        if not isinstance(self.env.pinned, list):
            spelled = type(self.env.pinned).__name__
            errors.append(f"env.pinned must be a list of env var names (got {spelled})")
        else:
            errors.extend(
                f"Invalid env.pinned var name: {var!r}"
                for var in self.env.pinned
                if not isinstance(var, str) or not ENV_NAME_RE.match(var)
            )

        # Validate the environment block (interpreter base + extra packages)
        errors.extend(self._validate_environment())

        # Validate dependencies
        errors.extend(
            f"Dependency must be a non-empty string: {dep!r}"
            for dep in self.dependencies
            if not isinstance(dep, str) or not dep.strip()
        )

        # Validate requires_osprey_version specifier
        if self.requires_osprey_version:
            try:
                from packaging.specifiers import SpecifierSet

                SpecifierSet(self.requires_osprey_version)
            except Exception:
                errors.append(
                    f"Invalid requires_osprey_version specifier: "
                    f"'{self.requires_osprey_version}' (must be PEP 440, e.g. '>=0.12.0')"
                )

        # Validate web_panels: each entry must either be a built-in (rendered
        # by the framework) or a custom panel backed by a ``web.panels.<id>.url``
        # config override (rendered as an iframe by the web terminal). Catches
        # typos in shipped presets and missing URL backing for facility panels.
        from .build_profile_panels import (
            panel_id_errors,
            panel_leaf_spellings,
            panel_presentation_errors,
            panel_selection_errors,
            panel_spelling_errors,
        )

        for panel in self.web_panels:
            if panel in BUILTIN_PANELS:
                continue
            # A panel the build writes into the render as a page
            # (``write_build_panels``) needs no url: the terminal serves it.
            if panel in BUILD_PANELS:
                continue
            url_key = f"web.panels.{panel}.url"
            if panel_leaf_spellings(self.config, panel, "url"):
                continue
            # The ``events`` panel URL is derived post-build from the dispatch
            # block (``_inject_dispatch`` in build_cmd.py), which runs after this
            # validator. So a dispatch-backed events panel is legitimately
            # url-less here — accept it rather than aborting the build.
            if panel == "events" and self.dispatch is not None:
                continue
            # The bluesky panel's URL is likewise derived post-build
            # (``_inject_bluesky_web`` in build_cmd.py, which runs after this
            # validator) from the bluesky_web sidecar's port — so it is
            # legitimately url-less here when a bluesky_web block is present.
            if panel == "bluesky" and self.bluesky_web is not None:
                continue
            # And the optimizer panel's, from the optimizer_web sidecar's port
            # (``_inject_optimizer_web``).
            if panel == "optimizer" and self.optimizer_web is not None:
                continue
            missing = (
                "no url for it under config: (an id with a dot in it is one key under "
                f"web.panels, as in web.panels: {{{panel!r}: {{url: …}}}})"
                if "." in panel
                else f"no '{url_key}' config override"
            )
            errors.append(
                f"Unknown web_panel {panel!r}: not in BUILTIN_PANELS "
                f"({sorted(BUILTIN_PANELS | set(BUILD_PANELS))}) and {missing}"
            )

        # An authored `web.panels.<id>.enabled` that contradicts the selection:
        # `web_panels` is what shows a tab, and the build writes `enabled` onto
        # every rendered block from it, so a `config:` line saying otherwise is
        # two spellings of one fact disagreeing.
        errors.extend(panel_selection_errors(self.config, self.web_panels))

        # A `web.panels.<id>` the served terminal could never route: the id is
        # one URL path segment and a header value on every proxied hop, and the
        # terminal refuses to start on an id outside that class. The same
        # verdict is read here so the line is named while it is still a line in
        # a profile rather than a container that will not boot.
        errors.extend(panel_id_errors(self.config))

        # A `panels.<…>` key inside a `web:` mapping renders as one literal key
        # under `web`, never as a panel, so it is refused while it is a line.
        errors.extend(panel_spelling_errors(self.config))

        # A `web.panels.<id>.label` that is not text, or an `.icon` the design
        # system does not draw: either would read as a setting that did nothing.
        errors.extend(panel_presentation_errors(self.config))

        # Validate default_panel: must be a tab this render shows — selected in
        # web_panels, universal, or a shown application's panel. Catches typos
        # like `default_panel: areil`, and a built-in the profile never selected,
        # both of which would silently fall back to the frontend
        # DEFAULT_PANEL_FALLBACK at runtime.
        # A refused application's panel id is unknown (its manifest did not
        # load); the id it defaults to, the application's name, is taken as
        # known so the refusal is the one finding it draws.
        app_panels = self._shown_app_panels(profile_dir) | {v.app for v in refused}

        def known_panel(pid: str) -> bool:
            return self._is_known_panel_id(pid, app_panels)

        if self.default_panel is not None and not known_panel(self.default_panel):
            errors.append(
                f"Unknown default_panel {self.default_panel!r}: not in web_panels "
                f"(the selection is what shows a tab), not universal "
                f"({sorted(UNIVERSAL_PANELS)}) and not the panel of an application "
                f"this login shows"
            )

        # Validate panel_presets: each is a dock layout of one panel per tile,
        # whose panels resolve the same way a default_panel does (selected,
        # universal, or a shown application's). Catches typos and the retired
        # list form at build time, with the layout to write.
        for preset_name, layout in self.panel_presets.items():
            errors.extend(panel_preset_errors(preset_name, layout, known_panel))

        errors.extend(self._artifact_server_errors(profile_dir))

        # Validate dispatch configuration
        if self.dispatch is not None:
            d = self.dispatch
            if d.worker_count < 1:
                errors.append(f"dispatch.worker_count must be >= 1 (got {d.worker_count})")
            if not (1 <= d.dispatcher_port <= 65535):
                errors.append(
                    f"dispatch.dispatcher_port must be in 1..65535 (got {d.dispatcher_port})"
                )
            if d.transport not in VALID_DISPATCH_TRANSPORTS:
                errors.append(
                    f"dispatch.transport must be one of {', '.join(VALID_DISPATCH_TRANSPORTS)} "
                    f"(got {d.transport!r})"
                )
            elif d.transport == "bus":
                if not (1 <= d.bus_port <= 65535):
                    errors.append(f"dispatch.bus_port must be in 1..65535 (got {d.bus_port})")
                elif d.bus_port == d.dispatcher_port:
                    errors.append(
                        f"dispatch.bus_port and dispatch.dispatcher_port are both {d.bus_port}: "
                        "the bus is a socket of its own beside the dispatcher's HTTP port"
                    )
            if not (1 <= d.worker_port_base <= 65535):
                errors.append(
                    f"dispatch.worker_port_base must be in 1..65535 (got {d.worker_port_base})"
                )
            elif d.worker_count >= 1 and (d.worker_port_base + d.worker_count - 1) > 65535:
                errors.append(
                    f"dispatch.worker_port_base + worker_count - 1 exceeds 65535 "
                    f"({d.worker_port_base} + {d.worker_count} - 1)"
                )
            # The stride is what turns a worker number into a port, so a value
            # below one is not a narrow fan-out — it is workers stacked on one
            # port (0) or numbered backwards down the band (negative).
            if d.worker_port_stride < 1:
                errors.append(
                    f"dispatch.worker_port_stride must be >= 1 "
                    f"(got {d.worker_port_stride}): worker i publishes on "
                    f"worker_port_base + (i - 1) * worker_port_stride, so a stride of 0 puts "
                    f"every worker on one port and a negative one runs them backwards out of "
                    f"their band. Leave the key unset for the layout's own spacing of 1."
                )
            errors.extend(self._worker_band_errors())
            if d.workspace_mode not in ("isolated", "shared"):
                errors.append(
                    f"dispatch.workspace_mode must be 'isolated' or 'shared' "
                    f"(got {d.workspace_mode!r})"
                )
            if d.max_concurrent_runs < 1:
                errors.append(
                    f"dispatch.max_concurrent_runs must be >= 1 (got {d.max_concurrent_runs})"
                )
            if d.max_queue_depth < 1:
                errors.append(f"dispatch.max_queue_depth must be >= 1 (got {d.max_queue_depth})")
            if d.timeout_sec <= 0:
                errors.append(f"dispatch.timeout_sec must be > 0 (got {d.timeout_sec})")
            if d.inactivity_sec <= 0:
                errors.append(f"dispatch.inactivity_sec must be > 0 (got {d.inactivity_sec})")
            # triggers must be a non-empty, resolvable file
            # (profile-relative OR bundled preset name)
            if not d.triggers:
                errors.append(
                    "dispatch.triggers is required (bundled name or profile-relative path)"
                )
            elif resolve_triggers_path(profile_dir, d.triggers) is None:
                errors.append(
                    f"dispatch.triggers file not found: {d.triggers!r} "
                    f"(looked in profile dir {profile_dir} and bundled triggers)"
                )
            # Advisory: multiple workers sharing one workspace can corrupt each other.
            if d.worker_count > 1 and d.workspace_mode == "shared":
                warnings.warn(
                    "dispatch.workspace_mode='shared' with worker_count>1: workers share one "
                    "workspace volume and may clobber each other's files; consider 'isolated'.",
                    UserWarning,
                    stacklevel=2,
                )

        # Validate bluesky configuration
        if self.bluesky is not None:
            b = self.bluesky
            if not (1 <= b.port <= 65535):
                errors.append(f"bluesky.port must be in 1..65535 (got {b.port})")
            if b.tiled_enabled:
                if not (1 <= b.tiled_port <= 65535):
                    errors.append(f"bluesky.tiled_port must be in 1..65535 (got {b.tiled_port})")
                elif b.tiled_port == b.port:
                    errors.append(
                        f"bluesky.tiled_port must differ from bluesky.port (both {b.port})"
                    )
            if b.external is not None:
                ext = b.external
                if b.second_lane:
                    errors.append(
                        "bluesky.external and bluesky.second_lane are mutually exclusive: "
                        "an external lane fronts exactly one facility-run manager"
                    )
                if b.tiled_enabled:
                    errors.append(
                        "bluesky.external and bluesky.tiled_enabled are mutually exclusive: "
                        "an external worker persists to the facility's Tiled — name it with "
                        "bluesky.external.tiled_uri instead of deploying one here"
                    )
                if not isinstance(ext.zmq_control_addr, str) or not ext.zmq_control_addr.startswith(
                    "tcp://"
                ):
                    errors.append(
                        "bluesky.external.zmq_control_addr must be the external RE Manager's "
                        f"0MQ control socket as a tcp:// URL (got {ext.zmq_control_addr!r})"
                    )
                if ext.zmq_public_key_env is None:
                    if not ext.insecure_plaintext:
                        errors.append(
                            "bluesky.external needs either zmq_public_key_env (the .env variable "
                            "holding the external manager's CURVE public key) or an explicit "
                            "insecure_plaintext: true acknowledging its control socket is "
                            "unencrypted"
                        )
                elif not ENV_NAME_RE.match(ext.zmq_public_key_env):
                    errors.append(
                        "bluesky.external.zmq_public_key_env must be an environment variable "
                        f"name (got {ext.zmq_public_key_env!r})"
                    )
                if ext.tiled_api_key_env is not None:
                    if ext.tiled_uri is None:
                        errors.append(
                            "bluesky.external.tiled_api_key_env without tiled_uri names a key "
                            "for a Tiled this profile never dials — set tiled_uri or drop it"
                        )
                    elif not ENV_NAME_RE.match(ext.tiled_api_key_env):
                        errors.append(
                            "bluesky.external.tiled_api_key_env must be an environment variable "
                            f"name (got {ext.tiled_api_key_env!r})"
                        )
                for key, schema_path in sorted(ext.parameter_schemas.items()):
                    # `<plan>.<parameter>`, both halves Python identifiers —
                    # the key addresses one parameter of one manager plan, and
                    # anything else could never match a plans_allowed entry.
                    plan, dot, param = key.partition(".")
                    if not dot or not plan.isidentifier() or not param.isidentifier():
                        errors.append(
                            "bluesky.external.parameter_schemas keys must be "
                            f"'<plan>.<parameter>' (got {key!r})"
                        )
                        continue
                    resolved = (
                        Path(schema_path)
                        if Path(schema_path).is_absolute()
                        else profile_dir / schema_path
                    )
                    if not resolved.is_file():
                        errors.append(
                            f"bluesky.external.parameter_schemas[{key!r}] not found: "
                            f"{schema_path} (resolved: {resolved})"
                        )
                        continue
                    # A schema that does not parse would be grafted as nothing
                    # at runtime; a facility artifact is validated where the
                    # operator can fix it — at build time, like the limits DB
                    # should have been (#815).
                    try:
                        import json as _json

                        parsed = _json.loads(resolved.read_text())
                        if not isinstance(parsed, dict):
                            raise ValueError("top level is not a JSON object")
                    except Exception as exc:
                        errors.append(
                            f"bluesky.external.parameter_schemas[{key!r}] is not a JSON "
                            f"Schema document: {exc}"
                        )

        # Validate virtual_accelerator configuration
        if self.virtual_accelerator is not None:
            va = self.virtual_accelerator
            claimed = self._claimed_ports()
            if not (1 <= va.port <= 65535):
                errors.append(f"virtual_accelerator.port must be in 1..65535 (got {va.port})")
            errors.extend(pva_port_errors(va, claimed, self.config))
            # A live stand-in is a SECOND container claiming a second port and
            # a THIRD control target, so it can collide with any port the
            # profile already spends and with the simulation's own gateways.
            # Its rules live beside the block (see build_profile_va_faults) and
            # are reported from here, the way the archiver's are.
            if va.live_standin is not None:
                errors.extend(
                    live_standin_errors(
                        va.live_standin,
                        va.port,
                        claimed,
                        self.config,
                    )
                )

        # The stand-in as a TARGET rather than as a port, asked whatever the
        # `virtual_accelerator:` block says — a baseline naming the stand-in is
        # a fault precisely when the block is absent.
        errors.extend(standin_baseline_errors(self.config, self.virtual_accelerator))

        # Validate bluesky_web configuration
        if self.bluesky_web is not None:
            sp = self.bluesky_web
            if not (1 <= sp.port <= 65535):
                errors.append(f"bluesky_web.port must be in 1..65535 (got {sp.port})")

        if self.optimizer is not None:
            errors.extend(optimizer_errors(self.optimizer))

        if self.optimizer_web is not None:
            if not (1 <= self.optimizer_web.port <= 65535):
                errors.append(
                    f"optimizer_web.port must be in 1..65535 (got {self.optimizer_web.port})"
                )
            # The sidecar relays to the optimizer this deployment runs, by its
            # in-network compose key, so a panel with no service behind it is
            # a tab that answers 502 on every read.
            if self.optimizer is None:
                errors.append(
                    "optimizer_web needs an optimizer: block in the same profile: the "
                    "OPTIMIZER panel's sidecar relays to the optimizer service this "
                    "deployment runs"
                )

        if self.change_proposals is not None and not (1 <= self.change_proposals.port <= 65535):
            errors.append(
                f"change_proposals.port must be in 1..65535 (got {self.change_proposals.port})"
            )

        # Validate the archiver store's knobs, and its agreement with the rest
        # of the profile — see va_archiver_errors for why the rules live beside
        # the block but are reported from here.
        errors.extend(va_archiver_errors(self.va_archiver, self.config, bool(self.deploy_services)))

        # The record's backend, retention, port and memory. The named readers
        # are judged against the roster by the command surfaces' merged-config
        # check, which holds the merged view the roster lives in.
        errors.extend(agent_record_errors(self.agent_record, self.config))

        errors.extend(self._watchdog_errors(profile_dir))

        errors.extend(self._channel_directory_errors())

        # The honesty rule's build-time site: a simulated machine may not be
        # paired with an archiver that invents its history. Checked against the
        # resolved `config:` rather than the block, because a profile can reach
        # the pairing by declaring no block at all — which is the common way in.
        errors.extend(va_mock_archiver_errors(self.config))

        # Validate the chat bridges — same checks per channel, see _validate_chat_bridge.
        if self.nextcloud_bridge is not None:
            errors.extend(
                self._validate_chat_bridge(
                    "nextcloud_bridge",
                    self.nextcloud_bridge.trigger,
                    "every Talk mention",
                    profile_dir,
                )
            )
        if self.gchat_bridge is not None:
            errors.extend(
                self._validate_chat_bridge(
                    "gchat_bridge",
                    self.gchat_bridge.trigger,
                    "every Chat message",
                    profile_dir,
                )
            )
        if self.teams_bridge is not None:
            errors.extend(
                self._validate_chat_bridge(
                    "teams_bridge",
                    self.teams_bridge.trigger,
                    "every Teams message",
                    profile_dir,
                )
            )
        if self.slack_bridge is not None:
            errors.extend(
                self._validate_chat_bridge(
                    "slack_bridge",
                    self.slack_bridge.trigger,
                    "every Slack message",
                    profile_dir,
                )
            )

        if refused:
            raise AppsRefusedError(refused, errors)
        if errors:
            raise BuildProfileError(
                "Build profile validation failed:\n  - " + "\n  - ".join(errors)
            )
