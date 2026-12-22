"""Claude Code artifact rendering, regeneration, and user-ownership."""

import copy
import hashlib
import json
import logging
import re
import shutil
import sys
import warnings
from collections.abc import Callable, Collection, Iterable, Mapping
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from osprey import repo_layout
from osprey.agent_runner.build_artifacts.catalog import (
    BuildArtifactCatalog,
    InstructionPiece,
    InstructionPieceCatalog,
    fill_placeholders,
    helper_context,
    instruction_pieces,
    join_piece_texts,
    joined_piece_text,
    piece_readers,
)
from osprey.agent_runner.build_artifacts.ownership import framework_template_hash
from osprey.agent_runner.launcher import resolve_thinking_display
from osprey.agent_runner.tool_names import DENY_DEFAULTS, SHELL_TOOLS, WRITE_CAPABLE_BUILTINS
from osprey.ariel_attachment_view import attachment_view_enabled
from osprey.bluesky_tool_names import QUEUE_CONTROL_TOOLS
from osprey.build.modes import VALID_CHANNEL_FINDER_MODES
from osprey.cli.build_profile_watchdogs import enabled_watchdogs
from osprey.cli.profile_conventions import (
    SETUP_PATCH_TOOL,
    DeploymentPieces,
    load_deployment_pieces,
    ownership_name,
)
from osprey.cli.styles import console
from osprey.cli.templates import manifest as manifest_mod
from osprey.cli.templates._rendering import render_template
from osprey.cli.templates.person_text import (
    claude_md_import,
    person_login,
    person_text_deny,
    person_texts,
    place_person_texts,
)
from osprey.phoebus_agent_access import agent_access as phoebus_agent_access
from osprey.services.watchdog.config import WATCHDOGS_BLOCK
from osprey.utils.workspace import session_hold_dir
from osprey_connectors import yaml_loader
from osprey_connectors.config import resolve_env_vars
from osprey_connectors.errors import BuildProfileError

logger = logging.getLogger("osprey.cli.templates")


def apply_agent_data_root(ctx: dict, project_dir: Path) -> None:
    """Fill in ``agent_data_root`` from the project's config when unset.

    Several artifacts interpolate the agent-data root: settings.json grants the
    agent Read access to its own outputs through it, and the CLAUDE.md prose
    tells the agent where large results land. Both must name the directory
    ``agent_data.base_dir`` actually resolves to.

    A caller that already holds the config sets the key itself and this is a
    no-op. The initial project creation does not, and an unset Jinja variable
    renders as an empty string rather than raising — so the gap showed up as
    prose pointing at ``/`` and a permission rule matching nothing. Resolving
    it at the one funnel both render paths pass through is what keeps a first
    build and every later re-render agreeing.

    Args:
        ctx: Template context, mutated in place.
        project_dir: The project directory whose ``config.yml`` is read when
            the caller supplied no value.
    """
    from osprey_connectors.workspace import agent_data_base_dir

    if ctx.get("agent_data_root"):
        return
    config_file = project_dir / "config.yml"
    config = None
    if config_file.is_file():
        config = yaml.safe_load(config_file.read_text()) or {}
    ctx["agent_data_root"] = agent_data_base_dir(config)


def chat_uploads_dir(config: dict, project_dir: Path) -> str:
    """The directory the operator chat stores attachments in, as an absolute path.

    The web terminal stores a file the operator attaches under
    ``<agent-data root>/uploads`` and hands the agent its absolute path, with the
    root anchored on the repo root the config's ``project_root`` names
    (:func:`osprey_connectors.workspace.resolve_shared_data_root`). settings.json
    allows the agent to read exactly that directory, so the rule has to name the
    directory the stored paths are under, and a rule relative to the render would
    not: the agent runs in ``build/``, the uploads sit beside it.

    The anchor is taken as the config states it: a container render names the
    root the container will run at, which exists only there. A config naming no
    root anchors on the repo this render sits in. Resolved as the server resolves
    it, so a symlinked repo path reads the same on both sides.
    """
    from osprey.utils.workspace import CHAT_UPLOADS_SUBDIR

    return _spellable(str(_resolved_agent_data_root(config, project_dir) / CHAT_UPLOADS_SUBDIR))


def agent_output_read_globs(config: dict, project_dir: Path) -> list[str]:
    """The absolute globs over the agent's own output that settings.json lets it Read.

    The artifact store (``artifacts/``) and the executors' working folders
    (``data/``, or ``sessions/<id>/data/`` for a session-scoped run), under the
    agent-data root as the runtime resolves it. Absolute for the reason
    :func:`chat_uploads_dir` is: the agent runs in ``build/``, the root sits beside
    it. Never the root itself, which also holds the control-context store and the
    dispatch worker's Claude config; a read there still raises a card.
    """
    root = _spellable(str(_resolved_agent_data_root(config, project_dir)))
    return [f"{root}/artifacts/**", f"{root}/data/**", f"{root}/sessions/*/data/**"]


def agent_output_edit_globs(config: dict, project_dir: Path) -> list[str]:
    """The absolute globs settings.json lets the agent's file-editing tools write.

    The artifact store (``artifacts/``) and the tree the Jupyter panel serves
    (``notebooks/``), under the agent-data root spelled as
    :func:`agent_output_read_globs` spells it, so the template names that root one
    way. Claude Code checks every file-editing tool (``NotebookEdit`` included)
    against ``Edit(path)`` rules, and the memory guard holds ``NotebookEdit`` to the
    same two trees.
    """
    root = _spellable(str(_resolved_agent_data_root(config, project_dir)))
    return [f"{root}/artifacts/**", f"{root}/notebooks/**"]


def _resolved_agent_data_root(config: dict, project_dir: Path) -> Path:
    """The render's agent-data root as an absolute path, as the runtime resolves it.

    Anchored on the repo root the config's ``project_root`` names: a container
    render names the root the container will run at, which exists only there. A
    config naming no root anchors on the repo this render sits in, so a render in
    ``build/`` still names the root beside it.
    """
    from osprey_connectors.workspace import (
        agent_data_base_dir,
        anchored_path,
        dotted_config_str,
        repo_root_for_config,
    )

    configured = dotted_config_str(config, "project_root")
    anchor = (
        Path(configured).expanduser()
        if configured
        else repo_root_for_config(project_dir.absolute() / "config.yml")
    )
    return anchored_path(agent_data_base_dir(config), anchor).resolve()


def _spellable(path: str) -> str:
    """*path*, refused when a permission rule cannot spell it.

    The path is interpolated into a JSON string and read as a glob: a quote would
    cut the string, and a wildcard would widen the rule past the one directory.
    """
    unspellable = set(path) & set('"*?[\\')
    if unspellable:
        raise ValueError(
            f"The path {path!r} contains {sorted(unspellable)}, which a permission rule "
            "cannot spell; move the deployment or its agent_data.base_dir."
        )
    return path


def store_deny(config: dict, project_dir: Path) -> list[str]:
    """The file-tool denies on the control-context store, ``<agent-data root>/control_target``.

    The store holds each identity's control-context record and the writes switch;
    an agent that could edit it could arm its own writes. Claude Code checks every
    file-writing tool (Edit, Write, NotebookEdit) against ``Edit(path)`` rules, so
    two ``Edit`` rules cover them all: the absolute ``//`` form from the root the
    runtime resolves (the in-container root for a terminal render), which holds
    whatever the agent's working directory, and the relative form spelled like
    the render's other agent-data rules.

    Rendered through its own context key, after ``killswitch_deny`` and never
    filtered, so no profile ``remove_deny`` can lift it.
    """
    from osprey_connectors.posture_store import STATE_DIR_NAME
    from osprey_connectors.workspace import agent_data_base_dir

    absolute = _spellable(str(_resolved_agent_data_root(config, project_dir) / STATE_DIR_NAME))
    relative = f"{agent_data_base_dir(config)}/{STATE_DIR_NAME}"
    return [f"Edit(/{absolute}/**)", f"Edit({relative}/**)"]


def watchdogs_enabled(config: Mapping[str, Any]) -> bool:
    """Whether the rendered ``config.yml`` carries an enabled watchdog."""
    return bool(enabled_watchdogs(config.get(WATCHDOGS_BLOCK)))


def watchdog_deny(config: dict, project_dir: Path) -> list[str]:
    """The file-tool denies on what a watched agent must not rewrite; none with no watchdog.

    A watched agent that could edit its watchdog's files could blind it, and one
    that could edit the session holds could release itself. The render's own
    ``watchdogs/`` is spelled project-relative (``/``) and working-directory
    relative, neither of which moves when a staged render is swapped into place.
    The hold store is outside the render, so it takes the absolute ``//`` form,
    from the repo root the runtime resolves.

    Claude Code holds every file-writing tool to ``Edit(path)`` rules, as
    :func:`store_deny` says; these render with its entries, under the same
    never-filtered key.
    """
    if not watchdogs_enabled(config):
        return []
    from osprey_connectors.workspace import dotted_config_str, repo_root_for_config

    configured = dotted_config_str(config, "project_root")
    repo_root = (
        Path(configured).expanduser()
        if configured
        else repo_root_for_config(project_dir.absolute() / "config.yml")
    )
    holds = _spellable(str(session_hold_dir(repo_root).resolve()))
    return ["Edit(/watchdogs/**)", "Edit(watchdogs/**)", f"Edit(/{holds}/**)"]


def resolve_hierarchy_context(channel_finder: dict, project_dir: Path) -> dict[str, object] | None:
    """Hierarchy info to embed at render time, or ``None`` if there is none.

    Embedding it means the agent needs no separate ``hierarchy_info()`` tool
    call. ``None`` covers every way that can legitimately not happen — no
    database path configured, or a database that will not open — and is the
    caller's cue to leave ``channel_finder_hierarchy`` as it found it. A failure
    is warned about, never raised: an unreadable database costs the agent a
    render-time shortcut, not the build.

    Every Claude Code re-render after the build writes the index reads the
    hierarchy through here, so no two renders embed different levels for the
    same database.

    The warning it emits names the database and repeats why the loader turned
    it down — which for a malformed document is that loader's own account of
    what the file should have looked like — and never a stack trace. The build
    carries on and exits 0, and a traceback under a successful build is an
    alarm that teaches its operator to scroll past the next one.

    Args:
        channel_finder: The resolved ``channel_finder`` config block. The caller
            has already established that its pipeline mode is hierarchical.
        project_dir: Project root the configured database path resolves against.
    """
    try:
        db_path = (
            channel_finder.get("pipelines", {})
            .get("hierarchical", {})
            .get("database", {})
            .get("path", "")
        )
    except AttributeError:
        return None
    if not db_path:
        return None

    from osprey.services.channel_finder.databases.hierarchical import (
        HierarchicalChannelDatabase,
    )

    database = (project_dir / db_path).resolve()
    try:
        db = HierarchicalChannelDatabase(str(database))
    except Exception as exc:
        logger.warning(
            "Channel database %s did not load (%s: %s) — rendering without its hierarchy, "
            "so the agent will read the levels through hierarchy_info() instead.",
            database,
            type(exc).__name__,
            exc,
        )
        return None
    return {
        "hierarchy_levels": db.hierarchy_levels,
        "required_tree_levels": db.required_tree_levels(),
        "hierarchy_config": db.hierarchy_config,
        "naming_pattern": db.naming_pattern,
    }


def _derive_runtime_interpreter(
    project_dir: Path,
    project_root_override: Path | str | None = None,
    *,
    runtime_venv_dir: Path | str | None = None,
) -> str:
    """Pick the interpreter OSPREY-runtime processes launch with.

    Every OSPREY-runtime launch site takes this one value: ``.mcp.json`` server
    commands, framework hook commands, and the registry's
    ``{current_python_env}`` substitution. All of them ``import osprey``, so the
    single hard requirement is that the result has ``osprey`` importable.

    It is *derived* from the filesystem, never read from config. A path recorded
    in a config file is a snapshot of one machine and goes stale the moment the
    project is moved, remounted, or rebuilt elsewhere — every MCP server then
    fails to launch. Ending that failure mode is the point of this role split.

    The project's own ``.venv`` wins when the project has one: ``osprey build``
    installs ``osprey`` into it, and a command pointing inside the build output
    keeps working when the framework tree that built it is moved or deleted.
    Without one, the generating interpreter is used — whatever process is
    rendering this is running OSPREY, so ``osprey`` is importable there by
    definition.

    The venv is not always beside the tree being written. A repo's build renders
    into a staging directory and swaps that tree into ``build/`` by rename, while
    the venv is created directly at ``build/.venv`` — its final path, because a
    virtual environment records its own absolute location in every console-script
    shebang — and joins the staged tree only as part of the swap. A caller
    rendering somewhere other than where the result will run passes
    *runtime_venv_dir* to name the venv's real home.

    ``project_root_override`` alone means the artifact is being rendered *for*
    another machine, typically a container's ``/app/<project>``. A local
    ``.venv`` is then neither the interpreter that will exist at run time nor
    probeable from here, so the generating interpreter is the only honest answer.
    It is a weaker signal than *runtime_venv_dir*: an override may equally be a
    local path one level up from the render, which is why a caller that knows
    where the venv lives says so and is believed.

    Args:
        project_dir: Project directory on the filesystem being rendered from.
        project_root_override: Runtime project root when it differs from
            *project_dir*, e.g. a container mount point.
        runtime_venv_dir: Directory holding the ``.venv`` the rendered artifacts
            will launch from, when that is not *project_dir*. Passing it asserts
            the render is for this machine.

    Returns:
        str: Absolute path to the interpreter runtime processes launch with.
    """
    if runtime_venv_dir is not None or project_root_override is None:
        probe_dir = Path(runtime_venv_dir if runtime_venv_dir is not None else project_dir)
        venv_python = probe_dir / ".venv" / "bin" / "python"
        if venv_python.is_file():
            return str(venv_python)
    return sys.executable


def _graphdb_configured(config: dict) -> bool:
    """Whether this project declares a graph store to query.

    Truthy exactly when ``services.graphdb`` is a mapping — including the
    fully-defaulted ``graphdb: {}`` — and falsy when the key is absent or is the
    bare ``graphdb:`` that YAML parses as ``None``. That is
    :func:`~osprey.deployment.graphdb_service.resolve_graphdb_service_config`'s
    own reading of the block, borrowed rather than re-implemented so the render
    and the deploy cannot disagree about whether a store exists.

    A malformed block is *warned* about and treated as absent. The resolver
    raises on one, because a deploy that publishes a port nobody dials is worse
    than a refusal — but this caller is a render, and aborting it over a bad
    heap size would take out every unrelated artifact in the build. Dropping the
    graph server instead costs the agent its graph tools and says so loudly.

    Args:
        config: Parsed ``config.yml`` mapping.

    Returns:
        Whether the graph MCP server has a store to point at.
    """
    from osprey.deployment.graphdb_service import resolve_graphdb_service_config

    try:
        return resolve_graphdb_service_config(config) is not None
    except ValueError as exc:
        logger.warning(
            "services.graphdb is malformed (%s) — rendering as if no graph store were "
            "configured, so the graph MCP server and its tools are left out of this "
            "project. Fix the key named above in config.yml and re-render.",
            exc,
        )
        return False


def _channel_directory_context(config: Mapping[str, Any]) -> dict[str, bool]:
    """The five ``channel_directory`` context keys, from :mod:`~osprey.services.channel_directory.resolve`.

    A malformed section is warned about and read as absent, as
    :func:`_graphdb_configured` reads a malformed graph store: the build's
    validator refuses it, and a render does not abort over it.

    Args:
        config: Parsed ``config.yml`` mapping.

    Returns:
        Every predicate key, all false with no section or a malformed one.
    """
    from osprey.services.channel_directory.resolve import SectionError, predicates, resolve_section

    try:
        resolved = resolve_section(config)
    except SectionError as exc:
        logger.warning(
            "channel_directory is malformed (%s) — rendering as if no channel directory were "
            "configured. Fix the key named above in config.yml and re-render.",
            exc,
        )
        resolved = None
    return predicates(resolved)


def panel_declared_context(declares_panel: Callable[[str], bool]) -> dict[str, bool]:
    """The ctx keys the panel-derived MCP servers are conditioned on.

    One key per server the registry derived from a sidecar panel, true when
    *declares_panel* says the panel is there. The question is put by the
    caller because its two askers hold different things: the render holds a
    ``config.yml`` and asks whether it declares ``web.panels.<id>``, and the
    profile card holds a build profile and asks whether the panel is among its
    resolved ``web_panels``.

    Args:
        declares_panel: Panel id to whether that panel is served.

    Returns:
        ``{"panel_declared:<id>": bool}`` for every panel-derived server, to
        be merged into the context before ``resolve_servers`` runs.
    """
    from osprey.registry.mcp import FRAMEWORK_SERVERS

    return {
        sdef.condition: bool(declares_panel(sdef.panel_id))
        for sdef in FRAMEWORK_SERVERS.values()
        if sdef.panel_id is not None and sdef.condition
    }


def config_derived_context(config: dict, project_dir: Path) -> dict[str, Any]:
    """The template-context keys read out of a project's ``config.yml`` and facts file.

    Two paths render the Claude Code artifacts — the build's
    :func:`build_claude_code_context` and the first render inside
    :meth:`osprey.cli.templates.manager.TemplateManager.create_project` — and
    the Jinja environment is not strict, so a path that omits one of these keys
    does not fail: the template renders the undefined value as nothing. That is
    how ``hook_config.json`` came out of the create_project path with an EMPTY
    write-tool list — a kill-switch safety file that looks complete and covers
    no tool at all. One spelling here, consumed by both, so the two cannot fork.

    Args:
        config: Parsed ``config.yml`` mapping (``{}`` when the bundle renders
            none — every value below then falls back to its own empty default).
        project_dir: Root of the project being rendered; declared hooks are
            resolved against the files it ships, and the facts are read from
            its ``data/facility_facts.json``.

    Raises:
        FacilityFileError: The render has no usable facts file and its facility
            file cannot be read or carries a header this reader does not read;
            the message names the rebuild (:func:`read_facts`).
    """
    from osprey.deployment.web_terminals.roster import (
        config_declares_panel,
        config_needs_dispatcher_token,
    )
    from osprey.facility.views.facts import hook_measurement, read_facts
    from osprey.mcp_server.http import phoebus_bridge_default
    from osprey_connectors.types import connector_transport
    from osprey_connectors.workspace import agent_data_base_dir

    control_system = config.get("control_system", {}) or {}
    declared_hooks = _build_declared_hook_rules(config, project_dir)
    # What the build wrote about this render's facility. A render with no facts
    # file is read as a facility with no sources, so the facts and the
    # measurement block always come from the one reader.
    facility_facts = read_facts(project_dir, config.get("project_name", project_dir.name))
    facility = _read_facility(project_dir)
    ariel_attachment_view = _ariel_attachment_view(config)
    ariel_sql_tool = _ariel_sql_tool(config)
    channel_directory = _channel_directory_context(config)
    return {
        # User-owned files: regen skips these, users edit in-place
        "user_owned": (config.get("scaffold", {}) or {}).get("user_owned", []),
        # Declared wiring for the custom hooks the profile ships
        # (claude_code.hooks). Additive only — settings.json.j2 appends these
        # after the framework's own entries, which it renders unconditionally.
        "declared_hooks": declared_hooks,
        "declared_extra_events": [
            event
            for event in CLAUDE_CODE_HOOK_EVENTS
            if event in declared_hooks and event not in FRAMEWORK_WIRED_EVENTS
        ],
        # The agent-data root the rendered artifacts must agree with, as the
        # config spells it (relative to the repo). The prose names the root
        # through it; settings.json names it absolutely instead, through the
        # agent_output_*_globs below, because the agent runs in the render and a
        # relative rule would match nothing there.
        "agent_data_root": agent_data_base_dir(config),
        # Where the operator chat stores the files operators attach, as the absolute
        # path the agent reads them by; settings.json allows exactly that
        # directory (see chat_uploads_dir).
        "chat_uploads_dir": chat_uploads_dir(config, project_dir),
        # The agent's own output it may Read, as absolute globs (see
        # agent_output_read_globs).
        "agent_output_read_globs": agent_output_read_globs(config, project_dir),
        # The agent's own trees it may Edit, spelled like the Read globs (see
        # agent_output_edit_globs).
        "agent_output_edit_globs": agent_output_edit_globs(config, project_dir),
        # Write tools blocked by the writes kill switch (for hook_config.json)
        "control_system_write_tools": control_system.get("write_tools", []),
        # Write tools the kill switch stops short of gating on the session's
        # control target: a queue operation binds to a plan lane, not to the
        # target this session points at, so the writes-check hook leaves it to
        # the tool's own lane gate. SHORT names, read only for a tool served
        # under one of `framework_prefixes`: an `extends` clone renames only the
        # server prefix and keeps the carve-out, and an application or facility
        # tool of the same name never takes it. Sourced from the registry rather than
        # spelled in the hook, so renaming a tool never touches that standalone
        # hook source.
        "lane_addressed_tools": list(QUEUE_CONTROL_TOOLS),
        # The wire it speaks, so a rule about a protocol library is rendered
        # only where that protocol is spoken.
        "control_system_transport": connector_transport(control_system),
        # Whether this deployment renders the target switch, for the
        # switch-aware half of the control-system safety rule.
        "target_switch_enabled": _renders_the_target_switch(control_system),
        # Gate for the `graph` MCP server: a ServerDefinition condition is a
        # plain truthiness test on this key, so it must be merged into the
        # context BEFORE resolve_servers runs (both render paths do — see
        # build_claude_code_context). Without a configured store the server is
        # left out of the render entirely rather than shipped as a tool that
        # can only fail.
        "graphdb_configured": _graphdb_configured(config),
        # The channel_directory server's gate and its optional tools' gates, the five
        # predicates resolve.py computes for every layer (merged before
        # resolve_servers runs, as the two above are).
        **channel_directory,
        # Gate for the `event_dispatcher` MCP server, read the same way
        # `graphdb_configured` is (a plain truthiness test, merged before
        # resolve_servers runs). The predicate is deliberately the one that
        # grants the dispatcher bearer itself — the per-render credential in
        # the web-terminals render and the single-user host both call it — so a
        # render cannot end up holding the entry without the credential behind
        # it, or the credential with no entry to spend it on. The panel
        # declaration IS that entitlement; there is no separate key.
        "event_dispatcher_wired": config_needs_dispatcher_token(config),
        # Gates for the MCP servers derived from sidecar panels, one key per
        # server, read the way the two above are. The predicate is the same
        # "this project shows that panel" the dispatcher key rests on.
        **panel_declared_context(lambda panel_id: config_declares_panel(config, panel_id)),
        # Render-time fallback for the phoebus server's PHOEBUS_BRIDGE_URL env
        # entry, derived from the same phoebus.host/phoebus.port the backend is
        # deployed on. One spelling with the runtime resolution (the shared
        # helper in osprey.mcp_server.http), so the rendered client and the
        # deployed bridge cannot drift onto different ports.
        "phoebus_bridge_default": phoebus_bridge_default(config),
        # `phoebus.agent_access`, the key resolve_servers reads to decide
        # whether phoebus_drive is offered. It must be merged before
        # resolve_servers runs, which both render paths do, so both refuse an
        # unknown value.
        "phoebus_agent_access": _phoebus_agent_access(config),
        # The agent facts the build wrote: the facts page and the channel-finder
        # terminology tables render from them.
        "facility_facts": facility_facts,
        "middle_layer_families": _middle_layer_families(facility),
        # The gate for the pyat-specialist agent: a render that serves no pyat
        # model with a deck has no lattice for it to load. A plain truthiness test,
        # merged before resolve_agents runs, like the server gates above.
        "served_decks": _served_decks(facility_facts, facility),
        "simulator_dir": _simulator_dir(),
        "pyaml_dir": _pyaml_dir(),
        "pyaml_view_present": bool(facility_facts["measurement_models"]),
        "measurement": hook_measurement(facility_facts, project_dir),
        # `ariel.attachments.view.enabled`: whether the ARIEL agents may look at
        # logbook pictures. resolve_servers reads it to withhold
        # attachment_view, and the logbook templates read it to leave the tool
        # and its viewing rules out of the rendered guidance.
        "ariel_attachment_view": ariel_attachment_view,
        # Whether the ARIEL server serves sql_query: false where the profile
        # authors `ariel.database.uri` without `ariel.database.readonly_uri`.
        # resolve_servers reads it to withhold the tool, and the logbook
        # templates read it to leave the tool and its SQL guidance out.
        "ariel_sql_tool": ariel_sql_tool,
        # The ARIEL read tools the demo CLAUDE.md tells the main
        # agent never to call itself, from the static registry entry (never
        # create_server(), which has start-up side effects).
        "ariel_read_tools": _ariel_read_tools(
            {"ariel_attachment_view": ariel_attachment_view, "ariel_sql_tool": ariel_sql_tool}
        ),
        # The channel-directory tools the prompts name, the ones its server offers
        # under the predicates above. The templates read only this list and
        # whether the server renders, never a predicate.
        "channel_directory_tools": _channel_directory_tools(channel_directory),
        # The interactive deny floor settings.json.j2 renders into
        # permissions.deny. Sourced from DENY_DEFAULTS so the template, the
        # build lint and the read-only-floor drift test cannot fork.
        "deny_defaults": list(DENY_DEFAULTS),
        # The writes-off kill switch's own deny entries, kept OUT of
        # `facility_permissions['deny']` so that `remove_deny` — which a profile
        # authors — can never subtract them. settings.json.j2 appends this list
        # last and unfiltered. Empty here and overwritten by
        # build_claude_code_context's kill-switch block when writes are off; the
        # create_project path never runs that block, so the empty default is
        # what it renders (and must render: writes state is not settled there).
        "killswitch_deny": [],
        # The file-tool denies on the control-context store (see store_deny).
        # Its own key for the same reason as `killswitch_deny`: settings.json.j2
        # appends it after that list and never filters it, so no `remove_deny`
        # reaches it. Config-derived, so both render paths carry it.
        "store_deny": person_text_deny()
        + store_deny(config, project_dir)
        + watchdog_deny(config, project_dir),
        # hook_config.json carries the key only when this is true.
        "watchdogs_enabled": watchdogs_enabled(config),
        # The render's read/write-MIXED tools, fully qualified — the writes
        # kill switch's documented exception (mcp__python__execute and any
        # extends clone of it), which a readonly posture keeps reachable
        # instead of denying outright. Deriving it needs resolved servers, so
        # the real list is written by build_claude_code_context below; this
        # empty default only guarantees the key is never absent. That matters
        # more than it looks: the Jinja environment is not strict, and an
        # absent key renders as nothing at all — the same way hook_config.json
        # once shipped with an empty write-tool list and no error to say so.
        "mixed_read_write_tools": [],
        # Every tool plan mode refuses, fully qualified. Derived from resolved
        # servers by build_claude_code_context below; this empty default only
        # guarantees the key is never absent, for the reason given above.
        "plan_mode_denied_tools": [],
        # The render's facility (custom-server) write set, fully qualified: one
        # exact name per tool a declaring server gates, the whole-server
        # matcher for a server with no list. Like mixed_read_write_tools it
        # needs resolved servers, so build_claude_code_context writes the real
        # list; this default only keeps the key from ever being absent.
        "facility_write_tools": [],
        # The set the write switch's position decides for, fully qualified. Same
        # shape and same reason as the two above: the real list needs resolved
        # servers, this default only keeps the key from ever being absent.
        "governed_tools": [],
        # The server prefixes of the framework's own servers, extends clones
        # included. Same shape and same reason as the lists above.
        "framework_prefixes": [],
        # The session-approvable tool groups, fully qualified. Needs resolved
        # servers and the approval policies, like the three above.
        "session_ask_groups": [],
        # The terminal theme `web.theme` pins, if any — settings.json.j2
        # renders it so one config key governs the look of both surfaces.
        "terminal_theme": _terminal_theme(config),
        # How long Claude Code keeps session transcripts on the volumes OSPREY
        # owns — settings.json.j2 renders it as `cleanupPeriodDays`.
        "cleanup_period_days": _cleanup_period_days(config),
        # Whether Claude Code shows its thinking summaries — settings.json.j2
        # renders it as `showThinkingSummaries`, true unless the deployment
        # sets `claude_code.thinking.display: omitted`.
        "show_thinking_summaries": _thinking_display(config) == "summarized",
        # Each application tool's approval declaration, keyed by its full
        # name, and the class and guidance of each application error type, for
        # hook_config.json. Read from the rendered `apps.<name>` leaves, so
        # every render path writes the same file.
        "app_approvals": _app_approvals(config),
        # Each application confirm tool's declaration, keyed the same way: the
        # tools the approval hook puts to a person on every call.
        "app_confirms": _app_declarations(config, "confirm"),
        "app_error_types": _app_error_types(config),
        # The code-review hook's deadline — _build_framework_hook_rules renders it
        # as both the rule's timeout and the command's --deadline.
        "code_review_deadline_s": _code_review_deadline_s(config),
        # The id of every panel block the render shows, and each application's
        # read tools by full name: the brief offers an application's tools in its
        # guidance only beside its shown panel, by the names its server serves.
        "shown_panels": _shown_panels(config),
        "app_read_tools": _app_read_tools(config),
        # `panel:<id>`, true for every panel block the render shows: the
        # condition a `shown_when: panel` application server carries, merged
        # before resolve_servers runs like the server gates above.
        **_shown_panel_keys(config),
    }


#: The class of each error type an application's tool server emits, as
#: ``<app>.<type>``; the guidance text comes from the application's manifest.
APP_ERROR_CLASSES: dict[str, str] = {"unreachable": "Connection", "refused": "Safety"}


def _app_blocks(config: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    apps = config.get("apps")
    if not isinstance(apps, Mapping):
        return []
    return [(str(name), block) for name, block in apps.items() if isinstance(block, Mapping)]


def _app_read_tools(config: Mapping[str, Any]) -> dict[str, list[str]]:
    """Every ``apps.<name>.tools.read`` list, as ``mcp__<name>__<tool>``, by application name."""
    found: dict[str, list[str]] = {}
    for name, block in _app_blocks(config):
        tools = block.get("tools")
        read = tools.get("read") if isinstance(tools, Mapping) else None
        if isinstance(read, list) and read:
            found[name] = [f"mcp__{name}__{tool}" for tool in read]
    return found


def _app_agents(config: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Every ``apps.<name>.agents`` block of the render, by application name."""
    found: dict[str, Mapping[str, Any]] = {}
    for name, block in _app_blocks(config):
        agents = block.get("agents")
        if isinstance(agents, Mapping) and agents:
            found[name] = {
                agent: entry for agent, entry in agents.items() if isinstance(entry, Mapping)
            }
    return found


def _app_approvals(config: Mapping[str, Any]) -> dict[str, Any]:
    """Every ``apps.<name>.approval.<tool>`` entry, keyed ``mcp__<name>__<tool>``.

    Each entry gains ``app``, the application name its path names.
    """
    return _app_declarations(config, "approval")


def _app_declarations(config: Mapping[str, Any], kind: str) -> dict[str, Any]:
    """Every ``apps.<name>.<kind>.<tool>`` entry, keyed ``mcp__<name>__<tool>``.

    *kind* is ``approval`` (the write tools) or ``confirm`` (the tools a person
    confirms on every call). Each entry gains ``app``.
    """
    declared: dict[str, Any] = {}
    for name, block in _app_blocks(config):
        entries = block.get(kind)
        if not isinstance(entries, Mapping):
            continue
        for tool, entry in entries.items():
            if isinstance(entry, Mapping):
                declared[f"mcp__{name}__{tool}"] = {"app": name, **entry}
    return declared


def _app_error_types(config: Mapping[str, Any]) -> dict[str, dict[str, str | None]]:
    """``{"<app>.<type>": {class, text}}`` for every application with a tool server."""
    types: dict[str, dict[str, str | None]] = {}
    for name, block in _app_blocks(config):
        tools = block.get("tools")
        if not isinstance(tools, Mapping):
            continue
        errors = tools.get("errors")
        for kind, error_class in APP_ERROR_CLASSES.items():
            text = errors.get(kind) if isinstance(errors, Mapping) else None
            types[f"{name}.{kind}"] = {
                "class": error_class,
                "text": text if isinstance(text, str) and text else None,
            }
    return types


def _shown_panels(config: Mapping[str, Any]) -> list[str]:
    """The id of every ``web.panels`` block the render shows, sorted."""
    from osprey.profiles.web_panels import panel_spec_enabled

    web = config.get("web")
    panels = web.get("panels") if isinstance(web, Mapping) else None
    if not isinstance(panels, Mapping):
        return []
    return sorted(str(pid) for pid, block in panels.items() if panel_spec_enabled(block))


def _shown_panel_keys(config: Mapping[str, Any]) -> dict[str, bool]:
    """``{"panel:<id>": True}`` for every ``web.panels`` block the render shows."""
    from osprey.apps.projection import PANEL_CONDITION_PREFIX

    return {f"{PANEL_CONDITION_PREFIX}{pid}": True for pid in _shown_panels(config)}


def _code_review_deadline_s(config: dict) -> int:
    """The deadline of the ``code-review`` hook rule this config asks for.

    A malformed ``code_review`` section renders the default deadline: refusing it is
    the build's check, and the render path that has no such check must still complete.

    Args:
        config: Parsed ``config.yml`` mapping.

    Returns:
        Seconds, a whole number.
    """
    from osprey.services.code_review.settings import (
        ReviewConfigError,
        ReviewSettings,
        hook_deadline_s,
        load_review_settings,
    )

    try:
        return hook_deadline_s(load_review_settings(config))
    except ReviewConfigError:
        return hook_deadline_s(ReviewSettings())


def _read_facility(project_dir: Path) -> dict[str, Any]:
    """The render's facility file, or an empty facility when it holds none.

    Args:
        project_dir: Root of the render.

    Returns:
        The parsed ``facility.json``; ``{}`` when the file is absent, and ``{}``
        with a warning naming the cause when it cannot be read, is not JSON, is
        not an object or carries a header this reader does not read -- none of
        such a document is used.
    """
    from osprey.facility.views.facts import parsed_facility_file
    from osprey_facility import FACILITY_FILE
    from osprey_facility.errors import FacilityFileError

    path = project_dir / FACILITY_FILE
    try:
        document: dict[str, Any] = parsed_facility_file(path)
        return document
    except FileNotFoundError:
        return {}
    except FacilityFileError as exc:
        logger.warning("The facility file is not used: %s", exc)
    except (OSError, ValueError):
        logger.warning("The facility file %s could not be read", path, exc_info=True)
    return {}


def _simulator_dir() -> str:
    """The simulator view's directory, relative to the deployment root.

    The deployment root is the directory ``mcp__python__execute`` runs in, so a
    prompt that names a simulator file by this prefix names a path the
    executed code resolves.
    """
    from osprey_connectors.simulation.view import VIEW_RELPATH
    from osprey_connectors.workspace import BUILD_DIR_NAME

    return f"{BUILD_DIR_NAME}/{VIEW_RELPATH}"


def _pyaml_dir() -> str:
    """The pyAML view's directory, relative to the deployment root.

    Read from the view registry the render writes it by, for the same reason
    as :func:`_simulator_dir`.
    """
    from osprey.facility.views import VIEWS, VIEWS_DIR
    from osprey_connectors.workspace import BUILD_DIR_NAME

    (path,) = (view.path for view in VIEWS if view.name == "pyaml")
    return f"{BUILD_DIR_NAME}/{VIEWS_DIR}/{path}"


def _served_decks(facts: dict[str, Any], facility: dict[str, Any]) -> list[dict[str, Any]]:
    """The decks a render serves that the pyat-specialist can load.

    Args:
        facts: The render's agent facts.
        facility: The render's facility file (``{}`` when it holds none).

    Returns:
        One entry for each of the facts' served ``pyat`` models whose
        facility-file record names a deck, sorted by model: ``model``;
        ``path``, the file the simulator view writes the deck to, relative to
        the deployment root, the directory ``mcp__python__execute`` runs in;
        and ``periodic``, the facts' word on whether the model's path closes.
        A single-pass entry also carries ``twiss_in``, the model's initial
        conditions as the engine's ``prepare`` normalises them: every key, each
        at its full length, as lists of floats.

    Raises:
        FacilityBuildError: a single-pass model's ``twiss_in`` is one the
            engine refuses.
    """
    from osprey.facility.views.simulator import served_deck_path
    from osprey.simulation.engines.pyat import _normalise_twiss

    records = {
        str(model.get("name")): model
        for model in facility.get("models", [])
        if isinstance(model, dict) and served_deck_path(model)
    }
    decks: list[dict[str, Any]] = []
    for model in sorted(facts.get("models", []), key=lambda model: str(model["name"])):
        name = str(model["name"])
        record = records.get(name)
        if not model.get("simulated") or model.get("engine") != "pyat" or record is None:
            continue
        entry: dict[str, Any] = {
            "model": name,
            "path": f"{_simulator_dir()}/{served_deck_path(record)}",
            "periodic": model.get("periodic"),
        }
        if model.get("periodic") is False:
            block = (record.get("settings") or {}).get("pyat") or {}
            twiss = _normalise_twiss(block.get("twiss_in"), str(record["deck"]), name)
            entry["twiss_in"] = {key: values.tolist() for key, values in twiss.items()}
        decks.append(entry)
    return decks


def _middle_layer_families(facility: dict[str, Any]) -> dict[str, list[dict[str, str | None]]]:
    """Each class's families as the middle-layer index files and names them.

    The pairs come from the middle-layer view itself, so a cell names only
    what ``list_families`` returns. When one class has families under several
    Systems, each name carries its System.

    Args:
        facility: The render's facility file.

    Returns:
        Class name -> ``[{"name", "system"}]``, ``system`` ``None`` where the
        cell does not name it; a class no family holds is absent.
    """
    from osprey.facility.views.channel_finder import middle_layer_families
    from osprey_facility.records import FacilityRecords

    out: dict[str, list[dict[str, str | None]]] = {}
    for name, pairs in middle_layer_families(FacilityRecords(facility)).items():
        qualified = len({system for system, _family in pairs}) > 1
        out[name] = [
            {"name": family, "system": system if qualified else None} for system, family in pairs
        ]
    return out


def _phoebus_agent_access(config: dict) -> str:
    """The ``phoebus.agent_access`` value: ``"read"`` (default) or ``"read_write"``.

    The refusal happens at build, not at launch: a typo that fell back to
    ``read`` would silently withhold a tool the profile asked for, and one that
    fell back to ``read_write`` would offer a tool the profile never granted.

    Raises:
        BuildProfileError: If the value is neither ``read`` nor ``read_write``.
    """
    try:
        return phoebus_agent_access(config)
    except ValueError as exc:
        raise BuildProfileError(str(exc)) from exc


def _ariel_attachment_view(config: dict) -> bool:
    """The ``ariel.attachments.view.enabled`` value; ``True`` when absent.

    Raises:
        BuildProfileError: If the value is present but not a boolean, or a
            parent block is not a mapping.
    """
    ariel = config.get("ariel") or {}
    if not isinstance(ariel, Mapping):
        return True
    try:
        return attachment_view_enabled(ariel)
    except ValueError as exc:
        raise BuildProfileError(str(exc)) from exc


def _ariel_sql_tool(config: dict) -> bool:
    """Whether the ARIEL server serves ``sql_query``; ``True`` with no ``ariel`` mapping.

    The tool is served only through a SELECT-only login, so a profile that
    authors ``ariel.database.uri`` without ``ariel.database.readonly_uri`` gets
    no SQL tool.
    """
    ariel = config.get("ariel") or {}
    if not isinstance(ariel, Mapping):
        return True
    from osprey.services.ariel_search.config import sql_tool_offered

    return sql_tool_offered(ariel)


#: The ARIEL tools the main agent calls itself rather than through a logbook
#: subagent: the two introspection tools, and the two verbs that put an entry or
#: picture the subagent found in front of the operator.
_ARIEL_TOOLS_THE_MAIN_AGENT_MAY_CALL = frozenset(
    {"capabilities", "status", "entry_open", "attachment_to_artifact"}
)


def _ariel_read_tools(ctx: Mapping) -> list[str]:
    """The ARIEL read tools only the logbook subagents call, in registry order.

    Every ``permissions_allow`` tool of the ``ariel`` registry entry except
    those in ``_ARIEL_TOOLS_THE_MAIN_AGENT_MAY_CALL`` and the optional tools
    ``ctx`` withholds (the server then does not offer them).
    """
    from osprey.registry.mcp import FRAMEWORK_SERVERS

    ariel = FRAMEWORK_SERVERS["ariel"]
    excluded = _ARIEL_TOOLS_THE_MAIN_AGENT_MAY_CALL | ariel.withheld_optional_tools(ctx)
    return [t for t in ariel.permissions_allow if t not in excluded]


def _channel_directory_tools(ctx: Mapping) -> list[str]:
    """The ``channel-directory`` tools the server offers under *ctx*, in registry order.

    Every ``permissions_allow`` tool of the registry entry except the optional
    tools ``ctx`` withholds.
    """
    from osprey.registry.mcp import FRAMEWORK_SERVERS

    directory = FRAMEWORK_SERVERS["channel-directory"]
    withheld = directory.withheld_optional_tools(ctx)
    return [t for t in directory.permissions_allow if t not in withheld]


_CLAUDE_CODE_MIN_CLEANUP_DAYS = 30
"""Claude Code's own transcript-deletion default, which the record never undercuts."""


def _cleanup_period_days(config: dict) -> int:
    """The ``cleanupPeriodDays`` OSPREY-owned Claude Code volumes render.

    ``max(agent_record.retention_days, 30)``: Claude Code deletes a transcript
    at startup once it is older than this, so a record that keeps entries for
    ``retention_days`` is never outlived by a shorter deletion, and a short
    record retention never tightens Claude Code below its own 30-day default.
    The terminals and the dispatch worker load project settings only, so the
    rendered ``.claude/settings.json`` is where this reaches them; host
    settings are never written.

    The record's own value is refused by ``agent_record_errors`` when it is not
    a whole number of days; a value that cannot be one reads as the record's
    default here.
    """
    from osprey.agent_record.config import DEFAULT_RETENTION_DAYS

    block = config.get("agent_record")
    value = block.get("retention_days") if isinstance(block, Mapping) else None
    if value is None:
        value = config.get("agent_record.retention_days")
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        value = DEFAULT_RETENTION_DAYS
    return max(value, _CLAUDE_CODE_MIN_CLEANUP_DAYS)


def _thinking_display(config: dict) -> str:
    """The ``claude_code.thinking.display`` value: ``"summarized"`` (default) or ``"omitted"``.

    The key path is walked by :func:`~osprey.agent_runner.launcher.resolve_thinking_display`
    alone, so the build reads the key exactly as every launch does.

    Raises:
        BuildProfileError: If the value is neither ``summarized`` nor
            ``omitted``, or the ``thinking`` block is not a mapping.
    """
    try:
        return resolve_thinking_display(config.get("claude_code") or {}, None).value
    except ValueError as exc:
        raise BuildProfileError(str(exc)) from exc


def _terminal_theme(config: dict) -> str | None:
    """The Claude Code terminal theme the deployment's ``web.theme`` pins.

    ``web.theme`` may name a concrete theme id (``"desy-light"`` — a palette
    *and* a mode) or a family (``"desy"`` — light/dark left to each viewer's
    OS). Only a pinned mode maps onto Claude Code's ``theme`` key: a terminal
    cannot follow the OS, so a family renders nothing and Claude Code's own
    default applies rather than this render inventing a pin the operator never
    stated. Same distinction, same resolver, as the web surfaces —
    :func:`osprey.interfaces.design_system.theme_config.resolve_pinned_mode`.

    Never raises: a broken theme registry must not take down a render, exactly
    as it must not take down a server's startup.
    """
    configured = (config.get("web") or {}).get("theme")
    if not configured:
        return None
    try:
        from osprey.interfaces.design_system.theme_config import (
            load_theme_registry,
            resolve_pinned_mode,
        )

        entries, _ = load_theme_registry()
        return resolve_pinned_mode(str(configured), entries)
    except Exception as exc:  # cosmetic key, never render-blocking
        logger.warning("Could not resolve web.theme %r for the terminal (%r)", configured, exc)
        return None


def _renders_the_target_switch(control_system: dict) -> bool:
    """Whether the rendered config gives this deployment two targets to switch between.

    Delegates to :func:`osprey_connectors.types.switch_capable`, the same
    predicate the controls server uses at run time to decide whether its tools
    are served by a connector-host child. Restating it here — "an epics block
    and a virtual_accelerator block", say — would be a second opinion that gets
    a ``doocs`` deployment wrong, or a simulator deployment carrying a live
    block, and the failure would be a frozen rule
    promising the agent a switch the runtime refuses to perform.

    Deliberately not keyed on the ``control_system.target_switch`` tuning keys:
    those have defaults and can be present in a deployment with nowhere to
    switch to, while a connector block cannot be defaulted into existence.
    """
    from osprey_connectors.types import switch_capable

    return switch_capable(control_system)


def _policy_unit_of(tool: str, units: dict[str, tuple[str, frozenset[str]]]) -> list[str]:
    """Every matcher that shares *tool*'s policy unit: same server, same gate.

    Two matchers belong to one policy unit when they come from the same server
    **instance** — the same ``mcp__<server>__`` prefix, after clone rewriting,
    so a ``python2`` clone is its own unit — and are gated by exactly the same
    PreToolUse hooks. Past that point the permission layer has no way to tell
    them apart: the hooks, not the prompt, are what actually decides each call,
    and they run identically for both.

    WHY the unit has to move together. The writes-off / mixed render pulls
    these matchers out of ``ask`` and the rescue puts back, via ``allow``, the
    ones an enabled agent hard-requires. But ``requires_ask_tools`` is an honest
    declaration of what an agent calls, not of what shares its gate: the
    pyat-specialist names ``mcp__python__execute`` and genuinely never calls
    ``mcp__python__execute_file``, though both run arbitrary Python through the
    same kernels behind the same writes-check + approval pair. Promoting only
    the declared half would leave the other pulled from ``ask`` and in no list
    at all — which is not a policy but a fall-through to the SDK's interactive
    ``can_use_tool`` prompt, the very prompt this block exists to close.
    Splitting the pair reopens it.

    Args:
        tool: A matcher already known to be a key of *units*.
        units: matcher -> (server-instance prefix, hook-command set). Built
            over the read/write-mixed matchers only, so no pure-write matcher
            is in scope and none can be dragged into ``allow`` as a companion.

    Returns:
        The matchers to promote, *tool* included, sorted for a stable render.
    """
    prefix, gate = units[tool]
    return sorted(
        m for m, (m_prefix, m_gate) in units.items() if m_prefix == prefix and m_gate == gate
    )


def settings_draft_offered(
    project_root_override: Path | str | None,
    runtime_venv_dir: Path | str | None,
    runtime_interpreter: str | None,
) -> bool:
    """Whether a render built with these arguments runs in a container.

    An image render names the image's interpreter, and an explicit runtime root
    with no local venv is rendered for another machine. Both offer the
    settings-draft tool; a host render does not. The build records the answer in
    the render's manifest (``creation.settings_draft_offered``) because a regen
    over the render has none of these arguments.
    """
    return runtime_interpreter is not None or (
        project_root_override is not None and runtime_venv_dir is None
    )


def held_back_rule_outputs(ctx: Mapping[str, Any]) -> frozenset[str]:
    """The bundled rule outputs whose instruction piece's condition fails for *ctx*.

    A bundled rule is placed by condition alone: what the login enables decides
    it, and no profile list selects or subtracts it.
    """
    pieces = instruction_pieces()
    held: set[str] = set()
    for artifact in BuildArtifactCatalog.default().all_artifacts():
        category, _, name = artifact.canonical_name.partition("/")
        if category != "rules":
            continue
        piece = pieces.get(name)
        if piece is not None and not pieces.holds(piece, ctx):
            held.add(artifact.output_path)
    return frozenset(held)


#: Who reads ``CLAUDE.md``: the main session, so its everyone and main pieces.
_ALWAYS_ON_AUDIENCES = frozenset({"everyone", "main"})
#: The bundled sources of the rule pieces: composed into the instructions,
#: never rendered as files of their own.
_RULE_SOURCES = PurePosixPath("rules")
_FRONTMATTER = re.compile(r"\A---\n.*?\n---\n+", re.DOTALL)

#: Where a render of an earlier release held its rule files. Nothing is written
#: there: every render removes what it finds, and the regen refuses while one of
#: the files is the deployment's own (see :func:`refuse_owned_rule_files`).
RETIRED_RULES_DIR = PurePosixPath(".claude/rules")


def base_fact(text: str) -> str:
    """The base fact of a piece source: the sha256 of its body without frontmatter.

    One function for every reader that compares a deployment's copy of a piece
    with the bundled source it was taken from (``based_on``).

    Args:
        text: The source text, frontmatter and all.

    Returns:
        The hex digest of the body.
    """
    return hashlib.sha256(_FRONTMATTER.sub("", text, count=1).encode("utf-8")).hexdigest()


def bundled_base_fact(piece: InstructionPiece) -> str:
    """The base fact (:func:`base_fact`) of a bundled piece's installed source."""
    import osprey.templates

    source = Path(osprey.templates.__file__).parent / "claude_code" / piece.source
    return base_fact(source.read_text(encoding="utf-8"))


def piece_form(text: str, based_on: str | None) -> str:
    """*text* as a deployment piece file: its body under ``based_on`` frontmatter.

    Args:
        text: A rule's text; frontmatter it carries is dropped when *based_on*
            is given, because a copy of a bundled piece states nothing but
            what it was taken from.
        based_on: The base fact of the bundled source, or ``None`` for a piece
            of the deployment's own, whose text is returned as it is.

    Returns:
        The file text.
    """
    if based_on is None:
        return text
    body = _FRONTMATTER.sub("", text, count=1)
    return f"---\nbased_on: {based_on}\n---\n\n{body}"


def rule_piece_slot(rel_path: str) -> str:
    """The profile slot a render rule file's text belongs in: ``agent/rules/<name>.md``."""
    tail = PurePosixPath(rel_path).relative_to(RETIRED_RULES_DIR)
    return repo_layout.display_path("rules", tail.as_posix())


def _manifest_user_owned(project_dir: Path) -> list[str]:
    """The names the render's manifest records a claim for."""
    path = project_dir / manifest_mod.MANIFEST_FILENAME
    try:
        owned = json.loads(path.read_text(encoding="utf-8")).get("user_owned")
    except (OSError, ValueError, AttributeError):
        return []
    return list(owned) if isinstance(owned, dict) else []


#: The facility description an earlier release created once and never
#: overwrote: the deployment's own whatever its ownership entries say.
_RETIRED_FACILITY_RULE = f"{RETIRED_RULES_DIR}/facility.md"


def _words(text: str) -> str:
    """*text*'s body without frontmatter, its whitespace runs collapsed to one space."""
    return " ".join(_FRONTMATTER.sub("", text, count=1).split())


#: The digest (sha256 of :func:`_words`) of every body an earlier release seeded
#: its facility description with: one without, one with the
#: facility-knowledge-graph helper.
_SEEDED_FACILITY_RULES = frozenset(
    {
        "7c00979772228c22eeecfad74dcdcdaf3655fc85909c57dad6dc42cf1a74f719",
        "ef004cde96afaebd5952320d975574c3cb4d067804cfa4556b145503b2d505da",
    }
)


def _is_own_facility_rule(path: Path) -> bool:
    """Whether the render's facility description holds text other than what seeding wrote."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return True
    digest = hashlib.sha256(_words(text).encode("utf-8")).hexdigest()
    return digest not in _SEEDED_FACILITY_RULES


def owned_rule_files(project_dir: Path, user_owned: Iterable[str]) -> list[str]:
    """The rule files the render at *project_dir* holds as the deployment's own.

    A file under :data:`RETIRED_RULES_DIR` is the deployment's when
    ``scaffold.user_owned`` (*user_owned*) or the render's manifest claims it.
    The facility description is the deployment's unless it still holds the
    text seeding wrote: an earlier release created it once and never
    overwrote it, so an edit there needs no claim to be the operator's.

    Args:
        project_dir: The render.
        user_owned: The render's ``scaffold.user_owned`` names.

    Returns:
        Their render-relative paths, sorted.
    """
    rules = project_dir / RETIRED_RULES_DIR
    if not rules.is_dir():
        return []
    ctx = {"user_owned": [*user_owned, *_manifest_user_owned(project_dir)]}
    return sorted(
        rel
        for path in rules.rglob("*")
        if path.is_file()
        for rel in (path.relative_to(project_dir).as_posix(),)
        if is_user_owned(rel, ctx)
        or (rel == _RETIRED_FACILITY_RULE and _is_own_facility_rule(path))
    )


class OwnedRuleFileError(RuntimeError):
    """The render holds a rule file of the deployment's own, which no render may remove."""


def refuse_owned_rule_files(project_dir: Path, ctx: Mapping[str, Any]) -> None:
    """Refuse to render while a rule file of the deployment's own remains.

    Raises:
        OwnedRuleFileError: Naming each file, where its text belongs, and the
            command that moves it there.
    """
    owned = owned_rule_files(project_dir, ctx.get("user_owned") or [])
    if not owned:
        return
    moves = "\n".join(f"  {rel} -> {rule_piece_slot(rel)}" for rel in owned)
    raise OwnedRuleFileError(
        f"{project_dir} holds rule files of the deployment's own in {RETIRED_RULES_DIR}/, "
        "which nothing reads any more:\n"
        f"{moves}\n"
        "  Run `osprey init --revalidate`, which moves each into the profile's "
        f"`{repo_layout.display_path('rules')}/` with `based_on`, then regenerate."
    )


def _remove_rule_files(project_dir: Path) -> None:
    """Remove every file under the render's :data:`RETIRED_RULES_DIR`, and the directory."""
    rules = project_dir / RETIRED_RULES_DIR
    if rules.is_dir():
        shutil.rmtree(rules)


#: The line ``CLAUDE.md`` opens with: the file is the build's composition of
#: the always-on pieces, and a person changes a piece, never this file.
CLAUDE_MD_HEADER = (
    "<!-- GENERATED BY OSPREY — do not edit manually; every `osprey build` composes this "
    "file from the instruction pieces this login places. Change a piece's text in the "
    "deployment's agent/rules/ or through the settings page. -->\n"
)


def always_on_pieces(
    ctx: Mapping[str, Any], catalog: InstructionPieceCatalog | None = None
) -> tuple[InstructionPiece, ...]:
    """The pieces composed into ``CLAUDE.md`` for render context *ctx*, in catalog order.

    A piece is placed when ``claude-md`` is one of its homes, everyone or the
    main session reads it there always and its condition holds.

    Args:
        ctx: The render context the conditions read.
        catalog: The piece catalog; the bundled one when omitted.

    Returns:
        The placed pieces, in catalog order.
    """
    pieces = catalog or instruction_pieces()
    return tuple(
        p
        for p in pieces.placed("claude-md", ctx)
        if _read_always(p, "claude-md")
        and (reader := p.reader("claude-md")) is not None
        and reader.reader in _ALWAYS_ON_AUDIENCES
        # A person's own text is imported, never composed (person_text).
        and person_login(p) is None
    )


def _read_always(piece: InstructionPiece, home: str) -> bool:
    """Whether *piece* is read in *home* when its reader starts."""
    reader = piece.reader(home)
    return reader is not None and reader.read == "always"


def _everyone_reads(piece: InstructionPiece) -> bool:
    """Whether everyone, the main session and every helper, reads *piece* always."""
    return any(r.reader == "everyone" and r.read == "always" for r in piece.readers)


def render_piece(
    jinja_env,
    piece: InstructionPiece,
    ctx: Mapping[str, Any],
    texts: Mapping[str, Any] | None = None,
) -> str:
    """The text *piece* contributes for render context *ctx*, frontmatter removed.

    A generated piece is rendered as a template when its source is one
    (``.j2``) and copied verbatim otherwise; an authored piece is copied
    verbatim with only its named placeholders filled. A piece with a text in
    *texts* (a deployment's ``agent/rules/<name>.md``) is that text, copied
    the same way.

    Args:
        jinja_env: The environment whose loader serves ``claude_code/<source>``.
        piece: The piece to render.
        ctx: The render context.
        texts: The deployment's piece texts by name, each with a ``text``.

    Returns:
        The piece's text; empty when a generated piece renders nothing.
    """
    own = (texts or {}).get(piece.name)
    if own is not None:
        return fill_placeholders(_FRONTMATTER.sub("", own.text, count=1), ctx)
    name = f"claude_code/{piece.source}"
    if piece.kind == "authored":
        source, _, _ = jinja_env.loader.get_source(jinja_env, name)
        text = fill_placeholders(source, ctx)
    elif piece.source.endswith(".j2"):
        text = jinja_env.get_template(name).render(**ctx)
    else:
        text, _, _ = jinja_env.loader.get_source(jinja_env, name)
    return _FRONTMATTER.sub("", text, count=1)


def compose_pieces(
    jinja_env,
    pieces: Iterable[InstructionPiece],
    ctx: Mapping[str, Any],
    texts: Mapping[str, Any] | None = None,
) -> str:
    """Join the texts of *pieces* in order, each ending in a newline, a blank line between.

    A piece whose text is blank drops out. One piece composes to its own text.

    Args:
        jinja_env: The environment whose loader serves ``claude_code/<source>``.
        pieces: The pieces, in placement order.
        ctx: The render context.
        texts: The deployment's piece texts by name (:func:`render_piece`).

    Returns:
        The composed text; empty when every piece is blank.
    """
    return join_piece_texts(
        (
            piece.name,
            piece.continues,
            joined_piece_text(piece, render_piece(jinja_env, piece, ctx, texts)),
        )
        for piece in pieces
    )


def build_claude_code_context(
    template_root: Path,  # noqa: ARG001 - context-builder signature; this context is rebuilt from the project directory and the config
    jinja_env,  # noqa: ARG001 - context-builder signature; this context is rebuilt from the project directory and the config
    project_dir: Path,
    config: dict,
    project_root_override: Path | str | None = None,
    runtime_venv_dir: Path | str | None = None,
    runtime_interpreter: str | None = None,
) -> dict:
    """Build template context for Claude Code artifact rendering.

    Reconstructs the template context needed by Claude Code templates
    (.mcp.json, CLAUDE.md, settings.json, agents) from the project's
    config.yml and manifest.

    Args:
        template_root: Path to osprey's bundled templates directory
        jinja_env: Jinja2 environment for template rendering
        project_dir: Root directory of the project
        config: Parsed config.yml dictionary
        project_root_override: Runtime project root when it differs from
            *project_dir*
        runtime_venv_dir: Directory holding the ``.venv`` the rendered artifacts
            will launch from, when that is not *project_dir* — see
            :func:`_derive_runtime_interpreter`
        runtime_interpreter: The interpreter the rendered artifacts must launch
            with, when the caller KNOWS it and this filesystem cannot be asked.
            The one such caller is a render destined for a container image: the
            interpreter that will exist at run time is the image's, which is not
            on this machine to probe. Overrides
            :func:`_derive_runtime_interpreter` outright rather than seeding it,
            because a path that is not here cannot be verified here.

    Returns:
        Template context dict suitable for Claude Code templates
    """
    project_name = config.get("project_name", project_dir.name)
    package_name = project_name.replace("-", "_").lower()

    # Read the preset stamp and artifact selections from the manifest if
    # available. The stamp is a NAME the render prints and the artifact fallback
    # looks up, never a lookup key into the bundled template tree: what this
    # project renders from is its own config.yml, which is already on disk.
    # `None` for a project built from a profile that records no preset.
    manifest_path = project_dir / manifest_mod.MANIFEST_FILENAME
    preset = None
    artifacts: dict[str, list[str]] = {}
    draft_recorded = False
    if manifest_path.exists():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            creation = manifest_data.get("creation", {})
            manifest_mod.note_retired_creation_keys(creation)
            preset = creation.get("template")
            artifacts = manifest_data.get("artifacts", {})
            draft_recorded = manifest_mod.recorded_settings_draft_offered(manifest_data)
        except (json.JSONDecodeError, OSError):
            pass

    # Fall back to the preset's own artifact declarations when the project
    # manifest names no selection (a project built before artifact persistence).
    if not artifacts:
        tmpl_manifest = manifest_mod.load_template_manifest(preset)
        if tmpl_manifest:
            artifacts = tmpl_manifest.get("artifacts", {})

    # Derive feature flags from artifact selections
    selected_hooks = edit_guard_hook_selection(
        watchdog_hook_selection(artifacts.get("hooks", []), watchdogs_enabled(config)),
        lifts_edit(config),
    )

    # Everything the templates read straight out of config.yml and the build's
    # facts file, read once per render (see config_derived_context).
    derived = config_derived_context(config, project_dir)

    ctx = {
        "project_name": project_name,
        "package_name": package_name,
        "project_root": str(project_root_override)
        if project_root_override
        else str(project_dir.absolute()),
        # Derived from the filesystem, never read from config — see
        # _derive_runtime_interpreter. Agent-authored code is the other half of
        # the split and does not come through here: it re-resolves per call at
        # run time (resolve_agent_interpreter), where this value is frozen into
        # a generated artifact at render time.
        #
        # KNOWN LIMIT (pre-existing, unchanged by the four-zone work): a
        # profile that names its own interpreter under ``python_env:`` does not
        # reach here, so once a project venv exists the derivation wins and the
        # profile's choice has no effect on the rendered artifacts. The explicit
        # ``runtime_interpreter`` argument is the only override this honors, and
        # only its callers set it. Documented rather than repaired here because
        # the fix is a decision about which of the two is authoritative, not a
        # local correction.
        "current_python_env": runtime_interpreter
        or _derive_runtime_interpreter(
            project_dir, project_root_override, runtime_venv_dir=runtime_venv_dir
        ),
        "preset": preset,
        "facility_name": derived["facility_facts"]["identity"]["name"],
        "system_timezone": config.get("system", {}).get("timezone", "UTC"),
        "selected_hooks": selected_hooks,
    }

    # Everything the templates read out of config.yml and the facts file, in the
    # one spelling the create_project render path shares (see
    # config_derived_context).
    #
    # Merged HERE, before the registry resolves servers and agents, because a
    # `condition=` on a ServerDefinition is a plain truthiness test on a ctx key:
    # a key that lands after resolution reads as absent, and the server is
    # silently disabled with no warning. create_project merges the same helper
    # before its own resolve_servers call, so this is also what keeps the two
    # paths from forking on any server gated by a config-derived key.
    ctx.update(derived)

    # Derive channel finder configuration
    channel_finder = config.get("channel_finder")
    if channel_finder and "channel-finder" in artifacts.get("agents", []):
        from osprey.registry.mcp import CHANNEL_FINDER_TOOLS_BY_PIPELINE
        from osprey.services.channel_finder.core.exceptions import PipelineModeError

        # No default paradigm. A project that ships the channel-finder agent was
        # built against one paradigm's store, and the agent's prompt and tools
        # differ per paradigm — guessing one here would render an agent that
        # does not match the data on disk, and the mismatch only shows up at
        # run time as a tool that is not there.
        pipeline_mode = channel_finder.get("pipeline_mode")
        if not pipeline_mode:
            raise PipelineModeError(
                "channel_finder.pipeline_mode is required when the channel-finder "
                "agent is selected. Set it in config.yml to one of: "
                f"{', '.join(VALID_CHANNEL_FINDER_MODES)}."
            )
        if pipeline_mode not in VALID_CHANNEL_FINDER_MODES:
            raise PipelineModeError(
                f"Unknown channel_finder.pipeline_mode: {pipeline_mode!r}. "
                f"Valid modes are: {', '.join(VALID_CHANNEL_FINDER_MODES)}."
            )
        ctx["channel_finder_pipeline"] = pipeline_mode
        ctx["channel_finder_mode"] = pipeline_mode
        ctx["default_pipeline"] = pipeline_mode

        # Per-pipeline tool list — shared with the registry so the agent
        # frontmatter and the server's permissions.allow stay in lockstep. The
        # mode is already known-good above, so a paradigm with no entry here is
        # one served by no channel-finder MCP pipeline of its own, and the empty
        # list is the right answer rather than a swallowed typo.
        ctx["channel_finder_tools"] = list(CHANNEL_FINDER_TOOLS_BY_PIPELINE.get(pipeline_mode, []))

        # Only the hierarchical paradigm embeds extra render context; the other
        # paradigms need none.
        if pipeline_mode == "hierarchical":
            hierarchy = resolve_hierarchy_context(channel_finder, project_dir)
            if hierarchy is not None:
                ctx["channel_finder_hierarchy"] = hierarchy

    ctx.setdefault("channel_finder_hierarchy", None)

    # Claude Code server + agent resolution (data-driven registry)
    claude_code_config = config.get("claude_code", {})
    ctx["facility_permissions"] = claude_code_config.get("permissions", {})

    from osprey.registry.mcp import (
        facility_write_tools,
        framework_server_prefixes,
        governed_write_tools,
        mixed_read_write_tools,
        plan_mode_denied_tools,
        resolve_agents,
        resolve_servers,
    )

    # The settings-draft tool is offered to every render that runs in a
    # container. The build knows the destination and records it in the manifest;
    # a regen inside the container (which knows neither) reads it back, so the
    # two render the same permission list. A host render offers no tray, so its
    # permission list stays without the row; the server still registers the tool
    # only where a tray exists at run time.
    ctx["settings_draft_offered"] = draft_recorded or settings_draft_offered(
        project_root_override, runtime_venv_dir, runtime_interpreter
    )

    ctx["servers"] = resolve_servers(claude_code_config, ctx)
    ctx["agents"] = resolve_agents(
        claude_code_config, ctx, project_dir, ctx["servers"], app_agents=_app_agents(config)
    )

    ctx["enabled_servers"] = {s["name"] for s in ctx["servers"] if s["enabled"]}
    ctx["enabled_agents"] = {a["name"] for a in ctx["agents"] if a["enabled"]}

    # Read/write-mixed tools of THIS render, fully qualified, computed here
    # rather than in a template: this is the first point where both halves are
    # known — which mixed servers the project enables, and what an `extends`
    # clone's tools are called after the registry rewrote their prefixes.
    # Consumers (hook_config.json, and through it the MCP audit middleware's
    # clamp set) render the finished list and classify nothing themselves.
    # Written unconditionally, NOT inside the writes-off block below: the
    # classification is a property of the tool, not of the current posture,
    # and its consumers are read at run time under either one.
    ctx["mixed_read_write_tools"] = mixed_read_write_tools(ctx["servers"])
    # The tools plan mode refuses, from the same resolved servers and for the
    # same reason; unconditional as well, since plan mode is not a posture.
    ctx["plan_mode_denied_tools"] = plan_mode_denied_tools(
        ctx["servers"], ctx.get("control_system_write_tools") or []
    )
    # The facility write set, from its one producer, unconditionally for the
    # same reason: hook_config.json renders it verbatim, and both write-target
    # twins send exactly those tools to `live` under either posture.
    ctx["facility_write_tools"] = facility_write_tools(ctx["servers"])
    # The governed set, from its one producer, unconditionally: the hooks read
    # it under every posture, and it is a property of the tool, not of the tier.
    ctx["governed_tools"] = governed_write_tools(ctx["servers"])
    # The framework's own server prefixes, from their one producer: the hooks
    # recognise a framework tool (`execute`, `channel_write`, a queue tool) only
    # under one of them, so an application or facility tool of the same name
    # is governed as its own server's tool.
    ctx["framework_prefixes"] = framework_server_prefixes(ctx["servers"])

    # Build-time index of the Bluesky plan catalog, for the bundled plans skill.
    #
    # This lives here rather than in a caller's context because
    # regenerate_claude_code rebuilds the context from config.yml alone and runs
    # last: an index passed only through create_project's context would render
    # empty in the shipped artifact. Both paths come through this function, so
    # both carry the index.
    ctx["bluesky_plan_index"] = _build_bluesky_plan_index(config, project_dir, ctx)
    # Build-time guide to the CANOPY screen library, for the bundled screens
    # skill; here for the same reason as the plan index above.
    from osprey.integrations.canopy.screen_guide import screen_guide_context

    ctx["canopy_screen_guide"] = screen_guide_context(config, project_dir)

    # Approval-overlap guard: a facility permissions.remove_ask or
    # permissions.allow entry naming an approval-gated (ask) tool of an enabled
    # server auto-approves it at the permission layer — and the osprey_approval
    # hook keys its policy on the bare tool name, so a skip/allow there applies
    # to EVERY instance of a template (extends clones included; per-instance
    # gating is not possible). Warn loudly at build time.
    _facility_perms = ctx["facility_permissions"] or {}
    _overridden = set(_facility_perms.get("remove_ask") or []) | set(
        _facility_perms.get("allow") or []
    )
    if _overridden:
        for _srv in ctx["servers"]:
            if not _srv["enabled"]:
                continue
            _ask_full = [f"mcp__{_srv['name']}__{t}" for t in _srv["permissions_ask"]] + list(
                _srv["fixed_ask"]
            )
            for _tool in _ask_full:
                if _tool in _overridden:
                    logger.warning(
                        "facility permissions remove_ask/allow overrides the "
                        "approval-gated tool %s of server %r — it will be "
                        "auto-approved at the permission layer",
                        _tool,
                        _srv["name"],
                    )

    # Model provider resolution for Claude Code
    from osprey.agent_runner.provider_env import ClaudeCodeModelResolver

    api_providers = config.get("api", {}).get("providers", {})
    try:
        # Build time: no environment is handed in, so nothing the builder
        # exports reaches the rendered artifact.
        model_spec = ClaudeCodeModelResolver.resolve(claude_code_config, api_providers)
    except ValueError as exc:
        warnings.warn(str(exc), stacklevel=2)
        model_spec = None
    ctx["claude_code_model_spec"] = model_spec

    # The writes kill switch, keyed on the tier (`control_system.writes`) alone.
    #
    # * `never` — no write succeeds on any machine a session here reaches, so
    #   the write-only tools are denied statically, in settings.json: the
    #   writes-check-gated framework matchers, every facility write tool
    #   `facility_write_tools` produces (exact names). The deny takes the tool out of the agent's view and
    #   no profile `remove_deny` can lift it (see `killswitch_deny` below).
    #   Read/write-mixed tools (python's execute, execute_file) and
    #   `control_system.write_tools` entries keep their reads: they stay out of
    #   the deny, are pulled from `ask`, and the writes-check hook refuses their
    #   writes per call. A `write_tools` entry leaves `ask` only when a wired
    #   writes-check rule actually matches it — writes-check is server-attached,
    #   so an entry no enabled server's rule covers keeps its static `ask`
    #   rather than run ungated. WHICH tools are mixed is the registry's call
    #   (`is_mixed_matcher`), the same entry hook_config.json and the audit
    #   middleware classify off.
    # * `asked`, `allowed` — one render, the difference between them is the
    #   ceiling the switch reads at run time, never a settings.json line. Nothing
    #   is denied: the runtime switch decides each call.
    #   Every write tool stays behind `ask` unless its own rule carries BOTH the
    #   writes-check hook and an approval hook (`rule_carries_both_write_hooks`,
    #   the test `governed_write_tools` is built on, so `phoebus_drive` leaves
    #   `ask` here while keeping its policy). Such a tool is pulled from `ask`:
    #   its approval hook decides the prompt from the switch's position, and with
    #   the switch off writes-check refuses it before any operator is offered an
    #   approval for a write the switch forbids. A tool missing either hook keeps
    #   its static `ask`.
    #
    # Either way an approval-gated tool an enabled agent hard-requires and that
    # was just pulled from `ask` is re-granted via `allow` — mixed tools only,
    # a whole policy unit at a time (`_policy_unit_of`) — so the agent keeps its
    # read-only compute and no pure-write tool ever reaches `allow`.
    from osprey.registry.mcp import (
        _WRITES_CHECK,
        FRAMEWORK_SERVERS,
        _hook_rule_to_dict,
        is_mixed_matcher,
        rule_carries_approval,
        rule_carries_both_write_hooks,
        rule_carries_writes_check,
    )
    from osprey_connectors.types import tier_writes

    control_system = config.get("control_system", {}) or {}

    # The floor under the render below: the hooks that gate a write must be
    # installed. Checked here rather than on the create_project path for the
    # same reason the kill switch is — the tier is not settled there.
    _lint_write_gates_are_selected(ctx, control_system)

    writes_tier = tier_writes(control_system)
    never = writes_tier == "never"
    # Read by `_lint_write_tools_are_gated`: on an arming render a lifted shell
    # is refused, not warned about (PR-12).
    ctx["writes_tier"] = writes_tier
    facility_perms = dict(ctx["facility_permissions"] or {})
    # Kill-switch denies land in their OWN context key, never in
    # facility_permissions['deny']: `remove_deny` is profile-authored and
    # subtracts from profile-authored deny sources only, so a matcher there
    # could be lifted. settings.json.j2 appends killswitch_deny last, unfiltered.
    killswitch_deny = list(ctx.get("killswitch_deny") or [])
    remove_ask = list(facility_perms.get("remove_ask", []) or [])
    allow = list(facility_perms.get("allow", []) or [])
    # Matchers the earlier (filtered) deny parts already render, skipped to
    # keep the array duplicate-free. A matcher the profile denies AND removes
    # is not in this set, so the kill switch re-adds it.
    _remove_deny = list(facility_perms.get("remove_deny", []) or [])
    already_denied = {
        d
        for d in list(ctx.get("deny_defaults") or []) + list(facility_perms.get("deny", []) or [])
        if d not in _remove_deny
    }

    def _deny(matcher: str) -> None:
        if matcher not in killswitch_deny and matcher not in already_denied:
            killswitch_deny.append(matcher)

    def _unask(matcher: str) -> None:
        if matcher not in remove_ask:
            remove_ask.append(matcher)

    required_ask = {
        tool for a in ctx["agents"] if a["enabled"] for tool in a.get("requires_ask_tools", [])
    }
    # Mixed matchers pulled from `ask`, keyed matcher -> (server-instance
    # prefix, hook-command set): the only tools the re-grant may promote.
    mixed_policy_units: dict[str, tuple[str, frozenset[str]]] = {}
    # Every PreToolUse matcher this render wires writes-check onto: the only
    # tools a `control_system.write_tools` entry may rely on for its per-call
    # refusal once it leaves `ask`.
    writes_check_matchers: list[str] = []

    for srv in ctx["servers"]:
        if not srv["enabled"]:
            continue
        template = srv.get("extends_of") or srv["name"]
        template_def = FRAMEWORK_SERVERS.get(template)
        if template_def is not None and not srv.get("is_custom"):
            # Framework server or an `extends` clone of one: the write set is
            # the template's writes-check rules, re-anchored to the clone. The
            # runtime hooks exact-match template names, so this render is the
            # enforced layer for clones.
            old_prefix, new_prefix = f"mcp__{template}__", f"mcp__{srv['name']}__"
            for rule in template_def.hooks_pre:
                if _WRITES_CHECK not in rule.hooks:
                    continue
                matcher = rule.matcher
                if matcher.startswith(old_prefix):
                    matcher = new_prefix + matcher[len(old_prefix) :]
                writes_check_matchers.append(matcher)
                both_hooks = rule_carries_both_write_hooks(_hook_rule_to_dict(rule)["hooks"])
                if is_mixed_matcher(template, matcher):
                    if never or both_hooks:
                        mixed_policy_units[matcher] = (
                            new_prefix,
                            frozenset(h.command for h in rule.hooks),
                        )
                        _unask(matcher)
                elif never:
                    _deny(matcher)
                elif both_hooks:
                    _unask(matcher)
            continue
        if not srv.get("is_custom"):
            continue
        # A facility server. On an arming render its writes-check rules that
        # also carry approval leave `ask`.
        asked = [f"mcp__{srv['name']}__{t}" for t in srv.get("permissions_ask") or []] + list(
            srv.get("fixed_ask") or []
        )
        for rule in srv.get("hooks_pre") or []:
            if not rule_carries_writes_check(rule["hooks"]):
                continue
            writes_check_matchers.append(rule["matcher"])
            if never:
                continue
            if not rule_carries_both_write_hooks(rule["hooks"]):
                continue
            for tool in asked:
                if _hook_matcher_covers(rule["matcher"], tool):
                    _unask(tool)

    if never:
        # The facility set from its one producer (C-FW), never inferred here.
        for matcher in ctx["facility_write_tools"]:
            _deny(matcher)
        # `control_system.write_tools` entries keep their reads and are never
        # denied. One leaves `ask` only when a wired writes-check rule matches
        # it — that hook is then what refuses its writes per call. An entry no
        # rule covers keeps its static `ask`: pulling it would leave the tool
        # with no gate at all on the tier that promises no writes.
        for tool in control_system.get("write_tools") or []:
            if not isinstance(tool, str) or not tool:
                continue
            if any(_hook_matcher_covers(m, tool) for m in writes_check_matchers):
                _unask(tool)

    # Approval-only tools (no writes check: nothing the switch decides). The
    # approval hook's policy is the whole answer for these, and a static `ask`
    # rule would outrank both of the answers that are not "ask every call":
    #
    # * `approval.tools.<tool>: skip` — the hook allows the call, so the tool
    #   leaves `ask` or the prompt would still appear;
    # * a server's session-approvable tools — they leave `ask` whatever their
    #   policy, and the ones with no stated policy are named in
    #   hook_config.json, where the hook steps aside for them and the chat
    #   offers one allow for the group. A stated policy is honoured as stated.
    approval_policy = _approval_policy_reader(config)
    session_groups: list[dict[str, Any]] = []
    for srv in ctx["servers"]:
        if not srv["enabled"]:
            continue
        prefix = f"mcp__{srv['name']}__"
        approval_only = [
            rule["matcher"][len(prefix) :]
            for rule in srv.get("hooks_pre") or []
            if rule["matcher"].startswith(prefix)
            and rule_carries_approval(rule["hooks"])
            and not rule_carries_writes_check(rule["hooks"])
        ]
        session = [t for t in srv.get("session_ask") or [] if t in approval_only]
        for tool in approval_only:
            if tool in session or approval_policy(tool)[1] == "skip":
                _unask(prefix + tool)
        standing = [t for t in session if approval_policy(t) == (None, "always")]
        if standing:
            session_groups.append(
                {
                    "label": srv.get("session_ask_label") or "",
                    "tools": [prefix + t for t in standing],
                }
            )
    ctx["session_ask_groups"] = session_groups

    for tool in sorted(required_ask):
        if tool not in mixed_policy_units:
            continue
        for matcher in _policy_unit_of(tool, mixed_policy_units):
            if matcher not in allow:
                allow.append(matcher)
    facility_perms["remove_ask"] = remove_ask
    facility_perms["allow"] = allow
    ctx["facility_permissions"] = facility_perms
    ctx["killswitch_deny"] = killswitch_deny

    return ctx


def _approval_policy_reader(config: Mapping[str, Any]) -> Callable[[str], tuple[Any, Any]]:
    """A lookup of one tool's approval policy as the approval hook resolves it.

    Returns ``(stated, resolved)`` for a bare tool name: the ``approval.tools``
    entry, or ``None`` when there is none, and the policy the hook acts on
    (the entry, else ``approval.default_policy``, else ``always``). An
    ``approval`` section that is not a mapping resolves nothing to ``skip``:
    the hook refuses every call there.
    """
    approval = config.get("approval")
    if approval is None:
        approval = {}
    if not isinstance(approval, Mapping):
        return lambda tool: (None, None)
    tools = approval.get("tools")
    if not isinstance(tools, Mapping):
        tools = {}
    default = approval.get("default_policy", "always")

    def read(tool: str) -> tuple[Any, Any]:
        stated = tools.get(tool)
        return stated, default if stated is None else stated

    return read


def _hook_matcher_covers(matcher: str, tool: str) -> bool:
    """Whether a PreToolUse hook ``matcher`` fires on ``tool``.

    Claude Code reads a hook matcher as a regex over the whole tool name. A
    matcher that is not a valid regex covers only the identical name.
    """
    if matcher == tool:
        return True
    try:
        return re.fullmatch(matcher, tool) is not None
    except re.error:
        return False


def _build_bluesky_plan_index(config: dict, project_dir: Path, ctx: dict) -> dict | None:
    """Index the project's Bluesky plans for the bundled plans skill.

    Runs only when the ``bluesky`` MCP server is enabled: with the server off
    the agent has no plan tools, the skill renders empty, and there is nothing
    to describe. A returned dict therefore means the pass ran — a project whose
    plan directories resolved nothing still gets a dict with no rows, which the
    skill renders as an honest "no plans were visible at build time" line rather
    than as an empty table. ``None`` means the pass never ran.

    Never raises: an unreadable plan directory or a malformed plan file is a
    build warning, not a build failure.

    Args:
        config: The parsed ``config.yml`` mapping.
        project_dir: The built project's root, used to resolve a relative
            ``plan_dir``. Not the CWD — the build does not run from the project
            root — and not ``project_root_override``, which names a path on the
            runtime filesystem (a container's project root) that is not here to
            read.
        ctx: The context built so far, read for ``enabled_servers``.

    Returns:
        ``{"rows": [...], "overflow": int, "unreadable_dirs": [...]}``, or
        ``None`` when the pass did not run.
    """
    if "bluesky" not in ctx.get("enabled_servers", set()):
        return None

    from osprey.cli.templates.plan_index import build_plan_index

    try:
        index = build_plan_index(config, project_dir)
    except Exception as exc:  # pragma: no cover - defensive; builder is fail-soft
        # The builder documents itself as never raising for a bad input. If it
        # ever does, the build still finishes: the skill simply reports no
        # build-time listing and points the agent at ``list_plans``.
        logger.warning("bluesky plan index skipped: %s", exc)
        return None

    for warning in index.warnings:
        logger.warning("bluesky plan index: %s", warning)
    for directory in index.unreadable_dirs:
        logger.warning(
            "bluesky plan index: configured plan directory could not be read: %s", directory
        )

    return {
        "rows": [
            {
                "name": row.name,
                "description": row.description,
                "writes": row.writes,
                "provenance": row.provenance,
            }
            for row in index.rows
        ],
        "overflow": index.overflow,
        "unreadable_dirs": list(index.unreadable_dirs),
    }


def compute_regen_summary(ctx: dict) -> dict:
    """Compute active/disabled server and agent lists from template context.

    Args:
        ctx: Template context dict with ``servers`` and ``agents`` lists
             (populated by ``resolve_servers`` / ``resolve_agents``).

    Returns:
        Dict with active_servers, disabled_servers, extra_servers,
        active_agents, disabled_agents keys.
    """
    servers = ctx.get("servers", [])
    agents = ctx.get("agents", [])

    return {
        "active_servers": [s["name"] for s in servers if s["enabled"]],
        "disabled_servers": [s["name"] for s in servers if not s["enabled"]],
        "extra_servers": [s["name"] for s in servers if s.get("is_custom")],
        "active_agents": [a["name"] for a in agents if a["enabled"]],
        "disabled_agents": [a["name"] for a in agents if not a["enabled"]],
    }


def is_user_owned(rel_path: str, ctx: Mapping[str, Any]) -> bool:
    """Check if a file is user-owned (regen should skip it, prune never unlink it).

    User-owned entries are listed in ``scaffold.user_owned`` in config.yml —
    framework artifacts by catalog canonical name (``rules/facility``),
    convention-derived artifacts by their destination-derived name
    (``rules/facility-ops``, ``skills/orbit-check``, ``services/foo``). One
    rule for every artifact class: a directory-shaped entry owns every file
    beneath it, which is how a profile skill (owned as a whole directory)
    keeps its non-markdown files too. During init (empty list), nothing is
    user-owned so all files are written.

    The destination-derived names — this path's own, and every ancestor
    directory's — come from
    :func:`~osprey.cli.profile_conventions.ownership_name`, the same rule the
    build registers ownership under. Spelling the read differently from the
    write would not raise: it would quietly hand a user-owned artifact back to
    regen.

    Args:
        rel_path: Relative path from project root (e.g. ".claude/rules/safety.md")
        ctx: Template context. Must contain ``user_owned``.
    """
    user_owned = ctx.get("user_owned", [])
    if not user_owned:
        return False
    art = BuildArtifactCatalog.default().get_by_output(rel_path)
    if art is not None and art.canonical_name in user_owned:
        return True
    if ownership_name(rel_path, is_directory=False) in user_owned:
        return True
    return any(
        ownership_name(str(parent), is_directory=True) in user_owned
        for parent in PurePosixPath(rel_path).parents
    )


def select_agents(ctx: dict[str, Any], allowed_outputs: Collection[str]) -> None:
    """Narrow *ctx*'s helpers to the ones this render writes.

    ``agents`` keeps the helpers whose file is among *allowed_outputs*, and
    ``enabled_agents`` is recomputed from what is left. Before this step both
    hold every helper the registry enables, which for a login that states its
    own lists is wider than the login's selection; a template gated on
    ``enabled_agents`` must see the selection, or it renders for a helper the
    login does not have. An application's agent is no template output: the
    build copied its file, so it stays wherever the render carries it.

    Args:
        ctx: The render context, with ``agents`` resolved by the registry.
        allowed_outputs: The output paths of the render's artifact selection.
    """
    ctx["agents"] = [
        a
        for a in ctx["agents"]
        if f".claude/agents/{a['name']}.md" in allowed_outputs or a.get("app")
    ]
    ctx["enabled_agents"] = {a["name"] for a in ctx["agents"] if a["enabled"]}


def _installed_hooks(selected: list[str]) -> list[str]:
    """The hooks a render installs: the selection, then what its closure ships.

    A selected hook ships with every ``hooks/`` row it requires, transitively
    (the build catalog's closure). The short names of the rows that closure adds
    follow the selection, sorted. Invariant: a hook that ships is wired, and one
    that does not ship is not. A hook the configuration selects rather than the
    profile (the watchdog trigger, in the selection exactly when a watchdog is
    enabled — :func:`watchdog_hook_selection`) is part of ``selected`` and so of
    the closure: it ships and is wired by the same rule.

    Args:
        selected: The render's hook selection, in short-name form: the profile's
            ``hooks:`` list after :func:`watchdog_hook_selection`.
    """
    from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog

    prefix = "hooks/"
    closure = BuildArtifactCatalog.default().closure(prefix + name for name in selected)
    added = sorted(
        name[len(prefix) :]
        for name in closure
        if name.startswith(prefix) and name[len(prefix) :] not in selected
    )
    return [*selected, *added]


def _build_framework_hook_rules(
    selected_hooks: list[str],
    code_review_deadline_s: int | None = None,
) -> tuple[list[dict], list[dict]]:
    """Build HookRule dicts for standalone framework hooks.

    Resolves each selected hook name to its file path, parses frontmatter,
    and builds wiring entries for hooks that declare ``wiring: standalone``.

    Args:
        selected_hooks: The profile's selected hook names.
        code_review_deadline_s: The ``code-review`` rule's deadline, rendered as its
            timeout and its ``--deadline`` argument. ``None`` takes the default from
            the hook's frontmatter.

    Returns:
        ``(pre_rules, post_rules)`` — same dict shape as server hook rules.
    """
    from osprey.cli.templates.artifact_library import (
        hook_events,
        parse_hook_frontmatter,
        resolve_artifact,
    )

    pre_rules: list[tuple[int, dict]] = []  # (safety_layer, rule)
    post_rules: list[tuple[int, dict]] = []

    for hook_name in selected_hooks:
        try:
            hook_path = resolve_artifact("hooks", hook_name)
        except ValueError:
            continue

        meta = parse_hook_frontmatter(hook_path)
        if meta is None:
            continue

        command = f'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/{hook_path.name}"'
        timeout = meta["timeout"]
        if hook_name == _CODE_REVIEW_HOOK:
            timeout = timeout if code_review_deadline_s is None else code_review_deadline_s
            command = f"{command} --deadline {timeout}"

        rule = {
            "matcher": meta["tools"],
            "hooks": [
                {
                    "type": "command",
                    # Invoke via ``python3``, not bare ``python``: stock macOS and
                    # many Linux distros ship only ``python3``, so a bare ``python``
                    # hook command silently fails to launch (Claude Code logs and
                    # continues) — the entire PreToolUse/PostToolUse hook layer
                    # (approval, writes kill-switch, feedback capture) goes dark.
                    # settings.json.j2 rewrites this ``python3`` token to the
                    # project's resolved venv interpreter (``current_python_env``).
                    "command": command,
                    "timeout": timeout,
                }
            ],
        }

        # ``event:`` names one event or a comma-separated list; a hook that
        # handles both tool events gets one rule under each.
        events = hook_events(hook_path)
        if "PreToolUse" in events:
            pre_rules.append((meta["safety_layer"], rule))
        if "PostToolUse" in events:
            post_rules.append((meta["safety_layer"], copy.deepcopy(rule)))

    # Sort by safety_layer ascending (lower = outermost gate)
    pre_rules.sort(key=lambda x: x[0])
    post_rules.sort(key=lambda x: x[0])

    return [r for _, r in pre_rules], [r for _, r in post_rules]


#: The framework's own wiring for the session events, in render order: the
#: event, the rule's matcher (``None`` for a rule that gates on nothing) and
#: the hooks it runs, each as its profile-facing short name and timeout.
#:
#: Read against the profile's ``hooks:`` selection, so a hook the profile does
#: not select is wired to nothing. The manifest gate already keeps its script
#: out of ``.claude/hooks/``, and an entry naming a script that is not there is
#: a command that cannot run — silenced by the ``|| true`` every entry carries.
#:
#: The ``startup|resume|clear`` matcher on the turn reporter is the one framework
#: rule that gates on anything, and it has to. A SessionStart fires for four
#: sources and ``compact`` is not a turn edge: auto-compaction happens INSIDE a
#: running turn, so an idle report for it would tell the server the process is
#: between turns at the moment it is busiest, and a view flip would tear down a
#: turn in flight. Naming the three real starts is what keeps ``compact`` out;
#: the hook refuses a compact payload as well, for a settings.json someone
#: edited by hand.
_FRAMEWORK_EVENT_HOOKS: tuple[tuple[str, str | None, tuple[tuple[str, int], ...]], ...] = (
    (
        "SessionStart",
        None,
        (("config-drift", 5), ("panels-context", 5), ("control-context", 3)),
    ),
    ("SessionStart", "startup|resume|clear", (("turn-state", 3),)),
    (
        "UserPromptSubmit",
        None,
        (
            ("focus-validate", 2),
            ("workspace-delta", 3),
            ("control-context", 3),
            ("turn-state", 3),
            ("watchdog-trigger", 2),
        ),
    ),
    # The closing edge of a turn, reported by the same hook that reports the
    # opening one. `Stop` ends a turn that completed and `StopFailure` one that
    # errored out; both leave the process between turns, which is the only state
    # in which the web terminal may move the conversation to its other surface.
    # A CLI build that emits no `StopFailure` simply never runs that entry.
    # The approval hook closes the turn's unanswered asks on the same edge.
    ("Stop", None, (("turn-state", 3), ("approval", 5))),
    ("StopFailure", None, (("turn-state", 3), ("approval", 5))),
)


def _hook_output_path(short_name: str) -> str:
    """Where the build writes a framework hook, as its catalog row places it.

    Args:
        short_name: The profile-facing short name (``approval``, ``edit-guard``).

    Returns:
        The row's ``output_path``, relative to the project root.

    Raises:
        LookupError: The catalog has no ``hooks/<short_name>`` row.
    """
    name = f"hooks/{short_name}"
    artifact = BuildArtifactCatalog.default().get(name)
    if artifact is None:
        raise LookupError(f"the build catalog has no {name!r} row")
    return artifact.output_path


#: The hook that hands each prompt to the deployment's watchdogs. It follows the
#: ``watchdogs:`` block, not the profile's ``hooks:`` list (see
#: :func:`watchdog_hook_selection`).
WATCHDOG_TRIGGER_HOOK = "watchdog-trigger"
_WATCHDOG_TRIGGER_OUTPUT = _hook_output_path(WATCHDOG_TRIGGER_HOOK)

#: The hooks that stand between the agent and a control-system write: the kill
#: switch, the human gate and the per-channel limits. A deployment that arms
#: writes on an enabled server carrying one of these must select it — see
#: :func:`_lint_write_gates_are_selected`.
WRITE_GATE_HOOKS: frozenset[str] = frozenset({"approval", "writes-check", "limits"})

#: The hook script inside a wired command, however the command is spelled.
_HOOK_COMMAND_SCRIPT = re.compile(r"/\.claude/hooks/(?P<stem>[A-Za-z0-9_.-]+)\.py")

#: The short name of the hook that reviews a notebook's code before an edit lands.
_CODE_REVIEW_HOOK = "code-review"


def _hook_name_of_command(command: str) -> str | None:
    """The profile-facing short name of the hook a wired command runs.

    Args:
        command: A rendered or registry hook command.

    Returns:
        The short name (``approval``, ``writes-check``), or ``None`` for a
        command that names no hook script — a facility's own executable, say,
        which no selection describes and nothing here may drop.
    """
    from osprey.cli.templates.artifact_library import _hook_short_name

    match = _HOOK_COMMAND_SCRIPT.search(command)
    return _hook_short_name(match.group("stem")) if match else None


def watchdog_hook_selection(hooks: Iterable[str], watching: bool) -> list[str]:
    """A hook selection with the watchdog trigger in it exactly when a watchdog is enabled.

    The block decides, never the profile's ``hooks:`` list: a deployment that
    enabled a watchdog cannot leave its sessions unwatched by omitting the
    trigger, and one that enabled none renders no trigger by naming it.

    Args:
        hooks: The selection, in short-name form.
        watching: Whether the build has an enabled watchdog.

    Returns:
        The selection in its order, the trigger last when watching.
    """
    selection = [name for name in hooks if name != WATCHDOG_TRIGGER_HOOK]
    return [*selection, WATCHDOG_TRIGGER_HOOK] if watching else selection


#: The hook that gates a lifted ``Edit``. It follows
#: ``claude_code.permissions.remove_deny``, not the profile's ``hooks:`` list
#: (see :func:`edit_guard_hook_selection`).
EDIT_GUARD_HOOK = "edit-guard"
_EDIT_GUARD_OUTPUT = _hook_output_path(EDIT_GUARD_HOOK)

#: The tool whose lift the edit guard follows, as ``DENY_DEFAULTS`` spells it.
_EDIT_TOOL = "Edit"


def lifts_edit(config: Any) -> bool:
    """Whether a config's ``claude_code.permissions.remove_deny`` lifts ``Edit``.

    Membership is exact, as the render's own subtraction is
    (:func:`_rendered_deny_list`): the entry has to be the tool's bare name.
    A ``remove_deny`` that lifts ``Edit`` leaves no deny of it anywhere in the
    rendered floor, because the same subtraction runs over the profile's own
    ``deny``; the two never-filtered parts hold path-scoped and server entries
    only.

    Args:
        config: A ``config.yml``-shaped mapping, with the permissions under
            ``claude_code.permissions``. Anything else lifts nothing.
    """
    from osprey.cli.profile_conventions import permission_entries

    claude_code = config.get("claude_code") if isinstance(config, Mapping) else None
    permissions = claude_code.get("permissions") if isinstance(claude_code, Mapping) else None
    if not isinstance(permissions, Mapping):
        return False
    return _EDIT_TOOL in permission_entries(permissions.get("remove_deny"))


def edit_guard_hook_selection(hooks: Iterable[str], edit_lifted: bool) -> list[str]:
    """A hook selection with the edit guard in it exactly when ``Edit`` is lifted.

    The lift decides, never the profile's ``hooks:`` list: a deployment that
    lifts ``Edit`` cannot leave it ungated by omitting the guard, and one that
    keeps the deny renders no guard by naming it.

    Args:
        hooks: The selection, in short-name form.
        edit_lifted: Whether the render's ``remove_deny`` lifts ``Edit``
            (:func:`lifts_edit`).

    Returns:
        The selection in its order, the guard last when ``Edit`` is lifted.
    """
    selection = [name for name in hooks if name != EDIT_GUARD_HOOK]
    return [*selection, EDIT_GUARD_HOOK] if edit_lifted else selection


#: The hook that asks the person before the agent saves a note, and that holds
#: ``Write`` and ``NotebookEdit`` to their few targets. It follows the rendered
#: deny list, not the profile's ``hooks:`` list (see
#: :func:`memory_guard_hook_selection`).
MEMORY_GUARD_HOOK = "memory-guard"

#: The tool whose deny the memory guard follows, as the deny list spells it.
_WRITE_TOOL = "Write"


def memory_guard_hook_selection(hooks: Iterable[str], write_denied: bool) -> list[str]:
    """A hook selection with the memory guard in it whenever ``Write`` is not denied.

    The deny list decides, never the profile's ``hooks:`` list: a profile that
    leaves ``Write`` reachable cannot drop the guard that makes every note wait
    for the person's approval. A selected guard stays when ``Write`` is denied,
    because it also gates ``NotebookEdit``.

    Args:
        hooks: The selection, in short-name form.
        write_denied: Whether the rendered deny list holds ``Write``.

    Returns:
        The selection in its order, the guard last when it was added.
    """
    selection = list(hooks)
    if write_denied or MEMORY_GUARD_HOOK in selection:
        return selection
    return [*selection, MEMORY_GUARD_HOOK]


def _with_hook_outputs(allowed_outputs: set[str] | None, hooks: Iterable[str]) -> set[str] | None:
    """*allowed_outputs* widened by the files *hooks* ship, closure included.

    For the hooks the render adds to the selection on its own (the memory
    guard): they are absent from the manifest the outputs were resolved from, so
    their files and the rows they require would otherwise be filtered out.
    """
    hooks = list(hooks)
    if allowed_outputs is None or not hooks:
        return allowed_outputs
    catalog = BuildArtifactCatalog.default()
    shipped = {
        artifact.output_path
        for name in catalog.closure(f"hooks/{hook}" for hook in hooks)
        if (artifact := catalog.get(name)) is not None and not artifact.is_directory
    }
    return set(allowed_outputs) | shipped


def _build_framework_event_rules(selected_hooks: Iterable[str]) -> dict[str, list[dict]]:
    """The framework's session-event wiring, narrowed to the selected hooks.

    Args:
        selected_hooks: The profile's ``hooks:`` selection, in short-name form.

    Returns:
        Hook rules per event, in :data:`_FRAMEWORK_EVENT_HOOKS` order, in the
        same dict shape as the server and declared rules. An event whose every
        hook was deselected is absent rather than present and empty.
    """
    from osprey.cli.templates.artifact_library import resolve_artifact

    selection = set(selected_hooks)
    rules: dict[str, list[dict]] = {}
    for event, matcher, entries in _FRAMEWORK_EVENT_HOOKS:
        wired = []
        for name, timeout in entries:
            if name not in selection:
                continue
            try:
                script = resolve_artifact("hooks", name).name
            except ValueError:
                continue
            wired.append(
                {
                    "type": "command",
                    # Invoked through the `python3` token settings.json.j2
                    # rewrites to the project's resolved interpreter, exactly
                    # as the PreToolUse/PostToolUse rules are. The redirect and
                    # `|| true` keep a hook that cannot start from failing the
                    # session it was meant to inform.
                    "command": (
                        f'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/{script}" 2>/dev/null || true'
                    ),
                    "timeout": timeout,
                }
            )
        if not wired:
            continue
        rule: dict[str, Any] = {"hooks": wired}
        if matcher:
            rule["matcher"] = matcher
        rules.setdefault(event, []).append(rule)
    return rules


#: The command the approval hook's outcome rules run. No ``--budget``: nothing
#: is previewed after a call has run.
_APPROVAL_OUTCOME_COMMAND = f'python3 "$CLAUDE_PROJECT_DIR/{_hook_output_path("approval")}"'


def _approval_outcome_rules(wired_servers: Iterable[dict]) -> list[dict]:
    """One ``PostToolUse`` / ``PostToolUseFailure`` rule per approval matcher.

    The approval hook records an ask's answer from the events that follow it:
    the call ran (``approved``) or the turn ended without it (``denied``). The
    first needs the hook wired after the call, on every matcher it gates
    before it. Derived from the wired servers, so an unselected approval hook
    wires no outcome rule and a facility server carrying the approval hook
    gets one.

    Args:
        wired_servers: The servers as :func:`_servers_with_selected_hooks`
            narrowed them.

    Returns:
        Rules in the dict shape of the server rules, in server order.
    """
    rules: list[dict] = []
    for server in wired_servers:
        if not server.get("enabled"):
            continue
        rules.extend(
            {
                "matcher": rule["matcher"],
                "hooks": [{"type": "command", "command": _APPROVAL_OUTCOME_COMMAND, "timeout": 5}],
            }
            for rule in server.get("hooks_pre") or []
            if any(
                _hook_name_of_command(hook.get("command", "")) == "approval"
                for hook in rule.get("hooks") or []
            )
        )
    return rules


def _selected(command: str, selection: set[str]) -> bool:
    """Whether a wired command's hook is one this deployment installs.

    Args:
        command: The hook command as the registry spells it.
        selection: The profile's ``hooks:`` list.

    Returns:
        ``True`` when the command names a selected hook, and for a command that
        names no hook script at all — nothing in a selection describes it.
    """
    name = _hook_name_of_command(command)
    return name is None or name in selection


def _servers_with_selected_hooks(ctx: dict) -> list[dict]:
    """The resolved servers, carrying only the hooks this deployment installs.

    A server's registry ``hooks_pre``/``hooks_post`` say which hooks guard its
    tools; the profile's ``hooks:`` list says which hooks this deployment
    installs. Both have to agree for an entry to be a gate rather than a command
    pointing at a script that is not on disk: enablement alone would let a
    profile drop the approval hook and still render a settings.json that claims
    to prompt.

    A copy rather than an edit in place, because the narrowing is about WIRING
    and only the wiring may read it. ``hook_config.json`` derives its write-tool
    list from the same ``hooks_pre`` rules, and that list is a statement about
    the tools — read at run time by the audit middleware's read-only clamp,
    which is there whether or not the writes-check hook is. Narrowing it would
    hand a read-only deployment a safety file that names no write tool at all.

    A rule left with no hooks is dropped whole; a command naming no hook script
    is kept, because no selection describes it.

    Args:
        ctx: The render context, read for ``servers`` and ``selected_hooks``.

    Returns:
        One dict per server, in the same order, each a shallow copy whose hook
        rules are narrowed to the selection.
    """
    selection = set(ctx.get("selected_hooks") or [])
    wired: list[dict] = []
    for server in ctx.get("servers") or []:
        narrowed = dict(server)
        for key in ("hooks_pre", "hooks_post"):
            kept_rules = []
            for rule in server.get(key) or []:
                kept = [hook for hook in rule["hooks"] if _selected(hook["command"], selection)]
                if kept:
                    kept_rules.append({**rule, "hooks": kept})
            narrowed[key] = kept_rules
        wired.append(narrowed)
    return wired


#: The executor tools whose approval prompt reviews the code ahead of the ask.
_REVIEWED_EXECUTE_TOOLS: tuple[str, ...] = ("execute", "execute_file")

#: The template the executor server and its ``extends`` clones come from.
_EXECUTOR_TEMPLATE = "python"

#: The approval hook's ``--budget N`` argument, as the registry spells it.
_BUDGET_FLAG = re.compile(r"--budget (\d+)")


def _with_review_budget(hook: dict, deadline_s: int) -> dict:
    """*hook* given *deadline_s* more seconds, in its ``timeout`` and its ``--budget`` alike."""
    timeout = int(hook.get("timeout") or 0) + deadline_s
    command = str(hook.get("command") or "")
    if _BUDGET_FLAG.search(command):
        command = _BUDGET_FLAG.sub(f"--budget {timeout}", command, count=1)
    else:
        command = f"{command} --budget {timeout}"
    return {**hook, "command": command, "timeout": timeout}


def _extend_execute_approval_budget(wired_servers: list[dict], deadline_s: int | None) -> None:
    """Give the approval entry on the reviewed executor tools the review's deadline too.

    The approval hook reviews the code of an ``execute`` or ``execute_file`` ask before it
    puts the call to the operator, in the time its ``--budget`` leaves after the prompt's own
    needs. So on those two rules the entry's budget and timeout grow by the deadline the
    ``code-review`` rule renders, whether or not the review is on, for the reason that rule
    renders its deadline regardless: a deployment that turns the review on in ``config.yml``
    reaches its next call with the time it needs, and a hook with the review off spends none
    of it. ``None`` leaves every rule as the registry wrote it.

    Edits the rule dicts in place: they are the copies :func:`_servers_with_selected_hooks`
    made, never the resolved servers.

    Args:
        wired_servers: The servers as :func:`_servers_with_selected_hooks` returns them.
        deadline_s: The ``code_review_deadline_s`` of the render context.
    """
    if deadline_s is None:
        return
    for server in wired_servers:
        if (server.get("extends_of") or server.get("name")) != _EXECUTOR_TEMPLATE:
            continue
        reviewed = {f"mcp__{server['name']}__{tool}" for tool in _REVIEWED_EXECUTE_TOOLS}
        for rule in server.get("hooks_pre") or []:
            if rule.get("matcher") not in reviewed:
                continue
            rule["hooks"] = [
                _with_review_budget(hook, deadline_s)
                if _hook_name_of_command(hook.get("command", "")) == "approval"
                else hook
                for hook in rule["hooks"]
            ]


def _lint_write_gates_are_selected(ctx: dict, control_system: dict) -> None:
    """Refuse a render whose write gates are not installed.

    On an arming tier (``asked`` or ``allowed``), every hook in
    :data:`WRITE_GATE_HOOKS` that an enabled server attaches to its write tools must be in the profile's
    selection. Unselected, the script is not installed and the entry that names
    it decides nothing — so the render would promise a gate the deployment does
    not have.

    On a ``never`` tier the static deny covers the write-only tools — the
    framework write matchers and every facility write tool — but not the ones
    refused per call: read/write-mixed tools and ``control_system.write_tools``
    entries. Those are refused only by the writes-check hook, so a ``never``
    render that has any of them must select it, or its writes would run
    ungated.

    Args:
        ctx: The render context, read for ``servers``, ``selected_hooks``,
            and ``mixed_read_write_tools``.
        control_system: The rendered ``control_system:`` section, whose tier
            (``control_system.writes``) decides which gates are required.

    Raises:
        BuildProfileError: Naming each unselected gate and what it was meant
            to guard.
    """
    from osprey_connectors.types import tier_allows, tier_writes

    selection = set(ctx.get("selected_hooks") or [])

    if not tier_allows(control_system):
        if "writes-check" in selection:
            return
        guarded: list[str] = []
        if control_system.get("write_tools"):
            guarded.append("the `control_system.write_tools` entries")
        if ctx.get("mixed_read_write_tools"):
            guarded.append("the read/write tools " + ", ".join(ctx["mixed_read_write_tools"]))
        if not guarded:
            return
        raise BuildProfileError(
            "This deployment pins writes off (`control_system.writes: never`), and the "
            "'writes-check' hook that refuses these tools' writes per call is not in the "
            "profile's `hooks:` list:\n  "
            + "\n  ".join(guarded)
            + "\nAdd `writes-check` to `hooks:`."
        )

    missing: list[tuple[str, str]] = []
    for server in ctx.get("servers") or []:
        if not server.get("enabled"):
            continue
        for rule in server.get("hooks_pre") or []:
            for hook in rule["hooks"]:
                name = _hook_name_of_command(hook["command"])
                if name in WRITE_GATE_HOOKS and name not in selection:
                    pair = (name, server["name"])
                    if pair not in missing:
                        missing.append(pair)
    if not missing:
        return
    raise BuildProfileError(
        f"This deployment allows writes (`control_system.writes: "
        f"{tier_writes(control_system)}`), and these write gates are not installed:\n  "
        + "\n  ".join(
            f"the {name!r} hook guards the {server!r} server's write tools but is not in "
            f"the profile's `hooks:` list"
            for name, server in sorted(missing)
        )
        + "\nAdd them to `hooks:`, or pin writes off (`control_system.writes: never`)."
    )


#: Claude Code hook events a profile may declare wiring for. The seven events
#: ``settings.json.j2`` always emits a key for come first; the rest are keys the
#: template adds only when something declares them.
CLAUDE_CODE_HOOK_EVENTS: tuple[str, ...] = (
    "PreToolUse",
    "PostToolUse",
    "PostToolUseFailure",
    "UserPromptSubmit",
    "SessionStart",
    "Stop",
    "StopFailure",
    "SessionEnd",
    "SubagentStop",
    "Notification",
    "PreCompact",
)

#: Events the framework has wiring of its own for, so declared entries are
#: appended to an array the template emits regardless — even when the profile's
#: selection left the framework's own entries out of it. Everything else in
#: :data:`CLAUDE_CODE_HOOK_EVENTS` becomes a new key when declared.
FRAMEWORK_WIRED_EVENTS: frozenset[str] = frozenset(
    {
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
        "UserPromptSubmit",
        "SessionStart",
        "Stop",
        "StopFailure",
    }
)

#: Claude Code's own default hook timeout, in seconds. A declaration that says
#: nothing about timeouts gets Claude Code's behavior rather than a shorter
#: OSPREY-invented one that would kill a slow facility hook mid-flight.
_DECLARED_HOOK_TIMEOUT = 60

# The matcher names a server by the name it is registered under in
# `osprey.registry.mcp.FRAMEWORK_SERVERS` — the control system is `controls`,
# whatever protocol its connector speaks.
_DECLARED_HOOK_EXAMPLE = (
    "  config:\n"
    "    claude_code.hooks.PreToolUse:\n"
    "      - hook: facility_guard.py\n"
    '        matcher: "mcp__controls__.*"\n'
    "    claude_code.hooks.SessionStart:\n"
    "      - facility_banner.py"
)


@lru_cache(maxsize=1)
def _hooks_dir() -> str:
    """The repo path of the profile's hook directory, as the layout declares it."""
    return repo_layout.entry("hooks").path


def _framework_hook_filenames() -> frozenset[str]:
    """Filenames of the built-in hook library, whose wiring the framework owns."""
    from osprey.cli.templates.artifact_library import list_artifacts, resolve_artifact

    return frozenset(resolve_artifact("hooks", name).name for name in list_artifacts("hooks"))


def _declared_hook_filename(ref: str, event: str) -> str:
    """Validate one declared hook reference and return the bare filename.

    A declaration names a file the profile ships through its ``agent/hooks/`` channel,
    so the only two accepted spellings are the filename itself
    (``facility_guard.py``) and the channel-qualified form the exclusion and
    ownership vocabularies already use (``hooks/facility_guard.py``). Anything
    that could address a file elsewhere — an absolute path, a ``..`` traversal,
    another channel's prefix — is refused rather than normalized, because the
    wiring it would emit points at ``.claude/hooks/<name>`` either way and the
    mismatch would only surface as a hook that never fires.
    """
    text = str(ref).strip()
    if not text:
        raise BuildProfileError(
            f"claude_code.hooks.{event} contains an empty hook reference. Name the "
            f"file the profile ships in its {_hooks_dir()}/ directory, e.g.:\n"
            f"{_DECLARED_HOOK_EXAMPLE}"
        )

    def _refuse(reason: str) -> BuildProfileError:
        return BuildProfileError(
            f"claude_code.hooks.{event} declares {text!r}: {reason}. A declaration may "
            f"only name a hook the profile ships through its {_hooks_dir()}/ channel, as "
            "'facility_guard.py' or 'hooks/facility_guard.py'."
        )

    if text.startswith(("/", "~")) or PurePosixPath(text).is_absolute():
        raise _refuse("absolute paths are not accepted")
    if "\\" in text:
        raise _refuse("backslashes are not accepted")
    parts = PurePosixPath(text).parts
    if ".." in parts:
        raise _refuse("'..' traversals are not accepted")
    if len(parts) == 2 and parts[0] == "hooks":
        name = parts[1]
    elif len(parts) == 1:
        name = parts[0]
    else:
        raise _refuse("it is not a hook filename")
    if name in (".", ""):
        raise _refuse("it is not a hook filename")
    return name


def _build_declared_hook_rules(config: dict, project_dir: Path) -> dict[str, list[dict]]:
    """Resolve the profile's declared custom-hook wiring into settings.json rules.

    Shipping a hook through the ``agent/hooks/`` channel copies it into
    ``.claude/hooks/``; it does not make Claude Code run it. ``claude_code.hooks``
    is the declaration that does — a config key, so it resolves through the same
    pipeline as ``claude_code.servers`` and ``claude_code.permissions``: render
    deltas can override it and the resolved profile is the single source. It is
    read back from the built project's ``config.yml``, which is why every
    ``osprey build`` re-derives the wiring instead of finding it frozen in the
    render.

    The wiring is strictly additive. Nothing here can remove or alter a
    framework entry: the template appends these rules to arrays it has already
    filled, and a declaration naming a built-in hook file is refused outright so
    the framework stays the only writer of its own wiring. Claude Code runs
    every entry whose matcher fits, so a declared hook adds a gate and can never
    relax one — array position is a property of the document, not a precedence.

    Args:
        config: The built project's parsed ``config.yml``.
        project_dir: Project root, used to confirm the declared script is
            actually on disk where the emitted command will look for it.

    Returns:
        Event name → list of settings.json hook rules, in declaration order.

    Raises:
        BuildProfileError: On a malformed declaration, an unknown event name, an
            unsafe or reserved path, a hook the resolved profile does not ship
            (an excluded one included), or a built-in hook the framework wires.
    """
    declared = (config.get("claude_code") or {}).get("hooks")
    if not declared:
        return {}
    if not isinstance(declared, dict):
        raise BuildProfileError(
            "claude_code.hooks must map a Claude Code hook event to a list of hook "
            f"declarations, got {type(declared).__name__}. For example:\n"
            f"{_DECLARED_HOOK_EXAMPLE}"
        )

    shipped = {
        name[len("hooks/") :]
        for name in config.get("scaffold", {}).get("user_owned", [])
        if isinstance(name, str) and name.startswith("hooks/")
    }
    framework_hooks = _framework_hook_filenames()

    rules: dict[str, list[dict]] = {}
    for event, entries in declared.items():
        if event not in CLAUDE_CODE_HOOK_EVENTS:
            raise BuildProfileError(
                f"claude_code.hooks declares unknown hook event {event!r}. Valid "
                f"Claude Code events: {', '.join(CLAUDE_CODE_HOOK_EVENTS)}."
            )
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise BuildProfileError(
                f"claude_code.hooks.{event} must be a list of hook declarations, got "
                f"{type(entries).__name__}. For example:\n{_DECLARED_HOOK_EXAMPLE}"
            )

        for raw_entry in entries:
            entry = _declared_hook_entry(raw_entry, event)
            name = _declared_hook_filename(entry["hook"], event)
            _vet_declared_hook(name, event, project_dir, shipped, framework_hooks)
            rules.setdefault(event, []).append(_declared_hook_rule(entry, event, name))

    return rules


def _declared_hook_entry(entry: Any, event: str) -> dict:
    """Normalize and shape-check one ``claude_code.hooks.<event>`` entry.

    A declaration may be spelled as a bare hook filename or as a mapping
    carrying one; everything downstream reads the mapping, so the two spellings
    are collapsed here rather than at each reader.

    Raises:
        BuildProfileError: If the entry is neither spelling, carries a key the
            declaration does not accept, or omits ``hook``.
    """
    if isinstance(entry, str):
        entry = {"hook": entry}
    if not isinstance(entry, dict):
        raise BuildProfileError(
            f"claude_code.hooks.{event} entries must be a hook filename or a "
            f"mapping with a 'hook' key, got {type(entry).__name__}. For "
            f"example:\n{_DECLARED_HOOK_EXAMPLE}"
        )
    unknown = set(entry) - {"hook", "matcher", "timeout"}
    if unknown:
        raise BuildProfileError(
            f"claude_code.hooks.{event} entry has unknown key(s): "
            f"{', '.join(sorted(unknown))}. Accepted keys: hook, matcher, timeout."
        )
    if "hook" not in entry:
        raise BuildProfileError(
            f"claude_code.hooks.{event} entry is missing the required 'hook' "
            f"key. For example:\n{_DECLARED_HOOK_EXAMPLE}"
        )
    return entry


def _vet_declared_hook(
    name: str,
    event: str,
    project_dir: Path,
    shipped: set[str],
    framework_hooks: frozenset[str],
) -> None:
    """Refuse a hook filename a profile may not wire — all four ways it can fail.

    Together these are what keeps the declaration additive: a reserved path and
    a built-in hook both belong to the framework, and a name the profile does
    not ship (or that never reached the project) would wire a command at a path
    with nothing behind it.

    Args:
        name: The declared hook's filename, already resolved to a bare name.
        event: The Claude Code event it was declared under, for the message.
        project_dir: Project root — the emitted command's script must be there.
        shipped: Hook filenames the resolved profile ships.
        framework_hooks: Filenames the framework wires from ``hooks:`` itself.

    Raises:
        BuildProfileError: On a reserved destination, a built-in hook, a hook
            the resolved profile does not ship, or one absent from the project.
    """
    # The EXACT reservations only. `reserved_path_channel` additionally reserves
    # every convention destination prefix — including `.claude/hooks/` itself,
    # which is precisely where a declared hook is supposed to live.
    from osprey.cli.profile_conventions import RESERVED_PATH_CHANNELS as reserved

    destination = f".claude/hooks/{name}"
    owner = reserved.get(destination)
    if owner is not None:
        raise BuildProfileError(
            f"claude_code.hooks.{event} declares {name!r}, but {destination} "
            f"is owned by {owner}. It is not a hook a profile wires."
        )
    if name in framework_hooks:
        raise BuildProfileError(
            f"claude_code.hooks.{event} declares {name!r}, which is a built-in "
            "OSPREY hook. The framework wires its own hooks from the profile's "
            "`hooks:` selection — declaring one here would invoke it twice. "
            "Select or unselect it through `hooks:` instead."
        )
    if name not in shipped:
        raise BuildProfileError(
            f"claude_code.hooks.{event} declares {name!r}, which the resolved "
            f"profile does not ship. Either add it to the profile's {_hooks_dir()}/ "
            f"directory, or — if a render excludes 'hooks/{name}' — unwire it "
            "in that same delta by adding this line to the render's `config:`:"
            f"\n    claude_code.hooks.{event}: null\n"
            "Use `null`, not `[]`: render lists merge additively with the "
            "profile's, so an empty list adds nothing and leaves the wiring in "
            "place. `claude_code.hooks: {}` unwires every event at once."
        )
    if not (project_dir / ".claude" / "hooks" / name).is_file():
        raise BuildProfileError(
            f"claude_code.hooks.{event} declares {name!r}, but "
            f"{destination} is not present in the project. Wiring a script "
            "that is not there would fail silently at session start."
        )


def _declared_hook_rule(entry: dict, event: str, name: str) -> dict:
    """The settings.json hook rule one vetted declaration renders to.

    Args:
        entry: The normalized declaration (:func:`_declared_hook_entry`).
        event: The event it was declared under.
        name: Its hook filename, already vetted by :func:`_vet_declared_hook`.

    Returns:
        One rule, ready to append to the event's array.

    Raises:
        BuildProfileError: On a non-positive or non-integer ``timeout``, or a
            non-string ``matcher``.
    """
    timeout = entry.get("timeout", _DECLARED_HOOK_TIMEOUT)
    if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
        raise BuildProfileError(
            f"claude_code.hooks.{event} entry for {name!r} has timeout="
            f"{timeout!r}; it must be a positive whole number of seconds."
        )
    matcher = entry.get("matcher")
    if matcher is not None and not isinstance(matcher, str):
        raise BuildProfileError(
            f"claude_code.hooks.{event} entry for {name!r} has a non-string "
            f"matcher ({type(matcher).__name__})."
        )
    if matcher is None and event in ("PreToolUse", "PostToolUse"):
        # These two events are always rendered with a matcher; "*" is the
        # match-everything spelling, so an undeclared matcher keeps the
        # entry's meaning ("on every tool call") explicit in the output.
        matcher = "*"

    return {
        "matcher": matcher or "",
        "hooks": [
            {
                "type": "command",
                # ``python3`` for the same reason the framework rules use it, and
                # rewritten to the project interpreter by the same
                # settings.json.j2 filter. Deliberately no ``|| true``: a
                # facility gate that swallows its own non-zero exit would stop
                # being a gate.
                "command": (f'python3 "$CLAUDE_PROJECT_DIR/.claude/hooks/{name}"'),
                "timeout": timeout,
            }
        ],
    }


def _rendered_deny_list(ctx: dict) -> list[str]:
    """Reproduce the ``permissions.deny`` array ``settings.json.j2`` will render.

    Mirrors the template's own three-part construction exactly:

    1. the ``deny_defaults`` floor (the hoisted
       :data:`~osprey.agent_runner.tool_names.DENY_DEFAULTS` constant), minus
       anything a facility lists under ``permissions.remove_deny``;
    2. the profile-authored ``permissions.deny`` entries, minus ``remove_deny``
       as well — a profile may subtract what a profile added;
    3. the ``killswitch_deny`` entries, appended and NEVER filtered;
    4. the ``store_deny`` entries, appended last and NEVER filtered (an entry an
       earlier part already renders is not rendered twice).

    Parts 3 and 4 are why the split exists: the ``never``-tier kill switch writes its
    matchers into their own context key, so no ``remove_deny`` a profile authors
    can lift a deny the kill switch imposed.

    Reproduced in Python from the same context keys the template reads — never
    regex-parsed out of the rendered JSON — so the lint and the template share
    one source and cannot silently drift.

    A context that is missing ``deny_defaults`` yields an empty floor here, which
    is exactly the silent-empty-deny hazard :func:`_lint_write_tools_are_gated`
    guards against.

    Args:
        ctx: The render context, read for ``deny_defaults``,
            ``facility_permissions``, ``killswitch_deny`` and ``store_deny``.

    Returns:
        The deny entries, in render order.
    """
    facility = ctx.get("facility_permissions") or {}
    remove_deny = facility.get("remove_deny", []) or []
    deny = [d for d in (ctx.get("deny_defaults") or []) if d not in remove_deny]
    deny.extend(d for d in (facility.get("deny", []) or []) if d not in remove_deny)
    deny.extend(ctx.get("killswitch_deny") or [])
    for d in ctx.get("store_deny") or []:
        if d not in deny:
            deny.append(d)
    return deny


#: Provenance tags for the ``PreToolUse`` matchers the lint reads.
#:
#: ``framework`` rules come from OSPREY's own wiring — a selected framework hook
#: (``fw_pre_rules``) or an enabled server's registry ``hooks_pre`` — so the
#: build knows which script runs and that it emits an explicit
#: ``permissionDecision``. ``profile`` rules are whatever the profile declared
#: under ``claude_code.hooks.PreToolUse``: vetted to exist and to be wired
#: correctly, but never inspected for what they decide.
_MATCHER_FRAMEWORK = "framework"
_MATCHER_PROFILE = "profile"


def _pretooluse_matchers(ctx: dict, fw_pre_rules: list[dict]) -> list[tuple[str, str]]:
    """Every ``PreToolUse`` matcher ``settings.json.j2`` will render, with provenance.

    Concatenates the same three sources the template does, in the same spirit:
    the framework hook rules (``fw_pre_rules``, e.g. the memory-guard hook), each
    enabled server's ``hooks_pre`` rules, and the profile's declared
    ``PreToolUse`` wiring. Every rule is a plain dict carrying a ``"matcher"``
    key, so access is uniform.

    A rule that runs nothing but the ``code-review`` hook is left out, whatever its
    source: that hook allows the edit whenever review is off, so its ``NotebookEdit``
    matcher is not a gate.

    Each matcher is paired with where it came from — :data:`_MATCHER_FRAMEWORK`
    for the first two sources, :data:`_MATCHER_PROFILE` for the third — because
    the lint treats the two differently: see
    :func:`_lint_write_tools_are_gated`.

    Args:
        ctx: The render context, read for ``servers`` and ``declared_hooks``.
        fw_pre_rules: The framework PreToolUse rules just computed by
            :func:`_build_framework_hook_rules`.

    Returns:
        ``(matcher, provenance)`` pairs, in render order.
    """
    matchers = _gating_matchers(fw_pre_rules, _MATCHER_FRAMEWORK)
    # The narrowed list, when the render has one: what settings.json wires is
    # what gates a tool, and a rule whose hook the profile leaves out is not a
    # gate. Falls back to the unnarrowed servers for a caller that has none.
    for srv in ctx.get("wired_servers") or ctx.get("servers", []) or []:
        if srv.get("enabled"):
            matchers.extend(_gating_matchers(srv.get("hooks_pre"), _MATCHER_FRAMEWORK))
    declared = ctx.get("declared_hooks") or {}
    matchers.extend(_gating_matchers(declared.get("PreToolUse"), _MATCHER_PROFILE))
    return matchers


def _gating_matchers(rules: list[dict] | None, provenance: str) -> list[tuple[str, str]]:
    """Pair each rule's matcher with *provenance*, leaving out a ``code-review``-only rule."""
    return [
        (rule.get("matcher", ""), provenance)
        for rule in (rules or [])
        if not _runs_only_code_review(rule)
    ]


def _runs_only_code_review(rule: dict) -> bool:
    """Whether every hook a ``PreToolUse`` rule runs is the ``code-review`` hook."""
    hooks = rule.get("hooks") or []
    return bool(hooks) and all(
        _hook_name_of_command(hook.get("command", "")) == _CODE_REVIEW_HOOK for hook in hooks
    )


#: Characters whose presence makes Claude Code read a hook matcher as a regular
#: expression rather than an exact tool name. Kept as a set so
#: :func:`_matcher_covers` can decide per matcher which mode applies, the same
#: way Claude Code does.
_REGEX_METACHARACTERS = frozenset(r".^$*+?{}[]()|\\")

#: Matcher spellings that gate every tool. Claude Code accepts the literal
#: ``"*"``, an empty string, and an omitted ``matcher`` key as "all tools";
#: ``".*"`` reaches the same place through the regex path.
_MATCH_ALL_MATCHERS = frozenset({"*", ".*", ""})


def _matcher_covers(matcher: str | None, tool: str) -> bool:
    """Whether one ``PreToolUse`` matcher gates ``tool``.

    Mirrors how Claude Code itself resolves a hook matcher, because a lint that
    read them more narrowly would refuse builds whose hooks genuinely do gate the
    tool. Recognised, in this order:

    * **Match-all** — the literal ``"*"``, the regex ``".*"``, an empty string,
      or ``None`` (an omitted ``matcher`` key). All four run the hook on every
      tool call, so all four cover every tool.
    * **Regex** — any matcher containing a regex metacharacter
      (:data:`_REGEX_METACHARACTERS`) is compiled and matched **unanchored**,
      the way Claude Code matches it. So ``"Write.*"``, ``"^(Write|Edit)$"`` and
      ``"Write|NotebookEdit"`` (the memory-guard hook's own matcher)
      all cover ``Write``, and ``"Edit.*"`` also covers ``NotebookEdit`` —
      unanchored is what Claude Code does, so it is what this reports.
    * **Exact alternation** — otherwise, and as the fallback when a matcher
      containing metacharacters is not a compilable regex, the matcher is split
      on ``|`` and each alternative compared for equality.

    An author who wants a matcher this lint will read as covering a tool can
    therefore spell it as the bare tool name, as a ``|`` alternation, or as any
    regex that matches the name.

    Args:
        matcher: The matcher string (``None`` for an omitted ``matcher`` key).
        tool: The tool name to test for.

    Returns:
        ``True`` when ``tool`` is gated by this matcher.
    """
    if matcher is None:
        return True
    matcher = matcher.strip()
    if matcher in _MATCH_ALL_MATCHERS:
        return True
    if any(char in _REGEX_METACHARACTERS for char in matcher):
        try:
            if re.search(matcher, tool):
                return True
        except re.error:
            pass  # Not a compilable regex; fall through to exact alternation.
    return tool in [part.strip() for part in matcher.split("|")]


def _lint_write_tools_are_gated(ctx: dict, fw_pre_rules: list[dict]) -> None:
    """Refuse to build a profile that can write with no gate.

    Every write-capable built-in (:data:`WRITE_CAPABLE_BUILTINS`) must be
    gated in one of two ways: hard-denied in the rendered ``permissions.deny``
    floor, OR matched by a ``PreToolUse`` hook rule. Either is accepted, and the
    distinction is load-bearing: Claude Code resolves permissions ``deny`` > ``ask``
    > ``allow``, so a hook ``allow`` can never override a ``deny``. Denying
    ``Write``/``NotebookEdit`` outright would therefore permanently block
    legitimate memory writes (Write to the Claude memory files) and artifact
    notebook edits (NotebookEdit to the agent-data tree). The
    memory-guard ``PreToolUse`` rule is what legitimately gates them instead —
    allowing the good paths and denying the rest — so the lint takes a matcher as
    sufficient. ``Bash``, ``Edit``, ``Monitor`` and ``EnterWorktree`` have no such
    legitimate path and are gated by
    :data:`~osprey.agent_runner.tool_names.DENY_DEFAULTS`; the lint is what
    makes removing them from that floor via
    ``claude_code.permissions.remove_deny`` a build failure rather than a silent
    widening. ``Edit`` is the one of the four a profile can lift with nothing of
    its own: the lift selects the edit-guard hook
    (:func:`edit_guard_hook_selection`), whose ``Edit`` matcher is a framework
    rule and so gates it here. The ``code-review`` rule matches ``NotebookEdit`` and does not count:
    with review off its hook allows every edit, and :func:`_pretooluse_matchers`
    leaves it out.

    An empty rendered deny floor is itself the hazard this guards against: a
    context missing ``deny_defaults`` renders an EMPTY ``permissions.deny`` array
    silently (a settings.json that looks whole but denies nothing). With an empty
    floor, a write-capable tool passes only if a ``PreToolUse`` rule still gates
    it; if none does, the build is refused rather than shipping an ungated writer.

    **What a matcher does and does not prove.** The lint checks that a covering
    rule EXISTS; it cannot check that the hook behind it ever refuses anything.
    A ``PreToolUse`` hook that exits 0 without emitting a ``permissionDecision``
    falls through to the normal permission flow — i.e. it allows — and one that
    exits non-zero (or fails to launch) is a non-blocking error that also lets
    the call proceed. The framework hooks OSPREY wires emit an explicit
    ``permissionDecision``, so a :data:`_MATCHER_FRAMEWORK` matcher is a real
    gate. A matcher the profile itself declares under
    ``claude_code.hooks.PreToolUse`` is not inspected at all, so it satisfies the
    lint while proving only that a script runs — which is why a tool gated by
    nothing but a profile-declared matcher is allowed through with a build-time
    warning rather than silently. (Refusing outright was considered and rejected:
    no framework hook matches ``Bash``, and ``deny`` outranks ``allow``, so
    refusing would make a facility-gated shell unbuildable by any means rather
    than merely loud. No framework hook can: a shell writes any file by other
    means than a path a guard could read, so a path guard on it would vouch for
    what it cannot hold.)

    Args:
        ctx: The render context, carrying the rendered deny floor
            (``deny_defaults`` + ``facility_permissions``) and the PreToolUse
            sources (``servers``, ``declared_hooks``).
        fw_pre_rules: The framework PreToolUse rules just computed for this
            render, before they are written into ``ctx``.

    **A lifted shell on an arming tier is refused outright (PR-12).**
    When ``ctx["writes_tier"]`` is ``asked`` or ``allowed`` and ``remove_deny``
    lifts a tool in :data:`~osprey.agent_runner.tool_names.SHELL_TOOLS`, the
    build fails whatever hook the profile declares, naming the word: on those
    tiers a shell is an arming path —
    it can flip the write switch, call a connector or fire a dispatcher job
    without passing any write gate. On a ``never`` render (or
    a create-path context that carries no tier yet — the build re-renders
    through :func:`build_claude_code_context`, which settles it) the lift keeps
    the declared-gate warning above.

    It also carries one guard that is not about the built-ins at all: the
    deployment-edit guards read the setup tool's deny from the profile and not
    from this floor, so the two must not swap roles (see the check itself,
    below). It lives here because this is the build's one lint that already
    holds the rendered floor in its hand.

    Raises:
        BuildProfileError: Naming the first write-capable built-in that is
            neither hard-denied nor matched by any ``PreToolUse`` rule — or
            reporting that the setup tool has moved into
            :data:`~osprey.agent_runner.tool_names.DENY_DEFAULTS`, where the
            deployment-edit guards cannot see it.
    """
    # The setup tool is the host's deployment-edit door, and every guard that
    # counts that door (the roster's tier and shared-card guards, the shared
    # render lint, the person layer's setup door) reads it from the PROFILE's
    # own deny/remove_deny through profile_conventions.is_setup_patch_capable —
    # none of them sees this floor. That parity holds only while the setup
    # tool is denied by profiles and not by DENY_DEFAULTS: moving the deny down
    # into the floor would leave every render reading as holding the door
    # while its settings.json denies the tool, so the guards would refuse
    # shared logins and default tiers that hold nothing. Checked here rather
    # than trusted: this is the one place that knows the floor's contents at
    # build time.
    if any(fnmatchcase(SETUP_PATCH_TOOL, entry) for entry in DENY_DEFAULTS):
        raise BuildProfileError(
            f"{SETUP_PATCH_TOOL!r} is denied by the DENY_DEFAULTS floor, which the "
            "deployment-edit guards do not read: every render would count as "
            "holding the setup door while the tool is in fact denied. Keep the "
            "deny in the presets (claude_code.permissions.deny), or teach "
            "profile_conventions.is_setup_patch_capable about the floor."
        )

    from osprey_connectors.types import tier_allows

    deny = _rendered_deny_list(ctx)
    matchers = _pretooluse_matchers(ctx, fw_pre_rules)
    remove_deny = (ctx.get("facility_permissions") or {}).get("remove_deny", []) or []
    tier = ctx.get("writes_tier")
    for tool in WRITE_CAPABLE_BUILTINS:
        if tool in deny:
            continue
        if tool in SHELL_TOOLS and tool in remove_deny and tier_allows({"writes": tier}):
            render = ctx.get("project_name") or "this render"
            raise BuildProfileError(
                f"Render {render!r} has tier control_system.writes: {tier} and its "
                f"claude_code.permissions.remove_deny lifts {tool!r}. On an "
                f"{tier!r} tier a shell is an arming path: it reaches the write "
                "switch, the connectors and the dispatcher wire around every "
                "write gate, and no PreToolUse hook the build can vouch for "
                f"gates it. Drop {tool!r} from remove_deny, or lift it only on a "
                "tier whose control_system.writes is 'never'."
            )
        covering = [(m, src) for m, src in matchers if _matcher_covers(m, tool)]
        if covering:
            if all(src == _MATCHER_PROFILE for _, src in covering):
                logger.warning(
                    "%s is not in permissions.deny and is gated only by a "
                    "PreToolUse matcher this profile declares itself (%s). The "
                    "build checks that the rule exists, not that the hook "
                    "refuses anything — a hook that exits without a "
                    "permissionDecision allows the call. Verify that hook denies "
                    "what it is there to deny.",
                    tool,
                    ", ".join(repr(m) for m, _ in covering),
                )
            continue
        floor_note = (
            " The rendered permissions.deny floor is empty, so nothing is denied "
            "at the permission layer — check that deny_defaults reached the render "
            "context."
            if not deny
            else ""
        )
        raise BuildProfileError(
            f"The generated profile would ship able to run {tool!r} with no gate: "
            f"{tool!r} is neither in permissions.deny nor matched by any PreToolUse "
            "hook rule. A profile must not be able to write with no gate. "
            "Wire the memory-guard hook (its 'Write|NotebookEdit' matcher gates "
            f"Write and NotebookEdit), or add {tool!r} to "
            "permissions.deny — if it is missing because "
            f"claude_code.permissions.remove_deny lists {tool!r}, drop that entry. "
            "A PreToolUse matcher satisfies this check by existing; the build "
            "cannot tell whether the hook behind it refuses anything, so a hook "
            "used as the gate must emit an explicit permissionDecision of 'deny' "
            f"(exiting 0 with no output allows the call).{floor_note}"
        )


def _app_agent_files(ctx: Mapping[str, Any]) -> set[str]:
    """The render-relative files of the application agents in *ctx*."""
    return {f".claude/agents/{a['name']}.md" for a in ctx.get("agents") or () if a.get("app")}


_MODEL_LINE = re.compile(r"^model:.*\n", re.MULTILINE)
_NAME_LINE = re.compile(r"^name:.*\n", re.MULTILINE)


def stamp_app_agent_models(project_dir: Path, ctx: Mapping[str, Any]) -> None:
    """Write the ``model:`` line of each application agent file the render carries.

    The model is the deployment's choice (``claude_code.agent_models``, else the
    main model), never the application's, which may not spell one. The line goes
    after ``name:`` and replaces one an earlier regeneration wrote; a render
    with no resolved model gets none.
    """
    from osprey.cli.validate_claude_artifacts import _frontmatter_head_length, _normalised_text

    spec = ctx.get("claude_code_model_spec")
    for rel in sorted(_app_agent_files(ctx)):
        path = project_dir / rel
        if not path.is_file():
            continue
        text = _normalised_text(path)
        # The frontmatter the loader checked: split where it was read.
        end = _frontmatter_head_length(text)
        if end is None:
            continue
        head, rest = text[:end], text[end:]
        head = _MODEL_LINE.sub("", head)
        if spec:
            name = Path(rel).stem
            line = f"model: {spec.agent_model(name)}\n"
            match = _NAME_LINE.search(head)
            at = match.end() if match else len("---\n")
            head = head[:at] + line + head[at:]
        path.write_text(head + rest, encoding="utf-8")


#: The frontmatter line that keeps ``CLAUDE.md`` out of a helper.
OMIT_CLAUDE_MD_LINE = "omitClaudeMd: true\n"
_OMIT_CLAUDE_MD = re.compile(r"^omitClaudeMd:.*\n", re.MULTILINE)
#: Opens the text every reader is given at the end of a helper file. The render
#: rewrites everything after it, so a helper copied once and rendered again
#: carries the text once.
EVERYONE_MARKER = "<!-- osprey: the instructions every reader is given -->"


def helper_everyone_pieces(
    ctx: Mapping[str, Any], catalog: InstructionPieceCatalog | None = None
) -> tuple[InstructionPiece, ...]:
    """The pieces every helper's prompt carries for render context *ctx*, in catalog order.

    A piece is carried when it is read always, its audience is everyone and its
    condition holds; a main-session piece never is.

    Args:
        ctx: The render context the conditions read.
        catalog: The piece catalog; the bundled one when omitted.

    Returns:
        The carried pieces, in catalog order.
    """
    pieces = catalog or instruction_pieces()
    return tuple(p for p in pieces.all() if _everyone_reads(p) and pieces.holds(p, ctx))


def helper_everyone_text(
    jinja_env,
    ctx: Mapping[str, Any],
    catalog: InstructionPieceCatalog | None = None,
    texts: Mapping[str, Any] | None = None,
) -> str:
    """The text every helper of the render for *ctx* is given after its own.

    Each piece of :func:`helper_everyone_pieces` contributes its text, as
    :func:`render_piece` gives it for *ctx*.

    Args:
        jinja_env: The environment whose loader serves ``claude_code/<source>``.
        ctx: The render context.
        catalog: The piece catalog; the bundled one when omitted.
        texts: The deployment's piece texts by name (:func:`render_piece`).

    Returns:
        The joined texts, a blank line between; empty when none has text.
    """
    return compose_pieces(jinja_env, helper_everyone_pieces(ctx, catalog), ctx, texts)


def assemble_helper_text(text: str, tail: str, body: str | None = None) -> str | None:
    """One helper file's text with ``omitClaudeMd: true`` and the everyone text *tail*.

    The key goes after ``name:``; a key an earlier render wrote, and everything
    from an earlier :data:`EVERYONE_MARKER` on, are replaced, so assembling an
    assembled file changes nothing.

    Args:
        text: The helper file as written, its frontmatter first.
        tail: The text every reader is given (:func:`helper_everyone_text`).
        body: The helper's own text; the file's own body when ``None``.

    Returns:
        The assembled text; ``None`` when *text* opens with no frontmatter block.
    """
    from osprey.cli.validate_claude_artifacts import _frontmatter_head_length

    end = _frontmatter_head_length(text)
    if end is None:
        return None
    head, rest = text[:end], text[end:]
    closing, _, own = rest.partition("\n")
    if body is None:
        body = own.split(EVERYONE_MARKER, 1)[0]
    head = _OMIT_CLAUDE_MD.sub("", head)
    match = _NAME_LINE.search(head)
    at = match.end() if match else len("---\n")
    head = head[:at] + OMIT_CLAUDE_MD_LINE + head[at:]
    parts = [body.strip("\n")]
    if tail:
        parts.append(f"{EVERYONE_MARKER}\n\n{tail.rstrip()}")
    prompt = "\n\n".join(p for p in parts if p)
    return f"{head}{closing}\n\n{prompt}\n"


def recorded_everyone_text(project_dir: Path) -> str:
    """The text every helper of the render at *project_dir* was given, from its pieces record.

    The record's present rows read always by everyone, in record order, joined
    as :func:`compose_pieces` joins them: what :func:`helper_everyone_text`
    gave the build, deployment texts included. Empty when the render has no
    record.
    """
    from osprey.cli.build_persistence import read_pieces_record

    record = read_pieces_record(project_dir) or {}
    rows = record.get("pieces")
    catalog = instruction_pieces()

    def body(row: Mapping) -> str:
        piece = catalog.get(row.get("name") or "")
        return joined_piece_text(piece, row["body"]) if piece is not None else row["body"]

    return join_piece_texts(
        (row.get("name") or "", row.get("continues"), body(row))
        for row in (rows if isinstance(rows, list) else ())
        if isinstance(row, Mapping)
        and row.get("present") is True
        and any(
            isinstance(reader, Mapping)
            and reader.get("reader") == "everyone"
            and reader.get("read") == "always"
            for reader in row.get("readers") or ()
        )
        and isinstance(row.get("body"), str)
    )


def helper_body_text(
    jinja_env,
    name: str,
    ctx: Mapping[str, Any],
    catalog: InstructionPieceCatalog | None = None,
    texts: Mapping[str, Any] | None = None,
) -> str:
    """The own text of helper *name*: its ``helper:<name>`` pieces composed for *ctx*.

    The pieces are placed and rendered with :func:`helper_context`, so a
    condition sees which helper is composed and the hand-back label is that
    helper's. Empty when no piece is placed.

    Args:
        jinja_env: The environment whose loader serves ``claude_code/<source>``.
        name: The helper.
        ctx: The render context.
        catalog: The piece catalog; the bundled one when omitted.
        texts: The deployment's piece texts by name (:func:`render_piece`).
    """
    own_ctx = helper_context(ctx, name)
    pieces = (catalog or instruction_pieces()).placed(f"helper:{name}", own_ctx)
    return compose_pieces(jinja_env, pieces, own_ctx, texts)


def bundled_helper_text(
    jinja_env,
    name: str,
    ctx: Mapping[str, Any],
    catalog: InstructionPieceCatalog | None = None,
) -> str:
    """Bundled helper *name* as its row and its pieces give it: frontmatter, then own text.

    The row template is the helper file's frontmatter; its own text is
    :func:`helper_body_text`. Neither ``omitClaudeMd`` nor the everyone text
    is added (:func:`assemble_helper_text` does that). Empty when the row
    renders nothing (the helper is off).
    """
    row = jinja_env.get_template(f"claude_code/claude/agents/{name}.md.j2").render(**ctx)
    if not row.strip():
        return ""
    body = helper_body_text(jinja_env, name, ctx, catalog)
    return f"{row.rstrip()}\n\n{body}" if body else row


def framework_helper_text(
    project_dir: Path,
    output_path: str,
    rendered: str,
    jinja_env=None,
    ctx: Mapping[str, Any] | None = None,
) -> str:
    """A framework template's render as the build places it at *output_path*.

    A helper file (``.claude/agents/<name>.md``) is assembled with
    ``omitClaudeMd: true``, its own text composed from its pieces when
    *jinja_env* and *ctx* are given, and the everyone text of the render's
    pieces record (:func:`assemble_helper_text`), so a comparison with the file
    on disk sees only what differs in the helper's own text. Any other output
    is *rendered* unchanged.
    """
    path = PurePosixPath(output_path)
    if (
        path.name == "SKILL.md"
        and path.parent.parent == PurePosixPath(".claude/skills")
        and jinja_env is not None
        and ctx is not None
        and path.parent.name in skill_sources()
    ):
        return bundled_skill_text(jinja_env, path.parent.name, ctx)
    if path.parent != PurePosixPath(".claude/agents") or path.suffix != ".md":
        return rendered
    body = None
    if jinja_env is not None and ctx is not None:
        body = helper_body_text(jinja_env, path.stem, ctx) or None
    assembled = assemble_helper_text(rendered, recorded_everyone_text(project_dir), body)
    return rendered if assembled is None else assembled


def helper_file_pieces(
    project_dir: Path,
    ctx: Mapping[str, Any],
    catalog: InstructionPieceCatalog | None = None,
) -> tuple[tuple[InstructionPiece, ...], dict[str, Any]]:
    """The helpers the render carries whose text no bundled piece composes: one authored piece each.

    An application's helper is owned by ``app:<app>`` and its target is its file
    in the application's ``agents/``; any other such helper (the deployment's
    ``agent/agents/<name>.md``) is owned by the deployment. Each piece is the
    helper's own text, read from the render as the build wrote it, and lives in
    the helper's own home. A bundled helper, or an operator's claimed copy of
    one, is not among them.

    Args:
        project_dir: The render.
        ctx: The render context; its ``agents`` name each application helper's app.
        catalog: The piece catalog; the bundled one when omitted.

    Returns:
        The pieces in name order, and their texts by piece name
        (:class:`~osprey.cli.build_persistence.PieceText`).
    """
    from osprey.apps.agents import AGENTS_DIR
    from osprey.repo_layout import display_path

    agents_dir = project_dir / ".claude" / "agents"
    if not agents_dir.is_dir():
        return (), {}
    return _owned_file_pieces(
        ((path.stem, path) for path in sorted(agents_dir.glob("*.md"))),
        catalog or instruction_pieces(),
        {a["name"]: a["app"] for a in ctx.get("agents") or () if a.get("app")},
        word="helper",
        read="always",
        target=lambda name, app: (
            display_path("apps", app, AGENTS_DIR, f"{name}.md")
            if app
            else display_path("agents", f"{name}.md")
        ),
        ends_at=EVERYONE_MARKER,
    )


def skill_file_pieces(
    project_dir: Path,
    catalog: InstructionPieceCatalog | None = None,
    app_skills: Mapping[str, str] | None = None,
) -> tuple[tuple[InstructionPiece, ...], dict[str, Any]]:
    """The skills the render carries whose text no bundled piece composes: one authored piece each.

    An application's skill (*app_skills* maps its name to its application) is
    owned by ``app:<app>`` and its target is its ``SKILL.md`` in the
    application's ``skills/``; any other such skill (the deployment's or a
    person's ``agent/skills/<name>/``) is owned by the deployment. Each piece is
    the skill's text below its frontmatter, read from the render as the build
    wrote it, read on demand in the skill's own home. A bundled skill, a
    deployment piece written as a skill, or an operator's claimed copy of a
    bundled skill is not among them.

    Args:
        project_dir: The render.
        catalog: The render's piece catalog; the bundled one when omitted.
        app_skills: The application skills by name, each mapped to its application.

    Returns:
        The pieces in name order, and their texts by piece name
        (:class:`~osprey.cli.build_persistence.PieceText`).
    """
    from osprey.repo_layout import display_path

    skills_dir = project_dir / ".claude" / "skills"
    if not skills_dir.is_dir():
        return (), {}
    return _owned_file_pieces(
        ((path.parent.name, path) for path in sorted(skills_dir.glob(f"*/{_SKILL_FILE}"))),
        catalog or instruction_pieces(),
        dict(app_skills or {}),
        word="skill",
        read="on-demand",
        target=lambda name, app: (
            display_path("apps", app, "skills", name, _SKILL_FILE)
            if app
            else display_path("skills", name, _SKILL_FILE)
        ),
    )


def _owned_file_pieces(
    files: Iterable[tuple[str, Path]],
    catalog: InstructionPieceCatalog,
    apps: Mapping[str, str],
    *,
    word: str,
    read: str,
    target: Callable[[str, str | None], str],
    ends_at: str | None = None,
) -> tuple[tuple[InstructionPiece, ...], dict[str, Any]]:
    """One authored piece per render file of a ``<word>:<name>`` home no bundled piece composes.

    *files* names each file by its helper or skill name. A file of an
    application (*apps* maps its name to the application) is owned by
    ``app:<app>``, any other by the deployment; *target* gives where its text
    lives from its name and application. A piece's text is the file below its
    frontmatter, up to *ends_at* when given.
    """
    from osprey.cli.build_persistence import PieceText
    from osprey.cli.validate_claude_artifacts import _frontmatter_head_length, _normalised_text

    prefix = f"{word}:"
    placed = {home for p in catalog.all() for home in p.homes if home.startswith(prefix)}
    taken = set(catalog.names())
    found: list[InstructionPiece] = []
    texts: dict[str, Any] = {}
    for name, path in files:
        if not path.is_file() or (f"{prefix}{name}" in placed and name not in apps):
            continue
        text = _normalised_text(path)
        end = _frontmatter_head_length(text)
        if end is None:
            continue
        body = text[end:].partition("\n")[2]
        if ends_at is not None:
            body = body.split(ends_at, 1)[0]
        body = body.strip("\n")
        app = apps.get(name)
        owner = f"app:{app}" if app else "deployment"
        where = target(name, app)
        slug = "-".join(re.findall(r"[a-z0-9]+", name.lower())) or "unnamed"
        piece_name = f"{word}-{slug}"
        if piece_name in taken:
            piece_name = f"{piece_name}-" + "-".join(re.findall(r"[a-z0-9]+", owner))
        taken.add(piece_name)
        found.append(
            InstructionPiece(
                name=piece_name,
                kind="authored",
                condition=None,
                readers=piece_readers("main", read, (f"{prefix}{name}",)),
                source=where,
                description=f"The {name} {word}'s text, as its owner wrote it.",
                owner=owner,
            )
        )
        texts[piece_name] = PieceText(text=f"{body}\n" if body else "", target=where)
    # The same row rules as every bundled piece.
    homes = {p.homes[0].removeprefix(prefix) for p in found}
    InstructionPieceCatalog(
        found,
        helpers=homes if word == "helper" else (),
        skills=homes if word == "skill" else (),
    )
    return tuple(found), texts


def assemble_helper_prompts(
    project_dir: Path,
    jinja_env,
    ctx: Mapping[str, Any],
    catalog: InstructionPieceCatalog | None = None,
    texts: Mapping[str, Any] | None = None,
) -> None:
    """Give every helper file the render carries its prompt and ``omitClaudeMd: true``.

    Every ``.claude/agents/*.md`` with a frontmatter block is a helper, whoever
    wrote it: OSPREY, an application or the deployment. The key keeps
    ``CLAUDE.md`` and the rule files from the helper, so its prompt is all it
    reads: its own body, then :data:`EVERYONE_MARKER` and
    :func:`helper_everyone_text`. A bundled helper's body is composed from its
    ``helper:<name>`` pieces; any other body (an application's, the
    deployment's, an operator's claimed copy) is kept as written.

    Args:
        project_dir: The render.
        jinja_env: The environment whose loader serves ``claude_code/<source>``.
        ctx: The render context.
        catalog: The piece catalog; the bundled one when omitted.
        texts: The deployment's piece texts by name (:func:`render_piece`).
    """
    from osprey.cli.validate_claude_artifacts import _normalised_text

    agents_dir = project_dir / ".claude" / "agents"
    if not agents_dir.is_dir():
        return
    pieces = catalog or instruction_pieces()
    app_files = _app_agent_files(ctx)
    tail = helper_everyone_text(jinja_env, ctx, pieces, texts)
    for path in sorted(agents_dir.glob("*.md")):
        if not path.is_file():
            continue
        rel = f".claude/agents/{path.name}"
        body = None
        if rel not in app_files and not is_user_owned(rel, ctx):
            body = helper_body_text(jinja_env, path.stem, ctx, pieces, texts) or None
        assembled = assemble_helper_text(_normalised_text(path), tail, body)
        if assembled is not None:
            path.write_text(assembled, encoding="utf-8")


#: The file a skill directory is read through; its other files are carried as written.
_SKILL_FILE = "SKILL.md"


def skill_sources() -> dict[str, str]:
    """Every bundled skill's name mapped to its row's source, relative to ``claude_code/``.

    The source is the skill's row template: it supplies the skill's
    frontmatter; the body comes from the skill's ``skill:<name>`` pieces.
    """
    sources: dict[str, str] = {}
    for artifact in BuildArtifactCatalog.default().all_artifacts():
        category, _, name = artifact.canonical_name.partition("/")
        if category == "skills" and artifact.output_path.endswith(f"/{_SKILL_FILE}"):
            sources[name] = artifact.template_path
    return sources


def _source_text(jinja_env, source: str, ctx: Mapping[str, Any]) -> str:
    """*source* as the render writes it: a ``.j2`` template rendered, any other file verbatim."""
    name = f"claude_code/{source}"
    text: str
    if source.endswith(".j2"):
        text = jinja_env.get_template(name).render(**ctx)
    else:
        text, _, _ = jinja_env.loader.get_source(jinja_env, name)
    return text


def render_skill_text(
    jinja_env,
    source: str,
    pieces: Iterable[InstructionPiece],
    ctx: Mapping[str, Any],
    texts: Mapping[str, Any] | None = None,
) -> str:
    """One skill's ``SKILL.md``: its row's frontmatter, then its pieces' bodies.

    The frontmatter, with the blank lines after it, is the head of the row's
    source as rendered for *ctx*. The skill drops out (empty text) when its
    row renders no frontmatter or every placed piece is blank.

    Args:
        jinja_env: The environment whose loader serves ``claude_code/<source>``.
        source: The skill row's template path, relative to ``claude_code/``.
        pieces: The pieces placed into ``skill:<name>``, in order.
        ctx: The render context.
        texts: The deployment's piece texts by name (:func:`render_piece`).

    Returns:
        The skill file's text; empty when the skill is left out.
    """
    head = _FRONTMATTER.match(_source_text(jinja_env, source, ctx))
    if head is None:
        return ""
    body = join_piece_texts(
        (
            piece.name,
            piece.continues,
            joined_piece_text(piece, render_piece(jinja_env, piece, ctx, texts)),
        )
        for piece in pieces
    )
    if not body:
        return ""
    return head.group(0) + body


def _place_text(path: Path, text: str, stop: Path) -> bool:
    """Write *text* to *path*; whether it was written.

    Empty *text* means no file: *path* is removed and, when that empties it,
    its directory (never *stop* itself).
    """
    if text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return True
    if path.exists():
        path.unlink()
    parent = path.parent
    if parent != stop and parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()
    return False


def bundled_skill_text(
    jinja_env,
    name: str,
    ctx: Mapping[str, Any],
    catalog: InstructionPieceCatalog | None = None,
    texts: Mapping[str, Any] | None = None,
) -> str:
    """Bundled skill *name* as the build writes it: its row's frontmatter, then its pieces.

    Empty when the skill is left out for *ctx* (:func:`render_skill_text`).
    """
    pieces = (catalog or instruction_pieces()).placed(f"skill:{name}", ctx)
    return render_skill_text(jinja_env, skill_sources()[name], pieces, ctx, texts)


def render_skills(
    project_dir: Path,
    jinja_env,
    ctx: Mapping[str, Any],
    allowed_outputs: set[str] | None = None,
    held_back: frozenset[str] = frozenset(),
    catalog: InstructionPieceCatalog | None = None,
    sources: Mapping[str, str] | None = None,
    texts: Mapping[str, Any] | None = None,
) -> int:
    """Write each bundled skill's ``SKILL.md`` from its ``skill:<name>`` pieces.

    A user-owned skill file is left as it is. A skill the manifest leaves out,
    that is held back, or whose text is empty has no file: a copy an earlier
    render wrote is removed, with its directory when nothing else is in it.

    A deployment piece read on demand is a skill of its own: its name and
    description, then its text (:func:`deployment_skill_text`). The manifest
    selects only bundled skills, so it never leaves one out.

    Args:
        project_dir: The render.
        jinja_env: The environment whose loader serves ``claude_code/<source>``.
        ctx: The render context.
        allowed_outputs: The manifest's outputs; ``None`` filters nothing.
        held_back: Outputs this login's conditions leave out.
        catalog: The piece catalog; the bundled one when omitted.
        sources: Skill name to its row's source; :func:`skill_sources` when omitted.
        texts: The deployment's piece texts by name (:func:`render_piece`).

    Returns:
        How many skill files were written.
    """
    pieces = catalog or instruction_pieces()
    sources = sources if sources is not None else skill_sources()
    skills_dir = project_dir / ".claude" / "skills"
    written = 0
    for name, source in sorted(sources.items()):
        rel = f".claude/skills/{name}/{_SKILL_FILE}"
        if is_user_owned(rel, ctx):
            continue
        dst = skills_dir / name / _SKILL_FILE
        text = ""
        if (allowed_outputs is None or rel in allowed_outputs) and rel not in held_back:
            text = render_skill_text(
                jinja_env, source, pieces.placed(f"skill:{name}", ctx), ctx, texts
            )
        written += _place_text(dst, text, project_dir)
    for piece in pieces.all():
        rel = f".claude/skills/{piece.name}/{_SKILL_FILE}"
        if (
            piece.owner != "deployment"
            or not any(r.read == "on-demand" for r in piece.readers)
            or piece.name in sources
            or is_user_owned(rel, ctx)
        ):
            continue
        dst = skills_dir / piece.name / _SKILL_FILE
        text = deployment_skill_text(piece, ctx, texts) if pieces.holds(piece, ctx) else ""
        written += _place_text(dst, text, project_dir)
    return written


def deployment_skill_text(
    piece: InstructionPiece, ctx: Mapping[str, Any], texts: Mapping[str, Any] | None
) -> str:
    """The ``SKILL.md`` of a deployment piece read on demand: name, description, text.

    Args:
        piece: The deployment's piece; its home is ``skill:<name>``.
        ctx: The render context.
        texts: The deployment's piece texts by name; holds *piece*'s.

    Returns:
        The skill file's text; empty when the piece has no text.
    """
    body = render_piece(None, piece, ctx, texts)
    if not body.strip():
        return ""
    head = yaml.safe_dump(
        {"name": piece.name, "description": piece.description},
        sort_keys=False,
        allow_unicode=True,
        width=10_000,
    )
    if not body.endswith("\n"):
        body += "\n"
    return f"---\n{head}---\n\n{body}"


#: Where Claude Code reads a project's output styles from.
OUTPUT_STYLES_DIR = Path(".claude") / "output-styles"

#: The settings template, rendered after every other file under ``claude/`` so
#: that its ``outputStyle`` can name a style the same pass has just written.
_SETTINGS_TEMPLATE = Path("settings.json.j2")


def _framework_output_style_paths() -> frozenset[str]:
    """The project paths OSPREY's own output styles render to."""
    return frozenset(output_style_sources())


def output_style_sources() -> dict[str, str]:
    """Every bundled output style's output path mapped to its row's source.

    The source supplies the style's frontmatter; the body comes from the
    ``output-style`` pieces.
    """
    return {
        artifact.output_path: artifact.template_path
        for artifact in BuildArtifactCatalog.default().all_artifacts()
        if artifact.canonical_name.startswith("output-styles/")
    }


def render_output_styles(
    project_dir: Path,
    jinja_env,
    ctx: Mapping[str, Any],
    allowed_outputs: set[str] | None = None,
    catalog: InstructionPieceCatalog | None = None,
    texts: Mapping[str, Any] | None = None,
) -> int:
    """Write each bundled output style: its row's frontmatter, then the ``output-style`` pieces.

    A user-owned style is left as it is. A style the manifest leaves out, or
    whose text is empty, has no file: a copy an earlier render wrote is removed.

    Args:
        project_dir: The render.
        jinja_env: The environment whose loader serves ``claude_code/<source>``.
        ctx: The render context.
        allowed_outputs: The manifest's outputs; ``None`` filters nothing.
        catalog: The piece catalog; the bundled one when omitted.
        texts: The deployment's piece texts by name (:func:`render_piece`).

    Returns:
        How many style files were written.
    """
    pieces = catalog or instruction_pieces()
    written = 0
    for rel, source in sorted(output_style_sources().items()):
        if is_user_owned(rel, ctx):
            continue
        dst = project_dir / rel
        text = ""
        if allowed_outputs is None or rel in allowed_outputs:
            placed = [
                p for p in pieces.placed("output-style", ctx) if _read_always(p, "output-style")
            ]
            text = render_skill_text(jinja_env, source, placed, ctx, texts)
        written += _place_text(dst, text, project_dir)
    return written


def output_style_name(style_file: Path) -> str:
    """The name Claude Code knows *style_file* by.

    Claude Code selects a style by this name, never by its path: the ``name``
    in the file's frontmatter, or the file's stem when the frontmatter names
    none.
    """
    from osprey.cli.validate_claude_artifacts import _parse_frontmatter

    text = style_file.read_text(encoding="utf-8").removeprefix("﻿").replace("\r\n", "\n")
    name = (_parse_frontmatter(text) or {}).get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return style_file.stem


def active_output_style(project_dir: Path) -> str | None:
    """The output style a project's sessions start in, by its name; ``None`` if none.

    Read from the styles the render actually holds under
    ``.claude/output-styles/``, so the setting can only name a style that
    exists. One style is the active one. A deployment's own style (a profile
    copy or a claimed file) comes before OSPREY's render of one, and styles of
    the same kind are taken in file-name order.
    """
    styles_dir = project_dir / OUTPUT_STYLES_DIR
    if not styles_dir.is_dir():
        return None
    framework = _framework_output_style_paths()
    rendered = sorted(
        (path for path in styles_dir.glob("*.md") if path.is_file()),
        key=lambda path: (
            (OUTPUT_STYLES_DIR / path.name).as_posix() in framework,
            path.name,
        ),
    )
    return output_style_name(rendered[0]) if rendered else None


def create_claude_code_integration(
    template_root: Path,
    jinja_env,
    project_dir: Path,
    ctx: dict,
    allowed_outputs: set[str] | None = None,
    pieces: DeploymentPieces | None = None,
):
    """Create Claude Code integration files for the project.

    Copies template files from templates/claude_code/ into the project,
    applying dotless-to-dotted naming convention (claude/ -> .claude/,
    mcp.json.j2 -> .mcp.json).

    User-owned files (listed in ``ctx["user_owned"]``) are skipped during
    regeneration, preserving user customizations.

    When ``allowed_outputs`` is provided (from a template manifest), only
    files whose output path is in the set are generated. Config artifacts
    (CLAUDE.md, .mcp.json, .claude/settings.json) should already be in the
    set. If ``allowed_outputs`` is None, all files are generated (backward compat).

    Args:
        template_root: Path to osprey's bundled templates directory
        jinja_env: Jinja2 environment for template rendering
        project_dir: Root directory of the project
        ctx: Template context variables
        allowed_outputs: If set, only generate files whose output path is in this set.
            When None, all files are generated (no manifest filtering).
        pieces: The deployment's instruction pieces (``agent/rules/``): a
            replaced body and a new piece reach ``CLAUDE.md``, the skills and
            the helpers wherever the piece is placed. Only OSPREY's pieces
            when omitted.
    """
    claude_code_dir = template_root / "claude_code"
    catalog = pieces.render_catalog if pieces is not None else None
    texts = pieces.texts if pieces is not None else None

    if not claude_code_dir.exists():
        console.print(
            "  [warning]⚠[/warning] Claude Code templates not found. Skipping them.",
            style="yellow",
        )
        return

    # Both render paths funnel through here, so this is where the agent-data
    # root is guaranteed present regardless of which one called.
    apply_agent_data_root(ctx, project_dir)

    # The memory guard follows the rendered deny list, so no profile can leave
    # Write reachable without it; both render paths funnel through here.
    recorded_hooks = list(ctx.get("selected_hooks") or [])
    ctx["selected_hooks"] = memory_guard_hook_selection(
        recorded_hooks, _WRITE_TOOL in _rendered_deny_list(ctx)
    )
    allowed_outputs = _with_hook_outputs(
        allowed_outputs, [h for h in ctx["selected_hooks"] if h not in recorded_hooks]
    )

    # Build framework hook rules from the frontmatter of every hook the render
    # installs: the selection and the hooks its closure ships with it.
    fw_pre, fw_post = _build_framework_hook_rules(
        _installed_hooks(ctx.get("selected_hooks", [])), ctx.get("code_review_deadline_s")
    )
    ctx["framework_pre_hooks"] = fw_pre
    ctx["framework_post_hooks"] = fw_post

    # The session events the framework wires itself, and the server-attached
    # entries, both narrowed to the profile's selection. One rule for all three
    # hook sources: a hook this deployment does not install is wired to nothing.
    ctx["framework_event_hooks"] = _build_framework_event_rules(ctx.get("selected_hooks", []))
    ctx["wired_servers"] = _servers_with_selected_hooks(ctx)
    _extend_execute_approval_budget(ctx["wired_servers"], ctx.get("code_review_deadline_s"))
    ctx["approval_outcome_hooks"] = _approval_outcome_rules(ctx["wired_servers"])

    # Build-time safety lint: refuse to render a profile in which any
    # write-capable built-in (WRITE_CAPABLE_BUILTINS) is neither hard-denied nor
    # gated by a PreToolUse hook. Runs on both render paths (create + regen)
    # because both funnel through here, and before any file is written so a
    # failing profile never lands a half-rendered .claude/ tree.
    _lint_write_tools_are_gated(ctx, fw_pre)
    # Every rule file is removed below (step 2b): one of the deployment's own
    # stops the render before anything is written.
    refuse_owned_rule_files(project_dir, ctx)

    files_created = 0
    # The bundled rules this login's condition leaves out: never rendered, and
    # a copy an earlier render left is removed.
    held_back = held_back_rule_outputs(ctx)

    # 1. Render mcp.json.j2 -> .mcp.json
    mcp_template = claude_code_dir / "mcp.json.j2"
    if mcp_template.exists() and not is_user_owned(".mcp.json", ctx):
        render_template(jinja_env, "claude_code/mcp.json.j2", ctx, project_dir / ".mcp.json")
        files_created += 1

    # 2. Compose CLAUDE.md from the always-on pieces this login places. Each
    #    person's own text is a file of its own beside it, and CLAUDE.md
    #    imports the link a container start points at the signed-in login's.
    people = person_texts(pieces) if pieces is not None else {}
    place_person_texts(project_dir, people)
    if not is_user_owned("CLAUDE.md", ctx):
        (project_dir / "CLAUDE.md").write_text(
            CLAUDE_MD_HEADER
            + compose_pieces(jinja_env, always_on_pieces(ctx, catalog), ctx, texts)
            + claude_md_import(people),
            encoding="utf-8",
        )
        files_created += 1

    # 2a. Compose each output style from its frontmatter and the output-style
    #     pieces; before step 3, whose settings.json names the style written.
    files_created += render_output_styles(
        project_dir, jinja_env, ctx, allowed_outputs, catalog, texts
    )

    # 2b. Nothing is kept in the retired rules directory: a rule is a piece,
    #     composed into CLAUDE.md and the helpers above and below. A file of
    #     the deployment's own there was refused above, never removed.
    _remove_rule_files(project_dir)

    # 3. Recursively copy/render claude/ -> .claude/ (dotless to dotted)
    #    Files with .j2 extension are rendered as Jinja2 templates. The rule
    #    sources are pieces, composed in step 2, never files of their own.
    #    settings.json comes last: its `outputStyle` names the style this
    #    pass leaves under .claude/output-styles/, so those are written first.
    claude_src = claude_code_dir / "claude"
    # A bundled skill's SKILL.md is composed from its pieces in step 3a.
    skill_files = {f"claude_code/{source}" for source in skill_sources().values()}
    skill_files |= {f"claude_code/{source}" for source in output_style_sources().values()}
    if claude_src.exists():
        ordered = sorted(
            claude_src.rglob("*"),
            key=lambda path: path.relative_to(claude_src) == _SETTINGS_TEMPLATE,
        )
        for src_file in ordered:
            if not src_file.is_file():
                continue
            rel_path = src_file.relative_to(claude_src)
            if rel_path == _SETTINGS_TEMPLATE:
                ctx["output_style"] = active_output_style(project_dir)

            # Skip files in _-prefixed directories (include-only fragments)
            if any(part.startswith("_") for part in rel_path.parts[:-1]):
                continue
            if f"claude_code/claude/{rel_path.as_posix()}" in skill_files:
                continue
            if PurePosixPath(rel_path.as_posix()).is_relative_to(_RULE_SOURCES):
                continue

            if src_file.suffix == ".j2":
                output_rel = rel_path.with_suffix("")
                dst_rel = f".claude/{output_rel}"

                # Skip user-owned files
                if is_user_owned(dst_rel, ctx):
                    continue

                dst_file = project_dir / ".claude" / output_rel

                # Not in manifest (when manifest is active): remove any stale
                # file left by an earlier render pass with a wider manifest
                # (e.g. an agent dropped from the profile's artifact
                # selection) instead of orphaning it on disk.
                if (
                    allowed_outputs is not None and dst_rel not in allowed_outputs
                ) or dst_rel in held_back:
                    if dst_file.exists():
                        dst_file.unlink()
                        if dst_file.parent != project_dir and not any(dst_file.parent.iterdir()):
                            dst_file.parent.rmdir()
                    continue

                # Render Jinja2 template, strip .j2 extension
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                template_path = f"claude_code/claude/{rel_path}"
                render_template(jinja_env, template_path, ctx, dst_file)

                # Clean up empty rendered files (template-conditional content)
                if dst_file.exists() and not dst_file.read_text(encoding="utf-8").strip():
                    dst_file.unlink()
                    # Remove empty parent dir (e.g., .claude/skills/some-skill/)
                    if dst_file.parent != project_dir and not any(dst_file.parent.iterdir()):
                        dst_file.parent.rmdir()
                    continue
            else:
                dst_rel = f".claude/{rel_path}"

                # Skip user-owned files
                if is_user_owned(dst_rel, ctx):
                    continue

                dst_file = project_dir / ".claude" / rel_path

                # Not in manifest: remove any stale file from an earlier,
                # wider render pass instead of orphaning it on disk. The trigger
                # and the edit guard also leave a render with no manifest
                # filter, which would otherwise copy them with nothing to serve.
                selected = ctx.get("selected_hooks") or []
                if (
                    (allowed_outputs is not None and dst_rel not in allowed_outputs)
                    or dst_rel in held_back
                    or (
                        dst_rel == _WATCHDOG_TRIGGER_OUTPUT
                        and WATCHDOG_TRIGGER_HOOK not in selected
                    )
                    or (dst_rel == _EDIT_GUARD_OUTPUT and EDIT_GUARD_HOOK not in selected)
                ):
                    if dst_file.exists():
                        dst_file.unlink()
                    continue

                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
            files_created += 1

    # 3a. Every bundled skill: its row's frontmatter, then its skill:<name>
    #     pieces; a skill whose pieces are all blank leaves no file behind.
    files_created += render_skills(
        project_dir, jinja_env, ctx, allowed_outputs, held_back, catalog, texts=texts
    )

    # 3b. Every helper the render carries reads its own prompt and nothing else;
    #     application and deployment helpers are already on disk by now.
    assemble_helper_prompts(project_dir, jinja_env, ctx, catalog, texts)

    # 4. Set hook scripts executable
    hooks_dir = project_dir / ".claude" / "hooks"
    if hooks_dir.exists():
        for hook in hooks_dir.iterdir():
            if hook.is_file() and hook.suffix == ".py":
                hook.chmod(hook.stat().st_mode | 0o755)

    logger.debug("Created %s Claude Code integration file(s)", files_created)


def check_user_owned_drift(
    template_root: Path,
    jinja_env,
    project_dir: Path,
    ctx: dict,
) -> list[str]:
    """Check if framework templates changed since user claimed ownership.

    Compares the framework's current hash of each claimed artifact (a rendered
    file or a service directory) against the hash stored in the manifest at
    claim time.

    Args:
        template_root: Path to osprey's bundled templates directory
        jinja_env: Jinja2 environment for template rendering
        project_dir: Root directory of the project
        ctx: Template context dict

    Returns:
        List of canonical names whose framework template has drifted.
    """
    manifest_path = project_dir / manifest_mod.MANIFEST_FILENAME
    if not manifest_path.exists():
        return []

    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []

    user_owned_meta = manifest_data.get("user_owned", {})
    if not user_owned_meta:
        return []

    registry = BuildArtifactCatalog.default()
    drift: list[str] = []

    for canonical_name, meta in user_owned_meta.items():
        stored_hash = meta.get("framework_hash")
        if not stored_hash:
            continue

        artifact = registry.get(canonical_name)
        if artifact is None:
            continue

        # Computed exactly as the claim-time hash was — same function — so a
        # difference here is the framework template changing and nothing else.
        current_hash = framework_template_hash(template_root, artifact, jinja_env, ctx)

        if current_hash and current_hash != stored_hash:
            drift.append(canonical_name)
            console.print(
                f"  [warning]⚠[/warning] Framework updated {canonical_name} since you claimed it.\n"
                f"    Run `osprey scaffold diff {canonical_name}` to review changes.",
                style="yellow",
            )

    return drift


def standing_deployment_pieces(project_dir: Path, repo_root: Path | str | None) -> DeploymentPieces:
    """The deployment pieces a regen outside a build renders.

    Read from ``agent/rules/`` and ``agent/context/`` of *repo_root*, for the
    login, the people and the web-terminal base the render's pieces record
    names (every login's pieces when it names none), so the regen gives the
    text the build gave.

    Args:
        project_dir: The render.
        repo_root: The repo the render belongs to; ``None`` reads no pieces.

    Returns:
        The pieces; only OSPREY's when there is no repo to read.
    """
    from osprey.cli.build_persistence import read_pieces_record

    record = read_pieces_record(project_dir) or {}
    base = record.get("web_terminal_base") is True
    if repo_root is None:
        return DeploymentPieces.bundled(web_terminal_base=base)
    login, people = record.get("login"), record.get("people")
    return load_deployment_pieces(
        Path(repo_root),
        login=login if isinstance(login, str) else None,
        people=[p for p in people if isinstance(p, str)] if isinstance(people, list) else (),
        web_terminal_base=base,
    )


def regenerate_claude_code(
    template_root: Path,
    jinja_env,
    project_dir: Path,
    dry_run: bool = False,
    project_root_override: Path | str | None = None,
    runtime_venv_dir: Path | str | None = None,
    runtime_interpreter: str | None = None,
    pieces: DeploymentPieces | None = None,
) -> dict:
    """Regenerate Claude Code artifacts from current config.yml.

    Reads config.yml, reconstructs the template context, and re-renders
    all Claude Code .j2 templates, overwriting what is there. The snapshot of
    the outgoing artifacts is taken by the caller that owns the durable zone
    (:func:`osprey.cli.build_cmd._backup_outgoing_claude_artifacts`), not here.

    Args:
        template_root: Path to osprey's bundled templates directory
        jinja_env: Jinja2 environment for template rendering
        project_dir: Root directory of the project
        dry_run: If True, report what would change without writing files
        project_root_override: If set, use this path as ``project_root`` in
            the rendered context instead of ``project_dir``.  ``project_dir``
            is still used for all file I/O (reading config, writing output).
        runtime_venv_dir: Directory holding the ``.venv`` the regenerated
            artifacts will launch from, when the render is written somewhere
            other than where it will run — see ``_derive_runtime_interpreter``.
        runtime_interpreter: The interpreter the regenerated artifacts must
            launch with, for a render destined for a machine whose filesystem
            cannot be probed from here — see :func:`build_claude_code_context`.
        pieces: The deployment's instruction pieces, loaded once by the build
            for the login it renders. When omitted they are read from
            ``agent/rules/`` of the repo the render belongs to
            (:func:`standing_deployment_pieces`), so a regen outside a build
            writes the same text the build did.

    Returns:
        Dict with 'changed' and 'unchanged' keys (plus 'drift_warnings' and the
        active/disabled summary on a non-dry run). A non-dry run also writes
        the pieces record (``instruction-pieces.json``) at the render root.

    Raises:
        FileNotFoundError: If config.yml doesn't exist in project_dir
    """
    config_file = project_dir / "config.yml"
    if not config_file.exists():
        raise FileNotFoundError(
            f"No config.yml found in {project_dir}. Are you in an OSPREY project directory?"
        )

    with open(config_file, encoding="utf-8") as f:
        config = yaml_loader.safe_load(f) or {}

    config = resolve_env_vars(config)

    ctx = build_claude_code_context(
        template_root,
        jinja_env,
        project_dir,
        config,
        project_root_override=project_root_override,
        runtime_venv_dir=runtime_venv_dir,
        runtime_interpreter=runtime_interpreter,
    )
    # Every rule file is removed below, so one of the deployment's own stops
    # the regen, dry run or not, before anything is compared or written.
    refuse_owned_rule_files(project_dir, ctx)
    if pieces is None:
        pieces = standing_deployment_pieces(project_dir, project_root_override)
    ctx.update(pieces.context())

    # Resolve allowed_outputs from .osprey-manifest.json artifact list.
    # Fall back to the recorded preset's own declarations for a project without
    # one; a project that records no preset has no second source, and the static
    # tracked-file list is what answers then.
    preset = ctx.get("preset")
    osprey_manifest_path = project_dir / manifest_mod.MANIFEST_FILENAME
    regen_manifest: dict | None = None
    stored_artifacts: dict | None = None
    if osprey_manifest_path.exists():
        try:
            osprey_manifest_data = json.loads(osprey_manifest_path.read_text(encoding="utf-8"))
            stored_artifacts = osprey_manifest_data.get("artifacts") or None
            if stored_artifacts:
                # Wrap them in the shape load_template_manifest returns
                regen_manifest = {"artifacts": stored_artifacts}
        except (json.JSONDecodeError, OSError):
            pass
    if regen_manifest is None:
        regen_manifest = manifest_mod.load_template_manifest(preset)

    # The selection the manifest recorded, with the trigger following config.yml as
    # the rendered rows do, so a regenerated row never points at a file not shipped.
    if regen_manifest:
        recorded = regen_manifest.get("artifacts") or {}
        regen_manifest = {
            **regen_manifest,
            "artifacts": {
                **recorded,
                "hooks": edit_guard_hook_selection(
                    watchdog_hook_selection(recorded.get("hooks") or [], watchdogs_enabled(config)),
                    lifts_edit(config),
                ),
            },
        }

    allowed_outputs = (
        manifest_mod.resolve_manifest_outputs(regen_manifest) if regen_manifest else None
    )

    if allowed_outputs is not None:
        select_agents(ctx, allowed_outputs)

    # Collect checksums of existing Claude Code files before regeneration.
    # When stored_artifacts are present, derive tracked files from the manifest;
    # otherwise fall back to the template's static tracked-file list.
    if stored_artifacts and allowed_outputs is not None:
        claude_code_files = sorted(allowed_outputs)
    else:
        claude_code_files = manifest_mod.get_tracked_files(preset, project_dir)
    agents_dir = project_dir / ".claude" / "agents"
    if agents_dir.exists():
        for agent_file in agents_dir.iterdir():
            if agent_file.is_file() and agent_file.suffix == ".md":
                rel = f".claude/agents/{agent_file.name}"
                if rel not in claude_code_files:
                    claude_code_files.append(rel)
    # Every file the retired rules directory holds is one this regen removes.
    rules_dir = project_dir / RETIRED_RULES_DIR
    if rules_dir.is_dir():
        for rule_file in sorted(rules_dir.rglob("*")):
            rel = rule_file.relative_to(project_dir).as_posix()
            if rule_file.is_file() and rel not in claude_code_files:
                claude_code_files.append(rel)

    old_checksums = {}
    for rel_path in claude_code_files:
        file_path = project_dir / rel_path
        if file_path.exists():
            old_checksums[rel_path] = manifest_mod.sha256_file(file_path)

    if dry_run:
        # Render to temp dir and compare
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Create necessary subdirectories
            (tmp_dir / ".claude").mkdir(parents=True, exist_ok=True)
            # Mirror a real regen's skip semantics: user-owned (ejected)
            # artifacts are never rewritten when they already exist, so seed
            # the project's copies into the comparison dir. Without this the
            # fresh render leaves them missing and every dry run reports a
            # phantom "would be removed" diff.
            for rel_path in claude_code_files:
                src = project_dir / rel_path
                if not src.exists():
                    continue
                if is_user_owned(rel_path, ctx) or rel_path in _app_agent_files(ctx):
                    dst = tmp_dir / rel_path
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            # The output styles the render holds decide settings.json's
            # `outputStyle`, including the ones no regen writes (a profile's
            # own), so the comparison dir starts with all of them. A framework
            # style the selection no longer names is removed by the render, as
            # in a real regen.
            styles_dir = project_dir / OUTPUT_STYLES_DIR
            if styles_dir.is_dir():
                shutil.copytree(styles_dir, tmp_dir / OUTPUT_STYLES_DIR, dirs_exist_ok=True)
            create_claude_code_integration(
                template_root, jinja_env, tmp_dir, ctx, allowed_outputs, pieces
            )
            stamp_app_agent_models(tmp_dir, ctx)

            changed = []
            unchanged = []
            for rel_path in claude_code_files:
                tmp_file = tmp_dir / rel_path
                orig_file = project_dir / rel_path
                if tmp_file.exists():
                    new_checksum = manifest_mod.sha256_file(tmp_file)
                    old_checksum = old_checksums.get(rel_path)
                    if old_checksum != new_checksum:
                        changed.append(rel_path)
                    else:
                        unchanged.append(rel_path)
                elif orig_file.exists():
                    changed.append(rel_path)  # File would be removed

            # Check for new files in tmp that aren't in old list
            for tmp_file in Path(tmp).rglob("*"):
                if not tmp_file.is_file():
                    continue
                rel = str(tmp_file.relative_to(tmp))
                if rel in claude_code_files or rel in changed:
                    continue
                # An output style seeded above and left as it was is no change.
                orig_file = project_dir / rel
                if (
                    Path(rel).parent == OUTPUT_STYLES_DIR
                    and orig_file.is_file()
                    and manifest_mod.sha256_file(orig_file) == manifest_mod.sha256_file(tmp_file)
                ):
                    continue
                changed.append(rel)

            summary = compute_regen_summary(ctx)
            return {"changed": changed, "unchanged": unchanged, **summary}

    # No backup is taken here. A snapshot written inside the tree this
    # regenerates would be discarded, along with the rest of `build/`, by the
    # next build. The snapshot that counts is
    # `osprey.cli.build_cmd._backup_outgoing_claude_artifacts`, which writes the
    # same artifacts to the repo's own `var/agent_data/backup/` before the
    # atomic swap: the durable zone, which is the only place a snapshot taken to
    # protect against an overwrite can usefully live.

    # Regenerate
    create_claude_code_integration(
        template_root, jinja_env, project_dir, ctx, allowed_outputs, pieces
    )
    stamp_app_agent_models(project_dir, ctx)
    # The pieces record of this render, from the same pieces and context.
    from osprey.cli.build_persistence import pieces_record, write_pieces_record

    record_arguments = pieces.record_arguments()
    helper_pieces, helper_texts = helper_file_pieces(project_dir, ctx, pieces.render_catalog)
    record_arguments["extra_pieces"] = (*record_arguments["extra_pieces"], *helper_pieces)
    record_arguments["texts"] = {**record_arguments["texts"], **helper_texts}
    skill_pieces, skill_texts = skill_file_pieces(
        project_dir, pieces.render_catalog, pieces.app_skills
    )
    record_arguments["extra_pieces"] = (*record_arguments["extra_pieces"], *skill_pieces)
    record_arguments["texts"] = {**record_arguments["texts"], **skill_texts}
    skills_dir = project_dir / ".claude" / "skills"
    record_arguments["skills"] = sorted(path.parent.name for path in skills_dir.glob("*/SKILL.md"))
    write_pieces_record(project_dir, pieces_record(jinja_env, ctx, **record_arguments))

    # Compare checksums
    changed = []
    unchanged = []
    for rel_path in claude_code_files:
        file_path = project_dir / rel_path
        if file_path.exists():
            new_checksum = manifest_mod.sha256_file(file_path)
            old_checksum = old_checksums.get(rel_path)
            if old_checksum != new_checksum:
                changed.append(rel_path)
            else:
                unchanged.append(rel_path)
        elif rel_path in old_checksums:
            changed.append(rel_path)  # Removed (e.g. dropped from manifest)

    # Check for newly created files (e.g., new agents)
    new_agents_dir = project_dir / ".claude" / "agents"
    if new_agents_dir.exists():
        for agent_file in new_agents_dir.iterdir():
            if agent_file.is_file() and agent_file.suffix == ".md":
                rel = f".claude/agents/{agent_file.name}"
                if rel not in claude_code_files and rel not in changed:
                    changed.append(rel)

    # Check for user-owned drift (framework template changed since claiming)
    drift_warnings = check_user_owned_drift(template_root, jinja_env, project_dir, ctx)

    # Compute active/disabled summary
    summary = compute_regen_summary(ctx)

    return {
        "changed": changed,
        "unchanged": unchanged,
        "drift_warnings": drift_warnings,
        **summary,
    }
