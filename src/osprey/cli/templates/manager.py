"""TemplateManager facade: thin orchestrator delegating to submodules."""

import logging
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jinja2 import (
    Environment,
    FileSystemLoader,
    TemplateRuntimeError,
    pass_context,
    select_autoescape,
)

from osprey import repo_layout
from osprey.agent_runner.tool_names import DENY_DEFAULTS
from osprey.build.modes import VALID_CHANNEL_FINDER_MODES
from osprey.cli.templates import claude_code, manifest, scaffolding
from osprey.cli.templates._rendering import render_template as _render_template
from osprey.port_layout import DEFAULT_PORT_BASE, layout_ports
from osprey.profiles.web_panels import BUILTIN_PANELS
from osprey.registry.mcp import agent_brief, agent_description
from osprey_connectors import yaml_loader
from osprey_connectors.config import resolve_env_vars
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.workspace import repo_root_for_config
from osprey_facility import source_tree

if TYPE_CHECKING:
    from osprey_facility.roots import FacilityRoots

logger = logging.getLogger("osprey.cli.templates")


def _enable_flags(channel_finder_mode: str) -> dict[str, bool]:
    """One ``enable_<paradigm>`` template flag per registered paradigm.

    Derived by iterating
    :data:`osprey.build.modes.VALID_CHANNEL_FINDER_MODES`, so a paradigm
    added to the registry gets its render flag without an edit here. An
    unregistered mode leaves every flag off; callers reject it before this
    point.

    ``enable_graph`` is derived like the rest and read by nothing. The graph
    paradigm has no config block for a template to gate: ``pipeline_mode:
    graph`` plus the ``services.graphdb`` declaration is its whole
    configuration. Keeping the flag derived rather than special-casing it out
    holds this set to the registry, and
    ``tests/templates/test_demo_config.py`` pins both halves —
    the flag is emitted, and no template under ``src/osprey/templates``
    mentions it.
    """
    return {f"enable_{mode}": channel_finder_mode == mode for mode in VALID_CHANNEL_FINDER_MODES}


@pass_context
def _agent_brief(context, agent: Mapping[str, Any]) -> str:
    """The roster entry of *agent*, its delegation rendered over this template's context."""
    variables = context.get_all()
    return agent_brief(
        agent, lambda text: context.environment.from_string(text).render(**variables)
    )


def _fail(message: str) -> None:
    """Abort the render from inside a template.

    Registered as the ``fail`` global on the manager's Jinja environment so a
    template can refuse a case it has no branch for — ``{% else %}{{ fail(...)
    }}`` at the end of a chain — instead of quietly emitting nothing. Jinja
    otherwise has no way for a template to stop a render.
    """
    raise TemplateRuntimeError(message)


#: What the build README says of each facility source it finds, by
#: ``osprey_facility.source_tree`` slot name, in the order it lists them. A
#: slot the tree does not hold is not listed.
_FACILITY_TREE_NOTES: Mapping[str, str] = {
    "identity": "The facility's code and display name",
    "records": "places, devices, channels, groups, relations",
    "limits": "Write limits, one record per channel",
    "classes": "Device classes, their parents and aliases",
    "signals": "The signals and roles channels use",
    "documents": "The facility's documents and the system holding each",
    "policy": "Which document kind wins for each relation",
    "models": "Each simulated model, its engine and wiring",
    "decks": "The deck each model runs",
    "measurement": "The measurement kinds each model offers",
    "behaviours": "How each simulated channel starts, moves and responds",
    "scenarios": "Simulation scenarios, one YAML file each",
    "knowledge": "Markdown knowledge bundle",
    "benchmark_queries": "Benchmark query sources, one per channel-finder pipeline",
    "ariel_vocabulary": "Logbook shorthand -> the words entries use",
}


def _facility_tree_entries() -> list[tuple[str, str]]:
    """The tree's entries as ``(path, note)``, a directory with a trailing slash.

    Each noted slot is preceded by the directories it sits in, unnoted when
    no slot names them.
    """
    entries: list[tuple[str, str]] = []
    for name, note in _FACILITY_TREE_NOTES.items():
        where = source_tree.path(name)
        parts = where.split("/")
        for depth in range(1, len(parts)):
            group = "/".join(parts[:depth]) + "/"
            if all(path != group for path, _ in entries):
                entries.append((group, ""))
        is_file = source_tree.slot(name).kind == source_tree.FILE
        entries.append((where if is_file else f"{where}/", note))
    return entries


#: The column the tree's ``#`` notes start at.
_TREE_NOTE_COLUMN = 38


def _tree_line(text: str, note: str) -> str:
    return f"{text.ljust(_TREE_NOTE_COLUMN)}# {note}" if note else text


def facility_tree(facility_dir: Path) -> str:
    """The build README's drawing of the facility sources *facility_dir* holds.

    Only the slots of :data:`_FACILITY_TREE_NOTES` present on disk are
    drawn, so a deployment whose facility ships four files is shown four.

    Args:
        facility_dir: The deployment's ``facility/`` directory.

    Returns:
        The tree, one line per entry, headed by ``facility/``; empty when the
        directory does not exist.
    """
    if not facility_dir.is_dir():
        return ""
    present = [
        (path, note)
        for path, note in _facility_tree_entries()
        if (facility_dir / path.rstrip("/")).exists()
    ]
    lines = [_tree_line("facility/", "The facility's authored sources")]

    def draw(parent: str, prefix: str) -> None:
        children = [
            (path, note)
            for path, note in present
            if path != parent
            and path.startswith(parent)
            and "/" not in path[len(parent) :].rstrip("/")
        ]
        for index, (path, note) in enumerate(children):
            last = index == len(children) - 1
            name = path[len(parent) :]
            lines.append(_tree_line(f"{prefix}{'└── ' if last else '├── '}{name}", note))
            if path.endswith("/"):
                draw(path, prefix + ("    " if last else "│   "))

    draw("", "")
    return "\n".join(lines)


class TemplateManager:
    """Manages project templates and scaffolding.

    This class handles all template-related operations for creating new
    projects from bundled templates. It uses Jinja2 for template rendering
    and provides methods for project structure creation.

    Attributes:
        template_root: Path to osprey's bundled templates directory
        jinja_env: Jinja2 environment for template rendering
    """

    def __init__(self):
        """Initialize template manager with osprey templates.

        Discovers the template directory from the installed osprey package
        using importlib, which works both in development and after pip install.
        """
        self.template_root = self._get_template_root()
        self.jinja_env = Environment(
            loader=FileSystemLoader(str(self.template_root)),
            autoescape=select_autoescape(["html", "xml"]),
            keep_trailing_newline=True,
        )
        self.jinja_env.globals["fail"] = _fail
        self.jinja_env.globals["agent_brief"] = _agent_brief
        self.jinja_env.globals["agent_description"] = agent_description

    def _get_template_root(self) -> Path:
        """Get path to osprey templates directory.

        Returns:
            Path to the templates directory in the osprey package

        Raises:
            RuntimeError: If templates directory cannot be found
        """
        try:
            # Try to import osprey.templates to find its location
            import osprey.templates

            template_path = Path(osprey.templates.__file__).parent
            if template_path.exists():
                return template_path
        except (ImportError, AttributeError):
            pass  # Fall through to development fallback path below

        # Fallback for development: relative to this file
        fallback_path = Path(__file__).parent.parent.parent / "templates"
        if fallback_path.exists():
            return fallback_path

        raise RuntimeError(
            "Could not locate osprey templates directory. Ensure osprey is properly installed."
        )

    def render_template(self, template_path: str, context: dict[str, Any], output_path: Path):
        """Render a single template file.

        Args:
            template_path: Relative path to template within templates directory
            context: Dictionary of variables for template rendering
            output_path: Path where rendered output should be written

        Raises:
            jinja2.TemplateNotFound: If template file doesn't exist
            IOError: If output file cannot be written
        """
        _render_template(self.jinja_env, template_path, context, output_path)

    def list_app_templates(self) -> list[str]:
        """List available application templates.

        Returns:
            List of template names (directory names in templates/apps/)
        """
        apps_dir = self.template_root / "apps"
        if not apps_dir.exists():
            return []

        return sorted(
            [d.name for d in apps_dir.iterdir() if d.is_dir() and not d.name.startswith("_")]
        )

    def _generate_class_name(self, package_name: str) -> str:
        """Generate a PascalCase class name prefix from package name.

        Args:
            package_name: Python package name (e.g., "my_assistant")

        Returns:
            PascalCase class name prefix (e.g., "MyAssistant")
            Note: The template adds "RegistryProvider" suffix
        """
        # Convert snake_case to PascalCase
        words = package_name.split("_")
        return "".join(word.capitalize() for word in words)

    def create_project(
        self,
        project_name: str,
        output_dir: Path,
        repo_root: Path,
        data_bundle: str,
        context: dict[str, Any] | None = None,
        force: bool = False,
        artifacts: dict[str, list[str]] | None = None,
        facility_roots: "FacilityRoots | None" = None,
    ) -> Path:
        """Create complete project from template.

        This is the main entry point for project creation. It:
        1. Validates data bundle exists
        2. Creates project directory structure
        3. Renders and copies project files
        4. Copies service configurations
        5. Creates application code from template

        Args:
            project_name: Name of the project (e.g., "my-assistant")
            output_dir: Parent directory where project will be created
            repo_root: The deployment root. Every source the layout declares
                a render path for is copied from here into the project, with
                no Jinja rendering; a declared source absent on disk renders
                nothing.
            data_bundle: Data bundle — the ``apps/`` directory this render
                takes its artifact defaults from, along with the optional
                ``services/`` and ``machine_data/`` trees a bundle may ship.
                Required, with no fallback: which bundle a build renders is
                settled once, from the profile's preset lineage, by
                ``_render_project``. Not the source of the project's ``data/``:
                that is the declared sources under *repo_root*.
            context: Additional template context variables
            force: If True, skip existence check (used when caller already handled deletion)
            artifacts: Profile-driven artifact selection (hooks, skills, agents, etc.)
            facility_roots: The deployment's resolved facility roots. When they
                are mounted, the machine root's facts are copied into the
                project's ``data/facility`` beside the deployment's own content,
                so the render holds one facility tree as a single-tree
                deployment does. ``None`` (or a single tree) copies the declared
                sources alone.

        Returns:
            Path to created project directory

        Raises:
            ValueError: If data bundle doesn't exist or the project directory
                exists without ``force=True``.

        Note:
            ``default_provider`` is not defaulted here — callers must inject
            it via ``context``. ``osprey build`` enforces this at the CLI
            boundary (``click.UsageError``); internal callers that omit it
            produce an empty ``provider:`` in the rendered ``config.yml``,
            which the config loader rejects at project runtime.
        """
        # 1. Validate data bundle exists
        bundle_dir = self.template_root / "apps" / data_bundle
        if not bundle_dir.is_dir():
            app_templates = self.list_app_templates()
            raise ValueError(
                f"Template '{data_bundle}' not found. "
                f"Available templates: {', '.join(app_templates)}"
            )

        # 2. Setup project directory
        project_dir = output_dir / project_name
        if not force and project_dir.exists():
            raise ValueError(
                f"Directory '{project_dir}' already exists. "
                "Please choose a different project name or location."
            )

        if not project_dir.exists():
            project_dir.mkdir(parents=True)

        # 3. Prepare template context. The artifact fallback is resolved into
        # the local so the manifest-output filtering below reads the same
        # effective selection the context was built from.
        artifacts = self._effective_artifacts(data_bundle, artifacts)
        ctx = self._project_context(project_name, project_dir, context, artifacts)
        # What the README says of the web content follows what the deployment
        # holds: a section on a tree it does not ship would send its reader to
        # files that are not there.
        web_dir = repo_root / repo_layout.entry("web").path
        library_dir = repo_layout.child_path(web_dir, "web", "canopy-library")
        ctx.setdefault("ships_web", web_dir.is_dir())
        ctx.setdefault("ships_canopy_library", library_dir.is_dir())
        ctx.setdefault(
            "facility_tree", facility_tree(repo_root / repo_layout.entry("facility").path)
        )

        # 4. Create project structure
        scaffolding.create_project_structure(
            self.template_root,
            self.jinja_env,
            project_dir,
            ctx,
        )

        # 5. Copy a bundle-level services/ tree, if the bundle ships one.
        #    The framework's own service templates are copied by the build
        #    from the rendered config's `services.*` blocks instead
        #    (build_injectors._copy_service_templates), so nothing here reads
        #    what the project deploys. Skipped for an attached project
        #    (deploy_services: false), which scaffolds no services/ tree of its
        #    own — it connects to a stack another OSPREY project deployed on
        #    the same host.
        if ctx.get("deploy_services", True):
            bundle_services_dir = bundle_dir / repo_layout.entry("services").path
            if bundle_services_dir.is_dir():
                service_names = [d.name for d in bundle_services_dir.iterdir() if d.is_dir()]
                if service_names:
                    scaffolding.copy_services_selective(
                        self.template_root, project_dir, service_names
                    )

        # 6. Assemble data/ from the deployment's declared sources. This lands
        # before step 6b's benchmark queries and the Claude Code render in
        # step 7, which reads the rendered config.yml.
        scaffolding.copy_template_data(
            self.template_root,
            project_dir,
            ctx["package_name"],
            data_bundle,
            ctx,
            jinja_env=self.jinja_env,
            repo_root=repo_root,
            facility_roots=facility_roots,
        )

        # 6a. Copy machine_data/ if bundle provides it
        machine_data_src = bundle_dir / "machine_data"
        if machine_data_src.exists():
            machine_data_dst = project_dir / "machine_data"
            shutil.copytree(machine_data_src, machine_data_dst, dirs_exist_ok=True)
            logger.debug("Copied machine data to %s", machine_data_dst)

        # 7. Create Claude Code integration files
        # Load rendered config.yml so conditional sections (confluence, etc.)
        # are available to Claude Code templates (mcp.json.j2 and the instruction texts).
        config_file = project_dir / "config.yml"
        cc_cfg = {}
        rendered_config: dict = {}
        ctx.setdefault("facility_permissions", {})
        if config_file.exists():
            with open(config_file) as f:
                rendered_config = yaml_loader.safe_load(f) or {}
            rendered_config = resolve_env_vars(rendered_config)  # Match regen path
            # Claude Code explicit overrides
            cc_config = rendered_config.get("claude_code", {})
            cc_cfg = cc_config
            ctx["facility_permissions"] = cc_config.get("permissions", {})
            # Model provider resolution for init-time rendering
            from osprey.agent_runner.provider_env import ClaudeCodeModelResolver

            api_providers = rendered_config.get("api", {}).get("providers", {})
            try:
                model_spec = ClaudeCodeModelResolver.resolve(cc_config, api_providers)
            except ValueError:
                model_spec = None
            ctx["claude_code_model_spec"] = model_spec

            # System timezone for ARIEL tools
            system_config = rendered_config.get("system", {})
            ctx["system_timezone"] = system_config.get("timezone", "UTC")

            # The hierarchical index is written by the build after this first
            # render, and the build re-renders the agent files once it exists;
            # that pass embeds its hierarchy.
            ctx.setdefault("channel_finder_hierarchy", None)

        # The facility's display name is the caller's: the build hands it the
        # name its facility identity gives, and a render with no caller-supplied
        # name carries the project name, the identity a facility that authors
        # none is given.
        ctx.setdefault("facility_name", project_name)

        # Everything the Claude Code templates read out of config.yml, through
        # the same helper the build's own render path uses. Without it this path
        # left `control_system_write_tools` (and the declared-hook wiring)
        # undefined, and the non-strict Jinja environment rendered that as
        # nothing: a hook_config.json whose write-kill-switch list was empty,
        # with no error to say so. setdefault, so an explicit caller-supplied
        # value still wins.
        for key, value in claude_code.config_derived_context(rendered_config, project_dir).items():
            ctx.setdefault(key, value)

        # ...except the deny floor, which is NOT the caller's to soften. Every
        # other key above is project configuration a caller may legitimately
        # pre-empt; this one is the security floor settings.json renders into
        # permissions.deny (Bash and Edit among them). While it was a literal
        # inside settings.json.j2 no caller could reach it at all, and hoisting
        # it into the context must not quietly hand over that authority: under
        # setdefault a caller passing deny_defaults=[] would render a project
        # that denies nothing. Facilities widen or narrow the floor through
        # config.yml's claude_code.permissions (deny / remove_deny), which the
        # template applies on top of this list -- that is the supported route,
        # and it is auditable in the profile. Assigned, not setdefault, so the
        # framework wins; the build's own path (build_claude_code_context) gets
        # the same precedence from its ctx.update.
        ctx["deny_defaults"] = list(DENY_DEFAULTS)

        # Resolve servers and agents via the data-driven registry.
        from osprey.registry.mcp import (
            mixed_read_write_tools,
            plan_mode_denied_tools,
            resolve_agents,
            resolve_servers,
        )

        ctx["servers"] = resolve_servers(cc_cfg, ctx)
        ctx["agents"] = resolve_agents(cc_cfg, ctx, project_dir, ctx["servers"])
        ctx["enabled_servers"] = {s["name"] for s in ctx["servers"] if s["enabled"]}
        ctx["enabled_agents"] = {a["name"] for a in ctx["agents"] if a["enabled"]}
        # The render's read/write-MIXED tools, exactly as build_claude_code_context
        # computes them for the regen path. Both paths render hook_config.json, and
        # only the regen path runs that function: without this line a freshly BUILT
        # project shipped an empty mixed list beside a populated write-tool list,
        # while a rebuild of the same config shipped the real one. The consequence
        # is fail-closed (the middleware clamps python execute as if pure-write),
        # which is why nothing surfaced it — the Jinja environment is not strict, so
        # the difference is one safety file quietly saying "nothing is exempt".
        ctx["mixed_read_write_tools"] = mixed_read_write_tools(ctx["servers"])
        # The plan-mode deny list, derived exactly as build_claude_code_context
        # derives it, for the same reason.
        ctx["plan_mode_denied_tools"] = plan_mode_denied_tools(
            ctx["servers"], ctx.get("control_system_write_tools") or []
        )

        # Resolve allowed outputs from THIS render's effective artifact selection —
        # `artifacts` above, already the caller's own selection where it supplied
        # one and the data bundle's otherwise. Re-loading the bundle manifest here
        # would discard the caller's: a render inherits its host's data
        # bundle, so the bundle manifest is the HOST's selection, and a render
        # that drops an artifact by name would still have it allowed. Skills are
        # where that shows, being the one family copied on the strength of this set
        # alone (hooks gate inside their own templates, instruction pieces on
        # their conditions, agents are filtered just below), so the leak was
        # silent everywhere else.
        #
        # `is not None`, not truthiness: an empty selection is the deliberate
        # "this render selects nothing" of the fallback above, and must resolve to
        # the four config artifacts rather than fall back to a wider list.
        allowed_outputs = (
            manifest.resolve_manifest_outputs({"artifacts": artifacts})
            if artifacts is not None
            else None
        )

        # Filter agents to manifest (only generate agents the template declares)
        if allowed_outputs is not None:
            ctx["agents"] = [
                a for a in ctx["agents"] if f".claude/agents/{a['name']}.md" in allowed_outputs
            ]

        claude_code.create_claude_code_integration(
            self.template_root, self.jinja_env, project_dir, ctx, allowed_outputs
        )

        return project_dir

    def render_config(
        self,
        project_name: str,
        project_dir: Path,
        output_path: Path,
        context: dict[str, Any] | None = None,
        artifacts: dict[str, list[str]] | None = None,
    ) -> None:
        """Render only the ``config.yml`` that :meth:`create_project` would.

        Same framework template, same context — the derived keys of a render,
        before the profile's ``config:`` block is laid over them. ``osprey
        build`` uses it to read the deploying shape of an attached profile
        built alone: the hosting deployment such a profile is told about.

        No data bundle is involved: the framework template is the only
        ``config.yml.j2``, and the caller's *artifacts* is the whole artifact
        selection (there is no bundle manifest to fall back to).

        Args:
            project_name: Name of the project the context is built for.
            project_dir: Where the project would render (``project_root``
                in the context).
            output_path: Where the rendered ``config.yml`` is written.
            context: Additional template context variables.
            artifacts: Profile-driven artifact selection, as for
                :meth:`create_project`.

        Raises:
            ValueError: If the framework ships no ``config.yml.j2``.
        """
        ctx = self._project_context(project_name, project_dir, context, artifacts)
        scaffolding.render_project_config(self.template_root, self.jinja_env, output_path, ctx)

    def _effective_artifacts(
        self, data_bundle: str, artifacts: dict[str, list[str]] | None
    ) -> dict[str, list[str]] | None:
        """The artifact selection a render of *data_bundle* is made with.

        The caller's own selection where it supplied one — an explicit empty
        dict from ``osprey build`` means the profile deliberately selects
        nothing, and must not be overridden — and the data bundle's manifest
        otherwise. Every public entry point resolves this into its local
        before building the context, because the same value gates the
        manifest-output filtering after the render.
        """
        if artifacts is not None:
            return artifacts
        tmpl_manifest = manifest.load_template_manifest(data_bundle)
        if tmpl_manifest:
            selection: dict[str, list[str]] = tmpl_manifest.get("artifacts", {})
            return selection
        return None

    def _project_context(
        self,
        project_name: str,
        project_dir: Path,
        context: dict[str, Any] | None,
        artifacts: dict[str, list[str]] | None,
    ) -> dict[str, Any]:
        """The template context a project render is made with.

        The defaults every template may read, the caller's *context* over
        them, the ``osprey_ports`` table derived from whichever ``port_base``
        survives that merge, and the channel-finder flags derived from the
        artifact selection. What a rendered project records about where it
        came from is the PRESET, which the caller passes in *context*.

        Raises:
            BuildProfileError: If the channel-finder agent is selected with no
                valid ``channel_finder_mode``.
            ValueError: If the caller's ``port_base`` is outside the range a
                thousand-port block can start at.
        """
        package_name = project_name.replace("-", "_").lower()
        class_name = self._generate_class_name(package_name)

        # Detect current Python environment
        import sys

        current_python = sys.executable

        # Callers resolve the manifest fallback (_effective_artifacts) before
        # calling; *artifacts* here is already the effective selection.

        # Derive feature flags from artifact selections.
        selected_hooks = (artifacts or {}).get("hooks", [])
        selected_web_panels = (artifacts or {}).get("web_panels", [])

        ctx = {
            "project_name": project_name,
            "package_name": package_name,
            "app_display_name": project_name,  # Used in templates for display/documentation
            "app_class_name": class_name,  # Used in templates for class names
            "registry_class_name": class_name,  # Backward compatibility
            "project_description": f"{project_name} - Osprey Agent Application",
            "framework_version": manifest.get_framework_version(),
            "project_root": str(project_dir.absolute()),
            "current_python_env": current_python,  # Default; overridden by caller context
            # The preset the built profile records, for the templates that print
            # it. Defaulted to None — "this project is hand-written" — because a
            # programmatic caller has no profile to record one; `osprey build`
            # passes the profile's own answer in *context*, which overrides this
            # on the merge below and matches what the manifest is stamped with.
            "preset": None,
            "selected_hooks": selected_hooks,
            "selected_web_panels": selected_web_panels,
            # Enable-able builtin panel registry (single source of truth in
            # osprey.profiles.web_panels). Templates derive their enable list
            # from this so it can't drift from the real registry. sorted() for
            # deterministic rendered output.
            "builtin_panels": sorted(BUILTIN_PANELS),
            # No `env` key: the render reads nothing from `os.environ`, and
            # writes no `.env` at all — the deployment's one secret store is the
            # repo-root `.env`, outside this tree.
            # Provider API-key env vars, derived from the provider registry
            # (single source of truth in osprey.models.provider_registry) so
            # env.example.j2 can't drift from the real provider list.
            # Ordered list of {"provider", "var"} dicts; key-less providers
            # (ollama, vllm, …) are excluded.
            "provider_api_keys": scaffolding.provider_api_key_entries(),
            # Providers that require a base_url and ship no default: their
            # gateway is the deployment's own host, so .env.example names the
            # variable rather than leaving it to the documentation.
            "provider_base_urls": scaffolding.provider_base_url_entries(),
            # As with the keys: empty here, so a caller with no profile renders
            # them all uncommented; `osprey init` fills it in.
            "active_provider_base_url_vars": [],
            # The subset of the above this profile actually uses. Empty here so
            # a caller with no profile still renders the whole list uncommented;
            # `osprey init` fills it in and the rest drop below a divider.
            "active_provider_vars": [],
            # Deploy-minted service credentials, derived from the map the
            # deploy path mints from, so .env.example documents every one of
            # them. Ordered list of {"var", "services", "note"} dicts.
            "service_token_vars": scaffolding.service_token_var_entries(),
            # The build profile's `env:` block, documented in .env.example.
            # Defaulted here so a caller that has no profile (programmatic
            # create_project) still renders the file.
            "env_required": [],
            "env_defaults": {},
            # First port of this deployment's thousand-port block. The default
            # is right only for a caller that has no config to resolve one
            # from; `osprey build` resolves `deployment.port_base` off the
            # profile and hands the answer down in *context*, which overrides
            # this on the merge below.
            "port_base": DEFAULT_PORT_BASE,
            **(context or {}),
        }

        # The one place a template's ports are derived. Every framework host
        # port a template writes is `osprey_ports.<slot>`, computed here from
        # the base the caller resolved — so a template never spells a port
        # literal and never re-derives a base of its own.
        ctx["osprey_ports"] = layout_ports(ctx.get("port_base", DEFAULT_PORT_BASE))

        # Derive channel finder configuration when the channel-finder agent
        # is selected (either explicitly via build profile artifacts, or via
        # the preset-profile fallback above for programmatic callers).
        _profile_agents = (artifacts or {}).get("agents", [])
        if "channel-finder" in _profile_agents:
            channel_finder_mode = ctx.get("channel_finder_mode")
            if channel_finder_mode is None:
                raise BuildProfileError(
                    "channel_finder_mode is required when the channel-finder agent "
                    "is selected. Pin it in your profile "
                    "(e.g. `channel_finder_mode: hierarchical`), set it with "
                    "`osprey set channel_finder_mode=<paradigm>`, or pass "
                    "`--set channel_finder_mode=<paradigm>` to `osprey init`."
                )
            if channel_finder_mode not in VALID_CHANNEL_FINDER_MODES:
                raise BuildProfileError(
                    f"channel_finder_mode must be one of {VALID_CHANNEL_FINDER_MODES} "
                    f"(got {channel_finder_mode!r})"
                )
            from osprey.registry.mcp import CHANNEL_FINDER_TOOLS_BY_PIPELINE

            ctx.update(
                {
                    "channel_finder_mode": channel_finder_mode,
                    **_enable_flags(channel_finder_mode),
                    "default_pipeline": channel_finder_mode,
                    "channel_finder_pipeline": channel_finder_mode,
                    "channel_finder_tools": list(
                        CHANNEL_FINDER_TOOLS_BY_PIPELINE.get(channel_finder_mode, [])
                    ),
                }
            )

        return ctx

    def regenerate_claude_code(
        self,
        project_dir: Path,
        dry_run: bool = False,
        project_root_override: Path | str | None = None,
        runtime_venv_dir: Path | str | None = None,
        runtime_interpreter: str | None = None,
        pieces: Any = None,
    ) -> dict:
        """Regenerate Claude Code artifacts from current config.yml.

        Args:
            project_dir: Directory holding the ``config.yml`` and ``.claude/``
                being regenerated — the *render* (``<repo>/build``), not the
                repo root.
            dry_run: If True, report what would change without writing files
            project_root_override: The repo root the regenerated artifacts must
                name. Defaults to the repo *of the config being read*, resolved
                through :func:`osprey_connectors.workspace.repo_root_for_config` —
                see the note below. Pass it explicitly only to render for a
                root other than the one this render sits in.
            runtime_venv_dir: Directory holding the ``.venv`` the regenerated
                artifacts will launch from, when the render is written somewhere
                other than where it will run. Defaults to *project_dir* whenever
                the repo root is derived — the render is then both, and the note
                below says why the two have to be stated together.
            runtime_interpreter: The interpreter the regenerated artifacts must
                launch with, for a render destined for a machine this one cannot
                probe — a container image. Overrides the filesystem-derived
                answer; see :func:`osprey.cli.templates.claude_code.build_claude_code_context`.
            pieces: The deployment's instruction pieces, loaded once by the build
                for the login it renders; read from the repo when omitted — see
                :func:`osprey.cli.templates.claude_code.regenerate_claude_code`.

        Returns:
            Dict with 'changed' and 'unchanged' keys. Unless *dry_run*, the
            render's manifest ``file_checksums`` are re-taken afterwards.

        Note:
            The directory holding ``config.yml`` is not the project root. A
            rendered deployment lives one level down, at ``<repo>/build``, so
            taking the render for the root makes the registry's
            ``{project_root}/build/config.yml`` resolve to
            ``<repo>/build/build/config.yml`` — a file that does not exist —
            and every MCP server and hook that reads ``CONFIG_FILE`` fails on
            it. The default is derived through the same helper the *runtime*
            resolves a repo root with, so what a regen writes and what a
            running deployment computes cannot disagree.

            One rule covers both repo shapes, because they are the same shape:
            ``<repo>/build`` on a host and ``/app/<name>/build`` in a container
            (a container is a deployment repo in its own right). For a flat
            directory that holds its own ``config.yml`` the helper returns that
            directory, which is what this argument fell back to before.

            It follows that regen re-renders a deployment *where it lives*. It
            is deliberately not a relocation tool: rendering for a root other
            than the one on disk is a build concern, and those callers
            (``osprey build``, the container render, ``osprey status``) say so
            by passing the override.

            That is also why deriving the root states the venv's home in the
            same breath. Naming a ``project_root`` at all tells
            ``_derive_runtime_interpreter`` the render is destined for a machine
            this one cannot probe, so it stops looking for the project's own
            ``.venv`` — correct for a container render, wrong here, where the
            venv is ``<render>/.venv`` and is exactly what every MCP server must
            launch. The two answer different questions (*where the repo is*
            versus *what starts the processes*), so a caller that knows one
            still has to say the other.
        """
        if project_root_override is None:
            project_root_override = repo_root_for_config(
                Path(project_dir).absolute() / "config.yml"
            )
            if runtime_venv_dir is None:
                runtime_venv_dir = project_dir
        result = claude_code.regenerate_claude_code(
            self.template_root,
            self.jinja_env,
            project_dir,
            dry_run,
            project_root_override=project_root_override,
            runtime_venv_dir=runtime_venv_dir,
            runtime_interpreter=runtime_interpreter,
            pieces=pieces,
        )
        if not dry_run:
            # Every regen rewrites `.claude/` and `.mcp.json`; the manifest's
            # checksums must describe what it wrote, whoever called it (the
            # build, or a launch-time regen_if_drift).
            manifest.restamp_file_checksums(Path(project_dir))
        return result

    def regen_if_drift(self, project_dir: Path) -> list[str]:
        """Regenerate Claude Code artifacts only if they have drifted from config.

        Runs a dry-run first and performs a real regeneration only when something
        would actually change, so a launch that has nothing to do rewrites
        nothing: no artifact is re-emitted, and — the part that is visible to the
        operator — ``settings.json``'s mtime is not disturbed on a no-op. That
        mtime is the SessionStart drift hook's signal (see the stamp below), so
        touching it needlessly is not merely wasted work, it is noise in the one
        channel that reports real drift. Meanwhile a stale ``settings.json`` /
        ``.mcp.json`` is still brought back in sync after a ``config.yml`` edit.

        Args:
            project_dir: Root directory of the project (contains ``config.yml``
                and ``.claude/``).

        Returns:
            The list of regenerated artifact paths (empty when already in sync,
            or when the project has no rendered ``.claude/`` to re-sync — this is
            a re-sync operation, never a from-scratch bootstrap).
            Exceptions from the underlying regeneration propagate to the caller,
            which decides whether to fail open (web) or surface the error (CLI).
        """
        # Resolve symlinks so the rendered project_root — which regenerate_claude_code
        # derives from this very path — matches what `osprey build` baked in (build
        # resolves the path). Without this, a project built under a symlinked path
        # (e.g. /tmp → /private/tmp on macOS, or a container bind mount) reports a
        # phantom .mcp.json diff and re-renders on first regen.
        project_dir = Path(project_dir).resolve()
        settings_path = project_dir / ".claude" / "settings.json"
        if not settings_path.exists():
            return []
        preview = self.regenerate_claude_code(project_dir, dry_run=True)
        if not preview.get("changed"):
            # Verified in sync — stamp settings.json so the SessionStart drift
            # hook's mtime signal clears. Without this, a config.yml edit that
            # changes no artifact (a comment, a runtime-read field) would warn
            # at every session start until the next full `osprey build`.
            config_path = project_dir / "config.yml"
            try:
                if config_path.stat().st_mtime > settings_path.stat().st_mtime:
                    os.utime(settings_path)
            except OSError:
                pass
            return []
        result = self.regenerate_claude_code(project_dir)
        return list(result.get("changed", []))

    def generate_manifest(
        self,
        project_dir: Path,
        project_name: str,
        recorded_preset: str | None = None,
        context: dict[str, Any] | None = None,
        artifacts: dict[str, list[str]] | None = None,
        preset_name: str | None = None,
        profile_path: str | None = None,
    ) -> dict[str, Any]:
        """Generate ``.osprey-manifest.json`` for a freshly built project.

        Args:
            project_dir: Root directory of the created project.
            project_name: Name of the project.
            recorded_preset: Preset the built profile records; ``None`` for a
                hand-written profile that records none. Handed through
                untouched — a default applied here would be indistinguishable,
                to every later reader, from a preset the operator chose.
            context: Full context dict used during template rendering.
            artifacts: Profile-driven artifact selection.
            preset_name: Hyphenated preset name (if --preset was used).
            profile_path: Path string to positional profile (if used).

        Returns:
            Dictionary containing the manifest data that was written to file.
        """
        if context is None:
            context = {}
        return manifest.generate_manifest(
            self.template_root,
            self.jinja_env,
            project_dir,
            project_name,
            recorded_preset,
            context,
            artifacts=artifacts,
            preset_name=preset_name,
            profile_path=profile_path,
        )

    def copy_services(self, project_dir: Path):
        """Copy service configurations to project (flattened structure).

        Args:
            project_dir: Root directory of the project
        """
        scaffolding.copy_services(self.template_root, project_dir)
