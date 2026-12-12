"""Build Artifact Catalog — declarative catalog of all Claude Code build artifacts.

Each build artifact produced by ``osprey build``
is cataloged here with a canonical name, template path, output path, and
metadata.  The catalog enables:

* ``osprey scaffold list`` — show all artifacts and their override status
* ``osprey scaffold claim <name>`` — create an editable override copy
* Override resolution during ``_create_claude_code_integration()``
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class BuildArtifact:
    """A single build artifact managed by OSPREY.

    Attributes:
        canonical_name: Stable identifier, e.g. ``"agents/channel-finder"``.
        template_path: Relative to ``templates/<template_root>/``, e.g.
            ``"claude/agents/channel-finder.md.j2"``.
        output_path: Relative to project root, e.g.
            ``".claude/agents/channel-finder.md"``.
        description: Human-readable, shown in ``osprey scaffold list``.
        template_root: Subdirectory of ``templates/`` the ``template_path``
            resolves against — ``"claude_code"`` for prompt artifacts (the
            default), ``"services"`` for deploy-time service templates.
        is_directory: True when the artifact is a whole directory copied
            verbatim into the project (service compose templates), rather
            than a single rendered file.  Directory artifacts are never
            Jinja-rendered at build time — their ``.j2`` files are rendered
            later, by ``osprey up``.
        requires: The canonical names of the sibling rows this file imports
            or reads beside itself.  A build that ships this row ships those
            rows with it.
    """

    canonical_name: str
    template_path: str
    output_path: str
    description: str
    template_root: str = "claude_code"
    is_directory: bool = False
    requires: tuple[str, ...] = ()


@dataclass(frozen=True)
class LoneScript:
    """A packaged module copied out as one file and run by path, outside any build tree.

    The rows it requires are its closure: they are staged into one directory
    beside it, so its sibling imports resolve from that directory alone.

    Attributes:
        name: Stable identifier, e.g. ``"control-identity"``.
        module: The dotted module whose source file is the script.
        requires: The canonical names of the rows the script imports or reads
            beside itself.
    """

    name: str
    module: str
    requires: tuple[str, ...]


#: The lone-file scripts the deployment stages, each with its helper rows.
LONE_SCRIPTS: tuple[LoneScript, ...] = (
    LoneScript("control-identity", "osprey.deployment.control_identity", ("hooks/safety-file",)),
)


#: The one output path several artifacts render, one per render. Which of them
#: a deployment renders is the profile's ``claude_md_template:``.
INSTRUCTIONS_OUTPUT = "CLAUDE.md"

#: The render a deployment renders when its profile names none.
DEFAULT_CLAUDE_MD_TEMPLATE = "CLAUDE.md.j2"


def bundled_claude_md_templates() -> tuple[str, ...]:
    """Return the template of every bundled CLAUDE.md render, sorted."""
    return tuple(
        sorted(
            a.template_path
            for a in _get_default_artifacts()
            if a.output_path == INSTRUCTIONS_OUTPUT
        )
    )


def _get_default_artifacts() -> list[BuildArtifact]:
    """Return the declarative list of all known build artifacts."""
    return [
        # ── Top-level files ──────────────────────────────────────────
        BuildArtifact(
            canonical_name="claude-md",
            template_path="CLAUDE.md.j2",
            output_path="CLAUDE.md",
            description="CLAUDE.md project instructions (control-system render)",
        ),
        BuildArtifact(
            canonical_name="claude-md-logbook",
            template_path="CLAUDE.logbook.md.j2",
            output_path="CLAUDE.md",
            description="CLAUDE.md project instructions (logbook research)",
        ),
        BuildArtifact(
            canonical_name="claude-md-knowledge",
            template_path="CLAUDE.knowledge.md.j2",
            output_path="CLAUDE.md",
            description="CLAUDE.md project instructions (facility knowledge)",
        ),
        BuildArtifact(
            canonical_name="claude-md-channel-finder",
            template_path="CLAUDE.channel-finder.md.j2",
            output_path="CLAUDE.md",
            description="CLAUDE.md project instructions (channel finder)",
        ),
        BuildArtifact(
            canonical_name="mcp-json",
            template_path="mcp.json.j2",
            output_path=".mcp.json",
            description="MCP server configuration",
        ),
        BuildArtifact(
            canonical_name="settings-json",
            template_path="claude/settings.json.j2",
            output_path=".claude/settings.json",
            description="Claude Code permissions & hooks",
        ),
        BuildArtifact(
            canonical_name="statusline",
            template_path="claude/statusline.py",
            output_path=".claude/statusline.py",
            description="OSPREY statusline script",
        ),
        # ── Agents ───────────────────────────────────────────────────
        BuildArtifact(
            canonical_name="agents/channel-finder",
            template_path="claude/agents/channel-finder.md.j2",
            output_path=".claude/agents/channel-finder.md",
            description="Channel-finder sub-agent",
        ),
        BuildArtifact(
            canonical_name="agents/data-visualizer",
            template_path="claude/agents/data-visualizer.md.j2",
            output_path=".claude/agents/data-visualizer.md",
            description="Data visualization sub-agent",
        ),
        BuildArtifact(
            canonical_name="agents/logbook-search",
            template_path="claude/agents/logbook-search.md.j2",
            output_path=".claude/agents/logbook-search.md",
            description="Logbook search sub-agent",
        ),
        BuildArtifact(
            canonical_name="agents/logbook-deep-research",
            template_path="claude/agents/logbook-deep-research.md.j2",
            output_path=".claude/agents/logbook-deep-research.md",
            description="Logbook deep-research sub-agent",
        ),
        BuildArtifact(
            canonical_name="agents/facility-knowledge",
            template_path="claude/agents/facility-knowledge.md.j2",
            output_path=".claude/agents/facility-knowledge.md",
            description="Facility knowledge sub-agent",
        ),
        BuildArtifact(
            canonical_name="agents/facility-knowledge-graph",
            template_path="claude/agents/facility-knowledge-graph.md.j2",
            output_path=".claude/agents/facility-knowledge-graph.md",
            description="Facility knowledge graph sub-agent (structural Cypher queries)",
        ),
        BuildArtifact(
            canonical_name="agents/pyat-specialist",
            template_path="claude/agents/pyat-specialist.md.j2",
            output_path=".claude/agents/pyat-specialist.md",
            description="Lattice/optics computation sub-agent (pyAT)",
        ),
        # ── Rules ────────────────────────────────────────────────────
        BuildArtifact(
            canonical_name="rules/safety",
            template_path="claude/rules/safety.md.j2",
            output_path=".claude/rules/safety.md",
            description="Safety & tool confinement rules",
        ),
        BuildArtifact(
            canonical_name="rules/error-handling",
            template_path="claude/rules/error-handling.md",
            output_path=".claude/rules/error-handling.md",
            description="Error taxonomy & response protocols",
        ),
        BuildArtifact(
            canonical_name="rules/artifacts",
            template_path="claude/rules/artifacts.md",
            output_path=".claude/rules/artifacts.md",
            description="Artifact-first reuse rule",
        ),
        BuildArtifact(
            canonical_name="rules/facility",
            template_path="claude/rules/facility.md.j2",
            output_path=".claude/rules/facility.md",
            description="Operator guidance for the facility",
        ),
        BuildArtifact(
            canonical_name="rules/workflows",
            template_path="claude/rules/workflows.md",
            output_path=".claude/rules/workflows.md",
            description="Task planning, agent delegation, and parallel execution",
        ),
        BuildArtifact(
            canonical_name="rules/python-execution",
            template_path="claude/rules/python-execution.md",
            output_path=".claude/rules/python-execution.md",
            description="Python auto-execution workflow",
        ),
        BuildArtifact(
            canonical_name="rules/data-visualization",
            template_path="claude/rules/data-visualization.md.j2",
            output_path=".claude/rules/data-visualization.md",
            description="Matplotlib and plot artifact conventions (rendered only when the data-visualizer agent is disabled)",
        ),
        BuildArtifact(
            canonical_name="rules/control-system-safety",
            template_path="claude/rules/control-system-safety.md.j2",
            output_path=".claude/rules/control-system-safety.md",
            description="Control system safety rules (protocol-aware)",
        ),
        BuildArtifact(
            canonical_name="rules/test-ioc-safety",
            template_path="claude/rules/test-ioc-safety.md.j2",
            output_path=".claude/rules/test-ioc-safety.md",
            description="Test-IOC port isolation rules (rendered only for EPICS-family control systems)",
        ),
        BuildArtifact(
            canonical_name="rules/timezone",
            template_path="claude/rules/timezone.md.j2",
            output_path=".claude/rules/timezone.md",
            description="Facility timezone context for timestamp interpretation",
        ),
        # ── Hooks ────────────────────────────────────────────────────
        BuildArtifact(
            canonical_name="hooks/approval",
            template_path="claude/hooks/osprey_approval.py",
            output_path=".claude/hooks/osprey_approval.py",
            description="Human-approval gate hook",
            requires=(
                "hooks/hook-log",
                "hooks/plan-mode",
                "hooks/prompt-render",
                "hooks/safety-file",
                "hooks/target-state",
            ),
        ),
        BuildArtifact(
            canonical_name="hooks/plan-mode",
            template_path="claude/hooks/osprey_plan_mode.py",
            output_path=".claude/hooks/osprey_plan_mode.py",
            description="Refuses the tools that act while the session is in plan mode",
            requires=("hooks/hook-log",),
        ),
        BuildArtifact(
            canonical_name="hooks/writes-check",
            template_path="claude/hooks/osprey_writes_check.py",
            output_path=".claude/hooks/osprey_writes_check.py",
            description="Control-system write detection hook",
            requires=("hooks/hook-log", "hooks/target-state"),
        ),
        BuildArtifact(
            canonical_name="hooks/error-guidance",
            template_path="claude/hooks/osprey_error_guidance.py",
            output_path=".claude/hooks/osprey_error_guidance.py",
            description="Error-guidance injection hook",
            requires=("hooks/hook-log",),
        ),
        BuildArtifact(
            canonical_name="hooks/limits",
            template_path="claude/hooks/osprey_limits.py",
            output_path=".claude/hooks/osprey_limits.py",
            description="Channel limits validation hook",
            requires=("hooks/hook-log", "hooks/target-state"),
        ),
        BuildArtifact(
            canonical_name="hooks/notebook-update",
            template_path="claude/hooks/osprey_notebook_update.py",
            output_path=".claude/hooks/osprey_notebook_update.py",
            description="Notebook artifact update hook",
            requires=("hooks/hook-log",),
        ),
        BuildArtifact(
            canonical_name="hooks/cf-feedback-capture",
            template_path="claude/hooks/osprey_cf_feedback_capture.py",
            output_path=".claude/hooks/osprey_cf_feedback_capture.py",
            description="Channel finder feedback capture hook",
            requires=("hooks/hook-log", "hooks/safety-file"),
        ),
        BuildArtifact(
            canonical_name="hooks/hook-log",
            template_path="claude/hooks/osprey_hook_log.py",
            output_path=".claude/hooks/osprey_hook_log.py",
            description="Shared hook logging utility",
            requires=("hooks/hook-config", "hooks/safety-file"),
        ),
        BuildArtifact(
            canonical_name="hooks/target-state",
            template_path="claude/hooks/osprey_target_state.py",
            output_path=".claude/hooks/osprey_target_state.py",
            description="Shared control-system target-state reader",
            requires=("hooks/hook-log",),
        ),
        BuildArtifact(
            canonical_name="hooks/safety-file",
            template_path="claude/hooks/osprey_safety_file.py",
            output_path=".claude/hooks/osprey_safety_file.py",
            description="Shared atomic file-replace and group-shared directory helper",
        ),
        BuildArtifact(
            canonical_name="hooks/prompt-render",
            template_path="claude/hooks/osprey_prompt_render.py",
            output_path=".claude/hooks/osprey_prompt_render.py",
            description="Restricted approval-prompt renderer and input digest",
        ),
        BuildArtifact(
            canonical_name="hooks/notes-entries",
            template_path="claude/hooks/osprey_notes_entries.py",
            output_path=".claude/hooks/osprey_notes_entries.py",
            description="Notebook entry parser, note handles and the notes attribution sidecar",
        ),
        BuildArtifact(
            canonical_name="hooks/hook-config",
            template_path="claude/hooks/hook_config.json.j2",
            output_path=".claude/hooks/hook_config.json",
            description="Dynamic server prefix configuration for hooks",
        ),
        BuildArtifact(
            canonical_name="hooks/memory-guard",
            template_path="claude/hooks/osprey_memory_guard.py",
            output_path=".claude/hooks/osprey_memory_guard.py",
            description=(
                "PreToolUse gate for the file-writing tools the deny floor leaves "
                "reachable: Write into the Claude memory directory asks the person "
                "first, NotebookEdit is held to the agent-data artifacts and notebooks "
                "trees; its PostToolUse step attributes an approved note"
            ),
            requires=("hooks/hook-log", "hooks/notes-entries", "hooks/safety-file"),
        ),
        BuildArtifact(
            canonical_name="hooks/edit-guard",
            template_path="claude/hooks/osprey_edit_guard.py",
            output_path=".claude/hooks/osprey_edit_guard.py",
            description=(
                "PreToolUse gate for the Edit tool: refuses the agent's own configuration "
                "and every path executed code may not write; ships whenever a profile "
                "lifts Edit from the deny floor"
            ),
            requires=("hooks/hook-log",),
        ),
        BuildArtifact(
            canonical_name="hooks/code-review",
            template_path="claude/hooks/osprey_code_review.py",
            output_path=".claude/hooks/osprey_code_review.py",
            description=(
                "PreToolUse review of the code cells an agent writes with NotebookEdit, "
                "under the code_review config section"
            ),
            requires=("hooks/hook-log",),
        ),
        BuildArtifact(
            canonical_name="hooks/focus-validate",
            template_path="claude/hooks/osprey_focus_validate.py",
            output_path=".claude/hooks/osprey_focus_validate.py",
            description=(
                "UserPromptSubmit hook that injects the prompting session's gallery focus"
                " and pins, dropping stale artifact IDs"
            ),
            requires=("hooks/hook-log",),
        ),
        BuildArtifact(
            canonical_name="hooks/config-drift",
            template_path="claude/hooks/osprey_config_drift.py",
            output_path=".claude/hooks/osprey_config_drift.py",
            description="SessionStart hook that warns when config.yml drifted from generated artifacts",
            requires=("hooks/hook-config",),
        ),
        BuildArtifact(
            canonical_name="hooks/panels-context",
            template_path="claude/hooks/osprey_panels_context.py",
            output_path=".claude/hooks/osprey_panels_context.py",
            description="SessionStart hook that injects the web surface (chat/terminal), panel inventory and open tiles into agent context",
            requires=("hooks/safety-file",),
        ),
        BuildArtifact(
            canonical_name="hooks/workspace-delta",
            template_path="claude/hooks/osprey_workspace_delta.py",
            output_path=".claude/hooks/osprey_workspace_delta.py",
            description="UserPromptSubmit hook that reports web workspace changes since the agent's last turn",
            requires=("hooks/safety-file",),
        ),
        BuildArtifact(
            canonical_name="hooks/control-context",
            template_path="claude/hooks/osprey_control_context.py",
            output_path=".claude/hooks/osprey_control_context.py",
            description="Puts the active control target and each target's write state in front of the agent at session start and whenever it moved since its last turn",
            requires=("hooks/hook-log", "hooks/safety-file", "hooks/target-state"),
        ),
        BuildArtifact(
            canonical_name="hooks/turn-state",
            template_path="claude/hooks/osprey_turn_state.py",
            output_path=".claude/hooks/osprey_turn_state.py",
            description="Reports the agent's turn edges to the web terminal, so a view switch knows when the process is between turns, and keeps a CLI launch's transcript pointer current",
            requires=("hooks/hook-log", "hooks/safety-file"),
        ),
        BuildArtifact(
            canonical_name="hooks/watchdog-trigger",
            template_path="claude/hooks/osprey_watchdog_trigger.py",
            output_path=".claude/hooks/osprey_watchdog_trigger.py",
            description="UserPromptSubmit hook that hands each prompt to the deployment's watchdogs; ships whenever a watchdog is enabled",
        ),
        # ── Skills ──────────────────────────────────────────────────
        BuildArtifact(
            canonical_name="skills/session-report",
            template_path="claude/skills/session-report/SKILL.md",
            output_path=".claude/skills/session-report/SKILL.md",
            description="Session report generation skill",
        ),
        BuildArtifact(
            canonical_name="skills/session-report/reference",
            template_path="claude/skills/session-report/reference.md",
            output_path=".claude/skills/session-report/reference.md",
            description="CSS/JS reference patterns for session reports",
        ),
        BuildArtifact(
            canonical_name="skills/setup-mode",
            template_path="claude/skills/setup-mode/SKILL.md.j2",
            output_path=".claude/skills/setup-mode/SKILL.md",
            description="Configuration diagnostic and troubleshooting skill",
        ),
        BuildArtifact(
            canonical_name="skills/diagnose",
            template_path="claude/skills/diagnose/SKILL.md",
            output_path=".claude/skills/diagnose/SKILL.md",
            description="OSPREY infrastructure failure diagnosis skill",
        ),
        BuildArtifact(
            canonical_name="skills/demo-gallery",
            template_path="claude/skills/demo-gallery/SKILL.md",
            output_path=".claude/skills/demo-gallery/SKILL.md",
            description="Artifact Gallery demo showcase skill",
        ),
        BuildArtifact(
            canonical_name="skills/demo-ui",
            template_path="claude/skills/demo-ui/SKILL.md",
            output_path=".claude/skills/demo-ui/SKILL.md",
            description="Scripted web-workspace UI demonstration skill",
        ),
        BuildArtifact(
            canonical_name="skills/logbook-deep-research",
            template_path="claude/skills/logbook-deep-research/SKILL.md.j2",
            output_path=".claude/skills/logbook-deep-research/SKILL.md",
            description="Multi-phase logbook investigation skill",
        ),
        BuildArtifact(
            canonical_name="skills/writing-bluesky-plans",
            template_path="claude/skills/writing-bluesky-plans/SKILL.md",
            output_path=".claude/skills/writing-bluesky-plans/SKILL.md",
            description="Author, validate, and launch a session-tier Bluesky plan",
        ),
        BuildArtifact(
            canonical_name="skills/operating-bluesky-plans",
            template_path="claude/skills/operating-bluesky-plans/SKILL.md",
            output_path=".claude/skills/operating-bluesky-plans/SKILL.md",
            description="Stage, launch, and watch a registered Bluesky plan through the shared draft",
        ),
        BuildArtifact(
            canonical_name="skills/operating-optimizer",
            template_path="claude/skills/operating-optimizer/SKILL.md.j2",
            output_path=".claude/skills/operating-optimizer/SKILL.md",
            description="Draft an optimizer run for a person to start, then monitor, pause or cancel it; renders only with the optimizer server",
        ),
        BuildArtifact(
            canonical_name="skills/bluesky-plans",
            template_path="claude/skills/bluesky-plans/SKILL.md.j2",
            output_path=".claude/skills/bluesky-plans/SKILL.md",
            description="Index of the plans this deployment can run. The template renders an index built from the operator's own plan directory, so this artifact's framework hash tracks that directory: a claimed copy reports drift whenever a plan's docstring changes, not only when the framework template does.",
        ),
        BuildArtifact(
            canonical_name="skills/canopy-panel-builder",
            template_path="claude/skills/canopy-panel-builder/SKILL.md",
            output_path=".claude/skills/canopy-panel-builder/SKILL.md",
            description="Build, port and check CANOPY screens. The file is CANOPY's own skill, copied byte for byte from the canopy_mcp package, so it is never edited here: a new CANOPY release replaces it.",
        ),
        BuildArtifact(
            canonical_name="skills/canopy-operator",
            template_path="claude/skills/canopy-operator/SKILL.md",
            output_path=".claude/skills/canopy-operator/SKILL.md",
            description="Open, arrange, zoom and close what the operator's CANOPY window shows. The file is CANOPY's own skill, copied byte for byte from the canopy_mcp package, so it is never edited here: a new CANOPY release replaces it.",
        ),
        BuildArtifact(
            canonical_name="skills/canopy-screens",
            template_path="claude/skills/canopy-screens/SKILL.md.j2",
            output_path=".claude/skills/canopy-screens/SKILL.md",
            description="Which CANOPY screen shows which device: an index built from the project's screen library, its devices, collections and the tools' default views; renders only with the CANOPY panel",
        ),
        BuildArtifact(
            canonical_name="skills/pyaml-tools",
            template_path="claude/skills/pyaml-tools/SKILL.md.j2",
            output_path=".claude/skills/pyaml-tools/SKILL.md",
            description="Measure through pyaml_measure, read the model through model_response_matrix, read through pyAML; renders only when the build wrote a pyAML view",
        ),
        # ── Output Styles ────────────────────────────────────────────
        BuildArtifact(
            canonical_name="output-styles/control-operator",
            template_path="claude/output-styles/control-operator.md.j2",
            output_path=".claude/output-styles/control-operator.md",
            description="Communication style for the demo",
        ),
        # ── Service compose templates ────────────────────────────────
        # Directory artifacts: copied verbatim from templates/services/ into
        # <project>/services/<name>/ by `osprey build` (and `osprey init`),
        # then Jinja-rendered by `osprey up`.  Build refreshes them
        # from the framework unless claimed via `osprey scaffold claim`.
        BuildArtifact(
            canonical_name="services/postgresql",
            template_path="postgresql",
            output_path="services/postgresql",
            description="PostgreSQL + pgvector compose template (ARIEL store)",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/archiver_recorder",
            template_path="archiver_recorder",
            output_path="services/archiver_recorder",
            description="Archiver recorder compose template (runs on the VA image)",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/archive_job",
            template_path="archive_job",
            output_path="services/archive_job",
            description="Archive job compose template (one-shot jobs on the VA image)",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/mongodb",
            template_path="mongodb",
            output_path="services/mongodb",
            description="MongoDB compose template (archiver store)",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/event_dispatcher",
            template_path="event_dispatcher",
            output_path="services/event_dispatcher",
            description="Event-dispatcher compose template + image context",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/qmd",
            template_path="qmd",
            output_path="services/qmd",
            description="qmd search sidecar compose template + image context",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/dispatch_worker",
            template_path="dispatch_worker",
            output_path="services/dispatch_worker",
            description="Dispatch-worker compose template",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/nextcloud_bridge",
            template_path="nextcloud_bridge",
            output_path="services/nextcloud_bridge",
            description="Nextcloud Talk bridge compose template + image context",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/gchat_bridge",
            template_path="gchat_bridge",
            output_path="services/gchat_bridge",
            description="Google Chat bridge compose template + image context",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/teams_bridge",
            template_path="teams_bridge",
            output_path="services/teams_bridge",
            description="Microsoft Teams bridge compose template + image context",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/slack_bridge",
            template_path="slack_bridge",
            output_path="services/slack_bridge",
            description="Slack bridge compose template + image context",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/ariel_sync",
            template_path="ariel_sync",
            output_path="services/ariel_sync",
            description="ARIEL logbook mirror compose template",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/archive",
            template_path="archive",
            output_path="services/archive",
            description="Agent-record archive compose template",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/history",
            template_path="history",
            output_path="services/history",
            description="History page (across-users agent record) compose template",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/app_runtime",
            template_path="app_runtime",
            output_path="services/app_runtime",
            description="Application runtime compose template (runtime: osprey containers)",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/agent_record",
            template_path="agent_record",
            output_path="services/agent_record",
            description="Agent record service compose template + ClickHouse config",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/bluesky",
            template_path="bluesky",
            output_path="services/bluesky",
            description="Bluesky bridge compose template + image context",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/bluesky_web",
            template_path="bluesky_web",
            output_path="services/bluesky_web",
            description="Bluesky operator-facing web sidecar compose template",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/optimizer",
            template_path="optimizer",
            output_path="services/optimizer",
            description="Optimizer service compose template + image context",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/optimizer_web",
            template_path="optimizer_web",
            output_path="services/optimizer_web",
            description="Optimizer operator-facing web sidecar compose template",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/change_proposals",
            template_path="change_proposals",
            output_path="services/change_proposals",
            description="Change-proposals service compose template + image context",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/live_switches",
            template_path="live_switches",
            output_path="services/live_switches",
            description="Live-switches service compose template + image context",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/graphdb",
            template_path="graphdb",
            output_path="services/graphdb",
            description="Graph store compose template + seed corpus (Neo4j)",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/virtual_accelerator",
            template_path="virtual_accelerator",
            output_path="services/virtual_accelerator",
            description="Virtual Accelerator soft-IOC compose template + image context",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/model_solver",
            template_path="model_solver",
            output_path="services/model_solver",
            description="Model solver compose template (solves on the virtual accelerator's image)",
            template_root="services",
            is_directory=True,
        ),
        BuildArtifact(
            canonical_name="services/server_fleet",
            template_path="server_fleet",
            output_path="services/server_fleet",
            description="server fleet service compose template (the fleet snapshot refresher)",
            template_root="services",
            is_directory=True,
        ),
    ]


class BuildArtifactCatalog:
    """Catalog of all known Claude Code build artifacts.

    Usage::

        catalog = BuildArtifactCatalog.default()
        artifact = catalog.get("agents/channel-finder")
        for name in catalog.all_names():
            print(name)
        BuildArtifactCatalog.default(claude_md_template="CLAUDE.logbook.md.j2")
    """

    def __init__(
        self,
        artifacts: list[BuildArtifact],
        *,
        claude_md_template: str = DEFAULT_CLAUDE_MD_TEMPLATE,
        lone_scripts: Iterable[LoneScript] = (),
    ) -> None:
        self._by_name: dict[str, BuildArtifact] = {a.canonical_name: a for a in artifacts}
        self._lone_scripts: dict[str, LoneScript] = {s.name: s for s in lone_scripts}
        self._claude_md_template = claude_md_template
        # An output path has exactly one artifact, except CLAUDE.md, which has one
        # per render and resolves to the render the catalog was built for.
        self._by_output: dict[str, BuildArtifact] = {}
        renders: list[BuildArtifact] = []
        for a in artifacts:
            if a.output_path == INSTRUCTIONS_OUTPUT:
                renders.append(a)
                continue
            existing = self._by_output.get(a.output_path)
            if existing is not None:
                raise ValueError(
                    f"Build artifacts '{existing.canonical_name}' and '{a.canonical_name}' "
                    f"both render '{a.output_path}'; an output path has one artifact"
                )
            self._by_output[a.output_path] = a
        if renders:
            chosen = next((a for a in renders if a.template_path == claude_md_template), None)
            if chosen is None:
                known = ", ".join(sorted(a.template_path for a in renders))
                raise ValueError(
                    f"claude_md_template '{claude_md_template}' is not a bundled "
                    f"CLAUDE.md render; name one of: {known}"
                )
            self._by_output[INSTRUCTIONS_OUTPUT] = chosen
        for a in artifacts:
            unknown = [name for name in a.requires if name not in self._by_name]
            if unknown:
                raise ValueError(
                    f"Build artifact '{a.canonical_name}' requires "
                    f"{', '.join(repr(name) for name in unknown)}, which no build artifact is named"
                )
        for script in self._lone_scripts.values():
            unknown = [name for name in script.requires if name not in self._by_name]
            if unknown:
                raise ValueError(
                    f"Lone script '{script.name}' requires "
                    f"{', '.join(repr(name) for name in unknown)}, which no build artifact is named"
                )
            # A closure file is copied verbatim beside the script, so a template
            # anywhere in it would ship unrendered.
            templates = sorted(
                name
                for name in self.closure(script.requires)
                if self._by_name[name].template_path.endswith(".j2")
            )
            if templates:
                raise ValueError(
                    f"Lone script '{script.name}' requires "
                    f"{', '.join(repr(name) for name in templates)} through its closure, "
                    f"which is a template; a lone script's closure is copied verbatim"
                )

    @classmethod
    def default(
        cls, *, claude_md_template: str = DEFAULT_CLAUDE_MD_TEMPLATE
    ) -> BuildArtifactCatalog:
        """Create a catalog populated with the default artifact list.

        Args:
            claude_md_template: The render template ``CLAUDE.md`` resolves to,
                as the profile's ``claude_md_template:`` names it.
        """
        return cls(
            _get_default_artifacts(),
            claude_md_template=claude_md_template,
            lone_scripts=LONE_SCRIPTS,
        )

    @property
    def claude_md_template(self) -> str:
        """The render this catalog resolves ``CLAUDE.md`` to."""
        return self._claude_md_template

    def get(self, name: str) -> BuildArtifact | None:
        """Look up an artifact by canonical name."""
        return self._by_name.get(name)

    def get_by_output(self, output_path: str) -> BuildArtifact | None:
        """Look up an artifact by its output path (relative to project root).

        For ``CLAUDE.md`` the answer is the render this catalog was built for.
        """
        return self._by_output.get(output_path)

    def closure(self, names: Iterable[str]) -> frozenset[str]:
        """*names* plus every row they require, transitively.

        Args:
            names: Canonical names; a name no row carries is kept and followed
                no further.
        """
        seen: set[str] = set()
        pending = list(names)
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            artifact = self._by_name.get(name)
            if artifact is not None:
                pending.extend(artifact.requires)
        return frozenset(seen)

    def files_beside(self, name: str, templates_dir: Path) -> dict[str, Path]:
        """The files that make up lone script *name*, keyed by the file name each is staged as.

        The script's own source file, located without importing its module, plus
        the template file of every row in its closure.

        Args:
            name: The lone script's name.
            templates_dir: The bundled templates directory; each row's
                ``template_root`` and ``template_path`` are resolved below it.

        Raises:
            KeyError: If no lone script is named *name*.
        """
        import importlib.util
        from pathlib import Path

        script = self._lone_scripts[name]
        spec = importlib.util.find_spec(script.module)
        if spec is None or spec.origin is None:
            raise KeyError(
                f"Lone script '{name}' names module {script.module!r}, which has no file"
            )
        origin = Path(spec.origin)
        files = {origin.name: origin}
        for row_name in sorted(self.closure(script.requires)):
            row = self._by_name[row_name]
            files[Path(row.output_path).name] = (
                templates_dir / row.template_root / row.template_path
            )
        return files

    def helpers(self) -> frozenset[str]:
        """The rows some other row requires: they ship as a closure, never selected."""
        return frozenset(name for a in self._by_name.values() for name in a.requires)

    def all_artifacts(self) -> list[BuildArtifact]:
        """Return all artifacts in registration order."""
        return list(self._by_name.values())

    def all_names(self) -> list[str]:
        """Return all canonical names, sorted."""
        return sorted(self._by_name.keys())

    @property
    def categories(self) -> set[str]:
        """Return the set of all artifact categories (derived from canonical name prefixes)."""
        return {name.split("/")[0] if "/" in name else "config" for name in self._by_name}
