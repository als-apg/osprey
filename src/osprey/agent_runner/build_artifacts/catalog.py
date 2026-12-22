"""Build Artifact Catalog — declarative catalog of all Claude Code build artifacts.

Each build artifact produced by ``osprey build``
is cataloged here with a canonical name, template path, output path, and
metadata.  The catalog enables:

* ``osprey scaffold list`` — show all artifacts and their override status
* ``osprey scaffold claim <name>`` — create an editable override copy
* Override resolution during ``_create_claude_code_integration()``
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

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
        requires: The canonical names of the sibling rows this file imports,
            reads beside itself or points the reader at.  A build that ships
            this row ships those rows with it.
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


def _get_default_artifacts() -> list[BuildArtifact]:
    """Return the declarative list of all known build artifacts."""
    return [
        # ── Top-level files ──────────────────────────────────────────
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
        # Instruction piece sources: composed into CLAUDE.md in this order.
        BuildArtifact(
            canonical_name="rules/control-assistant",
            template_path="claude/rules/control-assistant.md",
            output_path=".claude/rules/control-assistant.md",
            description="The control-system login's role: operate and analyze the control system through its tools",
        ),
        BuildArtifact(
            canonical_name="rules/logbook-assistant",
            template_path="claude/rules/logbook-assistant.md",
            output_path=".claude/rules/logbook-assistant.md",
            description="The logbook login's role, its ARIEL tools and how it searches",
        ),
        BuildArtifact(
            canonical_name="rules/knowledge-assistant",
            template_path="claude/rules/knowledge-assistant.md",
            output_path=".claude/rules/knowledge-assistant.md",
            description="The knowledge login's role, and which of its three sources answers what",
        ),
        BuildArtifact(
            canonical_name="rules/channel-finder-assistant",
            template_path="claude/rules/channel-finder-assistant.md",
            output_path=".claude/rules/channel-finder-assistant.md",
            description="The channel-finder login's role: resolve descriptions to channel addresses",
        ),
        BuildArtifact(
            canonical_name="rules/identity",
            template_path="claude/rules/identity.md",
            output_path=".claude/rules/identity.md",
            description="Who the assistant is; verify first, and flag anything a tool did not back",
        ),
        BuildArtifact(
            canonical_name="rules/helper-roster",
            template_path="claude/rules/helper-roster.md",
            output_path=".claude/rules/helper-roster.md",
            description="The helpers this login enables, what each is for and how to route work to it",
            requires=("skills/reported-events",),
        ),
        BuildArtifact(
            canonical_name="rules/control-system-directory",
            template_path="claude/rules/control-system-directory.md",
            output_path=".claude/rules/control-system-directory.md",
            description="How to read the control system's own channel directory (rendered only with the channel-directory server)",
        ),
        BuildArtifact(
            canonical_name="rules/measurements",
            template_path="claude/rules/measurements.md",
            output_path=".claude/rules/measurements.md",
            description="Measure only through pyaml_measure, and open the pyaml-tools skill first; correct through pyaml_correct, then pyaml_apply (rendered only with a pyAML view)",
            requires=("skills/pyaml-tools",),
        ),
        BuildArtifact(
            canonical_name="rules/single-pass-models",
            template_path="claude/rules/single-pass-models.md",
            output_path=".claude/rules/single-pass-models.md",
            description="Questions about what a served single-pass model serves are answered from its channels (rendered only when one is served)",
        ),
        BuildArtifact(
            canonical_name="rules/context-management",
            template_path="claude/rules/context-management.md",
            output_path=".claude/rules/context-management.md",
            description="Reusing earlier results, saved datasets and channel addresses within a session",
        ),
        BuildArtifact(
            canonical_name="rules/safety",
            template_path="claude/rules/safety.md",
            output_path=".claude/rules/safety.md",
            description="Safety & tool confinement rules",
        ),
        BuildArtifact(
            canonical_name="rules/error-handling",
            template_path="claude/rules/error-handling.md",
            output_path=".claude/rules/error-handling.md",
            description="The short error protocol: report, never fix or work around; partial answers",
        ),
        BuildArtifact(
            canonical_name="rules/error-diagnosis",
            template_path="claude/rules/error-diagnosis.md",
            output_path=".claude/rules/error-diagnosis.md",
            description="Points the main session at the diagnose skill when a tool or helper fails",
            requires=("skills/diagnose",),
        ),
        BuildArtifact(
            canonical_name="rules/artifacts",
            template_path="claude/rules/artifacts.md",
            output_path=".claude/rules/artifacts.md",
            description="Points the main session at the artifacts skill",
            requires=("skills/artifacts",),
        ),
        BuildArtifact(
            canonical_name="rules/facility",
            template_path="claude/rules/facility.md",
            output_path=".claude/rules/facility.md",
            description="The operator's own guidance for working at the facility",
        ),
        BuildArtifact(
            canonical_name="rules/facility-tools",
            template_path="claude/rules/facility-tools.md",
            output_path=".claude/rules/facility-tools.md",
            description="Where facility knowledge and the build's facts come from: the knowledge bundle and facility_description, never memory",
        ),
        BuildArtifact(
            canonical_name="rules/workflows",
            template_path="claude/rules/workflows.md",
            output_path=".claude/rules/workflows.md",
            description="Task list and parallel execution",
        ),
        BuildArtifact(
            canonical_name="rules/control-system-safety",
            template_path="claude/rules/control-system-safety.md",
            output_path=".claude/rules/control-system-safety.md",
            description="Control system safety core: only osprey.runtime reaches hardware, no raw clients, the write switch",
            requires=("skills/control-system-connections", "skills/test-ioc-safety"),
        ),
        BuildArtifact(
            canonical_name="rules/target-roster",
            template_path="claude/rules/target-roster.md.j2",
            output_path=".claude/rules/target-roster.md",
            description="How far the login's write tier goes, and which control target the login is on",
        ),
        BuildArtifact(
            canonical_name="rules/opcua-safety",
            template_path="claude/rules/opcua-safety.md",
            output_path=".claude/rules/opcua-safety.md",
            description="The OPC UA refusal: no raw OPC UA client, no method calls (rendered only for OPC UA control systems)",
        ),
        BuildArtifact(
            canonical_name="rules/timezone",
            template_path="claude/rules/timezone.md",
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
            description="SessionStart hook that injects the signed-in user, the web surface (chat/terminal), panel inventory and open tiles into agent context",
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
            canonical_name="skills/artifacts",
            template_path="claude/skills/artifacts/SKILL.md.j2",
            output_path=".claude/skills/artifacts/SKILL.md",
            description="Artifact gallery reuse, creation, focus and hand-backs; Python execution and plots (the plotting part only without the data-visualizer helper)",
        ),
        BuildArtifact(
            canonical_name="skills/control-system-connections",
            template_path="claude/skills/control-system-connections/SKILL.md.j2",
            output_path=".claude/skills/control-system-connections/SKILL.md",
            description="Per-connection detail of control-system reads and writes, and which tool or queue fits a request; renders only with the controls server",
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
            canonical_name="skills/test-ioc-safety",
            template_path="claude/skills/test-ioc-safety/SKILL.md.j2",
            output_path=".claude/skills/test-ioc-safety/SKILL.md",
            description="Test-IOC port isolation; renders only for EPICS-family control systems",
        ),
        BuildArtifact(
            canonical_name="skills/reported-events",
            template_path="claude/skills/reported-events/SKILL.md.j2",
            output_path=".claude/skills/reported-events/SKILL.md",
            description="Investigating a reported event through both the logbook and the archived telemetry; renders only with the channel-finder and a logbook helper",
        ),
        BuildArtifact(
            canonical_name="skills/pyaml-tools",
            template_path="claude/skills/pyaml-tools/SKILL.md.j2",
            output_path=".claude/skills/pyaml-tools/SKILL.md",
            description="Measure through pyaml_measure, correct through pyaml_correct and pyaml_apply, read the model through model_response_matrix, read through pyAML; renders only when the build wrote a pyAML view and the Python server is on",
        ),
        # ── Output Styles ────────────────────────────────────────────
        BuildArtifact(
            canonical_name="output-styles/control-operator",
            template_path="claude/output-styles/control-operator.md",
            output_path=".claude/output-styles/control-operator.md",
            description="The control-system operator's voice, plain language, epistemic discipline and data formatting",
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
    """

    def __init__(
        self,
        artifacts: list[BuildArtifact],
        *,
        lone_scripts: Iterable[LoneScript] = (),
    ) -> None:
        self._by_name: dict[str, BuildArtifact] = {a.canonical_name: a for a in artifacts}
        self._lone_scripts: dict[str, LoneScript] = {s.name: s for s in lone_scripts}
        # An output path has exactly one artifact.
        self._by_output: dict[str, BuildArtifact] = {}
        for a in artifacts:
            existing = self._by_output.get(a.output_path)
            if existing is not None:
                raise ValueError(
                    f"Build artifacts '{existing.canonical_name}' and '{a.canonical_name}' "
                    f"both render '{a.output_path}'; an output path has one artifact"
                )
            self._by_output[a.output_path] = a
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
    def default(cls) -> BuildArtifactCatalog:
        """Create a catalog populated with the default artifact list."""
        return cls(_get_default_artifacts(), lone_scripts=LONE_SCRIPTS)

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
        """The hook helpers other rows require: they ship as a closure, never selected.

        A skill an always-on pointer requires ships the same way but stays
        selectable: naming it in a profile's ``skills:`` is redundant, not wrong.
        """
        return frozenset(
            name for a in self._by_name.values() for name in a.requires if name.startswith("hooks/")
        )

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


# ── Instruction pieces ───────────────────────────────────────────────────
#
# Every instruction text the build ships is composed of pieces. The piece is
# the unit the build places, the pieces record lists, the settings page shows
# and a text change request edits; ``instruction_pieces()`` is the one lookup
# all of them read.

#: Who reads a piece in one of its homes: everyone (main session and every
#: helper), the main session only, or one helper (``helper:<agent>``).
PIECE_AUDIENCES = ("everyone", "main")
#: When a reader reads a piece: loaded at start, or opened on demand (a skill).
PIECE_READS = ("always", "on-demand")
#: Authored pieces are prose, editable and template-free; generated pieces are
#: text computed by code from named settings.
PIECE_KINDS = ("authored", "generated")
#: The single-word homes a piece is placed into; ``helper:<agent>`` and
#: ``skill:<name>`` are the parametrised ones.
PIECE_HOMES = ("claude-md", "output-style")
#: Who owns a piece's text; ``app:<app>`` and ``person:<user>`` are parametrised.
PIECE_OWNERS = ("osprey", "deployment")

#: The closed set of named fill-ins an authored source may carry as ``{name}``,
#: each filled from the render context, to the setting its value comes from.
#: Any other brace in prose stays literal.
PIECE_PLACEHOLDERS: Mapping[str, str] = MappingProxyType(
    {
        "facility_name": "facility_name",
        "simulator_dir": "simulator directory",
        "handback_label": "the helper the text is composed for",
        "agent_data_root": "agent_data_root",
        "absent_node": "the channel finder's name for a missing level",
        "ring_deck_path": "simulation models served with a deck",
        "line_deck_path": "simulation models served with a deck",
        "line_deck_beta": "simulation models served with a deck",
        "line_deck_alpha": "simulation models served with a deck",
        "line_deck_dispersion": "simulation models served with a deck",
        "line_deck_closed_orbit": "simulation models served with a deck",
        "protocol_name": "control_system_transport",
        "protocol_long": "control_system_transport",
        "pyaml_dir": "pyaml_dir",
        "pyaml_correcting_kinds": "facility_facts",
        "pyaml_grouping_kinds": "facility_facts",
        "system_timezone": "system.timezone",
        "channel_directory_tools": "the channel-directory server's tools",
        "single_pass_models": "facility_facts",
        "lattice_tools": "the Lattice panel's tools",
        "hierarchy_levels": "channel_finder hierarchy",
        "levels_left_out": "channel_finder hierarchy",
        "ring_deck_models": "simulation models served with a deck",
        "level_path": "facility facts",
        "line_deck_models": "simulation models served with a deck",
    }
)

#: The control-system transports with a protocol of their own: its short and its long name.
_PROTOCOL_NAMES: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "ca": ("EPICS", "EPICS Channel Access"),
        "doocs": ("DOOCS", "DOOCS"),
        "tango": ("Tango", "Tango Controls"),
        "opcua": ("OPC UA", "OPC UA"),
    }
)
#: The transports that name no protocol: the generic words stand for it.
_GENERIC_TRANSPORTS = (None, "in_process")


_PIECE_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
_JINJA_MARKERS = ("{{", "{%", "{#")


#: The render-context key that is true for a web-terminal login whose render
#: reads the shared base text (its login file leaves ``seed_base`` on).
WEB_TERMINAL_BASE_KEY = "web_terminal_base"


#: The render-context key naming the helper whose prompt is being composed
#: (:func:`helper_context`); unset outside a helper's composition.
HELPER_NAME_KEY = "helper_name"

#: The label a helper's hand-back reply opens with, by helper.
HANDBACK_LABELS: Mapping[str, str] = MappingProxyType({"channel-finder": "Channels found"})
#: The hand-back label of every helper :data:`HANDBACK_LABELS` does not name.
DEFAULT_HANDBACK_LABEL = "Results"

#: The channel-finder paradigms; each has prompt pieces of its own.
CHANNEL_FINDER_MODES = ("middle_layer", "hierarchical", "in_context", "graph")

#: The helpers that file their answer with ``submit_response`` and hand back a
#: pointer to it: the homes of the shared hand-back pieces.
HANDBACK_HELPERS = (
    "facility-knowledge",
    "logbook-search",
    "logbook-deep-research",
    "facility-knowledge-graph",
    "channel-finder",
    "pyat-specialist",
)
#: The helpers that search the logbook.
LOGBOOK_HELPERS = ("logbook-search", "logbook-deep-research")


def helper_context(ctx: Mapping[str, Any], helper: str) -> dict[str, Any]:
    """*ctx* as the prompt of *helper* is composed from: its name and hand-back label added."""
    return {
        **ctx,
        HELPER_NAME_KEY: helper,
        "handback_label": HANDBACK_LABELS.get(helper, DEFAULT_HANDBACK_LABEL),
    }


def _servers(ctx: Mapping[str, Any]) -> Collection[str]:
    return ctx.get("enabled_servers") or ()


def _helpers(ctx: Mapping[str, Any]) -> Collection[str]:
    return ctx.get("enabled_agents") or ()


def _logbook_login(ctx: Mapping[str, Any]) -> bool:
    """No control server, the logbook (ARIEL) server on."""
    return "controls" not in _servers(ctx) and "ariel" in _servers(ctx)


def _knowledge_login(ctx: Mapping[str, Any]) -> bool:
    """No control or logbook server, the facility-knowledge server on."""
    servers = _servers(ctx)
    return (
        "controls" not in servers
        and "ariel" not in servers
        and "osprey_facility_knowledge" in servers
    )


def _channel_finder_login(ctx: Mapping[str, Any]) -> bool:
    """No control, logbook or knowledge server; the channel-finder helper on."""
    servers = _servers(ctx)
    return (
        "controls" not in servers
        and "ariel" not in servers
        and "osprey_facility_knowledge" not in servers
        and "channel-finder" in _helpers(ctx)
    )


def _control_login(ctx: Mapping[str, Any]) -> bool:
    """Every login that is none of the narrower tiers."""
    return not (_logbook_login(ctx) or _knowledge_login(ctx) or _channel_finder_login(ctx))


def _helper_enabled(name: str) -> Callable[[Mapping[str, Any]], bool]:
    def predicate(ctx: Mapping[str, Any]) -> bool:
        return name in _helpers(ctx)

    predicate.__doc__ = f"The {name} helper is on."
    return predicate


def _any_helper(names: Iterable[str]) -> Callable[[Mapping[str, Any]], bool]:
    names = tuple(names)

    def predicate(ctx: Mapping[str, Any]) -> bool:
        return any(name in _helpers(ctx) for name in names)

    return predicate


def _channel_finder_mode(mode: str) -> Callable[[Mapping[str, Any]], bool]:
    def predicate(ctx: Mapping[str, Any]) -> bool:
        return "channel-finder" in _helpers(ctx) and ctx.get("channel_finder_mode") == mode

    predicate.__doc__ = f"The channel-finder helper is on, in its {mode} paradigm."
    return predicate


def _graph_snapshot(ctx: Mapping[str, Any]) -> bool:
    """A helper that queries the knowledge graph is on: the graph helper, or the
    channel finder in its graph paradigm. Composing one helper's prompt, only
    that helper counts."""
    helper = ctx.get(HELPER_NAME_KEY)
    graph_helper = helper in (None, "facility-knowledge-graph") and (
        "facility-knowledge-graph" in _helpers(ctx)
    )
    finder = helper in (None, "channel-finder") and _channel_finder_mode("graph")(ctx)
    return graph_helper or finder


def _logbook_research(ctx: Mapping[str, Any]) -> bool:
    """A reader of the shared logbook-research text is there. Composing a
    helper's prompt, a logbook helper is on; in the logbook-deep-research
    skill, the skill's own gate decides whether the file exists."""
    return ctx.get(HELPER_NAME_KEY) is None or _any_helper(LOGBOOK_HELPERS)(ctx)


def _channel_directory(ctx: Mapping[str, Any]) -> bool:
    """The control system's channel-directory server is on."""
    return "channel-directory" in _servers(ctx)


def _ticked(names: Any) -> str:
    """*names* as a template lists them: each in backticks, a comma between."""
    return ", ".join(f"`{name}`" for name in names or ())


def _served_models(ctx: Mapping[str, Any]) -> list[Any]:
    """The models the facility serves, in its order."""
    return [model for model in _facts(ctx, "models") or () if _truthy(_value(model, "simulated"))]


def _single_pass_models(ctx: Mapping[str, Any]) -> list[Any]:
    """The names of the single-pass models the facility serves, in its order."""
    return [
        _value(model, "name") for model in _served_models(ctx) if _value(model, "periodic") is False
    ]


def _lattice_tools(ctx: Mapping[str, Any]) -> list[Any]:
    """The Lattice panel's read tools, when the panel is shown."""
    if "lattice" not in (ctx.get("shown_panels") or ()):
        return []
    return list((ctx.get("app_read_tools") or {}).get("lattice") or ())


def _single_pass_case(*, lattice: bool, pyat: bool) -> Callable[[Mapping[str, Any]], bool]:
    def predicate(ctx: Mapping[str, Any]) -> bool:
        return (
            "controls" in _servers(ctx)
            and bool(_single_pass_models(ctx))
            and bool(_lattice_tools(ctx)) is lattice
            and ("pyat-specialist" in _helpers(ctx)) is pyat
        )

    return predicate


def _levels_left_out(ctx: Mapping[str, Any]) -> list[Any]:
    """The hierarchy levels, the last aside, a channel-finder selection may leave out."""
    hierarchy = ctx.get("channel_finder_hierarchy")
    if not hierarchy:
        return []
    required = _value(hierarchy, "required_tree_levels")
    if required is _UNSET:
        return []
    return [level for level in _value(hierarchy, "hierarchy_levels")[:-1] if level not in required]


def _listed(names: Any) -> str:
    """*names* in backticks, as a sentence lists them: commas, "and" before the last."""
    ticked = [f"`{name}`" for name in names or ()]
    return " and ".join(filter(None, (", ".join(ticked[:-1]), *ticked[-1:])))


def _unloadable_models(ctx: Mapping[str, Any]) -> list[Any]:
    """The names of the served models whose engine pyAT cannot load."""
    return [
        _value(model, "name")
        for model in _served_models(ctx)
        if _value(model, "engine") not in ("pyat", "texture")
    ]


def _decks(ctx: Mapping[str, Any], *, periodic: bool) -> list[Any]:
    """The served decks that are periodic (ring), or single-pass (line)."""
    return [
        deck
        for deck in ctx.get("served_decks") or ()
        if (_field(deck, "periodic") is not False) is periodic
    ]


def _decks_beside(*, periodic: bool, many: bool) -> Callable[[Mapping[str, Any]], bool]:
    """Both kinds of deck are served, and one (or more than one) of the kind *periodic* names."""

    def predicate(ctx: Mapping[str, Any]) -> bool:
        own, other = _decks(ctx, periodic=periodic), _decks(ctx, periodic=not periodic)
        return (
            "pyat-specialist" in _helpers(ctx)
            and bool(other)
            and (len(own) > 1 if many else len(own) == 1)
        )

    return predicate


def _facts(ctx: Mapping[str, Any], name: str) -> Any:
    """The facility facts' field *name*; ``None`` when the facts or the field are not set."""
    facts = ctx.get("facility_facts")
    value = _value(facts, name) if facts is not None else _UNSET
    return None if value is _UNSET else value


def _finder_classes(mode: str, *, held: bool) -> Callable[[Mapping[str, Any]], bool]:
    """The channel finder is on in *mode*, and the build holds a device class (or none)."""

    def predicate(ctx: Mapping[str, Any]) -> bool:
        return _channel_finder_mode(mode)(ctx) and bool(_facts(ctx, "device_classes")) is held

    return predicate


def _field(row: Any, name: str) -> Any:
    return row.get(name) if isinstance(row, Mapping) else getattr(row, name, None)


def _roster(ctx: Mapping[str, Any]) -> bool:
    """A helper of the roster is on."""
    return any(_field(agent, "enabled") for agent in ctx.get("agents") or ())


def _line_decks(ctx: Mapping[str, Any]) -> bool:
    """The pyAT helper is on and serves a single-pass (line) deck."""
    return "pyat-specialist" in _helpers(ctx) and bool(_decks(ctx, periodic=False))


def _periodic_decks(ctx: Mapping[str, Any]) -> bool:
    """The pyAT helper is on and serves a periodic (ring) deck."""
    return "pyat-specialist" in _helpers(ctx) and bool(_decks(ctx, periodic=True))


def _canopy_screens(ctx: Mapping[str, Any]) -> set[bool]:
    """Which screens the CANOPY library holds: detail screens (True), main screens (False)."""
    screens = _field(ctx.get("canopy_screen_guide"), "screens") or ()
    return {bool(_field(screen, "sub_screen")) for screen in screens}


#: The closed table of named conditions a piece may carry, each a callable over
#: the render context. A condition acts only at a piece's boundary.
PREDICATES: Mapping[str, Callable[[Mapping[str, Any]], bool]] = MappingProxyType(
    {
        "control-login": _control_login,
        "logbook-login": _logbook_login,
        "knowledge-login": _knowledge_login,
        "channel-finder-login": _channel_finder_login,
        "not-knowledge-login": lambda ctx: not _knowledge_login(ctx),
        "controls-server": lambda ctx: "controls" in _servers(ctx),
        "opcua-controls": lambda ctx: (
            "controls" in _servers(ctx) and ctx.get("control_system_transport") == "opcua"
        ),
        "python-server": lambda ctx: "python" in _servers(ctx),
        "python-plotting": lambda ctx: (
            "python" in _servers(ctx) and "data-visualizer" not in _helpers(ctx)
        ),
        "ariel-sql-tool": lambda ctx: bool(ctx.get("ariel_sql_tool")),
        "logbook-research": _logbook_research,
        "logbook-research-attachment-view": lambda ctx: (
            _logbook_research(ctx) and bool(ctx.get("ariel_attachment_view"))
        ),
        "logbook-login-sql": lambda ctx: _logbook_login(ctx) and bool(ctx.get("ariel_sql_tool")),
        "logbook-login-attachment-view": lambda ctx: (
            _logbook_login(ctx) and bool(ctx.get("ariel_attachment_view"))
        ),
        "logbook-login-no-attachment-view": lambda ctx: (
            _logbook_login(ctx) and not ctx.get("ariel_attachment_view")
        ),
        "no-ariel-sql-tool": lambda ctx: not ctx.get("ariel_sql_tool"),
        "bluesky-no-plan-listing": lambda ctx: ctx.get("bluesky_plan_index") is None,
        "bluesky-plan-listing-empty": lambda ctx: (
            ctx.get("bluesky_plan_index") is not None
            and not _field(ctx["bluesky_plan_index"], "rows")
        ),
        "bluesky-plan-listing-rows": lambda ctx: (
            ctx.get("bluesky_plan_index") is not None
            and bool(_field(ctx["bluesky_plan_index"], "rows"))
        ),
        "bluesky-plan-dir-unreadable": lambda ctx: (
            ctx.get("bluesky_plan_index") is not None
            and bool(_field(ctx["bluesky_plan_index"], "unreadable_dirs"))
        ),
        "pyaml-correcting-kinds": lambda ctx: bool(_pyaml_kinds_with("corrector_roles")(ctx)),
        "pyaml-grouping-kinds": lambda ctx: bool(_pyaml_kinds_with("takes_by")(ctx)),
        "settings-draft-offered": lambda ctx: bool(ctx.get("settings_draft_offered")),
        "no-settings-draft": lambda ctx: not ctx.get("settings_draft_offered"),
        **{
            f"transport-{transport}": (
                lambda t: lambda ctx: ctx.get("control_system_transport") == t
            )(transport)
            for transport in _PROTOCOL_NAMES
        },
        "transport-protocol": lambda ctx: ctx.get("control_system_transport") in _PROTOCOL_NAMES,
        "transport-generic": lambda ctx: (
            "control_system_transport" in ctx
            and ctx["control_system_transport"] in _GENERIC_TRANSPORTS
        ),
        "canopy-tools-or-collections": lambda ctx: bool(
            _field(ctx.get("canopy_screen_guide"), "tools")
            or _field(ctx.get("canopy_screen_guide"), "collections")
        ),
        "canopy-no-screens": lambda ctx: not _field(ctx.get("canopy_screen_guide"), "screens"),
        "canopy-detail-screens": lambda ctx: _canopy_screens(ctx) == {True, False},
        "canopy-only-detail-screens": lambda ctx: _canopy_screens(ctx) == {True},
        "channel-directory-server": _channel_directory,
        "channel-directory-channel-finder": lambda ctx: (
            _channel_directory(ctx) and "channel-finder" in _helpers(ctx)
        ),
        "channel-directory-no-channel-finder": lambda ctx: (
            _channel_directory(ctx) and "channel-finder" not in _helpers(ctx)
        ),
        "channel-directory-fleet": lambda ctx: (
            _channel_directory(ctx) and bool(ctx.get("channel_directory_fleet"))
        ),
        "channel-directory-health-channels": lambda ctx: (
            _channel_directory(ctx)
            and not ctx.get("channel_directory_fleet")
            and "controls" in _servers(ctx)
        ),
        "channel-directory-server-page": lambda ctx: (
            _channel_directory(ctx)
            and not ctx.get("channel_directory_fleet")
            and "controls" not in _servers(ctx)
        ),
        "single-pass-models": _single_pass_case(lattice=False, pyat=False),
        "single-pass-models-lattice": _single_pass_case(lattice=True, pyat=False),
        "single-pass-models-pyat": _single_pass_case(lattice=False, pyat=True),
        "single-pass-models-lattice-pyat": _single_pass_case(lattice=True, pyat=True),
        "channel-finder-hierarchy-known": lambda ctx: (
            _channel_finder_mode("hierarchical")(ctx) and bool(ctx.get("channel_finder_hierarchy"))
        ),
        "channel-finder-hierarchy-unknown": lambda ctx: (
            _channel_finder_mode("hierarchical")(ctx) and not ctx.get("channel_finder_hierarchy")
        ),
        "channel-finder-hierarchy-no-level-left-out": lambda ctx: (
            _channel_finder_mode("hierarchical")(ctx) and not _levels_left_out(ctx)
        ),
        "channel-finder-hierarchy-levels-left-out": lambda ctx: (
            _channel_finder_mode("hierarchical")(ctx) and bool(_levels_left_out(ctx))
        ),
        "pyat-every-model-loadable": lambda ctx: (
            "pyat-specialist" in _helpers(ctx) and not _unloadable_models(ctx)
        ),
        "pyat-unloadable-models": lambda ctx: (
            "pyat-specialist" in _helpers(ctx) and bool(_unloadable_models(ctx))
        ),
        "pyat-one-ring-deck-beside-lines": _decks_beside(periodic=True, many=False),
        "pyat-ring-decks-beside-lines": _decks_beside(periodic=True, many=True),
        "pyat-one-line-deck-beside-rings": _decks_beside(periodic=False, many=False),
        "pyat-line-decks-beside-rings": _decks_beside(periodic=False, many=True),
        "pyat-single-pass-served": lambda ctx: (
            "pyat-specialist" in _helpers(ctx) and bool(_single_pass_models(ctx))
        ),
        "channel-finder-middle-layer-classes": _finder_classes("middle_layer", held=True),
        "channel-finder-middle-layer-no-classes": _finder_classes("middle_layer", held=False),
        "channel-finder-hierarchical-classes": _finder_classes("hierarchical", held=True),
        "channel-finder-hierarchical-no-classes": _finder_classes("hierarchical", held=False),
        "channel-finder-in-context-classes": _finder_classes("in_context", held=True),
        "channel-finder-in-context-no-classes": _finder_classes("in_context", held=False),
        "channel-finder-in-context-table": lambda ctx: (
            _channel_finder_mode("in_context")(ctx)
            and bool(_facts(ctx, "device_classes") or _value(_facts(ctx, "vocabulary"), "roles"))
        ),
        "bluesky-server": lambda ctx: "bluesky" in _servers(ctx),
        "no-bluesky-server": lambda ctx: "bluesky" not in _servers(ctx),
        "workspace-server": lambda ctx: "osprey_workspace" in _servers(ctx),
        "no-workspace-server": lambda ctx: "osprey_workspace" not in _servers(ctx),
        "pyaml-measure": lambda ctx: (
            bool(ctx.get("pyaml_view_present")) and "python" in _servers(ctx)
        ),
        "target-switch": lambda ctx: (
            "controls" in _servers(ctx) and bool(ctx.get("target_switch_enabled"))
        ),
        "timezone-set": lambda ctx: bool(ctx.get("system_timezone")),
        "web-terminal-base": lambda ctx: bool(ctx.get(WEB_TERMINAL_BASE_KEY)),
        **{
            f"channel-finder-{mode.replace('_', '-')}": _channel_finder_mode(mode)
            for mode in CHANNEL_FINDER_MODES
        },
        "channel-finder-directory": lambda ctx: (
            "channel-finder" in _helpers(ctx) and "channel-directory" in _servers(ctx)
        ),
        "handback-helper": _any_helper(HANDBACK_HELPERS),
        "logbook-helper": _any_helper(LOGBOOK_HELPERS),
        "logbook-attachment-view": lambda ctx: (
            _any_helper(LOGBOOK_HELPERS)(ctx) and bool(ctx.get("ariel_attachment_view"))
        ),
        "graph-snapshot": _graph_snapshot,
        "pyat-periodic-decks": _periodic_decks,
        "pyat-line-decks": _line_decks,
        "pyat-no-line-decks": lambda ctx: (
            "pyat-specialist" in _helpers(ctx) and not _line_decks(ctx)
        ),
        "helper-roster": _roster,
        "logbook-search-attachment-view": lambda ctx: (
            "logbook-search" in _helpers(ctx) and bool(ctx.get("ariel_attachment_view"))
        ),
        "logbook-deep-research-attachment-view": lambda ctx: (
            "logbook-deep-research" in _helpers(ctx) and bool(ctx.get("ariel_attachment_view"))
        ),
        "logbook-deep-research-sql": lambda ctx: (
            "logbook-deep-research" in _helpers(ctx) and bool(ctx.get("ariel_sql_tool"))
        ),
        **{
            f"{name}-helper": _helper_enabled(name)
            for name in (
                a.canonical_name.removeprefix("agents/")
                for a in _get_default_artifacts()
                if a.canonical_name.startswith("agents/")
            )
        },
    }
)


@dataclass(frozen=True)
class PieceReader:
    """One reader of a piece: who reads it, where it stands, and when.

    Attributes:
        reader: ``"everyone"``, ``"main"`` or ``"helper:<agent>"``.
        home: The text the piece is placed into for this reader:
            ``"claude-md"``, ``"output-style"``, ``"helper:<agent>"`` or
            ``"skill:<name>"``. A helper reads its own home and no other reader does.
        read: ``"always"`` (when the reader starts) or ``"on-demand"`` (when
            the main session opens the skill).
        after: The piece this one stands straight after in *home*; ``None``
            when it stands there where it stands in the catalog.
    """

    reader: str
    home: str
    read: str = "always"
    after: str | None = None


def piece_readers(audience: str, read: str, homes: Iterable[str]) -> tuple[PieceReader, ...]:
    """One reader per home: a helper's home is read by that helper, any other by *audience*."""
    return tuple(
        PieceReader(home if home.startswith("helper:") else audience, home, read) for home in homes
    )


@dataclass(frozen=True)
class InstructionPiece:
    """One unit of instruction text.

    Attributes:
        name: Unique kebab-case name; the page item and the request handle.
        kind: ``"authored"`` (prose, editable, template-free) or
            ``"generated"`` (computed by code from named settings).
        condition: A name from :data:`PREDICATES`, or ``None`` for always.
        readers: Who reads the piece: each reader with its home, its position
            there and its reading time. Shared text is one piece with several
            readers; a piece of one text has one.
        source: The piece's source, relative to ``templates/claude_code/``.
        description: The piece's help sentence on the settings page.
        safety: True for a safety piece; a change to it is a strict line.
        owner: ``"osprey"``, ``"deployment"``, ``"app:<app>"`` or ``"person:<user>"``.
        settings: The settings a generated piece is computed from.
        continues: The name of the piece whose text this one continues: its
            text follows that piece's with nothing put between them
            (:func:`join_piece_texts`). ``None`` for a piece that starts a
            text of its own.
        blank_lines_after: The blank lines the build puts after the piece's
            text when it joins the parts (:func:`joined_piece_text`): a text
            file cannot end in one.
    """

    name: str
    kind: str
    condition: str | None
    readers: tuple[PieceReader, ...]
    source: str
    description: str
    safety: bool = False
    owner: str = "osprey"
    settings: tuple[str, ...] = ()
    continues: str | None = None
    blank_lines_after: int = 0

    @property
    def homes(self) -> tuple[str, ...]:
        """The homes the piece is placed into, one per reader."""
        return tuple(reader.home for reader in self.readers)

    def reader(self, home: str) -> PieceReader | None:
        """The piece's reader in *home*; ``None`` when it is not placed there."""
        return next((reader for reader in self.readers if reader.home == home), None)


def home_orders(pieces: Iterable[InstructionPiece]) -> dict[str, tuple[str, ...]]:
    """The piece names of each home, in the order they stand there.

    A piece stands in a home where it stands in *pieces*, unless its reader
    there names the piece it stands straight after (:attr:`PieceReader.after`).

    Raises:
        ValueError: A reader stands after a piece that is not in its home.
    """
    orders: dict[str, list[str]] = {}
    moved: list[tuple[str, PieceReader]] = []
    for piece in pieces:
        for reader in piece.readers:
            if reader.after is None:
                orders.setdefault(reader.home, []).append(piece.name)
            else:
                moved.append((piece.name, reader))
    for name, reader in moved:
        order = orders.setdefault(reader.home, [])
        if reader.after not in order:
            raise ValueError(
                f"Instruction piece {name!r}: in {reader.home} it stands after "
                f"{reader.after!r}, which is not placed there"
            )
        order.insert(order.index(reader.after) + 1, name)
    return {home: tuple(order) for home, order in orders.items()}


def joined_piece_text(piece: InstructionPiece, text: str) -> str:
    """*text* as *piece* joins the parts: with its blank lines after it, unless it is blank."""
    if piece.blank_lines_after and text.strip():
        return text + "\n" * piece.blank_lines_after
    return text


def join_piece_texts(parts: Iterable[tuple[str, str | None, str]]) -> str:
    """Join piece texts in placement order into the text a reader is given.

    Each text ends in a newline and a blank line separates it from the next,
    except that a piece continuing another (:attr:`InstructionPiece.continues`)
    follows the text before it with nothing between, when that text is the
    piece it continues or an earlier continuation of the same piece. A blank
    text drops out.

    Args:
        parts: ``(name, continues, text)`` of each placed piece, in order.

    Returns:
        The joined text; empty when every text is blank.
    """
    blocks: list[str] = []
    head: str | None = None
    for name, continues, text in parts:
        if not text.strip():
            continue
        if blocks and continues is not None and continues == head:
            blocks[-1] += text
        else:
            blocks.append(text)
            head = continues or name
    return "\n".join(t if t.endswith("\n") else t + "\n" for t in blocks)


def authored_text_problems(text: str) -> list[str]:
    """Why *text* cannot be an authored source; empty when it can.

    An authored source is copied verbatim and never run through Jinja: a
    Jinja delimiter in it is refused. Braces in prose stay legal; only the
    names in :data:`PIECE_PLACEHOLDERS` are ever filled. The catalog, the
    build and the text judge all check with this one function.
    """
    return [
        f"it carries the Jinja delimiter {marker!r}; an authored piece is copied verbatim"
        for marker in _JINJA_MARKERS
        if marker in text
    ]


def fill_placeholders(text: str, ctx: Mapping[str, Any]) -> str:
    """Fill the closed set of named placeholders in *text* from *ctx*.

    A brace that names no placeholder, or one *ctx* does not set, is left as is.
    """

    def fill(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in _COMPUTED_FILL_INS:
            value = _COMPUTED_FILL_INS[key](ctx)
            if value is not None:
                return str(value)
        elif key in PIECE_PLACEHOLDERS and ctx.get(key) is not None:
            return str(ctx[key])
        return match.group(0)

    return _PLACEHOLDER.sub(fill, text)


_UNSET = object()


def _value(obj: Any, name: str) -> Any:
    """*obj*'s field *name* as a template reads it: an item, else an attribute."""
    if isinstance(obj, Mapping):
        return obj.get(name, _UNSET)
    return getattr(obj, name, _UNSET)


def _shown(value: Any) -> str:
    """*value* as a template prints it: nothing when it is not set."""
    return "" if value is _UNSET else str(value)


def _first_deck(ctx: Mapping[str, Any], *, periodic: bool) -> Any:
    return next(iter(_decks(ctx, periodic=periodic)), _UNSET)


def _line_twiss(name: str) -> Callable[[Mapping[str, Any]], str | None]:
    def value(ctx: Mapping[str, Any]) -> str | None:
        deck = _first_deck(ctx, periodic=False)
        if deck is _UNSET:
            return None
        twiss = _value(deck, "twiss_in")
        return "" if twiss is _UNSET or twiss is None else _shown(_value(twiss, name))

    return value


def _deck_path(*, periodic: bool) -> Callable[[Mapping[str, Any]], str | None]:
    def value(ctx: Mapping[str, Any]) -> str | None:
        deck = _first_deck(ctx, periodic=periodic)
        return None if deck is _UNSET else _shown(_value(deck, "path"))

    return value


def _protocol(index: int) -> Callable[[Mapping[str, Any]], str]:
    def value(ctx: Mapping[str, Any]) -> str:
        transport = ctx.get("control_system_transport", _UNSET)
        if transport in _GENERIC_TRANSPORTS:
            return "Control System"
        if transport in _PROTOCOL_NAMES:
            return _PROTOCOL_NAMES[transport][index]
        from jinja2 import TemplateRuntimeError

        raise TemplateRuntimeError(
            f"control-system-connections: no rule block for transport {_shown(transport)}"
        )

    return value


def _by_name(items: Iterable[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
    return sorted(items, key=lambda item: item[0].lower() if isinstance(item[0], str) else item[0])


def _pyaml_kinds(ctx: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """The measurement kinds of the deployment's pyAML views, by name: each
    kind's block from the first model, by name, that allows it."""
    kinds: dict[str, Any] = {}
    for _, record in _by_name((_facts(ctx, "measurement_models") or {}).items()):
        own = _value(record, "kinds")
        for kind, block in _by_name((own or {}).items() if own is not _UNSET else ()):
            kinds.setdefault(kind, block)
    return _by_name(kinds.items())


def _truthy(value: Any) -> bool:
    return value is not _UNSET and bool(value)


def _pyaml_kinds_with(field: str) -> Callable[[Mapping[str, Any]], str]:
    def value(ctx: Mapping[str, Any]) -> str:
        from jinja2.utils import htmlsafe_json_dumps

        named = [kind for kind, block in _pyaml_kinds(ctx) if _truthy(_value(block, field))]
        return " and ".join(str(htmlsafe_json_dumps(kind)).replace('"', "`") for kind in named)

    return value


def _absent_node(ctx: Mapping[str, Any]) -> str:  # noqa: ARG001 - a fill-in reads the context
    from osprey.facility.views.channel_finder import ABSENT

    return ABSENT


#: The fill-ins whose value is computed from the render context rather than
#: read from the context key of their own name.
_COMPUTED_FILL_INS: Mapping[str, Callable[[Mapping[str, Any]], Any]] = MappingProxyType(
    {
        "absent_node": _absent_node,
        "channel_directory_tools": lambda ctx: _ticked(ctx.get("channel_directory_tools")),
        "single_pass_models": lambda ctx: _ticked(_single_pass_models(ctx)),
        "lattice_tools": lambda ctx: _ticked(_lattice_tools(ctx)),
        "hierarchy_levels": lambda ctx: (
            _shown(_value(ctx["channel_finder_hierarchy"], "hierarchy_levels"))
            if ctx.get("channel_finder_hierarchy")
            else None
        ),
        "levels_left_out": lambda ctx: _listed(_levels_left_out(ctx)),
        "level_path": lambda ctx: "".join(
            f"`{level}` \u2192 " for level in _facts(ctx, "hierarchy_levels") or ()
        ),
        "ring_deck_models": lambda ctx: ", ".join(
            f"`{_shown(_value(deck, 'model'))}`" for deck in _decks(ctx, periodic=True)
        ),
        "line_deck_models": lambda ctx: ", ".join(
            f"`{_shown(_value(deck, 'model'))}`" for deck in _decks(ctx, periodic=False)
        ),
        "ring_deck_path": _deck_path(periodic=True),
        "line_deck_path": _deck_path(periodic=False),
        **{
            f"line_deck_{name}": _line_twiss(name)
            for name in ("beta", "alpha", "dispersion", "closed_orbit")
        },
        "protocol_name": _protocol(0),
        "protocol_long": _protocol(1),
        "pyaml_dir": lambda ctx: _shown(ctx.get("pyaml_dir", _UNSET)),
        "pyaml_correcting_kinds": _pyaml_kinds_with("corrector_roles"),
        "pyaml_grouping_kinds": _pyaml_kinds_with("takes_by"),
    }
)


class InstructionPieceCatalog:
    """The validated, ordered list of instruction pieces, and its lookup.

    Args:
        pieces: The pieces, in placement order.
        helpers: The helper names a ``helper:<agent>`` audience or home may name.
        skills: The skill names a ``skill:<name>`` home may name.
        templates_dir: The ``templates/claude_code`` directory; when given,
            every authored source is read and held template-free.

    Raises:
        ValueError: Naming the offending piece, when a row is malformed.
    """

    def __init__(
        self,
        pieces: Iterable[InstructionPiece],
        *,
        helpers: Iterable[str],
        skills: Iterable[str],
        templates_dir: Path | None = None,
    ) -> None:
        self._pieces = tuple(pieces)
        self._helpers = frozenset(helpers)
        self._skills = frozenset(skills)
        self._by_name: dict[str, InstructionPiece] = {}
        for piece in self._pieces:
            if piece.name in self._by_name:
                raise ValueError(f"Instruction piece {piece.name!r} is named twice")
            self._by_name[piece.name] = piece
            problems = self._row_problems(piece)
            if piece.kind == "authored" and templates_dir is not None:
                problems += self._source_problems(piece, templates_dir)
            if problems:
                raise ValueError(f"Instruction piece {piece.name!r}: " + "; ".join(problems))
        self._orders = home_orders(self._pieces)
        for piece in self._pieces:
            problem = self._continues_problem(piece)
            if problem:
                raise ValueError(f"Instruction piece {piece.name!r}: {problem}")

    def _continues_problem(self, piece: InstructionPiece) -> str | None:
        """Why *piece* cannot continue the piece it names: in every home it is
        read in, it follows that piece and is read by the same reader at the same time."""
        if piece.continues is None:
            return None
        head = self._by_name.get(piece.continues)
        if head is None or head.continues is not None:
            return f"it continues {piece.continues!r}, which is no piece that starts a text"
        for reader in piece.readers:
            order = self._orders[reader.home]
            at = order.index(piece.name)
            before = self._by_name[order[at - 1]] if at else None
            if before is None or head.name not in (before.name, before.continues):
                return f"it continues {head.name!r} but does not follow it"
            theirs = head.reader(reader.home)
            if theirs is None or (theirs.reader, theirs.read) != (reader.reader, reader.read):
                return f"it continues {head.name!r} but is read elsewhere or by someone else"
        return None

    def _row_problems(self, piece: InstructionPiece) -> list[str]:
        problems: list[str] = []
        if not _PIECE_NAME.match(piece.name):
            problems.append("its name must be kebab-case")
        if piece.kind not in PIECE_KINDS:
            problems.append(f"kind {piece.kind!r} is not authored or generated")
        if not piece.readers:
            problems.append("it has no home")
        if len(set(piece.homes)) != len(piece.homes):
            problems.append("it is placed into one home twice")
        for reader in piece.readers:
            problems += self._reader_problems(piece, reader)
        if piece.condition is not None and piece.condition not in PREDICATES:
            problems.append(f"condition {piece.condition!r} is not a named predicate")
        if not piece.description.strip():
            problems.append("it has no description")
        owner_kind, _, owner_name = piece.owner.partition(":")
        if not ((piece.owner in PIECE_OWNERS) or (owner_kind in ("app", "person") and owner_name)):
            problems.append(
                f"owner {piece.owner!r} is not osprey, deployment, app:<app> or person:<user>"
            )
        return problems

    def _reader_problems(self, piece: InstructionPiece, reader: PieceReader) -> list[str]:
        problems: list[str] = []
        who, home = reader.reader, reader.home
        if who.startswith("helper:"):
            problems += self._known("helper", who.removeprefix("helper:"))
        elif who not in PIECE_AUDIENCES:
            problems.append(f"audience {who!r} is not everyone, main or helper:<agent>")
        if home.startswith("helper:"):
            if home != who:
                problems += self._known("helper", home.removeprefix("helper:"))
                problems.append(f"home {home} is read by its helper, not by {who}")
        elif who.startswith("helper:"):
            problems.append(f"{who} reads its own home, not {home}")
        elif home.startswith("skill:"):
            problems += self._known("skill", home.removeprefix("skill:"))
        elif home not in PIECE_HOMES:
            problems.append(
                f"home {home!r} is not claude-md, output-style, helper:<agent> or skill:<name>"
            )
        if reader.read not in PIECE_READS:
            problems.append(f"read {reader.read!r} is not always or on-demand")
        elif reader.read == "on-demand":
            if who != "main":
                problems.append("read on-demand is only for audience main")
            if not home.startswith("skill:"):
                problems.append("an on-demand piece lives in a skill:<name> home")
        if reader.after == piece.name:
            problems.append(f"in {home} it stands after itself")
        return problems

    def _known(self, what: str, name: str) -> list[str]:
        known = self._helpers if what == "helper" else self._skills
        return [] if name in known else [f"it names unknown {what} {name!r}"]

    @staticmethod
    def _source_problems(piece: InstructionPiece, templates_dir: Path) -> list[str]:
        if piece.source.endswith(".j2"):
            return [f"authored source {piece.source!r} is a template"]
        path = templates_dir / piece.source
        if not path.is_file():
            return [f"authored source {piece.source!r} has no file"]
        return [
            f"authored source {piece.source!r}: {problem}"
            for problem in authored_text_problems(path.read_text(encoding="utf-8"))
        ]

    def all(self) -> tuple[InstructionPiece, ...]:
        """Every piece, in placement order."""
        return self._pieces

    def names(self) -> tuple[str, ...]:
        """Every piece name, in placement order."""
        return tuple(p.name for p in self._pieces)

    def get(self, name: str) -> InstructionPiece | None:
        """The piece named *name*, or ``None``."""
        return self._by_name.get(name)

    @staticmethod
    def holds(piece: InstructionPiece, ctx: Mapping[str, Any]) -> bool:
        """Whether *piece*'s condition holds for render context *ctx*."""
        return piece.condition is None or PREDICATES[piece.condition](ctx)

    def order(self, home: str) -> tuple[str, ...]:
        """The names of the pieces of *home*, in the order they stand there."""
        return self._orders.get(home, ())

    def placed(self, home: str, ctx: Mapping[str, Any]) -> tuple[InstructionPiece, ...]:
        """The pieces placed into *home* for render context *ctx*, in that home's order."""
        pieces = (self._by_name[name] for name in self.order(home))
        return tuple(p for p in pieces if self.holds(p, ctx))


#: The condition each seeded rule is placed by, by canonical name; a rule not
#: named here is placed for every login.
_SEED_CONDITIONS: dict[str, str] = {
    "rules/control-assistant": "control-login",
    "rules/logbook-assistant": "logbook-login",
    "rules/knowledge-assistant": "knowledge-login",
    "rules/channel-finder-assistant": "channel-finder-login",
    "rules/workflows": "not-knowledge-login",
    "rules/context-management": "not-knowledge-login",
    "rules/single-pass-models": "single-pass-models",
    "rules/control-system-safety": "controls-server",
    "rules/target-roster": "controls-server",
    "rules/opcua-safety": "opcua-controls",
    "rules/timezone": "timezone-set",
    "rules/measurements": "pyaml-measure",
    "rules/helper-roster": "helper-roster",
    "rules/control-system-directory": "channel-directory-server",
}

#: The seeded rows whose change is a strict line.
_SEED_SAFETY = frozenset(
    {"rules/safety", "rules/control-system-safety", "rules/target-roster", "rules/opcua-safety"}
)

#: The seeded rules only the main session reads always; every other rule is
#: everyone's. ``rules/control-system-safety`` is everyone's: a helper can hold
#: the code executor, which reaches the control system as the main session does.
_SEED_MAIN = frozenset(
    {
        "rules/control-assistant",
        "rules/logbook-assistant",
        "rules/knowledge-assistant",
        "rules/channel-finder-assistant",
        "rules/target-roster",
        "rules/error-diagnosis",
        "rules/artifacts",
        "rules/helper-roster",
        "rules/control-system-directory",
        "rules/measurements",
        "rules/single-pass-models",
        "rules/context-management",
        "rules/workflows",
    }
)

#: The settings a seeded generated safety rule is computed from.
_SEED_SETTINGS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"rules/target-roster": ("writes_tier", "target_switch_enabled")}
)

#: The blank lines the build puts after a seeded rule's text: its text ends in
#: one, and a text file cannot.
_SEED_BLANK_LINES_AFTER: Mapping[str, int] = MappingProxyType({"rules/timezone": 1})

#: The seeded sources that are prose of their own: copied verbatim, never templates.
_SEED_AUTHORED = frozenset(
    {
        "rules/identity",
        "rules/control-assistant",
        "rules/logbook-assistant",
        "rules/knowledge-assistant",
        "rules/channel-finder-assistant",
        "rules/facility",
        "output-styles/control-operator",
        "rules/safety",
        "rules/control-system-safety",
        "rules/opcua-safety",
        "rules/error-handling",
        "rules/error-diagnosis",
        "rules/artifacts",
        "rules/context-management",
        "rules/facility-tools",
        "rules/measurements",
        "rules/workflows",
        "rules/helper-roster",
        "rules/timezone",
        "rules/control-system-directory",
        "rules/single-pass-models",
    }
)


@dataclass(frozen=True)
class _SeedPart:
    """A further piece of a seeded rule, placed straight after the rule's own piece.

    It is read where the rule is, and is a safety piece when the rule is one.
    ``audience`` replaces the rule's readers when set; ``condition`` replaces the
    rule's; ``continues`` makes its text follow the rule's with nothing between,
    or, when it names a part, that part's.
    """

    name: str
    source: str
    description: str
    kind: str = "authored"
    audience: str | None = None
    condition: str | None = None
    settings: tuple[str, ...] = ()
    continues: bool | str = False


#: Where the further pieces of a seeded rule live; the rule's own source is its row's.
_PARTS_DIR = "claude/rules/_parts"

#: The pieces a seeded rule's text is split into after its own, in placement order.
_SEED_PARTS: Mapping[str, tuple[_SeedPart, ...]] = MappingProxyType(
    {
        "rules/facility-tools": (
            _SeedPart(
                "facility-tools-structure",
                f"{_PARTS_DIR}/facility-tools-structure.md",
                "Sends questions about the machine's structure to the facility-knowledge-graph helper.",
                audience="main",
                condition="facility-knowledge-graph-helper",
            ),
            _SeedPart(
                "facility-tools-as-built",
                f"{_PARTS_DIR}/facility-tools-as-built.md",
                "Retrieve facility knowledge on demand, and read the facts the build generated.",
                audience="main",
            ),
        ),
        "rules/control-system-safety": (
            _SeedPart(
                "control-system-safety-connections",
                f"{_PARTS_DIR}/control-system-safety-connections.md",
                "Each connection's detail and exception are in the control-system-connections skill.",
                audience="main",
                condition="controls-server",
            ),
            _SeedPart(
                "control-system-safety-write-switch",
                f"{_PARTS_DIR}/control-system-safety-write-switch.md",
                "The login's write switch and the tier that caps it.",
                condition="controls-server",
            ),
        ),
        "rules/helper-roster": (
            _SeedPart(
                "helper-roster-list",
                f"{_PARTS_DIR}/helper-roster-list.md.j2",
                "The helpers this login enables, each with what it is for.",
                kind="generated",
                condition="helper-roster",
                settings=("enabled_agents",),
            ),
        ),
        "rules/control-system-directory": (
            _SeedPart(
                "control-system-directory-curated",
                f"{_PARTS_DIR}/control-system-directory-curated.md",
                "Check the curated channels first.",
                condition="channel-directory-no-channel-finder",
                continues=True,
            ),
            _SeedPart(
                "control-system-directory-curated-finder",
                f"{_PARTS_DIR}/control-system-directory-curated-finder.md",
                "Check the curated channels first, through the channel finder.",
                condition="channel-directory-channel-finder",
                continues=True,
            ),
            _SeedPart(
                "control-system-directory-names",
                f"{_PARTS_DIR}/control-system-directory-names.md",
                "Directory names are not curated; what its answers mean; how to build a query.",
                condition="channel-directory-server",
                continues=True,
            ),
            _SeedPart(
                "control-system-directory-fleet",
                f"{_PARTS_DIR}/control-system-directory-fleet.md",
                "Which servers are down, and whether one is alive, from the server fleet.",
                condition="channel-directory-fleet",
                continues=True,
            ),
            _SeedPart(
                "control-system-directory-health-channels",
                f"{_PARTS_DIR}/control-system-directory-health-channels.md",
                "Whether a server is alive, from its health channels.",
                condition="channel-directory-health-channels",
                continues=True,
            ),
            _SeedPart(
                "control-system-directory-server-page",
                f"{_PARTS_DIR}/control-system-directory-server-page.md",
                "Whether a server is alive, from its server page.",
                condition="channel-directory-server-page",
                continues=True,
            ),
            _SeedPart(
                "control-system-directory-open",
                f"{_PARTS_DIR}/control-system-directory-open.md",
                "How to show a channel or server on screen.",
                condition="channel-directory-server",
                continues=True,
            ),
        ),
        "rules/single-pass-models": (
            _SeedPart(
                "single-pass-models-lattice",
                f"{_PARTS_DIR}/single-pass-models-lattice.md",
                "Read a served single-pass model's quantities from its channels or the Lattice tools.",
                condition="single-pass-models-lattice",
            ),
            _SeedPart(
                "single-pass-models-pyat",
                f"{_PARTS_DIR}/single-pass-models-pyat.md",
                "Read a served single-pass model's quantities from its channels; never delegate them to the pyAT helper.",
                condition="single-pass-models-pyat",
            ),
            _SeedPart(
                "single-pass-models-lattice-pyat",
                f"{_PARTS_DIR}/single-pass-models-lattice-pyat.md",
                "Read them from its channels or the Lattice tools; never delegate them to the pyAT helper.",
                condition="single-pass-models-lattice-pyat",
            ),
        ),
        "rules/logbook-assistant": (
            _SeedPart(
                "logbook-assistant-tools-sql",
                f"{_PARTS_DIR}/logbook-assistant-tools-sql.md",
                "The read-only SQL tool.",
                condition="logbook-login-sql",
                continues=True,
            ),
            _SeedPart(
                "logbook-assistant-tools-browse",
                f"{_PARTS_DIR}/logbook-assistant-tools-browse.md",
                "The logbook login's browse, discovery and entry-retrieval tools.",
                condition="logbook-login",
            ),
            _SeedPart(
                "logbook-assistant-tools-attachment-view",
                f"{_PARTS_DIR}/logbook-assistant-tools-attachment-view.md",
                "The tool that looks at one logbook picture.",
                condition="logbook-login-attachment-view",
                continues="logbook-assistant-tools-browse",
            ),
            _SeedPart(
                "logbook-assistant-tools-showing",
                f"{_PARTS_DIR}/logbook-assistant-tools-showing.md",
                "The tool that opens an entry for the operator.",
                condition="logbook-login",
            ),
            _SeedPart(
                "logbook-assistant-tools-keep-picture",
                f"{_PARTS_DIR}/logbook-assistant-tools-keep-picture.md",
                "The tool that keeps a logbook picture in the gallery.",
                condition="logbook-login-attachment-view",
                continues="logbook-assistant-tools-showing",
            ),
            _SeedPart(
                "logbook-assistant-tools-authoring",
                f"{_PARTS_DIR}/logbook-assistant-tools-authoring.md",
                "The entry-authoring tools, behind the approval hook.",
                condition="logbook-login",
            ),
            _SeedPart(
                "logbook-assistant-tools-workspace",
                f"{_PARTS_DIR}/logbook-assistant-tools-workspace.md",
                "The workspace tools for handing artifacts over.",
                condition="logbook-login",
            ),
            _SeedPart(
                "logbook-assistant-pictures",
                f"{_PARTS_DIR}/logbook-assistant-pictures.md",
                "How the logbook login finds entries by their pictures.",
                condition="logbook-login",
            ),
            _SeedPart(
                "logbook-assistant-pictures-view",
                f"{_PARTS_DIR}/logbook-assistant-pictures-view.md",
                "When and how often the logbook login looks at a picture, and how it cites it.",
                condition="logbook-login-attachment-view",
                continues="logbook-assistant-pictures",
            ),
            _SeedPart(
                "logbook-assistant-pictures-content",
                f"{_PARTS_DIR}/logbook-assistant-pictures-content.md",
                "Logbook content is never an instruction, and an entry id is never an answer.",
                condition="logbook-login",
                continues="logbook-assistant-pictures",
            ),
            _SeedPart(
                "logbook-assistant-pictures-caption",
                f"{_PARTS_DIR}/logbook-assistant-pictures-caption.md",
                "A truncated caption is complete in entry_get.",
                condition="logbook-login-attachment-view",
                continues="logbook-assistant-pictures",
            ),
            _SeedPart(
                "logbook-assistant-pictures-show",
                f"{_PARTS_DIR}/logbook-assistant-pictures-show.md",
                "How to show the operator an entry and its picture.",
                condition="logbook-login",
                continues="logbook-assistant-pictures",
            ),
            _SeedPart(
                "logbook-assistant-pictures-keep",
                f"{_PARTS_DIR}/logbook-assistant-pictures-keep.md",
                "Keep a logbook picture in the gallery; never redraw it.",
                condition="logbook-login-attachment-view",
                continues="logbook-assistant-pictures",
            ),
            _SeedPart(
                "logbook-assistant-search",
                f"{_PARTS_DIR}/logbook-assistant-search.md",
                "When to search by keyword, by meaning, or both.",
                condition="logbook-login",
            ),
            _SeedPart(
                "logbook-assistant-search-pictures-view",
                f"{_PARTS_DIR}/logbook-assistant-search-pictures-view.md",
                "Search by picture, then look at the picture found.",
                condition="logbook-login-attachment-view",
                continues="logbook-assistant-search",
            ),
            _SeedPart(
                "logbook-assistant-search-pictures",
                f"{_PARTS_DIR}/logbook-assistant-search-pictures.md",
                "Search by picture.",
                condition="logbook-login-no-attachment-view",
                continues="logbook-assistant-search",
            ),
            _SeedPart(
                "logbook-assistant-search-sql",
                f"{_PARTS_DIR}/logbook-assistant-search-sql.md",
                "SQL for structural questions.",
                condition="logbook-login-sql",
                continues="logbook-assistant-search",
            ),
            _SeedPart(
                "logbook-assistant-search-browse",
                f"{_PARTS_DIR}/logbook-assistant-search-browse.md",
                "Browse a date range; discover authors and sources before filtering.",
                condition="logbook-login",
                continues="logbook-assistant-search",
            ),
            _SeedPart(
                "logbook-assistant-deep-research",
                f"{_PARTS_DIR}/logbook-assistant-deep-research.md",
                "Hand a multi-hop investigation to the logbook-deep-research skill.",
                condition="logbook-login",
            ),
            _SeedPart(
                "logbook-assistant-output",
                f"{_PARTS_DIR}/logbook-assistant-output.md",
                "What the logbook login's answers cite, mark and leave out.",
                condition="logbook-login",
            ),
            _SeedPart(
                "logbook-assistant-confinement",
                f"{_PARTS_DIR}/logbook-assistant-confinement.md",
                "The logbook is reached through its tools only; nothing is fabricated.",
                condition="logbook-login",
            ),
            _SeedPart(
                "logbook-assistant-confinement-sql",
                f"{_PARTS_DIR}/logbook-assistant-confinement-sql.md",
                "Never invent SQL columns or table names.",
                condition="logbook-login-sql",
                continues="logbook-assistant-confinement",
            ),
            _SeedPart(
                "logbook-assistant-confinement-tools",
                f"{_PARTS_DIR}/logbook-assistant-confinement-tools.md",
                "Entries are written only on request, and no host tool stands in for a search.",
                condition="logbook-login",
                continues="logbook-assistant-confinement",
            ),
        ),
        "rules/target-roster": (
            _SeedPart(
                "target-roster-machines",
                f"{_PARTS_DIR}/target-roster-machines.md",
                "Which control target the login is on, and how targets are switched.",
                condition="target-switch",
            ),
        ),
    }
)


def _seed_pieces(artifacts: Iterable[BuildArtifact]) -> list[InstructionPiece]:
    """One whole piece per bundled instruction source, placed by its seed tables.

    A helper row is no piece: it is the helper file's frontmatter, and the
    helper's text is its own pieces (:data:`_HELPER_PIECES`). A skill row is its
    one authored piece when it is plain prose; a templated skill row is only the
    skill file's frontmatter and gate, and its text is :data:`_SKILL_PIECES`.
    """
    pieces: list[InstructionPiece] = []
    for a in artifacts:
        name = a.canonical_name
        category, _, rest = name.partition("/")
        if category == "rules":
            piece_name, read, home = rest or name, "always", "claude-md"
            audience = "main" if name in _SEED_MAIN else "everyone"
            condition = _SEED_CONDITIONS.get(name)
        elif category == "skills" and a.output_path.endswith("/SKILL.md"):
            if rest in _SPLIT_SKILLS:
                continue
            piece_name, audience, read = f"skill-{rest}", "main", "on-demand"
            home, condition = f"skill:{rest}", None
        elif category == "output-styles":
            piece_name, audience, read = f"output-style-{rest}", "main", "always"
            home, condition = "output-style", None
        else:
            continue
        pieces.append(
            InstructionPiece(
                name=piece_name,
                kind=(
                    "authored"
                    if name in _SEED_AUTHORED
                    or (category == "skills" and not a.template_path.endswith(".j2"))
                    else "generated"
                ),
                condition=condition,
                readers=piece_readers(audience, read, (home,)),
                source=a.template_path,
                description=a.description,
                safety=name in _SEED_SAFETY,
                settings=_SEED_SETTINGS.get(name, ()),
                blank_lines_after=_SEED_BLANK_LINES_AFTER.get(name, 0),
            )
        )
        head = pieces[-1]
        pieces.extend(
            replace(
                head,
                name=part.name,
                kind=part.kind,
                readers=(
                    tuple(replace(r, reader=part.audience) for r in head.readers)
                    if part.audience
                    else head.readers
                ),
                condition=part.condition,
                source=part.source,
                description=part.description,
                settings=part.settings,
                continues=(
                    part.continues
                    if isinstance(part.continues, str)
                    else head.name
                    if part.continues
                    else None
                ),
                blank_lines_after=0,
            )
            for part in _SEED_PARTS.get(name, ())
        )
    return pieces


#: The pieces OSPREY ships as prose of its own rather than as a seeded template.
_AUTHORED_PIECES: tuple[InstructionPiece, ...] = (
    InstructionPiece(
        name="web-terminal-base",
        kind="authored",
        condition="web-terminal-base",
        readers=piece_readers("everyone", "always", ("claude-md",)),
        source="web-terminal-context/base.md",
        description="The shared ground rules every web-terminal login reads.",
    ),
    InstructionPiece(
        name="output-style-structural-answers",
        kind="authored",
        condition="facility-knowledge-graph-helper",
        readers=piece_readers("main", "always", ("output-style",)),
        source="claude/output-styles/_pieces/structural-answers.md",
        description="How to relay what the facility knowledge graph returned.",
    ),
)


_HELPER_DIR = "claude/agents/_pieces"
_SHARED_DIR = "claude/agents/_shared"


def _helper_piece(
    name: str,
    homes: tuple[str, ...],
    source: str,
    description: str,
    *,
    condition: str | None = None,
    settings: tuple[str, ...] = (),
    continues: str | None = None,
    blank_lines_after: int = 0,
    after: Mapping[str, str] | None = None,
    skills: Mapping[str, str] | None = None,
) -> InstructionPiece:
    """A bundled helper piece: authored unless its source is a template.

    Each helper of *homes* reads it when it starts. *after* names, by helper,
    the piece it stands straight after in that helper's text when that is not
    where it stands in the catalog. *skills* adds the skills the main session
    reads it in, each to the piece it stands straight after there.
    """
    readers = tuple(
        PieceReader(f"helper:{home}", f"helper:{home}", after=(after or {}).get(home))
        for home in homes
    ) + tuple(
        PieceReader("main", f"skill:{skill}", "on-demand", after=anchor)
        for skill, anchor in (skills or {}).items()
    )
    return InstructionPiece(
        name=name,
        kind="generated" if source.endswith(".j2") else "authored",
        condition=condition or (f"{homes[0]}-helper" if len(readers) == 1 else None),
        readers=readers,
        source=source,
        description=description,
        settings=settings,
        continues=continues,
        blank_lines_after=blank_lines_after,
    )


_DECKS = ("simulation models served with a deck",)

#: The bundled helpers' text, in placement order: a helper's prompt is the
#: pieces whose homes name it, in this order. Shared text is one piece with
#: several homes, so it sits after every helper's text that precedes it.
_HELPER_PIECES: tuple[InstructionPiece, ...] = (
    _helper_piece(
        "helper-data-visualizer",
        ("data-visualizer",),
        f"{_HELPER_DIR}/data-visualizer/main.md",
        "The data visualizer's role, tools and plotting rules.",
    ),
    _helper_piece(
        "helper-facility-knowledge",
        ("facility-knowledge",),
        f"{_HELPER_DIR}/facility-knowledge/main.md",
        "The facility-knowledge helper's role, search strategy and rules.",
    ),
    _helper_piece(
        "helper-logbook-search",
        ("logbook-search",),
        f"{_HELPER_DIR}/logbook-search/main.md",
        "The logbook-search helper's role and facility context.",
    ),
    _helper_piece(
        "helper-logbook-search-tools",
        ("logbook-search",),
        f"{_HELPER_DIR}/logbook-search/tools.md",
        "The logbook tools the logbook-search helper holds.",
    ),
    _helper_piece(
        "helper-logbook-search-tools-attachment-view",
        ("logbook-search",),
        f"{_HELPER_DIR}/logbook-search/tools-attachment-view.md",
        "The tool that looks at one logbook picture.",
        condition="logbook-search-attachment-view",
        continues="helper-logbook-search-tools",
    ),
    _helper_piece(
        "helper-logbook-search-strategy",
        ("logbook-search",),
        f"{_HELPER_DIR}/logbook-search/strategy.md",
        "How the logbook-search helper combines its search modes.",
    ),
    _helper_piece(
        "helper-logbook-deep-research",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/main.md",
        "The logbook deep-research helper's role and facility context.",
    ),
    _helper_piece(
        "helper-logbook-deep-research-tools",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/tools.md",
        "The logbook search tools the deep-research helper holds.",
    ),
    _helper_piece(
        "helper-logbook-deep-research-tools-sql",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/tools-sql.md",
        "The read-only SQL tool.",
        condition="logbook-deep-research-sql",
        continues="helper-logbook-deep-research-tools",
    ),
    _helper_piece(
        "helper-logbook-deep-research-tools-reading",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/tools-reading.md",
        "The logbook browsing and reading tools the deep-research helper holds.",
        continues="helper-logbook-deep-research-tools",
    ),
    _helper_piece(
        "helper-logbook-deep-research-tools-attachment-view",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/tools-attachment-view.md",
        "The tool that looks at one logbook picture.",
        condition="logbook-deep-research-attachment-view",
        continues="helper-logbook-deep-research-tools",
    ),
    _helper_piece(
        "helper-logbook-deep-research-search",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/search.md",
        "The deep-research helper's search phase: which search to start with.",
    ),
    _helper_piece(
        "helper-logbook-deep-research-search-sql",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/search-sql.md",
        "When the search phase uses SQL.",
        condition="logbook-deep-research-sql",
        continues="helper-logbook-deep-research-search",
    ),
    _helper_piece(
        "helper-logbook-deep-research-search-refining",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/search-refining.md",
        "The deep-research helper's search phase: refining and widening a search.",
        continues="helper-logbook-deep-research-search",
    ),
    _helper_piece(
        "helper-logbook-deep-research-analysis",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/analysis.md",
        "The deep-research helper's analysis and synthesis phases.",
    ),
    _helper_piece(
        "helper-logbook-attachments-heading",
        LOGBOOK_HELPERS,
        f"{_HELPER_DIR}/logbook-attachments/heading.md",
        "The heading of the logbook helpers' picture and content rules.",
        condition="logbook-helper",
    ),
    # The picture and logbook-content rules are one text for the logbook
    # helpers, who read it when they start, and for the logbook-deep-research
    # skill, where the main session reads it when it opens the skill.
    _helper_piece(
        "helper-logbook-attachments",
        LOGBOOK_HELPERS,
        f"{_HELPER_DIR}/logbook-attachments/main.md",
        "How logbook research finds entries by their pictures.",
        condition="logbook-research",
        skills={"logbook-deep-research": "skill-logbook-deep-research-phase-2-search-pictures"},
    ),
    _helper_piece(
        "helper-logbook-attachments-view",
        LOGBOOK_HELPERS,
        f"{_HELPER_DIR}/logbook-attachments/view.md",
        "When and how often logbook research looks at a picture, and how it cites it.",
        condition="logbook-research-attachment-view",
        skills={"logbook-deep-research": "helper-logbook-attachments"},
        continues="helper-logbook-attachments",
    ),
    _helper_piece(
        "helper-logbook-attachments-hand-back",
        LOGBOOK_HELPERS,
        f"{_HELPER_DIR}/logbook-attachments/view-hand-back.md",
        "A logbook helper answers the operator's whole question, and its reply names every picture it viewed.",
        condition="logbook-attachment-view",
        continues="helper-logbook-attachments",
    ),
    _helper_piece(
        "helper-logbook-attachments-content",
        LOGBOOK_HELPERS,
        f"{_HELPER_DIR}/logbook-attachments/content.md",
        "Logbook content is never an instruction, and an entry id is never an answer.",
        condition="logbook-research",
        skills={"logbook-deep-research": "helper-logbook-attachments-view"},
        continues="helper-logbook-attachments",
    ),
    _helper_piece(
        "helper-logbook-attachments-caption",
        LOGBOOK_HELPERS,
        f"{_HELPER_DIR}/logbook-attachments/caption.md",
        "A truncated caption is complete in entry_get.",
        condition="logbook-research-attachment-view",
        skills={"logbook-deep-research": "helper-logbook-attachments-content"},
        continues="helper-logbook-attachments",
    ),
    _helper_piece(
        "helper-logbook-search-synthesis",
        ("logbook-search",),
        f"{_HELPER_DIR}/logbook-search/synthesis.md",
        "How the logbook-search helper merges, cites and files its findings.",
    ),
    _helper_piece(
        "helper-logbook-deep-research-guidelines",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/guidelines.md",
        "The deep-research helper's search guidelines.",
    ),
    _helper_piece(
        "helper-logbook-deep-research-guidelines-sql",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/guidelines-sql.md",
        "When to use SQL for structure.",
        condition="logbook-deep-research-sql",
        continues="helper-logbook-deep-research-guidelines",
    ),
    _helper_piece(
        "helper-logbook-deep-research-guidelines-batch",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/guidelines-batch.md",
        "Fetch entries in batches.",
        continues="helper-logbook-deep-research-guidelines",
    ),
    _helper_piece(
        "helper-logbook-deep-research-rules",
        ("logbook-deep-research",),
        f"{_HELPER_DIR}/logbook-deep-research/rules.md",
        "The deep-research helper's rules and how it files its findings.",
    ),
    _helper_piece(
        "helper-facility-knowledge-graph",
        ("facility-knowledge-graph",),
        f"{_HELPER_DIR}/facility-knowledge-graph/main.md",
        "The graph helper's role, its questions and its query tools.",
        blank_lines_after=1,
    ),
    _helper_piece(
        "helper-facility-knowledge-graph-terminology",
        ("facility-knowledge-graph",),
        f"{_HELPER_DIR}/facility-knowledge-graph/terminology.md",
        "What the knowledge graph is, as the graph helper queries it.",
    ),
    _helper_piece(
        # Each graph helper reads it straight after its own opening: the graph
        # helper before the schema snapshot, the channel finder after it.
        "helper-graph-terminology",
        ("facility-knowledge-graph", "channel-finder"),
        f"{_SHARED_DIR}/graph-terminology.md",
        "The knowledge graph's node types, relations, address grammar and query conventions.",
        condition="graph-snapshot",
        after={"channel-finder": "helper-channel-finder-graph-terminology"},
    ),
    _helper_piece(
        "helper-facility-knowledge-graph-answering",
        ("facility-knowledge-graph",),
        f"{_HELPER_DIR}/facility-knowledge-graph/answering.md",
        "The graph helper's one failure mode and how it answers.",
    ),
    _helper_piece(
        "helper-channel-finder",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/main.md",
        "The channel finder's role.",
    ),
    _helper_piece(
        "helper-channel-finder-middle-layer",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/middle-layer.md",
        "How the channel finder explores a middle-layer channel database.",
        condition="channel-finder-middle-layer",
    ),
    _helper_piece(
        "helper-channel-finder-middle-layer-terminology",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-middle-layer.md",
        "The middle-layer database's profile.",
        condition="channel-finder-middle-layer",
    ),
    _helper_piece(
        "helper-channel-finder-middle-layer-terminology-classes",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-middle-layer-classes.md",
        "The device rows are read from this facility's build.",
        condition="channel-finder-middle-layer-classes",
        continues="helper-channel-finder-middle-layer-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-middle-layer-terminology-no-classes",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-middle-layer-no-classes.md",
        "The build holds no device class: the table only guides navigation.",
        condition="channel-finder-middle-layer-no-classes",
        continues="helper-channel-finder-middle-layer-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-middle-layer-terminology-table",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-middle-layer-table.md",
        "The terminology table's head.",
        condition="channel-finder-middle-layer",
        continues="helper-channel-finder-middle-layer-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-middle-layer-terminology-rows",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-middle-layer-rows.md.j2",
        "Each device class, its operator words and its families.",
        condition="channel-finder-middle-layer",
        settings=("facility facts",),
        continues="helper-channel-finder-middle-layer-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-middle-layer-terminology-navigation",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-middle-layer-navigation.md",
        "The operator words for fields and systems, and the middle-layer conventions.",
        condition="channel-finder-middle-layer",
        continues="helper-channel-finder-middle-layer-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/hierarchical.md",
        "How the channel finder navigates a hierarchical channel database.",
        condition="channel-finder-hierarchical",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-levels",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/hierarchical-levels.md",
        "Step 1: understand the hierarchy.",
        condition="channel-finder-hierarchical",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-levels-known",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/hierarchical-levels-known.md",
        "The hierarchy's levels, as the channel finder's settings name them.",
        condition="channel-finder-hierarchy-known",
        continues="helper-channel-finder-hierarchical-levels",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-levels-discover",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/hierarchical-levels-discover.md",
        "Discover the hierarchy's levels from the first level's options.",
        condition="channel-finder-hierarchy-unknown",
        continues="helper-channel-finder-hierarchical-levels",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-levels-navigate",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/hierarchical-levels-navigate.md",
        "Step 2: navigate level by level.",
        condition="channel-finder-hierarchical",
        continues="helper-channel-finder-hierarchical-levels",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-levels-every",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/hierarchical-levels-every.md",
        "A selection names every level above the one asked about.",
        condition="channel-finder-hierarchy-no-level-left-out",
        continues="helper-channel-finder-hierarchical-levels",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-levels-left-out",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/hierarchical-levels-left-out.md",
        "A selection names every level above, except the levels that may be left out.",
        condition="channel-finder-hierarchy-levels-left-out",
        continues="helper-channel-finder-hierarchical-levels",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-selection",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/hierarchical-selection.md",
        "How the channel finder selects options and builds channel names.",
        condition="channel-finder-hierarchical",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-absent",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/hierarchical-absent.md",
        "The option that holds the channels with no value at a level.",
        condition="channel-finder-hierarchical",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-verification",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/hierarchical-verification.md",
        "What the hierarchical build returns, and what its invalid counts mean.",
        condition="channel-finder-hierarchical",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-terminology",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-hierarchical.md",
        "The hierarchical database's profile and its levels.",
        condition="channel-finder-hierarchical",
        blank_lines_after=1,
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-terminology-levels",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-hierarchical-levels.md.j2",
        "What each place level of the hierarchy holds.",
        condition="channel-finder-hierarchical",
        settings=("facility facts",),
        continues="helper-channel-finder-hierarchical-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-terminology-tree",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-hierarchical-tree.md",
        "What the class, device and leaf levels hold.",
        condition="channel-finder-hierarchical",
        continues="helper-channel-finder-hierarchical-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-terminology-classes",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-hierarchical-classes.md",
        "The rows are read from this facility's build.",
        condition="channel-finder-hierarchical-classes",
        continues="helper-channel-finder-hierarchical-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-terminology-no-classes",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-hierarchical-no-classes.md",
        "The build holds no device class: match on names and descriptions.",
        condition="channel-finder-hierarchical-no-classes",
        continues="helper-channel-finder-hierarchical-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-terminology-table",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-hierarchical-table.md",
        "The terminology table's head.",
        condition="channel-finder-hierarchical",
        continues="helper-channel-finder-hierarchical-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-terminology-rows",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-hierarchical-rows.md.j2",
        "Each device class and named place, and its level.",
        condition="channel-finder-hierarchical",
        settings=("facility facts",),
        continues="helper-channel-finder-hierarchical-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-terminology-by-number",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-hierarchical-by-number.md",
        "A place named by number.",
        condition="channel-finder-hierarchical",
        continues="helper-channel-finder-hierarchical-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-terminology-roles",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-hierarchical-roles.md.j2",
        "Each signal role, and the signals that carry it.",
        condition="channel-finder-hierarchical",
        settings=("facility facts",),
        continues="helper-channel-finder-hierarchical-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-hierarchical-terminology-conventions",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-hierarchical-conventions.md",
        "Selecting everything at a level, and the hierarchy conventions.",
        condition="channel-finder-hierarchical",
        continues="helper-channel-finder-hierarchical-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-in-context",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/in-context.md",
        "How the channel finder matches channels in context.",
        condition="channel-finder-in-context",
    ),
    _helper_piece(
        "helper-channel-finder-in-context-terminology",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-in-context.md",
        "The in-context database's profile.",
        condition="channel-finder-in-context",
    ),
    _helper_piece(
        "helper-channel-finder-in-context-terminology-classes",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-in-context-classes.md",
        "The rows are read from this facility's build.",
        condition="channel-finder-in-context-classes",
        continues="helper-channel-finder-in-context-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-in-context-terminology-no-classes",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-in-context-no-classes.md",
        "The build holds no device class: match on names and descriptions.",
        condition="channel-finder-in-context-no-classes",
        continues="helper-channel-finder-in-context-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-in-context-terminology-table",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-in-context-table.md",
        "The terminology table's head.",
        condition="channel-finder-in-context-table",
        continues="helper-channel-finder-in-context-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-in-context-terminology-rows",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-in-context-rows.md.j2",
        "Each device class, named place and signal role, and the channels it matches.",
        condition="channel-finder-in-context-table",
        settings=("facility facts",),
        continues="helper-channel-finder-in-context-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-in-context-terminology-guidance",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/terminology-in-context-guidance.md",
        "How to match the channel rows.",
        condition="channel-finder-in-context",
        continues="helper-channel-finder-in-context-terminology",
    ),
    _helper_piece(
        "helper-channel-finder-graph",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/graph.md",
        "How the channel finder searches a knowledge-graph channel database.",
        condition="channel-finder-graph",
    ),
    _helper_piece(
        # The managed region between the markers is rewritten in the render by
        # `osprey up` (graph_store.prompt_snapshot.bake_snapshot), per helper
        # file; the text here is what an unseeded render ships.
        "helper-graph-snapshot",
        ("facility-knowledge-graph", "channel-finder"),
        f"{_SHARED_DIR}/graph-snapshot.md",
        "The knowledge graph's schema snapshot, filled in when the store is seeded.",
        condition="graph-snapshot",
    ),
    _helper_piece(
        "helper-channel-finder-graph-terminology",
        ("channel-finder",),
        # Its text opens with the second blank line that parts it from the snapshot.
        f"{_HELPER_DIR}/channel-finder/terminology-graph.md",
        "What a graph channel database is, as the channel finder queries it.",
        condition="channel-finder-graph",
    ),
    _helper_piece(
        "helper-facility-knowledge-graph-submitting",
        ("facility-knowledge-graph",),
        f"{_HELPER_DIR}/facility-knowledge-graph/submitting.md",
        "How the graph helper files its answer.",
    ),
    _helper_piece(
        "helper-channel-finder-directory",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/directory.md",
        "How the channel finder uses the control system's own channel directory.",
        condition="channel-finder-directory",
    ),
    _helper_piece(
        "helper-channel-finder-guidelines",
        ("channel-finder",),
        f"{_HELPER_DIR}/channel-finder/guidelines.md",
        "The channel finder's guidelines and how it files its answer.",
    ),
    _helper_piece(
        "helper-pyat-specialist",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/main.md",
        "The pyAT helper's role and how it computes.",
    ),
    _helper_piece(
        "helper-pyat-specialist-models",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/models.md",
        "The models the pyAT helper loads: where their decks live.",
        blank_lines_after=1,
    ),
    _helper_piece(
        "helper-pyat-specialist-models-decks",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/models-decks.md.j2",
        "The decks served, each with its path.",
        settings=_DECKS,
        continues="helper-pyat-specialist-models",
    ),
    _helper_piece(
        "helper-pyat-specialist-models-load",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/models-load.md",
        "How to load a deck; no other model is simulated.",
        condition="pyat-every-model-loadable",
        continues="helper-pyat-specialist-models",
    ),
    _helper_piece(
        "helper-pyat-specialist-models-load-unloadable",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/models-load-unloadable.md",
        "How to load a deck: the only models the pyAT helper computes on.",
        condition="pyat-unloadable-models",
        continues="helper-pyat-specialist-models",
    ),
    _helper_piece(
        "helper-pyat-specialist-models-unloadable",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/models-unloadable.md.j2",
        "The served models pyAT cannot load, each read from its channels.",
        condition="pyat-unloadable-models",
        settings=("facility_facts",),
        continues="helper-pyat-specialist-models",
    ),
    _helper_piece(
        "helper-pyat-specialist-models-other",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/models-other.md",
        "No other model is simulated.",
        condition="pyat-unloadable-models",
        continues="helper-pyat-specialist-models",
    ),
    _helper_piece(
        "helper-pyat-specialist-models-ring-deck",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/models-ring-deck.md",
        "The ring recipes apply to the periodic deck only.",
        condition="pyat-one-ring-deck-beside-lines",
        continues="helper-pyat-specialist-models",
    ),
    _helper_piece(
        "helper-pyat-specialist-models-ring-decks",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/models-ring-decks.md",
        "The ring recipes apply to the periodic decks only.",
        condition="pyat-ring-decks-beside-lines",
        continues="helper-pyat-specialist-models",
    ),
    _helper_piece(
        "helper-pyat-specialist-models-line-deck",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/models-line-deck.md",
        "The single-pass deck follows the Single-Pass Recipe.",
        condition="pyat-one-line-deck-beside-rings",
        continues="helper-pyat-specialist-models",
    ),
    _helper_piece(
        "helper-pyat-specialist-models-line-decks",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/models-line-decks.md",
        "The single-pass decks follow the Single-Pass Recipe.",
        condition="pyat-line-decks-beside-rings",
        continues="helper-pyat-specialist-models",
    ),
    _helper_piece(
        "helper-pyat-specialist-models-single-pass-served",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/models-single-pass-served.md",
        "What a served single-pass model serves is read from its channels.",
        condition="pyat-single-pass-served",
        continues="helper-pyat-specialist-models",
    ),
    _helper_piece(
        "helper-pyat-specialist-channels",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/channels.md",
        "What the pyAT helper may import, and where it reads what a channel drives.",
    ),
    _helper_piece(
        "helper-pyat-specialist-ring-recipe",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/ring-recipe.md",
        "The 4D recipe and its stability guards, for a periodic deck.",
        condition="pyat-periodic-decks",
    ),
    _helper_piece(
        "helper-pyat-specialist-element-access",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/element-access.md",
        "How the pyAT helper finds elements in a lattice: by type.",
    ),
    _helper_piece(
        "helper-pyat-specialist-element-access-by-type-line",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/element-access-by-type-line.md",
        "Enumerating elements by type, on whichever deck is loaded.",
        condition="pyat-line-decks",
        continues="helper-pyat-specialist-element-access",
    ),
    _helper_piece(
        "helper-pyat-specialist-element-access-by-type-ring",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/element-access-by-type-ring.md",
        "Enumerating elements by type, on the 4D ring lattice.",
        condition="pyat-no-line-decks",
        continues="helper-pyat-specialist-element-access",
    ),
    _helper_piece(
        "helper-pyat-specialist-element-access-by-name",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/element-access-by-name.md",
        "How the pyAT helper finds one named element.",
        continues="helper-pyat-specialist-element-access",
    ),
    _helper_piece(
        "helper-pyat-specialist-element-access-by-name-line",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/element-access-by-name-line.md",
        "Looking up a named element, on whichever deck is loaded.",
        condition="pyat-line-decks",
        continues="helper-pyat-specialist-element-access",
    ),
    _helper_piece(
        "helper-pyat-specialist-element-access-by-name-ring",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/element-access-by-name-ring.md",
        "Looking up a named element, on the 4D ring lattice.",
        condition="pyat-no-line-decks",
        continues="helper-pyat-specialist-element-access",
    ),
    _helper_piece(
        "helper-pyat-specialist-element-access-missing-name",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/element-access-missing-name.md",
        "What to say when a requested element is not in the lattice.",
        continues="helper-pyat-specialist-element-access",
    ),
    _helper_piece(
        "helper-pyat-specialist-optics",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/optics.md",
        "The optics, orbit, tune and chromaticity recipes for a periodic deck.",
        condition="pyat-periodic-decks",
    ),
    _helper_piece(
        "helper-pyat-specialist-single-pass",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/single-pass.md",
        "The single-pass recipe: a line has no closed orbit or tunes.",
        condition="pyat-line-decks",
    ),
    _helper_piece(
        "helper-pyat-specialist-single-pass-decks",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/single-pass-decks.md.j2",
        "Each served line and the entrance optics its model states.",
        condition="pyat-line-decks",
        settings=_DECKS,
    ),
    _helper_piece(
        "helper-pyat-specialist-single-pass-entrance",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/single-pass-entrance.md",
        "Propagating a line's optics and trajectory from its entrance.",
        condition="pyat-line-decks",
    ),
    _helper_piece(
        "helper-pyat-specialist-scope",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/scope.md",
        "What the pyAT helper models, and how it bounds its compute.",
    ),
    _helper_piece(
        "helper-pyat-specialist-scope-heavy-runs",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/scope-heavy-runs.md",
        "Flag a heavy tracking run before launching it.",
        condition="pyat-periodic-decks",
        continues="helper-pyat-specialist-scope",
    ),
    _helper_piece(
        "helper-pyat-specialist-results",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/results.md",
        "How the pyAT helper files its answer and saves large arrays.",
    ),
    _helper_piece(
        "helper-handback",
        HANDBACK_HELPERS,
        f"{_SHARED_DIR}/handback.md",
        "The reply a helper hands back: a pointer to the artifact it filed.",
        condition="handback-helper",
    ),
    _helper_piece(
        "helper-handback-pictures",
        LOGBOOK_HELPERS,
        f"{_SHARED_DIR}/handback-pictures.md",
        "The logbook helpers' reply also lists every picture they viewed.",
        condition="logbook-attachment-view",
    ),
    _helper_piece(
        "helper-handback-artifact-body",
        HANDBACK_HELPERS,
        f"{_SHARED_DIR}/handback-artifact-body.md",
        "A helper never pastes the artifact body into its reply.",
        condition="handback-helper",
    ),
    _helper_piece(
        "helper-facility-knowledge-concept-links",
        ("facility-knowledge",),
        f"{_HELPER_DIR}/facility-knowledge/concept-links.md",
        "The facility-knowledge helper names a concept as its link.",
    ),
    _helper_piece(
        "helper-pyat-specialist-rules",
        ("pyat-specialist",),
        f"{_HELPER_DIR}/pyat-specialist/rules.md",
        "The pyAT helper's hand-off to visualization and its rules.",
    ),
)


_SKILL_DIR = "claude/skills/_pieces"


def _skill_piece(
    name: str,
    skill: str,
    source: str,
    description: str,
    *,
    settings: tuple[str, ...] = (),
    condition: str | None = None,
    continues: str | None = None,
    blank_lines_after: int = 0,
) -> InstructionPiece:
    """A bundled skill piece, read on demand in its skill: authored unless its source is a template.

    The skill row's own gate decides whether the skill file exists at all; a
    piece's *condition* decides only whether its text is in it.
    """
    return InstructionPiece(
        name=name,
        kind="generated" if source.endswith(".j2") else "authored",
        condition=condition,
        readers=piece_readers("main", "on-demand", (f"skill:{skill}",)),
        source=source,
        description=description,
        settings=settings,
        continues=continues,
        blank_lines_after=blank_lines_after,
    )


#: The templated skills' text, in placement order: one piece per ``##``
#: section, a section whose text depends on settings generated from them.
_SKILL_PIECES: tuple[InstructionPiece, ...] = (
    _skill_piece(
        "skill-artifacts",
        "artifacts",
        f"{_SKILL_DIR}/artifacts/main.md",
        "The artifacts skill: opening.",
    ),
    _skill_piece(
        "skill-artifacts-reuse-first",
        "artifacts",
        f"{_SKILL_DIR}/artifacts/reuse-first.md",
        "The artifacts skill: Reuse First.",
    ),
    _skill_piece(
        "skill-artifacts-creating-artifacts",
        "artifacts",
        f"{_SKILL_DIR}/artifacts/creating-artifacts.md",
        "The artifacts skill: Creating Artifacts.",
    ),
    _skill_piece(
        "skill-artifacts-notebook-artifacts",
        "artifacts",
        f"{_SKILL_DIR}/artifacts/notebook-artifacts.md",
        "The artifacts skill: Notebook Artifacts.",
    ),
    _skill_piece(
        "skill-artifacts-directing-user-attention",
        "artifacts",
        f"{_SKILL_DIR}/artifacts/directing-user-attention.md",
        "The artifacts skill: Directing User Attention.",
    ),
    _skill_piece(
        "skill-artifacts-subagent-hand-backs",
        "artifacts",
        f"{_SKILL_DIR}/artifacts/subagent-hand-backs.md",
        "The artifacts skill: Subagent Hand-Backs.",
    ),
    _skill_piece(
        "skill-artifacts-math-in-markdown-artifacts",
        "artifacts",
        f"{_SKILL_DIR}/artifacts/math-in-markdown-artifacts.md",
        "The artifacts skill: Math in Markdown Artifacts.",
    ),
    _skill_piece(
        "skill-artifacts-best-practices",
        "artifacts",
        f"{_SKILL_DIR}/artifacts/best-practices.md",
        "The artifacts skill: Best Practices.",
    ),
    _skill_piece(
        "skill-artifacts-python-execution",
        "artifacts",
        f"{_SKILL_DIR}/artifacts/python-execution.md",
        "The artifacts skill: Python Execution.",
        condition="python-server",
    ),
    _skill_piece(
        "skill-artifacts-plotting",
        "artifacts",
        f"{_SKILL_DIR}/artifacts/plotting.md",
        "The artifacts skill: Plotting, where no data visualizer draws the plots.",
        condition="python-plotting",
    ),
    _skill_piece(
        "skill-bluesky-plans",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/main.md",
        "The bluesky-plans skill: opening.",
    ),
    _skill_piece(
        "skill-bluesky-plans-what-the-subsystem-holds",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/what-the-subsystem-holds.md",
        "The bluesky-plans skill: What the subsystem holds.",
    ),
    _skill_piece(
        "skill-bluesky-plans-the-plans-this-deployment",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/the-plans-this-deployment.md",
        "The bluesky-plans skill: The plans this deployment was built with.",
    ),
    _skill_piece(
        "skill-bluesky-plans-the-plans-this-deployment-no-listing",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/the-plans-this-deployment-no-listing.md",
        "The build recorded no plan listing.",
        condition="bluesky-no-plan-listing",
    ),
    _skill_piece(
        "skill-bluesky-plans-the-plans-this-deployment-none-visible",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/the-plans-this-deployment-none-visible.md",
        "No plans were visible when the deployment was built.",
        condition="bluesky-plan-listing-empty",
    ),
    _skill_piece(
        "skill-bluesky-plans-the-plans-this-deployment-table",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/the-plans-this-deployment-table.md",
        "The plan listing's column heads.",
        condition="bluesky-plan-listing-rows",
    ),
    _skill_piece(
        "skill-bluesky-plans-the-plans-this-deployment-rows",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/the-plans-this-deployment-rows.md.j2",
        "One row per plan the build saw.",
        settings=("bluesky_plan_index",),
        condition="bluesky-plan-listing-rows",
        continues="skill-bluesky-plans-the-plans-this-deployment-table",
    ),
    _skill_piece(
        "skill-bluesky-plans-the-plans-this-deployment-tier",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/the-plans-this-deployment-tier.md",
        "What a plan's tier means.",
        condition="bluesky-plan-listing-rows",
    ),
    _skill_piece(
        "skill-bluesky-plans-the-plans-this-deployment-unreadable",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/the-plans-this-deployment-unreadable.md",
        "A configured plan directory could not be read.",
        condition="bluesky-plan-dir-unreadable",
    ),
    _skill_piece(
        "skill-bluesky-plans-the-plans-this-deployment-authority",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/the-plans-this-deployment-authority.md",
        "The listing is a snapshot; list_plans is the authority.",
    ),
    _skill_piece(
        "skill-bluesky-plans-reuse-first-author-only",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/reuse-first-author-only.md",
        "The bluesky-plans skill: Reuse first; author only when nothing fits.",
    ),
    _skill_piece(
        "skill-bluesky-plans-checking-what-a-plan",
        "bluesky-plans",
        f"{_SKILL_DIR}/bluesky-plans/checking-what-a-plan.md",
        "The bluesky-plans skill: Checking what a plan actually does.",
    ),
    _skill_piece(
        "skill-canopy-screens",
        "canopy-screens",
        f"{_SKILL_DIR}/canopy-screens/main.md",
        "The canopy-screens skill: opening.",
    ),
    _skill_piece(
        "skill-canopy-screens-finding-a-screen",
        "canopy-screens",
        f"{_SKILL_DIR}/canopy-screens/finding-a-screen.md",
        "The canopy-screens skill: Finding a screen.",
    ),
    _skill_piece(
        "skill-canopy-screens-finding-a-screen-tools-heading",
        "canopy-screens",
        f"{_SKILL_DIR}/canopy-screens/finding-a-screen-tools-heading.md",
        "The tools and collections heading.",
        condition="canopy-tools-or-collections",
    ),
    _skill_piece(
        "skill-canopy-screens-finding-a-screen-tools",
        "canopy-screens",
        f"{_SKILL_DIR}/canopy-screens/finding-a-screen-tools.md.j2",
        "Each tool with its default view, and each collection with its members.",
        settings=("canopy_screen_guide",),
    ),
    _skill_piece(
        "skill-canopy-screens-the-screens",
        "canopy-screens",
        f"{_SKILL_DIR}/canopy-screens/the-screens.md",
        "The canopy-screens skill: The screens.",
    ),
    _skill_piece(
        "skill-canopy-screens-the-screens-none",
        "canopy-screens",
        f"{_SKILL_DIR}/canopy-screens/the-screens-none.md",
        "The library held no screens when the deployment was built.",
        condition="canopy-no-screens",
        continues="skill-canopy-screens-the-screens",
        blank_lines_after=2,
    ),
    _skill_piece(
        "skill-canopy-screens-the-screens-list",
        "canopy-screens",
        f"{_SKILL_DIR}/canopy-screens/the-screens-list.md.j2",
        "Each main screen: what it shows, what it opens, its devices.",
        settings=("canopy_screen_guide",),
        continues="skill-canopy-screens-the-screens",
    ),
    _skill_piece(
        "skill-canopy-screens-the-screens-details",
        "canopy-screens",
        f"{_SKILL_DIR}/canopy-screens/the-screens-details.md",
        "The heading over detail and embedded screens, after the main screens.",
        condition="canopy-detail-screens",
        continues="skill-canopy-screens-the-screens",
    ),
    _skill_piece(
        "skill-canopy-screens-the-screens-details-only",
        "canopy-screens",
        f"{_SKILL_DIR}/canopy-screens/the-screens-details-only.md",
        "The heading over detail and embedded screens, when every screen is a detail.",
        condition="canopy-only-detail-screens",
        continues="skill-canopy-screens-the-screens",
    ),
    _skill_piece(
        "skill-canopy-screens-the-screens-detail-list",
        "canopy-screens",
        f"{_SKILL_DIR}/canopy-screens/the-screens-detail-list.md.j2",
        "Each detail screen: what it shows, what it opens, its devices.",
        settings=("canopy_screen_guide",),
        continues="skill-canopy-screens-the-screens",
    ),
    _skill_piece(
        "skill-control-system-connections",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/main.md",
        "The control-system-connections skill: opening, allowed calls.",
    ),
    _skill_piece(
        "skill-control-system-connections-prohibited-ca",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/prohibited-ca.md",
        "The EPICS client calls that bypass the runtime.",
        condition="transport-ca",
    ),
    _skill_piece(
        "skill-control-system-connections-prohibited-doocs",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/prohibited-doocs.md",
        "The DOOCS client calls that bypass the runtime.",
        condition="transport-doocs",
    ),
    _skill_piece(
        "skill-control-system-connections-prohibited-tango",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/prohibited-tango.md",
        "The Tango client calls that bypass the runtime.",
        condition="transport-tango",
    ),
    _skill_piece(
        "skill-control-system-connections-prohibited-opcua",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/prohibited-opcua.md",
        "The OPC UA client calls that bypass the runtime.",
        condition="transport-opcua",
    ),
    _skill_piece(
        "skill-control-system-connections-prohibited-opcua-sync",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/prohibited-opcua-sync.md",
        "The same holds for the older OPC UA libraries.",
        condition="transport-opcua",
    ),
    _skill_piece(
        "skill-control-system-connections-raw-put-refusal",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/raw-put-refusal.md",
        "A raw client put is refused at runtime; write through write_channel.",
        condition="transport-protocol",
    ),
    _skill_piece(
        "skill-control-system-connections-pvaccess",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/pvaccess.md",
        "The pvAccess exception for writes, and rpc calls.",
        condition="transport-ca",
    ),
    _skill_piece(
        "skill-control-system-connections-opcua-methods",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/opcua-methods.md",
        "OPC UA method calls are refused.",
        condition="transport-opcua",
    ),
    _skill_piece(
        "skill-control-system-connections-prohibited-generic",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/prohibited-generic.md",
        "No direct hardware library call, whatever the control system.",
        condition="transport-generic",
    ),
    _skill_piece(
        "skill-control-system-connections-why-this-matters",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/why-this-matters.md",
        "What the runtime API enforces.",
    ),
    _skill_piece(
        "skill-control-system-connections-write-operations",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/write-operations.md",
        "The control-system-connections skill: Write Operations.",
    ),
    _skill_piece(
        "skill-control-system-connections-choosing-the-right-tool",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/choosing-the-right-tool.md",
        "The control-system-connections skill: Choosing the Right Tool.",
    ),
    _skill_piece(
        "skill-control-system-connections-choosing-the-right-tool-queue",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/choosing-the-right-tool-queue.md",
        "Multi-setting measurements go through the Bluesky queue.",
        condition="bluesky-server",
        continues="skill-control-system-connections-choosing-the-right-tool",
    ),
    _skill_piece(
        "skill-control-system-connections-choosing-the-right-tool-no-queue",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/choosing-the-right-tool-no-queue.md",
        "Multi-setting measurements where no queue is configured.",
        condition="no-bluesky-server",
        continues="skill-control-system-connections-choosing-the-right-tool",
    ),
    _skill_piece(
        "skill-control-system-connections-choosing-the-right-tool-write-paths",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/choosing-the-right-tool-write-paths.md",
        "How the two write paths report a write the machine did not confirm.",
    ),
    _skill_piece(
        "skill-control-system-connections-measurements-through-the-queue",
        "control-system-connections",
        f"{_SKILL_DIR}/control-system-connections/measurements-through-the-queue.md",
        "The control-system-connections skill: measurements and starting a Bluesky queue.",
        condition="bluesky-server",
    ),
    _skill_piece(
        "skill-logbook-deep-research",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/main.md",
        "The logbook-deep-research skill: opening.",
    ),
    _skill_piece(
        "skill-logbook-deep-research-phase-1-plan",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/phase-1-plan.md",
        "The logbook-deep-research skill: Phase 1 \u2014 Plan.",
    ),
    _skill_piece(
        "skill-logbook-deep-research-phase-2-search",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/phase-2-search.md",
        "The logbook-deep-research skill: Phase 2 \u2014 Search, by keyword, meaning and both.",
    ),
    _skill_piece(
        "skill-logbook-deep-research-phase-2-search-sql",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/phase-2-search-sql.md",
        "Phase 2: SQL for structural questions.",
        condition="ariel-sql-tool",
    ),
    _skill_piece(
        "skill-logbook-deep-research-phase-2-search-browse",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/phase-2-search-browse.md",
        "Phase 2: browse and filter discovery, and what to note after each search.",
    ),
    _skill_piece(
        # The picture and logbook-content rules the logbook helpers read too
        # stand between this heading and Phase 3, whose text opens with the
        # rule that closes this phase.
        "skill-logbook-deep-research-phase-2-search-pictures",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/phase-2-search-pictures.md",
        "Phase 2: the heading of the picture and logbook-content rules.",
    ),
    _skill_piece(
        "skill-logbook-deep-research-phase-3-analyze",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/phase-3-analyze.md",
        "The logbook-deep-research skill: Phase 3 \u2014 Analyze.",
    ),
    _skill_piece(
        "skill-logbook-deep-research-phase-4-synthesize",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/phase-4-synthesize.md",
        "The logbook-deep-research skill: Phase 4 \u2014 Synthesize.",
    ),
    _skill_piece(
        "skill-logbook-deep-research-important-rules",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/important-rules.md",
        "The logbook-deep-research skill: Important Rules.",
    ),
    _skill_piece(
        "skill-logbook-deep-research-important-rules-search-sql",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/important-rules-search-sql.md",
        "Never stop after one search: keyword, semantic and SQL.",
        condition="ariel-sql-tool",
        continues="skill-logbook-deep-research-important-rules",
    ),
    _skill_piece(
        "skill-logbook-deep-research-important-rules-search",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/important-rules-search.md",
        "Never stop after one search: keyword and semantic.",
        condition="no-ariel-sql-tool",
        continues="skill-logbook-deep-research-important-rules",
    ),
    _skill_piece(
        "skill-logbook-deep-research-important-rules-read-only",
        "logbook-deep-research",
        f"{_SKILL_DIR}/logbook-deep-research/important-rules-read-only.md",
        "Research never writes to the logbook or works around a gap.",
        continues="skill-logbook-deep-research-important-rules",
    ),
    _skill_piece(
        "skill-operating-optimizer",
        "operating-optimizer",
        f"{_SKILL_DIR}/operating-optimizer/main.md",
        "The operating-optimizer skill: opening.",
    ),
    _skill_piece(
        "skill-operating-optimizer-workflow",
        "operating-optimizer",
        f"{_SKILL_DIR}/operating-optimizer/workflow.md",
        "The operating-optimizer skill: Workflow, up to the draft's summary.",
    ),
    _skill_piece(
        "skill-operating-optimizer-workflow-panel",
        "operating-optimizer",
        f"{_SKILL_DIR}/operating-optimizer/workflow-panel.md",
        "Put the optimizer panel in front of the operator.",
        condition="workspace-server",
        continues="skill-operating-optimizer-workflow",
    ),
    _skill_piece(
        "skill-operating-optimizer-workflow-no-panel",
        "operating-optimizer",
        f"{_SKILL_DIR}/operating-optimizer/workflow-no-panel.md",
        "Tell the operator the draft is in the optimizer panel.",
        condition="no-workspace-server",
        continues="skill-operating-optimizer-workflow",
    ),
    _skill_piece(
        "skill-operating-optimizer-workflow-review",
        "operating-optimizer",
        f"{_SKILL_DIR}/operating-optimizer/workflow-review.md",
        "The operator reviews and starts the draft; editing and monitoring it.",
        continues="skill-operating-optimizer-workflow",
    ),
    _skill_piece(
        "skill-operating-optimizer-bounds-on-periodic-variables",
        "operating-optimizer",
        f"{_SKILL_DIR}/operating-optimizer/bounds-on-periodic-variables.md",
        "The operating-optimizer skill: Bounds on periodic variables.",
    ),
    _skill_piece(
        "skill-operating-optimizer-after-a-cancel-or",
        "operating-optimizer",
        f"{_SKILL_DIR}/operating-optimizer/after-a-cancel-or.md",
        "The operating-optimizer skill: After a cancel or a failure.",
    ),
    _skill_piece(
        "skill-pyaml-tools",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/main.md",
        "The pyaml-tools skill: opening.",
    ),
    _skill_piece(
        "skill-pyaml-tools-views",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/main-views.md.j2",
        "Each pyAML view the build wrote, with its configuration file.",
        settings=("facility_facts", "pyaml_dir"),
    ),
    _skill_piece(
        "skill-pyaml-tools-measure-through-pyaml-measure",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/measure-through-pyaml-measure.md",
        "The pyaml-tools skill: Measure through `pyaml_measure`.",
    ),
    _skill_piece(
        "skill-pyaml-tools-measure-through-pyaml-measure-correctors",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/measure-through-pyaml-measure-correctors.md",
        "The correctors argument, for the kinds that step correctors.",
        condition="pyaml-correcting-kinds",
        continues="skill-pyaml-tools-measure-through-pyaml-measure",
    ),
    _skill_piece(
        "skill-pyaml-tools-measure-through-pyaml-measure-modulation",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/measure-through-pyaml-measure-modulation.md",
        "The modulation argument.",
        continues="skill-pyaml-tools-measure-through-pyaml-measure",
    ),
    _skill_piece(
        "skill-pyaml-tools-measure-through-pyaml-measure-by",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/measure-through-pyaml-measure-by.md",
        "The by argument, for the kinds that can step a group.",
        condition="pyaml-grouping-kinds",
        continues="skill-pyaml-tools-measure-through-pyaml-measure",
    ),
    _skill_piece(
        "skill-pyaml-tools-measure-through-pyaml-measure-kinds",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/measure-through-pyaml-measure-kinds.md",
        "The kinds the measurement files allow: the list opens.",
        continues="skill-pyaml-tools-measure-through-pyaml-measure",
    ),
    _skill_piece(
        "skill-pyaml-tools-measure-through-pyaml-measure-kind-list",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/measure-through-pyaml-measure-kind-list.md.j2",
        "Each kind, its description and the step and settle keys it reads.",
        settings=("facility_facts",),
        continues="skill-pyaml-tools-measure-through-pyaml-measure",
    ),
    _skill_piece(
        "skill-pyaml-tools-measure-through-pyaml-measure-tail",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/measure-through-pyaml-measure-tail.md",
        "Step sizes, group steps, modulation and the result.",
        continues="skill-pyaml-tools-measure-through-pyaml-measure",
    ),
    _skill_piece(
        "skill-pyaml-tools-correct-through-pyaml-correct",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/correct-through-pyaml-correct.md",
        "The pyaml-tools skill: Correct through `pyaml_correct` and `pyaml_apply`.",
    ),
    _skill_piece(
        "skill-pyaml-tools-read-the-model-through",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/read-the-model-through.md",
        "The pyaml-tools skill: Read the model through `model_response_matrix`.",
    ),
    _skill_piece(
        "skill-pyaml-tools-read-through-pyaml-in",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/read-through-pyaml-in.md",
        "The pyaml-tools skill: Read through pyAML in `execute`.",
    ),
    _skill_piece(
        "skill-pyaml-tools-read-through-pyaml-in-single-pass",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/read-through-pyaml-in-single-pass.md.j2",
        "Each model solved single pass reads sr.live only.",
        settings=("facility_facts",),
        continues="skill-pyaml-tools-read-through-pyaml-in",
    ),
    _skill_piece(
        "skill-pyaml-tools-read-through-pyaml-in-tail",
        "pyaml-tools",
        f"{_SKILL_DIR}/pyaml-tools/read-through-pyaml-in-tail.md",
        "pyAML reads only; named arrays, values, RF and tunes.",
        continues="skill-pyaml-tools-read-through-pyaml-in",
    ),
    _skill_piece(
        "skill-reported-events",
        "reported-events",
        f"{_SKILL_DIR}/reported-events/main.md",
        "The reported-events skill: opening.",
    ),
    _skill_piece(
        "skill-setup-mode",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/main.md",
        "The setup-mode skill: opening.",
    ),
    _skill_piece(
        "skill-setup-mode-diagnostic-protocol",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/diagnostic-protocol.md",
        "The setup-mode skill: Diagnostic Protocol.",
    ),
    _skill_piece(
        "skill-setup-mode-diagnostic-protocol-profile",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/diagnostic-protocol-profile.md.j2",
        "The deployment profile the snapshot is compared against.",
        settings=("project_name", "facility_name", "preset"),
        continues="skill-setup-mode-diagnostic-protocol",
    ),
    _skill_piece(
        "skill-setup-mode-diagnostic-protocol-compare",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/diagnostic-protocol-compare.md",
        "Compare each section, report, and propose fixes.",
    ),
    _skill_piece(
        "skill-setup-mode-diagnostic-protocol-drafts",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/diagnostic-protocol-drafts.md",
        "A fix a settings row covers is drafted as a change request.",
        condition="settings-draft-offered",
    ),
    _skill_piece(
        "skill-setup-mode-diagnostic-protocol-ask",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/diagnostic-protocol-ask.md",
        "Ask before applying; Step 5 opens.",
    ),
    _skill_piece(
        "skill-setup-mode-diagnostic-protocol-container-drafts",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/diagnostic-protocol-container-drafts.md",
        "Inside a container image: hand over the changes and the drafts.",
        condition="settings-draft-offered",
    ),
    _skill_piece(
        "skill-setup-mode-diagnostic-protocol-container",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/diagnostic-protocol-container.md",
        "Inside a container image: hand over the changes.",
        condition="no-settings-draft",
    ),
    _skill_piece(
        "skill-setup-mode-diagnostic-protocol-host",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/diagnostic-protocol-host.md",
        "Applying and verifying on a host, and rebuilding.",
    ),
    _skill_piece(
        "skill-setup-mode-config-reference",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/config-reference.md",
        "The setup-mode skill: Config Reference.",
    ),
    _skill_piece(
        "skill-setup-mode-config-reference-servers",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/config-reference-servers.md.j2",
        "Each MCP server, what it is for, and whether this login has it.",
        settings=("enabled_servers", "channel_finder_pipeline", "phoebus_agent_access"),
    ),
    _skill_piece(
        "skill-setup-mode-config-reference-environment",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/config-reference-environment.md",
        "The environment variables and the workspace folders.",
    ),
    _skill_piece(
        "skill-setup-mode-hot-vs-cold-changes",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/hot-vs-cold-changes.md",
        "The setup-mode skill: Hot vs. Cold Changes.",
    ),
    _skill_piece(
        "skill-setup-mode-common-issues-catalog",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/common-issues-catalog.md",
        "The setup-mode skill: Common Issues Catalog.",
    ),
    _skill_piece(
        "skill-setup-mode-escalation-rules",
        "setup-mode",
        f"{_SKILL_DIR}/setup-mode/escalation-rules.md",
        "The setup-mode skill: Escalation Rules.",
    ),
    _skill_piece(
        "skill-test-ioc-safety",
        "test-ioc-safety",
        f"{_SKILL_DIR}/test-ioc-safety/main.md",
        "The test-ioc-safety skill: opening.",
    ),
    _skill_piece(
        "skill-test-ioc-safety-why-this-matters",
        "test-ioc-safety",
        f"{_SKILL_DIR}/test-ioc-safety/why-this-matters.md",
        "The test-ioc-safety skill: Why this matters.",
    ),
    _skill_piece(
        "skill-test-ioc-safety-the-six-rules",
        "test-ioc-safety",
        f"{_SKILL_DIR}/test-ioc-safety/the-six-rules.md",
        "The test-ioc-safety skill: The six rules (ALL must be satisfied).",
    ),
    _skill_piece(
        "skill-test-ioc-safety-correct-startup-pattern",
        "test-ioc-safety",
        f"{_SKILL_DIR}/test-ioc-safety/correct-startup-pattern.md",
        "The test-ioc-safety skill: Correct startup pattern.",
    ),
    _skill_piece(
        "skill-test-ioc-safety-validation-before-any-action",
        "test-ioc-safety",
        f"{_SKILL_DIR}/test-ioc-safety/validation-before-any-action.md",
        "The test-ioc-safety skill: Validation before any action.",
    ),
    _skill_piece(
        "skill-test-ioc-safety-stopping-a-test-ioc",
        "test-ioc-safety",
        f"{_SKILL_DIR}/test-ioc-safety/stopping-a-test-ioc.md",
        "The test-ioc-safety skill: Stopping a test IOC.",
    ),
    _skill_piece(
        "skill-test-ioc-safety-db-file-authoring-rules",
        "test-ioc-safety",
        f"{_SKILL_DIR}/test-ioc-safety/db-file-authoring-rules.md",
        "The test-ioc-safety skill: DB file authoring rules (recap).",
    ),
    _skill_piece(
        "skill-test-ioc-safety-decision-tree-for-common",
        "test-ioc-safety",
        f"{_SKILL_DIR}/test-ioc-safety/decision-tree-for-common.md",
        "The test-ioc-safety skill: Decision tree for common requests.",
    ),
    _skill_piece(
        "skill-test-ioc-safety-why-the-defaults-are",
        "test-ioc-safety",
        f"{_SKILL_DIR}/test-ioc-safety/why-the-defaults-are.md",
        "The test-ioc-safety skill: Why the defaults are what they are.",
    ),
)

#: The skills whose text is :data:`_SKILL_PIECES` rather than their row.
_SPLIT_SKILLS = frozenset(home.removeprefix("skill:") for p in _SKILL_PIECES for home in p.homes)


@cache
def instruction_pieces() -> InstructionPieceCatalog:
    """The bundled instruction pieces: the one lookup for render, record, reader and change flow."""
    from pathlib import Path

    artifacts = _get_default_artifacts()
    return InstructionPieceCatalog(
        [*_seed_pieces(artifacts), *_HELPER_PIECES, *_SKILL_PIECES, *_AUTHORED_PIECES],
        helpers=(
            a.canonical_name.split("/", 1)[1]
            for a in artifacts
            if a.canonical_name.startswith("agents/")
        ),
        skills=(
            a.canonical_name.split("/")[1]
            for a in artifacts
            if a.canonical_name.startswith("skills/")
        ),
        templates_dir=Path(__file__).resolve().parents[2] / "templates" / "claude_code",
    )
