"""Framework-level drift tests for the profile → .claude/ contract.

These tests lock down the translation from profile inputs into rendered
``.claude/`` artifacts. They guard against silent regressions in:

1. MCP server permission flattening (``settings.json`` ``permissions.allow`` /
   ``permissions.ask``).
2. Framework-agent frontmatter (``tools:`` / ``disallowedTools:``).
3. Overlay agent frontmatter survival through ``regenerate_claude_code``.
4. The crown-jewel invariant: every ``mcp__`` tool an agent declares must have
   a matching entry in the project's ``permissions.allow``.
5. The tier floor: the privileges the ``demo`` base takes away
   from every tier built on it, and the ``remove_deny`` that gives them back to
   the admin tier alone — asserted on the rendered artifacts, since a profile
   pin is only worth what the build writes out.
6. The three shapes the write posture renders: no target armed (hard deny),
   every target armed (nothing rendered), and targets that disagree, where a
   tool legal on one target and refused on the other can be neither denied nor
   asked and the runtime hooks decide per call.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import textwrap
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.bluesky_tool_names import QUEUE_CONTROL_TOOLS
from osprey.cli.build_cmd import build
from osprey.cli.init_cmd import init
from osprey.cli.templates.manager import TemplateManager
from osprey.cli.validate_claude_artifacts import (
    validate_agent_tools_against_permissions,
)
from osprey.registry.mcp import (
    CHANNEL_FINDER_TOOLS_BY_PIPELINE,
    FRAMEWORK_AGENTS,
)
from tests._builds import copy_build
from tests._preset_data import bundle_source_root
from tests.cli._lifecycle_build import invoke_build
from tests.cli._template_projects import create_project_with_manifest, graph_permission_entries

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---", re.DOTALL)


def _parse_frontmatter(md_path: Path) -> dict:
    text = md_path.read_text(encoding="utf-8")
    m = _FRONTMATTER_RE.match(text)
    assert m, f"no YAML frontmatter in {md_path}"
    data = yaml.safe_load(m.group(1))
    assert isinstance(data, dict), f"frontmatter is not a mapping in {md_path}"
    return data


def _split_csv(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(t).strip() for t in value if str(t).strip()]
    return [t.strip() for t in str(value).split(",") if t.strip()]


def _apply_preset_config(manager: TemplateManager, project: Path, preset: str) -> Path:
    """The two steps a build takes after the render, on a fixture project.

    A project's declarative config — its control system, its services, the
    servers it enables — is its preset's, and the framework template renders
    none of it. So a build overlays the resolved ``config:`` onto config.yml,
    writes the facility views and regenerates ``.claude/`` from the result, and
    a fixture that stops at the render is holding half a project.
    """
    from osprey.cli.build_profile import resolve_build_profile
    from osprey.utils.config_writer import config_update_fields
    from tests._facility_file import write_facility_views

    profile, _profile_dir = resolve_build_profile(None, preset=preset)
    config_update_fields(project / "config.yml", profile.config)
    # The build writes the facility views before it regenerates, so the
    # agent facts name the models the render serves.
    write_facility_views(project, preset.replace("-", "_"))
    manager.regenerate_claude_code(project)
    return project


def _build_demo(tmp_path_factory) -> Path:
    """Build a demo project via TemplateManager (no venv, no lifecycle)."""
    out_dir = tmp_path_factory.mktemp("ca_build")
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="ca-contract",
        output_dir=out_dir,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
        repo_root=bundle_source_root("demo"),
    )
    return _apply_preset_config(manager, project, "demo")


def _build_hello_world(tmp_path_factory) -> Path:
    out_dir = tmp_path_factory.mktemp("hw_build")
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="hw-contract",
        output_dir=out_dir,
        data_bundle="hello_world",
        repo_root=bundle_source_root("hello_world"),
    )
    return _apply_preset_config(manager, project, "hello-world")


# ---------------------------------------------------------------------------
# Module-scope fixtures (each preset is built once)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built_demo_project(tmp_path_factory) -> Path:
    return _build_demo(tmp_path_factory)


@pytest.fixture(scope="module")
def built_hello_world_project(tmp_path_factory) -> Path:
    return _build_hello_world(tmp_path_factory)


# ---------------------------------------------------------------------------
# MCP permission round-trip
# ---------------------------------------------------------------------------


def _framework_allow_snapshot(settings_allow: set[str]) -> dict[str, set[str]]:
    """Reverse-engineer which framework-server tools are present in allow.

    Returns ``{server_name: {tool, …}}`` for entries of form ``mcp__<server>__<tool>``.
    """
    by_server: dict[str, set[str]] = {}
    for entry in settings_allow:
        if not entry.startswith("mcp__"):
            continue
        parts = entry.split("__", 2)
        if len(parts) < 3:
            continue
        _, server, tool = parts
        by_server.setdefault(server, set()).add(tool)
    return by_server


def test_mcp_permissions_round_trip_demo(built_demo_project):
    """For demo: every framework-server tool that ships enabled
    appears as ``mcp__<server>__<tool>`` in settings.json permissions.allow,
    and the channel-finder pipeline tools round-trip from the registry constant.
    """
    project = built_demo_project
    settings = json.loads((project / ".claude" / "settings.json").read_text())
    allow = set(settings["permissions"]["allow"])

    by_server = _framework_allow_snapshot(allow)

    # Workspace tools (a representative subset) round-trip.
    assert "submit_response" in by_server.get("osprey_workspace", set())
    assert "create_static_plot" in by_server.get("osprey_workspace", set())

    # Ariel tools round-trip.
    assert "keyword_search" in by_server.get("ariel", set())
    assert "sql_query" in by_server.get("ariel", set())

    # Channel-finder pipeline tools come from the single source of truth.
    for tool in CHANNEL_FINDER_TOOLS_BY_PIPELINE["hierarchical"]:
        assert f"mcp__channel-finder__{tool}" in allow, (
            f"channel-finder tool {tool!r} missing from permissions.allow"
        )

    # No bare-prefix wildcard — explicit enumeration only.
    assert "mcp__channel-finder" not in allow


def test_mcp_permissions_round_trip_hello_world(built_hello_world_project):
    """Hello-world inherits framework defaults (no explicit mcp_servers block).

    Structural invariant: every mcp__ entry in allow has the form
    ``mcp__<server>__<tool>`` (no bare prefixes; no wildcards).
    """
    project = built_hello_world_project
    settings = json.loads((project / ".claude" / "settings.json").read_text())
    allow = set(settings["permissions"]["allow"])

    mcp_entries = [e for e in allow if e.startswith("mcp__")]
    assert mcp_entries, "hello-world should have at least some framework MCP tools"
    for entry in mcp_entries:
        assert "*" not in entry, f"unexpected wildcard in permissions.allow: {entry!r}"
        # Either form mcp__<server>__<tool>; bare prefix would have count==1
        assert entry.count("__") >= 2, (
            f"bare-prefix entry {entry!r} in permissions.allow — should be explicit"
        )


def test_mcp_permissions_ask_round_trip(built_demo_project):
    """``permissions.ask`` flattens the same way as ``permissions.allow``.

    The preset's tier is ``control_system.writes: allowed``, on which a write
    tool leaves ``ask`` exactly when its rule carries writes-check AND an
    approval hook (the approval hook raises the prompt, writes-check refuses a
    write the switch forbids). ``channel_write`` is such a tool, so it is in
    neither ``ask`` nor ``deny``; the approval-only framework entries stay.
    """
    project = built_demo_project
    settings = json.loads((project / ".claude" / "settings.json").read_text())
    ask = set(settings["permissions"]["ask"])

    # Framework-known ask entries: workspace.setup_patch, ariel.entry_create.
    assert "mcp__osprey_workspace__setup_patch" in ask
    assert "mcp__ariel__entry_create" in ask
    # writes-check + approval: out of ask, and an `allowed` tier denies nothing.
    assert "mcp__controls__channel_write" not in ask
    assert "mcp__controls__channel_write" not in settings["permissions"]["deny"]
    wired = {
        hook["command"]
        for rule in settings["hooks"]["PreToolUse"]
        if rule.get("matcher") and re.fullmatch(rule["matcher"], "mcp__controls__channel_write")
        for hook in rule["hooks"]
    }
    assert any("osprey_writes_check.py" in c for c in wired), wired
    assert any("osprey_approval.py" in c for c in wired), wired


def test_external_server_command_placeholder_resolves_to_interpreter(tmp_path):
    """An external ``mcp_servers:`` entry's ``command`` resolves ``{current_python_env}``.

    ``args`` and ``env`` already ran through ``_resolve_placeholder``;
    ``command`` is the fix under test. Materialized into a fresh tmp repo — not
    the module-scoped ``built_hello_world_project`` fixture — so the ``probe``
    server cannot leak into sibling tests.
    """
    target = tmp_path / "probe-repo"
    runner = CliRunner()

    init_result = runner.invoke(
        init,
        [
            str(target),
            "--preset",
            "hello-world",
            "--no-git",
            "--set",
            'mcp_servers={"probe": {"command": "{current_python_env}", "args": ["-m", "probe"]}}',
        ],
    )
    assert init_result.exit_code == 0, init_result.output

    build_result = invoke_build(target)
    assert build_result.exit_code == 0, build_result.output

    mcp_config = json.loads((target / "build" / ".mcp.json").read_text())
    probe = mcp_config["mcpServers"]["probe"]
    assert probe["command"] == sys.executable, (
        f"{{current_python_env}} should resolve to the running interpreter "
        f"(--skip-deps); got {probe['command']!r}"
    )
    assert probe["args"] == ["-m", "probe"], "args must round-trip untouched"


# ---------------------------------------------------------------------------
# Framework agent frontmatter preservation
# ---------------------------------------------------------------------------


_FRAMEWORK_AGENT_EXPECTED: dict[str, dict[str, list[str]]] = {
    "channel-finder": {
        # tools: rendered from CHANNEL_FINDER_TOOLS_BY_PIPELINE['hierarchical'],
        #        the channel-directory tools the demo's section serves (no alarm log,
        #        no put log), + mcp__osprey_workspace__submit_response.
        # The subagent gets exactly its paradigm's vocabulary: the `graph`
        # server this fixture's render also enables (demo ships a
        # `services.graphdb` block) is a MAIN-agent server and stays off this
        # list. The channel-finder list is read from the registry rather than
        # spelled out, so it cannot drift from what the render uses.
        "tools": [
            *(
                f"mcp__channel-finder__{t}"
                for t in CHANNEL_FINDER_TOOLS_BY_PIPELINE["hierarchical"]
            ),
            "mcp__channel-directory__active_alarms",
            "mcp__channel-directory__alarm_config",
            "mcp__channel-directory__alarm_state",
            "mcp__channel-directory__channel_record",
            "mcp__channel-directory__directory_properties",
            "mcp__channel-directory__directory_search",
            "mcp__channel-directory__server_fleet",
            "mcp__channel-directory__server_record",
            "mcp__osprey_workspace__submit_response",
        ],
        "disallowedTools": [
            "Bash",
            "Read",
            "Write",
            "Edit",
            "Glob",
            "Grep",
            "WebFetch",
            "WebSearch",
            "NotebookEdit",
            "Task",
            "Skill",
            "Agent",
        ],
    },
    "logbook-search": {
        "tools": [
            "mcp__ariel__keyword_search",
            "mcp__ariel__semantic_search",
            "mcp__ariel__hybrid_search",
            "mcp__ariel__browse",
            "mcp__ariel__filter_options",
            "mcp__ariel__entry_get",
            "mcp__ariel__entry_screen_record",
            "mcp__ariel__capabilities",
            "mcp__ariel__attachment_view",
            "mcp__osprey_workspace__facility_description",
            "mcp__osprey_workspace__submit_response",
        ],
        "disallowedTools": [
            "Bash",
            "Read",
            "Write",
            "Edit",
            "Glob",
            "Grep",
            "WebFetch",
            "WebSearch",
            "NotebookEdit",
            "Task",
            "Skill",
            "Agent",
        ],
    },
    "logbook-deep-research": {
        "tools": [
            "mcp__ariel__keyword_search",
            "mcp__ariel__semantic_search",
            "mcp__ariel__hybrid_search",
            "mcp__ariel__browse",
            "mcp__ariel__filter_options",
            "mcp__ariel__entry_get",
            "mcp__ariel__entry_screen_record",
            "mcp__ariel__capabilities",
            "mcp__ariel__sql_query",
            "mcp__ariel__entries_by_ids",
            "mcp__ariel__attachment_view",
            "mcp__osprey_workspace__facility_description",
            "mcp__osprey_workspace__submit_response",
        ],
        "disallowedTools": [
            "Bash",
            "Read",
            "Write",
            "Edit",
            "Glob",
            "Grep",
            "WebFetch",
            "WebSearch",
            "NotebookEdit",
            "NotebookRead",
            "Task",
            "Skill",
            "Agent",
        ],
    },
    "data-visualizer": {
        "tools": [
            "mcp__osprey_workspace__create_static_plot",
            "mcp__osprey_workspace__create_interactive_plot",
            "mcp__osprey_workspace__create_dashboard",
            "mcp__osprey_workspace__create_document",
            "mcp__osprey_workspace__artifact_list",
            "mcp__osprey_workspace__artifact_read",
            "mcp__osprey_workspace__facility_description",
            "Read",
        ],
        "disallowedTools": [
            "Bash",
            "Write",
            "Edit",
            "Glob",
            "Grep",
            "WebFetch",
            "WebSearch",
            "NotebookEdit",
            "Task",
            "Skill",
            "Agent",
        ],
    },
    "pyat-specialist": {
        "tools": [
            "mcp__python__execute",
            "mcp__osprey_workspace__submit_response",
            "mcp__osprey_workspace__artifact_read",
            "Read",
        ],
        "disallowedTools": [
            "Bash",
            "Write",
            "Edit",
            "Glob",
            "Grep",
            "WebFetch",
            "WebSearch",
            "NotebookEdit",
            "Task",
            "Skill",
            "Agent",
        ],
    },
    "facility-knowledge": {
        "tools": [
            "mcp__osprey_facility_knowledge__list_concepts",
            "mcp__osprey_facility_knowledge__read_concept",
            "mcp__osprey_facility_knowledge__search",
            "mcp__osprey_facility_knowledge__view_asset",
            "mcp__osprey_workspace__submit_response",
        ],
        "disallowedTools": [
            "Bash",
            "Read",
            "Write",
            "Edit",
            "Glob",
            "Grep",
            "WebFetch",
            "WebSearch",
            "NotebookEdit",
            "Task",
            "Skill",
            "Agent",
        ],
    },
}


@pytest.mark.parametrize("agent_name", list(_FRAMEWORK_AGENT_EXPECTED))
def test_framework_agent_frontmatter_preserved(built_demo_project, agent_name):
    """Each framework agent's rendered frontmatter matches the locked-down spec."""
    md = built_demo_project / ".claude" / "agents" / f"{agent_name}.md"
    assert md.exists(), f"missing rendered agent file: {md}"
    fm = _parse_frontmatter(md)
    expected = _FRAMEWORK_AGENT_EXPECTED[agent_name]

    assert fm.get("name") == agent_name
    assert _split_csv(fm.get("tools")) == expected["tools"]
    assert _split_csv(fm.get("disallowedTools")) == expected["disallowedTools"]


def test_disallowed_tools_includes_skill_and_agent(built_demo_project):
    """Every framework agent must deny Skill and Agent (commit 3757e95c lockdown)."""
    for agent_name in FRAMEWORK_AGENTS:
        md = built_demo_project / ".claude" / "agents" / f"{agent_name}.md"
        if not md.exists():
            pytest.skip(f"framework agent {agent_name} not rendered in this build")
        fm = _parse_frontmatter(md)
        disallowed = _split_csv(fm.get("disallowedTools"))
        assert "Skill" in disallowed, f"{agent_name}: Skill not denied"
        assert "Agent" in disallowed, f"{agent_name}: Agent not denied"


# ---------------------------------------------------------------------------
# Narrowed artifact selections
# ---------------------------------------------------------------------------


def test_narrowed_skill_selection_renders_only_the_selected_skills(tmp_path):
    """A caller-supplied selection that NARROWS ``skills`` renders only those skills.

    Skills are the one artifact family whose rendering is decided solely by the
    resolved output manifest: hooks and rules render from ``.j2`` templates that
    gate on the selection themselves, and agents are filtered from the registry
    before the copy, so for all three the manifest can only ever remove. Skills
    are plain ``.md`` files copied whenever the manifest names them, so a
    manifest built from anything other than the caller's own selection decides
    the skill set on its own — which is how a render that drops a skill by name
    still ended up shipping it.

    Pins a selection strictly smaller than the ``demo`` bundle's,
    because that is the case a same-or-wider selection cannot distinguish.
    """
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="narrowed-skills",
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
        artifacts={
            "hooks": ["memory-guard"],
            "skills": ["session-report"],
            "output_styles": ["control-operator"],
            "web_panels": ["ariel"],
        },
        repo_root=bundle_source_root("demo"),
    )

    skills_dir = project / ".claude" / "skills"
    rendered = sorted(p.name for p in skills_dir.iterdir()) if skills_dir.exists() else []
    # `artifacts`, `diagnose` and (controls on) `control-system-connections`
    # ship with the always-on rules that name them.
    assert rendered == ["artifacts", "control-system-connections", "diagnose", "session-report"]


# ---------------------------------------------------------------------------
# Overlay agent frontmatter preservation
# ---------------------------------------------------------------------------


def test_overlay_agent_frontmatter_preserved(tmp_path):
    """A custom .md dropped into .claude/agents/ survives regenerate_claude_code
    with its frontmatter intact, and the auto-discovery path picks it up.
    """
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="overlay-test",
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
        repo_root=bundle_source_root("demo"),
    )

    # Drop a custom agent file with a known frontmatter shape.
    custom = project / ".claude" / "agents" / "my-overlay.md"
    custom.write_text(
        textwrap.dedent(
            """\
            ---
            name: my-overlay
            description: A custom facility agent for contract testing.
            tools: mcp__osprey_workspace__submit_response, Read
            disallowedTools: Bash, Edit, Skill, Agent
            ---

            # My Overlay Agent
            Custom facility content.
            """
        ),
        encoding="utf-8",
    )

    # Regen the Claude Code artifacts; the overlay must survive intact.
    manager.regenerate_claude_code(project)

    assert custom.exists(), "overlay agent file deleted by regen"
    fm = _parse_frontmatter(custom)
    assert fm["name"] == "my-overlay"
    assert _split_csv(fm["tools"]) == ["mcp__osprey_workspace__submit_response", "Read"]
    assert _split_csv(fm["disallowedTools"]) == ["Bash", "Edit", "Skill", "Agent"]


# ---------------------------------------------------------------------------
# Extends (second framework-server instance) rendered artifacts
# ---------------------------------------------------------------------------


def test_extends_phoebus2_rendered_artifacts(tmp_path, monkeypatch):
    """A config-declared extends clone (claude_code.servers.phoebus2.extends:
    phoebus, applied via the dotted-override path a facility declares in
    config.yml) renders exactly like the deleted framework phoebus2 entry:

    * .mcp.json: python -m osprey.mcp_server.phoebus with the ${...} bridge URL
      preserved literally — even with PHOEBUS2_BRIDGE_URL set in the build env.
    * settings.json: the four reads in allow, drive + open_panel in ask (and
      NOT in allow), PreToolUse approval hook under exactly
      mcp__phoebus2__phoebus_drive (drive-only — no wildcard rule).
    * hook_config.json: both phoebus prefixes in server/approval prefixes.
    * phoebus.agent_access is read_write, because only a deployment that offers
      the drive renders it into ask.
    """
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="extends-contract",
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
        repo_root=bundle_source_root("demo"),
    )

    from osprey.utils.config_writer import config_update_fields

    config_update_fields(
        project / "config.yml",
        {
            "claude_code.servers.phoebus.enabled": True,
            "phoebus.agent_access": "read_write",
            "claude_code.servers.phoebus2.extends": "phoebus",
            "claude_code.servers.phoebus2.env.PHOEBUS_BRIDGE_URL": (
                "${PHOEBUS2_BRIDGE_URL:-http://127.0.0.1:7980}"
            ),
        },
    )

    # Set during the regen: claude_code.servers.*.env must stay literal anyway
    # (expanded by Claude Code at MCP launch, not at build time).
    monkeypatch.setenv("PHOEBUS2_BRIDGE_URL", "http://10.0.0.5:7980")
    manager.regenerate_claude_code(project)

    mcp = json.loads((project / ".mcp.json").read_text())
    p2 = mcp["mcpServers"]["phoebus2"]
    assert p2["args"] == ["-m", "osprey.mcp_server.phoebus"]
    assert p2["command"], "clone must render the framework interpreter command"
    assert p2["env"]["PHOEBUS_BRIDGE_URL"] == "${PHOEBUS2_BRIDGE_URL:-http://127.0.0.1:7980}"
    assert p2["env"]["OSPREY_CONFIG"].endswith("/config.yml")

    settings = json.loads((project / ".claude" / "settings.json").read_text())
    allow = set(settings["permissions"]["allow"])
    ask = set(settings["permissions"]["ask"])
    for tool in (
        "phoebus_list_displays",
        "phoebus_perceive",
        "phoebus_perceive_region",
        "phoebus_snapshot",
        "phoebus_open_panel",
    ):
        assert f"mcp__phoebus2__{tool}" in allow, f"mcp__phoebus2__{tool} missing from allow"
    for tool in ("phoebus_drive",):
        assert f"mcp__phoebus2__{tool}" in ask, f"mcp__phoebus2__{tool} missing from ask"
        assert f"mcp__phoebus2__{tool}" not in allow

    pre = settings["hooks"]["PreToolUse"]
    drive_rules = [r for r in pre if r["matcher"] == "mcp__phoebus2__phoebus_drive"]
    assert len(drive_rules) == 1, "expected exactly one drive-only approval rule for the clone"
    assert any("osprey_approval.py" in h["command"] for h in drive_rules[0]["hooks"])
    assert not any(r["matcher"] == "mcp__phoebus2__.*" for r in pre), (
        "clone must be drive-only gated, not wildcard-gated"
    )

    hook_cfg = json.loads((project / ".claude" / "hooks" / "hook_config.json").read_text())
    for prefix in ("mcp__phoebus__", "mcp__phoebus2__"):
        assert prefix in hook_cfg["server_prefixes"]
        assert prefix in hook_cfg["approval_prefixes"]


# ---------------------------------------------------------------------------
# hook_config.json: control_system.write_tools merge + empty-server rendering
# ---------------------------------------------------------------------------


def _read_hook_config(project: Path) -> dict:
    return json.loads((project / ".claude" / "hooks" / "hook_config.json").read_text())


def _server_names_from_prefixes(hook_cfg: dict) -> list[str]:
    """Recover enabled server names from ``mcp__<name>__`` hook_config prefixes."""
    return [p[len("mcp__") : -len("__")] for p in hook_cfg["server_prefixes"]]


def test_hook_config_write_tools_dedupe(tmp_path):
    """``control_system.write_tools`` merges into hook_config without duplicating.

    The writes-check hook rules of every enabled server already contribute their
    matcher to ``write_tools``. A facility that re-states one of those matchers
    in ``control_system.write_tools`` (a natural thing to do when spelling out
    the kill-switch set explicitly) must not get it twice — only genuinely new
    entries are appended, in config order, after the server-derived ones.
    """
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="write-tools-dedupe",
        output_dir=tmp_path,
        data_bundle="hello_world",
        repo_root=bundle_source_root("hello_world"),
    )

    baseline = _read_hook_config(project)["write_tools"]
    assert "mcp__controls__channel_write" in baseline, (
        f"expected the controls writes-check rule to seed write_tools; got {baseline}"
    )

    from osprey.utils.config_writer import config_update_fields

    config_update_fields(
        project / "config.yml",
        {
            "control_system.write_tools": [
                "mcp__controls__channel_write",  # already server-derived
                "mcp__facility__custom_write",  # genuinely new
            ]
        },
    )
    manager.regenerate_claude_code(project)

    write_tools = _read_hook_config(project)["write_tools"]

    assert write_tools.count("mcp__controls__channel_write") == 1, (
        f"already-present entry duplicated by the config merge: {write_tools}"
    )
    assert write_tools == [*baseline, "mcp__facility__custom_write"], (
        f"expected only the new entry appended to {baseline}; got {write_tools}"
    )
    # The appended-only semantics, on a real build path: the re-stated matcher
    # is already in the writes kill switch's deny list, so it must NOT appear
    # here — osprey_config_drift.py subtracts this key from the set it compares
    # against a deployment's stale deny list, and an entry that IS denied
    # belongs in that comparison.
    assert _read_hook_config(project)["control_system_write_tools"] == [
        "mcp__facility__custom_write"
    ]


def test_hook_config_with_no_enabled_servers(tmp_path):
    """Disabling every server still yields valid JSON with empty lists.

    The hook runtime reads this file unconditionally, so the all-disabled corner
    must render as a well-formed document with empty collections rather than a
    truncated or absent one.
    """
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="no-servers",
        output_dir=tmp_path,
        data_bundle="hello_world",
        repo_root=bundle_source_root("hello_world"),
    )

    enabled = _server_names_from_prefixes(_read_hook_config(project))
    assert enabled, "fixture precondition: the preset must ship some enabled servers"

    from osprey.utils.config_writer import config_update_fields

    config_update_fields(
        project / "config.yml",
        {f"claude_code.servers.{name}.enabled": False for name in enabled},
    )
    manager.regenerate_claude_code(project)

    # json.loads is the validity assertion — a truncated render raises here.
    hook_cfg = _read_hook_config(project)
    assert hook_cfg == {
        "server_prefixes": [],
        "approval_prefixes": [],
        "write_tools": [],
        # Only the extras this render APPENDED to write_tools; the project
        # names none, and with every server off there is nothing to append to.
        "control_system_write_tools": [],
        # The facility servers' declared write tools; with every server off
        # there is none.
        "facility_write_tools": [],
        # The tools the write switch's position decides for; with every server
        # off there is none.
        "governed_tools": [],
        # No framework server runs, so the hooks read no tool as the framework's.
        "framework_prefixes": [],
        "mixed_read_write_tools": [],
        # Not a per-server list: it names the tools the writes-check hook leaves
        # to their own lane gate, and renders whether or not any server is on.
        "lane_addressed_tools": list(QUEUE_CONTROL_TOOLS),
        # The render carries no pyAML view.
        "measurement": {},
        # Nor an application.
        "app_approvals": {},
        "app_confirms": {},
        "app_error_types": {},
        # With every server off no tool acts, so plan mode refuses nothing.
        "plan_mode_denied_tools": [],
        # No server, so no group of session-approvable tools.
        "session_ask_groups": [],
    }, f"all-disabled build should render empty lists; got {hook_cfg}"


def test_hook_config_lane_addressed_tools_come_from_the_registry(tmp_path):
    """The kill switch's lane carve-out is rendered data, not a name in the hook.

    ``osprey_writes_check.py`` skips its per-target stage for a tool addressed by
    a plan lane rather than by the recorded control target, and reads which tools
    those are from this file. Spelling them in that standalone hook source instead
    would detach the carve-out from the tool the day it is renamed, so the list
    is pinned to the registry's own queue-control group here — SHORT names,
    because an ``extends`` clone of the server renames only the prefix and the
    hook compares the short name.
    """
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="lane-addressed-tools",
        output_dir=tmp_path,
        data_bundle="hello_world",
        repo_root=bundle_source_root("hello_world"),
    )

    hook_cfg = _read_hook_config(project)

    assert hook_cfg["lane_addressed_tools"] == list(QUEUE_CONTROL_TOOLS), (
        f"expected the registry's queue-control group; got {hook_cfg['lane_addressed_tools']}"
    )


# ---------------------------------------------------------------------------
# The graph MCP server on the MAIN agent's surface
#
# The channel-finder subagent's own frontmatter is pinned by
# ``_FRAMEWORK_AGENT_EXPECTED`` above and by
# ``tests/cli/test_channel_finder_graph_tools.py``. What those cover is the
# subagent; what they do not is the main agent, whose whole tool surface is the
# three files asserted here — ``settings.json`` (may it call the tool),
# ``.mcp.json`` (can the tool be launched at all) and ``hook_config.json``
# (which hook layer sees the call). A server present in one and absent from
# another is a build that renders without complaint and misbehaves at runtime.
#
# The negative half is a render with no ``services.graphdb`` block:
# ``hello_world`` below, and a demo render with its store removed
# in ``tests/cli/test_graph_agent_surface.py``, which owns the renders this
# module's single demo fixture does not provide.
# ---------------------------------------------------------------------------


def _graph_entries(values) -> list[str]:
    return sorted(entry for entry in values if str(entry).startswith("mcp__graph__"))


def test_graph_server_reaches_the_main_agent_surface(built_demo_project):
    """demo ships ``services.graphdb``, so the main agent gets the
    graph server: exactly the registry's four tools in ``permissions.allow``,
    none of them behind ``ask`` or ``deny``, a launchable ``.mcp.json`` entry
    carrying both config-path variables, and the PostToolUse prefix.

    ``approval_prefixes`` must NOT carry ``mcp__graph__``: every tool on this
    server reads, so an approval prefix would put a human in the loop on each
    one — the read/approve split is what makes the tools usable unprompted.
    """
    project = built_demo_project

    permissions = json.loads((project / ".claude" / "settings.json").read_text())["permissions"]
    assert _graph_entries(permissions["allow"]) == graph_permission_entries()
    for gate in ("ask", "deny"):
        assert _graph_entries(permissions.get(gate) or []) == [], (
            f"graph tools are read-only; nothing belongs in permissions.{gate}"
        )

    graph_server = json.loads((project / ".mcp.json").read_text())["mcpServers"]["graph"]
    assert graph_server["args"] == ["-m", "osprey.mcp_server.graph"]
    assert graph_server["command"], "the server must render a launchable interpreter command"
    for var in ("OSPREY_CONFIG", "CONFIG_FILE"):
        assert graph_server["env"][var].endswith("/config.yml"), (
            f"{var} must name the rendered config the server resolves the store from"
        )

    hook_cfg = _read_hook_config(project)
    assert "mcp__graph__" in hook_cfg["server_prefixes"]
    assert "mcp__graph__" not in hook_cfg["approval_prefixes"]


def test_hello_world_renders_no_graph_surface_at_all(built_hello_world_project):
    """A template with no ``services.graphdb`` block renders no trace of the
    server — asserted over every file under ``.claude/``, not just
    ``settings.json``, because an agent file, a hook config or a rule that named
    a tool the project cannot launch is exactly as broken and just as invisible
    from a settings-only check.
    """
    project = built_hello_world_project

    hits = sorted(
        str(path.relative_to(project))
        for path in (project / ".claude").rglob("*")
        if path.is_file() and "mcp__graph__" in path.read_text(encoding="utf-8", errors="ignore")
    )
    assert hits == [], f"hello_world configures no graph store but rendered graph tools in {hits}"
    assert "graph" not in json.loads((project / ".mcp.json").read_text())["mcpServers"]


# ---------------------------------------------------------------------------
# Panel-awareness hooks: rendered into the project and wired to their event
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hook_file,event",
    [
        ("osprey_panels_context.py", "SessionStart"),
        ("osprey_workspace_delta.py", "UserPromptSubmit"),
        # The turn reporter is the third half of panel awareness: it is what
        # tells the web terminal whether its own agent is mid-turn. One case
        # per registered event, because a turn has more than one edge and
        # losing any single registration is invisible from the others.
        ("osprey_turn_state.py", "UserPromptSubmit"),
        ("osprey_turn_state.py", "Stop"),
        ("osprey_turn_state.py", "StopFailure"),
        ("osprey_turn_state.py", "SessionStart"),
        # The control context is the fourth: the agent learns where the session
        # is pointed, and of a switch made under it, from the harness.
        ("osprey_control_context.py", "SessionStart"),
        ("osprey_control_context.py", "UserPromptSubmit"),
    ],
)
def test_panel_hooks_rendered_and_wired(built_demo_project, hook_file, event):
    """Both halves of panel awareness must survive a fresh render.

    The template hook directory is catalog-bound: a hook file that is not listed
    in the build-artifact catalog and the template manifest never reaches a
    project's ``.claude/hooks/``, and one that is shipped but wired to no event
    never runs. Neither failure is visible from the template tree alone, which
    is what this pair of assertions covers.
    """
    project = built_demo_project

    assert (project / ".claude" / "hooks" / hook_file).is_file(), (
        f"{hook_file} was not rendered into the project — check the build-artifact "
        f"catalog and the template manifest"
    )

    settings = json.loads((project / ".claude" / "settings.json").read_text())
    commands = [hook["command"] for rule in settings["hooks"][event] for hook in rule["hooks"]]
    assert any(hook_file in command for command in commands), (
        f"{hook_file} is shipped but wired to no {event} entry in settings.json"
    )


# ---------------------------------------------------------------------------
# Crown-jewel invariant
# ---------------------------------------------------------------------------


def test_crown_jewel_invariant_passes_on_preset(built_demo_project):
    """The shipped demo preset must satisfy the invariant."""
    errors = validate_agent_tools_against_permissions(built_demo_project)
    assert errors == [], "preset violates agent-tools-vs-permissions invariant:\n" + "\n".join(
        errors
    )


def test_crown_jewel_invariant_catches_missing_tool(tmp_path):
    """Inject a tool entry not in permissions.allow → validator must complain."""
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="missing-tool-test",
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
        repo_root=bundle_source_root("demo"),
    )

    bogus = project / ".claude" / "agents" / "bogus.md"
    bogus.write_text(
        textwrap.dedent(
            """\
            ---
            name: bogus
            description: Test agent declaring an unbacked tool.
            tools: mcp__nonexistent__phantom_tool, Read
            ---

            # Bogus
            """
        ),
        encoding="utf-8",
    )

    errors = validate_agent_tools_against_permissions(project)
    assert any("bogus" in e and "mcp__nonexistent__phantom_tool" in e for e in errors), (
        f"expected error naming the bogus agent + tool; got: {errors}"
    )


def test_crown_jewel_invariant_rejects_wildcards(tmp_path):
    """Wildcards in agent tools: must be rejected — list MCP tools explicitly."""
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="wildcard-test",
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
        repo_root=bundle_source_root("demo"),
    )

    wild = project / ".claude" / "agents" / "wild.md"
    wild.write_text(
        textwrap.dedent(
            """\
            ---
            name: wild
            description: Test agent using a wildcard tool entry.
            tools: mcp__osprey_workspace__*, Read
            ---

            # Wild
            """
        ),
        encoding="utf-8",
    )

    errors = validate_agent_tools_against_permissions(project)
    assert any("wild" in e and "wildcard" in e.lower() for e in errors), (
        f"expected wildcard-rejection error; got: {errors}"
    )


def test_crown_jewel_invariant_accepts_prefix_match_on_existing_allow(
    built_demo_project,
):
    """Sanity: an exact-literal tool that IS in permissions.allow passes."""
    # data-visualizer declares mcp__osprey_workspace__create_static_plot,
    # which IS in workspace.permissions_allow → must pass.
    errors = validate_agent_tools_against_permissions(built_demo_project)
    # Filter to errors mentioning data-visualizer specifically — there should be none.
    data_viz_errors = [e for e in errors if "data-visualizer" in e]
    assert data_viz_errors == [], (
        f"data-visualizer has explicit tools all backed by permissions.allow; "
        f"unexpected errors: {data_viz_errors}"
    )


# ---------------------------------------------------------------------------
# End-to-end: build() must fail on violation
# ---------------------------------------------------------------------------


def test_build_command_fails_on_violation(tmp_path, caplog):
    """``osprey build`` must abort when a profile agent declares an unbacked tool.

    Uses a synthetic profile whose ``agents/`` convention directory holds an
    agent .md referencing a tool that is not in any framework MCP server's
    permissions.allow.
    """
    profile_dir = tmp_path / "broken-deployment"
    profile_dir.mkdir()
    agents_dir = profile_dir / "agent" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "bogus.md").write_text(
        textwrap.dedent(
            """\
            ---
            name: bogus
            description: A profile agent with an unbacked tool — should fail build.
            tools: mcp__nonexistent__phantom_tool
            ---

            # Bogus
            """
        ),
        encoding="utf-8",
    )

    profile_yaml = profile_dir / "profile.yml"
    profile_yaml.write_text(
        yaml.dump(
            {
                "name": "Broken Profile",
                "project_name": "broken-deployment",
                # The preset carries the posture floor and the bundle; only the
                # unbacked agent tool below is what this build should die on.
                "extends": "hello-world",
                "provider": "anthropic",
                "model": "claude-haiku-4-5",
                "agents": ["agents/bogus"],
            },
            default_flow_style=False,
        )
    )

    runner = CliRunner()
    with caplog.at_level(logging.WARNING):
        result = runner.invoke(
            build,
            ["--repo", str(profile_dir), "--skip-deps", "--skip-lifecycle"],
            catch_exceptions=False,
        )

    assert result.exit_code != 0, f"build should have failed; stdout:\n{result.output}"
    # The validator's diagnostic is logged, so it reaches the operator on
    # stderr rather than stdout. click's Result.output mixes both streams and
    # cannot distinguish them, so assert on the record itself.
    # Agent and tool in ONE record: other records may name the agent's file.
    messages = [record.getMessage() for record in caplog.records]
    assert any("bogus" in m and "mcp__nonexistent__phantom_tool" in m for m in messages), (
        f"build should name the violation; got records:\n{[m[:120] for m in messages]}"
    )


# ---------------------------------------------------------------------------
# Deny-source split: remove_deny subtracts profile-authored denies only
# ---------------------------------------------------------------------------


def _rendered_deny(project: Path) -> list[str]:
    return json.loads((project / ".claude" / "settings.json").read_text())["permissions"]["deny"]


def _killswitch_project(base: Path, tmp_path, name: str, fields: dict) -> Path:
    """A built project regenerated with ``fields`` applied to config.yml.

    The regen path is required here: ``create_project`` never runs the
    writes-off kill-switch block, so only a re-render reflects a
    ``control_system.writes`` setting.

    The project is a ``copy_build`` of *base* (the module's
    ``built_demo_project``), which already carries the preset's
    own ``config:``: the connector blocks these postures are
    stated against are the preset's — the framework template renders no
    ``control_system`` at all — and a posture keyed on a connector the project
    never declared is not the deployment under test.
    """
    from osprey.utils.config_writer import config_update_fields

    project = copy_build(base, tmp_path / name)
    config_update_fields(project / "config.yml", fields)
    TemplateManager().regenerate_claude_code(project)
    return project


def test_killswitch_deny_survives_profile_remove_deny(tmp_path, built_demo_project):
    """A writes-off kill-switch deny is NOT liftable through ``remove_deny``.

    ``remove_deny`` is authored in the profile, so anything it can reach is
    something a profile can switch off. The writes-off denies must not be in
    that set: a facility that names ``mcp__controls__channel_write`` under
    ``claude_code.permissions.remove_deny`` while running writes-off would
    otherwise hand its agent back the control-system write tool — the exact
    hole the deny-source split closes.
    """
    project = _killswitch_project(
        built_demo_project,
        tmp_path,
        "killswitch-remove-deny",
        {
            "control_system.writes": "never",
            "claude_code.permissions.remove_deny": ["mcp__controls__channel_write"],
        },
    )
    deny = _rendered_deny(project)
    assert "mcp__controls__channel_write" in deny, (
        "remove_deny must not be able to lift a writes-off kill-switch deny; "
        f"rendered deny was {deny}"
    )
    # Rendered once, not twice: the kill switch skips a matcher the earlier
    # (filtered) deny parts already render.
    assert deny.count("mcp__controls__channel_write") == 1, f"duplicate deny entry in {deny}"


def test_remove_deny_still_subtracts_profile_authored_deny(tmp_path, built_demo_project):
    """The other half of the split: what a profile ADDED, a profile may remove.

    Both profile-authored deny sources — the ``deny_defaults`` floor and the
    facility's own ``permissions.deny`` — stay subtractable through
    ``remove_deny``. Without this the split would have made ``remove_deny``
    inert rather than merely kill-switch-proof.
    """
    project = _killswitch_project(
        built_demo_project,
        tmp_path,
        "remove-deny-subtracts",
        {
            "control_system.writes": "never",
            "claude_code.permissions.deny": ["mcp__nonframework__facility_authored"],
            "claude_code.permissions.remove_deny": [
                "WebSearch",
                "mcp__nonframework__facility_authored",
            ],
        },
    )
    deny = _rendered_deny(project)
    assert "WebSearch" not in deny, f"remove_deny must subtract from deny_defaults; got {deny}"
    assert "mcp__nonframework__facility_authored" not in deny, (
        f"remove_deny must subtract from the facility's own deny list; got {deny}"
    )
    # The rest of the floor is untouched, and the kill switch still fires.
    assert "Bash" in deny and "Edit" in deny
    assert "mcp__controls__channel_write" in deny


def test_killswitch_deny_absent_when_writes_allowed(tmp_path, built_demo_project):
    """On an ``allowed`` tier there is no kill-switch deny to protect, and none renders.

    Guards the split against the opposite failure: a ``killswitch_deny`` key
    that leaked entries into an ``allowed`` render would deny the control
    system's write tool on a deployment that is supposed to have it.
    """
    project = _killswitch_project(
        built_demo_project,
        tmp_path,
        "killswitch-writes-on",
        {
            "control_system.writes": "allowed",
            "claude_code.permissions.remove_deny": ["mcp__controls__channel_write"],
        },
    )
    assert "mcp__controls__channel_write" not in _rendered_deny(project)


@pytest.mark.parametrize("writes", ["never", "allowed"], ids=["writes-off", "writes-on"])
def test_the_write_floor_denies_monitor_and_enterworktree_in_either_posture(
    tmp_path, built_demo_project, writes
):
    """The read-only session refuses ``Monitor`` and ``EnterWorktree``, and so
    does a session with writes on, exactly as for ``Bash`` and ``Edit``.

    The control-system write posture decides only the MCP write tools; a
    background shell and a new worktree on disk are on the built-in floor in
    both postures.
    """
    project = _killswitch_project(
        built_demo_project,
        tmp_path,
        f"write-floor-{'on' if writes == 'allowed' else 'off'}",
        {"control_system.writes": writes},
    )
    deny = _rendered_deny(project)
    for tool in ("Bash", "Edit", "Monitor", "EnterWorktree"):
        assert tool in deny, f"{tool} missing from the rendered deny {deny}"


def test_killswitch_dedupe_when_profile_also_denies(tmp_path, built_demo_project):
    """A profile that itself denies a kill-switch matcher renders it exactly once.

    Pins the ``already_denied`` dedupe path: the facility-authored deny renders
    the matcher (filtered part 2), so the kill switch must skip its own append.
    If either side's filter logic drifted, this would render twice (dedupe
    lost) or zero times (deny silently absent) — both must fail here.
    """
    project = _killswitch_project(
        built_demo_project,
        tmp_path,
        "killswitch-profile-denies",
        {
            "control_system.writes": "never",
            "claude_code.permissions.deny": ["mcp__controls__channel_write"],
        },
    )
    deny = _rendered_deny(project)
    assert deny.count("mcp__controls__channel_write") == 1, (
        f"expected exactly one deny entry for the kill-switch matcher; got {deny}"
    )


# ---------------------------------------------------------------------------
# The tier alone: retired per-connector leaves no longer move the render
# ---------------------------------------------------------------------------

#: The retired per-connector leaves of the two control targets, and the key that
#: makes both selectable. The render used to count the targets a session here
#: could be pointed at and render a third way when they disagreed; it now reads
#: ``control_system.writes`` alone, and these spell the old keys so the tests
#: below can prove they are inert. The demo preset builds a
#: ``mock`` and already carries both blocks, so naming ``epics`` as the type is
#: what opens the second target. Spelled out rather than resolved, so a preset
#: that stopped configuring both targets fails these tests instead of quietly
#: turning them into another copy of the single-block case.
_TYPE_KEY = "control_system.type"
_LIVE_TYPE = "epics"
_LIVE_WRITES = "control_system.connector.epics.writes_enabled"
_VA_WRITES = "control_system.connector.virtual_accelerator.writes_enabled"


def _rendered_permissions(project: Path) -> dict:
    return json.loads((project / ".claude" / "settings.json").read_text())["permissions"]


@pytest.mark.parametrize(
    "fields",
    [
        {_TYPE_KEY: _LIVE_TYPE, "control_system.writes_enabled": False, _VA_WRITES: True},
        {_TYPE_KEY: _LIVE_TYPE, "control_system.writes_enabled": True, _LIVE_WRITES: False},
        {
            _TYPE_KEY: _LIVE_TYPE,
            "control_system.writes_enabled": False,
            _LIVE_WRITES: True,
            _VA_WRITES: True,
        },
    ],
    ids=["flat-off-va-armed", "flat-armed-live-off", "both-blocks-armed-flat-off"],
)
def test_an_armed_retired_leaf_without_the_tier_key_keeps_the_kill_switch(
    tmp_path, built_demo_project, fields
):
    """A render spelling only retired leaves reads tier ``never``, whichever is ``true``.

    The build rewrites a retired leaf to the tier key; a ``config.yml`` edited
    back to the old spelling and regenerated is never rewritten, and the
    render reads :func:`~osprey_connectors.types.tier_writes`, which has no
    retired-leaf fallback (rows ``tier-absent-old-armed-flat`` and
    ``tier-absent-old-armed-connector``, ruling D2). So ``channel_write`` stays
    statically denied, in exactly the lists an explicit ``never`` tier puts it.
    """
    project = _retired_posture_project(
        built_demo_project, tmp_path, "posture-retired-armed", fields
    )
    perms = _rendered_permissions(project)
    assert "mcp__controls__channel_write" in perms["deny"]
    explicit = _killswitch_project(
        built_demo_project,
        tmp_path,
        "posture-explicit-never",
        {_TYPE_KEY: _LIVE_TYPE, "control_system.writes": "never"},
    )
    assert _permission_lists_holding(
        perms, "mcp__controls__channel_write"
    ) == _permission_lists_holding(_rendered_permissions(explicit), "mcp__controls__channel_write")


def test_mixed_posture_leaves_python_execute_unasked_and_undenied(tmp_path, built_demo_project):
    """python's execute is pulled from ask on a retired-leaf (``never``) render, never denied.

    It reaches ``allow`` here only through the required-tool rescue, which the
    enabled ``pyat-specialist`` triggers: that agent declares ``execute`` as its
    only compute path, and a declared tool present in none of the permission
    lists fails ``validate_agent_tools_against_permissions``. ``allow`` is the
    safe half of the pair — it auto-approves at the permission layer without
    reopening the approval prompt, and the writes-check hook still refuses a
    write-access kernel on a target whose posture forbids one.
    """
    project = _retired_posture_project(
        built_demo_project,
        tmp_path,
        "posture-mixed-execute",
        {_TYPE_KEY: _LIVE_TYPE, "control_system.writes_enabled": False, _VA_WRITES: True},
    )
    perms = _rendered_permissions(project)
    assert "mcp__python__execute" not in perms["deny"]
    assert "mcp__python__execute" not in perms["ask"]
    assert "mcp__python__execute" in perms["allow"]
    assert validate_agent_tools_against_permissions(project) == []


#: The two python-executor tools. They run the same arbitrary Python through the
#: same kernels, so every posture must reach the same verdict for both.
_EXECUTE = "mcp__python__execute"
_EXECUTE_FILE = "mcp__python__execute_file"

#: Disables the agent-declared rescue. ``pyat-specialist`` declares ``execute``
#: (and only ``execute``) as its compute path, so with it enabled the rescue
#: fires and with it disabled the postures are compared on the render alone.
#: Both are exercised: the enabled render is where the two tools can come apart,
#: because the declaration names one of them and the rescue promotes out of
#: ``remove_ask`` — that is exactly the fall-through this pair must not have.
_NO_PYAT = {"claude_code.agents.pyat-specialist.enabled": False}

#: Where each python exec tool must land, per (tier, pyat-specialist state).
#:
#: Both tiers pull the pair from ``ask``: on ``never`` because a mixed tool is
#: refused per call by writes-check rather than denied, on ``allowed`` because
#: its rule carries writes-check AND approval, so the approval hook raises the
#: prompt and writes-check refuses a write the switch forbids.
#:
#: * pyat ENABLED — ``allow``. The rescue puts the whole policy unit back: the
#:   agent's declaration names ``execute`` alone (honestly — it never calls the
#:   file form), but both share one writes-check + approval gate, so promoting
#:   only the named one would leave ``execute_file`` in no list at all.
#: * pyat DISABLED — no list. Nothing rescues them, the render steps aside, and
#:   the two runtime hooks carry the call.
_EXPECTED_EXEC_LISTS = {
    ("writes-off", True): {"allow"},
    ("writes-off", False): set(),
    ("writes-on", True): {"allow"},
    ("writes-on", False): set(),
}


def _permission_lists_holding(perms: dict, tool: str) -> set[str]:
    """Which of allow/ask/deny the rendered permissions put *tool* in."""
    return {name for name in ("allow", "ask", "deny") if tool in perms.get(name, [])}


@pytest.mark.parametrize("pyat_enabled", [True, False], ids=["pyat-on", "pyat-off"])
@pytest.mark.parametrize(
    "posture,fields",
    [
        ("writes-off", {_TYPE_KEY: _LIVE_TYPE, "control_system.writes": "never"}),
        ("writes-on", {_TYPE_KEY: _LIVE_TYPE, "control_system.writes": "allowed"}),
    ],
)
def test_execute_file_lands_in_the_same_permission_list_as_execute(
    tmp_path, built_demo_project, posture, fields, pyat_enabled
):
    """``execute_file`` gets the same verdict as ``execute`` under every posture.

    ``execute_file`` used to be in no permission list at all — not allowed, not
    asked, not denied — which is not a policy but a fall-through: Claude Code
    put it to an interactive prompt with no writes-check behind it, while the
    identical ``execute`` was approval-gated. Both run arbitrary Python through
    the same kernels and the same execution-mode gates, so the write-posture
    ladder has to move them together, and this pins that: whichever list one
    lands in — or none, on the postures where the render deliberately steps
    aside and the runtime hooks carry the call — the other lands in the same one.

    Run with the ``pyat-specialist`` both enabled and disabled, because the
    enabled render is the one that can split the pair: the rescue promotes the
    tools an enabled agent *declares* out of ``remove_ask``, and that agent
    declares only ``execute``. Parity alone is not enough there either — both
    tools sitting in no list would satisfy it while leaving the file form
    prompting — so the exact expected placement is asserted from
    ``_EXPECTED_EXEC_LISTS``.

    The hook config is asserted alongside, because "in no permission list" is
    only a decision while the writes-check hook still gates the tool; an
    unlisted tool missing from ``write_tools`` would be ungated after all.
    """
    overrides = {} if pyat_enabled else _NO_PYAT
    project = _killswitch_project(
        built_demo_project,
        tmp_path,
        f"execute-file-{posture}-{'pyat' if pyat_enabled else 'nopyat'}",
        {**fields, **overrides},
    )

    perms = _rendered_permissions(project)
    assert _permission_lists_holding(perms, _EXECUTE_FILE) == _permission_lists_holding(
        perms, _EXECUTE
    ), f"{posture}: execute_file must share execute's permission placement, not fall through"

    expected = _EXPECTED_EXEC_LISTS[(posture, pyat_enabled)]
    for tool in (_EXECUTE, _EXECUTE_FILE):
        assert _permission_lists_holding(perms, tool) == expected, (
            f"{posture} (pyat_enabled={pyat_enabled}): {tool} must land in {expected or 'no list'}"
        )

    # The rescue must not have left the enabled agent declaring a tool that no
    # permission list mentions — the build validation that would fail on it.
    assert validate_agent_tools_against_permissions(project) == []

    hook_config = json.loads(
        (project / ".claude" / "hooks" / "hook_config.json").read_text(encoding="utf-8")
    )
    assert _EXECUTE_FILE in hook_config["write_tools"], (
        f"{posture}: execute_file must stay writes-check gated in the rendered hook config"
    )
    assert _EXECUTE_FILE in hook_config["mixed_read_write_tools"], (
        f"{posture}: execute_file is read/write-mixed like execute — a readonly "
        "script must stay runnable when writes are off"
    )


def test_all_write_posture_asks_for_both_python_exec_tools(tmp_path, built_demo_project):
    """On an ``allowed`` tier both exec tools are approval-gated, not prompted.

    The parity test above would be satisfied by both tools being unlisted, which
    is the very fall-through it guards against; this pins the positive half. An
    ``allowed`` render pulls a write tool from ``ask`` only when its rule wires
    BOTH writes-check and approval, so each exec tool must have left ``ask``
    with both hooks on its own PreToolUse matcher — the approval hook is what
    raises the prompt the static ``ask`` used to.
    """
    project = _killswitch_project(
        built_demo_project,
        tmp_path,
        "execute-file-armed-ask",
        {_TYPE_KEY: _LIVE_TYPE, "control_system.writes": "allowed"},
    )
    settings = json.loads((project / ".claude" / "settings.json").read_text())
    for tool in (_EXECUTE, _EXECUTE_FILE):
        assert tool not in settings["permissions"]["ask"]
        assert tool not in settings["permissions"]["deny"]
        wired = {
            hook["command"]
            for rule in settings["hooks"]["PreToolUse"]
            if rule.get("matcher") and re.fullmatch(rule["matcher"], tool)
            for hook in rule["hooks"]
        }
        assert any("osprey_writes_check.py" in c for c in wired), (tool, wired)
        assert any("osprey_approval.py" in c for c in wired), (tool, wired)


def _retired_posture_project(base: Path, tmp_path, name: str, fields: dict) -> Path:
    """A built project whose posture is spelled in the retired leaves alone.

    The preset carries ``control_system.writes``, which alone decides when
    present, so it is removed before *fields* go on: the render then reads a
    section with no tier key, which ``tier_writes`` answers ``never`` whatever
    the retired leaves say (ruling D2). *base* is the module's shared build,
    copied the same way ``_killswitch_project`` copies it.
    """
    from osprey.utils.config_writer import config_delete_field, config_update_fields

    project = _killswitch_project(base, tmp_path, name, {})
    assert config_delete_field(project / "config.yml", "control_system.writes")
    config_update_fields(project / "config.yml", fields)
    TemplateManager().regenerate_claude_code(project)
    return project


def test_per_connector_keys_agreeing_with_the_global_key_still_kill_switch(
    tmp_path, built_demo_project
):
    """Every retired leaf disarmed, no tier key: the hard deny is back.

    With ``control_system.writes`` absent the render's tier is ``never``, so
    a deployment that says "off" in every old spelling keeps the deny it
    already had.
    """
    project = _retired_posture_project(
        built_demo_project,
        tmp_path,
        "posture-both-disarmed",
        {
            _TYPE_KEY: _LIVE_TYPE,
            "control_system.writes_enabled": False,
            _LIVE_WRITES: False,
            _VA_WRITES: False,
        },
    )
    assert "mcp__controls__channel_write" in _rendered_deny(project)


def test_a_deployment_whose_only_target_is_disarmed_still_renders_the_deny(
    tmp_path, built_demo_project
):
    """One reachable target, on a ``never`` tier: the kill switch fires.

    This project builds ``epics`` and has no virtual-accelerator block, so it
    renders no switch and a session sits on the live machine alone. The tier is
    the ceiling for every machine, so ``never`` must deny the write tool with no
    second target in sight to make the render anything else.
    """
    from osprey.utils.config_writer import config_delete_field, config_update_fields

    project = copy_build(built_demo_project, tmp_path / "posture-single-target-disarmed")
    config_update_fields(
        project / "config.yml",
        {_TYPE_KEY: _LIVE_TYPE, "control_system.writes": "never"},
    )
    assert config_delete_field(
        project / "config.yml", "control_system.connector.virtual_accelerator"
    )
    TemplateManager().regenerate_claude_code(project)

    assert "mcp__controls__channel_write" in _rendered_deny(project)


# ---------------------------------------------------------------------------
# Tier floor: what a preset's config: layer does to the rendered project
# ---------------------------------------------------------------------------

#: The agent's deployment-editing tool. The ``demo`` base denies it
#: for every tier built on it; the ``admin`` tier is the one layer that
#: subtracts the deny back off with ``permissions.remove_deny``.
SETUP_PATCH_TOOL = "mcp__osprey_workspace__setup_patch"


def _render_profile_project(tmp_path_factory, profile_path: Path, label: str) -> Path:
    """A project rendered the way a real build of ``profile_path`` renders one.

    The module's other fixtures build straight from a ``data_bundle``, which is
    the template layer alone — a profile's ``config:`` block never reaches them.
    That layer is exactly what the tier floor lives in, so pinning it needs the
    second half of the pipeline as well: apply the resolved ``config:``
    overrides to the project's config.yml (through ``config_update_fields``,
    the same writer ``_apply_config_overrides`` calls) and re-render
    ``.claude/`` from the result.
    """
    from osprey.cli.build_profile import resolve_build_profile
    from osprey.cli.build_profile_presets import preset_data_bundle
    from osprey.utils.config_writer import config_update_fields
    from tests.fixtures.lifecycle_repo import EXEMPLAR_PRESET

    profile, _profile_dir = resolve_build_profile(profile_path, preset=None)
    # The bundle is a fact about the preset the deployment was materialized
    # from, not a key on the resolved profile.
    bundle = preset_data_bundle(EXEMPLAR_PRESET)
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name=f"{label}-floor",
        output_dir=tmp_path_factory.mktemp("floor_build"),
        data_bundle=bundle,
        context={"channel_finder_mode": "hierarchical"},
        repo_root=bundle_source_root(bundle),
    )
    config_update_fields(project / "config.yml", profile.config)
    manager.regenerate_claude_code(project)
    return project


@pytest.fixture(scope="module")
def tier_floor_projects(tmp_path_factory) -> dict[str, Path]:
    """The base and admin-tier renders of one deployment, built once per module.

    Both halves of the floor contract need a real render — the base to show the
    privilege is gone, the admin tier to show it comes back — and neither is
    readable off the profile alone. Both come from the exemplar deployment
    materialized from ``demo``: its ``profile.yml`` and the
    ``tiers/admin.yml`` that resolves over it.
    """
    from tests.fixtures.lifecycle_repo import build_exemplar_repo

    repo = build_exemplar_repo(tmp_path_factory.mktemp("floor_repo") / "repo")
    return {
        "base": _render_profile_project(tmp_path_factory, repo / "profile.yml", "base"),
        "admin": _render_profile_project(tmp_path_factory, repo / "tiers" / "admin.yml", "admin"),
    }


def _rendered_config(project: Path) -> dict:
    return yaml.safe_load((project / "config.yml").read_text(encoding="utf-8"))


def test_tier_floor_denies_setup_patch_in_the_base_render(tier_floor_projects):
    """The base preset's floor reaches settings.json as a real deny entry.

    The tool stays in ``permissions.ask`` — the workspace server declares it
    there, and the osprey_approval hook matches on it — so the ask entry alone
    proves nothing about whether the tier may call it. The deny is what closes
    the path, and deny outranks ask, so both are asserted together: a render
    that lost the deny would still look supervised and would in fact be open.
    """
    settings = json.loads((tier_floor_projects["base"] / ".claude" / "settings.json").read_text())
    permissions = settings["permissions"]
    assert SETUP_PATCH_TOOL in permissions["deny"]
    assert SETUP_PATCH_TOOL in permissions["ask"]
    assert SETUP_PATCH_TOOL not in permissions.get("allow", [])


def test_admin_render_lifts_the_setup_patch_deny(tier_floor_projects):
    """``remove_deny`` in the admin profile subtracts the floor in the render.

    The other half of the same contract: the deny is gone from the admin
    project's settings.json while the ``ask`` entry survives untouched. That
    surviving ask is the point — lifting the floor gives the tier the path, not
    an unsupervised one, so every ``setup_patch`` call still stops at the
    approval prompt.

    Deliberately overlaps test_preset_render.py's admin render assertions:
    that family pins a real ``osprey init`` + ``osprey build``; this one pins
    the ``regenerate_claude_code`` half of the pipeline this module owns.
    """
    settings = json.loads((tier_floor_projects["admin"] / ".claude" / "settings.json").read_text())
    permissions = settings["permissions"]
    assert SETUP_PATCH_TOOL not in permissions["deny"]
    assert SETUP_PATCH_TOOL in permissions["ask"]


def test_tier_floor_web_keys_render_into_config(tier_floor_projects):
    """The browser-side half of the floor lands in the rendered config.yml.

    The web tier reads these keys at runtime, so a profile that pins them
    is only as good as the config.yml the build writes. Both renders are
    asserted in one place because the pair is the contract: the base off, the
    admin tier on, from the same base preset.

    Deliberately overlaps test_preset_render.py's tier-floor assertions: that
    family pins a real ``osprey init`` + ``osprey build``; this one pins the
    ``config_update_fields`` half of the pipeline this module owns.
    """
    base_web = _rendered_config(tier_floor_projects["base"])["web"]
    assert base_web["config_panel"]["enabled"] is False
    assert base_web["terminal"] is False

    admin_web = _rendered_config(tier_floor_projects["admin"])["web"]
    assert admin_web["config_panel"]["enabled"] is True
    assert admin_web["terminal"] is True


# Hook helper files: shipped with the hooks that need them, wired nowhere
# ---------------------------------------------------------------------------


def test_hook_helper_files_ship_with_their_hooks_but_are_never_wired(tmp_path):
    """Selecting a hook COPIES the helpers it needs; nothing WIRES them.

    ``osprey_hook_log.py``, ``osprey_target_state.py``,
    ``osprey_safety_file.py`` and ``osprey_prompt_render.py`` are libraries the real hooks import, and
    ``hook_config.json`` is the file the logger reads beside itself. A profile
    names none of them: the build ships the closure of the hooks it does name.
    None of them declares an ``event``, so none may appear in ``settings.json``:
    a registration for a module with no handler is a hook Claude Code would run
    on every matching tool call to no effect.

    Pinning both halves together is the point. Either half alone passes while
    the feature is broken — copied-but-wired fires a no-op hook, and
    wired-but-not-copied is an ImportError inside the hooks that import it.
    """
    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="hook-helpers",
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
        artifacts={
            # memory-guard is along not for this test's sake but for the
            # build's write-gate lint: a profile whose PreToolUse chain never
            # matches `Write` refuses to build at all, and a test that pins
            # copied-vs-wired needs a profile that builds.
            "hooks": ["approval", "memory-guard"],
        },
        repo_root=bundle_source_root("demo"),
    )

    helpers = (
        "osprey_hook_log.py",
        "osprey_target_state.py",
        "osprey_safety_file.py",
        "osprey_prompt_render.py",
        "hook_config.json",
    )

    # Half one: the files are on disk beside the hook that needs them.
    hooks_dir = project / ".claude" / "hooks"
    for helper in helpers:
        assert (hooks_dir / helper).is_file(), f"{helper} was not copied into .claude/hooks/"
    assert (hooks_dir / "osprey_approval.py").is_file(), "the importing hook must ship too"

    # Half two: nothing in settings.json names them.
    settings = (project / ".claude" / "settings.json").read_text(encoding="utf-8")
    for helper in helpers:
        assert helper not in settings, f"{helper} has no event handler and must not be wired"
    assert "osprey_approval.py" in settings, "a real hook must still be wired"


# ---------------------------------------------------------------------------
# Hook wiring follows the profile's `hooks:` selection
# ---------------------------------------------------------------------------


#: Every framework hook ``settings.json`` wires to a session event, in render
#: order, as ``(event, matcher, script, timeout)``. The wiring is what a
#: deployment runs, so it is pinned here rather than left to the template: a
#: dropped entry, a reordering or a changed timeout is a behaviour change that
#: has to be made on purpose.
_FRAMEWORK_EVENT_WIRING: tuple[tuple[str, str | None, str, int], ...] = (
    ("SessionStart", None, "osprey_config_drift.py", 5),
    ("SessionStart", None, "osprey_panels_context.py", 5),
    ("SessionStart", None, "osprey_control_context.py", 3),
    ("SessionStart", "startup|resume|clear", "osprey_turn_state.py", 3),
    ("UserPromptSubmit", None, "osprey_focus_validate.py", 2),
    ("UserPromptSubmit", None, "osprey_workspace_delta.py", 3),
    ("UserPromptSubmit", None, "osprey_control_context.py", 3),
    ("UserPromptSubmit", None, "osprey_turn_state.py", 3),
    ("Stop", None, "osprey_turn_state.py", 3),
    ("Stop", None, "osprey_approval.py", 5),
    ("StopFailure", None, "osprey_turn_state.py", 3),
    ("StopFailure", None, "osprey_approval.py", 5),
)


def _wired(settings: dict, event: str) -> list[tuple[str | None, str, int]]:
    """The framework hooks ``settings.json`` wires to *event*, in render order.

    Each entry is ``(matcher, script name, timeout)``. The interpreter prefix
    is dropped: it is the render's venv path and says nothing about wiring.
    """
    wired: list[tuple[str | None, str, int]] = []
    for rule in settings["hooks"].get(event, []):
        for hook in rule["hooks"]:
            script = hook["command"].split("/.claude/hooks/")[-1].split('"')[0]
            wired.append((rule.get("matcher"), script, hook["timeout"]))
    return wired


def _selection_without(manager: TemplateManager, *dropped: str) -> dict[str, list[str]]:
    """The demo bundle's artifact selection, minus *dropped* hooks."""
    artifacts = {
        key: list(value) for key, value in manager._effective_artifacts("demo", None).items()
    }
    for name in dropped:
        assert name in artifacts["hooks"], f"{name} is not in the bundle selection to begin with"
        artifacts["hooks"].remove(name)
    return artifacts


def _project_with_hooks(
    tmp_path: Path, name: str, *, dropped: tuple[str, ...] = (), config_fields: dict | None = None
) -> Path:
    """A built project whose profile selects every hook but *dropped*.

    The preset's ``config:`` and any *config_fields* are applied in one edit
    before the single regen, because the write-gate floor reads the render:
    a project regenerated with the framework template's config alone is not
    the deployment under test.
    """
    from osprey.cli.build_profile import resolve_build_profile
    from osprey.utils.config_writer import config_update_fields

    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name=name,
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
        repo_root=bundle_source_root("demo"),
        artifacts=_selection_without(manager, *dropped),
    )
    profile, _profile_dir = resolve_build_profile(None, preset="demo")
    config_update_fields(project / "config.yml", {**profile.config, **(config_fields or {})})
    manager.regenerate_claude_code(project)
    return project


def test_full_selection_wires_every_framework_hook(built_demo_project):
    """A profile that selects every hook gets the whole framework wiring."""
    settings = json.loads((built_demo_project / ".claude" / "settings.json").read_text())

    for event in ("SessionStart", "UserPromptSubmit", "Stop", "StopFailure"):
        expected = [
            (matcher, script, timeout)
            for wired_event, matcher, script, timeout in _FRAMEWORK_EVENT_WIRING
            if wired_event == event
        ]
        assert _wired(settings, event) == expected, f"{event} wiring drifted"


def test_dropping_panels_context_unwires_it_and_leaves_the_rest(tmp_path):
    """A hook the profile does not select is wired to nothing.

    The manifest gate already keeps the script itself out of ``.claude/hooks/``.
    A ``SessionStart`` entry still naming it would be a command that cannot run,
    silenced by the ``|| true`` the entry carries.
    """
    project = _project_with_hooks(tmp_path, "no-panels-context", dropped=("panels-context",))
    settings = json.loads((project / ".claude" / "settings.json").read_text())

    scripts = [script for _matcher, script, _timeout in _wired(settings, "SessionStart")]
    assert "osprey_panels_context.py" not in scripts
    assert scripts == [
        "osprey_config_drift.py",
        "osprey_control_context.py",
        "osprey_turn_state.py",
    ]


def test_dropping_turn_state_leaves_approval_alone_on_stop(tmp_path):
    """Without turn state, ``Stop``/``StopFailure`` carry the approval hook alone."""
    project = _project_with_hooks(tmp_path, "no-turn-state", dropped=("turn-state",))
    settings = json.loads((project / ".claude" / "settings.json").read_text())

    assert _wired(settings, "Stop") == [(None, "osprey_approval.py", 5)]
    assert _wired(settings, "StopFailure") == [(None, "osprey_approval.py", 5)]
    assert "osprey_turn_state.py" not in json.dumps(settings["hooks"])


def _approval_matchers(settings: dict, event: str) -> list[str]:
    """The matchers of every *event* rule that runs the approval hook."""
    return [
        rule["matcher"]
        for rule in settings["hooks"].get(event, [])
        if any("/.claude/hooks/osprey_approval.py" in h["command"] for h in rule["hooks"])
    ]


def test_every_approval_matcher_has_a_post_tool_use_twin(built_demo_project):
    """An asked call that ran is recorded as approved, on every approval matcher."""
    settings = json.loads((built_demo_project / ".claude" / "settings.json").read_text())
    pre = _approval_matchers(settings, "PreToolUse")
    assert pre, "the demo render wires the approval hook"
    assert _approval_matchers(settings, "PostToolUse") == pre
    for rule in settings["hooks"]["PostToolUse"]:
        for hook in rule["hooks"]:
            if "osprey_approval.py" in hook["command"]:
                assert "--budget" not in hook["command"]
                assert hook["timeout"] == 5


def test_post_tool_use_failure_carries_the_twins(built_demo_project):
    """A call that ran and failed was still approved."""
    settings = json.loads((built_demo_project / ".claude" / "settings.json").read_text())
    assert _approval_matchers(settings, "PostToolUseFailure") == _approval_matchers(
        settings, "PreToolUse"
    )


def test_dropping_approval_unwires_its_outcome_entries(tmp_path):
    """No approval hook, no outcome entries on any event."""
    project = _project_with_hooks(
        tmp_path,
        "no-approval-outcomes",
        dropped=("approval",),
        config_fields={
            "control_system.writes": "never",
        },
    )
    settings = json.loads((project / ".claude" / "settings.json").read_text())
    for event in ("PostToolUse", "PostToolUseFailure", "Stop", "StopFailure"):
        assert _approval_matchers(settings, event) == [], event
        assert all(
            "osprey_approval.py" not in hook["command"]
            for rule in settings["hooks"].get(event, [])
            for hook in rule["hooks"]
        ), event


def test_dropping_a_server_attached_hook_unwires_it(tmp_path):
    """Server-attached hooks follow the selection too, not just server enablement."""
    project = _project_with_hooks(tmp_path, "no-error-guidance", dropped=("error-guidance",))
    settings = json.loads((project / ".claude" / "settings.json").read_text())

    assert "osprey_error_guidance.py" not in json.dumps(settings["hooks"])
    # The rest of the PostToolUse chain still runs.
    assert "osprey_cf_feedback_capture.py" in json.dumps(settings["hooks"])


def test_build_refuses_an_unselected_write_gate(tmp_path):
    """Writes armed, a write-capable server enabled, and no approval hook: refuse.

    Dropping the hook used to leave the server's ``PreToolUse`` entry pointing
    at a script the manifest gate had not installed — a write gate that was
    silently not there.
    """
    from osprey_connectors.errors import BuildProfileError

    with pytest.raises(BuildProfileError) as excinfo:
        _project_with_hooks(
            tmp_path,
            "unselected-approval",
            dropped=("approval",),
            config_fields={"control_system.writes": "allowed"},
        )
    message = str(excinfo.value)
    assert "approval" in message and "controls" in message


def test_readonly_deployment_may_drop_the_write_gates(tmp_path):
    """With writes off everywhere there is no write to gate, and no refusal."""
    project = _project_with_hooks(
        tmp_path,
        "readonly-no-approval",
        dropped=("approval",),
        config_fields={
            "control_system.writes": "never",
        },
    )
    settings = json.loads((project / ".claude" / "settings.json").read_text())
    assert "osprey_approval.py" not in json.dumps(settings["hooks"])


def test_deselecting_writes_check_keeps_the_runtime_write_tool_list(tmp_path):
    """``hook_config.json`` describes the tools, not the wiring.

    The audit middleware's read-only clamp reads its ``write_tools`` at run
    time and is there whether or not the writes-check hook is. Narrowing that
    list along with the wiring would hand a read-only deployment a safety file
    that names no write tool at all.
    """
    project = _project_with_hooks(
        tmp_path,
        "no-writes-check",
        dropped=("writes-check",),
        config_fields={
            "control_system.writes": "never",
            # A `never` render with read/write-mixed tools must select
            # writes-check (BC-2), so the only mixed server is off: what is
            # left is the pure-write tools the static deny covers, and the
            # runtime list must still name them.
            "claude_code.servers.python.enabled": False,
        },
    )
    hook_config = json.loads((project / ".claude" / "hooks" / "hook_config.json").read_text())
    assert "mcp__controls__channel_write" in hook_config["write_tools"]

    settings = json.loads((project / ".claude" / "settings.json").read_text())
    assert "osprey_writes_check.py" not in json.dumps(settings["hooks"])


def test_a_sibling_data_directory_grants_no_read_permission(tmp_path):
    """No directory name earns the agent a Read permission by existing.

    A `data/textbooks` tree beside the project used to be granted `Read(.../**)`
    by its name alone — an undeclared convention, documented nowhere, that a
    deployer could neither find in a profile nor revoke through one. The
    supported seam is `claude_code.permissions.allow`.

    The project's own name carries the word: a rule that names the project's
    directory by absolute path (the chat's uploads directory does) spells it
    without granting the sibling anything, so what is looked for is the sibling
    tree itself, by any spelling of its path.
    """
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    textbooks = out_dir / "data" / "textbooks"
    textbooks.mkdir(parents=True)

    manager = TemplateManager()
    project = create_project_with_manifest(
        manager,
        project_name="hw-textbooks",
        output_dir=out_dir,
        data_bundle="hello_world",
        repo_root=bundle_source_root("hello_world"),
    )
    _apply_preset_config(manager, project, "hello-world")

    settings = json.loads((project / ".claude" / "settings.json").read_text())
    granted = [entry for entry in settings["permissions"]["allow"] if "data/textbooks" in entry]
    assert granted == [], f"a directory name granted a Read permission: {granted}"


def _registered_workspace_tools() -> set[str]:
    """Names the workspace server registers, importing the modules its factory imports."""
    import ast
    import asyncio
    import importlib

    import osprey.mcp_server.workspace.server as server_module

    tree = ast.parse(Path(server_module.__file__).read_text(encoding="utf-8"))
    modules = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "osprey.mcp_server.workspace.tools"
        for alias in node.names
    ]
    assert modules, "server.py no longer imports its tool modules from the tools package"
    for name in modules:
        importlib.import_module(f"osprey.mcp_server.workspace.tools.{name}")
    return {t.name for t in asyncio.run(server_module.mcp.list_tools())}


_WORKSPACE_TOOL_REF = re.compile(r"mcp__osprey_workspace__([a-z_]+)")
_BACKTICKED_CALL = re.compile(r"`([a-z_]+)\(")


def test_rendered_prompts_name_only_registered_workspace_tools(built_demo_project):
    """Every workspace tool an agent, rule, skill or CLAUDE.md names is one the server serves."""
    project = built_demo_project
    texts = [project / "CLAUDE.md"]
    for pattern in ("agents/*.md", "rules/*.md", "skills/**/SKILL.md"):
        texts.extend((project / ".claude").glob(pattern))
    registered = _registered_workspace_tools()
    named: dict[str, set[str]] = {}
    for path in texts:
        for tool in _WORKSPACE_TOOL_REF.findall(path.read_text(encoding="utf-8")):
            named.setdefault(tool, set()).add(path.name)
    assert named, "no rendered prompt names a workspace tool; the scan found nothing"
    unknown = {tool: sorted(files) for tool, files in named.items() if tool not in registered}
    assert not unknown, f"rendered prompts name unregistered workspace tools: {unknown}"


@pytest.mark.parametrize(
    "template",
    [
        "claude/rules/logbook-assistant.md",
        "claude/rules/artifacts.md",
        "claude/agents/data-visualizer.md.j2",
        "claude/skills/session-report/SKILL.md",
        "claude/skills/diagnose/SKILL.md",
    ],
)
def test_artifact_prompts_call_only_registered_workspace_tools(template):
    """Bare backticked artifact calls in the prompt templates are registered tools.

    The ariel-gated CLAUDE.md lines do not render on the preset, so the
    template source is scanned directly; a rule that is a head piece with
    parts is scanned as the head and every part.
    """
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    root = Path(__file__).parents[2] / "src" / "osprey" / "templates" / "claude_code"
    sources = [template]
    if template == "claude/rules/logbook-assistant.md":
        pieces = instruction_pieces()
        assert pieces.get("logbook-assistant").source == template
        parts = [p.source for p in pieces.all() if p.name.startswith("logbook-assistant-")]
        assert parts, "the logbook-assistant rule has no parts"
        sources += parts
    text = "\n".join((root / source).read_text(encoding="utf-8") for source in sources)
    calls = {name for name in _BACKTICKED_CALL.findall(text) if name.startswith("artifact_")}
    # Bare backticked names too, minus the id parameters (`artifact_id`, `artifact_ids`).
    calls |= {
        m.group(1)
        for m in re.finditer(r"`(artifact_[a-z_]+)`", text)
        if not m.group(1).endswith(("_id", "_ids"))
    }
    registered = _registered_workspace_tools()
    assert not calls - registered, f"{template}: {sorted(calls - registered)}"
