"""The helper roster is one generated piece, sourced from the agent registry.

Every framework agent is a catalog ``agents/<name>`` row and an entry of
``FRAMEWORK_AGENTS``. The entry's ``description`` is the one line every reader
sees: the helper's own frontmatter, the settings page and the main session's
roster. Its ``delegation`` is the routing the roster adds under that line. The
roster piece is read always by the main session only, and no ``CLAUDE*.md``
variant carries a roster of its own.
"""

from pathlib import Path

import pytest
import yaml

from osprey.agent_runner.build_artifacts.catalog import (
    BuildArtifactCatalog,
    instruction_pieces,
    piece_readers,
)
from osprey.cli.templates import claude_code
from osprey.cli.templates.claude_code import compose_pieces
from osprey.cli.templates.manager import TemplateManager
from osprey.registry.mcp import FRAMEWORK_AGENTS
from tests._preset_data import create_project_as_built

ROSTER = "claude_code/claude/rules/_parts/helper-roster-list.md.j2"
#: The logbook login's rule: its head piece and the parts named after it.
LOGBOOK_RULE = "logbook-assistant"
VARIANTS = (
    "claude/rules/control-assistant.md",
    "claude/rules/channel-finder-assistant.md",
    "claude/rules/knowledge-assistant.md",
    f"claude/rules/{LOGBOOK_RULE}.md",
)


def _rule_part_sources(rule: str) -> list[str]:
    """The sources of every part of *rule*, in placement order."""
    sources = [p.source for p in instruction_pieces().all() if p.name.startswith(f"{rule}-")]
    assert sources, f"the {rule} rule has no parts"
    return sources


def _catalog_agent_names() -> set[str]:
    return {
        name.removeprefix("agents/")
        for name in BuildArtifactCatalog.default().all_names()
        if name.startswith("agents/")
    }


def test_catalog_agent_rows_are_the_framework_agents():
    assert _catalog_agent_names() == set(FRAMEWORK_AGENTS)


def test_context_value_is_the_catalog_agent_names(tmp_path):
    _, ctx = _all_agents_ctx(tmp_path)
    assert _catalog_agent_names() <= {a["name"] for a in ctx["agents"]}
    assert "framework_agent_names" not in ctx


def test_template_carries_no_agent_name_literal():
    manager = TemplateManager()
    env = manager.jinja_env
    roster, _, _ = env.loader.get_source(env, ROSTER)
    for name in FRAMEWORK_AGENTS:
        assert name not in roster
    assert instruction_pieces().get(LOGBOOK_RULE).source == f"claude/rules/{LOGBOOK_RULE}.md"
    for variant in (*VARIANTS, *_rule_part_sources(LOGBOOK_RULE)):
        source, _, _ = env.loader.get_source(env, f"claude_code/{variant}")
        assert "## Agents" not in source, variant
        assert "agents |" not in source, variant


def test_the_roster_is_main_only_and_always_read():
    kinds = {"helper-roster": "authored", "helper-roster-list": "generated"}
    for name, kind in kinds.items():
        piece = instruction_pieces().get(name)
        assert piece.readers == piece_readers("main", "always", ("claude-md",))
        assert piece.kind == kind
        assert piece.homes == ("claude-md",)


def _roster(env, ctx) -> str:
    """The roster as the main session reads it: the prose, then the computed list."""
    pieces = instruction_pieces()
    placed = [
        piece
        for piece in (pieces.get("helper-roster"), pieces.get("helper-roster-list"))
        if pieces.holds(piece, ctx)
    ]
    return compose_pieces(env, placed, ctx)


def test_every_framework_agent_carries_one_line_and_its_routing():
    for name, adef in FRAMEWORK_AGENTS.items():
        assert adef.description.strip(), name
        assert "\n" not in adef.description, name
        # The helper's frontmatter quotes the line.
        assert '"' not in adef.description, name
        assert adef.delegation and adef.delegation.strip(), name


def _all_agents_ctx(tmp_path) -> tuple[TemplateManager, dict]:
    """A real demo project's render context with every agent switched on."""
    manager = TemplateManager()
    project_dir = create_project_as_built(
        manager,
        project_name="framework-agent-names",
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
    )
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    ctx = claude_code.build_claude_code_context(
        manager.template_root, manager.jinja_env, project_dir, config
    )
    ctx["agents"] = [dict(a, enabled=True) for a in ctx["agents"]] + [
        {
            "name": "beamline-helper",
            "enabled": True,
            "description": "A project agent outside the framework set.",
            "delegation": None,
            "is_custom": True,
        }
    ]
    ctx["enabled_agents"] = {a["name"] for a in ctx["agents"]}
    return manager, ctx


def test_rendered_instructions_are_byte_identical_to_the_literal(tmp_path):
    manager, ctx = _all_agents_ctx(tmp_path)
    current = _roster(manager.jinja_env, ctx)

    assert current.count("## Agents\n") == 1
    # Each enabled agent has one entry, a framework one opening on its description.
    for name, adef in FRAMEWORK_AGENTS.items():
        assert current.count(f"- **{name}** —") == 1, name
        assert f"- **{name}** — {adef.description}\n" in current, name
    assert "- **beamline-helper** — A project agent outside the framework set." in current
    # The routing is rendered over the context: no template text survives.
    assert "{%" not in current and "{{" not in current
    # Cross-agent clauses follow what the login enables.
    assert "then to **data-visualizer** if a plot is needed" in current
    assert "goes to **pyat-specialist**, not here" in current


def test_a_routing_clause_follows_the_enabled_agents(tmp_path):
    manager, ctx = _all_agents_ctx(tmp_path)
    ctx["agents"] = [a for a in ctx["agents"] if a["name"] != "data-visualizer"]
    ctx["enabled_agents"] = {a["name"] for a in ctx["agents"]}
    current = _roster(manager.jinja_env, ctx)

    assert "**data-visualizer**" not in current
    assert "Channel-finder returns *addresses*, not values" in current


def test_no_enabled_agent_renders_no_roster():
    env = TemplateManager().jinja_env
    assert not _roster(env, {"agents": []})


# ── The page and the roster agree ─────────────────────────────────────────


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.cli._lifecycle_build import invoke_build
    from tests.cli.test_app_agents_build import _knob_repo

    repo = _knob_repo(tmp_path_factory.mktemp("roster"), build=False)
    result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    return repo / "build"


def test_the_page_lists_each_helper_with_its_roster_line(built: Path):
    from osprey.interfaces.web_terminal.settings_page.render_reader import read_render

    claude_md = (built / "CLAUDE.md").read_text(encoding="utf-8")
    page = {helper.name: helper.description for helper in read_render(built).helpers}
    framework = set(page) & set(FRAMEWORK_AGENTS)

    assert framework, sorted(page)
    for name in framework:
        description = FRAMEWORK_AGENTS[name].description
        assert page[name] == description, name
        assert f"- **{name}** — {description}\n" in claude_md, name
    # Every helper the build ships is on the roster.
    listed = {line.split("**")[1] for line in claude_md.splitlines() if line.startswith("- **")}
    assert set(page) <= listed
