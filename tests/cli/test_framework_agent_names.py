"""The framework agent names CLAUDE.md introduces come from the build catalog.

``CLAUDE.md.j2`` introduces each framework agent in prose of its own and lists
every other enabled agent in a generic roster loop. Which names count as
framework agents is the catalog's ``agents/<name>`` rows, handed to the
template as ``framework_agent_names`` — one list, not a template literal kept
in step with the registry by hand.
"""

import yaml

from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog
from osprey.cli.templates import claude_code
from osprey.cli.templates.manager import TemplateManager
from osprey.registry.mcp import FRAMEWORK_AGENTS
from tests._preset_data import create_project_as_built

TEMPLATE = "claude_code/CLAUDE.md.j2"

# The literal CLAUDE.md.j2 carried before the names came from the catalog.
_PREVIOUS_LITERAL = (
    '{% set in_core_agents = ["channel-finder", "logbook-search", '
    '"logbook-deep-research", "data-visualizer", "facility-knowledge", '
    '"facility-knowledge-graph", "pyat-specialist"] -%}\n'
)


def _catalog_agent_names() -> set[str]:
    return {
        name.removeprefix("agents/")
        for name in BuildArtifactCatalog.default().all_names()
        if name.startswith("agents/")
    }


def test_catalog_agent_rows_are_the_framework_agents():
    assert _catalog_agent_names() == set(FRAMEWORK_AGENTS)


def test_context_value_is_the_catalog_agent_names():
    assert set(claude_code.framework_agent_names()) == _catalog_agent_names()


def test_template_carries_no_agent_name_literal():
    manager = TemplateManager()
    source, _, _ = manager.jinja_env.loader.get_source(manager.jinja_env, TEMPLATE)
    assert "in_core_agents" not in source
    assert "framework_agent_names" in source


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
    env = manager.jinja_env
    current_source, _, _ = env.loader.get_source(env, TEMPLATE)
    marker = "## Agents\n"
    assert current_source.count(marker) == 1
    previous_source = current_source.replace(marker, _PREVIOUS_LITERAL + marker).replace(
        "a.name not in framework_agent_names", "a.name not in in_core_agents"
    )

    current = env.get_template(TEMPLATE).render(**ctx)
    previous = env.from_string(previous_source).render(**ctx)

    assert current == previous
    # The roster loop lists the non-framework agent and no framework one.
    assert "- **beamline-helper** — A project agent outside the framework set." in current
    for name in FRAMEWORK_AGENTS:
        assert current.count(f"- **{name}** —") <= 1
