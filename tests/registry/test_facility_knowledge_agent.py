"""Tests for the facility-knowledge AgentDefinition registration.

Verifies that:
- The agent appears in FRAMEWORK_AGENTS with the correct metadata.
- server_dependency is NOT set (facility-knowledge has no server dep).
- resolve_agents() returns facility-knowledge enabled in a default build.
- The agent template renders correctly with the four allowed tools.
- The gate keyword in enabled_agents guards the template output.
"""

from __future__ import annotations

import pytest

from osprey.cli.templates.claude_code import bundled_helper_text
from osprey.registry.mcp import FRAMEWORK_AGENTS, resolve_agents, resolve_servers
from tests.registry._ctx import base_ctx

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_agent(agents: list[dict]) -> dict:
    matches = [a for a in agents if a["name"] == "facility-knowledge"]
    assert len(matches) == 1, "Expected exactly one facility-knowledge agent"
    return matches[0]


# ---------------------------------------------------------------------------
# FRAMEWORK_AGENTS catalog
# ---------------------------------------------------------------------------


class TestFacilityKnowledgeAgentCatalog:
    """The AgentDefinition is correctly wired in FRAMEWORK_AGENTS."""

    def test_present_in_framework_agents(self):
        assert "facility-knowledge" in FRAMEWORK_AGENTS

    def test_name_field(self):
        adef = FRAMEWORK_AGENTS["facility-knowledge"]
        assert adef.name == "facility-knowledge"

    def test_description_is_non_empty(self):
        adef = FRAMEWORK_AGENTS["facility-knowledge"]
        assert adef.description

    def test_unconditional_enabled_framework_agent(self):
        """facility-knowledge must be unconditional — no gating on a config key — and
        declares no server_dependency; it is enabled by default and not custom."""
        adef = FRAMEWORK_AGENTS["facility-knowledge"]
        assert (adef.condition, adef.server_dependency, adef.default_enabled, adef.is_custom) == (
            None,
            None,
            True,
            False,
        )


# ---------------------------------------------------------------------------
# resolve_agents() output
# ---------------------------------------------------------------------------


class TestFacilityKnowledgeAgentResolved:
    """resolve_agents() includes facility-knowledge enabled in a default build."""

    def test_appears_in_resolved_agents(self):
        ctx = base_ctx()
        servers = resolve_servers({}, ctx)
        agents = resolve_agents({}, ctx, resolved_servers=servers)
        names = [a["name"] for a in agents]
        assert "facility-knowledge" in names

    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            pytest.param("enabled", True, id="enabled-by-default"),
            pytest.param("is_custom", False, id="is-not-custom"),
        ],
    )
    def test_the_agent_resolves_with_its_default_flags(self, key, expected):
        ctx = base_ctx()
        servers = resolve_servers({}, ctx)
        agents = resolve_agents({}, ctx, resolved_servers=servers)
        agent = _get_agent(agents)
        assert agent[key] is expected

    def test_can_be_disabled_via_config(self):
        ctx = base_ctx()
        servers = resolve_servers({}, ctx)
        agents = resolve_agents(
            {"agents": {"facility-knowledge": {"enabled": False}}},
            ctx,
            resolved_servers=servers,
        )
        agent = _get_agent(agents)
        assert agent["enabled"] is False

    def test_description_propagates(self):
        ctx = base_ctx()
        servers = resolve_servers({}, ctx)
        agents = resolve_agents({}, ctx, resolved_servers=servers)
        agent = _get_agent(agents)
        assert agent["description"]


# ---------------------------------------------------------------------------
# Template rendering
# ---------------------------------------------------------------------------


class TestFacilityKnowledgeAgentTemplate:
    """The agent template renders correctly with all four required tools."""

    def _full_ctx(self, enabled: bool = True, **overrides):
        ctx = base_ctx(**overrides)
        claude_code_cfg = overrides.pop("_claude_code_config", {})
        ctx.setdefault("facility_name", "Test Facility")
        ctx["servers"] = resolve_servers(claude_code_cfg, ctx)
        ctx["agents"] = []
        ctx["enabled_servers"] = {s["name"] for s in ctx["servers"] if s["enabled"]}
        ctx["enabled_agents"] = {"facility-knowledge"} if enabled else set()
        return ctx

    def _render(self, tm, ctx: dict) -> str:
        return bundled_helper_text(tm.jinja_env, "facility-knowledge", ctx)

    def test_renders_when_enabled(self, template_manager):
        ctx = self._full_ctx(enabled=True)
        rendered = self._render(template_manager, ctx)
        assert rendered.strip()

    def test_renders_empty_when_disabled(self, template_manager):
        ctx = self._full_ctx(enabled=False)
        rendered = self._render(template_manager, ctx)
        assert not rendered.strip(), "Template must produce no output when agent is disabled"

    @pytest.mark.parametrize(
        "expected",
        [
            pytest.param("mcp__osprey_facility_knowledge__list_concepts", id="list_concepts_tool"),
            pytest.param("mcp__osprey_facility_knowledge__read_concept", id="read_concept_tool"),
            pytest.param("mcp__osprey_facility_knowledge__search", id="search_tool"),
            pytest.param("mcp__osprey_facility_knowledge__view_asset", id="view_asset_tool"),
            pytest.param("mcp__osprey_workspace__submit_response", id="submit_response_tool"),
            pytest.param("name: facility-knowledge", id="frontmatter_name_field"),
        ],
    )
    def test_contains(self, template_manager, expected):
        rendered = self._render(template_manager, self._full_ctx(enabled=True))
        assert expected in rendered

    def test_disallowed_tools_present(self, template_manager):
        """The disallowedTools: frontmatter line pins exactly the blocked tools, in order."""
        ctx = self._full_ctx(enabled=True)
        rendered = self._render(template_manager, ctx)
        expected = (
            "disallowedTools: Bash, Read, Write, Edit, Glob, Grep, WebFetch, WebSearch, "
            "NotebookEdit, Task, Skill, Agent"
        )
        assert expected in rendered.splitlines()

    def test_no_capabilities_tool(self, template_manager):
        """capabilities is a server-level introspection tool, not exposed to the agent."""
        ctx = self._full_ctx(enabled=True)
        rendered = self._render(template_manager, ctx)
        assert "mcp__osprey_facility_knowledge__capabilities" not in rendered

    def test_no_draft_concept_tool(self, template_manager):
        """draft_concept is write-gated; the agent must not have it in tools:."""
        ctx = self._full_ctx(enabled=True)
        rendered = self._render(template_manager, ctx)
        # Must not appear in the tools: line (may appear in body text mentioning write gates)
        lines = rendered.splitlines()
        tools_line = next((line for line in lines if line.startswith("tools:")), "")
        assert "draft_concept" not in tools_line

    def test_tells_the_agent_to_cite_a_concept_as_a_link(self, template_manager):
        ctx = self._full_ctx(enabled=True)
        rendered = self._render(template_manager, ctx)
        assert "Cite each concept as a link" in rendered
        assert "[<title>](<url>)" in rendered

    def test_tells_the_agent_to_link_concepts_in_its_reply_to_the_parent(self, template_manager):
        ctx = self._full_ctx(enabled=True)
        rendered = self._render(template_manager, ctx)
        assert "name it as its markdown link" in rendered
