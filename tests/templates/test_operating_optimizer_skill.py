"""The ``operating-optimizer`` skill renders only with the optimizer server, and says what the agent cannot do.

``tests/integration/test_preset_static.py`` resolves ``mcp__`` names in ``*.md``
skills only, not in a ``.md.j2`` like this one, so the check is made here.
"""

from __future__ import annotations

import asyncio
import importlib
import pkgutil
import re

import yaml
from tests._skill_text import skill_template

from osprey.cli.templates.manager import TemplateManager

SKILL = "claude_code/claude/skills/operating-optimizer/SKILL.md.j2"


def _render(servers: set[str]) -> str:
    return skill_template(TemplateManager().jinja_env, SKILL).render(enabled_servers=servers)


def test_it_renders_nothing_without_the_optimizer_server():
    assert _render({"controls", "bluesky"}).strip() == ""


def test_it_renders_a_skill_with_the_optimizer_server():
    text = _render({"optimizer"})
    assert text.startswith("---"), "the Jinja guard must not leak into the rendered file"
    front = yaml.safe_load(text.split("---", 2)[1])
    assert front["name"] == "operating-optimizer"


def test_it_says_the_agent_cannot_start_resume_or_restore():
    text = re.sub(r"\s+", " ", _render({"optimizer"})).lower()
    assert "cannot start, resume or restore" in text
    assert "nothing is restored" in text


def test_it_says_where_a_stopped_run_can_leave_the_machine():
    text = re.sub(r"\s+", " ", _render({"optimizer"}))
    after = text[text.index("## After a cancel or a failure") :]
    assert "last setpoints written, which can lie between two points" in after
    assert "`interrupted_move`" in after
    assert "check the machine" in after


def test_a_knob_counts_as_not_written_only_when_no_write_to_it_is_uncertain():
    text = re.sub(r"\s+", " ", _render({"optimizer"}))
    after = text[text.index("## After a cancel or a failure") :]
    assert "may or may not have landed. Ask the operator to check that knob" in after
    assert "`last_written` is null and `uncertain` is false: this move did not write" in after
    assert "does not mean that none was stopped" in after


def test_what_the_operator_is_told_of_a_draft_has_its_writes():
    text = re.sub(r"\s+", " ", _render({"optimizer"}))
    told = text[text.index("everything they would approve") :]
    assert "largest change per write (`max_steps`)" in told
    assert "`writes`" in told
    assert "`held_variables`" in told
    assert "except in a plugin environment" in told


def test_every_tool_it_names_is_an_optimizer_tool():
    from osprey.mcp_server.optimizer import server, tools

    for found in pkgutil.iter_modules(tools.__path__):
        importlib.import_module(f"{tools.__name__}.{found.name}")
    registered = {tool.name for tool in asyncio.run(server.mcp.list_tools())}
    named = set(re.findall(r"mcp__optimizer__(\w+)", _render({"optimizer"})))
    assert named, "the skill names no optimizer tool"
    assert named <= registered


def test_it_opens_the_panel_only_where_the_workspace_server_can():
    from osprey.mcp_server.workspace import server
    from osprey.mcp_server.workspace.tools import panel_tools  # noqa: F401  registers the tools

    registered = {tool.name: tool for tool in asyncio.run(server.mcp.list_tools())}
    text = _render({"optimizer", "osprey_workspace"})
    named = set(re.findall(r"mcp__osprey_workspace__(\w+)", text))
    assert named == {"open_panel"}
    assert named <= set(registered)
    # The step names the tool's own parameters, so the first call is accepted.
    step = text[text.index("mcp__osprey_workspace__open_panel") :].split("\n6. ")[0]
    arguments = set(re.findall(r"`(\w+)`", step)) - {"list_panels"}
    assert arguments == {"panel_id", "place"}
    assert arguments <= set(registered["open_panel"].parameters["properties"])
    assert "mcp__osprey_workspace__" not in _render({"optimizer"})
