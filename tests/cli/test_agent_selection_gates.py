"""Templates gated on a helper see the login's own selection, not the registry's.

The registry enables every helper whose server and condition hold, which for a
login that states its own lists is wider than what the login selects. The build
writes only the selected helpers, and every template and instruction piece gated
on ``enabled_agents`` must agree with that: a login that selects no logbook
helper gets no text that assumes one. The reported-events skill is the case that
showed it, since it renders only beside the channel-finder and a logbook helper.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.cli.templates import claude_code
from osprey.cli.templates.manager import TemplateManager
from tests._preset_data import bundle_source_root
from tests.cli._template_projects import create_project_with_manifest

SKILL = Path(".claude/skills/reported-events/SKILL.md")


def _render(tmp_path: Path, agents: list[str]) -> Path:
    """The demo bundle rendered with *agents* as the login's own helper list."""
    manager = TemplateManager()
    selection = {k: list(v) for k, v in manager._effective_artifacts("demo", None).items()}
    # The demo bundle enables both logbook helpers in the registry, so a
    # selection without them is what tells the two sets apart.
    assert {"logbook-search", "logbook-deep-research"} <= set(selection["agents"])
    selection["agents"] = agents
    return create_project_with_manifest(
        manager,
        project_name="own-lists",
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
        artifacts=selection,
        repo_root=bundle_source_root("demo"),
    )


def _has_skill(project: Path) -> bool:
    skill = project / SKILL
    return skill.is_file() and bool(skill.read_text(encoding="utf-8").strip())


def test_a_login_without_a_logbook_helper_gets_no_reported_events_skill(tmp_path):
    project = _render(tmp_path, ["channel-finder", "facility-knowledge"])
    assert not _has_skill(project)

    TemplateManager().regenerate_claude_code(project)
    assert not _has_skill(project)


@pytest.mark.parametrize("logbook_helper", ["logbook-search", "logbook-deep-research"])
def test_a_login_with_the_channel_finder_and_a_logbook_helper_gets_it(tmp_path, logbook_helper):
    project = _render(tmp_path, ["channel-finder", logbook_helper])
    assert _has_skill(project)

    TemplateManager().regenerate_claude_code(project)
    assert _has_skill(project)


def test_select_agents_narrows_the_gate_set_with_the_helpers():
    ctx = {
        "agents": [
            {"name": "channel-finder", "enabled": True},
            {"name": "logbook-search", "enabled": True},
            {"name": "data-visualizer", "enabled": False},
            {"name": "app-helper", "enabled": True, "app": "some-app"},
        ],
        "enabled_agents": {"channel-finder", "logbook-search", "app-helper"},
    }
    claude_code.select_agents(ctx, {".claude/agents/channel-finder.md"})

    assert [a["name"] for a in ctx["agents"]] == ["channel-finder", "app-helper"]
    assert ctx["enabled_agents"] == {"channel-finder", "app-helper"}
