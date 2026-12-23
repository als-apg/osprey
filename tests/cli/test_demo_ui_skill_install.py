"""The 4-point framework wiring of three shipped skills, and the demo-ui skill's prose.

The wiring table covers registry, template, preset and manifest, plus one real
``TemplateManager.create_project`` build so a missed registration cannot leave a
SKILL.md in the template tree but absent from a built project. The other two
skills' prose is pinned in ``test_operating_bluesky_plans_skill_install.py`` and
``test_writing_bluesky_plans_skill_install.py``.

The demo-ui content assertions pin the demo's run surface: the workspace panel tools it
choreographs must be the ones the workspace MCP server actually exposes, and the
two disciplines that make a demo repeatable in front of an audience -- reading
the live panel inventory instead of guessing IDs, and restoring the starting
layout -- must survive future edits.
"""

import re
from pathlib import Path

import pytest
import yaml

from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog
from osprey.cli.templates import manifest
from osprey.cli.templates.manager import TemplateManager
from tests._preset_data import create_project_as_built

TEMPLATE_ROOT = Path(__file__).parent.parent.parent / "src" / "osprey" / "templates" / "claude_code"
PRESETS_DIR = Path(__file__).parent.parent.parent / "src" / "osprey" / "profiles" / "presets"

SKILL_PATH = TEMPLATE_ROOT / "claude" / "skills" / "demo-ui" / "SKILL.md"


@pytest.fixture(scope="module")
def demo_project(tmp_path_factory):
    """One demo project, installed via the standard build path."""
    return create_project_as_built(
        TemplateManager(),
        project_name="skill-install-test",
        output_dir=tmp_path_factory.mktemp("skill-install"),
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
    )


@pytest.mark.parametrize("skill", ["demo-ui", "operating-bluesky-plans", "writing-bluesky-plans"])
class TestSkillWiring:
    """Each wiring point names the skill, and the skill lands on disk.

    ``templates/claude_code/claude/skills/`` artifacts are installed by ``osprey
    build`` / ``TemplateManager.create_project`` (BuildArtifactCatalog + preset
    artifact resolution), not by the ``osprey`` plugin marketplace, which only
    serves the separate ``plugins/osprey/skills/`` family.
    """

    def test_registered(self, skill):
        """Wiring point 1: BuildArtifactCatalog registration."""
        art = BuildArtifactCatalog.default().get(f"skills/{skill}")
        assert art is not None
        assert art.output_path == f".claude/skills/{skill}/SKILL.md"
        assert art.template_path == f"claude/skills/{skill}/SKILL.md"

    def test_has_frontmatter(self, skill):
        """Wiring point 2: the skill bundle template file itself."""
        path = TEMPLATE_ROOT / "claude" / "skills" / skill / "SKILL.md"
        skill_text = path.read_text(encoding="utf-8")
        assert skill_text.startswith("---")
        assert f"name: {skill}" in skill_text

    def test_demo_lists_the_skill(self, skill):
        """Wiring point 3: the preset's ``skills:`` directive."""
        profile = yaml.safe_load((PRESETS_DIR / "demo.yml").read_text(encoding="utf-8"))
        assert skill in profile["skills"]

    def test_in_regen_tracked_files(self, skill):
        """Wiring point 4: the regen-tracked-files fallback list."""
        assert f".claude/skills/{skill}/SKILL.md" in manifest.REGEN_TRACKED_FILES

    def test_demo_build_installs_the_skill(self, demo_project, skill):
        installed = demo_project / ".claude" / "skills" / skill / "SKILL.md"
        assert installed.exists(), f"Skill not installed at {installed}"
        template = TEMPLATE_ROOT / "claude" / "skills" / skill / "SKILL.md"
        assert installed.read_text(encoding="utf-8") == template.read_text(encoding="utf-8")

    def test_resolve_manifest_outputs_includes_the_skill(self, skill):
        outputs = manifest.resolve_manifest_outputs({"artifacts": {"skills": [skill]}})
        assert f".claude/skills/{skill}/SKILL.md" in outputs


class TestDemoUiSkillStructure:
    """Content assertions: the tool surface and the demo disciplines."""

    @pytest.fixture()
    def skill_text(self):
        return SKILL_PATH.read_text(encoding="utf-8")

    def test_choreographs_the_panel_tools(self, skill_text):
        """These are the workspace MCP tools the demo drives -- a rename in
        ``workspace/tools/panel_tools.py`` must fail here, not on stage."""
        for tool in (
            "list_panels",
            "open_panel",
            "close_panel",
            "add_panel_to_rail",
            "remove_panel_from_rail",
        ):
            assert tool in skill_text, f"Missing panel tool: {tool}"
        # One close verb: a tile shows one panel, so it closes with it.
        assert set(re.findall(r"close_panel\w*", skill_text)) == {"close_panel"}

    def test_choreographs_the_artifact_tools(self, skill_text):
        for tool in (
            "create_interactive_plot",
            "artifact_register",
            "artifact_focus",
        ):
            assert tool in skill_text, f"Missing artifact tool: {tool}"

    def test_offers_the_workflow_menu(self, skill_text):
        """The skill's whole point is not having to spell out each demo."""
        lowered = skill_text.lower()
        for workflow in ("panel tour", "artifact drop", "layout switch", "grand tour"):
            assert workflow in lowered, f"Missing workflow: {workflow}"

    def test_reads_the_live_panel_inventory(self, skill_text):
        """Panel IDs vary per deployment; a hardcoded tab list breaks the demo
        on any deployment that does not enable that panel."""
        assert "list_panels" in skill_text
        assert "never guess" in skill_text.lower()

    def test_restores_the_starting_layout(self, skill_text):
        """Demos run twice, and often on someone's real working session."""
        lowered = skill_text.lower()
        assert "restore" in lowered
        assert "as you found it" in lowered

    def test_gates_the_write_beat_on_explicit_request(self, skill_text):
        """A live write is a real machine action -- it must never be an
        unprompted beat, and the approval prompt must never be bypassed."""
        lowered = skill_text.lower()
        assert "approval" in lowered
        assert "only when the operator explicitly asks" in lowered
        assert "never pre-approve" in lowered

    def test_defers_wide_artifact_spread_to_demo_gallery(self, skill_text):
        assert "demo-gallery" in skill_text
