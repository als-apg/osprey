"""Tests for the session-report skill."""

from pathlib import Path

import pytest

from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog

TEMPLATE_ROOT = Path(__file__).parent.parent.parent / "src" / "osprey" / "templates" / "claude_code"


class TestSessionReportRegistry:
    """Verify both session-report artifacts are registered."""

    @pytest.fixture()
    def registry(self):
        return BuildArtifactCatalog.default()

    @pytest.mark.parametrize(
        ("name", "output_path", "template_path"),
        [
            (
                "skills/session-report",
                ".claude/skills/session-report/SKILL.md",
                "claude/skills/session-report/SKILL.md",
            ),
            (
                "skills/session-report/reference",
                ".claude/skills/session-report/reference.md",
                "claude/skills/session-report/reference.md",
            ),
        ],
        ids=["skill", "reference"],
    )
    def test_session_report_artifact_registered(self, registry, name, output_path, template_path):
        art = registry.get(name)
        assert art is not None
        assert art.output_path == output_path
        assert art.template_path == template_path


class TestSessionReportSkillStructure:
    """Verify the skill file contains required structural elements."""

    @pytest.fixture()
    def skill_text(self):
        path = TEMPLATE_ROOT / "claude" / "skills" / "session-report" / "SKILL.md"
        return path.read_text()

    # --- Safety rules ---

    def test_has_observation_only_rule(self, skill_text):
        """Must contain the safety rule about observation-only reporting."""
        assert "**CRITICAL — Observation-only reporting**" in skill_text
        assert "must NEVER generate recommendations" in skill_text

    @pytest.mark.parametrize(
        "marker",
        [
            # Examples of forbidden recommendation language.
            pytest.param("- FORBIDDEN:", id="forbidden"),
            # Examples of allowed observation language.
            pytest.param("- ALLOWED:", id="allowed"),
        ],
    )
    def test_has_examples(self, skill_text, marker):
        """Must give an example line of each kind under the observation-only rule."""
        assert marker in skill_text

    def test_has_attributed_quote_exception(self, skill_text):
        """Exception for operator-stated action items as attributed quotes."""
        assert "attributed quote" in skill_text.lower()

    # --- Anti-patterns ---

    def test_anti_pattern_no_recommendations(self, skill_text):
        """Anti-patterns section must mention not generating recommendations."""
        _, heading, section = skill_text.partition("## Anti-Patterns")
        assert heading
        assert "Generate recommendations" in section

    # --- Skill frontmatter ---

    def test_has_frontmatter(self, skill_text):
        """Skill must have YAML frontmatter with required fields."""
        assert skill_text.startswith("---")
        assert "name: session-report" in skill_text
        assert "disable-model-invocation: true" in skill_text
