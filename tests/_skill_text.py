"""A bundled skill as tests read it: its sources, or its render.

A templated skill's row writes only the skill file's frontmatter and gate; the
text is the skill's pieces. Tests that read or render a skill's template go
through :func:`skill_template`, which stands in for both the template and its
file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from osprey.agent_runner.build_artifacts.catalog import instruction_pieces
from osprey.cli.templates.claude_code import bundled_skill_text, skill_sources

TEMPLATES = Path(__file__).resolve().parents[1] / "src" / "osprey" / "templates"


def skill_source_text(name: str) -> str:
    """Skill *name*'s row followed by the sources of all its pieces, in order."""
    row = skill_sources()[name]
    parts = [(TEMPLATES / "claude_code" / row).read_text(encoding="utf-8")]
    for piece in instruction_pieces().all():
        if f"skill:{name}" in piece.homes and piece.source != row:
            parts.append((TEMPLATES / "claude_code" / piece.source).read_text(encoding="utf-8"))
    return "\n".join(parts)


class SkillTemplate:
    """A bundled skill standing in for its row template and its row file."""

    def __init__(self, env: Any, name: str) -> None:
        self.env = env
        self.skill = name
        self.name = Path(skill_sources()[name]).name

    def render(self, **ctx: Any) -> str:
        from osprey.cli.templates.manager import TemplateManager

        return bundled_skill_text(self.env or TemplateManager().jinja_env, self.skill, ctx)

    def read_text(self, encoding: str | None = None) -> str:
        del encoding
        return skill_source_text(self.skill)


def skill_template(env: Any, path: str | Path) -> Any:
    """The skill at template path *path* (``claude_code/claude/skills/<name>/SKILL.md[.j2]``)
    as a :class:`SkillTemplate`; any other path as *env*'s template."""
    parts = Path(path).parts
    if "skills" in parts and parts[-1].startswith("SKILL.md"):
        name = parts[parts.index("skills") + 1]
        if name in skill_sources():
            return SkillTemplate(env, name)
    return env.get_template(str(path))
