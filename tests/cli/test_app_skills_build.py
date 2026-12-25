"""``osprey build`` copies an application's declared skills into each render that shows it."""

from __future__ import annotations

from pathlib import Path

from osprey.deployment.web_terminals.render_naming import render_project
from tests.cli.test_app_agents_build import SKILL_MD
from tests.fixtures.lifecycle_repo import EXEMPLAR_DIRNAME


def _rendered_skills(repo: Path, login: str) -> Path:
    project, _ = render_project(EXEMPLAR_DIRNAME, login)
    return repo / "build" / project / ".claude" / "skills"


def test_a_showing_login_carries_the_declared_skill_tree(built_knob_exemplar: Path) -> None:
    skills = _rendered_skills(built_knob_exemplar, "asker")
    tree = skills / "knob-tune"
    copied = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*"))

    assert copied == ["SKILL.md", "references", "references/gain.md"]
    assert (skills / "knob-tune" / "SKILL.md").read_text(encoding="utf-8") == SKILL_MD
    assert (skills / "knob-tune" / "references" / "gain.md").read_text() == "gain table\n"


def test_an_undeclared_skill_directory_is_not_copied(built_knob_exemplar: Path) -> None:
    assert not (_rendered_skills(built_knob_exemplar, "asker") / "knob-stray").exists()


def test_a_login_that_hides_the_application_carries_none_of_its_skills(
    built_knob_exemplar: Path,
) -> None:
    skills = _rendered_skills(built_knob_exemplar, "quiet")
    assert not (skills / "knob-tune").exists()
    assert not (skills / "knob-stray").exists()
