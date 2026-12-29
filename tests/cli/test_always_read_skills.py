"""A safety text the agent always reads never names a skill the render did not install.

An always-read safety rule that sends the agent to a bundled skill requires that
skill in its catalog row, so every render that carries the rule carries the
skill, whatever the login's own ``skills:`` list says.
"""

from __future__ import annotations

import re
from pathlib import Path

from click.testing import CliRunner

from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog, instruction_pieces
from osprey.cli.init_cmd import init
from tests.cli._lifecycle_build import invoke_build

TEMPLATES = Path(__file__).parents[2] / "src" / "osprey" / "templates" / "claude_code"


def _bundled_skills(catalog: BuildArtifactCatalog) -> list[str]:
    return sorted(
        a.canonical_name.removeprefix("skills/")
        for a in catalog.all_artifacts()
        if a.canonical_name.startswith("skills/") and a.canonical_name.count("/") == 1
    )


def _skills_named(text: str, skills: list[str]) -> set[str]:
    """The skills *text* sends the reader to: "the `x` skill", "**x** skill", "skill `x`"."""
    named = set()
    for skill in skills:
        word = rf"[`*]*{re.escape(skill)}(?![\w-])[`*]*"
        if re.search(rf"(?<![\w-]){word}\s+skills?\b|\bskills?\s+{word}", text):
            named.add(skill)
    return named


def _rule_row(source: str, catalog: BuildArtifactCatalog) -> str:
    """The catalog row an always-read rule piece belongs to; a rule part belongs to its rule."""
    stem = Path(source).name.split(".")[0]
    rows = [
        a.canonical_name
        for a in catalog.all_artifacts()
        if a.canonical_name.startswith("rules/")
        and (
            stem == a.canonical_name.removeprefix("rules/")
            or stem.startswith(a.canonical_name.removeprefix("rules/") + "-")
        )
    ]
    assert rows, f"{source}: no rules/ row owns it"
    return max(rows, key=len)


def test_every_always_read_safety_rule_requires_the_skills_it_names() -> None:
    catalog = BuildArtifactCatalog.default()
    skills = _bundled_skills(catalog)
    missing = []
    checked = 0
    for piece in instruction_pieces().all():
        if not piece.safety or not piece.source.startswith("claude/rules/"):
            continue
        if not any(r.read == "always" for r in piece.readers):
            continue
        row = _rule_row(piece.source, catalog)
        requires = catalog.closure([row])
        text = (TEMPLATES / piece.source).read_text(encoding="utf-8")
        for skill in sorted(_skills_named(text, skills)):
            checked += 1
            if f"skills/{skill}" in requires:
                continue
            missing.append(f"{piece.source} names the `{skill}` skill; {row} does not require it")
    assert checked >= 1, "the scan found no skill name: it is not reading the safety rules"
    assert missing == []


def test_the_scan_reads_each_spelling_of_a_skill_name() -> None:
    skills = ["diagnose", "control-system-connections"]
    assert _skills_named("is in the `control-system-connections` skill;", skills) == {
        "control-system-connections"
    }
    assert _skills_named("invoke the **diagnose** skill", skills) == {"diagnose"}
    assert _skills_named("open skill `diagnose` first", skills) == {"diagnose"}
    assert _skills_named("diagnose the fault; control-system-connections-x skill", skills) == set()


def test_a_login_with_its_own_skills_list_still_gets_the_connections_skill(
    tmp_path: Path,
) -> None:
    """The safety rule names the skill, so a narrow skills list cannot drop it."""
    repo = tmp_path / "hw"
    made = CliRunner().invoke(init, [str(repo), "--preset", "hello-world", "--no-git"])
    assert made.exit_code == 0, made.output
    (repo / "tiers").mkdir()
    (repo / "tiers" / "narrow.yml").write_text(
        "name: Narrow\nlists: own\nskills: [diagnose]\n", encoding="utf-8"
    )

    built = invoke_build(repo)

    assert built.exit_code == 0, built.output
    render = repo / "build" / "hw-narrow"
    assert "`control-system-connections` skill" in (render / "CLAUDE.md").read_text("utf-8")
    assert (render / ".claude" / "skills" / "control-system-connections" / "SKILL.md").is_file()
