"""A deployment's ``agent/rules/`` pieces through a real ``osprey build``.

The build loads the pieces once per render, places a replaced body where the
bundled piece sat and a new piece where its frontmatter puts it, writes the
pieces record, and reports a stale copy in its output.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.agent_runner.build_artifacts.catalog import instruction_pieces
from osprey.cli.build_persistence import PIECES_RECORD_FILENAME
from osprey.cli.init_cmd import init
from osprey.cli.templates.claude_code import base_fact, bundled_base_fact, piece_form
from osprey.cli.templates.manager import TemplateManager
from tests.cli._lifecycle_build import invoke_build

STALE = base_fact("An older OSPREY safety text.\n")
SAFETY_WORDS = "Our own safety words: ask the shift lead before any write.\n"


@pytest.fixture()
def repo(tmp_path) -> Path:
    """A hello-world deployment repo, initialised and not yet built."""
    repo = tmp_path / "demo-repo"
    result = CliRunner().invoke(init, [str(repo), "--preset", "hello-world", "--no-git"])
    assert result.exit_code == 0, result.output
    return repo


def _rules(repo: Path) -> Path:
    return repo / "agent" / "rules"


def test_a_fresh_deployment_builds_with_no_drift_line(repo):
    """The facility copy ``osprey init`` seeds is current: nothing to report."""
    result = invoke_build(repo)

    assert result.exit_code == 0, result.output
    assert "older OSPREY text" not in result.output
    record = json.loads((repo / "build" / PIECES_RECORD_FILENAME).read_text(encoding="utf-8"))
    assert not [row for row in record["pieces"] if row["drifted"]]


def test_a_stale_copy_is_reported_and_its_text_reaches_claude_md(repo):
    safety = instruction_pieces().get("safety")
    assert "claude-md" in safety.homes
    _rules(repo).joinpath("safety.md").write_text(piece_form(SAFETY_WORDS, STALE), encoding="utf-8")

    result = invoke_build(repo)

    assert result.exit_code == 0, result.output
    assert "1 instruction piece copy is based on an older OSPREY text" in result.output
    assert "agent/rules/safety.md" in result.output
    claude_md = (repo / "build" / "CLAUDE.md").read_text(encoding="utf-8")
    assert SAFETY_WORDS in claude_md
    assert "based_on" not in claude_md

    record = json.loads((repo / "build" / PIECES_RECORD_FILENAME).read_text(encoding="utf-8"))
    rows = {row["name"]: row for row in record["pieces"]}
    assert rows["safety"]["drifted"] is True
    assert rows["safety"]["body"] == SAFETY_WORDS
    assert [r["home"] for r in rows["safety"]["readers"]] == list(safety.homes)
    assert rows["facility"]["drifted"] is False


def test_a_current_copy_replaces_the_bundled_text_without_a_drift_line(repo):
    safety = instruction_pieces().get("safety")
    _rules(repo).joinpath("safety.md").write_text(
        piece_form(SAFETY_WORDS, bundled_base_fact(safety)), encoding="utf-8"
    )

    result = invoke_build(repo)

    assert result.exit_code == 0, result.output
    assert "older OSPREY text" not in result.output
    claude_md = (repo / "build" / "CLAUDE.md").read_text(encoding="utf-8")
    assert SAFETY_WORDS in claude_md


def test_the_seeded_facility_copy_reaches_claude_md(repo):
    """``agent/rules/facility.md`` is the facility description the render places."""
    facility = _rules(repo) / "facility.md"
    text = facility.read_text(encoding="utf-8")
    facility.write_text(text + "\nThe storage ring runs at 1.9 GeV.\n", encoding="utf-8")

    result = invoke_build(repo)

    assert result.exit_code == 0, result.output
    claude_md = (repo / "build" / "CLAUDE.md").read_text(encoding="utf-8")
    assert "The storage ring runs at 1.9 GeV." in claude_md


def test_new_pieces_reach_claude_md_and_their_own_skill(repo):
    _rules(repo).joinpath("beam-notes.md").write_text(
        "# Beam notes\n\nTop-up runs every 30 seconds.\n", encoding="utf-8"
    )
    _rules(repo).joinpath("orbit-howto.md").write_text(
        "---\naudience: main\nread: on-demand\ndescription: How we correct the orbit.\n---\n\n"
        "Correct the orbit with the slow feedback first.\n",
        encoding="utf-8",
    )
    _rules(repo).joinpath("other-login-only.md").write_text(
        "---\nlogins: [operator]\n---\n\nOnly for the operator login.\n", encoding="utf-8"
    )

    result = invoke_build(repo)

    assert result.exit_code == 0, result.output
    build = repo / "build"
    claude_md = (build / "CLAUDE.md").read_text(encoding="utf-8")
    assert "Top-up runs every 30 seconds." in claude_md
    assert "Correct the orbit" not in claude_md
    assert "Only for the operator login." not in claude_md
    skill = (build / ".claude" / "skills" / "orbit-howto" / "SKILL.md").read_text(encoding="utf-8")
    assert skill.startswith("---\nname: orbit-howto\ndescription: How we correct the orbit.\n---\n")
    assert "Correct the orbit with the slow feedback first." in skill

    record = json.loads((build / PIECES_RECORD_FILENAME).read_text(encoding="utf-8"))
    names = [row["name"] for row in record["pieces"]]
    assert "beam-notes" in names and "orbit-howto" in names
    assert "other-login-only" not in names

    # A profile rule is composed, never copied into the render's rules directory.
    assert not (build / ".claude" / "rules").exists()
    config = yaml.safe_load((build / "config.yml").read_text(encoding="utf-8")) or {}
    user_owned = (config.get("scaffold") or {}).get("user_owned") or []
    assert not [name for name in user_owned if name.startswith("rules/")], user_owned


def test_a_regen_outside_the_build_keeps_the_deployment_text(repo):
    """The launch-time regen reads the same pieces: it never reverts to OSPREY's text."""
    _rules(repo).joinpath("safety.md").write_text(piece_form(SAFETY_WORDS, STALE), encoding="utf-8")
    _rules(repo).joinpath("beam-notes.md").write_text(
        "Top-up runs every 30 seconds.\n", encoding="utf-8"
    )
    result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    build = repo / "build"

    preview = TemplateManager().regenerate_claude_code(build, dry_run=True)
    assert "CLAUDE.md" not in preview["changed"]

    TemplateManager().regenerate_claude_code(build)
    claude_md = (build / "CLAUDE.md").read_text(encoding="utf-8")
    assert SAFETY_WORDS in claude_md
    assert "Top-up runs every 30 seconds." in claude_md


def test_an_invalid_piece_refuses_the_build(repo, caplog):
    _rules(repo).joinpath("notes.md").write_text("---\nbased_on: abc\n---\n\nOurs.\n")

    result = invoke_build(repo)

    assert result.exit_code != 0
    assert "agent/rules/notes.md adds the piece 'notes'" in caplog.text
    assert not (repo / "build" / PIECES_RECORD_FILENAME).exists()
