"""Nothing is written to or kept in a render's ``.claude/rules/``.

OSPREY's bundled rule texts are instruction pieces composed into ``CLAUDE.md``
and the helpers' prompts; a deployment's rule text lives in the profile's
``agent/rules/``. A render from an earlier release still holds rule files:
the regen removes every one, refuses while one of them is the deployment's
own, and ``osprey init --revalidate`` moves those into ``agent/rules/`` with
``based_on`` so no text a person wrote is lost.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.agent_runner.build_artifacts.catalog import instruction_pieces
from osprey.cli.templates.claude_code import (
    OwnedRuleFileError,
    base_fact,
    bundled_base_fact,
)
from osprey.cli.templates.manager import TemplateManager
from tests._builds import init_project, run_build
from tests.cli._lifecycle_build import rendered_config

#: The facility description template an earlier release seeded into the render.
EARLIER_SEEDED_FACILITY = Path(__file__).parent / "fixtures" / "earlier_seeded_facility.md.j2"

FACILITY_EDIT = "Our ring has twelve sectors, and the operator wrote this line."
SAFETY_EDIT = "Never move the injection kicker without the shift lead, the claimed copy says."
CONTEXT_SEED = "Seeded context for the web terminal user."


def _renders(repo: Path) -> list[Path]:
    renders = rendered_config(repo).get("modules", {}).get("web_terminals", {}).get("renders")
    return [repo / "build", *(repo / spec["project_path"] for spec in (renders or {}).values())]


def _rule_files(render: Path) -> list[Path]:
    rules = render / ".claude" / "rules"
    return sorted(p for p in rules.rglob("*") if p.is_file()) if rules.is_dir() else []


def _frontmatter(text: str) -> tuple[dict, str]:
    assert text.startswith("---\n"), text[:80]
    head, _, body = text[4:].partition("\n---\n")
    return yaml.safe_load(head) or {}, body.lstrip("\n")


def _user_owned(render: Path) -> list[str]:
    config = yaml.safe_load((render / "config.yml").read_text(encoding="utf-8")) or {}
    return list((config.get("scaffold") or {}).get("user_owned") or [])


def _set_user_owned(render: Path, names: list[str]) -> None:
    path = render / "config.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config.setdefault("scaffold", {})["user_owned"] = names
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


@pytest.fixture
def built_repo(tmp_path: Path) -> Path:
    repo = init_project(tmp_path, "demo", "rules-agent")
    built = run_build(repo)
    assert built.exit_code == 0, built.output
    return repo


def _old_layout(repo: Path) -> Path:
    """Give the root render the rule files an earlier release left in it.

    An edited facility description the render registered as its own, a copy
    claimed in place (owned, with the claim's hash in the manifest), and the
    context file seeding wrote for a web-terminal user.
    """
    render = repo / "build"
    rules = render / ".claude" / "rules"
    rules.mkdir(parents=True, exist_ok=True)
    bundled_facility = EARLIER_SEEDED_FACILITY
    (rules / "facility.md").write_text(
        "---\nsummary: The operator's guidance\n---\n\n# Facility Description\n\n"
        f"{FACILITY_EDIT}\n",
        encoding="utf-8",
    )
    assert bundled_facility.is_file()
    (rules / "safety.md").write_text(f"# Safety Rules\n\n{SAFETY_EDIT}\n", encoding="utf-8")
    (rules / "web-terminal-context.md").write_text(f"{CONTEXT_SEED}\n", encoding="utf-8")
    (rules / "workflows.md").write_text("A framework copy nobody owns.\n", encoding="utf-8")
    _set_user_owned(render, ["rules/facility", "rules/safety", "claude-md", "skills/keep-me"])
    manifest_path = render / ".osprey-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["user_owned"] = {
        "rules/safety": {"framework_hash": "sha256:old"},
        "claude-md-logbook": {"framework_hash": "sha256:old"},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # The profile's own copy is the old one the build copied in; the render's
    # edit is newer and is the text the agent read.
    (repo / "agent" / "rules" / "facility.md").unlink()
    return render


# ── A build writes nothing there ────────────────────────────────────────────


def test_a_build_writes_no_rule_file_and_places_the_rule_texts_in_claude_md(
    built_repo: Path,
) -> None:
    for render in _renders(built_repo):
        assert _rule_files(render) == [], render
        assert not any(name.startswith("rules/") for name in _user_owned(render)), render
    claude_md = (built_repo / "build" / "CLAUDE.md").read_text(encoding="utf-8")
    assert "# Safety Rules" in claude_md
    assert "# Facility Description" in claude_md


def test_a_profile_rule_is_not_copied_into_the_render(tmp_path: Path) -> None:
    repo = init_project(tmp_path, "demo", "own-rule-agent")
    (repo / "agent" / "rules" / "beam-ops.md").write_text(
        "Our own beam operations rule.\n", encoding="utf-8"
    )

    built = run_build(repo)

    assert built.exit_code == 0, built.output
    for render in _renders(repo):
        assert _rule_files(render) == [], render
        assert "rules/beam-ops" not in _user_owned(render)
    assert (repo / "agent" / "rules" / "beam-ops.md").is_file()


# ── The regen removes, and refuses while one is the deployment's ───────────


def test_regen_removes_every_rule_file_nobody_owns(built_repo: Path) -> None:
    render = built_repo / "build"
    rules = render / ".claude" / "rules"
    rules.mkdir(parents=True, exist_ok=True)
    (rules / "workflows.md").write_text("stale framework copy\n", encoding="utf-8")
    (rules / "web-terminal-context.md").write_text(f"{CONTEXT_SEED}\n", encoding="utf-8")
    (rules / "nested").mkdir()
    (rules / "nested" / "old.md").write_text("stale\n", encoding="utf-8")

    changed = TemplateManager().regen_if_drift(render)

    assert ".claude/rules/workflows.md" in changed
    assert ".claude/rules/web-terminal-context.md" in changed
    assert not rules.exists()


def test_regen_refuses_while_an_owned_rule_file_remains_naming_the_fix(
    built_repo: Path,
) -> None:
    render = _old_layout(built_repo)
    before = {p.name: p.read_text(encoding="utf-8") for p in _rule_files(render)}

    for dry_run in (True, False):
        with pytest.raises(OwnedRuleFileError) as refused:
            TemplateManager().regenerate_claude_code(render, dry_run=dry_run)
        message = str(refused.value)
        assert ".claude/rules/facility.md" in message
        assert ".claude/rules/safety.md" in message
        assert "osprey init --revalidate" in message
        assert "agent/rules/facility.md" in message
    with pytest.raises(OwnedRuleFileError):
        TemplateManager().regen_if_drift(render)

    assert {p.name: p.read_text(encoding="utf-8") for p in _rule_files(render)} == before


# ── --revalidate moves the deployment's text, then the regen clears ────────


def test_old_layout_revalidates_and_regenerates_with_no_rule_file_and_no_text_lost(
    built_repo: Path,
) -> None:
    from osprey.cli.init_cmd import init

    render = _old_layout(built_repo)

    result = CliRunner().invoke(init, [str(built_repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    pieces = instruction_pieces()
    for name, edit in (("facility", FACILITY_EDIT), ("safety", SAFETY_EDIT)):
        moved = (built_repo / "agent" / "rules" / f"{name}.md").read_text(encoding="utf-8")
        meta, body = _frontmatter(moved)
        assert meta == {"based_on": bundled_base_fact(pieces.get(name))}, name
        assert edit in body, name
        assert "summary:" not in body
    assert "agent/rules/facility.md" in result.output

    assert not [n for n in _user_owned(render) if n.startswith(("rules/", "claude-md"))]
    assert "skills/keep-me" in _user_owned(render)
    manifest = json.loads((render / ".osprey-manifest.json").read_text(encoding="utf-8"))
    assert not manifest.get("user_owned")
    # The seeded context is seeding's, never moved into the profile.
    assert not (built_repo / "agent" / "rules" / "web-terminal-context.md").exists()

    changed = TemplateManager().regen_if_drift(render)
    assert changed
    assert _rule_files(render) == []

    rebuilt = run_build(built_repo)
    assert rebuilt.exit_code == 0, rebuilt.output
    for each in _renders(built_repo):
        assert _rule_files(each) == [], each
    for name, edit in (("facility", FACILITY_EDIT), ("safety", SAFETY_EDIT)):
        assert edit in (built_repo / "agent" / "rules" / f"{name}.md").read_text(encoding="utf-8")


def test_revalidate_keeps_a_differing_profile_copy_and_says_so(built_repo: Path) -> None:
    from osprey.cli.init_cmd import init

    render = _old_layout(built_repo)
    profile_copy = built_repo / "agent" / "rules" / "safety.md"
    profile_copy.write_text("The profile's own, different safety text.\n", encoding="utf-8")

    result = CliRunner().invoke(init, [str(built_repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    assert profile_copy.read_text(encoding="utf-8").endswith(
        "The profile's own, different safety text.\n"
    )
    assert SAFETY_EDIT in (render / ".claude" / "rules" / "safety.md").read_text(encoding="utf-8")
    assert "rules/safety" in _user_owned(render)
    assert ".claude/rules/safety.md" in result.output
    with pytest.raises(OwnedRuleFileError):
        TemplateManager().regenerate_claude_code(render, dry_run=True)


def _unclaimed_facility_edit(repo: Path) -> Path:
    """An edited facility description no ownership entry names, and no profile copy.

    The shape the deployment repos of an earlier release have: the render
    created the file once and never overwrote it, so the operator edited it in
    place without claiming it.
    """
    render = repo / "build"
    rules = render / ".claude" / "rules"
    rules.mkdir(parents=True, exist_ok=True)
    (rules / "facility.md").write_text(
        f"---\nsummary: The operator's guidance\n---\n\n# Facility Description\n\n{FACILITY_EDIT}\n",
        encoding="utf-8",
    )
    (repo / "agent" / "rules" / "facility.md").unlink()
    assert not [n for n in _user_owned(render) if n.startswith("rules/")]
    return render


def test_regen_refuses_an_edited_facility_description_nobody_claimed(built_repo: Path) -> None:
    render = _unclaimed_facility_edit(built_repo)

    with pytest.raises(OwnedRuleFileError) as refused:
        TemplateManager().regen_if_drift(render)

    assert ".claude/rules/facility.md" in str(refused.value)
    assert FACILITY_EDIT in (render / ".claude" / "rules" / "facility.md").read_text(
        encoding="utf-8"
    )


def test_revalidate_moves_an_unclaimed_edited_facility_description(built_repo: Path) -> None:
    from osprey.cli.init_cmd import init

    render = _unclaimed_facility_edit(built_repo)

    result = CliRunner().invoke(init, [str(built_repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    meta, body = _frontmatter(
        (built_repo / "agent" / "rules" / "facility.md").read_text(encoding="utf-8")
    )
    assert meta == {"based_on": bundled_base_fact(instruction_pieces().get("facility"))}
    assert FACILITY_EDIT in body
    TemplateManager().regen_if_drift(render)
    assert _rule_files(render) == []


def test_regen_removes_a_facility_description_holding_only_the_seeded_text(
    built_repo: Path,
) -> None:
    import jinja2

    render = built_repo / "build"
    rules = render / ".claude" / "rules"
    rules.mkdir(parents=True, exist_ok=True)
    source = EARLIER_SEEDED_FACILITY.read_text(encoding="utf-8")
    seeded = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(source)
    (rules / "facility.md").write_text(
        seeded.render(enabled_agents=["facility-knowledge-graph"]), encoding="utf-8"
    )

    TemplateManager().regen_if_drift(render)

    assert _rule_files(render) == []


def test_revalidate_keeps_the_text_of_a_claude_md_only_the_manifest_claims(
    built_repo: Path,
) -> None:
    from osprey.cli.init_cmd import init

    render = built_repo / "build"
    own = "# Our own CLAUDE.md\n\nA line the operator wrote.\n"
    (render / "CLAUDE.md").write_text(own, encoding="utf-8")
    manifest_path = render / ".osprey-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["user_owned"] = {"claude-md": {"framework_hash": "sha256:old"}}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    result = CliRunner().invoke(init, [str(built_repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    kept = built_repo / "var" / "agent_data" / "claude-md" / "build" / "CLAUDE.md"
    assert kept.read_text(encoding="utf-8") == own
    assert "var/agent_data/claude-md/build/CLAUDE.md" in result.output
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert not manifest.get("user_owned")


def test_revalidate_keeps_a_deployment_rule_whose_frontmatter_differs(built_repo: Path) -> None:
    from osprey.cli.init_cmd import init

    render = built_repo / "build"
    rules = render / ".claude" / "rules"
    rules.mkdir(parents=True, exist_ok=True)
    body = "# Beam ops\n\nOur own rule.\n"
    (rules / "beam-ops.md").write_text(f"---\npaths: ['ops/**']\n---\n\n{body}", encoding="utf-8")
    profile_copy = built_repo / "agent" / "rules" / "beam-ops.md"
    profile_copy.write_text(f"---\npaths: ['other/**']\n---\n\n{body}", encoding="utf-8")
    _set_user_owned(render, ["rules/beam-ops"])

    result = CliRunner().invoke(init, [str(built_repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    assert "ops/**" in (rules / "beam-ops.md").read_text(encoding="utf-8")
    assert "rules/beam-ops" in _user_owned(render)
    assert ".claude/rules/beam-ops.md" in result.output


# ── The piece form ──────────────────────────────────────────────────────────


def test_base_fact_is_the_sha256_of_the_body_without_frontmatter() -> None:
    import hashlib

    body = "# Title\n\nText.\n"
    assert base_fact(f"---\nsummary: s\n---\n\n{body}") == base_fact(body)
    assert base_fact(body) == hashlib.sha256(body.encode("utf-8")).hexdigest()


def test_claim_of_a_rule_writes_the_piece_form(built_repo: Path) -> None:
    from osprey.cli.scaffold_cmd import claim_into_profile

    outcome = claim_into_profile(built_repo / "build", "rules/safety")

    written = built_repo / "agent" / "rules" / "safety.md"
    assert outcome.profile_path == written
    meta, body = _frontmatter(written.read_text(encoding="utf-8"))
    assert meta == {"based_on": bundled_base_fact(instruction_pieces().get("safety"))}
    assert "# Safety Rules" in body
    assert "{%" not in body and "{#" not in body
    assert _rule_files(built_repo / "build") == []


def test_init_writes_the_facility_description_in_piece_form(built_repo: Path) -> None:
    meta, body = _frontmatter(
        (built_repo / "agent" / "rules" / "facility.md").read_text(encoding="utf-8")
    )
    assert meta == {"based_on": bundled_base_fact(instruction_pieces().get("facility"))}
    assert "# Facility Description" in body
