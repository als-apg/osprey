"""OSPREY writes nothing to a render's ``.claude/rules/`` and keeps none of its own there.

OSPREY's bundled rule texts are instruction pieces composed into ``CLAUDE.md``
and the helpers' prompts; a deployment's rule text lives in the profile's
``agent/rules/``. A render on disk may hold rule files all the same: the regen
removes every one but the deployment's own, and leaves a claimed ``CLAUDE.md``
as it stands, so no text a person wrote is lost before ``osprey upgrade`` has
moved it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from osprey.agent_runner.build_artifacts.catalog import instruction_pieces
from osprey.cli.templates.claude_code import (
    base_fact,
    bundled_base_fact,
)
from osprey.cli.templates.manager import TemplateManager
from tests._builds import Restorable, init_machineless, run_build

#: The facility description template an earlier release seeded into the render.
EARLIER_SEEDED_FACILITY = Path(__file__).parent / "fixtures" / "earlier_seeded_facility.md.j2"

FACILITY_EDIT = "Our ring has twelve sectors, and the operator wrote this line."
SAFETY_EDIT = "Never move the injection kicker without the shift lead, the claimed copy says."
CLAIMED_CLAUDE_MD = "# Our assistant\n\nThe operator rewrote this file and claimed it.\n"
CONTEXT_SEED = "Seeded context for the web terminal user."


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


@pytest.fixture(scope="module")
def _built_rules_agent(tmp_path_factory: pytest.TempPathFactory) -> Restorable:
    """One demo build for the module, put back pristine for each test.

    It holds no machine: no rule text here comes from one.
    """

    def make(parent: Path) -> tuple[Path, object]:
        repo = init_machineless(parent, "rules-agent")
        built = run_build(repo)
        assert built.exit_code == 0, built.output
        return repo, built

    return Restorable(tmp_path_factory.mktemp("rules-agent"), make)


@pytest.fixture
def built_repo(_built_rules_agent: Restorable) -> Path:
    return _built_rules_agent.restore()


def _old_layout(repo: Path) -> Path:
    """Give the root render rule files of the deployment's own, and OSPREY's.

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


# ── The regen removes every rule file but the deployment's own ─────────────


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


def test_regen_keeps_the_deployments_own_rule_files_and_removes_the_rest(
    built_repo: Path,
) -> None:
    render = _old_layout(built_repo)
    rules = render / ".claude" / "rules"
    (rules / "nested").mkdir()
    (rules / "nested" / "old.md").write_text("stale\n", encoding="utf-8")
    (render / "CLAUDE.md").write_text(CLAIMED_CLAUDE_MD, encoding="utf-8")
    own = {
        name: (rules / name).read_text(encoding="utf-8") for name in ("facility.md", "safety.md")
    }

    preview = TemplateManager().regenerate_claude_code(render, dry_run=True)["changed"]
    changed = TemplateManager().regen_if_drift(render)

    for listed in (preview, changed):
        assert sorted(rel for rel in listed if rel.startswith(".claude/rules/")) == [
            ".claude/rules/nested/old.md",
            ".claude/rules/web-terminal-context.md",
            ".claude/rules/workflows.md",
        ]
    assert {p.name: p.read_text(encoding="utf-8") for p in rules.rglob("*")} == own
    assert "CLAUDE.md" not in (*preview, *changed)
    assert (render / "CLAUDE.md").read_text(encoding="utf-8") == CLAIMED_CLAUDE_MD
    # What is kept is no drift: the next launch has nothing to do.
    assert TemplateManager().regen_if_drift(render) == []


# ── A claimed CLAUDE.md ─────────────────────────────────────────────────────


@pytest.mark.parametrize("claim", ["claude-md", "claude-md-logbook"])
@pytest.mark.parametrize("recorded_in", ["config", "manifest"])
def test_regen_keeps_a_claimed_claude_md(built_repo: Path, claim: str, recorded_in: str) -> None:
    """The claim holds wherever it is recorded, with no rule file beside it."""
    render = built_repo / "build"
    if recorded_in == "config":
        _set_user_owned(render, [*_user_owned(render), claim])
    else:
        manifest_path = render / ".osprey-manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["user_owned"] = {claim: {"framework_hash": "sha256:old"}}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    TemplateManager().regen_if_drift(render)
    (render / "CLAUDE.md").write_text(CLAIMED_CLAUDE_MD, encoding="utf-8")

    # A claimed file is no drift, and a regen for another reason leaves it.
    assert TemplateManager().regen_if_drift(render) == []
    (render / ".mcp.json").unlink()
    assert TemplateManager().regen_if_drift(render) == [".mcp.json"]
    assert (render / "CLAUDE.md").read_text(encoding="utf-8") == CLAIMED_CLAUDE_MD


def test_regen_composes_a_claude_md_nobody_claimed_or_that_is_missing(built_repo: Path) -> None:
    render = built_repo / "build"
    composed = (render / "CLAUDE.md").read_text(encoding="utf-8")
    (render / "CLAUDE.md").write_text(CLAIMED_CLAUDE_MD, encoding="utf-8")

    assert TemplateManager().regen_if_drift(render) == ["CLAUDE.md"]
    assert (render / "CLAUDE.md").read_text(encoding="utf-8") == composed

    _set_user_owned(render, [*_user_owned(render), "claude-md"])
    (render / "CLAUDE.md").unlink()
    assert "CLAUDE.md" in TemplateManager().regen_if_drift(render)
    assert (render / "CLAUDE.md").read_text(encoding="utf-8") == composed


# ── An edited facility description nobody claimed ──────────────────────────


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


def test_regen_keeps_an_edited_facility_description_nobody_claimed(built_repo: Path) -> None:
    render = _unclaimed_facility_edit(built_repo)

    TemplateManager().regenerate_claude_code(render)

    assert FACILITY_EDIT in (render / ".claude" / "rules" / "facility.md").read_text(
        encoding="utf-8"
    )
    assert TemplateManager().regen_if_drift(render) == []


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
