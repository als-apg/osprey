"""Every helper OSPREY emits reads its own prompt, and that prompt carries no main-session text.

A helper file carries ``omitClaudeMd: true``, so Claude Code gives it neither
``CLAUDE.md`` nor the rule files; its prompt is its own body followed by every
``always`` piece whose audience is everyone. The built-in ``general-purpose``
helper is the one declared exception: it is no file OSPREY writes, cannot take
the key, and keeps reading ``CLAUDE.md`` in an interactive session.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from jinja2 import DictLoader, Environment

from osprey.agent_runner.build_artifacts.catalog import (
    InstructionPiece,
    InstructionPieceCatalog,
    instruction_pieces,
    piece_readers,
)
from osprey.apps.agents import parse_agent
from osprey.apps.errors import AppManifestError
from osprey.cli.profile_conventions import load_deployment_pieces
from osprey.cli.templates.claude_code import (
    _FRONTMATTER,
    EVERYONE_MARKER,
    assemble_helper_prompts,
    helper_body_text,
    helper_everyone_pieces,
    render_piece,
    standing_deployment_pieces,
)
from osprey.cli.validate_claude_artifacts import _parse_frontmatter

#: The helper Claude Code ships built in: no OSPREY file, so no OSPREY prompt.
DECLARED_EXCEPTION = "general-purpose"

HELPER_TEMPLATE = (
    '{%- if "channel-finder" in enabled_agents -%}\n'
    "---\n"
    "name: channel-finder\n"
    "description: Finds channels.\n"
    "---\n"
    "\n"
    "You find channels at {{ facility }}.\n"
    "{%- endif %}\n"
)
APP_HELPER = "---\nname: knob-helper\ndescription: Reads the knob.\n---\n\nYou read the knob.\n"
PROFILE_HELPER = "---\nname: ops-helper\ndescription: The deployment's own.\n---\n\nYou help ops.\n"

TEMPLATES = {
    "claude_code/CLAUDE.md.j2": "Identity: you work at {{ facility }}.\n",
    "claude_code/claude/rules/safety.md.j2": "---\nsummary: s\n---\n\nNever guess.\n",
    "claude_code/claude/rules/gated.md": "Gated text.\n",
    "claude_code/claude/agents/channel-finder.md.j2": HELPER_TEMPLATE,
    "claude_code/claude/skills/diagnose/SKILL.md": "Main-only diagnosis steps.\n",
    "claude_code/claude/output-styles/terse.md": "Main-only terse style.\n",
}

CTX = {
    "facility": "ERF",
    "enabled_agents": {"channel-finder"},
    "agents": [
        {"name": "channel-finder"},
        {"name": "knob-helper", "app": "knob"},
        {"name": "ops-helper", "is_custom": True},
    ],
    "user_owned": [],
}


def _piece(name: str, source: str, **overrides) -> InstructionPiece:
    row = {
        "name": name,
        "audience": "everyone",
        "read": "always",
        "kind": "generated",
        "condition": None,
        "homes": ("claude-md",),
        "source": source,
        "description": f"The {name} piece.",
    }
    row.update(overrides)
    row["readers"] = piece_readers(row.pop("audience"), row.pop("read"), row.pop("homes"))
    return InstructionPiece(**row)


CATALOG = InstructionPieceCatalog(
    [
        _piece("identity", "CLAUDE.md.j2"),
        _piece("safety", "claude/rules/safety.md.j2"),
        _piece("gated", "claude/rules/gated.md", condition="python-server"),
        _piece(
            "helper-channel-finder",
            "claude/agents/channel-finder.md.j2",
            audience="helper:channel-finder",
            homes=("helper:channel-finder",),
        ),
        _piece(
            "skill-diagnose",
            "claude/skills/diagnose/SKILL.md",
            audience="main",
            read="on-demand",
            homes=("skill:diagnose",),
        ),
        _piece(
            "output-style-terse",
            "claude/output-styles/terse.md",
            audience="main",
            homes=("output-style",),
        ),
    ],
    helpers={"channel-finder"},
    skills={"diagnose"},
)

ENV = Environment(loader=DictLoader(TEMPLATES), keep_trailing_newline=True)


def _render(tmp_path: Path) -> Path:
    """A render as the claude/ pass leaves it, before the helpers are assembled."""
    agents = tmp_path / ".claude" / "agents"
    agents.mkdir(parents=True)
    (agents / "channel-finder.md").write_text(
        ENV.get_template("claude_code/claude/agents/channel-finder.md.j2").render(**CTX),
        encoding="utf-8",
    )
    (agents / "knob-helper.md").write_text(APP_HELPER, encoding="utf-8")
    (agents / "ops-helper.md").write_text(PROFILE_HELPER, encoding="utf-8")
    return tmp_path


def _deployment(tmp_path: Path, **files: str):
    """The pieces a deployment's ``agent/rules/<name>.md`` files contribute, over :data:`CATALOG`.

    Every deployment carries a new everyone piece, an on-demand piece (no one
    reads it always) and a main-session piece (no helper reads it).
    """
    rules = tmp_path / "profile" / "agent" / "rules"
    rules.mkdir(parents=True)
    (rules / "ops.md").write_text("The deployment's rule.\n", encoding="utf-8")
    (rules / "on-request.md").write_text(
        "---\naudience: main\nread: on-demand\ndescription: Read on request.\n---\n\nOnly when asked.\n",
        encoding="utf-8",
    )
    (rules / "main-only.md").write_text(
        "---\naudience: main\n---\n\nOnly the main session.\n", encoding="utf-8"
    )
    for name, text in files.items():
        (rules / f"{name}.md").write_text(text, encoding="utf-8")
    return load_deployment_pieces(tmp_path / "profile", catalog=CATALOG)


def _split(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    meta = _parse_frontmatter(text)
    assert meta is not None, text
    return meta, text.split("\n---\n", 1)[1]


HELPERS = ["channel-finder", "knob-helper", "ops-helper"]


# ── The key and the prompt ──────────────────────────────────────────────


@pytest.mark.parametrize("name", HELPERS)
def test_every_helper_carries_omit_claude_md_after_its_name(tmp_path: Path, name: str) -> None:
    render = _render(tmp_path)

    assemble_helper_prompts(render, ENV, CTX, CATALOG)

    text = (render / ".claude" / "agents" / f"{name}.md").read_text(encoding="utf-8")
    assert text.startswith(f"---\nname: {name}\nomitClaudeMd: true\n")
    assert _split(render / ".claude" / "agents" / f"{name}.md")[0]["omitClaudeMd"] is True


@pytest.mark.parametrize("name", HELPERS)
def test_every_helper_prompt_carries_every_everyone_piece_and_no_main_piece(
    tmp_path: Path, name: str
) -> None:
    render = _render(tmp_path)
    deployment = _deployment(tmp_path)
    catalog, texts = deployment.render_catalog, deployment.texts

    assemble_helper_prompts(render, ENV, CTX, catalog, texts)

    _, prompt = _split(render / ".claude" / "agents" / f"{name}.md")
    for piece in helper_everyone_pieces(CTX, catalog):
        assert render_piece(ENV, piece, CTX, texts).strip() in prompt, piece.name
    for piece in catalog.all():
        if all(r.reader == "main" for r in piece.readers):
            assert render_piece(ENV, piece, CTX, texts).strip() not in prompt, piece.name
    # A piece the deployment wrote is read by everyone; an on-demand one by no one always.
    assert "The deployment's rule." in prompt
    assert "Only when asked." not in prompt
    assert "Only the main session." not in prompt
    # An everyone piece whose condition fails is carried by no one.
    assert "Gated text." not in prompt


def test_the_everyone_pieces_are_the_always_everyone_pieces_whose_condition_holds() -> None:
    assert [p.name for p in helper_everyone_pieces(CTX, CATALOG)] == ["identity", "safety"]
    held = {**CTX, "enabled_servers": {"python"}}
    assert [p.name for p in helper_everyone_pieces(held, CATALOG)] == [
        "identity",
        "safety",
        "gated",
    ]


def test_a_bundled_helper_body_is_its_own_pieces_followed_by_the_everyone_text(
    tmp_path: Path,
) -> None:
    render = _render(tmp_path)

    assemble_helper_prompts(render, ENV, CTX, CATALOG)

    _, prompt = _split(render / ".claude" / "agents" / "channel-finder.md")
    own, everyone = prompt.split(EVERYONE_MARKER)
    assert own.strip() == "You find channels at ERF."
    assert everyone.index("Identity: you work at ERF.") < everyone.index("Never guess.")
    assert "summary:" not in everyone


@pytest.mark.parametrize(
    ("name", "body"), [("knob-helper", "You read the knob."), ("ops-helper", "You help ops.")]
)
def test_an_application_or_deployment_helper_keeps_its_body_as_written(
    tmp_path: Path, name: str, body: str
) -> None:
    render = _render(tmp_path)

    assemble_helper_prompts(render, ENV, CTX, CATALOG)

    _, prompt = _split(render / ".claude" / "agents" / f"{name}.md")
    assert prompt.split(EVERYONE_MARKER)[0].strip() == body


def test_a_rule_piece_the_deployment_replaced_is_what_the_helper_reads(tmp_path: Path) -> None:
    render = _render(tmp_path)
    deployment = _deployment(tmp_path, safety="Never guess, at all.\n")

    assemble_helper_prompts(render, ENV, CTX, deployment.render_catalog, deployment.texts)

    _, prompt = _split(render / ".claude" / "agents" / "ops-helper.md")
    assert "Never guess, at all." in prompt
    assert "Never guess.\n" not in prompt


def test_a_second_render_changes_nothing(tmp_path: Path) -> None:
    render = _render(tmp_path)
    assemble_helper_prompts(render, ENV, CTX, CATALOG)
    first = {p.name: p.read_bytes() for p in (render / ".claude" / "agents").iterdir()}

    assemble_helper_prompts(render, ENV, CTX, CATALOG)

    assert {p.name: p.read_bytes() for p in (render / ".claude" / "agents").iterdir()} == first


def test_a_second_render_replaces_the_everyone_text_an_earlier_one_wrote(tmp_path: Path) -> None:
    render = _render(tmp_path)
    assemble_helper_prompts(render, ENV, CTX, CATALOG)

    assemble_helper_prompts(render, ENV, {**CTX, "facility": "SLS"}, CATALOG)

    text = (render / ".claude" / "agents" / "knob-helper.md").read_text(encoding="utf-8")
    assert text.count(EVERYONE_MARKER) == 1
    assert text.count("omitClaudeMd") == 1
    assert "work at SLS" in text and "work at ERF" not in text


# ── Refused in an application's frontmatter ─────────────────────────────


def test_an_application_agent_may_not_set_omit_claude_md() -> None:
    text = APP_HELPER.replace("name: knob-helper\n", "name: knob-helper\nomitClaudeMd: false\n")

    with pytest.raises(AppManifestError) as excinfo:
        parse_agent(text, app="knob", name="knob-helper")

    [violation] = [v for v in excinfo.value.violations if v.field.endswith(".omitClaudeMd")]
    assert violation.field == "agents.knob-helper.omitClaudeMd"
    assert violation.rule == "agent_key_refused"
    assert "remove omitClaudeMd:" in violation.message


# ── The real build: framework, application and deployment helpers ───────


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.cli._lifecycle_build import invoke_build
    from tests.cli.test_app_agents_build import _knob_repo

    repo = _knob_repo(tmp_path_factory.mktemp("helpers"), build=False)
    (repo / "agent" / "agents").mkdir(parents=True, exist_ok=True)
    (repo / "agent" / "agents" / "ops-helper.md").write_text(PROFILE_HELPER, encoding="utf-8")
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    profile.write_text(
        text.replace("\nagents:\n", "\nagents:\n  - agents/ops-helper\n", 1), encoding="utf-8"
    )
    result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    return repo / "build"


def _real_ctx(render: Path) -> tuple[dict, Environment]:
    from osprey.cli.templates import manifest as manifest_mod
    from osprey.cli.templates.claude_code import build_claude_code_context
    from osprey.cli.templates.manager import TemplateManager
    from osprey_connectors.config import resolve_env_vars

    manager = TemplateManager()
    config = resolve_env_vars(yaml.safe_load((render / "config.yml").read_text(encoding="utf-8")))
    ctx = build_claude_code_context(manager.template_root, manager.jinja_env, render, config)
    # The regen's roster: the agents the manifest selects, and every application's.
    recorded = json.loads((render / manifest_mod.MANIFEST_FILENAME).read_text(encoding="utf-8"))
    allowed = manifest_mod.resolve_manifest_outputs(recorded)
    ctx["agents"] = [
        a for a in ctx["agents"] if f".claude/agents/{a['name']}.md" in allowed or a.get("app")
    ]
    return ctx, manager.jinja_env


def test_the_build_ships_framework_application_and_deployment_helpers(built: Path) -> None:
    names = {p.stem for p in (built / ".claude" / "agents").glob("*.md")}
    assert {"knob-helper", "ops-helper"} <= names
    assert names & instruction_pieces()._helpers, names
    assert DECLARED_EXCEPTION not in names


def test_every_helper_the_build_ships_reads_no_main_text_and_every_everyone_piece(
    built: Path,
) -> None:
    ctx, env = _real_ctx(built)
    deployment = standing_deployment_pieces(built, built.parent)
    catalog, texts = deployment.render_catalog, deployment.texts
    # The main pieces as the render delivers them: its skills and output styles.
    main_files = [
        *(built / ".claude" / "skills").glob("*/SKILL.md"),
        *(built / ".claude" / "output-styles").glob("*.md"),
    ]
    assert main_files, "the exemplar render places no main piece"
    main_texts = {
        str(f.relative_to(built)): _FRONTMATTER.sub(
            "", f.read_text(encoding="utf-8"), count=1
        ).strip()
        for f in main_files
    }
    everyone = helper_everyone_pieces(ctx, catalog)
    assert everyone, "no everyone piece holds for the exemplar login"
    for agent_file in sorted((built / ".claude" / "agents").glob("*.md")):
        meta, prompt = _split(agent_file)
        assert meta.get("omitClaudeMd") is True, agent_file.name
        for name, text in main_texts.items():
            assert not text or text not in prompt, (agent_file.name, name)
        for piece in everyone:
            expected = render_piece(env, piece, ctx, texts).strip()
            assert expected in prompt, (agent_file.name, piece.name)


def test_the_general_purpose_helper_is_the_one_declared_exception(built: Path) -> None:
    """It reads ``CLAUDE.md``; OSPREY writes no file for it, so no prompt and no key."""
    assert not (built / ".claude" / "agents" / f"{DECLARED_EXCEPTION}.md").exists()
    assert DECLARED_EXCEPTION not in instruction_pieces()._helpers


def test_each_bundled_helper_the_build_ships_is_its_placed_pieces(built: Path) -> None:
    """A bundled helper's own text is its ``helper:<name>`` pieces, composed for the login."""
    ctx, env = _real_ctx(built)
    deployment = standing_deployment_pieces(built, built.parent)
    bundled = instruction_pieces()._helpers
    shipped = [p for p in sorted((built / ".claude" / "agents").glob("*.md")) if p.stem in bundled]
    assert shipped, "the exemplar render ships no bundled helper"
    for agent_file in shipped:
        _, prompt = _split(agent_file)
        own = prompt.split(EVERYONE_MARKER)[0].strip()
        expected = helper_body_text(
            env, agent_file.stem, ctx, deployment.render_catalog, deployment.texts
        ).strip()
        assert expected and own == expected, agent_file.name


def test_application_and_deployment_helpers_are_authored_pieces_with_owner_and_target(
    built: Path,
) -> None:
    from osprey.cli.build_persistence import read_pieces_record

    rows = {row["name"]: row for row in read_pieces_record(built)["pieces"]}
    for helper, owner, target in (
        ("knob-helper", "app:", "/agents/knob-helper.md"),
        ("ops-helper", "deployment", "agents/ops-helper.md"),
    ):
        row = rows[f"helper-{helper}"]
        assert row["kind"] == "authored" and row["present"] is True, helper
        (reader,) = row["readers"]
        assert reader["home"] == reader["reader"] == f"helper:{helper}"
        assert row["owner"].startswith(owner), row["owner"]
        assert row["target"].endswith(target), row["target"]
        _, prompt = _split(built / ".claude" / "agents" / f"{helper}.md")
        assert row["source"].strip() == prompt.split(EVERYONE_MARKER)[0].strip(), helper


# ── What a helper's prompt may ask of it ────────────────────────────────


@pytest.fixture(scope="module")
def every_helper(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[dict[str, tuple[set[str], str]], Environment, dict]:
    """Every bundled helper of a login with every server and helper on, as the build writes it.

    Maps each helper to the tools its ``tools`` and ``disallowedTools`` lines
    name and its assembled prompt.
    """
    from osprey.agent_runner.build_artifacts.catalog import WEB_TERMINAL_BASE_KEY
    from osprey.cli.templates.claude_code import (
        assemble_helper_text,
        build_claude_code_context,
        helper_everyone_text,
    )
    from osprey.cli.templates.manager import TemplateManager
    from tests._preset_data import create_project_as_built

    manager = TemplateManager()
    project = create_project_as_built(
        manager,
        project_name="every-helper",
        output_dir=tmp_path_factory.mktemp("every-helper"),
        context={"channel_finder_mode": "hierarchical"},
    )
    config = yaml.safe_load((project / "config.yml").read_text(encoding="utf-8"))
    env = manager.jinja_env
    ctx = build_claude_code_context(manager.template_root, env, project, config)
    ctx["agents"] = [dict(a, enabled=True) for a in ctx["agents"]]
    ctx["enabled_agents"] = {a["name"] for a in ctx["agents"]}
    ctx[WEB_TERMINAL_BASE_KEY] = True
    tail = helper_everyone_text(env, ctx)
    helpers: dict[str, tuple[set[str], str]] = {}
    for name in sorted(instruction_pieces()._helpers):
        row = env.get_template(f"claude_code/claude/agents/{name}.md.j2").render(**ctx)
        text = assemble_helper_text(row, tail, helper_body_text(env, name, ctx))
        assert text is not None, name
        meta = _parse_frontmatter(text) or {}
        tools = {
            tool.strip()
            for key in ("tools", "disallowedTools")
            for tool in str(meta.get(key) or "").split(",")
        }
        helpers[name] = (tools, text.split("\n---\n", 1)[1])
    return helpers, env, ctx


def test_no_helper_prompt_asks_for_a_skill_an_agent_or_a_tool_the_helper_lacks(
    every_helper,
) -> None:
    """A helper cannot open a skill or delegate, and calls only the tools its lines name.

    A skill named as a skill, a sentence that has the reader delegate to a
    helper, and a full MCP tool name outside the helper's own lines are refused
    in every helper's prompt. A tool's bare name is not checked generally:
    prose names tools a helper lacks in prohibitions (``channel_write``,
    ``execute``) and in what the parent does (``artifact_read``), which no
    pattern tells from an instruction. The one bare-name instruction the
    shared text carries, to read what ``facility_description`` returns, is
    checked against the helpers that lack that tool.
    """
    from osprey.cli.templates.claude_code import skill_sources

    helpers, env, ctx = every_helper
    assert set(helpers) == instruction_pieces()._helpers
    skills = set(skill_sources())
    as_built = instruction_pieces().get("facility-tools-as-built")
    assert as_built is not None
    read_the_facts = render_piece(env, as_built, ctx).strip()
    for name, (tools, prompt) in helpers.items():
        flat = " ".join(prompt.split())
        for skill in skills:
            assert not re.search(rf"`?{re.escape(skill)}`? skill", flat), (name, skill)
        for sentence in re.findall(r"[^.]*\bdelegat\w*\b[^.]*", flat, re.IGNORECASE):
            if "parent" in sentence:
                continue
            for other in helpers:
                assert not re.search(rf"(?<![\w-]){re.escape(other)}(?![\w-])", sentence), (
                    name,
                    sentence,
                )
        assert set(re.findall(r"mcp__[\w-]+__\w+", prompt)) <= tools, name
        if "mcp__osprey_workspace__facility_description" not in tools:
            assert read_the_facts not in prompt, name
