"""Each skill is rendered from its ``skill:<name>`` pieces under the frontmatter of its row.

The skill's head is the frontmatter its row's source renders for the login;
its body is the placed pieces, composed in order. A skill whose row renders no
frontmatter, or whose pieces are all blank, drops out: no ``SKILL.md`` and no
empty directory, including a copy an earlier render left. A source that is no
template is never run through Jinja, so a bundled static skill is written
byte for byte.
"""

from __future__ import annotations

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
from osprey.cli.templates.claude_code import (
    render_piece,
    render_skill_text,
    render_skills,
    skill_sources,
)
from osprey.cli.validate_claude_artifacts import _parse_frontmatter

STATIC = (
    "---\n"
    "name: diagnose\n"
    "description: Diagnose a failure.\n"
    "---\n"
    "\n"
    "# Diagnose\n"
    "\n"
    "A literal {{ brace }} and {% tag %} stay as written.\n"
)
CONDITIONAL = (
    "{% if 'bluesky' in enabled_servers %}---\n"
    "name: plans\n"
    "description: Plans for {{ facility }}.\n"
    "---\n"
    "\n"
    "Run plans at {{ facility }}.\n"
    "{% endif %}"
)
EXTRA = "---\nsummary: extra\n---\n\nMore steps for {{ facility }}.\n"
BLANK = "{% if false %}Never.{% endif %}"

TEMPLATES = {
    "claude_code/claude/skills/diagnose/SKILL.md": STATIC,
    "claude_code/claude/skills/plans/SKILL.md.j2": CONDITIONAL,
    "claude_code/claude/skills/diagnose/extra.md.j2": EXTRA,
    "claude_code/claude/skills/diagnose/blank.md.j2": BLANK,
}
ENV = Environment(loader=DictLoader(TEMPLATES), keep_trailing_newline=True)
SOURCES = {
    "diagnose": "claude/skills/diagnose/SKILL.md",
    "plans": "claude/skills/plans/SKILL.md.j2",
}
ON = {"facility": "Example Research Facility", "enabled_servers": {"bluesky"}, "user_owned": []}
OFF = {"facility": "Example Research Facility", "enabled_servers": set(), "user_owned": []}


def _piece(name: str, source: str, skill: str) -> InstructionPiece:
    return InstructionPiece(
        name=name,
        kind="generated",
        condition=None,
        readers=piece_readers("main", "on-demand", (f"skill:{skill}",)),
        source=source,
        description=f"The {name} piece.",
    )


def _catalog(*pieces: InstructionPiece) -> InstructionPieceCatalog:
    return InstructionPieceCatalog(list(pieces), helpers=(), skills=set(SOURCES))


ONE_PIECE = _catalog(
    _piece("skill-diagnose", SOURCES["diagnose"], "diagnose"),
    _piece("skill-plans", SOURCES["plans"], "plans"),
)


def _skill(render: Path, name: str) -> Path:
    return render / ".claude" / "skills" / name / "SKILL.md"


# ── One skill's text ────────────────────────────────────────────────────


def test_a_one_piece_static_skill_is_its_source_byte_for_byte() -> None:
    text = render_skill_text(ENV, SOURCES["diagnose"], ONE_PIECE.placed("skill:diagnose", ON), ON)

    assert text == STATIC


def test_a_conditional_skill_that_is_on_is_its_rendered_source() -> None:
    text = render_skill_text(ENV, SOURCES["plans"], ONE_PIECE.placed("skill:plans", ON), ON)

    assert text == ENV.get_template("claude_code/" + SOURCES["plans"]).render(**ON)
    assert _parse_frontmatter(text) == {
        "name": "plans",
        "description": "Plans for Example Research Facility.",
    }


def test_a_conditional_skill_that_is_off_renders_nothing() -> None:
    assert render_skill_text(ENV, SOURCES["plans"], ONE_PIECE.placed("skill:plans", OFF), OFF) == ""


def test_several_pieces_compose_under_the_rows_frontmatter_alone() -> None:
    catalog = _catalog(
        _piece("skill-diagnose", SOURCES["diagnose"], "diagnose"),
        _piece("diagnose-blank", "claude/skills/diagnose/blank.md.j2", "diagnose"),
        _piece("diagnose-extra", "claude/skills/diagnose/extra.md.j2", "diagnose"),
    )

    text = render_skill_text(ENV, SOURCES["diagnose"], catalog.placed("skill:diagnose", ON), ON)

    assert text == STATIC + "\nMore steps for Example Research Facility.\n"
    assert "summary: extra" not in text
    assert text.count("\n---\n") == 1


def test_a_skill_whose_pieces_are_all_blank_renders_nothing() -> None:
    catalog = _catalog(
        _piece("diagnose-blank", "claude/skills/diagnose/blank.md.j2", "diagnose"),
    )

    assert (
        render_skill_text(ENV, SOURCES["diagnose"], catalog.placed("skill:diagnose", ON), ON) == ""
    )


def test_a_skill_with_no_placed_pieces_renders_nothing() -> None:
    assert render_skill_text(ENV, SOURCES["diagnose"], (), ON) == ""


# ── The skills of a render ──────────────────────────────────────────────


def test_every_skill_is_written_from_its_pieces(tmp_path: Path) -> None:
    written = render_skills(tmp_path, ENV, ON, catalog=ONE_PIECE, sources=SOURCES)

    assert written == 2
    assert _skill(tmp_path, "diagnose").read_text(encoding="utf-8") == STATIC
    assert _skill(tmp_path, "plans").read_text(encoding="utf-8").startswith("---\nname: plans\n")


def test_a_conditional_skill_that_turns_off_leaves_no_file_and_no_directory(
    tmp_path: Path,
) -> None:
    render_skills(tmp_path, ENV, ON, catalog=ONE_PIECE, sources=SOURCES)
    assert _skill(tmp_path, "plans").is_file()

    written = render_skills(tmp_path, ENV, OFF, catalog=ONE_PIECE, sources=SOURCES)

    assert written == 1
    assert not (tmp_path / ".claude" / "skills" / "plans").exists()
    assert _skill(tmp_path, "diagnose").is_file()


def test_a_dropped_skill_keeps_its_directory_while_another_file_is_in_it(
    tmp_path: Path,
) -> None:
    render_skills(tmp_path, ENV, ON, catalog=ONE_PIECE, sources=SOURCES)
    support = tmp_path / ".claude" / "skills" / "plans" / "reference.md"
    support.write_text("Reference.\n", encoding="utf-8")

    render_skills(tmp_path, ENV, OFF, catalog=ONE_PIECE, sources=SOURCES)

    assert not _skill(tmp_path, "plans").exists()
    assert support.is_file()


def test_a_skill_the_manifest_leaves_out_is_removed(tmp_path: Path) -> None:
    render_skills(tmp_path, ENV, ON, catalog=ONE_PIECE, sources=SOURCES)

    allowed = {".claude/skills/plans/SKILL.md"}
    render_skills(tmp_path, ENV, ON, allowed, catalog=ONE_PIECE, sources=SOURCES)

    assert not (tmp_path / ".claude" / "skills" / "diagnose").exists()
    assert _skill(tmp_path, "plans").is_file()


def test_a_held_back_skill_is_removed(tmp_path: Path) -> None:
    render_skills(tmp_path, ENV, ON, catalog=ONE_PIECE, sources=SOURCES)

    held = frozenset({".claude/skills/diagnose/SKILL.md"})
    render_skills(tmp_path, ENV, ON, held_back=held, catalog=ONE_PIECE, sources=SOURCES)

    assert not _skill(tmp_path, "diagnose").exists()


def test_a_user_owned_skill_is_left_as_written(tmp_path: Path) -> None:
    mine = _skill(tmp_path, "diagnose")
    mine.parent.mkdir(parents=True)
    mine.write_text("---\nname: diagnose\ndescription: Mine.\n---\n\nMine.\n", encoding="utf-8")
    ctx = {**OFF, "user_owned": ["skills/diagnose"]}

    render_skills(tmp_path, ENV, ctx, catalog=ONE_PIECE, sources=SOURCES)

    assert mine.read_text(encoding="utf-8").endswith("\nMine.\n")


# ── The bundled skills and the real render ──────────────────────────────


def test_every_bundled_skill_has_a_source_and_a_placed_piece() -> None:
    catalog = instruction_pieces()
    sources = skill_sources()

    assert set(sources) == set(catalog._skills)
    for name in sources:
        assert catalog.placed(f"skill:{name}", {}), name


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict, Environment]:
    from osprey.cli.templates.claude_code import build_claude_code_context
    from osprey.cli.templates.manager import TemplateManager
    from osprey_connectors.config import resolve_env_vars
    from tests._builds import init_project, run_build

    repo = init_project(tmp_path_factory.mktemp("skills"), "hello-world", "hello-agent")
    result = run_build(repo)
    assert result.exit_code == 0, result.output
    render = repo / "build"
    manager = TemplateManager()
    config = resolve_env_vars(yaml.safe_load((render / "config.yml").read_text(encoding="utf-8")))
    ctx = build_claude_code_context(manager.template_root, manager.jinja_env, render, config)
    return render, ctx, manager.jinja_env


def _composed(env: Environment, name: str, source: str, ctx: dict) -> str:
    """A skill as its row's frontmatter followed by its placed pieces' texts."""
    return render_skill_text(env, source, instruction_pieces().placed(f"skill:{name}", ctx), ctx)


def test_the_built_skills_are_their_row_and_pieces(built) -> None:
    render, ctx, env = built
    skills = render / ".claude" / "skills"

    for name, source in skill_sources().items():
        path = skills / name / "SKILL.md"
        if not path.exists():
            continue
        assert path.read_text(encoding="utf-8") == _composed(env, name, source, ctx), name


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"enabled_servers": {"bluesky", "optimizer"}},
        {"pyaml_view_present": True},
    ],
    ids=["as-built", "bluesky-and-optimizer", "pyaml"],
)
def test_every_bundled_skill_renders_whole_from_its_pieces(
    built, tmp_path: Path, overrides: dict
) -> None:
    """Each rendered skill carries its row's frontmatter and every placed
    piece's text, in order, with no template syntax left over."""
    _, base, env = built
    ctx = {**base, **overrides, "user_owned": []}
    if "enabled_servers" in overrides:
        ctx["enabled_servers"] = (
            set(base.get("enabled_servers") or ()) | overrides["enabled_servers"]
        )

    render_skills(tmp_path, env, ctx)

    for name, source in skill_sources().items():
        path = _skill(tmp_path, name)
        expected = _composed(env, name, source, ctx)
        if not expected:
            assert not path.parent.exists(), name
            continue
        text = path.read_text(encoding="utf-8")
        assert text == expected, name
        assert text.startswith("---\nname: "), name
        at = 0
        for piece in instruction_pieces().placed(f"skill:{name}", ctx):
            body = render_piece(env, piece, ctx).strip()
            if body:
                found = text.find(body, at)
                assert found >= at, f"{name}: {piece.name} missing or out of order"
                at = found + len(body)
        for marker in ("{{", "{%", "{#"):
            assert marker not in text, f"{name}: {marker}"


# ── Skills a deployment, a person or an application brings ──────────────


def _write_skill(render: Path, name: str, body: str) -> None:
    path = render / ".claude" / "skills" / name / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"---\nname: {name}\ndescription: D.\n---\n\n{body}\n", encoding="utf-8")


def test_non_bundled_skills_are_one_authored_piece_each(tmp_path: Path) -> None:
    from osprey.cli.templates.claude_code import skill_file_pieces

    _write_skill(tmp_path, "diagnose", "A claimed copy of a bundled skill.")
    _write_skill(tmp_path, "ops-check", "The deployment's own check.")
    _write_skill(tmp_path, "knob", "Turn the knob.")

    pieces, texts = skill_file_pieces(tmp_path, app_skills={"knob": "knob-app"})

    by_home = {p.homes[0]: p for p in pieces}
    assert set(by_home) == {"skill:ops-check", "skill:knob"}
    ops, knob = by_home["skill:ops-check"], by_home["skill:knob"]
    assert (ops.owner, ops.kind) == ("deployment", "authored")
    assert ops.readers == piece_readers("main", "on-demand", ("skill:ops-check",))
    assert ops.source.endswith("skills/ops-check/SKILL.md")
    assert knob.owner == "app:knob-app"
    assert knob.source.endswith("knob-app/skills/knob/SKILL.md")
    assert texts[ops.name].text == "The deployment's own check.\n"
    assert texts[knob.name].target == knob.source


def test_a_render_without_skills_has_no_skill_file_pieces(tmp_path: Path) -> None:
    from osprey.cli.templates.claude_code import skill_file_pieces

    assert skill_file_pieces(tmp_path) == ((), {})
