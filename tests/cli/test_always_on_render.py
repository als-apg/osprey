"""``CLAUDE.md`` is composed from the always-on pieces a login places.

Every ``always`` piece whose audience is everyone or the main session, whose
home is ``claude-md`` and whose condition holds is rendered, in catalog order,
and joined; a generated piece that renders nothing drops out.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from jinja2 import DictLoader, Environment

from osprey.agent_runner.build_artifacts.catalog import (
    InstructionPiece,
    InstructionPieceCatalog,
    instruction_pieces,
    piece_readers,
)
from osprey.cli.templates.claude_code import (
    always_on_pieces,
    compose_pieces,
    render_piece,
)

CONTROL = {
    "enabled_servers": {"controls", "python", "ariel", "osprey_facility_knowledge", "graph"},
    "enabled_agents": {"channel-finder", "data-visualizer", "logbook-search"},
    "control_system_transport": "ca",
    "system_timezone": "America/Los_Angeles",
}
LOGBOOK = {
    "enabled_servers": {"ariel", "graph"},
    "enabled_agents": {"facility-knowledge-graph", "logbook-search"},
    "control_system_transport": "ca",
    "system_timezone": "America/Los_Angeles",
}
KNOWLEDGE = {
    "enabled_servers": {"osprey_facility_knowledge", "graph", "channel-finder"},
    "enabled_agents": {"channel-finder", "facility-knowledge", "facility-knowledge-graph"},
    "control_system_transport": "ca",
    "system_timezone": "UTC",
}
CHANNEL_FINDER = {
    "enabled_servers": {"channel-finder", "graph", "channel-directory"},
    "enabled_agents": {"channel-finder"},
    "control_system_transport": "pva",
    "system_timezone": "",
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


def _catalog(*pieces: InstructionPiece) -> InstructionPieceCatalog:
    return InstructionPieceCatalog(list(pieces), helpers={"channel-finder"}, skills={"diagnose"})


def _env(templates: dict[str, str]) -> Environment:
    return Environment(
        loader=DictLoader({f"claude_code/{k}": v for k, v in templates.items()}),
        keep_trailing_newline=True,
    )


# ── Placement ────────────────────────────────────────────────────────────


def test_everyone_and_main_always_pieces_are_placed_in_catalog_order() -> None:
    catalog = _catalog(
        _piece("second-in-name", "b.md", audience="main"),
        _piece("first-in-name", "a.md"),
        _piece("helper-only", "h.md", homes=("helper:channel-finder",)),
        _piece("in-a-skill", "s.md", audience="main", read="on-demand", homes=("skill:diagnose",)),
        _piece("in-the-style", "o.md", audience="main", homes=("output-style",)),
        _piece("also-a-helper", "x.md", homes=("claude-md", "helper:channel-finder")),
    )

    placed = always_on_pieces(CONTROL, catalog)

    assert [p.name for p in placed] == ["second-in-name", "first-in-name", "also-a-helper"]


def test_a_piece_whose_condition_fails_is_not_placed() -> None:
    catalog = _catalog(
        _piece("controls-only", "c.md", condition="controls-server"),
        _piece("always", "a.md"),
    )

    assert [p.name for p in always_on_pieces(CONTROL, catalog)] == ["controls-only", "always"]
    assert [p.name for p in always_on_pieces(LOGBOOK, catalog)] == ["always"]


def test_a_rule_piece_is_composed_into_claude_md_once_after_the_login_role() -> None:
    catalog = _catalog(
        _piece("control-assistant", "claude/rules/control-assistant.md", audience="main"),
        _piece("safety", "claude/rules/safety.md"),
    )

    placed = [p.name for p in always_on_pieces(CONTROL, catalog)]

    assert placed == ["control-assistant", "safety"]


#: The pieces every login places, whatever it enables.
_EVERY_LOGIN = {"identity", "safety", "error-handling", "facility", "facility-tools"}


@pytest.mark.parametrize(
    ("ctx", "role"),
    [
        (CONTROL, "control-assistant"),
        (LOGBOOK, "logbook-assistant"),
        (KNOWLEDGE, "knowledge-assistant"),
        (CHANNEL_FINDER, "channel-finder-assistant"),
    ],
)
def test_each_login_opens_with_its_own_role_then_the_identity(ctx: dict, role: str) -> None:
    placed = always_on_pieces(ctx)
    names = [p.name for p in placed]

    assert names[0] == role
    assert next(n for n in names[1:] if not n.startswith(f"{role}-")) == "identity"
    assert [n for n in names if n.endswith("-assistant")] == [role]
    assert _EVERY_LOGIN <= set(names)
    assert all(p.source.startswith("claude/rules/") for p in placed)
    assert len(set(names)) == len(names)
    assert all(p is instruction_pieces().get(p.name) for p in placed)


@pytest.mark.parametrize("ctx", [CONTROL, LOGBOOK, KNOWLEDGE])
def test_the_timezone_is_placed_for_every_login_that_sets_one(ctx: dict) -> None:
    assert "timezone" in {p.name for p in always_on_pieces(ctx)}


def test_identity_timezone_and_facility_are_everyones_and_always_read() -> None:
    pieces = instruction_pieces()
    for name in ("identity", "timezone", "facility", "facility-tools"):
        piece = pieces.get(name)
        assert piece.readers == piece_readers("everyone", "always", ("claude-md",)), name
    assert pieces.get("identity").kind == "authored"
    assert pieces.get("facility").kind == "authored"
    assert pieces.get("identity").condition is None
    assert pieces.get("facility").condition is None


def _real_env():
    from osprey.cli.templates.manager import TemplateManager

    return TemplateManager().jinja_env


@pytest.mark.parametrize("ctx", [CONTROL, LOGBOOK, KNOWLEDGE, CHANNEL_FINDER])
def test_verify_first_is_said_once_in_every_login(ctx: dict) -> None:
    ctx = {**ctx, "facility_name": "ERF", "agents": [], "servers": []}

    text = compose_pieces(_real_env(), always_on_pieces(ctx), ctx)

    assert text.count("Verify first") == 1
    assert "{facility_name}" not in text
    assert "ERF" in text


def test_the_output_style_says_nothing_of_verify_first() -> None:
    from osprey.cli.templates.claude_code import output_style_sources, render_skill_text

    ctx = {**KNOWLEDGE, "facility_name": "ERF"}
    pieces = instruction_pieces().placed("output-style", ctx)
    (source,) = output_style_sources().values()

    text = render_skill_text(_real_env(), source, pieces, ctx)

    assert text.startswith("---\nname: Control System Operator\n")
    assert "Verify first" not in text
    assert "# Epistemic Discipline" in text
    assert "## Structural Answers" in text
    without = render_skill_text(
        _real_env(), source, instruction_pieces().placed("output-style", CONTROL), CONTROL
    )
    assert "## Structural Answers" not in without


# ── Composition ─────────────────────────────────────────────────────────


def test_one_piece_composes_to_its_own_text_byte_for_byte() -> None:
    text = "# Title\n\nBody for {{ facility_name }}.\n"
    env = _env({"one.md.j2": text})
    ctx = {"facility_name": "ERF"}

    composed = compose_pieces(env, [_piece("one", "one.md.j2")], ctx)

    assert composed == env.get_template("claude_code/one.md.j2").render(**ctx)
    assert composed == "# Title\n\nBody for ERF.\n"


def test_pieces_join_in_order_with_a_blank_line_between() -> None:
    env = _env({"a.md": "Alpha.\n", "b.md": "Beta.", "c.md": "Gamma.\n"})
    pieces = [_piece("a", "a.md"), _piece("b", "b.md"), _piece("c", "c.md")]

    assert compose_pieces(env, pieces, {}) == "Alpha.\n\nBeta.\n\nGamma.\n"


def test_an_empty_generated_piece_drops_out() -> None:
    env = _env(
        {
            "a.md": "Alpha.\n",
            "guarded.md.j2": "{% if system_timezone %}Zone {{ system_timezone }}.{% endif %}\n\n",
            "c.md": "Gamma.\n",
        }
    )
    pieces = [_piece("a", "a.md"), _piece("guarded", "guarded.md.j2"), _piece("c", "c.md")]

    assert compose_pieces(env, pieces, {"system_timezone": ""}) == "Alpha.\n\nGamma.\n"
    assert (
        compose_pieces(env, pieces, {"system_timezone": "UTC"})
        == "Alpha.\n\nZone UTC.\n\n\nGamma.\n"
    )


def test_every_piece_empty_composes_to_nothing() -> None:
    env = _env({"blank.md.j2": "{% if false %}x{% endif %}\n"})

    assert compose_pieces(env, [_piece("blank", "blank.md.j2")], {}) == ""


def test_a_pieces_frontmatter_is_not_composed() -> None:
    env = _env({"rule.md": "---\nsummary: S\ndescription: D\n---\n\n# Rule\n\nText.\n"})

    assert render_piece(env, _piece("rule", "rule.md"), {}) == "# Rule\n\nText.\n"


def test_a_rule_line_inside_the_body_is_kept() -> None:
    env = _env({"body.md": "# Head\n\n---\n\nAfter the rule.\n"})

    assert render_piece(env, _piece("body", "body.md"), {}) == "# Head\n\n---\n\nAfter the rule.\n"


def test_an_authored_piece_is_copied_verbatim_with_placeholders_filled() -> None:
    env = _env({"facility.md": "At {facility_name}, {other} stays; {% raw %} too.\n"})
    authored = _piece("facility", "facility.md", kind="authored")

    text = render_piece(env, authored, {"facility_name": "ERF", "other": "x"})

    assert text == "At ERF, {other} stays; {% raw %} too.\n"


# ── The real render ─────────────────────────────────────────────────────


def test_the_built_claude_md_is_the_composed_placed_pieces(tmp_path: Path) -> None:
    from tests._builds import init_project, run_build

    repo = init_project(tmp_path, "hello-world", "hello-agent")
    built = run_build(repo)
    assert built.exit_code == 0, built.output

    text = (repo / "build" / "CLAUDE.md").read_text(encoding="utf-8")

    assert text.startswith("<!-- GENERATED BY OSPREY")
    assert text.endswith("\n")
    assert "\n---\nsummary:" not in text
