"""The instruction-piece catalog: the rows, their validation, and the one lookup."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest

from osprey.agent_runner.build_artifacts.catalog import (
    CHANNEL_FINDER_MODES,
    HANDBACK_HELPERS,
    HELPER_NAME_KEY,
    LOGBOOK_HELPERS,
    PIECE_PLACEHOLDERS,
    PREDICATES,
    BuildArtifactCatalog,
    InstructionPiece,
    InstructionPieceCatalog,
    PieceReader,
    authored_text_problems,
    fill_placeholders,
    helper_context,
    home_orders,
    instruction_pieces,
    piece_readers,
)
from osprey.build.modes import VALID_CHANNEL_FINDER_MODES

TEMPLATES = Path(__file__).parent.parent.parent / "src" / "osprey" / "templates" / "claude_code"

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
#: Each login's role piece, and the render context of that login.
LOGINS = {
    "control-assistant": CONTROL,
    "logbook-assistant": LOGBOOK,
    "knowledge-assistant": KNOWLEDGE,
    "channel-finder-assistant": CHANNEL_FINDER,
}


def _piece(**overrides) -> InstructionPiece:
    base = {
        "name": "sample",
        "audience": "everyone",
        "read": "always",
        "kind": "generated",
        "condition": None,
        "homes": ("claude-md",),
        "source": "claude/rules/safety.md.j2",
        "description": "A sample piece.",
        "safety": False,
        "owner": "osprey",
    }
    base.update(overrides)
    if "readers" not in base:
        base["readers"] = piece_readers(base.pop("audience"), base.pop("read"), base.pop("homes"))
    for key in ("audience", "read", "homes"):
        base.pop(key, None)
    return InstructionPiece(**base)


def _catalog(
    *pieces: InstructionPiece, templates_dir: Path | None = None
) -> InstructionPieceCatalog:
    return InstructionPieceCatalog(
        list(pieces),
        helpers={"channel-finder"},
        skills={"diagnose"},
        templates_dir=templates_dir,
    )


# ── Seeded rows ──────────────────────────────────────────────────────────


#: The pieces OSPREY ships as prose of its own, beside the seeded templates.
AUTHORED = {
    "web-terminal-base": "web-terminal-context/base.md",
    "output-style-structural-answers": "claude/output-styles/_pieces/structural-answers.md",
}

#: The seeded rules that are prose of their own rather than templates.
SEEDED_AUTHORED = {
    "identity",
    "facility",
    "control-assistant",
    "logbook-assistant",
    "logbook-assistant-confinement",
    "logbook-assistant-confinement-sql",
    "logbook-assistant-confinement-tools",
    "logbook-assistant-deep-research",
    "logbook-assistant-output",
    "logbook-assistant-pictures",
    "logbook-assistant-pictures-caption",
    "logbook-assistant-pictures-content",
    "logbook-assistant-pictures-keep",
    "logbook-assistant-pictures-show",
    "logbook-assistant-pictures-view",
    "logbook-assistant-search",
    "logbook-assistant-search-browse",
    "logbook-assistant-search-pictures",
    "logbook-assistant-search-pictures-view",
    "logbook-assistant-search-sql",
    "logbook-assistant-tools-attachment-view",
    "logbook-assistant-tools-authoring",
    "logbook-assistant-tools-browse",
    "logbook-assistant-tools-keep-picture",
    "logbook-assistant-tools-showing",
    "logbook-assistant-tools-sql",
    "logbook-assistant-tools-workspace",
    "knowledge-assistant",
    "channel-finder-assistant",
    "output-style-control-operator",
    "safety",
    "control-system-safety",
    "control-system-safety-connections",
    "control-system-safety-write-switch",
    "opcua-safety",
    "error-handling",
    "error-diagnosis",
    "artifacts",
    "context-management",
    "facility-tools",
    "facility-tools-structure",
    "facility-tools-as-built",
    "helper-roster",
    "measurements",
    "target-roster-machines",
    "timezone",
    "control-system-directory",
    "control-system-directory-curated",
    "control-system-directory-curated-finder",
    "control-system-directory-names",
    "control-system-directory-fleet",
    "control-system-directory-health-channels",
    "control-system-directory-server-page",
    "control-system-directory-open",
    "single-pass-models",
    "single-pass-models-lattice",
    "single-pass-models-pyat",
    "single-pass-models-lattice-pyat",
    "workflows",
    *(
        f"skill-{a.canonical_name.split('/', 1)[1]}"
        for a in BuildArtifactCatalog.default().all_artifacts()
        if a.canonical_name.startswith("skills/")
        and a.output_path.endswith("/SKILL.md")
        and not a.template_path.endswith(".j2")
    ),
}


#: The further pieces a seeded rule's text is split into, to the rule they follow.
RULE_PARTS = {
    "logbook-assistant-confinement": "logbook-assistant",
    "logbook-assistant-confinement-sql": "logbook-assistant",
    "logbook-assistant-confinement-tools": "logbook-assistant",
    "logbook-assistant-deep-research": "logbook-assistant",
    "logbook-assistant-output": "logbook-assistant",
    "logbook-assistant-pictures": "logbook-assistant",
    "logbook-assistant-pictures-caption": "logbook-assistant",
    "logbook-assistant-pictures-content": "logbook-assistant",
    "logbook-assistant-pictures-keep": "logbook-assistant",
    "logbook-assistant-pictures-show": "logbook-assistant",
    "logbook-assistant-pictures-view": "logbook-assistant",
    "logbook-assistant-search": "logbook-assistant",
    "logbook-assistant-search-browse": "logbook-assistant",
    "logbook-assistant-search-pictures": "logbook-assistant",
    "logbook-assistant-search-pictures-view": "logbook-assistant",
    "logbook-assistant-search-sql": "logbook-assistant",
    "logbook-assistant-tools-attachment-view": "logbook-assistant",
    "logbook-assistant-tools-authoring": "logbook-assistant",
    "logbook-assistant-tools-browse": "logbook-assistant",
    "logbook-assistant-tools-keep-picture": "logbook-assistant",
    "logbook-assistant-tools-showing": "logbook-assistant",
    "logbook-assistant-tools-sql": "logbook-assistant",
    "logbook-assistant-tools-workspace": "logbook-assistant",
    "facility-tools-structure": "facility-tools",
    "facility-tools-as-built": "facility-tools",
    "control-system-safety-connections": "control-system-safety",
    "control-system-safety-write-switch": "control-system-safety",
    "helper-roster-list": "helper-roster",
    "target-roster-machines": "target-roster",
    "control-system-directory-curated": "control-system-directory",
    "control-system-directory-curated-finder": "control-system-directory",
    "control-system-directory-names": "control-system-directory",
    "control-system-directory-fleet": "control-system-directory",
    "control-system-directory-health-channels": "control-system-directory",
    "control-system-directory-server-page": "control-system-directory",
    "control-system-directory-open": "control-system-directory",
    "single-pass-models-lattice": "single-pass-models",
    "single-pass-models-pyat": "single-pass-models",
    "single-pass-models-lattice-pyat": "single-pass-models",
}


def _helper_piece(piece: InstructionPiece) -> bool:
    """A helper's text: its first reader is a helper, whoever else reads it too."""
    return piece.homes[0].startswith("helper:")


#: Where a templated skill's section pieces live.
SKILL_PIECE_DIR = "claude/skills/_pieces/"


def _skill_section(piece: InstructionPiece) -> bool:
    return piece.source.startswith(SKILL_PIECE_DIR)


def test_every_instruction_source_is_seeded_once():
    """Every rule, skill body and output style is one piece, every helper is
    pieces of its own, and the authored pieces are the only others."""
    catalog = BuildArtifactCatalog.default()
    expected = {
        a.template_path
        for a in catalog.all_artifacts()
        if a.output_path == "CLAUDE.md"
        or a.canonical_name.split("/")[0] in {"rules", "output-styles"}
        or (
            a.canonical_name.startswith("skills/")
            and a.output_path.endswith("/SKILL.md")
            and not a.template_path.endswith(".j2")
        )
    }
    sources = [
        p.source
        for p in instruction_pieces().all()
        if p.name not in AUTHORED
        and p.name not in RULE_PARTS
        and not _helper_piece(p)
        and not _skill_section(p)
    ]
    assert len(sources) == len(set(sources)), "a source is seeded twice"
    missing = expected - set(sources)
    extra = set(sources) - expected
    assert not missing, f"sources without a piece: {sorted(missing)}"
    assert not extra, f"pieces without a catalog source: {sorted(extra)}"


def test_seeded_sources_exist_and_rows_are_whole_generated_osprey_rows():
    for piece in instruction_pieces().all():
        if _helper_piece(piece) or _skill_section(piece):
            continue
        assert (TEMPLATES / piece.source).is_file(), piece.source
        authored = piece.name in AUTHORED or piece.name in SEEDED_AUTHORED
        assert piece.kind == ("authored" if authored else "generated"), piece.name
        assert piece.owner == "osprey", piece.name
        assert piece.description, piece.name
        assert len(piece.homes) == 1, piece.name


def test_seeded_placement_mirrors_today():
    pieces = instruction_pieces()
    # Identity with verify-first, the facility description, the timezone and
    # the safety rules are everyone's, always: a helper can hold the code
    # executor, so the control-system core is its text too.
    for name in (
        "identity",
        "facility",
        "facility-tools",
        "timezone",
        "safety",
        "control-system-safety",
        "control-system-safety-write-switch",
        "opcua-safety",
    ):
        piece = pieces.get(name)
        assert piece.readers == piece_readers("everyone", "always", ("claude-md",)), name
    assert pieces.get("identity").condition is None
    assert pieces.get("facility").condition is None
    # The target roster, the skill pointers, the helper roster, the directory,
    # the task habits and the context notes are the main session's alone; the
    # error protocol is everyone's.
    assert pieces.get("error-handling").reader("claude-md").reader == "everyone"
    for name in (
        *LOGINS,
        "target-roster",
        "error-diagnosis",
        "artifacts",
        "helper-roster",
        "control-system-directory",
        "workflows",
        "context-management",
        "measurements",
        "single-pass-models",
        "facility-tools-structure",
        "facility-tools-as-built",
        "control-system-safety-connections",
    ):
        piece = pieces.get(name)
        assert piece.readers == piece_readers("main", "always", ("claude-md",)), name
    helper = pieces.get("helper-data-visualizer")
    assert helper.readers == (PieceReader("helper:data-visualizer", "helper:data-visualizer"),)
    skill = pieces.get("skill-diagnose")
    assert skill.readers == piece_readers("main", "on-demand", ("skill:diagnose",))
    for name in ("test-ioc-safety", "reported-events", "pyaml-tools"):
        skill = pieces.get(f"skill-{name}")
        assert skill.readers == piece_readers("main", "on-demand", (f"skill:{name}",))
    style = pieces.get("output-style-control-operator")
    assert style.readers == piece_readers("main", "always", ("output-style",))


def _body(piece: InstructionPiece) -> str:
    text = (TEMPLATES / piece.source).read_text(encoding="utf-8")
    return text.split("---\n", 2)[2] if text.startswith("---\n") else text


def test_the_error_protocol_is_short_and_everyones():
    piece = instruction_pieces().get("error-handling")
    assert piece.readers == piece_readers("everyone", "always", ("claude-md",))
    assert piece.kind == "authored"
    body = _body(piece)
    assert len(body.split()) <= 170
    assert "# Error-Handling Protocol" in body
    for detail in ("| **Connection** |", "session_log", "Escalation"):
        assert detail not in body, detail


# The artifacts pointer also carries the three rules that govern every hand-back:
# its identifiers are relayed one per line, never as a range, an answer it
# carries reaches the reply beside anything the main session measures itself,
# and a fact it leaves in its artifact is read there before the reply calls it
# missing. All are read on every turn, so they stay beside the pointer instead
# of inside the skill.
@pytest.mark.parametrize(
    ("pointer", "skill", "always_on_rules"),
    [
        ("error-diagnosis", "diagnose", ()),
        (
            "artifacts",
            "artifacts",
            (
                "write every identifier it lists out in full, one per line",
                "When a hand-back answers the operator's question, your reply gives that answer",
                "read it with `artifact_read` before you answer",
            ),
        ),
    ],
)
def test_each_skill_pointer_is_one_main_line_that_ships_its_skill(pointer, skill, always_on_rules):
    piece = instruction_pieces().get(pointer)
    assert piece.readers == piece_readers("main", "always", ("claude-md",))
    assert piece.condition is None
    lines = [line for line in _body(piece).splitlines() if line.strip()]
    assert len(lines) == 1 + len(always_on_rules), lines
    assert f"`{skill}` skill" in lines[0], lines
    for line, rule in zip(lines[1:], always_on_rules, strict=True):
        assert rule in line and "skill" not in line, line
    row = BuildArtifactCatalog.default().get(f"rules/{pointer}")
    assert f"skills/{skill}" in row.requires
    assert f"skills/{skill}" not in BuildArtifactCatalog.default().helpers()


def test_the_authored_pieces_are_osprey_prose_rows():
    pieces = instruction_pieces()
    for name, source in AUTHORED.items():
        piece = pieces.get(name)
        assert piece is not None and piece.source == source
        assert piece.kind == "authored" and piece.owner == "osprey"


def test_skill_supporting_files_are_not_pieces():
    """``session-report/reference.md`` is a file the skill links to, not its body."""
    sources = {p.source for p in instruction_pieces().all()}
    assert "claude/skills/session-report/reference.md" not in sources


def test_safety_flag_marks_the_safety_pieces():
    flagged = {p.name for p in instruction_pieces().all() if p.safety}
    assert flagged == {
        "safety",
        "control-system-safety",
        "control-system-safety-connections",
        "control-system-safety-write-switch",
        "target-roster",
        "target-roster-machines",
        "opcua-safety",
    }


def test_a_rule_part_follows_its_rule_and_is_read_where_and_when_the_rule_is():
    pieces = instruction_pieces()
    names = pieces.names()
    for name, rule in RULE_PARTS.items():
        part, head = pieces.get(name), pieces.get(rule)
        assert names.index(name) > names.index(rule), name
        assert all(
            n in RULE_PARTS and RULE_PARTS[n] == rule
            for n in names[names.index(rule) + 1 : names.index(name)]
        ), name
        placed = [(r.home, r.read, r.after) for r in part.readers]
        assert placed == [(r.home, r.read, r.after) for r in head.readers], name
        assert part.safety == head.safety, name


# ── Tier predicates ──────────────────────────────────────────────────────


@pytest.mark.parametrize("variant", sorted(LOGINS))
def test_exactly_one_login_role_holds_per_login(variant):
    pieces = instruction_pieces()
    ctx = LOGINS[variant]
    holding = [name for name in LOGINS if pieces.holds(pieces.get(name), ctx)]
    assert holding == [variant]


def test_tier_predicates_read_servers_and_helpers():
    # A knowledge login whose knowledge server is off is no knowledge login.
    ctx = dict(KNOWLEDGE, enabled_servers={"graph", "channel-finder"})
    assert not PREDICATES["knowledge-login"](ctx)
    assert PREDICATES["channel-finder-login"](ctx)
    # Without the channel-finder helper it falls back to the control render.
    ctx = dict(ctx, enabled_agents=set())
    assert not PREDICATES["channel-finder-login"](ctx)
    assert PREDICATES["control-login"](ctx)


def test_rule_conditions_follow_todays_guards():
    pieces = instruction_pieces()
    holds = lambda name, ctx: pieces.holds(pieces.get(name), ctx)  # noqa: E731
    # The test-IOC text is a skill now: the main session opens it on demand.
    assert pieces.get("test-ioc-safety") is None
    assert pieces.get("skill-test-ioc-safety").readers[0].read == "on-demand"
    assert holds("control-system-safety", CONTROL)
    assert not holds("control-system-safety", LOGBOOK)
    assert holds("timezone", CONTROL)
    assert not holds("timezone", CHANNEL_FINDER)
    assert not holds("workflows", KNOWLEDGE)
    assert holds("workflows", LOGBOOK)
    assert not holds("context-management", KNOWLEDGE)
    assert holds("context-management", CONTROL)
    served = {"facility_facts": {"models": [{"name": "LTB", "simulated": True, "periodic": False}]}}
    assert holds("single-pass-models", {**CONTROL, **served})
    assert not holds("single-pass-models", CONTROL)
    assert not holds("single-pass-models", {**CHANNEL_FINDER, **served})
    assert holds("artifacts", LOGBOOK)
    assert holds("error-diagnosis", KNOWLEDGE)
    assert pieces.get("python-execution") is None
    assert pieces.get("data-visualization") is None
    assert holds("safety", {})
    assert holds("helper-channel-finder", CONTROL)
    assert not holds("helper-channel-finder", LOGBOOK)


def test_predicates_tolerate_a_bare_context():
    for name, predicate in PREDICATES.items():
        assert predicate({}) in (True, False), name


def test_placed_returns_pieces_for_a_home_in_that_homes_order():
    pieces = instruction_pieces()
    placed = pieces.placed("claude-md", LOGBOOK)
    names = [p.name for p in placed]
    assert names[0] == "logbook-assistant"
    assert next(n for n in names if not n.startswith("logbook-assistant")) == "identity"
    assert "control-assistant" not in names
    assert "control-system-safety" not in names
    order = [p.name for p in pieces.all()]
    assert names == [n for n in order if n in names]
    assert [p.name for p in pieces.placed("skill:diagnose", LOGBOOK)] == ["skill-diagnose"]
    assert pieces.placed("helper:data-visualizer", LOGBOOK) == ()


def test_lookup_is_one_shared_catalog():
    assert instruction_pieces() is instruction_pieces()
    assert instruction_pieces().get("no-such-piece") is None
    assert instruction_pieces().names() == tuple(p.name for p in instruction_pieces().all())


# ── Validation ───────────────────────────────────────────────────────────


def test_duplicate_names_are_refused():
    with pytest.raises(ValueError, match="'sample'.*twice"):
        _catalog(_piece(), _piece())


@pytest.mark.parametrize("name", ["Sample", "two words", "-lead", "trail-", "a--b", ""])
def test_names_must_be_kebab_case(name):
    with pytest.raises(ValueError, match="kebab-case"):
        _catalog(_piece(name=name))


def test_on_demand_only_for_main():
    with pytest.raises(ValueError, match="on-demand.*main"):
        _catalog(_piece(read="on-demand", homes=("skill:diagnose",)))
    _catalog(_piece(audience="main", read="on-demand", homes=("skill:diagnose",)))


def test_on_demand_pieces_live_in_skills():
    with pytest.raises(ValueError, match="on-demand.*skill"):
        _catalog(_piece(audience="main", read="on-demand", homes=("claude-md",)))


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"audience": "helper:ghost", "homes": ("helper:ghost",)}, "unknown helper 'ghost'"),
        ({"homes": ("helper:ghost",)}, "unknown helper 'ghost'"),
        (
            {"audience": "main", "read": "on-demand", "homes": ("skill:ghost",)},
            "unknown skill 'ghost'",
        ),
        ({"audience": "operators"}, "audience"),
        ({"read": "sometimes"}, "read"),
        ({"kind": "typed"}, "kind"),
        ({"homes": ()}, "home"),
        ({"homes": ("rules-dir",)}, "home"),
        ({"owner": "someone"}, "owner"),
        ({"owner": "app:"}, "owner"),
        ({"condition": "no-such-predicate"}, "condition"),
        ({"description": ""}, "description"),
    ],
)
def test_malformed_rows_are_refused_naming_the_row(overrides, match):
    with pytest.raises(ValueError, match=match) as excinfo:
        _catalog(_piece(**overrides))
    assert "'sample'" in str(excinfo.value)


def test_known_helper_and_skill_homes_are_accepted():
    _catalog(
        _piece(
            name="helper-text", audience="helper:channel-finder", homes=("helper:channel-finder",)
        ),
        _piece(name="shared", homes=("claude-md", "helper:channel-finder", "output-style")),
        _piece(name="person", owner="person:jdoe", audience="main"),
        _piece(name="app-text", owner="app:tuner"),
        _piece(name="deployment-text", owner="deployment"),
    )


def test_default_catalog_knows_every_bundled_helper_and_skill():
    catalog = BuildArtifactCatalog.default()
    helpers = {
        a.canonical_name.split("/", 1)[1]
        for a in catalog.all_artifacts()
        if a.canonical_name.startswith("agents/")
    }
    skills = {
        a.canonical_name.split("/")[1]
        for a in catalog.all_artifacts()
        if a.canonical_name.startswith("skills/")
    }
    homes = {h for p in instruction_pieces().all() for h in p.homes}
    assert {f"helper:{h}" for h in helpers} <= homes
    assert {f"skill:{s}" for s in skills} <= homes


# ── Authored sources are template-free ───────────────────────────────────


def test_authored_source_may_not_be_a_template(tmp_path):
    (tmp_path / "piece.md.j2").write_text("Plain prose.\n")
    with pytest.raises(ValueError, match="'sample'.*template"):
        _catalog(_piece(kind="authored", source="piece.md.j2"), templates_dir=tmp_path)


def test_authored_source_with_jinja_is_refused(tmp_path):
    (tmp_path / "piece.md").write_text("Hello {{ facility_name }}.\n{% if x %}y{% endif %}\n")
    with pytest.raises(ValueError, match="'sample'.*piece.md") as excinfo:
        _catalog(_piece(kind="authored", source="piece.md"), templates_dir=tmp_path)
    assert "{{" in str(excinfo.value) and "{%" in str(excinfo.value)


def test_authored_source_must_exist(tmp_path):
    with pytest.raises(ValueError, match="'sample'.*no file"):
        _catalog(_piece(kind="authored", source="missing.md"), templates_dir=tmp_path)


def test_authored_source_with_placeholders_and_literal_braces_is_legal(tmp_path):
    (tmp_path / "piece.md").write_text(
        "Welcome to {facility_name}.\nA dict looks like {'a': 1}; a set {x, y}; f-string {value}.\n"
    )
    catalog = _catalog(_piece(kind="authored", source="piece.md"), templates_dir=tmp_path)
    assert catalog.get("sample").kind == "authored"


def test_authored_text_problems_is_the_shared_check():
    assert authored_text_problems("plain {facility_name} {literal} {'k': 1}") == []
    problems = authored_text_problems("a {{ b }} c {# d #}")
    assert any("{{" in p for p in problems)
    assert any("{#" in p for p in problems)


def test_fill_placeholders_fills_only_the_closed_set():
    assert "facility_name" in PIECE_PLACEHOLDERS
    text = "At {facility_name}: keep {value} and {'a': 1} as they are."
    filled = fill_placeholders(
        text, {"facility_name": "Example Research Facility", "value": "nope"}
    )
    assert filled == "At Example Research Facility: keep {value} and {'a': 1} as they are."


def test_fill_placeholders_leaves_an_unset_placeholder_alone():
    assert fill_placeholders("At {facility_name}.", {}) == "At {facility_name}."


def test_generated_pieces_are_not_checked_as_authored():
    # Seeded rows are Jinja templates; only authored rows are held template-free.
    catalog = _catalog(_piece(source="claude/rules/safety.md.j2"), templates_dir=TEMPLATES)
    assert catalog.get("sample").kind == "generated"


def test_pieces_are_frozen():
    piece = _piece()
    with pytest.raises(AttributeError):
        piece.name = "other"  # type: ignore[misc]
    assert replace(piece, name="other").name == "other"


# ── Helper pieces ────────────────────────────────────────────────────────

#: Every bundled helper, from the artifact catalog.
HELPERS = sorted(
    a.canonical_name.split("/", 1)[1]
    for a in BuildArtifactCatalog.default().all_artifacts()
    if a.canonical_name.startswith("agents/")
)
HELPER_PIECES = [p for p in instruction_pieces().all() if _helper_piece(p)]


def test_every_helper_piece_source_is_one_piece_and_exists():
    sources = [p.source for p in HELPER_PIECES]
    assert len(sources) == len(set(sources)), "a helper source is placed twice"
    for piece in HELPER_PIECES:
        assert (TEMPLATES / piece.source).is_file(), piece.source
        assert piece.owner == "osprey", piece.name
        assert all(r.read == "always" for r in piece.readers if r.home.startswith("helper:")), (
            piece.name
        )
        assert piece.condition is not None, f"{piece.name} would be present with no helper on"


@pytest.mark.parametrize("helper", HELPERS)
def test_each_bundled_helper_row_is_frontmatter_and_its_text_is_pieces(helper):
    """The row writes the helper file's frontmatter; nothing of the prompt is left in it."""
    row = (TEMPLATES / "claude" / "agents" / f"{helper}.md.j2").read_text(encoding="utf-8")
    after = row.rstrip().rsplit("\n---", 1)[1]
    prose = re.sub(r"\{#.*?#\}|\{%.*?%\}|\{\{.*?\}\}", "", after, flags=re.S)
    assert not prose.strip(), after
    assert any(f"helper:{helper}" in p.homes for p in HELPER_PIECES), helper


def test_helper_skill_and_safety_pieces_are_authored_prose_or_generated_from_named_settings():
    """The authored rule, on every bundled helper, skill and safety piece."""
    for piece in instruction_pieces().all():
        if not (_helper_piece(piece) or piece.name.startswith("skill-") or piece.safety):
            continue
        if piece.kind == "authored":
            assert not piece.source.endswith(".j2"), piece.name
            text = (TEMPLATES / piece.source).read_text(encoding="utf-8")
            assert authored_text_problems(text) == [], piece.name
        else:
            assert piece.source.endswith(".j2"), piece.name
            assert piece.settings, f"{piece.name} names no setting it is computed from"


def test_shared_helper_text_is_one_piece_with_several_readers():
    pieces = instruction_pieces()
    shared = {
        "helper-handback": HANDBACK_HELPERS,
        "helper-handback-artifact-body": HANDBACK_HELPERS,
        "helper-handback-pictures": LOGBOOK_HELPERS,
        "helper-logbook-attachments-heading": LOGBOOK_HELPERS,
        "helper-logbook-attachments": LOGBOOK_HELPERS,
        "helper-logbook-attachments-view": LOGBOOK_HELPERS,
        "helper-logbook-attachments-hand-back": LOGBOOK_HELPERS,
        "helper-logbook-attachments-content": LOGBOOK_HELPERS,
        "helper-logbook-attachments-caption": LOGBOOK_HELPERS,
        "helper-graph-snapshot": ("facility-knowledge-graph", "channel-finder"),
        "helper-graph-terminology": ("facility-knowledge-graph", "channel-finder"),
    }
    for name, helpers in shared.items():
        piece = pieces.get(name)
        read_by = [r for r in piece.readers if r.home.startswith("helper:")]
        assert [r.reader for r in read_by] == [f"helper:{h}" for h in helpers], name
        assert all(r.home == r.reader and r.read == "always" for r in read_by), name
    # A helper's own text is no shared text: one reader, the helper in its own home.
    for piece in HELPER_PIECES:
        if piece.name not in shared:
            (reader,) = piece.readers
            assert reader.home == reader.reader, piece.name


def test_a_helper_reads_its_own_home_and_no_one_else_does():
    own = PieceReader("helper:channel-finder", "helper:channel-finder")
    with pytest.raises(ValueError, match="reads its own home, not claude-md"):
        _catalog(_piece(readers=(PieceReader("helper:channel-finder", "claude-md"),)))
    with pytest.raises(ValueError, match="is read by its helper, not by main"):
        _catalog(_piece(readers=(PieceReader("main", "helper:channel-finder"),)))
    with pytest.raises(ValueError, match="one home twice"):
        _catalog(_piece(readers=(own, own)))
    _catalog(_piece(readers=(own,)))


# ── Readers: who, where and when ─────────────────────────────────────────


def test_a_shared_part_keeps_each_readers_own_position():
    """The graph terminology stands before the schema snapshot in the graph
    helper and after it in the channel finder: one part, a position per reader."""
    pieces = instruction_pieces()
    part = pieces.get("helper-graph-terminology")
    assert part.kind == "authored" and len(part.readers) == 2
    graph, finder = (
        pieces.order(f"helper:{h}") for h in ("facility-knowledge-graph", "channel-finder")
    )
    assert graph.index(part.name) == graph.index("helper-facility-knowledge-graph-terminology") + 1
    assert graph.index(part.name) < graph.index("helper-graph-snapshot")
    assert finder.index(part.name) == finder.index("helper-channel-finder-graph-terminology") + 1
    assert finder.index("helper-graph-snapshot") < finder.index(part.name)


def test_a_shared_part_lists_each_reader_with_its_own_reading_time():
    """The logbook research rules are read by the logbook helpers when they
    start and by the main session when it opens the logbook-deep-research skill."""
    pieces = instruction_pieces()
    skill = "skill:logbook-deep-research"
    shared = (
        "helper-logbook-attachments",
        "helper-logbook-attachments-view",
        "helper-logbook-attachments-content",
        "helper-logbook-attachments-caption",
    )
    for name in shared:
        readers = {r.home: (r.reader, r.read) for r in pieces.get(name).readers}
        assert readers == {
            "helper:logbook-search": ("helper:logbook-search", "always"),
            "helper:logbook-deep-research": ("helper:logbook-deep-research", "always"),
            skill: ("main", "on-demand"),
        }, name
    order = pieces.order(skill)
    at = order.index("skill-logbook-deep-research-phase-2-search-pictures")
    assert order[at + 1 : at + 6] == (*shared, "skill-logbook-deep-research-phase-3-analyze")
    # The reply rule is the helpers' alone: the main session hands back to no one.
    assert skill not in pieces.get("helper-logbook-attachments-hand-back").homes


def test_a_part_with_one_reader_has_the_same_shape_with_one_entry():
    for piece in instruction_pieces().all():
        assert piece.readers and all(isinstance(r, PieceReader) for r in piece.readers), piece.name
        assert piece.homes == tuple(r.home for r in piece.readers)
        assert all(piece.reader(r.home) is r for r in piece.readers)
    assert instruction_pieces().get("safety").reader("output-style") is None


def test_a_reader_may_stand_after_a_piece_of_its_home_only():
    head = _piece(name="head")
    moved = PieceReader("everyone", "claude-md", after="head")
    last = _piece(name="last")
    pieces = _catalog(_piece(name="moved", readers=(moved,)), head, last)
    assert pieces.order("claude-md") == ("head", "moved", "last")
    assert home_orders(pieces.all()) == {"claude-md": ("head", "moved", "last")}
    with pytest.raises(
        ValueError, match="'moved'.*stands after 'ghost', which is not placed there"
    ):
        _catalog(
            _piece(name="moved", readers=(PieceReader("everyone", "claude-md", after="ghost"),))
        )
    with pytest.raises(ValueError, match="stands after itself"):
        _catalog(_piece(readers=(PieceReader("everyone", "claude-md", after="sample"),)))


def test_a_continuation_follows_its_head_in_every_home_it_is_read_in():
    finder = PieceReader("helper:channel-finder", "helper:channel-finder")
    main = PieceReader("main", "skill:diagnose", "on-demand", after="other")
    other = _piece(name="other", readers=piece_readers("main", "on-demand", ("skill:diagnose",)))
    head = _piece(name="head", readers=(finder, main))
    # A continuation read by fewer readers than its head still continues it.
    _catalog(other, head, _piece(name="more", readers=(finder,), continues="head"))
    with pytest.raises(ValueError, match="read elsewhere or by someone else"):
        _catalog(
            other,
            head,
            _piece(
                name="more",
                readers=(finder, PieceReader("main", "skill:diagnose", "always", after="head")),
                continues="head",
            ),
        )


def test_every_channel_finder_paradigm_has_its_own_pieces():
    assert set(CHANNEL_FINDER_MODES) == set(VALID_CHANNEL_FINDER_MODES)
    pieces = instruction_pieces()
    for mode in CHANNEL_FINDER_MODES:
        ctx = {"enabled_agents": {"channel-finder"}, "channel_finder_mode": mode}
        placed = {p.name for p in pieces.placed("helper:channel-finder", ctx)}
        own = {
            p.name
            for p in HELPER_PIECES
            if p.condition == f"channel-finder-{mode.replace('_', '-')}"
        }
        assert own and own <= placed, mode
        arms = {f"channel-finder-{m.replace('_', '-')}" for m in CHANNEL_FINDER_MODES if m != mode}
        others = {p.name for p in HELPER_PIECES if p.condition in arms}
        assert not placed & others, mode


def test_the_graph_snapshot_reaches_only_a_helper_that_queries_the_graph():
    pieces = instruction_pieces()
    both = {
        "enabled_agents": {"channel-finder", "facility-knowledge-graph"},
        "channel_finder_mode": "hierarchical",
    }
    snapshot = pieces.get("helper-graph-snapshot")
    for helper, expected in (("facility-knowledge-graph", True), ("channel-finder", False)):
        ctx = helper_context(both, helper)
        assert ctx[HELPER_NAME_KEY] == helper
        assert (snapshot in pieces.placed(f"helper:{helper}", ctx)) is expected, helper
    graph = helper_context({**both, "channel_finder_mode": "graph"}, "channel-finder")
    assert snapshot in pieces.placed("helper:channel-finder", graph)
    # The record asks with no helper composed: present while any reader is on.
    assert pieces.holds(snapshot, both)


def test_each_helper_hands_back_under_its_own_label():
    assert helper_context({}, "channel-finder")["handback_label"] == "Channels found"
    assert helper_context({}, "logbook-search")["handback_label"] == "Results"
    assert "handback_label" in PIECE_PLACEHOLDERS
    text = (TEMPLATES / instruction_pieces().get("helper-handback").source).read_text()
    assert "**{handback_label}** (artifact_id: <id>)" in text


def test_the_pictures_slot_follows_the_attachment_view():
    pieces = instruction_pieces()
    slot = pieces.get("helper-handback-pictures")
    on = {"enabled_agents": {"logbook-search"}, "ariel_attachment_view": True}
    assert slot in pieces.placed("helper:logbook-search", on)
    assert slot not in pieces.placed(
        "helper:logbook-search", {**on, "ariel_attachment_view": False}
    )
    order = [p.name for p in pieces.placed("helper:logbook-search", on)]
    assert order.index("helper-handback") < order.index("helper-handback-pictures")
    assert order.index("helper-handback-pictures") < order.index("helper-handback-artifact-body")


# ── Skill pieces ─────────────────────────────────────────────────────────

#: Every bundled skill row that writes a SKILL.md, by skill name.
SKILL_ROWS = {
    a.canonical_name.split("/", 1)[1]: a.template_path
    for a in BuildArtifactCatalog.default().all_artifacts()
    if a.canonical_name.startswith("skills/") and a.output_path.endswith("/SKILL.md")
}
SKILL_SECTIONS = [p for p in instruction_pieces().all() if _skill_section(p)]


@pytest.mark.parametrize("skill", sorted(SKILL_ROWS))
def test_each_skill_is_one_authored_row_or_a_frontmatter_row_with_section_pieces(skill):
    """A plain skill row is its one authored piece; a templated row keeps only
    the frontmatter and its gate, and its text is section pieces."""
    source = SKILL_ROWS[skill]
    pieces = instruction_pieces()
    placed = [pieces.get(name) for name in pieces.order(f"skill:{skill}")]
    assert placed, skill
    if not source.endswith(".j2"):
        assert [p.source for p in placed] == [source], skill
        assert placed[0].kind == "authored", skill
        return
    row = (TEMPLATES / source).read_text(encoding="utf-8")
    after = row.rstrip().rsplit("\n---", 1)[1]
    prose = re.sub(r"\{#.*?#\}|\{%.*?%\}|\{\{.*?\}\}", "", after, flags=re.S)
    assert not prose.strip(), after
    # Text the skill shares with a helper is the helper's piece, read here as well.
    assert all(_skill_section(p) or len(p.readers) > 1 for p in placed), skill
    assert placed[0].name == f"skill-{skill}", "the opening piece keeps the skill's name"


def test_skill_section_pieces_are_on_demand_main_text_with_one_skill_home():
    sources = [p.source for p in SKILL_SECTIONS]
    assert len(sources) == len(set(sources)), "a skill source is placed twice"
    for piece in SKILL_SECTIONS:
        assert (TEMPLATES / piece.source).is_file(), piece.source
        assert piece.owner == "osprey", piece.name
        (reader,) = piece.readers
        assert (reader.reader, reader.read) == ("main", "on-demand"), piece.name
        assert reader.home.startswith("skill:"), piece.name
        assert piece.description, piece.name
        text = (TEMPLATES / piece.source).read_text(encoding="utf-8")
        assert not text.startswith("---"), (
            f"{piece.name} would lose its opening to the frontmatter strip"
        )
        assert not text.endswith("\n\n"), f"{piece.name} ends in a blank line"
