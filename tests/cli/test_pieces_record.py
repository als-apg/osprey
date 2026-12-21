"""The pieces record: every instruction piece of a render, as the page reads it.

One row per catalog piece, then per deployment and person piece, in order.
``present`` says whether the piece is placed for the login; ``body`` is the
text the login's assistant is given (filled, display only); ``source`` is the
authored text without frontmatter and with placeholders unfilled, and
``source_hash`` its base fact. A deployment copy of a bundled piece replaces
the body, carries ``based_on``, and is ``drifted`` when that differs from the
bundled source's base fact. Same inputs give the same bytes.
"""

from __future__ import annotations

import json

import pytest
from jinja2 import DictLoader, Environment, FunctionLoader

from osprey.agent_runner.build_artifacts.catalog import (
    InstructionPiece,
    InstructionPieceCatalog,
    instruction_pieces,
    piece_readers,
)
from osprey.cli.build_persistence import (
    PIECES_RECORD_FILENAME,
    PIECES_RECORD_SCHEMA,
    PieceText,
    pieces_record,
    write_pieces_record,
)
from osprey.cli.templates.claude_code import base_fact, piece_form

FACILITY_SRC = "---\nsummary: bundled\n---\n\nYou work at {facility_name}.\n"
SAFETY_SRC = "Never write without approval.\n"
GEN_SRC = "{% if 'controls' in enabled_servers %}Controls are on.{% endif %}\n"
HELPER_SRC = "Find channels for {{ facility_name }}.\n"

TEMPLATES = {
    "claude_code/claude/rules/facility.md": FACILITY_SRC,
    "claude_code/claude/rules/safety.md": SAFETY_SRC,
    "claude_code/claude/rules/controls.md.j2": GEN_SRC,
    "claude_code/claude/agents/finder.md.j2": HELPER_SRC,
}
ENV = Environment(loader=DictLoader(TEMPLATES), keep_trailing_newline=True)

CONTROL = {
    "facility_name": "Example Research Facility",
    "enabled_servers": {"controls"},
    "enabled_agents": [],
}
LOGBOOK = {
    "facility_name": "Example Research Facility",
    "enabled_servers": {"ariel"},
    "enabled_agents": [],
}


def _piece(name, source, *, kind="authored", condition=None, **kw) -> InstructionPiece:
    fields = {
        "audience": "everyone",
        "read": "always",
        "homes": ("claude-md",),
        "description": f"The {name} piece.",
    }
    fields.update(kw)
    fields["readers"] = piece_readers(
        fields.pop("audience"), fields.pop("read"), fields.pop("homes")
    )
    return InstructionPiece(name=name, kind=kind, condition=condition, source=source, **fields)


CATALOG = InstructionPieceCatalog(
    [
        _piece("facility", "claude/rules/facility.md"),
        _piece("safety", "claude/rules/safety.md", safety=True),
        _piece(
            "controls",
            "claude/rules/controls.md.j2",
            kind="generated",
            condition="control-login",
            settings=("enabled_servers",),
        ),
        _piece(
            "helper-finder",
            "claude/agents/finder.md.j2",
            kind="generated",
            audience="helper:channel-finder",
            homes=("helper:channel-finder",),
            condition="channel-finder-helper",
        ),
    ],
    helpers=("channel-finder",),
    skills=(),
)


def _rows(record) -> dict[str, dict]:
    return {row["name"]: row for row in record["pieces"]}


def _record(ctx=CONTROL, **kw):
    return pieces_record(ENV, ctx, catalog=CATALOG, **kw)


# ---------------------------------------------------------------------------
# Rows and fields
# ---------------------------------------------------------------------------


def test_every_catalog_piece_has_a_row_in_catalog_order():
    record = _record()
    assert record["schema"] == PIECES_RECORD_SCHEMA
    assert [r["name"] for r in record["pieces"]] == list(CATALOG.names())


def test_row_carries_every_architecture_field():
    row = _rows(_record())["safety"]
    for key in (
        "name",
        "readers",
        "kind",
        "safety",
        "description",
        "owner",
        "target",
        "present",
        "body",
        "source",
        "source_hash",
        "based_on",
        "drifted",
    ):
        assert key in row, key
    assert row["safety"] is True
    assert row["owner"] == "osprey"
    assert row["readers"] == [
        {
            "reader": "everyone",
            "home": "claude-md",
            "position": 1,
            "read": "always",
            "installed": None,
        }
    ]


def test_authored_source_is_unfilled_without_frontmatter_and_body_is_filled():
    row = _rows(_record())["facility"]
    assert row["source"] == "You work at {facility_name}.\n"
    assert row["body"] == "You work at Example Research Facility.\n"
    assert row["source_hash"] == base_fact(FACILITY_SRC)
    assert row["source_hash"] == base_fact(row["source"])


def test_authored_bundled_piece_targets_its_deployment_slot():
    row = _rows(_record())["facility"]
    assert row["target"] == "agent/rules/facility.md"
    assert row["based_on"] is None
    assert row["drifted"] is False


def test_generated_piece_has_body_but_no_source_or_target():
    row = _rows(_record())["controls"]
    assert row["kind"] == "generated"
    assert row["body"] == "Controls are on.\n"
    assert row["source"] is None
    assert row["source_hash"] is None
    assert row["target"] is None
    assert row["settings"] == ["enabled_servers"]


# ---------------------------------------------------------------------------
# present
# ---------------------------------------------------------------------------


def test_present_follows_the_condition_and_absent_piece_has_no_body():
    rows = _rows(_record(LOGBOOK))
    assert rows["controls"]["present"] is False
    assert rows["controls"]["body"] == ""
    assert rows["facility"]["present"] is True
    assert rows["helper-finder"]["present"] is False


def test_helper_piece_present_when_its_helper_is_on():
    ctx = {**CONTROL, "enabled_agents": ["channel-finder"]}
    row = _rows(_record(ctx))["helper-finder"]
    assert row["present"] is True
    assert row["body"] == "Find channels for Example Research Facility.\n"


def test_absent_authored_piece_still_shows_its_source():
    piece = _piece("logbook-only", "claude/rules/safety.md", condition="logbook-login")
    cat = InstructionPieceCatalog([piece], helpers=(), skills=())
    row = pieces_record(ENV, CONTROL, catalog=cat)["pieces"][0]
    assert row["present"] is False
    assert row["body"] == ""
    assert row["source"] == SAFETY_SRC
    assert row["source_hash"] == base_fact(SAFETY_SRC)


# ---------------------------------------------------------------------------
# Deployment copies and new pieces
# ---------------------------------------------------------------------------


def test_deployment_copy_replaces_body_and_carries_based_on():
    bundled = base_fact(FACILITY_SRC)
    copy = piece_form("We are {facility_name}, a light source.\n", bundled)
    texts = {"facility": PieceText(copy, "agent/rules/facility.md")}
    row = _rows(_record(texts=texts))["facility"]
    assert row["source"] == "We are {facility_name}, a light source.\n"
    assert row["body"] == "We are Example Research Facility, a light source.\n"
    assert row["source_hash"] == base_fact(copy)
    assert row["based_on"] == bundled
    assert row["drifted"] is False
    # The copy inherits every row field of the bundled piece.
    assert row["owner"] == "osprey"
    assert [r["home"] for r in row["readers"]] == ["claude-md"]


def test_copy_taken_from_another_bundled_source_is_drifted():
    copy = piece_form("Old words.\n", "0" * 64)
    texts = {"facility": PieceText(copy, "agent/rules/facility.md")}
    row = _rows(_record(texts=texts))["facility"]
    assert row["based_on"] == "0" * 64
    assert row["drifted"] is True


def test_copy_without_based_on_is_not_drifted():
    texts = {"safety": PieceText("Our own safety words.\n", "agent/rules/safety.md")}
    row = _rows(_record(texts=texts))["safety"]
    assert row["based_on"] is None
    assert row["drifted"] is False
    assert row["source"] == "Our own safety words.\n"


def test_deployment_and_person_pieces_follow_the_catalog():
    ops = _piece("facility-ops", "agent/rules/facility-ops.md", owner="deployment")
    person = _piece(
        "person-alice",
        "agent/context/alice/extra.md",
        owner="person:alice",
        audience="main",
    )
    texts = {
        "facility-ops": PieceText(
            "---\naudience: everyone\n---\n\nOps at {facility_name}.\n",
            "agent/rules/facility-ops.md",
        ),
        "person-alice": PieceText("Alice likes plots.\n", "agent/context/alice/extra.md"),
    }
    record = _record(extra_pieces=(ops, person), texts=texts)
    names = [r["name"] for r in record["pieces"]]
    assert names == [*CATALOG.names(), "facility-ops", "person-alice"]
    rows = _rows(record)
    assert rows["facility-ops"]["owner"] == "deployment"
    assert rows["facility-ops"]["target"] == "agent/rules/facility-ops.md"
    assert rows["facility-ops"]["source"] == "Ops at {facility_name}.\n"
    assert rows["facility-ops"]["body"] == "Ops at Example Research Facility.\n"
    assert rows["facility-ops"]["based_on"] is None
    assert rows["facility-ops"]["drifted"] is False
    assert rows["person-alice"]["owner"] == "person:alice"
    assert rows["person-alice"]["target"] == "agent/context/alice/extra.md"
    assert rows["person-alice"]["present"] is True


def test_a_person_row_keeps_metadata_only_the_text_stays_in_its_file():
    """The record is read by every login of the render; a person's text is not copied into it."""
    person = _piece(
        "person-alice", "agent/context/alice/extra.md", owner="person:alice", audience="main"
    )
    text = PieceText("Alice likes plots.\n", "agent/context/alice/extra.md")
    record = _record(extra_pieces=(person,), texts={"person-alice": text})
    row = _rows(record)["person-alice"]

    assert "Alice likes plots" not in json.dumps(record)
    assert (row["body"], row["source"], row["description"]) == ("", None, "")
    assert row["source_hash"] == base_fact("Alice likes plots.\n")
    assert (row["present"], row["shown"]) == (True, "text")


def test_extra_piece_without_text_is_refused():
    ops = _piece("facility-ops", "agent/rules/facility-ops.md", owner="deployment")
    with pytest.raises(ValueError, match="facility-ops"):
        _record(extra_pieces=(ops,))


def test_extra_piece_sharing_a_catalog_name_is_refused():
    dup = _piece("safety", "agent/rules/safety.md", owner="deployment")
    with pytest.raises(ValueError, match="safety"):
        _record(extra_pieces=(dup,), texts={"safety": PieceText("x\n", "agent/rules/safety.md")})


def test_text_for_a_generated_piece_is_refused():
    texts = {"controls": PieceText("Mine.\n", "agent/rules/controls.md")}
    with pytest.raises(ValueError, match="controls"):
        _record(texts=texts)


def test_text_naming_no_piece_is_refused():
    with pytest.raises(ValueError, match="ghost"):
        _record(texts={"ghost": PieceText("Boo.\n", "agent/rules/ghost.md")})


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------


def test_write_puts_the_record_at_the_render_root(tmp_path):
    record = _record()
    path = write_pieces_record(tmp_path, record)
    assert path == tmp_path / PIECES_RECORD_FILENAME
    assert json.loads(path.read_text(encoding="utf-8")) == record


def test_same_inputs_give_the_same_bytes(tmp_path):
    a = write_pieces_record(tmp_path / "a", _record()).read_bytes()
    b = write_pieces_record(tmp_path / "b", _record()).read_bytes()
    assert a == b
    assert a.endswith(b"\n")


# ---------------------------------------------------------------------------
# The bundled catalog
# ---------------------------------------------------------------------------


def test_bundled_catalog_gets_one_row_per_piece():
    """Every bundled piece gets a row, present exactly where its condition holds."""
    env = Environment(loader=FunctionLoader(lambda name: f"text of {name}\n"))
    catalog = instruction_pieces()
    ctx = {
        "facility_name": "Example Research Facility",
        "enabled_servers": ["controls"],
        "enabled_agents": [],
    }
    rows = _rows(pieces_record(env, ctx, catalog=catalog))
    assert list(rows) == list(catalog.names())
    for piece in catalog.all():
        row = rows[piece.name]
        assert row["present"] is catalog.holds(piece, ctx)
        assert (row["body"] != "") is row["present"]


@pytest.mark.parametrize("digest", ["0" * 64, "1e" + "2" * 62])
def test_based_on_is_read_as_the_digest_it_spells(digest):
    """A hex digest that looks like a number is still that digest, byte for byte."""
    texts = {"facility": PieceText(piece_form("Words.\n", digest), "agent/rules/facility.md")}
    assert _rows(_record(texts=texts))["facility"]["based_on"] == digest


# ---------------------------------------------------------------------------
# What the screens need, so the page derives nothing
# ---------------------------------------------------------------------------

#: Words the record must never carry: Claude Code's own names for its files.
CLAUDE_CODE_NAMES = ("CLAUDE.md", "claude-md", ".claude", "SKILL.md", "subagent", "Claude Code")


def _words():
    from osprey.settings_changes.line_words import assistant_words

    return assistant_words()


def test_shown_kind_is_text_settings_or_absent():
    rows = _rows(_record())
    assert rows["safety"]["shown"] == "text"
    assert rows["controls"]["shown"] == "settings"
    assert rows["helper-finder"]["shown"] == "absent"
    assert rows["safety"]["absent"] is None
    assert rows["controls"]["absent"] is None


def test_condition_in_plain_words_and_absence_reason():
    words = _words()["conditions"]
    rows = _rows(_record(LOGBOOK))
    controls = rows["controls"]
    assert controls["shown"] == "absent"
    assert controls["only_with"] == words["control-login"]["only_with"]
    assert controls["absent"] == words["control-login"]["absent"]
    assert rows["safety"]["only_with"] is None
    present = _rows(_record())["controls"]
    assert present["only_with"] == words["control-login"]["only_with"]
    assert present["absent"] is None


def test_present_piece_with_no_text_carries_the_no_text_reason():
    cat = InstructionPieceCatalog(
        [
            _piece(
                "controls",
                "claude/rules/controls.md.j2",
                kind="generated",
                settings=("enabled_servers",),
            )
        ],
        helpers=(),
        skills=(),
    )
    row = pieces_record(ENV, LOGBOOK, catalog=cat)["pieces"][0]
    assert row["present"] is True
    assert row["shown"] == "absent"
    assert row["absent"] == _words()["no_text"]


def test_settings_are_named_in_plain_words():
    row = _rows(_record())["controls"]
    assert row["settings"] == ["enabled_servers"]
    assert row["settings_words"] == [_words()["settings"]["enabled_servers"]]


def test_unworded_setting_is_refused():
    cat = InstructionPieceCatalog(
        [_piece("facility", "claude/rules/facility.md", settings=("no_such_setting",))],
        helpers=(),
        skills=(),
    )
    with pytest.raises(ValueError, match="no plain words"):
        pieces_record(ENV, CONTROL, catalog=cat)


def test_skill_reader_says_whether_the_skill_is_installed():
    cat = InstructionPieceCatalog(
        [
            _piece(
                "facility",
                "claude/rules/facility.md",
                audience="main",
                read="on-demand",
                homes=("skill:pyaml-tools",),
            ),
            _piece("safety", "claude/rules/safety.md"),
        ],
        helpers=(),
        skills=("pyaml-tools",),
    )
    on = _rows(pieces_record(ENV, CONTROL, catalog=cat, skills=["pyaml-tools"]))
    off = _rows(pieces_record(ENV, CONTROL, catalog=cat, skills=[]))
    unknown = _rows(pieces_record(ENV, CONTROL, catalog=cat))
    assert on["facility"]["readers"][0]["installed"] is True
    assert off["facility"]["readers"][0]["installed"] is False
    assert unknown["facility"]["readers"][0]["installed"] is None
    assert on["safety"]["readers"][0]["installed"] is None


def test_base_replaced_by_the_deployment_is_owned_by_the_deployment():
    templates = {**TEMPLATES, "claude_code/claude/rules/base.md": "# Base\n\nShared.\n"}
    env = Environment(loader=DictLoader(templates), keep_trailing_newline=True)
    cat = InstructionPieceCatalog(
        [_piece("web-terminal-base", "claude/rules/base.md")], helpers=(), skills=()
    )
    bundled = pieces_record(env, CONTROL, catalog=cat)["pieces"][0]
    assert bundled["owner"] == "osprey"
    texts = {"web-terminal-base": PieceText("# Base\n\nOurs.\n", "agent/context/base.md")}
    replaced = pieces_record(env, CONTROL, catalog=cat, texts=texts)["pieces"][0]
    assert replaced["owner"] == "deployment"


def test_part_without_a_heading_gets_a_plain_title():
    templates = {**TEMPLATES, "claude_code/claude/rules/headed.md": "# Headed\n\nText.\n"}
    env = Environment(loader=DictLoader(templates), keep_trailing_newline=True)
    cat = InstructionPieceCatalog(
        [
            _piece("identity", "claude/rules/safety.md"),
            _piece("headed", "claude/rules/headed.md"),
            _piece(
                "controls",
                "claude/rules/controls.md.j2",
                kind="generated",
                settings=("enabled_servers",),
            ),
        ],
        helpers=(),
        skills=(),
    )
    person = _piece("person-alice", "agent/context/alice/extra.md", owner="person:alice")
    texts = {"person-alice": PieceText("Alice likes plots.\n", "agent/context/alice/extra.md")}
    rows = _rows(pieces_record(env, CONTROL, catalog=cat, extra_pieces=(person,), texts=texts))
    assert rows["identity"]["title"] == _words()["titles"]["identity"]
    assert rows["headed"]["title"] is None
    assert rows["controls"]["title"] == "The controls piece."
    assert rows["person-alice"]["title"] == _words()["person_title"]


def test_a_heading_after_template_statements_is_the_part_s_own():
    from osprey.cli.build_persistence import has_own_heading

    assert has_own_heading("{% if x %}\n## Tools\n{% endif %}\n")
    assert has_own_heading("\n\n# Title\n")
    assert not has_own_heading("{# note #}\nPlain text.\n")
    assert not has_own_heading("- a list item\n")


def test_every_bundled_condition_and_setting_has_plain_words():
    from osprey.agent_runner.build_artifacts.catalog import PREDICATES

    words = _words()
    assert set(words["conditions"]) == set(PREDICATES)
    for name, entry in words["conditions"].items():
        assert entry["only_with"] and entry["absent"], name
    settings = {s for p in instruction_pieces().all() for s in p.settings}
    assert settings <= set(words["settings"])


def test_bundled_titles_are_exactly_the_parts_without_a_heading():
    from pathlib import Path

    import osprey.templates
    from osprey.cli.build_persistence import has_own_heading
    from osprey.cli.templates.claude_code import _FRONTMATTER

    root = Path(osprey.templates.__file__).parent / "claude_code"
    headless = {
        p.name
        for p in instruction_pieces().all()
        if not has_own_heading(_FRONTMATTER.sub("", (root / p.source).read_text(), count=1))
    }
    assert set(_words()["titles"]) == headless


def test_record_words_name_no_claude_code_name():
    words = _words()
    texts = [words["no_text"], words["person_title"], *words["titles"].values()]
    for entry in words["conditions"].values():
        texts += [entry["only_with"], entry["absent"]]
    texts += list(words["settings"].values())
    for text in texts:
        assert not any(n.lower() in text.lower() for n in CLAUDE_CODE_NAMES), text


def test_bundled_record_carries_display_facts_for_every_row():
    env = Environment(loader=FunctionLoader(lambda name: f"text of {name}\n"))
    ctx = {
        "facility_name": "Example Research Facility",
        "enabled_servers": ["controls"],
        "enabled_agents": [],
    }
    for row in pieces_record(env, ctx, catalog=instruction_pieces(), skills=[])["pieces"]:
        assert row["shown"] in ("text", "settings", "absent"), row["name"]
        assert (row["shown"] == "absent") is (row["absent"] is not None), row["name"]
        if row["shown"] == "settings":
            assert row["settings_words"], row["name"]
        for reader in row["readers"]:
            assert (reader["installed"] is not None) is reader["home"].startswith("skill:")
