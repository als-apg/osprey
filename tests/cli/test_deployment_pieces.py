"""Deployment pieces: the files in ``agent/rules/`` as instruction pieces.

A file named for a bundled authored piece (or a bundled rule) replaces that
piece's body only: the row keeps audience, read, condition, homes and safety,
so the text lands where, when and for whom the bundled one did. Its
frontmatter carries only ``based_on``. Any other name adds a piece of the
deployment's own, whose frontmatter may set ``audience``, ``read``,
``description`` and ``logins`` (defaults everyone, always, the first line,
every login). Empty bodies, ``person-`` names, copies of computed pieces and
Jinja delimiters are refused with the fix. The build reports every copy whose
``based_on`` is not the installed source's base fact.
"""

from __future__ import annotations

import pytest
from jinja2 import DictLoader, Environment

from osprey.agent_runner.build_artifacts.catalog import (
    InstructionPiece,
    InstructionPieceCatalog,
    instruction_pieces,
    piece_readers,
)
from osprey.cli import profile_conventions
from osprey.cli.build_persistence import (
    FACILITY_RULE_NAME,
    FACILITY_RULE_RELPATH,
    pieces_record,
)
from osprey.cli.profile_conventions import (
    deployment_piece_drift_line,
    deployment_piece_problems,
    load_deployment_pieces,
    validate_convention_sources,
)
from osprey.cli.templates.claude_code import base_fact, bundled_base_fact, piece_form
from osprey_connectors.errors import BuildProfileError

SOURCES = {
    "claude/rules/identity.md": "You are the assistant of {facility_name}.\n",
    "claude/rules/safety.md": "Never write without approval.\n",
    "claude/rules/controls-core.md": "Use osprey.runtime for hardware.\n",
    "claude/skills/measure/body.md": "Measure with care.\n",
    "claude/roster.md.j2": "{% for a in enabled_agents %}{{ a }}\n{% endfor %}",
}
ENV = Environment(
    loader=DictLoader({f"claude_code/{k}": v for k, v in SOURCES.items()}),
    keep_trailing_newline=True,
)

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
        _piece("identity", "claude/rules/identity.md", audience="main"),
        _piece("safety", "claude/rules/safety.md", safety=True),
        _piece(
            "controls-core",
            "claude/rules/controls-core.md",
            audience="main",
            condition="control-login",
            safety=True,
        ),
        _piece(
            "measure",
            "claude/skills/measure/body.md",
            audience="main",
            read="on-demand",
            homes=("skill:measure",),
        ),
        _piece(
            "roster",
            "claude/roster.md.j2",
            kind="generated",
            audience="main",
            settings=("enabled_agents",),
        ),
    ],
    helpers=(),
    skills=("measure",),
)


def _fact(piece: InstructionPiece) -> str:
    return base_fact(SOURCES[piece.source])


def _write(profile, name, text):
    rules = profile / "agent" / "rules"
    rules.mkdir(parents=True, exist_ok=True)
    (rules / f"{name}.md").write_text(text, encoding="utf-8")


def _load(profile, **kw):
    return load_deployment_pieces(profile, catalog=CATALOG, **kw)


def _record(pieces, ctx=CONTROL):
    return pieces_record(ENV, ctx, **pieces.record_arguments())


def _rows(pieces, ctx=CONTROL):
    return {row["name"]: row for row in _record(pieces, ctx)["pieces"]}


def _problems(profile) -> str:
    with pytest.raises(BuildProfileError) as excinfo:
        _load(profile)
    return str(excinfo.value)


# ---------------------------------------------------------------------------
# A same-name copy replaces the body only
# ---------------------------------------------------------------------------

PLACEMENT_FIELDS = ("readers", "condition", "safety", "owner")


@pytest.mark.parametrize(
    ("name", "ctx"),
    [
        pytest.param("identity", CONTROL, id="main"),
        pytest.param("measure", CONTROL, id="on-demand"),
        pytest.param("controls-core", CONTROL, id="conditioned-holds"),
        pytest.param("controls-core", LOGBOOK, id="conditioned-fails"),
        pytest.param("safety", CONTROL, id="safety"),
    ],
)
def test_a_copy_replaces_the_body_and_keeps_the_placement(tmp_path, name, ctx):
    bundled_rows = _rows(load_deployment_pieces(tmp_path, catalog=CATALOG), ctx)
    based_on = _fact(CATALOG.get(name))
    _write(tmp_path, name, piece_form("The deployment's own words.\n", based_on))

    pieces = _load(tmp_path)
    row = _rows(pieces, ctx)[name]
    bundled = bundled_rows[name]

    for field in PLACEMENT_FIELDS:
        assert row[field] == bundled[field], field
    assert row["present"] == bundled["present"]
    assert row["body"] == ("The deployment's own words.\n" if bundled["present"] else "")
    assert row["source"] == "The deployment's own words.\n"
    assert row["target"] == f"agent/rules/{name}.md"
    assert row["based_on"] == based_on
    assert row["drifted"] is False
    assert pieces.extra_pieces == ()


def test_a_copy_fills_the_placeholders_of_the_bundled_piece(tmp_path):
    _write(tmp_path, "identity", "You serve {facility_name} operators.\n")

    row = _rows(_load(tmp_path))["identity"]

    assert row["body"] == "You serve Example Research Facility operators.\n"
    assert row["source"] == "You serve {facility_name} operators.\n"
    assert row["based_on"] is None


def test_a_copy_keeps_no_frontmatter_but_based_on(tmp_path):
    _write(tmp_path, "safety", "---\nbased_on: abc\naudience: main\nread: on-demand\n---\n\nX.\n")

    message = _problems(tmp_path)

    assert "agent/rules/safety.md" in message
    assert "audience, read" in message
    assert "only based_on" in message


def test_a_copy_from_before_based_on_is_sent_to_revalidate(tmp_path):
    """A copy with no ``based_on`` is the form older releases wrote: the refusal names the command that rewrites it."""
    _write(tmp_path, "safety", "---\nsummary: S\ndescription: D\n---\n\nX.\n")

    message = _problems(tmp_path)

    assert "it sets description, summary" in message
    assert "osprey init --revalidate" in message


def test_a_copy_with_based_on_and_more_is_not_sent_to_revalidate(tmp_path):
    """Revalidate leaves a copy that states ``based_on`` alone, so the refusal does not name it."""
    _write(tmp_path, "safety", "---\nbased_on: abc\naudience: main\n---\n\nX.\n")

    assert "--revalidate" not in _problems(tmp_path)


def test_a_computed_piece_cannot_be_replaced(tmp_path):
    _write(tmp_path, "roster", "My own roster.\n")

    message = _problems(tmp_path)

    assert "agent/rules/roster.md" in message
    assert "computes from settings" in message
    assert "enabled_agents" in message


# ---------------------------------------------------------------------------
# A new name adds a piece of the deployment's own
# ---------------------------------------------------------------------------


def test_a_new_piece_takes_the_defaults(tmp_path):
    _write(tmp_path, "beamline-notes", "# Beamline notes\n\nBL 7 is closed on Mondays.\n")

    pieces = _load(tmp_path)
    (piece,) = pieces.extra_pieces

    assert piece.name == "beamline-notes"
    assert piece.readers == piece_readers("everyone", "always", ("claude-md",))
    assert piece.kind == "authored"
    assert piece.condition is None
    assert piece.homes == ("claude-md",)
    assert piece.description == "Beamline notes"
    assert piece.owner == "deployment"
    assert piece.safety is False
    for ctx in (CONTROL, LOGBOOK):
        row = _rows(pieces, ctx)["beamline-notes"]
        assert row["present"] is True
        assert row["body"] == "# Beamline notes\n\nBL 7 is closed on Mondays.\n"
        assert row["target"] == "agent/rules/beamline-notes.md"


def test_a_new_piece_sets_its_audience_read_description_and_logins(tmp_path):
    _write(
        tmp_path,
        "shift-handover",
        "---\naudience: main\nread: on-demand\ndescription: How to hand over a shift.\n"
        "logins:\n  - operator\n---\n\nWrite the handover.\n",
    )

    (piece,) = _load(tmp_path, login="operator").extra_pieces

    assert piece.readers == piece_readers("main", "on-demand", ("skill:shift-handover",))
    assert piece.description == "How to hand over a shift."
    assert _load(tmp_path, login="guest").extra_pieces == ()
    assert len(_load(tmp_path).extra_pieces) == 1


@pytest.mark.parametrize(
    ("frontmatter", "expected"),
    [
        ("audience: helpers\n", "audience 'helpers'"),
        ("read: sometimes\n", "read 'sometimes'"),
        ("read: on-demand\n", "only for audience main"),
        ("logins: operator\n", "logins must be a non-empty list"),
        ("logins: []\n", "logins must be a non-empty list"),
        ("based_on: abc\n", "belongs only on a copy of an OSPREY piece"),
        ("paths: '*.py'\n", "it also sets paths"),
    ],
)
def test_a_new_piece_refuses_bad_frontmatter(tmp_path, frontmatter, expected):
    _write(tmp_path, "notes", f"---\n{frontmatter}---\n\nText.\n")

    message = _problems(tmp_path)

    assert "agent/rules/notes.md" in message
    assert expected in message


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["identity", "notes"])
@pytest.mark.parametrize("text", ["", "\n  \n", "---\nbased_on: abc\n---\n\n"])
def test_an_empty_body_is_refused(tmp_path, name, text):
    _write(tmp_path, name, text)

    message = _problems(tmp_path)

    assert f"agent/rules/{name}.md has no text" in message
    assert "delete the file" in message


def test_person_names_are_reserved(tmp_path):
    _write(tmp_path, "person-alice", "Alice's notes.\n")

    message = _problems(tmp_path)

    assert "reserved for per-user text" in message
    assert "agent/context/<user>/extra.md" in message


def test_jinja_delimiters_are_refused(tmp_path):
    _write(tmp_path, "notes", "Hello {{ facility_name }}.\n")

    assert "Jinja delimiter" in _problems(tmp_path)


def test_a_body_with_no_line_of_text_needs_a_description(tmp_path):
    _write(tmp_path, "notes", "###\n\n#\n")

    assert "set description" in _problems(tmp_path)


def test_a_heading_line_gives_the_default_description(tmp_path):
    _write(tmp_path, "notes", "#\n## Beam notes\n\nText.\n")

    (piece,) = _load(tmp_path).extra_pieces
    assert piece.description == "Beam notes"


def test_a_piece_in_a_subdirectory_is_refused(tmp_path):
    nested = tmp_path / "agent" / "rules" / "sub"
    nested.mkdir(parents=True)
    (nested / "notes.md").write_text("Text.\n", encoding="utf-8")

    message = _problems(tmp_path)

    assert "agent/rules/sub/notes.md is in a subdirectory" in message
    assert "Move it to agent/rules/notes.md" in message


@pytest.mark.parametrize("name", ["Beam_Notes", "beam notes", "notes-"])
def test_a_name_that_is_not_kebab_case_is_refused(tmp_path, name):
    _write(tmp_path, name, "Text.\n")

    message = _problems(tmp_path)

    assert f"{name!r} is not a piece name" in message
    assert "Rename the file" in message


@pytest.mark.parametrize("name", ["identity", "notes"])
@pytest.mark.parametrize("block", ["audience: [main\n", "- a list\n", "just text\n"])
def test_frontmatter_that_is_not_a_mapping_is_refused(tmp_path, name, block):
    _write(tmp_path, name, f"---\n{block}---\n\nText.\n")

    message = _problems(tmp_path)

    assert f"agent/rules/{name}.md: its frontmatter is not a YAML mapping" in message


def test_bundled_rules_are_replaceable_only_while_they_are_generated():
    # A copy of a bundled whole rule replaces its body although the rule is
    # still a generated piece. Once no rule under claude/rules/ is generated,
    # the rule pieces are authored and that allowance has no reason left:
    # remove _BUNDLED_RULE_SOURCE from profile_conventions and this test.
    rules = [
        piece
        for piece in instruction_pieces().all()
        if piece.source.startswith(profile_conventions._BUNDLED_RULE_SOURCE)
    ]

    assert any(piece.kind == "generated" for piece in rules)


def test_every_refusal_is_reported_at_once(tmp_path):
    _write(tmp_path, "person-bob", "Bob.\n")
    _write(tmp_path, "roster", "Mine.\n")
    _write(tmp_path, "notes", "")

    assert "(3 problem(s))" in _problems(tmp_path)


def test_validation_refuses_what_the_load_refuses(tmp_path):
    _write(tmp_path, "notes", "")

    assert deployment_piece_problems(tmp_path, catalog=CATALOG)
    with pytest.raises(BuildProfileError, match="agent/rules/notes.md has no text"):
        validate_convention_sources(tmp_path)


def test_the_seeded_facility_copy_is_a_valid_piece(tmp_path):
    """``osprey init`` writes the facility description in piece form; it loads, not stale."""
    piece = instruction_pieces().get(FACILITY_RULE_NAME)
    copy = tmp_path / FACILITY_RULE_RELPATH
    copy.parent.mkdir(parents=True)
    copy.write_text(piece_form("# Facility\n\nOur ring.\n", bundled_base_fact(piece)))

    validate_convention_sources(tmp_path)
    pieces = load_deployment_pieces(tmp_path)

    assert FACILITY_RULE_NAME in pieces.texts
    assert pieces.catalog.get(FACILITY_RULE_NAME).homes == piece.homes


# ---------------------------------------------------------------------------
# Drift report
# ---------------------------------------------------------------------------


def test_a_stale_copy_is_in_the_drift_report(tmp_path):
    stale = base_fact("An older OSPREY text.\n")
    _write(tmp_path, "safety", piece_form("Our safety words.\n", stale))
    _write(tmp_path, "identity", piece_form("Ours.\n", _fact(CATALOG.get("identity"))))

    record = _record(_load(tmp_path))
    line = deployment_piece_drift_line(record)

    assert [row["target"] for row in record["pieces"] if row["drifted"]] == [
        "agent/rules/safety.md"
    ]
    assert line is not None
    assert "agent/rules/safety.md" in line
    assert "agent/rules/identity.md" not in line
    assert "older OSPREY text" in line
    assert "update based_on" in line


def test_no_drift_line_when_every_copy_is_current(tmp_path):
    _write(tmp_path, "safety", piece_form("Ours.\n", _fact(CATALOG.get("safety"))))
    _write(tmp_path, "notes", "A piece of our own.\n")

    assert deployment_piece_drift_line(_record(_load(tmp_path))) is None


def test_the_drift_line_counts_the_stale_copies():
    rows = [
        {"target": "agent/rules/a.md", "drifted": True},
        {"target": "agent/rules/b.md", "drifted": True},
        {"target": "agent/rules/c.md", "drifted": False},
    ]
    line = deployment_piece_drift_line({"pieces": rows})

    assert line is not None
    assert line.startswith("2 instruction piece copies are based on an older OSPREY text")
    assert "agent/rules/c.md" not in line
    assert deployment_piece_drift_line({"pieces": rows[2:]}) is None


def test_the_pieces_record_names_the_login_it_was_loaded_for(tmp_path):
    _write(tmp_path, "notes", "A piece of our own.\n")

    assert _record(_load(tmp_path, login="operator"))["login"] == "operator"
    assert _record(_load(tmp_path))["login"] is None


def test_the_loader_lives_with_the_rules_convention():
    assert profile_conventions.convention_source("rules") == "agent/rules"


# ---------------------------------------------------------------------------
# The renders place the deployment's text
# ---------------------------------------------------------------------------


def test_replaced_and_new_pieces_reach_the_always_on_text_and_the_helper_tail(tmp_path):
    from osprey.cli.templates.claude_code import (
        always_on_pieces,
        compose_pieces,
        helper_everyone_text,
    )

    _write(tmp_path, "safety", piece_form("Our safety words.\n", _fact(CATALOG.get("safety"))))
    _write(tmp_path, "notes", "Our notes.\n")
    _write(tmp_path, "main-notes", "---\naudience: main\n---\n\nFor the main session.\n")
    pieces = _load(tmp_path)

    claude_md = compose_pieces(
        ENV, always_on_pieces(CONTROL, pieces.render_catalog), CONTROL, pieces.texts
    )
    tail = helper_everyone_text(ENV, CONTROL, pieces.render_catalog, pieces.texts)

    for text in (claude_md, tail):
        assert "Our safety words." in text
        assert "Never write without approval." not in text
        assert "Our notes." in text
    assert "For the main session." in claude_md
    assert "For the main session." not in tail
