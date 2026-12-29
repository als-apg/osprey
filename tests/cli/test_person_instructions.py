"""Per-user text: ``agent/context/<user>/extra.md`` as that person's own instruction piece.

A person's text is the authored piece ``person-<user>`` (main session, always),
placed in the render their card runs: their own render with a person file, else
their access level's. It is never composed into ``CLAUDE.md``: the render keeps
each person's text in a file of its own, and ``CLAUDE.md`` imports the one the
signed-in login is given at container start. No person file is needed; a
shared login can never have its own text, so its text belongs in the shared
base. The shared base ``agent/context/base.md`` replaces the body of the bundled
``web-terminal-base`` piece like any copy of a bundled piece. A
``<user>/skills/`` directory and a loose ``<user>.md`` are refused with the
place their content goes. Build and ``osprey validate`` share the one judge
(:func:`~osprey.cli.build_profile_person.judge_person_files`).
"""

from __future__ import annotations

import pytest
from jinja2 import DictLoader, Environment

from osprey.agent_runner.build_artifacts.catalog import (
    InstructionPiece,
    InstructionPieceCatalog,
    piece_readers,
)
from osprey.cli.build_profile_person import judge_person_files, person_context_errors
from osprey.cli.profile_conventions import (
    WEB_TERMINAL_BASE_PIECE,
    load_deployment_pieces,
    validate_convention_sources,
)
from osprey.cli.templates.claude_code import always_on_pieces, base_fact, compose_pieces
from osprey.cli.templates.person_text import person_texts
from osprey_connectors.errors import BuildProfileError

SOURCES = {
    "claude/rules/identity.md": "You are the assistant of {facility_name}.\n",
    "web-terminal-context/base.md": "OSPREY's shared web-terminal text.\n",
}
ENV = Environment(
    loader=DictLoader({f"claude_code/{k}": v for k, v in SOURCES.items()}),
    keep_trailing_newline=True,
)
CTX = {
    "facility_name": "Example Research Facility",
    "enabled_servers": {"controls"},
    "enabled_agents": [],
}


def _piece(name, source, **kw) -> InstructionPiece:
    fields = {
        "audience": "everyone",
        "read": "always",
        "kind": "authored",
        "condition": None,
        "homes": ("claude-md",),
        "description": f"The {name} piece.",
    }
    fields.update(kw)
    fields["readers"] = piece_readers(
        fields.pop("audience"), fields.pop("read"), fields.pop("homes")
    )
    return InstructionPiece(name=name, source=source, **fields)


CATALOG = InstructionPieceCatalog(
    [
        _piece("identity", "claude/rules/identity.md", audience="main"),
        _piece(WEB_TERMINAL_BASE_PIECE, "web-terminal-context/base.md"),
    ],
    helpers=(),
    skills=(),
)

WEB_TERMINALS = {
    "enabled": True,
    "users": ["alice", "bob", {"name": "desk", "access": "any"}],
    "shared": ["logbook"],
}


def _context(repo, *parts, text="Alice prefers SI units.\n"):
    path = repo.joinpath("agent", "context", *parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _person_file(repo, name):
    users = repo / "users"
    users.mkdir(exist_ok=True)
    path = users / f"{name}.yml"
    path.write_text("", encoding="utf-8")
    return path


def _files(repo):
    users = repo / "users"
    return {p.stem: p for p in sorted(users.glob("*.yml"))} if users.is_dir() else {}


def _refusals(repo):
    return person_context_errors(repo, _files(repo), WEB_TERMINALS)


def _load(repo, **kw):
    return load_deployment_pieces(repo, catalog=CATALOG, **kw)


def _claude_md(pieces):
    return compose_pieces(ENV, always_on_pieces(CTX, pieces.render_catalog), CTX, pieces.texts)


# ---------------------------------------------------------------------------
# The judge: per-user text needs a roster person, not a person file
# ---------------------------------------------------------------------------


def test_text_for_a_roster_person_without_a_person_file_is_accepted(tmp_path):
    _context(tmp_path, "alice", "extra.md")

    assert _refusals(tmp_path) == []


def test_text_with_a_person_file_is_accepted(tmp_path):
    _context(tmp_path, "alice", "extra.md")
    _person_file(tmp_path, "alice")

    assert _refusals(tmp_path) == []


@pytest.mark.parametrize("login", ["logbook", "desk"], ids=["shared-app", "shared-card"])
def test_text_for_a_shared_login_goes_into_the_shared_base(tmp_path, login):
    _context(tmp_path, login, "extra.md")

    (refusal,) = _refusals(tmp_path)

    assert f"is text for {login!r}, a shared login" in refusal
    assert "\n  Move the text into agent/context/base.md" in refusal
    assert f"agent/rules/ whose frontmatter says `logins: [{login}]`" in refusal
    assert "users/" not in refusal


def test_a_loose_file_named_for_a_person_is_refused_with_the_place_it_is_read_from(tmp_path):
    """Skipping it would drop a person's text without a word."""
    _context(tmp_path, "alice.md")
    _person_file(tmp_path, "alice")

    assert _refusals(tmp_path) == []
    with pytest.raises(BuildProfileError, match=r"alice\.md is a file") as refused:
        validate_convention_sources(tmp_path)
    assert "(agent/context/<user>/extra.md)" in str(refused.value)


def test_a_loose_file_naming_no_person_is_the_convention_validators(tmp_path):
    """Without a person file the name may be anything — baseline text under
    another name, shift notes — so the judge offers no move; the validator's
    refusal names both routes."""
    _context(tmp_path, "shift-notes.md")

    assert _refusals(tmp_path) == []
    with pytest.raises(BuildProfileError, match=r"shift-notes\.md is a file"):
        validate_convention_sources(tmp_path)


def test_a_skills_directory_is_refused_for_the_person_file(tmp_path):
    _context(tmp_path, "alice", "skills", "beam", "SKILL.md")
    _person_file(tmp_path, "alice")

    (refusal,) = _refusals(tmp_path)

    assert refusal.startswith("agent/context/alice/skills/ is not read")
    assert "Name each skill under `skills:` in users/alice.yml" in refusal


def test_the_base_and_empty_slots_are_not_refused(tmp_path):
    _context(tmp_path, "base.md")
    _context(tmp_path, "alice", ".gitkeep", text="")
    _context(tmp_path, "bob", ".gitkeep", text="")

    assert _refusals(tmp_path) == []
    assert person_context_errors(tmp_path / "nowhere", {}, WEB_TERMINALS) == []


def test_text_for_a_name_off_the_roster_names_both_fixes(tmp_path):
    _context(tmp_path, "carol", "extra.md")

    (refusal,) = _refusals(tmp_path)

    assert refusal.startswith("agent/context/carol/extra.md is text for 'carol', who is not")
    assert "Add 'carol' to the roster, or move the text into" in refusal
    assert "person file" not in refusal
    assert "or move the text into agent/context/base.md" in refusal


def _judge(repo, **kw):
    def level_inputs(level):
        raise BuildProfileError(f"no level {level}")

    errors, _ = judge_person_files(
        _files(repo), WEB_TERMINALS, tier_stems=set(), level_inputs=level_inputs, **kw
    )
    return errors


def test_the_judge_refuses_the_text_even_with_no_person_files_at_all(tmp_path):
    """Build and validate both run the judge over the whole deployment, so text
    is refused for a deployment with no ``users/`` directory too."""
    _context(tmp_path, "carol", "extra.md")

    (refusal,) = _judge(tmp_path, repo_root=tmp_path)

    assert refusal.startswith("agent/context/carol/extra.md is text for 'carol'")


def test_the_judge_refuses_each_text_once_and_only_over_the_whole_deployment(tmp_path):
    _context(tmp_path, "carol", "extra.md")
    _context(tmp_path, "bob", "skills", "beam", "SKILL.md")
    _person_file(tmp_path, "bob")

    whole = [e for e in _judge(tmp_path, repo_root=tmp_path) if "agent/context/" in e]
    alone = [e for e in _judge(tmp_path) if "agent/context/" in e]

    assert len(whole) == 2
    assert sum("agent/context/carol/extra.md" in e for e in whole) == 1
    assert sum("agent/context/bob/skills/" in e for e in whole) == 1
    assert alone == []


def test_the_load_leaves_per_user_text_to_the_judge(tmp_path):
    """The convention check runs before the config resolves, so it cannot tell a
    shared login from a person: it accepts the text of either."""
    _context(tmp_path, "alice", "extra.md")
    _context(tmp_path, "logbook", "extra.md")

    validate_convention_sources(tmp_path)


def test_the_load_accepts_text_with_a_person_file(tmp_path):
    _context(tmp_path, "base.md")
    _context(tmp_path, "alice", "extra.md")
    _person_file(tmp_path, "alice")

    validate_convention_sources(tmp_path)


def test_the_convention_validator_still_refuses_other_loose_files(tmp_path):
    _context(tmp_path, "notes.txt")

    with pytest.raises(BuildProfileError, match=r"notes\.txt is a file"):
        validate_convention_sources(tmp_path)


# ---------------------------------------------------------------------------
# The person piece: placed in the render the person's card runs
# ---------------------------------------------------------------------------


def test_the_text_is_the_persons_own_main_session_piece(tmp_path):
    _context(tmp_path, "alice", "extra.md")

    pieces = _load(tmp_path, login="operator", people=("alice",))

    (piece,) = pieces.extra_pieces
    assert piece.name == "person-alice"
    assert piece.readers == piece_readers("main", "always", ("claude-md",))
    assert piece.kind == "authored"
    assert piece.owner == "person:alice"
    assert piece.description == "Alice prefers SI units."
    assert pieces.texts["person-alice"].target == "agent/context/alice/extra.md"
    assert pieces.people == ("alice",)


def test_every_person_of_the_render_has_a_text_and_claude_md_holds_none(tmp_path):
    _context(tmp_path, "alice", "extra.md")
    _context(tmp_path, "bob", "extra.md", text="Bob reads the vacuum log first.\n")
    _context(tmp_path, "carol", "extra.md", text="Carol is not on this render.\n")

    pieces = _load(tmp_path, login="operator", people=("alice", "bob"))

    assert person_texts(pieces) == {
        "alice": "Alice prefers SI units.\n",
        "bob": "Bob reads the vacuum log first.\n",
    }
    claude_md = _claude_md(pieces)
    assert "Alice prefers" not in claude_md and "Bob reads" not in claude_md
    assert "Carol" not in claude_md


def test_a_render_with_no_person_has_no_person_text(tmp_path):
    _context(tmp_path, "alice", "extra.md")

    pieces = _load(tmp_path, login="operator")

    assert person_texts(pieces) == {}


def test_shared_texts_appear_exactly_once(tmp_path):
    _context(tmp_path, "base.md", text="Our shared web-terminal words.\n")
    _context(tmp_path, "alice", "extra.md")

    for pieces in (_load(tmp_path, people=("alice",)), _load(tmp_path)):
        claude_md = _claude_md(pieces)
        assert claude_md.count("Our shared web-terminal words.") == 1
        assert claude_md.count("You are the assistant of Example Research Facility.") == 1
        assert "OSPREY's shared web-terminal text." not in claude_md


def test_a_person_without_text_adds_no_piece(tmp_path):
    _context(tmp_path, "alice", ".gitkeep", text="")

    assert _load(tmp_path, people=("alice",)).extra_pieces == ()


def test_the_render_names_only_the_people_whose_text_it_holds(tmp_path):
    """A card without a text leaves no trace: moving it to its own render changes nothing here."""
    _context(tmp_path, "bob", "extra.md", text="Bob reads the vacuum log first.\n")

    assert _load(tmp_path, people=("alice", "bob")).people == ("bob",)
    assert _load(tmp_path, people=("alice",)).people == ()


@pytest.mark.parametrize(
    ("text", "words"),
    [
        pytest.param("\n  \n", "has no text", id="empty"),
        pytest.param("---\naudience: everyone\n---\nText.\n", "no frontmatter", id="frontmatter"),
        pytest.param("Hello {{ user }}.\n", "Remove it", id="jinja"),
    ],
)
def test_an_unbuildable_person_text_is_refused(tmp_path, text, words):
    _context(tmp_path, "alice", "extra.md", text=text)

    with pytest.raises(BuildProfileError) as excinfo:
        _load(tmp_path, people=("alice",))

    assert "agent/context/alice/extra.md" in str(excinfo.value)
    assert words in str(excinfo.value)


def test_a_person_name_that_cannot_name_a_piece_is_refused(tmp_path):
    _context(tmp_path, "j_doe", "extra.md")

    with pytest.raises(BuildProfileError, match="lower-case words joined by single hyphens"):
        _load(tmp_path, people=("j_doe",))


# ---------------------------------------------------------------------------
# The shared base: agent/context/base.md replaces web-terminal-base
# ---------------------------------------------------------------------------


def test_the_shared_base_replaces_the_bundled_body(tmp_path):
    fact = base_fact(SOURCES["web-terminal-context/base.md"])
    _context(tmp_path, "base.md", text=f"---\nbased_on: {fact}\n---\n\nOur base.\n")

    pieces = _load(tmp_path)

    assert pieces.extra_pieces == ()
    assert pieces.catalog.get(WEB_TERMINAL_BASE_PIECE).kind == "authored"
    assert pieces.texts[WEB_TERMINAL_BASE_PIECE].target == "agent/context/base.md"
    assert "Our base." in _claude_md(pieces)


def test_the_shared_base_carries_only_based_on(tmp_path):
    _context(tmp_path, "base.md", text="---\naudience: main\n---\nOur base.\n")

    with pytest.raises(BuildProfileError, match=r"agent/context/base\.md may carry only based_on"):
        _load(tmp_path)


def test_without_a_deployment_base_the_bundled_text_is_placed_once(tmp_path):
    claude_md = _claude_md(_load(tmp_path))

    assert claude_md.count("OSPREY's shared web-terminal text.") == 1


def test_osprey_base_text_states_the_write_switch():
    from importlib.resources import files

    text = (
        files("osprey.templates")
        .joinpath("claude_code/web-terminal-context/base.md")
        .read_text(encoding="utf-8")
    )

    assert "always require explicit human approval" not in text
    assert "write switch" in text
    assert "{{" not in text and "{%" not in text
