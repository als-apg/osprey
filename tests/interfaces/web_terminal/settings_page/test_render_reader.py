"""The settings page's render reader, over real fixture renders.

Every fixture render is read with its deployment's source tree deleted (see
``conftest.py``), so each expectation here is also a proof that the reader
takes nothing from the source tree.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest
import yaml

from osprey.cli.build_persistence import (
    PIECES_RECORD_FILENAME,
    PIECES_RECORD_SCHEMA,
    read_pieces_record,
    write_pieces_record,
)
from osprey.cli.build_sources import ConfigProvenance, ProfileLayer
from osprey.cli.templates.claude_code import base_fact
from osprey.cli.templates.person_text import PERSON_TEXTS_DIR
from osprey.interfaces.web_terminal.settings_page.render_reader import (
    HOOK_CONFIG_FILE,
    SETTINGS_FILE,
    RenderFacts,
    read_render,
)
from osprey.interfaces.web_terminal.slash_commands import (
    list_project_slash_commands,
    list_skills,
)
from osprey.settings_sources import (
    PERSON_SKILLS_SECTION,
    SETTINGS_SOURCES_FILENAME,
    WATCHDOGS_OFF_SECTION,
    read_settings_sources,
)

from .conftest import (
    LIMITS_FILE,
    PERSON,
    PERSON_CHOICE,
    PERSON_SKILL,
    THREE_LIMITS,
    FixtureRenders,
)

pytestmark = pytest.mark.slow

_PERSON_FILE = f"users/{PERSON}.yml"


def _config(render: Path) -> dict:
    return yaml.safe_load((render / "config.yml").read_text(encoding="utf-8"))


def _stems(directory: Path) -> set[str]:
    return {path.stem for path in directory.glob("*.md")}


# ── the source tree is never read ───────────────────────────────────────────


def test_every_fixture_render_is_read_with_its_source_tree_gone(
    fixture_renders: FixtureRenders,
) -> None:
    assert all(not repo.exists() for repo in fixture_renders.repos)
    for render in (
        fixture_renders.regular,
        fixture_renders.admin,
        fixture_renders.person,
        fixture_renders.person_login,
    ):
        facts = read_render(render)
        assert facts.unreadable == (), render
        assert facts.config, render
        assert facts.sources is not None, render
        assert facts.approval_tools, render
        assert facts.skills or render != fixture_renders.regular


# ── config and sources ──────────────────────────────────────────────────────


def test_config_is_the_rendered_file_and_frozen(fixture_renders: FixtureRenders) -> None:
    facts = read_render(fixture_renders.regular)
    written = _config(fixture_renders.regular)
    assert facts.config["project_name"] == written["project_name"]
    assert (
        facts.config["control_system"]["limits_checking"]["mode"]
        == (written["control_system"]["limits_checking"]["mode"])
    )
    with pytest.raises(TypeError):
        facts.config["project_name"] = "other"  # type: ignore[index]
    with pytest.raises(TypeError):
        facts.config["control_system"]["writes"] = True  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        facts.limits = facts.limits  # type: ignore[misc]


def test_sources_cover_every_config_leaf(fixture_renders: FixtureRenders) -> None:
    from osprey.cli.build_sources import config_leaves

    facts = read_render(fixture_renders.regular)
    assert facts.sources is not None
    assert set(facts.sources.keys) == set(config_leaves(_config(fixture_renders.regular)))
    assert all(isinstance(sources, tuple) and sources for sources in facts.sources.keys.values())
    assert dict(facts.sources.person_skills) == {}


def test_admin_render_differs_from_the_regular_one_where_the_login_does(
    fixture_renders: FixtureRenders,
) -> None:
    regular = read_render(fixture_renders.regular)
    admin = read_render(fixture_renders.admin)
    assert admin.config["web"]["config_panel"]["enabled"] is True
    assert (regular.config.get("web", {}).get("config_panel", {}).get("enabled")) is not True
    assert "setup-mode" in {skill.name for skill in admin.skills}
    assert "setup-mode" not in {skill.name for skill in regular.skills}


def test_watchdogs_off_are_the_sources_record_s(fixture_renders: FixtureRenders) -> None:
    regular = read_render(fixture_renders.regular)
    assert regular.sources is not None
    record = json.loads((fixture_renders.regular / SETTINGS_SOURCES_FILENAME).read_text())
    # The demo preset declares guard-circumvention and ships it switched off.
    assert list(record[WATCHDOGS_OFF_SECTION]) == ["guard-circumvention"]
    assert dict(regular.watchdogs_off) == record[WATCHDOGS_OFF_SECTION]
    assert regular.watchdogs_off is regular.sources.watchdogs_off
    with pytest.raises(TypeError):
        regular.watchdogs_off["other"] = "x"  # type: ignore[index]
    # A deployment that declares no watchdog has none to name.
    person = read_render(fixture_renders.person)
    assert person.sources is not None
    assert dict(person.watchdogs_off) == {} == dict(person.sources.watchdogs_off)


def test_watchdogs_off_is_empty_without_a_sources_record(
    fixture_renders: FixtureRenders, tmp_path: Path
) -> None:
    render = tmp_path / "render"
    shutil.copytree(fixture_renders.regular, render, symlinks=True)
    (render / SETTINGS_SOURCES_FILENAME).unlink()
    facts = read_render(render)
    assert facts.sources is None
    assert dict(facts.watchdogs_off) == {}
    assert SETTINGS_SOURCES_FILENAME in facts.unreadable


# ── the person layer ────────────────────────────────────────────────────────


def test_person_choice_names_the_person_file(fixture_renders: FixtureRenders) -> None:
    person = read_render(fixture_renders.person)
    login = read_render(fixture_renders.person_login)
    assert person.sources is not None and login.sources is not None

    assert person.config["approval"]["tools"]["draft_concept"] == "skip"
    assert person.sources.keys[PERSON_CHOICE] == (f"{_PERSON_FILE}:2",)
    assert not any(
        source.startswith(_PERSON_FILE)
        for sources in login.sources.keys.values()
        for source in sources
    )


def test_person_skill_comes_from_the_person_render_record(
    fixture_renders: FixtureRenders,
) -> None:
    person = read_render(fixture_renders.person)
    login = read_render(fixture_renders.person_login)

    marked = {skill.name: skill.person_file for skill in person.skills if skill.person_file}
    assert marked == {PERSON_SKILL: f"{_PERSON_FILE}:3"}
    assert PERSON_SKILL not in {skill.name for skill in login.skills}
    assert all(skill.person_file is None for skill in login.skills)

    record = json.loads((fixture_renders.person / SETTINGS_SOURCES_FILENAME).read_text())
    assert record[PERSON_SKILLS_SECTION] == {PERSON_SKILL: f"{_PERSON_FILE}:3"}
    login_record = json.loads(
        (fixture_renders.person_login / SETTINGS_SOURCES_FILENAME).read_text()
    )
    assert set(login_record) == {"schema", "keys"}


def test_a_skill_the_access_level_carries_is_not_the_person_s(tmp_path: Path) -> None:
    """A person restating a skill already on records nothing; one they add names their line."""
    users = tmp_path / "users"
    users.mkdir()
    person_file = users / "alice.yml"
    person_file.write_text("skills:\n  - diagnose\n  - my-notes\n", encoding="utf-8")
    provenance = ConfigProvenance(root=tmp_path)
    level = {"name": "Ops", "skills": ["diagnose"]}
    provenance.merge(None, level, (ProfileLayer(level, preset="ops"),))

    person = {"skills": ["diagnose", "my-notes"]}
    merged = {"name": "Ops", "skills": ["diagnose", "my-notes"]}
    provenance.merge(provenance.snapshot(level), merged, (ProfileLayer(person, path=person_file),))

    assert provenance.person_skills() == {"my-notes": "users/alice.yml:1"}
    provenance.settle({"name": "Ops", "skills": ["diagnose"]})
    assert provenance.person_skills() == {}


# ── limits ──────────────────────────────────────────────────────────────────


def test_regular_limits_are_the_render_database(fixture_renders: FixtureRenders) -> None:
    facts = read_render(fixture_renders.regular)
    written = json.loads((fixture_renders.regular / LIMITS_FILE).read_text())
    policy = _config(fixture_renders.regular)["control_system"]["limits_checking"]

    assert facts.limits.state == "loaded"
    assert facts.limits.enabled is policy["enabled"]
    assert facts.limits.mode == policy["mode"]
    assert {entry.address for entry in facts.limits.entries} == {
        key for key in written if not key.startswith("_")
    }
    addresses = [entry.address for entry in facts.limits.entries]
    assert addresses == sorted(addresses)


def test_three_entry_limits(fixture_renders: FixtureRenders) -> None:
    facts = read_render(fixture_renders.three_limits)
    assert facts.limits.state == "loaded"
    by_address = {entry.address: entry for entry in facts.limits.entries}
    assert list(by_address) == sorted(THREE_LIMITS)
    step = by_address["BR:MAG:HCM:01:CURRENT:SP"]
    assert (step.min_value, step.max_value, step.max_step, step.writable) == (
        -6.0,
        6.0,
        0.5,
        True,
    )
    closed = by_address["LN:RF:KLY:01:PHASE:SP"]
    assert (closed.min_value, closed.max_value, closed.writable) == (None, None, False)


def test_no_limits_file_is_data_not_an_error(fixture_renders: FixtureRenders) -> None:
    facts = read_render(fixture_renders.no_limits)
    assert facts.limits.state == "unreadable"
    assert facts.limits.entries == ()
    assert (
        facts.limits.mode
        == _config(fixture_renders.no_limits)["control_system"]["limits_checking"]["mode"]
    )
    assert facts.unreadable == (LIMITS_FILE,)


def test_no_limits_database_configured(fixture_renders: FixtureRenders, tmp_path: Path) -> None:
    render = tmp_path / "render"
    render.mkdir()
    config = _config(fixture_renders.three_limits)
    del config["control_system"]["limits_checking"]["database_path"]
    (render / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")

    facts = read_render(render)
    assert facts.limits.state == "not_configured"
    assert facts.limits.entries == ()
    assert LIMITS_FILE not in facts.unreadable


def test_reads_are_uncached(fixture_renders: FixtureRenders, tmp_path: Path) -> None:
    render = tmp_path / "render"
    (render / "data").mkdir(parents=True)
    shutil.copy2(fixture_renders.three_limits / "config.yml", render / "config.yml")
    shutil.copy2(fixture_renders.three_limits / LIMITS_FILE, render / LIMITS_FILE)
    assert len(read_render(render).limits.entries) == 3

    one = {"_version": "4.0", "SR:MAG:QF:01:CURRENT:SP": THREE_LIMITS["SR:MAG:QF:01:CURRENT:SP"]}
    (render / LIMITS_FILE).write_text(json.dumps(one), encoding="utf-8")
    assert [entry.address for entry in read_render(render).limits.entries] == [
        "SR:MAG:QF:01:CURRENT:SP"
    ]

    assert read_render(render).instructions == ()
    late = {"name": "late", "present": True, "description": "", "body": "Added late.\n"}
    write_pieces_record(render, {"schema": PIECES_RECORD_SCHEMA, "pieces": [late]})
    assert [piece.name for piece in read_render(render).instructions] == ["late"]


# ── the channel database ────────────────────────────────────────────────────


def test_regular_channel_database_is_listable(fixture_renders: FixtureRenders) -> None:
    facts = read_render(fixture_renders.regular)
    assert facts.channels.listable
    assert facts.channels.absence is None
    assert any(channel.unit for channel in facts.channels.channels)
    assert any(channel.direction == "write" for channel in facts.channels.channels)
    addresses = [channel.address for channel in facts.channels.channels]
    assert len(addresses) == len(set(addresses))


def test_no_channel_database(fixture_renders: FixtureRenders) -> None:
    facts = read_render(fixture_renders.no_channels)
    assert not facts.channels.listable
    assert facts.channels.channels == ()
    assert facts.channels.absence is not None


# ── approval matchers and governed tools ────────────────────────────────────


def test_approval_tools_are_the_matchers_running_the_approval_hook(
    fixture_renders: FixtureRenders,
) -> None:
    for render in (fixture_renders.regular, fixture_renders.admin, fixture_renders.person):
        facts = read_render(render)
        settings = json.loads((render / SETTINGS_FILE).read_text())
        rules = settings["hooks"]["PreToolUse"]
        expected = [
            rule["matcher"]
            for rule in rules
            if any("osprey_approval.py" in hook["command"] for hook in rule["hooks"])
        ]
        assert list(facts.approval_tools) == list(dict.fromkeys(expected)), render
        others = {
            rule["matcher"]
            for rule in rules
            if not any("osprey_approval.py" in hook["command"] for hook in rule["hooks"])
        }
        assert not others & set(facts.approval_tools), render


def test_admin_serves_setup_patch_for_approval(fixture_renders: FixtureRenders) -> None:
    admin = read_render(fixture_renders.admin)
    assert "mcp__osprey_workspace__setup_patch" in admin.approval_tools
    assert "mcp__controls__channel_write" in admin.approval_tools
    # The execute tools' approval budget grows at render time; still approval.
    assert "mcp__python__execute" in admin.approval_tools


def test_governed_tools_are_the_hook_config_set(fixture_renders: FixtureRenders) -> None:
    for render in (fixture_renders.regular, fixture_renders.person):
        facts = read_render(render)
        written = json.loads((render / HOOK_CONFIG_FILE).read_text())["governed_tools"]
        assert list(facts.governed_tools) == written, render
    assert "mcp__controls__channel_write" in read_render(fixture_renders.regular).governed_tools


# ── helpers, skills, instruction files ──────────────────────────────────────


def test_helpers_are_the_agent_files(fixture_renders: FixtureRenders) -> None:
    facts = read_render(fixture_renders.regular)
    agents = fixture_renders.regular / ".claude" / "agents"
    assert {helper.name for helper in facts.helpers} == _stems(agents)
    finder = next(helper for helper in facts.helpers if helper.name == "channel-finder")
    assert finder.description
    assert "\n" not in finder.description
    assert finder.tools
    assert all(tool.startswith("mcp__") and tool == tool.strip() for tool in finder.tools)


def test_skills_are_the_skill_directories(fixture_renders: FixtureRenders) -> None:
    for render in (fixture_renders.regular, fixture_renders.admin, fixture_renders.person):
        facts = read_render(render)
        listed = list_skills(render / ".claude" / "skills")
        assert [skill.name for skill in facts.skills] == sorted(skill.name for skill in listed)
        by_name = {skill.name: skill.description for skill in listed}
        assert all(skill.description == by_name[skill.name] for skill in facts.skills)


def test_instruction_pieces_are_the_records_rows(fixture_renders: FixtureRenders) -> None:
    facts = read_render(fixture_renders.regular)
    record = read_pieces_record(fixture_renders.regular)
    assert record is not None
    rows = record["pieces"]
    assert [piece.name for piece in facts.instructions] == [row["name"] for row in rows]
    for piece, row in zip(facts.instructions, rows, strict=True):
        assert (piece.kind, piece.owner) == (row["kind"], row["owner"])
        assert [dataclasses.asdict(reader) for reader in piece.readers] == row["readers"]
        assert (piece.safety, piece.present, piece.drifted) == (
            row["safety"],
            row["present"],
            row["drifted"],
        )
        assert piece.body == row["body"]
    assert any(not piece.present for piece in facts.instructions)
    assert all(piece.body == "" for piece in facts.instructions if not piece.present)
    safety = next(piece for piece in facts.instructions if piece.name == "safety")
    assert safety.description
    assert safety.body.strip()
    assert not safety.body.startswith("---")
    assert safety.body == next(row["body"] for row in rows if row["name"] == "safety")
    assert "\n" not in safety.description


def _reader(
    home: str,
    position: int = 0,
    reader: str = "everyone",
    read: str = "always",
    installed: bool | None = None,
) -> dict:
    return {
        "reader": reader,
        "home": home,
        "position": position,
        "read": read,
        "installed": installed,
    }


def _row(name: str, *readers: dict, **fields: object) -> dict:
    return {
        "name": name,
        "description": f"The {name} piece.",
        "body": f"{name} text.\n",
        "readers": list(readers),
        "kind": "authored",
        "safety": False,
        "owner": "osprey",
        "present": True,
        "drifted": False,
    } | fields


def test_a_record_row_reads_into_every_field(tmp_path: Path) -> None:
    row = _row(
        "core",
        _reader("helper:finder", 3, "helper:finder"),
        _reader("skill:diagnose", 1, "main", "on-demand", installed=True),
        # An entry that is no reader is left out.
        {"reader": "main", "home": "claude-md"},
        kind="generated",
        safety=True,
        owner="deployment",
        present=False,
        drifted=True,
        body="",
        condition="logbook-helper",
        settings=["facility_name"],
        source="core {facility_name} text.\n",
        source_hash="b" * 64,
        based_on="a" * 64,
        shown="absent",
        title="The core",
        only_with="only for the logbook login",
        absent="this is not the logbook login",
        settings_words=["the facility name"],
    )
    write_pieces_record(tmp_path, {"schema": PIECES_RECORD_SCHEMA, "pieces": [row]})
    (piece,) = read_render(tmp_path).instructions
    assert dataclasses.asdict(piece) == {
        "name": "core",
        "description": "The core piece.",
        "body": "",
        "readers": (
            _reader("helper:finder", 3, "helper:finder"),
            _reader("skill:diagnose", 1, "main", "on-demand", installed=True),
        ),
        "kind": "generated",
        "safety": True,
        "owner": "deployment",
        "present": False,
        "drifted": True,
        "condition": "logbook-helper",
        "settings": ("facility_name",),
        "source": "core {facility_name} text.\n",
        "changed": True,
        "shown": "absent",
        "title": "The core",
        "only_with": "only for the logbook login",
        "absent": "this is not the logbook login",
        "settings_words": ("the facility name",),
    }


def _people_record(render: Path) -> None:
    """An access level's render: a shared piece and two people's own texts.

    As the build writes it: a person's row holds metadata only, the text sits
    in the person's own file.
    """

    def person(login: str, position: int) -> dict:
        text = f"{login}'s own words.\n"
        (render / PERSON_TEXTS_DIR).mkdir(parents=True, exist_ok=True)
        (render / PERSON_TEXTS_DIR / f"{login}.md").write_text(text, encoding="utf-8")
        return _row(
            f"person-{login}",
            _reader("claude-md", position, "main"),
            owner=f"person:{login}",
            description="",
            body="",
            source=None,
            source_hash=base_fact(text),
            shown="text",
        )

    rows = [_row("identity", _reader("claude-md")), person("alice", 1), person("bob", 2)]
    write_pieces_record(render, {"schema": PIECES_RECORD_SCHEMA, "pieces": rows})


@pytest.mark.parametrize(
    ("login", "shown"),
    [
        ("alice", ["identity", "person-alice"]),
        ("bob", ["identity", "person-bob"]),
        ("carol", ["identity"]),
        ("", ["identity"]),
    ],
    ids=["alice", "bob", "no-text", "no-login"],
)
def test_the_page_lists_only_the_signed_in_logins_own_text(
    tmp_path: Path, login: str, shown: list[str]
) -> None:
    _people_record(tmp_path)

    facts = read_render(tmp_path, login=login)

    assert [piece.name for piece in facts.instructions] == shown


@pytest.mark.parametrize("login", ["alice", "bob"])
def test_the_signed_in_logins_own_text_is_read_from_its_file(tmp_path: Path, login: str) -> None:
    _people_record(tmp_path)

    pieces = {p.name: p for p in read_render(tmp_path, login=login).instructions}
    own = pieces[f"person-{login}"]

    assert (own.body, own.source) == (f"{login}'s own words.\n",) * 2
    assert own.description == f"{login}'s own words."
    assert own.changed is False


def test_a_copy_matching_the_text_it_was_taken_from_is_not_changed(tmp_path: Path) -> None:
    row = _row("core", "claude-md", source="core text.\n", source_hash="a" * 64, based_on="a" * 64)
    write_pieces_record(tmp_path, {"schema": PIECES_RECORD_SCHEMA, "pieces": [row]})
    (piece,) = read_render(tmp_path).instructions
    assert (piece.changed, piece.condition, piece.settings) == (False, None, ())


def test_a_rules_directory_without_a_record_places_no_piece(tmp_path: Path) -> None:
    rules = tmp_path / ".claude" / "rules"
    rules.mkdir(parents=True)
    (rules / "stray.md").write_text("---\nsummary: Stray.\n---\nStray text.\n", encoding="utf-8")
    assert read_render(tmp_path).instructions == ()


def test_helpers_and_skills_list_their_pieces_in_record_order(tmp_path: Path) -> None:
    agents = tmp_path / ".claude" / "agents"
    agents.mkdir(parents=True)
    (agents / "finder.md").write_text(
        "---\nname: finder\ndescription: Finds.\ntools: Read\n---\nBody.\n", encoding="utf-8"
    )
    (agents / "plotter.md").write_text(
        "---\nname: plotter\ndescription: Plots.\n---\nBody.\n", encoding="utf-8"
    )
    skill = tmp_path / ".claude" / "skills" / "diagnose"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: diagnose\ndescription: Diagnoses.\n---\nBody.\n", encoding="utf-8"
    )
    rows = [
        _row("identity", _reader("claude-md"), _reader("helper:finder"), _reader("helper:plotter")),
        # A shared part stands in each home at that home's own position.
        _row("safety", _reader("claude-md", 1), _reader("helper:finder", 2), safety=True),
        _row(
            "finder-own",
            _reader("helper:finder", 1, "helper:finder"),
            present=False,
            body="",
        ),
        _row("errors", _reader("skill:diagnose", 0, "main", "on-demand")),
    ]
    write_pieces_record(tmp_path, {"schema": PIECES_RECORD_SCHEMA, "pieces": rows})
    facts = read_render(tmp_path)
    helpers = {helper.name: helper.pieces for helper in facts.helpers}
    assert helpers == {
        "finder": ("identity", "finder-own", "safety"),
        "plotter": ("identity",),
    }
    assert [(skill.name, skill.pieces) for skill in facts.skills] == [("diagnose", ("errors",))]


def test_fixture_helpers_name_the_pieces_homed_in_them(fixture_renders: FixtureRenders) -> None:
    facts = read_render(fixture_renders.regular)
    for helper in facts.helpers:
        home = f"helper:{helper.name}"
        placed = sorted(
            (reader.position, piece.name)
            for piece in facts.instructions
            for reader in piece.readers
            if reader.home == home
        )
        assert helper.pieces == tuple(name for _, name in placed)
        assert [position for position, _ in placed] == list(range(len(placed)))
    assert any(helper.pieces for helper in facts.helpers)


def test_an_unreadable_pieces_record_is_listed(tmp_path: Path) -> None:
    (tmp_path / PIECES_RECORD_FILENAME).write_text("not json", encoding="utf-8")
    facts = read_render(tmp_path)
    assert facts.instructions == ()
    assert PIECES_RECORD_FILENAME in facts.unreadable


def test_a_render_without_agent_files_reads_empty(tmp_path: Path) -> None:
    facts = read_render(tmp_path)
    assert isinstance(facts, RenderFacts)
    assert facts.config == {}
    assert facts.sources is None
    assert facts.limits.state == "not_configured"
    assert facts.approval_tools == ()
    assert facts.governed_tools == ()
    assert facts.helpers == facts.skills == facts.instructions == ()
    assert facts.unreadable == (
        HOOK_CONFIG_FILE,
        SETTINGS_FILE,
        "config.yml",
        SETTINGS_SOURCES_FILENAME,
    )


# ── the moved contracts ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "document",
    [
        {"schema": 2, "keys": {}},
        {"schema": 1},
        {"schema": 1, "keys": {"a.b": "default"}},
        {"schema": 1, "keys": {}, PERSON_SKILLS_SECTION: {"x": 3}},
        [],
    ],
)
def test_a_malformed_sources_file_reads_as_none(tmp_path: Path, document: object) -> None:
    (tmp_path / SETTINGS_SOURCES_FILENAME).write_text(json.dumps(document), encoding="utf-8")
    assert read_settings_sources(tmp_path) is None


def test_list_skills_is_the_project_listing_s_skills(fixture_renders: FixtureRenders) -> None:
    render = fixture_renders.admin
    skills = list_skills(render / ".claude" / "skills")
    listed = {command.name for command in list_project_slash_commands(render)}
    assert skills and {skill.name for skill in skills} <= listed
    assert all(skill.kind == "skill" for skill in skills)
