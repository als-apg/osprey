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

from osprey.cli.build_sources import ConfigProvenance, ProfileLayer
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

    rules = render / ".claude" / "rules"
    rules.mkdir(parents=True)
    assert read_render(render).instructions == ()
    (rules / "late.md").write_text("Added after the first read.\n", encoding="utf-8")
    assert [rule.name for rule in read_render(render).instructions] == ["late"]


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


def test_instruction_files_carry_name_and_body(fixture_renders: FixtureRenders) -> None:
    facts = read_render(fixture_renders.regular)
    rules = fixture_renders.regular / ".claude" / "rules"
    assert {rule.name for rule in facts.instructions} == _stems(rules)
    safety = next(rule for rule in facts.instructions if rule.name == "safety")
    assert safety.description
    assert safety.body.strip()
    assert not safety.body.startswith("---")
    assert safety.body in (rules / "safety.md").read_text()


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


def test_the_build_writes_the_shared_file_name() -> None:
    from osprey.cli import build_cmd
    from osprey.settings_sources import SETTINGS_SOURCES_FILENAME as shared

    assert build_cmd.SETTINGS_SOURCES_FILENAME is shared


@pytest.mark.parametrize(
    "document",
    [
        {"schema": 2, "keys": {}},
        {"schema": 1},
        {"schema": 1, "keys": {"a.b": "default"}},
        {"schema": 1, "keys": {}, PERSON_SKILLS_SECTION: {"x": 3}},
        {"schema": 1, "keys": {}, WATCHDOGS_OFF_SECTION: {"x": 3}},
        {"schema": 1, "keys": {}, WATCHDOGS_OFF_SECTION: ["x"]},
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
