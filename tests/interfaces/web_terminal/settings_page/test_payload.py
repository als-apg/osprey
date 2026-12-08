"""The settings page's payloads, over real fixture renders.

Every shown value is matched to the render's own files and every scope line to
the registry's per-path answer (R5); the effective approval value is checked
against the approval hook's rule; the limits detail covers the three-entry,
no-limits (under both modes) and no-channel-database renders; and the payload
refuses a secret-marked value.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import MappingProxyType

import pytest
import yaml

from osprey.interfaces.web_terminal.settings_page import payload
from osprey.interfaces.web_terminal.settings_page.payload import (
    NOT_LISTED_PAGE,
    SecretValueRefused,
    humanize,
)
from osprey.interfaces.web_terminal.settings_page.render_reader import RenderFacts, read_render
from osprey.registry.mcp import FRAMEWORK_SERVERS
from osprey.settings_registry import SettingsRegistry, registry
from osprey.settings_sources import read_settings_sources

from .conftest import PERSON_CHOICE, PERSON_SKILL, THREE_LIMITS, FixtureRenders

pytestmark = pytest.mark.slow

_RENDERS = ("regular", "admin", "person", "person_login")


@pytest.fixture(scope="module")
def reg() -> SettingsRegistry:
    return registry()


@pytest.fixture(scope="module")
def facts(fixture_renders: FixtureRenders) -> dict[str, RenderFacts]:
    return {
        name: read_render(getattr(fixture_renders, name))
        for name in (*_RENDERS, "three_limits", "no_limits", "no_channels")
    }


def _copy(reg: SettingsRegistry, section: str):
    return next(s for s in reg.sections if s.id == section).copy


def _config(render: Path) -> dict:
    return yaml.safe_load((render / "config.yml").read_text(encoding="utf-8"))


def _with_approval(facts: RenderFacts, approval: dict) -> RenderFacts:
    config = dict(facts.config)
    config["approval"] = MappingProxyType(approval)
    return dataclasses.replace(facts, config=MappingProxyType(config))


def _rows(perms: dict) -> dict[str, dict]:
    return {row["label"]: row for group in perms["groups"] for row in group["rows"]}


def _short_by_label(facts: RenderFacts, reg: SettingsRegistry) -> dict[str, str]:
    found = {}
    for tool in facts.approval_tools:
        short = tool.rsplit("__", 1)[-1]
        row = reg.keys.get(f"approval.tools.{short}")
        found[row.label if row is not None and row.label else humanize(tool)] = short
    return found


# ── R5: permissions match the render and the registry ──────────────────────


@pytest.mark.parametrize("name", _RENDERS)
def test_every_permission_value_and_scope_matches_the_render(
    name: str, facts: dict[str, RenderFacts], fixture_renders: FixtureRenders, reg
) -> None:
    render = getattr(fixture_renders, name)
    config = _config(render)
    approval = config.get("approval") or {}
    perms = payload.permissions(facts[name], reg)
    copy = _copy(reg, "permissions")
    shorts = _short_by_label(facts[name], reg)
    sources = read_settings_sources(render)
    assert sources is not None
    rows = _rows(perms)
    assert rows
    for label, row in rows.items():
        short = shorts[label]
        policy = (approval.get("tools") or {}).get(short, approval.get("default_policy", "always"))
        asks = approval.get("enabled", True) is not False and policy != "skip"
        assert row["value"] == (copy["asks"] if asks else copy["runs"]), label
        assert row["scope"] == reg.scope_of_path(("approval", "tools", short)).value
        named = sources.keys.get(f"approval.tools.{short}", ())
        person_set = any(source.startswith("users/") for source in named)
        assert (row["login_only"] == copy["login_only"]) is person_set, label


@pytest.mark.parametrize("name", _RENDERS)
def test_the_row_set_leaves_out_governed_fixed_and_target_tools(
    name: str, facts: dict[str, RenderFacts], reg
) -> None:
    fact = facts[name]
    by_label = _short_by_label(fact, reg)
    shown_shorts = {by_label[label] for label in _rows(payload.permissions(fact, reg))}
    governed = {tool.rsplit("__", 1)[-1] for tool in fact.governed_tools}
    expected = (
        {tool.rsplit("__", 1)[-1] for tool in fact.approval_tools}
        - governed
        - {"control_target_set", "setup_patch", "health_check_full"}
    )
    assert shown_shorts == expected


def test_the_person_choice_is_marked_this_login_only(facts, reg) -> None:
    perms = payload.permissions(facts["person"], reg)
    copy = _copy(reg, "permissions")
    label = reg.keys[PERSON_CHOICE].label
    row = _rows(perms)[label]
    assert row["value"] == copy["runs"]
    assert row["login_only"] == copy["login_only"]
    marked = [r for r in _rows(perms).values() if r["login_only"]]
    assert marked == [row]
    # The access level's own render asks for it and marks nothing.
    login = _rows(payload.permissions(facts["person_login"], reg))
    assert login[label]["value"] == copy["asks"]
    assert not [r for r in login.values() if r["login_only"]]


def test_the_write_switch_sentence_names_each_governed_phrase_once(facts, reg) -> None:
    copy = _copy(reg, "permissions")
    switch = payload.permissions(facts["regular"], reg)["write_switch"]
    assert switch["actions"] == [
        "Channel writes",
        "Python runs",
        "PyAML measurements",
        "Queueing or starting a plan",
    ]
    assert switch["follows"] == copy["follows_write_switch"]


def test_fixed_rows_list_only_what_the_render_serves_and_does_not_deny(facts, reg) -> None:
    fixed = _copy(reg, "permissions")["fixed"]

    def items(name: str) -> list[str]:
        return payload.permissions(facts[name], reg)["fixed"]["items"]

    # The demo deployment denies the settings tool to a regular login.
    assert items("regular") == [fixed["health_check_full"]]
    assert items("admin") == [fixed["setup_patch"], fixed["health_check_full"]]
    # hello-world serves no health server.
    assert items("person") == [fixed["setup_patch"]]


def test_the_fixed_tool_ids_are_framework_tools() -> None:
    for key, tool in payload._FIXED_TOOLS.items():
        _, server, short = tool.split("__")
        definition = FRAMEWORK_SERVERS[server]
        named = set(definition.permissions_ask) | {
            rule.matcher.rsplit("__", 1)[-1] for rule in definition.hooks_pre
        }
        assert key == short
        assert short in named or tool in named


# ── the effective approval value ────────────────────────────────────────────


def _value_of(facts: RenderFacts, reg, short: str) -> str:
    for label, row in _rows(payload.permissions(facts, reg)).items():
        if _short_by_label(facts, reg).get(label) == short:
            return row["value"]
    raise AssertionError(f"no row for {short}")


@pytest.mark.parametrize(
    ("approval", "expected"),
    [
        (
            {"enabled": False, "default_policy": "always", "tools": {"entry_create": "always"}},
            "runs",
        ),
        (
            {"enabled": True, "default_policy": "skip", "tools": {"entry_create": "selective"}},
            "asks",
        ),
        ({"enabled": True, "default_policy": "skip", "tools": {}}, "runs"),
        ({"enabled": True, "default_policy": "selective"}, "asks"),
        ({"enabled": True, "tools": {"other": "skip"}}, "asks"),
        ({"default_policy": "always", "tools": {"entry_create": "skip"}}, "runs"),
    ],
    ids=[
        "approval-off",
        "selective-asks",
        "default-skip",
        "default-selective",
        "hook-default",
        "tool-skip",
    ],
)
def test_effective_value_follows_the_approval_hook(facts, reg, approval, expected) -> None:
    fact = _with_approval(facts["regular"], approval)
    assert _value_of(fact, reg, "entry_create") == _copy(reg, "permissions")[expected]


def test_approval_off_says_so_and_every_row_runs(facts, reg) -> None:
    copy = _copy(reg, "permissions")
    fact = _with_approval(facts["regular"], {"enabled": False})
    perms = payload.permissions(fact, reg)
    assert perms["approval_off"] == copy["approval_off"]
    assert {row["value"] for row in _rows(perms).values()} == {copy["runs"]}
    assert payload.overview(fact, reg=reg)["rows"][1]["count"] == 0
    assert payload.permissions(facts["regular"], reg)["approval_off"] is None


def test_an_unlabelled_tool_is_humanized_under_other_actions(facts, reg) -> None:
    fact = dataclasses.replace(
        facts["regular"],
        approval_tools=(*facts["regular"].approval_tools, "mcp__magnets__ramp_supply"),
    )
    perms = payload.permissions(fact, reg)
    other = _copy(reg, "permissions")["other_group"]
    assert perms["groups"][-1]["name"] == other
    assert perms["groups"][-1]["rows"][-1]["label"] == "Ramp supply"


def test_humanize() -> None:
    assert humanize("mcp__magnets__ramp_supply") == "Ramp supply"
    assert humanize("channel-directory") == "Channel directory"
    assert humanize("event_dispatcher") == "Event dispatcher"


# ── channel limits ──────────────────────────────────────────────────────────


def test_the_demo_table_lists_every_entry_with_its_unit(facts, fixture_renders, reg) -> None:
    fact = facts["regular"]
    limits = payload.channel_limits(fact, reg)
    copy = _copy(reg, "channel-limits")
    database = json.loads((fixture_renders.regular / "data/channel_limits.json").read_text())
    entries = {key: value for key, value in database.items() if not key.startswith("_")}
    assert limits["count"] == len(entries) == len(limits["rows"]) == 217
    assert limits["empty"] is None
    assert limits["has_channel_database"] is True
    mode = _config(fixture_renders.regular)["control_system"]["limits_checking"]["mode"]
    assert limits["mode"] == mode
    assert limits["mode_line"] == copy["unlisted"][mode]
    units = {channel.address: channel for channel in fact.channels.channels}
    for row in limits["rows"]:
        entry = entries[row["name"]]
        assert row["min"] == entry.get("min_value")
        assert row["max"] == entry.get("max_value")
        assert row["max_step"] == entry.get("max_step")
        assert row["writable"] is entry.get("writable", True)
        assert (row["refused"] == copy["refused"]) is (not row["writable"])
        channel = units.get(row["name"])
        if channel is not None and channel.unit:
            assert (row["unit"], row["unit_unknown"]) == (channel.unit, None)
        else:
            assert (row["unit"], row["unit_unknown"]) == (None, copy["unit_unknown"])
        assert row["description"] == (channel.description if channel else None)


def test_three_entries_give_three_rows(facts, reg) -> None:
    limits = payload.channel_limits(facts["three_limits"], reg)
    assert sorted(row["name"] for row in limits["rows"]) == sorted(THREE_LIMITS)
    refused = [row["name"] for row in limits["rows"] if row["refused"]]
    assert refused == ["LN:RF:KLY:01:PHASE:SP"]
    steps = {row["name"]: row["max_step"] for row in limits["rows"]}
    assert steps["BR:MAG:HCM:01:CURRENT:SP"] == 0.5


@pytest.mark.parametrize("mode", ["optional", "exclusive"])
def test_no_limits_file_shows_the_empty_state_of_its_mode(facts, reg, mode) -> None:
    fact = facts["no_limits"]
    fact = dataclasses.replace(fact, limits=dataclasses.replace(fact.limits, mode=mode))
    copy = _copy(reg, "channel-limits")
    limits = payload.channel_limits(fact, reg)
    assert limits["rows"] == []
    assert limits["empty"] == copy["empty"][mode]
    assert limits["mode_line"] == copy["unlisted"][mode]
    first = payload.overview(fact, reg=reg)["rows"][0]
    assert (first["count"], first["value"]) == (0, copy["empty"][mode])


def test_no_limits_render_from_its_config_under_each_mode(fixture_renders, tmp_path, reg) -> None:
    import shutil

    for mode in ("optional", "exclusive"):
        render = tmp_path / mode
        shutil.copytree(fixture_renders.no_limits, render, symlinks=True)
        config = _config(render)
        config["control_system"]["limits_checking"]["mode"] = mode
        (render / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
        limits = payload.channel_limits(read_render(render), reg)
        assert limits["empty"] == _copy(reg, "channel-limits")["empty"][mode]


def test_no_channel_database_hides_not_listed_and_units(facts, reg) -> None:
    fact = facts["no_channels"]
    assert not fact.channels.listable
    copy = _copy(reg, "channel-limits")
    three = dataclasses.replace(fact, limits=facts["three_limits"].limits)
    limits = payload.channel_limits(three, reg)
    assert limits["has_channel_database"] is False
    assert limits["words"]["not_listed"] is None
    assert {row["unit_unknown"] for row in limits["rows"]} == {copy["unit_unknown"]}
    assert {row["unit"] for row in limits["rows"]} == {None}
    assert payload.not_listed(three, "", 0, reg) == {
        "available": False,
        "total": 0,
        "offset": 0,
        "next_offset": None,
        "rows": [],
    }


def test_not_listed_pages_the_database_channels_outside_the_table(facts, reg) -> None:
    fact = facts["regular"]
    listed = {entry.address for entry in fact.limits.entries}
    first = payload.not_listed(fact, "hcm", 0, reg)
    expected = [
        c.address
        for c in fact.channels.channels
        if c.address not in listed and "hcm" in c.address.lower()
    ]
    assert first["total"] == len(expected) > NOT_LISTED_PAGE
    assert [row["name"] for row in first["rows"]] == expected[:NOT_LISTED_PAGE]
    assert first["next_offset"] == NOT_LISTED_PAGE
    last = payload.not_listed(
        fact, "HCM", (len(expected) - 1) // NOT_LISTED_PAGE * NOT_LISTED_PAGE, reg
    )
    assert last["next_offset"] is None
    assert last["rows"][-1]["name"] == expected[-1]
    assert not listed & {row["name"] for row in first["rows"]}


# ── checks and assistant ────────────────────────────────────────────────────


@pytest.mark.parametrize("name", _RENDERS)
def test_checks_match_the_render(name, facts, fixture_renders, reg) -> None:
    config = _config(getattr(fixture_renders, name))
    copy = _copy(reg, "checks")
    result = payload.checks(facts[name], reg)
    block = config["control_system"]["limits_checking"]
    assert result["limits"]["on"] is (block.get("enabled") is True)
    expected = copy["limits"][block["mode"]] if block.get("enabled") else copy["limits_off"]
    assert result["limits"]["value"] == expected
    review = config.get("code_review") or {}
    assert result["code_review"]["on"] is (review.get("enabled") is True)
    watchdogs = config.get("watchdogs") or {}
    assert result["watchdog"]["on"] is any(w.get("enabled") is True for w in watchdogs.values())
    assert result["intro"] == list(copy["intro"])


def test_code_review_on_serves_its_level_and_time_limit(facts, reg) -> None:
    config = dict(facts["regular"].config)
    config["code_review"] = {"enabled": True, "level": "flag", "time_limit": 90}
    fact = dataclasses.replace(facts["regular"], config=MappingProxyType(config))
    review = payload.checks(fact, reg)["code_review"]
    assert review["on"] is True
    assert review["value"] is None
    assert review["level"] == {"label": reg.keys["code_review.level"].label, "value": "flag"}
    assert review["time_limit"]["value"] == 90.0
    assert payload.overview(fact, reg=reg)["rows"][2]["code_review"] is True


def test_limits_off_reads_off(facts, reg) -> None:
    fact = facts["regular"]
    fact = dataclasses.replace(fact, limits=dataclasses.replace(fact.limits, enabled=False))
    copy = _copy(reg, "checks")
    assert payload.checks(fact, reg)["limits"]["value"] == copy["limits_off"]
    assert payload.channel_limits(fact, reg)["off"] == copy["limits_off"]


def test_watchdog_on(facts, reg) -> None:
    config = dict(facts["regular"].config)
    config["watchdogs"] = {"bypass": {"enabled": True}}
    fact = dataclasses.replace(facts["regular"], config=MappingProxyType(config))
    watchdog = payload.checks(fact, reg)["watchdog"]
    assert (watchdog["on"], watchdog["value"]) == (True, None)


@pytest.mark.parametrize("name", _RENDERS)
def test_assistant_lists_the_render(name, facts, reg) -> None:
    fact = facts[name]
    result = payload.assistant(fact, reg)
    assert [h["name"] for h in result["helpers"]] == [h.name for h in fact.helpers]
    assert [s["name"] for s in result["skills"]] == [s.name for s in fact.skills]
    assert [i["name"] for i in result["instructions"]["items"]] == [
        i.name for i in fact.instructions
    ]
    assert [i["body"] for i in result["instructions"]["items"]] == [
        i.body for i in fact.instructions
    ]
    assert result["instructions"]["line"] == _copy(reg, "assistant")["instructions"]


def test_only_the_person_skill_is_marked(facts, reg) -> None:
    mark = _copy(reg, "permissions")["login_only"]
    skills = {s["name"]: s for s in payload.assistant(facts["person"], reg)["skills"]}
    assert skills[PERSON_SKILL]["login_only"] == mark
    assert [n for n, s in skills.items() if s["login_only"]] == [PERSON_SKILL]
    regular = payload.assistant(facts["regular"], reg)["skills"]
    assert not [s for s in regular if s["login_only"]]


def test_the_settings_editing_skill_is_listed_only_for_the_admin(facts, reg) -> None:
    def names(name: str) -> set[str]:
        return {s["name"] for s in payload.assistant(facts[name], reg)["skills"]}

    assert "setup-mode" in names("admin")
    assert "setup-mode" not in names("regular")


def test_reaches_lines(facts, reg) -> None:
    copy = _copy(reg, "assistant")
    helpers = {h["name"]: h for h in payload.assistant(facts["regular"], reg)["helpers"]}
    pyat = helpers["pyat-specialist"]
    assert pyat["write_switch"] == ["Python runs"]
    assert pyat["follows_write_switch"] == copy["follows_write_switch"]
    assert pyat["no_machine_writes"] is None
    assert "Python runs" not in pyat["reaches"]
    finder = helpers["channel-finder"]
    assert finder["reaches"][0] == copy["reaches"]["channel-finder"]
    assert finder["no_machine_writes"] == copy["no_machine_writes"]


def test_an_unknown_server_on_a_helper_is_humanized(facts, reg) -> None:
    fact = facts["regular"]
    helper = dataclasses.replace(fact.helpers[0], tools=("mcp__beam_dump__open_valve", "Read"))
    fact = dataclasses.replace(fact, helpers=(helper,))
    assert payload.assistant(fact, reg)["helpers"][0]["reaches"] == ["Beam dump"]


# ── first screen and search ─────────────────────────────────────────────────


@pytest.mark.parametrize("name", _RENDERS)
def test_overview_has_the_five_rows(name, facts, reg) -> None:
    rows = payload.overview(facts[name], notes_count=0, reg=reg)["rows"]
    assert [row["label"] for row in rows] == [s.label for s in reg.sections]
    assert [row["id"] for row in rows] == [
        "channel-limits",
        "permissions",
        "checks",
        "notes",
        "assistant",
    ]
    asks = sum(
        r["asks"] for g in payload.permissions(facts[name], reg)["groups"] for r in g["rows"]
    )
    assert rows[1]["count"] == asks
    assert rows[3]["value"] == _copy(reg, "notes")["empty"]
    assert rows[4]["skills"] == len(facts[name].skills)


def test_search_index_carries_names_and_value_words_only(facts, reg) -> None:
    fact = facts["regular"]
    index = payload.search_index(fact, reg)
    assert [c["name"] for c in index["channels"]] == [e.address for e in fact.limits.entries]
    perms = _rows(payload.permissions(fact, reg))
    assert {p["label"]: p["value"] for p in index["permissions"]} == {
        label: row["value"] for label, row in perms.items()
    }
    assert [h["name"] for h in index["helpers"]] == [h.name for h in fact.helpers]
    assert [s["description"] for s in index["skills"]] == [s.description for s in fact.skills]
    words = {_copy(reg, "permissions")["asks"], _copy(reg, "permissions")["runs"]}
    assert {p["value"] for p in index["permissions"]} <= words


# ── secrets ─────────────────────────────────────────────────────────────────


def _marking_secret(reg: SettingsRegistry, dotted: str) -> SettingsRegistry:
    keys = dict(reg.keys)
    keys[dotted] = dataclasses.replace(keys[dotted], secret=True)
    return dataclasses.replace(reg, keys=MappingProxyType(keys))


@pytest.mark.parametrize(
    ("dotted", "build"),
    [
        ("approval.default_policy", payload.permissions),
        ("approval.enabled", payload.overview),
        ("control_system.limits_checking.mode", payload.channel_limits),
        ("code_review.level", payload.checks),
        ("watchdogs", payload.checks),
        ("approval.default_policy", payload.search_index),
    ],
)
def test_a_secret_marked_value_is_refused(facts, reg, dotted, build) -> None:
    secret = _marking_secret(reg, dotted)
    with pytest.raises(SecretValueRefused):
        build(facts["regular"], reg=secret)


def test_a_secret_ancestor_covers_the_tool_values(facts, reg) -> None:
    keys = dict(reg.keys)
    row = next(r for d, r in keys.items() if d.startswith("approval.tools.") and r.label)
    keys[row.dotted] = dataclasses.replace(row, secret=True)
    secret = dataclasses.replace(reg, keys=MappingProxyType(keys))
    short = row.dotted.rsplit(".", 1)[-1]
    tools = dict(facts["regular"].config["approval"]["tools"])
    tools[short] = "always"
    fact = _with_approval(facts["regular"], {"enabled": True, "tools": tools})
    with pytest.raises(SecretValueRefused):
        payload.permissions(fact, secret)


def test_the_packaged_registry_marks_no_served_key_secret(facts, reg) -> None:
    for name in _RENDERS:
        payload.overview(facts[name], reg=reg)
        payload.search_index(facts[name], reg)
