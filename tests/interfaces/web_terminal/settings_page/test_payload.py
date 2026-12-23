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
import re
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType

import pytest
import yaml

from osprey.interfaces.live_switches import (
    CODE_REVIEW_SWITCH,
    RECORD_NAME,
    WATCHDOG_SWITCH,
)
from osprey.interfaces.live_switches.store import Move, apply_move
from osprey.interfaces.web_terminal.safety_switches import (
    MemoryStore,
    SafetySwitches,
    ServiceStore,
)
from osprey.interfaces.web_terminal.settings_page import payload
from osprey.interfaces.web_terminal.settings_page.payload import (
    NOT_LISTED_PAGE,
    SecretValueRefused,
    humanize,
)
from osprey.interfaces.web_terminal.settings_page.render_reader import RenderFacts, read_render
from osprey.registry.mcp import FRAMEWORK_SERVERS
from osprey.settings_changes.judge import LIMITS_MODE
from osprey.settings_changes.line_words import text_target
from osprey.settings_changes.model import DecisionState, DraftedBy, Line, RequesterState
from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV, RequestStore, Side
from osprey.settings_registry import SettingsRegistry, packaged_manifest_path, registry
from osprey.settings_sources import SettingsSources, read_settings_sources

from .conftest import PERSON_CHOICE, PERSON_SKILL, THREE_LIMITS, FixtureRenders
from .test_no_ids_on_page import _leaks_in, _payloads, _strings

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


def _plain(value):
    if isinstance(value, Mapping):
        return {name: _plain(child) for name, child in value.items()}
    if isinstance(value, str):
        return value
    return [_plain(child) for child in value]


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
        on = approval.get("enabled", True) is not False
        word = {"refuse": "never", "skip": "runs"}.get(policy, "asks") if on else "runs"
        assert row["value"] == copy[word], label
        assert row["asks"] is (word == "asks"), label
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
        "PyAML corrections",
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
        ({"enabled": True, "tools": {"entry_create": "refuse"}}, "never"),
        ({"enabled": False, "tools": {"entry_create": "refuse"}}, "runs"),
    ],
    ids=[
        "approval-off",
        "selective-asks",
        "default-skip",
        "default-selective",
        "hook-default",
        "tool-skip",
        "tool-refuse",
        "refuse-under-approval-off",
    ],
)
def test_effective_value_follows_the_approval_hook(facts, reg, approval, expected) -> None:
    fact = _with_approval(facts["regular"], approval)
    assert _value_of(fact, reg, "entry_create") == _copy(reg, "permissions")[expected]


def test_a_refused_action_reads_never_runs_and_does_not_count_as_asking(facts, reg) -> None:
    copy = _copy(reg, "permissions")
    fact = _with_approval(
        facts["regular"], {"enabled": True, "default_policy": "always", "tools": {}}
    )
    asking = payload.overview(fact, reg=reg)["rows"][2]["count"]
    fact = _with_approval(
        facts["regular"],
        {"enabled": True, "default_policy": "always", "tools": {"entry_create": "refuse"}},
    )
    rows = [
        row
        for label, row in _rows(payload.permissions(fact, reg)).items()
        if _short_by_label(fact, reg).get(label) == "entry_create"
    ]
    assert [(row["value"], row["asks"]) for row in rows] == [(copy["never"], False)]
    assert payload.overview(fact, reg=reg)["rows"][2]["count"] == asking - 1


def test_the_policy_words_are_served_for_every_value(facts, reg) -> None:
    copy = _copy(reg, "permissions")
    words = payload.permissions(facts["regular"], reg)["policy_words"]
    assert words == {
        "refuse": copy["never"],
        "always": copy["asks"],
        "selective": copy["asks"],
        "skip": copy["runs"],
    }
    assert copy["never"] == "Never runs"


def test_approval_off_says_so_and_every_row_runs(facts, reg) -> None:
    copy = _copy(reg, "permissions")
    fact = _with_approval(facts["regular"], {"enabled": False})
    perms = payload.permissions(fact, reg)
    assert perms["approval_off"] == copy["approval_off"]
    assert {row["value"] for row in _rows(perms).values()} == {copy["runs"]}
    assert payload.overview(fact, reg=reg)["rows"][2]["count"] == 0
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


def test_no_limits_render_from_its_config_under_each_mode(fixture_renders, tmp_path, reg) -> None:
    import shutil

    for mode in ("optional", "exclusive"):
        render = tmp_path / mode
        shutil.copytree(fixture_renders.no_limits, render, symlinks=True)
        config = _config(render)
        config["control_system"]["limits_checking"]["mode"] = mode
        (render / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
        fact = read_render(render)
        copy = _copy(reg, "channel-limits")
        limits = payload.channel_limits(fact, reg)
        assert limits["rows"] == []
        assert limits["empty"] == copy["empty"][mode]
        assert limits["mode_line"] == copy["unlisted"][mode]
        first = payload.overview(fact, reg=reg)["rows"][1]
        assert (first["count"], first["value"]) == (0, copy["empty"][mode])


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
        "unknown": None,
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
    running = [name for name, w in watchdogs.items() if w.get("enabled") is True]
    assert [row["name"] for row in result["watchdog"]["rows"] if row["on"]] == running
    assert result["intro"] == list(copy["intro"])


def test_code_review_on_serves_its_level_and_time_limit(facts, reg) -> None:
    config = dict(facts["regular"].config)
    config["code_review"] = {"enabled": True, "level": "flag", "time_limit": 90}
    fact = dataclasses.replace(facts["regular"], config=MappingProxyType(config))
    review = payload.checks(fact, reg)["code_review"]
    assert review["on"] is True
    assert review["value"] is None
    assert review["level"]["label"] == reg.keys["code_review.level"].label
    assert review["level"]["value"] == "flag"
    viewed = payload.checks(fact, reg, login="admin")["code_review"]
    assert viewed["level"]["change"]["current"] == "flag"
    assert review["time_limit"]["value"] == 90.0
    assert payload.overview(fact, reg=reg)["rows"][3]["code_review"] is True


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
    rows = payload.checks(fact, reg)["watchdog"]["rows"]
    assert (rows[0]["name"], rows[0]["on"]) == ("bypass", True)


def test_the_watchdogs_group_has_a_count_and_no_value(facts, reg) -> None:
    group = payload.checks(facts["regular"], reg)["watchdog"]
    assert group["label"] == _copy(reg, "checks")["watchdogs"]["label"] == "Watchdogs"
    assert group["count"] == len(group["rows"]) >= 1
    # The summary row's value in the warning colour is gone.
    assert set(group) == {"label", "count", "rows"}


def test_every_shipped_watchdog_preset_has_its_one_sentence(reg) -> None:
    from importlib import resources

    presets = resources.files("osprey.profiles.presets.agent") / "watchdogs"
    names = sorted(p.name for p in presets.iterdir() if (p / "instructions.md").is_file())
    does = _copy(reg, "checks")["watchdogs"]["does"]
    assert names and set(names) <= set(does)
    for name in names:
        sentence = does[name]
        assert sentence and sentence.count(".") <= 1 and "\n" not in sentence


def test_each_watchdog_row_serves_its_sentence_and_its_text_to_every_login(facts, reg) -> None:
    fact = facts["regular"]
    assert "guard-circumvention" in fact.watchdogs_off
    copy = _copy(reg, "checks")["watchdogs"]
    preset = (
        files("osprey.profiles.presets.agent") / "watchdogs" / "guard-circumvention"
    ) / "instructions.md"
    body = preset.read_text(encoding="utf-8")
    for login in ("", _ADMIN):
        rows = payload.checks(fact, reg, login=login)["watchdog"]["rows"]
        row = next(r for r in rows if r["name"] == "guard-circumvention")
        assert row["does"] == copy["does"]["guard-circumvention"]
        text = row["text"]
        # A watchdog shipped switched off reads its package preset.
        assert text["body"] == body
        assert text["kind"] == "watchdog"
        assert text["title"] == text["name"] == row["label"] == "Guard circumvention"
        assert text["kind_word"] == copy["kind"]
        assert text["path"] == ["Checks", copy["label"]]
        assert text["header"]["does"] == row["does"]
        words = len(body.split())
        assert text["header"]["who"] == copy["who"]["off"].replace("{words}", payload._about(words))
        assert text["words"] == words
        assert text["parts"] == [
            {"name": "guard-circumvention", "shown": "text", "outline": payload._outline(body)}
        ]
        # Read-only: the text carries no change, whoever reads it.
        assert "change" not in text and all("change" not in part for part in text["parts"])
    assert "change" not in next(
        r
        for r in payload.checks(fact, reg)["watchdog"]["rows"]
        if r["name"] == "guard-circumvention"
    )


def test_a_running_watchdog_reads_the_renders_copy_of_its_text(facts, reg, tmp_path) -> None:
    own = tmp_path / "watchdogs" / "pace-check"
    own.mkdir(parents=True)
    (own / "instructions.md").write_text("# Pace check\n\nYou watch the pace.\n", encoding="utf-8")
    config = dict(facts["regular"].config)
    config["watchdogs"] = MappingProxyType({"pace-check": MappingProxyType({"enabled": True})})
    fact = dataclasses.replace(
        facts["regular"], config=MappingProxyType(config), render_dir=tmp_path
    )
    copy = _copy(reg, "checks")["watchdogs"]
    row = payload.checks(fact, reg)["watchdog"]["rows"][0]
    assert (row["name"], row["on"], row["label"]) == ("pace-check", True, "Pace check")
    assert row["text"]["body"] == "# Pace check\n\nYou watch the pace.\n"
    # A watchdog the deployment defines itself ships no sentence of its own.
    assert row["does"] == copy["does_other"]
    assert row["text"]["header"]["who"] == copy["who"]["on"].replace("{words}", "7")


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


#: The sections that are not a first-screen row: the first screen itself, and
#: the request rows no payload serves a value for yet.
_NOT_ROWS = frozenset({"first-screen", "requests", "incoming"})


@pytest.mark.parametrize("name", _RENDERS)
def test_overview_has_the_five_rows(name, facts, reg) -> None:
    rows = payload.overview(facts[name], notes_count=0, reg=reg)["rows"]
    assert [row["label"] for row in rows] == [
        s.label for s in reg.sections if s.id not in _NOT_ROWS
    ]
    # The Assistant is the first row of the first screen.
    assert [row["id"] for row in rows] == [
        "assistant",
        "channel-limits",
        "permissions",
        "checks",
        "notes",
    ]
    asks = sum(
        r["asks"] for g in payload.permissions(facts[name], reg)["groups"] for r in g["rows"]
    )
    assert rows[2]["count"] == asks
    assert rows[4]["value"] == _copy(reg, "notes")["empty"]
    assert rows[0]["skills"] == len(facts[name].skills)
    assert all(row["help"] == _copy(reg, row["id"])["help"] for row in rows)


def test_each_row_carries_its_sections_first_screen_words(facts, reg) -> None:
    rows = payload.overview(facts["regular"], notes_count=2, reg=reg)["rows"]
    for row in rows:
        assert row["copy"] == _plain(_copy(reg, row["id"])["first_screen"]), row["id"]


def test_the_first_screen_words_are_plain_json(facts, reg) -> None:
    first = payload.overview(facts["regular"], notes_count=0, reg=reg)
    index = payload.search_index(facts["regular"], reg)
    # Plain dicts, lists and strings only: the route returns them as JSON.
    assert json.loads(json.dumps(first)) == first
    assert json.loads(json.dumps(index["copy"])) == index["copy"]


def _leaves(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [leaf for child in value.values() for leaf in _leaves(child)]
    return [leaf for child in value for leaf in _leaves(child)]


@pytest.mark.parametrize("admin", [False, True])
def test_the_overview_serves_the_frame_words(facts, reg, admin) -> None:
    """The panel's own words come with the first screen, as the registry holds them."""
    served = payload.overview(
        facts["regular"], notes_count=0, reg=reg, login="carol" if admin else "alice", admin=admin
    )["frame"]
    assert served == _plain(_copy(reg, "first-screen")["frame"])
    # The header's path line: the word Settings returns to the overview, and
    # each step of the path is set off by the served separator.
    assert served["path"]["separator"] == "\u203a"
    assert served["path"]["home"]
    # The in-place editor asks before an unsaved change to a text is lost.
    assert served["unsaved"].endswith("?")
    assert "unsaved" in served["unsaved"]
    assert json.loads(json.dumps(served)) == served


def test_the_walk_reaches_the_frame_words(fixture_renders: FixtureRenders, tmp_path: Path) -> None:
    """Every frame word reaches the page through a payload the no-ids walk scans."""
    served = _payloads(read_render(fixture_renders.admin), tmp_path / "store")
    for part in ("overview", "overview-admin"):
        frame = served[part]["frame"]
        walked = {text for _, text in _strings(served[part])}
        assert set(_leaves(frame)) <= walked, part
        assert _leaks_in(part, {"frame": frame}) == []


def test_the_search_index_does_not_repeat_the_frame_words(facts, reg) -> None:
    assert "frame" not in payload.search_index(facts["regular"], reg)["copy"]


def _note_listing(*items: dict, past: bool = False) -> dict:
    """A notes listing shaped like the notes store's ``list_notes()``."""
    return {"items": list(items), "past_load_limit": past, "line_limit": 200}


def _entry_note(text: str, **fields) -> dict:
    return {
        "handle": f"{len(text):08x}:0",
        "kind": "entry",
        "text": text,
        "group": None,
        "read_when_relevant": False,
        "past_load_limit": False,
        "writer": None,
        "approved_by": None,
        "at": None,
    } | fields


def _topic_note(title: str, text: str, **fields) -> dict:
    return {
        "handle": "deadbeef",
        "kind": "topic",
        "title": title,
        "summary": "the hook",
        "text": text,
        "group": None,
        "read_when_relevant": True,
        "past_load_limit": False,
        "writer": None,
        "approved_by": None,
        "at": None,
    } | fields


def test_notes_with_no_notes_is_the_empty_sentence_and_no_items(reg) -> None:
    found = payload.notes(_note_listing(), reg)
    assert found["count"] == 0
    assert found["value"] == _copy(reg, "notes")["empty"]
    assert found["items"] == []
    assert found["warning"] is None


def test_notes_unknown_listing_has_no_count_and_no_sentence(reg) -> None:
    found = payload.notes(None, reg)
    assert found["count"] is None
    assert found["value"] is None
    assert found["items"] == []
    assert found["warning"] is None


def test_notes_serve_text_date_writer_and_flags(reg) -> None:
    listing = _note_listing(
        _entry_note("beam is at 1.9 GeV", writer="carol", at=1765459320),
        _entry_note("check the BPMs", writer="unrecorded-later", at=None),
    )
    found = payload.notes(listing, reg)
    assert found["count"] == 2
    assert found["value"] is None
    first, second = found["items"]
    assert first["text"] == "beam is at 1.9 GeV"
    assert first["at"] == 1765459320
    assert first["writer"] == "carol"
    assert first["approved_by"] is None
    assert first["read_when_relevant"] is False
    assert first["past_load_limit"] is False
    assert first["kind"] == "entry"
    assert second["text"] == "check the BPMs"


def test_notes_by_the_assistant_show_the_assistants_word_and_the_approver(reg) -> None:
    listing = _note_listing(
        _entry_note("saved by the agent", writer="assistant", approved_by="carol", at=1)
    )
    (item,) = payload.notes(listing, reg)["items"]
    assert item["writer"] == _copy(reg, "notes")["assistant"]
    assert item["approved_by"] == "carol"


def test_notes_with_no_record_show_no_writer(reg) -> None:
    (item,) = payload.notes(_note_listing(_entry_note("by hand")), reg)["items"]
    assert item["writer"] is None
    assert item["approved_by"] is None
    assert item["at"] is None


def test_notes_topic_note_is_read_when_relevant_with_its_title(reg) -> None:
    (item,) = payload.notes(_note_listing(_topic_note("Beam", "beam body")), reg)["items"]
    assert item["kind"] == "topic"
    assert item["title"] == "Beam"
    assert item["summary"] == "the hook"
    assert item["text"] == "beam body"
    assert item["read_when_relevant"] is True


def test_notes_past_the_load_limit_carry_the_plain_words_warning(reg) -> None:
    listing = _note_listing(
        _entry_note("early"), _entry_note("late", past_load_limit=True), past=True
    )
    found = payload.notes(listing, reg)
    assert found["warning"] == _copy(reg, "notes")["load_limit"]
    assert [i["past_load_limit"] for i in found["items"]] == [False, True]


def test_notes_within_the_load_limit_have_no_warning(reg) -> None:
    assert payload.notes(_note_listing(_entry_note("a")), reg)["warning"] is None


def test_notes_serve_no_file_name_or_path(reg) -> None:
    listing = _note_listing(
        _entry_note("a", writer="carol"),
        _topic_note("Beam", "body") | {"filename": "beam.md", "path": "/x/memory/beam.md"},
        past=True,
    )
    found = payload.notes(listing, reg)
    text = json.dumps(found)
    assert "beam.md" not in text
    assert "MEMORY.md" not in text
    assert "line_limit" not in text
    for item in found["items"]:
        assert not {"filename", "path", "file", "group"} & set(item)
        assert set(item) == {
            "handle",
            "kind",
            "title",
            "summary",
            "text",
            "at",
            "writer",
            "approved_by",
            "read_when_relevant",
            "past_load_limit",
        }


def test_notes_carry_the_sections_words_as_plain_json(reg) -> None:
    found = payload.notes(_note_listing(_entry_note("a")), reg)
    assert found["copy"] == _plain(_copy(reg, "notes"))
    assert json.loads(json.dumps(found)) == found


def test_notes_first_screen_row_counts_the_notes(facts, reg) -> None:
    rows = payload.overview(facts["regular"], notes_count=3, reg=reg)["rows"]
    row = next(r for r in rows if r["id"] == "notes")
    assert row["count"] == 3
    assert row["value"] is None
    assert "items" not in row


def test_the_search_index_carries_the_first_screens_words(facts, reg) -> None:
    words = payload.search_index(facts["regular"], reg)["copy"]
    first = next(s for s in reg.sections if s.id == "first-screen")
    assert words.pop("label") == first.label
    assert words == _plain({key: value for key, value in first.copy.items() if key != "frame"})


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


# ── change objects: what a login may propose (Decision 16) ─────────────────

#: The person fixture's login and the demo's admin login.
_ALICE = "alice"
_ADMIN = "admin"


def _environ(tmp_path: Path, admins: str = _ADMIN) -> dict[str, str]:
    """A terminal environment with a tray store root and an admin list."""
    root = tmp_path / "store"
    root.mkdir(exist_ok=True)
    return {STORE_ROOT_ENV: str(root), ADMINS_ENV: admins}


def _change_words() -> dict:
    manifest = yaml.safe_load(packaged_manifest_path().read_text(encoding="utf-8"))
    return manifest["change_copy"]


def _row_by_handle(perms: dict) -> dict[str, dict]:
    return {row["change"]["handle"]: row for group in perms["groups"] for row in group["rows"]}


def _assert_proposable(change: dict) -> None:
    assert change["may_propose"] is True
    assert "who_can_change" not in change


def _assert_not_proposable(change: dict, who: str) -> None:
    assert "may_propose" not in change
    assert change["assistant_may_draft"] is False
    assert change["who_can_change"] == _change_words()["who_can_change"][who]


def _keys(value) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for child in value.values() for key in _keys(child)}
    if isinstance(value, list):
        return {key for child in value for key in _keys(child)}
    return set()


def _changes_under(value) -> list:
    """Every value served under a ``change`` key."""
    if isinstance(value, dict):
        own = [value["change"]] if "change" in value else []
        return own + [found for child in value.values() for found in _changes_under(child)]
    if isinstance(value, list):
        return [found for child in value for found in _changes_under(child)]
    return []


def test_a_payload_built_for_no_login_carries_no_change_object(facts, reg) -> None:
    fact = facts["person"]
    served = [
        payload.permissions(fact, reg),
        payload.checks(fact, reg),
        payload.channel_limits(fact, reg),
        payload.not_listed(fact, "", 0, reg),
    ]
    assert "change" not in _keys(served)
    # A text's part carries its change flag, a word or None, never a change object.
    flags = _changes_under(payload.assistant(fact, reg))
    assert flags
    assert all(flag in {"changed", None} for flag in flags)
    assert "skill_candidates" not in payload.assistant(fact, reg)


def test_every_permission_row_carries_a_change_object_with_its_handle(facts, reg) -> None:
    perms = payload.permissions(facts["person"], reg, login=_ALICE)
    for group in perms["groups"]:
        for row in group["rows"]:
            change = row["change"]
            assert change["handle"].startswith("approval.tools.")
            assert change["type"] == "enum"
            assert change["takes_effect"] == "rebuild"
            assert set(change) >= {
                "handle",
                "type",
                "values",
                "current",
                "assistant_may_draft",
                "takes_effect",
                "direction",
                "strict",
                "acts_outside",
            }


def test_a_person_proposes_their_own_approval_choice_always_or_skip(facts, reg) -> None:
    rows = _row_by_handle(payload.permissions(facts["person"], reg, login=_ALICE))
    change = rows[PERSON_CHOICE]["change"]
    _assert_proposable(change)
    assert change["values"] == ["refuse", "always", "skip"]
    assert change["current"] == "skip"
    assert change["direction"] == {"kind": "strict-first", "value": None}


def test_a_login_with_no_person_file_is_told_why_on_a_per_login_row(facts, reg) -> None:
    rows = _row_by_handle(payload.permissions(facts["regular"], reg, login="nobody"))
    for row in rows.values():
        change = row["change"]
        _assert_not_proposable(change, "access_level")
        assert change["person_file"] is False
        assert change["person_file_reason"] == _change_words()["faults"]["no_person_file"]


def test_an_unlisted_app_tool_shown_with_its_panel_carries_a_change_object(facts, reg) -> None:
    fact = dataclasses.replace(
        facts["person"],
        approval_tools=(*facts["person"].approval_tools, "mcp__magnets__ramp_supply"),
    )
    row = _rows(payload.permissions(fact, reg, login=_ALICE))["Ramp supply"]
    assert row["change"]["handle"] == "approval.tools.ramp_supply"
    _assert_proposable(row["change"])
    assert row["change"]["values"] == ["refuse", "always", "skip"]


def test_assistant_may_draft_only_where_the_login_has_a_tray(facts, reg, tmp_path) -> None:
    without = _row_by_handle(payload.permissions(facts["person"], reg, login=_ALICE))
    assert without[PERSON_CHOICE]["change"]["assistant_may_draft"] is False
    environ = _environ(tmp_path)
    with_tray = _row_by_handle(
        payload.permissions(facts["person"], reg, login=_ALICE, environ=environ)
    )
    assert with_tray[PERSON_CHOICE]["change"]["assistant_may_draft"] is True


def test_approval_choices_are_no_choice_under_approval_off(facts, reg) -> None:
    fact = _with_approval(facts["person"], {"enabled": False})
    for row in _row_by_handle(payload.permissions(fact, reg, login=_ALICE)).values():
        _assert_not_proposable(row["change"], "access_level")


def _with_sources(fact: RenderFacts, keys: dict) -> RenderFacts:
    sources = SettingsSources(keys=MappingProxyType(keys), person_skills={}, watchdogs_off={})
    return dataclasses.replace(fact, sources=sources)


def test_a_tier_scoped_row_set_by_an_access_level_is_not_proposable(facts, reg) -> None:
    fact = _with_sources(facts["regular"], {LIMITS_MODE: ("tiers/operator.yml",)})
    limits = payload.checks(fact, reg, login=_ADMIN)["limits"]
    assert limits["change"]["handle"] == LIMITS_MODE
    _assert_not_proposable(limits["change"], "access_level")


def test_a_tier_scoped_row_the_profile_sets_is_proposable(facts, reg) -> None:
    fact = _with_sources(facts["regular"], {LIMITS_MODE: ("profile.yml:12",)})
    change = payload.checks(fact, reg, login=_ADMIN)["limits"]["change"]
    _assert_proposable(change)
    assert change["values"] == ["exclusive", "optional"]
    assert change["current"] == payload.checks(fact, reg)["limits"]["mode"]
    assert change["strict"] is True


def test_code_review_rows_carry_change_objects(facts, reg) -> None:
    review = payload.checks(facts["regular"], reg, login=_ADMIN)["code_review"]
    assert review["change"]["handle"] == "code_review.enabled"
    assert review["change"]["current"] is review["on"]
    assert review["level"]["change"]["handle"] == "code_review.level"
    assert review["level"]["change"]["values"] == ["flag", "block"]
    assert review["time_limit"]["change"]["direction"] == {"kind": "range", "value": "high-safe"}
    for change in (review["change"], review["level"]["change"], review["time_limit"]["change"]):
        _assert_proposable(change)


def test_a_switched_off_watchdog_is_listed_off_with_a_turn_on_change(facts, reg) -> None:
    fact = facts["regular"]
    assert "guard-circumvention" in fact.watchdogs_off
    checked = payload.checks(fact, reg, login=_ADMIN)
    rows = {row["name"]: row for row in checked["watchdog"]["rows"]}
    row = rows["guard-circumvention"]
    assert row["on"] is False
    assert row["change"]["handle"] == "watchdogs.guard-circumvention.enabled"
    assert row["change"]["current"] is False
    assert row["change"]["direction"] == {"kind": "safe", "value": True}
    _assert_proposable(row["change"])


def test_a_running_watchdog_is_listed_on_with_a_turn_off_change(facts, reg) -> None:
    config = dict(facts["regular"].config)
    config["watchdogs"] = MappingProxyType({"pace-check": MappingProxyType({"enabled": True})})
    fact = dataclasses.replace(facts["regular"], config=MappingProxyType(config))
    rows = payload.checks(fact, reg, login=_ADMIN)["watchdog"]["rows"]
    assert rows[0]["name"] == "pace-check"
    assert rows[0]["on"] is True
    assert rows[0]["change"]["handle"] == "watchdogs.pace-check.enabled"
    assert rows[0]["change"]["current"] is True
    _assert_proposable(rows[0]["change"])
    # The switched-off ones follow the running ones.
    assert [row["on"] for row in rows] == sorted((row["on"] for row in rows), reverse=True)


def _watchdog_row(fact, reg, name: str) -> dict:
    rows = payload.checks(fact, reg, login=_ADMIN)["watchdog"]["rows"]
    return next(row for row in rows if row["name"] == name)


def test_a_switched_off_shipped_watchdog_reads_its_preset_heading(facts, reg) -> None:
    fact = facts["regular"]
    assert "guard-circumvention" in fact.watchdogs_off
    row = _watchdog_row(fact, reg, "guard-circumvention")
    assert row["on"] is False
    assert row["label"] == "Guard circumvention"
    assert row["label"] != row["name"]


def test_a_running_shipped_watchdog_reads_its_preset_heading(facts, reg) -> None:
    config = dict(facts["regular"].config)
    config["watchdogs"] = MappingProxyType(
        {"guard-circumvention": MappingProxyType({"enabled": True})}
    )
    fact = dataclasses.replace(facts["regular"], config=MappingProxyType(config))
    row = _watchdog_row(fact, reg, "guard-circumvention")
    assert row["on"] is True
    assert row["label"] == "Guard circumvention"
    assert row["label"] != row["name"]


def test_a_profile_defined_watchdog_reads_its_humanized_name(facts, reg) -> None:
    config = dict(facts["regular"].config)
    config["watchdogs"] = MappingProxyType({"beam-loss_check": MappingProxyType({"enabled": True})})
    fact = dataclasses.replace(facts["regular"], config=MappingProxyType(config))
    assert _watchdog_row(fact, reg, "beam-loss_check")["label"] == "Beam loss check"


def test_every_limits_row_carries_its_entry_as_a_change(facts, reg) -> None:
    limits = payload.channel_limits(facts["three_limits"], reg, login=_ADMIN)
    assert limits["rows"]
    for row in limits["rows"]:
        change = row["change"]
        assert change["handle"] == f"limits:{row['name']}"
        assert change["type"] == "limits"
        assert change["current"] == {
            "min_value": row["min"],
            "max_value": row["max"],
            "max_step": row["max_step"],
            "writable": row["writable"],
        }
        assert change["direction"]["min_value"] == {"kind": "range", "value": "high-safe"}
        assert change["direction"]["writable"] == {"kind": "safe", "value": False}
        _assert_proposable(change)


def test_a_channel_the_table_does_not_list_carries_an_add_change(facts, reg) -> None:
    rows = payload.not_listed(facts["regular"], "", 0, reg, login=_ADMIN)["rows"]
    assert rows
    for row in rows:
        assert row["change"]["handle"] == f"limits:{row['name']}"
        assert row["change"]["current"] is None


# ── channels the table does not list (C-channel) ───────────────────────────

#: A channel name no fixture render's table or channel database has.
_UNKNOWN = "XX:NOWHERE:01:SP"


def _unlisted_database_channel(fact: RenderFacts) -> str:
    listed = {entry.address for entry in fact.limits.entries}
    return next(c.address for c in fact.channels.channels if c.address not in listed)


def test_channel_limits_serves_the_add_and_unknown_words(facts, reg) -> None:
    copy = _copy(reg, "channel-limits")
    assert copy["add_channel"] == "Add a channel"
    assert copy["unknown_channel"]
    for name in ("regular", "no_channels"):
        words = payload.channel_limits(facts[name], reg)["words"]
        assert words["add_channel"] == copy["add_channel"]
        assert words["unknown_channel"] == copy["unknown_channel"]


def test_the_search_index_channels_carry_the_limits_change_for_a_login(
    facts, reg, tmp_path
) -> None:
    fact = facts["three_limits"]
    environ = _environ(tmp_path)
    index = payload.search_index(fact, reg, login=_ADMIN, environ=environ)
    rows = payload.channel_limits(fact, reg, login=_ADMIN, environ=environ)["rows"]
    assert [c["name"] for c in index["channels"]] == [row["name"] for row in rows]
    for answer, row in zip(index["channels"], rows, strict=True):
        assert answer["change"] == row["change"]
        assert answer["change"]["handle"] == f"limits:{answer['name']}"
        _assert_proposable(answer["change"])
    assert all("change" not in c for c in payload.search_index(fact, reg)["channels"])


def test_not_listed_serves_an_unknown_name_flagged_with_its_add_change(facts, reg) -> None:
    copy = _copy(reg, "channel-limits")
    page = payload.not_listed(facts["regular"], f"  {_UNKNOWN} ", 0, reg, login=_ADMIN)
    assert page["available"] is True
    assert page["rows"] == []
    unknown = page["unknown"]
    assert unknown["name"] == _UNKNOWN
    assert unknown["unknown"] == copy["unknown_channel"]
    assert unknown["unit"] is None
    assert unknown["unit_unknown"] == copy["unit_unknown"]
    assert unknown["change"]["handle"] == f"limits:{_UNKNOWN}"
    assert unknown["change"]["current"] is None
    _assert_proposable(unknown["change"])
    assert "change" not in payload.not_listed(facts["regular"], _UNKNOWN, 0, reg)["unknown"]


def test_an_unknown_name_is_served_without_a_channel_database(facts, reg) -> None:
    fact = dataclasses.replace(facts["no_channels"], limits=facts["three_limits"].limits)
    assert not fact.channels.listable
    page = payload.not_listed(fact, _UNKNOWN, 0, reg, login=_ADMIN)
    assert page["available"] is False
    assert page["rows"] == []
    assert page["unknown"]["name"] == _UNKNOWN
    assert page["unknown"]["unknown"] == _copy(reg, "channel-limits")["unknown_channel"]
    _assert_proposable(page["unknown"]["change"])
    listed = next(iter(THREE_LIMITS))
    assert payload.not_listed(fact, listed, 0, reg, login=_ADMIN)["unknown"] is None


def test_a_database_channel_or_a_listed_one_is_not_unknown(facts, reg) -> None:
    fact = facts["three_limits"]
    known = _unlisted_database_channel(fact)
    page = payload.not_listed(fact, known, 0, reg, login=_ADMIN)
    assert page["unknown"] is None
    assert known in [row["name"] for row in page["rows"]]
    assert {row["unknown"] for row in page["rows"]} == {None}
    for listed in THREE_LIMITS:
        assert payload.not_listed(fact, listed, 0, reg, login=_ADMIN)["unknown"] is None


@pytest.mark.parametrize("query", ["", "   ", "BR:MAG:*", "SR:A,SR:B", "SR:A SR:B", "SR:[AB]"])
def test_a_name_that_is_not_one_channel_is_never_unknown(facts, reg, query) -> None:
    assert payload.not_listed(facts["regular"], query, 0, reg, login=_ADMIN)["unknown"] is None
    assert payload.unlisted_channel(facts["regular"], query, reg, login=_ADMIN) is None


def test_unlisted_channel_looks_a_name_up_exactly(facts, reg) -> None:
    fact = facts["three_limits"]
    listed = {entry.address for entry in fact.limits.entries}
    unlisted = [c.address for c in fact.channels.channels if c.address not in listed]
    assert len(unlisted) > NOT_LISTED_PAGE, "the lookup must reach past the first page"
    last = unlisted[-1]
    row = payload.unlisted_channel(fact, last, reg, login=_ADMIN)
    assert row is not None
    assert row["name"] == last
    assert row["unknown"] is None
    assert row["change"]["handle"] == f"limits:{last}"
    assert row["change"]["current"] is None
    _assert_proposable(row["change"])
    assert payload.unlisted_channel(fact, last.lower(), reg)["unknown"] is not None
    for name in listed:
        assert payload.unlisted_channel(fact, name, reg, login=_ADMIN) is None
    unknown = payload.unlisted_channel(fact, _UNKNOWN, reg, login=_ADMIN)
    assert unknown["unknown"] == _copy(reg, "channel-limits")["unknown_channel"]
    _assert_proposable(unknown["change"])


def test_a_skill_for_every_login_is_the_admins_to_change(facts, reg, tmp_path) -> None:
    fact = facts["regular"]
    assert fact.skills
    skills = payload.assistant(fact, reg, login="nobody", environ=_environ(tmp_path))["skills"]
    for skill in skills:
        assert skill["change"]["handle"] == f"skills:{skill['name']}"
        assert skill["change"]["current"] is True
        _assert_not_proposable(skill["change"], "admin")
    as_admin = payload.assistant(fact, reg, login=_ADMIN, environ=_environ(tmp_path))["skills"]
    for skill in as_admin:
        _assert_proposable(skill["change"])


def test_a_person_skill_is_the_persons_to_turn_off(facts, reg) -> None:
    skills = {s["name"]: s for s in payload.assistant(facts["person"], reg, login=_ALICE)["skills"]}
    change = skills[PERSON_SKILL]["change"]
    assert change["handle"] == f"person-skill:{PERSON_SKILL}"
    _assert_proposable(change)


def test_skill_candidates_are_library_skills_the_render_does_not_carry(facts, reg) -> None:
    from osprey.cli.templates.artifact_library import list_artifacts

    fact = facts["person"]
    carried = {skill.name for skill in fact.skills}
    candidates = payload.assistant(fact, reg, login=_ALICE)["skill_candidates"]
    names = [candidate["name"] for candidate in candidates]
    assert names
    assert set(names) <= set(list_artifacts("skills")) - carried
    for candidate in candidates:
        change = candidate["change"]
        assert change["handle"] == f"person-skill:{candidate['name']}"
        assert change["current"] is False
        _assert_proposable(change)


def test_skill_candidates_say_why_a_login_with_no_person_file_cannot_add_one(facts, reg) -> None:
    candidates = payload.assistant(facts["regular"], reg, login="nobody")["skill_candidates"]
    assert candidates
    for candidate in candidates:
        _assert_not_proposable(candidate["change"], "access_level")
        assert candidate["change"]["person_file"] is False


# ── first-screen change facts and the request rows ─────────────────────────


def test_no_tray_and_no_admin_are_said() -> None:
    changes = payload.changes(login=_ALICE)
    words = _change_words()
    assert changes["can_stage"] is False
    assert changes["no_tray"] == words["no_tray"]
    assert changes["can_send"] is False
    assert changes["admin_present"] is False
    assert changes["no_admin"] == words["no_admin"]
    assert changes["copy"]["who_can_change"] == words["who_can_change"]
    assert "provisional" not in changes["copy"]


def test_a_tray_and_an_admin_let_the_login_stage_and_send(tmp_path) -> None:
    changes = payload.changes(login=_ALICE, environ=_environ(tmp_path, "carol, dave"))
    assert changes["can_stage"] is True
    assert changes["no_tray"] is None
    assert changes["can_send"] is True
    assert changes["admins"] == ["carol", "dave"]
    assert changes["no_admin"] is None


def test_a_tray_without_an_admin_stages_but_cannot_send(tmp_path) -> None:
    changes = payload.changes(login=_ALICE, environ=_environ(tmp_path, ""))
    assert changes["can_stage"] is True
    assert changes["can_send"] is False
    assert changes["no_admin"] == _change_words()["no_admin"]


def _overview_ids(fact, reg, **kw) -> list[str]:
    return [row["id"] for row in payload.overview(fact, notes_count=0, reg=reg, **kw)["rows"]]


def test_a_login_with_no_requests_has_no_requests_row(facts, reg, tmp_path) -> None:
    ids = _overview_ids(facts["person"], reg, login=_ALICE, environ=_environ(tmp_path))
    assert "requests" not in ids
    assert "incoming" not in ids


def test_a_login_with_requests_has_its_requests_row(facts, reg, tmp_path) -> None:
    environ = _environ(tmp_path)
    _seed_sent(environ)
    rows = payload.overview(facts["person"], notes_count=0, reg=reg, login=_ALICE, environ=environ)[
        "rows"
    ]
    row = next(row for row in rows if row["id"] == "requests")
    assert row["counts"] == {"sent": 2, "accepted": 0, "declined": 0, "in_pull_request": 0}
    assert row["copy"] == _plain(_copy(reg, "requests")["first_screen"])
    assert "incoming" not in [row["id"] for row in rows]


def test_the_admin_shows_incoming_in_place_of_its_own_requests(facts, reg, tmp_path) -> None:
    ids = _overview_ids(facts["admin"], reg, login=_ADMIN, environ=_environ(tmp_path), admin=True)
    assert "incoming" in ids
    assert "requests" not in ids


def test_without_a_tray_there_are_no_request_rows(facts, reg) -> None:
    assert "requests" not in _overview_ids(facts["person"], reg, login=_ALICE)
    assert "incoming" not in _overview_ids(facts["admin"], reg, login=_ADMIN, admin=True)


def _seed_sent(environ: dict[str, str]) -> None:
    store = RequestStore(environ[STORE_ROOT_ENV], _ALICE)
    loosen = Line.draft(PERSON_CHOICE, "always", "skip", marks={"loosens"})
    tighten = Line.draft("approval.tools.entry_create", "skip", "always", marks={"tightens"})
    store.put_line(_ALICE, loosen, by=DraftedBy.PERSON)
    store.put_line(_ALICE, tighten, by=DraftedBy.PERSON)
    store.send(_ALICE)


def test_the_requests_row_counts_the_logins_sent_lines(facts, reg, tmp_path) -> None:
    environ = _environ(tmp_path)
    _seed_sent(environ)
    rows = payload.overview(facts["person"], reg=reg, login=_ALICE, environ=environ)["rows"]
    row = next(row for row in rows if row["id"] == "requests")
    assert row["count"] == 2
    assert row["counts"]["sent"] == 2
    assert row["value"] is None


def _accept_all(environ: dict[str, str]) -> None:
    admin_store = RequestStore(environ[STORE_ROOT_ENV], _ADMIN, admin=True)
    for filed in admin_store.incoming():
        for line in filed.request.lines:
            admin_store.transition(
                Side.DECISION,
                filed.request.id,
                line.id,
                RequesterState.SENT,
                DecisionState.ACCEPTED,
                _ADMIN,
            )


def test_the_requests_row_counts_the_logins_accepted_lines(facts, reg, tmp_path) -> None:
    environ = _environ(tmp_path)
    _seed_sent(environ)
    _accept_all(environ)
    rows = payload.overview(facts["person"], reg=reg, login=_ALICE, environ=environ)["rows"]
    row = next(row for row in rows if row["id"] == "requests")
    assert row["count"] == 2
    assert row["counts"] == {"sent": 0, "accepted": 2, "declined": 0, "in_pull_request": 0}
    assert row["value"] is None
    assert row["copy"] == _plain(_copy(reg, "requests")["first_screen"])


def test_an_unreadable_store_leaves_the_request_rows_unknown(
    facts, reg, tmp_path, monkeypatch
) -> None:
    def unreadable(*_args, **_kwargs):
        raise OSError("store unreadable")

    monkeypatch.setattr(payload, "_store", unreadable)
    environ = _environ(tmp_path)
    mine = payload.overview(facts["person"], reg=reg, login=_ALICE, environ=environ)["rows"]
    requests = next(row for row in mine if row["id"] == "requests")
    assert (requests["count"], requests["counts"], requests["value"]) == (None, None, None)
    theirs = payload.overview(facts["admin"], reg=reg, login=_ADMIN, environ=environ, admin=True)[
        "rows"
    ]
    incoming = next(row for row in theirs if row["id"] == "incoming")
    assert (incoming["count"], incoming["loosens"], incoming["accepted"], incoming["value"]) == (
        None,
        None,
        None,
        None,
    )


def test_the_incoming_requests_row_counts_the_lines_waiting_and_those_that_loosen(
    facts, reg, tmp_path
) -> None:
    environ = _environ(tmp_path)
    _seed_sent(environ)
    rows = payload.overview(facts["admin"], reg=reg, login=_ADMIN, environ=environ, admin=True)[
        "rows"
    ]
    row = next(row for row in rows if row["id"] == "incoming")
    assert row["count"] == 2
    assert row["loosens"] == 1
    assert row["value"] is None
    assert row["copy"] == _plain(_copy(reg, "incoming")["first_screen"])


def test_the_incoming_requests_row_counts_the_accepted_lines_not_yet_in_a_pull_request(
    facts, reg, tmp_path
) -> None:
    environ = _environ(tmp_path)
    _seed_sent(environ)
    _accept_all(environ)
    rows = payload.overview(facts["admin"], reg=reg, login=_ADMIN, environ=environ, admin=True)[
        "rows"
    ]
    row = next(row for row in rows if row["id"] == "incoming")
    assert row["count"] == 0
    assert row["accepted"] == 2
    assert row["value"] is None


def test_the_incoming_requests_row_reads_empty_with_nothing_waiting_and_nothing_accepted(
    facts, reg, tmp_path
) -> None:
    rows = payload.overview(
        facts["admin"], reg=reg, login=_ADMIN, environ=_environ(tmp_path), admin=True
    )["rows"]
    row = next(row for row in rows if row["id"] == "incoming")
    assert (row["count"], row["accepted"]) == (0, 0)
    assert row["value"] == _copy(reg, "incoming")["empty"]


# ── live switches: the admin's own banner and switches, each check's state ──

_CAROL = "carol"
#: 14:02 on a fixed day, so every epoch below is exact.
_NOW = 1_800_000_000.0


def _live_words(reg: SettingsRegistry) -> Mapping:
    return _copy(reg, "checks")["live_switches"]


def _live_registry(store, *, clock=lambda: _NOW) -> SafetySwitches:
    switches = SafetySwitches(store, clock=clock)
    switches.register(WATCHDOG_SWITCH, "Safety watchdog")
    switches.register(CODE_REVIEW_SWITCH, "Code review")
    return switches


def _carol_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "live_switches" / _CAROL
    directory.mkdir(parents=True)
    return directory


def _service_off(tmp_path: Path, name: str, *, reason=None, hours=None) -> SafetySwitches:
    directory = _carol_dir(tmp_path)
    apply_move(directory, Move(name, "off", reason=reason, hours=hours), by=_CAROL, now=_NOW)
    return _live_registry(ServiceStore(directory))


def _admin_overview(fact, reg, switches, **kw) -> dict:
    return payload.overview(
        fact, notes_count=0, reg=reg, login=_CAROL, admin=True, switches=switches, **kw
    )


def _live_row(view: dict) -> dict:
    return view["live"]


def test_a_regular_login_has_no_banner_and_no_live_switches(facts, reg) -> None:
    switches = _live_registry(MemoryStore())
    switches.set(CODE_REVIEW_SWITCH, on=False, by=_CAROL)
    view = payload.overview(
        facts["regular"], notes_count=0, reg=reg, login=_ALICE, admin=False, switches=switches
    )
    assert "banner" not in view
    assert "live" not in view
    assert "live-switches" not in [row["id"] for row in view["rows"]]


def test_no_registry_means_no_banner_and_no_live_switches(facts, reg) -> None:
    view = payload.overview(facts["admin"], notes_count=0, reg=reg, login=_CAROL, admin=True)
    assert "banner" not in view
    assert "live" not in view


def test_the_first_screen_has_no_live_switches_row(facts, reg) -> None:
    """The switches live under their checks; the first screen lists no page of them."""
    view = _admin_overview(facts["admin"], reg, _live_registry(MemoryStore()))
    assert "live-switches" not in [row["id"] for row in view["rows"]]
    live = _live_row(view)
    assert live["copy"] == _plain(_live_words(reg))
    # A switch goes by its check's own name, the one it was registered under.
    assert [s["label"] for s in live["switches"]] == ["Safety watchdog", "Code review"]


def test_live_switches_are_marked_live_and_carry_no_change_object(facts, reg) -> None:
    switches = _live_registry(MemoryStore())
    switches.set(CODE_REVIEW_SWITCH, on=False, by=_CAROL)
    row = _live_row(_admin_overview(facts["admin"], reg, switches, environ={}))
    assert "change" not in row
    for switch in row["switches"]:
        assert switch["takes_effect"] == "live"
        assert switch["live"] == _live_words(reg)["live"]
        assert "change" not in switch
    by_name = {s["name"]: s for s in row["switches"]}
    assert by_name[CODE_REVIEW_SWITCH]["on"] is False
    assert (
        by_name[CODE_REVIEW_SWITCH]["meanwhile"]
        == _live_words(reg)["meanwhile"][CODE_REVIEW_SWITCH]
    )
    assert by_name[WATCHDOG_SWITCH]["on"] is True


def test_nothing_off_serves_no_banner(facts, reg, tmp_path) -> None:
    view = _admin_overview(facts["admin"], reg, _live_registry(ServiceStore(_carol_dir(tmp_path))))
    assert view["banner"] is None


def test_an_open_ended_off_with_no_reason_reads_set_by_and_nothing_more(
    facts, reg, tmp_path
) -> None:
    banner = _admin_overview(facts["admin"], reg, _service_off(tmp_path, CODE_REVIEW_SWITCH))[
        "banner"
    ]
    words = _live_words(reg)["banner"]
    assert banner["unreadable"] is None
    assert banner["bare_launch"] is None
    assert banner["off"] == [
        {
            "label": "Code review",
            "off": words["off"],
            "set_by": words["set_by"],
            "by": _CAROL,
            "at": _NOW,
        }
    ]
    # An open-ended off has no "until" clause, and no reason clause without a reason.
    assert "until" not in banner["off"][0]
    assert "reason" not in banner["off"][0]


def test_an_off_with_an_end_time_and_a_reason_names_both(facts, reg, tmp_path) -> None:
    switches = _service_off(tmp_path, WATCHDOG_SWITCH, reason="beam study", hours=2)
    (entry,) = _admin_overview(facts["admin"], reg, switches)["banner"]["off"]
    assert entry["until_word"] == _live_words(reg)["banner"]["until"]
    assert entry["until"] == _NOW + 2 * 3600
    assert entry["reason"] == "beam study"


def test_a_blank_reason_is_no_reason(facts, reg) -> None:
    switches = _live_registry(MemoryStore())
    switches.set(CODE_REVIEW_SWITCH, on=False, by=_CAROL, reason="   ")
    (entry,) = _admin_overview(facts["admin"], reg, switches)["banner"]["off"]
    assert "reason" not in entry


def test_a_passed_end_time_reads_on_and_serves_no_banner(facts, reg, tmp_path) -> None:
    directory = _carol_dir(tmp_path)
    apply_move(directory, Move(CODE_REVIEW_SWITCH, "off", hours=1), by=_CAROL, now=_NOW)
    switches = _live_registry(ServiceStore(directory), clock=lambda: _NOW + 7200)
    view = _admin_overview(facts["admin"], reg, switches)
    assert view["banner"] is None
    assert all(s["on"] for s in _live_row(view)["switches"])


def test_an_unreadable_store_says_so_and_serves_no_stale_state(facts, reg, tmp_path) -> None:
    switches = _service_off(tmp_path, CODE_REVIEW_SWITCH, reason="beam study")
    (tmp_path / "live_switches" / _CAROL / RECORD_NAME).write_text("{not json", encoding="utf-8")
    switches.refresh()
    view = _admin_overview(facts["admin"], reg, switches)
    banner = view["banner"]
    assert banner["unreadable"] == _live_words(reg)["banner"]["unreadable"]
    assert banner["off"] == []
    for switch in _live_row(view)["switches"]:
        assert switch["on"] is True
        assert switch["unreadable"] is True
        assert (switch["off_by"], switch["off_at"], switch["reason"], switch["until"]) == (
            None,
            None,
            None,
            None,
        )
    assert "beam study" not in json.dumps(view)


def test_the_bare_launch_sentence_comes_only_with_the_memory_backend(facts, reg, tmp_path) -> None:
    memory = _live_registry(MemoryStore())
    memory.set(CODE_REVIEW_SWITCH, on=False, by=_CAROL)
    bare = _admin_overview(facts["admin"], reg, memory)["banner"]
    assert bare["bare_launch"] == _live_words(reg)["banner"]["bare_launch"]
    service = _admin_overview(facts["admin"], reg, _service_off(tmp_path, CODE_REVIEW_SWITCH))
    assert service["banner"]["bare_launch"] is None


def test_the_payload_serves_no_history_and_no_write_stop(facts, reg) -> None:
    switches = _live_registry(MemoryStore())
    switches.set(CODE_REVIEW_SWITCH, on=False, by=_CAROL)
    view = _admin_overview(facts["admin"], reg, switches)
    assert "entries" not in _live_row(view)
    text = json.dumps(view).lower()
    assert "all writes off" not in text
    assert "write_stop" not in text


def _state_words(reg: SettingsRegistry) -> Mapping:
    return _copy(reg, "checks")["state"]


def _review(fact, on: bool):
    """*fact* with code review on or off in its build."""
    config = dict(fact.config)
    config["code_review"] = {**config.get("code_review", {}), "enabled": on}
    return dataclasses.replace(fact, config=config)


def test_every_check_has_one_state_on_when_nothing_holds_it_off(facts, reg) -> None:
    fact = _review(facts["admin"], True)
    served = payload.checks(fact, reg, switches=_live_registry(MemoryStore()))
    words = _state_words(reg)
    assert served["code_review"]["on"] is True
    assert served["code_review"]["state"] == {"kind": "on", "value": words["on"]}
    for row in served["watchdog"]["rows"]:
        kind = "on" if row["on"] else "build"
        assert row["state"] == {"kind": kind, "value": words[kind]}


def test_a_check_off_in_the_build_reads_off_in_this_build_whatever_its_switch(facts, reg) -> None:
    switches = _live_registry(MemoryStore())
    switches.set(CODE_REVIEW_SWITCH, on=False, by=_CAROL)
    served = payload.checks(_review(facts["admin"], False), reg, switches=switches)
    assert served["code_review"]["state"] == {
        "kind": "build",
        "value": _state_words(reg)["build"],
    }


def test_a_switched_off_check_reads_off_for_your_login_until_set_by(facts, reg, tmp_path) -> None:
    switches = _service_off(tmp_path, CODE_REVIEW_SWITCH, reason=" beam study ", hours=2)
    words = _state_words(reg)
    state = payload.checks(_review(facts["admin"], True), reg, switches=switches)["code_review"][
        "state"
    ]
    assert state == {
        "kind": "login",
        "value": words["login"],
        "set_by": words["set_by"],
        "by": _CAROL,
        "at": _NOW,
        "until_word": words["until"],
        "until": _NOW + 2 * 3600,
        "reason": "beam study",
    }


def test_an_open_ended_switch_off_has_no_until_and_no_reason(facts, reg) -> None:
    switches = _live_registry(MemoryStore())
    switches.set(CODE_REVIEW_SWITCH, on=False, by=_CAROL)
    served = payload.checks(_review(facts["admin"], True), reg, switches=switches)
    state = served["code_review"]["state"]
    assert state["kind"] == "login"
    assert "until" not in state
    assert "reason" not in state
    # The watchdog switch is on, so no watchdog reads held off.
    assert all(row["state"]["kind"] != "login" for row in served["watchdog"]["rows"])


def test_without_switches_every_running_check_reads_on(facts, reg) -> None:
    served = payload.checks(facts["regular"], reg)
    assert served["code_review"]["state"]["kind"] in {"on", "build"}
    assert all(row["state"]["kind"] != "login" for row in served["watchdog"]["rows"])


def test_the_watchdog_switch_goes_by_the_watchdog_s_own_name(reg) -> None:
    text = "# Beam loss watch\n\nWatches the losses.\n"
    assert payload.watchdog_switch_label([("beam_loss", text)], reg) == "Beam loss watch"
    group = _copy(reg, "checks")["watchdogs"]["label"]
    assert payload.watchdog_switch_label([("a", None), ("b", None)], reg) == group


# ── assistant: instruction texts ────────────────────────────────────────────


def _items(served: dict) -> dict[str, dict]:
    return {item["name"]: item for item in served["instructions"]["items"]}


def _page_words(value, field: str = ""):
    """Every string the page may write: quoted render data and change objects aside.

    A ``heading`` of a part's outline is the text's own heading, quoted as written.
    """
    if isinstance(value, dict):
        for key, child in value.items():
            if key not in {"name", "description", "body", "heading", "change"}:
                yield from _page_words(child, key)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _page_words(child, field)
    elif isinstance(value, str):
        yield value


def test_each_instruction_text_says_who_reads_it_and_when(facts, reg) -> None:
    copy = _copy(reg, "assistant")
    fact = facts["regular"]
    items = _items(payload.assistant(fact, reg))
    for piece in fact.instructions:
        item = items[piece.name]
        assert item["description"] == piece.description
        assert item["body"] == piece.body
        first = piece.readers[0]
        assert item["audience"] == copy["audience"][first.reader.partition(":")[0]]
        assert item["read"] == copy["read"][first.read]
    main = next(piece for piece in fact.instructions if piece.readers[0].reader == "main")
    # A main-session text is read by the built-in general-purpose helper too.
    assert "general-purpose helper" in items[main.name]["audience"]
    served = payload.assistant(fact, reg)["instructions"]
    assert served["groups"] == _plain(copy["groups"])
    assert "general-purpose helper" in served["groups"]["main"]["label"]
    assert served["not_here"] == copy["not_here"]


def test_the_three_kinds_of_instruction_text(facts, reg) -> None:
    copy = _copy(reg, "assistant")
    fact = facts["regular"]
    items = _items(payload.assistant(fact, reg))
    authored = next(p for p in fact.instructions if p.kind == "authored" and p.present)
    made = next(p for p in fact.instructions if p.kind == "generated" and p.present and p.settings)
    absent = next(p for p in fact.instructions if not p.present and p.condition)

    text = items[authored.name]
    assert (text["kind"], text["origin"], text["settings"]) == (
        "text",
        copy["origin"]["osprey"],
        [],
    )
    assert text["absent"] is None

    settings = items[made.name]
    assert (settings["kind"], settings["origin"]) == ("settings", copy["origin"]["made"])
    assert len(settings["settings"]) == len(made.settings)
    assert all(words in copy["settings"].values() for words in settings["settings"])

    gone = items[absent.name]
    assert (gone["kind"], gone["present"], gone["body"]) == ("absent", False, "")
    assert gone["absent"] == copy["conditions"][absent.condition]["absent"]
    assert gone["only_with"] == copy["conditions"][absent.condition]["only_with"]


def test_every_condition_and_setting_of_the_catalog_has_plain_words(reg) -> None:
    from osprey.agent_runner.build_artifacts.catalog import PREDICATES, instruction_pieces

    copy = _copy(reg, "assistant")
    assert set(PREDICATES) <= set(copy["conditions"])
    assert all(words["only_with"] and words["absent"] for words in copy["conditions"].values())
    settings = {name for piece in instruction_pieces().all() for name in piece.settings}
    assert settings <= set(copy["settings"])


def test_origin_drift_and_safety_marks(facts, reg) -> None:
    copy = _copy(reg, "assistant")
    fact = facts["regular"]
    base = next(p for p in fact.instructions if p.kind == "authored" and p.owner == "osprey")
    cases = {
        "changed": dataclasses.replace(base, name="changed", changed=True, drifted=True),
        "copy": dataclasses.replace(base, name="copy", changed=False),
        "own": dataclasses.replace(base, name="own", owner="deployment"),
        "app": dataclasses.replace(base, name="app", owner="app:beam-tools"),
        "person": dataclasses.replace(base, name="person-alice", owner="person"),
        "safe": dataclasses.replace(base, name="safe", safety=True),
    }
    items = _items(
        payload.assistant(dataclasses.replace(fact, instructions=tuple(cases.values())), reg)
    )
    origin = copy["origin"]
    assert items["changed"]["origin"] == origin["changed"]
    assert items["changed"]["drift"] == origin["drift"]
    assert (items["copy"]["origin"], items["copy"]["drift"]) == (origin["osprey"], None)
    assert items["own"]["origin"] == items["app"]["origin"] == origin["deployment"]
    assert items["person-alice"]["origin"] == origin["person"]
    assert items["safe"]["safety"] == copy["safety"]
    assert items["own"]["safety"] is None


def test_an_authored_text_carries_a_text_change(facts, reg, tmp_path) -> None:
    fact = facts["regular"]
    served = payload.assistant(fact, reg, login=_ALICE, environ=_environ(tmp_path))
    items = _items(served)
    for piece in fact.instructions:
        item = items[piece.name]
        if piece.kind != "authored":
            assert "change" not in item
            continue
        change = item["change"]
        assert change["handle"] == f"text:{piece.name}"
        assert change["type"] == "text"
        assert change["current"] == piece.source
        assert change["direction"] is None
        assert change["strict"] is piece.safety
        _assert_proposable(change)
    assert any(piece.safety and piece.kind == "authored" for piece in fact.instructions)


def test_a_person_text_is_changed_through_the_login_own_file(facts, reg, tmp_path) -> None:
    fact = facts["person"]
    base = next(p for p in fact.instructions if p.kind == "authored")
    own = dataclasses.replace(base, name="person-alice", owner="person:alice")
    fact = dataclasses.replace(fact, instructions=(own,))
    (item,) = payload.assistant(fact, reg, login=_ALICE, environ=_environ(tmp_path))[
        "instructions"
    ]["items"]
    assert item["change"]["handle"] == "person-text:alice"
    assert item["change"]["type"] == "text"


def test_helpers_and_skills_name_their_texts_in_reading_order(facts, reg) -> None:
    fact = facts["regular"]
    served = payload.assistant(fact, reg)
    assert [[i["name"] for i in h["instructions"]] for h in served["helpers"]] == [
        list(h.pieces) for h in fact.helpers
    ]
    assert [[i["name"] for i in s["instructions"]] for s in served["skills"]] == [
        list(s.pieces) for s in fact.skills
    ]
    assert any(h["instructions"] for h in served["helpers"])


def _quoted_gap_labels(fact: RenderFacts, reg) -> set[str]:
    """The greyed-row labels that quote a part's own opening heading as written."""
    from osprey.settings_changes.line_words import opening_heading

    others = _copy(reg, "assistant")["gaps"]["and_others"]
    headings = {
        heading
        for piece in fact.instructions
        if not piece.present and not piece.title
        for heading in [opening_heading(piece.source)]
        if heading
    }
    return headings | {others.replace("{first}", heading) for heading in headings}


@pytest.mark.parametrize("name", _RENDERS)
def test_the_assistant_page_words_never_say_piece(name, facts, reg, tmp_path) -> None:
    served = payload.assistant(facts[name], reg, login=_ALICE, environ=_environ(tmp_path))
    # A greyed row named by its part's opening heading quotes the text as written.
    quoted = sorted(_quoted_gap_labels(facts[name], reg), key=len, reverse=True)
    # A greyed row's line says its label, quoted as written, before its sentence.
    words = [w for w in _page_words(served) if w not in quoted]
    for label in quoted:
        words = [w.replace(label, "") for w in words]
    assert words
    assert not [w for w in words if re.search(r"\b(?:piece|pieces|parts)\b", w, re.I)]


def test_the_first_screen_counts_the_rules_every_session_reads(facts, reg) -> None:
    fact = facts["regular"]
    count = payload.overview(fact, 0, reg)
    row = next(r for r in count["rows"] if r["id"] == "assistant")
    assert row["instructions"] == sum(
        1
        for p in fact.instructions
        if p.present
        and any(r.read == "always" and r.reader in {"everyone", "main"} for r in p.readers)
    )
    assert 0 < row["instructions"] < len(fact.instructions)


# ── the texts as their ordered parts ───────────────────────────────────────


def _record_rows(render: Path) -> dict[str, dict]:
    from osprey.cli.build_persistence import read_pieces_record

    return {row["name"]: row for row in read_pieces_record(render)["pieces"]}


def _texts(served: dict) -> dict[tuple[str, str], dict]:
    return {(text["kind"], text["name"]): text for text in served["texts"]}


@pytest.mark.parametrize("name", _RENDERS)
def test_each_text_is_served_as_its_ordered_parts(name, facts, reg) -> None:
    fact = facts[name]
    copy = _copy(reg, "assistant")
    texts = _texts(payload.assistant(fact, reg))
    every = [
        p.name
        for p in fact.instructions
        if any(r.read == "always" and r.reader in {"everyone", "main"} for r in p.readers)
    ]
    by_name = {piece.name: piece for piece in fact.instructions}

    def shown(names) -> list[str]:
        # An absent part is folded into its run's greyed row, named by its first member.
        return [name for name in names if by_name[name].present]

    def listed(text: dict) -> list[str]:
        return [part["name"] for part in text["parts"] if part["shown"] != "gap"]

    main = texts[("instructions", copy["tabs"]["instructions"]["label"])]
    assert listed(main) == shown(every)
    for helper in fact.helpers:
        assert listed(texts[("helper", helper.name)]) == shown(helper.pieces)
    for skill in fact.skills:
        assert listed(texts[("skill", skill.name)]) == shown(skill.pieces)
    assert len(texts) == 1 + len(fact.helpers) + len(fact.skills)
    for text in texts.values():
        # A word count on whole texts only: never on a part or a heading.
        assert text["words"] == sum(len(by_name[p["name"]].body.split()) for p in text["parts"])
        for part in text["parts"]:
            assert "words" not in part
            assert all(set(entry) == {"level", "heading"} for entry in part["outline"])
    assert main["words"] > 0


@pytest.mark.parametrize("name", _RENDERS)
def test_each_part_carries_the_records_kind_title_and_caption_words(
    name, facts, fixture_renders, reg
) -> None:
    rows = _record_rows(getattr(fixture_renders, name))
    seen = set()
    for text in payload.assistant(facts[name], reg)["texts"]:
        for part in text["parts"]:
            if part["shown"] == "gap":
                continue
            row = rows[part["name"]]
            seen.add(row["shown"])
            assert part["shown"] == row["shown"]
            assert part["title"] == row["title"]
            caption = part["caption"]
            assert caption["only_with"] == row["only_with"]
            assert caption["absent"] == (row["absent"] if row["shown"] == "absent" else None)
            assert caption["settings"] == (
                row["settings_words"] if row["shown"] == "settings" else []
            )
    assert {"text", "settings"} <= seen


def test_a_shared_part_names_its_other_readers_and_when_they_read(facts, reg) -> None:
    copy = _copy(reg, "assistant")
    fact = facts["regular"]
    shared = next((p for p in fact.instructions if len({r.home for r in p.readers}) > 1), None)
    if shared is None:
        pytest.skip("this render places no part in two texts")
    served = payload.assistant(fact, reg)["texts"]
    places = [t for t in served if any(p["name"] == shared.name for p in t["parts"])]
    assert len(places) > 1
    for text in places:
        part = next(p for p in text["parts"] if p["name"] == shared.name)
        others = part["caption"]["also_read_by"]
        assert others
        assert all(o["read"] in copy["read"].values() for o in others)
        assert text["kind"] == "instructions" or text["name"] not in {o["name"] for o in others}
    assert copy["also_read_by"]


def test_the_outline_starts_each_part_afresh() -> None:
    body = "## Writes\n\ntext\n\n### Tiers\n\n```\n# not a heading\n```\n\n## Reads ##\n"
    assert payload._outline(body) == [
        {"level": 1, "heading": "Writes"},
        {"level": 2, "heading": "Tiers"},
        {"level": 1, "heading": "Reads"},
    ]
    # The part boundary wins: a part opening on a deep heading is still level 1.
    assert payload._outline("#### Deep\n\n##### Deeper\n") == [
        {"level": 1, "heading": "Deep"},
        {"level": 2, "heading": "Deeper"},
    ]
    assert payload._outline("no heading here\n#hashtag\n") == []


def test_every_present_headed_part_outlines_from_level_one(facts, reg) -> None:
    outlined = 0
    for text in payload.assistant(facts["regular"], reg)["texts"]:
        for part in text["parts"]:
            if part["outline"]:
                outlined += 1
                assert part["outline"][0]["level"] == 1
                assert part["title"] is None or part["outline"]
    assert outlined


def _part_marks(served: dict) -> dict[str, dict | None]:
    return {p["name"]: p["mark"] for text in served["texts"] for p in text["parts"]}


def test_a_part_carries_at_most_one_mark_by_priority(facts, reg, tmp_path) -> None:
    marks = _copy(reg, "assistant")["marks"]
    fact = facts["person"]
    plain = next(
        p
        for p in fact.instructions
        if p.kind == "authored"
        and p.present
        and not p.safety
        and not p.changed
        and p.owner == "osprey"
    )
    safe = next(p for p in fact.instructions if p.safety)
    environ = _environ(tmp_path)
    served = _part_marks(payload.assistant(fact, reg, login=_ALICE, environ=environ))
    assert served[plain.name] is None
    assert served[safe.name] == {"kind": "safety", "word": marks["safety"]}

    # Changed by this deployment.
    changed = dataclasses.replace(
        fact,
        instructions=tuple(
            dataclasses.replace(p, changed=True) if p.name in {plain.name, safe.name} else p
            for p in fact.instructions
        ),
    )
    served = _part_marks(payload.assistant(changed, reg, login=_ALICE, environ=environ))
    assert served[plain.name] == {"kind": "changed", "word": marks["changed"]}
    assert served[safe.name]["kind"] == "safety"

    # A change waiting in the login's tray outranks changed by this deployment.
    store = RequestStore(environ[STORE_ROOT_ENV], _ALICE)
    target = text_target(plain)
    store.put_line(_ALICE, Line.draft(target, plain.source, "New words.\n"), by=DraftedBy.PERSON)
    served = _part_marks(payload.assistant(changed, reg, login=_ALICE, environ=environ))
    assert served[plain.name] == {"kind": "waiting", "word": marks["waiting"]}
    # Without a login nothing is waiting for anyone.
    assert _part_marks(payload.assistant(changed, reg))[plain.name]["kind"] == "changed"


def test_the_search_index_carries_the_headings_in_the_texts(facts, reg) -> None:
    fact = facts["regular"]
    index = payload.search_index(fact, reg)
    assert index["copy"]["groups"]["headings"] == "Headings in the texts"
    headings = index["headings"]
    served = {
        (part["name"], entry["heading"])
        for text in payload.assistant(fact, reg)["texts"]
        for part in text["parts"]
        for entry in part["outline"]
    }
    assert len(headings) == len(served) > 0
    assert {h["name"] for h in headings} == {heading for _, heading in served}
    assert all(h["section"] == "assistant" for h in headings)


def test_todays_instruction_fields_stay(facts, reg) -> None:
    served = payload.assistant(facts["regular"], reg)
    assert set(served) >= {"label", "tabs", "instructions", "helpers", "skills", "texts"}
    assert served["instructions"]["items"]


# ── the texts' header, groups, greyed runs, change flags and fill-ins ──────


def _gaps(text: dict) -> list[dict]:
    return [part for part in text["parts"] if part["shown"] == "gap"]


def _text(served: dict, kind: str, name: str | None = None) -> dict:
    return next(t for t in served["texts"] if t["kind"] == kind and name in {None, t["name"]})


def test_alices_texts_fold_the_other_login_roles_and_database_kinds(walk, reg) -> None:
    from tests.fixtures.settings_walk import REGULAR

    served = payload.assistant(read_render(walk.render(REGULAR)), reg)
    families = _copy(reg, "assistant")["gaps"]["families"]
    rows = {(g["gap"]["label"], g["gap"]["count"]) for g in _gaps(_text(served, "instructions"))}
    assert (families["login-role"]["label"], 3) in rows
    helper = _gaps(_text(served, "helper", "channel-finder"))
    # Middle-layer, hierarchical and in-context: the kinds this deployment's database is not.
    assert [(g["gap"]["label"], g["gap"]["count"]) for g in helper] == [
        (families["database-kind"]["label"], 3)
    ]
    (kinds,) = helper
    assert kinds["gap"]["reasons"] == list(dict.fromkeys(kinds["gap"]["reasons"]))
    assert "this deployment's channel database is of another kind" in kinds["gap"]["reasons"]


def test_a_run_of_absent_parts_is_one_part_shaped_greyed_row(facts, reg) -> None:
    fact = facts["regular"]
    copy = _copy(reg, "assistant")
    by_name = {piece.name: piece for piece in fact.instructions}
    served = payload.assistant(fact, reg)
    seen = 0
    for text in served["texts"]:
        grouped = text["kind"] == "instructions"
        for gap in _gaps(text):
            seen += 1
            assert set(gap) == {"name", "shown", "outline", "mark", "change", "gap"} | (
                {"group"} if grouped else set()
            )
            assert (gap["outline"], gap["mark"], gap["change"]) == ([], None, None)
            assert not by_name[gap["name"]].present
            assert gap["gap"]["label"] and gap["gap"]["count"] >= 1
            assert gap["gap"]["reasons"]
            line = gap["gap"]["line"]
            assert line.startswith(gap["gap"]["label"])
            assert "\n" not in line and "{" not in line
            assert not any(reason in line for reason in gap["gap"]["reasons"])
            assert (f"({gap['gap']['count']})" in line) == (
                line != copy["gaps"]["line_one"].replace("{label}", gap["gap"]["label"])
            )
            assert set(gap["gap"]["reasons"]) <= {p.absent for p in fact.instructions} | {
                words["absent"] for words in copy["conditions"].values()
            }
        # No two greyed rows of one group stand next to each other.
        for group in {part.get("group") for part in text["parts"]}:
            shown = [p["shown"] for p in text["parts"] if p.get("group") == group]
            assert all(not (a == b == "gap") for a, b in zip(shown, shown[1:], strict=False))
    assert seen


def _absent(base, name: str, condition: str, **fields):
    return dataclasses.replace(
        base, name=name, present=False, body="", condition=condition, shown="absent", **fields
    )


def test_a_greyed_row_is_named_by_its_part_its_family_or_its_first_part(facts, reg) -> None:
    copy = _copy(reg, "assistant")
    fact = facts["regular"]
    base = next(
        p for p in fact.instructions if p.present and any(r.reader == "main" for r in p.readers)
    )
    base = dataclasses.replace(base, readers=(base.readers[0],), title=None, safety=False)
    alone = _absent(base, "alone", "opcua-controls", source="# OPC UA Safety\n\nNo.\n")
    titled = _absent(base, "titled", "transport-doocs", title="DOOCS calls")
    other = _absent(base, "other", "transport-tango", title="Tango calls")
    roles = [
        _absent(base, "logbook", "logbook-login", title="Logbook login role"),
        _absent(base, "logbook-sql", "logbook-login-sql", title="The SQL search tool"),
        _absent(base, "knowledge", "knowledge-login"),
    ]

    def rows(*pieces) -> list[tuple[str, int]]:
        # A present part between runs ends each run.
        spaced = [x for piece in pieces for x in (piece, base)]
        served = payload.assistant(dataclasses.replace(fact, instructions=tuple(spaced)), reg)
        return [(g["gap"]["label"], g["gap"]["count"]) for g in _gaps(served["texts"][0])]

    assert rows(alone) == [("OPC UA Safety", 1)]
    assert rows(titled) == [("DOOCS calls", 1)]
    gap = copy["gaps"]
    family = gap["families"]["login-role"]["label"]
    served = payload.assistant(
        dataclasses.replace(fact, instructions=(*roles, titled, other, base)), reg
    )
    # A run spanning families is named by its first part, and counts its parts.
    assert [(g["gap"]["label"], g["gap"]["count"]) for g in _gaps(served["texts"][0])] == [
        (gap["and_others"].replace("{first}", "Logbook login role"), 5)
    ]
    served = payload.assistant(dataclasses.replace(fact, instructions=(*roles, base)), reg)
    (run,) = _gaps(served["texts"][0])
    assert (run["gap"]["label"], run["gap"]["count"]) == (family, 2)
    # A narrower condition is missing for the family's reason only where the wider one is too.
    logbook_on = dataclasses.replace(roles[0], present=True, body="x", shown="text")
    served = payload.assistant(
        dataclasses.replace(fact, instructions=(logbook_on, roles[1], roles[2], base)), reg
    )
    (run,) = _gaps(served["texts"][0])
    assert run["gap"]["label"] == "The SQL search tool and others"
    assert rows(titled, other) == [("DOOCS calls", 1), ("Tango calls", 1)]
    served = payload.assistant(dataclasses.replace(fact, instructions=(titled, other, base)), reg)
    assert [g["gap"]["label"] for g in _gaps(served["texts"][0])] == ["DOOCS calls and others"]


def test_each_instructions_part_carries_its_group(facts, reg) -> None:
    copy = _copy(reg, "assistant")
    served = payload.assistant(facts["regular"], reg)
    main = _text(served, "instructions")
    assert {part["group"] for part in main["parts"]} == set(copy["groups"])
    for text in served["texts"][1:]:
        assert all("group" not in part for part in text["parts"])


def test_a_safety_part_with_a_waiting_request_serves_change_waiting(facts, reg, tmp_path) -> None:
    marks = _copy(reg, "assistant")["marks"]
    fact = facts["person"]
    safe = next(p for p in fact.instructions if p.safety and p.kind == "authored" and p.present)
    environ = _environ(tmp_path)

    def part() -> dict:
        served = payload.assistant(fact, reg, login=_ALICE, environ=environ)
        return next(p for t in served["texts"] for p in t["parts"] if p["name"] == safe.name)

    assert (part()["mark"]["kind"], part()["change"]) == ("safety", None)
    store = RequestStore(environ[STORE_ROOT_ENV], _ALICE)
    target = text_target(safe)
    store.put_line(_ALICE, Line.draft(target, safe.source, "New words.\n"), by=DraftedBy.PERSON)
    assert part()["mark"] == {"kind": "safety", "word": marks["safety"]}
    assert part()["change"] == "waiting"


def test_a_changed_part_serves_change_changed(facts, reg) -> None:
    fact = facts["regular"]
    piece = next(p for p in fact.instructions if p.present and p.kind == "authored")
    changed = dataclasses.replace(
        fact,
        instructions=tuple(
            dataclasses.replace(p, changed=True) if p.name == piece.name else p
            for p in fact.instructions
        ),
    )
    flags = {
        p["name"]: p["change"] for t in payload.assistant(changed, reg)["texts"] for p in t["parts"]
    }
    assert flags[piece.name] == "changed"


def test_every_fill_in_has_plain_words(reg) -> None:
    from osprey.agent_runner.build_artifacts.catalog import PIECE_PLACEHOLDERS

    words = _copy(reg, "assistant")["settings"]
    assert set(PIECE_PLACEHOLDERS.values()) <= set(words)
    assert all(words[setting] for setting in PIECE_PLACEHOLDERS.values())


def _fills(served: dict) -> dict[str, list[str]]:
    return {
        part["name"]: part["caption"]["fills"]
        for text in served["texts"]
        for part in text["parts"]
        if part["shown"] != "gap"
    }


@pytest.mark.parametrize(
    ("part", "setting"),
    [
        ("timezone", "system.timezone"),
        ("context-management", "agent_data_root"),
        ("helper-logbook-deep-research", "facility_name"),
        ("skill-control-system-connections", "control_system_transport"),
    ],
    ids=["time zone", "earlier results", "deep-research opening", "connections skill"],
)
def test_a_filled_in_value_names_its_setting(part, setting, facts, reg) -> None:
    words = _copy(reg, "assistant")["settings"]
    fills = _fills(payload.assistant(facts["regular"], reg))
    assert fills[part] == [words[setting]]


def test_fill_ins_are_said_once_per_words_in_order(facts, reg) -> None:
    words = _copy(reg, "assistant")["settings"]
    fact = facts["regular"]
    base = next(p for p in fact.instructions if p.present and p.kind == "authored")
    piece = dataclasses.replace(
        base,
        source="{simulator_dir} {facility_name} {line_deck_beta} {simulator_dir} "
        "{ring_deck_path} {not_a_fill_in}\n",
    )
    served = payload.assistant(dataclasses.replace(fact, instructions=(piece,)), reg)
    assert _fills(served)[piece.name] == [
        words["simulator directory"],
        words["facility_name"],
        words["simulation models served with a deck"],
    ]
    generated = next(p for p in fact.instructions if p.kind == "generated" and p.present)
    assert _fills(payload.assistant(fact, reg))[generated.name] == []


def test_each_text_has_a_header_from_its_own_readers(facts, reg) -> None:
    copy = _copy(reg, "assistant")
    fact = facts["regular"]
    served = payload.assistant(fact, reg)
    main = _text(served, "instructions")
    assert main["header"] == {
        "does": copy["does"]["instructions"],
        "who": copy["header"]["instructions"]
        .replace("{read}", copy["read"]["always"])
        .replace("{words}", f"{round(main['words'], -1):,}"),
    }
    by_name = {piece.name: piece for piece in fact.instructions}
    for kind, items in (("helper", fact.helpers), ("skill", fact.skills)):
        for item in items:
            text = _text(served, kind, item.name)
            header = text["header"]
            assert header["does"] == copy["does"][f"{kind}s"].get(item.name, copy["does"][kind])
            own = [
                r.read
                for name in item.pieces
                if name in by_name
                for r in by_name[name].readers
                if r.home == f"{kind}:{item.name}"
            ]
            read = copy["read"][own[0] if own else "always"]
            assert header["who"].startswith(
                copy["header"][kind].replace("{name}", item.name).split("{read}")[0] + read
            )
    # A part shared with the Instructions is read on demand by a skill, whatever its first reader.
    skill = next(s for s in fact.skills if s.pieces)
    assert copy["read"]["on-demand"] in _text(served, "skill", skill.name)["header"]["who"]
    assert all(set(t["header"]) == {"does", "who"} for t in served["texts"])
    assert all(v for t in served["texts"] for v in t["header"].values())


def test_a_header_is_two_short_lines_never_the_catalog_description(facts, reg) -> None:
    fact = facts["regular"]
    served = payload.assistant(fact, reg)
    descriptions = {item.description for item in (*fact.helpers, *fact.skills)} - {""}
    for text in served["texts"]:
        does, who = text["header"]["does"], text["header"]["who"]
        assert does not in descriptions
        assert len(does) <= 80, does
        assert len(who) <= 90, who
        assert "{" not in does + who
        assert who.endswith(f"about {payload._about(text['words'])} words.")


def test_the_word_count_is_said_about_and_rounded_to_tens() -> None:
    assert payload._about(3541) == "3,540"
    assert payload._about(1235) == "1,240"
    assert payload._about(7) == "7"
    assert payload._about(0) == "0"


def test_every_bundled_helper_and_skill_has_its_own_does_sentence(reg) -> None:
    from osprey.cli.templates.artifact_library import list_artifacts

    copy = _copy(reg, "assistant")
    import osprey

    agents = Path(osprey.__file__).parent / "templates/claude_code/claude/agents"
    helpers = {p.name.split(".")[0] for p in agents.glob("*.md.j2")}
    assert helpers <= set(copy["does"]["helpers"])
    assert set(list_artifacts("skills")) <= set(copy["does"]["skills"])
    for sentence in (*copy["does"]["helpers"].values(), *copy["does"]["skills"].values()):
        assert sentence.endswith(".") and len(sentence) <= 80, sentence


def test_each_text_has_its_title_row(facts, reg) -> None:
    copy = _copy(reg, "assistant")
    fact = facts["regular"]
    served = payload.assistant(fact, reg)
    main = _text(served, "instructions")
    assert (main["title"], main["kind_word"], main["path"]) == (
        copy["title"]["instructions"],
        copy["kind"]["instructions"],
        ["Assistant"],
    )
    helper = fact.helpers[0]
    text = _text(served, "helper", helper.name)
    assert (text["title"], text["kind_word"], text["path"]) == (
        helper.name,
        copy["kind"]["helper"],
        ["Assistant", copy["tabs"]["helpers"]["label"]],
    )
    skill = fact.skills[0]
    text = _text(served, "skill", skill.name)
    assert (text["title"], text["kind_word"], text["path"]) == (
        skill.name,
        copy["kind"]["skill"],
        ["Assistant", copy["tabs"]["skills"]["label"]],
    )


def test_the_caption_lead_ins_are_served(facts, reg) -> None:
    copy = _copy(reg, "assistant")
    served = payload.assistant(facts["regular"], reg)
    assert served["captions"] == {
        "also_read_by": copy["also_read_by"],
        "not_here": copy["not_here"],
        "fills": copy["fills"],
    }


def test_a_heading_names_the_kind_and_part_of_its_row(facts, reg) -> None:
    from osprey.interfaces.web_terminal.settings_page.render_reader import SkillFact

    fact = facts["regular"]
    helper = next(h for h in fact.helpers if h.pieces)
    by_name = {piece.name: piece for piece in fact.instructions}
    own = dataclasses.replace(
        by_name[helper.pieces[0]],
        name="same-name-skill-part",
        body="# Only in the skill\n",
        readers=(),
    )
    own = dataclasses.replace(
        own,
        readers=(
            dataclasses.replace(
                by_name[helper.pieces[0]].readers[0],
                reader="skill-only",
                home=f"skill:{helper.name}",
                read="on-demand",
            ),
        ),
    )
    twin = SkillFact(name=helper.name, description="", person_file=None, pieces=(own.name,))
    fact = dataclasses.replace(
        fact, instructions=(*fact.instructions, own), skills=(*fact.skills, twin)
    )
    headings = payload.search_index(fact, reg)["headings"]
    (entry,) = [h for h in headings if h["name"] == "Only in the skill"]
    assert entry == {
        "name": "Only in the skill",
        "text": helper.name,
        "kind": "skill",
        "part": own.name,
        "section": "assistant",
    }
    helper_heading = next(
        h for h in headings if h["text"] == helper.name and h["part"] in helper.pieces
    )
    assert helper_heading["kind"] == "helper"
    assert all(set(h) == {"name", "text", "kind", "part", "section"} for h in headings)


def test_no_part_description_says_parts() -> None:
    """A part's description is shown on the Assistant screens, where the word is never said."""
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    said = [
        p.description for p in instruction_pieces().all() if re.search(r"\bparts?\b", p.description)
    ]
    assert said == []


def test_the_instructions_text_holds_only_what_every_session_reads(facts, reg) -> None:
    fact = facts["regular"]
    main = _text(payload.assistant(fact, reg), "instructions")
    always = {
        p.name
        for p in fact.instructions
        if any(r.read == "always" and r.reader in {"everyone", "main"} for r in p.readers)
    }
    on_demand_only = {
        p.name
        for p in fact.instructions
        if p.readers and all(r.read != "always" for r in p.readers)
    }
    names = {part["name"] for part in main["parts"]}
    assert names <= always
    assert not names & on_demand_only
    assert main["words"] == sum(len(p.body.split()) for p in fact.instructions if p.name in names)


# ── the skills a build leaves out ───────────────────────────────────────────


def test_a_skill_the_build_leaves_out_is_served_as_a_greyed_row_with_its_reason(facts, reg) -> None:
    fact = facts["regular"]
    copy = _copy(reg, "assistant")
    served = payload.assistant(fact, reg)
    left_out = {
        r.home.removeprefix("skill:")
        for p in fact.instructions
        for r in p.readers
        if r.installed is False and r.home.startswith("skill:")
    } - {skill.name for skill in fact.skills}
    assert left_out, "the demo render leaves some skill out"
    rows = served["skills_left_out"]
    assert [row["name"] for row in rows] == sorted(
        {row["name"] for row in rows}, key=[row["name"] for row in rows].index
    )
    assert {row["name"] for row in rows} == left_out
    for row in rows:
        assert set(row) == {"name", "gap"}
        gap = row["gap"]
        assert gap["label"] == row["name"] and gap["count"] == 1
        assert gap["reasons"] == [copy["left_out"]]
        assert gap["line"] == copy["gaps"]["line_one"].replace("{label}", row["name"])
        assert "{" not in gap["line"]


def test_a_left_out_skill_has_no_text_and_counts_in_no_word_count(facts, reg) -> None:
    fact = facts["regular"]
    served = payload.assistant(fact, reg)
    names = {row["name"] for row in served["skills_left_out"]}
    assert names
    texts = served["texts"]
    assert not names & {t["name"] for t in texts if t["kind"] == "skill"}
    homes = {f"skill:{name}" for name in names}
    # A part only a left-out skill reads stands in no text; one shared with a
    # helper the render holds is read there, as that helper's.
    theirs = {
        p.name for p in fact.instructions if p.readers and all(r.home in homes for r in p.readers)
    }
    assert theirs
    for text in texts:
        assert not theirs & {part["name"] for part in text["parts"]}


def test_a_skill_the_render_carries_is_never_left_out(facts, reg) -> None:
    fact = facts["regular"]
    carried = fact.skills[0]
    piece = next(p for p in fact.instructions if p.readers)
    reader = dataclasses.replace(piece.readers[0], home=f"skill:{carried.name}", installed=False)
    marked = dataclasses.replace(
        fact,
        instructions=(dataclasses.replace(piece, readers=(reader,)), *fact.instructions),
    )
    names = {row["name"] for row in payload.assistant(marked, reg)["skills_left_out"]}
    assert carried.name not in names
