"""The scope ladder: deployment, tier, login — and the one place a path learns its rung.

A setting is decided at one of three rungs: once for the deployment, per access
level (``tier``), or per login (``login``: the access level or one person may set
it). Today the only login-scoped settings are the per-action approval policies,
``approval.tools.<tool>``, except ``setup_patch``: changing the deployment setup
stays an access-level decision.

These tests hold the packaged manifest and the pinned scope record to that, and
:meth:`SettingsRegistry.scope_of_path` to the rule that classifies any config
path, manifest key or not.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from osprey import settings_registry
from osprey.settings_registry import Scope, SettingsRegistry

_REPO_ROOT = Path(__file__).resolve().parents[2]
RECORD_PATH = _REPO_ROOT / "tests" / "fixtures" / "settings_registry" / "scope_answers.json"

#: The ``approval.tools.<tool>`` keys the record gained after the pin below, one
#: per approval-gated framework tool no root preset spells a policy for. Each
#: answers ``login``; their lines are dropped before hashing.
LOGIN_KEYS_ADDED_AFTER_PIN = (
    "approval.tools.write_plan",
    "approval.tools.validate_plan",
    "approval.tools.stop_run",
    "approval.tools.queue_stop",
    "approval.tools.queue_remove",
    "approval.tools.pause_job",
    "approval.tools.cancel_job",
    "approval.tools.draft_concept",
    "approval.tools.manual_fire",
    "approval.tools.new_screen",
    "approval.tools.patch_node",
    "approval.tools.add_node",
    "approval.tools.remove_node",
    "approval.tools.convert_legacy",
    "approval.tools.delete_draft",
    "approval.tools.request_push",
    "approval.tools.propose_panel",
)

#: The manifest keys that answer ``login``: every ``approval.tools.<tool>`` key
#: but ``setup_patch``.
LOGIN_KEYS = frozenset(
    {
        "approval.tools.channel_read",
        "approval.tools.archiver_read",
        "approval.tools.entry_create",
        "approval.tools.entry_publish",
        "approval.tools.add_panel_to_rail",
        "approval.tools.remove_panel_from_rail",
        "approval.tools.register_panel",
        *LOGIN_KEYS_ADDED_AFTER_PIN,
    }
)

#: The approval keys that stay with the access level.
TIER_APPROVAL_KEYS = ("approval", "approval.tools", "approval.tools.setup_patch")

#: The keys an access level sets for its logins although their neighbours are
#: the deployment's: the facility hook wiring and the served-model list.
ACCESS_LEVEL_KEYS = (
    "simulation.models",
    "claude_code.hooks",
    "claude_code.hooks.PreToolUse",
    "claude_code.hooks.PostToolUse",
    "claude_code.hooks.PostToolUseFailure",
    "claude_code.hooks.UserPromptSubmit",
    "claude_code.hooks.SessionStart",
    "claude_code.hooks.Stop",
    "claude_code.hooks.StopFailure",
    "claude_code.hooks.SessionEnd",
    "claude_code.hooks.SubagentStop",
    "claude_code.hooks.Notification",
    "claude_code.hooks.PreCompact",
)

#: sha256 of the scope record as it was pinned before the login rung existed.
#: Every answer outside :data:`LOGIN_KEYS` and :data:`ACCESS_LEVEL_KEYS` must
#: still read as it did then: the record with the keys added since dropped,
#: the first put back to ``tier`` and the second to ``deployment`` hashes to
#: this value.
RECORD_BEFORE_LOGIN_SHA256 = "037533c79062731ea8f945ac55fcf494916b5e85c98058193387caab01c503c6"

#: Keys the record gained after that pin, each answering ``deployment``:
#: ``services.mongodb.memory``, ``modules.web_terminals.landing.visibility``,
#: an application container's ``reads_target`` and the OPC UA connector's block.
#: Their lines are dropped before hashing; every other answer stays held to the pin.
ADDED_AFTER_PIN = (
    "services.mongodb.memory",
    "modules.web_terminals.landing.visibility",
    "services.<app-container>.reads_target",
    # The OPC UA connector's block.
    "control_system.connector.opcua",
    "control_system.connector.opcua.url",
    "control_system.connector.opcua.timeout_s",
    "control_system.connector.opcua.security",
    "control_system.connector.opcua.security.policy",
    "control_system.connector.opcua.security.mode",
    "control_system.connector.opcua.security.certificate",
    "control_system.connector.opcua.security.private_key",
    "control_system.connector.opcua.security.server_certificate",
    "control_system.connector.opcua.security.private_key_password_env",
    "control_system.connector.opcua.auth",
    "control_system.connector.opcua.auth.username",
    "control_system.connector.opcua.auth.password_env",
    "control_system.connector.opcua.probe_channel",
    "control_system.connector.opcua.writes_enabled",
    "control_system.connector.opcua.limits_checking",
    "control_system.connector.opcua.limits_checking.enabled",
    "control_system.connector.opcua.limits_checking.mode",
)

#: Keys the record gained after that pin, each with its answer: the
#: change-proposals and live-switches services' blocks (``deployment``) and
#: their panel entries (``tier``). Their lines are dropped before hashing.
SCOPED_ADDED_AFTER_PIN = (
    ("services.change_proposals.image", "deployment"),
    ("services.change_proposals", "deployment"),
    ("services.change_proposals.path", "deployment"),
    ("services.change_proposals.port", "deployment"),
    ("web.panels.change-proposals", "tier"),
    ("web.panels.change-proposals.url", "tier"),
    ("web.panels.change-proposals.door_only", "tier"),
    ("web.panels.change-proposals.read_timeout_s", "tier"),
    ("web.panels.change-proposals.enabled", "tier"),
    ("services.live_switches.image", "deployment"),
    ("services.live_switches", "deployment"),
    ("services.live_switches.path", "deployment"),
    ("services.live_switches.port", "deployment"),
    ("web.panels.live-switches", "tier"),
    ("web.panels.live-switches.url", "tier"),
    ("web.panels.live-switches.door_only", "tier"),
    ("web.panels.live-switches.enabled", "tier"),
)

#: Keys the record lost after that pin, each with the line it followed: the
#: retired gallery write switch and its block. Their lines are put back before
#: hashing, at the place they stood.
REMOVED_AFTER_PIN = (
    ("web.config_panel.enabled", "web.scaffold_gallery", "tier"),
    ("web.scaffold_gallery", "web.scaffold_gallery.write_enabled", "tier"),
)


@pytest.fixture(scope="module")
def packaged() -> Iterator[SettingsRegistry]:
    settings_registry.registry.cache_clear()
    try:
        yield settings_registry.registry()
    finally:
        settings_registry.registry.cache_clear()


def _record_text() -> str:
    return RECORD_PATH.read_text(encoding="utf-8")


def test_the_ladder_has_three_rungs() -> None:
    assert [scope.value for scope in Scope] == ["deployment", "tier", "login"]


def test_the_login_keys_are_the_tool_policies_but_setup_patch(packaged: SettingsRegistry) -> None:
    tool_keys = {
        dotted
        for dotted in packaged.keys
        if dotted.startswith("approval.tools.") and dotted.count(".") == 2
    }
    assert tool_keys - {"approval.tools.setup_patch"} == LOGIN_KEYS
    live_login = {
        dotted for dotted in packaged.keys if packaged.family_of(dotted).scope is Scope.LOGIN
    }
    assert live_login == LOGIN_KEYS


def test_the_record_answers_login_for_exactly_the_login_keys() -> None:
    answers = json.loads(_record_text())["answers"]
    assert {entry["key"] for entry in answers if entry["scope"] == "login"} == LOGIN_KEYS
    by_key = {entry["key"]: entry["scope"] for entry in answers}
    for dotted in TIER_APPROVAL_KEYS:
        assert by_key[dotted] == "tier", dotted


def test_every_other_recorded_answer_is_unchanged() -> None:
    text = _record_text()
    for dotted in ADDED_AFTER_PIN:
        line = "  " + json.dumps({"key": dotted, "scope": "deployment"}) + ",\n"
        assert text.count(line) == 1, dotted
        text = text.replace(line, "")
    for dotted, scope in SCOPED_ADDED_AFTER_PIN:
        line = "  " + json.dumps({"key": dotted, "scope": scope}) + ",\n"
        assert text.count(line) == 1, dotted
        text = text.replace(line, "")
    for before, dotted, scope in REMOVED_AFTER_PIN:
        anchor = "  " + json.dumps({"key": before, "scope": "tier"}) + ",\n"
        assert text.count(anchor) == 1, before
        line = "  " + json.dumps({"key": dotted, "scope": scope}) + ",\n"
        assert line not in text, dotted
        text = text.replace(anchor, anchor + line)
    for dotted in LOGIN_KEYS_ADDED_AFTER_PIN:
        line = "  " + json.dumps({"key": dotted, "scope": "login"}) + ",\n"
        assert text.count(line) == 1, dotted
        text = text.replace(line, "")
    for dotted in set(LOGIN_KEYS) - set(LOGIN_KEYS_ADDED_AFTER_PIN):
        line = json.dumps({"key": dotted, "scope": "login"})
        assert text.count(line) == 1, dotted
        text = text.replace(line, json.dumps({"key": dotted, "scope": "tier"}))
    for dotted in ACCESS_LEVEL_KEYS:
        line = json.dumps({"key": dotted, "scope": "tier"})
        assert text.count(line) == 1, dotted
        text = text.replace(line, json.dumps({"key": dotted, "scope": "deployment"}))
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == RECORD_BEFORE_LOGIN_SHA256


def test_the_per_action_family(packaged: SettingsRegistry) -> None:
    family = next(f for f in packaged.families if f.id == "per-action-approval")
    assert family.scope is Scope.LOGIN
    assert family.agent_may_change is False
    assert family.safety is True
    assert family.page == "permissions"
    assert family.keys == ("approval.tools.<tool>",)
    approval = next(f for f in packaged.families if f.id == "approval")
    assert approval.scope is Scope.TIER
    assert set(approval.keys) == {"approval.*", "approval.tools.setup_patch"}
    assert packaged.family_of("approval.tools.setup_patch").id == "approval"
    assert packaged.family_of("approval.tools").id == "approval"


def test_the_access_level_families(packaged: SettingsRegistry) -> None:
    guards = next(f for f in packaged.families if f.id == "access-level-guards")
    assert guards.scope is Scope.TIER
    assert guards.agent_may_change is False
    assert guards.safety is True
    assert guards.keys == ("claude_code.hooks.*",)
    models = next(f for f in packaged.families if f.id == "simulation-models")
    assert models.scope is Scope.TIER
    assert models.keys == ("simulation.models",)
    for dotted in ACCESS_LEVEL_KEYS:
        assert packaged.family_of(dotted).scope is Scope.TIER, dotted
    assert packaged.scope_of_path("claude_code.hooks.PreToolUse") is Scope.TIER
    assert packaged.scope_of_path("simulation.models") is Scope.TIER
    # Their neighbours stay the deployment's.
    assert packaged.scope_of_path("hooks.debug") is Scope.DEPLOYMENT
    assert packaged.scope_of_path("simulation.tick_s") is Scope.DEPLOYMENT


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (("approval",), Scope.TIER),
        (("approval", "tools"), Scope.TIER),
        (("approval", "enabled"), Scope.TIER),
        (("approval", "tools", "channel_read"), Scope.LOGIN),
        (("approval", "tools", "setup_patch"), Scope.TIER),
        # A tool no manifest key names is still one tool's policy.
        (("approval", "tools", "a_tool_no_key_names"), Scope.LOGIN),
        # Below a key: the nearest key decides.
        (("approval", "tools", "channel_read", "deeper"), Scope.LOGIN),
        (("approval", "tools", "setup_patch", "deeper"), Scope.TIER),
        (("approval", "default_policy", "deeper"), Scope.TIER),
        # Dotted spellings are expanded to segments first.
        (("approval.tools.channel_read",), Scope.LOGIN),
        (("approval.tools", "a_tool_no_key_names"), Scope.LOGIN),
        (("approval.tools.setup_patch",), Scope.TIER),
        (("no_section_by_this_name",), None),
        (("no_section_by_this_name", "below"), None),
    ],
)
def test_scope_of_path(
    packaged: SettingsRegistry, path: tuple[str, ...], expected: Scope | None
) -> None:
    assert packaged.scope_of_path(path) is expected


def test_scope_of_a_dotted_string(packaged: SettingsRegistry) -> None:
    assert packaged.scope_of_path("approval.tools.entry_create") is Scope.LOGIN
    assert packaged.scope_of_path("approval.tools") is Scope.TIER


def test_a_placeholder_key_classifies_the_paths_it_stands_for(
    packaged: SettingsRegistry,
) -> None:
    dotted = "apps.<app>.approval.<tool>"
    assert dotted in packaged.keys
    expected = packaged.family_of(dotted).scope
    assert packaged.scope_of_path(("apps", "my_app", "approval", "my_tool")) is expected
    assert packaged.scope_of_path(("apps", "my_app", "approval", "my_tool", "x")) is expected


def test_every_manifest_key_answers_its_family_scope(packaged: SettingsRegistry) -> None:
    mismatches = [
        dotted
        for dotted in packaged.keys
        if packaged.scope_of_path(tuple(dotted.split("."))) is not packaged.family_of(dotted).scope
    ]
    assert not mismatches, mismatches[:20]


def test_a_deployment_key_answers_deployment(packaged: SettingsRegistry) -> None:
    dotted = next(d for d in packaged.keys if packaged.family_of(d).scope is Scope.DEPLOYMENT)
    assert packaged.scope_of_path(tuple(dotted.split("."))) is Scope.DEPLOYMENT


def _family(scope: str, keys: list[str]) -> dict:
    return {
        "label": f"A {scope} family",
        "meaning": "What it decides.",
        "scope": scope,
        "change_by": "profile",
        "agent_may_change": True,
        "safety": False,
        "takes_effect": "rebuild",
        "keys": keys,
    }


def test_a_path_under_no_key_takes_the_most_specific_glob(tmp_path: Path) -> None:
    manifest = {
        "keys": {
            "a": {"default": "n/a"},
            "b.k.c": {"default": "n/a"},
            "b.k.c.d": {"default": "n/a"},
        },
        "page_sections": [],
        "setting_families": {
            "broad": _family("deployment", ["a", "b.<n>.c.*"]),
            "narrow": _family("login", ["b.<n>.c.d"]),
        },
    }
    path = tmp_path / "manifest.yml"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    reg = settings_registry.load_registry(path)
    # No key lies at or above b.other.c: the globs alone decide.
    assert reg.scope_of_path(("b", "other", "c")) is Scope.DEPLOYMENT
    assert reg.scope_of_path(("b", "other", "c", "d")) is Scope.LOGIN
    assert reg.scope_of_path(("b", "other", "c", "d", "e")) is Scope.LOGIN
    assert reg.scope_of_path(("b", "other")) is None
    # Under a key, a family claim deeper than that key still wins.
    assert reg.scope_of_path(("b", "k", "c")) is Scope.DEPLOYMENT
    assert reg.scope_of_path(("b", "k", "c", "d")) is Scope.LOGIN
