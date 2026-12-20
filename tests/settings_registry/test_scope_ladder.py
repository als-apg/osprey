"""The scope ladder: deployment, tier, login — and the one place a path learns its rung.

A setting is decided at one of three rungs: once for the deployment, per access
level (``tier``), or per login (``login``: the access level or one person may set
it). Today the only login-scoped settings are the per-action approval policies,
``approval.tools.<tool>``, except ``setup_patch``: changing the deployment setup
stays an access-level decision.

These tests hold the packaged manifest to that, and
:meth:`SettingsRegistry.scope_of_path` to the rule that classifies any config
path, manifest key or not.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from osprey import settings_registry
from osprey.settings_registry import Scope, SettingsRegistry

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


@pytest.fixture(scope="module")
def packaged() -> Iterator[SettingsRegistry]:
    settings_registry.registry.cache_clear()
    try:
        yield settings_registry.registry()
    finally:
        settings_registry.registry.cache_clear()


def test_the_login_keys_are_the_tool_policies_but_setup_patch(packaged: SettingsRegistry) -> None:
    tool_keys = {
        dotted
        for dotted in packaged.keys
        if dotted.startswith("approval.tools.") and dotted.count(".") == 2
    }
    live_login = {
        dotted for dotted in packaged.keys if packaged.family_of(dotted).scope is Scope.LOGIN
    }
    assert live_login == tool_keys - {"approval.tools.setup_patch"}
    assert packaged.family_of("approval.tools.setup_patch").scope is Scope.TIER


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


def test_the_machine_a_session_starts_on_is_an_access_level_choice(
    packaged: SettingsRegistry,
) -> None:
    target = next(f for f in packaged.families if f.id == "control-target")
    assert target.scope is Scope.TIER
    assert target.agent_may_change is False
    assert target.safety is True
    assert target.keys == ("control_system.type",)
    assert packaged.scope_of_path("control_system.type") is Scope.TIER
    # How each connector reaches its machine stays the deployment's.
    assert packaged.scope_of_path("control_system.connector") is Scope.DEPLOYMENT
    assert packaged.scope_of_path("control_system.connector.epics.gateways") is Scope.DEPLOYMENT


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
