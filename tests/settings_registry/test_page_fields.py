"""The packaged registry carries every word the settings page prints, and marks secrets.

The settings page writes no words of its own: an action's plain name and group
come from its ``approval.tools.<tool>`` row, every other sentence from the
``copy`` of its page section. These tests hold the packaged manifest to that
against the framework's own servers, so a newly gated tool, a new server or a
new limits mode cannot reach the page without its words:

* every approval-gated framework tool the page lists as a permission has a row
  with a label and a group;
* every governed tool (writes check and approval) has a write-switch phrase,
  every fixed action a Fixed line, every framework server a Reaches phrase,
  and every limits mode its empty state and its mode lines;
* every key whose name the setup tool's masking rule reads as a credential is
  marked ``secret``, so the page never serves its value.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from osprey import settings_registry
from osprey.mcp_server.workspace.tools.setup import _Masking, _masking_for_key
from osprey.registry.mcp import (
    FRAMEWORK_SERVERS,
    rule_carries_approval,
    rule_carries_writes_check,
)
from osprey.settings_registry import SettingsRegistry, ValueType
from osprey_connectors.types import LIMITS_MODES

#: Approval-gated tools the Permissions rows leave out, each with the reason.
NOT_A_PERMISSION_ROW = {
    # Picks which machine the write switch points at; the page never offers it
    # as a per-action policy.
    "control_target_set",
}

#: The fixed actions: listed under Fixed with a sentence, never offered as a
#: policy. ``setup_patch`` is approval-gated and keeps its access-level row;
#: ``health_check_full`` asks through the health server's own ask list.
FIXED_ACTIONS = ("setup_patch", "health_check_full")

#: The label of the key that marks the admin login.
ADMIN_LOGIN_KEY = "web.config_panel.enabled"

#: Declared types under which a value can never be a string, so a name the
#: masking rule reads only for strings (``max_tokens``) holds no credential.
_NON_STRING_TYPES = (ValueType.BOOL, ValueType.INT, ValueType.NUMBER)


@pytest.fixture(scope="module")
def packaged() -> Iterator[SettingsRegistry]:
    settings_registry.registry.cache_clear()
    try:
        yield settings_registry.registry()
    finally:
        settings_registry.registry.cache_clear()


def _gated_tools() -> dict[str, bool]:
    """Every approval-gated framework tool, mapped to whether it is also write-checked."""
    gated: dict[str, bool] = {}
    for server in FRAMEWORK_SERVERS.values():
        for rule in server.hooks_pre:
            hooks = [{"command": entry.command} for entry in rule.hooks]
            if rule_carries_approval(hooks):
                tool = rule.matcher.rsplit("__", 1)[-1]
                gated[tool] = rule_carries_writes_check(hooks)
    return gated


def _copy(reg: SettingsRegistry, section_id: str):
    return next(section for section in reg.sections if section.id == section_id).copy


def test_the_framework_gates_tools_of_both_kinds() -> None:
    gated = _gated_tools()
    assert any(gated.values()) and not all(gated.values())
    assert "setup_patch" in gated
    assert "health_check_full" not in gated


def test_every_gated_framework_tool_has_a_labelled_row(packaged: SettingsRegistry) -> None:
    listed = {
        tool
        for tool, governed in _gated_tools().items()
        if not governed and tool not in NOT_A_PERMISSION_ROW and tool not in FIXED_ACTIONS
    }
    unlabelled = []
    for tool in sorted(listed):
        row = packaged.keys.get(f"approval.tools.{tool}")
        if row is None or not row.label or not row.group:
            unlabelled.append(tool)
    assert not unlabelled, f"gated tools without a labelled, grouped row: {unlabelled}"


def test_a_governed_tool_has_no_row(packaged: SettingsRegistry) -> None:
    governed = sorted(tool for tool, both in _gated_tools().items() if both)
    assert governed
    rows = [tool for tool in governed if f"approval.tools.{tool}" in packaged.keys]
    assert not rows, f"tools that follow the write switch carry a policy row: {rows}"


def test_every_governed_tool_has_a_write_switch_phrase(packaged: SettingsRegistry) -> None:
    phrases = _copy(packaged, "permissions")["write_switch_actions"]
    governed = {tool for tool, both in _gated_tools().items() if both}
    assert governed <= set(phrases), sorted(governed - set(phrases))
    assert set(phrases) <= governed, sorted(set(phrases) - governed)


def test_every_fixed_action_has_a_fixed_line(packaged: SettingsRegistry) -> None:
    fixed = _copy(packaged, "permissions")["fixed"]
    assert set(fixed) == set(FIXED_ACTIONS)
    assert packaged.keys["approval.tools.setup_patch"].label
    health = FRAMEWORK_SERVERS["health"]
    assert "health_check_full" in health.permissions_ask


def test_the_permissions_copy_states_the_values_and_approval_off(
    packaged: SettingsRegistry,
) -> None:
    copy = _copy(packaged, "permissions")
    for name in ("asks", "runs", "approval_off", "other_group", "fixed_group", "login_only"):
        assert copy[name].strip(), name
    assert copy["approval_off"].endswith(".")


def test_every_framework_server_has_a_reaches_phrase(packaged: SettingsRegistry) -> None:
    reaches = _copy(packaged, "assistant")["reaches"]
    assert set(FRAMEWORK_SERVERS) <= set(reaches), sorted(set(FRAMEWORK_SERVERS) - set(reaches))


def test_every_limits_mode_has_its_lines(packaged: SettingsRegistry) -> None:
    limits = _copy(packaged, "channel-limits")
    checks = _copy(packaged, "checks")
    for name, lines in (
        ("empty state", limits["empty"]),
        ("mode line", limits["unlisted"]),
        ("checks value", checks["limits"]),
    ):
        assert set(lines) == set(LIMITS_MODES), name


def test_every_page_section_is_provisional_and_has_copy(packaged: SettingsRegistry) -> None:
    for section in packaged.sections:
        assert section.provisional is True, section.id
        assert section.copy, section.id


def test_every_group_is_page_copy(packaged: SettingsRegistry) -> None:
    groups = {row.group for row in packaged.keys.values() if row.group is not None}
    assert groups
    for group in groups:
        assert group == group.strip() and not group.endswith("."), group


def test_the_admin_login_key_is_labelled(packaged: SettingsRegistry) -> None:
    row = packaged.keys[ADMIN_LOGIN_KEY]
    assert row.label == "Admin login"
    note = row.raw["note"]
    assert "admin login" in note
    assert "/api/config" not in note


def _names_a_credential(dotted: str, row) -> bool:
    """The setup tool's masking rule, read over a key's segments and its declared type."""
    level = max(_masking_for_key(segment) for segment in dotted.split("."))
    if level is _Masking.EVERY_SCALAR:
        return True
    return level is _Masking.STRINGS and row.type not in _NON_STRING_TYPES


def test_every_key_the_name_rule_reads_as_a_credential_is_secret(
    packaged: SettingsRegistry,
) -> None:
    unmarked = [
        dotted
        for dotted, row in packaged.keys.items()
        if _names_a_credential(dotted, row) and not row.secret
    ]
    assert not unmarked, f"credential-named keys not marked secret: {unmarked}"


def test_the_name_rule_marks_real_credentials(packaged: SettingsRegistry) -> None:
    secret = {dotted for dotted, row in packaged.keys.items() if row.secret}
    assert "api.jev.routes.openai.api_key" in secret
    assert "modules.web_terminals.auth.oidc.client_secret_env" in secret
    # A typed count under a token word holds no credential.
    assert "api.jev.routes.openai.max_request_tokens" not in secret
