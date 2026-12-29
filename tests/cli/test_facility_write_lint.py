"""The facility write errors: undeclared write-looking tools.

A facility server that declares ``writes:`` names its write tools itself. A
tool on such a server that asks for permission, or whose name says it destroys
state, and that the list leaves out, is an error naming the list to add it to.
A server with no list is not judged: it keeps the whole-server gate.

The lint rides the deploy-aware errors path, so ``osprey build`` and
``osprey validate`` refuse alike. ``control_system.write_tools`` is refused at
the parse point (``tests/cli/test_retired_spellings_refused.py``).
"""

from __future__ import annotations

from typing import Any

import pytest

from osprey.cli.build_profile_deploy import (
    deploy_aware_config_errors,
    deploy_aware_config_warnings,
    facility_write_errors,
)
from osprey.cli.build_profile_schema import McpServerDef


def _undeclared(errors: list[str]) -> list[str]:
    return [w for w in errors if "not in its `writes:` list" in w]


def _server(*, ask=(), allow=(), writes=None) -> McpServerDef:
    perms: dict[str, list[str]] = {}
    if ask:
        perms["ask"] = list(ask)
    if allow:
        perms["allow"] = list(allow)
    return McpServerDef(command="run-it", permissions=perms, writes=writes)


# --- undeclared write-looking tools on a declaring server --------------------


def test_an_asked_tool_missing_from_writes_is_an_error() -> None:
    servers = {"magnets": _server(ask=["mcp__magnets__ramp"], writes=["set_value"])}

    (error,) = _undeclared(deploy_aware_config_errors(None, {}, mcp_servers=servers, groups=()))

    assert "mcp_servers.magnets" in error
    assert "`ramp`" in error
    assert "permissions.ask" in error
    assert "mcp_servers.magnets.writes" in error


@pytest.mark.parametrize("tool", ["delete_entry", "ClearCache", "purge"])
def test_a_destructive_name_missing_from_writes_is_an_error(tool: str) -> None:
    servers = {"logbook": _server(allow=[f"mcp__logbook__{tool}"], writes=[])}

    (error,) = _undeclared(facility_write_errors({}, servers))

    assert f"`{tool}`" in error
    assert "destructive" in error
    assert "mcp_servers.logbook" in error


@pytest.mark.parametrize(
    ("entry", "quoted"),
    [
        ("ramp", "`ramp`"),
        # The entry is judged as written: it is not this server's prefix, so the
        # whole entry is the name the error quotes.
        ("mcp__other__ramp", "`mcp__other__ramp`"),
    ],
    ids=["bare-entry", "another-servers-prefix"],
)
def test_an_undeclared_permission_entry_is_quoted_as_written(entry, quoted) -> None:
    servers = {"magnets": _server(ask=[entry], writes=["set_value"])}

    (error,) = _undeclared(facility_write_errors({}, servers))

    assert quoted in error


def test_a_declared_tool_is_not_flagged() -> None:
    servers = {
        "magnets": _server(
            ask=["mcp__magnets__set_value"],
            allow=["mcp__magnets__delete_setpoint", "mcp__magnets__get_value"],
            writes=["set_value", "delete_setpoint"],
        )
    }

    assert _undeclared(facility_write_errors({}, servers)) == []


def test_an_allowed_plain_read_is_not_flagged() -> None:
    servers = {"magnets": _server(allow=["mcp__magnets__get_value"], writes=["set_value"])}

    assert _undeclared(facility_write_errors({}, servers)) == []


def test_a_wildcard_permission_is_not_a_tool_name() -> None:
    servers = {"magnets": _server(ask=["mcp__magnets__.*"], writes=["set_value"])}

    assert _undeclared(facility_write_errors({}, servers)) == []


def test_a_list_less_server_with_asked_tools_is_not_judged() -> None:
    servers = {
        "magnets": _server(ask=["mcp__magnets__ramp", "mcp__magnets__delete_all"], writes=None)
    }

    assert deploy_aware_config_errors(None, {}, mcp_servers=servers, groups=()) == []


def test_one_error_per_undeclared_tool() -> None:
    servers = {
        "magnets": _server(
            ask=["mcp__magnets__ramp", "mcp__magnets__wipe_log"], writes=["set_value"]
        )
    }

    errors = _undeclared(facility_write_errors({}, servers))

    assert len(errors) == 2
    assert any("`ramp`" in w for w in errors)
    assert any("`wipe_log`" in w for w in errors)


def test_a_dict_server_definition_is_read_the_same() -> None:
    servers: dict[str, Any] = {
        "magnets": {"permissions": {"ask": ["mcp__magnets__ramp"]}, "writes": ["set_value"]}
    }

    (error,) = _undeclared(facility_write_errors({}, servers))

    assert "`ramp`" in error


def test_persisted_claude_code_servers_are_linted_too() -> None:
    config = {
        "claude_code": {
            "servers": {
                "magnets": {
                    "permissions": {"ask": ["mcp__magnets__ramp"]},
                    "writes": ["set_value"],
                }
            }
        }
    }

    (error,) = _undeclared(deploy_aware_config_errors(None, config, groups=()))

    assert "magnets" in error
    assert "`ramp`" in error


def test_dotted_claude_code_servers_are_linted_too() -> None:
    config = {
        "claude_code.servers.magnets.permissions": {"ask": ["mcp__magnets__ramp"]},
        "claude_code.servers.magnets.writes": ["set_value"],
    }

    (error,) = _undeclared(deploy_aware_config_errors(None, config, groups=()))

    assert "`ramp`" in error


def test_a_server_in_both_places_is_named_once() -> None:
    servers = {"magnets": _server(ask=["mcp__magnets__ramp"], writes=["set_value"])}
    config = {
        "claude_code": {
            "servers": {
                "magnets": {
                    "permissions": {"ask": ["mcp__magnets__ramp"]},
                    "writes": ["set_value"],
                }
            }
        }
    }

    assert len(_undeclared(facility_write_errors(config, servers))) == 1


def test_a_disabled_persisted_server_is_not_linted() -> None:
    config = {
        "claude_code": {
            "servers": {
                "magnets": {
                    "enabled": False,
                    "permissions": {"ask": ["mcp__magnets__ramp"]},
                    "writes": ["set_value"],
                }
            }
        }
    }

    assert _undeclared(facility_write_errors(config)) == []


def test_an_undeclared_tool_is_an_error_and_not_a_warning() -> None:
    servers = {"magnets": _server(ask=["mcp__magnets__ramp"], writes=["set_value"])}

    assert (
        len(_undeclared(deploy_aware_config_errors(None, {}, mcp_servers=servers, groups=()))) == 1
    )
    assert deploy_aware_config_warnings(None, {}, groups=()) == []
