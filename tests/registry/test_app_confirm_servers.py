"""An application's confirm tools on its projected server.

``tools.confirm`` is projected as the server's ``confirms:``. The tests pin
the key's path through the loader, the persisted config and the registry, and
the two renders: on a ``never`` render and an ``allowed`` one alike the tool is
asked for, is no write, carries the approval hook alone, and has its
declaration in ``hook_config.json``.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
import yaml

from osprey.agent_runner import write_tools
from osprey.apps.manifest import parse_manifest
from osprey.apps.projection import project_login
from osprey.apps.rules import AppSelection, LoginSelection
from osprey.cli.build_profile_load import _parse_profile
from osprey.cli.templates import claude_code
from osprey.cli.templates.manager import TemplateManager
from osprey.registry.mcp import (
    _APPROVAL_PREFLIGHT,
    _custom_server_from_spec,
    canopy_push_confirm,
    facility_write_tools,
    governed_write_tools,
    request_tool_confirm,
    resolve_servers,
    server_side_effect_tools,
)
from osprey_connectors.errors import BuildProfileError
from tests._preset_data import create_project_as_built
from tests.apps._contract import with_contract

SHARE: dict[str, Any] = with_contract(
    {
        "name": "share",
        "containers": {"share": {"runtime": "osprey", "health": "/health"}},
        "panel": {"label": "Share", "container": "share"},
        "tools": {
            "module": "share_app.tools",
            "read": ["share_status"],
            "confirm": [
                {
                    "tool": "propose_screen",
                    "prompt": "Propose {{ input.draft_id }}",
                    "route": ["POST", "/api/proposals"],
                    "bind": {
                        "input_digests": [{"field": "approved_request", "over": ["draft_id"]}]
                    },
                }
            ],
        },
    }
)
TOOL = "mcp__share__propose_screen"
CONFIG: dict[str, Any] = {"services": {"share": {"port": 18961}}}


def _project(tier: str = "never") -> dict[str, Any]:
    login = LoginSelection(
        audience="person",
        apps={"share": AppSelection(shown=True)},
        tier=tier,  # type: ignore[arg-type]
        shared_cards=(),
    )
    manifest = parse_manifest(copy.deepcopy(SHARE), app="share")
    return project_login([manifest], CONFIG, login)


def _spec() -> dict[str, Any]:
    return _project()["mcp_servers"]["share"]


def _profile_servers(**servers: dict) -> dict:
    return _parse_profile({"mcp_servers": servers}).mcp_servers


# --- loader and persistence -------------------------------------------------------


def test_the_loader_admits_the_projected_server() -> None:
    server = _profile_servers(share=_spec())["share"]
    assert server.confirms == ["propose_screen"]
    assert server.writes == []
    assert server.app == "share"


def test_a_server_that_names_no_application_may_not_carry_confirms() -> None:
    spec = {"command": "python", "args": ["-m", "x"], "confirms": ["propose_screen"]}
    with pytest.raises(BuildProfileError, match="confirms is an application server's key"):
        _profile_servers(share=spec)


@pytest.mark.parametrize(
    "confirms",
    ["propose_screen", ["mcp__share__propose_screen"], ["propose_.*"], [3], ["a", "a"]],
)
def test_the_loader_refuses_a_malformed_confirms(confirms) -> None:
    with pytest.raises(BuildProfileError, match="MCP server 'share' confirms"):
        _profile_servers(share={**_spec(), "confirms": confirms})


def test_the_loader_refuses_a_tool_that_is_a_write_and_a_confirm_tool() -> None:
    spec = {**_spec(), "writes": ["propose_screen"]}
    with pytest.raises(BuildProfileError, match="never both"):
        _profile_servers(share=spec)


def test_persistence_writes_confirms_beside_app(tmp_path) -> None:
    from osprey.cli.build_persistence import _persist_mcp_servers

    (tmp_path / "config.yml").write_text("project_name: p\n")
    _persist_mcp_servers(tmp_path, _profile_servers(share=_spec()))
    spec = yaml.safe_load((tmp_path / "config.yml").read_text())["claude_code"]["servers"]["share"]
    assert spec["confirms"] == ["propose_screen"]
    assert spec["app"] == "share"


def test_a_server_without_confirm_tools_persists_no_key(tmp_path) -> None:
    from osprey.cli.build_persistence import _persist_mcp_servers

    (tmp_path / "config.yml").write_text("project_name: p\n")
    spec = {k: v for k, v in _spec().items() if k != "confirms"}
    _persist_mcp_servers(tmp_path, _profile_servers(share=spec))
    saved = yaml.safe_load((tmp_path / "config.yml").read_text())
    assert "confirms" not in saved["claude_code"]["servers"]["share"]


# --- registry ---------------------------------------------------------------------


def test_a_confirm_tool_is_asked_for_and_carries_the_approval_hook_alone() -> None:
    sdef = _custom_server_from_spec("share", _spec())
    assert sdef is not None
    assert sdef.confirms == ("propose_screen",)
    assert sdef.permissions_ask == ["propose_screen"]
    assert sdef.permissions_allow == ["share_status"]
    assert [(rule.matcher, rule.hooks) for rule in sdef.hooks_pre] == [
        (TOOL, [_APPROVAL_PREFLIGHT])
    ]


def test_a_confirm_tool_is_no_write_and_is_side_effecting() -> None:
    sdef = _custom_server_from_spec("share", _spec())
    assert sdef is not None
    servers = resolve_servers({"servers": {"share": _spec()}}, {"project_root": "/tmp/p"})
    assert facility_write_tools(servers) == []
    assert TOOL not in governed_write_tools(servers)
    assert TOOL in server_side_effect_tools(sdef)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"app": None}, "names no application"),
        ({"confirms": "propose_screen"}, "must be a list of bare tool names"),
        ({"confirms": ["propose_.*"]}, "must be a list of bare tool names"),
        ({"confirms": ["channel_write"]}, "reserves"),
        ({"writes": ["propose_screen"]}, "another list"),
        ({"permissions": {"allow": ["propose_screen"]}}, "another list"),
        ({"permissions": {"ask": ["mcp__share__propose_screen"]}}, "another list"),
    ],
)
def test_the_registry_refuses_a_confirms_it_cannot_hold(change, message) -> None:
    spec = {k: v for k, v in {**_spec(), **change}.items() if v is not None}
    with pytest.raises(ValueError, match=message):
        _custom_server_from_spec("share", spec)


def test_a_read_only_run_blocks_the_confirm_tool(tmp_path) -> None:
    config = {"claude_code": {"servers": {"share": _spec()}}}
    (tmp_path / "config.yml").write_text(yaml.safe_dump(config))
    assert TOOL in write_tools._custom_server_side_effect_tools(tmp_path)


# --- the renders ------------------------------------------------------------------

_PROJECTS = 0


def _render(tmp_path, tier: str):
    global _PROJECTS
    _PROJECTS += 1
    manager = TemplateManager()
    project_dir = create_project_as_built(
        manager,
        project_name=f"app-confirms-{_PROJECTS}",
        output_dir=tmp_path,
        context={"channel_finder_mode": "hierarchical"},
    )
    from osprey.cli.build_persistence import _persist_mcp_servers

    projected = _project(tier)
    _persist_mcp_servers(project_dir, _profile_servers(share=projected["mcp_servers"]["share"]))
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    config["control_system"]["writes"] = tier
    config["apps"] = projected["apps"]
    config["dispatch"] = projected["dispatch"]
    config.setdefault("web", {}).setdefault("panels", {})["share"] = {"enabled": True}
    (project_dir / "config.yml").write_text(yaml.dump(config))
    ctx = claude_code.build_claude_code_context(
        manager.template_root, manager.jinja_env, project_dir, config
    )
    manager.regenerate_claude_code(project_dir)
    return project_dir, ctx


@pytest.mark.parametrize("tier", ["never", "allowed"])
def test_every_tier_renders_the_confirm_tool_asked_and_declared(tmp_path, tier) -> None:
    project_dir, ctx = _render(tmp_path, tier)

    assert TOOL not in claude_code._rendered_deny_list(ctx)
    assert TOOL not in ctx["facility_write_tools"]
    settings = json.loads((project_dir / ".claude" / "settings.json").read_text())
    assert TOOL in settings["permissions"]["ask"]
    assert TOOL not in settings["permissions"]["allow"]
    assert TOOL not in settings["permissions"]["deny"]
    (rule,) = [r for r in settings["hooks"]["PreToolUse"] if r["matcher"] == TOOL]
    commands = [hook["command"] for hook in rule["hooks"]]
    assert len(commands) == 1 and "osprey_approval.py" in commands[0]

    hook_config = json.loads((project_dir / ".claude" / "hooks" / "hook_config.json").read_text())
    # Beside the framework's own confirms, which a render with Requests on and a
    # login wall carries whatever its applications declare.
    config = yaml.safe_load((project_dir / "config.yml").read_text())
    assert hook_config["app_confirms"] == {
        TOOL: {"app": "share", **_project(tier)["apps"]["share"]["confirm"]["propose_screen"]},
        **request_tool_confirm(config),
        **canopy_push_confirm(config),
    }
    assert TOOL not in hook_config["app_approvals"]
    assert TOOL not in hook_config["write_tools"]
    assert TOOL not in hook_config["governed_tools"]
    assert any(TOOL.startswith(prefix) for prefix in hook_config["approval_prefixes"])


def test_a_render_with_no_confirm_tool_declares_none(tmp_path) -> None:
    ctx = claude_code.config_derived_context({}, tmp_path)
    assert ctx["app_confirms"] == {}
