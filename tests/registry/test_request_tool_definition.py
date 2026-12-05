"""The agent's request filing tool in the server definition and the render (D20, D5).

``request_file`` is an acting tool of ``osprey_workspace``: it is asked for and
carries the approval hook, so plan mode and the headless floor refuse it, and
it is no write the switch governs. The server registers it only where the
render offers it (:func:`osprey.registry.mcp.request_tool_offered`): Requests
on, and a login wall in front of the web terminals. The render carries that
answer as a ctx key, read from the same predicate.
"""

from __future__ import annotations

import pytest

from osprey.agent_runner import write_tools
from osprey.registry.mcp import (
    _APPROVAL,
    _WRITES_CHECK,
    FRAMEWORK_SERVERS,
    REQUEST_TOOL,
    REQUEST_TOOL_KEY,
    governed_write_tools,
    plan_mode_denied_tools,
    request_tool_offered,
    resolve_servers,
    server_side_effect_tools,
)

QUALIFIED = f"mcp__osprey_workspace__{REQUEST_TOOL}"
_WALLED = {"enabled": True, "auth": {"method": "password"}}


@pytest.fixture(scope="module")
def sdef():
    return FRAMEWORK_SERVERS["osprey_workspace"]


def _workspace(ctx: dict) -> dict:
    servers = resolve_servers({}, ctx)
    return next(s for s in servers if s["name"] == "osprey_workspace")


def test_the_tool_is_asked_for_and_carries_the_approval_hook_alone(sdef):
    assert REQUEST_TOOL == "request_file"
    assert REQUEST_TOOL in sdef.permissions_ask
    assert REQUEST_TOOL not in sdef.permissions_allow
    [rule] = [r for r in sdef.hooks_pre if r.matcher == QUALIFIED]
    assert rule.hooks == [_APPROVAL]
    assert _WRITES_CHECK not in rule.hooks


def test_the_tool_is_acting(sdef):
    """Plan mode and the headless floor take "acting" from this one classifier."""
    assert QUALIFIED in server_side_effect_tools(sdef)
    assert REQUEST_TOOL not in sdef.plan_mode_allowed
    assert REQUEST_TOOL not in sdef.audited_reads


@pytest.mark.parametrize("offered", [True, False])
def test_plan_mode_refuses_it_and_the_switch_does_not_govern_it(offered):
    servers = resolve_servers({}, {REQUEST_TOOL_KEY: offered})
    assert QUALIFIED in plan_mode_denied_tools(servers, [])
    assert QUALIFIED not in governed_write_tools(servers)


def test_the_headless_floor_refuses_it():
    assert QUALIFIED in write_tools._registry_side_effect_tools()


@pytest.mark.parametrize("offered", [True, False, None])
def test_the_gate_renders_whatever_the_key_says(offered):
    """The ask row and hook rule never depend on the key, so no floor does."""
    ctx = {} if offered is None else {REQUEST_TOOL_KEY: offered}
    workspace = _workspace(ctx)
    assert REQUEST_TOOL in workspace["permissions_ask"]
    assert REQUEST_TOOL not in workspace["permissions_allow"]
    assert QUALIFIED in [rule["matcher"] for rule in workspace["hooks_pre"]]


@pytest.mark.parametrize(("ctx", "withheld"), [({}, True), ({REQUEST_TOOL_KEY: True}, False)])
def test_the_server_withholds_it_at_the_keys_default(sdef, ctx, withheld):
    assert (REQUEST_TOOL in sdef.withheld_optional_tools(ctx)) is withheld


@pytest.mark.parametrize(
    ("config", "offered"),
    [
        ({"modules": {"web_terminals": _WALLED}}, True),
        ({"modules": {"web_terminals": {"enabled": True, "auth": {"method": "oidc"}}}}, True),
        ({"requests": {"enabled": False}, "modules": {"web_terminals": _WALLED}}, False),
        ({"modules": {"web_terminals": {"enabled": True, "auth": {"method": "token"}}}}, False),
        ({"modules": {"web_terminals": {"enabled": True, "auth": {"method": "none"}}}}, False),
        ({"modules": {"web_terminals": {"enabled": True}}}, False),
        # The shape of every login render: attached to its deployment, so its
        # own terminal tier is off, behind the deployment's inherited wall.
        ({"modules": {"web_terminals": {**_WALLED, "enabled": False}}}, True),
        ({}, False),
        (None, False),
    ],
    ids=[
        "password-wall",
        "oidc-wall",
        "requests-off",
        "token",
        "open",
        "no-auth-stanza",
        "attached-login",
        "no-terminals",
        "no-config",
    ],
)
def test_offered_where_requests_are_on_and_a_person_can_be_behind_the_login(config, offered):
    assert request_tool_offered(config) is offered


def test_the_render_context_carries_the_predicate(tmp_path):
    """Both render paths read the key out of config_derived_context."""
    from osprey.cli.templates.claude_code import config_derived_context

    walled = {"modules": {"web_terminals": _WALLED}}
    assert config_derived_context(walled, tmp_path)[REQUEST_TOOL_KEY] is True
    off = {"requests": {"enabled": False}, **walled}
    assert config_derived_context(off, tmp_path)[REQUEST_TOOL_KEY] is False


def _login_render(tmp_path, root_config: dict, layer: str = "tiers/ops.yml"):
    """The config a real login render carries, resolved through the build merge."""
    import yaml

    from osprey.cli.build_profile_archiver import _expand_dotted
    from osprey.cli.build_profile_merge import resolve_profile_document

    repo = tmp_path / "repo"
    repo.mkdir()
    root = {"name": "Facility", "deploy_services": True, "config": root_config}
    (repo / "profile.yml").write_text(yaml.safe_dump(root), encoding="utf-8")
    path = repo / layer
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump({"name": "Ops"}), encoding="utf-8")
    raw = resolve_profile_document(yaml.safe_load(path.read_text()), path, warn=False).raw
    return _expand_dotted(raw["config"])


@pytest.mark.parametrize(
    ("auth", "offered"), [("password", True), ("oidc", True), ("token", False), (None, False)]
)
def test_a_login_render_behind_the_deployments_wall_offers_it(tmp_path, auth, offered):
    """A tiers/ login is attached (its own terminal tier pinned off) yet offers the tool."""
    from osprey.cli.templates.claude_code import config_derived_context

    root_config = {"modules.web_terminals.enabled": True}
    if auth is not None:
        root_config["modules.web_terminals.auth.method"] = auth
    config = _login_render(tmp_path, root_config)
    assert config["modules"]["web_terminals"]["enabled"] is False
    assert request_tool_offered(config) is offered
    assert config_derived_context(config, tmp_path)[REQUEST_TOOL_KEY] is offered


def test_a_login_render_where_requests_are_off_withholds_it(tmp_path):
    config = _login_render(
        tmp_path,
        {
            "modules.web_terminals.enabled": True,
            "modules.web_terminals.auth.method": "password",
            "requests.enabled": False,
        },
    )
    assert request_tool_offered(config) is False


# -- the confirm declaration matches the tool -------------------------------------


def test_the_confirm_declaration_names_the_tools_kinds_and_its_whole_input():
    """The prompt binds exactly the input the tool files; there is no attach field (D10)."""
    from osprey.mcp_server.workspace.tools import request_file as tool
    from osprey.registry.mcp import (
        REQUEST_CONFIRM_FIELD,
        REQUEST_CONFIRM_OVER,
        REQUEST_TOOL_FULL_NAME,
        request_tool_confirm,
    )

    declared = request_tool_confirm({"modules": {"web_terminals": _WALLED}})[REQUEST_TOOL_FULL_NAME]
    assert declared["kinds"] == list(tool.AGENT_KINDS)
    assert "notice" not in declared["kinds"]
    [digest] = declared["bind"]["input_digests"]
    assert digest == {"field": REQUEST_CONFIRM_FIELD, "over": list(REQUEST_CONFIRM_OVER)}
    assert REQUEST_CONFIRM_FIELD == tool.CONFIRM_FIELD
    assert tuple(REQUEST_CONFIRM_OVER) == tool.CONFIRM_OVER
    assert not any("session" in name or "attach" in name for name in REQUEST_CONFIRM_OVER)


def test_the_confirm_declaration_uses_no_retired_request_words():
    from osprey.registry.mcp import REQUEST_TOOL_FULL_NAME, request_tool_confirm

    declared = request_tool_confirm({"modules": {"web_terminals": _WALLED}})[REQUEST_TOOL_FULL_NAME]
    lines = " ".join(declared["errors"].values()).lower()
    for retired in ("accept", "decide", "waiting", "live", "until an admin answers"):
        assert retired not in lines, retired


def test_no_confirm_is_declared_where_the_tool_is_not_offered():
    from osprey.registry.mcp import request_tool_confirm

    assert request_tool_confirm({}) == {}
    assert request_tool_confirm({"requests": {"enabled": False}}) == {}
