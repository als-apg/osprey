"""``tools.confirm``: an application tool that acts outside the control system.

The manifest declares it, the rules hold its shape, and the projection carries
it to every login that shows the application, whatever the login's write tier:
its declaration under ``apps.<name>.confirm``, its route under the panel's
``confirm_routes``, its name in the server's ``confirms`` and in the tools no
dispatch job runs.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from osprey.apps.errors import AppManifestError
from osprey.apps.manifest import AppManifest, parse_manifest
from osprey.apps.projection import project_login
from osprey.apps.rules import AppSelection, LoginSelection, Reserved, validate

from ._contract import with_contract

PORT = 18960

SHARE: dict[str, Any] = with_contract(
    {
        "name": "share",
        "containers": {"share": {"runtime": "osprey", "health": "/health", "env": ["FORGE_TOKEN"]}},
        "panel": {
            "label": "Share",
            "container": "share",
            "agent_routes": [["GET", "/api/status"]],
        },
        "tools": {
            "module": "share.tools",
            "read": ["share_status"],
            "confirm": [
                {
                    "tool": "propose_screen",
                    "prompt": "Propose {{ input.draft_id }}: {{ input.title }}",
                    "route": ["POST", "/api/proposals"],
                    "bind": {
                        "input_digests": [
                            {"field": "approved_request", "over": ["draft_id", "title"]}
                        ]
                    },
                }
            ],
            "errors": {"unreachable": "Try again later.", "refused": "Ask again."},
        },
    }
)

CONFIG: dict[str, Any] = {"services": {"share": {"port": PORT}}}
EMPTY = Reserved(services=frozenset(), panels=frozenset(), servers=frozenset(), names=frozenset())
ROUTE = {"method": "POST", "path": "/api/proposals"}


def _manifest(**confirm: Any) -> AppManifest:
    raw = copy.deepcopy(SHARE)
    raw["tools"]["confirm"][0].update(confirm)
    return parse_manifest(raw, app="share")


def _login(tier: str, audience: str = "person") -> LoginSelection:
    return LoginSelection(
        audience=audience,  # type: ignore[arg-type]
        apps={"share": AppSelection(shown=True)},
        tier=tier,  # type: ignore[arg-type]
        shared_cards=("control-room",) if audience == "shared" else (),
    )


def _rules(manifest: AppManifest) -> list[str]:
    with pytest.raises(AppManifestError) as info:
        validate([manifest], logins={}, reserved=EMPTY)
    return [violation.rule for violation in info.value.violations]


# --- the manifest ------------------------------------------------------------


def test_a_confirm_entry_parses_with_its_route_and_digests() -> None:
    (entry,) = _manifest().tools.confirm  # type: ignore[union-attr]
    assert entry.tool == "propose_screen"
    assert (entry.route.method, entry.route.path) == ("POST", "/api/proposals")  # type: ignore[union-attr]
    assert entry.bind.input_digests[0].over == ["draft_id", "title"]


@pytest.mark.parametrize("key", ["state_path", "require", "display_lines_key"])
def test_a_confirm_entry_takes_no_key_of_a_write_tool(key: str) -> None:
    with pytest.raises(AppManifestError):
        _manifest(**{key: "/api/state"})


def test_a_confirm_entry_binds_no_state() -> None:
    with pytest.raises(AppManifestError):
        _manifest(bind={"state_fields": [{"field": "approved_x", "key": "x"}]})


def test_an_application_with_a_confirm_tool_passes_on_every_tier() -> None:
    logins = {
        "ops": _login("allowed"),
        "guest": _login("never"),
        "wall": _login("never", "shared"),
    }
    validate([_manifest()], logins=logins, reserved=EMPTY)


# --- the rules ---------------------------------------------------------------


def test_a_tool_is_in_one_list_only() -> None:
    raw = copy.deepcopy(SHARE)
    raw["tools"]["read"].append("propose_screen")
    assert "confirm_tool_once" in _rules(parse_manifest(raw, app="share"))


def test_a_tool_is_confirmed_once() -> None:
    raw = copy.deepcopy(SHARE)
    raw["tools"]["confirm"].append(copy.deepcopy(raw["tools"]["confirm"][0]))
    assert "confirm_tool_once" in _rules(parse_manifest(raw, app="share"))


def test_a_confirm_route_is_a_write_route() -> None:
    assert _rules(_manifest(route=["GET", "/api/proposals"])) == ["confirm_route_method"]


def test_a_confirm_route_is_not_also_an_agent_route() -> None:
    raw = copy.deepcopy(SHARE)
    raw["panel"]["agent_routes"].append(["POST", "/api/proposals"])
    assert "confirm_route_once" in _rules(parse_manifest(raw, app="share"))


def test_a_confirm_route_needs_a_panel() -> None:
    raw = copy.deepcopy(SHARE)
    del raw["panel"]
    assert "confirm_route_panel" in _rules(parse_manifest(raw, app="share"))


@pytest.mark.parametrize("field", ["request_digest", "approved_target"])
def test_a_bound_field_is_approved_and_never_the_target(field: str) -> None:
    bind = {"input_digests": [{"field": field, "over": ["draft_id"]}]}
    assert _rules(_manifest(bind=bind)) == ["bound_field_name"]


def test_a_field_is_bound_once() -> None:
    digest = {"field": "approved_request", "over": ["draft_id"]}
    assert _rules(_manifest(bind={"input_digests": [digest, digest]})) == ["bound_twice"]


def test_a_confirm_tool_may_take_a_framework_tool_name() -> None:
    validate([_manifest(tool="channel_write")], logins={}, reserved=EMPTY)


# --- the projection ----------------------------------------------------------


@pytest.mark.parametrize(
    ("tier", "audience"), [("allowed", "person"), ("never", "person"), ("never", "shared")]
)
def test_every_login_that_shows_the_application_carries_the_confirm_tool(
    tier: str, audience: str
) -> None:
    result = project_login([_manifest()], CONFIG, _login(tier, audience))

    block = result["web"]["panels"]["share"]
    assert block["confirm_routes"] == [ROUTE]
    assert ROUTE not in block["agent_routes"]
    assert "launch_token_env" not in block
    server = result["mcp_servers"]["share"]
    assert server["confirms"] == ["propose_screen"]
    assert server["writes"] == []
    assert server["permissions"] == {"allow": ["share_status"]}
    assert result["apps"]["share"]["confirm"] == {
        "propose_screen": {
            "prompt": "Propose {{ input.draft_id }}: {{ input.title }}",
            "bind": {
                "input_digests": [{"field": "approved_request", "over": ["draft_id", "title"]}]
            },
            "errors": {"unreachable": "Try again later.", "refused": "Ask again."},
        }
    }
    assert result["apps"]["share"]["approval"] == {}


def test_no_dispatch_job_runs_a_confirm_tool() -> None:
    result = project_login([_manifest()], CONFIG, _login("never"))
    assert result["dispatch"]["denied_app_tools"] == ["mcp__share__propose_screen"]


def test_an_application_without_confirm_tools_projects_none_of_the_keys() -> None:
    raw = copy.deepcopy(SHARE)
    del raw["tools"]["confirm"]
    result = project_login([parse_manifest(raw, app="share")], CONFIG, _login("never"))

    assert "confirm_routes" not in result["web"]["panels"]["share"]
    assert "confirms" not in result["mcp_servers"]["share"]
    assert "confirm" not in result["apps"]["share"]
    assert result["dispatch"]["denied_app_tools"] == []


def test_a_confirm_tool_without_a_route_opens_none() -> None:
    result = project_login([_manifest(route=None)], CONFIG, _login("never"))
    assert "confirm_routes" not in result["web"]["panels"]["share"]
    assert result["mcp_servers"]["share"]["confirms"] == ["propose_screen"]
