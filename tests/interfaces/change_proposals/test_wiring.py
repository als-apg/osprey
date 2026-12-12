"""The change-proposals service's wiring into a deployment.

One real build of a three-person deployment (two people on a ``readonly``
access level, one on ``admin``) with the service switched on, read back:

- the service's container is rendered with the forge variables, its port on
  loopback and the request store bound read-only, and no other container
  (services or web terminals) is handed a ``CHANGE_PROPOSALS_*`` variable;
- the admin access level's render declares the door-only panel entry, on, and
  a regular access level's render declares none, so only the admin's card is
  granted a credential for the service;
- the admin terminal proxies the entry with the owner credential and lists it
  nowhere.

The rest pins the parts one at a time: the profile key, the injector's block,
the projection into attached renders, the panel selection, the first-screen
fact, and the agent child's environment. A deployment without the key renders
as before: that is the person-layer golden (``tests/cli/test_person_layer_baseline.py``).
"""

from __future__ import annotations

import copy
import importlib
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from osprey.cli.build_injectors import (
    CHANGE_PROPOSALS_PANEL_READ_TIMEOUT_S,
    _inject_change_proposals,
)
from osprey.cli.build_profile_emit import _COMMENTED_TEMPLATE_KEYS, _COMMENTED_TEMPLATES
from osprey.cli.build_profile_load import LOGIN_DEPLOYMENT_FACTS, load_profile
from osprey.cli.build_profile_panels import admin_render_panels, panel_selection_overrides
from osprey.cli.build_profile_schema import ChangeProposalsConfig
from osprey.deployment.host_ports import _SERVICE_LAYOUT_SLOTS, _SERVICE_REMEDY_KEYS
from osprey.deployment.reach import project_attached_overrides
from osprey.deployment.web_terminals.roster import (
    BUILTIN_PANEL_ROSTER_GRANTS,
    CHANGE_PROPOSALS_PANEL_ID,
    LIVE_SWITCHES_PANEL_ID,
    config_declares_panel,
    service_panel_grant,
)
from osprey.interfaces.change_proposals import PREPARE_BUDGET_S
from osprey.port_layout import SLOTS_BY_NAME, default_port
from osprey_connectors.errors import BuildProfileError
from tests._builds import run_build

pytestmark = pytest.mark.slow

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: The two-person deployment the person-layer golden builds; copied and given an
#: admin login here.
FIXTURE_DIR = _REPO_ROOT / "tests" / "cli" / "fixtures" / "person_layer"

#: The forge variables the service reads, and its own URL override.
FORGE_VARS = (
    "CHANGE_PROPOSALS_FORGE",
    "CHANGE_PROPOSALS_FORGE_URL",
    "CHANGE_PROPOSALS_PROJECT",
    "CHANGE_PROPOSALS_TOKEN",
    "CHANGE_PROPOSALS_BASE_BRANCH",
    "CHANGE_PROPOSALS_PROFILE_DIR",
)

#: The service's compose name, its config key and its app factory.
COMPOSE_NAME = "change-proposals"
SERVICE_KEY = "change_proposals"
FACTORY = "osprey.interfaces.change_proposals.app:create_app"


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _panels(config: dict[str, Any]) -> dict[str, Any]:
    return (config.get("web") or {}).get("panels") or {}


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The fixture deployment, with an admin login and the service on, built."""
    repo = tmp_path_factory.mktemp("change-proposals") / "pl"
    shutil.copytree(FIXTURE_DIR, repo)
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    bob = "    - {name: bob, index: 1, tier: readonly}\n"
    assert bob in text
    text = text.replace(bob, bob + "    - {name: carol, index: 2, tier: admin}\n")
    profile.write_text(text + "change_proposals: {}\n", encoding="utf-8")
    # The preset this fixture extends turns its single operator's admin switch
    # on; a regular access level turns it off, as a deployment's own profile does.
    (repo / "tiers" / "readonly.yml").write_text(
        "name: Read only\nconfig:\n  web.config_panel.enabled: false\n", encoding="utf-8"
    )
    (repo / "tiers" / "admin.yml").write_text(
        "name: Admin\nconfig:\n  web.config_panel.enabled: true\n", encoding="utf-8"
    )
    result = run_build(repo)
    assert result.exit_code == 0, result.output
    return repo


@pytest.fixture(scope="module")
def host(repo: Path) -> dict[str, Any]:
    return _yaml(repo / "build" / "config.yml")


@pytest.fixture(scope="module")
def admin_render(repo: Path) -> Path:
    return repo / "build" / "pl-admin" / "config.yml"


@pytest.fixture(scope="module")
def compose(repo: Path) -> dict[str, Any]:
    return _yaml(repo / "build" / "services" / SERVICE_KEY / "docker-compose.yml")


def _service(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"][COMPOSE_NAME]


def _env(service: dict[str, Any]) -> dict[str, Any]:
    environment = service.get("environment") or {}
    if isinstance(environment, list):
        return dict(item.split("=", 1) for item in environment)
    return dict(environment)


# ---------------------------------------------------------------------------
# The service's container
# ---------------------------------------------------------------------------


def test_the_entry_builds_the_service_from_its_factory(compose: dict[str, Any]) -> None:
    command = _service(compose)["command"]
    assert "--factory" in command
    assert FACTORY in command
    module, _, name = FACTORY.partition(":")
    assert callable(getattr(importlib.import_module(module), name))


def test_the_container_holds_the_forge_and_publishes_on_loopback_only(
    compose: dict[str, Any],
) -> None:
    service = _service(compose)
    env = _env(service)
    for var in FORGE_VARS:
        assert var in env, var
    port = default_port(SERVICE_KEY)
    assert service["ports"] == [f"127.0.0.1:{port}:{port}"]
    assert env["OSPREY_SETTINGS_CHANGES_DIR"] == "/opt/osprey/settings_changes"
    assert "./var/settings_changes:/opt/osprey/settings_changes:ro" in service["volumes"]


def test_the_grant_and_the_admin_list_name_the_admin_card_only(
    compose: dict[str, Any], host: dict[str, Any], repo: Path
) -> None:
    env = _env(_service(compose))
    assert "OSPREY_TERMINAL_SECRET_CAROL" in env
    assert not {"OSPREY_TERMINAL_SECRET_ALICE", "OSPREY_TERMINAL_SECRET_BOB"} & set(env)
    assert env["OSPREY_SETTINGS_ADMINS"] == "carol"
    grant = service_panel_grant(host, repo, SERVICE_KEY)
    assert [credential["owner"] for credential in grant["credentials"]] == ["carol"]


def test_no_other_container_is_handed_a_forge_variable(repo: Path, host: dict[str, Any]) -> None:
    from osprey.deployment.web_terminals.artifacts import resolve_render_inputs
    from osprey.deployment.web_terminals.render import render_web_terminals

    holders: set[str] = set()
    for path in sorted((repo / "build" / "services").glob("*/docker-compose.yml")):
        for name, service in (_yaml(path).get("services") or {}).items():
            if any(var.startswith("CHANGE_PROPOSALS_") for var in _env(service)):
                holders.add(name)
    assert holders == {COMPOSE_NAME}

    # The address browsers reach, which a deployment names at deploy time.
    deployed = copy.deepcopy(host)
    deployed["modules"]["web_terminals"]["external_origin"] = "https://terminals.invalid"
    artifacts = render_web_terminals(deployed, **resolve_render_inputs(deployed, repo))
    assert artifacts
    for relative_path, content in artifacts.items():
        assert "CHANGE_PROPOSALS" not in str(content), relative_path


# ---------------------------------------------------------------------------
# The panel entry, per render
# ---------------------------------------------------------------------------


def test_the_admin_render_declares_the_door_only_entry(admin_render: Path) -> None:
    config = _yaml(admin_render)
    port = default_port(SERVICE_KEY)
    assert _panels(config)[CHANGE_PROPOSALS_PANEL_ID] == {
        "url": f"${{CHANGE_PROPOSALS_URL:-http://localhost:{port}}}",
        "door_only": True,
        "read_timeout_s": CHANGE_PROPOSALS_PANEL_READ_TIMEOUT_S,
        "enabled": True,
    }
    assert config_declares_panel(config, CHANGE_PROPOSALS_PANEL_ID)


def test_a_regular_render_declares_no_entry_and_is_granted_nothing(
    repo: Path, host: dict[str, Any]
) -> None:
    from osprey.deployment.web_terminals.roster import renders_declaring_panel

    regular = _yaml(repo / "build" / "pl-readonly" / "config.yml")
    assert CHANGE_PROPOSALS_PANEL_ID not in _panels(regular)
    declaring = renders_declaring_panel(host, repo, CHANGE_PROPOSALS_PANEL_ID)
    assert declaring
    assert all("readonly" not in name for name in declaring)


def test_the_admin_terminal_proxies_the_entry_with_credentials_and_lists_it_nowhere(
    admin_render: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.interfaces.web_terminal import app as terminal_app
    from osprey.interfaces.web_terminal.routes.proxy import (
        _backend_earns_credentials,
        panel_offered,
    )

    monkeypatch.delenv("CHANGE_PROPOSALS_URL", raising=False)
    monkeypatch.setenv("CONFIG_FILE", str(admin_render))
    monkeypatch.chdir(admin_render.parent)
    _builtin, custom, _default = terminal_app._load_panel_config()
    (panel,) = [cp for cp in custom if cp["id"] == CHANGE_PROPOSALS_PANEL_ID]
    assert panel["configDefined"] is True
    assert panel["doorOnly"] is True
    assert not panel_offered(panel)

    state = SimpleNamespace(custom_panels=custom, panels_config=_panels(_yaml(admin_render)))
    scope = SimpleNamespace(app=SimpleNamespace(state=state), headers={}, state=SimpleNamespace())
    assert _backend_earns_credentials(scope, CHANGE_PROPOSALS_PANEL_ID, panel["url"])
    assert CHANGE_PROPOSALS_PANEL_ID not in terminal_app._listed_panel_blocks(scope)


# ---------------------------------------------------------------------------
# The parts, one at a time
# ---------------------------------------------------------------------------


def _profile(tmp_path: Path, block: str) -> Path:
    path = tmp_path / "profile.yml"
    path.write_text(f"name: Probe\nextends: hello-world\n{block}", encoding="utf-8")
    return path


def test_the_profile_key_switches_the_service_on_at_its_layout_slot(tmp_path: Path) -> None:
    assert load_profile(_profile(tmp_path, "")).change_proposals is None
    on = load_profile(_profile(tmp_path, "change_proposals: {}\n")).change_proposals
    assert on == ChangeProposalsConfig(port=default_port(SERVICE_KEY))
    assert SLOTS_BY_NAME[SERVICE_KEY].config_key == "services.change_proposals.port"
    assert _SERVICE_REMEDY_KEYS[COMPOSE_NAME] == "services.change_proposals.port"
    assert _SERVICE_LAYOUT_SLOTS[COMPOSE_NAME] == (SERVICE_KEY,)


def test_the_profile_key_refuses_an_unknown_field(tmp_path: Path) -> None:
    with pytest.raises(BuildProfileError, match="change_proposals"):
        load_profile(_profile(tmp_path, "change_proposals: {token: x}\n"))


def test_the_key_is_a_deployment_fact_with_a_commented_template() -> None:
    assert SERVICE_KEY in LOGIN_DEPLOYMENT_FACTS
    assert SERVICE_KEY in _COMMENTED_TEMPLATE_KEYS
    assert SERVICE_KEY in _COMMENTED_TEMPLATES


def test_the_injector_writes_the_service_and_its_entry(tmp_path: Path) -> None:
    (tmp_path / "config.yml").write_text("project_name: probe\n", encoding="utf-8")
    _inject_change_proposals(ChangeProposalsConfig(port=18686), tmp_path)
    _inject_change_proposals(ChangeProposalsConfig(port=18686), tmp_path)

    config = _yaml(tmp_path / "config.yml")
    assert config["services"][SERVICE_KEY] == {
        "path": "./services/change_proposals",
        "port": 18686,
    }
    assert config["deployed_services"] == [SERVICE_KEY]
    assert _panels(config) == {
        CHANGE_PROPOSALS_PANEL_ID: {
            "url": "${CHANGE_PROPOSALS_URL:-http://localhost:18686}",
            "door_only": True,
            "read_timeout_s": CHANGE_PROPOSALS_PANEL_READ_TIMEOUT_S,
        }
    }
    assert (tmp_path / "services" / SERVICE_KEY / "docker-compose.yml.j2").is_file()
    assert (tmp_path / "services" / SERVICE_KEY / "Dockerfile").is_file()


def test_the_read_timeout_outlasts_one_preparation() -> None:
    assert CHANGE_PROPOSALS_PANEL_READ_TIMEOUT_S > PREPARE_BUDGET_S


def test_the_grant_row_is_loopback_only() -> None:
    row = BUILTIN_PANEL_ROSTER_GRANTS[CHANGE_PROPOSALS_PANEL_ID]
    assert row.service == SERVICE_KEY
    assert row.loopback_only is True


_ENTRY = {
    "url": "${CHANGE_PROPOSALS_URL:-http://localhost:18686}",
    "door_only": True,
    "read_timeout_s": CHANGE_PROPOSALS_PANEL_READ_TIMEOUT_S,
    "enabled": False,
}
_ADMIN = {"web": {"config_panel": {"enabled": True}}}
_REGULAR = {"web": {"config_panel": {"enabled": False}}}


def test_an_attached_render_is_told_the_entry_only_when_it_is_an_admins() -> None:
    host = {"web": {"panels": {CHANGE_PROPOSALS_PANEL_ID: dict(_ENTRY)}}}
    told = project_attached_overrides(host, _ADMIN)
    assert {key: value for key, value in told.items() if CHANGE_PROPOSALS_PANEL_ID in key} == {
        f"web.panels.{CHANGE_PROPOSALS_PANEL_ID}.url": _ENTRY["url"],
        f"web.panels.{CHANGE_PROPOSALS_PANEL_ID}.door_only": True,
        f"web.panels.{CHANGE_PROPOSALS_PANEL_ID}.read_timeout_s": _ENTRY["read_timeout_s"],
    }
    assert not [
        key
        for key in project_attached_overrides(host, _REGULAR)
        if CHANGE_PROPOSALS_PANEL_ID in key
    ]


def test_the_build_selects_the_entry_in_an_admin_render_only() -> None:
    admin = {**_ADMIN, "web": {**_ADMIN["web"], "panels": {CHANGE_PROPOSALS_PANEL_ID: _ENTRY}}}
    regular = {
        **_REGULAR,
        "web": {**_REGULAR["web"], "panels": {CHANGE_PROPOSALS_PANEL_ID: _ENTRY}},
    }
    assert admin_render_panels(admin) == (CHANGE_PROPOSALS_PANEL_ID, LIVE_SWITCHES_PANEL_ID)
    assert admin_render_panels(regular) == ()
    assert panel_selection_overrides(admin_render_panels(admin), admin) == {
        CHANGE_PROPOSALS_PANEL_ID: True
    }
    assert panel_selection_overrides(admin_render_panels(regular), regular) == {
        CHANGE_PROPOSALS_PANEL_ID: False
    }


def test_the_first_screen_says_whether_pull_requests_are_set_up() -> None:
    from osprey.interfaces.web_terminal.settings_page.payload import change_words, changes

    no_forge = change_words()["no_forge"]
    on = changes(admin=True, panels=[CHANGE_PROPOSALS_PANEL_ID])
    assert on["forge_configured"] is True
    assert on["no_forge"] is None
    off = changes(admin=True, panels=())
    assert off["forge_configured"] is False
    assert off["no_forge"] == no_forge
    regular = changes(admin=False, panels=[CHANGE_PROPOSALS_PANEL_ID])
    assert regular["forge_configured"] is False
    assert regular["no_forge"] is None


def test_an_agent_child_never_inherits_a_forge_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    from osprey.agent_runner.clean_env import build_base_child_env

    for var in FORGE_VARS:
        monkeypatch.setenv(var, "set")
    env = build_base_child_env()
    assert not [var for var in env if var.startswith("CHANGE_PROPOSALS_")]
