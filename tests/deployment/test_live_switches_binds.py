"""The live-switch store is out of every terminal's reach by mount.

Only the ``live-switches`` service binds the store read-write. Each admin
terminal binds exactly its own login directory, read-only, at the store's
container path and is told it through ``OSPREY_LIVE_SWITCHES_DIR``; no other
terminal and no other service binds any path under the store. A single-user
deployment runs no service and binds no store. The deploy provisions every
directory a bind names before compose runs.
"""

from __future__ import annotations

import copy
import stat
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile_panels import admin_render_panels, deploys_live_switches
from osprey.deployment.compose_generator import (
    LIVE_SWITCHES_CONTAINER_DIR,
    ensure_live_switches_dirs,
    live_switches_relpath,
    provision_live_switches,
    repo_relative_mount_source,
)
from osprey.deployment.web_terminals import artifacts
from osprey.deployment.web_terminals.render import render_web_terminals
from osprey.deployment.web_terminals.roster import (
    CHANGE_PROPOSALS_PANEL_ID,
    LIVE_SWITCHES_PANEL_ID,
)
from osprey.interfaces.live_switches import SERVICE_NAME, STORE_ROOT_ENV
from osprey.interfaces.live_switches.store import LOCK_NAME
from tests.templates.test_render_defaults_golden import (
    TEMPLATES,
    _default_context,
    _probe_repo,
    _render_templates,
)

from .web_terminals.test_golden_render import EXAMPLE_CONFIG

SOURCE = repo_relative_mount_source(live_switches_relpath())
ENTRYPOINT = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "osprey"
    / "templates"
    / "project"
    / "entrypoint.sh"
)

#: A multi-user deployment with one regular login and one admin.
USERS = ["alice", {"name": "carol", "index": 1, "tier": "admin"}]
ADMIN_RENDERS = {"admin"}


def _config(users=USERS) -> dict[str, Any]:
    config = copy.deepcopy(EXAMPLE_CONFIG)
    terminals = config["modules"]["web_terminals"]
    terminals["renders"]["admin"] = {"kind": "tier", "project": "dls_controls-admin"}
    terminals["users"] = users
    return config


def _terminals(admin_renders=ADMIN_RENDERS) -> dict[str, dict[str, Any]]:
    document = yaml.safe_load(
        render_web_terminals(_config(), settings_admin_renders=admin_renders)[
            "docker-compose.web.yml"
        ]
    )
    return {
        name.removeprefix("web-"): service
        for name, service in document["services"].items()
        if name.startswith("web-") and name != "web-nginx"
    }


def _rendered_services() -> dict[str, dict[str, Any]]:
    """Every bundled service template at its defaults plus the web overlay."""
    with _probe_repo() as repo_root:
        renders = _render_templates(_default_context(repo_root), TEMPLATES)
    renders["docker-compose.web.yml"] = render_web_terminals(
        _config(), settings_admin_renders=ADMIN_RENDERS
    )["docker-compose.web.yml"]
    services: dict[str, dict[str, Any]] = {}
    for file_name, text in sorted(renders.items()):
        document = yaml.safe_load(text) or {}
        for name, service in sorted((document.get("services") or {}).items()):
            services[f"{file_name}:{name}"] = service
    return services


def _env(service: dict[str, Any]) -> dict[str, str]:
    environment = service.get("environment") or {}
    if isinstance(environment, dict):
        return {str(key): str(value) for key, value in environment.items()}
    return dict(str(entry).split("=", 1) for entry in environment)


def _store_binds(service: dict[str, Any]) -> list[str]:
    """Every bind of *service* whose source or target lies in the store."""
    binds = []
    for volume in service.get("volumes") or []:
        text = volume if isinstance(volume, str) else str(volume.get("source", ""))
        parts = text.split(":")
        source = parts[0]
        target = parts[1] if len(parts) > 1 else ""
        in_store = source == SOURCE or source.startswith(f"{SOURCE}/")
        at_store = target == LIVE_SWITCHES_CONTAINER_DIR or target.startswith(
            f"{LIVE_SWITCHES_CONTAINER_DIR}/"
        )
        if in_store or at_store:
            binds.append(text)
    return binds


# ---------------------------------------------------------------------------
# Render invariants


class TestBinds:
    def test_only_the_service_binds_the_store_read_write(self):
        binders = {
            key: binds
            for key, service in _rendered_services().items()
            if (binds := _store_binds(service))
        }
        service_key = f"live_switches.yml:{SERVICE_NAME}"
        assert binders.pop(service_key) == [f"{SOURCE}:{LIVE_SWITCHES_CONTAINER_DIR}"]
        # What is left is the admin terminal, and only read-only.
        assert binders == {
            "docker-compose.web.yml:web-carol": [f"{SOURCE}/carol:{LIVE_SWITCHES_CONTAINER_DIR}:ro"]
        }

    def test_each_admin_binds_exactly_its_own_login_dir_read_only(self):
        services = _terminals()
        assert _store_binds(services["carol"]) == [
            f"{SOURCE}/carol:{LIVE_SWITCHES_CONTAINER_DIR}:ro"
        ]
        assert _env(services["carol"])[STORE_ROOT_ENV] == LIVE_SWITCHES_CONTAINER_DIR

    def test_two_admins_each_bind_only_their_own(self):
        config = _config(
            [
                "alice",
                {"name": "carol", "index": 1, "tier": "admin"},
                {"name": "dave", "index": 2, "tier": "admin"},
            ]
        )
        document = yaml.safe_load(
            render_web_terminals(config, settings_admin_renders=ADMIN_RENDERS)[
                "docker-compose.web.yml"
            ]
        )
        for login in ("carol", "dave"):
            assert _store_binds(document["services"][f"web-{login}"]) == [
                f"{SOURCE}/{login}:{LIVE_SWITCHES_CONTAINER_DIR}:ro"
            ]

    def test_a_regular_login_gets_neither_bind_nor_variable(self):
        services = _terminals()
        assert _store_binds(services["alice"]) == []
        assert STORE_ROOT_ENV not in _env(services["alice"])

    def test_no_admin_renders_binds_no_terminal(self):
        for service in _terminals(admin_renders=None).values():
            assert _store_binds(service) == []
            assert STORE_ROOT_ENV not in _env(service)

    def test_the_service_holds_no_forge_variable_and_no_env_chain(self):
        service = _rendered_services()[f"live_switches.yml:{SERVICE_NAME}"]
        environment = _env(service)
        assert not [
            name for name in environment if name.startswith(("CHANGE_PROPOSALS_", "PANEL_BUILDER_"))
        ]
        assert "env_file" not in service
        assert environment[STORE_ROOT_ENV] == LIVE_SWITCHES_CONTAINER_DIR
        assert environment["OSPREY_AUDIT_IDENTITY"] == SERVICE_NAME
        # Loopback only, whatever the bind address.
        assert all(str(port).startswith("127.0.0.1:") for port in service["ports"])
        assert "osprey.interfaces.live_switches.app:create_app" in service["command"]

    def test_the_entrypoint_joins_and_probes_the_store_read_only(self):
        text = ENTRYPOINT.read_text(encoding="utf-8")
        assert 'join_mounted_group OSPREY_LIVE_SWITCHES_DIR "${OSPREY_LIVE_SWITCHES_DIR:-}"' in text
        assert (
            'probe_mounted_dir OSPREY_LIVE_SWITCHES_DIR "${OSPREY_LIVE_SWITCHES_DIR:-}" read'
            in text
        )
        assert STORE_ROOT_ENV == "OSPREY_LIVE_SWITCHES_DIR"


# ---------------------------------------------------------------------------
# Which deployments run the service


class TestWhoGetsIt:
    ROSTER = {"modules.web_terminals": {"enabled": True, "users": ["alice", "carol"]}}
    ADMIN = {"web.config_panel.enabled": True}
    REGULAR = {"web.config_panel.enabled": False}

    def test_a_roster_with_an_admin_level_runs_it(self):
        assert deploys_live_switches(self.ROSTER, [self.REGULAR, self.ADMIN])
        assert deploys_live_switches(self.ROSTER, [{"web": {"config_panel": {"enabled": True}}}])

    def test_a_roster_without_an_admin_level_does_not(self):
        assert not deploys_live_switches(self.ROSTER, [self.REGULAR, {}])

    def test_a_single_user_deployment_never_does(self):
        assert not deploys_live_switches({**self.ADMIN}, [self.ADMIN])
        off = {"modules.web_terminals": {"enabled": False, "users": ["alice"]}}
        assert not deploys_live_switches(off, [self.ADMIN])

    def test_the_admin_render_declares_both_door_only_entries(self):
        admin = {"web": {"config_panel": {"enabled": True}}}
        assert admin_render_panels(admin) == (CHANGE_PROPOSALS_PANEL_ID, LIVE_SWITCHES_PANEL_ID)
        assert admin_render_panels({"web": {}}) == ()

    def test_the_panel_id_is_the_service_name(self):
        assert LIVE_SWITCHES_PANEL_ID == SERVICE_NAME

    def test_a_single_user_deployment_renders_no_service_and_no_bind(self, tmp_path):
        from osprey.cli.build_injectors import _inject_live_switches

        # The build injects nothing for it, so no `services/live_switches`
        # compose is rendered and no terminal is rendered at all.
        assert not deploys_live_switches({"web.config_panel.enabled": True}, [self.ADMIN])
        assert provision_live_switches({"project_root": str(tmp_path)}, tmp_path) == []
        assert not (tmp_path / live_switches_relpath()).exists()
        assert callable(_inject_live_switches)

    def test_the_injector_writes_the_service_and_its_door_only_entry(self, tmp_path):
        from osprey.cli.build_injectors import _inject_live_switches

        (tmp_path / "config.yml").write_text("deployed_services: []\n", encoding="utf-8")
        _inject_live_switches(tmp_path, port=10087)
        config = yaml.safe_load((tmp_path / "config.yml").read_text(encoding="utf-8"))
        assert config["services"]["live_switches"] == {
            "path": "./services/live_switches",
            "port": 10087,
        }
        assert "live_switches" in config["deployed_services"]
        assert config["web"]["panels"][LIVE_SWITCHES_PANEL_ID] == {
            "url": "${LIVE_SWITCHES_URL:-http://localhost:10087}",
            "door_only": True,
        }
        assert (tmp_path / "services" / "live_switches" / "docker-compose.yml.j2").is_file()


# ---------------------------------------------------------------------------
# Provisioning


class TestProvisioning:
    def test_the_root_and_each_admin_dir_are_provisioned_with_locks(self, tmp_path):
        assert live_switches_relpath() == "var/live_switches"
        gid = ensure_live_switches_dirs(tmp_path, ["carol", "../evil", "dave"])
        root = tmp_path / "var" / "live_switches"
        assert gid == root.stat().st_gid
        for login in ("carol", "dave"):
            directory = root / login
            mode = directory.stat().st_mode
            assert mode & stat.S_ISGID and mode & stat.S_IWGRP
            assert (directory / LOCK_NAME).is_file()
        assert sorted(p.name for p in root.iterdir()) == ["carol", "dave"]

    def test_the_build_path_provisions_the_root_of_a_deployed_service(self, tmp_path):
        from osprey.deployment.compose_generator import _ensure_agent_data_structure

        _ensure_agent_data_structure(
            {"project_root": str(tmp_path), "deployed_services": ["live_switches"]}
        )
        assert (tmp_path / "var" / "live_switches").is_dir()

    def test_a_deployment_without_the_service_gets_no_store(self, tmp_path):
        from osprey.deployment.compose_generator import _ensure_agent_data_structure

        _ensure_agent_data_structure({"project_root": str(tmp_path)})
        assert not (tmp_path / "var" / "live_switches").exists()

    def test_up_provisions_the_store_on_its_common_start_path(self):
        import inspect

        from osprey.deployment import container_lifecycle

        source = inspect.getsource(container_lifecycle._start_stack)
        assert "provision_live_switches(config, repo_root)" in source

    def test_a_roster_verb_adding_an_admin_provisions_its_dir(self, monkeypatch, tmp_path):
        # Every roster verb that re-renders the terminals (and `up`'s web
        # path) writes the overlay through write_web_terminal_artifacts.
        import osprey.agent_record.credentials as credentials

        monkeypatch.setattr(
            artifacts,
            "rendered_configs",
            lambda config, root: {
                "admin": {"web": {"config_panel": {"enabled": True}}},
                "assistant": {"web": {"config_panel": {"enabled": False}}},
            },
        )
        monkeypatch.setattr(artifacts, "resolve_render_inputs", lambda config, root: {})
        monkeypatch.setattr(artifacts, "render_web_terminals", lambda config, **inputs: {})
        monkeypatch.setattr(credentials, "ensure_agent_record_credentials", lambda *a, **k: None)
        config = _config()
        config["deployed_services"] = ["live_switches"]
        root = tmp_path / "var" / "live_switches"

        artifacts.write_web_terminal_artifacts(config, tmp_path)
        assert sorted(p.name for p in root.iterdir()) == ["carol"]

        config["modules"]["web_terminals"]["users"].append(
            {"name": "dave", "index": 2, "tier": "admin"}
        )
        artifacts.write_web_terminal_artifacts(config, tmp_path)
        assert sorted(p.name for p in root.iterdir()) == ["carol", "dave"]
        assert (root / "dave" / LOCK_NAME).is_file()

    @pytest.mark.parametrize("login", ["alice"])
    def test_a_regular_login_gets_no_dir(self, monkeypatch, tmp_path, login):
        monkeypatch.setattr(
            artifacts,
            "rendered_configs",
            lambda config, root: {"admin": {"web": {"config_panel": {"enabled": True}}}},
        )
        provision_live_switches(_config(), tmp_path)
        assert not (tmp_path / "var" / "live_switches" / login).exists()
