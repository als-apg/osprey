"""Who the admin-gated services admit, read back from real builds.

The optimizer sidecar, the live switches and the change proposals share one
check (:func:`osprey.interfaces.common_middleware.admin_owner`) and one list,
``OSPREY_SETTINGS_ADMINS`` in each service's rendered compose. Each case builds
a deployment and asks the check with the environment the build rendered.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml
from fastapi import Request
from starlette.exceptions import HTTPException

from osprey.interfaces.common_middleware import OWNER_STATE_KEY, admin_owner
from osprey.settings_changes.store import ADMINS_ENV
from tests._builds import run_build

pytestmark = pytest.mark.slow

SURFACES = ("optimizer_web", "live_switches", "change_proposals")
SINGLE_USER_SURFACES = ("optimizer_web", "change_proposals")
SERVICES = "change_proposals: {}\noptimizer: {}\noptimizer_web: {}\n"


def _write_roster(repo: Path, tiers: dict[str, str]) -> None:
    """A roster deployment: each login on its tier, the OPTIMIZER tab shown to all."""
    (repo / "tiers").mkdir(parents=True, exist_ok=True)
    for tier, admin in (("readonly", "false"), ("admin", "true")):
        (repo / "tiers" / f"{tier}.yml").write_text(
            f"name: {tier}\nweb_panels: [optimizer]\n"
            f"config:\n  web.config_panel.enabled: {admin}\n",
            encoding="utf-8",
        )
    users = "".join(
        f"    - {{name: {name}, index: {index}, tier: {tier}}}\n"
        for index, (name, tier) in enumerate(tiers.items())
    )
    (repo / "profile.yml").write_text(
        "extends: hello-world\nname: Roster\nproject_name: pl\nconfig:\n"
        "  modules.web_terminals.enabled: true\n"
        "  modules.web_terminals.image_source: local\n"
        "  modules.web_terminals.default_tier: readonly\n"
        f"  modules.web_terminals.users:\n{users}{SERVICES}",
        encoding="utf-8",
    )


def _write_single_user(repo: Path, addresses: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    lines = "".join(f'  {key}: "{value}"\n' for key, value in addresses.items())
    (repo / "profile.yml").write_text(
        "extends: hello-world\nname: Solo\nproject_name: pl\nconfig:\n"
        f"  deployment.host_identity: ops\n{lines}{SERVICES}",
        encoding="utf-8",
    )


def _build(repo: Path) -> None:
    result = run_build(repo)
    assert result.exit_code == 0, result.output


def _service(repo: Path, service: str) -> dict[str, Any]:
    path = repo / "build" / "services" / service / "docker-compose.yml"
    (block,) = yaml.safe_load(path.read_text(encoding="utf-8"))["services"].values()
    return dict(block)


def _env(repo: Path, service: str) -> dict[str, str]:
    return dict(_service(repo, service)["environment"])


def _admitted(env: dict[str, str], *logins: str) -> list[str]:
    """The ``logins`` the shared check admits on a service running with ``env``."""
    admitted = []
    for login in logins:
        state: Any = SimpleNamespace(**{OWNER_STATE_KEY: login})
        request = cast(Request, SimpleNamespace(state=state))
        try:
            admitted.append(admin_owner(request, env, untouched="read", refused="admins only"))
        except HTTPException as exc:
            assert exc.status_code == 403
    return admitted


def test_two_builds_in_a_row_each_carry_their_own_admins(tmp_path: Path) -> None:
    """A first build has its admin; a login demoted in the next has the right no more."""
    repo = tmp_path / "pl"
    _write_roster(repo, {"alice": "readonly", "bob": "readonly", "carol": "admin"})
    _build(repo)
    for service in SURFACES:
        env = _env(repo, service)
        assert env[ADMINS_ENV] == "carol", service
        assert _admitted(env, "alice", "bob", "carol") == ["carol"], service
    # Everyone shows the OPTIMIZER tab, so its grant names more than the admins.
    owners = _env(repo, "optimizer_web")["OSPREY_TERMINAL_ROSTER_OWNERS"]
    assert owners == "ALICE=alice,BOB=bob,CAROL=carol"

    _write_roster(repo, {"alice": "readonly", "bob": "admin", "carol": "readonly"})
    _build(repo)
    for service in SURFACES:
        env = _env(repo, service)
        assert env[ADMINS_ENV] == "bob", service
        assert _admitted(env, "alice", "bob", "carol") == ["bob"], service


def test_a_roster_with_no_admin_admits_nobody(tmp_path: Path) -> None:
    """An admin access level nobody is on: every service runs, each with a blank list."""
    repo = tmp_path / "pl"
    _write_roster(repo, {"alice": "readonly", "bob": "readonly"})
    _build(repo)
    for service in SURFACES:
        env = _env(repo, service)
        assert env[ADMINS_ENV] == "", service
        assert _admitted(env, "alice", "bob") == [], service


BIND = "deployment.bind_address"
TERMINAL = "web_terminal.host"


@pytest.mark.parametrize(
    ("addresses", "published", "admins"),
    [
        ({}, "127.0.0.1", ["ops"]),
        ({BIND: "127.0.0.1"}, "127.0.0.1", ["ops"]),
        # Blank is unset. Rendered as written, compose would publish on every interface.
        ({BIND: ""}, "127.0.0.1", ["ops"]),
        ({BIND: "  "}, "127.0.0.1", ["ops"]),
        ({BIND: "0.0.0.0"}, "0.0.0.0", []),
        ({BIND: "::"}, "::", []),
        ({BIND: "192.0.2.10"}, "192.0.2.10", []),
        ({TERMINAL: "127.0.0.1"}, "127.0.0.1", ["ops"]),
        # Blank is unset for `osprey web` too: it listens on loopback.
        ({TERMINAL: ""}, "127.0.0.1", ["ops"]),
        ({TERMINAL: "0.0.0.0"}, "127.0.0.1", []),
        ({TERMINAL: "192.0.2.10"}, "127.0.0.1", []),
    ],
)
def test_a_single_user_is_admin_only_while_reachable_from_this_machine_only(
    tmp_path: Path, addresses: dict[str, str], published: str, admins: list[str]
) -> None:
    repo = tmp_path / "pl"
    _write_single_user(repo, addresses)
    _build(repo)
    (port,) = _service(repo, "optimizer_web")["ports"]
    assert port.rsplit(":", 2)[0] == published
    for service in SINGLE_USER_SURFACES:
        env = _env(repo, service)
        assert env[ADMINS_ENV] == ",".join(admins), service
        assert _admitted(env, "ops") == admins, service
