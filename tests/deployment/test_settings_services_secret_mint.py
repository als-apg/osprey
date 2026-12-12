"""The settings services' operator secret in the token-mint map.

``live_switches`` and ``change_proposals`` are gated by WebAuthMiddleware and
their containers declare ``OSPREY_TERMINAL_BIND_HOST``, so web_auth refuses
startup on an empty ``OSPREY_TERMINAL_SECRET``. A roster deployment has no
single-user operator to supply it, so the start's mint is what lets either
container come up at all.
"""

from __future__ import annotations

import pytest

from osprey.deployment import container_lifecycle
from tests.deployment._dotenv import project_env

SETTINGS_SERVICES = ("live_switches", "change_proposals")


@pytest.fixture
def _clean_secret_env(monkeypatch):
    monkeypatch.delenv("OSPREY_TERMINAL_SECRET", raising=False)
    monkeypatch.delenv("ARIEL_DSN", raising=False)


@pytest.mark.parametrize("service", SETTINGS_SERVICES)
def test_service_token_vars_map_mints_the_operator_secret(service):
    assert container_lifecycle._SERVICE_TOKEN_VARS.get(service) == ("OSPREY_TERMINAL_SECRET",)


@pytest.mark.parametrize("service", SETTINGS_SERVICES)
@pytest.mark.usefixtures("_clean_secret_env")
def test_deploy_mints_the_operator_secret(service, stub_start_stack, stubbed_start, tmp_path):
    stub_start_stack({"deployed_services": [service]})

    stubbed_start.start(detached=True, dev_mode=False)

    secret = project_env(tmp_path).get("OSPREY_TERMINAL_SECRET")
    assert secret, f"the start did not mint OSPREY_TERMINAL_SECRET for a {service} deploy"
    assert len(secret) >= 32, f"minted secret is implausibly short: {len(secret)} chars"


@pytest.mark.parametrize("service", SETTINGS_SERVICES)
@pytest.mark.usefixtures("_clean_secret_env")
def test_existing_secret_is_preserved(service, stub_start_stack, stubbed_start, tmp_path):
    stub_start_stack({"deployed_services": [service]})
    (tmp_path / ".env").write_text("OSPREY_TERMINAL_SECRET=operator-chose-this\n", encoding="utf-8")

    stubbed_start.start(detached=True, dev_mode=False)

    assert project_env(tmp_path).get("OSPREY_TERMINAL_SECRET") == "operator-chose-this"
