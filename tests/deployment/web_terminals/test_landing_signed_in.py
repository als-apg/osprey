"""``landing.visibility: signed_in`` moves the landing page behind the sidecar.

The build keeps rendering the static page, and under ``signed_in`` also writes
the context it was rendered from for the sidecar, binds that file into the
sidecar's container and points nginx's ``/`` at the sidecar. A config that
leaves the key out, or sets ``public``, renders exactly as before. The lint
refuses the value under a method that runs no sidecar, and refuses any value
other than ``public`` or ``signed_in``.
"""

from __future__ import annotations

import copy
import json

import pytest

from osprey.deployment.web_terminals.lint import lint_web_terminals
from osprey.deployment.web_terminals.render import (
    LANDING_CONTEXT_CONTAINER_PATH,
    render_web_terminals,
)

from .test_landing_groups import APPS, PEOPLE
from .test_landing_groups import _config as _apps_config
from .test_landing_names import _walled
from .test_lint import _auth_config, _coded, _oidc

_CONTEXT = "auth/landing-context.json"
_LINKS = {"type": "links", "label": "Facility", "links": [{"label": "Elog", "url": "/elog/"}]}


def _with_visibility(config: dict, value: object) -> dict:
    config = copy.deepcopy(config)
    config["modules"]["web_terminals"].setdefault("landing", {})["visibility"] = value
    return config


def _signed_in_config() -> dict:
    config = _walled(_apps_config([{"type": "users"}, {"type": "shared"}, _LINKS]))
    return _with_visibility(config, "signed_in")


def test_signed_in_writes_the_landing_context_with_every_card_named() -> None:
    artifacts = render_web_terminals(_signed_in_config())

    context = json.loads(artifacts[_CONTEXT])
    cards = [item.get("card") for group in context["groups"] for item in group["items"]]
    assert set(PEOPLE) | set(APPS) <= set(cards)
    links = [
        item for group in context["groups"] for item in group["items"] if item["url"] == "/elog/"
    ]
    assert links == [{"label": "Elog", "url": "/elog/"}]
    assert {"facility_name", "theme_blocks", "notices", "footer", "favicon"} <= set(context)


def test_signed_in_points_nginx_and_the_sidecar_at_each_other() -> None:
    artifacts = render_web_terminals(_signed_in_config())

    nginx = artifacts["nginx/nginx.conf"]
    compose = artifacts["docker-compose.web.yml"]
    assert "/auth/home;" in nginx
    assert "try_files /landing.html" not in nginx
    assert "return 302 /auth/enter?next=$osprey_auth_next;" in nginx
    assert "/auth/login?user=" not in nginx
    assert f"OSPREY_AUTH_LANDING_CONTEXT={LANDING_CONTEXT_CONTAINER_PATH}" in compose
    assert f"./build/auth/landing-context.json:{LANDING_CONTEXT_CONTAINER_PATH}:ro" in compose


@pytest.mark.parametrize("visibility", [None, "public"], ids=["absent", "public"])
def test_a_public_page_renders_as_it_always_did(visibility: str | None) -> None:
    base = _walled(_apps_config([{"type": "users"}, {"type": "shared"}]))
    config = base if visibility is None else _with_visibility(base, visibility)

    artifacts = render_web_terminals(config)

    assert artifacts == render_web_terminals(base)
    assert _CONTEXT not in artifacts
    assert "try_files /landing.html" in artifacts["nginx/nginx.conf"]
    assert "OSPREY_AUTH_LANDING_CONTEXT" not in artifacts["docker-compose.web.yml"]


def test_without_a_sidecar_the_render_keeps_the_page_public() -> None:
    """The lint refuses this; a render that skipped it still names no missing sidecar."""
    config = _with_visibility(_apps_config([{"type": "users"}]), "signed_in")
    config["modules"]["web_terminals"]["auth"] = {"method": "token"}

    artifacts = render_web_terminals(config)

    assert _CONTEXT not in artifacts
    assert "/auth/home" not in artifacts["nginx/nginx.conf"]


@pytest.mark.parametrize("method", ["token", "none"])
def test_lint_refuses_signed_in_without_a_sign_in(method: str) -> None:
    config = _with_visibility(_auth_config({"method": method}), "signed_in")

    findings = _coded(lint_web_terminals(config), "landing_signed_in_without_sign_in")

    assert len(findings) == 1
    assert findings[0].severity == "error"
    assert f"auth.method: {method}" in findings[0].message


@pytest.mark.parametrize("auth", [{"method": "password"}, _oidc()], ids=["password", "oidc"])
def test_lint_accepts_signed_in_behind_a_login_wall(auth: dict) -> None:
    config = _with_visibility(_auth_config(auth), "signed_in")

    findings = lint_web_terminals(config)

    assert _coded(findings, "landing_signed_in_without_sign_in") == []
    assert _coded(findings, "invalid_landing_visibility") == []


@pytest.mark.parametrize("value", ["Signed_in", "private", True, None])
def test_lint_refuses_an_unknown_visibility(value: object) -> None:
    config = _with_visibility(_auth_config({"method": "password"}), value)

    findings = _coded(lint_web_terminals(config), "invalid_landing_visibility")

    assert len(findings) == 1
    assert findings[0].severity == "error"
