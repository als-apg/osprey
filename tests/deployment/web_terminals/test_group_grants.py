"""Grants, images and reports follow render groups.

A person named on an app line runs a derived render group (a ``kind: group``
entry of ``modules.web_terminals.renders`` whose ``cards`` lists them). Every
per-render grant (a panel's roster secret, an application launch token, a
lane token) is keyed by render, so it reaches the group's cards and not their
tier-mates. A group is built from its tier's file, and only when a served card
runs it. The host render and an untiered dispatch worker follow the host rule;
a tiered worker runs its tier's base group. The roster report reads the tier
off each card and admits the person a bare card-name member names.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.apps.loader import ROOT_LOGIN, check_deployment
from osprey.bluesky_bridge_connection import LANE_ONE
from osprey.deployment.compose_generator import _inject_project_metadata
from osprey.deployment.web_terminals import render_images
from osprey.deployment.web_terminals.artifacts import application_rows
from osprey.deployment.web_terminals.render import _launch_token_env_vars
from osprey.deployment.web_terminals.render_images import (
    _referenced_renders,
    dispatch_worker_tier_image,
    resolve_dispatch_tier,
    verify_renders,
)
from osprey.deployment.web_terminals.render_naming import RENDER_KIND_GROUP
from osprey.deployment.web_terminals.roster import (
    _panel_roster_grants,
    access_wire_value,
    expand_tier_principals,
    resolve_access_principals,
    resolve_cards,
)
from osprey.deployment.web_terminals.roster_report import build_roster_report
from tests._renders import tier_render
from tests.apps._contract import with_contract

PROJECT = "facility"
TIERS = ("readonly", "admin")
GROUP = "readonly-x"
PANEL = "x"
TOKEN_ENV = "X_LAUNCH_TOKEN"


def _write_yaml(path: Path, body: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


def _group(tier: str, name: str, cards: list[str]) -> dict[str, Any]:
    return {
        "kind": RENDER_KIND_GROUP,
        "tier": tier,
        "cards": cards,
        "project": f"{PROJECT}-{name}",
        "project_path": f"build/{PROJECT}-{name}",
        "build_profile": f"tiers/{tier}.yml",
    }


def _people() -> list[dict[str, Any]]:
    return [
        {"name": "alice", "index": 0, "tier": "readonly"},
        {"name": "bob", "index": 1, "tier": "readonly"},
        {"name": "carol", "index": 2, "tier": "admin"},
    ]


def _config(
    *,
    renders: dict[str, Any] | None = None,
    users: list[dict[str, Any]] | None = None,
    dispatch_tier: str | None = None,
    auth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A rendered config: tiers ``readonly`` and ``admin``, alice on ``readonly-x``."""
    if renders is None:
        renders = {
            tier: tier_render(tier, f"{PROJECT}-{tier}", project_path=f"build/{PROJECT}-{tier}")
            for tier in TIERS
        }
        renders[GROUP] = _group("readonly", GROUP, ["alice"])
    web_terminals: dict[str, Any] = {
        "enabled": True,
        "default_tier": "readonly",
        "image_source": "local",
        "users": _people() if users is None else users,
        "renders": renders,
    }
    if auth is not None:
        web_terminals["auth"] = auth
    worker: dict[str, Any] = {}
    if dispatch_tier is not None:
        worker["tier"] = dispatch_tier
    return {
        "project_name": PROJECT,
        "deployed_services": ["event_dispatcher", "dispatch_worker"],
        "services": {"dispatch_worker": worker},
        "modules": {"web_terminals": web_terminals},
    }


def _cards(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    web_terminals = config["modules"]["web_terminals"]
    return {card["name"]: card for card in resolve_cards(web_terminals, {}, strict=True)}


def _render_project(root: Path, render: str, *, shows_panel: bool) -> None:
    """Write the rendered ``config.yml`` of *render*, declaring X's panel or not."""
    body: dict[str, Any] = {"project_name": f"{PROJECT}-{render}"}
    if shows_panel:
        body["web"] = {
            "panels": {
                PANEL: {"enabled": True, "app": PANEL, "launch_token_env": TOKEN_ENV},
            }
        }
    _write_yaml(root / "build" / f"{PROJECT}-{render}" / "config.yml", body)


# ── grants follow groups ─────────────────────────────────────────────────────


def test_xs_roster_grant_and_launch_token_reach_alice_and_not_her_tier_mates(
    tmp_path: Path,
) -> None:
    config = _config()
    _render_project(tmp_path, "readonly", shows_panel=False)
    _render_project(tmp_path, "admin", shows_panel=False)
    _render_project(tmp_path, GROUP, shows_panel=True)

    grants = _panel_roster_grants(config, tmp_path, PANEL)
    assert [card for card, _var in grants] == ["alice"]

    rows = application_rows(config, tmp_path)
    assert [(row.render, row.token_env) for row in rows] == [(GROUP, TOKEN_ENV)]
    by_token_env = {TOKEN_ENV: {row.render for row in rows}}
    lanes = {LANE_ONE: {GROUP}}

    cards = _cards(config)
    assert TOKEN_ENV in _launch_token_env_vars(cards["alice"], lanes, by_token_env)
    assert any(
        var.endswith("_LAUNCH_TOKEN") and var != TOKEN_ENV
        for var in _launch_token_env_vars(cards["alice"], lanes, by_token_env)
    )
    # bob shares alice's tier but not her group; carol is on another tier.
    for other in ("bob", "carol"):
        assert _launch_token_env_vars(cards[other], lanes, by_token_env) == []


# ── the dispatch worker and the host render ─────────────────────────────────


def test_a_tiered_dispatch_worker_runs_its_tiers_base_group() -> None:
    config = _config(dispatch_tier="readonly")

    entry = resolve_dispatch_tier(config)
    assert entry is not None
    assert (entry["tier"], entry["render"]) == ("readonly", "readonly")
    assert dispatch_worker_tier_image(config, {}) == f"{PROJECT}-readonly:local"
    rendered = _inject_project_metadata(config)
    assert rendered["services"]["dispatch_worker"]["image"] == f"{PROJECT}-readonly:local"


def test_dispatch_tier_never_names_a_derived_group() -> None:
    with pytest.raises(ValueError, match="dispatch.tier names 'readonly-x'"):
        resolve_dispatch_tier(_config(dispatch_tier=GROUP))


def _apps_repo(tmp_path: Path, shown: list[str]) -> Path:
    """A repo whose one app X has a panel and the line ``apps.x.shown: <shown>``."""
    _write_yaml(
        tmp_path / "apps" / PANEL / "app.yml",
        with_contract(
            {
                "name": PANEL,
                "containers": {PANEL: {"runtime": "osprey"}},
                "panel": {"label": "X", "container": PANEL, "entry": "/"},
            }
        ),
    )
    _write_yaml(
        tmp_path / "profile.yml",
        {
            "name": "site",
            "apps": {PANEL: {"shown": shown}},
            "config": {
                "modules": {
                    "web_terminals": {
                        "enabled": True,
                        "default_tier": "readonly",
                        "users": _people(),
                        "auth": {"method": "password"},
                    }
                }
            },
        },
    )
    for tier in TIERS:
        _write_yaml(tmp_path / "tiers" / f"{tier}.yml", {"name": tier})
    (tmp_path / "data").mkdir(exist_ok=True)
    return tmp_path


@pytest.mark.parametrize(
    ("shown", "on_host"),
    [(["tier:admin"], False), (["host", "tier:admin"], True)],
)
def test_without_a_dispatch_tier_the_host_rule_decides_the_host_and_the_worker(
    tmp_path: Path, shown: list[str], on_host: bool
) -> None:
    root = _apps_repo(tmp_path, shown)
    apps = check_deployment(root)

    assert apps.selections[ROOT_LOGIN].apps[PANEL].shown is on_host
    assert apps.selections["admin"].apps[PANEL].shown

    # The untiered worker runs the deployment's own image, the one built from
    # the host render, so it carries X exactly when the host does.
    config = _config()
    assert dispatch_worker_tier_image(config, {}) is None
    rendered = _inject_project_metadata(config)
    assert rendered["services"]["dispatch_worker"]["image"] == rendered["osprey_images"]["worker"]


# ── images: only referenced groups, from their tier's file ───────────────────


def test_only_referenced_group_images_are_built_from_their_tiers_file() -> None:
    config = _config()
    # A stale group no served card runs: nothing to build it for.
    config["modules"]["web_terminals"]["renders"]["admin-x"] = _group("admin", "admin-x", ["zed"])
    roster = list(_cards(config).values())

    units = {unit["render"]: unit for unit in _referenced_renders(config, roster)}

    assert set(units) == {"readonly", GROUP, "admin"}
    assert units[GROUP]["tier"] == "readonly"
    assert units[GROUP]["build_profile"] == "tiers/readonly.yml"
    assert units[GROUP]["image"] == f"{PROJECT}-{GROUP}:local"
    assert units[GROUP]["project_path"] == f"build/{PROJECT}-{GROUP}"


def test_build_render_images_builds_the_group_image(monkeypatch, tmp_path: Path) -> None:
    from osprey.deployment import container_lifecycle

    monkeypatch.chdir(tmp_path)
    tags: list[str] = []
    monkeypatch.setattr(render_images, "get_runtime_command", lambda config: ["docker"])
    monkeypatch.setattr(
        render_images,
        "_render_image_build_cmd",
        lambda runtime, context, tag, *rest: ["docker", "build", tag],
    )
    monkeypatch.setattr(render_images, "run_captured", lambda cmd, **kw: tags.append(cmd[-1]))
    monkeypatch.setattr(
        container_lifecycle, "build_deployment_image", lambda *a, **kw: f"{PROJECT}:local"
    )
    config = _config()
    config["modules"]["web_terminals"]["renders"]["admin-x"] = _group("admin", "admin-x", ["zed"])

    render_images.build_render_images(config, list(_cards(config).values()), False, {})

    assert sorted(tags) == sorted(
        [f"{PROJECT}-readonly:local", f"{PROJECT}-{GROUP}:local", f"{PROJECT}-admin:local"]
    )


def test_an_unrendered_group_is_sent_to_a_build_of_its_tiers_file(tmp_path: Path) -> None:
    config = _config()
    _write_yaml(tmp_path / "profile.yml", {"name": "site"})
    for tier in TIERS:
        _write_yaml(tmp_path / "tiers" / f"{tier}.yml", {"name": tier})
    _render_project(tmp_path, "readonly", shows_panel=False)
    _render_project(tmp_path, "admin", shows_panel=False)
    # Absolute paths, so the check does not depend on the working directory.
    for entry in config["modules"]["web_terminals"]["renders"].values():
        entry["project_path"] = str(tmp_path / entry["project_path"])

    with pytest.raises(ValueError) as excinfo:
        verify_renders(config, list(_cards(config).values()), repo_root=tmp_path)

    message = str(excinfo.value)
    assert f"The login {GROUP!r} has no rendered project" in message
    assert f"renders tiers/readonly.yml to {tmp_path / 'build' / f'{PROJECT}-{GROUP}'}" in message


# ── access: bare card names ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("auth", "admitted"),
    [
        ({"method": "password"}, "user:bob"),
        (
            {"method": "oidc", "oidc": {"issuer": "https://sso.example.org"}},
            "user:bob@example.org",
        ),
    ],
)
def test_a_bare_card_name_in_access_reaches_the_sidecar_as_a_user_member(
    auth: dict[str, Any], admitted: str
) -> None:
    people = _people()
    for person in people:
        person["oidc_subject"] = f"{person['name']}@example.org"
    people[2]["access"] = ["self", "bob"]
    config = _config(users=people, auth=auth)
    cards = list(_cards(config).values())
    carol = next(card for card in cards if card["name"] == "carol")

    expanded = expand_tier_principals(
        resolve_access_principals(carol), cards, method=auth["method"], claim=None
    )

    assert "bob" not in expanded
    assert admitted in expanded
    wire = access_wire_value(expanded)
    assert admitted in wire


# ── the roster report ───────────────────────────────────────────────────────


def _report(config: dict[str, Any], root: Path) -> dict[str, Any]:
    return build_roster_report(config, root, project_name=PROJECT)


def test_a_tier_whose_cards_all_moved_to_groups_is_not_reported_unused(tmp_path: Path) -> None:
    renders = {
        tier: tier_render(tier, f"{PROJECT}-{tier}", project_path=f"build/{PROJECT}-{tier}")
        for tier in (*TIERS, "spare")
    }
    renders[GROUP] = _group("readonly", GROUP, ["alice", "bob"])
    renders["admin-x"] = _group("admin", "admin-x", ["carol"])
    config = _config(renders=renders)

    report = _report(config, tmp_path)

    by_name = {card["name"]: card for card in report["cards"]}
    assert (by_name["alice"]["tier"], by_name["alice"]["render"]) == ("readonly", GROUP)
    assert report["unused_tiers"] == ["spare"]


def test_a_tier_member_admits_a_person_on_a_derived_group(tmp_path: Path) -> None:
    people = _people()
    for person in people:
        person["oidc_subject"] = f"{person['name']}@example.org"
    people[2]["access"] = ["self", "tier:readonly"]
    config = _config(
        users=people, auth={"method": "oidc", "oidc": {"issuer": "https://sso.example.org"}}
    )

    report = _report(config, tmp_path)

    opens = {person["name"]: person["opens"] for person in report["people"]}
    # alice runs readonly-x, bob the readonly base group: both are on readonly.
    assert "carol" in opens["alice"]
    assert "carol" in opens["bob"]


def test_a_card_shared_with_bob_by_name_is_in_bobs_row_and_opened_by_bob(tmp_path: Path) -> None:
    people = _people()
    people[2]["access"] = ["bob"]
    config = _config(users=people, auth={"method": "password"})

    report = _report(config, tmp_path)

    opens = {person["name"]: person["opens"] for person in report["people"]}
    assert "carol" in opens["bob"]
    assert "carol" not in opens["alice"]
    carol = next(card for card in report["cards"] if card["name"] == "carol")
    assert carol["opened_by"] == "bob"
