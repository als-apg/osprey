"""Render groups: one render per distinct effective result of a tier's cards.

``derive_render_groups`` groups the roster's cards by the result the root app
lines give them. Every tier file keeps one base group named after it; a card
whose result differs from its tier's base renders in a derived group named by
its applications. ``selection_for`` builds each render's selection, and
``check_deployment`` runs the app rules and the panel check over the host and
every group.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.apps.errors import AppManifestError
from osprey.apps.loader import ROOT_LOGIN, check_deployment
from osprey.deployment.web_terminals.render_groups import (
    RenderGroup,
    deployment_profiles,
    derive_render_groups,
    render_selections,
    resolve_card_selection,
)
from osprey_connectors.errors import BuildProfileError
from tests.apps._contract import with_contract

APPS = ("knob", "dial")

PEOPLE: list[dict[str, Any]] = [
    {"name": "alice", "index": 0, "tier": "viewer", "oidc_subject": "alice@example.org"},
    {"name": "bob", "index": 1, "tier": "viewer", "oidc_subject": "bob@example.org"},
    {"name": "carol", "index": 2, "tier": "admin", "oidc_subject": "carol@example.org"},
    {"name": "dave", "index": 3, "tier": "admin", "oidc_subject": "dave@example.org"},
]


def _write_yaml(path: Path, body: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


def _web_terminals(people: list[dict[str, Any]] | None = None, **extra: Any) -> dict[str, Any]:
    subtree: dict[str, Any] = {
        "enabled": True,
        "default_tier": "viewer",
        "users": [dict(person) for person in (PEOPLE if people is None else people)],
        "auth": {
            "method": "oidc",
            "allow_insecure_http": True,
            "oidc": {"issuer": "https://sso.example.org"},
        },
    }
    subtree.update(extra)
    return subtree


def _repo(
    tmp_path: Path,
    apps: dict[str, Any],
    *,
    web_terminals: dict[str, Any] | None = None,
    tiers: dict[str, dict[str, Any]] | None = None,
    root: dict[str, Any] | None = None,
) -> Path:
    """Apps ``knob`` and ``dial`` (each with a panel), tiers ``viewer`` and ``admin``."""
    for app in APPS:
        _write_yaml(
            tmp_path / "apps" / app / "app.yml",
            with_contract(
                {
                    "name": app,
                    "containers": {app: {"runtime": "osprey"}},
                    "panel": {"label": app.title(), "container": app, "entry": "/"},
                }
            ),
        )
    wt = _web_terminals() if web_terminals is None else web_terminals
    _write_yaml(
        tmp_path / "profile.yml",
        {
            "name": "site",
            "apps": apps,
            "config": {"modules": {"web_terminals": wt}},
            **(root or {}),
        },
    )
    for tier, body in (tiers or {"viewer": {}, "admin": {}}).items():
        _write_yaml(tmp_path / "tiers" / f"{tier}.yml", {"name": tier, **body})
    (tmp_path / "data").mkdir(exist_ok=True)
    return tmp_path


def _groups(root: Path) -> tuple[RenderGroup, ...]:
    host, tiers = deployment_profiles(root)
    return derive_render_groups(host, tiers)


def _by_name(groups: tuple[RenderGroup, ...]) -> dict[str, RenderGroup]:
    return {group.name: group for group in groups}


def _card_group(groups: tuple[RenderGroup, ...], card: str) -> RenderGroup:
    (group,) = [g for g in groups if card in g.cards]
    return group


def _selection(root: Path, group: RenderGroup):
    _groups, selections = render_selections(*deployment_profiles(root))
    return selections[group.name]


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------


def test_no_named_individual_gives_one_group_per_tier_named_after_it(tmp_path: Path) -> None:
    groups = _groups(_repo(tmp_path, {"knob": {"shown": ["tier:admin"]}, "dial": {}}))

    assert [(g.name, g.tier_file, g.base) for g in groups] == [
        ("admin", "admin", True),
        ("viewer", "viewer", True),
    ]
    assert _by_name(groups)["admin"].cards == ("carol", "dave")
    assert _by_name(groups)["viewer"].cards == ("alice", "bob")


def test_two_cards_with_identical_results_share_a_group(tmp_path: Path) -> None:
    people = [*PEOPLE, {"name": "erin", "index": 4, "tier": "viewer", "oidc_subject": "e@x.org"}]
    root = _repo(
        tmp_path,
        {"knob": {"shown": ["tier:admin", "alice", "erin"]}},
        web_terminals=_web_terminals(people),
    )
    groups = _groups(root)

    alice = _card_group(groups, "alice")
    assert alice is _card_group(groups, "erin")
    assert alice.cards == ("alice", "erin")
    assert not alice.base
    assert alice.name == "viewer-knob"
    assert _by_name(groups)["viewer"].cards == ("bob",)


def test_a_cardless_tier_still_has_its_base_group(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {"knob": {"shown": ["roster"]}},
        tiers={"viewer": {}, "admin": {}, "ops": {}},
    )
    ops = _by_name(_groups(root))["ops"]

    assert ops.base
    assert ops.cards == ()
    assert ops.tier_file == "ops"


def test_a_dispatch_tier_uses_its_base_group(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {"knob": {"shown": ["tier:admin", "alice"]}},
        tiers={"viewer": {}, "admin": {}, "worker": {}},
        root={"dispatch": {"tier": "worker", "triggers": "triggers.yml"}},
    )
    _write_yaml(root / "triggers.yml", {"triggers": []})
    host, tiers = deployment_profiles(root)
    worker = _by_name(derive_render_groups(host, tiers))["worker"]

    assert worker.base
    assert worker.result == resolve_card_selection(host, tiers).tiers["worker"]


def test_an_unrelated_card_joining_a_self_tier_renames_no_group(tmp_path: Path) -> None:
    line = {
        "shown": ["tier:viewer", "carol"],
        "access": {"tier:viewer": ["self"], "carol": ["self"]},
    }
    before = {g.name for g in _groups(_repo(tmp_path / "a", {"knob": line}))}
    people = [*PEOPLE, {"name": "erin", "index": 4, "tier": "viewer", "oidc_subject": "e@x.org"}]
    after = {
        g.name
        for g in _groups(
            _repo(tmp_path / "b", {"knob": line}, web_terminals=_web_terminals(people))
        )
    }

    assert before == after
    assert any(name.startswith("admin-knob-a") for name in before)


def test_self_in_a_derived_groups_access_admits_every_tier_mate(tmp_path: Path) -> None:
    line = {"shown": ["alice"], "access": {"alice": ["self"]}}
    root = _repo(tmp_path, {"knob": line})
    group = _card_group(_groups(root), "alice")

    assert group.cards == ("alice",)
    access = _selection(root, group).apps["knob"].access
    assert access is not None
    assert "alice@example.org" in access
    assert "bob@example.org" in access
    assert "carol@example.org" not in access


def test_armed_apps_are_unchanged_apart_from_newly_shown_apps(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {"knob": {"shown": ["tier:admin"]}, "dial": {"shown": ["dave"]}},
        tiers={"viewer": {}, "admin": {"config": {"control_system": {"writes": "allowed"}}}},
    )
    groups = _groups(root)
    base = _selection(root, _by_name(groups)["admin"])
    dave_group = _card_group(groups, "dave")
    dave = _selection(root, dave_group)

    assert not dave_group.base
    assert dave.tier == base.tier == "allowed"
    assert dave.audience == base.audience
    for app in APPS:
        if base.apps[app].shown:
            assert dave.arms(app) == base.arms(app)
    assert dave.arms("dial") and not base.arms("dial")


# ---------------------------------------------------------------------------
# Shared logins
# ---------------------------------------------------------------------------


def test_a_shared_login_named_on_a_line_keeps_its_name(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {"knob": {"shown": ["roster", "logbook"]}},
        web_terminals=_web_terminals(shared=["logbook"]),
        tiers={"viewer": {}, "admin": {}, "logbook": {"lists": "own"}},
    )
    groups = _groups(root)
    logbook = [g for g in groups if g.tier_file == "logbook"]

    assert [g.name for g in logbook] == ["logbook"]
    assert logbook[0].base
    assert dict(logbook[0].result.apps)["knob"].shown


def test_tier_of_a_shared_login_is_refused_naming_the_card(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {"knob": {"shown": ["tier:logbook"]}},
        web_terminals=_web_terminals(shared=["logbook"]),
        tiers={"viewer": {}, "admin": {}, "logbook": {"lists": "own"}},
    )
    with pytest.raises(BuildProfileError) as excinfo:
        _groups(root)

    assert "'logbook'" in str(excinfo.value)
    assert "shared login" in str(excinfo.value)


# ---------------------------------------------------------------------------
# check_deployment
# ---------------------------------------------------------------------------


def test_check_deployment_carries_groups_selections_and_card_render(tmp_path: Path) -> None:
    apps = check_deployment(_repo(tmp_path, {"knob": {"shown": ["tier:admin", "alice"]}}))

    assert {g.name for g in apps.groups} == {"admin", "viewer", "viewer-knob"}
    assert set(apps.selections) == {ROOT_LOGIN, "admin", "viewer", "viewer-knob"}
    assert apps.card_render == {
        "alice": "viewer-knob",
        "bob": "viewer",
        "carol": "admin",
        "dave": "admin",
    }
    assert not hasattr(apps, "logins")


def test_a_tier_admin_line_leaves_the_hosts_selection_without_the_app(tmp_path: Path) -> None:
    apps = check_deployment(_repo(tmp_path, {"knob": {"shown": ["tier:admin"]}}))

    assert not apps.selections[ROOT_LOGIN].apps["knob"].shown
    assert apps.selections["admin"].apps["knob"].shown


def test_arming_is_checked_over_every_group(tmp_path: Path) -> None:
    """A derived group that arms an app on a shared tier is refused under its own name."""
    people = [dict(person) for person in PEOPLE]
    people[1]["access"] = ["self", "user:x@example.org"]
    root = _repo(
        tmp_path,
        {"knob": {"shown": ["alice"]}},
        web_terminals=_web_terminals(people),
        tiers={"viewer": {"config": {"control_system": {"writes": "allowed"}}}, "admin": {}},
    )
    with pytest.raises(AppManifestError) as excinfo:
        check_deployment(root)

    message = str(excinfo.value)
    assert "login viewer-knob is shared" in message
    assert "login viewer is" not in message


def test_default_panel_naming_an_app_hidden_in_one_group_is_refused_for_it(
    tmp_path: Path,
) -> None:
    root = _repo(
        tmp_path,
        {"knob": {"shown": ["host", "tier:viewer"]}, "dial": {}},
        tiers={"viewer": {"default_panel": "knob"}, "admin": {}},
        web_terminals=_web_terminals(),
    )
    # Every viewer card shows knob: the panel is a tab of each viewer render.
    check_deployment(root)

    root.joinpath("profile.yml").write_text(
        yaml.safe_dump(
            {
                **yaml.safe_load(root.joinpath("profile.yml").read_text()),
                "apps": {"knob": {"shown": ["host", "alice"]}, "dial": {}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(BuildProfileError) as excinfo:
        check_deployment(root)

    message = str(excinfo.value)
    assert "render 'viewer'" in message
    assert "'knob'" in message
    assert "viewer-knob" not in message


def test_the_app_agent_override_message_names_no_boolean_shown(tmp_path: Path) -> None:
    _write_yaml(
        tmp_path / "apps" / "knob" / "app.yml",
        with_contract(
            {
                "name": "knob",
                "containers": {"knob": {"runtime": "osprey"}},
                "agents": ["helper"],
            }
        ),
    )
    agent = tmp_path / "apps" / "knob" / "agents" / "helper.md"
    agent.parent.mkdir(parents=True, exist_ok=True)
    agent.write_text("---\nname: helper\ndescription: helps\n---\nHelp.\n", encoding="utf-8")
    _write_yaml(
        tmp_path / "profile.yml",
        {
            "name": "site",
            "apps": {"knob": {}},
            "config": {"claude_code": {"agents": {"helper": {"enabled": False}}}},
        },
    )
    (tmp_path / "data").mkdir(exist_ok=True)
    with pytest.raises(AppManifestError) as excinfo:
        check_deployment(tmp_path)

    message = str(excinfo.value)
    assert "agent is on where the app is shown" in message
    assert "shown: false" not in message
    assert "apps.knob.shown" in message
    assert "[]" in message
