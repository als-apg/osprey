"""Lint over render groups and the root app lines.

A derived group is a ``kind: group`` catalog entry: the per-render checks (the
privilege belt, the live-writer attribution warning) judge its cards by the
render they run, while the unknown-tier check keeps judging only the tiers a
person can be given. The root app lines are judged as the build derives groups
from them, every finding at once: unknown members, equal-rank conflicts,
unshown keys, a shadowed lower-rank access key, reserved card names, and the
single-user rule.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.deployment.web_terminals.lint import Finding, _nest_dotted, lint_web_terminals
from osprey.utils.workspace import TIERS_DIRNAME
from tests._renders import tier_render


def _write(path: Path, body: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")


def _codes(findings: list[Finding], severity: str | None = None) -> list[str]:
    return [f.code for f in findings if severity is None or f.severity == severity]


# ---------------------------------------------------------------------------
# A real deployment with a derived group
# ---------------------------------------------------------------------------


@pytest.fixture
def demo(tmp_path: Path) -> Path:
    from osprey.cli.profile_cmd import _materialize_profile_directory

    target = tmp_path / "facility"
    _materialize_profile_directory(target, "demo")
    profile_yml = target / "profile.yml"
    text = profile_yml.read_text(encoding="utf-8")
    assert "\napps:\n  panel-builder: {}\n" in text
    profile_yml.write_text(
        text.replace(
            "\napps:\n  panel-builder: {}\n",
            "\napps:\n  panel-builder:\n    shown: [host, alice]\n",
            1,
        ),
        encoding="utf-8",
    )
    return target


def _demo_lint(repo: Path) -> list[Finding]:
    from osprey.cli.build_profile import resolve_build_profile
    from osprey.cli.build_profile_deploy import build_lint_view, deployment_render_groups

    profile, _ = resolve_build_profile(repo / "profile.yml", None)
    groups = deployment_render_groups(repo)
    view = build_lint_view(profile.deploy, profile.config, "demo", groups=groups, profile_root=repo)
    return lint_web_terminals(_nest_dotted(view), rendered_project=False, profile_root=repo)


def test_a_deployment_with_a_derived_group_lints_with_no_error(demo: Path) -> None:
    from osprey.cli.build_profile import resolve_build_profile
    from osprey.cli.build_profile_deploy import (
        deploy_aware_config_errors,
        deployment_render_groups,
    )

    profile, _ = resolve_build_profile(demo / "profile.yml", None)
    groups = deployment_render_groups(demo)
    assert any(not g.base for g in groups)

    errors = deploy_aware_config_errors(
        profile.deploy, profile.config, groups=groups, profile_root=demo, project_name="demo"
    )

    assert errors == []


def test_lint_lists_each_derived_group_with_its_cards(demo: Path) -> None:
    findings = _demo_lint(demo)

    (listed,) = [f for f in findings if f.code == "web_terminals.render_group"]
    assert listed.severity == "info"
    assert "'readwrite'" in listed.message and "alice" in listed.message
    assert _codes(findings, "error") == []


# ---------------------------------------------------------------------------
# Group cards are covered by the per-render checks
# ---------------------------------------------------------------------------


def _group_entry(tier: str, cards: list[str], **knobs: Any) -> dict[str, Any]:
    entry = tier_render(tier, f"demo-{tier}-x", **knobs)
    return {**entry, "kind": "group", "tier": tier, "cards": cards}


def _group_config(tmp_path: Path, delta: dict[str, Any], *, group: dict[str, Any]) -> dict:
    _write(tmp_path / TIERS_DIRNAME / "tier.yml", {"name": "Tier", "config": delta})
    return {
        "facility": {"prefix": "demo"},
        "system": {"timezone": "UTC"},
        "registry": {"url": "registry.example.org/demo"},
        "deploy": {"host": "demo", "fqdn": "demo.example.org"},
        "modules": {
            "web_terminals": {
                "enabled": True,
                "default_tier": "tier",
                "auth": {"method": "password"},
                "renders": {
                    "tier": tier_render(
                        "tier", "demo-tier", build_profile=f"{TIERS_DIRNAME}/tier.yml"
                    ),
                    "tier-x": group,
                },
                "users": [
                    {"name": "alice", "index": 0, "tier": "tier"},
                    {"name": "bob", "index": 1, "tier": "tier"},
                ],
            }
        },
    }


def test_a_group_card_is_covered_by_the_live_writer_warning(tmp_path: Path) -> None:
    config = _group_config(
        tmp_path,
        {"control_system.type": "epics", "control_system.writes": "allowed"},
        group=_group_entry("tier", ["alice"], build_profile=f"{TIERS_DIRNAME}/tier.yml"),
    )

    findings = lint_web_terminals(config, rendered_project=False, profile_root=tmp_path)

    live = [f for f in findings if f.code == "web_terminals.live_writer_without_control_identity"]
    alice = [f for f in live if "'alice'" in f.message]
    assert len(alice) == 1 and alice[0].severity == "warn"
    assert "render 'tier-x'" in alice[0].message


def test_a_group_card_is_covered_by_the_privilege_belt(tmp_path: Path) -> None:
    config = _group_config(
        tmp_path,
        {"control_system.type": "epics"},
        group=_group_entry("tier", ["alice"], build_profile=f"{TIERS_DIRNAME}/ghost.yml"),
    )
    config["modules"]["web_terminals"]["users"][0]["access"] = "any"

    findings = lint_web_terminals(config, rendered_project=False, profile_root=tmp_path)

    belt = [f for f in findings if f.code == "web_terminals.render_privileges_unknown"]
    assert [f.severity for f in belt] == ["error"]
    assert "'tier-x'" in belt[0].message and "'alice'" in belt[0].message


def test_a_group_name_is_no_tier_a_person_can_be_given(tmp_path: Path) -> None:
    config = _group_config(
        tmp_path,
        {"control_system.type": "epics"},
        group=_group_entry("tier", ["alice"], build_profile=f"{TIERS_DIRNAME}/tier.yml"),
    )
    config["modules"]["web_terminals"]["users"][1]["tier"] = "tier-x"

    findings = lint_web_terminals(config, rendered_project=False, profile_root=tmp_path)

    assert "web_terminals.unknown_tier_reference" in _codes(findings, "error")


# ---------------------------------------------------------------------------
# The root app lines
# ---------------------------------------------------------------------------


def _lines_repo(
    tmp_path: Path,
    apps: dict[str, Any],
    *,
    enabled: bool = True,
    shared: list[Any] | None = None,
    users: list[dict[str, Any]] | None = None,
) -> tuple[dict, Path]:
    _write(tmp_path / TIERS_DIRNAME / "admin.yml", {"name": "admin"})
    _write(tmp_path / TIERS_DIRNAME / "viewer.yml", {"name": "viewer"})
    _write(tmp_path / "profile.yml", {"name": "site", "apps": apps})
    web_terminals: dict[str, Any] = {
        "enabled": enabled,
        "default_tier": "viewer",
        "auth": {"method": "password"},
        "users": users
        or [
            {"name": "alice", "index": 0, "tier": "admin"},
            {"name": "bob", "index": 1, "tier": "viewer"},
            {"name": "carol", "index": 2, "tier": "viewer"},
        ],
    }
    if shared is not None:
        web_terminals["shared"] = shared
        for item in shared:
            name = item if isinstance(item, str) else item["name"]
            _write(tmp_path / TIERS_DIRNAME / f"{name}.yml", {"name": name})
    config = {
        "facility": {"prefix": "demo"},
        "system": {"timezone": "UTC"},
        "deploy": {"host": "demo", "fqdn": "demo.example.org"},
        "modules": {"web_terminals": web_terminals},
    }
    return config, tmp_path


def _lint_lines(tmp_path: Path, apps: dict[str, Any], **kwargs: Any) -> list[Finding]:
    config, root = _lines_repo(tmp_path, apps, **kwargs)
    return lint_web_terminals(config, rendered_project=False, profile_root=root)


def _app(findings: list[Finding], app: str = "knob") -> list[Finding]:
    return [f for f in findings if f"apps.{app}" in f.message]


@pytest.mark.parametrize("member", ["slef", "bbo", "Roster"])
def test_lint_reports_an_unknown_member(tmp_path: Path, member: str) -> None:
    findings = _app(_lint_lines(tmp_path, {"knob": {"shown": ["host", member]}}))

    assert [(f.severity, f.code) for f in findings] == [
        ("error", "web_terminals.unknown_app_member")
    ]
    assert repr(member) in findings[0].message


@pytest.mark.parametrize("member", ["user:nobody", "tier:ghost"])
def test_lint_reports_an_unknown_user_or_tier_member(tmp_path: Path, member: str) -> None:
    findings = _app(_lint_lines(tmp_path, {"knob": {"shown": [member]}}))

    assert _codes(findings) == ["web_terminals.unknown_app_member"]


def test_lint_reports_an_equal_rank_conflict(tmp_path: Path) -> None:
    apps = {
        "knob": {
            "shown": ["tier:admin", "tier:viewer", "alice", "bob"],
            "access": {"alice": ["self"], "user:alice": ["roster"]},
        }
    }

    findings = _app(_lint_lines(tmp_path, apps))

    assert _codes(findings, "error") == ["web_terminals.app_access_conflict"]
    assert "card 'alice'" in findings[0].message


def test_lint_reports_an_unshown_key(tmp_path: Path) -> None:
    apps = {"knob": {"shown": ["tier:admin"], "panel_hidden": {"bob": True}}}

    findings = _app(_lint_lines(tmp_path, apps))

    assert _codes(findings) == ["web_terminals.app_key_unshown"]
    assert "'bob'" in findings[0].message


def test_a_key_naming_a_shared_card_the_line_shows_is_accepted(tmp_path: Path) -> None:
    apps = {"knob": {"shown": ["roster", "logbook"], "panel_hidden": {"logbook": True}}}

    findings = _app(_lint_lines(tmp_path, apps, shared=["logbook"]))

    assert _codes(findings, "error") == []


def test_a_key_naming_a_shared_card_the_line_does_not_show_is_unshown(tmp_path: Path) -> None:
    apps = {"knob": {"shown": ["roster"], "panel_hidden": {"logbook": True}}}

    findings = _app(_lint_lines(tmp_path, apps, shared=["logbook"]))

    assert _codes(findings) == ["web_terminals.app_key_unshown"]


def test_the_demo_hides_a_panel_on_a_shared_card_in_lint_and_build(demo: Path) -> None:
    from osprey.cli.build_profile_deploy import deployment_render_groups

    profile_yml = demo / "profile.yml"
    text = profile_yml.read_text(encoding="utf-8")
    profile_yml.write_text(
        text.replace(
            "    shown: [host, alice]\n",
            "    shown: [roster, logbook]\n    panel_hidden:\n      logbook: true\n",
            1,
        ),
        encoding="utf-8",
    )

    assert [f for f in _demo_lint(demo) if f.severity == "error"] == []
    logbook = next(g for g in deployment_render_groups(demo) if g.name == "logbook")
    choice = dict(logbook.result.apps)["panel-builder"]
    assert choice.shown and choice.panel_hidden


def test_an_unshown_key_beside_an_absent_line_is_judged_by_lists(tmp_path: Path) -> None:
    findings = _app(_lint_lines(tmp_path, {"knob": {"panel_hidden": {"roster": True}}}))

    assert findings == []


def test_lint_warns_on_a_shadowed_lower_rank_key(tmp_path: Path) -> None:
    apps = {
        "knob": {
            "shown": ["roster"],
            "access": {"roster": ["self"], "bob": ["roster"]},
        }
    }

    findings = _app(_lint_lines(tmp_path, apps))

    assert [(f.severity, f.code) for f in findings] == [
        ("warn", "web_terminals.app_access_shadowed")
    ]
    assert "card 'bob'" in findings[0].message


def test_a_more_specific_override_with_the_same_set_is_accepted(tmp_path: Path) -> None:
    apps = {
        "knob": {
            "shown": ["roster"],
            "access": {"tier:viewer": ["self"], "bob": ["self"]},
            "panel_hidden": {"roster": True, "alice": False},
        }
    }

    findings = _app(_lint_lines(tmp_path, apps))

    assert _codes(findings, "error") == []
    assert _codes(findings) == []


def test_a_more_specific_override_draws_no_error(tmp_path: Path) -> None:
    apps = {"knob": {"shown": ["roster"], "access": {"roster": ["self"], "tier:admin": ["roster"]}}}

    findings = _app(_lint_lines(tmp_path, apps))

    assert _codes(findings, "error") == []


def test_a_user_member_matching_only_a_shared_card_is_refused(tmp_path: Path) -> None:
    findings = _app(
        _lint_lines(tmp_path, {"knob": {"shown": ["user:logbook"]}}, shared=["logbook"])
    )

    assert _codes(findings) == ["web_terminals.app_member_shared_card"]
    assert "'logbook'" in findings[0].message


def test_a_tier_member_naming_a_shared_login_is_refused(tmp_path: Path) -> None:
    findings = _app(
        _lint_lines(tmp_path, {"knob": {"shown": ["tier:logbook"]}}, shared=["logbook"])
    )

    assert _codes(findings) == ["web_terminals.app_member_shared_card"]


def test_a_member_the_grammar_refuses_is_an_invalid_line(tmp_path: Path) -> None:
    findings = _app(_lint_lines(tmp_path, {"knob": {"shown": ["self"]}}))

    assert _codes(findings) == ["web_terminals.invalid_app_line"]


# ---------------------------------------------------------------------------
# Reserved card names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["host", "self", "roster"])
def test_a_shared_item_with_a_reserved_name_is_an_error(tmp_path: Path, name: str) -> None:
    findings = _lint_lines(tmp_path, {"knob": {}}, shared=[name])

    reserved = [f for f in findings if f.code == "web_terminals.reserved_card_name"]
    assert [f.severity for f in reserved] == ["error"]
    assert f"{name!r}" in reserved[0].message


def test_a_person_card_with_a_reserved_name_is_an_error(tmp_path: Path) -> None:
    findings = _lint_lines(
        tmp_path, {"knob": {}}, users=[{"name": "host", "index": 0, "tier": "admin"}]
    )

    assert "web_terminals.reserved_card_name" in _codes(findings, "error")


# ---------------------------------------------------------------------------
# Shared-card access learns the bare card name
# ---------------------------------------------------------------------------


def test_a_bare_card_name_on_a_shared_card_draws_no_idp_error(tmp_path: Path) -> None:
    findings = _lint_lines(tmp_path, {"knob": {}}, shared=[{"name": "logbook", "access": ["bob"]}])

    assert "web_terminals.access_principal_without_idp" not in _codes(findings)
    assert "web_terminals.unknown_card_member" not in _codes(findings)


def test_an_unknown_bare_name_on_a_shared_card_is_reported(tmp_path: Path) -> None:
    findings = _lint_lines(tmp_path, {"knob": {}}, shared=[{"name": "logbook", "access": ["bbo"]}])

    unknown = [f for f in findings if f.code == "web_terminals.unknown_card_member"]
    assert [f.severity for f in unknown] == ["error"]
    assert "'bbo'" in unknown[0].message
    assert "web_terminals.access_principal_without_idp" not in _codes(findings)


# ---------------------------------------------------------------------------
# The single-user rule
# ---------------------------------------------------------------------------


def test_with_web_terminals_disabled_a_card_member_is_listed_at_info(tmp_path: Path) -> None:
    findings = _lint_lines(tmp_path, {"knob": {"shown": ["host", "alice"]}}, enabled=False)

    assert [(f.severity, f.code) for f in findings] == [
        ("info", "web_terminals.app_member_single_user")
    ]
    assert "'alice'" in findings[0].message


def test_with_web_terminals_disabled_an_unknown_name_is_not_judged(tmp_path: Path) -> None:
    apps = {"knob": {"shown": ["host", "user:x"], "panel_hidden": {"nobody": True}}}

    findings = _lint_lines(tmp_path, apps, enabled=False)

    assert _codes(findings, "error") == []
    assert sorted(_codes(findings, "info")) == ["web_terminals.app_member_single_user"] * 2
