"""Cards on derived render groups: ``tier`` beside ``render``, read off the catalog.

A derived group is a ``kind: group`` entry of ``modules.web_terminals.renders``
whose ``cards`` lists its member card names. ``resolve_cards`` puts each card it
lists on that group (``render``) while keeping the build-resolved tier
(``tier``); no caller passes a card→group map. ``_card_renders`` and
``served_render_names`` read the same lists. The login→tier map keeps reading
each card's tier, never its group.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.deployment.web_terminals.login_tiers import build_login_tiers
from osprey.deployment.web_terminals.render_naming import (
    RENDER_KIND_GROUP,
    RENDER_KIND_SHARED,
    RENDER_KIND_TIER,
)
from osprey.deployment.web_terminals.roster import (
    _card_renders,
    _card_tier,
    card_groups,
    resolve_cards,
    served_render_names,
)
from tests._renders import tier_render

PROJECT = "facility"
TIERS = ("readonly", "readwrite", "admin")
GROUP = "readonly-g1"
RW_GROUP = "readwrite-g1"

PEOPLE: list[Any] = [
    "alice",
    {"name": "bob", "index": 1, "tier": "readwrite", "display_name": "Bob's terminal"},
    {"name": "carol", "index": 2, "tier": "admin"},
    {"name": "dave", "index": 3},
]


def _tiers() -> dict[str, Any]:
    return {
        tier: tier_render(tier, f"{PROJECT}-{tier}", project_path=f"build/{PROJECT}-{tier}")
        for tier in TIERS
    }


def _group(tier: str, name: str, cards: list[str], **knobs: Any) -> dict[str, Any]:
    return {
        "kind": RENDER_KIND_GROUP,
        "tier": tier,
        "cards": cards,
        "project": f"{PROJECT}-{name}",
        "project_path": f"build/{PROJECT}-{name}",
        "build_profile": f"tiers/{tier}.yml",
        **knobs,
    }


def _subtree(*, groups: bool = True, image_source: str = "local", **extra: Any) -> dict[str, Any]:
    renders = _tiers()
    if groups:
        renders[GROUP] = _group("readonly", GROUP, ["alice"], extra_mounts=["/data:/data:ro"])
        renders[RW_GROUP] = _group("readwrite", RW_GROUP, ["bob"], seed_base=False)
    subtree: dict[str, Any] = {
        "enabled": True,
        "users": list(PEOPLE),
        "default_tier": "readonly",
        "image_source": image_source,
        "renders": renders,
    }
    subtree.update(extra)
    return subtree


def _by_name(cards: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {card["name"]: card for card in cards}


# ── resolve_cards ───────────────────────────────────────────────────────────────


def test_config_only_resolve_puts_alice_on_her_group_and_keeps_tier() -> None:
    cards = _by_name(resolve_cards(_subtree(), {}))

    alice = cards["alice"]
    assert alice["tier"] == "readonly"
    assert alice["render"] == GROUP
    assert alice["project"] == f"{PROJECT}-{GROUP}"
    assert alice["container_project_dir"] == f"/app/{PROJECT}-{GROUP}"
    assert alice["extra_mounts"] == ["/data:/data:ro"]

    bob = cards["bob"]
    assert (bob["tier"], bob["render"]) == ("readwrite", RW_GROUP)
    assert bob["seed_base"] is False

    # A card no group lists stays on its tier's base group.
    for name, tier in (("carol", "admin"), ("dave", "readonly")):
        assert (cards[name]["tier"], cards[name]["render"]) == (tier, tier)
        assert cards[name]["project"] == f"{PROJECT}-{tier}"


def test_local_and_registry_images_use_the_group_name() -> None:
    local = _by_name(resolve_cards(_subtree(), {}))
    assert local["alice"]["image"] == f"{PROJECT}-{GROUP}:local"
    assert local["bob"]["image"] == f"{PROJECT}-{RW_GROUP}:local"

    registry = _by_name(
        resolve_cards(_subtree(image_source="registry"), {"url": "reg.example/osprey"})
    )
    # A derived group of the default tier is its own image, never the un-suffixed one.
    assert registry["alice"]["image"] == f"reg.example/osprey/web-terminal-{GROUP}:latest"
    assert registry["bob"]["image"] == f"reg.example/osprey/web-terminal-{RW_GROUP}:latest"
    # The un-suffixed image stays with the default tier's base group.
    assert registry["dave"]["image"] == "reg.example/osprey/web-terminal:latest"
    assert registry["carol"]["image"] == "reg.example/osprey/web-terminal-admin:latest"


def test_no_derived_group_resolves_as_today_plus_tier() -> None:
    cards = resolve_cards(_subtree(groups=False), {})
    expected = [
        ("alice", 0, "readonly", {}),
        ("bob", 1, "readwrite", {"display_name": "Bob's terminal"}),
        ("carol", 2, "admin", {}),
        ("dave", 3, "readonly", {}),
    ]
    assert cards == [
        {
            "name": name,
            "index": index,
            "tier": tier,
            "render": tier,
            "image": f"{PROJECT}-{tier}:local",
            "project": f"{PROJECT}-{tier}",
            "container_project_dir": f"/app/{PROJECT}-{tier}",
            "extra_mounts": [],
            "seed_base": True,
            **optional,
        }
        for name, index, tier, optional in expected
    ]


def test_base_group_listing_cards_keeps_render_equal_to_tier() -> None:
    subtree = _subtree(groups=False)
    subtree["renders"]["readonly"]["cards"] = ["alice", "dave"]
    cards = _by_name(resolve_cards(subtree, {}))
    assert (cards["alice"]["tier"], cards["alice"]["render"]) == ("readonly", "readonly")


def test_shared_app_card_carries_its_own_name_as_tier() -> None:
    cards = _by_name(resolve_cards(_subtree(shared=["logbook"]), {}, project_name=PROJECT))
    assert cards["logbook"]["tier"] == "logbook"
    assert cards["logbook"]["render"] == "logbook"


def test_group_of_another_tier_is_refused_strict_and_unresolved_lenient() -> None:
    subtree = _subtree()
    subtree["renders"][GROUP]["tier"] = "admin"  # alice is bound to readonly
    with pytest.raises(ValueError, match="alice"):
        resolve_cards(subtree, {})

    alice = _by_name(resolve_cards(subtree, {}, strict=False))["alice"]
    assert (alice["tier"], alice["render"]) == ("readonly", GROUP)
    assert alice["image"] is None and alice["project"] is None


def test_card_tier_reads_tier_only() -> None:
    assert _card_tier({"tier": "readonly", "render": GROUP}) == "readonly"
    assert _card_tier({"render": "readonly"}) is None


def test_card_groups_reads_only_group_entries() -> None:
    renders = _subtree()["renders"]
    renders["readonly"]["cards"] = ["dave"]
    renders["junk"] = {"kind": RENDER_KIND_GROUP, "cards": "alice"}
    assert card_groups(renders) == {"alice": GROUP, "bob": RW_GROUP}
    assert card_groups(None) == {}


# ── _card_renders and served_render_names ───────────────────────────────────────


def test_card_renders_returns_the_group() -> None:
    config = {"modules": {"web_terminals": _subtree()}}
    assert _card_renders(config) == [
        ("alice", GROUP),
        ("bob", RW_GROUP),
        ("carol", "admin"),
        ("dave", "readonly"),
    ]


def test_served_render_names_serves_the_group_as_group_and_tiers_as_tier() -> None:
    served = served_render_names(_subtree(shared=["logbook"]), "admin")
    assert served[GROUP] == RENDER_KIND_GROUP
    assert served[RW_GROUP] == RENDER_KIND_GROUP
    assert served["readonly"] == RENDER_KIND_TIER
    # A tier whose every card moved to a group is still served: its base group
    # is the render a login's tier is read from.
    assert served["readwrite"] == RENDER_KIND_TIER
    assert served["admin"] == RENDER_KIND_TIER
    assert served["logbook"] == RENDER_KIND_SHARED


def test_served_render_names_without_groups_is_unchanged() -> None:
    assert served_render_names(_subtree(groups=False), None) == {
        "readonly": RENDER_KIND_TIER,
        "readwrite": RENDER_KIND_TIER,
        "admin": RENDER_KIND_TIER,
    }


# ── the login→tier map ─────────────────────────────────────────────────────────

POSTURE = {"readonly": "never", "readwrite": "allowed", "admin": "allowed"}


def _stage(layer_root: Path, renders: dict[str, str]) -> None:
    for name, writes in renders.items():
        target = layer_root / f"{PROJECT}-{name}"
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.yml").write_text(
            yaml.safe_dump({"control_system": {"writes": writes}}), encoding="utf-8"
        )


@pytest.fixture(autouse=True)
def _build_account(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("osprey_connectors.identity.acting_identity", lambda: "builder")


def _login_tiers(subtree: dict[str, Any], tmp_path: Path) -> dict[str, str]:
    layer_root = tmp_path / "stage"
    # The groups' own renders say "allowed": a map that read the group would show it.
    _stage(layer_root, {**POSTURE, GROUP: "allowed", RW_GROUP: "never"})
    config = {"control_system": {"writes": "allowed"}, "modules": {"web_terminals": subtree}}
    return build_login_tiers(config, tmp_path, layer_root=layer_root)


def test_login_tier_map_is_unchanged_by_groups(tmp_path: Path) -> None:
    with_groups = _login_tiers(_subtree(), tmp_path / "a")
    without = _login_tiers(_subtree(groups=False), tmp_path / "b")
    assert with_groups == without
    assert with_groups["alice"] == "never"
    assert with_groups["bob"] == "allowed"


def test_sign_in_decided_card_on_a_group_is_absent_from_the_map(tmp_path: Path) -> None:
    oidc = {
        "auth": {"method": "oidc"},
        "authorization": {
            "roles": {"reader": {"tier": "readonly"}},
            "claims": {"claim": "groups", "map": {"readers": "reader"}},
        },
    }
    with_groups = _login_tiers(_subtree(**oidc), tmp_path / "a")
    without = _login_tiers(_subtree(groups=False, **oidc), tmp_path / "b")
    assert "alice" not in with_groups
    assert with_groups == without
