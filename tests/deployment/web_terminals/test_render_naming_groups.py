"""The name of a derived group render, and the refusal of a name already in use."""

from __future__ import annotations

import re

from osprey.deployment.web_terminals.render_groups import UNSHOWN, AppChoice, EffectiveResult
from osprey.deployment.web_terminals.render_naming import (
    GROUP_NAME_MAX,
    RENDER_KIND_GROUP,
    RENDER_KIND_SHARED,
    RENDER_KIND_TIER,
    group_render_name,
    render_kind_conflict,
)

SHOWN = AppChoice(True, False, None)


def _result(
    tier: str,
    apps: dict[str, AppChoice],
    *,
    audience: str = "person",
    shared_cards: tuple[str, ...] = (),
) -> EffectiveResult:
    return EffectiveResult(
        tier_file=tier,
        writes="readonly",
        audience=audience,  # type: ignore[arg-type]
        shared_cards=shared_cards,
        apps=tuple(sorted(apps.items())),
    )


def test_base_keeps_the_tier_name() -> None:
    base = _result("operator", {"lattice": UNSHOWN, "logbook": SHOWN})
    assert group_render_name("operator", base, base) == "operator"
    # An equal result built separately is still the base.
    same = _result("operator", {"lattice": UNSHOWN, "logbook": SHOWN})
    assert group_render_name("operator", base, same) == "operator"


def test_alice_with_lattice_is_readable_and_deterministic() -> None:
    base = _result("operator", {"lattice": UNSHOWN, "logbook": SHOWN})
    alice = _result("operator", {"lattice": SHOWN, "logbook": SHOWN})
    name = group_render_name("operator", base, alice)
    assert name == "operator-lattice"
    assert group_render_name("operator", base, alice) == name


def test_tokens_name_hidden_panel_and_access() -> None:
    base = _result("ops", {"a": UNSHOWN, "b": SHOWN, "c": SHOWN})
    group = _result(
        "ops",
        {
            "a": AppChoice(True, True, None),
            "b": AppChoice(True, False, ("alice", "bob")),
            "c": SHOWN,
        },
    )
    name = group_render_name("ops", base, group)
    assert re.fullmatch(r"ops-a-hidden-b-a[0-9a-f]{4}", name), name
    # Equal access sets give equal tokens, whatever the authored order.
    reordered = _result(
        "ops",
        {
            "a": AppChoice(True, True, None),
            "b": AppChoice(True, False, ("bob", "alice")),
            "c": SHOWN,
        },
    )
    assert group_render_name("ops", base, reordered) == name


def test_name_unchanged_when_other_groups_come_and_go() -> None:
    base = _result("operator", {"lattice": UNSHOWN, "orbit": UNSHOWN})
    alice = _result("operator", {"lattice": SHOWN, "orbit": UNSHOWN})
    bob = _result("operator", {"lattice": UNSHOWN, "orbit": SHOWN})
    alone = group_render_name("operator", base, alice)
    # Naming bob's group, before or after, leaves alice's name alone: the
    # function sees only her result and her tier's base.
    group_render_name("operator", base, bob)
    assert group_render_name("operator", base, alice) == alone == "operator-lattice"


def _long_apps() -> dict[str, AppChoice]:
    return {f"application-number-{i}": SHOWN for i in range(3)}


def test_overlong_name_is_exactly_48_characters() -> None:
    apps = _long_apps()
    base = _result("operator", dict.fromkeys(apps, UNSHOWN))
    group = _result("operator", apps)
    name = group_render_name("operator", base, group)
    assert len(name) == GROUP_NAME_MAX == 48
    full = "operator-" + "-".join(sorted(apps))
    assert name[:39] == full[:39]
    assert re.fullmatch(r"-[0-9a-f]{8}", name[39:]), name
    assert group_render_name("operator", base, group) == name


def test_overlong_names_of_different_groups_differ() -> None:
    apps = _long_apps()
    base = _result("operator", {**dict.fromkeys(apps, UNSHOWN), "zz": UNSHOWN})
    one = group_render_name("operator", base, _result("operator", {**apps, "zz": UNSHOWN}))
    two = group_render_name("operator", base, _result("operator", {**apps, "zz": SHOWN}))
    assert one[:39] == two[:39]
    assert one != two


def test_overlong_name_unchanged_when_shared_person_card_joins_tier() -> None:
    apps = _long_apps()
    base = _result("operator", dict.fromkeys(apps, UNSHOWN))
    group = _result("operator", apps)
    before = group_render_name("operator", base, group)
    shared_base = _result(
        "operator", dict.fromkeys(apps, UNSHOWN), audience="shared", shared_cards=("desk",)
    )
    shared_group = _result("operator", apps, audience="shared", shared_cards=("desk",))
    assert group_render_name("operator", shared_base, shared_group) == before


def test_derived_name_colliding_with_tier_is_refused() -> None:
    base = _result("ops", {"lattice": UNSHOWN})
    name = group_render_name("ops", base, _result("ops", {"lattice": SHOWN}))
    assert name == "ops-lattice"
    problem = render_kind_conflict(name, RENDER_KIND_GROUP, tiers={"ops", "ops-lattice"})
    assert problem is not None
    assert "ops-lattice" in problem and "tier" in problem
    assert render_kind_conflict(name, RENDER_KIND_GROUP, tiers={"ops"}) is None


def test_derived_name_colliding_with_shared_card_is_refused() -> None:
    problem = render_kind_conflict("ops-lattice", RENDER_KIND_GROUP, shared={"ops-lattice"})
    assert problem is not None
    assert "shared" in problem


def test_derived_name_colliding_with_worker_image_is_refused() -> None:
    assert render_kind_conflict("ops-x", RENDER_KIND_GROUP, worker_image="ops-x") is not None
    assert render_kind_conflict("ops-x", RENDER_KIND_GROUP, worker_image="ops") is None


def test_alike_groups_of_different_tiers_are_refused() -> None:
    ops = group_render_name("ops", _result("ops", {"a-b": UNSHOWN}), _result("ops", {"a-b": SHOWN}))
    ops_a = group_render_name(
        "ops-a", _result("ops-a", {"b": UNSHOWN}), _result("ops-a", {"b": SHOWN})
    )
    assert ops == ops_a == "ops-a-b"
    problem = render_kind_conflict(ops_a, RENDER_KIND_GROUP, groups={ops})
    assert problem is not None
    assert "another group" in problem


def test_login_file_named_like_a_group_is_refused() -> None:
    assert render_kind_conflict("ops-a-b", RENDER_KIND_TIER, groups={"ops-a-b"}) is not None
    assert render_kind_conflict("ops-a-b", RENDER_KIND_SHARED, groups={"ops-a-b"}) is not None


def test_existing_calls_without_groups_are_unchanged() -> None:
    assert render_kind_conflict("admin", RENDER_KIND_TIER, shared={"logbook"}) is None
    assert render_kind_conflict("logbook", RENDER_KIND_TIER, shared={"logbook"}) is not None
