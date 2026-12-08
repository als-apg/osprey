"""Which roster card a person file binds to, and every reason it is refused (C6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from osprey.cli.build_profile_person_binding import (
    person_access_levels,
    person_binding_errors,
)

_TIERS = ("narrow", "operator", "physicist", "logbook")


def _files(*names: str) -> dict[str, Path]:
    return {name: Path("users") / f"{name}.yml" for name in names}


def _terminals(users: list[Any], **extra: Any) -> dict[str, Any]:
    block: dict[str, Any] = {"enabled": True, "default_tier": "narrow", "users": users}
    block.update(extra)
    return block


def _errors(
    names: tuple[str, ...],
    web_terminals: dict[str, Any],
    *,
    app_renders: tuple[str, ...] = (),
    rendered_roster: tuple[str, ...] = (),
) -> list[str]:
    return person_binding_errors(
        _files(*names),
        web_terminals,
        tier_stems=_TIERS,
        app_renders=app_renders,
        rendered_roster=rendered_roster,
    )


_ROLES = {"roles": {"op": {"tier": "operator"}, "expert": {"tier": "physicist"}}}
_OIDC = {"method": "oidc"}
_CLAIMS = {
    "roles": {"op": {"tier": "operator"}},
    "claims": {"claim": "groups", "map": {"ops": "op"}},
}


# --- binding routes ---------------------------------------------------------


def test_no_person_files_is_accepted() -> None:
    assert _errors((), _terminals(["alice"])) == []


def test_a_pinned_role_binds_the_role_tier() -> None:
    wt = _terminals([{"name": "alice", "role": "expert"}], authorization=_ROLES)
    assert _errors(("alice",), wt) == []
    levels = person_access_levels(_files("alice"), wt, tier_stems=_TIERS, app_renders=())
    assert levels == {"alice": "physicist"}


def test_a_pinned_role_binds_under_sign_in() -> None:
    wt = _terminals([{"name": "alice", "role": "op"}], auth=_OIDC, authorization=_CLAIMS)
    assert _errors(("alice",), wt) == []
    levels = person_access_levels(_files("alice"), wt, tier_stems=_TIERS, app_renders=())
    assert levels == {"alice": "operator"}


def test_a_tier_pin_binds_outside_sign_in() -> None:
    wt = _terminals([{"name": "alice", "tier": "operator"}])
    assert _errors(("alice",), wt) == []
    levels = person_access_levels(_files("alice"), wt, tier_stems=_TIERS, app_renders=())
    assert levels == {"alice": "operator"}


def test_default_tier_binds_outside_sign_in() -> None:
    wt = _terminals(["alice", {"name": "bob"}])
    assert _errors(("alice", "bob"), wt) == []
    levels = person_access_levels(_files("alice", "bob"), wt, tier_stems=_TIERS, app_renders=())
    assert levels == {"alice": "narrow", "bob": "narrow"}


def test_access_levels_leave_out_refused_persons() -> None:
    wt = _terminals(["alice"])
    levels = person_access_levels(_files("alice", "zed"), wt, tier_stems=_TIERS, app_renders=())
    assert levels == {"alice": "narrow"}


# --- refusal classes --------------------------------------------------------


@pytest.mark.parametrize("enabled", [False, None])
def test_any_person_file_is_refused_without_web_terminals(enabled: Any) -> None:
    wt = _terminals(["alice"])
    if enabled is None:
        del wt["enabled"]
    else:
        wt["enabled"] = enabled
    (message,) = _errors(("alice",), wt)
    assert "users/alice.yml" in message
    assert "serves no web terminals" in message


def test_a_missing_web_terminals_block_refuses_person_files() -> None:
    (message,) = person_binding_errors(_files("alice"), None, tier_stems=_TIERS, app_renders=())
    assert "serves no web terminals" in message


def test_a_name_not_on_the_roster_names_the_nearest_and_the_fix() -> None:
    (message,) = _errors(("alcie",), _terminals(["alice", "bob"]))
    assert "users/alcie.yml" in message
    assert "not on the roster" in message
    assert "rename it to `users/alice.yml` or delete it" in message
    assert "osprey users remove" not in message


def test_a_name_still_on_the_rendered_roster_names_users_remove() -> None:
    (message,) = _errors(("carol",), _terminals(["alice"]), rendered_roster=("carol",))
    assert "osprey users remove carol" in message


def test_a_name_with_no_near_roster_name_is_told_to_delete_it() -> None:
    (message,) = _errors(("zzzzzz",), _terminals(["alice"]))
    assert "not on the roster" in message
    assert "delete it" in message
    assert "rename it" not in message


def test_a_shared_login_is_refused() -> None:
    wt = _terminals(["alice"], shared=["logbook"])
    (message,) = _errors(("logbook",), wt)
    assert "users/logbook.yml" in message
    assert "shared login" in message


@pytest.mark.parametrize("access", ["any", ["self", "user:bob"], ["domain:example.org"]])
def test_a_card_others_may_open_is_refused(access: Any) -> None:
    wt = _terminals([{"name": "alice", "access": access}])
    (message,) = _errors(("alice",), wt)
    assert "users/alice.yml" in message
    assert "others may open" in message


@pytest.mark.parametrize("access", ["own", ["self"]])
def test_an_owner_only_card_is_accepted(access: Any) -> None:
    assert _errors(("alice",), _terminals([{"name": "alice", "access": access}])) == []


def test_an_unreadable_access_value_is_refused() -> None:
    (message,) = _errors(("alice",), _terminals([{"name": "alice", "access": 42}]))
    assert "users/alice.yml" in message


@pytest.mark.parametrize("pin", [{}, {"tier": "operator"}])
def test_a_card_whose_tier_sign_in_decides_is_refused(pin: dict[str, Any]) -> None:
    wt = _terminals([{"name": "alice", **pin}], auth=_OIDC, authorization=_CLAIMS)
    (message,) = _errors(("alice",), wt)
    assert "users/alice.yml" in message
    assert "sign-in" in message
    assert "role:" in message


@pytest.mark.parametrize("name", ["Alice", "a.b", "alice-", "_x"])
def test_a_name_that_is_not_a_render_name_is_refused(name: str) -> None:
    (message,) = _errors((name,), _terminals([name]))
    assert f"users/{name}.yml" in message
    assert "render name" in message


@pytest.mark.parametrize(
    ("name", "app_renders", "word"),
    [("operator", (), "tiers/operator.yml"), ("viewer", ("viewer",), "app render")],
)
def test_a_render_name_collision_is_refused(
    name: str, app_renders: tuple[str, ...], word: str
) -> None:
    (message,) = _errors((name,), _terminals([name]), app_renders=app_renders)
    assert f"users/{name}.yml" in message
    assert word in message
    assert f"build/<project>-{name}" in message


def test_an_unresolved_role_is_refused() -> None:
    wt = _terminals([{"name": "alice", "role": "ghost"}], authorization=_ROLES)
    (message,) = _errors(("alice",), wt)
    assert "users/alice.yml" in message
    assert "'ghost'" in message


def test_a_role_and_a_tier_pin_together_are_refused() -> None:
    wt = _terminals([{"name": "alice", "role": "op", "tier": "operator"}], authorization=_ROLES)
    (message,) = _errors(("alice",), wt)
    assert "users/alice.yml" in message
    assert "both tier" in message


def test_an_unparseable_authorization_stanza_is_refused() -> None:
    wt = _terminals(
        [{"name": "alice", "role": "op"}],
        authorization={"roles": {"op": {"tier": "operator"}}, "claims": {"claim": "groups"}},
    )
    (message,) = _errors(("alice",), wt)
    assert "users/alice.yml" in message


def test_a_card_binding_no_tier_is_refused() -> None:
    wt = _terminals(["alice"])
    del wt["default_tier"]
    (message,) = _errors(("alice",), wt)
    assert "users/alice.yml" in message
    assert "no access level" in message


def test_a_bound_render_that_is_not_a_tier_file_is_refused() -> None:
    wt = _terminals([{"name": "alice", "tier": "missing"}])
    (message,) = _errors(("alice",), wt)
    assert "users/alice.yml" in message
    assert "tiers/missing.yml" in message


def test_every_refused_person_is_reported() -> None:
    wt = _terminals(["alice", {"name": "bob", "access": "any"}])
    errors = _errors(("alice", "bob", "zed"), wt)
    assert len(errors) == 2
    assert any("users/bob.yml" in e for e in errors)
    assert any("users/zed.yml" in e for e in errors)
