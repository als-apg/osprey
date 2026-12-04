"""The build's ``deployment.request_standing`` map (D5) and the grants the record mints from it.

Pins who is a person and who receives requests: the demo roster (carol
receives; alice and bob are persons only; the shared logins are neither), a
roster that restricts no door, a login whose tier is decided at sign-in, a
shared card, a roster with no login wall, and that the record service's grants
equal what the build wrote.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.agent_record import identities as ids
from osprey.deployment.web_terminals.request_standing import (
    request_standing_from_privileges,
    stage_request_standing,
)
from osprey.deployment.web_terminals.roster import (
    ALL_PRIVILEGES,
    SETUP_PATCH_TOOL,
    tier_privileges,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PRESETS = _REPO_ROOT / "src" / "osprey" / "profiles" / "presets"

PERSON_ONLY = {"person": True, "request_receiver": False}
RECEIVER = {"person": True, "request_receiver": True}
NEITHER = {"person": False, "request_receiver": False}

#: The three doors held shut, as a deployment's own render floors them.
FLOORED = {
    "claude_code": {"permissions": {"deny": [SETUP_PATCH_TOOL]}},
    "web": {"config_panel": {"enabled": False}, "scaffold_gallery": {"write_enabled": False}},
}
#: A tier that lifts every door back.
LIFTED = {
    "claude_code": {"permissions": {"deny": []}},
    "web": {"config_panel": {"enabled": True}, "scaffold_gallery": {"write_enabled": True}},
}


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# -- the demo roster ------------------------------------------------------------------


def _demo() -> tuple[dict[str, Any], dict[str, tuple[str, ...]]]:
    """The demo preset's root config and each tier's privileges, layered as a build does."""
    preset = _load(_PRESETS / "demo.yml")["config"]
    root = dict(preset)
    root["modules"] = {"web_terminals": preset["modules.web_terminals"]}
    privileges = {
        tier.stem: tier_privileges(preset, _load(tier).get("config") or {})
        for tier in sorted((_PRESETS / "tiers").glob("*.yml"))
    }
    return root, privileges


def test_demo_roster_carol_receives_alice_and_bob_are_persons_only():
    root, privileges = _demo()
    # The demo floors every door and only its admin tier lifts them.
    assert tier_privileges(root) == ()
    assert privileges["admin"] == ALL_PRIVILEGES
    assert privileges["readonly"] == privileges["readwrite"] == ()

    standing = request_standing_from_privileges(root, privileges)

    assert standing["carol"] == RECEIVER
    assert standing["alice"] == PERSON_ONLY
    assert standing["bob"] == PERSON_ONLY
    for shared in ("logbook", "knowledge", "channel-finder"):
        assert standing[shared] == NEITHER


# -- small rosters ---------------------------------------------------------------------


def _config(
    users: list[Any],
    *,
    auth: dict[str, Any] | None = None,
    authorization: dict[str, Any] | None = None,
    floored: bool = True,
) -> dict[str, Any]:
    web_terminals: dict[str, Any] = {
        "enabled": True,
        "default_tier": "readonly",
        "users": [
            dict(user, index=i) if isinstance(user, dict) else user for i, user in enumerate(users)
        ],
        "auth": auth if auth is not None else {"method": "password"},
        "renders": {
            tier: {"kind": "tier", "project": f"proj-{tier}", "project_path": f"build/proj-{tier}"}
            for tier in ("readonly", "admin")
        },
    }
    if authorization is not None:
        web_terminals["authorization"] = authorization
    config: dict[str, Any] = {"modules": {"web_terminals": web_terminals}}
    if floored:
        config.update(FLOORED)
    return config


SPLIT = {"readonly": (), "admin": ALL_PRIVILEGES}


def test_a_roster_that_restricts_no_door_makes_every_person_a_receiver():
    config = _config(
        [{"name": "ann", "tier": "readonly"}, {"name": "ben", "tier": "admin"}, "cal"],
        floored=False,
    )
    assert set(tier_privileges(config)) == set(ALL_PRIVILEGES)
    every_door = {"readonly": ALL_PRIVILEGES, "admin": ALL_PRIVILEGES}

    assert request_standing_from_privileges(config, every_door) == {
        "ann": RECEIVER,
        "ben": RECEIVER,
        "cal": RECEIVER,
    }
    # With no render readable at all, an unrestricted deployment still has
    # nobody whose editing was taken away.
    assert request_standing_from_privileges(config, {}) == {
        "ann": RECEIVER,
        "ben": RECEIVER,
        "cal": RECEIVER,
    }


def test_a_tier_that_floors_every_door_is_no_receiver_even_unrestricted():
    config = _config([{"name": "ann", "tier": "readonly"}], floored=False)
    assert request_standing_from_privileges(config, {"readonly": ()}) == {"ann": PERSON_ONLY}


def test_an_unreadable_render_in_a_restricted_deployment_is_no_receiver():
    config = _config([{"name": "ann", "tier": "admin"}])
    assert request_standing_from_privileges(config, {}) == {"ann": PERSON_ONLY}


def test_a_login_whose_tier_is_decided_at_sign_in_is_a_person_and_no_receiver():
    authorization = {
        "roles": {"viewer": {"tier": "readonly"}, "editor": {"tier": "admin"}},
        "claims": {"claim": "groups", "map": {"eds": "editor", "views": "viewer"}},
    }
    config = _config(
        [{"name": "ann", "tier": "admin"}, {"name": "ben", "role": "editor"}],
        auth={"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}},
        authorization=authorization,
    )
    standing = request_standing_from_privileges(config, SPLIT)
    # ann's tier is the group claim's at sign-in, whatever her pin says.
    assert standing["ann"] == PERSON_ONLY
    # ben's role binds the admin tier at build time.
    assert standing["ben"] == RECEIVER


@pytest.mark.parametrize("access", ["any", ["self", "user:ben"]])
def test_a_shared_card_is_neither_person_nor_receiver(access):
    config = _config([{"name": "desk", "tier": "admin", "access": access}, "ben"])
    standing = request_standing_from_privileges(config, SPLIT)
    assert standing["desk"] == NEITHER
    assert standing["ben"] == PERSON_ONLY


@pytest.mark.parametrize("method", ["none", "token"])
def test_without_a_login_wall_nobody_is_a_person(method):
    config = _config([{"name": "ann", "tier": "admin"}], auth={"method": method})
    assert request_standing_from_privileges(config, SPLIT) == {"ann": NEITHER}


def test_no_web_terminals_no_standing():
    assert request_standing_from_privileges({}, SPLIT) == {}
    config = _config(["ann"])
    config["modules"]["web_terminals"]["enabled"] = False
    assert request_standing_from_privileges(config, SPLIT) == {}


def _no_default_tier(users: list[Any], *, gallery_open: bool) -> dict[str, Any]:
    config = _config(users)
    del config["modules"]["web_terminals"]["default_tier"]
    if gallery_open:
        config["web"] = dict(config["web"], scaffold_gallery={"write_enabled": True})
    return config


@pytest.mark.parametrize(("gallery_open", "expected"), [(True, RECEIVER), (False, PERSON_ONLY)])
def test_a_person_with_no_tier_receives_where_the_root_render_opens_a_door(gallery_open, expected):
    config = _no_default_tier(["ann"], gallery_open=gallery_open)
    # One door open is a door, as it is for a named tier; not every door.
    assert len(tier_privileges(config)) == (1 if gallery_open else 0)
    assert request_standing_from_privileges(config, SPLIT) == {"ann": expected}


def test_the_first_card_of_a_login_decides():
    config = _config([{"name": "ann", "tier": "admin"}, {"name": "ann", "tier": "readonly"}])
    assert request_standing_from_privileges(config, SPLIT) == {"ann": RECEIVER}


def test_a_role_nobody_declared_binds_no_receiver():
    config = _config(
        [{"name": "ann", "role": "ghost"}],
        authorization={"roles": {"editor": {"tier": "admin"}}},
    )
    assert request_standing_from_privileges(config, SPLIT) == {"ann": PERSON_ONLY}


def test_single_sign_on_without_a_claim_leaves_the_pin_deciding():
    config = _config(
        [{"name": "ann", "tier": "admin"}, {"name": "ben", "tier": "readonly"}],
        auth={"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}},
    )
    assert request_standing_from_privileges(config, SPLIT) == {
        "ann": RECEIVER,
        "ben": PERSON_ONLY,
    }


# -- the build writes it; the record reads it --------------------------------------------


def _stage(layer_root: Path, renders: dict[str, dict[str, Any]]) -> None:
    for tier, document in renders.items():
        target = layer_root / f"proj-{tier}"
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.yml").write_text(yaml.safe_dump(document), encoding="utf-8")


def _built(tmp_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, bool]]]:
    """A restricted roster built from staged renders, stamped and re-read from disk."""
    layer_root = tmp_path / "stage"
    _stage(layer_root, {"readonly": FLOORED, "admin": LIFTED})
    config = _config(
        [
            {"name": "ann", "tier": "readonly"},
            {"name": "ben", "tier": "admin"},
            {"name": "desk", "tier": "admin", "access": "any"},
        ]
    )
    written = tmp_path / "config.yml"
    written.write_text(yaml.safe_dump(config), encoding="utf-8")
    standing = stage_request_standing(
        config, tmp_path, layer_root=layer_root, config_files=[written]
    )
    return _load(written), standing


def test_the_fixture_renders_hold_what_they_say():
    assert tier_privileges(FLOORED) == ()
    assert tier_privileges(LIFTED) == ALL_PRIVILEGES


def test_the_build_reads_the_staged_renders(tmp_path):
    _, standing = _built(tmp_path)
    assert standing == {"ann": PERSON_ONLY, "ben": RECEIVER, "desk": NEITHER}


def test_the_record_services_grants_equal_what_the_build_wrote(tmp_path):
    from osprey.agent_record.service import _settings

    loaded, standing = _built(tmp_path)
    grants = _settings(loaded, {}).grants
    terminal = {
        grant.login: {"person": grant.person, "request_receiver": grant.request_receiver}
        for grant in grants.values()
        if grant.source_class == "terminal"
    }
    assert terminal == standing
    assert terminal == loaded["deployment"]["request_standing"]
    # Nobody else carries a standing.
    for grant in grants.values():
        if grant.source_class != "terminal":
            assert (grant.person, grant.request_receiver) == (False, False)
    assert ids.credential_table(loaded) == grants


# -- the real build -------------------------------------------------------------------


@pytest.fixture(scope="module")
def exemplar_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The demo exemplar, built once by ``osprey build``."""
    from tests.cli._lifecycle_build import invoke_build
    from tests.fixtures.lifecycle_repo import build_exemplar_repo, preserved_environ

    outside = tmp_path_factory.mktemp("request-standing")
    repo = build_exemplar_repo(outside / "deployments" / "als-exemplar")
    with pytest.MonkeyPatch.context() as patch, preserved_environ():
        patch.chdir(outside)
        result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    return repo


def _built_configs(repo: Path) -> dict[str, dict[str, Any]]:
    from osprey.utils.workspace import IMAGE_DIR_NAME
    from osprey_connectors.workspace import BUILD_DIR_NAME

    build = repo / BUILD_DIR_NAME
    return {
        "host": _load(build / "config.yml"),
        "image": _load(build / IMAGE_DIR_NAME / repo.name / BUILD_DIR_NAME / "config.yml"),
    }


def test_the_build_writes_the_standing_into_both_configs_the_record_loads(exemplar_build):
    for where, config in _built_configs(exemplar_build).items():
        standing = config["deployment"]["request_standing"]
        assert standing["carol"] == RECEIVER, where
        assert standing["alice"] == PERSON_ONLY, where
        assert standing["bob"] == PERSON_ONLY, where


def test_the_record_service_over_the_built_config_grants_what_the_build_wrote(exemplar_build):
    from osprey.agent_record.service import _settings

    config = _built_configs(exemplar_build)["image"]
    grants = _settings(config, {}).grants
    assert (grants["carol"].person, grants["carol"].request_receiver) == (True, True)
    for login in ("alice", "bob"):
        assert (grants[login].person, grants[login].request_receiver) == (True, False)
    terminal = {
        grant.login: {"person": grant.person, "request_receiver": grant.request_receiver}
        for grant in grants.values()
        if grant.source_class == "terminal"
    }
    assert terminal == config["deployment"]["request_standing"]
