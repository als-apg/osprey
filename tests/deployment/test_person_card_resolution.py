"""A person with their own settings file runs their own render, keyed by their access level.

The rendered catalog lists ``modules.web_terminals.renders.<p>`` with ``kind:
person`` for every person file the build accepts. Their card keeps ``render``
= the access level (principals, ``self``, ``tier:`` members, grants and
``login_tiers`` all read it) and adds ``own_render``: the project, mounts,
seed flag and image come from the person's own entry. Every reader that groups
cards into image, build or verify units keys on ``own_render or render``, so a
person listed before their neighbour never lends the neighbour their image.
"""

from __future__ import annotations

import copy
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.deployment.web_terminals import roster
from osprey.deployment.web_terminals.login_tiers import build_login_tiers
from osprey.deployment.web_terminals.render_images import _referenced_renders, verify_renders
from osprey.deployment.web_terminals.render_naming import (
    RENDER_KIND_PERSON,
    RENDER_KIND_TIER,
)
from osprey.deployment.web_terminals.roster import (
    expand_login_principals,
    expand_tier_principals,
    resolve_cards,
    served_render_names,
    served_renders,
)
from osprey_connectors.workspace import BUILD_DIR_NAME
from tests._builds import run_build
from tests._renders import tier_render

PROJECT = "facility"
LEVEL = "readonly"
REGISTRY = {"url": "reg.example"}
MOUNTS = ["/data/shared:/data/shared:ro"]


def _person(name: str, tier: str = LEVEL, **knobs: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "kind": RENDER_KIND_PERSON,
        "project": f"{PROJECT}-{name}",
        "project_path": f"build/{PROJECT}-{name}",
        "tier": tier,
    }
    entry.update(knobs)
    return entry


def _subtree(**extra: Any) -> dict[str, Any]:
    """alice (with a person file) listed before bob, both on the default tier."""
    subtree: dict[str, Any] = {
        "enabled": True,
        "users": [
            {"name": "alice", "index": 0, "tier": LEVEL, "oidc_subject": "alice-sub"},
            {"name": "bob", "index": 1, "tier": LEVEL, "oidc_subject": "bob-sub"},
            {"name": "carol", "index": 2, "tier": "admin", "oidc_subject": "carol-sub"},
        ],
        "default_tier": LEVEL,
        "image_source": "local",
        "renders": {
            LEVEL: tier_render(
                LEVEL,
                f"{PROJECT}-{LEVEL}",
                project_path=f"build/{PROJECT}-{LEVEL}",
                extra_mounts=list(MOUNTS),
                seed_base=False,
            ),
            "admin": tier_render(
                "admin", f"{PROJECT}-admin", project_path=f"build/{PROJECT}-admin"
            ),
            "alice": _person("alice", extra_mounts=list(MOUNTS), seed_base=False),
        },
    }
    subtree.update(extra)
    return subtree


def _config(subtree: dict[str, Any]) -> dict[str, Any]:
    return {
        "project_name": PROJECT,
        "registry": dict(REGISTRY),
        "modules": {"web_terminals": subtree},
    }


def _card(cards: list[dict[str, Any]], name: str) -> dict[str, Any]:
    (card,) = [card for card in cards if card["name"] == name]
    return card


# --- the served set --------------------------------------------------------


def test_served_set_adds_every_person_render_after_the_tier_sources() -> None:
    # Act
    served = served_render_names(_subtree(), None)

    # Assert
    assert served == {LEVEL: RENDER_KIND_TIER, "admin": RENDER_KIND_TIER, "alice": "person"}
    assert list(served)[-1] == "alice"


def test_authored_view_without_a_projection_lists_no_person() -> None:
    # Arrange
    subtree = _subtree()
    del subtree["renders"]

    # Act / Assert
    assert served_render_names(subtree, None) == {
        LEVEL: RENDER_KIND_TIER,
        "admin": RENDER_KIND_TIER,
    }


def test_served_renders_joins_the_person_entry() -> None:
    # Act
    served = served_renders(_config(_subtree()), strict=True)

    # Assert
    alice = served["alice"]
    assert alice is not None
    assert alice.kind == RENDER_KIND_PERSON
    assert alice.project == f"{PROJECT}-alice"
    assert alice.project_path == f"build/{PROJECT}-alice"


# --- card resolution -------------------------------------------------------


def test_person_card_runs_own_render_locally_and_keeps_access_level() -> None:
    # Act
    cards = resolve_cards(_subtree(), REGISTRY, strict=True)

    # Assert
    alice = _card(cards, "alice")
    assert alice["render"] == LEVEL
    assert alice["own_render"] == "alice"
    assert alice["image"] == f"{PROJECT}-alice:local"
    assert alice["project"] == f"{PROJECT}-alice"
    assert alice["container_project_dir"] == f"/app/{PROJECT}-alice"
    # Knobs inherited from the access level through the person's entry.
    assert alice["extra_mounts"] == MOUNTS
    assert alice["seed_base"] is False


def test_neighbour_on_the_same_level_is_unchanged() -> None:
    # Arrange
    without_person = _subtree()
    del without_person["renders"]["alice"]

    # Act
    cards = resolve_cards(_subtree(), REGISTRY, strict=True)
    before = resolve_cards(without_person, REGISTRY, strict=True)

    # Assert
    assert _card(cards, "bob") == _card(before, "bob")
    assert "own_render" not in _card(cards, "bob")
    assert _card(cards, "bob")["image"] == f"{PROJECT}-{LEVEL}:local"
    assert "own_render" not in _card(before, "alice")


@pytest.mark.parametrize("level", [LEVEL, "admin"])
def test_person_image_in_registry_mode_is_named_by_the_person(level: str) -> None:
    # Arrange: alice on the default tier, then on a non-default tier.
    subtree = _subtree(image_source="registry", image_tag="1.2")
    subtree["users"][0]["tier"] = level
    subtree["renders"]["alice"]["tier"] = level

    # Act
    cards = resolve_cards(subtree, REGISTRY, strict=True)

    # Assert: never the default tier's un-suffixed image.
    alice = _card(cards, "alice")
    assert alice["image"] == "reg.example/web-terminal-alice:1.2"
    assert alice["render"] == level
    assert _card(cards, "bob")["image"] == "reg.example/web-terminal:1.2"
    assert _card(cards, "carol")["image"] == "reg.example/web-terminal-admin:1.2"


def test_person_entry_built_for_another_level_is_refused_strict_and_ignored_lenient() -> None:
    # Arrange: the roster moved alice to admin after the build.
    subtree = _subtree()
    subtree["users"][0]["tier"] = "admin"

    # Act / Assert
    with pytest.raises(ValueError, match="osprey build"):
        resolve_cards(subtree, REGISTRY, strict=True)
    alice = _card(resolve_cards(subtree, REGISTRY, strict=False), "alice")
    assert alice["render"] == "admin"
    assert "own_render" not in alice
    assert alice["image"] == f"{PROJECT}-admin:local"


# --- image / build / verify units ------------------------------------------


@pytest.mark.parametrize("image_source", ["local", "registry"])
def test_one_unit_per_access_level_and_one_per_person(image_source: str) -> None:
    # Arrange: alice (person file) is listed before bob on the same level.
    subtree = _subtree(image_source=image_source)
    config = _config(subtree)
    cards = resolve_cards(subtree, REGISTRY, strict=True)

    # Act
    units = _referenced_renders(config, cards)

    # Assert
    by_render = {unit["render"]: unit for unit in units}
    assert len(units) == len(by_render) == 3
    assert by_render[LEVEL]["image"] == _card(cards, "bob")["image"]
    assert by_render[LEVEL]["build_profile"] == f"tiers/{LEVEL}.yml"
    assert by_render["alice"]["image"] == _card(cards, "alice")["image"]
    assert by_render["alice"]["project"] == f"{PROJECT}-alice"
    assert by_render["alice"]["project_path"] == f"build/{PROJECT}-alice"
    assert by_render["alice"]["build_profile"] == "users/alice.yml"
    assert len({unit["image"] for unit in units}) == 3


def test_verify_refuses_an_unbuilt_person_render_with_a_build_remedy(tmp_path: Path) -> None:
    # Arrange: the person file is there, its render is not.
    subtree = _subtree()
    for name in (LEVEL, "admin", "alice"):
        subtree["renders"][name]["project_path"] = str(tmp_path / f"{PROJECT}-{name}")
    (tmp_path / "users").mkdir()
    (tmp_path / "users" / "alice.yml").write_text("skills: []\n", encoding="utf-8")
    config = _config(subtree)
    cards = resolve_cards(subtree, REGISTRY, strict=True)
    units = _referenced_renders(config, cards)
    # Only alice's directory is missing.
    for unit in units:
        if unit["render"] != "alice":
            Path(unit["project_path"]).mkdir()

    monkey = pytest.MonkeyPatch()
    monkey.setattr(
        "osprey.deployment.web_terminals.render_images._check_existing_render",
        lambda *args, **kwargs: None,
    )
    try:
        # Act / Assert
        with pytest.raises(ValueError) as caught:
            verify_renders(config, cards, tmp_path)
    finally:
        monkey.undo()
    message = str(caught.value)
    assert "person 'alice'" in message
    assert "users/alice.yml" in message
    assert "osprey build" in message
    assert "tiers/" not in message


# --- principals ------------------------------------------------------------


def test_tier_member_and_self_still_admit_the_person() -> None:
    # Arrange
    cards = resolve_cards(_subtree(), REGISTRY, strict=True)

    # Act
    tier_members = expand_tier_principals(frozenset({f"tier:{LEVEL}"}), cards)
    self_members = expand_login_principals(
        frozenset({"self"}), cards, login=LEVEL, method="password"
    )

    # Assert
    assert tier_members == frozenset({"user:alice-sub", "user:bob-sub"})
    assert {"user:alice", "user:bob"} <= self_members
    assert "user:carol" not in self_members


# --- a real build: grants and login_tiers ----------------------------------

FIXTURE = Path(__file__).parents[1] / "cli" / "fixtures" / "person_layer"
BUILT_PROJECT = "pl"


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The two-person fixture built for real, alice (listed first) with a person file."""
    repo = tmp_path_factory.mktemp("person-card") / BUILT_PROJECT
    shutil.copytree(FIXTURE, repo)
    (repo / "users").mkdir()
    (repo / "users" / "alice.yml").write_text("skills: []\nconfig: {}\n", encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OSPREY_CANOPY_PAYLOAD_CHECK", "0")
        result = run_build(repo)
    assert result.exit_code == 0, result.output
    return repo


def _built_config(repo: Path) -> dict[str, Any]:
    return yaml.safe_load((repo / BUILD_DIR_NAME / "config.yml").read_text(encoding="utf-8"))


def _membership(result: Any, name: str) -> Any:
    """What a grant predicate's answer says about *name*, whatever its shape."""
    if isinstance(result, set | frozenset):
        return name in result
    if all(isinstance(value, set | frozenset) for value in result.values()):
        return {lane: name in members for lane, members in result.items()}
    return result.get(name)


GRANT_PREDICATES = [
    lambda c, r: roster.renders_needing_dispatcher_token(c, r),
    lambda c, r: roster.renders_declaring_bluesky_panel(c, r),
    lambda c, r: roster.renders_needing_ariel_password(c, r),
    lambda c, r: roster.renders_needing_facility_bundle(c, r),
    lambda c, r: roster.renders_needing_ariel_mirror(c, r),
    lambda c, r: roster.renders_needing_phoebus_handles(c, r),
    lambda c, r: roster.renders_needing_launch_token_by_lane(c, r),
    lambda c, r: roster.renders_needing_graphdb_password(c, r),
    lambda c, r: roster.renders_needing_archiver_credentials(c, r),
    lambda c, r: roster.renders_needing_archiver_ca_bundles(c, r),
    lambda c, r: roster.renders_needing_channel_directory_credentials(c, r),
    lambda c, r: roster.renders_needing_channel_directory_ca_bundles(c, r),
    lambda c, r: roster.renders_with_open_shell(c, r),
    lambda c, r: roster._renders_whose_config(c, r, lambda _config: True),
]


@pytest.mark.slow
def test_built_person_card_and_units(built: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: a start reads project_path against the repo it runs in.
    monkeypatch.chdir(built)
    config = _built_config(built)
    web_terminals = config["modules"]["web_terminals"]

    # Act
    cards = resolve_cards(web_terminals, {}, strict=True)
    units = _referenced_renders(config, cards)

    # Assert
    alice, bob = _card(cards, "alice"), _card(cards, "bob")
    assert alice["render"] == bob["render"] == LEVEL
    assert alice["own_render"] == "alice"
    assert alice["image"] == f"{BUILT_PROJECT}-alice:local"
    assert bob["image"] == f"{BUILT_PROJECT}-{LEVEL}:local"
    assert sorted(unit["render"] for unit in units) == ["alice", LEVEL]
    verify_renders(config, cards, built)


@pytest.mark.slow
@pytest.mark.parametrize("predicate", GRANT_PREDICATES)
def test_every_grant_answers_for_the_person_as_for_their_level(built: Path, predicate) -> None:
    # Act
    result = predicate(_built_config(built), built)

    # Assert
    assert _membership(result, "alice") == _membership(result, LEVEL)


@pytest.mark.slow
def test_grant_walk_reads_the_person_render(built: Path) -> None:
    walked = roster._renders_whose_config(_built_config(built), built, lambda _config: True)
    assert {"alice", LEVEL} <= walked


@pytest.mark.slow
def test_login_tiers_word_is_the_access_levels(built: Path) -> None:
    # Arrange: the person's own render says something else entirely.
    config = _built_config(built)
    before = build_login_tiers(config, built, layer_root=None)
    alice_config = built / BUILD_DIR_NAME / f"{BUILT_PROJECT}-alice" / "config.yml"
    document = yaml.safe_load(alice_config.read_text(encoding="utf-8"))
    original = copy.deepcopy(document)
    document.setdefault("control_system", {})["writes"] = "allowed"
    alice_config.write_text(yaml.safe_dump(document), encoding="utf-8")
    try:
        # Act
        after = build_login_tiers(config, built, layer_root=None)
    finally:
        alice_config.write_text(yaml.safe_dump(original), encoding="utf-8")

    # Assert
    assert after == before
    assert after.get("alice") == after.get("bob")
