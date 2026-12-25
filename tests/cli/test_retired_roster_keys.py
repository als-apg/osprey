"""The retired roster spellings are refused at the single profile parse point.

``persona`` / ``default_persona`` / ``authorization.roles.<r>.persona`` and the
``personas:`` catalog are refused in every config spelling (dotted, partly
nested, nested), naming the file and ``osprey init --revalidate``; a document
carrying both spellings of one key is refused naming both.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile import resolve_build_profile
from osprey.cli.build_profile_deploy import parse_deploy_block
from osprey.cli.build_profile_document import (
    RETIRED_CATALOG_KEY,
    RETIRED_DEFAULT_TIER_KEY,
    RETIRED_TIER_KEY,
    _parse_profile_document,
    _read_profile_document,
    refuse_retired_roster_keys,
)
from osprey.cli.build_profile_emit import emit_standalone_profile_yaml, emits_layer_profiles
from osprey.cli.build_profile_model import BuildProfile
from osprey.cli.profile_card import format_profile_card
from osprey.deployment.web_terminals.roster import (
    UnresolvedRoleError,
    effective_tier,
    resolve_authorization_roles,
    resolve_cards,
)
from osprey.utils.config_writer import config_update_fields
from osprey.utils.workspace import TIERS_DIRNAME
from osprey_connectors.errors import BuildProfileError
from tests._renders import tier_render

_REMEDY = "Run `osprey init --revalidate`"


def _parse(text: str, source: str = "profile.yml"):
    return _parse_profile_document(textwrap.dedent(text), source)


OLD = """\
name: demo
config:
  modules.web_terminals:
    enabled: true
    default_persona: readonly
    users:
      - name: alice
        index: 0
        persona: readonly
      - name: bob
        index: 1
        persona: readwrite
      - carol
    authorization:
      roles:
        operator: {persona: readwrite}
        viewer: {persona: readonly}
    personas:
      readonly:
        build_profile: personas/readonly.yml
      readwrite:
        build_profile: personas/readwrite.yml
"""

NEW = """\
name: demo
config:
  modules.web_terminals:
    enabled: true
    default_tier: readonly
    users:
      - name: alice
        index: 0
        tier: readonly
      - name: bob
        index: 1
        tier: readwrite
      - carol
    authorization:
      roles:
        operator: {tier: readwrite}
        viewer: {tier: readonly}
"""


# ── refusal ──────────────────────────────────────────────────────────────────


def test_the_old_spelled_profile_is_refused_naming_the_file_and_the_fix():
    with pytest.raises(BuildProfileError) as refused:
        _parse(OLD, source="p.yml")
    message = str(refused.value)
    assert "p.yml" in message
    assert message.rstrip(".").endswith(_REMEDY + " to rewrite it")


def test_new_spelling_parses():
    assert _parse(NEW)["config"]["modules.web_terminals"]["default_tier"] == "readonly"


def test_document_without_config_is_untouched():
    raw = {"name": "x", "persona": "kept"}
    refuse_retired_roster_keys(raw, "f.yml")


def test_top_level_persona_outside_config_is_not_a_roster_key():
    raw = {"name": "x", "config": {"persona": "unrelated", "web.persona": 1}}
    refuse_retired_roster_keys(raw, "f.yml")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            {"modules.web_terminals.default_persona": "ro"},
            {"modules.web_terminals.default_tier": "ro"},
        ),
        (
            {"modules": {"web_terminals": {"default_persona": "ro"}}},
            {"modules": {"web_terminals": {"default_tier": "ro"}}},
        ),
        (
            {"modules": {"web_terminals.default_persona": "ro"}},
            {"modules": {"web_terminals.default_tier": "ro"}},
        ),
        (
            {"modules.web_terminals.users": [{"name": "a", "persona": "ro"}]},
            {"modules.web_terminals.users": [{"name": "a", "tier": "ro"}]},
        ),
        (
            {"modules": {"web_terminals": {"users": [{"name": "a", "persona": "ro"}]}}},
            {"modules": {"web_terminals": {"users": [{"name": "a", "tier": "ro"}]}}},
        ),
        (
            {"modules.web_terminals.authorization.roles.op.persona": "rw"},
            {"modules.web_terminals.authorization.roles.op.tier": "rw"},
        ),
        (
            {"modules.web_terminals.authorization.roles": {"op": {"persona": "rw"}}},
            {"modules.web_terminals.authorization.roles": {"op": {"tier": "rw"}}},
        ),
        (
            {"modules.web_terminals.authorization": {"roles.op.persona": "rw"}},
            {"modules.web_terminals.authorization": {"roles.op.tier": "rw"}},
        ),
        (
            {"modules": {"web_terminals": {"authorization": {"roles": {"op": {"persona": "rw"}}}}}},
            {"modules": {"web_terminals": {"authorization": {"roles": {"op": {"tier": "rw"}}}}}},
        ),
        (
            {"modules.web_terminals.personas": {"ro": {"build_profile": "personas/ro.yml"}}},
            {},
        ),
        (
            {"modules.web_terminals.personas.ro.build_profile": "personas/ro.yml"},
            {},
        ),
        (
            {"modules": {"web_terminals": {"enabled": True, "personas": {"ro": None}}}},
            {"modules": {"web_terminals": {"enabled": True}}},
        ),
    ],
    ids=[
        "default-dotted",
        "default-nested",
        "default-partly-dotted",
        "users-dotted",
        "users-nested",
        "role-leaf-dotted",
        "role-block",
        "role-dotted-inside-block",
        "role-nested",
        "catalog-dotted",
        "catalog-leaf-dotted",
        "catalog-nested",
    ],
)
def test_every_config_spelling_is_refused_and_its_successor_is_not(old, new):
    with pytest.raises(BuildProfileError, match=re.escape(_REMEDY)):
        refuse_retired_roster_keys({"name": "x", "config": old}, "f.yml")
    raw = {"name": "x", "config": new}
    refuse_retired_roster_keys(raw, "f.yml")
    assert raw == {"name": "x", "config": new}


def test_wrong_shapes_are_left_for_the_schema():
    config = {
        "modules.web_terminals": {
            "users": "not-a-list",
            "authorization": {"roles": ["op"]},
        }
    }
    refuse_retired_roster_keys({"config": config}, "f.yml")


def test_user_entry_persona_in_bare_string_list_is_ignored():
    raw = {"config": {"modules.web_terminals.users": ["alice", "bob"]}}
    refuse_retired_roster_keys(raw, "f.yml")


# ── mixed spellings ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("config", "old", "new"),
    [
        (
            {"modules.web_terminals": {"default_persona": "ro", "default_tier": "ro"}},
            "default_persona",
            "default_tier",
        ),
        (
            {
                "modules.web_terminals.default_persona": "ro",
                "modules": {"web_terminals": {"default_tier": "ro"}},
            },
            "default_persona",
            "default_tier",
        ),
        (
            {
                "modules.web_terminals.users": [
                    {"name": "a", "persona": "ro"},
                    {"name": "b", "tier": "rw"},
                ]
            },
            "users[].persona",
            "users[].tier",
        ),
        (
            {"modules.web_terminals.users": [{"name": "a", "persona": "ro", "tier": "ro"}]},
            "users[].persona",
            "users[].tier",
        ),
        (
            {
                "modules.web_terminals.authorization.roles": {
                    "op": {"persona": "rw"},
                    "viewer": {"tier": "ro"},
                }
            },
            "roles.<role>.persona",
            "roles.<role>.tier",
        ),
    ],
    ids=["default", "default-across-spellings", "users", "users-one-entry", "roles"],
)
def test_document_with_both_spellings_is_refused_naming_both(config, old, new):
    with pytest.raises(BuildProfileError) as excinfo:
        refuse_retired_roster_keys({"config": config}, "mixed.yml")
    message = str(excinfo.value)
    assert "mixed.yml" in message
    assert old in message
    assert new in message


def test_a_catalog_beside_renders_is_the_plain_retired_refusal():
    """``renders`` is a current key, not a second spelling of the catalog.

    The catalog is retired on its own, and revalidate moves it into
    ``tiers/``, so the refusal promises that rewrite.
    """
    config = {
        "modules.web_terminals.personas": {"ro": {"build_profile": "personas/ro.yml"}},
        "modules.web_terminals.renders": {"ro": {"kind": "tier"}},
    }
    with pytest.raises(BuildProfileError) as excinfo:
        refuse_retired_roster_keys({"config": config}, "mixed.yml")
    message = str(excinfo.value)
    assert message.startswith("mixed.yml: `modules.web_terminals.personas` is retired")
    assert "`tiers/<name>.yml`" in message
    assert "Run `osprey init --revalidate` to rewrite it." in message


def test_refusal_reaches_through_the_parse_point():
    with pytest.raises(BuildProfileError, match="default_persona"):
        _parse(
            """\
            config:
              modules.web_terminals.default_persona: ro
              modules.web_terminals.default_tier: ro
            """
        )


# ── file reads ───────────────────────────────────────────────────────────────


def test_file_reads_are_refused_naming_the_path(tmp_path: Path):
    path = tmp_path / "profile.yml"
    path.write_text(OLD, encoding="utf-8")
    with pytest.raises(BuildProfileError, match=re.escape(str(path))):
        _read_profile_document(path)


def test_a_final_release_is_not_below_the_vocabulary_floor():
    """A final release tagged below the floor would refuse its own renders.

    Every render is stamped with its release; once that install is upgraded,
    ``check_drift`` refuses any stamp below the floor as "before the login vocabulary".
    The release that carries the vocabulary must therefore be numbered at or
    above the floor — this guard fails the tag that is not.
    """
    from packaging.version import Version

    from osprey.cli.build_profile_load import _PROFILE_SCHEMA_MIN_OSPREY
    from osprey.version import get_release_version, is_prerelease, is_release

    release = get_release_version()
    if not is_release() or is_prerelease(release):
        pytest.skip("only a tagged final release is bound by the floor")
    assert Version(release) >= Version(_PROFILE_SCHEMA_MIN_OSPREY)


# ---------------------------------------------------------------------------
# The retired words never leave the parse point
# ---------------------------------------------------------------------------
#
# Past the refusal above, nothing the framework emits or renders spells a
# retired roster word: the deploy block sends each to its real home, and no
# emitted preset or rendered config carries one.


def _deploy_refusal(**overrides: Any) -> str:
    """The deploy-block refusal for a minimal valid block plus *overrides*."""
    deploy = {
        "ci": "gitlab",
        "registry": {
            "url": "git.example.org:5050/physics/production/facility-profiles",
            "token_env_var": "FACILITY_REGISTRY_TOKEN",
        },
        **overrides,
    }
    with pytest.raises(BuildProfileError) as excinfo:
        parse_deploy_block({"name": "Facility", "deploy": deploy})
    return str(excinfo.value)


@pytest.mark.parametrize(
    ("key", "value", "expected_home"),
    [
        (RETIRED_CATALOG_KEY, {"analysis": {}}, "one file per tier in `tiers/`"),
        (RETIRED_DEFAULT_TIER_KEY, "assistant", "modules.web_terminals.default_tier"),
    ],
)
def test_the_deploy_block_sends_a_retired_roster_key_to_its_real_home(
    key: str, value: Any, expected_home: str
) -> None:
    message = _deploy_refusal(**{key: value})

    assert f"'{key}' is not a deploy key" in message
    assert expected_home in message


def test_an_emitted_preset_carries_no_retired_catalog() -> None:
    """The demo roster, folded into one key by a dotted override."""
    text = emit_standalone_profile_yaml(
        "demo",
        ("config.modules.web_terminals.enabled=false",),
        "Emitted",
        project_name="emitted",
    )
    subtree = yaml.safe_load(text)["config"]["modules.web_terminals"]

    assert subtree["users"]
    assert RETIRED_CATALOG_KEY not in subtree


def test_a_retired_catalog_in_a_profile_config_emits_no_render() -> None:
    # The retired catalog is dropped when a profile is read; a raw spelling of
    # it no longer triggers anything either.
    legacy = {
        "modules.web_terminals.enabled": True,
        f"modules.web_terminals.{RETIRED_CATALOG_KEY}": {
            "ops": {"build_profile": f"{TIERS_DIRNAME}/ops.yml"}
        },
    }

    assert not emits_layer_profiles(legacy)


def test_the_demo_roster_renders_no_retired_key(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.safe_dump({"system": {}}), encoding="utf-8")
    profile, _ = resolve_build_profile(None, preset="demo")
    config_update_fields(config_path, profile.config)
    wt = yaml.safe_load(config_path.read_text(encoding="utf-8"))["modules"]["web_terminals"]

    assert wt["users"]
    for retired in (RETIRED_CATALOG_KEY, RETIRED_DEFAULT_TIER_KEY):
        assert retired not in wt, retired
    for user in wt["users"]:
        assert RETIRED_TIER_KEY not in user, user


# ── Rendered readers know only the new keys ─────────────────────────────────
#
# A rendered config is written after the parse point, so it never carries a
# retired key. A hand-authored one that does is read as though the key were
# absent: a role or default spelled only the old way names no render, and the
# strict readers fail closed rather than guess.


def test_a_role_carrying_only_the_retired_key_names_no_render() -> None:
    stanza = {"authorization": {"roles": {"operator": {RETIRED_TIER_KEY: "console"}}}}
    with pytest.raises(ValueError, match="operator"):
        resolve_authorization_roles(stanza)
    with pytest.raises(UnresolvedRoleError):
        effective_tier({"name": "a", "role": "operator"}, {}, None, strict=True)


def test_a_user_pinned_only_by_the_retired_key_lands_on_the_default() -> None:
    assert effective_tier({"name": "a", RETIRED_TIER_KEY: "admin"}, {}, "readonly") == "readonly"


def test_the_profile_card_reads_no_default_from_the_retired_key() -> None:
    def ops_row(key: str) -> str:
        card = format_profile_card(
            BuildProfile(
                name="roster",
                config={
                    "modules.web_terminals.enabled": True,
                    "modules.web_terminals.users": [{"name": "ops", "index": 0}],
                    f"modules.web_terminals.{key}": "readonly",
                },
            ),
            {},
        )
        return next(line for line in card if "ops" in line)

    assert "readonly" in ops_row("default_tier")
    assert "readonly" not in ops_row(RETIRED_DEFAULT_TIER_KEY)


def test_resolve_cards_reads_no_retired_catalog_or_default() -> None:
    subtree = {
        "enabled": True,
        "image_source": "local",
        "users": [{"name": "alice", "index": 0}],
        RETIRED_DEFAULT_TIER_KEY: "readonly",
        RETIRED_CATALOG_KEY: {"readonly": tier_render("readonly", "demo-readonly")},
    }
    with pytest.raises(ValueError, match="default_tier"):
        resolve_cards(subtree, {})
