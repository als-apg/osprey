"""Known profile keys are a function of the file's kind.

A root ``profile.yml`` may spell every key the schema defines. A login
(``tiers/<name>.yml``, kind ``tier``) is the root set minus every deployment
key, plus the per-render keys; one that says ``lists: own`` owns its lists
outright. ``extends`` is legal in a root profile only. The loader,
``osprey set`` and ``osprey validate <file>`` judge a file against its kind's
set, and their refusal names the keys legal in that file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.build_profile_load import (
    _KNOWN_PROFILE_KEYS,
    RENDER_KEYS,
    ROOT_KIND_KEYS,
    ROOT_ONLY_KEYS,
    TIER_KIND_KEYS,
    _parse_profile,
    known_profile_keys,
    load_profile_document,
    reject_unknown_closed_config_keys,
    reject_unknown_kind_keys,
)
from osprey.cli.profile_root import ProfileKind
from osprey.utils.workspace import LAYER_DIR_KINDS
from osprey_connectors.errors import BuildProfileError

_DEPLOYMENT_KEYS = frozenset(
    {
        "extends",
        "machine",
        "project_name",
        "deploy",
        "deploy_services",
        "services",
        "lifecycle",
        "env",
        "environment",
        "dependencies",
        "exclude",
        "agent_record",
        "watchdogs",
        # App selection has one home: the app's line in profile.yml. A tier
        # file's `apps:` is refused with a pointer to it.
        "apps",
    }
)


def _write_yaml(path: Path, body: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


def _repo(tmp_path: Path, root: dict[str, Any] | None = None) -> Path:
    """A deployment repo with a root profile and its data tree."""
    _write_yaml(tmp_path / "profile.yml", root or {"name": "site"})
    return tmp_path


# ---------------------------------------------------------------------------
# The three key sets
# ---------------------------------------------------------------------------


def test_root_set_is_todays_schema() -> None:
    assert ROOT_KIND_KEYS == _KNOWN_PROFILE_KEYS
    assert known_profile_keys(ProfileKind.ROOT) == _KNOWN_PROFILE_KEYS


def test_tier_set_admits_no_deployment_key_and_every_render_key() -> None:
    """The login set itself is pinned in ``test_login_key_set.py``."""
    assert ROOT_ONLY_KEYS == _DEPLOYMENT_KEYS
    assert RENDER_KEYS == {"extra_mounts", "seed_base", "image"}
    assert known_profile_keys(ProfileKind.TIER) == TIER_KIND_KEYS
    assert TIER_KIND_KEYS.isdisjoint(_DEPLOYMENT_KEYS | {"port_base", "connector"})
    assert RENDER_KEYS <= TIER_KIND_KEYS


@pytest.mark.parametrize("kind", [ProfileKind.TIER])
def test_extends_is_legal_in_a_root_profile_only(kind: ProfileKind) -> None:
    assert "extends" in known_profile_keys(ProfileKind.ROOT)
    assert "extends" not in known_profile_keys(kind)


@pytest.mark.parametrize("kind", list(ProfileKind))
@pytest.mark.parametrize("retired", ["app_template", "facility"])
def test_no_kind_accepts_a_retired_spelling(kind: ProfileKind, retired: str) -> None:
    """Retired spellings are rewritten before validation, never accepted here."""
    assert retired not in known_profile_keys(kind)


def test_render_keys_are_not_root_keys() -> None:
    """A root profile never spells what one card mounts, seeds from or runs as."""
    assert RENDER_KEYS.isdisjoint(ROOT_KIND_KEYS)


# ---------------------------------------------------------------------------
# The kind-aware refusal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [ProfileKind.TIER])
def test_every_legal_key_passes(kind: ProfileKind) -> None:
    reject_unknown_kind_keys(dict.fromkeys(known_profile_keys(kind)), kind, "x/y.yml")


@pytest.mark.parametrize("key", sorted(_DEPLOYMENT_KEYS))
def test_a_deployment_key_in_a_tier_is_refused_naming_the_tier_keys(key: str) -> None:
    with pytest.raises(BuildProfileError) as excinfo:
        reject_unknown_kind_keys({"name": "readonly", key: {}}, ProfileKind.TIER, "tiers/ro.yml")

    message = str(excinfo.value)
    assert "tiers/ro.yml" in message
    assert f"{key!r} (legal only in the deployment's profile.yml)" in message
    assert "valid keys in a tier are:" in message
    # The key list is the first line; a key with a replacement spelling (`apps`)
    # adds a pointer on the lines after it.
    listed = message.split("valid keys in a tier are:", 1)[1].split("\n", 1)[0]
    for legal in ("extra_mounts", "seed_base", "image", "skills", "config"):
        assert legal in listed
    assert f" {key}," not in listed and not listed.rstrip(".").endswith(f" {key}")


def test_a_typo_in_a_layer_gets_a_suggestion_from_its_own_set() -> None:
    with pytest.raises(BuildProfileError) as excinfo:
        reject_unknown_kind_keys({"seed_bas": "x"}, ProfileKind.TIER, "tiers/lb.yml")

    assert "'seed_bas' (did you mean 'seed_base'?)" in str(excinfo.value)


def test_every_offender_is_named_at_once() -> None:
    with pytest.raises(BuildProfileError) as excinfo:
        reject_unknown_kind_keys(
            {"services": {}, "exclude": {}, "zzz": 1}, ProfileKind.TIER, "tiers/ro.yml"
        )

    message = str(excinfo.value)
    for key in ("'services'", "'exclude'", "'zzz'"):
        assert key in message


def test_the_root_kind_uses_the_root_set() -> None:
    reject_unknown_kind_keys({"name": "p", "extends": "x", "services": {}}, ProfileKind.ROOT, "p")
    with pytest.raises(BuildProfileError, match="'image'"):
        reject_unknown_kind_keys({"name": "p", "image": "x"}, ProfileKind.ROOT, "p")


def test_a_retired_preset_key_keeps_its_own_message_in_a_layer() -> None:
    with pytest.raises(BuildProfileError, match="no longer a profile key"):
        reject_unknown_kind_keys({"app_template": "x"}, ProfileKind.TIER, "tiers/ro.yml")


# ---------------------------------------------------------------------------
# The loader judges a layer against its kind, before the merge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("dirname", "kind_word"), list(LAYER_DIR_KINDS.items()))
def test_the_loader_refuses_a_deployment_key_in_a_layer(
    tmp_path: Path, dirname: str, kind_word: str
) -> None:
    repo = _repo(tmp_path)
    layer = _write_yaml(repo / dirname / "reader.yml", {"name": "reader", "deploy_services": False})

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile_document(layer)

    message = str(excinfo.value)
    assert f"Unknown {kind_word} key(s) in {dirname}/reader.yml" in message
    assert "'deploy_services' (legal only in the deployment's profile.yml)" in message


def test_the_loader_refuses_extends_in_a_tier_naming_the_tier_keys(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    layer = _write_yaml(repo / "tiers" / "ro.yml", {"name": "ro", "extends": "hello-world"})

    with pytest.raises(BuildProfileError, match="valid keys in a tier are:"):
        load_profile_document(layer)


def test_the_loader_refuses_a_login_file_left_in_apps(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    layer = _write_yaml(repo / "apps" / "lb.yml", {"name": "lb", "lists": "own"})

    with pytest.raises(BuildProfileError, match="apps/lb.yml is a login file"):
        load_profile_document(layer)


def test_the_loader_accepts_a_tier_that_only_adds(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    layer = _write_yaml(
        repo / "tiers" / "rw.yml",
        {"name": "rw", "config": {"control_system.writes": "allowed"}},
    )

    loaded = load_profile_document(layer)

    assert loaded.profile_dir == repo.resolve()


def test_a_root_profile_still_spells_deployment_keys(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"name": "site", "deploy_services": False})

    load_profile_document(repo / "profile.yml")


# ---------------------------------------------------------------------------
# The roster keys of the new vocabulary are accepted by the schema
# ---------------------------------------------------------------------------


_ROSTER_CONFIG = {
    "modules.web_terminals.default_tier": "readonly",
    "modules.web_terminals.users": [
        {"name": "alice", "index": 0, "tier": "readwrite"},
        {"name": "bob", "index": 1, "tier": "readonly"},
    ],
    "modules.web_terminals.authorization.roles.operators.tier": "readwrite",
    "modules.web_terminals.shared": ["logbook", "knowledge", "channel-finder"],
    "modules.web_terminals.landing.groups": [{"type": "users"}, {"type": "shared"}],
}


def test_the_closed_config_check_accepts_the_tier_roster() -> None:
    reject_unknown_closed_config_keys(_ROSTER_CONFIG)


def test_the_parser_accepts_a_profile_spelling_the_tier_roster() -> None:
    profile = _parse_profile({"name": "site", "config": dict(_ROSTER_CONFIG)})

    assert profile.config["modules.web_terminals.default_tier"] == "readonly"


@pytest.mark.parametrize("key", sorted(_ROSTER_CONFIG))
def test_a_tier_carrying_roster_config_is_refused(tmp_path: Path, key: str) -> None:
    """The roster is the deployment's: a login file stating it is refused at render."""
    from osprey.cli.validate_cmd import validate

    repo = _repo(tmp_path)
    layer = _write_yaml(
        repo / "tiers" / "ro.yml", {"name": "ro", "config": {key: _ROSTER_CONFIG[key]}}
    )

    result = CliRunner().invoke(validate, [str(layer)])

    assert result.exit_code == 2, result.output
    assert "tiers/ro.yml:3 sets modules.web_terminals." in result.output
    assert "set it in profile.yml" in result.output


def test_build_and_validate_refuse_a_deployment_key_in_a_tier_alike(tmp_path: Path) -> None:
    """The build and ``osprey validate`` take one path, so they say one thing."""
    from osprey.cli.build_profile_resolve import resolve_build_document
    from osprey.cli.validate_cmd import validate

    repo = _repo(tmp_path)
    layer = _write_yaml(
        repo / "tiers" / "ro.yml",
        {"name": "ro", "config": {"web.theme": "dark", "images": {"tag": "dev"}}},
    )

    with pytest.raises(BuildProfileError) as excinfo:
        resolve_build_document(layer, None)
    result = CliRunner().invoke(validate, [str(layer)])

    message = str(excinfo.value)
    assert message == (
        "tiers/ro.yml:5 sets images.tag, which the deployment decides for every login: "
        "set it in profile.yml and remove it from tiers/ro.yml."
    )
    assert result.exit_code == 2, result.output
    assert " ".join(result.output.split()).endswith(f"Error: {message}")


# ---------------------------------------------------------------------------
# `osprey validate <file>` and `osprey set`
# ---------------------------------------------------------------------------


def test_validate_refuses_a_deployment_key_in_a_tier_file(tmp_path: Path) -> None:
    from osprey.cli.validate_cmd import validate

    repo = _repo(tmp_path)
    layer = _write_yaml(repo / "tiers" / "ro.yml", {"name": "ro", "services": {}})

    result = CliRunner().invoke(validate, [str(layer)])

    assert result.exit_code == 2, result.output
    assert "Unknown tier key(s) in tiers/ro.yml" in result.output
    assert "valid keys in a tier are:" in result.output


def test_validate_refuses_a_login_file_left_in_apps(tmp_path: Path) -> None:
    from osprey.cli.validate_cmd import validate

    repo = _repo(tmp_path)
    layer = _write_yaml(repo / "apps" / "lb.yml", {"name": "lb", "provider": "x"})

    result = CliRunner().invoke(validate, [str(layer)])

    assert result.exit_code != 0, result.output
    assert "apps/lb.yml is a login file" in result.output
    assert "osprey init --revalidate" in result.output


def test_set_names_the_keys_legal_in_the_profile(tmp_path: Path) -> None:
    from osprey.cli.set_cmd import set as set_command

    repo = _repo(tmp_path)

    result = CliRunner().invoke(
        set_command, ["--repo", str(repo), "seed_base=/x"], catch_exceptions=False
    )

    assert result.exit_code == 0, result.output
    assert "Not a profile key: seed_base" in result.stderr
    assert "Keys legal in profile.yml:" in result.stderr
    legal = result.stderr.split("Keys legal in profile.yml:", 1)[1]
    assert "deploy_services" in legal
    assert "extends" in legal


def test_set_judges_the_root_profile_by_the_root_set(tmp_path: Path) -> None:
    from osprey.cli.set_cmd import _unrecognized_top_level_keys

    repo = _repo(tmp_path)

    assert _unrecognized_top_level_keys(
        ("deploy_services=false", "image=x", "config.a=1"), repo / "profile.yml"
    ) == ["image"]
