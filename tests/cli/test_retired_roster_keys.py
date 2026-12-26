"""The roster's access level is a tier, in every word OSPREY writes or reads.

A login's access is spelled ``tier`` and ``default_tier``, and each render is a
login file or an application. No kind's key set accepts ``persona``,
``default_persona`` or ``personas``, no preset, rendered config or message
spells one, and a hand-written config that does is read as though the key were
absent.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile import resolve_build_profile
from osprey.cli.build_profile_deploy import parse_deploy_block
from osprey.cli.build_profile_emit import emit_standalone_profile_yaml, emits_layer_profiles
from osprey.cli.build_profile_load import known_profile_keys
from osprey.cli.build_profile_merge import resolve_profile_document
from osprey.cli.build_profile_model import BuildProfile
from osprey.cli.build_profile_presets import _presets_dir
from osprey.cli.profile_card import format_profile_card
from osprey.cli.profile_root import ProfileKind
from osprey.deployment.web_terminals import lint as web_terminals_lint
from osprey.deployment.web_terminals.lint import lint_web_terminals
from osprey.deployment.web_terminals.render_images import (
    render_build_profile_shape_problem,
    verify_renders,
)
from osprey.deployment.web_terminals.roster import (
    UnresolvedRoleError,
    effective_tier,
    resolve_authorization_roles,
    resolve_cards,
)
from osprey.port_layout import default_port
from osprey.utils.config_writer import config_update_fields
from osprey.utils.workspace import TIERS_DIRNAME
from osprey_connectors.errors import BuildProfileError
from tests._renders import tier_render


def test_a_final_release_is_not_below_the_vocabulary_floor():
    """A final release tagged below the floor would refuse its own renders.

    Every render is stamped with its release; once that install is upgraded,
    ``check_drift`` refuses any stamp below the floor as "before the login vocabulary".
    The release that carries the vocabulary must therefore be numbered at or
    above the floor — this guard fails the tag that is not.
    """
    from packaging.version import Version

    from osprey.deployment.staleness import LOGIN_VOCABULARY_RELEASE
    from osprey.version import get_release_version, is_prerelease, is_release

    release = get_release_version()
    if not is_release() or is_prerelease(release):
        pytest.skip("only a tagged final release is bound by the floor")
    assert Version(release) >= Version(LOGIN_VOCABULARY_RELEASE)


#: The words the tier vocabulary took the place of.
RETIRED_TIER_KEY = "persona"
RETIRED_DEFAULT_TIER_KEY = "default_persona"
RETIRED_CATALOG_KEY = "personas"


@pytest.mark.parametrize("kind", list(ProfileKind))
@pytest.mark.parametrize(
    "retired", [RETIRED_TIER_KEY, RETIRED_CATALOG_KEY, RETIRED_DEFAULT_TIER_KEY]
)
def test_no_profile_kind_accepts_a_retired_roster_key(kind: ProfileKind, retired: str) -> None:
    assert retired not in known_profile_keys(kind)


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


def test_no_scaffold_verb_is_named_for_the_retired_catalog() -> None:
    from osprey.cli.scaffold_cmd import scaffold

    assert RETIRED_CATALOG_KEY not in scaffold.commands
    with pytest.raises(ImportError):
        importlib.import_module(f"osprey.cli.scaffold_{RETIRED_CATALOG_KEY}")


@pytest.mark.parametrize("layer", ["tiers/readonly.yml", "tiers/logbook.yml"])
def test_extends_in_a_layer_is_refused_without_the_retired_tier_word(
    tmp_path: Path, layer: str
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    (repo / "profile.yml").write_text("name: Facility\n", encoding="utf-8")
    path = repo / layer
    path.parent.mkdir(parents=True)
    path.write_text("extends: demo\n", encoding="utf-8")

    with pytest.raises(BuildProfileError, match="'extends'") as excinfo:
        resolve_profile_document(yaml.safe_load(path.read_text(encoding="utf-8")), path, warn=False)
    assert RETIRED_TIER_KEY.capitalize() not in str(excinfo.value)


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


def test_the_demo_preset_never_says_the_retired_tier_word() -> None:
    """Every comment of the preset is copied into the operator's ``profile.yml``,
    so the word here would teach the retired vocabulary to every new deployment."""
    text = (_presets_dir() / "demo.yml").read_text(encoding="utf-8")

    assert re.findall(rf"(?i){RETIRED_TIER_KEY}", text) == []


# ── render verification messages ──

_PROJECT = "demo"


def _render_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    (repo / "profile.yml").write_text(f"name: Demo\nproject_name: {_PROJECT}\n", encoding="utf-8")
    for layer in ("tiers/readonly.yml", "tiers/logbook.yml"):
        (repo / layer).parent.mkdir(exist_ok=True)
        (repo / layer).write_text(f"name: {Path(layer).stem}\n", encoding="utf-8")
    return repo


def _verify_refusal(repo: Path, name: str, kind: str, project_path: Path) -> str:
    # The roster serves the render: a card on the tier, or the shared login.
    roster = (
        {"shared": [name]}
        if kind == "app"
        else {"users": [{"name": "a", "index": 0, "tier": name}]}
    )
    config = {
        "project_name": _PROJECT,
        "modules": {
            "web_terminals": {
                **roster,
                "renders": {
                    name: {
                        "kind": "tier",
                        "project": f"{_PROJECT}-{name}",
                        "project_path": str(project_path),
                    }
                },
            }
        },
    }
    unit = [{"render": name, "project": f"{_PROJECT}-{name}", "image": "x:local"}]
    with pytest.raises(ValueError) as excinfo:
        verify_renders(config, unit, repo_root=repo)
    return str(excinfo.value)


@pytest.mark.parametrize(("name", "kind"), [("readonly", "tier"), ("logbook", "app")])
def test_an_absent_render_is_explained_without_the_retired_tier_word(
    tmp_path: Path, name: str, kind: str
) -> None:
    repo = _render_repo(tmp_path)
    message = _verify_refusal(repo, name, kind, tmp_path / "gone" / f"{_PROJECT}-{name}")

    assert "osprey build" in message
    assert f"tiers/{name}.yml" in message
    assert RETIRED_TIER_KEY not in message.lower()


def test_a_missing_layer_file_is_named_without_the_retired_catalog(tmp_path: Path) -> None:
    repo = _render_repo(tmp_path)
    message = _verify_refusal(repo, "ghost", "tier", tmp_path / f"{_PROJECT}-ghost")

    assert str(repo / "tiers" / "ghost.yml") in message
    assert f"modules.web_terminals.{RETIRED_CATALOG_KEY}" not in message


def test_the_render_shape_problem_never_says_the_retired_tier_word() -> None:
    problem = render_build_profile_shape_problem("demo")

    assert problem is not None
    assert RETIRED_TIER_KEY not in problem.lower()


# ── lint ──


def _lint_config(**web_terminals: object) -> dict:
    """A rendered-altitude config whose roster is alice, bob and two apps."""
    subtree: dict = {
        "enabled": True,
        "nginx_port": default_port("nginx", base=20000),
        "web_base_port": default_port("web", 0, base=20000),
        "artifact_base_port": default_port("artifact", 0, base=20000),
        "ariel_base_port": default_port("ariel", 0, base=20000),
        "users": [{"name": "alice", "index": 0}, {"name": "bob", "index": 1}],
        "shared": ["logbook", "knowledge"],
        "default_tier": "readonly",
        **web_terminals,
    }
    subtree["renders"] = {
        "logbook": tier_render("logbook", "demo-logbook"),
        "knowledge": tier_render("knowledge", "demo-knowledge"),
        **subtree.get("renders", {}),
    }
    return {
        "facility": {"prefix": "test"},
        "registry": {"url": "registry.example.org/demo"},
        "modules": {"web_terminals": subtree},
    }


def _lint_messages(config: dict, code: str) -> list[str]:
    return [f.message for f in lint_web_terminals(config) if f.code == code]


def test_no_lint_code_says_the_retired_tier_word() -> None:
    """The codes that spelled it were renamed outright: no alias survives."""
    source = Path(web_terminals_lint.__file__).read_text(encoding="utf-8")
    emitted = set(re.findall(r'"web_terminals\.([a-z0-9_]+)"', source))

    assert emitted
    assert sorted(code for code in emitted if RETIRED_TIER_KEY in code) == []
    assert not re.findall(rf'"web_terminals\.{RETIRED_TIER_KEY}_', source)


def test_a_project_collision_is_reported_without_the_retired_tier_word() -> None:
    config = _lint_config(
        image_source="local",
        users=[
            {"name": "alice", "index": 0, "tier": "readonly"},
            {"name": "bob", "index": 1, "tier": "readwrite"},
        ],
        renders={
            "readonly": tier_render("readonly", "demo-ops", project_path="build/demo-ops"),
            "readwrite": tier_render("readwrite", "demo-ops", project_path="build/demo-ops"),
        },
    )
    messages = _lint_messages(config, "web_terminals.render_project_collision")

    assert len(messages) == 1
    assert RETIRED_TIER_KEY not in messages[0]


def test_a_render_shadowing_the_project_image_is_reported_without_the_retired_tier_word() -> None:
    config = _lint_config(
        image_source="local",
        users=[{"name": "alice", "index": 0, "tier": "readonly"}],
        renders={"readonly": tier_render("readonly", "demo", project_path="build/demo")},
    )
    config["project_name"] = "demo"
    messages = _lint_messages(config, "web_terminals.render_shadows_project_image")

    assert len(messages) == 1
    assert RETIRED_TIER_KEY not in messages[0]


# ── Rendered readers know only the new keys ─────────────────────────────────
#
# A hand-written config that spells a retired key is read as though the key were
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
