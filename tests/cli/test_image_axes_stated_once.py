"""A deployment states its registry, its tag and "this host never builds" once.

Three readers name or build images: the services slice (``images.registry`` and
``images.tag``), the web tier (``registry.url`` and
``modules.web_terminals.image_tag``) and the lifecycle (``prebuilt_images``).
A profile says the fact in one place and the build writes every reader's key
from it:

* a registry-mode ``deploy:`` block names the registry and means the host
  pulls what CI built, so it fills ``images.registry``, ``registry.url`` and
  ``prebuilt_images``;
* ``images.tag`` is the one tag, and the web tier's ``image_tag`` follows it;
* a profile with no ``deploy:`` block states ``images.registry`` and the web
  tier follows that too.

A key the profile states itself, in any spelling, is that reader's own value
and is never overwritten, so a deployment that names two registries or two
tags on purpose gets both.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile_deploy import (
    IMAGE_SOURCE_CONFIG_KEY,
    IMAGE_TAG_CONFIG_KEY,
    IMAGES_REGISTRY_CONFIG_KEY,
    IMAGES_TAG_CONFIG_KEY,
    PREBUILT_IMAGES_CONFIG_KEY,
    REGISTRY_MODE_DEFAULT_TAG,
    REGISTRY_URL_CONFIG_KEY,
    build_lint_view,
    deploy_aware_config_errors,
    deploy_config_overrides,
    parse_deploy_block,
    web_image_axis_overrides,
)
from osprey.deployment.compose_generator import resolve_image_axes
from osprey.deployment.container_lifecycle import _resolve_prebuilt_images
from osprey.deployment.web_terminals.roster import resolve_cards
from osprey.upgrade.stamp import current_deployment_format, write_deployment_stamp
from tests._renders import tier_render
from tests.cli._lifecycle_build import invoke_build, rendered_config

REGISTRY = "registry.example.org/accelerator/demo"
OTHER_REGISTRY = "mirror.example.org/terminals"
PIN = "151b5591"

DEPLOY_BLOCK: dict[str, Any] = {
    "ci": "gitlab",
    "registry": {"url": REGISTRY},
    "host": {"name": "demo-deploy", "user": "osprey", "project_path": "/opt/demo"},
}

WEB_TERMINALS: dict[str, Any] = {
    "enabled": True,
    "nginx_port": 20000,
    "web_base_port": 20100,
    "users": ["console"],
    "default_tier": "readwrite",
}


def _parsed(deploy: dict[str, Any]) -> Any:
    return parse_deploy_block({"name": "Demo", "deploy": deploy})


def _web_stack(**extra: Any) -> dict[str, Any]:
    return {"modules.web_terminals": dict(WEB_TERMINALS), **extra}


def _derived(deploy: Any, config: dict[str, Any]) -> dict[str, Any]:
    """Everything the build lays over *config* for the image readers."""
    return {**deploy_config_overrides(deploy, config), **web_image_axis_overrides(deploy, config)}


# ---------------------------------------------------------------------------
# The deploy block: registry mode is a statement about the whole host
# ---------------------------------------------------------------------------


def test_registry_mode_reaches_every_reader_from_one_registry_and_one_tag() -> None:
    derived = _derived(_parsed(DEPLOY_BLOCK), _web_stack(**{IMAGES_TAG_CONFIG_KEY: PIN}))

    assert derived == {
        IMAGE_SOURCE_CONFIG_KEY: "registry",
        IMAGES_REGISTRY_CONFIG_KEY: REGISTRY,
        REGISTRY_URL_CONFIG_KEY: REGISTRY,
        PREBUILT_IMAGES_CONFIG_KEY: True,
        IMAGE_TAG_CONFIG_KEY: PIN,
    }


def test_registry_mode_without_a_web_stack_still_reaches_services_and_lifecycle() -> None:
    derived = _derived(_parsed(DEPLOY_BLOCK), {"control_system.type": "epics"})

    assert derived == {
        IMAGES_REGISTRY_CONFIG_KEY: REGISTRY,
        IMAGES_TAG_CONFIG_KEY: REGISTRY_MODE_DEFAULT_TAG,
        PREBUILT_IMAGES_CONFIG_KEY: True,
    }


def test_registry_mode_with_no_stated_tag_pulls_one_tag_on_both_tiers() -> None:
    """A pulling host has no ``local`` image, so the services follow the tag the
    web tier defaults to rather than splitting the stack across two tags."""
    derived = _derived(_parsed(DEPLOY_BLOCK), _web_stack())

    assert derived[IMAGES_TAG_CONFIG_KEY] == REGISTRY_MODE_DEFAULT_TAG
    assert derived[IMAGE_TAG_CONFIG_KEY] == REGISTRY_MODE_DEFAULT_TAG


def test_local_mode_states_nothing_about_registry_tag_or_building() -> None:
    deploy = _parsed({**DEPLOY_BLOCK, "image_source": "local"})

    assert _derived(deploy, _web_stack()) == {IMAGE_SOURCE_CONFIG_KEY: "local"}
    assert _derived(deploy, {}) == {}


@pytest.mark.parametrize(
    ("stated", "key", "kept"),
    [
        ({"images.registry": OTHER_REGISTRY}, IMAGES_REGISTRY_CONFIG_KEY, True),
        ({"images": {"registry": OTHER_REGISTRY}}, IMAGES_REGISTRY_CONFIG_KEY, True),
        ({"images.registry": ""}, IMAGES_REGISTRY_CONFIG_KEY, True),
        ({"images.tag": PIN}, IMAGES_TAG_CONFIG_KEY, True),
        ({"images": {"tag": PIN}}, IMAGES_TAG_CONFIG_KEY, True),
        ({"prebuilt_images": False}, PREBUILT_IMAGES_CONFIG_KEY, True),
        ({"images": {"platform": "linux/amd64"}}, IMAGES_REGISTRY_CONFIG_KEY, False),
    ],
    ids=[
        "registry-dotted",
        "registry-nested",
        "registry-blank",
        "tag-dotted",
        "tag-nested",
        "prebuilt-false",
        "images-block-without-the-key",
    ],
)
def test_a_key_the_profile_states_is_never_overwritten(
    stated: dict[str, Any], key: str, kept: bool
) -> None:
    overrides = deploy_config_overrides(_parsed(DEPLOY_BLOCK), _web_stack(**stated))

    assert (key not in overrides) is kept


def test_a_host_that_pulls_its_terminals_and_builds_its_services_says_so_in_one_line() -> None:
    overrides = deploy_config_overrides(_parsed(DEPLOY_BLOCK), _web_stack(prebuilt_images=False))

    assert PREBUILT_IMAGES_CONFIG_KEY not in overrides
    assert overrides[IMAGE_SOURCE_CONFIG_KEY] == "registry"


# ---------------------------------------------------------------------------
# The web tier follows the stack-wide axes
# ---------------------------------------------------------------------------


def test_without_a_deploy_block_the_web_tier_follows_the_image_axes() -> None:
    config = _web_stack(**{IMAGES_REGISTRY_CONFIG_KEY: f"{REGISTRY}/", IMAGES_TAG_CONFIG_KEY: PIN})

    assert _derived(None, config) == {
        REGISTRY_URL_CONFIG_KEY: REGISTRY,
        IMAGE_TAG_CONFIG_KEY: PIN,
    }


def test_the_axes_are_read_in_the_nested_spelling_too() -> None:
    config = _web_stack(images={"registry": REGISTRY, "tag": PIN})

    assert _derived(None, config) == {
        REGISTRY_URL_CONFIG_KEY: REGISTRY,
        IMAGE_TAG_CONFIG_KEY: PIN,
    }


def test_an_unquoted_numeric_tag_reaches_the_web_tier_as_the_services_spell_it() -> None:
    """The web tier reads ``image_tag`` only as a string, and the services
    render ``tag: 2026`` as ``:2026``."""
    config = _web_stack(**{IMAGES_TAG_CONFIG_KEY: 2026})

    assert _derived(None, config) == {IMAGE_TAG_CONFIG_KEY: "2026"}
    assert resolve_image_axes({"images": {"tag": 2026}})[1] == "2026"


@pytest.mark.parametrize(
    "web_tier",
    [
        {"registry.url": OTHER_REGISTRY, IMAGE_TAG_CONFIG_KEY: "stable"},
        {"registry": {"url": OTHER_REGISTRY}, "modules.web_terminals.image_tag": "stable"},
    ],
    ids=["dotted", "nested-registry"],
)
@pytest.mark.parametrize("with_deploy", [True, False], ids=["deploy-block", "no-deploy-block"])
def test_two_values_stated_on_purpose_are_both_kept(
    web_tier: dict[str, Any], with_deploy: bool
) -> None:
    config = _web_stack(
        **{IMAGES_REGISTRY_CONFIG_KEY: REGISTRY, IMAGES_TAG_CONFIG_KEY: PIN}, **web_tier
    )
    deploy = _parsed(DEPLOY_BLOCK) if with_deploy else None

    derived = _derived(deploy, config)

    assert REGISTRY_URL_CONFIG_KEY not in derived
    assert IMAGE_TAG_CONFIG_KEY not in derived
    assert IMAGES_REGISTRY_CONFIG_KEY not in derived
    assert IMAGES_TAG_CONFIG_KEY not in derived


def test_an_image_tag_inside_the_module_mapping_is_a_stated_override() -> None:
    config = {
        "modules.web_terminals": {**WEB_TERMINALS, "image_tag": "stable"},
        IMAGES_TAG_CONFIG_KEY: PIN,
    }

    assert IMAGE_TAG_CONFIG_KEY not in _derived(None, config)


def test_a_local_web_tier_follows_nothing() -> None:
    config = {
        "modules.web_terminals": {**WEB_TERMINALS, "image_source": "local"},
        IMAGES_REGISTRY_CONFIG_KEY: REGISTRY,
        IMAGES_TAG_CONFIG_KEY: PIN,
    }

    assert _derived(None, config) == {}


def test_no_web_stack_or_no_axis_contributes_nothing() -> None:
    assert web_image_axis_overrides(None, {IMAGES_TAG_CONFIG_KEY: PIN}) == {}
    assert web_image_axis_overrides(None, _web_stack()) == {}
    assert web_image_axis_overrides(None, []) == {}


def test_an_axis_no_image_reference_can_carry_is_left_to_its_own_reader() -> None:
    config = _web_stack(**{IMAGES_TAG_CONFIG_KEY: ["a", "b"]})

    assert _derived(None, config) == {}
    with pytest.raises(ValueError, match="images.tag"):
        resolve_image_axes({"images": {"tag": ["a", "b"]}})


# ---------------------------------------------------------------------------
# The lint judges the view the build renders
# ---------------------------------------------------------------------------


def test_a_registry_named_once_as_the_image_axis_is_not_reported_missing() -> None:
    web = {
        **WEB_TERMINALS,
        "renders": {
            "readwrite": tier_render("readwrite", "demo-readwrite", build_profile="hello-world")
        },
    }
    bare = {"modules.web_terminals": web}
    named = {**bare, IMAGES_REGISTRY_CONFIG_KEY: REGISTRY}

    assert any(
        "registry.url is not set" in m for m in deploy_aware_config_errors(None, bare, groups=())
    )
    errors = deploy_aware_config_errors(None, named, groups=())
    assert not any("registry.url" in m for m in errors), errors
    assert build_lint_view(None, named, None, groups=())[REGISTRY_URL_CONFIG_KEY] == REGISTRY


# ---------------------------------------------------------------------------
# End to end: one registry and one tag in the profile, three readers agree
# ---------------------------------------------------------------------------


def _build(tmp_path: Path, deploy: dict[str, Any] | None, config: dict[str, Any]) -> dict:
    body: dict[str, Any] = {
        "name": "Demo",
        "project_name": "demo",
        "extends": "hello-world",
        "provider": "anthropic",
        "model": "claude-haiku-4-5",
        "config": config,
    }
    if deploy is not None:
        body["deploy"] = deploy
    (tmp_path / "profile.yml").write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    tier_file = tmp_path / "tiers" / "readwrite.yml"
    tier_file.parent.mkdir(exist_ok=True)
    tier_file.write_text(yaml.safe_dump({"name": "Demo (readwrite)"}), encoding="utf-8")
    write_deployment_stamp(tmp_path, current_deployment_format())
    result = invoke_build(tmp_path)
    assert result.exit_code == 0, result.output
    return rendered_config(tmp_path)


def _web_images(config: dict) -> set[str]:
    cards = resolve_cards(
        config["modules"]["web_terminals"], config.get("registry") or {}, strict=True
    )
    return {card["image"] for card in cards}


@pytest.mark.parametrize(
    ("deploy", "config"),
    [
        (DEPLOY_BLOCK, {IMAGES_TAG_CONFIG_KEY: PIN}),
        (
            None,
            {
                IMAGES_REGISTRY_CONFIG_KEY: REGISTRY,
                IMAGES_TAG_CONFIG_KEY: PIN,
                PREBUILT_IMAGES_CONFIG_KEY: True,
            },
        ),
    ],
    ids=["deploy-block", "image-axes-only"],
)
def test_a_built_deployment_pulls_every_image_from_the_one_registry_at_the_one_tag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deploy: dict[str, Any] | None,
    config: dict[str, Any],
) -> None:
    for name in ("OSPREY_IMAGE_REGISTRY", "OSPREY_IMAGE_TAG", "OSPREY_PREBUILT_IMAGES"):
        monkeypatch.delenv(name, raising=False)

    rendered = _build(tmp_path, deploy, {"modules.web_terminals": dict(WEB_TERMINALS), **config})

    assert resolve_image_axes(rendered) == (f"{REGISTRY}/", PIN)
    web_images = _web_images(rendered)
    assert web_images
    assert all(image.startswith(f"{REGISTRY}/") for image in web_images), web_images
    assert all(image.endswith(f":{PIN}") for image in web_images), web_images
    assert _resolve_prebuilt_images(rendered) is True
    # The fill lands inside the module the profile wrote, beside its own keys.
    assert rendered["modules"]["web_terminals"]["nginx_port"] == 20000


def test_a_built_deployment_keeps_a_web_tier_pinned_elsewhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("OSPREY_IMAGE_REGISTRY", "OSPREY_IMAGE_TAG", "OSPREY_PREBUILT_IMAGES"):
        monkeypatch.delenv(name, raising=False)
    config = {
        "modules.web_terminals": {**WEB_TERMINALS, "image_tag": "stable"},
        IMAGES_TAG_CONFIG_KEY: PIN,
        "registry.url": OTHER_REGISTRY,
    }

    rendered = _build(tmp_path, DEPLOY_BLOCK, config)

    assert resolve_image_axes(rendered) == (f"{REGISTRY}/", PIN)
    web_images = _web_images(rendered)
    assert all(image.startswith(f"{OTHER_REGISTRY}/") for image in web_images), web_images
    assert all(image.endswith(":stable") for image in web_images), web_images
