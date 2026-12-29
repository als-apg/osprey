"""The VA image identity a build profile derives is the image the render names.

:func:`osprey.deployment.engine_image.va_image_identity` is read before any
render exists, from the build profile and the overrides its ``deploy:`` block
contributes. The VA compose fragment renders its ``image:`` line and its
``args:`` block from the identity the render derives for itself. These tests
render the real fragment through :func:`prepare_compose_files` from the config
the profile renders, and hold the two equal — tag, override and every build
arg, in order — for each shape the identity varies over.

``OSPREY_DEV`` is the staging result of the VA build context
(:func:`osprey.deployment.compose_generator.stage_va_image_context`): the
profile identity earns it through
:func:`~osprey.deployment.engine_image.va_image_identity_for_context` on the
context the render staged, never from the ``--dev`` flag alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml
from ruamel.yaml import YAML

from osprey.cli.build_cmd import _copy_service_templates
from osprey.cli.build_profile_deploy import DeployConfig, DeployHost, DeployRegistry
from osprey.deployment import compose_generator
from osprey.deployment.compose_generator import (
    SITE_IMAGE_AXES,
    prepare_compose_files,
    stage_va_image_context,
    va_context_dev_wheel_staged,
)
from osprey.deployment.engine_image import (
    VAImageIdentity,
    va_image_identity,
    va_image_identity_for_context,
)

PROJECT = "proj"
REGISTRY_URL = "reg.example.org:5050/facility/profiles"
OVERRIDE_IMAGE = "my-registry/osprey-va:pinned"
PRERELEASE = "2026.12.0b1"

#: Every variable an image axis, the prebuilt switch or a site arg reads ahead
#: of the config, so the render follows the profile alone.
_AMBIENT = (
    "OSPREY_IMAGE_REGISTRY",
    "OSPREY_IMAGE_TAG",
    "OSPREY_PREBUILT_IMAGES",
    "OSPREY_OFFLINE",
    "OSPREY_SKIP_BROWSER",
    "OSPREY_VA_IMAGE",
    *SITE_IMAGE_AXES,
)


@dataclass
class _Profile:
    """The two fields of a build profile the identity reads."""

    config: dict[str, Any] = field(default_factory=dict)
    deploy: DeployConfig | None = None


def _registry_deploy() -> DeployConfig:
    return DeployConfig(
        ci="gitlab",
        host=DeployHost(name="deploy-host", project_path="/srv/proj", user="ops"),
        registry=DeployRegistry(url=REGISTRY_URL),
        image_source="registry",
    )


@pytest.fixture(autouse=True)
def _neutral_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _AMBIENT:
        monkeypatch.delenv(name, raising=False)


def _render_config(profile: _Profile, tmp_path: Path) -> dict[str, Any]:
    """The deployment config the profile renders, as the build writes it."""
    from osprey.cli.build_profile_archiver import _expand_dotted
    from osprey.cli.build_profile_deploy import build_lint_view

    config = _expand_dotted(build_lint_view(profile.deploy, profile.config, PROJECT, groups=()))
    va_block = {"path": "./services/virtual_accelerator", "port": 5064}
    va_block.update(config.get("services", {}).get("virtual_accelerator") or {})
    config.update(
        {
            "project_name": PROJECT,
            "project_root": str(tmp_path),
            "build_dir": str(tmp_path / "build"),
            "system": {"timezone": "UTC"},
            "services": {"virtual_accelerator": va_block},
            "deployed_services": ["virtual_accelerator"],
        }
    )
    return config


def _render_va(
    profile: _Profile, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, dev_mode: bool
) -> tuple[dict[str, Any], Path]:
    """Render the VA fragment for *profile*; return its service and context."""
    config_path = tmp_path / "config.yml"
    with config_path.open("w", encoding="utf-8") as handle:
        YAML().dump(_render_config(profile, tmp_path), handle)
    _copy_service_templates(tmp_path)
    monkeypatch.chdir(tmp_path)
    prepare_compose_files(str(config_path), dev_mode=dev_mode)
    context = tmp_path / "build" / "services" / "virtual_accelerator"
    document = yaml.safe_load((context / "docker-compose.yml").read_text(encoding="utf-8"))
    return document["services"]["virtual-accelerator"], context


def _image_of(service: dict[str, Any]) -> str:
    """The image a rendered ``${OSPREY_VA_IMAGE:-<image>}`` line falls back to."""
    line = service["image"]
    prefix = "${OSPREY_VA_IMAGE:-"
    assert line.startswith(prefix) and line.endswith("}"), line
    return line[len(prefix) : -1]


def _assert_parity(identity: VAImageIdentity, service: dict[str, Any]) -> None:
    assert _image_of(service) == identity.image
    if identity.override is not None:
        assert "build" not in service, "an overridden VA image is never built"
        return
    args = service["build"]["args"]
    assert list(args) == list(identity.build_args)
    assert {name: str(value) for name, value in args.items()} == dict(identity.build_args)


def _stage_fake_wheel(out_dir: str, **_: object) -> bool:
    Path(out_dir, "osprey_framework-0.0.0-py3-none-any.whl").write_bytes(b"wheel")
    return True


def _stage_nothing(_out_dir: str, **_: object) -> bool:
    return False


# ---------------------------------------------------------------------------
# Parity: one identity, read before the render, names what the render names.
# ---------------------------------------------------------------------------


PROFILES = {
    "local": _Profile(),
    "registry": _Profile(deploy=_registry_deploy()),
    "override": _Profile(config={"services.virtual_accelerator.image": OVERRIDE_IMAGE}),
    "site-index": _Profile(
        config={
            "images.pip_index_url": "https://pypi.site.example/simple",
            "images.pip_no_proxy": "pypi.site.example",
            "images.site_ca": "/etc/ssl/site-ca.pem",
        }
    ),
}


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_identity_matches_the_rendered_image_and_args(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = PROFILES[name]
    identity = va_image_identity(profile, PROJECT)
    service, _ = _render_va(profile, tmp_path, monkeypatch, dev_mode=False)

    _assert_parity(identity, service)
    assert "OSPREY_DEV" not in identity.build_args


def test_registry_profile_names_the_pushed_tag_and_is_prebuilt() -> None:
    identity = va_image_identity(_Profile(deploy=_registry_deploy()), PROJECT)

    assert identity.tag == f"{REGISTRY_URL}/{PROJECT}-va:latest"
    assert identity.registry == REGISTRY_URL
    assert identity.prebuilt is True
    assert identity.override is None


def test_local_profile_names_the_host_built_tag() -> None:
    identity = va_image_identity(_Profile(), PROJECT)

    assert identity.tag == f"{PROJECT}-va:local"
    assert identity.registry is None
    assert identity.prebuilt is False
    assert identity.override is None
    assert list(identity.build_args)[:2] == ["OSPREY_VERSION", "OSPREY_PROJECT_NAME"]
    assert identity.build_args["OSPREY_PROJECT_NAME"] == PROJECT


def test_a_stated_config_key_beats_the_deploy_block() -> None:
    """A profile that states its tag keeps it in registry mode, as the render does."""
    profile = _Profile(config={"images.tag": "2026.12"}, deploy=_registry_deploy())

    assert va_image_identity(profile, PROJECT).tag == f"{REGISTRY_URL}/{PROJECT}-va:2026.12"


def test_override_names_the_image_and_keeps_the_tag() -> None:
    profile = PROFILES["override"]
    identity = va_image_identity(profile, PROJECT)

    assert identity.override == OVERRIDE_IMAGE
    assert identity.image == OVERRIDE_IMAGE
    assert identity.tag == f"{PROJECT}-va:local"


def test_naming_the_built_tag_is_no_override() -> None:
    profile = _Profile(config={"services.virtual_accelerator.image": f"{PROJECT}-va:local"})

    assert va_image_identity(profile, PROJECT).override is None


def test_site_ca_is_named_by_its_in_context_filename() -> None:
    from osprey.deployment.container_lifecycle import SITE_CA_CONTEXT_FILENAME

    identity = va_image_identity(PROFILES["site-index"], PROJECT)

    assert identity.build_args["OSPREY_SITE_CA"] == SITE_CA_CONTEXT_FILENAME
    assert identity.build_args["PIP_INDEX_URL"] == "https://pypi.site.example/simple"


def test_the_ambient_tag_moves_identity_and_render_alike(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OSPREY_IMAGE_TAG", "shell-tag")
    identity = va_image_identity(_Profile(), PROJECT)
    service, _ = _render_va(_Profile(), tmp_path, monkeypatch, dev_mode=False)

    assert identity.tag == f"{PROJECT}-va:shell-tag"
    _assert_parity(identity, service)


def test_prerelease_pin_asks_for_a_pre_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("osprey.version.get_image_pin_version", lambda _dev: PRERELEASE)
    identity = va_image_identity(_Profile(), PROJECT)
    service, _ = _render_va(_Profile(), tmp_path, monkeypatch, dev_mode=False)

    assert identity.build_args["OSPREY_VERSION"] == PRERELEASE
    assert identity.build_args["OSPREY_PIP_PRE"] == "1"
    _assert_parity(identity, service)


# ---------------------------------------------------------------------------
# Dev mode: OSPREY_DEV follows the context's staging result.
# ---------------------------------------------------------------------------


def test_dev_mode_with_a_staged_wheel_earns_osprey_dev(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compose_generator, "_copy_local_framework_for_override", _stage_fake_wheel)
    service, context = _render_va(_Profile(), tmp_path, monkeypatch, dev_mode=True)
    identity = va_image_identity_for_context(va_image_identity(_Profile(), PROJECT), context)

    assert va_context_dev_wheel_staged(context)
    assert identity.build_args["OSPREY_DEV"] == "1"
    _assert_parity(identity, service)


def test_dev_mode_without_a_staged_wheel_keeps_the_pinned_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``--dev`` flag alone never relaxes the pin: no wheel, no OSPREY_DEV."""
    monkeypatch.setattr(compose_generator, "_copy_local_framework_for_override", _stage_nothing)
    service, context = _render_va(_Profile(), tmp_path, monkeypatch, dev_mode=True)
    identity = va_image_identity_for_context(va_image_identity(_Profile(), PROJECT), context)

    assert not va_context_dev_wheel_staged(context)
    assert "OSPREY_DEV" not in identity.build_args
    _assert_parity(identity, service)


def test_for_context_drops_dev_args_a_context_does_not_earn(tmp_path: Path) -> None:
    from dataclasses import replace
    from types import MappingProxyType

    base = va_image_identity(_Profile(), PROJECT)
    claimed = replace(base, build_args=MappingProxyType({**base.build_args, "OSPREY_DEV": "1"}))

    assert va_image_identity_for_context(claimed, tmp_path) == base


# ---------------------------------------------------------------------------
# The producer.
# ---------------------------------------------------------------------------


def _packaged_va_dir() -> str:
    from importlib import resources

    return str(resources.files("osprey") / "templates" / "services" / "virtual_accelerator")


def test_producer_stages_the_dockerfile_and_no_template(tmp_path: Path) -> None:
    context = stage_va_image_context(
        tmp_path / "ctx",
        dev_mode=False,
        declaration=None,
        source_dir=_packaged_va_dir(),
    )

    assert context == tmp_path / "ctx"
    assert (context / "Dockerfile").is_file()
    assert not list(context.glob("*.j2"))
    assert not va_context_dev_wheel_staged(context)


def test_producer_clears_an_earlier_runs_wheel(tmp_path: Path) -> None:
    """A context that outlives a --dev run must not keep earning OSPREY_DEV."""
    context = tmp_path / "ctx"
    stage_va_image_context(context, dev_mode=False, declaration=None, source_dir=_packaged_va_dir())
    (context / "osprey_framework-0.0.0-py3-none-any.whl").write_bytes(b"stale")

    stage_va_image_context(
        context,
        dev_mode=False,
        declaration=None,
        source_dir=_packaged_va_dir(),
        refresh=True,
    )

    assert not va_context_dev_wheel_staged(context)


def test_producer_hands_the_declaration_to_the_engine_stager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The producer stages the declaration it is given into the context it returns."""
    from osprey.deployment import engine_context

    staged: list[tuple[Path, object]] = []
    monkeypatch.setattr(
        engine_context,
        "stage_engine_packages",
        lambda context, declaration: staged.append((Path(context), declaration)),
    )
    declaration = object()

    context = stage_va_image_context(tmp_path / "ctx", dev_mode=False, declaration=declaration)

    assert staged == [(context, declaration)]


def test_identity_is_immutable() -> None:
    identity = va_image_identity(_Profile(), PROJECT)

    with pytest.raises(TypeError):
        identity.build_args["OSPREY_DEV"] = "1"  # type: ignore[index]
