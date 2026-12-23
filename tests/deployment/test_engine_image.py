"""The image a deployment's declared engines run in: had, checked, or refused by name.

:func:`osprey.deployment.engine_image.ensure_engine_image` is driven here
against a fake container runtime: every argv it would hand docker or podman is
recorded and answered by :class:`_FakeRuntime`, and a build is answered through
the captured-run seam the real build goes through. Nothing here needs docker.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml
from ruamel.yaml import YAML

from osprey.cli.build_injectors import _copy_service_templates
from osprey.cli.build_profile_deploy import DeployConfig, DeployHost, DeployRegistry
from osprey.deployment import engine_image, runtime_helper, subprocess_capture
from osprey.deployment.compose_generator import SITE_IMAGE_AXES, prepare_compose_files
from osprey.deployment.container_lifecycle import SITE_CA_CONTEXT_FILENAME
from osprey.deployment.engine_image import (
    ENGINE_IMAGE_CONTEXT,
    EngineImage,
    ensure_engine_image,
    promote_engine_image,
    read_inventory,
    va_image_identity,
)
from osprey.deployment.errors import (
    CapturedProcessError,
    DeploymentPreconditionError,
    EngineImageError,
)
from osprey_connectors.simulation.engine_runtime import parse_inventory
from osprey_connectors.simulation.engines import ENGINE_HOST_PROTOCOL
from osprey_facility.engine_packages import DECLARATION_FILE, read_declaration
from tests._scoped_stdlib import scoped

PROJECT = "proj"
REGISTRY_URL = "reg.example.org:5050/facility/profiles"
OVERRIDE_IMAGE = "my-registry/osprey-va:pinned"
ENGINE = "fixture"
DISTRIBUTION = "fixture-engine"

#: Every variable an image axis, the prebuilt switch, a site arg or the runtime
#: reads ahead of the config, so each test follows its profile alone.
_AMBIENT = (
    "OSPREY_IMAGE_REGISTRY",
    "OSPREY_IMAGE_TAG",
    "OSPREY_PREBUILT_IMAGES",
    "OSPREY_OFFLINE",
    "OSPREY_SKIP_BROWSER",
    "OSPREY_VA_IMAGE",
    "OSPREY_BUILD_CACHE_FROM",
    "OSPREY_BUILD_CACHE_TO",
    "CONTAINER_RUNTIME",
    "CI_JOB_NAME",
    *SITE_IMAGE_AXES,
)


@dataclass
class _Profile:
    """The two fields of a build profile the engine image reads."""

    config: dict[str, Any] = field(default_factory=dict)
    deploy: DeployConfig | None = None


def _registry_deploy() -> DeployConfig:
    return DeployConfig(
        ci="gitlab",
        host=DeployHost(name="deploy-host", project_path="/srv/proj", user="ops"),
        registry=DeployRegistry(url=REGISTRY_URL),
        image_source="registry",
    )


#: A registry profile on a host that builds what it cannot pull.
_REGISTRY_BUILDS = {"prebuilt_images": False}


def _inventory(
    *,
    digest: str | None,
    engines: dict[str, str] | None = None,
    declared: Sequence[str] = (DISTRIBUTION,),
    registrants: dict[str, list[str]] | None = None,
    protocol: int = ENGINE_HOST_PROTOCOL,
    osprey: str | None = None,
) -> dict[str, Any]:
    engines = {ENGINE: DISTRIBUTION} if engines is None else engines
    return {
        "protocol": protocol,
        "osprey": osprey or engine_image._installed_osprey(),
        "connectors": "1.0",
        "engines": {
            name: {
                "distribution": dist,
                "version": "1.0",
                "module": f"{dist.replace('-', '_')}.engine",
                "names": ["prepare"],
                "values": {"deckless_start_values": False},
            }
            for name, dist in engines.items()
        },
        "registrants": registrants
        if registrants is not None
        else {name: [dist] for name, dist in engines.items()},
        "declared_distributions": list(declared),
        "declaration_digest": digest,
    }


@dataclass
class _FakeRuntime:
    """Answers the argv the engine image hands the container runtime.

    ``inventories`` maps an image reference to the inventory its engine host
    prints, or to a ``(returncode, stderr)`` pair for a run that fails.
    """

    binary: str = "podman"
    inventories: dict[str, Any] = field(default_factory=dict)
    pull_fails: bool = False
    local: set[str] = field(default_factory=set)  # tags already on the host
    tag_fails: bool = False
    build_output: str | None = None  # a failing build's output
    built_inventory: Callable[[str], Any] | None = None
    calls: list[list[str]] = field(default_factory=list)
    builds: list[list[str]] = field(default_factory=list)

    def run(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        self.calls.append(argv)
        assert argv[0] == self.binary, f"runtime argv not from the resolver: {argv}"
        verb = argv[1]
        if verb == "pull":
            if self.pull_fails:
                return subprocess.CompletedProcess(argv, 1, "", "manifest unknown")
            return subprocess.CompletedProcess(argv, 0, "pulled\n", "")
        if verb == "image" and argv[2] == "inspect":
            found = argv[3] in self.local
            return subprocess.CompletedProcess(argv, 0 if found else 1, "", "no such image")
        if verb == "tag":
            if self.tag_fails:
                return subprocess.CompletedProcess(argv, 1, "", "tag refused")
            return subprocess.CompletedProcess(argv, 0, "", "")
        if verb == "run":
            # ... <image> python -m <engine host> --inventory
            image = argv[-5]
            answer = self.inventories.get(image)
            if answer is None:
                return subprocess.CompletedProcess(argv, 125, "", f"Unable to find image {image}")
            if isinstance(answer, tuple):
                return subprocess.CompletedProcess(argv, answer[0], "", answer[1])
            return subprocess.CompletedProcess(argv, 0, "noise\n" + json.dumps(answer) + "\n", "")
        raise AssertionError(f"unexpected runtime call {argv}")

    def captured(self, cmd: Sequence[str], *, spool_name: str, repo_root: Any, **_: Any) -> None:
        cmd = list(cmd)
        assert cmd[0] == self.binary
        context = Path(cmd[-1])
        self.builds.append(cmd)
        # What the build saw in its context, recorded while the build runs.
        self.saw_site_ca = (context / SITE_CA_CONTEXT_FILENAME).is_file()
        if self.build_output is not None:
            spool = Path(repo_root) / "var" / "logs" / f"{spool_name}.log"
            spool.parent.mkdir(parents=True, exist_ok=True)
            spool.write_text(self.build_output)
            raise CapturedProcessError(cmd, 1, spool)
        ref = cmd[cmd.index("-t") + 1]
        digest = (context / "engine-packages" / "digest").read_text().strip()
        self.inventories[ref] = (
            self.built_inventory(digest) if self.built_inventory else _inventory(digest=digest)
        )


@pytest.fixture(autouse=True)
def _neutral_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in _AMBIENT:
        monkeypatch.delenv(name, raising=False)
    # A declaration outside git takes its cutoff from a stamp kept here.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    engine_image._warned_skews.clear()


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> _FakeRuntime:
    runtime = _FakeRuntime()
    monkeypatch.setattr(
        runtime_helper, "get_runtime_command", lambda _c=None: [runtime.binary, "compose"]
    )
    monkeypatch.setattr(engine_image, "_run", runtime.run)
    monkeypatch.setattr(subprocess_capture, "run_captured", runtime.captured)
    return runtime


@pytest.fixture
def repo(tmp_path: Path):
    """A deployment repo whose machine root declares one index package."""
    root = tmp_path / "repo"
    file = root / DECLARATION_FILE
    file.parent.mkdir(parents=True)
    file.write_text(yaml.safe_dump({"packages": [{"requirement": f"{DISTRIBUTION}==1.0"}]}))
    declaration = read_declaration(root)
    assert declaration is not None
    return root, declaration


def _ensure(repo, profile: _Profile | None = None, **kwargs: Any) -> EngineImage:
    root, declaration = repo
    return ensure_engine_image(
        root,
        profile or _Profile(),
        declaration,
        dev_mode=False,
        project_name=PROJECT,
        **kwargs,
    )


def _digest(repo) -> str:
    return engine_image._declared(repo[1]).digest


def _verbs(fake: _FakeRuntime) -> list[str]:
    return [call[1] for call in fake.calls]


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def test_override_uses_the_named_image_and_builds_nothing(fake: _FakeRuntime, repo) -> None:
    fake.inventories[OVERRIDE_IMAGE] = _inventory(digest=None)
    profile = _Profile(config={"services.virtual_accelerator.image": OVERRIDE_IMAGE})

    image = _ensure(repo, profile)

    assert (image.ref, image.mode) == (OVERRIDE_IMAGE, "override")
    assert fake.builds == []
    assert _verbs(fake) == ["run"]
    assert not (repo[0] / ENGINE_IMAGE_CONTEXT).exists()


def test_build_tags_the_image_by_its_declaration_digest(fake: _FakeRuntime, repo) -> None:
    image = _ensure(repo)
    identity = va_image_identity(_Profile(), PROJECT)

    digest = _digest(repo)
    assert image.mode == "build"
    assert image.ref == f"{identity.tag}-engines-{digest[:12]}"
    assert image.inventory.declaration_digest == digest
    (cmd,) = fake.builds
    assert cmd[:4] == ["podman", "build", "-t", image.ref]
    context = repo[0] / ENGINE_IMAGE_CONTEXT
    assert cmd[-1] == str(context)
    assert cmd[cmd.index("-f") + 1] == str(context / "Dockerfile")
    for name, value in identity.build_args.items():
        assert f"{name}={value}" in cmd
    assert (context / "engine-packages" / "declaration.json").is_file()
    # The served tag is untouched until the promotion.
    assert not any(call[1] == "tag" for call in fake.calls)


def test_build_passes_site_flags_once_and_clears_the_staged_ca(
    fake: _FakeRuntime, repo, tmp_path: Path
) -> None:
    ca = tmp_path / "site-ca.pem"
    ca.write_text("-----BEGIN CERTIFICATE-----\n")
    profile = _Profile(
        config={
            "images.site_ca": str(ca),
            "images.pip_index_url": "https://pypi.site.example/simple",
            "images.platform": "linux/amd64",
        }
    )

    image = _ensure(repo, profile)

    (cmd,) = fake.builds
    assert cmd.count(f"OSPREY_SITE_CA={SITE_CA_CONTEXT_FILENAME}") == 1
    assert cmd.count("PIP_INDEX_URL=https://pypi.site.example/simple") == 1
    assert cmd[cmd.index("--platform") + 1] == "linux/amd64"
    assert fake.saw_site_ca, "the site CA is staged while the build runs"
    assert not (repo[0] / ENGINE_IMAGE_CONTEXT / SITE_CA_CONTEXT_FILENAME).exists()
    run = next(call for call in fake.calls if call[1] == "run" and image.ref in call)
    assert run[run.index("--platform") + 1] == "linux/amd64"


def test_build_cache_flags_reach_a_docker_build(
    fake: _FakeRuntime, repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.binary = "docker"
    monkeypatch.setenv("OSPREY_BUILD_CACHE_FROM", "type=registry,ref=cache/{key}")

    _ensure(repo)

    (cmd,) = fake.builds
    assert cmd[cmd.index("--cache-from") + 1] == "type=registry,ref=cache/virtual_accelerator"


def test_promote_retags_the_built_image_to_the_identity_tag(fake: _FakeRuntime, repo) -> None:
    image = _ensure(repo)
    identity = va_image_identity(_Profile(), PROJECT)

    promote_engine_image(image)

    assert fake.calls[-1] == ["podman", "tag", image.ref, identity.tag]


@pytest.mark.parametrize("mode", ["prebuilt", "override"])
def test_promote_leaves_a_pulled_or_override_image_alone(fake: _FakeRuntime, mode: str) -> None:
    image = EngineImage("x:y", mode, parse_inventory(_inventory(digest=None)), "podman")
    promote_engine_image(image)
    assert fake.calls == []


def test_registry_image_with_the_declaration_is_pulled_not_built(fake: _FakeRuntime, repo) -> None:
    profile = _Profile(deploy=_registry_deploy())
    tag = va_image_identity(profile, PROJECT).tag
    fake.inventories[tag] = _inventory(digest=_digest(repo))

    image = _ensure(repo, profile)

    assert (image.ref, image.mode) == (tag, "prebuilt")
    assert _verbs(fake) == ["pull", "run"]
    assert fake.builds == []


def test_force_build_skips_the_pull(fake: _FakeRuntime, repo) -> None:
    profile = _Profile(deploy=_registry_deploy())

    image = _ensure(repo, profile, force_build=True)

    assert image.mode == "build"
    assert "pull" not in _verbs(fake)


def test_registry_falls_back_to_a_build_when_the_pull_fails(fake: _FakeRuntime, repo) -> None:
    fake.pull_fails = True
    profile = _Profile(config=dict(_REGISTRY_BUILDS), deploy=_registry_deploy())

    image = _ensure(repo, profile)

    assert image.mode == "build"
    assert len(fake.builds) == 1


def test_registry_falls_back_to_a_build_on_another_digest(fake: _FakeRuntime, repo) -> None:
    profile = _Profile(config=dict(_REGISTRY_BUILDS), deploy=_registry_deploy())
    fake.inventories[va_image_identity(profile, PROJECT).tag] = _inventory(digest="0" * 64)

    image = _ensure(repo, profile)

    assert image.mode == "build"


def test_prebuilt_refuses_when_the_pull_fails(fake: _FakeRuntime, repo) -> None:
    fake.pull_fails = True
    profile = _Profile(deploy=_registry_deploy())

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo, profile)

    assert "could not be pulled" in caught.value.reason
    assert "manifest unknown" in caught.value.reason
    assert "prebuilt" in caught.value.remedy
    assert fake.builds == []


def test_prebuilt_uses_a_side_loaded_tag_when_the_pull_fails(fake: _FakeRuntime, repo) -> None:
    fake.pull_fails = True
    profile = _Profile(deploy=_registry_deploy())
    tag = va_image_identity(profile, PROJECT).tag
    fake.local.add(tag)
    fake.inventories[tag] = _inventory(digest=_digest(repo))

    image = _ensure(repo, profile)

    assert (image.ref, image.mode) == (tag, "prebuilt")
    assert _verbs(fake) == ["pull", "image", "run"]
    assert fake.builds == []


def test_prebuilt_refuses_a_side_loaded_tag_of_another_digest(fake: _FakeRuntime, repo) -> None:
    fake.pull_fails = True
    profile = _Profile(deploy=_registry_deploy())
    tag = va_image_identity(profile, PROJECT).tag
    fake.local.add(tag)
    fake.inventories[tag] = _inventory(digest="0" * 64)

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo, profile)

    assert "000000000000" in caught.value.reason
    assert fake.builds == []


def test_prebuilt_refuses_a_pulled_image_without_a_readable_inventory(
    fake: _FakeRuntime, repo
) -> None:
    profile = _Profile(deploy=_registry_deploy())
    fake.inventories[va_image_identity(profile, PROJECT).tag] = (1, "boom")

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo, profile)

    assert "boom" in caught.value.reason
    assert fake.builds == []


def test_registry_builds_when_the_pulled_inventory_is_unreadable(fake: _FakeRuntime, repo) -> None:
    profile = _Profile(config=dict(_REGISTRY_BUILDS), deploy=_registry_deploy())
    fake.inventories[va_image_identity(profile, PROJECT).tag] = (1, "boom")

    image = _ensure(repo, profile)

    assert image.mode == "build"
    assert len(fake.builds) == 1


def test_registry_does_not_fall_back_to_a_side_loaded_tag(fake: _FakeRuntime, repo) -> None:
    fake.pull_fails = True
    profile = _Profile(config=dict(_REGISTRY_BUILDS), deploy=_registry_deploy())
    fake.local.add(va_image_identity(profile, PROJECT).tag)

    image = _ensure(repo, profile)

    assert image.mode == "build"
    assert "image" not in _verbs(fake)


def test_promote_refuses_a_failed_retag_naming_both(fake: _FakeRuntime, repo) -> None:
    image = _ensure(repo)
    identity = va_image_identity(_Profile(), PROJECT)
    fake.tag_fails = True

    with pytest.raises(EngineImageError) as caught:
        promote_engine_image(image)

    assert image.ref in caught.value.reason
    assert identity.tag in caught.value.reason
    assert "tag refused" in caught.value.reason


def test_a_hung_runtime_command_is_refused_naming_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(argv: Sequence[str], **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired(list(argv), kwargs["timeout"])

    scoped(monkeypatch, engine_image, "subprocess", run=hang)

    with pytest.raises(EngineImageError) as caught:
        engine_image._run(["podman", "pull", "reg/x:y"])

    assert "podman pull reg/x:y" in caught.value.reason


def test_prebuilt_refuses_another_declaration_digest(fake: _FakeRuntime, repo) -> None:
    profile = _Profile(deploy=_registry_deploy())
    fake.inventories[va_image_identity(profile, PROJECT).tag] = _inventory(digest="0" * 64)

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo, profile)

    assert "000000000000" in caught.value.reason
    assert _digest(repo)[:12] in caught.value.reason
    assert DECLARATION_FILE in caught.value.reason
    assert fake.builds == []


# ---------------------------------------------------------------------------
# The identity tag is the image the render serves.
# ---------------------------------------------------------------------------


def _render_image(profile: _Profile, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """The image the rendered VA fragment falls back to for *profile*."""
    from osprey.cli.build_profile_archiver import _expand_dotted
    from osprey.cli.build_profile_deploy import build_lint_view

    out = tmp_path / "render"
    out.mkdir()
    config = _expand_dotted(build_lint_view(profile.deploy, profile.config, PROJECT, groups=()))
    va_block = {"path": "./services/virtual_accelerator", "port": 5064}
    va_block.update(config.get("services", {}).get("virtual_accelerator") or {})
    config.update(
        {
            "project_name": PROJECT,
            "project_root": str(out),
            "build_dir": str(out / "build"),
            "system": {"timezone": "UTC"},
            "services": {"virtual_accelerator": va_block},
            "deployed_services": ["virtual_accelerator"],
        }
    )
    with (out / "config.yml").open("w", encoding="utf-8") as handle:
        YAML().dump(config, handle)
    _copy_service_templates(out)
    monkeypatch.chdir(out)
    prepare_compose_files(str(out / "config.yml"), dev_mode=False)
    compose = out / "build" / "services" / "virtual_accelerator" / "docker-compose.yml"
    line = yaml.safe_load(compose.read_text())["services"]["virtual-accelerator"]["image"]
    prefix = "${OSPREY_VA_IMAGE:-"
    assert line.startswith(prefix) and line.endswith("}"), line
    return line[len(prefix) : -1]


@pytest.mark.parametrize("name", ["local", "registry", "override"])
def test_the_image_the_engines_run_in_is_the_rendered_compose_image(
    name: str, fake: _FakeRuntime, repo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = {
        "local": _Profile(),
        "registry": _Profile(deploy=_registry_deploy()),
        "override": _Profile(config={"services.virtual_accelerator.image": OVERRIDE_IMAGE}),
    }[name]
    identity = va_image_identity(profile, PROJECT)
    fake.inventories[identity.image] = _inventory(digest=_digest(repo))

    image = _ensure(repo, profile)
    promote_engine_image(image)
    served = fake.calls[-1][3] if image.mode == "build" else image.ref

    rendered = _render_image(profile, tmp_path, monkeypatch)
    assert served == identity.image == rendered
    assert image.mode == {"local": "build", "registry": "prebuilt", "override": "override"}[name]


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def _override(fake: _FakeRuntime, inventory: Any) -> _Profile:
    fake.inventories[OVERRIDE_IMAGE] = inventory
    return _Profile(config={"services.virtual_accelerator.image": OVERRIDE_IMAGE})


def test_refuses_an_image_missing_the_declared_distribution(fake: _FakeRuntime, repo) -> None:
    profile = _override(
        fake, _inventory(digest=None, engines={"pyat": "osprey-framework"}, declared=())
    )

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo, profile)

    assert DISTRIBUTION in caught.value.reason
    assert DECLARATION_FILE in caught.value.reason
    assert "services.virtual_accelerator.image" in caught.value.remedy


def test_refuses_a_declaration_registering_no_engine(fake: _FakeRuntime, repo) -> None:
    fake.built_inventory = lambda digest: _inventory(
        digest=digest, engines={"pyat": "osprey-framework"}
    )

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo)

    assert "register no engine" in caught.value.reason
    assert DECLARATION_FILE in caught.value.reason


def test_an_image_of_another_declaration_does_not_lend_its_engines(
    fake: _FakeRuntime, repo
) -> None:
    profile = _override(
        fake,
        _inventory(
            digest="0" * 64,
            engines={"other": "other-engine"},
            declared=(DISTRIBUTION, "other-engine"),
        ),
    )

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo, profile)

    assert "register no engine" in caught.value.reason


def test_refuses_an_engine_name_two_distributions_register(fake: _FakeRuntime, repo) -> None:
    fake.built_inventory = lambda digest: _inventory(
        digest=digest, registrants={ENGINE: [DISTRIBUTION, "other-engine"]}
    )

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo)

    assert f"engine '{ENGINE}'" in caught.value.reason
    assert DISTRIBUTION in caught.value.reason
    assert "other-engine" in caught.value.reason


def test_refuses_a_failed_install_with_its_tail(fake: _FakeRuntime, repo) -> None:
    lines = [f"step {n}" for n in range(40)]
    lines.append(
        "ERROR: the engine packages would change distributions the image carries "
        "(carried -> installed): numpy 2.1.0 -> 1.26.4"
    )
    fake.build_output = "\n".join(lines)

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo)

    assert "numpy 2.1.0 -> 1.26.4" in caught.value.reason
    assert "step 0\n" not in caught.value.reason, "only the tail is quoted"
    assert "did not build" in caught.value.reason
    assert "build-engine-image" in caught.value.remedy
    assert not any(call[1] == "tag" for call in fake.calls)


def test_refuses_an_image_without_an_engine_host(fake: _FakeRuntime, repo) -> None:
    profile = _override(
        fake,
        (1, "/usr/local/bin/python: No module named osprey_connectors.simulation._engine_host"),
    )

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo, profile)

    assert "has no engine host" in caught.value.reason
    assert "older than" in caught.value.reason
    assert "osprey build" in caught.value.remedy
    assert "services.virtual_accelerator.image" in caught.value.remedy


def test_refuses_another_engine_host_protocol_naming_both(fake: _FakeRuntime, repo) -> None:
    profile = _override(fake, _inventory(digest=None, protocol=ENGINE_HOST_PROTOCOL + 1))

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo, profile)

    assert f"protocol {ENGINE_HOST_PROTOCOL + 1}" in caught.value.reason
    assert f"protocol {ENGINE_HOST_PROTOCOL}" in caught.value.reason


def _no_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_config: Any = None) -> list[str]:
        raise RuntimeError("No container runtime found (docker or podman)")

    monkeypatch.setattr(runtime_helper, "get_runtime_command", refuse)


def test_refuses_without_a_container_runtime_naming_the_declaration(
    fake: _FakeRuntime, repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_runtime(monkeypatch)

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo)

    assert DECLARATION_FILE in caught.value.reason
    assert "no container runtime" in caught.value.reason
    assert "Docker or Podman" in caught.value.remedy
    assert fake.calls == [] and fake.builds == []


@pytest.mark.usefixtures("fake")
def test_in_the_scaffolded_pipeline_no_runtime_asks_for_the_scaffold(
    repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_runtime(monkeypatch)
    monkeypatch.setenv("CI_JOB_NAME", "render-build")

    with pytest.raises(EngineImageError) as caught:
        _ensure(repo)

    assert "re-run `osprey scaffold ci`" in caught.value.remedy


def test_an_osprey_version_skew_warns_once(
    fake: _FakeRuntime, repo, caplog: pytest.LogCaptureFixture
) -> None:
    profile = _override(fake, _inventory(digest=None, osprey="1999.1.0"))

    with caplog.at_level(logging.WARNING, logger=engine_image.__name__):
        _ensure(repo, profile)
        _ensure(repo, profile)

    warned = [r.getMessage() for r in caplog.records if "1999.1.0" in r.getMessage()]
    assert len(warned) == 1
    assert f"installed osprey is {engine_image._installed_osprey()}" in warned[0]
    assert "Re-run `osprey build`" in warned[0]


def test_the_error_is_a_deploy_precondition() -> None:
    error = EngineImageError("why", "what to do")

    assert isinstance(error, DeploymentPreconditionError)
    assert error.head == f"{EngineImageError.summary}: why"
    assert "→ what to do" in str(error)


@pytest.mark.usefixtures("fake")
def test_read_inventory_refuses_unreadable_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        engine_image,
        "_run",
        lambda argv: subprocess.CompletedProcess(list(argv), 0, "not json\n", ""),
    )

    with pytest.raises(EngineImageError, match="unreadable"):
        read_inventory("img:1", platform=None, runtime="podman")


def test_osprey_va_image_is_never_read(
    fake: _FakeRuntime, repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OSPREY_VA_IMAGE", "somewhere/else:latest")

    image = _ensure(repo)

    assert "somewhere/else" not in image.ref
    assert all("somewhere/else:latest" not in arg for call in fake.calls for arg in call)
