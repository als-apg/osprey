"""A real ``osprey build`` stages CANOPY into its render, never into the repo root.

The demo preset's ``pre_build`` step is the text every deployment's own
``profile.yml`` carries (``"{python}" -m osprey.integrations.canopy.stage``).
Run by the build with a payload named and staging on, it writes the payload and
the two wheels into the render being built, so after the swap they sit at
``build/canopy_payload/`` and ``build/*.whl``; every image context gets a copy
at its own root. The sidecar finds the payload from every rendered config.
"""

from __future__ import annotations

import io
import logging
import shutil
import tomllib
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli import build_cmd
from osprey.cli.build_cmd import _stage_canopy_into_image, build
from osprey.cli.build_profile_merge import _load_preset_raw
from osprey.integrations.canopy import PAYLOAD_DIRNAME
from osprey.integrations.canopy.sidecar import CanopySidecar
from osprey.integrations.canopy.stage import CHECK_ENV, PAYLOAD_ENV, STAGED_FILENAME
from tests._builds import init_project
from tests.fixtures.lifecycle_repo import EXEMPLAR_DIRNAME, build_exemplar_repo
from tests.integrations.canopy.test_stage import CANOPY_WHEEL, PYDM_WHEEL, make_payload

STALE_WHEEL = "canopy-0.1.0-py3-none-any.whl"
STALE_TEXT = "an older build's copy\n"


def _is_canopy(name: str) -> bool:
    folded = name.casefold()
    return folded == PAYLOAD_DIRNAME or (
        folded.endswith(".whl") and folded.startswith(("canopy-", "pydmconverter-"))
    )


def _canopy_entries(directory: Path) -> list[str]:
    return sorted(entry.name for entry in directory.iterdir() if _is_canopy(entry.name))


def _canopy_enabled(config: Path) -> bool:
    panels = yaml.safe_load(config.read_text())["web"]["panels"]
    return bool(panels.get("canopy", {}).get("enabled"))


def _record_installs(patch: pytest.MonkeyPatch) -> list[tuple[list[str], list[str]]]:
    """Replace the project venv with a record of what it was asked to install.

    Each entry is the CANOPY wheels installed and the CANOPY entries of the
    dependencies the build records.
    """
    seen: list[tuple[list[str], list[str]]] = []

    def fake_venv(_project_path: Path, plan: Any) -> None:
        installed = [
            dep for dep in plan.install_deps or plan.extra_deps if _is_canopy(Path(dep).name)
        ]
        assert all(Path(dep).is_file() for dep in installed), "installed while still staged"
        recorded = [dep for dep in plan.extra_deps if _is_canopy(dep.split("/")[-1])]
        seen.append(([Path(dep).name for dep in installed], recorded))

    patch.setattr("osprey.cli.build_environment.source_lock_constraints", lambda spec: None)
    patch.setattr(build_cmd, "_create_project_venv", fake_venv)
    return seen


class _Built(NamedTuple):
    """The staged build, the payload it was given, what it said and what it installed."""

    repo: Path
    payload: Path
    output: str
    installs: list[tuple[list[str], list[str]]]


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> _Built:
    """The exemplar built with a payload staged; read only.

    Its repo root holds the payload and the wheel an older build left there.
    """
    base = tmp_path_factory.mktemp("built")
    repo = build_exemplar_repo(base / EXEMPLAR_DIRNAME)
    (repo / PAYLOAD_DIRNAME).mkdir()
    (repo / PAYLOAD_DIRNAME / "stale.txt").write_text(STALE_TEXT)
    (repo / STALE_WHEEL).write_bytes(b"stale wheel")
    payload = make_payload(base / "payload")
    logged = io.StringIO()
    handler = logging.StreamHandler(logged)
    logging.getLogger().addHandler(handler)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.delenv(CHECK_ENV, raising=False)
            patch.setenv(PAYLOAD_ENV, str(payload))
            installs = _record_installs(patch)
            result = CliRunner().invoke(build, ["--repo", str(repo)])
    finally:
        logging.getLogger().removeHandler(handler)
    assert result.exit_code == 0, result.output
    return _Built(repo, payload, result.output + logged.getvalue(), installs)


def _image_contexts(repo: Path) -> list[Path]:
    contexts = sorted(path for path in (repo / "build" / ".image").iterdir() if path.is_dir())
    assert len(contexts) > 1, "the deployment's image and at least one render's"
    return contexts


# --------------------------------------------------------------------------- #
# Where the build puts what it stages
# --------------------------------------------------------------------------- #


def test_the_staging_step_puts_nothing_at_the_deployment_root(built) -> None:
    repo = built.repo
    assert _canopy_entries(repo) == sorted([PAYLOAD_DIRNAME, STALE_WHEEL])
    left = repo / PAYLOAD_DIRNAME
    assert [(p.name, p.read_text()) for p in left.iterdir()] == [("stale.txt", STALE_TEXT)]
    assert (repo / STALE_WHEEL).read_bytes() == b"stale wheel"
    assert not (repo / ".canopy_payload.staging").exists()


def test_the_render_holds_the_payload_and_the_wheels(built) -> None:
    repo, payload = built.repo, built.payload
    rendered = repo / "build"
    assert _canopy_entries(rendered) == sorted([CANOPY_WHEEL, PAYLOAD_DIRNAME, PYDM_WHEEL])
    assert (rendered / PAYLOAD_DIRNAME / STAGED_FILENAME).read_bytes() == (
        payload / STAGED_FILENAME
    ).read_bytes()
    assert _canopy_enabled(rendered / "config.yml")


def test_every_image_context_holds_the_wheels_and_the_payload(built) -> None:
    repo, payload = built.repo, built.payload
    for context in _image_contexts(repo):
        assert _canopy_entries(context) == sorted([CANOPY_WHEEL, PAYLOAD_DIRNAME, PYDM_WHEEL])
        assert (context / CANOPY_WHEEL).read_bytes() == (payload / CANOPY_WHEEL).read_bytes()
        assert (context / PAYLOAD_DIRNAME / "viewer" / "index.html").is_file()
        assert not list((context / PAYLOAD_DIRNAME).rglob("*.whl"))


def test_only_the_deployment_image_installs_the_wheels_from_its_context_root(built) -> None:
    """A login's image is built FROM the deployment's, which installs every package (#3322)."""
    repo = built.repo
    project = yaml.safe_load((repo / "build" / "config.yml").read_text())["project_name"]
    for context in _image_contexts(repo):
        installs = "*.wh[l]" in (context / "build" / "Dockerfile").read_text()
        assert installs == (context.name == project), context.name


# --------------------------------------------------------------------------- #
# The sidecar finds the payload from every rendered config
# --------------------------------------------------------------------------- #


def _sidecar_payload(config: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    assert config.is_file()
    monkeypatch.setenv("OSPREY_CONFIG", str(config))
    return CanopySidecar(config.parent / "agent-data", "", None).payload_dir


def test_the_host_sidecar_finds_the_payload_from_the_deployment_render(
    built, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = built.repo
    found = _sidecar_payload(repo / "build" / "config.yml", monkeypatch)
    assert found == repo / "build" / PAYLOAD_DIRNAME


def test_the_host_sidecar_finds_the_payload_from_a_tier_render(
    built, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = built.repo
    tier_configs = sorted((repo / "build").glob(f"{EXEMPLAR_DIRNAME}-*/config.yml"))
    assert tier_configs
    for config in tier_configs:
        assert _sidecar_payload(config, monkeypatch) == repo / "build" / PAYLOAD_DIRNAME


def test_the_image_sidecar_finds_the_payload_at_its_context_root(
    built, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = built.repo
    for context in _image_contexts(repo):
        found = _sidecar_payload(context / "build" / "config.yml", monkeypatch)
        assert found == context / PAYLOAD_DIRNAME


# --------------------------------------------------------------------------- #
# Root copies an older build left behind
# --------------------------------------------------------------------------- #


def test_stale_root_copies_never_reach_an_image(built) -> None:
    for context in _image_contexts(built.repo):
        assert _canopy_entries(context) == sorted([CANOPY_WHEEL, PAYLOAD_DIRNAME, PYDM_WHEEL])
        assert not (context / PAYLOAD_DIRNAME / "stale.txt").exists()
    assert STALE_WHEEL in built.output, "the root warning names the leftover"


# --------------------------------------------------------------------------- #
# A panel kept with nothing staged
# --------------------------------------------------------------------------- #


def _small_repo(root: Path, pre_build: list[dict[str, Any]]) -> Path:
    """A hello-world repo that shows the panel and runs *pre_build*."""
    repo = init_project(root.parent, "hello-world", root.name)
    profile = repo / "profile.yml"
    body = profile.read_text()
    assert body.count("\nweb_panels: []") == 1 and "\nlifecycle:" not in body
    profile.write_text(
        body.replace("\nweb_panels: []", "\nweb_panels: [canopy]")
        + yaml.safe_dump({"lifecycle": {"pre_build": pre_build}})
    )
    return repo


def test_a_build_whose_pre_build_stages_nothing_for_a_kept_panel_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    repo = _small_repo(tmp_path / "small", [{"name": "nothing", "run": "true"}])
    monkeypatch.delenv(CHECK_ENV, raising=False)
    monkeypatch.setenv(PAYLOAD_ENV, str(make_payload(tmp_path / "payload")))

    result = CliRunner().invoke(build, ["--repo", str(repo), "--skip-deps"])

    assert result.exit_code != 0
    assert "pre_build staged none" in result.output + caplog.text
    assert not (repo / "build" / "config.yml").exists()


# --------------------------------------------------------------------------- #
# The image copy beside the ``osprey up --dev`` framework wheel
# --------------------------------------------------------------------------- #


def test_the_image_copy_leaves_the_dev_framework_wheel_alone(tmp_path: Path) -> None:
    stage_dir = make_payload(tmp_path / "stage" / "src").parent
    source = stage_dir / "src"
    (stage_dir / PAYLOAD_DIRNAME).mkdir()
    (stage_dir / PAYLOAD_DIRNAME / STAGED_FILENAME).write_text("{}")
    for wheel in (CANOPY_WHEEL, PYDM_WHEEL):
        shutil.copy2(source / wheel, stage_dir / wheel)
    image = tmp_path / "image"
    image.mkdir()
    framework = image / "osprey_framework-2026.9.0-py3-none-any.whl"
    framework.write_bytes(b"dev")
    (image / STALE_WHEEL).write_bytes(b"stale")

    _stage_canopy_into_image(stage_dir, image)

    assert framework.read_bytes() == b"dev"
    assert sorted(p.name for p in image.glob("*.whl")) == sorted(
        [CANOPY_WHEEL, PYDM_WHEEL, framework.name]
    )
    assert (image / PAYLOAD_DIRNAME / STAGED_FILENAME).is_file()


def test_the_image_copy_with_nothing_staged_adds_no_canopy(tmp_path: Path) -> None:
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    image = tmp_path / "image"
    image.mkdir()
    (image / PAYLOAD_DIRNAME).mkdir()
    (image / STALE_WHEEL).write_bytes(b"stale")

    _stage_canopy_into_image(stage_dir, image)

    assert _canopy_entries(image) == []


# --------------------------------------------------------------------------- #
# The project environment a host ``osprey web`` runs CANOPY from
# --------------------------------------------------------------------------- #


def test_a_staged_build_installs_the_wheels_into_the_project_venv(built) -> None:
    """The host venv installs the staged pair in its one resolve.

    The record and the image's install line do not name them: the image
    installs the same pair from its context root.
    """
    ((installed, recorded),) = built.installs
    assert installed == sorted([CANOPY_WHEEL, PYDM_WHEEL])
    assert recorded == []


def test_a_build_with_nothing_staged_installs_no_canopy_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo, _path = _load_preset_raw("demo")
    repo = _small_repo(tmp_path / "small", demo["lifecycle"]["pre_build"])
    monkeypatch.delenv(PAYLOAD_ENV, raising=False)
    installs = _record_installs(monkeypatch)

    result = CliRunner().invoke(build, ["--repo", str(repo)])

    assert result.exit_code == 0, result.output
    assert installs == [([], [])]


def test_the_staged_wheels_join_the_one_install_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from osprey.cli.build_environment import _create_project_venv, _plan_project_venv
    from osprey.cli.build_profile import BuildProfile, EnvironmentConfig
    from tests._scoped_stdlib import scoped

    monkeypatch.setenv("UV", "/opt/bin/uv")
    wheels = [tmp_path / CANOPY_WHEEL, tmp_path / PYDM_WHEEL]
    profile = BuildProfile(
        name="test",
        dependencies=["numpy>=1.24"],
        osprey_install="osprey-framework==2026.10.1",
        environment=EnvironmentConfig(),
    )
    plan = _plan_project_venv(profile, (), install=True, staged_wheels=wheels)
    calls: list[list[str]] = []

    def run(cmd: list[str], **_kw) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    scoped(monkeypatch, "osprey.cli.build_environment", "subprocess", run=run)
    project = tmp_path / "build"
    project.mkdir()
    _create_project_venv(project, plan)

    (install,) = [cmd for cmd in calls if "install" in cmd]
    assert plan.osprey_spec in install and "numpy>=1.24" in install
    assert all(str(wheel) in install for wheel in wheels)
    assert plan.extra_deps == ["numpy>=1.24"]
    # The record's comments name the interpreter's path, which may hold any word:
    # what it declares is read, never its text.
    record = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    assert record["project"]["dependencies"] == [plan.osprey_spec, "numpy>=1.24"]
    assert "canopy" not in repr(record).casefold()
