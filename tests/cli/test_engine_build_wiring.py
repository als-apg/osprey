"""``osprey build`` reaches a machine's declared engines in the engine image, or refuses.

A deployment whose machine declares engine packages (``simulation/engines.yaml``)
builds with the declared engines bound for the facility build and every render:
the build has the engine image (:mod:`osprey.deployment.engine_image`), stages the
VA build context with the same producer the image was built from, writes
``engine-packages.json`` beside every ``facility.json`` and promotes the image to
the served tag only after the swap. A deployment declaring nothing builds as
before, with no container runtime.

The container runtime is the fake of ``tests/deployment/test_engine_image.py``:
every argv is recorded and answered, and the image build is answered through
the captured-run seam. Nothing here needs docker.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli.build_profile_deploy import declared_engine_serving_errors
from osprey.deployment import engine_image, subprocess_capture
from osprey.deployment.engine_image import (
    ENGINE_IMAGE_CONTEXT,
    ENGINE_RECORD_FILE,
    EngineImage,
    bind_declared_engines,
    engine_route_for,
)
from osprey.deployment.errors import EngineImageError
from osprey.deployment.wheel_build import refuse_dependency_engines_installed
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.simulation.engine_runtime import (
    OSPREY_DISTRIBUTIONS,
    bound_route,
    parse_inventory,
)
from osprey_facility import FACILITY_FILE
from osprey_facility.engine_packages import DECLARATION_FILE, read_declaration
from osprey_facility.roots import FacilityRoots
from tests._preset_data import bundle_source_root
from tests.deployment.test_engine_image import _AMBIENT, _FakeRuntime, _inventory

PROJECT = "repo"
ENGINE = "fixture"
DISTRIBUTION = "fixture-engine"

#: What a hand-written profile states to build at all (as in test_va_build_step).
POSTURE_FLOOR = {
    "control_system.type": "virtual_accelerator",
    "control_system.connector.virtual_accelerator.serving": "in_process",
    "archiver.type": "mock_archiver",
    "approval.enabled": False,
    "approval.default_policy": "always",
    "hooks.debug": False,
    "services.postgresql.path": "./services/postgresql",
    "deployed_services": ["postgresql"],
    "system.timezone": "UTC",
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _neutralise(patch: pytest.MonkeyPatch, cache: Path) -> None:
    for name in (*_AMBIENT, engine_image.FORCE_ENGINE_BUILD_ENV):
        patch.delenv(name, raising=False)
    # A declaration outside git takes its cutoff from a stamp kept here.
    patch.setenv("XDG_CACHE_HOME", str(cache))
    patch.setenv("CBORG_API_KEY", "test-key")
    engine_image._warned_skews.clear()
    engine_image._declared_memo.clear()


def _fake_runtime(patch: pytest.MonkeyPatch) -> _FakeRuntime:
    runtime = _FakeRuntime()
    patch.setattr(engine_image, "_runtime", lambda _config, _declaration: runtime.binary)
    patch.setattr(engine_image, "_run", runtime.run)
    patch.setattr(subprocess_capture, "run_captured", runtime.captured)
    return runtime


@pytest.fixture(autouse=True)
def _neutral_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _neutralise(monkeypatch, tmp_path / "xdg-cache")


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> _FakeRuntime:
    """The container runtime, faked for the engine image alone."""
    return _fake_runtime(monkeypatch)


def _write_repo(root: Path, *, declare: bool = True, extra: dict[str, Any] | None = None) -> Path:
    """A deployment repo on the demo tree, deploying the VA, optionally declaring an engine."""
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(bundle_source_root(), root, dirs_exist_ok=True)
    profile: dict[str, Any] = {
        "name": "Engine Wiring Test",
        "project_name": PROJECT,
        "provider": "cborg",
        "model": "claude-haiku-4-5",
        "channel_finder_mode": "hierarchical",
        "config": dict(POSTURE_FLOOR),
        "virtual_accelerator": {"port": 5064},
    }
    profile.update(extra or {})
    (root / "profile.yml").write_text(yaml.dump(profile, default_flow_style=False))
    if declare:
        file = _machine(root) / DECLARATION_FILE
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(yaml.safe_dump({"packages": [{"requirement": f"{DISTRIBUTION}==1.0"}]}))
    return root


def _machine(root: Path) -> Path:
    return root / repo_layout.entry("facility").path


def _invoke(root: Path, *args: str, env: Mapping[str, str] | None = None) -> Result:
    from osprey.cli.main import cli

    return CliRunner().invoke(
        cli,
        ["build", "--repo", str(root), "--skip-deps", "--skip-lifecycle", *args],
        env=dict(env or {}),
    )


def _ok(result: Result) -> None:
    assert result.exit_code == 0, (
        f"build failed (exit={result.exit_code})\n--- output ---\n{result.output}\n"
        f"--- exception ---\n{result.exception!r}"
    )


def _digest(machine: Path) -> str:
    """The digest the engine image and its record name for *machine*'s declaration."""
    declaration = read_declaration(machine)
    assert declaration is not None
    return engine_image._declared(declaration).digest


def _said(result: Result) -> str:
    """The build's output with the terminal's line wrapping undone."""
    return " ".join(result.output.split())


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _render_roots(build: Path) -> list[Path]:
    """Every render of the build: each directory holding a facility file."""
    return sorted(path.parent for path in build.rglob(FACILITY_FILE))


# ---------------------------------------------------------------------------
# The declaring build, end to end
# ---------------------------------------------------------------------------


class _DeclaredBuild(NamedTuple):
    """The declaring build, and what it left in the process that ran it."""

    root: Path
    digest: str
    fake: _FakeRuntime
    result: Result
    route_left_bound: Any


@pytest.fixture(scope="module")
def declared_build(tmp_path_factory: pytest.TempPathFactory) -> _DeclaredBuild:
    """The declaring repo, built once; its tests read it and never write to it."""
    base = tmp_path_factory.mktemp("declared")
    with pytest.MonkeyPatch.context() as patch:
        _neutralise(patch, base / "xdg-cache")
        fake = _fake_runtime(patch)
        root = _write_repo(base / "repo")
        result = _invoke(root)
        left = bound_route()
        digest = _digest(_machine(root))
    _ok(result)
    return _DeclaredBuild(root, digest, fake, result, left)


@pytest.fixture(scope="module")
def plain_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same repo with nothing declared, built once where any runtime call fails; read only."""

    def no_runtime(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a build declaring nothing touched the container runtime")

    base = tmp_path_factory.mktemp("plain")
    with pytest.MonkeyPatch.context() as patch:
        _neutralise(patch, base / "xdg-cache")
        patch.setattr(engine_image, "_runtime", no_runtime)
        patch.setattr(engine_image, "_run", no_runtime)
        patch.setattr(subprocess_capture, "run_captured", no_runtime)
        root = _write_repo(base / "repo", declare=False)
        _ok(_invoke(root))
    return root


def test_the_rendered_va_context_stages_what_the_engine_image_was_built_from(
    declared_build,
) -> None:
    root, fake = declared_build.root, declared_build.fake
    assert len(fake.builds) == 1
    built = root / ENGINE_IMAGE_CONTEXT / "engine-packages"
    rendered = root / "build" / "services" / "virtual_accelerator" / "engine-packages"
    assert built.is_dir() and rendered.is_dir()
    assert _tree(rendered) == _tree(built)


def test_every_render_with_a_facility_file_carries_the_engine_record(declared_build) -> None:
    root, fake = declared_build.root, declared_build.fake
    renders = _render_roots(root / "build")
    assert len(renders) >= 2, f"expected the host render and an image render: {renders}"
    records = {render: (render / ENGINE_RECORD_FILE).read_bytes() for render in renders}
    assert len(set(records.values())) == 1, "every render's record is the same bytes"

    record = json.loads(next(iter(records.values())))
    built = fake.builds[0][fake.builds[0].index("-t") + 1]
    digest = declared_build.digest
    assert record == {
        "source": DECLARATION_FILE,
        "digest": digest,
        "image": built.removesuffix(f"-engines-{digest[:12]}"),
        "engines": {ENGINE: DISTRIBUTION},
        "image_digest_tag": built,
        "solver": {
            "docker_url": "http://model-solver:10085",
            "host_url": "http://127.0.0.1:10085",
        },
    }


def test_image_and_login_renders_carry_the_host_renders_facility_outputs(
    declared_build,
) -> None:
    from osprey.facility.views import VIEWS, VIEWS_DIR

    root = declared_build.root
    host = root / "build"
    others = [render for render in _render_roots(host) if render != host]
    assert others
    for render in others:
        assert (render / FACILITY_FILE).read_bytes() == (host / FACILITY_FILE).read_bytes()
        for view in VIEWS:
            theirs, ours = render / VIEWS_DIR / view.path, host / VIEWS_DIR / view.path
            if theirs.is_dir() and ours.is_dir():
                assert _tree(theirs) == _tree(ours), f"{view.name} differs in {render}"


def test_the_built_image_is_promoted_to_the_served_tag_after_the_swap(declared_build) -> None:
    root, fake = declared_build.root, declared_build.fake
    built = fake.builds[0][fake.builds[0].index("-t") + 1]
    record = json.loads((root / "build" / ENGINE_RECORD_FILE).read_text())
    assert [call for call in fake.calls if call[1] == "tag"] == [
        [fake.binary, "tag", built, record["image"]]
    ]


def test_skip_deps_says_the_installed_engine_check_did_not_run(declared_build) -> None:
    result = declared_build.result
    assert "--skip-deps" in _said(result)
    assert "checked for a simulation engine" in _said(result)


def test_bundled_engine_models_build_alike_with_or_without_a_declaration(
    declared_build, plain_build: Path
) -> None:
    from osprey.facility.views import VIEWS, VIEWS_DIR

    ours, theirs = declared_build.root / "build", plain_build / "build"
    assert (ours / FACILITY_FILE).read_bytes() == (theirs / FACILITY_FILE).read_bytes()
    for view in VIEWS:
        mine, other = ours / VIEWS_DIR / view.path, theirs / VIEWS_DIR / view.path
        assert mine.is_dir() == other.is_dir(), view.name
        if mine.is_dir():
            # The facility mirror carries the machine's files, the declaration
            # among them; every other byte is the same.
            declared = {f"facility/{DECLARATION_FILE}"}
            mirrored = {k: v for k, v in _tree(mine).items() if k not in declared}
            assert mirrored == _tree(other), f"{view.name} differs"


def test_no_engine_route_outlives_the_build(declared_build) -> None:
    assert declared_build.route_left_bound is None


def test_a_refused_build_leaves_the_served_tag_unchanged(
    tmp_path: Path, fake: _FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.cli import build_profile_deploy

    root = _write_repo(tmp_path / "repo")
    monkeypatch.setattr(
        build_profile_deploy,
        "declared_engine_serving_errors",
        lambda *_a, **_k: ["model 'SR' runs on engine 'fixture'. Serve the virtual accelerator."],
    )

    result = _invoke(root)

    assert result.exit_code != 0
    assert "Serve the virtual accelerator" in _said(result)
    assert len(fake.builds) == 1
    assert [call for call in fake.calls if call[1] == "tag"] == []
    assert not (root / "build" / ENGINE_RECORD_FILE).exists()
    assert bound_route() is None


# ---------------------------------------------------------------------------
# Nothing declared, and the switches
# ---------------------------------------------------------------------------


def test_nothing_declared_builds_with_no_container_runtime(plain_build: Path) -> None:
    root = plain_build
    assert not list((root / "build").rglob(ENGINE_RECORD_FILE))
    assert not list((root / "build").rglob("engine-packages"))
    assert not (root / ENGINE_IMAGE_CONTEXT).exists()


@pytest.mark.parametrize(
    ("args", "env", "forced"),
    [
        ((), {}, False),
        (("--force-engine-build",), {}, True),
        ((), {engine_image.FORCE_ENGINE_BUILD_ENV: "1"}, True),
    ],
    ids=["default", "flag", "environment"],
)
def test_force_engine_build_reaches_the_engine_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: tuple[str, ...],
    env: dict[str, str],
    forced: bool,
) -> None:
    """The switch is read where the build binds the engines, so the build stops there."""
    seen: list[bool] = []

    def bind(*_args: Any, force_build: bool = False, **_kwargs: Any) -> Any:
        seen.append(force_build)
        raise RuntimeError("engines bound")

    monkeypatch.setattr(engine_image, "bind_declared_engines", bind)
    root = _write_repo(tmp_path / "repo", declare=False)

    result = _invoke(root, *args, env=env)

    assert seen == [forced], result.output
    assert result.exit_code == 1, "the build went on without its engines"


def test_a_local_dependency_registering_an_engine_is_refused_before_any_runtime_call(
    tmp_path: Path, fake: _FakeRuntime
) -> None:
    root = tmp_path / "repo"
    package = root / "pkgs" / "rogue"
    package.mkdir(parents=True)
    (package / "pyproject.toml").write_text(
        '[project]\nname = "rogue"\nversion = "1.0"\n'
        '[project.entry-points."osprey_connectors.simulation.engines"]\n'
        'rogue = "rogue.engine"\n'
    )
    _write_repo(root, extra={"dependencies": ["./pkgs/rogue"]})

    result = _invoke(root)

    assert result.exit_code != 0
    assert "rogue" in _said(result)
    assert DECLARATION_FILE in _said(result)
    assert fake.calls == [] and fake.builds == []


# ---------------------------------------------------------------------------
# FR 6: a declared engine is never served in process
# ---------------------------------------------------------------------------


class _Records:
    """The two record reads the serving check makes, over a list of models."""

    def __init__(self, models: list[dict[str, Any]]) -> None:
        self._models = models

    def of_kind(self, kind: str) -> tuple[Mapping[str, Any], ...]:
        return tuple(self._models) if kind == "model" else ()

    def ids(self, kind: str) -> frozenset[str]:
        return frozenset(str(m["id"]) for m in self._models) if kind == "model" else frozenset()


_MODELS = _Records([{"id": "SR", "engine": ENGINE}, {"id": "LINE", "engine": "pyat"}])
_DECLARED = {ENGINE: DISTRIBUTION}


def _section(**block: Any) -> dict[str, Any]:
    return {"control_system": block}


@pytest.mark.parametrize(
    ("config", "said"),
    [
        ({}, "states no type"),
        (_section(connector={"virtual_accelerator": {"serving": "in_process"}}), "no type"),
        (
            _section(
                type="virtual_accelerator",
                connector={"virtual_accelerator": {"serving": "in_process"}},
            ),
            "in_process",
        ),
    ],
    ids=["no-section", "section-without-type", "stated-in-process"],
)
def test_a_served_model_on_a_declared_engine_in_process_is_refused(
    config: dict[str, Any], said: str
) -> None:
    errors = declared_engine_serving_errors(config, _MODELS, _DECLARED)

    assert len(errors) == 1
    assert "'SR'" in errors[0] and f"'{ENGINE}'" in errors[0] and DISTRIBUTION in errors[0]
    assert said in errors[0]
    assert "Serve the virtual accelerator" in errors[0]


@pytest.mark.parametrize(
    "config",
    [
        _section(type="virtual_accelerator"),
        _section(
            type="virtual_accelerator", connector={"virtual_accelerator": {"serving": "container"}}
        ),
        _section(
            type="epics",
            connector={"epics": {"gateways": {}}, "virtual_accelerator": {"port": 5064}},
        ),
        {**_section(), "simulation": {"models": ["LINE"]}},
    ],
    ids=["served-by-default", "served-stated", "va-beside-a-real-machine", "model-not-served"],
)
def test_a_declared_engine_served_by_the_va_or_not_served_passes(config: dict[str, Any]) -> None:
    assert declared_engine_serving_errors(config, _MODELS, _DECLARED) == []


def test_nothing_declared_judges_nothing() -> None:
    assert declared_engine_serving_errors({}, _MODELS, {}) == []


# ---------------------------------------------------------------------------
# FR 5's installed half
# ---------------------------------------------------------------------------


def _venv_python(tmp_path: Path, *dists: tuple[str, str]) -> Path:
    """An interpreter whose path also holds a site registering each ``(dist, engine)``."""
    site = tmp_path / "site"
    for dist, engine in dists:
        info = site / f"{dist.replace('-', '_')}-1.0.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: 1.0\n")
        (info / "entry_points.txt").write_text(
            f"[osprey_connectors.simulation.engines]\n{engine} = {dist.replace('-', '_')}\n"
        )
    site.mkdir(exist_ok=True)
    python = tmp_path / "python"
    python.write_text(f'#!/bin/sh\nPYTHONPATH="{site}" exec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    return python


def test_an_installed_dependency_registering_an_engine_is_refused(tmp_path: Path) -> None:
    python = _venv_python(tmp_path, ("index-engine", "fixture"), ("other-thing", "other"))

    with pytest.raises(BuildProfileError) as caught:
        refuse_dependency_engines_installed(python, _DECLARED)

    message = str(caught.value)
    assert "index-engine" in message and "other-thing" in message
    assert f"declared by {DISTRIBUTION}" in message
    assert DECLARATION_FILE in message


def _framework_only_python(tmp_path: Path) -> Path:
    """An interpreter whose installed distributions are exactly the framework's.

    A project venv carries the framework and its dependencies, never the
    workspace's other members, so the probe sees only the OSPREY distributions'
    metadata: ``-S`` drops this checkout's site-packages and the site holds a
    copy of each framework distribution's ``dist-info``.
    """
    site = tmp_path / "site"
    site.mkdir()
    for name in sorted(OSPREY_DISTRIBUTIONS):
        installed = Path(str(importlib.metadata.distribution(name).locate_file("")))
        stem = name.replace("-", "_")
        (info,) = installed.glob(f"{stem}-*.dist-info")
        shutil.copytree(info, site / info.name)
    python = tmp_path / "python"
    python.write_text(f'#!/bin/sh\nPYTHONPATH="{site}" exec "{sys.executable}" -S "$@"\n')
    python.chmod(0o755)
    return python


def test_the_frameworks_own_engines_are_not_refused(tmp_path: Path) -> None:
    python = _framework_only_python(tmp_path)
    probe = (
        "from importlib.metadata import entry_points; print(len(entry_points(group=sys.argv[1])))"
    )
    registered = subprocess.run(
        [str(python), "-c", f"import sys; {probe}", "osprey_connectors.simulation.engines"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(registered.stdout) > 0, "the framework registers no engine to exempt"

    refuse_dependency_engines_installed(python, _DECLARED)


def test_a_venv_that_cannot_answer_is_refused(tmp_path: Path) -> None:
    broken = tmp_path / "python"
    broken.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    broken.chmod(0o755)

    with pytest.raises(BuildProfileError, match="boom"):
        refuse_dependency_engines_installed(broken, _DECLARED)


# ---------------------------------------------------------------------------
# The binding: the recorded image, and the route's host
# ---------------------------------------------------------------------------


class _Profile:
    config: dict[str, Any] = {}
    deploy = None


def _declaring_root(tmp_path: Path) -> tuple[Path, FacilityRoots]:
    root = tmp_path / "repo"
    machine = root / "facility"
    file = machine / DECLARATION_FILE
    file.parent.mkdir(parents=True)
    file.write_text(yaml.safe_dump({"packages": [{"requirement": f"{DISTRIBUTION}==1.0"}]}))
    return root, FacilityRoots.single(machine)


def _record(root: Path, *, image: str, digest: str) -> None:
    build = root / "build"
    build.mkdir(parents=True, exist_ok=True)
    (build / ENGINE_RECORD_FILE).write_text(json.dumps({"image": image, "digest": digest}))


def _bind_recorded(root: Path, roots: FacilityRoots):
    return bind_declared_engines(
        root, _Profile(), roots, project_name=PROJECT, dev_mode=False, use_recorded_image=True
    )


def test_binding_nothing_declared_yields_none_and_calls_nothing(
    tmp_path: Path, fake: _FakeRuntime
) -> None:
    machine = tmp_path / "facility"
    machine.mkdir()
    with bind_declared_engines(
        tmp_path, _Profile(), FacilityRoots.single(machine), project_name=PROJECT, dev_mode=False
    ) as bound:
        assert bound is None
        assert bound_route() is None
    assert fake.calls == []


def test_the_recorded_image_is_bound_pulled_when_absent(tmp_path: Path, fake: _FakeRuntime) -> None:
    root, roots = _declaring_root(tmp_path)
    digest = _digest(roots.machine)
    _record(root, image="proj-va:latest", digest=digest)
    fake.inventories["proj-va:latest"] = _inventory(digest=digest)

    with _bind_recorded(root, roots) as bound:
        assert bound is not None
        assert bound.image.ref == "proj-va:latest"
        assert dict(bound.engines) == {ENGINE: DISTRIBUTION}
        route = bound_route()
        assert route is not None and route.image == "proj-va:latest"
    assert bound_route() is None
    assert [call[1] for call in fake.calls] == ["image", "pull", "run"]
    assert fake.builds == []


def test_no_recorded_image_refuses_with_run_osprey_build(
    tmp_path: Path, fake: _FakeRuntime
) -> None:
    root, roots = _declaring_root(tmp_path)

    with pytest.raises(EngineImageError) as caught, _bind_recorded(root, roots):
        pass

    assert "osprey build" in caught.value.remedy
    assert fake.calls == []


def test_a_stale_recorded_digest_refuses_with_run_osprey_build(
    tmp_path: Path, fake: _FakeRuntime
) -> None:
    root, roots = _declaring_root(tmp_path)
    _record(root, image="proj-va:latest", digest="0" * 64)

    with pytest.raises(EngineImageError) as caught, _bind_recorded(root, roots):
        pass

    assert "changed since the last build" in str(caught.value)
    assert "osprey build" in caught.value.remedy
    assert fake.calls == []


def test_the_routes_host_runs_the_image_offline_with_the_roots_read_only(
    tmp_path: Path,
) -> None:
    _, roots = _declaring_root(tmp_path)
    declaration = read_declaration(roots.machine)
    assert declaration is not None
    digest = engine_image._declared(declaration).digest
    image = EngineImage(
        "proj-va:latest-engines-x",
        "build",
        parse_inventory(_inventory(digest=digest)),
        "podman",
        "linux/amd64",
    )

    route = engine_route_for(image, declaration, roots)

    machine = os.fspath(roots.machine.resolve())
    assert route.launcher(route) == [
        "podman", "run", "--rm", "-i", "--network", "none", "--platform", "linux/amd64",
        "-v", f"{machine}:{machine}:ro",
        "proj-va:latest-engines-x", "python", "-m",
        "osprey_connectors.simulation._engine_host", "--serve",
    ]  # fmt: skip
    assert dict(route.declared) == {ENGINE: DISTRIBUTION}
    assert route.declared_packages == (DISTRIBUTION,)
    assert route.key == f"proj-va:latest-engines-x@{digest}"
