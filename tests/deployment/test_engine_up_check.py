"""``osprey up`` checks the engine image every VA-image service runs.

A deployment that declares engine packages (``simulation/engines.yaml``) runs
those engines in the virtual accelerator's image and nowhere else. Its build
leaves ``build/engine-packages.json`` naming the engines it declares; a start
then resolves, the way compose does, the image each service on the VA image's
compose line will run — the virtual accelerator, the live stand-in, the archiver
recorder and ``model_solver`` — and refuses one that does not carry a declared
engine, naming image and engine, before anything starts.

The image compose builds itself is the build's to answer for and is not
checked; every other one (an ``OSPREY_VA_IMAGE`` override from the shell or the
``.env`` file, an instance's own image, everything on a prebuilt host) is pulled
when absent and its inventory read. Without a record nothing is checked.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.deployment import container_lifecycle, engine_image
from osprey.deployment.engine_image import ENGINE_RECORD_FILE
from osprey.deployment.errors import EngineImageError
from osprey_connectors.simulation.engines import ENGINE_HOST_PROTOCOL
from tests._scoped_stdlib import scoped

ENGINE = "fixture"
DISTRIBUTION = "fixture-engine"
BUILT = "proj-va:local"
OVERRIDE = "reg.example.org/osprey-va:pinned"
STANDIN = "site.example.org/standin:1"
SOURCE = "simulation/engines.yaml"

_VA_LINE = f"${{OSPREY_VA_IMAGE:-{BUILT}}}"
_REQUIRED_LINE = "${OSPREY_VA_IMAGE:?set OSPREY_VA_IMAGE to a published osprey VA image}"


def _inventory(engines: dict[str, str]) -> dict[str, Any]:
    return {
        "protocol": ENGINE_HOST_PROTOCOL,
        "osprey": engine_image._installed_osprey(),
        "connectors": "1.0",
        "engines": {
            name: {
                "distribution": dist,
                "version": "1.0",
                "module": f"{dist.replace('-', '_')}.engine",
                "names": ["prepare"],
                "values": {},
            }
            for name, dist in engines.items()
        },
        "registrants": {name: [dist] for name, dist in engines.items()},
        "declared_distributions": sorted(set(engines.values())),
        "declaration_digest": "d" * 64,
    }


#: An image that carries the declared engine, and one that carries none.
_CARRIES = _inventory({ENGINE: DISTRIBUTION})
_BARE = _inventory({})


@dataclass
class _FakeRuntime:
    """Answers the runtime argv the engine check hands the container command."""

    binary: str = "podman"
    inventories: dict[str, Any] = field(default_factory=dict)
    local: set[str] = field(default_factory=set)
    pull_fails: bool = False
    calls: list[list[str]] = field(default_factory=list)

    def run(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        self.calls.append(argv)
        assert argv[0] == self.binary, f"runtime argv not from the resolver: {argv}"
        verb = argv[1]
        if verb == "image" and argv[2] == "inspect":
            return subprocess.CompletedProcess(argv, 0 if argv[3] in self.local else 1, "", "")
        if verb == "pull":
            if self.pull_fails:
                return subprocess.CompletedProcess(argv, 1, "", "manifest unknown")
            self.local.add(argv[-1])
            return subprocess.CompletedProcess(argv, 0, "pulled\n", "")
        if verb == "run":
            image = argv[-5]
            answer = self.inventories.get(image)
            if answer is None:
                return subprocess.CompletedProcess(argv, 125, "", f"Unable to find {image}")
            return subprocess.CompletedProcess(argv, 0, json.dumps(answer) + "\n", "")
        raise AssertionError(f"unexpected runtime call {argv}")

    def verbs(self) -> list[str]:
        return [call[1] for call in self.calls]

    def inventoried(self) -> list[str]:
        return [call[-5] for call in self.calls if call[1] == "run"]

    def pulled(self) -> list[str]:
        return [call[-1] for call in self.calls if call[1] == "pull"]


@pytest.fixture(autouse=True)
def _neutral_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OSPREY_VA_IMAGE", "OSPREY_PREBUILT_IMAGES", "CONTAINER_RUNTIME"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> _FakeRuntime:
    runtime = _FakeRuntime()
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda _c=None: [runtime.binary, "compose"]
    )
    monkeypatch.setattr(engine_image, "_run", runtime.run)
    return runtime


def _va(*, build: bool = True, image: str = _VA_LINE) -> dict[str, Any]:
    service: dict[str, Any] = {"image": image}
    if build:
        service["build"] = {"context": "./build/services/virtual_accelerator"}
    return service


def _repo(
    root: Path,
    services: dict[str, Any],
    *,
    record: dict[str, Any] | str | None = None,
    dotenv: str | None = None,
) -> Path:
    """A built deployment repo: a rendered compose file, the record, a ``.env``."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "docker-compose.yml").write_text(yaml.safe_dump({"services": services}))
    if record is not None:
        target = root / "build" / ENGINE_RECORD_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(record if isinstance(record, str) else json.dumps(record))
    if dotenv is not None:
        (root / ".env").write_text(dotenv)
    return root


def _record() -> dict[str, Any]:
    return {
        "source": SOURCE,
        "digest": "d" * 64,
        "image": BUILT,
        "engines": {ENGINE: DISTRIBUTION},
        "image_digest_tag": f"{BUILT}-engines-dddddddddddd",
        "solver": None,
    }


def _check(root: Path, env: dict[str, str] | None = None, config: dict | None = None) -> None:
    container_lifecycle._check_engine_images(
        config if config is not None else {}, ["docker-compose.yml"], root, env or {}
    )


# ---------------------------------------------------------------------------
# Which images are checked
# ---------------------------------------------------------------------------


def test_without_a_record_nothing_is_checked(tmp_path: Path, fake: _FakeRuntime) -> None:
    root = _repo(tmp_path / "repo", {"virtual-accelerator": _va(build=False)}, dotenv="")
    _check(root, {"OSPREY_VA_IMAGE": OVERRIDE})
    assert fake.calls == []


def test_the_image_compose_builds_is_left_to_its_build(tmp_path: Path, fake: _FakeRuntime) -> None:
    """The builder instance's image, and every service sharing it, is compose's to build."""
    services = {
        "virtual-accelerator": _va(),
        "model-solver": _va(build=False),
        "archiver-recorder": _va(build=False),
    }
    root = _repo(tmp_path / "repo", services, record=_record())
    _check(root)
    assert fake.calls == []


def test_an_override_set_only_in_the_dotenv_file_is_pulled_and_refused(
    tmp_path: Path, fake: _FakeRuntime
) -> None:
    services = {"virtual-accelerator": _va(), "model-solver": _va(build=False)}
    root = _repo(
        tmp_path / "repo", services, record=_record(), dotenv=f"OSPREY_VA_IMAGE={OVERRIDE}\n"
    )
    fake.inventories[OVERRIDE] = _BARE
    with pytest.raises(EngineImageError) as caught:
        _check(root)
    assert OVERRIDE in caught.value.reason
    assert repr(ENGINE) in caught.value.reason
    assert SOURCE in caught.value.reason
    assert fake.pulled() == [OVERRIDE]
    # One image, one check, however many services run it.
    assert fake.inventoried() == [OVERRIDE]


def test_an_override_that_carries_the_engines_passes_without_a_pull(
    tmp_path: Path, fake: _FakeRuntime
) -> None:
    services = {"virtual-accelerator": _va(), "model-solver": _va(build=False)}
    root = _repo(tmp_path / "repo", services, record=_record())
    fake.local.add(OVERRIDE)
    fake.inventories[OVERRIDE] = _CARRIES
    _check(root, {"OSPREY_VA_IMAGE": OVERRIDE})
    assert fake.verbs() == ["image", "run"]


def test_the_shell_value_beats_the_dotenv_file(tmp_path: Path, fake: _FakeRuntime) -> None:
    """Compose substitutes a shell export over ``--env-file``; the check follows it."""
    services = {"model-solver": _va(build=False)}
    root = _repo(
        tmp_path / "repo",
        services,
        record=_record(),
        dotenv="OSPREY_VA_IMAGE=reg.example.org/osprey-va:stale\n",
    )
    fake.inventories[OVERRIDE] = _CARRIES
    _check(root, {"OSPREY_VA_IMAGE": OVERRIDE})
    assert fake.inventoried() == [OVERRIDE]


def test_an_empty_override_is_unset(tmp_path: Path, fake: _FakeRuntime) -> None:
    services = {"virtual-accelerator": _va(), "model-solver": _va(build=False)}
    root = _repo(tmp_path / "repo", services, record=_record(), dotenv="OSPREY_VA_IMAGE=\n")
    _check(root, {"OSPREY_VA_IMAGE": ""})
    assert fake.calls == []


def test_an_instance_with_its_own_image_is_checked(tmp_path: Path, fake: _FakeRuntime) -> None:
    services = {
        "virtual-accelerator": _va(),
        "live-standin": _va(build=False, image=f"${{OSPREY_VA_IMAGE:-{STANDIN}}}"),
    }
    root = _repo(tmp_path / "repo", services, record=_record())
    fake.inventories[STANDIN] = _BARE
    with pytest.raises(EngineImageError) as caught:
        _check(root)
    assert STANDIN in caught.value.reason
    assert fake.inventoried() == [STANDIN]


def test_a_prebuilt_host_checks_the_image_it_would_otherwise_build(
    tmp_path: Path, fake: _FakeRuntime
) -> None:
    root = _repo(tmp_path / "repo", {"virtual-accelerator": _va()}, record=_record())
    fake.inventories[BUILT] = _CARRIES
    _check(root, config={"prebuilt_images": True})
    assert fake.pulled() == [BUILT]
    assert fake.inventoried() == [BUILT]


def test_the_recorder_without_a_virtual_accelerator_checks_the_image_it_requires(
    tmp_path: Path, fake: _FakeRuntime
) -> None:
    """The recorder shares the VA image; its ``:?`` line is checked when it is set."""
    root = _repo(
        tmp_path / "repo",
        {"archiver-recorder": _va(build=False, image=_REQUIRED_LINE)},
        record=_record(),
    )
    fake.inventories[OVERRIDE] = _BARE
    with pytest.raises(EngineImageError, match="pinned"):
        _check(root, {"OSPREY_VA_IMAGE": OVERRIDE})


def test_an_unset_required_image_is_left_to_compose(tmp_path: Path, fake: _FakeRuntime) -> None:
    root = _repo(
        tmp_path / "repo",
        {"archiver-recorder": _va(build=False, image=_REQUIRED_LINE)},
        record=_record(),
    )
    _check(root)
    assert fake.calls == []


def test_services_off_the_va_image_line_are_not_checked(tmp_path: Path, fake: _FakeRuntime) -> None:
    services = {"agent-record": {"image": "${OSPREY_WORKER_IMAGE:-proj:local}"}}
    root = _repo(tmp_path / "repo", services, record=_record())
    _check(root, {"OSPREY_WORKER_IMAGE": "other:1"})
    assert fake.calls == []


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_an_image_that_cannot_be_pulled_is_refused(tmp_path: Path, fake: _FakeRuntime) -> None:
    root = _repo(tmp_path / "repo", {"model-solver": _va(build=False)}, record=_record())
    fake.pull_fails = True
    with pytest.raises(EngineImageError) as caught:
        _check(root, {"OSPREY_VA_IMAGE": OVERRIDE})
    assert OVERRIDE in caught.value.reason
    assert "manifest unknown" in caught.value.reason


def test_an_unreadable_record_refuses(tmp_path: Path, fake: _FakeRuntime) -> None:
    root = _repo(tmp_path / "repo", {"model-solver": _va(build=False)}, record="{not json")
    with pytest.raises(EngineImageError, match=ENGINE_RECORD_FILE):
        _check(root, {"OSPREY_VA_IMAGE": OVERRIDE})
    assert fake.calls == []


def test_check_declared_engines_names_every_missing_engine(fake: _FakeRuntime) -> None:
    fake.local.add(OVERRIDE)
    fake.inventories[OVERRIDE] = _inventory({ENGINE: DISTRIBUTION})
    with pytest.raises(EngineImageError) as caught:
        engine_image.check_declared_engines(
            OVERRIDE,
            {ENGINE: DISTRIBUTION, "elegant": "elegant-engine", "bmad": "bmad-engine"},
            runtime=fake.binary,
        )
    message = caught.value.reason
    assert "'bmad'" in message and "'elegant'" in message
    assert repr(ENGINE) not in message
    engine_image.check_declared_engines(OVERRIDE, {ENGINE: DISTRIBUTION}, runtime=fake.binary)


# ---------------------------------------------------------------------------
# The start path: every start runs the check, the web-terminal one included
# ---------------------------------------------------------------------------


def _web_terminals_on() -> dict:
    return {
        "enabled": True,
        "default_tier": "assistant",
        "renders": {"assistant": {"kind": "tier", "project": "demo-assistant"}},
    }


@pytest.fixture
def web_start(stubbed_start, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake: _FakeRuntime):
    """A web-terminal start in ``tmp_path`` with its host collaborators stubbed."""
    fake.binary = "docker"
    ups: list[str] = []
    monkeypatch.chdir(tmp_path)
    stubbed_start.config = {
        "deployed_services": [],
        "modules": {"web_terminals": _web_terminals_on()},
    }
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config=None: ["docker", "compose"]
    )
    done = subprocess.CompletedProcess([], 0, "", "")
    scoped(monkeypatch, container_lifecycle, "subprocess", run=lambda *a, **k: done)
    scoped(
        monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=lambda *a, **k: done
    )
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "log_endpoint_summary", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "preflight_web_terminals", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle, "deploy_up_web_terminals", lambda *a, **k: ups.append("up")
    )
    return stubbed_start, ups


def test_a_web_terminal_start_refuses_an_image_without_the_engines(
    web_start, tmp_path: Path, fake: _FakeRuntime
) -> None:
    """The refusal comes before the web branch, with the override in ``.env`` alone."""
    start, ups = web_start
    _repo(
        tmp_path,
        {"virtual-accelerator": _va(), "model-solver": _va(build=False)},
        record=_record(),
        dotenv=f"OSPREY_VA_IMAGE={OVERRIDE}\n",
    )
    fake.inventories[OVERRIDE] = _BARE
    with pytest.raises(EngineImageError) as caught:
        start.start(detached=True)
    assert OVERRIDE in caught.value.reason and repr(ENGINE) in caught.value.reason
    assert ups == []


def test_a_web_terminal_start_without_a_record_starts(
    web_start, tmp_path: Path, fake: _FakeRuntime
) -> None:
    start, ups = web_start
    _repo(
        tmp_path,
        {"virtual-accelerator": _va(), "model-solver": _va(build=False)},
        dotenv=f"OSPREY_VA_IMAGE={OVERRIDE}\n",
    )
    start.start(detached=True)
    assert ups == ["up"]
    assert fake.calls == []
